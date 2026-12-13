// Selective early-flow paper-trading bot for the pumpfun-replay harness.
//
// Idea, in one paragraph: most fresh bonding curves die within minutes, and
// the few that run usually show it early as *breadth* — many distinct buyers,
// buy volume dominating sell volume, and a real SOL reserve that is already
// meaningful but far from completion. This bot only buys that pattern, sizes
// by how strong the pattern is (never above the harness size cap), then
// manages the position mechanically: a hard stop, a trailing exit once the
// trade has paid, a stall exit when flow dries up, and a time exit so capital
// and position slots recycle into fresh candidates. It trades each mint at
// most once, never reads the clock or any randomness, and keeps every
// decision a pure function of the batches it has seen, so two runs over the
// same replay produce identical orders.
//
// The hello/batch/orders/slot protocol is handled by the vendored shim in
// vendor/makefun-bot.ts; this file is only the strategy.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type OrderInput,
} from './vendor/makefun-bot.ts';

// ---- tunables (slots are ~0.4s; the final window is 6 hours) ----
// Two entry tiers. Tier A is the quality pattern and gets real size. Tier B
// is a small-stake filler that only activates when the round-trip pace is
// behind what the 20-coin guardrail needs, so meeting the bar never forces
// large bets on weak coins. Flow ratio is capped above as well as below:
// one-sided buy flow at entry usually marks a local top, not strength.
const FLOW_WINDOW_SLOTS = 360;
const TIER_A = {
  minAge: 120, maxAge: 450, minTrades: 45, minBuyers: 40,
  minReal: 25, maxReal: 72, minRise: 1.6, maxRise: 9,
  minRatio: 0.8, maxRatio: 2.6, maxShare: 0.35, stake: 0.22,
};
const TIER_B = {
  minAge: 60, maxAge: 1_800, minTrades: 24, minBuyers: 14,
  minReal: 4, maxReal: 72, minRise: 1.15, maxRise: 6,
  minRatio: 0.9, maxRatio: 3.0, maxShare: 0.45, stake: 0.03,
};
const MAX_STAKE_SOL = 0.34;
const MIN_STAKE_SOL = 0.02; // comfortably above the 0.01 SOL round-trip bar
const BUY_SLIPPAGE_BPS = 700; // a fill that ran away in latency is refused
const SELL_SLIPPAGE_BPS = 2_000; // exits matter more than price precision
const HARD_STOP = 0.82; // estimated value / cost at or below this: out
const TRAIL_ARM = 1.22; // trailing exit arms once value/cost reaches this
const TRAIL_GIVEBACK = 0.88; // sell when value falls to this share of peak
const TAKE_PROFIT = 1.45; // sell most of the position at this multiple
const TAKE_PROFIT_SHARE = 0.6;
const STALL_SLOTS = 300; // no trades for this long while held: out
const SOFT_TIME_SLOTS = 420; // held this long without paying: out
const SOFT_TIME_MULTIPLE = 1.06;
const HARD_TIME_SLOTS = 1_600; // absolute max hold
const FLOW_EXIT_RATIO = 0.55; // recent flow flipped hard against us
const FLOW_EXIT_MULTIPLE = 1.2; // only flow-exit before a win is banked
const TARGET_ROUND_TRIPS = 27; // guardrail is 20; aim a little past it
const WINDOW_SLOTS = 54_000; // ~6 hours of slots

interface TradeTick {
  slot: number;
  buySol: number;
  sellSol: number;
}

interface Coin {
  mint: string;
  createdSlot: number | null;
  creator: string | null;
  creatorSold: boolean;
  trades: number;
  buyers: Set<string>;
  buySolByWallet: Map<string, number>;
  totalBuySol: number;
  ticks: TradeTick[];
  firstPrice: number;
  lastPrice: number;
  lastTradeSlot: number;
  entered: boolean;
  entrySlot: number;
  peakMultiple: number;
  tookProfit: boolean;
  sellPending: boolean;
}

const coins = new Map<string, Coin>();
let firstSlot = -1;
let roundTrips = 0;
let tierAEntries = 0;
let tierBEntries = 0;

function coinFor(mint: string): Coin {
  let c = coins.get(mint);
  if (c === undefined) {
    c = {
      mint,
      createdSlot: null,
      creator: null,
      creatorSold: false,
      trades: 0,
      buyers: new Set(),
      buySolByWallet: new Map(),
      totalBuySol: 0,
      ticks: [],
      firstPrice: 0,
      lastPrice: 0,
      lastTradeSlot: -1,
      entered: false,
      entrySlot: -1,
      peakMultiple: 0,
      tookProfit: false,
      sellPending: false,
    };
    coins.set(mint, c);
  }
  return c;
}

/** Spot price in SOL per token from virtual reserves, as a float ratio. */
function priceOf(state: BotState, mint: string): number {
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.virtual_token_reserves === 0n) return 0;
  return Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
}

function solOf(lamports: bigint): number {
  return Number(lamports) / Number(LAMPORTS_PER_SOL);
}

/**
 * What selling the whole position right now would roughly return, as a
 * multiple of its recorded cost. Constant-product estimate against the
 * virtual reserves, less the ~1.25% curve fees. Deliberately approximate:
 * it only drives exit thresholds, never order amounts.
 */
function valueMultiple(state: BotState, mint: string): number {
  const pos = state.positions.get(mint);
  const curve = state.curves.get(mint);
  if (pos === undefined || curve === undefined || pos.cost_lamports === 0n) return 0;
  const tokens = Number(pos.token_amount);
  const vq = Number(curve.virtual_quote_reserves);
  const vt = Number(curve.virtual_token_reserves);
  if (tokens <= 0 || vq <= 0 || vt <= 0) return 0;
  const gross = (vq * tokens) / (vt + tokens);
  return (gross * 0.9875) / Number(pos.cost_lamports);
}

/** Recent buy/sell SOL flow inside the trailing window. */
function recentFlow(c: Coin, slot: number): { buy: number; sell: number } {
  let buy = 0;
  let sell = 0;
  for (const t of c.ticks) {
    if (slot - t.slot <= FLOW_WINDOW_SLOTS) {
      buy += t.buySol;
      sell += t.sellSol;
    }
  }
  return { buy, sell };
}

function observe(state: BotState, batch: Batch): void {
  for (const fill of batch.fills) {
    const c = coins.get(fill.mint);
    if (c === undefined) continue;
    if (fill.side === 'sell') {
      c.sellPending = false;
      if (fill.status === 'filled' && !state.positions.has(fill.mint)) roundTrips += 1;
    }
    if (fill.side === 'buy' && fill.status === 'filled' && c.entrySlot < 0) {
      c.entrySlot = batch.slot;
    }
  }
  for (const e of batch.events) {
    const c = coinFor(e.mint);
    if (e.event === 'CreateEvent') {
      c.createdSlot = e.slot;
      c.creator = e.creator;
    } else if (e.event === 'TradeEvent') {
      const sol = Number(BigInt(e.quote_amount)) / Number(LAMPORTS_PER_SOL);
      c.trades += 1;
      c.lastTradeSlot = e.slot;
      if (e.is_buy) {
        c.buyers.add(e.user);
        c.totalBuySol += sol;
        c.buySolByWallet.set(e.user, (c.buySolByWallet.get(e.user) ?? 0) + sol);
        c.ticks.push({ slot: e.slot, buySol: sol, sellSol: 0 });
      } else {
        if (c.creator !== null && e.user === c.creator) c.creatorSold = true;
        c.ticks.push({ slot: e.slot, buySol: 0, sellSol: sol });
      }
      if (c.ticks.length > 400) c.ticks.splice(0, c.ticks.length - 400);
      const p = priceOf(state, e.mint);
      if (p > 0) {
        if (c.firstPrice === 0) c.firstPrice = p;
        c.lastPrice = p;
      }
    }
  }
}

/**
 * Entry score, or -1 when the coin fails a hard filter. Higher is a stronger
 * breadth/flow pattern; the score only ranks candidates competing for the
 * same position slot and scales the stake a little.
 */
type Tier = typeof TIER_A;

function entryScore(state: BotState, c: Coin, slot: number, t: Tier): number {
  const curve = state.curves.get(c.mint);
  if (curve === undefined || curve.complete || c.entered) return -1;
  if (c.createdSlot === null || c.creatorSold) return -1;
  const age = slot - c.createdSlot;
  if (age < t.minAge || age > t.maxAge) return -1;
  if (c.trades < t.minTrades || c.buyers.size < t.minBuyers) return -1;
  const realSol = solOf(curve.real_quote_reserves);
  if (realSol < t.minReal || realSol > t.maxReal) return -1;
  if (c.firstPrice <= 0 || c.lastPrice <= 0) return -1;
  const rise = c.lastPrice / c.firstPrice;
  if (rise < t.minRise || rise > t.maxRise) return -1;
  const flow = recentFlow(c, slot);
  if (flow.buy < 1.0) return -1;
  const ratio = flow.buy / Math.max(flow.sell, 0.05);
  if (ratio < t.minRatio || ratio > t.maxRatio) return -1;
  let biggest = 0;
  for (const v of c.buySolByWallet.values()) if (v > biggest) biggest = v;
  if (c.totalBuySol > 0 && biggest / c.totalBuySol > t.maxShare) return -1;
  // Freshness: the flow must still be happening, not a memory.
  if (slot - c.lastTradeSlot > 60) return -1;

  const breadth = Math.min(c.buyers.size, 60) / 60;
  const reserveScore = Math.min(realSol, 45) / 45;
  const riseScore = rise <= 3 ? rise / 3 : Math.max(0, 1 - (rise - 3) / 7);
  return breadth * 0.45 + reserveScore * 0.3 + riseScore * 0.25;
}

function exitOrders(state: BotState, slot: number, budget: number): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const [mint, pos] of state.positions) {
    if (orders.length >= budget) break;
    const c = coinFor(mint);
    if (c.sellPending) continue;
    const curve = state.curves.get(mint);
    if (curve !== undefined && curve.complete) continue; // harness closes it
    const multiple = valueMultiple(state, mint);
    if (multiple > c.peakMultiple) c.peakMultiple = multiple;
    const held = c.entrySlot >= 0 ? slot - c.entrySlot : 0;
    const flow = recentFlow(c, slot);
    const flowRatio = flow.buy / Math.max(flow.sell, 0.05);

    let sellShare = 0;
    if (multiple > 0 && multiple <= HARD_STOP) sellShare = 1;
    else if (!c.tookProfit && multiple >= TAKE_PROFIT) sellShare = TAKE_PROFIT_SHARE;
    else if (c.peakMultiple >= TRAIL_ARM && multiple <= c.peakMultiple * TRAIL_GIVEBACK) sellShare = 1;
    else if (held >= HARD_TIME_SLOTS) sellShare = 1;
    else if (held >= SOFT_TIME_SLOTS && multiple < SOFT_TIME_MULTIPLE) sellShare = 1;
    else if (c.lastTradeSlot >= 0 && slot - c.lastTradeSlot >= STALL_SLOTS && held >= STALL_SLOTS) sellShare = 1;
    else if (held >= 120 && multiple > 0 && multiple < FLOW_EXIT_MULTIPLE && flow.sell > 0.4 && flowRatio < FLOW_EXIT_RATIO) sellShare = 1;

    if (sellShare <= 0) continue;
    const tokens =
      sellShare >= 1
        ? pos.token_amount
        : (pos.token_amount * BigInt(Math.round(sellShare * 100))) / 100n;
    if (tokens <= 0n) continue;
    if (sellShare < 1) c.tookProfit = true;
    c.sellPending = true;
    orders.push({
      side: 'sell',
      mint,
      token_amount: tokens,
      max_slippage_bps: SELL_SLIPPAGE_BPS,
    });
  }
  return orders;
}

await runBot({
  onBatch(state, batch) {
    if (firstSlot < 0) firstSlot = batch.slot;
    observe(state, batch);
    const slot = batch.slot;
    const maxOrders = state.hello.caps.max_orders_per_batch;
    const orders: OrderInput[] = exitOrders(state, slot, maxOrders);

    // Pace check for the 20-coin guardrail: tier B filler entries (small
    // stake) are allowed only while completed-plus-open round trips trail
    // the linear pace toward the target, with a small head start allowed.
    const elapsed = slot - firstSlot;
    const done = roundTrips + state.positions.size;
    const pace = (TARGET_ROUND_TRIPS * Math.min(elapsed, WINDOW_SLOTS)) / WINDOW_SLOTS;
    const fillerAllowed = done < pace + 2;

    let slotsFree = state.hello.caps.max_open_positions - state.committedPositionCount();
    // Positions we just decided to fully exit still count as committed until
    // the fill lands, so do not spend their slot early.
    let free = state.freeCashLamports();
    const tx = state.txFeeLamports();
    if (slotsFree <= 0 || orders.length >= maxOrders) return orders;

    const candidates: { c: Coin; score: number; tier: Tier }[] = [];
    for (const e of batch.events) {
      if (e.event !== 'TradeEvent') continue;
      const c = coins.get(e.mint);
      if (c === undefined || state.positions.has(e.mint)) continue;
      if (candidates.some((x) => x.c === c)) continue;
      const scoreA = entryScore(state, c, slot, TIER_A);
      if (scoreA >= 0) {
        candidates.push({ c, score: scoreA + 1, tier: TIER_A });
      } else if (fillerAllowed) {
        const scoreB = entryScore(state, c, slot, TIER_B);
        if (scoreB >= 0) candidates.push({ c, score: scoreB, tier: TIER_B });
      }
    }
    candidates.sort((a, b) => b.score - a.score || (a.c.mint < b.c.mint ? -1 : 1));

    for (const { c, score, tier } of candidates) {
      if (slotsFree <= 0 || orders.length >= maxOrders) break;
      const capSol = solOf(state.maxBuyLamports(c.mint));
      const wanted = Math.min(MAX_STAKE_SOL, tier.stake * (0.75 + (score % 1) * 0.5));
      const stakeSol = Math.min(wanted, capSol * 0.95);
      if (stakeSol < MIN_STAKE_SOL) continue;
      const stake = BigInt(Math.floor(stakeSol * Number(LAMPORTS_PER_SOL)));
      if (free < stake + tx) continue;
      c.entered = true;
      if (tier === TIER_A) tierAEntries += 1;
      else tierBEntries += 1;
      orders.push({
        side: 'buy',
        mint: c.mint,
        quote_lamports: stake,
        max_slippage_bps: BUY_SLIPPAGE_BPS,
      });
      free -= stake + tx;
      slotsFree -= 1;
    }
    return orders;
  },
  onDone() {
    console.error(
      `entries tierA=${tierAEntries} tierB=${tierBEntries} roundTrips=${roundTrips}`,
    );
  },
});
