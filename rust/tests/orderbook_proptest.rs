//! Property-based tests for the central limit order book (`OrderBook`).
//!
//! Random sequences of limit, market, immediate-or-cancel and fill-or-kill
//! orders, interleaved with cancels, are replayed against the real book.
//! Before every operation the book's internal state is captured through its
//! serde representation (the same form the arena ships to the UI). The
//! operation is then replayed on that snapshot by a small reference matcher,
//! written for clarity rather than speed, and the result is compared with what
//! the real book did.
//!
//! On top of that differential check, the properties from
//! `moon/roadmaps/code_quality.md` §6 are asserted directly after every step:
//!
//! * the book is never crossed (or locked) once matching has finished;
//! * quantity is conserved per order:
//!   `submitted = resting + filled + cancelled + discarded`, where *discarded*
//!   is the unfilled part of a market / IOC / FOK order;
//! * price-time priority: a taker walks price levels from best to worst and,
//!   within one price, fills makers in submission (FIFO) order;
//! * a successful cancel removes the order and a second cancel is a no-op;
//! * no order is ever filled beyond its quantity.
//!
//! Quantities are small integers so every sum is exact in `f64`. The main
//! property draws prices from a quarter-dollar grid, where the book's tick
//! rounding round-trips exactly. On a cent grid a float rounding bug in
//! `OrderBook::submit_limit_order` leaves the book locked. Two ignored tests
//! cover it: a minimal repro and the same property on a cent grid. A third
//! ignored test pins a quantity bug in `OrderBook::modify_order`, which is why
//! amends are not among the generated operations.

use std::collections::BTreeMap;

use nglab::simulation::orderbook::{OrderBook, Side, Trade};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::Index;
use proptest::test_runner::TestCaseError;
use serde_json::Value;

/// `OrderBook` keys its price levels by `round(price * PRICE_SCALE)`.
const PRICE_SCALE: f64 = 10_000.0;

/// Largest quantity of a generated order.
const MAX_QTY: u32 = 20;

/// Longest generated operation sequence.
const MAX_OPS: usize = 64;

/// A finite set of prices: `base_cents + step_cents * tick` for `tick < levels`.
#[derive(Debug, Clone, Copy)]
struct PriceGrid {
    base_cents: i64,
    step_cents: i64,
    levels: u8,
}

impl PriceGrid {
    fn cents(self, tick: u8) -> i64 {
        self.base_cents + self.step_cents * i64::from(tick)
    }

    /// Price handed to the order book.
    fn price(self, tick: u8) -> f64 {
        self.cents(tick) as f64 / 100.0
    }

    /// Level key the order book should file this price under.
    fn key(self, tick: u8) -> i64 {
        self.cents(tick) * 100
    }
}

/// 99.00, 99.25, ..., 101.00. Tick rounding round-trips exactly on this grid.
const QUARTER_GRID: PriceGrid = PriceGrid {
    base_cents: 9_900,
    step_cents: 25,
    levels: 9,
};

/// 0.30, 0.31, ..., 0.45. Contains 0.35 and 0.41, which hit the rounding bug.
const CENT_GRID: PriceGrid = PriceGrid {
    base_cents: 30,
    step_cents: 1,
    levels: 16,
};

/// Order types exercised by the properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Limit,
    Market,
    Ioc,
    Fok,
}

/// One step of a generated scenario.
#[derive(Debug, Clone)]
enum Op {
    /// Submit an order. `tick` is `None` exactly for market orders.
    Submit {
        kind: Kind,
        side: Side,
        tick: Option<u8>,
        qty: u32,
    },
    /// Cancel one of the ids issued so far (resting, filled or never rested).
    Cancel(Index),
}

fn op_strategy(grid: PriceGrid) -> impl Strategy<Value = Op> {
    let kind = prop_oneof![
        5 => Just(Kind::Limit),
        1 => Just(Kind::Market),
        1 => Just(Kind::Ioc),
        1 => Just(Kind::Fok),
    ];
    let side = prop_oneof![Just(Side::Bid), Just(Side::Ask)];
    let submit =
        (kind, side, 0..grid.levels, 1..=MAX_QTY).prop_map(|(kind, side, tick, qty)| Op::Submit {
            kind,
            side,
            tick: (kind != Kind::Market).then_some(tick),
            qty,
        });
    prop_oneof![
        4 => submit,
        1 => any::<Index>().prop_map(Op::Cancel),
    ]
}

fn config() -> ProptestConfig {
    ProptestConfig {
        cases: 512,
        // A failure prints the shrunk case; nothing is written into the tree.
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn book_invariants_hold_for_random_order_flow(
        ops in vec(op_strategy(QUARTER_GRID), 1..MAX_OPS),
    ) {
        run_scenario(QUARTER_GRID, &ops)?;
    }

    #[test]
    #[ignore = "bug: on cent prices such as 0.35 a limit ask never matches a resting bid at the same price, so the book ends up locked"]
    fn book_invariants_hold_on_cent_price_grid(
        ops in vec(op_strategy(CENT_GRID), 1..MAX_OPS),
    ) {
        run_scenario(CENT_GRID, &ops)?;
    }
}

/// Minimal repro of the bug the cent-grid property finds.
///
/// `submit_limit_order` rounds to the tick with `(price / 0.01).round() * 0.01`
/// and stores that value as the order price, while levels are keyed by
/// `round(price * 10_000)`. For about 13% of cent prices up to 10,000
/// (0.35, 0.41, 90.07, ...) the rounded value lands one ulp above
/// `key / 10_000`. An incoming ask is matched only while
/// `order.price <= key / 10_000`, so it never trades against a bid resting at
/// the same price. It rests at the same key instead, leaving the book locked
/// with best bid == best ask.
#[test]
#[ignore = "bug: a limit ask at 0.35 never matches a resting 0.35 bid (tick rounding lands one ulp above the level key), leaving the book locked"]
fn limit_ask_matches_resting_bid_at_same_cent_price() {
    let mut book = OrderBook::new();
    let (bid, _) = book.submit_limit_order(0.35, 1.0, Side::Bid).unwrap();
    let (_, trades) = book.submit_limit_order(0.35, 1.0, Side::Ask).unwrap();

    assert_eq!(
        trades.len(),
        1,
        "an ask at the resting bid's price must trade"
    );
    assert_eq!(trades[0].maker_order_id, bid);
    assert_eq!(book.best_bid(), None);
    assert_eq!(book.best_ask(), None);
}

/// Minimal repro of a quantity-conservation bug in `OrderBook::modify_order`.
///
/// Amending a partly filled order at the same price to a total quantity below
/// what has already filled takes the in-place path (`new_quantity <= quantity`),
/// which overwrites `quantity` but keeps `filled`. The order keeps resting with
/// a negative remaining quantity, and level depth and total volume go negative.
/// Found by probing `modify_order` directly; amends stay out of the generated
/// operations above until this is fixed.
#[test]
#[ignore = "bug: modify_order to a quantity below the filled amount leaves the order resting with negative remaining quantity"]
fn modify_below_filled_quantity_keeps_depth_non_negative() {
    let mut book = OrderBook::new();
    let (bid, _) = book.submit_limit_order(100.0, 10.0, Side::Bid).unwrap();
    book.submit_market_order(6.0, Side::Ask).unwrap();
    book.modify_order(bid, 100.0, 4.0, 1);

    let depth = book.bid_depth(usize::MAX);
    assert!(
        depth.iter().all(|&(_, qty)| qty > 0.0),
        "non-positive bid depth after amend: {depth:?}"
    );
    assert!(book.total_bid_volume() >= 0.0);
}

// ---------------------------------------------------------------------------
// Scenario driver
// ---------------------------------------------------------------------------

/// Per-order quantity ledger, built only from what the real book reports.
#[derive(Debug, Default)]
struct Entry {
    submitted: f64,
    filled: f64,
    cancelled: f64,
    discarded: f64,
}

fn run_scenario(grid: PriceGrid, ops: &[Op]) -> Result<(), TestCaseError> {
    let mut book = OrderBook::new();
    let mut ledger: BTreeMap<u64, Entry> = BTreeMap::new();
    let mut last_id = 0;

    for (step, op) in ops.iter().enumerate() {
        let now = step as u64 + 1;
        book.set_timestamp(now);
        let before = Snapshot::capture(&book)?;
        let mut expected = before.clone();

        match *op {
            Op::Submit {
                kind,
                side,
                tick,
                qty,
            } => {
                let qty = f64::from(qty);
                let limit = tick.map(|t| grid.key(t));
                let (id, trades) = submit(&mut book, kind, side, tick.map(|t| grid.price(t)), qty)?;
                prop_assert!(
                    id > last_id,
                    "order ids must increase: {} after {}",
                    id,
                    last_id
                );
                last_id = id;

                check_priority(&trades, &before, side, limit, id, now)?;

                let fills = reference_match(&mut expected, kind, side, limit, qty, id, now);
                let actual: Vec<Fill> = trades
                    .iter()
                    .map(|t| Fill {
                        maker: t.maker_order_id,
                        key: price_key(t.price),
                        qty: t.quantity,
                    })
                    .collect();
                prop_assert_eq!(actual, fills, "trades differ from the reference matcher");

                ledger.insert(
                    id,
                    Entry {
                        submitted: qty,
                        ..Entry::default()
                    },
                );
                let mut taker_filled = 0.0;
                for trade in &trades {
                    let maker = ledger.get_mut(&trade.maker_order_id).ok_or_else(|| {
                        fail(format!(
                            "trade against unknown maker {}",
                            trade.maker_order_id
                        ))
                    })?;
                    maker.filled += trade.quantity;
                    taker_filled += trade.quantity;
                }
                let taker = ledger.get_mut(&id).expect("taker was just inserted");
                taker.filled += taker_filled;
                if kind != Kind::Limit {
                    taker.discarded = qty - taker_filled;
                }
                if kind == Kind::Fok {
                    prop_assert!(
                        taker_filled == 0.0 || taker_filled == qty,
                        "fill-or-kill order {} partially filled: {} of {}",
                        id,
                        taker_filled,
                        qty
                    );
                }
            }
            Op::Cancel(pick) => {
                let ids: Vec<u64> = ledger.keys().copied().collect();
                // Before the first order, probe an id the book never issued.
                let id = if ids.is_empty() {
                    u64::MAX
                } else {
                    ids[pick.index(ids.len())]
                };
                let resting = before.remaining(id);
                prop_assert_eq!(book.has_order(id), resting.is_some());

                prop_assert_eq!(
                    book.cancel_order(id),
                    resting.is_some(),
                    "cancel_order({}) must succeed exactly when the order rests",
                    id
                );
                prop_assert!(
                    !book.has_order(id),
                    "cancelled order {} still in the book",
                    id
                );
                prop_assert!(!book.cancel_order(id), "second cancel of {} must fail", id);

                if let Some(remaining) = resting {
                    ledger
                        .get_mut(&id)
                        .expect("resting ids are issued ids")
                        .cancelled += remaining;
                    expected.remove(id);
                }
            }
        }

        let after = Snapshot::capture(&book)?;
        prop_assert_eq!(
            &after,
            &expected,
            "book state after step {} ({:?})",
            now,
            op
        );
        check_book(&book, &after)?;
        check_conservation(&ledger, &after)?;
    }
    Ok(())
}

fn submit(
    book: &mut OrderBook,
    kind: Kind,
    side: Side,
    price: Option<f64>,
    qty: f64,
) -> Result<(u64, Vec<Trade>), TestCaseError> {
    let result = match (kind, price) {
        (Kind::Limit, Some(price)) => book.submit_limit_order(price, qty, side),
        (Kind::Market, None) => book.submit_market_order(qty, side),
        (Kind::Ioc, Some(price)) => book.submit_ioc_order(price, qty, side),
        (Kind::Fok, Some(price)) => book.submit_fok_order(price, qty, side),
        _ => {
            return Err(fail(format!(
                "{kind:?} order generated with price {price:?}"
            )))
        }
    };
    result.map_err(|e| fail(format!("{kind:?} order rejected: {e:?}")))
}

// ---------------------------------------------------------------------------
// Book snapshots and the reference matcher
// ---------------------------------------------------------------------------

/// One resting order as seen in a snapshot.
#[derive(Debug, Clone, PartialEq)]
struct Resting {
    id: u64,
    remaining: f64,
    timestamp: u64,
}

/// Price levels keyed like the book (`round(price * PRICE_SCALE)`); each level
/// lists its orders front (next to fill) to back.
type Levels = BTreeMap<i64, Vec<Resting>>;

#[derive(Debug, Clone, PartialEq)]
struct Snapshot {
    bids: Levels,
    asks: Levels,
}

impl Snapshot {
    /// Reads the book's full state from its serde representation and checks
    /// the per-level bookkeeping on the way.
    fn capture(book: &OrderBook) -> Result<Self, TestCaseError> {
        let value = serde_json::to_value(book)
            .map_err(|e| fail(format!("OrderBook failed to serialize: {e}")))?;
        Ok(Self {
            bids: parse_levels(&value["bids"])?,
            asks: parse_levels(&value["asks"])?,
        })
    }

    fn side(&self, side: Side) -> &Levels {
        match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        }
    }

    fn side_mut(&mut self, side: Side) -> &mut Levels {
        match side {
            Side::Bid => &mut self.bids,
            Side::Ask => &mut self.asks,
        }
    }

    /// Every resting order as `(side, level key, queue position, order)`.
    fn orders(&self) -> impl Iterator<Item = (Side, i64, usize, &Resting)> {
        [Side::Bid, Side::Ask].into_iter().flat_map(move |side| {
            self.side(side).iter().flat_map(move |(&key, queue)| {
                queue
                    .iter()
                    .enumerate()
                    .map(move |(pos, order)| (side, key, pos, order))
            })
        })
    }

    /// Unfilled quantity of `id` if it is resting in the book.
    fn remaining(&self, id: u64) -> Option<f64> {
        self.orders()
            .find(|(_, _, _, order)| order.id == id)
            .map(|(_, _, _, order)| order.remaining)
    }

    fn remove(&mut self, id: u64) {
        for levels in [&mut self.bids, &mut self.asks] {
            for queue in levels.values_mut() {
                queue.retain(|order| order.id != id);
            }
            levels.retain(|_, queue| !queue.is_empty());
        }
    }
}

fn parse_levels(value: &Value) -> Result<Levels, TestCaseError> {
    let map = value
        .as_object()
        .ok_or_else(|| fail(format!("price levels are not a map: {value}")))?;
    let mut levels = Levels::new();
    for (key, level) in map {
        let key: i64 = key
            .parse()
            .map_err(|e| fail(format!("bad level key {key}: {e}")))?;
        let orders = level["orders"]
            .as_array()
            .ok_or_else(|| fail(format!("level {key} has no order queue")))?;
        let mut queue = Vec::with_capacity(orders.len());
        for order in orders {
            let field = |name: &str| {
                order[name]
                    .as_f64()
                    .ok_or_else(|| fail(format!("order field {name} missing: {order}")))
            };
            let remaining = field("quantity")? - field("filled")?;
            let id = order["id"]
                .as_u64()
                .ok_or_else(|| fail(format!("order id missing: {order}")))?;
            let timestamp = order["timestamp"]
                .as_u64()
                .ok_or_else(|| fail(format!("order timestamp missing: {order}")))?;
            prop_assert!(
                remaining > 0.0,
                "order {} rests with nothing left to fill",
                id
            );
            queue.push(Resting {
                id,
                remaining,
                timestamp,
            });
        }
        prop_assert!(
            !queue.is_empty(),
            "empty price level {} left in the book",
            key
        );
        let total = level["total_quantity"]
            .as_f64()
            .ok_or_else(|| fail(format!("level {key} has no total_quantity")))?;
        let sum: f64 = queue.iter().map(|order| order.remaining).sum();
        prop_assert_eq!(total, sum, "cached total of level {} is stale", key);
        levels.insert(key, queue);
    }
    Ok(levels)
}

/// One expected or actual execution against a resting order.
#[derive(Debug, Clone, PartialEq)]
struct Fill {
    maker: u64,
    key: i64,
    qty: f64,
}

/// Replays one incoming order on `book` with textbook price-time priority and
/// returns the fills it should produce. `limit` is the level key of the limit
/// price (`None` for a market order).
fn reference_match(
    book: &mut Snapshot,
    kind: Kind,
    side: Side,
    limit: Option<i64>,
    qty: f64,
    id: u64,
    now: u64,
) -> Vec<Fill> {
    let opposite = book.side_mut(side.opposite());
    // Best price first: lowest ask for a buyer, highest bid for a seller.
    let mut keys: Vec<i64> = opposite
        .keys()
        .copied()
        .filter(|&key| crosses(side, limit, key))
        .collect();
    if side == Side::Ask {
        keys.reverse();
    }

    let available: f64 = keys
        .iter()
        .flat_map(|key| &opposite[key])
        .map(|order| order.remaining)
        .sum();
    if kind == Kind::Fok && available < qty {
        return Vec::new();
    }

    let mut fills = Vec::new();
    let mut left = qty;
    for key in keys {
        let queue = opposite.get_mut(&key).expect("key taken from this map");
        while left > 0.0 && !queue.is_empty() {
            let maker = &mut queue[0];
            let fill = left.min(maker.remaining);
            fills.push(Fill {
                maker: maker.id,
                key,
                qty: fill,
            });
            maker.remaining -= fill;
            left -= fill;
            if maker.remaining == 0.0 {
                queue.remove(0);
            }
        }
        if queue.is_empty() {
            opposite.remove(&key);
        }
        if left == 0.0 {
            break;
        }
    }

    if kind == Kind::Limit && left > 0.0 {
        let key = limit.expect("limit orders carry a price");
        book.side_mut(side).entry(key).or_default().push(Resting {
            id,
            remaining: left,
            timestamp: now,
        });
    }
    fills
}

/// Whether a resting order at level `key` is marketable for an incoming order.
fn crosses(side: Side, limit: Option<i64>, key: i64) -> bool {
    match (side, limit) {
        (_, None) => true,
        (Side::Bid, Some(limit)) => key <= limit,
        (Side::Ask, Some(limit)) => key >= limit,
    }
}

fn price_key(price: f64) -> i64 {
    (price * PRICE_SCALE).round() as i64
}

fn key_price(key: i64) -> f64 {
    key as f64 / PRICE_SCALE
}

fn fail(message: impl Into<String>) -> TestCaseError {
    TestCaseError::fail(message.into())
}

// ---------------------------------------------------------------------------
// Invariants
// ---------------------------------------------------------------------------

/// Price-time priority of one taker's trades, checked against the book as it
/// was before the taker arrived (independently of the reference matcher).
fn check_priority(
    trades: &[Trade],
    before: &Snapshot,
    side: Side,
    limit: Option<i64>,
    taker: u64,
    now: u64,
) -> Result<(), TestCaseError> {
    let book = before.side(side.opposite());
    let mut prev_key: Option<i64> = None;
    let mut queue_pos = 0;

    for trade in trades {
        let key = price_key(trade.price);
        prop_assert_eq!(trade.taker_order_id, taker);
        prop_assert_eq!(trade.side, side);
        prop_assert_eq!(trade.timestamp, now);
        prop_assert!(trade.quantity > 0.0, "empty trade {:?}", trade);
        prop_assert!(
            crosses(side, limit, key),
            "trade {:?} breaches the limit price",
            trade
        );

        if prev_key != Some(key) {
            if let Some(prev) = prev_key {
                // Price priority: move only to worse prices, and only once the
                // better level is used up.
                let worse = match side {
                    Side::Bid => key > prev,
                    Side::Ask => key < prev,
                };
                prop_assert!(
                    worse,
                    "taker {} went back to a better price: {:?}",
                    taker,
                    trades
                );
                prop_assert_eq!(
                    queue_pos,
                    book[&prev].len(),
                    "taker {} left level {} before exhausting it",
                    taker,
                    key_price(prev)
                );
            }
            // Never skip a better level that had liquidity.
            let skipped = book.keys().filter(|&&k| crosses(side, limit, k)).any(|&k| {
                let better_than_key = match side {
                    Side::Bid => k < key,
                    Side::Ask => k > key,
                };
                let after_prev = prev_key.map_or(true, |prev| match side {
                    Side::Bid => k > prev,
                    Side::Ask => k < prev,
                });
                better_than_key && after_prev
            });
            prop_assert!(!skipped, "taker {} skipped a better price level", taker);
            prev_key = Some(key);
            queue_pos = 0;
        }

        // Time priority: makers at one price are hit front to back.
        let queue = book
            .get(&key)
            .ok_or_else(|| fail(format!("trade at {} where nothing rested", trade.price)))?;
        let maker = queue.get(queue_pos).ok_or_else(|| {
            fail(format!(
                "taker {taker} filled more orders at {} than rested",
                trade.price
            ))
        })?;
        prop_assert_eq!(
            trade.maker_order_id,
            maker.id,
            "fill at {} skipped the order at the front of the queue",
            trade.price
        );
        prop_assert!(
            trade.quantity <= maker.remaining,
            "maker {} filled {} with only {} left",
            maker.id,
            trade.quantity,
            maker.remaining
        );
        if trade.quantity == maker.remaining {
            queue_pos += 1;
        }
    }
    Ok(())
}

/// Structural invariants of the book after an operation, plus agreement of
/// the public query API with the snapshot.
fn check_book(book: &OrderBook, snapshot: &Snapshot) -> Result<(), TestCaseError> {
    let best_bid = snapshot.bids.keys().next_back().copied().map(key_price);
    let best_ask = snapshot.asks.keys().next().copied().map(key_price);
    prop_assert_eq!(book.best_bid(), best_bid);
    prop_assert_eq!(book.best_ask(), best_ask);
    if let (Some(bid), Some(ask)) = (best_bid, best_ask) {
        prop_assert!(
            bid < ask,
            "book crossed or locked after matching: bid {} >= ask {}",
            bid,
            ask
        );
    }

    let depth = |levels: &Levels| -> Vec<(f64, f64)> {
        levels
            .iter()
            .map(|(&key, queue)| (key_price(key), queue.iter().map(|o| o.remaining).sum()))
            .collect()
    };
    let mut bid_depth = depth(&snapshot.bids);
    bid_depth.reverse();
    prop_assert_eq!(book.bid_depth(usize::MAX), bid_depth.clone());
    prop_assert_eq!(book.ask_depth(usize::MAX), depth(&snapshot.asks));
    let volume = |levels: &[(f64, f64)]| levels.iter().map(|level| level.1).sum::<f64>();
    prop_assert_eq!(book.total_bid_volume(), volume(&bid_depth));
    prop_assert_eq!(book.total_ask_volume(), volume(&depth(&snapshot.asks)));

    for queue in snapshot.bids.values().chain(snapshot.asks.values()) {
        for pair in queue.windows(2) {
            prop_assert!(
                pair[0].id < pair[1].id && pair[0].timestamp <= pair[1].timestamp,
                "queue not in arrival order: {:?}",
                queue
            );
        }
    }

    for (_, key, pos, order) in snapshot.orders() {
        prop_assert!(book.has_order(order.id));
        prop_assert_eq!(book.get_order_price(order.id), Some(key_price(key)));
        prop_assert_eq!(book.get_queue_position(order.id), Some(pos));
    }
    Ok(())
}

/// `submitted = resting + filled + cancelled + discarded` for every order ever
/// submitted, and no order is filled beyond its quantity.
fn check_conservation(
    ledger: &BTreeMap<u64, Entry>,
    snapshot: &Snapshot,
) -> Result<(), TestCaseError> {
    for (_, _, _, order) in snapshot.orders() {
        prop_assert!(
            ledger.contains_key(&order.id),
            "unknown order {} in the book",
            order.id
        );
    }
    for (&id, entry) in ledger {
        let resting = snapshot.remaining(id).unwrap_or(0.0);
        prop_assert!(
            entry.filled <= entry.submitted,
            "order {} overfilled: {:?}",
            id,
            entry
        );
        prop_assert_eq!(
            entry.submitted,
            resting + entry.filled + entry.cancelled + entry.discarded,
            "quantity of order {} not conserved ({:?}, resting {})",
            id,
            entry,
            resting
        );
    }
    Ok(())
}
