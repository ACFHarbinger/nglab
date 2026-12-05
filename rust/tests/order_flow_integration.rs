//! Integration scenario: an order's life through the public simulation APIs.
//!
//! submit -> match -> fill -> position / P&L. Orders go into the `OrderBook`,
//! the returned `Trade`s are booked into a `PaperAccount` for each
//! counterparty, the accounts are marked to market, and the resulting equity
//! feeds the `RiskManager`. A last scenario drives the same loop through the
//! RL arena (`TradingEnv`), whose actions update position and P&L directly.
//!
//! Prices are whole, half or quarter units so every amount is exact in `f64`.

use std::collections::HashMap;

use nglab::simulation::gym::TradingEnv;
use nglab::simulation::orderbook::{Order, OrderBook, OrderType, Side, Trade};
use nglab::simulation::paper_trading::PaperAccount;
use nglab::simulation::risk::RiskManager;

const SYMBOL: &str = "ACME";
const START: f64 = 100_000.0;

/// Books every trade into both counterparties' accounts. `Trade::side` is the
/// taker's side, so the maker traded the opposite way.
fn settle(taker: &mut PaperAccount, maker: &mut PaperAccount, trades: &[Trade]) {
    for trade in trades {
        taker.apply_fill(SYMBOL, trade.quantity, trade.price, trade.side);
        maker.apply_fill(SYMBOL, trade.quantity, trade.price, trade.side.opposite());
    }
}

fn position(account: &PaperAccount) -> f64 {
    account.positions.get(SYMBOL).copied().unwrap_or(0.0)
}

/// Marks the account to `price` and returns its equity.
fn mark(account: &mut PaperAccount, price: f64) -> f64 {
    account.update_equity(&HashMap::from([(SYMBOL.to_string(), price)]));
    account.equity
}

/// `(maker, price, quantity)` of each trade.
fn fills(trades: &[Trade]) -> Vec<(u64, f64, f64)> {
    trades
        .iter()
        .map(|t| (t.maker_order_id, t.price, t.quantity))
        .collect()
}

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
        "{what}: expected {expected}, got {actual}"
    );
}

#[test]
fn round_trip_through_the_book_updates_positions_and_pnl() {
    let mut book = OrderBook::new();
    let mut alice = PaperAccount::new(START); // trader (taker)
    let mut bob = PaperAccount::new(START); // market maker
    let mut risk = RiskManager::with_defaults(START);

    // Bob quotes both sides; nothing crosses yet.
    book.set_timestamp(1);
    let (near_ask, t1) = book.submit_limit_order(100.00, 10.0, Side::Ask).unwrap();
    let (far_ask, t2) = book.submit_limit_order(100.50, 10.0, Side::Ask).unwrap();
    let (old_bid, t3) = book.submit_limit_order(99.00, 10.0, Side::Bid).unwrap();
    assert!(t1.is_empty() && t2.is_empty() && t3.is_empty());
    assert_eq!(book.spread(), Some(1.0));

    // Alice lifts the offer: best price first, then the next level.
    book.set_timestamp(2);
    let (entry, trades) = book.submit_limit_order(100.50, 15.0, Side::Bid).unwrap();
    assert_eq!(
        fills(&trades),
        vec![(near_ask, 100.00, 10.0), (far_ask, 100.50, 5.0)]
    );
    assert!(trades
        .iter()
        .all(|t| t.taker_order_id == entry && t.side == Side::Bid));
    assert!(!book.has_order(entry), "a fully filled order must not rest");
    assert!(!book.has_order(near_ask));
    assert_eq!(book.ask_depth(5), vec![(100.50, 5.0)]);
    assert_eq!(book.best_bid(), Some(99.00));

    settle(&mut alice, &mut bob, &trades);
    let cost = 10.0 * 100.00 + 5.0 * 100.50;
    assert_eq!(position(&alice), 15.0);
    assert_eq!(position(&bob), -15.0);
    assert_eq!(alice.balance, START - cost);
    assert_eq!(bob.balance, START + cost);

    // Mark to the mid: Alice paid up through the spread, so she is slightly down.
    let mid = book.mid_price().unwrap();
    assert_eq!(mid, 99.75);
    let alice_pnl = mark(&mut alice, mid) - START;
    let bob_pnl = mark(&mut bob, mid) - START;
    assert_eq!(alice_pnl, 15.0 * mid - cost);
    assert_eq!(alice_pnl, -6.25);
    assert_eq!(
        alice_pnl + bob_pnl,
        0.0,
        "P&L between counterparties is zero-sum"
    );

    risk.update(alice.equity);
    assert_close(
        risk.status().daily_pnl,
        -6.25 / START,
        "daily P&L after entry",
    );
    assert_close(
        risk.status().current_drawdown,
        6.25 / START,
        "drawdown after entry",
    );

    // The market moves up: Bob pulls his quotes and bids higher.
    book.set_timestamp(3);
    assert!(book.cancel_order(far_ask));
    assert!(book.cancel_order(old_bid));
    assert!(
        !book.cancel_order(far_ask),
        "an order can only be cancelled once"
    );
    assert_eq!(book.best_ask(), None);
    let (high_bid, _) = book.submit_limit_order(101.00, 10.0, Side::Bid).unwrap();
    let (next_bid, _) = book.submit_limit_order(100.75, 10.0, Side::Bid).unwrap();

    // Alice flattens with a market sell, walking down the bids.
    book.set_timestamp(4);
    let (exit, trades) = book.submit_market_order(15.0, Side::Ask).unwrap();
    assert_eq!(
        fills(&trades),
        vec![(high_bid, 101.00, 10.0), (next_bid, 100.75, 5.0)]
    );
    assert!(trades
        .iter()
        .all(|t| t.taker_order_id == exit && t.side == Side::Ask));
    assert_eq!(book.bid_depth(5), vec![(100.75, 5.0)]);

    settle(&mut alice, &mut bob, &trades);
    let proceeds = 10.0 * 101.00 + 5.0 * 100.75;
    assert_eq!(position(&alice), 0.0);
    assert_eq!(position(&bob), 0.0);
    assert_eq!(alice.balance, START - cost + proceeds);

    // Flat accounts: equity is cash at any mark, and P&L is fully realized.
    let mark_price = book.best_bid().unwrap();
    let alice_pnl = mark(&mut alice, mark_price) - START;
    let bob_pnl = mark(&mut bob, mark_price) - START;
    assert_eq!(alice.equity, alice.balance);
    assert_eq!(alice_pnl, proceeds - cost);
    assert_eq!(alice_pnl, 11.25);
    assert_eq!(alice_pnl + bob_pnl, 0.0);

    risk.update(alice.equity);
    assert_close(
        risk.status().daily_pnl,
        11.25 / START,
        "daily P&L after exit",
    );
    assert_eq!(
        risk.status().current_drawdown,
        0.0,
        "a new equity peak has no drawdown"
    );
    assert!(!risk.should_halt_trading());
}

#[test]
fn resting_remainder_is_filled_later_as_maker() {
    let mut book = OrderBook::new();
    let mut alice = PaperAccount::new(START);
    let mut bob = PaperAccount::new(START);

    book.set_timestamp(1);
    let (offer, _) = book.submit_limit_order(50.00, 5.0, Side::Ask).unwrap();

    // Alice bids for more than is offered: partial fill, the rest rests.
    book.set_timestamp(2);
    let (bid, trades) = book.submit_limit_order(50.00, 20.0, Side::Bid).unwrap();
    assert_eq!(fills(&trades), vec![(offer, 50.00, 5.0)]);
    settle(&mut alice, &mut bob, &trades);
    assert!(book.has_order(bid));
    assert_eq!(book.get_queue_position(bid), Some(0));
    assert_eq!(book.bid_depth(5), vec![(50.00, 15.0)]);
    assert_eq!(book.best_ask(), None);
    assert_eq!(position(&alice), 5.0);

    // Bob later sells into Alice's resting bid; she is now the maker.
    book.set_timestamp(3);
    let (_, trades) = book.submit_market_order(15.0, Side::Ask).unwrap();
    assert_eq!(fills(&trades), vec![(bid, 50.00, 15.0)]);
    settle(&mut bob, &mut alice, &trades);
    assert!(!book.has_order(bid));
    assert_eq!(book.best_bid(), None);

    // 20 bought at 50: 5 as taker, 15 as maker.
    assert_eq!(position(&alice), 20.0);
    assert_eq!(position(&bob), -20.0);
    assert_eq!(alice.balance, START - 20.0 * 50.00);
    assert_eq!(mark(&mut alice, 52.00) - START, 20.0 * 2.00);
    assert_eq!(mark(&mut bob, 52.00) - START, -20.0 * 2.00);
}

#[test]
fn paper_orders_fill_against_book_quotes_and_persist() {
    let mut book = OrderBook::new();
    book.submit_limit_order(99.00, 10.0, Side::Bid).unwrap();
    book.submit_limit_order(101.00, 10.0, Side::Ask).unwrap();

    let mut account = PaperAccount::new(10_000.0);
    account.submit_order(Order::new(1, 100.00, 4.0, Side::Bid, OrderType::Limit, 0));

    // Not marketable while the best ask is above the limit.
    account.check_fills(SYMBOL, &book);
    assert_eq!(account.orders.len(), 1);
    assert_eq!(position(&account), 0.0);
    assert_eq!(account.balance, 10_000.0);

    // A cheaper offer arrives: the paper bid fills at the best ask.
    book.submit_limit_order(100.00, 5.0, Side::Ask).unwrap();
    account.check_fills(SYMBOL, &book);
    assert!(account.orders.is_empty(), "filled paper orders are removed");
    assert_eq!(position(&account), 4.0);
    assert_eq!(account.balance, 10_000.0 - 4.0 * 100.00);
    assert_eq!(mark(&mut account, 100.00), 10_000.0);

    // Exit with a paper sell at the best bid: a realized loss of the spread.
    account.submit_order(Order::new(2, 99.00, 4.0, Side::Ask, OrderType::Limit, 0));
    account.check_fills(SYMBOL, &book);
    assert!(account.orders.is_empty());
    assert_eq!(position(&account), 0.0);
    assert_eq!(account.balance, 10_000.0 - 4.0 * 1.00);
    assert_eq!(mark(&mut account, 100.00), account.balance);

    // The account state survives a save / load round trip.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("paper_account.json");
    let path = path.to_str().unwrap();
    account.save(path).unwrap();
    let restored = PaperAccount::load(path).unwrap();
    assert_eq!(restored.balance, account.balance);
    assert_eq!(restored.equity, account.equity);
    assert_eq!(restored.positions, account.positions);
    assert!(restored.orders.is_empty());
}

#[test]
fn arena_actions_update_position_cash_and_pnl() {
    const HOLD: i32 = 0;
    const BUY: i32 = 1;
    const SELL: i32 = 2;
    let fee = 0.001;

    let mut env = TradingEnv::new(START, fee, 5, 100, false, Some(7));
    env.load_prices(vec![100.0; 20]);
    env.reset_rs();
    assert_eq!(env.current_position(), 0.0);
    assert_eq!(env.portfolio_value(), START);

    // A buy spends a tenth of the starting capital plus the fee.
    let notional = START * 0.1;
    let (_, _, terminated, _, info) = env.step_rs(BUY);
    assert!(!terminated);
    assert_close(info.position, notional / 100.0, "position after buy");
    assert_close(info.cash, START - notional * (1.0 + fee), "cash after buy");
    assert_close(
        info.portfolio_value,
        info.cash + info.position * 100.0,
        "equity identity",
    );
    assert_close(info.pnl, -notional * fee, "P&L after buy");
    assert_eq!(env.current_position(), info.position);

    // Holding at a flat price changes nothing.
    let (_, _, _, _, held) = env.step_rs(HOLD);
    assert_eq!(held.position, info.position);
    assert_eq!(held.cash, info.cash);
    assert_close(held.pnl, info.pnl, "P&L while holding");

    // Selling the whole position pays the fee again; P&L is two fees.
    let (_, _, _, _, info) = env.step_rs(SELL);
    assert_close(info.position, 0.0, "position after sell");
    assert_close(info.cash, START - 2.0 * notional * fee, "cash after sell");
    assert_close(info.pnl, -2.0 * notional * fee, "P&L after round trip");
    assert_close(info.portfolio_value, info.cash, "flat equity is cash");
    assert_eq!(info.total_steps, 3);
}
