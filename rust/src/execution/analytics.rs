/*!
 * Execution Analytics
 *
 * Provides metrics for analyzing execution quality, including slippage,
 * market impact, and cost analysis.
 *
 * An `AnalyticsCalculator` is created with the *arrival price* (the benchmark
 * price when the parent order was decided) and the order side. Every child
 * fill is recorded with `add_trade`, and `generate_report` summarizes them:
 *
 * ```text
 * vwap        = sum(price_i * qty_i) / sum(qty_i)
 * is_per_unit = vwap - arrival   (buy)      arrival - vwap   (sell)
 * shortfall   = is_per_unit * sum(qty_i)
 * slippage    = is_per_unit / arrival * 10_000   (basis points)
 * ```
 *
 * The sign convention is the same for both sides: a positive shortfall or
 * slippage is a *cost* (paid more than arrival on a buy, received less on a
 * sell) and a negative one is price improvement.
 *
 * # Complexity
 *
 * - `add_trade` is amortized O(1).
 * - `generate_report` is O(n) time in the number of recorded trades and O(1)
 *   extra memory.
 * - The calculator stores every fill, so memory is O(n).
 */

use crate::simulation::orderbook::Side;
use serde::{Deserialize, Serialize};
use ts_rs::TS;

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
/// Metrics regarding a single execution sequence (parent order).
pub struct ExecutionReport {
    /// Total quantity executed.
    pub total_executed: f64,
    /// Volume-Weighted Average Price of execution.
    pub vwap: f64,
    /// Benchmark price at arrival (start of order).
    pub arrival_price: f64,
    /// Total execution cost relative to the arrival price, in quote currency.
    /// Positive is a cost and negative is price improvement, for both sides.
    pub implementation_shortfall: f64,
    /// Slippage in basis points relative to arrival price (positive is a cost).
    pub slippage_bps: f64,
}

/// A single child-order fill recorded for execution analytics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeRecord {
    /// Fill price.
    pub price: f64,
    /// Filled quantity.
    pub quantity: f64,
    /// Simulation step at which the fill happened.
    pub step: u64,
}

/// Accumulates the fills of one parent order and computes its
/// `ExecutionReport` against the arrival-price benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalyticsCalculator {
    /// Benchmark price at the moment the parent order was decided.
    pub arrival_price: f64,
    /// Side of the parent order; it sets the sign of the shortfall.
    pub side: Side,
    /// Every fill recorded so far, in the order it was added.
    pub trades: Vec<TradeRecord>,
}

impl AnalyticsCalculator {
    /// Create a calculator for a parent order on `side` with the given
    /// arrival (benchmark) price and no recorded fills.
    pub fn new(arrival_price: f64, side: Side) -> Self {
        Self {
            arrival_price,
            side,
            trades: Vec::new(),
        }
    }

    /// Record one fill of `quantity` at `price` during simulation `step`.
    pub fn add_trade(&mut self, price: f64, quantity: f64, step: u64) {
        self.trades.push(TradeRecord {
            price,
            quantity,
            step,
        });
    }

    /// Summarize all recorded fills into an `ExecutionReport`.
    ///
    /// With no fills (or only zero-quantity fills) every metric except
    /// `arrival_price` is reported as 0.
    pub fn generate_report(&self) -> ExecutionReport {
        let total_qty: f64 = self.trades.iter().map(|t| t.quantity).sum();

        if total_qty == 0.0 {
            return ExecutionReport {
                total_executed: 0.0,
                vwap: 0.0,
                arrival_price: self.arrival_price,
                implementation_shortfall: 0.0,
                slippage_bps: 0.0,
            };
        }

        let total_value: f64 = self.trades.iter().map(|t| t.price * t.quantity).sum();
        let vwap = total_value / total_qty;

        let is_per_unit = match self.side {
            Side::Bid => vwap - self.arrival_price,
            Side::Ask => self.arrival_price - vwap,
        };

        let total_is = is_per_unit * total_qty;

        // Slippage in BPS
        // (IS per unit / Arrival) * 10000
        let slippage_bps = (is_per_unit / self.arrival_price) * 10000.0;

        ExecutionReport {
            total_executed: total_qty,
            vwap,
            arrival_price: self.arrival_price,
            implementation_shortfall: total_is,
            slippage_bps,
        }
    }
}
