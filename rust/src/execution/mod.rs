/*!
 * Algorithmic Execution Engine
 *
 * Provides institutional-grade execution algorithms like TWAP, VWAP, and POV.
 *
 * A *parent* order (for example "buy 10,000 units over the next 100 steps")
 * is too large to send to the book in one go without moving the price. An
 * execution algorithm slices it into small *child* market orders, one per
 * simulation step, following a schedule:
 *
 * | Algorithm | Module | Slice size each step |
 * | :-- | :-- | :-- |
 * | TWAP | `twap` | remaining quantity / remaining steps, +/-10% jitter |
 * | VWAP | `vwap` | total quantity x this step's share of a volume profile |
 * | POV | `pov` | participation rate x observed market volume |
 * | IS | `is` | Almgren-Chriss style `sinh` curve, tilted by urgency |
 *
 * `analytics` measures the result (VWAP, implementation shortfall, slippage
 * against the arrival price).
 *
 * # Lifecycle
 *
 * `AlgoManager::submit` turns an `AlgoType` plus `AlgoParams` into an
 * `AlgoOrder` state machine. The host environment calls `AlgoManager::step`
 * once per simulation step; each active order sends at most one child order
 * and the fills of all of them are returned, so the caller can book them
 * into its own cash and positions (the algorithms only track the executed
 * quantity). Orders whose window has ended or whose quantity is fully filled
 * are then dropped.
 *
 * # Complexity
 *
 * For `A` active orders, `AlgoManager::step` costs `A` child-order
 * submissions plus an O(A) pass to drop finished orders. Each submission is
 * dominated by the book's matching cost, O(L log L + F) for `L` resting price
 * levels and `F` fills (see the `simulation::orderbook` docs). The per-step
 * scheduling arithmetic is O(1) for TWAP, POV and IS and O(D) for VWAP over a
 * `D`-step profile. Per-algorithm details are in each module's docs.
 */

pub mod analytics;
pub mod is;
pub mod pov;
pub mod twap;
pub mod vwap;

use serde::{Deserialize, Serialize};
use ts_rs::TS;

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
/// Type of execution algorithm.
pub enum AlgoType {
    /// Time-weighted Average Price.
    TWAP,
    /// Volume-weighted Average Price.
    VWAP,
    /// Percentage of Volume.
    POV,
    /// Implementation Shortfall.
    IS,
}

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
/// Parameters for creating an algorithmic order.
pub struct AlgoParams {
    /// Total quantity to execute.
    pub quantity: f64,
    /// Side of the market (Bid/Ask).
    pub side: Side,
    /// Optional duration in steps.
    pub duration_steps: Option<u64>,
    /// Optional urgency parameter (0.0 to 1.0).
    pub urgency: Option<f64>,
    /// Optional participation rate (0.0 to 1.0).
    pub participation_rate: Option<f64>,
}

use crate::execution::is::IsState;
use crate::execution::pov::PovState;
use crate::execution::twap::TwapState;
use crate::execution::vwap::VwapState;
use crate::simulation::orderbook::{OrderBook, Side, Trade};

/// Internal state of an active algorithmic order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AlgoOrder {
    /// TWAP execution state.
    TWAP(TwapState),
    /// VWAP execution state.
    VWAP(VwapState),
    /// POV execution state.
    POV(PovState),
    /// IS execution state.
    IS(IsState),
}

/// Manager for handling multiple concurrent algorithmic orders.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AlgoManager {
    /// List of currently active algorithmic orders.
    pub active_orders: Vec<AlgoOrder>,
}

impl AlgoManager {
    /// Submit a new algorithmic execution order.
    ///
    /// Missing parameters fall back to defaults: a 100-step window for TWAP,
    /// VWAP and IS, a 10% participation rate for POV and an urgency of 0.5
    /// for IS. VWAP always uses a flat volume profile here.
    pub fn submit(&mut self, algo_type: AlgoType, params: AlgoParams, start_step: u64) {
        let order = match algo_type {
            AlgoType::TWAP => AlgoOrder::TWAP(TwapState::new(
                params.quantity,
                params.side,
                start_step,
                params.duration_steps.unwrap_or(100),
            )),
            AlgoType::VWAP => AlgoOrder::VWAP(VwapState::new(
                params.quantity,
                params.side,
                start_step,
                params.duration_steps.unwrap_or(100),
                None, // Dynamic profile support can be added later
            )),
            AlgoType::POV => AlgoOrder::POV(PovState::new(
                params.quantity,
                params.side,
                params.participation_rate.unwrap_or(0.1),
            )),
            AlgoType::IS => AlgoOrder::IS(IsState::new(
                params.quantity,
                params.side,
                start_step,
                params.duration_steps.unwrap_or(100),
                params.urgency.unwrap_or(0.5),
            )),
        };
        self.active_orders.push(order);
    }

    /// Execute one simulation step for all active algorithmic orders.
    ///
    /// `market_volume` is the volume traded by the market during this step;
    /// only POV orders use it. Returns the fills of every child order sent
    /// this step, then removes orders that are finished.
    pub fn step(
        &mut self,
        current_step: u64,
        orderbook: &mut OrderBook,
        market_volume: f64,
    ) -> Vec<Trade> {
        let mut executed_trades = Vec::new();

        for algo in &mut self.active_orders {
            let trades = match algo {
                AlgoOrder::TWAP(state) => state.step(current_step, orderbook),
                AlgoOrder::VWAP(state) => state.step(current_step, orderbook),
                AlgoOrder::POV(state) => state.step(orderbook, market_volume),
                AlgoOrder::IS(state) => state.step(current_step, orderbook),
            };
            executed_trades.extend(trades);
        }

        // Remove finished orders
        self.active_orders.retain(|algo| match algo {
            AlgoOrder::TWAP(state) => !state.is_finished(current_step),
            AlgoOrder::VWAP(state) => !state.is_finished(current_step),
            AlgoOrder::POV(state) => !state.is_finished(),
            AlgoOrder::IS(state) => !state.is_finished(current_step),
        });

        executed_trades
    }
}
