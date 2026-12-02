/*!
 * Percentage of Volume (POV) execution algorithm.
 *
 * A POV (a.k.a. "participation" or "inline") order trades a fixed fraction of
 * the market's traded volume until the parent quantity is done. Unlike TWAP or
 * VWAP it has no fixed schedule: it speeds up when the market is busy and
 * slows down when it is quiet, which keeps the order's footprint roughly
 * constant relative to everyone else's activity.
 *
 * # Algorithm
 *
 * On every step, given the market volume `V` observed for that step:
 *
 * ```text
 * slice = min(participation_rate * V, total_quantity - executed_quantity)
 * ```
 *
 * The slice is sent to the book as a market order and every fill is added to
 * `executed_quantity`. The order is finished once the executed quantity
 * reaches the total; there is no time limit.
 *
 * The participation rate is clamped to `[0, 1]` at construction, since
 * trading more than the whole market's volume is not a meaningful target.
 *
 * # Complexity
 *
 * - The scheduling logic is O(1) time and O(1) memory per step.
 * - Each step costs one `OrderBook::submit_market_order` call, which is
 *   O(L log L + F) for L resting price levels on the opposite side and F
 *   fills. That call dominates the cost of a step.
 */

use crate::simulation::orderbook::{OrderBook, Side, Trade};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
/// Execution state for a Percentage of Volume (POV) order.
pub struct PovState {
    /// Total quantity to be executed.
    pub total_quantity: f64,
    /// Quantity executed so far.
    pub executed_quantity: f64,
    /// Side of the market (Bid/Ask).
    pub side: Side,
    /// Target participation rate (0.0 to 1.0).
    pub participation_rate: f64,
}

impl PovState {
    /// Create a new POV execution state.
    pub fn new(quantity: f64, side: Side, participation_rate: f64) -> Self {
        Self {
            total_quantity: quantity,
            executed_quantity: 0.0,
            side,
            participation_rate: participation_rate.min(1.0).max(0.0),
        }
    }

    /// React to market volume by submitting a portion to the orderbook.
    ///
    /// `market_volume` is the volume traded by the whole market during this
    /// step. Returns the fills of the child market order (empty if the order
    /// is already complete, the volume is zero, or the book rejected it).
    pub fn step(&mut self, orderbook: &mut OrderBook, market_volume: f64) -> Vec<Trade> {
        let remaining_qty = self.total_quantity - self.executed_quantity;
        if remaining_qty <= 0.0 || market_volume <= 0.0 {
            return Vec::new();
        }

        // Target quantity is participation_rate of market volume
        let target_slice = market_volume * self.participation_rate;
        // Never send more than what is left of the parent order.
        let slice_qty = target_slice.min(remaining_qty);

        if slice_qty > 0.0 {
            match orderbook.submit_market_order(slice_qty, self.side) {
                Ok((_, trades)) => {
                    for trade in &trades {
                        self.executed_quantity += trade.quantity;
                    }
                    return trades;
                }
                Err(_e) => {
                    // Log error
                }
            }
        }
        Vec::new()
    }

    /// Check if the POV order is finished.
    pub fn is_finished(&self) -> bool {
        self.executed_quantity >= self.total_quantity
    }
}
