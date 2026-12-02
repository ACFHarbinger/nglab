/*!
 * Volume-Weighted Average Price (VWAP) execution algorithm.
 *
 * VWAP splits a parent order across a fixed window of steps in proportion to
 * an expected (historical) volume profile. Trading more when the market is
 * expected to be busy keeps the order's share of each step's volume roughly
 * constant, so the average fill price tracks the market's VWAP benchmark.
 *
 * # Algorithm
 *
 * With profile weights `w[0..D)` for a window of `D` steps, on step
 * `i = current_step - start_step`:
 *
 * ```text
 * target = total_quantity * w[i] / sum(w)
 * slice  = clamp(target, 0, total_quantity - executed_quantity)
 * ```
 *
 * The slice is sent to the book as a market order. When no profile is given
 * the weights default to a flat profile of `duration` ones, which makes VWAP
 * behave like an un-jittered TWAP.
 *
 * # Known limitations
 *
 * - Each slice is a fixed fraction of the *total* quantity, so a slice that
 *   under-fills on a thin book is not rescheduled onto later steps. The order
 *   can reach `end_step` with quantity still unexecuted.
 * - Steps whose index falls past the end of a profile shorter than the
 *   window send nothing.
 * - An all-zero profile makes the target `0/0 = NaN`, and `f64::min` in the
 *   clamp then resolves it to the whole remaining quantity in one slice.
 *
 * # Complexity
 *
 * - Each step re-sums the profile, so scheduling is O(D) per step and O(D^2)
 *   over the life of the order. Memory is O(D) for the stored profile.
 * - Each step also costs one `OrderBook::submit_market_order` call, which is
 *   O(L log L + F) for L resting price levels on the opposite side and F
 *   fills.
 */

use crate::simulation::orderbook::{OrderBook, Side, Trade};
use serde::{Deserialize, Serialize};
use ts_rs::TS;

#[derive(Debug, Clone, Serialize, Deserialize, TS)]
#[ts(export)]
/// Execution state for a VWAP order.
pub struct VwapState {
    /// Total quantity to be executed.
    pub total_quantity: f64,
    /// Quantity executed so far.
    pub executed_quantity: f64,
    /// Simulation step when the order started.
    pub start_step: u64,
    /// Simulation step when the order should end.
    pub end_step: u64,
    /// Side of the market (Bid/Ask).
    pub side: Side,
    /// Historical or expected volume profile: one relative weight per step
    /// of the window. Weights are normalized by their sum at each step, so
    /// they do not need to add up to 1.
    pub volume_profile: Vec<f64>,
}

impl VwapState {
    /// Create a new VWAP execution state.
    ///
    /// `profile` holds one relative volume weight per step of the window; it
    /// does not need to be normalized. `None` selects a flat profile of
    /// `duration` equal weights.
    pub fn new(
        quantity: f64,
        side: Side,
        start_step: u64,
        duration: u64,
        profile: Option<Vec<f64>>,
    ) -> Self {
        let end_step = start_step + duration;
        let volume_profile = profile.unwrap_or_else(|| vec![1.0; duration as usize]); // Default to uniform

        Self {
            total_quantity: quantity,
            executed_quantity: 0.0,
            start_step,
            end_step,
            side,
            volume_profile,
        }
    }

    /// Perform one execution step for the VWAP order based on the volume profile.
    pub fn step(&mut self, current_step: u64, orderbook: &mut OrderBook) -> Vec<Trade> {
        if current_step < self.start_step || current_step >= self.end_step {
            return Vec::new();
        }

        let step_idx = (current_step - self.start_step) as usize;
        if step_idx >= self.volume_profile.len() {
            return Vec::new();
        }

        let total_expected_vol: f64 = self.volume_profile.iter().sum();
        let current_step_vol = self.volume_profile[step_idx];

        let target_qty = (current_step_vol / total_expected_vol) * self.total_quantity;
        let remaining_qty = self.total_quantity - self.executed_quantity;
        let slice_qty = target_qty.min(remaining_qty).max(0.0);

        if slice_qty > 0.0 {
            if let Ok((_, trades)) = orderbook.submit_market_order(slice_qty, self.side) {
                for trade in &trades {
                    self.executed_quantity += trade.quantity;
                }
                return trades;
            }
        }
        Vec::new()
    }

    /// Check if the VWAP order is finished.
    pub fn is_finished(&self, current_step: u64) -> bool {
        current_step >= self.end_step || self.executed_quantity >= self.total_quantity
    }
}
