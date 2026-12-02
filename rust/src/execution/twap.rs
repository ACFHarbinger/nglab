/*!
 * Time-Weighted Average Price (TWAP) execution algorithm.
 *
 * TWAP spreads a parent order evenly over a fixed window of simulation steps
 * `[start_step, end_step)`, so the average fill price tracks the
 * time-weighted average of the market over that window. It is the simplest
 * schedule and needs no volume forecast.
 *
 * # Algorithm
 *
 * On every step inside the window:
 *
 * ```text
 * remaining_qty   = total_quantity - executed_quantity
 * remaining_steps = end_step - current_step
 * base_slice      = remaining_qty / remaining_steps
 * slice           = clamp(base_slice * (1 + u), 0, remaining_qty),  u ~ U(-0.1, 0.1)
 * ```
 *
 * The slice is sent to the book as a market order.
 *
 * Why re-divide the *remaining* quantity by the *remaining* steps instead of
 * using a fixed `total / duration`? A slice that under-fills (thin book) or
 * is jittered down is then caught up automatically on later steps (except on
 * the last step; see the limitations below).
 *
 * Why the +/-10% jitter? Perfectly regular child orders are easy for other
 * participants to detect and trade ahead of. A small random size change makes
 * the footprint less predictable.
 *
 * # Known limitations
 *
 * - On the last step of the window `remaining_steps == 1`, so a negative
 *   jitter leaves up to ~10% of that final slice unexecuted, and
 *   `is_finished` then retires the order at `end_step` with the residual
 *   still open.
 * - The jitter draws from the global `rand::random` generator, not from a
 *   seeded RNG, so TWAP fills are not reproducible from an environment seed.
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
/// Execution state for a TWAP order.
pub struct TwapState {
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
}

impl TwapState {
    /// Create a new TWAP execution state.
    pub fn new(quantity: f64, side: Side, start_step: u64, duration: u64) -> Self {
        Self {
            total_quantity: quantity,
            executed_quantity: 0.0,
            start_step,
            end_step: start_step + duration,
            side,
        }
    }

    /// Perform one execution step for the TWAP order.
    ///
    /// Does nothing outside the `[start_step, end_step)` window. Returns the
    /// fills of the child market order (empty if nothing was sent or the book
    /// rejected it).
    pub fn step(&mut self, current_step: u64, orderbook: &mut OrderBook) -> Vec<Trade> {
        if current_step < self.start_step || current_step >= self.end_step {
            return Vec::new();
        }

        let remaining_steps = self.end_step - current_step;
        let remaining_qty = self.total_quantity - self.executed_quantity;

        if remaining_steps == 0 || remaining_qty <= 0.0 {
            return Vec::new();
        }

        // Random jitter to avoid detection - slice size varies slightly
        let base_slice = remaining_qty / remaining_steps as f64;
        let jitter = (rand::random::<f64>() - 0.5) * 0.2 * base_slice; // +/- 10% jitter
        let slice_qty = (base_slice + jitter).min(remaining_qty).max(0.0);

        if slice_qty > 0.0 {
            // Execute as Market Order for simplicity in this implementation
            match orderbook.submit_market_order(slice_qty, self.side) {
                Ok((_, trades)) => {
                    for trade in &trades {
                        self.executed_quantity += trade.quantity;
                    }
                    return trades;
                }
                Err(_e) => {
                    // Log or handle error
                }
            }
        }
        Vec::new()
    }

    /// Check if the TWAP order is finished.
    pub fn is_finished(&self, current_step: u64) -> bool {
        current_step >= self.end_step || self.executed_quantity >= self.total_quantity
    }
}
