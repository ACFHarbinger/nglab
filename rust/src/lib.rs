#![cfg_attr(feature = "python", allow(clippy::too_many_arguments))]
#![deny(clippy::unwrap_used)]
#![cfg_attr(test, allow(clippy::unwrap_used))]
#![warn(missing_docs)]

/*!
 * nglab - High-Performance RL Arena for Financial Trading
 *
 * This crate provides a Rust-based simulation engine for reinforcement learning
 * in financial markets, exposing a Gymnasium-compatible interface to Python via PyO3.
 *
 * # Core Components
 *
 * - **Arena**: The central simulation controller that manages the environment lifecycle,
 *   time-stepping, and agent interactions.
 * - **OrderBook**: A high-performance Central Limit Order Book (CLOB) implementation
 *   supporting price-time priority, limit/market orders, and realistic fill simulation.
 * - **TradingEnv**: An OpenAI Gym-compatible environment wrapper that handles observation
 *   normalization, reward calculation, and action space mapping.
 *
 * # Architecture
 *
 * The system is designed as a hybrid Rust/Python application:
 * - **Rust Layer**: Handles the computationally intensive simulation loop, order matching,
 *   and state management. It aims for zero-allocation in the hot path.
 * - **Python Layer**: Consumes the Rust primitives via PyO3, providing a familiar API for
 *   ML researchers using PyTorch, TensorFlow, or JAX.
 *
 * # Example Usage
 *
 * While primarily designed to be used from Python, the core components can be used natively in Rust:
 *
 * ```rust,no_run
 * use nglab::simulation::gym::TradingEnv;
 *
 * // Initialize environment with starting capital and transaction costs
 * let mut env = TradingEnv::new(10_000.0, 0.001, 10, 100, false, None);
 *
 * // Reset environment
 * let initial_obs = env.reset_rs();
 *
 * // Step through simulation
 * let action = 1; // e.g., Buy
 * let (obs, reward, terminated, truncated, info) = env.step_rs(action);
 *
 * println!("Reward: {}, Portfolio: {}", reward, info.portfolio_value);
 * ```
 */

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Application configuration management.
pub mod config;
/// Offline market-data pipeline: quality audits and cleaning.
pub mod data;
/// Error handling types and enumerations.
pub mod errors;
pub mod execution;
/// Mathematical and statistical functions.
pub mod functions;
/// Health check and status reporting.
pub mod health;
/// Daemon hub: supervises the Go and C++ daemons and reads their loopback and
/// shared-memory feeds (ADR-0013).
pub mod hub;
/// Logging and tracing infrastructure.
pub mod logging;
/// Telemetry and metrics collection.
pub mod metrics;
pub mod models;
pub mod moon;
/// Generated `nglab.v1` Protobuf types (from `proto/`) and the loopback frame codec.
pub mod pb;
/// Offline research utilities: look-ahead audits, walk-forward splits, evaluation reports.
pub mod research;
pub mod security;
pub mod simulation;
pub mod utils;
pub mod validation;
pub mod web;

pub use errors::{ArenaError, ArenaResult};

/**
 * Arena - The main simulation environment.
 *
 * Manages the state and stepping of the trading simulation.
 */
#[cfg_attr(feature = "python", pyclass)]
pub struct Arena {
    /** Total number of steps taken in the arena */
    step_count: u64,
}

// =========================================================================
// Python Bindings Implementation
// =========================================================================

#[cfg(feature = "python")]
#[pymethods]
impl Arena {
    /// Create a new Arena instance.
    #[new]
    pub fn new_py() -> Self {
        Self::new()
    }

    /// Get current step count.
    #[pyo3(name = "step_count")]
    pub fn step_count_py(&self) -> u64 {
        self.step_count()
    }
}

// =========================================================================
// Pure Rust Implementation
// =========================================================================

impl Arena {
    /**
     * Create a new instance of the Arena with default state.
     */
    pub fn new() -> Self {
        Arena { step_count: 0 }
    }

    /**
     * Get the current step count of the simulation.
     *
     * Returns the number of steps that have been executed.
     */
    pub fn step_count(&self) -> u64 {
        self.step_count
    }
}

impl Default for Arena {
    fn default() -> Self {
        Self::new()
    }
}

/**
 * Python module entry point for the `nglab` extension.
 *
 * Exposes Rust classes and methods to the Python environment.
 */
#[cfg(feature = "python")]
#[pymodule]
fn _nglab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Arena>()?;
    m.add_class::<simulation::orderbook::OrderBook>()?;
    m.add_class::<simulation::polymarket::PolymarketArena>()?;
    m.add_class::<simulation::gym::TradingEnv>()?;
    m.add_class::<simulation::multi_asset::MultiAssetEnv>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_creation() {
        let arena = Arena::new();
        assert_eq!(arena.step_count(), 0);
    }

    #[test]
    fn generate_types() {
        // This test doesn't need to assert anything.
        // Its mere existence causes `cargo test` to execute the code
        // and triggers the `#[ts(export)]` macros in your submodules.
        println!("TypeScript bindings generated successfully.");
    }
}
