//! Offline research utilities for backtest correctness and evaluation.
//!
//! Python remains the strategy brain (the `python/` submodule). These helpers
//! live in the Rust simulation crate so historical replay, walk-forward
//! splits, look-ahead audits and evaluation reports can be checked *before*
//! a series is handed to an agent — without touching live brokerage code.
//!
//! | Module | Role |
//! | :-- | :-- |
//! | [`leakage`] | Look-ahead / train-test overlap detectors |
//! | [`splits`] | Purged expanding walk-forward CV (López de Prado style) |
//! | [`report`] | Episode evaluation report (Sharpe, Sortino, Calmar, VaR, …) |

pub mod leakage;
pub mod report;
pub mod splits;

pub use leakage::{
    assert_causal_observation, check_feature_label_alignment, require_causal_observation,
    LeakageError, LeakageKind,
};
pub use report::BacktestReport;
pub use splits::{check_split, expanding_walk_forward, SplitAudit, TimeSplit, WalkForwardConfig};
