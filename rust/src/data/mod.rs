//! Offline market-data pipeline: quality audits and cleaning.
//!
//! Research-only. This module never talks to a live brokerage; it inspects
//! historical OHLCV / close series before they are fed into a backtest or the
//! gym environment.
//!
//! | Module | Role |
//! | :-- | :-- |
//! | [`quality`] | Read-only audit: NaN/Inf, non-positive prices, OHLC
//!   inconsistencies, timestamp errors, gaps, return outliers |
//! | [`clean`] | Deterministic repairs: sort, drop bad bars, repair high/low,
//!   optional gap fill and return winsorization |
//!
//! [`TradingEnv::load_prices_checked`](crate::simulation::gym::TradingEnv::load_prices_checked)
//! runs the audit and refuses a series with blocking issues.

pub mod clean;
pub mod quality;

pub use clean::{clean_closes, clean_ohlcv, CleanPolicy, CleanedOhlcv};
pub use quality::{
    audit_closes, audit_ohlcv, DataQualityReport, OhlcvBar, QualityIssue, QualityIssueKind,
    Severity,
};
