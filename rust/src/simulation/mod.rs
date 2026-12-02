//! Core simulation engines and trading environments.
//!
//! This module provides the high-performance backtesting and simulation
//! infrastructure, including order books, reinforcement learning gym environments,
//! multi-asset trading simulators, and risk management systems.
//!
//! | Module | Role |
//! | :-- | :-- |
//! | `orderbook` | Central Limit Order Book (CLOB) matching engine |
//! | `gym` | Gymnasium-style single-asset RL environment |
//! | `multi_asset` | Multi-asset RL environment with shared cash |
//! | `multi_agent` | Background noise and momentum agents |
//! | `market_maker` | Inventory-skewed automated market maker |
//! | `spreads` | Multi-leg spread orders |
//! | `options` | Options market with Black-Scholes Greeks |
//! | `scenarios` | Stress-test scenarios and Monte Carlo paths |
//! | `risk` | Position sizing, drawdown and VaR limits |
//! | `circuit_breaker` | Volatility halts |
//! | `polymarket` | Prediction-market (CTF) simulation |
//! | `paper_trading` | Paper trading account state |
//!
//! Each module carries its own module-level documentation.

pub mod circuit_breaker;
pub mod gym;
pub mod market_maker;
pub mod multi_agent;
pub mod multi_asset;
pub mod options;
pub mod orderbook;
pub mod paper_trading;
pub mod polymarket;
pub mod risk;
pub mod scenarios;
pub mod spreads;
