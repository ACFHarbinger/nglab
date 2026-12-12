/*!
 * Gymnasium-compatible trading environment
 *
 * Implements the standard RL interface (reset, step) with:
 * - A discrete action space (hold / buy / sell)
 * - Normalized observations, returned to Python as numpy arrays
 * - A risk-adjusted reward (return minus cost and drawdown penalties)
 *
 * # Observation design
 *
 * A `lookback x 6` matrix (row-major), one row per past step:
 *
 * | Column | Feature | Why |
 * | :-- | :-- | :-- |
 * | 0 | price / first price of the series | scale-free, so one policy works across assets and price levels |
 * | 1 | simple return versus the previous price | stationary signal; raw prices are not |
 * | 2 | volume | placeholder, always 0 (no volume data yet) |
 * | 3 | order-book imbalance in `[-1, 1]` | short-term pressure from the simulated book |
 * | 4 | position / initial capital | exposure (note: units of position over dollars of capital) |
 * | 5 | cash / initial capital | remaining buying power |
 *
 * Columns 3-5 are the *current* values, repeated in every row; only columns
 * 0-1 vary along the lookback window. Rows that would fall past the end of
 * the price series stay 0. The window is causal: it is
 * `[current_step - lookback, current_step)`, so the bar the next action
 * executes against (`prices[current_step]`) is never in the observation.
 * Every value goes through `SafeFloat`, which maps NaN to 0 and infinities
 * to the finite extremes, so one bad tick cannot feed non-finite inputs to
 * the network.
 *
 * # Reward design
 *
 * ```text
 * reward = 100 * return - 100 * fee / initial_capital - 0.1 * drawdown
 * ```
 *
 * - `return` is the one-step change in portfolio value. Scaling by 100
 *   (percent) brings typical per-step rewards much closer to unit magnitude
 *   than raw fractional returns, which RL optimizers handle better.
 * - The fee term penalizes trading. The fee has already been deducted from
 *   cash and so is also inside `return`; this term charges it a second time,
 *   making over-trading cost more than the true fee.
 * - `drawdown` is the fraction below the peak portfolio value, where the
 *   peak is rebuilt by compounding the stored per-step returns. With weight
 *   0.1 it adds at most 0.1 per step, small next to the return term (a 1%
 *   move is worth 1.0).
 *
 * An episode terminates when portfolio value reaches 0 or the price series
 * runs out, and truncates after `max_steps` steps.
 */

#[cfg_attr(not(feature = "python"), allow(unused_imports))]
use crate::errors::{ArenaError, ArenaResult};
use crate::functions::math::{safe_div, SafeFloat};
use crate::simulation::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
use crate::simulation::multi_agent::{AgentManager, MomentumAgent, NoiseAgent};
use crate::simulation::orderbook::{OrderBook, Side};
use crate::simulation::risk::{RiskManager, RiskStatus};
#[cfg(feature = "python")]
use numpy::{PyArray2, ToPyArray};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use rand::SeedableRng;
use smallvec::SmallVec;
#[cfg(feature = "python")]
use tracing::info;
use tracing::{debug, instrument};

/**
 * Action space types for the agent.
 */
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionType {
    /** Hold current position */
    Hold = 0,
    /** Buy (long) */
    Buy = 1,
    /** Sell: reduce or close a long position. Shorting is not supported, so
     * with no position this does nothing. */
    Sell = 2,
}

impl From<i32> for ActionType {
    fn from(value: i32) -> Self {
        match value {
            0 => ActionType::Hold,
            1 => ActionType::Buy,
            2 => ActionType::Sell,
            _ => ActionType::Hold,
        }
    }
}

/**
 * Step result returned to high-level callers (e.g., Python).
 *
 * Bundles the new observation, the reward received for the action,
 * and flags indicating if the episode has finished.
 *
 * # Fields
 *
 * * `observation` - Vector of feature values for the new state.
 * * `reward` - Scaled reward value (e.g., risk-adjusted return).
 * * `terminated` - True if the agent reached a terminal state (e.g., bankruptcy).
 * * `truncated` - True if the simulation was cut short (e.g., time limit).
 * * `info` - Additional diagnostic metadata.
 */
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StepResult {
    /// Vector of feature values for the new state
    pub observation: Vec<f64>,
    /// Scaled reward value
    pub reward: f64,
    /// Whether the agent reached a terminal state
    pub terminated: bool,
    /// Whether the simulation was truncated
    pub truncated: bool,
    /// Additional diagnostic metadata
    pub info: StepInfo,
}

/**
 * Additional metrics and diagnostics for each step.
 */
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct StepInfo {
    /// Total mark-to-market portfolio value
    pub portfolio_value: f64,
    /// Current net position
    pub position: f64,
    /// Remaining cash balance
    pub cash: f64,
    /// Current rolling Sharpe ratio
    pub sharpe_ratio: f64,
    /// Total count of steps in the episode
    pub total_steps: u64,
    /// Cumulative P&L
    pub pnl: f64,
    /// Return percentage
    pub return_pct: f64,
    /// Current drawdown
    pub drawdown: f64,
    /// Maximum drawdown
    pub max_drawdown: f64,
    /// Rolling volatility
    pub volatility: f64,
}

/// Pre-allocated observation buffer for zero-allocation hot path.
/// Uses a fixed-size array internally to avoid heap allocations.
pub struct ObservationBuffer {
    data: Vec<f64>,
    shape: (usize, usize),
}

impl ObservationBuffer {
    /// Creates a new observation buffer for a given feature count and lookback window.
    pub fn new(features: usize, lookback: usize) -> Self {
        ObservationBuffer {
            data: vec![0.0; features * lookback],
            shape: (lookback, features),
        }
    }

    /// Update a single row of observations. Zero-copy when possible.
    #[inline]
    pub fn update(&mut self, row: usize, values: &[f64]) {
        let start = row * self.shape.1;
        let end = start + values.len().min(self.shape.1);
        self.data[start..end].copy_from_slice(&values[..end - start]);
    }

    /// Get the underlying data as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Reset buffer to zeros.
    #[inline]
    pub fn reset(&mut self) {
        self.data.fill(0.0);
    }

    /// Clone data into a new Vec (for Python interop).
    pub fn to_vec(&self) -> Vec<f64> {
        self.data.clone()
    }
}

/// Stack-allocated returns history (avoids heap for typical window sizes).
type ReturnsHistory = SmallVec<[f64; 64]>;

/**
 * Trading environment with Gymnasium interface.
 *
 * Wraps market simulation logic into a standard RL format suitable for training agents.
 * It manages the interaction between the agent (action) and the market (order book),
 * computing rewards and updating state variables.
 *
 * # Features
 *
 * - **Observations**: Built in a reusable buffer, returned to Python as
 *   numpy arrays (see the module docs for the feature layout).
 * - **Reward**: Percent return minus a fee penalty and a drawdown penalty
 *   (see the module docs).
 * - **Market Simulation**: Integrated with `OrderBook` for realistic execution.
 *
 * # Fields
 *
 * * `orderbook` - The central limit order book managing market liquidity.
 * * `position` - Current net position (positive for long, negative = short).
 * * `cash` - Available cash balance for trading.
 * * `portfolio_value` - Total account equity (Cash + Mark-to-Market Position).
 * * `step_count` - Current time step in the episode.
 */
#[cfg_attr(feature = "python", pyclass)]
pub struct TradingEnv {
    /** Order book for simulation */
    pub orderbook: OrderBook,
    /** Price history for backtesting */
    prices: Vec<f64>,
    /** Current step index */
    current_step: usize,
    /** Current position (positive = long, negative = short) */
    position: f64,
    /** Current cash balance */
    cash: f64,
    /** Initial capital */
    initial_capital: f64,
    /** Transaction cost rate */
    transaction_cost: f64,
    /** Lookback window for observations */
    lookback: usize,
    /** Number of features per timestep */
    num_features: usize,
    /** Returns history for Sharpe calculation (stack-allocated for small windows) */
    returns: ReturnsHistory,
    /** Previous portfolio value for return calculation */
    prev_portfolio_value: f64,
    /** Maximum steps before truncation */
    max_steps: usize,
    /** Total steps taken */
    total_steps: u64,
    /** Rerun logger for visualization */
    logger: crate::utils::visualizer::RerunLogger,
    /** Pre-allocated observation buffer */
    obs_buffer: ObservationBuffer,
    /** Random number generator for reproducibility */
    rng: StdRng,
    /** Risk manager for monitoring and enforcing risk limits */
    risk_manager: RiskManager,
    /** Circuit breaker for market volatility protection */
    circuit_breaker: CircuitBreaker,
    /** Manager for automated trading agents */
    agent_manager: AgentManager,
    /** Manager for algorithmic execution orders */
    pub algo_manager: crate::execution::AlgoManager,
    /** Automated market making agent */
    pub market_maker: crate::simulation::market_maker::MarketMaker,
    /** Active multi-leg spread orders */
    pub spread_orders: Vec<crate::simulation::spreads::SpreadOrder>,
    /** Maximum drawdown tracked */
    max_drawdown: f64,
}

// =========================================================================
// Python Bindings Implementation
// =========================================================================

#[cfg(feature = "python")]
#[pymethods]
impl TradingEnv {
    /// Create a new TradingEnv instance (Python API).
    #[new]
    #[pyo3(signature = (initial_capital=10000.0, transaction_cost=0.001, lookback=30, max_steps=1000, enable_logging=true, seed=None))]
    pub fn new_py(
        initial_capital: f64,
        transaction_cost: f64,
        lookback: usize,
        max_steps: usize,
        enable_logging: bool,
        seed: Option<u64>,
    ) -> Self {
        Self::new(
            initial_capital,
            transaction_cost,
            lookback,
            max_steps,
            enable_logging,
            seed,
        )
    }

    /** Load historical price data */
    pub fn load_prices_py(&mut self, prices: Vec<f64>) {
        self.load_prices(prices);
    }

    /// Submit an algorithmic order (Python API).
    #[pyo3(name = "submit_algo_order_py")]
    #[allow(clippy::too_many_arguments)]
    pub fn submit_algo_order_py(
        &mut self,
        _asset: String, // Ignored in single-asset env
        side_idx: i32,
        quantity: f64,
        duration: u64,
        algo_type_str: String,
        urgency: Option<f64>,
        participation_rate: Option<f64>,
    ) {
        let side = if side_idx == 0 { Side::Bid } else { Side::Ask };
        let algo_type = match algo_type_str.as_str() {
            "TWAP" => crate::execution::AlgoType::TWAP,
            "VWAP" => crate::execution::AlgoType::VWAP,
            "POV" => crate::execution::AlgoType::POV,
            "IS" => crate::execution::AlgoType::IS,
            _ => crate::execution::AlgoType::TWAP,
        };

        let params = crate::execution::AlgoParams {
            quantity,
            side,
            duration_steps: Some(duration),
            urgency,
            participation_rate,
        };
        self.algo_manager
            .submit(algo_type, params, self.total_steps);
    }

    /** Reset the environment */
    #[pyo3(signature = (seed=None, options=None))]
    #[instrument(skip(self, py), fields(step = self.total_steps))]
    pub fn reset<'py>(
        &mut self,
        py: Python<'py>,
        seed: Option<u64>,
        options: Option<Py<PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Py<PyAny>)> {
        if let Some(s) = seed {
            info!("Resetting environment with seed: {}", s);
            self.set_seed(s);
        } else {
            info!("Resetting environment with existing seed");
        }
        self.reset_rs();

        let obs = self.get_observation(py)?;
        let info = PyDict::new(py).into();
        Ok((obs, info))
    }

    /** Take a step in the environment.
     *
     * Note: unlike `step_rs`, this path does not check the circuit breaker
     * and does not run order expiry, the background agents, algorithmic
     * orders, the market maker or spread orders. */
    #[allow(clippy::type_complexity)]
    #[instrument(skip(self, py), fields(step = self.total_steps, action = action))]
    pub fn step<'py>(
        &mut self,
        py: Python<'py>,
        action: i32,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, f64, bool, bool, Py<PyAny>)> {
        let action_type = ActionType::from(action);
        let lookback = self.lookback;
        let num_features = self.num_features;

        debug!("Executing action: {:?}", action_type);

        let trade_cost = self.execute_action(action_type)?;
        self.current_step += 1;
        self.total_steps += 1;

        let portfolio_value = self.portfolio_value();
        let returns = safe_div(
            portfolio_value - self.prev_portfolio_value,
            self.prev_portfolio_value,
            0.0,
        );
        self.returns.push(returns);
        self.prev_portfolio_value = portfolio_value;

        // Update risk manager
        self.risk_manager.update(portfolio_value);

        let reward = self.calculate_reward(returns, trade_cost);
        let terminated =
            portfolio_value <= 0.0 || self.current_step >= self.prices.len().saturating_sub(1);
        let truncated = self.current_step.saturating_sub(self.lookback) >= self.max_steps;

        let obs_data = self.generate_observation_data();

        let (current_drawdown, _) = self.calculate_drawdown();
        self.max_drawdown = self.max_drawdown.max(current_drawdown);

        let pnl = self.portfolio_value() - self.initial_capital;
        let return_pct = safe_div(pnl, self.initial_capital, 0.0);
        let volatility = self.calculate_volatility(30);

        let step_info = StepInfo {
            portfolio_value,
            position: self.position,
            cash: self.cash,
            sharpe_ratio: self.calculate_sharpe(30),
            total_steps: self.total_steps,
            pnl,
            return_pct,
            drawdown: current_drawdown,
            max_drawdown: self.max_drawdown,
            volatility,
        };

        self.logger
            .log_step(self.total_steps, &self.orderbook, portfolio_value);

        // Build info dict
        let dict = PyDict::new(py);
        dict.set_item("portfolio_value", step_info.portfolio_value)?;
        dict.set_item("position", step_info.position)?;
        dict.set_item("cash", step_info.cash)?;
        dict.set_item("sharpe_ratio", step_info.sharpe_ratio)?;
        dict.set_item("total_steps", step_info.total_steps)?;
        let info = dict.into();

        // Create numpy array
        let obs_array = ndarray::Array2::from_shape_vec((lookback, num_features), obs_data)
            .map_err(|e| ArenaError::DataLoading(format!("Invalid observation shape: {}", e)))?;
        let obs = obs_array.to_pyarray(py);

        Ok((obs, reward, terminated, truncated, info))
    }

    /** Get current observation as numpy array */
    pub fn get_observation<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let obs_data = self.generate_observation_data();

        // Reshape to (lookback, features)
        let array = ndarray::Array2::from_shape_vec((self.lookback, self.num_features), obs_data)
            .map_err(|e| ArenaError::DataLoading(format!("Invalid shape: {}", e)))?;

        Ok(array.to_pyarray(py))
    }
}

// =========================================================================
// Pure Rust Implementation
// =========================================================================

impl TradingEnv {
    /**
     * Create a new trading environment.
     *
     * # Arguments
     *
     * * `initial_capital` - Starting cash balance in USDC.
     * * `transaction_cost` - Taker fee rate (e.g., 0.001 for 0.1%).
     * * `lookback` - Number of historical ticks to include in observations.
     * * `max_steps` - Maximum duration of a single episode.
     * * `enable_logging` - Whether to stream telemetry to Rerun.
     */
    pub fn new(
        initial_capital: f64,
        transaction_cost: f64,
        lookback: usize,
        max_steps: usize,
        enable_logging: bool,
        seed: Option<u64>,
    ) -> Self {
        let num_features = 6; // price, return, volume, imbalance, position, cash
        let rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => {
                // Use rand::rng() to generate a random seed
                use rand::Rng;
                let random_seed = rand::rng().random::<u64>();
                StdRng::seed_from_u64(random_seed)
            }
        };
        TradingEnv {
            orderbook: OrderBook::new(),
            prices: Vec::new(),
            current_step: 0, // Will be set to lookback on reset
            position: 0.0,
            cash: initial_capital,
            initial_capital,
            transaction_cost,
            lookback,
            num_features,
            returns: SmallVec::new(),
            prev_portfolio_value: initial_capital,
            max_steps,
            total_steps: 0,
            logger: crate::utils::visualizer::RerunLogger::new(enable_logging),
            obs_buffer: ObservationBuffer::new(num_features, lookback),
            rng,
            risk_manager: RiskManager::with_defaults(initial_capital),
            circuit_breaker: CircuitBreaker::new(CircuitBreakerConfig::default(), 0.0),
            agent_manager: AgentManager::new(),
            algo_manager: crate::execution::AlgoManager::default(),
            market_maker: crate::simulation::market_maker::MarketMaker::default(),
            spread_orders: Vec::new(),
            max_drawdown: 0.0,
        }
    }

    /**
     * Load historical price data for backtesting.
     *
     * Does not validate the series. Prefer [`Self::load_prices_checked`] when
     * the data comes from an external feed or file.
     *
     * @param prices A vector of price points.
     */
    pub fn load_prices(&mut self, prices: Vec<f64>) {
        self.prices = prices;
    }

    /// Load prices after a quality audit.
    ///
    /// Blocking issues (empty series, non-finite or non-positive closes) are
    /// returned as [`ArenaError::DataLoading`]. Outlier warnings still load.
    pub fn load_prices_checked(
        &mut self,
        prices: Vec<f64>,
    ) -> ArenaResult<crate::data::DataQualityReport> {
        let report = crate::data::audit_closes(&prices);
        if report.has_blocking_issues() {
            return Err(ArenaError::DataLoading(report.summary()));
        }
        self.prices = prices;
        Ok(report)
    }

    /// Index of the bar the next action will execute against.
    pub fn current_step(&self) -> usize {
        self.current_step
    }

    /// Observation lookback in bars.
    pub fn lookback(&self) -> usize {
        self.lookback
    }

    /// Number of features per observation row.
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Price history currently loaded for replay.
    pub fn prices(&self) -> &[f64] {
        &self.prices
    }

    /// Price-history indices that currently populate the observation window.
    ///
    /// Equal to `[current_step.saturating_sub(lookback), current_step)`,
    /// clipped to the loaded series. Never includes `current_step` itself.
    pub fn observation_price_indices(&self) -> Vec<usize> {
        let mut idxs = Vec::with_capacity(self.lookback);
        for i in 0..self.lookback {
            let idx = self
                .current_step
                .saturating_sub(self.lookback)
                .saturating_add(i);
            if idx < self.prices.len() && idx < self.current_step {
                idxs.push(idx);
            }
        }
        idxs
    }

    /** Get observation space shape */
    pub fn observation_shape(&self) -> (usize, usize) {
        (self.lookback, self.num_features)
    }

    /** Get action space size (discrete: 0=hold, 1=buy, 2=sell) */
    pub fn action_space_size(&self) -> usize {
        3
    }

    /**
     * Pure Rust reset implementation (independent of Python bindings).
     *
     * Returns the initial observation vector.
     */
    #[instrument(skip(self))]
    pub fn reset_rs(&mut self) -> Vec<f64> {
        debug!("Resetting environment (Rust)");
        self.current_step = self.lookback;
        self.position = 0.0;
        self.cash = self.initial_capital;
        self.returns.clear();
        self.prev_portfolio_value = self.initial_capital;
        self.orderbook.clear();
        self.orderbook.clear();
        self.spread_orders.clear();
        self.max_drawdown = 0.0;
        self.risk_manager.reset(self.initial_capital);
        self.circuit_breaker
            .reset(self.prices.get(self.current_step).copied().unwrap_or(0.0));

        // Add some default agents
        self.agent_manager = AgentManager::new();
        self.agent_manager
            .add_agent(Box::new(NoiseAgent::new("noise-1", 42)));
        self.agent_manager
            .add_agent(Box::new(MomentumAgent::new("mom-1")));

        self.total_steps = 0;

        self.generate_observation_data()
    }

    /** Get current portfolio value */
    pub fn portfolio_value(&self) -> f64 {
        let price = self.current_price().unwrap_or(0.0);
        self.cash + self.position * price
    }

    /** Get current position */
    pub fn current_position(&self) -> f64 {
        self.position
    }

    /** Get current cash */
    pub fn current_cash(&self) -> f64 {
        self.cash
    }

    /** Get total steps taken */
    pub fn get_total_steps(&self) -> u64 {
        self.total_steps
    }

    /** Get reference to orderbook */
    pub fn orderbook(&self) -> &OrderBook {
        &self.orderbook
    }

    /// Get the current risk management status.
    pub fn risk_status(&self) -> RiskStatus {
        self.risk_manager.status().clone()
    }

    /** Pure Rust step function (no Python dependency) */
    #[instrument(skip(self), fields(step = self.total_steps))]
    pub fn step_rs(&mut self, action: i32) -> (Vec<f64>, f64, bool, bool, StepInfo) {
        let action_type = ActionType::from(action);

        // Check circuit breaker
        let current_price = self.current_price().unwrap_or(0.0);
        if self.circuit_breaker.check(current_price, self.total_steps) {
            // Trading is halted, skip execution
            return (
                self.generate_observation_data(),
                0.0,
                false,
                false,
                StepInfo {
                    portfolio_value: self.portfolio_value(),
                    position: self.position,
                    cash: self.cash,
                    sharpe_ratio: self.calculate_sharpe(30),
                    total_steps: self.total_steps,
                    pnl: self.portfolio_value() - self.initial_capital,
                    return_pct: safe_div(
                        self.portfolio_value() - self.initial_capital,
                        self.initial_capital,
                        0.0,
                    ),
                    drawdown: 0.0, // Simplify for circuit breaker
                    max_drawdown: self.max_drawdown,
                    volatility: 0.0,
                },
            );
        }

        // Execute action
        let trade_cost = self.execute_action(action_type).unwrap_or(0.0);

        // Advance time
        self.current_step += 1;
        self.total_steps += 1;

        // Calculate reward
        let portfolio_value = self.portfolio_value();
        let returns = safe_div(
            portfolio_value - self.prev_portfolio_value,
            self.prev_portfolio_value,
            0.0,
        );
        self.returns.push(returns);
        self.prev_portfolio_value = portfolio_value;

        // Process order expiration
        self.orderbook.prune_expired_orders(self.total_steps); // Use steps as timestamp for now

        // Step agents
        self.agent_manager
            .step(&mut self.orderbook, self.total_steps);

        // Step algorithms
        let market_volume = 100.0; // Mock volume for now, should come from orderbook trades/tape
        self.algo_manager
            .step(self.total_steps, &mut self.orderbook, market_volume);

        // Step Market Maker
        let inventory = self.position;
        self.market_maker
            .update_quotes(&mut self.orderbook, inventory);

        // Process spread orders
        self.process_spread_orders();

        // Update risk manager
        self.risk_manager.update(portfolio_value);

        // Risk-adjusted reward (Sharpe-like)
        let reward = self.calculate_reward(returns, trade_cost);

        // Check termination
        let terminated =
            portfolio_value <= 0.0 || self.current_step >= self.prices.len().saturating_sub(1);
        let truncated = self.current_step.saturating_sub(self.lookback) >= self.max_steps;

        // Generate observation data
        let obs_data = self.generate_observation_data();

        // Collect info data
        // Update max drawdown
        let (current_drawdown, _) = self.calculate_drawdown();
        self.max_drawdown = self.max_drawdown.max(current_drawdown);

        // Calculate metrics
        let pnl = self.portfolio_value() - self.initial_capital;
        let return_pct = safe_div(pnl, self.initial_capital, 0.0);
        let volatility = self.calculate_volatility(30);

        // Collect info data
        let step_info = StepInfo {
            portfolio_value,
            position: self.position,
            cash: self.cash,
            sharpe_ratio: self.calculate_sharpe(30),
            total_steps: self.total_steps,
            pnl,
            return_pct,
            drawdown: current_drawdown,
            max_drawdown: self.max_drawdown,
            volatility,
        };

        // Log simulation state (thread-safe)
        self.logger
            .log_step(self.total_steps, &self.orderbook, portfolio_value);

        (obs_data, reward, terminated, truncated, step_info)
    }

    /** Internal method to generate observation data (pure Rust, no GIL) */
    fn generate_observation_data(&mut self) -> Vec<f64> {
        self.obs_buffer.reset();

        for i in 0..self.lookback {
            let idx = self
                .current_step
                .saturating_sub(self.lookback)
                .saturating_add(i);
            // Causal guard: never include the execution bar or anything later.
            if idx < self.prices.len() && idx < self.current_step {
                let price = self.prices[idx];
                let prev_price = if idx > 0 { self.prices[idx - 1] } else { price };
                let returns = if prev_price > 0.0 {
                    safe_div(price - prev_price, prev_price, 0.0)
                } else {
                    0.0
                };

                // Feature layout and rationale: see "Observation design"
                // in the module docs. Columns 3-5 read the *current* book and
                // account, so they are identical in every row.
                let row_data = [
                    SafeFloat::new(safe_div(price, self.prices[0], 1.0)).unwrap(), // Normalized price
                    SafeFloat::new(returns).unwrap(),                              // Returns
                    0.0,                                                 // Volume (placeholder)
                    SafeFloat::new(self.orderbook.imbalance()).unwrap(), // Order book imbalance
                    SafeFloat::new(safe_div(self.position, self.initial_capital, 0.0)).unwrap(), // Normalized position
                    SafeFloat::new(safe_div(self.cash, self.initial_capital, 1.0)).unwrap(), // Normalized cash
                ];
                self.obs_buffer.update(i, &row_data);
            }
        }
        self.obs_buffer.to_vec()
    }

    /** Get current price */
    fn current_price(&self) -> Option<f64> {
        self.prices.get(self.current_step).copied()
    }

    /** Execute a trading action */
    fn execute_action(&mut self, action: ActionType) -> ArenaResult<f64> {
        let price = match self.current_price() {
            Some(p) => p,
            None => return Ok(0.0),
        };

        // Fixed notional per trade (10% of initial capital): with a discrete
        // action space the policy decides *when* to trade, not *how much*,
        // and every trade carries the same risk.
        let trade_size = self.initial_capital * 0.1; // Fixed position sizing
        let mut cost = 0.0;

        match action {
            ActionType::Hold => {}
            ActionType::Buy => {
                let shares = safe_div(trade_size, price, 0.0);
                let tx_cost = trade_size * self.transaction_cost;

                if self.cash >= trade_size + tx_cost {
                    self.cash -= trade_size + tx_cost;
                    self.position += shares;
                    cost = tx_cost;

                    // Accounting above uses the replayed price. The order is
                    // also sent to the book so our trade consumes simulated
                    // liquidity that other agents see; the book's fills are
                    // not used for accounting.
                    self.orderbook.submit_market_order(shares, Side::Bid)?;
                }
            }
            ActionType::Sell => {
                if self.position > 0.0 {
                    let shares_to_sell = safe_div(trade_size, price, 0.0).min(self.position);
                    let proceeds = shares_to_sell * price;
                    let tx_cost = proceeds * self.transaction_cost;

                    self.position -= shares_to_sell;
                    self.cash += proceeds - tx_cost;
                    cost = tx_cost;

                    self.orderbook
                        .submit_market_order(shares_to_sell, Side::Ask)?;
                }
            }
        }

        Ok(cost)
    }

    /** Calculate risk-adjusted reward */
    fn calculate_reward(&self, returns: f64, trade_cost: f64) -> f64 {
        // See "Reward design" in the module docs.
        // Percent return: brings per-step rewards closer to unit magnitude.
        let base_reward = returns * 100.0; // Scale up small returns

        // Fee penalty, in the same percent units. The fee was already taken
        // out of cash (and so out of `returns`); this charges it again.
        let cost_penalty = trade_cost / self.initial_capital * 100.0;

        // Drawdown penalty: rebuild the equity peak by compounding the stored
        // per-step returns from the initial capital. O(steps) per call.
        let max_value: f64 = self
            .returns
            .iter()
            .scan(self.initial_capital, |acc, &r| {
                *acc *= 1.0 + r;
                Some(*acc)
            })
            .fold(self.initial_capital, f64::max);

        let current_value = self.portfolio_value();
        let drawdown = if max_value > 0.0 {
            safe_div(max_value - current_value, max_value, 0.0)
        } else {
            0.0
        };
        let drawdown_penalty = drawdown * 0.1;

        base_reward - cost_penalty - drawdown_penalty
    }

    /** Calculate rolling Sharpe ratio */
    fn calculate_sharpe(&self, window: usize) -> f64 {
        if self.returns.len() < 2 {
            return 0.0;
        }

        let recent: Vec<_> = self.returns.iter().rev().take(window).copied().collect();

        if recent.len() < 2 {
            return 0.0;
        }

        let mean: f64 = safe_div(recent.iter().sum::<f64>(), recent.len() as f64, 0.0);
        let variance: f64 = safe_div(
            recent.iter().map(|r| (r - mean).powi(2)).sum::<f64>(),
            (recent.len() - 1) as f64,
            0.0,
        );
        let std = variance.sqrt();

        if std > 0.0 {
            // Annualized with sqrt(252): treats one step as one trading day.
            safe_div(mean, std, 0.0) * (252.0_f64).sqrt() // Annualized
        } else {
            0.0
        }
    }

    /** Calculate current drawdown and max peak value */
    fn calculate_drawdown(&self) -> (f64, f64) {
        let max_value: f64 = self
            .returns
            .iter()
            .scan(self.initial_capital, |acc, &r| {
                *acc *= 1.0 + r;
                Some(*acc)
            })
            .fold(self.initial_capital, f64::max);

        let current_value = self.portfolio_value();
        let drawdown = if max_value > 0.0 {
            safe_div(max_value - current_value, max_value, 0.0)
        } else {
            0.0
        };
        (drawdown, max_value)
    }

    /** Calculate rolling volatility */
    fn calculate_volatility(&self, window: usize) -> f64 {
        if self.returns.len() < 2 {
            return 0.0;
        }
        let recent: Vec<_> = self.returns.iter().rev().take(window).copied().collect();
        if recent.len() < 2 {
            return 0.0;
        }
        let mean: f64 = safe_div(recent.iter().sum::<f64>(), recent.len() as f64, 0.0);
        let variance: f64 = safe_div(
            recent.iter().map(|r| (r - mean).powi(2)).sum::<f64>(),
            (recent.len() - 1) as f64,
            0.0,
        );
        variance.sqrt() * (252.0_f64).sqrt() // Annualized
    }

    /**
     * Set the random seed for reproducibility.
     *
     * # Arguments
     *
     * * `seed` - Random seed value.
     */
    pub fn set_seed(&mut self, seed: u64) {
        self.rng = StdRng::seed_from_u64(seed);
    }

    /** Mutable access to orderbook for direct order manipulation */
    pub fn orderbook_mut(&mut self) -> &mut OrderBook {
        &mut self.orderbook
    }

    /** Mutable access to algo manager */
    pub fn algo_manager_mut(&mut self) -> &mut crate::execution::AlgoManager {
        &mut self.algo_manager
    }

    /** Mutable access to market maker */
    pub fn market_maker_mut(&mut self) -> &mut crate::simulation::market_maker::MarketMaker {
        &mut self.market_maker
    }

    /** Immutable access to algo manager */
    pub fn algo_manager(&self) -> &crate::execution::AlgoManager {
        &self.algo_manager
    }

    /** Get environment info */
    pub fn info(&self) -> StepInfo {
        let (current_drawdown, _) = self.calculate_drawdown();
        let pnl = self.portfolio_value() - self.initial_capital;
        let return_pct = safe_div(pnl, self.initial_capital, 0.0);
        let volatility = self.calculate_volatility(30);

        StepInfo {
            portfolio_value: self.portfolio_value(),
            position: self.position,
            cash: self.cash,
            sharpe_ratio: self.calculate_sharpe(30),
            total_steps: self.total_steps,
            pnl,
            return_pct,
            drawdown: current_drawdown,
            max_drawdown: self.max_drawdown.max(current_drawdown),
            volatility,
        }
    }

    /** Submit a spread order */
    pub fn submit_spread_order(&mut self, order: crate::simulation::spreads::SpreadOrder) {
        self.spread_orders.push(order);
    }

    /** Process active multi-leg spread orders.
     *
     * Placeholder: an order is removed once the current price is within 1%
     * of its `limit_price`, but no leg is actually traded and cash and
     * position are not changed. */
    fn process_spread_orders(&mut self) {
        // Simple mock implementation for now
        // In reality, this would check if leg conditions are met and execute component orders
        let current_price = self.current_price().unwrap_or(0.0);

        let mut executed_indices = Vec::new();

        for (i, order) in self.spread_orders.iter().enumerate() {
            // Check trigger conditions (e.g. price limits)
            // This is a simplified logic placeholder
            let limit = order.limit_price;
            // Mock logic: execute if current price is close enough (e.g. within 1%)
            if (current_price - limit).abs() < limit.abs() * 0.01 {
                executed_indices.push(i);
            }
        }

        // Remove executed
        for index in executed_indices.iter().rev() {
            if *index < self.spread_orders.len() {
                self.spread_orders.remove(*index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_env_creation() {
        let env = TradingEnv::new(10000.0, 0.001, 30, 1000, true, Some(42));
        assert_eq!(env.portfolio_value(), 10000.0);
        assert_eq!(env.observation_shape(), (30, 6));
    }

    #[test]
    fn test_action_conversion() {
        assert!(matches!(ActionType::from(0), ActionType::Hold));
        assert!(matches!(ActionType::from(1), ActionType::Buy));
        assert!(matches!(ActionType::from(2), ActionType::Sell));
        assert!(matches!(ActionType::from(99), ActionType::Hold)); // Invalid defaults to Hold
    }

    #[test]
    fn observation_is_empty_before_reset() {
        let mut env = TradingEnv::new(10_000.0, 0.0, 3, 10, false, Some(1));
        env.load_prices(vec![100.0, 101.0, 102.0, 103.0, 104.0]);
        assert_eq!(env.current_step(), 0);
        assert!(env.observation_price_indices().is_empty());
        let obs = env.reset_rs();
        // All-zero rows would mean we leaked nothing; after reset the window
        // is the lookback bars strictly before current_step.
        assert_eq!(env.current_step(), 3);
        assert_eq!(env.observation_price_indices(), vec![0, 1, 2]);
        assert!((obs[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn observation_never_includes_execution_or_future_price() {
        let mut env = TradingEnv::new(10_000.0, 0.0, 2, 10, false, Some(1));
        let prices = vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0];
        env.load_prices(prices.clone());
        let obs = env.reset_rs();
        crate::research::assert_causal_observation(
            env.current_step(),
            prices.len(),
            &env.observation_price_indices(),
        )
        .unwrap();
        // Last obs price is prices[lookback - 1] = 101, execution is 102.
        assert!((obs[6] - 1.01).abs() < 1e-12);

        let (obs, _, _, _, _) = env.step_rs(0);
        crate::research::assert_causal_observation(
            env.current_step(),
            prices.len(),
            &env.observation_price_indices(),
        )
        .unwrap();
        assert_eq!(env.current_step(), 3);
        assert_eq!(env.observation_price_indices(), vec![1, 2]);
        // Normalized last row is prices[2]/prices[0] = 1.02; 103 is unseen.
        assert!((obs[6] - 1.02).abs() < 1e-12);
        let last_obs_price = obs[6] * prices[0];
        assert!(last_obs_price < prices[env.current_step()] - 1e-9);
    }

    #[test]
    fn load_prices_checked_rejects_nan() {
        let mut env = TradingEnv::new(10_000.0, 0.0, 2, 10, false, Some(1));
        let err = env
            .load_prices_checked(vec![100.0, f64::NAN, 102.0])
            .unwrap_err();
        assert!(err.to_string().contains("data quality"));
        assert!(env.prices().is_empty());
    }

    #[test]
    fn load_prices_checked_accepts_a_clean_series() {
        let mut env = TradingEnv::new(10_000.0, 0.0, 2, 10, false, Some(1));
        let report = env.load_prices_checked(vec![100.0, 101.0, 102.0]).unwrap();
        assert!(!report.has_blocking_issues());
        assert_eq!(env.prices().len(), 3);
    }
}
