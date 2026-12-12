# Changelog

<a href="https://www.gnu.org/licenses/agpl-3.0"><img alt="License: AGPL v3" src="https://img.shields.io/badge/License-AGPL_v3-blue.svg"></a>

All notable changes to the NGLab project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- **Offline research pipeline (Rust, no live brokerage):**
  - `nglab::data` quality-audits and cleans historical OHLCV / close series (NaN/Inf, non-positive prices, OHLC contradictions, timestamp reversals, gaps, MAD return outliers). `TradingEnv::load_prices_checked` refuses blocking issues.
  - `nglab::research::leakage` and `splits` catch look-ahead in gym observations, overlapping feature/label windows, and un-purged walk-forward CV (embargo + label-horizon purge, López de Prado style).
  - `nglab::research::BacktestReport` summarizes an equity curve (Sharpe, Sortino, Calmar, max drawdown, VaR/CVaR, win rate, profit factor) for evaluation reporting.
  - Gym observations are explicitly causal: the window is `[current_step - lookback, current_step)` so the next execution bar is never in the observation.
- `Binance`, `Deribit`, `Kraken`, and `PolymarketAdapter` implement `Default` by calling `new()`.
- **Universal Protobuf schema** (`proto/nglab/v1`): `Order`, `Position`, `BalanceUpdate`, `Tick`, `Heartbeat`, `HftTelemetry` and the `Frame` envelope, with generated code for Rust (`nglab::pb` via prost-build + protox, including a length-prefixed frame codec), Go (`go/internal/pb`), TypeScript (`typescript/src/pb`, protobuf-es) and a hand-mapped C++ POD mirror (`cpp/include/nglab_pod.hpp`). `just schema::gen` regenerates and `just schema::check` fails on drift. IPC contracts are specified in ADR-0013 (`docs/adr/0013-polyglot-ipc-contracts.md`).
- **C++ HFT native loop** (`cpp/`): data-oriented order book (struct-of-arrays levels, pre-allocated order pool, generation-checked handles, prefetching), shared-memory `MetricsBlock` v1 seqlock writer with a 32-bucket log2 latency histogram and TSC timestamps, `hft_daemon` with `--shm`/`--iters`/`--spin`/`--cpu`, tests (including a seqlock no-tear test and allocation counting) and the `hft_bench` micro-benchmark.
- **Go crypto daemon loopback bridge** (`go/`): 4-byte big-endian length-prefixed Protobuf frames with a 4 MiB cap, heartbeat every second, newest-connection-wins server bound to 127.0.0.1 only, race-free drop-oldest dispatcher, and a `crypto-daemon` CLI with ADR-0013 exit codes.
- **Go exchange feeds**: Binance bookTicker/trade WebSocket connector with full-jitter reconnect, per-exchange token-bucket rate limiter and circuit breaker, structured `slog` logging and a loopback-only Prometheus `/metrics` endpoint (`--feeds`, `--binance-streams`, `--metrics-port`).
- **Rust hub** (`nglab::hub`): supervisor that spawns, health-monitors and restarts the Go and C++ daemons with backoff, SIGTERM-then-SIGKILL shutdown, a Go loopback client with reconnect and heartbeat timeout, and a seqlock shared-memory reader for `MetricsBlock` v1. Real-daemon cross-language tests in `rust/tests/hub_daemons.rs`.
- **Hub UI**: `hub_start`/`hub_stop`/`hub_status` Tauri commands with throttled `hub://status`, `hub://telemetry` and `hub://frame` events, a `useHubStreams` hook and a Hub tab (daemon status, HFT telemetry with latency histogram, live ticks).
- **UI quick wins**: dark/light theme toggle, trained-model dropdown in the prediction lab, Heikin-Ashi transform that follows live ticks, and a Scenarios tab whose `ScenarioBuilder` runs the Rust scenario engine through the new `run_scenario` command (P&L impact, VaR/CVaR, Greeks, distribution).
- **Tests**: order-book property test against a reference matcher and order-flow integration scenarios (`rust/tests/orderbook_proptest.rs`, `rust/tests/order_flow_integration.rs`); ignored repro tests pin two known order-book bugs.
- **Documentation**: Rust module and API docs for `simulation/`, `execution/` (with complexity analysis), `models/` and `web/` (the crate now builds with zero `missing_docs` warnings); JSDoc with examples for all hooks and the `charts/`/`terminal/` components, plus a README per component folder; `docs/QUICKSTART.md`, `docs/GLOSSARY.md`, `docs/diagrams.md` (Mermaid), new troubleshooting scenarios and a documented `.env.example`.
- **Developer tooling**: working pre-commit hooks (commit and push stages, Prettier, ESLint, gofmt, go vet), `deny.toml` with a `cargo-deny` workflow, and CI jobs for Go, C++, schema drift, typedoc, the Rust `missing_docs` gate and benchmark builds; Criterion benchmarks compared against `main` on PRs; shared `.vscode` settings and `just dev::doctor`.

### Changed

- `MetricsBlock` in `cpp/include/shm_metrics.hpp` replaced by the versioned, self-describing `MetricsBlock` v1 layout (magic, version, size header).
- `feeds.Dispatcher` now carries `*pb.Frame`; the placeholder `feeds.Tick` was removed.
- `tools/hft` and `tools/crypto` just recipes are anchored at the repository root; `tools/dev` recipes run from the root.
- `.gitignore` now ignores `.env`/`.env.*` (keeping `.env.example`) and generated API docs.

### Fixed

- Clippy `-D warnings` is clean for the workspace. Panics that were `unwrap` now use `expect` with the same condition, and the other edits (`clamp`, `sort_by_key`, `is_some_and`, `is_multiple_of`, `Option::filter`, collapsed `if`, `Default` for `AgentManager`) keep the previous results.
- Python coverage, the GPU benchmark job, and the docs workflow no longer fail when the `python/` submodule is not checked out. They run only when that tree is present, so the torch suite is not installed on every push. TypeScript and Rust docs still publish.
- `notebooks/convert_polyglot.py` annotates `convert_notebook`, which `mypy .` in Python CI rejected (`disallow_untyped_defs`).
- Deploy points Buildx at `infrastructure/global/docker/Dockerfile.prod`. The old `docker/Dockerfile.prod` path made the job fail with `lstat docker: no such file or directory` before the image build started. The image no longer copies a `python/conf` directory the submodule does not have, and the build job checks out `python/` so `python/src` is in the context.
- The production image starts the pinned submodule's API with `python -m src.api.server`. That module is `python/src/api/server.py`, whose `__main__` block calls `uvicorn.run(app, host="0.0.0.0", port=8000)`. `PYTHONPATH=/app` makes `src` the package those relative imports expect, and the image install includes `fastapi` and `uvicorn`.
- Portfolio header unrealized P&L is the sum of open positions (and a percent of their entry notional) instead of the hardcoded `+$224.35 (+0.28%)`.
- `OrderBook::modify_order` no longer rests an order when a same-price amend sets the total quantity at or below the filled amount. That used to leave a negative remaining quantity and negative depth.
- Limit orders at cent prices such as 0.35 now cross a resting order at the same price. Matching compares integer level keys, so a tick-rounded float that sits one ulp above `key / price_precision` no longer leaves the book locked.
- Rust workspace build restored after the opentelemetry 0.31 / password-hash 0.6 bumps.
- TypeScript build (`tsc` + `vite`) passes again: jest-dom matcher typings for vitest, unused imports and locals, the removed lucide-react `Twitter` icon (which crashed two components), and vitest setup (resolved `invoke` mock, `StreamingProvider` wrapper).
- `TerminalChart` no longer calls hooks conditionally (React "Rendered more hooks" crash when data arrives after mount).
- TWAP now sends the full remainder on the last step instead of retiring the order with quantity left (fixes the flaky `test_twap_integration`).
- Removed dead Rust code (`BinanceTicker::symbol`, `DeribitTicker::instrument_name`, unused variables) and fixed broken CI workflow paths and shellcheck findings.

## [0.2.5] - 2026-02-02

### Added

- **Alternative Data Tab**: New "Alt Data" navigation tab with sub-tabs for News, Sentiment, On-Chain (placeholder), and Calendar.
- **News Feed**: Aggregated news component with sentiment filtering (bullish/bearish/neutral), keyword badges, and source attribution.
- **Social Sentiment**: Aggregate sentiment gauge, trend chart placeholder, and top mentions table with 24h change tracking.
- **Economic Calendar**: Upcoming events table with impact classification (High/Medium/Low) and live countdown timers.

## [0.2.4] - 2026-02-02

### Added

- **Portfolio Management UI**: Created `PortfolioTab` with real-time Positions Grid (Quick Win #4).
- **Interactivity**: Integrated `PortfolioAllocation` into the new tabbed portfolio view.
- **Data Export**: Implemented client-side CSV export for the Positions table (Quick Win #9).
- **Navigation Enhancement**: Added "Explorer" (CSV Analysis) and "Portfolio" tabs to the main layout, resolving navigation mismatches.

### Changed

- Synchronized `ROADMAP.md` progress tracking for Phases A, B, and C.

## [0.2.3] - 2026-02-02

#### Added

- **Feature Engineering UI Enhancements (Priority 5.3)**:
  - Enhanced `FeatureCatalog` with statistics grid (μ, σ, min, max) and correlation indicators.
  - Created `FeatureBuilder` modal for visual lag/lead/rolling transformations.
  - Added `FeatureValidation` component with distribution histogram and stationarity tests.
  - Integrated view tabs in `FeaturesTab` for Catalog/Validation switching.

- **Prediction Explanation UI (Priority 5.4)**:
  - Created `SHAPSummaryPlot` with feature importance bar chart and beeswarm scatter visualization.
  - Added `PredictionConfidence` component with confidence intervals and OOD indicators.
  - Added `onExport` prop to `ModelCard` for ONNX export workflow.
  - Implemented `export_model_onnx` Tauri command placeholder.

---

## [0.2.2] - 2026-02-02

#### Added

- **Model Registry UI Enhancements**:
  - Implemented `ModelComparisonView` for side-by-side model metrics comparison (Sharpe Ratio, Max Drawdown, Win Rate, Avg Reward).
  - Created `ModelDocumentationPanel` slide-out panel for auto-generated model documentation.
  - Added multi-select support to `ModelCard` for batch comparison workflows.
  - Implemented architecture filter dropdown in the Model Registry toolbar.
  - Added `get_model_details` and `get_model_documentation` Tauri commands.

---

## [0.2.1] - 2026-02-02

#### Added

- **Real-Time Streaming Improvements**:
  - Implemented automatic reconnection logic with exponential backoff in the Rust backend.
  - Added real-time health monitoring for market data streams (latency and message frequency tracking).
  - Standardized the `StreamEvent` communication protocol between backend and frontend.
  - Created a premium `StreamStatusIndicator` UI component for global connection health visualization.
  - Enhanced the `StreamingContext` to manage live health statistics.
- **Historical Data Management**:
  - Implemented mock order submission for paper trading in `binance.rs`.
- **Secure API Key Management**:
  - Added `ApiKeyVault` support for standard exchange credentials (Binance, Kraken, Deribit).
  - Implemented `save_exchange_integration` and `reconnect_exchanges` Tauri commands.
  - New **Settings** view in the dashboard for managing secure credentials.

- **Automated Feature Engineering**:
  - Implemented `LOBFeatureGenerator` in `GPUFeatureEngineer` for real-time market microstructure features (imbalance, spread, VWAP).
  - Added `MarketRegimeDetector` using Gaussian Mixture Models (GMM) for unsupervised market state clustering.
  - Implemented `OnlineNormalizer` using Welford's algorithm for efficient real-time feature scaling.
  - Enhanced `FeaturePipeline` to integrate LOB features, regime detection, and online normalization.
  - **Feature Engineering UI**:
    - Created `FeaturesTab` and `FeatureCatalog` in frontend.
    - Visualize standard features (Momentum, Trend, Volatility, Microstructure).
    - Added feature importance ranking placeholder visualization.
  - **Prediction Explainability**:
    - Implemented `ExplanationView` with Feature Contribution bar charts.
    - Added Attention Map visualization for Transformer-based models.
    - Integrated explanation panel into the Forecasting Lab (`PredictionTab`).
  - **Historical Data Management**:
    - Implemented `DataManagerTab` for organizing and browsing downloaded datasets.
    - Added `DataCatalog` component with search, size stats, and column preview.
    - Implemented backend commands for listing and deleting local dataset files.
- **Multi-Exchange Support**:
  - Implemented **Kraken** integration for market search, OHLCV data, and WebSocket price streaming.
  - Implemented **Deribit** integration with support for futures/options market discovery and real-time ticker updates.
  - Unified exchange management via `ExchangeManager` in Rust and `useExchange` hook in TypeScript.
- **Cross-Exchange Arbitrage View**:
  - Added real-time price comparison across all registered exchanges (Binance, Kraken, Deribit, Polymarket).
  - Implemented negative spread detection and arbitrage opportunity highlighting.
  - Added connection status indicators to the exchange selector.
- Comprehensive documentation enhancements (DEVELOPMENT.md, TESTING.md)
- Enhanced AGENTS.md with agent comparison matrix and reward library
- Enhanced ARCHITECTURE.md with Kubernetes topology
- Enhanced TROUBLESHOOTING.md with GPU/CUDA debugging guides
- Interactive Jupyter notebook tutorial series (10 notebooks)
- **Extended Order Types**: Implemented Fill-or-Kill (FOK), Immediate-or-Cancel (IOC), Good-Till-Date (GTD), and Bracket Orders in the Rust simulation engine.
- **Tauri Integration**: Exposed advanced order types via new Tauri commands (`submit_fok_order`, `submit_ioc_order`, `submit_bracket_order`, `submit_pegged_order`).
- **Trading UI Improvements**: Updated `TradingFormWidget` with an Order Type selector and dynamic inputs for advanced order parameters (Peg Reference, Peg Offset, Stop Loss, Take Profit).
- **Pegged Orders**: Dynamic order pricing (e.g., Peg to Best Bid + Offset) with real-time updates via `PegReference` and `reprice_pegged_orders`.
- **Algorithmic Execution Engine**: Implemented institutional-grade TWAP with randomization, VWAP with historical profile integration, and Percentage of Volume (POV) algorithms in Rust.
- **Implementation Shortfall (IS)**: Added IS execution strategy with urgency-based scheduling and adaptive pricing.
- **Multi-Leg Order Support**: Implemented atomic execution for multi-leg orders (Spreads, Butterfly, Calendar) with net price specification in `rust/src/simulation/spreads.rs`.
- **Advanced Visualization**:
  - **Depth Chart**: Real-time cumulative bid/ask curves with interactive level inspection.
  - **Order Flow Imbalance**: Real-time visualization of bid/ask pressure and liquidity skew.
  - **Terminal Tab System**: Reorganized terminal into functional tabs: Trading, Analytics, Strategy, Backtest, and Portfolio.
  - **Analytics Dashboard**: Performance attribution, trade metrics, correlation matrix, and drawdown visualization.
  - **Strategy Builder UI**: Initial implementation of a no-code visual rule builder for trading strategies.
  - **Backtest Dashboard**: Integrated backtesting interface with configuration panel and results visualization.
  - **Portfolio Allocation**: Real-time asset weight management and risk metrics dashboard.
- **Training Dashboard**: New functional tab for monitoring machine learning model training jobs with real-time loss/reward charts and execution logs.
- **Notification & Alert System**: Institutional-grade price and technical alert system with backend persistence and Activity Center UI.
- **Execution Analytics**: Module to calculate implementation shortfall costs and slippage in basis points (bps).
- **Python Architecture Hardening**:
  - Implemented Protocol-based duck typing for Environments and Models (`EnvironmentProtocol`, `ModelProtocol`).
  - Standardized configuration system using pure Python dataclasses with robust serialization.
  - Introduced `@validate_config` and `@validate_input` decorators for system-wide validation.
  - Reorganized test suite with centralized plugin registration and domain-specific fixtures.
- **Market Maker Mode**: Enhanced spread quoting engine with position-based skew and adverse selection protection.
  - Resolved potential circular imports in the model factory and central CLI modules.
  - Updated all major `__init__.py` files with explicit `__all__` exports and module docstrings.
- **Model Registry UI**:
  - Implemented `ModelRegistryTab` to list and manage trained models.
  - Created `ModelCard` component with visual architecture indicators and status.
  - Integrated into main application navigation under "Models" tab.
  - Added Backend support for `set_active_model` to control global inference model.
  - Enriched model metadata (size, modification date, inferred architecture) in Rust backend.

#### Deep Learning Framework

- **Comprehensive Model Library**: Full implementation of 28+ advanced architectures in `python/src/models/deep/`
  - **Competitive**: Learning Vector Quantization (LVQ), Self-Organizing Maps (SOM)
  - **Convolutional**: Capsule Networks, Rolling Window CNN, DCIGN, Deep ConvNet (DCN), DeconvNet, ResNet
  - **General**: ELM, MLP, Neural ODEs, Perceptron, Physics-Informed NN (PINN), RBF
  - **Memory**: Differentiable Neural Computer (DNC), Neural Turing Machine (NTM)
  - **Probabilistic**: Boltzmann Machines, DBN, Diffusion UNet 1D, Normalizing Flows (RealNVP), TimeGAN, Hopfield Networks, Markov Chains, RBM
  - **Recurrent**: Echo State Networks (ESN), Liquid State Machines (LSM), LSTM, GRU, Time-Series Mamba, xLSTM
  - **Spiking**: Spiking Neural Networks (SNN) with Surrogate Gradient LIF Cells
  - **Modules**: Multi-Head Attention, Graph Convolutions (GCN, GatedGCN), Mamba Blocks, Positional Embeddings

---

## [0.10.0] - 2026-01-25

> **Codename**: "Stability & Agents"

### Added

#### Market Stability

- **Periodic Auctions**: Opening, Closing, and Volatility auction phases via `AuctionState`.
- **Circuit Breakers**: Infrastructure for volatility auctions to prevent flash crashes.
- **Order Expiration**: Good-Till-Date (GTD) support with `prune_expired_orders`.
- **Advanced Order Types**: Full Bracket Order support (Entry + SL + TP) with OCO linking.

#### Multi-Agent Simulation

- **Agent Framework**: Extensible `Agent` trait in `simulation/multi_agent.rs` (`agents.rs`).
- **Standard Agents**:
  - `NoiseAgent`: Provides baseline liquidity.
  - `MomentumAgent`: Trend-following strategy.
- **Agent Manager**: Orchestration for multi-agent market scenarios via `AgentManager`.
- **Performance Tracking**: `TradeRecord` attribution for agent analytics.

#### Options Simulation

- **Options Market**: New `OptionsMarket` managing multiple CLOBs for derivatives.
- **Pricing Engine**: Integrated `black_scholes` for real-time Greeks (Delta, Gamma, Vega).
- **Lifecycle**: Automatic expiry and exercise logic for ITM contracts.

#### Scenario Analysis

- **Scenario Engine**: Deterministic `Scenario` types (PriceShock, VolatilitySpike) for stress testing.
- **Monte Carlo**: Geometric Brownian Motion (GBM) path generator for VaR and CVaR calculation.

#### Frontend UI

- **Options UI**: `OptionsChain`, `VolatilitySurface`, and `StrategyBuilder` components.
- **Scenario UI**: `ScenarioBuilder` for configuring shocks and `ScenarioDashboard` for risk results.
- **Agent Analysis**: `ImpactHeatmap` for visualizing agent market impact.

### Fixed

- **Order Matching**: Consolidated `match_order` logic to correctly handle maker-side OCO/Bracket triggers.
- **Microstructure**: Proper maker fill tracking and iceberg order replenishment.

---

## [0.9.0] - 2026-01-20

> **Codename**: "Testing Hardening"

### Added

#### Forecasting Model Integration

- **Robust ARIMA**: Yule-Walker equation solving in Rust (`rust/src/moon/arima.rs`)
- **Prophet Configuration**: UI controls for growth, seasonality, and component flags
- **Numerical Stability**: `safe_div` and `SafeFloat` utilities in `rust/src/utils/math.rs`
- **Validation**: Zod schemas for all forecasting model parameters

#### Testing Infrastructure

- Comprehensive unit tests for **Differential Evolution (DE)** and HPO wrappers
- End-to-end tests for `infer.py` script
- `hpo_fixtures.py` and `model_fixtures.py` for mock model artifacts
- `TradingEnv` and `PolymarketEnv` test suites
- `nglab_bindings.py` tests for Rust PyO3 integration

### Fixed

- **Inference Script**: Module resolution errors in `python/src/infer.py`
- **Rust Lints**: Unused import and variable warnings in simulation modules

---

## [0.8.0] - 2026-01-19

> **Codename**: "Multi-Asset Trading"

### Added

#### Multi-Asset Environment

- `MultiAssetEnv` in Rust for simultaneous multi-asset simulation
- Native `reset_native` and `step_native` API for Rust-side simulations
- Zero-copy observation transfers to Python
- Feature generation: prices, log returns, volatility, order book imbalance

#### Advanced Order Types

- **Iceberg Orders**: Hidden quantities with automatic visible slice refill
- **Trailing Stop Orders**: Dynamic trigger prices with `trailing_delta` config
- **Order Modification**: `modify_order` API with time-priority preservation

#### Algorithmic Execution

- **TWAP**: `AlgoOrder` tracking and slicing logic for automated execution
- **Synthetic Liquidity**: Realistic slippage with stochastic 0-0.1% variance

#### Risk Management Integration

- `RiskManager` integrated into `MultiAssetEnv` and `TradingEnv`
- Real-time tracking: Risk Score, Current Drawdown, Value at Risk (VaR)
- Automatic position sizing via `position_multiplier`
- Risk metrics exposed to Python via PyO3

#### Machine Learning Features

- **Feature Selection**: `TimeSeriesFeatureSelector` with MI scoring and RFECV
- **Online Learning**: `OnlineTrainer` with incremental `partial_fit` updates
- **Portfolio Optimization**: Markowitz Mean-Variance and HRP algorithms
- **Risk Parity**: Inverse volatility allocation

#### Debug & Observability

- **Risk Dashboard**: `RiskDashboardWidget` for real-time monitoring
- **Global Debug Mode**: Toggle in Tauri backend with UI switch
- **Production Source Maps**: Enabled in Vite configuration
- **Memory Profiling**: `@timeit` and `@memory_profile` decorators

### Fixed

- **Dependency Resolution**: Python version limited to `>=3.11, <3.13`
- **Rust Bindings**: PyO3 attribute scope issues in `RiskConfig`

---

## [0.7.0] - 2026-01-18

> **Codename**: "Infrastructure & Scale"

### Added

#### Horizontal Scaling

- **Ray Serve**: Distributed model inference
- **PgBouncer**: Connection pooling for PostgreSQL
- **Read Replica**: PostgreSQL replica configuration

#### Distributed Tracing

- **OpenTelemetry**: Parent-Based Ratio Sampling (10%)
- **Jaeger**: Full trace visualization integration
- **Custom Spans**: Batch processing bottleneck detection

#### Kubernetes Deployment

- **Canary Deployments**: Gradual rollout templates
- **HPA**: CPU/memory-based horizontal pod autoscaling
- **ts-rs**: Automatic Rust→TypeScript type generation

#### Database Optimization

- 10+ strategic indexes for common query patterns
- Redis query caching layer with TTL
- Data archival system with automated scripts
- postgres_exporter for monitoring
- Automated backup with S3/GCS support

#### Alerting

- 30+ production-grade AlertManager rules
- Anomaly detection using statistical methods
- Alert correlation with 5 inhibition rules

### Fixed

- **Inference Service**: Syntax errors in Ray Serve deployment
- **Agent Evaluation**: Relative import error for `ContinuousActionWrapper`
- **Rust Documentation**: Doctest import paths corrected

---

## [0.6.0] - 2026-01-18

> **Codename**: "Frontend Testing"

### Added

#### Vitest Integration

- Setup with `@testing-library/react` and `jsdom`
- Mocks for Tauri APIs, `ResizeObserver`, `lightweight-charts`

#### Component Tests (28 files, 115 cases)

- **Dashboard**: GlobalActivityWidget, UserProfileWidget, OrderBook
- **Terminal**: TerminalLayout, TerminalChart, OrderBookWidget
- **Charts**: PriceChart data updates and lifecycle
- **Tabs**: All major tabs tested (Scraper, Analysis, Prediction, etc.)
- **Hooks**: useArena, usePolymarket, useFavorites

#### Cypress E2E

- 13 test spec files covering all major components
- Tauri API mocking with default responses
- Custom commands and market data fixtures

### Changed

- **Favorites**: Integrated `useFavorites` hook into Terminal
- **Multi-Outcome**: Updated TradingFormWidget for multi-outcome markets

---

## [0.5.0] - 2026-01-17

> **Codename**: "Documentation & Quality"

### Added

#### Comprehensive Documentation

- JSDoc for entire TypeScript frontend
- Rust inner-module style (`//!`) documentation
- Python PEP 257 docstrings for all modules
- CSS file documentation

#### Classical ML Models (Expanded)

- **Regression**: LARS, Stepwise, M5, MARS, LOESS
- **Trees**: CART, ID3, C4.5, C5.0, CHAID, DecisionStump
- **Ensemble**: AdaBoost, Bagging, Stacking, Voting, GBRT
- **Bayesian**: GaussianNB, MultinomialNB, AODE, BBN
- **SVM**: LinearSVM, NuSVM, OneClassSVM, LS-SVM, TWSVM
- **Clustering**: K-Medians, EM (GMM)
- **Association**: Eclat, Apriori, FPGrowth
- **Reduction**: PCR, PLSR, MDS, Sammon, UMAP

#### CI/CD & Code Quality

- `Black`, `Ruff`, `MyPy`, `Pip-Audit`, `Pytest-Cov` integration
- `Prettier` for TypeScript/JavaScript
- `ktlint` for Android Kotlin
- Strict language isolation in pre-commit

### Fixed

- Build environment linker issues
- Deep learning model import errors
- Test stability with shape mismatches

---

## [0.4.0] - 2026-01-16

> **Codename**: "Neural Networks"

### Added

#### Advanced Architectures

- **Memory**: DNC, NTM, Hopfield Network
- **Recurrent**: LSM, ESN, ELM
- **Convolutional**: DCN, DN, DCIGN, DRN
- **Generative**: VAE, TimeGAN, Diffusion UNet, RealNVP
- **Physics**: NODE, PINN
- **Spiking**: SNN with custom LIFCell
- **Attention**: Multi-head self-attention with positional encoding

#### Frontend Tabs

- **News Tab**: Aggregating customized news feeds
- **Training Tab**: Neural network training interface
- **Prediction Tab**: Deep learning model inference

#### Backend Commands

- `list_trained_models` and `predict_trained_model` Tauri commands
- `infer.py` for standalone model inference

---

## [0.3.0] - 2026-01-15

> **Codename**: "Production Infrastructure"

### Added

#### Docker & Kubernetes

- Multi-stage `Dockerfile.prod` (~500MB optimized image)
- `Dockerfile.gpu` with CUDA 12.1 support
- `docker-compose.prod.yml` with full stack
- Kustomize base and overlays (dev/staging/prod)
- Helm charts with configurable values

#### Monitoring Stack

- Prometheus v2.48 with 15-day retention
- Grafana 10.2 with provisioned dashboards
- AlertManager v0.26 with severity routing
- Jaeger 1.52 for distributed tracing

#### CI/CD Pipeline

- Multi-architecture Docker builds (amd64, arm64)
- Staging/production deployments
- Smoke tests and rollout verification
- Slack notifications

#### Model Storage Backends

- **LocalStorage**: File-based versioning
- **S3Storage**: boto3 with async support
- **GCSStorage**: google-cloud-storage
- zstd/gzip compression
- Local caching for cloud backends

#### GPU Optimization

- `CUDAProfiler` with Chrome trace export
- TensorBoard trace handler
- Memory profiling with stack traces
- GPU benchmark suite with latency percentiles

#### Mixed Precision Training

- `MixedPrecisionTrainer` wrapper
- FP16-mixed, BF16-mixed, FP32 modes
- Hardware-aware precision selection
- Memory savings estimation

---

## [0.2.0] - 2026-01-14

> **Codename**: "Performance & Scaling"

### Added

#### GPU Acceleration

- `GPUFeatureEngineer` for 100x speedup in indicator calculation
- Technical indicators: SMA, EMA, RSI, MACD, Bollinger Bands

#### Environment Batching

- `VectorizedTradingEnv` for parallel simulation
- `SubprocVecEnv` for multi-process parallelism
- TorchRL integration with `ParallelEnv`

#### Online Learning

- `PageHinkley` and `MovingAverageDrift` detectors
- `OnlineNormalizer` using Welford's algorithm

#### FastAPI Scaling

- `BatchInferenceHandler` for async predictions
- Redis caching layer
- Production Gunicorn config

---

## [0.1.0] - 2026-01-13

> **Codename**: "Foundation"

### Added

#### Core Simulation (Rust)

- `TradingEnv` with Gymnasium-compatible interface
- `OrderBook` with price-time priority CLOB
- `PolymarketArena` for prediction market simulation
- PyO3 bindings with zero-copy NumPy transfers

#### ML Pipeline (Python)

- Time-series forecasting models (ARIMA, GARCH, Prophet)
- Deep learning backbones (Mamba, Transformer, LSTM)
- VAE for regime detection
- TorchRL integration for RL agents

#### Frontend (TypeScript/Tauri)

- Dashboard with widgets
- Terminal trading interface
- Real-time price charts
- Order book visualization

#### DevOps

- GitHub Actions CI/CD
- Justfile task automation
- Pre-commit hooks

---

## Version Roadmap

| Version | Target  | Focus                         |
| ------- | ------- | ----------------------------- |
| 0.10.0  | Q1 2026 | Multi-agent RL simulation     |
| 0.11.0  | Q2 2026 | Distributed training with Ray |
| 1.0.0   | Q3 2026 | Production-ready release      |

---

## Links

- **Repository**: [github.com/acfharbinger/nglab](https://github.com/acfharbinger/nglab)
- **Documentation**: [TUTORIAL.md](TUTORIAL.md)
- **Issues**: [Report a Bug](https://github.com/acfharbinger/nglab/issues)

---

[Unreleased]: https://github.com/acfharbinger/nglab/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/acfharbinger/nglab/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/acfharbinger/nglab/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/acfharbinger/nglab/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/acfharbinger/nglab/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/acfharbinger/nglab/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/acfharbinger/nglab/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/acfharbinger/nglab/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/acfharbinger/nglab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/acfharbinger/nglab/releases/tag/v0.1.0
