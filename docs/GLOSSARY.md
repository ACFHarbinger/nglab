# NGLab Glossary

> Trading, systems and ML vocabulary used across the code, docs and roadmaps. Each entry says
> what the term means, and where it appears in NGLab when that helps.

To see where these pieces sit in the system, read [diagrams.md](diagrams.md). To get the
tiers running, read [QUICKSTART.md](QUICKSTART.md).

**Sections:** [Market microstructure](#market-microstructure) ·
[Order types](#order-types) · [Execution algorithms](#execution-algorithms) ·
[Risk and performance metrics](#risk-and-performance-metrics) ·
[Systems, IPC and latency](#systems-ipc-and-latency) ·
[Machine learning and RL](#machine-learning-and-rl) ·
[Project vocabulary](#project-vocabulary)

---

## Market microstructure

- **Order book / LOB (limit order book):** the list of resting buy (bid) and sell (ask)
  limit orders for one instrument, grouped by price.
- **CLOB (central limit order book):** a single shared LOB that matches every participant's
  orders by fixed rules (here, price-time priority). NGLab's simulation CLOB is
  `OrderBook` in [`rust/src/simulation/orderbook.rs`](../rust/src/simulation/orderbook.rs).
  The C++ tier has its own DOD book for the HFT hot path. Polymarket also calls its exchange
  a CLOB.
- **Bid / ask, best bid / best ask:** the prices buyers will pay and sellers will accept. The
  best bid is the highest bid; the best ask is the lowest ask. Together they are the
  **top of book**.
- **Spread:** best ask − best bid. A wide spread signals thin liquidity.
- **Mid price:** (best bid + best ask) / 2. The UI chart and the Polymarket stream report the
  mid price.
- **Price level:** all resting orders at one price, kept in arrival order (`PriceLevel`).
- **Depth:** the quantity available at the top *N* price levels (`bid_depth`, `ask_depth`).
- **Order-book imbalance:** (bid volume − ask volume) / (bid volume + ask volume), in [−1, 1].
  It is computed by `OrderBook::imbalance` and is an input to the gym observation.
- **Price-time priority:** the matching rule. The better price fills first; at equal prices,
  the earlier order fills first.
- **Matching:** pairing an incoming (taker) order with resting (maker) orders until the taker
  is filled or no longer crosses the spread.
- **Maker / taker:** the maker's order was already resting on the book; the taker's incoming
  order removed that liquidity. Each `Trade` records both ids.
- **Fill / execution / trade:** a (partial) match between a maker and a taker at a price and
  quantity. In NGLab, matching returns a `Vec<Trade>`, and those trades are the fills.
- **Slippage:** the difference between the price you expected (for example the mid price, or
  the price when you decided to trade) and your actual average fill price. It grows with order
  size relative to depth.
- **Liquidity:** how much size you can trade without moving the price much.
- **Tick:** (1) one market-data update (a `Tick` message, in the Protobuf schema); (2) the
  **tick size**, which is the minimum price increment. `submit_limit_order` rounds prices to
  the tick size.
- **Auction (call auction):** a phase in which orders accumulate without matching and then
  clear at a single price (`begin_auction`, `end_auction`, `calculate_clearing_price`).
- **Prediction market:** a market whose contracts pay out according to whether a future event
  happens. Prices in [0, 1] read as probabilities. NGLab's prediction-market venue is
  **Polymarket**. By mandate, this logic stays in Rust.

## Order types

- **Market order:** buy or sell immediately at the best available prices.
- **Limit order:** buy or sell at the given price or better. Any unfilled remainder rests on the
  book.
- **IOC (immediate-or-cancel):** fill what you can immediately and cancel the rest.
- **FOK (fill-or-kill):** fill the entire quantity immediately, or do nothing.
- **Stop-loss / take-profit / stop-limit:** orders that wait off-book (in `stop_orders`) until
  a trigger price is crossed (`check_triggers`), then become market or limit orders.
- **Trailing stop:** a stop whose trigger follows the market by a fixed distance.
- **Bracket order:** an entry order plus a protective stop-loss and take-profit, which are
  attached when the entry fills (`handle_order_fill`).
- **OCO (one-cancels-other):** a linked pair of orders; when one fills, the other is
  cancelled. Bracket exits are an OCO pair.
- **Iceberg order:** a large order that shows only a small visible slice and refreshes the
  slice as it fills.
- **Pegged order:** an order whose price tracks a reference (best bid, best ask or mid) plus
  an offset, and is repriced as the book moves.
- **Paper trading:** simulated orders filled against the live book without real money
  (`PaperAccount`, the `paper-update` event).

## Execution algorithms

These algorithms slice one large **parent order** into smaller **child orders** over time, to
reduce market impact. They live in [`rust/src/execution/`](../rust/src/execution/) and are
stepped by `AlgoManager` inside `TradingEnv::step_rs`.

- **TWAP (time-weighted average price):** splits the order evenly across time slices.
  Benchmark: the time-averaged price.
- **VWAP (volume-weighted average price):** slices in proportion to expected traded volume.
  Benchmark: Σ(price × volume) / Σ volume. VWAP is also an observation feature.
- **POV (percentage of volume):** trades a fixed fraction of the market's observed volume
  (the participation rate).
- **IS (implementation shortfall):** trades off market impact against the risk of the price
  drifting away. The urgency parameter controls how front-loaded the schedule is.
  **Implementation shortfall** is also the cost metric: the difference between the decision
  (arrival) price and the realized average execution price, including fees and any unfilled
  part.
- **Market impact:** how much your own trading moves the price against you.

## Risk and performance metrics

- **PnL (profit and loss):** **realized** PnL is locked in by closed trades; **unrealized**
  PnL is mark-to-market on open positions.
- **Return:** the percentage change in portfolio value over a period.
- **Volatility:** the standard deviation of returns, usually over a rolling window.
- **Sharpe ratio:** mean excess return ÷ standard deviation of returns, often annualized
  (× √252 for daily data, as in `TradingEnv::calculate_sharpe`). It measures return per unit
  of risk.
- **Sortino ratio:** like Sharpe, but it divides by downside deviation only.
- **Drawdown / max drawdown:** the drop from the running peak portfolio value, as a fraction of
  that peak, and the worst such drop seen.
- **VaR (value at risk):** the loss that should not be exceeded with a given confidence (95% by
  default in [`rust/src/simulation/risk.rs`](../rust/src/simulation/risk.rs)) over one period.
- **Circuit breaker:** a rule that halts trading after an extreme move. `TradingEnv::step_rs`
  skips execution while it is tripped.
- **Transaction cost:** the fees plus spread paid per trade. The env's `transaction_cost` is a
  fraction of the traded notional.
- **Backtest:** replaying historical data through a strategy to estimate how it would have
  performed.

## Systems, IPC and latency

- **Tier 0 / Tier 1 / Tier 2:** NGLab's polyglot tiers.
  - Tier 0 is the Rust hub (control).
  - Tier 1 is the C++ HFT loop (the hot path).
  - Tier 2 is the Go crypto daemon (the warm path).

  Python is offline and TypeScript is the UI. See
  [`.agent/AGENTS.md`](../.agent/AGENTS.md#polyglot-language-boundaries-strict--enforced).
- **Hot path / warm path:** the code on the latency-critical tick-to-order route (C++), versus
  high-throughput but less latency-critical I/O (Go).
- **HFT (high-frequency trading):** strategies whose edge depends on reacting in microseconds
  or less.
- **IPC (inter-process communication):** how the separate tier processes exchange data.
- **Loopback:** the 127.0.0.1 network interface, which never leaves the machine. The Go daemon
  binds only `127.0.0.1:<port>`, and Rust passes the port in with `--port`.
- **Length-prefixed framing:** each message on the loopback stream is a 4-byte big-endian
  length followed by that many bytes of payload (a serialized Protobuf message), so the reader
  knows where each message ends.
- **Protobuf (Protocol Buffers):** the schema language and binary encoding used for every
  cross-boundary struct (`Order`, `Position`, `Tick`, telemetry). It is defined once in
  `proto/` and code-generated for Rust, Go, C++ and TypeScript. See
  [ADR 0013](adr/0013-polyglot-ipc-contracts.md).
- **Shared memory / shm:** a RAM region that several processes map into their address spaces
  (POSIX `shm_open` + `mmap`). On Linux, the segments appear under `/dev/shm/`. The C++ daemon
  publishes its `MetricsBlock` at `/dev/shm/nglab_hft_metrics`.
- **mmap:** the system call that maps a file or shm segment into memory, so data is read in
  place with no copy.
- **Zero-copy:** handing data across a boundary without copying it, for example by reading the
  shared mapping directly, or through NumPy views over Rust memory via PyO3.
- **Seqlock (sequence lock):** a single-writer synchronization scheme. The writer increments a
  sequence counter to an odd value, writes, then increments it to an even value. A reader
  retries if the counter was odd or changed during its copy. Readers never block the writer
  and never see a **torn read**, which is a mix of old and new fields. See `MetricsBlock` in
  [`cpp/include/shm_metrics.hpp`](../cpp/include/shm_metrics.hpp).
- **Single writer:** exactly one process may write a given shm segment. A seqlock is only
  correct under this rule, which is why each HFT daemon needs its own `--shm` name.
- **Cache line:** the 64-byte unit in which CPUs move memory. `MetricsBlock` is
  `alignas(64)` so that it never straddles two cache lines, and so that unrelated data never
  shares its line (avoiding **false sharing**).
- **DOD (data-oriented design):** laying out data for how the CPU accesses it, for example as
  struct-of-arrays, contiguous pools, or indices instead of pointers. It minimizes cache misses
  and is used by the C++ order book.
- **Busy-spin:** a loop that polls continuously instead of sleeping, trading a whole CPU core
  for minimum wake-up latency (`hft_daemon --spin`).
- **Core pinning / `isolcpus` / `nohz_full`:** dedicating a CPU core to the hot loop and keeping
  the kernel scheduler and timer ticks away from it.
- **TSC (time-stamp counter):** a CPU cycle counter, read for nanosecond-scale timestamps
  without a syscall (`last_write_tsc`).
- **p50 / p99 latency:** the median and the 99th-percentile latency. Tail latency (p99 and
  above) is what HFT cares about.
- **Backoff (exponential):** waiting 1, 2, 4, … seconds between reconnect attempts, up to a cap
  (30 s in `rust/src/web/streaming.rs`). **Jitter** randomizes the waits so that many clients
  don't reconnect in lockstep.
- **Daemon lifecycle / supervisor:** the Rust hub's job of starting the Go and C++ daemons,
  health-checking them, restarting them with backoff, and shutting them down with SIGTERM.
- **Hot-reload:** swapping parameters (for example model weights or a JSON config) into a
  running process without restarting it. The planned contract is an atomic
  write-then-rename, so a reader never sees a half-written file.
- **EVM / Alloy / JSON-RPC:** the Ethereum Virtual Machine; the Rust library NGLab uses to
  monitor EVM contracts; and the request protocol that blockchain nodes speak.

## Machine learning and RL

- **RL (reinforcement learning):** an agent learns a **policy** by acting in an
  **environment** and maximizing cumulative **reward**.
- **Gymnasium / gym env:** the standard Python RL interface. `reset()` returns
  `(obs, info)`, and `step(action)` returns `(obs, reward, terminated, truncated, info)`.
  NGLab's env physics are `TradingEnv` in Rust, exposed through PyO3.
- **Observation / action space:** what the agent sees (here, a lookback window of price,
  return, imbalance, position and cash features) and what it can do (here 0 = hold, 1 = buy,
  2 = sell).
- **Episode, terminated vs truncated:** one run from `reset()` to its end. "Terminated" means
  the episode ended for real (bankrupt, out of data). "Truncated" means it was cut off by a
  step limit.
- **Policy / actor / critic:** the policy maps observations to actions. In actor-critic
  methods, the actor is the policy and the critic estimates the value of states.
- **Rollout / replay buffer:** stored `(obs, action, reward, next_obs, done)` transitions. A
  rollout buffer is used once (on-policy, PPO); a replay buffer is sampled repeatedly
  (off-policy, SAC).
- **PPO (proximal policy optimization):** an on-policy actor-critic algorithm with a clipped
  update for stability. It is NGLab's default agent.
- **SAC (soft actor-critic):** an off-policy actor-critic algorithm that maximizes reward plus
  entropy (exploration).
- **Vectorized env:** N environments stepped together to batch observations
  (`VectorizedTradingEnv`).
- **Checkpoint:** saved model weights (`model_weights/*.pt`).
- **Hydra:** the Python config framework that composes YAML configs and supports command-line
  overrides.
- **TorchRL / PyTorch Lightning:** the RL primitives (TensorDict, collectors, losses) and the
  training-loop framework used by the Python tier.
- **HPO (hyperparameter optimization):** automated search over training settings (Optuna,
  DEHB).

## Project vocabulary

- **Arena:** the running simulation. In the desktop app it is the `TradingEnv` held in
  `ArenaState`, which emits `arena-update` events. The `Arena` struct in `rust/src/lib.rs` is
  only a step counter.
- **Tauri command / event:** `#[tauri::command]` functions are the UI → Rust calls
  (`invoke("name")`). Events are the Rust → UI pushes (`app.emit("name")` / `listen("name")`).
- **PyO3 / maturin:** PyO3 is the Rust ↔ Python binding library; maturin builds the PyO3
  crate into the `nglab._nglab` Python extension.
- **ts-rs:** generates TypeScript types from Rust structs that derive `TS`.
- **ADR (architecture decision record):** a short, numbered document that records one
  architectural decision ([`docs/adr/`](adr/)).
- **`moon/`:** the roadmaps directory ([`moon/ROADMAP.md`](../moon/ROADMAP.md)).
  `rust/src/moon/` is unrelated: it holds the time-series forecasting models (ARIMA, GARCH,
  ES, Prophet).
- **`just` recipe / module:** a task in the root `justfile`, or in a `tools/<module>/justfile`
  invoked as `just <module>::<recipe>` (for example `just dev::doctor`).
