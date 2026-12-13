# Roadmap — Core Hub (Rust, Tier 0 / Control)

The Rust Tauri backend is the "air-traffic controller": it bridges data to the TypeScript
frontend via `#[tauri::command]`, owns prediction-market and EVM logic, and manages the lifecycle
of the Go and C++ daemons. Implementation lives in [`rust/`](../../rust/) and
[`typescript/src-tauri/`](../../typescript/src-tauri/).

## §1 — Retained native-Rust responsibilities (enforced)

- Prediction Market logic stays entirely in native Rust.
- EVM smart-contract monitoring via the **Alloy** crate stays in native Rust.
- State management and the `#[tauri::command]` bridge to the TS frontend stay in Rust.

## §2 — Binary lifecycle management (Priority 0)

- [x] Spin up the Go Crypto Daemon with a chosen dynamic port
      (`crypto-daemon --port=<n>`) via `std::process::Command` or Tauri's Shell plugin.
- [x] Spin up the C++ HFT daemon and attach to its shared-memory segment as a reader.
- [x] Health-monitor both; restart on crash with backoff; propagate status to the UI.
- [x] Clean shutdown: SIGTERM children, unmap shm, close loopback.

## §3 — De-scoping (migration)

- [ ] Remove crypto feed/exchange/JSON-RPC code paths (now in Go — [crypto_go.md](crypto_go.md)).
      (partial: blocked on Go parity — only the Binance WS feed exists in Go; Kraken, Deribit,
      REST and JSON-RPC still live in `rust/src/web/exchanges/`.)
- [ ] Remove sub-µs execution / raw matching (now in C++ — [hft_cpp.md](hft_cpp.md)).
      (open: `rust/src/simulation/orderbook.rs` is the PyO3/gym simulation CLOB, so removal needs
      a parity/ownership decision first.)
- [x] Keep thin adapter layers: loopback reader (from Go), shm reader (from C++).

## §4 — IPC readers

- [x] Loopback client for the Go bridge (length-prefixed Protobuf frames).
- [x] Lock-free shm reader for the C++ metrics block (seqlock/double-buffer aware).
- [x] Surface both as unified `#[tauri::command]` streams to the frontend. (`hub_start`/`hub_stop`/
      `hub://status|telemetry|frame` events.)

## §5 — Offline research (backtest correctness)

Python stays the strategy brain (`python/` submodule). The simulation crate now
owns the research-side checks that have to sit next to historical replay:

- [x] Data-quality audit + clean (`nglab::data`) and `TradingEnv::load_prices_checked`.
- [x] Look-ahead / leakage detectors for gym observations, feature/label alignment,
      and purged walk-forward splits (`nglab::research::{leakage,splits}`).
- [x] Evaluation report from an equity curve (`nglab::research::BacktestReport`).
- [ ] Wire `BacktestReport` through a Tauri command into the existing backtest UI.
