# NGLab Visual Diagrams

> Four Mermaid diagrams of how NGLab is wired today and where it is heading: system
> architecture, order flow, training pipeline and streaming. GitHub renders them inline. In
> VS Code, the recommended `bierner.markdown-mermaid` extension renders them in the preview.

These diagrams follow the polyglot tier mandate in [`.agent/AGENTS.md`](../.agent/AGENTS.md)
and the tier roadmaps in [`moon/roadmaps/`](../moon/roadmaps/). The cross-boundary wire
contracts (Protobuf messages, loopback framing, the shared-memory layout) are specified in
[ADR 0013: polyglot IPC contracts](adr/0013-polyglot-ipc-contracts.md). For the long-form
blueprint, see [ARCHITECTURE.md](ARCHITECTURE.md).

**Legend (diagrams 1 and 3):** a solid arrow (`-->`) is a path implemented in the tree this
page was written against. A dashed arrow (`-.->`) is a path that is specified (ADR 0013 or a
tier roadmap) but was not yet wired when this page was written. Each dashed edge names the
roadmap section that tracks it, so check that section for current status.

## Contents

1. [System architecture](#1-system-architecture)
2. [Data flow: Order → Arena → CLOB → Fill](#2-data-flow-order--arena--clob--fill)
3. [Training pipeline: Gym → Policy → Training loop](#3-training-pipeline-gym--policy--training-loop)
4. [Streaming: WebSocket → Events → UI](#4-streaming-websocket--events--ui)

---

## 1. System architecture

Rust is the hub: every other tier talks **only** to Rust, never to each other. The Go and C++
daemons are separate processes that Rust launches and supervises. The two daemons use
deliberately different transports:

- **Go** (I/O-bound, massive concurrency) speaks over a loopback TCP socket.
- **C++** (sub-µs hot path) never touches a socket. It publishes into shared memory.

Python is offline only and never sits on the live tick-to-order path.

```mermaid
flowchart TB
    subgraph TS["TypeScript UI: thin consumer, no business logic (typescript/src)"]
        hooks["React hooks<br/>useArena, usePolymarket, usePaperTrading"]
    end

    subgraph HUB["Rust Tier 0 hub (rust/ + typescript/src-tauri/)"]
        cmds["Tauri commands and events<br/>(src-tauri/src/commands)"]
        core["nglab crate<br/>TradingEnv, OrderBook CLOB, risk,<br/>prediction markets (Polymarket)"]
        sup["Daemon supervisor<br/>spawn, health-check, restart"]
        lbc["Loopback client<br/>4-byte big-endian length + payload"]
        shmr["Shared-memory reader<br/>seqlock retry loop"]
    end

    subgraph GO["Go Tier 2 crypto daemon (go/)"]
        feeds["Exchange WebSocket feeds<br/>and JSON-RPC nodes"]
        lbs["Loopback server<br/>binds 127.0.0.1 only"]
    end

    subgraph CPP["C++ Tier 1 HFT daemon (cpp/)"]
        hot["DOD order book<br/>busy-spin hot loop"]
        shmw["ShmMetricsWriter<br/>the single writer"]
    end

    block[("MetricsBlock, cache-line aligned<br/>POSIX shm /nglab_hft_metrics")]

    subgraph PY["Python, offline only (python/ submodule)"]
        trainer["Training and research<br/>PyTorch, TorchRL, Hydra"]
        weights[("model_weights/*.pt today<br/>flat weights + JSON config planned")]
    end

    hooks -->|"invoke(command)"| cmds
    cmds -->|"emit: arena-update, paper-update,<br/>polymarket-streaming-event, price-update"| hooks
    cmds <--> core

    sup -.->|"spawn crypto-daemon --port=N<br/>(core_rust.md §2)"| lbs
    feeds -.->|"ticks and balances<br/>(crypto_go.md §1)"| lbs
    lbs -.->|"TCP 127.0.0.1:N, length-prefixed<br/>Protobuf frames (ADR 0013)"| lbc
    lbc -.-> core

    sup -.->|"spawn hft_daemon --shm=NAME<br/>(core_rust.md §2)"| hot
    hot --> shmw
    shmw -->|"seqlock publish:<br/>seq odd while writing, even when stable"| block
    block -.->|"zero-copy mmap read<br/>(core_rust.md §4)"| shmr
    shmr -.-> core

    trainer -->|"imports TradingEnv via PyO3"| core
    trainer -->|"writes checkpoints"| weights
    cmds -->|"predict_trained_model:<br/>spawns python infer.py"| weights
    weights -.->|"hot-reload, atomic write-then-rename<br/>(strategy_python.md §2)"| core
    weights -.->|"mmap flat weights<br/>(strategy_python.md §2)"| hot
```

What each part is and where it lives:

| Part | Implementation | Contract / roadmap |
| :--- | :--- | :--- |
| UI ↔ Rust | `invoke()` → `#[tauri::command]` handlers in [`typescript/src-tauri/src/commands/`](../typescript/src-tauri/src/commands/); `app.emit()` events → `listen()` in [`typescript/src/hooks/`](../typescript/src/hooks/) | [frontend_typescript.md](../moon/roadmaps/frontend_typescript.md) |
| Go loopback server | [`go/internal/loopback/server.go`](../go/internal/loopback/server.go): binds `127.0.0.1:<port>`; `WriteFrame`/`ReadFrame` = 4-byte big-endian length + payload. [`go/cmd/crypto-daemon/main.go`](../go/cmd/crypto-daemon/main.go) requires `--port` and exits cleanly on SIGINT/SIGTERM | [crypto_go.md §2](../moon/roadmaps/crypto_go.md), ADR 0013 |
| C++ shm writer | [`cpp/include/shm_metrics.hpp`](../cpp/include/shm_metrics.hpp), [`cpp/src/shm_metrics.cpp`](../cpp/src/shm_metrics.cpp): `shm_open(O_CREAT, 0600)` + `mmap`, seqlock `publish()`. The segment is unlinked on clean exit | [hft_cpp.md §2](../moon/roadmaps/hft_cpp.md), ADR 0013 |
| Rust supervisor + readers | Lifecycle, loopback client and shm reader | [core_rust.md §2, §4](../moon/roadmaps/core_rust.md) |
| Cross-boundary types | `Order`, `Position`, `Tick` and telemetry, defined once in Protobuf (`proto/`) | [schema_protobuf.md](../moon/roadmaps/schema_protobuf.md), ADR 0013 |
| Python → Rust today | `.pt` checkpoints in `model_weights/`. [`rust/src/models/inference.rs`](../rust/src/models/inference.rs) shells out to `python/src/infer.py`, but that script is not present at the pinned `python/` submodule commit, so this path currently fails at runtime | [strategy_python.md §2](../moon/roadmaps/strategy_python.md) |
| EVM monitoring | Mandated to stay in Rust (Alloy), but no Alloy dependency exists yet | [core_rust.md §1](../moon/roadmaps/core_rust.md) |

> The seqlock in one sentence: the writer bumps `seq` to odd, writes the payload, then bumps it
> to even. A reader copies the block only if it saw the same even `seq` before and after the
> copy, and retries otherwise. That means the reader never sees a half-written (torn)
> snapshot, and neither side ever takes a lock.

---

## 2. Data flow: Order → Arena → CLOB → Fill

In the desktop app, the "arena" is a `TradingEnv`
([`rust/src/simulation/gym.rs`](../rust/src/simulation/gym.rs)) held behind a mutex in
`ArenaState.env` ([`typescript/src-tauri/src/state.rs`](../typescript/src-tauri/src/state.rs)).
The `Arena` struct in `rust/src/lib.rs` is only a step counter. The matching engine is the
price-time-priority CLOB in
[`rust/src/simulation/orderbook.rs`](../rust/src/simulation/orderbook.rs).

```mermaid
flowchart TD
    subgraph SRC["Order sources"]
        srcUi["UI order ticket (commands/trade.rs)<br/>submit_limit, fok, ioc, bracket, pegged, algo"]
        srcAgent["RL agent or TUI action<br/>TradingEnv.step_rs(action)"]
        srcAlgo["AlgoManager child orders<br/>TWAP, VWAP, POV, IS"]
        srcBots["MarketMaker quotes and<br/>simulated agents"]
    end

    paperQ{"Paper mode active?"}
    paperAcct["PaperAccount.submit_order<br/>simulated, never on the book"]
    arena["Arena = TradingEnv<br/>in ArenaState.env (Mutex)"]

    subgraph CLOB["OrderBook CLOB (rust/src/simulation/orderbook.rs)"]
        simple["Simple orders<br/>limit (tick-rounded), market, FOK, IOC"]
        advanced["Advanced orders<br/>bracket, pegged, stop, iceberg, trailing, OCO"]
        router{"Auction open?<br/>Latency enabled?<br/>Stop-type order?"}
        auctionQ["Auction queue<br/>end_auction: single clearing price"]
        pendingQ["pending_orders<br/>released by process_latency"]
        stopQ["stop_orders<br/>fired by check_triggers"]
        matcher["match_order<br/>price-time priority across PriceLevels"]
        resting["Remainder rests on the book<br/>IOC remainder dropped, FOK all-or-none"]
    end

    fills["Vec of Trade = the fills<br/>maker_order_id, taker_order_id, price, quantity, side"]
    postFill["handle_order_fill<br/>cancel OCO sibling, spawn bracket SL and TP"]
    ledger["TradingEnv bookkeeping<br/>cash, position, PnL, drawdown, VaR"]
    simLoop["start_simulation loop, every 100 ms<br/>step_rs, then emit arena-update and paper-update"]
    uiView["UI: order book, positions, PnL<br/>(useArena, usePaperTrading)"]

    srcUi --> paperQ
    paperQ -->|"yes"| paperAcct
    paperQ -->|"no"| arena
    srcAgent --> arena
    srcAlgo -->|"stepped inside step_rs"| arena
    srcBots -->|"stepped inside step_rs"| arena

    arena --> simple
    arena --> advanced
    simple --> matcher
    advanced --> router
    router -->|"auction phase"| auctionQ
    router -->|"latency_ms is non-zero"| pendingQ
    router -->|"stop, take-profit, stop-limit"| stopQ
    router -->|"otherwise"| matcher
    pendingQ --> matcher
    stopQ -->|"trigger price crossed"| matcher

    auctionQ --> fills
    matcher --> fills
    matcher --> resting
    fills --> postFill
    postFill -->|"bracket exits"| stopQ
    fills --> ledger

    ledger --> simLoop
    paperAcct -->|"check_fills against the book each tick"| simLoop
    simLoop -->|"Tauri events"| uiView
```

Things the diagram makes explicit:

- **Fills reach the UI asynchronously.** The `submit_*` commands return only the order id and
  drop the `Vec<Trade>` from the matcher. The UI learns about a fill from the next
  `arena-update` snapshot (book, position and PnL), which the simulation loop in
  [`commands/simulation.rs`](../typescript/src-tauri/src/commands/simulation.rs) emits every
  100 ms.
- **Paper mode bypasses the book.** Paper orders sit in `PaperAccount` and are filled by
  `check_fills` against the live book on every loop tick.
- **Algorithmic execution** ([`rust/src/execution/`](../rust/src/execution/)) runs inside
  `step_rs`. `AlgoManager::step` slices each parent order (TWAP, VWAP, POV, IS) into child
  orders against the same book.
- **The auction, latency and stop queues only drain when something calls them.**
  `end_auction`, `process_latency` and `check_triggers` all exist, but `TradingEnv::step_rs`
  calls none of them. Only `MultiAssetEnv` calls `check_triggers`, so in the single-asset
  desktop simulation, stop orders and bracket SL/TP legs rest until a caller is added.
- **The HFT path is separate.** Live sub-microsecond matching for HFT venues belongs to the
  C++ DOD book ([`cpp/include/order_book.hpp`](../cpp/include/order_book.hpp)), which reports
  through the shared-memory `MetricsBlock` in diagram 1, not through this CLOB.

---

## 3. Training pipeline: Gym → Policy → Training loop

Python drives training **offline**. The environment physics (order book, PnL, reward) run in
Rust and are imported through PyO3 as `nglab._nglab`. Python paths below are inside the
`python/` git submodule; run `git submodule update --init python` to get them.

```mermaid
flowchart TB
    cfg["Hydra config<br/>model, env, trainer"]

    subgraph RUST["Rust nglab crate, imported via PyO3"]
        tenv["TradingEnv<br/>reset / step"]
        physics["OrderBook, risk manager,<br/>reward = 100 x return<br/>minus cost and drawdown penalties"]
    end

    subgraph GYM["Gym layer: python/src/envs"]
        wrap["gymnasium.Env wrappers<br/>TradingEnv, ClobEnv, PolymarketEnv"]
        vec["VectorizedTradingEnv<br/>N envs, batched observations"]
    end

    subgraph POLICY["Policy: python/src/policies + models"]
        backbone["Backbone<br/>Mamba, LSTM/GRU, CNN, Transformer"]
        heads["Actor and critic heads<br/>action distribution, value"]
    end

    subgraph LOOP["Training loop: python/src/pipeline"]
        collect["Rollout collector<br/>obs, action, reward, next_obs, done"]
        buffer["Rollout or replay buffer<br/>TorchRL TensorDict"]
        learner["LightningModule<br/>PPO or SAC loss, optimizer step"]
    end

    ckpt[("Checkpoint<br/>model_weights/*.pt")]
    export[("Flat weight array + JSON config<br/>for live hot-reload")]

    cfg --> wrap
    cfg --> backbone
    cfg --> learner
    tenv --- physics
    wrap -->|"reset() and step(action)"| tenv
    tenv -->|"observation window, reward,<br/>terminated, truncated, info"| wrap
    wrap --> vec
    vec -->|"observation batch"| backbone
    backbone --> heads
    heads -->|"sampled actions"| vec
    vec -->|"transitions"| collect
    collect --> buffer
    buffer -->|"sampled mini-batches"| learner
    learner -->|"gradient update"| backbone
    learner -->|"save best / last"| ckpt
    ckpt -.->|"export (strategy_python.md §2)"| export
```

| Stage | Where |
| :--- | :--- |
| Rust environment | [`rust/src/simulation/gym.rs`](../rust/src/simulation/gym.rs): `step_rs` executes the action, steps the algos, market maker and simulated agents, updates risk, and computes the reward (`calculate_reward`). Exposed to Python by the `_nglab` PyO3 module in [`rust/src/lib.rs`](../rust/src/lib.rs) |
| Gym wrappers | `python/src/envs/envs.py` (`TradingEnv`, `ClobEnv`, `PolymarketEnv`, `MultiAgentEnvWrapper`), `python/src/envs/vectorized_env.py` (`VectorizedTradingEnv`) |
| Policies and models | `python/src/policies/`, `python/src/models/`; architectures are described in [`.agent/AGENTS.md` §4](../.agent/AGENTS.md#4-policy-architectures) |
| Training entry | `python/src/pipeline/train.py` (`MODE_REGISTRY` → `pipeline/reinforcement_learning/`) |
| Desktop-triggered training | the `train_model` command ([`commands/inference.rs`](../typescript/src-tauri/src/commands/inference.rs)) runs `python -m pipeline.lightning.supervised_learning` and relays its progress as `training-progress` events. That module is not present at the pinned submodule commit |
| Live hand-off (planned) | flat weights + JSON config with atomic write-then-rename: [strategy_python.md §2–§3](../moon/roadmaps/strategy_python.md) |

To build the extension and run one step from Python, see
[QUICKSTART.md, Python tier](QUICKSTART.md#4-python-offline-strategy-brain).

---

## 4. Streaming: WebSocket → Events → UI

The Polymarket price stream is the reference streaming path. Prediction markets stay in Rust
by mandate, so this path is final, not transitional. The loop lives in
[`rust/src/web/streaming.rs`](../rust/src/web/streaming.rs). It is started by the
`stream_polymarket_prices` command
([`commands/streaming.rs`](../typescript/src-tauri/src/commands/streaming.rs)) and consumed by
[`usePolymarket`](../typescript/src/hooks/usePolymarket.ts), gated by
[`useStreamingGuard`](../typescript/src/hooks/useStreamingGuard.ts).

```mermaid
sequenceDiagram
    autonumber
    participant Hook as usePolymarket hook
    participant Bus as Tauri event bus
    participant Cmd as Tauri commands (streaming.rs)
    participant Task as Rust streaming task
    participant WS as Polymarket CLOB WebSocket

    Hook->>Hook: useStreamingGuard checks global toggle and login
    Hook->>Bus: listen("polymarket-streaming-event")
    Hook->>Cmd: invoke("stream_polymarket_prices", marketSource)
    Cmd->>Cmd: resolve_polymarket_token_ids (REST)
    Cmd->>Task: spawn task with ws_running = true
    Cmd-->>Hook: MarketMetadata
    loop while ws_running
        Task->>Bus: Status connecting
        Task->>WS: connect_async
        alt connected
            Task->>Bus: Status connected (backoff reset)
            Task->>WS: subscribe to assets_ids (type market)
            par price frames
                WS-->>Task: price_change messages
                Task->>Bus: Data with asset_id and mid price
                Bus-->>Hook: setLivePrices, charts re-render
            and health monitor every 5 s
                Task->>WS: Ping
                WS-->>Task: Pong
                Task->>Bus: Health with latency_ms and msgs_per_sec
                Bus-->>Hook: setStats
            end
        else connect error, close frame or dropped socket
            Task->>Bus: Status retrying
            Task->>Task: sleep 1, 2, 4, 8, 16, then 30 s max
        end
    end
    Hook->>Cmd: invoke("stop_polymarket_stream") sets ws_running = false
```

Every event reaches the UI the same way: a Rust task calls `app.emit(name, payload)`, and a
hook that called `listen(name)` updates React state. Rust serializes the payload to JSON with
serde. `StreamEvent` is internally tagged (`{"type": "data" | "health" | "status", ...}`), so
the hook switches on `payload.type`.

| Event | Emitted by | Payload | Consumed by |
| :--- | :--- | :--- | :--- |
| `arena-update` | simulation loop, [`commands/simulation.rs`](../typescript/src-tauri/src/commands/simulation.rs) (every 100 ms) | `ArenaUpdate` (book snapshot, PnL, risk, algo orders) | `useArena`, `App.tsx` |
| `paper-update` | same loop | `PaperAccount` | `usePaperTrading` |
| `polymarket-streaming-event` | [`commands/streaming.rs`](../typescript/src-tauri/src/commands/streaming.rs) | `StreamEvent` (`data`, `health`, `status`) | `usePolymarket` |
| `price-update` | [`commands/exchanges.rs`](../typescript/src-tauri/src/commands/exchanges.rs) via the Rust exchange adapters in [`rust/src/web/exchanges/`](../rust/src/web/exchanges/) | `{ symbol, price, ... }` | `useMarket` |
| `training-progress` | [`commands/inference.rs`](../typescript/src-tauri/src/commands/inference.rs) (Python subprocess output) | `TrainingProgress` | `TrainingTab.tsx` |

> **Crypto feeds are migrating to Go.** The `price-update` path still runs on Rust exchange
> adapters today, but by mandate it moves to the Go daemon. The target route is: exchange
> WebSocket → one goroutine per feed → bounded fan-in dispatcher → loopback frames → Rust hub
> → the **same** Tauri event bus. The UI side therefore does not change
> ([crypto_go.md §1–§3](../moon/roadmaps/crypto_go.md), diagram 1).
