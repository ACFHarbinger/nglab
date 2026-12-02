# NGLab Quickstart

> From a fresh clone to each tier building, testing and running. Once the toolchains are
> installed, every tier below takes about five minutes. The Python tier is the exception: its
> first `uv sync` downloads PyTorch, which takes longer.

NGLab is a polyglot platform. You don't need every tier to contribute: set up the one you are
working on. To see how the tiers fit together, read [diagrams.md](diagrams.md) first. When
something breaks, check [TROUBLESHOOTING.md](TROUBLESHOOTING.md), and look up unfamiliar terms
in [GLOSSARY.md](GLOSSARY.md).

| Tier | Language | Directory | What it does |
| :--- | :--- | :--- | :--- |
| 0: hub | Rust | `rust/`, `typescript/src-tauri/` | Simulation engine (CLOB, gym env), prediction markets, `#[tauri::command]` bridge, daemon lifecycle |
| 1: HFT | C++ | `cpp/` | Sub-µs DOD hot loop; publishes metrics through shared memory |
| 2: crypto | Go | `go/` | Exchange feeds; streams to Rust over a loopback socket |
| offline | Python | `python/` (git submodule) | RL training and quant research |
| UI | TypeScript | `typescript/` | Thin Tauri/React control panel |

**Running commands.** Run every command from the **repository root** unless a block starts
with `cd`. Most steps show the `just` recipe as a trailing comment (`# just crypto::test`). The
command itself is the plain toolchain call, so it works even if a recipe misbehaves (see
[TROUBLESHOOTING §17.7](TROUBLESHOOTING.md#177-just-module-recipe-fails-with-cd-dir-no-such-file-or-directory)).

---

## 0. Prerequisites and bootstrap

| Tool | Version | Needed for |
| :--- | :--- | :--- |
| git | any recent | everything (the `python/` submodule) |
| rustup + cargo | stable | Rust hub, Tauri backend, PyO3 extension |
| Go | 1.26+ (`go.work` pins `go 1.26`) | crypto daemon |
| CMake + a C++20 compiler | CMake 3.20+, g++ 11+ / clang 14+ | HFT daemon |
| Node.js + npm | Node 20.19+ or 22.12+ (Vite 8) | UI |
| uv | recent | Python environments |
| protoc, protoc-gen-go | optional | Protobuf codegen ([ADR 0013](adr/0013-polyglot-ipc-contracts.md)); `uvx --from grpcio-tools python -m grpc_tools.protoc` works as a fallback |
| WebKitGTK 4.1 (Linux) | n/a | the Tauri desktop window only ([§17.2](TROUBLESHOOTING.md#172-tauri-on-linux-webkit2gtk-41--javascriptcoregtk-not-found)) |

```bash
git clone --recurse-submodules https://github.com/ACFHarbinger/nglab.git
cd nglab

just dev::doctor            # read-only: reports every toolchain, never installs anything
just setup                  # optional one-shot bootstrap of all tiers (see below)
cp .env.example .env        # optional: only DB / cloud storage / telemetry features read it
```

`just setup` runs `dev::doctor` in strict mode first, so it stops early if a required toolchain
is missing. It then does the following, in order:

1. `rustup update stable` and adds `rustfmt` and `clippy`.
2. Initializes the `python/` submodule if needed, then runs `uv sync` inside it.
3. Runs `npm ci` at the root.
4. Runs `go mod download`.
5. Configures `cpp/build`.
6. Installs the pre-commit hooks (installing `pre-commit` with `uv tool` if it is missing).
7. Runs `cargo install cargo-cache cargo-audit`.

If you'd rather not update your toolchain or install git hooks, skip it and follow only the
tier sections you need. Every variable in `.env.example` is documented inline, and nothing in
this quickstart needs a `.env`.

---

## 1. Rust: Tier 0 hub

```bash
cargo check -p nglab                                  # library, default features
cargo test  -p nglab --lib                            # unit tests
cargo test  -p nglab --test orderbook_integration     # one integration suite (see rust/tests/)
cargo run   -p nglab --bin nglab-cli --features tui   # terminal dashboard
```

In the TUI, `space` holds (steps), `b` buys, `s` sells, and `q` or `Esc` quits. The `tui`
feature also enables `logging`, which pulls in `rerun`, so the first build is slow.

While iterating, prefer the filtered commands above. The workspace-wide recipe
`just test::rust` runs `cargo test --all-features --workspace`, which also compiles the PyO3,
TUI and rerun features and the Tauri crate. To compile the desktop backend on its own, run
`cargo check -p tauri-app` (on Linux this needs WebKitGTK).

Start reading here:

- [`rust/src/simulation/orderbook.rs`](../rust/src/simulation/orderbook.rs): the CLOB.
- [`rust/src/simulation/gym.rs`](../rust/src/simulation/gym.rs): `TradingEnv`.
- [`typescript/src-tauri/src/commands/`](../typescript/src-tauri/src/commands/): the UI
  bridge.

## 2. Go: Tier 2 crypto daemon

```bash
cd go
go vet ./... && go test -race ./...                     # just crypto::test
go build -o build/crypto-daemon ./cmd/crypto-daemon     # just crypto::build  (go/build/ is git-ignored)
go run ./cmd/crypto-daemon --port=54321                 # just crypto::run 54321
```

You should see `crypto-daemon: starting loopback bridge on 127.0.0.1:54321`. Ctrl-C prints
`crypto-daemon: shut down cleanly`.

- The daemon only ever binds `127.0.0.1`.
- `--port` is required. In the full system, the Rust hub chooses a free port and passes it in.
- The wire format is 4-byte big-endian length + payload, implemented in
  [`go/internal/loopback/server.go`](../go/internal/loopback/server.go).

## 3. C++: Tier 1 HFT daemon

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release    # just hft::build  (cpp/build/ is git-ignored)
cmake --build cpp/build -j
ctest --test-dir cpp/build --output-on-failure          # just hft::test  (reconfigures as Debug)
./cpp/build/hft_daemon --iters=1000                     # just hft::run --iters=1000
```

The bounded run publishes 1000 snapshots to the `/nglab_hft_metrics` shared-memory segment and
exits. On a clean exit, it unlinks the segment. To watch a live segment:

```bash
./cpp/build/hft_daemon --spin &         # busy-spins one core until signalled
ls -l /dev/shm/nglab_hft_metrics        # 64-byte segment, mode -rw------- (0600)
kill %1                                 # SIGTERM: clean exit also unlinks the segment
```

The writer uses a **seqlock**: `seq` is odd while a snapshot is being written and even when it
is stable. See [`cpp/include/shm_metrics.hpp`](../cpp/include/shm_metrics.hpp). This tier
never uses sockets. Use `--shm=/some_name` to run more than one daemon side by side.

## 4. Python: offline strategy brain

```bash
git submodule update --init python      # only if you cloned without --recurse-submodules
uv sync                                 # root .venv: ML deps + builds the nglab PyO3 extension
uv run maturin develop --uv --release   # rebuild the extension after changing Rust code
```

`uv sync` uses the root `pyproject.toml`, whose `[tool.maturin]` section builds `rust/` with the
`python` and `extension-module` features into `nglab._nglab`. The root `.venv` is also the
interpreter that VS Code and the Tauri inference commands expect. A smoke test:

```bash
uv run python - <<'EOF'
import numpy as np
import nglab

env = nglab.TradingEnv(initial_capital=10_000.0, lookback=30, max_steps=200, enable_logging=False, seed=42)
env.load_prices_py(list(100 + np.cumsum(np.random.default_rng(0).normal(0, 1, 500))))
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(1)   # 0 = hold, 1 = buy, 2 = sell
print(obs.shape, reward, terminated, truncated)
EOF
```

From there, the training entry point is `uv run python python/src/main.py --help`. The full
pipeline is diagram 3 in [diagrams.md](diagrams.md#3-training-pipeline-gym--policy--training-loop).
The submodule's own test suite runs from inside it: `cd python && uv sync && uv run pytest`.

## 5. TypeScript: Tauri UI

```bash
npm ci --no-audit --no-fund               # at the repo ROOT: npm workspaces share one lockfile
npm run dev --prefix typescript           # Vite only, http://localhost:1420 (no Rust backend)
npm run tauri dev                         # full desktop app; compiles the tauri-app crate first
npm test --prefix typescript -- --run     # Vitest, single run (no watch)
```

- `npm ci` warns that `cypress` has install scripts not covered by `allowScripts`. This is
  expected, and it only affects the Cypress E2E binary
  ([§17.6](TROUBLESHOOTING.md#176-npm-warn-install-scripts-packages-have-install-scripts-not-yet-covered-by-allowscripts)).
- The UI is a thin consumer. It calls `invoke("<command>")` and `listen("<event>")`, and the
  hooks live in [`typescript/src/hooks/`](../typescript/src/hooks/).
- Port 1420 is fixed (`strictPort`). If it is taken, see
  [§17.5](TROUBLESHOOTING.md#175-address-already-in-use-ports-1420-1421-and-the-loopback-port).

## 6. Editor

Open the repository root in VS Code and accept the recommended extensions. The committed
[`.vscode/settings.json`](../.vscode/settings.json) gives you:

- format-on-save for every tier;
- clippy on save;
- Ruff fixes on save;
- ESLint rooted at `typescript/`;
- CMake Tools pointed at `cpp/`.

The details are in [DEVELOPMENT.md](DEVELOPMENT.md#vs-code-recommended).

## 7. Where next

| To... | Read |
| :--- | :--- |
| See how the tiers connect | [diagrams.md](diagrams.md), [ARCHITECTURE.md](ARCHITECTURE.md) |
| Learn the IPC wire contracts | [ADR 0013](adr/0013-polyglot-ipc-contracts.md) |
| Decode jargon (CLOB, seqlock, TWAP, ...) | [GLOSSARY.md](GLOSSARY.md) |
| Know which language a change belongs in | [`.agent/AGENTS.md`](../.agent/AGENTS.md#polyglot-language-boundaries-strict--enforced) |
| Find open work | [`moon/ROADMAP.md`](../moon/ROADMAP.md) and [`moon/roadmaps/`](../moon/roadmaps/) |
| Fix a broken setup | [TROUBLESHOOTING.md](TROUBLESHOOTING.md#17-polyglot-toolchain--ipc-scenarios) |
| Contribute | [`git/CONTRIBUTING.md`](../git/CONTRIBUTING.md) |
