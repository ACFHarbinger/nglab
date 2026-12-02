# NGLab Development Guide

<a href="https://www.gnu.org/licenses/agpl-3.0"><img alt="License: AGPL v3" src="https://img.shields.io/badge/License-AGPL_v3-blue.svg"></a>
<a href="https://www.python.org/"><img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white"></a>
<a href="https://www.rust-lang.org/"><img alt="Rust" src="https://img.shields.io/badge/Rust-1.80%2B-000000?logo=rust&logoColor=white"></a>
<a href="https://tauri.app/"><img alt="Tauri" src="https://img.shields.io/badge/Tauri-2.0-FFC131?logo=tauri&logoColor=white"></a>

> **Your complete reference for setting up, running, and debugging NGLab.**

## Table of Contents

1. [Quick Start](#quick-start)
2. [Environment Setup](#environment-setup)
3. [IDE Configuration](#ide-configuration)
4. [Environment Variables](#environment-variables)
5. [Local Development](#local-development)
6. [Building Components](#building-components)
7. [Database Setup](#database-setup)
8. [Performance Profiling](#performance-profiling)
9. [Cross-Language Debugging](#cross-language-debugging)
10. [Common Development Tasks](#common-development-tasks)

---

## Quick Start

For a per-tier walkthrough, see **[QUICKSTART.md](QUICKSTART.md)**. The short version:

```bash
git clone --recurse-submodules https://github.com/acfharbinger/nglab.git
cd nglab
just dev::doctor    # Read-only check of every tier's toolchain
just setup          # Installs Rust, Python, TypeScript, Go and C++ prerequisites + hooks
uv sync             # Root .venv; builds the nglab PyO3 extension
cargo test -p nglab --lib
```

---

## Environment Setup

### Prerequisites

| Tool        | Version | Installation                                                      |
| ----------- | ------- | ----------------------------------------------------------------- |
| **Rust**    | 1.75+   | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| **Python**  | 3.11+   | `uv python install 3.11` or system package manager                |
| **Node.js** | 20.19+ / 22.12+ | `nvm install 22` or [nodejs.org](https://nodejs.org)      |
| **uv**      | Latest  | `curl -LsSf https://astral.sh/uv/install.sh \| sh`                |
| **Just**    | 1.33+   | `cargo install just`                                              |
| **Go**      | 1.26+   | [go.dev/dl](https://go.dev/dl)                                    |
| **CMake + C++20 compiler** | CMake 3.20+ | `sudo apt install cmake build-essential`         |
| **protoc** (optional) | any | `sudo apt install protobuf-compiler`, or the `uvx --from grpcio-tools python -m grpc_tools.protoc` fallback |

Run `just dev::doctor` to check all of these at once. It only reads; it installs nothing.

### Automated Setup

The recommended way to set up your development environment:

```bash
just setup
```

This command:

1. Runs `just dev::doctor true` and stops if a required toolchain is missing.
2. Updates the Rust toolchain and installs `rustfmt` and `clippy`.
3. Initializes the `python/` submodule if needed, then runs `uv sync` inside it.
4. Installs Node.js dependencies with `npm ci` **at the repo root** (npm workspaces, one
   lockfile).
5. Downloads Go modules (`go mod download`) and configures the C++ tree (`cmake -S cpp -B
   cpp/build`).
6. Sets up pre-commit hooks, installing `pre-commit` with `uv tool install` if it is missing.
7. Installs development tools (`cargo-cache`, `cargo-audit`).

### Manual Setup

If automated setup fails, follow these steps:

**Rust:**

```bash
rustup update stable
rustup component add rustfmt clippy
cargo build
```

**Python** (from the repo root, whose `pyproject.toml` holds the `[tool.maturin]` config):

```bash
uv sync                                 # Creates .venv, installs deps, builds nglab._nglab
uv run maturin develop --uv --release   # Rebuild the extension after Rust changes
```

**TypeScript** (from the repo root):

```bash
npm ci                                  # npm workspaces: one lockfile at the root
npm run build --prefix typescript       # tsc + vite build
```

**Go and C++:**

```bash
(cd go && go mod download && go test -race ./...)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
```

**Tauri Dependencies (Linux):** see
[TROUBLESHOOTING §17.2](TROUBLESHOOTING.md#172-tauri-on-linux-webkit2gtk-41--javascriptcoregtk-not-found)
for the full Debian/Ubuntu, Fedora and Arch package lists (WebKitGTK **4.1**, libsoup 3,
appindicator, librsvg, xdo).

---

## IDE Configuration

### VS Code (Recommended)

The repository ships a recommended workspace configuration. These are the only two files under
`.vscode/` that are tracked; everything else there stays personal and git-ignored:

- [`.vscode/extensions.json`](../.vscode/extensions.json): VS Code offers to install these on first
  open. They cover rust-analyzer + CodeLLDB, Even Better TOML, Python + Ruff, Prettier + ESLint +
  Tailwind, Tauri, Go, CMake Tools + C/C++, Protobuf, Mermaid preview (for
  [diagrams.md](diagrams.md)) and `just` syntax.
- [`.vscode/settings.json`](../.vscode/settings.json): format-on-save for every tier, using
  rust-analyzer for Rust, Ruff for Python (fix-all and import sorting on save), Prettier for
  TS/JS/JSON/CSS, and gopls for Go. It also sets:
  - **Clippy on save**: `rust-analyzer.check.command = "clippy"`. The older
    `checkOnSave.command` spelling is deprecated.
  - **`rust-analyzer.cargo.targetDir = true`**: rust-analyzer builds into its own subdirectory of
    `target/`, so editor checks don't hold the Cargo build lock while you run `cargo` in a
    terminal.
  - **Default Cargo features only**: the settings don't enable `"all"`. That would also turn on
    `extension-module`, `tui` and `logging` (the heavy `rerun` dependency). To analyze the PyO3
    bindings, add `"rust-analyzer.cargo.features": ["python"]` to your user settings.
  - **ESLint** runs from `typescript/`, where the flat config lives.
  - **CMake Tools** points at `cpp/`, using the same `cpp/build` directory as `just hft::build`.
  - **Python interpreter**: `.venv/bin/python`, which is the root `uv sync` environment.

**Launch Configurations (`.vscode/launch.json`, personal, not tracked; example):**

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Python: Train PPO",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/python/src/main.py",
      "console": "integratedTerminal",
      "env": { "PYTHONPATH": "${workspaceFolder}/python/src" }
    },
    {
      "name": "Rust: Debug Tests",
      "type": "lldb",
      "request": "launch",
      "cargo": { "args": ["test", "--no-run"], "filter": { "kind": "test" } }
    },
    {
      "name": "Tauri: Dev",
      "type": "node",
      "request": "launch",
      "runtimeExecutable": "npm",
      "runtimeArgs": ["run", "tauri", "dev"],
      "cwd": "${workspaceFolder}/typescript"
    }
  ]
}
```

### PyCharm / RustRover

**PyCharm Setup:**

1. Open `python/` as project root
2. Set interpreter to `.venv/bin/python`
3. Mark `src/` as Sources Root
4. Enable pytest as test runner

**RustRover Setup:**

1. Open root directory containing `Cargo.toml`
2. Configure Clippy as external linter
3. Enable format on save with rustfmt

---

## Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

### Core Configuration

| Variable     | Default       | Description                                    |
| ------------ | ------------- | ---------------------------------------------- |
| `NGLAB_ENV`  | `development` | Environment: development, staging, production  |
| `DEBUG_MODE` | `false`       | Enable debug logging and assertions            |
| `LOG_LEVEL`  | `INFO`        | Logging verbosity: DEBUG, INFO, WARNING, ERROR |

### Database

| Variable      | Default     | Description                  |
| ------------- | ----------- | ---------------------------- |
| `DB_HOST`     | `localhost` | PostgreSQL host              |
| `DB_PORT`     | `5432`      | PostgreSQL port              |
| `DB_NAME`     | `nglab`     | Database name                |
| `DB_USER`     | `postgres`  | Database user                |
| `DB_PASSWORD` | -           | Database password (required) |

### GPU / Training

| Variable                | Default | Description                      |
| ----------------------- | ------- | -------------------------------- |
| `CUDA_VISIBLE_DEVICES`  | `0`     | GPU device IDs (comma-separated) |
| `NGLAB_DEVICE`          | `cuda`  | Training device: cuda, cpu, mps  |
| `NGLAB_BATCH_SIZE`      | `64`    | Training batch size              |
| `NGLAB_MIXED_PRECISION` | `true`  | Enable FP16/BF16 training        |

### Monitoring

| Variable                      | Default                 | Description              |
| ----------------------------- | ----------------------- | ------------------------ |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` | Jaeger/OTLP endpoint     |
| `WANDB_API_KEY`               | -                       | Weights & Biases API key |
| `MLFLOW_TRACKING_URI`         | `http://localhost:5000` | MLflow server URI        |

---

## Local Development

### Development Servers

**Tauri Desktop App (Hot Reload):**

```bash
npm run tauri dev        # from the repo root; `just serve` currently fails (TROUBLESHOOTING §17.7)
```

`just dev` does **not** start the app: `dev` is a module name, so it runs that module's first
recipe, `dev::setup`.

**Python API Server:**

```bash
cd python
uvicorn src.api.app:app --reload --port 8000
```

**Jupyter Notebooks:**

```bash
cd python && jupyter notebook
```

### Watch Mode

**Rust (auto-rebuild on change):**

```bash
cargo watch -x 'check -p nglab' -x 'test -p nglab --lib'   # needs cargo-watch (just dev::install-tools)
```

**TypeScript (Vite hot reload):**

```bash
npm run dev --prefix typescript   # http://localhost:1420
```

### Code Quality Loop

The `just` shorthands (`just pre-push`, which chains `fmt`, `lint` and `test-all`, plus
`just fix`) delegate to `tools/` modules whose `cd <tier>` steps currently fail
([TROUBLESHOOTING §17.7](TROUBLESHOOTING.md#177-just-module-recipe-fails-with-cd-dir-no-such-file-or-directory)).
Until those modules are fixed, run the per-tier commands from the repo root:

```bash
# Format
cargo fmt --all
(cd go && gofmt -w .)
npx prettier --write "typescript/src/**/*.{ts,tsx}"   # npx fetches Prettier; it is not a dependency

# Lint
cargo clippy -p nglab -- -D warnings
(cd go && go vet ./...)
npm run lint --prefix typescript

# Test
cargo test -p nglab --lib
(cd go && go test -race ./...)
ctest --test-dir cpp/build --output-on-failure
npm test --prefix typescript -- --run
```

---

## Building Components

### Build Everything

`just build-all` (alias of `just build::all`) builds Rust, the Python extension, TypeScript,
Go and C++ in turn. Only its `build::rust` step currently works (see the note above); for the
others, use the commands in the table below.

### Individual Components

Run these from the repo root. The `just` recipe is listed for reference; see
[TROUBLESHOOTING §17.7](TROUBLESHOOTING.md#177-just-module-recipe-fails-with-cd-dir-no-such-file-or-directory)
if a module recipe fails with a `cd` error.

| Component            | Command                                         | `just` recipe          | Output                          |
| -------------------- | ----------------------------------------------- | ---------------------- | ------------------------------- |
| **Rust Library**     | `cargo build --release`                         | `just build::rust`     | `target/release/libnglab.so`    |
| **Python Extension** | `uv run maturin develop --uv --release`         | n/a (see note below)   | `nglab/_nglab.*.so` in `.venv`  |
| **TypeScript/Web**   | `npm run build --prefix typescript`             | `just build::typescript` | `typescript/dist/`            |
| **Tauri Desktop**    | `npm run tauri build`                           | `just build::tauri`    | Platform-specific bundle        |
| **Go crypto daemon** | `cd go && go build -o build/crypto-daemon ./cmd/crypto-daemon` | `just crypto::build` | `go/build/crypto-daemon` |
| **C++ HFT daemon**   | `cmake -S cpp -B cpp/build && cmake --build cpp/build -j` | `just hft::build` | `cpp/build/hft_daemon`   |

Note: `just build::python` runs `maturin` inside `python/`, which is the ML submodule with its
own setuptools `pyproject.toml`. The maturin config lives in the root `pyproject.toml`, so run
maturin from the root.

### Release Builds

```bash
# Production Rust build
cargo build --release --all-features

# Production Python wheel (root pyproject.toml → rust/ via [tool.maturin])
uv run maturin build --release

# Production Tauri app
cd typescript && npm run tauri build
```

---

## Database Setup

### Local PostgreSQL

**Docker (Recommended):**

```bash
docker run -d \
  --name nglab-postgres \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=nglab \
  -p 5432:5432 \
  postgres:16
```

**System Install:**

```bash
# Ubuntu
sudo apt install postgresql
sudo -u postgres createdb nglab

# macOS
brew install postgresql@16
createdb nglab
```

### Redis Cache

```bash
docker run -d --name nglab-redis -p 6379:6379 redis:7-alpine
```

### Full Local Stack

```bash
docker compose up -d  # Starts PostgreSQL, Redis, Jaeger
```

### Database Migrations

```bash
# Apply migrations
cd migrations && psql -U postgres -d nglab -f V001__initial.sql

# Reset the local credential databases (what `just command::reset-credentials` intends)
rm -f assets/secrets/*.db
```

---

## Performance Profiling

### Rust Profiling

**Flamegraph (CPU):**

```bash
cargo flamegraph -p nglab --bench orderbook_bench   # (just bench::profile orderbook_bench)
```

**Criterion Benchmarks:**

```bash
just bench-run          # just bench::rust
# or: cargo bench -p nglab
```

**Memory (Valgrind):**

```bash
valgrind --tool=massif target/release/nglab
ms_print massif.out.*
```

### Python Profiling

**py-spy (CPU sampling):**

```bash
py-spy record -o profile.svg -- python python/src/main.py   # run from the repo root
```

**cProfile (deterministic):**

```bash
python -m cProfile -o profile.prof python/src/main.py
snakeviz profile.prof
```

**Memory Profiling:**

```bash
python -m memory_profiler python/src/main.py
```

**PyTorch Profiler:**

```python
import torch.profiler as profiler

with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA]) as prof:
    model(input)

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

### GPU Monitoring

```bash
# Real-time GPU usage
watch -n 1 nvidia-smi

# PyTorch memory summary
python -c "import torch; print(torch.cuda.memory_summary())"
```

---

## Cross-Language Debugging

### Rust ↔ Python (PyO3)

**Debug Rust from Python:**

```bash
# Build with debug symbols
cd python && maturin develop

# Run Python with Rust debugger attached
rust-gdb --args python your_script.py
```

**Common Issues:**

- `ImportError: libnglab.so` → Run `maturin develop`
- Segfault in Rust → Enable `RUST_BACKTRACE=full`

### Rust ↔ TypeScript (Tauri)

**Debug Tauri Backend:**

```bash
cd typescript
RUST_BACKTRACE=1 npm run tauri dev
```

**Inspect IPC Events:**

```typescript
// In React component
import { listen } from "@tauri-apps/api/event";

useEffect(() => {
  const unlisten = listen("arena-update", (event) => {
    console.log("Received:", event.payload);
  });
  return () => {
    unlisten.then((f) => f());
  };
}, []);
```

---

## Common Development Tasks

### Adding a New Python Module

```bash
# 1. Create module
mkdir -p python/src/mymodule
touch python/src/mymodule/__init__.py

# 2. Add to pyproject.toml if needed

# 3. Run tests
cd python && pytest tests/unit/test_mymodule.py -v
```

### Adding a New Rust Module

```bash
# 1. Create module file
touch rust/src/mymodule.rs

# 2. Register in lib.rs
echo "pub mod mymodule;" >> rust/src/lib.rs

# 3. Expose to Python via PyO3 (if needed)
# Add #[pymodule] function in lib.rs

# 4. Rebuild Python extension (from the repo root)
uv run maturin develop --uv --release
```

### Adding a React Component

```bash
# 1. Create component
touch typescript/src/components/MyComponent.tsx

# 2. Add to App.tsx or relevant parent

# 3. Test
cd typescript && npm test
```

### Running Specific Tests

```bash
# Rust - single test
cargo test test_orderbook_matching

# Python - single file
cd python && pytest tests/unit/test_vae.py -v

# Python - single test
cd python && pytest tests/unit/test_vae.py::test_forward_pass -v

# TypeScript
cd typescript && npm test -- --grep "MyComponent"
```

---

## Troubleshooting Development Issues

| Issue                               | Solution                                                |
| ----------------------------------- | ------------------------------------------------------- |
| `ModuleNotFoundError: nglab`        | Run `uv run maturin develop --uv --release` (repo root) |
| Rust build fails with linker errors | Install system deps: `sudo apt install build-essential` |
| TypeScript types out of sync        | Run `npm run build` to regenerate                       |
| Pre-commit hooks failing            | Run `just fix` to auto-fix                              |
| GPU not detected                    | Check `CUDA_VISIBLE_DEVICES` and `nvidia-smi`           |

For more issues, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

**Happy Coding! 🚀**
