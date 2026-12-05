# NGLab Field Repair Manual: Troubleshooting Guide

<a href="https://www.gnu.org/licenses/agpl-3.0"><img alt="License: AGPL v3" src="https://img.shields.io/badge/License-AGPL_v3-blue.svg"></a>

> **Diagnosis > Guesswork**.
> This document maps "Symptoms" to "Root Causes" and "Cures".

This comprehensive troubleshooting guide is organized by symptom category. Use the table of contents to quickly navigate to your issue.

---

## Table of Contents

1.  [Quick Diagnostics: The Health Check](#1-quick-diagnostics-the-health-check)
2.  [Environment Issues](#2-environment-issues)
3.  [Build Failures](#3-build-failures)
4.  [Runtime Crashes](#4-runtime-crashes)
5.  [Logic Errors](#5-logic-errors)
6.  [Performance Bottlenecks](#6-performance-bottlenecks)
7.  [Network & API Issues](#7-network--api-issues)
8.  [Database Issues](#8-database-issues)
9.  [GUI/Tauri Issues](#9-guitauri-issues)
10. [Docker & Deployment Issues](#10-docker--deployment-issues)
11. [Common Error Messages Reference](#11-common-error-messages-reference)
12. [Asking for Help](#12-asking-for-help)
13. [GPU / CUDA Troubleshooting](#13-gpu--cuda-troubleshooting)
14. [Distributed Training Issues](#14-distributed-training-issues)
15. [Advanced ML Debugging](#15-advanced-ml-debugging)
16. [Quick Reference: Error → Fix](#16-quick-reference-error--fix)
17. [Polyglot Toolchain & IPC Scenarios](#17-polyglot-toolchain--ipc-scenarios)

---

## 1. Quick Diagnostics: The Health Check

Before diving deep, run the read-only toolchain check. It installs nothing:

```bash
# Every tier's toolchain, optional codegen/desktop deps, and workspace state.
just dev::doctor
```

**Example output** (a fresh checkout with no submodule or `.venv` yet; versions will differ):

```text
Required toolchains:
  [ok]   git              git version 2.53.0
  [ok]   rustup           rustup 1.29.2 (d8c92c676 2026-10-21)
  [ok]   cargo            cargo 1.99.1 (5f94df478 2026-08-27)
  [ok]   uv               uv 0.13.6 (x86_64-unknown-linux-gnu)
  [ok]   node             v26.13.0
  [ok]   npm              11.20.0
  [ok]   go               go version go1.27.4 linux/amd64
  [ok]   cmake            cmake version 4.2.3
  [ok]   c++              c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0
Optional (codegen, hooks, desktop shell):
  [warn] protoc           not on PATH; Protobuf codegen can fall back to: uvx --from grpcio-tools python -m grpc_tools.protoc
  [ok]   protoc-gen-go    ~/go/bin/protoc-gen-go
  [warn] pre-commit       uv tool install pre-commit
  [ok]   webkit2gtk-4.1   2.52.6
Workspace state:
  [warn] python/          submodule not initialised: git submodule update --init python
  [ok]   node_modules     present (repo root)
  [warn] .venv            run 'uv sync' at the repo root for the nglab Python extension
✅ All required toolchains found.
```

For any `[MISS]` or `[warn]` line, follow the hint printed next to it, or the relevant section
below. `just dev::doctor true` exits non-zero when a required tool is missing, and `just setup`
runs it in that strict mode first. For the polyglot-specific failures (Go, C++, shared memory,
ports, npm), go straight to [§17](#17-polyglot-toolchain--ipc-scenarios).

### Quick Fix Commands

| Issue                    | Quick Fix                                                         |
| ------------------------ | ----------------------------------------------------------------- |
| Rust not found           | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| Python venv missing      | `uv sync`                                                         |
| Node modules missing     | `npm ci` (at the repo root: npm workspaces, one lockfile)         |
| Rust extension not built | `uv run maturin develop --uv --release` (at the repo root)        |

---

## 2. Environment Issues

### 2.1 Rust / Cargo

#### Symptom: `error: linker 'cc' not found`

- **Cause**: Missing system build essentials.
- **Fix**:
  ```bash
  sudo apt update && sudo apt install build-essential pkg-config libssl-dev
  ```

#### Symptom: `PyO3: undefined symbol: _Py_NoneStruct`

- **Context**: Running a Rust binary that depends on `pyo3` but isn't a Python extension module.
- **Cause**: You cannot run `cargo run` on a `cdylib` crate meant for Python import.
- **Fix**:
  - Do NOT run `cargo run` for the library.
  - Use `maturin develop` to build and install into your venv.
  - Run the _Python entry point_ that imports the Rust `.so`.

#### Symptom: `custom-build` Metadata Error

- **Cause**: `protobuf-codegen` failing to find `protoc`.
- **Fix**:
  ```bash
  sudo apt install protobuf-compiler
  ```
- **See also**: [§17.3](#173-go-protoc-or-protoc-gen-go-missing) for `protoc-gen-go` and the
  `uvx` fallback.

#### Symptom: `error[E0433]: failed to resolve: use of undeclared crate or module`

- **Cause**: Missing dependency in `Cargo.toml` or workspace member not configured.
- **Fix**:
  ```bash
  # Check if the crate is in workspace members
  grep -r "members" Cargo.toml
  # Add missing dependency
  cargo add <crate_name>
  ```

### 2.2 Python / UV

#### Symptom: `ModuleNotFoundError: No module named 'nglab'`

- **Cause**: The Rust extension hasn't been built/installed into the current virtual environment.
- **Fix** (from the repo root, whose `pyproject.toml` holds the `[tool.maturin]` config):
  ```bash
  uv sync                                 # creates .venv and builds nglab._nglab
  uv run maturin develop --uv --release   # rebuild after changing Rust code
  ```
  Don't run maturin inside `python/`. That directory is the ML submodule, and its
  `pyproject.toml` is a setuptools project with no `[tool.maturin]` section. This is also why
  `just build::python` (`cd python && maturin develop`) cannot build the extension.

#### Symptom: `RuntimeError: PyTorch not compiled with CUDA enabled`

- **Cause**: You installed the CPU-only version of Torch.
- **Fix**:
  ```bash
  uv pip install torch --index-url https://download.pytorch.org/whl/cu118 --force-reinstall
  ```

#### Symptom: `ImportError: libcudnn.so.8: cannot open shared object file`

- **Cause**: CUDA libraries not in PATH.
- **Fix**:
  ```bash
  export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
  # Add to ~/.bashrc for persistence
  ```

#### Symptom: `TypeError: 'NoneType' object is not subscriptable` during config loading

- **Cause**: Hydra configuration file missing or malformed.
- **Fix**:
  - Check that the YAML file you passed exists. The shared config is
    `python/configs/config.yaml`. `python/src/main.py` takes a preset path as its first
    argument; `--list-presets` lists the bundled ones.
  - Validate YAML syntax: `python -c "import yaml; yaml.safe_load(open('python/configs/config.yaml'))"`

### 2.3 Tauri / Frontend

#### Symptom: `WebView2Loader.dll not found` (Windows)

- **Cause**: Missing webview runtime.
- **Fix**: Install the "Evergreen Bootstrapper" from Microsoft.

#### Symptom: `EACCES: permission denied, access '/usr/lib/node_modules'`

- **Cause**: You are running npm with global permissions improperly.
- **Fix**: Do not use `sudo`. Use `nvm` to manage node versions.

#### Symptom: `Cannot find module 'typescript'`

- **Cause**: Node modules not installed.
- **Fix** (from the repo root; npm workspaces keep a single `package-lock.json` there):
  ```bash
  rm -rf node_modules typescript/node_modules
  npm ci --no-audit --no-fund
  ```
  Don't delete `package-lock.json`. `npm ci` installs exactly what it pins.

---

## 3. Build Failures

### 3.1 Rust Build Failures

#### Symptom: `error: could not compile 'nglab'`

- **Diagnosis**:
  1.  Read the full error message—Rust errors are descriptive.
  2.  Check for missing system dependencies.
- **Common Causes**:
  - Missing `openssl-dev`: `sudo apt install libssl-dev`
  - Missing `pkg-config`: `sudo apt install pkg-config`

#### Symptom: `error[E0308]: mismatched types` in PyO3 code

- **Cause**: Rust-Python type mismatch.
- **Fix**: Check that your `#[pyfunction]` return types match PyO3 expectations.

### 3.2 Python Build Failures

#### Symptom: `maturin develop` fails with `PEP 517` error

- **Cause**: Virtual environment not activated or corrupted.
- **Fix**:
  ```bash
  deactivate
  rm -rf .venv
  uv sync
  source .venv/bin/activate
  maturin develop
  ```

### 3.3 TypeScript Build Failures

#### Symptom: `TS2307: Cannot find module` for internal imports

- **Cause**: TypeScript path aliases not configured.
- **Fix**: Check `tsconfig.json` for correct `paths` configuration.

#### Symptom: `FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory`

- **Cause**: Node.js running out of memory during build.
- **Fix**:
  ```bash
  export NODE_OPTIONS="--max-old-space-size=8192"
  npm run build
  ```

---

## 4. Runtime Crashes

### 4.1 Rust Panics (Core Dump)

**Symptom**: The terminal says `thread 'main' panicked at '...'`.

**Action**: Backtrace it.

```bash
# Run with backtrace enabled
RUST_BACKTRACE=1 cargo run --bin nglab-cli
```

**Common Panics**:

| Panic Message                             | Cause                         | Fix                                             |
| ----------------------------------------- | ----------------------------- | ----------------------------------------------- |
| `index out of bounds`                     | Accessing beyond array length | Check loop bounds, use `.get()` instead of `[]` |
| `called Option::unwrap() on a None value` | Unwrapping empty Option       | Use pattern matching or `if let`                |
| `borrow error`                            | RefCell double borrow         | Reduce scope of first borrow                    |
| `arithmetic overflow`                     | Integer overflow              | Use `checked_add()` or `saturating_add()`       |

### 4.2 Python Segfaults (Segmentation Fault)

**Symptom**: Process exits with `Exit Code 139` with no Python traceback.

**Root Cause**: Typically undefined behavior in the Rust `unsafe` block or invalid pointer access in PyO3.

**Action**: Debug with GDB/LLDB.

```bash
gdb --args python python/src/main.py
(gdb) run
# ... Wait for crash ...
(gdb) bt
```

Look for the top frame. If it's inside `libnglab.so`, it's a Rust bug. File a critical issue.

### 4.3 Python Exceptions

**Symptom**: Standard Python traceback.

**Diagnosis**:

1.  Read the full traceback from bottom to top.
2.  The last frame is where the error occurred.
3.  Check the error type (KeyError, ValueError, etc.).

---

## 5. Logic Errors

### 5.1 The Agent isn't learning (Reward stays flat)

**Diagnosis Checklist**:

1.  **Check Normalization**: Are inputs normalized to $\mathcal{N}(0,1)$? Raw prices (e.g., 20,000) break neural net gradients.
    - _Fix_: Ensure `ObservationNormalizer` is active in `gym.rs`.
2.  **Check Rewards**: Is the reward signal strictly zero?
    - _Fix_: Print `reward` at every step. Ensure `transaction_cost` isn't eating all profits.
3.  **Check Entropy**: If entropy drops to 0 immediately, the Learning Rate is too high.
    - _Fix_: Reduce LR by 10x.
4.  **Check Gradient Flow**: Are gradients NaN or zero?
    - _Fix_: Use gradient clipping and check for division by zero.

### 5.2 Order Book Desync

**Symptom**: Frontend shows a price of $100, but Agent buys at $101.

**Cause**: Physics/Rendering Latency mismatch.

- The Rust engine operates at 10kHz.
- The UI updates at 60Hz.
- The UI is showing "old news".

**Fix**: Trust the logs, not the UI. The UI is a downsampled approximation of the truth.

### 5.3 Model Predicts Constant Values

**Symptom**: The model always outputs the same action/prediction.

**Causes**:

1.  **Dead ReLU**: All neurons have become inactive.
2.  **Collapsed VAE**: KL divergence dominating, latent space unused.
3.  **Mode Collapse in GAN**: Generator found a single "safe" output.

**Fixes**:

1.  Use LeakyReLU instead of ReLU.
2.  Implement KL annealing in VAE training.
3.  Use spectral normalization in GAN.

### 5.4 Overfitting to Training Data

**Symptom**: Excellent training metrics, poor validation/test metrics.

**Fixes**:

1.  Add dropout layers.
2.  Use data augmentation.
3.  Reduce model capacity (fewer layers/parameters).
4.  Increase regularization (weight decay).

---

## 6. Performance Bottlenecks

### 6.1 Slow Step Times (>10ms)

**Action**: Profile it.

```bash
# Install samply
cargo install samply

# Profile the execution
samply record python python/src/main.py
```

View the flamegraph.

- If `PyO3::to_py_object` is huge: You are copying data. Switch to `numpy` views.
- If `Mutex::lock` is huge: You have high thread contention between the GUI reader and the simulation writer. Use `RwLock` or double-buffering.

### 6.2 GPU Starvation (0% Util)

**Cause**: The CPU isn't feeding data fast enough.

**Fix**:

- Increase `num_envs` (Vectorized Environments).
- Move `ObservationNormalizer` to Rust (prevent Python GIL lock).
- Use async data loading with `num_workers > 0` in DataLoader.

### 6.3 Memory Leaks

**Symptom**: Memory usage grows continuously over time.

**Diagnosis**:

```bash
# Python memory profiling
pip install memory-profiler
python -m memory_profiler python/src/main.py
```

**Common Causes**:

1.  Storing all history in a list that never gets cleared.
2.  Circular references preventing garbage collection.
3.  Large tensors not being freed (use `del tensor; torch.cuda.empty_cache()`).

### 6.4 Slow Training

**Symptom**: Training takes hours/days when it should take minutes/hours.

**Checklist**:

1.  Is GPU being used? Check `nvidia-smi`.
2.  Is data loading the bottleneck? Check if GPU util is <50%.
3.  Is the model too large? Profile forward/backward pass times.

---

## 7. Network & API Issues

### 7.1 Polymarket API Errors

#### Symptom: `HTTPError: 429 Too Many Requests`

- **Cause**: Rate limiting.
- **Fix**: Implement exponential backoff:
  ```python
  import time
  for i in range(5):
      try:
          response = api.request()
          break
      except RateLimitError:
          time.sleep(2 ** i)
  ```

#### Symptom: `ConnectionError: Connection refused`

- **Cause**: API server down or network issue.
- **Fix**: Check internet connection; retry later.

### 7.2 WebSocket Disconnections

**Symptom**: Stream stops receiving updates.

**Fix**: Implement reconnection logic with exponential backoff.

---

## 8. Database Issues

### 8.1 SQLite Locked

#### Symptom: `sqlite3.OperationalError: database is locked`

- **Cause**: Multiple instances of the scraper or backend accessing `markets.db`.
- **Fix**:
  - Ensure only one process writes to the database.
  - If the local credential databases become corrupted, delete them from the repo root with `rm -f assets/secrets/*.db`. This is what `just command::reset-credentials` is meant to do, but that recipe currently runs from `tools/command/`; see [§17.7](#177-just-module-recipe-fails-with-cd-dir-no-such-file-or-directory).

### 8.2 Database Corruption

**Symptom**: `database disk image is malformed`

**Fix**:

```bash
# Backup corrupted database
mv markets.db markets.db.bak

# Create fresh database
python -c "from nglab.db import init_db; init_db()"
```

---

## 9. GUI/Tauri Issues

### 9.1 Blank Screen on Launch

**Symptom**: Tauri window opens but shows white/blank screen.

**Causes**:

1.  Frontend build failed.
2.  Incorrect asset paths.

**Fix**:

```bash
cd typescript
npm run build
npm run tauri dev
```

### 9.2 "arena-update" events not firing

- **Cause**: The Rust backend loop is not started or the Mutex is deadlocked.
- **Fix**: The loop is `start_simulation` in `typescript/src-tauri/src/commands/simulation.rs`. It only emits after the frontend invokes `start_simulation`, and while `ArenaState.running` is `true`. Check the Tauri console for panics: a panic while holding the `env` mutex poisons it, and every later `lock().unwrap()` then fails. Also make sure the hook is not gated off by `useStreamingGuard` (global streaming toggle, login).

### 9.3 Charts Not Rendering

**Symptom**: Chart containers exist but no data appears.

**Causes**:

1.  Data format mismatch.
2.  Chart library not initialized.

**Fix**: Check browser console for JavaScript errors. Verify data shape matches chart expectations.

---

## 10. Docker & Deployment Issues

### 10.1 Docker Build Failures

#### Symptom: `COPY failed: file not found`

- **Cause**: File path in Dockerfile is relative to wrong context.
- **Fix**: Ensure `.dockerignore` isn't excluding required files.

#### Symptom: `OCI runtime create failed: container_linux.go:xxx: starting container process caused...`

- **Cause**: Binary incompatibility (e.g., built for wrong architecture).
- **Fix**: Ensure multi-arch build is configured correctly.

### 10.2 Container Crashes on Startup

**Diagnosis**:

```bash
docker logs <container_id>
```

**Common Causes**:

1.  Missing environment variables.
2.  Port already in use.
3.  Insufficient memory.

### 10.3 Kubernetes Deployment Issues

#### Symptom: Pod in `CrashLoopBackOff`

- **Diagnosis**: `kubectl logs <pod-name>` and `kubectl describe pod <pod-name>`
- **Common Fixes**:
  - Check resource limits (memory, CPU).
  - Verify secrets and configmaps are mounted.

---

## 11. Common Error Messages Reference

| Error Message                                            | Likely Cause             | Quick Fix                            |
| -------------------------------------------------------- | ------------------------ | ------------------------------------ |
| `ModuleNotFoundError: No module named 'nglab'`           | Rust extension not built | `uv run maturin develop --uv --release` |
| `error: linker 'cc' not found`                           | Missing build tools      | `sudo apt install build-essential`   |
| `CUDA out of memory`                                     | Batch size too large     | Reduce `batch_size` in config        |
| `RuntimeError: CUDA error: device-side assert triggered` | NaN in computation       | Check for division by zero           |
| `OSError: [Errno 28] No space left on device`            | Disk full                | Free up disk space, check `/tmp`     |
| `TimeoutError`                                           | Network or CPU timeout   | Increase timeout, check connectivity |
| `PermissionError`                                        | File access denied       | Check file permissions, avoid `sudo` |

---

## 12. Asking for Help

When opening an issue, provide the **"Crash Tuple"**:

1.  **The Command**: Exactly what you typed.
2.  **The Stack Trace**: The full output (use `RUST_BACKTRACE=1`).
3.  **The Context**: Commit hash (`git rev-parse HEAD`) and OS.
4.  **The Reproduction Steps**: Minimal steps to reproduce the issue.
5.  **Expected vs Actual Behavior**: What you expected to happen and what actually happened.

### Issue Template

````markdown
## Environment

- OS: Ubuntu 22.04
- Rust: 1.80.0
- Python: 3.11.4
- Commit: abc1234

## Steps to Reproduce

1. Run `just setup`
2. Run `npm run tauri dev`
3. Click "Start Arena"

## Expected Behavior

Arena should start and emit events.

## Actual Behavior

Application crashes with the following error:
`error message here`

## Full Stack Trace

`paste here`
````

**Emergency Contacts**:

- **Infrastructure**: @devops-lead
- **Rust Core**: @rust-ace
- **Models**: @ml-researcher
- **Frontend**: @frontend-dev

---

**Remember**: The best debugging is prevention. Write tests, use type hints, and read the documentation.

---

## 13. GPU / CUDA Troubleshooting

### 13.1 CUDA Out of Memory (OOM)

**Symptom**: `RuntimeError: CUDA out of memory`

**Immediate Fixes**:

```python
# Clear cache manually
torch.cuda.empty_cache()

# Reduce batch size
config.batch_size = config.batch_size // 2

# Use gradient checkpointing
model.gradient_checkpointing_enable()
```

**Monitoring**:

```bash
# Watch GPU memory in real-time
watch -n 1 nvidia-smi

# Python memory summary
python -c "import torch; print(torch.cuda.memory_summary())"
```

### 13.2 CUDA Device Not Found

**Symptom**: `torch.cuda.is_available()` returns `False`

**Checklist**:

1. Check driver: `nvidia-smi` should show GPU info
2. Check CUDA version: `nvcc --version`
3. Check PyTorch CUDA: `python -c "import torch; print(torch.version.cuda)"`
4. Reinstall: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

### 13.3 cuDNN Errors

**Symptom**: `RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED`

**Fixes**:

```python
# Disable cuDNN benchmarking (more stable, slightly slower)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
```

---

## 14. Distributed Training Issues

### 14.1 NCCL Timeout

**Symptom**: Training hangs with `NCCL timeout`

**Fix**:

```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1  # Disable InfiniBand if not available
export NCCL_P2P_DISABLE=1  # Disable peer-to-peer (if causing issues)
export NCCL_SOCKET_IFNAME=eth0  # Specify network interface
```

### 14.2 Port Already in Use

**Symptom**: `Address already in use` for distributed training

**Fix**:

```bash
# Find and kill process using port 29500
lsof -i :29500 | awk 'NR>1 {print $2}' | xargs kill -9

# Or use a different port
export MASTER_PORT=29501
```

### 14.3 Rank Mismatch

**Symptom**: `Expected all tensors to be on the same device`

**Diagnosis**:

```python
# Check all model parameters are on the same device
for name, param in model.named_parameters():
    print(f"{name}: {param.device}")
```

---

## 15. Advanced ML Debugging

### 15.1 NaN Gradients

**Symptom**: `Loss is NaN` after a few epochs

**Diagnosis**:

```python
# Enable anomaly detection
torch.autograd.set_detect_anomaly(True)

# Check for NaN in gradients
for name, param in model.named_parameters():
    if param.grad is not None and torch.isnan(param.grad).any():
        print(f"NaN gradient in {name}")
```

**Common Causes**:

1. Learning rate too high → Reduce by 10x
2. Log of zero/negative → Use `log(x + epsilon)`
3. Division by zero → Add epsilon to denominator
4. Exploding gradients → Enable gradient clipping

**Fix**:

```python
# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 15.2 Loss Explosion

**Symptom**: Loss suddenly jumps to very large values

**Causes**:

1. Learning rate schedule jumped
2. Outlier in batch
3. Numerical instability

**Diagnosis**:

```python
# Log loss at each step
if torch.isinf(loss) or loss.item() > 1e6:
    print(f"Suspicious loss: {loss.item()}")
    print(f"Input stats: min={x.min()}, max={x.max()}, mean={x.mean()}")
```

### 15.3 Vanishing Gradients

**Symptom**: Early layers have near-zero gradients

**Diagnosis**:

```python
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad mean={param.grad.abs().mean():.2e}")
```

**Fixes**:

1. Use residual connections
2. Replace tanh/sigmoid with ReLU/GELU
3. Use batch normalization
4. Initialize weights properly (Xavier, He)

### 15.4 Reward Hacking

**Symptom**: Agent finds exploit that maximizes reward but isn't useful

**Examples**:

- Agent trades rapidly to exploit transaction fee calculation bug
- Agent consistently holds to avoid any negative reward

**Diagnosis**:

```python
# Log action distribution
action_counts = Counter(episode_actions)
print(f"Action distribution: {action_counts}")
```

**Fixes**:

1. Add penalty terms for undesired behavior
2. Use reward shaping that aligns with true objective
3. Implement early stopping for degenerate behavior

---

## 16. Quick Reference: Error → Fix

| Error                        | Quick Fix                                        |
| ---------------------------- | ------------------------------------------------ |
| `ModuleNotFoundError: nglab` | `uv run maturin develop --uv --release`          |
| `CUDA out of memory`         | Reduce batch size, use gradient checkpointing    |
| `Loss is NaN`                | Lower learning rate, check for log(0)            |
| `NCCL timeout`               | Set `NCCL_IB_DISABLE=1`                          |
| `Address already in use`     | Kill process on port, or change `MASTER_PORT`    |
| `cuDNN error`                | Set `torch.backends.cudnn.deterministic = True`  |
| `Gradient is NaN`            | Enable `torch.autograd.set_detect_anomaly(True)` |
| Agent not learning           | Check reward signal, normalize observations      |
| Agent predicts constant      | Check for dead neurons, mode collapse            |

---

## 17. Polyglot Toolchain & IPC Scenarios

These are the failures newcomers hit most often in the polyglot tiers. For the tier layout,
see [diagrams.md](diagrams.md). For the happy-path commands, see
[QUICKSTART.md](QUICKSTART.md).

### 17.1 Rust build breaks after a dependency bump

**Symptoms**: `cargo check -p nglab` worked yesterday, but fails after a Dependabot merge or a
`cargo update`. Typical errors:

- `error[E0433]: failed to resolve: could not find ...` / `error[E0412]: cannot find type ...`
  for an item that was renamed upstream.
- `error[E0599]: no method named ... found` for a method that now sits behind a Cargo feature.
- `error[E0277]` / `error[E0308]` on a type that looks identical on both sides, followed by
  ``note: perhaps two different versions of crate `rand_core` are being used?``.

**Real example**: commit `fe5e4a1` (*restore build after opentelemetry 0.31 / password-hash 0.6
bumps*) hit all three:

| Breakage | Cause | Fix applied |
| :--- | :--- | :--- |
| `sdktrace::TracerProvider`, `Resource::new`, `with_batch_exporter(exporter, runtime::Tokio)` no longer compile | `opentelemetry_sdk` 0.31 renamed or reshaped its API | `SdkTracerProvider`, `Resource::builder().with_service_name(..)`, single-argument `with_batch_exporter` (`rust/src/logging/mod.rs`) |
| `SpanExporterBuilder::with_tonic` not found | it is gated behind the `grpc-tonic` feature of `opentelemetry-otlp` | enable `features = ["grpc-tonic", "trace"]` in `rust/Cargo.toml` |
| `OsRng` type mismatch in `security/auth.rs` | the direct `password-hash` 0.6 dependency clashed with the 0.5 that `argon2` 0.5 re-exports | use `argon2::password_hash::rand_core::OsRng` and drop the direct dependency |

**Diagnosis**:

```bash
cargo tree -p nglab -d                   # crates present in more than one version
cargo tree -p nglab -i password-hash     # who pulls in which version (works for any crate)
git log -p -1 -- Cargo.lock              # what the bump actually changed
```

**Fixes**, in order of preference:

1. Follow the upstream CHANGELOG or migration guide and update the call sites.
2. Bump coupled crates **together**. The `opentelemetry*` crates share a minor version, and
   `tracing-opentelemetry` pairs with them.
3. Use the version a parent crate re-exports (as with `argon2::password_hash`) instead of
   adding your own direct dependency.
4. As a temporary measure, pin back with `cargo update -p <crate> --precise <old-version>` and
   open an issue.

### 17.2 Tauri on Linux: webkit2gtk-4.1 / javascriptcoregtk not found

**Symptom**: `npm run tauri dev` or `cargo check -p tauri-app` fails in a `*-sys` build
script. For example:

```text
The system library `webkit2gtk-4.1` required by crate `webkit2gtk-sys` was not found.
The file `webkit2gtk-4.1.pc` needs to be installed and the PKG_CONFIG_PATH environment
variable must contain its parent directory.
```

The same error appears for `javascriptcoregtk-4.1` and `libsoup-3.0`.

**Cause**: Tauri 2 links against the system WebKitGTK **4.1** and libsoup 3. Their development
headers are not installed. The older 4.0 packages don't satisfy it, and neither does Ubuntu
20.04, which has no 4.1 at all.

**Fix** (the Tauri 2 Linux prerequisites):

```bash
# Debian / Ubuntu 22.04+
sudo apt install libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev \
  libssl-dev libayatana-appindicator3-dev librsvg2-dev

# Fedora
sudo dnf install webkit2gtk4.1-devel openssl-devel curl wget file \
  libappindicator-gtk3-devel librsvg2-devel libxdo-devel
sudo dnf group install "c-development"

# Arch
sudo pacman -S --needed webkit2gtk-4.1 base-devel curl wget file openssl \
  appmenu-gtk-module libappindicator-gtk3 librsvg xdotool
```

**Verify**: `pkg-config --modversion webkit2gtk-4.1` (`just dev::doctor` runs the same check).

**Related**: the window opens blank, or the log shows `Failed to create GBM buffer` (common
with NVIDIA drivers or under Wayland). Start it with
`WEBKIT_DISABLE_DMABUF_RENDERER=1 npm run tauri dev`.

You can still develop the UI without these packages: `npm run dev --prefix typescript` serves
the React app in a browser at http://localhost:1420, with no Rust backend.

### 17.3 Go, protoc or protoc-gen-go missing

| Symptom | Fix |
| :--- | :--- |
| `go: command not found` | Install Go 1.26+ from https://go.dev/dl and put it on `PATH` |
| `go: go.mod requires go >= 1.26 (running go 1.2x; GOTOOLCHAIN=local)` | Your Go is older than `go.work`/`go.mod` require. Upgrade, or unset `GOTOOLCHAIN=local` so the default `GOTOOLCHAIN=auto` downloads the right toolchain |
| `protoc: command not found` | `sudo apt install protobuf-compiler` / `brew install protobuf`. Without a system install, use `uvx --from grpcio-tools python -m grpc_tools.protoc` (same CLI; bundles its own `libprotoc`; has no built-in C++ generator) |
| `protoc-gen-go: program not found or is not executable` … `--go_out: protoc-gen-go: Plugin failed with status code 1.` | `go install google.golang.org/protobuf/cmd/protoc-gen-go@latest` (also run by `just dev::install-tools`), then add `$(go env GOPATH)/bin` to `PATH` |
| ``Could not find `protoc`. If `protoc` is installed, try setting the `PROTOC` environment variable…`` (from a Rust `build.rs` using `prost-build`) | Install `protoc` as above, or export `PROTOC=/path/to/protoc` |

The Protobuf schema and the codegen layout per language are described in
[ADR 0013](adr/0013-polyglot-ipc-contracts.md) and
[schema_protobuf.md](../moon/roadmaps/schema_protobuf.md).

### 17.4 Shared memory: `shm_open failed` or stale segments in `/dev/shm`

The C++ HFT daemon is the single writer of a POSIX shared-memory segment. The default name is
`/nglab_hft_metrics`, which appears on Linux as `/dev/shm/nglab_hft_metrics`. It creates the
segment with `shm_open(O_CREAT | O_RDWR, 0600)` and `shm_unlink`s it on a **clean** exit
(bounded `--iters` run, SIGINT, or SIGTERM).

**Symptom A: the daemon aborts on start.**

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  shm_open failed for /nglab_hft_metrics
Aborted (core dumped)
```

- **Cause**: a segment with that name already exists and you can't open it read-write. Usually
  it was created by another user or by a `sudo` run (mode `0600` admits only its owner), or its
  mode was changed.
- **Diagnose**: `ls -l /dev/shm/nglab_hft_metrics`
- **Fix**: remove it as its owner (`rm /dev/shm/nglab_hft_metrics`, or `sudo rm` if root owns
  it). Don't run the daemon with `sudo`. To keep users apart, give each their own name:
  `./cpp/build/hft_daemon --shm=/nglab_hft_metrics_$USER`.
- POSIX names must start with `/` and contain no other `/`.

**Symptom B: metrics are frozen, or a 64-byte segment lingers after the daemon is gone.**

- **Cause**: the daemon was killed with `SIGKILL` (`kill -9`, the OOM killer, a crash), so its
  destructor never ran. The segment stays in `/dev/shm` with its last stable `seq`, and a
  reader keeps returning that last snapshot.
- **Diagnose**: `ls -l /dev/shm/ | grep nglab`, then
  `fuser -v /dev/shm/nglab_hft_metrics` (or `lsof /dev/shm/nglab_hft_metrics`) to see whether
  any process still maps it.
- **Fix**: restarting the daemon is safe. It reopens the segment, resets the block and unlinks
  it on clean exit. If nothing maps the segment, you can also delete it with
  `rm /dev/shm/nglab_hft_metrics`.

**Symptom C: a reader finds no segment at all.** A bounded run (`--iters=N`, the default 100)
unlinks the segment when it finishes. To attach a reader, keep the writer alive with
`--spin`.

**Rules that prevent most shm bugs:**

- **One writer per name.** The seqlock is only correct with a single writer, so two daemons on
  the same `--shm` name corrupt each other's snapshots. Give each daemon a distinct name.
- **Containers have their own `/dev/shm`.** The writer and reader must share an IPC namespace:
  `docker run --ipc=host`, or `--ipc=container:<writer>`.

### 17.5 Address already in use: ports 1420, 1421 and the loopback port

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `Error: Port 1420 is already in use` from Vite (`npm run tauri dev` / `npm run dev`) | `vite.config.ts` pins port 1420 with `strictPort: true` because Tauri expects a fixed dev URL. A previous `vite`/`tauri dev` is still running | `ss -ltnp 'sport = :1420'` (or `lsof -iTCP:1420 -sTCP:LISTEN`), then stop that process |
| HMR websocket fails on 1421 | Port 1421 is used only when `TAURI_DEV_HOST` is set (mobile or remote dev) | Free 1421 the same way, or unset `TAURI_DEV_HOST` |
| `crypto-daemon: exited with error: loopback: bind 127.0.0.1:54321: listen tcp 127.0.0.1:54321: bind: address already in use` | Another daemon, or an earlier `go run ./cmd/crypto-daemon`, holds that port | Pick another `--port` (any free port above 1024), or stop the old process. In the full system the Rust hub chooses a free port, so this only happens with manual runs |
| `crypto-daemon: --port is required (the Rust backend supplies a dynamic port)` | The daemon was started without `--port` | Pass `--port=<n>` |
| `npm run cy:e2e` waits forever for `http://localhost:5173` | `cypress.config.ts` and the `cy:e2e` script assume Vite's default port 5173, but this project's Vite serves on 1420 | Run `npx start-server-and-test dev http://localhost:1420 cy:run` inside `typescript/` with `CYPRESS_BASE_URL=http://localhost:1420` |
| `Address already in use` for port 29500 | `torch.distributed` rendezvous | See [§14.2](#142-port-already-in-use) |

### 17.6 `npm warn install-scripts`: packages have install scripts not yet covered by allowScripts

**Symptom** (every `npm ci` / `npm install` with npm 11):

```text
npm warn install-scripts 1 package has install scripts not yet covered by allowScripts:
npm warn install-scripts   cypress@15.20.0 (postinstall: node dist/index.js --exec install)
npm warn install-scripts
npm warn install-scripts Run `npm install-scripts ls` to review, or `npm install-scripts approve <pkg>` to allow.
```

**Cause**: npm 11 blocks dependency lifecycle scripts unless the root `package.json` lists the
package in `allowScripts`. Here the only one is Cypress, whose `postinstall` downloads the
Cypress test-runner binary.

**Impact**: the install itself succeeded, and the app, Vite and Vitest are unaffected. Only
Cypress E2E runs fail, with *"The cypress npm package is installed, but the Cypress binary is
missing."*

**Fix** (choose one):

```bash
npx cypress install                    # one-off: fetch the binary on your machine only
npm install-scripts approve cypress    # maintainers: records a pinned allowScripts entry in the
                                       #   root package.json (commit it)
npm install-scripts deny cypress       # maintainers: silence it permanently if E2E is not used
```

`npm install-scripts` is unaware of workspaces, so run it at the repo root. Don't pass
`--ignore-scripts` globally to hide the warning: it would also skip scripts you have approved.

### 17.7 `just` module recipe fails with `cd: <dir>: No such file or directory`

**Symptom**:

```text
$ just crypto::lint
cd go && gofmt -l . && go vet ./...
bash: line 1: cd: go: No such file or directory
error: Recipe `lint` failed on line 21 with exit code 1
```

**Cause**: `just` runs a module's recipes (`mod crypto "tools/crypto/justfile"`) from the
**module file's directory**, `tools/crypto/`, not from the repo root. Any recipe that uses a
root-relative path fails:

- `cd go`, `cd python`, `cd typescript`
- `cmake -S cpp`, `./cpp/build/...`
- `./scripts/...`

So do the root shorthands that delegate to those recipes (for example `just crypto-run`,
`just hft-build`, `just serve`). Recipes that only call `cargo` still work, because Cargo
searches parent directories for the workspace.

**Workaround**: run the underlying command from the repo root. [QUICKSTART.md](QUICKSTART.md)
lists each one, with the matching recipe in a trailing comment.

**Fix** (for the module's owner): add this to the module's justfile, as
`tools/dev/justfile` already does (requires just ≥ 1.33):

```just
set working-directory := "../.."
```

That makes every recipe in the module run from the repo root.
