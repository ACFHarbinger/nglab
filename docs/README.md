# NGLab Documentation

Central index for NGLab's documentation. The master roadmap and per-module roadmaps live under
[`moon/`](../moon/); contribution and coverage config under [`git/`](../git/).

## Guides

| Document | Purpose |
| :--- | :--- |
| [QUICKSTART.md](QUICKSTART.md) | **Start here**: about 5-minute setup per tier (Rust, Go, C++, Python, TypeScript) |
| [diagrams.md](diagrams.md) | Mermaid diagrams: polyglot architecture, order flow, training pipeline, streaming |
| [GLOSSARY.md](GLOSSARY.md) | Trading, systems/IPC and ML vocabulary (CLOB, slippage, TWAP, seqlock, ...) |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System blueprint: tiers, boundaries, data flow, IPC |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Environment setup, IDE config, local dev, profiling |
| [TESTING.md](TESTING.md) | Testing philosophy, coverage, mocking, CI |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common issues and diagnostics (§17: polyglot toolchain, shm, ports, npm) |
| [TUTORIAL.md](TUTORIAL.md) | Developer encyclopedia — per-module deep dives |
| [DEPENDENCIES.md](DEPENDENCIES.md) | Backend, frontend, and ML dependency inventory |
| [CHANGELOG.md](CHANGELOG.md) | Release history (Keep a Changelog) |

## Architecture Decision Records (ADRs)

Numbered ADRs live in [`adr/`](adr/) (new ADRs start from [`template.md`](template.md))
and record the key technology choices —
Rust for simulation, PyO3 bindings, Tauri frontend, Gymnasium interface, SQLCipher, OpenTelemetry,
and more. The cross-tier wire contracts (Protobuf messages, loopback framing, shared-memory layout)
are recorded in [ADR 0013](adr/0013-polyglot-ipc-contracts.md).

## Generated API references

`just docs-gen` (alias of `just docs::all`) is meant to run `cargo doc --no-deps` (output in
`target/doc/`) and `pdoc` for the Python tier (into `docs/python/`, git-ignored). That recipe
currently runs from `tools/docs/` instead of the repo root
([TROUBLESHOOTING §17.7](TROUBLESHOOTING.md#177-just-module-recipe-fails-with-cd-dir-no-such-file-or-directory)).
Until it is fixed, run `cargo doc --no-deps` directly.

## Roadmaps

See [`moon/ROADMAP.md`](../moon/ROADMAP.md) (master) and [`moon/roadmaps/`](../moon/roadmaps/) for
the polyglot module roadmaps (Go crypto, C++ HFT, Rust core, Python strategy, TS frontend,
Protobuf schema).
