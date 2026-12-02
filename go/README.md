# Crypto Daemon (Go) — Tier 2 / Warm Path

The Go "Crypto Daemon" owns all crypto market-data, exchange connections, and concurrent trading
logic (migrated out of Rust). It handles I/O-bound work and massive concurrency — thousands of
exchange WebSocket feeds and JSON-RPC node connections — and streams fast market ticks and
account/balance state to the Rust hub over a **local loopback bridge**.

> **Language mandate:** all future crypto/exchange/concurrent-feed work is **Go**. See
> [`moon/roadmaps/crypto_go.md`](../moon/roadmaps/crypto_go.md).

## Layout

```
go/
├── go.mod
├── cmd/crypto-daemon/      # headless binary (--port from the Rust hub, SIGTERM -> exit 0)
└── internal/
    ├── loopback/           # 127.0.0.1:<port> bridge: frame codec, heartbeat, Server
    ├── feeds/              # Dispatcher: bounded drop-oldest fan-in queue for exchange feeds
    ├── rpc/                # JSON-RPC node connections (typed stub until connectors are ported)
    └── pb/                 # generated Protobuf types (schema in proto/, `just schema::gen`)
```

No exchange connector is enabled yet, so today the bridge carries heartbeats only. Connectors
publish `*pb.Frame` values into `feeds.Dispatcher` and the server streams them.

## Run

The Rust hub supplies a dynamic loopback port at startup (avoids privileged-bind permission
errors):

```bash
just crypto::run 54321        # or: cd go && go run ./cmd/crypto-daemon --port=54321
```

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--port` | (required) | Loopback TCP port, 1..65535. The server binds `127.0.0.1:<port>` only. |
| `--queue` | `4096` | Outbound frame queue capacity; the oldest frame is dropped when full. |
| `--log-level` | `info` | `debug`, `info`, `warn` or `error`. |
| `--version` | | Print the version to stdout and exit. |

Exit status: `0` after SIGTERM/SIGINT (graceful: stops accepting, closes the reader connection,
exits well within the 2 s the hub allows), `1` if the port cannot be bound (the hub picks another),
`2` for a missing or invalid flag (nothing is bound). Logs are logfmt (`log/slog`) on stderr;
nothing on stdout is part of the protocol.

## Build & test

```bash
just crypto::build            # go build -o go/build/crypto-daemon ./cmd/crypto-daemon
just crypto::test             # go test -race -count=1 ./...
just crypto::lint             # fails on gofmt drift, then go vet
```

## IPC contract (ADR-0013 §2)

The full contract is [`docs/adr/0013-polyglot-ipc-contracts.md`](../docs/adr/0013-polyglot-ipc-contracts.md).

- **Transport**: loopback TCP on `127.0.0.1:<port>`. The daemon is the server and the only writer;
  the Rust hub connects and only reads. Bytes the reader sends are discarded. A reader may
  shut down its write side (for example tokio `TcpStream::into_split()` and dropping the
  `OwnedWriteHalf`): that EOF does not end the connection, because only the reader decides that
  a connection is dead. A reader that is really gone is noticed when the next write fails (EPIPE
  or a reset, normally within one or two heartbeats) or hits the write deadline.
- **Framing**: a 4-byte big-endian `u32` length `L`, then `L` bytes of a serialized
  `nglab.v1.Frame` (`Tick`, `BalanceUpdate`, `Heartbeat`, `Order`, `Position`, `HftTelemetry`).
  `L` is at most 4 MiB. Writers refuse larger frames (the server drops and counts them); readers
  reject a larger prefix before reading the body. Codec: `loopback.EncodeFrame` / `DecodeFrame`
  (bytes) and `WriteMessage` / `ReadMessage` (streams), mirroring Rust `nglab::pb`.
- **Liveness**: the first frame of every connection is a `Heartbeat` with `seq = 1`; then one
  every second with `seq` increasing by 1, whether or not data flows. The reader treats 5 s
  without a complete frame as a dead connection.
- **One reader at a time, newest wins**: a new connection closes the previous one (it is never
  refused). Each write has a 5 s deadline; a reader that stops draining is disconnected.
  Transient `accept` errors (`EMFILE`, `ENFILE`, `ENOBUFS`, ...) are retried with a backoff of
  5 ms doubling up to 1 s, so they do not take the bridge down.
- **Back-pressure**: feeds never block. `feeds.Dispatcher.Publish` drops the oldest queued frame
  when the queue is full and counts it (`Dropped()`). With no reader connected the server leaves
  the queue alone, so a reconnecting reader first gets up to `--queue` frames that were queued
  while it was away. Some may be stale: consumers (the Rust hub) must judge freshness by the
  payload timestamps (`Tick.recv_ts_nanos`, `ts_nanos`), not by arrival time.
- Shared memory is not used here; that transport is reserved for the C++ HFT loop.
