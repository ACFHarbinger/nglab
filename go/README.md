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
    │   ├── binance/        # Binance spot bookTicker/trade WebSocket connector -> pb.Tick
    │   ├── backoff/        # exponential backoff with full jitter
    │   ├── ratelimit/      # token bucket, one per exchange
    │   └── breaker/        # circuit breaker (closed / open / half-open) for connect attempts
    ├── metrics/            # Prometheus metrics + 127.0.0.1-only /metrics server
    ├── rpc/                # JSON-RPC node connections (typed stub until connectors are ported)
    └── pb/                 # generated Protobuf types (schema in proto/, `just schema::gen`)
```

Connectors publish `*pb.Frame` values into `feeds.Dispatcher` and the server streams them. Without
`--feeds` the bridge carries heartbeats only.

## Migration from Rust (roadmap §1)

Status of the Rust crypto exchange code. The Rust code stays in place until the Go side reaches
parity and the hub consumes the Go feed; only then is it removed.

| Rust source | What it does | Go package | Status |
| :--- | :--- | :--- | :--- |
| `rust/src/web/exchanges/binance.rs` `stream_prices` | `<sym>@ticker` combined WS stream -> `PriceUpdate{exchange, symbol, price}` | `internal/feeds/binance` | **Ported** (bookTicker/trade -> `pb.Tick`, reconnect, rate limit, breaker, metrics). Not yet consumed by the hub. |
| `rust/src/web/exchanges/binance.rs` `search_markets`, `get_market_data`, `get_historical_candles` | REST `exchangeInfo`, `ticker/price`, `klines` | — | Pending |
| `rust/src/web/exchanges/binance.rs` `place_order` | paper-trading stub (logs, returns a fake `FILLED` id) | — | Pending (roadmap §1 trading logic) |
| `rust/src/web/exchanges/kraken.rs` | REST `AssetPairs`/`Ticker`/`OHLC`; `wss://ws.kraken.com` ticker subscription; orders unimplemented | — | Pending |
| `rust/src/web/exchanges/deribit.rs` | REST instruments/ticker/chart data; `wss://www.deribit.com/ws/api/v2` `ticker.<inst>.100ms`; orders unimplemented | — | Pending |
| `rust/src/web/exchanges/manager.rs`, `mod.rs` | `Exchange` trait, active-exchange registry, vault-backed connect | — | Pending (shrinks as venues move to Go) |
| `rust/src/web/exchanges/polymarket_adapter.rs` | Polymarket behind the `Exchange` trait | — | Stays in Rust (prediction market) |
| `rust/src/web/streaming.rs` | Polymarket CLOB price WebSocket | — | Stays in Rust (prediction market) |

## Feeds

`--feeds=binance:btcusdt,ethusdt` opens one WebSocket connection, and one goroutine, per
(symbol, stream) to `<--binance-url>/ws/<symbol>@<stream>`, for each stream in
`--binance-streams` (`bookTicker`, `trade`). Each message becomes a `pb.Tick` (`venue` `binance`,
`symbol` `BTC-USDT`). All streams of a symbol share one state: every tick carries the latest
best bid/ask **and** the latest trade (zero until the first one), and `seq` is a local per-symbol
counter from 1 that survives reconnects (bookTicker update ids and trade ids are separate
sequences, so neither can be used once both streams run). `exchange_ts_nanos` is the trade event
time for trade ticks and `0` for bookTicker ticks (spot bookTicker has no event time). Symbols are
split into BASE-QUOTE with a table of known quote assets; an unknown quote is a usage error.

Resilience, per exchange: each connect attempt takes a token from a token bucket (Binance:
300 connections / 5 min sustained, burst 10) and passes a circuit breaker (opens after 5
consecutive failed attempts, half-open trial after 30 s). A connect attempt fails if the dial fails
or the connection ends before its first message. Lost connections are retried after an
exponential backoff with full jitter (250 ms doubling to 30 s); the attempt counter resets only
after a connection delivered data. A ping every 30 s (10 s pong timeout) detects dead peers on
quiet streams.

## Metrics

`--metrics-port=<port>` serves Prometheus metrics at `http://127.0.0.1:<port>/metrics`, on its own
loopback-only listener separate from the bridge (`0`, the default, disables it):

| Metric | Type | Meaning |
| :--- | :--- | :--- |
| `nglab_crypto_feed_up{venue,stream}` | gauge | 1 while the stream's WebSocket is connected |
| `nglab_crypto_feed_reconnects_total{venue,stream}` | counter | connections lost or failed and retried |
| `nglab_crypto_feed_messages_total{venue,stream}` | counter | messages decoded and published |
| `nglab_crypto_feed_decode_errors_total{venue,stream}` | counter | messages that could not be decoded (skipped) |
| `nglab_crypto_feed_last_message_timestamp_seconds{venue,stream}` | gauge | receive time of the newest message (staleness) |
| `nglab_crypto_feed_lag_seconds{venue,stream}` | histogram | venue event time -> local receive; only for streams with an event time (`trade`) |
| `nglab_crypto_breaker_state{venue}` | gauge | 0 closed, 1 open, 2 half-open |
| `nglab_crypto_dispatcher_dropped_frames_total` | counter | frames dropped by the drop-oldest queue |

plus the standard `go_*` and `process_*` collectors.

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
| `--feeds` | (empty) | Exchange feeds, `<venue>:<sym>,<sym>` groups separated by `;`, e.g. `binance:btcusdt,ethusdt`. Empty = no feeds. Venues: `binance`. |
| `--binance-streams` | `bookTicker` | Comma-separated Binance streams per symbol: `bookTicker`, `trade`. |
| `--binance-url` | `wss://stream.binance.com:9443` | Binance market-data WebSocket base URL (testnet, local tests). |
| `--metrics-port` | `0` | Serve Prometheus metrics on `127.0.0.1:<port>/metrics`; `0` = disabled. Must differ from `--port`. |
| `--version` | | Print the version to stdout and exit. |

Exit status: `0` after SIGTERM/SIGINT (graceful: stops accepting, closes the reader connection,
stops the feeds and the metrics endpoint, exits well within the 2 s the hub allows), `1` if the
bridge or metrics port cannot be bound (the hub picks another), `2` for a missing or invalid flag,
including an invalid `--feeds` (nothing is bound). Logs are logfmt (`log/slog`) on stderr;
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
