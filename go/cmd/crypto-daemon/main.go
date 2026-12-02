// Command crypto-daemon is the headless NGLab Crypto Daemon (Tier 2 / Warm Path).
//
// It handles I/O-bound work and massive concurrency (exchange WebSocket feeds
// and JSON-RPC node connections) and streams market ticks and account/balance
// state to the Rust hub over the loopback bridge specified in
// docs/adr/0013-polyglot-ipc-contracts.md §2.
//
// The Rust hub supplies a dynamic port at startup, so the daemon never binds a
// privileged or fixed port:
//
//	crypto-daemon --port=54321 [--feeds=binance:btcusdt,ethusdt] [--metrics-port=9464]
//
// Contract:
//   - The server binds 127.0.0.1:<port> only, never 0.0.0.0 or ::.
//   - A missing or invalid flag exits with status 2 without binding; a failed
//     bind (e.g. EADDRINUSE) exits with status 1 so the hub can pick another port.
//   - SIGTERM or SIGINT stops accepting, closes the reader connection and exits
//     with status 0.
//   - Logs go to stderr (log/slog, logfmt). Nothing on stdout is part of the
//     protocol.
//   - --feeds starts exchange connectors (internal/feeds/<venue>) that publish
//     pb.Tick frames into the bridge queue; empty means heartbeats only. An
//     invalid feed specification is a usage error (status 2).
//   - --metrics-port serves Prometheus metrics on 127.0.0.1:<port>/metrics,
//     separately from the bridge; 0 (the default) disables it. A failed
//     metrics bind exits with status 1, like the bridge.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"sync"
	"syscall"

	"github.com/ACFHarbinger/nglab/go/internal/feeds"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/binance"
	"github.com/ACFHarbinger/nglab/go/internal/loopback"
	"github.com/ACFHarbinger/nglab/go/internal/metrics"
)

// version is reported in every Heartbeat. Release builds override it with
// -ldflags "-X main.version=<semver>".
var version = "0.1.0"

const (
	exitOK      = 0
	exitFailure = 1
	exitUsage   = 2

	daemonName = "crypto-daemon"

	// defaultQueue is the outbound frame queue capacity: enough for bursts
	// from many feeds while a reader reconnects. Frames queued while no
	// reader is connected can be stale by the time a reader gets them, so
	// the reader judges freshness by the payload timestamps.
	defaultQueue = 4096
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	code := run(ctx, os.Args[1:], os.Stdout, os.Stderr)
	stop()
	os.Exit(code)
}

// run is the whole daemon minus process plumbing, so tests can drive it. It
// returns the process exit status.
func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet(daemonName, flag.ContinueOnError)
	fs.SetOutput(stderr)
	port := fs.Int("port", 0, "loopback TCP port supplied by the Rust hub, 1..65535 (required)")
	queue := fs.Int("queue", defaultQueue, "outbound frame queue capacity; the oldest frame is dropped when full")
	logLevel := fs.String("log-level", "info", "log level: debug, info, warn or error")
	feedsFlag := fs.String("feeds", "", `exchange feeds as "<venue>:<symbol>,<symbol>" groups separated by ";", e.g. "binance:btcusdt,ethusdt"; empty = no feeds`)
	binanceStreams := fs.String("binance-streams", string(binance.BookTicker), "comma-separated Binance streams per symbol: bookTicker, trade")
	binanceURL := fs.String("binance-url", binance.DefaultBaseURL, "Binance market-data WebSocket base URL (ws:// or wss://)")
	metricsPort := fs.Int("metrics-port", 0, "serve Prometheus metrics on 127.0.0.1:<port>/metrics; 0 = disabled")
	showVersion := fs.Bool("version", false, "print the version to stdout and exit")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	if *showVersion {
		fmt.Fprintln(stdout, version)
		return exitOK
	}

	usage := func(format string, a ...any) int {
		fmt.Fprintf(stderr, "%s: %s\n", daemonName, fmt.Sprintf(format, a...))
		fs.Usage()
		return exitUsage
	}
	if fs.NArg() > 0 {
		return usage("unexpected arguments: %q", fs.Args())
	}
	if *port < 1 || *port > 65535 {
		return usage("--port is required and must be in 1..65535 (the Rust hub supplies it), got %d", *port)
	}
	if *queue < 1 {
		return usage("--queue must be at least 1, got %d", *queue)
	}
	if *metricsPort < 0 || *metricsPort > 65535 {
		return usage("--metrics-port must be in 0..65535 (0 = disabled), got %d", *metricsPort)
	}
	if *metricsPort == *port {
		return usage("--metrics-port must differ from --port (%d)", *port)
	}
	var level slog.Level
	if err := level.UnmarshalText([]byte(*logLevel)); err != nil {
		return usage("invalid --log-level %q", *logLevel)
	}
	specs, err := parseFeeds(*feedsFlag)
	if err != nil {
		return usage("invalid --feeds: %v", err)
	}
	streams, err := parseBinanceStreams(*binanceStreams)
	if err != nil {
		return usage("invalid --binance-streams: %v", err)
	}

	logger := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: level})).
		With("daemon", daemonName, "version", version)

	// Metrics exist only when served; connectors accept a nil set.
	var met *metrics.Metrics
	if *metricsPort != 0 {
		met = metrics.New()
	}
	runners, err := buildFeeds(specs, feedOptions{binanceURL: *binanceURL, binanceStreams: streams}, met, logger)
	if err != nil {
		return usage("invalid feed configuration: %v", err)
	}

	// Exchange connectors publish into this queue; with no feeds the bridge
	// carries heartbeats only.
	dispatcher := feeds.NewDispatcher(*queue)
	srv := loopback.NewServer(*port, dispatcher.Out(),
		loopback.WithDaemonName(daemonName),
		loopback.WithVersion(version),
		loopback.WithLogger(logger),
	)
	if err := srv.Listen(); err != nil {
		logger.Error("cannot bind the loopback bridge", "err", err)
		return exitFailure
	}
	logger.Info("loopback bridge listening", "addr", srv.Addr(), "queue", *queue)

	// Feeds and the metrics endpoint stop when the bridge stops, whatever
	// the reason; run returns only after they have.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup

	if met != nil {
		// A fresh registry: registration cannot collide.
		_ = met.RegisterDropped(dispatcher.Dropped)
		ms := metrics.NewServer(*metricsPort, met)
		if err := ms.Listen(); err != nil {
			logger.Error("cannot bind the metrics endpoint", "err", err)
			// Release the bridge listener: Serve on a cancelled context
			// closes it and returns at once.
			cancel()
			_ = srv.Serve(ctx)
			return exitFailure
		}
		logger.Info("metrics endpoint listening", "addr", ms.Addr(), "path", metrics.Path)
		wg.Go(func() {
			if err := ms.Serve(ctx); err != nil {
				logger.Error("metrics endpoint failed", "err", err)
			}
		})
	}
	for _, r := range runners {
		wg.Go(func() { _ = r.Run(ctx, dispatcher.Publish) })
	}

	err = srv.Serve(ctx)
	cancel()
	wg.Wait()
	st := srv.Stats()
	logger.Info("loopback bridge stopped",
		"connections", st.Connections,
		"heartbeats_sent", st.HeartbeatsSent,
		"frames_sent", st.FramesSent,
		"frames_dropped", st.FramesDropped,
		"queue_dropped", dispatcher.Dropped(),
	)
	if err != nil {
		logger.Error("loopback bridge failed", "err", err)
		return exitFailure
	}
	logger.Info("shut down cleanly")
	return exitOK
}
