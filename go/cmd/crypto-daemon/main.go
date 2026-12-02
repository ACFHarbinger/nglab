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
//	crypto-daemon --port=54321
//
// Contract:
//   - The server binds 127.0.0.1:<port> only, never 0.0.0.0 or ::.
//   - A missing or invalid flag exits with status 2 without binding; a failed
//     bind (e.g. EADDRINUSE) exits with status 1 so the hub can pick another port.
//   - SIGTERM or SIGINT stops accepting, closes the reader connection and exits
//     with status 0.
//   - Logs go to stderr (log/slog, logfmt). Nothing on stdout is part of the
//     protocol.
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
	"syscall"

	"github.com/ACFHarbinger/nglab/go/internal/feeds"
	"github.com/ACFHarbinger/nglab/go/internal/loopback"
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
	var level slog.Level
	if err := level.UnmarshalText([]byte(*logLevel)); err != nil {
		return usage("invalid --log-level %q", *logLevel)
	}

	logger := slog.New(slog.NewTextHandler(stderr, &slog.HandlerOptions{Level: level})).
		With("daemon", daemonName, "version", version)

	// Exchange connectors (internal/feeds/<exchange>) publish into this
	// queue; until one is enabled the bridge carries heartbeats only.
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

	err := srv.Serve(ctx)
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
