package loopback

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"strconv"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

const (
	// BindHost is the only host the bridge binds (ADR-0013 §2): IPv4
	// loopback. 0.0.0.0, ::, localhost and every other address are refused.
	BindHost = "127.0.0.1"

	// DefaultHeartbeatInterval is the heartbeat cadence required by ADR-0013.
	DefaultHeartbeatInterval = time.Second

	// DefaultWriteTimeout bounds a single frame write. A reader that does not
	// drain the socket for this long is disconnected (ADR-0013 §2).
	DefaultWriteTimeout = 5 * time.Second

	// DefaultDaemonName is the Heartbeat.daemon value.
	DefaultDaemonName = "crypto-daemon"

	// DefaultVersion is the Heartbeat.version value when WithVersion is not
	// given.
	DefaultVersion = "0.0.0-dev"
)

var (
	// ErrNotLoopback is returned by Listen and Run when the bind host is not
	// exactly 127.0.0.1. Nothing is bound.
	ErrNotLoopback = errors.New("loopback: bind host must be 127.0.0.1")

	// ErrInvalidPort is returned by Listen and Run for a port outside
	// 0..65535. Nothing is bound.
	ErrInvalidPort = errors.New("loopback: port out of range")
)

// Log messages that tests (and log scrapers) match on.
const (
	logReaderConnected = "loopback: reader connected"
	logReaderReplaced  = "loopback: newer reader connected; closing the previous connection"
	logConnDropped     = "loopback: reader connection dropped"
	logConnClosed      = "loopback: reader connection closed"
	logAcceptRetry     = "loopback: accept failed; retrying"
)

// Option configures a Server.
type Option func(*Server)

// WithHost sets the bind host. Listen refuses every value other than
// 127.0.0.1 with ErrNotLoopback, before binding anything. The option exists so
// that a host read from configuration is validated instead of trusted.
func WithHost(host string) Option {
	return func(s *Server) { s.host = host }
}

// WithHeartbeatInterval sets the heartbeat cadence (default 1 s, as ADR-0013
// requires; shorter intervals are for tests). Values <= 0 are ignored.
func WithHeartbeatInterval(d time.Duration) Option {
	return func(s *Server) {
		if d > 0 {
			s.heartbeatInterval = d
		}
	}
}

// WithWriteTimeout sets the per-write deadline (default 5 s). When a write
// does not complete in time the reader connection is closed. Values <= 0 are
// ignored.
func WithWriteTimeout(d time.Duration) Option {
	return func(s *Server) {
		if d > 0 {
			s.writeTimeout = d
		}
	}
}

// WithDaemonName sets Heartbeat.daemon (default "crypto-daemon").
func WithDaemonName(name string) Option {
	return func(s *Server) { s.daemon = name }
}

// WithVersion sets Heartbeat.version, the daemon build version.
func WithVersion(version string) Option {
	return func(s *Server) { s.version = version }
}

// WithLogger sets the structured logger (default: discard all records).
func WithLogger(l *slog.Logger) Option {
	return func(s *Server) {
		if l != nil {
			s.log = l
		}
	}
}

// Stats is a snapshot of the server counters. All counters are cumulative
// since NewServer.
type Stats struct {
	// Connections is the number of reader connections accepted.
	Connections uint64
	// HeartbeatsSent is the number of Heartbeat frames written.
	HeartbeatsSent uint64
	// FramesSent is the number of data frames (from the frames channel)
	// written.
	FramesSent uint64
	// FramesDropped is the number of data frames taken from the frames
	// channel but not delivered: nil frames, frames with no payload, Heartbeat
	// payloads (the server owns the heartbeat sequence), frames that fail to
	// encode (larger than MaxFrameLen, invalid UTF-8), and the frame being
	// written when a write failed.
	FramesDropped uint64
}

// Server is the loopback bridge. It binds 127.0.0.1:<port> and streams
// length-prefixed nglab.v1.Frame messages to one reader at a time.
//
// Connection policy: the newest connection wins (ADR-0013 §2). When a reader
// connects while another is being served, the old connection is closed and the
// new one is served; a newer connection is never refused. Each connection
// starts with Heartbeat seq 1.
//
// The stream is one-way. Bytes sent by the reader are discarded, and an EOF
// from the reader (it closed or half-closed its write side, as tokio's
// TcpStream::into_split does when the write half is dropped) does not end the
// connection: a FIN is not a byte, and the reader alone decides that a
// connection is dead. Only a read error such as a reset ends it from the read
// side. A reader that is really gone is noticed by the writer: the next write
// fails with EPIPE or a reset, normally within one or two heartbeat intervals,
// or runs into the write deadline.
//
// Back-pressure: the server takes a frame from the frames channel only while a
// reader is connected, and writes it with a deadline (WithWriteTimeout). It
// never drains the channel with no reader; the producer side bounds the queue
// (feeds.Dispatcher keeps the newest frames and drops the oldest). A reader
// that (re)connects therefore first receives the frames queued while no reader
// was connected, up to the queue capacity. Some of them may be stale, so
// consumers judge freshness by the timestamps in the payload (for example
// Tick.recv_ts_nanos), not by arrival time.
type Server struct {
	port              int
	host              string
	frames            <-chan *pb.Frame
	heartbeatInterval time.Duration
	writeTimeout      time.Duration
	daemon            string
	version           string
	log               *slog.Logger

	mu        sync.Mutex
	ln        net.Listener // bound by Listen, taken over by Serve
	boundAddr string
	started   bool // Listen succeeded once; the server is single-use

	connections atomic.Uint64
	heartbeats  atomic.Uint64
	sent        atomic.Uint64
	dropped     atomic.Uint64
}

// NewServer returns a Server for 127.0.0.1:port that streams the frames
// received on frames. Port 0 binds an ephemeral port (tests); the daemon CLI
// itself requires 1..65535. A nil or closed frames channel is allowed: the
// server then sends heartbeats only. Nothing is bound until Listen or Run.
func NewServer(port int, frames <-chan *pb.Frame, opts ...Option) *Server {
	s := &Server{
		port:              port,
		host:              BindHost,
		frames:            frames,
		heartbeatInterval: DefaultHeartbeatInterval,
		writeTimeout:      DefaultWriteTimeout,
		daemon:            DefaultDaemonName,
		version:           DefaultVersion,
		log:               slog.New(slog.DiscardHandler),
	}
	for _, opt := range opts {
		opt(s)
	}
	return s
}

// Addr returns the bridge address: the configured host:port before Listen,
// and the address actually bound afterwards (which reveals the port chosen
// for port 0).
func (s *Server) Addr() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.boundAddr != "" {
		return s.boundAddr
	}
	return net.JoinHostPort(s.host, strconv.Itoa(s.port))
}

// Stats returns a snapshot of the server counters. It is safe to call
// concurrently with Serve.
func (s *Server) Stats() Stats {
	return Stats{
		Connections:    s.connections.Load(),
		HeartbeatsSent: s.heartbeats.Load(),
		FramesSent:     s.sent.Load(),
		FramesDropped:  s.dropped.Load(),
	}
}

// Listen validates the address and binds the TCP listener. It refuses any
// host other than 127.0.0.1 (ErrNotLoopback) and any port outside 0..65535
// (ErrInvalidPort) before binding. A Server can be bound only once.
func (s *Server) Listen() error {
	if s.host != BindHost {
		return fmt.Errorf("%w: refusing to bind %q", ErrNotLoopback, s.host)
	}
	if s.port < 0 || s.port > 65535 {
		return fmt.Errorf("%w: %d", ErrInvalidPort, s.port)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.started {
		return errors.New("loopback: server already bound")
	}
	addr := net.JoinHostPort(s.host, strconv.Itoa(s.port))
	ln, err := net.Listen("tcp4", addr)
	if err != nil {
		return fmt.Errorf("loopback: bind %s: %w", addr, err)
	}
	s.ln, s.boundAddr, s.started = ln, ln.Addr().String(), true
	return nil
}

// Serve accepts reader connections on the listener bound by Listen and
// streams frames to the newest one until ctx is cancelled. On cancellation it
// closes the listener and the current connection, waits for every goroutine
// it started, and returns nil.
//
// Transient Accept errors (out of file descriptors or kernel buffers, a
// connection aborted before it was accepted) are logged and retried with a
// backoff that starts at 5 ms and doubles up to 1 s, as net/http does; the
// current reader keeps being served meanwhile. Serve returns an error if
// Listen has not succeeded, if Serve was already called, or if Accept fails
// permanently; the listener is closed in every case.
func (s *Server) Serve(ctx context.Context) error {
	s.mu.Lock()
	ln := s.ln
	s.ln = nil // Serve owns the listener from here on
	s.mu.Unlock()
	if ln == nil {
		return errors.New("loopback: Serve requires a successful Listen and may run once")
	}

	ctx, cancel := context.WithCancel(ctx)
	var closer sync.WaitGroup
	closer.Add(1)
	go func() {
		defer closer.Done()
		<-ctx.Done()
		_ = ln.Close() // unblocks Accept
	}()

	var cur *readerConn
	defer func() {
		cancel()
		closer.Wait()
		if cur != nil {
			cur.stop()
		}
	}()

	var retryDelay time.Duration // backoff for transient Accept errors
	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil {
				return nil // clean shutdown
			}
			if !isTransientAcceptError(err) {
				return fmt.Errorf("loopback: accept: %w", err)
			}
			retryDelay = min(max(2*retryDelay, acceptRetryMin), acceptRetryMax)
			s.log.Warn(logAcceptRetry, "err", err, "retry_in", retryDelay)
			timer := time.NewTimer(retryDelay)
			select {
			case <-ctx.Done():
				timer.Stop()
				return nil
			case <-timer.C:
			}
			continue
		}
		retryDelay = 0
		s.connections.Add(1)
		if cur != nil && cur.alive() {
			s.log.Info(logReaderReplaced,
				"old", cur.conn.RemoteAddr().String(), "new", conn.RemoteAddr().String())
		} else {
			s.log.Info(logReaderConnected, "remote", conn.RemoteAddr().String())
		}
		if cur != nil {
			cur.stop() // closes a live connection; reaps the goroutines of an ended one
		}
		cur = s.startConn(ctx, conn)
	}
}

// Backoff bounds for transient Accept errors.
const (
	acceptRetryMin = 5 * time.Millisecond
	acceptRetryMax = time.Second
)

// isTransientAcceptError reports whether an Accept error is a temporary
// resource shortage or a connection that failed before it was accepted. Both
// go away on their own, unlike a closed or broken listener.
func isTransientAcceptError(err error) bool {
	for _, errno := range []syscall.Errno{
		syscall.EMFILE, syscall.ENFILE, // out of file descriptors
		syscall.ENOBUFS, syscall.ENOMEM, // out of kernel memory
		syscall.ECONNABORTED, syscall.ECONNRESET, // the peer gave up first
		syscall.EINTR, syscall.EAGAIN,
	} {
		if errors.Is(err, errno) {
			return true
		}
	}
	return false
}

// Run binds with Listen and then calls Serve.
func (s *Server) Run(ctx context.Context) error {
	if err := s.Listen(); err != nil {
		return err
	}
	return s.Serve(ctx)
}

// readerConn is the one connection being served and the goroutines that
// serve it.
type readerConn struct {
	conn   net.Conn
	ctx    context.Context // done once the connection is torn down
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// alive reports whether the connection is still being served: it has not
// ended on its own (failed or timed-out write, read error) or been stopped.
func (rc *readerConn) alive() bool { return rc.ctx.Err() == nil }

// stop closes the connection and waits until all of its goroutines exit.
func (rc *readerConn) stop() {
	rc.cancel()
	rc.wg.Wait()
}

// startConn serves conn with three goroutines. Cancelling the connection
// context closes conn, which ends the other two:
//   - closer: closes conn once the context is done, which unblocks a pending
//     Read or Write immediately;
//   - drain: discards bytes from the reader (the stream is one-way). A clean
//     EOF only means that the reader shut down its write side, so drain then
//     exits and leaves the connection alone; a read error (e.g. a reset)
//     cancels the context;
//   - writer: the only goroutine that writes to conn. It cancels the context
//     when it ends, for whatever reason.
func (s *Server) startConn(ctx context.Context, conn net.Conn) *readerConn {
	cctx, cancel := context.WithCancel(ctx)
	rc := &readerConn{conn: conn, ctx: cctx, cancel: cancel}
	rc.wg.Add(3)
	go func() {
		defer rc.wg.Done()
		<-cctx.Done()
		_ = conn.Close()
	}()
	go func() {
		defer rc.wg.Done()
		// io.Copy returns nil on EOF: the reader closed or half-closed its
		// write side. ADR-0013 §2 forbids the reader to send bytes, not to
		// send a FIN, and lets only the reader declare a connection dead, so
		// EOF must not close the connection (closing it here would also
		// skip the mandatory first Heartbeat). A reader that is fully gone
		// makes the writer's next write fail. Once the closer has closed
		// conn the error is net.ErrClosed and this cancel is a no-op.
		if _, err := io.Copy(io.Discard, conn); err != nil {
			cancel()
		}
	}()
	go func() {
		defer rc.wg.Done()
		remote := conn.RemoteAddr().String()
		err := s.stream(cctx, conn)
		failed := err != nil && cctx.Err() == nil
		// Mark the connection ended before logging it, so that anything
		// reacting to the log already sees alive() == false.
		cancel()
		if failed {
			s.log.Warn(logConnDropped, "remote", remote, "err", err)
			return
		}
		s.log.Info(logConnClosed, "remote", remote)
	}()
	return rc
}

// stream writes the opening heartbeat, then heartbeats on every tick and data
// frames as they arrive, until ctx is done or a write fails.
func (s *Server) stream(ctx context.Context, conn net.Conn) error {
	var seq uint64
	heartbeat := func() error {
		seq++
		wire, err := EncodeFrame(&pb.Frame{Payload: &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{
			Daemon:  s.daemon,
			Version: s.version,
			Seq:     seq,
			TsNanos: time.Now().UnixNano(),
		}}})
		if err != nil {
			return fmt.Errorf("encode heartbeat: %w", err)
		}
		if err := s.write(conn, wire); err != nil {
			return err
		}
		s.heartbeats.Add(1)
		return nil
	}

	if err := heartbeat(); err != nil {
		return err
	}
	ticker := time.NewTicker(s.heartbeatInterval)
	defer ticker.Stop()

	frames := s.frames
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			if err := heartbeat(); err != nil {
				return err
			}
		case f, ok := <-frames:
			if !ok {
				frames = nil // closed: keep heartbeating, stop selecting on it
				continue
			}
			if f.GetPayload() == nil || f.GetHeartbeat() != nil {
				s.dropped.Add(1)
				continue
			}
			wire, err := EncodeFrame(f)
			if err != nil {
				s.dropped.Add(1)
				s.log.Warn("loopback: dropping frame that cannot be encoded", "err", err)
				continue
			}
			if err := s.write(conn, wire); err != nil {
				s.dropped.Add(1)
				return err
			}
			s.sent.Add(1)
		}
	}
}

func (s *Server) write(conn net.Conn, wire []byte) error {
	if err := conn.SetWriteDeadline(time.Now().Add(s.writeTimeout)); err != nil {
		return err
	}
	_, err := conn.Write(wire)
	return err
}
