package loopback

import (
	"context"
	"errors"
	"log/slog"
	"net"
	"os"
	"runtime"
	"slices"
	"sync"
	"syscall"
	"testing"
	"time"

	"google.golang.org/protobuf/proto"

	"github.com/ACFHarbinger/nglab/go/internal/feeds"
	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// ioTimeout bounds every blocking test step. It is generous on purpose: these
// tests run under -race on a machine that may be busy compiling.
const ioTimeout = 10 * time.Second

type running struct {
	srv    *Server
	cancel context.CancelFunc
	errc   chan error
	once   sync.Once
	err    error
}

// start binds srv on an ephemeral 127.0.0.1 port and serves it in the
// background. Cleanup cancels it and waits for Serve to return.
func start(t *testing.T, frames <-chan *pb.Frame, opts ...Option) *running {
	t.Helper()
	return startWrapped(t, nil, frames, opts...)
}

// startWrapped is start with the bound listener replaced by wrap(listener)
// before Serve takes it over (wrap may be nil).
func startWrapped(t *testing.T, wrap func(net.Listener) net.Listener, frames <-chan *pb.Frame, opts ...Option) *running {
	t.Helper()
	srv := NewServer(0, frames, opts...)
	if err := srv.Listen(); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	if wrap != nil {
		srv.ln = wrap(srv.ln)
	}
	ctx, cancel := context.WithCancel(context.Background())
	r := &running{srv: srv, cancel: cancel, errc: make(chan error, 1)}
	go func() { r.errc <- srv.Serve(ctx) }()
	t.Cleanup(func() { r.shutdown(t) })
	return r
}

// shutdown cancels Serve and returns its result. It is idempotent.
func (r *running) shutdown(t *testing.T) error {
	t.Helper()
	r.cancel()
	r.once.Do(func() {
		select {
		case r.err = <-r.errc:
		case <-time.After(ioTimeout):
			r.err = errors.New("Serve did not return after cancel")
			t.Error(r.err)
		}
	})
	return r.err
}

func dial(t *testing.T, addr string) net.Conn {
	t.Helper()
	conn, err := net.DialTimeout("tcp", addr, ioTimeout)
	if err != nil {
		t.Fatalf("dial %s: %v", addr, err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	return conn
}

func readFrame(t *testing.T, conn net.Conn) *pb.Frame {
	t.Helper()
	if err := conn.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
		t.Fatal(err)
	}
	f, err := ReadMessage(conn)
	if err != nil {
		t.Fatalf("ReadMessage: %v", err)
	}
	return f
}

// expectHeartbeat reads one frame and requires it to be Heartbeat seq want.
func expectHeartbeat(t *testing.T, conn net.Conn, want uint64) *pb.Heartbeat {
	t.Helper()
	f := readFrame(t, conn)
	hb := f.GetHeartbeat()
	if hb == nil {
		t.Fatalf("got %v, want Heartbeat seq %d", f, want)
	}
	if hb.GetSeq() != want {
		t.Fatalf("Heartbeat seq = %d, want %d", hb.GetSeq(), want)
	}
	return hb
}

// readData returns the next data frame, skipping heartbeats while checking
// that their seq keeps increasing by exactly 1 from *lastSeq.
func readData(t *testing.T, conn net.Conn, lastSeq *uint64) *pb.Frame {
	t.Helper()
	for {
		f := readFrame(t, conn)
		hb := f.GetHeartbeat()
		if hb == nil {
			return f
		}
		if hb.GetSeq() != *lastSeq+1 {
			t.Fatalf("heartbeat seq %d after %d", hb.GetSeq(), *lastSeq)
		}
		*lastSeq = hb.GetSeq()
	}
}

func tick(seq uint64) *pb.Frame {
	return &pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{
		Symbol: "BTC-USDT", Venue: "binance", Bid: 97_000, Ask: 97_001, Seq: seq,
	}}}
}

func TestNewServerDefaults(t *testing.T) {
	s := NewServer(54321, nil, WithHeartbeatInterval(0), WithWriteTimeout(-time.Second), WithLogger(nil))
	if s.Addr() != "127.0.0.1:54321" {
		t.Errorf("Addr() = %q, want 127.0.0.1:54321", s.Addr())
	}
	if s.heartbeatInterval != time.Second {
		t.Errorf("heartbeat interval = %v, want 1s (ADR-0013)", s.heartbeatInterval)
	}
	if s.writeTimeout != 5*time.Second {
		t.Errorf("write timeout = %v, want 5s", s.writeTimeout)
	}
	if s.daemon != "crypto-daemon" || s.log == nil {
		t.Errorf("daemon = %q, logger nil = %v", s.daemon, s.log == nil)
	}
}

func TestListenRejectsNonLoopback(t *testing.T) {
	hosts := []string{
		"0.0.0.0", "::", "[::]", "", "localhost", "::1", "127.0.0.2",
		"192.168.1.10", "10.0.0.1", " 127.0.0.1", "127.0.0.1:80", "127.000.000.001",
	}
	for _, host := range hosts {
		t.Run(host, func(t *testing.T) {
			if err := NewServer(0, nil, WithHost(host)).Listen(); !errors.Is(err, ErrNotLoopback) {
				t.Fatalf("Listen: got %v, want ErrNotLoopback", err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			if err := NewServer(0, nil, WithHost(host)).Run(ctx); !errors.Is(err, ErrNotLoopback) {
				t.Fatalf("Run: got %v, want ErrNotLoopback", err)
			}
		})
	}
}

func TestListenRejectsInvalidPort(t *testing.T) {
	for _, port := range []int{-1, 65536, 1 << 20} {
		if err := NewServer(port, nil).Listen(); !errors.Is(err, ErrInvalidPort) {
			t.Errorf("port %d: got %v, want ErrInvalidPort", port, err)
		}
	}
}

func TestListenBindsIPv4Loopback(t *testing.T) {
	s := NewServer(0, nil, WithHost("127.0.0.1"))
	if err := s.Listen(); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	host, port, err := net.SplitHostPort(s.Addr())
	if err != nil || host != "127.0.0.1" || port == "0" {
		t.Fatalf("bound %q (err %v), want 127.0.0.1 with a real port", s.Addr(), err)
	}
	if err := s.Listen(); err == nil {
		t.Error("a second Listen must fail")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := s.Serve(ctx); err != nil {
		t.Fatalf("Serve with a cancelled context: %v", err)
	}
	if err := s.Serve(ctx); err == nil {
		t.Error("a second Serve must fail")
	}
}

func TestServeRequiresListen(t *testing.T) {
	if err := NewServer(0, nil).Serve(context.Background()); err == nil {
		t.Fatal("Serve without Listen must fail")
	}
}

func TestListenReportsPortInUse(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port
	err = NewServer(port, nil).Listen()
	if err == nil || errors.Is(err, ErrNotLoopback) || errors.Is(err, ErrInvalidPort) {
		t.Fatalf("Listen on a busy port: got %v, want a bind error", err)
	}
}

func TestHeartbeatFirstFrameAndCadence(t *testing.T) {
	const interval = 20 * time.Millisecond
	r := start(t, nil, WithHeartbeatInterval(interval), WithVersion("1.2.3"))
	conn := dial(t, r.srv.Addr())

	var beats []*pb.Heartbeat
	for seq := uint64(1); seq <= 6; seq++ {
		beats = append(beats, expectHeartbeat(t, conn, seq)) // seq 1 is the first frame
	}
	for i, hb := range beats {
		if hb.GetDaemon() != "crypto-daemon" || hb.GetVersion() != "1.2.3" {
			t.Fatalf("heartbeat %d: daemon %q version %q", i, hb.GetDaemon(), hb.GetVersion())
		}
		if i > 0 && hb.GetTsNanos() < beats[i-1].GetTsNanos() {
			t.Fatalf("heartbeat %d: ts_nanos went backwards", i)
		}
	}
	span := time.Duration(beats[5].GetTsNanos() - beats[0].GetTsNanos())
	// Five ticks separate seq 1 and seq 6. The lower bound leaves room for
	// wall-clock adjustment; the upper bound for a heavily loaded machine.
	if span < 4*interval || span > 5*interval+5*time.Second {
		t.Fatalf("5 heartbeat intervals took %v, want about %v", span, 5*interval)
	}
}

func TestClosedFramesChannelKeepsHeartbeating(t *testing.T) {
	frames := make(chan *pb.Frame)
	close(frames)
	r := start(t, frames, WithHeartbeatInterval(10*time.Millisecond))
	conn := dial(t, r.srv.Addr())
	for seq := uint64(1); seq <= 4; seq++ {
		expectHeartbeat(t, conn, seq)
	}
}

// A reader that half-closes its write side (tokio's into_split() does this when
// the unused OwnedWriteHalf is dropped) sends a FIN, not a byte. That is
// conformant (ADR-0013 §2: the reader MUST NOT send bytes), so the connection
// must stay up and start with Heartbeat seq 1 like any other.
func TestHalfClosedReaderKeepsReceiving(t *testing.T) {
	r := start(t, nil, WithHeartbeatInterval(10*time.Millisecond))
	conn := dial(t, r.srv.Addr())
	if err := conn.(*net.TCPConn).CloseWrite(); err != nil {
		t.Fatalf("CloseWrite: %v", err)
	}
	for seq := uint64(1); seq <= 3; seq++ {
		expectHeartbeat(t, conn, seq)
	}
	if got := r.srv.Stats().Connections; got != 1 {
		t.Fatalf("Stats().Connections = %d, want 1", got)
	}
}

// A reader that goes away for real is still noticed: the next writes fail
// (EPIPE or a reset) and the server ends that connection on its own.
func TestClosedReaderIsDetectedByWriter(t *testing.T) {
	logs := newLogRecorder()
	r := start(t, nil, WithHeartbeatInterval(10*time.Millisecond), WithLogger(slog.New(logs)))
	conn := dial(t, r.srv.Addr())
	expectHeartbeat(t, conn, 1)
	_ = conn.Close()
	logs.wait(t, logConnDropped, logConnClosed)
}

// The replacement message is logged only when the previous connection was
// still being served, not when it had already ended on its own.
func TestReconnectLogsReplacementOnlyForLiveConnection(t *testing.T) {
	cases := []struct {
		name       string
		closeFirst bool
		want       string
	}{
		{"previous connection still live", false, logReaderReplaced},
		{"previous connection already ended", true, logReaderConnected},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logs := newLogRecorder()
			r := start(t, nil, WithHeartbeatInterval(10*time.Millisecond), WithLogger(slog.New(logs)))
			first := dial(t, r.srv.Addr())
			expectHeartbeat(t, first, 1)
			logs.wait(t, logReaderConnected)
			if tc.closeFirst {
				_ = first.Close()
				logs.wait(t, logConnDropped, logConnClosed)
			}
			second := dial(t, r.srv.Addr())
			expectHeartbeat(t, second, 1)
			if got := logs.wait(t, logReaderConnected, logReaderReplaced); got != tc.want {
				t.Fatalf("second connection logged %q, want %q", got, tc.want)
			}
		})
	}
}

// flakyListener fails the first fails Accept calls with err, then defers to
// the wrapped listener.
type flakyListener struct {
	net.Listener
	mu    sync.Mutex
	fails int
	err   error
}

func (l *flakyListener) Accept() (net.Conn, error) {
	l.mu.Lock()
	if l.fails > 0 {
		l.fails--
		l.mu.Unlock()
		return nil, l.err
	}
	l.mu.Unlock()
	return l.Listener.Accept()
}

func acceptErr(errno syscall.Errno) error {
	return &net.OpError{Op: "accept", Net: "tcp", Err: os.NewSyscallError("accept4", errno)}
}

func TestServeRetriesTransientAcceptErrors(t *testing.T) {
	for _, errno := range []syscall.Errno{syscall.EMFILE, syscall.ENFILE, syscall.ENOBUFS, syscall.ECONNABORTED} {
		t.Run(errno.Error(), func(t *testing.T) {
			logs := newLogRecorder()
			const fails = 4 // backoff 5+10+20+40 ms
			r := startWrapped(t, func(ln net.Listener) net.Listener {
				return &flakyListener{Listener: ln, fails: fails, err: acceptErr(errno)}
			}, nil, WithLogger(slog.New(logs)))
			for range fails {
				logs.wait(t, logAcceptRetry)
			}
			conn := dial(t, r.srv.Addr())
			expectHeartbeat(t, conn, 1)
			if err := r.shutdown(t); err != nil {
				t.Fatalf("Serve: %v", err)
			}
		})
	}
}

func TestServeReturnsPermanentAcceptError(t *testing.T) {
	boom := errors.New("listener broken")
	r := startWrapped(t, func(ln net.Listener) net.Listener {
		return &flakyListener{Listener: ln, fails: 1, err: boom}
	}, nil)
	var err error
	select {
	case err = <-r.errc:
		r.once.Do(func() { r.err = err }) // Serve's result is consumed here, not in cleanup
	case <-time.After(ioTimeout):
		t.Fatal("Serve did not return on a permanent Accept error")
	}
	if !errors.Is(err, boom) {
		t.Fatalf("Serve: got %v, want %v", err, boom)
	}
	if _, err := net.DialTimeout("tcp", r.srv.Addr(), ioTimeout); err == nil {
		t.Fatal("the listener must be closed after Serve fails")
	}
}

func TestShutdownDuringAcceptBackoff(t *testing.T) {
	logs := newLogRecorder()
	r := startWrapped(t, func(ln net.Listener) net.Listener {
		return &flakyListener{Listener: ln, fails: 1 << 30, err: acceptErr(syscall.EMFILE)}
	}, nil, WithLogger(slog.New(logs)))
	for range 8 { // the 8th retry message precedes a 640 ms backoff
		logs.wait(t, logAcceptRetry)
	}
	began := time.Now()
	if err := r.shutdown(t); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	// Waiting out the backoff would take most of 640 ms.
	if took := time.Since(began); took > 320*time.Millisecond {
		t.Fatalf("shutdown during a 640 ms accept backoff took %v; the backoff must not delay it", took)
	}
}

func TestEndToEndDispatcherToReader(t *testing.T) {
	d := feeds.NewDispatcher(64)
	// A short interval interleaves heartbeats with data frames.
	r := start(t, d.Out(), WithHeartbeatInterval(5*time.Millisecond))

	var want []*pb.Frame
	for seq := uint64(1); seq <= 3; seq++ {
		want = append(want, tick(seq))
		d.Publish(want[len(want)-1])
	}
	time.Sleep(50 * time.Millisecond)
	if n := len(d.Out()); n != 3 {
		t.Fatalf("with no reader connected the server must leave frames queued: %d of 3 left", n)
	}

	conn := dial(t, r.srv.Addr())
	lastSeq := expectHeartbeat(t, conn, 1).GetSeq()
	for seq := uint64(4); seq <= 50; seq++ {
		want = append(want, tick(seq))
		d.Publish(want[len(want)-1])
	}
	for i, w := range want {
		if got := readData(t, conn, &lastSeq); !proto.Equal(got, w) {
			t.Fatalf("data frame %d:\n got  %v\n want %v", i, got, w)
		}
	}

	if err := r.shutdown(t); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	st := r.srv.Stats()
	if st.Connections != 1 || st.FramesSent != uint64(len(want)) || st.FramesDropped != 0 || st.HeartbeatsSent < 1 {
		t.Fatalf("Stats = %+v, want 1 connection, %d sent, 0 dropped, >= 1 heartbeat", st, len(want))
	}
	if d.Dropped() != 0 {
		t.Fatalf("dispatcher dropped %d frames", d.Dropped())
	}
}

func TestNewestConnectionWins(t *testing.T) {
	frames := make(chan *pb.Frame, 1)
	r := start(t, frames)

	old := dial(t, r.srv.Addr())
	expectHeartbeat(t, old, 1)
	newer := dial(t, r.srv.Addr())
	lastSeq := expectHeartbeat(t, newer, 1).GetSeq() // a fresh sequence per connection

	// The old connection must be closed by the server.
	if err := old.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
		t.Fatal(err)
	}
	for {
		_, err := ReadMessage(old)
		if err == nil {
			continue // a heartbeat written before the switch
		}
		var ne net.Error
		if errors.As(err, &ne) && ne.Timeout() {
			t.Fatal("the replaced connection was not closed")
		}
		break
	}

	want := tick(99)
	frames <- want
	if got := readData(t, newer, &lastSeq); !proto.Equal(got, want) {
		t.Fatalf("newest reader got %v, want %v", got, want)
	}
	if got := r.srv.Stats().Connections; got != 2 {
		t.Fatalf("Stats().Connections = %d, want 2", got)
	}
}

func TestDropsUndeliverableFramesAndKeepsConnection(t *testing.T) {
	frames := make(chan *pb.Frame, 8)
	frames <- nil
	frames <- &pb.Frame{} // no payload
	frames <- &pb.Frame{Payload: &pb.Frame_Heartbeat{Heartbeat: &pb.Heartbeat{Seq: 77}}}
	frames <- tickWithSymbolLen(MaxFrameLen) // body is MaxFrameLen+10 bytes
	frames <- &pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{Symbol: "BTC-\xff"}}}
	want := tick(7)
	frames <- want

	r := start(t, frames)
	conn := dial(t, r.srv.Addr())
	lastSeq := expectHeartbeat(t, conn, 1).GetSeq()
	if got := readData(t, conn, &lastSeq); !proto.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if err := r.shutdown(t); err != nil {
		t.Fatalf("Serve: %v", err)
	}
	if st := r.srv.Stats(); st.FramesDropped != 5 || st.FramesSent != 1 {
		t.Fatalf("Stats = %+v, want 5 dropped and 1 sent", st)
	}
}

func TestWriteTimeoutDropsStalledReader(t *testing.T) {
	frames := make(chan *pb.Frame)
	r := start(t, frames, WithWriteTimeout(100*time.Millisecond))
	dial(t, r.srv.Addr()) // never reads: the socket buffers fill up

	big := tickWithSymbolLen(1 << 20)
	ctx, cancel := context.WithCancel(context.Background())
	producerDone := make(chan struct{})
	go func() {
		defer close(producerDone)
		for {
			select {
			case frames <- big:
			case <-ctx.Done():
				return
			}
		}
	}()
	defer func() {
		cancel()
		<-producerDone
	}()

	deadline := time.Now().Add(3 * ioTimeout)
	for r.srv.Stats().FramesDropped == 0 {
		if time.Now().After(deadline) {
			t.Fatalf("a stalled reader was never dropped; Stats = %+v", r.srv.Stats())
		}
		time.Sleep(10 * time.Millisecond)
	}

	// The server keeps serving: a new reader starts a fresh session.
	fresh := dial(t, r.srv.Addr())
	expectHeartbeat(t, fresh, 1)
}

func TestShutdownClosesReaderWithoutLeaks(t *testing.T) {
	cases := []struct {
		name      string
		halfClose bool // the reader shut down its write side first
	}{
		{"reader open", false},
		{"reader half-closed", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			base := runtime.NumGoroutine()

			r := start(t, make(chan *pb.Frame))
			conn := dial(t, r.srv.Addr())
			if tc.halfClose {
				if err := conn.(*net.TCPConn).CloseWrite(); err != nil {
					t.Fatal(err)
				}
			}
			expectHeartbeat(t, conn, 1)

			began := time.Now()
			if err := r.shutdown(t); err != nil {
				t.Fatalf("Serve returned %v on cancel, want nil", err)
			}
			if took := time.Since(began); took > 2*time.Second {
				t.Errorf("shutdown took %v; ADR-0013 allows 2 s", took)
			}

			if err := conn.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
				t.Fatal(err)
			}
			if _, err := ReadMessage(conn); err == nil {
				t.Fatal("the reader connection must be closed on shutdown")
			} else if ne, ok := err.(net.Error); ok && ne.Timeout() {
				t.Fatal("the reader connection was not closed on shutdown")
			}
			_ = conn.Close()

			deadline := time.Now().Add(ioTimeout)
			for runtime.NumGoroutine() > base {
				if time.Now().After(deadline) {
					buf := make([]byte, 1<<16)
					t.Fatalf("goroutines: %d after shutdown, %d before start\n%s",
						runtime.NumGoroutine(), base, buf[:runtime.Stack(buf, true)])
				}
				time.Sleep(10 * time.Millisecond)
			}
		})
	}
}

// logRecorder is a slog.Handler that forwards every record's message to msgs
// (without blocking: messages beyond the buffer are lost).
type logRecorder struct{ msgs chan string }

func newLogRecorder() *logRecorder { return &logRecorder{msgs: make(chan string, 256)} }

// wait consumes log messages until one of want arrives and returns it.
func (h *logRecorder) wait(t *testing.T, want ...string) string {
	t.Helper()
	timeout := time.After(ioTimeout)
	for {
		select {
		case msg := <-h.msgs:
			if slices.Contains(want, msg) {
				return msg
			}
		case <-timeout:
			t.Fatalf("no log message in %q within %v", want, ioTimeout)
			return ""
		}
	}
}

func (h *logRecorder) Enabled(context.Context, slog.Level) bool { return true }

func (h *logRecorder) Handle(_ context.Context, rec slog.Record) error {
	select {
	case h.msgs <- rec.Message:
	default:
	}
	return nil
}

func (h *logRecorder) WithAttrs([]slog.Attr) slog.Handler { return h }

func (h *logRecorder) WithGroup(string) slog.Handler { return h }
