package binance

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"
	dto "github.com/prometheus/client_model/go"

	"github.com/ACFHarbinger/nglab/go/internal/feeds/backoff"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/breaker"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/ratelimit"
	"github.com/ACFHarbinger/nglab/go/internal/metrics"
	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

const waitTimeout = 10 * time.Second

func quietLogger() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

// fastBackoff keeps reconnect tests quick.
var fastBackoff = backoff.Policy{Base: time.Millisecond, Max: 5 * time.Millisecond}

// session scripts one server-side WebSocket connection.
type session struct {
	msgs []string
	// after the messages: "drop" closes abruptly, "hold" keeps the
	// connection open (answering pings) until the client leaves, "deaf"
	// keeps it open but never reads, so pings are never answered.
	then string
}

// wsServer is a local stand-in for stream.binance.com. Each path has its own
// script of sessions; once a script is exhausted further connections hold.
type wsServer struct {
	t   *testing.T
	srv *httptest.Server

	mu       sync.Mutex
	scripts  map[string][]session
	conns    map[string]int
	connAt   []time.Time
	rejectN  int // reject this many handshakes with 503 first
	rejected int
}

func newWSServer(t *testing.T, scripts map[string][]session) *wsServer {
	t.Helper()
	s := &wsServer{t: t, scripts: scripts, conns: make(map[string]int)}
	s.srv = httptest.NewServer(http.HandlerFunc(s.handle))
	t.Cleanup(s.srv.Close)
	return s
}

func (s *wsServer) baseURL() string { return "ws://" + strings.TrimPrefix(s.srv.URL, "http://") }

func (s *wsServer) handle(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	if s.rejected < s.rejectN {
		s.rejected++
		s.mu.Unlock()
		http.Error(w, "maintenance", http.StatusServiceUnavailable)
		return
	}
	path := r.URL.Path
	n := s.conns[path]
	s.conns[path]++
	s.connAt = append(s.connAt, time.Now())
	sess := session{then: "hold"}
	if script := s.scripts[path]; n < len(script) {
		sess = script[n]
	}
	s.mu.Unlock()

	c, err := websocket.Accept(w, r, nil)
	if err != nil {
		return
	}
	defer c.CloseNow()
	ctx := r.Context()
	for _, m := range sess.msgs {
		if err := c.Write(ctx, websocket.MessageText, []byte(m)); err != nil {
			return
		}
	}
	switch sess.then {
	case "drop":
		return
	case "deaf":
		<-ctx.Done()
	default: // hold
		for {
			if _, _, err := c.Read(ctx); err != nil {
				return
			}
		}
	}
}

func (s *wsServer) connCount(path string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.conns[path]
}

func (s *wsServer) handshakes() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.rejected + len(s.connAt)
}

func (s *wsServer) connTimes() []time.Time {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]time.Time(nil), s.connAt...)
}

// sink collects published frames.
type sink struct {
	mu     sync.Mutex
	frames []*pb.Frame
	notify chan struct{}
}

func newSink() *sink { return &sink{notify: make(chan struct{}, 1)} }

func (k *sink) publish(f *pb.Frame) {
	k.mu.Lock()
	k.frames = append(k.frames, f)
	k.mu.Unlock()
	select {
	case k.notify <- struct{}{}:
	default:
	}
}

func (k *sink) ticks() []*pb.Tick {
	k.mu.Lock()
	defer k.mu.Unlock()
	var out []*pb.Tick
	for _, f := range k.frames {
		out = append(out, f.GetTick())
	}
	return out
}

// waitTicks waits until at least n ticks arrived.
func (k *sink) waitTicks(t *testing.T, n int) []*pb.Tick {
	t.Helper()
	deadline := time.After(waitTimeout)
	for {
		if ts := k.ticks(); len(ts) >= n {
			return ts
		}
		select {
		case <-k.notify:
		case <-deadline:
			t.Fatalf("got %d ticks, want %d", len(k.ticks()), n)
		}
	}
}

// startConnector runs c until the test ends and returns a stop function
// that cancels it and waits for Run to return.
func startConnector(t *testing.T, c *Connector, publish func(*pb.Frame)) (stop func() error) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- c.Run(ctx, publish) }()
	var once sync.Once
	var runErr error
	stop = func() error {
		once.Do(func() {
			cancel()
			select {
			case runErr = <-done:
			case <-time.After(waitTimeout):
				t.Error("Run did not return after cancel")
			}
		})
		return runErr
	}
	t.Cleanup(func() { _ = stop() })
	return stop
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// metricValue returns the value of the series name{labels} from m, or -1.
func metricValue(t *testing.T, m *metrics.Metrics, name string, labels map[string]string) float64 {
	t.Helper()
	mfs, err := m.Registry().Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
	next:
		for _, s := range mf.GetMetric() {
			for _, lp := range s.GetLabel() {
				if want, ok := labels[lp.GetName()]; ok && want != lp.GetValue() {
					continue next
				}
			}
			return value(s)
		}
	}
	return -1
}

func value(s *dto.Metric) float64 {
	switch {
	case s.GetGauge() != nil:
		return s.GetGauge().GetValue()
	case s.GetCounter() != nil:
		return s.GetCounter().GetValue()
	case s.GetHistogram() != nil:
		return float64(s.GetHistogram().GetSampleCount())
	}
	return -1
}

func book1(bid string) string {
	return `{"u":1,"s":"BTCUSDT","b":"` + bid + `","B":"1.5","a":"100.5","A":"2"}`
}

func TestNewValidates(t *testing.T) {
	cases := []struct {
		name    string
		cfg     Config
		wantErr string
	}{
		{name: "no symbols", cfg: Config{}, wantErr: "no symbols"},
		{name: "bad symbol", cfg: Config{Symbols: []string{"btc/usdt"}}, wantErr: "letters"},
		{name: "bad url", cfg: Config{Symbols: []string{"btcusdt"}, BaseURL: "https://x"}, wantErr: "ws://"},
		{name: "bad kind", cfg: Config{Symbols: []string{"btcusdt"}, Streams: []StreamKind{"depth"}}, wantErr: "unsupported"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := New(tc.cfg); err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("New err = %v, want containing %q", err, tc.wantErr)
			}
		})
	}

	c, err := New(Config{Symbols: []string{"btcusdt", "BTCUSDT", "ethusdt"}, Streams: []StreamKind{BookTicker, Trade, BookTicker}})
	if err != nil {
		t.Fatal(err)
	}
	want := "[btcusdt@bookTicker btcusdt@trade ethusdt@bookTicker ethusdt@trade]"
	if got := strings.Join(c.StreamNames(), " "); "["+got+"]" != want {
		t.Fatalf("StreamNames = [%s], want %s (deduplicated)", got, want)
	}
	if c.cfg.BaseURL != DefaultBaseURL {
		t.Fatalf("default BaseURL = %q", c.cfg.BaseURL)
	}
}

// TestDecodeAndReconnect: the first connection delivers two updates and is
// dropped; the connector reconnects and keeps the per-symbol seq going.
func TestDecodeAndReconnect(t *testing.T) {
	srv := newWSServer(t, map[string][]session{
		"/ws/btcusdt@bookTicker": {
			{msgs: []string{book1("100.1"), book1("100.2")}, then: "drop"},
			{msgs: []string{book1("100.3")}, then: "hold"},
		},
	})
	m := metrics.New()
	now := time.Unix(1_700_000_000, 0)
	c, err := New(Config{
		Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff,
		Metrics: m, Logger: quietLogger(), Now: func() time.Time { return now },
	})
	if err != nil {
		t.Fatal(err)
	}
	k := newSink()
	stop := startConnector(t, c, k.publish)

	ticks := k.waitTicks(t, 3)
	for i, tk := range ticks {
		if tk.GetSymbol() != "BTC-USDT" || tk.GetVenue() != Venue {
			t.Fatalf("tick %d: symbol/venue = %q/%q", i, tk.GetSymbol(), tk.GetVenue())
		}
		if tk.GetSeq() != uint64(i+1) {
			t.Fatalf("tick %d: seq = %d, want %d (local counter survives reconnects)", i, tk.GetSeq(), i+1)
		}
		if tk.GetAsk() != 100.5 || tk.GetBidSize() != 1.5 || tk.GetAskSize() != 2 {
			t.Fatalf("tick %d: book = %v", i, tk)
		}
		if tk.GetRecvTsNanos() != now.UnixNano() || tk.GetExchangeTsNanos() != 0 {
			t.Fatalf("tick %d: timestamps recv=%d exch=%d", i, tk.GetRecvTsNanos(), tk.GetExchangeTsNanos())
		}
	}
	if got := []float64{ticks[0].GetBid(), ticks[1].GetBid(), ticks[2].GetBid()}; got[0] != 100.1 || got[1] != 100.2 || got[2] != 100.3 {
		t.Fatalf("bids = %v", got)
	}
	if n := srv.connCount("/ws/btcusdt@bookTicker"); n != 2 {
		t.Fatalf("connections = %d, want 2", n)
	}

	labels := map[string]string{"venue": Venue, "stream": "btcusdt@bookTicker"}
	eventually(t, "feed_up=1", func() bool { return metricValue(t, m, "nglab_crypto_feed_up", labels) == 1 })
	if v := metricValue(t, m, "nglab_crypto_feed_reconnects_total", labels); v != 1 {
		t.Fatalf("reconnects = %v, want 1", v)
	}
	if v := metricValue(t, m, "nglab_crypto_feed_messages_total", labels); v != 3 {
		t.Fatalf("messages = %v, want 3", v)
	}

	if err := stop(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run = %v, want context.Canceled", err)
	}
	if v := metricValue(t, m, "nglab_crypto_feed_up", labels); v != 0 {
		t.Fatalf("feed_up after stop = %v, want 0", v)
	}
}

// TestStreamsShareSymbolState: bookTicker and trade for one symbol run in
// two goroutines but share one seq and one state.
func TestStreamsShareSymbolState(t *testing.T) {
	const eventMs = 1_700_000_000_000
	tradeMsg := `{"e":"trade","E":1700000000000,"s":"BTCUSDT","t":7,"p":"100.25","q":"0.5","T":1700000000000}`
	srv := newWSServer(t, map[string][]session{
		"/ws/btcusdt@bookTicker": {{msgs: []string{book1("100.1"), book1("100.2")}}},
		"/ws/btcusdt@trade":      {{msgs: []string{tradeMsg, tradeMsg}}},
	})
	m := metrics.New()
	recv := time.UnixMilli(eventMs + 40)
	c, err := New(Config{
		Symbols: []string{"btcusdt"}, Streams: []StreamKind{BookTicker, Trade},
		BaseURL: srv.baseURL(), Backoff: fastBackoff, Metrics: m, Logger: quietLogger(),
		Now: func() time.Time { return recv },
	})
	if err != nil {
		t.Fatal(err)
	}
	k := newSink()
	startConnector(t, c, k.publish)
	ticks := k.waitTicks(t, 4)

	sawTrade := false
	for i, tk := range ticks {
		if tk.GetSeq() != uint64(i+1) {
			t.Fatalf("tick %d: seq = %d, want %d (publish order = seq order)", i, tk.GetSeq(), i+1)
		}
		if tk.GetExchangeTsNanos() != 0 {
			sawTrade = true
			if tk.GetExchangeTsNanos() != eventMs*int64(time.Millisecond) || tk.GetLast() != 100.25 || tk.GetLastSize() != 0.5 {
				t.Fatalf("trade tick %d = %v", i, tk)
			}
		}
		if sawTrade && tk.GetLast() != 100.25 {
			t.Fatalf("tick %d lost the last trade: %v", i, tk)
		}
	}
	last := ticks[len(ticks)-1]
	if last.GetBid() == 0 || last.GetLast() == 0 {
		t.Fatalf("final tick must carry both book and trade: %v", last)
	}
	lagLabels := map[string]string{"venue": Venue, "stream": "btcusdt@trade"}
	if v := metricValue(t, m, "nglab_crypto_feed_lag_seconds", lagLabels); v != 2 {
		t.Fatalf("lag samples = %v, want 2 (trades only)", v)
	}
}

func TestDecodeErrorsAreCountedAndSkipped(t *testing.T) {
	srv := newWSServer(t, map[string][]session{
		"/ws/btcusdt@bookTicker": {{msgs: []string{`garbage`, `{"u":1,"s":"ETHUSDT","b":"1","B":"1","a":"1","A":"1"}`, book1("1")}}},
	})
	m := metrics.New()
	c, err := New(Config{Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff, Metrics: m, Logger: quietLogger()})
	if err != nil {
		t.Fatal(err)
	}
	k := newSink()
	startConnector(t, c, k.publish)
	ticks := k.waitTicks(t, 1)
	if ticks[0].GetSeq() != 1 || ticks[0].GetBid() != 1 {
		t.Fatalf("tick = %v", ticks[0])
	}
	labels := map[string]string{"venue": Venue, "stream": "btcusdt@bookTicker"}
	if v := metricValue(t, m, "nglab_crypto_feed_decode_errors_total", labels); v != 2 {
		t.Fatalf("decode errors = %v, want 2", v)
	}
	if n := srv.connCount("/ws/btcusdt@bookTicker"); n != 1 {
		t.Fatalf("a decode error must not reconnect: %d connections", n)
	}
}

// TestBackoffBounds: a server that accepts and drops without data must see
// reconnects spaced by the full-jitter delays, growing because the attempt
// counter only resets after a delivered message.
func TestBackoffBounds(t *testing.T) {
	const path = "/ws/btcusdt@bookTicker"
	drops := make([]session, 5)
	for i := range drops {
		drops[i] = session{then: "drop"}
	}
	srv := newWSServer(t, map[string][]session{path: drops})
	pol := backoff.Policy{Base: 20 * time.Millisecond, Max: 60 * time.Millisecond, Rand: func() float64 { return 0.99 }}
	c, err := New(Config{Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: pol, Logger: quietLogger()})
	if err != nil {
		t.Fatal(err)
	}
	stop := startConnector(t, c, func(*pb.Frame) {})
	eventually(t, "5 connections", func() bool { return srv.connCount(path) >= 5 })
	_ = stop()

	at := srv.connTimes()
	for i := 1; i < 5; i++ {
		gap := at[i].Sub(at[i-1])
		want := pol.Delay(i - 1) // 19.8ms, 39.6ms, 59.4ms, 59.4ms
		if gap < want {
			t.Errorf("gap before connection %d = %v, want >= %v", i+1, gap, want)
		}
		if gap > want+5*time.Second {
			t.Errorf("gap before connection %d = %v, far above %v", i+1, gap, want)
		}
	}
}

func TestBreakerStopsHammering(t *testing.T) {
	srv := newWSServer(t, nil)
	srv.rejectN = 1 << 30 // every handshake fails
	m := metrics.New()
	br := NewBreaker(breaker.Config{FailureThreshold: 3, OpenTimeout: time.Hour}, m, quietLogger())
	c, err := New(Config{
		Symbols: []string{"btcusdt", "ethusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff,
		Breaker: br, Metrics: m, Logger: quietLogger(),
	})
	if err != nil {
		t.Fatal(err)
	}
	startConnector(t, c, func(*pb.Frame) {})
	eventually(t, "breaker open", func() bool { return br.State() == breaker.Open })
	time.Sleep(100 * time.Millisecond)
	n := srv.handshakes()
	time.Sleep(200 * time.Millisecond)
	if got := srv.handshakes(); got != n {
		t.Fatalf("handshakes grew from %d to %d while the breaker is open", n, got)
	}
	// Both streams share the breaker: at most threshold + in-flight attempts.
	if n > 4 {
		t.Fatalf("%d handshakes, want about FailureThreshold=3", n)
	}
	if v := metricValue(t, m, "nglab_crypto_breaker_state", map[string]string{"venue": Venue}); v != float64(breaker.Open) {
		t.Fatalf("breaker_state = %v, want %d", v, breaker.Open)
	}
}

func TestBreakerHalfOpenRecovers(t *testing.T) {
	const path = "/ws/btcusdt@bookTicker"
	srv := newWSServer(t, map[string][]session{path: {{msgs: []string{book1("1")}}}})
	srv.rejectN = 2
	br := breaker.New(breaker.Config{FailureThreshold: 2, OpenTimeout: 50 * time.Millisecond})
	c, err := New(Config{Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff, Breaker: br, Logger: quietLogger()})
	if err != nil {
		t.Fatal(err)
	}
	k := newSink()
	startConnector(t, c, k.publish)
	k.waitTicks(t, 1)
	eventually(t, "breaker closed", func() bool { return br.State() == breaker.Closed })
}

func TestRateLimiterGatesConnects(t *testing.T) {
	const path = "/ws/btcusdt@bookTicker"
	srv := newWSServer(t, map[string][]session{path: {{then: "drop"}, {then: "drop"}, {then: "drop"}}})
	lim, err := ratelimit.New(ratelimit.Every(1, time.Hour), 2)
	if err != nil {
		t.Fatal(err)
	}
	c, err := New(Config{Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff, Limiter: lim, Logger: quietLogger()})
	if err != nil {
		t.Fatal(err)
	}
	stop := startConnector(t, c, func(*pb.Frame) {})
	eventually(t, "2 connections", func() bool { return srv.connCount(path) >= 2 })
	time.Sleep(200 * time.Millisecond)
	if n := srv.connCount(path); n != 2 {
		t.Fatalf("connections = %d, want 2 (burst) while the bucket is empty", n)
	}
	start := time.Now()
	if err := stop(); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run = %v", err)
	}
	if time.Since(start) > time.Second {
		t.Fatal("a stream waiting on the limiter must stop promptly")
	}
}

func TestCancelDuringBackoffAndWhileConnected(t *testing.T) {
	cases := []struct {
		name    string
		session session
	}{
		{name: "in backoff", session: session{then: "drop"}},
		{name: "connected", session: session{msgs: []string{book1("1")}, then: "hold"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const path = "/ws/btcusdt@bookTicker"
			srv := newWSServer(t, map[string][]session{path: {tc.session}})
			c, err := New(Config{
				Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(),
				Backoff: backoff.Policy{Base: time.Hour, Max: time.Hour, Rand: func() float64 { return 0.5 }},
				Logger:  quietLogger(),
			})
			if err != nil {
				t.Fatal(err)
			}
			stop := startConnector(t, c, func(*pb.Frame) {})
			eventually(t, "a connection", func() bool { return srv.connCount(path) >= 1 })
			time.Sleep(20 * time.Millisecond)
			start := time.Now()
			if err := stop(); !errors.Is(err, context.Canceled) {
				t.Fatalf("Run = %v, want context.Canceled", err)
			}
			if el := time.Since(start); el > time.Second {
				t.Fatalf("Run took %v to stop", el)
			}
		})
	}
}

// TestKeepaliveDetectsDeadPeer: the server stops answering pings, so the
// connector must drop the connection and reconnect without any data.
func TestKeepaliveDetectsDeadPeer(t *testing.T) {
	const path = "/ws/btcusdt@bookTicker"
	srv := newWSServer(t, map[string][]session{path: {{msgs: []string{book1("1")}, then: "deaf"}}})
	c, err := New(Config{
		Symbols: []string{"btcusdt"}, BaseURL: srv.baseURL(), Backoff: fastBackoff,
		PingInterval: 20 * time.Millisecond, PongTimeout: 50 * time.Millisecond, Logger: quietLogger(),
	})
	if err != nil {
		t.Fatal(err)
	}
	startConnector(t, c, func(*pb.Frame) {})
	eventually(t, "a reconnect after missed pongs", func() bool { return srv.connCount(path) >= 2 })
}
