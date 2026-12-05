package metrics

import (
	"context"
	"io"
	"net"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
)

func TestRegistration(t *testing.T) {
	m := New()
	var dropped atomic.Uint64
	dropped.Store(7)
	if err := m.RegisterDropped(dropped.Load); err != nil {
		t.Fatal(err)
	}
	if err := m.RegisterDropped(dropped.Load); err == nil {
		t.Fatal("registering the dropped counter twice must fail")
	}

	m.FeedUp("binance", "btcusdt@trade", true)
	m.Reconnect("binance", "btcusdt@trade")
	m.Reconnect("binance", "btcusdt@trade")
	recv := time.Unix(1_700_000_000, 500_000_000)
	m.Message("binance", "btcusdt@trade", recv, 20*time.Millisecond, true)
	m.Message("binance", "btcusdt@trade", recv, -time.Second, true) // skew clamps to 0
	m.Message("binance", "btcusdt@bookTicker", recv, 0, false)
	m.DecodeError("binance", "btcusdt@trade")
	m.BreakerState("binance", 2)

	cases := []struct {
		name string
		got  float64
		want float64
	}{
		{"feed_up", testutil.ToFloat64(m.feedUp.WithLabelValues("binance", "btcusdt@trade")), 1},
		{"reconnects", testutil.ToFloat64(m.reconnects.WithLabelValues("binance", "btcusdt@trade")), 2},
		{"messages trade", testutil.ToFloat64(m.messages.WithLabelValues("binance", "btcusdt@trade")), 2},
		{"messages book", testutil.ToFloat64(m.messages.WithLabelValues("binance", "btcusdt@bookTicker")), 1},
		{"decode errors", testutil.ToFloat64(m.decodeErrors.WithLabelValues("binance", "btcusdt@trade")), 1},
		{"last message", testutil.ToFloat64(m.lastMessage.WithLabelValues("binance", "btcusdt@trade")), 1_700_000_000.5},
		{"breaker", testutil.ToFloat64(m.breakerState.WithLabelValues("binance")), 2},
	}
	for _, tc := range cases {
		if tc.got != tc.want {
			t.Errorf("%s = %v, want %v", tc.name, tc.got, tc.want)
		}
	}

	// Lag: two observations on the trade stream, none on bookTicker.
	if n := testutil.CollectAndCount(m.lag); n != 1 {
		t.Errorf("lag histogram series = %d, want 1 (bookTicker has no event time)", n)
	}

	if err := testutil.GatherAndCompare(m.Registry(), strings.NewReader(`
# HELP nglab_crypto_dispatcher_dropped_frames_total Frames dropped by the outbound drop-oldest queue because it was full.
# TYPE nglab_crypto_dispatcher_dropped_frames_total counter
nglab_crypto_dispatcher_dropped_frames_total 7
`), "nglab_crypto_dispatcher_dropped_frames_total"); err != nil {
		t.Error(err)
	}

	problems, err := testutil.GatherAndLint(m.Registry())
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range problems {
		if strings.HasPrefix(p.Metric, Namespace) {
			t.Errorf("lint %s: %s", p.Metric, p.Text)
		}
	}
}

func TestNilMetricsIsNoop(t *testing.T) {
	var m *Metrics
	m.FeedUp("v", "s", true)
	m.Reconnect("v", "s")
	m.Message("v", "s", time.Now(), time.Second, true)
	m.DecodeError("v", "s")
	m.BreakerState("v", 1)
}

func TestTwoInstancesDoNotCollide(t *testing.T) {
	a, b := New(), New()
	a.Reconnect("v", "s")
	if got := testutil.ToFloat64(b.reconnects.WithLabelValues("v", "s")); got != 0 {
		t.Fatalf("instances share state: %v", got)
	}
}

func TestServerLoopbackAndShutdown(t *testing.T) {
	m := New()
	m.FeedUp("binance", "btcusdt@bookTicker", true)
	s := NewServer(0, m)
	if err := s.Serve(context.Background()); err == nil {
		t.Fatal("Serve before Listen must fail")
	}
	if err := s.Listen(); err != nil {
		t.Fatal(err)
	}
	host, _, err := net.SplitHostPort(s.Addr())
	if err != nil || host != "127.0.0.1" {
		t.Fatalf("Addr = %q, want 127.0.0.1:<port>", s.Addr())
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- s.Serve(ctx) }()

	resp, err := http.Get("http://" + s.Addr() + Path)
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d", resp.StatusCode)
	}
	for _, want := range []string{
		`nglab_crypto_feed_up{stream="btcusdt@bookTicker",venue="binance"} 1`,
		"go_goroutines",
	} {
		if !strings.Contains(string(body), want) {
			t.Errorf("scrape lacks %q", want)
		}
	}

	if resp, err := http.Get("http://" + s.Addr() + "/"); err == nil {
		resp.Body.Close()
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("GET / = %d, want 404", resp.StatusCode)
		}
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Serve after cancel = %v, want nil", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Serve did not return after cancel")
	}
}

func TestServerBindFailure(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	s := NewServer(ln.Addr().(*net.TCPAddr).Port, New())
	if err := s.Listen(); err == nil {
		t.Fatal("Listen on a taken port must fail")
	}
	if s.Addr() != "" {
		t.Fatal("Addr must be empty after a failed Listen")
	}
}
