package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/ACFHarbinger/nglab/go/internal/loopback"
)

func TestParseFeeds(t *testing.T) {
	cases := []struct {
		in      string
		want    string
		wantErr string
	}{
		{in: "", want: "[]"},
		{in: "  ", want: "[]"},
		{in: "binance:btcusdt,ethusdt", want: "[binance:[btcusdt ethusdt]]"},
		{in: " Binance : btcusdt , ethusdt ,; ", want: "[binance:[btcusdt ethusdt]]"},
		{in: "binance", wantErr: "want <venue>"},
		{in: ":btcusdt", wantErr: "want <venue>"},
		{in: "binance:", wantErr: "no symbols"},
		{in: "binance:,,", wantErr: "no symbols"},
		{in: "kraken:xbtusd", wantErr: "unknown venue"},
		{in: "binance:btcusdt;binance:ethusdt", wantErr: "twice"},
	}
	for _, tc := range cases {
		t.Run(tc.in, func(t *testing.T) {
			specs, err := parseFeeds(tc.in)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("parseFeeds(%q) err = %v, want containing %q", tc.in, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var parts []string
			for _, s := range specs {
				parts = append(parts, fmt.Sprintf("%s:%v", s.venue, s.symbols))
			}
			if got := "[" + strings.Join(parts, " ") + "]"; got != tc.want {
				t.Fatalf("parseFeeds(%q) = %s, want %s", tc.in, got, tc.want)
			}
		})
	}
}

func TestRunFeedAndMetricsUsageErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{"unknown venue", []string{"--feeds=kraken:xbtusd"}},
		{"no symbols", []string{"--feeds=binance:"}},
		{"bad symbol", []string{"--feeds=binance:btc-usdt"}},
		{"unknown quote", []string{"--feeds=binance:btcxyz"}},
		{"bad stream kind", []string{"--feeds=binance:btcusdt", "--binance-streams=depth"}},
		{"empty stream kinds", []string{"--binance-streams=,"}},
		{"bad binance url", []string{"--feeds=binance:btcusdt", "--binance-url=https://example.invalid"}},
		{"negative metrics port", []string{"--metrics-port=-1"}},
		{"metrics port too large", []string{"--metrics-port=65536"}},
		{"metrics port equals bridge port", []string{"--metrics-port=54321"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			args := append([]string{"--port=54321"}, tc.args...)
			if got := run(context.Background(), args, &stdout, &stderr); got != exitUsage {
				t.Fatalf("exit %d, want %d; stderr:\n%s", got, exitUsage, stderr.String())
			}
			if stdout.Len() != 0 {
				t.Fatalf("nothing may be written to stdout, got %q", stdout.String())
			}
		})
	}
}

func TestRunMetricsBindFailureExitsOneAndReleasesBridge(t *testing.T) {
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	bridge := freePort(t)
	args := []string{"--port=" + strconv.Itoa(bridge), "--metrics-port=" + strconv.Itoa(ln.Addr().(*net.TCPAddr).Port)}
	var stderr bytes.Buffer
	if got := run(context.Background(), args, io.Discard, &stderr); got != exitFailure {
		t.Fatalf("exit %d, want 1 for a metrics port in use; stderr:\n%s", got, stderr.String())
	}
	again, err := net.Listen("tcp4", net.JoinHostPort("127.0.0.1", strconv.Itoa(bridge)))
	if err != nil {
		t.Fatalf("the bridge port must be released after a metrics bind failure: %v", err)
	}
	_ = again.Close()
}

// fakeBinance serves <symbol>@bookTicker updates every few milliseconds
// until the client leaves.
func fakeBinance(t *testing.T) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/ws/btcusdt@bookTicker" {
			http.NotFound(w, r)
			return
		}
		c, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer c.CloseNow()
		ctx := c.CloseRead(r.Context())
		for u := 1; ; u++ {
			msg := fmt.Sprintf(`{"u":%d,"s":"BTCUSDT","b":"100.0","B":"1","a":"100.5","A":"2"}`, u)
			if err := c.Write(ctx, websocket.MessageText, []byte(msg)); err != nil {
				return
			}
			select {
			case <-ctx.Done():
				return
			case <-time.After(5 * time.Millisecond):
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws://" + strings.TrimPrefix(srv.URL, "http://")
}

// TestRunStreamsFeedTicksAndMetrics runs the daemon end to end against a
// local fake Binance: ticks reach the loopback reader and the metrics
// endpoint reports the feed.
func TestRunStreamsFeedTicksAndMetrics(t *testing.T) {
	wsURL := fakeBinance(t)
	port, mport := freePort(t), freePort(t)
	for mport == port {
		mport = freePort(t)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	codec := make(chan int, 1)
	var stderr lockedBuffer
	go func() {
		codec <- run(ctx, []string{
			"--port=" + strconv.Itoa(port),
			"--metrics-port=" + strconv.Itoa(mport),
			"--feeds=binance:btcusdt",
			"--binance-url=" + wsURL,
		}, io.Discard, &stderr)
	}()

	conn := dialRetry(t, net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	expectFirstHeartbeat(t, conn)
	if err := conn.SetReadDeadline(time.Now().Add(ioTimeout)); err != nil {
		t.Fatal(err)
	}
	for {
		f, err := loopback.ReadMessage(conn)
		if err != nil {
			t.Fatalf("ReadMessage: %v; stderr:\n%s", err, stderr.String())
		}
		if tk := f.GetTick(); tk != nil {
			if tk.GetSymbol() != "BTC-USDT" || tk.GetVenue() != "binance" || tk.GetBid() != 100 || tk.GetAsk() != 100.5 || tk.GetSeq() == 0 {
				t.Fatalf("tick = %v", tk)
			}
			break
		}
	}

	metricsURL := "http://" + net.JoinHostPort("127.0.0.1", strconv.Itoa(mport)) + "/metrics"
	deadline := time.Now().Add(ioTimeout)
	for {
		body := scrape(t, metricsURL)
		if strings.Contains(body, `nglab_crypto_feed_up{stream="btcusdt@bookTicker",venue="binance"} 1`) &&
			strings.Contains(body, "nglab_crypto_dispatcher_dropped_frames_total") &&
			strings.Contains(body, `nglab_crypto_breaker_state{venue="binance"} 0`) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("metrics never reported the feed:\n%s", body)
		}
		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	select {
	case code := <-codec:
		if code != exitOK {
			t.Fatalf("exit %d after cancel, want 0; stderr:\n%s", code, stderr.String())
		}
	case <-time.After(ioTimeout):
		t.Fatal("run did not return after cancel")
	}
	if _, err := http.Get(metricsURL); err == nil {
		t.Fatal("the metrics endpoint must be closed after shutdown")
	}
}

// lockedBuffer is a bytes.Buffer safe for one writer and one reader.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func scrape(t *testing.T, url string) string {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
