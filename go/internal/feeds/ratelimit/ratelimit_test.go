package ratelimit

import (
	"context"
	"errors"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fakeClock is a manually advanced clock.
type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

func TestNewValidates(t *testing.T) {
	cases := []struct {
		name    string
		rate    float64
		burst   int
		wantErr bool
	}{
		{name: "ok", rate: 1, burst: 1},
		{name: "zero rate", rate: 0, burst: 1, wantErr: true},
		{name: "negative rate", rate: -1, burst: 1, wantErr: true},
		{name: "NaN rate", rate: math.NaN(), burst: 1, wantErr: true},
		{name: "inf rate", rate: math.Inf(1), burst: 1, wantErr: true},
		{name: "zero burst", rate: 1, burst: 0, wantErr: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(tc.rate, tc.burst)
			if (err != nil) != tc.wantErr {
				t.Fatalf("New(%v, %d) err = %v, wantErr %v", tc.rate, tc.burst, err, tc.wantErr)
			}
			_, gerr := NewGroup(tc.rate, tc.burst)
			if (gerr != nil) != tc.wantErr {
				t.Fatalf("NewGroup(%v, %d) err = %v, wantErr %v", tc.rate, tc.burst, gerr, tc.wantErr)
			}
		})
	}
}

func TestAllowTokenBucket(t *testing.T) {
	type step struct {
		advance time.Duration
		want    bool
	}
	cases := []struct {
		name  string
		rate  float64
		burst int
		steps []step
	}{
		{
			name: "burst then empty", rate: 1, burst: 3,
			steps: []step{{0, true}, {0, true}, {0, true}, {0, false}},
		},
		{
			name: "refills at rate", rate: 2, burst: 1,
			steps: []step{{0, true}, {0, false}, {250 * time.Millisecond, false}, {250 * time.Millisecond, true}, {0, false}},
		},
		{
			name: "refill capped at burst", rate: 10, burst: 2,
			steps: []step{{0, true}, {0, true}, {time.Hour, true}, {0, true}, {0, false}},
		},
		{
			name: "per-interval rate", rate: Every(5, time.Minute), burst: 1,
			steps: []step{{0, true}, {11 * time.Second, false}, {2 * time.Second, true}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clk := &fakeClock{t: time.Unix(1_700_000_000, 0)}
			l, err := New(tc.rate, tc.burst, WithClock(clk.Now))
			if err != nil {
				t.Fatal(err)
			}
			for i, s := range tc.steps {
				clk.Advance(s.advance)
				if got := l.Allow(); got != s.want {
					t.Fatalf("step %d: Allow() = %v, want %v (tokens %.3f)", i, got, s.want, l.Tokens())
				}
			}
		})
	}
}

func TestWaitBlocksUntilRefill(t *testing.T) {
	l, err := New(50, 1) // one token per 20 ms
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	start := time.Now()
	for range 4 {
		if err := l.Wait(ctx); err != nil {
			t.Fatal(err)
		}
	}
	// The first token is immediate, the next three each wait ~20 ms.
	if el := time.Since(start); el < 50*time.Millisecond {
		t.Fatalf("4 waits at 50/s with burst 1 took %v, want >= ~60ms", el)
	}
}

func TestWaitCancelReturnsToken(t *testing.T) {
	l, err := New(0.001, 1) // effectively no refill during the test
	if err != nil {
		t.Fatal(err)
	}
	if !l.Allow() {
		t.Fatal("first token must be available")
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- l.Wait(ctx) }()
	time.Sleep(20 * time.Millisecond)
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Wait = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Wait ignored cancellation")
	}
	if tok := l.Tokens(); tok < -0.01 || tok > 0.01 {
		t.Fatalf("a cancelled waiter must return its reservation: tokens = %.3f, want ~0", tok)
	}

	dctx, dcancel := context.WithTimeout(context.Background(), 10*time.Millisecond)
	defer dcancel()
	if err := l.Wait(dctx); !errors.Is(err, ErrDeadline) {
		t.Fatalf("Wait with a too-short deadline = %v, want ErrDeadline", err)
	}
}

func TestGroupPerExchange(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	g, err := NewGroup(1, 1, WithClock(clk.Now))
	if err != nil {
		t.Fatal(err)
	}
	if g.For("binance") != g.For("binance") {
		t.Fatal("For must return the same limiter for the same exchange")
	}
	if !g.For("binance").Allow() {
		t.Fatal("binance first token")
	}
	if g.For("binance").Allow() {
		t.Fatal("binance bucket must be empty")
	}
	if !g.For("kraken").Allow() {
		t.Fatal("kraken has its own bucket")
	}
}

func TestConcurrentAllowNeverExceedsBurst(t *testing.T) {
	clk := &fakeClock{t: time.Unix(0, 0)}
	l, err := New(1, 10, WithClock(clk.Now))
	if err != nil {
		t.Fatal(err)
	}
	var ok atomic.Int64
	var wg sync.WaitGroup
	for range 64 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 10 {
				if l.Allow() {
					ok.Add(1)
				}
			}
		}()
	}
	wg.Wait()
	if got := ok.Load(); got != 10 {
		t.Fatalf("%d tokens granted with a frozen clock, want exactly burst = 10", got)
	}
}
