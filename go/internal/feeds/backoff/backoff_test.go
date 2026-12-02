package backoff

import (
	"context"
	"math"
	"testing"
	"time"
)

func TestCeiling(t *testing.T) {
	cases := []struct {
		name    string
		p       Policy
		attempt int
		want    time.Duration
	}{
		{name: "defaults first", p: Policy{}, attempt: 0, want: DefaultBase},
		{name: "defaults capped", p: Policy{}, attempt: 50, want: DefaultMax},
		{name: "doubles", p: Policy{Base: 100 * time.Millisecond, Max: time.Second}, attempt: 2, want: 400 * time.Millisecond},
		{name: "capped at max", p: Policy{Base: 100 * time.Millisecond, Max: time.Second}, attempt: 4, want: time.Second},
		{name: "negative attempt", p: Policy{Base: time.Second, Max: time.Minute}, attempt: -3, want: time.Second},
		{name: "max below base raised", p: Policy{Base: time.Second, Max: time.Millisecond}, attempt: 3, want: time.Second},
		{name: "huge attempt saturates", p: Policy{Base: time.Nanosecond, Max: time.Duration(math.MaxInt64)}, attempt: math.MaxInt32, want: time.Duration(math.MaxInt64)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.p.Ceiling(tc.attempt); got != tc.want {
				t.Fatalf("Ceiling(%d) = %v, want %v", tc.attempt, got, tc.want)
			}
		})
	}
}

func TestDelayFullJitterBounds(t *testing.T) {
	cases := []struct {
		name string
		r    float64
	}{
		{name: "zero", r: 0},
		{name: "middle", r: 0.5},
		{name: "just below one", r: math.Nextafter(1, 0)},
		{name: "out of range falls back to zero", r: 1.5},
		{name: "negative falls back to zero", r: -0.1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := Policy{Base: 10 * time.Millisecond, Max: 200 * time.Millisecond, Rand: func() float64 { return tc.r }}
			for attempt := range 10 {
				d := p.Delay(attempt)
				c := p.Ceiling(attempt)
				if d < 0 || d >= c {
					t.Fatalf("attempt %d: Delay = %v outside [0, %v)", attempt, d, c)
				}
				if tc.r >= 0 && tc.r < 1 {
					if want := time.Duration(tc.r * float64(c)); d != want {
						t.Fatalf("attempt %d: Delay = %v, want %v", attempt, d, want)
					}
				} else if d != 0 {
					t.Fatalf("attempt %d: invalid rand must yield 0, got %v", attempt, d)
				}
			}
		})
	}
}

func TestDelayDefaultRandInBounds(t *testing.T) {
	p := Policy{Base: time.Millisecond, Max: 50 * time.Millisecond}
	for i := range 1000 {
		attempt := i % 12
		if d := p.Delay(attempt); d < 0 || d >= p.Ceiling(attempt) {
			t.Fatalf("Delay(%d) = %v outside [0, %v)", attempt, d, p.Ceiling(attempt))
		}
	}
}

func TestSleep(t *testing.T) {
	if err := Sleep(context.Background(), time.Millisecond); err != nil {
		t.Fatalf("Sleep elapsed: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	start := time.Now()
	if err := Sleep(ctx, time.Hour); err != context.Canceled {
		t.Fatalf("Sleep on cancelled ctx = %v, want context.Canceled", err)
	}
	if time.Since(start) > time.Second {
		t.Fatal("Sleep ignored cancellation")
	}
	if err := Sleep(ctx, 0); err != context.Canceled {
		t.Fatalf("Sleep(0) on cancelled ctx = %v, want context.Canceled", err)
	}
}
