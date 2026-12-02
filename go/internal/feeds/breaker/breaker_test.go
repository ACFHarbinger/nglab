package breaker

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

// TestStateMachine drives the breaker through scripted operations and checks
// the result of each and the state after it.
func TestStateMachine(t *testing.T) {
	type op struct {
		do        string // allow, success, failure, wait
		wait      time.Duration
		wantErr   error // for allow
		wantState State
	}
	const timeout = 10 * time.Second
	cases := []struct {
		name string
		ops  []op
	}{
		{
			name: "stays closed below threshold",
			ops: []op{
				{do: "allow", wantState: Closed}, {do: "failure", wantState: Closed},
				{do: "allow", wantState: Closed}, {do: "failure", wantState: Closed},
				{do: "allow", wantState: Closed},
			},
		},
		{
			name: "success resets the failure count",
			ops: []op{
				{do: "failure", wantState: Closed}, {do: "failure", wantState: Closed},
				{do: "success", wantState: Closed},
				{do: "failure", wantState: Closed}, {do: "failure", wantState: Closed},
				{do: "allow", wantState: Closed},
			},
		},
		{
			name: "opens at threshold and rejects",
			ops: []op{
				{do: "failure", wantState: Closed}, {do: "failure", wantState: Closed},
				{do: "failure", wantState: Open},
				{do: "allow", wantErr: ErrOpen, wantState: Open},
				{do: "wait", wait: timeout - time.Nanosecond, wantState: Open},
				{do: "allow", wantErr: ErrOpen, wantState: Open},
			},
		},
		{
			name: "half-open trial success closes",
			ops: []op{
				{do: "failure"}, {do: "failure"}, {do: "failure", wantState: Open},
				{do: "wait", wait: timeout, wantState: Open},
				{do: "allow", wantState: HalfOpen},
				{do: "allow", wantErr: ErrOpen, wantState: HalfOpen}, // one trial at a time
				{do: "success", wantState: Closed},
				{do: "allow", wantState: Closed},
			},
		},
		{
			name: "half-open trial failure reopens for a full timeout",
			ops: []op{
				{do: "failure"}, {do: "failure"}, {do: "failure", wantState: Open},
				{do: "wait", wait: timeout, wantState: Open},
				{do: "allow", wantState: HalfOpen},
				{do: "failure", wantState: Open},
				{do: "wait", wait: timeout / 2, wantState: Open},
				{do: "allow", wantErr: ErrOpen, wantState: Open},
				{do: "wait", wait: timeout / 2, wantState: Open},
				{do: "allow", wantState: HalfOpen},
			},
		},
		{
			name: "late failure while open does not extend it",
			ops: []op{
				{do: "failure"}, {do: "failure"}, {do: "failure", wantState: Open},
				{do: "wait", wait: timeout - time.Second, wantState: Open},
				{do: "failure", wantState: Open},
				{do: "wait", wait: time.Second, wantState: Open},
				{do: "allow", wantState: HalfOpen},
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clk := &clock{t: time.Unix(1_700_000_000, 0)}
			b := New(Config{FailureThreshold: 3, OpenTimeout: timeout, Now: clk.Now})
			for i, o := range tc.ops {
				switch o.do {
				case "allow":
					if err := b.Allow(); !errors.Is(err, o.wantErr) {
						t.Fatalf("op %d allow: err = %v, want %v", i, err, o.wantErr)
					}
				case "success":
					b.Success()
				case "failure":
					b.Failure()
				case "wait":
					clk.Advance(o.wait)
				}
				if o.wantState != 0 || o.do == "allow" || o.do == "success" {
					if got := b.State(); got != o.wantState {
						t.Fatalf("op %d %s: state = %v, want %v", i, o.do, got, o.wantState)
					}
				}
			}
		})
	}
}

func TestRetryAfter(t *testing.T) {
	clk := &clock{t: time.Unix(0, 0)}
	b := New(Config{FailureThreshold: 1, OpenTimeout: 4 * time.Second, Now: clk.Now})
	if got := b.RetryAfter(); got != 0 {
		t.Fatalf("closed RetryAfter = %v, want 0", got)
	}
	b.Failure()
	clk.Advance(time.Second)
	if got := b.RetryAfter(); got != 3*time.Second {
		t.Fatalf("open RetryAfter = %v, want 3s", got)
	}
	clk.Advance(10 * time.Second)
	if got := b.RetryAfter(); got != 0 {
		t.Fatalf("expired open RetryAfter = %v, want 0", got)
	}
	if err := b.Allow(); err != nil {
		t.Fatal(err)
	}
	if got := b.RetryAfter(); got != 4*time.Second {
		t.Fatalf("half-open with trial in flight RetryAfter = %v, want OpenTimeout", got)
	}
}

func TestDefaults(t *testing.T) {
	b := New(Config{})
	for range DefaultFailureThreshold - 1 {
		b.Failure()
	}
	if b.State() != Closed {
		t.Fatal("must stay closed below the default threshold")
	}
	b.Failure()
	if b.State() != Open {
		t.Fatal("must open at the default threshold")
	}
	if ra := b.RetryAfter(); ra <= 0 || ra > DefaultOpenTimeout {
		t.Fatalf("RetryAfter = %v, want in (0, %v]", ra, DefaultOpenTimeout)
	}
}

func TestOnStateChangeOrder(t *testing.T) {
	clk := &clock{t: time.Unix(0, 0)}
	var got []string
	b := New(Config{FailureThreshold: 1, OpenTimeout: time.Second, Now: clk.Now,
		OnStateChange: func(from, to State) {
			got = append(got, fmt.Sprintf("%v->%v", from, to))
		}})
	b.Failure()
	clk.Advance(time.Second)
	_ = b.Allow()
	b.Failure()
	clk.Advance(time.Second)
	_ = b.Allow()
	b.Success()
	b.Success() // no transition, no callback
	want := "[closed->open open->half-open half-open->open open->half-open half-open->closed]"
	if fmt.Sprint(got) != want {
		t.Fatalf("transitions = %v, want %v", got, want)
	}
}

func TestStateString(t *testing.T) {
	for s, want := range map[State]string{Closed: "closed", Open: "open", HalfOpen: "half-open", State(9): "unknown"} {
		if s.String() != want {
			t.Errorf("%d.String() = %q, want %q", s, s.String(), want)
		}
	}
}

// TestConcurrentSingleTrial checks under -race that only one goroutine wins
// the half-open trial slot.
func TestConcurrentSingleTrial(t *testing.T) {
	clk := &clock{t: time.Unix(0, 0)}
	b := New(Config{FailureThreshold: 1, OpenTimeout: time.Second, Now: clk.Now})
	b.Failure()
	clk.Advance(time.Second)
	var allowed atomic.Int64
	var wg sync.WaitGroup
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if b.Allow() == nil {
				allowed.Add(1)
			}
			_ = b.State()
			_ = b.RetryAfter()
		}()
	}
	wg.Wait()
	if n := allowed.Load(); n != 1 {
		t.Fatalf("%d goroutines got the half-open trial, want 1", n)
	}
}
