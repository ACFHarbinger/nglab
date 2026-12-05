// Package ratelimit provides a token-bucket rate limiter, used per exchange to
// keep connection attempts (and, later, REST/order requests) under the venue's
// published limits. One Limiter is shared by every stream goroutine of an
// exchange, so the limit applies to the exchange as a whole.
package ratelimit

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// ErrDeadline is returned by Wait when ctx has a deadline that ends before a
// token could become available.
var ErrDeadline = errors.New("ratelimit: wait would exceed the context deadline")

// Limiter is a token bucket: it holds up to Burst tokens and refills at Rate
// tokens per second. Each Allow or Wait consumes one token. Safe for
// concurrent use.
type Limiter struct {
	rate  float64 // tokens per second
	burst float64

	mu     sync.Mutex
	tokens float64
	last   time.Time
	now    func() time.Time
}

// Option configures a Limiter.
type Option func(*Limiter)

// WithClock replaces time.Now, so tests control refill deterministically.
func WithClock(now func() time.Time) Option {
	return func(l *Limiter) { l.now = now }
}

// New returns a Limiter that refills rate tokens per second up to burst
// tokens, starting full. rate must be positive and finite and burst at least 1.
func New(rate float64, burst int, opts ...Option) (*Limiter, error) {
	if !(rate > 0) || math.IsInf(rate, 0) {
		return nil, fmt.Errorf("ratelimit: rate must be positive and finite, got %v", rate)
	}
	if burst < 1 {
		return nil, fmt.Errorf("ratelimit: burst must be at least 1, got %d", burst)
	}
	l := &Limiter{rate: rate, burst: float64(burst), tokens: float64(burst), now: time.Now}
	for _, o := range opts {
		o(l)
	}
	l.last = l.now()
	return l, nil
}

// Every converts "n events per interval" into a per-second rate for New.
func Every(n int, interval time.Duration) float64 {
	return float64(n) / interval.Seconds()
}

// refill must be called with mu held.
func (l *Limiter) refill(now time.Time) {
	if elapsed := now.Sub(l.last); elapsed > 0 {
		l.tokens = min(l.burst, l.tokens+elapsed.Seconds()*l.rate)
	}
	l.last = now
}

// Allow consumes a token if one is available and reports whether it did.
func (l *Limiter) Allow() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.refill(l.now())
	if l.tokens >= 1 {
		l.tokens--
		return true
	}
	return false
}

// reserve consumes a token now, possibly driving the balance negative, and
// returns how long the caller must wait before using it.
func (l *Limiter) reserve() time.Duration {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.refill(l.now())
	l.tokens--
	if l.tokens >= 0 {
		return 0
	}
	return time.Duration(-l.tokens / l.rate * float64(time.Second))
}

// cancel returns a reserved token that was never used.
func (l *Limiter) cancel() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.refill(l.now())
	l.tokens = min(l.burst, l.tokens+1)
}

// Wait blocks until a token is available or ctx is done. Waiters are served
// in reservation order. If ctx ends first (or its deadline is too early to
// ever be satisfied) the token is returned to the bucket and the error is
// ctx.Err() or ErrDeadline.
func (l *Limiter) Wait(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	d := l.reserve()
	if d == 0 {
		return nil
	}
	if dl, ok := ctx.Deadline(); ok && time.Until(dl) < d {
		l.cancel()
		return ErrDeadline
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		l.cancel()
		return ctx.Err()
	}
}

// Tokens reports the tokens currently available (may be negative while
// waiters hold reservations). For metrics and tests.
func (l *Limiter) Tokens() float64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.refill(l.now())
	return l.tokens
}

// Rate returns the refill rate in tokens per second.
func (l *Limiter) Rate() float64 { return l.rate }

// Burst returns the bucket capacity.
func (l *Limiter) Burst() int { return int(l.burst) }

// Group holds one Limiter per exchange, created on first use with the
// group's rate and burst. Safe for concurrent use.
type Group struct {
	rate  float64
	burst int
	opts  []Option

	mu       sync.Mutex
	limiters map[string]*Limiter
}

// NewGroup returns a Group whose per-exchange limiters refill rate tokens per
// second up to burst. The arguments are validated as in New.
func NewGroup(rate float64, burst int, opts ...Option) (*Group, error) {
	if _, err := New(rate, burst, opts...); err != nil {
		return nil, err
	}
	return &Group{rate: rate, burst: burst, opts: opts, limiters: make(map[string]*Limiter)}, nil
}

// For returns the Limiter for exchange, creating it on first use.
func (g *Group) For(exchange string) *Limiter {
	g.mu.Lock()
	defer g.mu.Unlock()
	if l, ok := g.limiters[exchange]; ok {
		return l
	}
	l, _ := New(g.rate, g.burst, g.opts...) // validated by NewGroup
	g.limiters[exchange] = l
	return l
}
