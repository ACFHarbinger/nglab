// Package backoff computes reconnect delays using exponential backoff with
// full jitter (AWS Architecture Blog, "Exponential Backoff And Jitter").
//
// The delay before retry n (n counted from 0) is drawn uniformly from
// [0, min(Max, Base*2^n)). Full jitter spreads reconnecting clients out, so a
// venue outage does not end in a synchronized reconnect storm.
package backoff

import (
	"context"
	"math/rand/v2"
	"time"
)

// Defaults used when a Policy field is zero.
const (
	DefaultBase = 250 * time.Millisecond
	DefaultMax  = 30 * time.Second
)

// Policy is an exponential-backoff-with-full-jitter schedule. The zero value
// uses DefaultBase and DefaultMax. A Policy is a value type; it holds no
// per-connection state, so one Policy may be shared by many goroutines as
// long as Rand is nil or safe for concurrent use.
type Policy struct {
	// Base is the ceiling of the first delay. Zero means DefaultBase.
	Base time.Duration
	// Max caps every delay. Zero means DefaultMax. A Max below Base is
	// raised to Base.
	Max time.Duration
	// Rand returns a uniform value in [0, 1). Nil uses math/rand/v2, which
	// is safe for concurrent use. Tests inject a fixed source.
	Rand func() float64
}

func (p Policy) bounds() (base, ceiling time.Duration) {
	base, ceiling = p.Base, p.Max
	if base <= 0 {
		base = DefaultBase
	}
	if ceiling <= 0 {
		ceiling = DefaultMax
	}
	if ceiling < base {
		ceiling = base
	}
	return base, ceiling
}

// Ceiling returns the exclusive upper bound of the delay for retry attempt
// (attempt counted from 0): min(Max, Base*2^attempt). A negative attempt is
// treated as 0. The computation saturates instead of overflowing.
func (p Policy) Ceiling(attempt int) time.Duration {
	base, ceiling := p.bounds()
	if attempt < 0 {
		attempt = 0
	}
	d := base
	for range attempt {
		if d >= ceiling/2 {
			return ceiling
		}
		d *= 2
	}
	return min(d, ceiling)
}

// Delay returns a random delay in [0, Ceiling(attempt)).
func (p Policy) Delay(attempt int) time.Duration {
	r := p.Rand
	if r == nil {
		r = rand.Float64
	}
	f := r()
	if f < 0 || f >= 1 {
		f = 0
	}
	return time.Duration(f * float64(p.Ceiling(attempt)))
}

// Sleep waits for d or until ctx is done, whichever comes first. It returns
// ctx.Err() if ctx ended the wait and nil otherwise. A non-positive d returns
// immediately (still reporting a done ctx).
func Sleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}
