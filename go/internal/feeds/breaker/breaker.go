// Package breaker implements a circuit breaker (closed / open / half-open)
// that wraps exchange connect attempts.
//
//   - Closed: attempts are allowed. FailureThreshold consecutive failures
//     open the breaker.
//   - Open: attempts are rejected with ErrOpen until OpenTimeout has passed
//     since the breaker opened; then the next Allow moves it to half-open.
//   - Half-open: exactly one trial attempt is allowed at a time. Its success
//     closes the breaker; its failure opens it again for another OpenTimeout.
//
// A venue that is down therefore costs one probe per OpenTimeout instead of a
// reconnect storm, independently of how many stream goroutines share it.
package breaker

import (
	"errors"
	"sync"
	"time"
)

// State is the breaker state.
type State int

// Breaker states.
const (
	Closed State = iota
	Open
	HalfOpen
)

// String returns the lower-case state name used in logs.
func (s State) String() string {
	switch s {
	case Closed:
		return "closed"
	case Open:
		return "open"
	case HalfOpen:
		return "half-open"
	default:
		return "unknown"
	}
}

// ErrOpen is returned by Allow while the breaker rejects attempts (open, or
// half-open with the trial already in flight).
var ErrOpen = errors.New("breaker: circuit open")

// Defaults used when a Config field is zero.
const (
	DefaultFailureThreshold = 5
	DefaultOpenTimeout      = 30 * time.Second
)

// Config configures a Breaker. Zero fields take the defaults above.
type Config struct {
	// FailureThreshold is the number of consecutive failures that opens a
	// closed breaker.
	FailureThreshold int
	// OpenTimeout is how long the breaker stays open before allowing a
	// half-open trial.
	OpenTimeout time.Duration
	// Now replaces time.Now (tests).
	Now func() time.Time
	// OnStateChange, if set, is called after every transition, outside the
	// breaker's state lock, in transition order. It may call State and
	// RetryAfter but must not call Allow, Success or Failure on the same
	// breaker (that would deadlock).
	OnStateChange func(from, to State)
}

// Breaker is a circuit breaker. Safe for concurrent use.
type Breaker struct {
	threshold int
	timeout   time.Duration
	now       func() time.Time
	onChange  func(from, to State)

	mu       sync.Mutex
	state    State
	failures int
	openedAt time.Time
	trial    bool // a half-open trial is in flight

	notifyMu sync.Mutex // orders OnStateChange calls
}

// New returns a closed Breaker.
func New(cfg Config) *Breaker {
	b := &Breaker{
		threshold: cfg.FailureThreshold,
		timeout:   cfg.OpenTimeout,
		now:       cfg.Now,
		onChange:  cfg.OnStateChange,
	}
	if b.threshold <= 0 {
		b.threshold = DefaultFailureThreshold
	}
	if b.timeout <= 0 {
		b.timeout = DefaultOpenTimeout
	}
	if b.now == nil {
		b.now = time.Now
	}
	return b
}

// transition is a recorded state change to report after unlocking.
type transition struct {
	from, to State
	ok       bool
}

// setLocked changes state; mu must be held.
func (b *Breaker) setLocked(to State) transition {
	if b.state == to {
		return transition{}
	}
	tr := transition{from: b.state, to: to, ok: true}
	b.state = to
	switch to {
	case Open:
		b.openedAt = b.now()
		b.trial = false
	case Closed:
		b.failures = 0
		b.trial = false
	}
	return tr
}

// unlockAndNotify releases mu and reports tr. notifyMu is taken before mu is
// released, so callbacks run in the order the transitions happened, but the
// callback itself runs without mu held and may call State or RetryAfter.
func (b *Breaker) unlockAndNotify(tr transition) {
	if !tr.ok || b.onChange == nil {
		b.mu.Unlock()
		return
	}
	b.notifyMu.Lock()
	b.mu.Unlock()
	defer b.notifyMu.Unlock()
	b.onChange(tr.from, tr.to)
}

// Allow reports whether an attempt may proceed. On nil the caller must
// report the outcome with exactly one call to Success or Failure. ErrOpen
// means the attempt must not be made; RetryAfter says when to ask again.
func (b *Breaker) Allow() error {
	b.mu.Lock()
	var tr transition
	var err error
	switch b.state {
	case Closed:
	case Open:
		if b.now().Sub(b.openedAt) < b.timeout {
			err = ErrOpen
			break
		}
		tr = b.setLocked(HalfOpen)
		b.trial = true
	case HalfOpen:
		if b.trial {
			err = ErrOpen
		} else {
			b.trial = true
		}
	}
	b.unlockAndNotify(tr)
	return err
}

// Success records a successful attempt: it closes a half-open breaker and
// resets the consecutive-failure count.
func (b *Breaker) Success() {
	b.mu.Lock()
	tr := b.setLocked(Closed)
	b.failures = 0
	b.unlockAndNotify(tr)
}

// Failure records a failed attempt: a half-open trial failure reopens the
// breaker, and the FailureThreshold-th consecutive failure while closed opens
// it. Failures reported while already open (from attempts allowed before it
// opened) do not extend the open period.
func (b *Breaker) Failure() {
	b.mu.Lock()
	var tr transition
	switch b.state {
	case Closed:
		b.failures++
		if b.failures >= b.threshold {
			tr = b.setLocked(Open)
		}
	case HalfOpen:
		tr = b.setLocked(Open)
	}
	b.unlockAndNotify(tr)
}

// State returns the current state. An open breaker whose timeout has passed
// still reports Open until the next Allow moves it to half-open.
func (b *Breaker) State() State {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.state
}

// RetryAfter returns how long until Allow may succeed: 0 when closed or when
// a half-open trial slot is free, the remaining open time when open, and
// OpenTimeout as a polling hint while a half-open trial is in flight.
func (b *Breaker) RetryAfter() time.Duration {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch b.state {
	case Open:
		return max(0, b.timeout-b.now().Sub(b.openedAt))
	case HalfOpen:
		if b.trial {
			return b.timeout
		}
	}
	return 0
}
