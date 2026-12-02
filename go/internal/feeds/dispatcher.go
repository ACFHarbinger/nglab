package feeds

import (
	"sync"
	"sync/atomic"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// Dispatcher fans frames from N feeds into one bounded output channel.
//
// Publish never waits for the consumer: when the buffer is full the oldest
// buffered frame is dropped and counted. Dropping only ever removes the frame
// at the head of the queue, so frames from one publisher keep their relative
// order. Every published frame is either received from Out or counted by
// Dropped.
//
// All methods are safe for concurrent use.
type Dispatcher struct {
	out     chan *pb.Frame
	mu      sync.Mutex // serializes the overflow (drop-oldest) path
	dropped atomic.Uint64
}

// NewDispatcher returns a Dispatcher whose output buffer holds capacity
// frames. A capacity below 1 is treated as 1, because drop-oldest needs at
// least one buffered slot.
func NewDispatcher(capacity int) *Dispatcher {
	if capacity < 1 {
		capacity = 1
	}
	return &Dispatcher{out: make(chan *pb.Frame, capacity)}
}

// Publish enqueues f without waiting for the consumer. If the buffer is full,
// the oldest buffered frame is dropped and the counter reported by Dropped is
// incremented. A nil f is ignored.
//
// The common case is a single non-blocking channel send. Only the overflow
// path takes a mutex, which is held for a few non-blocking channel operations
// and never across I/O. That mutex is contention only: whoever holds it never
// waits for the consumer, so Publish never waits for the consumer either.
// Under sustained overflow from many publishers they take turns on it, each
// for a few channel operations; that serializes them but cannot stall them.
func (d *Dispatcher) Publish(f *pb.Frame) {
	if f == nil {
		return
	}
	select {
	case d.out <- f:
		return
	default:
	}

	d.mu.Lock()
	defer d.mu.Unlock()
	for {
		select {
		case d.out <- f:
			return
		default:
		}
		// Still full: drop the oldest frame. The receive can miss if the
		// consumer emptied a slot meanwhile; the next send then succeeds.
		select {
		case <-d.out:
			d.dropped.Add(1)
		default:
		}
	}
}

// Out returns the receive side of the queue, consumed by the loopback bridge.
func (d *Dispatcher) Out() <-chan *pb.Frame { return d.out }

// Dropped reports how many frames were dropped because the queue was full.
func (d *Dispatcher) Dropped() uint64 { return d.dropped.Load() }
