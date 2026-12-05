package feeds

import (
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

func tickFrame(venue string, seq uint64) *pb.Frame {
	return &pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{Symbol: "BTC-USDT", Venue: venue, Seq: seq}}}
}

// drainFrames returns the frames currently buffered, in queue order.
func drainFrames(d *Dispatcher) []*pb.Frame {
	var out []*pb.Frame
	for {
		select {
		case f := <-d.Out():
			out = append(out, f)
		default:
			return out
		}
	}
}

// drain returns the tick seq numbers currently buffered, in queue order.
func drain(t *testing.T, d *Dispatcher) []uint64 {
	t.Helper()
	var seqs []uint64
	for _, f := range drainFrames(d) {
		seqs = append(seqs, f.GetTick().GetSeq())
	}
	return seqs
}

func TestDispatcherDropOldest(t *testing.T) {
	cases := []struct {
		name        string
		capacity    int
		publish     int
		wantQueued  []uint64
		wantDropped uint64
	}{
		{name: "below capacity", capacity: 3, publish: 2, wantQueued: []uint64{1, 2}},
		{name: "exactly full", capacity: 3, publish: 3, wantQueued: []uint64{1, 2, 3}},
		{name: "overflow by two", capacity: 3, publish: 5, wantQueued: []uint64{3, 4, 5}, wantDropped: 2},
		{name: "capacity one keeps newest", capacity: 1, publish: 4, wantQueued: []uint64{4}, wantDropped: 3},
		{name: "zero capacity clamps to one", capacity: 0, publish: 2, wantQueued: []uint64{2}, wantDropped: 1},
		{name: "negative capacity clamps to one", capacity: -7, publish: 3, wantQueued: []uint64{3}, wantDropped: 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := NewDispatcher(tc.capacity)
			for i := 1; i <= tc.publish; i++ {
				d.Publish(tickFrame("v", uint64(i)))
			}
			if got := d.Dropped(); got != tc.wantDropped {
				t.Errorf("Dropped() = %d, want %d", got, tc.wantDropped)
			}
			got := drain(t, d)
			if fmt.Sprint(got) != fmt.Sprint(tc.wantQueued) {
				t.Errorf("queued seqs = %v, want %v (oldest must be dropped first)", got, tc.wantQueued)
			}
		})
	}
}

func TestDispatcherIgnoresNil(t *testing.T) {
	d := NewDispatcher(1)
	d.Publish(tickFrame("v", 1))
	d.Publish(nil)
	if got := d.Dropped(); got != 0 {
		t.Fatalf("a nil frame must not displace a queued one: Dropped() = %d", got)
	}
	if got := drain(t, d); fmt.Sprint(got) != "[1]" {
		t.Fatalf("queued seqs = %v, want [1]", got)
	}
}

func TestDispatcherPublishNeverBlocks(t *testing.T) {
	d := NewDispatcher(8)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 1; i <= 10_000; i++ { // nobody consumes
			d.Publish(tickFrame("v", uint64(i)))
		}
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("Publish blocked with a full buffer and no consumer")
	}
	if got, want := d.Dropped(), uint64(10_000-8); got != want {
		t.Fatalf("Dropped() = %d, want %d", got, want)
	}
	if got := drain(t, d); fmt.Sprint(got) != "[9993 9994 9995 9996 9997 9998 9999 10000]" {
		t.Fatalf("queue must hold the newest 8 frames, got %v", got)
	}
}

// TestDispatcherConcurrent runs many publishers against a live consumer and a
// goroutine polling Dropped (the old non-atomic counter fails under -race).
// Every frame must be either received or counted as dropped, and each
// publisher's frames must arrive in order.
func TestDispatcherConcurrent(t *testing.T) {
	const (
		publishers = 8
		perPub     = 5_000
		capacity   = 16
	)
	cases := []struct {
		name     string
		consumer bool
	}{
		{name: "with consumer", consumer: true},
		{name: "no consumer", consumer: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := NewDispatcher(capacity)
			received := make(map[string][]uint64)
			stopConsumer := make(chan struct{})
			consumerDone := make(chan struct{})
			go func() {
				defer close(consumerDone)
				if !tc.consumer {
					<-stopConsumer
					return
				}
				for {
					select {
					case f := <-d.Out():
						tk := f.GetTick()
						received[tk.GetVenue()] = append(received[tk.GetVenue()], tk.GetSeq())
					case <-stopConsumer:
						return
					}
				}
			}()

			stopPoll := make(chan struct{})
			pollDone := make(chan struct{})
			go func() {
				defer close(pollDone)
				var last uint64
				for {
					select {
					case <-stopPoll:
						return
					default:
					}
					n := d.Dropped()
					if n < last {
						t.Errorf("Dropped() went backwards: %d -> %d", last, n)
						return
					}
					last = n
				}
			}()

			var wg sync.WaitGroup
			for p := range publishers {
				wg.Add(1)
				go func() {
					defer wg.Done()
					venue := fmt.Sprintf("pub-%d", p)
					for i := 1; i <= perPub; i++ {
						d.Publish(tickFrame(venue, uint64(i)))
					}
				}()
			}
			wg.Wait()
			close(stopPoll)
			<-pollDone
			close(stopConsumer)
			<-consumerDone

			for _, f := range drainFrames(d) {
				tk := f.GetTick()
				received[tk.GetVenue()] = append(received[tk.GetVenue()], tk.GetSeq())
			}

			total := uint64(0)
			for venue, seqs := range received {
				total += uint64(len(seqs))
				for i := 1; i < len(seqs); i++ {
					if seqs[i] <= seqs[i-1] {
						t.Fatalf("%s: frames reordered: seq %d after %d", venue, seqs[i], seqs[i-1])
					}
				}
			}
			if got, want := total+d.Dropped(), uint64(publishers*perPub); got != want {
				t.Fatalf("received %d + dropped %d = %d, want %d published", total, d.Dropped(), got, want)
			}
			if !tc.consumer && total != capacity {
				t.Fatalf("with no consumer the queue must end full: got %d frames, want %d", total, capacity)
			}
		})
	}
}
