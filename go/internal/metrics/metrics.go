// Package metrics holds the crypto daemon's Prometheus metrics and the
// loopback-only HTTP server that exposes them.
//
// Every metric lives in a private registry (never the process-global default
// one), so several daemons or tests can coexist in one process. The recording
// methods are safe on a nil *Metrics, so connectors run unchanged with
// metrics disabled.
//
// Exposed series (prefix nglab_crypto_):
//
//	feed_up{venue,stream}                  1 while the stream's WebSocket is connected
//	feed_reconnects_total{venue,stream}    connections lost or failed, each followed by a retry
//	feed_messages_total{venue,stream}      messages decoded and published
//	feed_decode_errors_total{venue,stream} messages that could not be decoded
//	feed_last_message_timestamp_seconds{venue,stream}
//	                                       local receive time of the newest message (staleness)
//	feed_lag_seconds{venue,stream}         venue event time -> local receive time, for
//	                                       streams whose messages carry an event time
//	breaker_state{venue}                   0 closed, 1 open, 2 half-open
//	dispatcher_dropped_frames_total        frames dropped by the drop-oldest queue
//
// plus the standard go_* and process_* collectors.
package metrics

import (
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
)

// Namespace prefixes every daemon metric.
const Namespace = "nglab_crypto"

// Metrics is the daemon's metric set.
type Metrics struct {
	reg *prometheus.Registry

	feedUp       *prometheus.GaugeVec
	reconnects   *prometheus.CounterVec
	messages     *prometheus.CounterVec
	decodeErrors *prometheus.CounterVec
	lastMessage  *prometheus.GaugeVec
	lag          *prometheus.HistogramVec
	breakerState *prometheus.GaugeVec
}

// New creates the metric set in a fresh registry, together with the Go
// runtime and process collectors.
func New() *Metrics {
	labels := []string{"venue", "stream"}
	m := &Metrics{
		reg: prometheus.NewRegistry(),
		feedUp: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Namespace: Namespace, Name: "feed_up",
			Help: "1 while the feed stream's WebSocket is connected, 0 otherwise.",
		}, labels),
		reconnects: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: Namespace, Name: "feed_reconnects_total",
			Help: "Feed connections that failed or were lost and are being retried.",
		}, labels),
		messages: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: Namespace, Name: "feed_messages_total",
			Help: "Feed messages decoded and published to the dispatcher.",
		}, labels),
		decodeErrors: prometheus.NewCounterVec(prometheus.CounterOpts{
			Namespace: Namespace, Name: "feed_decode_errors_total",
			Help: "Feed messages that could not be decoded.",
		}, labels),
		lastMessage: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Namespace: Namespace, Name: "feed_last_message_timestamp_seconds",
			Help: "Unix time at which the newest feed message was received.",
		}, labels),
		lag: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Namespace: Namespace, Name: "feed_lag_seconds",
			Help:    "Venue event time to local receive time, for messages that carry an event time.",
			Buckets: []float64{.001, .0025, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5},
		}, labels),
		breakerState: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Namespace: Namespace, Name: "breaker_state",
			Help: "Connect circuit breaker state per venue: 0 closed, 1 open, 2 half-open.",
		}, []string{"venue"}),
	}
	m.reg.MustRegister(
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
		m.feedUp, m.reconnects, m.messages, m.decodeErrors, m.lastMessage, m.lag, m.breakerState,
	)
	return m
}

// Registry returns the private registry (for the HTTP handler and tests).
func (m *Metrics) Registry() *prometheus.Registry { return m.reg }

// RegisterDropped exposes dropped() as nglab_crypto_dispatcher_dropped_frames_total.
// dropped must be monotonic and safe for concurrent use (feeds.Dispatcher.Dropped is).
// It returns an error if called twice.
func (m *Metrics) RegisterDropped(dropped func() uint64) error {
	return m.reg.Register(prometheus.NewCounterFunc(prometheus.CounterOpts{
		Namespace: Namespace, Name: "dispatcher_dropped_frames_total",
		Help: "Frames dropped by the outbound drop-oldest queue because it was full.",
	}, func() float64 { return float64(dropped()) }))
}

// FeedUp records whether a stream is connected.
func (m *Metrics) FeedUp(venue, stream string, up bool) {
	if m == nil {
		return
	}
	v := 0.0
	if up {
		v = 1
	}
	m.feedUp.WithLabelValues(venue, stream).Set(v)
}

// Reconnect counts one lost or failed connection that will be retried.
func (m *Metrics) Reconnect(venue, stream string) {
	if m == nil {
		return
	}
	m.reconnects.WithLabelValues(venue, stream).Inc()
}

// Message records one published message received at recv. When hasLag is
// true, lag (venue event time to recv) is observed in feed_lag_seconds; pass
// false when the message has no event time. Negative lags (clock skew) are
// recorded as 0.
func (m *Metrics) Message(venue, stream string, recv time.Time, lag time.Duration, hasLag bool) {
	if m == nil {
		return
	}
	m.messages.WithLabelValues(venue, stream).Inc()
	m.lastMessage.WithLabelValues(venue, stream).Set(float64(recv.UnixNano()) / 1e9)
	if hasLag {
		m.lag.WithLabelValues(venue, stream).Observe(max(0, lag.Seconds()))
	}
}

// DecodeError counts one message that could not be decoded.
func (m *Metrics) DecodeError(venue, stream string) {
	if m == nil {
		return
	}
	m.decodeErrors.WithLabelValues(venue, stream).Inc()
}

// BreakerState records a venue's circuit breaker state (0 closed, 1 open,
// 2 half-open; the values of breaker.State).
func (m *Metrics) BreakerState(venue string, state int) {
	if m == nil {
		return
	}
	m.breakerState.WithLabelValues(venue).Set(float64(state))
}
