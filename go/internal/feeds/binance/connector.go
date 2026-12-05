// Package binance is the Binance spot public market-data connector. It ports
// the WebSocket price stream of rust/src/web/exchanges/binance.rs
// (Exchange::stream_prices) to Go.
//
// Each configured (symbol, stream kind) pair is one WebSocket connection to
// <BaseURL>/ws/<symbol>@<kind>, run by its own goroutine. Messages are
// normalized into pb.Tick frames and handed to a publish function (normally
// feeds.Dispatcher.Publish, which never blocks).
//
// Resilience, per stream:
//   - Lost or failed connections are retried after an exponential backoff
//     with full jitter (internal/feeds/backoff). The attempt counter resets
//     only once a connection has delivered a message, so a server that
//     accepts and immediately drops does not cause a tight loop.
//   - Every connect attempt first takes a token from the exchange's rate
//     limiter (internal/feeds/ratelimit), shared by all streams, and passes
//     the exchange's circuit breaker (internal/feeds/breaker). A connect
//     attempt succeeds for the breaker when the connection delivers its first
//     message, and fails when the dial fails or the connection ends first.
//   - A keepalive goroutine pings the server; a missing pong closes the
//     connection, so a silently dead TCP path is noticed even on quiet streams.
//
// Tick semantics: all streams of one symbol share one state, so every Tick
// carries the newest known best bid/ask and the newest trade (zero until the
// first update of that kind). Tick.seq is a local per-symbol counter starting
// at 1 that survives reconnects: Binance's bookTicker update ids and trade ids
// are different sequences, so neither can be used once both streams run.
// Tick.exchange_ts_nanos is the trade event time (E) for ticks caused by a
// trade and 0 for bookTicker ticks, which carry no event time on spot.
package binance

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/ACFHarbinger/nglab/go/internal/feeds/backoff"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/breaker"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/ratelimit"
	"github.com/ACFHarbinger/nglab/go/internal/metrics"
	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// Venue is the lower-case venue id written into Tick.venue.
const Venue = "binance"

// DefaultBaseURL is the Binance spot market-data WebSocket endpoint.
const DefaultBaseURL = "wss://stream.binance.com:9443"

// Defaults used when a Config field is zero.
const (
	DefaultDialTimeout  = 10 * time.Second
	DefaultPingInterval = 30 * time.Second
	DefaultPongTimeout  = 10 * time.Second
	// DefaultReadLimit bounds one WebSocket message; market-data messages
	// are a few hundred bytes.
	DefaultReadLimit = 1 << 20
)

// Config configures a Connector.
type Config struct {
	// Symbols are Binance spot symbols, e.g. "btcusdt" (see ParseSymbol).
	// At least one is required; duplicates are ignored.
	Symbols []string
	// Streams are the stream kinds to open for every symbol. Empty means
	// []StreamKind{BookTicker}.
	Streams []StreamKind
	// BaseURL is the WebSocket endpoint without the /ws/... path. Empty
	// means DefaultBaseURL. Tests point it at a local server.
	BaseURL string
	// Backoff is the reconnect delay policy.
	Backoff backoff.Policy
	// Limiter gates connect attempts; share one per exchange. Nil means
	// unlimited.
	Limiter *ratelimit.Limiter
	// Breaker guards connect attempts; share one per exchange. Nil means none.
	Breaker *breaker.Breaker
	// Metrics records feed metrics. Nil disables them.
	Metrics *metrics.Metrics
	// Logger receives structured logs. Nil uses slog.Default().
	Logger *slog.Logger
	// DialTimeout bounds one WebSocket handshake.
	DialTimeout time.Duration
	// PingInterval is the keepalive ping period; PongTimeout bounds the wait
	// for each pong.
	PingInterval, PongTimeout time.Duration
	// Now replaces time.Now for receive timestamps (tests).
	Now func() time.Time
}

// Connector streams Binance market data. Create it with New and start it
// with Run.
type Connector struct {
	cfg     Config
	symbols []*symbolState
	streams []StreamKind
	log     *slog.Logger
}

// symbolState is the per-symbol state shared by that symbol's streams.
type symbolState struct {
	sym   Symbol
	upper string // Binance's upper-case form, as in the "s" field

	mu       sync.Mutex // guards the fields below and orders publishes
	seq      uint64
	book     book
	last     float64
	lastSize float64
}

// New validates cfg and returns a Connector.
func New(cfg Config) (*Connector, error) {
	if len(cfg.Symbols) == 0 {
		return nil, errors.New("binance: no symbols configured")
	}
	if cfg.BaseURL == "" {
		cfg.BaseURL = DefaultBaseURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	switch {
	case strings.HasPrefix(cfg.BaseURL, "ws://"), strings.HasPrefix(cfg.BaseURL, "wss://"):
	default:
		return nil, fmt.Errorf("binance: base URL %q must start with ws:// or wss://", cfg.BaseURL)
	}
	if cfg.DialTimeout <= 0 {
		cfg.DialTimeout = DefaultDialTimeout
	}
	if cfg.PingInterval <= 0 {
		cfg.PingInterval = DefaultPingInterval
	}
	if cfg.PongTimeout <= 0 {
		cfg.PongTimeout = DefaultPongTimeout
	}
	if cfg.Now == nil {
		cfg.Now = time.Now
	}
	log := cfg.Logger
	if log == nil {
		log = slog.Default()
	}

	c := &Connector{cfg: cfg, log: log.With("venue", Venue)}
	seen := make(map[string]bool)
	for _, s := range cfg.Symbols {
		sym, err := ParseSymbol(s)
		if err != nil {
			return nil, err
		}
		if seen[sym.Raw] {
			continue
		}
		seen[sym.Raw] = true
		c.symbols = append(c.symbols, &symbolState{sym: sym, upper: strings.ToUpper(sym.Raw)})
	}
	streams := cfg.Streams
	if len(streams) == 0 {
		streams = []StreamKind{BookTicker}
	}
	seenKind := make(map[StreamKind]bool)
	for _, k := range streams {
		if k != BookTicker && k != Trade {
			return nil, fmt.Errorf("binance: unsupported stream kind %q", k)
		}
		if !seenKind[k] {
			seenKind[k] = true
			c.streams = append(c.streams, k)
		}
	}
	return c, nil
}

// StreamNames returns the Binance stream names the connector opens, e.g.
// "btcusdt@bookTicker", in start order.
func (c *Connector) StreamNames() []string {
	var names []string
	for _, s := range c.symbols {
		for _, k := range c.streams {
			names = append(names, streamName(s.sym, k))
		}
	}
	return names
}

func streamName(s Symbol, k StreamKind) string { return s.Raw + "@" + string(k) }

// Run opens every stream, each in its own goroutine, and publishes ticks
// until ctx is done. It then waits for all stream goroutines to exit and
// returns ctx.Err(). publish must not block (feeds.Dispatcher.Publish does
// not); it is called with a per-symbol lock held, so ticks of one symbol are
// published in seq order.
func (c *Connector) Run(ctx context.Context, publish func(*pb.Frame)) error {
	var wg sync.WaitGroup
	for _, s := range c.symbols {
		for _, k := range c.streams {
			wg.Add(1)
			go func() {
				defer wg.Done()
				c.runStream(ctx, s, k, publish)
			}()
		}
	}
	wg.Wait()
	return ctx.Err()
}

// runStream is the reconnect loop of one stream.
func (c *Connector) runStream(ctx context.Context, s *symbolState, kind StreamKind, publish func(*pb.Frame)) {
	name := streamName(s.sym, kind)
	url := c.cfg.BaseURL + "/ws/" + name
	log := c.log.With("stream", name)
	m := c.cfg.Metrics
	m.FeedUp(Venue, name, false)

	attempt := 0
	for {
		if err := c.awaitBreaker(ctx); err != nil {
			return
		}
		if c.cfg.Limiter != nil {
			if err := c.cfg.Limiter.Wait(ctx); err != nil {
				c.releaseBreaker(false)
				return
			}
		}

		delivered, err := c.session(ctx, url, s, kind, name, publish, log)
		if ctx.Err() != nil {
			m.FeedUp(Venue, name, false)
			log.Debug("stream stopped")
			return
		}
		if delivered {
			attempt = 0
		}
		delay := c.cfg.Backoff.Delay(attempt)
		attempt++
		m.Reconnect(Venue, name)
		log.Warn("stream disconnected; reconnecting",
			"err", err, "delivered", delivered, "attempt", attempt, "retry_in", delay)
		if backoff.Sleep(ctx, delay) != nil {
			return
		}
	}
}

// awaitBreaker blocks until the breaker admits a connect attempt or ctx is
// done. Without a breaker it only checks ctx.
func (c *Connector) awaitBreaker(ctx context.Context) error {
	br := c.cfg.Breaker
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		if br == nil || br.Allow() == nil {
			return nil
		}
		// Poll at most once a second, so streams waiting behind a half-open
		// trial resume soon after it succeeds.
		wait := min(max(br.RetryAfter(), 10*time.Millisecond), time.Second)
		if err := backoff.Sleep(ctx, wait); err != nil {
			return err
		}
	}
}

// releaseBreaker reports the outcome of an attempt admitted by awaitBreaker.
func (c *Connector) releaseBreaker(ok bool) {
	switch br := c.cfg.Breaker; {
	case br == nil:
	case ok:
		br.Success()
	default:
		br.Failure()
	}
}

// NewBreaker returns a connect circuit breaker for Binance whose state
// changes are logged and recorded in m (nglab_crypto_breaker_state). Share
// one per exchange through Config.Breaker. cfg.OnStateChange is overridden.
func NewBreaker(cfg breaker.Config, m *metrics.Metrics, log *slog.Logger) *breaker.Breaker {
	if log == nil {
		log = slog.Default()
	}
	log = log.With("venue", Venue)
	m.BreakerState(Venue, int(breaker.Closed))
	cfg.OnStateChange = func(from, to breaker.State) {
		m.BreakerState(Venue, int(to))
		lvl := slog.LevelInfo
		if to == breaker.Open {
			lvl = slog.LevelWarn
		}
		log.Log(context.Background(), lvl, "connect circuit breaker state changed", "from", from, "to", to)
	}
	return breaker.New(cfg)
}

// session dials url, streams until the connection ends, and reports whether
// at least one message was delivered. It always settles the breaker attempt.
func (c *Connector) session(ctx context.Context, url string, s *symbolState, kind StreamKind, name string, publish func(*pb.Frame), log *slog.Logger) (delivered bool, err error) {
	settled := false
	settle := func(ok bool) {
		if !settled {
			settled = true
			c.releaseBreaker(ok)
		}
	}
	defer func() { settle(false) }()

	dctx, cancel := context.WithTimeout(ctx, c.cfg.DialTimeout)
	conn, _, err := websocket.Dial(dctx, url, nil)
	cancel()
	if err != nil {
		return false, err
	}
	defer conn.CloseNow()
	conn.SetReadLimit(DefaultReadLimit)

	m := c.cfg.Metrics
	m.FeedUp(Venue, name, true)
	defer m.FeedUp(Venue, name, false)
	log.Info("stream connected")

	sctx, stop := context.WithCancel(ctx)
	defer stop()
	keepaliveDone := make(chan struct{})
	go func() {
		defer close(keepaliveDone)
		c.keepalive(sctx, conn, log)
	}()
	defer func() { stop(); <-keepaliveDone }()

	for {
		_, data, err := conn.Read(sctx)
		if err != nil {
			return delivered, err
		}
		recv := c.cfg.Now()
		lag, hasLag, derr := c.apply(s, kind, data, recv, publish)
		if derr != nil {
			m.DecodeError(Venue, name)
			log.Warn("dropping undecodable message", "err", derr, "bytes", len(data))
			continue
		}
		m.Message(Venue, name, recv, lag, hasLag)
		if !delivered {
			delivered = true
			settle(true)
		}
	}
}

// keepalive pings conn every PingInterval; a ping without a pong within
// PongTimeout closes the connection, which ends the read loop.
func (c *Connector) keepalive(ctx context.Context, conn *websocket.Conn, log *slog.Logger) {
	t := time.NewTicker(c.cfg.PingInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		pctx, cancel := context.WithTimeout(ctx, c.cfg.PongTimeout)
		err := conn.Ping(pctx)
		cancel()
		if err != nil {
			if ctx.Err() == nil {
				log.Warn("keepalive ping failed; closing connection", "err", err)
				_ = conn.CloseNow()
			}
			return
		}
	}
}

// apply decodes one message, folds it into the symbol state and publishes
// the resulting tick. Decoding happens outside the symbol lock; the state
// update, seq assignment and publish happen under it, so across the symbol's
// streams seq order equals publish order and every tick reflects all updates
// published before it. It returns the event-time lag, if the message has one.
func (c *Connector) apply(s *symbolState, kind StreamKind, data []byte, recv time.Time, publish func(*pb.Frame)) (lag time.Duration, hasLag bool, err error) {
	switch kind {
	case BookTicker:
		b, err := decodeBookTicker(data, s.upper)
		if err != nil {
			return 0, false, err
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		s.book = b
		s.publishLocked(0, recv, publish)
		return 0, false, nil
	case Trade:
		t, err := decodeTrade(data, s.upper)
		if err != nil {
			return 0, false, err
		}
		event := time.UnixMilli(t.eventTimeMs)
		s.mu.Lock()
		defer s.mu.Unlock()
		s.last, s.lastSize = t.price, t.size
		s.publishLocked(event.UnixNano(), recv, publish)
		return recv.Sub(event), true, nil
	}
	return 0, false, fmt.Errorf("unsupported stream kind %q", kind)
}

// publishLocked assigns the next per-symbol seq to a snapshot of the current
// state and publishes it; s.mu must be held.
func (s *symbolState) publishLocked(exchangeTs int64, recv time.Time, publish func(*pb.Frame)) {
	s.seq++
	publish(&pb.Frame{Payload: &pb.Frame_Tick{Tick: &pb.Tick{
		Symbol:          s.sym.Canonical,
		Venue:           Venue,
		Bid:             s.book.bid,
		Ask:             s.book.ask,
		BidSize:         s.book.bidSize,
		AskSize:         s.book.askSize,
		Last:            s.last,
		LastSize:        s.lastSize,
		ExchangeTsNanos: exchangeTs,
		RecvTsNanos:     recv.UnixNano(),
		Seq:             s.seq,
	}}})
}
