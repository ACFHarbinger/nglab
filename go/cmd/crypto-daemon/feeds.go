package main

import (
	"context"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"github.com/ACFHarbinger/nglab/go/internal/feeds/backoff"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/binance"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/breaker"
	"github.com/ACFHarbinger/nglab/go/internal/feeds/ratelimit"
	"github.com/ACFHarbinger/nglab/go/internal/metrics"
	"github.com/ACFHarbinger/nglab/go/internal/pb"
)

// feedSpec is one venue's entry of --feeds.
type feedSpec struct {
	venue   string
	symbols []string
}

// knownVenues are the venues --feeds accepts.
var knownVenues = []string{binance.Venue}

// parseFeeds parses --feeds: ";"-separated "<venue>:<sym>,<sym>,..." groups,
// e.g. "binance:btcusdt,ethusdt". Empty (or only whitespace) means no feeds.
// Venues are matched case-insensitively; each may appear once.
func parseFeeds(s string) ([]feedSpec, error) {
	var specs []feedSpec
	seen := make(map[string]bool)
	for group := range strings.SplitSeq(s, ";") {
		group = strings.TrimSpace(group)
		if group == "" {
			continue
		}
		venue, list, ok := strings.Cut(group, ":")
		venue = strings.ToLower(strings.TrimSpace(venue))
		if !ok || venue == "" {
			return nil, fmt.Errorf("feed group %q: want <venue>:<symbol>[,<symbol>...]", group)
		}
		known := false
		for _, v := range knownVenues {
			known = known || v == venue
		}
		if !known {
			return nil, fmt.Errorf("feed group %q: unknown venue %q (supported: %s)", group, venue, strings.Join(knownVenues, ", "))
		}
		if seen[venue] {
			return nil, fmt.Errorf("venue %q listed twice", venue)
		}
		seen[venue] = true
		var symbols []string
		for sym := range strings.SplitSeq(list, ",") {
			if sym = strings.TrimSpace(sym); sym != "" {
				symbols = append(symbols, sym)
			}
		}
		if len(symbols) == 0 {
			return nil, fmt.Errorf("feed group %q: no symbols", group)
		}
		specs = append(specs, feedSpec{venue: venue, symbols: symbols})
	}
	return specs, nil
}

// parseBinanceStreams parses --binance-streams, a comma-separated list of
// stream kinds.
func parseBinanceStreams(s string) ([]binance.StreamKind, error) {
	var kinds []binance.StreamKind
	for part := range strings.SplitSeq(s, ",") {
		if strings.TrimSpace(part) == "" {
			continue
		}
		k, err := binance.ParseStreamKind(part)
		if err != nil {
			return nil, err
		}
		kinds = append(kinds, k)
	}
	if len(kinds) == 0 {
		return nil, fmt.Errorf("no stream kinds in %q", s)
	}
	return kinds, nil
}

// Binance connection limits. Binance allows 300 new WebSocket connections
// per 5 minutes per IP; the bucket sustains that rate but bursts only 10, so
// a mass reconnect is spread out instead of tripping the venue's ban.
const (
	binanceConnectBurst = 10
	binanceBreakerFails = 5
	binanceBreakerOpen  = 30 * time.Second
)

var binanceConnectRate = ratelimit.Every(300, 5*time.Minute)

// feedRunner is a configured connector ready to run.
type feedRunner interface {
	Run(ctx context.Context, publish func(*pb.Frame)) error
}

// feedOptions are the connector settings taken from flags.
type feedOptions struct {
	binanceURL     string
	binanceStreams []binance.StreamKind
}

// buildFeeds validates specs and returns one runner per venue, each with its
// own per-exchange rate limiter and circuit breaker.
func buildFeeds(specs []feedSpec, opts feedOptions, m *metrics.Metrics, logger *slog.Logger) ([]feedRunner, error) {
	limits, err := ratelimit.NewGroup(binanceConnectRate, binanceConnectBurst)
	if err != nil {
		return nil, err
	}
	var runners []feedRunner
	for _, spec := range specs {
		switch spec.venue {
		case binance.Venue:
			c, err := binance.New(binance.Config{
				Symbols: spec.symbols,
				Streams: opts.binanceStreams,
				BaseURL: opts.binanceURL,
				Backoff: backoff.Policy{},
				Limiter: limits.For(binance.Venue),
				Breaker: binance.NewBreaker(breaker.Config{
					FailureThreshold: binanceBreakerFails,
					OpenTimeout:      binanceBreakerOpen,
				}, m, logger),
				Metrics: m,
				Logger:  logger,
			})
			if err != nil {
				return nil, err
			}
			logger.Info("feed configured", "venue", spec.venue, "streams", strings.Join(c.StreamNames(), ","))
			runners = append(runners, c)
		default:
			return nil, fmt.Errorf("unknown venue %q", spec.venue)
		}
	}
	return runners, nil
}
