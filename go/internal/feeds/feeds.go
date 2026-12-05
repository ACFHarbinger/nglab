// Package feeds fans in market-data streams from many exchange connections.
//
// Each exchange connector runs in its own goroutine (one per WebSocket stream),
// normalizes raw exchange messages into nglab.v1 Protobuf messages (pb.Tick,
// pb.BalanceUpdate, ...), wraps each in a *pb.Frame and hands it to
// Dispatcher.Publish. The Dispatcher is the bounded outbound queue that the
// loopback bridge drains: when it is full it drops the oldest frame and counts
// it, so a slow reader never blocks the hot path. Concrete connectors land
// under internal/feeds/<exchange>/; see moon/roadmaps/crypto_go.md and
// .agent/skills/add-crypto-feed.md.
package feeds
