// Package rpc holds JSON-RPC node connections used for crypto balances, nonces,
// and chain state (migrated out of Rust). Concurrent, reconnecting clients land
// here; kept as a typed stub until the connectors are ported.
//
// See moon/roadmaps/crypto_go.md §1.
package rpc

// NodeEndpoint identifies a JSON-RPC node connection.
type NodeEndpoint struct {
	// Name is a human-readable label for the node, used in logs and metrics.
	Name string
	// URL is the JSON-RPC endpoint, a ws:// or https:// URL.
	URL string
}
