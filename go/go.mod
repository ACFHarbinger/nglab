// NGLab Crypto Daemon (Tier 2 / Warm Path).
//
// All crypto market-data, exchange-connection, and concurrent trading logic
// lives here (migrated out of Rust). Cross-boundary types are generated from
// proto/ into internal/pb (google.golang.org/protobuf runtime; regenerate with
// `just schema::gen`). Add exchange SDKs as connectors land.
module github.com/ACFHarbinger/nglab/go

go 1.26

require google.golang.org/protobuf v1.36.12
