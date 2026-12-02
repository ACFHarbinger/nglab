// Command line of hft_daemon (docs/adr/0013-polyglot-ipc-contracts.md §3,
// "Daemon CLI"):
//
//   hft_daemon [--shm=<name>] [--iters=N | --spin] [--cpu=<n>]
//
//   --shm=<name>  POSIX shm segment name (default /nglab_hft_metrics)
//   --iters=N     publish N snapshots, then exit 0 (default, N = 100)
//   --spin        busy-spin until SIGTERM/SIGINT, then exit 0
//   --cpu=<n>     pin the hot-path thread to CPU n (additive to the ADR CLI)
//   --help, -h    print usage and exit 0
//
// --iters and --spin together, an unknown flag, or a malformed value is a
// usage error: exit status 2. Separated from main() so it is unit-testable.
#pragma once

#include "nglab_pod.hpp"

#include <cstdint>
#include <string>

namespace nglab::hft {

// Parsed daemon options.
struct DaemonOptions {
    std::string shm_name{pod::kMetricsShmDefaultName};
    std::uint64_t iters{100};
    bool spin{false};
    int cpu{-1};  // >= 0: pin to this CPU
};

enum class ParseStatus : std::uint8_t { Ok, Help, UsageError };

struct ParseResult {
    ParseStatus status{ParseStatus::Ok};
    DaemonOptions options;
    std::string error;  // set for UsageError
};

// Parses argv[1..argc). Never exits or prints.
ParseResult parse_daemon_args(int argc, const char* const* argv);

// Usage text (static storage).
const char* daemon_usage() noexcept;

}  // namespace nglab::hft
