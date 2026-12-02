#include "daemon_cli.hpp"

#include "shm_metrics.hpp"

#include <charconv>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#if defined(__linux__)
#include <sched.h>  // CPU_SETSIZE
#endif

namespace nglab::hft {

namespace {

bool parse_u64(std::string_view text, std::uint64_t& out) {
    if (text.empty()) return false;
    for (const char c : text) {
        if (c < '0' || c > '9') return false;  // no sign, space, or hex
    }
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
    return ec == std::errc{} && ptr == text.data() + text.size();
}

ParseResult usage_error(std::string message) {
    ParseResult r;
    r.status = ParseStatus::UsageError;
    r.error = std::move(message);
    return r;
}

}  // namespace

const char* daemon_usage() noexcept {
    return "usage: hft_daemon [--shm=<name>] [--iters=N | --spin] [--cpu=<n>]\n"
           "  --shm=<name>  POSIX shm segment (default /nglab_hft_metrics)\n"
           "  --iters=N     publish N metric snapshots, then exit (default 100)\n"
           "  --spin        busy-spin until SIGTERM/SIGINT\n"
           "  --cpu=<n>     pin the hot-path thread to CPU n\n"
           "  --help, -h    show this help\n";
}

ParseResult parse_daemon_args(int argc, const char* const* argv) {
    ParseResult r;
    bool saw_iters = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i] != nullptr ? argv[i] : "";
        if (arg == "--help" || arg == "-h") {
            r.status = ParseStatus::Help;
            return r;
        }
        if (arg == "--spin") {
            r.options.spin = true;
        } else if (arg.starts_with("--iters=")) {
            if (!parse_u64(arg.substr(8), r.options.iters)) {
                return usage_error("--iters expects a non-negative integer, got '" +
                                   std::string(arg.substr(8)) + "'");
            }
            saw_iters = true;
        } else if (arg.starts_with("--shm=")) {
            const std::string_view name = arg.substr(6);
            if (!valid_shm_name(name)) {
                return usage_error("--shm expects '/name' (1..254 bytes, no other '/'), got '" +
                                   std::string(name) + "'");
            }
            r.options.shm_name = std::string(name);
        } else if (arg.starts_with("--cpu=")) {
            std::uint64_t cpu = 0;
            bool ok = parse_u64(arg.substr(6), cpu);
#if defined(__linux__)
            ok = ok && cpu < CPU_SETSIZE;
#endif
            if (!ok) {
                return usage_error("--cpu expects a CPU index, got '" +
                                   std::string(arg.substr(6)) + "'");
            }
            r.options.cpu = static_cast<int>(cpu);
        } else {
            return usage_error("unknown argument '" + std::string(arg) + "'");
        }
    }
    if (saw_iters && r.options.spin) {
        return usage_error("--iters and --spin are mutually exclusive");
    }
    return r;
}

}  // namespace nglab::hft
