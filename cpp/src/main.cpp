// hft_daemon: NGLab HFT Native Loop (Tier 1 / Hot Path).
//
// A native daemon that runs the Data-Oriented-Design matcher on a busy loop
// and publishes telemetry (MetricsBlock v1) into POSIX shared memory for the
// Rust hub to read zero-copy. No sockets of any kind. The wire contract (CLI,
// exit codes, segment lifecycle) is docs/adr/0013-polyglot-ipc-contracts.md §3:
//
//   hft_daemon [--shm=<name>] [--iters=N | --spin] [--cpu=<n>]
//
// Exit status: 0 after --iters snapshots or on SIGTERM/SIGINT (segment
// unmapped and unlinked); 1 if the segment cannot be created or mapped (or the
// requested CPU pinning fails); 2 on a usage error. Logs go to stderr.
//
// Until an order-entry channel exists, the matcher is driven by the
// deterministic SyntheticFlow generator; each book operation is timed with the
// TSC and recorded in the latency histogram that is published.
#include "daemon_cli.hpp"
#include "latency.hpp"
#include "order_book.hpp"
#include "shm_metrics.hpp"
#include "synthetic_flow.hpp"

#include <signal.h>

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

using namespace nglab::hft;

volatile std::sig_atomic_t g_stop = 0;

void on_stop_signal(int) { g_stop = 1; }

void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGTERM, &sa, nullptr);
    ::sigaction(SIGINT, &sa, nullptr);
}

bool pin_to_cpu(int cpu) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(static_cast<std::size_t>(cpu), &set);
    return ::sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

// Book operations per published snapshot.
constexpr int kEventsPerSnapshot = 256;

}  // namespace

int main(int argc, char** argv) {
    install_signal_handlers();

    const ParseResult parsed = parse_daemon_args(argc, argv);
    if (parsed.status == ParseStatus::Help) {
        std::fputs(daemon_usage(), stdout);
        return 0;
    }
    if (parsed.status == ParseStatus::UsageError) {
        std::fprintf(stderr, "hft_daemon: %s\n%s", parsed.error.c_str(), daemon_usage());
        return 2;
    }
    const DaemonOptions& opt = parsed.options;

    if (opt.cpu >= 0 && !pin_to_cpu(opt.cpu)) {
        std::perror("hft_daemon: sched_setaffinity");
        return 1;
    }

    // Everything the hot loop touches is reserved (and pre-faulted) here.
    const TscClock clock = TscClock::calibrate(std::chrono::milliseconds(10));
    std::unique_ptr<OrderBook> book;
    try {
        book = std::make_unique<OrderBook>(BookConfig{});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hft_daemon: cannot reserve the order book: %s\n", e.what());
        return 1;
    }
    SyntheticFlow flow(*book);
    LatencyHistogram hist;
    MetricsSnapshot snap;

    if (g_stop != 0) return 0;  // signalled before the segment existed

    std::unique_ptr<ShmMetricsWriter> writer;
    try {
        writer = std::make_unique<ShmMetricsWriter>(opt.shm_name);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hft_daemon: cannot create shm segment: %s\n", e.what());
        return 1;
    }

    std::fprintf(stderr, "hft_daemon: publishing MetricsBlock v1 to '%s' (%s, %s clock)\n",
                 opt.shm_name.c_str(), opt.spin ? "spin" : "bounded",
                 clock.hardware() ? "TSC" : "steady_clock");

    std::uint64_t published = 0;
    while ((opt.spin || published < opt.iters) && g_stop == 0) {
        for (int i = 0; i < kEventsPerSnapshot; ++i) {
            const FlowEvent ev = flow.next();
            const std::int64_t t0 = clock.begin();
            flow.apply(ev);
            const std::int64_t t1 = clock.end();
            hist.record(clock.to_ns(t1 - t0));
        }
        snap.ticks_processed = flow.events();
        snap.orders_matched = flow.fills();
        snap.set_latency(hist);
        std::int64_t px = 0;
        snap.best_bid = book->best_bid(px) ? static_cast<double>(px) * SyntheticFlow::kTickSize : 0.0;
        snap.best_ask = book->best_ask(px) ? static_cast<double>(px) * SyntheticFlow::kTickSize : 0.0;
        snap.stamp_now();
        writer->publish(snap);
        ++published;
    }

    std::fprintf(stderr,
                 "hft_daemon: %llu snapshots, %llu events, %llu fills, p50=%lluns p99=%lluns "
                 "max=%lluns%s\n",
                 static_cast<unsigned long long>(published),
                 static_cast<unsigned long long>(flow.events()),
                 static_cast<unsigned long long>(flow.fills()),
                 static_cast<unsigned long long>(hist.p50()),
                 static_cast<unsigned long long>(hist.p99()),
                 static_cast<unsigned long long>(hist.max_ns()),
                 g_stop != 0 ? " (signalled)" : "");
    writer.reset();  // munmap, close, shm_unlink
    return 0;
}
