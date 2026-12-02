// hft_bench: self-contained micro-benchmark of the DOD matcher (no external
// dependencies). Times individual book operations with the serialised TSC
// (TscClock::begin/end) and reports exact nearest-rank percentiles per op.
//
//   hft_bench [--iters=N] [--quick] [--depth=D] [--per-level=K] [--cpu=N]
//             [--gate-p50-ns=X] [--gate-p99-ns=Y]
//
// Book shape: D price levels per side around a fixed mid, K orders of 10 lots
// each. Each phase keeps that shape stable with an untimed compensating
// operation, so every sample sees the same book:
//   add     post-only add at an existing (or, ~20% of the time, a new deep)
//           bid level; untimed cancel afterwards.
//   match   IOC buy for 10 lots at the best ask (fills exactly the head
//           order); untimed re-add of that order.
//   cancel  cancel of a random resting order; untimed re-add at its price.
// Numbers include the timer's own overhead, which is reported separately.
// --gate-p50-ns / --gate-p99-ns turn the run into a regression gate: exit 1
// if any operation's p50 / p99 exceeds the threshold.
#include "latency.hpp"
#include "order_book.hpp"
#include "synthetic_flow.hpp"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

using namespace nglab::hft;

namespace {

struct Options {
    std::uint64_t iters = 1'000'000;
    std::uint32_t depth = 32;
    std::uint32_t per_level = 8;
    int cpu = -1;
    std::uint64_t gate_p50 = 0;  // 0 = no gate
    std::uint64_t gate_p99 = 0;
};

struct Stats {
    const char* name;
    std::uint64_t n, p50, p90, p99, p999, max;
};

constexpr std::int64_t kMid = 100'000;
constexpr std::int64_t kQty = 10;

bool parse_u64(std::string_view s, std::uint64_t& out) {
    if (s.empty()) return false;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
    return ec == std::errc{} && p == s.data() + s.size();
}

bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        std::uint64_t v = 0;
        if (a == "--quick") {
            o.iters = 20'000;
        } else if (a.starts_with("--iters=") && parse_u64(a.substr(8), v) && v > 0) {
            o.iters = v;
        } else if (a.starts_with("--depth=") && parse_u64(a.substr(8), v) && v > 0 && v < 100'000) {
            o.depth = static_cast<std::uint32_t>(v);
        } else if (a.starts_with("--per-level=") && parse_u64(a.substr(12), v) && v > 0 &&
                   v < 10'000) {
            o.per_level = static_cast<std::uint32_t>(v);
        } else if (a.starts_with("--cpu=") && parse_u64(a.substr(6), v) && v < 1024) {
            o.cpu = static_cast<int>(v);
        } else if (a.starts_with("--gate-p50-ns=") && parse_u64(a.substr(14), v)) {
            o.gate_p50 = v;
        } else if (a.starts_with("--gate-p99-ns=") && parse_u64(a.substr(14), v)) {
            o.gate_p99 = v;
        } else {
            std::fprintf(stderr,
                         "usage: hft_bench [--iters=N] [--quick] [--depth=D] [--per-level=K] "
                         "[--cpu=N] [--gate-p50-ns=X] [--gate-p99-ns=Y]\n");
            return false;
        }
    }
    return true;
}

Stats summarize(const char* name, std::vector<std::uint64_t>& ns) {
    std::sort(ns.begin(), ns.end());
    const std::uint64_t n = ns.size();
    auto at = [&](std::uint64_t ppm) {
        const std::uint64_t rank = std::max<std::uint64_t>(1, (n * ppm + 999'999) / 1'000'000);
        return ns[rank - 1];
    };
    return Stats{name, n, at(500'000), at(900'000), at(990'000), at(999'000), ns.back()};
}

// Seeds D levels per side with K orders each; records handles if asked.
void seed(OrderBook& book, const Options& o, std::vector<OrderHandle>* handles,
          std::vector<std::pair<Side, std::int64_t>>* where) {
    std::uint64_t id = 1;
    for (std::uint32_t d = 1; d <= o.depth; ++d) {
        for (std::uint32_t k = 0; k < o.per_level; ++k) {
            for (const Side s : {Side::Bid, Side::Ask}) {
                const std::int64_t px = s == Side::Bid ? kMid - d : kMid + d;
                const AddResult r = book.add(s, px, kQty, id++);
                if (handles != nullptr) {
                    handles->push_back(r.handle);
                    where->emplace_back(s, px);
                }
            }
        }
    }
}

BookConfig config_for(const Options& o) {
    const std::uint64_t orders = 2ull * o.depth * o.per_level + 1024;
    return BookConfig{static_cast<std::uint32_t>(orders), 2 * o.depth + 1024, false};
}

volatile std::int64_t g_sink;  // keeps results observable

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse_args(argc, argv, o)) return 2;
#if defined(__linux__)
    if (o.cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(static_cast<std::size_t>(o.cpu), &set);
        if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
            std::perror("hft_bench: sched_setaffinity");
            return 1;
        }
    }
#endif
    const TscClock clock = TscClock::calibrate(std::chrono::milliseconds(50));
    std::vector<std::int64_t> ticks;
    ticks.reserve(o.iters);
    std::vector<std::uint64_t> ns;
    ns.reserve(o.iters);
    XorShift64 rng(42);
    const std::uint64_t warmup = std::min<std::uint64_t>(o.iters / 10 + 1, 100'000);
    auto finish_phase = [&](const char* name) {
        ns.clear();
        for (const std::int64_t t : ticks) ns.push_back(clock.to_ns(t));
        ticks.clear();
        return summarize(name, ns);
    };

    // Timer overhead: an empty begin()/end() pair.
    for (std::uint64_t i = 0; i < o.iters; ++i) {
        const std::int64_t t0 = clock.begin();
        ticks.push_back(clock.end() - t0);
    }
    const Stats overhead = finish_phase("timer");

    std::vector<Stats> results;

    {  // add
        OrderBook book(config_for(o));
        seed(book, o, nullptr, nullptr);
        for (std::uint64_t i = 0; i < warmup + o.iters; ++i) {
            // ~80% existing levels (1..D), ~20% new deeper levels (D+1..1.25D+1).
            const std::uint32_t span = o.depth + o.depth / 4 + 1;
            const std::int64_t px = kMid - 1 - static_cast<std::int64_t>(rng.below(span));
            const std::int64_t t0 = clock.begin();
            const AddResult r = book.add(Side::Bid, px, kQty, i);
            const std::int64_t t1 = clock.end();
            book.cancel(r.handle);
            if (i >= warmup) ticks.push_back(t1 - t0);
        }
        results.push_back(finish_phase("add"));
    }
    {  // match
        OrderBook book(config_for(o));
        seed(book, o, nullptr, nullptr);
        std::int64_t filled_total = 0;
        for (std::uint64_t i = 0; i < warmup + o.iters; ++i) {
            std::int64_t best = 0;
            book.best_ask(best);
            const std::int64_t t0 = clock.begin();
            const std::int64_t filled = book.match(Side::Bid, best, kQty);
            const std::int64_t t1 = clock.end();
            filled_total += filled;
            book.add(Side::Ask, best, kQty, i);
            if (i >= warmup) ticks.push_back(t1 - t0);
        }
        g_sink = filled_total;
        results.push_back(finish_phase("match"));
    }
    {  // cancel
        OrderBook book(config_for(o));
        std::vector<OrderHandle> handles;
        std::vector<std::pair<Side, std::int64_t>> where;
        seed(book, o, &handles, &where);
        std::int64_t ok = 0;
        for (std::uint64_t i = 0; i < warmup + o.iters; ++i) {
            const std::uint32_t j = rng.below(static_cast<std::uint32_t>(handles.size()));
            const std::int64_t t0 = clock.begin();
            const bool done = book.cancel(handles[j]);
            const std::int64_t t1 = clock.end();
            ok += done ? 1 : 0;
            handles[j] = book.add(where[j].first, where[j].second, kQty, i).handle;
            if (i >= warmup) ticks.push_back(t1 - t0);
        }
        g_sink = ok;
        results.push_back(finish_phase("cancel"));
    }

    std::printf("hft_bench: clock=%s (%.4f ns/tick), samples/op=%llu, book=%u levels/side x %u "
                "orders, timer overhead p50=%lluns p99=%lluns\n",
                clock.hardware() ? "TSC" : "steady_clock", clock.ns_per_tick(),
                static_cast<unsigned long long>(o.iters), o.depth, o.per_level,
                static_cast<unsigned long long>(overhead.p50),
                static_cast<unsigned long long>(overhead.p99));
    std::printf("%-8s %10s %8s %8s %8s %8s %10s  (ns)\n", "op", "samples", "p50", "p90", "p99",
                "p99.9", "max");
    bool gate_failed = false;
    for (const Stats& s : results) {
        std::printf("%-8s %10llu %8llu %8llu %8llu %8llu %10llu\n", s.name,
                    static_cast<unsigned long long>(s.n), static_cast<unsigned long long>(s.p50),
                    static_cast<unsigned long long>(s.p90), static_cast<unsigned long long>(s.p99),
                    static_cast<unsigned long long>(s.p999),
                    static_cast<unsigned long long>(s.max));
    }
    std::fflush(stdout);
    for (const Stats& s : results) {
        if (o.gate_p50 != 0 && s.p50 > o.gate_p50) {
            std::fprintf(stderr, "hft_bench: GATE FAILED: %s p50 %lluns > %lluns\n", s.name,
                         static_cast<unsigned long long>(s.p50),
                         static_cast<unsigned long long>(o.gate_p50));
            gate_failed = true;
        }
        if (o.gate_p99 != 0 && s.p99 > o.gate_p99) {
            std::fprintf(stderr, "hft_bench: GATE FAILED: %s p99 %lluns > %lluns\n", s.name,
                         static_cast<unsigned long long>(s.p99),
                         static_cast<unsigned long long>(o.gate_p99));
            gate_failed = true;
        }
    }
    return gate_failed ? 1 : 0;
}
