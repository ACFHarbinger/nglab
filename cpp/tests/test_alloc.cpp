// Proves the "no heap allocation in steady state" rule: replaces the global
// operator new family with counting versions, builds a book, flow, histogram
// and shm writer (allocation allowed), then runs the daemon's hot loop (add /
// cancel / match / submit, latency recording, seqlock publish) and requires
// that not a single allocation happened.
#include "latency.hpp"
#include "order_book.hpp"
#include "shm_metrics.hpp"
#include "synthetic_flow.hpp"
#include "test_util.hpp"

#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <new>
#include <string>
#include <vector>

namespace {
std::atomic<std::uint64_t> g_allocs{0};

void* counted_alloc(std::size_t n, std::size_t align) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) n = 1;
    void* p = nullptr;
    if (align <= alignof(std::max_align_t)) {
        p = std::malloc(n);
    } else {
        p = std::aligned_alloc(align, (n + align - 1) / align * align);
    }
    if (p == nullptr) throw std::bad_alloc();
    return p;
}
}  // namespace

void* operator new(std::size_t n) { return counted_alloc(n, alignof(std::max_align_t)); }
void* operator new[](std::size_t n) { return counted_alloc(n, alignof(std::max_align_t)); }
void* operator new(std::size_t n, std::align_val_t a) {
    return counted_alloc(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return counted_alloc(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

using namespace nglab::hft;

static void test_counter_detects_allocations() {
    // The pointer escapes through a volatile, so the pair cannot be elided.
    static std::vector<int>* volatile escape = nullptr;
    const std::uint64_t before = g_allocs.load();
    escape = new std::vector<int>(16);
    delete escape;
    CHECK(g_allocs.load() >= before + 2);  // the vector object + its buffer
}

static void test_steady_state_hot_loop_does_not_allocate() {
    // Setup phase: every allocation happens here.
    OrderBook book(BookConfig{1u << 14, 1u << 12, false});
    SyntheticFlow flow(book, 2024);
    LatencyHistogram hist;
    const TscClock clock = TscClock::calibrate(std::chrono::milliseconds(1));
    const std::string name = "/nglab_hft_t_" + std::to_string(::getpid()) + "_alloc";
    ShmMetricsWriter writer(name);
    MetricsSnapshot snap;
    std::uint64_t fills = 0;
    auto sink = [&fills](const Fill&) noexcept { ++fills; };

    // Steady state.
    const std::uint64_t before = g_allocs.load();
    for (int batch = 0; batch < 400; ++batch) {
        for (int i = 0; i < 256; ++i) {
            const FlowEvent ev = flow.next();
            const std::int64_t t0 = clock.begin();
            flow.apply(ev);
            hist.record(clock.to_ns(clock.end() - t0));
        }
        // Direct API calls as well (post-only add, IOC, market, cancel, GTC).
        const AddResult a = book.add(Side::Bid, 1, 3, 77);
        (void)book.match(Side::Ask, 1, 1, sink);
        (void)book.cancel(a.handle);
        (void)book.submit(Side::Ask, 1'000'000, 2, 78, sink);
        (void)book.match_market(Side::Bid, 1, sink);
        snap.ticks_processed = flow.events();
        snap.orders_matched = flow.fills();
        snap.set_latency(hist);
        snap.stamp_now();
        writer.publish(snap);
    }
    const std::uint64_t during = g_allocs.load() - before;
    CHECK_EQ(during, std::uint64_t{0});
    CHECK(flow.fills() > 0);
    CHECK(book.check_invariants());
}

int main() {
    RUN_TEST(test_counter_detects_allocations);
    RUN_TEST(test_steady_state_hot_loop_does_not_allocate);
    return nglab::test::finish("hft_alloc_tests");
}
