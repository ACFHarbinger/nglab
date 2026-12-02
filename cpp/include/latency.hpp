// Nanosecond timestamping (TSC) and the log2 latency histogram published in
// the shared-memory MetricsBlock v1 (docs/adr/0013-polyglot-ipc-contracts.md §3).
//
//   * read_tsc(): raw time-stamp counter (__rdtsc on x86-64; std::chrono
//     steady_clock nanoseconds elsewhere). This is the value stored in
//     `last_write_tsc`; it is only comparable on the same host and boot.
//   * TscClock: converts TSC deltas to nanoseconds after a short calibration
//     against steady_clock, and brackets measured regions with serialising
//     fences. Falls back to steady_clock when the TSC is absent or not
//     invariant (frequency changes with P-states / stops in deep C-states).
//   * LatencyHistogram: 32 cumulative log2 buckets (bucket i counts
//     [2^i, 2^(i+1)) ns; bucket 0 also counts 0 ns; bucket 31 also counts
//     everything >= 2^32 ns) plus the exact maximum. p50/p99 are derived from
//     the buckets.
#pragma once

#include "nglab_pod.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>

#if defined(__x86_64__)
#include <x86intrin.h>
#define NGLAB_HFT_HAVE_RDTSC 1
#else
#define NGLAB_HFT_HAVE_RDTSC 0
#endif

namespace nglab::hft {

// True when read_tsc() reads a hardware time-stamp counter (x86-64 builds).
inline constexpr bool kHasRdtsc = NGLAB_HFT_HAVE_RDTSC != 0;

// Monotonic nanoseconds from std::chrono::steady_clock (CLOCK_MONOTONIC).
inline std::int64_t steady_nanos() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Raw timestamp for MetricsBlockV1::last_write_tsc: __rdtsc() on x86-64,
// steady_clock nanoseconds otherwise.
inline std::int64_t read_tsc() noexcept {
#if NGLAB_HFT_HAVE_RDTSC
    return static_cast<std::int64_t>(__rdtsc());
#else
    return steady_nanos();
#endif
}

// CLOCK_REALTIME in nanoseconds since the Unix epoch (last_write_unix_nanos).
inline std::int64_t realtime_nanos() noexcept {
    timespec ts{};
    ::clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<std::int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
}

// Whether the CPU advertises an invariant TSC (CPUID 0x80000007 EDX bit 8):
// constant rate across P-states and running in deep C-states.
bool cpu_has_invariant_tsc() noexcept;

// Converts TSC ticks to nanoseconds and brackets timed regions.
class TscClock {
public:
    // Busy-waits for `window` comparing the TSC against steady_clock. Uses the
    // TSC only when it is hardware and invariant; otherwise every reading is
    // steady_clock nanoseconds and ns_per_tick() is 1.
    static TscClock calibrate(std::chrono::nanoseconds window = std::chrono::milliseconds(20));

    // A clock that reads steady_clock nanoseconds (no calibration needed).
    static TscClock steady() noexcept { return TscClock(false, 1.0); }

    // Start of a timed region: earlier instructions retire first (lfence).
    std::int64_t begin() const noexcept {
#if NGLAB_HFT_HAVE_RDTSC
        if (hardware_) [[likely]] {
            _mm_lfence();
            const auto t = static_cast<std::int64_t>(__rdtsc());
            _mm_lfence();
            return t;
        }
#endif
        return steady_nanos();
    }

    // End of a timed region: waits for the region (rdtscp), then fences.
    std::int64_t end() const noexcept {
#if NGLAB_HFT_HAVE_RDTSC
        if (hardware_) [[likely]] {
            unsigned aux = 0;
            const auto t = static_cast<std::int64_t>(__rdtscp(&aux));
            _mm_lfence();
            return t;
        }
#endif
        return steady_nanos();
    }

    // Nanoseconds for a begin()/end() tick delta (negative deltas clamp to 0).
    std::uint64_t to_ns(std::int64_t ticks) const noexcept {
        if (ticks <= 0) return 0;
        return static_cast<std::uint64_t>(static_cast<double>(ticks) * ns_per_tick_ + 0.5);
    }

    double ns_per_tick() const noexcept { return ns_per_tick_; }
    bool hardware() const noexcept { return hardware_; }

private:
    TscClock(bool hardware, double ns_per_tick) noexcept
        : hardware_(hardware), ns_per_tick_(ns_per_tick) {}

    bool hardware_;
    double ns_per_tick_;
};

// Cumulative log2 latency histogram matching MetricsBlockV1::latency_hist.
// Single-threaded; record() is a handful of instructions and never allocates.
class alignas(64) LatencyHistogram {
public:
    static constexpr std::size_t kBuckets = pod::kLatencyBuckets;

    void record(std::uint64_t ns) noexcept {
        ++buckets_[pod::latency_bucket(ns)];
        ++count_;
        max_ = ns > max_ ? ns : max_;
    }

    // Nearest-rank percentile, with `ppm` in parts per million (500'000 =
    // p50, 990'000 = p99). Returns the upper bound of the bucket holding rank
    // ceil(count * ppm / 1e6) (2^(i+1) - 1 ns), clamped to the exact maximum.
    // For latencies below 2^32 ns the estimate is never below the exact
    // percentile and at most twice it (log2 resolution); in the open-ended top
    // bucket it is the maximum. Returns 0 when empty.
    std::uint64_t percentile_ppm(std::uint32_t ppm) const noexcept;

    std::uint64_t p50() const noexcept { return percentile_ppm(500'000); }
    std::uint64_t p99() const noexcept { return percentile_ppm(990'000); }

    std::uint64_t count() const noexcept { return count_; }
    std::uint64_t max_ns() const noexcept { return max_; }
    std::uint64_t bucket(std::size_t i) const noexcept { return buckets_[i]; }
    const std::uint64_t* buckets() const noexcept { return buckets_; }

    void reset() noexcept;

private:
    std::uint64_t buckets_[kBuckets]{};
    std::uint64_t count_{0};
    std::uint64_t max_{0};
};

}  // namespace nglab::hft
