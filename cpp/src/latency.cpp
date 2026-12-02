#include "latency.hpp"

#if NGLAB_HFT_HAVE_RDTSC
#include <cpuid.h>
#endif

namespace nglab::hft {

bool cpu_has_invariant_tsc() noexcept {
#if NGLAB_HFT_HAVE_RDTSC
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0x8000'0000u, nullptr) < 0x8000'0007u) return false;
    if (__get_cpuid(0x8000'0007u, &a, &b, &c, &d) == 0) return false;
    return (d & (1u << 8)) != 0;
#else
    return false;
#endif
}

TscClock TscClock::calibrate(std::chrono::nanoseconds window) {
    if (!kHasRdtsc || !cpu_has_invariant_tsc()) return steady();
    if (window.count() <= 0) window = std::chrono::milliseconds(1);
    const TscClock hw(true, 1.0);
    const std::int64_t s0 = steady_nanos();
    const std::int64_t t0 = hw.begin();
    std::int64_t s1 = s0;
    while (s1 - s0 < window.count()) s1 = steady_nanos();
    const std::int64_t t1 = hw.end();
    const std::int64_t ticks = t1 - t0;
    if (ticks <= 0) return steady();
    return TscClock(true, static_cast<double>(s1 - s0) / static_cast<double>(ticks));
}

std::uint64_t LatencyHistogram::percentile_ppm(std::uint32_t ppm) const noexcept {
    if (count_ == 0) return 0;
    constexpr std::uint64_t kMillion = 1'000'000;
    if (ppm > kMillion) ppm = static_cast<std::uint32_t>(kMillion);
    // rank = ceil(count * ppm / 1e6), computed without 128-bit overflow.
    std::uint64_t rank = (count_ / kMillion) * ppm +
                         ((count_ % kMillion) * ppm + kMillion - 1) / kMillion;
    if (rank == 0) rank = 1;
    std::uint64_t cumulative = 0;
    for (std::size_t i = 0; i < kBuckets; ++i) {
        cumulative += buckets_[i];
        if (cumulative >= rank) {
            if (i == kBuckets - 1) return max_;  // open-ended top bucket
            const std::uint64_t upper = (std::uint64_t{2} << i) - 1;
            return upper < max_ ? upper : max_;
        }
    }
    return max_;
}

void LatencyHistogram::reset() noexcept {
    for (auto& b : buckets_) b = 0;
    count_ = 0;
    max_ = 0;
}

}  // namespace nglab::hft
