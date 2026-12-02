// Pre-allocated, pre-faulted memory arena for the HFT Native Loop (Tier 1).
//
// The matcher reserves every array it will ever touch in ONE contiguous
// region at construction time, so the steady-state hot path performs no heap
// allocation and takes no first-touch page faults:
//   * Linux: anonymous mmap whose pages are all faulted in up front,
//     optionally backed by explicit huge pages (MAP_HUGETLB + MAP_POPULATE,
//     needs vm.nr_hugepages), otherwise advised for transparent huge pages
//     (madvise(MADV_HUGEPAGE)) to cut TLB misses on large pools.
//   * Elsewhere: std::aligned_alloc + memset as a portable fallback.
// Every carve() is 64-byte (cache-line) aligned. See cpp/README.md for the
// huge-page and mlock guidance.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>

namespace nglab::hft {

inline constexpr std::size_t kCacheLine = 64;

// Rounds `n` up to a multiple of `align` (a power of two).
constexpr std::size_t align_up(std::size_t n, std::size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// How the arena's pages were obtained (reported for diagnostics).
enum class ArenaBacking : std::uint8_t {
    HugeTlb,        // explicit huge pages (MAP_HUGETLB)
    MmapPopulated,  // regular pages, pre-faulted, THP advised
    Heap,           // std::aligned_alloc fallback
};

// A fixed-size, zero-initialised, 64-byte-aligned region handed out by a bump
// pointer. Move-only. Never grows: running past the reserved size is a
// programming error and throws std::bad_alloc from carve() (construction time
// only; the hot path never calls carve()).
class Arena {
public:
    Arena() noexcept = default;

    // Reserves `bytes` (rounded up to a cache line). With `try_hugetlb`, tries
    // explicit huge pages first and silently falls back to regular pages.
    // Throws std::bad_alloc when no backing can be obtained.
    explicit Arena(std::size_t bytes, bool try_hugetlb = false);
    ~Arena();

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    Arena(Arena&& other) noexcept;
    Arena& operator=(Arena&& other) noexcept;

    // Hands out a zeroed, cache-line-aligned array of `count` objects of an
    // implicit-lifetime type (trivially default constructible + destructible).
    template <typename T>
    T* carve(std::size_t count) {
        static_assert(std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T>,
                      "arena arrays hold implicit-lifetime (trivial) types only");
        static_assert(alignof(T) <= kCacheLine);
        if (count > (SIZE_MAX - kCacheLine) / sizeof(T)) throw std::bad_alloc();
        const std::size_t bytes = align_up(count * sizeof(T), kCacheLine);
        if (bytes > size_ - used_) throw std::bad_alloc();
        T* p = reinterpret_cast<T*>(base_ + used_);
        used_ += bytes;
        std::uninitialized_value_construct_n(p, count);  // starts lifetimes; zero-fills
        return p;
    }

    std::size_t size() const noexcept { return size_; }
    std::size_t used() const noexcept { return used_; }
    ArenaBacking backing() const noexcept { return backing_; }

private:
    void release() noexcept;

    std::byte* base_{nullptr};
    std::size_t size_{0};
    std::size_t used_{0};
    ArenaBacking backing_{ArenaBacking::Heap};
};

}  // namespace nglab::hft
