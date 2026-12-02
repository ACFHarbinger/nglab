#include "arena.hpp"

#include <cstdlib>
#include <cstring>
#include <utility>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace nglab::hft {

namespace {
constexpr std::size_t kHugePage = std::size_t{2} << 20;  // 2 MiB (x86-64 / arm64 default)
}  // namespace

Arena::Arena(std::size_t bytes, bool try_hugetlb) {
    if (bytes == 0) bytes = kCacheLine;
    size_ = align_up(bytes, kCacheLine);

#if defined(__linux__)
    // Every page is faulted in here (MAP_POPULATE or memset), so the hot path
    // never takes a first-touch fault, which is an allocation in all but name.
#if defined(MAP_HUGETLB)
    if (try_hugetlb) {
        const std::size_t huge_size = align_up(size_, kHugePage);
        void* p = ::mmap(nullptr, huge_size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE | MAP_HUGETLB, -1, 0);
        if (p != MAP_FAILED) {
            base_ = static_cast<std::byte*>(p);
            size_ = huge_size;
            backing_ = ArenaBacking::HugeTlb;
            return;
        }
        // No reserved huge pages (vm.nr_hugepages == 0): fall through.
    }
#else
    (void)try_hugetlb;
#endif
    // Ask for transparent huge pages before faulting the range in, so large
    // pools land on 2 MiB pages when THP is in "madvise" mode.
    void* p = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
        if (size_ >= kHugePage) (void)::madvise(p, size_, MADV_HUGEPAGE);
#endif
        // Pre-fault (equivalent of MAP_POPULATE after the madvise).
        std::memset(p, 0, size_);
        base_ = static_cast<std::byte*>(p);
        backing_ = ArenaBacking::MmapPopulated;
        return;
    }
#else
    (void)try_hugetlb;
#endif
    void* h = std::aligned_alloc(kCacheLine, size_);
    if (h == nullptr) throw std::bad_alloc();
    std::memset(h, 0, size_);
    base_ = static_cast<std::byte*>(h);
    backing_ = ArenaBacking::Heap;
}

Arena::~Arena() { release(); }

Arena::Arena(Arena&& other) noexcept
    : base_(std::exchange(other.base_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      used_(std::exchange(other.used_, 0)),
      backing_(other.backing_) {}

Arena& Arena::operator=(Arena&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, nullptr);
        size_ = std::exchange(other.size_, 0);
        used_ = std::exchange(other.used_, 0);
        backing_ = other.backing_;
    }
    return *this;
}

void Arena::release() noexcept {
    if (base_ == nullptr) return;
#if defined(__linux__)
    if (backing_ != ArenaBacking::Heap) {
        ::munmap(base_, size_);
        base_ = nullptr;
        return;
    }
#endif
    std::free(base_);
    base_ = nullptr;
}

}  // namespace nglab::hft
