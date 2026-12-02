#include "shm_metrics.hpp"

#include <fcntl.h>     // O_* constants
#include <sys/mman.h>  // shm_open, shm_unlink, mmap, munmap
#include <sys/stat.h>  // fstat
#include <unistd.h>    // ftruncate, close

#include <cerrno>
#include <new>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace nglab::hft {

namespace {

// std::atomic_ref<const T> only arrives in C++26, so loads from a read-only
// mapping go through a const_cast. An 8-byte (or 4-byte) atomic load never
// writes on the supported targets (x86-64 MOV, AArch64 LDAR/LDR).
template <typename T>
T load(const T& word, std::memory_order order) noexcept {
    return std::atomic_ref<T>(const_cast<T&>(word)).load(order);
}

template <typename T>
void store(T& word, T value, std::memory_order order) noexcept {
    std::atomic_ref<T>(word).store(value, order);
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

// Payload stores, in offset order. Relaxed: ordering comes from the seqlock.
void store_payload(MetricsBlockV1& b, const MetricsSnapshot& s) noexcept {
    constexpr auto r = std::memory_order_relaxed;
    store(b.ticks_processed, s.ticks_processed, r);
    store(b.orders_matched, s.orders_matched, r);
    store(b.p50_latency_ns, s.p50_latency_ns, r);
    store(b.p99_latency_ns, s.p99_latency_ns, r);
    store(b.max_latency_ns, s.max_latency_ns, r);
    store(b.last_write_tsc, s.last_write_tsc, r);
    store(b.last_write_unix_nanos, s.last_write_unix_nanos, r);
    store(b.best_bid, s.best_bid, r);
    store(b.best_ask, s.best_ask, r);
    for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) {
        store(b.latency_hist[i], s.latency_hist[i], r);
    }
}

void load_payload(const MetricsBlockV1& b, MetricsSnapshot& s) noexcept {
    constexpr auto r = std::memory_order_relaxed;
    s.ticks_processed = load(b.ticks_processed, r);
    s.orders_matched = load(b.orders_matched, r);
    s.p50_latency_ns = load(b.p50_latency_ns, r);
    s.p99_latency_ns = load(b.p99_latency_ns, r);
    s.max_latency_ns = load(b.max_latency_ns, r);
    s.last_write_tsc = load(b.last_write_tsc, r);
    s.last_write_unix_nanos = load(b.last_write_unix_nanos, r);
    s.best_bid = load(b.best_bid, r);
    s.best_ask = load(b.best_ask, r);
    for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) {
        s.latency_hist[i] = load(b.latency_hist[i], r);
    }
}

[[noreturn]] void throw_errno(int err, const std::string& what) {
    throw std::system_error(err, std::generic_category(), what);
}

}  // namespace

void MetricsSnapshot::set_latency(const LatencyHistogram& h) noexcept {
    for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) latency_hist[i] = h.bucket(i);
    p50_latency_ns = h.p50();
    p99_latency_ns = h.p99();
    max_latency_ns = h.max_ns();
}

void MetricsSnapshot::stamp_now() noexcept {
    last_write_tsc = read_tsc();
    last_write_unix_nanos = realtime_nanos();
}

void init_block(MetricsBlockV1& b) noexcept {
    constexpr auto r = std::memory_order_relaxed;
    store(b.layout_version, pod::kMetricsLayoutVersion, r);
    store(b.block_size, static_cast<std::uint32_t>(kMetricsBlockSize), r);
    store(b.seq, std::uint64_t{0}, r);
    store_payload(b, MetricsSnapshot{});
    for (auto& byte : b.reserved) byte = 0;
    // Publishing magic last (release) makes the header and the zero payload
    // visible to any reader that acquire-loads a non-zero magic.
    store(b.magic, pod::kMetricsMagic, std::memory_order_release);
}

void seqlock_publish(MetricsBlockV1& b, const MetricsSnapshot& snap) noexcept {
    const std::uint64_t s = load(b.seq, std::memory_order_relaxed);  // even
    store(b.seq, s + 1, std::memory_order_relaxed);                  // odd: writing
    std::atomic_thread_fence(std::memory_order_release);
    store_payload(b, snap);
    store(b.seq, s + 2, std::memory_order_release);  // even: stable
}

HeaderStatus validate_header(const MetricsBlockV1& b) noexcept {
    const std::uint64_t magic = load(b.magic, std::memory_order_acquire);
    if (magic == 0) return HeaderStatus::NotReady;
    if (magic != pod::kMetricsMagic) return HeaderStatus::Incompatible;
    if (load(b.layout_version, std::memory_order_relaxed) != pod::kMetricsLayoutVersion ||
        load(b.block_size, std::memory_order_relaxed) != kMetricsBlockSize) {
        return HeaderStatus::Incompatible;
    }
    return HeaderStatus::Ok;
}

bool seqlock_read(const MetricsBlockV1& b, MetricsSnapshot& out, std::uint64_t* seq_out,
                  int max_spins) noexcept {
    if (max_spins < 1) max_spins = 1;
    MetricsSnapshot tmp;
    for (int attempt = 0; attempt < max_spins; ++attempt) {
        const std::uint64_t s1 = load(b.seq, std::memory_order_acquire);
        if ((s1 & 1u) == 0) {
            load_payload(b, tmp);
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = load(b.seq, std::memory_order_relaxed);
            if (s1 == s2) {
                out = tmp;
                if (seq_out != nullptr) *seq_out = s1;
                return true;
            }
        }
        cpu_relax();
    }
    return false;
}

bool valid_shm_name(std::string_view name) noexcept {
    if (name.size() < 2 || name.size() > 255 || name.front() != '/') return false;
    for (std::size_t i = 1; i < name.size(); ++i) {
        if (name[i] == '/' || name[i] == '\0') return false;
    }
    return true;
}

// ---------------------------------------------------------------------------

ShmMetricsWriter::ShmMetricsWriter(std::string name) : name_(std::move(name)) {
    if (!valid_shm_name(name_)) {
        throw std::invalid_argument("invalid POSIX shm name '" + name_ + "'");
    }
    // Step 1: discard a segment left behind by a crashed writer, then create
    // exclusively so two live writers can never share a block.
    if (::shm_unlink(name_.c_str()) != 0 && errno != ENOENT) {
        throw_errno(errno, "shm_unlink(" + name_ + ")");
    }
    fd_ = ::shm_open(name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd_ < 0) throw_errno(errno, "shm_open(" + name_ + ")");

    auto fail = [this](const char* what) {
        const int err = errno;
        ::close(fd_);
        ::shm_unlink(name_.c_str());
        throw_errno(err, std::string(what) + "(" + name_ + ")");
    };
    if (::ftruncate(fd_, static_cast<off_t>(kMetricsBlockSize)) != 0) fail("ftruncate");
    void* p = ::mmap(nullptr, kMetricsBlockSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) fail("mmap");

    // Step 2. mmap returns page-aligned memory, which satisfies alignas(64).
    block_ = ::new (p) MetricsBlockV1;
    init_block(*block_);
}

ShmMetricsWriter::~ShmMetricsWriter() {
    // Step 4: munmap, close, then unlink.
    ::munmap(block_, kMetricsBlockSize);
    ::close(fd_);
    ::shm_unlink(name_.c_str());
}

// ---------------------------------------------------------------------------

ShmMetricsReader::ShmMetricsReader(ShmMetricsReader&& other) noexcept
    : block_(std::exchange(other.block_, nullptr)) {}

ShmMetricsReader& ShmMetricsReader::operator=(ShmMetricsReader&& other) noexcept {
    if (this != &other) {
        detach();
        block_ = std::exchange(other.block_, nullptr);
    }
    return *this;
}

void ShmMetricsReader::detach() noexcept {
    if (block_ != nullptr) {
        ::munmap(const_cast<MetricsBlockV1*>(block_), kMetricsBlockSize);
        block_ = nullptr;
    }
}

AttachStatus ShmMetricsReader::attach(const std::string& name) noexcept {
    detach();
    if (!valid_shm_name(name)) return AttachStatus::Error;
    const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return errno == ENOENT ? AttachStatus::NotFound : AttachStatus::Error;
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return AttachStatus::Error;
    }
    if (st.st_size < static_cast<off_t>(kMetricsBlockSize)) {
        ::close(fd);  // writer is between shm_open and ftruncate
        return AttachStatus::NotReady;
    }
    void* p = ::mmap(nullptr, kMetricsBlockSize, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);  // the mapping keeps the segment alive
    if (p == MAP_FAILED) return AttachStatus::Error;
    const auto* block = static_cast<const MetricsBlockV1*>(p);
    switch (validate_header(*block)) {
        case HeaderStatus::Ok:
            block_ = block;
            return AttachStatus::Ok;
        case HeaderStatus::NotReady:
            ::munmap(p, kMetricsBlockSize);
            return AttachStatus::NotReady;
        case HeaderStatus::Incompatible:
            break;
    }
    ::munmap(p, kMetricsBlockSize);
    return AttachStatus::Incompatible;
}

}  // namespace nglab::hft
