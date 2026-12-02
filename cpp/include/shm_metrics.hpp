// Shared-memory metrics bridge (C++ single writer -> Rust readers):
// MetricsBlock v1, exactly as specified in docs/adr/0013-polyglot-ipc-contracts.md §3.
//
// IPC rule (moon/roadmaps/hft_cpp.md §2, .agent/AGENTS.md): the HFT daemon is
// the SINGLE WRITER of a POSIX shared-memory segment (shm_open + mmap, 384
// bytes, default "/nglab_hft_metrics"); the Rust hub maps it read-only. RAM
// only: no sockets of any kind.
//
// The byte layout is nglab::pod::MetricsBlockV1 (cpp/include/nglab_pod.hpp,
// owned by the schema contract). This header re-checks every field against
// the ADR table, implements the writer lifecycle and seqlock publish, and
// provides a reference reader (header validation + seqlock snapshot) used by
// the tests and mirrored by the Rust reader.
//
// Every payload word is accessed through std::atomic_ref (8-byte, lock-free),
// never with memcpy: a plain copy would be a data race in the C++ and Rust
// memory models even though it works on x86-64 in practice.
#pragma once

#include "latency.hpp"
#include "nglab_pod.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>

namespace nglab::hft {

using pod::MetricsBlockV1;

inline constexpr std::size_t kMetricsBlockSize = 384;
inline constexpr std::string_view kDefaultMetricsShmName = pod::kMetricsShmDefaultName;

// ---------------------------------------------------------------------------
// Layout guards: ADR-0013 §3 table (type, offset, size and alignment of
// EVERY field; each field's offset is a multiple of its alignment).
// ---------------------------------------------------------------------------
static_assert(std::is_trivially_copyable_v<MetricsBlockV1> &&
              std::is_standard_layout_v<MetricsBlockV1>);
static_assert(sizeof(MetricsBlockV1) == kMetricsBlockSize, "block_size = 384 (6 cache lines)");
static_assert(alignof(MetricsBlockV1) == 64, "block is 64-byte aligned");
static_assert(pod::kMetricsMagic == 0x5446'4842'414C'474EULL, "ASCII \"NGLABHFT\" (LE)");
static_assert(pod::kMetricsLayoutVersion == 1);
static_assert(pod::kLatencyBuckets == 32);

#define NGLAB_METRICS_FIELD(field, type, offset, size, align)                              \
    static_assert(std::is_same_v<decltype(MetricsBlockV1::field), type>,                   \
                  "MetricsBlockV1::" #field " has the ADR-0013 type");                     \
    static_assert(offsetof(MetricsBlockV1, field) == (offset),                             \
                  "MetricsBlockV1::" #field " is at its ADR-0013 offset");                 \
    static_assert(sizeof(MetricsBlockV1::field) == (size),                                 \
                  "MetricsBlockV1::" #field " has its ADR-0013 size");                     \
    static_assert(alignof(std::remove_all_extents_t<decltype(MetricsBlockV1::field)>) ==   \
                      (align),                                                             \
                  "MetricsBlockV1::" #field " has its natural alignment");                 \
    static_assert((offset) % (align) == 0,                                                 \
                  "MetricsBlockV1::" #field " is naturally aligned within the block")

//                  field                  type               offset size align
NGLAB_METRICS_FIELD(magic,                 std::uint64_t,      0,    8,   8);
NGLAB_METRICS_FIELD(layout_version,        std::uint32_t,      8,    4,   4);
NGLAB_METRICS_FIELD(block_size,            std::uint32_t,     12,    4,   4);
NGLAB_METRICS_FIELD(seq,                   std::uint64_t,     16,    8,   8);
NGLAB_METRICS_FIELD(ticks_processed,       std::uint64_t,     24,    8,   8);
NGLAB_METRICS_FIELD(orders_matched,        std::uint64_t,     32,    8,   8);
NGLAB_METRICS_FIELD(p50_latency_ns,        std::uint64_t,     40,    8,   8);
NGLAB_METRICS_FIELD(p99_latency_ns,        std::uint64_t,     48,    8,   8);
NGLAB_METRICS_FIELD(max_latency_ns,        std::uint64_t,     56,    8,   8);
NGLAB_METRICS_FIELD(last_write_tsc,        std::int64_t,      64,    8,   8);
NGLAB_METRICS_FIELD(last_write_unix_nanos, std::int64_t,      72,    8,   8);
NGLAB_METRICS_FIELD(best_bid,              double,            80,    8,   8);
NGLAB_METRICS_FIELD(best_ask,              double,            88,    8,   8);
NGLAB_METRICS_FIELD(latency_hist,          std::uint64_t[32], 96,  256,   8);
NGLAB_METRICS_FIELD(reserved,              std::uint8_t[32], 352,   32,   1);

#undef NGLAB_METRICS_FIELD

static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free &&
              std::atomic_ref<std::int64_t>::is_always_lock_free &&
              std::atomic_ref<double>::is_always_lock_free,
              "payload words must be lock-free 8-byte atomics to live in shared memory");

// ---------------------------------------------------------------------------
// Payload snapshot (process-local copy of words 24..352).
// ---------------------------------------------------------------------------
struct MetricsSnapshot {
    std::uint64_t ticks_processed{0};
    std::uint64_t orders_matched{0};
    std::uint64_t p50_latency_ns{0};
    std::uint64_t p99_latency_ns{0};
    std::uint64_t max_latency_ns{0};
    std::int64_t last_write_tsc{0};
    std::int64_t last_write_unix_nanos{0};
    double best_bid{0.0};  // 0.0 when the bid side is empty
    double best_ask{0.0};  // 0.0 when the ask side is empty
    std::uint64_t latency_hist[pod::kLatencyBuckets]{};

    // Copies the cumulative buckets, p50, p99 and max from `h`.
    void set_latency(const LatencyHistogram& h) noexcept;

    // Sets last_write_tsc = read_tsc() and last_write_unix_nanos = CLOCK_REALTIME.
    void stamp_now() noexcept;

    friend bool operator==(const MetricsSnapshot&, const MetricsSnapshot&) = default;
};

// ---------------------------------------------------------------------------
// Block-level protocol (works on any mapping of a MetricsBlockV1).
// ---------------------------------------------------------------------------

// Writer step 2: header, seq = 0, zero payload and reserved bytes, then
// `magic` with release ordering. `block` must not be visible to readers as
// initialised yet (magic still 0).
void init_block(MetricsBlockV1& block) noexcept;

// Writer step 3: one seqlock publish of `snap`. Single writer only.
void seqlock_publish(MetricsBlockV1& block, const MetricsSnapshot& snap) noexcept;

// Result of validating a mapped block's header (reader step 2).
enum class HeaderStatus : std::uint8_t {
    Ok,            // magic, layout_version and block_size all match v1
    NotReady,      // magic == 0: writer still initialising, retry later
    Incompatible,  // anything else: refuse, never interpret the payload
};

// Reader step 2: acquire-load `magic`, then check version and size.
HeaderStatus validate_header(const MetricsBlockV1& block) noexcept;

// Reader step 3: a stable (non-torn) snapshot. Retries up to `max_spins`
// times while the writer is mid-publish; returns false ("busy") if it never
// observed a stable even `seq`. On success `*seq_out` (if given) holds that
// even sequence number.
bool seqlock_read(const MetricsBlockV1& block, MetricsSnapshot& out,
                  std::uint64_t* seq_out = nullptr, int max_spins = 64) noexcept;

// True for a portable POSIX shm name: "/" followed by 1..254 bytes with no
// further "/" and no NUL.
bool valid_shm_name(std::string_view name) noexcept;

// ---------------------------------------------------------------------------
// Writer: owns the segment for the daemon's lifetime (ADR-0013 §3 lifecycle).
// ---------------------------------------------------------------------------
class ShmMetricsWriter {
public:
    // Steps 1-2: shm_unlink(name) (ENOENT ignored), shm_open(O_CREAT|O_EXCL|
    // O_RDWR, 0600), ftruncate(384), mmap(MAP_SHARED), init_block(). Throws
    // std::invalid_argument for a bad name and std::system_error (with errno)
    // if the segment cannot be created or mapped; nothing is left behind.
    explicit ShmMetricsWriter(std::string name);

    // Step 4: munmap, close, then shm_unlink(name).
    ~ShmMetricsWriter();

    ShmMetricsWriter(const ShmMetricsWriter&) = delete;
    ShmMetricsWriter& operator=(const ShmMetricsWriter&) = delete;

    // Step 3: seqlock publish. Never blocks, allocates or makes a syscall.
    void publish(const MetricsSnapshot& snap) noexcept { seqlock_publish(*block_, snap); }

    const std::string& name() const noexcept { return name_; }
    const MetricsBlockV1& block() const noexcept { return *block_; }

private:
    std::string name_;
    int fd_{-1};
    MetricsBlockV1* block_{nullptr};
};

// ---------------------------------------------------------------------------
// Reference reader (the production reader is the Rust hub).
// ---------------------------------------------------------------------------
enum class AttachStatus : std::uint8_t {
    Ok,            // mapped read-only and header validated
    NotFound,      // no segment with that name (daemon not running)
    NotReady,      // segment smaller than 384 bytes or magic == 0: retry later
    Incompatible,  // header mismatch: refuse (HFT tier incompatible/unhealthy)
    Error,         // other OS error (permissions, bad name, mmap failure)
};

class ShmMetricsReader {
public:
    ShmMetricsReader() noexcept = default;
    ~ShmMetricsReader() { detach(); }

    ShmMetricsReader(const ShmMetricsReader&) = delete;
    ShmMetricsReader& operator=(const ShmMetricsReader&) = delete;
    ShmMetricsReader(ShmMetricsReader&& other) noexcept;
    ShmMetricsReader& operator=(ShmMetricsReader&& other) noexcept;

    // Reader steps 1-2: shm_open(O_RDONLY), fstat (size >= 384), mmap
    // PROT_READ, validate_header(). Replaces any previous mapping. On any
    // status but Ok nothing stays mapped.
    AttachStatus attach(const std::string& name) noexcept;

    void detach() noexcept;
    bool attached() const noexcept { return block_ != nullptr; }

    // Reader step 3 on the mapped block. False when not attached or busy.
    bool read(MetricsSnapshot& out, std::uint64_t* seq_out = nullptr,
              int max_spins = 64) const noexcept {
        return block_ != nullptr && seqlock_read(*block_, out, seq_out, max_spins);
    }

    const MetricsBlockV1* block() const noexcept { return block_; }

private:
    const MetricsBlockV1* block_{nullptr};
};

}  // namespace nglab::hft
