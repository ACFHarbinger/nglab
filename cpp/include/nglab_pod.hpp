// Fixed-layout POD mirrors of the universal nglab.v1 Protobuf schema
// (proto/nglab/v1/*.proto) for the C++ HFT Native Loop, plus the byte-exact
// shared-memory MetricsBlock v1 layout read by the Rust hub.
//
// Why hand-written instead of protoc C++ output: the hot path is zero-copy and
// allocation-free, so it needs trivially copyable, fixed-size structs that can
// sit in shared memory or ring buffers (protoc C++ messages own heap strings
// and are neither). Conversions to/from the Protobuf messages happen off the
// hot path; see docs/adr/0013-polyglot-ipc-contracts.md for the field mapping.
//
// Lockstep rules (enforced by `just schema::check`):
//   * every proto enum value appears here with the SAME name and number;
//   * every field of Order / Position / Tick is a member of OrderPod /
//     PositionPod / TickPod with the same name.
// MetricsBlockV1 crosses a process boundary and is frozen: any change to it
// needs a new struct and a new layout_version. OrderPod / PositionPod / TickPod
// are in-process mirrors today; they grow together with their message (update
// the static_asserts below and the ADR-0013 table in the same change) and
// become frozen the same way once one of them is placed in shared memory.
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>

namespace nglab::pod {

static_assert(std::endian::native == std::endian::little,
              "nglab PODs and the shm block are little-endian only");
static_assert(std::numeric_limits<double>::is_iec559, "double must be IEEE-754 binary64");

// ---------------------------------------------------------------------------
// Enums: underlying type uint8_t, enumerator names and numbers identical to the
// proto enum values (proto/nglab/v1/order.proto).
// ---------------------------------------------------------------------------

enum class Side : std::uint8_t {
    SIDE_UNSPECIFIED = 0,
    SIDE_BUY = 1,
    SIDE_SELL = 2,
};

enum class OrderType : std::uint8_t {
    ORDER_TYPE_UNSPECIFIED = 0,
    ORDER_TYPE_LIMIT = 1,
    ORDER_TYPE_MARKET = 2,
    ORDER_TYPE_STOP = 3,
    ORDER_TYPE_STOP_LIMIT = 4,
};

enum class TimeInForce : std::uint8_t {
    TIME_IN_FORCE_UNSPECIFIED = 0,
    TIME_IN_FORCE_GTC = 1,
    TIME_IN_FORCE_IOC = 2,
    TIME_IN_FORCE_FOK = 3,
    TIME_IN_FORCE_DAY = 4,
    TIME_IN_FORCE_POST_ONLY = 5,
};

enum class OrderStatus : std::uint8_t {
    ORDER_STATUS_UNSPECIFIED = 0,
    ORDER_STATUS_PENDING_NEW = 1,
    ORDER_STATUS_NEW = 2,
    ORDER_STATUS_PARTIALLY_FILLED = 3,
    ORDER_STATUS_FILLED = 4,
    ORDER_STATUS_PENDING_CANCEL = 5,
    ORDER_STATUS_CANCELED = 6,
    ORDER_STATUS_REJECTED = 7,
    ORDER_STATUS_EXPIRED = 8,
};

// ---------------------------------------------------------------------------
// Fixed-capacity strings. A proto `string` maps to `char[N]` holding UTF-8,
// zero-padded, and NOT necessarily NUL-terminated (a value may use all N
// bytes). Values longer than N bytes, or containing a NUL byte, cannot be
// represented: writers must reject them, never truncate (ids would collide).
// ---------------------------------------------------------------------------

inline constexpr std::size_t kClientIdCapacity = 40;  // fits a 36-char UUID
inline constexpr std::size_t kSymbolCapacity = 24;    // e.g. "BTC-USDT"
inline constexpr std::size_t kVenueCapacity = 16;     // e.g. "binance"

// Returns the value stored in a fixed string field.
template <std::size_t N>
constexpr std::string_view fixed_str_view(const char (&field)[N]) noexcept {
    std::size_t len = 0;
    while (len < N && field[len] != '\0') ++len;
    return {field, len};
}

// Stores `value` zero-padded into `field`. Returns false and leaves `field`
// unchanged if `value` is longer than N bytes or contains a NUL byte.
template <std::size_t N>
constexpr bool set_fixed_str(char (&field)[N], std::string_view value) noexcept {
    if (value.size() > N || value.find('\0') != std::string_view::npos) return false;
    for (std::size_t i = 0; i < N; ++i) field[i] = i < value.size() ? value[i] : '\0';
    return true;
}

// ---------------------------------------------------------------------------
// Message mirrors. Offsets are part of the contract (ADR-0013 mapping table).
// ---------------------------------------------------------------------------

// Mirror of nglab.v1.Order (136 bytes).
struct alignas(8) OrderPod {
    std::uint64_t id;                     //   0  Order.id = 1
    char client_id[kClientIdCapacity];    //   8  Order.client_id = 2
    char symbol[kSymbolCapacity];         //  48  Order.symbol = 3
    char venue[kVenueCapacity];           //  72  Order.venue = 4
    double price;                         //  88  Order.price = 8
    double qty;                           //  96  Order.qty = 9
    double filled_qty;                    // 104  Order.filled_qty = 10
    double stop_price;                    // 112  Order.stop_price = 13
    std::int64_t ts_nanos;                // 120  Order.ts_nanos = 12
    Side side;                            // 128  Order.side = 5
    OrderType order_type;                 // 129  Order.order_type = 6
    TimeInForce time_in_force;            // 130  Order.time_in_force = 7
    OrderStatus status;                   // 131  Order.status = 11
    std::uint8_t reserved[4];             // 132  must be zero
};

// Mirror of nglab.v1.Position (80 bytes).
struct alignas(8) PositionPod {
    char symbol[kSymbolCapacity];         //   0  Position.symbol = 1
    char venue[kVenueCapacity];           //  24  Position.venue = 2
    double qty;                           //  40  Position.qty = 3
    double avg_price;                     //  48  Position.avg_price = 4
    double unrealized_pnl;                //  56  Position.unrealized_pnl = 5
    double realized_pnl;                  //  64  Position.realized_pnl = 6
    std::int64_t ts_nanos;                //  72  Position.ts_nanos = 7
};

// Mirror of nglab.v1.Tick (112 bytes).
struct alignas(8) TickPod {
    char symbol[kSymbolCapacity];         //   0  Tick.symbol = 1
    char venue[kVenueCapacity];           //  24  Tick.venue = 2
    double bid;                           //  40  Tick.bid = 3
    double ask;                           //  48  Tick.ask = 4
    double bid_size;                      //  56  Tick.bid_size = 5
    double ask_size;                      //  64  Tick.ask_size = 6
    double last;                          //  72  Tick.last = 7
    double last_size;                     //  80  Tick.last_size = 8
    std::int64_t exchange_ts_nanos;       //  88  Tick.exchange_ts_nanos = 9
    std::int64_t recv_ts_nanos;           //  96  Tick.recv_ts_nanos = 10
    std::uint64_t seq;                    // 104  Tick.seq = 11
};

// ---------------------------------------------------------------------------
// Shared-memory MetricsBlock v1 (C++ single writer -> Rust reader).
// Byte-exact layout; normative spec: docs/adr/0013-polyglot-ipc-contracts.md.
// Its payload is mirrored by nglab.v1.HftTelemetry (proto/nglab/v1/telemetry.proto).
// ---------------------------------------------------------------------------

inline constexpr std::string_view kMetricsShmDefaultName = "/nglab_hft_metrics";
// ASCII "NGLABHFT" read as a little-endian u64 (byte 0 = 'N').
inline constexpr std::uint64_t kMetricsMagic = 0x5446'4842'414C'474EULL;
inline constexpr std::uint32_t kMetricsLayoutVersion = 1;
inline constexpr std::size_t kLatencyBuckets = 32;

struct alignas(64) MetricsBlockV1 {
    // Header: written once before `magic` is published, then read-only.
    std::uint64_t magic;                          //   0  kMetricsMagic (stored last, release)
    std::uint32_t layout_version;                 //   8  kMetricsLayoutVersion
    std::uint32_t block_size;                     //  12  sizeof(MetricsBlockV1) == 384
    // Seqlock: odd while the writer updates the payload, even when stable.
    // Access only through std::atomic_ref<std::uint64_t>.
    std::uint64_t seq;                            //  16
    // Payload (seqlock-protected). Every field is an 8-byte word at an
    // 8-aligned offset so readers may copy it word-by-word atomically.
    std::uint64_t ticks_processed;                //  24
    std::uint64_t orders_matched;                 //  32
    std::uint64_t p50_latency_ns;                 //  40
    std::uint64_t p99_latency_ns;                 //  48
    std::uint64_t max_latency_ns;                 //  56
    std::int64_t last_write_tsc;                  //  64
    std::int64_t last_write_unix_nanos;           //  72
    double best_bid;                              //  80
    double best_ask;                              //  88
    std::uint64_t latency_hist[kLatencyBuckets];  //  96  (256 bytes)
    std::uint8_t reserved[32];                    // 352  must be zero; pads to 384
};

// Histogram bucket for a latency sample: bucket i counts [2^i, 2^(i+1)) ns,
// bucket 0 also counts 0 ns, bucket 31 also counts everything >= 2^32 ns.
constexpr std::size_t latency_bucket(std::uint64_t latency_ns) noexcept {
    if (latency_ns == 0) return 0;
    const auto floor_log2 = static_cast<std::size_t>(std::bit_width(latency_ns)) - 1;
    return std::min(floor_log2, kLatencyBuckets - 1);
}

// ---------------------------------------------------------------------------
// Layout guards. These must never be edited to make a build pass.
// ---------------------------------------------------------------------------

template <typename T>
inline constexpr bool kIsWirePod = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;

static_assert(kIsWirePod<OrderPod> && sizeof(OrderPod) == 136 && alignof(OrderPod) == 8);
static_assert(offsetof(OrderPod, id) == 0);
static_assert(offsetof(OrderPod, client_id) == 8);
static_assert(offsetof(OrderPod, symbol) == 48);
static_assert(offsetof(OrderPod, venue) == 72);
static_assert(offsetof(OrderPod, price) == 88);
static_assert(offsetof(OrderPod, qty) == 96);
static_assert(offsetof(OrderPod, filled_qty) == 104);
static_assert(offsetof(OrderPod, stop_price) == 112);
static_assert(offsetof(OrderPod, ts_nanos) == 120);
static_assert(offsetof(OrderPod, side) == 128);
static_assert(offsetof(OrderPod, order_type) == 129);
static_assert(offsetof(OrderPod, time_in_force) == 130);
static_assert(offsetof(OrderPod, status) == 131);
static_assert(offsetof(OrderPod, reserved) == 132);

static_assert(kIsWirePod<PositionPod> && sizeof(PositionPod) == 80 && alignof(PositionPod) == 8);
static_assert(offsetof(PositionPod, symbol) == 0);
static_assert(offsetof(PositionPod, venue) == 24);
static_assert(offsetof(PositionPod, qty) == 40);
static_assert(offsetof(PositionPod, avg_price) == 48);
static_assert(offsetof(PositionPod, unrealized_pnl) == 56);
static_assert(offsetof(PositionPod, realized_pnl) == 64);
static_assert(offsetof(PositionPod, ts_nanos) == 72);

static_assert(kIsWirePod<TickPod> && sizeof(TickPod) == 112 && alignof(TickPod) == 8);
static_assert(offsetof(TickPod, symbol) == 0);
static_assert(offsetof(TickPod, venue) == 24);
static_assert(offsetof(TickPod, bid) == 40);
static_assert(offsetof(TickPod, ask) == 48);
static_assert(offsetof(TickPod, bid_size) == 56);
static_assert(offsetof(TickPod, ask_size) == 64);
static_assert(offsetof(TickPod, last) == 72);
static_assert(offsetof(TickPod, last_size) == 80);
static_assert(offsetof(TickPod, exchange_ts_nanos) == 88);
static_assert(offsetof(TickPod, recv_ts_nanos) == 96);
static_assert(offsetof(TickPod, seq) == 104);

static_assert(kMetricsMagic == (std::uint64_t{'N'} | std::uint64_t{'G'} << 8 |
                                std::uint64_t{'L'} << 16 | std::uint64_t{'A'} << 24 |
                                std::uint64_t{'B'} << 32 | std::uint64_t{'H'} << 40 |
                                std::uint64_t{'F'} << 48 | std::uint64_t{'T'} << 56));
static_assert(kIsWirePod<MetricsBlockV1>);
static_assert(sizeof(MetricsBlockV1) == 384 && sizeof(MetricsBlockV1) % 64 == 0);
static_assert(alignof(MetricsBlockV1) == 64);
static_assert(offsetof(MetricsBlockV1, magic) == 0);
static_assert(offsetof(MetricsBlockV1, layout_version) == 8);
static_assert(offsetof(MetricsBlockV1, block_size) == 12);
static_assert(offsetof(MetricsBlockV1, seq) == 16);
static_assert(offsetof(MetricsBlockV1, ticks_processed) == 24);
static_assert(offsetof(MetricsBlockV1, orders_matched) == 32);
static_assert(offsetof(MetricsBlockV1, p50_latency_ns) == 40);
static_assert(offsetof(MetricsBlockV1, p99_latency_ns) == 48);
static_assert(offsetof(MetricsBlockV1, max_latency_ns) == 56);
static_assert(offsetof(MetricsBlockV1, last_write_tsc) == 64);
static_assert(offsetof(MetricsBlockV1, last_write_unix_nanos) == 72);
static_assert(offsetof(MetricsBlockV1, best_bid) == 80);
static_assert(offsetof(MetricsBlockV1, best_ask) == 88);
static_assert(offsetof(MetricsBlockV1, latency_hist) == 96);
static_assert(offsetof(MetricsBlockV1, reserved) == 352);
static_assert(alignof(std::uint64_t) >= std::atomic_ref<std::uint64_t>::required_alignment,
              "seq must be usable through std::atomic_ref");
static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free,
              "the seqlock counter must be lock-free to live in shared memory");

static_assert(latency_bucket(0) == 0 && latency_bucket(1) == 0 && latency_bucket(2) == 1);
static_assert(latency_bucket(3) == 1 && latency_bucket(1024) == 10 && latency_bucket(2047) == 10);
static_assert(latency_bucket((1ULL << 31) - 1) == 30 && latency_bucket(1ULL << 31) == 31);
static_assert(latency_bucket(std::numeric_limits<std::uint64_t>::max()) == 31);
static_assert(fixed_str_view("BTC-USDT\0\0") == "BTC-USDT");

}  // namespace nglab::pod
