// Data-Oriented Design (DOD) limit order book for the HFT Native Loop (Tier 1).
//
// Layout (moon/roadmaps/hft_cpp.md §1, .agent/skills/add-hft-strategy.md):
//   * Price levels are struct-of-arrays. Each side has a sorted "ladder" of
//     contiguous int64 keys (best level at the BACK, so consuming the touch is
//     an O(1) pop) plus a parallel array of u32 level handles. Per-level data
//     (price, aggregate qty, FIFO head/tail, order count, side) lives in
//     separate parallel arrays indexed by the level handle.
//   * Orders live in one contiguous, pre-allocated pool of 32-byte hot nodes
//     (two per cache line, never straddling one). Nodes link to each other with
//     u32 indices, not pointers. Free nodes form a LIFO free list, so the most
//     recently released (cache-hot) slot is reused first.
//   * Everything is carved from one cache-line-aligned, pre-faulted Arena at
//     construction. The steady state performs NO heap allocation: add, cancel,
//     match and submit never allocate, throw, or make a syscall.
//
// Keys: a level's key is `price` on the bid side and `-price` on the ask side,
// so both ladders are sorted ascending with the best level last, and "level
// crosses an incoming order with limit L" is the single comparison
// `key >= threshold` on either side (branch-predictable, side-agnostic code).
//
// Capacity limits (fixed at construction, see BookConfig):
//   * at most `max_orders` resting orders and `max_levels` distinct price
//     levels across BOTH sides (each <= kMaxCapacity = 2^32 - 2);
//   * when a pool is exhausted, add/submit return OrderPoolFull or
//     LevelPoolFull and leave the book unchanged (submit still reports the
//     quantity it filled before the remainder failed to rest). Matching and
//     cancelling never need capacity, so they always work.
//
// Complexity: best bid/ask O(1); cancel O(1) unless it empties a level, then
// O(d) where d = number of levels better than it; add at an existing or new
// level O(d) for the same d (activity concentrates near the touch, where d is
// small); match O(levels consumed + orders filled).
//
// Prices are integer ticks (fixed-point): comparisons are exact and the
// conversion to the double prices of the IPC contract happens at the edge.
// Quantities are positive int64 lots.
//
// Threading: an OrderBook is single-threaded (one book per pinned hot-path
// thread). Fill sinks must not call back into the book that invoked them.
#pragma once

#include "arena.hpp"
#include "nglab_pod.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace nglab::hft {

// Book side. A taker on Side::Bid buys (hits asks); on Side::Ask it sells.
enum class Side : std::uint8_t { Bid = 0, Ask = 1 };

constexpr Side opposite(Side s) noexcept { return s == Side::Bid ? Side::Ask : Side::Bid; }

// Maps the nglab.v1 proto side (nglab::pod::Side) to a book side. Returns
// nullopt for SIDE_UNSPECIFIED or an unknown value, which ADR-0013 says must
// be rejected.
constexpr std::optional<Side> to_book_side(pod::Side s) noexcept {
    switch (s) {
        case pod::Side::SIDE_BUY: return Side::Bid;
        case pod::Side::SIDE_SELL: return Side::Ask;
        default: return std::nullopt;
    }
}

// Null index for every u32 link (order FIFO, free lists, level handles).
inline constexpr std::uint32_t kNil = 0xFFFF'FFFFu;

// Handle to a resting order: a u32 pool index plus the slot's generation at
// allocation time. The generation makes a stale handle (order since filled
// or cancelled, slot reused by a newer order) harmless: cancel() refuses it.
struct OrderHandle {
    std::uint32_t index{kNil};
    std::uint32_t generation{0};

    constexpr bool valid() const noexcept { return index != kNil; }
    friend constexpr bool operator==(OrderHandle, OrderHandle) noexcept = default;
};

// Outcome of add/submit.
enum class BookStatus : std::uint8_t {
    Ok = 0,
    InvalidQty,     // qty <= 0
    InvalidPrice,   // price == INT64_MIN (reserved so -price never overflows)
    WouldCross,     // add() is post-only and the price crosses the opposite best
    OrderPoolFull,  // max_orders orders are already resting
    LevelPoolFull,  // the order needs a new level and max_levels are in use
    QtyOverflow,    // the level's aggregate quantity would overflow int64
};

// Human-readable name of a BookStatus (static storage, never null).
const char* to_string(BookStatus status) noexcept;

// Result of add(): `handle` is valid iff `status == BookStatus::Ok`.
struct AddResult {
    OrderHandle handle;
    BookStatus status;
};

// Result of submit(): the quantity matched immediately, plus the handle of
// the resting remainder (invalid when fully filled or when resting failed;
// `status` says which).
struct SubmitResult {
    std::int64_t filled;
    OrderHandle resting;
    BookStatus status;
};

// One execution against a resting (maker) order, reported to the fill sink.
struct Fill {
    OrderHandle maker;             // already released when maker_remaining == 0
    std::uint64_t maker_id;        // caller id given to add/submit
    std::int64_t price;            // maker level price (ticks)
    std::int64_t qty;              // executed quantity, > 0
    std::int64_t maker_remaining;  // maker quantity left after this fill
};

// Read-only view of one price level.
struct LevelView {
    std::int64_t price;
    std::int64_t qty;
    std::uint32_t orders;
};

// Construction-time capacities. Memory is about
// 32 * max_orders + 50 * max_levels bytes, all reserved and pre-faulted up front.
struct BookConfig {
    std::uint32_t max_orders = 1u << 16;
    std::uint32_t max_levels = 1u << 12;
    bool try_hugetlb = false;  // explicit huge pages if reserved, else THP-advised pages
};

// A fill sink that ignores fills.
struct NullFillSink {
    void operator()(const Fill&) const noexcept {}
};

namespace detail {

// Hot per-order node: exactly half a cache line.
struct alignas(32) OrderNode {
    std::int64_t qty;          // remaining open quantity (0 while free)
    std::uint64_t id;          // caller id, echoed in fills
    std::uint32_t next;        // FIFO successor, or free-list link while free
    std::uint32_t prev;        // FIFO predecessor
    std::uint32_t level;       // owning level handle; kNil while free
    std::uint32_t generation;  // bumped on release (stale-handle guard)
};
static_assert(sizeof(OrderNode) == 32 && alignof(OrderNode) == 32);
static_assert(kCacheLine % sizeof(OrderNode) == 0, "nodes must never straddle a cache line");

// One side's sorted ladder of active levels (best at index size - 1).
struct Ladder {
    std::int64_t* key;     // ascending; see the key convention above
    std::uint32_t* level;  // level handle parallel to key
    std::uint32_t size;
};

inline void prefetch_rw(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 1, 3);
#else
    (void)p;
#endif
}

}  // namespace detail

class OrderBook {
public:
    // Largest supported capacity for either pool (kNil is reserved).
    static constexpr std::uint32_t kMaxCapacity = kNil - 1;

    // Reserves and pre-faults every pool. Throws std::invalid_argument for a
    // zero or too-large capacity and std::bad_alloc if memory is unavailable.
    explicit OrderBook(BookConfig config = {});

    OrderBook(const OrderBook&) = delete;
    OrderBook& operator=(const OrderBook&) = delete;
    OrderBook(OrderBook&&) = delete;
    OrderBook& operator=(OrderBook&&) = delete;

    // Rests a post-only limit order at the back of its price level's FIFO.
    // Rejected with WouldCross if `price_ticks` would trade against the
    // opposite side (use submit() for marketable limit orders).
    AddResult add(Side side, std::int64_t price_ticks, std::int64_t qty,
                  std::uint64_t id = 0) noexcept {
        if (qty <= 0) return {OrderHandle{}, BookStatus::InvalidQty};
        if (price_ticks == kMinPrice) return {OrderHandle{}, BookStatus::InvalidPrice};
        const Side opp = opposite(side);
        const detail::Ladder& ol = hot_.ladder[idx(opp)];
        if (ol.size != 0 && ol.key[ol.size - 1] >= sign_of(opp) * price_ticks) {
            return {OrderHandle{}, BookStatus::WouldCross};
        }
        return rest(side, price_ticks, qty, id);
    }

    // Immediate-or-cancel: a taker on `taker` side with limit `limit_ticks`
    // consumes resting liquidity in price-time priority (best price first,
    // FIFO within a level) and never rests. Calls `sink(const Fill&)` once per
    // maker execution. Returns the filled quantity (0 for qty <= 0 or
    // limit == INT64_MIN).
    template <typename Sink = NullFillSink>
    std::int64_t match(Side taker, std::int64_t limit_ticks, std::int64_t qty,
                       Sink&& sink = Sink{}) noexcept {
        if (qty <= 0 || limit_ticks == kMinPrice) return 0;
        const Side maker = opposite(taker);
        return match_key(maker, sign_of(maker) * limit_ticks, qty, sink);
    }

    // Market IOC: like match() with no price limit.
    template <typename Sink = NullFillSink>
    std::int64_t match_market(Side taker, std::int64_t qty, Sink&& sink = Sink{}) noexcept {
        if (qty <= 0) return 0;
        return match_key(opposite(taker), kMinPrice, qty, sink);
    }

    // Good-till-cancel limit order: matches like match(), then rests any
    // remainder at `price_ticks`.
    template <typename Sink = NullFillSink>
    SubmitResult submit(Side side, std::int64_t price_ticks, std::int64_t qty,
                        std::uint64_t id = 0, Sink&& sink = Sink{}) noexcept {
        if (qty <= 0) return {0, OrderHandle{}, BookStatus::InvalidQty};
        if (price_ticks == kMinPrice) return {0, OrderHandle{}, BookStatus::InvalidPrice};
        const Side maker = opposite(side);
        const std::int64_t filled = match_key(maker, sign_of(maker) * price_ticks, qty, sink);
        if (filled == qty) return {filled, OrderHandle{}, BookStatus::Ok};
        const AddResult r = rest(side, price_ticks, qty - filled, id);
        return {filled, r.handle, r.status};
    }

    // Quantity a taker could fill right now at `limit_ticks`, capped at `cap`
    // (for fill-or-kill pre-checks). Does not modify the book. Returns 0 for
    // cap <= 0 or limit == INT64_MIN, like match().
    std::int64_t fillable(Side taker, std::int64_t limit_ticks, std::int64_t cap) const noexcept;

    // Cancels a resting order. Returns false (and changes nothing) for an
    // invalid, stale (already filled or cancelled) or out-of-range handle.
    bool cancel(OrderHandle h) noexcept {
        if (h.index >= max_orders_) return false;
        detail::OrderNode& n = nodes_[h.index];
        if (n.level == kNil || n.generation != h.generation) return false;
        const std::uint32_t lvl = n.level;
        if (n.prev != kNil) nodes_[n.prev].next = n.next; else lvl_head_[lvl] = n.next;
        if (n.next != kNil) nodes_[n.next].prev = n.prev; else lvl_tail_[lvl] = n.prev;
        lvl_qty_[lvl] -= n.qty;
        --lvl_count_[lvl];
        release_node(h.index);
        if (lvl_head_[lvl] == kNil) remove_level(lvl);
        return true;
    }

    // Best bid / ask in ticks. Return false (out untouched) if that side is empty.
    bool best_bid(std::int64_t& out) const noexcept { return best(Side::Bid, out); }
    bool best_ask(std::int64_t& out) const noexcept { return best(Side::Ask, out); }
    bool best(Side side, std::int64_t& out) const noexcept {
        const detail::Ladder& l = hot_.ladder[idx(side)];
        if (l.size == 0) return false;
        out = sign_of(side) * l.key[l.size - 1];
        return true;
    }

    // Number of active price levels on one side / on both sides.
    std::uint32_t depth(Side side) const noexcept { return hot_.ladder[idx(side)].size; }
    std::size_t levels() const noexcept {
        return std::size_t{hot_.ladder[0].size} + hot_.ladder[1].size;
    }

    // The i-th best level of `side` (i = 0 is the touch). False if i >= depth.
    bool level(Side side, std::uint32_t i, LevelView& out) const noexcept;

    // Remaining quantity of a live order. False for a stale/invalid handle.
    bool order_qty(OrderHandle h, std::int64_t& out) const noexcept;

    std::uint32_t order_count() const noexcept { return hot_.live_orders; }
    std::uint32_t max_orders() const noexcept { return max_orders_; }
    std::uint32_t max_levels() const noexcept { return max_levels_; }
    std::size_t arena_bytes() const noexcept { return arena_.size(); }
    ArenaBacking arena_backing() const noexcept { return arena_.backing(); }

    // O(orders + levels) structural audit for tests: sorted ladders, FIFO
    // links, aggregate quantities and counts, free lists, and an uncrossed
    // book. On failure returns false and, if `why` is non-null, a reason.
    bool check_invariants(const char** why = nullptr) const noexcept;

private:
    static constexpr std::int64_t kMinPrice = std::numeric_limits<std::int64_t>::min();

    static constexpr std::size_t idx(Side s) noexcept { return static_cast<std::size_t>(s); }
    // +1 for bids, -1 for asks (see the key convention above).
    static constexpr std::int64_t sign_of(Side s) noexcept {
        return 1 - 2 * static_cast<std::int64_t>(s);
    }

    template <typename Sink>
    std::int64_t match_key(Side maker, std::int64_t threshold, std::int64_t qty,
                           Sink& sink) noexcept {
        detail::Ladder& lad = hot_.ladder[idx(maker)];
        std::int64_t remaining = qty;
        while (remaining > 0 && lad.size != 0) {
            const std::uint32_t pos = lad.size - 1;
            if (lad.key[pos] < threshold) break;  // touch does not cross: done
            const std::uint32_t lvl = lad.level[pos];
            // The taker will run past this level: pull the next level's hot
            // words and its head order into cache while this level is consumed.
            if (remaining > lvl_qty_[lvl] && pos != 0) {
                const std::uint32_t next_lvl = lad.level[pos - 1];
                detail::prefetch_rw(&lvl_qty_[next_lvl]);
                detail::prefetch_rw(&nodes_[lvl_head_[next_lvl]]);
            }
            const std::int64_t price = lvl_price_[lvl];
            std::uint32_t o = lvl_head_[lvl];
            assert(o != kNil && "active levels are never empty");
            while (remaining > 0 && o != kNil) {
                assert(o < max_orders_);
                detail::OrderNode& n = nodes_[o];
                const std::uint32_t next = n.next;
                if (next != kNil) detail::prefetch_rw(&nodes_[next]);
                const std::int64_t take = n.qty < remaining ? n.qty : remaining;
                n.qty -= take;
                remaining -= take;
                lvl_qty_[lvl] -= take;
                const Fill fill{OrderHandle{o, n.generation}, n.id, price, take, n.qty};
                if (n.qty == 0) {
                    lvl_head_[lvl] = next;
                    if (next != kNil) nodes_[next].prev = kNil; else lvl_tail_[lvl] = kNil;
                    --lvl_count_[lvl];
                    release_node(o);
                }
                sink(fill);
                o = next;
            }
            if (lvl_head_[lvl] != kNil) break;  // level survives => taker is done
            --lad.size;                         // pop the consumed touch: O(1)
            release_level(lvl);
        }
        return qty - remaining;
    }

    // Appends an order to its level, creating the level if needed. Does not
    // check for crossing (callers do).
    AddResult rest(Side side, std::int64_t price, std::int64_t qty, std::uint64_t id) noexcept {
        if (hot_.free_order == kNil) return {OrderHandle{}, BookStatus::OrderPoolFull};
        detail::Ladder& lad = hot_.ladder[idx(side)];
        const std::int64_t key = sign_of(side) * price;
        std::uint32_t pos = lad.size;  // scan from the touch: d = levels better than `price`
        while (pos != 0 && lad.key[pos - 1] > key) --pos;
        std::uint32_t lvl;
        if (pos != 0 && lad.key[pos - 1] == key) {
            lvl = lad.level[pos - 1];
            std::int64_t sum;
            if (__builtin_add_overflow(lvl_qty_[lvl], qty, &sum)) {
                return {OrderHandle{}, BookStatus::QtyOverflow};
            }
        } else {
            if (hot_.free_level == kNil) return {OrderHandle{}, BookStatus::LevelPoolFull};
            lvl = hot_.free_level;
            hot_.free_level = lvl_head_[lvl];  // free levels chain through head
            lvl_price_[lvl] = price;
            lvl_qty_[lvl] = 0;
            lvl_head_[lvl] = kNil;
            lvl_tail_[lvl] = kNil;
            lvl_count_[lvl] = 0;
            lvl_side_[lvl] = static_cast<std::uint8_t>(side);
            const std::size_t tail = lad.size - pos;  // better levels shift up one slot
            std::memmove(&lad.key[pos + 1], &lad.key[pos], tail * sizeof(std::int64_t));
            std::memmove(&lad.level[pos + 1], &lad.level[pos], tail * sizeof(std::uint32_t));
            lad.key[pos] = key;
            lad.level[pos] = lvl;
            ++lad.size;
        }
        const std::uint32_t o = hot_.free_order;
        detail::OrderNode& n = nodes_[o];
        hot_.free_order = n.next;
        ++hot_.live_orders;
        n.qty = qty;
        n.id = id;
        n.level = lvl;
        n.next = kNil;
        n.prev = lvl_tail_[lvl];
        if (n.prev != kNil) nodes_[n.prev].next = o; else lvl_head_[lvl] = o;
        lvl_tail_[lvl] = o;
        lvl_qty_[lvl] += qty;
        ++lvl_count_[lvl];
        return {OrderHandle{o, n.generation}, BookStatus::Ok};
    }

    void release_node(std::uint32_t o) noexcept {
        detail::OrderNode& n = nodes_[o];
        n.qty = 0;
        n.level = kNil;
        n.prev = kNil;
        ++n.generation;
        n.next = hot_.free_order;
        hot_.free_order = o;
        --hot_.live_orders;
    }

    void release_level(std::uint32_t lvl) noexcept {
        lvl_head_[lvl] = hot_.free_level;
        hot_.free_level = lvl;
    }

    // Removes an emptied level from its ladder (not the touch-pop fast path).
    void remove_level(std::uint32_t lvl) noexcept {
        const Side side = static_cast<Side>(lvl_side_[lvl]);
        detail::Ladder& lad = hot_.ladder[idx(side)];
        const std::int64_t key = sign_of(side) * lvl_price_[lvl];
        std::uint32_t pos = lad.size;
        while (pos != 0 && lad.key[pos - 1] > key) --pos;
        assert(pos != 0 && lad.key[pos - 1] == key && lad.level[pos - 1] == lvl);
        --pos;
        const std::size_t tail = lad.size - pos - 1;
        std::memmove(&lad.key[pos], &lad.key[pos + 1], tail * sizeof(std::int64_t));
        std::memmove(&lad.level[pos], &lad.level[pos + 1], tail * sizeof(std::uint32_t));
        --lad.size;
        release_level(lvl);
    }

    // Hot scalars touched by every operation share one cache line.
    struct alignas(kCacheLine) Hot {
        detail::Ladder ladder[2];      // indexed by Side
        std::uint32_t free_order;      // head of the order free list
        std::uint32_t free_level;      // head of the level free list
        std::uint32_t live_orders;
    };
    static_assert(sizeof(Hot) == kCacheLine);

    Hot hot_{};

    // Level struct-of-arrays, indexed by level handle (each array 64-aligned).
    std::int64_t* lvl_price_{nullptr};
    std::int64_t* lvl_qty_{nullptr};
    std::uint32_t* lvl_head_{nullptr};
    std::uint32_t* lvl_tail_{nullptr};
    std::uint32_t* lvl_count_{nullptr};
    std::uint8_t* lvl_side_{nullptr};

    detail::OrderNode* nodes_{nullptr};

    std::uint32_t max_orders_;
    std::uint32_t max_levels_;
    Arena arena_;
};

}  // namespace nglab::hft
