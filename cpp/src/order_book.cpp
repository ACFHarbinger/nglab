#include "order_book.hpp"

#include <stdexcept>
#include <string>

namespace nglab::hft {

const char* to_string(BookStatus status) noexcept {
    switch (status) {
        case BookStatus::Ok: return "ok";
        case BookStatus::InvalidQty: return "invalid quantity";
        case BookStatus::InvalidPrice: return "invalid price";
        case BookStatus::WouldCross: return "post-only order would cross";
        case BookStatus::OrderPoolFull: return "order pool full";
        case BookStatus::LevelPoolFull: return "level pool full";
        case BookStatus::QtyOverflow: return "level quantity overflow";
    }
    return "unknown";
}

namespace {

std::size_t arena_bytes_for(std::uint32_t orders, std::uint32_t levels) {
    const std::size_t o = orders;
    const std::size_t l = levels;
    return align_up(o * sizeof(detail::OrderNode), kCacheLine) +
           2 * align_up(l * sizeof(std::int64_t), kCacheLine) +   // ladder keys (2 sides)
           2 * align_up(l * sizeof(std::uint32_t), kCacheLine) +  // ladder level handles
           2 * align_up(l * sizeof(std::int64_t), kCacheLine) +   // level price, qty
           3 * align_up(l * sizeof(std::uint32_t), kCacheLine) +  // level head, tail, count
           align_up(l * sizeof(std::uint8_t), kCacheLine);        // level side
}

std::uint32_t checked_capacity(std::uint32_t n, const char* what) {
    if (n == 0 || n > OrderBook::kMaxCapacity) {
        throw std::invalid_argument(std::string("OrderBook: ") + what +
                                    " must be in 1..2^32-2");
    }
    return n;
}

}  // namespace

OrderBook::OrderBook(BookConfig config)
    : max_orders_(checked_capacity(config.max_orders, "max_orders")),
      max_levels_(checked_capacity(config.max_levels, "max_levels")),
      arena_(arena_bytes_for(max_orders_, max_levels_), config.try_hugetlb) {
    nodes_ = arena_.carve<detail::OrderNode>(max_orders_);
    for (std::size_t s = 0; s < 2; ++s) {
        hot_.ladder[s].key = arena_.carve<std::int64_t>(max_levels_);
        hot_.ladder[s].level = arena_.carve<std::uint32_t>(max_levels_);
        hot_.ladder[s].size = 0;
    }
    lvl_price_ = arena_.carve<std::int64_t>(max_levels_);
    lvl_qty_ = arena_.carve<std::int64_t>(max_levels_);
    lvl_head_ = arena_.carve<std::uint32_t>(max_levels_);
    lvl_tail_ = arena_.carve<std::uint32_t>(max_levels_);
    lvl_count_ = arena_.carve<std::uint32_t>(max_levels_);
    lvl_side_ = arena_.carve<std::uint8_t>(max_levels_);

    // Free lists in ascending index order, so a fresh book fills the pools
    // front to back (sequential, prefetcher-friendly).
    for (std::uint32_t i = 0; i < max_orders_; ++i) {
        nodes_[i].next = (i + 1 < max_orders_) ? i + 1 : kNil;
        nodes_[i].prev = kNil;
        nodes_[i].level = kNil;
    }
    for (std::uint32_t i = 0; i < max_levels_; ++i) {
        lvl_head_[i] = (i + 1 < max_levels_) ? i + 1 : kNil;
        lvl_tail_[i] = kNil;
    }
    hot_.free_order = 0;
    hot_.free_level = 0;
    hot_.live_orders = 0;
}

std::int64_t OrderBook::fillable(Side taker, std::int64_t limit_ticks,
                                 std::int64_t cap) const noexcept {
    if (cap <= 0 || limit_ticks == kMinPrice) return 0;  // same contract as match()
    const Side maker = opposite(taker);
    const std::int64_t threshold = sign_of(maker) * limit_ticks;
    const detail::Ladder& lad = hot_.ladder[idx(maker)];
    std::int64_t total = 0;
    for (std::uint32_t pos = lad.size; pos != 0 && total < cap; --pos) {
        if (lad.key[pos - 1] < threshold) break;
        const std::int64_t q = lvl_qty_[lad.level[pos - 1]];
        total = (q >= cap - total) ? cap : total + q;
    }
    return total;
}

bool OrderBook::level(Side side, std::uint32_t i, LevelView& out) const noexcept {
    const detail::Ladder& lad = hot_.ladder[idx(side)];
    if (i >= lad.size) return false;
    const std::uint32_t lvl = lad.level[lad.size - 1 - i];
    out = LevelView{lvl_price_[lvl], lvl_qty_[lvl], lvl_count_[lvl]};
    return true;
}

bool OrderBook::order_qty(OrderHandle h, std::int64_t& out) const noexcept {
    if (h.index >= max_orders_) return false;
    const detail::OrderNode& n = nodes_[h.index];
    if (n.level == kNil || n.generation != h.generation) return false;
    out = n.qty;
    return true;
}

bool OrderBook::check_invariants(const char** why) const noexcept {
    auto fail = [why](const char* msg) {
        if (why != nullptr) *why = msg;
        return false;
    };
    std::uint64_t orders_in_levels = 0;
    for (std::size_t s = 0; s < 2; ++s) {
        const Side side = static_cast<Side>(s);
        const detail::Ladder& lad = hot_.ladder[s];
        if (lad.size > max_levels_) return fail("ladder size exceeds capacity");
        for (std::uint32_t pos = 0; pos < lad.size; ++pos) {
            if (pos != 0 && lad.key[pos - 1] >= lad.key[pos]) {
                return fail("ladder keys not strictly ascending");
            }
            const std::uint32_t lvl = lad.level[pos];
            if (lvl >= max_levels_) return fail("ladder level handle out of range");
            if (lvl_side_[lvl] != s) return fail("level side mismatch");
            if (sign_of(side) * lvl_price_[lvl] != lad.key[pos]) return fail("level key mismatch");
            std::int64_t qty = 0;
            std::uint32_t count = 0;
            std::uint32_t prev = kNil;
            for (std::uint32_t o = lvl_head_[lvl]; o != kNil; o = nodes_[o].next) {
                if (o >= max_orders_) return fail("order index out of range");
                const detail::OrderNode& n = nodes_[o];
                if (n.level != lvl) return fail("order not owned by its level");
                if (n.prev != prev) return fail("broken prev link");
                if (n.qty <= 0) return fail("resting order with non-positive qty");
                if (__builtin_add_overflow(qty, n.qty, &qty)) return fail("level qty overflow");
                if (++count > max_orders_) return fail("cycle in level FIFO");
                prev = o;
            }
            if (count == 0) return fail("empty level on ladder");
            if (lvl_tail_[lvl] != prev) return fail("tail mismatch");
            if (lvl_qty_[lvl] != qty) return fail("aggregate qty mismatch");
            if (lvl_count_[lvl] != count) return fail("order count mismatch");
            orders_in_levels += count;
        }
    }
    if (orders_in_levels != hot_.live_orders) return fail("live order count mismatch");

    std::uint64_t free_orders = 0;
    for (std::uint32_t o = hot_.free_order; o != kNil; o = nodes_[o].next) {
        if (o >= max_orders_) return fail("free order index out of range");
        if (nodes_[o].level != kNil) return fail("free order still owned by a level");
        if (++free_orders > max_orders_) return fail("cycle in order free list");
    }
    if (free_orders + hot_.live_orders != max_orders_) return fail("order pool leak");

    std::uint64_t free_levels = 0;
    for (std::uint32_t l = hot_.free_level; l != kNil; l = lvl_head_[l]) {
        if (l >= max_levels_) return fail("free level index out of range");
        if (++free_levels > max_levels_) return fail("cycle in level free list");
    }
    if (free_levels + levels() != max_levels_) return fail("level pool leak");

    std::int64_t bid = 0;
    std::int64_t ask = 0;
    if (best_bid(bid) && best_ask(ask) && bid >= ask) return fail("crossed book");
    return true;
}

}  // namespace nglab::hft
