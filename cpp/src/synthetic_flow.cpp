#include "synthetic_flow.hpp"

#include <algorithm>

namespace nglab::hft {

namespace {
constexpr std::uint32_t kMaxSpreadTicks = 16;  // passive orders rest within mid +/- 16
constexpr std::uint32_t kRingCap = 4096;       // upper bound on tracked resting orders
}  // namespace

SyntheticFlow::SyntheticFlow(OrderBook& book, std::uint64_t seed, std::int64_t mid_ticks)
    : book_(book),
      rng_(seed),
      mid_(mid_ticks),
      ring_capacity_(std::min({book.max_orders(), book.max_levels(), kRingCap})),
      ring_(std::make_unique<OrderHandle[]>(ring_capacity_)) {}

FlowEvent SyntheticFlow::next() noexcept {
    // Random-walk the mid every 64 events.
    if ((events_ & 63u) == 0) mid_ += static_cast<std::int64_t>(rng_.below(3)) - 1;

    const std::uint32_t roll = rng_.below(100);
    const Side side = rng_.below(2) == 0 ? Side::Bid : Side::Ask;
    const std::int64_t dir = side == Side::Bid ? -1 : 1;

    if (ring_count_ == ring_capacity_ || (roll >= 55 && roll < 85 && ring_count_ != 0)) {
        return FlowEvent{FlowEventKind::Cancel, side, 0, 0, pop()};
    }
    if (roll >= 85) {
        // Marketable IOC: limit two ticks through the mid on the taker's side.
        const std::int64_t limit = mid_ - 2 * dir;
        const auto qty = static_cast<std::int64_t>(1 + rng_.below(20));
        return FlowEvent{FlowEventKind::Match, side, limit, qty, OrderHandle{}};
    }
    const auto offset = static_cast<std::int64_t>(1 + rng_.below(kMaxSpreadTicks));
    const auto qty = static_cast<std::int64_t>(1 + rng_.below(10));
    return FlowEvent{FlowEventKind::Submit, side, mid_ + dir * offset, qty, OrderHandle{}};
}

std::uint64_t SyntheticFlow::apply(const FlowEvent& ev) noexcept {
    ++events_;
    std::uint64_t fills = 0;
    auto count = [&fills](const Fill&) noexcept { ++fills; };
    switch (ev.kind) {
        case FlowEventKind::Submit: {
            const SubmitResult r = book_.submit(ev.side, ev.price, ev.qty, next_id_++, count);
            if (r.resting.valid()) {
                push(r.resting);
            } else if (r.status != BookStatus::Ok) {
                ++rejects_;
            }
            break;
        }
        case FlowEventKind::Cancel:
            (void)book_.cancel(ev.handle);  // stale handles (already filled) no-op
            break;
        case FlowEventKind::Match:
            (void)book_.match(ev.side, ev.price, ev.qty, count);
            break;
    }
    fills_ += fills;
    return fills;
}

void SyntheticFlow::push(OrderHandle h) noexcept {
    // next() emits a cancel whenever the ring is full, so this never overflows.
    const std::uint32_t tail = (ring_head_ + ring_count_) % ring_capacity_;
    ring_[tail] = h;
    ++ring_count_;
}

OrderHandle SyntheticFlow::pop() noexcept {
    const OrderHandle h = ring_[ring_head_];
    ring_head_ = (ring_head_ + 1) % ring_capacity_;
    --ring_count_;
    return h;
}

}  // namespace nglab::hft
