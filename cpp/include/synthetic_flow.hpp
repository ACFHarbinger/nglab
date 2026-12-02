// Deterministic synthetic order flow for the HFT daemon and soak tests.
//
// The v1 IPC contract has no order-entry channel into the C++ tier yet (the
// shm block is telemetry only), so hft_daemon drives its matcher with this
// generator: a random-walk mid price, post/GTC limit orders around it, FIFO
// cancels of the oldest resting orders, and marketable IOC orders. Events are
// generated (next) separately from being applied (apply), so callers can time
// the book operation alone.
//
// Bounded state: at most `ring_capacity` handles are tracked; when the ring is
// full the next event is a cancel. Every resting order's handle is in the
// ring, so live orders <= ring_capacity <= min(max_orders, max_levels) and the
// book's pools can never be exhausted by this generator.
#pragma once

#include "order_book.hpp"

#include <cstdint>
#include <memory>

namespace nglab::hft {

// xorshift64* PRNG: tiny, fast, deterministic, no allocation.
class XorShift64 {
public:
    explicit constexpr XorShift64(std::uint64_t seed) noexcept : s_(seed != 0 ? seed : 1) {}
    constexpr std::uint64_t next() noexcept {
        s_ ^= s_ >> 12;
        s_ ^= s_ << 25;
        s_ ^= s_ >> 27;
        return s_ * 0x2545'F491'4F6C'DD1DULL;
    }
    // Uniform-ish value in [0, n) for small n (n > 0).
    constexpr std::uint32_t below(std::uint32_t n) noexcept {
        return static_cast<std::uint32_t>((next() >> 32) % n);
    }

private:
    std::uint64_t s_;
};

enum class FlowEventKind : std::uint8_t { Submit, Cancel, Match };

// One generated book operation.
struct FlowEvent {
    FlowEventKind kind;
    Side side;
    std::int64_t price;   // ticks (Submit/Match)
    std::int64_t qty;     // lots (Submit/Match)
    OrderHandle handle;   // Cancel target (may be stale: cancel() then no-ops)
};

class SyntheticFlow {
public:
    static constexpr std::int64_t kDefaultMid = 10'000;  // 100.00 at a 0.01 tick
    static constexpr double kTickSize = 0.01;            // ticks -> price for telemetry

    explicit SyntheticFlow(OrderBook& book, std::uint64_t seed = 0x9E37'79B9'7F4A'7C15ULL,
                           std::int64_t mid_ticks = kDefaultMid);

    // Generates the next event (does not touch the book).
    FlowEvent next() noexcept;

    // Applies `ev` to the book. Returns the number of fills it produced.
    std::uint64_t apply(const FlowEvent& ev) noexcept;

    std::uint64_t events() const noexcept { return events_; }
    std::uint64_t fills() const noexcept { return fills_; }
    std::uint64_t rejects() const noexcept { return rejects_; }
    std::int64_t mid() const noexcept { return mid_; }
    std::uint32_t tracked() const noexcept { return ring_count_; }

private:
    void push(OrderHandle h) noexcept;
    OrderHandle pop() noexcept;

    OrderBook& book_;
    XorShift64 rng_;
    std::int64_t mid_;
    std::uint32_t ring_capacity_;
    std::unique_ptr<OrderHandle[]> ring_;  // FIFO of handles, allocated once
    std::uint32_t ring_head_{0};
    std::uint32_t ring_count_{0};
    std::uint64_t next_id_{1};
    std::uint64_t events_{0};
    std::uint64_t fills_{0};
    std::uint64_t rejects_{0};
};

}  // namespace nglab::hft
