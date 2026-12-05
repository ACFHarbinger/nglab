// Unit tests for the HFT Native Loop: DOD matcher, latency histogram, TSC
// clock, MetricsBlock v1 shared memory (layout, lifecycle, seqlock) and the
// daemon CLI parser. Self-contained (tests/test_util.hpp); run by ctest.
#include "daemon_cli.hpp"
#include "latency.hpp"
#include "order_book.hpp"
#include "shm_metrics.hpp"
#include "synthetic_flow.hpp"
#include "test_util.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace nglab::hft;
namespace pod = nglab::pod;

namespace {

// Records every fill reported by the matcher.
struct FillLog {
    std::vector<Fill> fills;
    void operator()(const Fill& f) { fills.push_back(f); }
};

std::string unique_shm(const char* tag) {
    return "/nglab_hft_t_" + std::to_string(::getpid()) + "_" + tag;
}

bool shm_exists(const std::string& name) {
    const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
    if (fd >= 0) {
        ::close(fd);
        return true;
    }
    return errno != ENOENT;
}

}  // namespace

// ===========================================================================
// Order book
// ===========================================================================

static void test_empty_book() {
    OrderBook book;
    std::int64_t px = 42;
    CHECK(!book.best_bid(px));
    CHECK(!book.best_ask(px));
    CHECK_EQ(px, std::int64_t{42});
    CHECK_EQ(book.levels(), std::size_t{0});
    CHECK_EQ(book.order_count(), 0u);
    CHECK_EQ(book.match(Side::Bid, 1'000'000, 10), std::int64_t{0});
    CHECK(book.check_invariants());
}

static void test_best_prices_and_greedy_match() {
    // The original test, kept: bids at 100.00 and 100.02, ask at 100.05.
    OrderBook book;
    std::int64_t px = 0;
    CHECK(book.add(Side::Bid, 100'00, 5).status == BookStatus::Ok);
    CHECK(book.add(Side::Bid, 100'02, 3).status == BookStatus::Ok);
    CHECK(book.add(Side::Ask, 100'05, 4).status == BookStatus::Ok);
    CHECK(book.best_bid(px) && px == 100'02);
    CHECK(book.best_ask(px) && px == 100'05);

    // Aggressive ask for 6 @ 100.00 crosses both bids, best price first.
    FillLog log;
    CHECK_EQ(book.match(Side::Ask, 100'00, 6, log), std::int64_t{6});
    CHECK_EQ(log.fills.size(), std::size_t{2});
    if (log.fills.size() == 2) {
        CHECK_EQ(log.fills[0].price, std::int64_t{100'02});
        CHECK_EQ(log.fills[0].qty, std::int64_t{3});
        CHECK_EQ(log.fills[1].price, std::int64_t{100'00});
        CHECK_EQ(log.fills[1].qty, std::int64_t{3});
        CHECK_EQ(log.fills[1].maker_remaining, std::int64_t{2});
    }
    CHECK(book.best_bid(px) && px == 100'00);
    LevelView lv{};
    CHECK(book.level(Side::Bid, 0, lv) && lv.qty == 2 && lv.orders == 1);
    CHECK(book.check_invariants());
}

static void test_price_time_priority() {
    OrderBook book;
    const OrderHandle h1 = book.add(Side::Bid, 100, 5, 1).handle;
    const OrderHandle h2 = book.add(Side::Bid, 100, 5, 2).handle;
    const OrderHandle h3 = book.add(Side::Bid, 100, 5, 3).handle;
    const OrderHandle h4 = book.add(Side::Bid, 101, 2, 4).handle;  // better price, later time
    CHECK(h1.valid() && h2.valid() && h3.valid() && h4.valid());

    FillLog log;
    CHECK_EQ(book.match(Side::Ask, 100, 10, log), std::int64_t{10});
    CHECK_EQ(log.fills.size(), std::size_t{3});
    if (log.fills.size() == 3) {
        // Price priority beats time priority...
        CHECK_EQ(log.fills[0].maker_id, std::uint64_t{4});
        CHECK_EQ(log.fills[0].qty, std::int64_t{2});
        CHECK_EQ(log.fills[0].price, std::int64_t{101});
        CHECK(log.fills[0].maker == h4);
        // ...then FIFO within the level: 1 fully, 2 partially, 3 untouched.
        CHECK_EQ(log.fills[1].maker_id, std::uint64_t{1});
        CHECK_EQ(log.fills[1].qty, std::int64_t{5});
        CHECK_EQ(log.fills[1].maker_remaining, std::int64_t{0});
        CHECK_EQ(log.fills[2].maker_id, std::uint64_t{2});
        CHECK_EQ(log.fills[2].qty, std::int64_t{3});
        CHECK_EQ(log.fills[2].maker_remaining, std::int64_t{2});
    }
    std::int64_t q = 0;
    CHECK(!book.order_qty(h1, q));  // fully filled: handle is stale
    CHECK(book.order_qty(h2, q) && q == 2);
    CHECK(book.order_qty(h3, q) && q == 5);
    LevelView lv{};
    CHECK(book.level(Side::Bid, 0, lv) && lv.price == 100 && lv.qty == 7 && lv.orders == 2);
    CHECK_EQ(book.depth(Side::Bid), 1u);

    // A new order at the same level queues behind 2 and 3.
    book.add(Side::Bid, 100, 1, 5);
    log.fills.clear();
    CHECK_EQ(book.match(Side::Ask, 100, 100, log), std::int64_t{8});
    CHECK_EQ(log.fills.size(), std::size_t{3});
    if (log.fills.size() == 3) {
        CHECK_EQ(log.fills[0].maker_id, std::uint64_t{2});
        CHECK_EQ(log.fills[1].maker_id, std::uint64_t{3});
        CHECK_EQ(log.fills[2].maker_id, std::uint64_t{5});
    }
    CHECK_EQ(book.depth(Side::Bid), 0u);
    CHECK(book.check_invariants());
}

static void test_limit_and_partial_fills() {
    OrderBook book;
    book.add(Side::Ask, 105, 4, 1);
    book.add(Side::Ask, 106, 4, 2);
    book.add(Side::Ask, 108, 4, 3);

    // Limit below the best ask: nothing trades, book unchanged.
    CHECK_EQ(book.match(Side::Bid, 104, 10), std::int64_t{0});
    CHECK_EQ(book.order_count(), 3u);

    // Limit 106: consumes 105 and 106 (8 lots) but not 108; IOC never rests.
    FillLog log;
    CHECK_EQ(book.match(Side::Bid, 106, 10, log), std::int64_t{8});
    CHECK_EQ(log.fills.size(), std::size_t{2});
    std::int64_t px = 0;
    CHECK(book.best_ask(px) && px == 108);
    CHECK(!book.best_bid(px));

    // Partial maker fill: 1 of the 4 lots at 108.
    log.fills.clear();
    CHECK_EQ(book.match(Side::Bid, 200, 1, log), std::int64_t{1});
    CHECK(log.fills.size() == 1 && log.fills[0].maker_remaining == 3);
    LevelView lv{};
    CHECK(book.level(Side::Ask, 0, lv) && lv.qty == 3 && lv.orders == 1);

    // Market order sweeps whatever is left.
    CHECK_EQ(book.match_market(Side::Bid, 100), std::int64_t{3});
    CHECK_EQ(book.levels(), std::size_t{0});
    CHECK(book.check_invariants());
}

static void test_submit_gtc_and_post_only() {
    OrderBook book;
    book.add(Side::Ask, 100, 5, 1);

    // Post-only add refuses to cross; the book is untouched.
    const AddResult cross = book.add(Side::Bid, 100, 1, 2);
    CHECK(cross.status == BookStatus::WouldCross && !cross.handle.valid());
    CHECK(book.add(Side::Bid, 99, 1, 3).status == BookStatus::Ok);

    // GTC: fills 5 at 100, rests the remaining 3 at 101 as the new best bid.
    FillLog log;
    const SubmitResult r = book.submit(Side::Bid, 101, 8, 4, log);
    CHECK_EQ(r.filled, std::int64_t{5});
    CHECK(r.status == BookStatus::Ok && r.resting.valid());
    std::int64_t px = 0;
    CHECK(book.best_bid(px) && px == 101);
    CHECK(!book.best_ask(px));
    std::int64_t q = 0;
    CHECK(book.order_qty(r.resting, q) && q == 3);

    // Fully filled submit returns no resting handle.
    book.add(Side::Ask, 102, 2, 5);
    const SubmitResult full = book.submit(Side::Bid, 102, 2, 6);
    CHECK(full.filled == 2 && !full.resting.valid() && full.status == BookStatus::Ok);
    CHECK(book.check_invariants());
}

static void test_fillable() {
    OrderBook book;
    book.add(Side::Ask, 100, 3);
    book.add(Side::Ask, 101, 4);
    book.add(Side::Ask, 103, 5);
    CHECK_EQ(book.fillable(Side::Bid, 99, 100), std::int64_t{0});
    CHECK_EQ(book.fillable(Side::Bid, 101, 100), std::int64_t{7});
    CHECK_EQ(book.fillable(Side::Bid, 101, 5), std::int64_t{5});
    CHECK_EQ(book.fillable(Side::Bid, std::numeric_limits<std::int64_t>::max(), 100),
             std::int64_t{12});
    CHECK_EQ(book.fillable(Side::Bid, std::numeric_limits<std::int64_t>::min(), 100),
             std::int64_t{0});  // reserved price, as in match()
    CHECK_EQ(book.fillable(Side::Ask, 100, 100), std::int64_t{0});  // no bids
    CHECK_EQ(book.order_count(), 3u);  // read-only
}

static void test_cancel() {
    OrderBook book;
    const OrderHandle a = book.add(Side::Bid, 100, 1, 1).handle;
    const OrderHandle b = book.add(Side::Bid, 100, 2, 2).handle;
    const OrderHandle c = book.add(Side::Bid, 100, 3, 3).handle;
    const OrderHandle deep = book.add(Side::Bid, 95, 1, 4).handle;
    const OrderHandle mid = book.add(Side::Bid, 97, 1, 5).handle;

    // Middle of a FIFO: neighbours relink, aggregate drops.
    CHECK(book.cancel(b));
    CHECK(!book.cancel(b));  // second cancel is a stale no-op
    LevelView lv{};
    CHECK(book.level(Side::Bid, 0, lv) && lv.qty == 4 && lv.orders == 2);
    FillLog log;
    book.match(Side::Ask, 100, 4, log);
    CHECK(log.fills.size() == 2 && log.fills[0].maker_id == 1 && log.fills[1].maker_id == 3);
    CHECK(!book.cancel(a) && !book.cancel(c));  // already filled

    // Emptying a level that is not the touch removes it from the ladder.
    CHECK_EQ(book.depth(Side::Bid), 2u);
    CHECK(book.cancel(deep));
    CHECK_EQ(book.depth(Side::Bid), 1u);
    std::int64_t px = 0;
    CHECK(book.best_bid(px) && px == 97);
    CHECK(book.cancel(mid));
    CHECK(!book.best_bid(px));

    // Invalid and out-of-range handles are refused.
    CHECK(!book.cancel(OrderHandle{}));
    CHECK(!book.cancel(OrderHandle{book.max_orders(), 0}));
    CHECK(book.check_invariants());
}

static void test_stale_handle_after_slot_reuse() {
    OrderBook book;
    const OrderHandle first = book.add(Side::Ask, 100, 1, 1).handle;
    CHECK_EQ(book.match(Side::Bid, 100, 1), std::int64_t{1});  // releases the slot
    const OrderHandle second = book.add(Side::Ask, 100, 1, 2).handle;
    CHECK_EQ(second.index, first.index);  // LIFO free list reuses the hot slot
    CHECK(second.generation != first.generation);
    CHECK(!book.cancel(first));  // must NOT cancel the new order
    std::int64_t q = 0;
    CHECK(book.order_qty(second, q) && q == 1);
    CHECK(book.cancel(second));
    CHECK(book.check_invariants());
}

static void test_pool_exhaustion_and_reuse() {
    OrderBook book(BookConfig{4, 8, false});
    OrderHandle hs[4];
    for (std::int64_t i = 0; i < 4; ++i) {
        const AddResult r = book.add(Side::Bid, 100 - i, 1, static_cast<std::uint64_t>(i));
        CHECK(r.status == BookStatus::Ok);
        hs[i] = r.handle;
    }
    const AddResult full = book.add(Side::Bid, 50, 1);
    CHECK(full.status == BookStatus::OrderPoolFull && !full.handle.valid());
    CHECK_EQ(book.order_count(), 4u);
    CHECK_EQ(book.depth(Side::Bid), 4u);  // no level leaked by the failed add
    CHECK(book.check_invariants());

    CHECK(book.cancel(hs[2]));
    CHECK(book.add(Side::Bid, 50, 1).status == BookStatus::Ok);  // slot reused
    CHECK(book.check_invariants());

    // A GTC whose remainder cannot rest still reports what it filled.
    CHECK(book.add(Side::Ask, 200, 1).status == BookStatus::OrderPoolFull);
    OrderBook small(BookConfig{2, 4, false});
    small.add(Side::Ask, 100, 1);
    small.add(Side::Ask, 101, 1);
    const SubmitResult r = small.submit(Side::Bid, 100, 3);
    CHECK_EQ(r.filled, std::int64_t{1});
    CHECK(r.status == BookStatus::Ok && r.resting.valid());  // the fill freed a slot
    const SubmitResult r2 = small.submit(Side::Bid, 99, 1);
    CHECK(r2.filled == 0 && r2.status == BookStatus::OrderPoolFull && !r2.resting.valid());
    CHECK(small.check_invariants());

    // Level pool exhaustion.
    OrderBook lv(BookConfig{16, 2, false});
    CHECK(lv.add(Side::Bid, 100, 1).status == BookStatus::Ok);
    CHECK(lv.add(Side::Bid, 99, 1).status == BookStatus::Ok);
    CHECK(lv.add(Side::Bid, 98, 1).status == BookStatus::LevelPoolFull);
    CHECK(lv.add(Side::Ask, 105, 1).status == BookStatus::LevelPoolFull);
    CHECK(lv.add(Side::Bid, 100, 1).status == BookStatus::Ok);  // existing level is fine
    CHECK_EQ(lv.order_count(), 3u);
    CHECK(lv.check_invariants());

    // Capacities are validated at construction.
    bool threw = false;
    try {
        OrderBook bad(BookConfig{0, 1, false});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

static void test_invalid_inputs() {
    OrderBook book;
    CHECK(book.add(Side::Bid, 100, 0).status == BookStatus::InvalidQty);
    CHECK(book.add(Side::Bid, 100, -5).status == BookStatus::InvalidQty);
    CHECK(book.add(Side::Bid, std::numeric_limits<std::int64_t>::min(), 1).status ==
          BookStatus::InvalidPrice);
    CHECK(book.submit(Side::Ask, 100, 0).status == BookStatus::InvalidQty);
    CHECK_EQ(book.match(Side::Bid, 100, -1), std::int64_t{0});
    CHECK_EQ(book.match(Side::Bid, std::numeric_limits<std::int64_t>::min(), 1), std::int64_t{0});
    // Negative tick prices are legal (spreads, some futures).
    CHECK(book.add(Side::Bid, -5, 1).status == BookStatus::Ok);
    CHECK(book.add(Side::Ask, -3, 1).status == BookStatus::Ok);
    CHECK_EQ(book.match(Side::Bid, -3, 1), std::int64_t{1});
    // Aggregate overflow at one level is refused, not wrapped.
    const std::int64_t big = std::numeric_limits<std::int64_t>::max() - 1;
    CHECK(book.add(Side::Ask, 500, big).status == BookStatus::Ok);
    CHECK(book.add(Side::Ask, 500, 2).status == BookStatus::QtyOverflow);
    CHECK(book.check_invariants());
    CHECK(std::string(to_string(BookStatus::WouldCross)).size() > 0);
}

static void test_ladder_ordering() {
    OrderBook book(BookConfig{4096, 1024, false});
    XorShift64 rng(7);
    for (int i = 0; i < 2000; ++i) {
        const auto off = static_cast<std::int64_t>(1 + rng.below(300));
        const bool bid = rng.below(2) == 0;
        book.add(bid ? Side::Bid : Side::Ask, bid ? 10'000 - off : 10'000 + off,
                 static_cast<std::int64_t>(1 + rng.below(9)));
    }
    const char* why = nullptr;
    CHECK(book.check_invariants(&why));
    LevelView prev{}, cur{};
    for (std::uint32_t i = 1; i < book.depth(Side::Bid); ++i) {
        book.level(Side::Bid, i - 1, prev);
        book.level(Side::Bid, i, cur);
        CHECK(prev.price > cur.price);
    }
    for (std::uint32_t i = 1; i < book.depth(Side::Ask); ++i) {
        book.level(Side::Ask, i - 1, prev);
        book.level(Side::Ask, i, cur);
        CHECK(prev.price < cur.price);
    }
}

static void test_pod_side_mapping() {
    CHECK(to_book_side(pod::Side::SIDE_BUY) == Side::Bid);
    CHECK(to_book_side(pod::Side::SIDE_SELL) == Side::Ask);
    CHECK(!to_book_side(pod::Side::SIDE_UNSPECIFIED).has_value());
    CHECK(!to_book_side(static_cast<pod::Side>(9)).has_value());
}

// Reference price-time book (std::map + std::deque) for differential testing.
class ReferenceBook {
public:
    struct Exec {
        std::uint64_t id;
        std::int64_t price;
        std::int64_t qty;
        bool operator==(const Exec&) const = default;
    };

    std::vector<Exec> match(Side taker, std::int64_t limit, std::int64_t qty) {
        std::vector<Exec> out;
        auto sweep = [&](auto& side_map, auto crosses) {
            while (qty > 0 && !side_map.empty() && crosses(side_map.begin()->first)) {
                auto& q = side_map.begin()->second;
                while (qty > 0 && !q.empty()) {
                    const std::int64_t take = std::min(q.front().qty, qty);
                    out.push_back({q.front().id, side_map.begin()->first, take});
                    q.front().qty -= take;
                    qty -= take;
                    if (q.front().qty == 0) {
                        live_.erase(q.front().id);
                        q.pop_front();
                    }
                }
                if (q.empty()) side_map.erase(side_map.begin());
            }
        };
        if (taker == Side::Bid) {
            sweep(asks_, [limit](std::int64_t p) { return p <= limit; });
        } else {
            sweep(bids_, [limit](std::int64_t p) { return p >= limit; });
        }
        rem_ = qty;
        return out;
    }

    void rest(Side side, std::int64_t price, std::int64_t qty, std::uint64_t id) {
        if (side == Side::Bid) bids_[price].push_back({id, qty}); else asks_[price].push_back({id, qty});
        live_[id] = {side, price};
    }

    bool cancel(std::uint64_t id) {
        const auto it = live_.find(id);
        if (it == live_.end()) return false;
        auto erase_from = [&](auto& side_map) {
            auto lvl = side_map.find(it->second.second);
            auto& q = lvl->second;
            q.erase(std::find_if(q.begin(), q.end(), [id](const Order& o) { return o.id == id; }));
            if (q.empty()) side_map.erase(lvl);
        };
        if (it->second.first == Side::Bid) erase_from(bids_); else erase_from(asks_);
        live_.erase(it);
        return true;
    }

    bool best(Side side, std::int64_t& px) const {
        if (side == Side::Bid) {
            if (bids_.empty()) return false;
            px = bids_.begin()->first;
        } else {
            if (asks_.empty()) return false;
            px = asks_.begin()->first;
        }
        return true;
    }

    std::int64_t last_remaining() const { return rem_; }
    std::size_t live() const { return live_.size(); }

private:
    struct Order {
        std::uint64_t id;
        std::int64_t qty;
    };
    std::map<std::int64_t, std::deque<Order>, std::greater<>> bids_;
    std::map<std::int64_t, std::deque<Order>> asks_;
    std::map<std::uint64_t, std::pair<Side, std::int64_t>> live_;
    std::int64_t rem_{0};
};

static void test_differential_against_reference() {
    OrderBook book(BookConfig{1u << 14, 1u << 10, false});
    ReferenceBook ref;
    XorShift64 rng(12345);
    std::vector<std::pair<OrderHandle, std::uint64_t>> resting;  // may hold stale entries
    std::uint64_t next_id = 1;
    std::int64_t mid = 1'000;
    int mismatches = 0;
    const char* why = nullptr;

    for (int step = 0; step < 100'000 && mismatches == 0; ++step) {
        if (step % 97 == 0) mid += static_cast<std::int64_t>(rng.below(5)) - 2;
        const std::uint32_t roll = rng.below(100);
        const Side side = rng.below(2) == 0 ? Side::Bid : Side::Ask;
        const std::int64_t dir = side == Side::Bid ? -1 : 1;
        if (roll < 50 && resting.size() < 3000) {
            // GTC limit around the mid (sometimes marketable).
            const std::int64_t price = mid + dir * (static_cast<std::int64_t>(rng.below(12)) - 2);
            const auto qty = static_cast<std::int64_t>(1 + rng.below(8));
            const std::uint64_t id = next_id++;
            std::vector<ReferenceBook::Exec> got;
            const SubmitResult r = book.submit(side, price, qty, id, [&](const Fill& f) {
                got.push_back({f.maker_id, f.price, f.qty});
            });
            const auto want = ref.match(side, price, qty);
            if (ref.last_remaining() > 0) ref.rest(side, price, ref.last_remaining(), id);
            if (got != want || r.filled != qty - ref.last_remaining()) ++mismatches;
            if (r.resting.valid()) resting.emplace_back(r.resting, id);
        } else if (roll < 80 && !resting.empty()) {
            const std::size_t k = rng.below(static_cast<std::uint32_t>(resting.size()));
            const auto [h, id] = resting[k];
            resting[k] = resting.back();
            resting.pop_back();
            if (book.cancel(h) != ref.cancel(id)) ++mismatches;
        } else {
            const std::int64_t limit = mid - dir * static_cast<std::int64_t>(rng.below(6));
            const auto qty = static_cast<std::int64_t>(1 + rng.below(25));
            std::vector<ReferenceBook::Exec> got;
            const std::int64_t filled = book.match(side, limit, qty, [&](const Fill& f) {
                got.push_back({f.maker_id, f.price, f.qty});
            });
            const auto want = ref.match(side, limit, qty);
            if (got != want || filled != qty - ref.last_remaining()) ++mismatches;
        }
        std::int64_t a = 0, b = 0;
        const bool hb = book.best_bid(a), rb = ref.best(Side::Bid, b);
        if (hb != rb || (hb && a != b)) ++mismatches;
        const bool ha = book.best_ask(a), ra = ref.best(Side::Ask, b);
        if (ha != ra || (ha && a != b)) ++mismatches;
        if (book.order_count() != ref.live()) ++mismatches;
        if (step % 1000 == 0 && !book.check_invariants(&why)) ++mismatches;
        if (mismatches != 0) std::fprintf(stderr, "differential mismatch at step %d\n", step);
    }
    CHECK_EQ(mismatches, 0);
    CHECK(book.check_invariants(&why));
}

static void test_synthetic_flow_soak() {
    OrderBook book(BookConfig{2048, 1024, false});
    SyntheticFlow flow(book, 99);
    const char* why = nullptr;
    bool ok = true;
    for (int i = 0; i < 200'000 && ok; ++i) {
        flow.apply(flow.next());
        if (i % 5000 == 0) ok = book.check_invariants(&why);
    }
    if (!ok) std::fprintf(stderr, "invariant: %s\n", why);
    CHECK(ok);
    CHECK(book.check_invariants(&why));
    CHECK_EQ(flow.events(), std::uint64_t{200'000});
    CHECK(flow.fills() > 0);
    CHECK_EQ(flow.rejects(), std::uint64_t{0});  // bounded generator never exhausts pools
    CHECK(book.order_count() <= flow.tracked());
}

static void test_layout_constants() {
    // Runtime echo of the compile-time guards (the static_asserts in
    // shm_metrics.hpp and nglab_pod.hpp are the real enforcement).
    CHECK_EQ(sizeof(MetricsBlockV1), std::size_t{384});
    CHECK_EQ(alignof(MetricsBlockV1), std::size_t{64});
    CHECK_EQ(offsetof(MetricsBlockV1, seq), std::size_t{16});
    CHECK_EQ(offsetof(MetricsBlockV1, latency_hist), std::size_t{96});
    CHECK_EQ(offsetof(MetricsBlockV1, reserved), std::size_t{352});
    CHECK_EQ(sizeof(detail::OrderNode), std::size_t{32});
    char magic[8];
    std::memcpy(magic, &pod::kMetricsMagic, 8);
    CHECK(std::memcmp(magic, "NGLABHFT", 8) == 0);
}

// ===========================================================================
// Latency histogram + TSC
// ===========================================================================

static void test_histogram_percentiles() {
    LatencyHistogram h;
    CHECK_EQ(h.p50(), std::uint64_t{0});  // empty
    h.record(0);
    CHECK_EQ(h.bucket(0), std::uint64_t{1});
    CHECK_EQ(h.p50(), std::uint64_t{0});  // bucket 0 upper bound clamped to max = 0
    h.reset();

    for (std::uint64_t ns = 1; ns <= 1000; ++ns) h.record(ns);
    CHECK_EQ(h.count(), std::uint64_t{1000});
    CHECK_EQ(h.bucket(0), std::uint64_t{1});    // {1}
    CHECK_EQ(h.bucket(1), std::uint64_t{2});    // {2,3}
    CHECK_EQ(h.bucket(8), std::uint64_t{256});  // [256, 512)
    CHECK_EQ(h.bucket(9), std::uint64_t{489});  // [512, 1000]
    CHECK_EQ(h.p50(), std::uint64_t{511});      // rank 500 -> bucket 8 -> 2^9 - 1
    CHECK_EQ(h.p99(), std::uint64_t{1000});     // bucket 9 upper 1023 clamped to max
    CHECK_EQ(h.max_ns(), std::uint64_t{1000});
    CHECK_EQ(h.percentile_ppm(1), std::uint64_t{1});  // rank 1 -> bucket 0 -> 1

    h.reset();
    for (int i = 0; i < 99; ++i) h.record(100);
    h.record(1'000'000);
    CHECK_EQ(h.p50(), std::uint64_t{127});
    CHECK_EQ(h.p99(), std::uint64_t{127});  // rank 99 is still a 100 ns sample
    CHECK_EQ(h.percentile_ppm(1'000'000), std::uint64_t{1'000'000});
    h.record(1'000'000);  // 101 samples: rank(p99) = ceil(99.99) = 100 -> 1 ms bucket
    CHECK_EQ(h.p99(), std::uint64_t{1'000'000});

    h.reset();
    h.record(std::uint64_t{1} << 40);  // >= 2^32 lands in the open top bucket
    CHECK_EQ(h.bucket(31), std::uint64_t{1});
    CHECK_EQ(h.p50(), std::uint64_t{1} << 40);

    // Property: estimate >= exact nearest-rank percentile and < 2x + 1.
    XorShift64 rng(3);
    bool bounded = true;
    for (int trial = 0; trial < 200 && bounded; ++trial) {
        h.reset();
        std::vector<std::uint64_t> xs(1 + rng.below(500));
        for (auto& x : xs) {
            x = rng.next() >> (32 + rng.below(32));  // < 2^32 ns, many octaves
            h.record(x);
        }
        std::sort(xs.begin(), xs.end());
        for (const std::uint32_t ppm : {500'000u, 900'000u, 990'000u, 999'000u}) {
            const std::uint64_t n = xs.size();
            const std::uint64_t rank = std::max<std::uint64_t>(1, (n * ppm + 999'999) / 1'000'000);
            const std::uint64_t exact = xs[rank - 1];
            const std::uint64_t est = h.percentile_ppm(ppm);
            if (est < exact || est > 2 * exact + 1) bounded = false;
        }
    }
    CHECK(bounded);
}

static void test_snapshot_from_histogram() {
    LatencyHistogram h;
    for (std::uint64_t ns : {10u, 20u, 40u, 80u, 5000u}) h.record(ns);
    MetricsSnapshot s;
    s.set_latency(h);
    CHECK_EQ(s.p50_latency_ns, h.p50());
    CHECK_EQ(s.p99_latency_ns, h.p99());
    CHECK_EQ(s.max_latency_ns, std::uint64_t{5000});
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) {
        CHECK_EQ(s.latency_hist[i], h.bucket(i));
        total += s.latency_hist[i];
    }
    CHECK_EQ(total, std::uint64_t{5});
    s.stamp_now();
    CHECK(s.last_write_tsc != 0);
    const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    CHECK(s.last_write_unix_nanos > now - 5'000'000'000LL &&
          s.last_write_unix_nanos <= now + 5'000'000'000LL);
}

static void test_tsc_clock() {
    const TscClock clock = TscClock::calibrate(std::chrono::milliseconds(5));
    CHECK(clock.ns_per_tick() > 0.0);
    CHECK(clock.hardware() == (kHasRdtsc && cpu_has_invariant_tsc()));
    const std::int64_t t0 = clock.begin();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const std::int64_t t1 = clock.end();
    const std::uint64_t ns = clock.to_ns(t1 - t0);
    CHECK(ns >= 1'500'000 && ns < 2'000'000'000);  // ~2 ms, generous upper bound
    CHECK_EQ(clock.to_ns(-5), std::uint64_t{0});
    const std::int64_t a = read_tsc();
    const std::int64_t b = read_tsc();
    CHECK(b >= a);
    const TscClock steady = TscClock::steady();
    CHECK(!steady.hardware() && steady.ns_per_tick() == 1.0);
}

// ===========================================================================
// Shared memory: MetricsBlock v1
// ===========================================================================

static void test_writer_header_and_lifecycle() {
    const std::string name = unique_shm("hdr");
    {
        ShmMetricsWriter w(name);
        CHECK(shm_exists(name));

        // Inspect the raw segment through an independent read-only mapping.
        const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
        CHECK(fd >= 0);
        struct stat st{};
        CHECK(::fstat(fd, &st) == 0 && st.st_size == 384);
        void* p = ::mmap(nullptr, 384, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        CHECK(p != MAP_FAILED);
        if (p != MAP_FAILED) {
            const auto* bytes = static_cast<const unsigned char*>(p);
            CHECK(std::memcmp(bytes, "NGLABHFT", 8) == 0);
            std::uint32_t version = 0, size = 0;
            std::uint64_t seq = 99;
            std::memcpy(&version, bytes + 8, 4);
            std::memcpy(&size, bytes + 12, 4);
            std::memcpy(&seq, bytes + 16, 8);
            CHECK_EQ(version, 1u);
            CHECK_EQ(size, 384u);
            CHECK_EQ(seq, std::uint64_t{0});
            bool zero = true;
            for (std::size_t i = 24; i < 384; ++i) zero = zero && bytes[i] == 0;
            CHECK(zero);  // payload and reserved start zeroed

            MetricsSnapshot s;
            s.ticks_processed = 7;
            s.best_bid = 100.25;
            s.latency_hist[31] = 3;
            w.publish(s);
            std::memcpy(&seq, bytes + 16, 8);
            CHECK_EQ(seq, std::uint64_t{2});
            std::uint64_t ticks = 0, b31 = 0;
            double bid = 0;
            std::memcpy(&ticks, bytes + 24, 8);
            std::memcpy(&bid, bytes + 80, 8);
            std::memcpy(&b31, bytes + 96 + 31 * 8, 8);
            CHECK_EQ(ticks, std::uint64_t{7});
            CHECK_EQ(bid, 100.25);
            CHECK_EQ(b31, std::uint64_t{3});
            ::munmap(p, 384);
        }
    }
    CHECK(!shm_exists(name));  // destructor unlinked it
}

static void test_writer_replaces_stale_segment() {
    const std::string name = unique_shm("stale");
    // A crashed writer's leftover: wrong size, garbage contents.
    const int fd = ::shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
    CHECK(fd >= 0);
    CHECK(::ftruncate(fd, 100) == 0);
    CHECK(::write(fd, "garbage", 7) == 7);
    ::close(fd);
    {
        ShmMetricsWriter w(name);
        ShmMetricsReader r;
        CHECK(r.attach(name) == AttachStatus::Ok);
        MetricsSnapshot s;
        CHECK(r.read(s));
        CHECK(s == MetricsSnapshot{});
    }
    CHECK(!shm_exists(name));

    bool threw = false;
    try {
        ShmMetricsWriter bad("no-leading-slash");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

static void test_reader_attach_states() {
    const std::string name = unique_shm("rd");
    ShmMetricsReader r;
    CHECK(r.attach(name) == AttachStatus::NotFound);
    CHECK(r.attach("bad name") == AttachStatus::Error);

    // Created but not yet sized: not ready.
    int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    CHECK(r.attach(name) == AttachStatus::NotReady);
    // Sized, magic still 0: not ready.
    CHECK(::ftruncate(fd, 384) == 0);
    CHECK(r.attach(name) == AttachStatus::NotReady);
    CHECK(!r.attached());

    void* p = ::mmap(nullptr, 384, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    CHECK(p != MAP_FAILED);
    if (p != MAP_FAILED) {
        auto* bytes = static_cast<unsigned char*>(p);
        const std::uint32_t v1 = 1, v2 = 2, size384 = 384, size512 = 512;
        const std::uint64_t wrong_magic = 0x1122334455667788ULL;
        // Wrong magic.
        std::memcpy(bytes + 8, &v1, 4);
        std::memcpy(bytes + 12, &size384, 4);
        std::memcpy(bytes, &wrong_magic, 8);
        CHECK(r.attach(name) == AttachStatus::Incompatible);
        // Right magic, future layout_version.
        std::memcpy(bytes, &pod::kMetricsMagic, 8);
        std::memcpy(bytes + 8, &v2, 4);
        CHECK(r.attach(name) == AttachStatus::Incompatible);
        // Right magic and version, wrong block_size.
        std::memcpy(bytes + 8, &v1, 4);
        std::memcpy(bytes + 12, &size512, 4);
        CHECK(r.attach(name) == AttachStatus::Incompatible);
        CHECK(!r.attached());
        // All good.
        std::memcpy(bytes + 12, &size384, 4);
        CHECK(r.attach(name) == AttachStatus::Ok);
        CHECK(r.attached());
        ::munmap(p, 384);
    }
    ::shm_unlink(name.c_str());

    // Reader step 4: the mapping survives unlink and keeps the last values.
    MetricsSnapshot s;
    CHECK(r.read(s));
    r.detach();
    CHECK(!r.read(s));
}

static void test_seqlock_round_trip_and_busy() {
    MetricsBlockV1 block{};
    CHECK(validate_header(block) == HeaderStatus::NotReady);
    init_block(block);
    CHECK(validate_header(block) == HeaderStatus::Ok);

    MetricsSnapshot in;
    in.ticks_processed = 42;
    in.orders_matched = 21;
    in.p50_latency_ns = 30;
    in.p99_latency_ns = 70;
    in.max_latency_ns = 900;
    in.last_write_tsc = 123456789;
    in.last_write_unix_nanos = 1'700'000'000'000'000'000LL;
    in.best_bid = 100.02;
    in.best_ask = 100.05;
    for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) in.latency_hist[i] = i * i;
    seqlock_publish(block, in);
    seqlock_publish(block, in);

    MetricsSnapshot out;
    std::uint64_t seq = 0;
    CHECK(seqlock_read(block, out, &seq));
    CHECK(out == in);
    CHECK_EQ(seq, std::uint64_t{4});

    // A writer stuck mid-publish (odd seq) makes the reader report "busy".
    block.seq = 5;
    CHECK(!seqlock_read(block, out, &seq, 8));
}

static void test_seqlock_no_tear_concurrent_writer() {
    // One writer thread publishes snapshots whose every word derives from a
    // counter k; the reader (a separate mapping of the same segment) must
    // only ever see internally consistent snapshots with non-decreasing k.
    const std::string name = unique_shm("tear");
    ShmMetricsWriter writer(name);
    ShmMetricsReader reader;
    CHECK(reader.attach(name) == AttachStatus::Ok);

    constexpr std::uint64_t kPublishes = 200'000;
    std::atomic<bool> done{false};
    std::thread t([&] {
        MetricsSnapshot s;
        for (std::uint64_t k = 1; k <= kPublishes; ++k) {
            s.ticks_processed = k;
            s.orders_matched = 2 * k;
            s.p50_latency_ns = 3 * k;
            s.p99_latency_ns = 4 * k;
            s.max_latency_ns = 5 * k;
            s.last_write_tsc = static_cast<std::int64_t>(6 * k);
            s.last_write_unix_nanos = static_cast<std::int64_t>(7 * k);
            s.best_bid = static_cast<double>(k);
            s.best_ask = static_cast<double>(k) + 0.5;
            for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) s.latency_hist[i] = k + i;
            writer.publish(s);
        }
        done.store(true, std::memory_order_release);
    });

    std::uint64_t reads = 0, torn = 0, regressions = 0, last_k = 0, last_seq = 0;
    MetricsSnapshot s;
    std::uint64_t seq = 0;
    while (!done.load(std::memory_order_acquire)) {
        if (!reader.read(s, &seq, 1 << 16)) continue;
        ++reads;
        const std::uint64_t k = s.ticks_processed;
        bool ok = s.orders_matched == 2 * k && s.p50_latency_ns == 3 * k &&
                  s.p99_latency_ns == 4 * k && s.max_latency_ns == 5 * k &&
                  s.last_write_tsc == static_cast<std::int64_t>(6 * k) &&
                  s.last_write_unix_nanos == static_cast<std::int64_t>(7 * k) &&
                  s.best_bid == static_cast<double>(k) &&
                  s.best_ask == static_cast<double>(k) + 0.5 && (seq & 1u) == 0 &&
                  seq == 2 * k;
        for (std::size_t i = 0; i < pod::kLatencyBuckets; ++i) {
            ok = ok && s.latency_hist[i] == k + i;
        }
        if (k == 0) ok = seq == 0 && s == MetricsSnapshot{};  // before the first publish
        if (!ok) ++torn;
        if (k < last_k || seq < last_seq) ++regressions;
        last_k = k;
        last_seq = seq;
    }
    t.join();
    CHECK(reader.read(s, &seq));
    CHECK_EQ(s.ticks_processed, kPublishes);
    CHECK_EQ(seq, 2 * kPublishes);
    CHECK(reads > 0);
    CHECK_EQ(torn, std::uint64_t{0});
    CHECK_EQ(regressions, std::uint64_t{0});
    std::printf("    seqlock: %llu concurrent stable reads, %llu torn\n",
                static_cast<unsigned long long>(reads), static_cast<unsigned long long>(torn));
}

// ===========================================================================
// Daemon CLI
// ===========================================================================

static ParseResult parse(const std::vector<const char*>& args) {
    std::vector<const char*> argv{"hft_daemon"};
    argv.insert(argv.end(), args.begin(), args.end());
    return parse_daemon_args(static_cast<int>(argv.size()), argv.data());
}

static void test_daemon_cli() {
    ParseResult r = parse({});
    CHECK(r.status == ParseStatus::Ok);
    CHECK_EQ(r.options.shm_name, std::string("/nglab_hft_metrics"));
    CHECK_EQ(r.options.iters, std::uint64_t{100});
    CHECK(!r.options.spin);
    CHECK_EQ(r.options.cpu, -1);

    r = parse({"--shm=/nglab_x", "--iters=50"});
    CHECK(r.status == ParseStatus::Ok && r.options.shm_name == "/nglab_x" && r.options.iters == 50);
    r = parse({"--spin", "--cpu=3"});
    CHECK(r.status == ParseStatus::Ok && r.options.spin && r.options.cpu == 3);
    CHECK(parse({"--help"}).status == ParseStatus::Help);
    CHECK(parse({"-h"}).status == ParseStatus::Help);

    const std::vector<std::vector<const char*>> bad_args{
        {"--iters=5", "--spin"},
        {"--spin", "--iters=5"},
        {"--iters="},
        {"--iters=abc"},
        {"--iters=-1"},
        {"--iters=99999999999999999999999"},
        {"--shm=noslash"},
        {"--shm=/a/b"},
        {"--shm=/"},
        {"--cpu=x"},
        {"--port=1"},
        {"--spin=1"},
    };
    for (const auto& bad : bad_args) {
        const ParseResult e = parse(bad);
        CHECK(e.status == ParseStatus::UsageError && !e.error.empty());
    }
    CHECK(std::string(daemon_usage()).find("--spin") != std::string::npos);
    CHECK(valid_shm_name("/nglab_hft_metrics"));
    CHECK(!valid_shm_name(std::string(1, '/') + std::string(255, 'a')));
}

int main() {
    RUN_TEST(test_empty_book);
    RUN_TEST(test_best_prices_and_greedy_match);
    RUN_TEST(test_price_time_priority);
    RUN_TEST(test_limit_and_partial_fills);
    RUN_TEST(test_submit_gtc_and_post_only);
    RUN_TEST(test_fillable);
    RUN_TEST(test_cancel);
    RUN_TEST(test_stale_handle_after_slot_reuse);
    RUN_TEST(test_pool_exhaustion_and_reuse);
    RUN_TEST(test_invalid_inputs);
    RUN_TEST(test_ladder_ordering);
    RUN_TEST(test_pod_side_mapping);
    RUN_TEST(test_differential_against_reference);
    RUN_TEST(test_synthetic_flow_soak);
    RUN_TEST(test_layout_constants);
    RUN_TEST(test_histogram_percentiles);
    RUN_TEST(test_snapshot_from_histogram);
    RUN_TEST(test_tsc_clock);
    RUN_TEST(test_writer_header_and_lifecycle);
    RUN_TEST(test_writer_replaces_stale_segment);
    RUN_TEST(test_reader_attach_states);
    RUN_TEST(test_seqlock_round_trip_and_busy);
    RUN_TEST(test_seqlock_no_tear_concurrent_writer);
    RUN_TEST(test_daemon_cli);
    return nglab::test::finish("hft_tests");
}
