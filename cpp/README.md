# HFT Native Loop (C++): Tier 1 / Hot Path

The C++ "HFT Native Loop" is an independent native daemon for ultra-low-latency execution and raw
order-book matching. It uses **Data-Oriented Design (DOD)** to keep the hot path free of heap
allocation, syscalls and pointer chasing, and it publishes telemetry **directly to RAM via POSIX
shared memory** for the Rust hub to read zero-copy.

> **Language mandate:** all ultra-low-latency / HFT-venue work is **C++**. IPC to Rust is shared
> memory only, never sockets. See [`moon/roadmaps/hft_cpp.md`](../moon/roadmaps/hft_cpp.md) and
> the normative contract in [ADR-0013](../docs/adr/0013-polyglot-ipc-contracts.md) §3.

## Layout

```
cpp/
├── CMakeLists.txt            # C++20, -O3 -march=native, IPO/LTO, strict warnings
├── include/
│   ├── nglab_pod.hpp         # POD mirrors of proto/nglab/v1 + MetricsBlockV1 (schema contract)
│   ├── arena.hpp             # pre-faulted, cache-line-aligned arena (THP / MAP_HUGETLB)
│   ├── order_book.hpp        # DOD matcher: SoA levels, u32 handles, price-time priority
│   ├── latency.hpp           # TSC clock + log2 latency histogram
│   ├── shm_metrics.hpp       # MetricsBlock v1 writer, seqlock, reference reader
│   ├── synthetic_flow.hpp    # deterministic order flow that drives the daemon
│   └── daemon_cli.hpp        # hft_daemon argument parsing
├── src/                      # implementations + main.cpp (hft_daemon)
└── tests/
    ├── test_util.hpp         # tiny self-contained test harness
    ├── test_hft.cpp          # matcher, histogram, TSC, shm layout/lifecycle/seqlock, CLI
    ├── test_alloc.cpp        # proves zero heap allocations in the steady-state hot loop
    ├── test_daemon.cpp       # spawns the real hft_daemon (exit codes, signals, cleanup)
    └── bench_hft.cpp         # hft_bench micro-benchmark (NGLAB_BUILD_BENCH=ON)
```

## Build, run, test

```bash
just hft::build                 # Release build in cpp/build (git-ignored)
just hft::run --iters=1000      # publish 1000 snapshots into /nglab_hft_metrics, then exit
just hft::run --spin --cpu=3    # busy-spin on CPU 3 until SIGTERM/SIGINT
just hft::test                  # Debug build + ctest
just hft::test-asan             # ASan + UBSan build + ctest
just hft::bench --cpu=3         # Release build + hft_bench (p50/p99 per add/match/cancel)
```

Set `NGLAB_HFT_BUILD_DIR=/abs/path` to build out of tree. Plain CMake works too:

```bash
cmake -S cpp -B target/cpp -DCMAKE_BUILD_TYPE=Release -DNGLAB_BUILD_BENCH=ON
cmake --build target/cpp -j && ctest --test-dir target/cpp --output-on-failure
```

Options: `NGLAB_BUILD_TESTS` (ON), `NGLAB_BUILD_BENCH` (OFF), `NGLAB_NATIVE_ARCH` (ON),
`NGLAB_LTO` (ON), `NGLAB_WERROR` (OFF). Everything is self-contained, with no external test or
benchmark framework, so the tree builds and tests offline. The repo-root `CMakeLists.txt` also adds
this directory (`cmake -S . -B build`).

## The DOD matcher (`order_book.hpp`)

- **Struct-of-arrays price levels.** Each side has a sorted ladder of contiguous `int64` keys plus a
  parallel `u32` level-handle array. The best level sits at the **back**, so consuming the touch
  is an O(1) pop. Per-level price, aggregate quantity, FIFO head/tail, order count and side live in
  separate arrays indexed by the level handle. Keys are `price` for bids and `-price` for asks, so
  "this level crosses the incoming order" is the same `key >= threshold` comparison on both sides.
- **Order pool.** Orders are 32-byte hot nodes (two per cache line, never straddling one) in one
  contiguous pool. They link with `u32` indices, not pointers. A LIFO free list reuses the most
  recently released, cache-hot slot. An `OrderHandle` is `{u32 index, u32 generation}`, and the
  generation makes a stale handle (order already filled or cancelled, slot since reused) harmless.
- **No allocation in steady state.** All arrays are carved from one 64-byte-aligned `Arena`
  reserved and pre-faulted at construction. `add`, `cancel`, `match`, `match_market`, `submit`,
  latency recording and the shm publish never allocate, throw, lock or make a syscall
  (`hft_alloc_tests` replaces `operator new` to prove it).
- **Price-time priority.** The best price fills first, then FIFO within a level. API:
  `add` (post-only; rejects `WouldCross`), `match` (IOC with limit), `match_market`, `submit`
  (GTC: match, then rest the remainder), `cancel`, `fillable` (FOK pre-check), `best_bid` /
  `best_ask`, `level(side, i)`. Fills go to a caller-supplied sink with no `std::function` and no
  allocation.
- **Prefetch.** When a taker will run past the current level, the next level's hot words and its
  head order are prefetched while the current level is consumed. The next FIFO node is prefetched
  while walking a level.
- **Prices** are integer ticks (exact comparisons). Conversion to the `double` prices of the IPC
  contract happens at the edge. `INT64_MIN` is reserved.

**Capacity limits** (`BookConfig`, fixed at construction; defaults 65,536 orders / 4,096 levels,
about 2.2 MiB):

| Limit | Behaviour when exceeded |
| :--- | :--- |
| `max_orders` resting orders (≤ 2^32 − 2) | `add`/`submit` return `OrderPoolFull`. The book is unchanged; `submit` still reports what it filled |
| `max_levels` distinct prices, both sides together (≤ 2^32 − 2) | `add`/`submit` return `LevelPoolFull`. Joining an existing level still works |
| level aggregate quantity > `INT64_MAX` | `QtyOverflow` |

Matching and cancelling never need capacity, so they always succeed. Complexity: best price O(1);
cancel O(1) unless it empties a level (then O(d)); add O(d), where d is the number of levels better
than the order's price (small near the touch); match O(levels consumed + orders filled).

## Shared-memory contract (summary of ADR-0013 §3)

- **Segment:** POSIX shm, default `/nglab_hft_metrics` (`/dev/shm/nglab_hft_metrics`), **384
  bytes**, single writer (`hft_daemon`) and any number of read-only readers (the Rust hub).
  Little-endian, 64-byte aligned.
- **Layout (`nglab::pod::MetricsBlockV1`):** `magic` u64 @0 = `"NGLABHFT"`, `layout_version` u32
  @8 = 1, `block_size` u32 @12 = 384, `seq` u64 @16 (seqlock), then 8-byte payload words:
  `ticks_processed` @24, `orders_matched` @32, `p50_latency_ns` @40, `p99_latency_ns` @48,
  `max_latency_ns` @56, `last_write_tsc` i64 @64, `last_write_unix_nanos` i64 @72, `best_bid` f64
  @80, `best_ask` f64 @88, `latency_hist` u64[32] @96, `reserved` u8[32] @352. Every offset, size
  and type is `static_assert`ed in `shm_metrics.hpp`.
- **Writer lifecycle:** `shm_unlink` (ignore `ENOENT`), then `shm_open(O_CREAT|O_EXCL|O_RDWR,
  0600)`, `ftruncate(384)`, `mmap`. Write the header and a zero payload, then store `magic` with
  **release**. Each publish is a seqlock write (`seq` odd, release fence, relaxed payload stores,
  `seq` even with release). On exit (SIGTERM/SIGINT or `--iters` done): `munmap`, `close`,
  `shm_unlink`, status 0.
- **Reader:** `shm_open(O_RDONLY)`; `fstat` (size < 384 means not ready); `mmap(PROT_READ)`;
  acquire-load `magic` (0 means not ready; any mismatch of magic, version or size means refuse).
  Then seqlock-read: `s1` acquire, which must be even; relaxed payload loads; acquire fence; `s2`
  relaxed; retry if `s1 != s2`, bounded at about 64 spins. `ShmMetricsReader` is the C++ reference
  implementation.
- **Telemetry semantics:** `ticks_processed` = book events processed; `orders_matched` = maker
  fills; `latency_hist` = cumulative log2 buckets of per-operation latency, timer overhead included (bucket `i` =
  `[2^i, 2^(i+1))` ns); p50/p99 are derived from the histogram (bucket upper bound, clamped to the
  exact max, so they never under-report below 2^32 ns); `last_write_tsc` = raw `__rdtsc()` on
  x86-64 (steady_clock ns elsewhere); `last_write_unix_nanos` = `CLOCK_REALTIME`; `best_bid` /
  `best_ask` = ticks × 0.01, or 0.0 when the side is empty.
- **Daemon CLI:** `hft_daemon [--shm=<name>] [--iters=N | --spin] [--cpu=<n>]`. `--iters=100` is
  the default; `--iters` with `--spin` is a usage error. Exit codes: 0 = clean (after unlinking the
  segment), 1 = segment cannot be created/mapped or `--cpu` pinning failed, 2 = usage error. Logs
  go to stderr. `--cpu` is an addition to the ADR CLI.

Until an order-entry channel into the C++ tier exists (the v1 contract is telemetry only), the
daemon drives its matcher with `SyntheticFlow`, a deterministic random-walk mix of GTC limits,
cancels and marketable IOCs, and times every book operation.

## Latency engineering

The hot loop is a busy-spin thread. These steps make it deterministic:

1. **Isolate cores.** Boot with `isolcpus=nohz,domain,managed_irq,3 nohz_full=3 rcu_nocbs=3`
   (pick a core and keep its SMT sibling idle or isolate it too: `lscpu -e`). `nohz_full` stops the
   scheduler tick on that core while one task runs, and `rcu_nocbs` moves RCU callbacks off it.
2. **Pin the daemon** with `hft_daemon --spin --cpu=3` (or `taskset -c 3`). Steer IRQs away with
   `/proc/irq/*/smp_affinity_list` and stop `irqbalance`. Keep housekeeping work on other cores.
3. **Huge pages.** The book's arena calls `madvise(MADV_HUGEPAGE)` on regions of 2 MiB or more,
   which works when `/sys/kernel/mm/transparent_hugepage/enabled` is `madvise` or `always`. For
   explicit huge pages, reserve them (`sysctl vm.nr_hugepages=64`) and construct the book with
   `BookConfig{.try_hugetlb = true}`. The arena falls back to regular pages if none are reserved.
   All pages are pre-faulted at construction, so the hot path never takes a first-touch fault.
4. **Lock memory.** Raise `ulimit -l` (or grant `CAP_IPC_LOCK`) and `mlockall(MCL_CURRENT |
   MCL_FUTURE)` in a deployment wrapper, so no page of the arena or the shm block is swapped out.
5. **Frequency and C-states.** Use the `performance` governor, disable deep C-states
   (`processor.max_cstate=1 intel_idle.max_cstate=0`, or `cpupower idle-set -D 0`), and pin the
   uncore frequency where the platform allows it. Turbo jitter shows up as p99 noise.
6. **TSC.** Latency is timed with `rdtsc` (serialised with `lfence`/`rdtscp`) and converted to ns
   with a 10 ms calibration against `steady_clock`. The TSC is used only when CPUID reports an
   **invariant TSC**; otherwise the code falls back to `steady_clock`. On some CPUs (e.g. AMD Zen)
   the TSC advances in coarse steps, so very short operations are quantised (about 10 ns on the
   reference machine below). `hft_bench` prints the timer overhead so you can subtract it.

## Benchmark

`hft_bench` times individual operations on a stable book (32 levels per side × 8 orders) and
reports exact nearest-rank percentiles. The numbers include the `begin()`/`end()` timer overhead,
which is printed on the first line. `--gate-p50-ns=` and `--gate-p99-ns=` turn a run into a
regression gate (exit 1). ctest runs `hft_bench --quick` as a smoke test (no gate, because shared
CI hosts are too noisy).

Reference run (AMD Ryzen 9 9950X3D, Release + LTO, `-march=native`, not isolated, 10^6 samples per
op; timer overhead p50 = 20 ns):

| op | p50 | p90 | p99 | p99.9 |
| :--- | ---: | ---: | ---: | ---: |
| add (post-only, existing or new deep level) | 30 ns | 40 ns | 50 ns | 50 ns |
| match (IOC filling the head order) | 30 ns | 30 ns | 30 ns | 30 ns |
| cancel (random resting order) | 20 ns | 30 ns | 30 ns | 30 ns |

## Migration status (roadmap §1)

The Rust crate's `rust/src/simulation/orderbook.rs` is a **simulation** CLOB (an `IndexMap` of
`VecDeque` levels, `f64` quantities, auctions, iceberg/pegged/stop orders, latency simulation). It
is exported to Python via PyO3 and used by the gym, TWAP/VWAP/POV and the options/spread
simulators. The live hot path is this C++ matcher. The Rust simulation book stays until the Rust
and Python owners move those consumers, which is outside the C++ tier.
