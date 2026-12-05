// End-to-end tests of the real hft_daemon binary (path in argv[1]) against the
// ADR-0013 §3 contract: bounded --iters run, --spin with SIGTERM/SIGINT, exit
// codes 0/1/2, segment lifecycle (no segment left behind, stale segment
// replaced) and the published MetricsBlock v1 read through the reference
// reader from another process.
#include "shm_metrics.hpp"
#include "test_util.hpp"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

using namespace nglab::hft;
using namespace std::chrono_literals;

namespace {

std::string g_daemon;

std::string unique_shm(const char* tag) {
    return "/nglab_hft_d_" + std::to_string(::getpid()) + "_" + tag;
}

bool shm_exists(const std::string& name) {
    const int fd = ::shm_open(name.c_str(), O_RDONLY, 0);
    if (fd >= 0) {
        ::close(fd);
        return true;
    }
    return errno != ENOENT;
}

std::vector<char*> make_argv(const std::vector<std::string>& args) {
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>(g_daemon.c_str()));
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);
    return argv;
}

pid_t spawn(const std::vector<std::string>& args) {
    std::vector<char*> argv = make_argv(args);
    pid_t pid = -1;
    if (::posix_spawn(&pid, g_daemon.c_str(), nullptr, nullptr, argv.data(), environ) != 0) {
        return -1;
    }
    return pid;
}

// Exit status of `pid`, or -1 (after SIGKILL) if it did not exit in time, or
// 128 + signal if it was killed by a signal.
int wait_exit(pid_t pid, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int status = 0;
    while (true) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) break;
        if (r < 0) return -1;
        if (std::chrono::steady_clock::now() > deadline) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            std::fprintf(stderr, "daemon pid %d timed out\n", static_cast<int>(pid));
            return -1;
        }
        std::this_thread::sleep_for(2ms);
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return -1;
}

int run(const std::vector<std::string>& args) {
    const pid_t pid = spawn(args);
    if (pid < 0) return -1;
    return wait_exit(pid, 60s);
}

// Polls until the reader attaches (the daemon may still be starting up).
bool attach_with_retry(ShmMetricsReader& r, const std::string& name) {
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (std::chrono::steady_clock::now() < deadline) {
        const AttachStatus st = r.attach(name);
        if (st == AttachStatus::Ok) return true;
        if (st == AttachStatus::Incompatible || st == AttachStatus::Error) return false;
        std::this_thread::sleep_for(2ms);
    }
    return false;
}

// Reads until a snapshot with ticks_processed > min_ticks shows up.
bool read_progress(const ShmMetricsReader& r, std::uint64_t min_ticks, MetricsSnapshot& s,
                   std::uint64_t& seq) {
    const auto deadline = std::chrono::steady_clock::now() + 20s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (r.read(s, &seq, 1 << 12) && s.ticks_processed > min_ticks) return true;
        std::this_thread::sleep_for(1ms);
    }
    return false;
}

void check_snapshot_consistency(const MetricsSnapshot& s, std::uint64_t seq) {
    CHECK_EQ(seq & 1u, std::uint64_t{0});
    CHECK(seq >= 2);
    std::uint64_t hist_total = 0;
    for (const std::uint64_t b : s.latency_hist) hist_total += b;
    // Every processed event is timed exactly once, and snapshots are taken
    // between batches, so the histogram population equals ticks_processed.
    CHECK_EQ(hist_total, s.ticks_processed);
    CHECK(s.ticks_processed % 256 == 0);
    CHECK(s.p50_latency_ns <= s.p99_latency_ns);
    CHECK(s.p99_latency_ns <= s.max_latency_ns);
    CHECK(s.orders_matched > 0);
    CHECK(s.last_write_tsc != 0);
    const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    CHECK(s.last_write_unix_nanos > now - 60'000'000'000LL);
    CHECK(s.last_write_unix_nanos < now + 60'000'000'000LL);
    if (s.best_bid > 0.0 && s.best_ask > 0.0) CHECK(s.best_bid < s.best_ask);
}

}  // namespace

static void test_bounded_run_leaves_no_segment() {
    const std::string name = unique_shm("iters");
    CHECK_EQ(run({"--iters=50", "--shm=" + name}), 0);
    CHECK(!shm_exists(name));
}

static void test_spin_publishes_and_sigterm_cleans_up() {
    const std::string name = unique_shm("spin");
    const pid_t pid = spawn({"--spin", "--shm=" + name});
    CHECK(pid > 0);
    if (pid <= 0) return;

    ShmMetricsReader reader;
    const bool attached = attach_with_retry(reader, name);
    CHECK(attached);
    if (attached) {
        const MetricsBlockV1& b = *reader.block();
        CHECK_EQ(b.layout_version, 1u);
        CHECK_EQ(b.block_size, 384u);
        bool reserved_zero = true;
        for (const std::uint8_t byte : b.reserved) reserved_zero = reserved_zero && byte == 0;
        CHECK(reserved_zero);

        MetricsSnapshot s1, s2;
        std::uint64_t seq1 = 0, seq2 = 0;
        CHECK(read_progress(reader, 0, s1, seq1));
        check_snapshot_consistency(s1, seq1);
        // The writer keeps publishing: counters, seq and wall clock advance.
        CHECK(read_progress(reader, s1.ticks_processed, s2, seq2));
        check_snapshot_consistency(s2, seq2);
        CHECK(seq2 > seq1);
        CHECK(s2.last_write_unix_nanos >= s1.last_write_unix_nanos);
        CHECK(s2.orders_matched >= s1.orders_matched);
    }

    CHECK(::kill(pid, SIGTERM) == 0);
    CHECK_EQ(wait_exit(pid, 10s), 0);
    CHECK(!shm_exists(name));

    // ADR reader step 4: the mapping outlives the unlink with the last values.
    if (attached) {
        MetricsSnapshot last;
        std::uint64_t seq = 0;
        CHECK(reader.read(last, &seq));
        check_snapshot_consistency(last, seq);
    }
}

static void test_sigint_cleans_up() {
    const std::string name = unique_shm("int");
    const pid_t pid = spawn({"--spin", "--shm=" + name});
    CHECK(pid > 0);
    if (pid <= 0) return;
    ShmMetricsReader reader;
    CHECK(attach_with_retry(reader, name));
    CHECK(::kill(pid, SIGINT) == 0);
    CHECK_EQ(wait_exit(pid, 10s), 0);
    CHECK(!shm_exists(name));
}

static void test_crashed_daemon_segment_is_replaced() {
    const std::string name = unique_shm("crash");
    const pid_t pid = spawn({"--spin", "--shm=" + name});
    CHECK(pid > 0);
    if (pid <= 0) return;
    {
        ShmMetricsReader reader;
        CHECK(attach_with_retry(reader, name));
    }
    ::kill(pid, SIGKILL);  // no cleanup possible
    CHECK_EQ(wait_exit(pid, 10s), 128 + SIGKILL);
    CHECK(shm_exists(name));  // the crash left the segment behind
    // A fresh daemon discards it (shm_unlink + O_EXCL create) and cleans up.
    CHECK_EQ(run({"--iters=5", "--shm=" + name}), 0);
    CHECK(!shm_exists(name));
}

static void test_usage_errors_exit_2() {
    const std::string name = unique_shm("usage");
    CHECK_EQ(run({"--iters=5", "--spin", "--shm=" + name}), 2);
    CHECK_EQ(run({"--bogus"}), 2);
    CHECK_EQ(run({"--iters=x", "--shm=" + name}), 2);
    CHECK_EQ(run({"--shm=no-slash"}), 2);
    CHECK(!shm_exists(name));  // a usage error never creates the segment
}

static void test_help_exits_0() { CHECK_EQ(run({"--help"}), 0); }

static void test_segment_failure_exits_1() {
    // RLIMIT_FSIZE = 0 makes ftruncate(384) fail with EFBIG (SIGXFSZ is
    // ignored, and that disposition survives exec). The daemon must exit 1
    // and remove the half-created segment.
    const std::string name = unique_shm("efbig");
    const std::vector<std::string> args{"--iters=5", "--shm=" + name};
    std::vector<char*> argv = make_argv(args);
    const pid_t pid = ::fork();
    if (pid == 0) {
        const rlimit lim{0, 0};
        ::setrlimit(RLIMIT_FSIZE, &lim);
        ::signal(SIGXFSZ, SIG_IGN);
        ::execv(g_daemon.c_str(), argv.data());
        ::_exit(127);
    }
    CHECK(pid > 0);
    if (pid > 0) CHECK_EQ(wait_exit(pid, 30s), 1);
    CHECK(!shm_exists(name));
}

static void test_bad_cpu_pin_exits_1() {
    const std::string name = unique_shm("cpu");
    CHECK_EQ(run({"--iters=5", "--cpu=1023", "--shm=" + name}), 1);
    CHECK(!shm_exists(name));
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: hft_daemon_tests <path-to-hft_daemon>\n");
        return 2;
    }
    g_daemon = argv[1];
    RUN_TEST(test_bounded_run_leaves_no_segment);
    RUN_TEST(test_spin_publishes_and_sigterm_cleans_up);
    RUN_TEST(test_sigint_cleans_up);
    RUN_TEST(test_crashed_daemon_segment_is_replaced);
    RUN_TEST(test_usage_errors_exit_2);
    RUN_TEST(test_help_exits_0);
    RUN_TEST(test_segment_failure_exits_1);
    RUN_TEST(test_bad_cpu_pin_exits_1);
    return nglab::test::finish("hft_daemon_tests");
}
