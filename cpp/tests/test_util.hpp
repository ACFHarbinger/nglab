// Minimal self-contained test harness (no external framework, so ctest runs
// offline): CHECK/CHECK_EQ record failures with file:line and keep going;
// run_test() prints one line per test; finish() returns the exit status.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

namespace nglab::test {

inline int g_failures = 0;
inline int g_checks = 0;

template <typename T>
std::string describe(const T& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v ? "true" : "false";
    } else if constexpr (std::is_enum_v<T>) {
        return std::to_string(static_cast<long long>(v));
    } else if constexpr (std::is_floating_point_v<T>) {
        return std::to_string(v);
    } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        return std::to_string(static_cast<long long>(v));
    } else if constexpr (std::is_integral_v<T>) {
        return std::to_string(static_cast<unsigned long long>(v));
    } else if constexpr (std::is_convertible_v<T, std::string>) {
        return std::string(v);
    } else {
        return "<value>";
    }
}

inline void report(const char* file, int line, const char* expr, const std::string& detail) {
    std::fprintf(stderr, "%s:%d: CHECK failed: %s%s\n", file, line, expr, detail.c_str());
    ++g_failures;
}

template <typename F>
void run_test(const char* name, F&& fn) {
    const int before = g_failures;
    fn();
    std::printf("[%s] %s\n", g_failures == before ? " ok " : "FAIL", name);
    std::fflush(stdout);
}

inline int finish(const char* suite) {
    if (g_failures == 0) {
        std::printf("%s: all %d checks passed\n", suite, g_checks);
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "%s: %d of %d checks failed\n", suite, g_failures, g_checks);
    return EXIT_FAILURE;
}

}  // namespace nglab::test

#define CHECK(cond)                                                       \
    do {                                                                  \
        ++::nglab::test::g_checks;                                        \
        if (!(cond)) ::nglab::test::report(__FILE__, __LINE__, #cond, ""); \
    } while (0)

#define CHECK_EQ(a, b)                                                                  \
    do {                                                                                \
        ++::nglab::test::g_checks;                                                      \
        const auto& nglab_lhs_ = (a);                                                   \
        const auto& nglab_rhs_ = (b);                                                   \
        if (!(nglab_lhs_ == nglab_rhs_)) {                                              \
            ::nglab::test::report(__FILE__, __LINE__, #a " == " #b,                     \
                                  " (" + ::nglab::test::describe(nglab_lhs_) + " vs " + \
                                      ::nglab::test::describe(nglab_rhs_) + ")");       \
        }                                                                               \
    } while (0)

#define RUN_TEST(fn) ::nglab::test::run_test(#fn, fn)
