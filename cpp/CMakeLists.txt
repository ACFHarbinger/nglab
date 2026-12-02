# NGLab HFT Native Loop (Tier 1 / Hot Path): module-level C++ env file.
#
#   cmake -S cpp -B <build-dir> -DCMAKE_BUILD_TYPE=Release [-DNGLAB_BUILD_BENCH=ON]
#   cmake --build <build-dir> -j && ctest --test-dir <build-dir> --output-on-failure
#
# Self-contained: no external dependencies (tests and the benchmark use small
# in-tree harnesses so the tree builds and tests offline). See cpp/README.md.
cmake_minimum_required(VERSION 3.20)

project(nglab_hft LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(NGLAB_BUILD_TESTS "Build HFT unit tests" ON)
option(NGLAB_BUILD_BENCH "Build the HFT micro-benchmark (hft_bench)" OFF)
option(NGLAB_NATIVE_ARCH "Optimise for the build host (-march=native)" ON)
option(NGLAB_LTO "Enable IPO/LTO on Release builds when supported" ON)
option(NGLAB_WERROR "Treat compiler warnings as errors" OFF)

find_package(Threads REQUIRED)

# --- Shared compile options (every target) ----------------------------------
add_library(nglab_hft_options INTERFACE)
target_compile_features(nglab_hft_options INTERFACE cxx_std_20)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(nglab_hft_options INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        $<$<BOOL:${NGLAB_WERROR}>:-Werror>
        $<$<CONFIG:Release>:-O3>
        $<$<AND:$<CONFIG:Release>,$<BOOL:${NGLAB_NATIVE_ARCH}>>:-march=native>
    )
endif()

if(NGLAB_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT NGLAB_IPO_OK OUTPUT NGLAB_IPO_MSG LANGUAGES CXX)
    if(NGLAB_IPO_OK)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    else()
        message(STATUS "nglab_hft: IPO/LTO not supported: ${NGLAB_IPO_MSG}")
    endif()
endif()

# --- Core DOD matcher + shared-memory library -------------------------------
add_library(nglab_hft
    src/arena.cpp
    src/daemon_cli.cpp
    src/latency.cpp
    src/order_book.cpp
    src/shm_metrics.cpp
    src/synthetic_flow.cpp
)
target_include_directories(nglab_hft PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(nglab_hft PUBLIC nglab_hft_options)

# POSIX shared memory (shm_open) lives in librt on older glibc.
if(UNIX AND NOT APPLE)
    target_link_libraries(nglab_hft PUBLIC rt)
endif()

# --- Daemon executable ------------------------------------------------------
add_executable(hft_daemon src/main.cpp)
target_link_libraries(hft_daemon PRIVATE nglab_hft)

# --- Tests (self-contained; no external framework required) -----------------
if(NGLAB_BUILD_TESTS)
    enable_testing()

    add_executable(hft_tests tests/test_hft.cpp)
    target_link_libraries(hft_tests PRIVATE nglab_hft Threads::Threads)
    add_test(NAME hft_tests COMMAND hft_tests)

    # Replaces global operator new to prove the steady state never allocates.
    add_executable(hft_alloc_tests tests/test_alloc.cpp)
    target_link_libraries(hft_alloc_tests PRIVATE nglab_hft)
    add_test(NAME hft_alloc_tests COMMAND hft_alloc_tests)

    # Spawns the real daemon: --iters run, --spin + SIGTERM/SIGINT, exit codes.
    add_executable(hft_daemon_tests tests/test_daemon.cpp)
    target_link_libraries(hft_daemon_tests PRIVATE nglab_hft)
    add_dependencies(hft_daemon_tests hft_daemon)
    add_test(NAME hft_daemon_tests COMMAND hft_daemon_tests $<TARGET_FILE:hft_daemon>)
    set_tests_properties(hft_daemon_tests PROPERTIES TIMEOUT 120)
endif()

# --- Micro-benchmark --------------------------------------------------------
if(NGLAB_BUILD_BENCH)
    add_executable(hft_bench tests/bench_hft.cpp)
    target_link_libraries(hft_bench PRIVATE nglab_hft)
    if(NGLAB_BUILD_TESTS)
        # Quick smoke run (small sample count, no latency gate).
        add_test(NAME hft_bench_smoke COMMAND hft_bench --quick)
        set_tests_properties(hft_bench_smoke PROPERTIES TIMEOUT 120)
    endif()
endif()
