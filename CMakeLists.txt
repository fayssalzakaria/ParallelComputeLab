cmake_minimum_required(VERSION 3.16)
project(ParallelComputeLab VERSION 2.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS     "Build unit tests"               ON)
option(ENABLE_ASAN     "Enable AddressSanitizer"        OFF)
option(ENABLE_TSAN     "Enable ThreadSanitizer"         OFF)
option(ENABLE_LTO      "Enable link-time optimisation"  OFF)

# ---------------------------------------------------------------------------
# Compiler flags helper
# ---------------------------------------------------------------------------
function(target_warnings target)
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -Wshadow>
        $<$<CXX_COMPILER_ID:MSVC>:/W4>
    )
endfunction()

function(target_optimise target)
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CXX_COMPILER_ID:GNU,Clang>,$<CONFIG:Release>>:-O3 -march=native>
        $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:/O2 /arch:AVX2>
        # Default build (no explicit config)
        $<$<AND:$<CXX_COMPILER_ID:GNU,Clang>,$<CONFIG:>>:-O2>
    )
endfunction()

# ---------------------------------------------------------------------------
# Sanitizer helpers
# ---------------------------------------------------------------------------
if(ENABLE_ASAN AND ENABLE_TSAN)
    message(FATAL_ERROR "ASAN and TSAN cannot be enabled simultaneously.")
endif()

set(SANITIZER_FLAGS "")
if(ENABLE_ASAN)
    set(SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()
if(ENABLE_TSAN)
    set(SANITIZER_FLAGS -fsanitize=thread)
endif()

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(parallel_compute
    src/benchmark.cpp
    src/matrix.cpp
    src/monte_carlo.cpp
    src/thread_pool.cpp
)

target_include_directories(parallel_compute PUBLIC include)
target_warnings(parallel_compute)
target_optimise(parallel_compute)

if(SANITIZER_FLAGS)
    target_compile_options(parallel_compute PRIVATE ${SANITIZER_FLAGS})
    target_link_options(parallel_compute    PUBLIC  ${SANITIZER_FLAGS})
endif()

if(ENABLE_LTO)
    set_target_properties(parallel_compute PROPERTIES INTERPROCEDURAL_OPTIMIZATION TRUE)
endif()

# Threads are required for the thread pool.
find_package(Threads REQUIRED)
target_link_libraries(parallel_compute PUBLIC Threads::Threads)

# ---------------------------------------------------------------------------
# Main executable
# ---------------------------------------------------------------------------
add_executable(parallel_compute_lab src/main.cpp)
target_link_libraries(parallel_compute_lab PRIVATE parallel_compute)
target_warnings(parallel_compute_lab)
target_optimise(parallel_compute_lab)

# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------
if(BUILD_TESTS)
    add_executable(parallel_compute_tests tests/test_main.cpp)
    target_link_libraries(parallel_compute_tests PRIVATE parallel_compute)
    target_warnings(parallel_compute_tests)

    # Enable CTest integration
    enable_testing()
    add_test(NAME unit_tests COMMAND parallel_compute_tests)
endif()

# ---------------------------------------------------------------------------
# Install (optional)
# ---------------------------------------------------------------------------
install(TARGETS parallel_compute_lab DESTINATION bin)
install(DIRECTORY include/ DESTINATION include/pcl)
