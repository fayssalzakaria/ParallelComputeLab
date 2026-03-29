cmake_minimum_required(VERSION 3.16)
project(ParallelComputeLab VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS "Build unit tests" ON)

add_library(parallel_compute
    src/matrix.cpp
    src/monte_carlo.cpp
    src/thread_pool.cpp
)

target_include_directories(parallel_compute PUBLIC include)

target_compile_options(parallel_compute PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic -O2>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)

add_executable(parallel_compute_lab src/main.cpp)
target_link_libraries(parallel_compute_lab PRIVATE parallel_compute)

if(BUILD_TESTS)
    add_executable(parallel_compute_tests tests/test_main.cpp)
    target_link_libraries(parallel_compute_tests PRIVATE parallel_compute)
endif()
