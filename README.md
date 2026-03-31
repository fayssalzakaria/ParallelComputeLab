# ParallelComputeLab — C++17 HPC Benchmarking Suite

> _A hands-on exploration of parallel programming, cache-aware algorithm design, and performance engineering — developed as preparation for the M2 DiPaC programme (Université Paris-Saclay)._

---

## Motivation

The M2 DiPaC curriculum places parallel programming models, performance engineering on modern CPU/GPU architectures, and HPC software engineering at its core. This project was built to develop and demonstrate concrete proficiency in those areas before entering the programme:

- Implementing and benchmarking **parallel algorithms** from scratch (no OpenMP, no MKL)
- Reasoning about **memory hierarchy** — cache lines, tiling, access patterns
- Applying rigorous **performance measurement** methodology (best-of-N, speedup, efficiency)
- Writing **production-quality C++17** with clean architecture and full test coverage
- Building a **reproducible CMake project** with sanitizer support and CTest integration

---

## Features

| Feature               | Detail                                                                      |
| --------------------- | --------------------------------------------------------------------------- |
| Matrix multiplication | Naïve O(N³), cache-blocked (tiled), parallel, parallel+blocked              |
| Monte Carlo π         | Sequential, parallel with independent RNG streams                           |
| Thread pool           | Custom fixed-size pool — `std::future`, `wait_all()`, exception propagation |
| Scalability sweep     | Automated speedup & efficiency table across 1…N threads, CSV export         |
| Unit tests            | Self-contained test runner, 20+ assertions, no external framework           |
| Sanitizer support     | AddressSanitizer & ThreadSanitizer via CMake flags                          |

---

## Architecture

```
ParallelComputeLab/
├── CMakeLists.txt
├── README.md
├── include/
│   ├── benchmark.hpp      # measure_seconds, scalability_sweep, write_csv
│   ├── matrix.hpp         # Matrix class + 4 multiply variants
│   ├── monte_carlo.hpp    # MonteCarloResult + 2 estimate_pi variants
│   └── thread_pool.hpp    # ThreadPool<F, Args...> with wait_all()
├── src/
│   ├── benchmark.cpp
│   ├── main.cpp           # CLI: matrix | montecarlo | sweep
│   ├── matrix.cpp
│   ├── monte_carlo.cpp
│   └── thread_pool.cpp
└── tests/
    └── test_main.cpp      # Self-contained unit test suite
```

---

## Design Decisions

### Thread Pool

The pool maintains a `std::queue<std::function<void()>>` protected by a single `std::mutex` and a `std::condition_variable`.  
Key additions over a naive implementation:

- **`pending_tasks_` counter** (atomic) tracks in-flight work, enabling `wait_all()` without destroying the pool — useful for bulk-submit / barrier patterns.
- **Exception propagation**: tasks are wrapped in `std::packaged_task`, so exceptions thrown inside a worker surface correctly at the call site via `future.get()`.
- **Graceful shutdown**: `stop_` is set under the queue lock, ensuring workers either observe it before sleeping or are woken by `notify_all()` and drain remaining tasks before exiting.

### Matrix Multiplication

Four variants illustrate the interplay between algorithmic complexity and hardware:

| Variant                     | Technique                     | Notes                                                        |
| --------------------------- | ----------------------------- | ------------------------------------------------------------ |
| `multiply_sequential`       | Transpose B, row-dot-row      | Both operands accessed row-wise → cache-friendly             |
| `multiply_blocked`          | Tile (i,j,k) by `block_size`  | 64×64 tiles fit in ≈ 32 KB L1 (8-byte doubles × 64² = 32 KB) |
| `multiply_parallel`         | Row-partition into ThreadPool | Each task writes to disjoint rows → no false sharing         |
| `multiply_parallel_blocked` | Tile pairs dispatched to pool | Best throughput on large matrices                            |

The tile size default (64) is chosen so a pair of 64×64 tiles occupies ≈ 64 KB — fitting in typical L2.  
Row counts are distributed with `base + (t < remainder ? 1 : 0)` so load is balanced even when N is not divisible by thread count.

### Monte Carlo

Each thread receives a **deterministic seed offset** (`seed + t * 9973`) so:

- Results are fully reproducible for a given `(samples, num_threads, seed)` triple.
- No shared state between threads — zero synchronisation overhead during sampling.
- `MonteCarloResult::error()` exposes the absolute error vs. true π for easy quality assessment.

### Benchmark Utilities

`measure_min_seconds` takes the **minimum** over `repetitions` runs rather than the mean.  
This follows established HPC methodology: the minimum filters out OS scheduling noise, memory pressure from other processes, and cold-cache effects after warm-up — yielding the **hardware-limited** throughput.

`scalability_sweep` + `write_csv` automate the full Amdahl's Law study: sequential baseline, parallel runs per thread count, speedup, and parallel efficiency in a single call.

---

## Build

### Requirements

- C++17 compiler: GCC ≥ 9, Clang ≥ 10, or MSVC 2019+
- CMake ≥ 3.16
- POSIX threads (Linux/macOS) or Win32 threads (Windows via `Threads::Threads`)

### Linux / macOS

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Windows (MSYS2 MinGW64)

```bash
cmake .. -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
mingw32-make
```

### With ThreadSanitizer (detect data races)

```bash
cmake .. -DENABLE_TSAN=ON -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
./parallel_compute_tests
```

### With AddressSanitizer

```bash
cmake .. -DENABLE_ASAN=ON -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
```

---

## Run

### Single benchmark

```bash
# Matrix multiplication — 700×700, 8 threads
./parallel_compute_lab matrix 700 8

# Monte Carlo π — 20 million samples, 8 threads
./parallel_compute_lab montecarlo 20000000 8
```

### Scalability sweep

```bash
# Sweep 1→hw_concurrency threads, write CSV
./parallel_compute_lab sweep matrix 512 results_matrix.csv
./parallel_compute_lab sweep montecarlo 10000000 results_mc.csv
```

### Unit tests

```bash
./parallel_compute_tests
# or via CTest:
ctest --output-on-failure
```

---

## Example Output

### Matrix benchmark (700×700, 8 threads)

```
==================================================
  Matrix multiplication benchmark
==================================================
  Dimensions : 700 × 700
  Threads    : 8
--------------------------------------------------
  Sequential (naïve)  : 0.9312 s
  Sequential (blocked): 0.7841 s  (speedup vs naïve: 1.19x)
  Parallel            : 0.2403 s  (speedup: 3.88x)
  Parallel+blocked    : 0.1974 s  (speedup: 4.72x)
--------------------------------------------------
  Correctness (seq vs par)     : PASS
  Correctness (seq vs par+blk) : PASS
==================================================
```

### Scalability sweep (matrix 512×512)

```
threads   Time (s)    Speedup     Efficiency
--------------------------------------------------
1         0.3412      1.0000      1.0000
2         0.1798      1.8975      0.9488
4         0.0963      3.5430      0.8858
8         0.0561      6.0820      0.7603
```

### Monte Carlo (20 M samples, 8 threads)

```
  Sequential : π ≈ 3.14161720  error: 2.545e-05  time: 0.2841 s
  Parallel   : π ≈ 3.14155880  error: 3.385e-05  time: 0.0378 s
  Speedup    : 7.51x
  Efficiency : 93.9%
```

---

## Relation to M2 DiPaC Curriculum

| Programme topic             | Covered here                                                                   |
| --------------------------- | ------------------------------------------------------------------------------ |
| Parallel programming models | `ThreadPool` (task parallelism), row-partition & tile-partition strategies     |
| Performance engineering     | Cache-blocking, transpose trick, `measure_min_seconds`, parallel efficiency    |
| Memory hierarchy            | Tile size analysis, false-sharing avoidance, row-major access patterns         |
| HPC software engineering    | Modern C++17, CMake, CTest, sanitizer integration, reproducible builds         |
| Scalability analysis        | `scalability_sweep`, Amdahl's Law interpretation via speedup/efficiency tables |
| Numerical computing         | Monte Carlo methods, stochastic error convergence (O(1/√N))                    |

---

## Planned Extensions

- [ ] **OpenMP** variants for direct comparison with manual thread management
- [ ] **SIMD** intrinsics in the matrix micro-kernel (AVX2/AVX-512)
- [ ] **MPI** distributed matrix multiplication across nodes
- [ ] **CUDA** GPU port of both workloads
- [ ] **perf / VTune** profiling annotations and cache-miss analysis
- [ ] Python visualisation script for CSV sweep results (matplotlib)

---

## License

Educational project — Université Paris-Saclay M2 DiPaC application portfolio.
