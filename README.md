# Scalable Parallel Computing in C++ — Matrix Multiplication & Monte Carlo Simulation

## Overview

**ParallelComputeLab** is a C++17 project designed to explore **parallel programming, performance engineering, and numerical computing** in a high-performance computing (HPC) context.

The project demonstrates how parallelism improves performance through practical implementations and benchmarking.

It was developed to strengthen foundations in **parallel computing and systems**, in preparation for advanced studies such as the DiPaC master.

---

## Key Features

- Modern **C++17**
- Custom **thread pool**
- Parallel and sequential implementations
- Performance benchmarking and speedup analysis
- HPC-style numerical workloads
- Clean architecture and modular design
- Reproducible build with **CMake**

---

## Project Modules

### Parallel Matrix Multiplication

- Sequential baseline
- Parallel implementation using thread pool
- Row-based workload distribution
- Correctness validation
- Speedup measurement

### Monte Carlo Pi Estimation

- Sequential version
- Parallel simulation with independent random generators
- Performance comparison

### Thread Pool

- Fixed number of workers
- Task queue with futures
- Safe shutdown and synchronization

---

## Project Structure

ParallelComputeLab/
├── CMakeLists.txt
├── README.md
├── include/
│ ├── benchmark.hpp
│ ├── matrix.hpp
│ ├── monte_carlo.hpp
│ └── thread_pool.hpp
├── src/
│ ├── main.cpp
│ ├── matrix.cpp
│ ├── monte_carlo.cpp
│ └── thread_pool.cpp
└── tests/
└── test_main.cpp

---

## Requirements

- C++17 compiler (g++)
- CMake
- Build tool (make / mingw32-make)

---

## Build (Linux)

mkdir build
cd build
cmake ..
make -j

---

## Build (Windows — MSYS2 MinGW64)

1. Open MSYS2 MinGW64 terminal

2. Install dependencies:
   pacman -Syu
   (restart terminal)
   pacman -S --needed mingw-w64-x86_64-gcc mingw-w64-x86_64-cmake mingw-w64-x86_64-make

3. Build:
   cd /c/Users/"your_name"/path/to/project
   rm -rf build
   mkdir build
   cd build
   cmake .. -G "MinGW Makefiles"
   mingw32-make

---

## Run

Matrix:
./parallel_compute_lab.exe matrix 700 8

Monte Carlo:
./parallel_compute_lab.exe montecarlo 20000000 8

---

## Example Output

[Matrix multiplication benchmark]
Matrix size: 700 x 700
Threads: 8

Sequential: 0.93 s
Parallel: 0.24 s
Speedup: 3.87x
Correctness: PASS

## Future Improvements

- OpenMP
- MPI
- CUDA
- Cache optimization
- CSV export
- Visualization

---

## License

Educational project
