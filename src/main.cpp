#include "benchmark.hpp"
#include "matrix.hpp"
#include "monte_carlo.hpp"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

namespace
{

    void print_help()
    {
        std::cout << "ParallelComputeLab\n\n"
                  << "Usage:\n"
                  << "  ./parallel_compute_lab matrix <size> [threads]\n"
                  << "  ./parallel_compute_lab montecarlo <samples> [threads]\n\n"
                  << "Examples:\n"
                  << "  ./parallel_compute_lab matrix 700 8\n"
                  << "  ./parallel_compute_lab montecarlo 20000000 8\n";
    }

}

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        print_help();
        return 1;
    }

    const std::string mode = argv[1];
    const std::size_t arg = static_cast<std::size_t>(std::stoull(argv[2]));
    std::size_t threads = std::thread::hardware_concurrency();
    if (argc >= 4)
    {
        threads = static_cast<std::size_t>(std::stoull(argv[3]));
    }
    if (threads == 0)
    {
        threads = 1;
    }

    try
    {
        if (mode == "matrix")
        {
            std::cout << "[Matrix multiplication benchmark]\n";
            std::cout << "Matrix size: " << arg << " x " << arg << "\n";
            std::cout << "Threads: " << threads << "\n\n";

            auto a = pcl::Matrix::random(arg, arg, 42);
            auto b = pcl::Matrix::random(arg, arg, 1337);

            pcl::Matrix seq;
            double seq_time = pcl::measure_seconds([&]()
                                                   { seq = pcl::multiply_sequential(a, b); });
            pcl::Matrix par;
            double par_time = pcl::measure_seconds([&]()
                                                   { par = pcl::multiply_parallel(a, b, threads); });

            std::cout << std::fixed << std::setprecision(4);
            std::cout << "Sequential: " << seq_time << " s\n";
            std::cout << "Parallel:   " << par_time << " s\n";
            std::cout << "Speedup:    " << (seq_time / par_time) << "x\n";
            std::cout << "Correctness: " << (seq.almost_equal(par) ? "PASS" : "FAIL") << "\n";
        }
        else if (mode == "montecarlo")
        {
            std::cout << "[Monte Carlo Pi benchmark]\n";
            std::cout << "Samples: " << arg << "\n";
            std::cout << "Threads: " << threads << "\n\n";

            pcl::MonteCarloResult seq;
            double seq_time = pcl::measure_seconds([&]()
                                                   { seq = pcl::estimate_pi_sequential(arg, 42); });
            pcl::MonteCarloResult par;
            double par_time = pcl::measure_seconds([&]()
                                                   { par = pcl::estimate_pi_parallel(arg, threads, 42); });

            std::cout << std::fixed << std::setprecision(8);
            std::cout << "Sequential Pi: " << seq.pi_estimate << " in " << seq_time << " s\n";
            std::cout << "Parallel Pi:   " << par.pi_estimate << " in " << par_time << " s\n";
            std::cout << "Speedup:       " << std::setprecision(4) << (seq_time / par_time) << "x\n";
        }
        else
        {
            print_help();
            return 1;
        }
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
