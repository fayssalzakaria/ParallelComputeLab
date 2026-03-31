#include "benchmark.hpp"
#include "matrix.hpp"
#include "monte_carlo.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>

namespace
{

    void print_help()
    {
        std::cout << "ParallelComputeLab — HPC benchmarking suite\n\n"
                     "Usage:\n"
                     "  ./parallel_compute_lab matrix     <size>    [threads]\n"
                     "  ./parallel_compute_lab montecarlo <samples> [threads]\n"
                     "  ./parallel_compute_lab sweep      matrix     <size>    [csv_output]\n"
                     "  ./parallel_compute_lab sweep      montecarlo <samples> [csv_output]\n\n"
                     "Examples:\n"
                     "  ./parallel_compute_lab matrix 700 8\n"
                     "  ./parallel_compute_lab montecarlo 20000000 8\n"
                     "  ./parallel_compute_lab sweep matrix 512 results_matrix.csv\n"
                     "  ./parallel_compute_lab sweep montecarlo 10000000 results_mc.csv\n";
    }

    void separator(char c = '-', int width = 50)
    {
        std::cout << std::string(static_cast<std::size_t>(width), c) << '\n';
    }

} // namespace

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        print_help();
        return 1;
    }

    const std::string mode = argv[1];
    const std::size_t hw_threads = std::max<std::size_t>(1,
                                                         std::thread::hardware_concurrency());

    try
    {
        // ------------------------------------------------------------------
        // Single-run benchmarks
        // ------------------------------------------------------------------
        if (mode == "matrix")
        {
            const std::size_t size = static_cast<std::size_t>(std::stoull(argv[2]));
            const std::size_t threads = argc >= 4
                                            ? std::max<std::size_t>(1, std::stoull(argv[3]))
                                            : hw_threads;

            separator('=');
            std::cout << "  Matrix multiplication benchmark\n";
            separator('=');
            std::cout << "  Dimensions : " << size << " × " << size << "\n";
            std::cout << "  Threads    : " << threads << "\n";
            separator();

            auto a = pcl::Matrix::random(size, size, 42);
            auto b = pcl::Matrix::random(size, size, 1337);

            // Sequential (transpose-optimised)
            pcl::Matrix seq_result;
            const double t_seq = pcl::measure_min_seconds(
                [&]()
                { seq_result = pcl::multiply_sequential(a, b); });

            // Cache-blocked sequential
            pcl::Matrix blk_result;
            const double t_blk = pcl::measure_min_seconds(
                [&]()
                { blk_result = pcl::multiply_blocked(a, b); });

            // Parallel (transpose-optimised)
            pcl::Matrix par_result;
            const double t_par = pcl::measure_min_seconds(
                [&]()
                { par_result = pcl::multiply_parallel(a, b, threads); });

            // Parallel + blocked
            pcl::Matrix parblk_result;
            const double t_parblk = pcl::measure_min_seconds(
                [&]()
                { parblk_result = pcl::multiply_parallel_blocked(a, b, threads); });

            std::cout << std::fixed << std::setprecision(4);
            std::cout << "  Sequential (naïve) : " << t_seq << " s\n";
            std::cout << "  Sequential (blocked): " << t_blk << " s  (speedup vs naïve: "
                      << t_seq / t_blk << "x)\n";
            std::cout << "  Parallel           : " << t_par << " s  (speedup: "
                      << t_seq / t_par << "x)\n";
            std::cout << "  Parallel+blocked   : " << t_parblk << " s  (speedup: "
                      << t_seq / t_parblk << "x)\n";
            separator();
            std::cout << "  Correctness (seq vs par)     : "
                      << (seq_result.almost_equal(par_result) ? "PASS" : "FAIL") << "\n";
            std::cout << "  Correctness (seq vs par+blk) : "
                      << (seq_result.almost_equal(parblk_result) ? "PASS" : "FAIL") << "\n";
            separator('=');
        }
        else if (mode == "montecarlo")
        {
            const std::size_t samples = static_cast<std::size_t>(std::stoull(argv[2]));
            const std::size_t threads = argc >= 4
                                            ? std::max<std::size_t>(1, std::stoull(argv[3]))
                                            : hw_threads;

            separator('=');
            std::cout << "  Monte Carlo π estimation\n";
            separator('=');
            std::cout << "  Samples : " << samples << "\n";
            std::cout << "  Threads : " << threads << "\n";
            separator();

            pcl::MonteCarloResult seq;
            const double t_seq = pcl::measure_min_seconds(
                [&]()
                { seq = pcl::estimate_pi_sequential(samples, 42); });

            pcl::MonteCarloResult par;
            const double t_par = pcl::measure_min_seconds(
                [&]()
                { par = pcl::estimate_pi_parallel(samples, threads, 42); });

            std::cout << std::fixed << std::setprecision(8);
            std::cout << "  Sequential : π ≈ " << seq.pi_estimate
                      << "  error: " << seq.error()
                      << "  time: " << t_seq << " s\n";
            std::cout << "  Parallel   : π ≈ " << par.pi_estimate
                      << "  error: " << par.error()
                      << "  time: " << t_par << " s\n";
            std::cout << std::setprecision(4);
            std::cout << "  Speedup    : " << (t_seq / t_par) << "x\n";
            std::cout << "  Efficiency : "
                      << (t_seq / t_par / static_cast<double>(threads) * 100.0) << "%\n";
            separator('=');
        }
        // ------------------------------------------------------------------
        // Scalability sweep
        // ------------------------------------------------------------------
        else if (mode == "sweep" && argc >= 4)
        {
            const std::string sub_mode = argv[2];
            const std::size_t arg = static_cast<std::size_t>(std::stoull(argv[3]));
            const std::string csv_path = argc >= 5 ? argv[4] : "";

            // Thread counts: 1, 2, 4, … up to hardware concurrency (or 16 max)
            std::vector<std::size_t> thread_counts;
            for (std::size_t t = 1; t <= std::min(hw_threads, std::size_t{16}); t *= 2)
            {
                thread_counts.push_back(t);
            }
            if (thread_counts.back() != hw_threads && hw_threads <= 16)
            {
                thread_counts.push_back(hw_threads);
            }

            std::vector<pcl::ScalabilityPoint> points;

            if (sub_mode == "matrix")
            {
                std::cout << "Scalability sweep — Matrix " << arg << "×" << arg << "\n";
                auto a = pcl::Matrix::random(arg, arg, 42);
                auto b = pcl::Matrix::random(arg, arg, 1337);
                pcl::Matrix dummy;
                points = pcl::scalability_sweep(
                    [&]()
                    { dummy = pcl::multiply_sequential(a, b); },
                    [&](std::size_t t)
                    { dummy = pcl::multiply_parallel(a, b, t); },
                    thread_counts);
            }
            else if (sub_mode == "montecarlo")
            {
                std::cout << "Scalability sweep — Monte Carlo " << arg << " samples\n";
                pcl::MonteCarloResult dummy;
                points = pcl::scalability_sweep(
                    [&]()
                    { dummy = pcl::estimate_pi_sequential(arg, 42); },
                    [&](std::size_t t)
                    { dummy = pcl::estimate_pi_parallel(arg, t, 42); },
                    thread_counts);
            }
            else
            {
                print_help();
                return 1;
            }

            separator('=');
            std::cout << std::left
                      << std::setw(10) << "Threads"
                      << std::setw(12) << "Time (s)"
                      << std::setw(12) << "Speedup"
                      << std::setw(12) << "Efficiency"
                      << "\n";
            separator();
            std::cout << std::fixed << std::setprecision(4);
            for (const auto &p : points)
            {
                std::cout << std::left
                          << std::setw(10) << p.num_threads
                          << std::setw(12) << p.time_seconds
                          << std::setw(12) << p.speedup
                          << std::setw(12) << p.efficiency
                          << "\n";
            }
            separator('=');

            if (!csv_path.empty())
            {
                std::ofstream ofs(csv_path);
                if (!ofs)
                {
                    std::cerr << "Warning: could not open " << csv_path << " for writing.\n";
                }
                else
                {
                    pcl::write_csv(ofs, sub_mode + " (" + std::to_string(arg) + ")", points);
                    std::cout << "Results written to " << csv_path << "\n";
                }
            }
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
