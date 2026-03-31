#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <ostream>
#include <string>
#include <vector>

namespace pcl
{

    // ---------------------------------------------------------------------------
    // Timing
    // ---------------------------------------------------------------------------

    /**
     * @brief Execute @p fn and return wall-clock elapsed time in seconds.
     *
     * Uses std::chrono::steady_clock (monotonic), so it is immune to NTP
     * adjustments and DST changes.
     */
    template <typename Fn>
    double measure_seconds(Fn &&fn)
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::forward<Fn>(fn)();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }

    /**
     * @brief Run @p fn @p repetitions times and return the minimum elapsed time.
     *
     * Using the minimum filters out OS scheduling noise and is standard practice
     * in performance engineering (see "Producing Wrong Data Without Doing Anything
     * Obviously Wrong", Mytkowicz et al.).
     */
    template <typename Fn>
    double measure_min_seconds(Fn &&fn, std::size_t repetitions = 3)
    {
        double best = std::numeric_limits<double>::max();
        for (std::size_t i = 0; i < repetitions; ++i)
        {
            const double t = measure_seconds(fn);
            if (t < best)
                best = t;
        }
        return best;
    }

    // ---------------------------------------------------------------------------
    // Scalability study
    // ---------------------------------------------------------------------------

    /// One data point in a scalability sweep.
    struct ScalabilityPoint
    {
        std::size_t num_threads;
        double time_seconds;
        double speedup;    ///< relative to sequential baseline
        double efficiency; ///< speedup / num_threads  (ideal = 1.0)
    };

    /**
     * @brief Measure parallel speedup across a range of thread counts.
     *
     * @param sequential_fn  Zero-arg callable; run once to get the baseline.
     * @param parallel_fn    Callable(std::size_t threads); run for each thread count.
     * @param thread_counts  E.g. {1, 2, 4, 8, 16}.
     * @param repetitions    Passed to measure_min_seconds for each run.
     */
    std::vector<ScalabilityPoint> scalability_sweep(
        std::function<void()> sequential_fn,
        std::function<void(std::size_t)> parallel_fn,
        const std::vector<std::size_t> &thread_counts,
        std::size_t repetitions = 3);

    // ---------------------------------------------------------------------------
    // CSV report
    // ---------------------------------------------------------------------------

    /**
     * @brief Write a scalability sweep result to @p out in CSV format.
     *
     * Columns: threads,time_s,speedup,efficiency
     *
     * Example:
     * @code
     *   std::ofstream f("bench_matrix.csv");
     *   pcl::write_csv(f, "Matrix 1024x1024", points);
     * @endcode
     */
    void write_csv(std::ostream &out,
                   const std::string &label,
                   const std::vector<ScalabilityPoint> &points);

} // namespace pcl
