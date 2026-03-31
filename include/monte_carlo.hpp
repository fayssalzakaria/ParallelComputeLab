#pragma once

#include <cstddef>

namespace pcl
{

    /// Result of a Monte Carlo π estimation run.
    struct MonteCarloResult
    {
        double pi_estimate{0.0};
        std::size_t inside_count{0};
        std::size_t total_samples{0};

        /// Absolute error vs. true π.
        [[nodiscard]] double error() const noexcept;
    };

    /**
     * @brief Single-threaded Monte Carlo π estimation.
     *
     * Generates @p samples random points in [−1, 1]² with a single std::mt19937
     * seeded by @p seed, then estimates π as 4 × (points inside unit circle) /
     * total_samples.
     */
    [[nodiscard]] MonteCarloResult estimate_pi_sequential(std::size_t samples,
                                                          unsigned seed = 42);

    /**
     * @brief Parallel Monte Carlo π estimation.
     *
     * Splits @p samples evenly across @p num_threads workers.  Each worker uses
     * an independent std::mt19937 seeded by a deterministic offset from @p seed,
     * so results are reproducible for a given (samples, num_threads, seed) triple.
     *
     * Thread count is automatically clamped to [1, samples].
     */
    [[nodiscard]] MonteCarloResult estimate_pi_parallel(std::size_t samples,
                                                        std::size_t num_threads,
                                                        unsigned seed = 42);

} // namespace pcl
