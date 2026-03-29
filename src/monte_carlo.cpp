#include "monte_carlo.hpp"

#include "thread_pool.hpp"

#include <future>
#include <random>
#include <vector>

namespace pcl {

MonteCarloResult estimate_pi_sequential(std::size_t samples, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::size_t inside = 0;
    for (std::size_t i = 0; i < samples; ++i) {
        const double x = dist(gen);
        const double y = dist(gen);
        if (x * x + y * y <= 1.0) {
            ++inside;
        }
    }

    return {4.0 * static_cast<double>(inside) / static_cast<double>(samples), inside, samples};
}

MonteCarloResult estimate_pi_parallel(std::size_t samples, std::size_t num_threads, unsigned seed) {
    if (num_threads == 0) {
        num_threads = 1;
    }

    ThreadPool pool(num_threads);
    std::vector<std::future<std::size_t>> futures;

    const std::size_t base_chunk = samples / num_threads;
    const std::size_t remainder = samples % num_threads;

    for (std::size_t t = 0; t < num_threads; ++t) {
        const std::size_t chunk = base_chunk + (t < remainder ? 1 : 0);
        futures.push_back(pool.enqueue([chunk, seed, t]() {
            std::mt19937 gen(seed + static_cast<unsigned>(t * 9973));
            std::uniform_real_distribution<double> dist(-1.0, 1.0);
            std::size_t inside = 0;
            for (std::size_t i = 0; i < chunk; ++i) {
                const double x = dist(gen);
                const double y = dist(gen);
                if (x * x + y * y <= 1.0) {
                    ++inside;
                }
            }
            return inside;
        }));
    }

    std::size_t inside_total = 0;
    for (auto& future : futures) {
        inside_total += future.get();
    }

    return {4.0 * static_cast<double>(inside_total) / static_cast<double>(samples), inside_total, samples};
}

}  // namespace pcl
