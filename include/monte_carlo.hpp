#pragma once

#include <cstddef>

namespace pcl {

struct MonteCarloResult {
    double pi_estimate = 0.0;
    std::size_t inside_circle = 0;
    std::size_t total_samples = 0;
};

MonteCarloResult estimate_pi_sequential(std::size_t samples, unsigned seed = 42);
MonteCarloResult estimate_pi_parallel(std::size_t samples, std::size_t num_threads, unsigned seed = 42);

}  // namespace pcl
