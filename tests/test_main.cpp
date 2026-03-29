#include "matrix.hpp"
#include "monte_carlo.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

static void assert_true(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    {
        auto a = pcl::Matrix::random(32, 32, 1);
        auto b = pcl::Matrix::random(32, 32, 2);
        auto seq = pcl::multiply_sequential(a, b);
        auto par = pcl::multiply_parallel(a, b, 4);
        assert_true(seq.almost_equal(par), "Sequential and parallel matrix multiplication differ");
    }

    {
        auto seq = pcl::estimate_pi_sequential(500000, 10);
        auto par = pcl::estimate_pi_parallel(500000, 4, 10);
        assert_true(std::abs(seq.pi_estimate - 3.14159) < 0.05, "Sequential Pi estimate is too far from expected value");
        assert_true(std::abs(par.pi_estimate - 3.14159) < 0.05, "Parallel Pi estimate is too far from expected value");
    }

    std::cout << "All tests passed.\n";
    return 0;
}
