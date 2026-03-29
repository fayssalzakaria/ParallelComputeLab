#pragma once

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace pcl {

class Matrix {
public:
    Matrix() = default;
    Matrix(std::size_t rows, std::size_t cols);

    double& operator()(std::size_t r, std::size_t c);
    double operator()(std::size_t r, std::size_t c) const;

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    static Matrix random(std::size_t rows, std::size_t cols, unsigned seed = 42);
    Matrix transpose() const;
    bool almost_equal(const Matrix& other, double eps = 1e-6) const;

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

Matrix multiply_sequential(const Matrix& a, const Matrix& b);
Matrix multiply_parallel(const Matrix& a, const Matrix& b, std::size_t num_threads);

}  // namespace pcl
