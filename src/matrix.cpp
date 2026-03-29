#include "matrix.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <future>

namespace pcl
{

    Matrix::Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), data_(rows * cols, 0.0) {}

    double &Matrix::operator()(std::size_t r, std::size_t c)
    {
        return data_.at(r * cols_ + c);
    }

    double Matrix::operator()(std::size_t r, std::size_t c) const
    {
        return data_.at(r * cols_ + c);
    }

    Matrix Matrix::random(std::size_t rows, std::size_t cols, unsigned seed)
    {
        Matrix m(rows, cols);
        std::mt19937 gen(seed);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                m(i, j) = dist(gen);
            }
        }
        return m;
    }

    Matrix Matrix::transpose() const
    {
        Matrix t(cols_, rows_);
        for (std::size_t i = 0; i < rows_; ++i)
        {
            for (std::size_t j = 0; j < cols_; ++j)
            {
                t(j, i) = (*this)(i, j);
            }
        }
        return t;
    }

    bool Matrix::almost_equal(const Matrix &other, double eps) const
    {
        if (rows_ != other.rows_ || cols_ != other.cols_)
        {
            return false;
        }
        for (std::size_t i = 0; i < data_.size(); ++i)
        {
            if (std::abs(data_[i] - other.data_[i]) > eps)
            {
                return false;
            }
        }
        return true;
    }

    Matrix multiply_sequential(const Matrix &a, const Matrix &b)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument("Matrix dimensions are incompatible for multiplication");
        }

        Matrix result(a.rows(), b.cols());
        Matrix b_t = b.transpose();

        for (std::size_t i = 0; i < a.rows(); ++i)
        {
            for (std::size_t j = 0; j < b_t.rows(); ++j)
            {
                double sum = 0.0;
                for (std::size_t k = 0; k < a.cols(); ++k)
                {
                    sum += a(i, k) * b_t(j, k);
                }
                result(i, j) = sum;
            }
        }
        return result;
    }

    Matrix multiply_parallel(const Matrix &a, const Matrix &b, std::size_t num_threads)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument("Matrix dimensions are incompatible for multiplication");
        }
        if (num_threads == 0)
        {
            num_threads = 1;
        }

        Matrix result(a.rows(), b.cols());
        Matrix b_t = b.transpose();
        ThreadPool pool(num_threads);
        std::vector<std::future<void>> futures;

        const std::size_t block_size = std::max<std::size_t>(1, a.rows() / num_threads);

        for (std::size_t row_start = 0; row_start < a.rows(); row_start += block_size)
        {
            const std::size_t row_end = std::min(a.rows(), row_start + block_size);
            futures.push_back(pool.enqueue([row_start, row_end, &a, &b_t, &result]()
                                           {
            for (std::size_t i = row_start; i < row_end; ++i) {
                for (std::size_t j = 0; j < b_t.rows(); ++j) {
                    double sum = 0.0;
                    for (std::size_t k = 0; k < a.cols(); ++k) {
                        sum += a(i, k) * b_t(j, k);
                    }
                    result(i, j) = sum;
                }
            } }));
        }

        for (auto &future : futures)
        {
            future.get();
        }

        return result;
    }

}
