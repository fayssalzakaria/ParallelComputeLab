#include "matrix.hpp"

#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <stdexcept>

namespace pcl
{

    // ---------------------------------------------------------------------------
    // Matrix member functions
    // ---------------------------------------------------------------------------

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
        double *ptr = m.data();
        for (std::size_t i = 0; i < rows * cols; ++i)
        {
            ptr[i] = dist(gen);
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

    // ---------------------------------------------------------------------------
    // Sequential (transpose-optimised)
    // ---------------------------------------------------------------------------

    Matrix multiply_sequential(const Matrix &a, const Matrix &b)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument(
                "multiply_sequential: incompatible dimensions");
        }

        const std::size_t M = a.rows();
        const std::size_t N = b.cols();
        const std::size_t K = a.cols();

        Matrix result(M, N);
        Matrix b_t = b.transpose(); // access b column-wise via row of b_t

        const double *A = a.data();
        const double *Bt = b_t.data();
        double *C = result.data();

        for (std::size_t i = 0; i < M; ++i)
        {
            for (std::size_t j = 0; j < N; ++j)
            {
                double sum = 0.0;
                const double *a_row = A + i * K;
                const double *bt_row = Bt + j * K;
                for (std::size_t k = 0; k < K; ++k)
                {
                    sum += a_row[k] * bt_row[k];
                }
                C[i * N + j] = sum;
            }
        }
        return result;
    }

    // ---------------------------------------------------------------------------
    // Cache-blocked sequential
    // ---------------------------------------------------------------------------

    Matrix multiply_blocked(const Matrix &a, const Matrix &b, std::size_t block_size)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument(
                "multiply_blocked: incompatible dimensions");
        }
        if (block_size == 0)
            block_size = 64;

        const std::size_t M = a.rows();
        const std::size_t N = b.cols();
        const std::size_t K = a.cols();

        Matrix result(M, N);
        const double *A = a.data();
        const double *B = b.data();
        double *C = result.data();

        for (std::size_t ii = 0; ii < M; ii += block_size)
        {
            const std::size_t i_end = std::min(M, ii + block_size);
            for (std::size_t jj = 0; jj < N; jj += block_size)
            {
                const std::size_t j_end = std::min(N, jj + block_size);
                for (std::size_t kk = 0; kk < K; kk += block_size)
                {
                    const std::size_t k_end = std::min(K, kk + block_size);
                    // Micro-kernel: accumulate tile (ii:i_end, jj:j_end, kk:k_end)
                    for (std::size_t i = ii; i < i_end; ++i)
                    {
                        for (std::size_t j = jj; j < j_end; ++j)
                        {
                            double sum = 0.0;
                            for (std::size_t k = kk; k < k_end; ++k)
                            {
                                sum += A[i * K + k] * B[k * N + j];
                            }
                            C[i * N + j] += sum;
                        }
                    }
                }
            }
        }
        return result;
    }

    // ---------------------------------------------------------------------------
    // Parallel (row-partition, transpose-optimised)
    // ---------------------------------------------------------------------------

    Matrix multiply_parallel(const Matrix &a, const Matrix &b, std::size_t num_threads)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument(
                "multiply_parallel: incompatible dimensions");
        }
        if (num_threads == 0)
            num_threads = 1;

        const std::size_t M = a.rows();
        const std::size_t N = b.cols();
        const std::size_t K = a.cols();

        Matrix result(M, N);
        Matrix b_t = b.transpose();

        const double *A = a.data();
        const double *Bt = b_t.data();
        double *C = result.data();

        ThreadPool pool(num_threads);
        std::vector<std::future<void>> futures;
        futures.reserve(num_threads);

        // Distribute rows as evenly as possible (handles M not divisible by threads).
        const std::size_t base_rows = M / num_threads;
        const std::size_t remainder = M % num_threads;
        std::size_t row_start = 0;

        for (std::size_t t = 0; t < num_threads && row_start < M; ++t)
        {
            const std::size_t row_end = row_start + base_rows + (t < remainder ? 1 : 0);
            futures.push_back(pool.enqueue([row_start, row_end, N, K, A, Bt, C]()
                                           {
            for (std::size_t i = row_start; i < row_end; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    double sum = 0.0;
                    const double* a_row  = A  + i * K;
                    const double* bt_row = Bt + j * K;
                    for (std::size_t k = 0; k < K; ++k) {
                        sum += a_row[k] * bt_row[k];
                    }
                    C[i * N + j] = sum;
                }
            } }));
            row_start = row_end;
        }

        for (auto &f : futures)
        {
            f.get(); // re-throws any exception from the worker
        }
        return result;
    }

    // ---------------------------------------------------------------------------
    // Parallel + cache-blocked
    // ---------------------------------------------------------------------------

    Matrix multiply_parallel_blocked(const Matrix &a, const Matrix &b,
                                     std::size_t num_threads,
                                     std::size_t block_size)
    {
        if (a.cols() != b.rows())
        {
            throw std::invalid_argument(
                "multiply_parallel_blocked: incompatible dimensions");
        }
        if (num_threads == 0)
            num_threads = 1;
        if (block_size == 0)
            block_size = 64;

        const std::size_t M = a.rows();
        const std::size_t N = b.cols();
        const std::size_t K = a.cols();

        Matrix result(M, N);
        const double *A = a.data();
        const double *B = b.data();
        double *C = result.data();

        // Build a list of (i-tile, j-tile) pairs and distribute across threads.
        std::vector<std::pair<std::size_t, std::size_t>> tiles;
        for (std::size_t ii = 0; ii < M; ii += block_size)
        {
            for (std::size_t jj = 0; jj < N; jj += block_size)
            {
                tiles.emplace_back(ii, jj);
            }
        }

        ThreadPool pool(num_threads);
        std::vector<std::future<void>> futures;
        futures.reserve(tiles.size());

        for (auto [ii, jj] : tiles)
        {
            futures.push_back(pool.enqueue(
                [ii, jj, block_size, M, N, K, A, B, C]()
                {
                    const std::size_t i_end = std::min(M, ii + block_size);
                    const std::size_t j_end = std::min(N, jj + block_size);
                    for (std::size_t kk = 0; kk < K; kk += block_size)
                    {
                        const std::size_t k_end = std::min(K, kk + block_size);
                        for (std::size_t i = ii; i < i_end; ++i)
                        {
                            for (std::size_t j = jj; j < j_end; ++j)
                            {
                                double sum = 0.0;
                                for (std::size_t k = kk; k < k_end; ++k)
                                {
                                    sum += A[i * K + k] * B[k * N + j];
                                }
                                C[i * N + j] += sum;
                            }
                        }
                    }
                }));
        }

        for (auto &f : futures)
        {
            f.get();
        }
        return result;
    }

} // namespace pcl
