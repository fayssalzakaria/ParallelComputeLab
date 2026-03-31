#pragma once

#include <cstddef>
#include <random>
#include <stdexcept>
#include <vector>

namespace pcl
{

    /**
     * @brief Dense row-major matrix of doubles.
     *
     * Layout: element (i, j) is stored at data_[i * cols_ + j].
     * All accesses are bounds-checked via std::vector::at() in debug builds.
     */
    class Matrix
    {
    public:
        Matrix() = default;
        Matrix(std::size_t rows, std::size_t cols);

        [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
        [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

        double &operator()(std::size_t r, std::size_t c);
        double operator()(std::size_t r, std::size_t c) const;

        /// Element-wise raw pointer for SIMD / cache-friendly inner loops.
        [[nodiscard]] const double *data() const noexcept { return data_.data(); }
        [[nodiscard]] double *data() noexcept { return data_.data(); }

        /// Fill with uniform random values in [0, 1) seeded by @p seed.
        [[nodiscard]] static Matrix random(std::size_t rows, std::size_t cols, unsigned seed);

        /// Return the transpose (new allocation).
        [[nodiscard]] Matrix transpose() const;

        /// True iff every element difference is within @p eps.
        [[nodiscard]] bool almost_equal(const Matrix &other, double eps = 1e-9) const;

    private:
        std::size_t rows_{0};
        std::size_t cols_{0};
        std::vector<double> data_;
    };

    // ---------------------------------------------------------------------------
    // Free functions
    // ---------------------------------------------------------------------------

    /**
     * @brief Naïve O(N³) sequential matrix multiplication (transpose optimised).
     *
     * The right-hand operand is transposed before the inner loop so both operands
     * are accessed row-by-row, staying in L1/L2 cache for moderate matrix sizes.
     */
    [[nodiscard]] Matrix multiply_sequential(const Matrix &a, const Matrix &b);

    /**
     * @brief Cache-blocked sequential multiplication.
     *
     * Splits the (i, j, k) loops into tiles of size @p block_size × @p block_size.
     * Typically outperforms the naïve version for matrices that don't fit in L2.
     *
     * @param block_size  Tile size; defaults to 64 (tuned for 64 B cache lines and
     *                    8-byte doubles → 8 doubles per cache line, 64×64 tile fits
     *                    in ≈ 32 KB L1).
     */
    [[nodiscard]] Matrix multiply_blocked(const Matrix &a, const Matrix &b,
                                          std::size_t block_size = 64);

    /**
     * @brief Row-partitioned parallel multiplication using a ThreadPool.
     *
     * The output rows are divided into @p num_threads contiguous blocks.  Each
     * block is submitted as an independent task, so threads never share write
     * destinations and no additional synchronisation is required inside the tasks.
     *
     * Uses the transposed form of @p b so the inner loop is cache-friendly on
     * both operands.
     */
    [[nodiscard]] Matrix multiply_parallel(const Matrix &a, const Matrix &b,
                                           std::size_t num_threads);

    /**
     * @brief Cache-blocked parallel multiplication.
     *
     * Combines tiling with thread-level parallelism for large matrices.
     * Each thread handles a subset of (i-tile, j-tile) pairs.
     */
    [[nodiscard]] Matrix multiply_parallel_blocked(const Matrix &a, const Matrix &b,
                                                   std::size_t num_threads,
                                                   std::size_t block_size = 64);

} // namespace pcl
