#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace pcl
{

    /**
     * @brief A fixed-size thread pool with a shared task queue.
     *
     * Workers pull tasks from a mutex-protected queue. Tasks are submitted via
     * enqueue(), which returns a std::future so callers can synchronise on results
     * or propagate exceptions.
     *
     * Design notes:
     *  - stop_ is set under the queue lock so workers either see it before
     *    waiting or wake up via notify_all() and drain remaining tasks.
     *  - pending_tasks_ tracks in-flight work, enabling wait_all() without
     *    external bookkeeping.
     */
    class ThreadPool
    {
    public:
        /// Construct a pool with @p thread_count worker threads (min 1).
        explicit ThreadPool(std::size_t thread_count);

        ThreadPool(const ThreadPool &) = delete;
        ThreadPool &operator=(const ThreadPool &) = delete;

        /// Block until all queued and running tasks complete, then join workers.
        ~ThreadPool();

        /**
         * @brief Submit a callable and return a future for its result.
         *
         * @tparam F   Any callable type.
         * @tparam Args Argument types (forwarded).
         * @return std::future<invoke_result_t<F, Args...>>
         * @throws std::runtime_error if the pool has been stopped.
         */
        template <typename F, typename... Args>
        auto enqueue(F &&f, Args &&...args)
            -> std::future<std::invoke_result_t<F, Args...>>;

        /**
         * @brief Block until every previously submitted task has completed.
         *
         * Useful for bulk-submit / barrier patterns without destroying the pool.
         */
        void wait_all();

        /// Number of worker threads in this pool.
        [[nodiscard]] std::size_t size() const noexcept { return workers_.size(); }

        /// Approximate number of tasks currently pending (queued + running).
        [[nodiscard]] std::size_t pending() const noexcept
        {
            return pending_tasks_.load(std::memory_order_relaxed);
        }

    private:
        std::vector<std::thread> workers_;
        std::queue<std::function<void()>> tasks_;
        std::mutex queue_mutex_;
        std::condition_variable condition_;
        std::condition_variable done_condition_;
        std::atomic<std::size_t> pending_tasks_{0};
        bool stop_{false};
    };

    // --------------------------------------------------------------------------
    // Template implementation
    // --------------------------------------------------------------------------

    template <typename F, typename... Args>
    auto ThreadPool::enqueue(F &&f, Args &&...args)
        -> std::future<std::invoke_result_t<F, Args...>>
    {
        using ReturnType = std::invoke_result_t<F, Args...>;

        auto task = std::make_shared<std::packaged_task<ReturnType()>>(
            std::bind(std::forward<F>(f), std::forward<Args>(args)...));

        std::future<ReturnType> result = task->get_future();

        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            if (stop_)
            {
                throw std::runtime_error("ThreadPool: cannot enqueue after shutdown");
            }
            pending_tasks_.fetch_add(1, std::memory_order_relaxed);
            tasks_.emplace([task]()
                           { (*task)(); });
        }
        condition_.notify_one();
        return result;
    }

} // namespace pcl
