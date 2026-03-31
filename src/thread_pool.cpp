#include "thread_pool.hpp"

#include <stdexcept>

namespace pcl
{

    ThreadPool::ThreadPool(std::size_t thread_count)
    {
        if (thread_count == 0)
        {
            thread_count = 1;
        }

        workers_.reserve(thread_count);
        for (std::size_t i = 0; i < thread_count; ++i)
        {
            workers_.emplace_back([this]()
                                  {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex_);
                    condition_.wait(lock, [this]() {
                        return stop_ || !tasks_.empty();
                    });
                    if (stop_ && tasks_.empty()) {
                        return;
                    }
                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                // Execute outside the lock so other threads can dequeue.
                task();

                // Decrement and notify wait_all() if everything is done.
                if (pending_tasks_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    done_condition_.notify_all();
                }
            } });
        }
    }

    ThreadPool::~ThreadPool()
    {
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            stop_ = true;
        }
        condition_.notify_all();
        for (auto &worker : workers_)
        {
            if (worker.joinable())
            {
                worker.join();
            }
        }
    }

    void ThreadPool::wait_all()
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        done_condition_.wait(lock, [this]()
                             { return pending_tasks_.load(std::memory_order_acquire) == 0; });
    }

} // namespace pcl
