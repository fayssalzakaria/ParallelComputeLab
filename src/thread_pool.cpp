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

        for (std::size_t i = 0; i < thread_count; ++i)
        {
            workers_.emplace_back([this]()
                                  {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex_);
                    condition_.wait(lock, [this]() { return stop_ || !tasks_.empty(); });
                    if (stop_ && tasks_.empty()) {
                        return;
                    }
                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                task();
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

}
