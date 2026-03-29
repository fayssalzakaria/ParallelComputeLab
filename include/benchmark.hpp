#pragma once

#include <chrono>
#include <functional>
#include <iostream>
#include <string>

namespace pcl {

class ScopedTimer {
public:
    explicit ScopedTimer(std::string label)
        : label_(std::move(label)), start_(std::chrono::high_resolution_clock::now()) {}

    ~ScopedTimer() {
        const auto end = std::chrono::high_resolution_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start_).count();
        std::cout << label_ << ": " << ms << " ms\n";
    }

private:
    std::string label_;
    std::chrono::high_resolution_clock::time_point start_;
};

template <typename Func>
double measure_seconds(Func&& func) {
    const auto start = std::chrono::high_resolution_clock::now();
    std::forward<Func>(func)();
    const auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(end - start).count();
}

}  // namespace pcl
