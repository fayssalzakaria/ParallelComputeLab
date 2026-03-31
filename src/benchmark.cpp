#include "benchmark.hpp"

#include <iomanip>
#include <limits>
#include <vector>

namespace pcl
{

    std::vector<ScalabilityPoint> scalability_sweep(
        std::function<void()> sequential_fn,
        std::function<void(std::size_t)> parallel_fn,
        const std::vector<std::size_t> &thread_counts,
        std::size_t repetitions)
    {
        double seq_time = std::numeric_limits<double>::max();
        for (std::size_t r = 0; r < repetitions; ++r)
        {
            const double t = measure_seconds(sequential_fn);
            if (t < seq_time)
                seq_time = t;
        }

        std::vector<ScalabilityPoint> results;
        results.reserve(thread_counts.size());

        for (std::size_t threads : thread_counts)
        {
            double par_time = std::numeric_limits<double>::max();
            for (std::size_t r = 0; r < repetitions; ++r)
            {
                const double t = measure_seconds([&]()
                                                 { parallel_fn(threads); });
                if (t < par_time)
                    par_time = t;
            }
            const double speedup = seq_time / par_time;
            const double efficiency = speedup / static_cast<double>(threads);
            results.push_back({threads, par_time, speedup, efficiency});
        }

        return results;
    }

    void write_csv(std::ostream &out,
                   const std::string &label,
                   const std::vector<ScalabilityPoint> &points)
    {
        out << "# " << label << "\n";
        out << "threads,time_s,speedup,efficiency\n";
        out << std::fixed << std::setprecision(6);
        for (const auto &p : points)
        {
            out << p.num_threads << ','
                << p.time_seconds << ','
                << p.speedup << ','
                << p.efficiency << '\n';
        }
    }

} // namespace pcl
