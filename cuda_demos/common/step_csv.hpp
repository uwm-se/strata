#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

inline std::string csv_float(double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.16g", value);
    if (std::strtod(buf, nullptr) == value) {
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return buf;
}

inline std::string default_result_csv(const char* argv0, const char* filename) {
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return (std::filesystem::path(buf).parent_path() / "results" / filename).string();
    }
#else
    (void)argv0;
#endif
    return (std::filesystem::path(argv0).parent_path() / "results" / filename).string();
}

// Per-step rows are kept in memory and written once. Kernel profile columns stay
// blank, matching an unprofiled Strata baseline CSV.
class TraceCsv {
public:
    TraceCsv(std::string header, double sim_step_seconds, int blank_columns, int demo_columns)
        : header_(std::move(header)),
          sim_dt_(sim_step_seconds),
          blank_columns_(blank_columns),
          demo_columns_(demo_columns) {}

    void add_step(double wall_step_s) {
        cumulative_ += wall_step_s;
        walls_.push_back(wall_step_s);
        cumulative_at_.push_back(cumulative_);
    }

    int size() const { return static_cast<int>(walls_.size()); }

    void write(const std::string& path, const std::vector<std::string>& demo_rows) const {
        if (static_cast<int>(demo_rows.size()) != size()) {
            std::fprintf(stderr, "CSV demo rows (%zu) do not match timed steps (%d)\n", demo_rows.size(), size());
            std::exit(1);
        }
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            std::fprintf(stderr, "Could not write CSV %s\n", path.c_str());
            std::exit(1);
        }
        out << header_ << '\n';
        for (int i = 0; i < size(); ++i) {
            const int frame = i + 1;
            const double wall = walls_[static_cast<size_t>(i)];
            const double cumulative = cumulative_at_[static_cast<size_t>(i)];
            const double sim_time = static_cast<double>(frame) * sim_dt_;
            const double sim_fps = cumulative > 0.0 ? sim_time / cumulative : 0.0;
            const double step_fps = cumulative > 0.0 ? static_cast<double>(frame) / cumulative : 0.0;
            const double wall_fps = wall > 0.0 ? 1.0 / wall : 0.0;
            out << frame << ',' << csv_float(sim_dt_) << ',' << csv_float(sim_time) << ',' << csv_float(sim_fps) << ','
                << csv_float(step_fps) << ',' << csv_float(wall) << ',' << csv_float(wall_fps) << ','
                << csv_float(cumulative) << ',' << csv_float(wall) << ',' << csv_float(cumulative) << ",0.0,0.0,"
                << csv_float(wall);
            for (int blank = 0; blank < blank_columns_; ++blank) {
                out << ',';
            }
            if (demo_rows[static_cast<size_t>(i)].empty()) {
                for (int demo = 0; demo < demo_columns_; ++demo) {
                    out << ',';
                }
            } else {
                out << ',' << demo_rows[static_cast<size_t>(i)];
            }
            out << '\n';
        }
    }

private:
    std::string header_;
    double sim_dt_;
    int blank_columns_;
    int demo_columns_;
    double cumulative_ = 0.0;
    std::vector<double> walls_;
    std::vector<double> cumulative_at_;
};
