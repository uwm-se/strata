#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s (%s) at %s:%d\n", cudaGetErrorString(err), expr, file, line);
        std::exit(1);
    }
}

#define CUDA_CHECK(expr) cuda_check((expr), #expr, __FILE__, __LINE__)

inline void cuda_check_last(const char* file, int line) {
    cuda_check(cudaGetLastError(), "kernel", file, line);
}

#define CUDA_CHECK_LAST() cuda_check_last(__FILE__, __LINE__)

inline int parse_steps(int argc, char** argv, int default_steps) {
    int steps = default_steps;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--steps") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--steps requires a value\n");
                std::exit(2);
            }
            steps = std::atoi(argv[++i]);
        } else if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            std::printf("Usage: %s [--steps N]\n", argv[0]);
            std::printf("Default steps: %d (Strata demo default)\n", default_steps);
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg);
            std::exit(2);
        }
    }
    if (steps < 0) {
        std::fprintf(stderr, "steps must be non-negative\n");
        std::exit(2);
    }
    return steps;
}

struct RunArgs {
    int steps = 0;
    std::string csv_path;
};

inline RunArgs parse_run_args(int argc, char** argv, int default_steps, const std::string& default_csv) {
    RunArgs args;
    args.steps = default_steps;
    args.csv_path = default_csv;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--steps") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--steps requires a value\n");
                std::exit(2);
            }
            args.steps = std::atoi(argv[++i]);
        } else if (std::strcmp(arg, "--csv") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--csv requires a path\n");
                std::exit(2);
            }
            args.csv_path = argv[++i];
        } else if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            std::printf("Usage: %s [--steps N] [--csv PATH]\n", argv[0]);
            std::printf("Default steps: %d\n", default_steps);
            std::printf("Default CSV: %s\n", default_csv.c_str());
            std::printf("The CSV is written once after the simulation finishes.\n");
            std::exit(0);
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg);
            std::exit(2);
        }
    }
    if (args.steps < 0) {
        std::fprintf(stderr, "steps must be non-negative\n");
        std::exit(2);
    }
    return args;
}
