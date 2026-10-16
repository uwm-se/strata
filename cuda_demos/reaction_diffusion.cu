// CUDA Gray-Scott reaction-diffusion.
// Configuration and update match strata/demos/reaction_diffusion/dsl.py:
//   8000 steps, 512x512, Da 1.0, Db 0.5, feed 0.055, kill 0.062, dt 0.016,
//   centered seed patch 16x16 with A=0.5 and B=0.25 (elsewhere A=1, B=0).
// Laplacian is a periodic 4-neighbor stencil. Values are clamped to [0, 1].

#include "common/cuda_check.cuh"
#include "common/step_csv.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kSteps = 8000;
constexpr int kWidth = 512;
constexpr int kHeight = 512;
constexpr int kSeedSize = 16;
constexpr float kDa = 1.0f;
constexpr float kDb = 0.5f;
constexpr float kFeed = 0.055f;
constexpr float kKill = 0.062f;
constexpr float kDt = 0.016f;
constexpr int kBlock = 256;

__global__ void rd_update(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ a_next,
    float* __restrict__ b_next,
    int width,
    int height,
    float da,
    float db,
    float feed,
    float kill,
    float dt) {
    const int n = width * height;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int x = idx % width;
    const int y = idx / width;
    const int xm = (x + width - 1) % width;
    const int xp = (x + 1) % width;
    const int ym = (y + height - 1) % height;
    const int yp = (y + 1) % height;
    const float av = a[idx];
    const float bv = b[idx];
    const float lap_a = a[y * width + xm] + a[y * width + xp] + a[ym * width + x] + a[yp * width + x] - 4.0f * av;
    const float lap_b = b[y * width + xm] + b[y * width + xp] + b[ym * width + x] + b[yp * width + x] - 4.0f * bv;
    const float ab2 = av * bv * bv;
    float next_a = av + (da * lap_a - ab2 + feed * (1.0f - av)) * dt;
    float next_b = bv + (db * lap_b + ab2 - (kill + feed) * bv) * dt;
    if (next_a < 0.0f) next_a = 0.0f;
    if (next_a > 1.0f) next_a = 1.0f;
    if (next_b < 0.0f) next_b = 0.0f;
    if (next_b > 1.0f) next_b = 1.0f;
    a_next[idx] = next_a;
    b_next[idx] = next_b;
}

__device__ void atomic_max_float(float* addr, float value) {
    int* addr_i = reinterpret_cast<int*>(addr);
    int old = *addr_i;
    while (__int_as_float(old) < value) {
        const int assumed = old;
        old = atomicCAS(addr_i, assumed, __float_as_int(value));
        if (old == assumed) {
            return;
        }
    }
}

__global__ void rd_reduce_sums(const float* a, const float* b, int n, double* sum_a, double* sum_b, float* max_b) {
    __shared__ double shared_a[256];
    __shared__ double shared_b[256];
    __shared__ float shared_max[256];
    const int tid = threadIdx.x;
    double local_a = 0.0;
    double local_b = 0.0;
    float local_max = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        local_a += static_cast<double>(a[i]);
        const float bv = b[i];
        local_b += static_cast<double>(bv);
        if (bv > local_max) {
            local_max = bv;
        }
    }
    shared_a[tid] = local_a;
    shared_b[tid] = local_b;
    shared_max[tid] = local_max;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared_a[tid] += shared_a[tid + offset];
            shared_b[tid] += shared_b[tid + offset];
            if (shared_max[tid + offset] > shared_max[tid]) {
                shared_max[tid] = shared_max[tid + offset];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(sum_a, shared_a[0]);
        atomicAdd(sum_b, shared_b[0]);
        atomic_max_float(max_b, shared_max[0]);
    }
}

__global__ void rd_reduce_var(const float* b, int n, double mean_b, double* var_sum) {
    __shared__ double shared[256];
    const int tid = threadIdx.x;
    double local = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += blockDim.x * gridDim.x) {
        const double d = static_cast<double>(b[i]) - mean_b;
        local += d * d;
    }
    shared[tid] = local;
    __syncthreads();
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(var_sum, shared[0]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const RunArgs args = parse_run_args(argc, argv, kSteps, default_result_csv(argv[0], "reaction_diffusion.csv"));
    const int steps = args.steps;
    const int cells = kWidth * kHeight;
    std::vector<float> a(cells, 1.0f);
    std::vector<float> b(cells, 0.0f);
    const int x0 = (kWidth - kSeedSize) / 2;
    const int y0 = (kHeight - kSeedSize) / 2;
    for (int y = y0; y < y0 + kSeedSize; ++y) {
        for (int x = x0; x < x0 + kSeedSize; ++x) {
            a[y * kWidth + x] = 0.5f;
            b[y * kWidth + x] = 0.25f;
        }
    }

    float *d_a = nullptr, *d_b = nullptr, *d_a_next = nullptr, *d_b_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, cells * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, cells * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a_next, cells * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b_next, cells * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), cells * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), cells * sizeof(float), cudaMemcpyHostToDevice));

    const int grid = (cells + kBlock - 1) / kBlock;
    const int reduce_grid = 128;
    double* d_sum_a = nullptr;
    double* d_sum_b = nullptr;
    double* d_var = nullptr;
    float* d_max_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sum_a, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_sum_b, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_var, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_max_b, sizeof(float)));
    std::vector<double> mean_a_trace(static_cast<size_t>(steps));
    std::vector<double> mean_b_trace(static_cast<size_t>(steps));
    std::vector<double> max_b_trace(static_cast<size_t>(steps));
    std::vector<double> std_b_trace(static_cast<size_t>(steps));
    TraceCsv csv(
        "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,wall_fps,cumulative_wall_time_s,"
        "simulation_step_s,cumulative_simulation_s,host_materialization_s,metrics_capture_s,frame_total_observed_s,"
        "update_kernel_s,commit_kernel_s,total_kernel_s,host_sync_to_cpu_s,host_upload_s,cpu_rss_bytes,"
        "gpu_pool_used_bytes,gpu_pool_reserved_bytes,gpu_device_free_bytes,gpu_device_total_bytes,mean_a,mean_b,max_b,std_b",
        0.016,
        10,
        4);
    auto started = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
        const auto step_started = std::chrono::steady_clock::now();
        rd_update<<<grid, kBlock>>>(d_a, d_b, d_a_next, d_b_next, kWidth, kHeight, kDa, kDb, kFeed, kKill, kDt);
        std::swap(d_a, d_a_next);
        std::swap(d_b, d_b_next);
        CUDA_CHECK(cudaDeviceSynchronize());
        csv.add_step(std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count());

        CUDA_CHECK(cudaMemset(d_sum_a, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_sum_b, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_var, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_max_b, 0, sizeof(float)));
        rd_reduce_sums<<<reduce_grid, kBlock>>>(d_a, d_b, cells, d_sum_a, d_sum_b, d_max_b);
        double sum_a = 0.0;
        double sum_b = 0.0;
        float max_b = 0.0f;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&sum_a, d_sum_a, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sum_b, d_sum_b, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&max_b, d_max_b, sizeof(float), cudaMemcpyDeviceToHost));
        const double mean_a = sum_a / static_cast<double>(cells);
        const double mean_b = sum_b / static_cast<double>(cells);
        rd_reduce_var<<<reduce_grid, kBlock>>>(d_b, cells, mean_b, d_var);
        double var_sum = 0.0;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&var_sum, d_var, sizeof(double), cudaMemcpyDeviceToHost));
        mean_a_trace[static_cast<size_t>(step)] = mean_a;
        mean_b_trace[static_cast<size_t>(step)] = mean_b;
        max_b_trace[static_cast<size_t>(step)] = static_cast<double>(max_b);
        std_b_trace[static_cast<size_t>(step)] = std::sqrt(var_sum / static_cast<double>(cells));
    }
    CUDA_CHECK_LAST();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::vector<std::string> demo_rows(static_cast<size_t>(steps));
    for (int step = 0; step < steps; ++step) {
        demo_rows[static_cast<size_t>(step)] = csv_float(mean_a_trace[static_cast<size_t>(step)]) + "," +
            csv_float(mean_b_trace[static_cast<size_t>(step)]) + "," + csv_float(max_b_trace[static_cast<size_t>(step)]) +
            "," + csv_float(std_b_trace[static_cast<size_t>(step)]);
    }
    csv.write(args.csv_path, demo_rows);

    CUDA_CHECK(cudaMemcpy(a.data(), d_a, cells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), d_b, cells * sizeof(float), cudaMemcpyDeviceToHost));
    double sum_a = 0.0;
    double sum_b = 0.0;
    double max_b = 0.0;
    for (int i = 0; i < cells; ++i) {
        sum_a += a[i];
        sum_b += b[i];
        if (b[i] > max_b) {
            max_b = b[i];
        }
    }
    const double mean_a = sum_a / cells;
    const double mean_b = sum_b / cells;
    double var_b = 0.0;
    for (float value : b) {
        const double d = static_cast<double>(value) - mean_b;
        var_b += d * d;
    }
    const double std_b = std::sqrt(var_b / cells);
    const double sim_time = static_cast<double>(steps) * static_cast<double>(kDt);

    std::cout << "{\n";
    std::cout << "  \"demo\": \"reaction_diffusion\",\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"width\": " << kWidth << ",\n";
    std::cout << "  \"height\": " << kHeight << ",\n";
    std::cout << "  \"da\": " << kDa << ",\n";
    std::cout << "  \"db\": " << kDb << ",\n";
    std::cout << "  \"feed\": " << kFeed << ",\n";
    std::cout << "  \"kill\": " << kKill << ",\n";
    std::cout << "  \"dt\": " << kDt << ",\n";
    std::cout << "  \"seed_size\": " << kSeedSize << ",\n";
    std::cout << "  \"csv_path\": \"" << args.csv_path << "\",\n";
    std::cout << "  \"mean_a\": " << mean_a << ",\n";
    std::cout << "  \"mean_b\": " << mean_b << ",\n";
    std::cout << "  \"max_b\": " << max_b << ",\n";
    std::cout << "  \"std_b\": " << std_b << ",\n";
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? sim_time / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
