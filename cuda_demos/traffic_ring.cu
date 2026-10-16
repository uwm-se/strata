// CUDA Nagel-Schreckenberg traffic ring.
// Configuration and update match strata/demos/traffic_ring/dsl.py:
//   8000 steps, road length 500, density 0.4 (200 cars), vmax 5,
//   slow probability 0.3, seed 13.
// Cars start at a sorted sample without replacement. Slowdown noise is the
// float32 stream from a second Generator seeded with seed + 17.
// Each step accelerates, brakes to the gap, randomly slows, then moves.

#include "common/cuda_check.cuh"
#include "common/numpy_rng.hpp"
#include "common/step_csv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kSteps = 8000;
constexpr int kRoadLength = 500;
constexpr double kDensity = 0.4;
constexpr int kVmax = 5;
constexpr float kSlowProb = 0.3f;
constexpr int kSeed = 13;
constexpr int kBlock = 128;

int python_round_nonneg(double value) {
    const double floor_value = std::floor(value);
    const double diff = value - floor_value;
    const int base = static_cast<int>(floor_value);
    if (diff > 0.5) {
        return base + 1;
    }
    if (diff < 0.5) {
        return base;
    }
    return (base % 2 == 0) ? base : base + 1;
}

__global__ void clear_occupancy(uint8_t* occ, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        occ[i] = 0;
    }
}

__global__ void mark_occupancy(const int* pos, uint8_t* occ, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        occ[pos[i]] = 1;
    }
}

__global__ void nagel_schreckenberg(
    int* pos,
    int* speed,
    const uint8_t* occ,
    const float* rand_row,
    int n,
    int road_length,
    int vmax,
    float slow_prob) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int v = speed[i];
    if (v < vmax) {
        v += 1;
    }
    int gap = v;
    const int p = pos[i];
    for (int d = 1; d <= vmax; ++d) {
        if (d > v) {
            break;
        }
        const int ahead = (p + d) % road_length;
        if (occ[ahead] != 0) {
            gap = d - 1;
            break;
        }
    }
    if (v > gap) {
        v = gap;
    }
    if (v > 0 && rand_row[i] < slow_prob) {
        v -= 1;
    }
    pos[i] = (p + v) % road_length;
    speed[i] = v;
}

__global__ void record_traffic_trace(const int* speed, int n, int road_length, float* mean_trace, float* flow_trace, int step) {
    __shared__ int shared[128];
    const int tid = threadIdx.x;
    int local = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        local += speed[i];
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
        const float speed_sum = static_cast<float>(shared[0]);
        mean_trace[step] = speed_sum / static_cast<float>(n);
        flow_trace[step] = speed_sum / static_cast<float>(road_length);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const RunArgs args = parse_run_args(argc, argv, kSteps, default_result_csv(argv[0], "traffic_ring.csv"));
    const int steps = args.steps;
    int car_count = python_round_nonneg(kDensity * static_cast<double>(kRoadLength));
    if (car_count < 1) {
        car_count = 1;
    }

    numpy_rng::Generator placement(kSeed);
    auto picked = placement.choice_without_replacement(kRoadLength, car_count);
    std::vector<int> pos(picked.size());
    for (size_t i = 0; i < picked.size(); ++i) {
        pos[i] = static_cast<int>(picked[i]);
    }
    std::sort(pos.begin(), pos.end());
    std::vector<int> speed(car_count, 0);

    numpy_rng::Generator slowdown(static_cast<uint64_t>(kSeed + 17));
    std::vector<float> rand_matrix(static_cast<size_t>(steps) * static_cast<size_t>(car_count));
    for (float& value : rand_matrix) {
        value = slowdown.random_f32();
    }

    int* d_pos = nullptr;
    int* d_speed = nullptr;
    uint8_t* d_occ = nullptr;
    float* d_rand = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pos, car_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_speed, car_count * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_occ, kRoadLength * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_rand, rand_matrix.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_pos, pos.data(), car_count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_speed, speed.data(), car_count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rand, rand_matrix.data(), rand_matrix.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int car_grid = (car_count + kBlock - 1) / kBlock;
    const int road_grid = (kRoadLength + kBlock - 1) / kBlock;
    float* d_mean = steps > 0 ? nullptr : nullptr;
    float* d_flow = nullptr;
    if (steps > 0) {
        CUDA_CHECK(cudaMalloc(&d_mean, static_cast<size_t>(steps) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_flow, static_cast<size_t>(steps) * sizeof(float)));
    }
    TraceCsv csv(
        "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,wall_fps,cumulative_wall_time_s,"
        "simulation_step_s,cumulative_simulation_s,host_materialization_s,metrics_capture_s,frame_total_observed_s,"
        "prepare_kernel_s,mark_kernel_s,update_kernel_s,trace_kernel_s,total_kernel_s,host_sync_to_cpu_s,host_upload_s,"
        "cpu_rss_bytes,gpu_pool_used_bytes,gpu_pool_reserved_bytes,gpu_device_free_bytes,gpu_device_total_bytes,"
        "occupied_cells,density,mean_speed,flow",
        1.0,
        12,
        4);
    auto started = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
        const auto step_started = std::chrono::steady_clock::now();
        clear_occupancy<<<road_grid, kBlock>>>(d_occ, kRoadLength);
        mark_occupancy<<<car_grid, kBlock>>>(d_pos, d_occ, car_count);
        const float* row = d_rand + static_cast<size_t>(step) * static_cast<size_t>(car_count);
        nagel_schreckenberg<<<car_grid, kBlock>>>(d_pos, d_speed, d_occ, row, car_count, kRoadLength, kVmax, kSlowProb);
        record_traffic_trace<<<1, kBlock>>>(d_speed, car_count, kRoadLength, d_mean, d_flow, step);
        CUDA_CHECK(cudaDeviceSynchronize());
        csv.add_step(std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count());
    }
    CUDA_CHECK_LAST();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::vector<float> mean_trace(static_cast<size_t>(steps));
    std::vector<float> flow_trace(static_cast<size_t>(steps));
    if (steps > 0) {
        CUDA_CHECK(cudaMemcpy(mean_trace.data(), d_mean, static_cast<size_t>(steps) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(flow_trace.data(), d_flow, static_cast<size_t>(steps) * sizeof(float), cudaMemcpyDeviceToHost));
    }
    std::vector<std::string> demo_rows(static_cast<size_t>(steps));
    for (int step = 0; step < steps; ++step) {
        demo_rows[static_cast<size_t>(step)] = std::to_string(car_count) + "," + csv_float(kDensity) + "," +
            csv_float(static_cast<double>(mean_trace[static_cast<size_t>(step)])) + "," +
            csv_float(static_cast<double>(flow_trace[static_cast<size_t>(step)]));
    }
    csv.write(args.csv_path, demo_rows);

    CUDA_CHECK(cudaMemcpy(speed.data(), d_speed, car_count * sizeof(int), cudaMemcpyDeviceToHost));
    long long speed_sum = 0;
    for (int value : speed) {
        speed_sum += value;
    }
    const double mean_speed = static_cast<double>(speed_sum) / static_cast<double>(car_count);
    const double flow = static_cast<double>(speed_sum) / static_cast<double>(kRoadLength);

    std::cout << "{\n";
    std::cout << "  \"demo\": \"traffic_ring\",\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"road_length\": " << kRoadLength << ",\n";
    std::cout << "  \"density\": " << kDensity << ",\n";
    std::cout << "  \"car_count\": " << car_count << ",\n";
    std::cout << "  \"vmax\": " << kVmax << ",\n";
    std::cout << "  \"slow_prob\": " << kSlowProb << ",\n";
    std::cout << "  \"seed\": " << kSeed << ",\n";
    std::cout << "  \"csv_path\": \"" << args.csv_path << "\",\n";
    std::cout << "  \"occupied_cells\": " << car_count << ",\n";
    std::cout << "  \"mean_speed\": " << mean_speed << ",\n";
    std::cout << "  \"flow\": " << flow << ",\n";
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
