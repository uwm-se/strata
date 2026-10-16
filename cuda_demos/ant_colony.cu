// CUDA ant-colony foraging.
// Configuration and update match strata/demos/ant_colony/dsl.py:
//   8000 steps, 512x512 grid, 50000 ants, food amount 60000,
//   food radius 18, nest radius 8, deposits 0.60 / 0.25,
//   evaporation 0.985, diffusion 0.12, pheromone weight 3,
//   target weight 180, forward bias 1.8, food weight 12,
//   noise weight 0.35, boundary padding 8, seed 13.
// Nest is the grid center. Food is centered at (0.78w, 0.24h).
// Ants are placed with the same NumPy Generator draws as the Strata demo.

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
constexpr int kWidth = 512;
constexpr int kHeight = 512;
constexpr int kAntCount = 50000;
constexpr float kFoodAmount = 60000.0f;
constexpr int kFoodRadius = 18;
constexpr int kNestRadius = 8;
constexpr float kFoodDeposit = 0.6f;
constexpr float kHomeDeposit = 0.25f;
constexpr float kEvaporation = 0.985f;
constexpr float kDiffusion = 0.12f;
constexpr float kPheromoneWeight = 3.0f;
constexpr float kTargetWeight = 180.0f;
constexpr float kForwardBias = 1.8f;
constexpr float kFoodWeight = 12.0f;
constexpr float kNoiseWeight = 0.35f;
constexpr int kBoundaryPadding = 8;
constexpr int kSeed = 13;
constexpr int kBlock = 256;

__global__ void clear_requests(float* food_request, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        food_request[i] = 0.0f;
    }
}

__global__ void interact_kernel(
    int n,
    int* pos_x,
    int* pos_y,
    int* dir,
    float* carry,
    int* want_food,
    int* want_cell,
    const float* food,
    float* food_request,
    float* food_pheromone,
    float* home_pheromone,
    float* collected,
    int width,
    int nest_x,
    int nest_y,
    int food_x,
    int food_y,
    int nest_radius,
    int food_radius,
    float food_deposit,
    float home_deposit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int x = pos_x[i];
    const int y = pos_y[i];
    int direction = dir[i];
    float carrying = carry[i];
    want_food[i] = 0;
    want_cell[i] = -1;
    const int idx = y * width + x;
    if (carrying > 0.0f) {
        atomicAdd(food_pheromone + idx, food_deposit);
    } else {
        atomicAdd(home_pheromone + idx, home_deposit);
    }
    const int dx_nest = x - nest_x;
    const int dy_nest = y - nest_y;
    if (carrying > 0.0f && (dx_nest * dx_nest + dy_nest * dy_nest) <= (nest_radius * nest_radius)) {
        atomicAdd(collected, carrying);
        carrying = 0.0f;
        carry[i] = 0.0f;
        direction = (direction + 4) % 8;
        dir[i] = direction;
    }
    if (carrying <= 0.0f && food[idx] > 0.0f) {
        want_food[i] = 1;
        want_cell[i] = idx;
        atomicAdd(food_request + idx, 1.0f);
    }
    const int dx_food = x - food_x;
    const int dy_food = y - food_y;
    const int limit = food_radius + 1;
    if (dx_food * dx_food + dy_food * dy_food > limit * limit) {
        want_food[i] = 0;
        want_cell[i] = -1;
    }
}

__global__ void resolve_kernel(
    int n,
    int* dir,
    float* carry,
    int* want_food,
    int* want_cell,
    const float* food,
    const float* food_request) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || want_food[i] == 0) {
        return;
    }
    const int idx = want_cell[i];
    if (idx < 0) {
        want_food[i] = 0;
        return;
    }
    const float request = food_request[idx];
    if (request <= 0.0f) {
        want_food[i] = 0;
        want_cell[i] = -1;
        return;
    }
    const float available = food[idx];
    if (available <= 0.0f) {
        carry[i] = 0.0f;
        want_food[i] = 0;
        want_cell[i] = -1;
        return;
    }
    float share = available / request;
    if (share > 1.0f) {
        share = 1.0f;
    }
    if (share < 0.0f) {
        share = 0.0f;
    }
    carry[i] = share;
    if (share > 0.0f) {
        dir[i] = (dir[i] + 4) % 8;
    }
    want_food[i] = 0;
    want_cell[i] = -1;
}

__device__ void score_heading(
    int x,
    int y,
    int heading,
    int salt,
    float base,
    float carrying,
    int phase,
    int min_x,
    int min_y,
    int max_x,
    int max_y,
    int width,
    const float* food,
    const float* food_scent,
    const float* home_scent,
    const float* food_pheromone,
    const float* home_pheromone,
    int& best_dir,
    float& best_score,
    int& valid_out) {
    const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    int valid = 1;
    int nx = x + dx[heading];
    int ny = y + dy[heading];
    if (nx < min_x || nx > max_x || ny < min_y || ny > max_y) {
        valid = 0;
        nx = x;
        ny = y;
    }
    valid_out = valid;
    float score = -1000000.0f;
    if (valid) {
        const int cell = ny * width + nx;
        score = base;
        if (carrying > 0.0f) {
            score += home_scent[cell] * kTargetWeight;
            score += home_pheromone[cell] * kPheromoneWeight;
        } else {
            score += food_scent[cell] * kTargetWeight;
            score += food_pheromone[cell] * kPheromoneWeight;
            score += food[cell] * kFoodWeight;
        }
        score += (0.5f + 0.5f * sinf(static_cast<float>(phase + salt))) * kNoiseWeight;
    }
    if (score > best_score) {
        best_score = score;
        best_dir = heading;
    }
}

__global__ void move_kernel(
    int n,
    int* pos_x,
    int* pos_y,
    int* dir,
    const float* carry,
    const float* food,
    const float* food_scent,
    const float* home_scent,
    const float* food_pheromone,
    const float* home_pheromone,
    int step,
    int width,
    int height) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    const int dy[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    const int min_x = kBoundaryPadding + 1;
    const int min_y = kBoundaryPadding + 1;
    const int max_x = width - 2 - kBoundaryPadding;
    const int max_y = height - 2 - kBoundaryPadding;
    const int x = pos_x[i];
    const int y = pos_y[i];
    const int direction = dir[i];
    const float carrying = carry[i];
    const int forward = direction;
    const int left = (direction + 7) % 8;
    const int right = (direction + 1) % 8;
    const int phase = (step * 13) + (i * 57);

    int best_dir = forward;
    float best_score = -1000000.0f;
    int forward_valid = 0;
    int left_valid = 0;
    int right_valid = 0;
    score_heading(
        x, y, forward, 11, kForwardBias, carrying, phase, min_x, min_y, max_x, max_y, width, food, food_scent,
        home_scent, food_pheromone, home_pheromone, best_dir, best_score, forward_valid);
    score_heading(
        x, y, left, 29, 0.0f, carrying, phase, min_x, min_y, max_x, max_y, width, food, food_scent, home_scent,
        food_pheromone, home_pheromone, best_dir, best_score, left_valid);
    score_heading(
        x, y, right, 47, 0.0f, carrying, phase, min_x, min_y, max_x, max_y, width, food, food_scent, home_scent,
        food_pheromone, home_pheromone, best_dir, best_score, right_valid);
    if (forward_valid == 0 && left_valid == 0 && right_valid == 0) {
        dir[i] = (direction + 4) % 8;
        pos_x[i] = x;
        pos_y[i] = y;
        return;
    }
    dir[i] = best_dir;
    pos_x[i] = x + dx[best_dir];
    pos_y[i] = y + dy[best_dir];
}

__global__ void apply_food_kernel(float* food, const float* food_request, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float request = food_request[i];
    if (request <= 0.0f) {
        return;
    }
    float take = request;
    if (take > food[i]) {
        take = food[i];
    }
    food[i] -= take;
    if (food[i] < 0.0f) {
        food[i] = 0.0f;
    }
}

__global__ void diffuse_kernel(
    const float* src,
    float* dst,
    int width,
    int height,
    float diffusion,
    float evaporation) {
    const int n = width * height;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int x = idx % width;
    const int y = idx / width;
    int xm = x - 1;
    int xp = x + 1;
    int ym = y - 1;
    int yp = y + 1;
    if (xm < 0) xm = 0;
    if (xp >= width) xp = width - 1;
    if (ym < 0) ym = 0;
    if (yp >= height) yp = height - 1;
    const float center = src[idx];
    const float neighbors = src[y * width + xm] + src[y * width + xp] + src[ym * width + x] + src[yp * width + x];
    const float mixed = center * (1.0f - diffusion) + 0.25f * neighbors * diffusion;
    dst[idx] = mixed * evaporation;
}

}  // namespace

int main(int argc, char** argv) {
    const RunArgs args = parse_run_args(argc, argv, kSteps, default_result_csv(argv[0], "ant_colony.csv"));
    const int steps = args.steps;
    const int cells = kWidth * kHeight;
    const int nest_x = kWidth / 2;
    const int nest_y = kHeight / 2;
    const int food_x = static_cast<int>(kWidth * 0.78);
    const int food_y = static_cast<int>(kHeight * 0.24);
    const int min_x = kBoundaryPadding + 1;
    const int min_y = kBoundaryPadding + 1;
    const int max_x = kWidth - 2 - kBoundaryPadding;
    const int max_y = kHeight - 2 - kBoundaryPadding;

    std::vector<float> food(cells, 0.0f);
    int food_cells = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const int dx = x - food_x;
            const int dy = y - food_y;
            if (dx * dx + dy * dy <= kFoodRadius * kFoodRadius) {
                food_cells += 1;
            }
        }
    }
    const float food_each = static_cast<float>(static_cast<double>(kFoodAmount) / static_cast<double>(food_cells > 0 ? food_cells : 1));
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const int dx = x - food_x;
            const int dy = y - food_y;
            if (dx * dx + dy * dy <= kFoodRadius * kFoodRadius) {
                food[y * kWidth + x] = food_each;
            }
        }
    }

    auto scent = [&](int cx, int cy, int radius) {
        std::vector<float> field(cells);
        const double sigma2 = static_cast<double>(std::max(radius * radius, 1));
        std::vector<double> raw(cells);
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const double dx = static_cast<double>(x - cx);
                const double dy = static_cast<double>(y - cy);
                raw[y * kWidth + x] = std::exp(-(dx * dx + dy * dy) / (2.0 * sigma2));
            }
        }
        for (int i = 0; i < cells; ++i) {
            field[i] = static_cast<float>(raw[i]);
        }
        float peak32 = 0.0f;
        for (float value : field) {
            if (value > peak32) {
                peak32 = value;
            }
        }
        if (peak32 > 0.0f) {
            for (float& value : field) {
                value /= peak32;
            }
        }
        return field;
    };
    std::vector<float> food_scent = scent(food_x, food_y, kFoodRadius * 3);
    std::vector<float> home_scent = scent(nest_x, nest_y, kNestRadius * 4);

    numpy_rng::Generator rng(kSeed);
    std::vector<double> angles(kAntCount);
    std::vector<double> radii(kAntCount);
    for (int i = 0; i < kAntCount; ++i) {
        angles[i] = rng.uniform(0.0, 2.0 * 3.14159265358979323846);
    }
    for (int i = 0; i < kAntCount; ++i) {
        radii[i] = rng.uniform(0.0, static_cast<double>(kNestRadius));
    }
    std::vector<int> pos_x(kAntCount);
    std::vector<int> pos_y(kAntCount);
    std::vector<int> dir(kAntCount);
    for (int i = 0; i < kAntCount; ++i) {
        const double x = std::nearbyint(nest_x + std::cos(angles[i]) * radii[i]);
        const double y = std::nearbyint(nest_y + std::sin(angles[i]) * radii[i]);
        pos_x[i] = static_cast<int>(std::min(std::max(x, static_cast<double>(min_x)), static_cast<double>(max_x)));
        pos_y[i] = static_cast<int>(std::min(std::max(y, static_cast<double>(min_y)), static_cast<double>(max_y)));
    }
    for (int i = 0; i < kAntCount; ++i) {
        dir[i] = rng.integers_i32(0, 8);
    }

    auto alloc = [](size_t bytes) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
        return ptr;
    };
    int* d_pos_x = static_cast<int*>(alloc(kAntCount * sizeof(int)));
    int* d_pos_y = static_cast<int*>(alloc(kAntCount * sizeof(int)));
    int* d_dir = static_cast<int*>(alloc(kAntCount * sizeof(int)));
    float* d_carry = static_cast<float*>(alloc(kAntCount * sizeof(float)));
    int* d_want_food = static_cast<int*>(alloc(kAntCount * sizeof(int)));
    int* d_want_cell = static_cast<int*>(alloc(kAntCount * sizeof(int)));
    float* d_food = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_food_request = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_food_scent = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_home_scent = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_food_ph = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_food_ph_next = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_home_ph = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_home_ph_next = static_cast<float*>(alloc(cells * sizeof(float)));
    float* d_collected = static_cast<float*>(alloc(sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_pos_x, pos_x.data(), kAntCount * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos_y, pos_y.data(), kAntCount * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dir, dir.data(), kAntCount * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_carry, 0, kAntCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_want_food, 0, kAntCount * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_want_cell, 0, kAntCount * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_food, food.data(), cells * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_food_request, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_food_scent, food_scent.data(), cells * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_home_scent, home_scent.data(), cells * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_food_ph, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_food_ph_next, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_home_ph, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_home_ph_next, 0, cells * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_collected, 0, sizeof(float)));

    const int ant_grid = (kAntCount + kBlock - 1) / kBlock;
    const int cell_grid = (cells + kBlock - 1) / kBlock;
    TraceCsv csv(
        "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,wall_fps,cumulative_wall_time_s,"
        "simulation_step_s,cumulative_simulation_s,host_materialization_s,metrics_capture_s,frame_total_observed_s,"
        "prepare_kernel_s,ants_kernel_s,cleanup_kernel_s,diffuse_kernel_s,commit_kernel_s,total_kernel_s,"
        "host_sync_to_cpu_s,host_upload_s,cpu_rss_bytes,gpu_pool_used_bytes,gpu_pool_reserved_bytes,"
        "gpu_device_free_bytes,gpu_device_total_bytes,collected_food,colony_food_stored,carrying_ants,"
        "carrying_food_mass,food_remaining,food_pheromone_mean,food_pheromone_max,home_pheromone_mean,home_pheromone_max",
        1.0,
        13,
        9);
    auto started = std::chrono::steady_clock::now();
    for (int step = 1; step <= steps; ++step) {
        const auto step_started = std::chrono::steady_clock::now();
        clear_requests<<<cell_grid, kBlock>>>(d_food_request, cells);
        interact_kernel<<<ant_grid, kBlock>>>(
            kAntCount, d_pos_x, d_pos_y, d_dir, d_carry, d_want_food, d_want_cell, d_food, d_food_request,
            d_food_ph, d_home_ph, d_collected, kWidth, nest_x, nest_y, food_x, food_y, kNestRadius, kFoodRadius,
            kFoodDeposit, kHomeDeposit);
        resolve_kernel<<<ant_grid, kBlock>>>(kAntCount, d_dir, d_carry, d_want_food, d_want_cell, d_food, d_food_request);
        move_kernel<<<ant_grid, kBlock>>>(
            kAntCount, d_pos_x, d_pos_y, d_dir, d_carry, d_food, d_food_scent, d_home_scent, d_food_ph, d_home_ph,
            step, kWidth, kHeight);
        apply_food_kernel<<<cell_grid, kBlock>>>(d_food, d_food_request, cells);
        diffuse_kernel<<<cell_grid, kBlock>>>(d_food_ph, d_food_ph_next, kWidth, kHeight, kDiffusion, kEvaporation);
        diffuse_kernel<<<cell_grid, kBlock>>>(d_home_ph, d_home_ph_next, kWidth, kHeight, kDiffusion, kEvaporation);
        std::swap(d_food_ph, d_food_ph_next);
        std::swap(d_home_ph, d_home_ph_next);
        CUDA_CHECK(cudaDeviceSynchronize());
        csv.add_step(std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count());
    }
    CUDA_CHECK_LAST();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    std::vector<float> carry(kAntCount);
    CUDA_CHECK(cudaMemcpy(carry.data(), d_carry, kAntCount * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(food.data(), d_food, cells * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> food_ph(cells);
    std::vector<float> home_ph(cells);
    CUDA_CHECK(cudaMemcpy(food_ph.data(), d_food_ph, cells * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(home_ph.data(), d_home_ph, cells * sizeof(float), cudaMemcpyDeviceToHost));
    float collected = 0.0f;
    CUDA_CHECK(cudaMemcpy(&collected, d_collected, sizeof(float), cudaMemcpyDeviceToHost));

    int carrying_ants = 0;
    double carrying_mass = 0.0;
    for (float value : carry) {
        carrying_mass += value;
        if (value != 0.0f) {
            carrying_ants += 1;
        }
    }
    double food_remaining = 0.0;
    double food_mean = 0.0;
    double home_mean = 0.0;
    double food_max = 0.0;
    double home_max = 0.0;
    for (float value : food) {
        food_remaining += value;
    }
    for (float value : food_ph) {
        food_mean += value;
        if (value > food_max) food_max = value;
    }
    for (float value : home_ph) {
        home_mean += value;
        if (value > home_max) home_max = value;
    }
    food_mean /= cells;
    home_mean /= cells;

    std::vector<std::string> demo_rows(static_cast<size_t>(steps));
    if (steps > 0) {
        demo_rows[static_cast<size_t>(steps - 1)] = csv_float(collected) + "," + csv_float(collected) + "," +
            std::to_string(carrying_ants) + "," + csv_float(carrying_mass) + "," + csv_float(food_remaining) + "," +
            csv_float(food_mean) + "," + csv_float(food_max) + "," + csv_float(home_mean) + "," + csv_float(home_max);
    }
    csv.write(args.csv_path, demo_rows);

    std::cout << "{\n";
    std::cout << "  \"demo\": \"ant_colony\",\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"width\": " << kWidth << ",\n";
    std::cout << "  \"height\": " << kHeight << ",\n";
    std::cout << "  \"ant_count\": " << kAntCount << ",\n";
    std::cout << "  \"food_amount\": " << kFoodAmount << ",\n";
    std::cout << "  \"seed\": " << kSeed << ",\n";
    std::cout << "  \"csv_path\": \"" << args.csv_path << "\",\n";
    std::cout << "  \"colony_food_stored\": " << collected << ",\n";
    std::cout << "  \"carrying_ants\": " << carrying_ants << ",\n";
    std::cout << "  \"carrying_food_mass\": " << carrying_mass << ",\n";
    std::cout << "  \"food_remaining\": " << food_remaining << ",\n";
    std::cout << "  \"food_pheromone_mean\": " << food_mean << ",\n";
    std::cout << "  \"food_pheromone_max\": " << food_max << ",\n";
    std::cout << "  \"home_pheromone_mean\": " << home_mean << ",\n";
    std::cout << "  \"home_pheromone_max\": " << home_max << ",\n";
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
