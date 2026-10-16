// CUDA particle fountain.
// Configuration matches the Strata baseline_headless performance run
// (ParticleFountainConfig delay_window=0, emitter_interval=4*dt):
//   8000 steps, 300000 particles, 1024 emitters, dt 0.016, gravity -9.80,
//   emitter (0, 2), floor y 0, vx in [-6, 6], vy in [18, 34],
//   lifetime in [1.6, 3.2], radius in [1.5, 3.2], hue in [0, 1],
//   vx step in [-0.25, 0.25], delay window 0, emitter interval = 0.064,
//   seed 13 (NumPy Generator).
//
// Spawn uses the emitter velocity before vx is advanced. Integration applies
// gravity to vy before the position update. A particle is removed when
// age >= lifetime, otherwise when y <= floor.

#include "common/cuda_check.cuh"
#include "common/numpy_rng.hpp"
#include "common/step_csv.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr int kSteps = 8000;
constexpr int kParticleCount = 300000;
constexpr int kEmitterCount = 1024;
constexpr float kDt = 0.016f;
constexpr float kGravity = -9.80f;
constexpr float kEmitterX = 0.0f;
constexpr float kEmitterY = 2.0f;
constexpr float kFloorY = 0.0f;
constexpr float kVxMin = -6.0f;
constexpr float kVxMax = 6.0f;
constexpr float kVyMin = 18.0f;
constexpr float kVyMax = 34.0f;
constexpr float kLifeMin = 1.6f;
constexpr float kLifeMax = 3.2f;
constexpr float kRadiusMin = 1.5f;
constexpr float kRadiusMax = 3.2f;
constexpr float kDelayWindow = 0.0f;
constexpr float kEmitterInterval = kDt * 4.0f;
constexpr int kSeed = 13;
constexpr int kBlock = 256;

struct Emitters {
    float* cooldown = nullptr;
    float* interval = nullptr;
    float* vx = nullptr;
    float* vy = nullptr;
    float* vx_step = nullptr;
    float* lifetime = nullptr;
    float* radius = nullptr;
    float* hue = nullptr;
    int* spawned_count = nullptr;
};

struct Particles {
    float* pos_x = nullptr;
    float* pos_y = nullptr;
    float* vel_x = nullptr;
    float* vel_y = nullptr;
    float* age = nullptr;
    float* lifetime = nullptr;
    float* radius = nullptr;
    float* hue = nullptr;
    int* live_slots = nullptr;
    int* live_slots_alt = nullptr;
    int* live_count = nullptr;
    int* new_live_count = nullptr;
    int* free_stack = nullptr;
    int* free_count = nullptr;
    int* spawn_counter = nullptr;
    unsigned char* dead = nullptr;
};

__global__ void emit_kernel(
    Emitters emitters,
    Particles particles,
    int emitter_count,
    float dt,
    float emitter_x,
    float emitter_y,
    float vx_min,
    float vx_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= emitter_count) {
        return;
    }
    const int free_avail = *particles.free_count;
    float cooldown = emitters.cooldown[i] + dt;
    float interval = emitters.interval[i];
    if (cooldown < interval) {
        emitters.cooldown[i] = cooldown;
        return;
    }
    emitters.cooldown[i] = cooldown - interval;

    int ticket = atomicAdd(particles.spawn_counter, 1);
    float vx = emitters.vx[i];
    if (ticket < free_avail) {
        int slot = particles.free_stack[free_avail - 1 - ticket];
        particles.pos_x[slot] = emitter_x;
        particles.pos_y[slot] = emitter_y;
        particles.vel_x[slot] = vx;
        particles.vel_y[slot] = emitters.vy[i];
        particles.age[slot] = 0.0f;
        particles.lifetime[slot] = emitters.lifetime[i];
        particles.radius[slot] = emitters.radius[i];
        particles.hue[slot] = emitters.hue[i];
        int live_i = atomicAdd(particles.live_count, 1);
        particles.live_slots[live_i] = slot;
    }
    emitters.spawned_count[i] += 1;
    vx += emitters.vx_step[i];
    if (vx > vx_max) {
        vx = vx_min;
    } else if (vx < vx_min) {
        vx = vx_max;
    }
    emitters.vx[i] = vx;
}

__global__ void commit_spawns(int* free_count, int* spawn_counter) {
    int requested = *spawn_counter;
    int avail = *free_count;
    int spawned = requested < avail ? requested : avail;
    *free_count = avail - spawned;
    *spawn_counter = 0;
}

__global__ void simulate_kernel(
    Particles particles,
    float gravity,
    float dt,
    float floor_y) {
    int n = *particles.live_count;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int slot = particles.live_slots[i];
    float vy = particles.vel_y[slot] + gravity * dt;
    float px = particles.pos_x[slot] + particles.vel_x[slot] * dt;
    float py = particles.pos_y[slot] + vy * dt;
    float age = particles.age[slot] + dt;
    particles.vel_y[slot] = vy;
    particles.pos_x[slot] = px;
    particles.pos_y[slot] = py;
    particles.age[slot] = age;
    unsigned char dead = 0;
    if (age >= particles.lifetime[slot]) {
        dead = 1;
    } else if (py <= floor_y) {
        dead = 1;
    }
    particles.dead[i] = dead;
}

__global__ void compact_kernel(Particles particles, int* write_slots) {
    int n = *particles.live_count;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int slot = particles.live_slots[i];
    if (particles.dead[i]) {
        int dst = atomicAdd(particles.free_count, 1);
        particles.free_stack[dst] = slot;
    } else {
        int dst = atomicAdd(particles.new_live_count, 1);
        write_slots[dst] = slot;
    }
}

__global__ void finish_compact(int* live_count, int* new_live_count) {
    *live_count = *new_live_count;
    *new_live_count = 0;
}

__global__ void record_fountain_counts(
    const int* live_count,
    const int* spawned_count,
    int emitter_count,
    int* live_trace,
    int* spawned_trace,
    int step) {
    int sum = 0;
    for (int i = 0; i < emitter_count; ++i) {
        sum += spawned_count[i];
    }
    live_trace[step] = *live_count;
    spawned_trace[step] = sum;
}

int div_up(int n, int block) { return (n + block - 1) / block; }

template <typename T>
T* device_alloc(size_t count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

}  // namespace

int main(int argc, char** argv) {
    const RunArgs args = parse_run_args(argc, argv, kSteps, default_result_csv(argv[0], "particle_fountain.csv"));
    const int steps = args.steps;

    numpy_rng::Generator rng(kSeed);
    std::vector<float> cooldown(kEmitterCount);
    std::vector<float> interval(kEmitterCount, kEmitterInterval);
    std::vector<float> vx(kEmitterCount);
    std::vector<float> vy(kEmitterCount);
    std::vector<float> lifetime(kEmitterCount);
    std::vector<float> radius(kEmitterCount);
    std::vector<float> hue(kEmitterCount);
    std::vector<float> vx_step(kEmitterCount);
    for (int i = 0; i < kEmitterCount; ++i) {
        cooldown[i] = static_cast<float>(rng.uniform(0.0, kDelayWindow));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        vx[i] = static_cast<float>(rng.uniform(kVxMin, kVxMax));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        vy[i] = static_cast<float>(rng.uniform(kVyMin, kVyMax));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        lifetime[i] = static_cast<float>(rng.uniform(kLifeMin, kLifeMax));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        radius[i] = static_cast<float>(rng.uniform(kRadiusMin, kRadiusMax));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        hue[i] = static_cast<float>(rng.uniform(0.0, 1.0));
    }
    for (int i = 0; i < kEmitterCount; ++i) {
        vx_step[i] = static_cast<float>(rng.uniform(-0.25, 0.25));
    }

    std::vector<int> free_stack(kParticleCount);
    for (int i = 0; i < kParticleCount; ++i) {
        free_stack[i] = i;
    }

    Emitters emitters{};
    Particles particles{};
    emitters.cooldown = device_alloc<float>(kEmitterCount);
    emitters.interval = device_alloc<float>(kEmitterCount);
    emitters.vx = device_alloc<float>(kEmitterCount);
    emitters.vy = device_alloc<float>(kEmitterCount);
    emitters.vx_step = device_alloc<float>(kEmitterCount);
    emitters.lifetime = device_alloc<float>(kEmitterCount);
    emitters.radius = device_alloc<float>(kEmitterCount);
    emitters.hue = device_alloc<float>(kEmitterCount);
    emitters.spawned_count = device_alloc<int>(kEmitterCount);
    particles.pos_x = device_alloc<float>(kParticleCount);
    particles.pos_y = device_alloc<float>(kParticleCount);
    particles.vel_x = device_alloc<float>(kParticleCount);
    particles.vel_y = device_alloc<float>(kParticleCount);
    particles.age = device_alloc<float>(kParticleCount);
    particles.lifetime = device_alloc<float>(kParticleCount);
    particles.radius = device_alloc<float>(kParticleCount);
    particles.hue = device_alloc<float>(kParticleCount);
    particles.live_slots = device_alloc<int>(kParticleCount);
    particles.live_slots_alt = device_alloc<int>(kParticleCount);
    particles.live_count = device_alloc<int>(1);
    particles.new_live_count = device_alloc<int>(1);
    particles.free_stack = device_alloc<int>(kParticleCount);
    particles.free_count = device_alloc<int>(1);
    particles.spawn_counter = device_alloc<int>(1);
    particles.dead = device_alloc<unsigned char>(kParticleCount);

    CUDA_CHECK(cudaMemcpy(emitters.cooldown, cooldown.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.interval, interval.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.vx, vx.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.vy, vy.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.vx_step, vx_step.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.lifetime, lifetime.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.radius, radius.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(emitters.hue, hue.data(), kEmitterCount * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(emitters.spawned_count, 0, kEmitterCount * sizeof(int)));
    CUDA_CHECK(cudaMemset(particles.pos_x, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.pos_y, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.vel_x, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.vel_y, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.age, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.lifetime, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.radius, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemset(particles.hue, 0, kParticleCount * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(particles.free_stack, free_stack.data(), kParticleCount * sizeof(int), cudaMemcpyHostToDevice));
    int zero = 0;
    int capacity = kParticleCount;
    CUDA_CHECK(cudaMemcpy(particles.live_count, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(particles.new_live_count, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(particles.spawn_counter, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(particles.free_count, &capacity, sizeof(int), cudaMemcpyHostToDevice));

    const int emit_grid = div_up(kEmitterCount, kBlock);
    const int particle_grid = div_up(kParticleCount, kBlock);
    int* live_trace = steps > 0 ? device_alloc<int>(steps) : nullptr;
    int* spawned_trace = steps > 0 ? device_alloc<int>(steps) : nullptr;
    TraceCsv csv(
        "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,wall_fps,cumulative_wall_time_s,"
        "simulation_step_s,cumulative_simulation_s,host_materialization_s,metrics_capture_s,frame_total_observed_s,"
        "emit_kernel_s,simulate_kernel_s,structural_apply_kernel_s,total_kernel_s,host_sync_to_cpu_s,host_upload_s,"
        "cpu_rss_bytes,gpu_pool_used_bytes,gpu_pool_reserved_bytes,gpu_device_free_bytes,gpu_device_total_bytes,"
        "active_count,fill_ratio,spawned_total,particle_table_initial_capacity,particle_table_capacity,"
        "particle_table_max_capacity,storage_growth_used,mean_height,max_height,mean_speed,max_speed",
        0.016,
        11,
        11);
    auto started = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
        const auto step_started = std::chrono::steady_clock::now();
        emit_kernel<<<emit_grid, kBlock>>>(emitters, particles, kEmitterCount, kDt, kEmitterX, kEmitterY, kVxMin, kVxMax);
        commit_spawns<<<1, 1>>>(particles.free_count, particles.spawn_counter);
        simulate_kernel<<<particle_grid, kBlock>>>(particles, kGravity, kDt, kFloorY);
        compact_kernel<<<particle_grid, kBlock>>>(particles, particles.live_slots_alt);
        finish_compact<<<1, 1>>>(particles.live_count, particles.new_live_count);
        std::swap(particles.live_slots, particles.live_slots_alt);
        CUDA_CHECK(cudaDeviceSynchronize());
        csv.add_step(std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count());
        record_fountain_counts<<<1, 1>>>(
            particles.live_count, emitters.spawned_count, kEmitterCount, live_trace, spawned_trace, step);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK_LAST();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::vector<int> live_steps(static_cast<size_t>(steps));
    std::vector<int> spawned_steps(static_cast<size_t>(steps));
    if (steps > 0) {
        CUDA_CHECK(cudaMemcpy(live_steps.data(), live_trace, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(spawned_steps.data(), spawned_trace, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost));
    }
    std::vector<std::string> demo_rows(static_cast<size_t>(steps));
    for (int step = 0; step < steps; ++step) {
        const int active = live_steps[static_cast<size_t>(step)];
        const double fill = kParticleCount > 0 ? static_cast<double>(active) / static_cast<double>(kParticleCount) : 0.0;
        demo_rows[static_cast<size_t>(step)] = std::to_string(active) + "," + csv_float(fill) + "," +
            std::to_string(spawned_steps[static_cast<size_t>(step)]) + "," + std::to_string(kParticleCount) + "," +
            std::to_string(kParticleCount) + "," + std::to_string(kParticleCount) + ",False,,,,";
    }
    csv.write(args.csv_path, demo_rows);

    int live = 0;
    CUDA_CHECK(cudaMemcpy(&live, particles.live_count, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> slots(static_cast<size_t>(live));
    std::vector<int> spawned(kEmitterCount);
    CUDA_CHECK(cudaMemcpy(spawned.data(), emitters.spawned_count, kEmitterCount * sizeof(int), cudaMemcpyDeviceToHost));
    long long spawned_total = 0;
    for (int value : spawned) {
        spawned_total += value;
    }
    double mean_height = 0.0;
    double max_height = 0.0;
    double mean_speed = 0.0;
    double max_speed = 0.0;
    if (live > 0) {
        CUDA_CHECK(cudaMemcpy(slots.data(), particles.live_slots, live * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<float> pos_x(kParticleCount), pos_y(kParticleCount), vel_x(kParticleCount), vel_y(kParticleCount);
        CUDA_CHECK(cudaMemcpy(pos_x.data(), particles.pos_x, kParticleCount * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pos_y.data(), particles.pos_y, kParticleCount * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vel_x.data(), particles.vel_x, kParticleCount * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vel_y.data(), particles.vel_y, kParticleCount * sizeof(float), cudaMemcpyDeviceToHost));
        double height_sum = 0.0;
        double speed_sum = 0.0;
        max_height = -1.0e300;
        max_speed = 0.0;
        for (int slot : slots) {
            double y = pos_y[slot];
            double speed = std::sqrt(static_cast<double>(vel_x[slot]) * vel_x[slot] + static_cast<double>(vel_y[slot]) * vel_y[slot]);
            height_sum += y;
            speed_sum += speed;
            if (y > max_height) {
                max_height = y;
            }
            if (speed > max_speed) {
                max_speed = speed;
            }
        }
        mean_height = height_sum / live;
        mean_speed = speed_sum / live;
    }

    const double sim_time = static_cast<double>(steps) * static_cast<double>(kDt);
    std::cout << "{\n";
    std::cout << "  \"demo\": \"particle_fountain\",\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"particle_capacity\": " << kParticleCount << ",\n";
    std::cout << "  \"emitter_count\": " << kEmitterCount << ",\n";
    std::cout << "  \"dt\": " << kDt << ",\n";
    std::cout << "  \"delay_window\": " << kDelayWindow << ",\n";
    std::cout << "  \"emitter_interval\": " << kEmitterInterval << ",\n";
    std::cout << "  \"gravity\": " << kGravity << ",\n";
    std::cout << "  \"seed\": " << kSeed << ",\n";
    std::cout << "  \"csv_path\": \"" << args.csv_path << "\",\n";
    std::cout << "  \"active_count\": " << live << ",\n";
    std::cout << "  \"spawned_total\": " << spawned_total << ",\n";
    std::cout << "  \"fill_ratio\": " << (kParticleCount > 0 ? static_cast<double>(live) / kParticleCount : 0.0) << ",\n";
    std::cout << "  \"mean_height\": " << mean_height << ",\n";
    std::cout << "  \"max_height\": " << max_height << ",\n";
    std::cout << "  \"mean_speed\": " << mean_speed << ",\n";
    std::cout << "  \"max_speed\": " << max_speed << ",\n";
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? sim_time / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
