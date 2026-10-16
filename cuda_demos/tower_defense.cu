// CUDA tower defense.
// Configuration matches the Strata baseline_headless performance run:
//   8000 steps, enemy pool 100000, 150000 enemies to spawn,
//   HP 100, speed 0.7, spawn interval 0.005, tower range 5, damage 1,
//   fire interval 0.01, goal escape limit 1, projectiles off, stop_on_goal false.
// Attack mode is path_index: each tower scans path cells within
// range + speed + 1. The spawn loop claims a budget of about 200 slots
// and adds that many to the counters, but the structural command keeps
// only the last slot, so one enemy is created per step. When several
// enemies share a path index, the lowest row keeps that cell, and a
// death swaps the last row into the hole. Reaching the goal destroys
// that enemy immediately. The move step divides by sqrt the way the
// way the generated kernel does, with the reciprocal rounded through
// double precision. Combat freezes after the escape
// limit, and the frame loop still runs every requested step.

#include "common/cuda_check.cuh"
#include "common/step_csv.hpp"
#include "tower_defense_map.inc"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kSteps = 8000;
constexpr int kEnemyCapacity = 100000;
constexpr int kTotalEnemies = 150000;
constexpr float kEnemyHp = 100.0f;
constexpr float kEnemySpeed = 0.7f;
constexpr float kSpawnInterval = 0.005f;
constexpr float kFireInterval = 0.01f;
constexpr int kGoalEscapeLimit = 1;
constexpr float kTowerRange = 5.0f;
constexpr float kTowerDamage = 1.0f;
constexpr float kSimStepSeconds = 0.01f;
constexpr int kBlock = 256;

struct Tower {
    float x;
    float y;
    float range;
    float damage;
};

struct MapData {
    std::vector<std::string> grid;
    std::vector<float> path_x;
    std::vector<float> path_y;
    std::vector<Tower> towers;
    std::vector<int> tower_path_indices;
    std::vector<int> tower_path_counts;
    int path_stride = 1;
};

MapData load_map() {
    const char* text = kTowerDefenseMap;
    if (text[0] == '\n') {
        ++text;
    }
    std::vector<std::string> lines;
    std::string current;
    for (const char* cursor = text; *cursor != '\0'; ++cursor) {
        if (*cursor == '\n') {
            if (!current.empty() && current.back() == '\r') {
                current.pop_back();
            }
            lines.push_back(current);
            current.clear();
        } else {
            current.push_back(*cursor);
        }
    }
    if (!current.empty()) {
        lines.push_back(current);
    }
    size_t width = 0;
    for (const std::string& line : lines) {
        width = std::max(width, line.size());
    }
    for (std::string& line : lines) {
        line.resize(width, ' ');
    }

    std::pair<int, int> start{-1, -1};
    std::pair<int, int> goal{-1, -1};
    std::vector<std::pair<int, int>> turrets;
    for (int y = 0; y < static_cast<int>(lines.size()); ++y) {
        for (int x = 0; x < static_cast<int>(width); ++x) {
            const char cell = lines[y][x];
            if (cell == 'S') {
                start = {x, y};
            } else if (cell == 'G') {
                goal = {x, y};
            } else if (cell == 'T') {
                turrets.push_back({x, y});
            }
        }
    }

    const int height = static_cast<int>(lines.size());
    const int cell_count = height * static_cast<int>(width);
    std::vector<int> parent(cell_count, -2);
    auto index_of = [&](int x, int y) { return y * static_cast<int>(width) + x; };
    std::deque<std::pair<int, int>> queue;
    parent[index_of(start.first, start.second)] = -1;
    queue.push_back(start);
    const int neighbor_x[4] = {-1, 1, 0, 0};
    const int neighbor_y[4] = {0, 0, -1, 1};
    while (!queue.empty()) {
        const std::pair<int, int> current = queue.front();
        queue.pop_front();
        if (current == goal) {
            break;
        }
        for (int n = 0; n < 4; ++n) {
            const int nx = current.first + neighbor_x[n];
            const int ny = current.second + neighbor_y[n];
            if (nx < 0 || ny < 0 || nx >= static_cast<int>(width) || ny >= height) {
                continue;
            }
            const int flat = index_of(nx, ny);
            if (parent[flat] != -2) {
                continue;
            }
            const char cell = lines[ny][nx];
            if (cell != ' ' && cell != 'S' && cell != 'G') {
                continue;
            }
            parent[flat] = index_of(current.first, current.second);
            queue.push_back({nx, ny});
        }
    }

    std::vector<std::pair<int, int>> cells;
    std::pair<int, int> node = goal;
    while (true) {
        cells.push_back(node);
        const int flat = index_of(node.first, node.second);
        if (parent[flat] < 0) {
            break;
        }
        node = {parent[flat] % static_cast<int>(width), parent[flat] / static_cast<int>(width)};
    }
    std::reverse(cells.begin(), cells.end());

    MapData map;
    map.grid = std::move(lines);
    map.path_x.resize(cells.size());
    map.path_y.resize(cells.size());
    for (size_t i = 0; i < cells.size(); ++i) {
        map.path_x[i] = static_cast<float>(cells[i].first) + 0.5f;
        map.path_y[i] = static_cast<float>(cells[i].second) + 0.5f;
    }
    map.towers.reserve(turrets.size());
    for (const auto& turret : turrets) {
        map.towers.push_back(Tower{
            static_cast<float>(turret.first) + 0.5f,
            static_cast<float>(turret.second) + 0.5f,
            kTowerRange,
            kTowerDamage,
        });
    }

    const float margin = kEnemySpeed + 1.0f;
    std::vector<std::vector<int>> reachable(map.towers.size());
    int max_reachable = 1;
    for (size_t tower_index = 0; tower_index < map.towers.size(); ++tower_index) {
        const Tower& tower = map.towers[tower_index];
        const float radius = tower.range + margin;
        const float radius_sq = radius * radius;
        for (size_t path_index = 0; path_index < map.path_x.size(); ++path_index) {
            const float dx = map.path_x[path_index] - tower.x;
            const float dy = map.path_y[path_index] - tower.y;
            if (dx * dx + dy * dy <= radius_sq) {
                reachable[tower_index].push_back(static_cast<int>(path_index));
            }
        }
        max_reachable = std::max(max_reachable, static_cast<int>(reachable[tower_index].size()));
    }
    map.path_stride = max_reachable;
    map.tower_path_counts.resize(map.towers.size());
    map.tower_path_indices.assign(map.towers.size() * static_cast<size_t>(max_reachable), -1);
    for (size_t tower_index = 0; tower_index < map.towers.size(); ++tower_index) {
        map.tower_path_counts[tower_index] = static_cast<int>(reachable[tower_index].size());
        for (size_t k = 0; k < reachable[tower_index].size(); ++k) {
            map.tower_path_indices[tower_index * max_reachable + k] = reachable[tower_index][k];
        }
    }
    return map;
}

__device__ void assign_enemy_row(int slot, int* row_of_slot, int* slot_of_row, int* live_rows) {
    const int row = (*live_rows)++;
    row_of_slot[slot] = row;
    slot_of_row[row] = slot;
}

__global__ void spawn_kernel(
    float* pos_x,
    float* pos_y,
    float* hp,
    int* path_idx,
    int* alive,
    int* serial,
    int* next_serial,
    int* row_of_slot,
    int* slot_of_row,
    int* live_rows,
    int* free_stack,
    int* free_count,
    float* carry,
    int* counters,
    const float* path_x,
    const float* path_y,
    int total_enemies,
    float enemy_hp,
    float spawn_interval) {
    __shared__ int claim;
    __shared__ int stack_base;
    __shared__ int serial_base;
    __shared__ float origin_x;
    __shared__ float origin_y;
    if (threadIdx.x == 0) {
        claim = 0;
        counters[0] += 1;
        if (counters[5] == 0 && spawn_interval > 0.0f && counters[1] < total_enemies) {
            const float updated = *carry + 1.0f;
            const float ratio = updated / spawn_interval;
            int budget = static_cast<int>(ratio);
            if (budget > 0 && static_cast<float>(budget) > ratio) {
                budget -= 1;
            }
            if (budget <= 0) {
                *carry = updated;
            } else {
                const int remaining = total_enemies - counters[1];
                if (budget > remaining) {
                    budget = remaining;
                }
                // The +1 is committed before the claims. A short free stack
                // returns without subtracting the budget, matching td_spawn.
                *carry = updated;
                const int available = *free_count;
                if (available > 0) {
                    claim = budget < available ? budget : available;
                    stack_base = available - claim;
                    serial_base = *next_serial;
                    *free_count = available - claim;
                    *next_serial = serial_base + claim;
                    counters[1] += claim;
                    counters[6] += claim;
                    if (claim == budget) {
                        *carry = updated - static_cast<float>(budget) * spawn_interval;
                    }
                    origin_x = path_x[0];
                    origin_y = path_y[0];
                }
            }
        }
    }
    __syncthreads();
    if (claim == 0) {
        return;
    }
    for (int i = threadIdx.x; i < claim; i += blockDim.x) {
        // i == 0 is the first pop. Only the last claim stays alive; earlier
        // pops leave the free stack and never enter the row table.
        const int slot = free_stack[stack_base + (claim - 1 - i)];
        pos_x[slot] = origin_x;
        pos_y[slot] = origin_y;
        hp[slot] = enemy_hp;
        path_idx[slot] = 1;
        alive[slot] = i == claim - 1 ? 1 : 0;
        serial[slot] = serial_base + i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        assign_enemy_row(free_stack[stack_base], row_of_slot, slot_of_row, live_rows);
    }
}

__device__ void move_slot(
    int slot,
    float* pos_x,
    float* pos_y,
    float* hp,
    int* path_idx,
    int* alive,
    int* free_stack,
    int* free_count,
    int* counters,
    const float* path_x,
    const float* path_y,
    int path_len,
    int goal_limit,
    float speed) {
    if (counters[5] != 0 || alive[slot] == 0 || hp[slot] <= 0.0f) {
        return;
    }
    const int idx = path_idx[slot];
    if (idx < 0 || idx >= path_len) {
        return;
    }
    const float tx = path_x[idx];
    const float ty = path_y[idx];
    const float dx = tx - pos_x[slot];
    const float dy = ty - pos_y[slot];
    const float t7 = dx * dx;
    const float t8 = dy * dy;
    const float d2 = t7 + t8;
    if (d2 <= speed * speed) {
        pos_x[slot] = tx;
        pos_y[slot] = ty;
        path_idx[slot] = idx + 1;
        if (path_idx[slot] >= path_len) {
            atomicAdd(counters + 6, -1);
            atomicAdd(counters + 3, 1);
            if (counters[3] >= goal_limit) {
                counters[5] = 1;
            }
            const int dest = atomicAdd(free_count, 1);
            free_stack[dest] = slot;
            alive[slot] = 0;
        }
        return;
    }
    // Strata emits `1.0 / sqrtf(...)`. The `1.0` literal is double, so the
    // reciprocal is rounded through float64 before it is stored as float.
    const float t17 = static_cast<float>(static_cast<double>(d2) + 1e-06);
    const float inv = static_cast<float>(1.0 / static_cast<double>(sqrtf(t17)));
    pos_x[slot] = pos_x[slot] + (dx * inv) * speed;
    pos_y[slot] = pos_y[slot] + (dy * inv) * speed;
}

__global__ void move_kernel(
    float* pos_x,
    float* pos_y,
    float* hp,
    int* path_idx,
    int* alive,
    int* free_stack,
    int* free_count,
    int* counters,
    const float* path_x,
    const float* path_y,
    int capacity,
    int path_len,
    int goal_limit,
    float speed) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= capacity) {
        return;
    }
    move_slot(
        slot, pos_x, pos_y, hp, path_idx, alive, free_stack, free_count, counters, path_x, path_y, path_len, goal_limit,
        speed);
}

// Inclusive scan for the 32-thread compact. Every thread in the block must call it.
__device__ int scan_tile(int value, int* scan, int* exclusive) {
    const int lane = threadIdx.x;
    scan[lane] = value;
    __syncthreads();
    for (int offset = 1; offset < blockDim.x; offset <<= 1) {
        const int add = lane >= offset ? scan[lane - offset] : 0;
        __syncthreads();
        scan[lane] += add;
        __syncthreads();
    }
    *exclusive = scan[lane] - value;
    const int total = scan[blockDim.x - 1];
    __syncthreads();
    return total;
}

// Same swap-with-last order as the one-thread compact, run by one warp.
// One thread is the part that gets slower on the H100's lower clock.
__global__ void compact_rows_kernel(
    const int* alive, int* row_of_slot, int* slot_of_row, int* live_rows, int* hole_at_rank) {
    __shared__ int scan[32];
    __shared__ int running;
    const int live = *live_rows;
    if (threadIdx.x == 0) {
        running = 0;
    }
    __syncthreads();
    for (int base = 0; base < live; base += blockDim.x) {
        const int row = base + threadIdx.x;
        int flag = 0;
        if (row < live) {
            flag = alive[slot_of_row[row]] != 0 ? 1 : 0;
        }
        int exclusive = 0;
        const int tile = scan_tile(flag, scan, &exclusive);
        if (threadIdx.x == 0) {
            running += tile;
        }
        __syncthreads();
    }
    const int kept = running;
    __syncthreads();
    if (threadIdx.x == 0) {
        running = 0;
    }
    __syncthreads();
    for (int base = 0; base < kept; base += blockDim.x) {
        const int row = base + threadIdx.x;
        int is_hole = 0;
        if (row < kept) {
            is_hole = alive[slot_of_row[row]] == 0 ? 1 : 0;
        }
        int exclusive = 0;
        const int tile = scan_tile(is_hole, scan, &exclusive);
        if (is_hole) {
            hole_at_rank[running + exclusive] = row;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            running += tile;
        }
        __syncthreads();
    }
    const int holes = running;
    __syncthreads();
    if (threadIdx.x == 0) {
        running = 0;
    }
    __syncthreads();
    for (int base = kept; base < live; base += blockDim.x) {
        const int row = base + threadIdx.x;
        int is_alive = 0;
        int slot = 0;
        if (row < live) {
            slot = slot_of_row[row];
            is_alive = alive[slot] != 0 ? 1 : 0;
        }
        int exclusive = 0;
        const int tile = scan_tile(is_alive, scan, &exclusive);
        if (is_alive) {
            const int rank_from_right = holes - 1 - (running + exclusive);
            const int dest = hole_at_rank[rank_from_right];
            slot_of_row[dest] = slot;
            row_of_slot[slot] = dest;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            running += tile;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *live_rows = kept;
    }
}

__device__ void sync_slot(
    int slot,
    const float* pos_x,
    const float* pos_y,
    const float* hp,
    const int* path_idx,
    const int* alive,
    const int* row_of_slot,
    float* view_x,
    float* view_y,
    float* view_hp,
    int* view_alive,
    float* damage,
    int* path_row,
    int path_len) {
    if (alive[slot] == 0) {
        return;
    }
    view_x[slot] = pos_x[slot];
    view_y[slot] = pos_y[slot];
    view_hp[slot] = hp[slot];
    view_alive[slot] = 1;
    damage[slot] = 0.0f;
    const int idx = path_idx[slot];
    if (idx >= 0 && idx < path_len) {
        atomicMin(path_row + idx, row_of_slot[slot]);
    }
}

__device__ void resolve_slot(
    int slot,
    const int* path_idx,
    const int* alive,
    const int* row_of_slot,
    const int* path_row,
    int* path_slot,
    int path_len) {
    if (alive[slot] == 0) {
        return;
    }
    const int idx = path_idx[slot];
    if (idx >= 0 && idx < path_len && path_row[idx] == row_of_slot[slot]) {
        path_slot[idx] = slot;
    }
}

__device__ void attack_tower(
    int tower_index,
    const Tower* towers,
    const int* path_indices,
    const int* path_counts,
    int path_stride,
    const int* path_slot,
    const float* view_x,
    const float* view_y,
    const float* view_hp,
    const int* view_alive,
    float* damage,
    float* cooldown,
    int* target,
    const int* counters,
    float fire_interval) {
    if (counters[5] != 0) {
        return;
    }
    float cool = cooldown[tower_index];
    if (cool > 0.0f) {
        cool -= 1.0f;
        if (cool < 0.0f) {
            cool = 0.0f;
        }
        cooldown[tower_index] = cool;
    }
    const Tower tower = towers[tower_index];
    const float radius_sq = tower.range * tower.range;
    float best_d2 = 1.0e30f;
    int best_slot = -1;
    const int count = path_counts[tower_index];
    const int* cells = path_indices + static_cast<size_t>(tower_index) * path_stride;
    for (int k = 0; k < count; ++k) {
        const int path_index = cells[k];
        const int slot = path_slot[path_index];
        if (slot < 0 || view_alive[slot] == 0 || view_hp[slot] <= 0.0f) {
            continue;
        }
        const float dx = view_x[slot] - tower.x;
        const float dy = view_y[slot] - tower.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 <= radius_sq && d2 < best_d2) {
            best_d2 = d2;
            best_slot = slot;
        }
    }
    target[tower_index] = -1;
    if (best_slot >= 0 && cooldown[tower_index] <= 0.0f) {
        atomicAdd(damage + best_slot, tower.damage);
        target[tower_index] = best_slot;
        cooldown[tower_index] = fire_interval;
    }
}

__device__ void damage_slot(
    int slot,
    float* hp,
    int* alive,
    float* damage,
    int* free_stack,
    int* free_count,
    int* counters) {
    if (alive[slot] == 0) {
        return;
    }
    const float pending = damage[slot];
    if (pending <= 0.0f) {
        return;
    }
    damage[slot] = 0.0f;
    hp[slot] -= pending;
    if (hp[slot] > 0.0f) {
        return;
    }
    hp[slot] = 0.0f;
    atomicAdd(counters + 6, -1);
    atomicAdd(counters + 2, 1);
    const int dest = atomicAdd(free_count, 1);
    free_stack[dest] = slot;
    alive[slot] = 0;
}

__global__ void check_goal_kernel(int* counters, int goal_limit) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (counters[3] >= goal_limit) {
        counters[5] = 1;
    }
}

__global__ void record_tower_trace(
    const int* counters,
    int* active_trace,
    int* spawned_trace,
    int* killed_trace,
    int* bullet_trace,
    int* escaped_trace,
    int* game_over_trace,
    int step) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    active_trace[step] = counters[6];
    spawned_trace[step] = counters[1];
    killed_trace[step] = counters[2];
    bullet_trace[step] = counters[4];
    escaped_trace[step] = counters[3];
    game_over_trace[step] = counters[5];
}

__global__ void clear_path_kernel(int* path_slot, int* path_row, int path_len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < path_len) {
        path_slot[i] = -1;
        path_row[i] = 0x7fffffff;
    }
}

__global__ void sync_enemies_kernel(
    const float* pos_x,
    const float* pos_y,
    const float* hp,
    const int* path_idx,
    const int* alive,
    const int* row_of_slot,
    float* view_x,
    float* view_y,
    float* view_hp,
    int* view_alive,
    float* damage,
    int* path_row,
    int capacity,
    int path_len) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= capacity) {
        return;
    }
    sync_slot(
        slot, pos_x, pos_y, hp, path_idx, alive, row_of_slot, view_x, view_y, view_hp, view_alive, damage, path_row,
        path_len);
}

__global__ void resolve_path_kernel(
    const int* path_idx,
    const int* alive,
    const int* row_of_slot,
    const int* path_row,
    int* path_slot,
    int capacity,
    int path_len) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= capacity) {
        return;
    }
    resolve_slot(slot, path_idx, alive, row_of_slot, path_row, path_slot, path_len);
}

__global__ void attack_kernel(
    const Tower* towers,
    const int* path_indices,
    const int* path_counts,
    int path_stride,
    const int* path_slot,
    const float* view_x,
    const float* view_y,
    const float* view_hp,
    const int* view_alive,
    float* damage,
    float* cooldown,
    int* target,
    const int* counters,
    int tower_count,
    float fire_interval) {
    const int tower_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (tower_index >= tower_count) {
        return;
    }
    attack_tower(
        tower_index, towers, path_indices, path_counts, path_stride, path_slot, view_x, view_y, view_hp, view_alive,
        damage, cooldown, target, counters, fire_interval);
}

__global__ void apply_damage_kernel(
    float* hp,
    int* alive,
    float* damage,
    int* free_stack,
    int* free_count,
    int* counters,
    int capacity) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= capacity) {
        return;
    }
    damage_slot(slot, hp, alive, damage, free_stack, free_count, counters);
}

template <typename T>
T* device_alloc(size_t count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

}  // namespace

int main(int argc, char** argv) {
    const RunArgs args = parse_run_args(argc, argv, kSteps, default_result_csv(argv[0], "tower_defense.csv"));
    const int max_steps = args.steps;
    const MapData map = load_map();
    const int path_len = static_cast<int>(map.path_x.size());
    const int tower_count = static_cast<int>(map.towers.size());
    if (path_len <= 0 || tower_count <= 0) {
        std::cerr << "Tower defense map did not produce a path and towers\n";
        return 1;
    }

    std::vector<int> free_stack(kEnemyCapacity);
    for (int i = 0; i < kEnemyCapacity; ++i) {
        free_stack[i] = i;
    }
    std::vector<int> counters(8, 0);

    float* pos_x = device_alloc<float>(kEnemyCapacity);
    float* pos_y = device_alloc<float>(kEnemyCapacity);
    float* hp = device_alloc<float>(kEnemyCapacity);
    int* path_idx = device_alloc<int>(kEnemyCapacity);
    int* alive = device_alloc<int>(kEnemyCapacity);
    int* serial = device_alloc<int>(kEnemyCapacity);
    int* next_serial = device_alloc<int>(1);
    int* row_of_slot = device_alloc<int>(kEnemyCapacity);
    int* slot_of_row = device_alloc<int>(kEnemyCapacity);
    int* compact_holes = device_alloc<int>(kEnemyCapacity);
    int* live_rows = device_alloc<int>(1);
    int* d_free_stack = device_alloc<int>(kEnemyCapacity);
    int* free_count = device_alloc<int>(1);
    float* carry = device_alloc<float>(1);
    int* d_counters = device_alloc<int>(8);
    int* active_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    int* spawned_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    int* killed_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    int* bullet_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    int* escaped_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    int* game_over_trace = max_steps > 0 ? device_alloc<int>(max_steps) : nullptr;
    float* path_x = device_alloc<float>(path_len);
    float* path_y = device_alloc<float>(path_len);
    int* path_slot = device_alloc<int>(path_len);
    int* path_row = device_alloc<int>(path_len);
    float* view_x = device_alloc<float>(kEnemyCapacity);
    float* view_y = device_alloc<float>(kEnemyCapacity);
    float* view_hp = device_alloc<float>(kEnemyCapacity);
    int* view_alive = device_alloc<int>(kEnemyCapacity);
    float* damage = device_alloc<float>(kEnemyCapacity);
    Tower* towers = device_alloc<Tower>(tower_count);
    int* tower_path_indices = device_alloc<int>(map.tower_path_indices.size());
    int* tower_path_counts = device_alloc<int>(tower_count);
    float* cooldown = device_alloc<float>(tower_count);
    int* target = device_alloc<int>(tower_count);

    CUDA_CHECK(cudaMemset(pos_x, 0, kEnemyCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(pos_y, 0, kEnemyCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(hp, 0, kEnemyCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(path_idx, 0, kEnemyCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(alive, 0, kEnemyCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(serial, 0, kEnemyCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(view_alive, 0, kEnemyCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(damage, 0, kEnemyCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(cooldown, 0, tower_count * sizeof(float)));
    int zero = 0;
    int capacity = kEnemyCapacity;
    float zero_f = 0.0f;
    CUDA_CHECK(cudaMemcpy(next_serial, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(live_rows, &zero, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(free_count, &capacity, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(carry, &zero_f, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_counters, counters.data(), counters.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_free_stack, free_stack.data(), free_stack.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(path_x, map.path_x.data(), path_len * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(path_y, map.path_y.data(), path_len * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(towers, map.towers.data(), tower_count * sizeof(Tower), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        tower_path_indices, map.tower_path_indices.data(), map.tower_path_indices.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(tower_path_counts, map.tower_path_counts.data(), tower_count * sizeof(int), cudaMemcpyHostToDevice));
    std::vector<int> initial_targets(tower_count, -1);
    CUDA_CHECK(cudaMemcpy(target, initial_targets.data(), tower_count * sizeof(int), cudaMemcpyHostToDevice));

    TraceCsv csv(
        "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,wall_fps,cumulative_wall_time_s,"
        "simulation_step_s,cumulative_simulation_s,host_materialization_s,metrics_capture_s,frame_total_observed_s,"
        "spawn_kernel_s,move_kernel_s,prepare_attack_kernel_s,attack_kernel_s,projectiles_kernel_s,cleanup_kernel_s,"
        "trace_kernel_s,total_kernel_s,host_sync_to_cpu_s,host_upload_s,cpu_rss_bytes,gpu_pool_used_bytes,"
        "gpu_pool_reserved_bytes,gpu_device_free_bytes,gpu_device_total_bytes,active_enemies,entity_spawned,"
        "entity_killed,bullet_spawned,escaped,result",
        0.01,
        15,
        6);
    const int enemy_grid = (kEnemyCapacity + kBlock - 1) / kBlock;
    const int path_grid = (path_len + kBlock - 1) / kBlock;
    const int tower_grid = (tower_count + kBlock - 1) / kBlock;
    auto started = std::chrono::steady_clock::now();
    for (int executed = 0; executed < max_steps; ++executed) {
        const auto step_started = std::chrono::steady_clock::now();
        spawn_kernel<<<1, kBlock>>>(
            pos_x, pos_y, hp, path_idx, alive, serial, next_serial, row_of_slot, slot_of_row, live_rows, d_free_stack,
            free_count, carry, d_counters, path_x, path_y, kTotalEnemies, kEnemyHp, kSpawnInterval);
        move_kernel<<<enemy_grid, kBlock>>>(
            pos_x, pos_y, hp, path_idx, alive, d_free_stack, free_count, d_counters, path_x, path_y, kEnemyCapacity,
            path_len, kGoalEscapeLimit, kEnemySpeed);
        compact_rows_kernel<<<1, 32>>>(alive, row_of_slot, slot_of_row, live_rows, compact_holes);
        check_goal_kernel<<<1, 1>>>(d_counters, kGoalEscapeLimit);
        record_tower_trace<<<1, 1>>>(
            d_counters, active_trace, spawned_trace, killed_trace, bullet_trace, escaped_trace, game_over_trace,
            executed);
        clear_path_kernel<<<path_grid, kBlock>>>(path_slot, path_row, path_len);
        sync_enemies_kernel<<<enemy_grid, kBlock>>>(
            pos_x, pos_y, hp, path_idx, alive, row_of_slot, view_x, view_y, view_hp, view_alive, damage, path_row,
            kEnemyCapacity, path_len);
        resolve_path_kernel<<<enemy_grid, kBlock>>>(
            path_idx, alive, row_of_slot, path_row, path_slot, kEnemyCapacity, path_len);
        attack_kernel<<<tower_grid, kBlock>>>(
            towers, tower_path_indices, tower_path_counts, map.path_stride, path_slot, view_x, view_y, view_hp,
            view_alive, damage, cooldown, target, d_counters, tower_count, kFireInterval);
        apply_damage_kernel<<<enemy_grid, kBlock>>>(
            hp, alive, damage, d_free_stack, free_count, d_counters, kEnemyCapacity);
        compact_rows_kernel<<<1, 32>>>(alive, row_of_slot, slot_of_row, live_rows, compact_holes);
        CUDA_CHECK(cudaDeviceSynchronize());
        csv.add_step(std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count());
    }
    CUDA_CHECK_LAST();
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    CUDA_CHECK(cudaMemcpy(counters.data(), d_counters, counters.size() * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int> active_steps(static_cast<size_t>(max_steps));
    std::vector<int> spawned_steps(static_cast<size_t>(max_steps));
    std::vector<int> killed_steps(static_cast<size_t>(max_steps));
    std::vector<int> bullet_steps(static_cast<size_t>(max_steps));
    std::vector<int> escaped_steps(static_cast<size_t>(max_steps));
    std::vector<int> game_over_steps(static_cast<size_t>(max_steps));
    if (max_steps > 0) {
        CUDA_CHECK(cudaMemcpy(active_steps.data(), active_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(spawned_steps.data(), spawned_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(killed_steps.data(), killed_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(bullet_steps.data(), bullet_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(escaped_steps.data(), escaped_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(game_over_steps.data(), game_over_trace, static_cast<size_t>(max_steps) * sizeof(int), cudaMemcpyDeviceToHost));
    }
    std::vector<std::string> demo_rows(static_cast<size_t>(max_steps));
    for (int step = 0; step < max_steps; ++step) {
        const int alive_count = active_steps[static_cast<size_t>(step)];
        const int spawned_count = spawned_steps[static_cast<size_t>(step)];
        const int escaped_count = escaped_steps[static_cast<size_t>(step)];
        const char* step_result = "in_progress";
        if (game_over_steps[static_cast<size_t>(step)] != 0 || escaped_count >= kGoalEscapeLimit) {
            step_result = "goal_reached";
        } else if (spawned_count >= kTotalEnemies && alive_count == 0) {
            step_result = "defended";
        }
        demo_rows[static_cast<size_t>(step)] = std::to_string(alive_count) + "," + std::to_string(spawned_count) + "," +
            std::to_string(killed_steps[static_cast<size_t>(step)]) + "," +
            std::to_string(bullet_steps[static_cast<size_t>(step)]) + "," + std::to_string(escaped_count) + "," +
            step_result;
    }
    csv.write(args.csv_path, demo_rows);

    const char* result = "in_progress";
    if (counters[5] != 0 || counters[3] >= kGoalEscapeLimit) {
        result = "goal_reached";
    } else if (counters[1] >= kTotalEnemies && counters[6] == 0) {
        result = "defended";
    }
    const double sim_time = static_cast<double>(max_steps) * static_cast<double>(kSimStepSeconds);

    std::cout << "{\n";
    std::cout << "  \"demo\": \"tower_defense\",\n";
    std::cout << "  \"steps\": " << max_steps << ",\n";
    std::cout << "  \"stop_on_goal\": false,\n";
    std::cout << "  \"csv_path\": \"" << args.csv_path << "\",\n";
    std::cout << "  \"enemy_capacity\": " << kEnemyCapacity << ",\n";
    std::cout << "  \"total_enemies\": " << kTotalEnemies << ",\n";
    std::cout << "  \"enemy_hp\": " << kEnemyHp << ",\n";
    std::cout << "  \"enemy_speed\": " << kEnemySpeed << ",\n";
    std::cout << "  \"spawn_interval\": " << kSpawnInterval << ",\n";
    std::cout << "  \"fire_interval\": " << kFireInterval << ",\n";
    std::cout << "  \"tower_count\": " << tower_count << ",\n";
    std::cout << "  \"tower_range\": " << kTowerRange << ",\n";
    std::cout << "  \"tower_damage\": " << kTowerDamage << ",\n";
    std::cout << "  \"path_length\": " << path_len << ",\n";
    std::cout << "  \"spawned\": " << counters[1] << ",\n";
    std::cout << "  \"killed\": " << counters[2] << ",\n";
    std::cout << "  \"escaped\": " << counters[3] << ",\n";
    std::cout << "  \"remaining\": " << counters[6] << ",\n";
    std::cout << "  \"result\": \"" << result << "\",\n";
    std::cout << "  \"schedule\": \"warp_compact\",\n";
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? sim_time / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(max_steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
