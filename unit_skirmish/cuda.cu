// CUDA unit skirmish.
//
// Archetypes, stored as parallel arrays:
//   {Unit, Position, Health, Attack}
//   {Unit, Position, Health}
//
// Pipeline:
//   spawn -> publish -> bin units into a 16x16 grid -> target -> move -> damage -> despawn
// Target search walks expanding grid rings and stops once the nearest unit is inside
// the searched cells. A cell that exceeds the bucket falls back to the full slot scan.
//
// Configuration matches unit_skirmish/strata.py and unit_skirmish/cupy.py.
// Per-step rows are appended in memory and written once after the run.
//
// Build from the repository root, with the MSVC x64 environment loaded:
//   nvcc -O3 -std=c++17 -arch=native --use_fast_math -o unit_skirmish/build/cuda.exe unit_skirmish/cuda.cu

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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
#include <psapi.h>
#endif

namespace {

constexpr int kSteps = 8000;
constexpr int kAttackerCapacity = 8192;
constexpr int kUnitCapacity = 98304;
constexpr int kSpawnAttackersPerStep = 32;
constexpr int kSpawnUnitsPerStep = 64;
constexpr float kWorldSize = 128.0f;
constexpr float kAttackerSpeed = 1.5f;
constexpr float kUnitSpeed = 0.45f;
constexpr float kAttackRange = 4.0f;
constexpr float kAttackDamage = 10.0f;
constexpr int kAttackCooldown = 4;
constexpr float kAttackerHp = 100.0f;
constexpr float kUnitHp = 35.0f;
constexpr double kDt = 0.01;
constexpr int kSeed = 13;
constexpr int kBlock = 256;
constexpr int kGridDim = 16;
constexpr float kGridCell = 8.0f;
constexpr int kGridCells = kGridDim * kGridDim;
constexpr int kGridMergedMax = 4096;
constexpr int kSpawnerCapacity = kSpawnAttackersPerStep + kSpawnUnitsPerStep;
constexpr int kReservedEntities = 1 + kSpawnerCapacity;
constexpr int kEntityCapacity = kReservedEntities + kAttackerCapacity + kUnitCapacity;
// Row-scoped command layout from Strata: capacities in archetype-id order.
// Spawn flush scans the spawner region. Destroy flush scans the plain-unit region.
constexpr int kCmdBaseSpawner = 1;
constexpr int kCmdBaseAttacker = kCmdBaseSpawner + kSpawnerCapacity;
constexpr int kCmdBaseUnit = kCmdBaseAttacker + kAttackerCapacity;
constexpr int kGlobalCmdBase = kCmdBaseUnit + kUnitCapacity;
constexpr int kRequestedCommands = kAttackerCapacity + kUnitCapacity;
constexpr int kCmdCapacity = kGlobalCmdBase + (kRequestedCommands > 4096 ? kRequestedCommands : 4096);
constexpr int kSpawnScanEnd = kCmdBaseSpawner + kSpawnerCapacity;
constexpr int kUnitScanEnd = kCmdBaseUnit + kUnitCapacity;
constexpr int kMaxF32Payload = 5;
constexpr int kMaxI32Payload = 3;
constexpr int kArchAttacker = 2;
constexpr int kArchUnit = 3;
constexpr int kSpawnKind = 1;
constexpr int kDestroyKind = 2;

#define CUDA_CHECK(expr)                                                                                  \
    do {                                                                                                  \
        cudaError_t status = (expr);                                                                      \
        if (status != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status), __FILE__, __LINE__); \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

template <typename T>
T* device_alloc(int count) {
    T* ptr = nullptr;
    CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(count) * sizeof(T)));
    return ptr;
}

__device__ void sk_release(int* free_stack, int* free_count, int idx) {
    int old = atomicAdd(free_count, 1);
    free_stack[old] = idx;
}

__device__ int sk_alloc_entity(int* free_ids, int* free_count) {
    int old = atomicSub(free_count, 1);
    if (old <= 0) {
        atomicAdd(free_count, 1);
        return -1;
    }
    return free_ids[old - 1];
}

__device__ void sk_release_entity(
    unsigned char* entity_alive,
    int* entity_arch,
    int* entity_row,
    int* free_ids,
    int* free_count,
    int eid) {
    entity_alive[eid] = 0;
    entity_arch[eid] = -1;
    entity_row[eid] = -1;
    int slot = atomicAdd(free_count, 1);
    free_ids[slot] = eid;
}

__device__ void sk_remove_attacker(
    int src_row,
    int* a_live,
    int* a_eids,
    int* a_slot,
    float* a_x,
    float* a_y,
    float* a_hp,
    int* a_target,
    int* a_cooldown,
    float* a_damage,
    float* a_reach,
    int* entity_row) {
    int live = a_live[0];
    if (src_row < 0 || src_row >= live) {
        return;
    }
    int last = live - 1;
    int moved = a_eids[last];
    if (src_row != last) {
        a_eids[src_row] = moved;
        a_slot[src_row] = a_slot[last];
        a_x[src_row] = a_x[last];
        a_y[src_row] = a_y[last];
        a_hp[src_row] = a_hp[last];
        a_target[src_row] = a_target[last];
        a_cooldown[src_row] = a_cooldown[last];
        a_damage[src_row] = a_damage[last];
        a_reach[src_row] = a_reach[last];
        entity_row[moved] = src_row;
    }
    a_eids[last] = -1;
    a_slot[last] = 0;
    a_x[last] = 0.0f;
    a_y[last] = 0.0f;
    a_hp[last] = 0.0f;
    a_target[last] = 0;
    a_cooldown[last] = 0;
    a_damage[last] = 0.0f;
    a_reach[last] = 0.0f;
    a_live[0] = last;
}

__device__ void sk_remove_unit(
    int src_row,
    int* u_live,
    int* u_eids,
    int* u_slot,
    float* u_x,
    float* u_y,
    float* u_hp,
    int* entity_row) {
    int live = u_live[0];
    if (src_row < 0 || src_row >= live) {
        return;
    }
    int last = live - 1;
    int moved = u_eids[last];
    if (src_row != last) {
        u_eids[src_row] = moved;
        u_slot[src_row] = u_slot[last];
        u_x[src_row] = u_x[last];
        u_y[src_row] = u_y[last];
        u_hp[src_row] = u_hp[last];
        entity_row[moved] = src_row;
    }
    u_eids[last] = -1;
    u_slot[last] = 0;
    u_x[last] = 0.0f;
    u_y[last] = 0.0f;
    u_hp[last] = 0.0f;
    u_live[0] = last;
}

__global__ void sk_clock(int* counters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    counters[0] += 1;
}

__global__ void sk_spawn(
    int* counters,
    const int* params_i,
    const float* params_f,
    const int* sp_kind,
    const int* sp_index,
    int spawner_n,
    int* cmd_kind,
    int* cmd_entity,
    int* cmd_dst,
    float* cmd_f32,
    int* cmd_i32,
    int* structural_pending,
    int cmd_base_spawner,
    int max_f32,
    int max_i32,
    int arch_attacker,
    int arch_unit,
    int spawn_kind) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= spawner_n) {
        return;
    }
    int step = counters[0] - 1;
    if (step < 0) {
        return;
    }
    int kind = sp_kind[row];
    int index = sp_index[row];
    int seq = 0;
    int slot = 0;
    int salt = 0;
    int x_i = 0;
    int y_i = 0;
    float scale = 0.0f;
    int cmd = cmd_base_spawner + row;
    if (kind == 1) {
        seq = step * params_i[2] + index;
        if (seq < params_i[4]) {
            slot = params_i[0] - 1 - seq;
            salt = params_i[6];
            x_i = (slot * 17 + salt) % 10000;
            y_i = (slot * 31 + salt * 3) % 10000;
            scale = params_f[0] / 10000.0;
            cmd_kind[cmd] = spawn_kind;
            cmd_entity[cmd] = -1;
            cmd_dst[cmd] = arch_attacker;
            cmd_f32[cmd * max_f32 + 0] = params_f[4];
            cmd_f32[cmd * max_f32 + 1] = params_f[3];
            cmd_f32[cmd * max_f32 + 2] = params_f[5];
            cmd_f32[cmd * max_f32 + 3] = (float)x_i * scale;
            cmd_f32[cmd * max_f32 + 4] = (float)y_i * scale;
            cmd_i32[cmd * max_i32 + 0] = -1;
            cmd_i32[cmd * max_i32 + 1] = 0;
            cmd_i32[cmd * max_i32 + 2] = slot;
            atomicExch(structural_pending, 1);
            atomicAdd(&counters[1], 1);
            atomicAdd(&counters[3], 1);
        }
        return;
    }
    if (kind == 2) {
        seq = step * params_i[3] + index;
        if (seq < params_i[5]) {
            slot = params_i[1] - 1 - seq;
            salt = params_i[7];
            x_i = (slot * 17 + salt) % 10000;
            y_i = (slot * 31 + salt * 3) % 10000;
            scale = params_f[0] / 10000.0;
            cmd_kind[cmd] = spawn_kind;
            cmd_entity[cmd] = -1;
            cmd_dst[cmd] = arch_unit;
            cmd_f32[cmd * max_f32 + 0] = params_f[6];
            cmd_f32[cmd * max_f32 + 1] = (float)x_i * scale;
            cmd_f32[cmd * max_f32 + 2] = (float)y_i * scale;
            cmd_i32[cmd * max_i32 + 0] = slot;
            atomicExch(structural_pending, 1);
            atomicAdd(&counters[2], 1);
            atomicAdd(&counters[4], 1);
        }
    }
}

__global__ void sk_flush(
    int* cmd_kind,
    const int* cmd_entity,
    const int* cmd_dst,
    const float* cmd_f32,
    const int* cmd_i32,
    int* structural_pending,
    int* free_ids,
    int* free_count,
    unsigned char* entity_alive,
    int* entity_arch,
    int* entity_row,
    int* a_live,
    int* a_eids,
    int* a_slot,
    float* a_x,
    float* a_y,
    float* a_hp,
    int* a_target,
    int* a_cooldown,
    float* a_damage,
    float* a_reach,
    int* u_live,
    int* u_eids,
    int* u_slot,
    float* u_x,
    float* u_y,
    float* u_hp,
    int scan_start,
    int scan_end,
    int attacker_cap,
    int unit_cap,
    int max_f32,
    int max_i32,
    int arch_attacker,
    int arch_unit,
    int spawn_kind,
    int destroy_kind,
    int* cmd_hits,
    int* cmd_hit_count) {
    if (structural_pending[0] == 0) {
        return;
    }
    int scan_lo = scan_start;
    int scan_hi = scan_end;
    if (scan_lo == kCmdBaseUnit) {
        int live_end = scan_lo + u_live[0];
        if (scan_hi > live_end) {
            scan_hi = live_end;
        }
    }
    if (scan_hi < scan_lo) {
        scan_hi = scan_lo;
    }
    if (threadIdx.x == 0) {
        cmd_hit_count[0] = 0;
    }
    __syncthreads();
    for (int cmd = scan_lo + static_cast<int>(threadIdx.x); cmd < scan_hi; cmd += static_cast<int>(blockDim.x)) {
        if (cmd_kind[cmd] != 0) {
            int hit = atomicAdd(cmd_hit_count, 1);
            if (hit < kCmdCapacity) {
                cmd_hits[hit] = cmd;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int hit_n = cmd_hit_count[0];
    if (hit_n > kCmdCapacity) {
        hit_n = kCmdCapacity;
    }
    for (int i = 1; i < hit_n; ++i) {
        int key = cmd_hits[i];
        int j = i - 1;
        while (j >= 0 && cmd_hits[j] > key) {
            cmd_hits[j + 1] = cmd_hits[j];
            j -= 1;
        }
        cmd_hits[j + 1] = key;
    }
    for (int hit_i = 0; hit_i < hit_n; ++hit_i) {
        int cmd = cmd_hits[hit_i];
        int kind = cmd_kind[cmd];
        if (kind == 0) {
            continue;
        }
        if (kind == destroy_kind) {
            int eid = cmd_entity[cmd];
            if (eid < 0 || !entity_alive[eid]) {
                continue;
            }
            int src_arch = entity_arch[eid];
            int src_row = entity_row[eid];
            if (src_arch == arch_attacker) {
                sk_remove_attacker(src_row, a_live, a_eids, a_slot, a_x, a_y, a_hp, a_target, a_cooldown, a_damage, a_reach, entity_row);
            } else if (src_arch == arch_unit) {
                sk_remove_unit(src_row, u_live, u_eids, u_slot, u_x, u_y, u_hp, entity_row);
            }
            sk_release_entity(entity_alive, entity_arch, entity_row, free_ids, free_count, eid);
            continue;
        }
        if (kind == spawn_kind) {
            int eid = sk_alloc_entity(free_ids, free_count);
            if (eid < 0) {
                continue;
            }
            int dst = cmd_dst[cmd];
            if (dst == arch_attacker) {
                int row = a_live[0];
                if (row >= attacker_cap) {
                    sk_release_entity(entity_alive, entity_arch, entity_row, free_ids, free_count, eid);
                    continue;
                }
                a_live[0] = row + 1;
                a_eids[row] = eid;
                a_damage[row] = cmd_f32[cmd * max_f32 + 0];
                a_reach[row] = cmd_f32[cmd * max_f32 + 1];
                a_hp[row] = cmd_f32[cmd * max_f32 + 2];
                a_x[row] = cmd_f32[cmd * max_f32 + 3];
                a_y[row] = cmd_f32[cmd * max_f32 + 4];
                a_target[row] = cmd_i32[cmd * max_i32 + 0];
                a_cooldown[row] = cmd_i32[cmd * max_i32 + 1];
                a_slot[row] = cmd_i32[cmd * max_i32 + 2];
                entity_alive[eid] = 1;
                entity_arch[eid] = arch_attacker;
                entity_row[eid] = row;
            } else if (dst == arch_unit) {
                int row = u_live[0];
                if (row >= unit_cap) {
                    sk_release_entity(entity_alive, entity_arch, entity_row, free_ids, free_count, eid);
                    continue;
                }
                u_live[0] = row + 1;
                u_eids[row] = eid;
                u_hp[row] = cmd_f32[cmd * max_f32 + 0];
                u_x[row] = cmd_f32[cmd * max_f32 + 1];
                u_y[row] = cmd_f32[cmd * max_f32 + 2];
                u_slot[row] = cmd_i32[cmd * max_i32 + 0];
                entity_alive[eid] = 1;
                entity_arch[eid] = arch_unit;
                entity_row[eid] = row;
            } else {
                sk_release_entity(entity_alive, entity_arch, entity_row, free_ids, free_count, eid);
            }
        }
    }
    for (int hit_i = 0; hit_i < hit_n; ++hit_i) {
        cmd_kind[cmd_hits[hit_i]] = 0;
    }
    structural_pending[0] = 0;
}

__global__ void sk_publish(
    const int* u_live,
    const int* u_slot,
    const float* u_x,
    const float* u_y,
    const float* u_hp,
    float* unit_pos,
    float* unit_hp,
    int* unit_alive,
    float* unit_damage) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    int slot = u_slot[row];
    unit_pos[slot * 2] = u_x[row];
    unit_pos[slot * 2 + 1] = u_y[row];
    unit_hp[slot] = u_hp[row];
    unit_alive[slot] = 1;
    unit_damage[slot] = 0.0f;
}

__device__ int sk_grid_cell(float x, float y) {
    int cx = static_cast<int>(x / kGridCell);
    int cy = static_cast<int>(y / kGridCell);
    if (cx < 0) {
        cx = 0;
    }
    if (cy < 0) {
        cy = 0;
    }
    if (cx >= kGridDim) {
        cx = kGridDim - 1;
    }
    if (cy >= kGridDim) {
        cy = kGridDim - 1;
    }
    return cy * kGridDim + cx;
}

__device__ void sk_consider(int slot, float x, float y, const float* unit_pos, int& best, float& best_d2) {
    float dx = unit_pos[slot * 2] - x;
    float dy = unit_pos[slot * 2 + 1] - y;
    float d2 = dx * dx + dy * dy;
    if (d2 < best_d2 || (d2 == best_d2 && slot < best)) {
        best_d2 = d2;
        best = slot;
    }
}

__global__ void sk_bin(
    const int* u_live,
    const int* u_slot,
    const float* u_x,
    const float* u_y,
    const float* u_hp,
    int* grid_count,
    int* grid_merged,
    int* grid_overflow,
    int* grid_occupied) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    if (u_hp[row] <= 0.0f) {
        return;
    }
    int cell = sk_grid_cell(u_x[row], u_y[row]);
    int n = atomicAdd(grid_count + cell, 1);
    if (n < kGridMergedMax) {
        grid_merged[cell * kGridMergedMax + n] = u_slot[row];
    } else {
        grid_overflow[0] = 1;
    }
    grid_occupied[0] = 1;
}

template <bool SkipEmpty, int RowsPerThread>
__global__ void sk_select(
    const int* a_live,
    const float* a_x,
    const float* a_y,
    int* a_target,
    const int* unit_alive,
    const float* unit_pos,
    const float* unit_hp,
    int unit_capacity,
    const int* grid_count,
    const int* grid_merged,
    const int* grid_overflow,
    const int* grid_occupied) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * RowsPerThread;
    if (SkipEmpty && grid_occupied[0] == 0) {
        for (int sub = 0; sub < RowsPerThread; ++sub) {
            const int row = base + sub;
            if (row < a_live[0]) {
                a_target[row] = -1;
            }
        }
        return;
    }
    for (int sub = 0; sub < RowsPerThread; ++sub) {
    const int row = base + sub;
    if (row >= a_live[0]) {
        return;
    }
    int best = -1;
    float best_d2 = 1e+30f;
    float x = a_x[row];
    float y = a_y[row];
    if (grid_overflow[0] != 0) {
        for (int slot = 0; slot < unit_capacity; ++slot) {
            if (unit_alive[slot] == 0 || unit_hp[slot] <= 0.0f) {
                continue;
            }
            sk_consider(slot, x, y, unit_pos, best, best_d2);
        }
        a_target[row] = best;
        continue;
    }
    int cx = static_cast<int>(x / kGridCell);
    int cy = static_cast<int>(y / kGridCell);
    if (cx < 0) {
        cx = 0;
    }
    if (cy < 0) {
        cy = 0;
    }
    if (cx >= kGridDim) {
        cx = kGridDim - 1;
    }
    if (cy >= kGridDim) {
        cy = kGridDim - 1;
    }
    for (int radius = 0; radius < kGridDim; ++radius) {
        for (int oy = -radius; oy <= radius; ++oy) {
            for (int ox = -radius; ox <= radius; ++ox) {
                int ax = ox < 0 ? -ox : ox;
                int ay = oy < 0 ? -oy : oy;
                if (radius > 0 && ax != radius && ay != radius) {
                    continue;
                }
                int gx = cx + ox;
                int gy = cy + oy;
                if (gx < 0 || gy < 0 || gx >= kGridDim || gy >= kGridDim) {
                    continue;
                }
                int home = gy * kGridDim + gx;
                int n = grid_count[home];
                if (n > kGridMergedMax) {
                    n = kGridMergedMax;
                }
                for (int item = 0; item < n; ++item) {
                    sk_consider(grid_merged[home * kGridMergedMax + item], x, y, unit_pos, best, best_d2);
                }
            }
        }
        float x0 = static_cast<float>(cx - radius) * kGridCell;
        float y0 = static_cast<float>(cy - radius) * kGridCell;
        float x1 = static_cast<float>(cx + radius + 1) * kGridCell;
        float y1 = static_cast<float>(cy + radius + 1) * kGridCell;
        if (x0 < 0.0f) {
            x0 = 0.0f;
        }
        if (y0 < 0.0f) {
            y0 = 0.0f;
        }
        if (x1 > kWorldSize) {
            x1 = kWorldSize;
        }
        if (y1 > kWorldSize) {
            y1 = kWorldSize;
        }
        float limit = 1e+30f;
        if (x0 > 0.0f) {
            float left = x - x0;
            if (left < limit) {
                limit = left;
            }
        }
        if (x1 < kWorldSize) {
            float right = x1 - x;
            if (right < limit) {
                limit = right;
            }
        }
        if (y0 > 0.0f) {
            float down = y - y0;
            if (down < limit) {
                limit = down;
            }
        }
        if (y1 < kWorldSize) {
            float up = y1 - y;
            if (up < limit) {
                limit = up;
            }
        }
        if (best >= 0 && best_d2 < limit * limit) {
            break;
        }
    }
    a_target[row] = best;
    }
}

__global__ void sk_move_units(
    const int* u_live,
    const int* u_slot,
    float* u_x,
    float* u_y,
    float* unit_pos,
    float world,
    float unit_speed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    int slot = u_slot[row];
    int vx_i = (slot % 7) - 3;
    int vy_i = ((slot * 3) % 5) - 2;
    float x = u_x[row] + (float)vx_i * unit_speed;
    float y = u_y[row] + (float)vy_i * unit_speed;
    if (x >= world) {
        x -= world;
    }
    if (x < 0.0f) {
        x += world;
    }
    if (y >= world) {
        y -= world;
    }
    if (y < 0.0f) {
        y += world;
    }
    u_x[row] = x;
    u_y[row] = y;
    unit_pos[slot * 2] = x;
    unit_pos[slot * 2 + 1] = y;
}

__global__ void sk_move_attackers(
    const int* a_live,
    float* a_x,
    float* a_y,
    const int* a_target,
    const int* unit_alive,
    const float* unit_pos,
    float attacker_speed) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a_live[0]) {
        return;
    }
    int target = a_target[row];
    if (target < 0 || unit_alive[target] == 0) {
        return;
    }
    float dx = unit_pos[target * 2] - a_x[row];
    float dy = unit_pos[target * 2 + 1] - a_y[row];
    float d2 = dx * dx + dy * dy;
    if (d2 > 1e-06) {
        float t9 = (d2 + 1e-06);
        float t8 = sqrtf(t9);
        float inv = (1.0 / t8);
        a_x[row] = (a_x[row] + ((dx * inv) * attacker_speed));
        a_y[row] = (a_y[row] + ((dy * inv) * attacker_speed));
    }
}

__global__ void sk_attack(
    const int* a_live,
    const float* a_x,
    const float* a_y,
    const int* a_target,
    int* a_cooldown,
    const float* a_damage,
    const float* a_reach,
    const int* unit_alive,
    const float* unit_pos,
    float* unit_damage,
    int cooldown_steps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= a_live[0]) {
        return;
    }
    if (a_cooldown[row] > 0) {
        a_cooldown[row] -= 1;
        return;
    }
    int target = a_target[row];
    if (target < 0 || unit_alive[target] == 0) {
        return;
    }
    float dx = unit_pos[target * 2] - a_x[row];
    float dy = unit_pos[target * 2 + 1] - a_y[row];
    float d2 = dx * dx + dy * dy;
    float reach = a_reach[row];
    if (d2 <= reach * reach) {
        atomicAdd(&unit_damage[target], a_damage[row]);
        a_cooldown[row] = cooldown_steps;
    }
}

__global__ void sk_apply_damage(
    const int* u_live,
    const int* u_slot,
    float* u_hp,
    float* unit_hp,
    float* unit_damage) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    int slot = u_slot[row];
    u_hp[row] = u_hp[row] - unit_damage[slot];
    unit_hp[slot] = u_hp[row];
    unit_damage[slot] = 0.0f;
}

__global__ void sk_despawn(
    int* counters,
    const int* u_live,
    const int* u_eids,
    const int* u_slot,
    const float* u_hp,
    int* unit_alive,
    float* unit_hp,
    int* unit_free,
    int* unit_free_count,
    int* cmd_kind,
    int* cmd_entity,
    int* cmd_dst,
    int* structural_pending,
    int cmd_base_unit,
    int destroy_kind) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    if (u_hp[row] <= 0.0f) {
        int slot = u_slot[row];
        unit_alive[slot] = 0;
        unit_hp[slot] = 0.0f;
        atomicAdd(&counters[4], -1);
        atomicAdd(&counters[5], 1);
        sk_release(unit_free, unit_free_count, slot);
        int cmd = cmd_base_unit + row;
        cmd_kind[cmd] = destroy_kind;
        cmd_entity[cmd] = u_eids[row];
        cmd_dst[cmd] = -1;
        atomicExch(structural_pending, 1);
    }
}

__global__ void sk_record(
    const int* counters,
    int* trace_entity,
    int* trace_attackers,
    int* trace_units,
    int steps) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int idx = counters[0] - 1;
    if (idx < 0 || idx >= steps) {
        return;
    }
    int attackers = counters[3];
    int units = counters[4];
    trace_attackers[idx] = attackers;
    trace_units[idx] = units;
    trace_entity[idx] = attackers + units;
}

int div_up(int count) {
    return (count + kBlock - 1) / kBlock;
}

long long process_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters;
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        return static_cast<long long>(counters.WorkingSetSize);
    }
#endif
    return -1;
}

struct MemorySample {
    long long cpu_rss = -1;
    long long gpu_used = 0;
    long long gpu_free = 0;
    long long gpu_total = 0;
};

MemorySample sample_memory() {
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    MemorySample sample;
    sample.cpu_rss = process_rss_bytes();
    sample.gpu_free = static_cast<long long>(free_bytes);
    sample.gpu_total = static_cast<long long>(total_bytes);
    sample.gpu_used = sample.gpu_total - sample.gpu_free;
    if (sample.gpu_used < 0) {
        sample.gpu_used = 0;
    }
    return sample;
}

struct StepRow {
    double wall = 0.0;
    double cumulative = 0.0;
    MemorySample memory;
    int attacker_live = 0;
    int unit_live = 0;
    int spawner_live = 0;
    double spawn_kernel_s = 0.0;
    double target_kernel_s = 0.0;
    double move_kernel_s = 0.0;
    double damage_kernel_s = 0.0;
    double despawn_kernel_s = 0.0;
    double structural_apply_kernel_s = 0.0;
    double total_kernel_s = 0.0;
    double gpu_pool_used_bytes = 0.0;
    double gpu_pool_reserved_bytes = 0.0;
    double metrics_capture_s = 0.0;
};

bool spawn_flush_needed(int step) {
    return step * kSpawnAttackersPerStep < kAttackerCapacity || step * kSpawnUnitsPerStep < kUnitCapacity;
}

struct GpuSpan {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    bool enabled = false;
    bool recorded = false;

    void create() {
        enabled = true;
        recorded = false;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    void destroy() {
        if (start != nullptr) {
            cudaEventDestroy(start);
            start = nullptr;
        }
        if (stop != nullptr) {
            cudaEventDestroy(stop);
            stop = nullptr;
        }
        enabled = false;
    }

    void begin() {
        if (!enabled) {
            return;
        }
        recorded = true;
        CUDA_CHECK(cudaEventRecord(start));
    }

    void end() {
        if (!enabled || !recorded) {
            return;
        }
        CUDA_CHECK(cudaEventRecord(stop));
    }

    double seconds() const {
        if (!enabled || !recorded) {
            return 0.0;
        }
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
        return static_cast<double>(milliseconds) * 0.001;
    }
};

std::string csv_float(double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.16g", value);
    return buf;
}

void write_csv(
    const std::string& path,
    const std::vector<StepRow>& rows,
    const std::vector<int>& entity,
    const std::vector<int>& attackers,
    const std::vector<int>& units,
    bool profile) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "Could not write CSV %s\n", path.c_str());
        std::exit(1);
    }
    out << "frame,sim_step_seconds,simulation_time_s,simulation_fps,step_fps,wall_step_s,simulation_step_s,wall_fps,"
           "cumulative_wall_time_s,entity_count,attacker_count,unit_count,cpu_rss_bytes,gpu_used_bytes,"
           "gpu_free_bytes,gpu_total_bytes";
    if (profile) {
        out << ",attacker_live,unit_live,spawner_live,spawn_kernel_s,target_kernel_s,move_kernel_s,damage_kernel_s,"
               "despawn_kernel_s,structural_apply_kernel_s,total_kernel_s,gpu_pool_used_bytes,"
               "gpu_pool_reserved_bytes,metrics_capture_s";
    }
    out << '\n';
    for (int index = 0; index < static_cast<int>(rows.size()); ++index) {
        const int frame = index + 1;
        const double wall = rows[static_cast<size_t>(index)].wall;
        const double cumulative = rows[static_cast<size_t>(index)].cumulative;
        const double sim_time = static_cast<double>(frame) * static_cast<double>(kDt);
        const double sim_fps = cumulative > 0.0 ? sim_time / cumulative : 0.0;
        const double step_fps = cumulative > 0.0 ? static_cast<double>(frame) / cumulative : 0.0;
        const double wall_fps = wall > 0.0 ? 1.0 / wall : 0.0;
        const MemorySample& memory = rows[static_cast<size_t>(index)].memory;
        const StepRow& row = rows[static_cast<size_t>(index)];
        out << frame << ',' << csv_float(kDt) << ',' << csv_float(sim_time) << ',' << csv_float(sim_fps) << ','
            << csv_float(step_fps) << ',' << csv_float(wall) << ',' << csv_float(wall) << ',' << csv_float(wall_fps) << ','
            << csv_float(cumulative) << ',' << entity[static_cast<size_t>(index)] << ','
            << attackers[static_cast<size_t>(index)] << ',' << units[static_cast<size_t>(index)] << ',';
        if (memory.cpu_rss >= 0) {
            out << memory.cpu_rss;
        }
        out << ',' << memory.gpu_used << ',' << memory.gpu_free << ',' << memory.gpu_total;
        if (profile) {
            out << ',' << row.attacker_live << ',' << row.unit_live << ',' << row.spawner_live << ','
                << csv_float(row.spawn_kernel_s) << ',' << csv_float(row.target_kernel_s) << ','
                << csv_float(row.move_kernel_s) << ',' << csv_float(row.damage_kernel_s) << ','
                << csv_float(row.despawn_kernel_s) << ',' << csv_float(row.structural_apply_kernel_s) << ','
                << csv_float(row.total_kernel_s) << ',' << csv_float(row.gpu_pool_used_bytes) << ','
                << csv_float(row.gpu_pool_reserved_bytes) << ',' << csv_float(row.metrics_capture_s);
        }
        out << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    int steps = kSteps;
    std::string csv_path = "unit_skirmish/results/cuda.csv";
    bool profile = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--steps" && i + 1 < argc) {
            steps = std::atoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--profile-runtime") {
            profile = true;
        } else {
            std::fprintf(stderr, "Usage: cuda.exe [--steps N] [--csv PATH] [--profile-runtime]\n");
            return 2;
        }
    }
    if (steps < 1) {
        std::fprintf(stderr, "steps must be positive\n");
        return 2;
    }

    const int params_i_host[9] = {
        kAttackerCapacity,
        kUnitCapacity,
        kSpawnAttackersPerStep,
        kSpawnUnitsPerStep,
        kAttackerCapacity,
        kUnitCapacity,
        kSeed,
        kSeed + 1000,
        kAttackCooldown,
    };
    const float params_f_host[8] = {
        kWorldSize,
        kAttackerSpeed,
        kUnitSpeed,
        kAttackRange,
        kAttackDamage,
        kAttackerHp,
        kUnitHp,
        static_cast<float>(kDt),
    };
    const int unit_free_count_host = 0;
    const int free_count_host = kEntityCapacity - kReservedEntities;
    std::vector<int> sp_kind_host(kSpawnerCapacity, 2);
    std::vector<int> sp_index_host(kSpawnerCapacity, 0);
    for (int index = 0; index < kSpawnAttackersPerStep; ++index) {
        sp_kind_host[static_cast<size_t>(index)] = 1;
        sp_index_host[static_cast<size_t>(index)] = index;
    }
    for (int index = 0; index < kSpawnUnitsPerStep; ++index) {
        sp_index_host[static_cast<size_t>(kSpawnAttackersPerStep + index)] = index;
    }
    std::vector<int> free_ids_host(static_cast<size_t>(kEntityCapacity));
    for (int index = 0; index < kEntityCapacity; ++index) {
        free_ids_host[static_cast<size_t>(index)] = kEntityCapacity - 1 - index;
    }
    std::vector<unsigned char> entity_alive_host(static_cast<size_t>(kEntityCapacity), 0);
    for (int index = 0; index < kReservedEntities; ++index) {
        entity_alive_host[static_cast<size_t>(index)] = 1;
    }
    std::vector<int> entity_missing(static_cast<size_t>(kEntityCapacity), -1);
    std::vector<int> missing_attackers(static_cast<size_t>(kAttackerCapacity), -1);
    std::vector<int> missing_units(static_cast<size_t>(kUnitCapacity), -1);
    std::vector<int> cmd_missing(static_cast<size_t>(kCmdCapacity), -1);

    int* params_i = device_alloc<int>(9);
    float* params_f = device_alloc<float>(8);
    int* counters = device_alloc<int>(6);
    int* sp_kind = device_alloc<int>(kSpawnerCapacity);
    int* sp_index = device_alloc<int>(kSpawnerCapacity);
    int* a_live = device_alloc<int>(1);
    int* a_eids = device_alloc<int>(kAttackerCapacity);
    int* a_slot = device_alloc<int>(kAttackerCapacity);
    float* a_x = device_alloc<float>(kAttackerCapacity);
    float* a_y = device_alloc<float>(kAttackerCapacity);
    float* a_hp = device_alloc<float>(kAttackerCapacity);
    int* a_target = device_alloc<int>(kAttackerCapacity);
    int* a_cooldown = device_alloc<int>(kAttackerCapacity);
    float* a_damage = device_alloc<float>(kAttackerCapacity);
    float* a_reach = device_alloc<float>(kAttackerCapacity);
    int* u_live = device_alloc<int>(1);
    int* u_eids = device_alloc<int>(kUnitCapacity);
    int* u_slot = device_alloc<int>(kUnitCapacity);
    float* u_x = device_alloc<float>(kUnitCapacity);
    float* u_y = device_alloc<float>(kUnitCapacity);
    float* u_hp = device_alloc<float>(kUnitCapacity);
    float* unit_pos = device_alloc<float>(kUnitCapacity * 2);
    float* unit_hp = device_alloc<float>(kUnitCapacity);
    int* unit_alive = device_alloc<int>(kUnitCapacity);
    float* unit_damage = device_alloc<float>(kUnitCapacity);
    int* grid_count = device_alloc<int>(kGridCells);
    int* grid_merged = device_alloc<int>(kGridCells * kGridMergedMax);
    int* grid_overflow = device_alloc<int>(1);
    int* grid_occupied = device_alloc<int>(1);
    int* unit_free = device_alloc<int>(kUnitCapacity);
    int* unit_free_count = device_alloc<int>(1);
    int* free_ids = device_alloc<int>(kEntityCapacity);
    int* free_count = device_alloc<int>(1);
    unsigned char* entity_alive = device_alloc<unsigned char>(kEntityCapacity);
    int* entity_arch = device_alloc<int>(kEntityCapacity);
    int* entity_row = device_alloc<int>(kEntityCapacity);
    int* trace_entity = device_alloc<int>(steps);
    int* trace_attackers = device_alloc<int>(steps);
    int* trace_units = device_alloc<int>(steps);
    int* cmd_kind = device_alloc<int>(kCmdCapacity);
    int* cmd_entity = device_alloc<int>(kCmdCapacity);
    int* cmd_dst = device_alloc<int>(kCmdCapacity);
    float* cmd_f32 = device_alloc<float>(kCmdCapacity * kMaxF32Payload);
    int* cmd_i32 = device_alloc<int>(kCmdCapacity * kMaxI32Payload);
    int* structural_pending = device_alloc<int>(1);
    int* cmd_hits = device_alloc<int>(kCmdCapacity);
    int* cmd_hit_count = device_alloc<int>(1);

    CUDA_CHECK(cudaMemcpy(params_i, params_i_host, sizeof(params_i_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(params_f, params_f_host, sizeof(params_f_host), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(counters, 0, 6 * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(sp_kind, sp_kind_host.data(), kSpawnerCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(sp_index, sp_index_host.data(), kSpawnerCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(a_live, 0, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(a_eids, missing_attackers.data(), kAttackerCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(a_slot, 0, kAttackerCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(a_x, 0, kAttackerCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(a_y, 0, kAttackerCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(a_hp, 0, kAttackerCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(a_target, 0, kAttackerCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(a_cooldown, 0, kAttackerCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(a_damage, 0, kAttackerCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(a_reach, 0, kAttackerCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(u_live, 0, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(u_eids, missing_units.data(), kUnitCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(u_slot, 0, kUnitCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(u_x, 0, kUnitCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(u_y, 0, kUnitCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(u_hp, 0, kUnitCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(unit_pos, 0, static_cast<size_t>(kUnitCapacity) * 2 * sizeof(float)));
    CUDA_CHECK(cudaMemset(unit_hp, 0, kUnitCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(unit_alive, 0, kUnitCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemset(unit_damage, 0, kUnitCapacity * sizeof(float)));
    CUDA_CHECK(cudaMemset(unit_free, 0, kUnitCapacity * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(unit_free_count, &unit_free_count_host, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(free_ids, free_ids_host.data(), kEntityCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(free_count, &free_count_host, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        entity_alive, entity_alive_host.data(), kEntityCapacity * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(entity_arch, entity_missing.data(), kEntityCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(entity_row, entity_missing.data(), kEntityCapacity * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(trace_entity, 0, static_cast<size_t>(steps) * sizeof(int)));
    CUDA_CHECK(cudaMemset(trace_attackers, 0, static_cast<size_t>(steps) * sizeof(int)));
    CUDA_CHECK(cudaMemset(trace_units, 0, static_cast<size_t>(steps) * sizeof(int)));
    CUDA_CHECK(cudaMemset(cmd_kind, 0, static_cast<size_t>(kCmdCapacity) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(cmd_entity, cmd_missing.data(), static_cast<size_t>(kCmdCapacity) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(cmd_dst, cmd_missing.data(), static_cast<size_t>(kCmdCapacity) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(cmd_f32, 0, static_cast<size_t>(kCmdCapacity) * kMaxF32Payload * sizeof(float)));
    CUDA_CHECK(cudaMemset(cmd_i32, 0, static_cast<size_t>(kCmdCapacity) * kMaxI32Payload * sizeof(int)));
    CUDA_CHECK(cudaMemset(structural_pending, 0, sizeof(int)));

    std::vector<StepRow> rows;
    rows.reserve(static_cast<size_t>(steps));
    const auto started = std::chrono::steady_clock::now();
    double cumulative = 0.0;
    const int attacker_grid = div_up(kAttackerCapacity);
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    const bool skip_empty = device.multiProcessorCount >= 64;
    const int rows_per_thread = skip_empty ? 1 : 2;
    const int select_threads = kAttackerCapacity / rows_per_thread;
    const int select_grid = (select_threads + kBlock - 1) / kBlock;
    const int unit_grid = div_up(kUnitCapacity);
    const int span_count = profile ? steps : 1;
    std::vector<GpuSpan> spawn_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> flush_spawn_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> target_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> move_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> damage_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> despawn_spans(static_cast<size_t>(span_count));
    std::vector<GpuSpan> flush_despawn_spans(static_cast<size_t>(span_count));
    if (profile) {
        for (int index = 0; index < steps; ++index) {
            spawn_spans[static_cast<size_t>(index)].create();
            flush_spawn_spans[static_cast<size_t>(index)].create();
            target_spans[static_cast<size_t>(index)].create();
            move_spans[static_cast<size_t>(index)].create();
            damage_spans[static_cast<size_t>(index)].create();
            despawn_spans[static_cast<size_t>(index)].create();
            flush_despawn_spans[static_cast<size_t>(index)].create();
        }
    }
    for (int step = 0; step < steps; ++step) {
        const int span_index = profile ? step : 0;
        GpuSpan& spawn_span = spawn_spans[static_cast<size_t>(span_index)];
        GpuSpan& flush_spawn_span = flush_spawn_spans[static_cast<size_t>(span_index)];
        GpuSpan& target_span = target_spans[static_cast<size_t>(span_index)];
        GpuSpan& move_span = move_spans[static_cast<size_t>(span_index)];
        GpuSpan& damage_span = damage_spans[static_cast<size_t>(span_index)];
        GpuSpan& despawn_span = despawn_spans[static_cast<size_t>(span_index)];
        GpuSpan& flush_despawn_span = flush_despawn_spans[static_cast<size_t>(span_index)];
        const auto step_started = std::chrono::steady_clock::now();
        spawn_span.begin();
        CUDA_CHECK(cudaMemset(structural_pending, 0, sizeof(int)));
        sk_clock<<<1, 1>>>(counters);
        sk_spawn<<<div_up(kSpawnerCapacity), kBlock>>>(
            counters,
            params_i,
            params_f,
            sp_kind,
            sp_index,
            kSpawnerCapacity,
            cmd_kind,
            cmd_entity,
            cmd_dst,
            cmd_f32,
            cmd_i32,
            structural_pending,
            kCmdBaseSpawner,
            kMaxF32Payload,
            kMaxI32Payload,
            kArchAttacker,
            kArchUnit,
            kSpawnKind);
        spawn_span.end();
        if (spawn_flush_needed(step)) {
            flush_spawn_span.begin();
            sk_flush<<<1, kBlock>>>(
            cmd_kind,
            cmd_entity,
            cmd_dst,
            cmd_f32,
            cmd_i32,
            structural_pending,
            free_ids,
            free_count,
            entity_alive,
            entity_arch,
            entity_row,
            a_live,
            a_eids,
            a_slot,
            a_x,
            a_y,
            a_hp,
            a_target,
            a_cooldown,
            a_damage,
            a_reach,
            u_live,
            u_eids,
            u_slot,
            u_x,
            u_y,
            u_hp,
            kCmdBaseSpawner,
            kSpawnScanEnd,
            kAttackerCapacity,
            kUnitCapacity,
            kMaxF32Payload,
            kMaxI32Payload,
            kArchAttacker,
            kArchUnit,
            kSpawnKind,
            kDestroyKind,
            cmd_hits,
            cmd_hit_count);
            flush_spawn_span.end();
        }
        target_span.begin();
        CUDA_CHECK(cudaMemset(grid_count, 0, static_cast<size_t>(kGridCells) * sizeof(int)));
        CUDA_CHECK(cudaMemset(grid_overflow, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(grid_occupied, 0, sizeof(int)));
        sk_publish<<<unit_grid, kBlock>>>(u_live, u_slot, u_x, u_y, u_hp, unit_pos, unit_hp, unit_alive, unit_damage);
        sk_bin<<<unit_grid, kBlock>>>(u_live, u_slot, u_x, u_y, u_hp, grid_count, grid_merged, grid_overflow, grid_occupied);
        if (skip_empty) {
            sk_select<true, 1><<<select_grid, kBlock>>>(
                a_live,
                a_x,
                a_y,
                a_target,
                unit_alive,
                unit_pos,
                unit_hp,
                kUnitCapacity,
                grid_count,
                grid_merged,
                grid_overflow,
                grid_occupied);
        } else {
            sk_select<false, 2><<<select_grid, kBlock>>>(
                a_live,
                a_x,
                a_y,
                a_target,
                unit_alive,
                unit_pos,
                unit_hp,
                kUnitCapacity,
                grid_count,
                grid_merged,
                grid_overflow,
                grid_occupied);
        }
        target_span.end();
        move_span.begin();
        sk_move_units<<<unit_grid, kBlock>>>(u_live, u_slot, u_x, u_y, unit_pos, kWorldSize, kUnitSpeed);
        sk_move_attackers<<<attacker_grid, kBlock>>>(a_live, a_x, a_y, a_target, unit_alive, unit_pos, kAttackerSpeed);
        move_span.end();
        damage_span.begin();
        sk_attack<<<attacker_grid, kBlock>>>(
            a_live,
            a_x,
            a_y,
            a_target,
            a_cooldown,
            a_damage,
            a_reach,
            unit_alive,
            unit_pos,
            unit_damage,
            kAttackCooldown);
        sk_apply_damage<<<unit_grid, kBlock>>>(u_live, u_slot, u_hp, unit_hp, unit_damage);
        damage_span.end();
        despawn_span.begin();
        sk_despawn<<<unit_grid, kBlock>>>(
            counters,
            u_live,
            u_eids,
            u_slot,
            u_hp,
            unit_alive,
            unit_hp,
            unit_free,
            unit_free_count,
            cmd_kind,
            cmd_entity,
            cmd_dst,
            structural_pending,
            kCmdBaseUnit,
            kDestroyKind);
        despawn_span.end();
        sk_record<<<1, 1>>>(counters, trace_entity, trace_attackers, trace_units, steps);
        CUDA_CHECK(cudaDeviceSynchronize());
        int pending = 0;
        CUDA_CHECK(cudaMemcpy(&pending, structural_pending, sizeof(int), cudaMemcpyDeviceToHost));
        if (pending != 0) {
            flush_despawn_span.begin();
            sk_flush<<<1, kBlock>>>(
            cmd_kind,
            cmd_entity,
            cmd_dst,
            cmd_f32,
            cmd_i32,
            structural_pending,
            free_ids,
            free_count,
            entity_alive,
            entity_arch,
            entity_row,
            a_live,
            a_eids,
            a_slot,
            a_x,
            a_y,
            a_hp,
            a_target,
            a_cooldown,
            a_damage,
            a_reach,
            u_live,
            u_eids,
            u_slot,
            u_x,
            u_y,
            u_hp,
            kCmdBaseUnit,
            kUnitScanEnd,
            kAttackerCapacity,
            kUnitCapacity,
            kMaxF32Payload,
            kMaxI32Payload,
            kArchAttacker,
            kArchUnit,
            kSpawnKind,
            kDestroyKind,
            cmd_hits,
            cmd_hit_count);
            flush_despawn_span.end();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_started).count();
        cumulative += wall;
        StepRow row;
        row.wall = wall;
        row.cumulative = cumulative;
        row.memory = sample_memory();
        rows.push_back(row);
    }
    CUDA_CHECK(cudaGetLastError());
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    std::vector<int> entity(static_cast<size_t>(steps));
    std::vector<int> attackers(static_cast<size_t>(steps));
    std::vector<int> units(static_cast<size_t>(steps));
    int counter_host[6] = {};
    CUDA_CHECK(cudaMemcpy(entity.data(), trace_entity, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(
        attackers.data(), trace_attackers, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(units.data(), trace_units, static_cast<size_t>(steps) * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(counter_host, counters, sizeof(counter_host), cudaMemcpyDeviceToHost));
    if (profile) {
        const auto capture_started = std::chrono::steady_clock::now();
        for (int step = 0; step < steps; ++step) {
            StepRow& row = rows[static_cast<size_t>(step)];
            const std::size_t index = static_cast<std::size_t>(step);
            row.spawn_kernel_s = spawn_spans[index].seconds();
            row.target_kernel_s = target_spans[index].seconds();
            row.move_kernel_s = move_spans[index].seconds();
            row.damage_kernel_s = damage_spans[index].seconds();
            row.despawn_kernel_s = despawn_spans[index].seconds();
            row.structural_apply_kernel_s = flush_spawn_spans[index].seconds() + flush_despawn_spans[index].seconds();
            row.total_kernel_s = row.spawn_kernel_s + row.target_kernel_s + row.move_kernel_s + row.damage_kernel_s +
                row.despawn_kernel_s + row.structural_apply_kernel_s;
            row.attacker_live = attackers[index];
            row.unit_live = units[index];
            row.spawner_live = kSpawnerCapacity;
            row.gpu_pool_used_bytes = static_cast<double>(row.memory.gpu_used);
            row.gpu_pool_reserved_bytes = static_cast<double>(row.memory.gpu_total);
            row.metrics_capture_s = 0.0;
        }
        const double capture_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - capture_started).count();
        if (!rows.empty()) {
            rows.back().metrics_capture_s = capture_s;
        }
    }
    write_csv(csv_path, rows, entity, attackers, units, profile);
    for (GpuSpan& span : spawn_spans) span.destroy();
    for (GpuSpan& span : flush_spawn_spans) span.destroy();
    for (GpuSpan& span : target_spans) span.destroy();
    for (GpuSpan& span : move_spans) span.destroy();
    for (GpuSpan& span : damage_spans) span.destroy();
    for (GpuSpan& span : despawn_spans) span.destroy();
    for (GpuSpan& span : flush_despawn_spans) span.destroy();

    const double sim_time = static_cast<double>(steps) * static_cast<double>(kDt);
    std::cout << "{\n";
    std::cout << "  \"implementation\": \"cuda\",\n";
    std::cout << "  \"steps\": " << steps << ",\n";
    std::cout << "  \"attacker_capacity\": " << kAttackerCapacity << ",\n";
    std::cout << "  \"unit_capacity\": " << kUnitCapacity << ",\n";
    std::cout << "  \"spawn_attackers_per_step\": " << kSpawnAttackersPerStep << ",\n";
    std::cout << "  \"spawn_units_per_step\": " << kSpawnUnitsPerStep << ",\n";
    std::cout << "  \"dt\": " << kDt << ",\n";
    std::cout << "  \"seed\": " << kSeed << ",\n";
    std::cout << "  \"csv_path\": \"" << csv_path << "\",\n";
    std::cout << "  \"entity_count\": " << entity.back() << ",\n";
    std::cout << "  \"attacker_count\": " << attackers.back() << ",\n";
    std::cout << "  \"unit_count\": " << units.back() << ",\n";
    std::cout << "  \"kills\": " << counter_host[5] << ",\n";
    std::cout << "  \"profile_runtime\": " << (profile ? "true" : "false") << ",\n";
    std::cout << "  \"select_team\": 1,\n";
    std::cout << "  \"empty_grid_skip\": " << (skip_empty ? "true" : "false") << ",\n";
    if (profile && !rows.empty()) {
        double spawn_sum = 0.0;
        double target_sum = 0.0;
        double move_sum = 0.0;
        double damage_sum = 0.0;
        double despawn_sum = 0.0;
        double structural_sum = 0.0;
        double total_sum = 0.0;
        for (const StepRow& row : rows) {
            spawn_sum += row.spawn_kernel_s;
            target_sum += row.target_kernel_s;
            move_sum += row.move_kernel_s;
            damage_sum += row.damage_kernel_s;
            despawn_sum += row.despawn_kernel_s;
            structural_sum += row.structural_apply_kernel_s;
            total_sum += row.total_kernel_s;
        }
        const double count = static_cast<double>(rows.size());
        std::cout << "  \"spawn_kernel_s_mean\": " << (spawn_sum / count) << ",\n";
        std::cout << "  \"target_kernel_s_mean\": " << (target_sum / count) << ",\n";
        std::cout << "  \"move_kernel_s_mean\": " << (move_sum / count) << ",\n";
        std::cout << "  \"damage_kernel_s_mean\": " << (damage_sum / count) << ",\n";
        std::cout << "  \"despawn_kernel_s_mean\": " << (despawn_sum / count) << ",\n";
        std::cout << "  \"structural_apply_kernel_s_mean\": " << (structural_sum / count) << ",\n";
        std::cout << "  \"total_kernel_s_mean\": " << (total_sum / count) << ",\n";
    }
    std::cout << "  \"simulation_wall_s\": " << wall_s << ",\n";
    std::cout << "  \"simulation_fps\": " << (wall_s > 0.0 ? sim_time / wall_s : 0.0) << ",\n";
    std::cout << "  \"step_fps\": " << (wall_s > 0.0 ? static_cast<double>(steps) / wall_s : 0.0) << "\n";
    std::cout << "}\n";
    return 0;
}
