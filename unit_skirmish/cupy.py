"""CuPy unit skirmish.

Archetypes, stored as parallel arrays:
  {Unit, Position, Health, Attack}
  {Unit, Position, Health}

Pipeline:
  spawn -> target -> move -> damage -> despawn

Configuration matches unit_skirmish/strata.py and unit_skirmish/cuda.cu.
Per-step rows are appended in memory and written once after the run.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]

import cupy as cp
import numpy as np


# Shared run configuration. Keep these values identical in strata.py and cuda.cu.
STEPS = 8000
ATTACKER_CAPACITY = 8192
UNIT_CAPACITY = 98304
SPAWN_ATTACKERS_PER_STEP = 32
SPAWN_UNITS_PER_STEP = 64
WORLD_SIZE = 128.0
ATTACKER_SPEED = 1.5
UNIT_SPEED = 0.45
ATTACK_RANGE = 4.0
ATTACK_DAMAGE = 10.0
ATTACK_COOLDOWN = 4
ATTACKER_HP = 100.0
UNIT_HP = 35.0
DT = 0.01
SEED = 13
BLOCK = 256
SPAWNER_CAPACITY = SPAWN_ATTACKERS_PER_STEP + SPAWN_UNITS_PER_STEP
RESERVED_ENTITIES = 1 + SPAWNER_CAPACITY
ENTITY_CAPACITY = RESERVED_ENTITIES + ATTACKER_CAPACITY + UNIT_CAPACITY
# Row-scoped command layout from Strata: capacities in archetype-id order.
CMD_BASE_SPAWNER = 1
CMD_BASE_ATTACKER = CMD_BASE_SPAWNER + SPAWNER_CAPACITY
CMD_BASE_UNIT = CMD_BASE_ATTACKER + ATTACKER_CAPACITY
GLOBAL_CMD_BASE = CMD_BASE_UNIT + UNIT_CAPACITY
REQUESTED_COMMANDS = ATTACKER_CAPACITY + UNIT_CAPACITY
CMD_CAPACITY = GLOBAL_CMD_BASE + max(4096, REQUESTED_COMMANDS)
SPAWN_SCAN_END = CMD_BASE_SPAWNER + SPAWNER_CAPACITY
UNIT_SCAN_END = CMD_BASE_UNIT + UNIT_CAPACITY
# Payload order is the destination archetype's fields, floats then ints.
# Attacker components sort as Attack, Health, Position, Unit.
# Plain units sort as Health, Position, Unit.
MAX_F32_PAYLOAD = 5
MAX_I32_PAYLOAD = 3
ARCH_ATTACKER = 2
ARCH_UNIT = 3
SPAWN_KIND = 1
DESTROY_KIND = 2

CSV_FIELDS = (
    "frame",
    "sim_step_seconds",
    "simulation_time_s",
    "simulation_fps",
    "step_fps",
    "wall_step_s",
    "simulation_step_s",
    "wall_fps",
    "cumulative_wall_time_s",
    "entity_count",
    "attacker_count",
    "unit_count",
    "cpu_rss_bytes",
    "gpu_used_bytes",
    "gpu_free_bytes",
    "gpu_total_bytes",
)

PROFILE_STAGE_NAMES = ("spawn", "target", "move", "damage", "despawn", "structural_apply")
PROFILE_FIELDS = (
    "attacker_live",
    "unit_live",
    "spawner_live",
    *(f"{name}_kernel_s" for name in PROFILE_STAGE_NAMES),
    "total_kernel_s",
    "gpu_pool_used_bytes",
    "gpu_pool_reserved_bytes",
    "metrics_capture_s",
)

KERNELS = r"""
extern "C" __device__ void sk_release(int* free_stack, int* free_count, int idx) {
    int old = atomicAdd(free_count, 1);
    free_stack[old] = idx;
}

extern "C" __device__ int sk_alloc_entity(int* free_ids, int* free_count) {
    int old = atomicSub(free_count, 1);
    if (old <= 0) {
        atomicAdd(free_count, 1);
        return -1;
    }
    return free_ids[old - 1];
}

extern "C" __device__ void sk_release_entity(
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

extern "C" __device__ void sk_remove_attacker(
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

extern "C" __device__ void sk_remove_unit(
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

extern "C" __global__ void sk_clock(int* counters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    counters[0] += 1;
}

extern "C" __global__ void sk_spawn(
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

extern "C" __global__ void sk_flush(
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
    int* cmd_hit_count,
    int clamp_to_live) {
    if (structural_pending[0] == 0) {
        return;
    }
    int scan_lo = scan_start;
    int scan_hi = scan_end;
    if (clamp_to_live != 0) {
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
    for (int cmd = scan_lo + (int)threadIdx.x; cmd < scan_hi; cmd += (int)blockDim.x) {
        if (cmd_kind[cmd] != 0) {
            int hit = atomicAdd(cmd_hit_count, 1);
            if (hit < 1048576) {
                cmd_hits[hit] = cmd;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int hit_n = cmd_hit_count[0];
    if (hit_n > 1048576) {
        hit_n = 1048576;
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

extern "C" __global__ void sk_publish(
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
    int cx = (int)(x / 8.0f);
    int cy = (int)(y / 8.0f);
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx >= 16) cx = 15;
    if (cy >= 16) cy = 15;
    return cy * 16 + cx;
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

extern "C" __global__ void sk_bin(
    const int* u_live,
    const int* u_slot,
    const float* u_x,
    const float* u_y,
    const float* u_hp,
    int* grid_count,
    int* grid_merged,
    int* grid_overflow) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= u_live[0]) {
        return;
    }
    if (u_hp[row] <= 0.0f) {
        return;
    }
    int cell = sk_grid_cell(u_x[row], u_y[row]);
    int n = atomicAdd(grid_count + cell, 1);
    if (n < 4096) {
        grid_merged[cell * 4096 + n] = u_slot[row];
    } else {
        grid_overflow[0] = 1;
    }
}

extern "C" __global__ void sk_select(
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
    const int* grid_overflow) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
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
        return;
    }
    int cx = (int)(x / 8.0f);
    int cy = (int)(y / 8.0f);
    if (cx < 0) cx = 0;
    if (cy < 0) cy = 0;
    if (cx >= 16) cx = 15;
    if (cy >= 16) cy = 15;
    for (int radius = 0; radius < 16; ++radius) {
        for (int oy = -radius; oy <= radius; ++oy) {
            for (int ox = -radius; ox <= radius; ++ox) {
                int ax = ox < 0 ? -ox : ox;
                int ay = oy < 0 ? -oy : oy;
                if (radius > 0 && ax != radius && ay != radius) {
                    continue;
                }
                int gx = cx + ox;
                int gy = cy + oy;
                if (gx < 0 || gy < 0 || gx >= 16 || gy >= 16) {
                    continue;
                }
                int home = gy * 16 + gx;
                int n = grid_count[home];
                if (n > 4096) n = 4096;
                for (int item = 0; item < n; ++item) {
                    sk_consider(grid_merged[home * 4096 + item], x, y, unit_pos, best, best_d2);
                }
            }
        }
        float x0 = (float)(cx - radius) * 8.0f;
        float y0 = (float)(cy - radius) * 8.0f;
        float x1 = (float)(cx + radius + 1) * 8.0f;
        float y1 = (float)(cy + radius + 1) * 8.0f;
        if (x0 < 0.0f) x0 = 0.0f;
        if (y0 < 0.0f) y0 = 0.0f;
        if (x1 > 128.0f) x1 = 128.0f;
        if (y1 > 128.0f) y1 = 128.0f;
        float limit = 1e+30f;
        if (x0 > 0.0f) {
            float left = x - x0;
            if (left < limit) limit = left;
        }
        if (x1 < 128.0f) {
            float right = x1 - x;
            if (right < limit) limit = right;
        }
        if (y0 > 0.0f) {
            float down = y - y0;
            if (down < limit) limit = down;
        }
        if (y1 < 128.0f) {
            float up = y1 - y;
            if (up < limit) limit = up;
        }
        if (best >= 0 && best_d2 < limit * limit) {
            break;
        }
    }
    a_target[row] = best;
}

extern "C" __global__ void sk_move_units(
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

extern "C" __global__ void sk_move_attackers(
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

extern "C" __global__ void sk_attack(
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

extern "C" __global__ void sk_apply_damage(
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

extern "C" __global__ void sk_despawn(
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

extern "C" __global__ void sk_record(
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
"""


def process_rss_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    if os.name != "nt":
        return None

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)
    process = ctypes.windll.kernel32.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
    if not ok:
        return None
    return int(counters.WorkingSetSize)


def memory_sample() -> dict[str, int | None]:
    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    free_bytes = int(free_bytes)
    total_bytes = int(total_bytes)
    used_bytes = total_bytes - free_bytes
    if used_bytes < 0:
        used_bytes = 0
    return {
        "cpu_rss_bytes": process_rss_bytes(),
        "gpu_used_bytes": used_bytes,
        "gpu_free_bytes": free_bytes,
        "gpu_total_bytes": total_bytes,
    }


def blocks(count: int) -> int:
    return (count + BLOCK - 1) // BLOCK


def append_row(rows: list[dict], frame: int, wall_step_s: float, cumulative_wall_s: float, memory: dict) -> None:
    sim_time = frame * DT
    rows.append(
        {
            "frame": frame,
            "sim_step_seconds": DT,
            "simulation_time_s": sim_time,
            "simulation_fps": (sim_time / cumulative_wall_s) if cumulative_wall_s > 0.0 else 0.0,
            "step_fps": (frame / cumulative_wall_s) if cumulative_wall_s > 0.0 else 0.0,
            "wall_step_s": wall_step_s,
            "simulation_step_s": wall_step_s,
            "wall_fps": (1.0 / wall_step_s) if wall_step_s > 0.0 else 0.0,
            "cumulative_wall_time_s": cumulative_wall_s,
            "entity_count": 0,
            "attacker_count": 0,
            "unit_count": 0,
            "cpu_rss_bytes": memory["cpu_rss_bytes"],
            "gpu_used_bytes": memory["gpu_used_bytes"],
            "gpu_free_bytes": memory["gpu_free_bytes"],
            "gpu_total_bytes": memory["gpu_total_bytes"],
        }
    )


def write_csv(path: Path, rows: list[dict], fieldnames=CSV_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def launch(fn, count: int, args) -> None:
    if count <= 0:
        return
    fn((blocks(count),), (BLOCK,), args)


class _GpuSpan:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.recorded = False
        self.start = cp.cuda.Event() if enabled else None
        self.stop = cp.cuda.Event() if enabled else None

    def begin(self) -> None:
        if self.enabled:
            self.recorded = True
            self.start.record()

    def end(self) -> None:
        if self.enabled and self.recorded:
            self.stop.record()

    def seconds(self) -> float:
        if not self.enabled or not self.recorded:
            return 0.0
        self.stop.synchronize()
        return float(cp.cuda.get_elapsed_time(self.start, self.stop)) / 1000.0


def _spawn_flush_needed(step_index: int) -> bool:
    return (
        step_index * SPAWN_ATTACKERS_PER_STEP < ATTACKER_CAPACITY
        or step_index * SPAWN_UNITS_PER_STEP < UNIT_CAPACITY
    )


def _profile_means(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    means = {}
    for name in PROFILE_FIELDS:
        if not str(name).endswith("_s"):
            continue
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        if values:
            means[f"{name}_mean"] = sum(values) / len(values)
    return means


def run(steps: int, csv_path: Path, profile_runtime: bool = False) -> dict:
    module = cp.RawModule(code=KERNELS, options=("--use_fast_math",))
    clock = module.get_function("sk_clock")
    spawn = module.get_function("sk_spawn")
    flush = module.get_function("sk_flush")
    publish = module.get_function("sk_publish")
    bin_units = module.get_function("sk_bin")
    select = module.get_function("sk_select")
    move_units = module.get_function("sk_move_units")
    move_attackers = module.get_function("sk_move_attackers")
    attack = module.get_function("sk_attack")
    apply_damage = module.get_function("sk_apply_damage")
    despawn = module.get_function("sk_despawn")
    record = module.get_function("sk_record")

    params_i = cp.asarray(
        [
            ATTACKER_CAPACITY,
            UNIT_CAPACITY,
            SPAWN_ATTACKERS_PER_STEP,
            SPAWN_UNITS_PER_STEP,
            ATTACKER_CAPACITY,
            UNIT_CAPACITY,
            SEED,
            SEED + 1000,
            ATTACK_COOLDOWN,
        ],
        dtype=cp.int32,
    )
    params_f = cp.asarray(
        [WORLD_SIZE, ATTACKER_SPEED, UNIT_SPEED, ATTACK_RANGE, ATTACK_DAMAGE, ATTACKER_HP, UNIT_HP, DT],
        dtype=cp.float32,
    )
    counters = cp.zeros((6,), dtype=cp.int32)
    sp_kind_host = np.zeros((SPAWNER_CAPACITY,), dtype=np.int32)
    sp_index_host = np.zeros((SPAWNER_CAPACITY,), dtype=np.int32)
    sp_kind_host[:SPAWN_ATTACKERS_PER_STEP] = 1
    sp_index_host[:SPAWN_ATTACKERS_PER_STEP] = np.arange(SPAWN_ATTACKERS_PER_STEP, dtype=np.int32)
    sp_kind_host[SPAWN_ATTACKERS_PER_STEP:] = 2
    sp_index_host[SPAWN_ATTACKERS_PER_STEP:] = np.arange(SPAWN_UNITS_PER_STEP, dtype=np.int32)
    sp_kind = cp.asarray(sp_kind_host)
    sp_index = cp.asarray(sp_index_host)
    a_live = cp.zeros((1,), dtype=cp.int32)
    a_eids = cp.full((ATTACKER_CAPACITY,), -1, dtype=cp.int32)
    a_slot = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.int32)
    a_x = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.float32)
    a_y = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.float32)
    a_hp = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.float32)
    a_target = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.int32)
    a_cooldown = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.int32)
    a_damage = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.float32)
    a_reach = cp.zeros((ATTACKER_CAPACITY,), dtype=cp.float32)
    u_live = cp.zeros((1,), dtype=cp.int32)
    u_eids = cp.full((UNIT_CAPACITY,), -1, dtype=cp.int32)
    u_slot = cp.zeros((UNIT_CAPACITY,), dtype=cp.int32)
    u_x = cp.zeros((UNIT_CAPACITY,), dtype=cp.float32)
    u_y = cp.zeros((UNIT_CAPACITY,), dtype=cp.float32)
    u_hp = cp.zeros((UNIT_CAPACITY,), dtype=cp.float32)
    unit_pos = cp.zeros((UNIT_CAPACITY * 2,), dtype=cp.float32)
    unit_hp = cp.zeros((UNIT_CAPACITY,), dtype=cp.float32)
    unit_alive = cp.zeros((UNIT_CAPACITY,), dtype=cp.int32)
    unit_damage = cp.zeros((UNIT_CAPACITY,), dtype=cp.float32)
    unit_free = cp.zeros((UNIT_CAPACITY,), dtype=cp.int32)
    unit_free_count = cp.asarray([0], dtype=cp.int32)
    free_ids = cp.asarray(np.arange(ENTITY_CAPACITY - 1, -1, -1, dtype=np.int32))
    free_count = cp.asarray([ENTITY_CAPACITY - RESERVED_ENTITIES], dtype=cp.int32)
    entity_alive = cp.zeros((ENTITY_CAPACITY,), dtype=cp.uint8)
    entity_arch = cp.full((ENTITY_CAPACITY,), -1, dtype=cp.int32)
    entity_row = cp.full((ENTITY_CAPACITY,), -1, dtype=cp.int32)
    entity_alive[:RESERVED_ENTITIES] = 1
    trace_entity = cp.zeros((steps,), dtype=cp.int32)
    trace_attackers = cp.zeros((steps,), dtype=cp.int32)
    trace_units = cp.zeros((steps,), dtype=cp.int32)
    cmd_kind = cp.zeros((CMD_CAPACITY,), dtype=cp.int32)
    cmd_entity = cp.full((CMD_CAPACITY,), -1, dtype=cp.int32)
    cmd_dst = cp.full((CMD_CAPACITY,), -1, dtype=cp.int32)
    cmd_f32 = cp.zeros((CMD_CAPACITY * MAX_F32_PAYLOAD,), dtype=cp.float32)
    cmd_i32 = cp.zeros((CMD_CAPACITY * MAX_I32_PAYLOAD,), dtype=cp.int32)
    structural_pending = cp.zeros((1,), dtype=cp.int32)
    cmd_hits = cp.zeros((CMD_CAPACITY,), dtype=cp.int32)
    cmd_hit_count = cp.zeros((1,), dtype=cp.int32)
    grid_count = cp.zeros((256,), dtype=cp.int32)
    grid_merged = cp.zeros((256 * 4096,), dtype=cp.int32)
    grid_overflow = cp.zeros((1,), dtype=cp.int32)
    clamp_spawn = np.int32(0)
    clamp_despawn = np.int32(1)

    one = (1,)
    block = (BLOCK,)
    world = np.float32(WORLD_SIZE)
    attacker_speed = np.float32(ATTACKER_SPEED)
    unit_speed = np.float32(UNIT_SPEED)
    cooldown = np.int32(ATTACK_COOLDOWN)
    unit_n = np.int32(UNIT_CAPACITY)
    step_n = np.int32(steps)
    spawner_n = np.int32(SPAWNER_CAPACITY)
    cmd_base_spawner = np.int32(CMD_BASE_SPAWNER)
    cmd_base_unit = np.int32(CMD_BASE_UNIT)
    spawn_scan_end = np.int32(SPAWN_SCAN_END)
    unit_scan_end = np.int32(UNIT_SCAN_END)
    attacker_cap = np.int32(ATTACKER_CAPACITY)
    unit_cap = np.int32(UNIT_CAPACITY)
    max_f32 = np.int32(MAX_F32_PAYLOAD)
    max_i32 = np.int32(MAX_I32_PAYLOAD)
    arch_attacker = np.int32(ARCH_ATTACKER)
    arch_unit = np.int32(ARCH_UNIT)
    spawn_kind = np.int32(SPAWN_KIND)
    destroy_kind = np.int32(DESTROY_KIND)

    rows: list[dict] = []
    cumulative = 0.0
    span_count = steps if profile_runtime else 1
    spawn_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    flush_spawn_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    target_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    move_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    damage_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    despawn_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    flush_despawn_spans = [_GpuSpan(profile_runtime) for _ in range(span_count)]
    started = time.perf_counter()
    for frame in range(1, steps + 1):
        span_index = frame - 1 if profile_runtime else 0
        spawn_span = spawn_spans[span_index]
        flush_spawn_span = flush_spawn_spans[span_index]
        target_span = target_spans[span_index]
        move_span = move_spans[span_index]
        damage_span = damage_spans[span_index]
        despawn_span = despawn_spans[span_index]
        flush_despawn_span = flush_despawn_spans[span_index]
        step_started = time.perf_counter()
        spawn_span.begin()
        structural_pending.fill(0)
        clock(one, (1,), (counters,))
        launch(
            spawn,
            SPAWNER_CAPACITY,
            (
                counters,
                params_i,
                params_f,
                sp_kind,
                sp_index,
                spawner_n,
                cmd_kind,
                cmd_entity,
                cmd_dst,
                cmd_f32,
                cmd_i32,
                structural_pending,
                cmd_base_spawner,
                max_f32,
                max_i32,
                arch_attacker,
                arch_unit,
                spawn_kind,
            ),
        )
        spawn_span.end()
        if _spawn_flush_needed(frame - 1):
            flush_spawn_span.begin()
            flush(
            one,
            (BLOCK,),
            (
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
                cmd_base_spawner,
                spawn_scan_end,
                attacker_cap,
                unit_cap,
                max_f32,
                max_i32,
                arch_attacker,
                arch_unit,
                spawn_kind,
                destroy_kind,
                cmd_hits,
                cmd_hit_count,
                clamp_spawn,
            ),
        )
        flush_spawn_span.end()
        target_span.begin()
        launch(
            publish,
            UNIT_CAPACITY,
            (u_live, u_slot, u_x, u_y, u_hp, unit_pos, unit_hp, unit_alive, unit_damage),
        )
        grid_count.fill(0)
        grid_overflow.fill(0)
        launch(
            bin_units,
            UNIT_CAPACITY,
            (u_live, u_slot, u_x, u_y, u_hp, grid_count, grid_merged, grid_overflow),
        )
        launch(
            select,
            ATTACKER_CAPACITY,
            (
                a_live,
                a_x,
                a_y,
                a_target,
                unit_alive,
                unit_pos,
                unit_hp,
                unit_n,
                grid_count,
                grid_merged,
                grid_overflow,
            ),
        )
        target_span.end()
        move_span.begin()
        launch(move_units, UNIT_CAPACITY, (u_live, u_slot, u_x, u_y, unit_pos, world, unit_speed))
        launch(
            move_attackers,
            ATTACKER_CAPACITY,
            (a_live, a_x, a_y, a_target, unit_alive, unit_pos, attacker_speed),
        )
        move_span.end()
        damage_span.begin()
        launch(
            attack,
            ATTACKER_CAPACITY,
            (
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
                cooldown,
            ),
        )
        launch(apply_damage, UNIT_CAPACITY, (u_live, u_slot, u_hp, unit_hp, unit_damage))
        damage_span.end()
        despawn_span.begin()
        launch(
            despawn,
            UNIT_CAPACITY,
            (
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
                cmd_base_unit,
                destroy_kind,
            ),
        )
        record(one, (1,), (counters, trace_entity, trace_attackers, trace_units, step_n))
        despawn_span.end()
        cp.cuda.runtime.deviceSynchronize()
        if int(structural_pending.get()[0]) != 0:
            flush_despawn_span.begin()
            flush(
                one,
                (BLOCK,),
                (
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
                    cmd_base_unit,
                    unit_scan_end,
                    attacker_cap,
                    unit_cap,
                    max_f32,
                    max_i32,
                    arch_attacker,
                    arch_unit,
                    spawn_kind,
                    destroy_kind,
                    cmd_hits,
                    cmd_hit_count,
                    clamp_despawn,
                ),
            )
            flush_despawn_span.end()
            cp.cuda.runtime.deviceSynchronize()
        wall_step_s = time.perf_counter() - step_started
        cumulative += wall_step_s
        append_row(rows, frame, wall_step_s, cumulative, memory_sample())
        if profile_runtime:
            pool = cp.get_default_memory_pool()
            rows[-1]["gpu_pool_used_bytes"] = int(pool.used_bytes())
            rows[-1]["gpu_pool_reserved_bytes"] = int(pool.total_bytes())
            rows[-1]["metrics_capture_s"] = 0.0
    wall_s = time.perf_counter() - started

    entity = trace_entity.get()
    attackers = trace_attackers.get()
    units = trace_units.get()
    counter_host = counters.get()
    for index, row in enumerate(rows):
        row["entity_count"] = int(entity[index])
        row["attacker_count"] = int(attackers[index])
        row["unit_count"] = int(units[index])
    if profile_runtime:
        capture_started = time.perf_counter()
        for index, row in enumerate(rows):
            spawn_s = spawn_spans[index].seconds()
            target_s = target_spans[index].seconds()
            move_s = move_spans[index].seconds()
            damage_s = damage_spans[index].seconds()
            despawn_s = despawn_spans[index].seconds()
            structural_s = flush_spawn_spans[index].seconds() + flush_despawn_spans[index].seconds()
            row.update(
                {
                    "attacker_live": int(attackers[index]),
                    "unit_live": int(units[index]),
                    "spawner_live": SPAWNER_CAPACITY,
                    "spawn_kernel_s": spawn_s,
                    "target_kernel_s": target_s,
                    "move_kernel_s": move_s,
                    "damage_kernel_s": damage_s,
                    "despawn_kernel_s": despawn_s,
                    "structural_apply_kernel_s": structural_s,
                    "total_kernel_s": spawn_s + target_s + move_s + damage_s + despawn_s + structural_s,
                    "metrics_capture_s": 0.0,
                }
            )
        if rows:
            rows[-1]["metrics_capture_s"] = time.perf_counter() - capture_started
    write_csv(csv_path, rows, CSV_FIELDS + PROFILE_FIELDS if profile_runtime else CSV_FIELDS)
    report = {
        "implementation": "cupy",
        "profile_runtime": profile_runtime,
        "steps": steps,
        "attacker_capacity": ATTACKER_CAPACITY,
        "unit_capacity": UNIT_CAPACITY,
        "spawn_attackers_per_step": SPAWN_ATTACKERS_PER_STEP,
        "spawn_units_per_step": SPAWN_UNITS_PER_STEP,
        "dt": DT,
        "seed": SEED,
        "csv_path": str(csv_path),
        "entity_count": int(entity[-1]) if steps else 0,
        "attacker_count": int(attackers[-1]) if steps else 0,
        "unit_count": int(units[-1]) if steps else 0,
        "kills": int(counter_host[5]),
        "simulation_wall_s": wall_s,
        "simulation_fps": (steps * DT / wall_s) if wall_s > 0.0 else 0.0,
        "step_fps": (steps / wall_s) if wall_s > 0.0 else 0.0,
    }
    if profile_runtime:
        report.update(_profile_means(rows))
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="CuPy unit skirmish benchmark.")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent / "results" / "cupy.csv")
    parser.add_argument(
        "--profile-runtime",
        action="store_true",
        help="Log GPU live counts, pool memory, and per-stage kernel time. Off by default.",
    )
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("steps must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    print(json.dumps(run(args.steps, args.csv, profile_runtime=args.profile_runtime), indent=2))


if __name__ == "__main__":
    main()
