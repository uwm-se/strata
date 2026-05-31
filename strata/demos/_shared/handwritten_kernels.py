"""CuPy GPU helpers shared by handwritten demo baselines."""

from __future__ import annotations

import cupy as cp
import numpy as np


def scatter_add(target: cp.ndarray, indices: cp.ndarray, values: cp.ndarray) -> None:
    """Accumulate ``values`` into ``target[indices]`` (device-side atomics)."""
    if indices.ndim == 0 or indices.shape[0] == 0:
        return
    cp.add.at(target, indices, values)


def batched_tower_attack(
    *,
    towers: cp.ndarray,
    candidate_slots: cp.ndarray,
    enemy_pos_view: cp.ndarray,
    tower_cooldown: cp.ndarray,
    tower_target: cp.ndarray,
    enemy_damage: cp.ndarray,
    fire_interval: float,
    apply_damage: bool,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Vectorized tower targeting over a shared compact candidate slot list."""
    tower_count = int(towers.shape[0])
    if tower_count <= 0:
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    tower_cooldown[...] = cp.maximum(tower_cooldown - 1.0, 0.0)

    if int(candidate_slots.size) <= 0:
        tower_target.fill(-1)
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    enemy_pos = enemy_pos_view[candidate_slots]
    tx = towers[:, 0:1]
    ty = towers[:, 1:2]
    range_sq = towers[:, 2:3] * towers[:, 2:3]
    dx = enemy_pos[None, :, 0] - tx
    dy = enemy_pos[None, :, 1] - ty
    d2 = dx * dx + dy * dy
    masked = cp.where(d2 <= range_sq, d2, cp.inf)
    best_local = cp.argmin(masked, axis=1)
    tower_idx = cp.arange(tower_count, dtype=cp.int32)
    best_d2 = masked[tower_idx, best_local]
    valid = cp.isfinite(best_d2)
    target_slots = candidate_slots[best_local]
    tower_target[...] = cp.where(valid, target_slots, -1).astype(cp.int32, copy=False)

    ready = valid & (tower_cooldown <= 0.0)
    fire_towers = cp.flatnonzero(ready).astype(cp.int32, copy=False)
    if int(fire_towers.size) <= 0:
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    fire_targets = target_slots[fire_towers]
    fire_damage = towers[fire_towers, 3]
    if apply_damage:
        scatter_add(enemy_damage, fire_targets, fire_damage)
    tower_cooldown[fire_towers] = cp.float32(fire_interval)
    return fire_towers, fire_targets, fire_damage


def path_index_tower_attack(
    *,
    towers: cp.ndarray,
    tower_path_indices: cp.ndarray,
    path_slot_view: cp.ndarray,
    enemy_pos_view: cp.ndarray,
    enemy_hp_view: cp.ndarray,
    enemy_alive_view: cp.ndarray,
    tower_cooldown: cp.ndarray,
    tower_target: cp.ndarray,
    enemy_damage: cp.ndarray,
    fire_interval: float,
    apply_damage: bool,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """DSL-like path-index targeting: each tower scans only nearby path cells."""
    tower_count = int(towers.shape[0])
    if tower_count <= 0:
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    tower_cooldown[...] = cp.maximum(tower_cooldown - 1.0, 0.0)

    max_cells = int(tower_path_indices.shape[1])
    if max_cells <= 0:
        tower_target.fill(-1)
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    path_idxs = tower_path_indices
    slots = path_slot_view[path_idxs]
    valid_path = path_idxs >= 0
    valid_slot = slots >= 0
    safe_slots = cp.where(valid_slot, slots, 0)
    alive_ok = (
        valid_path
        & valid_slot
        & (enemy_alive_view[safe_slots] != 0)
        & (enemy_hp_view[safe_slots] > 0.0)
    )

    enemy_pos = enemy_pos_view[safe_slots]
    tx = towers[:, 0:1]
    ty = towers[:, 1:2]
    dx = enemy_pos[:, :, 0] - tx
    dy = enemy_pos[:, :, 1] - ty
    d2 = dx * dx + dy * dy
    range_sq = towers[:, 2:3] ** 2
    in_range = alive_ok & (d2 <= range_sq)
    masked = cp.where(in_range, d2, cp.inf)
    best_local = cp.argmin(masked, axis=1)
    tower_idx = cp.arange(tower_count, dtype=cp.int32)
    best_d2 = masked[tower_idx, best_local]
    valid = cp.isfinite(best_d2)
    target_slots = slots[tower_idx, best_local]
    tower_target[...] = cp.where(valid, target_slots, -1).astype(cp.int32, copy=False)

    ready = valid & (tower_cooldown <= 0.0)
    fire_towers = cp.flatnonzero(ready).astype(cp.int32, copy=False)
    if int(fire_towers.size) <= 0:
        empty = cp.empty((0,), dtype=cp.int32)
        return empty, empty, cp.empty((0,), dtype=cp.float32)

    fire_targets = target_slots[fire_towers]
    fire_damage = towers[fire_towers, 3]
    if apply_damage:
        scatter_add(enemy_damage, fire_targets, fire_damage)
    tower_cooldown[fire_towers] = cp.float32(fire_interval)
    return fire_towers, fire_targets, fire_damage


def advance_projectiles(
    *,
    bullet_active: cp.ndarray,
    bullet_pos: cp.ndarray,
    bullet_target: cp.ndarray,
    bullet_damage: cp.ndarray,
    enemy_pos_view: cp.ndarray,
    enemy_alive_view: cp.ndarray,
    enemy_hp_view: cp.ndarray,
    enemy_damage: cp.ndarray,
    bullet_free_stack: cp.ndarray,
    bullet_free_count: int,
    bullet_speed: float,
    bullet_hit_radius: float,
) -> tuple[int, int]:
    """Update in-flight projectiles on device. Returns (new_free_count, bullets_resolved)."""
    active = cp.flatnonzero(bullet_active != 0)
    if int(active.size) <= 0:
        return bullet_free_count, 0

    target_slots = bullet_target[active]
    invalid = (
        (target_slots < 0)
        | (enemy_alive_view[target_slots] == 0)
        | (enemy_hp_view[target_slots] <= 0.0)
    )

    bx = bullet_pos[active, 0]
    by = bullet_pos[active, 1]
    tx = enemy_pos_view[target_slots, 0]
    ty = enemy_pos_view[target_slots, 1]
    dx = tx - bx
    dy = ty - by
    d2 = dx * dx + dy * dy
    speed = cp.float32(bullet_speed)
    hit_r2 = cp.float32(bullet_hit_radius * bullet_hit_radius)
    hit = (~invalid) & ((d2 <= hit_r2) | (d2 <= speed * speed))
    miss = (~invalid) & (~hit)

    hit_bullets = active[hit]
    if int(hit_bullets.size) > 0:
        scatter_add(enemy_damage, target_slots[hit], bullet_damage[hit_bullets])

    to_release = active[invalid | hit]
    resolved = int(to_release.size)
    if resolved > 0:
        bullet_active[to_release] = 0
        bullet_free_stack[bullet_free_count : bullet_free_count + resolved] = to_release
        bullet_free_count += resolved

    miss_bullets = active[miss]
    if int(miss_bullets.size) > 0:
        inv = cp.float32(1.0) / cp.sqrt(d2[miss] + cp.float32(1.0e-6))
        bullet_pos[miss_bullets, 0] = bx[miss] + dx[miss] * inv * speed
        bullet_pos[miss_bullets, 1] = by[miss] + dy[miss] * inv * speed

    return bullet_free_count, resolved


def diffuse_pheromone_grid(
    src: cp.ndarray,
    dst: cp.ndarray,
    *,
    n_left: cp.ndarray,
    n_right: cp.ndarray,
    n_up: cp.ndarray,
    n_down: cp.ndarray,
    diffusion: cp.ndarray | float,
    evaporation: cp.ndarray | float,
) -> None:
    """Edge-clamped 4-neighbor diffusion without temporary padding buffers."""
    flat = src.ravel()
    neighbors = flat[n_left] + flat[n_right] + flat[n_up] + flat[n_down]
    mixed = src * (cp.float32(1.0) - diffusion) + neighbors.reshape(src.shape) * cp.float32(0.25) * diffusion
    dst[...] = mixed * evaporation


def build_grid_neighbor_indices(height: int, width: int) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]:
    """Precompute clamped neighbor flat indices for a 2D grid."""
    y_coords, x_coords = cp.meshgrid(cp.arange(height, dtype=cp.int32), cp.arange(width, dtype=cp.int32), indexing="ij")
    xm = cp.clip(x_coords - 1, 0, width - 1)
    xp = cp.clip(x_coords + 1, 0, width - 1)
    ym = cp.clip(y_coords - 1, 0, height - 1)
    yp = cp.clip(y_coords + 1, 0, height - 1)
    n_left = (y_coords * width + xm).ravel()
    n_right = (y_coords * width + xp).ravel()
    n_up = (ym * width + x_coords).ravel()
    n_down = (yp * width + x_coords).ravel()
    return n_left, n_right, n_up, n_down


_FOUNTAIN_SIMULATE_KERNEL = cp.RawKernel(
    r"""
extern "C" __global__
void fountain_simulate(
    const int* live_slots,
    int n,
    float* pos_x,
    float* pos_y,
    float* vel_x,
    float* vel_y,
    float* age,
    const float* lifetime,
    float gravity,
    float dt,
    float floor_y,
    unsigned char* dead
) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int slot = live_slots[i];
    float vy = vel_y[slot] + gravity * dt;
    float px = pos_x[slot] + vel_x[slot] * dt;
    float py = pos_y[slot] + vel_y[slot] * dt;
    float a = age[slot] + dt;
    vel_y[slot] = vy;
    pos_x[slot] = px;
    pos_y[slot] = py;
    age[slot] = a;
    dead[i] = (a >= lifetime[slot] || py <= floor_y) ? 1 : 0;
}
""",
    "fountain_simulate",
)


def fountain_simulate_live_slots(
    *,
    live_slots: cp.ndarray,
    live_count: int,
    pos_x: cp.ndarray,
    pos_y: cp.ndarray,
    vel_x: cp.ndarray,
    vel_y: cp.ndarray,
    age: cp.ndarray,
    lifetime: cp.ndarray,
    dead_flags: cp.ndarray,
    gravity: float,
    dt: float,
    floor_y: float,
) -> None:
    """Simulate active fountain particles through a single CUDA kernel launch."""
    count = int(live_count)
    if count <= 0:
        return
    block = 256
    grid = (count + block - 1) // block
    _FOUNTAIN_SIMULATE_KERNEL(
        (grid,),
        (block,),
        (
            live_slots,
            count,
            pos_x,
            pos_y,
            vel_x,
            vel_y,
            age,
            lifetime,
            cp.float32(gravity),
            cp.float32(dt),
            cp.float32(floor_y),
            dead_flags,
        ),
    )
