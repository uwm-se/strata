import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

# Allow the demo to be run directly via `python strata/demos/tower_defense_min.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.eval_defaults import GPU_STRUCTURAL_ALLOCATION
from strata import (
    ENTITY_ROWS,
    Simulation,
    atomic_add,
    buffer,
    claim_slot,
    alloc_list_slot,
    component,
    destroy_entity,
    exact,
    f32,
    i32,
    release_slot,
    spawn_entity,
    sqrt,
    system,
)


MAP_FILE = Path(__file__).with_name("map.txt")
SIM_STEPS = 8000
ENEMY_CAPACITY = 100000
TOTAL_ENEMIES = 150000
ENEMY_HP = 100.0
ENEMY_SPEED = 0.7  # world units per simulation step
SPAWN_INTERVAL = 0.005  # frames between enemy spawns; fractional values are allowed
SIM_STEP_SECONDS = 0.01  # simulated seconds advanced by one simulation step (1 ms)
FIRE_INTERVAL = 0.01  # seconds between tower shots (smaller = faster)
# Backward-compatible aliases used by older scripts/CLI names.
SPAWN_INTERVAL_FRAMES = SPAWN_INTERVAL
FIRE_INTERVAL_FRAMES = FIRE_INTERVAL
GOAL_ESCAPE_LIMIT = 1
TOWER_RANGE = 5
TOWER_DAMAGE = 1.0
BULLET_SPEED = 1.0  # world units per simulation step
BULLET_HIT_RADIUS = 0.1
BULLET_CAPACITY = 8192
DEFAULT_CELL_SIZE = 18

@component
class EnemyPosition:
    x: f32
    y: f32


@component
class EnemyHealth:
    hp: f32


@component
class EnemyPath:
    idx: i32


@component
class EnemySlot:
    value: i32


@component
class SpawnController:
    carry: f32


@component
class TdControl:
    idx: i32


@component
class TdPathIndex:
    idx: i32


@component
class Tower:
    idx: i32
    x: f32
    y: f32
    range: f32
    damage: f32
    cooldown: f32
    target_slot: i32


@component
class Bullet:
    x: f32
    y: f32
    damage: f32
    target: i32


@component
class TdTowerIndex:
    idx: i32


@component
class TdBulletIndex:
    idx: i32


ENEMY_SIGNATURE = tuple(sorted((EnemyPosition, EnemyHealth, EnemyPath, EnemySlot), key=lambda c: c.__name__))
SPAWNER_SIGNATURE = tuple(sorted((SpawnController,), key=lambda c: c.__name__))
TD_CONTROL_SIGNATURE = tuple(sorted((TdControl,), key=lambda c: c.__name__))
TD_PATH_INDEX_SIGNATURE = tuple(sorted((TdPathIndex,), key=lambda c: c.__name__))
TOWER_SIGNATURE = tuple(sorted((Tower,), key=lambda c: c.__name__))
BULLET_SIGNATURE = tuple(sorted((Bullet,), key=lambda c: c.__name__))
TD_TOWER_INDEX_SIGNATURE = tuple(sorted((TdTowerIndex,), key=lambda c: c.__name__))
TD_BULLET_INDEX_SIGNATURE = tuple(sorted((TdBulletIndex,), key=lambda c: c.__name__))

TdPathPoints = buffer("td_path_points", f32, ndim=2)
TdTowers = buffer("td_towers", f32, ndim=2)
TdEnemyPosView = buffer("td_enemy_pos_view", f32, ndim=2)
TdEnemyHpView = buffer("td_enemy_hp_view", f32)
TdEnemyAliveView = buffer("td_enemy_alive_view", i32)
TdEnemyDamage = buffer("td_enemy_damage", f32)
TdPathSlotView = buffer("td_path_slot_view", i32)
TdTowerCooldown = buffer("td_tower_cooldown", f32)
TdTowerTarget = buffer("td_tower_target", i32)
TdTowerPathIndices = buffer("td_tower_path_indices", i32, ndim=2)
TdTowerPathCounts = buffer("td_tower_path_counts", i32)
TdCounters = buffer("td_counters", i32)
TdParamsI = buffer("td_params_i", i32)
TdParamsF = buffer("td_params_f", f32)
TdFreeStack = buffer("td_free_stack", i32)
TdFreeCount = buffer("td_free_count", i32)
TdActiveSlots = buffer("td_active_slots", i32)
TdActiveCount = buffer("td_active_count", i32)
TdTraceAlive = buffer("td_trace_alive", i32)
TdTraceSpawned = buffer("td_trace_spawned", i32)
TdTraceKilled = buffer("td_trace_killed", i32)
TdTraceEscaped = buffer("td_trace_escaped", i32)
TdTraceGameOver = buffer("td_trace_game_over", i32)
TdTraceBulletsSpawned = buffer("td_trace_bullets_spawned", i32)
TdBulletPos = buffer("td_bullet_pos", f32, ndim=2)
TdBulletDamage = buffer("td_bullet_damage", f32)
TdBulletTarget = buffer("td_bullet_target", i32)
TdBulletActive = buffer("td_bullet_active", i32)
TdBulletFreeStack = buffer("td_bullet_free_stack", i32)
TdBulletFreeCount = buffer("td_bullet_free_count", i32)


@system(group="spawn", domain=ENTITY_ROWS, query=exact(SpawnController))
def td_spawn(
    controller: SpawnController,
    path_points: TdPathPoints,
    counters: TdCounters,
    params_i: TdParamsI,
    params_f: TdParamsF,
    free_stack: TdFreeStack,
    free_count: TdFreeCount,
):
    counters[0] += 1
    if counters[5] != 0:
        return
    if params_f[2] <= 0.0:
        return
    if counters[1] >= params_i[1]:
        return

    # params_f[2] = spawn interval in frames; match SimDSL's frame-based spawn cadence.
    controller.carry += 1.0
    spawn_budget = int(controller.carry / params_f[2])
    if spawn_budget > 0 and float(spawn_budget) > controller.carry / params_f[2]:
        spawn_budget -= 1
    if spawn_budget <= 0:
        return

    remaining = params_i[1] - counters[1]
    if spawn_budget > remaining:
        spawn_budget = remaining

    for _spawn_idx in range(spawn_budget):
        slot = claim_slot(free_stack, free_count)
        if slot < 0:
            return
        spawn_entity(
            EnemyPosition(x=path_points[0, 0], y=path_points[0, 1]),
            EnemyHealth(hp=params_f[0]),
            EnemyPath(idx=1),
            EnemySlot(value=slot),
        )
        counters[1] += 1
        counters[6] += 1

    controller.carry -= float(spawn_budget) * params_f[2]


@system(group="move", domain=ENTITY_ROWS, query=exact(EnemyPosition, EnemyHealth, EnemyPath, EnemySlot))
def td_move(
    pos: EnemyPosition,
    health: EnemyHealth,
    path: EnemyPath,
    slot: EnemySlot,
    path_points: TdPathPoints,
    counters: TdCounters,
    params_i: TdParamsI,
    params_f: TdParamsF,
    free_stack: TdFreeStack,
    free_count: TdFreeCount,
):
    if counters[5] != 0:
        return
    if health.hp <= 0.0:
        return

    idx = path.idx
    if idx < 0 or idx >= len(path_points):
        return

    tx = path_points[idx, 0]
    ty = path_points[idx, 1]
    dx = tx - pos.x
    dy = ty - pos.y
    d2 = dx * dx + dy * dy
    speed = params_f[1]

    if d2 <= speed * speed:
        pos.x = tx
        pos.y = ty
        path.idx = idx + 1
        if path.idx >= len(path_points):
            atomic_add(counters, 6, -1)
            atomic_add(counters, 3, 1)
            if counters[3] >= params_i[3]:
                counters[5] = 1
            release_slot(free_stack, free_count, slot.value)
            destroy_entity()
        return

    inv = 1.0 / sqrt(d2 + 1.0e-6)
    pos.x += dx * inv * speed
    pos.y += dy * inv * speed


@system(group="move", domain=ENTITY_ROWS, query=exact(TdControl))
def td_check_goal(
    _control: TdControl,
    counters: TdCounters,
    params_i: TdParamsI,
    trace_alive: TdTraceAlive,
    trace_spawned: TdTraceSpawned,
    trace_killed: TdTraceKilled,
    trace_escaped: TdTraceEscaped,
    trace_game_over: TdTraceGameOver,
    trace_bullets_spawned: TdTraceBulletsSpawned,
):
    if counters[3] >= params_i[3]:
        counters[5] = 1
    idx = counters[0] - 1
    if idx < 0:
        return
    if idx >= len(trace_alive):
        return
    trace_alive[idx] = counters[6]
    trace_spawned[idx] = counters[1]
    trace_killed[idx] = counters[2]
    trace_escaped[idx] = counters[3]
    trace_bullets_spawned[idx] = counters[4]
    trace_game_over[idx] = counters[5]


@system(group="prepare_attack", domain=ENTITY_ROWS, query=exact(TdControl))
def td_clear_enemy_view(
    _control: TdControl,
    active_count: TdActiveCount,
):
    active_count[0] = 0


@system(group="prepare_attack", domain=ENTITY_ROWS, query=exact(TdPathIndex))
def td_clear_path_slot_view(path_index: TdPathIndex, path_slot_view: TdPathSlotView):
    path_slot_view[path_index.idx] = -1


@system(group="prepare_attack", domain=ENTITY_ROWS, query=exact(EnemyPosition, EnemyHealth, EnemyPath, EnemySlot))
def td_sync_enemy_view(
    pos: EnemyPosition,
    health: EnemyHealth,
    path: EnemyPath,
    slot: EnemySlot,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    path_slot_view: TdPathSlotView,
    active_slots: TdActiveSlots,
    active_count: TdActiveCount,
):
    slot_idx = slot.value
    enemy_pos_view[slot_idx, 0] = pos.x
    enemy_pos_view[slot_idx, 1] = pos.y
    enemy_hp_view[slot_idx] = health.hp
    enemy_alive_view[slot_idx] = 1
    enemy_damage[slot_idx] = 0.0
    if path.idx >= 0 and path.idx < len(path_slot_view):
        path_slot_view[path.idx] = slot_idx
    list_idx = alloc_list_slot(active_count)
    active_slots[list_idx] = slot_idx


@system(group="attack", domain=ENTITY_ROWS, query=exact(TdTowerIndex))
def td_attack_buffer(
    tower_index: TdTowerIndex,
    towers: TdTowers,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    tower_cooldown: TdTowerCooldown,
    tower_target: TdTowerTarget,
    active_slots: TdActiveSlots,
    active_count: TdActiveCount,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower_index.idx
    if counters[5] != 0:
        return
    if t_idx >= len(towers):
        return

    if tower_cooldown[t_idx] > 0.0:
        tower_cooldown[t_idx] -= 1.0
        if tower_cooldown[t_idx] < 0.0:
            tower_cooldown[t_idx] = 0.0

    rr = towers[t_idx, 2] * towers[t_idx, 2]
    best_d2 = 1.0e30
    best_j = -1
    for active_idx in range(active_count[0]):
        slot = active_slots[active_idx]
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - towers[t_idx, 0]
        dy = enemy_pos_view[slot, 1] - towers[t_idx, 1]
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    if best_j >= 0 and tower_cooldown[t_idx] <= 0.0:
        atomic_add(enemy_damage, best_j, towers[t_idx, 3])
        tower_target[t_idx] = best_j
        tower_cooldown[t_idx] = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(TdTowerIndex))
def td_attack_path_index_buffer(
    tower_index: TdTowerIndex,
    towers: TdTowers,
    tower_path_indices: TdTowerPathIndices,
    tower_path_counts: TdTowerPathCounts,
    path_slot_view: TdPathSlotView,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    tower_cooldown: TdTowerCooldown,
    tower_target: TdTowerTarget,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower_index.idx
    if counters[5] != 0:
        return
    if t_idx >= len(towers):
        return

    if tower_cooldown[t_idx] > 0.0:
        tower_cooldown[t_idx] -= 1.0
        if tower_cooldown[t_idx] < 0.0:
            tower_cooldown[t_idx] = 0.0

    rr = towers[t_idx, 2] * towers[t_idx, 2]
    best_d2 = 1.0e30
    best_j = -1
    for path_slot_idx in range(tower_path_counts[t_idx]):
        path_idx = tower_path_indices[t_idx, path_slot_idx]
        slot = path_slot_view[path_idx]
        if slot < 0:
            continue
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - towers[t_idx, 0]
        dy = enemy_pos_view[slot, 1] - towers[t_idx, 1]
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    if best_j >= 0 and tower_cooldown[t_idx] <= 0.0:
        atomic_add(enemy_damage, best_j, towers[t_idx, 3])
        tower_target[t_idx] = best_j
        tower_cooldown[t_idx] = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(TdTowerIndex))
def td_attack_path_index_buffer_spawn_bullets(
    tower_index: TdTowerIndex,
    towers: TdTowers,
    tower_path_indices: TdTowerPathIndices,
    tower_path_counts: TdTowerPathCounts,
    path_slot_view: TdPathSlotView,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    tower_cooldown: TdTowerCooldown,
    tower_target: TdTowerTarget,
    bullet_pos: TdBulletPos,
    bullet_damage: TdBulletDamage,
    bullet_target: TdBulletTarget,
    bullet_active: TdBulletActive,
    bullet_free_stack: TdBulletFreeStack,
    bullet_free_count: TdBulletFreeCount,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower_index.idx
    if counters[5] != 0:
        return
    if t_idx >= len(towers):
        return

    if tower_cooldown[t_idx] > 0.0:
        tower_cooldown[t_idx] -= 1.0
        if tower_cooldown[t_idx] < 0.0:
            tower_cooldown[t_idx] = 0.0

    rr = towers[t_idx, 2] * towers[t_idx, 2]
    best_d2 = 1.0e30
    best_j = -1
    for path_slot_idx in range(tower_path_counts[t_idx]):
        path_idx = tower_path_indices[t_idx, path_slot_idx]
        slot = path_slot_view[path_idx]
        if slot < 0:
            continue
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - towers[t_idx, 0]
        dy = enemy_pos_view[slot, 1] - towers[t_idx, 1]
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    if best_j >= 0 and tower_cooldown[t_idx] <= 0.0:
        bullet_idx = claim_slot(bullet_free_stack, bullet_free_count)
        if bullet_idx >= 0:
            bullet_pos[bullet_idx, 0] = towers[t_idx, 0]
            bullet_pos[bullet_idx, 1] = towers[t_idx, 1]
            bullet_damage[bullet_idx] = towers[t_idx, 3]
            bullet_target[bullet_idx] = best_j
            bullet_active[bullet_idx] = 1
            counters[4] += 1
            tower_target[t_idx] = best_j
            tower_cooldown[t_idx] = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(TdTowerIndex))
def td_attack_buffer_spawn_bullets(
    tower_index: TdTowerIndex,
    towers: TdTowers,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    tower_cooldown: TdTowerCooldown,
    tower_target: TdTowerTarget,
    active_slots: TdActiveSlots,
    active_count: TdActiveCount,
    bullet_pos: TdBulletPos,
    bullet_damage: TdBulletDamage,
    bullet_target: TdBulletTarget,
    bullet_active: TdBulletActive,
    bullet_free_stack: TdBulletFreeStack,
    bullet_free_count: TdBulletFreeCount,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower_index.idx
    if counters[5] != 0:
        return
    if t_idx >= len(towers):
        return

    if tower_cooldown[t_idx] > 0.0:
        tower_cooldown[t_idx] -= 1.0
        if tower_cooldown[t_idx] < 0.0:
            tower_cooldown[t_idx] = 0.0

    rr = towers[t_idx, 2] * towers[t_idx, 2]
    best_d2 = 1.0e30
    best_j = -1
    for active_idx in range(active_count[0]):
        slot = active_slots[active_idx]
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - towers[t_idx, 0]
        dy = enemy_pos_view[slot, 1] - towers[t_idx, 1]
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    if best_j >= 0 and tower_cooldown[t_idx] <= 0.0:
        bullet_idx = claim_slot(bullet_free_stack, bullet_free_count)
        if bullet_idx >= 0:
            bullet_pos[bullet_idx, 0] = towers[t_idx, 0]
            bullet_pos[bullet_idx, 1] = towers[t_idx, 1]
            bullet_damage[bullet_idx] = towers[t_idx, 3]
            bullet_target[bullet_idx] = best_j
            bullet_active[bullet_idx] = 1
            counters[4] += 1
            tower_target[t_idx] = best_j
            tower_cooldown[t_idx] = params_f[3]


@system(group="projectiles", domain=ENTITY_ROWS, query=exact(TdBulletIndex))
def td_move_bullets_buffer(
    bullet_index: TdBulletIndex,
    bullet_pos: TdBulletPos,
    bullet_damage: TdBulletDamage,
    bullet_target: TdBulletTarget,
    bullet_active: TdBulletActive,
    bullet_free_stack: TdBulletFreeStack,
    bullet_free_count: TdBulletFreeCount,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    counters: TdCounters,
    params_f: TdParamsF,
):
    bullet_idx = bullet_index.idx
    if counters[5] != 0:
        return
    if bullet_idx >= len(bullet_active):
        return
    if bullet_active[bullet_idx] == 0:
        return

    target_slot = bullet_target[bullet_idx]
    if target_slot < 0 or enemy_alive_view[target_slot] == 0 or enemy_hp_view[target_slot] <= 0.0:
        bullet_active[bullet_idx] = 0
        release_slot(bullet_free_stack, bullet_free_count, bullet_idx)
        return

    tx = enemy_pos_view[target_slot, 0]
    ty = enemy_pos_view[target_slot, 1]
    dx = tx - bullet_pos[bullet_idx, 0]
    dy = ty - bullet_pos[bullet_idx, 1]
    d2 = dx * dx + dy * dy
    hit_radius = params_f[6]
    speed = params_f[5]

    if d2 <= hit_radius * hit_radius:
        atomic_add(enemy_damage, target_slot, bullet_damage[bullet_idx])
        bullet_active[bullet_idx] = 0
        release_slot(bullet_free_stack, bullet_free_count, bullet_idx)
        return

    if d2 <= speed * speed:
        bullet_pos[bullet_idx, 0] = tx
        bullet_pos[bullet_idx, 1] = ty
        atomic_add(enemy_damage, target_slot, bullet_damage[bullet_idx])
        bullet_active[bullet_idx] = 0
        release_slot(bullet_free_stack, bullet_free_count, bullet_idx)
        return

    inv = 1.0 / sqrt(d2 + 1.0e-6)
    bullet_pos[bullet_idx, 0] += dx * inv * speed
    bullet_pos[bullet_idx, 1] += dy * inv * speed


@system(group="attack", domain=ENTITY_ROWS, query=exact(Tower))
def td_attack(
    tower: Tower,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    tower_target: TdTowerTarget,
    active_slots: TdActiveSlots,
    active_count: TdActiveCount,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower.idx
    if counters[5] != 0:
        return
    if t_idx >= len(tower_target):
        return

    if tower.cooldown > 0.0:
        tower.cooldown -= 1.0
        if tower.cooldown < 0.0:
            tower.cooldown = 0.0

    rr = tower.range * tower.range
    best_d2 = 1.0e30
    best_j = -1
    for active_idx in range(active_count[0]):
        slot = active_slots[active_idx]
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - tower.x
        dy = enemy_pos_view[slot, 1] - tower.y
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    tower.target_slot = -1
    if best_j >= 0 and tower.cooldown <= 0.0:
        atomic_add(enemy_damage, best_j, tower.damage)
        tower_target[t_idx] = best_j
        tower.target_slot = best_j
        tower.cooldown = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(Tower))
def td_attack_path_index(
    tower: Tower,
    tower_path_indices: TdTowerPathIndices,
    tower_path_counts: TdTowerPathCounts,
    path_slot_view: TdPathSlotView,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    tower_target: TdTowerTarget,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower.idx
    if counters[5] != 0:
        return
    if t_idx >= len(tower_target):
        return

    if tower.cooldown > 0.0:
        tower.cooldown -= 1.0
        if tower.cooldown < 0.0:
            tower.cooldown = 0.0

    rr = tower.range * tower.range
    best_d2 = 1.0e30
    best_j = -1
    for path_slot_idx in range(tower_path_counts[t_idx]):
        path_idx = tower_path_indices[t_idx, path_slot_idx]
        slot = path_slot_view[path_idx]
        if slot < 0:
            continue
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - tower.x
        dy = enemy_pos_view[slot, 1] - tower.y
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    tower.target_slot = -1
    if best_j >= 0 and tower.cooldown <= 0.0:
        atomic_add(enemy_damage, best_j, tower.damage)
        tower_target[t_idx] = best_j
        tower.target_slot = best_j
        tower.cooldown = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(Tower))
def td_attack_spawn_bullets(
    tower: Tower,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    tower_target: TdTowerTarget,
    active_slots: TdActiveSlots,
    active_count: TdActiveCount,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower.idx
    if counters[5] != 0:
        return
    if t_idx >= len(tower_target):
        return

    if tower.cooldown > 0.0:
        tower.cooldown -= 1.0
        if tower.cooldown < 0.0:
            tower.cooldown = 0.0

    rr = tower.range * tower.range
    best_d2 = 1.0e30
    best_j = -1
    for active_idx in range(active_count[0]):
        slot = active_slots[active_idx]
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - tower.x
        dy = enemy_pos_view[slot, 1] - tower.y
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    tower.target_slot = -1
    if best_j >= 0 and tower.cooldown <= 0.0:
        spawn_entity(Bullet(x=tower.x, y=tower.y, damage=tower.damage, target=best_j))
        counters[4] += 1
        tower_target[t_idx] = best_j
        tower.target_slot = best_j
        tower.cooldown = params_f[3]


@system(group="attack", domain=ENTITY_ROWS, query=exact(Tower))
def td_attack_path_index_spawn_bullets(
    tower: Tower,
    tower_path_indices: TdTowerPathIndices,
    tower_path_counts: TdTowerPathCounts,
    path_slot_view: TdPathSlotView,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    tower_target: TdTowerTarget,
    counters: TdCounters,
    params_f: TdParamsF,
):
    t_idx = tower.idx
    if counters[5] != 0:
        return
    if t_idx >= len(tower_target):
        return

    if tower.cooldown > 0.0:
        tower.cooldown -= 1.0
        if tower.cooldown < 0.0:
            tower.cooldown = 0.0

    rr = tower.range * tower.range
    best_d2 = 1.0e30
    best_j = -1
    for path_slot_idx in range(tower_path_counts[t_idx]):
        path_idx = tower_path_indices[t_idx, path_slot_idx]
        slot = path_slot_view[path_idx]
        if slot < 0:
            continue
        if enemy_alive_view[slot] == 0:
            continue
        if enemy_hp_view[slot] <= 0.0:
            continue
        dx = enemy_pos_view[slot, 0] - tower.x
        dy = enemy_pos_view[slot, 1] - tower.y
        d2 = dx * dx + dy * dy
        if d2 <= rr and d2 < best_d2:
            best_d2 = d2
            best_j = slot

    tower_target[t_idx] = -1
    tower.target_slot = -1
    if best_j >= 0 and tower.cooldown <= 0.0:
        spawn_entity(Bullet(x=tower.x, y=tower.y, damage=tower.damage, target=best_j))
        counters[4] += 1
        tower_target[t_idx] = best_j
        tower.target_slot = best_j
        tower.cooldown = params_f[3]


@system(group="projectiles", domain=ENTITY_ROWS, query=exact(Bullet))
def td_move_bullets(
    bullet: Bullet,
    enemy_pos_view: TdEnemyPosView,
    enemy_hp_view: TdEnemyHpView,
    enemy_alive_view: TdEnemyAliveView,
    enemy_damage: TdEnemyDamage,
    counters: TdCounters,
    params_f: TdParamsF,
):
    if counters[5] != 0:
        return

    target_slot = bullet.target
    if target_slot < 0 or enemy_alive_view[target_slot] == 0 or enemy_hp_view[target_slot] <= 0.0:
        destroy_entity()
        return

    tx = enemy_pos_view[target_slot, 0]
    ty = enemy_pos_view[target_slot, 1]
    dx = tx - bullet.x
    dy = ty - bullet.y
    d2 = dx * dx + dy * dy
    hit_radius = params_f[6]
    speed = params_f[5]

    if d2 <= hit_radius * hit_radius:
        atomic_add(enemy_damage, target_slot, bullet.damage)
        destroy_entity()
        return

    if d2 <= speed * speed:
        bullet.x = tx
        bullet.y = ty
        atomic_add(enemy_damage, target_slot, bullet.damage)
        destroy_entity()
        return

    inv = 1.0 / sqrt(d2 + 1.0e-6)
    bullet.x += dx * inv * speed
    bullet.y += dy * inv * speed


@system(group="cleanup", domain=ENTITY_ROWS, query=exact(EnemyPosition, EnemyHealth, EnemyPath, EnemySlot))
def td_apply_damage(
    _pos: EnemyPosition,
    health: EnemyHealth,
    _path: EnemyPath,
    slot: EnemySlot,
    enemy_damage: TdEnemyDamage,
    counters: TdCounters,
    free_stack: TdFreeStack,
    free_count: TdFreeCount,
):
    slot_idx = slot.value
    pending_damage = enemy_damage[slot_idx]
    if pending_damage <= 0.0:
        return

    enemy_damage[slot_idx] = 0.0
    health.hp -= pending_damage
    if health.hp > 0.0:
        return

    health.hp = 0.0
    atomic_add(counters, 6, -1)
    atomic_add(counters, 2, 1)
    release_slot(free_stack, free_count, slot.value)
    destroy_entity()


@system(group="trace", domain=ENTITY_ROWS, query=exact(TdControl))
def td_trace(
    _control: TdControl,
    counters: TdCounters,
    trace_alive: TdTraceAlive,
    trace_spawned: TdTraceSpawned,
    trace_killed: TdTraceKilled,
    trace_escaped: TdTraceEscaped,
    trace_game_over: TdTraceGameOver,
    trace_bullets_spawned: TdTraceBulletsSpawned,
):
    idx = counters[0] - 1
    if idx < 0:
        return
    if idx >= len(trace_alive):
        return
    trace_alive[idx] = counters[6]
    trace_spawned[idx] = counters[1]
    trace_killed[idx] = counters[2]
    trace_escaped[idx] = counters[3]
    trace_bullets_spawned[idx] = counters[4]
    trace_game_over[idx] = counters[5]


def load_map(path):
    lines = path.read_text().splitlines()
    width = max(len(line) for line in lines)
    grid = [line.ljust(width) for line in lines]

    start = None
    goal = None
    turrets = []
    walkable = {" ", "S", "G"}

    for y, row in enumerate(grid):
        for x, char in enumerate(row):
            if char == "S":
                start = (x, y)
            elif char == "G":
                goal = (x, y)
            elif char == "T":
                turrets.append((x, y))

    if start is None or goal is None:
        raise ValueError("Map must contain both S and G")

    parents = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current == goal:
            break
        x, y = current
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if not (0 <= ny < len(grid) and 0 <= nx < width):
                continue
            if (nx, ny) in parents:
                continue
            if grid[ny][nx] not in walkable:
                continue
            parents[(nx, ny)] = current
            queue.append((nx, ny))

    if goal not in parents:
        raise ValueError("Could not find a walkable path from S to G")

    cells = []
    node = goal
    while node is not None:
        cells.append(node)
        node = parents[node]
    cells.reverse()
    return grid, np.array([(x + 0.5, y + 0.5) for x, y in cells], dtype=np.float32), turrets


def build_tower_buffer(turrets):
    towers = [(tx + 0.5, ty + 0.5, TOWER_RANGE, TOWER_DAMAGE) for tx, ty in turrets]
    if not towers:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(towers, dtype=np.float32)


def build_tower_path_index_buffers(towers, path_points, *, margin=1.0):
    reachable_lists = []
    for tower in towers:
        dx = path_points[:, 0] - tower[0]
        dy = path_points[:, 1] - tower[1]
        radius = float(tower[2]) + float(margin)
        reachable = np.nonzero((dx * dx + dy * dy) <= radius * radius)[0].astype(np.int32)
        reachable_lists.append(reachable)

    max_reachable = max((int(len(values)) for values in reachable_lists), default=0)
    indices = np.full((len(towers), max(max_reachable, 1)), -1, dtype=np.int32)
    counts = np.zeros((len(towers),), dtype=np.int32)
    for tower_idx, reachable in enumerate(reachable_lists):
        count = int(len(reachable))
        counts[tower_idx] = count
        if count > 0:
            indices[tower_idx, :count] = reachable
    return indices, counts


def _td_control_batches():
    yield (TdControl(idx=np.int32(0)),)


def _td_path_index_batches(path_len):
    for idx in range(int(path_len)):
        yield (TdPathIndex(idx=np.int32(idx)),)


def _td_tower_index_batches(tower_count):
    for idx in range(int(tower_count)):
        yield (TdTowerIndex(idx=np.int32(idx)),)


def _td_bullet_index_batches(bullet_capacity):
    for idx in range(int(bullet_capacity)):
        yield (TdBulletIndex(idx=np.int32(idx)),)


def _td_tower_batches(towers):
    for idx, tower in enumerate(towers):
        yield (
            Tower(
                idx=np.int32(idx),
                x=np.float32(tower[0]),
                y=np.float32(tower[1]),
                range=np.float32(tower[2]),
                damage=np.float32(tower[3]),
                cooldown=np.float32(0.0),
                target_slot=np.int32(-1),
            ),
        )


def _enemy_snapshot_by_slot(world):
    arch = world.archetypes[ENEMY_SIGNATURE]
    live_count = int(arch.live_count_gpu.get()[0]) if arch.fixed_capacity and arch.live_count_gpu is not None else int(arch.size)
    enemy_capacity = int(world.buffers_gpu["td_params_i"].get()[0])
    enemy_pos = np.zeros((enemy_capacity, 2), dtype=np.float32)
    enemy_hp = np.zeros((enemy_capacity,), dtype=np.float32)
    enemy_active = np.zeros((enemy_capacity,), dtype=bool)
    if live_count <= 0:
        return enemy_pos, enemy_hp, enemy_active
    required_columns = ("EnemySlot.value", "EnemyPosition.x", "EnemyPosition.y", "EnemyHealth.hp")
    if any(name not in arch.columns_gpu for name in required_columns):
        return enemy_pos, enemy_hp, enemy_active

    slot_values = arch.columns_gpu["EnemySlot.value"].get()[:live_count].astype(np.int32)
    pos_x = arch.columns_gpu["EnemyPosition.x"].get()[:live_count]
    pos_y = arch.columns_gpu["EnemyPosition.y"].get()[:live_count]
    hp = arch.columns_gpu["EnemyHealth.hp"].get()[:live_count]
    for idx, slot in enumerate(slot_values):
        if 0 <= slot < enemy_capacity:
            enemy_pos[slot, 0] = pos_x[idx]
            enemy_pos[slot, 1] = pos_y[idx]
            enemy_hp[slot] = hp[idx]
            enemy_active[slot] = True
    return enemy_pos, enemy_hp, enemy_active


def read_render_snapshot(world):
    enemy_pos, enemy_hp, enemy_active = _enemy_snapshot_by_slot(world)
    tower_target = world.buffers_gpu["td_tower_target"].get()
    counters = world.buffers_gpu["td_counters"].get()
    params_i = world.buffers_gpu["td_params_i"].get()
    towers = world.buffers_cpu["td_towers"]

    active_count = int(counters[6])
    return {
        "enemy_pos": enemy_pos,
        "enemy_hp": enemy_hp,
        "enemy_active": enemy_active,
        "tower_target": tower_target,
        "towers": towers,
        "frame": int(counters[0]),
        "spawned": int(counters[1]),
        "killed": int(counters[2]),
        "escaped": int(counters[3]),
        "bullets_spawned": int(counters[4]),
        "game_over": bool(int(counters[5])),
        "active_count": active_count,
        "total_enemies": int(params_i[1]),
        "goal_escape_limit": int(params_i[3]),
    }


def goal_escape_limit_on_world(world):
    return int(world.buffers_gpu["td_params_i"].get()[3])


def goal_reached_on_world(world, *, goal_escape_limit=None):
    counters = world.buffers_gpu["td_counters"].get()
    if int(counters[5]) != 0:
        return True
    if goal_escape_limit is None:
        goal_escape_limit = goal_escape_limit_on_world(world)
    return int(counters[3]) >= int(goal_escape_limit)


def run_until_goal(exe, max_steps):
    """Advance the executable until an enemy reaches the goal or ``max_steps`` is hit."""
    goal_escape_limit = goal_escape_limit_on_world(exe.world)
    steps = 0
    while steps < int(max_steps):
        exe.step(1)
        steps += 1
        if goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
            break
    return steps


def final_result(snapshot):
    if snapshot["game_over"] or snapshot["escaped"] >= snapshot["goal_escape_limit"]:
        return "goal_reached"
    if snapshot["spawned"] >= snapshot["total_enemies"] and snapshot["active_count"] == 0:
        return "defended"
    return "in_progress"


class TowerDefenseRenderer:
    def __init__(self, grid, path_points, *, cell_size=DEFAULT_CELL_SIZE):
        import tkinter as tk

        self.closed = False
        self.grid = grid
        self.path_points = path_points
        self.cell_size = int(cell_size)
        self.height = len(grid)
        self.width = len(grid[0])

        self.root = tk.Tk()
        self.root.title("Tower Defense Logic Viewer")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(
            self.root,
            width=self.width * self.cell_size,
            height=self.height * self.cell_size,
            bg="#101418",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.status_var = tk.StringVar(value="Starting simulation...")
        self.status = tk.Label(self.root, textvariable=self.status_var, anchor="w")
        self.status.pack(fill="x")
        self._draw_static_map()
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.destroy()

    def _draw_static_map(self):
        colors = {
            ".": "#3d4a59",
            "W": "#1f2730",
            " ": "#f0e5cf",
            "S": "#72c472",
            "G": "#d9534f",
            "T": "#d9eefc",
        }
        for y, row in enumerate(self.grid):
            for x, char in enumerate(row):
                x0 = x * self.cell_size
                y0 = y * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size
                self.canvas.create_rectangle(
                    x0,
                    y0,
                    x1,
                    y1,
                    fill=colors.get(char, "#ffffff"),
                    outline="#202020",
                    width=1,
                    tags=("static",),
                )

        if len(self.path_points) > 1:
            coords = []
            for x, y in self.path_points:
                coords.extend([x * self.cell_size, y * self.cell_size])
            self.canvas.create_line(*coords, fill="#ffdd57", width=2, tags=("static", "path"))

    def draw(self, snapshot):
        if self.closed:
            return False

        self.canvas.delete("dynamic")
        towers = snapshot["towers"]
        enemy_pos = snapshot["enemy_pos"]
        enemy_hp = snapshot["enemy_hp"]
        enemy_active = snapshot["enemy_active"]
        tower_target = snapshot["tower_target"]

        for tower_idx, (x, y, tower_range, _damage) in enumerate(towers):
            cx = x * self.cell_size
            cy = y * self.cell_size
            r = self.cell_size * 0.35
            rr = tower_range * self.cell_size
            self.canvas.create_oval(
                cx - rr,
                cy - rr,
                cx + rr,
                cy + rr,
                outline="#4f8cff",
                width=1,
                tags=("dynamic",),
            )
            self.canvas.create_rectangle(
                cx - r,
                cy - r,
                cx + r,
                cy + r,
                fill="#2f6bff",
                outline="",
                tags=("dynamic",),
            )
            target_idx = int(tower_target[tower_idx]) if tower_idx < len(tower_target) else -1
            if 0 <= target_idx < len(enemy_active) and enemy_active[target_idx]:
                ex, ey = enemy_pos[target_idx]
                self.canvas.create_line(
                    cx,
                    cy,
                    ex * self.cell_size,
                    ey * self.cell_size,
                    fill="#fff27a",
                    width=2,
                    tags=("dynamic",),
                )

        max_hp = max(ENEMY_HP, 1.0)
        for idx, is_active in enumerate(enemy_active):
            if not is_active:
                continue
            x, y = enemy_pos[idx]
            hp = enemy_hp[idx]
            cx = x * self.cell_size
            cy = y * self.cell_size
            r = self.cell_size * 0.22
            hp_norm = max(0.0, min(1.0, float(hp) / max_hp))
            color = "#%02x%02x%02x" % (255, int(80 + 140 * hp_norm), 32)
            self.canvas.create_oval(
                cx - r,
                cy - r,
                cx + r,
                cy + r,
                fill=color,
                outline="",
                tags=("dynamic",),
            )

        self.status_var.set(
            f"frame={snapshot['frame']}  spawned={snapshot['spawned']}  "
            f"killed={snapshot['killed']}  escaped={snapshot['escaped']}  "
            f"bullets={snapshot['bullets_spawned']}  "
            f"active={snapshot['active_count']}  result={final_result(snapshot)}"
        )
        self.root.update_idletasks()
        self.root.update()
        return not self.closed


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the tower defense logic demo.")
    parser.add_argument(
        "--steps",
        type=int,
        default=SIM_STEPS,
        help="Maximum simulation steps; stops early when an enemy reaches the goal.",
    )
    parser.add_argument("--enemy-capacity", type=int, default=ENEMY_CAPACITY, help="Fixed GPU enemy pool size.")
    parser.add_argument("--total-enemies", type=int, default=TOTAL_ENEMIES, help="Maximum enemies to spawn (cap).")
    parser.add_argument("--enemy-hp", type=float, default=ENEMY_HP, help="Enemy hit points.")
    parser.add_argument("--enemy-speed", type=float, default=ENEMY_SPEED, help="Enemy movement speed per step.")
    parser.add_argument(
        "--spawn-interval",
        type=float,
        default=SPAWN_INTERVAL,
        help="Frames between enemy spawns; fractional values are allowed (default 0.005).",
    )
    parser.add_argument(
        "--fire-interval",
        type=float,
        default=FIRE_INTERVAL,
        help="Seconds between tower shots; smaller values fire faster (default 0.01 s).",
    )
    parser.add_argument(
        "--sim-step-seconds",
        type=float,
        default=SIM_STEP_SECONDS,
        help="Simulated seconds per simulation step (default 0.001 s = 1 ms).",
    )
    parser.add_argument(
        "--bullet-speed",
        type=float,
        default=BULLET_SPEED,
        help="Projectile speed in world units per simulation step (default 12.0).",
    )
    parser.add_argument(
        "--bullet-hit-radius",
        type=float,
        default=BULLET_HIT_RADIUS,
        help="Distance at which a projectile registers a hit (world units, default 0.1).",
    )
    parser.add_argument(
        "--bullet-capacity",
        type=int,
        default=BULLET_CAPACITY,
        help="Maximum simultaneous in-flight projectiles.",
    )
    parser.add_argument(
        "--tower-bullet-storage",
        choices=("buffer", "archetype"),
        default="buffer",
        help="Use optimized helper buffers or ECS archetypes for towers/bullets.",
    )
    parser.add_argument("--goal-escape-limit", type=int, default=GOAL_ESCAPE_LIMIT, help="Lose when this many enemies reach the goal.")
    parser.add_argument("--render", action="store_true", help="Show an optional demo-side viewer.")
    parser.add_argument(
        "--render-every",
        type=int,
        default=1,
        help="Only redraw every N simulation steps when rendering.",
    )
    parser.add_argument(
        "--cell-size",
        type=int,
        default=DEFAULT_CELL_SIZE,
        help="Viewer cell size in pixels.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay in seconds after each rendered frame.",
    )
    add_quiet_argument(parser)
    return parser.parse_args(argv)


def create_tower_defense_executable(
    *,
    enemy_capacity=ENEMY_CAPACITY,
    total_enemies=TOTAL_ENEMIES,
    enemy_hp=ENEMY_HP,
    enemy_speed=ENEMY_SPEED,
    spawn_interval_frames=SPAWN_INTERVAL,
    fire_interval_frames=FIRE_INTERVAL,
    sim_step_seconds=SIM_STEP_SECONDS,
    bullet_speed=BULLET_SPEED,
    bullet_hit_radius=BULLET_HIT_RADIUS,
    bullet_capacity=BULLET_CAPACITY,
    goal_escape_limit=GOAL_ESCAPE_LIMIT,
    enable_profiling=False,
    trace_steps=0,
    enable_projectiles=False,
    paging_enabled=False,
    paging_automatic=True,
    paging_device_budget_bytes=None,
    paging_resident_frames=None,
    paging_pin_host=True,
    paging_headroom_bytes=8 * 1024 * 1024,
    paging_chunk_rows=262144,
    compaction_every_n_steps=0,
    compaction_if_holes=False,
    storage_grow_enabled=False,
    enemy_initial_capacity=None,
    storage_check_fixed_capacity=False,
    attack_mode="path_index",
    tower_bullet_storage="buffer",
    row_scoped_commands=True,
):
    enemy_capacity = int(enemy_capacity)
    total_enemies = int(total_enemies)
    if enemy_capacity <= 0:
        raise ValueError("enemy_capacity must be positive")
    if total_enemies < 0:
        raise ValueError("total_enemies must be non-negative")
    goal_escape_limit = int(goal_escape_limit)
    if goal_escape_limit <= 0:
        raise ValueError("goal_escape_limit must be positive")
    spawn_interval_frames = float(spawn_interval_frames)
    if spawn_interval_frames <= 0.0:
        raise ValueError("spawn interval must be positive")
    fire_interval_frames = float(fire_interval_frames)
    if fire_interval_frames <= 0.0:
        raise ValueError("fire interval must be positive")
    sim_step_seconds = float(sim_step_seconds)
    if sim_step_seconds <= 0.0:
        raise ValueError("sim_step_seconds must be positive")
    bullet_speed = float(bullet_speed)
    if bullet_speed <= 0.0:
        raise ValueError("bullet_speed must be positive")
    bullet_hit_radius = float(bullet_hit_radius)
    if bullet_hit_radius <= 0.0:
        raise ValueError("bullet_hit_radius must be positive")
    bullet_capacity = int(bullet_capacity)
    if bullet_capacity <= 0:
        raise ValueError("bullet_capacity must be positive")
    enable_projectiles = bool(enable_projectiles)
    if paging_device_budget_bytes is not None and int(paging_device_budget_bytes) < 0:
        raise ValueError("paging_device_budget_bytes must be non-negative")
    if paging_resident_frames is not None and int(paging_resident_frames) < 1:
        raise ValueError("paging_resident_frames must be positive")
    if int(paging_headroom_bytes) < 0:
        raise ValueError("paging_headroom_bytes must be non-negative")
    if int(paging_chunk_rows) <= 0:
        raise ValueError("paging_chunk_rows must be positive")
    compaction_every_n_steps = int(compaction_every_n_steps)
    if compaction_every_n_steps < 0:
        raise ValueError("compaction_every_n_steps must be non-negative")
    if enemy_initial_capacity is None:
        enemy_initial_capacity = enemy_capacity
    enemy_initial_capacity = int(enemy_initial_capacity)
    if enemy_initial_capacity <= 0:
        raise ValueError("enemy_initial_capacity must be positive")
    if enemy_initial_capacity > enemy_capacity:
        raise ValueError("enemy_initial_capacity must be <= enemy_capacity")
    if attack_mode not in {"path_index", "active_scan"}:
        raise ValueError("attack_mode must be 'path_index' or 'active_scan'")
    if tower_bullet_storage not in {"buffer", "archetype"}:
        raise ValueError("tower_bullet_storage must be 'buffer' or 'archetype'")

    grid_lines, path_points, turrets = load_map(MAP_FILE)
    towers = build_tower_buffer(turrets)
    tower_path_indices, tower_path_counts = build_tower_path_index_buffers(
        towers,
        path_points,
        margin=enemy_speed + 1.0,
    )

    sim = Simulation("tower_defense_gpu")
    sim.register(
        EnemyPosition,
        EnemyHealth,
        EnemyPath,
        EnemySlot,
        SpawnController,
        TdControl,
        TdPathIndex,
        Tower,
        Bullet,
        TdTowerIndex,
        TdBulletIndex,
    )
    sim.add_system(td_spawn)
    sim.add_system(td_move)
    sim.add_system(td_check_goal)
    sim.add_system(td_clear_enemy_view)
    if attack_mode == "path_index":
        sim.add_system(td_clear_path_slot_view)
    sim.add_system(td_sync_enemy_view)
    if attack_mode == "path_index":
        if tower_bullet_storage == "archetype":
            sim.add_system(td_attack_path_index_spawn_bullets if enable_projectiles else td_attack_path_index)
        else:
            sim.add_system(td_attack_path_index_buffer_spawn_bullets if enable_projectiles else td_attack_path_index_buffer)
    else:
        if tower_bullet_storage == "archetype":
            sim.add_system(td_attack_spawn_bullets if enable_projectiles else td_attack)
        else:
            sim.add_system(td_attack_buffer_spawn_bullets if enable_projectiles else td_attack_buffer)
    if enable_projectiles:
        sim.add_system(td_move_bullets if tower_bullet_storage == "archetype" else td_move_bullets_buffer)
    sim.add_system(td_apply_damage)

    w = sim.world()
    w.declare_archetype(
        ENEMY_SIGNATURE,
        capacity=enemy_initial_capacity,
        max_capacity=enemy_capacity,
        growth_enabled=bool(storage_grow_enabled) or enemy_initial_capacity < enemy_capacity,
    )
    w.declare_archetype(SPAWNER_SIGNATURE, capacity=1, growth_enabled=False)
    w.declare_archetype(TD_CONTROL_SIGNATURE, capacity=1, growth_enabled=False)
    w.declare_archetype(TD_PATH_INDEX_SIGNATURE, capacity=len(path_points), growth_enabled=False)
    if tower_bullet_storage == "archetype":
        w.declare_archetype(TOWER_SIGNATURE, capacity=max(len(towers), 1), growth_enabled=False)
        if enable_projectiles:
            w.declare_archetype(BULLET_SIGNATURE, capacity=bullet_capacity, growth_enabled=False)
    else:
        w.declare_archetype(TD_TOWER_INDEX_SIGNATURE, capacity=max(len(towers), 1), growth_enabled=False)
        if enable_projectiles:
            w.declare_archetype(TD_BULLET_INDEX_SIGNATURE, capacity=bullet_capacity, growth_enabled=False)
    w.configure_paging(
        enabled=bool(paging_enabled),
        automatic=bool(paging_automatic),
        device_budget_bytes=(
            int(paging_device_budget_bytes)
            if paging_device_budget_bytes is not None
            else None
        ),
        resident_frames=(
            int(paging_resident_frames)
            if paging_resident_frames is not None
            else None
        ),
        pin_host=bool(paging_pin_host),
        headroom_bytes=int(paging_headroom_bytes),
        chunk_rows=int(paging_chunk_rows),
    )
    # Enemy and spawner mutation stay within a fixed archetype universe, so the
    # layout is stable even though entity occupancy changes on the GPU.
    row_driver_capacity = 1 + len(path_points) + max(len(towers), 1)
    structural_entity_capacity = enemy_capacity + 1 + row_driver_capacity
    if enable_projectiles:
        structural_entity_capacity += bullet_capacity
    w.enable_gpu_archetype_mutation(
        entity_capacity=structural_entity_capacity,
        command_capacity=max(enemy_capacity, 4096),
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    if not row_scoped_commands:
        # One spawner row emits many spawn_entity calls per step. Row-scoped
        # slots keep only the last of those. Dynamic slots keep each spawn.
        w.configure_gpu_structural_row_scoped_commands(enabled=False, split_apply_by_stage=False)
    w.configure_gpu_storage(
        grow_enabled=bool(storage_grow_enabled),
        max_capacity=enemy_capacity + 1,
        check_fixed_capacity=bool(storage_check_fixed_capacity),
    )
    w.configure_compaction(
        every_n_steps=compaction_every_n_steps,
        compact_if_holes=bool(compaction_if_holes),
        shrink_enabled=not bool(storage_grow_enabled),
    )
    w.create_buffer("td_path_points", path_points.astype(np.float32))
    w.create_buffer("td_towers", towers)
    w.create_buffer("td_enemy_pos_view", np.zeros((enemy_capacity, 2), dtype=np.float32))
    w.create_buffer("td_enemy_hp_view", np.zeros((enemy_capacity,), dtype=np.float32))
    w.create_buffer("td_enemy_alive_view", np.zeros((enemy_capacity,), dtype=np.int32))
    w.create_buffer("td_enemy_damage", np.zeros((enemy_capacity,), dtype=np.float32))
    w.create_buffer("td_path_slot_view", np.full((len(path_points),), -1, dtype=np.int32))
    if tower_bullet_storage == "buffer":
        w.create_buffer("td_tower_cooldown", np.zeros((max(len(towers), 1),), dtype=np.float32)[: len(towers)])
    w.create_buffer("td_tower_target", np.full((len(towers),), -1, dtype=np.int32))
    w.create_buffer("td_tower_path_indices", tower_path_indices)
    w.create_buffer("td_tower_path_counts", tower_path_counts)
    w.create_buffer("td_free_stack", np.arange(enemy_capacity, dtype=np.int32))
    w.create_buffer("td_free_count", np.array([enemy_capacity], dtype=np.int32))
    w.create_buffer("td_active_slots", np.zeros((enemy_capacity,), dtype=np.int32))
    w.create_buffer("td_active_count", np.zeros((1,), dtype=np.int32))
    if enable_projectiles and tower_bullet_storage == "buffer":
        w.create_buffer("td_bullet_pos", np.zeros((bullet_capacity, 2), dtype=np.float32))
        w.create_buffer("td_bullet_damage", np.zeros((bullet_capacity,), dtype=np.float32))
        w.create_buffer("td_bullet_target", np.full((bullet_capacity,), -1, dtype=np.int32))
        w.create_buffer("td_bullet_active", np.zeros((bullet_capacity,), dtype=np.int32))
        w.create_buffer("td_bullet_free_stack", np.arange(bullet_capacity, dtype=np.int32))
        w.create_buffer("td_bullet_free_count", np.array([bullet_capacity], dtype=np.int32))
    w.create_buffer("td_trace_alive", np.zeros((trace_steps,), dtype=np.int32))
    w.create_buffer("td_trace_spawned", np.zeros((trace_steps,), dtype=np.int32))
    w.create_buffer("td_trace_killed", np.zeros((trace_steps,), dtype=np.int32))
    w.create_buffer("td_trace_escaped", np.zeros((trace_steps,), dtype=np.int32))
    w.create_buffer("td_trace_game_over", np.zeros((trace_steps,), dtype=np.int32))
    w.create_buffer("td_trace_bullets_spawned", np.zeros((trace_steps,), dtype=np.int32))
    # counters: frame, spawned, killed, escaped, bullets_spawned, game_over, active_count
    w.create_buffer("td_counters", np.zeros((8,), dtype=np.int32))
    # params_i: enemy_capacity, total_enemies, path_len, goal_escape_limit
    w.create_buffer(
        "td_params_i",
        np.array(
            [
                enemy_capacity,
                total_enemies,
                path_points.shape[0],
                goal_escape_limit,
            ],
            dtype=np.int32,
        ),
    )
    # params_f: enemy_hp, enemy_speed, spawn_interval_s, fire_interval_s, sim_step_s, bullet_speed, bullet_hit_radius
    w.create_buffer(
        "td_params_f",
        np.array(
            [
                enemy_hp,
                enemy_speed,
                spawn_interval_frames,
                fire_interval_frames,
                sim_step_seconds,
                bullet_speed,
                bullet_hit_radius,
            ],
            dtype=np.float32,
        ),
    )
    w.spawn(SpawnController(carry=np.float32(0.0)))
    w.spawn_many(_td_control_batches())
    w.spawn_many(_td_path_index_batches(len(path_points)))
    if tower_bullet_storage == "archetype":
        w.spawn_many(_td_tower_batches(towers))
    else:
        w.spawn_many(_td_tower_index_batches(max(len(towers), 1)))
        if enable_projectiles:
            w.spawn_many(_td_bullet_index_batches(bullet_capacity))

    exe = sim.compile()
    exe.enable_profiling(enable_profiling)
    return {
        "exe": exe,
        "grid_lines": grid_lines,
        "path_points": path_points,
        "turrets": turrets,
        "towers": towers,
    }


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    bundle = create_tower_defense_executable(
        enemy_capacity=args.enemy_capacity,
        total_enemies=args.total_enemies,
        enemy_hp=args.enemy_hp,
        enemy_speed=args.enemy_speed,
        spawn_interval_frames=args.spawn_interval,
        fire_interval_frames=args.fire_interval,
        sim_step_seconds=args.sim_step_seconds,
        bullet_speed=args.bullet_speed,
        bullet_hit_radius=args.bullet_hit_radius,
        bullet_capacity=args.bullet_capacity,
        goal_escape_limit=args.goal_escape_limit,
        tower_bullet_storage=args.tower_bullet_storage,
    )
    exe = bundle["exe"]
    grid_lines = bundle["grid_lines"]
    path_points = bundle["path_points"]
    renderer = None
    steps = 0

    if args.render:
        try:
            renderer = TowerDefenseRenderer(grid_lines, path_points, cell_size=args.cell_size)
        except Exception as exc:
            print(f"Could not start renderer: {exc}")
            renderer = None

    if renderer is None:
        steps = run_until_goal(exe, args.steps)
    else:
        goal_escape_limit = goal_escape_limit_on_world(exe.world)
        while steps < args.steps:
            exe.step(1)
            steps += 1
            if steps % max(1, args.render_every) != 0:
                if goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
                    break
                continue
            snapshot = read_render_snapshot(exe.world)
            if not renderer.draw(snapshot):
                break
            if args.sleep > 0.0:
                time.sleep(args.sleep)
            if snapshot["game_over"] or snapshot["escaped"] >= snapshot["goal_escape_limit"]:
                break
            if snapshot["spawned"] >= snapshot["total_enemies"] and snapshot["active_count"] == 0:
                break

        if renderer is not None and not renderer.closed:
            renderer.draw(read_render_snapshot(exe.world))

    final_snapshot = read_render_snapshot(exe.world)
    emit_report(
        {
            "steps": steps,
            "spawned": final_snapshot["spawned"],
            "killed": final_snapshot["killed"],
            "escaped": final_snapshot["escaped"],
            "bullets_spawned": final_snapshot["bullets_spawned"],
            "remaining": final_snapshot["active_count"],
            "result": final_result(final_snapshot),
        },
        args=args,
    )
    if renderer is not None and not renderer.closed:
        renderer.root.mainloop()