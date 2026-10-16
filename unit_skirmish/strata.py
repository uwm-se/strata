"""Strata unit skirmish.

Archetypes:
  {Unit, Position, Health, Attack}
  {Unit, Position, Health}

Pipeline:
  spawn -> target (clear, publish and bin, select) -> move -> damage -> despawn

The grid clear is one thread per cell. Each unit then publishes its position
and bins itself with one atomic, in the same system. Each attacker searches
outward until the nearest unit is proven. An overflowed cell falls back to
the full slot scan so the chosen target stays the same.

Configuration matches unit_skirmish/cupy.py and unit_skirmish/cuda.cu.
Per-step rows are appended in memory and written once after the run.
"""

import argparse
import csv
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != _SCRIPT_DIR]
sys.path.insert(0, str(_REPO_ROOT))

from strata import (
    BUFFER_LENGTH,
    ENTITY_ROWS,
    Simulation,
    atomic_add,
    block_barrier,
    buffer,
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
from strata.backends import gpu_ops


# Shared run configuration. Keep these values identical in cupy.py and cuda.cu.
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
# 16x16 cells over the 128 world. Live units bin themselves with an atomic
# into the merged grid. Attackers search outward from their own cell.
GRID_DIM = 16
GRID_CELL = 8.0
GRID_CELLS = GRID_DIM * GRID_DIM
GRID_MERGED_MAX = 4096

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
TARGET_PART_NAMES = ("target_clear", "target_bin", "target_select")
PROFILE_FIELDS = (
    "attacker_live",
    "unit_live",
    "spawner_live",
    *(f"{name}_kernel_s" for name in PROFILE_STAGE_NAMES),
    *(f"{name}_kernel_s" for name in TARGET_PART_NAMES),
    "total_kernel_s",
    "gpu_pool_used_bytes",
    "gpu_pool_reserved_bytes",
    "metrics_capture_s",
)


@component
class SpawnController:
    tick: i32


@component
class Spawner:
    kind: i32
    index: i32


@component
class Unit:
    slot: i32


@component
class Position:
    x: f32
    y: f32


@component
class Health:
    hp: f32


@component
class Attack:
    target: i32
    cooldown: i32
    damage: f32
    reach: f32


# params_i: capacity, spawn rate, spawn cap, position salt, cooldown.
# 0 attacker capacity, 1 unit capacity, 2 attackers per step, 3 units per step,
# 4 attacker spawn cap, 5 unit spawn cap, 6 attacker salt, 7 unit salt, 8 cooldown,
# 9 grid dim, 10 merged max.
# params_f: 0 world, 1 attacker speed, 2 unit speed, 3 range, 4 damage,
# 5 attacker hp, 6 unit hp.
# counters: 0 step, 1 attackers spawned, 2 units spawned, 3 live attackers,
# 4 live units, 5 kills.
ParamsI = buffer("sk_params_i", i32)
ParamsF = buffer("sk_params_f", f32)
Counters = buffer("sk_counters", i32)
AttackerFree = buffer("sk_attacker_free", i32)
AttackerFreeCount = buffer("sk_attacker_free_count", i32)
UnitFree = buffer("sk_unit_free", i32)
UnitFreeCount = buffer("sk_unit_free_count", i32)
UnitPos = buffer("sk_unit_pos", f32, ndim=2)
UnitHp = buffer("sk_unit_hp", f32)
UnitAlive = buffer("sk_unit_alive", i32)
UnitDamage = buffer("sk_unit_damage", f32)
TraceEntity = buffer("sk_trace_entity", i32)
TraceAttackers = buffer("sk_trace_attackers", i32)
TraceUnits = buffer("sk_trace_units", i32)
GridMergedCount = buffer("sk_grid_merged_count", i32)
GridMerged = buffer("sk_grid_merged", i32, ndim=2)
GridOverflow = buffer("sk_grid_overflow", i32)


@system(group="spawn", domain=ENTITY_ROWS, query=exact(Spawner))
def sk_spawn_one(spawner: Spawner, counters: Counters, params_i: ParamsI, params_f: ParamsF):
    # One new archetype row per spawner. Slot order matches the serial
    # free-stack pop used by the CuPy and CUDA runs: capacity - 1 - seq.
    # The 96 spawners fit in one block, so thread 0 can publish the step
    # and the barrier makes that step visible to every spawner.
    if i == 0:
        counters[0] += 1
    block_barrier()
    step = counters[0] - 1
    seq = 0
    slot = -1
    x_i = 0
    y_i = 0
    scale = 0.0
    if step < 0:
        return
    if spawner.kind == 1:
        seq = step * params_i[2] + spawner.index
        if seq < params_i[4]:
            slot = params_i[0] - 1 - seq
            x_i = (slot * 17 + params_i[6]) % 10000
            y_i = (slot * 31 + params_i[6] * 3) % 10000
            scale = params_f[0] / 10000.0
            spawn_entity(
                Unit(slot=slot),
                Position(x=float(x_i) * scale, y=float(y_i) * scale),
                Health(hp=params_f[5]),
                Attack(target=-1, cooldown=0, damage=params_f[4], reach=params_f[3]),
            )
            atomic_add(counters, 1, 1)
            atomic_add(counters, 3, 1)
        return
    if spawner.kind == 2:
        seq = step * params_i[3] + spawner.index
        if seq < params_i[5]:
            slot = params_i[1] - 1 - seq
            x_i = (slot * 17 + params_i[7]) % 10000
            y_i = (slot * 31 + params_i[7] * 3) % 10000
            scale = params_f[0] / 10000.0
            spawn_entity(
                Unit(slot=slot),
                Position(x=float(x_i) * scale, y=float(y_i) * scale),
                Health(hp=params_f[6]),
            )
            atomic_add(counters, 2, 1)
            atomic_add(counters, 4, 1)


@system(group="target", domain=BUFFER_LENGTH, extent="grid_merged_count")
def sk_reset_grid(
    grid_merged_count: GridMergedCount,
    grid_overflow: GridOverflow,
):
    grid_merged_count[i] = 0
    if i == 0:
        grid_overflow[0] = 0


@system(group="target", domain=ENTITY_ROWS, query=exact(Unit, Position, Health))
def sk_bin(
    unit: Unit,
    pos: Position,
    health: Health,
    unit_pos: UnitPos,
    unit_hp: UnitHp,
    unit_alive: UnitAlive,
    unit_damage: UnitDamage,
    grid_merged_count: GridMergedCount,
    grid_merged: GridMerged,
    grid_overflow: GridOverflow,
):
    slot = unit.slot
    unit_pos[slot, 0] = pos.x
    unit_pos[slot, 1] = pos.y
    unit_hp[slot] = health.hp
    unit_alive[slot] = 1
    unit_damage[slot] = 0.0
    if health.hp <= 0.0:
        return
    # 8.0, 16, and 4096 are GRID_CELL, GRID_DIM, and GRID_MERGED_MAX.
    cx = int(pos.x / 8.0)
    cy = int(pos.y / 8.0)
    if cx < 0:
        cx = 0
    if cy < 0:
        cy = 0
    if cx >= 16:
        cx = 15
    if cy >= 16:
        cy = 15
    bincell = cy * 16 + cx
    n = atomic_add(grid_merged_count, bincell, 1)
    if n < 4096:
        grid_merged[bincell, n] = unit.slot
    else:
        grid_overflow[0] = 1


@system(group="target", domain=ENTITY_ROWS, query=exact(Unit, Position, Health, Attack))
def sk_select(
    _unit: Unit,
    pos: Position,
    _health: Health,
    attack: Attack,
    unit_pos: UnitPos,
    unit_hp: UnitHp,
    unit_alive: UnitAlive,
    grid_merged_count: GridMergedCount,
    grid_merged: GridMerged,
    grid_overflow: GridOverflow,
):
    best = -1
    best_d2 = 1.0e30
    if grid_overflow[0] != 0:
        for slot in range(len(unit_alive)):
            if unit_alive[slot] == 0:
                continue
            if unit_hp[slot] <= 0.0:
                continue
            dx = unit_pos[slot, 0] - pos.x
            dy = unit_pos[slot, 1] - pos.y
            d2 = dx * dx + dy * dy
            if d2 < best_d2 or (d2 == best_d2 and slot < best):
                best_d2 = d2
                best = slot
        attack.target = best
        return
    # 8.0, 16, and 128.0 are GRID_CELL, GRID_DIM, and WORLD_SIZE.
    cx = int(pos.x / 8.0)
    cy = int(pos.y / 8.0)
    if cx < 0:
        cx = 0
    if cy < 0:
        cy = 0
    if cx >= 16:
        cx = 15
    if cy >= 16:
        cy = 15
    for radius in range(16):
        for oy in range(-radius, radius + 1):
            for ox in range(-radius, radius + 1):
                ax = ox
                if ax < 0:
                    ax = -ax
                ay = oy
                if ay < 0:
                    ay = -ay
                if radius > 0 and ax != radius and ay != radius:
                    continue
                gx = cx + ox
                gy = cy + oy
                if gx < 0 or gy < 0 or gx >= 16 or gy >= 16:
                    continue
                home = gy * 16 + gx
                n = grid_merged_count[home]
                if n > 4096:
                    n = 4096
                for item in range(n):
                    pick = grid_merged[home, item]
                    pdx = unit_pos[pick, 0] - pos.x
                    pdy = unit_pos[pick, 1] - pos.y
                    pd2 = pdx * pdx + pdy * pdy
                    if pd2 < best_d2 or (pd2 == best_d2 and pick < best):
                        best_d2 = pd2
                        best = pick
        x0 = float(cx - radius) * 8.0
        y0 = float(cy - radius) * 8.0
        x1 = float(cx + radius + 1) * 8.0
        y1 = float(cy + radius + 1) * 8.0
        if x0 < 0.0:
            x0 = 0.0
        if y0 < 0.0:
            y0 = 0.0
        if x1 > 128.0:
            x1 = 128.0
        if y1 > 128.0:
            y1 = 128.0
        limit = 1.0e30
        if x0 > 0.0:
            left = pos.x - x0
            if left < limit:
                limit = left
        if x1 < 128.0:
            right = x1 - pos.x
            if right < limit:
                limit = right
        if y0 > 0.0:
            down = pos.y - y0
            if down < limit:
                limit = down
        if y1 < 128.0:
            up = y1 - pos.y
            if up < limit:
                limit = up
        if best >= 0 and best_d2 < limit * limit:
            break
    attack.target = best


@system(group="move", domain=ENTITY_ROWS, query=exact(Unit, Position, Health))
def sk_move_units(
    unit: Unit,
    pos: Position,
    _health: Health,
    params_f: ParamsF,
    unit_pos: UnitPos,
):
    slot = unit.slot
    vx_i = (slot % 7) - 3
    vy_i = ((slot * 3) % 5) - 2
    pos.x = pos.x + float(vx_i) * params_f[2]
    pos.y = pos.y + float(vy_i) * params_f[2]
    if pos.x >= params_f[0]:
        pos.x = pos.x - params_f[0]
    if pos.x < 0.0:
        pos.x = pos.x + params_f[0]
    if pos.y >= params_f[0]:
        pos.y = pos.y - params_f[0]
    if pos.y < 0.0:
        pos.y = pos.y + params_f[0]
    unit_pos[slot, 0] = pos.x
    unit_pos[slot, 1] = pos.y


@system(group="move", domain=ENTITY_ROWS, query=exact(Unit, Position, Health, Attack))
def sk_move_attackers(
    _unit: Unit,
    pos: Position,
    _health: Health,
    attack: Attack,
    params_f: ParamsF,
    unit_pos: UnitPos,
    unit_alive: UnitAlive,
):
    target = attack.target
    if target < 0:
        return
    if unit_alive[target] == 0:
        return
    dx = unit_pos[target, 0] - pos.x
    dy = unit_pos[target, 1] - pos.y
    d2 = dx * dx + dy * dy
    if d2 > 1.0e-6:
        inv = 1.0 / sqrt(d2 + 1.0e-6)
        pos.x = pos.x + dx * inv * params_f[1]
        pos.y = pos.y + dy * inv * params_f[1]


@system(group="damage", domain=ENTITY_ROWS, query=exact(Unit, Position, Health, Attack))
def sk_attack(
    _unit: Unit,
    pos: Position,
    _health: Health,
    attack: Attack,
    params_i: ParamsI,
    unit_pos: UnitPos,
    unit_alive: UnitAlive,
    unit_damage: UnitDamage,
):
    if attack.cooldown > 0:
        attack.cooldown = attack.cooldown - 1
        return
    target = attack.target
    if target < 0:
        return
    if unit_alive[target] == 0:
        return
    dx = unit_pos[target, 0] - pos.x
    dy = unit_pos[target, 1] - pos.y
    d2 = dx * dx + dy * dy
    reach = attack.reach
    if d2 <= reach * reach:
        atomic_add(unit_damage, target, attack.damage)
        attack.cooldown = params_i[8]


@system(group="damage", domain=ENTITY_ROWS, query=exact(Unit, Position, Health))
def sk_apply_damage(
    unit: Unit,
    _pos: Position,
    health: Health,
    unit_hp: UnitHp,
    unit_damage: UnitDamage,
):
    slot = unit.slot
    health.hp = health.hp - unit_damage[slot]
    unit_hp[slot] = health.hp
    unit_damage[slot] = 0.0


@system(group="despawn", domain=ENTITY_ROWS, query=exact(Unit, Position, Health))
def sk_despawn(
    unit: Unit,
    _pos: Position,
    health: Health,
    counters: Counters,
    unit_hp: UnitHp,
    unit_alive: UnitAlive,
    unit_free: UnitFree,
    unit_free_count: UnitFreeCount,
):
    if health.hp <= 0.0:
        slot = unit.slot
        unit_alive[slot] = 0
        unit_hp[slot] = 0.0
        atomic_add(counters, 4, -1)
        atomic_add(counters, 5, 1)
        release_slot(unit_free, unit_free_count, slot)
        destroy_entity()


@system(group="despawn", domain=ENTITY_ROWS, query=exact(SpawnController))
def sk_record(
    controller: SpawnController,
    counters: Counters,
    trace_entity: TraceEntity,
    trace_attackers: TraceAttackers,
    trace_units: TraceUnits,
):
    idx = counters[0] - 1
    if idx < 0:
        return
    if idx >= len(trace_entity):
        return
    controller.tick = idx
    trace_attackers[idx] = counters[3]
    trace_units[idx] = counters[4]
    trace_entity[idx] = counters[3] + counters[4]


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


def memory_sample(exe) -> dict[str, int | None]:
    stats = exe.memory_stats()
    free_bytes = int(stats["gpu_device_free_bytes"])
    total_bytes = int(stats["gpu_device_total_bytes"])
    used_bytes = total_bytes - free_bytes
    if used_bytes < 0:
        used_bytes = 0
    rss = stats.get("cpu_rss_bytes")
    if rss is None:
        rss = process_rss_bytes()
    return {
        "cpu_rss_bytes": None if rss is None else int(rss),
        "gpu_used_bytes": used_bytes,
        "gpu_free_bytes": free_bytes,
        "gpu_total_bytes": total_bytes,
    }


def build_executable(steps: int):
    sim = Simulation("unit_skirmish")
    sim.register(SpawnController, Spawner, Unit, Position, Health, Attack)
    sim.add_system(sk_spawn_one)
    sim.add_system(sk_reset_grid)
    sim.add_system(sk_bin)
    sim.add_system(sk_select)
    sim.add_system(sk_move_units)
    sim.add_system(sk_move_attackers)
    sim.add_system(sk_attack)
    sim.add_system(sk_apply_damage)
    sim.add_system(sk_despawn)
    sim.add_system(sk_record)

    world = sim.world()
    world.declare_archetype((SpawnController,), capacity=1, growth_enabled=False)
    world.declare_archetype(
        (Spawner,),
        capacity=SPAWN_ATTACKERS_PER_STEP + SPAWN_UNITS_PER_STEP,
        growth_enabled=False,
    )
    world.declare_archetype(
        (Unit, Position, Health, Attack),
        capacity=ATTACKER_CAPACITY,
        growth_enabled=False,
    )
    world.declare_archetype((Unit, Position, Health), capacity=UNIT_CAPACITY, growth_enabled=False)
    world.enable_gpu_archetype_mutation(
        entity_capacity=1 + SPAWN_ATTACKERS_PER_STEP + SPAWN_UNITS_PER_STEP + ATTACKER_CAPACITY + UNIT_CAPACITY,
        command_capacity=ATTACKER_CAPACITY + UNIT_CAPACITY,
        allocation="block",
    )
    world.configure_gpu_storage(grow_enabled=False)
    world.configure_compaction(every_n_steps=0, compact_if_holes=False, shrink_enabled=False)
    world.configure_paging(enabled=False)
    world.gpu_direct_spawn = True

    world.create_buffer(
        "sk_params_i",
        np.asarray(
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
                GRID_DIM,
                GRID_MERGED_MAX,
            ],
            dtype=np.int32,
        ),
    )
    world.create_buffer(
        "sk_params_f",
        np.asarray(
            [
                WORLD_SIZE,
                ATTACKER_SPEED,
                UNIT_SPEED,
                ATTACK_RANGE,
                ATTACK_DAMAGE,
                ATTACKER_HP,
                UNIT_HP,
                DT,
                GRID_CELL,
            ],
            dtype=np.float32,
        ),
    )
    world.create_buffer("sk_counters", np.zeros((6,), dtype=np.int32))
    world.create_buffer("sk_attacker_free", np.zeros((ATTACKER_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_attacker_free_count", np.asarray([0], dtype=np.int32))
    world.create_buffer("sk_unit_free", np.zeros((UNIT_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_unit_free_count", np.asarray([0], dtype=np.int32))
    world.create_buffer("sk_unit_pos", np.zeros((UNIT_CAPACITY, 2), dtype=np.float32))
    world.create_buffer("sk_unit_hp", np.zeros((UNIT_CAPACITY,), dtype=np.float32))
    world.create_buffer("sk_unit_alive", np.zeros((UNIT_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_unit_damage", np.zeros((UNIT_CAPACITY,), dtype=np.float32))
    world.create_buffer("sk_grid_merged_count", np.zeros((GRID_CELLS,), dtype=np.int32))
    world.create_buffer("sk_grid_merged", np.zeros((GRID_CELLS, GRID_MERGED_MAX), dtype=np.int32))
    world.create_buffer("sk_grid_overflow", np.zeros((1,), dtype=np.int32))
    world.create_buffer("sk_trace_entity", np.zeros((steps,), dtype=np.int32))
    world.create_buffer("sk_trace_attackers", np.zeros((steps,), dtype=np.int32))
    world.create_buffer("sk_trace_units", np.zeros((steps,), dtype=np.int32))
    for index in range(SPAWN_ATTACKERS_PER_STEP):
        world.spawn(Spawner(kind=1, index=index))
    for index in range(SPAWN_UNITS_PER_STEP):
        world.spawn(Spawner(kind=2, index=index))
    world.spawn(SpawnController(tick=0))
    return sim.compile()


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


def _bind_structural_gate(world) -> None:
    def gate(stage) -> bool:
        name = stage.get("name")
        if name == "spawn" or name == "despawn":
            return False
        return True

    world.structural_apply_gate = gate


def _materialize_profile(exe, boundaries: list[int], rows: list[dict]) -> float:
    started = time.perf_counter()
    pending = list(getattr(exe, "_pending_profile_events", []))
    exe._pending_profile_events = []
    cursor = 0
    spawner_live = SPAWN_ATTACKERS_PER_STEP + SPAWN_UNITS_PER_STEP
    for row, end in zip(rows, boundaries):
        totals: dict[str, float] = {}
        for stage, start_event, end_event in pending[cursor:end]:
            end_event.synchronize()
            elapsed = gpu_ops.event_elapsed_s(start_event, end_event)
            name = stage["name"]
            totals[name] = totals.get(name, 0.0) + elapsed
            exe._record_stage_time(stage, elapsed)
        cursor = end
        delta = {name: totals.get(name, 0.0) for name in PROFILE_STAGE_NAMES}
        extra = sum(
            value
            for name, value in totals.items()
            if name not in delta and name not in TARGET_PART_NAMES
        )
        row["attacker_live"] = row["attacker_count"]
        row["unit_live"] = row["unit_count"]
        row["spawner_live"] = spawner_live
        for name, value in delta.items():
            row[f"{name}_kernel_s"] = value
        for name in TARGET_PART_NAMES:
            row[f"{name}_kernel_s"] = totals.get(name, 0.0)
        row["total_kernel_s"] = sum(delta.values()) + extra
        row["metrics_capture_s"] = 0.0
    if rows:
        rows[-1]["metrics_capture_s"] = time.perf_counter() - started
    return float(rows[-1]["metrics_capture_s"]) if rows else 0.0


def _profile_means(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    means = {}
    for name in PROFILE_FIELDS:
        if not name.endswith("_s") and name != "metrics_capture_s":
            continue
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        if values:
            means[f"{name}_mean"] = sum(values) / len(values)
    return means


def run(steps: int, csv_path: Path, profile_runtime: bool = False) -> dict:
    exe = build_executable(steps)
    _bind_structural_gate(exe.world)
    if profile_runtime:
        exe.enable_profiling(True)
    rows: list[dict] = []
    cumulative = 0.0
    profile_boundaries: list[int] = []
    started = time.perf_counter()
    for frame in range(1, steps + 1):
        step_started = time.perf_counter()
        exe.step(1)
        gpu_ops.device_synchronize()
        if exe.consume_structural_if_pending("despawn"):
            gpu_ops.device_synchronize()
        wall_step_s = time.perf_counter() - step_started
        cumulative += wall_step_s
        append_row(rows, frame, wall_step_s, cumulative, memory_sample(exe))
        if profile_runtime:
            profile_boundaries.append(len(exe._pending_profile_events))
            device_pool = exe.pools.get("device_pool")
            if device_pool is not None:
                rows[-1]["gpu_pool_used_bytes"] = int(device_pool.used_bytes())
                rows[-1]["gpu_pool_reserved_bytes"] = int(device_pool.total_bytes())
            rows[-1]["metrics_capture_s"] = 0.0
    wall_s = time.perf_counter() - started

    snapshot = exe.snapshot(
        buffers=("sk_trace_entity", "sk_trace_attackers", "sk_trace_units", "sk_counters")
    )
    entity = np.asarray(snapshot["buffers"]["sk_trace_entity"]).reshape(-1)
    attackers = np.asarray(snapshot["buffers"]["sk_trace_attackers"]).reshape(-1)
    units = np.asarray(snapshot["buffers"]["sk_trace_units"]).reshape(-1)
    counters = np.asarray(snapshot["buffers"]["sk_counters"]).reshape(-1)
    for index, row in enumerate(rows):
        row["entity_count"] = int(entity[index])
        row["attacker_count"] = int(attackers[index])
        row["unit_count"] = int(units[index])
    if profile_runtime:
        _materialize_profile(exe, profile_boundaries, rows)
    fieldnames = CSV_FIELDS + PROFILE_FIELDS if profile_runtime else CSV_FIELDS
    write_csv(csv_path, rows, fieldnames)

    final_entity = int(rows[-1]["entity_count"]) if rows else 0
    report = {
        "implementation": "strata",
        "profile_runtime": profile_runtime,
        "steps": steps,
        "attacker_capacity": ATTACKER_CAPACITY,
        "unit_capacity": UNIT_CAPACITY,
        "spawn_attackers_per_step": SPAWN_ATTACKERS_PER_STEP,
        "spawn_units_per_step": SPAWN_UNITS_PER_STEP,
        "dt": DT,
        "seed": SEED,
        "csv_path": str(csv_path),
        "entity_count": final_entity,
        "attacker_count": int(rows[-1]["attacker_count"]) if rows else 0,
        "unit_count": int(rows[-1]["unit_count"]) if rows else 0,
        "kills": int(counters[5]) if counters.size else 0,
        "simulation_wall_s": wall_s,
        "simulation_fps": (steps * DT / wall_s) if wall_s > 0.0 else 0.0,
        "step_fps": (steps / wall_s) if wall_s > 0.0 else 0.0,
    }
    if profile_runtime:
        report.update(_profile_means(rows))
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Strata unit skirmish benchmark.")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parent / "results" / "strata.csv")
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
    report = run(args.steps, args.csv, profile_runtime=args.profile_runtime)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
