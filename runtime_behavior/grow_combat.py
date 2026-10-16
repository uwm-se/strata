"""Combat simulation with growable attacker and unit tables.

``unit_skirmish/strata.py`` keeps those tables at full capacity. This runner
reuses that simulation and starts the two tables small so growth can fire.
Spawn-slot buffers stay at the full combat capacities.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from runtime_behavior.observe import write_csv
from strata.backends import gpu_ops

GROWTH_FIELDS = (
    "frame",
    "wall_step_s",
    "cumulative_wall_time_s",
    "entity_count",
    "attacker_count",
    "unit_count",
    "attacker_capacity",
    "unit_capacity",
    "attacker_initial_capacity",
    "unit_initial_capacity",
)

DEFAULT_CSV = Path(__file__).resolve().parent / "logs" / "combat_growth.csv"
_INITIAL_FLOOR = 256
_GROWTH_FACTOR = 1.25


def _load_combat():
    path = _REPO / "unit_skirmish" / "strata.py"
    spec = importlib.util.spec_from_file_location("combat_strata_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _initial_capacity(max_capacity: int) -> int:
    return max(_INITIAL_FLOOR, int(max_capacity) // 64)


def build_executable(combat, steps: int, *, attacker_initial: int, unit_initial: int):
    sim = combat.Simulation("combat_growth")
    sim.register(
        combat.SpawnController,
        combat.Spawner,
        combat.Unit,
        combat.Position,
        combat.Health,
        combat.Attack,
    )
    sim.add_system(combat.sk_spawn_one)
    sim.add_system(combat.sk_reset_grid)
    sim.add_system(combat.sk_bin)
    sim.add_system(combat.sk_select)
    sim.add_system(combat.sk_move_units)
    sim.add_system(combat.sk_move_attackers)
    sim.add_system(combat.sk_attack)
    sim.add_system(combat.sk_apply_damage)
    sim.add_system(combat.sk_despawn)
    sim.add_system(combat.sk_record)

    world = sim.world()
    world.declare_archetype((combat.SpawnController,), capacity=1, growth_enabled=False)
    world.declare_archetype(
        (combat.Spawner,),
        capacity=combat.SPAWN_ATTACKERS_PER_STEP + combat.SPAWN_UNITS_PER_STEP,
        growth_enabled=False,
    )
    attacker = world.declare_archetype(
        (combat.Unit, combat.Position, combat.Health, combat.Attack),
        capacity=int(attacker_initial),
        max_capacity=combat.ATTACKER_CAPACITY,
        growth_enabled=True,
        growth_factor=_GROWTH_FACTOR,
    )
    unit = world.declare_archetype(
        (combat.Unit, combat.Position, combat.Health),
        capacity=int(unit_initial),
        max_capacity=combat.UNIT_CAPACITY,
        growth_enabled=True,
        growth_factor=_GROWTH_FACTOR,
    )
    world.enable_gpu_archetype_mutation(
        entity_capacity=1
        + combat.SPAWN_ATTACKERS_PER_STEP
        + combat.SPAWN_UNITS_PER_STEP
        + combat.ATTACKER_CAPACITY
        + combat.UNIT_CAPACITY,
        command_capacity=combat.ATTACKER_CAPACITY + combat.UNIT_CAPACITY,
        allocation="block",
    )
    world.configure_gpu_storage(
        grow_enabled=True,
        growth_factor=_GROWTH_FACTOR,
        max_capacity=combat.ATTACKER_CAPACITY + combat.UNIT_CAPACITY + 1,
        check_fixed_capacity=False,
    )
    world.configure_compaction(every_n_steps=0, compact_if_holes=False, shrink_enabled=False)
    world.configure_paging(enabled=False)
    world.gpu_direct_spawn = True

    world.create_buffer(
        "sk_params_i",
        np.asarray(
            [
                combat.ATTACKER_CAPACITY,
                combat.UNIT_CAPACITY,
                combat.SPAWN_ATTACKERS_PER_STEP,
                combat.SPAWN_UNITS_PER_STEP,
                combat.ATTACKER_CAPACITY,
                combat.UNIT_CAPACITY,
                combat.SEED,
                combat.SEED + 1000,
                combat.ATTACK_COOLDOWN,
                combat.GRID_DIM,
                combat.GRID_MERGED_MAX,
            ],
            dtype=np.int32,
        ),
    )
    world.create_buffer(
        "sk_params_f",
        np.asarray(
            [
                combat.WORLD_SIZE,
                combat.ATTACKER_SPEED,
                combat.UNIT_SPEED,
                combat.ATTACK_RANGE,
                combat.ATTACK_DAMAGE,
                combat.ATTACKER_HP,
                combat.UNIT_HP,
                combat.DT,
                combat.GRID_CELL,
            ],
            dtype=np.float32,
        ),
    )
    world.create_buffer("sk_counters", np.zeros((6,), dtype=np.int32))
    world.create_buffer("sk_attacker_free", np.zeros((combat.ATTACKER_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_attacker_free_count", np.asarray([0], dtype=np.int32))
    world.create_buffer("sk_unit_free", np.zeros((combat.UNIT_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_unit_free_count", np.asarray([0], dtype=np.int32))
    world.create_buffer("sk_unit_pos", np.zeros((combat.UNIT_CAPACITY, 2), dtype=np.float32))
    world.create_buffer("sk_unit_hp", np.zeros((combat.UNIT_CAPACITY,), dtype=np.float32))
    world.create_buffer("sk_unit_alive", np.zeros((combat.UNIT_CAPACITY,), dtype=np.int32))
    world.create_buffer("sk_unit_damage", np.zeros((combat.UNIT_CAPACITY,), dtype=np.float32))
    world.create_buffer("sk_grid_merged_count", np.zeros((combat.GRID_CELLS,), dtype=np.int32))
    world.create_buffer("sk_grid_merged", np.zeros((combat.GRID_CELLS, combat.GRID_MERGED_MAX), dtype=np.int32))
    world.create_buffer("sk_grid_overflow", np.zeros((1,), dtype=np.int32))
    world.create_buffer("sk_trace_entity", np.zeros((steps,), dtype=np.int32))
    world.create_buffer("sk_trace_attackers", np.zeros((steps,), dtype=np.int32))
    world.create_buffer("sk_trace_units", np.zeros((steps,), dtype=np.int32))
    for index in range(combat.SPAWN_ATTACKERS_PER_STEP):
        world.spawn(combat.Spawner(kind=1, index=index))
    for index in range(combat.SPAWN_UNITS_PER_STEP):
        world.spawn(combat.Spawner(kind=2, index=index))
    world.spawn(combat.SpawnController(tick=0))
    return sim.compile(), attacker, unit


def _bind_structural_gate(world) -> None:
    def gate(stage) -> bool:
        name = stage.get("name")
        return name != "spawn" and name != "despawn"

    world.structural_apply_gate = gate


def _capacity(world, arch_id: int) -> int:
    for arch in world.archetypes.values():
        if int(arch.id) == int(arch_id):
            return int(arch.capacity)
    raise KeyError(f"archetype {arch_id} disappeared during the run")


def run(
    steps: int,
    csv_path: Path = DEFAULT_CSV,
    *,
    attacker_initial: int | None = None,
    unit_initial: int | None = None,
) -> dict:
    steps = int(steps)
    csv_path = Path(csv_path)
    if steps < 1:
        raise ValueError("steps must be positive")
    combat = _load_combat()
    attacker_initial = _initial_capacity(combat.ATTACKER_CAPACITY) if attacker_initial is None else int(attacker_initial)
    unit_initial = _initial_capacity(combat.UNIT_CAPACITY) if unit_initial is None else int(unit_initial)
    exe, attacker, unit = build_executable(
        combat,
        steps,
        attacker_initial=attacker_initial,
        unit_initial=unit_initial,
    )
    _bind_structural_gate(exe.world)
    attacker_id = int(attacker.id)
    unit_id = int(unit.id)

    rows: list[dict] = []
    cumulative = 0.0
    for frame in range(1, steps + 1):
        started = time.perf_counter()
        exe.step(1)
        gpu_ops.device_synchronize()
        if exe.consume_structural_if_pending("despawn"):
            gpu_ops.device_synchronize()
        wall_step_s = time.perf_counter() - started
        cumulative += wall_step_s
        rows.append(
            {
                "frame": frame,
                "wall_step_s": wall_step_s,
                "cumulative_wall_time_s": cumulative,
                "entity_count": 0,
                "attacker_count": 0,
                "unit_count": 0,
                "attacker_capacity": _capacity(exe.world, attacker_id),
                "unit_capacity": _capacity(exe.world, unit_id),
                "attacker_initial_capacity": attacker_initial,
                "unit_initial_capacity": unit_initial,
            }
        )

    snapshot = exe.snapshot(
        buffers=("sk_trace_entity", "sk_trace_attackers", "sk_trace_units")
    )
    entity = np.asarray(snapshot["buffers"]["sk_trace_entity"]).reshape(-1)
    attackers = np.asarray(snapshot["buffers"]["sk_trace_attackers"]).reshape(-1)
    units = np.asarray(snapshot["buffers"]["sk_trace_units"]).reshape(-1)
    for index, row in enumerate(rows):
        row["entity_count"] = int(entity[index])
        row["attacker_count"] = int(attackers[index])
        row["unit_count"] = int(units[index])
    write_csv(csv_path, rows, GROWTH_FIELDS)
    return {
        "demo": "combat",
        "behavior": "growable_tables",
        "steps": steps,
        "attacker_initial_capacity": attacker_initial,
        "attacker_max_capacity": int(combat.ATTACKER_CAPACITY),
        "unit_initial_capacity": unit_initial,
        "unit_max_capacity": int(combat.UNIT_CAPACITY),
        "attacker_capacity_end": int(rows[-1]["attacker_capacity"]) if rows else attacker_initial,
        "unit_capacity_end": int(rows[-1]["unit_capacity"]) if rows else unit_initial,
        "csv_path": str(csv_path),
    }


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Log combat archetype growth over simulation steps.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--attacker-initial", type=int, default=None)
    parser.add_argument("--unit-initial", type=int, default=None)
    args = parser.parse_args(argv)
    print(json.dumps(run(
        args.steps,
        args.csv,
        attacker_initial=args.attacker_initial,
        unit_initial=args.unit_initial,
    ), indent=2))


if __name__ == "__main__":
    main()
