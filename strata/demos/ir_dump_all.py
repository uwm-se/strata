#!/usr/bin/env python3
"""Dump Strata IR at multiple levels (separate layers, not unified).

Writes under <out-dir>/<scenario>/:

  ir_levels.json              - index of all layers + runtime order
  L1_system_ir/<system>.json  - SystemIR
  L2_memory_plan/             - MemoryPlanIR (+ stages/<group>.json)
  L3_storage_ir/              - StoragePlanIR, policy, init_ops (+ stages/)
  L4_execution_plan/          - schedule + compiled_plan glue
  L5_cuda/*.cu                - CUDA from L1 only

Optional: --unified also writes cuda/unified_module.cu.

Usage (from repo root):
  python strata/demos/ir_dump_all.py
  python strata/demos/ir_dump_all.py --out-dir strata/demos/out/ir_dump
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from strata import ENTITY_ROWS, Simulation, exact, system
from strata.demos._shared.eval_defaults import GPU_STRUCTURAL_ALLOCATION
from strata.demos.ecs_lifecycle import (
    Health,
    Position,
    Velocity,
    accelerate,
    damage,
    promote,
    replicate,
)
from strata.demos.ir_dump_lib import dump_scenario, write_root_manifest
from strata.demos.particle_fountain import dsl as pf

EMITTER_SIGNATURE = pf.EMITTER_SIGNATURE
PARTICLE_SIGNATURE = pf.PARTICLE_SIGNATURE
Emitter = pf.Emitter
FountainParams = pf.FountainParams
ParticleFountainConfig = pf.ParticleFountainConfig
ParticleLife = pf.ParticleLife
ParticleStyle = pf.ParticleStyle
PfPosition = pf.Position
PfVelocity = pf.Velocity
_effective_command_capacity = pf._effective_command_capacity
_effective_entity_capacity = pf._effective_entity_capacity
_effective_particle_max = pf._effective_particle_max
_emitter_batches = pf._emitter_batches
_particle_table_initial_capacity = pf._particle_table_initial_capacity
emit_particles = pf.emit_particles
simulate_particles = pf.simulate_particles


def build_ecs_lifecycle_sim(*, paging_budget: int | None = None, command_capacity: int = 128):
    sim = Simulation("ecs_lifecycle")
    sim.register(Position, Health, Velocity)
    if paging_budget is not None:
        sim.configure_paging(
            enabled=True,
            automatic=False,
            device_budget_bytes=paging_budget,
            pin_host=False,
        )
    w = sim.world()
    w.declare_archetype((Position,), capacity=64)
    w.declare_archetype((Position, Health), capacity=64)
    w.declare_archetype((Position, Health, Velocity), capacity=64)
    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=command_capacity,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    for fn in (promote, accelerate, damage, replicate):
        sim.add_system(fn)
    for x in (0.0, 1.0, 3.0, 6.0):
        w.spawn(Position(x=x, y=0.0))
    return sim, (promote, accelerate, damage, replicate)


def build_ecs_lifecycle_overview_sim():
    """DSL overview example: automatic paging, implicit grow + compaction."""
    sim = Simulation("ecs_lifecycle_overview")
    sim.register(Position, Health, Velocity)
    w = sim.world()
    w.declare_archetype((Position,), capacity=64)
    w.declare_archetype((Position, Health), capacity=64)
    w.declare_archetype((Position, Health, Velocity), capacity=64)
    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=128,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    for fn in (promote, accelerate, damage, replicate):
        sim.add_system(fn)
    for x in (0.0, 1.0, 3.0, 6.0):
        w.spawn(Position(x=x, y=0.0))
    return sim, (promote, accelerate, damage, replicate)


def build_ecs_lifecycle_minimal_sim():
    sim = Simulation("ecs_lifecycle_minimal")
    sim.register(Position, Health)
    w = sim.world()
    w.declare_archetype((Position,), capacity=64)
    w.declare_archetype((Position, Health), capacity=64)
    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=128,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    systems = (promote, damage, replicate)
    for fn in systems:
        sim.add_system(fn)
    return sim, systems


def build_minimal_inc_sim(*, paging_budget: int | None = 256):
    sim = Simulation("minimal_inc")
    sim.register(Position, Health)
    if paging_budget is not None:
        sim.configure_paging(
            enabled=True,
            automatic=False,
            device_budget_bytes=paging_budget,
            pin_host=False,
        )
    sim.add_system(promote)
    w = sim.world()
    w.declare_archetype((Position,), capacity=4)
    # promote calls add_component(Health); GPU codegen requires the destination archetype up front.
    w.declare_archetype((Position, Health), capacity=4)
    w.enable_gpu_archetype_mutation(
        entity_capacity=8,
        command_capacity=16,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    w.spawn(Position(x=0.0, y=0.0))
    return sim, (promote,)


def build_particle_fountain_sim(*, storage_grow: bool = False, paging_budget: int | None = None):
    config = ParticleFountainConfig(
        particle_count=64,
        emitter_count=8,
        command_capacity=64,
        storage_grow_enabled=storage_grow,
        particle_max_capacity=256 if storage_grow else 0,
    )
    sim = Simulation("particle_fountain")
    sim.register(PfPosition, PfVelocity, ParticleLife, ParticleStyle, Emitter, FountainParams)
    if paging_budget is not None:
        sim.configure_paging(
            enabled=True,
            automatic=False,
            device_budget_bytes=paging_budget,
            pin_host=False,
        )
    sim.add_system(emit_particles)
    sim.add_system(simulate_particles)

    w = sim.world()
    particle_initial = _particle_table_initial_capacity(config)
    particle_max = _effective_particle_max(config)
    if storage_grow and particle_max > particle_initial:
        w.declare_archetype(
            PARTICLE_SIGNATURE,
            capacity=particle_initial,
            max_capacity=particle_max,
            growth_enabled=True,
            growth_factor=config.storage_growth_factor,
        )
    else:
        w.declare_archetype(PARTICLE_SIGNATURE, capacity=particle_initial)
    w.declare_archetype(EMITTER_SIGNATURE, capacity=config.emitter_count, growth_enabled=False)
    w.enable_gpu_archetype_mutation(
        entity_capacity=_effective_entity_capacity(config),
        command_capacity=_effective_command_capacity(config),
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    if storage_grow:
        w.configure_gpu_storage(
            grow_enabled=True,
            growth_factor=config.storage_growth_factor,
            max_capacity=particle_max,
        )
    w.set_resource(
        FountainParams(
            dt=np.float32(config.dt),
            gravity=np.float32(config.gravity),
            emitter_x=np.float32(config.emitter_x),
            emitter_y=np.float32(config.emitter_y),
            floor_y=np.float32(config.floor_y),
            velocity_x_min=np.float32(config.velocity_x_min),
            velocity_x_max=np.float32(config.velocity_x_max),
        )
    )
    w.spawn_many(_emitter_batches(config))
    return sim, (emit_particles, simulate_particles)


SCENARIOS = [
    (
        "ecs_lifecycle_minimal",
        "promote / damage / replicate (3 systems, no paging)",
        lambda: build_ecs_lifecycle_minimal_sim(),
    ),
    (
        "ecs_lifecycle_overview",
        "DSL overview: full lifecycle, automatic paging, implicit grow/compaction",
        lambda: build_ecs_lifecycle_overview_sim(),
    ),
    (
        "ecs_lifecycle_full",
        "full lifecycle: promote / accelerate / damage / replicate",
        lambda: build_ecs_lifecycle_sim(paging_budget=None),
    ),
    (
        "ecs_lifecycle_paging",
        "full lifecycle with device_budget_bytes=8192 (memory prefetch IR)",
        lambda: build_ecs_lifecycle_sim(paging_budget=8192),
    ),
    (
        "minimal_promote",
        "single-system promote (add Health) baseline",
        lambda: build_minimal_inc_sim(paging_budget=None),
    ),
    (
        "minimal_promote_paging",
        "promote with paging budget 256",
        lambda: build_minimal_inc_sim(paging_budget=256),
    ),
    (
        "minimal_replicate_storage_grow",
        "replicate with bounded table growth + spawn",
        lambda: _build_minimal_inc_grow(),
    ),
    (
        "particle_fountain",
        "emit + simulate particle fountain (baseline capacities)",
        lambda: build_particle_fountain_sim(storage_grow=False),
    ),
    (
        "particle_fountain_paging",
        "particle fountain with paging budget 1MiB",
        lambda: build_particle_fountain_sim(storage_grow=False, paging_budget=1 << 20),
    ),
    (
        "particle_fountain_storage_grow",
        "particle fountain with dynamic storage growth",
        lambda: build_particle_fountain_sim(storage_grow=True),
    ),
]


def _build_minimal_inc_grow():
    sim = Simulation("minimal_inc_grow")
    sim.register(Position)
    sim.add_system(replicate)
    w = sim.world()
    w.declare_archetype((Position,), capacity=4, max_capacity=16, growth_enabled=True)
    w.enable_gpu_archetype_mutation(
        entity_capacity=8,
        command_capacity=32,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    w.configure_gpu_storage(grow_enabled=True, growth_factor=2.0, max_capacity=32)
    w.spawn(Position(x=0.0, y=0.0))
    return sim, (replicate,)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Dump all Strata IR outputs and CUDA.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("strata/demos/out/ir_dump"),
        help="Root output directory.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Dump only these scenario ids (default: all).",
    )
    parser.add_argument(
        "--skip-cuda",
        action="store_true",
        help="Skip CUDA generation (IR/plan JSON only).",
    )
    parser.add_argument(
        "--unified",
        action="store_true",
        help="Also emit optional cuda/unified_module.cu (off by default; use multi-level dirs).",
    )
    args = parser.parse_args(argv)
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    selected = {s[0] for s in SCENARIOS}
    if args.scenarios:
        selected = set(args.scenarios)
        unknown = selected - {s[0] for s in SCENARIOS}
        if unknown:
            raise SystemExit(f"Unknown scenario(s): {', '.join(sorted(unknown))}")

    root_entries = []
    for scenario_id, description, builder in SCENARIOS:
        if scenario_id not in selected:
            continue
        print(f"Dumping {scenario_id}...")
        sim, systems = builder()
        out_dir = dump_scenario(
            scenario_id=scenario_id,
            sim=sim,
            systems=systems,
            out_root=out_root,
            description=description,
            write_cuda=not args.skip_cuda,
            write_unified=args.unified,
        )
        manifest = json_load(out_dir / "manifest.json")
        root_entries.append(
            {
                "id": scenario_id,
                "description": description,
                "path": str(out_dir.relative_to(out_root)),
                "cuda_files": len(manifest.get("cuda", [])),
                "cuda_error": manifest.get("cuda_error"),
            }
        )
        if manifest.get("cuda_error"):
            print(f"  warning: CUDA not written: {manifest['cuda_error']}")

    write_root_manifest(out_root, root_entries)
    print(f"\nWrote {len(root_entries)} scenario(s) under: {out_root}")
    print(f"Root manifest: {out_root / 'manifest.json'}")
    return 0


def json_load(path: Path) -> dict:
    import json

    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
