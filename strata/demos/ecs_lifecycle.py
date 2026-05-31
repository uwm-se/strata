"""GPU ECS lifecycle demo for Strata (spawn / add / remove / destroy on device)."""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strata.demos._shared.eval_defaults import GPU_STRUCTURAL_ALLOCATION
from strata import (
    ENTITY_ROWS,
    Simulation,
    add_component,
    component,
    destroy_entity,
    exact,
    f32,
    remove_component,
    spawn_entity,
    system,
)


@component
class Position:
    x: f32
    y: f32


@component
class Health:
    hp: f32


@component
class Velocity:
    vx: f32
    vy: f32


@system(group="promote", domain=ENTITY_ROWS, query=exact(Position))
def promote(pos: Position):
    if pos.x < 2.0:
        add_component(Health(hp=5.0))


@system(group="accelerate", domain=ENTITY_ROWS, query=exact(Position, Health))
def accelerate(pos: Position, health: Health):
    # Migrate (Position, Health) -> (Position, Health, Velocity) via add_component.
    if health.hp >= 3.0:
        add_component(Velocity(vx=1.0, vy=0.5))


@system(group="damage", domain=ENTITY_ROWS, query=exact(Position, Health))
def damage(pos: Position, health: Health):
    pos.x += 1.0
    health.hp -= 1.0
    if health.hp <= 0.0:
        remove_component(Health)


@system(group="replicate", domain=ENTITY_ROWS, query=exact(Position))
def replicate(pos: Position):
    if pos.x < 4.0:
        spawn_entity(Position(x=pos.x + 10.0, y=pos.y + 1.0))
    if pos.x > 7.0:
        destroy_entity()


def _archetype_live_count(arch) -> int:
    if arch.live_count_gpu is not None:
        return int(arch.live_count_gpu.get()[0])
    return int(arch.size)


def print_archetype_live(world, label: str):
    print(f"--- {label} ---")
    print(f"archetype tables defined: {len(world.archetypes)}")
    for sig, arch in sorted(world.archetypes.items(), key=lambda item: item[1].id):
        names = tuple(c.__name__ for c in sig)
        live = _archetype_live_count(arch)
        print(f"  {names}: live={live} / capacity={arch.capacity}")


def print_migration_trace(exe, label: str, *, max_rows: int = 8):
    """Show live counts and sample rows per archetype (migration = counts moving between tables)."""
    world = exe.world
    sigs = list(world.archetypes.keys())
    snap = exe.snapshot(archetypes=sigs)
    print(f"=== {label} ===")
    for sig in sorted(sigs, key=lambda s: tuple(c.__name__ for c in s)):
        names = tuple(c.__name__ for c in sig)
        arch_data = snap["archetypes"][sig]
        eids = arch_data["entity_ids"]
        cols = arch_data["columns"]
        print(f"  archetype {names}: live={len(eids)}")
        show = min(len(eids), max_rows)
        for row in range(show):
            eid = int(eids[row])
            x = float(cols["Position.x"][row])
            y = float(cols["Position.y"][row])
            parts = [f"row={row}", f"eid={eid}", f"x={x:.2f}", f"y={y:.2f}"]
            if "Health.hp" in cols:
                parts.append(f"hp={float(cols['Health.hp'][row]):.2f}")
            if "Velocity.vx" in cols:
                parts.append(f"vx={float(cols['Velocity.vx'][row]):.2f}")
                parts.append(f"vy={float(cols['Velocity.vy'][row]):.2f}")
            print(f"    {' '.join(parts)}")
        if len(eids) > show:
            print(f"    ... +{len(eids) - show} more")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="ECS lifecycle demo: promote (add), damage (remove), replicate (spawn/destroy)."
    )
    parser.add_argument("--steps", type=int, default=6, help="Simulation steps.")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print per-step archetype live counts and sample entities (shows migration).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sim = Simulation("strata_ecs_lifecycle")
    sim.register(Position, Health, Velocity)
    sim.configure_compaction(every_n_steps=2, min_fill_ratio=0.0)
    sim.configure_paging(enabled=True, device_budget_bytes=None)

    w = sim.world()
    w.declare_archetype((Position,), capacity=64)
    w.declare_archetype((Position, Health), capacity=64)
    w.declare_archetype((Position, Health, Velocity), capacity=64)
    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=256,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    sim.add_system(promote)
    sim.add_system(accelerate)
    sim.add_system(damage)
    sim.add_system(replicate)

    for x in (0.0, 1.0, 3.0, 6.0):
        w.spawn(Position(x=x, y=0.0))

    print_archetype_live(w, "before simulation (CPU)")

    exe = sim.compile()

    if args.trace:
        print(
            "\nPer-step trace (structural apply after each stage):\n"
            "  promote:    (Position,) -> (Position, Health) when x<2\n"
            "  accelerate: (Position, Health) -> (Position, Health, Velocity) when hp>=3\n"
            "  damage:     (Position, Health) only — hp--, strip Health at 0\n"
            "  replicate:  (Position,) — spawn / destroy\n"
            "\nWatch eid=0,1: promote step 1, then accelerate step 1 -> triple archetype.\n"
        )
        print_migration_trace(exe, "step 0 (after upload, before first step)")
        for step in range(1, args.steps + 1):
            exe.run(1)
            print_archetype_live(exe.world, f"after step {step} (counts)")
            print_migration_trace(exe, f"after step {step} (sample rows)")
    else:
        exe.run(args.steps)
        print_archetype_live(exe.world, "after simulation (GPU)")
        print_migration_trace(exe, "after simulation (sample rows)")


if __name__ == "__main__":
    main()
