"""Verify Strata implicit archetype paging under device memory pressure."""



import argparse

import sys

from pathlib import Path



if __package__ is None or __package__ == "":

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))



from strata import Simulation

from strata.backends.cupy_backend.strata_jit import reset_jit_cache

from strata.demos._shared.eval_defaults import GPU_STRUCTURAL_ALLOCATION
from strata.demos.ecs_lifecycle import Health, Position, damage, promote, replicate





def paging_stats(exe) -> dict:

    stats = exe.memory_stats()

    return {

        "automatic": stats.get("paging_automatic"),

        "tracked_bytes": stats.get("paging_device_bytes_tracked"),

        "budget_bytes": stats.get("paging_device_budget_bytes"),

        "archetypes_on_device": stats.get("paging_archetypes_on_device"),

        "device_free_bytes": stats.get("gpu_device_free_bytes"),

        "prefetch_s": exe.profile.get("paging_prefetch_s"),

    }





def archetype_residency_summary(world):

    paging = world.paging

    if paging is None:

        return {"paging": "off"}

    on_device = 0

    on_host = 0

    for arch in world.archetypes.values():

        if paging.is_archetype_columns_resident(arch):

            on_device += 1

        else:

            on_host += 1

    return {"archetypes_on_device": on_device, "archetypes_on_host": on_host}





def build_sim(*, paging_enabled: bool, automatic: bool, device_budget_bytes, pin_host: bool, headroom_bytes: int):

    sim = Simulation("paging_verify")

    sim.register(Position, Health)

    sim.configure_paging(

        enabled=paging_enabled,

        automatic=automatic,

        device_budget_bytes=device_budget_bytes,

        pin_host=pin_host,

        headroom_bytes=headroom_bytes,

    )

    w = sim.world()

    w.declare_archetype((Position,), capacity=64)

    w.declare_archetype((Position, Health), capacity=64)

    w.enable_gpu_archetype_mutation(
        entity_capacity=64,
        command_capacity=128,
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )

    sim.add_system(promote)

    sim.add_system(damage)

    sim.add_system(replicate)

    for x in (0.0, 1.0, 3.0, 6.0):

        w.spawn(Position(x=x, y=0.0))

    return sim





def run_case(label, *, paging_enabled, automatic, device_budget_bytes, steps, pin_host=True, headroom_bytes=0):

    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")

    sim = build_sim(

        paging_enabled=paging_enabled,

        automatic=automatic,

        device_budget_bytes=device_budget_bytes,

        pin_host=pin_host,

        headroom_bytes=headroom_bytes,

    )

    exe = sim.compile()

    print("after compile:", paging_stats(exe), archetype_residency_summary(exe.world))

    for step in range(1, steps + 1):

        exe.run(1)

        stats = paging_stats(exe)

        residency = archetype_residency_summary(exe.world)

        print(f"  step {step}: paging={stats} residency={residency}")

    return exe





def main(argv=None):

    parser = argparse.ArgumentParser(description="Verify implicit GPU archetype paging.")

    parser.add_argument("--steps", type=int, default=4)

    parser.add_argument(

        "--budget-bytes",

        type=int,

        default=None,

        help="Optional tracked byte cap (requires --explicit-budget).",

    )

    parser.add_argument(

        "--explicit-budget",

        action="store_true",

        help="Use explicit budget + stage prefetch IR instead of automatic demand paging.",

    )

    parser.add_argument(

        "--headroom-bytes",

        type=int,

        default=0,

        help="Device free-memory headroom for automatic paging (0 = minimal).",

    )

    parser.add_argument(

        "--only-automatic-case",

        action="store_true",

        help="Run only the automatic implicit paging case.",

    )

    args = parser.parse_args(argv)

    reset_jit_cache()

    print(

        "Notes:\n"

        "  - paging OFF: all columns uploaded at compile.\n"

        "  - automatic ON (default): columns stay on host until a kernel needs them;\n"

        "    LRU evicts whole archetype tables when device free memory is low.\n"

        "  - explicit budget: compile-time prefetch + tracked byte cap.\n"

    )



    if not args.only_automatic_case:

        run_case(

            "A) paging disabled (baseline)",

            paging_enabled=False,

            automatic=True,

            device_budget_bytes=None,

            steps=args.steps,

        )

    run_case(

        "B) automatic implicit paging (demand-driven, archetype granularity)",

        paging_enabled=True,

        automatic=not args.explicit_budget,

        device_budget_bytes=args.budget_bytes if args.explicit_budget else None,

        steps=args.steps,

        pin_host=False,

        headroom_bytes=args.headroom_bytes,

    )

    if args.explicit_budget and args.budget_bytes is not None:

        run_case(

            f"C) explicit budget={args.budget_bytes} bytes (stage prefetch IR)",

            paging_enabled=True,

            automatic=False,

            device_budget_bytes=args.budget_bytes,

            steps=args.steps,

            pin_host=False,

        )





if __name__ == "__main__":

    main()

