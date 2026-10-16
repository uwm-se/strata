"""Compare buffer and ECS-row reaction-diffusion variants."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared.equivalence import add_tolerance_arguments, compare_field_groups, tolerance_kwargs
from strata.demos._shared.eval_defaults import EVAL_SEED, EVAL_SEED_SIZE
from strata.demos.reaction_diffusion import dsl as rd
from strata.demos.reaction_diffusion_ecs import dsl as rde


DEFAULT_COMPARE_CONFIG = rd.ReactionDiffusionConfig(seed_size=EVAL_SEED_SIZE)


def mean_or_none(values):
    if not values:
        return None
    return statistics.mean(values)


def summarize_runs(runs):
    return {
        "repeat_count": len(runs),
        "simulation_fps_mean": mean_or_none([run["simulation_fps"] for run in runs if run.get("simulation_fps") is not None]),
        "final_mean_a_mean": mean_or_none([run["final_mean_a"] for run in runs]),
        "final_mean_b_mean": mean_or_none([run["final_mean_b"] for run in runs]),
        "final_max_b_mean": mean_or_none([run["final_max_b"] for run in runs]),
        "final_std_b_mean": mean_or_none([run["final_std_b"] for run in runs]),
    }


def compare_scalar_fields(buffer_run, ecs_run, **tol):
    return compare_field_groups(
        buffer_run,
        ecs_run,
        exact=("steps",),
        numeric=("final_mean_a", "final_mean_b", "final_max_b", "final_std_b"),
        **tol,
    )


def _csv_path(csv_dir, implementation, run_index):
    if not csv_dir:
        return None
    target = Path(csv_dir)
    target.mkdir(parents=True, exist_ok=True)
    return str(target / f"{implementation}_run_{run_index}.csv")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare buffer and ECS-row reaction-diffusion variants.")
    parser.add_argument("--steps", type=int, default=DEFAULT_COMPARE_CONFIG.steps)
    parser.add_argument("--width", type=int, default=DEFAULT_COMPARE_CONFIG.width)
    parser.add_argument("--height", type=int, default=DEFAULT_COMPARE_CONFIG.height)
    parser.add_argument("--da", type=float, default=DEFAULT_COMPARE_CONFIG.da)
    parser.add_argument("--db", type=float, default=DEFAULT_COMPARE_CONFIG.db)
    parser.add_argument("--feed", type=float, default=DEFAULT_COMPARE_CONFIG.feed)
    parser.add_argument("--kill", type=float, default=DEFAULT_COMPARE_CONFIG.kill)
    parser.add_argument("--dt", type=float, default=DEFAULT_COMPARE_CONFIG.dt)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--csv-dir", type=str)
    parser.add_argument("--json", action="store_true")
    add_tolerance_arguments(parser)
    return parser.parse_args(argv)


def build_config(args):
    return rd.ReactionDiffusionConfig(
        steps=args.steps,
        width=args.width,
        height=args.height,
        da=args.da,
        db=args.db,
        feed=args.feed,
        kill=args.kill,
        dt=args.dt,
    )


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    config = build_config(args)
    profile = bool(args.profile_runtime)
    tol = tolerance_kwargs(args)

    buffer_runs = []
    ecs_runs = []
    for run_index in range(args.repeat):
        buffer_runs.append(
            rd.run_reaction_diffusion(
                config,
                render=False,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "buffer", run_index + 1),
            )
        )
        ecs_runs.append(
            rde.run_reaction_diffusion_ecs(
                config,
                render=False,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "ecs", run_index + 1),
            )
        )

    equivalence = [
        compare_scalar_fields(buffer_run, ecs_run, **tol) for buffer_run, ecs_run in zip(buffer_runs, ecs_runs)
    ]
    buffer_summary = summarize_runs(buffer_runs)
    ecs_summary = summarize_runs(ecs_runs)
    fps_ratio = None
    if buffer_summary["simulation_fps_mean"] and ecs_summary["simulation_fps_mean"]:
        fps_ratio = ecs_summary["simulation_fps_mean"] / buffer_summary["simulation_fps_mean"]

    report = {
        "config": config.__dict__,
        "eval_seed": EVAL_SEED,
        "buffer": {"runs": buffer_runs, "summary": buffer_summary},
        "ecs": {"runs": ecs_runs, "summary": ecs_summary},
        "equivalence": {
            "all_runs_match": all(item["matches"] for item in equivalence),
            "per_run": equivalence,
        },
        "summary": {"ecs_over_buffer_simulation_fps_ratio": fps_ratio},
    }

    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
