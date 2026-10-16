import argparse
import json
import statistics
import sys
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/ant_colony/compare.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.ant_colony import dsl as ac
from strata.demos.ant_colony import handwritten as hw
from strata.demos._shared.equivalence import add_tolerance_arguments, compare_field_groups, tolerance_kwargs
from strata.demos._shared.eval_defaults import EVAL_SEED


DEFAULT_COMPARE_CONFIG = ac.AntColonyConfig(snapshot_every=0, seed=EVAL_SEED)


def mean_or_none(values):
    if not values:
        return None
    return statistics.mean(values)


def summarize_runs(runs):
    return {
        "repeat_count": len(runs),
        "compile_wall_s_mean": mean_or_none([run["compile_wall_s"] for run in runs]),
        "simulation_wall_s_mean": mean_or_none([run["simulation_wall_s"] for run in runs]),
        "total_wall_s_mean": mean_or_none([run["total_wall_s"] for run in runs]),
        "simulation_fps_mean": mean_or_none([run["simulation_fps"] for run in runs if run["simulation_fps"] is not None]),
        "kernel_stage_fps_mean": mean_or_none([run["kernel_stage_fps"] for run in runs if run["kernel_stage_fps"] is not None]),
        "final_colony_food_stored_mean": mean_or_none([run["final_colony_food_stored"] for run in runs]),
        "final_carrying_ants_mean": mean_or_none([run["final_carrying_ants"] for run in runs]),
        "final_food_remaining_mean": mean_or_none([run["final_food_remaining"] for run in runs]),
    }


def compare_scalar_fields(dsl_run, handwritten_run, **tol):
    return compare_field_groups(
        dsl_run,
        handwritten_run,
        exact=("steps", "snapshot_count", "snapshot_interval"),
        numeric=(
            "final_carrying_ants",
            "final_colony_food_stored",
            "final_carrying_food_mass",
            "final_food_remaining",
            "final_food_pheromone_mean",
            "final_food_pheromone_max",
            "final_home_pheromone_mean",
            "final_home_pheromone_max",
        ),
        **tol,
    )


def build_config(args):
    return ac.AntColonyConfig(
        steps=args.steps,
        width=args.width,
        height=args.height,
        ant_count=args.ant_count,
        food_amount=args.food_amount,
        food_radius=args.food_radius,
        nest_radius=args.nest_radius,
        food_deposit=args.food_deposit,
        home_deposit=args.home_deposit,
        evaporation=args.evaporation,
        diffusion=args.diffusion,
        pheromone_weight=args.pheromone_weight,
        target_weight=args.target_weight,
        forward_bias=args.forward_bias,
        food_weight=args.food_weight,
        noise_weight=args.noise_weight,
        boundary_padding=args.boundary_padding,
        snapshot_every=args.snapshot_every,
        sleep=args.sleep,
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare DSL and handwritten ant colony implementations.")
    parser.add_argument("--steps", type=int, default=DEFAULT_COMPARE_CONFIG.steps)
    parser.add_argument("--width", type=int, default=DEFAULT_COMPARE_CONFIG.width)
    parser.add_argument("--height", type=int, default=DEFAULT_COMPARE_CONFIG.height)
    parser.add_argument("--ant-count", type=int, default=DEFAULT_COMPARE_CONFIG.ant_count)
    parser.add_argument("--food-amount", type=float, default=DEFAULT_COMPARE_CONFIG.food_amount)
    parser.add_argument("--food-radius", type=int, default=DEFAULT_COMPARE_CONFIG.food_radius)
    parser.add_argument("--nest-radius", type=int, default=DEFAULT_COMPARE_CONFIG.nest_radius)
    parser.add_argument("--food-deposit", type=float, default=DEFAULT_COMPARE_CONFIG.food_deposit)
    parser.add_argument("--home-deposit", type=float, default=DEFAULT_COMPARE_CONFIG.home_deposit)
    parser.add_argument("--evaporation", type=float, default=DEFAULT_COMPARE_CONFIG.evaporation)
    parser.add_argument("--diffusion", type=float, default=DEFAULT_COMPARE_CONFIG.diffusion)
    parser.add_argument("--pheromone-weight", type=float, default=DEFAULT_COMPARE_CONFIG.pheromone_weight)
    parser.add_argument("--target-weight", type=float, default=DEFAULT_COMPARE_CONFIG.target_weight)
    parser.add_argument("--forward-bias", type=float, default=DEFAULT_COMPARE_CONFIG.forward_bias)
    parser.add_argument("--food-weight", type=float, default=DEFAULT_COMPARE_CONFIG.food_weight)
    parser.add_argument("--noise-weight", type=float, default=DEFAULT_COMPARE_CONFIG.noise_weight)
    parser.add_argument("--boundary-padding", type=int, default=DEFAULT_COMPARE_CONFIG.boundary_padding)
    parser.add_argument("--snapshot-every", type=int, default=DEFAULT_COMPARE_CONFIG.snapshot_every)
    parser.add_argument("--sleep", type=float, default=DEFAULT_COMPARE_CONFIG.sleep)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--profile-runtime",
        action="store_true",
        help="Enable per-stage profiling (required for per-step CSV).",
    )
    parser.add_argument("--csv-dir", type=str, help="Write per-step traces for each implementation/run.")
    parser.add_argument("--json", action="store_true")
    add_tolerance_arguments(parser)
    return parser.parse_args(argv)


def _csv_path(csv_dir, implementation, run_index):
    if not csv_dir:
        return None
    target = Path(csv_dir)
    target.mkdir(parents=True, exist_ok=True)
    return str(target / f"{implementation}_run_{run_index}.csv")


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    config = build_config(args)
    profile = bool(args.profile_runtime)
    tol = tolerance_kwargs(args)

    dsl_runs = []
    handwritten_runs = []
    for run_index in range(args.repeat):
        dsl_runs.append(
            ac.run_ant_colony(
                config,
                render=False,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "dsl", run_index + 1),
            )
        )
        handwritten_runs.append(
            hw.run_handwritten_ant_colony(
                config,
                render=False,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "handwritten", run_index + 1),
            )
        )
    per_run_equivalence = [
        compare_scalar_fields(dsl_run, handwritten_run, **tol)
        for dsl_run, handwritten_run in zip(dsl_runs, handwritten_runs)
    ]

    dsl_summary = summarize_runs(dsl_runs)
    handwritten_summary = summarize_runs(handwritten_runs)
    dsl_fps = dsl_summary["simulation_fps_mean"]
    handwritten_fps = handwritten_summary["simulation_fps_mean"]
    fps_ratio = None
    if dsl_fps is not None and handwritten_fps not in (None, 0):
        fps_ratio = dsl_fps / handwritten_fps

    report = {
        "config": config.__dict__,
        "eval_seed": EVAL_SEED,
        "dsl": {"runs": dsl_runs, "summary": dsl_summary},
        "handwritten": {"runs": handwritten_runs, "summary": handwritten_summary},
        "equivalence": {
            "all_runs_match": all(item["matches"] for item in per_run_equivalence),
            "per_run": per_run_equivalence,
        },
        "summary": {"dsl_over_handwritten_simulation_fps_ratio": fps_ratio},
    }

    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
