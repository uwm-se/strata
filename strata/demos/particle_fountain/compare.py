import argparse
import json
import statistics
import sys
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/particle_fountain/compare.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.equivalence import (
    add_tolerance_arguments,
    compare_field_groups,
    numeric_close,
    tolerance_kwargs,
)
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos.particle_fountain import dsl as pf
from strata.demos.particle_fountain import handwritten as hw


# Same stress as benchmark baseline_headless (delay_window=0, full fountain capacity).
DEFAULT_COMPARE_CONFIG = pf.ParticleFountainConfig(
    steps=pf.DEFAULT_STEPS,
    particle_count=pf.DEFAULT_PARTICLE_COUNT,
    emitter_count=pf.DEFAULT_EMITTER_COUNT,
    delay_window=0.0,
    seed=EVAL_SEED,
)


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
        "final_active_count_mean": mean_or_none([run["final_active_count"] for run in runs]),
        "final_fill_ratio_mean": mean_or_none([run["final_fill_ratio"] for run in runs]),
        "final_mean_height_mean": mean_or_none([run["final_mean_height"] for run in runs]),
        "final_max_height_mean": mean_or_none([run["final_max_height"] for run in runs]),
        "final_mean_speed_mean": mean_or_none([run["final_mean_speed"] for run in runs]),
        "final_max_speed_mean": mean_or_none([run["final_max_speed"] for run in runs]),
        "final_spawned_total_mean": mean_or_none([run["final_spawned_total"] for run in runs]),
    }


def compare_scalar_fields(dsl_run, handwritten_run, **tol):
    return compare_field_groups(
        dsl_run,
        handwritten_run,
        exact=("steps", "snapshot_count", "snapshot_interval"),
        numeric=(
            "final_active_count",
            "final_spawned_total",
            "final_fill_ratio",
            "final_mean_height",
            "final_max_height",
            "final_mean_speed",
            "final_max_speed",
        ),
        **tol,
    )


def compare_trace_series(dsl_run, handwritten_run, **tol):
    dsl_rows = dsl_run.get("per_frame_metrics") or []
    hw_rows = handwritten_run.get("per_frame_metrics") or []
    if len(dsl_rows) != len(hw_rows):
        return {
            "matches": False,
            "mismatches": {"frame_count": {"dsl": len(dsl_rows), "handwritten": len(hw_rows)}},
        }
    mismatches = {}
    for idx, (dsl_row, hw_row) in enumerate(zip(dsl_rows, hw_rows), start=1):
        if int(dsl_row["frame"]) != int(hw_row["frame"]):
            mismatches[f"frame_{idx}"] = {"dsl": dsl_row["frame"], "handwritten": hw_row["frame"]}
            continue
        if not numeric_close(dsl_row["active_count"], hw_row["active_count"], **tol):
            mismatches[f"active_count_step_{idx}"] = {
                "dsl": dsl_row["active_count"],
                "handwritten": hw_row["active_count"],
            }
        if not numeric_close(dsl_row["spawned_total"], hw_row["spawned_total"], **tol):
            mismatches[f"spawned_total_step_{idx}"] = {
                "dsl": dsl_row["spawned_total"],
                "handwritten": hw_row["spawned_total"],
            }
    result = {"matches": not mismatches, "mismatches": mismatches}
    if tol:
        result["tolerance"] = {
            "rel_tol": tol["rel_tol"],
            "abs_tol": tol["abs_tol"],
            "int_abs_tol": tol["int_abs_tol"],
        }
    return result


def build_config(args):
    return pf.ParticleFountainConfig(
        steps=args.steps,
        particle_count=args.particle_count,
        emitter_count=args.emitter_count,
        command_capacity=args.command_capacity,
        dt=args.dt,
        gravity=args.gravity,
        emitter_x=args.emitter_x,
        emitter_y=args.emitter_y,
        floor_y=args.floor_y,
        view_width=args.view_width,
        view_height=args.view_height,
        velocity_x_min=args.vx_min,
        velocity_x_max=args.vx_max,
        velocity_y_min=args.vy_min,
        velocity_y_max=args.vy_max,
        lifetime_min=args.lifetime_min,
        lifetime_max=args.lifetime_max,
        delay_window=args.delay_window,
        radius_min=args.radius_min,
        radius_max=args.radius_max,
        render_width=args.render_width,
        render_height=args.render_height,
        render_every=args.render_every,
        snapshot_every=args.snapshot_every,
        max_render_particles=args.max_render_particles,
        sleep=args.sleep,
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare DSL and handwritten particle fountain implementations.")
    parser.add_argument("--steps", type=int, default=DEFAULT_COMPARE_CONFIG.steps, help="Simulation steps per run.")
    parser.add_argument(
        "--particle-count",
        type=int,
        default=DEFAULT_COMPARE_CONFIG.particle_count,
        help="Maximum live particle capacity.",
    )
    parser.add_argument(
        "--emitter-count",
        type=int,
        default=DEFAULT_COMPARE_CONFIG.emitter_count,
        help="Number of emitters.",
    )
    parser.add_argument("--command-capacity", type=int, default=DEFAULT_COMPARE_CONFIG.command_capacity)
    parser.add_argument("--dt", type=float, default=DEFAULT_COMPARE_CONFIG.dt)
    parser.add_argument("--gravity", type=float, default=DEFAULT_COMPARE_CONFIG.gravity)
    parser.add_argument("--emitter-x", type=float, default=DEFAULT_COMPARE_CONFIG.emitter_x)
    parser.add_argument("--emitter-y", type=float, default=DEFAULT_COMPARE_CONFIG.emitter_y)
    parser.add_argument("--floor-y", type=float, default=DEFAULT_COMPARE_CONFIG.floor_y)
    parser.add_argument("--view-width", type=float, default=DEFAULT_COMPARE_CONFIG.view_width)
    parser.add_argument("--view-height", type=float, default=DEFAULT_COMPARE_CONFIG.view_height)
    parser.add_argument("--vx-min", type=float, default=DEFAULT_COMPARE_CONFIG.velocity_x_min)
    parser.add_argument("--vx-max", type=float, default=DEFAULT_COMPARE_CONFIG.velocity_x_max)
    parser.add_argument("--vy-min", type=float, default=DEFAULT_COMPARE_CONFIG.velocity_y_min)
    parser.add_argument("--vy-max", type=float, default=DEFAULT_COMPARE_CONFIG.velocity_y_max)
    parser.add_argument("--lifetime-min", type=float, default=DEFAULT_COMPARE_CONFIG.lifetime_min)
    parser.add_argument("--lifetime-max", type=float, default=DEFAULT_COMPARE_CONFIG.lifetime_max)
    parser.add_argument("--delay-window", type=float, default=DEFAULT_COMPARE_CONFIG.delay_window)
    parser.add_argument("--radius-min", type=float, default=DEFAULT_COMPARE_CONFIG.radius_min)
    parser.add_argument("--radius-max", type=float, default=DEFAULT_COMPARE_CONFIG.radius_max)
    parser.add_argument("--render-width", type=int, default=DEFAULT_COMPARE_CONFIG.render_width)
    parser.add_argument("--render-height", type=int, default=DEFAULT_COMPARE_CONFIG.render_height)
    parser.add_argument("--render-every", type=int, default=DEFAULT_COMPARE_CONFIG.render_every)
    parser.add_argument("--snapshot-every", type=int, default=DEFAULT_COMPARE_CONFIG.snapshot_every)
    parser.add_argument("--max-render-particles", type=int, default=DEFAULT_COMPARE_CONFIG.max_render_particles)
    parser.add_argument("--sleep", type=float, default=DEFAULT_COMPARE_CONFIG.sleep)
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each implementation.")
    parser.add_argument(
        "--profile-runtime",
        action="store_true",
        help="Enable per-stage profiling (required for kernel_stage_fps and CSV stage columns).",
    )
    parser.add_argument(
        "--csv-dir",
        type=str,
        help="Write per-step traces to CSV once at end of each run (in-memory rows, no per-frame disk I/O).",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_quiet_argument(parser)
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
            pf.run_particle_fountain(
                config,
                render=False,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "dsl", run_index + 1),
                handwritten_equivalence=True,
            )
        )
        handwritten_runs.append(
            hw.run_handwritten_particle_fountain(
                config,
                enable_profiling=profile,
                csv_path=_csv_path(args.csv_dir, "handwritten", run_index + 1),
            )
        )

    per_run_equivalence = [
        compare_scalar_fields(dsl_run, handwritten_run, **tol)
        for dsl_run, handwritten_run in zip(dsl_runs, handwritten_runs)
    ]
    trace_equivalence = None
    if args.csv_dir:
        trace_equivalence = [
            compare_trace_series(dsl_run, handwritten_run, **tol)
            for dsl_run, handwritten_run in zip(dsl_runs, handwritten_runs)
        ]

    dsl_summary = summarize_runs(dsl_runs)
    handwritten_summary = summarize_runs(handwritten_runs)
    dsl_fps = dsl_summary["simulation_fps_mean"]
    handwritten_fps = handwritten_summary["simulation_fps_mean"]
    fps_ratio = None
    if dsl_fps is not None and handwritten_fps not in (None, 0):
        fps_ratio = dsl_fps / handwritten_fps

    def _slim_run(run):
        slim = dict(run)
        rows = slim.pop("per_frame_metrics", None)
        if rows is not None:
            slim["per_frame_metric_count"] = len(rows)
        return slim

    report = {
        "config": config.__dict__,
        "eval_seed": EVAL_SEED,
        "stress_profile": "benchmark_baseline_headless",
        "profile_runtime": profile,
        "csv_dir": args.csv_dir,
        "dsl": {"runs": [_slim_run(run) for run in dsl_runs], "summary": dsl_summary},
        "handwritten": {"runs": [_slim_run(run) for run in handwritten_runs], "summary": handwritten_summary},
        "equivalence": {
            "all_runs_match": all(item["matches"] for item in per_run_equivalence),
            "per_run": per_run_equivalence,
            "per_run_trace": trace_equivalence,
            "all_trace_match": (
                None if trace_equivalence is None else all(item["matches"] for item in trace_equivalence)
            ),
        },
        "summary": {
            "dsl_over_handwritten_simulation_fps_ratio": fps_ratio,
            "dsl_over_handwritten_kernel_stage_fps_ratio": (
                (dsl_summary["kernel_stage_fps_mean"] / handwritten_summary["kernel_stage_fps_mean"])
                if dsl_summary["kernel_stage_fps_mean"]
                and handwritten_summary["kernel_stage_fps_mean"] not in (None, 0)
                else None
            ),
        },
    }

    emit_report(report, args=args)


if __name__ == "__main__":
    main(sys.argv[1:])
