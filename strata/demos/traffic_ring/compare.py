import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path


# Allow the compare script to be run directly via `python strata/demos/traffic_ring_compare.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.traffic_ring import dsl as tr
from strata.demos.traffic_ring import handwritten as htr
from strata.demos._shared.equivalence import add_tolerance_arguments, compare_nested_field_groups, tolerance_kwargs
from strata.demos._shared.eval_defaults import EVAL_SEED


DEFAULT_COMPARE_CONFIG = tr.TrafficRingConfig(seed=EVAL_SEED)


def mean_or_none(values):
    if not values:
        return None
    return statistics.mean(values)


def run_dsl_once(config):
    compile_start = time.perf_counter()
    bundle = tr.create_traffic_ring_executable(config, enable_profiling=False)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    sim_start = time.perf_counter()
    exe.run(config.steps)
    simulation_wall_s = time.perf_counter() - sim_start

    snapshot_start = time.perf_counter()
    final_snapshot = tr.read_traffic_snapshot(exe)
    final_snapshot_s = time.perf_counter() - snapshot_start
    final_summary = tr.summarize_snapshot(final_snapshot, config, step=config.steps)

    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    final_report = tr.summarize_result(out, config)
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    return {
        "implementation": "dsl_gpu",
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "simulation_fps": (config.steps / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "snapshot": final_summary,
        "report": final_report,
    }


def run_handwritten_once(config):
    compile_start = time.perf_counter()
    bundle = htr.create_handwritten_traffic_ring_executable(config, enable_profiling=False)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    sim_start = time.perf_counter()
    exe.run(config.steps)
    simulation_wall_s = time.perf_counter() - sim_start

    snapshot_start = time.perf_counter()
    final_snapshot = exe.snapshot()
    final_snapshot_s = time.perf_counter() - snapshot_start
    final_summary = htr.summarize_handwritten_snapshot(final_snapshot, config)

    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    final_report = htr.summarize_handwritten_result(out, config)
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    return {
        "implementation": "handwritten_gpu",
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "simulation_fps": (config.steps / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "snapshot": final_summary,
        "report": final_report,
    }


def compare_runs(dsl_run, handwritten_run, **tol):
    return compare_nested_field_groups(
        dsl_run,
        handwritten_run,
        numeric=(
            ("report", "occupied_cells"),
            ("report", "final_mean_speed"),
            ("report", "final_flow"),
            ("report", "density"),
        ),
        sequences=(
            ("snapshot", "positions_by_slot"),
            ("snapshot", "speeds_by_slot"),
        ),
        **tol,
    )


def summarize_runs(runs):
    return {
        "repeat_count": len(runs),
        "compile_wall_s_mean": mean_or_none([run["compile_wall_s"] for run in runs]),
        "simulation_wall_s_mean": mean_or_none([run["simulation_wall_s"] for run in runs]),
        "total_wall_s_mean": mean_or_none([run["total_wall_s"] for run in runs]),
        "simulation_fps_mean": mean_or_none([run["simulation_fps"] for run in runs if run["simulation_fps"] is not None]),
        "final_mean_speed_mean": mean_or_none([run["report"]["final_mean_speed"] for run in runs]),
        "final_flow_mean": mean_or_none([run["report"]["final_flow"] for run in runs]),
        "occupied_cells_mean": mean_or_none([run["report"]["occupied_cells"] for run in runs]),
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare DSL and handwritten GPU traffic-ring implementations.")
    parser.add_argument("--steps", type=int, default=DEFAULT_COMPARE_CONFIG.steps)
    parser.add_argument("--road-length", type=int, default=DEFAULT_COMPARE_CONFIG.road_length)
    parser.add_argument("--car-count", type=int, default=DEFAULT_COMPARE_CONFIG.car_count)
    parser.add_argument("--density", type=float, default=DEFAULT_COMPARE_CONFIG.density)
    parser.add_argument("--vmax", type=int, default=DEFAULT_COMPARE_CONFIG.vmax)
    parser.add_argument("--slow-prob", type=float, default=DEFAULT_COMPARE_CONFIG.slow_prob)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    add_tolerance_arguments(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    config = tr.TrafficRingConfig(
        steps=args.steps,
        road_length=args.road_length,
        car_count=args.car_count,
        density=args.density,
        vmax=args.vmax,
        slow_prob=args.slow_prob,
    )
    tol = tolerance_kwargs(args)

    dsl_runs = [run_dsl_once(config) for _ in range(args.repeat)]
    handwritten_runs = [run_handwritten_once(config) for _ in range(args.repeat)]
    equivalence = [
        compare_runs(dsl_run, handwritten_run, **tol)
        for dsl_run, handwritten_run in zip(dsl_runs, handwritten_runs)
    ]

    dsl_summary = summarize_runs(dsl_runs)
    handwritten_summary = summarize_runs(handwritten_runs)
    fps_ratio = None
    if dsl_summary["simulation_fps_mean"] not in (None, 0) and handwritten_summary["simulation_fps_mean"] not in (None, 0):
        fps_ratio = dsl_summary["simulation_fps_mean"] / handwritten_summary["simulation_fps_mean"]

    report = {
        "config": asdict(config),
        "eval_seed": EVAL_SEED,
        "dsl": {"runs": dsl_runs, "summary": dsl_summary},
        "handwritten": {"runs": handwritten_runs, "summary": handwritten_summary},
        "equivalence": {
            "all_runs_match": all(item["matches"] for item in equivalence),
            "per_run": equivalence,
        },
        "summary": {
            "dsl_over_handwritten_simulation_fps_ratio": fps_ratio,
        },
    }

    if args.json:
        print(json.dumps(report))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
