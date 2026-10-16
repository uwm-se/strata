import argparse
import json
import statistics
import sys
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/ant_colony/benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos._shared.workload_seed import config_with_seed
from strata.demos.ant_colony import dsl as ac


BASE_CONFIG = ac.AntColonyConfig()

CASE_CONFIGS = {
    "baseline_headless": {
        "description": "Headless ant colony run with no periodic snapshots.",
        "config": BASE_CONFIG,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "snapshot_every_60": {
        "description": "Headless ant colony run with snapshot every 60 steps.",
        "config": ac.AntColonyConfig(snapshot_every=60),
        "residency_mode": "periodic_host_materialization",
        "force_host_roundtrip": False,
    },
    "snapshot_every_1": {
        "description": "Headless ant colony run with snapshot every step.",
        "config": ac.AntColonyConfig(snapshot_every=1),
        "residency_mode": "per_step_host_materialization",
        "force_host_roundtrip": False,
    },
    "non_gpu_resident": {
        "description": "Ablation mode that forces exact host synchronization and re-upload every step.",
        "config": ac.AntColonyConfig(snapshot_every=1),
        "residency_mode": "per_step_host_synchronization",
        "force_host_roundtrip": True,
    },
    "high_ant_count": {
        "description": "Higher ant count stress case with 100000 ants.",
        "config": ac.AntColonyConfig(ant_count=100000),
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "large_grid": {
        "description": "Larger 512x512 pheromone grid memory-pressure run.",
        "config": ac.AntColonyConfig(width=512, height=512, ant_count=50000),
        "residency_mode": "gpu_resident_memory_pressure",
        "force_host_roundtrip": False,
    },
}


def mib(value):
    if value is None:
        return None
    return value / (1024.0 * 1024.0)


def _mean_optional(values):
    values = [value for value in values if value is not None]
    return statistics.mean(values) if values else None


def _paging_summary(runs):
    after_run = [run["memory_after_run"] for run in runs]
    return {
        "paging_eviction_count_mean": _mean_optional(
            stats.get("paging_eviction_count") for stats in after_run
        ),
        "paging_row_chunks_on_device_mean": _mean_optional(
            stats.get("paging_row_chunks_on_device") for stats in after_run
        ),
        "paging_peak_device_mib_mean": _mean_optional(
            mib(stats.get("paging_peak_device_bytes")) for stats in after_run
        ),
        "paging_device_budget_mib_mean": _mean_optional(
            mib(stats.get("paging_device_budget_bytes")) for stats in after_run
        ),
    }


def summarize_case_runs(name, description, runs):
    compile_times = [run["compile_wall_s"] for run in runs]
    sim_times = [run["simulation_wall_s"] for run in runs]
    total_times = [run["total_wall_s"] for run in runs]
    sim_fps = [run["simulation_fps"] for run in runs if run["simulation_fps"] is not None]
    step_fps = [run["step_fps"] for run in runs if run.get("step_fps") is not None]
    kernel_fps = [run["kernel_stage_fps"] for run in runs if run["kernel_stage_fps"] is not None]
    colony_food = [run["final_colony_food_stored"] for run in runs]
    carrying_ants = [run["final_carrying_ants"] for run in runs]
    food_remaining = [run["final_food_remaining"] for run in runs]
    periodic_snapshot = [run["periodic_snapshot_s"] for run in runs]
    final_snapshot = [run["final_snapshot_s"] for run in runs]
    full_download = [run["full_download_s"] for run in runs]

    cpu_compile = [
        mib(run["memory_after_compile"]["cpu_rss_bytes"])
        for run in runs
        if run["memory_after_compile"]["cpu_rss_bytes"] is not None
    ]
    cpu_run = [
        mib(run["memory_after_run"]["cpu_rss_bytes"])
        for run in runs
        if run["memory_after_run"]["cpu_rss_bytes"] is not None
    ]
    cpu_download = [
        mib(run["memory_after_download"]["cpu_rss_bytes"])
        for run in runs
        if run["memory_after_download"]["cpu_rss_bytes"] is not None
    ]

    return {
        "case": name,
        "description": description,
        "runs": runs,
        "summary": {
            "repeat_count": len(runs),
            "compile_wall_s_mean": statistics.mean(compile_times),
            "simulation_wall_s_mean": statistics.mean(sim_times),
            "total_wall_s_mean": statistics.mean(total_times),
            "simulation_fps_mean": statistics.mean(sim_fps) if sim_fps else None,
            "step_fps_mean": statistics.mean(step_fps) if step_fps else None,
            "kernel_stage_fps_mean": statistics.mean(kernel_fps) if kernel_fps else None,
            "final_colony_food_stored_mean": statistics.mean(colony_food),
            "final_carrying_ants_mean": statistics.mean(carrying_ants),
            "final_food_remaining_mean": statistics.mean(food_remaining),
            "periodic_snapshot_s_mean": statistics.mean(periodic_snapshot),
            "final_snapshot_s_mean": statistics.mean(final_snapshot),
            "full_download_s_mean": statistics.mean(full_download),
            "cpu_rss_after_compile_mib_mean": statistics.mean(cpu_compile) if cpu_compile else None,
            "cpu_rss_after_run_mib_mean": statistics.mean(cpu_run) if cpu_run else None,
            "cpu_rss_after_download_mib_mean": statistics.mean(cpu_download) if cpu_download else None,
            "gpu_pool_used_after_run_mib_mean": statistics.mean(
                mib(run["memory_after_run"]["gpu_pool_used_bytes"]) for run in runs
            ),
            "gpu_pool_reserved_after_run_mib_mean": statistics.mean(
                mib(run["memory_after_run"]["gpu_pool_reserved_bytes"]) for run in runs
            ),
            **_paging_summary(runs),
        },
    }


def run_single_case(case_name, *, profile_runtime=False, csv_path=None):
    case = CASE_CONFIGS[case_name]
    config = config_with_seed(case["config"])
    result = ac.run_ant_colony(
        config,
        render=False,
        enable_profiling=profile_runtime,
        csv_path=csv_path,
        force_host_roundtrip=bool(case.get("force_host_roundtrip", False)),
    )
    result["case"] = case_name
    result["description"] = case["description"]
    result["csv_path"] = csv_path
    result["residency_mode"] = case.get("residency_mode", "gpu_resident")
    result["force_host_materialization"] = int(case["config"].snapshot_every) > 0 or bool(
        case.get("force_host_roundtrip", False)
    )
    result["host_materialization_interval"] = (
        1
        if bool(case.get("force_host_roundtrip", False))
        else (int(case["config"].snapshot_every) if int(case["config"].snapshot_every) > 0 else None)
    )
    result["force_host_synchronization"] = bool(case.get("force_host_roundtrip", False))
    return result


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark the ant colony demo.")
    parser.add_argument("--case", choices=sorted(CASE_CONFIGS), action="append", help="Benchmark case(s) to run.")
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each selected case.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable runtime stage profiling for all runs.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces.")
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_quiet_argument(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    selected_cases = args.case or list(CASE_CONFIGS)
    report = {"eval_seed": EVAL_SEED, "cases": {}}
    for case_name in selected_cases:
        runs = []
        for run_idx in range(args.repeat):
            csv_path = None
            if args.csv_dir:
                csv_path = str(Path(args.csv_dir) / f"{case_name}_run_{run_idx + 1}.csv")
            runs.append(
                run_single_case(
                    case_name,
                    profile_runtime=args.profile_runtime,
                    csv_path=csv_path,
                )
            )
        report["cases"][case_name] = summarize_case_runs(case_name, CASE_CONFIGS[case_name]["description"], runs)

    emit_report(report, args=args)


if __name__ == "__main__":
    main(sys.argv[1:])
