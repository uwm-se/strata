import argparse
import json
import statistics
import sys
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/particle_fountain_benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.backends import gpu_ops
from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos._shared.workload_seed import config_with_seed
from strata.demos.particle_fountain import dsl as pf


BASE_CONFIG = pf.ParticleFountainConfig(delay_window=0.0, emitter_interval=pf.DEFAULT_DT * 4.0)

CASE_CONFIGS = {
    "baseline_headless": {
        "description": "Headless GPU-resident fountain run with batched per-emitter spawning every 4 steps.",
        "config": BASE_CONFIG,
        "csv": False,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "snapshot_every_60": {
        "description": "Headless fountain run with backend-neutral snapshot every 60 steps.",
        "config": pf.ParticleFountainConfig(delay_window=0.0, snapshot_every=60),
        "csv": False,
        "residency_mode": "periodic_host_materialization",
        "force_host_roundtrip": False,
    },
    "snapshot_every_1": {
        "description": "Headless fountain run with backend-neutral snapshot every step.",
        "config": pf.ParticleFountainConfig(delay_window=0.0, snapshot_every=1),
        "csv": False,
        "residency_mode": "per_step_host_materialization",
        "force_host_roundtrip": False,
    },
    "non_gpu_resident": {
        "description": "Ablation mode that forces exact host synchronization and re-upload every step.",
        "config": pf.ParticleFountainConfig(delay_window=0.0, snapshot_every=1),
        "csv": True,
        "residency_mode": "per_step_host_synchronization",
        "force_host_roundtrip": True,
    },
    "csv_trace": {
        "description": "Headless fountain run with per-step CSV metrics enabled.",
        "config": BASE_CONFIG,
        "csv": True,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "high_emitters": {
        "description": "Higher structural pressure with 4096 emitters.",
        "config": pf.ParticleFountainConfig(delay_window=0.0, emitter_count=4096, particle_count=400000),
        "csv": False,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "high_churn": {
        "description": "Higher spawn/destroy churn with short particle lifetimes.",
        "config": pf.ParticleFountainConfig(
            delay_window=0.0,
            emitter_count=2048,
            particle_count=300000,
            lifetime_min=0.4,
            lifetime_max=0.8,
        ),
        "csv": False,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "high_capacity": {
        "description": "Larger particle capacity with 600000 live slots.",
        "config": pf.ParticleFountainConfig(delay_window=0.0, emitter_count=4096, particle_count=600000),
        "csv": False,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "storage_grow": {
        "description": "Growable particle table starting small and expanding as particles accumulate.",
        "config": pf.ParticleFountainConfig(
            steps=1000,
            delay_window=0.0,
            emitter_count=256,
            particle_count=1024,
            particle_max_capacity=100000,
            command_capacity=4096,
            storage_grow_enabled=True,
            storage_growth_factor=2.0,
        ),
        "csv": True,
        "residency_mode": "gpu_resident_growable_table",
        "force_host_roundtrip": False,
    },
    "storage_preallocated": {
        "description": "Fixed particle table preallocated to the storage_grow maximum capacity.",
        "config": pf.ParticleFountainConfig(
            steps=1000,
            delay_window=0.0,
            emitter_count=256,
            particle_count=100000,
            particle_max_capacity=100000,
            command_capacity=4096,
            storage_grow_enabled=False,
            storage_growth_factor=2.0,
        ),
        "csv": True,
        "residency_mode": "gpu_resident_preallocated_table",
        "force_host_roundtrip": False,
    },
    "paging_small_chunks": {
        "description": "Paging pressure with small row chunks on a larger particle table.",
        "config": pf.ParticleFountainConfig(
            delay_window=0.0,
            emitter_count=4096,
            particle_count=600000,
            command_capacity=700000,
            paging_enabled=True,
            paging_chunk_rows=65536,
        ),
        "csv": False,
        "residency_mode": "paged_archetype_tables",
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
    final_active = [run["final_active_count"] for run in runs]
    final_fill = [run["final_fill_ratio"] for run in runs]
    final_spawned = [run["final_spawned_total"] for run in runs]
    periodic_snapshot = [run["periodic_snapshot_s"] for run in runs]
    final_snapshot = [run["final_snapshot_s"] for run in runs]
    full_download = [run["full_download_s"] for run in runs]

    cpu_compile = [mib(run["memory_after_compile"]["cpu_rss_bytes"]) for run in runs if run["memory_after_compile"]["cpu_rss_bytes"] is not None]
    cpu_run = [mib(run["memory_after_run"]["cpu_rss_bytes"]) for run in runs if run["memory_after_run"]["cpu_rss_bytes"] is not None]
    cpu_download = [mib(run["memory_after_download"]["cpu_rss_bytes"]) for run in runs if run["memory_after_download"]["cpu_rss_bytes"] is not None]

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
            "final_active_count_mean": statistics.mean(final_active),
            "final_fill_ratio_mean": statistics.mean(final_fill),
            "final_spawned_total_mean": statistics.mean(final_spawned),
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


def run_single_case(case_name, *, csv_dir=None, csv_path=None, profile_runtime=False):
    case = CASE_CONFIGS[case_name]
    config = config_with_seed(case["config"])
    if csv_path is None and csv_dir is not None:
        csv_path = str(Path(csv_dir) / f"{case_name}.csv")

    result = pf.run_particle_fountain(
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
    result["force_host_materialization"] = int(case["config"].snapshot_every) > 0
    result["host_materialization_interval"] = (
        int(case["config"].snapshot_every) if int(case["config"].snapshot_every) > 0 else None
    )
    result["force_host_synchronization"] = bool(case.get("force_host_roundtrip", False))
    return result


def main(argv):
    parser = argparse.ArgumentParser(description="Benchmark the particle fountain demo.")
    parser.add_argument(
        "--case",
        choices=sorted(CASE_CONFIGS),
        action="append",
        help="Benchmark case(s) to run. Defaults to all cases.",
    )
    parser.add_argument("--repeat", type=int, default=1, help="How many times to run each selected case.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable runtime stage profiling for all runs.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces (one file per case).")
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_quiet_argument(parser)
    args = parser.parse_args(argv)

    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    gpu_ops.stabilize_device()
    selected_cases = args.case or list(CASE_CONFIGS)
    report = {"eval_seed": EVAL_SEED, "cases": {}}
    for case_name in selected_cases:
        runs = []
        for run_idx in range(args.repeat):
            case_csv_dir = None
            if args.csv_dir:
                case_csv_dir = Path(args.csv_dir) / f"run_{run_idx + 1}"
                case_csv_dir.mkdir(parents=True, exist_ok=True)
            runs.append(
                run_single_case(
                    case_name,
                    csv_dir=case_csv_dir,
                    profile_runtime=args.profile_runtime,
                )
            )
        report["cases"][case_name] = summarize_case_runs(case_name, CASE_CONFIGS[case_name]["description"], runs)
        gpu_ops.stabilize_device()

    emit_report(report, args=args)


if __name__ == "__main__":
    main(sys.argv[1:])
