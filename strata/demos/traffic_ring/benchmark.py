import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/traffic_ring_benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos._shared.workload_seed import config_with_seed
from strata.demos.traffic_ring import dsl as tr


TR_KERNEL_STAGES = ("prepare", "mark", "update", "trace")
TR_DEMO_COLUMNS = ("occupied_cells", "density", "mean_speed", "flow")
SIM_STEP_SECONDS = 1.0


BASE_CONFIG = tr.TrafficRingConfig()

CASE_CONFIGS = {
    "baseline_headless": {
        "description": "Headless ring-road run with no mid-run snapshot.",
        "config": BASE_CONFIG,
        "snapshot_interval": None,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "snapshot_every_60": {
        "description": "Headless ring-road run with snapshot every 60 steps.",
        "config": BASE_CONFIG,
        "snapshot_interval": 60,
        "residency_mode": "periodic_host_materialization",
        "force_host_roundtrip": False,
    },
    "snapshot_every_1": {
        "description": "Headless ring-road run with snapshot every step.",
        "config": BASE_CONFIG,
        "snapshot_interval": 1,
        "residency_mode": "per_step_host_materialization",
        "force_host_roundtrip": False,
    },
    "non_gpu_resident": {
        "description": "Ablation mode that forces exact host synchronization and re-upload every step.",
        "config": BASE_CONFIG,
        "snapshot_interval": None,
        "residency_mode": "per_step_host_synchronization",
        "force_host_roundtrip": True,
    },
    "high_density": {
        "description": "Higher density run on the same ring length.",
        "config": tr.TrafficRingConfig(density=0.5),
        "snapshot_interval": None,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "near_jam": {
        "description": "Near-jam fixed-entity pressure case on the default ring.",
        "config": tr.TrafficRingConfig(density=0.95),
        "snapshot_interval": None,
        "residency_mode": "gpu_resident_fixed_entity_pressure",
        "force_host_roundtrip": False,
    },
    "long_ring": {
        "description": "Larger ring with the same nominal density.",
        "config": tr.TrafficRingConfig(road_length=1024, density=0.25),
        "snapshot_interval": None,
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "paging_small_chunks": {
        "description": "Paging pressure with small row chunks on the car archetype table.",
        "config": tr.TrafficRingConfig(paging_enabled=True, paging_chunk_rows=8192),
        "snapshot_interval": None,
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


def write_trace_csv(result, csv_path):
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=TR_KERNEL_STAGES,
        demo_columns=TR_DEMO_COLUMNS,
    )


def summarize_case_runs(name, description, runs):
    compile_times = [run["compile_wall_s"] for run in runs]
    sim_times = [run["simulation_wall_s"] for run in runs]
    total_times = [run["total_wall_s"] for run in runs]
    sim_fps = [run["simulation_fps"] for run in runs if run["simulation_fps"] is not None]
    step_fps = [run["step_fps"] for run in runs if run.get("step_fps") is not None]
    kernel_fps = [run["kernel_stage_fps"] for run in runs if run["kernel_stage_fps"] is not None]
    final_mean_speed = [run["final_mean_speed"] for run in runs]
    final_flow = [run["final_flow"] for run in runs]
    occupied_cells = [run["occupied_cells"] for run in runs]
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
            "final_mean_speed_mean": statistics.mean(final_mean_speed),
            "final_flow_mean": statistics.mean(final_flow),
            "occupied_cells_mean": statistics.mean(occupied_cells),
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
    snapshot_interval = case["snapshot_interval"]
    residency_mode = case.get("residency_mode", "gpu_resident")
    force_host_roundtrip = bool(case.get("force_host_roundtrip", False))
    effective_profile_runtime = bool(profile_runtime)
    csv_requested = csv_path is not None
    sim_step_seconds = SIM_STEP_SECONDS

    compile_start = time.perf_counter()
    bundle = tr.create_traffic_ring_executable(config, enable_profiling=effective_profile_runtime)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    periodic_snapshot_s = 0.0
    snapshot_count = 0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0

    simulation_start = time.perf_counter()
    if csv_requested:
        steps = 0
        while steps < config.steps:
            profile_before = trace.capture_profile_counters(exe) if effective_profile_runtime else None
            step_start = time.perf_counter()
            exe.step(1)
            step_elapsed = time.perf_counter() - step_start
            cumulative_wall_time_s += step_elapsed
            steps += 1

            if force_host_roundtrip:
                roundtrip = exe.force_host_roundtrip()
                host_materialization_s = roundtrip["host_roundtrip_s"]
                snapshot = tr.read_traffic_snapshot_cpu(exe)
            else:
                snapshot_start = time.perf_counter()
                snapshot = tr.read_traffic_snapshot(exe)
                host_materialization_s = time.perf_counter() - snapshot_start
                snapshot_count += 1
            periodic_snapshot_s += host_materialization_s
            if force_host_roundtrip:
                snapshot_count += 1
            summary = tr.summarize_snapshot(snapshot, config, step=steps)

            profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                exe,
                profile_before,
                TR_KERNEL_STAGES,
                enable_profiling=effective_profile_runtime,
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=steps,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=TR_KERNEL_STAGES,
                demo_fields={
                    "occupied_cells": int(summary["occupied_cells"]),
                    "density": float(summary["density"]),
                    "mean_speed": float(summary["mean_speed"]),
                    "flow": float(summary["flow"]),
                },
                host_materialization_s=host_materialization_s,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )
    elif force_host_roundtrip:
        steps = 0
        while steps < config.steps:
            exe.step(1)
            roundtrip = exe.force_host_roundtrip()
            periodic_snapshot_s += roundtrip["host_roundtrip_s"]
            snapshot_count += 1
            steps += 1
    elif snapshot_interval is None:
        exe.run(config.steps)
        steps = config.steps
    else:
        steps = 0
        while steps < config.steps:
            exe.step(1)
            steps += 1
            if steps % snapshot_interval != 0:
                continue
            snapshot_start = time.perf_counter()
            tr.read_traffic_snapshot(exe)
            periodic_snapshot_s += time.perf_counter() - snapshot_start
            snapshot_count += 1
    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()
    final_snapshot_start = time.perf_counter()
    final_snapshot = tr.read_traffic_snapshot(exe)
    final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_snapshot_summary = tr.summarize_snapshot(final_snapshot, config, step=steps)

    full_download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - full_download_start
    memory_after_download = exe.memory_stats()

    final_report = tr.summarize_result(out, config)
    profile = exe.get_profile() if effective_profile_runtime else None
    stage_time_total_s = sum(profile["stage_time_s"].values()) if profile is not None else None
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s

    return {
        "case": case_name,
        "description": case["description"],
        "config": asdict(config),
        "profile_runtime": effective_profile_runtime,
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "residency_mode": residency_mode,
        "force_host_materialization": bool(snapshot_interval) or force_host_roundtrip,
        "host_materialization_interval": 1 if force_host_roundtrip else (int(snapshot_interval) if snapshot_interval is not None else None),
        "force_host_synchronization": force_host_roundtrip,
        "steps": steps,
        "simulation_fps": csvm.run_simulation_fps(steps, simulation_wall_s, sim_step_seconds=sim_step_seconds),
        "step_fps": csvm.run_step_fps(steps, simulation_wall_s),
        "sim_step_seconds": sim_step_seconds,
        "simulation_time_s": csvm.simulation_time_s(steps, sim_step_seconds),
        "kernel_stage_fps": (steps / stage_time_total_s) if stage_time_total_s not in (None, 0.0) else None,
        "snapshot_interval": snapshot_interval,
        "snapshot_count": snapshot_count,
        "snapshot_fps": (snapshot_count / simulation_wall_s) if snapshot_count > 0 and simulation_wall_s > 0 else None,
        "periodic_snapshot_s": periodic_snapshot_s,
        "host_materialization_s": periodic_snapshot_s,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "memory_after_compile": memory_after_compile,
        "memory_after_run": memory_after_run,
        "memory_after_download": memory_after_download,
        "occupied_cells": int(final_report["occupied_cells"]),
        "density": float(final_report["density"]),
        "final_mean_speed": float(final_report["final_mean_speed"]),
        "final_flow": float(final_report["final_flow"]),
        "final_snapshot_summary": final_snapshot_summary,
        "trace_mean_speed": final_report["trace_mean_speed"],
        "trace_flow": final_report["trace_flow"],
        "per_frame_metrics": per_frame_metrics,
        "runtime_profile": profile,
    }


def run_child_case(case_name, *, profile_runtime=False):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--case",
        case_name,
        "--json",
    ]
    if profile_runtime:
        cmd.append("--profile-runtime")
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def orchestrate(repeat):
    report = {"cases": {}, "profiled_baseline": None}
    for case_name, case in CASE_CONFIGS.items():
        runs = [run_child_case(case_name) for _ in range(repeat)]
        report["cases"][case_name] = summarize_case_runs(case_name, case["description"], runs)
    report["profiled_baseline"] = run_child_case("baseline_headless", profile_runtime=True)
    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark the traffic ring demo.")
    parser.add_argument("--case", choices=sorted(CASE_CONFIGS), help="Run a single benchmark case.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--csv", help="Write per-step metrics to a CSV file.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces (one file per case/run).")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument("--repeat", type=int, default=2, help="Repeat count for the aggregate benchmark run.")
    parser.add_argument("--repeats", type=int, dest="repeat", help="Alias for --repeat.")
    from strata.demos._shared.cli import add_quiet_argument

    add_quiet_argument(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.case:
        from strata.demos._shared.cli import resolve_csv_path

        runs = []
        for run_idx in range(args.repeat):
            csv_path = resolve_csv_path(
                case_name=args.case,
                run_idx=run_idx,
                csv_path=args.csv if run_idx == 0 else None,
                csv_dir=args.csv_dir,
            )
            result = run_single_case(
                args.case,
                profile_runtime=args.profile_runtime,
                csv_path=csv_path,
            )
            if csv_path:
                write_trace_csv(result, csv_path)
            runs.append(result)
        result = summarize_case_runs(args.case, CASE_CONFIGS[args.case]["description"], runs)
        from strata.demos._shared.cli import emit_report

        emit_report(result, args=args)
    else:
        from strata.demos._shared.cli import resolve_csv_path

        report = {"eval_seed": EVAL_SEED, "cases": {}}
        for case_name, case in CASE_CONFIGS.items():
            runs = []
            for run_idx in range(args.repeat):
                csv_path = resolve_csv_path(case_name=case_name, run_idx=run_idx, csv_dir=args.csv_dir)
                result = run_single_case(
                    case_name,
                    profile_runtime=args.profile_runtime,
                    csv_path=csv_path,
                )
                if csv_path:
                    write_trace_csv(result, csv_path)
                runs.append(result)
            report["cases"][case_name] = summarize_case_runs(case_name, case["description"], runs)
        report["profiled_baseline"] = run_single_case("baseline_headless", profile_runtime=True)
        from strata.demos._shared.cli import emit_report

        emit_report(report, args=args)


if __name__ == "__main__":
    main(sys.argv[1:])
