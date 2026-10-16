import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/tower_defense_benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos.tower_defense import dsl as td


TD_KERNEL_STAGES = ("spawn", "move", "prepare_attack", "attack", "projectiles", "cleanup", "trace")
TD_DEMO_COLUMNS = (
    "active_enemies",
    "entity_spawned",
    "entity_killed",
    "bullet_spawned",
    "escaped",
    "result",
)


CASE_CONFIGS = {
    "baseline_headless": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": None,
        "description": "GPU-resident headless run with no mid-run readback.",
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
        "stop_on_goal": False,
        "disable_goal_game_over": False,
        "trace_every": 0,
        "paging_enabled": False,
        "compaction_every_n_steps": 0,
        "storage_grow_enabled": False,
        "storage_check_fixed_capacity": False,
        "attack_mode": "path_index",
        "tower_bullet_storage": "buffer",
    },
    "snapshot_every_60": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": 60,
        "description": "Headless run with render-like GPU->CPU snapshot every 60 steps.",
        "residency_mode": "periodic_host_materialization",
        "force_host_roundtrip": False,
    },
    "snapshot_every_1": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": 1,
        "description": "Headless run with render-like GPU->CPU snapshot every step.",
        "residency_mode": "per_step_host_materialization",
        "force_host_roundtrip": False,
    },
    "non_gpu_resident": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": None,
        "description": "Ablation mode that forces exact host synchronization and re-upload every step.",
        "residency_mode": "per_step_host_synchronization",
        "force_host_roundtrip": True,
    },
    "tight_capacity": {
        "enemy_capacity": td.TOTAL_ENEMIES,
        "snapshot_interval": None,
        "description": "Headless run with enemy capacity tightened to total enemy count.",
        "residency_mode": "gpu_resident",
        "force_host_roundtrip": False,
    },
    "spawn_flood": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "total_enemies": td.TOTAL_ENEMIES,
        "spawn_interval_frames": 0.001,
        "snapshot_interval": None,
        "description": "Higher structural pressure with a faster enemy spawn cadence.",
        "residency_mode": "gpu_resident_structural_pressure",
        "force_host_roundtrip": False,
    },
    "paging_small_chunks": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": None,
        "description": "Paging pressure with small row chunks on the enemy archetype table.",
        "residency_mode": "paged_archetype_tables",
        "force_host_roundtrip": False,
        "paging_enabled": True,
        "paging_chunk_rows": 65536,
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
    steps = [run["steps"] for run in runs]
    compile_times = [run["compile_wall_s"] for run in runs]
    sim_times = [run["simulation_wall_s"] for run in runs]
    total_times = [run["total_wall_s"] for run in runs]
    sim_fps = [run["simulation_fps"] for run in runs]
    step_fps = [run["step_fps"] for run in runs if run.get("step_fps") is not None]
    snapshot_fps = [run["snapshot_fps"] for run in runs if run["snapshot_fps"] is not None]
    periodic_readback = [run["periodic_snapshot_s"] for run in runs]
    full_download = [run["full_download_s"] for run in runs]
    final_snapshot = [run["final_snapshot_s"] for run in runs]
    alive_end = [run["alive_entities_end"] for run in runs]
    alive_peak = [run["alive_entities_peak"] for run in runs]
    alive_mean = [run["alive_entities_mean"] for run in runs]

    return {
        "case": name,
        "description": description,
        "runs": runs,
        "summary": {
            "repeat_count": len(runs),
            "steps_mean": statistics.mean(steps),
            "compile_wall_s_mean": statistics.mean(compile_times),
            "simulation_wall_s_mean": statistics.mean(sim_times),
            "total_wall_s_mean": statistics.mean(total_times),
            "simulation_fps_mean": statistics.mean(sim_fps),
            "step_fps_mean": statistics.mean(step_fps) if step_fps else None,
            "snapshot_fps_mean": statistics.mean(snapshot_fps) if snapshot_fps else None,
            "periodic_snapshot_s_mean": statistics.mean(periodic_readback),
            "final_snapshot_s_mean": statistics.mean(final_snapshot),
            "full_download_s_mean": statistics.mean(full_download),
            "alive_entities_end_mean": statistics.mean(alive_end),
            "alive_entities_peak_mean": statistics.mean(alive_peak),
            "alive_entities_mean_mean": statistics.mean(alive_mean),
            "cpu_rss_after_compile_mib_mean": statistics.mean(
                mib(run["memory_after_compile"]["cpu_rss_bytes"]) for run in runs
                if run["memory_after_compile"]["cpu_rss_bytes"] is not None
            ),
            "cpu_rss_after_run_mib_mean": statistics.mean(
                mib(run["memory_after_run"]["cpu_rss_bytes"]) for run in runs
                if run["memory_after_run"]["cpu_rss_bytes"] is not None
            ),
            "cpu_rss_after_download_mib_mean": statistics.mean(
                mib(run["memory_after_download"]["cpu_rss_bytes"]) for run in runs
                if run["memory_after_download"]["cpu_rss_bytes"] is not None
            ),
            "gpu_pool_reserved_after_compile_mib_mean": statistics.mean(
                mib(run["memory_after_compile"]["gpu_pool_reserved_bytes"]) for run in runs
            ),
            "gpu_pool_reserved_after_run_mib_mean": statistics.mean(
                mib(run["memory_after_run"]["gpu_pool_reserved_bytes"]) for run in runs
            ),
            "gpu_pool_reserved_after_download_mib_mean": statistics.mean(
                mib(run["memory_after_download"]["gpu_pool_reserved_bytes"]) for run in runs
            ),
            "gpu_pool_used_after_run_mib_mean": statistics.mean(
                mib(run["memory_after_run"]["gpu_pool_used_bytes"]) for run in runs
            ),
            **_paging_summary(runs),
        },
    }


def _trace_row_from_counts(
    alive_count,
    spawned_count,
    killed_count,
    bullets_count,
    escaped_count,
    game_over,
    total_enemies,
    goal_escape_limit,
):
    if bool(int(game_over)) or escaped_count >= goal_escape_limit:
        result = "goal_reached"
    elif spawned_count >= total_enemies and alive_count == 0:
        result = "defended"
    else:
        result = "in_progress"
    return {
        "active_enemies": alive_count,
        "entity_spawned": spawned_count,
        "entity_killed": killed_count,
        "bullet_spawned": bullets_count,
        "escaped": escaped_count,
        "result": result,
    }


def _apply_entity_trace_row(row, trace_row):
    if trace_row is None:
        row["active_enemies"] = None
        row["entity_spawned"] = None
        row["entity_killed"] = None
        row["bullet_spawned"] = None
        row["escaped"] = None
        row["result"] = None
        return
    row["active_enemies"] = trace_row["active_enemies"]
    row["entity_spawned"] = trace_row["entity_spawned"]
    row["entity_killed"] = trace_row["entity_killed"]
    row["bullet_spawned"] = trace_row["bullet_spawned"]
    row["escaped"] = trace_row["escaped"]
    row["result"] = trace_row["result"]


def _build_trace_from_download(out, steps, trace_every, total_enemies, goal_escape_limit):
    if trace_every <= 0:
        return [], None, None

    alive = out["buffers"]["td_trace_alive"][:steps]
    spawned = out["buffers"]["td_trace_spawned"][:steps]
    killed = out["buffers"]["td_trace_killed"][:steps]
    bullets = out["buffers"]["td_trace_bullets_spawned"][:steps]
    escaped = out["buffers"]["td_trace_escaped"][:steps]
    game_over = out["buffers"]["td_trace_game_over"][:steps]

    trace = []
    for step in range(trace_every, steps + 1, trace_every):
        idx = step - 1
        trace.append(
            {
                "step": step,
                **_trace_row_from_counts(
                    int(alive[idx]),
                    int(spawned[idx]),
                    int(killed[idx]),
                    int(bullets[idx]),
                    int(escaped[idx]),
                    game_over[idx],
                    total_enemies,
                    goal_escape_limit,
                ),
            }
        )

    if steps % trace_every != 0:
        idx = steps - 1
        trace.append(
            {
                "step": steps,
                **_trace_row_from_counts(
                    int(alive[idx]),
                    int(spawned[idx]),
                    int(killed[idx]),
                    int(bullets[idx]),
                    int(escaped[idx]),
                    game_over[idx],
                    total_enemies,
                    goal_escape_limit,
                ),
            }
        )

    alive_peak = int(alive.max()) if len(alive) else 0
    alive_mean = float(alive.mean()) if len(alive) else 0.0
    return trace, alive_peak, alive_mean


def _trace_lookup(per_step_trace):
    return {int(row["step"]): row for row in per_step_trace}


def write_trace_csv(result, csv_path):
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=TD_KERNEL_STAGES,
        demo_columns=TD_DEMO_COLUMNS,
    )


def _run_until_goal(exe, max_steps):
    return td.run_until_goal(exe, max_steps)


def run_single_case(
    case_name,
    *,
    profile_runtime=False,
    trace_every=0,
    csv_path=None,
    goal_escape_limit_override=None,
):
    config = CASE_CONFIGS[case_name]
    effective_trace_every = int(trace_every)
    csv_requested = csv_path is not None
    if csv_requested and effective_trace_every <= 0:
        effective_trace_every = int(config.get("trace_every", 0))
        if effective_trace_every <= 0:
            effective_trace_every = 1
    effective_profile_runtime = bool(profile_runtime)
    stop_on_goal = bool(config.get("stop_on_goal", True))
    sim_step_seconds = float(td.SIM_STEP_SECONDS)
    total_enemies = int(config.get("total_enemies", td.TOTAL_ENEMIES))
    requested_goal_escape_limit = (
        td.GOAL_ESCAPE_LIMIT if goal_escape_limit_override is None else int(goal_escape_limit_override)
    )
    effective_goal_escape_limit = (
        max(total_enemies + 1, requested_goal_escape_limit)
        if bool(config.get("disable_goal_game_over", False))
        else requested_goal_escape_limit
    )

    compile_start = time.perf_counter()
    bundle = td.create_tower_defense_executable(
        enemy_capacity=config["enemy_capacity"],
        total_enemies=total_enemies,
        enemy_hp=config.get("enemy_hp", td.ENEMY_HP),
        spawn_interval_frames=config.get("spawn_interval_frames", td.SPAWN_INTERVAL),
        fire_interval_frames=config.get("fire_interval_frames", td.FIRE_INTERVAL),
        bullet_capacity=config.get("bullet_capacity", td.BULLET_CAPACITY),
        goal_escape_limit=effective_goal_escape_limit,
        paging_enabled=config.get("paging_enabled", False),
        paging_automatic=config.get("paging_automatic", True),
        paging_device_budget_bytes=config.get("paging_device_budget_bytes"),
        paging_pin_host=config.get("paging_pin_host", True),
        paging_headroom_bytes=config.get("paging_headroom_bytes", 8 * 1024 * 1024),
        paging_chunk_rows=config.get("paging_chunk_rows", 262144),
        compaction_every_n_steps=config.get("compaction_every_n_steps", 0),
        storage_grow_enabled=config.get("storage_grow_enabled", False),
        storage_check_fixed_capacity=config.get("storage_check_fixed_capacity", False),
        attack_mode=config.get("attack_mode", "path_index"),
        tower_bullet_storage=config.get("tower_bullet_storage", "buffer"),
        enable_profiling=effective_profile_runtime,
        trace_steps=td.SIM_STEPS if effective_trace_every > 0 else 0,
    )
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    snapshot_interval = config["snapshot_interval"]
    residency_mode = config.get("residency_mode", "gpu_resident")
    force_host_roundtrip = bool(config.get("force_host_roundtrip", False))
    snapshot_count = 0
    periodic_snapshot_s = 0.0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0

    sim_start = time.perf_counter()
    if csv_requested:
        steps = 0
        goal_escape_limit = td.goal_escape_limit_on_world(exe.world)
        while steps < td.SIM_STEPS:
            profile_before = trace.capture_profile_counters(exe) if effective_profile_runtime else None
            step_start = time.perf_counter()
            exe.step(1)
            step_elapsed = time.perf_counter() - step_start
            cumulative_wall_time_s += step_elapsed
            steps += 1

            host_materialization_s = 0.0
            if force_host_roundtrip:
                roundtrip = exe.force_host_roundtrip()
                host_materialization_s = roundtrip["host_roundtrip_s"]
            elif snapshot_interval is not None and steps % snapshot_interval == 0:
                snapshot_start = time.perf_counter()
                td.read_render_snapshot(exe.world)
                host_materialization_s = time.perf_counter() - snapshot_start
                snapshot_count += 1
            periodic_snapshot_s += host_materialization_s

            profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                exe,
                profile_before,
                TD_KERNEL_STAGES,
                enable_profiling=effective_profile_runtime,
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=steps,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=TD_KERNEL_STAGES,
                demo_fields={},
                host_materialization_s=host_materialization_s,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )
            if stop_on_goal and td.goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
                break
    elif force_host_roundtrip:
        steps = 0
        goal_escape_limit = td.goal_escape_limit_on_world(exe.world)
        while steps < td.SIM_STEPS:
            exe.step(1)
            roundtrip = exe.force_host_roundtrip()
            periodic_snapshot_s += roundtrip["host_roundtrip_s"]
            snapshot_count += 1
            steps += 1
            if stop_on_goal and td.goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
                break
    elif snapshot_interval is None:
        if stop_on_goal:
            steps = _run_until_goal(exe, td.SIM_STEPS)
        else:
            exe.run(td.SIM_STEPS)
            steps = td.SIM_STEPS
    else:
        steps = 0
        goal_escape_limit = td.goal_escape_limit_on_world(exe.world)
        while steps < td.SIM_STEPS:
            exe.step(1)
            steps += 1
            if steps % snapshot_interval != 0:
                if stop_on_goal and td.goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
                    break
                continue
            snapshot_start = time.perf_counter()
            snapshot = td.read_render_snapshot(exe.world)
            periodic_snapshot_s += time.perf_counter() - snapshot_start
            snapshot_count += 1
            if stop_on_goal and td.goal_reached_on_world(exe.world, goal_escape_limit=goal_escape_limit):
                break
    simulation_wall_s = time.perf_counter() - sim_start

    memory_after_run = exe.memory_stats()
    final_snapshot_start = time.perf_counter()
    final_snapshot = td.read_render_snapshot(exe.world)
    final_snapshot_s = time.perf_counter() - final_snapshot_start

    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    memory_after_download = exe.memory_stats()
    per_step_trace, alive_peak, alive_mean = _build_trace_from_download(
        out,
        steps,
        effective_trace_every,
        final_snapshot["total_enemies"],
        final_snapshot["goal_escape_limit"],
    )
    trace_by_step = _trace_lookup(per_step_trace)
    if per_frame_metrics:
        for row in per_frame_metrics:
            _apply_entity_trace_row(row, trace_by_step.get(int(row["frame"])))

    profile = exe.get_profile() if effective_profile_runtime else None
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    result = {
        "case": case_name,
        "description": config["description"],
        "profile_runtime": effective_profile_runtime,
        "profile_runtime_requested": bool(profile_runtime),
        "enemy_capacity": config["enemy_capacity"],
        "goal_escape_limit": int(final_snapshot["goal_escape_limit"]),
        "requested_goal_escape_limit": int(requested_goal_escape_limit),
        "goal_game_over_disabled": bool(config.get("disable_goal_game_over", False)),
        "residency_mode": residency_mode,
        "force_host_materialization": bool(snapshot_interval) or force_host_roundtrip,
        "host_materialization_interval": 1 if force_host_roundtrip else (int(snapshot_interval) if snapshot_interval is not None else None),
        "force_host_synchronization": force_host_roundtrip,
        "snapshot_interval": snapshot_interval,
        "steps": steps,
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "simulation_fps": csvm.run_simulation_fps(steps, simulation_wall_s, sim_step_seconds=sim_step_seconds),
        "step_fps": csvm.run_step_fps(steps, simulation_wall_s),
        "sim_step_seconds": sim_step_seconds,
        "simulation_time_s": csvm.simulation_time_s(steps, sim_step_seconds),
        "snapshot_count": snapshot_count,
        "snapshot_fps": (snapshot_count / simulation_wall_s) if snapshot_count > 0 and simulation_wall_s > 0 else None,
        "periodic_snapshot_s": periodic_snapshot_s,
        "host_materialization_s": periodic_snapshot_s,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "memory_after_compile": memory_after_compile,
        "memory_after_run": memory_after_run,
        "memory_after_download": memory_after_download,
        "final_result": td.final_result(final_snapshot),
        "spawned": final_snapshot["spawned"],
        "killed": final_snapshot["killed"],
        "escaped": final_snapshot["escaped"],
        "remaining": final_snapshot["active_count"],
        "alive_entities_end": int(final_snapshot["active_count"]),
        "alive_entities_peak": int(alive_peak if alive_peak is not None else final_snapshot["active_count"]),
        "alive_entities_mean": float(alive_mean if alive_mean is not None else final_snapshot["active_count"]),
        "trace_every": int(effective_trace_every),
        "trace_is_intrusive": False,
        "trace_capture_mode": "gpu_buffer_end_download" if effective_trace_every > 0 else "none",
        "per_step_trace": per_step_trace,
        "per_frame_metrics": per_frame_metrics,
        "runtime_profile": profile,
    }
    return result


def run_child_case(case_name, *, profile_runtime=False, trace_every=0):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--case",
        case_name,
        "--json",
    ]
    if profile_runtime:
        cmd.append("--profile-runtime")
    if trace_every > 0:
        cmd.extend(["--trace-every", str(trace_every)])
    completed = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def orchestrate(repeats):
    report = {"eval_seed": EVAL_SEED, "cases": {}, "profiled_baseline": None}
    for case_name, config in CASE_CONFIGS.items():
        runs = [run_child_case(case_name) for _ in range(repeats)]
        report["cases"][case_name] = summarize_case_runs(case_name, config["description"], runs)
    report["profiled_baseline"] = run_child_case("baseline_headless", profile_runtime=True)
    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark the tower defense demo.")
    parser.add_argument("--case", choices=sorted(CASE_CONFIGS), help="Run a single benchmark case.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--csv", help="Write the per-step trace to a CSV file.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces (one file per case/run).")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable runtime stage profiling.")
    parser.add_argument(
        "--trace-every",
        type=int,
        default=0,
        help="Sample per-step alive/spawned/killed/escaped trace every N steps. This adds readback overhead.",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Repeat count for the aggregate benchmark run.")
    parser.add_argument("--repeat", type=int, dest="repeats", help="Alias for --repeats.")
    parser.add_argument(
        "--goal-escape-limit",
        type=int,
        help="Override the number of escaped enemies required to end the run.",
    )
    from strata.demos._shared.cli import add_quiet_argument

    add_quiet_argument(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.case:
        from strata.demos._shared.cli import resolve_csv_path

        runs = []
        for run_idx in range(args.repeats):
            csv_path = resolve_csv_path(
                case_name=args.case,
                run_idx=run_idx,
                csv_path=args.csv if run_idx == 0 else None,
                csv_dir=args.csv_dir,
            )
            result = run_single_case(
                args.case,
                profile_runtime=args.profile_runtime,
                trace_every=args.trace_every,
                csv_path=csv_path,
                goal_escape_limit_override=args.goal_escape_limit,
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
        for case_name in CASE_CONFIGS:
            runs = []
            for run_idx in range(args.repeats):
                csv_path = resolve_csv_path(
                    case_name=case_name,
                    run_idx=run_idx,
                    csv_dir=args.csv_dir,
                )
                result = run_single_case(
                    case_name,
                    profile_runtime=args.profile_runtime,
                    trace_every=args.trace_every,
                    csv_path=csv_path,
                    goal_escape_limit_override=args.goal_escape_limit,
                )
                if csv_path:
                    write_trace_csv(result, csv_path)
                runs.append(result)
            report["cases"][case_name] = summarize_case_runs(case_name, CASE_CONFIGS[case_name]["description"], runs)
        if args.profile_runtime and "baseline_headless" in CASE_CONFIGS:
            report["profiled_baseline"] = run_single_case(
                "baseline_headless",
                profile_runtime=True,
                goal_escape_limit_override=args.goal_escape_limit,
            )
        from strata.demos._shared.cli import emit_report

        emit_report(report, args=args)


if __name__ == "__main__":
    main(sys.argv[1:])
