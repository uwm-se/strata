import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cupy as cp

# Allow the benchmark to be run directly via
# `python strata/demos/tower_defense_handwritten_benchmark.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos._shared.eval_defaults import EVAL_SEED
from strata.demos._shared.handwritten_runtime import gpu_memory_stats, release_device_memory
from strata.demos.tower_defense import handwritten as hw
from strata.demos.tower_defense import dsl as td
from strata.demos.tower_defense.benchmark import TD_DEMO_COLUMNS, TD_KERNEL_STAGES


HW_KERNEL_STAGES = TD_KERNEL_STAGES


CASE_CONFIGS = {
    "baseline_headless": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": None,
        "description": "GPU handwritten headless run with no mid-run snapshot.",
        "stop_on_goal": False,
        "disable_goal_game_over": False,
        "trace_every": 0,
    },
    "snapshot_every_60": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": 60,
        "description": "GPU handwritten run with snapshot-like state materialization every 60 steps.",
    },
    "snapshot_every_1": {
        "enemy_capacity": td.ENEMY_CAPACITY,
        "snapshot_interval": 1,
        "description": "GPU handwritten run with snapshot-like state materialization every step.",
    },
    "tight_capacity": {
        "enemy_capacity": td.TOTAL_ENEMIES,
        "snapshot_interval": None,
        "description": "GPU handwritten run with enemy capacity tightened to total enemy count.",
    },
}


def memory_stats():
    return gpu_memory_stats()


def mib(value):
    if value is None:
        return None
    return value / (1024.0 * 1024.0)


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

    cpu_compile = [mib(run["memory_after_compile"]["cpu_rss_bytes"]) for run in runs if run["memory_after_compile"]["cpu_rss_bytes"] is not None]
    cpu_run = [mib(run["memory_after_run"]["cpu_rss_bytes"]) for run in runs if run["memory_after_run"]["cpu_rss_bytes"] is not None]
    cpu_download = [
        mib(run["memory_after_download"]["cpu_rss_bytes"]) for run in runs if run["memory_after_download"]["cpu_rss_bytes"] is not None
    ]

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
            "cpu_rss_after_compile_mib_mean": statistics.mean(cpu_compile) if cpu_compile else None,
            "cpu_rss_after_run_mib_mean": statistics.mean(cpu_run) if cpu_run else None,
            "cpu_rss_after_download_mib_mean": statistics.mean(cpu_download) if cpu_download else None,
            "gpu_pool_reserved_after_compile_mib_mean": None,
            "gpu_pool_reserved_after_run_mib_mean": None,
            "gpu_pool_reserved_after_download_mib_mean": None,
            "gpu_pool_used_after_run_mib_mean": None,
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


def _build_trace_from_arrays(simulation, steps, trace_every, total_enemies, goal_escape_limit):
    if trace_every <= 0:
        return [], None, None

    alive = simulation.trace_alive[:steps]
    spawned = simulation.trace_spawned[:steps]
    killed = simulation.trace_killed[:steps]
    bullets = simulation.trace_bullets_spawned[:steps]
    escaped = simulation.trace_escaped[:steps]
    game_over = simulation.trace_game_over[:steps]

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
        stage_names=HW_KERNEL_STAGES,
        demo_columns=TD_DEMO_COLUMNS,
    )


def _empty_profile():
    return {
        "steps": 0,
        "initial_upload_s": 0.0,
        "plan_refresh_s": 0.0,
        "host_sync_to_cpu_s": 0.0,
        "host_upload_s": 0.0,
        "download_s": 0.0,
        "stage_time_s": {
            "spawn": 0.0,
            "move": 0.0,
            "prepare_attack": 0.0,
            "attack": 0.0,
            "projectiles": 0.0,
            "cleanup": 0.0,
            "trace": 0.0,
        },
        "stage_calls": {
            "spawn": 0,
            "move": 0,
            "prepare_attack": 0,
            "attack": 0,
            "projectiles": 0,
            "cleanup": 0,
            "trace": 0,
        },
        "stage_metadata": {
            "spawn": {"execution_domain": "device", "system_names": ["spawn_stage"], "op_count": 1},
            "move": {"execution_domain": "device", "system_names": ["move_stage"], "op_count": 1},
            "attack": {"execution_domain": "device", "system_names": ["prepare_attack_stage", "attack_stage"], "op_count": 2},
            "cleanup": {"execution_domain": "device", "system_names": ["cleanup_stage"], "op_count": 1},
            "trace": {"execution_domain": "device", "system_names": ["trace_stage"], "op_count": 1},
        },
    }


def _time_stage_event(stage_name, stage_fn):
    start_event = cp.cuda.Event()
    end_event = cp.cuda.Event()
    start_event.record()
    stage_fn()
    end_event.record()
    return stage_name, start_event, end_event


def _profiled_step(simulation, profile):
    simulation.frame += 1

    timed_stages = [
        _time_stage_event("spawn", simulation.spawn_stage),
    ]
    simulation.world.apply_structural()
    timed_stages.append(_time_stage_event("move", simulation.move_stage))
    simulation.world.apply_structural()
    timed_stages.append(_time_stage_event("prepare_attack", simulation.prepare_attack_stage))
    timed_stages.append(_time_stage_event("attack", simulation.attack_stage))
    timed_stages.append(_time_stage_event("projectiles", simulation.projectiles_stage))
    timed_stages.append(_time_stage_event("cleanup", simulation.cleanup_stage))
    simulation.world.apply_structural()
    timed_stages.append(_time_stage_event("trace", simulation.trace_stage))

    # All kernels are queued before this sync; events avoid a CPU sync after each stage.
    timed_stages[-1][2].synchronize()
    elapsed_by_stage = {
        stage_name: cp.cuda.get_elapsed_time(start_event, end_event) / 1000.0
        for stage_name, start_event, end_event in timed_stages
    }

    profile["steps"] = simulation.frame
    for stage_name, elapsed_s in elapsed_by_stage.items():
        profile["stage_time_s"][stage_name] += elapsed_s
    profile["stage_calls"]["spawn"] += 1
    profile["stage_calls"]["move"] += 1
    profile["stage_calls"]["prepare_attack"] += 1
    profile["stage_calls"]["attack"] += 1
    profile["stage_calls"]["projectiles"] += 1
    profile["stage_calls"]["cleanup"] += 1
    profile["stage_calls"]["trace"] += 1

    return {
        "spawn": elapsed_by_stage["spawn"],
        "move": elapsed_by_stage["move"],
        "prepare_attack": elapsed_by_stage["prepare_attack"],
        "attack": elapsed_by_stage["attack"],
        "projectiles": elapsed_by_stage["projectiles"],
        "cleanup": elapsed_by_stage["cleanup"],
        "trace": elapsed_by_stage["trace"],
    }


def _goal_reached(simulation):
    return simulation.game_over or simulation.escaped >= simulation.goal_escape_limit


def run_single_case(
    case_name,
    *,
    profile_runtime=False,
    trace_every=0,
    csv_path=None,
    steps_override=None,
    enemy_capacity_override=None,
    total_enemies_override=None,
    goal_escape_limit_override=None,
    attack_mode="path_index",
):
    case = CASE_CONFIGS[case_name]
    steps = int(td.SIM_STEPS if steps_override is None else steps_override)
    enemy_capacity = int(case["enemy_capacity"] if enemy_capacity_override is None else enemy_capacity_override)
    total_enemies = int(td.TOTAL_ENEMIES if total_enemies_override is None else total_enemies_override)
    effective_trace_every = int(trace_every)
    csv_requested = csv_path is not None
    if csv_requested and effective_trace_every <= 0:
        effective_trace_every = int(case.get("trace_every", 0))
        if effective_trace_every <= 0:
            effective_trace_every = 1
    effective_profile_runtime = bool(profile_runtime)
    stop_on_goal = bool(case.get("stop_on_goal", True))
    sim_step_seconds = float(td.SIM_STEP_SECONDS)
    requested_goal_escape_limit = (
        td.GOAL_ESCAPE_LIMIT if goal_escape_limit_override is None else int(goal_escape_limit_override)
    )
    effective_goal_escape_limit = (
        max(total_enemies + 1, requested_goal_escape_limit)
        if bool(case.get("disable_goal_game_over", False))
        else requested_goal_escape_limit
    )

    compile_start = time.perf_counter()
    config = hw.HandwrittenTowerDefenseConfig(
        steps=steps,
        enemy_capacity=enemy_capacity,
        total_enemies=total_enemies,
        enemy_hp=td.ENEMY_HP,
        enemy_speed=td.ENEMY_SPEED,
        spawn_interval_frames=td.SPAWN_INTERVAL,
        fire_interval_frames=td.FIRE_INTERVAL,
        sim_step_seconds=td.SIM_STEP_SECONDS,
        goal_escape_limit=effective_goal_escape_limit,
        trace_steps=steps if effective_trace_every > 0 else 0,
        attack_mode=attack_mode,
    )
    bundle = hw.create_handwritten_tower_defense(config)
    compile_wall_s = time.perf_counter() - compile_start
    simulation = bundle["simulation"]

    profile = _empty_profile()
    memory_after_compile = memory_stats()
    snapshot_interval = case["snapshot_interval"]
    snapshot_count = 0
    periodic_snapshot_s = 0.0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0

    sim_start = time.perf_counter()
    if csv_requested:
        steps = 0
        while steps < config.steps:
            step_start = time.perf_counter()
            if effective_profile_runtime:
                stage_delta = _profiled_step(simulation, profile)
            else:
                simulation.step()
                stage_delta = {}
            step_elapsed = time.perf_counter() - step_start
            cumulative_wall_time_s += step_elapsed
            steps += 1

            metrics_start = time.perf_counter()
            stats = memory_stats() if effective_profile_runtime else {}
            metrics_capture_s = time.perf_counter() - metrics_start
            profile_fields = (
                trace.profile_fields_from_stage_times(stage_delta, HW_KERNEL_STAGES, memory_stats=stats)
                if effective_profile_runtime and stage_delta
                else None
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=steps,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=HW_KERNEL_STAGES,
                demo_fields={},
                host_materialization_s=0.0,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )
            if stop_on_goal and _goal_reached(simulation):
                break
    elif snapshot_interval is None:
        if effective_profile_runtime:
            steps = 0
            while steps < config.steps:
                _profiled_step(simulation, profile)
                steps += 1
                if stop_on_goal and _goal_reached(simulation):
                    break
        else:
            if stop_on_goal:
                steps = simulation.run_until_goal(config.steps)
            else:
                simulation.run(config.steps)
                steps = int(config.steps)
    else:
        steps = 0
        while steps < config.steps:
            if effective_profile_runtime:
                _profiled_step(simulation, profile)
            else:
                simulation.step()
            steps += 1
            if steps % snapshot_interval != 0:
                if stop_on_goal and _goal_reached(simulation):
                    break
                continue
            snapshot_start = time.perf_counter()
            simulation.snapshot()
            periodic_snapshot_s += time.perf_counter() - snapshot_start
            snapshot_count += 1
            if stop_on_goal and _goal_reached(simulation):
                break
    simulation_wall_s = time.perf_counter() - sim_start

    memory_after_run = memory_stats()
    final_snapshot_start = time.perf_counter()
    final_snapshot = simulation.snapshot()
    final_snapshot_s = time.perf_counter() - final_snapshot_start

    download_start = time.perf_counter()
    full_download = {
        "buffers": {
            "td_trace_alive": simulation.trace_alive.copy(),
            "td_trace_spawned": simulation.trace_spawned.copy(),
            "td_trace_killed": simulation.trace_killed.copy(),
            "td_trace_escaped": simulation.trace_escaped.copy(),
            "td_trace_game_over": simulation.trace_game_over.copy(),
            "td_trace_bullets_spawned": simulation.trace_bullets_spawned.copy(),
        }
    }
    full_download_s = time.perf_counter() - download_start
    memory_after_download = memory_stats()

    per_step_trace, alive_peak, alive_mean = _build_trace_from_arrays(
        simulation,
        steps,
        effective_trace_every,
        final_snapshot["total_enemies"],
        final_snapshot["goal_escape_limit"],
    )
    trace_by_step = _trace_lookup(per_step_trace)
    if per_frame_metrics:
        for row in per_frame_metrics:
            _apply_entity_trace_row(row, trace_by_step.get(int(row["frame"])))
        final_trace_row = trace_by_step.get(int(per_frame_metrics[-1]["frame"]))
        if final_trace_row is not None:
            _apply_entity_trace_row(per_frame_metrics[-1], final_trace_row)
        else:
            per_frame_metrics[-1].update(
                {
                    "active_enemies": int(final_snapshot["active_count"]),
                    "entity_spawned": int(final_snapshot["spawned"]),
                    "entity_killed": int(final_snapshot["killed"]),
                    "bullet_spawned": int(final_snapshot["bullets_spawned"]),
                    "escaped": int(final_snapshot["escaped"]),
                    "result": td.final_result(final_snapshot),
                }
            )

    runtime_profile = None
    if effective_profile_runtime:
        profile["download_s"] = full_download_s
        runtime_profile = {
            **profile,
            "memory": memory_after_download,
        }

    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    result = {
        "case": case_name,
        "description": case["description"],
        "profile_runtime": effective_profile_runtime,
        "profile_runtime_requested": bool(profile_runtime),
        "enemy_capacity": enemy_capacity,
        "goal_escape_limit": int(final_snapshot["goal_escape_limit"]),
        "requested_goal_escape_limit": int(requested_goal_escape_limit),
        "goal_game_over_disabled": bool(case.get("disable_goal_game_over", False)),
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
        "trace_capture_mode": "cpu_trace_buffer_end_download" if effective_trace_every > 0 else "none",
        "per_step_trace": per_step_trace,
        "per_frame_metrics": per_frame_metrics,
        "runtime_profile": runtime_profile,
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
    report = {"cases": {}, "profiled_baseline": None}
    for case_name, case in CASE_CONFIGS.items():
        runs = [run_child_case(case_name) for _ in range(repeats)]
        report["cases"][case_name] = summarize_case_runs(case_name, case["description"], runs)
    report["profiled_baseline"] = run_child_case("baseline_headless", profile_runtime=True)
    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Benchmark the handwritten tower defense baseline.")
    parser.add_argument("--case", choices=sorted(CASE_CONFIGS), help="Run a single benchmark case.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--csv", help="Write the per-step trace to a CSV file.")
    parser.add_argument("--csv-dir", type=str, help="Directory for per-step CSV traces (one file per case/run).")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument(
        "--trace-every",
        type=int,
        default=0,
        help="Sample per-step alive/spawned/killed/escaped trace every N steps.",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Repeat count for the aggregate benchmark run.")
    parser.add_argument("--repeat", type=int, dest="repeats", help="Alias for --repeats.")
    parser.add_argument("--steps", type=int, help="Optional step-count override for the selected case.")
    parser.add_argument("--enemy-capacity", type=int, help="Optional enemy-capacity override for the selected case.")
    parser.add_argument("--total-enemies", type=int, help="Optional total-enemy override for the selected case.")
    parser.add_argument(
        "--goal-escape-limit",
        type=int,
        help="Override the number of escaped enemies required to end the run.",
    )
    parser.add_argument(
        "--attack-mode",
        choices=hw.ATTACK_MODES,
        default="path_index",
        help="Handwritten attack implementation to use.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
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
                steps_override=args.steps,
                enemy_capacity_override=args.enemy_capacity,
                total_enemies_override=args.total_enemies,
                goal_escape_limit_override=args.goal_escape_limit,
                attack_mode=args.attack_mode,
            )
            if csv_path:
                write_trace_csv(result, csv_path)
            runs.append(result)
            release_device_memory()
        result = summarize_case_runs(args.case, CASE_CONFIGS[args.case]["description"], runs)
        if args.json:
            print(json.dumps(result))
        else:
            print(json.dumps(result, indent=2))
    else:
        from strata.demos._shared.cli import resolve_csv_path

        report = {"eval_seed": EVAL_SEED, "cases": {}}
        for case_name, case in CASE_CONFIGS.items():
            runs = []
            for run_idx in range(args.repeats):
                csv_path = resolve_csv_path(case_name=case_name, run_idx=run_idx, csv_dir=args.csv_dir)
                result = run_single_case(
                    case_name,
                    profile_runtime=args.profile_runtime,
                    csv_path=csv_path,
                    goal_escape_limit_override=args.goal_escape_limit,
                    attack_mode=args.attack_mode,
                )
                if csv_path:
                    write_trace_csv(result, csv_path)
                runs.append(result)
                release_device_memory()
            report["cases"][case_name] = summarize_case_runs(case_name, case["description"], runs)
        report["profiled_baseline"] = run_single_case(
            "baseline_headless",
            profile_runtime=True,
            goal_escape_limit_override=args.goal_escape_limit,
            attack_mode=args.attack_mode,
        )
        print(json.dumps(report, indent=2))
