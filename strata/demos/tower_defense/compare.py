import argparse
import json
import statistics
import sys
import time
from pathlib import Path


# Allow the benchmark to be run directly via `python strata/demos/tower_defense_compare.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.tower_defense import handwritten as hw
from strata.demos.tower_defense import dsl as td
from strata.demos._shared.equivalence import add_tolerance_arguments, compare_field_groups, tolerance_kwargs
from strata.demos._shared.eval_defaults import EVAL_SEED


DEFAULT_COMPARE_STEPS = td.SIM_STEPS
DEFAULT_COMPARE_ENEMY_CAPACITY = td.ENEMY_CAPACITY
DEFAULT_COMPARE_TOTAL_ENEMIES = td.TOTAL_ENEMIES


def mean_or_none(values):
    if not values:
        return None
    return statistics.mean(values)


def run_dsl_once(config):
    compile_start = time.perf_counter()
    bundle = td.create_tower_defense_executable(
        enemy_capacity=config["enemy_capacity"],
        total_enemies=config["total_enemies"],
        enemy_hp=config["enemy_hp"],
        enemy_speed=config["enemy_speed"],
        spawn_interval_frames=config["spawn_interval_frames"],
        fire_interval_frames=config["fire_interval_frames"],
        sim_step_seconds=config.get("sim_step_seconds", td.SIM_STEP_SECONDS),
        bullet_speed=config.get("bullet_speed", td.BULLET_SPEED),
        bullet_capacity=config.get("bullet_capacity", td.BULLET_CAPACITY),
        goal_escape_limit=config["goal_escape_limit"],
        trace_steps=0,
    )
    compile_wall_s = time.perf_counter() - compile_start

    exe = bundle["exe"]
    sim_start = time.perf_counter()
    steps = td.run_until_goal(exe, config["steps"])
    simulation_wall_s = time.perf_counter() - sim_start

    snapshot_start = time.perf_counter()
    final_snapshot = td.read_render_snapshot(exe.world)
    final_snapshot_s = time.perf_counter() - snapshot_start
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s
    return {
        "implementation": "dsl_gpu",
        "setup_kind": "compile",
        "setup_wall_s": compile_wall_s,
        "compile_wall_s": compile_wall_s,
        "final_snapshot_s": final_snapshot_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "simulation_fps": (steps / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "steps": int(steps),
        "spawned": int(final_snapshot["spawned"]),
        "killed": int(final_snapshot["killed"]),
        "escaped": int(final_snapshot["escaped"]),
        "remaining": int(final_snapshot["active_count"]),
        "final_result": td.final_result(final_snapshot),
    }


def run_handwritten_once(config):
    handwritten_config = hw.HandwrittenTowerDefenseConfig(
        steps=config["steps"],
        enemy_capacity=config["enemy_capacity"],
        total_enemies=config["total_enemies"],
        enemy_hp=config["enemy_hp"],
        enemy_speed=config["enemy_speed"],
        spawn_interval_frames=config["spawn_interval_frames"],
        fire_interval_frames=config["fire_interval_frames"],
        sim_step_seconds=config.get("sim_step_seconds", td.SIM_STEP_SECONDS),
        bullet_speed=config.get("bullet_speed", td.BULLET_SPEED),
        bullet_capacity=config.get("bullet_capacity", td.BULLET_CAPACITY),
        goal_escape_limit=config["goal_escape_limit"],
        trace_steps=0,
        attack_mode=config["handwritten_attack_mode"],
    )
    return hw.run_handwritten_tower_defense(handwritten_config)


def summarize_runs(runs):
    return {
        "repeat_count": len(runs),
        "setup_wall_s_mean": mean_or_none([run["setup_wall_s"] for run in runs]),
        "simulation_wall_s_mean": mean_or_none([run["simulation_wall_s"] for run in runs]),
        "total_wall_s_mean": mean_or_none([run["total_wall_s"] for run in runs]),
        "simulation_fps_mean": mean_or_none([run["simulation_fps"] for run in runs if run["simulation_fps"] is not None]),
        "spawned_mean": mean_or_none([run["spawned"] for run in runs]),
        "killed_mean": mean_or_none([run["killed"] for run in runs]),
        "escaped_mean": mean_or_none([run["escaped"] for run in runs]),
        "remaining_mean": mean_or_none([run["remaining"] for run in runs]),
    }


def compare_end_state(dsl_run, handwritten_run, **tol):
    result = compare_field_groups(
        dsl_run,
        handwritten_run,
        exact=("steps",),
        numeric=("spawned", "killed", "escaped", "remaining"),
        **tol,
    )
    if dsl_run["final_result"] != handwritten_run["final_result"]:
        result.setdefault("notes", {})["final_result"] = {
            "dsl": dsl_run["final_result"],
            "handwritten": handwritten_run["final_result"],
        }
    return result


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Compare DSL and handwritten tower-defense implementations.")
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_COMPARE_STEPS,
        help="Maximum simulation steps; stops early when an enemy reaches the goal (default: td.SIM_STEPS).",
    )
    parser.add_argument(
        "--enemy-capacity",
        type=int,
        default=DEFAULT_COMPARE_ENEMY_CAPACITY,
        help="Fixed enemy slot pool size (default: td.ENEMY_CAPACITY).",
    )
    parser.add_argument(
        "--total-enemies",
        type=int,
        default=DEFAULT_COMPARE_TOTAL_ENEMIES,
        help="Total enemies to spawn (default: td.TOTAL_ENEMIES).",
    )
    parser.add_argument("--enemy-hp", type=float, default=td.ENEMY_HP, help="Enemy hit points.")
    parser.add_argument("--enemy-speed", type=float, default=td.ENEMY_SPEED, help="Enemy movement speed per step.")
    parser.add_argument(
        "--spawn-interval",
        type=float,
        default=td.SPAWN_INTERVAL,
        help="Frames between enemy spawns; fractional values are allowed (default: td.SPAWN_INTERVAL).",
    )
    parser.add_argument(
        "--fire-interval",
        type=float,
        default=td.FIRE_INTERVAL,
        help="Seconds between tower shots; smaller values fire faster (default: td.FIRE_INTERVAL).",
    )
    parser.add_argument(
        "--sim-step-seconds",
        type=float,
        default=td.SIM_STEP_SECONDS,
        help="Simulated seconds per simulation step (default: td.SIM_STEP_SECONDS).",
    )
    parser.add_argument(
        "--goal-escape-limit",
        type=int,
        default=td.GOAL_ESCAPE_LIMIT,
        help="Lose when this many enemies reach the goal.",
    )
    parser.add_argument("--repeat", type=int, default=3, help="How many times to run each implementation.")
    parser.add_argument(
        "--handwritten-attack-mode",
        choices=hw.ATTACK_MODES,
        default="path_index",
        help="Handwritten attack implementation to use.",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    add_tolerance_arguments(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    if args.repeat <= 0:
        raise ValueError("repeat must be positive")

    config = {
        "steps": int(args.steps),
        "enemy_capacity": int(args.enemy_capacity),
        "total_enemies": int(args.total_enemies),
        "enemy_hp": float(args.enemy_hp),
        "enemy_speed": float(args.enemy_speed),
        "spawn_interval_frames": float(args.spawn_interval),
        "fire_interval_frames": float(args.fire_interval),
        "sim_step_seconds": float(args.sim_step_seconds),
        "goal_escape_limit": int(args.goal_escape_limit),
        "handwritten_attack_mode": args.handwritten_attack_mode,
    }
    tol = tolerance_kwargs(args)

    dsl_runs = [run_dsl_once(config) for _ in range(args.repeat)]
    handwritten_runs = [run_handwritten_once(config) for _ in range(args.repeat)]
    paired_equivalence = [
        compare_end_state(dsl_run, handwritten_run, **tol)
        for dsl_run, handwritten_run in zip(dsl_runs, handwritten_runs)
    ]

    dsl_summary = summarize_runs(dsl_runs)
    handwritten_summary = summarize_runs(handwritten_runs)
    dsl_fps = dsl_summary["simulation_fps_mean"]
    handwritten_fps = handwritten_summary["simulation_fps_mean"]
    speedup = None
    if dsl_fps is not None and handwritten_fps not in (None, 0):
        speedup = dsl_fps / handwritten_fps

    report = {
        "config": config,
        "eval_seed": EVAL_SEED,
        "dsl": {
            "runs": dsl_runs,
            "summary": dsl_summary,
        },
        "handwritten": {
            "runs": handwritten_runs,
            "summary": handwritten_summary,
        },
        "equivalence": {
            "all_runs_match": all(item["matches"] for item in paired_equivalence),
            "per_run": paired_equivalence,
        },
        "summary": {
            "dsl_over_handwritten_simulation_fps_ratio": speedup,
        },
    }

    if args.json:
        print(json.dumps(report))
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
