"""Run one ablation spec through the matching demo entry point.

Per-step rows are kept in memory and written once at the end of the run.
"""

from __future__ import annotations

import time
from dataclasses import asdict

from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos.ant_colony import dsl as ac
from strata.demos.particle_fountain import dsl as pf
from strata.demos.reaction_diffusion import dsl as rd
from strata.demos.tower_defense import dsl as td
from strata.demos.tower_defense.benchmark import (
    TD_DEMO_COLUMNS,
    TD_KERNEL_STAGES,
    _apply_entity_trace_row,
    _build_trace_from_download,
    _trace_lookup,
    write_trace_csv as write_tower_csv,
)
from strata.demos.traffic_ring import dsl as tr
from strata.demos.traffic_ring.benchmark import (
    SIM_STEP_SECONDS as TRAFFIC_STEP_SECONDS,
    TR_DEMO_COLUMNS,
    TR_KERNEL_STAGES,
    write_trace_csv as write_traffic_csv,
)

from .cases import AblationSpec


def _memory_view(stats):
    if not isinstance(stats, dict):
        return stats
    keys = (
        "gpu_pool_used_bytes",
        "gpu_pool_reserved_bytes",
        "paging_eviction_count",
        "paging_row_chunks_on_device",
        "paging_peak_device_bytes",
        "paging_device_budget_bytes",
    )
    return {key: stats.get(key) for key in keys if key in stats}


def _slim(result: dict) -> dict:
    keep = dict(result)
    keep.pop("per_frame_metrics", None)
    keep.pop("per_step_trace", None)
    keep.pop("observations", None)
    keep.pop("runtime_profile", None)
    keep.pop("trace_mean_speed", None)
    keep.pop("trace_flow", None)
    keep.pop("final_snapshot_summary", None)
    keep.pop("config", None)
    for key in ("memory_after_compile", "memory_after_run", "memory_after_download"):
        if key in keep:
            keep[key] = _memory_view(keep[key])
    return keep


def _flags(spec: AblationSpec) -> dict:
    return {
        "variant": spec.variant,
        "demo": spec.demo,
        "description": spec.description,
        "paging_enabled": spec.paging_enabled,
        "storage_grow_enabled": spec.storage_grow_enabled,
        "compaction_every_n_steps": spec.compaction_every_n_steps,
        "compaction_if_holes": spec.compaction_if_holes,
        "force_host_roundtrip": spec.force_host_roundtrip,
        "residency_mode": spec.residency_mode,
        "skipped": spec.skipped,
        "skip_reason": spec.skip_reason,
    }


def run_spec(spec: AblationSpec, *, csv_path, profile_runtime=False) -> dict:
    if spec.skipped:
        return {**_flags(spec), "ran": False, "csv_path": None}
    if not csv_path:
        raise ValueError("Ablation runs must pass csv_path so traces are written at the end of the simulation")
    runners = {
        "particle_fountain": _run_fountain,
        "tower_defense": _run_tower,
        "traffic_ring": _run_traffic,
        "ant_colony": _run_ants,
        "reaction_diffusion": _run_rd,
    }
    result = runners[spec.demo](spec, csv_path=csv_path, profile_runtime=profile_runtime)
    result.update(_flags(spec))
    result["ran"] = True
    result["csv_path"] = csv_path
    return _slim(result)


def _run_fountain(spec: AblationSpec, *, csv_path, profile_runtime):
    result = pf.run_particle_fountain(
        spec.fountain_config,
        render=False,
        enable_profiling=profile_runtime,
        csv_path=csv_path,
        force_host_roundtrip=spec.force_host_roundtrip,
    )
    result["workload"] = {
        "steps": spec.fountain_config.steps,
        "particle_count_initial": spec.fountain_config.particle_count,
        "particle_max_capacity": spec.fountain_config.particle_max_capacity,
        "emitter_count": spec.fountain_config.emitter_count,
        "emitter_interval": spec.fountain_config.emitter_interval,
        "dt": spec.fountain_config.dt,
    }
    return result


def _run_ants(spec: AblationSpec, *, csv_path, profile_runtime):
    return ac.run_ant_colony(
        spec.ant_config,
        render=False,
        enable_profiling=profile_runtime,
        csv_path=csv_path,
        force_host_roundtrip=spec.force_host_roundtrip,
    )


def _run_rd(spec: AblationSpec, *, csv_path, profile_runtime):
    return rd.run_reaction_diffusion(
        spec.rd_config,
        render=False,
        enable_profiling=profile_runtime,
        csv_path=csv_path,
        force_host_roundtrip=spec.force_host_roundtrip,
    )


def _run_traffic(spec: AblationSpec, *, csv_path, profile_runtime):
    config = spec.traffic_config
    compile_start = time.perf_counter()
    bundle = tr.create_traffic_ring_executable(config, enable_profiling=profile_runtime)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]
    memory_after_compile = exe.memory_stats()
    host_s = 0.0
    snapshot_count = 0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0
    sim_start = time.perf_counter()
    steps = 0
    while steps < config.steps:
        profile_before = trace.capture_profile_counters(exe) if profile_runtime else None
        step_start = time.perf_counter()
        exe.step(1)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed
        steps += 1
        host_materialization_s = 0.0
        if spec.force_host_roundtrip:
            roundtrip = exe.force_host_roundtrip()
            host_materialization_s = roundtrip["host_roundtrip_s"]
            snapshot_count += 1
            host_s += host_materialization_s
        profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
            exe,
            profile_before,
            TR_KERNEL_STAGES,
            enable_profiling=profile_runtime,
        )
        trace.append_trace_row(
            per_frame_metrics,
            frame=steps,
            sim_step_seconds=TRAFFIC_STEP_SECONDS,
            wall_step_s=step_elapsed,
            cumulative_wall_time_s=cumulative_wall_time_s,
            stage_names=TR_KERNEL_STAGES,
            demo_fields={
                "occupied_cells": "",
                "density": "",
                "mean_speed": "",
                "flow": "",
            },
            host_materialization_s=host_materialization_s,
            metrics_capture_s=metrics_capture_s,
            profile_fields=profile_fields,
        )
    simulation_wall_s = time.perf_counter() - sim_start
    memory_after_run = exe.memory_stats()
    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    summary = tr.summarize_result(out, config)
    mean_speed = summary.get("trace_mean_speed") or []
    flow = summary.get("trace_flow") or []
    density = float(summary["density"])
    occupied = int(summary["occupied_cells"])
    for row in per_frame_metrics:
        idx = int(row["frame"]) - 1
        row["occupied_cells"] = occupied
        row["density"] = density
        row["mean_speed"] = float(mean_speed[idx]) if idx < len(mean_speed) else ""
        row["flow"] = float(flow[idx]) if idx < len(flow) else ""
    result = {
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": compile_wall_s + simulation_wall_s + full_download_s,
        "steps": steps,
        "simulation_fps": csvm.run_simulation_fps(
            steps, simulation_wall_s, sim_step_seconds=TRAFFIC_STEP_SECONDS
        ),
        "step_fps": csvm.run_step_fps(steps, simulation_wall_s),
        "host_materialization_s": host_s,
        "snapshot_count": snapshot_count,
        "full_download_s": full_download_s,
        "memory_after_compile": memory_after_compile,
        "memory_after_run": memory_after_run,
        "memory_after_download": exe.memory_stats(),
        "occupied_cells": occupied,
        "final_mean_speed": float(summary["final_mean_speed"]),
        "per_frame_metrics": per_frame_metrics,
        "runtime_profile": exe.get_profile() if profile_runtime else None,
        "workload": asdict(config),
    }
    write_traffic_csv(result, csv_path)
    return result


def _run_tower(spec: AblationSpec, *, csv_path, profile_runtime):
    kwargs = dict(spec.tower_kwargs)
    stop_on_goal = bool(kwargs.pop("stop_on_goal", False))
    kwargs.pop("disable_goal_game_over", None)
    compile_start = time.perf_counter()
    bundle = td.create_tower_defense_executable(
        enable_profiling=profile_runtime,
        trace_steps=td.SIM_STEPS,
        **kwargs,
    )
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]
    memory_after_compile = exe.memory_stats()
    host_s = 0.0
    snapshot_count = 0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0
    sim_step_seconds = float(td.SIM_STEP_SECONDS)
    goal_escape_limit = td.goal_escape_limit_on_world(exe.world)
    sim_start = time.perf_counter()
    steps = 0
    while steps < td.SIM_STEPS:
        profile_before = trace.capture_profile_counters(exe) if profile_runtime else None
        step_start = time.perf_counter()
        exe.step(1)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed
        steps += 1
        host_materialization_s = 0.0
        if spec.force_host_roundtrip:
            roundtrip = exe.force_host_roundtrip()
            host_materialization_s = roundtrip["host_roundtrip_s"]
            snapshot_count += 1
            host_s += host_materialization_s
        profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
            exe,
            profile_before,
            TD_KERNEL_STAGES,
            enable_profiling=profile_runtime,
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
    simulation_wall_s = time.perf_counter() - sim_start
    memory_after_run = exe.memory_stats()
    final_snapshot = td.read_render_snapshot(exe.world)
    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    per_step_trace, _alive_peak, _alive_mean = _build_trace_from_download(
        out,
        steps,
        1,
        final_snapshot["total_enemies"],
        final_snapshot["goal_escape_limit"],
    )
    trace_by_step = _trace_lookup(per_step_trace)
    for row in per_frame_metrics:
        _apply_entity_trace_row(row, trace_by_step.get(int(row["frame"])))
    result = {
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": compile_wall_s + simulation_wall_s + full_download_s,
        "steps": steps,
        "simulation_fps": csvm.run_simulation_fps(
            steps, simulation_wall_s, sim_step_seconds=sim_step_seconds
        ),
        "step_fps": csvm.run_step_fps(steps, simulation_wall_s),
        "host_materialization_s": host_s,
        "snapshot_count": snapshot_count,
        "full_download_s": full_download_s,
        "memory_after_compile": memory_after_compile,
        "memory_after_run": memory_after_run,
        "memory_after_download": exe.memory_stats(),
        "spawned": final_snapshot["spawned"],
        "killed": final_snapshot["killed"],
        "escaped": final_snapshot["escaped"],
        "remaining": final_snapshot["active_count"],
        "per_frame_metrics": per_frame_metrics,
        "runtime_profile": exe.get_profile() if profile_runtime else None,
        "workload": kwargs,
    }
    write_tower_csv(result, csv_path)
    return result
