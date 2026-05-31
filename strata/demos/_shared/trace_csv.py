"""Unified per-step CSV trace assembly for Strata demos.

Correctness traces (--csv) record timing + demo-specific counts every step with
no extra GPU profiling unless --profile-runtime is also set (see EVALUATION.md).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from strata.demos._shared import csv_metrics as csvm

STANDARD_OVERHEAD_COLUMNS = (
    "host_materialization_s",
    "metrics_capture_s",
    "frame_total_observed_s",
)

STANDARD_PROFILE_COLUMNS = (
    "total_kernel_s",
    "host_sync_to_cpu_s",
    "host_upload_s",
    "cpu_rss_bytes",
    "gpu_pool_used_bytes",
    "gpu_pool_reserved_bytes",
    "gpu_device_free_bytes",
    "gpu_device_total_bytes",
)

DEFAULT_WARMUP_ROWS = 0


def should_collect_kernel_times(*, enable_profiling: bool) -> bool:
    """Kernel stage columns are populated only when runtime profiling is enabled."""
    return bool(enable_profiling)


def capture_profile_counters(exe) -> dict[str, Any]:
    profile = exe.profile
    return {
        "host_sync_to_cpu_s": float(profile["host_sync_to_cpu_s"]),
        "host_upload_s": float(profile["host_upload_s"]),
        "stage_time_s": dict(profile["stage_time_s"]),
    }


def profile_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    stage_names = set(before["stage_time_s"]) | set(after["stage_time_s"])
    stage_delta = {
        name: float(after["stage_time_s"].get(name, 0.0) - before["stage_time_s"].get(name, 0.0))
        for name in stage_names
    }
    return {
        "host_sync_to_cpu_s": float(after["host_sync_to_cpu_s"] - before["host_sync_to_cpu_s"]),
        "host_upload_s": float(after["host_upload_s"] - before["host_upload_s"]),
        "stage_time_s": stage_delta,
    }


def build_trace_fieldnames(stage_names: Sequence[str], demo_columns: Sequence[str]) -> list[str]:
    return list(csvm.STANDARD_TIMING_FIELDNAMES) + list(STANDARD_OVERHEAD_COLUMNS) + [
        *(f"{stage}_kernel_s" for stage in stage_names),
        *STANDARD_PROFILE_COLUMNS,
        *demo_columns,
    ]


def empty_profile_delta() -> dict[str, Any]:
    return {
        "stage_time_s": {},
        "host_sync_to_cpu_s": None,
        "host_upload_s": None,
    }


def profile_row_fields(
    delta: Mapping[str, Any],
    stage_names: Sequence[str],
    *,
    memory_stats: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    stage_time_s = delta.get("stage_time_s") or {}
    total_kernel_s = sum(stage_time_s.values()) if stage_time_s else None
    memory_stats = memory_stats or {}
    return {
        **csvm.kernel_stage_fields(stage_time_s, stage_names),
        "total_kernel_s": total_kernel_s,
        "host_sync_to_cpu_s": delta.get("host_sync_to_cpu_s"),
        "host_upload_s": delta.get("host_upload_s"),
        "cpu_rss_bytes": memory_stats.get("cpu_rss_bytes"),
        "gpu_pool_used_bytes": memory_stats.get("gpu_pool_used_bytes"),
        "gpu_pool_reserved_bytes": memory_stats.get("gpu_pool_reserved_bytes"),
        "gpu_device_free_bytes": memory_stats.get("gpu_device_free_bytes"),
        "gpu_device_total_bytes": memory_stats.get("gpu_device_total_bytes"),
    }


def append_trace_row(
    rows: list[dict[str, Any]],
    *,
    frame: int,
    sim_step_seconds: float,
    wall_step_s: float,
    cumulative_wall_time_s: float,
    stage_names: Sequence[str],
    demo_fields: Mapping[str, Any],
    stage_time_s: Optional[Mapping[str, float]] = None,
    host_materialization_s: float = 0.0,
    metrics_capture_s: float = 0.0,
    profile_fields: Optional[Mapping[str, Any]] = None,
) -> None:
    row = dict(demo_fields)
    row["host_materialization_s"] = host_materialization_s
    row["metrics_capture_s"] = metrics_capture_s
    row["frame_total_observed_s"] = wall_step_s + host_materialization_s + metrics_capture_s
    if profile_fields is not None:
        row.update(profile_fields)
    else:
        row.update(profile_row_fields(empty_profile_delta(), stage_names))
        row.update(csvm.kernel_stage_fields(stage_time_s, stage_names))
        if stage_time_s:
            row["total_kernel_s"] = sum(stage_time_s.values())
    csvm.apply_standard_timing_fields(
        row,
        frame=frame,
        sim_step_seconds=sim_step_seconds,
        wall_step_s=wall_step_s,
        cumulative_wall_time_s=cumulative_wall_time_s,
    )
    rows.append(row)


def run_timing_summary(steps: int, simulation_wall_s: float, *, sim_step_seconds: float) -> dict[str, Any]:
    return {
        "simulation_fps": csvm.run_simulation_fps(steps, simulation_wall_s, sim_step_seconds=sim_step_seconds),
        "step_fps": csvm.run_step_fps(steps, simulation_wall_s),
        "sim_step_seconds": float(sim_step_seconds),
        "simulation_time_s": csvm.simulation_time_s(steps, sim_step_seconds),
    }


def collect_step_profile_fields(
    exe,
    profile_before: Optional[Mapping[str, Any]],
    stage_names: Sequence[str],
    *,
    enable_profiling: bool,
) -> tuple[Optional[dict[str, Any]], float, dict[str, Any]]:
    """Return (profile_fields, metrics_capture_s, memory_stats) for one simulation step."""
    import time

    metrics_start = time.perf_counter()
    memory_stats: dict[str, Any] = {}
    profile_fields: Optional[dict[str, Any]] = None
    if should_collect_kernel_times(enable_profiling=enable_profiling) and profile_before is not None:
        # Async runtime profiling queues CUDA events and materializes aggregate
        # stage timings when exe.get_profile() is called. Pulling memory/profile
        # counters every CSV row would force expensive per-step host work and
        # distort throughput, so CSV rows keep aggregate profile columns blank.
        if getattr(exe, "_pending_profile_events", None) is not None:
            profile_fields = profile_row_fields(empty_profile_delta(), stage_names, memory_stats={})
            metrics_capture_s = time.perf_counter() - metrics_start
            return profile_fields, metrics_capture_s, memory_stats
        memory_stats = dict(exe.memory_stats())
        profile_after = capture_profile_counters(exe)
        delta = profile_delta(profile_before, profile_after)
        profile_fields = profile_row_fields(delta, stage_names, memory_stats=memory_stats)
    metrics_capture_s = time.perf_counter() - metrics_start
    return profile_fields, metrics_capture_s, memory_stats


def profile_fields_from_stage_times(
    stage_time_s: Optional[Mapping[str, float]],
    stage_names: Sequence[str],
    *,
    memory_stats: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    return profile_row_fields(
        {
            "stage_time_s": dict(stage_time_s or {}),
            "host_sync_to_cpu_s": None,
            "host_upload_s": None,
        },
        stage_names,
        memory_stats=memory_stats,
    )


def write_trace_csv(rows: Sequence[Mapping[str, Any]], csv_path: str, fieldnames: Sequence[str]) -> None:
    csvm.write_trace_csv(rows, csv_path, fieldnames)


def apply_aggregate_profile_fields(
    rows: Sequence[dict[str, Any]],
    profile: Optional[Mapping[str, Any]],
    stage_names: Sequence[str],
) -> None:
    """Populate CSV profile columns from async aggregate runtime profiling.

    Async CUDA-event profiling is flushed at run end, so exact per-row kernel
    deltas are intentionally unavailable. For throughput CSVs, write the
    per-call average for each profiled stage instead of forcing synchronization
    every step.
    """
    if not rows or not profile:
        return

    steps = max(int(profile.get("steps") or len(rows)), 1)
    stage_time_s = profile.get("stage_time_s") or {}
    stage_calls = profile.get("stage_calls") or {}
    average_stage_time_s = {
        name: (
            float(stage_time_s.get(name, 0.0)) / float(stage_calls.get(name, 0) or steps)
        )
        for name in stage_names
    }
    memory = profile.get("memory") or {}
    average_profile_fields = profile_row_fields(
        {
            "stage_time_s": average_stage_time_s,
            "host_sync_to_cpu_s": float(profile.get("host_sync_to_cpu_s", 0.0)) / float(steps),
            "host_upload_s": float(profile.get("host_upload_s", 0.0)) / float(steps),
        },
        stage_names,
        memory_stats=memory,
    )

    for row in rows:
        row.update(average_profile_fields)


def write_trace_csv_for_demo(
    result: Mapping[str, Any],
    csv_path: str,
    *,
    stage_names: Sequence[str],
    demo_columns: Sequence[str],
    warmup_rows: int = DEFAULT_WARMUP_ROWS,
) -> None:
    rows = result.get("per_frame_metrics", [])
    apply_aggregate_profile_fields(rows, result.get("runtime_profile"), stage_names)
    rows = rows[int(warmup_rows):] if int(warmup_rows) > 0 else rows
    write_trace_csv(
        rows,
        csv_path,
        build_trace_fieldnames(stage_names, demo_columns),
    )

