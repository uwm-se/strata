"""Shared per-step CSV timing columns for demo benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


def simulation_time_s(frame: int, sim_step_seconds: float) -> float:
    return float(frame) * float(sim_step_seconds)


def simulation_fps_from_times(simulation_time_s: float, cumulative_wall_time_s: float) -> Optional[float]:
    """Simulated seconds advanced per wall-clock second (sim throughput)."""
    if cumulative_wall_time_s <= 0.0:
        return None
    return float(simulation_time_s) / float(cumulative_wall_time_s)


def wall_fps_from_step(wall_step_s: float) -> Optional[float]:
    """Simulation steps completed per wall-clock second."""
    if wall_step_s <= 0.0:
        return None
    return 1.0 / float(wall_step_s)


def step_fps_from_times(frame: int, cumulative_wall_time_s: float) -> Optional[float]:
    """Simulation steps completed per wall-clock second over a run prefix."""
    if cumulative_wall_time_s <= 0.0:
        return None
    return float(frame) / float(cumulative_wall_time_s)


def kernel_stage_fields(
    stage_time_s: Optional[Mapping[str, float]],
    stage_names: Sequence[str],
) -> dict[str, Optional[float]]:
    if not stage_time_s:
        return {f"{name}_kernel_s": None for name in stage_names}
    return {f"{name}_kernel_s": stage_time_s.get(name) for name in stage_names}


def apply_standard_timing_fields(
    row: dict[str, Any],
    *,
    frame: int,
    sim_step_seconds: float,
    wall_step_s: float,
    cumulative_wall_time_s: float,
) -> None:
    sim_time = simulation_time_s(frame, sim_step_seconds)
    row["frame"] = int(frame)
    row["sim_step_seconds"] = float(sim_step_seconds)
    row["simulation_time_s"] = sim_time
    row["wall_step_s"] = wall_step_s
    row["cumulative_wall_time_s"] = cumulative_wall_time_s
    row["simulation_fps"] = simulation_fps_from_times(sim_time, cumulative_wall_time_s)
    row["step_fps"] = step_fps_from_times(frame, cumulative_wall_time_s)
    row["wall_fps"] = wall_fps_from_step(wall_step_s)
    # Backward-compatible aliases (wall-clock, not simulated time).
    row["simulation_step_s"] = wall_step_s
    row["cumulative_simulation_s"] = cumulative_wall_time_s


def run_simulation_fps(steps: int, simulation_wall_s: float, *, sim_step_seconds: float = 1.0) -> Optional[float]:
    if simulation_wall_s <= 0.0:
        return None
    return simulation_time_s(steps, sim_step_seconds) / float(simulation_wall_s)


def run_step_fps(steps: int, simulation_wall_s: float) -> Optional[float]:
    if simulation_wall_s <= 0.0:
        return None
    return float(steps) / float(simulation_wall_s)


STANDARD_TIMING_FIELDNAMES = (
    "frame",
    "sim_step_seconds",
    "simulation_time_s",
    "simulation_fps",
    "step_fps",
    "wall_step_s",
    "wall_fps",
    "cumulative_wall_time_s",
    "simulation_step_s",
    "cumulative_simulation_s",
)


def write_trace_csv(rows: Sequence[Mapping[str, Any]], csv_path: str | Path, fieldnames: Sequence[str]) -> None:
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
