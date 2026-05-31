import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cupy as cp
import numpy as np


# Allow the demo to be run directly via `python strata/demos/traffic_ring_handwritten.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.traffic_ring import dsl as tr
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.handwritten_ecs import HandwrittenArchetypeWorld
from strata.demos._shared.handwritten_runtime import gpu_memory_stats


class HandwrittenTrafficRingExecutable:
    def __init__(self, config):
        tr._validate_config(config)
        self.config = config
        self.road_length = int(config.road_length)
        self.car_count = int(tr._effective_car_count(config))
        self.vmax = int(config.vmax)
        self.slow_prob = float(config.slow_prob)
        self.steps = 0
        self.profiling_enabled = False

        init_start = time.perf_counter()
        cars = list(tr._initial_car_batch(config))
        init_pos = np.array([int(car.pos) for (car,) in cars], dtype=np.int32)
        init_speed = np.array([int(car.speed) for (car,) in cars], dtype=np.int32)
        init_slot = np.arange(self.car_count, dtype=np.int32)
        rand = tr._random_slowdown_matrix(config)

        self.world = HandwrittenArchetypeWorld()
        self.cars = self.world.declare_archetype(
            ("Car",),
            capacity=self.car_count,
            columns={"Car.pos": cp.int32, "Car.speed": cp.int32, "Car.slot": cp.int32},
        )
        self.world.spawn_immediate(
            ("Car",),
            {
                "Car.pos": cp.asarray(init_pos),
                "Car.speed": cp.asarray(init_speed),
                "Car.slot": cp.asarray(init_slot),
            },
            count=self.car_count,
        )
        self.pos = self.cars.columns["Car.pos"]
        self.speed = self.cars.columns["Car.speed"]
        self.occupancy = cp.zeros((self.road_length,), dtype=cp.uint8)
        self.sort_idx = cp.empty((self.car_count,), dtype=cp.int32)
        self.sorted_pos = cp.empty((self.car_count,), dtype=cp.int32)
        self.gap = cp.empty((self.car_count,), dtype=cp.int32)
        self.next_pos = cp.empty((self.car_count,), dtype=cp.int32)
        self.rand = cp.asarray(rand)
        self.trace_mean_speed = cp.zeros((int(config.steps),), dtype=cp.float32)
        self.trace_flow = cp.zeros((int(config.steps),), dtype=cp.float32)
        cp.cuda.runtime.deviceSynchronize()
        init_elapsed = time.perf_counter() - init_start

        self.profile = {}
        self.reset_profile()
        self.profile["initial_upload_s"] += init_elapsed

    def reset_profile(self):
        self.profile = {
            "steps": 0,
            "initial_upload_s": 0.0,
            "plan_refresh_s": 0.0,
            "host_sync_to_cpu_s": 0.0,
            "host_upload_s": 0.0,
            "download_s": 0.0,
            "stage_time_s": {
                "prepare": 0.0,
                "mark": 0.0,
                "update": 0.0,
                "trace": 0.0,
            },
            "stage_calls": {
                "prepare": 0,
                "mark": 0,
                "update": 0,
                "trace": 0,
            },
            "stage_metadata": {
                "prepare": {"execution_domain": "device", "system_names": ["prepare"], "op_count": 1},
                "mark": {"execution_domain": "device", "system_names": ["mark"], "op_count": 1},
                "update": {"execution_domain": "device", "system_names": ["update"], "op_count": 1},
                "trace": {"execution_domain": "device", "system_names": ["trace"], "op_count": 1},
            },
        }
        self._pending_stage_events = []

    def enable_profiling(self, enabled=True):
        self.profiling_enabled = bool(enabled)
        return self

    def memory_stats(self):
        return gpu_memory_stats()

    def get_profile(self):
        return {
            "steps": self.profile["steps"],
            "initial_upload_s": self.profile["initial_upload_s"],
            "plan_refresh_s": self.profile["plan_refresh_s"],
            "host_sync_to_cpu_s": self.profile["host_sync_to_cpu_s"],
            "host_upload_s": self.profile["host_upload_s"],
            "download_s": self.profile["download_s"],
            "stage_time_s": dict(self.profile["stage_time_s"]),
            "stage_calls": dict(self.profile["stage_calls"]),
            "stage_metadata": dict(self.profile["stage_metadata"]),
            "memory": self.memory_stats(),
        }

    def _record_stage(self, stage_name, elapsed_s):
        self.profile["stage_time_s"][stage_name] += float(elapsed_s)
        self.profile["stage_calls"][stage_name] += 1

    def _finish_stage_events(self):
        if not self._pending_stage_events:
            return {}

        self._pending_stage_events[-1][2].synchronize()
        stage_times = {}
        for stage_name, start_event, end_event in self._pending_stage_events:
            elapsed_s = cp.cuda.get_elapsed_time(start_event, end_event) / 1000.0
            self._record_stage(stage_name, elapsed_s)
            stage_times[stage_name] = elapsed_s
        self._pending_stage_events = []
        return stage_times

    def _run_stage(self, stage_name, fn):
        if not self.profiling_enabled:
            fn()
            return None

        start_event = cp.cuda.Event()
        end_event = cp.cuda.Event()
        start_event.record()
        fn()
        end_event.record()
        self._pending_stage_events.append((stage_name, start_event, end_event))
        return None

    def _prepare_stage(self):
        self.occupancy.fill(0)

    def _mark_stage(self):
        self.occupancy[self.pos] = 1

    def _update_stage(self):
        self.sort_idx = cp.argsort(self.pos)
        self.sorted_pos = self.pos[self.sort_idx]
        self.next_pos = cp.roll(self.sorted_pos, -1)
        gap_sorted = (self.next_pos - self.sorted_pos - 1) % self.road_length
        self.gap.fill(0)
        self.gap[self.sort_idx] = gap_sorted.astype(cp.int32)

        self.speed[...] = cp.minimum(self.speed + 1, self.vmax)
        self.speed[...] = cp.minimum(self.speed, self.gap)
        if self.speed.size > 0:
            rand_row = self.rand[self.steps]
            slowdown_mask = (rand_row < self.slow_prob) & (self.speed > 0)
            self.speed[...] = self.speed - slowdown_mask.astype(cp.int32)
        self.pos[...] = (self.pos + self.speed) % self.road_length

    def _trace_stage(self):
        if self.steps >= int(self.config.steps):
            return
        speed_sum = self.speed.astype(cp.float32).sum()
        self.trace_mean_speed[self.steps] = speed_sum / float(self.car_count)
        self.trace_flow[self.steps] = speed_sum / float(self.road_length)

    def _step_once(self):
        stage_times = {
            "prepare": self._run_stage("prepare", self._prepare_stage),
            "mark": self._run_stage("mark", self._mark_stage),
            "update": self._run_stage("update", self._update_stage),
            "trace": self._run_stage("trace", self._trace_stage),
        }
        self.steps += 1
        self.profile["steps"] = self.steps
        if self.profiling_enabled:
            stage_times = self._finish_stage_events()
        return stage_times

    def step(self, steps=1):
        last_stage_times = None
        for _ in range(int(steps)):
            last_stage_times = self._step_once()
        return last_stage_times

    def run(self, steps):
        self.step(steps)
        return self

    def snapshot(self):
        cp.cuda.runtime.deviceSynchronize()
        return {
            "positions": cp.asnumpy(self.pos),
            "speeds": cp.asnumpy(self.speed),
            "step": int(self.steps),
        }

    def download(self):
        download_start = time.perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        out = {
            "positions": cp.asnumpy(self.pos),
            "speeds": cp.asnumpy(self.speed),
            "trace_mean_speed": cp.asnumpy(self.trace_mean_speed[: self.steps]),
            "trace_flow": cp.asnumpy(self.trace_flow[: self.steps]),
        }
        self.profile["download_s"] += time.perf_counter() - download_start
        return out


def create_handwritten_traffic_ring_executable(config, *, enable_profiling=False):
    exe = HandwrittenTrafficRingExecutable(config)
    exe.enable_profiling(enable_profiling)
    return {
        "exe": exe,
        "config": config,
        "car_count": int(tr._effective_car_count(config)),
    }


def summarize_handwritten_snapshot(snapshot, config):
    positions = np.asarray(snapshot["positions"], dtype=np.int32)
    speeds = np.asarray(snapshot["speeds"], dtype=np.int32)
    ring = np.zeros((int(config.road_length),), dtype=np.uint8)
    for pos in positions.tolist():
        ring[int(pos)] = 1

    mean_speed = float(speeds.mean()) if len(speeds) else 0.0
    flow = float(speeds.sum()) / float(config.road_length)
    return {
        "config": asdict(config),
        "car_count": int(tr._effective_car_count(config)),
        "occupied_cells": int(ring.sum()),
        "density": float(tr._effective_car_count(config) / float(config.road_length)),
        "mean_speed": mean_speed,
        "flow": flow,
        "positions_by_slot": positions.tolist(),
        "speeds_by_slot": speeds.tolist(),
        "ring_cells": ring.tolist(),
        "ring_text": "".join(">" if cell else "." for cell in ring.tolist()),
        "step": int(snapshot["step"]),
        "final_mean_speed": mean_speed,
        "final_flow": flow,
    }


def summarize_handwritten_result(out, config):
    summary = summarize_handwritten_snapshot(
        {
            "positions": out["positions"],
            "speeds": out["speeds"],
            "step": len(out["trace_mean_speed"]),
        },
        config,
    )
    summary["trace_mean_speed"] = np.asarray(out["trace_mean_speed"], dtype=np.float32).tolist()
    summary["trace_flow"] = np.asarray(out["trace_flow"], dtype=np.float32).tolist()
    if len(out["trace_mean_speed"]):
        summary["final_mean_speed"] = float(out["trace_mean_speed"][-1])
    if len(out["trace_flow"]):
        summary["final_flow"] = float(out["trace_flow"][-1])
    return summary


def run_handwritten_traffic_ring(config, *, enable_profiling=False):
    compile_start = time.perf_counter()
    bundle = create_handwritten_traffic_ring_executable(config, enable_profiling=enable_profiling)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    simulation_start = time.perf_counter()
    exe.run(config.steps)
    simulation_wall_s = time.perf_counter() - simulation_start

    final_snapshot_start = time.perf_counter()
    final_snapshot = exe.snapshot()
    final_snapshot_s = time.perf_counter() - final_snapshot_start

    download_start = time.perf_counter()
    out = exe.download()
    full_download_s = time.perf_counter() - download_start
    summary = summarize_handwritten_result(out, config)

    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    profile = exe.get_profile() if enable_profiling else None
    stage_time_total_s = sum(profile["stage_time_s"].values()) if profile is not None else None
    return {
        "config": asdict(config),
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "steps": int(config.steps),
        "simulation_fps": (int(config.steps) / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "step_fps": csvm.run_step_fps(int(config.steps), simulation_wall_s),
        "kernel_stage_fps": (int(config.steps) / stage_time_total_s) if stage_time_total_s not in (None, 0.0) else None,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "memory_after_compile": exe.memory_stats(),
        "memory_after_run": exe.memory_stats(),
        "memory_after_download": exe.memory_stats(),
        "runtime_profile": profile,
        **summary,
    }


def parse_args(argv):
    parser = tr.parse_args(argv)
    return parser


def main(argv):
    args = parse_args(argv)
    if args.render:
        raise ValueError("render is not supported for traffic_ring_handwritten.py")
    config = tr.TrafficRingConfig(
        steps=args.steps,
        road_length=args.road_length,
        car_count=args.car_count,
        density=args.density,
        vmax=args.vmax,
        slow_prob=args.slow_prob,
    )
    result = run_handwritten_traffic_ring(config, enable_profiling=args.profile_runtime)
    if args.json:
        print(json.dumps(result))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
