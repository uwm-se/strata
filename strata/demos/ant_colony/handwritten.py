import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cupy as cp
import numpy as np


# Allow the demo to be run directly via `python strata/demos/ant_colony_handwritten.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.ant_colony import dsl as ac
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.handwritten_ecs import HandwrittenArchetypeWorld
from strata.demos._shared.handwritten_kernels import scatter_add
from strata.demos._shared.handwritten_runtime import gpu_memory_stats
from strata.demos._shared import trace_csv as trace


class HandwrittenAntColonyExecutable:
    def __init__(self, config):
        ac._validate_config(config)
        self.config = config
        self.width = int(config.width)
        self.height = int(config.height)
        self.ant_count = int(config.ant_count)
        self.shape = (self.height, self.width)
        self.food_deposit = cp.float32(float(config.food_deposit))
        self.home_deposit = cp.float32(float(config.home_deposit))
        self.pheromone_weight = cp.float32(float(config.pheromone_weight))
        self.target_weight = cp.float32(float(config.target_weight))
        self.forward_bias = cp.float32(float(config.forward_bias))
        self.food_weight = cp.float32(float(config.food_weight))
        self.noise_weight = cp.float32(float(config.noise_weight))
        self.evaporation = cp.float32(float(config.evaporation))
        self.diffusion = cp.float32(float(config.diffusion))
        self.nest_x, self.nest_y = ac._nest_center(config)
        self.food_x, self.food_y = ac._food_center(config)
        self.min_x = int(config.boundary_padding) + 1
        self.min_y = int(config.boundary_padding) + 1
        self.max_x = self.width - 2 - int(config.boundary_padding)
        self.max_y = self.height - 2 - int(config.boundary_padding)
        self.nest_radius_sq = int(config.nest_radius) * int(config.nest_radius)
        food_pick_radius = int(config.food_radius) + 1
        self.food_radius_sq = food_pick_radius * food_pick_radius
        self.steps = 0
        self.collected_food = 0.0
        self._collected_food_acc = cp.float32(0.0)
        self.profiling_enabled = False

        init_start = time.perf_counter()
        cell_count = self.width * self.height
        self.world = HandwrittenArchetypeWorld()
        self.ant_index_archetype = self.world.declare_archetype(
            ("AntIndex",),
            capacity=self.ant_count,
            columns={"AntIndex.idx": cp.int32},
        )
        self.grid_archetype = self.world.declare_archetype(
            ("AntGridCell",),
            capacity=cell_count,
            columns={"AntGridCell.idx": cp.int32},
        )
        self.control_archetype = self.world.declare_archetype(
            ("AntControl",),
            capacity=1,
            columns={"AntControl.idx": cp.int32},
        )
        self.world.spawn_immediate(
            ("AntIndex",),
            {"AntIndex.idx": cp.arange(self.ant_count, dtype=cp.int32)},
            count=self.ant_count,
        )
        self.world.spawn_immediate(
            ("AntGridCell",),
            {"AntGridCell.idx": cp.arange(cell_count, dtype=cp.int32)},
            count=cell_count,
        )
        self.world.spawn_immediate(("AntControl",), {"AntControl.idx": cp.asarray([0], dtype=cp.int32)}, count=1)
        pos0, dir0, carry0 = ac._initial_ant_positions(config)
        food0 = ac._initial_food_grid(config)
        self.pos = cp.asarray(pos0)
        self.dir = cp.asarray(dir0)
        self.carry = cp.asarray(carry0)
        self.food = cp.asarray(food0)
        self.food_request = cp.zeros(self.shape, dtype=cp.float32)
        self.food_scent = cp.asarray(ac._initial_scent_grid(config, (self.food_x, self.food_y), int(config.food_radius) * 3))
        self.home_scent = cp.asarray(ac._initial_scent_grid(config, (self.nest_x, self.nest_y), int(config.nest_radius) * 4))
        self.food_pheromone = cp.zeros(self.shape, dtype=cp.float32)
        self.food_pheromone_next = cp.zeros(self.shape, dtype=cp.float32)
        self.home_pheromone = cp.zeros(self.shape, dtype=cp.float32)
        self.home_pheromone_next = cp.zeros(self.shape, dtype=cp.float32)
        self._food_pad = cp.zeros((self.height + 2, self.width + 2), dtype=cp.float32)
        self._home_pad = cp.zeros((self.height + 2, self.width + 2), dtype=cp.float32)
        self.dir_dx = cp.asarray(np.array([1, 1, 0, -1, -1, -1, 0, 1], dtype=np.int32))
        self.dir_dy = cp.asarray(np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32))
        self.ant_index = cp.arange(self.ant_count, dtype=cp.int32)
        self._dir_offsets = cp.asarray([0, 7, 1], dtype=cp.int32)
        cp.cuda.runtime.deviceSynchronize()
        init_elapsed = time.perf_counter() - init_start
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
                "ants": 0.0,
                "cleanup": 0.0,
                "diffuse": 0.0,
                "commit": 0.0,
            },
            "stage_calls": {
                "prepare": 0,
                "ants": 0,
                "cleanup": 0,
                "diffuse": 0,
                "commit": 0,
            },
            "stage_metadata": {
                "prepare": {"execution_domain": "device", "system_names": ["prepare"], "op_count": 1},
                "ants": {"execution_domain": "device", "system_names": ["ants"], "op_count": 1},
                "cleanup": {"execution_domain": "device", "system_names": ["cleanup"], "op_count": 1},
                "diffuse": {"execution_domain": "device", "system_names": ["diffuse"], "op_count": 2},
                "commit": {"execution_domain": "device", "system_names": ["commit"], "op_count": 2},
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
        self.steps += 1
        self.profile["steps"] = self.steps
        self.food_request.fill(0.0)

    def _ants_stage(self):
        x = self.pos[:, 0]
        y = self.pos[:, 1]
        idx = y * self.width + x
        food_ph_flat = self.food_pheromone.ravel()
        home_ph_flat = self.home_pheromone.ravel()
        food_flat = self.food.ravel()

        carrying_now = self.carry > cp.float32(1.0e-6)
        food_deposit = cp.where(carrying_now, self.food_deposit, cp.float32(0.0))
        home_deposit = cp.where(~carrying_now, self.home_deposit, cp.float32(0.0))
        scatter_add(food_ph_flat, idx, food_deposit)
        scatter_add(home_ph_flat, idx, home_deposit)

        dx_nest = x - self.nest_x
        dy_nest = y - self.nest_y
        in_nest = carrying_now & ((dx_nest * dx_nest + dy_nest * dy_nest) <= self.nest_radius_sq)
        nest_delivered = self.carry * in_nest.astype(cp.float32)
        self._collected_food_acc += nest_delivered.sum(dtype=cp.float32)
        self.carry -= nest_delivered
        self.dir = cp.where(in_nest, (self.dir + 4) % 8, self.dir)

        can_pick = (self.carry <= cp.float32(1.0e-6)) & (food_flat[idx] > 0.0)
        pick_idx = idx[can_pick]
        cp.add.at(self.food_request.ravel(), pick_idx, cp.float32(1.0))
        request_at = self.food_request.ravel()[idx]
        share = cp.minimum(food_flat[idx] / cp.maximum(request_at, cp.float32(1.0e-6)), cp.float32(1.0))
        self.carry = cp.where(can_pick, share, self.carry)
        picked = can_pick & (self.carry > cp.float32(1.0e-6))
        self.dir = cp.where(picked, (self.dir + 4) % 8, self.dir)

        carrying = self.carry > cp.float32(1.0e-6)

        options = (self.dir[:, None] + self._dir_offsets) % 8

        raw_next_x = x[:, None] + self.dir_dx[options]
        raw_next_y = y[:, None] + self.dir_dy[options]
        valid_mask = (
            (raw_next_x >= self.min_x)
            & (raw_next_x <= self.max_x)
            & (raw_next_y >= self.min_y)
            & (raw_next_y <= self.max_y)
        )
        next_x = cp.where(valid_mask, raw_next_x, x[:, None])
        next_y = cp.where(valid_mask, raw_next_y, y[:, None])
        next_idx = next_y * self.width + next_x

        scores = cp.where(valid_mask, cp.float32(0.0), cp.float32(-1.0e6))
        scores[:, 0] = scores[:, 0] + cp.where(valid_mask[:, 0], self.forward_bias, cp.float32(0.0))

        source_scent = cp.where(carrying[:, None], self.home_scent.ravel()[next_idx], self.food_scent.ravel()[next_idx])
        scores = scores + cp.where(valid_mask, source_scent * self.target_weight, cp.float32(0.0))

        follow_flat = cp.where(carrying[:, None], self.home_pheromone.ravel()[next_idx], self.food_pheromone.ravel()[next_idx])
        scores = scores + cp.where(valid_mask, follow_flat * self.pheromone_weight, cp.float32(0.0))

        food_bonus = food_flat[next_idx] * self.food_weight
        scores = scores + cp.where(valid_mask, cp.where(carrying[:, None], cp.float32(0.0), food_bonus), cp.float32(0.0))

        step_term = cp.float32(self.steps * 13)
        base_noise = step_term + (self.ant_index.astype(cp.float32) * cp.float32(57.0))
        noise_a = cp.sin(base_noise + cp.float32(11.0))
        noise_b = cp.sin(base_noise + cp.float32(29.0))
        noise_c = cp.sin(base_noise + cp.float32(47.0))
        scores[:, 0] = scores[:, 0] + cp.where(valid_mask[:, 0], (cp.float32(0.5) + cp.float32(0.5) * noise_a) * self.noise_weight, cp.float32(0.0))
        scores[:, 1] = scores[:, 1] + cp.where(valid_mask[:, 1], (cp.float32(0.5) + cp.float32(0.5) * noise_b) * self.noise_weight, cp.float32(0.0))
        scores[:, 2] = scores[:, 2] + cp.where(valid_mask[:, 2], (cp.float32(0.5) + cp.float32(0.5) * noise_c) * self.noise_weight, cp.float32(0.0))

        any_valid = cp.any(valid_mask, axis=1)
        choice = cp.argmax(scores, axis=1)
        row_idx = self.ant_index
        next_dir = options[row_idx, choice]
        chosen_x = next_x[row_idx, choice].astype(cp.int32)
        chosen_y = next_y[row_idx, choice].astype(cp.int32)
        self.dir = cp.where(any_valid, next_dir, (self.dir + 4) % 8).astype(cp.int32)
        self.pos[:, 0] = cp.where(any_valid, chosen_x, x).astype(cp.int32)
        self.pos[:, 1] = cp.where(any_valid, chosen_y, y).astype(cp.int32)

    def _cleanup_stage(self):
        pending = self.food_request > cp.float32(0.0)
        take = cp.minimum(self.food, self.food_request)
        self.food = cp.where(pending, self.food - take, self.food)
        cp.maximum(self.food, cp.float32(0.0), out=self.food)

    def _diffuse_stage(self):
        self._food_pad[1:-1, 1:-1] = self.food_pheromone
        food_neighbors = (
            self._food_pad[1:-1, :-2]
            + self._food_pad[1:-1, 2:]
            + self._food_pad[:-2, 1:-1]
            + self._food_pad[2:, 1:-1]
        )
        mixed_food = self.food_pheromone * (cp.float32(1.0) - self.diffusion)
        mixed_food = mixed_food + (food_neighbors * cp.float32(0.25) * self.diffusion)
        self.food_pheromone_next[...] = mixed_food * self.evaporation

        self._home_pad[1:-1, 1:-1] = self.home_pheromone
        home_neighbors = (
            self._home_pad[1:-1, :-2]
            + self._home_pad[1:-1, 2:]
            + self._home_pad[:-2, 1:-1]
            + self._home_pad[2:, 1:-1]
        )
        mixed_home = self.home_pheromone * (cp.float32(1.0) - self.diffusion)
        mixed_home = mixed_home + (home_neighbors * cp.float32(0.25) * self.diffusion)
        self.home_pheromone_next[...] = mixed_home * self.evaporation

    def _commit_stage(self):
        self.food_pheromone[...] = self.food_pheromone_next
        self.home_pheromone[...] = self.home_pheromone_next

    def _step_once(self):
        stage_times = {
            "prepare": self._run_stage("prepare", self._prepare_stage),
            "ants": self._run_stage("ants", self._ants_stage),
            "cleanup": self._run_stage("cleanup", self._cleanup_stage),
            "diffuse": self._run_stage("diffuse", self._diffuse_stage),
            "commit": self._run_stage("commit", self._commit_stage),
        }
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
        self.collected_food = float(self._collected_food_acc)
        snapshot_start = time.perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        out = {
            "buffers": {
                "ant_pos": cp.asnumpy(self.pos),
                "ant_dir": cp.asnumpy(self.dir),
                "ant_carry": cp.asnumpy(self.carry),
                "food": cp.asnumpy(self.food).ravel(),
                "food_request": cp.asnumpy(self.food_request).ravel(),
                "food_scent": cp.asnumpy(self.food_scent).ravel(),
                "home_scent": cp.asnumpy(self.home_scent).ravel(),
                "food_pheromone": cp.asnumpy(self.food_pheromone).ravel(),
                "home_pheromone": cp.asnumpy(self.home_pheromone).ravel(),
                "ant_step": np.array([self.steps], dtype=np.int32),
                "ant_collected": np.array([self.collected_food], dtype=np.float32),
            }
        }
        self.profile["host_sync_to_cpu_s"] += time.perf_counter() - snapshot_start
        return out

    def download(self):
        download_start = time.perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        out = {
            "buffers": {
                "ant_pos": cp.asnumpy(self.pos),
                "ant_dir": cp.asnumpy(self.dir),
                "ant_carry": cp.asnumpy(self.carry),
                "food": cp.asnumpy(self.food).ravel(),
                "food_request": cp.asnumpy(self.food_request).ravel(),
                "food_scent": cp.asnumpy(self.food_scent).ravel(),
                "home_scent": cp.asnumpy(self.home_scent).ravel(),
                "food_pheromone": cp.asnumpy(self.food_pheromone).ravel(),
                "food_pheromone_next": cp.asnumpy(self.food_pheromone_next).ravel(),
                "home_pheromone": cp.asnumpy(self.home_pheromone).ravel(),
                "home_pheromone_next": cp.asnumpy(self.home_pheromone_next).ravel(),
                "ant_step": np.array([self.steps], dtype=np.int32),
                "ant_collected": np.array([self.collected_food], dtype=np.float32),
            }
        }
        self.profile["download_s"] += time.perf_counter() - download_start
        return out


def create_handwritten_ant_colony_executable(config, *, enable_profiling=False):
    exe = HandwrittenAntColonyExecutable(config)
    exe.enable_profiling(enable_profiling)
    return {"exe": exe, "config": config}


def read_handwritten_ant_snapshot(exe):
    return exe.snapshot()


def summarize_handwritten_snapshot(snapshot, config):
    return ac.summarize_snapshot(snapshot, config)


def run_handwritten_ant_colony(config, *, render=False, enable_profiling=False, csv_path=None):
    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    effective_profile = bool(enable_profiling)
    bundle = create_handwritten_ant_colony_executable(config, enable_profiling=effective_profile)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    renderer = ac.AntColonyRenderer(config) if render else None
    observe_every = int(config.render_every) if render else int(config.snapshot_every)

    run_summary = {
        "config": asdict(config),
        "rendered": bool(render),
        "observations": [],
    }

    periodic_snapshot_s = 0.0
    periodic_render_s = 0.0
    snapshot_count = 0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0
    sim_step_seconds = ac.SIM_STEP_SECONDS
    last_observed_colony_food = 0.0

    simulation_start = time.perf_counter()
    for step in range(1, int(config.steps) + 1):
        profile_before = trace.capture_profile_counters(exe) if effective_profile else None
        step_start = time.perf_counter()
        exe.step(1)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed

        csv_row_written = False
        if observe_every > 0 and step % observe_every == 0:
            snapshot_start = time.perf_counter()
            snapshot = read_handwritten_ant_snapshot(exe)
            periodic_snapshot_s += time.perf_counter() - snapshot_start
            snapshot_count += 1
            summary = summarize_handwritten_snapshot(snapshot, config)
            collected_food = float(summary["colony_food_stored"] - last_observed_colony_food)
            if collected_food < 0.0:
                collected_food = 0.0
            last_observed_colony_food = float(summary["colony_food_stored"])
            run_summary["observations"].append(
                {
                    "step": int(step),
                    "collected_food": collected_food,
                    "colony_food_stored": float(summary["colony_food_stored"]),
                    "carrying_ants": int(summary["carrying_ants"]),
                    "carrying_food_mass": float(summary["carrying_food_mass"]),
                    "food_remaining": float(summary["food_remaining"]),
                    "food_pheromone_mean": float(summary["food_pheromone_mean"]),
                    "food_pheromone_max": float(summary["food_pheromone_max"]),
                    "home_pheromone_mean": float(summary["home_pheromone_mean"]),
                    "home_pheromone_max": float(summary["home_pheromone_max"]),
                }
            )
            if capture_csv:
                profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                    exe,
                    profile_before,
                    ac.AC_KERNEL_STAGES,
                    enable_profiling=effective_profile,
                )
                trace.append_trace_row(
                    per_frame_metrics,
                    frame=step,
                    sim_step_seconds=sim_step_seconds,
                    wall_step_s=step_elapsed,
                    cumulative_wall_time_s=cumulative_wall_time_s,
                    stage_names=ac.AC_KERNEL_STAGES,
                    demo_fields={
                        "collected_food": collected_food,
                        "colony_food_stored": float(summary["colony_food_stored"]),
                        "carrying_ants": int(summary["carrying_ants"]),
                        "carrying_food_mass": float(summary["carrying_food_mass"]),
                        "food_remaining": float(summary["food_remaining"]),
                        "food_pheromone_mean": float(summary["food_pheromone_mean"]),
                        "food_pheromone_max": float(summary["food_pheromone_max"]),
                        "home_pheromone_mean": float(summary["home_pheromone_mean"]),
                        "home_pheromone_max": float(summary["home_pheromone_max"]),
                    },
                    host_materialization_s=0.0,
                    metrics_capture_s=metrics_capture_s,
                    profile_fields=profile_fields,
                )
                csv_row_written = True
            if renderer is not None:
                draw_start = time.perf_counter()
                keep_open = renderer.draw(step, summary)
                periodic_render_s += time.perf_counter() - draw_start
                if float(config.sleep) > 0.0:
                    time.sleep(float(config.sleep))
                if not keep_open:
                    break
        if capture_csv and not csv_row_written:
            profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                exe,
                profile_before,
                ac.AC_KERNEL_STAGES,
                enable_profiling=effective_profile,
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=step,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=ac.AC_KERNEL_STAGES,
                demo_fields={column: None for column in ac.AC_DEMO_COLUMNS},
                host_materialization_s=0.0,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )
    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()
    final_snapshot_start = time.perf_counter()
    final_snapshot = read_handwritten_ant_snapshot(exe)
    final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_summary = summarize_handwritten_snapshot(final_snapshot, config)
    memory_after_final_snapshot = exe.memory_stats()
    if capture_csv and per_frame_metrics:
        per_frame_metrics[-1].update(
            {
                "collected_food": float(final_summary["colony_food_stored"]),
                "colony_food_stored": float(final_summary["colony_food_stored"]),
                "carrying_ants": int(final_summary["carrying_ants"]),
                "carrying_food_mass": float(final_summary["carrying_food_mass"]),
                "food_remaining": float(final_summary["food_remaining"]),
                "food_pheromone_mean": float(final_summary["food_pheromone_mean"]),
                "food_pheromone_max": float(final_summary["food_pheromone_max"]),
                "home_pheromone_mean": float(final_summary["home_pheromone_mean"]),
                "home_pheromone_max": float(final_summary["home_pheromone_max"]),
            }
        )

    full_download_start = time.perf_counter()
    exe.download()
    full_download_s = time.perf_counter() - full_download_start
    memory_after_download = exe.memory_stats()

    profile_snapshot = exe.get_profile()
    reported_steps = int(profile_snapshot["steps"])
    profile = profile_snapshot if enable_profiling else None
    stage_time_total_s = sum(profile["stage_time_s"].values()) if profile is not None else None
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s

    report = {
        **run_summary,
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "steps": reported_steps,
        "simulation_fps": csvm.run_simulation_fps(reported_steps, simulation_wall_s, sim_step_seconds=sim_step_seconds),
        "step_fps": csvm.run_step_fps(reported_steps, simulation_wall_s),
        "sim_step_seconds": sim_step_seconds,
        "simulation_time_s": csvm.simulation_time_s(reported_steps, sim_step_seconds),
        "kernel_stage_fps": (reported_steps / stage_time_total_s) if stage_time_total_s not in (None, 0.0) else None,
        "snapshot_interval": int(observe_every),
        "snapshot_count": int(snapshot_count),
        "periodic_snapshot_s": periodic_snapshot_s,
        "periodic_render_s": periodic_render_s,
        "final_snapshot_s": final_snapshot_s,
        "full_download_s": full_download_s,
        "memory_after_compile": memory_after_compile,
        "memory_after_run": memory_after_run,
        "memory_after_final_snapshot": memory_after_final_snapshot,
        "memory_after_download": memory_after_download,
        "final_colony_food_stored": float(final_summary["colony_food_stored"]),
        "final_carrying_ants": int(final_summary["carrying_ants"]),
        "final_carrying_food_mass": float(final_summary["carrying_food_mass"]),
        "final_food_remaining": float(final_summary["food_remaining"]),
        "final_food_pheromone_mean": float(final_summary["food_pheromone_mean"]),
        "final_food_pheromone_max": float(final_summary["food_pheromone_max"]),
        "final_home_pheromone_mean": float(final_summary["home_pheromone_mean"]),
        "final_home_pheromone_max": float(final_summary["home_pheromone_max"]),
        "runtime_profile": profile,
        "per_frame_metrics": per_frame_metrics,
    }

    if capture_csv:
        ac.write_trace_csv(report, csv_path)

    if renderer is not None and not renderer.closed:
        renderer.draw(reported_steps, final_summary)
        renderer.root.mainloop()

    return report


def parse_args(argv):
    return ac.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    config = ac.build_config(args)
    result = run_handwritten_ant_colony(
        config,
        render=args.render,
        enable_profiling=args.profile_runtime,
        csv_path=args.csv,
    )
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
