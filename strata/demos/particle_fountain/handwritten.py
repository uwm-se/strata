import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
import cupy as cp
import numpy as np
# Allow the demo to be run directly via `python strata/demos/particle_fountain_handwritten.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))
from strata.demos.particle_fountain import dsl as pf
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.handwritten_ecs import HandwrittenArchetypeWorld
from strata.demos._shared.handwritten_kernels import fountain_simulate_live_slots
from strata.demos._shared.handwritten_runtime import gpu_memory_stats
from strata.demos._shared import trace_csv as trace
class HandwrittenParticleFountain:
    def __init__(self, config):
        pf._validate_config(config)
        self.config = config
        self.emitter_count = int(config.emitter_count)
        self.particle_capacity = int(config.particle_count)
        self.world = HandwrittenArchetypeWorld()
        self.emitters = self.world.declare_archetype(
            ("Emitter",),
            capacity=self.emitter_count,
            columns={
                "Emitter.cooldown": cp.float32,
                "Emitter.interval": cp.float32,
                "Emitter.vx": cp.float32,
                "Emitter.vy": cp.float32,
                "Emitter.vx_step": cp.float32,
                "Emitter.lifetime": cp.float32,
                "Emitter.radius": cp.float32,
                "Emitter.hue": cp.float32,
                "Emitter.spawned_count": cp.int32,
            },
        )
        self.pos_x = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.pos_y = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.vel_x = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.vel_y = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.age = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.lifetime = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.radius = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.hue = cp.zeros((self.particle_capacity,), dtype=cp.float32)
        self.live_slots = cp.zeros((self.particle_capacity,), dtype=cp.int32)
        self.live_count = 0
        self.free_stack = cp.arange(self.particle_capacity, dtype=cp.int32)
        self.free_count = self.particle_capacity
        self._dead_flags = cp.zeros((self.particle_capacity,), dtype=cp.uint8)
        self.dt = float(config.dt)
        self.gravity = float(config.gravity)
        self.emitter_x = cp.float32(config.emitter_x)
        self.emitter_y = cp.float32(config.emitter_y)
        self.floor_y = cp.float32(config.floor_y)
        self.vx_min = cp.float32(config.velocity_x_min)
        self.vx_max = cp.float32(config.velocity_x_max)
        emitter_values = {name: cp.zeros((self.emitter_count,), dtype=column.dtype) for name, column in self.emitters.columns.items()}
        for idx, (emitter,) in enumerate(pf._emitter_batches(config)):
            emitter_values["Emitter.cooldown"][idx] = emitter.cooldown
            emitter_values["Emitter.interval"][idx] = emitter.interval
            emitter_values["Emitter.vx"][idx] = emitter.vx
            emitter_values["Emitter.vy"][idx] = emitter.vy
            emitter_values["Emitter.vx_step"][idx] = emitter.vx_step
            emitter_values["Emitter.lifetime"][idx] = emitter.lifetime
            emitter_values["Emitter.radius"][idx] = emitter.radius
            emitter_values["Emitter.hue"][idx] = emitter.hue
            emitter_values["Emitter.spawned_count"][idx] = emitter.spawned_count
        self.world.spawn_immediate(("Emitter",), emitter_values, count=self.emitter_count)
        self.steps = 0
        self.profile = {
            "steps": 0,
            "initial_upload_s": 0.0,
            "plan_refresh_s": 0.0,
            "host_sync_to_cpu_s": 0.0,
            "host_upload_s": 0.0,
            "download_s": 0.0,
            "stage_time_s": {
                "emit": 0.0,
                "simulate": 0.0,
                "structural_apply": 0.0,
            },
            "stage_calls": {
                "emit": 0,
                "simulate": 0,
                "structural_apply": 0,
            },
            "stage_metadata": {
                "emit": {"execution_domain": "device", "system_names": ["emit_particles"], "op_count": 1},
                "simulate": {"execution_domain": "device", "system_names": ["simulate_particles"], "op_count": 1},
                "structural_apply": {"execution_domain": "device", "system_names": ["structural_apply"], "op_count": 0},
            },
        }
    @property
    def particles(self):
        """Compatibility shim for benchmarks that read ``simulation.particles.live_count``."""
        return self
    def memory_stats(self):
        return gpu_memory_stats()
    def _record_stage_time(self, stage_name, elapsed_s):
        self.profile["stage_time_s"][stage_name] += float(elapsed_s)
        self.profile["stage_calls"][stage_name] += 1
    def _time_stage_event(self, stage_name, fn):
        start_event = cp.cuda.Event()
        end_event = cp.cuda.Event()
        start_event.record()
        result = fn()
        end_event.record()
        return stage_name, result, start_event, end_event
    def _emit_stage(self):
        emitter = self.emitters.columns
        emitter["Emitter.cooldown"] += self.dt
        emit_mask = emitter["Emitter.cooldown"] >= emitter["Emitter.interval"]
        emitter["Emitter.cooldown"][emit_mask] -= emitter["Emitter.interval"][emit_mask]
        next_vx = emitter["Emitter.vx"][emit_mask] + emitter["Emitter.vx_step"][emit_mask]
        next_vx = cp.where(next_vx > self.vx_max, self.vx_min, next_vx)
        next_vx = cp.where(next_vx < self.vx_min, self.vx_max, next_vx)
        emitter["Emitter.vx"][emit_mask] = next_vx
        emitter["Emitter.spawned_count"][emit_mask] += 1
        spawn_room = self.particle_capacity - self.live_count
        if spawn_room <= 0 or self.free_count <= 0:
            return 0
        spawn_count = int(cp.sum(emit_mask, dtype=cp.int32))
        if spawn_count <= 0:
            return 0
        spawn_count = min(spawn_count, self.free_count, spawn_room)
        if spawn_count <= 0:
            return 0
        emitter_ids = cp.flatnonzero(emit_mask)[:spawn_count]
        new_slots = self.free_stack[self.free_count - spawn_count : self.free_count]
        self.free_count -= spawn_count
        self.pos_x[new_slots] = self.emitter_x
        self.pos_y[new_slots] = self.emitter_y
        self.vel_x[new_slots] = emitter["Emitter.vx"][emitter_ids]
        self.vel_y[new_slots] = emitter["Emitter.vy"][emitter_ids]
        self.age[new_slots] = cp.float32(0.0)
        self.lifetime[new_slots] = emitter["Emitter.lifetime"][emitter_ids]
        self.radius[new_slots] = emitter["Emitter.radius"][emitter_ids]
        self.hue[new_slots] = emitter["Emitter.hue"][emitter_ids]
        start = self.live_count
        stop = start + spawn_count
        self.live_slots[start:stop] = new_slots
        self.live_count = stop
        return spawn_count
    def _simulate_stage(self):
        count = self.live_count
        if count <= 0:
            return
        slots = self.live_slots[:count]
        fountain_simulate_live_slots(
            live_slots=slots,
            live_count=count,
            pos_x=self.pos_x,
            pos_y=self.pos_y,
            vel_x=self.vel_x,
            vel_y=self.vel_y,
            age=self.age,
            lifetime=self.lifetime,
            dead_flags=self._dead_flags[:count],
            gravity=self.gravity,
            dt=self.dt,
            floor_y=float(self.floor_y),
        )
        dead = self._dead_flags[:count].astype(cp.bool_)
        keep = ~dead
        alive_slots = slots[keep]
        dead_slots = slots[dead]
        dead_count = dead_slots.shape[0]
        if dead_count <= 0:
            return
        kept_count = alive_slots.shape[0]
        self.live_slots[:kept_count] = alive_slots
        self.live_count = int(kept_count)
        self.free_stack[self.free_count : self.free_count + dead_count] = dead_slots
        self.free_count += int(dead_count)
    def step(self, *, profile_stages=False):
        if profile_stages:
            timed_stages = []
            stage_name, _pending, start_event, end_event = self._time_stage_event("emit", self._emit_stage)
            timed_stages.append((stage_name, start_event, end_event))
            stage_name, _unused, start_event, end_event = self._time_stage_event("simulate", self._simulate_stage)
            timed_stages.append((stage_name, start_event, end_event))
            timed_stages[-1][2].synchronize()
            elapsed_by_stage = {
                stage_name: cp.cuda.get_elapsed_time(start_event, end_event) / 1000.0
                for stage_name, start_event, end_event in timed_stages
            }
            emit_elapsed = elapsed_by_stage["emit"]
            simulate_elapsed = elapsed_by_stage["simulate"]
            structural_elapsed = 0.0
            for stage_name, elapsed_s in elapsed_by_stage.items():
                self._record_stage_time(stage_name, elapsed_s)
        else:
            self._emit_stage()
            emit_elapsed = None
            self._simulate_stage()
            simulate_elapsed = None
            structural_elapsed = None
        self.steps += 1
        self.profile["steps"] = self.steps
        return {
            "emit": emit_elapsed,
            "simulate": simulate_elapsed,
            "structural_apply": structural_elapsed,
        }
    def summary(self):
        count = int(self.live_count)
        emitter = self.emitters.columns
        spawned_total = int(emitter["Emitter.spawned_count"].sum().item())
        summary = {
            "particle_capacity": int(self.particle_capacity),
            "active_count": count,
            "spawned_total": spawned_total,
            "fill_ratio": float(count / self.particle_capacity) if self.particle_capacity > 0 else 0.0,
            "mean_height": 0.0,
            "max_height": 0.0,
            "mean_speed": 0.0,
            "max_speed": 0.0,
            "mean_age": 0.0,
            "mean_lifetime": 0.0,
            "mean_x": 0.0,
            "spread_x": 0.0,
        }
        if count <= 0:
            return summary
        slots = self.live_slots[:count]
        x = self.pos_x[slots]
        y = self.pos_y[slots]
        vx = self.vel_x[slots]
        vy = self.vel_y[slots]
        age = self.age[slots]
        lifetime = self.lifetime[slots]
        speed = cp.sqrt(vx * vx + vy * vy)
        summary["mean_height"] = float(y.mean().item())
        summary["max_height"] = float(y.max().item())
        summary["mean_speed"] = float(speed.mean().item())
        summary["max_speed"] = float(speed.max().item())
        summary["mean_age"] = float(age.mean().item())
        summary["mean_lifetime"] = float(lifetime.mean().item())
        summary["mean_x"] = float(x.mean().item())
        summary["spread_x"] = float(x.std().item()) if count > 1 else 0.0
        return summary
def create_handwritten_particle_fountain(config):
    setup_start = time.perf_counter()
    simulation = HandwrittenParticleFountain(config)
    setup_wall_s = time.perf_counter() - setup_start
    return {"simulation": simulation, "config": config, "setup_wall_s": setup_wall_s}
def _observe(run_summary, step, summary):
    run_summary["observations"].append(
        {
            "step": int(step),
            "active_count": int(summary["active_count"]),
            "fill_ratio": float(summary["fill_ratio"]),
            "mean_height": float(summary["mean_height"]),
            "max_height": float(summary["max_height"]),
            "mean_speed": float(summary["mean_speed"]),
            "max_speed": float(summary["max_speed"]),
            "spawned_total": int(summary["spawned_total"]),
        }
    )
def run_handwritten_particle_fountain(config, *, enable_profiling=False, csv_path=None):
    bundle = create_handwritten_particle_fountain(config)
    simulation = bundle["simulation"]
    compile_wall_s = bundle["setup_wall_s"]
    capture_csv = csv_path is not None
    effective_profile = bool(enable_profiling)
    observe_every = int(config.snapshot_every)
    memory_after_compile = simulation.memory_stats()
    run_summary = {
        "config": asdict(config),
        "rendered": False,
        "observations": [],
    }
    per_frame_metrics = []
    periodic_snapshot_s = 0.0
    periodic_render_s = 0.0
    snapshot_count = 0
    cumulative_wall_time_s = 0.0
    sim_step_seconds = float(config.dt)
    spawned_total_cached = 0
    simulation_start = time.perf_counter()
    for step in range(1, int(config.steps) + 1):
        step_start = time.perf_counter()
        stage_times = simulation.step(profile_stages=effective_profile)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed
        if capture_csv:
            count = int(simulation.live_count)
            capacity = int(config.particle_count)
            step_summary = {
                "active_count": count,
                "spawned_total": spawned_total_cached,
                "fill_ratio": float(count / capacity) if capacity > 0 else 0.0,
                "mean_height": "",
                "max_height": "",
                "mean_speed": "",
                "max_speed": "",
            }
            host_materialization_s = 0.0
            if observe_every > 0 and step % observe_every == 0:
                snapshot_start = time.perf_counter()
                step_summary = simulation.summary()
                spawned_total_cached = int(step_summary["spawned_total"])
                host_materialization_s = time.perf_counter() - snapshot_start
                periodic_snapshot_s += host_materialization_s
                snapshot_count += 1
            memory_stats = simulation.memory_stats()
            profile_fields = (
                trace.profile_fields_from_stage_times(stage_times, pf.PF_KERNEL_STAGES, memory_stats=memory_stats)
                if effective_profile
                else None
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=step,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=pf.PF_KERNEL_STAGES,
                demo_fields={
                    "active_count": int(step_summary["active_count"]),
                    "fill_ratio": float(step_summary["fill_ratio"]),
                    "spawned_total": int(step_summary["spawned_total"]),
                    "mean_height": step_summary["mean_height"],
                    "max_height": step_summary["max_height"],
                    "mean_speed": step_summary["mean_speed"],
                    "max_speed": step_summary["max_speed"],
                },
                host_materialization_s=host_materialization_s,
                metrics_capture_s=0.0,
                profile_fields=profile_fields,
            )
        if observe_every > 0 and step % observe_every == 0:
            if capture_csv:
                summary = step_summary
            else:
                snapshot_start = time.perf_counter()
                summary = simulation.summary()
                periodic_snapshot_s += time.perf_counter() - snapshot_start
                snapshot_count += 1
            _observe(run_summary, step, summary)
    simulation_wall_s = time.perf_counter() - simulation_start
    memory_after_run = simulation.memory_stats()
    final_snapshot_start = time.perf_counter()
    final_summary = simulation.summary()
    final_snapshot_s = time.perf_counter() - final_snapshot_start
    if capture_csv and per_frame_metrics:
        per_frame_metrics[-1].update(
            {
                "active_count": int(final_summary["active_count"]),
                "fill_ratio": float(final_summary["fill_ratio"]),
                "spawned_total": int(final_summary["spawned_total"]),
                "mean_height": float(final_summary["mean_height"]),
                "max_height": float(final_summary["max_height"]),
                "mean_speed": float(final_summary["mean_speed"]),
                "max_speed": float(final_summary["max_speed"]),
            }
        )
    memory_after_final_snapshot = simulation.memory_stats()
    full_download_start = time.perf_counter()
    full_download_s = time.perf_counter() - full_download_start
    memory_after_download = simulation.memory_stats()
    profile = simulation.profile if effective_profile else None
    stage_time_total_s = sum(profile["stage_time_s"].values()) if profile is not None else None
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s
    report = {
        **run_summary,
        "compile_wall_s": compile_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "steps": int(simulation.steps),
        "simulation_fps": csvm.run_simulation_fps(simulation.steps, simulation_wall_s, sim_step_seconds=sim_step_seconds),
        "step_fps": csvm.run_step_fps(simulation.steps, simulation_wall_s),
        "sim_step_seconds": sim_step_seconds,
        "simulation_time_s": csvm.simulation_time_s(simulation.steps, sim_step_seconds),
        "kernel_stage_fps": (simulation.steps / stage_time_total_s) if stage_time_total_s not in (None, 0.0) else None,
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
        "final_active_count": int(final_summary["active_count"]),
        "final_fill_ratio": float(final_summary["fill_ratio"]),
        "final_mean_height": float(final_summary["mean_height"]),
        "final_max_height": float(final_summary["max_height"]),
        "final_mean_speed": float(final_summary["mean_speed"]),
        "final_max_speed": float(final_summary["max_speed"]),
        "final_spawned_total": int(final_summary["spawned_total"]),
        "runtime_profile": profile if enable_profiling else None,
        "per_frame_metrics": per_frame_metrics,
    }
    if capture_csv:
        pf.write_trace_csv(report, csv_path)
    return report
def main(argv):
    args = pf.parse_args(argv)
    if args.render:
        raise ValueError("render is not supported for the handwritten particle fountain baseline")
    config = pf.build_config(args)
    result = run_handwritten_particle_fountain(
        config,
        enable_profiling=args.profile_runtime,
        csv_path=args.csv,
    )
    from strata.demos._shared.cli import emit_report
    emit_report(result, args=args)
if __name__ == "__main__":
    main(sys.argv[1:])
