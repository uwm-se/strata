import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cupy as cp
import numpy as np


# Allow the demo to be run directly via `python strata/demos/reaction_diffusion_handwritten.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.reaction_diffusion import dsl as rd
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.handwritten_ecs import HandwrittenArchetypeWorld
from strata.demos._shared.handwritten_runtime import gpu_memory_stats
from strata.demos._shared import trace_csv as trace


class HandwrittenReactionDiffusionExecutable:
    def __init__(self, config):
        rd._validate_config(config)
        self.config = config
        self.width = int(config.width)
        self.height = int(config.height)
        self.shape = (self.height, self.width)
        self.da = cp.float32(float(config.da))
        self.db = cp.float32(float(config.db))
        self.feed = cp.float32(float(config.feed))
        self.kill = cp.float32(float(config.kill))
        self.dt = cp.float32(float(config.dt))
        self.steps = 0
        self.profiling_enabled = False
        self.cell_count = self.width * self.height

        init_start = time.perf_counter()
        a0, b0 = rd._initial_fields(config)
        self.world = HandwrittenArchetypeWorld()
        self.cells = self.world.declare_archetype(
            ("RDCell",),
            capacity=self.cell_count,
            columns={"RDCell.idx": cp.int32},
        )
        self.world.spawn_immediate(
            ("RDCell",),
            {"RDCell.idx": cp.arange(self.cell_count, dtype=cp.int32)},
            count=self.cell_count,
        )
        self.a = cp.asarray(a0)
        self.b = cp.asarray(b0)
        self.a_next = cp.empty(self.shape, dtype=cp.float32)
        self.b_next = cp.empty(self.shape, dtype=cp.float32)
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
                "update": 0.0,
                "commit": 0.0,
            },
            "stage_calls": {
                "update": 0,
                "commit": 0,
            },
            "stage_metadata": {
                "update": {"execution_domain": "device", "system_names": ["update"], "op_count": 1},
                "commit": {"execution_domain": "device", "system_names": ["commit"], "op_count": 1},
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

    def _update_stage(self):
        lap_a = (
            cp.roll(self.a, 1, axis=1)
            + cp.roll(self.a, -1, axis=1)
            + cp.roll(self.a, 1, axis=0)
            + cp.roll(self.a, -1, axis=0)
            - 4.0 * self.a
        )
        lap_b = (
            cp.roll(self.b, 1, axis=1)
            + cp.roll(self.b, -1, axis=1)
            + cp.roll(self.b, 1, axis=0)
            + cp.roll(self.b, -1, axis=0)
            - 4.0 * self.b
        )
        ab2 = self.a * self.b * self.b
        self.a_next[...] = cp.clip(self.a + (self.da * lap_a - ab2 + self.feed * (1.0 - self.a)) * self.dt, 0.0, 1.0)
        self.b_next[...] = cp.clip(self.b + (self.db * lap_b + ab2 - (self.kill + self.feed) * self.b) * self.dt, 0.0, 1.0)

    def _commit_stage(self):
        self.a[...] = self.a_next
        self.b[...] = self.b_next

    def _step_once(self):
        stage_times = {
            "update": self._run_stage("update", self._update_stage),
            "commit": self._run_stage("commit", self._commit_stage),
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
        snapshot_start = time.perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        out = {
            "buffers": {
                "rd_a": cp.asnumpy(self.a).ravel(),
                "rd_b": cp.asnumpy(self.b).ravel(),
            }
        }
        self.profile["host_sync_to_cpu_s"] += time.perf_counter() - snapshot_start
        return out

    def download(self):
        download_start = time.perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        out = {
            "buffers": {
                "rd_a": cp.asnumpy(self.a).ravel(),
                "rd_b": cp.asnumpy(self.b).ravel(),
                "rd_a_next": cp.asnumpy(self.a_next).ravel(),
                "rd_b_next": cp.asnumpy(self.b_next).ravel(),
            }
        }
        self.profile["download_s"] += time.perf_counter() - download_start
        return out


def create_handwritten_reaction_diffusion_executable(config, *, enable_profiling=False):
    exe = HandwrittenReactionDiffusionExecutable(config)
    exe.enable_profiling(enable_profiling)
    return {"exe": exe, "config": config}


def read_handwritten_reaction_diffusion_snapshot(exe):
    return exe.snapshot()


def summarize_handwritten_snapshot(snapshot, config):
    return rd.summarize_snapshot(snapshot, config)


def run_handwritten_reaction_diffusion(config, *, render=False, enable_profiling=False, csv_path=None):
    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    effective_profile = bool(enable_profiling)
    bundle = create_handwritten_reaction_diffusion_executable(config, enable_profiling=effective_profile)
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    renderer = rd.ReactionDiffusionRenderer(config) if render else None
    observe_every = int(config.render_every) if render else int(config.snapshot_every)
    if capture_csv:
        observe_every = 1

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
    sim_step_seconds = float(config.dt)

    simulation_start = time.perf_counter()
    for step in range(1, int(config.steps) + 1):
        profile_before = trace.capture_profile_counters(exe) if effective_profile else None
        step_start = time.perf_counter()
        exe.step(1)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed

        if observe_every > 0 and step % observe_every == 0:
            snapshot_start = time.perf_counter()
            snapshot = read_handwritten_reaction_diffusion_snapshot(exe)
            periodic_snapshot_s += time.perf_counter() - snapshot_start
            snapshot_count += 1
            summary = summarize_handwritten_snapshot(snapshot, config)
            run_summary["observations"].append(
                {
                    "step": int(step),
                    "mean_a": float(summary["mean_a"]),
                    "mean_b": float(summary["mean_b"]),
                    "max_b": float(summary["max_b"]),
                    "std_b": float(summary["std_b"]),
                }
            )
            if capture_csv:
                profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                    exe,
                    profile_before,
                    rd.RD_KERNEL_STAGES,
                    enable_profiling=effective_profile,
                )
                trace.append_trace_row(
                    per_frame_metrics,
                    frame=step,
                    sim_step_seconds=sim_step_seconds,
                    wall_step_s=step_elapsed,
                    cumulative_wall_time_s=cumulative_wall_time_s,
                    stage_names=rd.RD_KERNEL_STAGES,
                    demo_fields={
                        "mean_a": float(summary["mean_a"]),
                        "mean_b": float(summary["mean_b"]),
                        "max_b": float(summary["max_b"]),
                        "std_b": float(summary["std_b"]),
                    },
                    host_materialization_s=0.0,
                    metrics_capture_s=metrics_capture_s,
                    profile_fields=profile_fields,
                )
            if renderer is not None:
                draw_start = time.perf_counter()
                keep_open = renderer.draw(step, summary)
                periodic_render_s += time.perf_counter() - draw_start
                if float(config.sleep) > 0.0:
                    time.sleep(float(config.sleep))
                if not keep_open:
                    break
    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()
    final_snapshot_start = time.perf_counter()
    final_snapshot = read_handwritten_reaction_diffusion_snapshot(exe)
    final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_summary = summarize_handwritten_snapshot(final_snapshot, config)
    memory_after_final_snapshot = exe.memory_stats()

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
        "final_mean_a": float(final_summary["mean_a"]),
        "final_mean_b": float(final_summary["mean_b"]),
        "final_max_b": float(final_summary["max_b"]),
        "final_std_b": float(final_summary["std_b"]),
        "runtime_profile": profile,
        "per_frame_metrics": per_frame_metrics,
    }

    if capture_csv:
        rd.write_trace_csv(report, csv_path)

    if renderer is not None and not renderer.closed:
        renderer.draw(reported_steps, final_summary)
        renderer.root.mainloop()

    return report


def parse_args(argv):
    return rd.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    config = rd.build_config(args)
    result = run_handwritten_reaction_diffusion(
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
