import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

# Allow the demo to be run directly via `python strata/demos/reaction_diffusion_ecs/dsl.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata import ENTITY_ROWS, Simulation, component, exact, i32, system
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos.reaction_diffusion import dsl as rd


RD_ECS_KERNEL_STAGES = ("update", "commit")
RD_ECS_DEMO_COLUMNS = rd.RD_DEMO_COLUMNS
ReactionDiffusionEcsConfig = rd.ReactionDiffusionConfig


@component
class RDCell:
    idx: i32


CELL_SIGNATURE = tuple(sorted((RDCell,), key=lambda c: c.__name__))


@system(group="update", domain=ENTITY_ROWS, query=exact(RDCell))
def reaction_diffusion_ecs_step(
    cell: RDCell,
    a: rd.RdA,
    b: rd.RdB,
    a_next: rd.RdANext,
    b_next: rd.RdBNext,
    params_i: rd.RdParamsI,
    params_f: rd.RdParamsF,
):
    w = params_i[0]
    h = params_i[1]
    idx = cell.idx
    x = idx % w
    y = int(idx / w)
    xm = (x + w - 1) % w
    xp = (x + 1) % w
    ym = (y + h - 1) % h
    yp = (y + 1) % h

    i_xm = y * w + xm
    i_xp = y * w + xp
    i_ym = ym * w + x
    i_yp = yp * w + x

    av = a[idx]
    bv = b[idx]
    lap_a = a[i_xm] + a[i_xp] + a[i_ym] + a[i_yp] - 4.0 * av
    lap_b = b[i_xm] + b[i_xp] + b[i_ym] + b[i_yp] - 4.0 * bv
    ab2 = av * bv * bv

    next_a = av + (params_f[0] * lap_a - ab2 + params_f[2] * (1.0 - av)) * params_f[4]
    next_b = bv + (params_f[1] * lap_b + ab2 - (params_f[3] + params_f[2]) * bv) * params_f[4]

    if next_a < 0.0:
        next_a = 0.0
    if next_a > 1.0:
        next_a = 1.0
    if next_b < 0.0:
        next_b = 0.0
    if next_b > 1.0:
        next_b = 1.0

    a_next[idx] = next_a
    b_next[idx] = next_b


@system(group="commit", domain=ENTITY_ROWS, query=exact(RDCell))
def commit_ecs_step(cell: RDCell, a: rd.RdA, b: rd.RdB, a_next: rd.RdANext, b_next: rd.RdBNext):
    idx = cell.idx
    a[idx] = a_next[idx]
    b[idx] = b_next[idx]


def _cell_batches(config):
    count = int(config.width) * int(config.height)
    for idx in range(count):
        yield (RDCell(idx=np.int32(idx)),)


def create_reaction_diffusion_ecs_executable(config, *, enable_profiling=False):
    rd._validate_config(config)

    sim = Simulation("reaction_diffusion_ecs")
    sim.register(RDCell)
    sim.add_system(reaction_diffusion_ecs_step)
    sim.add_system(commit_ecs_step)

    world = sim.world()
    cell_count = int(config.width) * int(config.height)
    world.declare_archetype(CELL_SIGNATURE, capacity=cell_count)
    world.configure_paging(enabled=False)

    a, b = rd._initial_fields(config)
    world.create_buffer("rd_a", a.ravel().copy())
    world.create_buffer("rd_b", b.ravel().copy())
    world.create_buffer("rd_a_next", np.zeros((cell_count,), dtype=np.float32))
    world.create_buffer("rd_b_next", np.zeros((cell_count,), dtype=np.float32))
    world.create_buffer("rd_params_i", np.array([int(config.width), int(config.height)], dtype=np.int32))
    world.create_buffer(
        "rd_params_f",
        np.array(
            [float(config.da), float(config.db), float(config.feed), float(config.kill), float(config.dt)],
            dtype=np.float32,
        ),
    )
    world.spawn_many(_cell_batches(config))

    exe = sim.compile()
    exe.enable_profiling(enable_profiling)
    return {"exe": exe, "config": config, "cell_count": cell_count}


def read_reaction_diffusion_ecs_snapshot(exe):
    return exe.snapshot(buffers=["rd_a", "rd_b"])


def read_reaction_diffusion_ecs_snapshot_cpu(exe):
    return {
        "buffers": {
            "rd_a": exe.world.buffers_cpu["rd_a"],
            "rd_b": exe.world.buffers_cpu["rd_b"],
        }
    }


def summarize_snapshot(snapshot, config):
    return rd.summarize_snapshot(snapshot, config)


def write_trace_csv(result, csv_path):
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=RD_ECS_KERNEL_STAGES,
        demo_columns=RD_ECS_DEMO_COLUMNS,
    )


def run_reaction_diffusion_ecs(config, *, render=False, enable_profiling=False, csv_path=None, force_host_roundtrip=False):
    if render:
        raise ValueError("render is not implemented for the ECS reaction-diffusion variant")

    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    sim_step_seconds = float(config.dt)
    bundle = create_reaction_diffusion_ecs_executable(config, enable_profiling=bool(enable_profiling))
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    observe_every = int(config.snapshot_every)
    run_summary = {
        "config": asdict(config),
        "rendered": False,
        "observations": [],
        "ecs_variant": True,
    }

    periodic_snapshot_s = 0.0
    snapshot_count = 0
    per_frame_metrics = []
    cumulative_wall_time_s = 0.0

    simulation_start = time.perf_counter()
    for step in range(1, int(config.steps) + 1):
        profile_before = trace.capture_profile_counters(exe) if enable_profiling else None
        step_start = time.perf_counter()
        exe.step(1)
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed
        host_materialization_s = 0.0

        if force_host_roundtrip:
            roundtrip = exe.force_host_roundtrip()
            host_materialization_s = roundtrip["host_roundtrip_s"]
            periodic_snapshot_s += host_materialization_s
            snapshot_count += 1

        demo_fields = {column: None for column in RD_ECS_DEMO_COLUMNS}
        if observe_every > 0 and step % observe_every == 0:
            if force_host_roundtrip:
                snapshot = read_reaction_diffusion_ecs_snapshot_cpu(exe)
            else:
                snapshot_start = time.perf_counter()
                snapshot = read_reaction_diffusion_ecs_snapshot(exe)
                host_materialization_s += time.perf_counter() - snapshot_start
                periodic_snapshot_s += host_materialization_s
                snapshot_count += 1
            summary = summarize_snapshot(snapshot, config)
            demo_fields = {
                "mean_a": float(summary["mean_a"]),
                "mean_b": float(summary["mean_b"]),
                "max_b": float(summary["max_b"]),
                "std_b": float(summary["std_b"]),
            }
            run_summary["observations"].append({"step": int(step), **demo_fields})

        if capture_csv:
            profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
                exe,
                profile_before,
                RD_ECS_KERNEL_STAGES,
                enable_profiling=bool(enable_profiling),
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=step,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=RD_ECS_KERNEL_STAGES,
                demo_fields=demo_fields,
                host_materialization_s=host_materialization_s,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )

    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()
    if force_host_roundtrip:
        final_snapshot = read_reaction_diffusion_ecs_snapshot_cpu(exe)
        final_snapshot_s = 0.0
    else:
        final_snapshot_start = time.perf_counter()
        final_snapshot = read_reaction_diffusion_ecs_snapshot(exe)
        final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_summary = summarize_snapshot(final_snapshot, config)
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
        "force_host_synchronization": bool(force_host_roundtrip),
        "snapshot_count": int(snapshot_count),
        "periodic_snapshot_s": periodic_snapshot_s,
        "host_materialization_s": periodic_snapshot_s,
        "periodic_render_s": 0.0,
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
        write_trace_csv(report, csv_path)
    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the ECS-row reaction-diffusion demo.")
    parser.add_argument("--steps", type=int, default=rd.DEFAULT_STEPS, help="Simulation steps to run.")
    parser.add_argument("--width", type=int, default=rd.DEFAULT_WIDTH, help="Grid width.")
    parser.add_argument("--height", type=int, default=rd.DEFAULT_HEIGHT, help="Grid height.")
    parser.add_argument("--da", type=float, default=rd.DEFAULT_DA, help="Diffusion rate for chemical A.")
    parser.add_argument("--db", type=float, default=rd.DEFAULT_DB, help="Diffusion rate for chemical B.")
    parser.add_argument("--feed", type=float, default=rd.DEFAULT_FEED, help="Feed parameter.")
    parser.add_argument("--kill", type=float, default=rd.DEFAULT_KILL, help="Kill parameter.")
    parser.add_argument("--dt", type=float, default=rd.DEFAULT_DT, help="Timestep.")
    parser.add_argument("--snapshot-every", type=int, default=rd.DEFAULT_SNAPSHOT_EVERY)
    parser.add_argument("--profile-runtime", action="store_true")
    parser.add_argument("--csv", type=str)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def build_config(args):
    return ReactionDiffusionEcsConfig(
        steps=args.steps,
        width=args.width,
        height=args.height,
        da=args.da,
        db=args.db,
        feed=args.feed,
        kill=args.kill,
        dt=args.dt,
        snapshot_every=args.snapshot_every,
    )


if __name__ == "__main__":
    cli_args = parse_args(sys.argv[1:])
    result = run_reaction_diffusion_ecs(
        build_config(cli_args),
        enable_profiling=cli_args.profile_runtime,
        csv_path=cli_args.csv,
    )
    if not cli_args.quiet:
        print(json.dumps(result, sort_keys=True) if cli_args.json else json.dumps(result, indent=2, sort_keys=True))
