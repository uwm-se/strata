import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Allow the demo to be run directly via `python strata/demos/reaction_diffusion.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata import ENTITY_ROWS, Simulation, buffer, component, exact, f32, i32, system
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared import trace_csv as trace
from strata.demos._shared.eval_defaults import EVAL_SEED_SIZE

RD_KERNEL_STAGES = ("update", "commit")
RD_DEMO_COLUMNS = ("mean_a", "mean_b", "max_b", "std_b")


DEFAULT_STEPS = 8000
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_DA = 1.0
DEFAULT_DB = 0.5
DEFAULT_FEED = 0.055
DEFAULT_KILL = 0.062
DEFAULT_DT = 0.016
DEFAULT_SEED_SIZE = EVAL_SEED_SIZE
DEFAULT_RENDER_EVERY = 1
DEFAULT_SNAPSHOT_EVERY = 0
DEFAULT_RENDER_SCALE = 2


RdA = buffer("rd_a", f32)
RdB = buffer("rd_b", f32)
RdANext = buffer("rd_a_next", f32)
RdBNext = buffer("rd_b_next", f32)
RdParamsI = buffer("rd_params_i", i32)
RdParamsF = buffer("rd_params_f", f32)


@component
class RDCell:
    idx: i32


CELL_SIGNATURE = tuple(sorted((RDCell,), key=lambda c: c.__name__))


@dataclass
class ReactionDiffusionConfig:
    steps: int = DEFAULT_STEPS
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    da: float = DEFAULT_DA
    db: float = DEFAULT_DB
    feed: float = DEFAULT_FEED
    kill: float = DEFAULT_KILL
    dt: float = DEFAULT_DT
    seed_size: int = DEFAULT_SEED_SIZE
    render_every: int = DEFAULT_RENDER_EVERY
    snapshot_every: int = DEFAULT_SNAPSHOT_EVERY
    render_scale: int = DEFAULT_RENDER_SCALE
    sleep: float = 0.0


@system(group="update", domain=ENTITY_ROWS, query=exact(RDCell))
def reaction_diffusion_step(cell: RDCell, a: RdA, b: RdB, a_next: RdANext, b_next: RdBNext, params_i: RdParamsI, params_f: RdParamsF):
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
def commit_step(cell: RDCell, a: RdA, b: RdB, a_next: RdANext, b_next: RdBNext):
    idx = cell.idx
    a[idx] = a_next[idx]
    b[idx] = b_next[idx]


def _validate_config(config):
    if int(config.steps) < 0:
        raise ValueError("steps must be non-negative")
    if int(config.width) <= 1 or int(config.height) <= 1:
        raise ValueError("width and height must be greater than 1")
    if float(config.da) < 0.0 or float(config.db) < 0.0:
        raise ValueError("diffusion coefficients must be non-negative")
    if float(config.dt) <= 0.0:
        raise ValueError("dt must be positive")
    if int(config.seed_size) <= 0:
        raise ValueError("seed_size must be positive")
    if int(config.seed_size) > int(min(config.width, config.height)):
        raise ValueError("seed_size must fit within the grid")
    if int(config.render_every) <= 0:
        raise ValueError("render_every must be positive")
    if int(config.snapshot_every) < 0:
        raise ValueError("snapshot_every must be non-negative")
    if int(config.render_scale) <= 0:
        raise ValueError("render_scale must be positive")
    if float(config.sleep) < 0.0:
        raise ValueError("sleep must be non-negative")


def _initial_fields(config):
    width = int(config.width)
    height = int(config.height)
    seed_size = int(config.seed_size)
    a = np.full((height, width), 1.0, dtype=np.float32)
    b = np.zeros((height, width), dtype=np.float32)

    x0 = (width - seed_size) // 2
    y0 = (height - seed_size) // 2
    x1 = x0 + seed_size
    y1 = y0 + seed_size
    a[y0:y1, x0:x1] = 0.5
    b[y0:y1, x0:x1] = 0.25
    return a, b


def _cell_batches(config):
    count = int(config.width) * int(config.height)
    for idx in range(count):
        yield (RDCell(idx=np.int32(idx)),)


def create_reaction_diffusion_executable(config, *, enable_profiling=False):
    _validate_config(config)

    sim = Simulation("reaction_diffusion")
    sim.register(RDCell)
    sim.add_system(reaction_diffusion_step)
    sim.add_system(commit_step)

    world = sim.world()
    cell_count = int(config.width) * int(config.height)
    world.declare_archetype(CELL_SIGNATURE, capacity=cell_count)
    a, b = _initial_fields(config)
    world.create_buffer("rd_a", a.ravel().copy())
    world.create_buffer("rd_b", b.ravel().copy())
    world.create_buffer("rd_a_next", np.zeros((cell_count,), dtype=np.float32))
    world.create_buffer("rd_b_next", np.zeros((cell_count,), dtype=np.float32))
    world.create_buffer("rd_params_i", np.array([int(config.width), int(config.height)], dtype=np.int32))
    world.create_buffer(
        "rd_params_f",
        np.array([float(config.da), float(config.db), float(config.feed), float(config.kill), float(config.dt)], dtype=np.float32),
    )
    world.spawn_many(_cell_batches(config))

    exe = sim.compile()
    exe.enable_profiling(enable_profiling)
    return {"exe": exe, "config": config}


def read_reaction_diffusion_snapshot(exe):
    return exe.snapshot(buffers=["rd_a", "rd_b"])


def read_reaction_diffusion_snapshot_cpu(exe):
    return {
        "buffers": {
            "rd_a": exe.world.buffers_cpu["rd_a"],
            "rd_b": exe.world.buffers_cpu["rd_b"],
        }
    }


def summarize_snapshot(snapshot, config):
    width = int(config.width)
    height = int(config.height)
    a = snapshot["buffers"]["rd_a"].reshape(height, width)
    b = snapshot["buffers"]["rd_b"].reshape(height, width)
    return {
        "a": a,
        "b": b,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "max_b": float(b.max()),
        "std_b": float(b.std()),
    }


def write_trace_csv(result, csv_path):
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=RD_KERNEL_STAGES,
        demo_columns=RD_DEMO_COLUMNS,
    )


class ReactionDiffusionRenderer:
    def __init__(self, config):
        import tkinter as tk

        self.closed = False
        self.config = config
        self.scale = int(config.render_scale)
        self.root = tk.Tk()
        self.root.title("Reaction Diffusion")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(
            self.root,
            width=int(config.width) * self.scale,
            height=int(config.height) * self.scale,
            bg="#101418",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.status_var = tk.StringVar(value="Starting reaction diffusion...")
        self.status = tk.Label(self.root, textvariable=self.status_var, anchor="w")
        self.status.pack(fill="x")
        self.photo = None
        self.image_item = self.canvas.create_image(0, 0, anchor="nw", image=None)
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.destroy()

    def _photo_from_b(self, b_field):
        import tkinter as tk

        b_norm = np.clip(b_field, 0.0, 1.0)
        rgb = np.empty((b_norm.shape[0], b_norm.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(20 + (b_norm * 235.0), 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(30 + (b_norm * 180.0), 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(80 + (b_norm * 175.0), 0, 255).astype(np.uint8)
        ppm = f"P6\n{b_norm.shape[1]} {b_norm.shape[0]}\n255\n".encode("ascii") + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm, format="PPM")
        if self.scale > 1:
            photo = photo.zoom(self.scale, self.scale)
        return photo

    def draw(self, step, summary):
        if self.closed:
            return False

        self.photo = self._photo_from_b(summary["b"])
        self.canvas.itemconfig(self.image_item, image=self.photo)
        self.status_var.set(
            f"step={step}  mean_a={summary['mean_a']:.4f}  mean_b={summary['mean_b']:.4f}  "
            f"max_b={summary['max_b']:.4f}  std_b={summary['std_b']:.4f}"
        )
        self.root.update_idletasks()
        self.root.update()
        return not self.closed


def run_reaction_diffusion(config, *, render=False, enable_profiling=False, csv_path=None, force_host_roundtrip=False):
    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    sim_step_seconds = float(config.dt)
    bundle = create_reaction_diffusion_executable(config, enable_profiling=bool(enable_profiling))
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    renderer = ReactionDiffusionRenderer(config) if render else None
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

        if observe_every > 0 and step % observe_every == 0:
            if force_host_roundtrip:
                snapshot = read_reaction_diffusion_snapshot_cpu(exe)
            else:
                snapshot_start = time.perf_counter()
                snapshot = read_reaction_diffusion_snapshot(exe)
                host_materialization_s = time.perf_counter() - snapshot_start
                periodic_snapshot_s += host_materialization_s
                snapshot_count += 1
            summary = summarize_snapshot(snapshot, config)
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
                    RD_KERNEL_STAGES,
                    enable_profiling=bool(enable_profiling),
                )
                trace.append_trace_row(
                    per_frame_metrics,
                    frame=step,
                    sim_step_seconds=sim_step_seconds,
                    wall_step_s=step_elapsed,
                    cumulative_wall_time_s=cumulative_wall_time_s,
                    stage_names=RD_KERNEL_STAGES,
                    demo_fields={
                        "mean_a": float(summary["mean_a"]),
                        "mean_b": float(summary["mean_b"]),
                        "max_b": float(summary["max_b"]),
                        "std_b": float(summary["std_b"]),
                    },
                    host_materialization_s=host_materialization_s,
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
    if force_host_roundtrip:
        final_snapshot = read_reaction_diffusion_snapshot_cpu(exe)
        final_snapshot_s = 0.0
    else:
        final_snapshot_start = time.perf_counter()
        final_snapshot = read_reaction_diffusion_snapshot(exe)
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
        write_trace_csv(report, csv_path)

    if renderer is not None and not renderer.closed:
        renderer.draw(reported_steps, final_summary)
        renderer.root.mainloop()

    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the reaction-diffusion demo.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Simulation steps to run.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Grid width.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Grid height.")
    parser.add_argument("--da", type=float, default=DEFAULT_DA, help="Diffusion rate for chemical A.")
    parser.add_argument("--db", type=float, default=DEFAULT_DB, help="Diffusion rate for chemical B.")
    parser.add_argument("--feed", type=float, default=DEFAULT_FEED, help="Feed rate.")
    parser.add_argument("--kill", type=float, default=DEFAULT_KILL, help="Kill rate.")
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="Simulation timestep.")
    parser.add_argument("--render", action="store_true", help="Show an optional Tkinter renderer.")
    parser.add_argument("--render-every", type=int, default=DEFAULT_RENDER_EVERY, help="Draw every N steps when rendering.")
    parser.add_argument("--snapshot-every", type=int, default=DEFAULT_SNAPSHOT_EVERY, help="Capture a snapshot every N steps in headless mode.")
    parser.add_argument("--render-scale", type=int, default=DEFAULT_RENDER_SCALE, help="Integer scale factor for the rendered image.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay after each rendered frame.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument("--csv", type=str, help="Write per-step benchmarking metrics to a CSV file.")
    parser.add_argument("--json", action="store_true", help="Print metrics as compact JSON.")
    from strata.demos._shared.cli import add_quiet_argument

    add_quiet_argument(parser)
    return parser.parse_args(argv)


def build_config(args):
    return ReactionDiffusionConfig(
        steps=args.steps,
        width=args.width,
        height=args.height,
        da=args.da,
        db=args.db,
        feed=args.feed,
        kill=args.kill,
        dt=args.dt,
        render_every=args.render_every,
        snapshot_every=args.snapshot_every,
        render_scale=args.render_scale,
        sleep=args.sleep,
    )


if __name__ == "__main__":
    cli_args = parse_args(sys.argv[1:])
    config = build_config(cli_args)
    result = run_reaction_diffusion(
        config,
        render=cli_args.render,
        enable_profiling=cli_args.profile_runtime,
        csv_path=cli_args.csv,
    )
    from strata.demos._shared.cli import emit_report

    emit_report(result, args=cli_args)
