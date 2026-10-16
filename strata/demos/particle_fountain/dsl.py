import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

# Allow the demo to be run directly via `python strata/demos/particle_fountain/dsl.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata import ENTITY_ROWS, Simulation, component, destroy_entity, exact, f32, i32, resource, spawn_entity, system
from strata.backends import gpu_ops
from strata.demos._shared.cli import add_quiet_argument, emit_report
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.eval_defaults import DEFAULT_SEED, GPU_STRUCTURAL_ALLOCATION
from strata.demos._shared import trace_csv as trace


PF_KERNEL_STAGES = ("emit", "simulate", "structural_apply")
PF_DEMO_COLUMNS = (
    "active_count",
    "fill_ratio",
    "spawned_total",
    "particle_table_initial_capacity",
    "particle_table_capacity",
    "particle_table_max_capacity",
    "storage_growth_used",
    "mean_height",
    "max_height",
    "mean_speed",
    "max_speed",
)


DEFAULT_STEPS = 8000
DEFAULT_PARTICLE_COUNT = 300000
DEFAULT_EMITTER_COUNT = 1024
DEFAULT_DT = 0.016
DEFAULT_GRAVITY = -9.80
DEFAULT_EMITTER_X = 0.0
DEFAULT_EMITTER_Y = 2.0
DEFAULT_FLOOR_Y = 0.0
DEFAULT_VIEW_WIDTH = 40.0
DEFAULT_VIEW_HEIGHT = 32.0
DEFAULT_RENDER_WIDTH = 960
DEFAULT_RENDER_HEIGHT = 720
DEFAULT_RENDER_EVERY = 1
DEFAULT_SNAPSHOT_EVERY = 0
DEFAULT_MAX_RENDER_PARTICLES = 5000
@component
class Position:
    x: f32
    y: f32


@component
class Velocity:
    x: f32
    y: f32


@component
class ParticleLife:
    age: f32
    lifetime: f32


@component
class ParticleStyle:
    radius: f32
    hue: f32


@component
class Emitter:
    cooldown: f32
    interval: f32
    vx: f32
    vy: f32
    vx_step: f32
    lifetime: f32
    radius: f32
    hue: f32
    spawned_count: i32


@resource
class FountainParams:
    dt: f32
    gravity: f32
    emitter_x: f32
    emitter_y: f32
    floor_y: f32
    velocity_x_min: f32
    velocity_x_max: f32


PARTICLE_SIGNATURE = tuple(sorted((Position, Velocity, ParticleLife, ParticleStyle), key=lambda c: c.__name__))
EMITTER_SIGNATURE = tuple(sorted((Emitter,), key=lambda c: c.__name__))


@dataclass
class ParticleFountainConfig:
    steps: int = DEFAULT_STEPS
    particle_count: int = DEFAULT_PARTICLE_COUNT
    emitter_count: int = DEFAULT_EMITTER_COUNT
    command_capacity: int = 0
    dt: float = DEFAULT_DT
    emitter_interval: float = DEFAULT_DT
    gravity: float = DEFAULT_GRAVITY
    emitter_x: float = DEFAULT_EMITTER_X
    emitter_y: float = DEFAULT_EMITTER_Y
    floor_y: float = DEFAULT_FLOOR_Y
    view_width: float = DEFAULT_VIEW_WIDTH
    view_height: float = DEFAULT_VIEW_HEIGHT
    velocity_x_min: float = -6.0
    velocity_x_max: float = 6.0
    velocity_y_min: float = 18.0
    velocity_y_max: float = 34.0
    lifetime_min: float = 1.6
    lifetime_max: float = 3.2
    delay_window: float = 1.0
    radius_min: float = 1.5
    radius_max: float = 3.2
    render_width: int = DEFAULT_RENDER_WIDTH
    render_height: int = DEFAULT_RENDER_HEIGHT
    render_every: int = DEFAULT_RENDER_EVERY
    snapshot_every: int = DEFAULT_SNAPSHOT_EVERY
    max_render_particles: int = DEFAULT_MAX_RENDER_PARTICLES
    sleep: float = 0.0
    seed: int = DEFAULT_SEED
    storage_grow_enabled: bool = False
    storage_growth_factor: float = 2.0
    particle_max_capacity: int = 0
    jit_backend: str = "nvrtc"
    gpu_backend: str = "cupy"
    cuda_dialect: str = "cpp"
    paging_enabled: bool = False
    paging_automatic: bool = True
    paging_device_budget_bytes: int = 0
    paging_pin_host: bool = True
    paging_headroom_bytes: int = 8 * 1024 * 1024
    paging_chunk_rows: int = 262144
    compaction_every_n_steps: int = 0
    compaction_if_holes: bool = False


@system(group="emit", domain=ENTITY_ROWS, query=exact(Emitter))
def emit_particles(emitter: Emitter, params: FountainParams):
    emitter.cooldown += params.dt
    if emitter.cooldown >= emitter.interval:
        emitter.cooldown -= emitter.interval
        spawn_entity(
            Position(x=params.emitter_x, y=params.emitter_y),
            Velocity(x=emitter.vx, y=emitter.vy),
            ParticleLife(age=0.0, lifetime=emitter.lifetime),
            ParticleStyle(radius=emitter.radius, hue=emitter.hue),
        )
        emitter.spawned_count += 1
        emitter.vx += emitter.vx_step
        if emitter.vx > params.velocity_x_max:
            emitter.vx = params.velocity_x_min
        else:
            if emitter.vx < params.velocity_x_min:
                emitter.vx = params.velocity_x_max


@system(group="simulate", domain=ENTITY_ROWS, query=exact(Position, Velocity, ParticleLife, ParticleStyle))
def simulate_particles(pos: Position, vel: Velocity, life: ParticleLife, _style: ParticleStyle, params: FountainParams):
    vel.y += params.gravity * params.dt
    pos.x += vel.x * params.dt
    pos.y += vel.y * params.dt
    life.age += params.dt
    if life.age >= life.lifetime:
        destroy_entity()
    else:
        if pos.y <= params.floor_y:
            destroy_entity()


def _validate_config(config):
    if config.steps < 0:
        raise ValueError("steps must be non-negative")
    if config.particle_count <= 0:
        raise ValueError("particle_count must be positive")
    if config.emitter_count <= 0:
        raise ValueError("emitter_count must be positive")
    if config.command_capacity < 0:
        raise ValueError("command_capacity must be non-negative")
    if config.dt <= 0.0:
        raise ValueError("dt must be positive")
    if config.emitter_interval <= 0.0:
        raise ValueError("emitter_interval must be positive")
    if config.lifetime_min <= 0.0 or config.lifetime_max <= 0.0:
        raise ValueError("particle lifetimes must be positive")
    if config.lifetime_min > config.lifetime_max:
        raise ValueError("lifetime_min must be <= lifetime_max")
    if config.velocity_x_min > config.velocity_x_max:
        raise ValueError("velocity_x_min must be <= velocity_x_max")
    if config.velocity_y_min > config.velocity_y_max:
        raise ValueError("velocity_y_min must be <= velocity_y_max")
    if config.radius_min <= 0.0 or config.radius_max <= 0.0:
        raise ValueError("particle radii must be positive")
    if config.radius_min > config.radius_max:
        raise ValueError("radius_min must be <= radius_max")
    if config.delay_window < 0.0:
        raise ValueError("delay_window must be non-negative")
    if config.jit_backend not in ("nvrtc", "rawkernel"):
        raise ValueError("jit_backend must be 'nvrtc' or 'rawkernel'")
    if config.gpu_backend not in ("cupy", "cuda"):
        raise ValueError("gpu_backend must be 'cupy' or 'cuda'")
    if config.cuda_dialect not in ("c", "cpp"):
        raise ValueError("cuda_dialect must be 'c' or 'cpp'")
    if config.paging_device_budget_bytes < 0:
        raise ValueError("paging_device_budget_bytes must be non-negative")
    if config.paging_headroom_bytes < 0:
        raise ValueError("paging_headroom_bytes must be non-negative")
    if config.paging_chunk_rows <= 0:
        raise ValueError("paging_chunk_rows must be positive")
    if config.view_width <= 0.0 or config.view_height <= 0.0:
        raise ValueError("view dimensions must be positive")
    if config.render_width <= 0 or config.render_height <= 0:
        raise ValueError("render dimensions must be positive")
    if config.render_every <= 0:
        raise ValueError("render_every must be positive")
    if config.snapshot_every < 0:
        raise ValueError("snapshot_every must be non-negative")
    if config.max_render_particles <= 0:
        raise ValueError("max_render_particles must be positive")
    if config.particle_max_capacity < 0:
        raise ValueError("particle_max_capacity must be non-negative")
    if int(config.compaction_every_n_steps) < 0:
        raise ValueError("compaction_every_n_steps must be non-negative")
    if config.storage_growth_factor < 1.0:
        raise ValueError("storage_growth_factor must be >= 1.0")
    if config.storage_grow_enabled and config.particle_max_capacity > 0:
        if config.particle_max_capacity < config.particle_count:
            raise ValueError("particle_max_capacity must be >= particle_count when storage growth is enabled")


def _effective_particle_max(config) -> int:
    if config.particle_max_capacity > 0:
        return int(config.particle_max_capacity)
    return int(config.particle_count)


def _particle_table_initial_capacity(config) -> int:
    return int(config.particle_count)


def _effective_entity_capacity(config) -> int:
    return _effective_particle_max(config) + int(config.emitter_count)


def _effective_command_capacity(config, *, handwritten_equivalence=False):
    if config.command_capacity > 0:
        return int(config.command_capacity)
    particle_max = _effective_particle_max(config)
    if handwritten_equivalence:
        indexed_floor = int(config.emitter_count) + particle_max
        return max(config.emitter_count * 4, 4096, indexed_floor)
    return max(config.emitter_count * 4, 4096)


def _emitter_batches(config):
    rng = np.random.default_rng(config.seed)
    cooldowns = rng.uniform(0.0, config.delay_window, size=config.emitter_count).astype(np.float32)
    base_vx = rng.uniform(config.velocity_x_min, config.velocity_x_max, size=config.emitter_count).astype(np.float32)
    base_vy = rng.uniform(config.velocity_y_min, config.velocity_y_max, size=config.emitter_count).astype(np.float32)
    lifetimes = rng.uniform(config.lifetime_min, config.lifetime_max, size=config.emitter_count).astype(np.float32)
    radii = rng.uniform(config.radius_min, config.radius_max, size=config.emitter_count).astype(np.float32)
    hues = rng.uniform(0.0, 1.0, size=config.emitter_count).astype(np.float32)
    vx_steps = rng.uniform(-0.25, 0.25, size=config.emitter_count).astype(np.float32)

    for idx in range(config.emitter_count):
        yield (
            Emitter(
                cooldown=cooldowns[idx],
                interval=np.float32(config.emitter_interval),
                vx=base_vx[idx],
                vy=base_vy[idx],
                vx_step=vx_steps[idx],
                lifetime=lifetimes[idx],
                radius=radii[idx],
                hue=hues[idx],
                spawned_count=np.int32(0),
            ),
        )


def create_particle_fountain_executable(
    config,
    *,
    enable_profiling=False,
    handwritten_equivalence=False,
    jit_backend=None,
    gpu_backend=None,
):
    _validate_config(config)
    jit = jit_backend if jit_backend is not None else config.jit_backend
    device_backend = gpu_backend if gpu_backend is not None else config.gpu_backend

    sim = Simulation("particle_fountain")
    sim.register(Position, Velocity, ParticleLife, ParticleStyle, Emitter, FountainParams)
    sim.add_system(emit_particles)
    sim.add_system(simulate_particles)

    world = sim.world()
    particle_initial = _particle_table_initial_capacity(config)
    particle_max = _effective_particle_max(config)
    if config.storage_grow_enabled and particle_max > particle_initial:
        world.declare_archetype(
            PARTICLE_SIGNATURE,
            capacity=particle_initial,
            max_capacity=particle_max,
            growth_enabled=True,
            growth_factor=config.storage_growth_factor,
        )
    else:
        world.declare_archetype(PARTICLE_SIGNATURE, capacity=particle_initial)
    emitter_arch = world.declare_archetype(
        EMITTER_SIGNATURE,
        capacity=config.emitter_count,
        growth_enabled=False,
    )
    world.enable_gpu_archetype_mutation(
        entity_capacity=_effective_entity_capacity(config),
        command_capacity=_effective_command_capacity(config, handwritten_equivalence=handwritten_equivalence),
        allocation=GPU_STRUCTURAL_ALLOCATION,
    )
    if config.storage_grow_enabled:
        world.configure_gpu_storage(
            grow_enabled=True,
            growth_factor=config.storage_growth_factor,
            max_capacity=particle_max,
        )
    world.configure_compaction(
        every_n_steps=int(config.compaction_every_n_steps),
        compact_if_holes=bool(config.compaction_if_holes),
    )
    # Full eager SoA upload by default; benchmark ablations can opt into paging.
    if config.paging_enabled:
        world.configure_paging(
            enabled=True,
            automatic=bool(config.paging_automatic),
            device_budget_bytes=(
                int(config.paging_device_budget_bytes)
                if int(config.paging_device_budget_bytes) > 0
                else None
            ),
            pin_host=bool(config.paging_pin_host),
            headroom_bytes=int(config.paging_headroom_bytes),
            chunk_rows=int(config.paging_chunk_rows),
        )
    else:
        world.configure_paging(enabled=False)
    world.configure_cuda(dialect=config.cuda_dialect)
    if handwritten_equivalence:
        # Match handwritten emit -> simulate -> structural ordering (compare / correctness mode).
        world.configure_handwritten_structural_equivalence(
            spawn_budget_signature=PARTICLE_SIGNATURE,
            emitter_capacity=config.emitter_count,
            emitter_archetype_id=emitter_arch.id,
        )
    world.set_resource(
        FountainParams(
            dt=np.float32(config.dt),
            gravity=np.float32(config.gravity),
            emitter_x=np.float32(config.emitter_x),
            emitter_y=np.float32(config.emitter_y),
            floor_y=np.float32(config.floor_y),
            velocity_x_min=np.float32(config.velocity_x_min),
            velocity_x_max=np.float32(config.velocity_x_max),
        )
    )
    world.spawn_many(_emitter_batches(config))

    exe = sim.compile(backend=device_backend, jit_backend=jit)
    exe.enable_profiling(enable_profiling)
    jit_stats = dict(exe.profile.get("jit", {}))
    jit_stats.update(gpu_ops.get_jit_cache().stats())
    return {
        "exe": exe,
        "config": config,
        "dynamic_memory_plan": exe.compiled_plan.get("dynamic_memory_plan"),
        "gpu_backend": device_backend,
        "jit_backend": jit,
        "jit": jit_stats,
        "compiled_kernels": [
            "emit_particles",
            "simulate_particles",
            "apply_structural",
        ],
    }


def _cheap_fountain_step_summary(exe, *, particle_capacity):
    """GPU-resident counts only (no full particle table download)."""
    particle_arch = exe.world.archetypes[PARTICLE_SIGNATURE]
    emitter_arch = exe.world.archetypes[EMITTER_SIGNATURE]
    if particle_arch.live_count_gpu is not None:
        active_count = int(particle_arch.live_count_gpu.get()[0])
    else:
        active_count = int(particle_arch.size)
    spawned_total = 0
    spawned_gpu = emitter_arch.columns_gpu.get("Emitter.spawned_count")
    if spawned_gpu is not None:
        spawned_total = int(spawned_gpu.get().sum())
    elif "Emitter.spawned_count" in emitter_arch.columns_cpu:
        spawned_total = int(emitter_arch.columns_cpu["Emitter.spawned_count"].sum())
    capacity = int(particle_capacity)
    return {
        "active_count": active_count,
        "spawned_total": spawned_total,
        "fill_ratio": float(active_count / capacity) if capacity > 0 else 0.0,
        "mean_height": "",
        "max_height": "",
        "mean_speed": "",
        "max_speed": "",
    }


def _append_csv_frame_metrics(
    per_frame_metrics,
    *,
    step,
    sim_step_seconds,
    step_elapsed,
    cumulative_wall_time_s,
    host_materialization_s,
    summary,
    profile_before,
    exe,
    particle_table_initial_capacity,
    particle_table_max_capacity,
    enable_profiling=False,
):
    profile_fields, metrics_capture_s, _memory_stats = trace.collect_step_profile_fields(
        exe,
        profile_before,
        PF_KERNEL_STAGES,
        enable_profiling=enable_profiling,
    )
    particle_arch = exe.world.archetypes[PARTICLE_SIGNATURE]
    particle_table_capacity = int(particle_arch.capacity)
    trace.append_trace_row(
        per_frame_metrics,
        frame=step,
        sim_step_seconds=sim_step_seconds,
        wall_step_s=step_elapsed,
        cumulative_wall_time_s=cumulative_wall_time_s,
        stage_names=PF_KERNEL_STAGES,
        demo_fields={
            "active_count": int(summary["active_count"]),
            "fill_ratio": float(summary["fill_ratio"]),
            "spawned_total": int(summary["spawned_total"]),
            "particle_table_initial_capacity": int(particle_table_initial_capacity),
            "particle_table_capacity": particle_table_capacity,
            "particle_table_max_capacity": int(particle_table_max_capacity),
            "storage_growth_used": int(particle_table_capacity) > int(particle_table_initial_capacity),
            "mean_height": summary["mean_height"],
            "max_height": summary["max_height"],
            "mean_speed": summary["mean_speed"],
            "max_speed": summary["max_speed"],
        },
        host_materialization_s=host_materialization_s,
        metrics_capture_s=metrics_capture_s,
        profile_fields=profile_fields,
    )


def read_fountain_snapshot(exe):
    return exe.snapshot(archetypes=[PARTICLE_SIGNATURE, EMITTER_SIGNATURE], resources=True)


def read_fountain_snapshot_cpu(exe):
    particle_arch = exe.world.archetypes[PARTICLE_SIGNATURE]
    emitter_arch = exe.world.archetypes[EMITTER_SIGNATURE]
    particle_count = int(particle_arch.size)
    emitter_count = int(emitter_arch.size)
    return {
        "archetypes": {
            PARTICLE_SIGNATURE: {
                "entity_ids": particle_arch.entity_ids_cpu[:particle_count],
                "columns": {key: values[:particle_count] for key, values in particle_arch.columns_cpu.items()},
            },
            EMITTER_SIGNATURE: {
                "entity_ids": emitter_arch.entity_ids_cpu[:emitter_count],
                "columns": {key: values[:emitter_count] for key, values in emitter_arch.columns_cpu.items()},
            },
        },
        "resources": {
            "FountainParams": asdict(exe.world.resources[FountainParams]) if FountainParams in exe.world.resources else {}
        },
    }


def summarize_snapshot(snapshot, *, particle_capacity):
    particle_arch = snapshot["archetypes"][PARTICLE_SIGNATURE]
    particle_columns = particle_arch["columns"]
    active_count = int(len(particle_arch["entity_ids"]))

    emitter_arch = snapshot["archetypes"][EMITTER_SIGNATURE]
    emitter_columns = emitter_arch["columns"]
    spawned_total = int(emitter_columns["Emitter.spawned_count"].sum()) if len(emitter_arch["entity_ids"]) else 0

    summary = {
        "particle_capacity": int(particle_capacity),
        "active_count": active_count,
        "spawned_total": spawned_total,
        "fill_ratio": float(active_count / particle_capacity) if particle_capacity > 0 else 0.0,
        "mean_height": 0.0,
        "max_height": 0.0,
        "mean_speed": 0.0,
        "max_speed": 0.0,
        "mean_age": 0.0,
        "mean_lifetime": 0.0,
        "mean_x": 0.0,
        "spread_x": 0.0,
        "positions_x": particle_columns["Position.x"],
        "positions_y": particle_columns["Position.y"],
        "velocity_x": particle_columns["Velocity.x"],
        "velocity_y": particle_columns["Velocity.y"],
        "ages": particle_columns["ParticleLife.age"],
        "lifetimes": particle_columns["ParticleLife.lifetime"],
        "radii": particle_columns["ParticleStyle.radius"],
        "hues": particle_columns["ParticleStyle.hue"],
        "params": snapshot["resources"].get("FountainParams", {}),
    }

    if active_count > 0:
        x = summary["positions_x"]
        y = summary["positions_y"]
        vx = summary["velocity_x"]
        vy = summary["velocity_y"]
        age = summary["ages"]
        lifetime = summary["lifetimes"]
        speed = np.sqrt(vx * vx + vy * vy)
        summary["mean_height"] = float(y.mean())
        summary["max_height"] = float(y.max())
        summary["mean_speed"] = float(speed.mean())
        summary["max_speed"] = float(speed.max())
        summary["mean_age"] = float(age.mean())
        summary["mean_lifetime"] = float(lifetime.mean())
        summary["mean_x"] = float(x.mean())
        summary["spread_x"] = float(x.std()) if len(x) > 1 else 0.0

    return summary


def _color_from_hue(hue, age_norm):
    hue = float(hue % 1.0)
    age_norm = max(0.0, min(1.0, float(age_norm)))
    r = int(255 * (0.35 + 0.65 * hue))
    g = int(255 * (0.25 + 0.75 * (1.0 - abs(hue - 0.5) * 2.0)))
    b = int(255 * (0.2 + 0.8 * (1.0 - hue)))
    fade = 0.35 + 0.65 * (1.0 - age_norm)
    return f"#{int(r * fade):02x}{int(g * fade):02x}{int(b * fade):02x}"


class ParticleFountainRenderer:
    def __init__(self, config):
        import tkinter as tk

        self.closed = False
        self.config = config
        self.root = tk.Tk()
        self.root.title("Particle Fountain")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(
            self.root,
            width=config.render_width,
            height=config.render_height,
            bg="#101418",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.status_var = tk.StringVar(value="Starting particle fountain...")
        self.status = tk.Label(self.root, textvariable=self.status_var, anchor="w")
        self.status.pack(fill="x")
        self._draw_static()
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.destroy()

    def _draw_static(self):
        floor_y = self._to_canvas_y(self.config.floor_y)
        emitter_x = self._to_canvas_x(self.config.emitter_x)
        self.canvas.create_line(0, floor_y, self.config.render_width, floor_y, fill="#506070", width=2, tags=("static",))
        self.canvas.create_oval(
            emitter_x - 10,
            floor_y - 10,
            emitter_x + 10,
            floor_y + 10,
            fill="#f4b942",
            outline="",
            tags=("static",),
        )

    def _to_canvas_x(self, x):
        xmin = self.config.emitter_x - (self.config.view_width / 2.0)
        xmax = self.config.emitter_x + (self.config.view_width / 2.0)
        return ((float(x) - xmin) / (xmax - xmin)) * self.config.render_width

    def _to_canvas_y(self, y):
        ymin = self.config.floor_y
        ymax = self.config.floor_y + self.config.view_height
        clamped = min(max(float(y), ymin), ymax)
        return self.config.render_height - (((clamped - ymin) / (ymax - ymin)) * self.config.render_height)

    def draw(self, step, summary):
        if self.closed:
            return False

        self.canvas.delete("dynamic")
        active_indices = np.arange(summary["active_count"], dtype=np.int32)
        if len(active_indices) > self.config.max_render_particles:
            stride = max(1, len(active_indices) // self.config.max_render_particles)
            active_indices = active_indices[::stride]

        pos_x = summary["positions_x"]
        pos_y = summary["positions_y"]
        age = summary["ages"]
        lifetime = summary["lifetimes"]
        radii = summary["radii"]
        hues = summary["hues"]

        for idx in active_indices:
            norm_age = age[idx] / lifetime[idx] if lifetime[idx] > 0.0 else 0.0
            cx = self._to_canvas_x(pos_x[idx])
            cy = self._to_canvas_y(pos_y[idx])
            radius = max(1.0, float(radii[idx]))
            color = _color_from_hue(hues[idx], norm_age)
            self.canvas.create_oval(
                cx - radius,
                cy - radius,
                cx + radius,
                cy + radius,
                fill=color,
                outline="",
                tags=("dynamic",),
            )

        self.status_var.set(
            f"step={step}  active={summary['active_count']}  "
            f"spawned={summary['spawned_total']}  mean_height={summary['mean_height']:.2f}  "
            f"max_height={summary['max_height']:.2f}"
        )
        self.root.update_idletasks()
        self.root.update()
        return not self.closed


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


def write_trace_csv(result, csv_path):
    """Write accumulated per-step rows once at end of run (no per-step disk I/O)."""
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=PF_KERNEL_STAGES,
        demo_columns=PF_DEMO_COLUMNS,
    )


def compare_gpu_backends(
    config,
    *,
    backends=("cupy", "cuda"),
    render=False,
    enable_profiling=False,
    jit_backend=None,
):
    """Run the same fountain config on multiple GPU backends and summarize."""
    runs = {}
    for backend in backends:
        gpu_ops.stabilize_device()
        gpu_ops.set_backend(str(backend))
        cfg = replace(config, gpu_backend=str(backend))
        runs[str(backend)] = run_particle_fountain(
            cfg,
            render=render,
            enable_profiling=enable_profiling,
            jit_backend=jit_backend,
            gpu_backend=str(backend),
        )
    gpu_ops.set_backend("cupy")
    gpu_ops.stabilize_device()

    def _pick(run, key):
        return run.get(key)

    cupy_run = runs.get("cupy")
    cuda_run = runs.get("cuda")
    fps_ratio = None
    if cupy_run and cuda_run:
        cupy_fps = cupy_run.get("simulation_fps")
        cuda_fps = cuda_run.get("simulation_fps")
        if cupy_fps not in (None, 0) and cuda_fps is not None:
            fps_ratio = float(cuda_fps) / float(cupy_fps)

    return {
        "runs": runs,
        "summary": {
            "steps": int(config.steps),
            "particle_count": int(config.particle_count),
            "emitter_count": int(config.emitter_count),
            "cupy_simulation_fps": _pick(cupy_run, "simulation_fps") if cupy_run else None,
            "cuda_simulation_fps": _pick(cuda_run, "simulation_fps") if cuda_run else None,
            "cuda_over_cupy_simulation_fps_ratio": fps_ratio,
            "cupy_gpu_pool_reserved_bytes": (
                (cupy_run or {}).get("memory_after_run", {}).get("gpu_pool_reserved_bytes")
            ),
            "cuda_gpu_pool_reserved_bytes": (
                (cuda_run or {}).get("memory_after_run", {}).get("gpu_pool_reserved_bytes")
            ),
            "cupy_final_active_count": _pick(cupy_run, "final_active_count"),
            "cuda_final_active_count": _pick(cuda_run, "final_active_count"),
            "physics_match": (
                cupy_run is not None
                and cuda_run is not None
                and cupy_run.get("final_active_count") == cuda_run.get("final_active_count")
                and cupy_run.get("final_spawned_total") == cuda_run.get("final_spawned_total")
            ),
        },
    }


def run_particle_fountain(
    config,
    *,
    render=False,
    enable_profiling=False,
    csv_path=None,
    force_host_roundtrip=False,
    handwritten_equivalence=False,
    jit_backend=None,
    gpu_backend=None,
):
    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    sim_step_seconds = float(config.dt)
    bundle = create_particle_fountain_executable(
        config,
        enable_profiling=bool(enable_profiling),
        handwritten_equivalence=handwritten_equivalence,
        jit_backend=jit_backend,
        gpu_backend=gpu_backend,
    )
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    renderer = ParticleFountainRenderer(config) if render else None
    observe_every = config.render_every if render else config.snapshot_every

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
    particle_table_initial_capacity = _particle_table_initial_capacity(config)
    particle_table_max_capacity = _effective_particle_max(config)

    simulation_start = time.perf_counter()
    for step in range(1, config.steps + 1):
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
        particle_capacity = particle_table_max_capacity
        observe_summary = None
        if capture_csv:
            step_summary = _cheap_fountain_step_summary(exe, particle_capacity=particle_capacity)
            if observe_every > 0 and step % observe_every == 0:
                if force_host_roundtrip:
                    snapshot = read_fountain_snapshot_cpu(exe)
                else:
                    snapshot_start = time.perf_counter()
                    snapshot = read_fountain_snapshot(exe)
                    host_materialization_s += time.perf_counter() - snapshot_start
                    periodic_snapshot_s += host_materialization_s
                    snapshot_count += 1
                step_summary = summarize_snapshot(snapshot, particle_capacity=particle_capacity)
                observe_summary = step_summary
            _append_csv_frame_metrics(
                per_frame_metrics,
                step=step,
                sim_step_seconds=sim_step_seconds,
                step_elapsed=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                host_materialization_s=host_materialization_s,
                summary=step_summary,
                profile_before=profile_before,
                exe=exe,
                particle_table_initial_capacity=particle_table_initial_capacity,
                particle_table_max_capacity=particle_table_max_capacity,
                enable_profiling=enable_profiling,
            )
        if observe_every > 0 and step % observe_every == 0:
            if observe_summary is None:
                if force_host_roundtrip:
                    snapshot = read_fountain_snapshot_cpu(exe)
                else:
                    snapshot_start = time.perf_counter()
                    snapshot = read_fountain_snapshot(exe)
                    host_materialization_s = time.perf_counter() - snapshot_start
                    periodic_snapshot_s += host_materialization_s
                    snapshot_count += 1
                observe_summary = summarize_snapshot(snapshot, particle_capacity=particle_capacity)
            _observe(run_summary, step, observe_summary)
            if renderer is not None:
                draw_start = time.perf_counter()
                keep_open = renderer.draw(step, observe_summary)
                periodic_render_s += time.perf_counter() - draw_start
                if config.sleep > 0.0:
                    time.sleep(config.sleep)
                if not keep_open:
                    break
    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()

    if force_host_roundtrip:
        final_snapshot = read_fountain_snapshot_cpu(exe)
        final_snapshot_s = 0.0
    else:
        final_snapshot_start = time.perf_counter()
        final_snapshot = read_fountain_snapshot(exe)
        final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_summary = summarize_snapshot(final_snapshot, particle_capacity=_effective_particle_max(config))
    memory_after_final_snapshot = exe.memory_stats()
    if capture_csv and per_frame_metrics:
        particle_arch = exe.world.archetypes[PARTICLE_SIGNATURE]
        per_frame_metrics[-1].update(
            {
                "active_count": int(final_summary["active_count"]),
                "fill_ratio": float(final_summary["fill_ratio"]),
                "spawned_total": int(final_summary["spawned_total"]),
                "particle_table_capacity": int(particle_arch.capacity),
                "storage_growth_used": int(particle_arch.capacity) > int(particle_table_initial_capacity),
                "mean_height": float(final_summary["mean_height"]),
                "max_height": float(final_summary["max_height"]),
                "mean_speed": float(final_summary["mean_speed"]),
                "max_speed": float(final_summary["max_speed"]),
            }
        )

    full_download_start = time.perf_counter()
    exe.download()
    full_download_s = time.perf_counter() - full_download_start
    memory_after_download = exe.memory_stats()

    profile_snapshot = exe.get_profile()
    reported_steps = int(profile_snapshot["steps"])

    if renderer is not None and not renderer.closed:
        renderer.draw(reported_steps, final_summary)

    profile = profile_snapshot if enable_profiling else None
    stage_time_total_s = sum(profile["stage_time_s"].values()) if profile is not None else None
    total_wall_s = compile_wall_s + simulation_wall_s + final_snapshot_s + full_download_s

    particle_arch = exe.world.archetypes[PARTICLE_SIGNATURE]
    report = {
        **run_summary,
        "storage_grow_enabled": bool(config.storage_grow_enabled),
        "particle_table_initial_capacity": int(_particle_table_initial_capacity(config)),
        "particle_table_max_capacity": int(_effective_particle_max(config)),
        "particle_table_capacity_after_run": int(particle_arch.capacity),
        "storage_growth_used": int(particle_arch.capacity) > int(_particle_table_initial_capacity(config)),
        "dynamic_memory_plan": bundle.get("dynamic_memory_plan"),
        "gpu_backend": bundle.get("gpu_backend"),
        "jit_backend": bundle.get("jit_backend"),
        "jit": bundle.get("jit"),
        "compiled_kernels": bundle.get("compiled_kernels"),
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
        "final_active_count": int(final_summary["active_count"]),
        "final_fill_ratio": float(final_summary["fill_ratio"]),
        "final_mean_height": float(final_summary["mean_height"]),
        "final_max_height": float(final_summary["max_height"]),
        "final_mean_speed": float(final_summary["mean_speed"]),
        "final_max_speed": float(final_summary["max_speed"]),
        "final_spawned_total": int(final_summary["spawned_total"]),
        "runtime_profile": profile,
        "storage_grows": list(profile.get("storage_grows", [])) if profile else [],
        "storage_pressure": list(profile.get("storage_pressure", [])) if profile else [],
        "per_frame_metrics": per_frame_metrics,
    }

    if capture_csv:
        write_trace_csv(report, csv_path)

    if renderer is not None and not renderer.closed:
        renderer.root.mainloop()

    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the particle fountain demo.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Simulation steps to run.")
    parser.add_argument("--particle-count", type=int, default=DEFAULT_PARTICLE_COUNT, help="Maximum live particle capacity.")
    parser.add_argument("--emitter-count", type=int, default=DEFAULT_EMITTER_COUNT, help="Number of emitter entities that spawn particles on the GPU.")
    parser.add_argument("--command-capacity", type=int, default=0, help="Optional GPU structural command capacity override.")
    parser.add_argument(
        "--storage-grow",
        action="store_true",
        help="Enable DynamicMemoryPlanIR table growth (requires --particle-max-capacity > --particle-count).",
    )
    parser.add_argument(
        "--storage-growth-factor",
        type=float,
        default=2.0,
        help="Geometric growth factor when --storage-grow is set.",
    )
    parser.add_argument(
        "--particle-max-capacity",
        type=int,
        default=0,
        help="Upper bound for particle table rows when growing (0 = fixed at --particle-count).",
    )
    parser.add_argument("--dt", type=float, default=DEFAULT_DT, help="Simulation timestep.")
    parser.add_argument("--emitter-interval", type=float, default=DEFAULT_DT, help="Seconds between spawns per emitter.")
    parser.add_argument("--gravity", type=float, default=DEFAULT_GRAVITY, help="Downward acceleration.")
    parser.add_argument("--emitter-x", type=float, default=DEFAULT_EMITTER_X, help="Emitter x position.")
    parser.add_argument("--emitter-y", type=float, default=DEFAULT_EMITTER_Y, help="Emitter y position.")
    parser.add_argument("--floor-y", type=float, default=DEFAULT_FLOOR_Y, help="Floor y position.")
    parser.add_argument("--view-width", type=float, default=DEFAULT_VIEW_WIDTH, help="Render view width in world units.")
    parser.add_argument("--view-height", type=float, default=DEFAULT_VIEW_HEIGHT, help="Render view height in world units.")
    parser.add_argument("--vx-min", type=float, default=-6.0, help="Minimum initial x velocity.")
    parser.add_argument("--vx-max", type=float, default=6.0, help="Maximum initial x velocity.")
    parser.add_argument("--vy-min", type=float, default=18.0, help="Minimum initial y velocity.")
    parser.add_argument("--vy-max", type=float, default=34.0, help="Maximum initial y velocity.")
    parser.add_argument("--lifetime-min", type=float, default=1.6, help="Minimum particle lifetime.")
    parser.add_argument("--lifetime-max", type=float, default=3.2, help="Maximum particle lifetime.")
    parser.add_argument("--delay-window", type=float, default=1.0, help="Initial emitter cooldown staggering window.")
    parser.add_argument("--radius-min", type=float, default=1.5, help="Minimum render radius.")
    parser.add_argument("--radius-max", type=float, default=3.2, help="Maximum render radius.")
    parser.add_argument("--render", action="store_true", help="Show an optional Tkinter renderer.")
    parser.add_argument("--render-width", type=int, default=DEFAULT_RENDER_WIDTH, help="Renderer width in pixels.")
    parser.add_argument("--render-height", type=int, default=DEFAULT_RENDER_HEIGHT, help="Renderer height in pixels.")
    parser.add_argument("--render-every", type=int, default=DEFAULT_RENDER_EVERY, help="Draw every N steps when rendering.")
    parser.add_argument("--snapshot-every", type=int, default=DEFAULT_SNAPSHOT_EVERY, help="Capture a backend-neutral snapshot every N steps in headless mode.")
    parser.add_argument("--max-render-particles", type=int, default=DEFAULT_MAX_RENDER_PARTICLES, help="Maximum particles to draw per frame.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay after each rendered frame.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument(
        "--backend",
        choices=("cupy", "cuda"),
        default="cupy",
        help="GPU runtime: cupy (default) or cuda (cuda-python driver, no CuPy).",
    )
    parser.add_argument(
        "--jit-backend",
        choices=("nvrtc", "rawkernel"),
        default="nvrtc",
        help="CuPy-path JIT only: nvrtc (default) or rawkernel. Ignored when --backend cuda.",
    )
    parser.add_argument(
        "--cuda-dialect",
        choices=("c", "cpp"),
        default="c",
        help="Generated device source dialect: c (CUDA C, default) or cpp (CUDA C++ kernels).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        help="Append per-step metrics in memory and write one CSV file after the run (no per-step console output).",
    )
    parser.add_argument("--json", action="store_true", help="Print metrics as compact JSON.")
    add_quiet_argument(parser)
    parser.add_argument(
        "--compare-backends",
        action="store_true",
        help="Run cupy and cuda backends back-to-back and print a comparison summary.",
    )
    return parser.parse_args(argv)


def build_config(args):
    return ParticleFountainConfig(
        steps=args.steps,
        particle_count=args.particle_count,
        emitter_count=args.emitter_count,
        command_capacity=args.command_capacity,
        dt=args.dt,
        emitter_interval=args.emitter_interval,
        gravity=args.gravity,
        emitter_x=args.emitter_x,
        emitter_y=args.emitter_y,
        floor_y=args.floor_y,
        view_width=args.view_width,
        view_height=args.view_height,
        velocity_x_min=args.vx_min,
        velocity_x_max=args.vx_max,
        velocity_y_min=args.vy_min,
        velocity_y_max=args.vy_max,
        lifetime_min=args.lifetime_min,
        lifetime_max=args.lifetime_max,
        delay_window=args.delay_window,
        radius_min=args.radius_min,
        radius_max=args.radius_max,
        render_width=args.render_width,
        render_height=args.render_height,
        render_every=args.render_every,
        snapshot_every=args.snapshot_every,
        max_render_particles=args.max_render_particles,
        sleep=args.sleep,
        storage_grow_enabled=bool(args.storage_grow),
        storage_growth_factor=float(args.storage_growth_factor),
        particle_max_capacity=int(args.particle_max_capacity),
        jit_backend=str(args.jit_backend),
        gpu_backend=str(args.backend),
        cuda_dialect=str(args.cuda_dialect),
    )


if __name__ == "__main__":
    cli_args = parse_args(sys.argv[1:])
    config = build_config(cli_args)
    if cli_args.compare_backends:
        result = compare_gpu_backends(
            config,
            render=cli_args.render,
            enable_profiling=cli_args.profile_runtime,
            jit_backend=cli_args.jit_backend,
        )
    else:
        result = run_particle_fountain(
            config,
            render=cli_args.render,
            enable_profiling=cli_args.profile_runtime,
            csv_path=cli_args.csv,
            jit_backend=cli_args.jit_backend,
            gpu_backend=cli_args.backend,
        )
    emit_report(result, args=cli_args)
