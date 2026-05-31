import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

# Allow the demo to be run directly via `python strata/demos/traffic_ring.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata import (
    ENTITY_ROWS,
    Simulation,
    atomic_add,
    buffer,
    component,
    exact,
    f32,
    i32,
    resource,
    system,
    u8,
)
from strata.demos._shared.eval_defaults import DEFAULT_SEED


DEFAULT_STEPS = 8000
DEFAULT_ROAD_LENGTH = 50000
DEFAULT_DENSITY = 0.85
DEFAULT_VMAX = 5
DEFAULT_SLOW_PROB = 0.3
DEFAULT_RENDER_EVERY = 1
DEFAULT_CELL_SIZE = 16
DEFAULT_CANVAS_SIZE = 720


@component
class Car:
    pos: i32
    speed: i32
    slot: i32


@component
class RoadCell:
    idx: i32


@component
class TrafficControl:
    idx: i32


@resource
class TrafficParams:
    road_length: i32
    car_count: i32
    vmax: i32
    slow_prob: f32


CAR_SIGNATURE = tuple(sorted((Car,), key=lambda c: c.__name__))
ROAD_CELL_SIGNATURE = tuple(sorted((RoadCell,), key=lambda c: c.__name__))
TRAFFIC_CONTROL_SIGNATURE = tuple(sorted((TrafficControl,), key=lambda c: c.__name__))

TrafficCurOcc = buffer("traffic_cur_occ", u8)
TrafficNxtOcc = buffer("traffic_nxt_occ", u8)
TrafficRand = buffer("traffic_rand", f32, ndim=2)
TrafficStep = buffer("traffic_step", i32)
TrafficSpeedSum = buffer("traffic_speed_sum", f32)
TrafficTraceMeanSpeed = buffer("traffic_trace_mean_speed", f32)
TrafficTraceFlow = buffer("traffic_trace_flow", f32)

@dataclass
class TrafficRingConfig:
    steps: int = DEFAULT_STEPS
    road_length: int = DEFAULT_ROAD_LENGTH
    car_count: int = 0
    density: float = DEFAULT_DENSITY
    vmax: int = DEFAULT_VMAX
    slow_prob: float = DEFAULT_SLOW_PROB
    seed: int = DEFAULT_SEED
    paging_enabled: bool = True
    paging_automatic: bool = True
    paging_device_budget_bytes: int = 0
    paging_pin_host: bool = True
    paging_headroom_bytes: int = 8 * 1024 * 1024
    paging_chunk_rows: int = 262144


def _effective_car_count(config):
    if int(config.car_count) > 0:
        return int(config.car_count)
    derived = int(round(float(config.density) * int(config.road_length)))
    return max(1, derived)


def _validate_config(config):
    if int(config.steps) < 0:
        raise ValueError("steps must be non-negative")
    if int(config.road_length) <= 1:
        raise ValueError("road_length must be greater than 1")
    if int(config.vmax) <= 0:
        raise ValueError("vmax must be positive")
    if not (0.0 <= float(config.slow_prob) <= 1.0):
        raise ValueError("slow_prob must be within [0, 1]")
    if float(config.density) < 0.0 or float(config.density) > 1.0:
        raise ValueError("density must be within [0, 1]")
    car_count = _effective_car_count(config)
    if car_count <= 0:
        raise ValueError("car_count must be positive")
    if car_count > int(config.road_length):
        raise ValueError("car_count must be <= road_length")
    if int(config.paging_device_budget_bytes) < 0:
        raise ValueError("paging_device_budget_bytes must be non-negative")
    if int(config.paging_headroom_bytes) < 0:
        raise ValueError("paging_headroom_bytes must be non-negative")
    if int(config.paging_chunk_rows) <= 0:
        raise ValueError("paging_chunk_rows must be positive")


def _initial_car_batch(config):
    rng = np.random.default_rng(int(config.seed))
    road_length = int(config.road_length)
    car_count = _effective_car_count(config)
    positions = np.sort(rng.choice(road_length, size=car_count, replace=False).astype(np.int32))
    for slot, pos in enumerate(positions):
        yield (Car(pos=np.int32(pos), speed=np.int32(0), slot=np.int32(slot)),)


def _road_cell_batches(config):
    for idx in range(int(config.road_length)):
        yield (RoadCell(idx=np.int32(idx)),)


def _traffic_control_batches():
    yield (TrafficControl(idx=np.int32(0)),)


def _random_slowdown_matrix(config):
    car_count = _effective_car_count(config)
    if int(config.steps) <= 0:
        return np.zeros((0, car_count), dtype=np.float32)
    rng = np.random.default_rng(int(config.seed) + 17)
    return rng.random((int(config.steps), car_count), dtype=np.float32)


@system(group="prepare", domain=ENTITY_ROWS, query=exact(TrafficControl))
def begin_step(_control: TrafficControl, step: TrafficStep, speed_sum: TrafficSpeedSum):
    step[0] += 1
    speed_sum[0] = 0.0


@system(group="prepare", domain=ENTITY_ROWS, query=exact(RoadCell))
def clear_current_occupancy(cell: RoadCell, cur_occ: TrafficCurOcc):
    cur_occ[cell.idx] = 0


@system(group="prepare", domain=ENTITY_ROWS, query=exact(RoadCell))
def clear_next_occupancy(cell: RoadCell, nxt_occ: TrafficNxtOcc):
    nxt_occ[cell.idx] = 0


@system(group="mark", domain=ENTITY_ROWS, query=exact(Car))
def mark_current_occupancy(car: Car, cur_occ: TrafficCurOcc):
    cur_occ[car.pos] = 1


@system(group="update", domain=ENTITY_ROWS, query=exact(Car))
def nagel_schreckenberg_step(
    car: Car,
    params: TrafficParams,
    cur_occ: TrafficCurOcc,
    nxt_occ: TrafficNxtOcc,
    rand: TrafficRand,
    step: TrafficStep,
    speed_sum: TrafficSpeedSum,
):
    speed = car.speed
    if speed < params.vmax:
        speed += 1

    gap = speed
    for d in range(1, params.vmax + 1):
        if d > speed:
            break
        ahead = (car.pos + d) % params.road_length
        if cur_occ[ahead] != 0:
            gap = d - 1
            break

    if speed > gap:
        speed = gap

    if speed > 0:
        frame_idx = step[0] - 1
        if rand[frame_idx, car.slot] < params.slow_prob:
            speed -= 1

    car.pos = (car.pos + speed) % params.road_length
    car.speed = speed
    nxt_occ[car.pos] = 1
    atomic_add(speed_sum, 0, float(speed))


@system(group="trace", domain=ENTITY_ROWS, query=exact(TrafficControl))
def record_traces(
    _control: TrafficControl,
    step: TrafficStep,
    params: TrafficParams,
    speed_sum: TrafficSpeedSum,
    trace_mean_speed: TrafficTraceMeanSpeed,
    trace_flow: TrafficTraceFlow,
):
    idx = step[0] - 1
    if idx < 0:
        return
    if idx >= len(trace_mean_speed):
        return
    trace_mean_speed[idx] = speed_sum[0] / float(params.car_count)
    trace_flow[idx] = speed_sum[0] / float(params.road_length)


def create_traffic_ring_executable(config, *, enable_profiling=False):
    _validate_config(config)
    car_count = _effective_car_count(config)

    sim = Simulation("traffic_ring_nasch")
    sim.register(Car, RoadCell, TrafficControl, TrafficParams)
    sim.add_system(begin_step)
    sim.add_system(clear_current_occupancy)
    sim.add_system(clear_next_occupancy)
    sim.add_system(mark_current_occupancy)
    sim.add_system(nagel_schreckenberg_step)
    sim.add_system(record_traces)

    world = sim.world()
    world.declare_archetype(CAR_SIGNATURE, capacity=car_count)
    world.declare_archetype(ROAD_CELL_SIGNATURE, capacity=int(config.road_length))
    world.declare_archetype(TRAFFIC_CONTROL_SIGNATURE, capacity=1)
    world.configure_paging(
        enabled=bool(config.paging_enabled),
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
    world.set_resource(
        TrafficParams(
            road_length=np.int32(config.road_length),
            car_count=np.int32(car_count),
            vmax=np.int32(config.vmax),
            slow_prob=np.float32(config.slow_prob),
        )
    )
    world.create_buffer("traffic_cur_occ", np.zeros((int(config.road_length),), dtype=np.uint8))
    world.create_buffer("traffic_nxt_occ", np.zeros((int(config.road_length),), dtype=np.uint8))
    world.create_buffer("traffic_rand", _random_slowdown_matrix(config))
    world.create_buffer("traffic_step", np.array([0], dtype=np.int32))
    world.create_buffer("traffic_speed_sum", np.array([0.0], dtype=np.float32))
    world.create_buffer("traffic_trace_mean_speed", np.zeros((int(config.steps),), dtype=np.float32))
    world.create_buffer("traffic_trace_flow", np.zeros((int(config.steps),), dtype=np.float32))
    world.spawn_many(_initial_car_batch(config))
    world.spawn_many(_road_cell_batches(config))
    world.spawn_many(_traffic_control_batches())

    exe = sim.compile()
    exe.enable_profiling(enable_profiling)
    return {
        "exe": exe,
        "config": config,
        "car_count": car_count,
    }


def _ordered_positions_and_speeds(columns):
    positions = columns["Car.pos"].astype(np.int32)
    speeds = columns["Car.speed"].astype(np.int32)
    slots = columns["Car.slot"].astype(np.int32)
    order = np.argsort(slots)
    return positions[order], speeds[order]


def _build_summary(positions, speeds, config, *, step=None, trace_mean_speed=None, trace_flow=None):
    positions = np.asarray(positions, dtype=np.int32)
    speeds = np.asarray(speeds, dtype=np.int32)

    ring = np.zeros((int(config.road_length),), dtype=np.uint8)
    for pos in positions.tolist():
        ring[int(pos)] = 1

    mean_speed = float(speeds.mean()) if len(speeds) else 0.0
    flow = float(speeds.sum()) / float(config.road_length)
    summary = {
        "config": asdict(config),
        "car_count": int(_effective_car_count(config)),
        "occupied_cells": int(ring.sum()),
        "density": float(_effective_car_count(config) / float(config.road_length)),
        "mean_speed": mean_speed,
        "flow": flow,
        "positions_by_slot": positions.tolist(),
        "speeds_by_slot": speeds.tolist(),
        "ring_cells": ring.tolist(),
        "ring_text": "".join(">" if cell else "." for cell in ring.tolist()),
    }
    if step is not None:
        summary["step"] = int(step)
    if trace_mean_speed is not None:
        summary["trace_mean_speed"] = np.asarray(trace_mean_speed, dtype=np.float32).tolist()
        summary["final_mean_speed"] = float(trace_mean_speed[-1]) if len(trace_mean_speed) else mean_speed
    else:
        summary["final_mean_speed"] = mean_speed
    if trace_flow is not None:
        summary["trace_flow"] = np.asarray(trace_flow, dtype=np.float32).tolist()
        summary["final_flow"] = float(trace_flow[-1]) if len(trace_flow) else flow
    else:
        summary["final_flow"] = flow
    return summary


def read_traffic_snapshot(exe):
    return exe.snapshot(archetypes=[CAR_SIGNATURE], resources=True)


def read_traffic_snapshot_cpu(exe):
    arch = exe.world.archetypes[CAR_SIGNATURE]
    live_count = int(arch.size)
    return {
        "archetypes": {
            CAR_SIGNATURE: {
                "entity_ids": arch.entity_ids_cpu[:live_count],
                "columns": {key: values[:live_count] for key, values in arch.columns_cpu.items()},
            }
        },
        "resources": {},
    }


def summarize_snapshot(snapshot, config, *, step=None):
    car_arch = snapshot["archetypes"][CAR_SIGNATURE]
    positions, speeds = _ordered_positions_and_speeds(car_arch["columns"])
    return _build_summary(positions, speeds, config, step=step)


def summarize_result(out, config):
    car_arch = out["archetypes"][CAR_SIGNATURE]
    positions, speeds = _ordered_positions_and_speeds(car_arch["columns"])
    trace_mean_speed = out["buffers"]["traffic_trace_mean_speed"][: int(config.steps)]
    trace_flow = out["buffers"]["traffic_trace_flow"][: int(config.steps)]
    return _build_summary(
        positions,
        speeds,
        config,
        step=int(config.steps),
        trace_mean_speed=trace_mean_speed,
        trace_flow=trace_flow,
    )


class TrafficRingRenderer:
    def __init__(self, config, *, cell_size=DEFAULT_CELL_SIZE):
        import tkinter as tk

        self.closed = False
        self.config = config
        self.cell_size = int(cell_size)
        self.canvas_size = DEFAULT_CANVAS_SIZE
        self.center = self.canvas_size / 2.0
        self.ring_radius = (self.canvas_size * 0.5) - max(60.0, float(self.cell_size) * 2.5)
        self.car_radius = max(2.0, float(self.cell_size) * 0.35)

        self.root = tk.Tk()
        self.root.title("Traffic Ring NaSch")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(
            self.root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="#101418",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.status_var = tk.StringVar(value="Starting traffic simulation...")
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

    def _cell_center(self, cell_idx):
        theta = ((2.0 * np.pi * float(cell_idx)) / float(self.config.road_length)) - (0.5 * np.pi)
        x = self.center + (self.ring_radius * np.cos(theta))
        y = self.center + (self.ring_radius * np.sin(theta))
        return x, y

    def _draw_static(self):
        lane_radius = self.ring_radius
        self.canvas.create_oval(
            self.center - lane_radius,
            self.center - lane_radius,
            self.center + lane_radius,
            self.center + lane_radius,
            outline="#506070",
            width=max(2, self.cell_size // 5),
            tags=("static",),
        )
        self.canvas.create_oval(
            self.center - (lane_radius - self.car_radius * 1.8),
            self.center - (lane_radius - self.car_radius * 1.8),
            self.center + (lane_radius - self.car_radius * 1.8),
            self.center + (lane_radius - self.car_radius * 1.8),
            outline="#28313b",
            width=1,
            tags=("static",),
        )
        tick_count = int(self.config.road_length)
        if tick_count <= 256:
            for cell_idx in range(tick_count):
                x, y = self._cell_center(cell_idx)
                dx = x - self.center
                dy = y - self.center
                norm = max((dx * dx + dy * dy) ** 0.5, 1.0)
                ux = dx / norm
                uy = dy / norm
                inner = self.ring_radius - (self.car_radius * 1.2)
                outer = self.ring_radius + (self.car_radius * 1.2)
                self.canvas.create_line(
                    self.center + (inner * ux),
                    self.center + (inner * uy),
                    self.center + (outer * ux),
                    self.center + (outer * uy),
                    fill="#2e3946",
                    width=1,
                    tags=("static",),
                )

    def _speed_color(self, speed):
        vmax = max(int(self.config.vmax), 1)
        t = max(0.0, min(1.0, float(speed) / float(vmax)))
        r = int(70 + 185 * t)
        g = int(200 - 120 * t)
        b = int(255 - 180 * t)
        return f"#{r:02x}{g:02x}{b:02x}"

    def draw(self, summary):
        if self.closed:
            return False

        self.canvas.delete("dynamic")
        for pos, speed in zip(summary["positions_by_slot"], summary["speeds_by_slot"]):
            cx, cy = self._cell_center(pos)
            self.canvas.create_oval(
                cx - self.car_radius,
                cy - self.car_radius,
                cx + self.car_radius,
                cy + self.car_radius,
                fill=self._speed_color(speed),
                outline="",
                tags=("dynamic",),
            )

        step = summary.get("step", 0)
        self.status_var.set(
            f"step={step}  cars={summary['car_count']}  density={summary['density']:.3f}  "
            f"mean_speed={summary['mean_speed']:.3f}  flow={summary['flow']:.3f}"
        )
        self.root.update_idletasks()
        self.root.update()
        return not self.closed


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run a Nagel-Schreckenberg traffic ring demo on ECS entity rows.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Simulation steps to run.")
    parser.add_argument("--road-length", type=int, default=DEFAULT_ROAD_LENGTH, help="Number of cells on the ring road.")
    parser.add_argument(
        "--car-count",
        type=int,
        default=0,
        help="Optional explicit car count. When omitted, density determines the number of cars.",
    )
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY, help="Initial car density when car-count is not set.")
    parser.add_argument("--vmax", type=int, default=DEFAULT_VMAX, help="Maximum integer vehicle speed in cells per step.")
    parser.add_argument("--slow-prob", type=float, default=DEFAULT_SLOW_PROB, help="Random slowdown probability in [0, 1].")
    parser.add_argument("--render", action="store_true", help="Show an optional Tkinter renderer.")
    parser.add_argument("--render-every", type=int, default=DEFAULT_RENDER_EVERY, help="Draw every N simulation steps.")
    parser.add_argument("--cell-size", type=int, default=DEFAULT_CELL_SIZE, help="Renderer cell size in pixels.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay after each rendered frame.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    from strata.demos._shared.cli import add_quiet_argument

    add_quiet_argument(parser)
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    config = TrafficRingConfig(
        steps=args.steps,
        road_length=args.road_length,
        car_count=args.car_count,
        density=args.density,
        vmax=args.vmax,
        slow_prob=args.slow_prob,
    )
    bundle = create_traffic_ring_executable(config, enable_profiling=args.profile_runtime)
    exe = bundle["exe"]
    renderer = None
    if args.render:
        try:
            renderer = TrafficRingRenderer(config, cell_size=args.cell_size)
        except Exception as exc:
            print(f"Could not start renderer: {exc}")
            renderer = None

    if renderer is None:
        exe.run(config.steps)
    else:
        steps = 0
        while steps < config.steps:
            exe.step(1)
            steps += 1
            if steps % max(1, args.render_every) != 0:
                continue
            snapshot = read_traffic_snapshot(exe)
            summary = summarize_snapshot(snapshot, config, step=steps)
            if not renderer.draw(summary):
                break
            if args.sleep > 0.0:
                time.sleep(args.sleep)

    out = exe.download()
    report = summarize_result(out, config)
    if args.profile_runtime:
        report["runtime_profile"] = exe.get_profile()
    if renderer is not None and not renderer.closed:
        renderer.draw(report)
    from strata.demos._shared.cli import emit_report

    emit_report(report, args=args)
    if renderer is not None and not renderer.closed:
        renderer.root.mainloop()


if __name__ == "__main__":
    main(sys.argv[1:])
