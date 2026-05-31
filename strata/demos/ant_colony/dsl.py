import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cupy as cp
import numpy as np
from sympy import false

# Allow the demo to be run directly via `python strata/demos/ant_colony.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata import ENTITY_ROWS, Simulation, atomic_add, buffer, component, exact, f32, i32, sin, system
from strata.demos._shared import csv_metrics as csvm
from strata.demos._shared.eval_defaults import DEFAULT_SEED
from strata.demos._shared import trace_csv as trace

AC_KERNEL_STAGES = ("prepare", "ants", "cleanup", "diffuse", "commit")
AC_DEMO_COLUMNS = (
    "collected_food",
    "colony_food_stored",
    "carrying_ants",
    "carrying_food_mass",
    "food_remaining",
    "food_pheromone_mean",
    "food_pheromone_max",
    "home_pheromone_mean",
    "home_pheromone_max",
)
SIM_STEP_SECONDS = 1.0


DEFAULT_STEPS = 8000
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_ANT_COUNT = 50000
DEFAULT_FOOD_AMOUNT = 60000.0
DEFAULT_FOOD_RADIUS = 18
DEFAULT_NEST_RADIUS = 8
DEFAULT_FOOD_DEPOSIT = 0.6
DEFAULT_HOME_DEPOSIT = 0.25
DEFAULT_EVAPORATION = 0.985
DEFAULT_DIFFUSION = 0.12
DEFAULT_PHEROMONE_WEIGHT = 3.0
DEFAULT_TARGET_WEIGHT = 180.0
DEFAULT_FORWARD_BIAS = 1.8
DEFAULT_FOOD_WEIGHT = 12.0
DEFAULT_NOISE_WEIGHT = 0.35
DEFAULT_BOUNDARY_PADDING = 8
DEFAULT_RENDER_SCALE = 3
DEFAULT_RENDER_EVERY = 1
DEFAULT_SNAPSHOT_EVERY = 0


AntPos = buffer("ant_pos", i32, ndim=2)
AntDir = buffer("ant_dir", i32)
AntCarry = buffer("ant_carry", f32)
AntWantFood = buffer("ant_want_food", i32)
AntWantCell = buffer("ant_want_cell", i32)
Food = buffer("food", f32)
FoodRequest = buffer("food_request", f32)
FoodScent = buffer("food_scent", f32)
HomeScent = buffer("home_scent", f32)
FoodPheromone = buffer("food_pheromone", f32)
FoodPheromoneNext = buffer("food_pheromone_next", f32)
HomePheromone = buffer("home_pheromone", f32)
HomePheromoneNext = buffer("home_pheromone_next", f32)
DirDx = buffer("ant_dir_dx", i32)
DirDy = buffer("ant_dir_dy", i32)
AntParamsI = buffer("ant_params_i", i32)
AntParamsF = buffer("ant_params_f", f32)
AntStep = buffer("ant_step", i32)
AntCollected = buffer("ant_collected", f32)


@component
class AntIndex:
    idx: i32


@component
class AntGridCell:
    idx: i32


@component
class AntControl:
    idx: i32


ANT_INDEX_SIGNATURE = tuple(sorted((AntIndex,), key=lambda c: c.__name__))
ANT_GRID_SIGNATURE = tuple(sorted((AntGridCell,), key=lambda c: c.__name__))
ANT_CONTROL_SIGNATURE = tuple(sorted((AntControl,), key=lambda c: c.__name__))


@dataclass
class AntColonyConfig:
    steps: int = DEFAULT_STEPS
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    ant_count: int = DEFAULT_ANT_COUNT
    food_amount: float = DEFAULT_FOOD_AMOUNT
    food_radius: int = DEFAULT_FOOD_RADIUS
    nest_radius: int = DEFAULT_NEST_RADIUS
    food_deposit: float = DEFAULT_FOOD_DEPOSIT
    home_deposit: float = DEFAULT_HOME_DEPOSIT
    evaporation: float = DEFAULT_EVAPORATION
    diffusion: float = DEFAULT_DIFFUSION
    pheromone_weight: float = DEFAULT_PHEROMONE_WEIGHT
    target_weight: float = DEFAULT_TARGET_WEIGHT
    forward_bias: float = DEFAULT_FORWARD_BIAS
    food_weight: float = DEFAULT_FOOD_WEIGHT
    noise_weight: float = DEFAULT_NOISE_WEIGHT
    boundary_padding: int = DEFAULT_BOUNDARY_PADDING
    render_scale: int = DEFAULT_RENDER_SCALE
    render_every: int = DEFAULT_RENDER_EVERY
    snapshot_every: int = DEFAULT_SNAPSHOT_EVERY
    sleep: float = 0.0
    seed: int = DEFAULT_SEED


@system(group="prepare", domain=ENTITY_ROWS, query=exact(AntControl))
def begin_step(_control: AntControl, step: AntStep):
    step[0] += 1


@system(group="prepare", domain=ENTITY_ROWS, query=exact(AntGridCell))
def clear_food_requests(cell: AntGridCell, food_request: FoodRequest):
    food_request[cell.idx] = 0.0


@system(group="ants", domain=ENTITY_ROWS, query=exact(AntIndex))
def ant_interact_request(
    ant: AntIndex,
    pos: AntPos,
    dir_buf: AntDir,
    carry: AntCarry,
    want_food: AntWantFood,
    want_cell: AntWantCell,
    food: Food,
    food_request: FoodRequest,
    food_pheromone: FoodPheromone,
    home_pheromone: HomePheromone,
    params_i: AntParamsI,
    params_f: AntParamsF,
    collected: AntCollected,
):
    idx_ant = ant.idx
    nest_x = params_i[2]
    nest_y = params_i[3]
    nest_radius = params_i[6]
    food_radius = params_i[7]

    x = pos[idx_ant, 0]
    y = pos[idx_ant, 1]
    direction = dir_buf[idx_ant]
    carrying = carry[idx_ant]
    want_food[idx_ant] = 0
    want_cell[idx_ant] = -1
    w = params_i[0]
    idx = y * w + x

    if carrying > 0.0:
        atomic_add(food_pheromone, idx, params_f[0])
    else:
        atomic_add(home_pheromone, idx, params_f[1])

    dx_nest = x - nest_x
    dy_nest = y - nest_y
    if carrying > 0.0 and (dx_nest * dx_nest + dy_nest * dy_nest) <= (nest_radius * nest_radius):
        atomic_add(collected, 0, carrying)
        carrying = 0.0
        carry[idx_ant] = 0.0
        direction = (direction + 4) % 8
        dir_buf[idx_ant] = direction

    if carrying <= 0.0 and food[idx] > 0.0:
        want_food[idx_ant] = 1
        want_cell[idx_ant] = idx
        atomic_add(food_request, idx, 1.0)

    if (x - params_i[4]) * (x - params_i[4]) + (y - params_i[5]) * (y - params_i[5]) > ((food_radius + 1) * (food_radius + 1)):
        want_food[idx_ant] = 0
        want_cell[idx_ant] = -1


@system(group="ants", domain=ENTITY_ROWS, query=exact(AntIndex))
def resolve_food_pickups(ant: AntIndex, carry: AntCarry, dir_buf: AntDir, want_food: AntWantFood, want_cell: AntWantCell, food: Food, food_request: FoodRequest):
    idx_ant = ant.idx
    if want_food[idx_ant] == 0:
        return
    idx = want_cell[idx_ant]
    if idx < 0:
        want_food[idx_ant] = 0
        return
    request = food_request[idx]
    if request <= 0.0:
        want_food[idx_ant] = 0
        want_cell[idx_ant] = -1
        return
    available = food[idx]
    if available <= 0.0:
        carry[idx_ant] = 0.0
        want_food[idx_ant] = 0
        want_cell[idx_ant] = -1
        return
    share = available / request
    if share > 1.0:
        share = 1.0
    if share < 0.0:
        share = 0.0
    carry[idx_ant] = share
    if share > 0.0:
        dir_buf[idx_ant] = (dir_buf[idx_ant] + 4) % 8
    want_food[idx_ant] = 0
    want_cell[idx_ant] = -1


@system(group="ants", domain=ENTITY_ROWS, query=exact(AntIndex))
def ant_move(
    ant: AntIndex,
    pos: AntPos,
    dir_buf: AntDir,
    carry: AntCarry,
    food: Food,
    food_scent: FoodScent,
    home_scent: HomeScent,
    food_pheromone: FoodPheromone,
    home_pheromone: HomePheromone,
    dir_dx: DirDx,
    dir_dy: DirDy,
    params_i: AntParamsI,
    params_f: AntParamsF,
    step: AntStep,
):
    idx_ant = ant.idx
    w = params_i[0]
    h = params_i[1]
    boundary_padding = params_i[8]
    min_x = boundary_padding + 1
    min_y = boundary_padding + 1
    max_x = w - 2 - boundary_padding
    max_y = h - 2 - boundary_padding
    x = pos[idx_ant, 0]
    y = pos[idx_ant, 1]
    direction = dir_buf[idx_ant]
    carrying = carry[idx_ant]

    forward = direction
    left = (direction + 7) % 8
    right = (direction + 1) % 8

    best_dir = forward
    forward_bias = params_f[8]

    forward_valid = 1
    fx = x + dir_dx[forward]
    fy = y + dir_dy[forward]
    if fx < min_x or fx > max_x or fy < min_y or fy > max_y:
        forward_valid = 0
        fx = x
        fy = y
    fidx = fy * w + fx
    forward_score = -1000000.0
    if forward_valid != 0:
        forward_score = forward_bias
        if carrying > 0.0:
            forward_score += home_scent[fidx] * params_f[3]
            forward_score += home_pheromone[fidx] * params_f[2]
        else:
            forward_score += food_scent[fidx] * params_f[3]
            forward_score += food_pheromone[fidx] * params_f[2]
            forward_score += food[fidx] * params_f[4]
        forward_score += (0.5 + 0.5 * sin(float((step[0] * 13) + (idx_ant * 57) + 11))) * params_f[5]
    best_score = forward_score

    left_valid = 1
    lx = x + dir_dx[left]
    ly = y + dir_dy[left]
    if lx < min_x or lx > max_x or ly < min_y or ly > max_y:
        left_valid = 0
        lx = x
        ly = y
    lidx = ly * w + lx
    left_score = -1000000.0
    if left_valid != 0:
        left_score = 0.0
        if carrying > 0.0:
            left_score += home_scent[lidx] * params_f[3]
            left_score += home_pheromone[lidx] * params_f[2]
        else:
            left_score += food_scent[lidx] * params_f[3]
            left_score += food_pheromone[lidx] * params_f[2]
            left_score += food[lidx] * params_f[4]
        left_score += (0.5 + 0.5 * sin(float((step[0] * 13) + (idx_ant * 57) + 29))) * params_f[5]
    if left_score > best_score:
        best_score = left_score
        best_dir = left

    right_valid = 1
    rx = x + dir_dx[right]
    ry = y + dir_dy[right]
    if rx < min_x or rx > max_x or ry < min_y or ry > max_y:
        right_valid = 0
        rx = x
        ry = y
    ridx = ry * w + rx
    right_score = -1000000.0
    if right_valid != 0:
        right_score = 0.0
        if carrying > 0.0:
            right_score += home_scent[ridx] * params_f[3]
            right_score += home_pheromone[ridx] * params_f[2]
        else:
            right_score += food_scent[ridx] * params_f[3]
            right_score += food_pheromone[ridx] * params_f[2]
            right_score += food[ridx] * params_f[4]
        right_score += (0.5 + 0.5 * sin(float((step[0] * 13) + (idx_ant * 57) + 47))) * params_f[5]
    if right_score > best_score:
        best_dir = right

    if forward_valid == 0 and left_valid == 0 and right_valid == 0:
        dir_buf[idx_ant] = (direction + 4) % 8
        pos[idx_ant, 0] = x
        pos[idx_ant, 1] = y
        return

    dir_buf[idx_ant] = best_dir
    nx = x + dir_dx[best_dir]
    ny = y + dir_dy[best_dir]
    pos[idx_ant, 0] = nx
    pos[idx_ant, 1] = ny


@system(group="cleanup", domain=ENTITY_ROWS, query=exact(AntGridCell))
def apply_food_requests(cell: AntGridCell, food: Food, food_request: FoodRequest):
    idx = cell.idx
    request = food_request[idx]
    if request <= 0.0:
        return
    take = request
    if take > food[idx]:
        take = food[idx]
    food[idx] -= take
    if food[idx] < 0.0:
        food[idx] = 0.0


@system(group="diffuse", domain=ENTITY_ROWS, query=exact(AntGridCell))
def diffuse_food_pheromone(cell: AntGridCell, food_pheromone: FoodPheromone, food_pheromone_next: FoodPheromoneNext, params_i: AntParamsI, params_f: AntParamsF):
    idx = cell.idx
    w = params_i[0]
    h = params_i[1]
    x = idx % w
    y = int(idx / w)
    xm = x - 1
    xp = x + 1
    ym = y - 1
    yp = y + 1
    if xm < 0:
        xm = 0
    if xp >= w:
        xp = w - 1
    if ym < 0:
        ym = 0
    if yp >= h:
        yp = h - 1

    center = food_pheromone[idx]
    neighbors = food_pheromone[(y * w) + xm] + food_pheromone[(y * w) + xp] + food_pheromone[(ym * w) + x] + food_pheromone[(yp * w) + x]
    mixed = center * (1.0 - params_f[7]) + 0.25 * neighbors * params_f[7]
    food_pheromone_next[idx] = mixed * params_f[6]


@system(group="diffuse", domain=ENTITY_ROWS, query=exact(AntGridCell))
def diffuse_home_pheromone(cell: AntGridCell, home_pheromone: HomePheromone, home_pheromone_next: HomePheromoneNext, params_i: AntParamsI, params_f: AntParamsF):
    idx = cell.idx
    w = params_i[0]
    h = params_i[1]
    x = idx % w
    y = int(idx / w)
    xm = x - 1
    xp = x + 1
    ym = y - 1
    yp = y + 1
    if xm < 0:
        xm = 0
    if xp >= w:
        xp = w - 1
    if ym < 0:
        ym = 0
    if yp >= h:
        yp = h - 1

    center = home_pheromone[idx]
    neighbors = home_pheromone[(y * w) + xm] + home_pheromone[(y * w) + xp] + home_pheromone[(ym * w) + x] + home_pheromone[(yp * w) + x]
    mixed = center * (1.0 - params_f[7]) + 0.25 * neighbors * params_f[7]
    home_pheromone_next[idx] = mixed * params_f[6]


@system(group="commit", domain=ENTITY_ROWS, query=exact(AntGridCell))
def commit_food_pheromone(cell: AntGridCell, food_pheromone: FoodPheromone, food_pheromone_next: FoodPheromoneNext):
    idx = cell.idx
    food_pheromone[idx] = food_pheromone_next[idx]


@system(group="commit", domain=ENTITY_ROWS, query=exact(AntGridCell))
def commit_home_pheromone(cell: AntGridCell, home_pheromone: HomePheromone, home_pheromone_next: HomePheromoneNext):
    idx = cell.idx
    home_pheromone[idx] = home_pheromone_next[idx]


def _validate_config(config):
    if int(config.steps) < 0:
        raise ValueError("steps must be non-negative")
    if int(config.width) <= 4 or int(config.height) <= 4:
        raise ValueError("width and height must be greater than 4")
    if int(config.ant_count) <= 0:
        raise ValueError("ant_count must be positive")
    if float(config.food_amount) <= 0.0:
        raise ValueError("food_amount must be positive")
    if int(config.food_radius) <= 0 or int(config.nest_radius) <= 0:
        raise ValueError("food_radius and nest_radius must be positive")
    if float(config.food_deposit) < 0.0 or float(config.home_deposit) < 0.0:
        raise ValueError("deposit values must be non-negative")
    if not (0.0 < float(config.evaporation) <= 1.0):
        raise ValueError("evaporation must be within (0, 1]")
    if not (0.0 <= float(config.diffusion) <= 1.0):
        raise ValueError("diffusion must be within [0, 1]")
    if float(config.pheromone_weight) < 0.0 or float(config.target_weight) < 0.0 or float(config.forward_bias) < 0.0:
        raise ValueError("pheromone_weight, target_weight, and forward_bias must be non-negative")
    if float(config.render_scale) <= 0:
        raise ValueError("render_scale must be positive")
    if int(config.boundary_padding) < 0:
        raise ValueError("boundary_padding must be non-negative")
    if (int(config.boundary_padding) * 2) + 2 >= min(int(config.width), int(config.height)):
        raise ValueError("boundary_padding is too large for the grid size")
    min_x = int(config.boundary_padding) + 1
    min_y = int(config.boundary_padding) + 1
    max_x = int(config.width) - 2 - int(config.boundary_padding)
    max_y = int(config.height) - 2 - int(config.boundary_padding)
    nest_x, nest_y = _nest_center(config)
    food_x, food_y = _food_center(config)
    if (nest_x - int(config.nest_radius)) < min_x or (nest_x + int(config.nest_radius)) > max_x:
        raise ValueError("boundary_padding leaves the nest outside the reachable arena")
    if (nest_y - int(config.nest_radius)) < min_y or (nest_y + int(config.nest_radius)) > max_y:
        raise ValueError("boundary_padding leaves the nest outside the reachable arena")
    if (food_x - int(config.food_radius)) < min_x or (food_x + int(config.food_radius)) > max_x:
        raise ValueError("boundary_padding leaves the food source outside the reachable arena")
    if (food_y - int(config.food_radius)) < min_y or (food_y + int(config.food_radius)) > max_y:
        raise ValueError("boundary_padding leaves the food source outside the reachable arena")
    if int(config.render_every) <= 0:
        raise ValueError("render_every must be positive")
    if int(config.snapshot_every) < 0:
        raise ValueError("snapshot_every must be non-negative")
    if float(config.sleep) < 0.0:
        raise ValueError("sleep must be non-negative")


def _nest_center(config):
    return int(config.width // 2), int(config.height // 2)


def _food_center(config):
    return int(config.width * 0.78), int(config.height * 0.24)


def _initial_food_grid(config):
    width = int(config.width)
    height = int(config.height)
    food_x, food_y = _food_center(config)
    radius = int(config.food_radius)
    food = np.zeros((height, width), dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    mask = ((xx - food_x) ** 2 + (yy - food_y) ** 2) <= (radius * radius)
    food[mask] = np.float32(config.food_amount / float(max(int(mask.sum()), 1)))
    return food


def _initial_scent_grid(config, center, radius):
    width = int(config.width)
    height = int(config.height)
    cx, cy = center
    yy, xx = np.ogrid[:height, :width]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    sigma2 = float(max(radius * radius, 1))
    scent = np.exp(-dist2 / (2.0 * sigma2)).astype(np.float32)
    peak = float(scent.max())
    if peak > 0.0:
        scent /= peak
    return scent


def _initial_ant_positions(config):
    rng = np.random.default_rng(int(config.seed))
    nest_x, nest_y = _nest_center(config)
    radius = int(config.nest_radius)
    min_x = int(config.boundary_padding) + 1
    min_y = int(config.boundary_padding) + 1
    max_x = int(config.width) - 2 - int(config.boundary_padding)
    max_y = int(config.height) - 2 - int(config.boundary_padding)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=int(config.ant_count))
    radii = rng.uniform(0.0, float(radius), size=int(config.ant_count))
    x = np.clip(np.round(nest_x + np.cos(angles) * radii), min_x, max_x).astype(np.int32)
    y = np.clip(np.round(nest_y + np.sin(angles) * radii), min_y, max_y).astype(np.int32)
    pos = np.zeros((int(config.ant_count), 2), dtype=np.int32)
    pos[:, 0] = x
    pos[:, 1] = y
    dirs = rng.integers(0, 8, size=int(config.ant_count), dtype=np.int32)
    carry = np.zeros((int(config.ant_count),), dtype=np.float32)
    return pos, dirs, carry


def _ant_index_batches(config):
    for idx in range(int(config.ant_count)):
        yield (AntIndex(idx=np.int32(idx)),)


def _grid_cell_batches(config):
    count = int(config.width) * int(config.height)
    for idx in range(count):
        yield (AntGridCell(idx=np.int32(idx)),)


def _control_batches():
    yield (AntControl(idx=np.int32(0)),)


def create_ant_colony_executable(config, *, enable_profiling=False):
    _validate_config(config)

    sim = Simulation("ant_colony_foraging")
    sim.register(AntIndex, AntGridCell, AntControl)
    sim.add_system(begin_step)
    sim.add_system(clear_food_requests)
    sim.add_system(ant_interact_request)
    sim.add_system(resolve_food_pickups)
    sim.add_system(ant_move)
    sim.add_system(apply_food_requests)
    sim.add_system(diffuse_food_pheromone)
    sim.add_system(diffuse_home_pheromone)
    sim.add_system(commit_food_pheromone)
    sim.add_system(commit_home_pheromone)

    world = sim.world()
    grid_cell_count = int(config.width) * int(config.height)
    world.declare_archetype(ANT_INDEX_SIGNATURE, capacity=int(config.ant_count))
    world.declare_archetype(ANT_GRID_SIGNATURE, capacity=grid_cell_count)
    world.declare_archetype(ANT_CONTROL_SIGNATURE, capacity=1)
    pos, dirs, carry = _initial_ant_positions(config)
    food = _initial_food_grid(config)
    nest_x, nest_y = _nest_center(config)
    food_x, food_y = _food_center(config)
    food_scent = _initial_scent_grid(config, (food_x, food_y), int(config.food_radius) * 3)
    home_scent = _initial_scent_grid(config, (nest_x, nest_y), int(config.nest_radius) * 4)

    world.create_buffer("ant_pos", pos)
    world.create_buffer("ant_dir", dirs)
    world.create_buffer("ant_carry", carry)
    world.create_buffer("ant_want_food", np.zeros((int(config.ant_count),), dtype=np.int32))
    world.create_buffer("ant_want_cell", np.full((int(config.ant_count),), -1, dtype=np.int32))
    world.create_buffer("food", food.ravel().copy())
    world.create_buffer("food_request", np.zeros((int(config.width) * int(config.height),), dtype=np.float32))
    world.create_buffer("food_scent", food_scent.ravel().copy())
    world.create_buffer("home_scent", home_scent.ravel().copy())
    world.create_buffer("food_pheromone", np.zeros((int(config.width) * int(config.height),), dtype=np.float32))
    world.create_buffer("food_pheromone_next", np.zeros((int(config.width) * int(config.height),), dtype=np.float32))
    world.create_buffer("home_pheromone", np.zeros((int(config.width) * int(config.height),), dtype=np.float32))
    world.create_buffer("home_pheromone_next", np.zeros((int(config.width) * int(config.height),), dtype=np.float32))
    world.create_buffer("ant_dir_dx", np.array([1, 1, 0, -1, -1, -1, 0, 1], dtype=np.int32))
    world.create_buffer("ant_dir_dy", np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int32))
    world.create_buffer(
        "ant_params_i",
        np.array(
            [
                int(config.width),
                int(config.height),
                nest_x,
                nest_y,
                food_x,
                food_y,
                int(config.nest_radius),
                int(config.food_radius),
                int(config.boundary_padding),
            ],
            dtype=np.int32,
        ),
    )
    world.create_buffer(
        "ant_params_f",
        np.array(
            [
                float(config.food_deposit),
                float(config.home_deposit),
                float(config.pheromone_weight),
                float(config.target_weight),
                float(config.food_weight),
                float(config.noise_weight),
                float(config.evaporation),
                float(config.diffusion),
                float(config.forward_bias),
            ],
            dtype=np.float32,
        ),
    )
    world.create_buffer("ant_step", np.array([0], dtype=np.int32))
    world.create_buffer("ant_collected", np.array([0.0], dtype=np.float32))
    world.spawn_many(_ant_index_batches(config))
    world.spawn_many(_grid_cell_batches(config))
    world.spawn_many(_control_batches())

    exe = sim.compile()
    exe.enable_profiling(enable_profiling)
    return {"exe": exe, "config": config}


def read_ant_snapshot(exe):
    return exe.snapshot(
        buffers=[
            "ant_pos",
            "ant_dir",
            "ant_carry",
            "food",
            "food_request",
            "food_pheromone",
            "home_pheromone",
            "ant_step",
            "ant_collected",
        ]
    )


def read_ant_snapshot_cpu(exe):
    return {
        "buffers": {
            "ant_pos": exe.world.buffers_cpu["ant_pos"],
            "ant_dir": exe.world.buffers_cpu["ant_dir"],
            "ant_carry": exe.world.buffers_cpu["ant_carry"],
            "food": exe.world.buffers_cpu["food"],
            "food_request": exe.world.buffers_cpu["food_request"],
            "food_pheromone": exe.world.buffers_cpu["food_pheromone"],
            "home_pheromone": exe.world.buffers_cpu["home_pheromone"],
            "ant_step": exe.world.buffers_cpu["ant_step"],
            "ant_collected": exe.world.buffers_cpu["ant_collected"],
        }
    }


def summarize_snapshot(snapshot, config):
    width = int(config.width)
    height = int(config.height)
    ant_pos = snapshot["buffers"]["ant_pos"].reshape(int(config.ant_count), 2)
    ant_carry = snapshot["buffers"]["ant_carry"].reshape(int(config.ant_count))
    food = snapshot["buffers"]["food"].reshape(height, width)
    food_pheromone = snapshot["buffers"]["food_pheromone"].reshape(height, width)
    home_pheromone = snapshot["buffers"]["home_pheromone"].reshape(height, width)
    ant_image = np.zeros((height, width), dtype=np.uint8)
    carrying_image = np.zeros((height, width), dtype=np.uint8)
    for idx in range(len(ant_pos)):
        x = int(ant_pos[idx, 0])
        y = int(ant_pos[idx, 1])
        ant_image[y, x] = 1
        if float(ant_carry[idx]) > 1.0e-6:
            carrying_image[y, x] = 1
    return {
        "ant_pos": ant_pos,
        "ant_carry": ant_carry,
        "food": food,
        "food_pheromone": food_pheromone,
        "home_pheromone": home_pheromone,
        "ant_image": ant_image,
        "carrying_image": carrying_image,
        "step": int(snapshot["buffers"]["ant_step"][0]),
        "colony_food_stored": float(snapshot["buffers"]["ant_collected"][0]),
        "carrying_ants": int(np.count_nonzero(ant_carry)),
        "carrying_food_mass": float(ant_carry.sum()),
        "food_remaining": float(food.sum()),
        "food_pheromone_mean": float(food_pheromone.mean()),
        "food_pheromone_max": float(food_pheromone.max()),
        "home_pheromone_mean": float(home_pheromone.mean()),
        "home_pheromone_max": float(home_pheromone.max()),
    }


def write_trace_csv(result, csv_path):
    trace.write_trace_csv_for_demo(
        result,
        csv_path,
        stage_names=AC_KERNEL_STAGES,
        demo_columns=AC_DEMO_COLUMNS,
    )


class AntColonyRenderer:
    def __init__(self, config):
        import tkinter as tk

        self.closed = False
        self.config = config
        self.scale = int(config.render_scale)
        self.margin = max(4, self.scale * 2)
        self.boundary_padding = int(config.boundary_padding)
        self.image_width = int(config.width) * self.scale
        self.image_height = int(config.height) * self.scale
        self.arena_padding = (self.boundary_padding + 1) * self.scale
        self.root = tk.Tk()
        self.root.title("Ant Colony")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.canvas = tk.Canvas(
            self.root,
            width=self.image_width + (2 * self.margin),
            height=self.image_height + (2 * self.margin),
            bg="#050506",
            highlightthickness=0,
        )
        self.canvas.pack()
        self.status_var = tk.StringVar(value="Starting ant colony...")
        self.status = tk.Label(self.root, textvariable=self.status_var, anchor="w")
        self.status.pack(fill="x")
        self.photo = None
        self.image_item = self.canvas.create_image(self.margin, self.margin, anchor="nw", image=None)
        self.canvas.create_rectangle(
            self.margin - 1,
            self.margin - 1,
            self.margin + self.image_width + 1,
            self.margin + self.image_height + 1,
            outline="#d8dde6",
            width=1,
        )
        self.canvas.create_rectangle(
            self.margin + self.arena_padding,
            self.margin + self.arena_padding,
            self.margin + self.image_width - self.arena_padding,
            self.margin + self.image_height - self.arena_padding,
            outline="#6df2a3",
            width=2,
        )
        self.root.update_idletasks()
        self.root.update()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.destroy()

    def _photo_from_summary(self, summary):
        import tkinter as tk

        food = summary["food"]
        food_ph = summary["food_pheromone"]
        home_ph = summary["home_pheromone"]
        ants = summary["ant_image"]
        carrying = summary["carrying_image"]

        food_norm = np.clip(food / max(float(self.config.food_amount) / 64.0, 1.0), 0.0, 1.0)
        food_ph_norm = np.clip(food_ph / max(float(summary["food_pheromone_max"]), 1.0e-6), 0.0, 1.0)
        home_ph_norm = np.clip(home_ph / max(float(summary["home_pheromone_max"]), 1.0e-6), 0.0, 1.0)

        rgb = np.zeros((food.shape[0], food.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(food_ph_norm * 255.0, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(food_norm * 255.0, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(home_ph_norm * 255.0, 0, 255).astype(np.uint8)
        rgb[ants != 0] = np.array([220, 220, 220], dtype=np.uint8)
        rgb[carrying != 0] = np.array([255, 220, 80], dtype=np.uint8)

        pad = self.boundary_padding + 1
        if pad > 0:
            rgb[:pad, :, :] = 0
            rgb[-pad:, :, :] = 0
            rgb[:, :pad, :] = 0
            rgb[:, -pad:, :] = 0

        nest_x, nest_y = _nest_center(self.config)
        radius = int(self.config.nest_radius)
        yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
        nest_mask = ((xx - nest_x) ** 2 + (yy - nest_y) ** 2) <= (radius * radius)
        rgb[nest_mask] = np.array([80, 160, 255], dtype=np.uint8)

        ppm = f"P6\n{food.shape[1]} {food.shape[0]}\n255\n".encode("ascii") + rgb.tobytes()
        photo = tk.PhotoImage(data=ppm, format="PPM")
        if self.scale > 1:
            photo = photo.zoom(self.scale, self.scale)
        return photo

    def draw(self, step, summary):
        if self.closed:
            return False

        self.photo = self._photo_from_summary(summary)
        self.canvas.itemconfig(self.image_item, image=self.photo)
        self.status_var.set(
            f"step={step}  colony_food={summary['colony_food_stored']:.1f}  carrying={summary['carrying_ants']}  "
            f"food_remaining={summary['food_remaining']:.0f}"
        )
        self.root.update_idletasks()
        self.root.update()
        return not self.closed


def run_ant_colony(config, *, render=False, enable_profiling=False, csv_path=None, force_host_roundtrip=False):
    compile_start = time.perf_counter()
    capture_csv = csv_path is not None
    sim_step_seconds = SIM_STEP_SECONDS
    bundle = create_ant_colony_executable(config, enable_profiling=bool(enable_profiling))
    compile_wall_s = time.perf_counter() - compile_start
    exe = bundle["exe"]

    memory_after_compile = exe.memory_stats()
    renderer = AntColonyRenderer(config) if render else None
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
    last_observed_colony_food = 0.0

    simulation_start = time.perf_counter()
    for step in range(1, int(config.steps) + 1):
        profile_before = trace.capture_profile_counters(exe) if enable_profiling else None
        step_start = time.perf_counter()
        exe.step(1)
        if not enable_profiling:
            cp.cuda.runtime.deviceSynchronize()
        step_elapsed = time.perf_counter() - step_start
        cumulative_wall_time_s += step_elapsed
        host_materialization_s = 0.0
        if force_host_roundtrip:
            roundtrip = exe.force_host_roundtrip()
            host_materialization_s = roundtrip["host_roundtrip_s"]
            periodic_snapshot_s += host_materialization_s
            snapshot_count += 1

        csv_row_written = False
        if observe_every > 0 and step % observe_every == 0:
            if force_host_roundtrip:
                snapshot = read_ant_snapshot_cpu(exe)
            else:
                snapshot_start = time.perf_counter()
                snapshot = read_ant_snapshot(exe)
                host_materialization_s = time.perf_counter() - snapshot_start
                periodic_snapshot_s += host_materialization_s
                snapshot_count += 1
            summary = summarize_snapshot(snapshot, config)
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
                    AC_KERNEL_STAGES,
                    enable_profiling=bool(enable_profiling),
                )
                trace.append_trace_row(
                    per_frame_metrics,
                    frame=step,
                    sim_step_seconds=sim_step_seconds,
                    wall_step_s=step_elapsed,
                    cumulative_wall_time_s=cumulative_wall_time_s,
                    stage_names=AC_KERNEL_STAGES,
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
                    host_materialization_s=host_materialization_s,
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
                AC_KERNEL_STAGES,
                enable_profiling=bool(enable_profiling),
            )
            trace.append_trace_row(
                per_frame_metrics,
                frame=step,
                sim_step_seconds=sim_step_seconds,
                wall_step_s=step_elapsed,
                cumulative_wall_time_s=cumulative_wall_time_s,
                stage_names=AC_KERNEL_STAGES,
                demo_fields={column: None for column in AC_DEMO_COLUMNS},
                host_materialization_s=host_materialization_s,
                metrics_capture_s=metrics_capture_s,
                profile_fields=profile_fields,
            )
    simulation_wall_s = time.perf_counter() - simulation_start

    memory_after_run = exe.memory_stats()
    if force_host_roundtrip:
        final_snapshot = read_ant_snapshot_cpu(exe)
        final_snapshot_s = 0.0
    else:
        final_snapshot_start = time.perf_counter()
        final_snapshot = read_ant_snapshot(exe)
        final_snapshot_s = time.perf_counter() - final_snapshot_start
    final_summary = summarize_snapshot(final_snapshot, config)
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
        write_trace_csv(report, csv_path)

    if renderer is not None and not renderer.closed:
        renderer.draw(reported_steps, final_summary)
        renderer.root.mainloop()

    return report


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run the ant colony foraging demo.")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Simulation steps to run.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Grid width.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Grid height.")
    parser.add_argument("--ant-count", type=int, default=DEFAULT_ANT_COUNT, help="Number of ants.")
    parser.add_argument("--food-amount", type=float, default=DEFAULT_FOOD_AMOUNT, help="Total food mass in the patch.")
    parser.add_argument("--food-radius", type=int, default=DEFAULT_FOOD_RADIUS, help="Radius of the food patch.")
    parser.add_argument("--nest-radius", type=int, default=DEFAULT_NEST_RADIUS, help="Radius of the nest.")
    parser.add_argument("--food-deposit", type=float, default=DEFAULT_FOOD_DEPOSIT, help="Food pheromone deposited by returning ants.")
    parser.add_argument("--home-deposit", type=float, default=DEFAULT_HOME_DEPOSIT, help="Home pheromone deposited by searching ants.")
    parser.add_argument("--evaporation", type=float, default=DEFAULT_EVAPORATION, help="Pheromone retention per step.")
    parser.add_argument("--diffusion", type=float, default=DEFAULT_DIFFUSION, help="Pheromone diffusion blend.")
    parser.add_argument("--pheromone-weight", type=float, default=DEFAULT_PHEROMONE_WEIGHT, help="Weight given to pheromone when choosing a direction.")
    parser.add_argument("--target-weight", type=float, default=DEFAULT_TARGET_WEIGHT, help="Weight of the static source scent gradient used for sniffing food and colony.")
    parser.add_argument("--forward-bias", type=float, default=DEFAULT_FORWARD_BIAS, help="Extra score given to continuing straight ahead.")
    parser.add_argument("--food-weight", type=float, default=DEFAULT_FOOD_WEIGHT, help="Extra weight given to candidate cells that still contain food.")
    parser.add_argument("--noise-weight", type=float, default=DEFAULT_NOISE_WEIGHT, help="Exploration noise added to candidate scores.")
    parser.add_argument("--boundary-padding", type=int, default=DEFAULT_BOUNDARY_PADDING, help="Keep ants inside an inner arena this many cells away from the outer edge.")
    parser.add_argument("--render", action="store_true", help="Show an optional Tkinter renderer.")
    parser.add_argument("--render-scale", type=int, default=DEFAULT_RENDER_SCALE, help="Integer scale factor for the rendered image.")
    parser.add_argument("--render-every", type=int, default=DEFAULT_RENDER_EVERY, help="Draw every N steps when rendering.")
    parser.add_argument("--snapshot-every", type=int, default=DEFAULT_SNAPSHOT_EVERY, help="Capture a snapshot every N steps in headless mode.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay after each rendered frame.")
    parser.add_argument("--profile-runtime", action="store_true", help="Enable per-stage runtime profiling.")
    parser.add_argument(
        "--non-gpu-resident",
        action="store_true",
        help="Force exact host synchronization and re-upload after every simulation step.",
    )
    parser.add_argument("--csv", type=str, help="Write per-step metrics to a CSV file.")
    parser.add_argument("--json", action="store_true", help="Print metrics as compact JSON.")
    from strata.demos._shared.cli import add_quiet_argument

    add_quiet_argument(parser)
    return parser.parse_args(argv)


def build_config(args):
    return AntColonyConfig(
        steps=args.steps,
        width=args.width,
        height=args.height,
        ant_count=args.ant_count,
        food_amount=args.food_amount,
        food_radius=args.food_radius,
        nest_radius=args.nest_radius,
        food_deposit=args.food_deposit,
        home_deposit=args.home_deposit,
        evaporation=args.evaporation,
        diffusion=args.diffusion,
        pheromone_weight=args.pheromone_weight,
        target_weight=args.target_weight,
        forward_bias=args.forward_bias,
        food_weight=args.food_weight,
        noise_weight=args.noise_weight,
        boundary_padding=args.boundary_padding,
        render_scale=args.render_scale,
        render_every=args.render_every,
        snapshot_every=args.snapshot_every,
        sleep=args.sleep,
    )


if __name__ == "__main__":
    cli_args = parse_args(sys.argv[1:])
    config = build_config(cli_args)
    result = run_ant_colony(
        config,
        render=cli_args.render,
        enable_profiling=cli_args.profile_runtime,
        force_host_roundtrip=cli_args.non_gpu_resident,
        csv_path=cli_args.csv,
    )
    from strata.demos._shared.cli import emit_report

    emit_report(result, args=cli_args)
