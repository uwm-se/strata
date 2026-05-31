import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cupy as cp
import numpy as np


# Allow the demo to be run directly via `python strata/demos/tower_defense_handwritten.py`.
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from strata.demos.tower_defense import dsl as td
from strata.demos._shared.handwritten_ecs import HandwrittenArchetypeWorld
from strata.demos._shared.handwritten_kernels import advance_projectiles, batched_tower_attack, path_index_tower_attack


ATTACK_MODES = ("path_index", "compact", "slot_scan")


@dataclass(frozen=True)
class HandwrittenTowerDefenseConfig:
    steps: int = td.SIM_STEPS
    enemy_capacity: int = td.ENEMY_CAPACITY
    total_enemies: int = td.TOTAL_ENEMIES
    enemy_hp: float = td.ENEMY_HP
    enemy_speed: float = td.ENEMY_SPEED
    spawn_interval_frames: float = td.SPAWN_INTERVAL_FRAMES
    fire_interval_frames: float = td.FIRE_INTERVAL_FRAMES
    sim_step_seconds: float = td.SIM_STEP_SECONDS
    bullet_speed: float = td.BULLET_SPEED
    bullet_hit_radius: float = td.BULLET_HIT_RADIUS
    bullet_capacity: int = td.BULLET_CAPACITY
    goal_escape_limit: int = td.GOAL_ESCAPE_LIMIT
    trace_steps: int = 0
    attack_mode: str = "path_index"
    enable_projectiles: bool = False


def _validate_config(config):
    if int(config.steps) < 0:
        raise ValueError("steps must be non-negative")
    if int(config.enemy_capacity) <= 0:
        raise ValueError("enemy_capacity must be positive")
    if int(config.total_enemies) < 0:
        raise ValueError("total_enemies must be non-negative")
    if float(config.enemy_hp) < 0.0:
        raise ValueError("enemy_hp must be non-negative")
    if float(config.enemy_speed) < 0.0:
        raise ValueError("enemy_speed must be non-negative")
    if float(config.spawn_interval_frames) <= 0.0:
        raise ValueError("spawn_interval_frames must be positive")
    if float(config.fire_interval_frames) <= 0.0:
        raise ValueError("fire_interval must be positive")
    if float(config.sim_step_seconds) <= 0.0:
        raise ValueError("sim_step_seconds must be positive")
    if float(config.bullet_speed) <= 0.0:
        raise ValueError("bullet_speed must be positive")
    if float(config.bullet_hit_radius) <= 0.0:
        raise ValueError("bullet_hit_radius must be positive")
    if int(config.bullet_capacity) <= 0:
        raise ValueError("bullet_capacity must be positive")
    if int(config.goal_escape_limit) <= 0:
        raise ValueError("goal_escape_limit must be positive")
    if int(config.trace_steps) < 0:
        raise ValueError("trace_steps must be non-negative")
    if config.attack_mode not in ATTACK_MODES:
        raise ValueError(f"attack_mode must be one of {ATTACK_MODES}")


class HandwrittenTowerDefense:
    def __init__(self, path_points, towers, config):
        _validate_config(config)

        self.path_points = cp.asarray(path_points, dtype=cp.float32)
        self.towers = cp.asarray(towers, dtype=cp.float32)
        self.steps_limit = int(config.steps)
        self.enemy_capacity = int(config.enemy_capacity)
        self.total_enemies = int(config.total_enemies)
        self.enemy_hp_default = float(config.enemy_hp)
        self.enemy_speed = float(config.enemy_speed)
        self.spawn_interval_frames = float(config.spawn_interval_frames)
        self.fire_interval_seconds = float(config.fire_interval_frames)
        self.sim_step_seconds = float(config.sim_step_seconds)
        self.bullet_speed = float(config.bullet_speed)
        self.bullet_hit_radius = float(config.bullet_hit_radius)
        self.bullet_capacity = int(config.bullet_capacity)
        self.goal_escape_limit = int(config.goal_escape_limit)
        self.attack_mode = config.attack_mode
        self.enable_projectiles = bool(config.enable_projectiles)

        self.world = HandwrittenArchetypeWorld()
        self.enemies = self.world.declare_archetype(
            ("EnemyHealth", "EnemyPath", "EnemyPosition", "EnemySlot"),
            capacity=self.enemy_capacity,
            columns={
                "EnemyPosition.x": cp.float32,
                "EnemyPosition.y": cp.float32,
                "EnemyHealth.hp": cp.float32,
                "EnemyPath.idx": cp.int32,
                "EnemySlot.value": cp.int32,
            },
        )

        self.enemy_pos_view = cp.zeros((self.enemy_capacity, 2), dtype=cp.float32)
        self.enemy_hp_view = cp.zeros((self.enemy_capacity,), dtype=cp.float32)
        self.enemy_alive_view = cp.zeros((self.enemy_capacity,), dtype=cp.int32)
        self.enemy_damage = cp.zeros((self.enemy_capacity,), dtype=cp.float32)
        self.slot_row_view = cp.full((self.enemy_capacity,), -1, dtype=cp.int32)

        self.tower_cooldown = cp.zeros((len(self.towers),), dtype=cp.float32)
        self.tower_target = cp.full((len(self.towers),), -1, dtype=cp.int32)

        self.free_stack = cp.arange(self.enemy_capacity, dtype=cp.int32)
        self.free_count = int(self.enemy_capacity)
        self.active_slots = cp.zeros((0,), dtype=cp.int32)
        self._prev_active_slots = cp.zeros((0,), dtype=cp.int32)

        path_points_cpu = cp.asnumpy(self.path_points)
        towers_cpu = cp.asnumpy(self.towers)
        path_indices_np, _path_counts_np = td.build_tower_path_index_buffers(towers_cpu, path_points_cpu)
        self.tower_path_indices = cp.asarray(path_indices_np, dtype=cp.int32)
        self.path_slot_view = cp.full((int(path_points_cpu.shape[0]),), -1, dtype=cp.int32)

        self.bullet_pos = cp.zeros((self.bullet_capacity, 2), dtype=cp.float32)
        self.bullet_damage = cp.zeros((self.bullet_capacity,), dtype=cp.float32)
        self.bullet_target = cp.full((self.bullet_capacity,), -1, dtype=cp.int32)
        self.bullet_active = cp.zeros((self.bullet_capacity,), dtype=cp.int32)
        self.bullet_free_stack = cp.arange(self.bullet_capacity, dtype=cp.int32)
        self.bullet_free_count = int(self.bullet_capacity)

        self.frame = 0
        self.spawned = 0
        self.killed = 0
        self.escaped = 0
        self.bullets_spawned = 0
        self.game_over = False
        self.spawn_carry = 0.0

        trace_steps = int(config.trace_steps)
        self.trace_alive = cp.zeros((trace_steps,), dtype=cp.int32)
        self.trace_spawned = cp.zeros((trace_steps,), dtype=cp.int32)
        self.trace_killed = cp.zeros((trace_steps,), dtype=cp.int32)
        self.trace_escaped = cp.zeros((trace_steps,), dtype=cp.int32)
        self.trace_game_over = cp.zeros((trace_steps,), dtype=cp.int32)
        self.trace_bullets_spawned = cp.zeros((trace_steps,), dtype=cp.int32)

    @property
    def active_count(self):
        return int(self.enemies.live_count)

    def claim_slot(self):
        if self.free_count <= 0:
            return -1
        self.free_count -= 1
        return int(self.free_stack[self.free_count].item())

    def release_slot(self, slot):
        if slot < 0 or slot >= self.enemy_capacity:
            raise ValueError(f"slot out of range: {slot}")
        self.free_stack[self.free_count] = slot
        self.free_count += 1

    def claim_bullet_slot(self):
        if self.bullet_free_count <= 0:
            return -1
        self.bullet_free_count -= 1
        return int(self.bullet_free_stack[self.bullet_free_count].item())

    def release_bullet_slot(self, slot):
        if slot < 0 or slot >= self.bullet_capacity:
            return
        self.bullet_free_stack[self.bullet_free_count] = slot
        self.bullet_free_count += 1

    def _spawn_bullet(self, tower_x, tower_y, target_slot, damage):
        slot = self.claim_bullet_slot()
        if slot < 0:
            return False
        self.bullet_active[slot] = 1
        self.bullet_pos[slot, 0] = float(tower_x)
        self.bullet_pos[slot, 1] = float(tower_y)
        self.bullet_target[slot] = int(target_slot)
        self.bullet_damage[slot] = float(damage)
        self.bullets_spawned += 1
        return True

    def _release_bullet_slots_batch(self, slots):
        slots = cp.asarray(slots, dtype=cp.int32)
        n = int(slots.size)
        if n <= 0:
            return
        self.bullet_free_stack[self.bullet_free_count : self.bullet_free_count + n] = slots
        self.bullet_free_count += n

    def _spawn_bullets_batch(self, tower_indices, target_slots, damages):
        n = int(tower_indices.size)
        if n <= 0:
            return
        if n > self.bullet_free_count:
            n = self.bullet_free_count
            tower_indices = tower_indices[:n]
            target_slots = target_slots[:n]
            damages = damages[:n]
        if n <= 0:
            return
        bullet_slots = self.bullet_free_stack[self.bullet_free_count - n : self.bullet_free_count]
        self.bullet_free_count -= n
        self.bullet_active[bullet_slots] = 1
        self.bullet_pos[bullet_slots, 0] = self.towers[tower_indices, 0]
        self.bullet_pos[bullet_slots, 1] = self.towers[tower_indices, 1]
        self.bullet_target[bullet_slots] = target_slots.astype(cp.int32, copy=False)
        self.bullet_damage[bullet_slots] = damages.astype(cp.float32, copy=False)
        self.bullets_spawned += n

    def projectiles_stage(self):
        if not self.enable_projectiles or self.game_over:
            return
        self.bullet_free_count, _resolved = advance_projectiles(
            bullet_active=self.bullet_active,
            bullet_pos=self.bullet_pos,
            bullet_target=self.bullet_target,
            bullet_damage=self.bullet_damage,
            enemy_pos_view=self.enemy_pos_view,
            enemy_alive_view=self.enemy_alive_view,
            enemy_hp_view=self.enemy_hp_view,
            enemy_damage=self.enemy_damage,
            bullet_free_stack=self.bullet_free_stack,
            bullet_free_count=self.bullet_free_count,
            bullet_speed=self.bullet_speed,
            bullet_hit_radius=self.bullet_hit_radius,
        )

    def destroy_enemy(self, slot):
        row = int(self.slot_row_view[int(slot)].item())
        if row >= 0:
            self.world.queue_destroy_rows(("EnemyHealth", "EnemyPath", "EnemyPosition", "EnemySlot"), cp.asarray([row], dtype=cp.int32))
            self.world.apply_structural()
        self.release_slot(slot)

    def spawn_stage(self):
        if self.game_over:
            return
        if self.total_enemies <= 0:
            return
        if self.spawned >= self.total_enemies:
            return

        self.spawn_carry += 1.0
        spawn_budget = int(self.spawn_carry / self.spawn_interval_frames)
        if spawn_budget <= 0:
            return

        remaining = self.total_enemies - self.spawned
        if spawn_budget > remaining:
            spawn_budget = remaining

        add_count = min(int(spawn_budget), int(self.free_count), self.enemies.room())
        if add_count <= 0:
            return

        start = self.free_count - add_count
        slots = self.free_stack[start:self.free_count]
        self.free_count -= add_count

        self.world.queue_spawn(
            ("EnemyHealth", "EnemyPath", "EnemyPosition", "EnemySlot"),
            {
                "EnemyPosition.x": self.path_points[0, 0],
                "EnemyPosition.y": self.path_points[0, 1],
                "EnemyHealth.hp": cp.float32(self.enemy_hp_default),
                "EnemyPath.idx": cp.ones((add_count,), dtype=cp.int32),
                "EnemySlot.value": slots,
            },
            count=add_count,
        )
        self.spawned += add_count

        self.spawn_carry -= float(add_count) * self.spawn_interval_frames

    def move_stage(self):
        if self.game_over:
            return

        enemy = self.enemies.columns
        live = int(self.enemies.live_count)
        if live <= 0:
            return

        s = slice(0, live)
        alive = enemy["EnemyHealth.hp"][s] > 0.0
        path_idx = enemy["EnemyPath.idx"][s]
        valid_path = (path_idx >= 0) & (path_idx < self.path_points.shape[0])
        movable = alive & valid_path
        targets = self.path_points[path_idx]
        px = enemy["EnemyPosition.x"][s]
        py = enemy["EnemyPosition.y"][s]
        dx = targets[:, 0] - px
        dy = targets[:, 1] - py
        d2 = dx * dx + dy * dy
        reached = d2 <= (self.enemy_speed * self.enemy_speed)

        move_mask = movable & (~reached)
        inv = cp.zeros((live,), dtype=cp.float32)
        inv[move_mask] = cp.float32(1.0) / cp.sqrt(d2[move_mask] + cp.float32(1.0e-6))
        enemy["EnemyPosition.x"][s] = cp.where(
            move_mask,
            px + dx * inv * cp.float32(self.enemy_speed),
            px,
        )
        enemy["EnemyPosition.y"][s] = cp.where(
            move_mask,
            py + dy * inv * cp.float32(self.enemy_speed),
            py,
        )

        reached_mask = movable & reached
        reached_rows = cp.flatnonzero(reached_mask).astype(cp.int32, copy=False)
        if int(reached_rows.size) <= 0:
            return
        reached_idx = path_idx[reached_mask]
        reached_targets = self.path_points[reached_idx]
        enemy["EnemyPosition.x"][reached_rows] = reached_targets[:, 0]
        enemy["EnemyPosition.y"][reached_rows] = reached_targets[:, 1]
        next_idx = reached_idx + 1
        goal_mask = next_idx >= self.path_points.shape[0]
        advancing = reached_rows[~goal_mask]
        if int(advancing.size) > 0:
            enemy["EnemyPath.idx"][advancing] = next_idx[~goal_mask]

        escaped_candidates = reached_rows[goal_mask]
        if int(escaped_candidates.size) > 0:
            # Match DSL per-entity move: once the escape budget is exhausted, later
            # arrivals in the same step are left on the final waypoint and no longer move.
            escaped_candidates = cp.sort(escaped_candidates)
            remaining_budget = max(0, self.goal_escape_limit - self.escaped)
            if remaining_budget > 0:
                escaped_rows = escaped_candidates[:remaining_budget]
                escaped_count = int(escaped_rows.size)
                escaped_slots = enemy["EnemySlot.value"][escaped_rows]
                self.free_stack[self.free_count : self.free_count + escaped_count] = escaped_slots
                self.free_count += escaped_count
                self.escaped += escaped_count
                self.world.queue_destroy_rows(
                    ("EnemyHealth", "EnemyPath", "EnemyPosition", "EnemySlot"),
                    escaped_rows,
                )
            if self.escaped >= self.goal_escape_limit:
                self.game_over = True

    def prepare_attack_stage(self):
        if int(self._prev_active_slots.size) > 0:
            prev = self._prev_active_slots
            self.enemy_alive_view[prev] = 0
            self.enemy_hp_view[prev] = 0.0
            self.enemy_damage[prev] = 0.0
            self.slot_row_view[prev] = -1

        self.path_slot_view.fill(-1)

        live = int(self.enemies.live_count)
        if live <= 0:
            self.active_slots = cp.zeros((0,), dtype=cp.int32)
            self._prev_active_slots = self.active_slots
            return

        enemy = self.enemies.columns
        rows = cp.arange(live, dtype=cp.int32)
        slots = enemy["EnemySlot.value"][:live].astype(cp.int32, copy=False)
        path_idx = enemy["EnemyPath.idx"][:live]

        self.active_slots = slots
        self.enemy_pos_view[slots, 0] = enemy["EnemyPosition.x"][:live]
        self.enemy_pos_view[slots, 1] = enemy["EnemyPosition.y"][:live]
        self.enemy_hp_view[slots] = enemy["EnemyHealth.hp"][:live]
        self.enemy_alive_view[slots] = 1
        self.enemy_damage[slots] = 0.0
        self.slot_row_view[slots] = rows

        on_path = (path_idx >= 0) & (path_idx < self.path_slot_view.shape[0])
        self.path_slot_view[path_idx[on_path]] = slots[on_path]

        self._prev_active_slots = slots.copy()

    def attack_stage(self):
        if self.game_over or len(self.towers) == 0:
            return

        apply_damage = not self.enable_projectiles
        if self.attack_mode == "path_index":
            fire_towers, fire_targets, fire_damage = path_index_tower_attack(
                towers=self.towers,
                tower_path_indices=self.tower_path_indices,
                path_slot_view=self.path_slot_view,
                enemy_pos_view=self.enemy_pos_view,
                enemy_hp_view=self.enemy_hp_view,
                enemy_alive_view=self.enemy_alive_view,
                tower_cooldown=self.tower_cooldown,
                tower_target=self.tower_target,
                enemy_damage=self.enemy_damage,
                fire_interval=self.fire_interval_seconds,
                apply_damage=apply_damage,
            )
        else:
            if self.attack_mode == "compact":
                candidate_slots = self.active_slots
            else:
                candidate_slots = self.active_slots[self.enemy_hp_view[self.active_slots] > 0.0]
            fire_towers, fire_targets, fire_damage = batched_tower_attack(
                towers=self.towers,
                candidate_slots=candidate_slots,
                enemy_pos_view=self.enemy_pos_view,
                tower_cooldown=self.tower_cooldown,
                tower_target=self.tower_target,
                enemy_damage=self.enemy_damage,
                fire_interval=self.fire_interval_seconds,
                apply_damage=apply_damage,
            )
        if self.enable_projectiles and int(fire_towers.size) > 0:
            self._spawn_bullets_batch(fire_towers, fire_targets, fire_damage)

    def cleanup_stage(self):
        if int(self.active_slots.size) <= 0:
            return

        damage = self.enemy_damage[self.active_slots]
        damaged_slots = self.active_slots[damage > 0.0]
        if int(damaged_slots.size) <= 0:
            return

        enemy = self.enemies.columns
        damaged_rows = self.slot_row_view[damaged_slots]
        valid = damaged_rows >= 0
        damaged_slots = damaged_slots[valid]
        damaged_rows = damaged_rows[valid]
        if int(damaged_slots.size) <= 0:
            return

        enemy["EnemyHealth.hp"][damaged_rows] -= self.enemy_damage[damaged_slots]
        self.enemy_damage[damaged_slots] = 0.0
        dead_mask = enemy["EnemyHealth.hp"][damaged_rows] <= 0.0
        dead_rows = damaged_rows[dead_mask]
        dead_slots = damaged_slots[dead_mask]
        dead_count = int(dead_slots.size)
        if dead_count <= 0:
            return

        self.free_stack[self.free_count : self.free_count + dead_count] = dead_slots
        self.free_count += dead_count
        self.killed += dead_count
        self.world.queue_destroy_rows(("EnemyHealth", "EnemyPath", "EnemyPosition", "EnemySlot"), dead_rows)

    def trace_stage(self):
        idx = self.frame - 1
        if idx < 0 or idx >= len(self.trace_alive):
            return
        self.trace_alive[idx] = self.active_count
        self.trace_spawned[idx] = self.spawned
        self.trace_killed[idx] = self.killed
        self.trace_escaped[idx] = self.escaped
        self.trace_bullets_spawned[idx] = self.bullets_spawned
        self.trace_game_over[idx] = 1 if self.game_over else 0

    def step(self):
        self.frame += 1
        self.spawn_stage()
        self.world.apply_structural()
        self.move_stage()
        self.world.apply_structural()
        self.prepare_attack_stage()
        self.attack_stage()
        self.projectiles_stage()
        self.cleanup_stage()
        self.world.apply_structural()
        self.trace_stage()

    def run(self, steps):
        self.run_until_goal(steps)

    def run_until_goal(self, max_steps):
        for _ in range(int(max_steps)):
            self.step()
            if self.game_over or self.escaped >= self.goal_escape_limit:
                break
        return int(self.frame)

    def snapshot(self):
        enemy_pos = cp.zeros((self.enemy_capacity, 2), dtype=cp.float32)
        enemy_hp = cp.zeros((self.enemy_capacity,), dtype=cp.float32)
        enemy_active = cp.zeros((self.enemy_capacity,), dtype=cp.bool_)
        live = self.enemies.live_count
        if live > 0:
            enemy = self.enemies.columns
            slots = enemy["EnemySlot.value"][:live].astype(cp.int32, copy=False)
            enemy_pos[slots, 0] = enemy["EnemyPosition.x"][:live]
            enemy_pos[slots, 1] = enemy["EnemyPosition.y"][:live]
            enemy_hp[slots] = enemy["EnemyHealth.hp"][:live]
            enemy_active[slots] = True
        return {
            "enemy_pos": cp.asnumpy(enemy_pos),
            "enemy_hp": cp.asnumpy(enemy_hp),
            "enemy_active": cp.asnumpy(enemy_active),
            "tower_target": cp.asnumpy(self.tower_target),
            "towers": cp.asnumpy(self.towers),
            "frame": int(self.frame),
            "spawned": int(self.spawned),
            "killed": int(self.killed),
            "escaped": int(self.escaped),
            "bullets_spawned": int(self.bullets_spawned),
            "game_over": bool(self.game_over),
            "active_count": int(self.active_count),
            "total_enemies": int(self.total_enemies),
            "goal_escape_limit": int(self.goal_escape_limit),
        }


def create_handwritten_tower_defense(config):
    _validate_config(config)
    grid_lines, path_points, turrets = td.load_map(td.MAP_FILE)
    towers = td.build_tower_buffer(turrets)
    simulation = HandwrittenTowerDefense(path_points, towers, config)
    return {
        "simulation": simulation,
        "grid_lines": grid_lines,
        "path_points": path_points,
        "turrets": turrets,
        "towers": towers,
    }


def _snapshot_summary(snapshot):
    return {
        "frame": int(snapshot["frame"]),
        "spawned": int(snapshot["spawned"]),
        "killed": int(snapshot["killed"]),
        "escaped": int(snapshot["escaped"]),
        "bullets_spawned": int(snapshot["bullets_spawned"]),
        "game_over": bool(snapshot["game_over"]),
        "active_count": int(snapshot["active_count"]),
        "total_enemies": int(snapshot["total_enemies"]),
        "goal_escape_limit": int(snapshot["goal_escape_limit"]),
    }


def run_handwritten_tower_defense(config):
    setup_start = time.perf_counter()
    bundle = create_handwritten_tower_defense(config)
    simulation = bundle["simulation"]
    setup_wall_s = time.perf_counter() - setup_start

    sim_start = time.perf_counter()
    steps = simulation.run_until_goal(config.steps)
    simulation_wall_s = time.perf_counter() - sim_start

    snapshot = simulation.snapshot()
    total_wall_s = setup_wall_s + simulation_wall_s
    return {
        "implementation": "handwritten_cupy_gpu",
        "attack_mode": config.attack_mode,
        "setup_wall_s": setup_wall_s,
        "simulation_wall_s": simulation_wall_s,
        "total_wall_s": total_wall_s,
        "simulation_fps": (steps / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "step_fps": (steps / simulation_wall_s) if simulation_wall_s > 0.0 else None,
        "steps": int(steps),
        "spawned": snapshot["spawned"],
        "killed": snapshot["killed"],
        "escaped": snapshot["escaped"],
        "bullets_spawned": snapshot["bullets_spawned"],
        "remaining": snapshot["active_count"],
        "final_result": td.final_result(snapshot),
        "trace": {
            "alive": simulation.trace_alive.tolist(),
            "spawned": simulation.trace_spawned.tolist(),
            "killed": simulation.trace_killed.tolist(),
            "escaped": simulation.trace_escaped.tolist(),
            "game_over": simulation.trace_game_over.tolist(),
            "bullets_spawned": simulation.trace_bullets_spawned.tolist(),
        },
        "final_snapshot": _snapshot_summary(snapshot),
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run a handwritten tower-defense baseline.")
    parser.add_argument(
        "--steps",
        type=int,
        default=td.SIM_STEPS,
        help="Maximum simulation steps; stops early when an enemy reaches the goal.",
    )
    parser.add_argument("--enemy-capacity", type=int, default=td.ENEMY_CAPACITY, help="Fixed enemy slot pool size.")
    parser.add_argument("--total-enemies", type=int, default=td.TOTAL_ENEMIES, help="Total enemies to spawn.")
    parser.add_argument("--enemy-hp", type=float, default=td.ENEMY_HP, help="Enemy hit points.")
    parser.add_argument("--enemy-speed", type=float, default=td.ENEMY_SPEED, help="Enemy movement speed per step.")
    parser.add_argument(
        "--spawn-interval",
        type=float,
        default=td.SPAWN_INTERVAL,
        help="Frames between enemy spawns; fractional values are allowed (default: td.SPAWN_INTERVAL).",
    )
    parser.add_argument(
        "--fire-interval",
        type=float,
        default=td.FIRE_INTERVAL,
        help="Seconds between tower shots; smaller values fire faster (default: td.FIRE_INTERVAL).",
    )
    parser.add_argument(
        "--sim-step-seconds",
        type=float,
        default=td.SIM_STEP_SECONDS,
        help="Simulated seconds per simulation step (default: td.SIM_STEP_SECONDS).",
    )
    parser.add_argument(
        "--bullet-speed",
        type=float,
        default=td.BULLET_SPEED,
        help="Projectile speed in world units per simulation step.",
    )
    parser.add_argument(
        "--bullet-hit-radius",
        type=float,
        default=td.BULLET_HIT_RADIUS,
        help="Distance at which a projectile registers a hit.",
    )
    parser.add_argument(
        "--bullet-capacity",
        type=int,
        default=td.BULLET_CAPACITY,
        help="Maximum simultaneous in-flight projectiles.",
    )
    parser.add_argument(
        "--enable-projectiles",
        action="store_true",
        help="Match the Strata DSL projectile feature by spawning bullet entities.",
    )
    parser.add_argument(
        "--goal-escape-limit",
        type=int,
        default=td.GOAL_ESCAPE_LIMIT,
        help="Lose when this many enemies reach the goal.",
    )
    parser.add_argument(
        "--trace-steps",
        type=int,
        default=0,
        help="Store per-step counters for the first N steps.",
    )
    parser.add_argument(
        "--attack-mode",
        choices=ATTACK_MODES,
        default="compact",
        help="Use a compact active-enemy scan or a DSL-like full slot scan during targeting.",
    )
    parser.add_argument("--json", action="store_true", help="Print compact JSON.")
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    config = HandwrittenTowerDefenseConfig(
        steps=args.steps,
        enemy_capacity=args.enemy_capacity,
        total_enemies=args.total_enemies,
        enemy_hp=args.enemy_hp,
        enemy_speed=args.enemy_speed,
        spawn_interval_frames=args.spawn_interval,
        fire_interval_frames=args.fire_interval,
        sim_step_seconds=args.sim_step_seconds,
        bullet_speed=args.bullet_speed,
        bullet_hit_radius=args.bullet_hit_radius,
        bullet_capacity=args.bullet_capacity,
        goal_escape_limit=args.goal_escape_limit,
        trace_steps=args.trace_steps,
        attack_mode=args.attack_mode,
        enable_projectiles=args.enable_projectiles,
    )
    result = run_handwritten_tower_defense(config)
    if args.json:
        print(json.dumps(result))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
