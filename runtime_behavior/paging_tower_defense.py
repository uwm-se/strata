"""Tower defense with demand paging, logged per step.

The enemy table is split into row-chunks. ``resident_frames`` is the number of
those chunks that may stay on the device. A kernel that needs a missing chunk
evicts the least-recently-used frame, and structural commit updates resident
frames in place. Omit the frame cap to keep the older incremental-residency run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from runtime_behavior.observe import (
    find_archetype,
    pages_touched_this_step,
    write_csv,
)
from strata.demos.tower_defense import dsl as td

PAGING_FIELDS = (
    "frame",
    "wall_step_s",
    "cumulative_wall_time_s",
    "active_enemies",
    "resident_pages",
    "enemy_resident_pages",
    "enemy_total_pages",
    "resident_frame_limit",
    "resident_bytes",
    "pages_touched",
    "pages_uploaded",
    "pages_evicted",
    "pages_transferred",
)

DEFAULT_CSV = Path(__file__).resolve().parent / "logs" / "tower_defense_paging.csv"


class _PagingProbe:
    """Peak residency during the step.

    Uploads and evictions are counted as they happen. With a frame cap the
    working set is still resident after the step; the peak is that cap once
    the live table no longer fits.
    """

    def __init__(self, world, enemy_id: int):
        self.world = world
        self.enemy_id = int(enemy_id)
        self.peak_pages = 0
        self.peak_enemy_pages = 0
        self.peak_bytes = 0
        self.uploaded = 0
        self.evicted = 0
        paging = world.paging
        upload = paging._upload_row_chunk
        evict = paging._evict_row_chunk
        ensure = paging.ensure_row_chunk_resident

        def wrapped_upload(arch, chunk_idx, *, step, stream=None):
            added = upload(arch, chunk_idx, step=step, stream=stream)
            if added:
                self.uploaded += 1
            self._note()
            return added

        def wrapped_evict(arch, chunk_idx, *, stream=None, count_eviction: bool = True):
            evict(arch, chunk_idx, stream=stream, count_eviction=count_eviction)
            self.evicted += 1

        def wrapped_ensure(arch, chunk_idx, *, step, stream=None):
            ensure(arch, chunk_idx, step=step, stream=stream)
            self._note()

        paging._upload_row_chunk = wrapped_upload
        paging._evict_row_chunk = wrapped_evict
        paging.ensure_row_chunk_resident = wrapped_ensure

    def reset(self) -> None:
        self.peak_pages = 0
        self.peak_enemy_pages = 0
        self.peak_bytes = 0
        self.uploaded = 0
        self.evicted = 0
        self._note()

    def _note(self) -> None:
        paging = self.world.paging
        pages = 0
        enemy_pages = 0
        for item in self.world.archetypes.values():
            chunks = getattr(item, "row_chunk_resident", None) or set()
            if chunks:
                pages += len(chunks)
            elif paging is not None and paging.chunk_rows_for(item) is None and getattr(item, "columns_gpu", None):
                pages += 1
            if int(item.id) == self.enemy_id:
                enemy_pages = len(chunks) if chunks else enemy_pages
        self.peak_pages = max(self.peak_pages, pages)
        self.peak_enemy_pages = max(self.peak_enemy_pages, enemy_pages)
        if paging is not None:
            self.peak_bytes = max(self.peak_bytes, int(paging._device_bytes))


def run(
    steps: int,
    csv_path: Path = DEFAULT_CSV,
    *,
    chunk_rows: int = 2048,
    budget_bytes: int | None = None,
    resident_frames: int | None = 8,
    enemy_capacity: int | None = None,
) -> dict:
    steps = int(steps)
    csv_path = Path(csv_path)
    if steps < 1:
        raise ValueError("steps must be positive")
    capacity = int(td.ENEMY_CAPACITY if enemy_capacity is None else enemy_capacity)
    frames = None if resident_frames is None else int(resident_frames)
    if frames is not None and frames < 0:
        raise ValueError("resident_frames must be >= 0")
    if frames == 0:
        frames = None
    bundle = td.create_tower_defense_executable(
        enemy_capacity=capacity,
        total_enemies=int(td.TOTAL_ENEMIES),
        goal_escape_limit=int(td.TOTAL_ENEMIES) + 1,
        paging_enabled=True,
        paging_automatic=True,
        paging_device_budget_bytes=budget_bytes,
        paging_resident_frames=frames,
        paging_chunk_rows=int(chunk_rows),
        storage_grow_enabled=False,
        compaction_every_n_steps=0,
        trace_steps=steps,
        attack_mode="path_index",
        tower_bullet_storage="buffer",
        row_scoped_commands=False,
    )
    exe = bundle["exe"]
    world = exe.world
    enemy = find_archetype(world, {"EnemyPosition", "EnemyHealth", "EnemyPath", "EnemySlot"})
    probe = _PagingProbe(world, int(enemy.id))
    enemy_total_pages = int(world.paging.row_chunk_count(enemy)) if world.paging.chunk_rows_for(enemy) else 1

    rows: list[dict] = []
    cumulative = 0.0
    completed = 0
    try:
        for frame in range(1, steps + 1):
            probe.reset()
            started = time.perf_counter()
            exe.step(1)
            wall_step_s = time.perf_counter() - started
            cumulative += wall_step_s
            completed = frame
            rows.append(
                {
                    "frame": frame,
                    "wall_step_s": wall_step_s,
                    "cumulative_wall_time_s": cumulative,
                    "active_enemies": 0,
                    "resident_pages": probe.peak_pages,
                    "enemy_resident_pages": probe.peak_enemy_pages,
                    "enemy_total_pages": enemy_total_pages,
                    "resident_frame_limit": 0 if frames is None else frames,
                    "resident_bytes": probe.peak_bytes,
                    "pages_touched": pages_touched_this_step(world),
                    "pages_uploaded": probe.uploaded,
                    "pages_evicted": probe.evicted,
                    "pages_transferred": probe.uploaded + probe.evicted,
                }
            )
    except Exception as exc:
        if rows:
            write_csv(csv_path, rows, PAGING_FIELDS)
        raise RuntimeError(f"tower defense paging failed on step {completed + 1}") from exc

    snapshot = exe.snapshot(buffers=("td_trace_alive",))
    alive = snapshot["buffers"]["td_trace_alive"].reshape(-1)
    for index, row in enumerate(rows):
        row["active_enemies"] = int(alive[index]) if index < alive.shape[0] else 0
    write_csv(csv_path, rows, PAGING_FIELDS)
    return {
        "demo": "tower_defense",
        "behavior": "paging",
        "steps": steps,
        "chunk_rows": int(chunk_rows),
        "budget_bytes": budget_bytes,
        "resident_frames": frames,
        "enemy_capacity": capacity,
        "enemy_total_pages": int(rows[-1]["enemy_total_pages"]) if rows else 0,
        "csv_path": str(csv_path),
    }


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Log tower-defense demand paging over simulation steps.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--chunk-rows", type=int, default=2048)
    parser.add_argument(
        "--resident-frames",
        type=int,
        default=8,
        help="Row-chunks kept on device. The live table beyond this cap is demand-paged. 0 keeps every live page.",
    )
    parser.add_argument(
        "--budget-bytes",
        type=int,
        default=None,
        help="Optional extra device byte budget. The frame cap is the paging policy.",
    )
    parser.add_argument("--enemy-capacity", type=int, default=None)
    args = parser.parse_args(argv)
    print(json.dumps(run(
        args.steps,
        args.csv,
        chunk_rows=args.chunk_rows,
        budget_bytes=args.budget_bytes,
        resident_frames=args.resident_frames,
        enemy_capacity=args.enemy_capacity,
    ), indent=2))


if __name__ == "__main__":
    main()
