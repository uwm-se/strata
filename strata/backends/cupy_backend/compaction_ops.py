from __future__ import annotations

from typing import Optional

import numpy as np

from .. import gpu_ops
from ...core.column import Residency
from .grow_table import _invalidate_paging_archetype


def _sync_live_from_gpu(arch) -> int:
    if arch.live_count_gpu is not None:
        live = int(arch.live_count_gpu.get()[0])
        arch.size = live
        return live
    return int(arch.size)


def _sync_live_to_gpu(arch) -> None:
    if arch.live_count_gpu is not None:
        arch.live_count_gpu[0] = int(arch.size)


def _entity_row_host(world) -> Optional[np.ndarray]:
    state = world.gpu_structural_state
    if not state or "entity_row" not in state:
        return None
    return state["entity_row"].get()


def flush_archetype_to_host(world, arch) -> None:
    """Paging-aware GPU→host refresh (row chunks, column pages, full SoA)."""
    paging = world.paging
    if paging is not None and paging._use_row_chunks(arch):
        paging.release_row_chunks(arch)
    elif paging is not None:
        for chunk_idx in list(getattr(arch, "row_chunk_resident", set())):
            paging._evict_row_chunk(arch, int(chunk_idx))

    if arch.entity_ids_gpu is not None:
        arch.entity_ids_cpu = np.array(arch.entity_ids_gpu.get(), copy=True)
    for key, gpu in list(arch.columns_gpu.items()):
        if gpu is not None:
            arch.columns_cpu[key] = np.array(gpu.get(), copy=True)
            arch.column(key).residency = Residency.HOST


def _clear_tail_slots(arch, *, from_row: int) -> None:
    cap = int(arch.capacity or 0)
    if from_row >= cap:
        return
    arch.entity_ids_cpu[from_row:cap] = -1
    for col in arch.columns_cpu.values():
        if col.dtype == np.float32:
            col[from_row:cap] = 0.0
        else:
            col[from_row:cap] = 0


def compact_holes_in_live_prefix(arch, entity_row: Optional[np.ndarray]) -> int:
    """Pack valid rows into ``[0, live)`` and drop interior entity_id holes."""
    entity_ids = arch.entity_ids_cpu
    live = int(arch.size)
    write = 0
    moves = 0
    for read in range(live):
        eid = int(entity_ids[read])
        if eid < 0:
            continue
        if write != read:
            entity_ids[write] = eid
            for col in arch.columns_cpu.values():
                col[write] = col[read]
            moves += 1
        if entity_row is not None:
            entity_row[eid] = write
        write += 1
    holes = live - write
    arch.size = write
    _clear_tail_slots(arch, from_row=write)
    return holes


def _shrink_cpu_table(arch, new_cap: int) -> None:
    new_cap = int(new_cap)
    arch.capacity = new_cap
    arch.entity_ids_cpu = np.array(arch.entity_ids_cpu[:new_cap], copy=True)
    for key in list(arch.columns_cpu.keys()):
        arch.columns_cpu[key] = np.array(arch.columns_cpu[key][:new_cap], copy=True)


def _push_host_to_gpu(world, arch) -> None:
    paging = world.paging
    if paging is not None and paging._use_row_chunks(arch):
        paging.invalidate_archetype_gpu_residency(arch)
        return

    if paging is not None and world.paging_config.enabled:
        paging.invalidate_archetype_gpu_residency(arch)
        gpu_ops.device_synchronize()
        step = int(getattr(world, "sim_step", 0))
        paging.materialize_full_archetype_on_gpu(
            arch, step=step, stream=paging.copy_stream
        )
        paging.copy_stream.synchronize()
        return

    _invalidate_paging_archetype(world, arch)
    gpu_ops.device_synchronize()

    if arch.fixed_capacity:
        arch.entity_ids_gpu = gpu_ops.asarray(arch.entity_ids_cpu)
        arch.columns_gpu = {
            key: gpu_ops.asarray(arr) for key, arr in arch.columns_cpu.items()
        }
        for key in arch.columns_cpu:
            arch.column(key).residency = Residency.DEVICE
        world.device_bind_generation = int(getattr(world, "device_bind_generation", 0)) + 1


def compact_archetype(world, arch, policy) -> dict:
    """Hole compaction, optional capacity shrink, and paging-aware host/GPU sync."""
    summary = {
        "archetype_id": int(arch.id),
        "holes_removed": 0,
        "shrunk": False,
        "old_capacity": int(arch.capacity or 0),
        "new_capacity": int(arch.capacity or 0),
        "live": int(arch.size),
    }
    if not arch.fixed_capacity or arch.live_count_gpu is None:
        return summary

    live_before = _sync_live_from_gpu(arch)
    flush_archetype_to_host(world, arch)

    entity_row = _entity_row_host(world)
    holes = compact_holes_in_live_prefix(arch, entity_row)
    summary["holes_removed"] = int(holes)
    summary["live"] = int(arch.size)
    if entity_row is not None and world.gpu_structural_state is not None:
        world.gpu_structural_state["entity_row"].set(entity_row)

    target_cap = policy.shrink_target_capacity(
        live=int(arch.size),
        capacity=int(arch.capacity or 0),
        max_capacity=getattr(arch, "max_capacity", None),
        max_shrink_capacity=int(getattr(world, "implicit_grow_max_initial_rows", 1 << 20)),
    )
    if target_cap is not None:
        _shrink_cpu_table(arch, target_cap)
        summary["shrunk"] = True
        summary["new_capacity"] = int(target_cap)

    _sync_live_to_gpu(arch)
    _push_host_to_gpu(world, arch)
    return summary


def compact_archetype_live_prefix(world, arch, policy) -> dict:
    """Backward-compatible entry used by storage IR and scheduled compaction."""
    return compact_archetype(world, arch, policy)


def run_scheduled_compaction(world, policy, step: int) -> int:
    compacted = 0
    for arch in world.archetypes.values():
        if not arch.fixed_capacity:
            continue
        live = int(arch.live_count_gpu.get()[0]) if arch.live_count_gpu is not None else int(arch.size)
        cap = int(arch.capacity or 0)
        if not policy.should_compact(step, live=live, capacity=cap):
            continue
        compact_archetype(world, arch, policy)
        compacted += 1
    return compacted
