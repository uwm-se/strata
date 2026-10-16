from __future__ import annotations



import numpy as np



from .. import gpu_ops

from ...ir.storage_nodes import StoragePolicyIR, TableRef





def live_count(arch) -> int:

    if arch.live_count_gpu is not None:

        return int(arch.live_count_gpu.get()[0])

    return int(arch.size)





def pending_structural_count(world) -> int:

    cached = getattr(world, "_cached_pending_structural_count", None)

    if cached is not None:

        return int(cached)

    state = world.gpu_structural_state

    if not state or "cmd_count" not in state:

        return 0

    if "structural_pending" in state:

        return int(state["structural_pending"].get()[0])

    return int(state["cmd_count"].get()[0])





def required_entity_capacity(world, policy: StoragePolicyIR | None = None) -> int:

    total = 0

    for arch in world.archetypes.values():

        if arch.fixed_capacity and arch.capacity is not None:

            total += int(arch.capacity)

    if policy is not None and policy.entity_pool is not None:

        total = max(total, int(policy.entity_pool.initial_capacity))

    return max(total, int(world.gpu_entity_capacity or 0))





def compute_grow_capacity(world, arch, min_rows: int, table: TableRef, *, live=None, pending=None) -> int:

    old_cap = int(arch.capacity)

    if live is None:

        live = live_count(arch)

    if pending is None:

        pending = pending_structural_count(world)

    needed = max(int(min_rows), int(live) + int(pending), int(live) + 1)

    if needed <= old_cap:

        return old_cap



    factor = float(table.growth.growth_factor or 2.0)

    if factor < 1.0:

        factor = 2.0

    new_cap = max(needed, int(old_cap * factor))



    if table.max_capacity is not None:

        new_cap = min(new_cap, int(table.max_capacity))



    if new_cap <= old_cap:

        return old_cap

    return new_cap





def _resize_cpu_column(old: np.ndarray, new_cap: int, *, fill) -> np.ndarray:

    old_len = int(old.shape[0])

    new_cap = max(int(new_cap), old_len)

    if old.ndim == 1:

        out = np.empty((new_cap,), dtype=old.dtype)

        out[:old_len] = old

        if new_cap > old_len:

            out[old_len:] = fill

        return out

    out = np.empty((new_cap, *old.shape[1:]), dtype=old.dtype)

    out[:old_len] = old

    if new_cap > old_len:

        out[old_len:] = fill

    return out





def _grow_cpu_table(arch, new_cap: int) -> None:

    old_cap = int(arch.entity_ids_cpu.shape[0])

    arch.capacity = int(new_cap)

    arch.entity_ids_cpu = _resize_cpu_column(arch.entity_ids_cpu, new_cap, fill=np.int32(-1))

    for key, col in arch.columns_cpu.items():

        arch.columns_cpu[key] = _resize_cpu_column(col, new_cap, fill=0)





def _invalidate_paging_archetype(world, arch) -> None:

    paging = world.paging

    if paging is None:

        return

    paging.invalidate_archetype_page(arch)





def _grow_gpu_table(world, arch, new_cap: int) -> None:

    gpu_ops.device_synchronize()

    arch.entity_ids_gpu = gpu_ops.grow_column(arch.entity_ids_gpu, new_cap, fill_value=np.int32(-1))



    for key in list(arch.columns_cpu.keys()):

        col_gpu = arch.columns_gpu.get(key)

        if col_gpu is None:

            continue

        arch.columns_gpu[key] = gpu_ops.grow_column(col_gpu, new_cap, fill_value=0)

        arch.columns_cpu[key] = arch.columns_gpu[key].get()

    world.device_bind_generation = int(getattr(world, "device_bind_generation", 0)) + 1
    _invalidate_paging_archetype(world, arch)





def _upload_entity_index_slice(world, state, key: str, host, *, dtype, grow_fill=None):
    """Refresh one GPU entity-index column after host resize (paging-safe)."""
    host = np.ascontiguousarray(host)
    old = state.get(key)
    new_len = int(host.shape[0])
    if (
        old is not None
        and hasattr(old, "shape")
        and int(old.shape[0]) < new_len
        and grow_fill is not None
    ):
        state[key] = gpu_ops.grow_column(old, new_len, fill_value=grow_fill)
        return
    paging = world.paging
    if paging is not None and world.paging_config.enabled:
        state[key] = gpu_ops.upload_host_pageable(
            host, stream=paging.copy_stream, dtype=dtype
        )
    else:
        state[key] = gpu_ops.asarray(host, dtype=dtype)


def refresh_gpu_entity_index(world, policy: StoragePolicyIR | None = None) -> None:

    state = world.gpu_structural_state

    if not state:

        return

    idx = world.entity_index

    required = required_entity_capacity(world, policy)

    while len(idx.alive) < required:

        idx._grow()

    world.gpu_entity_capacity = len(idx.alive)

    gpu_ops.device_synchronize()

    _upload_entity_index_slice(
        world, state, "entity_alive", idx.alive, dtype=np.uint8, grow_fill=0
    )
    _upload_entity_index_slice(
        world, state, "entity_archetype", idx.archetype_id, dtype=np.int32, grow_fill=-1
    )
    _upload_entity_index_slice(
        world, state, "entity_row", idx.row, dtype=np.int32, grow_fill=-1
    )
    free_host = np.asarray(idx.free, dtype=np.int32)
    paging = world.paging
    if paging is not None and world.paging_config.enabled:
        state["free_entity_ids"] = gpu_ops.upload_host_pageable(
            free_host, stream=paging.copy_stream, dtype=np.int32
        )
        state["free_entity_count"] = gpu_ops.upload_host_pageable(
            np.asarray([len(idx.free)], dtype=np.int32),
            stream=paging.copy_stream,
            dtype=np.int32,
        )
        paging.copy_stream.synchronize()
    else:
        state["free_entity_ids"] = gpu_ops.asarray(free_host, dtype="int32")
        state["free_entity_count"] = gpu_ops.asarray([len(idx.free)], dtype="int32")





def grow_entity_pool(world, policy: StoragePolicyIR) -> dict:

    pool = policy.entity_pool

    if pool is None or not pool.growth.enabled:

        return {"grown": False, "reason": "entity_pool_not_growable"}

    required = required_entity_capacity(world, policy)

    old = len(world.entity_index.alive)

    if required <= old:

        return {"grown": False, "old_capacity": old, "new_capacity": old}

    refresh_gpu_entity_index(world, policy)

    new = len(world.entity_index.alive)

    return {"grown": new > old, "old_capacity": old, "new_capacity": new}





def grow_archetype_table(world, arch, min_rows: int, table: TableRef, *, live=None, pending=None) -> dict:

    if not arch.fixed_capacity or arch.capacity is None:

        return {"grown": False, "reason": "not_fixed_capacity"}



    old_cap = int(arch.capacity)

    new_cap = compute_grow_capacity(world, arch, min_rows, table, live=live, pending=pending)

    if new_cap <= old_cap:

        return {

            "grown": False,

            "archetype_id": int(arch.id),

            "signature": arch.signature,

            "old_capacity": old_cap,

            "new_capacity": old_cap,

            "live": live_count(arch),

        }



    _invalidate_paging_archetype(world, arch)

    _grow_cpu_table(arch, new_cap)

    if arch.entity_ids_gpu is not None:

        _grow_gpu_table(world, arch, new_cap)



    return {

        "grown": True,

        "archetype_id": int(arch.id),

        "signature": arch.signature,

        "old_capacity": old_cap,

        "new_capacity": new_cap,

        "live": live_count(arch),

        "capacity_policy": table.capacity_policy.value,

    }


