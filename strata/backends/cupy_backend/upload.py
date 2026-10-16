import numpy as np

from .. import gpu_ops
from .paging import PagingManager
from .structural import initialize_gpu_structural_state


def _attach_paging(world):
    cfg = world.paging_config
    if not cfg.enabled:
        world.paging = None
        return
    world.paging = PagingManager(
        world,
        device_budget_bytes=cfg.resolved_budget(),
        resident_frames=cfg.resident_frames,
        pin_host=cfg.pin_host,
        automatic=cfg.automatic,
        headroom_bytes=cfg.headroom_bytes,
    )


def upload_world(world):
    lazy_columns = world.paging_config.lazy_columns_at_upload()
    pending_live_count = []

    for arch in world.archetypes.values():
        arch.world = world
        if lazy_columns:
            arch.columns_gpu = {}
            arch.entity_ids_gpu = None
        else:
            arch.entity_ids_gpu = gpu_ops.asarray(arch.entity_ids_cpu)
            for key, arr in arch.columns_cpu.items():
                arch.columns_gpu[key] = gpu_ops.asarray(arr)
        if arch.fixed_capacity:
            if lazy_columns:
                pending_live_count.append(arch)
            else:
                arch.live_count_gpu = gpu_ops.asarray([arch.size], dtype="int32")

    for _, grid in world.grids.items():
        grid["gpu"] = gpu_ops.asarray(grid["cpu"])
        if grid.get("double_buffer"):
            grid["gpu_b"] = gpu_ops.asarray(grid["cpu_b"])

    for name, arr in world.buffers_cpu.items():
        world.buffers_gpu[name] = gpu_ops.asarray(arr)

    _attach_paging(world)
    initialize_gpu_structural_state(world)
    if pending_live_count:
        stream = world.paging.copy_stream if world.paging is not None else None
        for arch in pending_live_count:
            host_live = np.asarray([arch.size], dtype=np.int32)
            if stream is not None:
                arch.live_count_gpu = gpu_ops.upload_host_pageable(
                    host_live, stream=stream, dtype=np.int32
                )
            else:
                arch.live_count_gpu = gpu_ops.asarray(host_live, dtype="int32")
        if stream is not None:
            stream.synchronize()
    for arch in world.archetypes.values():
        arch.row_chunk_gpu = {}
        arch.row_chunk_resident = set()
    world.device_bind_generation = int(getattr(world, "device_bind_generation", 0)) + 1
    return world
