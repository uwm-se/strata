from dataclasses import asdict, is_dataclass

from .. import gpu_ops


def _serialize_resource(res):
    if is_dataclass(res):
        return asdict(res)
    return dict(vars(res))


def _arch_live_count(arch):
    if arch.fixed_capacity and arch.live_count_gpu is not None:
        return int(arch.live_count_gpu.get()[0])
    return int(arch.size)


def _snapshot_archetype(world, arch):
    live_count = _arch_live_count(arch)
    if arch.entity_ids_gpu is None:
        if world.paging is not None:
            world.paging.evict_archetype_to_host(arch)
        return {
            "entity_ids": arch.entity_ids_cpu[:live_count],
            "columns": {key: values[:live_count] for key, values in arch.columns_cpu.items()},
        }
    return {
        "entity_ids": arch.entity_ids_gpu.get()[:live_count],
        "columns": {key: values.get()[:live_count] for key, values in arch.columns_gpu.items()},
    }


def snapshot_world(world, *, archetypes=None, buffers=None, grids=None, resources=False, entity_index=False):
    out = {"grids": {}, "archetypes": {}, "buffers": {}, "resources": {}}

    if grids:
        for name in grids:
            if name not in world.grids:
                raise ValueError(f"Unknown grid requested for snapshot: {name}")
            out["grids"][name] = world.grids[name]["gpu"].get()

    if archetypes:
        for signature in archetypes:
            if signature not in world.archetypes:
                raise ValueError(f"Unknown archetype requested for snapshot: {signature}")
            out["archetypes"][signature] = _snapshot_archetype(world, world.archetypes[signature])

    if buffers:
        for name in buffers:
            if name not in world.buffers_gpu:
                raise ValueError(f"Unknown buffer requested for snapshot: {name}")
            out["buffers"][name] = world.buffers_gpu[name].get()

    if resources:
        for res_type, res in world.resources.items():
            out["resources"][res_type.__name__] = _serialize_resource(res)

    if entity_index and world.gpu_structural_mode and world.gpu_structural_state:
        state = world.gpu_structural_state
        out["entity_index"] = {
            "alive": state["entity_alive"].get(),
            "archetype_id": state["entity_archetype"].get(),
            "row": state["entity_row"].get(),
        }

    out["custom"] = out["buffers"]
    return out


def sync_world_to_cpu(world):
    for grid in world.grids.values():
        if grid["gpu"] is not None:
            grid["cpu"] = grid["gpu"].get()
        if grid.get("double_buffer") and grid.get("gpu_b") is not None:
            grid["cpu_b"] = grid["gpu_b"].get()

    for arch in world.archetypes.values():
        if arch.entity_ids_gpu is None and world.paging is not None:
            world.paging.evict_archetype_to_host(arch)
        if arch.fixed_capacity and arch.live_count_gpu is not None:
            arch.size = int(arch.live_count_gpu.get()[0])
        if arch.entity_ids_gpu is not None:
            entity_ids = arch.entity_ids_gpu.get()
            arch.entity_ids_cpu = entity_ids if not arch.fixed_capacity else entity_ids
        for key, arr in arch.columns_gpu.items():
            arch.columns_cpu[key] = arr.get()

    for name, arr in world.buffers_gpu.items():
        world.buffers_cpu[name] = arr.get()

    if world.gpu_structural_mode and world.gpu_structural_state:
        state = world.gpu_structural_state
        world.entity_index.alive = state["entity_alive"].get()
        world.entity_index.archetype_id = state["entity_archetype"].get()
        world.entity_index.row = state["entity_row"].get()


def download_world(world):
    return snapshot_world(
        world,
        grids=list(world.grids),
        archetypes=list(world.archetypes),
        buffers=list(world.buffers_gpu),
        resources=True,
        entity_index=True,
    )
