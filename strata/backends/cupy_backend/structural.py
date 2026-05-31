from __future__ import annotations

import numpy as np

from .. import gpu_ops
from ..gpu_ops import get_kernel


SPAWN_KIND = 1
DESTROY_KIND = 2
TRANSITION_KIND = 3

# apply_structural scan_mode: 0=full buffer, 1=row-scoped prefix only, 2=dynamic tail only
SCAN_FULL = 0
SCAN_FIXED = 1
SCAN_DYNAMIC = 2


def _sorted_archetypes(world):
    return sorted(world.archetypes.values(), key=lambda arch: arch.id)


def _payload_layout_for_signature(world, component_types):
    f32_fields = []
    i32_fields = []
    for comp_type in component_types:
        schema = world.component_schemas[comp_type]
        for fname, ftype in schema.fields:
            key = f"{comp_type.__name__}.{fname}"
            if ftype.c_type == "float":
                f32_fields.append((key, ftype.c_type))
            else:
                i32_fields.append((key, ftype.c_type))
    return {"f32_fields": f32_fields, "i32_fields": i32_fields}


def _uses_handwritten_structural_apply(world):
    return world.structural_spawn_budget_signature is not None


def archetype_uses_row_scoped_slots(world, arch) -> bool:
    if not getattr(world, "gpu_structural_row_scoped_commands", False):
        return False
    if uses_handwritten_indexed_slots(world, arch):
        return False
    capacity = int(arch.capacity or 0)
    if capacity <= 0:
        return False
    if getattr(arch, "growth_enabled", False):
        growable_max = int(getattr(world, "gpu_structural_row_scoped_growable_max", 0) or 0)
        if growable_max <= 0 or capacity > growable_max:
            return False
    return True


def uses_handwritten_indexed_slots(world, arch) -> bool:
    return bool(
        world.gpu_structural_indexed_commands
        and world.structural_spawn_budget_signature is not None
        and arch.fixed_capacity
    )


def rebuild_gpu_structural_row_slot_layout(world) -> None:
    bases = {}
    offset = 0
    for arch in _sorted_archetypes(world):
        if archetype_uses_row_scoped_slots(world, arch):
            bases[int(arch.id)] = int(offset)
            offset += int(arch.capacity or 0)
    world.gpu_structural_row_slot_bases = bases
    world.gpu_structural_global_cmd_base = int(offset)


def uses_row_scoped_command_buffer(world) -> bool:
    return bool(getattr(world, "gpu_structural_row_scoped_commands", False)) and int(
        getattr(world, "gpu_structural_global_cmd_base", 0) or 0
    ) > 0


def structural_command_scan_limit(world, *, dynamic_count: int) -> int:
    cap = int(world.gpu_structural_command_capacity)
    if uses_row_scoped_command_buffer(world):
        return min(cap, int(world.gpu_structural_global_cmd_base) + int(dynamic_count))
    return min(cap, int(dynamic_count))


def _row_scoped_region_end(world, arch) -> int:
    base = int(world.gpu_structural_row_slot_bases[int(arch.id)])
    if getattr(arch, "growth_enabled", False):
        if arch.live_count_gpu is not None:
            live = max(0, int(arch.live_count_gpu.get()[0]))
        else:
            live = max(0, int(arch.size))
        return base + min(int(arch.capacity), live)
    return base + int(arch.capacity)


def structural_apply_scan_bounds(world, stage, *, dynamic_count: int) -> tuple[int, int, bool]:
    """Return (scan_start, scan_end, reset_cmd_count) for one structural apply."""
    cmd_cap = int(world.gpu_structural_command_capacity)
    global_base = int(getattr(world, "gpu_structural_global_cmd_base", 0) or 0)

    if _uses_handwritten_structural_apply(world):
        return 0, cmd_cap, True

    if not uses_row_scoped_command_buffer(world):
        count = min(cmd_cap, int(dynamic_count))
        return 0, count, True

    if not getattr(world, "gpu_structural_split_apply_by_stage", False):
        end = min(cmd_cap, global_base + int(dynamic_count))
        return 0, end, True

    arch_ids = tuple(stage.get("structural_row_archetype_ids") or ()) if stage else ()
    if arch_ids:
        bases = world.gpu_structural_row_slot_bases
        scan_start = min(int(bases[int(arch_id)]) for arch_id in arch_ids)
        scan_end = max(_row_scoped_region_end(world, world.archetype_ids[int(arch_id)]) for arch_id in arch_ids)
        scan_end = min(cmd_cap, scan_end)
        return scan_start, scan_end, False

    scan_start = global_base
    scan_end = min(cmd_cap, global_base + int(dynamic_count))
    return scan_start, scan_end, True


def structural_queue_alloc_helper_lines(
    world,
    *,
    device_attr: str = "__device__ inline ",
) -> list[str]:
    """CUDA device helper: reserve structural command slots (atomic, warp, or block)."""
    allocation = getattr(world, "gpu_structural_allocation", "atomic")
    global_base = int(getattr(world, "gpu_structural_global_cmd_base", 0) or 0)
    cmd_cap = int(world.gpu_structural_command_capacity)
    dynamic_limit = max(0, cmd_cap - global_base)
    relative_limit = (
        f"slot >= {dynamic_limit}" if global_base > 0 else f"slot >= {cmd_cap}"
    )
    return_stmt = f"return {global_base} + slot;" if global_base > 0 else "return slot;"
    signature = (
        f"{device_attr}int strata_alloc_structural_slot("
        "int* cmd_count, int* cmd_overflow, int* structural_pending) {"
    )
    overflow_tail = [
        f"    if ({relative_limit}) {{",
        "        atomicExch(&cmd_overflow[0], 1);",
        "        return -1;",
        "    }",
        "    atomicExch(structural_pending, 1);",
        f"    {return_stmt}",
        "}",
    ]

    if allocation == "atomic":
        return [
            signature,
            "    int slot = atomicAdd(&cmd_count[0], 1);",
            *overflow_tail,
        ]

    if allocation == "warp":
        return [
            signature,
            "    unsigned int mask = __activemask();",
            "    int lane = threadIdx.x & 31;",
            "    int leader = __ffs(mask) - 1;",
            "    int active = __popc(mask);",
            "    int before = __popc(mask & ((1u << lane) - 1u));",
            "    int base = 0;",
            "    if (lane == leader) {",
            "        base = atomicAdd(&cmd_count[0], active);",
            "    }",
            "    base = __shfl_sync(mask, base, leader);",
            "    int slot = base + before;",
            *overflow_tail,
        ]

    if allocation == "block":
        # One atomicAdd per CUDA thread block; assumes blockDim.x <= 256 (8 warps).
        return [
            signature,
            "    unsigned int mask = __activemask();",
            "    int lane = threadIdx.x & 31;",
            "    int warp_id = threadIdx.x >> 5;",
            "    int leader = __ffs(mask) - 1;",
            "    int warp_active = __popc(mask);",
            "    int lane_offset = __popc(mask & ((1u << lane) - 1u));",
            "    __shared__ int strata_block_warp_active[8];",
            "    __shared__ int strata_block_slot_base;",
            "    if (lane == leader) {",
            "        strata_block_warp_active[warp_id] = warp_active;",
            "    }",
            "    __syncthreads();",
            "    if (threadIdx.x == 0) {",
            "        int block_active = 0;",
            "        int num_warps = (blockDim.x + 31) >> 5;",
            "        for (int w = 0; w < num_warps; ++w) {",
            "            block_active += strata_block_warp_active[w];",
            "        }",
            "        strata_block_slot_base = atomicAdd(&cmd_count[0], block_active);",
            "    }",
            "    __syncthreads();",
            "    int warp_prefix = 0;",
            "    if (lane == leader) {",
            "        for (int w = 0; w < warp_id; ++w) {",
            "            warp_prefix += strata_block_warp_active[w];",
            "        }",
            "    }",
            "    warp_prefix = __shfl_sync(mask, warp_prefix, leader);",
            "    int slot = strata_block_slot_base + warp_prefix + lane_offset;",
            *overflow_tail,
        ]

    raise ValueError(
        f"GPU structural allocation mode {allocation!r} does not use strata_alloc_structural_slot"
    )


def structural_layout(world):
    arch_layout = {}
    max_f32_payload = 0
    max_i32_payload = 0
    for arch in _sorted_archetypes(world):
        layout = _payload_layout_for_signature(world, arch.component_types)
        arch_layout[arch.id] = layout
        max_f32_payload = max(max_f32_payload, len(layout["f32_fields"]))
        max_i32_payload = max(max_i32_payload, len(layout["i32_fields"]))
    return {
        "arch_layout": arch_layout,
        "max_f32_payload": max_f32_payload,
        "max_i32_payload": max_i32_payload,
    }


def _host_to_device(world, host, *, dtype):
    host_arr = np.ascontiguousarray(host, dtype=dtype)
    paging = world.paging
    if paging is not None and world.paging_config.enabled:
        return gpu_ops.upload_host_pageable(
            host_arr, stream=paging.copy_stream, dtype=host_arr.dtype
        )
    return gpu_ops.asarray(host_arr, dtype=dtype)


def initialize_gpu_structural_state(world):
    if not world.gpu_structural_mode:
        return

    layout = structural_layout(world)
    command_capacity = int(world.gpu_structural_command_capacity)
    entity_capacity = int(world.gpu_entity_capacity)
    state = {
        "layout": layout,
        "cmd_count": gpu_ops.zeros((1,), dtype="int32"),
        "cmd_kind": gpu_ops.zeros((command_capacity,), dtype="int32"),
        "cmd_entity": gpu_ops.full((command_capacity,), -1, dtype="int32"),
        "cmd_dst_arch": gpu_ops.full((command_capacity,), -1, dtype="int32"),
        "cmd_payload_f32": gpu_ops.zeros((command_capacity, max(1, layout["max_f32_payload"])), dtype="float32"),
        "cmd_payload_i32": gpu_ops.zeros((command_capacity, max(1, layout["max_i32_payload"])), dtype="int32"),
        "cmd_overflow": gpu_ops.zeros((1,), dtype="int32"),
        "structural_pending": gpu_ops.zeros((1,), dtype="int32"),
        "free_entity_ids": _host_to_device(
            world, np.asarray(world.entity_index.free, dtype=np.int32), dtype=np.int32
        ),
        "free_entity_count": _host_to_device(
            world, np.asarray([len(world.entity_index.free)], dtype=np.int32), dtype=np.int32
        ),
        "entity_alive": _host_to_device(world, world.entity_index.alive, dtype=np.uint8),
        "entity_archetype": _host_to_device(world, world.entity_index.archetype_id, dtype=np.int32),
        "entity_row": _host_to_device(world, world.entity_index.row, dtype=np.int32),
    }
    if getattr(world, "gpu_structural_allocation", "atomic") == "prefix":
        prefix_capacity = max(
            command_capacity,
            entity_capacity,
            *(int(arch.capacity or 0) for arch in world.archetypes.values()),
        )
        state["emit_count"] = gpu_ops.zeros((prefix_capacity,), dtype="int32")
        state["emit_offset"] = gpu_ops.zeros((prefix_capacity,), dtype="int32")
        state["emit_capacity"] = int(prefix_capacity)
    if _uses_handwritten_structural_apply(world):
        state["spawn_budget_remaining"] = _host_to_device(
            world, np.asarray([2_147_483_647], dtype=np.int32), dtype=np.int32
        )
    if world.paging is not None:
        world.paging.copy_stream.synchronize()
    world.gpu_structural_state = state
    if getattr(world, "gpu_structural_row_scoped_commands", False):
        rebuild_gpu_structural_row_slot_layout(world)
        _ensure_command_capacity_for_row_scoped_layout(world)


def _ensure_command_capacity_for_row_scoped_layout(world) -> None:
    if not uses_row_scoped_command_buffer(world):
        return
    total_floor = int(world.gpu_structural_global_cmd_base) + 4096
    if int(world.gpu_structural_command_capacity) < total_floor:
        world.gpu_structural_command_capacity = total_floor


def clear_step_structural_state(world) -> None:
    """Reset per-step structural bookkeeping on device."""
    state = world.gpu_structural_state
    if not state:
        return
    state["structural_pending"][0] = 0
    if world.gpu_structural_indexed_commands or uses_row_scoped_command_buffer(world):
        state["cmd_kind"].fill(0)
        state["cmd_count"][0] = 0


def read_structural_pending(world) -> bool:
    state = world.gpu_structural_state
    if not state or "structural_pending" not in state:
        return False
    return int(state["structural_pending"].get()[0]) != 0


def _emit_remove_case(arch, world):
    lines = [
        f"case {arch.id}: {{",
        f"    int live = arch_{arch.id}_live_count[0];",
        "    if (src_row < 0 || src_row >= live) break;",
        "    int last_row = live - 1;",
        "    int moved_eid = arch_{id}_entity_ids[last_row];".format(id=arch.id),
        "    if (src_row != last_row) {",
        "        arch_{id}_entity_ids[src_row] = moved_eid;".format(id=arch.id),
    ]
    for comp_type in arch.component_types:
        schema = world.component_schemas[comp_type]
        for fname, _ftype in schema.fields:
            key = f"{comp_type.__name__}.{fname}"
            lines.append(f"        arch_{arch.id}_{key.replace('.', '_')}[src_row] = arch_{arch.id}_{key.replace('.', '_')}[last_row];")
    lines.extend(
        [
            "        entity_row[moved_eid] = src_row;",
            "    }",
            f"    arch_{arch.id}_entity_ids[last_row] = -1;",
        ]
    )
    for comp_type in arch.component_types:
        schema = world.component_schemas[comp_type]
        for fname, ftype in schema.fields:
            key = f"{comp_type.__name__}.{fname}".replace(".", "_")
            zero = "0.0f" if ftype.c_type == "float" else "0"
            lines.append(f"    arch_{arch.id}_{key}[last_row] = {zero};")
    lines.extend(
        [
            f"    arch_{arch.id}_live_count[0] = last_row;",
            "    break;",
            "}",
        ]
    )
    return lines


def _emit_spawn_case(arch, layout):
    lines = [
        f"case {arch.id}: {{",
        f"    int row = arch_{arch.id}_live_count[0];",
        f"    if (row >= arch_{arch.id}_capacity) {{ release_entity(entity_alive, entity_archetype, entity_row, free_entity_ids, free_entity_count, eid); break; }}",
        f"    arch_{arch.id}_live_count[0] = row + 1;",
        f"    arch_{arch.id}_entity_ids[row] = eid;",
    ]
    for idx, (key, c_type) in enumerate(layout["f32_fields"]):
        key_name = key.replace(".", "_")
        lines.append(f"    arch_{arch.id}_{key_name}[row] = cmd_payload_f32[(cmd_idx * MAX_F32_PAYLOAD) + {idx}];")
    for idx, (key, c_type) in enumerate(layout["i32_fields"]):
        key_name = key.replace(".", "_")
        cast = "(unsigned char)" if c_type == "unsigned char" else ""
        lines.append(
            f"    arch_{arch.id}_{key_name}[row] = {cast}cmd_payload_i32[(cmd_idx * MAX_I32_PAYLOAD) + {idx}];"
        )
    lines.extend(
        [
            "    entity_alive[eid] = 1;",
            f"    entity_archetype[eid] = {arch.id};",
            "    entity_row[eid] = row;",
            "    break;",
            "}",
        ]
    )
    return lines


def _emit_apply_kernel(world):
    from .cuda_dialect import device_helper_attr, kernel_header_lines, resolve, source_banner

    layout = structural_layout(world)
    dialect = resolve(world)
    dev = device_helper_attr(dialect)
    helper_lines = [
        f"{dev} int alloc_entity(int* free_entity_ids, int* free_entity_count) {{",
        "    int old = atomicSub(&free_entity_count[0], 1);",
        "    if (old <= 0) {",
        "        atomicAdd(&free_entity_count[0], 1);",
        "        return -1;",
        "    }",
        "    return free_entity_ids[old - 1];",
        "}",
        f"{dev} void release_entity(unsigned char* entity_alive, int* entity_archetype, int* entity_row, int* free_entity_ids, int* free_entity_count, int eid) {{",
        "    entity_alive[eid] = 0;",
        "    entity_archetype[eid] = -1;",
        "    entity_row[eid] = -1;",
        "    int slot = atomicAdd(&free_entity_count[0], 1);",
        "    free_entity_ids[slot] = eid;",
        "}",
    ]

    arg_decls = [
        "int* cmd_count",
        "int* cmd_kind",
        "int* cmd_entity",
        "int* cmd_dst_arch",
        "float* cmd_payload_f32",
        "int* cmd_payload_i32",
        "int* cmd_overflow",
        "int* structural_pending",
        "int apply_scan_start",
        "int apply_scan_end",
        "int apply_reset_cmd_count",
        "int* free_entity_ids",
        "int* free_entity_count",
        "unsigned char* entity_alive",
        "int* entity_archetype",
        "int* entity_row",
    ]
    if _uses_handwritten_structural_apply(world):
        arg_decls.append("int* spawn_budget_remaining")
    for arch in _sorted_archetypes(world):
        arg_decls.append(f"const int arch_{arch.id}_capacity")
        arg_decls.append(f"int* arch_{arch.id}_live_count")
        arg_decls.append(f"int* arch_{arch.id}_entity_ids")
        for comp_type in arch.component_types:
            schema = world.component_schemas[comp_type]
            for fname, ftype in schema.fields:
                key = f"{comp_type.__name__}.{fname}".replace(".", "_")
                arg_decls.append(f"{ftype.c_type}* arch_{arch.id}_{key}")

    emitter_arch_id = int(world.gpu_structural_emitter_archetype_id or 0)
    particle_arch = (
        world.archetypes.get(world.structural_spawn_budget_signature)
        if world.structural_spawn_budget_signature is not None
        else None
    )
    particle_arch_id = int(particle_arch.id) if particle_arch is not None else emitter_arch_id

    lines = [
        source_banner(dialect),
        f"#define MAX_F32_PAYLOAD {max(1, layout['max_f32_payload'])}",
        f"#define MAX_I32_PAYLOAD {max(1, layout['max_i32_payload'])}",
        *helper_lines,
        *kernel_header_lines(dialect, "apply_structural"),
        "    " + ",\n    ".join(arg_decls),
        ") {",
        "    if (blockIdx.x != 0 || threadIdx.x != 0) return;",
    ]
    if _uses_handwritten_structural_apply(world):
        lines.extend(
            [
                f"    int scan_limit = arch_{emitter_arch_id}_capacity + arch_{particle_arch_id}_live_count[0];",
                "    if (scan_limit < 0) { scan_limit = 0; }",
                "    for (int pass = 0; pass < 2; ++pass) {",
                "    for (int cmd_idx = 0; cmd_idx < scan_limit; ++cmd_idx) {",
            ]
        )
    elif uses_row_scoped_command_buffer(world):
        cmd_cap = int(world.gpu_structural_command_capacity)
        lines.extend(
            [
                f"    int cmd_cap = {cmd_cap};",
                "    int scan_start = apply_scan_start;",
                "    int scan_end = apply_scan_end;",
                "    if (scan_start < 0) { scan_start = 0; }",
                f"    if (scan_end > cmd_cap) {{ scan_end = cmd_cap; }}",
                "    if (scan_end < scan_start) { scan_end = scan_start; }",
                "    for (int cmd_idx = scan_start; cmd_idx < scan_end; ++cmd_idx) {",
            ]
        )
    else:
        cmd_cap = int(world.gpu_structural_command_capacity)
        lines.extend(
            [
                f"    int cmd_cap = {cmd_cap};",
                "    int scan_start = apply_scan_start;",
                "    int scan_end = apply_scan_end;",
                "    if (scan_start < 0) { scan_start = 0; }",
                f"    if (scan_end > cmd_cap) {{ scan_end = cmd_cap; }}",
                "    if (scan_end < scan_start) { scan_end = scan_start; }",
                "    for (int cmd_idx = scan_start; cmd_idx < scan_end; ++cmd_idx) {",
            ]
        )
    if _uses_handwritten_structural_apply(world):
        lines.extend(
            [
                "        int kind = cmd_kind[cmd_idx];",
                "        if (kind == 0) continue;",
                "        if (pass == 0 && kind == 1) continue;",
                "        if (pass == 1 && kind != 1) continue;",
                "        if (pass == 1 && kind == 1 && spawn_budget_remaining[0] <= 0) continue;",
                "        int eid = cmd_entity[cmd_idx];",
                "        int dst_arch = cmd_dst_arch[cmd_idx];",
            ]
        )
    else:
        lines.extend(
            [
                "        int kind = cmd_kind[cmd_idx];",
                "        if (kind == 0) continue;",
                "        int eid = cmd_entity[cmd_idx];",
                "        int dst_arch = cmd_dst_arch[cmd_idx];",
            ]
        )
    lines.extend(
        [
            "        if (kind == 2) {",
            "            if (eid < 0 || !entity_alive[eid]) continue;",
            "            int src_arch = entity_archetype[eid];",
            "            int src_row = entity_row[eid];",
            "            switch (src_arch) {",
        ]
    )
    for arch in _sorted_archetypes(world):
        lines.extend(f"                {line}" for line in _emit_remove_case(arch, world))
    lines.extend(
        [
            "                default: break;",
            "            }",
            "            release_entity(entity_alive, entity_archetype, entity_row, free_entity_ids, free_entity_count, eid);",
            "            continue;",
            "        }",
            "        if (kind == 3) {",
            "            if (eid < 0 || !entity_alive[eid]) continue;",
            "            int src_arch = entity_archetype[eid];",
            "            int src_row = entity_row[eid];",
            "            switch (src_arch) {",
        ]
    )
    for arch in _sorted_archetypes(world):
        lines.extend(f"                {line}" for line in _emit_remove_case(arch, world))
    lines.extend(
        [
            "                default: break;",
            "            }",
            "        }",
        "        if (kind == 1) {",
            ]
        )
    if _uses_handwritten_structural_apply(world):
        lines.extend(
            [
                "            atomicSub(&spawn_budget_remaining[0], 1);",
                "            eid = alloc_entity(free_entity_ids, free_entity_count);",
                "            if (eid < 0) continue;",
            ]
        )
    else:
        lines.extend(
            [
                "            eid = alloc_entity(free_entity_ids, free_entity_count);",
                "            if (eid < 0) continue;",
            ]
        )
    lines.extend(["        }", "        switch (dst_arch) {"])
    for arch in _sorted_archetypes(world):
        lines.extend(f"            {line}" for line in _emit_spawn_case(arch, layout["arch_layout"][arch.id]))
    lines.extend(
        [
            "            default:",
            "                if (kind == 1) release_entity(entity_alive, entity_archetype, entity_row, free_entity_ids, free_entity_count, eid);",
            "                break;",
            "        }",
            "    }",
        ]
    )
    if _uses_handwritten_structural_apply(world):
        lines.append("    }")
    if not _uses_handwritten_structural_apply(world):
        lines.extend(
            [
                "    for (int cmd_idx = scan_start; cmd_idx < scan_end; ++cmd_idx) {",
                "        cmd_kind[cmd_idx] = 0;",
                "    }",
                "    if (apply_reset_cmd_count != 0) {",
                "        cmd_count[0] = 0;",
                "    }",
                "    cmd_overflow[0] = 0;",
                "    structural_pending[0] = 0;",
                "}",
            ]
        )
        return "\n".join(lines)
    lines.extend(
        [
            "    cmd_count[0] = 0;",
            "    cmd_overflow[0] = 0;",
            "    structural_pending[0] = 0;",
            "}",
        ]
    )
    return "\n".join(lines)


def _sync_live_from_gpu(world):
    for arch in _sorted_archetypes(world):
        if arch.live_count_gpu is not None:
            arch.size = int(arch.live_count_gpu.get()[0])


def _sync_live_to_gpu(world):
    for arch in _sorted_archetypes(world):
        if arch.live_count_gpu is not None:
            arch.live_count_gpu[0] = int(arch.size)


def _host_swap_remove(arch, src_row: int, entity_row, entity_archetype) -> None:
    live = int(arch.size)
    if src_row < 0 or src_row >= live:
        return
    last_row = live - 1
    entity_ids = arch.entity_ids_cpu
    moved_eid = int(entity_ids[last_row])
    if src_row != last_row:
        entity_ids[src_row] = moved_eid
        for key in arch.columns_cpu:
            col = arch.columns_cpu[key]
            col[src_row] = col[last_row]
        entity_row[moved_eid] = src_row
    entity_ids[last_row] = -1
    for key, col in arch.columns_cpu.items():
        col[last_row] = 0.0 if col.dtype == np.float32 else 0
    arch.size = last_row


def _host_spawn(arch, eid: int, layout, cmd_idx: int, payload_f32, payload_i32, entity_alive, entity_archetype, entity_row) -> bool:
    row = int(arch.size)
    if row >= int(arch.capacity):
        return False
    arch.size = row + 1
    arch.entity_ids_cpu[row] = int(eid)
    for idx, (key, _c_type) in enumerate(layout["f32_fields"]):
        arch.columns_cpu[key][row] = float(payload_f32[cmd_idx, idx])
    for idx, (key, c_type) in enumerate(layout["i32_fields"]):
        value = int(payload_i32[cmd_idx, idx])
        if c_type == "unsigned char":
            value = value & 0xFF
        arch.columns_cpu[key][row] = value
    entity_alive[eid] = 1
    entity_archetype[eid] = int(arch.id)
    entity_row[eid] = row
    return True


def apply_structural_on_host(
    world,
    *,
    spawn_budget=None,
    scan_start: int = 0,
    scan_end: int | None = None,
    reset_cmd_count: bool = True,
) -> None:
    """Apply structural commands on host SoA when row-chunk paging avoids full GPU tables."""
    if _uses_handwritten_structural_apply(world):
        raise NotImplementedError("Host structural apply is not implemented for handwritten-equivalence mode")

    state = world.gpu_structural_state
    layout = structural_layout(world)
    _sync_live_from_gpu(world)

    slot_cap = int(state["cmd_kind"].shape[0])
    reported = int(state["cmd_count"].get()[0])
    if scan_end is None:
        scan_end = structural_command_scan_limit(world, dynamic_count=reported)
    scan_start = max(0, int(scan_start))
    scan_end = min(slot_cap, int(scan_end))
    cmd_kind = state["cmd_kind"].get()
    cmd_entity = state["cmd_entity"].get()
    cmd_dst_arch = state["cmd_dst_arch"].get()
    payload_f32 = state["cmd_payload_f32"].get()
    payload_i32 = state["cmd_payload_i32"].get()
    entity_alive = state["entity_alive"].get()
    entity_archetype = state["entity_archetype"].get()
    entity_row = state["entity_row"].get()
    free_ids = state["free_entity_ids"].get()
    free_count = int(state["free_entity_count"].get()[0])

    arch_by_id = {int(arch.id): arch for arch in _sorted_archetypes(world)}
    touched = set()

    def alloc_entity() -> int:
        nonlocal free_count
        if free_count <= 0:
            return -1
        free_count -= 1
        return int(free_ids[free_count])

    def release_entity(eid: int) -> None:
        nonlocal free_count
        entity_alive[eid] = 0
        entity_archetype[eid] = -1
        entity_row[eid] = -1
        if free_count >= free_cap:
            return
        free_ids[free_count] = int(eid)
        free_count += 1

    max_f32 = max(1, layout["max_f32_payload"])
    max_i32 = max(1, layout["max_i32_payload"])

    free_cap = int(free_ids.shape[0])
    for cmd_idx in range(scan_start, scan_end):
        kind = int(cmd_kind[cmd_idx])
        if kind == 0:
            continue
        eid = int(cmd_entity[cmd_idx])
        dst_arch_id = int(cmd_dst_arch[cmd_idx])

        if kind == DESTROY_KIND:
            if eid < 0 or eid >= entity_alive.shape[0] or not entity_alive[eid]:
                continue
            src_arch = arch_by_id.get(int(entity_archetype[eid]))
            if src_arch is not None:
                _host_swap_remove(src_arch, int(entity_row[eid]), entity_row, entity_archetype)
                touched.add(int(src_arch.id))
            release_entity(eid)
            continue

        if kind == TRANSITION_KIND:
            if eid < 0 or eid >= entity_alive.shape[0] or not entity_alive[eid]:
                continue
            src_arch = arch_by_id.get(int(entity_archetype[eid]))
            if src_arch is not None:
                _host_swap_remove(src_arch, int(entity_row[eid]), entity_row, entity_archetype)
                touched.add(int(src_arch.id))

        if kind not in (SPAWN_KIND, TRANSITION_KIND):
            continue

        if kind == SPAWN_KIND:
            eid = alloc_entity()
            if eid < 0:
                continue

        dst_arch = arch_by_id.get(dst_arch_id)
        if dst_arch is None:
            if kind == SPAWN_KIND:
                release_entity(eid)
            continue
        arch_layout = layout["arch_layout"][dst_arch.id]
        arch_layout = {
            "f32_fields": arch_layout["f32_fields"],
            "i32_fields": arch_layout["i32_fields"],
            "max_f32": max_f32,
            "max_i32": max_i32,
        }
        if not _host_spawn(
            dst_arch,
            eid,
            arch_layout,
            cmd_idx,
            payload_f32,
            payload_i32,
            entity_alive,
            entity_archetype,
            entity_row,
        ):
            if kind == SPAWN_KIND:
                release_entity(eid)
        else:
            touched.add(int(dst_arch.id))

    if uses_row_scoped_command_buffer(world):
        state["cmd_kind"][scan_start:scan_end] = 0
        if reset_cmd_count:
            state["cmd_count"][0] = 0
    else:
        state["cmd_count"][0] = 0
    state["cmd_overflow"][0] = 0
    state["structural_pending"][0] = 0
    state["free_entity_count"][0] = int(free_count)
    state["free_entity_ids"].set(free_ids)
    state["entity_alive"].set(entity_alive)
    state["entity_archetype"].set(entity_archetype)
    state["entity_row"].set(entity_row)
    _sync_live_to_gpu(world)

    paging = world.paging
    if paging is not None:
        for arch_id in touched:
            arch = world.archetype_ids.get(int(arch_id))
            if arch is not None:
                paging.invalidate_archetype_gpu_residency(arch)


def emit_structural_apply_op(world):
    if not world.gpu_structural_mode:
        return None

    from .cuda_dialect import resolve

    apply_source = _emit_apply_kernel(world)
    kernel = get_kernel(apply_source, "apply_structural", warm=True, dialect=resolve(world).value)

    def op(
        world_,
        *,
        spawn_budget=None,
        scan_start: int = 0,
        scan_end: int = 0,
        reset_cmd_count: bool = True,
    ):
        paging = world_.paging
        if paging is not None and paging.uses_host_structural_apply():
            apply_structural_on_host(
                world_,
                spawn_budget=spawn_budget,
                scan_start=scan_start,
                scan_end=scan_end,
                reset_cmd_count=reset_cmd_count,
            )
            return
        if paging is not None:
            paging.ensure_world_archetypes_resident(step=world_.sim_step, structural=True)
        state = world_.gpu_structural_state
        if spawn_budget is not None and _uses_handwritten_structural_apply(world_):
            state["spawn_budget_remaining"][0] = int(spawn_budget)
        args = [
            state["cmd_count"],
            state["cmd_kind"],
            state["cmd_entity"],
            state["cmd_dst_arch"],
            state["cmd_payload_f32"].ravel(),
            state["cmd_payload_i32"].ravel(),
            state["cmd_overflow"],
            state["structural_pending"],
            int(scan_start),
            int(scan_end),
            1 if reset_cmd_count else 0,
            state["free_entity_ids"],
            state["free_entity_count"],
            state["entity_alive"],
            state["entity_archetype"],
            state["entity_row"],
        ]
        if _uses_handwritten_structural_apply(world_):
            args.append(state["spawn_budget_remaining"])
        for arch in _sorted_archetypes(world_):
            args.append(int(arch.capacity))
            args.append(arch.live_count_gpu)
            args.append(arch.entity_ids_gpu)
            for comp_type in arch.component_types:
                schema = world_.component_schemas[comp_type]
                for fname, _ftype in schema.fields:
                    key = f"{comp_type.__name__}.{fname}"
                    if key not in arch.columns_gpu:
                        raise RuntimeError(
                            f"Structural apply requires archetype {arch.signature!r} on device; "
                            f"missing column {key!r} (paging residency bug)"
                        )
                    args.append(arch.columns_gpu[key])
        kernel((1,), (1,), tuple(args))

    return op
