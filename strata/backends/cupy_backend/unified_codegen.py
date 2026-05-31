"""Emit one CUDA translation unit that merges SystemIR + plan IR."""

from __future__ import annotations

import json
import re
from typing import Iterable, Sequence

from ...ir.memory_nodes import MemOpKind
from ...ir.nodes import SystemIR
from ...ir.storage_nodes import StorageOpKind
from .external_registry import resolve_external_bindings


def _archetype_label(arch) -> str:
    return "_".join(c.__name__ for c in arch.component_types)


def _device_helper_preamble() -> str:
    return "\n".join(
        [
            "/* --- Strata unified device helpers (memory + structural) --- */",
            "__device__ inline int strata_alloc_structural_slot(int* cmd_count, int* cmd_overflow, int capacity) {",
            "    int slot = atomicAdd(&cmd_count[0], 1);",
            "    if (slot >= capacity) {",
            "        atomicExch(&cmd_overflow[0], 1);",
            "        return -1;",
            "    }",
            "    return slot;",
            "}",
            "",
            "extern \"C\" __global__",
            "void strata_mem_copy_f32(float* dst, const float* src, const int n) {",
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            "    if (i < n) dst[i] = src[i];",
            "}",
            "",
            "extern \"C\" __global__",
            "void strata_mem_copy_i32(int* dst, const int* src, const int n) {",
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            "    if (i < n) dst[i] = src[i];",
            "}",
            "",
            "extern \"C\" __global__",
            "void strata_storage_grow_copy_f32(float* dst, const float* src, const int n) {",
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            "    if (i < n) dst[i] = src[i];",
            "}",
            "",
            "extern \"C\" __global__",
            "void strata_storage_grow_copy_i32(int* dst, const int* src, const int n) {",
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            "    if (i < n) dst[i] = src[i];",
            "}",
            "",
        ]
    )


def _extract_helper_functions(cuda_source: str) -> list[str]:
    """Pull top-level __device__ helper blocks from generated system CUDA."""
    blocks = []
    pattern = re.compile(
        r"(__device__\s+inline[\s\S]*?^\})",
        re.MULTILINE,
    )
    for match in pattern.finditer(cuda_source):
        block = match.group(1).strip()
        if "strata_alloc_structural_slot" in block:
            continue
        blocks.append(block)
    return blocks


def _kernel_name_for_system(system_ir: SystemIR, arch) -> str:
    if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
        return f"{system_ir.name}__{system_ir.device_domain}"
    return f"{system_ir.name}__arch_{_archetype_label(arch)}"


def _field_scalar_kind(world, field_key: str) -> str:
    if "." not in field_key:
        return "f32"
    comp_name, fname = field_key.split(".", 1)
    for comp_type, schema in world.component_schemas.items():
        if comp_type.__name__ == comp_name:
            for field_name, ftype in schema.fields:
                if field_name == fname:
                    return "i32" if ftype.c_type == "int" else "f32"
    return "f32"


def _mem_op_launch_entries(world, mem_ops: Iterable[dict]) -> list[dict]:
    entries = []
    for op in mem_ops:
        kind = op.get("kind")
        columns = op.get("columns", [])
        archetypes = op.get("archetypes") or []
        if not archetypes and columns:
            seen = set()
            for col in columns:
                aid = col.get("archetype_id")
                if aid in seen:
                    continue
                seen.add(aid)
                archetypes.append({"archetype_id": aid})
        if kind == MemOpKind.PREFETCH.value:
            for arch_ref in archetypes:
                entries.append(
                    {
                        "ir": "memory",
                        "kind": kind,
                        "cuda_kernel": "strata_mem_copy_table",
                        "archetype_id": arch_ref.get("archetype_id"),
                        "reason": op.get("reason", ""),
                        "host_followup": "paging.ensure_archetype_resident",
                    }
                )
        elif kind == MemOpKind.EVICT_COLD.value:
            entries.append(
                {
                    "ir": "memory",
                    "kind": kind,
                    "cuda_kernel": None,
                    "archetypes": archetypes,
                    "reason": op.get("reason", ""),
                    "host_only": "paging.evict_archetype_to_host (explicit budget only)",
                }
            )
        elif kind in {MemOpKind.PIN_ALL.value, MemOpKind.SYNC_STREAM.value}:
            entries.append(
                {
                    "ir": "memory",
                    "kind": kind,
                    "cuda_kernel": None,
                    "reason": op.get("reason", ""),
                    "host_only": f"paging.{kind}",
                }
            )
    return entries


def _storage_op_launch_entries(storage_ops: Iterable[dict]) -> list[dict]:
    entries = []
    for op in storage_ops:
        kind = op.get("kind")
        table = op.get("table", {})
        if kind == StorageOpKind.RESERVE.value:
            entries.append(
                {
                    "ir": "storage",
                    "kind": kind,
                    "cuda_kernel": None,
                    "table": table,
                    "host_only": "validate GPU SoA lengths == capacity",
                }
            )
        elif kind == StorageOpKind.ENSURE_SPAWN_ROOM.value:
            entries.append(
                {
                    "ir": "storage",
                    "kind": kind,
                    "cuda_kernel": None,
                    "table": table,
                    "host_only": "check live + pending <= capacity; record pressure",
                }
            )
        elif kind == StorageOpKind.GROW.value:
            entries.append(
                {
                    "ir": "storage",
                    "kind": kind,
                    "cuda_kernel": "strata_storage_grow_copy_f32|i32",
                    "table": table,
                    "host_pre": "grow_archetype_table realloc",
                    "host_post": "rebind columns_gpu pointers",
                    "device_phase": "copy min(old_live, new_cap) rows per column",
                }
            )
        elif kind == StorageOpKind.GROW_ENTITY_POOL.value:
            entries.append(
                {
                    "ir": "storage",
                    "kind": kind,
                    "cuda_kernel": None,
                    "host_only": "grow_entity_pool",
                }
            )
        else:
            entries.append({"ir": "storage", "kind": kind, "table": table})
    return entries


def build_unified_launch_ir(
    world,
    system_irs: Sequence[SystemIR],
    plan: dict,
) -> dict:
    """Merge SystemIR + memory + storage into one ordered launch IR."""
    systems_by_name = {ir.name: ir for ir in system_irs}
    init_storage = plan.get("storage_plan", {}).get("init_ops", [])
    if not init_storage:
        init_storage = plan.get("storage_init_ops_ir", [])

    program = {
        "version": 1,
        "description": "Merged Strata IR: init, stages (memory, systems, memory, storage, structural), per-step host ops",
        "init": _storage_op_launch_entries(init_storage),
        "stages": [],
    }

    for stage in plan.get("stages", []):
        stage_name = stage["name"]
        mem_plan = stage.get("memory_plan") or {}
        storage_plan = stage.get("storage_plan") or {}
        stage_entry = {
            "name": stage_name,
            "execution_domain": stage.get("execution_domain"),
            "before_compute": {
                "memory": _mem_op_launch_entries(world, mem_plan.get("mem_ops_before", [])),
                "storage": _storage_op_launch_entries(storage_plan.get("storage_ops_before", [])),
            },
            "compute": [],
            "after_compute": {
                "memory": _mem_op_launch_entries(world, mem_plan.get("mem_ops_after", [])),
                "storage": _storage_op_launch_entries(storage_plan.get("storage_ops_after_structural", [])),
            },
            "before_structural": {
                "memory": _mem_op_launch_entries(world, mem_plan.get("mem_ops_before_structural", [])),
                "storage": _storage_op_launch_entries(storage_plan.get("storage_ops_before_structural", [])),
            },
            "structural": {"cuda_kernel": "apply_structural"} if world.gpu_structural_mode else None,
        }

        for system_name in stage.get("system_names", []):
            system_ir = systems_by_name.get(system_name)
            if system_ir is None:
                continue
            if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
                stage_entry["compute"].append(
                    {
                        "ir": "system",
                        "name": system_name,
                        "operator": system_ir.operator,
                        "device_domain": system_ir.device_domain,
                        "cuda_kernel": _kernel_name_for_system(system_ir, None),
                    }
                )
                continue
            for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
                stage_entry["compute"].append(
                    {
                        "ir": "system",
                        "name": system_name,
                        "operator": system_ir.operator,
                        "query_archetype": _archetype_label(arch),
                        "archetype_id": int(arch.id),
                        "cuda_kernel": _kernel_name_for_system(system_ir, arch),
                    }
                )

        program["stages"].append(stage_entry)

    return program


def _comment_block(title: str, payload: dict) -> str:
    body = json.dumps(payload, indent=2)
    lines = [f"/* {title}", *[f" * {line}" for line in body.splitlines()], " */"]
    return "\n".join(lines)


def _rename_kernel_entry_point(cuda_source: str, old_name: str, new_name: str) -> str:
    if old_name == new_name:
        return cuda_source
    return cuda_source.replace(f"void {old_name}(", f"void {new_name}(", 1)


def emit_unified_cuda_module(
    world,
    system_irs: Sequence[SystemIR],
    plan: dict,
) -> tuple[str, dict]:
    """Return (single .cu source, unified_launch_ir dict)."""
    from .codegen import build_dense_map_cuda_source
    from .structural import _emit_apply_kernel

    launch_ir = build_unified_launch_ir(world, system_irs, plan)
    sections: list[str] = [
        "/* Strata unified CUDA module: SystemIR + MemoryPlanIR + StoragePlanIR */",
        _comment_block("STRATA_UNIFIED_LAUNCH_IR v1", launch_ir),
        "",
        _device_helper_preamble(),
    ]

    seen_helpers: set[str] = set()
    helper_section: list[str] = ["/* --- SystemIR lowered helpers --- */"]

    kernel_section: list[str] = ["/* --- SystemIR __global__ kernels --- */"]

    for system_ir in system_irs:
        if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
            from .codegen import DeviceKernelLowerer
            from dataclasses import fields

            lowerer = DeviceKernelLowerer(system_ir, world)
            body_lines = lowerer.lower()
            helper_blocks = lowerer.helper_blocks()
            for block in helper_blocks:
                if block not in seen_helpers:
                    seen_helpers.add(block)
                    helper_section.append(block)
            buf_params = system_ir.buffer_params
            res_params = system_ir.resource_params
            arg_decls = ["const int n"]
            for pname, spec in buf_params:
                arg_decls.append(f"const int {pname}_dim0")
                if spec.ndim >= 2:
                    arg_decls.append(f"const int {pname}_dim1")
                arg_decls.append(f"{spec.scalar_type.c_type}* {pname}")
            for _pname, rcls in res_params:
                for rf in fields(rcls):
                    arg_decls.append(f"const {rf.type.c_type} {rf.name}")
            gate = "i == 0" if system_ir.device_domain == "scalar" else "i < n"
            kname = _kernel_name_for_system(system_ir, None)
            kernel_section.append(
                "\n".join(
                    [
                        'extern "C" __global__',
                        f"void {kname}(",
                        "    " + ",\n    ".join(arg_decls),
                        ") {",
                        "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
                        f"    if ({gate}) {{",
                        *[f"        {line}" for line in body_lines],
                        "    }",
                        "}",
                        "",
                    ]
                )
            )
            continue

        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            source, _uses_structural = build_dense_map_cuda_source(system_ir, arch, world)
            kname = _kernel_name_for_system(system_ir, arch)
            source = _rename_kernel_entry_point(source, system_ir.name, kname)
            for block in _extract_helper_functions(source):
                if block not in seen_helpers:
                    seen_helpers.add(block)
                    helper_section.append(block)
            kernel_body = source.split('extern "C" __global__', 1)[-1]
            kernel_section.append('extern "C" __global__' + kernel_body.rstrip() + "\n")

    sections.extend(helper_section)
    sections.extend(kernel_section)

    if world.gpu_structural_mode:
        structural = _emit_apply_kernel(world)
        sections.append("/* --- Structural apply (consumes command queue from SystemIR kernels) --- */")
        sections.append(structural)

    sections.append(
        "\n".join(
            [
                "/* --- Host-only plan ops (not __global__; executed by CuPy runtime before/after kernels above) --- */",
                "/* reserve | ensure_spawn_room | grow realloc | evict_cold | pin_all | sync_stream */",
                "/* See STRATA_UNIFIED_LAUNCH_IR JSON for exact ordering per stage. */",
            ]
        )
    )

    return "\n\n".join(sections) + "\n", launch_ir
