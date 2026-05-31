"""Shared helpers to serialize Strata IR and generated CUDA to disk."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

from strata.backends.cupy_backend.external_registry import resolve_external_bindings
from strata.frontend.decorators import DEVICE, MAP_ENTITIES
from strata.ir.builder import build_system_ir
from strata.ir.cuda_il_print import format_cuda_kernel, format_cuda_module
from strata.ir.il_print import format_function, format_module
from strata.ir.lower_to_strata_il import build_strata_module
from strata.ir.lower_to_strata_cuda_il import build_cuda_module
from strata.ir.memory_planner import build_memory_plan
from strata.ir.plan_serialize import dynamic_memory_plan_to_slim_record, memory_plan_to_slim_record
from strata.ir.storage_planner import build_dynamic_memory_plan
from strata.ir.nodes import SystemIR
from strata.sim import Simulation

# Multi-level IR layout (one directory per IR layer; no merged unified module by default).
LEVEL_SYSTEM_IR = "L1_system_ir"
LEVEL_STRATA_IL = "L1_5_strata_il"
LEVEL_STRATA_CUDA_IL = "L1_6_strata_cuda_il"
LEVEL_MEMORY_PLAN = "L2_memory_plan"
LEVEL_STORAGE_IR = "L3_storage_ir"
LEVEL_EXECUTION_PLAN = "L4_execution_plan"
LEVEL_CUDA = "L5_cuda"

IR_LEVELS = [
    {
        "level": 1,
        "id": "SystemIR",
        "directory": LEVEL_SYSTEM_IR,
        "description": "Per-@system compute IR: query, params, body_source, body_ast. Lowers to L5 CUDA.",
        "python_type": "strata.ir.nodes.SystemIR",
    },
    {
        "level": 15,
        "id": "StrataIL",
        "directory": LEVEL_STRATA_IL,
        "description": "SSA CFG opcode IR per system/archetype. Lowers to L1.6 Strata-CUDA-IL.",
        "python_type": "strata.ir.strata_il.StrataModuleIL",
    },
    {
        "level": 16,
        "id": "StrataCudaIL",
        "directory": LEVEL_STRATA_CUDA_IL,
        "description": "Device-shaped IR: SoA indexing, control flow, atomics, structural queue. Lowers to L5 CUDA.",
        "python_type": "strata.ir.strata_cuda_il.CudaModuleIL",
    },
    {
        "level": 2,
        "id": "MemoryPlanIR",
        "directory": LEVEL_MEMORY_PLAN,
        "description": "Archetype-table residency / paging (implicit demand or explicit budget). Runtime host ops.",
        "python_type": "strata.ir.memory_nodes.MemoryPlanIR",
    },
    {
        "level": 3,
        "id": "StoragePlanIR",
        "directory": LEVEL_STORAGE_IR,
        "description": "Table capacity: reserve, ensure_spawn_room, grow. Policy + per-stage ops.",
        "python_type": "strata.ir.storage_nodes.DynamicMemoryPlanIR",
    },
    {
        "level": 4,
        "id": "ExecutionPlan",
        "directory": LEVEL_EXECUTION_PLAN,
        "description": "Schedule groups linking L1–L3: stage order, system names, op counts.",
        "python_type": "compiled_plan (runtime bundle metadata)",
    },
    {
        "level": 5,
        "id": "CudaCodegen",
        "directory": LEVEL_CUDA,
        "description": "Generated device code lowered from L1.6 Strata-CUDA-IL (one .cu per kernel / archetype).",
        "python_type": "strata.backends.cupy_backend.codegen",
    },
]


def _archetype_label(arch) -> str:
    return "_".join(c.__name__ for c in arch.component_types)


def _query_record(query) -> dict | str | None:
    if query is None:
        return None
    if hasattr(query, "comps"):
        return {
            "kind": type(query).__name__,
            "components": [c.__name__ for c in query.comps],
        }
    return repr(query)


def serialize_system_ir(system_ir: SystemIR, world) -> dict:
    query_archetypes = resolve_external_bindings(system_ir, world)["query_archetypes"]
    return {
        "name": system_ir.name,
        "group": system_ir.group,
        "operator": system_ir.operator,
        "device_domain": system_ir.device_domain,
        "device_extent": system_ir.device_extent,
        "external_name": system_ir.external_name,
        "external_bindings": system_ir.external_bindings,
        "query": _query_record(system_ir.query),
        "matching_archetypes": [
            {"label": _archetype_label(arch), "id": int(arch.id), "signature": list(arch.signature)}
            for arch in query_archetypes
        ],
        "reads": [c.__name__ for c in system_ir.reads],
        "writes": [c.__name__ for c in system_ir.writes],
        "component_params": [{"name": name, "type": comp.__name__} for name, comp in system_ir.component_params],
        "resource_params": [{"name": name, "type": res.__name__} for name, res in system_ir.resource_params],
        "buffer_params": [
            {
                "name": name,
                "world_name": spec.world_name,
                "scalar_type": spec.scalar_type.name,
                "ndim": spec.ndim,
            }
            for name, spec in system_ir.buffer_params
        ],
        "body_source": ast.unparse(system_ir.body_ast),
        "body_ast": [ast.dump(stmt) for stmt in system_ir.body_ast],
    }


def _estimate_op_count(system_ir: SystemIR, world) -> int:
    if system_ir.operator == MAP_ENTITIES:
        return len(resolve_external_bindings(system_ir, world)["query_archetypes"])
    if system_ir.operator == DEVICE:
        if system_ir.device_domain == "entity_rows":
            return len(resolve_external_bindings(system_ir, world)["query_archetypes"])
        return 1
    if system_ir.operator == "external":
        return 1
    return 0


def build_compiled_plan_record(sim: Simulation, system_irs: Sequence[SystemIR]) -> dict:
    """Build the JSON-serializable compile plan without loading CuPy codegen."""
    world = sim.world_obj
    systems_by_group: dict[str, list] = {}
    for system_ir in system_irs:
        systems_by_group.setdefault(system_ir.group, []).append(system_ir)

    stages = []
    stage_specs = []
    for group_name in sim.schedule.ordered_groups(system_irs):
        group_systems = systems_by_group.get(group_name, [])
        op_count = sum(_estimate_op_count(system_ir, world) for system_ir in group_systems)
        stage_specs.append({"name": group_name, "execution_domain": "device"})
        stages.append(
            {
                "name": group_name,
                "execution_domain": "device",
                "system_names": [system_ir.name for system_ir in group_systems],
                "op_count": op_count,
            }
        )

    memory_plan_ir = build_memory_plan(world, tuple(system_irs), tuple(stage_specs))
    dm_plan = build_dynamic_memory_plan(world, tuple(system_irs), tuple(stage_specs))
    strata_il = build_strata_module(world, tuple(system_irs))
    cuda_il = build_cuda_module(world, tuple(system_irs))

    for stage, mem_stage, storage_stage in zip(stages, memory_plan_ir.stages, dm_plan.storage.stages):
        stage["memory_plan"] = mem_stage.to_record()
        stage["storage_plan"] = storage_stage.to_record()

    return {
        "stages": stages,
        "memory_plan": memory_plan_ir.to_record(),
        "memory_plan_slim": memory_plan_to_slim_record(memory_plan_ir),
        "dynamic_memory_plan": dm_plan.to_record(),
        "dynamic_memory_plan_slim": dynamic_memory_plan_to_slim_record(dm_plan),
        "storage_plan": dm_plan.storage.to_record(),
        "storage_policy": dm_plan.policy.to_record(),
        "compaction_plan": dm_plan.compaction.to_record(),
        "strata_il": strata_il.to_record(),
        "strata_il_module": strata_il,
        "strata_cuda_il": cuda_il.to_record(),
        "strata_cuda_il_module": cuda_il,
        "dynamic_memory_plan_ir": dm_plan,
    }


def serialize_compiled_plan(plan: dict) -> dict:
    stages = []
    for stage in plan["stages"]:
        stages.append(
            {
                "name": stage["name"],
                "execution_domain": stage["execution_domain"],
                "system_names": list(stage.get("system_names", [])),
                "op_count": len(stage.get("ops", [])),
                "memory_plan": stage.get("memory_plan"),
                "storage_plan": stage.get("storage_plan"),
                "mem_ops_before_count": len(stage.get("memory_plan", {}).get("mem_ops_before", [])),
                "mem_ops_after_count": len(stage.get("memory_plan", {}).get("mem_ops_after", [])),
                "mem_ops_before_structural_count": len(
                    stage.get("memory_plan", {}).get("mem_ops_before_structural", [])
                ),
                "storage_ops_before_count": len(stage.get("storage_plan", {}).get("storage_ops_before", [])),
                "storage_ops_before_structural_count": len(
                    stage.get("storage_plan", {}).get("storage_ops_before_structural", [])
                ),
                "storage_ops_after_structural_count": len(
                    stage.get("storage_plan", {}).get("storage_ops_after_structural", [])
                ),
            }
        )
    return {
        "stages": stages,
        "memory_plan": plan.get("memory_plan"),
        "memory_plan_slim": plan.get("memory_plan_slim"),
        "dynamic_memory_plan": plan.get("dynamic_memory_plan"),
        "dynamic_memory_plan_slim": plan.get("dynamic_memory_plan_slim"),
        "storage_plan": plan.get("storage_plan"),
        "storage_policy": plan.get("storage_policy"),
        "compaction_plan": plan.get("compaction_plan"),
        "strata_il": plan.get("strata_il"),
        "storage_init_ops_ir": (
            [op.to_record() for op in plan["dynamic_memory_plan_ir"].storage.init_ops]
            if plan.get("dynamic_memory_plan_ir") is not None
            else []
        ),
        "step_epilogue_ops_ir": (
            [op.to_record() for op in plan["dynamic_memory_plan_ir"].compaction.step_ops]
            if plan.get("dynamic_memory_plan_ir") is not None
            else []
        ),
    }


def _emit_apply_kernel(world):
    from strata.backends.cupy_backend.structural import _emit_apply_kernel as emit

    return emit(world)


def write_cuda_bundle(
    *,
    out_dir: Path,
    system_irs: Sequence[SystemIR],
    world,
    include_structural_apply: bool = True,
    cuda_subdir: str = LEVEL_CUDA,
) -> list[dict]:
    from strata.backends.cupy_backend.codegen import build_dense_map_cuda_source, emit_device_op
    from strata.backends.cupy_backend.cuda_dialect import source_extension

    cuda_dir = out_dir / cuda_subdir
    cuda_ext = source_extension(getattr(world, "cuda_dialect", "c"))
    cuda_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict] = []

    for system_ir in system_irs:
        if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
            source = _device_op_cuda_source(system_ir, world)
            cuda_name = f"{system_ir.name}__device_{system_ir.device_domain}{cuda_ext}"
            cuda_path = cuda_dir / cuda_name
            cuda_path.write_text(source, encoding="utf-8")
            index.append(
                {
                    "system": system_ir.name,
                    "variant": system_ir.device_domain,
                    "path": str(cuda_path.relative_to(out_dir)),
                }
            )
            continue

        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            label = _archetype_label(arch)
            source, uses_structural = build_dense_map_cuda_source(system_ir, arch, world)
            cuda_name = f"{system_ir.name}__arch_{label}{cuda_ext}"
            cuda_path = cuda_dir / cuda_name
            cuda_path.write_text(source, encoding="utf-8")
            index.append(
                {
                    "system": system_ir.name,
                    "archetype": label,
                    "archetype_id": int(arch.id),
                    "uses_structural_queue": bool(uses_structural),
                    "path": str(cuda_path.relative_to(out_dir)),
                }
            )

    if include_structural_apply and world.gpu_structural_mode:
        structural_source = _emit_apply_kernel(world)
        structural_path = cuda_dir / f"apply_structural{cuda_ext}"
        structural_path.write_text(structural_source, encoding="utf-8")
        index.append({"kernel": "apply_structural", "path": str(structural_path.relative_to(out_dir))})

    return index


def write_unified_cuda_module(
    *,
    out_dir: Path,
    system_irs: Sequence[SystemIR],
    world,
    plan: dict,
) -> dict:
    from strata.backends.cupy_backend.unified_codegen import emit_unified_cuda_module

    cuda_dir = out_dir / LEVEL_CUDA
    cuda_dir.mkdir(parents=True, exist_ok=True)
    source, launch_ir = emit_unified_cuda_module(world, system_irs, plan)
    unified_path = cuda_dir / "unified_module.cu"
    unified_path.write_text(source, encoding="utf-8")
    launch_path = out_dir / LEVEL_EXECUTION_PLAN / "unified_launch_ir.json"
    launch_path.parent.mkdir(parents=True, exist_ok=True)
    launch_path.write_text(json.dumps(launch_ir, indent=2), encoding="utf-8")
    return {
        "path": str(unified_path.relative_to(out_dir)),
        "launch_ir": str(launch_path.relative_to(out_dir)),
        "kernel_count": sum(
            1 for line in source.splitlines() if line.strip().startswith('extern "C" __global__')
        ),
    }


def _device_op_cuda_source(system_ir: SystemIR, world) -> str:
    """Extract CUDA text for buffer/scalar device ops via StrataIL → CUDA-IL."""
    from strata.backends.cupy_backend.codegen import build_device_domain_cuda_source

    return build_device_domain_cuda_source(system_ir, world)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_level_memory_plan(out_dir: Path, plan: dict) -> dict:
    level_dir = out_dir / LEVEL_MEMORY_PLAN
    memory_plan = plan.get("memory_plan") or {"stages": []}
    _write_json(level_dir / "memory_plan.json", memory_plan)
    slim = plan.get("memory_plan_slim")
    if slim is not None:
        _write_json(level_dir / "memory_plan_slim.json", slim)

    stage_index = []
    stages_dir = level_dir / "stages"
    for stage in memory_plan.get("stages", []):
        name = stage.get("stage_name", "unknown")
        rel = f"{LEVEL_MEMORY_PLAN}/stages/{name}.json"
        _write_json(out_dir / rel, stage)
        stage_index.append({"stage": name, "path": rel})

    return {
        "directory": LEVEL_MEMORY_PLAN,
        "memory_plan": f"{LEVEL_MEMORY_PLAN}/memory_plan.json",
        "memory_plan_slim": f"{LEVEL_MEMORY_PLAN}/memory_plan_slim.json" if slim is not None else None,
        "per_stage": stage_index,
    }


def _write_level_strata_il(out_dir: Path, plan: dict) -> dict:
    level_dir = out_dir / LEVEL_STRATA_IL
    level_dir.mkdir(parents=True, exist_ok=True)
    module = plan.get("strata_il_module")
    if module is None:
        _write_json(level_dir / "strata_module.json", plan.get("strata_il") or {"functions": []})
        return {"directory": LEVEL_STRATA_IL, "strata_module": f"{LEVEL_STRATA_IL}/strata_module.json"}

    _write_json(level_dir / "strata_module.json", module.to_record())
    (level_dir / "strata_module.strata").write_text(format_module(module) + "\n", encoding="utf-8")
    fn_index = []
    for fn in module.functions:
        base = f"{fn.system}__arch_{fn.archetype_id}"
        rel_json = f"{LEVEL_STRATA_IL}/{base}.json"
        rel_txt = f"{LEVEL_STRATA_IL}/{base}.strata"
        _write_json(out_dir / rel_json, fn.to_record())
        (out_dir / rel_txt).write_text(format_function(fn) + "\n", encoding="utf-8")
        fn_index.append({"system": fn.system, "archetype_id": fn.archetype_id, "json": rel_json, "strata": rel_txt})
    return {
        "directory": LEVEL_STRATA_IL,
        "strata_module": f"{LEVEL_STRATA_IL}/strata_module.json",
        "strata_text": f"{LEVEL_STRATA_IL}/strata_module.strata",
        "per_function": fn_index,
    }


def _write_level_strata_cuda_il(out_dir: Path, plan: dict) -> dict:
    level_dir = out_dir / LEVEL_STRATA_CUDA_IL
    level_dir.mkdir(parents=True, exist_ok=True)
    module = plan.get("strata_cuda_il_module")
    if module is None:
        _write_json(level_dir / "cuda_module.json", plan.get("strata_cuda_il") or {"kernels": []})
        return {"directory": LEVEL_STRATA_CUDA_IL, "cuda_module": f"{LEVEL_STRATA_CUDA_IL}/cuda_module.json"}

    _write_json(level_dir / "cuda_module.json", module.to_record())
    (level_dir / "cuda_module.cuda_il").write_text(format_cuda_module(module) + "\n", encoding="utf-8")
    fn_index = []
    for kernel in module.kernels:
        base = f"{kernel.system}__arch_{kernel.archetype_id}"
        rel_json = f"{LEVEL_STRATA_CUDA_IL}/{base}.json"
        rel_txt = f"{LEVEL_STRATA_CUDA_IL}/{base}.cuda_il"
        _write_json(out_dir / rel_json, kernel.to_record())
        (out_dir / rel_txt).write_text(format_cuda_kernel(kernel) + "\n", encoding="utf-8")
        fn_index.append(
            {
                "system": kernel.system,
                "archetype_id": kernel.archetype_id,
                "json": rel_json,
                "cuda_il": rel_txt,
            }
        )
    return {
        "directory": LEVEL_STRATA_CUDA_IL,
        "cuda_module": f"{LEVEL_STRATA_CUDA_IL}/cuda_module.json",
        "cuda_il_text": f"{LEVEL_STRATA_CUDA_IL}/cuda_module.cuda_il",
        "per_kernel": fn_index,
    }


def _write_level_storage_ir(out_dir: Path, plan: dict) -> dict:
    level_dir = out_dir / LEVEL_STORAGE_IR
    _write_json(level_dir / "dynamic_memory_plan.json", plan.get("dynamic_memory_plan"))
    slim = plan.get("dynamic_memory_plan_slim")
    if slim is not None:
        _write_json(level_dir / "dynamic_memory_plan_slim.json", slim)
    _write_json(level_dir / "storage_plan.json", plan.get("storage_plan"))
    _write_json(level_dir / "storage_policy.json", plan.get("storage_policy"))

    stage_index = []
    storage_plan = plan.get("storage_plan") or {"stages": []}
    for stage in storage_plan.get("stages", []):
        name = stage.get("stage_name", "unknown")
        rel = f"{LEVEL_STORAGE_IR}/stages/{name}.json"
        _write_json(out_dir / rel, stage)
        stage_index.append({"stage": name, "path": rel})

    init_ops = plan.get("storage_init_ops_ir") or (plan.get("storage_plan") or {}).get("init_ops", [])
    if init_ops:
        _write_json(level_dir / "init_ops.json", init_ops)

    return {
        "directory": LEVEL_STORAGE_IR,
        "dynamic_memory_plan": f"{LEVEL_STORAGE_IR}/dynamic_memory_plan.json",
        "dynamic_memory_plan_slim": (
            f"{LEVEL_STORAGE_IR}/dynamic_memory_plan_slim.json" if slim is not None else None
        ),
        "storage_plan": f"{LEVEL_STORAGE_IR}/storage_plan.json",
        "storage_policy": f"{LEVEL_STORAGE_IR}/storage_policy.json",
        "init_ops": f"{LEVEL_STORAGE_IR}/init_ops.json" if init_ops else None,
        "per_stage": stage_index,
    }


def _write_level_execution_plan(out_dir: Path, plan: dict) -> dict:
    level_dir = out_dir / LEVEL_EXECUTION_PLAN
    serialized = serialize_compiled_plan(plan)
    _write_json(level_dir / "compiled_plan.json", serialized)

    schedule = []
    for stage in plan.get("stages", []):
        schedule.append(
            {
                "name": stage["name"],
                "execution_domain": stage["execution_domain"],
                "system_names": stage.get("system_names", []),
                "op_count": stage.get("op_count", 0),
                "memory_plan_stage": f"{LEVEL_MEMORY_PLAN}/stages/{stage['name']}.json",
                "storage_plan_stage": f"{LEVEL_STORAGE_IR}/stages/{stage['name']}.json",
            }
        )
    _write_json(level_dir / "schedule.json", {"stages": schedule})

    return {
        "directory": LEVEL_EXECUTION_PLAN,
        "compiled_plan": f"{LEVEL_EXECUTION_PLAN}/compiled_plan.json",
        "schedule": f"{LEVEL_EXECUTION_PLAN}/schedule.json",
    }


def dump_scenario(
    *,
    scenario_id: str,
    sim: Simulation,
    systems: Sequence[Callable],
    out_root: Path,
    description: str = "",
    write_cuda: bool = True,
    write_unified: bool = False,
) -> Path:
    out_dir = out_root / scenario_id
    out_dir.mkdir(parents=True, exist_ok=True)

    world = sim.world_obj
    system_irs = [build_system_ir(fn) for fn in systems]
    plan = build_compiled_plan_record(sim, system_irs)

    # L1 — SystemIR
    l1_dir = out_dir / LEVEL_SYSTEM_IR
    l1_dir.mkdir(exist_ok=True)
    system_index = []
    for system_ir in system_irs:
        record = serialize_system_ir(system_ir, world)
        rel = f"{LEVEL_SYSTEM_IR}/{system_ir.name}.json"
        _write_json(out_dir / rel, record)
        system_index.append({"system": system_ir.name, "path": rel})

    # L1.5 — StrataIL (lowered opcodes)
    l15_refs = _write_level_strata_il(out_dir, plan)

    # L1.6 — Strata-CUDA-IL (device-shaped)
    l16_refs = _write_level_strata_cuda_il(out_dir, plan)

    # L2 — MemoryPlanIR
    l2_refs = _write_level_memory_plan(out_dir, plan)

    # L3 — StoragePlanIR + policy
    l3_refs = _write_level_storage_ir(out_dir, plan)

    # L4 — execution schedule (links layers)
    l4_refs = _write_level_execution_plan(out_dir, plan)

    # L5 — CUDA (from L1 only)
    cuda_index: list[dict] = []
    unified_cuda: dict | None = None
    cuda_error: str | None = "skipped (--skip-cuda)" if not write_cuda else None
    if write_cuda:
        try:
            cuda_dir = out_dir / LEVEL_CUDA
            cuda_dir.mkdir(parents=True, exist_ok=True)
            cuda_index = write_cuda_bundle(
                out_dir=out_dir,
                system_irs=system_irs,
                world=world,
                cuda_subdir=LEVEL_CUDA,
            )
            if write_unified:
                unified_cuda = write_unified_cuda_module(
                    out_dir=out_dir,
                    system_irs=system_irs,
                    world=world,
                    plan=plan,
                )
        except Exception as exc:
            cuda_error = str(exc)

    levels_manifest = {
        "format": "strata_multilevel_ir",
        "version": 1,
        "scenario": scenario_id,
        "description": description,
        "levels": [
            {**IR_LEVELS[0], "files": system_index},
            {**IR_LEVELS[1], **l15_refs},
            {**IR_LEVELS[2], **l16_refs},
            {**IR_LEVELS[3], **l2_refs},
            {**IR_LEVELS[4], **l3_refs},
            {**IR_LEVELS[5], **l4_refs},
            {
                **IR_LEVELS[6],
                "directory": LEVEL_CUDA,
                "kernels": cuda_index,
                "unified_module": unified_cuda,
            },
        ],
        "runtime_order_per_stage": [
            "L2 mem_ops_before",
            "L5 system kernel(s)  ; lowered from L1.6 Strata-CUDA-IL",
            "L2 mem_ops_after",
            "L3 storage_ops_before_structural",
            "L5 apply_structural (if GPU structural)",
            "L3 storage_ops_after_structural",
            "L3 compaction step_epilogue (slim: compact T#)",
        ],
        "cuda_error": cuda_error,
    }
    _write_json(out_dir / "ir_levels.json", levels_manifest)

    manifest = {
        "scenario": scenario_id,
        "description": description,
        "ir_levels": "ir_levels.json",
        "levels": {entry["id"]: entry["directory"] for entry in IR_LEVELS},
        "cuda_error": cuda_error,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def write_root_manifest(out_root: Path, scenarios: Iterable[dict]) -> Path:
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"scenarios": list(scenarios)}, indent=2),
        encoding="utf-8",
    )
    return manifest_path
