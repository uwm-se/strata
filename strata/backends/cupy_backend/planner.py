from __future__ import annotations

import ast

from ...frontend.decorators import DEVICE
from ...ir.lower_to_strata_il import build_strata_module, device_plan_binding
from ...ir.lower_to_strata_cuda_il import build_cuda_module, lookup_cuda_kernel
from ...ir.memory_planner import _system_uses_structural, build_memory_plan
from ...ir.plan_serialize import dynamic_memory_plan_to_slim_record
from ...ir.storage_planner import build_dynamic_memory_plan
from .codegen import emit_dense_map_op, emit_device_op
from .cuda_dialect import CudaDialect, resolve as resolve_cuda_dialect
from .external_registry import get_external, resolve_external_bindings
from .memory_exec import compile_stage_memory_ops
from .storage_exec import compile_dynamic_memory_exec, compile_stage_storage_ops
from .structural import archetype_uses_row_scoped_slots


def _compile_external(system_ir, world):
    compiler = get_external(system_ir.external_name)
    if compiler is None:
        raise ValueError(f"Unknown external kernel: {system_ir.external_name}")
    resolved_bindings = resolve_external_bindings(system_ir, world)
    return compiler(system_ir, world, resolved_bindings)


_PROLOGUE_CLEAR_CALLS = frozenset({"spawn_entity", "add_component", "remove_component"})
_STRUCTURAL_CALLS = _PROLOGUE_CLEAR_CALLS | {"destroy_entity"}


def _structural_call_names(system_ir) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.Module(body=list(system_ir.body_ast), type_ignores=[])):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        else:
            continue
        if name in _STRUCTURAL_CALLS:
            names.add(name)
    return names


def _prologue_clear_arch_ids(world, system_irs) -> tuple[int, ...]:
    """Archetypes whose command slots are rewritten every step.

    Destroy-only archetypes are omitted. Their command range is cleared by the
    structural apply kernel when a destroy flush runs, and left untouched on
    steps that queue no destroy.
    """
    if not getattr(world, "gpu_structural_row_scoped_commands", False):
        return ()
    ids: set[int] = set()
    for system_ir in system_irs:
        if system_ir.device_domain != "entity_rows":
            continue
        if not (_structural_call_names(system_ir) & _PROLOGUE_CLEAR_CALLS):
            continue
        query_archetypes = resolve_external_bindings(system_ir, world)["query_archetypes"]
        for arch in query_archetypes:
            if archetype_uses_row_scoped_slots(world, arch):
                ids.add(int(arch.id))
    return tuple(sorted(ids))


def _stage_structural_row_archetype_ids(world, group_systems) -> tuple[int, ...]:
    ids = set()
    for system_ir in group_systems:
        if not _system_uses_structural(system_ir):
            continue
        if system_ir.device_domain != "entity_rows":
            continue
        query_archetypes = resolve_external_bindings(system_ir, world)["query_archetypes"]
        for arch in query_archetypes:
            if archetype_uses_row_scoped_slots(world, arch):
                ids.add(int(arch.id))
    return tuple(sorted(ids))


def _compile_system_ops(system_ir, world, *, cuda_il_module=None):
    if system_ir.operator == "map_entities":
        query_archetypes = resolve_external_bindings(system_ir, world)["query_archetypes"]
        return [
            emit_dense_map_op(
                system_ir,
                arch,
                world,
                cuda_kernel=(
                    lookup_cuda_kernel(cuda_il_module, system_ir, arch) if cuda_il_module is not None else None
                ),
            )
            for arch in query_archetypes
        ]

    if system_ir.operator == DEVICE:
        if system_ir.device_domain == "entity_rows":
            query_archetypes = resolve_external_bindings(system_ir, world)["query_archetypes"]
            return [
                emit_dense_map_op(
                    system_ir,
                    arch,
                    world,
                    cuda_kernel=(
                        lookup_cuda_kernel(cuda_il_module, system_ir, arch) if cuda_il_module is not None else None
                    ),
                )
                for arch in query_archetypes
            ]
        binding = device_plan_binding(system_ir)
        return [
            emit_device_op(
                system_ir,
                world,
                cuda_kernel=(
                    lookup_cuda_kernel(cuda_il_module, system_ir, binding)
                    if cuda_il_module is not None
                    else None
                ),
            )
        ]

    if system_ir.operator == "external":
        return _compile_external(system_ir, world)

    raise ValueError(f"Unsupported system operator: {system_ir.operator}")


def _kernel_lowering_tag(world) -> str:
    suffix = "cuda_c" if resolve_cuda_dialect(world) == CudaDialect.C else "cuda_cpp"
    return f"strata_il->cuda_il->{suffix}"


def compile_plan(sim, system_irs):
    world = sim.world_obj
    system_irs_tuple = tuple(system_irs)
    world.gpu_structural_prologue_clear_arch_ids = _prologue_clear_arch_ids(world, system_irs_tuple)
    kernel_lowering = _kernel_lowering_tag(world)
    # L1.5 → L1.6 lowering once; JIT and compiled_plan share the same CUDA-IL kernels.
    strata_il = build_strata_module(world, system_irs_tuple)
    cuda_il = build_cuda_module(world, system_irs_tuple, strata_module=strata_il)

    systems_by_group = {}
    for system_ir in system_irs:
        systems_by_group.setdefault(system_ir.group, []).append(system_ir)

    stages = []
    stage_specs = []
    for group_name in sim.schedule.ordered_groups(system_irs):
        group_systems = systems_by_group.get(group_name, [])
        ops = []
        for system_ir in group_systems:
            ops.extend(_compile_system_ops(system_ir, world, cuda_il_module=cuda_il))
        stage_specs.append({"name": group_name, "execution_domain": "device"})
        stages.append(
            {
                "name": group_name,
                "ops": ops,
                "execution_domain": "device",
                "system_names": [system_ir.name for system_ir in group_systems],
                "uses_structural_queue": any(_system_uses_structural(system_ir) for system_ir in group_systems),
                "structural_row_archetype_ids": _stage_structural_row_archetype_ids(world, group_systems),
                "kernel_lowering": kernel_lowering,
            }
        )

    memory_plan_ir = build_memory_plan(world, system_irs_tuple, tuple(stage_specs))
    for stage, mem_stage in zip(stages, memory_plan_ir.stages):
        mem_bundle = compile_stage_memory_ops(mem_stage)
        stage["memory_plan"] = mem_stage.to_record()
        stage["mem_ops_before"] = mem_bundle["mem_ops_before"]
        stage["mem_ops_after"] = mem_bundle["mem_ops_after"]
        stage["mem_ops_before_structural"] = mem_bundle["mem_ops_before_structural"]

    dm_plan = build_dynamic_memory_plan(world, system_irs_tuple, tuple(stage_specs))
    dm_exec = compile_dynamic_memory_exec(dm_plan)
    policy = dm_plan.policy
    for stage, storage_stage in zip(stages, dm_plan.storage.stages):
        storage_bundle = compile_stage_storage_ops(storage_stage, policy)
        stage["storage_plan"] = storage_stage.to_record()
        stage["storage_ops_before"] = storage_bundle["storage_ops_before"]
        stage["storage_ops_before_structural"] = storage_bundle["storage_ops_before_structural"]
        stage["storage_ops_after_structural"] = storage_bundle["storage_ops_after_structural"]

    return {
        "stages": stages,
        "memory_plan": memory_plan_ir.to_record(),
        "dynamic_memory_plan": dm_plan.to_record(),
        "dynamic_memory_plan_slim": dynamic_memory_plan_to_slim_record(dm_plan),
        "storage_plan": dm_plan.storage.to_record(),
        "storage_policy": dm_plan.policy.to_record(),
        "compaction_plan": dm_plan.compaction.to_record(),
        "kernel_lowering": kernel_lowering,
        "strata_il": strata_il.to_record(),
        "strata_cuda_il": cuda_il.to_record(),
        "storage_init_ops": dm_exec["storage_init_ops"],
        "step_epilogue_ops": dm_exec["step_epilogue_ops"],
        "dynamic_memory_plan_ir": dm_plan,
        "strata_il_module": strata_il,
        "strata_cuda_il_module": cuda_il,
    }
