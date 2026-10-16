from __future__ import annotations

import ast
from typing import Optional, Tuple

from .compaction_planner import build_compaction_plan
from .memory_planner import _match_archetypes, _system_uses_structural
from .nodes import SystemIR
from .storage_nodes import (
    CapacityPolicy,
    DynamicMemoryPlanIR,
    EntityPoolIR,
    GrowthPolicyIR,
    StageStoragePlanIR,
    StorageOpIR,
    StorageOpKind,
    StoragePlanIR,
    StoragePolicyIR,
    TableDescriptorIR,
    TableRef,
)


def _estimate_row_bytes(world, arch) -> int:
    total = 4
    for comp_type in arch.component_types:
        schema = world.component_schemas[comp_type]
        for _fname, ftype in schema.fields:
            total += 4 if ftype.c_type == "float" else 4
    return total


def build_growth_policy_from_world(world) -> GrowthPolicyIR:
    enabled = bool(getattr(world, "gpu_storage_grow_enabled", False))
    if not enabled and getattr(world, "gpu_structural_mode", False):
        enabled = True
    return GrowthPolicyIR(
        enabled=enabled,
        growth_factor=float(getattr(world, "gpu_storage_growth_factor", 2.0) or 2.0),
    )


def _table_max_capacity(arch, world, capacity_policy: CapacityPolicy) -> Optional[int]:
    if getattr(arch, "max_capacity", None) is not None:
        return int(arch.max_capacity)
    if capacity_policy == CapacityPolicy.FIXED:
        return int(arch.capacity) if arch.fixed_capacity else None
    if capacity_policy == CapacityPolicy.BOUNDED:
        global_cap = getattr(world, "gpu_storage_max_capacity", None)
        if global_cap is not None:
            return int(global_cap)
    return None


def _table_growth_policy(arch, default_growth: GrowthPolicyIR, capacity_policy: CapacityPolicy) -> GrowthPolicyIR:
    if capacity_policy == CapacityPolicy.FIXED:
        return GrowthPolicyIR(enabled=False, growth_factor=default_growth.growth_factor)
    if getattr(arch, "growth_enabled", None) is not None:
        factor = arch.growth_factor if getattr(arch, "growth_factor", None) is not None else default_growth.growth_factor
        return GrowthPolicyIR(enabled=bool(arch.growth_enabled), growth_factor=float(factor))
    return default_growth


def _resolve_capacity_policy(world, arch, default_growth: GrowthPolicyIR) -> CapacityPolicy:
    if not arch.fixed_capacity:
        return CapacityPolicy.GROWABLE
    if getattr(arch, "growth_enabled", None) is False:
        return CapacityPolicy.FIXED
    explicit_max = getattr(arch, "max_capacity", None)
    effective_max = int(explicit_max) if explicit_max is not None else None
    if effective_max is None:
        global_max = getattr(world, "gpu_storage_max_capacity", None)
        if global_max is not None and default_growth.enabled:
            effective_max = int(global_max)
    if effective_max is not None and effective_max > int(arch.capacity):
        return CapacityPolicy.BOUNDED
    if default_growth.enabled:
        return CapacityPolicy.GROWABLE
    return CapacityPolicy.FIXED


def build_table_descriptor(world, arch, default_growth: GrowthPolicyIR) -> TableDescriptorIR:
    if arch.fixed_capacity:
        initial = int(arch.capacity)
    else:
        initial = max(int(arch.size), 0)

    policy = _resolve_capacity_policy(world, arch, default_growth)
    growth = _table_growth_policy(arch, default_growth, policy)
    return TableDescriptorIR(
        archetype_id=int(arch.id),
        signature=tuple(arch.signature),
        capacity_policy=policy,
        initial_capacity=initial,
        max_capacity=_table_max_capacity(arch, world, policy),
        growth=growth,
        row_bytes=_estimate_row_bytes(world, arch),
    )


def build_storage_policy(world) -> StoragePolicyIR:
    default_growth = build_growth_policy_from_world(world)
    tables = tuple(
        build_table_descriptor(world, arch, default_growth)
        for arch in sorted(world.archetypes.values(), key=lambda a: a.id)
    )
    entity_pool = None
    if world.gpu_structural_mode:
        entity_pool = EntityPoolIR(
            initial_capacity=int(world.gpu_entity_capacity),
            command_capacity=int(world.gpu_structural_command_capacity),
            growth=default_growth,
        )
    return StoragePolicyIR(
        gpu_resident=bool(world.gpu_structural_mode),
        default_growth=default_growth,
        tables=tables,
        entity_pool=entity_pool,
        check_fixed_capacity=bool(getattr(world, "gpu_storage_check_fixed_capacity", True)),
    )


def _table_ref(desc: TableDescriptorIR) -> TableRef:
    return TableRef.from_descriptor(desc)


def _reserve_op(desc: TableDescriptorIR, *, reason: str) -> StorageOpIR:
    return StorageOpIR(
        kind=StorageOpKind.RESERVE,
        table=_table_ref(desc),
        min_rows=int(desc.initial_capacity),
        reason=reason,
    )


def _ensure_spawn_room_op(desc: TableDescriptorIR, *, reason: str) -> StorageOpIR:
    return StorageOpIR(
        kind=StorageOpKind.ENSURE_SPAWN_ROOM,
        table=_table_ref(desc),
        min_rows=0,
        reason=reason,
    )


def _grow_op(desc: TableDescriptorIR, *, reason: str, max_new_rows: Optional[int] = None) -> StorageOpIR:
    return StorageOpIR(
        kind=StorageOpKind.GROW,
        table=_table_ref(desc),
        min_rows=0,
        reason=reason,
        max_new_rows=max_new_rows,
    )


def _call_name(node: ast.AST) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _spawn_signatures(system_ir: SystemIR) -> Optional[Tuple[Tuple[str, ...], ...]]:
    """Component-name signatures of each ``spawn_entity`` call, or None if one cannot be parsed."""
    found = []
    for node in ast.walk(ast.Module(body=list(system_ir.body_ast), type_ignores=[])):
        if _call_name(node) != "spawn_entity":
            continue
        names = []
        for arg in node.args:
            if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name):
                names.append(arg.func.id)
            else:
                return None
        if not names:
            return None
        found.append(tuple(sorted(names)))
    return tuple(found)


def _one_slot_per_row_limit(world, arch) -> Optional[int]:
    """Rows that can leave one surviving structural command, or None when the count is unbounded."""
    capacity = int(arch.capacity or 0)
    if capacity <= 0 or not arch.fixed_capacity:
        return None
    if (
        getattr(world, "gpu_structural_indexed_commands", False)
        and getattr(world, "structural_spawn_budget_signature", None) is not None
    ):
        return capacity
    if not getattr(world, "gpu_structural_row_scoped_commands", False):
        return None
    if getattr(arch, "growth_enabled", False):
        growable_max = int(getattr(world, "gpu_structural_row_scoped_growable_max", 0) or 0)
        if growable_max <= 0 or capacity > growable_max:
            return None
    return capacity


def _max_new_rows_for_table(world, desc: TableDescriptorIR, stage_systems: Tuple[SystemIR, ...]) -> Optional[int]:
    """Upper bound on rows this stage can add to ``desc``.

    Row-scoped and indexed emitters keep one command per row, so a spawn loop
    on one row still adds at most one entity. Dynamic command slots are unbounded
    here and return None, which forces a GPU read.
    """
    if world is None:
        return None
    target = tuple(desc.signature)
    total = 0
    for system_ir in stage_systems:
        signatures = _spawn_signatures(system_ir)
        if signatures is None:
            return None
        if target not in signatures:
            continue
        arches = _match_archetypes(world, system_ir.query)
        if not arches:
            return None
        for arch in arches:
            limit = _one_slot_per_row_limit(world, arch)
            if limit is None:
                return None
            total += limit
    return total


def _grow_entity_pool_op(policy: StoragePolicyIR, *, reason: str) -> Optional[StorageOpIR]:
    pool = policy.entity_pool
    if pool is None or not pool.growth.enabled:
        return None
    if not policy.tables:
        return None
    return StorageOpIR(
        kind=StorageOpKind.GROW_ENTITY_POOL,
        table=_table_ref(policy.tables[0]),
        min_rows=0,
        reason=reason,
    )


def _is_emitter_only_table(desc: TableDescriptorIR) -> bool:
    return tuple(desc.signature) == ("Emitter",)


def _structural_target_descriptors(
    policy: StoragePolicyIR,
    stage_systems: Tuple[SystemIR, ...],
) -> Tuple[TableDescriptorIR, ...]:
    if not policy.gpu_resident:
        return ()
    if not any(_system_uses_structural(sys_ir) for sys_ir in stage_systems):
        return ()
    targets = []
    for desc in policy.tables:
        if desc.growth.enabled:
            targets.append(desc)
            continue
        if _is_emitter_only_table(desc):
            continue
        if policy.check_fixed_capacity and desc.capacity_policy in (CapacityPolicy.FIXED, CapacityPolicy.BOUNDED):
            targets.append(desc)
    return tuple(targets)


def build_init_storage_ops(policy: StoragePolicyIR) -> Tuple[StorageOpIR, ...]:
    if not policy.gpu_resident:
        return ()
    return tuple(_reserve_op(desc, reason="gpu_init") for desc in policy.tables if desc.initial_capacity > 0)


def build_stage_storage_plan(
    stage_name: str,
    execution_domain: str,
    stage_systems: Tuple[SystemIR, ...],
    policy: StoragePolicyIR,
    world=None,
) -> StageStoragePlanIR:
    before_structural: Tuple[StorageOpIR, ...] = ()
    if execution_domain == "device" and policy.gpu_resident:
        targets = _structural_target_descriptors(policy, stage_systems)
        if targets:
            ops = []
            for desc in targets:
                ops.append(_ensure_spawn_room_op(desc, reason=f"pre_structural:{stage_name}"))
                if desc.growth.enabled:
                    ops.append(
                        _grow_op(
                            desc,
                            reason=f"pre_structural:{stage_name}",
                            max_new_rows=_max_new_rows_for_table(world, desc, stage_systems),
                        )
                    )
            before_structural = tuple(ops)

    return StageStoragePlanIR(
        stage_name=stage_name,
        execution_domain=execution_domain,
        storage_ops_before=(),
        storage_ops_before_structural=before_structural,
        storage_ops_after_structural=(),
    )


def build_storage_plan(
    policy: StoragePolicyIR,
    system_irs: Tuple[SystemIR, ...],
    stage_specs: Tuple[dict, ...],
    world=None,
) -> StoragePlanIR:
    systems_by_group = {}
    for system_ir in system_irs:
        systems_by_group.setdefault(system_ir.group, []).append(system_ir)

    stage_plans = []
    for spec in stage_specs:
        group = spec["name"]
        domain = spec["execution_domain"]
        group_systems = tuple(systems_by_group.get(group, []))
        stage_plans.append(build_stage_storage_plan(group, domain, group_systems, policy, world=world))

    return StoragePlanIR(init_ops=build_init_storage_ops(policy), stages=tuple(stage_plans))


def build_dynamic_memory_plan(
    world,
    system_irs: Tuple[SystemIR, ...],
    stage_specs: Tuple[dict, ...],
) -> DynamicMemoryPlanIR:
    policy = build_storage_policy(world)
    storage = build_storage_plan(policy, system_irs, stage_specs, world)
    compaction = build_compaction_plan(world, policy)
    return DynamicMemoryPlanIR(policy=policy, storage=storage, compaction=compaction)
