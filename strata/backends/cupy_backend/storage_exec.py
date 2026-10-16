from __future__ import annotations

import time
from typing import Optional

from ...ir.storage_nodes import (
    DynamicMemoryPlanIR,
    StageStoragePlanIR,
    StorageOpIR,
    StorageOpKind,
    StoragePolicyIR,
    TableRef,
)
from .compaction_ops import compact_archetype
from .grow_table import (
    compute_grow_capacity,
    grow_archetype_table,
    grow_entity_pool,
    live_count,
    pending_structural_count,
)


def _resolve_archetype(world, ref: TableRef):
    arch = world.archetype_ids.get(ref.archetype_id)
    if arch is None:
        raise KeyError(f"Unknown archetype id {ref.archetype_id} in storage IR")
    return arch


def _record_grow(profile: Optional[dict], event: dict):
    if profile is None:
        return
    profile.setdefault("storage_grows", []).append(event)


def _record_pressure(profile: Optional[dict], event: dict):
    if profile is None:
        return
    profile.setdefault("storage_pressure", []).append(event)


def compile_storage_op(storage_op: StorageOpIR, policy: StoragePolicyIR):
    table_ir = storage_op.table

    if storage_op.kind == StorageOpKind.RESERVE:

        def op(world_, profile: Optional[dict] = None):
            arch = _resolve_archetype(world_, table_ir)
            if not arch.fixed_capacity:
                return
            capacity = int(arch.capacity)
            if arch.entity_ids_gpu is not None and int(arch.entity_ids_gpu.shape[0]) != capacity:
                raise RuntimeError(
                    f"Storage RESERVE [{table_ir.signature}]: entity_ids_gpu length "
                    f"{arch.entity_ids_gpu.shape[0]} != IR capacity {capacity}"
                )
            for key, col_gpu in arch.columns_gpu.items():
                if col_gpu is not None and int(col_gpu.shape[0]) != capacity:
                    raise RuntimeError(
                        f"Storage RESERVE [{table_ir.signature}]: column {key} length "
                        f"{col_gpu.shape[0]} != IR capacity {capacity}"
                    )
            if arch.live_count_gpu is None:
                raise RuntimeError(
                    f"Storage RESERVE [{table_ir.signature}]: missing live_count_gpu for GPU table"
                )

        return op

    if storage_op.kind == StorageOpKind.ENSURE_SPAWN_ROOM:

        def op(world_, profile: Optional[dict] = None):
            if not table_ir.growth.enabled:
                arch = _resolve_archetype(world_, table_ir)
                if not arch.fixed_capacity:
                    return
                capacity = int(arch.capacity)
                live = live_count(arch)
                pending = pending_structural_count(world_)
                needed = max(int(storage_op.min_rows), live + pending)
                if needed > capacity:
                    _record_pressure(
                        profile,
                        {
                            "kind": storage_op.kind.value,
                            "archetype_id": int(arch.id),
                            "signature": list(table_ir.signature),
                            "capacity_policy": table_ir.capacity_policy.value,
                            "live": live,
                            "pending_commands": pending,
                            "needed": needed,
                            "capacity": capacity,
                            "max_capacity": table_ir.max_capacity,
                            "reason": storage_op.reason,
                        },
                    )

        return op

    if storage_op.kind == StorageOpKind.GROW:

        def op(world_, profile: Optional[dict] = None):
            if not table_ir.growth.enabled:
                return
            arch = _resolve_archetype(world_, table_ir)
            if not arch.fixed_capacity:
                return
            capacity = int(arch.capacity)
            max_new = storage_op.max_new_rows
            # Row-scoped spawn has a known upper bound, so the common case
            # (room left for this stage) does not read live_count off the GPU.
            if max_new is not None and capacity > 0:
                bound = int(getattr(arch, "host_live_upper_bound", arch.size))
                if bound + int(max_new) <= capacity:
                    arch.host_live_upper_bound = bound + int(max_new)
                    return
            live = live_count(arch)
            pending = pending_structural_count(world_)
            extra = int(max_new) if max_new is not None else 1
            min_rows = max(int(storage_op.min_rows), live + pending, live + extra)
            target = compute_grow_capacity(
                world_, arch, min_rows, table_ir, live=live, pending=pending
            )
            if target <= capacity:
                arch.host_live_upper_bound = live + (int(max_new) if max_new is not None else 0)
                return
            summary = grow_archetype_table(
                world_, arch, min_rows, table_ir, live=live, pending=pending
            )
            added = int(max_new) if max_new is not None else 0
            arch.host_live_upper_bound = min(int(arch.capacity), live + added)
            refresh = grow_entity_pool(world_, policy)
            _record_grow(
                profile,
                {
                    **summary,
                    "kind": storage_op.kind.value,
                    "reason": storage_op.reason,
                    "entity_pool": refresh,
                },
            )

        return op

    if storage_op.kind == StorageOpKind.GROW_ENTITY_POOL:

        def op(world_, profile: Optional[dict] = None):
            if policy.entity_pool is None or not policy.entity_pool.growth.enabled:
                return
            summary = grow_entity_pool(world_, policy)
            if summary.get("grown"):
                _record_grow(
                    profile,
                    {**summary, "kind": storage_op.kind.value, "reason": storage_op.reason},
                )

        return op

    if storage_op.kind == StorageOpKind.COMPACT:

        def op(world_, profile: Optional[dict] = None):
            arch = _resolve_archetype(world_, table_ir)
            if not arch.fixed_capacity or arch.live_count_gpu is None:
                return
            live = live_count(arch)
            cap = int(arch.capacity or 0)
            if not world_.compaction.should_compact(world_.sim_step, live=live, capacity=cap):
                return
            summary = compact_archetype(world_, arch, world_.compaction)
            if profile is not None and (
                summary.get("holes_removed") or summary.get("shrunk")
            ):
                profile.setdefault("storage_compactions", []).append(
                    {**summary, "kind": storage_op.kind.value, "reason": storage_op.reason}
                )

        return op

    raise ValueError(f"Unsupported storage IR op: {storage_op.kind}")


def compile_stage_storage_ops(stage_plan: StageStoragePlanIR, policy: StoragePolicyIR):
    return {
        "ir": stage_plan,
        "storage_ops_before": [compile_storage_op(op, policy) for op in stage_plan.storage_ops_before],
        "storage_ops_before_structural": [
            compile_storage_op(op, policy) for op in stage_plan.storage_ops_before_structural
        ],
        "storage_ops_after_structural": [
            compile_storage_op(op, policy) for op in stage_plan.storage_ops_after_structural
        ],
    }


def compile_dynamic_memory_exec(dm_plan: DynamicMemoryPlanIR):
    policy = dm_plan.policy
    return {
        "policy": policy,
        "storage_init_ops": [compile_storage_op(op, policy) for op in dm_plan.storage.init_ops],
        "step_epilogue_ops": [
            compile_storage_op(op, policy) for op in dm_plan.compaction.step_ops
        ],
    }


def compile_init_storage_ops(init_ops, policy: StoragePolicyIR):
    return [compile_storage_op(op, policy) for op in init_ops]


def run_storage_ops(ops, world, *, profile: Optional[dict] = None):
    if not ops:
        return 0.0
    start = time.perf_counter()
    for op in ops:
        op(world, profile=profile)
    elapsed = time.perf_counter() - start
    if profile is not None:
        profile["storage_exec_s"] = profile.get("storage_exec_s", 0.0) + elapsed
    return elapsed
