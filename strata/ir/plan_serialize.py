from __future__ import annotations

from .compaction_nodes import CompactionPlanIR
from .memory_nodes import MemoryPlanIR
from .storage_nodes import DynamicMemoryPlanIR, StorageOpIR, StoragePlanIR


def _slim_storage_op(op: StorageOpIR) -> dict:
    return {
        "op": op.kind.value,
        "table": int(op.table.archetype_id),
        "min_rows": int(op.min_rows),
        "reason": op.reason,
        "max_new_rows": None if op.max_new_rows is None else int(op.max_new_rows),
    }


def compaction_to_slim_record(plan: CompactionPlanIR) -> dict:
    return {
        "enabled": plan.enabled,
        "every_n_steps": int(plan.every_n_steps),
        "min_fill_ratio": float(plan.min_fill_ratio),
        "shrink_enabled": bool(plan.shrink_enabled),
        "shrink_max_fill_ratio": float(plan.shrink_max_fill_ratio),
        "shrink_headroom_factor": float(plan.shrink_headroom_factor),
        "shrink_min_rows": int(plan.shrink_min_rows),
        "ops": [_slim_storage_op(op) for op in plan.step_ops],
    }


def storage_plan_to_slim_record(plan: StoragePlanIR, *, policy_tables: dict) -> dict:
    return {
        "init_ops": [_slim_storage_op(op) for op in plan.init_ops],
        "stages": [
            {
                "stage_name": stage.stage_name,
                "storage_ops_before": [_slim_storage_op(op) for op in stage.storage_ops_before],
                "storage_ops_before_structural": [
                    _slim_storage_op(op) for op in stage.storage_ops_before_structural
                ],
                "storage_ops_after_structural": [
                    _slim_storage_op(op) for op in stage.storage_ops_after_structural
                ],
            }
            for stage in plan.stages
        ],
        "symbols": {"tables": policy_tables},
    }


def _slim_mem_op(op) -> dict:
    arch_ids = [int(a.archetype_id) for a in op.archetypes]
    return {"op": op.kind.value, "archetypes": arch_ids, "reason": op.reason}


def memory_plan_to_slim_record(plan: MemoryPlanIR) -> dict:
    return {
        "stages": [
            {
                "stage_name": stage.stage_name,
                "mem_ops_before": [_slim_mem_op(op) for op in stage.mem_ops_before],
                "mem_ops_after": [_slim_mem_op(op) for op in stage.mem_ops_after],
                "mem_ops_before_structural": [
                    _slim_mem_op(op) for op in stage.mem_ops_before_structural
                ],
            }
            for stage in plan.stages
        ]
    }


def dynamic_memory_plan_to_slim_record(dm_plan: DynamicMemoryPlanIR) -> dict:
    policy = dm_plan.policy
    tables = {
        int(desc.archetype_id): {
            "signature": list(desc.signature),
            "capacity_policy": desc.capacity_policy.value,
            "initial_capacity": int(desc.initial_capacity),
            "max_capacity": desc.max_capacity,
            "growth": desc.growth.to_record(),
            "row_bytes": int(desc.row_bytes),
        }
        for desc in policy.tables
    }
    return {
        "policy": {
            "gpu_resident": bool(policy.gpu_resident),
            "default_growth": policy.default_growth.to_record(),
            "entity_pool": policy.entity_pool.to_record() if policy.entity_pool else None,
        },
        "symbols": {"tables": tables},
        "storage": storage_plan_to_slim_record(dm_plan.storage, policy_tables=tables),
        "compaction": compaction_to_slim_record(dm_plan.compaction),
    }
