from __future__ import annotations

from ..core.compaction import CompactionPolicy
from .compaction_nodes import CompactionPlanIR
from .storage_nodes import StorageOpKind, StorageOpIR, StoragePolicyIR, TableRef


def build_compaction_plan(world, policy: StoragePolicyIR) -> CompactionPlanIR:
    """Freeze compaction policy and emit per-table COMPACT ops for the step epilogue."""
    compaction: CompactionPolicy = world.compaction
    ops: list[StorageOpIR] = []
    if int(compaction.every_n_steps) > 0 and policy.gpu_resident:
        for desc in policy.tables:
            if desc.initial_capacity <= 0:
                continue
            ops.append(
                StorageOpIR(
                    kind=StorageOpKind.COMPACT,
                    table=TableRef.from_descriptor(desc),
                    reason="step_epilogue_compaction",
                )
            )
    return CompactionPlanIR(
        every_n_steps=int(compaction.every_n_steps),
        min_fill_ratio=float(compaction.min_fill_ratio),
        shrink_enabled=bool(compaction.shrink_enabled),
        shrink_max_fill_ratio=float(compaction.shrink_max_fill_ratio),
        shrink_headroom_factor=float(compaction.shrink_headroom_factor),
        shrink_min_rows=int(compaction.shrink_min_rows),
        step_ops=tuple(ops),
    )
