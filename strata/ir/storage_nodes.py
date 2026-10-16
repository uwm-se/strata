from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class CapacityPolicy(str, Enum):
    """How an archetype table's row storage may change at runtime."""

    FIXED = "fixed"
    BOUNDED = "bounded"
    GROWABLE = "growable"


class StorageOpKind(str, Enum):
    RESERVE = "reserve"
    ENSURE_SPAWN_ROOM = "ensure_spawn_room"
    GROW = "grow"
    GROW_ENTITY_POOL = "grow_entity_pool"
    COMPACT = "compact"


@dataclass(frozen=True)
class GrowthPolicyIR:
    """IR-level growth semantics for a table or entity pool."""

    enabled: bool
    growth_factor: float = 2.0

    def to_record(self) -> dict:
        return {"enabled": self.enabled, "growth_factor": self.growth_factor}


@dataclass(frozen=True)
class TableDescriptorIR:
    """Compile-time descriptor for one archetype SoA table."""

    archetype_id: int
    signature: Tuple[str, ...]
    capacity_policy: CapacityPolicy
    initial_capacity: int
    max_capacity: Optional[int]
    growth: GrowthPolicyIR
    row_bytes: int = 0

    def to_record(self) -> dict:
        return {
            "archetype_id": self.archetype_id,
            "signature": list(self.signature),
            "capacity_policy": self.capacity_policy.value,
            "initial_capacity": self.initial_capacity,
            "max_capacity": self.max_capacity,
            "growth": self.growth.to_record(),
            "row_bytes": self.row_bytes,
        }


@dataclass(frozen=True)
class EntityPoolIR:
    """GPU structural entity id pool + command queue capacities."""

    initial_capacity: int
    command_capacity: int
    growth: GrowthPolicyIR

    def to_record(self) -> dict:
        return {
            "initial_capacity": self.initial_capacity,
            "command_capacity": self.command_capacity,
            "growth": self.growth.to_record(),
        }


@dataclass(frozen=True)
class StoragePolicyIR:
    """Global dynamic-memory policy frozen at compile time."""

    gpu_resident: bool
    default_growth: GrowthPolicyIR
    tables: Tuple[TableDescriptorIR, ...]
    entity_pool: Optional[EntityPoolIR]
    check_fixed_capacity: bool = True

    def table_for(self, archetype_id: int) -> Optional[TableDescriptorIR]:
        for table in self.tables:
            if table.archetype_id == archetype_id:
                return table
        return None

    def to_record(self) -> dict:
        return {
            "gpu_resident": self.gpu_resident,
            "default_growth": self.default_growth.to_record(),
            "tables": [t.to_record() for t in self.tables],
            "entity_pool": self.entity_pool.to_record() if self.entity_pool else None,
            "check_fixed_capacity": bool(self.check_fixed_capacity),
        }


@dataclass(frozen=True)
class TableRef:
    """Reference to a table inside a storage op (snapshot of descriptor fields)."""

    archetype_id: int
    signature: Tuple[str, ...]
    capacity_policy: CapacityPolicy
    initial_capacity: int
    max_capacity: Optional[int]
    growth: GrowthPolicyIR

    @classmethod
    def from_descriptor(cls, desc: TableDescriptorIR) -> TableRef:
        return cls(
            archetype_id=desc.archetype_id,
            signature=desc.signature,
            capacity_policy=desc.capacity_policy,
            initial_capacity=desc.initial_capacity,
            max_capacity=desc.max_capacity,
            growth=desc.growth,
        )

    def to_record(self) -> dict:
        return {
            "archetype_id": self.archetype_id,
            "signature": list(self.signature),
            "capacity_policy": self.capacity_policy.value,
            "initial_capacity": self.initial_capacity,
            "max_capacity": self.max_capacity,
            "growth": self.growth.to_record(),
        }


@dataclass(frozen=True)
class StorageOpIR:
    kind: StorageOpKind
    table: TableRef
    min_rows: int = 0
    reason: str = ""
    # Surviving spawns this stage can add to ``table``.
    # None means the count is not known and the runtime must read the GPU.
    max_new_rows: Optional[int] = None

    def to_record(self) -> dict:
        return {
            "kind": self.kind.value,
            "table": self.table.to_record(),
            "min_rows": self.min_rows,
            "reason": self.reason,
            "max_new_rows": self.max_new_rows,
        }


@dataclass(frozen=True)
class StageStoragePlanIR:
    stage_name: str
    execution_domain: str
    storage_ops_before: Tuple[StorageOpIR, ...]
    storage_ops_before_structural: Tuple[StorageOpIR, ...]
    storage_ops_after_structural: Tuple[StorageOpIR, ...]

    def to_record(self) -> dict:
        def ops(xs: Tuple[StorageOpIR, ...]) -> list:
            return [op.to_record() for op in xs]

        return {
            "stage_name": self.stage_name,
            "execution_domain": self.execution_domain,
            "storage_ops_before": ops(self.storage_ops_before),
            "storage_ops_before_structural": ops(self.storage_ops_before_structural),
            "storage_ops_after_structural": ops(self.storage_ops_after_structural),
        }


@dataclass(frozen=True)
class StoragePlanIR:
    init_ops: Tuple[StorageOpIR, ...]
    stages: Tuple[StageStoragePlanIR, ...]

    def to_record(self) -> dict:
        return {
            "init_ops": [op.to_record() for op in self.init_ops],
            "stages": [stage.to_record() for stage in self.stages],
        }


@dataclass(frozen=True)
class DynamicMemoryPlanIR:
    """Unified compile-time plan for GPU/ECS dynamic storage (policy + scheduled ops)."""

    policy: StoragePolicyIR
    storage: StoragePlanIR
    compaction: "CompactionPlanIR"

    def to_record(self) -> dict:
        return {
            "policy": self.policy.to_record(),
            "storage": self.storage.to_record(),
            "compaction": self.compaction.to_record(),
        }
