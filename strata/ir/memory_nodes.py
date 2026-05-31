from __future__ import annotations



from dataclasses import dataclass

from enum import Enum

from typing import Optional, Tuple





@dataclass(frozen=True)

class ColumnRef:

    """One SoA field column, grouped to archetype pages at runtime."""



    archetype_id: int

    field_key: str



    def page_id(self) -> str:

        return f"arch{self.archetype_id}:{self.field_key}"





@dataclass(frozen=True)

class ArchetypeRef:

    """One ECS archetype table (SoA bundle) as the paging unit."""



    archetype_id: int



    def page_id(self) -> str:

        return f"arch{self.archetype_id}"





class MemOpKind(str, Enum):

    PREFETCH = "prefetch"

    EVICT_COLD = "evict_cold"

    PIN_ALL = "pin_all"

    SYNC_STREAM = "sync_stream"





@dataclass(frozen=True)

class MemOpIR:

    kind: MemOpKind

    archetypes: Tuple[ArchetypeRef, ...] = ()

    columns: Tuple[ColumnRef, ...] = ()

    reason: str = ""





@dataclass(frozen=True)

class StageMemoryPlanIR:

    stage_name: str

    execution_domain: str

    prefetch: Tuple[ArchetypeRef, ...]

    evict_after: Tuple[ArchetypeRef, ...]

    pin_all_before_structural: bool

    budget_bytes: Optional[int]

    estimated_working_set_bytes: int

    mem_ops_before: Tuple[MemOpIR, ...]

    mem_ops_after: Tuple[MemOpIR, ...]

    mem_ops_before_structural: Tuple[MemOpIR, ...]



    def to_record(self) -> dict:

        def archetypes(xs):

            return [{"archetype_id": a.archetype_id} for a in xs]



        def cols(xs):

            return [{"archetype_id": c.archetype_id, "field_key": c.field_key} for c in xs]



        def ops(xs):

            return [

                {

                    "kind": op.kind.value,

                    "archetypes": archetypes(op.archetypes),

                    "columns": cols(op.columns),

                    "reason": op.reason,

                }

                for op in xs

            ]



        return {

            "stage_name": self.stage_name,

            "execution_domain": self.execution_domain,

            "prefetch": archetypes(self.prefetch),

            "evict_after": archetypes(self.evict_after),

            "pin_all_before_structural": self.pin_all_before_structural,

            "budget_bytes": self.budget_bytes,

            "estimated_working_set_bytes": self.estimated_working_set_bytes,

            "mem_ops_before": ops(self.mem_ops_before),

            "mem_ops_after": ops(self.mem_ops_after),

            "mem_ops_before_structural": ops(self.mem_ops_before_structural),

        }





@dataclass(frozen=True)

class MemoryPlanIR:

    stages: Tuple[StageMemoryPlanIR, ...]



    def to_record(self) -> dict:

        return {"stages": [stage.to_record() for stage in self.stages]}

