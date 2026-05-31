from __future__ import annotations

import numpy as np

from ..core.column import Column


class Archetype:
    def __init__(self, archetype_id: int, component_types: tuple, *, capacity=None, world=None):
        self.id = archetype_id
        self.component_types = tuple(sorted(component_types, key=lambda c: c.__name__))
        self.signature = tuple(c.__name__ for c in self.component_types)
        self.capacity = capacity
        self.fixed_capacity = capacity is not None
        self.size = 0
        self.world = world
        self.columns_cpu = {}
        self.columns_gpu = {}
        self.entity_ids_cpu = (
            np.full((capacity,), -1, dtype=np.int32)
            if self.fixed_capacity
            else np.empty((0,), dtype=np.int32)
        )
        self.entity_ids_gpu = None
        self.live_count_gpu = None
        self.row_chunk_gpu = {}
        self.row_chunk_resident = set()
        self.max_capacity = None
        self.growth_enabled = None
        self.growth_factor = None
        self.initial_capacity = int(capacity) if capacity is not None else None

    def has(self, comp_type):
        return comp_type in self.component_types

    def column(self, field_key: str) -> Column:
        schema_dtype = None
        if self.world is not None:
            for comp_type in self.component_types:
                comp_name = comp_type.__name__
                if field_key.startswith(f"{comp_name}."):
                    schema = self.world.component_schemas[comp_type]
                    fname = field_key.split(".", 1)[1]
                    for name, ftype in schema.fields:
                        if name == fname:
                            schema_dtype = ftype
                            break
        return Column(self, field_key, schema_dtype)

    def columns(self) -> list[Column]:
        return [self.column(key) for key in self.columns_cpu]

    def as_table(self) -> "ArchetypeTable":
        return ArchetypeTable(self)


class ArchetypeTable:
    """Python-facing archetype table (SoA bundle + entity ids)."""

    def __init__(self, archetype: Archetype):
        self._arch = archetype

    @property
    def signature(self):
        return self._arch.signature

    @property
    def live(self) -> int:
        return int(self._arch.size)

    @property
    def capacity(self) -> int:
        return int(self._arch.capacity or 0)

    def column(self, field_key: str) -> Column:
        return self._arch.column(field_key)
