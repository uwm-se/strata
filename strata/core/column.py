from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    import cupy as cp
    import numpy as np

    from ..ecs.archetype import Archetype


class Residency(str, Enum):
    DEVICE = "device"
    HOST = "host"
    EVICTED = "evicted"


@dataclass
class Column:
    """CuPy-like handle for one SoA component field column in an archetype table."""

    archetype: Archetype
    key: str
    dtype: object
    residency: Residency = Residency.HOST

    @property
    def capacity(self) -> int:
        if self.archetype.fixed_capacity:
            return int(self.archetype.capacity)
        return max(int(self.archetype.size), 0)

    @property
    def live(self) -> int:
        return int(self.archetype.size)

    def cpu_array(self) -> np.ndarray:
        return self.archetype.columns_cpu[self.key]

    def gpu_array(self) -> Optional[cp.ndarray]:
        return self.archetype.columns_gpu.get(self.key)

    def touch(self, step: int) -> None:
        if self.archetype.world is not None and self.archetype.world.paging is not None:
            self.archetype.world.paging.record_archetype_touch(self.archetype, step)

    def page_id(self) -> str:
        return f"arch{self.archetype.id}:{self.key}"

    def ensure_device(self, *, stream=None):
        world = self.archetype.world
        if world is None:
            raise RuntimeError("Column is not attached to a World")
        if world.paging is not None:
            return world.paging.ensure_column_on_device(self, stream=stream)
        from ..backends import gpu_ops

        arr = self.archetype.columns_gpu.get(self.key)
        if arr is None:
            arr = gpu_ops.asarray(self.archetype.columns_cpu[self.key])
            self.archetype.columns_gpu[self.key] = arr
        self.residency = Residency.DEVICE
        return arr

    def evict_to_host(self, *, stream=None) -> None:
        world = self.archetype.world
        if world is None or world.paging is None:
            return
        world.paging.evict_archetype_to_host(self.archetype, stream=stream)


class ColumnView:
    """Lightweight read-only view over a column slice [0:live)."""

    def __init__(self, column: Column):
        self.column = column

    def __len__(self) -> int:
        return self.column.live

    def device(self, *, stream=None):
        arr = self.column.ensure_device(stream=stream)
        return arr[: self.column.live]

    def host(self):
        return self.column.cpu_array()[: self.column.live]
