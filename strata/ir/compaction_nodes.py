from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from .storage_nodes import StorageOpIR


@dataclass(frozen=True)
class CompactionPlanIR:
    """Scheduled per-step table maintenance (hole pack, shrink, host/GPU sync)."""

    every_n_steps: int
    min_fill_ratio: float
    shrink_enabled: bool
    shrink_max_fill_ratio: float
    shrink_headroom_factor: float
    shrink_min_rows: int
    step_ops: Tuple["StorageOpIR", ...]

    @property
    def enabled(self) -> bool:
        return int(self.every_n_steps) > 0 and len(self.step_ops) > 0

    def to_record(self) -> dict:
        return {
            "enabled": self.enabled,
            "every_n_steps": int(self.every_n_steps),
            "min_fill_ratio": float(self.min_fill_ratio),
            "shrink_enabled": bool(self.shrink_enabled),
            "shrink_max_fill_ratio": float(self.shrink_max_fill_ratio),
            "shrink_headroom_factor": float(self.shrink_headroom_factor),
            "shrink_min_rows": int(self.shrink_min_rows),
            "step_ops": [op.to_record() for op in self.step_ops],
        }
