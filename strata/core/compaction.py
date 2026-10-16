from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class CompactionPolicy:
    """When to run archetype table maintenance between simulation steps."""

    every_n_steps: int = 10
    min_fill_ratio: float = 0.0
    compact_if_holes: bool = False
    shrink_enabled: bool = True
    shrink_max_fill_ratio: float = 0.5
    shrink_headroom_factor: float = 2.0
    shrink_min_rows: int = 8

    def should_compact(self, step: int, *, live: int, capacity: int) -> bool:
        if self.every_n_steps <= 0:
            return False
        if step <= 0 or (step % self.every_n_steps) != 0:
            return False
        if capacity <= 0:
            return False
        if self.compact_if_holes and int(live) >= int(capacity):
            return False
        fill = live / float(capacity)
        return fill >= self.min_fill_ratio

    def shrink_target_capacity(
        self,
        *,
        live: int,
        capacity: int,
        max_capacity: Optional[int] = None,
        max_shrink_capacity: int = 1 << 20,
    ) -> Optional[int]:
        """Return a smaller capacity when the table is sparse enough to reclaim host RAM."""
        if not self.shrink_enabled:
            return None
        cap = int(capacity)
        live = max(0, int(live))
        if cap <= live or cap > int(max_shrink_capacity):
            return None
        if live / float(cap) > float(self.shrink_max_fill_ratio):
            return None
        factor = float(self.shrink_headroom_factor)
        if factor < 1.0:
            factor = 2.0
        target = max(live, int(math.ceil(live * factor)), int(self.shrink_min_rows))
        if max_capacity is not None:
            target = min(target, int(max_capacity))
        target = max(target, live)
        if target >= cap:
            return None
        return int(target)
