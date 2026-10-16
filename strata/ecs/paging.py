from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class PagingConfig:
    """GPU residency for archetype SoA tables (row-chunked when large).

    Paging is **archetype-table based**, not column-wise. Large fixed-capacity
    tables are split into **row ranges** (chunks). Each chunk holds every SoA
    column for rows ``[start:end)`` plus the matching ``entity_ids`` slice.

    When ``automatic`` is True (default), chunks are uploaded on demand before
    kernels run. Eviction uses either:

    - ``resident_frames``: at most this many row-chunks stay on device. A miss
      evicts the least-recently-used row-chunk and the working set is kept
      across systems. Host structural apply writes resident chunks back and
      refreshes the dirty ones instead of dropping them.
    - ``device_budget_bytes`` (tracked bytes resident on device), if set and
      ``resident_frames`` is unset. That path keeps one chunk of the archetype
      at a time.
    - ``cudaMemGetInfo`` free VRAM vs ``headroom_bytes``, if neither cap is set.

    Host keeps the full table in ``columns_cpu``. Large chunked tables use host
    structural apply (no full-GPU materialization).

    Paging is **on by default** (``enabled=True``, ``automatic=True``).
    Disable with ``configure_paging(enabled=False)`` for full eager GPU upload.
    """

    enabled: bool = True
    automatic: bool = True
    device_budget_bytes: Optional[int] = None
    resident_frames: Optional[int] = None
    pin_host: bool = True
    headroom_bytes: int = 8 * 1024 * 1024
    chunk_rows: Optional[int] = 262144

    def resolved_budget(self) -> Optional[int]:
        if not self.enabled:
            return None
        if self.automatic and self.device_budget_bytes is None:
            return None
        return self.device_budget_bytes

    def lazy_columns_at_upload(self) -> bool:
        """Defer SoA H2D until a kernel needs the archetype on device."""
        return bool(self.enabled)
