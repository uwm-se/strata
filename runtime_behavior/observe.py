"""Host-side samples of paging and archetype capacity.

These reads use the Python residency sets and archetype objects. They do not
download simulation columns and they do not change eviction or growth policy.
"""

from __future__ import annotations

import csv
from pathlib import Path


def resident_page_ids(world) -> set[str]:
    paging = getattr(world, "paging", None)
    if paging is None or not getattr(world.paging_config, "enabled", False):
        return set()
    pages: set[str] = set()
    for arch in world.archetypes.values():
        chunks = getattr(arch, "row_chunk_resident", None) or set()
        if chunks:
            for chunk_idx in chunks:
                pages.add(f"arch{int(arch.id)}:chunk{int(chunk_idx)}")
            continue
        if getattr(arch, "columns_gpu", None):
            pages.add(f"arch{int(arch.id)}")
    return pages


def table_page_counts(world, arch) -> tuple[int, int]:
    """Return (resident pages, pages in the full table) for one archetype."""
    paging = getattr(world, "paging", None)
    chunks = getattr(arch, "row_chunk_resident", None) or set()
    if paging is not None and paging.chunk_rows_for(arch) is not None:
        return len(chunks), int(paging.row_chunk_count(arch))
    resident = 1 if chunks or getattr(arch, "columns_gpu", None) else 0
    return resident, 1


def pages_touched_this_step(world) -> int:
    paging = getattr(world, "paging", None)
    if paging is None:
        return 0
    step = int(world.sim_step)
    return sum(1 for value in paging._touch_step.values() if int(value) == step)


def transfer_counts(before: set[str], after: set[str], evict_before: int, evict_after: int) -> dict[str, int]:
    uploaded = after - before
    evicted_ids = before - after
    evict_events = max(0, int(evict_after) - int(evict_before))
    # A page evicted and uploaded again in the same step stays in ``after``.
    hidden_reupload = max(0, evict_events - len(evicted_ids))
    pages_uploaded = len(uploaded) + hidden_reupload
    return {
        "pages_uploaded": pages_uploaded,
        "pages_evicted": evict_events,
        "pages_transferred": pages_uploaded + evict_events,
    }


def eviction_count(world) -> int:
    paging = getattr(world, "paging", None)
    if paging is None:
        return 0
    return int(getattr(paging, "_eviction_count", 0))


def resident_bytes(world) -> int:
    paging = getattr(world, "paging", None)
    if paging is None:
        return 0
    return int(getattr(paging, "_device_bytes", 0))


def find_archetype(world, component_names: set[str]):
    for arch in world.archetypes.values():
        names = {component.__name__ for component in arch.component_types}
        if names == component_names:
            return arch
    raise KeyError(f"no archetype with components {sorted(component_names)}")


def write_csv(path: Path, rows: list[dict], fieldnames: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
