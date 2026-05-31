"""Row-range chunk helpers for archetype table GPU paging (not column-wise)."""

from __future__ import annotations

from typing import Optional, Tuple


def row_bytes_for_archetype(arch, world) -> int:
    total = 4  # entity_ids int32
    for comp_type in arch.component_types:
        schema = world.component_schemas[comp_type]
        for _fname, ftype in schema.fields:
            total += 4 if ftype.c_type == "float" else 4
    return total


def resolved_chunk_rows(paging_config, arch, world) -> Optional[int]:
    if not paging_config.enabled:
        return None
    chunk_rows = getattr(paging_config, "chunk_rows", None)
    if chunk_rows is None or int(chunk_rows) <= 0:
        return None
    if not arch.fixed_capacity or int(arch.capacity) <= int(chunk_rows):
        return None
    return int(chunk_rows)


def chunk_count(arch, chunk_rows: int) -> int:
    cap = int(arch.capacity)
    return (cap + int(chunk_rows) - 1) // int(chunk_rows)


def chunk_row_range(arch, chunk_idx: int, chunk_rows: int) -> Tuple[int, int]:
    start = int(chunk_idx) * int(chunk_rows)
    end = min(start + int(chunk_rows), int(arch.capacity))
    return start, end


def chunk_page_id(archetype_id: int, chunk_idx: int) -> str:
    return f"arch{int(archetype_id)}:chunk{int(chunk_idx)}"


def live_row_count(arch) -> int:
    if arch.live_count_gpu is not None:
        return int(arch.live_count_gpu.get()[0])
    return int(arch.size)


def row_chunk_indices_for_live(arch, chunk_rows: int) -> list[int]:
    """Chunk indices overlapping ``[0, live_count)`` (skip empty tail of fixed-capacity tables)."""
    live = live_row_count(arch)
    if live <= 0:
        return []
    last_chunk = (live - 1) // int(chunk_rows)
    return list(range(last_chunk + 1))
