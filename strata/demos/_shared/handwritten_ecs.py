"""Small CuPy ECS helpers for handwritten demo baselines.

The handwritten demos intentionally avoid Strata's compiler/runtime, but they
still need to exercise the same ECS model: component columns are grouped by
archetype and structural edits are flushed between simulation stages. Device
synchronization happens inside ``apply_structural`` when queued spawn, destroy,
or transition commands are present.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cupy as cp


@dataclass
class HandwrittenArchetype:
    signature: tuple[str, ...]
    capacity: int
    column_specs: dict[str, object]
    columns: dict[str, cp.ndarray] = field(init=False)
    entity_ids: cp.ndarray = field(init=False)
    size: int = 0
    use_compact_destroy: bool = False

    def __post_init__(self):
        self.columns = {
            name: cp.zeros((int(self.capacity),), dtype=dtype)
            for name, dtype in self.column_specs.items()
        }
        self.entity_ids = cp.full((int(self.capacity),), -1, dtype=cp.int32)

    @property
    def live_count(self) -> int:
        return int(self.size)

    def room(self) -> int:
        return max(0, int(self.capacity) - int(self.size))

    def append(self, values: dict[str, object], entity_ids):
        entity_ids = cp.asarray(entity_ids, dtype=cp.int32)
        add_count = int(entity_ids.size)
        if add_count <= 0:
            return 0
        if add_count > self.room():
            raise ValueError(f"archetype {self.signature} is full")
        start = int(self.size)
        stop = start + add_count
        self.entity_ids[start:stop] = entity_ids
        for name, column in self.columns.items():
            value = values.get(name, 0)
            column[start:stop] = value
        self.size = stop
        return add_count

    def compact_keep_mask(self, keep_mask):
        keep_mask = cp.asarray(keep_mask, dtype=cp.bool_)
        live = int(self.size)
        if live <= 0:
            return cp.empty((0,), dtype=cp.int32)
        keep_idx = cp.flatnonzero(keep_mask[:live])
        new_count = int(keep_idx.size)
        removed = self.entity_ids[:live][~keep_mask[:live]]
        if new_count > 0:
            self.entity_ids[:new_count] = self.entity_ids[keep_idx]
            for name, column in self.columns.items():
                column[:new_count] = column[keep_idx]
        if new_count < live:
            self.entity_ids[new_count:live] = -1
            for column in self.columns.values():
                column[new_count:live] = 0
        self.size = new_count
        return removed.astype(cp.int32, copy=False)

    def remove_rows_swap_pop(self, rows):
        rows = cp.unique(cp.asarray(rows, dtype=cp.int32))
        live = int(self.size)
        if live <= 0 or int(rows.size) <= 0:
            return cp.empty((0,), dtype=cp.int32)
        rows = rows[(rows >= 0) & (rows < live)]
        if int(rows.size) <= 0:
            return cp.empty((0,), dtype=cp.int32)
        removed = self.entity_ids[rows].copy()
        for row in sorted((int(r) for r in cp.asnumpy(rows)), reverse=True):
            last = int(self.size) - 1
            if row < last:
                self.entity_ids[row] = self.entity_ids[last]
                for column in self.columns.values():
                    column[row] = column[last]
            self.entity_ids[last] = -1
            for column in self.columns.values():
                column[last] = 0
            self.size = last
        return removed.astype(cp.int32, copy=False)

    def gather_rows(self, rows):
        rows = cp.asarray(rows, dtype=cp.int32)
        return {
            "entity_ids": self.entity_ids[rows].copy(),
            "columns": {name: column[rows].copy() for name, column in self.columns.items()},
        }


class HandwrittenArchetypeWorld:
    """Archetype tables plus a structural command buffer for handwritten demos."""

    def __init__(self):
        self.archetypes: dict[tuple[str, ...], HandwrittenArchetype] = {}
        self._next_entity_id = 0
        self._spawn_commands: list[tuple[tuple[str, ...], dict[str, object], int | None]] = []
        self._destroy_masks: dict[tuple[str, ...], cp.ndarray] = {}
        self._transition_commands: list[tuple[tuple[str, ...], tuple[str, ...], cp.ndarray, dict[str, object]]] = []
        self._structural_pending = False

    def has_pending_structural(self) -> bool:
        return bool(self._structural_pending)

    def _mark_structural_pending(self) -> None:
        self._structural_pending = True

    def declare_archetype(self, signature, *, capacity, columns, use_compact_destroy=False):
        key = tuple(signature)
        arch = HandwrittenArchetype(key, int(capacity), dict(columns))
        arch.use_compact_destroy = bool(use_compact_destroy)
        self.archetypes[key] = arch
        return arch

    def archetype(self, signature):
        return self.archetypes[tuple(signature)]

    def spawn_immediate(self, signature, values, *, count=1):
        arch = self.archetype(signature)
        count = int(count)
        entity_ids = cp.arange(self._next_entity_id, self._next_entity_id + count, dtype=cp.int32)
        self._next_entity_id += count
        return arch.append(values, entity_ids)

    def queue_spawn(self, signature, values, *, count=None):
        self._mark_structural_pending()
        self._spawn_commands.append((tuple(signature), dict(values), None if count is None else int(count)))

    def queue_destroy_mask(self, signature, destroy_mask):
        key = tuple(signature)
        arch = self.archetype(key)
        live = int(arch.size)
        if live <= 0:
            return
        mask = cp.asarray(destroy_mask, dtype=cp.bool_)[:live]
        existing = self._destroy_masks.get(key)
        self._destroy_masks[key] = mask.copy() if existing is None else (existing[:live] | mask)
        self._mark_structural_pending()

    def queue_destroy_rows(self, signature, rows):
        arch = self.archetype(signature)
        live = int(arch.size)
        if live <= 0:
            return
        mask = cp.zeros((live,), dtype=cp.bool_)
        rows = cp.asarray(rows, dtype=cp.int32)
        if int(rows.size) > 0:
            mask[rows] = True
        self.queue_destroy_mask(signature, mask)

    def queue_transition_rows(self, src_signature, rows, dst_signature, values=None):
        rows = cp.asarray(rows, dtype=cp.int32)
        if int(rows.size) <= 0:
            return
        self._mark_structural_pending()
        self._transition_commands.append((tuple(src_signature), tuple(dst_signature), rows.copy(), dict(values or {})))
        self.queue_destroy_rows(src_signature, rows)

    def apply_structural(self):
        if not self._structural_pending:
            return {}

        transition_payloads = []
        for src_sig, dst_sig, rows, overrides in self._transition_commands:
            src = self.archetype(src_sig)
            payload = src.gather_rows(rows)
            dst = self.archetype(dst_sig)
            values = {}
            for name in dst.columns:
                values[name] = overrides[name] if name in overrides else payload["columns"].get(name, 0)
            transition_payloads.append((dst_sig, values, payload["entity_ids"]))

        removed = {}
        for sig, destroy_mask in list(self._destroy_masks.items()):
            arch = self.archetype(sig)
            live = int(arch.size)
            if live <= 0:
                continue
            mask = destroy_mask[:live]
            if not bool(cp.any(mask)):
                continue
            if arch.use_compact_destroy:
                removed[sig] = arch.compact_keep_mask(~mask)
            else:
                destroy_rows = cp.flatnonzero(mask)
                removed[sig] = arch.remove_rows_swap_pop(destroy_rows)

        for dst_sig, values, entity_ids in transition_payloads:
            self.archetype(dst_sig).append(values, entity_ids)

        for sig, values, count_override in self._spawn_commands:
            arch = self.archetype(sig)
            inferred = None
            for value in values.values():
                if hasattr(value, "shape") and len(value.shape) > 0:
                    inferred = int(value.shape[0])
                    break
            count = int(count_override if count_override is not None else (inferred if inferred is not None else 1))
            count = min(count, arch.room())
            if count <= 0:
                continue
            entity_ids = cp.arange(self._next_entity_id, self._next_entity_id + count, dtype=cp.int32)
            self._next_entity_id += count
            sliced_values = {}
            for name, value in values.items():
                if hasattr(value, "shape") and len(value.shape) > 0:
                    sliced_values[name] = value[:count]
                else:
                    sliced_values[name] = value
            arch.append(sliced_values, entity_ids)

        self._spawn_commands.clear()
        self._destroy_masks.clear()
        self._transition_commands.clear()
        self._structural_pending = False
        cp.cuda.runtime.deviceSynchronize()
        return removed
