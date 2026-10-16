from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BufferSpec:
    world_name: str
    scalar_type: object
    ndim: int = 1

    def __post_init__(self):
        object.__setattr__(self, "__strata_kind__", "buffer")
        if self.ndim < 1:
            raise ValueError("Buffer ndim must be at least 1")


def buffer(name, scalar_type, *, ndim=1):
    return BufferSpec(name, scalar_type, ndim=ndim)


def atomic_add(_buffer, *_args):
    raise RuntimeError("strata.atomic_add is only valid inside device systems")


def block_barrier():
    raise RuntimeError("strata.block_barrier is only valid inside device systems")


def sqrt(_value):
    raise RuntimeError("strata.sqrt is only valid inside device systems")


def sin(_value):
    raise RuntimeError("strata.sin is only valid inside device systems")


def cos(_value):
    raise RuntimeError("strata.cos is only valid inside device systems")


def claim_slot(_free_stack, _free_count):
    raise RuntimeError("strata.claim_slot is only valid inside device systems")


def alloc_list_slot(_active_count):
    raise RuntimeError("strata.alloc_list_slot is only valid inside device systems")


def release_slot(_free_stack, _free_count, _idx):
    raise RuntimeError("strata.release_slot is only valid inside device systems")
