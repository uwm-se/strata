from .backends import gpu_ops
from .backends.cupy_backend.strata_jit import configure_jit_backend, current_jit_backend
from .backends.gpu_ops import get_jit_cache, set_backend as set_gpu_backend
from .sim import Simulation
from .frontend.decorators import BUFFER_LENGTH, DEVICE, ENTITY_ROWS, SCALAR, component, resource, system
from .frontend.device import (
    alloc_list_slot,
    atomic_add,
    block_barrier,
    buffer,
    claim_slot,
    cos,
    release_slot,
    sin,
    sqrt,
)
from .frontend.structural import add_component, destroy_entity, remove_component, spawn_entity
from .frontend.query import all, exact
from .frontend.types import f32, i32, u8
from .ecs.archetype import ArchetypeTable
from .core.column import Column, ColumnView
from .core.compaction import CompactionPolicy
from .ecs.paging import PagingConfig

__all__ = [
    "Simulation",
    "configure_jit_backend",
    "current_jit_backend",
    "get_jit_cache",
    "set_gpu_backend",
    "gpu_ops",
    "component",
    "resource",
    "system",
    "buffer",
    "atomic_add",
    "block_barrier",
    "spawn_entity",
    "destroy_entity",
    "add_component",
    "remove_component",
    "claim_slot",
    "alloc_list_slot",
    "release_slot",
    "sin",
    "cos",
    "sqrt",
    "all",
    "exact",
    "DEVICE",
    "ENTITY_ROWS",
    "BUFFER_LENGTH",
    "SCALAR",
    "f32",
    "i32",
    "u8",
    "ArchetypeTable",
    "Column",
    "ColumnView",
    "CompactionPolicy",
    "PagingConfig",
]
