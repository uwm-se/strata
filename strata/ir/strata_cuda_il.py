from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class CudaOpKind(str, Enum):
    """Device-shaped ops lowered from StrataIL (L1.6)."""

    LINE = "line"
    DECL = "decl"
    ASSIGN = "assign"
    IF_BEGIN = "if_begin"
    ELSE_BEGIN = "else_begin"
    IF_END = "if_end"
    FOR_BEGIN = "for_begin"
    FOR_END = "for_end"
    RETURN = "return"
    BREAK = "break"
    CONTINUE = "continue"
    ATOMIC_ADD = "atomic_add"
    STRUCT_OPEN = "struct_open"
    STRUCT_CLOSE = "struct_close"


@dataclass(frozen=True)
class CudaParam:
    """Kernel formal parameter (mirrors StrataIL param records)."""

    kind: str
    name: str
    type: str
    world_name: Optional[str] = None
    scalar_type: Optional[str] = None
    ndim: Optional[int] = None

    def to_record(self) -> dict:
        out = {"kind": self.kind, "name": self.name, "type": self.type}
        if self.world_name is not None:
            out["world_name"] = self.world_name
        if self.scalar_type is not None:
            out["scalar_type"] = self.scalar_type
        if self.ndim is not None:
            out["ndim"] = int(self.ndim)
        return out


@dataclass(frozen=True)
class CudaHelper:
    """__device__ helper emitted before the kernel."""

    name: str
    source: str

    def to_record(self) -> dict:
        return {"name": self.name, "source": self.source}


@dataclass(frozen=True)
class CudaStmt:
    """One statement in linearized device code."""

    op: CudaOpKind
    indent: int = 0
    text: str = ""
    c_type: Optional[str] = None
    dest: Optional[str] = None
    src: Optional[str] = None

    def to_record(self) -> dict:
        out: dict = {"op": self.op.value, "indent": int(self.indent)}
        if self.text:
            out["text"] = self.text
        if self.c_type is not None:
            out["c_type"] = self.c_type
        if self.dest is not None:
            out["dest"] = self.dest
        if self.src is not None:
            out["src"] = self.src
        return out


@dataclass(frozen=True)
class CudaKernelIL:
    """Strata-CUDA-IL for one @system × archetype dense map kernel."""

    system: str
    group: str
    operator: str
    archetype_id: int
    signature: Tuple[str, ...]
    query: dict
    reads: Tuple[str, ...]
    writes: Tuple[str, ...]
    params: Tuple[CudaParam, ...]
    row_index: str
    thread_index: str
    body: Tuple[CudaStmt, ...]
    helpers: Tuple[CudaHelper, ...] = ()
    uses_structural_queue: bool = False
    direct_spawn_arch_ids: Tuple[int, ...] = ()

    def to_record(self) -> dict:
        return {
            "system": self.system,
            "group": self.group,
            "operator": self.operator,
            "archetype_id": int(self.archetype_id),
            "signature": list(self.signature),
            "query": dict(self.query),
            "reads": list(self.reads),
            "writes": list(self.writes),
            "params": [p.to_record() for p in self.params],
            "row_index": self.row_index,
            "thread_index": self.thread_index,
            "body": [s.to_record() for s in self.body],
            "helpers": [h.to_record() for h in self.helpers],
            "uses_structural_queue": bool(self.uses_structural_queue),
            "direct_spawn_arch_ids": [int(arch_id) for arch_id in self.direct_spawn_arch_ids],
        }


@dataclass(frozen=True)
class CudaModuleIL:
    kernels: Tuple[CudaKernelIL, ...]

    def to_record(self) -> dict:
        return {"kernels": [k.to_record() for k in self.kernels]}
