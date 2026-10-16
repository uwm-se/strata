from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Tuple


class OpKind(str, Enum):
    """Closed Strata-HL opcode set (ECS device kernels)."""

    LOCAL_DEF = "local.def"
    LOCAL_SET = "local.set"
    STORE = "store"
    BINOP = "binop"
    CMP = "cmp"
    BOOLOP = "boolop"
    UNARY = "unary"
    CALL = "call"
    EMIT_SPAWN = "emit.spawn"
    EMIT_DESTROY = "emit.destroy"
    EMIT_ADD_COMPONENT = "emit.add_component"
    EMIT_REMOVE_COMPONENT = "emit.remove_component"
    ATOMIC_ADD = "atomic.add"
    EMIT_RELEASE_SLOT = "emit.release_slot"
    FOR_RANGE = "for.range"
    BREAK = "break"
    CONTINUE = "continue"
    BARRIER = "barrier"


class TermKind(str, Enum):
    BR = "br"
    RET = "ret"
    FOR_RANGE = "for.range"


@dataclass(frozen=True)
class ValueIL:
    """Typed SSA value (temps, columns, literals)."""

    kind: str
    type: str
    name: Optional[str] = None
    literal: Any = None
    param: Optional[str] = None
    field: Optional[str] = None
    buffer: Optional[str] = None
    indices: Tuple["ValueIL", ...] = ()

    def to_record(self) -> dict:
        out: dict = {"kind": self.kind, "type": self.type}
        if self.name is not None:
            out["name"] = self.name
        if self.literal is not None:
            out["literal"] = self.literal
        if self.param is not None:
            out["param"] = self.param
        if self.field is not None:
            out["field"] = self.field
        if self.buffer is not None:
            out["buffer"] = self.buffer
        if self.indices:
            out["indices"] = [v.to_record() for v in self.indices]
        return out


@dataclass(frozen=True)
class InstrIL:
    """Non-control-flow instruction in a basic block."""

    op: OpKind
    result: Optional[ValueIL] = None
    operands: Tuple[ValueIL, ...] = ()
    lhs: Optional[ValueIL] = None
    rhs: Optional[ValueIL] = None
    effect: Optional[dict] = None
    loop_var: Optional[str] = None
    loop_start: Optional[ValueIL] = None
    loop_stop: Optional[ValueIL] = None
    loop_body: Tuple["InstrIL", ...] = ()

    def to_record(self) -> dict:
        out: dict = {"op": self.op.value}
        if self.result is not None:
            out["result"] = self.result.to_record()
        if self.operands:
            out["operands"] = [v.to_record() for v in self.operands]
        if self.lhs is not None:
            out["lhs"] = self.lhs.to_record()
        if self.rhs is not None:
            out["rhs"] = self.rhs.to_record()
        if self.effect is not None:
            out["effect"] = dict(self.effect)
        if self.loop_var is not None:
            out["loop_var"] = self.loop_var
        if self.loop_start is not None:
            out["loop_start"] = self.loop_start.to_record()
        if self.loop_stop is not None:
            out["loop_stop"] = self.loop_stop.to_record()
        if self.loop_body:
            out["body"] = [i.to_record() for i in self.loop_body]
        return out


@dataclass(frozen=True)
class TerminatorIL:
    """Block-ending control flow."""

    kind: TermKind
    cond: Optional[ValueIL] = None
    then_label: Optional[str] = None
    else_label: Optional[str] = None
    has_else_branch: bool = False
    loop_var: Optional[str] = None
    loop_start: Optional[ValueIL] = None
    loop_stop: Optional[ValueIL] = None
    loop_body: Tuple[InstrIL, ...] = ()

    def to_record(self) -> dict:
        out: dict = {"kind": self.kind.value}
        if self.cond is not None:
            out["cond"] = self.cond.to_record()
        if self.then_label is not None:
            out["then"] = self.then_label
        if self.else_label is not None:
            out["else"] = self.else_label
        if self.has_else_branch:
            out["has_else_branch"] = True
        if self.loop_var is not None:
            out["loop_var"] = self.loop_var
        if self.loop_start is not None:
            out["loop_start"] = self.loop_start.to_record()
        if self.loop_stop is not None:
            out["loop_stop"] = self.loop_stop.to_record()
        if self.loop_body:
            out["body"] = [i.to_record() for i in self.loop_body]
        return out


@dataclass(frozen=True)
class BlockIL:
    """Basic block in Strata-HL CFG form."""

    label: str
    instructions: Tuple[InstrIL, ...]
    terminator: TerminatorIL

    def to_record(self) -> dict:
        return {
            "label": self.label,
            "instructions": [ins.to_record() for ins in self.instructions],
            "terminator": self.terminator.to_record(),
        }


# Legacy tree-shaped stmt (AST lowering output before CFG pass).
@dataclass(frozen=True)
class StmtIL:
    op: str
    result: Optional[ValueIL] = None
    operands: Tuple[ValueIL, ...] = ()
    lhs: Optional[ValueIL] = None
    rhs: Optional[ValueIL] = None
    test: Optional[ValueIL] = None
    then_body: Tuple["StmtIL", ...] = ()
    else_body: Tuple["StmtIL", ...] = ()
    loop_var: Optional[str] = None
    loop_start: Optional[ValueIL] = None
    loop_stop: Optional[ValueIL] = None
    loop_body: Tuple["StmtIL", ...] = ()
    effect: Optional[dict] = None

    def to_record(self) -> dict:
        out: dict = {"op": self.op}
        if self.result is not None:
            out["result"] = self.result.to_record()
        if self.operands:
            out["operands"] = [v.to_record() for v in self.operands]
        if self.lhs is not None:
            out["lhs"] = self.lhs.to_record()
        if self.rhs is not None:
            out["rhs"] = self.rhs.to_record()
        if self.test is not None:
            out["test"] = self.test.to_record()
        if self.then_body:
            out["then"] = [s.to_record() for s in self.then_body]
        if self.else_body:
            out["else"] = [s.to_record() for s in self.else_body]
        if self.loop_var is not None:
            out["loop_var"] = self.loop_var
        if self.loop_start is not None:
            out["loop_start"] = self.loop_start.to_record()
        if self.loop_stop is not None:
            out["loop_stop"] = self.loop_stop.to_record()
        if self.loop_body:
            out["body"] = [s.to_record() for s in self.loop_body]
        if self.effect is not None:
            out["effect"] = dict(self.effect)
        return out


@dataclass(frozen=True)
class StrataFunctionIL:
    """Lowered device/map system for one matching archetype."""

    system: str
    group: str
    operator: str
    archetype_id: int
    signature: Tuple[str, ...]
    query: dict
    reads: Tuple[str, ...]
    writes: Tuple[str, ...]
    params: Tuple[dict, ...]
    row_index: str
    entry: str
    blocks: Tuple[BlockIL, ...]
    body: Tuple[StmtIL, ...] = ()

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
            "params": list(self.params),
            "row_index": self.row_index,
            "entry": self.entry,
            "blocks": [block.to_record() for block in self.blocks],
            "body_tree": [stmt.to_record() for stmt in self.body],
        }


@dataclass
class StrataModuleIL:
    functions: Tuple[StrataFunctionIL, ...] = field(default_factory=tuple)

    def to_record(self) -> dict:
        return {"functions": [fn.to_record() for fn in self.functions]}
