from __future__ import annotations

from .strata_il import (
    BlockIL,
    InstrIL,
    OpKind,
    StmtIL,
    TermKind,
    TerminatorIL,
    ValueIL,
)

_OP_MAP: dict[str, OpKind] = {op.value: op for op in OpKind}


def _op_kind(name: str) -> OpKind:
    try:
        return _OP_MAP[name]
    except KeyError as exc:
        raise ValueError(f"Unknown StrataIL opcode: {name}") from exc


def stmt_to_instr(stmt: StmtIL) -> InstrIL:
    if stmt.op == "for.range":
        return InstrIL(
            op=OpKind.FOR_RANGE,
            loop_var=stmt.loop_var,
            loop_start=stmt.loop_start,
            loop_stop=stmt.loop_stop,
            loop_body=tuple(stmt_to_instr(inner) for inner in stmt.loop_body),
        )
    return InstrIL(
        op=_op_kind(stmt.op),
        result=stmt.result,
        operands=stmt.operands,
        lhs=stmt.lhs,
        rhs=stmt.rhs,
        effect=stmt.effect,
    )


class CFGBuilder:
    """Lower structured StmtIL trees to basic blocks + terminators."""

    def __init__(self) -> None:
        self._id = 0
        self.blocks: dict[str, tuple[tuple[InstrIL, ...], TerminatorIL | None]] = {}
        self.current = "entry"

    def _fresh(self, prefix: str) -> str:
        self._id += 1
        return f"{prefix}{self._id}"

    def _block(self, label: str) -> tuple[tuple[InstrIL, ...], TerminatorIL | None]:
        if label not in self.blocks:
            self.blocks[label] = ((), None)
        return self.blocks[label]

    def _append(self, label: str, instr: InstrIL) -> None:
        ins, term = self._block(label)
        self.blocks[label] = (ins + (instr,), term)

    def _close(self, label: str, terminator: TerminatorIL) -> None:
        ins, _ = self._block(label)
        self.blocks[label] = (ins, terminator)

    def _lower_linear(self, stmts: tuple[StmtIL, ...], *, fallthrough: str | None) -> str:
        if self.current not in self.blocks:
            self.blocks[self.current] = ((), None)

        for stmt in stmts:
            if stmt.op == "if":
                self._lower_if(stmt)
                continue
            if stmt.op == "for.range":
                self._lower_for(stmt)
                continue
            if stmt.op == "ret":
                self._close(self.current, TerminatorIL(kind=TermKind.RET))
                return self.current
            if stmt.op in {"break", "continue"}:
                self._append(self.current, stmt_to_instr(stmt))
                continue
            self._append(self.current, stmt_to_instr(stmt))

        if fallthrough is not None:
            ins, term = self._block(self.current)
            if term is None:
                self._close(
                    self.current,
                    TerminatorIL(kind=TermKind.BR, then_label=fallthrough),
                )
        else:
            ins, term = self._block(self.current)
            if term is None:
                self._close(self.current, TerminatorIL(kind=TermKind.RET))
        return self.current

    def _lower_if(self, stmt: StmtIL) -> None:
        then_label = self._fresh("then")
        else_label = self._fresh("else") if stmt.else_body else None
        merge_label = self._fresh("merge")

        self._close(
            self.current,
            TerminatorIL(
                kind=TermKind.BR,
                cond=stmt.test,
                then_label=then_label,
                else_label=else_label or merge_label,
                has_else_branch=bool(stmt.else_body),
            ),
        )

        self.current = then_label
        self.blocks[self.current] = ((), None)
        self._lower_linear(stmt.then_body, fallthrough=merge_label)

        if stmt.else_body:
            self.current = else_label
            self.blocks[self.current] = ((), None)
            self._lower_linear(stmt.else_body, fallthrough=merge_label)

        self.current = merge_label
        self.blocks[self.current] = ((), None)

    def _lower_for(self, stmt: StmtIL) -> None:
        body_instrs = tuple(stmt_to_instr(inner) for inner in stmt.loop_body)
        self._close(
            self.current,
            TerminatorIL(
                kind=TermKind.FOR_RANGE,
                loop_var=stmt.loop_var,
                loop_start=stmt.loop_start,
                loop_stop=stmt.loop_stop,
                loop_body=body_instrs,
            ),
        )
        exit_label = self._fresh("after_for")
        self.current = exit_label
        self.blocks[self.current] = ((), None)

    def build(self, body: tuple[StmtIL, ...]) -> tuple[str, tuple[BlockIL, ...]]:
        self.blocks = {"entry": ((), None)}
        self.current = "entry"
        self._lower_linear(body, fallthrough=None)

        ordered: list[BlockIL] = []
        seen: set[str] = set()
        queue = ["entry"]
        while queue:
            label = queue.pop(0)
            if label in seen or label not in self.blocks:
                continue
            seen.add(label)
            ins, term = self.blocks[label]
            if term is None:
                term = TerminatorIL(kind=TermKind.RET)
            ordered.append(BlockIL(label=label, instructions=ins, terminator=term))
            if term.kind == TermKind.BR:
                if term.then_label:
                    queue.append(term.then_label)
                if term.else_label and term.else_label not in queue:
                    queue.append(term.else_label)
        for label, (ins, term) in self.blocks.items():
            if label in seen:
                continue
            if term is None:
                term = TerminatorIL(kind=TermKind.RET)
            ordered.append(BlockIL(label=label, instructions=ins, terminator=term))

        return "entry", tuple(ordered)


def flatten_to_cfg(body: tuple[StmtIL, ...]) -> tuple[str, tuple[BlockIL, ...]]:
    """Convert a structured StrataIL stmt list into SSA-style basic blocks."""
    return CFGBuilder().build(body)
