from __future__ import annotations

from .strata_il import (
    BlockIL,
    InstrIL,
    OpKind,
    StrataFunctionIL,
    StrataModuleIL,
    TermKind,
    TerminatorIL,
    ValueIL,
)


def format_value(value: ValueIL) -> str:
    if value.kind == "temp":
        return f"%{value.name}" if value.name else "%?"
    if value.kind == "lit":
        return repr(value.literal)
    if value.kind == "local":
        return f"@{value.name}" if value.name else "@?"
    if value.kind == "col":
        return f"%col.{value.param}.{value.field}"
    if value.kind == "res":
        return f"%res.{value.param}.{value.field}"
    if value.kind == "buf.load":
        idx = ", ".join(format_value(v) for v in value.indices)
        return f"%buf.{value.buffer}[{idx}]"
    if value.kind == "buf.len":
        return f"%len({value.buffer})"
    if value.kind == "builtin":
        return value.name or "?"
    return value.kind


def _format_effect(effect: dict | None) -> str:
    if not effect:
        return ""
    parts = []
    for key, val in effect.items():
        if key == "payload":
            parts.append(f"payload={val}")
        elif key == "fields":
            continue
        else:
            parts.append(f"{key}={val}")
    return (" " + " ".join(parts)) if parts else ""


def format_instr(instr: InstrIL, pad: str) -> str:
    op = instr.op.value
    if instr.op == OpKind.FOR_RANGE:
        start = format_value(instr.loop_start) if instr.loop_start else "0"
        stop = format_value(instr.loop_stop) if instr.loop_stop else "?"
        lines = [f"{pad}for.range {instr.loop_var} {start}..{stop} {{"]
        for inner in instr.loop_body:
            lines.append(format_instr(inner, pad + "  "))
        lines.append(f"{pad}}}")
        return "\n".join(lines)
    if instr.result and instr.lhs and instr.rhs:
        extra = _format_effect(instr.effect)
        return (
            f"{pad}%{instr.result.name} : {instr.result.type} = "
            f"{op}{extra} {format_value(instr.lhs)}, {format_value(instr.rhs)}"
        )
    if instr.result and instr.rhs:
        extra = _format_effect(instr.effect)
        return f"{pad}%{instr.result.name} : {instr.result.type} = {op}{extra} {format_value(instr.rhs)}"
    if instr.lhs and instr.rhs:
        return f"{pad}{op} {format_value(instr.lhs)}, {format_value(instr.rhs)}"
    if instr.op.value.startswith("emit.") or instr.op == OpKind.ATOMIC_ADD:
        return f"{pad}{op}{_format_effect(instr.effect)}"
    return f"{pad}{op}"


def format_terminator(term: TerminatorIL, pad: str) -> str:
    if term.kind == TermKind.RET:
        return f"{pad}ret"
    if term.kind == TermKind.FOR_RANGE:
        start = format_value(term.loop_start) if term.loop_start else "0"
        stop = format_value(term.loop_stop) if term.loop_stop else "?"
        lines = [f"{pad}for.range {term.loop_var} {start}..{stop} {{"]
        for inner in term.loop_body:
            lines.append(format_instr(inner, pad + "  "))
        lines.append(f"{pad}}}  ; fallthrough")
        return "\n".join(lines)
    if term.kind == TermKind.BR:
        if term.cond is not None:
            else_part = f", ^{term.else_label}" if term.else_label else ""
            return f"{pad}br {format_value(term.cond)}, ^{term.then_label}{else_part}"
        return f"{pad}br ^{term.then_label}"
    return f"{pad}{term.kind.value}"


def format_block(block: BlockIL) -> list[str]:
    lines = [f"^{block.label}:"]
    for instr in block.instructions:
        lines.append(format_instr(instr, "  "))
    lines.append(format_terminator(block.terminator, "  "))
    return lines


def format_function_cfg(fn: StrataFunctionIL) -> str:
    params = ", ".join(f"{p['kind']} {p['name']}:{p['type']}" for p in fn.params)
    header = (
        f"fn @{fn.system} arch={fn.archetype_id} sig={list(fn.signature)} "
        f"({params}) row:%{fn.row_index}"
    )
    if fn.query:
        header += f"  ; query={fn.query['kind']} {fn.query.get('components', [])}"
    lines = [header]
    for block in fn.blocks:
        lines.extend(format_block(block))
    return "\n".join(lines)


def format_function(fn: StrataFunctionIL) -> str:
    if fn.blocks:
        return format_function_cfg(fn)
    from .strata_il import StmtIL

    lines = [f"fn {fn.system} (tree IR)"]
    for stmt in fn.body:
        lines.append(str(stmt.op))
    return "\n".join(lines)


def format_module(module: StrataModuleIL) -> str:
    return "\n\n".join(format_function(fn) for fn in module.functions)
