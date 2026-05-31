from __future__ import annotations

from .cfg_lower import stmt_to_instr
from .strata_cuda_il import CudaHelper, CudaKernelIL, CudaModuleIL, CudaOpKind, CudaParam, CudaStmt
from .strata_il import (
    InstrIL,
    OpKind,
    StmtIL,
    StrataFunctionIL,
    StrataModuleIL,
    TermKind,
    ValueIL,
)
from ..backends.cupy_backend.cuda_dialect import device_helper_attr, resolve
from ..backends.cupy_backend.structural import (
    archetype_uses_row_scoped_slots,
    structural_layout,
    structural_queue_alloc_helper_lines,
    uses_handwritten_indexed_slots,
)


_BINOP_CUDA = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "mod": "%",
}

_CMP_CUDA = {
    "lt": "<",
    "gt": ">",
    "le": "<=",
    "ge": ">=",
    "eq": "==",
    "ne": "!=",
}


def value_from_record(rec: dict) -> ValueIL:
    indices = tuple(value_from_record(v) for v in rec.get("indices", ()))
    return ValueIL(
        kind=rec["kind"],
        type=rec.get("type", "i32"),
        name=rec.get("name"),
        literal=rec.get("literal"),
        param=rec.get("param"),
        field=rec.get("field"),
        buffer=rec.get("buffer"),
        indices=indices,
    )


def payload_from_effect(effect: dict) -> dict[str, ValueIL]:
    raw = effect.get("payload") or {}
    return {key: value_from_record(val) for key, val in raw.items()}


def _params_from_fn(fn: StrataFunctionIL) -> tuple[CudaParam, ...]:
    out: list[CudaParam] = []
    for rec in fn.params:
        out.append(
            CudaParam(
                kind=rec["kind"],
                name=rec["name"],
                type=rec.get("type", ""),
                world_name=rec.get("world_name"),
                scalar_type=rec.get("scalar_type"),
                ndim=rec.get("ndim"),
            )
        )
    return tuple(out)


class StrataILToCudaILLowerer:
    """Lower StrataIL CFG (L1.5) to Strata-CUDA-IL (L1.6)."""

    def __init__(self, system_ir, world, arch, fn: StrataFunctionIL, *, structural_mode: str = "atomic"):
        self.system_ir = system_ir
        self.world = world
        self.arch = arch
        self.fn = fn
        self.structural_mode = structural_mode
        self.param_component_map = dict(system_ir.component_params)
        self.param_resource_map = dict(system_ir.resource_params)
        self.param_buffer_map = dict(system_ir.buffer_params)
        self.row_index = fn.row_index
        self._dialect = resolve(world)
        self.stmts: list[CudaStmt] = []
        self.indent = 0
        self.helpers: dict[str, str] = {}
        self.uses_structural_queue = False
        self._prefix_count_col_shadows: dict[tuple[str, str], str] = {}

    def lower(self) -> CudaKernelIL:
        if self.fn.blocks:
            self._block_map = {block.label: block for block in self.fn.blocks}
            self._emit_cfg_from(self.fn.entry)
        else:
            for stmt in self.fn.body:
                self._lower_stmt(stmt)
        helper_objs = tuple(
            CudaHelper(name=name, source=src) for name, src in sorted(self.helpers.items())
        )
        return CudaKernelIL(
            system=self.fn.system,
            group=self.fn.group,
            operator=self.fn.operator,
            archetype_id=int(self.fn.archetype_id),
            signature=self.fn.signature,
            query=dict(self.fn.query),
            reads=self.fn.reads,
            writes=self.fn.writes,
            params=_params_from_fn(self.fn),
            row_index=self.fn.row_index,
            thread_index="i",
            body=tuple(self.stmts),
            helpers=helper_objs,
            uses_structural_queue=self.uses_structural_queue,
        )

    def _emit_cfg_from(self, label: str, *, follow_merge: bool = True) -> None:
        block = self._block_map[label]
        for instr in block.instructions:
            self._lower_instr(instr)
        term = block.terminator
        if term.kind == TermKind.RET:
            self._emit_return()
            return
        if term.kind == TermKind.FOR_RANGE:
            start = self.value_code(term.loop_start) if term.loop_start else "0"
            stop = self.value_code(term.loop_stop) if term.loop_stop else "0"
            self._emit_for_begin(term.loop_var or "i", start, stop)
            self.indent += 1
            for inner in term.loop_body:
                self._lower_instr(inner)
            self.indent -= 1
            self._emit_for_end()
            return
        if term.kind == TermKind.BR:
            if term.cond is None:
                if follow_merge and term.then_label:
                    self._emit_cfg_from(term.then_label, follow_merge=True)
                return
            self._emit_if_begin(self.value_code(term.cond))
            self.indent += 1
            self._emit_cfg_from(term.then_label, follow_merge=False)
            self.indent -= 1
            if term.has_else_branch:
                self._emit_else_begin()
                self.indent += 1
                self._emit_cfg_from(term.else_label, follow_merge=False)
                self.indent -= 1
                self._emit_if_end()
            else:
                self._emit_if_end()
                if term.else_label:
                    self._emit_cfg_from(term.else_label, follow_merge=follow_merge)
            return
        raise NotImplementedError(f"Unsupported terminator: {term.kind}")

    def _append(self, stmt: CudaStmt) -> None:
        self.stmts.append(stmt)

    def _emit_line(self, line: str) -> None:
        self._append(CudaStmt(op=CudaOpKind.LINE, indent=self.indent, text=line))

    def _emit_if_begin(self, cond: str) -> None:
        self._append(CudaStmt(op=CudaOpKind.IF_BEGIN, indent=self.indent, text=cond))

    def _emit_else_begin(self) -> None:
        self._append(CudaStmt(op=CudaOpKind.ELSE_BEGIN, indent=self.indent))

    def _emit_if_end(self) -> None:
        self._append(CudaStmt(op=CudaOpKind.IF_END, indent=self.indent))

    def _emit_for_begin(self, var: str, start: str, stop: str) -> None:
        self._append(
            CudaStmt(
                op=CudaOpKind.FOR_BEGIN,
                indent=self.indent,
                dest=var,
                src=start,
                text=stop,
            )
        )

    def _emit_for_end(self) -> None:
        self._append(CudaStmt(op=CudaOpKind.FOR_END, indent=self.indent))

    def _emit_return(self) -> None:
        self._append(CudaStmt(op=CudaOpKind.RETURN, indent=self.indent))

    def _c_type(self, type_name: str) -> str:
        if type_name == "f32":
            return "float"
        return "int"

    def value_code(self, value: ValueIL) -> str:
        if value.kind == "temp":
            return value.name or "t0"
        if value.kind == "lit":
            if value.type == "f32":
                return repr(float(value.literal))
            if isinstance(value.literal, bool):
                return "1" if value.literal else "0"
            return repr(value.literal)
        if value.kind == "local":
            return value.name or "local"
        if value.kind == "col":
            if self.structural_mode == "prefix_count":
                return f"strata_shadow_{value.param}_{value.field}"
            return f"{value.param}_{value.field}[{self.row_index}]"
        if value.kind == "res":
            return value.field or ""
        if value.kind == "builtin":
            return value.name or "i"
        if value.kind == "buf.load":
            spec = self.param_buffer_map[value.buffer]
            indices = [self.value_code(v) for v in value.indices]
            return self._buffer_index(spec, value.buffer, indices)
        if value.kind == "buf.len":
            return f"{value.buffer}_dim0"
        if value.kind == "buffer":
            return value.name or value.buffer or ""
        raise NotImplementedError(f"Unsupported value kind: {value.kind}")

    def _buffer_index(self, spec, base_name: str, indices: list[str]) -> str:
        if spec.ndim == 1:
            return f"{base_name}[{indices[0]}]"
        if spec.ndim == 2:
            return f"{base_name}[(({indices[0]}) * {base_name}_dim1) + ({indices[1]})]"
        raise NotImplementedError(f"Unsupported buffer ndim: {spec.ndim}")

    def _lower_instr(self, instr: InstrIL) -> None:
        op = instr.op
        if op == OpKind.LOCAL_DEF and instr.result and instr.rhs:
            ctype = self._c_type(instr.result.type)
            dest = instr.result.name or "t0"
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type=ctype,
                    dest=dest,
                    src=self.value_code(instr.rhs),
                )
            )
            return
        if op == OpKind.LOCAL_SET and instr.lhs and instr.rhs:
            self._append(
                CudaStmt(
                    op=CudaOpKind.ASSIGN,
                    indent=self.indent,
                    dest=self.value_code(instr.lhs),
                    src=self.value_code(instr.rhs),
                )
            )
            return
        if op == OpKind.STORE and instr.lhs and instr.rhs:
            is_component_store = instr.lhs.kind == "col"
            if self.structural_mode == "prefix_count":
                if is_component_store:
                    self._lower_prefix_count_component_store(instr.lhs, instr.rhs)
                return
            self._append(
                CudaStmt(
                    op=CudaOpKind.ASSIGN,
                    indent=self.indent,
                    dest=self.value_code(instr.lhs),
                    src=self.value_code(instr.rhs),
                )
            )
            return
        if op == OpKind.BINOP and instr.result and instr.lhs and instr.rhs:
            binop = (instr.effect or {}).get("binop", "add")
            cuda_op = _BINOP_CUDA.get(binop, binop)
            left = self.value_code(instr.lhs)
            right = self.value_code(instr.rhs)
            ctype = self._c_type(instr.result.type)
            dest = instr.result.name or "t0"
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type=ctype,
                    dest=dest,
                    text=f"({left} {cuda_op} {right})",
                )
            )
            return
        if op == OpKind.CMP and instr.result and instr.lhs and instr.rhs:
            cmp_op = (instr.effect or {}).get("cmp", "eq")
            cuda_op = _CMP_CUDA.get(cmp_op, cmp_op)
            left = self.value_code(instr.lhs)
            right = self.value_code(instr.rhs)
            dest = instr.result.name or "t0"
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="int",
                    dest=dest,
                    text=f"({left} {cuda_op} {right})",
                )
            )
            return
        if op == OpKind.BOOLOP and instr.result:
            joiner = "&&" if (instr.effect or {}).get("boolop") == "and" else "||"
            parts = [self.value_code(value_from_record(v)) for v in (instr.effect or {}).get("values", [])]
            dest = instr.result.name or "t0"
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="int",
                    dest=dest,
                    text=f"({f' {joiner} '.join(parts)})",
                )
            )
            return
        if op == OpKind.UNARY and instr.result and instr.operands:
            operand = self.value_code(instr.operands[0])
            unary = (instr.effect or {}).get("unary", "neg")
            dest = instr.result.name or "t0"
            if unary == "not":
                self._append(
                    CudaStmt(
                        op=CudaOpKind.DECL,
                        indent=self.indent,
                        c_type="int",
                        dest=dest,
                        text=f"(!{operand})",
                    )
                )
            else:
                ctype = self._c_type(instr.result.type)
                self._append(
                    CudaStmt(
                        op=CudaOpKind.DECL,
                        indent=self.indent,
                        c_type=ctype,
                        dest=dest,
                        text=f"(-{operand})",
                    )
                )
            return
        if op == OpKind.CALL and instr.result:
            self._lower_call(instr)
            return
        if op == OpKind.EMIT_SPAWN:
            self._lower_spawn(instr.effect or {})
            return
        if op == OpKind.EMIT_DESTROY:
            self._lower_destroy()
            return
        if op in {OpKind.EMIT_ADD_COMPONENT, OpKind.EMIT_REMOVE_COMPONENT}:
            self._lower_transition(instr.effect or {}, kind_const="STRUCT_TRANSITION_KIND")
            return
        if op == OpKind.ATOMIC_ADD:
            if self.structural_mode == "prefix_count":
                return
            self._lower_atomic_add(instr.effect or {})
            return
        if op == OpKind.EMIT_RELEASE_SLOT:
            if self.structural_mode == "prefix_count":
                return
            self._lower_release_slot(instr.effect or {})
            return
        if op == OpKind.FOR_RANGE:
            start = self.value_code(instr.loop_start) if instr.loop_start else "0"
            stop = self.value_code(instr.loop_stop) if instr.loop_stop else "0"
            self._emit_for_begin(instr.loop_var or "i", start, stop)
            self.indent += 1
            for inner in instr.loop_body:
                self._lower_instr(inner)
            self.indent -= 1
            self._emit_for_end()
            return
        if op in {OpKind.BREAK, OpKind.CONTINUE}:
            self._append(
                CudaStmt(op=CudaOpKind.BREAK if op == OpKind.BREAK else CudaOpKind.CONTINUE, indent=self.indent)
            )
            return
        raise NotImplementedError(f"Unsupported StrataIL instr: {op}")

    def _lower_prefix_count_component_store(self, lhs: ValueIL, rhs: ValueIL) -> None:
        key = (lhs.param or "", lhs.field or "")
        rhs_code = self.value_code(rhs)
        shadow = f"strata_shadow_{lhs.param}_{lhs.field}"
        self._prefix_count_col_shadows[key] = shadow
        self._append(
            CudaStmt(
                op=CudaOpKind.ASSIGN,
                indent=self.indent,
                dest=shadow,
                src=rhs_code,
            )
        )

    def _lower_call(self, instr: InstrIL) -> None:
        effect = instr.effect or {}
        callee = effect.get("callee")
        args = [value_from_record(a) for a in effect.get("args", [])]
        result = instr.result
        dest = result.name if result else "t0"
        if callee == "claim_slot":
            if self.structural_mode == "prefix_count":
                self._append(
                    CudaStmt(
                        op=CudaOpKind.DECL,
                        indent=self.indent,
                        c_type="int",
                        dest=dest,
                        text="0",
                    )
                )
                return
            self._require_claim_slot_helper()
            free_stack = self.value_code(args[0])
            free_count = self.value_code(args[1])
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="int",
                    dest=dest,
                    text=f"strata_claim_slot_i32({free_stack}, {free_count})",
                )
            )
            return
        if callee == "alloc_list_slot":
            if self.structural_mode == "prefix_count":
                self._append(
                    CudaStmt(
                        op=CudaOpKind.DECL,
                        indent=self.indent,
                        c_type="int",
                        dest=dest,
                        text="0",
                    )
                )
                return
            self._require_alloc_list_slot_helper()
            active_count = self.value_code(args[0])
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="int",
                    dest=dest,
                    text=f"strata_alloc_list_slot_i32({active_count})",
                )
            )
            return
        if callee == "int":
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="int",
                    dest=dest,
                    text=f"((int)({self.value_code(args[0])}))",
                )
            )
            return
        if callee == "float":
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="float",
                    dest=dest,
                    text=f"((float)({self.value_code(args[0])}))",
                )
            )
            return
        if callee == "sqrt":
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="float",
                    dest=dest,
                    text=f"sqrtf({self.value_code(args[0])})",
                )
            )
            return
        if callee in {"sin", "cos"}:
            func = f"{callee}f"
            self._append(
                CudaStmt(
                    op=CudaOpKind.DECL,
                    indent=self.indent,
                    c_type="float",
                    dest=dest,
                    text=f"{func}({self.value_code(args[0])})",
                )
            )
            return
        raise NotImplementedError(f"Unsupported call: {callee}")

    def _lower_stmt(self, stmt: StmtIL) -> None:
        op = stmt.op
        if op == "if":
            self._emit_if_begin(self.value_code(stmt.test))
            self.indent += 1
            for inner in stmt.then_body:
                self._lower_stmt(inner)
            self.indent -= 1
            if stmt.else_body:
                self._emit_else_begin()
                self.indent += 1
                for inner in stmt.else_body:
                    self._lower_stmt(inner)
                self.indent -= 1
            self._emit_if_end()
            return
        if op == "for.range":
            start = self.value_code(stmt.loop_start) if stmt.loop_start else "0"
            stop = self.value_code(stmt.loop_stop) if stmt.loop_stop else "0"
            self._emit_for_begin(stmt.loop_var or "i", start, stop)
            self.indent += 1
            for inner in stmt.loop_body:
                self._lower_stmt(inner)
            self.indent -= 1
            self._emit_for_end()
            return
        if op == "ret":
            self._emit_return()
            return
        if op in {"break", "continue"}:
            kind = CudaOpKind.BREAK if op == "break" else CudaOpKind.CONTINUE
            self._append(CudaStmt(op=kind, indent=self.indent))
            return
        self._lower_instr(stmt_to_instr(stmt))

    def _dev(self) -> str:
        return device_helper_attr(self._dialect)

    def _require_claim_slot_helper(self) -> None:
        if "claim_slot" in self.helpers:
            return
        dev = self._dev()
        self.helpers["claim_slot"] = "\n".join(
            [
                f"{dev} int strata_claim_slot_i32(int* free_stack, int* free_count) {{",
                "    int old = atomicSub(&free_count[0], 1);",
                "    if (old <= 0) {",
                "        atomicAdd(&free_count[0], 1);",
                "        return -1;",
                "    }",
                "    return free_stack[old - 1];",
                "}",
            ]
        )

    def _require_release_slot_helper(self) -> None:
        if "release_slot" in self.helpers:
            return
        dev = self._dev()
        self.helpers["release_slot"] = "\n".join(
            [
                f"{dev} void strata_release_slot_i32(int* free_stack, int* free_count, int idx) {{",
                "    int old = atomicAdd(&free_count[0], 1);",
                "    free_stack[old] = idx;",
                "}",
            ]
        )

    def _require_alloc_list_slot_helper(self) -> None:
        if "alloc_list_slot" in self.helpers:
            return
        dev = self._dev()
        self.helpers["alloc_list_slot"] = "\n".join(
            [
                f"{dev} int strata_alloc_list_slot_i32(int* active_count) {{",
                "    return atomicAdd(&active_count[0], 1);",
                "}",
            ]
        )

    def _require_structural_defines(self) -> None:
        if "struct_defs" in self.helpers:
            return
        layout = structural_layout(self.world)
        self.helpers["struct_defs"] = "\n".join(
            [
                f"#define STRUCT_MAX_F32_PAYLOAD {max(1, layout['max_f32_payload'])}",
                f"#define STRUCT_MAX_I32_PAYLOAD {max(1, layout['max_i32_payload'])}",
                "#define STRUCT_SPAWN_KIND 1",
                "#define STRUCT_DESTROY_KIND 2",
                "#define STRUCT_TRANSITION_KIND 3",
            ]
        )

    def _require_structural_helper(self) -> None:
        if "queue_alloc" in self.helpers:
            return
        self._require_structural_defines()
        allocation = getattr(self.world, "gpu_structural_allocation", "atomic")
        if allocation not in {"atomic", "warp", "block"}:
            return
        self.helpers["queue_alloc"] = "\n".join(
            structural_queue_alloc_helper_lines(self.world, device_attr=f"{self._dev()} ")
        )

    def _uses_handwritten_indexed_structural_slots(self) -> bool:
        return bool(self.world.gpu_structural_mode and uses_handwritten_indexed_slots(self.world, self.arch))

    def _uses_row_scoped_structural_slots(self) -> bool:
        return bool(self.world.gpu_structural_mode and archetype_uses_row_scoped_slots(self.world, self.arch))

    def _indexed_structural_base(self) -> int:
        if self.arch.id == self.world.gpu_structural_emitter_archetype_id:
            return 0
        return int(self.world.gpu_structural_emitter_capacity)

    def _row_scoped_structural_base(self) -> int:
        bases = getattr(self.world, "gpu_structural_row_slot_bases", None) or {}
        return int(bases.get(int(self.arch.id), 0))

    def _emit_structural_open(self, *, kind_const: str) -> None:
        self.uses_structural_queue = True
        self._require_structural_defines()
        self._append(CudaStmt(op=CudaOpKind.STRUCT_OPEN, indent=self.indent, text=kind_const))
        if self.structural_mode == "prefix_count":
            self._emit_line(f"emit_count[{self.row_index}] += 1;")
            return
        if self.structural_mode == "prefix_emit":
            self._emit_line(
                f"int struct_slot = structural_prefix_base + emit_offset[{self.row_index}] + strata_structural_row_emit;"
            )
            self._emit_line("strata_structural_row_emit += 1;")
            self._emit_if_begin(f"struct_slot < {int(self.world.gpu_structural_command_capacity)}")
            self.indent += 1
            self._emit_line(f"cmd_kind[struct_slot] = {kind_const};")
            self._emit_line("atomicExch(structural_pending, 1);")
            return
        if self._uses_handwritten_indexed_structural_slots():
            base = self._indexed_structural_base()
            self._emit_line(f"int struct_slot = {base} + {self.row_index};")
            self._emit_if_begin(f"struct_slot < {int(self.world.gpu_structural_command_capacity)}")
            self.indent += 1
            self._emit_line(f"cmd_kind[struct_slot] = {kind_const};")
            self._emit_line("atomicExch(structural_pending, 1);")
            return
        if self._uses_row_scoped_structural_slots():
            base = self._row_scoped_structural_base()
            self._emit_line(f"int struct_slot = {base} + {self.row_index};")
            self._emit_if_begin(f"struct_slot < {int(self.world.gpu_structural_command_capacity)}")
            self.indent += 1
            self._emit_line(f"cmd_kind[struct_slot] = {kind_const};")
            self._emit_line("atomicExch(structural_pending, 1);")
            return
        self._require_structural_helper()
        self._emit_line(
            "int struct_slot = strata_alloc_structural_slot(cmd_count, cmd_overflow, structural_pending);"
        )
        self._emit_if_begin("struct_slot >= 0")
        self.indent += 1
        self._emit_line(f"cmd_kind[struct_slot] = {kind_const};")

    def _emit_structural_close(self) -> None:
        if self.structural_mode == "prefix_count":
            return
        if self.structural_mode == "prefix_emit":
            self.indent -= 1
            self._emit_if_end()
            return
        if self._uses_handwritten_indexed_structural_slots() or self._uses_row_scoped_structural_slots():
            self.indent -= 1
            self._emit_if_end()
            return
        self.indent -= 1
        self._emit_if_end()

    def _emit_payload_store_lines(self, slot_expr: str, dst_arch, payload: dict[str, ValueIL]) -> None:
        layout = structural_layout(self.world)["arch_layout"][dst_arch.id]
        for payload_idx, (key, _ctype) in enumerate(layout["f32_fields"]):
            value = self.value_code(payload[key])
            self._emit_line(
                f"cmd_payload_f32[({slot_expr} * STRUCT_MAX_F32_PAYLOAD) + {payload_idx}] = {value};"
            )
        for payload_idx, (key, _ctype) in enumerate(layout["i32_fields"]):
            value = self.value_code(payload[key])
            self._emit_line(
                f"cmd_payload_i32[({slot_expr} * STRUCT_MAX_I32_PAYLOAD) + {payload_idx}] = {value};"
            )

    def _arch_by_id(self, archetype_id: int):
        return self.world.archetype_ids.get(int(archetype_id))

    def _lower_destroy(self) -> None:
        self._emit_structural_open(kind_const="STRUCT_DESTROY_KIND")
        if self.structural_mode == "prefix_count":
            return
        self._emit_line(f"cmd_entity[struct_slot] = entity_ids[{self.row_index}];")
        self._emit_line("cmd_dst_arch[struct_slot] = -1;")
        self._emit_structural_close()

    def _lower_spawn(self, effect: dict) -> None:
        dst_arch = self._arch_by_id(effect["dst_archetype_id"])
        if dst_arch is None:
            raise ValueError(f"Unknown dst archetype id {effect['dst_archetype_id']}")
        payload = payload_from_effect(effect)
        self._emit_structural_open(kind_const="STRUCT_SPAWN_KIND")
        if self.structural_mode == "prefix_count":
            return
        self._emit_line("cmd_entity[struct_slot] = -1;")
        self._emit_line(f"cmd_dst_arch[struct_slot] = {dst_arch.id};")
        self._emit_payload_store_lines("struct_slot", dst_arch, payload)
        self._emit_structural_close()

    def _lower_transition(self, effect: dict, *, kind_const: str) -> None:
        dst_arch = self._arch_by_id(effect["dst_archetype_id"])
        if dst_arch is None:
            raise ValueError(f"Unknown dst archetype id {effect['dst_archetype_id']}")
        payload = payload_from_effect(effect)
        self._emit_structural_open(kind_const=kind_const)
        if self.structural_mode == "prefix_count":
            return
        self._emit_line(f"cmd_entity[struct_slot] = entity_ids[{self.row_index}];")
        self._emit_line(f"cmd_dst_arch[struct_slot] = {dst_arch.id};")
        self._emit_payload_store_lines("struct_slot", dst_arch, payload)
        self._emit_structural_close()

    def _lower_atomic_add(self, effect: dict) -> None:
        buffer = effect["buffer"]
        spec = self.param_buffer_map[buffer]
        indices = [self.value_code(value_from_record(v)) for v in effect.get("indices", [])]
        value = self.value_code(value_from_record(effect["value"]))
        target = self._buffer_index(spec, buffer, indices)
        self._append(
            CudaStmt(op=CudaOpKind.ATOMIC_ADD, indent=self.indent, dest=target, src=value)
        )

    def _lower_release_slot(self, effect: dict) -> None:
        self._require_release_slot_helper()
        idx = self.value_code(value_from_record(effect["index"]))
        self._emit_line(
            f"strata_release_slot_i32({effect['free_stack']}, {effect['free_count']}, {idx});"
        )


def lower_strata_il_to_cuda_kernel(
    system_ir, world, arch, fn: StrataFunctionIL, *, structural_mode: str = "atomic"
) -> CudaKernelIL:
    return StrataILToCudaILLowerer(system_ir, world, arch, fn, structural_mode=structural_mode).lower()


def lookup_strata_function(
    strata_module: StrataModuleIL,
    system_ir,
    arch,
) -> StrataFunctionIL:
    for fn in strata_module.functions:
        if fn.system == system_ir.name and int(fn.archetype_id) == int(arch.id):
            return fn
    raise KeyError(f"No StrataIL function for {system_ir.name!r} arch={arch.id}")


def lookup_cuda_kernel(cuda_module: CudaModuleIL, system_ir, arch) -> CudaKernelIL:
    for kernel in cuda_module.kernels:
        if kernel.system == system_ir.name and int(kernel.archetype_id) == int(arch.id):
            return kernel
    raise KeyError(f"No CUDA-IL kernel for {system_ir.name!r} arch={arch.id}")


def build_cuda_module(
    world,
    system_irs,
    *,
    strata_module=None,
) -> CudaModuleIL:
    from ..backends.cupy_backend.external_registry import resolve_external_bindings
    from ..frontend.decorators import BUFFER_LENGTH, DEVICE, ENTITY_ROWS, MAP_ENTITIES, SCALAR
    from .lower_to_strata_il import device_plan_binding, lower_system_to_strata_il

    kernels: list[CudaKernelIL] = []
    for system_ir in system_irs:
        if system_ir.operator not in (MAP_ENTITIES, DEVICE):
            continue
        if system_ir.operator == DEVICE and system_ir.device_domain in {BUFFER_LENGTH, SCALAR}:
            binding = device_plan_binding(system_ir)
            if strata_module is not None:
                fn = lookup_strata_function(strata_module, system_ir, binding)
            else:
                fn = lower_system_to_strata_il(system_ir, world, binding)
            kernels.append(lower_strata_il_to_cuda_kernel(system_ir, world, binding, fn))
            continue
        if system_ir.operator == DEVICE and system_ir.device_domain != ENTITY_ROWS:
            continue
        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            if strata_module is not None:
                fn = lookup_strata_function(strata_module, system_ir, arch)
            else:
                fn = lower_system_to_strata_il(system_ir, world, arch)
            kernels.append(lower_strata_il_to_cuda_kernel(system_ir, world, arch, fn))
    return CudaModuleIL(kernels=tuple(kernels))
