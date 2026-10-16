from __future__ import annotations

import ast
from dataclasses import dataclass, fields

from ..frontend.decorators import BUFFER_LENGTH, DEVICE, ENTITY_ROWS, MAP_ENTITIES, SCALAR
from .cfg_lower import flatten_to_cfg
from .strata_il import StmtIL, StrataFunctionIL, StrataModuleIL, ValueIL


@dataclass(frozen=True)
class DevicePlanBinding:
    """Synthetic plan slot for buffer/scalar device kernels (no ECS archetype)."""

    id: int
    component_types: tuple = ()
    fixed_capacity: bool = False


DEVICE_SCALAR_BINDING = DevicePlanBinding(id=-1)
DEVICE_BUFFER_BINDING = DevicePlanBinding(id=-2)


def device_plan_binding(system_ir) -> DevicePlanBinding:
    if system_ir.device_domain == SCALAR:
        return DEVICE_SCALAR_BINDING
    if system_ir.device_domain == BUFFER_LENGTH:
        return DEVICE_BUFFER_BINDING
    raise ValueError(f"Not a buffer/scalar device system: {system_ir.name!r} domain={system_ir.device_domain!r}")


_SIMPLE_STMT_OPS = frozenset(
    {
        "local.def",
        "local.set",
        "store",
        "binop",
        "cmp",
        "boolop",
        "unary",
        "call",
        "emit.spawn",
        "emit.destroy",
        "emit.add_component",
        "emit.remove_component",
        "atomic.add",
        "emit.release_slot",
    }
)


def _stmt_needs_structured_lower(stmt: StmtIL) -> bool:
    if stmt.op in {"if", "ret", "break", "continue"}:
        return True
    if stmt.op == "for.range":
        return any(_stmt_needs_structured_lower(inner) for inner in stmt.loop_body)
    return stmt.op not in _SIMPLE_STMT_OPS


def _body_needs_structured_lower(body: tuple[StmtIL, ...]) -> bool:
    return any(_stmt_needs_structured_lower(stmt) for stmt in body)


def _lower_body_to_cfg(body: tuple[StmtIL, ...]) -> tuple[str, tuple]:
    if _body_needs_structured_lower(body):
        return "entry", ()
    return flatten_to_cfg(body)


def _query_record(query) -> dict | None:
    if query is None:
        return None
    if hasattr(query, "comps"):
        return {
            "kind": type(query).__name__,
            "components": [c.__name__ for c in query.comps],
        }
    return {"kind": "unknown", "repr": repr(query)}


class _TempGen:
    def __init__(self) -> None:
        self._n = 0

    def fresh(self, type_name: str) -> ValueIL:
        name = f"t{self._n}"
        self._n += 1
        return ValueIL(kind="temp", type=type_name, name=name)


class AstToStrataIL(ast.NodeVisitor):
    """Lower Python AST (SystemIR.body_ast) to opcode-style StrataIL."""

    def __init__(self, system_ir, world, arch):
        self.system_ir = system_ir
        self.world = world
        self.arch = arch
        self.param_component_map = dict(system_ir.component_params)
        self.param_resource_map = dict(system_ir.resource_params)
        self.param_buffer_map = dict(system_ir.buffer_params)
        self.local_types: dict[str, str] = {}
        self.temps = _TempGen()
        self.body: list[StmtIL] = []
        self._stmt_sink: list[StmtIL] = self.body
        self.row_index = "row"

    def lower(self) -> tuple[StmtIL, ...]:
        for stmt in self.system_ir.body_ast:
            self.visit(stmt)
        return tuple(self.body)

    def _emit(self, stmt: StmtIL) -> None:
        self._stmt_sink.append(stmt)

    def op(self, op) -> str:
        table = {
            ast.Add: "add",
            ast.Sub: "sub",
            ast.Mult: "mul",
            ast.Div: "div",
            ast.Mod: "mod",
            ast.Lt: "lt",
            ast.Gt: "gt",
            ast.LtE: "le",
            ast.GtE: "ge",
            ast.Eq: "eq",
            ast.NotEq: "ne",
        }
        for k, v in table.items():
            if isinstance(op, k):
                return v
        raise NotImplementedError(type(op))

    def _coerce_numeric_type(self, left_type: str, right_type: str) -> str:
        if "f32" in {left_type, right_type} or "float" in {left_type, right_type}:
            return "f32"
        return "i32"

    def _component_field_type(self, comp_type, field_name: str) -> str:
        schema = self.world.component_schemas[comp_type]
        for fname, ftype in schema.fields:
            if fname == field_name:
                return "f32" if ftype.c_type == "float" else "i32"
        raise ValueError(f"Unknown component field {comp_type.__name__}.{field_name}")

    def _resource_field_type(self, res_type, field_name: str) -> str:
        for rf in fields(res_type):
            if rf.name == field_name:
                return "f32" if rf.type.c_type == "float" else "i32"
        raise ValueError(f"Unknown resource field {res_type.__name__}.{field_name}")

    def _col_field_value(self, param: str, field: str, comp_type) -> ValueIL:
        return ValueIL(
            kind="col",
            type=self._component_field_type(comp_type, field),
            param=param,
            field=field,
        )

    def visit_Expr(self, node: ast.Expr) -> None:
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            call = node.value
            name = call.func.id
            if name == "atomic_add":
                self._emit_atomic_add(call)
                return
            if name == "block_barrier":
                self._emit(StmtIL(op="barrier"))
                return
            if name == "release_slot":
                self._emit_release_slot(call)
                return
            if name == "destroy_entity":
                self._emit_destroy(call)
                return
            if name == "spawn_entity":
                self._emit_spawn(call)
                return
            if name == "add_component":
                self._emit_transition(call, mode="add")
                return
            if name == "remove_component":
                self._emit_transition(call, mode="remove")
                return
        raise NotImplementedError(ast.dump(node))

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            raise NotImplementedError("Only single-target assignment is supported")
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "atomic_add"
        ):
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                raise NotImplementedError("atomic_add result must be a local")
            self.local_types[target.id] = "i32"
            self._emit_atomic_add(node.value, result_name=target.id)
            return
        rhs = self.expr(node.value)
        target = node.targets[0]
        if isinstance(target, ast.Name):
            if target.id not in self.local_types:
                self.local_types[target.id] = rhs.type
                self._emit(StmtIL(op="local.def", result=ValueIL(kind="local", type=rhs.type, name=target.id), rhs=rhs))
            else:
                self._emit(
                    StmtIL(
                        op="local.set",
                        lhs=ValueIL(kind="local", type=rhs.type, name=target.id),
                        rhs=rhs,
                    )
                )
            return
        lhs = self.expr(target)
        self._emit(StmtIL(op="store", lhs=lhs, rhs=rhs))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        lhs = self.expr(node.target)
        rhs = self.expr(node.value)
        result_type = self._coerce_numeric_type(lhs.type, rhs.type)
        temp = self.temps.fresh(result_type)
        self._emit(
            StmtIL(
                op="binop",
                result=temp,
                effect={"binop": self.op(node.op)},
                lhs=lhs,
                rhs=rhs,
            )
        )
        self._emit(StmtIL(op="store", lhs=lhs, rhs=temp))

    def visit_If(self, node: ast.If) -> None:
        test = self.expr(node.test)
        then_body: list[StmtIL] = []
        else_body: list[StmtIL] = []
        prev_sink = self._stmt_sink
        self._stmt_sink = then_body
        for stmt in node.body:
            self.visit(stmt)
        self._stmt_sink = prev_sink
        if node.orelse:
            self._stmt_sink = else_body
            for stmt in node.orelse:
                self.visit(stmt)
            self._stmt_sink = prev_sink
        self._emit(StmtIL(op="if", test=test, then_body=tuple(then_body), else_body=tuple(else_body)))

    def visit_For(self, node: ast.For) -> None:
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("Only simple loop variables are supported")
        if (
            not isinstance(node.iter, ast.Call)
            or not isinstance(node.iter.func, ast.Name)
            or node.iter.func.id != "range"
        ):
            raise NotImplementedError("Only range(...) loops are supported")
        args = node.iter.args
        if len(args) == 1:
            start = ValueIL(kind="lit", type="i32", literal=0)
            stop = self.expr(args[0])
        elif len(args) == 2:
            start = self.expr(args[0])
            stop = self.expr(args[1])
        else:
            raise NotImplementedError("Only range(stop) and range(start, stop) are supported")
        self.local_types[node.target.id] = "i32"
        loop_body: list[StmtIL] = []
        prev_sink = self._stmt_sink
        self._stmt_sink = loop_body
        for stmt in node.body:
            self.visit(stmt)
        self._stmt_sink = prev_sink
        self._emit(
            StmtIL(
                op="for.range",
                loop_var=node.target.id,
                loop_start=start,
                loop_stop=stop,
                loop_body=tuple(loop_body),
            )
        )

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None:
            raise NotImplementedError("Dense ECS systems only support bare return")
        self._emit(StmtIL(op="ret"))

    def visit_Break(self, node: ast.Break) -> None:
        self._emit(StmtIL(op="break"))

    def visit_Continue(self, node: ast.Continue) -> None:
        self._emit(StmtIL(op="continue"))

    def _parse_component_constructor(self, node: ast.Call):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError("Structural component payloads must be component constructor calls")
        comp_name = node.func.id
        comp_type = next(
            (ctype for ctype in self.world.component_schemas if ctype.__name__ == comp_name),
            None,
        )
        if comp_type is None:
            raise ValueError(f"Unknown component constructor: {comp_name}")
        schema = self.world.component_schemas[comp_type]
        values: dict[str, ValueIL] = {}
        for keyword in node.keywords:
            values[keyword.arg] = self.expr(keyword.value)
        missing = [fname for fname, _ftype in schema.fields if fname not in values]
        if missing:
            raise ValueError(f"Component constructor '{comp_name}' is missing fields: {', '.join(missing)}")
        return comp_type, values

    def _lookup_declared_archetype(self, component_types):
        sig = tuple(sorted(component_types, key=lambda c: c.__name__))
        arch = self.world.archetypes.get(sig)
        if arch is None or not arch.fixed_capacity:
            raise ValueError(
                f"GPU structural mutation requires predeclared archetype {tuple(c.__name__ for c in sig)}"
            )
        return arch

    def _build_payload_for_archetype(
        self,
        dst_arch,
        *,
        constructor_type=None,
        constructor_values: dict | None = None,
    ) -> dict[str, ValueIL]:
        constructor_values = constructor_values or {}
        param_for_comp = {comp: name for name, comp in self.param_component_map.items()}
        payload: dict[str, ValueIL] = {}
        for comp_type in dst_arch.component_types:
            schema = self.world.component_schemas[comp_type]
            for field_name, _ftype in schema.fields:
                key = f"{comp_type.__name__}.{field_name}"
                if comp_type == constructor_type and field_name in constructor_values:
                    payload[key] = constructor_values[field_name]
                elif comp_type in self.arch.component_types:
                    pname = param_for_comp.get(comp_type)
                    if pname is not None:
                        payload[key] = self._col_field_value(pname, field_name, comp_type)
        return payload

    def _emit_spawn(self, call: ast.Call) -> None:
        constructors = [self._parse_component_constructor(arg) for arg in call.args]
        component_types = tuple(comp_type for comp_type, _values in constructors)
        dst_arch = self._lookup_declared_archetype(component_types)
        payload: dict[str, ValueIL] = {}
        for comp_type, fields in constructors:
            for field_name, value in fields.items():
                payload[f"{comp_type.__name__}.{field_name}"] = value
        self._emit(
            StmtIL(
                op="emit.spawn",
                effect={
                    "dst_archetype_id": int(dst_arch.id),
                    "payload": {k: v.to_record() for k, v in payload.items()},
                },
            )
        )

    def _emit_destroy(self, call: ast.Call) -> None:
        if call.args or call.keywords:
            raise ValueError("destroy_entity() does not take arguments inside ECS systems")
        self._emit(StmtIL(op="emit.destroy", effect={"entity_row": self.row_index}))

    def _emit_transition(self, call: ast.Call, *, mode: str) -> None:
        constructors = [self._parse_component_constructor(arg) for arg in call.args if isinstance(arg, ast.Call)]
        type_names = [arg.id for arg in call.args if isinstance(arg, ast.Name)]
        current_types = list(self.arch.component_types)
        if mode == "add":
            if len(constructors) != 1:
                raise ValueError("add_component(...) currently supports exactly one component constructor")
            comp_type, field_values = constructors[0]
            comp_name = comp_type.__name__
            if comp_type in current_types:
                raise ValueError(f"Current archetype already contains {comp_name}")
            target_types = tuple(current_types + [comp_type])
        else:
            if len(type_names) != 1:
                raise ValueError("remove_component(...) currently supports exactly one component type")
            comp_name = type_names[0]
            comp_type = next(
                (ctype for ctype in self.world.component_schemas if ctype.__name__ == comp_name),
                None,
            )
            if comp_type is None:
                raise ValueError(f"Unknown component type in remove_component(...): {comp_name}")
            if comp_type not in current_types:
                raise ValueError(f"Current archetype does not contain {comp_name}")
            target_types = tuple(comp for comp in current_types if comp != comp_type)
            field_values = {}
        dst_arch = self._lookup_declared_archetype(target_types)
        payload = self._build_payload_for_archetype(
            dst_arch,
            constructor_type=comp_type if mode == "add" else None,
            constructor_values=field_values if mode == "add" else None,
        )
        self._emit(
            StmtIL(
                op=f"emit.{mode}_component",
                effect={
                    "src_archetype_id": int(self.arch.id),
                    "dst_archetype_id": int(dst_arch.id),
                    "component": comp_name,
                    "payload": {k: v.to_record() for k, v in payload.items()},
                },
            )
        )

    def _emit_atomic_add(self, call: ast.Call, result_name: str | None = None) -> None:
        if len(call.args) != 3:
            raise ValueError("atomic_add expects (buffer, index, value)")
        buffer_node, index_node, value_node = call.args
        if not isinstance(buffer_node, ast.Name) or buffer_node.id not in self.param_buffer_map:
            raise ValueError("atomic_add first argument must be a buffer parameter")
        spec = self.param_buffer_map[buffer_node.id]
        if isinstance(index_node, ast.Tuple):
            indices = tuple(self.expr(item) for item in index_node.elts)
        else:
            indices = (self.expr(index_node),)
        value = self.expr(value_node)
        effect = {
            "buffer": buffer_node.id,
            "ndim": spec.ndim,
            "indices": [v.to_record() for v in indices],
            "value": value.to_record(),
        }
        if result_name is not None:
            effect["result"] = result_name
        self._emit(StmtIL(op="atomic.add", effect=effect))

    def _emit_release_slot(self, call: ast.Call) -> None:
        if len(call.args) != 3:
            raise ValueError("release_slot expects (free_stack, free_count, idx)")
        free_stack, free_count, idx = call.args
        if not isinstance(free_stack, ast.Name) or not isinstance(free_count, ast.Name):
            raise ValueError("release_slot expects buffer parameters")
        idx_val = self.expr(idx)
        self._emit(
            StmtIL(
                op="emit.release_slot",
                effect={
                    "free_stack": free_stack.id,
                    "free_count": free_count.id,
                    "index": idx_val.to_record(),
                },
            )
        )

    def _subscript_indices(self, node: ast.Subscript) -> tuple[ValueIL, ...]:
        slice_node = node.slice
        if isinstance(slice_node, ast.Tuple):
            return tuple(self.expr(item) for item in slice_node.elts)
        return (self.expr(slice_node),)

    def expr(self, node: ast.AST) -> ValueIL:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.param_component_map:
                comp_type = self.param_component_map[base]
                return self._col_field_value(base, node.attr, comp_type)
            if base in self.param_resource_map:
                res_type = self.param_resource_map[base]
                return ValueIL(
                    kind="res",
                    type=self._resource_field_type(res_type, node.attr),
                    param=base,
                    field=node.attr,
                )

        if isinstance(node, ast.Name):
            if node.id in self.local_types:
                return ValueIL(kind="local", type=self.local_types[node.id], name=node.id)
            if node.id == "i":
                return ValueIL(kind="builtin", type="i32", name="i")
            if node.id in self.param_buffer_map:
                return ValueIL(kind="buffer", type="buffer", name=node.id)
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ValueIL(kind="lit", type="i32", literal=int(node.value))
            if isinstance(node.value, float):
                return ValueIL(kind="lit", type="f32", literal=float(node.value))
            return ValueIL(kind="lit", type="i32", literal=int(node.value))

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base not in self.param_buffer_map:
                raise NotImplementedError(ast.dump(node))
            spec = self.param_buffer_map[base]
            indices = self._subscript_indices(node)
            return ValueIL(
                kind="buf.load",
                type="f32" if spec.scalar_type.c_type == "float" else "i32",
                buffer=base,
                indices=indices,
            )

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "len":
                base = node.args[0].id
                return ValueIL(kind="buf.len", type="i32", buffer=base)
            if node.func.id in {"int", "float", "sqrt", "sin", "cos", "claim_slot", "alloc_list_slot"}:
                temp = self.temps.fresh("f32" if node.func.id in {"sqrt", "sin", "cos", "float"} else "i32")
                self._emit(
                    StmtIL(
                        op="call",
                        result=temp,
                        effect={
                            "callee": node.func.id,
                            "args": [self.expr(arg).to_record() for arg in node.args],
                        },
                    )
                )
                return temp
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.BinOp):
            left = self.expr(node.left)
            right = self.expr(node.right)
            result_type = self._coerce_numeric_type(left.type, right.type)
            temp = self.temps.fresh(result_type)
            self._emit(StmtIL(op="binop", result=temp, effect={"binop": self.op(node.op)}, lhs=left, rhs=right))
            return temp

        if isinstance(node, ast.BoolOp):
            temp = self.temps.fresh("i32")
            self._emit(
                StmtIL(
                    op="boolop",
                    result=temp,
                    effect={
                        "boolop": "and" if isinstance(node.op, ast.And) else "or",
                        "values": [self.expr(v).to_record() for v in node.values],
                    },
                )
            )
            return temp

        if isinstance(node, ast.Compare):
            left = self.expr(node.left)
            right = self.expr(node.comparators[0])
            temp = self.temps.fresh("i32")
            self._emit(
                StmtIL(
                    op="cmp",
                    result=temp,
                    effect={"cmp": self.op(node.ops[0])},
                    lhs=left,
                    rhs=right,
                )
            )
            return temp

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand = self.expr(node.operand)
            temp = self.temps.fresh(operand.type)
            self._emit(StmtIL(op="unary", result=temp, effect={"unary": "neg"}, operands=(operand,)))
            return temp

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = self.expr(node.operand)
            temp = self.temps.fresh("i32")
            self._emit(StmtIL(op="unary", result=temp, effect={"unary": "not"}, operands=(operand,)))
            return temp

        raise NotImplementedError(ast.dump(node))


def lower_system_to_strata_il(system_ir, world, arch) -> StrataFunctionIL:
    lowerer = AstToStrataIL(system_ir, world, arch)
    body = lowerer.lower()
    params = []
    for name, comp in system_ir.component_params:
        params.append({"kind": "component", "name": name, "type": comp.__name__})
    for name, res in system_ir.resource_params:
        params.append({"kind": "resource", "name": name, "type": res.__name__})
    for name, spec in system_ir.buffer_params:
        params.append(
            {
                "kind": "buffer",
                "name": name,
                "world_name": spec.world_name,
                "scalar_type": spec.scalar_type.name,
                "ndim": spec.ndim,
            }
        )
    entry, blocks = _lower_body_to_cfg(body)
    return StrataFunctionIL(
        system=system_ir.name,
        group=system_ir.group,
        operator=system_ir.operator,
        archetype_id=int(arch.id),
        signature=tuple(c.__name__ for c in arch.component_types),
        query=_query_record(system_ir.query) or {},
        reads=tuple(c.__name__ for c in system_ir.reads),
        writes=tuple(c.__name__ for c in system_ir.writes),
        params=tuple(params),
        row_index=lowerer.row_index,
        entry=entry,
        blocks=blocks,
        body=body,
    )


def build_strata_module(world, system_irs) -> StrataModuleIL:
    from ..backends.cupy_backend.external_registry import resolve_external_bindings

    functions: list[StrataFunctionIL] = []
    for system_ir in system_irs:
        if system_ir.operator not in (MAP_ENTITIES, DEVICE):
            continue
        if system_ir.operator == DEVICE and system_ir.device_domain in {BUFFER_LENGTH, SCALAR}:
            binding = device_plan_binding(system_ir)
            functions.append(lower_system_to_strata_il(system_ir, world, binding))
            continue
        if system_ir.operator == DEVICE and system_ir.device_domain != ENTITY_ROWS:
            continue
        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            functions.append(lower_system_to_strata_il(system_ir, world, arch))
    return StrataModuleIL(functions=tuple(functions))
