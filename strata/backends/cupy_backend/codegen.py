from __future__ import annotations

import ast
from dataclasses import fields

import numpy as np

from ...frontend.decorators import BUFFER_LENGTH, DEVICE, ENTITY_ROWS, SCALAR
from .. import gpu_ops
from ..gpu_ops import get_kernel
from .row_chunk_paging import live_row_count
from .structural import (
    archetype_uses_row_scoped_slots,
    structural_layout,
    structural_queue_alloc_helper_lines,
    uses_handwritten_indexed_slots,
)


class DenseKernelLowerer(ast.NodeVisitor):
    def __init__(self, system_ir, world, arch):
        self.system_ir = system_ir
        self.world = world
        self.arch = arch
        self.param_component_map = dict(system_ir.component_params)
        self.param_resource_map = dict(system_ir.resource_params)
        self.param_buffer_map = dict(system_ir.buffer_params)
        self.local_types = {}
        self.lines = []
        self.indent = 0
        self.helpers = {}
        self.uses_structural_queue = False
        self.row_index = "row"

    def lower(self):
        # `map_entities` lowers directly from the already-built IR body instead of
        # re-reading Python source, so backend compilation has one source of truth.
        for stmt in self.system_ir.body_ast:
            self.visit(stmt)
        return self.lines

    def helper_blocks(self):
        return [self.helpers[name] for name in sorted(self.helpers)]

    def emit(self, line):
        self.lines.append(f"{'    ' * self.indent}{line}")

    def op(self, op):
        table = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.Mod: "%",
            ast.Lt: "<",
            ast.Gt: ">",
            ast.LtE: "<=",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        for k, v in table.items():
            if isinstance(op, k):
                return v
        raise NotImplementedError(type(op))

    def _coerce_numeric_type(self, left_type, right_type):
        if "float" in {left_type, right_type}:
            return "float"
        return "int"

    def _component_field_type(self, comp_type, field_name):
        schema = self.world.component_schemas[comp_type]
        for fname, ftype in schema.fields:
            if fname == field_name:
                return ftype.c_type
        raise ValueError(f"Unknown component field {comp_type.__name__}.{field_name}")

    def _resource_field_type(self, res_type, field_name):
        for rf in fields(res_type):
            if rf.name == field_name:
                return rf.type.c_type
        raise ValueError(f"Unknown resource field {res_type.__name__}.{field_name}")

    def _buffer_index(self, spec, base_name, indices):
        if spec.ndim == 1:
            if len(indices) != 1:
                raise NotImplementedError("1D buffers must be indexed with one dimension")
            return f"{base_name}[{indices[0]}]"
        if spec.ndim == 2:
            if len(indices) != 2:
                raise NotImplementedError("2D buffers must be indexed with two dimensions")
            return f"{base_name}[(({indices[0]}) * {base_name}_dim1) + ({indices[1]})]"
        raise NotImplementedError(f"Unsupported buffer ndim: {spec.ndim}")

    def _subscript_indices(self, node):
        slice_node = node.slice
        if isinstance(slice_node, ast.Tuple):
            return [self.expr(item)[0] for item in slice_node.elts]
        return [self.expr(slice_node)[0]]

    def _atomic_add_stmt(self, call):
        if len(call.args) != 3:
            raise ValueError("atomic_add expects (buffer, index, value)")
        buffer_node, index_node, value_node = call.args
        if not isinstance(buffer_node, ast.Name) or buffer_node.id not in self.param_buffer_map:
            raise ValueError("atomic_add first argument must be a buffer parameter")
        spec = self.param_buffer_map[buffer_node.id]
        if isinstance(index_node, ast.Tuple):
            indices = [self.expr(item)[0] for item in index_node.elts]
        else:
            indices = [self.expr(index_node)[0]]
        value_code, _value_type = self.expr(value_node)
        target = self._buffer_index(spec, buffer_node.id, indices)
        self.emit(f"atomicAdd(&{target}, {value_code});")

    def _require_claim_slot_helper(self):
        self.helpers["claim_slot"] = "\n".join(
            [
                "__device__ inline int strata_claim_slot_i32(int* free_stack, int* free_count) {",
                "    int old = atomicSub(&free_count[0], 1);",
                "    if (old <= 0) {",
                "        atomicAdd(&free_count[0], 1);",
                "        return -1;",
                "    }",
                "    return free_stack[old - 1];",
                "}",
            ]
        )

    def _require_alloc_list_slot_helper(self):
        self.helpers["alloc_list_slot"] = "\n".join(
            [
                "__device__ inline int strata_alloc_list_slot_i32(int* active_count) {",
                "    return atomicAdd(&active_count[0], 1);",
                "}",
            ]
        )

    def _require_release_slot_helper(self):
        self.helpers["release_slot"] = "\n".join(
            [
                "__device__ inline void strata_release_slot_i32(int* free_stack, int* free_count, int idx) {",
                "    int old = atomicAdd(&free_count[0], 1);",
                "    free_stack[old] = idx;",
                "}",
            ]
        )

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id == "atomic_add":
                self._atomic_add_stmt(node.value)
                return
            if node.value.func.id == "release_slot":
                if len(node.value.args) != 3:
                    raise ValueError("release_slot expects (free_stack, free_count, idx)")
                free_stack, free_count, idx = node.value.args
                if not isinstance(free_stack, ast.Name) or not isinstance(free_count, ast.Name):
                    raise ValueError("release_slot expects buffer parameters for free_stack and free_count")
                if free_stack.id not in self.param_buffer_map or free_count.id not in self.param_buffer_map:
                    raise ValueError("release_slot expects declared buffer parameters")
                self._require_release_slot_helper()
                idx_code, _idx_type = self.expr(idx)
                self.emit(f"strata_release_slot_i32({free_stack.id}, {free_count.id}, {idx_code});")
                return
            if node.value.func.id == "destroy_entity":
                self._emit_destroy(node.value)
                return
            if node.value.func.id == "spawn_entity":
                self._emit_spawn(node.value)
                return
            if node.value.func.id == "add_component":
                self._emit_transition(node.value, mode="add")
                return
            if node.value.func.id == "remove_component":
                self._emit_transition(node.value, mode="remove")
                return
        raise NotImplementedError(ast.dump(node))

    def visit_Assign(self, node):
        if len(node.targets) != 1:
            raise NotImplementedError("Only single-target assignment is supported")
        rhs_code, rhs_type = self.expr(node.value)
        target = node.targets[0]

        if isinstance(target, ast.Name):
            if target.id not in self.local_types:
                self.local_types[target.id] = rhs_type
                self.emit(f"{rhs_type} {target.id} = {rhs_code};")
            else:
                self.emit(f"{target.id} = {rhs_code};")
            return

        lhs_code, _lhs_type = self.expr(target)
        self.emit(f"{lhs_code} = {rhs_code};")

    def visit_AugAssign(self, node):
        lhs_code, lhs_type = self.expr(node.target)
        rhs_code, rhs_type = self.expr(node.value)
        op = self.op(node.op)
        result_type = self._coerce_numeric_type(lhs_type, rhs_type)
        if isinstance(node.target, ast.Name) and node.target.id not in self.local_types:
            self.local_types[node.target.id] = result_type
            self.emit(f"{result_type} {node.target.id} = {node.target.id} {op} {rhs_code};")
            return
        self.emit(f"{lhs_code} = {lhs_code} {op} {rhs_code};")

    def visit_If(self, node):
        cond_code, _cond_type = self.expr(node.test)
        self.emit(f"if ({cond_code}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)
        self.indent -= 1
        self.emit("}")
        if node.orelse:
            self.emit("else {")
            self.indent += 1
            for stmt in node.orelse:
                self.visit(stmt)
            self.indent -= 1
            self.emit("}")

    def visit_For(self, node):
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("Only simple loop variables are supported")
        if not isinstance(node.iter, ast.Call) or not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range":
            raise NotImplementedError("Only range(...) loops are supported")

        args = node.iter.args
        if len(args) == 1:
            start_code = "0"
            stop_code, _stop_type = self.expr(args[0])
        elif len(args) == 2:
            start_code, _start_type = self.expr(args[0])
            stop_code, _stop_type = self.expr(args[1])
        else:
            raise NotImplementedError("Only range(stop) and range(start, stop) are supported")

        self.local_types[node.target.id] = "int"
        self.emit(f"for (int {node.target.id} = {start_code}; {node.target.id} < {stop_code}; ++{node.target.id}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)
        self.indent -= 1
        self.emit("}")

    def visit_Return(self, node):
        if node.value is not None:
            raise NotImplementedError("Dense ECS systems only support bare return")
        self.emit("return;")

    def visit_Break(self, node):
        self.emit("break;")

    def visit_Continue(self, node):
        self.emit("continue;")

    def _require_structural_defines(self):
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

    def _require_structural_helper(self):
        if "queue_alloc" in self.helpers:
            return
        self._require_structural_defines()
        allocation = getattr(self.world, "gpu_structural_allocation", "atomic")
        if allocation not in {"atomic", "warp", "block"}:
            return
        self.helpers["queue_alloc"] = "\n".join(
            structural_queue_alloc_helper_lines(self.world, device_attr="__device__ inline ")
        )

    def _lookup_declared_archetype(self, component_types):
        sig = tuple(sorted(component_types, key=lambda c: c.__name__))
        arch = self.world.archetypes.get(sig)
        if arch is None or not arch.fixed_capacity:
            raise ValueError(
                f"GPU structural mutation requires archetype {tuple(c.__name__ for c in sig)} to be predeclared with capacity"
            )
        return arch

    def _parse_component_constructor(self, node):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError("Structural component payloads must be component constructor calls")
        comp_name = node.func.id
        comp_type = next((ctype for ctype in self.world.component_schemas if ctype.__name__ == comp_name), None)
        if comp_type is None:
            raise ValueError(f"Unknown component constructor in structural call: {comp_name}")
        schema = self.world.component_schemas[comp_type]
        values = {}
        for keyword in node.keywords:
            values[keyword.arg] = self.expr(keyword.value)[0]
        missing = [fname for fname, _ftype in schema.fields if fname not in values]
        if missing:
            raise ValueError(f"Component constructor '{comp_name}' is missing fields: {', '.join(missing)}")
        return comp_type, values

    def _emit_payload_store_lines(self, slot_expr, dst_arch, payload_by_field):
        layout = structural_layout(self.world)["arch_layout"][dst_arch.id]
        for payload_idx, (key, _ctype) in enumerate(layout["f32_fields"]):
            value = payload_by_field[key]
            self.emit(f"cmd_payload_f32[({slot_expr} * STRUCT_MAX_F32_PAYLOAD) + {payload_idx}] = {value};")
        for payload_idx, (key, _ctype) in enumerate(layout["i32_fields"]):
            value = payload_by_field[key]
            self.emit(f"cmd_payload_i32[({slot_expr} * STRUCT_MAX_I32_PAYLOAD) + {payload_idx}] = {value};")

    def _uses_handwritten_indexed_structural_slots(self):
        return bool(self.world.gpu_structural_mode and uses_handwritten_indexed_slots(self.world, self.arch))

    def _uses_row_scoped_structural_slots(self):
        return bool(self.world.gpu_structural_mode and archetype_uses_row_scoped_slots(self.world, self.arch))

    def _indexed_structural_base(self):
        if self.arch.id == self.world.gpu_structural_emitter_archetype_id:
            return 0
        return int(self.world.gpu_structural_emitter_capacity)

    def _row_scoped_structural_base(self):
        bases = getattr(self.world, "gpu_structural_row_slot_bases", None) or {}
        return int(bases.get(int(self.arch.id), 0))

    def _emit_structural_open(self, *, kind_const):
        self.uses_structural_queue = True
        self._require_structural_defines()
        if self._uses_handwritten_indexed_structural_slots():
            base = self._indexed_structural_base()
            self.emit(f"int struct_slot = {base} + {self.row_index};")
            self.emit(f"if (struct_slot < {int(self.world.gpu_structural_command_capacity)}) {{")
            self.indent += 1
            self.emit(f"cmd_kind[struct_slot] = {kind_const};")
            self.emit("atomicExch(structural_pending, 1);")
            return
        if self._uses_row_scoped_structural_slots():
            base = self._row_scoped_structural_base()
            self.emit(f"int struct_slot = {base} + {self.row_index};")
            self.emit(f"if (struct_slot < {int(self.world.gpu_structural_command_capacity)}) {{")
            self.indent += 1
            self.emit(f"cmd_kind[struct_slot] = {kind_const};")
            self.emit("atomicExch(structural_pending, 1);")
            return
        self._require_structural_helper()
        self.emit("int struct_slot = strata_alloc_structural_slot(cmd_count, cmd_overflow, structural_pending);")
        self.emit("if (struct_slot >= 0) {")
        self.indent += 1
        self.emit(f"cmd_kind[struct_slot] = {kind_const};")

    def _emit_structural_close(self):
        if self._uses_handwritten_indexed_structural_slots() or self._uses_row_scoped_structural_slots():
            self.indent -= 1
            self.emit("}")
            return
        self.indent -= 1
        self.emit("}")

    def _emit_destroy(self, call):
        if call.args or call.keywords:
            raise ValueError("destroy_entity() does not take arguments inside ECS systems")
        self._emit_structural_open(kind_const="STRUCT_DESTROY_KIND")
        self.emit(f"cmd_entity[struct_slot] = entity_ids[{self.row_index}];")
        self.emit("cmd_dst_arch[struct_slot] = -1;")
        self._emit_structural_close()

    def _emit_spawn(self, call):
        constructors = [self._parse_component_constructor(arg) for arg in call.args]
        component_types = tuple(comp_type for comp_type, _values in constructors)
        dst_arch = self._lookup_declared_archetype(component_types)
        payload_by_field = {}
        for comp_type, values in constructors:
            for field_name, value in values.items():
                payload_by_field[f"{comp_type.__name__}.{field_name}"] = value
        self._emit_structural_open(kind_const="STRUCT_SPAWN_KIND")
        self.emit("cmd_entity[struct_slot] = -1;")
        self.emit(f"cmd_dst_arch[struct_slot] = {dst_arch.id};")
        self._emit_payload_store_lines("struct_slot", dst_arch, payload_by_field)
        self._emit_structural_close()

    def _emit_transition(self, call, *, mode):
        constructors = [self._parse_component_constructor(arg) for arg in call.args if isinstance(arg, ast.Call)]
        type_names = [arg.id for arg in call.args if isinstance(arg, ast.Name)]
        current_types = list(self.arch.component_types)
        if mode == "add":
            if len(constructors) != 1:
                raise ValueError("add_component(...) currently supports exactly one component constructor")
            add_type = constructors[0][0]
            if add_type in current_types:
                raise ValueError(f"Current archetype already contains {add_type.__name__}")
            target_types = tuple(current_types + [add_type])
        else:
            if len(type_names) != 1:
                raise ValueError("remove_component(...) currently supports exactly one component type")
            remove_type = next((ctype for ctype in self.world.component_schemas if ctype.__name__ == type_names[0]), None)
            if remove_type is None:
                raise ValueError(f"Unknown component type in remove_component(...): {type_names[0]}")
            if remove_type not in current_types:
                raise ValueError(f"Current archetype does not contain {remove_type.__name__}")
            target_types = tuple(comp for comp in current_types if comp != remove_type)
        dst_arch = self._lookup_declared_archetype(target_types)
        payload_by_field = {}
        for comp_type in dst_arch.component_types:
            schema = self.world.component_schemas[comp_type]
            constructor_values = constructors[0][1] if constructors and comp_type == constructors[0][0] else None
            for field_name, _ftype in schema.fields:
                key = f"{comp_type.__name__}.{field_name}"
                if constructor_values and field_name in constructor_values:
                    payload_by_field[key] = constructor_values[field_name]
                else:
                    payload_by_field[key] = None
        for pname, comp_type in self.system_ir.component_params:
            schema = self.world.component_schemas[comp_type]
            for field_name, _ftype in schema.fields:
                key = f"{comp_type.__name__}.{field_name}"
                if key in payload_by_field and payload_by_field[key] is None:
                    payload_by_field[key] = f"{pname}_{field_name}[{self.row_index}]"
        missing = [key for key, value in payload_by_field.items() if value is None]
        if missing:
            raise ValueError(f"Missing payload values for structural transition fields: {', '.join(missing)}")
        self._emit_structural_open(kind_const="STRUCT_TRANSITION_KIND")
        self.emit(f"cmd_entity[struct_slot] = entity_ids[{self.row_index}];")
        self.emit(f"cmd_dst_arch[struct_slot] = {dst_arch.id};")
        self._emit_payload_store_lines("struct_slot", dst_arch, payload_by_field)
        self._emit_structural_close()

    def expr(self, node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.param_component_map:
                comp_type = self.param_component_map[base]
                return f"{base}_{node.attr}[{self.row_index}]", self._component_field_type(comp_type, node.attr)
            if base in self.param_resource_map:
                res_type = self.param_resource_map[base]
                return node.attr, self._resource_field_type(res_type, node.attr)

        if isinstance(node, ast.Name):
            if node.id in self.local_types:
                return node.id, self.local_types[node.id]
            if node.id == "i":
                return "i", "int"
            if node.id in self.param_buffer_map:
                return node.id, "buffer"
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("1" if node.value else "0"), "int"
            if isinstance(node.value, float):
                return repr(node.value), "float"
            return repr(node.value), "int"

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base not in self.param_buffer_map:
                raise NotImplementedError(ast.dump(node))
            spec = self.param_buffer_map[base]
            indices = self._subscript_indices(node)
            return self._buffer_index(spec, base, indices), spec.scalar_type.c_type

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "len":
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                    raise ValueError("len() only supports a single buffer parameter")
                base = node.args[0].id
                if base not in self.param_buffer_map:
                    raise ValueError("len() only supports buffer parameters")
                return f"{base}_dim0", "int"
            if node.func.id == "int":
                if len(node.args) != 1:
                    raise ValueError("int() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"((int)({arg_code}))", "int"
            if node.func.id == "float":
                if len(node.args) != 1:
                    raise ValueError("float() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"((float)({arg_code}))", "float"
            if node.func.id == "sqrt":
                if len(node.args) != 1:
                    raise ValueError("sqrt() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"sqrtf({arg_code})", "float"
            if node.func.id == "sin":
                if len(node.args) != 1:
                    raise ValueError("sin() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"sinf({arg_code})", "float"
            if node.func.id == "cos":
                if len(node.args) != 1:
                    raise ValueError("cos() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"cosf({arg_code})", "float"
            if node.func.id == "claim_slot":
                if len(node.args) != 2:
                    raise ValueError("claim_slot expects (free_stack, free_count)")
                free_stack, free_count = node.args
                if not isinstance(free_stack, ast.Name) or not isinstance(free_count, ast.Name):
                    raise ValueError("claim_slot expects buffer parameters for free_stack and free_count")
                if free_stack.id not in self.param_buffer_map or free_count.id not in self.param_buffer_map:
                    raise ValueError("claim_slot expects declared buffer parameters")
                self._require_claim_slot_helper()
                return f"strata_claim_slot_i32({free_stack.id}, {free_count.id})", "int"
            if node.func.id == "alloc_list_slot":
                if len(node.args) != 1:
                    raise ValueError("alloc_list_slot expects (active_count)")
                active_count = node.args[0]
                if not isinstance(active_count, ast.Name) or active_count.id not in self.param_buffer_map:
                    raise ValueError("alloc_list_slot expects a declared buffer parameter")
                self._require_alloc_list_slot_helper()
                return f"strata_alloc_list_slot_i32({active_count.id})", "int"
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.BinOp):
            left_code, left_type = self.expr(node.left)
            right_code, right_type = self.expr(node.right)
            return (
                f"({left_code} {self.op(node.op)} {right_code})",
                self._coerce_numeric_type(left_type, right_type),
            )

        if isinstance(node, ast.BoolOp):
            joiner = "&&" if isinstance(node.op, ast.And) else "||"
            parts = [self.expr(value)[0] for value in node.values]
            return f"({' {} '.format(joiner).join(parts)})", "int"

        if isinstance(node, ast.Compare):
            left_code, _left_type = self.expr(node.left)
            right_code, _right_type = self.expr(node.comparators[0])
            return f"({left_code} {self.op(node.ops[0])} {right_code})", "int"

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand_code, operand_type = self.expr(node.operand)
            return f"(-{operand_code})", operand_type

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand_code, _operand_type = self.expr(node.operand)
            return f"(!{operand_code})", "int"

        raise NotImplementedError(ast.dump(node))


class DeviceKernelLowerer(ast.NodeVisitor):
    def __init__(self, system_ir, world):
        self.system_ir = system_ir
        self.world = world
        self.param_resource_map = dict(system_ir.resource_params)
        self.param_buffer_map = dict(system_ir.buffer_params)
        self.local_types = {}
        self.lines = []
        self.indent = 0
        self.helpers = {}

    def lower(self):
        for stmt in self.system_ir.body_ast:
            self.visit(stmt)
        return self.lines

    def emit(self, line):
        self.lines.append(f"{'    ' * self.indent}{line}")

    def helper_blocks(self):
        return [self.helpers[name] for name in sorted(self.helpers)]

    def op(self, op):
        table = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.Mod: "%",
            ast.Lt: "<",
            ast.Gt: ">",
            ast.LtE: "<=",
            ast.GtE: ">=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        for k, v in table.items():
            if isinstance(op, k):
                return v
        raise NotImplementedError(type(op))

    def _coerce_numeric_type(self, left_type, right_type):
        if "float" in {left_type, right_type}:
            return "float"
        return "int"

    def _buffer_index(self, spec, base_name, indices):
        if spec.ndim == 1:
            if len(indices) != 1:
                raise NotImplementedError("1D buffers must be indexed with one dimension")
            return f"{base_name}[{indices[0]}]"
        if spec.ndim == 2:
            if len(indices) != 2:
                raise NotImplementedError("2D buffers must be indexed with two dimensions")
            return f"{base_name}[(({indices[0]}) * {base_name}_dim1) + ({indices[1]})]"
        raise NotImplementedError(f"Unsupported buffer ndim: {spec.ndim}")

    def _subscript_indices(self, node):
        slice_node = node.slice
        if isinstance(slice_node, ast.Tuple):
            return [self.expr(item)[0] for item in slice_node.elts]
        return [self.expr(slice_node)[0]]

    def _atomic_add_stmt(self, call):
        if len(call.args) != 3:
            raise ValueError("atomic_add expects (buffer, index, value)")
        buffer_node, index_node, value_node = call.args
        if not isinstance(buffer_node, ast.Name) or buffer_node.id not in self.param_buffer_map:
            raise ValueError("atomic_add first argument must be a buffer parameter")
        spec = self.param_buffer_map[buffer_node.id]
        if isinstance(index_node, ast.Tuple):
            indices = [self.expr(item)[0] for item in index_node.elts]
        else:
            indices = [self.expr(index_node)[0]]
        value_code, _value_type = self.expr(value_node)
        target = self._buffer_index(spec, buffer_node.id, indices)
        self.emit(f"atomicAdd(&{target}, {value_code});")

    def _require_claim_slot_helper(self):
        self.helpers["claim_slot"] = "\n".join(
            [
                "__device__ inline int strata_claim_slot_i32(int* free_stack, int* free_count) {",
                "    int old = atomicSub(&free_count[0], 1);",
                "    if (old <= 0) {",
                "        atomicAdd(&free_count[0], 1);",
                "        return -1;",
                "    }",
                "    return free_stack[old - 1];",
                "}",
            ]
        )

    def _require_alloc_list_slot_helper(self):
        self.helpers["alloc_list_slot"] = "\n".join(
            [
                "__device__ inline int strata_alloc_list_slot_i32(int* active_count) {",
                "    return atomicAdd(&active_count[0], 1);",
                "}",
            ]
        )

    def _require_release_slot_helper(self):
        self.helpers["release_slot"] = "\n".join(
            [
                "__device__ inline void strata_release_slot_i32(int* free_stack, int* free_count, int idx) {",
                "    int old = atomicAdd(&free_count[0], 1);",
                "    free_stack[old] = idx;",
                "}",
            ]
        )

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            if node.value.func.id == "atomic_add":
                self._atomic_add_stmt(node.value)
                return
            if node.value.func.id == "release_slot":
                if len(node.value.args) != 3:
                    raise ValueError("release_slot expects (free_stack, free_count, idx)")
                free_stack, free_count, idx = node.value.args
                if not isinstance(free_stack, ast.Name) or not isinstance(free_count, ast.Name):
                    raise ValueError("release_slot expects buffer parameters for free_stack and free_count")
                if free_stack.id not in self.param_buffer_map or free_count.id not in self.param_buffer_map:
                    raise ValueError("release_slot expects declared buffer parameters")
                self._require_release_slot_helper()
                idx_code, _idx_type = self.expr(idx)
                self.emit(f"strata_release_slot_i32({free_stack.id}, {free_count.id}, {idx_code});")
                return
        raise NotImplementedError(ast.dump(node))

    def visit_Assign(self, node):
        if len(node.targets) != 1:
            raise NotImplementedError("Only single-target assignment is supported")
        rhs_code, rhs_type = self.expr(node.value)
        target = node.targets[0]

        if isinstance(target, ast.Name):
            if target.id not in self.local_types:
                self.local_types[target.id] = rhs_type
                self.emit(f"{rhs_type} {target.id} = {rhs_code};")
            else:
                self.emit(f"{target.id} = {rhs_code};")
            return

        lhs_code, _lhs_type = self.expr(target)
        self.emit(f"{lhs_code} = {rhs_code};")

    def visit_AugAssign(self, node):
        lhs_code, lhs_type = self.expr(node.target)
        rhs_code, rhs_type = self.expr(node.value)
        op = self.op(node.op)
        result_type = self._coerce_numeric_type(lhs_type, rhs_type)
        if isinstance(node.target, ast.Name) and node.target.id not in self.local_types:
            self.local_types[node.target.id] = result_type
            self.emit(f"{result_type} {node.target.id} = {node.target.id} {op} {rhs_code};")
            return
        self.emit(f"{lhs_code} = {lhs_code} {op} {rhs_code};")

    def visit_If(self, node):
        cond_code, _cond_type = self.expr(node.test)
        self.emit(f"if ({cond_code}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)
        self.indent -= 1
        self.emit("}")
        if node.orelse:
            self.emit("else {")
            self.indent += 1
            for stmt in node.orelse:
                self.visit(stmt)
            self.indent -= 1
            self.emit("}")

    def visit_For(self, node):
        if not isinstance(node.target, ast.Name):
            raise NotImplementedError("Only simple loop variables are supported")
        if not isinstance(node.iter, ast.Call) or not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range":
            raise NotImplementedError("Only range(...) loops are supported")

        args = node.iter.args
        if len(args) == 1:
            start_code = "0"
            stop_code, _stop_type = self.expr(args[0])
        elif len(args) == 2:
            start_code, _start_type = self.expr(args[0])
            stop_code, _stop_type = self.expr(args[1])
        else:
            raise NotImplementedError("Only range(stop) and range(start, stop) are supported")

        self.local_types[node.target.id] = "int"
        self.emit(f"for (int {node.target.id} = {start_code}; {node.target.id} < {stop_code}; ++{node.target.id}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)
        self.indent -= 1
        self.emit("}")

    def visit_Return(self, node):
        if node.value is not None:
            raise NotImplementedError("Device systems only support bare return")
        self.emit("return;")

    def visit_Break(self, node):
        self.emit("break;")

    def visit_Continue(self, node):
        self.emit("continue;")

    def expr(self, node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.param_resource_map:
                return node.attr, node.attr
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.Name):
            if node.id in self.local_types:
                return node.id, self.local_types[node.id]
            if node.id == "i":
                return "i", "int"
            if node.id in self.param_buffer_map:
                return node.id, "buffer"
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("1" if node.value else "0"), "int"
            if isinstance(node.value, float):
                return repr(node.value), "float"
            return repr(node.value), "int"

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base not in self.param_buffer_map:
                raise NotImplementedError(ast.dump(node))
            spec = self.param_buffer_map[base]
            indices = self._subscript_indices(node)
            return self._buffer_index(spec, base, indices), spec.scalar_type.c_type

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "len":
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Name):
                    raise ValueError("len() only supports a single buffer parameter")
                base = node.args[0].id
                if base not in self.param_buffer_map:
                    raise ValueError("len() only supports buffer parameters")
                return f"{base}_dim0", "int"
            if node.func.id == "int":
                if len(node.args) != 1:
                    raise ValueError("int() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"((int)({arg_code}))", "int"
            if node.func.id == "float":
                if len(node.args) != 1:
                    raise ValueError("float() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"((float)({arg_code}))", "float"
            if node.func.id == "sqrt":
                if len(node.args) != 1:
                    raise ValueError("sqrt() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"sqrtf({arg_code})", "float"
            if node.func.id == "sin":
                if len(node.args) != 1:
                    raise ValueError("sin() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"sinf({arg_code})", "float"
            if node.func.id == "cos":
                if len(node.args) != 1:
                    raise ValueError("cos() expects one argument")
                arg_code, _arg_type = self.expr(node.args[0])
                return f"cosf({arg_code})", "float"
            if node.func.id == "claim_slot":
                if len(node.args) != 2:
                    raise ValueError("claim_slot expects (free_stack, free_count)")
                free_stack, free_count = node.args
                if not isinstance(free_stack, ast.Name) or not isinstance(free_count, ast.Name):
                    raise ValueError("claim_slot expects buffer parameters for free_stack and free_count")
                if free_stack.id not in self.param_buffer_map or free_count.id not in self.param_buffer_map:
                    raise ValueError("claim_slot expects declared buffer parameters")
                self._require_claim_slot_helper()
                return f"strata_claim_slot_i32({free_stack.id}, {free_count.id})", "int"
            if node.func.id == "alloc_list_slot":
                if len(node.args) != 1:
                    raise ValueError("alloc_list_slot expects (active_count)")
                active_count = node.args[0]
                if not isinstance(active_count, ast.Name) or active_count.id not in self.param_buffer_map:
                    raise ValueError("alloc_list_slot expects a declared buffer parameter")
                self._require_alloc_list_slot_helper()
                return f"strata_alloc_list_slot_i32({active_count.id})", "int"
            raise NotImplementedError(ast.dump(node))

        if isinstance(node, ast.BinOp):
            left_code, left_type = self.expr(node.left)
            right_code, right_type = self.expr(node.right)
            return (
                f"({left_code} {self.op(node.op)} {right_code})",
                self._coerce_numeric_type(left_type, right_type),
            )

        if isinstance(node, ast.BoolOp):
            joiner = "&&" if isinstance(node.op, ast.And) else "||"
            parts = [self.expr(value)[0] for value in node.values]
            return f"({' {} '.format(joiner).join(parts)})", "int"

        if isinstance(node, ast.Compare):
            left_code, _left_type = self.expr(node.left)
            right_code, _right_type = self.expr(node.comparators[0])
            return f"({left_code} {self.op(node.ops[0])} {right_code})", "int"

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            operand_code, operand_type = self.expr(node.operand)
            return f"(-{operand_code})", operand_type

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand_code, _operand_type = self.expr(node.operand)
            return f"(!{operand_code})", "int"

        raise NotImplementedError(ast.dump(node))


def _hoist_block_barrier(body_lines: list[str]) -> tuple[list[str], list[str]]:
    """Move the prefix through the first block barrier above the per-row guard.

    ``__syncthreads`` must run on every thread in the block. The row guard
    skips threads past the live count, so a barrier left inside it deadlocks.
    """
    for index, line in enumerate(body_lines):
        if line.strip() == "__syncthreads();":
            return body_lines[: index + 1], body_lines[index + 1 :]
    return [], body_lines


def build_dense_map_cuda_source(system_ir, arch, world, *, cuda_kernel=None, structural_mode="atomic", entry_name=None):
    """Return (cuda_source, uses_structural_queue) for a dense entity-row map kernel.

    When ``cuda_kernel`` is provided (from ``compiled_plan['strata_cuda_il_module']``),
    NVRTC source is emitted from L1.6 only. Otherwise L1.5→L1.6 lowering runs here.
    """
    from ...ir.lower_to_strata_il import lower_system_to_strata_il
    from ...ir.strata_cuda_il import CudaKernelIL
    from .cuda_dialect import assemble_kernel_source, resolve
    from .cuda_il_codegen import emit_cuda_helper_sources, emit_cuda_kernel_body
    from .strata_il_codegen import build_dense_map_cuda_source_from_strata_il

    dialect = resolve(world)

    if cuda_kernel is None or structural_mode != "atomic":
        fn = lower_system_to_strata_il(system_ir, world, arch)
        body_lines, helper_blocks, uses_structural_queue, lowered = build_dense_map_cuda_source_from_strata_il(
            system_ir, arch, world, fn, structural_mode=structural_mode
        )
        if cuda_kernel is None:
            cuda_kernel = lowered
    else:
        if not isinstance(cuda_kernel, CudaKernelIL):
            raise TypeError("cuda_kernel must be a CudaKernelIL instance")
        body_lines = emit_cuda_kernel_body(cuda_kernel)
        helper_blocks = emit_cuda_helper_sources(cuda_kernel)
        uses_structural_queue = cuda_kernel.uses_structural_queue
    comp_params = system_ir.component_params
    buf_params = system_ir.buffer_params
    res_params = system_ir.resource_params

    if world.gpu_structural_mode and arch.fixed_capacity:
        arg_decls = ["const int row_base", "const int n", "const int* live_count", "int* entity_ids"]
    else:
        arg_decls = ["const int n"]

    for pname, comp in comp_params:
        for fname, ftype in world.component_schemas[comp].fields:
            arg_decls.append(f"{ftype.c_type}* {pname}_{fname}")

    for pname, spec in buf_params:
        arg_decls.append(f"const int {pname}_dim0")
        if spec.ndim >= 2:
            arg_decls.append(f"const int {pname}_dim1")
        arg_decls.append(f"{spec.scalar_type.c_type}* {pname}")

    for _pname, rcls in res_params:
        for rf in fields(rcls):
            arg_decls.append(f"const {rf.type.c_type} {rf.name}")

    if uses_structural_queue and structural_mode != "prefix_count":
        arg_decls.extend(
            [
                "int* cmd_count",
                "int* cmd_kind",
                "int* cmd_entity",
                "int* cmd_dst_arch",
                "float* cmd_payload_f32",
                "int* cmd_payload_i32",
                "int* cmd_overflow",
                "int* structural_pending",
            ]
        )
    if structural_mode in {"prefix_count", "prefix_emit"}:
        arg_decls.extend(["int* emit_count", "int* emit_offset"])
    if structural_mode == "prefix_emit":
        arg_decls.append("const int structural_prefix_base")
    direct_spawn_ids = tuple(getattr(cuda_kernel, "direct_spawn_arch_ids", ()) or ()) if cuda_kernel is not None else ()
    if direct_spawn_ids:
        arg_decls.extend(
            [
                "int* direct_free_entity_ids",
                "int* direct_free_entity_count",
                "unsigned char* direct_entity_alive",
                "int* direct_entity_archetype",
                "int* direct_entity_row",
            ]
        )
        for arch_id in direct_spawn_ids:
            dst = world.archetype_ids[int(arch_id)]
            prefix = f"direct_arch_{int(arch_id)}"
            arg_decls.append(f"const int {prefix}_capacity")
            arg_decls.append(f"int* {prefix}_live_count")
            arg_decls.append(f"int* {prefix}_entity_ids")
            for comp_type in dst.component_types:
                schema = world.component_schemas[comp_type]
                for fname, ftype in schema.fields:
                    key = f"{comp_type.__name__}.{fname}".replace(".", "_")
                    arg_decls.append(f"{ftype.c_type}* {prefix}_{key}")

    barrier_prefix, guarded_lines = _hoist_block_barrier(body_lines)
    if world.gpu_structural_mode and arch.fixed_capacity:
        prefix_prelude = []
        if structural_mode == "prefix_count":
            for pname, comp in comp_params:
                for fname, ftype in world.component_schemas[comp].fields:
                    prefix_prelude.append(
                        f"            {ftype.c_type} strata_shadow_{pname}_{fname} = {pname}_{fname}[row];"
                    )
        elif structural_mode == "prefix_emit":
            prefix_prelude.append("            int strata_structural_row_emit = 0;")
        kernel_body = [
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            *[f"    {line}" for line in barrier_prefix],
            "    if (i < n) {",
            "        int row = row_base + i;",
            "        if (row < live_count[0]) {",
            *prefix_prelude,
            *[f"            {line}" for line in guarded_lines],
            "        }",
            "    }",
        ]
    else:
        prefix_prelude = []
        if structural_mode == "prefix_count":
            for pname, comp in comp_params:
                for fname, ftype in world.component_schemas[comp].fields:
                    prefix_prelude.append(
                        f"        {ftype.c_type} strata_shadow_{pname}_{fname} = {pname}_{fname}[row];"
                    )
        elif structural_mode == "prefix_emit":
            prefix_prelude.append("        int strata_structural_row_emit = 0;")
        kernel_body = [
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            *[f"    {line}" for line in barrier_prefix],
            "    if (i < n) {",
            "        int row = i;",
            *prefix_prelude,
            *[f"        {line}" for line in guarded_lines],
            "    }",
        ]

    code = assemble_kernel_source(
        dialect,
        helpers=helper_blocks,
        entry_name=entry_name or system_ir.name,
        arg_decls=arg_decls,
        body_lines=kernel_body,
    )
    return code, uses_structural_queue


def emit_dense_map_op(system_ir, arch, world, *, cuda_kernel=None):
    # This is the generic ECS path: one dense kernel per matching archetype.
    use_prefix_structural = bool(
        getattr(world, "gpu_structural_allocation", "atomic") == "prefix"
        and world.gpu_structural_mode
        and arch.fixed_capacity
    )
    code, uses_structural_queue = build_dense_map_cuda_source(
        system_ir, arch, world, cuda_kernel=cuda_kernel
    )
    count_code = emit_code = None
    count_entry = emit_entry = None
    if use_prefix_structural and uses_structural_queue:
        count_entry = f"{system_ir.name}_struct_count_a{arch.id}"
        emit_entry = f"{system_ir.name}_struct_emit_a{arch.id}"
        count_code, _ = build_dense_map_cuda_source(
            system_ir,
            arch,
            world,
            cuda_kernel=cuda_kernel,
            structural_mode="prefix_count",
            entry_name=count_entry,
        )
        emit_code, _ = build_dense_map_cuda_source(
            system_ir,
            arch,
            world,
            cuda_kernel=cuda_kernel,
            structural_mode="prefix_emit",
            entry_name=emit_entry,
        )
    comp_params = system_ir.component_params
    buf_params = system_ir.buffer_params
    res_params = system_ir.resource_params

    from .cuda_dialect import resolve

    dialect = resolve(world).value
    kernel = get_kernel(code, system_ir.name, warm=True, dialect=dialect) if count_code is None else None
    count_kernel = get_kernel(count_code, count_entry, warm=True, dialect=dialect) if count_code is not None else None
    emit_kernel = get_kernel(emit_code, emit_entry, warm=True, dialect=dialect) if emit_code is not None else None
    fixed_launch = {"gen": -1, "call": None}
    direct_spawn_ids = tuple(getattr(cuda_kernel, "direct_spawn_arch_ids", ()) or ()) if cuda_kernel is not None else ()

    def _append_direct_spawn_args(args, world_):
        if not direct_spawn_ids:
            return
        state = world_.gpu_structural_state
        args.extend(
            [
                state["free_entity_ids"],
                state["free_entity_count"],
                state["entity_alive"],
                state["entity_archetype"],
                state["entity_row"],
            ]
        )
        for arch_id in direct_spawn_ids:
            dst = world_.archetype_ids[int(arch_id)]
            args.append(int(dst.capacity or 0))
            args.append(dst.live_count_gpu)
            args.append(dst.entity_ids_gpu)
            columns = dst.columns_gpu
            for comp_type in dst.component_types:
                schema = world_.component_schemas[comp_type]
                for fname, _ftype in schema.fields:
                    args.append(columns[f"{comp_type.__name__}.{fname}"])

    def _ensure_prefix_capacity(world_, n_chunk: int):
        state = world_.gpu_structural_state
        current = int(state.get("emit_capacity", 0))
        if current >= int(n_chunk):
            return
        new_cap = int(max(n_chunk, current * 2 if current else n_chunk))
        state["emit_count"] = gpu_ops.zeros((new_cap,), dtype="int32")
        state["emit_offset"] = gpu_ops.zeros((new_cap,), dtype="int32")
        state["emit_capacity"] = new_cap

    def _clear_cmd_kind_range(state, start: int, stop: int):
        if stop <= start:
            return
        if gpu_ops.current_backend() == "cupy":
            state["cmd_kind"][start:stop].fill(0)
            return
        host = state["cmd_kind"].get()
        host[start:stop] = 0
        state["cmd_kind"].upload(host)

    def _prefix_scan(world_, n_chunk: int) -> tuple[int, int]:
        state = world_.gpu_structural_state
        base = int(state["cmd_count"].get()[0])
        if n_chunk <= 0:
            return base, 0
        if gpu_ops.current_backend() == "cupy":
            import cupy as cp

            counts = state["emit_count"][:n_chunk]
            inclusive = cp.cumsum(counts, dtype=cp.int32)
            state["emit_offset"][:n_chunk] = inclusive - counts
            total = int(inclusive[-1].get()) if n_chunk else 0
        else:
            counts_host = state["emit_count"].get()[:n_chunk].astype(np.int32, copy=False)
            offsets = np.cumsum(counts_host, dtype=np.int32) - counts_host
            total = int(counts_host.sum())
            full_offsets = state["emit_offset"].get()
            full_offsets[:n_chunk] = offsets
            state["emit_offset"].upload(full_offsets)
        capacity = int(world_.gpu_structural_command_capacity)
        new_count = base + total
        if new_count > capacity:
            state["cmd_overflow"][0] = 1
            new_count = capacity
        _clear_cmd_kind_range(state, base, new_count)
        state["cmd_count"][0] = int(new_count)
        if total > 0:
            state["structural_pending"][0] = 1
        return base, total

    def _launch_chunk(
        world_,
        *,
        row_base: int,
        n_chunk: int,
        column_source,
        launch_kernel=None,
        structural_mode="atomic",
        prefix_base=0,
    ):
        if n_chunk <= 0:
            return
        launch_kernel = launch_kernel or kernel
        if world_.gpu_structural_mode and arch.fixed_capacity:
            entity_ids = column_source.get("__entity_ids__", arch.entity_ids_gpu)
            args = [int(row_base), int(n_chunk), arch.live_count_gpu, entity_ids]
        else:
            args = [int(n_chunk)]

        for _pname, comp in comp_params:
            for fname, _ftype in world_.component_schemas[comp].fields:
                key = f"{comp.__name__}.{fname}"
                args.append(column_source[key])

        for _pname, spec in buf_params:
            gpu = world_.buffers_gpu[spec.world_name]
            args.append(int(gpu.shape[0]))
            if spec.ndim >= 2:
                args.append(int(gpu.shape[1]))
            args.append(gpu.ravel() if spec.ndim > 1 else gpu)

        for _pname, rcls in res_params:
            resource = world_.resources[rcls]
            for rf in fields(rcls):
                args.append(getattr(resource, rf.name))

        if (uses_structural_queue and structural_mode == "atomic") or structural_mode == "prefix_emit":
            state = world_.gpu_structural_state
            args.extend(
                [
                    state["cmd_count"],
                    state["cmd_kind"],
                    state["cmd_entity"],
                    state["cmd_dst_arch"],
                    state["cmd_payload_f32"].ravel(),
                    state["cmd_payload_i32"].ravel(),
                    state["cmd_overflow"],
                    state["structural_pending"],
                ]
            )
        if structural_mode in {"prefix_count", "prefix_emit"}:
            state = world_.gpu_structural_state
            args.extend([state["emit_count"], state["emit_offset"]])
        if structural_mode == "prefix_emit":
            args.append(int(prefix_base))
        _append_direct_spawn_args(args, world_)

        block = 256
        grid = (int(n_chunk) + block - 1) // block
        launch_kernel((grid,), (block,), tuple(args))

    def _bind_fixed_launch(world_):
        n_chunk = int(arch.capacity or 0)
        args = [0, n_chunk, arch.live_count_gpu, arch.entity_ids_gpu]
        columns = arch.columns_gpu
        for _pname, comp in comp_params:
            for fname, _ftype in world_.component_schemas[comp].fields:
                args.append(columns[f"{comp.__name__}.{fname}"])
        for _pname, spec in buf_params:
            gpu = world_.buffers_gpu[spec.world_name]
            args.append(int(gpu.shape[0]))
            if spec.ndim >= 2:
                args.append(int(gpu.shape[1]))
            args.append(gpu.ravel() if spec.ndim > 1 else gpu)
        for _pname, rcls in res_params:
            resource = world_.resources[rcls]
            for rf in fields(rcls):
                args.append(getattr(resource, rf.name))
        if uses_structural_queue:
            state = world_.gpu_structural_state
            args.extend(
                [
                    state["cmd_count"],
                    state["cmd_kind"],
                    state["cmd_entity"],
                    state["cmd_dst_arch"],
                    state["cmd_payload_f32"].ravel(),
                    state["cmd_payload_i32"].ravel(),
                    state["cmd_overflow"],
                    state["structural_pending"],
                ]
            )
        _append_direct_spawn_args(args, world_)
        block = 256
        grid = (n_chunk + block - 1) // block
        return (grid,), (block,), tuple(args)

    def _launch_prefix_chunk(world_, *, row_base: int, n_chunk: int, column_source):
        if count_kernel is None or emit_kernel is None:
            _launch_chunk(world_, row_base=row_base, n_chunk=n_chunk, column_source=column_source)
            return
        _ensure_prefix_capacity(world_, n_chunk)
        state = world_.gpu_structural_state
        state["emit_count"].fill(0)
        _launch_chunk(
            world_,
            row_base=row_base,
            n_chunk=n_chunk,
            column_source=column_source,
            launch_kernel=count_kernel,
            structural_mode="prefix_count",
        )
        base, _total = _prefix_scan(world_, n_chunk)
        _launch_chunk(
            world_,
            row_base=row_base,
            n_chunk=n_chunk,
            column_source=column_source,
            launch_kernel=emit_kernel,
            structural_mode="prefix_emit",
            prefix_base=base,
        )

    def op(world_):
        paging = world_.paging
        use_chunks = paging is not None and paging.chunk_rows_for(arch) is not None

        if use_chunks:
            live = live_row_count(arch) if arch.live_count_gpu is not None else int(arch.size)
            if live <= 0:
                return
            # A byte budget with no frame pool streams one chunk, then drops it.
            # A frame pool keeps the LRU working set for the next system.
            stream_one_chunk = paging.device_budget_bytes is not None and paging.resident_frames is None
            for chunk_idx in paging.live_chunk_indices(arch):
                paging.ensure_row_chunk_resident(arch, chunk_idx, step=world_.sim_step, stream=paging.copy_stream)
                row_base, n_chunk = paging.chunk_launch_bounds(arch, chunk_idx)
                if row_base >= live:
                    continue
                n_chunk = min(int(n_chunk), int(live) - int(row_base))
                launcher = _launch_prefix_chunk if count_kernel is not None else _launch_chunk
                launcher(
                    world_,
                    row_base=0,
                    n_chunk=n_chunk,
                    column_source=paging.chunk_gpu_columns(arch, chunk_idx),
                )
                if stream_one_chunk:
                    paging.evict_row_chunks_except(arch, chunk_idx, stream=paging.copy_stream)
            if stream_one_chunk:
                paging.release_row_chunks(arch, stream=paging.copy_stream)
            gpu_ops.device_synchronize()
            return

        if paging is not None:
            paging.ensure_archetype_resident(arch, step=world_.sim_step, stream=paging.copy_stream)
            paging.copy_stream.synchronize()

        if (
            count_kernel is None
            and paging is None
            and world_.gpu_structural_mode
            and arch.fixed_capacity
            and arch.entity_ids_gpu is not None
            and arch.live_count_gpu is not None
            and int(arch.capacity or 0) > 0
        ):
            gen = int(getattr(world_, "device_bind_generation", 0))
            if fixed_launch["gen"] != gen:
                fixed_launch["call"] = _bind_fixed_launch(world_)
                fixed_launch["gen"] = gen
            grid, block, args = fixed_launch["call"]
            kernel(grid, block, args)
            return

        if world_.gpu_structural_mode and arch.fixed_capacity:
            row_base = 0
            n_chunk = int(arch.capacity or 0)
            if n_chunk <= 0:
                return
            column_source = arch.columns_gpu
            if arch.entity_ids_gpu is not None:
                column_source = {**arch.columns_gpu, "__entity_ids__": arch.entity_ids_gpu}
            else:
                column_source = dict(arch.columns_gpu)
        else:
            row_base = 0
            n_chunk = int(arch.size)
            if n_chunk == 0:
                return
            column_source = arch.columns_gpu

        launcher = _launch_prefix_chunk if count_kernel is not None else _launch_chunk
        launcher(world_, row_base=row_base, n_chunk=n_chunk, column_source=column_source)

    return op


def build_device_domain_cuda_source(system_ir, world, *, cuda_kernel=None) -> str:
    if system_ir.device_domain == ENTITY_ROWS:
        raise NotImplementedError("Device entity-row lowering is not implemented yet")

    from ...ir.lower_to_strata_il import device_plan_binding, lower_system_to_strata_il
    from ...ir.strata_cuda_il import CudaKernelIL
    from .cuda_il_codegen import emit_cuda_helper_sources, emit_cuda_kernel_body
    from .strata_il_codegen import build_dense_map_cuda_source_from_strata_il

    binding = device_plan_binding(system_ir)
    if cuda_kernel is None:
        fn = lower_system_to_strata_il(system_ir, world, binding)
        body_lines, helper_blocks, _uses_structural, _lowered = build_dense_map_cuda_source_from_strata_il(
            system_ir, binding, world, fn
        )
    else:
        if not isinstance(cuda_kernel, CudaKernelIL):
            raise TypeError("cuda_kernel must be a CudaKernelIL instance")
        body_lines = emit_cuda_kernel_body(cuda_kernel)
        helper_blocks = emit_cuda_helper_sources(cuda_kernel)

    buf_params = system_ir.buffer_params
    res_params = system_ir.resource_params

    arg_decls = ["const int n"]
    for pname, spec in buf_params:
        arg_decls.append(f"const int {pname}_dim0")
        if spec.ndim >= 2:
            arg_decls.append(f"const int {pname}_dim1")
        arg_decls.append(f"{spec.scalar_type.c_type}* {pname}")

    for _pname, rcls in res_params:
        for rf in fields(rcls):
            arg_decls.append(f"const {rf.type.c_type} {rf.name}")

    from .cuda_dialect import assemble_kernel_source, resolve

    gate = "i == 0" if system_ir.device_domain == SCALAR else "i < n"
    return assemble_kernel_source(
        resolve(world),
        helpers=helper_blocks,
        entry_name=system_ir.name,
        arg_decls=arg_decls,
        body_lines=[
            "    int i = blockDim.x * blockIdx.x + threadIdx.x;",
            f"    if ({gate}) {{",
            *[f"        {line}" for line in body_lines],
            "    }",
        ],
    )


def emit_device_op(system_ir, world, *, cuda_kernel=None):
    if system_ir.device_domain == ENTITY_ROWS:
        raise NotImplementedError("Device entity-row lowering is not implemented yet")

    code = build_device_domain_cuda_source(system_ir, world, cuda_kernel=cuda_kernel)
    buf_params = system_ir.buffer_params
    res_params = system_ir.resource_params
    from .cuda_dialect import resolve

    kernel = get_kernel(code, system_ir.name, warm=True, dialect=resolve(world).value)
    buffer_param_map = dict(buf_params)
    fixed_launch = {"gen": -1, "call": None}

    def _bind_device_launch(world_, n):
        args = [n]
        for _pname, spec in buf_params:
            gpu = world_.buffers_gpu[spec.world_name]
            args.append(int(gpu.shape[0]))
            if spec.ndim >= 2:
                args.append(int(gpu.shape[1]))
            args.append(gpu.ravel() if spec.ndim > 1 else gpu)
        for _pname, rcls in res_params:
            resource = world_.resources[rcls]
            for rf in fields(rcls):
                args.append(getattr(resource, rf.name))
        block = 1 if system_ir.device_domain == SCALAR else 256
        grid = 1 if system_ir.device_domain == SCALAR else max(1, (n + block - 1) // block)
        return (grid,), (block,), tuple(args)

    def op(world_):
        if system_ir.device_domain == SCALAR:
            n = 1
        elif system_ir.device_domain == BUFFER_LENGTH:
            extent_spec = buffer_param_map[system_ir.device_extent]
            extent_buf = world_.buffers_gpu[extent_spec.world_name]
            n = int(extent_buf.shape[0])
        else:
            raise NotImplementedError(f"Unsupported device domain: {system_ir.device_domain}")

        if not res_params:
            gen = int(getattr(world_, "device_bind_generation", 0))
            cached = fixed_launch["call"]
            if fixed_launch["gen"] != gen or cached is None or cached[0] != n:
                fixed_launch["call"] = (n, _bind_device_launch(world_, n))
                fixed_launch["gen"] = gen
            _n, (grid, block, args) = fixed_launch["call"]
            kernel(grid, block, args)
            return

        grid, block, args = _bind_device_launch(world_, n)
        kernel(grid, block, args)

    return op