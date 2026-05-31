import ast
import inspect
import textwrap

from ..frontend.decorators import BUFFER_LENGTH, DEVICE, ENTITY_ROWS, EXTERNAL, MAP_ENTITIES, SCALAR
from ..frontend.query import All
from .nodes import SystemIR


def _infer_params(fn):
    component_params = []
    resource_params = []
    buffer_params = []

    sig = inspect.signature(fn)
    for name, param in sig.parameters.items():
        ann = param.annotation
        kind = getattr(ann, "__strata_kind__", None)
        if kind == "component":
            component_params.append((name, ann))
        elif kind == "resource":
            resource_params.append((name, ann))
        elif kind == "buffer":
            buffer_params.append((name, ann))

    return tuple(component_params), tuple(resource_params), tuple(buffer_params)


def _normalize_external_bindings(bindings):
    allowed = {"buffers", "grids", "resources", "archetypes", "meta"}
    unknown = set(bindings) - allowed
    if unknown:
        unknown_display = ", ".join(sorted(unknown))
        raise ValueError(f"Unsupported external binding groups: {unknown_display}")

    normalized = {
        "buffers": dict(bindings.get("buffers", {})),
        "grids": dict(bindings.get("grids", {})),
        "resources": dict(bindings.get("resources", {})),
        "archetypes": dict(bindings.get("archetypes", {})),
        "meta": dict(bindings.get("meta", {})),
    }
    return normalized


def _validate_device_signature(fn, meta, component_params, buffer_params):
    if meta.device_domain == ENTITY_ROWS and not component_params:
        raise ValueError(f"Device entity-row system '{fn.__name__}' must declare at least one component parameter")
    if meta.device_domain in {BUFFER_LENGTH, SCALAR} and component_params:
        raise ValueError(
            f"Device system '{fn.__name__}' with domain '{meta.device_domain}' cannot declare component params"
        )
    if meta.device_domain == BUFFER_LENGTH:
        param_names = {name for name, _ann in buffer_params}
        if meta.device_extent not in param_names:
            raise ValueError(
                f"Device system '{fn.__name__}' extent '{meta.device_extent}' must name a buffer parameter"
            )


class AccessAnalyzer(ast.NodeVisitor):
    def __init__(self, component_param_map, resource_param_map):
        self.component_param_map = component_param_map
        self.resource_param_map = resource_param_map
        self.reads = set()
        self.writes = set()

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self._mark_write_target(target)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self._mark_read_from_expr(node.target)
        self._mark_write_target(node.target)

    def visit_Attribute(self, node):
        self._mark_read_from_expr(node)
        self.generic_visit(node)

    def _mark_write_target(self, node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.component_param_map:
                self.writes.add(self.component_param_map[base])
                return
        self.visit(node)

    def _mark_read_from_expr(self, node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.component_param_map:
                self.reads.add(self.component_param_map[base])
            elif base in self.resource_param_map:
                self.reads.add(self.resource_param_map[base])


def _resolve_query(meta, component_params):
    if meta.query is not None:
        return meta.query
    if not component_params:
        return None
    # For the common ECS case, "all annotated components" is the least surprising default query.
    return All(tuple(comp for _name, comp in component_params))


def _validate_declared_access(name, label, declared, inferred):
    if not declared:
        return tuple(sorted(inferred, key=lambda t: t.__name__))

    declared_set = set(declared)
    inferred_set = set(inferred)
    if declared_set != inferred_set:
        declared_names = ", ".join(sorted(t.__name__ for t in declared_set))
        inferred_names = ", ".join(sorted(t.__name__ for t in inferred_set))
        raise ValueError(
            f"System '{name}' declares {label}=({declared_names}) but uses ({inferred_names})"
        )
    return tuple(sorted(declared_set, key=lambda t: t.__name__))


def _infer_access(fn_name, body_ast, component_params, resource_params, declared_reads, declared_writes):
    component_param_map = {name: comp for name, comp in component_params}
    resource_param_map = {name: res for name, res in resource_params}
    # This keeps `reads`/`writes` meaningful by deriving them from the Python AST
    # when users omit them, and validating them when they are provided explicitly.
    analyzer = AccessAnalyzer(component_param_map, resource_param_map)
    for stmt in body_ast:
        analyzer.visit(stmt)

    reads = _validate_declared_access(fn_name, "reads", declared_reads, analyzer.reads)
    writes = _validate_declared_access(fn_name, "writes", declared_writes, analyzer.writes)
    return reads, writes


def build_system_ir(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    mod = ast.parse(src)
    fdef = next(n for n in mod.body if isinstance(n, ast.FunctionDef))
    meta = fn.__strata_meta__

    component_params, resource_params, buffer_params = _infer_params(fn)
    query = _resolve_query(meta, component_params)

    entity_row_device = meta.operator == DEVICE and meta.device_domain == ENTITY_ROWS
    if meta.operator in (MAP_ENTITIES, entity_row_device) and query is None:
        raise ValueError(f"Entity-row system '{fn.__name__}' must query at least one component")

    if meta.operator == MAP_ENTITIES or entity_row_device:
        if entity_row_device:
            _validate_device_signature(fn, meta, component_params, buffer_params)
        reads, writes = _infer_access(
            fn.__name__,
            fdef.body,
            component_params,
            resource_params,
            meta.reads,
            meta.writes,
        )
    elif meta.operator == DEVICE:
        _validate_device_signature(fn, meta, component_params, buffer_params)
        reads = tuple(sorted(meta.reads, key=lambda t: t.__name__))
        writes = tuple(sorted(meta.writes, key=lambda t: t.__name__))
    elif meta.operator == EXTERNAL:
        reads = tuple(sorted(meta.reads, key=lambda t: t.__name__))
        writes = tuple(sorted(meta.writes, key=lambda t: t.__name__))
    else:
        raise ValueError(f"Unsupported operator for system '{fn.__name__}': {meta.operator}")

    return SystemIR(
        name=fn.__name__,
        group=meta.group,
        operator=meta.operator,
        query=query,
        reads=reads,
        writes=writes,
        body_ast=fdef.body,
        component_params=component_params,
        resource_params=resource_params,
        buffer_params=buffer_params,
        device_domain=meta.device_domain,
        device_extent=meta.device_extent,
        external_name=meta.external_name,
        external_bindings=_normalize_external_bindings(meta.external_bindings or {}),
        fn=fn,
    )
