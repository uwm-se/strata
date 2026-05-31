from dataclasses import dataclass, dataclass as dc
from typing import Any, Callable, Optional


# `map_entities` uses the same codegen as `device` + `entity_rows`.
MAP_ENTITIES = "map_entities"
# `device` is the default: lowers a constrained Python subset to a GPU kernel.
DEVICE = "device"
# `external` is an explicit backend escape hatch for demos/operators we have not lowered from Python yet.
EXTERNAL = "external"
ENTITY_ROWS = "entity_rows"
BUFFER_LENGTH = "buffer_length"
SCALAR = "scalar"
VALID_DEVICE_DOMAINS = {ENTITY_ROWS, BUFFER_LENGTH, SCALAR}
VALID_OPERATORS = {MAP_ENTITIES, DEVICE, EXTERNAL}



def component(cls):
    cls = dc(cls)
    cls.__strata_kind__ = "component"
    return cls



def resource(cls):
    cls = dc(cls)
    cls.__strata_kind__ = "resource"
    return cls


@dataclass
class SystemMeta:
    group: str
    query: Any = None
    reads: tuple = ()
    writes: tuple = ()
    operator: str = DEVICE
    device_domain: Optional[str] = None
    device_extent: Optional[str] = None
    external_name: Optional[str] = None
    external_bindings: dict = None



def _normalize_operator(operator, mode, external, kernel_name):
    # Keep the old `mode`/`kernel_name` surface working while the demos migrate to
    # the explicit `operator`/`external` vocabulary.
    if operator is None:
        operator = DEVICE

    if mode is not None:
        if mode == "map":
            operator = MAP_ENTITIES
        elif mode == "custom":
            operator = EXTERNAL
        else:
            raise ValueError(f"Unsupported system mode: {mode}")

    if kernel_name is not None:
        external = kernel_name

    if operator not in VALID_OPERATORS:
        raise ValueError(f"Unsupported system operator: {operator}")

    if operator == EXTERNAL and not external:
        raise ValueError("External systems must declare an external kernel name")

    if operator != EXTERNAL and external is not None:
        raise ValueError("Only external systems can declare an external kernel name")

    return operator, external


def _normalize_device_domain(operator, domain, extent):
    if operator != DEVICE:
        if domain is not None or extent is not None:
            raise ValueError("Only device systems can declare `domain` or `extent`")
        return None, None

    if domain is None:
        domain = BUFFER_LENGTH if extent is not None else ENTITY_ROWS
    if domain not in VALID_DEVICE_DOMAINS:
        raise ValueError(f"Unsupported device domain: {domain}")
    if domain == BUFFER_LENGTH and not extent:
        raise ValueError("Buffer-length device systems must declare an `extent` buffer parameter")
    if domain != BUFFER_LENGTH and extent is not None:
        raise ValueError("Only buffer-length device systems can declare `extent`")
    return domain, extent


def system(*, group: Optional[str] = None, stage: Optional[str] = None,
           query=None, reads=(), writes=(), operator=None, external=None,
           mode=None, kernel_name=None, fuse=None, topology=None, bindings=None,
           domain=None, extent=None):
    def wrap(fn: Callable):
        # `fuse` and `topology` are accepted only for backwards compatibility. The
        # active planner uses `operator`, `query`, `reads`, and `writes`.
        if group is None:
            group_name = stage
        elif stage is None or stage == group:
            group_name = group
        else:
            raise ValueError("System declarations may use either `group` or `stage`, but not conflicting values")
        if group_name is None:
            raise ValueError("System declarations must provide `group=`")
        normalized_operator, normalized_external = _normalize_operator(
            operator=operator,
            mode=mode,
            external=external,
            kernel_name=kernel_name,
        )
        normalized_domain, normalized_extent = _normalize_device_domain(
            normalized_operator,
            domain,
            extent,
        )

        fn.__strata_kind__ = "system"
        fn.__strata_meta__ = SystemMeta(
            group=group_name,
            query=query,
            reads=tuple(reads),
            writes=tuple(writes),
            operator=normalized_operator,
            device_domain=normalized_domain,
            device_extent=normalized_extent,
            external_name=normalized_external,
            external_bindings=dict(bindings or {}),
        )
        return fn
    return wrap
