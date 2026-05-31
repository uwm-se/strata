from dataclasses import dataclass


@dataclass
class SystemIR:
    name: str
    group: str
    operator: str
    query: object
    reads: tuple
    writes: tuple
    body_ast: list
    component_params: tuple
    resource_params: tuple
    buffer_params: tuple
    device_domain: object
    device_extent: object
    external_name: object
    external_bindings: dict
    fn: object
