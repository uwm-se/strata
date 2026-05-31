from __future__ import annotations

from ...frontend.query import Exact


_EXTERNAL_COMPILERS = {}


def register_external(name, compiler):
    _EXTERNAL_COMPILERS[name] = compiler


def unregister_external(name):
    _EXTERNAL_COMPILERS.pop(name, None)


def get_external(name):
    return _EXTERNAL_COMPILERS.get(name)


def clear_external_registry():
    _EXTERNAL_COMPILERS.clear()


def _match_archetypes(world, query):
    if query is None:
        return []
    needed = tuple(query.comps)
    if isinstance(query, Exact):
        return [arch for arch in world.archetypes.values() if tuple(arch.component_types) == tuple(sorted(needed, key=lambda c: c.__name__))]
    needed_set = set(needed)
    return [
        arch
        for arch in world.archetypes.values()
        if all(component in set(arch.component_types) for component in needed_set)
    ]


def resolve_external_bindings(system_ir, world):
    bindings = {
        "buffers": {},
        "grids": {},
        "resources": {},
        "archetypes": {},
        "meta": dict(system_ir.external_bindings.get("meta", {})),
        "query_archetypes": _match_archetypes(world, system_ir.query),
    }

    for slot, name in system_ir.external_bindings.get("buffers", {}).items():
        if name not in world.buffers_cpu:
            raise ValueError(f"Missing buffer binding '{name}' for system '{system_ir.name}'")
        bindings["buffers"][slot] = {
            "name": name,
            "cpu": world.buffers_cpu[name],
        }

    for slot, name in system_ir.external_bindings.get("grids", {}).items():
        if name not in world.grids:
            raise ValueError(f"Missing grid binding '{name}' for system '{system_ir.name}'")
        bindings["grids"][slot] = world.grids[name]

    for slot, resource_type in system_ir.external_bindings.get("resources", {}).items():
        if resource_type not in world.resources:
            raise ValueError(
                f"Missing resource binding '{resource_type.__name__}' for system '{system_ir.name}'"
            )
        bindings["resources"][slot] = world.resources[resource_type]

    for slot, query in system_ir.external_bindings.get("archetypes", {}).items():
        bindings["archetypes"][slot] = _match_archetypes(world, query)

    return bindings
