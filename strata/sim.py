from __future__ import annotations

from .ecs.world import World
from .frontend.schedule import Schedule
from .ir.builder import build_system_ir


class Simulation:
    def __init__(self, name: str):
        self.name = name
        self.world_obj = World()
        self.schedule = Schedule()
        self.systems = []

    def register(self, *types_):
        for t in types_:
            kind = getattr(t, "__strata_kind__", None)
            if kind == "component":
                self.world_obj.register_component(t)
            elif kind == "resource":
                self.world_obj.register_resource_type(t)
            else:
                raise ValueError(f"Unsupported type registration: {t}")

    def add_system(self, fn):
        self.systems.append(fn)
        self.schedule.add_system(fn)

    def world(self):
        return self.world_obj

    def declare_archetype(self, component_types, *, capacity):
        return self.world_obj.declare_archetype(component_types, capacity=capacity)

    def enable_gpu_archetype_mutation(self, *, entity_capacity, command_capacity=None):
        self.world_obj.enable_gpu_archetype_mutation(
            entity_capacity=entity_capacity,
            command_capacity=command_capacity,
        )

    def configure_paging(self, **kwargs):
        return self.world_obj.configure_paging(**kwargs)

    def configure_gpu_storage(self, **kwargs):
        return self.world_obj.configure_gpu_storage(**kwargs)

    def configure_compaction(self, **kwargs):
        return self.world_obj.configure_compaction(**kwargs)

    def compile(self, backend="cupy", *, jit_backend=None):
        normalized = backend.strip().lower()
        if normalized not in {"cupy", "cuda"}:
            raise ValueError("Supported backends: 'cupy', 'cuda'")
        from .backends import gpu_ops
        from .backends.cupy_backend.planner import compile_plan
        from .backends.cupy_backend.runtime import CuPyExecutable

        gpu_ops.set_backend(normalized)
        if normalized == "cupy":
            from .backends.cupy_backend.strata_jit import configure_jit_backend

            configure_jit_backend(jit_backend, reset_cache=True)
        system_irs = [build_system_ir(fn) for fn in self.systems]
        plan = compile_plan(self, system_irs)
        return CuPyExecutable(self, self.world_obj, system_irs, plan)
