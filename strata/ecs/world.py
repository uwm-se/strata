from __future__ import annotations

import numpy as np

from ..core.compaction import CompactionPolicy
from .archetype import Archetype, ArchetypeTable
from .entity_index import EntityIndex
from .component import ComponentSchema
from .paging import PagingConfig


class World:
    def __init__(self):
        self.component_schemas = {}
        self.resource_types = set()
        self.resources = {}
        self.archetypes = {}
        self.archetype_ids = {}
        self.next_archetype_id = 0
        self.entity_index = EntityIndex()
        # Dense fields such as pheromone maps or reaction-diffusion textures live here.
        self.grids = {}
        # Named GPU buffers are the non-ECS companion data mode for dense or global arrays.
        self.buffers_cpu = {}
        self.buffers_gpu = {}
        # Compatibility aliases for older demos.
        self.custom_cpu = self.buffers_cpu
        self.custom_gpu = self.buffers_gpu
        self.structure_version = 0
        # Bumped when device pointers are replaced. Kernel launch caches rebuild.
        self.device_bind_generation = 0
        self.gpu_structural_mode = False
        self.gpu_structural_allocation = "atomic"
        self.gpu_structural_command_capacity = 0
        self.gpu_entity_capacity = 0
        self.gpu_structural_state = {}
        self.gpu_direct_spawn = False
        self.paging_config = PagingConfig()
        self.paging = None
        self.compaction = CompactionPolicy()
        self.sim_step = 0
        # Handwritten-equivalence structural path (opt-in; compare demos only).
        self.defer_structural_until_step_end = False
        self.structural_spawn_budget_signature = None
        self.gpu_structural_indexed_commands = False
        self.gpu_structural_row_scoped_commands = False
        self.gpu_structural_split_apply_by_stage = False
        self.gpu_structural_split_apply_fixed_stages = ("emit",)
        self.gpu_structural_row_scoped_growable_max = 65536
        self.gpu_structural_row_slot_bases = {}
        self.gpu_structural_global_cmd_base = 0
        self.gpu_structural_emitter_capacity = 0
        self.gpu_structural_emitter_archetype_id = None
        self.gpu_storage_grow_enabled = False
        self.gpu_storage_growth_factor = 2.0
        self.gpu_storage_max_capacity = None
        self.gpu_storage_check_fixed_capacity = True
        # Tables above this declared size stay fixed-capacity unless growth_enabled=True is set.
        self.implicit_grow_max_initial_rows = 1 << 20
        self.cuda_dialect = "c"

    def configure_cuda(self, *, dialect: str = "c"):
        """Select generated device source dialect: ``'c'`` (CUDA C, default) or ``'cpp'`` (CUDA C++)."""
        normalized = str(dialect).strip().lower()
        if normalized not in {"c", "cpp", "c++"}:
            raise ValueError("cuda dialect must be 'c' or 'cpp'")
        self.cuda_dialect = "c" if normalized == "c" else "cpp"
        return self

    def configure_gpu_storage(self, *, grow_enabled=True, growth_factor=2.0, max_capacity=None, check_fixed_capacity=True):
        """Configure archetype growth policy (on by default for GPU ECS; set grow_enabled=False to opt out)."""
        self.gpu_storage_grow_enabled = bool(grow_enabled)
        self.gpu_storage_growth_factor = float(growth_factor)
        self.gpu_storage_max_capacity = int(max_capacity) if max_capacity is not None else None
        self.gpu_storage_check_fixed_capacity = bool(check_fixed_capacity)
        return self

    def configure_gpu_structural_allocation(self, mode="atomic"):
        normalized = str(mode).strip().lower()
        if normalized not in {"atomic", "prefix", "block", "warp"}:
            raise ValueError("GPU structural allocation mode must be 'atomic', 'prefix', 'block', or 'warp'")
        self.gpu_structural_allocation = normalized
        return self

    def configure_gpu_structural_row_scoped_commands(
        self,
        *,
        enabled=True,
        split_apply_by_stage=True,
        growable_max_capacity=65536,
    ):
        """Row-indexed command slots for fixed tables and growable tables up to growable_max_capacity."""
        self.gpu_structural_row_scoped_commands = bool(enabled)
        self.gpu_structural_split_apply_by_stage = bool(split_apply_by_stage) and bool(enabled)
        self.gpu_structural_row_scoped_growable_max = int(growable_max_capacity)
        self._refresh_gpu_structural_row_slot_layout()
        return self

    def configure_gpu_structural_split_apply_stages(self, *, fixed_stages=("emit",)):
        """Stage names whose structural apply scans only the row-scoped prefix (e.g. emit)."""
        self.gpu_structural_split_apply_fixed_stages = tuple(str(name) for name in fixed_stages)
        return self

    def _refresh_gpu_structural_row_slot_layout(self):
        from ..backends.cupy_backend.structural import rebuild_gpu_structural_row_slot_layout

        rebuild_gpu_structural_row_slot_layout(self)

    def configure_handwritten_structural_equivalence(
        self,
        *,
        spawn_budget_signature,
        emitter_capacity,
        emitter_archetype_id,
    ):
        """Match handwritten emit -> simulate -> spawn ordering and spawn budget semantics."""
        self.defer_structural_until_step_end = True
        self.structural_spawn_budget_signature = spawn_budget_signature
        self.gpu_structural_indexed_commands = True
        self.gpu_structural_emitter_capacity = int(emitter_capacity)
        self.gpu_structural_emitter_archetype_id = emitter_archetype_id

    def configure_paging(
        self,
        *,
        enabled=True,
        automatic=True,
        device_budget_bytes=None,
        resident_frames=None,
        pin_host=True,
        headroom_bytes=8 * 1024 * 1024,
        chunk_rows=262144,
    ):
        self.paging_config = PagingConfig(
            enabled=enabled,
            automatic=automatic,
            device_budget_bytes=device_budget_bytes,
            resident_frames=resident_frames,
            pin_host=pin_host,
            headroom_bytes=headroom_bytes,
            chunk_rows=chunk_rows,
        )
        return self.paging_config

    def configure_compaction(
        self,
        *,
        every_n_steps=10,
        min_fill_ratio=0.0,
        compact_if_holes=False,
        shrink_enabled=True,
        shrink_max_fill_ratio=0.5,
        shrink_headroom_factor=2.0,
        shrink_min_rows=8,
    ):
        self.compaction = CompactionPolicy(
            every_n_steps=every_n_steps,
            min_fill_ratio=min_fill_ratio,
            compact_if_holes=bool(compact_if_holes),
            shrink_enabled=shrink_enabled,
            shrink_max_fill_ratio=shrink_max_fill_ratio,
            shrink_headroom_factor=shrink_headroom_factor,
            shrink_min_rows=shrink_min_rows,
        )
        return self.compaction

    def query(self, query_spec):
        from ..backends.cupy_backend.external_registry import _match_archetypes

        return [arch.as_table() for arch in _match_archetypes(self, query_spec)]

    def map_archetypes(self, query_spec, fn):
        for table in self.query(query_spec):
            fn(table)

    def archetype_table(self, component_types) -> ArchetypeTable:
        sig = tuple(sorted(component_types, key=lambda c: c.__name__))
        arch = self.archetypes.get(sig)
        if arch is None:
            raise ValueError(f"Unknown archetype signature: {sig}")
        return arch.as_table()

    def register_component(self, comp_cls):
        self.component_schemas[comp_cls] = ComponentSchema(comp_cls)

    def register_resource_type(self, res_cls):
        self.resource_types.add(res_cls)

    def set_resource(self, res):
        self.register_resource_type(type(res))
        self.resources[type(res)] = res

    def get_resource(self, res_type):
        return self.resources[res_type]

    def create_grid(self, name, shape, dtype, fill=0.0, double_buffer=False):
        cpu = np.full(shape, fill, dtype=dtype.np_dtype)
        grid = {"shape": shape, "dtype": dtype, "cpu": cpu, "gpu": None, "double_buffer": double_buffer}
        if double_buffer:
            grid["cpu_b"] = np.copy(cpu)
            grid["gpu_b"] = None
        self.grids[name] = grid
        return grid

    def create_buffer(self, name, arr: np.ndarray):
        # Use buffers for arrays that are not naturally modeled as ECS components,
        # such as path tables, traffic lanes, or scalar parameter blocks.
        self.buffers_cpu[name] = arr
        return arr

    def create_custom_array(self, name, arr: np.ndarray):
        return self.create_buffer(name, arr)

    def create_archetype(self, component_types):
        return self._create_archetype(component_types, capacity=None)

    def declare_archetype(
        self,
        component_types,
        *,
        capacity,
        max_capacity=None,
        growth_enabled=None,
        growth_factor=None,
    ):
        if capacity <= 0:
            raise ValueError("Archetype capacity must be positive")
        arch = self._create_archetype(component_types, capacity=int(capacity))
        if max_capacity is not None:
            arch.max_capacity = int(max_capacity)
        if growth_enabled is not None:
            arch.growth_enabled = bool(growth_enabled)
        elif int(capacity) <= int(self.implicit_grow_max_initial_rows):
            arch.growth_enabled = True
        else:
            arch.growth_enabled = False
        if growth_factor is not None:
            arch.growth_factor = float(growth_factor)
        return arch

    def enable_gpu_archetype_mutation(self, *, entity_capacity, command_capacity=None, allocation="atomic"):
        if entity_capacity <= 0:
            raise ValueError("entity_capacity must be positive")
        self.gpu_structural_mode = True
        self.configure_gpu_structural_allocation(allocation)
        self.configure_gpu_structural_row_scoped_commands(enabled=True, split_apply_by_stage=True)
        self.gpu_storage_grow_enabled = True
        self.gpu_entity_capacity = int(entity_capacity)
        requested_cmd_cap = int(command_capacity or entity_capacity)
        self.gpu_structural_command_capacity = requested_cmd_cap
        self._ensure_gpu_structural_command_capacity(requested_cmd_cap)
        self.entity_index = EntityIndex(initial_capacity=self.gpu_entity_capacity)

    def _ensure_gpu_structural_command_capacity(self, requested_dynamic_capacity: int) -> None:
        dynamic_floor = max(4096, int(requested_dynamic_capacity))
        total_floor = int(self.gpu_structural_global_cmd_base) + dynamic_floor
        if int(self.gpu_structural_command_capacity) < total_floor:
            self.gpu_structural_command_capacity = total_floor

    def _create_archetype(self, component_types, capacity):
        sig = tuple(sorted(component_types, key=lambda c: c.__name__))
        if sig in self.archetypes:
            existing = self.archetypes[sig]
            existing.world = self
            if capacity is not None and existing.capacity is None:
                existing.capacity = int(capacity)
                existing.fixed_capacity = True
                existing.entity_ids_cpu = np.full((existing.capacity,), -1, dtype=np.int32)
                for comp in sig:
                    schema = self.component_schemas[comp]
                    for fname, ftype in schema.fields:
                        key = f"{comp.__name__}.{fname}"
                        existing.columns_cpu[key] = np.zeros((existing.capacity,), dtype=ftype.np_dtype)
            return self.archetypes[sig]
        arch = Archetype(self.next_archetype_id, sig, capacity=capacity, world=self)
        self.next_archetype_id += 1
        for comp in sig:
            schema = self.component_schemas[comp]
            for fname, ftype in schema.fields:
                if arch.fixed_capacity:
                    arch.columns_cpu[f"{comp.__name__}.{fname}"] = np.zeros((arch.capacity,), dtype=ftype.np_dtype)
                else:
                    arch.columns_cpu[f"{comp.__name__}.{fname}"] = np.empty((0,), dtype=ftype.np_dtype)
        self.archetypes[sig] = arch
        self.archetype_ids[arch.id] = arch
        return arch

    def _bump_structure_version(self):
        self.structure_version += 1

    def _require_registered_component(self, comp_cls):
        if comp_cls not in self.component_schemas:
            raise ValueError(f"Component type is not registered: {comp_cls.__name__}")

    def _require_alive_entity(self, eid: int):
        if not self.entity_index.is_alive(eid):
            raise ValueError(f"Entity {eid} is not alive")

    def _entity_location(self, eid: int):
        self._require_alive_entity(eid)
        archetype_id, row = self.entity_index.get_location(eid)
        return self.archetype_ids[archetype_id], row

    def _materialize_components(self, arch, row):
        components = {}
        for comp_type in arch.component_types:
            schema = self.component_schemas[comp_type]
            kwargs = {}
            for fname, _ftype in schema.fields:
                kwargs[fname] = arch.columns_cpu[f"{comp_type.__name__}.{fname}"][row]
            components[comp_type] = comp_type(**kwargs)
        return components

    def _append_entity_to_archetype(self, arch, eid: int, components):
        row = arch.size
        if arch.fixed_capacity and row >= arch.capacity:
            raise ValueError(f"Archetype {arch.signature} is full")
        arch.size += 1
        if arch.fixed_capacity:
            arch.entity_ids_cpu[row] = eid
        else:
            arch.entity_ids_cpu = np.append(arch.entity_ids_cpu, eid)
        for comp_type in arch.component_types:
            schema = self.component_schemas[comp_type]
            instance = components[comp_type]
            for fname, _ftype in schema.fields:
                key = f"{comp_type.__name__}.{fname}"
                if arch.fixed_capacity:
                    arch.columns_cpu[key][row] = getattr(instance, fname)
                else:
                    arch.columns_cpu[key] = np.append(arch.columns_cpu[key], getattr(instance, fname))
        self.entity_index.set_location(eid, arch.id, row)
        return row

    def _remove_row(self, arch, row: int):
        last_row = arch.size - 1
        removed_eid = int(arch.entity_ids_cpu[row])
        if row != last_row:
            moved_eid = int(arch.entity_ids_cpu[last_row])
            arch.entity_ids_cpu[row] = moved_eid
            for key, col in arch.columns_cpu.items():
                col[row] = col[last_row]
            self.entity_index.set_location(moved_eid, arch.id, row)

        if arch.fixed_capacity:
            arch.entity_ids_cpu[last_row] = -1
            for key, col in arch.columns_cpu.items():
                col[last_row] = 0
        else:
            arch.entity_ids_cpu = arch.entity_ids_cpu[:-1]
            for key, col in arch.columns_cpu.items():
                arch.columns_cpu[key] = col[:-1]
        arch.size -= 1
        return removed_eid

    def _move_entity(self, eid: int, next_components):
        src_arch, src_row = self._entity_location(eid)
        dst_arch = self.create_archetype(tuple(next_components.keys()))
        self._remove_row(src_arch, src_row)
        self._append_entity_to_archetype(dst_arch, eid, next_components)
        self._bump_structure_version()

    def spawn(self, *component_instances):
        comp_types = tuple(type(c) for c in component_instances)
        for comp_type in comp_types:
            self._require_registered_component(comp_type)
        arch = self.create_archetype(comp_types)
        eid = self.entity_index.alloc()
        self._append_entity_to_archetype(arch, eid, {type(comp): comp for comp in component_instances})
        self._bump_structure_version()
        return eid

    def spawn_many(self, component_batches):
        for batch in component_batches:
            self.spawn(*batch)

    def destroy_entity(self, eid: int):
        arch, row = self._entity_location(eid)
        self._remove_row(arch, row)
        self.entity_index.release(eid)
        self._bump_structure_version()

    def destroy(self, eid: int):
        self.destroy_entity(eid)

    def add_component(self, eid: int, *component_instances):
        if not component_instances:
            return

        current_arch, row = self._entity_location(eid)
        next_components = self._materialize_components(current_arch, row)
        for comp in component_instances:
            comp_type = type(comp)
            self._require_registered_component(comp_type)
            if comp_type in next_components:
                raise ValueError(f"Entity {eid} already has component {comp_type.__name__}")
            next_components[comp_type] = comp

        self._move_entity(eid, next_components)

    def remove_component(self, eid: int, *component_types):
        if not component_types:
            return

        current_arch, row = self._entity_location(eid)
        next_components = self._materialize_components(current_arch, row)
        for comp_type in component_types:
            if comp_type not in next_components:
                raise ValueError(f"Entity {eid} does not have component {comp_type.__name__}")
            del next_components[comp_type]

        self._move_entity(eid, next_components)
