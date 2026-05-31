from __future__ import annotations



import ast

from typing import Iterable, Optional, Set, Tuple



from ..frontend.query import Exact

from .memory_nodes import ArchetypeRef, ColumnRef, MemOpIR, MemOpKind, MemoryPlanIR, StageMemoryPlanIR

from .nodes import SystemIR



_STRUCTURAL_CALLS = frozenset({"spawn_entity", "destroy_entity", "add_component", "remove_component"})





def _match_archetypes(world, query):

    if query is None:

        return []

    needed = tuple(query.comps)

    if isinstance(query, Exact):

        return [

            arch

            for arch in world.archetypes.values()

            if tuple(arch.component_types) == tuple(sorted(needed, key=lambda c: c.__name__))

        ]

    needed_set = set(needed)

    return [

        arch

        for arch in world.archetypes.values()

        if all(component in set(arch.component_types) for component in needed_set)

    ]





def _archetype_table_bytes(world, arch) -> int:

    total = 0

    for key in arch.columns_cpu:

        arr = arch.columns_cpu[key]

        total += int(arr.nbytes)

    if arch.entity_ids_cpu is not None:

        total += int(arch.entity_ids_cpu.nbytes)

    return total





def _components_for_system(system_ir: SystemIR) -> Optional[Set[type]]:

    if system_ir.reads or system_ir.writes:

        return set(system_ir.reads) | set(system_ir.writes)

    return None





def _archetypes_for_system(world, system_ir: SystemIR) -> Tuple[ArchetypeRef, ...]:

    component_filter = _components_for_system(system_ir)

    refs = []

    seen = set()

    for arch in _match_archetypes(world, system_ir.query):

        if component_filter is not None:

            if not any(comp in component_filter for comp in arch.component_types):

                continue

        if arch.id in seen:

            continue

        seen.add(arch.id)

        refs.append(ArchetypeRef(int(arch.id)))

    return tuple(refs)





def _system_uses_structural(system_ir: SystemIR) -> bool:

    for node in ast.walk(ast.Module(body=list(system_ir.body_ast), type_ignores=[])):

        if not isinstance(node, ast.Call):

            continue

        func = node.func

        name = None

        if isinstance(func, ast.Name):

            name = func.id

        elif isinstance(func, ast.Attribute):

            name = func.attr

        if name in _STRUCTURAL_CALLS:

            return True

    return False





def _union_archetypes(*groups: Iterable[ArchetypeRef]) -> Tuple[ArchetypeRef, ...]:

    seen = set()

    out = []

    for group in groups:

        for ref in group:

            if ref.archetype_id in seen:

                continue

            seen.add(ref.archetype_id)

            out.append(ref)

    return tuple(out)





def _estimate_bytes(world, archetypes: Tuple[ArchetypeRef, ...]) -> int:

    total = 0

    for ref in archetypes:

        arch = world.archetype_ids.get(ref.archetype_id)

        if arch is None:

            continue

        total += _archetype_table_bytes(world, arch)

    return total





def _build_mem_ops(

    prefetch: Tuple[ArchetypeRef, ...],

    *,

    budget: Optional[int],

    active_paging: bool,

) -> Tuple[Tuple[MemOpIR, ...], Tuple[MemOpIR, ...], Tuple[MemOpIR, ...]]:

    if not active_paging:

        return (), (), ()



    before = []

    if prefetch:

        before.append(

            MemOpIR(

                kind=MemOpKind.PREFETCH,

                archetypes=prefetch,

                reason="stage_working_set",

            )

        )



    after = []

    if budget is not None and prefetch:

        after.append(

            MemOpIR(

                kind=MemOpKind.EVICT_COLD,

                archetypes=prefetch,

                reason="lru_trim_after_stage",

            )

        )



    return tuple(before), tuple(after), ()





def build_stage_memory_plan(

    stage_name: str,

    execution_domain: str,

    stage_systems: Tuple[SystemIR, ...],

    world,

) -> StageMemoryPlanIR:

    paging = world.paging_config

    budget = paging.resolved_budget() if paging.enabled else None



    # Implicit automatic paging: demand-driven at kernel launch; no scheduled mem ops.

    if paging.enabled and paging.automatic:

        return StageMemoryPlanIR(

            stage_name=stage_name,

            execution_domain=execution_domain,

            prefetch=(),

            evict_after=(),

            pin_all_before_structural=False,

            budget_bytes=None,

            estimated_working_set_bytes=0,

            mem_ops_before=(),

            mem_ops_after=(),

            mem_ops_before_structural=(),

        )



    active_paging = bool(paging.enabled and budget is not None and execution_domain == "device")

    prefetch_groups = [_archetypes_for_system(world, sys_ir) for sys_ir in stage_systems]

    prefetch = _union_archetypes(*prefetch_groups) if active_paging else ()

    estimated = _estimate_bytes(world, prefetch)



    mem_before, mem_after, mem_before_sync = _build_mem_ops(

        prefetch,

        budget=budget,

        active_paging=active_paging,

    )



    return StageMemoryPlanIR(

        stage_name=stage_name,

        execution_domain=execution_domain,

        prefetch=prefetch,

        evict_after=(),

        pin_all_before_structural=False,

        budget_bytes=budget,

        estimated_working_set_bytes=estimated,

        mem_ops_before=mem_before,

        mem_ops_after=mem_after if execution_domain == "device" else (),

        mem_ops_before_structural=mem_before_sync,

    )





def build_memory_plan(

    world,

    system_irs: Tuple[SystemIR, ...],

    stage_specs: Tuple[dict, ...],

) -> MemoryPlanIR:

    systems_by_group = {}

    for system_ir in system_irs:

        systems_by_group.setdefault(system_ir.group, []).append(system_ir)



    stage_plans = []

    for spec in stage_specs:

        group = spec["name"]

        domain = spec["execution_domain"]

        group_systems = tuple(systems_by_group.get(group, []))

        stage_plans.append(build_stage_memory_plan(group, domain, group_systems, world))



    return MemoryPlanIR(stages=tuple(stage_plans))





def stage_memory_plan_for(world, system_irs: Tuple[SystemIR, ...], stage: dict) -> StageMemoryPlanIR:

    group = stage["name"]

    systems = tuple(ir for ir in system_irs if ir.group == group)

    return build_stage_memory_plan(group, stage["execution_domain"], systems, world)

