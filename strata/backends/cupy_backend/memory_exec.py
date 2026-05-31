from __future__ import annotations



import time

from typing import Optional



from .. import gpu_ops

from ...ir.memory_nodes import ArchetypeRef, ColumnRef, MemOpIR, MemOpKind, StageMemoryPlanIR





def _resolve_archetype_ids(mem_op: MemOpIR) -> list[int]:

    if mem_op.archetypes:

        return [int(ref.archetype_id) for ref in mem_op.archetypes]

    seen = set()

    ids = []

    for ref in mem_op.columns:

        if ref.archetype_id in seen:

            continue

        seen.add(ref.archetype_id)

        ids.append(int(ref.archetype_id))

    return ids





def compile_mem_op(mem_op: MemOpIR, *, profile: Optional[dict] = None):

    if mem_op.kind == MemOpKind.PREFETCH:



        def op(world_):

            paging = world_.paging

            archetype_ids = _resolve_archetype_ids(mem_op)

            if paging is None:

                for arch in world_.archetypes.values():

                    if int(arch.id) not in archetype_ids:

                        continue

                    for key in arch.columns_cpu:

                        if key not in arch.columns_gpu:

                            arch.columns_gpu[key] = gpu_ops.asarray(arch.columns_cpu[key])

                return



            transferred = paging.prefetch_archetypes(archetype_ids, step=world_.sim_step)

            if not transferred:

                return

            if profile is not None:

                t0 = time.perf_counter()

                paging.copy_stream.synchronize()

                profile["paging_prefetch_s"] = profile.get("paging_prefetch_s", 0.0) + (

                    time.perf_counter() - t0

                )

            else:

                paging.copy_stream.synchronize()



        return op



    if mem_op.kind == MemOpKind.EVICT_COLD:

        exclude_ids = {int(aid) for aid in _resolve_archetype_ids(mem_op)}



        def op(world_):

            paging = world_.paging

            if paging is None or paging.automatic:

                return

            paging._maybe_evict_tracked_budget(exclude=exclude_ids, stream=paging.copy_stream)

            paging.copy_stream.synchronize()



        return op



    if mem_op.kind == MemOpKind.PIN_ALL:



        def op(world_):

            paging = world_.paging

            if paging is None:

                return

            paging.ensure_world_archetypes_resident(step=world_.sim_step)



        return op



    if mem_op.kind == MemOpKind.SYNC_STREAM:



        def op(world_):

            paging = world_.paging

            if paging is not None:

                paging.copy_stream.synchronize()

            else:

                gpu_ops.device_synchronize()



        return op



    raise ValueError(f"Unsupported memory IR op: {mem_op.kind}")





def compile_stage_memory_ops(stage_plan: StageMemoryPlanIR, *, profile: Optional[dict] = None):

    return {

        "ir": stage_plan,

        "mem_ops_before": [compile_mem_op(op, profile=profile) for op in stage_plan.mem_ops_before],

        "mem_ops_after": [compile_mem_op(op, profile=profile) for op in stage_plan.mem_ops_after],

        "mem_ops_before_structural": [

            compile_mem_op(op, profile=profile) for op in stage_plan.mem_ops_before_structural

        ],

    }

