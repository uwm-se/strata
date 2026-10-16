import ctypes

import os

import time



from .. import gpu_ops

from .memory import configure_default_pools

from .structural import (
    clear_step_structural_state,
    emit_structural_apply_op,
    read_structural_pending,
    structural_apply_scan_ranges,
    uses_row_scoped_command_buffer,
)

from .upload import upload_world

from .download import download_world, snapshot_world, sync_world_to_cpu

from .planner import compile_plan

from .storage_exec import run_storage_ops





def _process_rss_bytes():

    try:

        import psutil



        return int(psutil.Process().memory_info().rss)

    except Exception:

        pass



    if os.name != "nt":

        return None



    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):

        _fields_ = [

            ("cb", ctypes.c_ulong),

            ("PageFaultCount", ctypes.c_ulong),

            ("PeakWorkingSetSize", ctypes.c_size_t),

            ("WorkingSetSize", ctypes.c_size_t),

            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),

            ("QuotaPagedPoolUsage", ctypes.c_size_t),

            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),

            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),

            ("PagefileUsage", ctypes.c_size_t),

            ("PeakPagefileUsage", ctypes.c_size_t),

            ("PrivateUsage", ctypes.c_size_t),

        ]



    counters = PROCESS_MEMORY_COUNTERS_EX()

    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS_EX)

    process = ctypes.windll.kernel32.GetCurrentProcess()

    ok = ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)

    if not ok:

        return None

    return int(counters.WorkingSetSize)





class CuPyExecutable:

    """GPU executable (CuPy or cuda-python backend via gpu_ops)."""



    def __init__(self, sim, world, system_irs, compiled_plan):

        self.sim = sim

        self.backend = gpu_ops.current_backend()

        upload_start = time.perf_counter()

        self.world = upload_world(world)

        gpu_ops.device_synchronize()

        upload_elapsed = time.perf_counter() - upload_start

        self.system_irs = system_irs

        self.compiled_plan = compiled_plan

        self.pools = configure_default_pools()

        self.compiled_structure_version = world.structure_version

        self.gpu_structural_apply_op = emit_structural_apply_op(self.world)

        self.dynamic_memory_plan = compiled_plan.get("dynamic_memory_plan_ir")

        self.storage_init_ops = list(compiled_plan.get("storage_init_ops", []))
        self.step_epilogue_ops = list(compiled_plan.get("step_epilogue_ops", []))

        self.jit_cache = gpu_ops.get_jit_cache()

        self.profiling_enabled = False

        self.reset_profile()

        self.profile["initial_upload_s"] += upload_elapsed

        structural_source = None

        if self.gpu_structural_apply_op is not None:

            from .structural import _emit_apply_kernel



            structural_source = _emit_apply_kernel(self.world)

        self.profile["jit"] = gpu_ops.warm_executable_kernels(

            system_irs=system_irs,

            world=self.world,

            structural_source=structural_source,

        )

        run_storage_ops(self.storage_init_ops, self.world, profile=self.profile)



    def reset_profile(self):

        self._pending_profile_events = []
        self.profile = {

            "steps": 0,

            "initial_upload_s": 0.0,

            "plan_refresh_s": 0.0,

            "host_sync_to_cpu_s": 0.0,

            "host_upload_s": 0.0,

            "download_s": 0.0,

            "paging_prefetch_s": 0.0,

            "compaction_s": 0.0,

            "storage_exec_s": 0.0,

            "storage_pressure": [],

            "storage_grows": [],

            "stage_time_s": {},

            "stage_calls": {},

            "stage_metadata": {},

        }



    def _queue_stage_event(self, stage, start_event, end_event):

        self._pending_profile_events.append((stage, start_event, end_event))



    def _flush_profile_events(self):

        pending = getattr(self, "_pending_profile_events", [])

        if not pending:

            return

        self._pending_profile_events = []

        for stage, start_event, end_event in pending:

            end_event.synchronize()

            elapsed_s = gpu_ops.event_elapsed_s(start_event, end_event)

            self._record_stage_time(stage, elapsed_s)



    def enable_profiling(self, enabled=True):

        self.profiling_enabled = bool(enabled)

        return self



    def memory_stats(self):

        stats = gpu_ops.memory_stats(self.pools)

        stats["cpu_rss_bytes"] = _process_rss_bytes()

        if self.world.paging is not None:

            stats.update(self.world.paging.memory_stats())

        return stats



    def get_profile(self):

        self._flush_profile_events()

        profile = {

            "steps": self.profile["steps"],

            "jit": dict(self.profile.get("jit", {})),

            "backend": self.backend,

            "initial_upload_s": self.profile["initial_upload_s"],

            "plan_refresh_s": self.profile["plan_refresh_s"],

            "host_sync_to_cpu_s": self.profile["host_sync_to_cpu_s"],

            "host_upload_s": self.profile["host_upload_s"],

            "download_s": self.profile["download_s"],

            "paging_prefetch_s": self.profile.get("paging_prefetch_s", 0.0),

            "compaction_s": self.profile.get("compaction_s", 0.0),

            "storage_exec_s": self.profile.get("storage_exec_s", 0.0),

            "storage_pressure": list(self.profile.get("storage_pressure", [])),

            "storage_grows": list(self.profile.get("storage_grows", [])),

            "stage_time_s": dict(self.profile["stage_time_s"]),

            "stage_calls": dict(self.profile["stage_calls"]),

            "stage_metadata": dict(self.profile["stage_metadata"]),

            "memory": self.memory_stats(),

        }

        return profile



    def _record_stage_time(self, stage, elapsed_s):

        name = stage["name"]

        self.profile["stage_time_s"][name] = self.profile["stage_time_s"].get(name, 0.0) + elapsed_s

        self.profile["stage_calls"][name] = self.profile["stage_calls"].get(name, 0) + 1

        self.profile["stage_metadata"][name] = {

            "execution_domain": stage["execution_domain"],

            "system_names": list(stage.get("system_names", [])),

            "op_count": int(len(stage["ops"])),

            "mem_ops_before": int(len(stage.get("mem_ops_before", []))),

            "mem_ops_after": int(len(stage.get("mem_ops_after", []))),

            "memory_plan": stage.get("memory_plan"),

            "storage_ops_before_structural": int(len(stage.get("storage_ops_before_structural", []))),

            "storage_plan": stage.get("storage_plan"),

        }



    def _run_memory_ops(self, ops):

        for op in ops:

            op(self.world)



    def _run_storage_ops(self, ops):

        run_storage_ops(ops, self.world, profile=self.profile)



    def _execute_compute_ops(self, stage):

        for op in stage["ops"]:

            op(self.world)



    def _execute_profiled_ops(self, stage):
        names = list(stage.get("system_names") or [])
        ops = stage["ops"]
        part_names = {
            "sk_reset_grid": "target_clear",
            "sk_bin": "target_bin",
            "sk_select": "target_select",
        }
        if len(names) != len(ops) or any(name not in part_names for name in names):
            self._execute_compute_ops(stage)
            return
        for name, op in zip(names, ops):
            start_event = gpu_ops.create_event()
            end_event = gpu_ops.create_event()
            start_event.record()
            op(self.world)
            end_event.record()
            self._queue_stage_event(
                {
                    "name": part_names[name],
                    "execution_domain": "device",
                    "ops": [op],
                    "system_names": [name],
                },
                start_event,
                end_event,
            )



    def _execute_stage(self, stage):

        self._run_memory_ops(stage.get("mem_ops_before", []))



        if not self.profiling_enabled:

            self._execute_compute_ops(stage)

            self._run_memory_ops(stage.get("mem_ops_after", []))

            return



        if stage["execution_domain"] == "device":

            start_event = gpu_ops.create_event()

            end_event = gpu_ops.create_event()

            start_event.record()

            if stage.get("name") == "target":
                self._execute_profiled_ops(stage)
            else:
                self._execute_compute_ops(stage)

            end_event.record()
            self._queue_stage_event(stage, start_event, end_event)

            self._run_memory_ops(stage.get("mem_ops_after", []))

            return



        stage_start = time.perf_counter()

        self._execute_compute_ops(stage)

        self._record_stage_time(stage, time.perf_counter() - stage_start)

        self._run_memory_ops(stage.get("mem_ops_after", []))



    def _compute_step_spawn_budget(self):

        signature = self.world.structural_spawn_budget_signature

        if signature is None:

            return None

        arch = self.world.archetypes.get(signature)

        if arch is None or not arch.fixed_capacity or arch.live_count_gpu is None:

            return None

        live = int(arch.live_count_gpu.get()[0])

        return max(0, int(arch.capacity) - live)



    def _clear_pending_structural_cache(self):

        if hasattr(self.world, "_cached_pending_structural_count"):

            self.world._cached_pending_structural_count = None

    def _apply_gpu_structural_commands(self, stage=None, *, spawn_budget=None) -> bool:

        if not self.gpu_structural_apply_op:

            return False

        if uses_row_scoped_command_buffer(self.world):
            global_base = int(getattr(self.world, "gpu_structural_global_cmd_base", 0) or 0)
            reported = max(0, int(self.world.gpu_structural_command_capacity) - global_base)
        else:
            reported = int(self.world.gpu_structural_command_capacity)
        scan_ranges = structural_apply_scan_ranges(
            self.world, stage, dynamic_count=reported, bound="capacity"
        )

        if stage is not None:

            self._run_storage_ops(stage.get("storage_ops_before_structural", []))

        if self.world.paging is not None and not self.world.paging.uses_host_structural_apply():

            self.world.paging.ensure_world_archetypes_resident(step=self.world.sim_step)

        if not self.profiling_enabled:

            self.gpu_structural_apply_op(
                self.world,
                spawn_budget=spawn_budget,
                scan_ranges=scan_ranges,
            )

            self._clear_pending_structural_cache()

            return True



        start_event = gpu_ops.create_event()

        end_event = gpu_ops.create_event()

        start_event.record()

        self.gpu_structural_apply_op(
            self.world,
            spawn_budget=spawn_budget,
            scan_ranges=scan_ranges,
        )

        end_event.record()

        self._clear_pending_structural_cache()

        pseudo_stage = {

            "name": "structural_apply",

            "execution_domain": "device",

            "ops": [self.gpu_structural_apply_op],

            "system_names": ["structural_apply"],

        }

        self._queue_stage_event(pseudo_stage, start_event, end_event)

        return True



    def _maybe_apply_structural_after_stage(self, stage, *, stage_index, last_stage_index, spawn_budget) -> bool:

        if not self.world.gpu_structural_mode:

            return False

        if not stage.get("uses_structural_queue", False):

            return False

        gate = getattr(self.world, "structural_apply_gate", None)
        if gate is not None and not gate(stage):
            return False

        defer_structural = self.world.defer_structural_until_step_end

        if defer_structural and stage_index != last_stage_index:

            return False

        return self._apply_gpu_structural_commands(stage, spawn_budget=spawn_budget)

    def consume_structural_if_pending(self, stage_name: str) -> bool:
        """Apply one stage's structural commands when the device flag is set.

        The caller has already synchronized the device. Stages whose gate skipped
        the in-step flush use this so the flush kernel runs only after a command
        was actually queued.
        """
        if not read_structural_pending(self.world):
            return False
        for stage in self.compiled_plan["stages"]:
            if stage.get("name") == stage_name:
                return self._apply_gpu_structural_commands(stage, spawn_budget=None)
        return False

    def _refresh_plan_if_needed(self):

        if self.world.structure_version == self.compiled_structure_version:

            return

        refresh_start = time.perf_counter()

        self.world = upload_world(self.world)

        gpu_ops.device_synchronize()

        self.compiled_plan = compile_plan(self.sim, self.system_irs)

        self.compiled_structure_version = self.world.structure_version

        self.gpu_structural_apply_op = emit_structural_apply_op(self.world)

        self.dynamic_memory_plan = self.compiled_plan.get("dynamic_memory_plan_ir")

        self.storage_init_ops = list(self.compiled_plan.get("storage_init_ops", []))

        structural_source = None

        if self.gpu_structural_apply_op is not None:

            from .structural import _emit_apply_kernel



            structural_source = _emit_apply_kernel(self.world)

        self.profile["jit"] = gpu_ops.warm_executable_kernels(

            system_irs=self.system_irs,

            world=self.world,

            structural_source=structural_source,

        )

        run_storage_ops(self.storage_init_ops, self.world, profile=self.profile)

        self.profile["plan_refresh_s"] += time.perf_counter() - refresh_start



    def force_host_roundtrip(self):

        sync_start = time.perf_counter()

        sync_world_to_cpu(self.world)

        sync_elapsed = time.perf_counter() - sync_start

        self.profile["host_sync_to_cpu_s"] += sync_elapsed



        upload_start = time.perf_counter()

        self.world = upload_world(self.world)

        gpu_ops.device_synchronize()

        self.compiled_structure_version = self.world.structure_version

        upload_elapsed = time.perf_counter() - upload_start

        self.profile["host_upload_s"] += upload_elapsed



        return {

            "host_sync_to_cpu_s": sync_elapsed,

            "host_upload_s": upload_elapsed,

            "host_roundtrip_s": sync_elapsed + upload_elapsed,

        }



    def _run_step_epilogue(self):

        if not self.step_epilogue_ops:

            return

        compact_start = time.perf_counter()

        run_storage_ops(self.step_epilogue_ops, self.world, profile=self.profile)

        self.profile["compaction_s"] += time.perf_counter() - compact_start



    def step(self, n=1):

        stages = self.compiled_plan["stages"]

        last_stage_index = len(stages) - 1

        for _ in range(n):

            self.world.sim_step += 1

            step_spawn_budget = self._compute_step_spawn_budget()

            if self.world.gpu_structural_state:

                clear_step_structural_state(self.world)

            self._refresh_plan_if_needed()

            for stage_index, stage in enumerate(stages):

                self._execute_stage(stage)

                applied = self._maybe_apply_structural_after_stage(

                    stage,

                    stage_index=stage_index,

                    last_stage_index=last_stage_index,

                    spawn_budget=step_spawn_budget,

                )

                if applied:

                    self._run_storage_ops(stage.get("storage_ops_after_structural", []))

            self._run_step_epilogue()

            self.profile["steps"] += 1



    def run(self, steps: int):

        self.step(steps)



    def download(self):

        download_start = time.perf_counter()

        out = download_world(self.world)

        self.profile["download_s"] += time.perf_counter() - download_start

        return out



    def snapshot(self, *, archetypes=None, buffers=None, grids=None, resources=False, entity_index=False):

        download_start = time.perf_counter()

        out = snapshot_world(

            self.world,

            archetypes=archetypes,

            buffers=buffers,

            grids=grids,

            resources=resources,

            entity_index=entity_index,

        )

        self.profile["download_s"] += time.perf_counter() - download_start

        return out


