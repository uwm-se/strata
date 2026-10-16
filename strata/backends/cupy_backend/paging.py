from __future__ import annotations

import ctypes

import numpy as np

from .. import gpu_ops
from ...core.column import Column, Residency
from .row_chunk_paging import (
    chunk_count,
    chunk_page_id,
    chunk_row_range,
    live_row_count,
    resolved_chunk_rows,
    row_bytes_for_archetype,
    row_chunk_indices_for_live,
)


class PagingManager:
    """Demand-driven LRU paging of archetype tables in row-range chunks (GPU VRAM)."""

    def __init__(
        self,
        world,
        *,
        device_budget_bytes=None,
        resident_frames=None,
        pin_host=True,
        automatic=True,
        headroom_bytes=0,
    ):
        self.world = world
        self.device_budget_bytes = device_budget_bytes
        self.resident_frames = None if resident_frames is None else int(resident_frames)
        self.pin_host = pin_host
        self.automatic = bool(automatic)
        self.headroom_bytes = int(headroom_bytes or 0)
        self.copy_stream = gpu_ops.create_stream(non_blocking=True)
        self.compute_stream = gpu_ops.create_stream(non_blocking=True)
        self._touch_step: dict[str, int] = {}
        self._touch_clock: dict[str, int] = {}
        self._clock = 0
        self._dirty_chunks: set[tuple[int, int]] = set()
        self._pinned: dict[str, object] = {}
        self._device_bytes = 0
        self._peak_device_bytes = 0
        self._eviction_count = 0

    def _note_device_bytes(self) -> None:
        self._peak_device_bytes = max(self._peak_device_bytes, int(self._device_bytes))

    def _chunk_rows_for(self, arch) -> int | None:
        return resolved_chunk_rows(self.world.paging_config, arch, self.world)

    def _use_row_chunks(self, arch) -> bool:
        return self._chunk_rows_for(arch) is not None

    def chunk_rows_for(self, arch) -> int | None:
        return self._chunk_rows_for(arch)

    def row_chunk_count(self, arch) -> int:
        chunk_rows = self._chunk_rows_for(arch)
        if chunk_rows is None:
            return 1
        return chunk_count(arch, chunk_rows)

    def record_archetype_touch(self, arch, step: int) -> None:
        if self._use_row_chunks(arch):
            for chunk_idx in self.live_chunk_indices(arch):
                self.record_row_chunk_touch(arch, chunk_idx, step)
            return
        self._touch_step[f"arch{int(arch.id)}"] = int(step)

    def record_row_chunk_touch(self, arch, chunk_idx: int, step: int) -> None:
        self.record_touch(chunk_page_id(int(arch.id), int(chunk_idx)), step)

    def record_touch(self, page_id: str, step: int) -> None:
        self._touch_step[page_id] = int(step)
        self._clock += 1
        self._touch_clock[page_id] = self._clock

    def _available_device_bytes(self) -> int:
        free_bytes, _total = gpu_ops.mem_get_info()
        return int(free_bytes)

    def is_row_chunk_resident(self, arch, chunk_idx: int) -> bool:
        return int(chunk_idx) in getattr(arch, "row_chunk_resident", set())

    def live_chunk_indices(self, arch) -> list[int]:
        chunk_rows = self._chunk_rows_for(arch)
        if chunk_rows is None:
            return []
        return row_chunk_indices_for_live(arch, chunk_rows)

    def release_row_chunks(self, arch, *, stream=None) -> None:
        for chunk_idx in list(getattr(arch, "row_chunk_resident", set())):
            self._evict_row_chunk(arch, int(chunk_idx), stream=stream)

    def evict_row_chunks_except(self, arch, keep_chunk_idx: int, *, stream=None) -> None:
        for chunk_idx in list(getattr(arch, "row_chunk_resident", set())):
            if int(chunk_idx) != int(keep_chunk_idx):
                self._evict_row_chunk(arch, int(chunk_idx), stream=stream)

    def is_archetype_columns_resident(self, arch) -> bool:
        if not arch.columns_cpu:
            return True
        if self._use_row_chunks(arch):
            live_chunks = self.live_chunk_indices(arch)
            if not live_chunks:
                return False
            return all(self.is_row_chunk_resident(arch, idx) for idx in live_chunks)
        return all(key in arch.columns_gpu for key in arch.columns_cpu)

    def is_archetype_resident(self, arch) -> bool:
        if arch.fixed_capacity and arch.entity_ids_gpu is None and not self._use_row_chunks(arch):
            return False
        return self.is_archetype_columns_resident(arch)

    def _estimate_chunk_upload_bytes(self, arch, chunk_idx: int) -> int:
        chunk_rows = self._chunk_rows_for(arch)
        start, end = chunk_row_range(arch, chunk_idx, chunk_rows)
        n = end - start
        return n * row_bytes_for_archetype(arch, self.world)

    def _estimate_full_upload_bytes(self, arch) -> int:
        total = 0
        if arch.fixed_capacity and arch.entity_ids_gpu is None:
            total += int(arch.entity_ids_cpu.nbytes)
        for key, host in arch.columns_cpu.items():
            if key not in arch.columns_gpu:
                total += int(np.ascontiguousarray(host).nbytes)
        return total

    def _estimate_upload_bytes(self, arch) -> int:
        if self._use_row_chunks(arch):
            return sum(self._estimate_chunk_upload_bytes(arch, idx) for idx in self.live_chunk_indices(arch))
        return self._estimate_full_upload_bytes(arch)

    def _release_pinned_entry(self, entry) -> None:
        if entry is None:
            return
        owner, _view = entry
        if isinstance(owner, int):
            gpu_ops.free_pinned(owner)
            return
        if hasattr(owner, "free"):
            owner.free()

    def _pinned_host_view(self, page_id: str, host: np.ndarray):
        host = np.ascontiguousarray(host)
        cached = self._pinned.get(page_id)
        if cached is not None:
            _owner, view = cached
            if view.shape == host.shape and view.dtype == host.dtype:
                view[...] = host
                return view
            gpu_ops.device_synchronize()
            self._release_pinned_entry(cached)
            self._pinned.pop(page_id, None)
        nbytes = int(host.nbytes)
        if gpu_ops.current_backend() == "cuda":
            ptr = int(gpu_ops.alloc_pinned(nbytes))
            owner: object = ptr
        else:
            import cupy as cp

            owner = cp.cuda.alloc_pinned_memory(nbytes)
            ptr = int(owner.ptr)
        buf = (ctypes.c_byte * nbytes).from_address(ptr)
        view = np.frombuffer(buf, dtype=host.dtype, count=host.size).reshape(host.shape)
        view[...] = host
        self._pinned[page_id] = (owner, view)
        return view

    def _upload_host_slice(self, host_slice: np.ndarray, *, page_id: str, stream):
        stream = stream or self.copy_stream
        host_arr = np.ascontiguousarray(host_slice)
        if self.pin_host:
            host_src = self._pinned_host_view(page_id, host_arr)
        else:
            host_src = host_arr

        gpu = gpu_ops.upload_host_pageable(host_src, stream=stream, dtype=host_src.dtype)
        self._device_bytes += int(gpu.nbytes)
        self._note_device_bytes()
        return gpu

    def _upload_row_chunk(self, arch, chunk_idx: int, *, step: int, stream=None) -> bool:
        chunk_rows = self._chunk_rows_for(arch)
        start, end = chunk_row_range(arch, chunk_idx, chunk_rows)
        expected = int(end) - int(start)
        if self.is_row_chunk_resident(arch, chunk_idx):
            resident = arch.row_chunk_gpu.get(int(chunk_idx), {})
            sample = next(iter(resident.values()), None)
            if sample is not None and int(sample.shape[0]) == expected:
                self.record_row_chunk_touch(arch, chunk_idx, step)
                return False
            self._evict_row_chunk(arch, chunk_idx, stream=stream, count_eviction=False)

        page_id = chunk_page_id(int(arch.id), int(chunk_idx))
        stream = stream or self.copy_stream

        columns = {}
        for key in arch.columns_cpu:
            gpu = self._upload_host_slice(arch.columns_cpu[key][start:end], page_id=f"{page_id}:{key}", stream=stream)
            columns[key] = gpu
            arch.column(key).residency = Residency.DEVICE

        if arch.fixed_capacity:
            gpu_ids = self._upload_host_slice(
                arch.entity_ids_cpu[start:end],
                page_id=f"{page_id}:entity_ids",
                stream=stream,
            )
            columns["__entity_ids__"] = gpu_ids

        arch.row_chunk_gpu[int(chunk_idx)] = columns
        arch.row_chunk_resident.add(int(chunk_idx))
        self.record_row_chunk_touch(arch, chunk_idx, step)
        return True

    def _host_slice_for_gpu_chunk(self, arch, key, gpu, chunk_idx: int):
        """Host rows that overlap this GPU page (page length may lag table grow)."""
        gpu_n = int(gpu.shape[0])
        chunk_rows = self._chunk_rows_for(arch)
        if chunk_rows is None:
            start = 0
        else:
            start, _end = chunk_row_range(arch, chunk_idx, chunk_rows)
        cpu = arch.entity_ids_cpu if key == "__entity_ids__" else arch.columns_cpu[key]
        end = min(int(start) + gpu_n, int(cpu.shape[0]))
        start = min(int(start), end)
        return cpu[start:end]

    def _download_gpu_into_host(self, host, gpu, *, stream) -> None:
        if host.size == 0:
            if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
                gpu.release()
            else:
                del gpu
            return
        downloaded = gpu.get()
        n = min(int(host.shape[0]), int(downloaded.shape[0]))
        if n:
            host[:n] = downloaded[:n]
        if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
            gpu.release()
        else:
            del gpu

    def _evict_row_chunk(self, arch, chunk_idx: int, *, stream=None, count_eviction: bool = True) -> None:
        if not self.is_row_chunk_resident(arch, chunk_idx):
            return
        # Kernels launched on the default stream may still be reading this page,
        # and the non-blocking copy stream may still be reading its pinned buffer.
        gpu_ops.device_synchronize()
        stream = stream or self.copy_stream
        page_id = chunk_page_id(int(arch.id), int(chunk_idx))
        columns = arch.row_chunk_gpu.pop(int(chunk_idx), {})
        arch.row_chunk_resident.discard(int(chunk_idx))

        for key, gpu in columns.items():
            host = self._host_slice_for_gpu_chunk(arch, key, gpu, chunk_idx)
            nbytes = int(gpu.nbytes) if hasattr(gpu, "nbytes") else int(np.prod(host.shape) * host.dtype.itemsize)
            self._download_gpu_into_host(host, gpu, stream=stream)
            if self.pin_host:
                cached = self._pinned.pop(f"{page_id}:{key}", None)
                self._release_pinned_entry(cached)
            self._device_bytes = max(0, self._device_bytes - int(nbytes))
            self._note_device_bytes()
            if key != "__entity_ids__":
                arch.column(key).residency = Residency.HOST
        if count_eviction:
            self._eviction_count += 1

    def _upload_archetype_metadata(self, arch, *, stream=None) -> bool:
        if self._use_row_chunks(arch):
            return False
        stream = stream or self.copy_stream
        if not arch.fixed_capacity or arch.entity_ids_gpu is not None:
            return False
        arch.entity_ids_gpu = gpu_ops.upload_host_pageable(
            np.ascontiguousarray(arch.entity_ids_cpu),
            stream=stream,
            dtype=arch.entity_ids_cpu.dtype,
        )
        self._device_bytes += int(arch.entity_ids_gpu.nbytes)
        self._note_device_bytes()
        return True

    def _upload_archetype_columns(self, arch, *, step: int, stream=None) -> bool:
        if self._use_row_chunks(arch):
            uploaded = False
            for chunk_idx in self.live_chunk_indices(arch):
                if self._upload_row_chunk(arch, chunk_idx, step=step, stream=stream):
                    uploaded = True
            return uploaded

        stream = stream or self.copy_stream
        uploaded = self._upload_archetype_metadata(arch, stream=stream)
        for key in arch.columns_cpu:
            if key in arch.columns_gpu:
                arch.column(key).residency = Residency.DEVICE
                continue
            page_id = f"arch{arch.id}:{key}"
            host_arr = np.ascontiguousarray(arch.columns_cpu[key])
            if self.pin_host:
                host_src = self._pinned_host_view(page_id, host_arr)
            else:
                host_src = host_arr
            if gpu_ops.current_backend() == "cuda":
                from ..device_buffer import DeviceBuffer

                gpu = DeviceBuffer.empty(host_src.shape, host_src.dtype)
                stream_handle = getattr(stream, "handle", 0)
                gpu.upload(host_src, stream=stream_handle or None)
            else:
                gpu = gpu_ops.upload_host_pageable(host_src, stream=stream, dtype=host_src.dtype)
            arch.columns_gpu[key] = gpu
            arch.column(key).residency = Residency.DEVICE
            self._device_bytes += int(gpu.nbytes)
            self._note_device_bytes()
            uploaded = True
        if uploaded:
            self.record_archetype_touch(arch, step)
        return uploaded

    def reset_step_peak_device_bytes(self) -> None:
        self._peak_device_bytes = int(self._device_bytes)

    def _exclude_pages_for_archetypes(self, exclude_ids: set[int]) -> set[str]:
        pages: set[str] = set()
        for arch in self.world.archetypes.values():
            if int(arch.id) not in exclude_ids:
                continue
            pages.add(f"arch{int(arch.id)}")
            for key in arch.columns_gpu:
                pages.add(f"arch{int(arch.id)}:{key}")
            for chunk_idx in getattr(arch, "row_chunk_resident", set()):
                pages.add(chunk_page_id(int(arch.id), int(chunk_idx)))
        return pages

    def _maybe_evict_tracked_budget(self, *, exclude: set[int], stream=None) -> None:
        """Evict LRU resident data until tracked bytes fit device_budget_bytes."""
        if self.device_budget_bytes is None:
            return
        stream = stream or self.copy_stream
        exclude_pages = self._exclude_pages_for_archetypes(exclude)
        while int(self._device_bytes) > int(self.device_budget_bytes):
            if not self._evict_lru_page(exclude=exclude_pages, stream=stream):
                break

    def _ensure_device_memory(self, nbytes: int, *, exclude_pages: set[str], stream=None) -> None:
        stream = stream or self.copy_stream

        def needs_eviction() -> bool:
            if self.device_budget_bytes is not None:
                return self._device_bytes + int(nbytes) > int(self.device_budget_bytes)
            if self.automatic:
                return self._available_device_bytes() < int(nbytes) + self.headroom_bytes
            return False

        while needs_eviction():
            if not self._evict_lru_page(exclude=exclude_pages, stream=stream):
                break

    def _evict_lru_page(self, *, exclude: set[str], stream=None) -> bool:
        stream = stream or self.copy_stream
        candidates = []
        for arch in self.world.archetypes.values():
            if self._use_row_chunks(arch):
                for chunk_idx in sorted(arch.row_chunk_resident):
                    page = chunk_page_id(int(arch.id), int(chunk_idx))
                    if page in exclude:
                        continue
                    candidates.append((self._touch_clock.get(page, 0), arch, chunk_idx))
            elif self.is_archetype_resident(arch):
                page = f"arch{int(arch.id)}"
                if page in exclude:
                    continue
                candidates.append((self._touch_clock.get(page, 0), arch, None))
        if not candidates:
            return False
        candidates.sort(key=lambda item: item[0])
        _last, arch, chunk_idx = candidates[0]
        if chunk_idx is None:
            self.evict_archetype_to_host(arch, stream=stream)
        else:
            self._evict_row_chunk(arch, int(chunk_idx), stream=stream, count_eviction=False)
        self._eviction_count += 1
        return True

    def _resident_row_chunk_count(self) -> int:
        return sum(len(getattr(arch, "row_chunk_resident", ())) for arch in self.world.archetypes.values())

    def _evict_lru_row_chunk(self, *, exclude: set[str], stream=None) -> bool:
        """Evict the least-recently-used row-chunk. Small unchunked tables are not frames."""
        candidates = []
        for arch in self.world.archetypes.values():
            if not self._use_row_chunks(arch):
                continue
            for chunk_idx in list(getattr(arch, "row_chunk_resident", ())):
                page = chunk_page_id(int(arch.id), int(chunk_idx))
                if page in exclude:
                    continue
                candidates.append((self._touch_clock.get(page, 0), arch, int(chunk_idx)))
        if not candidates:
            return False
        candidates.sort(key=lambda item: item[0])
        _last, arch, chunk_idx = candidates[0]
        self._evict_row_chunk(arch, chunk_idx, stream=stream, count_eviction=True)
        return True

    def _ensure_frame_available(self, *, exclude_pages: set[str], stream=None) -> None:
        limit = self.resident_frames
        if limit is None:
            return
        while self._resident_row_chunk_count() + 1 > int(limit):
            if not self._evict_lru_row_chunk(exclude=exclude_pages, stream=stream):
                break

    def note_host_row_written(self, arch, row: int) -> None:
        chunk_rows = self._chunk_rows_for(arch)
        if chunk_rows is None or int(row) < 0:
            return
        self._dirty_chunks.add((int(arch.id), int(row) // int(chunk_rows)))

    def writeback_resident_chunks(self) -> None:
        """Copy resident row-chunks onto the host without releasing their frames."""
        gpu_ops.device_synchronize()
        for arch in self.world.archetypes.values():
            if not self._use_row_chunks(arch):
                continue
            for chunk_idx in list(getattr(arch, "row_chunk_resident", ())):
                self._writeback_row_chunk(arch, int(chunk_idx))

    def _writeback_row_chunk(self, arch, chunk_idx: int) -> None:
        columns = arch.row_chunk_gpu.get(int(chunk_idx), {})
        for key, gpu in columns.items():
            host = self._host_slice_for_gpu_chunk(arch, key, gpu, chunk_idx)
            if host.size == 0:
                continue
            downloaded = gpu.get()
            n = min(int(host.shape[0]), int(downloaded.shape[0]))
            if n:
                host[:n] = downloaded[:n]

    def refresh_dirty_resident_chunks(self) -> None:
        """Copy host rows changed by structural apply back into frames that stayed resident."""
        dirty = self._dirty_chunks
        self._dirty_chunks = set()
        if not dirty:
            return
        gpu_ops.device_synchronize()
        for arch_id, chunk_idx in dirty:
            arch = self.world.archetype_ids.get(int(arch_id))
            if arch is None or not self.is_row_chunk_resident(arch, chunk_idx):
                continue
            self._refresh_resident_chunk(arch, int(chunk_idx))

    def _refresh_resident_chunk(self, arch, chunk_idx: int) -> None:
        columns = arch.row_chunk_gpu.get(int(chunk_idx), {})
        chunk_rows = self._chunk_rows_for(arch)
        start, _end = chunk_row_range(arch, chunk_idx, chunk_rows)
        for key, gpu in columns.items():
            cpu = arch.entity_ids_cpu if key == "__entity_ids__" else arch.columns_cpu[key]
            n = int(gpu.shape[0])
            host = np.ascontiguousarray(cpu[int(start) : int(start) + n])
            if gpu_ops.current_backend() == "cuda":
                gpu.upload(host)
            else:
                gpu.set(host)

    def evict_archetype_to_host(self, arch, *, stream=None) -> None:
        if self._use_row_chunks(arch):
            for chunk_idx in list(arch.row_chunk_resident):
                self._evict_row_chunk(arch, int(chunk_idx), stream=stream, count_eviction=False)
            return

        stream = stream or self.copy_stream
        for key in list(arch.columns_gpu.keys()):
            page_id = f"arch{arch.id}:{key}"
            gpu = arch.columns_gpu.pop(key)
            if gpu_ops.current_backend() == "cuda" and stream is not None:
                from ..cuda_driver import memcpy_d2h_async

                host = np.ascontiguousarray(arch.columns_cpu[key])
                memcpy_d2h_async(host, gpu, stream=stream.handle)
                stream.synchronize()
            else:
                arch.columns_cpu[key] = gpu.get()
            if self.pin_host:
                cached = self._pinned.pop(page_id, None)
                self._release_pinned_entry(cached)
            self._device_bytes = max(0, self._device_bytes - int(gpu.nbytes))
            self._note_device_bytes()
            if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
                gpu.release()
            else:
                del gpu
            arch.column(key).residency = Residency.HOST
        self._evict_archetype_metadata(arch, stream=stream)

    def _evict_archetype_metadata(self, arch, *, stream=None) -> None:
        gpu = arch.entity_ids_gpu
        if gpu is None:
            return
        stream = stream or self.copy_stream
        nbytes = int(gpu.nbytes)
        if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
            from ..cuda_driver import memcpy_d2h_async

            memcpy_d2h_async(np.ascontiguousarray(arch.entity_ids_cpu), gpu, stream=stream.handle)
            stream.synchronize()
            gpu.release()
        else:
            arch.entity_ids_cpu[...] = gpu.get()
            del gpu
        arch.entity_ids_gpu = None
        self._device_bytes = max(0, self._device_bytes - nbytes)
        self._note_device_bytes()

    def ensure_row_chunk_resident(self, arch, chunk_idx: int, *, step: int, stream=None) -> None:
        if not self._use_row_chunks(arch):
            self.ensure_archetype_resident(arch, step=step, stream=stream)
            return
        stream = stream or self.copy_stream
        if self.is_row_chunk_resident(arch, chunk_idx):
            self.record_row_chunk_touch(arch, chunk_idx, step)
            return
        needed = self._estimate_chunk_upload_bytes(arch, chunk_idx)
        page = chunk_page_id(int(arch.id), int(chunk_idx))
        if self.resident_frames is not None:
            self._ensure_frame_available(exclude_pages={page}, stream=stream)
        if needed > 0:
            self._ensure_device_memory(needed, exclude_pages={page}, stream=stream)
        # A byte budget without a frame pool still streams one chunk at a time.
        # A frame pool evicts only the LRU chunk that does not fit.
        if self.device_budget_bytes is not None and self.resident_frames is None:
            self.evict_row_chunks_except(arch, chunk_idx, stream=stream)
        self._upload_row_chunk(arch, chunk_idx, step=step, stream=stream)
        # Uploads use a non-blocking stream. The kernel is launched on the
        # default stream, which does not wait for that copy.
        stream.synchronize()

    def ensure_archetypes_resident(self, archs, *, step: int, stream=None) -> None:
        stream = stream or self.copy_stream
        unique = []
        seen = set()
        for arch in archs:
            arch_id = int(arch.id)
            if arch_id in seen:
                continue
            seen.add(arch_id)
            unique.append(arch)

        if any(self._use_row_chunks(arch) for arch in unique):
            if self.resident_frames is not None:
                plain = []
                for arch in unique:
                    if self._use_row_chunks(arch):
                        for chunk_idx in self.live_chunk_indices(arch):
                            self.ensure_row_chunk_resident(arch, chunk_idx, step=step, stream=stream)
                    else:
                        plain.append(arch)
                if plain:
                    self.ensure_archetypes_resident(plain, step=step, stream=stream)
                return
            protect_pages = set()
            to_load = []
            for arch in unique:
                chunk_rows = self._chunk_rows_for(arch)
                if chunk_rows is None:
                    if not self.is_archetype_resident(arch):
                        to_load.append(arch)
                    continue
                for chunk_idx in self.live_chunk_indices(arch):
                    page = chunk_page_id(int(arch.id), chunk_idx)
                    if self.is_row_chunk_resident(arch, chunk_idx):
                        protect_pages.add(page)
                    else:
                        to_load.append((arch, chunk_idx))
            total_needed = sum(self._estimate_chunk_upload_bytes(a, idx) for a, idx in to_load)
            if total_needed > 0:
                self._ensure_device_memory(total_needed, exclude_pages=protect_pages, stream=stream)
            for arch, chunk_idx in to_load:
                self._upload_row_chunk(arch, chunk_idx, step=step, stream=stream)
            for arch in unique:
                self.record_archetype_touch(arch, step)
            return

        to_load = [arch for arch in unique if not self.is_archetype_resident(arch)]
        protect = {f"arch{int(arch.id)}" for arch in unique if self.is_archetype_resident(arch)}
        total_needed = sum(self._estimate_upload_bytes(arch) for arch in to_load)
        if total_needed > 0:
            self._ensure_device_memory(total_needed, exclude_pages=protect, stream=stream)
        for arch in to_load:
            self._upload_archetype_columns(arch, step=step, stream=stream)
        for arch in unique:
            self.record_archetype_touch(arch, step)

    def ensure_archetype_resident(self, arch, *, step: int, stream=None) -> None:
        self.ensure_archetypes_resident([arch], step=step, stream=stream)

    def chunk_gpu_columns(self, arch, chunk_idx: int) -> dict:
        if self._use_row_chunks(arch):
            return arch.row_chunk_gpu[int(chunk_idx)]
        return arch.columns_gpu

    def chunk_entity_ids_gpu(self, arch, chunk_idx: int):
        cols = self.chunk_gpu_columns(arch, chunk_idx)
        if self._use_row_chunks(arch):
            return cols.get("__entity_ids__")
        return arch.entity_ids_gpu

    def chunk_launch_bounds(self, arch, chunk_idx: int) -> tuple[int, int]:
        chunk_rows = self._chunk_rows_for(arch)
        if chunk_rows is None:
            return 0, int(arch.capacity if arch.fixed_capacity else arch.size)
        start, end = chunk_row_range(arch, chunk_idx, chunk_rows)
        return start, end - start

    def ensure_column_on_device(self, column: Column, *, stream=None):
        arch = column.archetype
        self.ensure_archetype_resident(arch, step=self.world.sim_step, stream=stream)
        if self._use_row_chunks(arch):
            raise RuntimeError("Column access requires row-chunk context; use archetype residency APIs")
        return arch.columns_gpu[column.key]

    def evict_column_to_host(self, column: Column, *, stream=None) -> None:
        raise RuntimeError("Column-level eviction is disabled; evict archetype row chunks instead")

    def prefetch_archetypes(self, archetype_ids, *, step: int, stream=None) -> bool:
        archs = [self.world.archetype_ids.get(int(aid)) for aid in archetype_ids]
        archs = [arch for arch in archs if arch is not None]
        if not archs:
            return False
        before = {int(arch.id): self.is_archetype_resident(arch) for arch in archs}
        self.ensure_archetypes_resident(archs, step=step, stream=stream)
        return any(not before[int(arch.id)] and self.is_archetype_resident(arch) for arch in archs)

    def prefetch_columns(self, columns, *, step: int, stream=None) -> bool:
        arch_ids = sorted({col.archetype.id for col in columns})
        return self.prefetch_archetypes(arch_ids, step=step, stream=stream)

    def ensure_stage_resident(self, system_irs, *, step: int) -> None:
        from .external_registry import _match_archetypes

        archs = []
        touched = set()
        for system_ir in system_irs:
            for arch in _match_archetypes(self.world, system_ir.query):
                if arch.signature in touched:
                    continue
                touched.add(arch.signature)
                archs.append(arch)
        self.ensure_archetypes_resident(archs, step=step, stream=self.copy_stream)
        self.copy_stream.synchronize()

    def materialize_full_archetype_on_gpu(self, arch, *, step: int, stream=None) -> None:
        """Upload the full table (all rows) for structural apply and similar full-table kernels."""
        stream = stream or self.copy_stream
        if self._use_row_chunks(arch):
            self.release_row_chunks(arch, stream=stream)
            arch.row_chunk_gpu.clear()
            arch.row_chunk_resident.clear()
        needed = self._estimate_full_upload_bytes(arch)
        if needed > 0:
            self._ensure_device_memory(needed, exclude_pages={f"arch{int(arch.id)}"}, stream=stream)
        if arch.fixed_capacity and arch.entity_ids_gpu is None:
            arch.entity_ids_gpu = gpu_ops.upload_host_pageable(
                np.ascontiguousarray(arch.entity_ids_cpu),
                stream=stream,
                dtype=arch.entity_ids_cpu.dtype,
            )
            self._device_bytes += int(arch.entity_ids_gpu.nbytes)
            self._note_device_bytes()
        for key in arch.columns_cpu:
            if key in arch.columns_gpu:
                continue
            page_id = f"arch{int(arch.id)}:{key}"
            gpu = self._upload_host_slice(arch.columns_cpu[key], page_id=page_id, stream=stream)
            arch.columns_gpu[key] = gpu
            arch.column(key).residency = Residency.DEVICE
        self.record_archetype_touch(arch, step)

    def uses_host_structural_apply(self) -> bool:
        """Large row-chunked tables cannot allocate full GPU SoA; structural runs on host."""
        return any(self._use_row_chunks(arch) for arch in self.world.archetypes.values())

    def invalidate_archetype_gpu_residency(self, arch) -> None:
        """Drop GPU copies after host-side structural edits (row chunks will re-upload on demand)."""
        if self._use_row_chunks(arch):
            self.release_row_chunks(arch)
            arch.row_chunk_gpu.clear()
            arch.row_chunk_resident.clear()
        for key in list(arch.columns_gpu.keys()):
            gpu = arch.columns_gpu.pop(key)
            if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
                gpu.release()
            else:
                del gpu
            arch.column(key).residency = Residency.HOST
        if arch.entity_ids_gpu is not None:
            gpu = arch.entity_ids_gpu
            if gpu_ops.current_backend() == "cuda" and hasattr(gpu, "release"):
                gpu.release()
            else:
                del gpu
            arch.entity_ids_gpu = None
        self._touch_step.pop(f"arch{int(arch.id)}", None)

    def ensure_world_archetypes_resident(self, *, step: int, structural: bool = False) -> None:
        if structural and self.uses_host_structural_apply():
            return
        if structural:
            for arch in self.world.archetypes.values():
                self.materialize_full_archetype_on_gpu(arch, step=step, stream=self.copy_stream)
        else:
            self.ensure_archetypes_resident(list(self.world.archetypes.values()), step=step, stream=self.copy_stream)
        self.copy_stream.synchronize()

    def ensure_world_columns_resident(self, *, step: int, pin_all: bool = False) -> None:
        self.ensure_world_archetypes_resident(step=step)

    def invalidate_archetype_page(self, arch) -> None:
        self.release_row_chunks(arch)
        arch.row_chunk_gpu.clear()
        arch.row_chunk_resident.clear()
        self._touch_step.pop(f"arch{int(arch.id)}", None)
        prefix = f"arch{int(arch.id)}:"
        for page_id in list(self._pinned.keys()):
            if page_id.startswith(prefix):
                cached = self._pinned.pop(page_id)
                self._release_pinned_entry(cached)

    def memory_stats(self) -> dict:
        free_bytes, total_bytes = gpu_ops.mem_get_info()
        resident_tables = sum(1 for arch in self.world.archetypes.values() if self.is_archetype_resident(arch))
        resident_chunks = sum(len(getattr(arch, "row_chunk_resident", set())) for arch in self.world.archetypes.values())
        return {
            "paging_automatic": self.automatic,
            "paging_device_bytes_tracked": int(self._device_bytes),
            "paging_peak_device_bytes": int(self._peak_device_bytes),
            "paging_device_budget_bytes": self.device_budget_bytes,
            "paging_resident_frames": self.resident_frames,
            "paging_archetypes_on_device": resident_tables,
            "paging_row_chunks_on_device": int(resident_chunks),
            "paging_chunk_rows": getattr(self.world.paging_config, "chunk_rows", None),
            "paging_pinned_pages": len(self._pinned),
            "paging_headroom_bytes": self.headroom_bytes,
            "paging_eviction_count": int(self._eviction_count),
            "gpu_device_free_bytes": int(free_bytes),
            "gpu_device_total_bytes": int(total_bytes),
        }
