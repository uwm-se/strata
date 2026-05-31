"""Active GPU runtime: CuPy (default) or cuda-python (backend='cuda')."""

from __future__ import annotations

from typing import Any, Optional

_BACKEND = "cupy"


def current_backend() -> str:
    return _BACKEND


def set_backend(name: str) -> None:
    global _BACKEND
    normalized = name.strip().lower()
    if normalized not in {"cupy", "cuda"}:
        raise ValueError(f"Unsupported GPU backend: {name!r} (use 'cupy' or 'cuda')")
    _BACKEND = normalized
    if normalized == "cupy":
        from .cupy_backend.strata_jit import reset_jit_cache

        reset_jit_cache()
    else:
        from .cuda_jit import reset_jit_cache
        from .cuda_memory_pool import reset_cuda_pools

        reset_jit_cache()
        reset_cuda_pools()


def get_kernel(source: str, entry_name: str, *, warm: bool = False, dialect: str | None = None):
    if _BACKEND == "cuda":
        from .cuda_jit import get_kernel as impl

        return impl(source, entry_name, warm=warm, dialect=dialect)
    from .cupy_backend.strata_jit import get_kernel as impl

    return impl(source, entry_name, warm=warm, dialect=dialect)


def get_jit_cache():
    if _BACKEND == "cuda":
        from .cuda_jit import get_jit_cache as impl

        return impl()
    from .cupy_backend.strata_jit import get_jit_cache as impl

    return impl()


def warm_executable_kernels(*, system_irs, world, structural_source=None) -> dict:
    if _BACKEND == "cuda":
        from .cuda_jit import warm_executable_kernels as impl

        return impl(system_irs=system_irs, world=world, structural_source=structural_source)
    from .cupy_backend.strata_jit import warm_executable_kernels as impl

    return impl(system_irs=system_irs, world=world, structural_source=structural_source)


def is_gpu_array(value: Any) -> bool:
    if _BACKEND == "cuda":
        from .device_buffer import is_device_buffer

        return is_device_buffer(value)
    import cupy as cp

    return isinstance(value, cp.ndarray)


def asarray(host, *, dtype=None):
    if _BACKEND == "cuda":
        from .device_buffer import DeviceBuffer

        return DeviceBuffer.from_host(host, dtype=dtype)
    import cupy as cp

    return cp.asarray(host, dtype=dtype)


def upload_host_pageable(host, *, stream=None, dtype=None):
    """H2D copy from pageable host memory (avoids CuPy pinned pool exhaustion on long paging runs)."""
    import numpy as np

    host_arr = np.ascontiguousarray(host, dtype=dtype)
    if _BACKEND == "cuda":
        from .device_buffer import DeviceBuffer

        gpu = DeviceBuffer.empty(host_arr.shape, host_arr.dtype)
        stream_handle = getattr(stream, "handle", None) if stream is not None else None
        gpu.upload(host_arr, stream=stream_handle)
        return gpu

    import cupy as cp

    gpu = cp.empty(host_arr.shape, dtype=host_arr.dtype)
    cupy_stream = stream if stream is not None else cp.cuda.get_current_stream()
    cp.cuda.runtime.memcpyAsync(
        int(gpu.data.ptr),
        int(host_arr.ctypes.data),
        int(host_arr.nbytes),
        1,
        int(cupy_stream.ptr),
    )
    return gpu


def zeros(shape, dtype):
    if _BACKEND == "cuda":
        from .device_buffer import DeviceBuffer

        return DeviceBuffer.zeros(shape, dtype)
    import cupy as cp

    return cp.zeros(shape, dtype=dtype)


def full(shape, fill_value, dtype):
    if _BACKEND == "cuda":
        from .device_buffer import DeviceBuffer

        return DeviceBuffer.full(shape, fill_value, dtype)
    import cupy as cp

    return cp.full(shape, fill_value, dtype=dtype)


def device_synchronize() -> None:
    if _BACKEND == "cuda":
        from .cuda_driver import device_synchronize as sync

        sync()
        return
    import cupy as cp

    cp.cuda.runtime.deviceSynchronize()


def mem_get_info() -> tuple[int, int]:
    if _BACKEND == "cuda":
        from .cuda_driver import mem_get_info

        return mem_get_info()
    import cupy as cp

    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    return int(free_bytes), int(total_bytes)


def configure_memory_pools():
    if _BACKEND == "cuda":
        from .cuda_memory_pool import configure_cuda_pools

        return configure_cuda_pools()
    import cupy as cp

    return {
        "device_pool": cp.get_default_memory_pool(),
        "pinned_pool": cp.get_default_pinned_memory_pool(),
    }


def create_stream(*, non_blocking: bool = True):
    if _BACKEND == "cuda":
        from .cuda_driver import CudaStream

        return CudaStream(non_blocking=non_blocking)
    import cupy as cp

    return cp.cuda.Stream(non_blocking=non_blocking)


def create_event():
    if _BACKEND == "cuda":
        from .cuda_driver import CudaEvent

        return CudaEvent()
    import cupy as cp

    return cp.cuda.Event()


def event_elapsed_s(start, end) -> float:
    if _BACKEND == "cuda":
        return end.elapsed_ms(start) / 1000.0
    import cupy as cp

    return cp.cuda.get_elapsed_time(start, end) / 1000.0


def grow_column(old_gpu, new_cap: int, *, fill_value=0):
    if _BACKEND == "cuda":
        from .device_buffer import DeviceBuffer

        new_gpu = DeviceBuffer.empty((new_cap,), old_gpu.dtype)
        old_len = int(old_gpu.shape[0])
        if old_len > 0:
            new_gpu.copy_prefix_from(old_gpu, old_len)
        if new_cap > old_len:
            new_gpu.set_tail(old_len, fill_value)
        return new_gpu
    import cupy as cp

    new_arr = cp.empty((new_cap,), dtype=old_gpu.dtype)
    old_len = int(old_gpu.shape[0])
    if old_len > 0:
        new_arr[:old_len] = old_gpu
    if new_cap > old_len:
        new_arr[old_len:] = fill_value
    return new_arr


def _pinned_ptr_int(ptr) -> int:
    if isinstance(ptr, int):
        return int(ptr)
    handle = getattr(ptr, "ptr", ptr)
    return int(handle)


def free_pinned(ptr) -> None:
    address = _pinned_ptr_int(ptr)
    if _BACKEND == "cuda":
        from .cuda_memory_pool import get_pinned_pool

        get_pinned_pool().free(address)
        return
    import cupy as cp

    cp.cuda.runtime.freeHost(address)


def alloc_pinned(nbytes: int) -> int:
    if _BACKEND == "cuda":
        from .cuda_memory_pool import get_pinned_pool

        return int(get_pinned_pool().malloc(int(nbytes)))
    import cupy as cp

    return _pinned_ptr_int(cp.cuda.alloc_pinned_memory(int(nbytes)))


def stabilize_device() -> None:
    """Clear a poisoned CUDA context after errors or switching cuda/cupy backends."""
    if _BACKEND == "cuda":
        device_synchronize()
        return
    import cupy as cp

    try:
        cp.cuda.runtime.deviceSynchronize()
    except cp.cuda.runtime.CUDARuntimeError:
        cp.cuda.runtime.deviceReset()


def memory_stats(pools: dict) -> dict:
    free_bytes, total_bytes = mem_get_info()
    stats = {
        "gpu_device_free_bytes": free_bytes,
        "gpu_device_total_bytes": total_bytes,
    }
    device_pool = pools.get("device_pool")
    pinned_pool = pools.get("pinned_pool")
    if device_pool is not None:
        stats["gpu_pool_used_bytes"] = int(device_pool.used_bytes())
        stats["gpu_pool_reserved_bytes"] = int(device_pool.total_bytes())
    else:
        stats["gpu_pool_used_bytes"] = None
        stats["gpu_pool_reserved_bytes"] = None
    if pinned_pool is not None:
        stats["pinned_pool_free_blocks"] = int(pinned_pool.n_free_blocks())
    else:
        stats["pinned_pool_free_blocks"] = None
    return stats
