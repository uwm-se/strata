"""Device and pinned host memory pools for backend='cuda' (CuPy-like accounting)."""

from __future__ import annotations

from .cuda_driver import host_alloc_pinned, host_free_pinned, runtime_malloc, runtime_free

_ALIGN = 256


def _align(nbytes: int) -> int:
    n = max(1, int(nbytes))
    return ((n + _ALIGN - 1) // _ALIGN) * _ALIGN


class CudaDeviceMemoryPool:
    """Reuse device allocations to cut cudaMalloc/cudaFree churn in the step loop."""

    def __init__(self) -> None:
        self._free: dict[int, list[int]] = {}
        self._live: dict[int, int] = {}
        self._driver_allocated = 0

    def malloc(self, nbytes: int) -> int:
        size = _align(nbytes)
        bucket = self._free.get(size)
        if bucket:
            ptr = bucket.pop()
            if not bucket:
                del self._free[size]
        else:
            ptr = runtime_malloc(size)
            self._driver_allocated += size
        self._live[int(ptr)] = size
        return int(ptr)

    def free(self, ptr: int) -> None:
        ptr = int(ptr)
        size = self._live.pop(ptr, 0)
        if size <= 0:
            return
        self._free.setdefault(size, []).append(ptr)

    def used_bytes(self) -> int:
        return int(sum(self._live.values()))

    def total_bytes(self) -> int:
        cached = sum(size * len(ptrs) for size, ptrs in self._free.items())
        return int(self.used_bytes() + cached)

    def free_blocks(self) -> int:
        return int(sum(len(ptrs) for ptrs in self._free.values()))

    def clear(self) -> None:
        for ptr in self._live:
            runtime_free(ptr)
        for ptrs in self._free.values():
            for ptr in ptrs:
                runtime_free(ptr)
        self._free.clear()
        self._live.clear()
        self._driver_allocated = 0


class CudaPinnedMemoryPool:
    def __init__(self) -> None:
        self._free: dict[int, list[int]] = {}
        self._live: dict[int, int] = {}

    def malloc(self, nbytes: int) -> int:
        size = _align(nbytes)
        bucket = self._free.get(size)
        if bucket:
            ptr = bucket.pop()
            if not bucket:
                del self._free[size]
        else:
            ptr = host_alloc_pinned(size)
        self._live[int(ptr)] = size
        return int(ptr)

    def free(self, ptr: int) -> None:
        ptr = int(ptr)
        size = self._live.pop(ptr, 0)
        if size <= 0:
            return
        self._free.setdefault(size, []).append(ptr)

    def n_free_blocks(self) -> int:
        return int(sum(len(ptrs) for ptrs in self._free.values()))

    def clear(self) -> None:
        for ptr in self._live:
            host_free_pinned(ptr)
        for ptrs in self._free.values():
            for ptr in ptrs:
                host_free_pinned(ptr)
        self._free.clear()
        self._live.clear()


_DEVICE_POOL: CudaDeviceMemoryPool | None = None
_PINNED_POOL: CudaPinnedMemoryPool | None = None


def get_device_pool() -> CudaDeviceMemoryPool:
    global _DEVICE_POOL
    if _DEVICE_POOL is None:
        _DEVICE_POOL = CudaDeviceMemoryPool()
    return _DEVICE_POOL


def get_pinned_pool() -> CudaPinnedMemoryPool:
    global _PINNED_POOL
    if _PINNED_POOL is None:
        _PINNED_POOL = CudaPinnedMemoryPool()
    return _PINNED_POOL


def reset_cuda_pools() -> None:
    global _DEVICE_POOL, _PINNED_POOL
    if _DEVICE_POOL is not None:
        _DEVICE_POOL.clear()
    if _PINNED_POOL is not None:
        _PINNED_POOL.clear()
    _DEVICE_POOL = CudaDeviceMemoryPool()
    _PINNED_POOL = CudaPinnedMemoryPool()


def configure_cuda_pools() -> dict:
    return {
        "device_pool": get_device_pool(),
        "pinned_pool": get_pinned_pool(),
    }
