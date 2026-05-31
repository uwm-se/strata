"""Runtime helpers shared by handwritten GPU demo baselines."""

from __future__ import annotations

import ctypes
import os

import cupy as cp


def process_rss_bytes() -> int | None:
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


def gpu_memory_stats() -> dict[str, int | None]:
    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    device_pool = cp.get_default_memory_pool()
    pinned_pool = cp.get_default_pinned_memory_pool()
    return {
        "cpu_rss_bytes": process_rss_bytes(),
        "gpu_pool_used_bytes": int(device_pool.used_bytes()),
        "gpu_pool_reserved_bytes": int(device_pool.total_bytes()),
        "pinned_pool_free_blocks": int(pinned_pool.n_free_blocks()),
        "gpu_device_free_bytes": int(free_bytes),
        "gpu_device_total_bytes": int(total_bytes),
    }


def sync_device() -> None:
    cp.cuda.runtime.deviceSynchronize()


def release_device_memory() -> None:
    """Return cached CuPy allocations so repeated benchmark runs start from a clean pool."""
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    sync_device()
