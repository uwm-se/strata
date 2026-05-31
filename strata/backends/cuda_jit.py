"""Strata JIT without CuPy: NVRTC + driver launch."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Tuple

from .cuda_driver import compile_nvrtc, launch_kernel
from .device_buffer import is_device_buffer


def _unwrap_dim(dim) -> tuple[int, ...]:
    if isinstance(dim, int):
        return (int(dim),)
    if not isinstance(dim, tuple):
        return (int(dim),)
    while len(dim) == 1 and isinstance(dim[0], tuple):
        dim = dim[0]
    return tuple(int(x) for x in dim)


def _normalize_grid_block(grid, block) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    g = _unwrap_dim(grid)
    b = _unwrap_dim(block)
    if len(g) == 1:
        g3 = (max(1, g[0]), 1, 1)
    elif len(g) == 2:
        g3 = (max(1, g[0]), max(1, g[1]), 1)
    else:
        g3 = (max(1, g[0]), max(1, g[1]), max(1, g[2]))
    if len(b) == 1:
        b3 = (max(1, b[0]), 1, 1)
    elif len(b) == 2:
        b3 = (max(1, b[0]), max(1, b[1]), 1)
    else:
        b3 = (max(1, b[0]), max(1, b[1]), max(1, b[2]))
    return g3, b3


@dataclass
class CudaKernel:
    entry_name: str
    source: str
    source_hash: str
    dialect: str = "c"
    _func_handle: int = field(default=0, repr=False)
    _module_handle: int = field(default=0, repr=False)
    compile_time_s: float = 0.0

    def compile(self) -> int:
        if self._func_handle:
            return self._func_handle
        start = time.perf_counter()
        module, func = compile_nvrtc(self.source, self.entry_name, dialect=self.dialect)
        self._module_handle = int(module)
        self._func_handle = int(func)
        self.compile_time_s = time.perf_counter() - start
        return self._func_handle

    def __call__(self, grid: Tuple[int], block: Tuple[int], args: tuple) -> None:
        func = self.compile()
        g3, b3 = _normalize_grid_block(grid, block)
        launch_kernel(func, g3, b3, args)


class CudaJitCache:
    def __init__(self) -> None:
        self._kernels: dict[tuple[str, str, str], CudaKernel] = {}
        self.compile_time_s = 0.0
        self.compile_count = 0

    def get(self, source: str, entry_name: str, *, dialect: str | None = None) -> CudaKernel:
        from .cupy_backend.cuda_dialect import resolve

        resolved = resolve(dialect=dialect).value
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        key = (entry_name, source_hash, resolved)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = CudaKernel(
                entry_name=entry_name,
                source=source,
                source_hash=source_hash,
                dialect=resolved,
            )
            self._kernels[key] = kernel
        return kernel

    def warm(self, source: str, entry_name: str, *, dialect: str | None = None) -> CudaKernel:
        kernel = self.get(source, entry_name, dialect=dialect)
        if not kernel._func_handle:
            kernel.compile()
            self.compile_count += 1
            self.compile_time_s += kernel.compile_time_s
        return kernel

    def stats(self) -> dict:
        return {
            "backend": "cuda",
            "cached_kernels": len(self._kernels),
            "compiled_kernels": self.compile_count,
            "compile_time_s": self.compile_time_s,
        }


_GLOBAL_CACHE = CudaJitCache()


def get_jit_cache() -> CudaJitCache:
    return _GLOBAL_CACHE


def reset_jit_cache() -> None:
    global _GLOBAL_CACHE
    _GLOBAL_CACHE = CudaJitCache()


def get_kernel(source: str, entry_name: str, *, warm: bool = False, dialect: str | None = None) -> CudaKernel:
    cache = get_jit_cache()
    if warm:
        return cache.warm(source, entry_name, dialect=dialect)
    return cache.get(source, entry_name, dialect=dialect)


def warm_executable_kernels(*, system_irs, world, structural_source=None) -> dict:
    from .cupy_backend.codegen import build_dense_map_cuda_source
    from .cupy_backend.external_registry import resolve_external_bindings

    cache = get_jit_cache()
    for system_ir in system_irs:
        if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
            from .cupy_backend.codegen import build_device_domain_cuda_source

            source = build_device_domain_cuda_source(system_ir, world)
            cache.warm(source, system_ir.name)
            continue
        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            source, _ = build_dense_map_cuda_source(system_ir, arch, world)
            cache.warm(source, system_ir.name)
    if structural_source:
        cache.warm(structural_source, "apply_structural")
    return cache.stats()


def is_gpu_array(value: Any) -> bool:
    return is_device_buffer(value)
