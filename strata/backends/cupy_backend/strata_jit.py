"""Strata-owned CUDA JIT: NVRTC compile + module cache + launch (no RawKernel)."""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple


VALID_JIT_BACKENDS = frozenset({"nvrtc", "rawkernel", "legacy", "cupy"})


def current_jit_backend() -> str:
    value = os.environ.get("STRATA_JIT", "nvrtc").strip().lower()
    if value in {"legacy", "cupy"}:
        return "rawkernel"
    return value


def _use_rawkernel_fallback() -> bool:
    return current_jit_backend() == "rawkernel"


def configure_jit_backend(backend: str | None = None, *, reset_cache: bool = True) -> str:
    """Select Strata JIT backend: ``nvrtc`` (default) or ``rawkernel`` (CuPy RawKernel)."""
    if backend is not None:
        normalized = backend.strip().lower()
        if normalized in {"legacy", "cupy"}:
            normalized = "rawkernel"
        if normalized not in {"nvrtc", "rawkernel"}:
            raise ValueError(f"Unsupported JIT backend: {backend!r} (use 'nvrtc' or 'rawkernel')")
        os.environ["STRATA_JIT"] = normalized
    if reset_cache:
        reset_jit_cache()
    return current_jit_backend()


def _unwrap_dim(dim) -> tuple[int, ...]:
    """Flatten ((gx,),) or (gx,) into (gx,)."""
    if isinstance(dim, int):
        return (int(dim),)
    if not isinstance(dim, tuple):
        return (int(dim),)
    while len(dim) == 1 and isinstance(dim[0], tuple):
        dim = dim[0]
    return tuple(int(x) for x in dim)


def _normalize_grid_block(grid, block) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return launch shapes for cupy.cuda.function.Function (3D int tuples)."""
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


def _rawkernel_grid_block(grid, block) -> tuple[tuple[int], tuple[int]]:
    """RawKernel expects ((gx,), (bx,), args) with 1D launch."""
    g3, b3 = _normalize_grid_block(grid, block)
    return (g3[0],), (b3[0],)


@dataclass
class StrataKernel:
    """One compiled device entry point."""

    entry_name: str
    source: str
    source_hash: str
    dialect: str = "c"
    _func: Any = field(default=None, repr=False)
    compile_time_s: float = 0.0

    def compile(self) -> Any:
        if self._func is not None:
            return self._func
        start = time.perf_counter()
        if _use_rawkernel_fallback():
            import cupy as cp

            self._func = cp.RawKernel(self.source, self.entry_name)
        else:
            self._func = _compile_nvrtc(self.source, self.entry_name, dialect=self.dialect)
        self.compile_time_s = time.perf_counter() - start
        return self._func

    def __call__(self, grid: Tuple[int], block: Tuple[int], args: tuple) -> None:
        func = self.compile()
        if _use_rawkernel_fallback():
            g, b = _rawkernel_grid_block(grid, block)
            func(g, b, args)
            return
        g3, b3 = _normalize_grid_block(grid, block)
        func(g3, b3, args)


class StrataJitCache:
    def __init__(self) -> None:
        self._kernels: dict[tuple[str, str, str], StrataKernel] = {}
        self.compile_time_s = 0.0
        self.compile_count = 0

    def get(self, source: str, entry_name: str, *, dialect: str | None = None) -> StrataKernel:
        from .cuda_dialect import resolve

        resolved = resolve(dialect=dialect).value
        source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        key = (entry_name, source_hash, resolved)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = StrataKernel(
                entry_name=entry_name,
                source=source,
                source_hash=source_hash,
                dialect=resolved,
            )
            self._kernels[key] = kernel
        return kernel

    def warm(self, source: str, entry_name: str, *, dialect: str | None = None) -> StrataKernel:
        kernel = self.get(source, entry_name, dialect=dialect)
        if kernel._func is None:
            kernel.compile()
            self.compile_count += 1
            self.compile_time_s += kernel.compile_time_s
        return kernel

    def stats(self) -> dict:
        return {
            "backend": "rawkernel" if _use_rawkernel_fallback() else "nvrtc",
            "cached_kernels": len(self._kernels),
            "compiled_kernels": self.compile_count,
            "compile_time_s": self.compile_time_s,
        }


_GLOBAL_CACHE = StrataJitCache()


def get_jit_cache() -> StrataJitCache:
    return _GLOBAL_CACHE


def reset_jit_cache() -> None:
    global _GLOBAL_CACHE
    _GLOBAL_CACHE = StrataJitCache()


def get_kernel(source: str, entry_name: str, *, warm: bool = False, dialect: str | None = None) -> StrataKernel:
    cache = get_jit_cache()
    if warm:
        return cache.warm(source, entry_name, dialect=dialect)
    return cache.get(source, entry_name, dialect=dialect)


def launch_kernel(kernel: StrataKernel, grid: Tuple[int], block: Tuple[int], args: tuple) -> None:
    kernel(grid, block, args)


def _compile_nvrtc(source: str, entry_name: str, *, dialect: str | None = None) -> Any:
    import cupy as cp
    from cupy.cuda import compiler
    from cupy.cuda import function as cuda_function

    from .cuda_dialect import nvrtc_options, resolve

    options = nvrtc_options(resolve(dialect=dialect))
    try:
        ptx, _name_map = compiler.compile_using_nvrtc(
            source,
            options=options,
            name_expressions=(entry_name,),
        )
    except TypeError:
        ptx, _name_map = compiler.compile_using_nvrtc(
            source,
            options,
            name_expressions=(entry_name,),
        )

    module = cuda_function.Module()
    module.load(ptx)
    lowered = entry_name
    if isinstance(_name_map, dict) and entry_name in _name_map:
        lowered = _name_map[entry_name]
    return module.get_function(lowered)


def warm_executable_kernels(
    *,
    system_irs,
    world,
    structural_source: Optional[str] = None,
) -> dict:
    """Eager-compile all kernels referenced by a CuPyExecutable build."""
    from .codegen import build_dense_map_cuda_source
    from .external_registry import resolve_external_bindings

    cache = get_jit_cache()
    for system_ir in system_irs:
        if system_ir.operator == "device" and system_ir.device_domain in {"buffer_length", "scalar"}:
            from .codegen import build_device_domain_cuda_source

            source = build_device_domain_cuda_source(system_ir, world)
            cache.warm(source, system_ir.name)
            continue
        for arch in resolve_external_bindings(system_ir, world)["query_archetypes"]:
            source, _ = build_dense_map_cuda_source(system_ir, arch, world)
            cache.warm(source, system_ir.name)
    if structural_source:
        cache.warm(structural_source, "apply_structural")
    return cache.stats()
