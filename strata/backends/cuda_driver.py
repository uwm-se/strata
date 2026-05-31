"""CUDA runtime/driver via cuda-python (no CuPy)."""

from __future__ import annotations

import atexit
import importlib
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_DRIVER = None
_RUNTIME = None
_NVRTC = None
_INITIALIZED = False
_DEFAULT_STREAM = 0


def _bindings_search_paths() -> list[Path]:
    paths: list[Path] = []
    for entry in sys.path:
        if not entry:
            continue
        root = Path(entry)
        bindings = root / "cuda" / "bindings" / "__init__.py"
        if bindings.is_file():
            paths.append(root / "cuda")
    return paths


def ensure_cuda_bindings() -> None:
    """Import cuda.bindings, repairing split conda/pip namespace installs when possible."""
    try:
        importlib.import_module("cuda.bindings.driver")
        importlib.import_module("cuda.bindings.nvrtc")
        importlib.import_module("cuda.bindings.runtime")
        return
    except ModuleNotFoundError:
        pass

    try:
        import cuda
    except ModuleNotFoundError as exc:
        raise ImportError(
            "cuda-python is required for backend='cuda'. Install in your active env:\n"
            "  pip install cuda-python"
        ) from exc

    for cuda_root in _bindings_search_paths():
        cuda_path = str(cuda_root)
        if cuda_path not in cuda.__path__:
            cuda.__path__.append(cuda_path)

    try:
        importlib.import_module("cuda.bindings.driver")
        importlib.import_module("cuda.bindings.nvrtc")
        importlib.import_module("cuda.bindings.runtime")
    except ModuleNotFoundError as exc:
        raise ImportError(
            "cuda-python is required for backend='cuda'. Install in your active env:\n"
            "  pip install cuda-python\n"
            "If import still fails, an empty conda 'cuda' namespace package may be shadowing "
            "cuda.bindings — remove it or install cuda-python into the same env as Strata."
        ) from exc


def cuda_python_available() -> bool:
    try:
        ensure_cuda_bindings()
    except ImportError:
        return False
    return True


def _import_bindings():
    global _DRIVER, _RUNTIME, _NVRTC
    if _DRIVER is not None:
        return _DRIVER, _RUNTIME, _NVRTC
    ensure_cuda_bindings()
    import cuda.bindings.driver as driver
    import cuda.bindings.nvrtc as nvrtc
    import cuda.bindings.runtime as runtime

    _DRIVER = driver
    _RUNTIME = runtime
    _NVRTC = nvrtc
    return _DRIVER, _RUNTIME, _NVRTC


def _status_code(err):
    """cuda-python 13+ returns (status, *outputs); older builds may return status alone."""
    if isinstance(err, tuple):
        if not err:
            return None
        return err[0]
    return err


def _check_drv(err, *, where: str = "") -> None:
    driver, _, _ = _import_bindings()
    code = _status_code(err)
    if isinstance(code, driver.CUresult):
        if code != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA driver error {code} {where}".strip())
        return
    raise RuntimeError(f"Unexpected driver status {err!r} {where}".strip())


def _check_rt(err, *, where: str = "") -> None:
    _, runtime, _ = _import_bindings()
    code = _status_code(err)
    if isinstance(code, runtime.cudaError_t):
        if code != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA runtime error {code} {where}".strip())
        return
    raise RuntimeError(f"Unexpected runtime status {err!r} {where}".strip())


def _check_nvrtc(err, *, where: str = "") -> None:
    _, _, nvrtc = _import_bindings()
    code = _status_code(err)
    if code != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC error {code} {where}".strip())


def init_cuda() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    driver, runtime, _ = _import_bindings()
    _check_drv(driver.cuInit(0))
    err, = runtime.cudaSetDevice(0)
    _check_rt(err, where="cudaSetDevice")
    _INITIALIZED = True


def device_synchronize() -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    _check_rt(runtime.cudaDeviceSynchronize())


def mem_get_info() -> tuple[int, int]:
    init_cuda()
    _, runtime, _ = _import_bindings()
    err, free_bytes, total_bytes = runtime.cudaMemGetInfo()
    _check_rt(err)
    return int(free_bytes), int(total_bytes)


def runtime_malloc(nbytes: int) -> int:
    init_cuda()
    _, runtime, _ = _import_bindings()
    err, ptr = runtime.cudaMalloc(int(nbytes))
    _check_rt(err)
    return int(ptr)


def runtime_free(ptr: int) -> None:
    if not ptr:
        return
    init_cuda()
    _, runtime, _ = _import_bindings()
    _check_rt(runtime.cudaFree(int(ptr)))


def memset(buffer, value: int) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    _check_rt(runtime.cudaMemset(int(buffer.device_ptr), int(value) & 0xFF, int(buffer.nbytes)))


def memcpy_h2d(dst, host: np.ndarray) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    host = np.ascontiguousarray(host)
    _check_rt(
        runtime.cudaMemcpy(
            int(dst.device_ptr),
            host.ctypes.data,
            int(host.nbytes),
            runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
        )
    )


def memcpy_d2h(host: np.ndarray, src) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    host = np.ascontiguousarray(host)
    _check_rt(
        runtime.cudaMemcpy(
            host.ctypes.data,
            int(src.device_ptr),
            int(host.nbytes),
            runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
        )
    )


def memcpy_d2d(dst, dst_offset: int, src, src_offset: int, nbytes: int) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    kind = runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    _check_rt(runtime.cudaMemcpy(int(dst.device_ptr) + int(dst_offset), int(src.device_ptr) + int(src_offset), int(nbytes), kind))


def memcpy_async(host: np.ndarray, dst, *, stream: int) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    host = np.ascontiguousarray(host)
    _check_rt(
        runtime.cudaMemcpyAsync(
            int(dst.device_ptr),
            host.ctypes.data,
            int(host.nbytes),
            runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
            int(stream),
        )
    )


def memcpy_d2h_async(host: np.ndarray, src, *, stream: int) -> None:
    init_cuda()
    _, runtime, _ = _import_bindings()
    host = np.ascontiguousarray(host)
    _check_rt(
        runtime.cudaMemcpyAsync(
            host.ctypes.data,
            int(src.device_ptr),
            int(host.nbytes),
            runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            int(stream),
        )
    )


class CudaStream:
    def __init__(self, *, non_blocking: bool = True):
        init_cuda()
        _, runtime, _ = _import_bindings()
        flags = runtime.cudaStreamNonBlocking if non_blocking else runtime.cudaStreamDefault
        err, handle = runtime.cudaStreamCreate(flags)
        _check_rt(err)
        self.handle = int(handle)

    def synchronize(self) -> None:
        _, runtime, _ = _import_bindings()
        _check_rt(runtime.cudaStreamSynchronize(self.handle))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.synchronize()
        return False

    def __del__(self):
        if not getattr(self, "handle", 0):
            return
        try:
            _, runtime, _ = _import_bindings()
            runtime.cudaStreamDestroy(self.handle)
        except Exception:
            pass
        self.handle = 0


class CudaEvent:
    def __init__(self):
        init_cuda()
        _, runtime, _ = _import_bindings()
        err, handle = runtime.cudaEventCreate()
        _check_rt(err)
        self.handle = int(handle)

    def record(self, stream: int = 0) -> None:
        _, runtime, _ = _import_bindings()
        _check_rt(runtime.cudaEventRecord(self.handle, int(stream)))

    def synchronize(self) -> None:
        _, runtime, _ = _import_bindings()
        _check_rt(runtime.cudaEventSynchronize(self.handle))

    def elapsed_ms(self, start: CudaEvent) -> float:
        _, runtime, _ = _import_bindings()
        err, ms = runtime.cudaEventElapsedTime(start.handle, self.handle)
        _check_rt(err)
        return float(ms)

    def __del__(self):
        if not getattr(self, "handle", 0):
            return
        try:
            _, runtime, _ = _import_bindings()
            runtime.cudaEventDestroy(self.handle)
        except Exception:
            pass
        self.handle = 0


def host_alloc_pinned(nbytes: int) -> int:
    init_cuda()
    _, runtime, _ = _import_bindings()
    err, ptr = runtime.cudaHostAlloc(int(nbytes), runtime.cudaHostAllocDefault)
    _check_rt(err)
    return int(ptr)


def host_free_pinned(ptr: int) -> None:
    if not ptr:
        return
    init_cuda()
    _, runtime, _ = _import_bindings()
    _check_rt(runtime.cudaFreeHost(int(ptr)))


def compile_nvrtc(source: str, entry_name: str, *, dialect: str | None = None) -> tuple[int, int]:
    """Return (module_handle, function_handle) driver handles."""
    init_cuda()
    driver, _, nvrtc = _import_bindings()
    err, = driver.cuInit(0)
    _check_drv(err)
    err, device = driver.cuDeviceGet(0)
    _check_drv(err)
    err, major = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        device,
    )
    _check_drv(err)
    err, minor = driver.cuDeviceGetAttribute(
        driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        device,
    )
    _check_drv(err)

    from .cupy_backend.cuda_dialect import nvrtc_options, nvrtc_program_suffix, resolve

    resolved = resolve(dialect=dialect)
    suffix = nvrtc_program_suffix(resolved)
    prog_name = f"{entry_name}.{suffix}".encode()
    err, prog = nvrtc.nvrtcCreateProgram(source.encode(), prog_name, 0, None, None)
    _check_nvrtc(err, where="nvrtcCreateProgram")
    arch = f"--gpu-architecture=sm_{int(major)}{int(minor)}".encode()
    opts = tuple(opt.encode() for opt in nvrtc_options(resolved)) + (arch,)
    err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if _status_code(err) != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        err_log, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        if _status_code(err_log) == nvrtc.nvrtcResult.NVRTC_SUCCESS and log_size:
            log = b" " * int(log_size)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.decode("utf-8", errors="replace"))
        _check_nvrtc(err, where="nvrtcCompileProgram")

    err, cubin_size = nvrtc.nvrtcGetCUBINSize(prog)
    _check_nvrtc(err, where="nvrtcGetCUBINSize")
    cubin = b" " * int(cubin_size)
    err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
    _check_nvrtc(err, where="nvrtcGetCUBIN")

    import numpy as np

    err, module = driver.cuModuleLoadData(np.char.array(cubin))
    _check_drv(err)
    err, func = driver.cuModuleGetFunction(module, entry_name.encode())
    _check_drv(err)
    return int(module), int(func)


def launch_kernel(
    func_handle: int,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: tuple,
    *,
    stream: int = 0,
) -> None:
    from .device_buffer import launch_arg_types, launch_arg_values

    init_cuda()
    driver, _, _ = _import_bindings()
    values = launch_arg_values(args)
    types = launch_arg_types(args)
    packed = (values, types) if values else ((), ())
    err, = driver.cuLaunchKernel(
        int(func_handle),
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        0,
        int(stream),
        packed,
        0,
    )
    _check_drv(err)


@atexit.register
def _shutdown() -> None:
    if not _INITIALIZED:
        return
    try:
        device_synchronize()
    except Exception:
        pass
