from __future__ import annotations

from enum import Enum


class CudaDialect(str, Enum):
    """NVRTC source dialect for generated device code."""

    C = "c"
    CPP = "cpp"


def normalize(dialect: str | CudaDialect | None) -> CudaDialect:
    if dialect is None:
        return CudaDialect.C
    if isinstance(dialect, CudaDialect):
        return dialect
    key = str(dialect).strip().lower()
    if key in {"c", "cuda_c", "cuda-c"}:
        return CudaDialect.C
    if key in {"cpp", "c++", "cxx", "cuda_cpp", "cuda-c++"}:
        return CudaDialect.CPP
    raise ValueError(f"Unsupported CUDA dialect: {dialect!r} (use 'c' or 'cpp')")


def resolve(world=None, *, dialect: str | CudaDialect | None = None) -> CudaDialect:
    if dialect is not None:
        return normalize(dialect)
    if world is not None:
        return normalize(getattr(world, "cuda_dialect", CudaDialect.C))
    return CudaDialect.C


def source_extension(dialect: CudaDialect | str) -> str:
    return ".cu" if normalize(dialect) == CudaDialect.CPP else ".c"


def source_banner(dialect: CudaDialect | str) -> str:
    d = normalize(dialect)
    if d == CudaDialect.C:
        return "/* Strata generated CUDA C (ISO C device code) */"
    return "/* Strata generated CUDA C++ */"


def nvrtc_std_flag(dialect: CudaDialect | str) -> str:
    """NVRTC always uses the C++ frontend; CUDA C mode only changes emitted source shape."""
    return "-std=c++14"


def nvrtc_options(dialect: CudaDialect | str) -> tuple[str, ...]:
    _ = normalize(dialect)
    return (nvrtc_std_flag(dialect), "--use_fast_math")


def nvrtc_program_suffix(dialect: CudaDialect | str) -> str:
    return source_extension(dialect).lstrip(".")


def device_helper_attr(dialect: CudaDialect | str) -> str:
    if normalize(dialect) == CudaDialect.C:
        return "__device__ static __inline__"
    return "__device__ inline"


def kernel_header_lines(dialect: CudaDialect | str, entry_name: str) -> list[str]:
    if normalize(dialect) == CudaDialect.C:
        return [f"__global__ void {entry_name}("]
    return ['extern "C" __global__', f"void {entry_name}("]


def assemble_kernel_source(
    dialect: CudaDialect | str,
    *,
    helpers: list[str],
    entry_name: str,
    arg_decls: list[str],
    body_lines: list[str],
) -> str:
    lines = [
        source_banner(dialect),
        *helpers,
        *kernel_header_lines(dialect, entry_name),
        "    " + ",\n    ".join(arg_decls),
        ") {",
        *body_lines,
        "}",
    ]
    return "\n".join(lines)
