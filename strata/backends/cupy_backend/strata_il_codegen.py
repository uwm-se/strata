from __future__ import annotations

from ...ir.lower_to_strata_cuda_il import lower_strata_il_to_cuda_kernel
from ...ir.strata_il import StrataFunctionIL
from .cuda_il_codegen import emit_cuda_helper_sources, emit_cuda_kernel_body


def build_dense_map_cuda_source_from_strata_il(system_ir, arch, world, fn: StrataFunctionIL, *, structural_mode: str = "atomic"):
    kernel = lower_strata_il_to_cuda_kernel(system_ir, world, arch, fn, structural_mode=structural_mode)
    body_lines = emit_cuda_kernel_body(kernel)
    return body_lines, emit_cuda_helper_sources(kernel), kernel.uses_structural_queue, kernel
