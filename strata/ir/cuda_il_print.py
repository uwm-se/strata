from __future__ import annotations

from .strata_cuda_il import CudaKernelIL, CudaModuleIL, CudaOpKind, CudaStmt


def format_cuda_stmt(stmt: CudaStmt, pad: str) -> str:
    op = stmt.op
    if op == CudaOpKind.LINE:
        return f"{pad}{stmt.text}"
    if op == CudaOpKind.DECL:
        if stmt.text:
            return f"{pad}decl {stmt.c_type} %{stmt.dest} = {stmt.text}"
        return f"{pad}decl {stmt.c_type} %{stmt.dest} = {stmt.src}"
    if op == CudaOpKind.ASSIGN:
        return f"{pad}store {stmt.dest}, {stmt.src}"
    if op == CudaOpKind.IF_BEGIN:
        return f"{pad}if {stmt.text} {{"
    if op == CudaOpKind.ELSE_BEGIN:
        return f"{pad}}} else {{"
    if op == CudaOpKind.IF_END:
        return f"{pad}}}"
    if op == CudaOpKind.FOR_BEGIN:
        var = stmt.dest or "i"
        return f"{pad}for {var} = {stmt.src} .. {stmt.text} {{"
    if op == CudaOpKind.FOR_END:
        return f"{pad}}}"
    if op == CudaOpKind.RETURN:
        return f"{pad}ret"
    if op == CudaOpKind.BREAK:
        return f"{pad}break"
    if op == CudaOpKind.CONTINUE:
        return f"{pad}continue"
    if op == CudaOpKind.ATOMIC_ADD:
        return f"{pad}atomic.add {stmt.dest}, {stmt.src}"
    if op == CudaOpKind.STRUCT_OPEN:
        return f"{pad}struct.open {stmt.text}"
    if op == CudaOpKind.STRUCT_CLOSE:
        return f"{pad}struct.close"
    return f"{pad}{op.value}"


def format_cuda_kernel(kernel: CudaKernelIL) -> str:
    sig = ", ".join(kernel.signature)
    params = ", ".join(f"{p.kind} {p.name}:{p.type}" for p in kernel.params)
    lines = [
        f"kernel @{kernel.system} arch={kernel.archetype_id} sig=[{sig}]",
        f"  ({params}) row:${kernel.row_index} thread:${kernel.thread_index}",
    ]
    if kernel.helpers:
        lines.append("helpers:")
        for helper in kernel.helpers:
            lines.append(f"  @{helper.name}:")
            for src_line in helper.source.splitlines():
                lines.append(f"    {src_line}")
    lines.append("body:")
    for stmt in kernel.body:
        pad = "  " + ("  " * int(stmt.indent))
        lines.append(format_cuda_stmt(stmt, pad))
    return "\n".join(lines)


def format_cuda_module(module: CudaModuleIL) -> str:
    parts = [format_cuda_kernel(kernel) for kernel in module.kernels]
    return "\n\n".join(parts)
