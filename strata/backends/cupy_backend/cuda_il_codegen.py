from __future__ import annotations

from ...ir.strata_cuda_il import CudaKernelIL, CudaOpKind, CudaStmt


def cuda_stmt_to_line(stmt: CudaStmt) -> str | None:
    pad = "    " * int(stmt.indent)
    op = stmt.op
    if op == CudaOpKind.LINE:
        return f"{pad}{stmt.text}"
    if op == CudaOpKind.DECL:
        if stmt.text:
            return f"{pad}{stmt.c_type} {stmt.dest} = {stmt.text};"
        return f"{pad}{stmt.c_type} {stmt.dest} = {stmt.src};"
    if op == CudaOpKind.ASSIGN:
        return f"{pad}{stmt.dest} = {stmt.src};"
    if op == CudaOpKind.IF_BEGIN:
        return f"{pad}if ({stmt.text}) {{"
    if op == CudaOpKind.ELSE_BEGIN:
        return f"{pad}}} else {{"
    if op == CudaOpKind.IF_END:
        return f"{pad}}}"
    if op == CudaOpKind.FOR_BEGIN:
        var = stmt.dest or "i"
        start = stmt.src or "0"
        stop = stmt.text or "0"
        return f"{pad}for (int {var} = {start}; {var} < {stop}; ++{var}) {{"
    if op == CudaOpKind.FOR_END:
        return f"{pad}}}"
    if op == CudaOpKind.RETURN:
        return f"{pad}return;"
    if op == CudaOpKind.BREAK:
        return f"{pad}break;"
    if op == CudaOpKind.CONTINUE:
        return f"{pad}continue;"
    if op == CudaOpKind.ATOMIC_ADD:
        if stmt.text:
            return f"{pad}{stmt.text};"
        return f"{pad}atomicAdd(&{stmt.dest}, {stmt.src});"
    if op in {CudaOpKind.STRUCT_OPEN, CudaOpKind.STRUCT_CLOSE}:
        return None
    raise NotImplementedError(f"Unsupported CudaStmt: {op}")


def emit_cuda_kernel_body(kernel: CudaKernelIL) -> list[str]:
    lines: list[str] = []
    for stmt in kernel.body:
        line = cuda_stmt_to_line(stmt)
        if line:
            lines.append(line)
    return lines


def emit_cuda_helper_sources(kernel: CudaKernelIL) -> list[str]:
    return [helper.source for helper in kernel.helpers]
