from ..gpu_ops import get_kernel


def raw(name, code):
    return get_kernel(code, name, warm=True)
