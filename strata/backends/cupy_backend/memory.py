from .. import gpu_ops


def configure_default_pools():
    return gpu_ops.configure_memory_pools()
