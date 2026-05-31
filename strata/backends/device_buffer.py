"""CuPy-free GPU buffer (SoA columns, structural queues, grids)."""

from __future__ import annotations

import ctypes
from typing import Optional, Sequence, Union

import numpy as np

from .cuda_driver import (
    memcpy_async,
    memcpy_d2d,
    memcpy_d2h,
    memcpy_h2d,
    memset,
)

HostArray = Union[np.ndarray, Sequence]


class _DataPtr:
    __slots__ = ("ptr",)

    def __init__(self, ptr: int):
        self.ptr = ptr


class DeviceBuffer:
    __slots__ = ("_ptr", "shape", "dtype", "_owner")

    def __init__(self, ptr: int, shape: tuple[int, ...], dtype: np.dtype, *, owner: bool = True):
        self._ptr = int(ptr)
        self.shape = tuple(int(x) for x in shape)
        self.dtype = np.dtype(dtype)
        self._owner = bool(owner)

    @property
    def device_ptr(self) -> int:
        return self._ptr

    @property
    def data(self) -> _DataPtr:
        return _DataPtr(self._ptr)

    @property
    def nbytes(self) -> int:
        return int(self.dtype.itemsize * int(np.prod(self.shape)))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def ravel(self) -> DeviceBuffer:
        if self.ndim <= 1:
            return self
        return DeviceBuffer(self._ptr, (int(np.prod(self.shape)),), self.dtype, owner=False)

    def get(self) -> np.ndarray:
        out = np.empty(self.shape, dtype=self.dtype)
        memcpy_d2h(out, self)
        return out

    def fill(self, value) -> None:
        if self.dtype == np.uint8:
            memset(self, int(value) & 0xFF)
            return
        host = np.full(self.shape, value, dtype=self.dtype)
        memcpy_h2d(self, host)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            raise NotImplementedError("DeviceBuffer only supports scalar __getitem__")
        arr = self.get()
        return arr[key]

    def __setitem__(self, key, value) -> None:
        if key != 0 and key != (0,):
            raise NotImplementedError("DeviceBuffer only supports scalar __setitem__")
        host = np.asarray(value, dtype=self.dtype).reshape(self.shape)
        if host.size != 1:
            raise ValueError("scalar setitem expects one element")
        memcpy_h2d(self, host)

    def copy_prefix_from(self, other: DeviceBuffer, count: int) -> None:
        if count <= 0:
            return
        nbytes = int(count * self.dtype.itemsize)
        memcpy_d2d(self, 0, other, 0, nbytes)

    def set_tail(self, start_index: int, value) -> None:
        count = int(self.shape[0]) - int(start_index)
        if count <= 0:
            return
        if self.dtype == np.int32 and int(value) == -1:
            tail = DeviceBuffer(
                self._ptr + int(start_index * self.dtype.itemsize),
                (count,),
                self.dtype,
                owner=False,
            )
            memset(tail, 0xFF)
            return
        host = np.full((count,), value, dtype=self.dtype)
        tail = DeviceBuffer(
            self._ptr + int(start_index * self.dtype.itemsize),
            (count,),
            self.dtype,
            owner=False,
        )
        memcpy_h2d(tail, host)

    def upload(self, host: np.ndarray, *, stream: Optional[int] = None) -> None:
        host = np.asarray(host, dtype=self.dtype)
        if host.shape != self.shape:
            raise ValueError(f"host shape {host.shape} != device shape {self.shape}")
        if stream is None:
            memcpy_h2d(self, host)
        else:
            memcpy_async(host, self, stream=stream)

    def download(self) -> np.ndarray:
        return self.get()

    def release(self) -> None:
        if getattr(self, "_owner", False) and getattr(self, "_ptr", 0):
            try:
                from .cuda_memory_pool import get_device_pool

                get_device_pool().free(self._ptr)
            except Exception:
                pass
            self._ptr = 0
            self._owner = False

    def __del__(self) -> None:
        self.release()

    @classmethod
    def empty(cls, shape: tuple[int, ...], dtype) -> DeviceBuffer:
        from .cuda_memory_pool import get_device_pool

        dtype = np.dtype(dtype)
        nbytes = int(dtype.itemsize * int(np.prod(shape)))
        ptr = get_device_pool().malloc(nbytes)
        return cls(ptr, shape, dtype)

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype) -> DeviceBuffer:
        buf = cls.empty(shape, dtype)
        buf.fill(0)
        return buf

    @classmethod
    def full(cls, shape: tuple[int, ...], fill_value, dtype) -> DeviceBuffer:
        buf = cls.empty(shape, dtype)
        buf.fill(fill_value)
        return buf

    @classmethod
    def from_host(cls, host: HostArray, *, dtype=None) -> DeviceBuffer:
        host = np.asarray(host, dtype=dtype)
        buf = cls.empty(host.shape, host.dtype)
        buf.upload(host)
        return buf


def is_device_buffer(value) -> bool:
    return isinstance(value, DeviceBuffer)


def launch_arg_types(values: tuple) -> tuple:
    types = []
    for value in values:
        if isinstance(value, DeviceBuffer):
            types.append(ctypes.c_void_p)
        elif isinstance(value, bool):
            types.append(ctypes.c_bool)
        elif isinstance(value, int):
            if value > 2**31 - 1 or value < -2**31:
                types.append(ctypes.c_longlong)
            else:
                types.append(ctypes.c_int)
        elif isinstance(value, float):
            types.append(ctypes.c_float)
        elif isinstance(value, np.floating):
            types.append(ctypes.c_float)
        elif isinstance(value, np.integer):
            types.append(ctypes.c_int)
        else:
            raise TypeError(f"Unsupported CUDA launch argument type: {type(value)!r}")
    return tuple(types)


def launch_arg_values(values: tuple) -> tuple:
    packed = []
    for value in values:
        if isinstance(value, DeviceBuffer):
            packed.append(value.device_ptr)
        elif isinstance(value, (bool, int, float, np.integer, np.floating)):
            packed.append(value)
        else:
            raise TypeError(f"Unsupported CUDA launch argument type: {type(value)!r}")
    return tuple(packed)
