from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScalarType:
    name: str
    np_dtype: type
    c_type: str


f32 = ScalarType("f32", np.float32, "float")
i32 = ScalarType("i32", np.int32, "int")
u8 = ScalarType("u8", np.uint8, "unsigned char")
