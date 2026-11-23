"""tensorlite: a small deep-learning framework with a C++ core.

The heavy lifting lives in the compiled `tensorlite._core` module; this package adds
Python conveniences (and, later, nn layers and optimizers).
"""
import numpy as np

from ._core import Tensor, contiguous_strides, ones, zeros

__all__ = ["Tensor", "zeros", "ones", "contiguous_strides", "from_numpy", "to_numpy"]
__version__ = "0.0.1"


def from_numpy(a: np.ndarray) -> Tensor:
    a = np.ascontiguousarray(a, dtype=np.float32)
    return Tensor(a.ravel().tolist(), list(a.shape))


def to_numpy(t: Tensor) -> np.ndarray:
    return np.array(t.tolist_flat(), dtype=np.float32).reshape(t.shape)
