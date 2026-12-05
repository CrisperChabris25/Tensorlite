"""tensorlite: a small deep-learning framework with a C++ core.

The heavy lifting lives in the compiled `tensorlite._core` module; this package adds
Python conveniences (and, later, nn layers and optimizers).
"""
import numpy as np

from ._core import Tensor, _from_flat, add, broadcast_shapes, matmul, mean, mul, sum

__all__ = ["Tensor", "add", "broadcast_shapes", "matmul", "mul", "sum", "mean", "from_numpy", "to_numpy"]
__version__ = "0.0.1"

# zeros and ones come back later in Milestone 2 (fill constructors).


def from_numpy(a: np.ndarray) -> Tensor:
    """Copy a NumPy array into a new contiguous Tensor."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    return _from_flat(a.ravel().tolist(), list(a.shape))


def to_numpy(t: Tensor) -> np.ndarray:
    """Copy a Tensor's elements into a new NumPy array (Tensor must be contiguous)."""
    return np.array(t.data, dtype=np.float32).reshape(t.shape)
