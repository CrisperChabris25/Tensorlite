"""tensorlite: a small deep-learning framework with a C++ core.

The heavy lifting lives in the compiled `tensorlite._core` module; this package adds
Python conveniences (and, later, nn layers and optimizers).

    import tensorlite as tl
    a = tl.Tensor([[1, 2], [3, 4]], requires_grad=True)
    (a @ a).sum().backward()
    a.grad  # tensor([[ 7., 11.], [ 9., 13.]])
"""
import numpy as np

from ._core import Tensor, add, broadcast_shapes, matmul, mean, mul, ones, relu, sum, zeros

from . import nn  # tl.nn.Linear, tl.nn.ReLU, tl.nn.Sequential
from . import optim  # tl.optim.SGD, tl.optim.Adam

__all__ = ["Tensor", "zeros", "ones", "add", "mul", "matmul", "relu", "sum", "mean",
           "broadcast_shapes", "from_numpy", "to_numpy", "nn", "optim"]
__version__ = "0.1.0"


def from_numpy(a: np.ndarray) -> Tensor:
    """Copy an array (any dtype, converted to float32) into a new Tensor."""
    return Tensor.from_numpy(a)


def to_numpy(t: Tensor) -> np.ndarray:
    """Copy a Tensor's elements (read through its strides) into a new float32 ndarray."""
    return t.numpy()
