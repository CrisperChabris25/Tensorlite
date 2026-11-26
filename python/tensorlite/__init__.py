"""tensorlite: a small deep-learning framework with a C++ core.

The heavy lifting lives in the compiled `tensorlite._core` module; this package adds
Python conveniences (and, later, nn layers and optimizers).
"""
import numpy as np

from ._core import Tensor

__all__ = ["Tensor", "to_numpy"]
__version__ = "0.0.1"

# from_numpy, zeros and ones come back in Milestone 2, when Tensor can be built from data.


def to_numpy(t: Tensor) -> np.ndarray:
    return np.array(t.data, dtype=np.float32).reshape(t.shape)
