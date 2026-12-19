"""Neural-network layers built from tensorlite ops (Milestone 5).

Layers are thin Python: all math (matmul, broadcast add, relu) and all gradients happen
in the C++ core. A Module owns leaf Tensors with requires_grad=True ("parameters"); an
optimizer will later update them in place from their .grad.
"""
import math

import numpy as np

from ._core import Tensor, relu
from ._core import cross_entropy as _cross_entropy


class Module:
    """Base class: subclasses implement forward() and list their parameters."""

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def parameters(self) -> list:
        """Leaf tensors (requires_grad=True) that training should update."""
        return []

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


def _rng(seed):
    """Accept None, an int seed, or an existing np.random.Generator."""
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


class Linear(Module):
    """y = x @ weight + bias, with weight of shape (in_features, out_features).

    PyTorch stores weight as (out, in) and computes x @ W.T. We store (in, out) because
    transpose() isn't a differentiable op yet (it raises on tensors that require grad), so
    x @ W.T couldn't carry a gradient back to W. Same math, transposed storage.

    Init matches PyTorch's default: weight and bias ~ U(-1/sqrt(in), 1/sqrt(in)).
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, seed=None):
        self.in_features, self.out_features = in_features, out_features
        rng = _rng(seed)
        bound = 1.0 / math.sqrt(in_features)
        self.weight = Tensor.from_numpy(
            rng.uniform(-bound, bound, (in_features, out_features)).astype(np.float32))
        self.weight.requires_grad = True
        self.bias = None
        if bias:
            self.bias = Tensor.from_numpy(rng.uniform(-bound, bound, (out_features,)).astype(np.float32))
            self.bias.requires_grad = True

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight          # (batch, in) @ (in, out) -> (batch, out)
        if self.bias is not None:
            y = y + self.bias        # (batch, out) + (out,): broadcast over the batch
        return y

    def parameters(self) -> list:
        return [self.weight] + ([self.bias] if self.bias is not None else [])

    def __repr__(self):
        return f"Linear(in_features={self.in_features}, out_features={self.out_features}, " \
               f"bias={self.bias is not None})"


class ReLU(Module):
    """max(x, 0) element-wise. No parameters."""

    def forward(self, x: Tensor) -> Tensor:
        return relu(x)

    def __repr__(self):
        return "ReLU()"


class Sequential(Module):
    """Runs layers in order: Sequential(a, b, c)(x) == c(b(a(x)))."""

    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list:
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        inner = "\n".join(f"  ({i}): {layer!r}" for i, layer in enumerate(self.layers))
        return f"Sequential(\n{inner}\n)"


def cross_entropy(logits: Tensor, targets) -> Tensor:
    """Mean softmax cross-entropy of logits (N, C) against N integer class indices.

    targets: a list of ints or a 1-D integer NumPy array. Returns a 0-dim Tensor.
    Stable for large logits (log-sum-exp in C++); gradient is (softmax - onehot) / N.
    """
    t = np.asarray(targets)
    if t.ndim != 1 or not (np.issubdtype(t.dtype, np.integer) or t.size == 0):
        raise TypeError(f"targets must be a 1-D sequence of ints, got shape {t.shape}, "
                        f"dtype {t.dtype}")
    return _cross_entropy(logits, t.astype(np.int64).tolist())


class CrossEntropyLoss(Module):
    """Module form of cross_entropy: loss_fn(logits, targets)."""

    def forward(self, logits: Tensor, targets) -> Tensor:
        return cross_entropy(logits, targets)

    def __call__(self, logits: Tensor, targets) -> Tensor:
        return self.forward(logits, targets)

    def __repr__(self):
        return "CrossEntropyLoss()"
