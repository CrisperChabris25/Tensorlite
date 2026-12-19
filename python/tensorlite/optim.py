"""Optimizers (Milestone 5): thin Python state machines over in-place C++ update kernels.

Usage, the standard loop (order matters: step only after backward, before the next forward):

    opt = optim.Adam(model.parameters(), lr=1e-3)
    for x, y in batches:
        loss = nn.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad()
"""
from ._core import _adam_step_, _sgd_step_, zeros


class Optimizer:
    def __init__(self, params):
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        for p in self.params:
            if not (p.requires_grad and p.is_leaf):
                raise ValueError("optimizer params must be leaf tensors with requires_grad=True")

    def zero_grad(self):
        """Drop every parameter's grad (set to none, as in PyTorch's default)."""
        for p in self.params:
            p.zero_grad()

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """p -= lr * p.grad for every parameter that has a grad."""

    def __init__(self, params, lr: float):
        super().__init__(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.has_grad:  # no grad (unused this step): leave it alone
                _sgd_step_(p, p.grad, self.lr)


class Adam(Optimizer):
    """Adam (Kingma & Ba 2015) with bias correction; matches torch.optim.Adam defaults."""

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8):
        super().__init__(params)
        self.lr, (self.beta1, self.beta2), self.eps = lr, betas, eps
        self.m = [zeros(list(p.shape)) for p in self.params]
        self.v = [zeros(list(p.shape)) for p in self.params]
        self.steps = [0] * len(self.params)  # per parameter: skipped ones don't advance

    def step(self):
        for i, p in enumerate(self.params):
            if not p.has_grad:
                continue
            self.steps[i] += 1
            _adam_step_(p, p.grad, self.m[i], self.v[i], self.lr, self.beta1, self.beta2,
                        self.eps, self.steps[i])
