"""zero_grad, SGD, and Adam vs torch.optim.Adam."""
import numpy as np
import pytest

import tensorlite as tl
from tensorlite import nn, optim


def test_grads_accumulate_and_zero_grad_resets():
    p = tl.Tensor([1.0, 2.0], requires_grad=True)
    assert not p.has_grad
    (p * p).sum().backward()
    (p * p).sum().backward()
    np.testing.assert_array_equal(p.grad.numpy(), [4.0, 8.0])  # 2p + 2p
    opt = optim.SGD([p], lr=0.1)
    opt.zero_grad()
    assert not p.has_grad
    with pytest.raises(RuntimeError, match="no gradient yet"):
        p.grad
    (p * p).sum().backward()
    np.testing.assert_array_equal(p.grad.numpy(), [2.0, 4.0])  # fresh, not 6 and 12


def test_sgd_one_step():
    p = tl.Tensor([[1.0, -2.0], [0.5, 3.0]], requires_grad=True)
    (p * p).sum().backward()  # g = 2p
    g = p.grad.numpy()
    before = p.numpy()
    optim.SGD([p], lr=0.1).step()
    np.testing.assert_allclose(p.numpy(), before - 0.1 * g, rtol=1e-6)
    assert p.is_leaf and p.requires_grad  # the update built no graph


def test_step_skips_params_without_grad():
    a = tl.Tensor([1.0], requires_grad=True)
    b = tl.Tensor([5.0], requires_grad=True)
    (a * a).sum().backward()  # b gets no grad
    opt = optim.Adam([a, b], lr=0.1)
    opt.step()
    assert b.numpy()[0] == 5.0 and opt.steps == [1, 0]


def test_optimizer_rejects_non_leaf():
    a = tl.Tensor([1.0], requires_grad=True)
    with pytest.raises(ValueError):
        optim.SGD([a * a], lr=0.1)


torch = pytest.importorskip("torch")


def test_adam_matches_torch_over_5_steps():
    rng = np.random.default_rng(0)
    layer = nn.Linear(4, 3, seed=rng)
    tlin = torch.nn.Linear(4, 3)
    with torch.no_grad():
        tlin.weight.copy_(torch.tensor(layer.weight.numpy().T))
        tlin.bias.copy_(torch.tensor(layer.bias.numpy()))
    x = rng.standard_normal((8, 4)).astype(np.float32)
    y = rng.integers(0, 3, 8)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)

    opt = optim.Adam(layer.parameters(), lr=0.01)
    topt = torch.optim.Adam(tlin.parameters(), lr=0.01)
    for step in range(1, 6):
        nn.cross_entropy(layer(tl.Tensor(x)), y).backward()
        opt.step()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(tlin(xt), yt).backward()
        topt.step()
        topt.zero_grad()
        np.testing.assert_allclose(layer.weight.numpy(), tlin.weight.detach().numpy().T,
                                   rtol=1e-5, atol=1e-5, err_msg=f"weight after step {step}")
        np.testing.assert_allclose(layer.bias.numpy(), tlin.bias.detach().numpy(),
                                   rtol=1e-5, atol=1e-5, err_msg=f"bias after step {step}")
