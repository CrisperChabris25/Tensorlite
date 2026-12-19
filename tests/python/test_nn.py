"""nn.Linear / ReLU / Sequential: init, parameters, and agreement with torch.nn."""
import math

import numpy as np
import pytest

import tensorlite as tl
from tensorlite import nn

RTOL = ATOL = 1e-5


def test_linear_init_bounds_and_shapes():
    layer = nn.Linear(16, 5, seed=0)
    bound = 1 / math.sqrt(16)
    w, b = layer.weight.numpy(), layer.bias.numpy()
    assert w.shape == (16, 5) and b.shape == (5,)  # (in, out), not PyTorch's (out, in)
    assert np.all(np.abs(w) <= bound) and np.all(np.abs(b) <= bound)
    assert w.std() > bound / 4  # actually spread over the interval, not all ~0
    assert layer.weight.requires_grad and layer.weight.is_leaf
    assert layer.bias.requires_grad and layer.bias.is_leaf


def test_seed_is_reproducible_and_generator_accepted():
    a, b = nn.Linear(4, 3, seed=7), nn.Linear(4, 3, seed=7)
    np.testing.assert_array_equal(a.weight.numpy(), b.weight.numpy())
    nn.Linear(4, 3, seed=np.random.default_rng(1))  # a Generator works too


def test_no_bias():
    layer = nn.Linear(4, 3, bias=False, seed=0)
    assert layer.bias is None and len(layer.parameters()) == 1
    x = np.ones((2, 4), np.float32)
    np.testing.assert_allclose(layer(tl.Tensor(x)).numpy(), x @ layer.weight.numpy(), rtol=RTOL)


def test_sequential_parameter_count():
    model = nn.Sequential(nn.Linear(4, 8, seed=0), nn.ReLU(), nn.Linear(8, 3, seed=1))
    params = model.parameters()
    assert len(params) == 4  # W1, b1, W2, b2 (ReLU has none)
    assert sum(math.prod(p.shape) for p in params) == 4 * 8 + 8 + 8 * 3 + 3  # 67
    assert model(tl.Tensor(np.ones((5, 4), np.float32))).shape == (5, 3)


torch = pytest.importorskip("torch")


def _torch_linear_from(layer):
    t = torch.nn.Linear(layer.in_features, layer.out_features)
    with torch.no_grad():
        t.weight.copy_(torch.tensor(layer.weight.numpy().T))  # torch stores (out, in)
        t.bias.copy_(torch.tensor(layer.bias.numpy()))
    return t


def test_linear_matches_torch_forward_and_grads():
    rng = np.random.default_rng(0)
    layer = nn.Linear(4, 3, seed=rng)
    tlin = _torch_linear_from(layer)
    x = rng.standard_normal((6, 4)).astype(np.float32)
    w = rng.uniform(-1, 1, (6, 3)).astype(np.float32)  # random upstream gradient

    xt = tl.Tensor(x, requires_grad=True)
    xr = torch.tensor(x, requires_grad=True)
    out, ref = layer(xt), tlin(xr)
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)

    out.backward(tl.Tensor(w))
    ref.backward(torch.tensor(w))
    np.testing.assert_allclose(layer.weight.grad.numpy(), tlin.weight.grad.numpy().T, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(layer.bias.grad.numpy(), tlin.bias.grad.numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(xt.grad.numpy(), xr.grad.numpy(), rtol=RTOL, atol=ATOL)


def test_mlp_matches_torch():
    rng = np.random.default_rng(1)
    l1, l2 = nn.Linear(4, 8, seed=rng), nn.Linear(8, 3, seed=rng)
    model = nn.Sequential(l1, nn.ReLU(), l2)
    t1, t2 = _torch_linear_from(l1), _torch_linear_from(l2)
    tmodel = torch.nn.Sequential(t1, torch.nn.ReLU(), t2)
    x = rng.standard_normal((5, 4)).astype(np.float32)

    loss, tloss = model(tl.Tensor(x)).mean(), tmodel(torch.tensor(x)).mean()
    np.testing.assert_allclose(loss.numpy(), tloss.detach().numpy(), rtol=RTOL, atol=ATOL)
    loss.backward()
    tloss.backward()
    for ours, theirs in [(l1, t1), (l2, t2)]:
        np.testing.assert_allclose(ours.weight.grad.numpy(), theirs.weight.grad.numpy().T,
                                   rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(ours.bias.grad.numpy(), theirs.bias.grad.numpy(),
                                   rtol=RTOL, atol=ATOL)
