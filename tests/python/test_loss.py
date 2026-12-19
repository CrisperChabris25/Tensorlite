"""Softmax cross-entropy vs float32 PyTorch, finite differences, and an end-to-end MLP."""
import numpy as np
import pytest

import tensorlite as tl
from tensorlite import nn

torch = pytest.importorskip("torch")
F = torch.nn.functional

RTOL = ATOL = 1e-5


def _compare(logits_np, targets_np):
    x = tl.Tensor(logits_np, requires_grad=True)
    tx = torch.tensor(logits_np, requires_grad=True)
    loss = nn.cross_entropy(x, targets_np)
    ref = F.cross_entropy(tx, torch.tensor(targets_np, dtype=torch.long))
    loss.backward()
    ref.backward()
    return loss, ref, x.grad.numpy(), tx.grad.numpy()


@pytest.mark.parametrize("shape", [(1, 2), (4, 3), (64, 10)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_torch(shape, seed):
    rng = np.random.default_rng(seed)
    logits = rng.standard_normal(shape).astype(np.float32) * 3
    targets = rng.integers(0, shape[1], shape[0])
    loss, ref, g, tg = _compare(logits, targets)
    assert loss.shape == ()
    np.testing.assert_allclose(loss.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(g, tg, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("scale", [1e3, 1e4])
def test_huge_logits_finite_and_match_torch(scale):
    rng = np.random.default_rng(int(scale))
    logits = (rng.uniform(-1, 1, (8, 5)) * scale).astype(np.float32)  # values up to +-scale
    targets = rng.integers(0, 5, 8)
    loss, ref, g, tg = _compare(logits, targets)
    assert np.isfinite(loss.numpy()) and np.all(np.isfinite(g))
    np.testing.assert_allclose(loss.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(g, tg, rtol=RTOL, atol=ATOL)


def test_finite_difference_and_rows_sum_to_zero():
    rng = np.random.default_rng(5)
    logits = rng.standard_normal((4, 6)).astype(np.float32)
    targets = rng.integers(0, 6, 4)
    x = tl.Tensor(logits, requires_grad=True)
    nn.cross_entropy(x, targets).backward()
    g = x.grad.numpy()
    np.testing.assert_allclose(g.sum(axis=1), 0.0, atol=1e-6)  # softmax sums to 1, onehot to 1

    eps = 1e-3
    num = np.zeros_like(logits)
    for i in np.ndindex(logits.shape):
        p, m = logits.copy(), logits.copy()
        p[i] += eps
        m[i] -= eps
        lp = float(nn.cross_entropy(tl.Tensor(p), targets).numpy())
        lm = float(nn.cross_entropy(tl.Tensor(m), targets).numpy())
        num[i] = (lp - lm) / (float(p[i]) - float(m[i]))
    np.testing.assert_allclose(g, num, rtol=1e-2, atol=1e-2)


def test_targets_list_or_numpy_and_errors():
    x = tl.Tensor(np.zeros((2, 3), np.float32))
    a = nn.cross_entropy(x, [0, 2]).numpy()
    b = nn.cross_entropy(x, np.array([0, 2], dtype=np.int32)).numpy()
    np.testing.assert_allclose(a, np.log(3), rtol=1e-6)  # uniform logits: loss = log C
    assert a == b
    with pytest.raises(IndexError):
        nn.cross_entropy(x, [0, 3])
    with pytest.raises(ValueError):
        nn.cross_entropy(x, [0])
    with pytest.raises(TypeError):
        nn.cross_entropy(x, [0.5, 1.0])  # floats are not class indices


def test_end_to_end_mlp_matches_torch():
    rng = np.random.default_rng(7)
    l1, l2 = nn.Linear(6, 16, seed=rng), nn.Linear(16, 4, seed=rng)
    model = nn.Sequential(l1, nn.ReLU(), l2)
    t1, t2 = torch.nn.Linear(6, 16), torch.nn.Linear(16, 4)
    with torch.no_grad():
        for ours, theirs in [(l1, t1), (l2, t2)]:
            theirs.weight.copy_(torch.tensor(ours.weight.numpy().T))
            theirs.bias.copy_(torch.tensor(ours.bias.numpy()))
    tmodel = torch.nn.Sequential(t1, torch.nn.ReLU(), t2)

    x = rng.standard_normal((32, 6)).astype(np.float32)
    y = rng.integers(0, 4, 32)
    loss = nn.CrossEntropyLoss()(model(tl.Tensor(x)), y)
    tloss = F.cross_entropy(tmodel(torch.tensor(x)), torch.tensor(y, dtype=torch.long))
    np.testing.assert_allclose(loss.numpy(), tloss.detach().numpy(), rtol=RTOL, atol=ATOL)
    loss.backward()
    tloss.backward()
    for ours, theirs in [(l1, t1), (l2, t2)]:
        np.testing.assert_allclose(ours.weight.grad.numpy(), theirs.weight.grad.numpy().T,
                                   rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(ours.bias.grad.numpy(), theirs.bias.grad.numpy(),
                                   rtol=RTOL, atol=ATOL)
