"""relu: forward vs NumPy, gradient vs PyTorch, and finite differences away from the kink."""
import numpy as np
import pytest

import tensorlite as tl


def test_forward_matches_numpy():
    a = np.random.default_rng(0).standard_normal((4, 5)).astype(np.float32)
    np.testing.assert_array_equal(tl.relu(tl.Tensor(a)).numpy(), np.maximum(a, 0))
    np.testing.assert_array_equal(tl.Tensor(a).relu().numpy(), np.maximum(a, 0))  # method form


def test_forward_on_transposed_view():
    a = np.random.default_rng(1).standard_normal((3, 4)).astype(np.float32)
    np.testing.assert_array_equal(tl.Tensor(a).transpose().relu().numpy(), np.maximum(a.T, 0))


def test_grad_at_zero_is_zero():
    x = tl.Tensor([-1.0, 0.0, 1.0], requires_grad=True)
    tl.relu(x).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [0.0, 0.0, 1.0])


def test_finite_difference_away_from_kink():
    rng = np.random.default_rng(2)
    a = rng.uniform(0.1, 1.0, (3, 4)) * rng.choice([-1.0, 1.0], (3, 4))  # |x| >= 0.1
    a = a.astype(np.float32)
    w = rng.uniform(-1, 1, (3, 4)).astype(np.float32)
    x = tl.Tensor(a, requires_grad=True)
    tl.relu(x).backward(tl.Tensor(w))  # L = sum(relu(x) * w)

    def L(arr):
        return float((np.maximum(arr.astype(np.float64), 0) * w).sum())

    h = 1e-2  # < 0.1, so x +/- h never crosses 0: relu is linear there, no truncation error
    num = np.zeros_like(a, dtype=np.float64)
    for i in np.ndindex(a.shape):
        p, m = a.copy(), a.copy()
        p[i] += h
        m[i] -= h
        num[i] = (L(p) - L(m)) / (float(p[i]) - float(m[i]))
    np.testing.assert_allclose(x.grad.numpy(), num, rtol=1e-5, atol=1e-5)


def test_grad_matches_torch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    a = rng.standard_normal((3, 4)).astype(np.float32)
    w = rng.uniform(-1, 1, (3, 4)).astype(np.float32)
    x, tx = tl.Tensor(a, requires_grad=True), torch.tensor(a, requires_grad=True)
    out, ref = tl.relu(x), torch.relu(tx)
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), rtol=1e-5, atol=1e-5)
    out.backward(tl.Tensor(w))
    ref.backward(torch.tensor(w))
    np.testing.assert_allclose(x.grad.numpy(), tx.grad.numpy(), rtol=1e-5, atol=1e-5)
