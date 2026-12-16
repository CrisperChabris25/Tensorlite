"""tensorlite vs PyTorch (float32): forward values and leaf gradients, plus error cases."""
import numpy as np
import pytest

import tensorlite as tl

torch = pytest.importorskip("torch")

RTOL = ATOL = 1e-5  # comfortable only for small shapes: rounding grows with reduction length


def _leaves(rng, *shapes):
    """The same float32 values as tensorlite leaves and torch leaves."""
    arrays = [rng.uniform(-1, 1, s).astype(np.float32) for s in shapes]
    ours = [tl.Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(a, requires_grad=True) for a in arrays]
    return ours, theirs


def _check(f, *shapes, seed=0, random_upstream=False):
    """Forward f on both libraries, then L = sum(f) (or sum(f * W)) backward; compare all."""
    rng = np.random.default_rng(seed)
    ours, theirs = _leaves(rng, *shapes)
    out, ref = f(*ours), f(*theirs)
    assert out.shape == tuple(ref.shape)
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)

    if random_upstream:  # dL/d(out) = W: a non-constant seed exposes index mix-ups
        w = rng.uniform(-1, 1, tuple(ref.shape)).astype(np.float32)
        out.backward(tl.Tensor(w))
        ref.backward(torch.tensor(w))
    else:
        out.sum().backward()
        ref.sum().backward()
    for i, (a, b) in enumerate(zip(ours, theirs)):
        assert a.grad.shape == tuple(b.grad.shape), f"grad shape of input {i}"
        np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), rtol=RTOL, atol=ATOL,
                                   err_msg=f"grad of input {i}")


# --- each op: forward + grads after .sum().backward() -----------------------------

def test_add():
    _check(lambda a, b: a + b, (3, 4), (3, 4))


def test_broadcast_add_grad_reduced_to_4():
    # b is (4,), broadcast over 3 rows: its grad must be summed back down to shape (4,).
    _check(lambda a, b: a + b, (3, 4), (4,), seed=1)


def test_mul():
    _check(lambda a, b: a * b, (3, 4), (3, 4), seed=2)


def test_broadcast_mul_random_upstream():
    _check(lambda a, b: a * b, (3, 4), (4,), seed=3, random_upstream=True)


def test_tensor_used_twice():
    _check(lambda x: x * x, (3, 4), seed=4)  # d/dx sum(x*x) = 2x: both uses accumulate


def test_matmul():
    _check(lambda a, b: a @ b, (3, 4), (4, 5), seed=5)


def test_matmul_random_upstream():
    _check(lambda a, b: a @ b, (3, 4), (4, 5), seed=6, random_upstream=True)


@pytest.mark.parametrize("axis", [None, 0, 1, -1])
def test_sum(axis):
    _check(lambda a: a.sum() if axis is None else a.sum(axis), (3, 4), seed=7)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_mean(axis):
    _check(lambda a: a.mean() if axis is None else a.mean(axis), (3, 4), seed=8)


def test_zero_dim_result():
    rng = np.random.default_rng(9)
    (a,), (ta,) = _leaves(rng, (3, 4))
    out, ref = a.mean(), ta.mean()
    assert out.shape == () == tuple(ref.shape)
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)


def test_chain_linear_then_sum():
    # sum(A @ B + c): a Linear layer with bias c of shape (5,), then a sum loss.
    _check(lambda a, b, c: a @ b + c, (3, 4), (4, 5), (5,), seed=10)


def test_transposed_view_numpy_is_correct():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    t = tl.Tensor(a).transpose()
    assert not t.is_contiguous()
    np.testing.assert_array_equal(t.numpy(), torch.tensor(a).T.numpy())


# --- errors -----------------------------------------------------------------------

def test_matmul_shape_mismatch_raises_value_error():
    with pytest.raises(ValueError, match="matmul"):
        tl.Tensor(np.ones((2, 3))) @ tl.Tensor(np.ones((2, 3)))


def test_grad_before_backward_raises():
    a = tl.Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(RuntimeError, match="no gradient yet"):
        a.grad


def test_ragged_list_raises_value_error():
    with pytest.raises(ValueError):
        tl.Tensor([[1.0, 2.0], [3.0]])
