"""Python API: constructor, repr, exceptions, and autograd checked against PyTorch."""
import numpy as np
import pytest

import tensorlite as tl

RTOL = ATOL = 1e-5


# --- constructor ------------------------------------------------------------------

def test_from_nested_list():
    t = tl.Tensor([[1, 2, 3], [4, 5, 6]])
    assert t.shape == [2, 3] and t.ndim == 2
    np.testing.assert_array_equal(t.numpy(), np.arange(1, 7, dtype=np.float32).reshape(2, 3))
    assert not t.requires_grad and t.grad is None and t.is_leaf


def test_from_numpy_float64_becomes_float32():
    a = np.random.default_rng(0).standard_normal((3, 4))  # float64
    t = tl.Tensor(a)
    out = t.numpy()
    assert out.dtype == np.float32 and out.shape == (3, 4)
    np.testing.assert_array_equal(out, a.astype(np.float32))


def test_from_non_contiguous_numpy_is_copied_in_logical_order():
    a = np.arange(6, dtype=np.float32).reshape(2, 3).T  # a transposed (F-ordered) view
    np.testing.assert_array_equal(tl.Tensor(a).numpy(), a)


def test_constructor_copies_instead_of_aliasing():
    a = np.zeros((2, 2), dtype=np.float32)
    t = tl.Tensor(a)
    a[0, 0] = 99.0  # mutating the source must not change the tensor
    assert t.numpy()[0, 0] == 0.0


def test_zero_dim():
    t = tl.Tensor(3.5)
    assert t.shape == [] and t.ndim == 0 and t.size() == 1
    assert t.at([]) == 3.5
    assert t.numpy().shape == () and float(t.numpy()) == 3.5


def test_ragged_list_raises_value_error():
    with pytest.raises(ValueError):
        tl.Tensor([[1, 2], [3]])


def test_requires_grad_is_keyword_only():
    assert tl.Tensor([1.0], requires_grad=True).requires_grad
    with pytest.raises(TypeError):
        tl.Tensor([1.0], True)  # positional: rejected, not silently accepted


def test_flat_values_and_shape_constructor_still_works():
    np.testing.assert_array_equal(tl.Tensor([1, 2, 3, 4], [2, 2]).numpy(), [[1, 2], [3, 4]])


def test_repr():
    assert repr(tl.Tensor([[1, 2], [3, 4]])) == "tensor([[1., 2.],\n        [3., 4.]])"
    assert repr(tl.Tensor([1.5, -2], requires_grad=True)) == \
        "tensor([ 1.5, -2. ], requires_grad=True)"
    assert repr(tl.Tensor(7)) == "tensor(7.)"


# --- C++ exceptions arrive as Python exceptions ----------------------------------

def test_invalid_argument_becomes_value_error():
    with pytest.raises(ValueError, match="cannot be broadcast"):
        tl.Tensor([[1, 2, 3]]) + tl.Tensor([1, 2])


def test_out_of_range_becomes_index_error():
    with pytest.raises(IndexError, match="out of range"):
        tl.Tensor([[1, 2], [3, 4]]).at([2, 0])


# --- autograd behaviour ----------------------------------------------------------

def test_grad_is_none_until_backward_and_flags():
    a = tl.Tensor([[1, 2], [3, 4]], requires_grad=True)
    assert a.grad is None and a.is_leaf
    loss = (a @ a).sum()
    assert loss.requires_grad and not loss.is_leaf and loss.shape == []
    loss.backward()
    # L = sum(A @ A): dA = 1 @ A^T + A^T @ 1 = [[3,7],[3,7]] + [[4,4],[6,6]] = [[7,11],[9,13]]
    np.testing.assert_array_equal(a.grad.numpy(), [[7, 11], [9, 13]])
    assert not a.grad.requires_grad


def test_grads_accumulate_across_backward_calls():
    a = tl.Tensor([1.0, 2.0], requires_grad=True)
    (a * a).sum().backward()
    (a * a).sum().backward()
    np.testing.assert_array_equal(a.grad.numpy(), [4.0, 8.0])  # 2 * (2a)


def test_backward_errors():
    with pytest.raises(RuntimeError, match="does not require grad"):
        tl.Tensor([1.0]).sum().backward()
    with pytest.raises(ValueError, match="seed shape"):
        (tl.Tensor([1.0, 2.0], requires_grad=True) * tl.Tensor([3.0, 4.0])).backward(tl.ones([3]))


def test_no_graph_without_requires_grad():
    out = tl.Tensor([1.0, 2.0]) * tl.Tensor([3.0, 4.0])
    assert not out.requires_grad and out.is_leaf


# --- gradients vs PyTorch --------------------------------------------------------

torch = pytest.importorskip("torch")


def _pair(rng, *shapes):
    """The same float32 values as tensorlite leaves and torch leaves."""
    arrays = [rng.uniform(-1, 1, s).astype(np.float32) for s in shapes]
    ours = [tl.Tensor(a, requires_grad=True) for a in arrays]
    theirs = [torch.tensor(a, requires_grad=True) for a in arrays]
    return ours, theirs


def _compare(f, *shapes, seed=None, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    ours, theirs = _pair(rng, *shapes)
    out, ref = f(*ours), f(*theirs)
    np.testing.assert_allclose(out.numpy(), ref.detach().numpy(), rtol=RTOL, atol=ATOL)
    if seed is None:
        out.backward()
        ref.backward(torch.ones_like(ref))
    else:
        w = rng.uniform(-1, 1, ref.shape).astype(np.float32)
        out.backward(tl.Tensor(w))
        ref.backward(torch.tensor(w))
    for i, (a, b) in enumerate(zip(ours, theirs)):
        assert a.grad is not None, f"input {i} got no grad"
        np.testing.assert_allclose(a.grad.numpy(), b.grad.numpy(), rtol=RTOL, atol=ATOL,
                                   err_msg=f"grad of input {i}")


def test_matmul_grads_match_torch_random_seed():
    _compare(lambda a, b: a @ b, (3, 4), (4, 5), seed="random")


def test_broadcast_mul_grads_match_torch():
    _compare(lambda a, b: a * b, (3, 4), (4,), seed="random")


def test_mean_axis0_grads_match_torch():
    _compare(lambda a: a.mean(0), (3, 4), seed="random")


def test_mean_all_grads_match_torch():
    _compare(lambda a: a.mean(), (3, 4))


def test_linear_chain_grads_match_torch():
    # sum(A @ B + c): a Linear layer with bias, then a sum loss.
    _compare(lambda a, b, c: (a @ b + c).sum(), (3, 4), (4, 5), (5,))
