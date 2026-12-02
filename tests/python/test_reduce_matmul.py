"""Milestone 3: naive matmul and sum/mean reductions, checked against NumPy."""
import numpy as np
import pytest

import tensorlite as tl

RTOL = 1e-5
# atol too: float32 sums of random signed values can land near 0, where a pure relative
# tolerance is meaningless (any rounding is a huge *relative* error of a tiny number).
ATOL = 1e-5


def _rand(rng, shape):
    return rng.standard_normal(shape).astype(np.float32)


# --- matmul -----------------------------------------------------------------------

MATMUL_SHAPES = [(1, 1, 1), (2, 3, 4), (5, 1, 3), (7, 8, 2), (16, 16, 16), (3, 33, 5)]


@pytest.mark.parametrize("m,k,n", MATMUL_SHAPES)
def test_matmul_matches_numpy(m, k, n):
    rng = np.random.default_rng(m * 100 + k * 10 + n)
    a, b = _rand(rng, (m, k)), _rand(rng, (k, n))
    out = tl.from_numpy(a) @ tl.from_numpy(b)
    assert out.shape == [m, n]
    np.testing.assert_allclose(tl.to_numpy(out), a @ b, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(tl.to_numpy(tl.matmul(tl.from_numpy(a), tl.from_numpy(b))), a @ b,
                               rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("m,k,n", MATMUL_SHAPES)
def test_matmul_transposed_input_matches_numpy(m, k, n):
    rng = np.random.default_rng(m + k + n)
    at = _rand(rng, (k, m))  # stored as {k,m}; we use its transpose, a {m,k} view
    b = _rand(rng, (k, n))
    a_view = tl.from_numpy(at).transpose()
    assert a_view.shape == [m, k]
    out = a_view @ tl.from_numpy(b)
    np.testing.assert_allclose(tl.to_numpy(out), at.T @ b, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("sa,sb", [([2, 3], [2, 3]), ([3], [3, 2]), ([2, 3, 4], [4, 2])])
def test_bad_matmul_raises_value_error(sa, sb):
    with pytest.raises(ValueError, match="matmul"):
        tl.Tensor(sa) @ tl.Tensor(sb)


# --- sum / mean -------------------------------------------------------------------

REDUCE_SHAPES = [(7,), (1,), (3, 4), (5, 1), (2, 3, 4), (4, 1, 6), (3, 5, 2)]


@pytest.mark.parametrize("shape", REDUCE_SHAPES, ids=str)
def test_sum_mean_every_axis_match_numpy(shape):
    rng = np.random.default_rng(len(shape) * 7 + shape[0])
    a = _rand(rng, shape)
    t = tl.from_numpy(a)
    for axis in list(range(a.ndim)) + [-1]:
        for name, ours, ref in [("sum", tl.sum(t, axis), a.sum(axis=axis)),
                                ("mean", t.mean(axis), a.mean(axis=axis))]:
            assert ours.shape == list(ref.shape), f"{name} axis={axis}"
            np.testing.assert_allclose(tl.to_numpy(ours), ref, rtol=RTOL, atol=ATOL,
                                       err_msg=f"{name} axis={axis}")


@pytest.mark.parametrize("shape", REDUCE_SHAPES, ids=str)
def test_full_sum_mean_are_0_dim_and_match_numpy(shape):
    rng = np.random.default_rng(sum(shape))
    a = _rand(rng, shape)
    t = tl.from_numpy(a)
    for ours, ref in [(t.sum(), a.sum()), (tl.mean(t), a.mean())]:
        assert ours.shape == []  # 0-dim tensor, not a float
        assert ours.at([]) == pytest.approx(float(ref), rel=RTOL, abs=ATOL)


def test_sum_of_transposed_view_matches_numpy():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    v = tl.from_numpy(a).transpose()  # {4,3} view, non-contiguous
    for axis in (0, 1):
        np.testing.assert_allclose(tl.to_numpy(v.sum(axis)), a.T.sum(axis=axis), rtol=RTOL)


def test_reduce_errors():
    t = tl.Tensor([2, 3])
    with pytest.raises(IndexError):
        t.sum(2)
    with pytest.raises(IndexError):
        t.mean(-3)
    with pytest.raises(ValueError):
        tl.Tensor([0, 3]).mean(0)  # averaging over an empty axis
