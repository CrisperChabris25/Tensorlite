"""Milestone 2: element-wise add with broadcasting, checked against NumPy."""
import numpy as np
import pytest

import tensorlite as tl


def _random_pair(rng):
    """Two shapes that broadcast together: drop some leading dims and set some dims to 1."""
    out = [int(d) for d in rng.integers(1, 5, size=int(rng.integers(1, 5)))]

    def derive():
        s = out[int(rng.integers(0, len(out))):]  # keep a suffix (missing dims count as 1)
        return [1 if rng.random() < 0.3 else d for d in s]

    return derive(), derive()


_rng = np.random.default_rng(0)
BROADCAST_PAIRS = [_random_pair(_rng) for _ in range(30)]
SAME_SHAPES = [[7], [2, 3], [4, 1, 3], [2, 3, 4, 2]]
CASES = BROADCAST_PAIRS + [(s, s) for s in SAME_SHAPES]


@pytest.mark.parametrize("sa,sb", CASES, ids=[f"{a}+{b}" for a, b in CASES])
def test_add_matches_numpy(sa, sb):
    rng = np.random.default_rng(len(sa) * 100 + len(sb))
    a = rng.standard_normal(sa).astype(np.float32)
    b = rng.standard_normal(sb).astype(np.float32)
    expected = a + b

    out = tl.from_numpy(a) + tl.from_numpy(b)  # __add__
    assert out.shape == list(expected.shape)
    np.testing.assert_allclose(tl.to_numpy(out), expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tl.to_numpy(tl.add(tl.from_numpy(a), tl.from_numpy(b))), expected,
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("sa,sb", CASES[:10])
def test_broadcast_shapes_matches_numpy(sa, sb):
    assert tl.broadcast_shapes(sa, sb) == list(np.broadcast_shapes(tuple(sa), tuple(sb)))


@pytest.mark.parametrize("sa,sb", [([2, 3], [2, 4]), ([2, 3], [2]), ([2, 3, 4], [3, 5]), ([4], [3])])
def test_incompatible_shapes_raise_value_error(sa, sb):
    with pytest.raises(ValueError, match="cannot be broadcast"):
        tl.Tensor(sa) + tl.Tensor(sb)


@pytest.mark.parametrize("src,target", [([3], [2, 3]), ([3, 1], [3, 4]), ([2, 1, 4], [5, 2, 3, 4]), ([1], [2, 2])])
def test_expand_matches_numpy_broadcast_to(src, target):
    a = np.arange(np.prod(src), dtype=np.float32).reshape(src)
    ref = np.broadcast_to(a, target)  # NumPy's own zero-stride view
    v = tl.from_numpy(a).expand(target)
    assert v.shape == target
    assert v.strides == [s // ref.itemsize for s in ref.strides]  # same strides, incl. the 0s
    np.testing.assert_array_equal(tl.to_numpy(v), ref)


def test_expand_bad_target_raises():
    with pytest.raises(ValueError):
        tl.Tensor([3, 1]).expand([2, 4])


def test_add_2x3_plus_4_raises():
    with pytest.raises(ValueError):
        tl.Tensor([2, 3]) + tl.Tensor([4])


@pytest.mark.parametrize("sa,sb", CASES, ids=[f"{a}*{b}" for a, b in CASES])
def test_mul_matches_numpy(sa, sb):
    rng = np.random.default_rng(len(sa) * 31 + len(sb))
    a = rng.standard_normal(sa).astype(np.float32)
    b = rng.standard_normal(sb).astype(np.float32)
    out = tl.from_numpy(a) * tl.from_numpy(b)
    assert out.shape == list((a * b).shape)
    np.testing.assert_allclose(tl.to_numpy(out), a * b, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(tl.to_numpy(tl.mul(tl.from_numpy(a), tl.from_numpy(b))), a * b,
                               rtol=1e-6, atol=1e-6)
