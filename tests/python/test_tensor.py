"""Milestone 0 tests: the C++ core builds, binds, and round-trips through NumPy."""
import numpy as np
import pytest

import tensorlite as tl


def test_zeros_shape_and_strides():
    t = tl.zeros([2, 3, 4])
    assert t.shape == [2, 3, 4]
    assert t.strides == [12, 4, 1]
    assert t.numel() == 24
    assert t.ndim == 3


def test_ones_values():
    assert all(v == 1.0 for v in tl.ones([3, 2]).tolist_flat())


def test_numpy_roundtrip():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(tl.to_numpy(tl.from_numpy(a)), a)


def test_indexing_matches_numpy():
    a = np.random.default_rng(0).standard_normal((2, 3, 4)).astype(np.float32)
    t = tl.from_numpy(a)
    assert t.at([1, 2, 3]) == pytest.approx(float(a[1, 2, 3]))
    t.set([0, 1, 2], 42.0)
    assert tl.to_numpy(t)[0, 1, 2] == 42.0


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        tl.Tensor([1.0, 2.0, 3.0], [2, 2])


def test_out_of_range_raises():
    with pytest.raises(IndexError):
        tl.zeros([2, 2]).at([2, 0])
