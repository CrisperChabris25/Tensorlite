"""Milestone 0 tests: the C++ Tensor builds, binds, and agrees with NumPy."""
import numpy as np
import pytest

import tensorlite as tl

SHAPES = [[5], [2, 3], [2, 3, 4], [4, 1, 3], [2, 3, 4, 5]]


def test_shape_size_and_zeros():
    t = tl.Tensor([2, 3, 4])
    assert t.shape == [2, 3, 4]
    assert t.size() == 24
    assert t.data == [0.0] * 24


@pytest.mark.parametrize("shape", SHAPES)
def test_strides_match_numpy(shape):
    a = np.zeros(shape, dtype=np.float32)
    # NumPy strides are in bytes; ours are in elements.
    assert tl.Tensor(shape).strides == [s // a.itemsize for s in a.strides]


def test_strides_of_empty_tensor_follow_pytorch():
    # Libraries disagree here (NumPy: all 0; PyTorch: treat a 0 dim as 1). We follow
    # PyTorch so strides stay nonzero (0 will mean "broadcast" from Milestone 2).
    assert tl.Tensor([3, 0, 2]).strides == [2, 2, 1]
    assert tl.Tensor([3, 0, 2]).size() == 0


def test_at_and_set_match_numpy_layout():
    shape = [2, 3, 4]
    t = tl.Tensor(shape)
    ref = np.zeros(shape, dtype=np.float32)
    rng = np.random.default_rng(0)
    for _ in range(10):
        idx = [int(rng.integers(d)) for d in shape]
        v = float(rng.standard_normal())
        t.set(idx, v)
        ref[tuple(idx)] = v
        assert t.at(idx) == pytest.approx(v)
        assert t.offset(idx) == np.ravel_multi_index(idx, shape)
    np.testing.assert_allclose(tl.to_numpy(t), ref)


def test_negative_dim_raises():
    with pytest.raises(ValueError):
        tl.Tensor([2, -1])


def test_out_of_range_raises():
    with pytest.raises(IndexError):
        tl.Tensor([2, 2]).at([2, 0])
    with pytest.raises(IndexError):
        tl.Tensor([2, 2]).at([0])


@pytest.mark.skip(reason="Milestone 2: needs a Tensor-from-data constructor (from_numpy)")
def test_numpy_roundtrip():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(tl.to_numpy(tl.from_numpy(a)), a)


@pytest.mark.skip(reason="Milestone 2: zeros/ones/fill constructors")
def test_ones_values():
    assert all(v == 1.0 for v in tl.ones([3, 2]).data)
