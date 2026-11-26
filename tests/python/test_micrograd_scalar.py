"""Milestone 1: scalar autograd (examples/micrograd_scalar.py) checked against PyTorch.

Expected API of examples/micrograd_scalar.py:
    Value(data)            wraps a Python float; has .data and .grad (starts at 0.0)
    a + b, a * b           Value with Value, Value with a Python number, either side
    a.tanh(), a.relu()     return new Values
    out.backward()         fills .grad of every Value that out depends on
    train(steps) -> list   trains a tiny MLP on a toy dataset, returns the loss per step
"""
import importlib.util
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_PATH = Path(__file__).resolve().parents[2] / "examples" / "micrograd_scalar.py"
if not _PATH.exists():
    pytest.skip("Milestone 1: examples/micrograd_scalar.py not written yet", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("micrograd_scalar", _PATH)
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)
Value = mg.Value

TOL = 1e-6


def _leaves(*xs):
    """Same inputs as tensorlite Values and as float64 torch leaves."""
    return [Value(x) for x in xs], [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]


def _check(fn, *inputs):
    ours, theirs = _leaves(*inputs)
    out = fn(*ours)
    ref = fn(*theirs)
    out.backward()
    ref.backward()
    assert math.isclose(out.data, ref.item(), abs_tol=TOL), "forward mismatch"
    for i, (v, t) in enumerate(zip(ours, theirs)):
        assert math.isclose(v.grad, t.grad.item(), abs_tol=TOL), f"grad mismatch for input {i}"


# --- the 3 acceptance expressions -------------------------------------------------

def test_expr1_linear_neuron():
    # w1*x1 + w2*x2 + b, then tanh: one neuron.
    _check(lambda x1, x2, w1, w2, b: (x1 * w1 + x2 * w2 + b).tanh(),
           2.0, 0.0, -3.0, 1.0, 6.8813735870195432)


def test_expr2_reused_nodes():
    # a and d are used several times: gradients must ACCUMULATE (+=), not overwrite.
    def f(a, b):
        d = a * b
        e = d * d + a
        return (e * a + d).tanh() * e
    _check(f, 0.3, -0.7)


def test_expr3_relu_and_constants():
    # Python numbers on both sides; one relu active, one inactive (gradient 0).
    def f(a, b, c):
        active = (a * 2.0 + b * -3.0 + 1.0).relu()
        dead = (b * 4.0 + -10.0).relu()
        return active * c + 3.0 * dead + (b * b).tanh() + a
    _check(f, 1.5, 0.5, -2.0)


# --- extra edge cases ---------------------------------------------------------------

def test_same_value_twice_in_one_op():
    a = Value(3.0)
    (a + a).backward()
    assert a.grad == pytest.approx(2.0)
    b = Value(3.0)
    (b * b).backward()
    assert b.grad == pytest.approx(6.0)


def test_grad_starts_at_zero_and_output_grad_is_one():
    a = Value(-1.0)
    assert a.grad == 0.0
    out = a.tanh()
    out.backward()
    assert out.grad == pytest.approx(1.0)


def test_training_loss_goes_down():
    losses = mg.train(steps=50)
    assert len(losses) == 50
    assert losses[-1] < 0.5 * losses[0]
