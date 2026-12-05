# tensorlite

[![CI](https://github.com/CrisperChabris25/tensorlite/actions/workflows/ci.yml/badge.svg)](https://github.com/CrisperChabris25/tensorlite/actions/workflows/ci.yml)

A small deep-learning framework built from scratch to understand what PyTorch does
under the hood: a **C++ tensor core** (strided storage, broadcasting, matmul, autograd)
exposed to **Python via pybind11**, tested against NumPy and PyTorch, and benchmarked.

```python
import numpy as np
import tensorlite as tl

x = tl.from_numpy(np.random.randn(64, 784))
model = tl.nn.Sequential(tl.nn.Linear(784, 128), tl.nn.ReLU(), tl.nn.Linear(128, 10))
loss = tl.nn.cross_entropy(model(x), y)
loss.backward()          # gradients computed by tensorlite's own autograd
```
<sub>The API above is the target (Milestone 5: `nn`, losses, optimizers). What works today is in [Try it](#try-it); see the status table.</sub>

## Status

| Milestone | What it adds | Status |
| --- | --- | --- |
| 0. Build pipeline | C++ library, pybind11 module, pytest + GoogleTest, CI | ✅ done |
| 1. Warm-up: scalar autograd | micrograd-style autograd in pure Python | ⬜ |
| 2. Tensor core | views (reshape, transpose) via strides, element-wise ops with broadcasting | 🟡 shared storage, `expand`, `to_vector`, `add` with broadcasting |
| 3. Reductions + matmul | sum/mean/max, naive matmul, checked against NumPy | 🟡 2-D `matmul`, `sum`/`mean` |
| 4. Autograd | computation graph, `backward()`, finite-difference gradient checks | 🟡 graph + backward for add/mul/matmul/sum/mean; gradchecked in C++, matches PyTorch from Python |
| 5. Training | Linear, ReLU, cross-entropy, SGD, Adam; MNIST to ~98% | ⬜ |
| 6. Performance | loop order, cache tiling, OpenMP, SIMD; GFLOPS vs NumPy | ⬜ |
| 7. Write-up | design doc, benchmark charts, results | ⬜ |

Details and acceptance criteria: [docs/MILESTONES.md](docs/MILESTONES.md).

## Quickstart

```bash
git clone https://github.com/CrisperChabris25/tensorlite.git && cd tensorlite
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"          # builds the C++ core and installs the package
pytest                            # Python tests

# C++ unit tests (GoogleTest)
cmake -S . -B build -DTENSORLITE_BUILD_TESTS=ON && cmake --build build && ctest --test-dir build
```

Requires a C++17 compiler, CMake ≥ 3.18 and Python ≥ 3.10.

The editable install does **not** rebuild C++ automatically: after changing anything in
`src/`, `include/` or `bindings/`, run `pip install -e ".[test]"` again before `pytest`.

## Try it

What works today: tensors from lists or NumPy, broadcasting `+` and `*`, `@`, `sum`/`mean`,
and autograd (checked against PyTorch):

```python
import numpy as np
import tensorlite as tl

A = tl.Tensor(np.random.randn(3, 4), requires_grad=True)   # float64 -> float32 copy
B = tl.Tensor(np.random.randn(4, 5), requires_grad=True)
c = tl.Tensor([0.1, 0.2, 0.3, 0.4, 0.5], requires_grad=True)

loss = (A @ B + c).mean()   # a Linear layer with bias, then a mean "loss" (0-dim tensor)
loss.backward()
print(loss)                 # tensor(...)
print(c.grad)               # ~0.2 each: c[j] is in 3 of the 15 averaged entries, 3/15
print(A.grad.numpy().shape) # (3, 4)
```

## Layout

```
include/tensorlite/   C++ headers (the public interface)
src/                  C++ implementation
bindings/             pybind11 glue: exposes the core as tensorlite._core
python/tensorlite/    Python package (NumPy interop; nn and optim later)
tests/python/         pytest, compared against NumPy / PyTorch
tests/cpp/            GoogleTest unit tests
benchmarks/           speed measurements and results
examples/             runnable scripts (MNIST training lands here)
docs/                 design notes, milestones, learning log
```

## Design in one paragraph

A `Tensor` is a view: a shared pointer to a flat float buffer plus a shape, strides and
an offset. Reshape and transpose create new views without copying; element-wise ops
broadcast by giving size-1 dimensions a stride of 0. Each op records a node (its inputs
and a backward function) so `backward()` can walk the graph in reverse topological order
and accumulate gradients. More in [docs/DESIGN.md](docs/DESIGN.md).

## Results

Coming with Milestones 5 and 6: MNIST accuracy, gradient agreement with PyTorch, and
matmul GFLOPS at each optimization step. See [benchmarks/](benchmarks/).

## Why

Built as a learning project to understand autograd, memory layout and performance
engineering from first principles, the parts of deep learning that frameworks hide.

## License

MIT
