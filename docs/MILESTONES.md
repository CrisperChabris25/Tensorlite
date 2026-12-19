# Milestones

Each milestone ends when its **acceptance criteria** pass in CI. Learn the concepts first;
the resources are the ones from the roadmap.

## 0. Build pipeline ✅
C++ static library → pybind11 module → Python package; pytest and GoogleTest; GitHub Actions.
- [x] `pip install -e .` builds the core
- [x] Python and C++ tests pass in CI
- [x] Python API: `Tensor(data, *, requires_grad)` from lists/NumPy (copied, float32), `zeros`/`ones`,
      `shape`/`ndim`, `numpy()`, NumPy-style `repr`; C++ exceptions map to ValueError/IndexError

## 1. Warm-up: scalar autograd (pure Python)
**Learn:** chain rule, computation graphs, topological sort.
**Resource:** Karpathy, "The spelled-out intro to neural networks and backpropagation" (micrograd).
- [ ] `examples/micrograd_scalar.py`: a `Value` class with +, *, tanh/relu, `backward()`
- [ ] Train a tiny MLP on a toy dataset; loss goes down
- [ ] Gradients match PyTorch on 3 small expressions

## 2. Tensor core: views and broadcasting
**Learn:** strides, views vs copies, broadcasting rules.
**Resources:** Edward Yang, "PyTorch internals"; NumPy docs on broadcasting and strides.
- [ ] `reshape` (view when contiguous), `transpose`/`permute` (view by swapping strides), `contiguous()`
  - [x] `transpose(dim0, dim1)` (a view), `is_contiguous()`, `contiguous()`
  - [ ] `permute`, `reshape`
- [x] `to_vector()` walks strides (works on non-contiguous views)
- [ ] Element-wise `add, sub, mul, div, neg, exp, log, relu` with broadcasting
  - [x] Shared storage (`shared_ptr` + `storage_offset`) so views can share one buffer
  - [x] `broadcast_shapes` (NumPy rules) and `expand()`: a stride-0 view, no copy, matches `np.broadcast_to`
  - [x] `add` / `operator+`: expand both inputs, then one strided odometer loop (non-contiguous inputs OK)
  - [x] `mul` / `operator*` (shares add's broadcast loop)
  - [x] `relu` (one-input `unary_map` loop; any strides)
  - [ ] `sub, div, neg, exp, log`
- [ ] Python operators (`+ - * /`) bound; results match NumPy on randomized shapes (incl. broadcasting)
  - [x] `+` bound; matches NumPy on 34 shape pairs (22 broadcasting), incompatible shapes raise `ValueError`
  - [x] `*` bound; matches NumPy on the same 34 shape pairs
  - [ ] `- /`

## 3. Reductions and matmul
**Learn:** reduction over an axis, keepdim; matrix multiply loop structure.
- [ ] `sum`, `mean`, `max` over all elements or one axis (`keepdim`)
  - [x] `sum`, `mean`: one axis (dropped) or all elements (0-dim result); one loop over a set of axes
  - [ ] `max`
  - [x] `keepdim` for `sum(t, axes, keepdim)` (used by autograd's `sum_to`)
  - [ ] `keepdim` for `mean`/`max`
- [ ] Naive `matmul` for 2-D (and batched 3-D) tensors
  - [x] 2-D, any strides (transposed views work), `@` in Python
  - [ ] batched 3-D
- [ ] All match NumPy to 1e-5 on random inputs
  - [x] `matmul` (incl. transposed input), `sum`, `mean` (every axis, negative axis, full) on 1-D/2-D/3-D

## 4. Autograd
**Learn:** reverse-mode autodiff on tensors; gradient of broadcasting (sum over broadcast dims).
- [x] Each op records a node with its inputs and a backward function (add, mul, matmul, sum, mean)
- [x] `backward()` does reverse topological order and accumulates `.grad`
- [ ] Finite-difference gradient check for every op
  - [x] add, mul (incl. `x*x`), matmul, sum, mean (full and per-axis), broadcast add, a Linear+sum chain
  - [x] relu (finite differences away from 0; vs torch.relu)
  - [ ] views (transpose/expand) as differentiable ops; future ops (sub, div, exp, log, max, ...)
- [ ] Gradients match PyTorch to ~1e-5 on random graphs
  - [x] Python autograd API: `requires_grad`, `grad` (None until set), `is_leaf`, `backward(seed)`, `detach`
  - [x] Matches PyTorch (rtol=atol=1e-5) on 5 fixed small graphs: matmul, broadcast mul, mean axis/all,
        Linear+sum chain; random seeds in 3 of them
  - [ ] randomly generated graphs (random op sequences and shapes)

## 5. Training
- [x] `nn.Linear`, `nn.ReLU`, `nn.Sequential`, softmax cross-entropy (numerically stable)
  - [x] `nn.Module`, `nn.Linear` (weight stored (in, out), PyTorch init), `nn.ReLU`, `nn.Sequential`;
        forward and grads match `torch.nn` (Linear alone and a 2-layer MLP)
  - [x] softmax cross-entropy: fused C++ op (log-sum-exp, grad = (softmax - onehot)/N), stable at
        |logits| ~ 1e4, matches torch at 1e-5; `nn.cross_entropy` / `nn.CrossEntropyLoss`
- [x] `optim.SGD`, `optim.Adam`, `zero_grad()` (in-place C++ kernels, no graph; Adam matches
      `torch.optim.Adam` at 1e-5 over 5 steps); `examples/train_xor.py` solves XOR on 20/20 test seeds
- [ ] `examples/train_mnist.py` reaches ~98% test accuracy (record time and hardware)

## 6. Performance
**Learn:** caches, loop order, tiling, OpenMP, SIMD.
**Resource:** Simon Boehm, "Fast multi-threaded matrix multiplication on CPU".
- [ ] `benchmarks/bench_matmul.py` measures GFLOPS for sizes 128-2048
- [ ] Versions: naive → loop reorder (i-k-j) → tiled → OpenMP → SIMD
- [ ] Chart of GFLOPS per version vs NumPy, committed to benchmarks/

## 7. Write-up
- [ ] docs/DESIGN.md covers storage/views, broadcasting, autograd, performance choices
- [ ] README results section with real numbers and charts
- [ ] Resume bullet drafted from the real numbers

## Stretch
CUDA backend · conv2d · a tiny transformer trained on text
