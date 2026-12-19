# Learning log

Short, honest entries: what was built, what was learned, what went wrong.

## 2026-11-23 · Milestone 0
- Set up the repo: CMake static library, pybind11 module, scikit-build-core packaging,
  pytest + GoogleTest, GitHub Actions.
- Learned: row-major strides (`{2,3,4}` → `{12,4,1}`); pybind11 turns C++ exceptions into
  Python ones (`invalid_argument` → `ValueError`, `out_of_range` → `IndexError`).

## 2026-11-25 · Milestone 0, part 2: strides and indexing
- Rebuilt Tensor from scratch (shape, data, size) and added row-major `strides`, `offset(idx)`
  and `at(idx)` (by reference, with a const overload), bound to Python as `at`/`set`.
- Learned: element [i, j] of a {2,3} tensor lives at i*3 + j; a stride loop over `size_t`
  can't use `k >= 0`, so count k from n down to 1 and touch k-1. Empty tensors: NumPy and
  PyTorch disagree on strides; we follow PyTorch (0 dim counts as 1) to keep strides nonzero.
- Went wrong: ctest and pytest hung in `read()` because ~/Documents syncs to iCloud and
  .venv/build lived inside it; fixed by moving them to `*.nosync` folders behind symlinks.

## 2026-12-18 · Milestone 5, part 1: ReLU and Linear layers
- Built `relu` in C++ on a new one-input `unary_map` loop (backward = grad * (x > 0)), and
  `tl.nn` in Python: `Module`, `Linear`, `ReLU`, `Sequential`, all matching `torch.nn`.
- Learned: relu's Jacobian is diagonal, so its VJP is an element-wise mask; gradient at 0
  is a convention (0, like PyTorch). Finite differences only work away from the kink.
  Linear stores weight as (in, out) because transpose isn't differentiable yet.
- Went wrong: my expected "0 skipped" was off: the micrograd test skips because Milestone 1
  was never written, not because of torch. Still open.

## 2026-12-18 · Milestone 5, part 2: softmax cross-entropy
- Built a fused C++ `cross_entropy(logits, targets)` (0-dim mean loss) with log-sum-exp,
  plus `nn.cross_entropy` / `nn.CrossEntropyLoss`; matches torch on loss, grads and an MLP.
- Learned: subtracting the row max makes every exponent <= 0 (no overflow) and cancels out
  exactly; d/dx logsumexp = softmax, so the gradient is softmax - onehot, rows summing to 0.
- Surprise: at |logits| ~ 1e4 we match torch bit-for-bit, because softmax underflows to an
  exact one-hot and the loss is one float subtraction. The hard float32 regime is moderate logits.

## 2026-12-18 · Milestone 5, part 3: SGD, Adam, XOR
- Built `zero_grad`/`has_grad`, in-place C++ `sgd_step_`/`adam_step_` (no graph), and
  `tl.optim.SGD`/`Adam`; Adam matches torch.optim.Adam over 5 steps; an MLP solves XOR.
- Learned: updates must be in-place (every handle shares the storage) and outside autograd
  (an update isn't part of the function being differentiated). Adam's bias correction makes
  step 1 exactly lr*sign(g).
- Went wrong: hyperparameters as float32 made 1 - 0.999 off by 1.3e-5 relative; the hand test
  caught it, fixed by taking them as double like PyTorch. Dead ReLUs are real: XOR with 2
  hidden units solves only 27/100 seeds, 16 units 100/100.
