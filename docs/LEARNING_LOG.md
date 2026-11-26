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
