# Learning log

Short, honest entries: what was built, what was learned, what went wrong.

## 2026-11-23 · Milestone 0
- Set up the repo: CMake static library, pybind11 module, scikit-build-core packaging,
  pytest + GoogleTest, GitHub Actions.
- Learned: row-major strides (`{2,3,4}` → `{12,4,1}`); pybind11 turns C++ exceptions into
  Python ones (`invalid_argument` → `ValueError`, `out_of_range` → `IndexError`).
