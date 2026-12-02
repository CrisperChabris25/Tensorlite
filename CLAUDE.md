# Working on tensorlite with Claude Code

This is a **learning project**. Christopher is building a deep-learning framework from
scratch to understand it deeply and to be able to explain every line in interviews.
Claude writes the code; Christopher reads it, and Claude explains it until he can.

## Rules

1. **Claude writes all the code**, core included (tensor ops, broadcasting, strides/views,
   matmul, autograd, layers, optimizers, kernels), plus tests, build files, CI and bindings.
   Tests come first or alongside, and everything is run before it is called done.
2. **A rundown after every piece of code:** what it does, why it is written that way
   (design choices, alternatives, edge cases), and how it connects to the rest of the
   project. Pitch it at a math student who knows Python well and is still learning C++.
3. **One milestone at a time** (docs/MILESTONES.md). Don't start the next until the
   current one's acceptance criteria pass. Keep the status table in README.md current.
4. **Verify everything.** Every new op gets a test against NumPy (forward) and, from
   Milestone 4, a finite-difference gradient check and a comparison with PyTorch.
   Run the tests; never claim something works without running it.
5. **Never invent results.** Benchmark numbers and accuracy in README/benchmarks must come
   from real runs on this machine, with the hardware noted.
6. **Teach as you go.** After each completed step, add 2-4 lines to docs/LEARNING_LOG.md
   (date, what was built, what was learned, one thing that went wrong). Keep it honest.
7. **Commits:** small, frequent, message in imperative mood ("Add broadcasting for add/mul").
   Ask before pushing.
8. **End every session with a short quiz** (3-5 questions) on the code written that session.

## Commands

```bash
pip install -e ".[test]"                 # rebuild C++ core + install
pytest -q                                # Python tests
cmake -S . -B build -DTENSORLITE_BUILD_TESTS=ON && cmake --build build && ctest --test-dir build
```

After changing C++ code, re-run `pip install -e ".[test]"` before pytest.
If that hangs fetching build dependencies, the venv already has scikit-build-core and
pybind11, so use `pip install --no-build-isolation -e ".[test]"`.

## Conventions

- C++17, namespace `tensorlite`, float32 only until Milestone 6.
- `.cpp` and test files use `using namespace std;`; headers always spell out `std::`.
  Why: a `using` in a header leaks into every file that includes it, which can cause name
  clashes the includer never asked for; in a .cpp it only affects that one file.
- Headers in include/tensorlite/, implementation in src/, one concept per file
  (tensor, ops, autograd, ...). Throw std::invalid_argument / std::out_of_range for bad input
  (pybind11 maps them to ValueError / IndexError).
- Python side stays thin: nn layers and optimizers in python/tensorlite/, math in C++.
