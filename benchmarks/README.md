# Benchmarks

Nothing here yet: benchmarks arrive with Milestone 6.

Planned: `bench_matmul.py` measures matmul GFLOPS (2·n³ / seconds) for n = 128…2048 for each
optimization stage and for NumPy, on the same machine, and writes `results.csv` and a chart.
Every number in this folder must come from a real run; note CPU, core count and compiler.
