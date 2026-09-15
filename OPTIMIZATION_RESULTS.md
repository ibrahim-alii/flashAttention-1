# Optimization Results

This is the readable history of kernel changes and their measurements. The raw,
machine-readable source of truth is `results/bench.csv`; every entry here must
name the matching CSV label and state both the measured result and why it
changed.

## Rules for a trustworthy entry

1. Run `ctest --preset default` before benchmarking.
2. Use the fixed suite through `scripts/bench.ps1 <label>` so every variant,
   shape, warmup count, and iteration count match.
3. Record the run with `scripts/record_optimization.py`. Its optional baseline
   label calculates deltas only when the GPU, CUDA version, shapes, and sample
   counts match.
4. Treat a performance regression as useful data: record it and explain the
   likely bottleneck instead of discarding it.

## Current status — 2026-09-14

**Change:** FA2 baseline added (sliced-Q work partitioning, FP32 scalar math).

**Correctness:** `ctest --preset default` passed 2/2 tests: CPU-reference tests
and independent PyTorch math-SDPA validation. The kernels were also checked on
ragged causal inputs including `N=257, d=64` and `N=97, d=32`.

**Quick diagnostic sample (not a locked formal suite run):** RTX 3060 Laptop
GPU, sm_86, CUDA 13.3; `B=4 H=8 N=512 d=64`, non-causal, 3 warmups / 10 timed
iterations.

| Variant | Median | Min | P90 | Throughput |
|---|---:|---:|---:|---:|
| naive | 12.399 ms | 11.974 ms | 12.818 ms | 173.20 GFLOP/s |
| flash_v1 | 51.235 ms | 50.389 ms | 54.473 ms | 41.91 GFLOP/s |
| flash_v2 | 72.350 ms | 71.526 ms | 72.621 ms | 29.68 GFLOP/s |

**Why naive is currently faster:** this is a real materialized-score naive
implementation, but its 16x16 `QK^T` and `PV` kernels launch many blocks and
keep the GPU occupied. At this shape its score matrix is only 32 MiB. FA1 uses
one 32-thread block per batch/head and therefore has poor occupancy; FA2 makes
more blocks but still uses scalar dot products, repeated warp reductions, and
re-stages K/V per query tile. Neither Flash kernel uses Tensor Cores,
vectorized memory access, asynchronous copies, or tuned tiles. Flash's memory
advantage is present, but its optimized-performance advantages are not yet.

**Formal suite status:** pending re-baseline. The existing `results/bench.csv`
uses the previous CSV schema and must not be compared with the current suite.
`scripts/bench.ps1 <label>` archives it as `.legacy` and creates the new data.

## Next entry template

The recorder appends this automatically after a labeled suite run:

```text
powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 fa2-tile-16
python scripts/record_optimization.py --label fa2-tile-16 --baseline fa2-baseline \
  --summary "Changed FA2 query tile from 8 to 16 rows." \
  --why "Expected fewer K/V reloads and more useful work per block; verify occupancy and register pressure."
```

