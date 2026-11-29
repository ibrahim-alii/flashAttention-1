# flashattention cuda

forward-only fp32 attention in cuda c++17. the project contains scalar
implementations of naive attention, flashattention-1, and flashattention-2.

## kernels

- `src/naive_attention.cu`: materialized scores, softmax, and the output product.
- `src/flash_attention_v1.cu`: tiled attention with online softmax.
- `src/flash_attention_v2.cu`: query-parallel attention with sliced-q warps.
- `src/main.cu`: correctness checks, timing, and csv output.

fa2 supports head dimensions 32, 64, and 128. the kernels support causal masking
and partial tiles. backward attention, dropout, attention bias, and mixed
precision are outside the current scope.

## results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64, non-causal. each value is the
median of three run medians, with 30 warmups and 100 timed iterations per run:

| kernel | 900 mhz | normal boost |
|---|---:|---:|
| naive | 14.525 ms | 6.807 ms |
| fa1 | 71.524 ms | 33.738 ms |
| fa2 baseline | 11.951 ms | 8.505 ms |
| fa2 with register residency | 7.406 ms | 3.582 ms |

register residency and compile-time specialization reduce fa2 latency by 38.0%
at 900 mhz and 57.9% under normal boost against the original fa2 executable.
baseline and candidate runs alternate order; boost uses automatic clocks and
is a separate comparison. unchanged naive/fa1 rows come from the candidate runs.

effective throughput rises from 179.69 to 289.96 gflop/s at 900 mhz, and from
252.49 to 599.56 gflop/s under normal boost. this counts the two matrix products
and divides by total kernel time, including softmax and reductions.

specializing d=32/64/128 and unrolling array accesses eliminates fa2 local-memory
loads and stores in the captured d=64 case. registers per thread increase from
56 to 80 and achieved occupancy falls from 65.84% to 49.28%; latency still improves.
the fixed-clock candidate medians span 0.097%. all four test targets, 54 additional
boundary cases, and all four sanitizer tools pass; leak checks report zero bytes leaked.

the original fa2 baseline already has tiled online softmax, final-only
normalization, parallel query blocks, and sliced-q warp ownership. next are
less duplicated softmax work and tile/layout tuning. tensor cores require a
separate precision baseline. these are scalar kernels, not optimized library
baselines. the design follows section 3 of the
[fa2 paper](https://tridao.me/publications/flash2/flash2.pdf); proposed changes
still need measured results.

## build and test

use visual studio 2022 build tools, the windows sdk, the cuda toolkit, and an
nvidia gpu. run from developer powershell. tests require cuda-enabled pytorch
and numpy. the default target is sm_86; adjust `CMAKE_CUDA_ARCHITECTURES` for
another gpu.

```powershell
cmake --preset default
cmake --build --preset default
ctest --preset default
```

tests compare outputs with a double-precision cpu reference and pytorch math
sdpa. when compute sanitizer is installed, ctest also checks the naive softmax
for shared-memory races.

## benchmark

the headline case is fp32, b=4, h=8, n=512, d=64, non-causal, with 30 warmups
and 100 timed iterations. the full suite includes other lengths, causal
attention, and d=128 as regression checks.

run the suite from administrator developer powershell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 my-run
python scripts/compare.py old-run my-run
```

the script builds, requires tests to pass, requests a 900 mhz sm clock, and
records clock telemetry. use `-ClockMHz` for a different target and establish
a new reference afterward. automatic clocks are restored when the run exits.
comparisons reject mismatched environments, incomplete suites, duplicate
cases, and clock samples outside the accepted range.

each run saves csv data, test output, environment details, and source/binary
hashes under `results/<label>/`. timings use cuda events and exclude allocation
and host/device copies. median, minimum, p90, and effective gflop/s are recorded.

## profile

the fa2 preset captures one n=512, d=64 launch after 30 warmups. use the same
clock policy when comparing profiles:

```powershell
nvidia-smi --lock-gpu-clocks=900,900
if ($LASTEXITCODE -ne 0) { throw "clock lock failed" }
try { cmake --build --preset profile-fa2 }
finally { nvidia-smi --reset-gpu-clocks }
ncu-ui flash_v2_report.ncu-rep
```

archive an existing report before another capture. use benchmark timings for
latency comparisons and nsight counters to inspect the work performed.
