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

## starting results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64, non-causal. median latency:

| kernel | 900 mhz, median of three runs | normal boost, one run |
|---|---:|---:|
| naive | 14.530 ms | 6.944 ms |
| fa1 | 71.524 ms | 34.060 ms |
| fa2 | 11.924 ms | 8.513 ms |

the fa2 fixed-clock medians span 0.013%. all four test targets and sanitizer
tools passed; leak checks reported zero bytes leaked. the naive softmax needed
a synchronization fix. fa2 is unchanged. clock policy changes the ranking,
so fixed-clock and boost timings are separate references.

fa2 takes 17.9% less time than naive at 900 mhz, but 22.6% more time in the
single normal-boost run. it is not consistently faster yet. naive is also a
scalar implementation, so this is not a comparison with optimized library attention.

the fa2 baseline already has tiled online softmax, final-only normalization,
parallel query blocks, and sliced-q warp ownership. it does not use tensor cores,
and source arrays still generate local-memory traffic. next are register placement,
less duplicated softmax work, and tile/layout tuning. tensor cores require a
separate precision baseline. the design follows section 3 of the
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

## record a change

keep entries short, use a descriptive heading, and include a chart or screenshot:

```powershell
python scripts/record_optimization.py --label my-run --baseline old-run `
  --summary "remove runtime array indexing" --why "measured result and decision" `
  --picture results/my-run/nsight-memory.png
```

the results log, experiment notes, and raw artifacts stay local and are ignored
by git. repeat measurements before accepting a change; validate retained changes
under normal boost before making final performance claims.

## commits

use caveman-style conventional commits: lower case, imperative, and intent only.
aim for 50 characters; the limit is 72. omit the final period. add a body when
needed for the reason, breaking changes, security fixes, migrations, or reverts.

```text
fix: prevent naive softmax races
```

enable the repo hooks:

```powershell
git config --local core.hooksPath .githooks
```

the hooks check staged whitespace and commit subjects. run gpu checks explicitly
before committing; the hooks do not launch benchmarks.
