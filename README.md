# flashattention cuda

forward-only fp32 attention in cuda c++17. the project contains scalar
implementations of naive attention, flashattention-1, and flashattention-2.

## kernels

- `src/naive_attention.cu`: materialized scores, softmax, and the output product.
- `src/flash_attention_v1.cu`: tiled attention with online softmax.
- `src/fa2/*.cu`: cumulative fa2 stages with query-parallel, sliced-q warps.
- `src/main.cu`: correctness checks, timing, and csv output.

fa2 supports head dimensions 32, 64, and 128. the kernels support causal masking
and partial tiles. backward attention, dropout, attention bias, and mixed
precision are outside the current scope.

## results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64, non-causal. each value is the
median of three run medians, with 30 warmups and 100 timed iterations per run:

| implementation | 900 mhz, ms | 900 mhz, gflop/s | boost, ms | boost, gflop/s |
|---|---:|---:|---:|---:|
| naive | 14.525 | 147.84 | 6.807 | 315.50 |
| fa1 | 71.524 | 30.02 | 33.738 | 63.65 |
| original fa2 | 11.951 | 179.69 | 8.505 | 252.49 |
| fa2 with register residency | 7.406 | 289.96 | 3.582 | 599.56 |
| fa2 with online-softmax update | 7.365 | 291.60 | 3.542 | 606.29 |
| fa2 with register tiling | 6.191 | 346.87 | 2.977 | 721.47 |

baseline and candidate runs alternate order. boost uses automatic clocks and is
a separate comparison. each optimization's gain uses fresh paired controls from
the previous accepted version. effective gflop/s counts the two matrix products and
divides by total kernel time, including softmax and reductions. these are scalar
implementations, not optimized library baselines.

## optimizations

| change | what it does | result |
|---|---|---|
| multi-head parallelism | run batch, heads, and query tiles across the grid | present in the original baseline |
| warp partitioning | give each warp independent query rows with shared k/v tiles | present in the original baseline; extended by stage 03 |
| register residency and compile-time specialization, including s in registers | keep score tiles and other fragments in registers through specialization and unrolled indexing | accepted; 38.0% less time at 900 mhz, 57.9% under boost versus original fa2 |
| online-softmax update | use the updated running maximum directly, removing a separate tile rescale while preserving masked-tile handling | accepted; 0.51% less time at 900 mhz, 1.12% under boost versus register residency |
| 2d register tiling | reuse key/value loads across two query rows per warp | accepted; 15.85% less time at 900 mhz, 16.52% under boost versus the softmax update |
| causal tile skipping | skip fully future tiles before loading k/v or computing scores | planned; causal workloads only; gain unmeasured |
| double buffering | overlap the next k/v tile load with computation on the current tile | planned experiment; extra shared memory and synchronization; gain unmeasured |

register residency removes local loads/stores in the captured d=64 case.
registers per thread rise from 56 to 80 and achieved occupancy falls from 65.84%
to 49.28%; latency still improves. the fixed-clock medians span 0.097%. all four
test targets, 54 boundary cases, and four sanitizer tools pass; leak checks report
zero bytes leaked.

the softmax update is a small gain. its paired fixed-clock baseline is 7.403 ms;
the updated version is 7.365 ms. d=64 regression cases improve, while the d=128
row is 0.2% slower in the full suite. it passes all four test targets, including
51 pytorch comparisons, plus 54 boundary cases and all four sanitizer tools.
a lane-sharing softmax trial was slower and was not retained.

register tiling uses two query rows per warp and eight warps per block. measured
shared-load instructions halve from 33.55 million to 16.78 million. registers per
thread rise from 79 to 128 and occupancy falls from 49.29% to 32.96%; all six
regression timings improve. correctness, boundary, sanitizer, and leak checks pass.

s in registers is part of stage 01, not an additional measured speedup.
the original baseline used source arrays that generated local-memory traffic.

the original fa2 baseline already has tiled online softmax, final-only
normalization, parallel query blocks, and sliced-q warp ownership. the design
follows section 3 of the [fa2 paper](https://tridao.me/publications/flash2/flash2.pdf).
tensor-core acceleration requires a separate precision baseline.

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

## fa2 stages

each file is a complete kernel based on the previous accepted stage. earlier
stages remain available for comparisons; the default build uses stage 03.

| stage | kernel file | added change |
|---|---|---|
| 00 | `src/fa2/00_baseline.cu` | original scalar fa2 |
| 01 | `src/fa2/01_register_residency.cu` | stage 00 plus register residency |
| 02 | `src/fa2/02_online_softmax.cu` | stage 01 plus the softmax update |
| 03 | `src/fa2/03_register_tiling.cu` | stage 02 plus two query rows per warp |

build a stage in its own directory, then use the same tests and run options:

```powershell
cmake --preset default -B build/stages/01 -DFA2_STAGE=01_register_residency
cmake --build build/stages/01 --config Release
ctest --test-dir build/stages/01 -C Release --output-on-failure
build/stages/01/Release/flashattn.exe --variant flash_v2 --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 100
```

`flash_v2` runs the selected stage. configure and program output name the stage;
naive attention, fa1, and the six-case benchmark suite stay the same. stage
selection changes no kernel arithmetic, allocations, or synchronization.

the controlled benchmark script also accepts `-Fa2Stage`, for example
`powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 registers -Fa2Stage 01_register_residency`.
it records the stage with each run. omitting the option selects stage 03.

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
