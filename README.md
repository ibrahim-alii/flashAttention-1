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
| fa2 with causal tile skipping | 6.205 | 346.06 | 3.003 | 715.02 |
| fa2 with async staging and double buffering | 5.816 | 369.26 | 2.760 | 778.07 |
| fa2 with warp all-reduce | 5.218 | 411.53 | 2.489 | 862.89 |

baseline and candidate runs alternate order. boost uses automatic clocks and is
a separate comparison. each optimization's gain uses fresh paired controls from
the previous accepted version. effective gflop/s counts the two matrix products and
divides by total kernel time, including softmax and reductions. these are scalar
implementations, not optimized library baselines.

causal results use the same fp32 b=4 h=8 d=64, with n=2048, 10 warmups,
and 20 timed iterations. values are medians of three run medians:

| implementation | 900 mhz, ms | 900 mhz, gflop/s | boost, ms | boost, gflop/s |
|---|---:|---:|---:|---:|
| fa2 stage 03 | 92.626 | 185.47 | 51.324 | 334.73 |
| fa2 stage 04, causal tile skipping | 48.962 | 350.89 | 27.054 | 635.01 |
| fa2 stage 05, async staging and double buffering | 45.745 | 375.56 | 24.845 | 691.48 |
| fa2 stage 06, warp all-reduce | 41.034 | 418.67 | 22.474 | 764.44 |

stage 04 takes 47.14% less time at fixed clocks and 47.29% under automatic
boost. causal gflop/s counts useful triangular work. its paired non-causal
changes are -0.07% at fixed clocks and +0.24% under boost, with overlapping
boost run ranges; no material non-causal gain is claimed.

stage 05 improves both modes: 6.31% less non-causal time at fixed clocks and
7.85% under boost; causal gains are 6.57% and 7.91%. these use fresh paired
stage 04 controls.

stage 06 removes one broadcast per score using a butterfly warp all-reduce.
non-causal time falls 10.30% at fixed clocks and 10.17% under boost;
causal time falls 10.28% and 9.47%, against fresh stage 05 controls.

## optimizations

### already in the original baseline

| feature | what it does |
|---|---|
| fused, tiled attention | avoid storing full n by n score and probability matrices in global memory |
| online softmax | maintain the running maximum and sum across tiles |
| final-only normalization | divide accumulated output by the final sum once |
| multi-head parallelism | run batch and heads across the grid |
| query-block parallelism | split each head across independent query tiles |
| warp partitioning | give warps separate query rows while sharing k/v tiles |
| coalesced k/v loads | load adjacent elements cooperatively into shared memory |

these features were present before stage 01; no isolated speedup is claimed for
each one. the design follows section 3 of the
[fa2 paper](https://tridao.me/publications/flash2/flash2.pdf).

### accepted changes

all stages are cumulative. time reductions use fresh paired measurements against
the previous stage, so they can differ from ratios of the rounded results above.

| stage | change | what it does | measured workload | less time at 900 mhz | less time under boost |
|---|---|---|---|---:|---:|
| 01 | register residency and compile-time specialization | keep s and other fragments in registers with constant indexing and unrolling | non-causal n=512 | 38.0% | 57.9% |
| 02 | online-softmax simplification | use the updated running maximum directly and remove a separate tile rescale | non-causal n=512 | 0.51% | 1.12% |
| 03 | 2d register tiling and block-size tuning | reuse k/v reads across two query rows per warp, with eight warps per block | non-causal n=512 | 15.85% | 16.52% |
| 04 | causal tile skipping | skip fully future k/v tiles before loading or computing them | causal n=2048 | 47.14% | 47.29% |
| 05 | async k/v staging and double buffering | use 16-byte async copies; two buffers for d=32/64, one for d=128 | non-causal n=512 | 6.31% | 7.85% |
| 05 | same kernel with causal masking | preserve stage 04 tile skipping while changing k/v staging | causal n=2048 | 6.57% | 7.91% |
| 06 | warp all-reduce | replace reduction plus broadcast with a five-step butterfly sum | non-causal n=512 | 10.30% | 10.17% |
| 06 | warp all-reduce | replace reduction plus broadcast with a five-step butterfly sum | causal n=2048 | 10.28% | 9.47% |

s in registers belongs to stage 01. the original source arrays generated local
loads/stores; these disappear in the captured d=64 case. registers per thread
rise from 56 to 80 and occupancy falls from 65.84% to 49.28%; latency improves.

the softmax update gives a small gain on the headline case. its d=128 regression
case is 0.2% slower. a separate lane-owned softmax trial was slower and rejected.

register tiling halves measured shared-load instructions from 33.55 million to
16.78 million. registers rise from 79 to 128 and occupancy falls from 49.29% to
32.96%; all six regression timings improve.

causal tile skipping reduces measured shared-load instructions by 49.22% in
the causal n=2048 profile. register counts and local-memory traffic are unchanged.

async staging reduces d=64 global-load requests from 2.13 million to 0.56
million with the same logical k/v bytes. d=64 keeps 128 registers and zero
local traffic. d=128 uses one buffer after two buffers regressed; its 24-byte
spill frame is retained because the full-suite guard improves by 8.76%.

warp all-reduce reduces headline shuffle instructions from 50.33 million to
41.94 million, with the same fp32 precision, warp ownership, and shared loads.
register counts and compiler spill frames stay unchanged; d=128 retains its
24-byte spill frame and improves in the regression suite.

accepted stages pass cpu-reference and pytorch checks, boundary cases, and
sanitizer checks. allocation and benchmark leak checks report zero bytes leaked.

### planned experiments

| change | purpose and status |
|---|---|
| tensor cores using wmma/mma | accelerate both matrix products; separate fp16/bf16 or tf32 accuracy and performance baseline required |
| shared-memory layout changes | address measured bank conflicts or access inefficiencies if present |
| handwritten ptx | address a specific generated-code problem if one is identified |

k/v vectorized async copies and double buffering are included in stage 05.
remaining planned gains are unmeasured; stage 06 is the latest accepted kernel.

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
stages remain available for comparisons; the default build uses stage 06.

| stage | kernel file | added change |
|---|---|---|
| 00 | `src/fa2/00_baseline.cu` | original scalar fa2 |
| 01 | `src/fa2/01_register_residency.cu` | stage 00 plus register residency |
| 02 | `src/fa2/02_online_softmax.cu` | stage 01 plus the softmax update |
| 03 | `src/fa2/03_register_tiling.cu` | stage 02 plus two query rows per warp |
| 04 | `src/fa2/04_causal_tile_skipping.cu` | stage 03 plus skipping fully future causal tiles |
| 05 | `src/fa2/05_double_buffering.cu` | stage 04 plus async k/v staging with per-dimension buffer counts |
| 06 | `src/fa2/06_warp_all_reduce.cu` | stage 05 plus butterfly reduction without a separate broadcast |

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
it records the stage with each run. omitting the option selects stage 06.

## benchmark

the headline case is fp32, b=4, h=8, n=512, d=64, non-causal, with 30 warmups
and 100 timed iterations. the full suite includes other lengths, causal
attention, and d=128 as regression checks.

run the suite from administrator developer powershell:

```powershell
try {
  nvidia-smi --lock-memory-clocks=7001,7001
  if ($LASTEXITCODE -ne 0) { throw "memory clock lock failed" }
  powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 my-run
} finally { nvidia-smi --reset-memory-clocks }
python scripts/compare.py old-run my-run
```

the script builds, requires tests to pass, requests a 900 mhz sm clock, and
records clock telemetry. memory is locked separately at 7001 mhz on the recorded
gpu to prevent state changes between cases. automatic-boost validation resets
both locks. use `-ClockMHz` for a different core target and establish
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
try {
  nvidia-smi --lock-memory-clocks=7001,7001
  if ($LASTEXITCODE -ne 0) { throw "memory clock lock failed" }
  nvidia-smi --lock-gpu-clocks=900,900
  if ($LASTEXITCODE -ne 0) { throw "core clock lock failed" }
  cmake --build --preset profile-fa2
} finally {
  nvidia-smi --reset-gpu-clocks
  nvidia-smi --reset-memory-clocks
}
ncu-ui flash_v2_report.ncu-rep
```

archive an existing report before another capture. use benchmark timings for
latency comparisons and nsight counters to inspect the work performed.
