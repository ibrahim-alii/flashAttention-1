# flashattention cuda

forward-only fp32 attention in cuda c++17. the project contains scalar
implementations of naive attention, flashattention-1, and flashattention-2.

## kernels

- `src/naive_attention.cu`: materialized scores, softmax, and the output product.
- `src/flash_attention_v1.cu`: tiled attention with online softmax.
- `src/fa2/*.cu`: cumulative fa2 stages with query-parallel, sliced-q warps.
- `src/main.cu`: correctness checks, timing, and csv output.

fa2 supports head dimensions 32, 64, and 128. the kernels support causal masking
and partial tiles. backward attention, dropout, attention bias, and fp16/bf16
interfaces are outside the current scope.

## results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64 for both modes. each value is the
median of three run medians, with 30 warmups and 100 timed iterations per run.
headline results use normal boost with automatic core and memory clocks.
controlled 900/7001 mhz comparisons remain in the local detailed results log.

### non-causal

| implementation | boost, ms | boost, gflop/s |
| --- | ---: | ---: |
| naive | 6.857 | 313.19 |
| fa1 | 33.979 | 63.20 |
| original fa2, stage 00 | 8.530 | 251.74 |
| register residency, stage 01 | 3.616 | 593.87 |
| online-softmax update, stage 02 | 3.587 | 598.67 |
| register tiling, stage 03 | 3.006 | 714.29 |
| causal tile skipping, stage 04 | 3.005 | 714.55 |
| async staging and double buffering, stage 05 | 2.774 | 774.15 |
| warp all-reduce, stage 06 | 2.500 | 858.96 |
| base-2 softmax, stage 07 | 2.457 | 874.18 |
| subwarp query tiling, stage 08 | 1.455 | 1475.84 |

### causal

| implementation | boost, ms | boost, gflop/s |
| --- | ---: | ---: |
| naive | 4.229 | 253.90 |
| fa1 | 17.461 | 61.49 |
| original fa2, stage 00 | 8.023 | 133.84 |
| register residency, stage 01 | 3.511 | 305.80 |
| online-softmax update, stage 02 | 3.524 | 304.70 |
| register tiling, stage 03 | 2.888 | 371.77 |
| causal tile skipping, stage 04 | 1.603 | 669.82 |
| async staging and double buffering, stage 05 | 1.472 | 729.25 |
| warp all-reduce, stage 06 | 1.332 | 806.09 |
| base-2 softmax, stage 07 | 1.320 | 813.48 |
| subwarp query tiling, stage 08 | 0.795 | 1351.28 |

stages 00-06 use the matched backfill measurements. stages 07-08 use three fresh
alternating pairs against their preceding stage. all runs interleave the three kernels with
the same counts. the naive/fa1 table rows use the stage 06 runs. these are scalar
implementations, not optimized library baselines.

effective gflop/s divides the two matrix-product operation counts by total
kernel time, including softmax and reductions. causal uses half the dense count.
causal masking does not guarantee less time: stages 00-03 still process future
tiles; stage 04 starts skipping them.

n=2048 causal remains a regression guard at 10 warmups and 20 timed iterations.
its earlier results retain that shape and are separate from these headlines.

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

all stages are cumulative. reductions can differ from ratios of rounded table values.

each timing cell below shows non-causal / causal percentage reductions at n=512.
negative values mean more time; small differences can be run noise. no material
non-causal gain is claimed for tile skipping. the original
acceptance measurements and profiles remain in the local results log.

| stage | change | what it does | less time under boost |
| --- | --- | --- | ---: |
| 01 | register residency and compile-time specialization | keep s and other fragments in registers with constant indexing and unrolling | 57.61% / 56.23% |
| 02 | online-softmax simplification | use the updated running maximum and remove a separate tile rescale | 0.80% / -0.36% |
| 03 | 2d register tiling and block-size tuning | reuse k/v reads across two query rows per warp, with eight warps per block | 16.19% / 18.04% |
| 04 | causal tile skipping | skip fully future k/v tiles before loading or computing them | 0.04% / 44.50% |
| 05 | async k/v staging and double buffering | use 16-byte async copies; two buffers for d=32/64, one for d=128 | 7.70% / 8.15% |
| 06 | warp all-reduce | replace reduction plus broadcast with a five-step butterfly sum | 9.87% / 9.53% |
| 07 | base-2 softmax | fold the exponential base conversion into the score scale | 1.50% / 1.68% |
| 08 | subwarp query tiling | give each 16-lane group two queries and share k/v across more queries per block | 40.66% / 40.12% |

s in registers belongs to stage 01. the original source arrays generated local
loads/stores; these disappear in the captured d=64 case. registers per thread
rise from 56 to 80 and occupancy falls from 65.84% to 49.28%; latency improves.

the softmax update gives a small non-causal gain. matched causal boost is 0.36%
slower, with overlapping repeat ranges. its original d=128 guard was 0.2% slower.
a separate lane-owned softmax trial was slower and rejected.

register tiling halves measured shared-load instructions from 33.55 million to
16.78 million. registers rise from 79 to 128 and occupancy falls from 49.29% to
32.96%; all six regression timings improve.

causal tile skipping reduces shared-load instructions by 46.88% at n=512 and
49.22% in the earlier n=2048 profile. registers and local traffic are unchanged.

async staging reduces d=64 global-load requests from 2.13 million to 0.56
million with the same logical k/v bytes. d=64 keeps 128 registers and zero
local traffic. d=128 uses one buffer after two buffers regressed; its 24-byte
spill frame is retained because the full-suite guard improves by 8.76%.

warp all-reduce reduces non-causal shuffle instructions from 50.33 million to
41.94 million, with the same fp32 precision, warp ownership, and shared loads.
register counts and compiler spill frames stay unchanged; d=128 retains its
24-byte spill frame and improves in the regression suite.

base-2 softmax reduces captured non-causal multiply instructions from
34.37 million to 25.72 million. it preserves tiny weights and keeps the
same register counts and spill frames. six new reference fixtures cover tiny
probabilities multiplied by large values.

subwarp tiling reduces headline shuffles from 41.94 million to
16.78 million. each warp handles four queries; query rows per block
rise from 16 to 32. registers stay at 128 for d=64/128, with compiler spill
frames of 24/88 bytes. the added local traffic is retained because every
measured regression case improves.

accepted stages pass cpu-reference and pytorch checks, boundary cases, and
sanitizer checks. allocation and benchmark leak checks report zero bytes leaked.

### planned experiments

| change | purpose and status |
|---|---|
| tensor cores using wmma/mma | stage 09 qk prototype; output product remains scalar; performance and acceptance pending |
| shared-memory layout changes | address measured bank conflicts or access inefficiencies if present |
| further ptx | address another measured generated-code cost if identified |

k/v vectorized async copies and double buffering are included in stage 05.
remaining planned gains are unmeasured; stage 08 is the latest accepted kernel.

### tensor-core experiment

stage 09 moves `qkᵀ` to wmma tensor cores. three tf32 products combine high and
low input parts with fp32 accumulation; softmax and `p·v` remain fp32. it must
pass the existing fp32 error limits, plus cancellation and exponent edge cases.
subnormal or overflowing tf32 fragments use scalar qk for that score tile.

this changes query ownership and puts a score tile in shared memory for the
wmma handoff. it retains online softmax, causal tile skipping, and async k/v
staging with the earlier per-dimension buffer counts. it still avoids full
n by n score/probability matrices. d=128 requests 52 kib of shared memory.

the csv math profile is `fp32_tf32x3_qk`; the fixed fp32 comparison script rejects
mixing these rows with scalar fp32 rows. library reports retain the native math
profile separately from the fp32 input dtype. tensor-core performance and
acceptance are pending ac-powered measurements. stage 08 remains the default.

```powershell
cmake --preset default -B build/tensor -DFA2_STAGE=09_tensor_cores
cmake --build build/tensor --config Release
ctest --test-dir build/tensor -C Release --output-on-failure
```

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
stages remain available for comparisons; the default build uses stage 08.

| stage | kernel file | added change |
|---|---|---|
| 00 | `src/fa2/00_baseline.cu` | original scalar fa2 |
| 01 | `src/fa2/01_register_residency.cu` | stage 00 plus register residency |
| 02 | `src/fa2/02_online_softmax.cu` | stage 01 plus the softmax update |
| 03 | `src/fa2/03_register_tiling.cu` | stage 02 plus two query rows per warp |
| 04 | `src/fa2/04_causal_tile_skipping.cu` | stage 03 plus skipping fully future causal tiles |
| 05 | `src/fa2/05_double_buffering.cu` | stage 04 plus async k/v staging with per-dimension buffer counts |
| 06 | `src/fa2/06_warp_all_reduce.cu` | stage 05 plus butterfly reduction without a separate broadcast |
| 07 | `src/fa2/07_base2_softmax.cu` | stage 06 plus base-2 softmax with subnormal support |
| 08 | `src/fa2/08_subwarp_tiling.cu` | stage 07 plus 16-lane query groups and 32 query rows per block |
| 09, experimental | `src/fa2/09_tensor_cores.cu` | tensor-core qk with tf32 decomposition; fp32 softmax and output product |

build a stage in its own directory, then use the same tests and run options:

```powershell
cmake --preset default -B build/stages/01 -DFA2_STAGE=01_register_residency
cmake --build build/stages/01 --config Release
ctest --test-dir build/stages/01 -C Release --output-on-failure
build/stages/01/Release/flashattn.exe --variant flash_v2 --B 4 --H 8 --N 512 --d 64 --warmup 30 --iters 100
```

`flash_v2` runs the selected stage. configure and program output name the stage;
naive attention and fa1 stay the same. the suite has seven shapes and 21 rows;
comparisons require a complete matching suite.
the benchmark harness is shared by all stages.

the controlled benchmark script also accepts `-Fa2Stage`, for example
`powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 registers -Fa2Stage 01_register_residency`.
it records the stage with each run. omitting the option selects stage 08.

## benchmark

both headline cases use fp32, b=4, h=8, n=512, d=64, with 30 warmups and
100 timed iterations. the full suite adds larger non-causal lengths, n=2048
causal, and d=128 as regression checks. earlier 18-row runs do not satisfy
the updated 21-row suite; use a fresh full-suite baseline for new comparisons.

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

### optimized library reference

`scripts/bench_library.py` compares fa2 with pytorch's memory-efficient sdpa
backend using fp32 inputs and tf32 disabled. it forces that backend; an
unsupported build fails instead of falling back to math. this is an optimized
library reference, separate from our original fa2 and from the official
flashattention package. the installed windows build supports memory-efficient
sdpa but does not include pytorch's flashattention backend.

both implementations receive identical q/k/v values and use the seven suite
shapes, matching warmups and timed iterations, and three alternating pairs.
each output is checked against pytorch math sdpa before timing. reports retain
input and binary hashes, errors, repeat medians, p90, effective gflop/s, and gpu
telemetry. these runs use seeded normal inputs and a fresh native measurement;
ratios do not use the historical readme timings.

```powershell
python scripts/bench_library.py --check-only --output results/library-check
python scripts/bench_library.py --output results/library-boost
```

timing requires ac power and permission to reset both clock locks for normal
boost. the check-only command does not change clocks. native and library calls
run in separate processes, so this is not an interleaved single-process test.
cuda events exclude transfers and reference calculations. native output is
preallocated; sdpa manages its output and workspace through pytorch's allocator
inside the call. these are gpu api timings, not isolated profiler durations.
library performance results are pending; no library speed ratio is claimed yet.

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
