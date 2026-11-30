<p align="center">
  <img src="assets/readme/title.svg" alt="flash attention" width="680" />
</p>

<p align="center">
  attention from scratch in cuda, from a scalar baseline to measured kernel optimizations.
</p>

<p align="center">
  <a href="#what-is-flash-attention">overview</a> &middot;
  <a href="#the-attention-formula">the math</a> &middot;
  <a href="#results">results</a> &middot;
  <a href="#optimization-stages">optimizations</a> &middot;
  <a href="#build-and-test">getting started</a> &middot;
  <a href="#detailed-logs">detailed logs</a>
</p>

## what is flash attention

attention lets each query combine information from values, using its similarity
to the keys as weights. a direct implementation writes an n by n score matrix
and its softmax probabilities to gpu memory.

flash attention computes the same operation in tiles. it brings blocks into
on-chip memory, updates softmax statistics and the output as it goes, and avoids
storing those full intermediate matrices in global memory. the arithmetic is
still quadratic in sequence length; the change reduces memory traffic.

flashattention-2 also changes how work is split across thread blocks and warps,
with fewer non-matmul operations and less communication between warps.
[the paper](https://tridao.me/publications/flash2/flash2.pdf) describes that work
partitioning; this project builds and measures its own cuda implementations.

## the attention formula

for one head, q, k, and v each have shape n x d:

$$
s = \frac{qk^\top}{\sqrt{d}}, \qquad
p = \operatorname{softmax}_{\mathrm{row}}(s), \qquad
o = pv
$$

`qk^t` produces an n x n matrix of query-key scores. dividing by `sqrt(d)` scales
the scores, row-wise softmax turns them into weights, and multiplying by v
produces the n x d output. causal attention masks future key positions to
negative infinity before softmax; non-causal attention uses every key.

<p align="center">
  <img src="assets/readme/tiling.png" alt="tiled flash attention dataflow between global memory and on-chip memory" width="500" />
</p>

<p align="center">
  tiled attention dataflow. the fa2 kernels here assign each block its own query tile and stream k/v through it.
</p>

## results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64 for both modes. normal boost,
median of three run medians, with 30 warmups and 100 timed iterations per
implementation in each run. lower latency is better.

| implementation | non-causal, ms | non-causal, gflop/s | causal, ms | causal, gflop/s |
|---|---:|---:|---:|---:|
| naive | 6.857 | 313.19 | 4.229 | 253.90 |
| fa1 | 33.979 | 63.20 | 17.461 | 61.49 |
| original fa2, stage 00 | 8.530 | 251.74 | 8.023 | 133.84 |
| subwarp query tiling, stage 08 | 1.455 | 1475.84 | 0.795 | 1351.28 |

stage 08 is the latest accepted fa2 kernel. these naive, fa1, and fa2 kernels
are educational implementations, separate from optimized library attention.
library performance measurements remain pending.

<details>
<summary>all measured fa2 stages</summary>

| implementation | non-causal, ms | non-causal, gflop/s | causal, ms | causal, gflop/s |
|---|---:|---:|---:|---:|
| original fa2, stage 00 | 8.530 | 251.74 | 8.023 | 133.84 |
| register residency, stage 01 | 3.616 | 593.87 | 3.511 | 305.80 |
| online-softmax update, stage 02 | 3.587 | 598.67 | 3.524 | 304.70 |
| register tiling, stage 03 | 3.006 | 714.29 | 2.888 | 371.77 |
| causal tile skipping, stage 04 | 3.005 | 714.55 | 1.603 | 669.82 |
| async staging and double buffering, stage 05 | 2.774 | 774.15 | 1.472 | 729.25 |
| warp all-reduce, stage 06 | 2.500 | 858.96 | 1.332 | 806.09 |
| base-2 softmax, stage 07 | 2.457 | 874.18 | 1.320 | 813.48 |
| subwarp query tiling, stage 08 | 1.455 | 1475.84 | 0.795 | 1351.28 |

</details>

stages 00-06 use matched backfill measurements. stages 07-08 use fresh
alternating pairs against their preceding stage. all headline runs interleave
naive/fa1/fa2 with matching counts; naive/fa1 rows use the stage 06 runs.
fixed 900/7001 mhz comparisons remain in the detailed local log.

effective gflop/s uses the two matrix-product operation counts divided by total
attention time, including softmax and reductions. causal uses half the dense
count. native timings exclude allocation and host/device copies.

## optimization stages

the original fa2 baseline already had fused tiling, online softmax, final-only
normalization, batch/head and query-block parallelism, sliced-q warp ownership,
and coalesced k/v loads. those are starting features, not new speedup claims.

each accepted stage has its own cumulative kernel in `src/fa2/`. reductions
below compare with the preceding stage under normal boost, at n=512, d=64.
each timing cell shows non-causal / causal reductions; negative means slower.

| stage | change | what it does | less time under boost |
| --- | --- | --- | ---: |
| 01 | register residency and compile-time specialization | keep per-thread fragments in registers instead of repeated local-memory access | 57.61% / 56.23% |
| 02 | online-softmax simplification | remove redundant rescaling from the running softmax update | 0.80% / -0.36% |
| 03 | 2d register tiling and block-size tuning | reuse k/v values across multiple query rows | 16.19% / 18.04% |
| 04 | causal tile skipping | skip k/v tiles entirely beyond the causal boundary | 0.04% / 44.50% |
| 05 | async k/v staging and double buffering | overlap loading the next k/v tile with computing the current tile | 7.70% / 8.15% |
| 06 | warp all-reduce | share each sum across lanes with fewer shuffle instructions | 9.87% / 9.53% |
| 07 | base-2 softmax | use base-2 exponentials with conversion folded into the score scale | 1.50% / 1.68% |
| 08 | subwarp query tiling | use 16-lane groups to reuse k/v across more query rows | 40.66% / 40.12% |

small changes can overlap run noise. stage 02 has no measured causal boost gain,
and tile skipping has no material non-causal gain. register and shared-memory
tradeoffs, rejected trials, and per-shape results are in the detailed log.
stage 08 adds register spills at d=64/128; all measured regression cases still
improve.

### tensor cores and remaining work

[stage 09 is an experiment](https://github.com/ibrahim-alii/flashAttention-2/tree/perf/fa2-tensor-cores):
wmma computes `qk^t` using three tf32 products with fp32 accumulation; softmax and
`p * v` remain fp32. it passes 60 existing reference cases, 24 extra accuracy cases,
90 boundary cases, and eight sanitizer checks, with zero allocation leaks.
it changes query ownership and stores a score tile in shared memory.

its math profile is `fp32_tf32x3_qk`. performance and nsight captures are pending
ac power, so no speedup is claimed. d=128 reaches 254 registers per thread and
uses 52 kib of shared memory. stage 08 remains the default on main.

next are tensor-core performance validation and, afterward, the output product.
shared-memory layout changes and further ptx remain conditional on profiling.

## build and test

forward-only attention in cuda c++17, with naive, fa1, and fa2 implementations.
the default uses scalar fp32 and supports d=32/64/128, multi-head inputs,
causal and non-causal attention, and partial tiles. backward attention,
dropout, attention bias, and fp16/bf16 interfaces are outside the current scope.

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

<details>
<summary>build a previous stage</summary>

```powershell
cmake --preset default -B build/stages/01 -DFA2_STAGE=01_register_residency
cmake --build build/stages/01 --config Release
ctest --test-dir build/stages/01 -C Release --output-on-failure
```

accepted stages run from `src/fa2/00_baseline.cu` to
`src/fa2/08_subwarp_tiling.cu`. stage 09 build instructions are on its experiment
branch. earlier stages remain available for comparisons.

</details>

## benchmarks

use ac power for performance runs. cuda events time the complete attention
evaluation after warmup; implementations rotate order between iterations.
correctness checks run outside the timed region.

<details>
<summary>controlled measurements</summary>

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

</details>

### library comparison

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

## detailed logs

for each optimization's rationale, repeated timings, gflop/s, gpu sol,
screenshots, correctness checks, tradeoffs, and keep/reject decision, see the
local `OPTIMIZATION_RESULTS.md` file. raw evidence is under `results/`. the log
and raw artifacts stay local and are ignored by git; this readme contains the
public summary.

## references

- [flashattention](https://arxiv.org/abs/2205.14135): io-aware attention with tiling and online softmax.
- [flashattention-2](https://tridao.me/publications/flash2/flash2.pdf): work partitioning across blocks and warps.
- [official implementation](https://github.com/Dao-AILab/flash-attention): the optimized library, separate from these kernels.
