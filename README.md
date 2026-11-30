<p align="center">
  <img src="assets/readme/title.png" alt="flash attention" width="680" />
</p>

<p align="center">
  flash attention from scratch in cuda, from a scalar baseline to measured kernel optimizations.
</p>

<p align="center">
  <a href="#what-is-flash-attention">overview</a> &middot;
  <a href="#the-flash-attention-formula">the math</a> &middot;
  <a href="#results">results</a> &middot;
  <a href="#optimizations">optimizations</a> &middot;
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

## the flash attention formula

flash attention computes scaled dot-product attention in tiles. for one head:

$$
s = \frac{qk^{\top}}{\sqrt{d}}, \qquad p = \text{softmax}(s), \qquad o = pv
$$

| symbol | meaning | shape |
|---|---|---|
| $q$ | queries: what each position looks for | $n \times d$ |
| $k$ | keys: what each position is matched against | $n \times d$ |
| $v$ | values: the information combined into the output | $n \times d$ |
| $s$ | scaled query-key scores | $n \times n$ |
| $p$ | attention weights after row-wise softmax | $n \times n$ |
| $o$ | output: the weighted combination of values | $n \times d$ |

here, $n$ is sequence length and $d$ is the head dimension. each output row
combines the value rows according to its attention weights. $p$ names the
weights, not the online-softmax algorithm.

why divide by `sqrt(d)`? with roughly independent, unit-variance components,
the dot-product variance grows with d. dividing by its square root keeps the
score scale roughly stable, helping prevent softmax from becoming too peaked
just because the head dimension is larger. for d=64, this means dividing by 8.

causal attention masks future key positions to
negative infinity before softmax; non-causal attention uses every key.

### softmax and its denominator

for query row $i$, stable softmax subtracts the row maximum before exponentiation:

$$
m_i = \max_j s_{ij}, \qquad
\ell_i = \sum_j e^{s_{ij}-m_i}, \qquad
p_{ij} = \frac{e^{s_{ij}-m_i}}{\ell_i}
$$

- $m_i$ keeps exponentials from overflowing. subtracting it preserves the weights.
- $\ell_i$ is the denominator, the sum of the shifted exponentials.
- dividing by $\ell_i$ makes the weights in a row sum to one.

### online softmax and rescaling

the fa2 kernel processes one k/v tile at a time. for each query row it keeps
three running values instead of storing the full score and probability rows:

| running value | meaning | code |
|---|---|---|
| $m$ | largest score seen so far | `running_max` |
| $\ell$ | denominator for the keys seen so far | `running_sum` |
| $a$ | unnormalized weighted-value sum, an output numerator | `o_fragment` |

for the next tile $t$, the update is:

$$
m' = \max\left(m,\max_{j \in t}s_j\right), \qquad
\alpha = e^{m-m'}, \qquad w_j = e^{s_j-m'}
$$

$$
\ell' = \alpha\ell + \sum_{j \in t}w_j, \qquad
a' = \alpha a + \sum_{j \in t}w_jv_j
$$

the tile weights $w_j$ are still unnormalized. when a new tile raises the
maximum, $\alpha$ rescales both the old denominator and the old output numerator
to that new maximum. rescaling only one would give the wrong result.

for example, if the maximum rises from 2 to 3, both old sums are multiplied by
$e^{-1}$ before adding the new tile. if the maximum stays the same, $\alpha=1$.

start with $m=-\infty$, $\ell=0$, and $a=0$. the first valid tile uses
$\alpha=0$; fully masked tiles contribute zero. after the last tile, normalize once:

$$
o = \frac{a}{\ell}
$$

this is online softmax: update the statistics as tiles arrive. it computes the
same attention operation, subject to floating-point rounding, without writing
the full $s$ or $p$ matrices to global memory. later kernels use equivalent
base-2 exponentials. see [the optimization guide](optimizations.md) for how
each implementation changes the work around these updates.

<p align="center">
  <img src="assets/readme/tiling.png" alt="tiled flash attention dataflow between global memory and on-chip memory" width="500" />
</p>

<p align="center">
  tiled attention dataflow. the fa2 kernels here assign each block its own query tile and stream k/v through it.
</p>

## results

rtx 3060 laptop, fp32, b=4 h=8, n=512, d=64 for both modes. normal boost,
median of three run medians, with 30 warmups and 100 timed iterations per
implementation in each run. lower latency is better. each fa2 row adds one
change to the previous fa2 row; the rejected tensor trial is included for comparison.

| implementation | causal, ms | causal, gflop/s | non-causal, ms | non-causal, gflop/s |
|---|---:|---:|---:|---:|
| naive attention | 4.229 | 253.90 | 6.857 | 313.19 |
| flash attention 1 | 17.461 | 61.49 | 33.979 | 63.20 |
| flash attention 2, baseline | 8.023 | 133.84 | 8.530 | 251.74 |
| fa2 + register residency | 3.511 | 305.80 | 3.616 | 593.87 |
| fa2 + online-softmax update | 3.524 | 304.70 | 3.587 | 598.67 |
| fa2 + register tiling | 2.888 | 371.77 | 3.006 | 714.29 |
| fa2 + causal tile skipping | 1.603 | 669.82 | 3.005 | 714.55 |
| fa2 + async staging and double buffering | 1.472 | 729.25 | 2.774 | 774.15 |
| fa2 + warp all-reduce | 1.332 | 806.09 | 2.500 | 858.96 |
| fa2 + base-2 softmax | 1.320 | 813.48 | 2.457 | 874.18 |
| fa2 + subwarp query tiling | 0.797 | 1347.78 | 1.452 | 1478.95 |
| fa2 + tensor qk, rejected | 0.828 | 1296.31 | 1.487 | 1444.32 |

subwarp query tiling is the latest accepted fa2 implementation. these naive, fa1, and fa2
kernels are educational implementations, separate from optimized library
attention. the separately measured library comparison is below.

the baseline through warp all-reduce use matched backfill measurements. base-2
softmax uses fresh alternating pairs against its preceding kernel. all headline
runs interleave naive/fa1/fa2 with matching counts; naive/fa1 rows come from the
warp all-reduce runs.
the subwarp and tensor rows use fresh matched pairs; earlier subwarp acceptance
measurements remain in the local log. fixed 900/7001 mhz comparisons remain there too.

effective gflop/s uses the two matrix-product operation counts divided by total
attention time, including softmax and reductions. causal uses half the dense
count. native timings exclude allocation and host/device copies.

## optimizations

the original fa2 baseline already had fused tiling, online softmax, final-only
normalization, batch/head and query-block parallelism, sliced-q warp ownership,
and coalesced k/v loads. those are starting features, not new speedup claims.

each accepted kernel has its own cumulative file in `src/fa2/`.
[the optimization guide](optimizations.md) explains each change, why it was
chosen, measured before/after results, and the tradeoffs. raw run conditions
and full measurements remain in the local results log.

| # | optimization | what it does |
|---|---|---|
| 01 | register residency and compile-time specialization | keep per-thread fragments in registers instead of repeated local-memory access |
| 02 | online-softmax simplification | remove redundant rescaling from the running softmax update |
| 03 | 2d register tiling and block-size tuning | reuse k/v values across multiple query rows |
| 04 | causal tile skipping | skip k/v tiles entirely beyond the causal boundary |
| 05 | async k/v staging and double buffering | overlap loading the next k/v tile with computing the current tile |
| 06 | warp all-reduce | share each sum across lanes with fewer shuffle instructions |
| 07 | base-2 softmax | use base-2 exponentials with conversion folded into the score scale |
| 08 | subwarp query tiling | use 16-lane groups to reuse k/v across more query rows |

small changes can overlap run noise. kernel 02 has no measured causal boost gain,
and tile skipping has no material non-causal gain. register and shared-memory
tradeoffs, rejected trials, and per-shape results are in the detailed log.
kernel 08 adds register spills at d=64/128; all measured regression cases still
improve.

### tensor cores and remaining work

[kernel 09 is an experiment](https://github.com/ibrahim-alii/flashAttention-2/tree/perf/fa2-tensor-cores):
wmma computes `qk^t` using three tf32 products with fp32 accumulation; softmax and
`p * v` remain fp32. it passes 60 existing reference cases, 24 extra accuracy cases,
90 boundary cases, and eight sanitizer checks, with zero allocation leaks.
it changes query ownership and stores a score tile in shared memory.

its math profile is `fp32_tf32x3_qk`. under boost, it takes 3.97% more time
for causal and 2.40% more for non-causal attention. all seven fixed-clock
regression cases are slower; n=1024 d=128 takes 3.08 times as long.

nsight shows non-causal compute sol falling from 86.54% to 47.98% and achieved
occupancy from 32.60% to 8.32%, with more shared-memory bank conflicts. this
prototype is rejected as the default; kernel 08 stays on main. tensor-core
layout and the output product need a separate measured experiment before adoption.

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
<summary>build a previous kernel</summary>

```powershell
cmake --preset default -B build/kernels/01 -DFA2_STAGE=01_register_residency
cmake --build build/kernels/01 --config Release
ctest --test-dir build/kernels/01 -C Release --output-on-failure
```

accepted kernels run from `src/fa2/00_baseline.cu` to
`src/fa2/08_subwarp_tiling.cu`. kernel 09 build instructions are on its experiment
branch. earlier kernels remain available for comparisons.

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
the verified normal-boost results use a fresh fa2 control with these inputs:

| implementation | causal, ms | causal, gflop/s | non-causal, ms | non-causal, gflop/s |
|---|---:|---:|---:|---:|
| fa2, subwarp query tiling | 0.886 | 1212.40 | 1.623 | 1322.82 |
| pytorch memory-efficient sdpa | 0.538 | 1994.14 | 0.791 | 2714.92 |

these are medians of three run medians. the non-causal native run medians span
10.60%, so treat boost ratios as approximate. the controlled 900/7001 mhz run
also favors the library in all seven cases; its per-shape results and repeat
samples are in the detailed log. use `--clock-policy fixed` to reproduce that
policy. every timed native checksum must match the validated inputs; rebuild
an older executable if that check fails.

## detailed logs

start with [the optimization guide](optimizations.md) for the before/after
explanations, coloured result charts, and annotated profiler evidence.

for each optimization's rationale, repeated timings, gflop/s, gpu sol,
screenshots, correctness checks, tradeoffs, and keep/reject decision, see the
local `OPTIMIZATION_RESULTS.md` file. raw evidence is under `results/`. the log
and raw artifacts stay local and are ignored by git; this readme contains the
public summary.

## references

- [flashattention](https://arxiv.org/abs/2205.14135): io-aware attention with tiling and online softmax.
- [flashattention-2](https://tridao.me/publications/flash2/flash2.pdf): work partitioning across blocks and warps.
- [official implementation](https://github.com/Dao-AILab/flash-attention): the optimized library, separate from these kernels.
