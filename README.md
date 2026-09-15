# FlashAttention CUDA

An educational CUDA C++17 project that implements exact scaled dot-product
attention from scratch. It is a forward-only, FP32 experiment for understanding
the algorithmic and hardware changes from naive attention through
FlashAttention-2 (FA2).

## Project Layout

- `src/naive_attention.cu` - materializes the full score/probability matrix.
- `src/flash_attention_v1.cu` - tiled FlashAttention-1 (FA1) forward kernel.
- `src/main.cu` - CPU-reference checks, CLI, timing, and CSV recording.
- `include/` - common types, CUDA helpers, declarations, and the CPU oracle.
- `scripts/` - reproducible benchmark and result-comparison tools.

## Roadmap

### 1. Naive Attention

The baseline computes `S = QK^T / sqrt(d)`, materializes `S` in global memory,
applies stable row-wise softmax, then computes `O = PV`. It establishes both
the correct result and the quadratic-memory cost that FlashAttention removes.

### 2. FlashAttention-1

FA1 tiles Q, K, and V into shared memory and uses online softmax, so the full
`N x N` score matrix is never stored. The current implementation supports
causal masking, including masked diagonal tiles and skipping tiles entirely in
the future. It is intentionally simple: FP32 scalar math, one warp per block,
and no Tensor Cores or async copies.

### 3. FlashAttention-2

The FA2 baseline follows FA2's forward-pass work partitioning:

1. Assign one query tile to each block and retain its output plus online-softmax
   state in registers while it loops over K/V tiles.
2. Parallelize the grid over batch, head, and query-tile index to expose
   sequence-length parallelism.
3. Assign independent query-row groups to warps (sliced-Q), minimizing
   cross-warp communication and shared-memory traffic.
4. Reduce non-matmul work while retaining correct elementwise causal masking.

### 4. Verify, Measure, Optimize

Every new kernel must first match the double-precision CPU reference on causal,
non-causal, ragged-tile, and short-sequence inputs. Then run the fixed benchmark
suite and profile the measured bottleneck. Planned FA2 optimizations include
causal tile pruning (skip fully future K/V tiles, then mask only the boundary
tile elementwise), shared-memory layout/tile tuning, MMA/Tensor Cores, and
asynchronous-copy pipelining - one measured change at a time.

Report performance by variant: `naive`, `FA1`, `FA2 baseline`, and `FA2 + one
optimization`. Compare only matching GPU, dtype, shapes, warmups, iteration
counts; re-baseline labels whenever the fixed suite changes.

## Build and Run

Use Visual Studio 2022 Build Tools, the Windows SDK, the CUDA Toolkit, and an
NVIDIA GPU. Run these commands from a Visual Studio x64 Native Tools prompt or
Developer PowerShell so the Windows SDK headers are available. The default
preset targets sm_86; change `CMAKE_CUDA_ARCHITECTURES` for another GPU.

```powershell
cmake --preset default
cmake --build --preset default
ctest --preset default
powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 fa1-baseline
python scripts/compare.py fa1-baseline fa2-baseline
python scripts/verify_pytorch.py
```

## Optimization History

[`OPTIMIZATION_RESULTS.md`](OPTIMIZATION_RESULTS.md) is the readable record of
each measured change; `results/bench.csv` is the raw benchmark data. After an
optimization, first run the locked fixed suite, then append its result and your
performance explanation:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bench.ps1 fa2-my-change
python scripts/record_optimization.py --label fa2-my-change --baseline fa2-baseline `
  --summary "What changed" --why "Why it improved or regressed"
```

Current scope excludes backward pass, dropout, attention bias, GQA/MQA, and
mixed-precision Tensor Core execution.
