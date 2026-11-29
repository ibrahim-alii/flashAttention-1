#include "attention.h"
#include <cfloat>

#define TILE 16

#define SOFTMAX_THREADS 256

// (attention step 1) S = QK^T * scale, materialized in full as an N x N matrix
__global__ void naive_qk_kernel(const float* __restrict__ Q,
                                const float* __restrict__ K,
                                float* __restrict__ S,
                                int N, int d, float scale, int causal) {

    const int bh = blockIdx.z;
    const int i  = blockIdx.y * TILE + threadIdx.y;   // query row
    const int j  = blockIdx.x * TILE + threadIdx.x;   // key row

    if (i >= N || j >= N) return;

    const long long qkv_off = (long long)bh * N * d;
    const long long s_off   = (long long)bh * N * N;

    if (causal && j > i) {
        S[s_off + (long long)i * N + j] = -FLT_MAX;
        return;
    }

    float acc = 0.0f;
    for (int x = 0; x < d; ++x) {
        acc += Q[qkv_off + (long long)i * d + x] * K[qkv_off + (long long)j * d + x];
    }

    S[s_off + (long long)i * N + j] = acc * scale;
}

// (attention step 2) row-wise softmax, one block per row, done in place
__global__ void naive_softmax_kernel(float* __restrict__ S, int N) {
    const int bh  = blockIdx.y;
    const int row = blockIdx.x;
    float* r = S + (long long)bh * N * N + (long long)row * N;

    __shared__ float sdata[SOFTMAX_THREADS];
    const int tid = threadIdx.x;

    // (softmax pass 1) row max, via block reduction
    float local_max = -FLT_MAX;
    for (int j = tid; j < N; j += SOFTMAX_THREADS)
        local_max = fmaxf(local_max, r[j]);
    sdata[tid] = local_max;
    __syncthreads();

    for (int stride = SOFTMAX_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        __syncthreads();
    }
    const float m = sdata[0];
    __syncthreads(); // all warps must read the maximum before the scratch space is reused.

    // (softmax pass 2) exponentiate and sum
    float local_sum = 0.0f;
    for (int j = tid; j < N; j += SOFTMAX_THREADS) {
        float e = __expf(r[j] - m);   // shifted by max => cannot overflow
        r[j] = e;                     // write back the unnormalized weight
        local_sum += e;
    }
    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = SOFTMAX_THREADS / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    const float l = sdata[0];

    // (softmax pass 3) normalize
    const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
    for (int j = tid; j < N; j += SOFTMAX_THREADS)
        r[j] *= inv_l;
}

// (attention step 3) O = P V
__global__ void naive_pv_kernel(const float* __restrict__ P,
                                const float* __restrict__ V,
                                float* __restrict__ O,
                                int N, int d) {
    const int bh = blockIdx.z;
    const int i  = blockIdx.y * TILE + threadIdx.y;   // output row (query)
    const int x  = blockIdx.x * TILE + threadIdx.x;   // output column (head dim)

    if (i >= N || x >= d) return;

    const long long qkv_off = (long long)bh * N * d;
    const long long s_off   = (long long)bh * N * N;

    float acc = 0.0f;
    for (int j = 0; j < N; ++j)
        acc += P[s_off + (long long)i * N + j] * V[qkv_off + (long long)j * d + x];

    O[qkv_off + (long long)i * d + x] = acc;
}

void launch_naive_attention(const float* dQ, const float* dK, const float* dV,
                            float* dO, float* S_scratch, const AttnShape& s) {
    const int   BH    = s.B * s.H;
    const float scale = 1.0f / sqrtf((float)s.d);

    {
        dim3 block(TILE, TILE);
        dim3 grid((s.N + TILE - 1) / TILE, (s.N + TILE - 1) / TILE, BH);
        naive_qk_kernel<<<grid, block>>>(dQ, dK, S_scratch, s.N, s.d, scale,
                                         s.causal ? 1 : 0);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        dim3 block(SOFTMAX_THREADS);
        dim3 grid(s.N, BH);
        naive_softmax_kernel<<<grid, block>>>(S_scratch, s.N);
        CUDA_CHECK(cudaGetLastError());
    }

    {
        dim3 block(TILE, TILE);
        dim3 grid((s.d + TILE - 1) / TILE, (s.N + TILE - 1) / TILE, BH);
        naive_pv_kernel<<<grid, block>>>(S_scratch, dV, dO, s.N, s.d);
        CUDA_CHECK(cudaGetLastError());
    }
}
