#include "attention.h"
#include <cfloat>

#define BR 32
#define BC 32

#define THREADS BR

__global__ void flash_init_kernel(float* __restrict__ O, float* __restrict__ l,
                                  float* __restrict__ m,
                                  long long o_elems, long long lm_elems) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long k = i; k < o_elems;  k += stride) O[k] = 0.0f;
    for (long long k = i; k < lm_elems; k += stride) {
        l[k] = 0.0f;
        m[k] = -INFINITY;
    }
}

__global__ void flash_attention_v1_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ O,
                                          float* __restrict__ l,
                                          float* __restrict__ m,
                                          int N, int d, int Tr, int Tc,
                                          float scale, int causal) {
    const int tid = threadIdx.x;

    const int bh = blockIdx.x * gridDim.y + blockIdx.y;
    const long long qkv_off = (long long)bh * N * d;  
    const long long lm_off  = (long long)bh * N;      

    extern __shared__ float smem[];
    float* Qi  = smem;                 // BR x d
    float* Kj  = Qi + BR * d;          // BC x d
    float* Vj  = Kj + BC * d;          // BC x d
    float* Sij = Vj + BC * d;          // BR x BC   (the tile of scores)

    // outer loop over K/V tiles: each pass folds one tile into the running output
    for (int j = 0; j < Tc; ++j) {
        for (int idx = tid; idx < BC * d; idx += THREADS) {
            const int r = idx / d;              // which row within the tile
            const int c = idx - r * d;          // which column (avoids a 2nd div)
            const int krow = j * BC + r;        // global row in K/V
            const bool valid = (krow < N);
            Kj[idx] = valid ? K[qkv_off + (long long)krow * d + c] : 0.0f;
            Vj[idx] = valid ? V[qkv_off + (long long)krow * d + c] : 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < Tr; ++i) {
            if (causal && (j * BC > i * BR + BR - 1)) continue;
            __syncthreads();

            for (int idx = tid; idx < BR * d; idx += THREADS) {
                const int r = idx / d;
                const int c = idx - r * d;
                const int qrow = i * BR + r;
                Qi[idx] = (qrow < N) ? Q[qkv_off + (long long)qrow * d + c] : 0.0f;
            }
            __syncthreads();

            const int row = i * BR + tid;

            // (online softmax) running max m and running sum l for this query row
            float mi = -INFINITY, li = 0.0f;
            if (row < N) {
                mi = m[lm_off + row];
                li = l[lm_off + row];
            }

            // (attention) scores for this tile: S = q . k * scale, plus causal mask
            float m_tilde = -INFINITY;
            for (int y = 0; y < BC; ++y) {
                const int col = j * BC + y;

                float sc;
                if (row >= N || col >= N || (causal && col > row)) {
                    sc = -INFINITY;
                } else {
                    float acc = 0.0f;
                    for (int x = 0; x < d; ++x)
                        acc += Qi[tid * d + x] * Kj[y * d + x];
                    sc = acc * scale;
                }
                Sij[tid * BC + y] = sc;
                m_tilde = fmaxf(m_tilde, sc);
            }

            const bool all_masked = (m_tilde == -INFINITY);

            // (online softmax) tile-local exp, shifted by the tile max only
            float l_tilde = 0.0f;
            if (!all_masked) {
                for (int y = 0; y < BC; ++y) {
                    const float p = __expf(Sij[tid * BC + y] - m_tilde);
                    Sij[tid * BC + y] = p;   // overwrite score with weight
                    l_tilde += p;
                }
            }

            // (online softmax rescale) alpha rebases the old state onto the new max,
            // beta rebases this tile's contribution onto the same max
            const float m_new = fmaxf(mi, m_tilde);

            const float alpha = (mi == -INFINITY) ? 0.0f : __expf(mi      - m_new);
            const float beta  = all_masked        ? 0.0f : __expf(m_tilde - m_new);

            const float l_new = alpha * li + beta * l_tilde;

            if (row < N && l_new > 0.0f) {
                const float inv_l = 1.0f / l_new;
                for (int x = 0; x < d; ++x) {
                    float pv = 0.0f;
                    if (!all_masked) {
                        for (int y = 0; y < BC; ++y)
                            pv += Sij[tid * BC + y] * Vj[y * d + x];
                    }
                    // (online softmax merge) un-normalize O by its old l, add P.V, renormalize
                    const float o_old = O[qkv_off + (long long)row * d + x];
                    O[qkv_off + (long long)row * d + x] =
                        (alpha * li * o_old + beta * pv) * inv_l;
                }
            }
            if (row < N) {
                m[lm_off + row] = m_new;
                l[lm_off + row] = l_new;
            }
        } 

        __syncthreads();
    } 
}

bool flash_v1_shared_mem_ok(int d, size_t* bytes_out, size_t* limit_out) {
    const size_t bytes = (size_t)(BR * d + 2 * BC * d + BR * BC) * sizeof(float);

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    int limit = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

    if (bytes_out) *bytes_out = bytes;
    if (limit_out) *limit_out = (size_t)limit;
    return bytes <= (size_t)limit;
}

void launch_flash_attention_v1(const float* dQ, const float* dK, const float* dV,
                               float* dO, float* dl, float* dm, const AttnShape& s) {
    const float scale = 1.0f / sqrtf((float)s.d);
    const int Tr = (s.N + BR - 1) / BR;   // number of Q tiles
    const int Tc = (s.N + BC - 1) / BC;   // number of K/V tiles

    {
        const long long o_elems  = s.qkv_elems();
        const long long lm_elems = s.lm_elems();
        const int threads = 256;
        long long need = (o_elems > lm_elems ? o_elems : lm_elems);
        int blocks = (int)std::min((long long)4096, (need + threads - 1) / threads);
        if (blocks < 1) blocks = 1;
        flash_init_kernel<<<blocks, threads>>>(dO, dl, dm, o_elems, lm_elems);
        CUDA_CHECK(cudaGetLastError());
    }

    size_t smem_bytes = 0, smem_limit = 0;
    if (!flash_v1_shared_mem_ok(s.d, &smem_bytes, &smem_limit)) {
        fprintf(stderr,
                "flash v1: need %zu bytes of shared memory but the device "
                "allows at most %zu per block. Reduce BR/BC or d.\n",
                smem_bytes, smem_limit);
        exit(EXIT_FAILURE);
    }

    if (smem_bytes > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(flash_attention_v1_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)smem_bytes));
    }

    dim3 grid(s.B, s.H);
    dim3 block(THREADS);

    flash_attention_v1_kernel<<<grid, block, smem_bytes>>>(
        dQ, dK, dV, dO, dl, dm, s.N, s.d, Tr, Tc, scale, s.causal ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
}
