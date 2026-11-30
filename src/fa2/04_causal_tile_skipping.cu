#include "attention.h"

#include <cfloat>

namespace {

constexpr int kBc = 32;
constexpr int kRowsPerWarp = 2;
constexpr int kWarpsPerBlock = 8;
constexpr int kBr = kRowsPerWarp * kWarpsPerBlock;
constexpr int kThreadsPerBlock = kWarpsPerBlock * 32;

__device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

// Constant dimensions and unrolled array access let the compiler retain fragments in registers.
template<int d>
__global__ void flash_attention_v2_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ O,
                                          int N, float scale, int causal) {
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int q_tile = blockIdx.z;
    const int q_first = q_tile * kBr + warp * kRowsPerWarp;
    const int bh = blockIdx.x * gridDim.y + blockIdx.y;
    const long long qkv_off = static_cast<long long>(bh) * N * d;

    extern __shared__ float smem[];
    float* k_tile = smem;
    float* v_tile = k_tile + kBc * d;

    constexpr int fragments = d / 32;
    float q_fragment[kRowsPerWarp][fragments]{};
    float o_fragment[kRowsPerWarp][fragments]{};
    float running_max[kRowsPerWarp];
    float running_sum[kRowsPerWarp]{};
    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int q_row = q_first + r;
        running_max[r] = -INFINITY;
        if (q_row < N) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int x = f * 32 + lane;
                q_fragment[r][f] = Q[qkv_off + static_cast<long long>(q_row) * d + x];
            }
        }
    }

    // No query in this block can attend beyond its last valid row.
    const int q_end = min(N, (q_tile + 1) * kBr);
    const int k_end = causal ? q_end : N;
    const int k_tiles = (k_end + kBc - 1) / kBc;

    for (int k_tile_idx = 0; k_tile_idx < k_tiles; ++k_tile_idx) {
        // Cooperatively stage one K/V tile for the block's query rows.
        for (int idx = tid; idx < kBc * d; idx += kThreadsPerBlock) {
            const int tile_row = idx / d;
            const int x = idx - tile_row * d;
            const int k_row = k_tile_idx * kBc + tile_row;
            const bool valid_k = k_row < N;
            k_tile[idx] = valid_k ? K[qkv_off + static_cast<long long>(k_row) * d + x] : 0.0f;
            v_tile[idx] = valid_k ? V[qkv_off + static_cast<long long>(k_row) * d + x] : 0.0f;
        }
        __syncthreads();

        float scores[kRowsPerWarp][kBc];
        float tile_max[kRowsPerWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r)
            tile_max[r] = -INFINITY;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            const int k_row = k_tile_idx * kBc + y;
            float dot[kRowsPerWarp]{};
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                // Reuse this key value across the warp's query rows.
                const float key = k_tile[y * d + f * 32 + lane];
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r)
                    dot[r] += q_fragment[r][f] * key;
            }
            #pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int q_row = q_first + r;
                float score = warp_sum(dot[r]);
                score = __shfl_sync(0xffffffff, score, 0);

                // Keep row-level masking for the diagonal and partial tiles.
                score = (q_row >= N || k_row >= N || (causal && k_row > q_row))
                    ? -INFINITY : score * scale;
                scores[r][y] = score;
                tile_max[r] = fmaxf(tile_max[r], score);
            }
        }

        float old_scale[kRowsPerWarp];
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const float merged_max = fmaxf(running_max[r], tile_max[r]);
            old_scale[r] = (running_max[r] == -INFINITY) ? 0.0f
                : __expf(running_max[r] - merged_max);
            float tile_sum = 0.0f;
            // Fully masked rows keep zero weights even when their running maximum is finite.
            if (tile_max[r] != -INFINITY) {
                #pragma unroll
                for (int y = 0; y < kBc; ++y) {
                    const float weight = __expf(scores[r][y] - merged_max);
                    scores[r][y] = weight;
                    tile_sum += weight;
                }
            } else {
                #pragma unroll
                for (int y = 0; y < kBc; ++y)
                    scores[r][y] = 0.0f;
            }
            running_sum[r] = old_scale[r] * running_sum[r] + tile_sum;
            running_max[r] = merged_max;
        }

        float weighted_v[kRowsPerWarp][fragments]{};
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                // Reuse this value across all output rows owned by the warp.
                const float value = v_tile[y * d + f * 32 + lane];
                #pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r)
                    weighted_v[r][f] += scores[r][y] * value;
            }
        }
        #pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f)
                o_fragment[r][f] = old_scale[r] * o_fragment[r][f] + weighted_v[r][f];
        }

        // All warps must finish consuming shared K/V before the next tile overwrites it.
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int q_row = q_first + r;
        if (q_row < N && running_sum[r] > 0.0f) {
            const float inv_sum = 1.0f / running_sum[r];
            #pragma unroll
            for (int f = 0; f < fragments; ++f) {
                const int x = f * 32 + lane;
                O[qkv_off + static_cast<long long>(q_row) * d + x] = o_fragment[r][f] * inv_sum;
            }
        }
    }
}

}  // namespace

bool flash_v2_supported(int d) {
    return d == 32 || d == 64 || d == 128;
}

void launch_flash_attention_v2(const float* dQ, const float* dK, const float* dV,
                               float* dO, const AttnShape& s) {
    if (!flash_v2_supported(s.d)) {
        fprintf(stderr, "flash v2: supported head dimensions are 32, 64, and 128 (got %d).\n", s.d);
        exit(EXIT_FAILURE);
    }

    const int q_tiles = (s.N + kBr - 1) / kBr;
    const size_t smem_bytes = static_cast<size_t>(2 * kBc * s.d) * sizeof(float);
    const dim3 grid(s.B, s.H, q_tiles);
    const dim3 block(kThreadsPerBlock);
    const float scale = 1.0f / sqrtf(static_cast<float>(s.d));

    switch (s.d) {
        case 32:
            flash_attention_v2_kernel<32><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
        case 64:
            flash_attention_v2_kernel<64><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
        case 128:
            flash_attention_v2_kernel<128><<<grid, block, smem_bytes>>>(
                dQ, dK, dV, dO, s.N, scale, s.causal ? 1 : 0);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
}
