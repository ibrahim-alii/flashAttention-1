#include "attention.h"

#include <cuda_pipeline.h>
#include <mma.h>

namespace {

constexpr int kBc = 32;
constexpr int kBr = 32;
constexpr int kThreads = 64;
constexpr int kLanesPerRow = 2;
namespace wmma = nvcuda::wmma;

__device__ float fast_exp2(float value) {
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
    return result;
}

// Tensor cores can flush subnormals; use scalar qk for affected score tiles.
__device__ bool split_tf32(float value, float& high, float& low) {
    high = wmma::__float_to_tf32(value);
    const float residual = value - high;
    low = wmma::__float_to_tf32(residual);
    const unsigned v = __float_as_uint(value) & 0x7fffffff;
    const unsigned h = __float_as_uint(high) & 0x7fffffff;
    const unsigned r = __float_as_uint(residual) & 0x7fffffff;
    return (v && v < 0x00800000) || h >= 0x7f800000 || (r && r < 0x00800000);
}

template<int d>
__device__ void copy_kv(float* destination, const float* K, const float* V,
                        long long offset, int N, int tile) {
    #pragma unroll
    for (int idx = threadIdx.x * 4; idx < kBc * d; idx += kThreads * 4) {
        const int row = tile * kBc + idx / d;
        const bool valid = row < N;
        const long long source = valid ? offset + static_cast<long long>(row) * d + idx % d : offset;
        __pipeline_memcpy_async(destination + idx, K + source, 16, valid ? 0 : 16);
        __pipeline_memcpy_async(destination + kBc * d + idx, V + source, 16, valid ? 0 : 16);
    }
    __pipeline_commit();
}

template<int d>
__global__ void flash_attention_v2_kernel(const float* __restrict__ Q,
                                         const float* __restrict__ K,
                                         const float* __restrict__ V,
                                         float* __restrict__ O, int N, float scale, int causal) {
    constexpr int buffers = d == 128 ? 1 : 2;
    constexpr int fragments = d / kLanesPerRow;
    extern __shared__ __align__(32) float shared[];
    float* q_tile = shared;
    float* kv = q_tile + kBr * d;
    float* scores = kv + buffers * 2 * kBc * d;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;
    const int q_start = blockIdx.z * kBr;
    const int q_row = q_start + tid / kLanesPerRow;
    const int column_lane = tid % kLanesPerRow;
    const long long offset = (static_cast<long long>(blockIdx.x) * gridDim.y + blockIdx.y) * N * d;
    for (int idx = tid; idx < kBr * d; idx += kThreads) {
        const int row = q_start + idx / d;
        q_tile[idx] = row < N ? Q[offset + static_cast<long long>(row) * d + idx % d] : 0.0f;
    }

    float output[fragments]{};
    float maximum = -INFINITY;
    float sum = 0.0f;
    const int end = causal ? min(N, q_start + kBr) : N;
    const int tiles = (end + kBc - 1) / kBc;
    copy_kv<d>(kv, K, V, offset, N, 0);
    for (int tile = 0; tile < tiles; ++tile) {
        __pipeline_wait_prior(0);
        __syncthreads();
        float* keys = kv + (tile % buffers) * 2 * kBc * d;
        float* values = keys + kBc * d;
        if constexpr (buffers == 2) {
            if (tile + 1 < tiles)
                copy_kv<d>(kv + ((tile + 1) & 1) * 2 * kBc * d, K, V, offset, N, tile + 1);
        }

        #pragma unroll
        for (int key_column = 0; key_column < kBc; key_column += 16) {
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
            wmma::fill_fragment(accumulator, 0.0f);
            bool scalar = false;
            #pragma unroll
            for (int x = 0; x < d; x += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a, a_low;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b, b_low;
                wmma::load_matrix_sync(a, q_tile + warp * 16 * d + x, d);
                wmma::load_matrix_sync(b, keys + key_column * d + x, d);
                bool unsafe = false;
                #pragma unroll
                for (int i = 0; i < a.num_elements; ++i)
                    unsafe |= split_tf32(a.x[i], a.x[i], a_low.x[i]);
                #pragma unroll
                for (int i = 0; i < b.num_elements; ++i)
                    unsafe |= split_tf32(b.x[i], b.x[i], b_low.x[i]);
                scalar |= __any_sync(0xffffffff, unsafe);
                // The low-low term is omitted; both cross terms restore qk accuracy.
                if (!scalar) {
                    wmma::mma_sync(accumulator, a_low, b, accumulator);
                    wmma::mma_sync(accumulator, a, b_low, accumulator);
                    wmma::mma_sync(accumulator, a, b, accumulator);
                }
            }
            float* destination = scores + warp * 16 * kBc + key_column;
            if (!scalar) {
                wmma::store_matrix_sync(destination, accumulator, kBc, wmma::mem_row_major);
            } else {
                for (int idx = lane; idx < 16 * 16; idx += 32) {
                    const int row = idx / 16;
                    const int key = idx % 16;
                    float dot = 0.0f;
                    for (int x = 0; x < d; ++x)
                        dot = fmaf(q_tile[(warp * 16 + row) * d + x], keys[(key_column + key) * d + x], dot);
                    destination[row * kBc + key] = dot;
                }
            }
        }
        __syncthreads();

        float weights[kBc];
        float tile_maximum = -INFINITY;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            const int key = tile * kBc + y;
            const float score = scores[(tid / kLanesPerRow) * kBc + y] * scale;
            weights[y] = q_row >= N || key >= N || (causal && key > q_row) ? -INFINITY : score;
            tile_maximum = fmaxf(tile_maximum, weights[y]);
        }
        const float next_maximum = fmaxf(maximum, tile_maximum);
        const float rescale = maximum == -INFINITY ? 0.0f : fast_exp2(maximum - next_maximum);
        float tile_sum = 0.0f;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            weights[y] = tile_maximum == -INFINITY ? 0.0f : fast_exp2(weights[y] - next_maximum);
            tile_sum += weights[y];
        }
        sum = rescale * sum + tile_sum;
        maximum = next_maximum;
        #pragma unroll
        for (int f = 0; f < fragments; ++f)
            output[f] *= rescale;
        #pragma unroll
        for (int y = 0; y < kBc; ++y) {
            #pragma unroll
            for (int f = 0; f < fragments; ++f)
                output[f] += weights[y] * values[y * d + f * kLanesPerRow + column_lane];
        }
        __syncthreads();
        if constexpr (buffers == 1) {
            if (tile + 1 < tiles)
                copy_kv<d>(kv, K, V, offset, N, tile + 1);
        }
    }
    if (q_row < N && sum > 0.0f) {
        const float inverse = 1.0f / sum;
        #pragma unroll
        for (int f = 0; f < fragments; ++f)
            O[offset + static_cast<long long>(q_row) * d + f * kLanesPerRow + column_lane] = output[f] * inverse;
    }
}

template<int d>
void launch(const float* Q, const float* K, const float* V, float* O, const AttnShape& shape) {
    constexpr int buffers = d == 128 ? 1 : 2;
    constexpr int bytes = (kBr * d + buffers * 2 * kBc * d + kBr * kBc) * sizeof(float);
    if constexpr (bytes > 48 * 1024)
        CUDA_CHECK(cudaFuncSetAttribute(flash_attention_v2_kernel<d>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    const dim3 grid(shape.B, shape.H, (shape.N + kBr - 1) / kBr);
    const float scale = 1.4426950408889634f / sqrtf(static_cast<float>(d));
    flash_attention_v2_kernel<d><<<grid, kThreads, bytes>>>(Q, K, V, O, shape.N, scale, shape.causal);
}

} // namespace

bool flash_v2_supported(int d) {
    return d == 32 || d == 64 || d == 128;
}

void launch_flash_attention_v2(const float* Q, const float* K, const float* V, float* O, const AttnShape& shape) {
    switch (shape.d) {
        case 32: launch<32>(Q, K, V, O, shape); break;
        case 64: launch<64>(Q, K, V, O, shape); break;
        case 128: launch<128>(Q, K, V, O, shape); break;
        default: fprintf(stderr, "flash v2: unsupported head dimension %d\n", shape.d); exit(EXIT_FAILURE);
    }
}
