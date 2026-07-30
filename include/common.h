#pragma once

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(err_));            \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

#define CUDA_CHECK_KERNEL()                                                   \
    do {                                                                      \
        CUDA_CHECK(cudaGetLastError());                                       \
        CUDA_CHECK(cudaDeviceSynchronize());                                  \
    } while (0)

struct AttnShape {
    int B;
    int H;
    int N;
    int d;
    bool causal;   // if true, query position i may only attend to keys j <= i

    // Number of floats in one Q/K/V/O tensor.
    long long qkv_elems() const { return (long long)B * H * N * d; }
    // Number of floats in the per-row softmax statistics (l and m), one scalar per query row.
    long long lm_elems()  const { return (long long)B * H * N; }
    // Number of floats in a materialized attention matrix (naive path only).
    long long score_elems() const { return (long long)B * H * N * N; }

    double flops() const {
        double f = 4.0 * (double)B * H * N * N * d;
        return causal ? f * 0.5 : f;
    }
};

class GpuTimer {
public:
    GpuTimer()  { CUDA_CHECK(cudaEventCreate(&start_)); CUDA_CHECK(cudaEventCreate(&stop_)); }
    ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }

    void start() { CUDA_CHECK(cudaEventRecord(start_)); }

    // returns elapsed milliseconds. blocks until the work is done.
    float stop() {
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_, stop_;
};

inline float median_of(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

struct MaxError {
    double max_abs = 0.0;   // largest |a - b|
    double max_rel = 0.0;   // largest |a - b| / max(|b|, eps)
    long long bad  = 0;     // count of elements failing the tolerance
    long long total = 0;
};

inline MaxError compare(const float* got, const float* want, long long n,
                        double atol = 1e-4, double rtol = 1e-3) {
    MaxError e;
    e.total = n;
    for (long long i = 0; i < n; ++i) {
        double a = got[i], b = want[i];
        if (std::isnan(a) || std::isnan(b) || std::isinf(a) != std::isinf(b)) {
            e.bad++;
            e.max_abs = INFINITY;
            e.max_rel = INFINITY;
            continue;
        }
        double abs_err = std::fabs(a - b);
        double rel_err = abs_err / std::max(std::fabs(b), 1e-12);
        e.max_abs = std::max(e.max_abs, abs_err);
        e.max_rel = std::max(e.max_rel, rel_err);
        if (abs_err > atol + rtol * std::fabs(b)) e.bad++;
    }
    return e;
}

inline void fill_random(float* p, long long n, unsigned seed) {
    unsigned state = seed | 1u;
    for (long long i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;             
        float u = (float)(state >> 8) / (float)(1u << 24);  
        p[i] = (u - 0.5f) * 2.0f;                           
    }
}
