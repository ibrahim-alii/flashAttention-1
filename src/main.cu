#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include "common.h"
#include "reference.h"
#include "attention.h"

struct DeviceBuffers {
    float *Q = nullptr, *K = nullptr, *V = nullptr;
    float *O = nullptr, *l = nullptr, *m = nullptr;
    float *S = nullptr;   

    void alloc(const AttnShape& s, bool with_scratch) {
        const size_t qkv = (size_t)s.qkv_elems() * sizeof(float);
        const size_t lm  = (size_t)s.lm_elems()  * sizeof(float);
        CUDA_CHECK(cudaMalloc(&Q, qkv));
        CUDA_CHECK(cudaMalloc(&K, qkv));
        CUDA_CHECK(cudaMalloc(&V, qkv));
        CUDA_CHECK(cudaMalloc(&O, qkv));
        CUDA_CHECK(cudaMalloc(&l, lm));
        CUDA_CHECK(cudaMalloc(&m, lm));
        if (with_scratch)
            CUDA_CHECK(cudaMalloc(&S, (size_t)s.score_elems() * sizeof(float)));
    }
    void free_all() {
        cudaFree(Q); cudaFree(K); cudaFree(V);
        cudaFree(O); cudaFree(l); cudaFree(m); cudaFree(S);
        Q = K = V = O = l = m = S = nullptr;
    }
};

static bool run_correctness(const AttnShape& s) {
    printf("  shape B=%d H=%d N=%d d=%d causal=%d\n",
           s.B, s.H, s.N, s.d, (int)s.causal);

    const long long n = s.qkv_elems();
    std::vector<float> hQ(n), hK(n), hV(n);
    std::vector<float> hRef(n), hNaive(n), hFlash(n);

    fill_random(hQ.data(), n, 1u);
    fill_random(hK.data(), n, 2u);
    fill_random(hV.data(), n, 3u);

    attention_reference(hQ.data(), hK.data(), hV.data(), hRef.data(), s);

    DeviceBuffers buf;
    buf.alloc(s, true);
    const size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaMemcpy(buf.Q, hQ.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.K, hK.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.V, hV.data(), bytes, cudaMemcpyHostToDevice));

    launch_naive_attention(buf.Q, buf.K, buf.V, buf.O, buf.S, s);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(hNaive.data(), buf.O, bytes, cudaMemcpyDeviceToHost));

    launch_flash_attention_v1(buf.Q, buf.K, buf.V, buf.O, buf.l, buf.m, s);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemcpy(hFlash.data(), buf.O, bytes, cudaMemcpyDeviceToHost));

    buf.free_all();

    MaxError en = compare(hNaive.data(), hRef.data(), n);
    MaxError ef = compare(hFlash.data(), hRef.data(), n);

    printf("    naive  vs cpu-ref : max_abs=%.3e max_rel=%.3e  %s\n",
           en.max_abs, en.max_rel, en.bad ? "FAIL" : "ok");
    printf("    flash  vs cpu-ref : max_abs=%.3e max_rel=%.3e  %s\n",
           ef.max_abs, ef.max_rel, ef.bad ? "FAIL" : "ok");
    if (en.bad) printf("      %lld / %lld elements out of tolerance\n", en.bad, en.total);
    if (ef.bad) printf("      %lld / %lld elements out of tolerance\n", ef.bad, ef.total);

    return en.bad == 0 && ef.bad == 0;
}

static void run_benchmark(const AttnShape& s, int iters, bool include_naive) {
    const long long n = s.qkv_elems();
    std::vector<float> hQ(n), hK(n), hV(n);
    fill_random(hQ.data(), n, 11u);
    fill_random(hK.data(), n, 22u);
    fill_random(hV.data(), n, 33u);

    const double scratch_mb = (double)s.score_elems() * sizeof(float) / (1024.0 * 1024.0);
    printf("  naive N x N scratch buffer: %.1f MB\n", scratch_mb);
    printf("  flash N x N scratch buffer: 0.0 MB  (never materialized)\n");

    DeviceBuffers buf;
    buf.alloc(s, include_naive);
    const size_t bytes = (size_t)n * sizeof(float);
    CUDA_CHECK(cudaMemcpy(buf.Q, hQ.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.K, hK.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(buf.V, hV.data(), bytes, cudaMemcpyHostToDevice));

    const double gflop = s.flops() / 1e9;
    GpuTimer timer;

    const int warmup = 5;

    if (include_naive) {
        for (int i = 0; i < warmup; ++i)
            launch_naive_attention(buf.Q, buf.K, buf.V, buf.O, buf.S, s);
        CUDA_CHECK_KERNEL();

        std::vector<float> times;
        times.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            timer.start();
            launch_naive_attention(buf.Q, buf.K, buf.V, buf.O, buf.S, s);
            times.push_back(timer.stop());
        }
        const float ms = median_of(times);
        printf("  naive : %8.3f ms   %7.2f GFLOP/s\n", ms, gflop / (ms / 1000.0));
    }

    for (int i = 0; i < warmup; ++i)
        launch_flash_attention_v1(buf.Q, buf.K, buf.V, buf.O, buf.l, buf.m, s);
    CUDA_CHECK_KERNEL();

    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        timer.start();
        launch_flash_attention_v1(buf.Q, buf.K, buf.V, buf.O, buf.l, buf.m, s);
        times.push_back(timer.stop());
    }
    const float ms = median_of(times);
    printf("  flash : %8.3f ms   %7.2f GFLOP/s\n", ms, gflop / (ms / 1000.0));

    buf.free_all();
}

static void usage(const char* prog) {
    printf("usage: %s [options]\n"
           "  --B N          batch size            (default 4)\n"
           "  --H N          number of heads       (default 8)\n"
           "  --N N          sequence length       (default 1024)\n"
           "  --d N          head dimension        (default 64)\n"
           "  --causal       enable causal masking (default off)\n"
           "  --iters N      timed iterations      (default 50)\n"
           "  --no-naive     skip the naive baseline (it is slow and\n"
           "                 memory-hungry at large N)\n"
           "  --check-only   run correctness tests and exit\n"
           "\n"
           "Overriding --N, --d, or --causal adds that shape to the correctness\n"
           "suite, so a benchmarked shape is never an unverified one.\n", prog);
}

int main(int argc, char** argv) {
    AttnShape s{4, 8, 1024, 64, false};
    int  iters         = 50;
    bool include_naive = true;
    bool check_only    = false;

    bool custom_shape = false;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--B")     && i + 1 < argc) s.B = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--H")     && i + 1 < argc) s.H = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N")     && i + 1 < argc) { s.N = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--d")     && i + 1 < argc) { s.d = atoi(argv[++i]); custom_shape = true; }
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--causal"))     { s.causal = true; custom_shape = true; }
        else if (!strcmp(argv[i], "--no-naive"))   include_naive = false;
        else if (!strcmp(argv[i], "--check-only")) check_only = true;
        else { usage(argv[0]); return 1; }
    }

    if (s.B < 1 || s.H < 1 || s.N < 1 || s.d < 1 || iters < 1) {
        fprintf(stderr, "error: --B, --H, --N, --d, and --iters must all be >= 1 "
                        "(got B=%d H=%d N=%d d=%d iters=%d)\n",
                s.B, s.H, s.N, s.d, iters);
        return 1;
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int mem_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    printf("device: %s  sm_%d%d  %d SMs  %.1f GB  %.0f GB/s peak HBM\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / 1e9,
           2.0 * mem_clock_khz * (prop.memoryBusWidth / 8) / 1.0e6);

    size_t smem = 0, smem_limit = 0;
    flash_v1_shared_mem_ok(s.d, &smem, &smem_limit);
    printf("flash v1 shared memory: %zu bytes/block (device max %zu)\n\n",
           smem, smem_limit);

    printf("== correctness ==\n");
    bool ok = true;
    ok &= run_correctness(AttnShape{2, 3, 132,  64, false});
    ok &= run_correctness(AttnShape{2, 3, 132,  64, true});
    ok &= run_correctness(AttnShape{1, 2,  17,  32, true});
    ok &= run_correctness(AttnShape{1, 2,  96, 128, false});

    if (custom_shape) {
        AttnShape cs{1, 1, s.N, s.d, s.causal};
        printf("  (requested shape, B and H pinned to 1 -- CPU oracle is O(N^2 d))\n");
        ok &= run_correctness(cs);
    }
    printf("  => %s\n\n", ok ? "ALL PASS" : "FAILURES PRESENT");

    if (!ok) {
        printf("Correctness failed. Not benchmarking a broken kernel.\n");
        return 1;
    }
    if (check_only) return 0;

    printf("== benchmark ==\n");
    if (include_naive) {
        const double gb = (double)s.score_elems() * sizeof(float) / 1e9;
        if (gb > 1.5) {
            printf("  (skipping naive: its N x N scratch would need %.1f GB)\n", gb);
            include_naive = false;
        }
    }
    run_benchmark(s, iters, include_naive);
    return 0;
}
