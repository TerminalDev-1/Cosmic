// Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
// Phase 0: Honest Pure-CUDA PCIe Bandwidth, 3-Stream Overlap, and Macro-Step Amortization Benchmark
// Target: RTX 4060 Ti (8 GB VRAM, Ada Lovelace sm_89, PCIe Gen4 x8)

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x) do { \
    cudaError_t err = (x); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t st = (x); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS Error %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while (0)

static float elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

// Run realistic BF16 Tensor Core GEMMs for one transformer FFN block (fwd + bwd = 3x forward FLOPs):
//   Up/Gate: (N, D) x (D, 2*F)  +  Down: (N, F) x (F, D)  (x3 for fwd + bwd_dX + bwd_dW)
static void run_layer_gemms(
    cublasHandle_t handle,
    const __nv_bfloat16* X, const __nv_bfloat16* W1, __nv_bfloat16* H,
    const __nv_bfloat16* W2, __nv_bfloat16* Y,
    int N, int D, int F, int repeat_count
) {
    const float alpha = 1.0f, beta = 0.0f;
    for (int r = 0; r < repeat_count; r++) {
        // Forward-equivalent: (N, D) x (D, 2F) -> (N, 2F)
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            2 * F, N, D, &alpha,
            W1, CUDA_R_16BF, D,
            X,  CUDA_R_16BF, D,
            &beta, H, CUDA_R_16BF, 2 * F,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // Down-equivalent: (N, F) x (F, D) -> (N, D)
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
            D, N, F, &alpha,
            W2, CUDA_R_16BF, F,
            H,  CUDA_R_16BF, F,
            &beta, Y, CUDA_R_16BF, D,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("========================================================================\n");
    printf("Phase 0: Cosmic Transformer Pure-CUDA PCIe & Overlap Benchmark\n");
    printf("GPU: %s | VRAM: %.2f GB | Async Copy Engines: %d\n",
           prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.asyncEngineCount);
    printf("========================================================================\n\n");

    cudaStream_t s_comp, s_h2d, s_d2h;
    CUDA_CHECK(cudaStreamCreate(&s_comp));
    CUDA_CHECK(cudaStreamCreate(&s_h2d));
    CUDA_CHECK(cudaStreamCreate(&s_d2h));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, s_comp));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    // -------------------------------------------------------------------------
    // TEST 1: Raw Pinned-RAM PCIe Bandwidth (H2D, D2H, Full-Duplex H2D+D2H)
    // -------------------------------------------------------------------------
    const size_t BW_BYTES = 256ULL * 1024 * 1024; // 256 MB buffer
    void *h_src = nullptr, *h_dst = nullptr, *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_src, BW_BYTES));
    CUDA_CHECK(cudaMallocHost(&h_dst, BW_BYTES));
    CUDA_CHECK(cudaMalloc(&d_src, BW_BYTES));
    CUDA_CHECK(cudaMalloc(&d_dst, BW_BYTES));
    memset(h_src, 1, BW_BYTES);
    CUDA_CHECK(cudaMemset(d_src, 2, BW_BYTES));

    // Warmup PCIe (wakes link from Gen1 idle -> Gen4 active)
    for (int i = 0; i < 4; i++) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, BW_BYTES, cudaMemcpyHostToDevice, s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, BW_BYTES, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const int BW_ITERS = 16;
    // H2D only
    CUDA_CHECK(cudaEventRecord(ev0, s_h2d));
    for (int i = 0; i < BW_ITERS; i++)
        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, BW_BYTES, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(cudaEventRecord(ev1, s_h2d));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float h2d_ms = elapsed_ms(ev0, ev1);
    double h2d_gbs = (double)BW_BYTES * BW_ITERS / (h2d_ms * 1e6);

    // D2H only
    CUDA_CHECK(cudaEventRecord(ev0, s_d2h));
    for (int i = 0; i < BW_ITERS; i++)
        CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, BW_BYTES, cudaMemcpyDeviceToHost, s_d2h));
    CUDA_CHECK(cudaEventRecord(ev1, s_d2h));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float d2h_ms = elapsed_ms(ev0, ev1);
    double d2h_gbs = (double)BW_BYTES * BW_ITERS / (d2h_ms * 1e6);

    // Simultaneous Full-Duplex H2D + D2H
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int i = 0; i < BW_ITERS; i++) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, BW_BYTES, cudaMemcpyHostToDevice, s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, BW_BYTES, cudaMemcpyDeviceToHost, s_d2h));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float duplex_ms = elapsed_ms(ev0, ev1);
    double duplex_gbs = (double)(2 * BW_BYTES) * BW_ITERS / (duplex_ms * 1e6);

    printf("[TEST 1] Real Pinned-RAM PCIe Bandwidth (256 MB x %d iters):\n", BW_ITERS);
    printf("  H2D Only:               %6.2f GB/s\n", h2d_gbs);
    printf("  D2H Only:               %6.2f GB/s\n", d2h_gbs);
    printf("  Full-Duplex (H2D+D2H):  %6.2f GB/s  (%.2fx unidirectional)\n\n",
           duplex_gbs, duplex_gbs / ((h2d_gbs + d2h_gbs) * 0.5));

    // -------------------------------------------------------------------------
    // TEST 2: 3-Stream Overlap (Compute vs Compute + Simultaneous H2D/D2H)
    // Realistic FFN block: D=1536, F=3072 -> 3*D*F = 14.15M params
    //   INT8 weight + INT8 grad transfer per layer = 14.15 MB H2D + 14.15 MB D2H
    //   Compute per layer (fwd+bwd = 3x forward GEMMs) * K loops
    // -------------------------------------------------------------------------
    const int D = 1536, F = 3072;
    const size_t LAYER_PARAMS = 3ULL * D * F; // 14,155,776 params
    const size_t XFER_INT8_BYTES = LAYER_PARAMS; // 14.15 MB (1 B/param INT8)
    const int MAX_N = 4096;

    __nv_bfloat16 *d_X, *d_H, *d_Y, *d_W1, *d_W2;
    CUDA_CHECK(cudaMalloc(&d_X,  (size_t)MAX_N * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_H,  (size_t)MAX_N * 2 * F * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y,  (size_t)MAX_N * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_W1, (size_t)D * 2 * F * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_W2, (size_t)F * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_X,  0, (size_t)MAX_N * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_W1, 0, (size_t)D * 2 * F * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_W2, 0, (size_t)F * D * sizeof(__nv_bfloat16)));

    // Warmup Tensor Cores
    run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, 2048, D, F, 3);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("[TEST 2] 3-Stream Overlap (Layer = 14.16M params | 14.16 MB INT8 H2D + 14.16 MB INT8 D2H):\n");
    printf("  Tokens N | Loops K | Pure VRAM (ms) | Overlapped (ms) | Overhead  | Achieved TFLOPS\n");
    printf("  ---------|---------|----------------|-----------------|-----------|----------------\n");

    const int Ns[] = {512, 1024, 2048, 4096};
    const int Ks[] = {1, 3};
    const int LAYERS = 16;

    for (int ki = 0; ki < 2; ki++) {
        int K = Ks[ki];
        for (int ni = 0; ni < 4; ni++) {
            int N = Ns[ni];
            // 1. Pure VRAM compute (LAYERS layers, fwd+bwd = 3 * K GEMM sets)
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0, s_comp));
            for (int l = 0; l < LAYERS; l++) {
                run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N, D, F, 3 * K);
            }
            CUDA_CHECK(cudaEventRecord(ev1, s_comp));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float pure_ms = elapsed_ms(ev0, ev1);

            // 2. 3-Stream Overlapped: stream_h2d + stream_d2h running simultaneously with stream_comp!
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0, 0));
            for (int l = 0; l < LAYERS; l++) {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, XFER_INT8_BYTES, cudaMemcpyHostToDevice, s_h2d));
                run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N, D, F, 3 * K);
                CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, XFER_INT8_BYTES, cudaMemcpyDeviceToHost, s_d2h));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev1, 0));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ov_ms = elapsed_ms(ev0, ev1);

            double overhead_pct = ((ov_ms - pure_ms) / pure_ms) * 100.0;
            // FLOPs = LAYERS * (3 * K) * (2 * N * D * 2F + 2 * N * F * D) = LAYERS * 3 * K * 6 * N * D * F
            double flops = (double)LAYERS * (3.0 * K) * 6.0 * (double)N * (double)D * (double)F;
            double tflops = flops / (pure_ms * 1e9);
            printf("  %8d | %7d | %14.2f | %15.2f | %+7.2f%% | %10.2f TF\n",
                   N, K, pure_ms, ov_ms, overhead_pct, tflops);
        }
    }
    printf("\n");

    // -------------------------------------------------------------------------
    // TEST 3: Real Macro-Step Amortization (2.5B & 4.0B Sparse MoE, 450M Active, K=3 Loops)
    //   Micro-batch N = 2048 tokens, A = 16 micro-batches/macro-step = 32,768 tokens/step
    //   Compare:
    //     A) 100% Pure VRAM (--opt-gpu): 0 PCIe traffic
    //     B) Cosmic Transformer (--opt-ram): 0 PCIe on micro 1..15; overlapped INT8 grad D2H + INT8 weight H2D on micro 16
    //     C) Old Cosmic v0.7 Broken Pattern: Serial Stream-0 4.09 GB H2D + 4.09 GB D2H on EVERY micro-batch!
    // -------------------------------------------------------------------------
    printf("[TEST 3] Full Macro-Step Simulation (450M Active, K=3 Loops, N=2048, A=16 = 32,768 toks/step):\n");
    // 450M active params across 16 layers = ~28.1M active params/layer -> 2x our 14.16M FFN block per layer
    const int N_MICRO = 2048;
    const int A_STEPS = 16;
    const int ACTIVE_BLOCKS_PER_MICRO = 32; // 32 * 14.16M = 453M active params!

    // Measure Mode A: 100% Pure VRAM (16 micro-batches, K=3 loops, fwd+bwd)
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0, s_comp));
    for (int a = 0; a < A_STEPS; a++) {
        for (int b = 0; b < ACTIVE_BLOCKS_PER_MICRO; b++) {
            run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N_MICRO, D, F, 3 * 3); // fwd+bwd * K=3
        }
    }
    CUDA_CHECK(cudaEventRecord(ev1, s_comp));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float mode_a_ms = elapsed_ms(ev0, ev1);
    double mode_a_tps = (double)(N_MICRO * A_STEPS) / (mode_a_ms * 1e-3);

    // Measure Mode B (2.5B unique): 2.5 GB INT8 grad D2H + 2.5 GB INT8 weight H2D overlapped on final micro-batch
    const size_t CHUNK_25B = 2500ULL * 1024 * 1024 / ACTIVE_BLOCKS_PER_MICRO; // ~78.1 MB per block on final micro
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int a = 0; a < A_STEPS; a++) {
        int is_last = (a == A_STEPS - 1);
        for (int b = 0; b < ACTIVE_BLOCKS_PER_MICRO; b++) {
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, CHUNK_25B, cudaMemcpyHostToDevice, s_h2d));
                CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, CHUNK_25B, cudaMemcpyDeviceToHost, s_d2h));
            }
            run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N_MICRO, D, F, 3 * 3);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float mode_b25_ms = elapsed_ms(ev0, ev1);
    double mode_b25_tps = (double)(N_MICRO * A_STEPS) / (mode_b25_ms * 1e-3);

    // Measure Mode B (4.0B unique): 4.0 GB INT8 grad D2H + 4.0 GB INT8 weight H2D overlapped on final micro-batch
    const size_t CHUNK_40B = 4000ULL * 1024 * 1024 / ACTIVE_BLOCKS_PER_MICRO; // 125 MB per block on final micro
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int a = 0; a < A_STEPS; a++) {
        int is_last = (a == A_STEPS - 1);
        for (int b = 0; b < ACTIVE_BLOCKS_PER_MICRO; b++) {
            if (is_last) {
                CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, CHUNK_40B, cudaMemcpyHostToDevice, s_h2d));
                CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, CHUNK_40B, cudaMemcpyDeviceToHost, s_d2h));
            }
            run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N_MICRO, D, F, 3 * 3);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float mode_b40_ms = elapsed_ms(ev0, ev1);
    double mode_b40_tps = (double)(N_MICRO * A_STEPS) / (mode_b40_ms * 1e-3);

    // Measure Mode C (Old Cosmic v0.7 Broken Pattern): Serial Stream-0 4.09 GB H2D + 4.09 GB D2H EVERY micro-batch!
    // Run 4 micro-batches and scale to 16 so we don't waste 30s waiting on old broken PCIe!
    const size_t CHUNK_OLD = 4096ULL * 1024 * 1024 / ACTIVE_BLOCKS_PER_MICRO; // 128 MB per block EVERY micro
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int a = 0; a < 4; a++) {
        for (int b = 0; b < ACTIVE_BLOCKS_PER_MICRO; b++) {
            CUDA_CHECK(cudaMemcpyAsync(d_dst, h_src, CHUNK_OLD, cudaMemcpyHostToDevice, 0));
            run_layer_gemms(cublas, d_X, d_W1, d_H, d_W2, d_Y, N_MICRO, D, F, 3 * 3);
            CUDA_CHECK(cudaMemcpyAsync(h_dst, d_src, CHUNK_OLD, cudaMemcpyDeviceToHost, 0));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float mode_c_ms = elapsed_ms(ev0, ev1) * 4.0f; // scaled from 4 -> 16 micro-batches
    double mode_c_tps = (double)(N_MICRO * A_STEPS) / (mode_c_ms * 1e-3);

    printf("  Mode A — 100%% Pure VRAM (--opt-gpu):             %8.1f ms | %7.0f tok/s |   +0.00%% (baseline)\n",
           mode_a_ms, mode_a_tps);
    printf("  Mode B — 2.5B Unique Hidden-PCIe (--opt-ram):    %8.1f ms | %7.0f tok/s | %+7.2f%% overhead\n",
           mode_b25_ms, mode_b25_tps, ((mode_b25_ms - mode_a_ms) / mode_a_ms) * 100.0);
    printf("  Mode B — 4.0B Unique Hidden-PCIe (--opt-ram):    %8.1f ms | %7.0f tok/s | %+7.2f%% overhead\n",
           mode_b40_ms, mode_b40_tps, ((mode_b40_ms - mode_a_ms) / mode_a_ms) * 100.0);
    printf("  Mode C — Old Cosmic v0.7 Serial PCIe/Micro:      %8.1f ms | %7.0f tok/s | %+7.2f%% overhead (BROKEN!)\n",
           mode_c_ms, mode_c_tps, ((mode_c_ms - mode_a_ms) / mode_a_ms) * 100.0);

    CUDA_CHECK(cudaFreeHost(h_src));
    CUDA_CHECK(cudaFreeHost(h_dst));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_H));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_W1));
    CUDA_CHECK(cudaFree(d_W2));
    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(s_comp));
    CUDA_CHECK(cudaStreamDestroy(s_h2d));
    CUDA_CHECK(cudaStreamDestroy(s_d2h));
    return 0;
}
