// Standalone self-test of the Cosmic Context kernels (cosmic_context.cuh): forward vs a CPU double-precision reference,
// backward vs central finite differences of that reference (strength / slot choice frozen from the unperturbed run,
// matching the kernel's "no gradient through strength" rule). Copyright (c) 2026 Talmeez Ahmad (Apache-2.0).
// Build: nvcc -O3 -arch=sm_89 cuda\ctx_selftest.cu -o ctx_selftest.exe     Run: ctx_selftest.exe [N S]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include "cosmic_context.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

// CPU reference. If rec_bias/rec_slot are non-NULL the run records the (detached) log-strength bias per step and slot;
// if use_frozen is set it replays them instead of recomputing the strength dynamics.
static void ref_fwd(const double* proj, double* r, int T, int N, int S, std::vector<double>* bias, std::vector<int>* slots, bool use_frozen) {
    int P = 3 * S + 1;
    double c = 1.0 / sqrt((double)S);
    std::vector<double> K((size_t)N * S, 0.0), V((size_t)N * S, 0.0), str(N, 0.0), dec(N, 0.0), p(N);
    if (!use_frozen) { bias->assign((size_t)T * N, 0.0); slots->assign(T, 0); }
    for (int t = 0; t < T; t++) {
        const double* pt = proj + (size_t)t * P;
        double mx = -1e300;
        for (int i = 0; i < N; i++) {
            double s = 0; for (int k = 0; k < S; k++) s += pt[k] * K[(size_t)i * S + k];
            double b = use_frozen ? (*bias)[(size_t)t * N + i] : log(str[i] + 1e-3);
            if (!use_frozen) (*bias)[(size_t)t * N + i] = b;
            p[i] = s * c + b; mx = fmax(mx, p[i]);
        }
        double sum = 0; for (int i = 0; i < N; i++) { p[i] = exp(p[i] - mx); sum += p[i]; }
        for (int i = 0; i < N; i++) p[i] /= sum;
        for (int k = 0; k < S; k++) { double acc = 0; for (int i = 0; i < N; i++) acc += p[i] * V[(size_t)i * S + k]; r[(size_t)t * S + k] = acc; }
        int sl;
        if (use_frozen) sl = (*slots)[t];
        else {
            double best = 1e30; sl = 0;
            for (int i = 0; i < N; i++) { str[i] = fmin(1.0, str[i] * dec[i] + 0.5 * p[i]); if (str[i] < best) { best = str[i]; sl = i; } }
            (*slots)[t] = sl;
        }
        for (int k = 0; k < S; k++) { K[(size_t)sl * S + k] = pt[S + k]; V[(size_t)sl * S + k] = pt[2 * S + k]; }
        if (!use_frozen) { str[sl] = 1.0; dec[sl] = 1.0 / (1.0 + exp(-(pt[3 * S] + 4.0))); }
    }
}


static void bench(int B, int T, int N, int S) {
    int P = 3 * S + 1, nch = (T + CTX_CHUNK - 1) / CTX_CHUNK;
    size_t NT = (size_t)B * T, SZ = ctx_state_floats(N, S);
    std::vector<float> h(NT * P); std::mt19937 g(1); std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : h) v = nd(g);
    float *d_proj, *d_r, *d_R, *d_dproj, *d_state, *d_dstate, *d_snap, *d_cbuf;
    CK(cudaMalloc(&d_proj, NT * P * 4)); CK(cudaMalloc(&d_dproj, NT * P * 4));
    CK(cudaMalloc(&d_r, NT * S * 4)); CK(cudaMalloc(&d_R, NT * S * 4));
    CK(cudaMalloc(&d_state, B * SZ * 4)); CK(cudaMalloc(&d_dstate, B * 2ULL * N * S * 4));
    CK(cudaMalloc(&d_snap, (size_t)B * nch * SZ * 4)); CK(cudaMalloc(&d_cbuf, (size_t)B * CTX_CHUNK * SZ * 4));
    CK(cudaMemcpy(d_proj, h.data(), NT * P * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_R, 0, NT * S * 4));
    cudaEvent_t a, b2, c; cudaEventCreate(&a); cudaEventCreate(&b2); cudaEventCreate(&c);
    size_t sm = ctx_smem_bytes(N, S);
    cudaEventRecord(a);
    cosmic_ctx_fwd_kernel<<<B, 256, sm>>>(d_proj, d_r, d_state, T, N, S, NULL);
    cudaEventRecord(b2);
    cosmic_ctx_bwd_kernel<<<B, 256, sm>>>(d_proj, d_R, d_dproj, d_state, d_dstate, d_snap, d_cbuf, T, N, S, NULL);
    cudaEventRecord(c); CK(cudaDeviceSynchronize());
    float f, bw; cudaEventElapsedTime(&f, a, b2); cudaEventElapsedTime(&bw, b2, c);
    double mem = (double)B * (SZ * (1.0 + nch + CTX_CHUNK) + 2.0 * N * S) * 4 / 1e6;
    printf("BENCH B=%d T=%d N=%d S=%d (one layer): forward %.1f ms, backward %.1f ms, scratch %.0f MB; x12 layers = %.0f ms fwd + %.0f ms bwd per micro-step\n",
           B, T, N, S, f, bw, mem, f * 12, bw * 12);
}

int main(int argc, char** argv) {
    if (argc > 5) { bench(atoi(argv[4]), atoi(argv[5]), atoi(argv[1]), atoi(argv[2])); return 0; }
    int N = argc > 1 ? atoi(argv[1]) : 24, S = argc > 2 ? atoi(argv[2]) : 16;
    const int B = 2, T = 3 * CTX_CHUNK + 11;
    int P = 3 * S + 1, nch = (T + CTX_CHUNK - 1) / CTX_CHUNK;
    size_t NT = (size_t)B * T, SZ = ctx_state_floats(N, S);
    std::mt19937 g(1234); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h_proj(NT * P), h_R(NT * S);
    for (auto& v : h_proj) v = nd(g);
    for (auto& v : h_R) v = nd(g);
    float *d_proj, *d_r, *d_R, *d_dproj, *d_state, *d_dstate, *d_snap, *d_cbuf;
    CK(cudaMalloc(&d_proj, NT * P * 4)); CK(cudaMalloc(&d_dproj, NT * P * 4));
    CK(cudaMalloc(&d_r, NT * S * 4)); CK(cudaMalloc(&d_R, NT * S * 4));
    CK(cudaMalloc(&d_state, B * SZ * 4)); CK(cudaMalloc(&d_dstate, B * 2ULL * N * S * 4));
    CK(cudaMalloc(&d_snap, (size_t)B * nch * SZ * 4)); CK(cudaMalloc(&d_cbuf, (size_t)B * CTX_CHUNK * SZ * 4));
    CK(cudaMemcpy(d_proj, h_proj.data(), NT * P * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_R, h_R.data(), NT * S * 4, cudaMemcpyHostToDevice));
    cosmic_ctx_fwd_kernel<<<B, 256, ctx_smem_bytes(N, S)>>>(d_proj, d_r, d_state, T, N, S, NULL);
    cosmic_ctx_bwd_kernel<<<B, 256, ctx_smem_bytes(N, S)>>>(d_proj, d_R, d_dproj, d_state, d_dstate, d_snap, d_cbuf, T, N, S, NULL);
    CK(cudaDeviceSynchronize());
    std::vector<float> h_r(NT * S), h_dproj(NT * P);
    CK(cudaMemcpy(h_r.data(), d_r, NT * S * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dproj.data(), d_dproj, NT * P * 4, cudaMemcpyDeviceToHost));

    int fails = 0, evict_steps = 0;
    double max_fwd = 0, max_bwd = 0;
    std::vector<double> dp((size_t)T * P), rr((size_t)T * S), bias; std::vector<int> slots;
    for (int b = 0; b < B; b++) {
        for (size_t i = 0; i < (size_t)T * P; i++) dp[i] = h_proj[(size_t)b * T * P + i];
        ref_fwd(dp.data(), rr.data(), T, N, S, &bias, &slots, false);
        for (int t = 0; t < T; t++) if (slots[t] >= 0 && t >= N) evict_steps++;
        for (size_t i = 0; i < (size_t)T * S; i++) {
            double e = fabs(rr[i] - h_r[(size_t)b * T * S + i]);
            max_fwd = fmax(max_fwd, e);
            if (e > 1e-3 * (1.0 + fabs(rr[i]))) fails++;
        }
        for (int trial = 0; trial < 64; trial++) {
            int t = (trial * 37) % T, f = (trial * 53 + b * 7) % P;
            if (f == 3 * S) f = 0;                                    // z has no gradient by design
            size_t idx = (size_t)t * P + f;
            double h = 1e-4, orig = dp[idx], lp = 0, lm = 0;
            dp[idx] = orig + h; ref_fwd(dp.data(), rr.data(), T, N, S, &bias, &slots, true);
            for (size_t i = 0; i < (size_t)T * S; i++) lp += rr[i] * h_R[(size_t)b * T * S + i];
            dp[idx] = orig - h; ref_fwd(dp.data(), rr.data(), T, N, S, &bias, &slots, true);
            for (size_t i = 0; i < (size_t)T * S; i++) lm += rr[i] * h_R[(size_t)b * T * S + i];
            dp[idx] = orig;
            double num = (lp - lm) / (2 * h), ana = h_dproj[(size_t)b * T * P + idx];
            double e = fabs(num - ana);
            max_bwd = fmax(max_bwd, e / (1.0 + fabs(num)));
            if (e > 2e-3 * (1.0 + fabs(num))) { fails++; if (fails < 8) printf("  bwd mismatch b=%d t=%d f=%d num=%.6g ana=%.6g\n", b, t, f, num, ana); }
        }
    }
    printf("COSMIC CONTEXT self-test N=%d S=%d T=%d: max fwd err %.3e | max bwd rel err %.3e | evicting steps %d | failed checks %d -> %s\n",
           N, S, T, max_fwd, max_bwd, evict_steps, fails, fails == 0 ? "PASS" : "FAIL");
    return fails ? 1 : 0;
}
