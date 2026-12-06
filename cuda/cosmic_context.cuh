// Cosmic Context (Evo V3, rev. 3): a fixed-size, self-cleaning context window per layer. Tokens read it directly.
// Copyright (c) 2026 Talmeez Ahmad (Apache-2.0). Design: COSMIC_ATTENTION_EVO.md. Kernels only: no engine wiring yet.
//
// Each sequence carries N entries; entry i = key K_i (S floats), value V_i (S floats), strength str_i, dimming rate dec_i.
// Per token t, from its projection pt = [q (S) | k (S) | v (S) | z (1)]:
//   READ  (entries as they were BEFORE this token, strictly causal):
//         sc_i = (q . K_i) / sqrt(S) + log(str_i + 1e-3),  p = softmax(sc),  r_t = sum_i p_i V_i      -> r_t (S) is the output
//   DIM + BRIGHTEN (no gradient):   str_i <- min(1, str_i * dec_i + 0.5 p_i)
//   WRITE:  slot = argmin_i str_i (lowest index on ties);  K_slot = k, V_slot = v, str_slot = 1, dec_slot = sigmoid(z + 4)
// Entries are never blended: a write REPLACES the dimmest entry, so recall stays exact while the entry lives.
// Strength, the dimming rate and the choice of slot are non-differentiable in this first version: z gets zero gradient
// (a learned dimming rate needs the strength path differentiated, a later step). Gradients flow through q, k, v.
// Backward replays the forward from snapshots every CTX_CHUNK tokens (as the slots kernel does).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#define CTX_CHUNK 32

#ifndef CTX_WARP_SUM_DEFINED
#define CTX_WARP_SUM_DEFINED
__device__ __forceinline__ float ctx_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
#endif

// state layout per sequence: [K (N*S) | V (N*S) | str (N) | dec (N)]
__host__ __device__ inline size_t ctx_state_floats(int N, int S) { return 2ULL * N * S + 2ULL * N; }
static size_t ctx_smem_bytes(int N, int S) { return (size_t)(2 * S + 2 * N + 4) * sizeof(float); }

// Softmax of sc[0..N) in place (warp 0 only; caller syncs around it).
__device__ __forceinline__ void ctx_softmax_warp0(float* sp, int N) {
    int lane = threadIdx.x & 31;
    float mx = -1e30f;
    for (int i = lane; i < N; i += 32) mx = fmaxf(mx, sp[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.0f;
    for (int i = lane; i < N; i += 32) { float e = expf(sp[i] - mx); sp[i] = e; sum += e; }
    sum = ctx_warp_sum(sum);
    float inv = 1.0f / sum;
    for (int i = lane; i < N; i += 32) sp[i] *= inv;
}

// argmin of (min(1, str_i * dec_i + 0.5 p_i)), lowest index on ties; optionally commits the new strengths.
__device__ __forceinline__ int ctx_strength_argmin_warp0(float* str, const float* dec, const float* sp, int N, bool commit) {
    int lane = threadIdx.x & 31;
    float best = 1e30f; int bi = 0x7fffffff;
    for (int i = lane; i < N; i += 32) {
        float v = fminf(1.0f, str[i] * dec[i] + 0.5f * sp[i]);
        if (commit) str[i] = v;
        if (v < best || (v == best && i < bi)) { best = v; bi = i; }
    }
    for (int o = 16; o > 0; o >>= 1) {
        float ob = __shfl_xor_sync(0xffffffffu, best, o);
        int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ob < best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    return bi;
}

// shared (floats): sq[S] skw[S] sp[N] sds[N] misc[4]   (misc[0] = slot, as float bits via int cast)
__device__ void ctx_scores_softmax(const float* sq, const float* K, const float* str, float* sp, int N, int S) {
    int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
    const float c = rsqrtf((float)S);
    for (int i = warp; i < N; i += nw) {
        float acc = 0.0f;
        for (int s = lane; s < S; s += 32) acc += sq[s] * K[(size_t)i * S + s];
        acc = ctx_warp_sum(acc);
        if (lane == 0) sp[i] = acc * c + logf(str[i] + 1e-3f);
    }
    __syncthreads();
    if (warp == 0) ctx_softmax_warp0(sp, N);
    __syncthreads();
}

// One forward step. st = this sequence's state. r_out may be NULL (replay). Returns nothing; slot is internal.
__device__ void ctx_fwd_step(const float* __restrict__ pt, float* st, float* sh, float* r_out, int N, int S) {
    int tid = threadIdx.x, nth = blockDim.x;
    float* K = st; float* V = st + (size_t)N * S; float* str = V + (size_t)N * S; float* dec = str + N;
    float *sq = sh, *sp = sh + 2 * S;
    volatile int* slot = (volatile int*)(sh + 2 * S + 2 * N);
    for (int i = tid; i < S; i += nth) sq[i] = pt[i];
    __syncthreads();
    ctx_scores_softmax(sq, K, str, sp, N, S);
    for (int s = tid; s < S; s += nth) {
        float acc = 0.0f;
        for (int i = 0; i < N; i++) acc += sp[i] * V[(size_t)i * S + s];
        if (r_out) r_out[s] = acc;
    }
    __syncthreads();
    if ((tid >> 5) == 0) {
        int bi = ctx_strength_argmin_warp0(str, dec, sp, N, true);
        if ((tid & 31) == 0) slot[0] = bi;
    }
    __syncthreads();
    int sl = slot[0];
    for (int s = tid; s < S; s += nth) {
        K[(size_t)sl * S + s] = pt[S + s];
        V[(size_t)sl * S + s] = pt[2 * S + s];
    }
    if (tid == 0) { str[sl] = 1.0f; dec[sl] = 1.0f / (1.0f + expf(-(pt[3 * S] + 4.0f))); }
    __syncthreads();
}

// Forward over a whole sequence per block. proj: B*T x P, P = 3S + 1. r_f32: B*T x S. state: B x ctx_state_floats.
__global__ void cosmic_ctx_fwd_kernel(const float* __restrict__ proj, float* __restrict__ r_f32, float* __restrict__ state,
                                      int T, int N, int S, const uint16_t* __restrict__ lpos) {
    extern __shared__ float sh[];
    int b = blockIdx.x, P = 3 * S + 1;
    size_t SZ = ctx_state_floats(N, S);
    float* st = state + (size_t)b * SZ;
    for (size_t e = threadIdx.x; e < SZ; e += blockDim.x) st[e] = 0.0f;
    __syncthreads();
    for (int t = 0; t < T; t++) {
        size_t row = (size_t)b * T + t;
        if (t > 0 && lpos && lpos[row] == 0) {
            for (size_t e = threadIdx.x; e < SZ; e += blockDim.x) st[e] = 0.0f;
            __syncthreads();
        }
        ctx_fwd_step(proj + row * P, st, sh, r_f32 ? r_f32 + row * S : NULL, N, S);
    }
}

// Backward. dr: B*T x S, dproj: B*T x P (output; the z slot gets 0). Scratch per sequence:
//   state SZ, dstate 2NS (grad wrt K,V after the current step), snap nch x SZ, cbuf CTX_CHUNK x SZ.
__global__ void cosmic_ctx_bwd_kernel(const float* __restrict__ proj, const float* __restrict__ dr,
                                      float* __restrict__ dproj, float* __restrict__ state, float* __restrict__ dstate,
                                      float* __restrict__ snap, float* __restrict__ cbuf, int T, int N, int S,
                                      const uint16_t* __restrict__ lpos) {
    extern __shared__ float sh[];
    int b = blockIdx.x, P = 3 * S + 1;
    int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
    size_t NS = (size_t)N * S, SZ = ctx_state_floats(N, S);
    int nch = (T + CTX_CHUNK - 1) / CTX_CHUNK;
    float* st = state + (size_t)b * SZ;
    float* dK = dstate + (size_t)b * 2 * NS;
    float* dV = dK + NS;
    float* sn = snap + (size_t)b * nch * SZ;
    float* cb = cbuf + (size_t)b * CTX_CHUNK * SZ;
    const float c = rsqrtf((float)S);
    float *sq = sh, *sdr = sh + S, *sp = sh + 2 * S, *sds = sp + N;
    volatile int* slotp = (volatile int*)(sds + N);
    // dr lives in its own region: reuse "skw" space of the forward layout is not available, so keep sdr after sq
    // (the forward step only touches sq[0..S) and sp at sh+2S, so sdr at sh+S is free there as well)

    for (size_t e = tid; e < SZ; e += nth) st[e] = 0.0f;
    for (size_t e = tid; e < 2 * NS; e += nth) dK[e] = 0.0f;
    __syncthreads();
    for (int t = 0; t < T; t++) {            // pass 1: forward, snapshot every chunk start
        if (t > 0 && lpos && lpos[(size_t)b * T + t] == 0) {
            for (size_t e = tid; e < SZ; e += nth) st[e] = 0.0f;
            __syncthreads();
        }
        if (t % CTX_CHUNK == 0) {
            float* dst = sn + (size_t)(t / CTX_CHUNK) * SZ;
            for (size_t e = tid; e < SZ; e += nth) dst[e] = st[e];
            __syncthreads();
        }
        ctx_fwd_step(proj + ((size_t)b * T + t) * P, st, sh, NULL, N, S);
    }
    for (int ch = nch - 1; ch >= 0; ch--) {  // pass 2: chunks in reverse
        int t0 = ch * CTX_CHUNK, t1 = min(T, t0 + CTX_CHUNK);
        const float* src = sn + (size_t)ch * SZ;
        for (size_t e = tid; e < SZ; e += nth) st[e] = src[e];
        __syncthreads();
        for (int t = t0; t < t1; t++) {
            if (t > t0 && lpos && lpos[(size_t)b * T + t] == 0) {
                for (size_t e = tid; e < SZ; e += nth) st[e] = 0.0f;
                __syncthreads();
            }
            float* dst = cb + (size_t)(t - t0) * SZ;
            for (size_t e = tid; e < SZ; e += nth) dst[e] = st[e];
            __syncthreads();
            ctx_fwd_step(proj + ((size_t)b * T + t) * P, st, sh, NULL, N, S);
        }
        for (int t = t1 - 1; t >= t0; t--) {
            const float* Kb = cb + (size_t)(t - t0) * SZ;   // state BEFORE step t
            const float* Vb = Kb + NS;
            float* strb = (float*)(Vb + NS);
            const float* decb = strb + N;
            size_t row = (size_t)b * T + t;
            const float* pt = proj + row * P;
            float* dpt = dproj + row * P;
            for (int i = tid; i < S; i += nth) { sq[i] = pt[i]; sdr[i] = dr[row * S + i]; }
            __syncthreads();
            ctx_scores_softmax(sq, Kb, strb, sp, N, S);               // sp = p
            if (warp == 0) {                                          // which slot did the forward overwrite
                int bi = ctx_strength_argmin_warp0(strb, decb, sp, N, false);
                if (lane == 0) slotp[0] = bi;
            }
            for (int i = warp; i < N; i += nw) {                      // dp_i = dr . V_i
                float dp = 0.0f;
                for (int s = lane; s < S; s += 32) dp += sdr[s] * Vb[(size_t)i * S + s];
                dp = ctx_warp_sum(dp);
                if (lane == 0) sds[i] = dp;
            }
            __syncthreads();
            if (warp == 0) {                                          // softmax backward: ds = p (dp - sum p dp)
                float acc = 0.0f;
                for (int i = lane; i < N; i += 32) acc += sp[i] * sds[i];
                acc = ctx_warp_sum(acc);
                for (int i = lane; i < N; i += 32) sds[i] = sp[i] * (sds[i] - acc);
            }
            __syncthreads();
            int sl = slotp[0];
            for (int s = tid; s < S; s += nth) {
                float dq = 0.0f;
                for (int i = 0; i < N; i++) dq += sds[i] * Kb[(size_t)i * S + s];
                dpt[s] = dq * c;
                dpt[S + s] = dK[(size_t)sl * S + s];                  // grad of the written key / value
                dpt[2 * S + s] = dV[(size_t)sl * S + s];
            }
            if (tid == 0) dpt[3 * S] = 0.0f;                          // dimming rate: no gradient yet
            __syncthreads();
            int seg0 = (t > 0 && lpos && lpos[row] == 0);
            for (size_t e = tid; e < NS; e += nth) {
                int i = (int)(e / S), s = (int)(e - (size_t)i * S);
                float gk = (i == sl) ? 0.0f : dK[e];
                float gv = (i == sl) ? 0.0f : dV[e];
                dK[e] = seg0 ? 0.0f : gk + c * sds[i] * sq[s];
                dV[e] = seg0 ? 0.0f : gv + sp[i] * sdr[s];
            }
            __syncthreads();
        }
    }
}
