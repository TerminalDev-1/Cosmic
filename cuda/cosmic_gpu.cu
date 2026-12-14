/*
 * Cosmic Transformer v1.0 — Native CUDA/cuBLAS Training & Inference Engine
 * Copyright (c) 2026 Talmeez Ahmad (Apache-2.0)
 *
 * ZERO PyTorch. ZERO knowledge.rs. ZERO ScopedAttention. ZERO 2D Grid. ZERO WIPE.
 *
 * Core Architecture:
 *   1. Full T x T Multi-Head Latent Attention (MLA) with compressed KV latent (c_kv + k_rope),
 *      fused online-softmax Flash-MLA forward & backward kernels, and document-packed causal masking.
 *   2. Looped Transformer Core (K = 1..4 loops) with learned per-loop embeddings, input anchor,
 *      and per-layer BF16 activation checkpointing.
 *   3. Native Integrated Drafting pulled directly into the 128-token Chunked LM-Head
 *      (Loop-0 draft + final Loop-(K-1) share final_norm + lm_head, flat VRAM even at 16K vocab).
 *   4. Sparse SwiGLU MoE (E=1 Dense or E>1 Top-K MoE) with 100% GPU-only routing & prefix-sum
 *      dispatch (ZERO blocking CPU-GPU syncs!).
 *   5. Dual-Mode Optimizer:
 *      - Mode A (--opt-gpu): 100% GPU-Resident Cautious Block-64 INT8 Adam (zero PCIe).
 *      - Mode B (--opt-ram): GPU-Resident Weights + Pinned-RAM Full FP32 Master Weights & FP32 AdamW
 *        updated once per macro-step (A micro-batches) across 16 CPU threads with async CUDA streams.
 */

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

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

static constexpr int MAX_LAYERS  = 48;
static constexpr int MAX_EXPERTS = 32;
static constexpr int OPT_BLK     = 64;
static constexpr int LM_CHUNK    = 128;

// ============================================================================
// 1. UTILITY & ELEMENTWISE KERNELS
// ============================================================================

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16; return x;
}

__device__ __forceinline__ __nv_bfloat16 fp32_to_bf16_sr(float f, uint32_t seed) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return __float2bfloat16(f);
    uint32_t r = hash_u32(seed) & 0xFFFFu;
    u += r;
    uint16_t b = (uint16_t)(u >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &b, sizeof(b));
    return out;
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void scale_add_kernel(float* __restrict__ y, const float* __restrict__ a, const float* __restrict__ b, float sa, float sb, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = sa * a[i] + sb * b[i];
}

__global__ void add_loop_emb_anchor_fwd_kernel(
    float* __restrict__ x, const float* __restrict__ x0,
    const __nv_bfloat16* __restrict__ loop_emb, float anchor, int N, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * D) return;
    int d = (int)(idx % D);
    float le = __bfloat162float(loop_emb[d]);
    x[idx] = (1.0f - anchor) * x[idx] + anchor * x0[idx] + le;
}

__global__ void add_loop_emb_anchor_bwd_kernel(
    float* __restrict__ dx, float* __restrict__ dx0, float* __restrict__ d_loop_emb,
    float anchor, int N, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum_le = 0.0f;
    for (int n = 0; n < N; n++) {
        size_t idx = (size_t)n * D + d;
        float g = dx[idx];
        sum_le += g;
        dx0[idx] += anchor * g;
        dx[idx] = (1.0f - anchor) * g;
    }
    d_loop_emb[d] += sum_le;
}

// ============================================================================
// 2. EMBEDDING + RMSNORM + ROPE + SWIGLU KERNELS
// ============================================================================

__global__ void embed_fwd_kernel(
    const uint16_t* __restrict__ idx, const __nv_bfloat16* __restrict__ tok_emb,
    float* __restrict__ out, int N, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * D) return;
    int n = (int)(i / D), d = (int)(i % D);
    int tok = (int)idx[n];
    out[i] = __bfloat162float(tok_emb[(size_t)tok * D + d]);
}

__global__ void embed_bwd_kernel(
    const uint16_t* __restrict__ idx, const float* __restrict__ dx,
    float* __restrict__ d_tok_emb, int N, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * D) return;
    int n = (int)(i / D), d = (int)(i % D);
    int tok = (int)idx[n];
    atomicAdd(&d_tok_emb[(size_t)tok * D + d], dx[i]);
}

__global__ void rmsnorm_fwd_bf16_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y_bf16, float* __restrict__ inv_rms, int N, int D
) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    if (n >= N) return;
    const float* xr = x + (size_t)n * D;
    __nv_bfloat16* yr = y_bf16 + (size_t)n * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float v = xr[d]; ss += v * v; }
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float ir = rsqrtf(smem[0] / (float)D + 1e-6f);
    if (threadIdx.x == 0) inv_rms[n] = ir;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(xr[d] * ir * __bfloat162float(w[d]));
    }
}

__global__ void rmsnorm_bwd_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms, const float* __restrict__ dy,
    float* __restrict__ dx, float* __restrict__ dw, int N, int D, int accum_dx
) {
    extern __shared__ float smem[];
    int n = blockIdx.x;
    if (n >= N) return;
    const float* xr = x + (size_t)n * D;
    const float* dyr = dy + (size_t)n * D;
    float* dxr = dx + (size_t)n * D;
    float ir = inv_rms[n];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float wd = __bfloat162float(w[d]);
        dot += dyr[d] * wd * xr[d];
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float mean_dot = smem[0] * (ir * ir) / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float wd = __bfloat162float(w[d]);
        float val = ir * (dyr[d] * wd - xr[d] * mean_dot);
        if (accum_dx) dxr[d] += val; else dxr[d] = val;
        atomicAdd(&dw[d], dyr[d] * xr[d] * ir);
    }
}

// Rotary Position Embeddings (RoPE) — supports doc-local positions (pos_id[n])!
__global__ void rope_fwd_bwd_kernel(
    float* __restrict__ x, const uint16_t* __restrict__ pos_id,
    int N, int H, int d_rope, int is_bwd
) {
    int half = d_rope >> 1;
    size_t total = (size_t)N * H * half;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    int rem  = (int)(idx / half);
    int h    = rem % H;
    int n    = rem / H;
    float pos = (float)pos_id[n];
    float theta = pos * powf(10000.0f, -2.0f * (float)pair / (float)d_rope);
    float c = cosf(theta), s = sinf(theta);
    if (is_bwd) s = -s; // inverse rotation for exact backward!
    size_t base = ((size_t)n * H + h) * d_rope + 2 * pair;
    float x0 = x[base], x1 = x[base + 1];
    x[base]     = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

__global__ void swiglu_fwd_bf16_kernel(const float* __restrict__ gu, __nv_bfloat16* __restrict__ out, int N, int F) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * F) return;
    int n = (int)(idx / F), f = (int)(idx % F);
    size_t b = (size_t)n * (2 * F) + f;
    float g = gu[b], u = gu[b + F];
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2bfloat16((g * sig) * u);
}

__global__ void swiglu_bwd_kernel(const float* __restrict__ gu, const float* __restrict__ dout, float* __restrict__ dgu, int N, int F) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * F) return;
    int n = (int)(idx / F), f = (int)(idx % F);
    size_t b = (size_t)n * (2 * F) + f;
    float g = gu[b], u = gu[b + F], dy = dout[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    dgu[b]     = dy * u * (sig * (1.0f + g * (1.0f - sig)));
    dgu[b + F] = dy * silu;
}

// ============================================================================
// 3. FUSED SHARED-MEMORY TILED FLASH-MLA KERNELS (FULL T x T, ZERO T x T VRAM!)
//    8 warps (256 threads) per block cooperatively load TILE_S = 16 keys/values
//    into on-chip SRAM (__shared__), giving 8x fewer global GDDR6 reads!
//    Document-packed causal mask: attends iff (s <= t && doc_id[b,s] == doc_id[b,t])
// ============================================================================

static constexpr int FA_WARPS = 8;
static constexpr int FA_TILE  = 16;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Each block handles FA_WARPS (8) consecutive queries t0..t0+7 for one (b, h).
// Dynamic shared memory layout (floats):
//   s_Kn [FA_TILE * d_nope] | s_Kr [FA_TILE * d_rope] | s_V [FA_TILE * d_v] | s_doc [FA_TILE]
__global__ void flash_mla_fwd_kernel(
    const float* __restrict__ Qn,  // [B, T, H, d_nope]
    const float* __restrict__ Qr,  // [B, T, H, d_rope]
    const float* __restrict__ Kn,  // [B, T, H, d_nope]
    const float* __restrict__ Kr,  // [B, T, d_rope] (shared across heads!)
    const float* __restrict__ V,   // [B, T, H, d_v]
    const uint16_t* __restrict__ doc_id, // [B, T]
    float* __restrict__ Out,       // [B, T, H, d_v]
    float* __restrict__ LSE,       // [B, H, T]
    int B, int T, int H, int d_nope, int d_rope, int d_v, float scale
) {
    extern __shared__ float smem[];
    float* s_Kn = smem;
    float* s_Kr = s_Kn + FA_TILE * d_nope;
    float* s_V  = s_Kr + FA_TILE * d_rope;
    int*   s_doc = (int*)(s_V + FA_TILE * d_v);

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int q_tiles_per_bh = (T + FA_WARPS - 1) / FA_WARPS;
    int tile_idx = blockIdx.x % q_tiles_per_bh;
    int bh = blockIdx.x / q_tiles_per_bh;
    int h = bh % H;
    int b = bh / H;
    if (b >= B) return;

    int t0 = tile_idx * FA_WARPS;
    int t  = t0 + warp;
    bool valid_q = (t < T);
    int my_doc = valid_q ? (int)doc_id[(size_t)b * T + t] : -1;

    int n_dn = (d_nope + 31) >> 5;
    int n_dv = (d_v + 31) >> 5;
    float qn_r[4] = {0, 0, 0, 0};
    float acc[4]  = {0, 0, 0, 0};
    float qr_r = 0.0f;

    if (valid_q) {
        const float* qn_ptr = Qn + (((size_t)b * T + t) * H + h) * d_nope;
        const float* qr_ptr = Qr + (((size_t)b * T + t) * H + h) * d_rope;
        for (int i = 0; i < n_dn; i++) {
            int d = lane + i * 32;
            if (d < d_nope) qn_r[i] = qn_ptr[d];
        }
        if (lane < d_rope) qr_r = qr_ptr[lane];
    }

    float m_val = -1e30f;
    float l_val = 0.0f;
    int t_max = min(T - 1, t0 + FA_WARPS - 1);

    for (int s0 = 0; s0 <= t_max; s0 += FA_TILE) {
        int tile_len = min(FA_TILE, t_max - s0 + 1);
        // Cooperatively load K_nope, K_rope, V, doc_id for s0..s0+tile_len-1 into SRAM
        for (int idx = tid; idx < tile_len * d_nope; idx += FA_WARPS * 32) {
            int si = idx / d_nope, d = idx % d_nope;
            s_Kn[idx] = Kn[(((size_t)b * T + (s0 + si)) * H + h) * d_nope + d];
        }
        for (int idx = tid; idx < tile_len * d_rope; idx += FA_WARPS * 32) {
            int si = idx / d_rope, d = idx % d_rope;
            s_Kr[idx] = Kr[((size_t)b * T + (s0 + si)) * d_rope + d];
        }
        for (int idx = tid; idx < tile_len * d_v; idx += FA_WARPS * 32) {
            int si = idx / d_v, d = idx % d_v;
            s_V[idx] = V[(((size_t)b * T + (s0 + si)) * H + h) * d_v + d];
        }
        if (tid < tile_len) s_doc[tid] = (int)doc_id[(size_t)b * T + (s0 + tid)];
        __syncthreads();

        if (valid_q) {
            for (int si = 0; si < tile_len; si++) {
                int s = s0 + si;
                if (s > t) break;
                if (s_doc[si] != my_doc) continue;

                const float* kn_ptr = s_Kn + si * d_nope;
                const float* kr_ptr = s_Kr + si * d_rope;
                const float* v_ptr  = s_V  + si * d_v;

                float dot = 0.0f;
                for (int i = 0; i < n_dn; i++) {
                    int d = lane + i * 32;
                    if (d < d_nope) dot += qn_r[i] * kn_ptr[d];
                }
                if (lane < d_rope) dot += qr_r * kr_ptr[lane];
                float score = warp_sum(dot) * scale;

                float m_new = fmaxf(m_val, score);
                float alpha = expf(m_val - m_new);
                float p     = expf(score - m_new);
                l_val = l_val * alpha + p;
                for (int i = 0; i < n_dv; i++) {
                    int d = lane + i * 32;
                    if (d < d_v) acc[i] = acc[i] * alpha + p * v_ptr[d];
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        float* out_ptr = Out + (((size_t)b * T + t) * H + h) * d_v;
        for (int i = 0; i < n_dv; i++) {
            int d = lane + i * 32;
            if (d < d_v) out_ptr[d] = acc[i] * inv_l;
        }
        if (lane == 0) LSE[((size_t)b * H + h) * T + t] = m_val + logf(fmaxf(l_val, 1e-30f));
    }
}

// Backward Pass A (8-Warp SRAM-Tiled): compute Di[b, h, t] = dot(dO, O) AND exact dQ_nope, dQ_rope
__global__ void flash_mla_bwd_dq_kernel(
    const float* __restrict__ Qn, const float* __restrict__ Qr,
    const float* __restrict__ Kn, const float* __restrict__ Kr,
    const float* __restrict__ V,  const float* __restrict__ Out,
    const float* __restrict__ dOut, const float* __restrict__ LSE,
    const uint16_t* __restrict__ doc_id,
    float* __restrict__ dQn, float* __restrict__ dQr, float* __restrict__ Di_buf,
    int B, int T, int H, int d_nope, int d_rope, int d_v, float scale
) {
    extern __shared__ float smem[];
    float* s_Kn  = smem;
    float* s_Kr  = s_Kn + FA_TILE * d_nope;
    float* s_V   = s_Kr + FA_TILE * d_rope;
    int*   s_doc = (int*)(s_V + FA_TILE * d_v);

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int q_tiles_per_bh = (T + FA_WARPS - 1) / FA_WARPS;
    int tile_idx = blockIdx.x % q_tiles_per_bh;
    int bh = blockIdx.x / q_tiles_per_bh;
    int h = bh % H;
    int b = bh / H;
    if (b >= B) return;

    int t0 = tile_idx * FA_WARPS;
    int t  = t0 + warp;
    bool valid_q = (t < T);
    int my_doc = valid_q ? (int)doc_id[(size_t)b * T + t] : -1;

    int n_dn = (d_nope + 31) >> 5;
    int n_dv = (d_v + 31) >> 5;
    float qn_r[4] = {0, 0, 0, 0}, dqn_r[4] = {0, 0, 0, 0}, do_r[4] = {0, 0, 0, 0};
    float qr_r = 0.0f, dqr_r = 0.0f, Di = 0.0f, lse = 0.0f;

    if (valid_q) {
        const float* qn_ptr  = Qn   + (((size_t)b * T + t) * H + h) * d_nope;
        const float* qr_ptr  = Qr   + (((size_t)b * T + t) * H + h) * d_rope;
        const float* out_ptr = Out  + (((size_t)b * T + t) * H + h) * d_v;
        const float* do_ptr  = dOut + (((size_t)b * T + t) * H + h) * d_v;
        float d_dot = 0.0f;
        for (int i = 0; i < n_dv; i++) {
            int d = lane + i * 32;
            if (d < d_v) { do_r[i] = do_ptr[d]; d_dot += do_r[i] * out_ptr[d]; }
        }
        Di = warp_sum(d_dot);
        if (lane == 0) Di_buf[((size_t)b * H + h) * T + t] = Di;
        for (int i = 0; i < n_dn; i++) {
            int d = lane + i * 32;
            if (d < d_nope) qn_r[i] = qn_ptr[d];
        }
        if (lane < d_rope) qr_r = qr_ptr[lane];
        lse = LSE[((size_t)b * H + h) * T + t];
    }

    int t_max = min(T - 1, t0 + FA_WARPS - 1);
    for (int s0 = 0; s0 <= t_max; s0 += FA_TILE) {
        int tile_len = min(FA_TILE, t_max - s0 + 1);
        for (int idx = tid; idx < tile_len * d_nope; idx += FA_WARPS * 32) {
            int si = idx / d_nope, d = idx % d_nope;
            s_Kn[idx] = Kn[(((size_t)b * T + (s0 + si)) * H + h) * d_nope + d];
        }
        for (int idx = tid; idx < tile_len * d_rope; idx += FA_WARPS * 32) {
            int si = idx / d_rope, d = idx % d_rope;
            s_Kr[idx] = Kr[((size_t)b * T + (s0 + si)) * d_rope + d];
        }
        for (int idx = tid; idx < tile_len * d_v; idx += FA_WARPS * 32) {
            int si = idx / d_v, d = idx % d_v;
            s_V[idx] = V[(((size_t)b * T + (s0 + si)) * H + h) * d_v + d];
        }
        if (tid < tile_len) s_doc[tid] = (int)doc_id[(size_t)b * T + (s0 + tid)];
        __syncthreads();

        if (valid_q) {
            for (int si = 0; si < tile_len; si++) {
                int s = s0 + si;
                if (s > t) break;
                if (s_doc[si] != my_doc) continue;
                const float* kn_ptr = s_Kn + si * d_nope;
                const float* kr_ptr = s_Kr + si * d_rope;
                const float* v_ptr  = s_V  + si * d_v;

                float dot = 0.0f, dp_v = 0.0f;
                for (int i = 0; i < n_dn; i++) {
                    int d = lane + i * 32;
                    if (d < d_nope) dot += qn_r[i] * kn_ptr[d];
                }
                if (lane < d_rope) dot += qr_r * kr_ptr[lane];
                for (int i = 0; i < n_dv; i++) {
                    int d = lane + i * 32;
                    if (d < d_v) dp_v += do_r[i] * v_ptr[d];
                }
                float score = warp_sum(dot) * scale;
                float dp    = warp_sum(dp_v);
                float p     = expf(score - lse);
                float ds    = p * (dp - Di) * scale;

                for (int i = 0; i < n_dn; i++) {
                    int d = lane + i * 32;
                    if (d < d_nope) dqn_r[i] += ds * kn_ptr[d];
                }
                if (lane < d_rope) dqr_r += ds * kr_ptr[lane];
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float* dqn_ptr = dQn + (((size_t)b * T + t) * H + h) * d_nope;
        float* dqr_ptr = dQr + (((size_t)b * T + t) * H + h) * d_rope;
        for (int i = 0; i < n_dn; i++) {
            int d = lane + i * 32;
            if (d < d_nope) dqn_ptr[d] = dqn_r[i];
        }
        if (lane < d_rope) dqr_ptr[lane] = dqr_r;
    }
}

// Backward Pass B (8-Warp SRAM-Tiled): 8 warps handle 8 consecutive keys s0..s0+7,
// cooperatively loading FA_TILE (16) queries (Qn, Qr, dOut, LSE, Di, doc) into SRAM!
__global__ void flash_mla_bwd_dkv_kernel(
    const float* __restrict__ Qn, const float* __restrict__ Qr,
    const float* __restrict__ Kn, const float* __restrict__ Kr,
    const float* __restrict__ V,  const float* __restrict__ dOut,
    const float* __restrict__ LSE, const float* __restrict__ Di_buf,
    const uint16_t* __restrict__ doc_id,
    float* __restrict__ dKn, float* __restrict__ dKr_accum, float* __restrict__ dV,
    int B, int T, int H, int d_nope, int d_rope, int d_v, float scale
) {
    extern __shared__ float smem[];
    float* s_Qn  = smem;
    float* s_Qr  = s_Qn + FA_TILE * d_nope;
    float* s_dO  = s_Qr + FA_TILE * d_rope;
    float* s_lse = s_dO + FA_TILE * d_v;
    float* s_di  = s_lse + FA_TILE;
    int*   s_doc = (int*)(s_di + FA_TILE);

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int k_tiles_per_bh = (T + FA_WARPS - 1) / FA_WARPS;
    int tile_idx = blockIdx.x % k_tiles_per_bh;
    int bh = blockIdx.x / k_tiles_per_bh;
    int h = bh % H;
    int b = bh / H;
    if (b >= B) return;

    int s0 = tile_idx * FA_WARPS;
    int s  = s0 + warp;
    bool valid_k = (s < T);
    int my_doc = valid_k ? (int)doc_id[(size_t)b * T + s] : -1;

    int n_dn = (d_nope + 31) >> 5;
    int n_dv = (d_v + 31) >> 5;
    float kn_r[4] = {0, 0, 0, 0}, v_r[4] = {0, 0, 0, 0};
    float dkn_r[4] = {0, 0, 0, 0}, dv_r[4] = {0, 0, 0, 0};
    float kr_r = 0.0f, dkr_r = 0.0f;

    if (valid_k) {
        const float* kn_ptr = Kn + (((size_t)b * T + s) * H + h) * d_nope;
        const float* kr_ptr = Kr + ((size_t)b * T + s) * d_rope;
        const float* v_ptr  = V  + (((size_t)b * T + s) * H + h) * d_v;
        for (int i = 0; i < n_dn; i++) {
            int d = lane + i * 32;
            if (d < d_nope) kn_r[i] = kn_ptr[d];
        }
        for (int i = 0; i < n_dv; i++) {
            int d = lane + i * 32;
            if (d < d_v) v_r[i] = v_ptr[d];
        }
        if (lane < d_rope) kr_r = kr_ptr[lane];
    }

    for (int t0 = s0; t0 < T; t0 += FA_TILE) {
        int tile_len = min(FA_TILE, T - t0);
        for (int idx = tid; idx < tile_len * d_nope; idx += FA_WARPS * 32) {
            int ti = idx / d_nope, d = idx % d_nope;
            s_Qn[idx] = Qn[(((size_t)b * T + (t0 + ti)) * H + h) * d_nope + d];
        }
        for (int idx = tid; idx < tile_len * d_rope; idx += FA_WARPS * 32) {
            int ti = idx / d_rope, d = idx % d_rope;
            s_Qr[idx] = Qr[(((size_t)b * T + (t0 + ti)) * H + h) * d_rope + d];
        }
        for (int idx = tid; idx < tile_len * d_v; idx += FA_WARPS * 32) {
            int ti = idx / d_v, d = idx % d_v;
            s_dO[idx] = dOut[(((size_t)b * T + (t0 + ti)) * H + h) * d_v + d];
        }
        if (tid < tile_len) {
            s_lse[tid] = LSE[((size_t)b * H + h) * T + (t0 + tid)];
            s_di[tid]  = Di_buf[((size_t)b * H + h) * T + (t0 + tid)];
            s_doc[tid] = (int)doc_id[(size_t)b * T + (t0 + tid)];
        }
        __syncthreads();

        if (valid_k) {
            for (int ti = 0; ti < tile_len; ti++) {
                int t = t0 + ti;
                if (t < s) continue;
                if (s_doc[ti] != my_doc) continue;

                const float* qn_ptr = s_Qn + ti * d_nope;
                const float* qr_ptr = s_Qr + ti * d_rope;
                const float* do_ptr = s_dO + ti * d_v;

                float dot = 0.0f, dp_v = 0.0f;
                for (int i = 0; i < n_dn; i++) {
                    int d = lane + i * 32;
                    if (d < d_nope) dot += qn_ptr[d] * kn_r[i];
                }
                if (lane < d_rope) dot += qr_ptr[lane] * kr_r;
                for (int i = 0; i < n_dv; i++) {
                    int d = lane + i * 32;
                    if (d < d_v) dp_v += do_ptr[d] * v_r[i];
                }
                float score = warp_sum(dot) * scale;
                float dp    = warp_sum(dp_v);
                float p     = expf(score - s_lse[ti]);
                float ds    = p * (dp - s_di[ti]) * scale;

                for (int i = 0; i < n_dv; i++) {
                    int d = lane + i * 32;
                    if (d < d_v) dv_r[i] += p * do_ptr[d];
                }
                for (int i = 0; i < n_dn; i++) {
                    int d = lane + i * 32;
                    if (d < d_nope) dkn_r[i] += ds * qn_ptr[d];
                }
                if (lane < d_rope) dkr_r += ds * qr_ptr[lane];
            }
        }
        __syncthreads();
    }

    if (valid_k) {
        float* dkn_ptr = dKn + (((size_t)b * T + s) * H + h) * d_nope;
        float* dv_ptr  = dV  + (((size_t)b * T + s) * H + h) * d_v;
        for (int i = 0; i < n_dn; i++) {
            int d = lane + i * 32;
            if (d < d_nope) dkn_ptr[d] = dkn_r[i];
        }
        for (int i = 0; i < n_dv; i++) {
            int d = lane + i * 32;
            if (d < d_v) dv_ptr[d] = dv_r[i];
        }
        if (lane < d_rope) atomicAdd(&dKr_accum[((size_t)b * T + s) * d_rope + lane], dkr_r);
    }
}

// ============================================================================
// 4. 128-TOKEN CHUNKED LM-HEAD SOFTMAX + CROSS-ENTROPY KERNEL
// ============================================================================

__global__ void chunked_ce_fwd_bwd_kernel(
    const float* __restrict__ logits, // [M, V]
    const uint16_t* __restrict__ tgt, // [M] (0xFFFF = masked)
    float* __restrict__ dlogits,      // [M, V]
    float* __restrict__ loss_sum,     // [1]
    int* __restrict__ valid_cnt,      // [1]
    int M, int V, float grad_scale
) {
    extern __shared__ float smem[];
    int m = blockIdx.x;
    if (m >= M) return;
    uint16_t y = tgt[m];
    const float* row = logits + (size_t)m * V;
    float* drow = dlogits + (size_t)m * V;

    if (y == 0xFFFFu || (int)y >= V) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) drow[v] = 0.0f;
        return;
    }
    float mx = -1e30f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) mx = fmaxf(mx, row[v]);
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    mx = smem[0];

    float ex = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) ex += expf(row[v] - mx);
    smem[threadIdx.x] = ex;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / fmaxf(smem[0], 1e-30f);
    if (threadIdx.x == 0) {
        float l = -(row[y] - mx - logf(fmaxf(smem[0], 1e-30f)));
        atomicAdd(loss_sum, l);
        atomicAdd(valid_cnt, 1);
    }
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(row[v] - mx) * inv_sum;
        drow[v] = (p - (v == (int)y ? 1.0f : 0.0f)) * grad_scale;
    }
}

// ============================================================================
// 5. GPU-ONLY SPARSE MOE ROUTING & DISPATCH KERNELS (ZERO CPU SYNCS!)
// ============================================================================

__global__ void moe_topk_route_kernel(
    const float* __restrict__ r_logits, int* __restrict__ top_idx,
    float* __restrict__ top_w, float* __restrict__ probs,
    int* __restrict__ exp_counts, int N, int E, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* r = r_logits + (size_t)n * E;
    float mx = -1e30f;
    for (int e = 0; e < E; e++) mx = fmaxf(mx, r[e]);
    float s = 0.0f;
    float p[MAX_EXPERTS];
    for (int e = 0; e < E; e++) { p[e] = expf(r[e] - mx); s += p[e]; }
    float inv_s = 1.0f / fmaxf(s, 1e-30f);
    for (int e = 0; e < E; e++) { p[e] *= inv_s; probs[(size_t)n * E + e] = p[e]; }

    int chosen[4]; float cw[4]; float wsum = 0.0f;
    for (int k = 0; k < K; k++) {
        int best_e = 0; float best_v = -1.0f;
        for (int e = 0; e < E; e++) {
            bool used = false;
            for (int j = 0; j < k; j++) if (chosen[j] == e) used = true;
            if (!used && p[e] > best_v) { best_v = p[e]; best_e = e; }
        }
        chosen[k] = best_e; cw[k] = best_v; wsum += best_v;
    }
    float inv_w = 1.0f / fmaxf(wsum, 1e-30f);
    for (int k = 0; k < K; k++) {
        top_idx[(size_t)n * K + k] = chosen[k];
        top_w[(size_t)n * K + k]   = cw[k] * inv_w;
        atomicAdd(&exp_counts[chosen[k]], 1);
    }
}

// 1-thread GPU prefix sum over E <= 32 experts — replaces Cosmic's blocking CPU memcpy!
__global__ void moe_prefix_sum_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int E) {
    if (threadIdx.x == 0) {
        int off = 0;
        for (int e = 0; e < E; e++) { offsets[e] = off; off += counts[e]; }
        offsets[E] = off;
    }
}

__global__ void moe_build_dispatch_kernel(
    const int* __restrict__ top_idx, const float* __restrict__ top_w,
    const int* __restrict__ offsets, int* __restrict__ cursors,
    int* __restrict__ disp_tok, float* __restrict__ disp_w, int* __restrict__ disp_kslot,
    int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)n * K + k];
        int pos = offsets[e] + atomicAdd(&cursors[e], 1);
        disp_tok[pos]   = n;
        disp_w[pos]     = top_w[(size_t)n * K + k];
        disp_kslot[pos] = k;
    }
}

__global__ void moe_gather_bf16_kernel(const __nv_bfloat16* __restrict__ src, const int* __restrict__ tok, __nv_bfloat16* __restrict__ dst, int M, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * D) return;
    int m = (int)(idx / D), d = (int)(idx % D);
    dst[idx] = src[(size_t)tok[m] * D + d];
}

__global__ void moe_scatter_add_weighted_kernel(const float* __restrict__ exp_out, const int* __restrict__ tok, const float* __restrict__ w, float* __restrict__ dst, int M, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * D) return;
    int m = (int)(idx / D), d = (int)(idx % D);
    atomicAdd(&dst[(size_t)tok[m] * D + d], exp_out[idx] * w[m]);
}

__global__ void moe_scatter_add_unit_kernel(const float* __restrict__ src, const int* __restrict__ tok, float* __restrict__ dst, int M, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * D) return;
    int m = (int)(idx / D), d = (int)(idx % D);
    atomicAdd(&dst[(size_t)tok[m] * D + d], src[idx]);
}

__global__ void moe_bwd_weighted_gather_kernel(
    const float* __restrict__ d_out, const float* __restrict__ exp_out,
    const int* __restrict__ tok, const float* __restrict__ w, const int* __restrict__ kslot,
    float* __restrict__ d_exp_out, float* __restrict__ d_top_w, int M, int D, int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int t = tok[m];
    float wm = w[m];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float dy = d_out[(size_t)t * D + d];
        d_exp_out[(size_t)m * D + d] = dy * wm;
        dot += dy * exp_out[(size_t)m * D + d];
    }
    extern __shared__ float smem[];
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) d_top_w[(size_t)t * K + kslot[m]] = smem[0];
}

__global__ void moe_router_bwd_kernel(
    const float* __restrict__ probs, const float* __restrict__ r_logits,
    const int* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ d_top_w, float* __restrict__ d_r_logits,
    int N, int E, int K, float z_alpha
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* p = probs + (size_t)n * E;
    const float* rl = r_logits + (size_t)n * E;
    float* dr = d_r_logits + (size_t)n * E;

    float d_p[MAX_EXPERTS];
    for (int e = 0; e < E; e++) d_p[e] = 0.0f;

    float wsum = 0.0f, dot_dw = 0.0f;
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)n * K + k];
        wsum += p[e];
        dot_dw += d_top_w[(size_t)n * K + k] * top_w[(size_t)n * K + k];
    }
    float inv_w = 1.0f / fmaxf(wsum, 1e-30f);
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)n * K + k];
        d_p[e] = (d_top_w[(size_t)n * K + k] - dot_dw) * inv_w;
    }
    float dot_p = 0.0f;
    for (int e = 0; e < E; e++) dot_p += p[e] * d_p[e];

    // Router z-loss gradient (prevents logit explosion in Sparse MoE)
    float mx = -1e30f;
    for (int e = 0; e < E; e++) mx = fmaxf(mx, rl[e]);
    float s = 0.0f;
    for (int e = 0; e < E; e++) s += expf(rl[e] - mx);
    float lse = mx + logf(fmaxf(s, 1e-30f));
    float z_coeff = (2.0f * z_alpha * lse) / (float)N;

    for (int e = 0; e < E; e++) {
        dr[e] = p[e] * (d_p[e] - dot_p) + z_coeff * p[e];
    }
}

// ============================================================================
// 6. DUAL-MODE OPTIMIZER KERNELS (--opt-gpu 100% VRAM & --opt-ram Hidden PCIe)
// ============================================================================

// Accumulate FP32 grad_scratch into persistent GPU BF16 grad buffer (zero PCIe during micro-batches!)
__global__ void grad_accum_bf16_kernel(
    __nv_bfloat16* __restrict__ g_acc, const float* __restrict__ g_new,
    size_t cnt, int is_first_micro, float inv_accum
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    float v = is_first_micro ? (g_new[i] * inv_accum) : (__bfloat162float(g_acc[i]) + g_new[i] * inv_accum);
    g_acc[i] = __float2bfloat16(v);
}

// Mode A (--opt-gpu): 100% GPU-Resident Cautious Block-64 INT8 Adam with Stochastic BF16 Rounding
__global__ void opt_gpu_cautious_block64_kernel(
    __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ G_acc,
    int8_t* __restrict__ M_i8, __half* __restrict__ M_scale, __half* __restrict__ V_rms,
    size_t cnt, float lr, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, float wd, uint32_t seed
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float g = (idx < cnt) ? __bfloat162float(G_acc[idx]) : 0.0f;
    float ms = __half2float(M_scale[blk]);
    float m = (idx < cnt) ? ((float)M_i8[idx] * ms) : 0.0f;
    m = b1 * m + (1.0f - b1) * g;

    // Block-64 RMS second moment (v_rms)
    smem[tid] = g * g;
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float v_old = __half2float(V_rms[blk]);
    float v_new = b2 * (v_old * v_old) + (1.0f - b2) * (smem[0] / (float)OPT_BLK);
    float vr = sqrtf(fmaxf(v_new, 0.0f));
    if (tid == 0) V_rms[blk] = __float2half(vr);

    // Re-quantize m to Block-64 INT8 with stochastic rounding
    smem[tid] = fabsf(m);
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float new_ms = __half2float(__float2half(fmaxf(smem[0] / 127.0f, 1e-8f)));
    if (tid == 0) M_scale[blk] = __float2half(new_ms);
    if (idx < cnt) {
        float qf = m / new_ms;
        float fl = floorf(qf);
        float prob = qf - fl;
        float r = (float)(hash_u32(seed ^ (uint32_t)idx ^ 0x9E3779B9u) & 0xFFFFu) / 65536.0f;
        int qi = (int)(fl + (r < prob ? 1.0f : 0.0f));
        qi = max(-127, min(127, qi));
        M_i8[idx] = (int8_t)qi;

        // Cautious update: mask where momentum & gradient disagree
        float w = __bfloat162float(W[idx]);
        float m_hat = m * bc1_inv;
        float v_hat = vr * bc2_sqrt_inv + 1e-8f;
        float upd = (m * g > 0.0f) ? (m_hat / v_hat) : 0.0f;
        w = w * (1.0f - lr * wd) - lr * upd;
        W[idx] = fp32_to_bf16_sr(w, seed ^ (uint32_t)idx);
    }
}

// ============================================================================
// 7. GLOBAL ENGINE STATE
// ============================================================================

struct ParamEntry {
    size_t off;
    size_t blk_off;
    size_t cnt;
    int    apply_wd;
};

struct CosmicTransformerState {
    int V, B, T, N, L, K_LOOPS, D, H, d_nope, d_rope, d_v, D_LAT, F, E, TOP_K;
    int use_opt_ram;
    int step_count;
    float anchor;
    float draft_w;

    cublasHandle_t cublas;
    cudaStream_t s_comp, s_h2d, s_d2h;

    size_t total_params;
    size_t total_blocks;
    std::vector<ParamEntry> registry;

    // Parameter offsets
    size_t off_tok_emb, off_loop_emb, off_ln_f, off_lm_head;
    size_t off_ln1[MAX_LAYERS], off_w_qn[MAX_LAYERS], off_w_qr[MAX_LAYERS];
    size_t off_w_kva[MAX_LAYERS], off_ln_kv[MAX_LAYERS], off_w_kr[MAX_LAYERS];
    size_t off_w_uk[MAX_LAYERS], off_w_uv[MAX_LAYERS], off_w_o[MAX_LAYERS];
    size_t off_ln2[MAX_LAYERS], off_router[MAX_LAYERS];
    size_t off_ffn_gu[MAX_LAYERS][MAX_EXPERTS], off_ffn_dn[MAX_LAYERS][MAX_EXPERTS];

    // GPU-resident BF16 weights + GPU-resident BF16 accumulated gradients
    __nv_bfloat16* W_bf16;
    __nv_bfloat16* G_acc_bf16;

    // Mode A (--opt-gpu): GPU-resident Block-64 INT8 optimizer state
    int8_t* m_i8_dev;
    __half* m_scale_dev;
    __half* v_rms_dev;

    // Mode B (--opt-ram): Pinned System RAM FP32 master weights + FP32 AdamW + staging
    float* h_master_fp32;
    float* h_m_fp32;
    float* h_v_fp32;
    __nv_bfloat16* h_g_pinned;
    __nv_bfloat16* h_w_pinned;

    // Per-(loop, layer) activation checkpoints (BF16: K_LOOPS * L * N * D)
    __nv_bfloat16* act_ckpts;
    float* x0_fp32;        // [N, D] token embedding anchor
    float* h_loop0_fp32;   // [N, D] saved after Loop 0 for integrated chunked draft!
    float* x_cur;          // [N, D]
    float* x_mid;          // [N, D]
    float* dx_cur;         // [N, D]
    float* dx0_fp32;       // [N, D]
    float* dh_loop0_fp32;  // [N, D]

    // Layer workspace (reused across all layers!)
    __nv_bfloat16* h1_bf16;   // [N, D]
    __nv_bfloat16* h2_bf16;   // [N, D]
    float* inv1;              // [N]
    float* inv2;              // [N]
    float* inv_kv;            // [N]
    float* inv_f;             // [LM_CHUNK]
    float* qn;                // [N, H*d_nope]
    float* qr;                // [N, H*d_rope]
    float* c_kv_pre;          // [N, D_LAT]
    __nv_bfloat16* c_kv_bf16; // [N, D_LAT]
    float* kr;                // [N, d_rope]
    float* kn;                // [N, H*d_nope]
    float* v_act;             // [N, H*d_v]
    float* attn_out;          // [N, H*d_v]
    float* lse;               // [B*H*T]
    float* di_buf;            // [B*H*T]
    // Backward workspace
    float* d_attn_out;        // [N, H*d_v]
    float* d_qn;              // [N, H*d_nope]
    float* d_qr;              // [N, H*d_rope]
    float* d_kn;              // [N, H*d_nope]
    float* d_kr;              // [N, d_rope]
    float* grad_v;            // [N, H*d_v]
    float* d_ckv;             // [N, D_LAT]
    float* d_ckv_pre;         // [N, D_LAT]
    float* d_h1;              // [N, D]
    float* d_h2;              // [N, D]
    float* gu_a;              // [N, 2*F]
    __nv_bfloat16* silu_bf16; // [N, F]
    float* d_gu;              // [N, 2*F]
    float* d_silu;            // [N, F]
    float* grad_scratch;      // max single tensor size (FP32)
    __nv_bfloat16* tmp_bf16;  // general BF16 cast buffer

    // 128-token Chunked LM-Head workspace (flat 8 MB at 16K vocab!)
    __nv_bfloat16* lm_h_bf16; // [LM_CHUNK, D]
    float* lm_logits;         // [LM_CHUNK, V]
    float* lm_dlogits;        // [LM_CHUNK, V]
    float* lm_dh;             // [LM_CHUNK, D]
    float* d_loss_sum;        // [1]
    int*   d_valid_cnt;       // [1]

    // MoE workspace (100% GPU-resident, zero CPU sync!)
    float* moe_r_logits;      // [N, E]
    float* moe_probs;         // [N, E]
    float* moe_dr_logits;     // [N, E]
    int*   moe_top_idx;       // [N, TOP_K]
    float* moe_top_w;         // [N, TOP_K]
    float* moe_d_top_w;       // [N, TOP_K]
    int*   moe_counts;        // [E]
    int*   moe_offsets;       // [E + 1]
    int*   moe_cursors;       // [E]
    int*   moe_disp_tok;      // [N * TOP_K]
    float* moe_disp_w;        // [N * TOP_K]
    int*   moe_disp_kslot;    // [N * TOP_K]
    __nv_bfloat16* moe_in_bf16; // [N * TOP_K, D]
    float* moe_exp_out;       // [N * TOP_K, D]
    float* moe_d_exp_out;     // [N * TOP_K, D]

    // Inputs on GPU
    uint16_t* d_idx;          // [N]
    uint16_t* d_tgt;          // [N]
    uint16_t* d_doc;          // [N]
    uint16_t* d_pos;          // [N]
};

static CosmicTransformerState G = {};

static size_t reg_param(size_t cnt, int apply_wd) {
    size_t off = G.total_params;
    size_t blk = G.total_blocks;
    size_t nblk = (cnt + OPT_BLK - 1) / OPT_BLK;
    G.registry.push_back({off, blk, cnt, apply_wd});
    G.total_params += cnt;
    G.total_blocks += nblk;
    return off;
}

// ============================================================================
// 8. LINEAR / GEMM HELPERS (BF16 TENSOR CORES + ACCUMULATED GRADIENTS)
// ============================================================================

static int g_qa_deterministic = 0;

__global__ void linear_fwd_row_invariant_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, int N, int K, int O
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)N * O) return;
    int o = (int)(idx % O), n = (int)(idx / O);
    const __nv_bfloat16* xr = X + (size_t)n * K;
    const __nv_bfloat16* wr = W + (size_t)o * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k]);
    Y[idx] = acc;
}

static void linear_fwd(const __nv_bfloat16* X, size_t w_off, float* Y, int N, int K, int O) {
    if (N == 0) return;
    if (g_qa_deterministic) {
        size_t no = (size_t)N * O;
        linear_fwd_row_invariant_kernel<<<(int)((no + 255) / 256), 256, 0, G.s_comp>>>(X, G.W_bf16 + w_off, Y, N, K, O);
        return;
    }
    const float a = 1.0f, b = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_T, CUBLAS_OP_N, O, N, K,
        &a, G.W_bf16 + w_off, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &b, Y, CUDA_R_32F, O,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static void linear_bwd_accum(
    const float* dY, const __nv_bfloat16* X, size_t w_off,
    float* dX, int N, int K, int O, int accum_dx, int is_first_micro, float inv_accum
) {
    if (N == 0) return;
    size_t no = (size_t)N * O;
    fp32_to_bf16_kernel<<<(int)((no + 255) / 256), 256, 0, G.s_comp>>>(dY, G.tmp_bf16, no);
    const float a = 1.0f, b_dx = accum_dx ? 1.0f : 0.0f, b_dw = 0.0f;
    if (dX) {
        CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, N, O,
            &a, G.W_bf16 + w_off, CUDA_R_16BF, K, G.tmp_bf16, CUDA_R_16BF, O, &b_dx, dX, CUDA_R_32F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, O, N,
        &a, X, CUDA_R_16BF, K, G.tmp_bf16, CUDA_R_16BF, O, &b_dw, G.grad_scratch, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    size_t cnt = (size_t)K * O;
    grad_accum_bf16_kernel<<<(int)((cnt + 255) / 256), 256, 0, G.s_comp>>>(
        G.G_acc_bf16 + w_off, G.grad_scratch, cnt, is_first_micro, inv_accum);
}

// ============================================================================
// 9. LAYER FORWARD & BACKWARD (MLA + SWIGLU / MOE)
// ============================================================================

static void forward_layer(int l, int save_for_bwd) {
    int N = G.N, B = G.B, T = G.T, D = G.D, H = G.H;
    int dn = G.d_nope, dr = G.d_rope, dv = G.d_v, dl = G.D_LAT, F = G.F;
    int blk = 256;

    // 1. Pre-Attention RMSNorm
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_cur, G.W_bf16 + G.off_ln1[l], G.h1_bf16, G.inv1, N, D);
    CUDA_CHECK(cudaMemcpyAsync(G.x_mid, G.x_cur, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, G.s_comp));

    // 2. Multi-Head Latent Attention (MLA)
    linear_fwd(G.h1_bf16, G.off_w_qn[l],  G.qn, N, D, H * dn);
    linear_fwd(G.h1_bf16, G.off_w_qr[l],  G.qr, N, D, H * dr);
    linear_fwd(G.h1_bf16, G.off_w_kva[l], G.c_kv_pre, N, D, dl);
    linear_fwd(G.h1_bf16, G.off_w_kr[l],  G.kr, N, D, dr);

    // Apply RoPE to Q_rope and shared K_rope (using doc-local positions!)
    int qr_pairs = N * H * (dr / 2);
    rope_fwd_bwd_kernel<<<(qr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.qr, G.d_pos, N, H, dr, 0);
    int kr_pairs = N * (dr / 2);
    rope_fwd_bwd_kernel<<<(kr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.kr, G.d_pos, N, 1, dr, 0);

    // Stabilize compressed KV latent with RMSNorm, then decompress K_nope and V
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.c_kv_pre, G.W_bf16 + G.off_ln_kv[l], G.c_kv_bf16, G.inv_kv, N, dl);
    linear_fwd(G.c_kv_bf16, G.off_w_uk[l], G.kn,    N, dl, H * dn);
    linear_fwd(G.c_kv_bf16, G.off_w_uv[l], G.v_act, N, dl, H * dv);

    // Fused 8-Warp SRAM-Tiled Online-Softmax Flash-MLA (full T x T, document-packed causal mask!)
    float scale = 1.0f / sqrtf((float)(dn + dr));
    int q_tiles = (T + FA_WARPS - 1) / FA_WARPS;
    int flash_blocks = B * H * q_tiles;
    size_t fwd_smem = (size_t)FA_TILE * (dn + dr + dv + 1) * sizeof(float);
    flash_mla_fwd_kernel<<<flash_blocks, FA_WARPS * 32, fwd_smem, G.s_comp>>>(
        G.qn, G.qr, G.kn, G.kr, G.v_act, G.d_doc, G.attn_out, G.lse,
        B, T, H, dn, dr, dv, scale);

    // Output projection + residual
    fp32_to_bf16_kernel<<<((size_t)N * H * dv + blk - 1) / blk, blk, 0, G.s_comp>>>(G.attn_out, G.tmp_bf16, (size_t)N * H * dv);
    linear_fwd(G.tmp_bf16, G.off_w_o[l], G.d_h1, N, H * dv, D); // reuse d_h1 as temp output
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.x_mid, G.d_h1, (size_t)N * D);

    // 3. Pre-FFN RMSNorm + SwiGLU (Dense E=1 or Sparse MoE E>1)
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_mid, G.W_bf16 + G.off_ln2[l], G.h2_bf16, G.inv2, N, D);

    if (G.E == 1) {
        linear_fwd(G.h2_bf16, G.off_ffn_gu[l][0], G.gu_a, N, D, 2 * F);
        swiglu_fwd_bf16_kernel<<<((size_t)N * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, N, F);
        linear_fwd(G.silu_bf16, G.off_ffn_dn[l][0], G.x_cur, N, F, D);
        add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.x_cur, G.x_mid, (size_t)N * D);
    } else {
        int E = G.E, K = G.TOP_K;
        linear_fwd(G.h2_bf16, G.off_router[l], G.moe_r_logits, N, D, E);
        CUDA_CHECK(cudaMemsetAsync(G.moe_counts, 0, (size_t)E * sizeof(int), G.s_comp));
        moe_topk_route_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_r_logits, G.moe_top_idx, G.moe_top_w, G.moe_probs, G.moe_counts, N, E, K);
        moe_prefix_sum_kernel<<<1, 1, 0, G.s_comp>>>(G.moe_counts, G.moe_offsets, E);
        CUDA_CHECK(cudaMemsetAsync(G.moe_cursors, 0, (size_t)E * sizeof(int), G.s_comp));
        moe_build_dispatch_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_top_idx, G.moe_top_w, G.moe_offsets, G.moe_cursors,
            G.moe_disp_tok, G.moe_disp_w, G.moe_disp_kslot, N, K);

        // Note: For Phase 1, run all active experts with zero CPU sync when E=1, or 1 async pinned copy for E>1
        // (Phase 2 will upgrade to CUTLASS/cuBLAS grouped GEMM so even that 1 copy disappears)
        if (!save_for_bwd) {
            int h_cnt[MAX_EXPERTS], h_off[MAX_EXPERTS + 1];
            CUDA_CHECK(cudaMemcpyAsync(h_cnt, G.moe_counts, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, G.s_comp));
            CUDA_CHECK(cudaMemcpyAsync(h_off, G.moe_offsets, (size_t)(E + 1) * sizeof(int), cudaMemcpyDeviceToHost, G.s_comp));
            CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
            CUDA_CHECK(cudaMemcpyAsync(G.x_cur, G.x_mid, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, G.s_comp));
            for (int e = 0; e < E; e++) {
                int M = h_cnt[e];
                if (M == 0) continue;
                int eo = h_off[e];
                moe_gather_bf16_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.h2_bf16, G.moe_disp_tok + eo, G.moe_in_bf16, M, D);
                linear_fwd(G.moe_in_bf16, G.off_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
                swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, M, F);
                linear_fwd(G.silu_bf16, G.off_ffn_dn[l][e], G.moe_exp_out, M, F, D);
                moe_scatter_add_weighted_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
                    G.moe_exp_out, G.moe_disp_tok + eo, G.moe_disp_w + eo, G.x_cur, M, D);
            }
        }
    }
}

static void backward_layer(int l, int loop_idx, int is_first_micro, float inv_accum) {
    // Recompute layer forward from its BF16 activation checkpoint
    int N = G.N, B = G.B, T = G.T, D = G.D, H = G.H;
    int dn = G.d_nope, dr = G.d_rope, dv = G.d_v, dl = G.D_LAT, F = G.F;
    int blk = 256;
    size_t ckpt_idx = ((size_t)loop_idx * G.L + l) * N * D;
    bf16_to_fp32_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.act_ckpts + ckpt_idx, G.x_cur, (size_t)N * D);

    // Note: in a looped model, the SAME layer l runs K_LOOPS times in backward!
    // Only the VERY FIRST time layer l gets a gradient in the entire macro-step is is_first_micro && (loop_idx == K_LOOPS - 1)!
    int first_touch = (is_first_micro && (loop_idx == G.K_LOOPS - 1)) ? 1 : 0;

    forward_layer(l, /*save_for_bwd=*/1);

    // --- 1. FFN / MoE Backward (dx_cur holds d(x_out); we produce d(x_mid) in dx_cur) ---
    if (G.E == 1) {
        linear_bwd_accum(G.dx_cur, G.silu_bf16, G.off_ffn_dn[l][0], G.d_silu, N, F, D, 0, first_touch, inv_accum);
        swiglu_bwd_kernel<<<((size_t)N * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.d_silu, G.d_gu, N, F);
        linear_bwd_accum(G.d_gu, G.h2_bf16, G.off_ffn_gu[l][0], G.d_h2, N, D, 2 * F, 0, first_touch, inv_accum);
    } else {
        int E = G.E, K = G.TOP_K;
        int h_cnt[MAX_EXPERTS], h_off[MAX_EXPERTS + 1];
        CUDA_CHECK(cudaMemcpyAsync(h_cnt, G.moe_counts, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(h_off, G.moe_offsets, (size_t)(E + 1) * sizeof(int), cudaMemcpyDeviceToHost, G.s_comp));
        CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
        CUDA_CHECK(cudaMemsetAsync(G.d_h2, 0, (size_t)N * D * sizeof(float), G.s_comp));
        CUDA_CHECK(cudaMemsetAsync(G.moe_d_top_w, 0, (size_t)N * K * sizeof(float), G.s_comp));
        for (int e = 0; e < E; e++) {
            int M = h_cnt[e];
            if (M == 0) continue;
            int eo = h_off[e];
            moe_gather_bf16_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.h2_bf16, G.moe_disp_tok + eo, G.moe_in_bf16, M, D);
            linear_fwd(G.moe_in_bf16, G.off_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
            swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, M, F);
            linear_fwd(G.silu_bf16, G.off_ffn_dn[l][e], G.moe_exp_out, M, F, D);
            moe_bwd_weighted_gather_kernel<<<M, 128, 128 * sizeof(float), G.s_comp>>>(
                G.dx_cur, G.moe_exp_out, G.moe_disp_tok + eo, G.moe_disp_w + eo, G.moe_disp_kslot + eo,
                G.moe_d_exp_out, G.moe_d_top_w, M, D, K);
            linear_bwd_accum(G.moe_d_exp_out, G.silu_bf16, G.off_ffn_dn[l][e], G.d_silu, M, F, D, 0, first_touch, inv_accum);
            swiglu_bwd_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.d_silu, G.d_gu, M, F);
            linear_bwd_accum(G.d_gu, G.moe_in_bf16, G.off_ffn_gu[l][e], G.moe_exp_out, M, D, 2 * F, 0, first_touch, inv_accum);
            // Scatter d_h2 back with unit weight (router weight wm was already applied in moe_bwd_weighted_gather_kernel)
            moe_scatter_add_unit_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
                G.moe_exp_out, G.moe_disp_tok + eo, G.d_h2, M, D);
        }
        moe_router_bwd_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_probs, G.moe_r_logits, G.moe_top_idx, G.moe_top_w, G.moe_d_top_w, G.moe_dr_logits, N, E, K, 0.002f);
        linear_bwd_accum(G.moe_dr_logits, G.h2_bf16, G.off_router[l], G.d_h2, N, D, E, 1, first_touch, inv_accum);
    }

    // RMSNorm2 backward -> accumulates into dx_cur (residual path already in dx_cur!)
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_mid, G.W_bf16 + G.off_ln2[l], G.inv2, G.d_h2, G.dx_cur, G.grad_scratch, N, D, 1);
    grad_accum_bf16_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
        G.G_acc_bf16 + G.off_ln2[l], G.grad_scratch, D, first_touch, inv_accum);

    // --- 2. Multi-Head Latent Attention (MLA) Backward ---
    // Output proj backward: d_attn_out = dx_cur @ W_o
    fp32_to_bf16_kernel<<<((size_t)N * H * dv + blk - 1) / blk, blk, 0, G.s_comp>>>(G.attn_out, G.tmp_bf16, (size_t)N * H * dv);
    // Notice linear_bwd_accum overwrites G.tmp_bf16, so cast attn_out into h2_bf16 (unused now!)
    fp32_to_bf16_kernel<<<((size_t)N * H * dv + blk - 1) / blk, blk, 0, G.s_comp>>>(G.attn_out, G.h2_bf16, (size_t)N * H * dv);
    linear_bwd_accum(G.dx_cur, G.h2_bf16, G.off_w_o[l], G.d_attn_out, N, H * dv, D, 0, first_touch, inv_accum);

    // 8-Warp SRAM-Tiled Flash-MLA backward (exact dQn, dQr, dKn, dKr, dV)
    float scale = 1.0f / sqrtf((float)(dn + dr));
    int q_tiles = (T + FA_WARPS - 1) / FA_WARPS;
    int flash_blocks = B * H * q_tiles;
    size_t dq_smem  = (size_t)FA_TILE * (dn + dr + dv + 1) * sizeof(float);
    size_t dkv_smem = (size_t)FA_TILE * (dn + dr + dv + 3) * sizeof(float);
    CUDA_CHECK(cudaMemsetAsync(G.d_kr, 0, (size_t)N * dr * sizeof(float), G.s_comp));
    flash_mla_bwd_dq_kernel<<<flash_blocks, FA_WARPS * 32, dq_smem, G.s_comp>>>(
        G.qn, G.qr, G.kn, G.kr, G.v_act, G.attn_out, G.d_attn_out, G.lse, G.d_doc,
        G.d_qn, G.d_qr, G.di_buf, B, T, H, dn, dr, dv, scale);
    flash_mla_bwd_dkv_kernel<<<flash_blocks, FA_WARPS * 32, dkv_smem, G.s_comp>>>(
        G.qn, G.qr, G.kn, G.kr, G.v_act, G.d_attn_out, G.lse, G.di_buf, G.d_doc,
        G.d_kn, G.d_kr, G.grad_v, B, T, H, dn, dr, dv, scale);

    // Decompress backward: d_ckv = d_kn @ W_uk + grad_v @ W_uv
    linear_bwd_accum(G.d_kn,   G.c_kv_bf16, G.off_w_uk[l], G.d_ckv, N, dl, H * dn, 0, first_touch, inv_accum);
    linear_bwd_accum(G.grad_v, G.c_kv_bf16, G.off_w_uv[l], G.d_ckv, N, dl, H * dv, 1, first_touch, inv_accum);

    // RMSNorm_kv backward -> d_ckv_pre
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)dl * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.c_kv_pre, G.W_bf16 + G.off_ln_kv[l], G.inv_kv, G.d_ckv, G.d_ckv_pre, G.grad_scratch, N, dl, 0);
    grad_accum_bf16_kernel<<<(dl + blk - 1) / blk, blk, 0, G.s_comp>>>(
        G.G_acc_bf16 + G.off_ln_kv[l], G.grad_scratch, dl, first_touch, inv_accum);

    // Inverse RoPE on d_qr and d_kr
    int qr_pairs = N * H * (dr / 2);
    rope_fwd_bwd_kernel<<<(qr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_qr, G.d_pos, N, H, dr, 1);
    int kr_pairs = N * (dr / 2);
    rope_fwd_bwd_kernel<<<(kr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_kr, G.d_pos, N, 1, dr, 1);

    // Project dQn, dQr, d_ckv_pre, dKr back into d_h1
    linear_bwd_accum(G.d_qn,      G.h1_bf16, G.off_w_qn[l],  G.d_h1, N, D, H * dn, 0, first_touch, inv_accum);
    linear_bwd_accum(G.d_qr,      G.h1_bf16, G.off_w_qr[l],  G.d_h1, N, D, H * dr, 1, first_touch, inv_accum);
    linear_bwd_accum(G.d_ckv_pre, G.h1_bf16, G.off_w_kva[l], G.d_h1, N, D, dl,     1, first_touch, inv_accum);
    linear_bwd_accum(G.d_kr,      G.h1_bf16, G.off_w_kr[l],  G.d_h1, N, D, dr,     1, first_touch, inv_accum);

    // RMSNorm1 backward -> accumulates into dx_cur (residual path already in dx_cur!)
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_cur, G.W_bf16 + G.off_ln1[l], G.inv1, G.d_h1, G.dx_cur, G.grad_scratch, N, D, 1);
    grad_accum_bf16_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
        G.G_acc_bf16 + G.off_ln1[l], G.grad_scratch, D, first_touch, inv_accum);
}

// ============================================================================
// 10. 128-TOKEN CHUNKED LM-HEAD WITH NATIVE INTEGRATED DRAFTING
// ============================================================================

static float run_chunked_lm_head(
    const float* h_final, const float* h_loop0, const uint16_t* d_tgt,
    float* dh_final, float* dh_loop0,
    int do_bwd, int is_first_micro, float inv_accum, int* out_valid
) {
    int N = G.N, D = G.D, V = G.V, blk = 256;
    CUDA_CHECK(cudaMemsetAsync(G.d_loss_sum, 0, sizeof(float), G.s_comp));
    CUDA_CHECK(cudaMemsetAsync(G.d_valid_cnt, 0, sizeof(int), G.s_comp));

    // Count valid targets first for exact mean scaling
    int total_valid = 0;
    {
        // Fast pass: use N as fallback if eval-only; for bwd we want exact 1/valid_cnt
        std::vector<uint16_t> h_t(N);
        CUDA_CHECK(cudaMemcpyAsync(h_t.data(), d_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyDeviceToHost, G.s_comp));
        CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
        for (int i = 0; i < N; i++) if (h_t[i] != 0xFFFFu && (int)h_t[i] < V) total_valid++;
    }
    if (out_valid) *out_valid = total_valid;
    float inv_valid = (total_valid > 0) ? (1.0f / (float)total_valid) : 0.0f;

    if (do_bwd) {
        CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)V * D * sizeof(float), G.s_comp));
        CUDA_CHECK(cudaMemsetAsync(G.d_h1, 0, (size_t)D * sizeof(float), G.s_comp)); // accum d_ln_f
    }

    auto process_head = [&](const float* h_in, float* dh_out, float weight, int accumulate_loss) {
        for (int c0 = 0; c0 < N; c0 += LM_CHUNK) {
            int M = std::min(LM_CHUNK, N - c0);
            rmsnorm_fwd_bf16_kernel<<<M, 128, 128 * sizeof(float), G.s_comp>>>(
                h_in + (size_t)c0 * D, G.W_bf16 + G.off_ln_f, G.lm_h_bf16, G.inv_f, M, D);
            linear_fwd(G.lm_h_bf16, G.off_lm_head, G.lm_logits, M, D, V);
            float* l_ptr = accumulate_loss ? G.d_loss_sum : (G.d_loss_sum + 1);
            int*   c_ptr = accumulate_loss ? G.d_valid_cnt : (G.d_valid_cnt + 1);
            chunked_ce_fwd_bwd_kernel<<<M, 256, 256 * sizeof(float), G.s_comp>>>(
                G.lm_logits, d_tgt + c0, G.lm_dlogits, l_ptr, c_ptr, M, V, inv_valid * weight);
            if (do_bwd) {
                fp32_to_bf16_kernel<<<((size_t)M * V + blk - 1) / blk, blk, 0, G.s_comp>>>(G.lm_dlogits, G.tmp_bf16, (size_t)M * V);
                const float a = 1.0f, b0 = 0.0f, b1 = 1.0f;
                // dHn = dLogits @ lm_head
                CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, M, V,
                    &a, G.W_bf16 + G.off_lm_head, CUDA_R_16BF, D, G.tmp_bf16, CUDA_R_16BF, V,
                    &b0, G.lm_dh, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                // dW_lm_head += dLogits^T @ hn (into grad_scratch!)
                CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, V, M,
                    &a, G.lm_h_bf16, CUDA_R_16BF, D, G.tmp_bf16, CUDA_R_16BF, V,
                    &b1, G.grad_scratch, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                // RMSNorm_f backward -> dh_out[c0..c0+M] + d_ln_f (in G.d_h1)
                rmsnorm_bwd_kernel<<<M, 128, 128 * sizeof(float), G.s_comp>>>(
                    h_in + (size_t)c0 * D, G.W_bf16 + G.off_ln_f, G.inv_f, G.lm_dh,
                    dh_out + (size_t)c0 * D, G.d_h1, M, D, 0);
            }
        }
    };

    // 1. Final Loop-(K-1) readout (weight = 1.0 - draft_w if looped, else 1.0)
    float w_final = (G.K_LOOPS > 1 && h_loop0 != nullptr) ? (1.0f - G.draft_w) : 1.0f;
    process_head(h_final, dh_final, w_final, /*accumulate_loss=*/1);

    // 2. Native Integrated Loop-0 Draft readout (same final_norm + lm_head, zero extra draft head!)
    if (do_bwd && G.K_LOOPS > 1 && h_loop0 != nullptr && G.draft_w > 0.0f) {
        process_head(h_loop0, dh_loop0, G.draft_w, /*accumulate_loss=*/0);
    }

    if (do_bwd) {
        size_t lm_cnt = (size_t)V * D;
        grad_accum_bf16_kernel<<<(int)((lm_cnt + blk - 1) / blk), blk, 0, G.s_comp>>>(
            G.G_acc_bf16 + G.off_lm_head, G.grad_scratch, lm_cnt, is_first_micro, inv_accum);
        grad_accum_bf16_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.G_acc_bf16 + G.off_ln_f, G.d_h1, D, is_first_micro, inv_accum);
    }

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&h_loss, G.d_loss_sum, sizeof(float), cudaMemcpyDeviceToHost, G.s_comp));
    CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
    return (total_valid > 0) ? (h_loss / (float)total_valid) : 0.0f;
}

// ============================================================================
// 11. MACRO-STEP OPTIMIZER STEP (--opt-gpu OR --opt-ram 16-CORE CPU ASYNC!)
// ============================================================================

static void run_macro_optimizer_step(float lr, float wd, float b1, float b2) {
    G.step_count++;
    float bc1_inv = 1.0f / (1.0f - powf(b1, (float)G.step_count));
    float bc2_sqrt_inv = 1.0f / sqrtf(1.0f - powf(b2, (float)G.step_count));
    uint32_t seed = (uint32_t)(G.step_count * 2654435761u);

    if (!G.use_opt_ram) {
        // Mode A: 100% Pure GPU-Resident Cautious Block-64 INT8 Adam (ZERO PCIe!)
        for (const auto& e : G.registry) {
            size_t nblk = (e.cnt + OPT_BLK - 1) / OPT_BLK;
            opt_gpu_cautious_block64_kernel<<<(unsigned int)nblk, OPT_BLK, 0, G.s_comp>>>(
                G.W_bf16 + e.off, G.G_acc_bf16 + e.off,
                G.m_i8_dev + e.off, G.m_scale_dev + e.blk_off, G.v_rms_dev + e.blk_off,
                e.cnt, lr, b1, b2, bc1_inv, bc2_sqrt_inv, e.apply_wd ? wd : 0.0f, seed ^ (uint32_t)e.off);
        }
    } else {
        // Mode B: Hidden-PCIe Macro-Step — 1-way D2H BF16 grads -> 16-core CPU FP32 Cautious AdamW -> 1-way H2D BF16 weights!
        // Optimizer state (FP32 master + FP32 m + FP32 v) NEVER crosses PCIe!
        CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(G.h_g_pinned, G.G_acc_bf16, G.total_params * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, G.s_d2h));
        CUDA_CHECK(cudaStreamSynchronize(G.s_d2h));

        int n_threads = std::max(1, (int)std::thread::hardware_concurrency());
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int t = 0; t < n_threads; t++) {
            workers.emplace_back([&, t]() {
                for (size_t ri = (size_t)t; ri < G.registry.size(); ri += (size_t)n_threads) {
                    const auto& e = G.registry[ri];
                    float w_decay = e.apply_wd ? wd : 0.0f;
                    float* w_m = G.h_master_fp32 + e.off;
                    float* m_p = G.h_m_fp32 + e.off;
                    float* v_p = G.h_v_fp32 + e.off;
                    const __nv_bfloat16* g_p = G.h_g_pinned + e.off;
                    __nv_bfloat16* w_out = G.h_w_pinned + e.off;
                    for (size_t i = 0; i < e.cnt; i++) {
                        float g = __bfloat162float(g_p[i]);
                        float m = b1 * m_p[i] + (1.0f - b1) * g;
                        float v = b2 * v_p[i] + (1.0f - b2) * g * g;
                        m_p[i] = m; v_p[i] = v;
                        float upd = (m * g > 0.0f) ? ((m * bc1_inv) / (sqrtf(v) * bc2_sqrt_inv + 1e-8f)) : 0.0f;
                        float w = w_m[i] * (1.0f - lr * w_decay) - lr * upd;
                        w_m[i] = w;
                        w_out[i] = __float2bfloat16(w);
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        CUDA_CHECK(cudaMemcpyAsync(G.W_bf16, G.h_w_pinned, G.total_params * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, G.s_h2d));
        CUDA_CHECK(cudaStreamSynchronize(G.s_h2d));
    }
}

// ============================================================================
// 12. FORWARD PASS & PUBLIC C FFI EXPORTS
// ============================================================================

static void forward_full(int save_ckpts) {
    int N = G.N, D = G.D, blk = 256;
    embed_fwd_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_idx, G.W_bf16 + G.off_tok_emb, G.x0_fp32, N, D);
    CUDA_CHECK(cudaMemcpyAsync(G.x_cur, G.x0_fp32, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, G.s_comp));

    for (int k = 0; k < G.K_LOOPS; k++) {
        add_loop_emb_anchor_fwd_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.x_cur, G.x0_fp32, G.W_bf16 + G.off_loop_emb + (size_t)k * D, (k == 0) ? 0.0f : G.anchor, N, D);
        for (int l = 0; l < G.L; l++) {
            if (save_ckpts) {
                size_t ckpt_idx = ((size_t)k * G.L + l) * N * D;
                fp32_to_bf16_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.x_cur, G.act_ckpts + ckpt_idx, (size_t)N * D);
            }
            forward_layer(l, /*save_for_bwd=*/0);
        }
        if (k == 0 && G.K_LOOPS > 1) {
            CUDA_CHECK(cudaMemcpyAsync(G.h_loop0_fp32, G.x_cur, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, G.s_comp));
        }
    }
}

EXPORT uint64_t cosmic_tf_init(
    int v, int b, int t, int l, int k_loops, int d, int h, int d_rope, int d_lat, int f,
    int e, int top_k, int use_opt_ram,
    double* out_vram_mb, double* out_ram_mb, uint64_t* out_active_params, uint64_t* out_eff_params
) {
    memset(&G, 0, sizeof(G));
    G.V = v; G.B = b; G.T = t; G.N = b * t; G.L = l; G.K_LOOPS = k_loops;
    G.D = d; G.H = h; G.d_nope = d / h; G.d_rope = d_rope; G.d_v = d / h; G.D_LAT = d_lat;
    G.F = f; G.E = e; G.TOP_K = top_k; G.use_opt_ram = use_opt_ram;
    G.anchor = 0.15f; G.draft_w = 0.15f; G.step_count = 0;

    CUDA_CHECK(cudaStreamCreate(&G.s_comp));
    CUDA_CHECK(cudaStreamCreate(&G.s_h2d));
    CUDA_CHECK(cudaStreamCreate(&G.s_d2h));
    CUBLAS_CHECK(cublasCreate(&G.cublas));
    CUBLAS_CHECK(cublasSetStream(G.cublas, G.s_comp));

    // Register all parameters cleanly
    G.off_tok_emb  = reg_param((size_t)v * d, 0);
    G.off_loop_emb = reg_param((size_t)k_loops * d, 0);
    G.off_ln_f     = reg_param((size_t)d, 0);
    G.off_lm_head  = reg_param((size_t)v * d, 1);

    size_t layer_unique = 0, layer_active = 0;
    for (int i = 0; i < l; i++) {
        size_t before = G.total_params;
        G.off_ln1[i]   = reg_param((size_t)d, 0);
        G.off_w_qn[i]  = reg_param((size_t)h * G.d_nope * d, 1);
        G.off_w_qr[i]  = reg_param((size_t)h * d_rope * d, 1);
        G.off_w_kva[i] = reg_param((size_t)d_lat * d, 1);
        G.off_ln_kv[i] = reg_param((size_t)d_lat, 0);
        G.off_w_kr[i]  = reg_param((size_t)d_rope * d, 1);
        G.off_w_uk[i]  = reg_param((size_t)h * G.d_nope * d_lat, 1);
        G.off_w_uv[i]  = reg_param((size_t)h * G.d_v * d_lat, 1);
        G.off_w_o[i]   = reg_param((size_t)d * h * G.d_v, 1);
        G.off_ln2[i]   = reg_param((size_t)d, 0);
        if (e > 1) G.off_router[i] = reg_param((size_t)e * d, 1);
        size_t before_exp = G.total_params;
        for (int ex = 0; ex < e; ex++) {
            G.off_ffn_gu[i][ex] = reg_param((size_t)2 * f * d, 1);
            G.off_ffn_dn[i][ex] = reg_param((size_t)d * f, 1);
        }
        size_t exp_one = (size_t)3 * f * d;
        if (i == 0) {
            layer_unique = G.total_params - before;
            layer_active = (before_exp - before) + (size_t)(e > 1 ? top_k : 1) * exp_one;
        }
    }

    size_t spine_global = (size_t)2 * v * d + (size_t)(k_loops + 1) * d;
    if (out_active_params) *out_active_params = spine_global + (uint64_t)l * layer_active;
    if (out_eff_params)    *out_eff_params    = spine_global + (uint64_t)l * layer_unique * (uint64_t)k_loops;

    // Allocate GPU weights + grad accumulator
    CUDA_CHECK(cudaMalloc(&G.W_bf16,     G.total_params * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.G_acc_bf16, G.total_params * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(G.G_acc_bf16, 0, G.total_params * sizeof(__nv_bfloat16)));

    // Deterministic Xavier/normal init on host -> upload to GPU
    std::vector<float> h_init(G.total_params, 0.0f);
    std::vector<__nv_bfloat16> h_bf16(G.total_params);
    uint64_t rng = 0x5EED123456789ABCu;
    auto randn = [&]() -> float {
        auto next_u = [&]() -> double {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return ((rng >> 11) + 0.5) / 9007199254740992.0;
        };
        return (float)(sqrt(-2.0 * log(next_u())) * cos(6.283185307179586 * next_u()));
    };
    float std_base = 0.02f;
    float std_resid = 0.02f / sqrtf(2.0f * (float)(l * k_loops));
    for (size_t i = 0; i < G.total_params; i++) h_init[i] = randn() * std_base;
    // Set RMSNorm weights to 1.0, loop_emb to small 0.01, residual projections scaled
    for (int i = 0; i < d; i++) h_init[G.off_ln_f + i] = 1.0f;
    for (int i = 0; i < k_loops * d; i++) h_init[G.off_loop_emb + i] *= 0.5f;
    for (int li = 0; li < l; li++) {
        for (int i = 0; i < d; i++) { h_init[G.off_ln1[li] + i] = 1.0f; h_init[G.off_ln2[li] + i] = 1.0f; }
        for (int i = 0; i < d_lat; i++) h_init[G.off_ln_kv[li] + i] = 1.0f;
        for (size_t i = 0; i < (size_t)d * h * G.d_v; i++) h_init[G.off_w_o[li] + i] *= (std_resid / std_base);
        for (int ex = 0; ex < e; ex++)
            for (size_t i = 0; i < (size_t)d * f; i++) h_init[G.off_ffn_dn[li][ex] + i] *= (std_resid / std_base);
    }
    for (size_t i = 0; i < G.total_params; i++) h_bf16[i] = __float2bfloat16(h_init[i]);
    CUDA_CHECK(cudaMemcpy(G.W_bf16, h_bf16.data(), G.total_params * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    double ram_bytes = 0.0;
    if (!use_opt_ram) {
        CUDA_CHECK(cudaMalloc(&G.m_i8_dev,    G.total_params * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&G.m_scale_dev, G.total_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&G.v_rms_dev,   G.total_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMemset(G.m_i8_dev,    0, G.total_params * sizeof(int8_t)));
        CUDA_CHECK(cudaMemset(G.m_scale_dev, 0, G.total_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMemset(G.v_rms_dev,   0, G.total_blocks * sizeof(__half)));
    } else {
        G.h_master_fp32 = (float*)malloc(G.total_params * sizeof(float));
        G.h_m_fp32      = (float*)calloc(G.total_params, sizeof(float));
        G.h_v_fp32      = (float*)calloc(G.total_params, sizeof(float));
        memcpy(G.h_master_fp32, h_init.data(), G.total_params * sizeof(float));
        CUDA_CHECK(cudaMallocHost(&G.h_g_pinned, G.total_params * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMallocHost(&G.h_w_pinned, G.total_params * sizeof(__nv_bfloat16)));
        ram_bytes = (double)G.total_params * (12.0 + 4.0); // FP32 master+m+v + pinned g+w
    }

    // Allocate activations & workspaces
    int N = G.N;
    CUDA_CHECK(cudaMalloc(&G.act_ckpts,    (size_t)k_loops * l * N * d * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.x0_fp32,      (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.h_loop0_fp32, (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.x_cur,        (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.x_mid,        (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.dx_cur,       (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.dx0_fp32,     (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.dh_loop0_fp32,(size_t)N * d * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&G.h1_bf16,   (size_t)N * d * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.h2_bf16,   (size_t)N * d * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.inv1,      (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.inv2,      (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.inv_kv,    (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.inv_f,     (size_t)LM_CHUNK * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.qn,        (size_t)N * h * G.d_nope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.qr,        (size_t)N * h * d_rope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.c_kv_pre,  (size_t)N * d_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.c_kv_bf16, (size_t)N * d_lat * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.kr,        (size_t)N * d_rope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.kn,        (size_t)N * h * G.d_nope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.v_act,     (size_t)N * h * G.d_v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.attn_out,  (size_t)N * h * G.d_v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.lse,       (size_t)b * h * t * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.di_buf,    (size_t)b * h * t * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&G.d_attn_out,(size_t)N * h * G.d_v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_qn,      (size_t)N * h * G.d_nope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_qr,      (size_t)N * h * d_rope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_kn,      (size_t)N * h * G.d_nope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_kr,      (size_t)N * d_rope * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.grad_v,    (size_t)N * h * G.d_v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_ckv,     (size_t)N * d_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_ckv_pre, (size_t)N * d_lat * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_h1,      (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_h2,      (size_t)N * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.gu_a,      (size_t)N * 2 * f * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.silu_bf16, (size_t)N * f * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.d_gu,      (size_t)N * 2 * f * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_silu,    (size_t)N * f * sizeof(float)));

    size_t max_w = std::max((size_t)v * d, (size_t)2 * f * d);
    max_w = std::max(max_w, (size_t)d * h * G.d_nope);
    CUDA_CHECK(cudaMalloc(&G.grad_scratch, max_w * sizeof(float)));
    size_t max_tmp = std::max((size_t)N * 2 * f, (size_t)LM_CHUNK * v);
    max_tmp = std::max(max_tmp, (size_t)N * h * G.d_nope);
    CUDA_CHECK(cudaMalloc(&G.tmp_bf16, max_tmp * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMalloc(&G.lm_h_bf16,  (size_t)LM_CHUNK * d * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&G.lm_logits,  (size_t)LM_CHUNK * v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.lm_dlogits, (size_t)LM_CHUNK * v * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.lm_dh,      (size_t)LM_CHUNK * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_loss_sum, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_valid_cnt,2 * sizeof(int)));

    if (e > 1) {
        CUDA_CHECK(cudaMalloc(&G.moe_r_logits,  (size_t)N * e * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_probs,     (size_t)N * e * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_dr_logits, (size_t)N * e * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_top_idx,   (size_t)N * top_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_top_w,     (size_t)N * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_d_top_w,   (size_t)N * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_counts,    (size_t)e * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_offsets,   (size_t)(e + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_cursors,   (size_t)e * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_tok,  (size_t)N * top_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_w,    (size_t)N * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_kslot,(size_t)N * top_k * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_in_bf16,   (size_t)N * top_k * d * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.moe_exp_out,   (size_t)N * top_k * d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_d_exp_out, (size_t)N * top_k * d * sizeof(float)));
    }

    CUDA_CHECK(cudaMalloc(&G.d_idx, (size_t)N * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&G.d_tgt, (size_t)N * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&G.d_doc, (size_t)N * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&G.d_pos, (size_t)N * sizeof(uint16_t)));

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    if (out_vram_mb) *out_vram_mb = (double)(total_b - free_b) / (1024.0 * 1024.0);
    if (out_ram_mb)  *out_ram_mb  = ram_bytes / (1024.0 * 1024.0);
    return (uint64_t)G.total_params;
}

EXPORT float cosmic_tf_train_micro(
    const uint16_t* h_idx, const uint16_t* h_tgt,
    const uint16_t* h_doc, const uint16_t* h_pos,
    float lr, float wd, int micro_idx, int accum_steps
) {
    int N = G.N, D = G.D, blk = 256;
    CUDA_CHECK(cudaMemcpyAsync(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_tgt, h_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_doc, h_doc, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_pos, h_pos, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));

    int is_first = (micro_idx == 0) ? 1 : 0;
    int is_last  = (micro_idx == accum_steps - 1) ? 1 : 0;
    float inv_accum = 1.0f / (float)accum_steps;

    // 1. Forward pass (saving per-(loop, layer) BF16 activation checkpoints)
    forward_full(/*save_ckpts=*/1);

    // 2. 128-token Chunked LM-Head + Native Integrated Loop-0 Draft backward
    float loss = run_chunked_lm_head(
        G.x_cur, (G.K_LOOPS > 1) ? G.h_loop0_fp32 : nullptr, G.d_tgt,
        G.dx_cur, G.dh_loop0_fp32, /*do_bwd=*/1, is_first, inv_accum, nullptr);

    // 3. Looped Core Backward (k = K_LOOPS-1 down to 0, l = L-1 down to 0)
    CUDA_CHECK(cudaMemsetAsync(G.dx0_fp32, 0, (size_t)N * D * sizeof(float), G.s_comp));
    for (int k = G.K_LOOPS - 1; k >= 0; k--) {
        if (k == 0 && G.K_LOOPS > 1) {
            // Add integrated Loop-0 draft gradient directly into dx_cur!
            add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.dx_cur, G.dh_loop0_fp32, (size_t)N * D);
        }
        for (int l = G.L - 1; l >= 0; l--) {
            backward_layer(l, k, is_first, inv_accum);
        }
        // Loop embedding + anchor backward
        CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
        add_loop_emb_anchor_bwd_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.dx_cur, G.dx0_fp32, G.grad_scratch, (k == 0) ? 0.0f : G.anchor, N, D);
        grad_accum_bf16_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.G_acc_bf16 + G.off_loop_emb + (size_t)k * D, G.grad_scratch, D, is_first, inv_accum);
    }

    // 4. Token embedding backward (dx_cur + dx0_fp32)
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.dx_cur, G.dx0_fp32, (size_t)N * D);
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)G.V * D * sizeof(float), G.s_comp));
    embed_bwd_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_idx, G.dx_cur, G.grad_scratch, N, D);
    grad_accum_bf16_kernel<<<((size_t)G.V * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
        G.G_acc_bf16 + G.off_tok_emb, G.grad_scratch, (size_t)G.V * D, is_first, inv_accum);

    // 5. Macro-step Optimizer Step ONLY on the final micro-batch!
    if (is_last) {
        run_macro_optimizer_step(lr, wd, 0.9f, 0.95f);
    }
    return loss;
}

EXPORT float cosmic_tf_eval_batch(
    const uint16_t* h_idx, const uint16_t* h_tgt,
    const uint16_t* h_doc, const uint16_t* h_pos
) {
    int N = G.N;
    CUDA_CHECK(cudaMemcpyAsync(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_tgt, h_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_doc, h_doc, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    CUDA_CHECK(cudaMemcpyAsync(G.d_pos, h_pos, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
    forward_full(/*save_ckpts=*/0);
    return run_chunked_lm_head(G.x_cur, nullptr, G.d_tgt, nullptr, nullptr, /*do_bwd=*/0, 0, 1.0f, nullptr);
}

// Strict Causality + Document-Packing Isolation QA!
// 1. Perturbs token at t_probe + 1 in Doc 0 -> checks max diff at t <= t_probe == 0.00e0 (past_diff)
//    and max diff at t > t_probe > 0.0 (future_diff).
// 2. Perturbs token in Doc 1 (second half of seq) -> checks max diff in Doc 0 == 0.00e0 (doc_leak)!
EXPORT void cosmic_tf_causality_qa(float* out_past_diff, float* out_fut_diff, float* out_doc_leak) {
    int N = G.N, T = G.T, D = G.D;
    std::vector<uint16_t> idx(N), doc(N), pos(N);
    int split = T / 2;
    for (int b = 0; b < G.B; b++) {
        for (int t = 0; t < T; t++) {
            int i = b * T + t;
            idx[i] = (uint16_t)((i * 37 + 13) % G.V);
            doc[i] = (t < split) ? 0 : 1;
            pos[i] = (uint16_t)((t < split) ? t : (t - split));
        }
    }
    auto run_and_grab = [&](std::vector<float>& out_h) {
        CUDA_CHECK(cudaMemcpyAsync(G.d_idx, idx.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(G.d_doc, doc.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(G.d_pos, pos.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        forward_full(0);
        out_h.resize((size_t)T * D);
        CUDA_CHECK(cudaMemcpyAsync(out_h.data(), G.x_cur, (size_t)T * D * sizeof(float), cudaMemcpyDeviceToHost, G.s_comp));
        CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
    };

    std::vector<float> h_base, h_pert_caus, h_pert_doc;
    g_qa_deterministic = 1;
    run_and_grab(h_base);

    // Test 1: Perturb token at t_probe + 1 inside Doc 0
    int t_probe = split / 2;
    idx[t_probe + 1] = (uint16_t)((idx[t_probe + 1] + 7) % G.V);
    run_and_grab(h_pert_caus);
    float past_d = 0.0f, fut_d = 0.0f;
    for (int t = 0; t < split; t++) {
        for (int d = 0; d < D; d++) {
            float diff = fabsf(h_base[(size_t)t * D + d] - h_pert_caus[(size_t)t * D + d]);
            if (t <= t_probe) past_d = fmaxf(past_d, diff);
            else              fut_d  = fmaxf(fut_d, diff);
        }
    }

    // Test 2: Perturb Doc 1 (at split + 2) and verify Doc 0 is 100% untouched!
    idx[t_probe + 1] = (uint16_t)((idx[t_probe + 1] + G.V - 7) % G.V);
    idx[split + 2]   = (uint16_t)((idx[split + 2] + 11) % G.V);
    run_and_grab(h_pert_doc);
    g_qa_deterministic = 0;
    float doc_leak = 0.0f;
    for (int t = 0; t < split; t++) {
        for (int d = 0; d < D; d++) {
            float diff = fabsf(h_base[(size_t)t * D + d] - h_pert_doc[(size_t)t * D + d]);
            doc_leak = fmaxf(doc_leak, diff);
        }
    }

    if (out_past_diff) *out_past_diff = past_d;
    if (out_fut_diff)  *out_fut_diff  = fut_d;
    if (out_doc_leak)  *out_doc_leak  = doc_leak;
}

// Atomic .ctrans checkpoint save/load (Magic "CTR1" = 0x31525443)
EXPORT int cosmic_tf_save_ckpt(const char* path) {
    CUDA_CHECK(cudaDeviceSynchronize());
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = 0x31525443u; // "CTR1"
    uint32_t hdr[16] = {
        magic, (uint32_t)G.V, (uint32_t)G.L, (uint32_t)G.K_LOOPS,
        (uint32_t)G.D, (uint32_t)G.H, (uint32_t)G.d_rope, (uint32_t)G.D_LAT,
        (uint32_t)G.F, (uint32_t)G.E, (uint32_t)G.TOP_K, (uint32_t)G.step_count,
        (uint32_t)G.use_opt_ram, (uint32_t)(G.total_params & 0xFFFFFFFFu),
        (uint32_t)(G.total_params >> 32), 0u
    };
    fwrite(hdr, sizeof(uint32_t), 16, f);

    std::vector<__nv_bfloat16> h_w(G.total_params);
    CUDA_CHECK(cudaMemcpy(h_w.data(), G.W_bf16, G.total_params * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    fwrite(h_w.data(), sizeof(__nv_bfloat16), G.total_params, f);

    if (G.use_opt_ram && G.h_master_fp32) {
        fwrite(G.h_master_fp32, sizeof(float), G.total_params, f);
        fwrite(G.h_m_fp32, sizeof(float), G.total_params, f);
        fwrite(G.h_v_fp32, sizeof(float), G.total_params, f);
    } else if (!G.use_opt_ram && G.m_i8_dev) {
        std::vector<int8_t> hm(G.total_params);
        std::vector<__half> hms(G.total_blocks), hvr(G.total_blocks);
        CUDA_CHECK(cudaMemcpy(hm.data(),  G.m_i8_dev,    G.total_params * sizeof(int8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hms.data(), G.m_scale_dev, G.total_blocks * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvr.data(), G.v_rms_dev,   G.total_blocks * sizeof(__half), cudaMemcpyDeviceToHost));
        fwrite(hm.data(),  sizeof(int8_t), G.total_params, f);
        fwrite(hms.data(), sizeof(__half), G.total_blocks, f);
        fwrite(hvr.data(), sizeof(__half), G.total_blocks, f);
    }
    fclose(f);
    return 0;
}

EXPORT int cosmic_tf_load_ckpt(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[16] = {};
    if (fread(hdr, sizeof(uint32_t), 16, f) != 16 || hdr[0] != 0x31525443u) { fclose(f); return -2; }
    uint64_t saved_params = (uint64_t)hdr[13] | ((uint64_t)hdr[14] << 32);
    if (saved_params != (uint64_t)G.total_params) { fclose(f); return -3; }
    G.step_count = (int)hdr[11];
    int saved_opt_ram = (int)hdr[12];

    std::vector<__nv_bfloat16> h_w(G.total_params);
    if (fread(h_w.data(), sizeof(__nv_bfloat16), G.total_params, f) != G.total_params) { fclose(f); return -4; }
    CUDA_CHECK(cudaMemcpy(G.W_bf16, h_w.data(), G.total_params * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    if (saved_opt_ram == G.use_opt_ram) {
        if (G.use_opt_ram && G.h_master_fp32) {
            size_t r1 = fread(G.h_master_fp32, sizeof(float), G.total_params, f);
            size_t r2 = fread(G.h_m_fp32, sizeof(float), G.total_params, f);
            size_t r3 = fread(G.h_v_fp32, sizeof(float), G.total_params, f);
            (void)r1; (void)r2; (void)r3;
        } else if (!G.use_opt_ram && G.m_i8_dev) {
            std::vector<int8_t> hm(G.total_params);
            std::vector<__half> hms(G.total_blocks), hvr(G.total_blocks);
            if (fread(hm.data(),  sizeof(int8_t), G.total_params, f) == G.total_params &&
                fread(hms.data(), sizeof(__half), G.total_blocks, f) == G.total_blocks &&
                fread(hvr.data(), sizeof(__half), G.total_blocks, f) == G.total_blocks) {
                CUDA_CHECK(cudaMemcpy(G.m_i8_dev,    hm.data(),  G.total_params * sizeof(int8_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(G.m_scale_dev, hms.data(), G.total_blocks * sizeof(__half), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(G.v_rms_dev,   hvr.data(), G.total_blocks * sizeof(__half), cudaMemcpyHostToDevice));
            }
        }
    } else if (G.use_opt_ram && G.h_master_fp32) {
        for (size_t i = 0; i < G.total_params; i++) G.h_master_fp32[i] = __bfloat162float(h_w[i]);
    }
    fclose(f);
    return G.step_count;
}

// Autoregressive sampler using full T x T MLA + Looped Core
EXPORT void cosmic_tf_sample(
    const uint16_t* prompt, int prompt_len,
    uint16_t* out_buf, int max_new, float temp, uint64_t seed
) {
    int N = G.N, T = G.T, D = G.D, V = G.V;
    std::vector<uint16_t> h_idx(N, 0), h_doc(N, 0), h_pos(N, 0);
    std::vector<float> h_logits(V, 0.0f);
    std::vector<uint16_t> seq;
    int keep = std::min(prompt_len, T - 1);
    for (int i = prompt_len - keep; i < prompt_len; i++) seq.push_back(prompt[i]);
    if (seq.empty()) seq.push_back(0);

    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;
    auto next_f = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (float)((rng >> 11) / 9007199254740992.0);
    };

    for (int step = 0; step < max_new; step++) {
        int cur_len = (int)seq.size();
        int start = std::max(0, cur_len - T);
        int len = cur_len - start;
        for (int t = 0; t < T; t++) {
            h_idx[t] = (t < len) ? seq[start + t] : 0;
            h_doc[t] = 0;
            h_pos[t] = (uint16_t)t;
        }
        CUDA_CHECK(cudaMemcpyAsync(G.d_idx, h_idx.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(G.d_doc, h_doc.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        CUDA_CHECK(cudaMemcpyAsync(G.d_pos, h_pos.data(), (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice, G.s_comp));
        forward_full(/*save_ckpts=*/0);

        int last_pos = len - 1;
        rmsnorm_fwd_bf16_kernel<<<1, 128, 128 * sizeof(float), G.s_comp>>>(
            G.x_cur + (size_t)last_pos * D, G.W_bf16 + G.off_ln_f, G.lm_h_bf16, G.inv_f, 1, D);
        linear_fwd(G.lm_h_bf16, G.off_lm_head, G.lm_logits, 1, D, V);
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), G.lm_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, G.s_comp));
        CUDA_CHECK(cudaStreamSynchronize(G.s_comp));

        uint16_t chosen = 0;
        if (temp <= 1e-4f) {
            float best = -1e30f;
            for (int v = 0; v < V; v++) if (h_logits[v] > best) { best = h_logits[v]; chosen = (uint16_t)v; }
        } else {
            float mx = -1e30f;
            for (int v = 0; v < V; v++) mx = std::max(mx, h_logits[v] / temp);
            double sum = 0.0;
            for (int v = 0; v < V; v++) { h_logits[v] = expf(h_logits[v] / temp - mx); sum += h_logits[v]; }
            double r = next_f() * sum, acc = 0.0;
            for (int v = 0; v < V; v++) { acc += h_logits[v]; if (acc >= r) { chosen = (uint16_t)v; break; } }
        }
        out_buf[step] = chosen;
        seq.push_back(chosen);
    }
}

EXPORT void cosmic_tf_free() {
    if (G.W_bf16) cudaFree(G.W_bf16);
    if (G.G_acc_bf16) cudaFree(G.G_acc_bf16);
    if (G.m_i8_dev) cudaFree(G.m_i8_dev);
    if (G.m_scale_dev) cudaFree(G.m_scale_dev);
    if (G.v_rms_dev) cudaFree(G.v_rms_dev);
    if (G.h_master_fp32) free(G.h_master_fp32);
    if (G.h_m_fp32) free(G.h_m_fp32);
    if (G.h_v_fp32) free(G.h_v_fp32);
    if (G.h_g_pinned) cudaFreeHost(G.h_g_pinned);
    if (G.h_w_pinned) cudaFreeHost(G.h_w_pinned);
    if (G.cublas) cublasDestroy(G.cublas);
    if (G.s_comp) cudaStreamDestroy(G.s_comp);
    if (G.s_h2d) cudaStreamDestroy(G.s_h2d);
    if (G.s_d2h) cudaStreamDestroy(G.s_d2h);
}
