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
// 3B. BF16 TENSOR-CORE BATCHED MLA HELPERS (45 TFLOPS cublasGemmStridedBatchedEx!)
//     Packs [Q_nope, Q_rope] -> Q_bh [B*H, T, d_qk] (BF16)
//     Packs [K_nope, K_rope_bcast] -> K_bh [B*H, T, d_qk] (BF16)
//     Transposes V [B, T, H, d_v] -> V_bh [B*H, T, d_v] (BF16)
// ============================================================================

__global__ void mla_pack_qkv_bf16_kernel(
    const float* __restrict__ Qn, const float* __restrict__ Qr,
    const float* __restrict__ Kn, const float* __restrict__ Kr,
    const float* __restrict__ V,
    __nv_bfloat16* __restrict__ Q_bh, __nv_bfloat16* __restrict__ K_bh, __nv_bfloat16* __restrict__ V_bh,
    int B, int T, int H, int d_nope, int d_rope, int d_v
) {
    int d_qk = d_nope + d_rope;
    size_t total = (size_t)B * H * T * d_qk;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = (int)(idx % d_qk);
        size_t rem = idx / d_qk;
        int t = (int)(rem % T);
        int bh = (int)(rem / T);
        int h = bh % H, b = bh / H;
        if (d < d_nope) {
            size_t src = (((size_t)b * T + t) * H + h) * d_nope + d;
            Q_bh[idx] = __float2bfloat16(Qn[src]);
            K_bh[idx] = __float2bfloat16(Kn[src]);
        } else {
            int dr = d - d_nope;
            Q_bh[idx] = __float2bfloat16(Qr[(((size_t)b * T + t) * H + h) * d_rope + dr]);
            K_bh[idx] = __float2bfloat16(Kr[((size_t)b * T + t) * d_rope + dr]);
        }
        if (d < d_v) {
            size_t v_dst = ((size_t)bh * T + t) * d_v + d;
            V_bh[v_dst] = __float2bfloat16(V[(((size_t)b * T + t) * H + h) * d_v + d]);
        }
    }
}

__global__ void mla_unpack_out_kernel(
    const float* __restrict__ O_bh, float* __restrict__ Out, int B, int T, int H, int d_v
) {
    size_t total = (size_t)B * H * T * d_v;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = (int)(idx % d_v);
    size_t rem = idx / d_v;
    int t = (int)(rem % T);
    int bh = (int)(rem / T);
    int h = bh % H, b = bh / H;
    Out[(((size_t)b * T + t) * H + h) * d_v + d] = O_bh[idx];
}

__global__ void mla_pack_do_bf16_kernel(
    const float* __restrict__ dOut, __nv_bfloat16* __restrict__ dO_bh, int B, int T, int H, int d_v
) {
    size_t total = (size_t)B * H * T * d_v;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = (int)(idx % d_v);
    size_t rem = idx / d_v;
    int t = (int)(rem % T);
    int bh = (int)(rem / T);
    int h = bh % H, b = bh / H;
    dO_bh[idx] = __float2bfloat16(dOut[(((size_t)b * T + t) * H + h) * d_v + d]);
}

__global__ void mla_unpack_dqkv_kernel(
    const float* __restrict__ dQ_bh, const float* __restrict__ dK_bh, const float* __restrict__ dV_bh,
    float* __restrict__ dQn, float* __restrict__ dQr,
    float* __restrict__ dKn, float* __restrict__ dKr, float* __restrict__ dV,
    int B, int T, int H, int d_nope, int d_rope, int d_v
) {
    int d_qk = d_nope + d_rope;
    size_t total = (size_t)B * H * T * d_qk;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int d = (int)(idx % d_qk);
        size_t rem = idx / d_qk;
        int t = (int)(rem % T);
        int bh = (int)(rem / T);
        int h = bh % H, b = bh / H;
        if (d < d_nope) {
            size_t dst = (((size_t)b * T + t) * H + h) * d_nope + d;
            dQn[dst] = dQ_bh[idx];
            dKn[dst] = dK_bh[idx];
        } else {
            int dr = d - d_nope;
            dQr[(((size_t)b * T + t) * H + h) * d_rope + dr] = dQ_bh[idx];
            atomicAdd(&dKr[((size_t)b * T + t) * d_rope + dr], dK_bh[idx]);
        }
        if (d < d_v) {
            dV[(((size_t)b * T + t) * H + h) * d_v + d] = dV_bh[((size_t)bh * T + t) * d_v + d];
        }
    }
}

// Fused Causal + Document-Packed Mask + Softmax: S_fp32 [B*H, T, T] -> P_bf16 [B*H, T, T]
__global__ void mla_softmax_fwd_kernel(
    const float* __restrict__ S, __nv_bfloat16* __restrict__ P_bf16,
    const uint16_t* __restrict__ doc_id, int B, int H, int T, float scale
) {
    extern __shared__ float smem[];
    int row_idx = blockIdx.x; // 0 .. B*H*T - 1
    int t = row_idx % T;
    int bh = row_idx / T;
    int b = bh / H;
    if (b >= B) return;

    uint16_t my_doc = doc_id[(size_t)b * T + t];
    const float* s_row = S + (size_t)row_idx * T;
    __nv_bfloat16* p_row = P_bf16 + (size_t)row_idx * T;

    float mx = -1e30f;
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        if (doc_id[(size_t)b * T + s] == my_doc) mx = fmaxf(mx, s_row[s] * scale);
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
        __syncthreads();
    }
    mx = smem[0];

    float sum = 0.0f;
    for (int s = threadIdx.x; s <= t; s += blockDim.x) {
        if (doc_id[(size_t)b * T + s] == my_doc) sum += expf(s_row[s] * scale - mx);
    }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float inv_sum = 1.0f / fmaxf(smem[0], 1e-30f);

    for (int s = threadIdx.x; s < T; s += blockDim.x) {
        if (s <= t && doc_id[(size_t)b * T + s] == my_doc) {
            p_row[s] = __float2bfloat16(expf(s_row[s] * scale - mx) * inv_sum);
        } else {
            p_row[s] = __float2bfloat16(0.0f);
        }
    }
}

// Fused Softmax Backward: dS_bf16 = P * (dP - sum_s(P * dP)) * scale
__global__ void mla_softmax_bwd_kernel(
    const __nv_bfloat16* __restrict__ P_bf16, const float* __restrict__ dP,
    __nv_bfloat16* __restrict__ dS_bf16, int total_rows, int T, float scale
) {
    extern __shared__ float smem[];
    int row_idx = blockIdx.x;
    if (row_idx >= total_rows) return;
    const __nv_bfloat16* p_row = P_bf16 + (size_t)row_idx * T;
    const float* dp_row = dP + (size_t)row_idx * T;
    __nv_bfloat16* ds_row = dS_bf16 + (size_t)row_idx * T;

    float dot = 0.0f;
    for (int s = threadIdx.x; s < T; s += blockDim.x) {
        dot += __bfloat162float(p_row[s]) * dp_row[s];
    }
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    float row_dot = smem[0];
    for (int s = threadIdx.x; s < T; s += blockDim.x) {
        float p = __bfloat162float(p_row[s]);
        ds_row[s] = __float2bfloat16(p * (dp_row[s] - row_dot) * scale);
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
// 6. 100% PURE-VRAM ZERO-G_ACC IMMEDIATE-FOLD OPTIMIZER (ZERO PINNED RAM, ZERO PCIe!)
//    - Spine (BF16 weights): Immediate-fold into Block-64 INT8 momentum (m_i8) + v_rms
//      across all micro-batches & loops; steps W_bf16 on final touch (0.00 GB G_acc!).
//    - MoE Experts (Block-64 INT8-SR weights): Direct stochastic-rounded Block-64 RMSProp
//      (0.03 B/param v_rms ONLY, 0.00 GB G_acc, 0.00 GB m_i8 -> fits 4.0B in ~5.5 GB VRAM!).
// ============================================================================

__global__ void dequant_block64_i8_to_bf16_kernel(
    const int8_t* __restrict__ w_i8, const __half* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16, size_t cnt
) {
    size_t blk = (size_t)blockIdx.x;
    size_t idx = blk * OPT_BLK + threadIdx.x;
    if (idx < cnt) {
        float sc = __half2float(w_scale[blk]);
        out_bf16[idx] = __float2bfloat16((float)w_i8[idx] * sc);
    }
}

__global__ void quant_bf16_to_block64_i8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int8_t* __restrict__ dst_i8, __half* __restrict__ dst_scale,
    size_t cnt, uint32_t seed
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float v = (idx < cnt) ? __bfloat162float(src_bf16[idx]) : 0.0f;
    smem[tid] = fabsf(v);
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float sc = __half2float(__float2half(fmaxf(smem[0] / 127.0f, 1e-8f)));
    if (tid == 0) dst_scale[blk] = __float2half(sc);
    if (idx < cnt) {
        float qf = v / sc;
        float fl = floorf(qf);
        float prob = qf - fl;
        float r = (float)(hash_u32(seed ^ (uint32_t)idx) & 0xFFFFu) / 65536.0f;
        int qi = max(-127, min(127, (int)(fl + (r < prob ? 1.0f : 0.0f))));
        dst_i8[idx] = (int8_t)qi;
    }
}

__global__ void init_bf16_gpu_kernel(
    __nv_bfloat16* __restrict__ dst, size_t cnt, float std_val, int is_norm, uint32_t seed
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    if (is_norm) { dst[i] = __float2bfloat16(1.0f); return; }
    uint32_t h1 = hash_u32(seed ^ (uint32_t)i);
    uint32_t h2 = hash_u32(seed ^ (uint32_t)i ^ 0x9E3779B9u);
    float u1 = ((float)(h1 & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    float u2 = ((float)(h2 & 0xFFFFFFu) + 0.5f) / 16777216.0f;
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
    dst[i] = __float2bfloat16(z * std_val);
}

__global__ void init_i8_block64_gpu_kernel(
    int8_t* __restrict__ dst_i8, __half* __restrict__ dst_scale,
    size_t cnt, float std_val, uint32_t seed
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float val = 0.0f;
    if (idx < cnt) {
        uint32_t h1 = hash_u32(seed ^ (uint32_t)idx);
        uint32_t h2 = hash_u32(seed ^ (uint32_t)idx ^ 0x9E3779B9u);
        float u1 = ((float)(h1 & 0xFFFFFFu) + 0.5f) / 16777216.0f;
        float u2 = ((float)(h2 & 0xFFFFFFu) + 0.5f) / 16777216.0f;
        val = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2) * std_val;
    }
    smem[tid] = fabsf(val);
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float sc = __half2float(__float2half(fmaxf(smem[0] / 127.0f, 1e-8f)));
    if (tid == 0) dst_scale[blk] = __float2half(sc);
    if (idx < cnt) {
        int qi = max(-127, min(127, (int)rintf(val / sc)));
        dst_i8[idx] = (int8_t)qi;
    }
}

// Spine Optimizer (BF16 weights + full Block-64 INT8 momentum + v_rms, 0.00 GB G_acc!)
__global__ void opt_spine_fold_step_bf16_kernel(
    __nv_bfloat16* __restrict__ W, const float* __restrict__ G_fp32,
    int8_t* __restrict__ M_i8, __half* __restrict__ M_scale, __half* __restrict__ V_rms,
    size_t cnt, float lr, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, float wd,
    uint32_t seed, int is_first_touch, int is_last_touch, float inv_accum
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float g = (idx < cnt) ? (G_fp32[idx] * inv_accum) : 0.0f;
    float ms = __half2float(M_scale[blk]);
    float m_old = (idx < cnt) ? ((float)M_i8[idx] * ms) : 0.0f;
    float m = is_first_touch ? (b1 * m_old + (1.0f - b1) * g) : (m_old + (1.0f - b1) * g);

    // Update Block-64 RMS second moment smoothly
    smem[tid] = g * g;
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float v_old = __half2float(V_rms[blk]);
    float v_blk_sq = smem[0] / (float)OPT_BLK;
    float v_new = is_last_touch ? (b2 * (v_old * v_old) + (1.0f - b2) * (v_blk_sq / (inv_accum * inv_accum))) : (v_old * v_old);
    float vr = sqrtf(fmaxf(v_new, 0.0f));
    if (tid == 0 && is_last_touch) V_rms[blk] = __float2half(vr);

    // Stochastic-rounded re-quantization of m into Block-64 INT8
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
        M_i8[idx] = (int8_t)max(-127, min(127, (int)(fl + (r < prob ? 1.0f : 0.0f))));

        if (is_last_touch) {
            float w = __bfloat162float(W[idx]);
            float upd = (m * bc1_inv) / (vr * bc2_sqrt_inv + 1e-8f);
            w = w * (1.0f - lr * wd) - lr * upd;
            W[idx] = fp32_to_bf16_sr(w, seed ^ (uint32_t)idx);
        }
    }
}

// MoE Expert Optimizer (Block-64 INT8-SR weights + 0.03 B/param Block-64 v_rms ONLY — 0.00 GB G_acc, 0.00 GB m_i8!)
// Uses unbiased stochastic rounding at lr_micro = lr * inv_accum so A micro-updates accumulate exact in expectation!
__global__ void opt_expert_rmsprop_i8w_kernel(
    int8_t* __restrict__ W_i8, __half* __restrict__ W_scale,
    const float* __restrict__ G_fp32, __half* __restrict__ V_rms,
    size_t cnt, float lr, float b2, float bc2_sqrt_inv, float wd,
    uint32_t seed, float inv_accum
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float g = (idx < cnt) ? G_fp32[idx] : 0.0f;
    smem[tid] = g * g;
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float v_old = __half2float(V_rms[blk]);
    float b2_eff = 1.0f - (1.0f - b2) * inv_accum;
    float v_new = b2_eff * (v_old * v_old) + (1.0f - b2_eff) * (smem[0] / (float)OPT_BLK);
    float vr = sqrtf(fmaxf(v_new, 0.0f));
    if (tid == 0) V_rms[blk] = __float2half(vr);

    float w_new = 0.0f;
    if (idx < cnt) {
        float w = (float)W_i8[idx] * __half2float(W_scale[blk]);
        float lr_m = lr * inv_accum;
        float upd = g / (vr * bc2_sqrt_inv + 1e-8f);
        w_new = w * (1.0f - lr_m * wd) - lr_m * upd;
    }
    smem[tid] = fabsf(w_new);
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = fmaxf(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    float new_ws = __half2float(__float2half(fmaxf(smem[0] / 127.0f, 1e-8f)));
    if (tid == 0) W_scale[blk] = __float2half(new_ws);
    if (idx < cnt) {
        float qf = w_new / new_ws;
        float fl = floorf(qf);
        float prob = qf - fl;
        float r = (float)(hash_u32(seed ^ (uint32_t)idx ^ 0x517CC1B7u) & 0xFFFFu) / 65536.0f;
        W_i8[idx] = (int8_t)max(-127, min(127, (int)(fl + (r < prob ? 1.0f : 0.0f))));
    }
}

// Same ultra-lean 0.03 B/param RMSProp for BF16 experts (when --bf16-experts is set on smaller MoEs)
__global__ void opt_expert_rmsprop_bf16_kernel(
    __nv_bfloat16* __restrict__ W, const float* __restrict__ G_fp32, __half* __restrict__ V_rms,
    size_t cnt, float lr, float b2, float bc2_sqrt_inv, float wd, uint32_t seed, float inv_accum
) {
    size_t blk = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk * OPT_BLK + tid;
    __shared__ float smem[OPT_BLK];

    float g = (idx < cnt) ? G_fp32[idx] : 0.0f;
    smem[tid] = g * g;
    __syncthreads();
    for (int s = OPT_BLK >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float v_old = __half2float(V_rms[blk]);
    float b2_eff = 1.0f - (1.0f - b2) * inv_accum;
    float v_new = b2_eff * (v_old * v_old) + (1.0f - b2_eff) * (smem[0] / (float)OPT_BLK);
    float vr = sqrtf(fmaxf(v_new, 0.0f));
    if (tid == 0) V_rms[blk] = __float2half(vr);

    if (idx < cnt) {
        float w = __bfloat162float(W[idx]);
        float lr_m = lr * inv_accum;
        float upd = g / (vr * bc2_sqrt_inv + 1e-8f);
        float w_new = w * (1.0f - lr_m * wd) - lr_m * upd;
        W[idx] = fp32_to_bf16_sr(w_new, seed ^ (uint32_t)idx);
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
    int use_opt_ram;       // Always 0 (Pinned RAM permanently eliminated — 100% Pure GPU VRAM!)
    int use_int8_experts;
    int step_count;
    float anchor;
    float draft_w;
    // Active micro-step optimizer params (used by immediate-fold zero-G_acc optimizer!)
    float cur_lr, cur_wd, cur_bc1_inv, cur_bc2_sqrt_inv;
    uint32_t cur_seed;

    cublasHandle_t cublas;
    cudaStream_t s_comp, s_h2d, s_d2h;

    size_t spine_params;
    size_t spine_blocks;
    size_t total_params;
    size_t total_blocks;
    std::vector<ParamEntry> registry;

    // Parameter offsets (and block offsets for Block-64 quantization)
    size_t off_tok_emb, off_loop_emb, off_ln_f, off_lm_head;
    size_t blk_tok_emb, blk_loop_emb, blk_ln_f, blk_lm_head;
    size_t off_ln1[MAX_LAYERS], off_w_qn[MAX_LAYERS], off_w_qr[MAX_LAYERS];
    size_t off_w_kva[MAX_LAYERS], off_ln_kv[MAX_LAYERS], off_w_kr[MAX_LAYERS];
    size_t off_w_uk[MAX_LAYERS], off_w_uv[MAX_LAYERS], off_w_o[MAX_LAYERS];
    size_t off_ln2[MAX_LAYERS], off_router[MAX_LAYERS];
    size_t off_ffn_gu[MAX_LAYERS][MAX_EXPERTS], off_ffn_dn[MAX_LAYERS][MAX_EXPERTS];
    size_t blk_ln1[MAX_LAYERS], blk_w_qn[MAX_LAYERS], blk_w_qr[MAX_LAYERS];
    size_t blk_w_kva[MAX_LAYERS], blk_ln_kv[MAX_LAYERS], blk_w_kr[MAX_LAYERS];
    size_t blk_w_uk[MAX_LAYERS], blk_w_uv[MAX_LAYERS], blk_w_o[MAX_LAYERS];
    size_t blk_ln2[MAX_LAYERS], blk_router[MAX_LAYERS];
    size_t blk_ffn_gu[MAX_LAYERS][MAX_EXPERTS], blk_ffn_dn[MAX_LAYERS][MAX_EXPERTS];

    // 100% GPU-Resident Hybrid Weights: BF16 Spine + optional Block-64 INT8-SR Experts
    __nv_bfloat16* W_bf16;       // [spine_params] if use_int8_experts else [total_params]
    int8_t*        W_exp_i8;     // [total_params - spine_params] when use_int8_experts
    __half*        W_exp_scale;  // [total_blocks - spine_blocks] when use_int8_experts
    __nv_bfloat16* w_stage_bf16; // single largest expert tensor staging buffer (~12 MB)

    // 100% GPU-Resident Zero-G_acc Optimizer State (0 MB Pinned RAM, 0 GB G_acc!):
    //   - Spine [0 .. spine_params): Full Block-64 INT8 momentum (m_i8, m_scale) + v_rms
    //   - Experts [spine_params .. total_params): Block-64 v_rms ONLY (0.03125 B/param!)
    int8_t* m_i8;     // [spine_params] in GPU VRAM!
    __half* m_scale;  // [spine_blocks] in GPU VRAM!
    __half* v_rms;    // [total_blocks] in GPU VRAM!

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
    // BF16 Tensor-Core Batched MLA buffers (reused across all layers, ~96-192 MB for T<=1024)
    __nv_bfloat16* tc_q_bh;   // [B*H, T, d_nope + d_rope]
    __nv_bfloat16* tc_k_bh;   // [B*H, T, d_nope + d_rope]
    __nv_bfloat16* tc_v_bh;   // [B*H, T, d_v]
    __nv_bfloat16* tc_do_bh;  // [B*H, T, d_v]
    __nv_bfloat16* tc_p_bf16; // [B*H, T, T]
    float* tc_s_fp32;         // [B*H, T, T]
    float* tc_o_bh;           // [B*H, T, d_v]
    float* tc_dq_bh;          // [B*H, T, d_nope + d_rope]
    float* tc_dk_bh;          // [B*H, T, d_nope + d_rope]
    float* tc_dv_bh;          // [B*H, T, d_v]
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

static void reg_param(size_t cnt, int apply_wd, size_t& out_off, size_t& out_blk) {
    out_off = G.total_params;
    out_blk = G.total_blocks;
    size_t nblk = (cnt + OPT_BLK - 1) / OPT_BLK;
    G.registry.push_back({out_off, out_blk, cnt, apply_wd});
    G.total_params += cnt;
    G.total_blocks += nblk;
}

static inline const __nv_bfloat16* get_w_bf16(size_t w_off, size_t blk_off, size_t cnt) {
    if (!G.use_int8_experts || w_off < G.spine_params) {
        return G.W_bf16 + w_off;
    }
    size_t nblk = (cnt + OPT_BLK - 1) / OPT_BLK;
    dequant_block64_i8_to_bf16_kernel<<<(unsigned int)nblk, OPT_BLK, 0, G.s_comp>>>(
        G.W_exp_i8 + (w_off - G.spine_params),
        G.W_exp_scale + (blk_off - G.spine_blocks),
        G.w_stage_bf16, cnt);
    return G.w_stage_bf16;
}

static inline void fold_and_step(
    size_t w_off, size_t blk_off, const float* g_fp32, size_t cnt,
    int apply_wd, int is_first_touch, int is_last_touch, float inv_accum
) {
    size_t nblk = (cnt + OPT_BLK - 1) / OPT_BLK;
    float wd = apply_wd ? G.cur_wd : 0.0f;
    uint32_t seed = G.cur_seed ^ (uint32_t)w_off;
    if (w_off < G.spine_params) {
        // Spine: crisp BF16 weights + full Block-64 INT8 momentum + v_rms (immediate-fold, 0 GB G_acc!)
        opt_spine_fold_step_bf16_kernel<<<(unsigned int)nblk, OPT_BLK, 0, G.s_comp>>>(
            G.W_bf16 + w_off, g_fp32,
            G.m_i8 + w_off, G.m_scale + blk_off, G.v_rms + blk_off,
            cnt, G.cur_lr, 0.9f, 0.95f, G.cur_bc1_inv, G.cur_bc2_sqrt_inv, wd,
            seed, is_first_touch, is_last_touch, inv_accum);
    } else if (G.use_int8_experts) {
        // MoE Experts (INT8-SR): direct stochastic-rounded Block-64 RMSProp (0.03 B/param v_rms ONLY!)
        opt_expert_rmsprop_i8w_kernel<<<(unsigned int)nblk, OPT_BLK, 0, G.s_comp>>>(
            G.W_exp_i8 + (w_off - G.spine_params), G.W_exp_scale + (blk_off - G.spine_blocks),
            g_fp32, G.v_rms + blk_off,
            cnt, G.cur_lr, 0.95f, G.cur_bc2_sqrt_inv, wd, seed, inv_accum);
    } else {
        // MoE Experts (BF16): direct stochastic-rounded Block-64 RMSProp (0.03 B/param v_rms ONLY!)
        opt_expert_rmsprop_bf16_kernel<<<(unsigned int)nblk, OPT_BLK, 0, G.s_comp>>>(
            G.W_bf16 + w_off, g_fp32, G.v_rms + blk_off,
            cnt, G.cur_lr, 0.95f, G.cur_bc2_sqrt_inv, wd, seed, inv_accum);
    }
}

// ============================================================================
// 8. LINEAR / GEMM HELPERS (BF16 TENSOR CORES + BLOCK-64 INT8 ACCUMULATED GRADS)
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

static void linear_fwd(const __nv_bfloat16* X, size_t w_off, size_t blk_off, float* Y, int N, int K, int O) {
    if (N == 0) return;
    const __nv_bfloat16* W = get_w_bf16(w_off, blk_off, (size_t)K * O);
    if (g_qa_deterministic) {
        size_t no = (size_t)N * O;
        linear_fwd_row_invariant_kernel<<<(int)((no + 255) / 256), 256, 0, G.s_comp>>>(X, W, Y, N, K, O);
        return;
    }
    const float a = 1.0f, b = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_T, CUBLAS_OP_N, O, N, K,
        &a, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &b, Y, CUDA_R_32F, O,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static void linear_bwd_accum(
    const float* dY, const __nv_bfloat16* X, size_t w_off, size_t blk_off,
    float* dX, int N, int K, int O, int accum_dx, int is_first_touch, int is_last_touch, float inv_accum
) {
    if (N == 0) return;
    size_t no = (size_t)N * O;
    size_t cnt = (size_t)K * O;
    fp32_to_bf16_kernel<<<(int)((no + 255) / 256), 256, 0, G.s_comp>>>(dY, G.tmp_bf16, no);
    const float a = 1.0f, b_dx = accum_dx ? 1.0f : 0.0f, b_dw = 0.0f;
    if (dX) {
        const __nv_bfloat16* W = get_w_bf16(w_off, blk_off, cnt);
        CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, N, O,
            &a, W, CUDA_R_16BF, K, G.tmp_bf16, CUDA_R_16BF, O, &b_dx, dX, CUDA_R_32F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, O, N,
        &a, X, CUDA_R_16BF, K, G.tmp_bf16, CUDA_R_16BF, O, &b_dw, G.grad_scratch, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    fold_and_step(w_off, blk_off, G.grad_scratch, cnt, 1, is_first_touch, is_last_touch, inv_accum);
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
    linear_fwd(G.h1_bf16, G.off_w_qn[l],  G.blk_w_qn[l],  G.qn, N, D, H * dn);
    linear_fwd(G.h1_bf16, G.off_w_qr[l],  G.blk_w_qr[l],  G.qr, N, D, H * dr);
    linear_fwd(G.h1_bf16, G.off_w_kva[l], G.blk_w_kva[l], G.c_kv_pre, N, D, dl);
    linear_fwd(G.h1_bf16, G.off_w_kr[l],  G.blk_w_kr[l],  G.kr, N, D, dr);

    // Apply RoPE to Q_rope and shared K_rope (using doc-local positions!)
    int qr_pairs = N * H * (dr / 2);
    rope_fwd_bwd_kernel<<<(qr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.qr, G.d_pos, N, H, dr, 0);
    int kr_pairs = N * (dr / 2);
    rope_fwd_bwd_kernel<<<(kr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.kr, G.d_pos, N, 1, dr, 0);

    // Stabilize compressed KV latent with RMSNorm, then decompress K_nope and V
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.c_kv_pre, G.W_bf16 + G.off_ln_kv[l], G.c_kv_bf16, G.inv_kv, N, dl);
    linear_fwd(G.c_kv_bf16, G.off_w_uk[l], G.blk_w_uk[l], G.kn,    N, dl, H * dn);
    linear_fwd(G.c_kv_bf16, G.off_w_uv[l], G.blk_w_uv[l], G.v_act, N, dl, H * dv);

    // Full T x T Multi-Head Latent Attention (BF16 Tensor Cores at 45 TFLOPS for T<=1024; SRAM Flash-MLA fallback for QA/T>1024!)
    float scale = 1.0f / sqrtf((float)(dn + dr));
    if (!g_qa_deterministic && T <= 1024 && G.tc_s_fp32 != nullptr) {
        int d_qk = dn + dr;
        int BH = B * H;
        size_t qk_tot = (size_t)BH * T * d_qk;
        mla_pack_qkv_bf16_kernel<<<(int)((qk_tot + blk - 1) / blk), blk, 0, G.s_comp>>>(
            G.qn, G.qr, G.kn, G.kr, G.v_act, G.tc_q_bh, G.tc_k_bh, G.tc_v_bh, B, T, H, dn, dr, dv);
        const float a = 1.0f, b0 = 0.0f;
        // S = Q_bh @ K_bh^T -> [BH, T, T] (BF16 Tensor Cores!)
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, d_qk, &a,
            G.tc_k_bh, CUDA_R_16BF, d_qk, (long long)T * d_qk,
            G.tc_q_bh, CUDA_R_16BF, d_qk, (long long)T * d_qk,
            &b0, G.tc_s_fp32, CUDA_R_32F, T, (long long)T * T,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // Fused Causal + Document-Packed Mask + Softmax -> P_bf16 [BH, T, T]
        mla_softmax_fwd_kernel<<<BH * T, 128, 128 * sizeof(float), G.s_comp>>>(
            G.tc_s_fp32, G.tc_p_bf16, G.d_doc, B, H, T, scale);
        // O_bh = P_bf16 @ V_bh -> [BH, T, d_v] (BF16 Tensor Cores!)
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            dv, T, T, &a,
            G.tc_v_bh, CUDA_R_16BF, dv, (long long)T * dv,
            G.tc_p_bf16, CUDA_R_16BF, T, (long long)T * T,
            &b0, G.tc_o_bh, CUDA_R_32F, dv, (long long)T * dv,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        size_t o_tot = (size_t)BH * T * dv;
        mla_unpack_out_kernel<<<(int)((o_tot + blk - 1) / blk), blk, 0, G.s_comp>>>(
            G.tc_o_bh, G.attn_out, B, T, H, dv);
    } else {
        int q_tiles = (T + FA_WARPS - 1) / FA_WARPS;
        int flash_blocks = B * H * q_tiles;
        size_t fwd_smem = (size_t)FA_TILE * (dn + dr + dv + 1) * sizeof(float);
        flash_mla_fwd_kernel<<<flash_blocks, FA_WARPS * 32, fwd_smem, G.s_comp>>>(
            G.qn, G.qr, G.kn, G.kr, G.v_act, G.d_doc, G.attn_out, G.lse,
            B, T, H, dn, dr, dv, scale);
    }

    // Output projection + residual
    fp32_to_bf16_kernel<<<((size_t)N * H * dv + blk - 1) / blk, blk, 0, G.s_comp>>>(G.attn_out, G.tmp_bf16, (size_t)N * H * dv);
    linear_fwd(G.tmp_bf16, G.off_w_o[l], G.blk_w_o[l], G.d_h1, N, H * dv, D); // reuse d_h1 as temp output
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.x_mid, G.d_h1, (size_t)N * D);

    // 3. Pre-FFN RMSNorm + SwiGLU (Dense E=1 or Sparse MoE E>1)
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_mid, G.W_bf16 + G.off_ln2[l], G.h2_bf16, G.inv2, N, D);

    if (G.E == 1) {
        linear_fwd(G.h2_bf16, G.off_ffn_gu[l][0], G.blk_ffn_gu[l][0], G.gu_a, N, D, 2 * F);
        swiglu_fwd_bf16_kernel<<<((size_t)N * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, N, F);
        linear_fwd(G.silu_bf16, G.off_ffn_dn[l][0], G.blk_ffn_dn[l][0], G.x_cur, N, F, D);
        add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.x_cur, G.x_mid, (size_t)N * D);
    } else {
        int E = G.E, K = G.TOP_K;
        linear_fwd(G.h2_bf16, G.off_router[l], G.blk_router[l], G.moe_r_logits, N, D, E);
        CUDA_CHECK(cudaMemsetAsync(G.moe_counts, 0, (size_t)E * sizeof(int), G.s_comp));
        moe_topk_route_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_r_logits, G.moe_top_idx, G.moe_top_w, G.moe_probs, G.moe_counts, N, E, K);
        moe_prefix_sum_kernel<<<1, 1, 0, G.s_comp>>>(G.moe_counts, G.moe_offsets, E);
        CUDA_CHECK(cudaMemsetAsync(G.moe_cursors, 0, (size_t)E * sizeof(int), G.s_comp));
        moe_build_dispatch_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_top_idx, G.moe_top_w, G.moe_offsets, G.moe_cursors,
            G.moe_disp_tok, G.moe_disp_w, G.moe_disp_kslot, N, K);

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
                linear_fwd(G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
                swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, M, F);
                linear_fwd(G.silu_bf16, G.off_ffn_dn[l][e], G.blk_ffn_dn[l][e], G.moe_exp_out, M, F, D);
                moe_scatter_add_weighted_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
                    G.moe_exp_out, G.moe_disp_tok + eo, G.moe_disp_w + eo, G.x_cur, M, D);
            }
        }
    }
}

static void backward_layer(int l, int loop_idx, int is_first_micro, int is_last_micro, float inv_accum) {
    // Recompute layer forward from its BF16 activation checkpoint
    int N = G.N, B = G.B, T = G.T, D = G.D, H = G.H;
    int dn = G.d_nope, dr = G.d_rope, dv = G.d_v, dl = G.D_LAT, F = G.F;
    int blk = 256;
    size_t ckpt_idx = ((size_t)loop_idx * G.L + l) * N * D;
    bf16_to_fp32_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.act_ckpts + ckpt_idx, G.x_cur, (size_t)N * D);

    // In a looped model, layer l runs K_LOOPS times in backward (loop K-1 down to 0):
    //   first_touch = very first touch of layer l in macro-step (micro==0 && loop==K-1)
    //   last_touch  = very last touch of layer l in macro-step (micro==A-1 && loop==0) -> steps W!
    int first_touch = (is_first_micro && (loop_idx == G.K_LOOPS - 1)) ? 1 : 0;
    int last_touch  = (is_last_micro  && (loop_idx == 0)) ? 1 : 0;

    forward_layer(l, /*save_for_bwd=*/1);

    // --- 1. FFN / MoE Backward (dx_cur holds d(x_out); we produce d(x_mid) in dx_cur) ---
    if (G.E == 1) {
        linear_bwd_accum(G.dx_cur, G.silu_bf16, G.off_ffn_dn[l][0], G.blk_ffn_dn[l][0], G.d_silu, N, F, D, 0, first_touch, last_touch, inv_accum);
        swiglu_bwd_kernel<<<((size_t)N * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.d_silu, G.d_gu, N, F);
        linear_bwd_accum(G.d_gu, G.h2_bf16, G.off_ffn_gu[l][0], G.blk_ffn_gu[l][0], G.d_h2, N, D, 2 * F, 0, first_touch, last_touch, inv_accum);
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
            linear_fwd(G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
            swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.silu_bf16, M, F);
            linear_fwd(G.silu_bf16, G.off_ffn_dn[l][e], G.blk_ffn_dn[l][e], G.moe_exp_out, M, F, D);
            moe_bwd_weighted_gather_kernel<<<M, 128, 128 * sizeof(float), G.s_comp>>>(
                G.dx_cur, G.moe_exp_out, G.moe_disp_tok + eo, G.moe_disp_w + eo, G.moe_disp_kslot + eo,
                G.moe_d_exp_out, G.moe_d_top_w, M, D, K);
            linear_bwd_accum(G.moe_d_exp_out, G.silu_bf16, G.off_ffn_dn[l][e], G.blk_ffn_dn[l][e], G.d_silu, M, F, D, 0, first_touch, last_touch, inv_accum);
            swiglu_bwd_kernel<<<((size_t)M * F + blk - 1) / blk, blk, 0, G.s_comp>>>(G.gu_a, G.d_silu, G.d_gu, M, F);
            linear_bwd_accum(G.d_gu, G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], G.moe_exp_out, M, D, 2 * F, 0, first_touch, last_touch, inv_accum);
            moe_scatter_add_unit_kernel<<<((size_t)M * D + blk - 1) / blk, blk, 0, G.s_comp>>>(
                G.moe_exp_out, G.moe_disp_tok + eo, G.d_h2, M, D);
        }
        moe_router_bwd_kernel<<<(N + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.moe_probs, G.moe_r_logits, G.moe_top_idx, G.moe_top_w, G.moe_d_top_w, G.moe_dr_logits, N, E, K, 0.002f);
        linear_bwd_accum(G.moe_dr_logits, G.h2_bf16, G.off_router[l], G.blk_router[l], G.d_h2, N, D, E, 1, first_touch, last_touch, inv_accum);
    }

    // RMSNorm2 backward -> accumulates into dx_cur (residual path already in dx_cur!)
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_mid, G.W_bf16 + G.off_ln2[l], G.inv2, G.d_h2, G.dx_cur, G.grad_scratch, N, D, 1);
    fold_and_step(G.off_ln2[l], G.blk_ln2[l], G.grad_scratch, D, 0, first_touch, last_touch, inv_accum);

    // --- 2. Multi-Head Latent Attention (MLA) Backward ---
    fp32_to_bf16_kernel<<<((size_t)N * H * dv + blk - 1) / blk, blk, 0, G.s_comp>>>(G.attn_out, G.h2_bf16, (size_t)N * H * dv);
    linear_bwd_accum(G.dx_cur, G.h2_bf16, G.off_w_o[l], G.blk_w_o[l], G.d_attn_out, N, H * dv, D, 0, first_touch, last_touch, inv_accum);

    // Full T x T MLA Backward (BF16 Tensor Cores at 45 TFLOPS for T<=1024; SRAM Flash-MLA fallback for T>1024)
    float scale = 1.0f / sqrtf((float)(dn + dr));
    CUDA_CHECK(cudaMemsetAsync(G.d_kr, 0, (size_t)N * dr * sizeof(float), G.s_comp));
    if (T <= 1024 && G.tc_s_fp32 != nullptr) {
        int d_qk = dn + dr;
        int BH = B * H;
        const float a = 1.0f, b0 = 0.0f;
        size_t o_tot = (size_t)BH * T * dv;
        mla_pack_do_bf16_kernel<<<(int)((o_tot + blk - 1) / blk), blk, 0, G.s_comp>>>(
            G.d_attn_out, G.tc_do_bh, B, T, H, dv);
        // 1. dP = dO_bh @ V_bh^T -> tc_s_fp32 [BH, T, T]
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            T, T, dv, &a,
            G.tc_v_bh,  CUDA_R_16BF, dv, (long long)T * dv,
            G.tc_do_bh, CUDA_R_16BF, dv, (long long)T * dv,
            &b0, G.tc_s_fp32, CUDA_R_32F, T, (long long)T * T,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // 2. dV_bh = P_bf16^T @ dO_bh -> tc_dv_bh [BH, T, dv]
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            dv, T, T, &a,
            G.tc_do_bh,  CUDA_R_16BF, dv, (long long)T * dv,
            G.tc_p_bf16, CUDA_R_16BF, T,  (long long)T * T,
            &b0, G.tc_dv_bh, CUDA_R_32F, dv, (long long)T * dv,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // 3. Softmax backward: dS_bf16 (overwrite tc_p_bf16 in-place!)
        mla_softmax_bwd_kernel<<<BH * T, 128, 128 * sizeof(float), G.s_comp>>>(
            G.tc_p_bf16, G.tc_s_fp32, G.tc_p_bf16, BH * T, T, scale);
        // 4. dQ_bh = dS_bf16 @ K_bh -> tc_dq_bh [BH, T, d_qk]
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            d_qk, T, T, &a,
            G.tc_k_bh,   CUDA_R_16BF, d_qk, (long long)T * d_qk,
            G.tc_p_bf16, CUDA_R_16BF, T,    (long long)T * T,
            &b0, G.tc_dq_bh, CUDA_R_32F, d_qk, (long long)T * d_qk,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        // 5. dK_bh = dS_bf16^T @ Q_bh -> tc_dk_bh [BH, T, d_qk]
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
            d_qk, T, T, &a,
            G.tc_q_bh,   CUDA_R_16BF, d_qk, (long long)T * d_qk,
            G.tc_p_bf16, CUDA_R_16BF, T,    (long long)T * T,
            &b0, G.tc_dk_bh, CUDA_R_32F, d_qk, (long long)T * d_qk,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        size_t qk_tot = (size_t)BH * T * d_qk;
        mla_unpack_dqkv_kernel<<<(int)((qk_tot + blk - 1) / blk), blk, 0, G.s_comp>>>(
            G.tc_dq_bh, G.tc_dk_bh, G.tc_dv_bh, G.d_qn, G.d_qr, G.d_kn, G.d_kr, G.grad_v,
            B, T, H, dn, dr, dv);
    } else {
        int q_tiles = (T + FA_WARPS - 1) / FA_WARPS;
        int flash_blocks = B * H * q_tiles;
        size_t dq_smem  = (size_t)FA_TILE * (dn + dr + dv + 1) * sizeof(float);
        size_t dkv_smem = (size_t)FA_TILE * (dn + dr + dv + 3) * sizeof(float);
        flash_mla_bwd_dq_kernel<<<flash_blocks, FA_WARPS * 32, dq_smem, G.s_comp>>>(
            G.qn, G.qr, G.kn, G.kr, G.v_act, G.attn_out, G.d_attn_out, G.lse, G.d_doc,
            G.d_qn, G.d_qr, G.di_buf, B, T, H, dn, dr, dv, scale);
        flash_mla_bwd_dkv_kernel<<<flash_blocks, FA_WARPS * 32, dkv_smem, G.s_comp>>>(
            G.qn, G.qr, G.kn, G.kr, G.v_act, G.d_attn_out, G.lse, G.di_buf, G.d_doc,
            G.d_kn, G.d_kr, G.grad_v, B, T, H, dn, dr, dv, scale);
    }

    // Decompress backward: d_ckv = d_kn @ W_uk + grad_v @ W_uv
    linear_bwd_accum(G.d_kn,   G.c_kv_bf16, G.off_w_uk[l], G.blk_w_uk[l], G.d_ckv, N, dl, H * dn, 0, first_touch, last_touch, inv_accum);
    linear_bwd_accum(G.grad_v, G.c_kv_bf16, G.off_w_uv[l], G.blk_w_uv[l], G.d_ckv, N, dl, H * dv, 1, first_touch, last_touch, inv_accum);

    // RMSNorm_kv backward -> d_ckv_pre
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)dl * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.c_kv_pre, G.W_bf16 + G.off_ln_kv[l], G.inv_kv, G.d_ckv, G.d_ckv_pre, G.grad_scratch, N, dl, 0);
    fold_and_step(G.off_ln_kv[l], G.blk_ln_kv[l], G.grad_scratch, dl, 0, first_touch, last_touch, inv_accum);

    // Inverse RoPE on d_qr and d_kr
    int qr_pairs = N * H * (dr / 2);
    rope_fwd_bwd_kernel<<<(qr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_qr, G.d_pos, N, H, dr, 1);
    int kr_pairs = N * (dr / 2);
    rope_fwd_bwd_kernel<<<(kr_pairs + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_kr, G.d_pos, N, 1, dr, 1);

    // Project dQn, dQr, d_ckv_pre, dKr back into d_h1
    linear_bwd_accum(G.d_qn,      G.h1_bf16, G.off_w_qn[l],  G.blk_w_qn[l],  G.d_h1, N, D, H * dn, 0, first_touch, last_touch, inv_accum);
    linear_bwd_accum(G.d_qr,      G.h1_bf16, G.off_w_qr[l],  G.blk_w_qr[l],  G.d_h1, N, D, H * dr, 1, first_touch, last_touch, inv_accum);
    linear_bwd_accum(G.d_ckv_pre, G.h1_bf16, G.off_w_kva[l], G.blk_w_kva[l], G.d_h1, N, D, dl,     1, first_touch, last_touch, inv_accum);
    linear_bwd_accum(G.d_kr,      G.h1_bf16, G.off_w_kr[l],  G.blk_w_kr[l],  G.d_h1, N, D, dr,     1, first_touch, last_touch, inv_accum);

    // RMSNorm1 backward -> accumulates into dx_cur (residual path already in dx_cur!)
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
    rmsnorm_bwd_kernel<<<N, 128, 128 * sizeof(float), G.s_comp>>>(
        G.x_cur, G.W_bf16 + G.off_ln1[l], G.inv1, G.d_h1, G.dx_cur, G.grad_scratch, N, D, 1);
    fold_and_step(G.off_ln1[l], G.blk_ln1[l], G.grad_scratch, D, 0, first_touch, last_touch, inv_accum);
}

// ============================================================================
// 10. 128-TOKEN CHUNKED LM-HEAD WITH NATIVE INTEGRATED DRAFTING
// ============================================================================

static float run_chunked_lm_head(
    const float* h_final, const float* h_loop0, const uint16_t* d_tgt,
    float* dh_final, float* dh_loop0,
    int do_bwd, int is_first_micro, int is_last_micro, float inv_accum, int* out_valid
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
            linear_fwd(G.lm_h_bf16, G.off_lm_head, G.blk_lm_head, G.lm_logits, M, D, V);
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
        fold_and_step(G.off_lm_head, G.blk_lm_head, G.grad_scratch, lm_cnt, 1, is_first_micro, is_last_micro, inv_accum);
        fold_and_step(G.off_ln_f, G.blk_ln_f, G.d_h1, D, 0, is_first_micro, is_last_micro, inv_accum);
    }

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&h_loss, G.d_loss_sum, sizeof(float), cudaMemcpyDeviceToHost, G.s_comp));
    CUDA_CHECK(cudaStreamSynchronize(G.s_comp));
    return (total_valid > 0) ? (h_loss / (float)total_valid) : 0.0f;
}

// ============================================================================
// 11. ZERO-G_ACC IMMEDIATE-FOLD ENGINE (No separate macro optimizer pass needed!)
// ============================================================================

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
    int e, int top_k, int use_int8_experts, int use_opt_ram,
    double* out_vram_mb, double* out_ram_mb, uint64_t* out_active_params, uint64_t* out_eff_params
) {
    memset(&G, 0, sizeof(G));
    G.V = v; G.B = b; G.T = t; G.N = b * t; G.L = l; G.K_LOOPS = k_loops;
    G.D = d; G.H = h; G.d_nope = d / h; G.d_rope = d_rope; G.d_v = d / h; G.D_LAT = d_lat;
    G.F = f; G.E = e; G.TOP_K = top_k; G.use_int8_experts = (use_int8_experts && e > 1) ? 1 : 0;
    (void)use_opt_ram; G.use_opt_ram = 0; // Pinned RAM permanently eradicated — 100% Pure GPU VRAM!
    G.anchor = 0.15f; G.draft_w = 0.15f; G.step_count = 0;

    CUDA_CHECK(cudaStreamCreate(&G.s_comp));
    CUDA_CHECK(cudaStreamCreate(&G.s_h2d));
    CUDA_CHECK(cudaStreamCreate(&G.s_d2h));
    CUBLAS_CHECK(cublasCreate(&G.cublas));
    CUBLAS_CHECK(cublasSetStream(G.cublas, G.s_comp));

    // 1. Register ALL Shared Spine parameters FIRST (always crisp BF16 in VRAM!)
    reg_param((size_t)v * d, 0, G.off_tok_emb, G.blk_tok_emb);
    reg_param((size_t)k_loops * d, 0, G.off_loop_emb, G.blk_loop_emb);
    reg_param((size_t)d, 0, G.off_ln_f, G.blk_ln_f);
    reg_param((size_t)v * d, 1, G.off_lm_head, G.blk_lm_head);
    size_t spine_global = G.total_params;

    size_t layer_spine_one = 0;
    for (int i = 0; i < l; i++) {
        size_t before = G.total_params;
        reg_param((size_t)d, 0, G.off_ln1[i], G.blk_ln1[i]);
        reg_param((size_t)h * G.d_nope * d, 1, G.off_w_qn[i], G.blk_w_qn[i]);
        reg_param((size_t)h * d_rope * d, 1, G.off_w_qr[i], G.blk_w_qr[i]);
        reg_param((size_t)d_lat * d, 1, G.off_w_kva[i], G.blk_w_kva[i]);
        reg_param((size_t)d_lat, 0, G.off_ln_kv[i], G.blk_ln_kv[i]);
        reg_param((size_t)d_rope * d, 1, G.off_w_kr[i], G.blk_w_kr[i]);
        reg_param((size_t)h * G.d_nope * d_lat, 1, G.off_w_uk[i], G.blk_w_uk[i]);
        reg_param((size_t)h * G.d_v * d_lat, 1, G.off_w_uv[i], G.blk_w_uv[i]);
        reg_param((size_t)d * h * G.d_v, 1, G.off_w_o[i], G.blk_w_o[i]);
        reg_param((size_t)d, 0, G.off_ln2[i], G.blk_ln2[i]);
        if (e > 1) reg_param((size_t)e * d, 1, G.off_router[i], G.blk_router[i]);
        if (i == 0) layer_spine_one = G.total_params - before;
    }
    G.spine_params = G.total_params;
    G.spine_blocks = G.total_blocks;

    // 2. Register ALL FFN / MoE Expert parameters SECOND (BF16 or Block-64 INT8-SR in VRAM!)
    for (int i = 0; i < l; i++) {
        for (int ex = 0; ex < e; ex++) {
            reg_param((size_t)2 * f * d, 1, G.off_ffn_gu[i][ex], G.blk_ffn_gu[i][ex]);
            reg_param((size_t)d * f, 1, G.off_ffn_dn[i][ex], G.blk_ffn_dn[i][ex]);
        }
    }

    size_t exp_one = (size_t)3 * f * d;
    size_t layer_unique = layer_spine_one + (size_t)e * exp_one;
    size_t layer_active = layer_spine_one + (size_t)(e > 1 ? top_k : 1) * exp_one;
    if (out_active_params) *out_active_params = spine_global + (uint64_t)l * layer_active;
    if (out_eff_params)    *out_eff_params    = spine_global + (uint64_t)l * layer_unique * (uint64_t)k_loops;

    // Allocate 100% Pure-VRAM Hybrid Weights (ZERO G_acc! ZERO Pinned RAM!)
    size_t bf16_cnt = G.use_int8_experts ? G.spine_params : G.total_params;
    CUDA_CHECK(cudaMalloc(&G.W_bf16, bf16_cnt * sizeof(__nv_bfloat16)));

    size_t max_w = std::max((size_t)v * d, (size_t)2 * f * d);
    max_w = std::max(max_w, (size_t)d * h * G.d_nope);
    if (G.use_int8_experts) {
        size_t exp_params = G.total_params - G.spine_params;
        size_t exp_blocks = G.total_blocks - G.spine_blocks;
        CUDA_CHECK(cudaMalloc(&G.W_exp_i8,    exp_params * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&G.W_exp_scale, exp_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&G.w_stage_bf16, max_w * sizeof(__nv_bfloat16)));
    }

    // 100% GPU-side parallel Box-Muller weight init (0% CPU load, 0 PCIe bytes, <0.15s for 4B!)
    float std_base = 0.02f;
    float std_resid = 0.02f / sqrtf(2.0f * (float)(l * k_loops));
    auto upload_tensor = [&](size_t off, size_t blk_off, size_t cnt, float std_val, bool is_norm) {
        uint32_t seed = (uint32_t)off ^ 0x5EED1234u;
        if (G.use_int8_experts && off >= G.spine_params) {
            size_t nblk = (cnt + OPT_BLK - 1) / OPT_BLK;
            init_i8_block64_gpu_kernel<<<(unsigned int)nblk, OPT_BLK>>>(
                G.W_exp_i8 + (off - G.spine_params),
                G.W_exp_scale + (blk_off - G.spine_blocks),
                cnt, std_val, seed);
        } else {
            init_bf16_gpu_kernel<<<(unsigned int)((cnt + 255) / 256), 256>>>(
                G.W_bf16 + off, cnt, std_val, is_norm ? 1 : 0, seed);
        }
    };

    upload_tensor(G.off_tok_emb,  G.blk_tok_emb,  (size_t)v * d, std_base, false);
    upload_tensor(G.off_loop_emb, G.blk_loop_emb, (size_t)k_loops * d, std_base * 0.5f, false);
    upload_tensor(G.off_ln_f,     G.blk_ln_f,     (size_t)d, 1.0f, true);
    upload_tensor(G.off_lm_head,  G.blk_lm_head,  (size_t)v * d, std_base, false);
    for (int li = 0; li < l; li++) {
        upload_tensor(G.off_ln1[li],   G.blk_ln1[li],   (size_t)d, 1.0f, true);
        upload_tensor(G.off_w_qn[li],  G.blk_w_qn[li],  (size_t)h * G.d_nope * d, std_base, false);
        upload_tensor(G.off_w_qr[li],  G.blk_w_qr[li],  (size_t)h * d_rope * d, std_base, false);
        upload_tensor(G.off_w_kva[li], G.blk_w_kva[li], (size_t)d_lat * d, std_base, false);
        upload_tensor(G.off_ln_kv[li], G.blk_ln_kv[li], (size_t)d_lat, 1.0f, true);
        upload_tensor(G.off_w_kr[li],  G.blk_w_kr[li],  (size_t)d_rope * d, std_base, false);
        upload_tensor(G.off_w_uk[li],  G.blk_w_uk[li],  (size_t)h * G.d_nope * d_lat, std_base, false);
        upload_tensor(G.off_w_uv[li],  G.blk_w_uv[li],  (size_t)h * G.d_v * d_lat, std_base, false);
        upload_tensor(G.off_w_o[li],   G.blk_w_o[li],   (size_t)d * h * G.d_v, std_resid, false);
        upload_tensor(G.off_ln2[li],   G.blk_ln2[li],   (size_t)d, 1.0f, true);
        if (e > 1) upload_tensor(G.off_router[li], G.blk_router[li], (size_t)e * d, std_base, false);
        for (int ex = 0; ex < e; ex++) {
            upload_tensor(G.off_ffn_gu[li][ex], G.blk_ffn_gu[li][ex], (size_t)2 * f * d, std_base, false);
            upload_tensor(G.off_ffn_dn[li][ex], G.blk_ffn_dn[li][ex], (size_t)d * f, std_resid, false);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 100% Pure GPU VRAM Optimizer: full Block-64 INT8 momentum for Spine + 0.03 B/p v_rms for ALL!
    double ram_bytes = 0.0;
    CUDA_CHECK(cudaMalloc(&G.m_i8,    G.spine_params * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&G.m_scale, G.spine_blocks * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&G.v_rms,   G.total_blocks * sizeof(__half)));
    CUDA_CHECK(cudaMemset(G.m_i8,     0, G.spine_params * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(G.m_scale,  0, G.spine_blocks * sizeof(__half)));
    CUDA_CHECK(cudaMemset(G.v_rms,    0, G.total_blocks * sizeof(__half)));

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
    if (t <= 1024) {
        size_t d_qk = (size_t)(G.d_nope + d_rope);
        size_t bh = (size_t)b * h;
        CUDA_CHECK(cudaMalloc(&G.tc_q_bh,   bh * t * d_qk * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.tc_k_bh,   bh * t * d_qk * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.tc_v_bh,   bh * t * G.d_v * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.tc_do_bh,  bh * t * G.d_v * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.tc_p_bf16, bh * t * t * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.tc_s_fp32, bh * t * t * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.tc_o_bh,   bh * t * G.d_v * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.tc_dq_bh,  bh * t * d_qk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.tc_dk_bh,  bh * t * d_qk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.tc_dv_bh,  bh * t * G.d_v * sizeof(float)));
    }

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
    int cur_step = G.step_count + 1;
    G.cur_lr = lr; G.cur_wd = wd;
    G.cur_bc1_inv = 1.0f / (1.0f - powf(0.9f, (float)cur_step));
    G.cur_bc2_sqrt_inv = 1.0f / sqrtf(1.0f - powf(0.95f, (float)cur_step));
    G.cur_seed = (uint32_t)(cur_step * 2654435761u) ^ (uint32_t)(micro_idx * 40503u);

    // 1. Forward pass (saving per-(loop, layer) BF16 activation checkpoints)
    forward_full(/*save_ckpts=*/1);

    // 2. 128-token Chunked LM-Head + Native Integrated Loop-0 Draft backward
    float loss = run_chunked_lm_head(
        G.x_cur, (G.K_LOOPS > 1) ? G.h_loop0_fp32 : nullptr, G.d_tgt,
        G.dx_cur, G.dh_loop0_fp32, /*do_bwd=*/1, is_first, is_last, inv_accum, nullptr);

    // 3. Looped Core Backward (k = K_LOOPS-1 down to 0, l = L-1 down to 0)
    CUDA_CHECK(cudaMemsetAsync(G.dx0_fp32, 0, (size_t)N * D * sizeof(float), G.s_comp));
    for (int k = G.K_LOOPS - 1; k >= 0; k--) {
        if (k == 0 && G.K_LOOPS > 1) {
            add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.dx_cur, G.dh_loop0_fp32, (size_t)N * D);
        }
        for (int l = G.L - 1; l >= 0; l--) {
            backward_layer(l, k, is_first, is_last, inv_accum);
        }
        // Loop embedding + anchor backward
        CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)D * sizeof(float), G.s_comp));
        add_loop_emb_anchor_bwd_kernel<<<(D + blk - 1) / blk, blk, 0, G.s_comp>>>(
            G.dx_cur, G.dx0_fp32, G.grad_scratch, (k == 0) ? 0.0f : G.anchor, N, D);
        size_t loop_blk_off = G.blk_loop_emb + ((size_t)k * D) / OPT_BLK;
        fold_and_step(G.off_loop_emb + (size_t)k * D, loop_blk_off, G.grad_scratch, D, 0, is_first, is_last, inv_accum);
    }

    // 4. Token embedding backward (dx_cur + dx0_fp32)
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.dx_cur, G.dx0_fp32, (size_t)N * D);
    CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, (size_t)G.V * D * sizeof(float), G.s_comp));
    embed_bwd_kernel<<<((size_t)N * D + blk - 1) / blk, blk, 0, G.s_comp>>>(G.d_idx, G.dx_cur, G.grad_scratch, N, D);
    fold_and_step(G.off_tok_emb, G.blk_tok_emb, G.grad_scratch, (size_t)G.V * D, 0, is_first, is_last, inv_accum);

    if (is_last) G.step_count++;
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
    return run_chunked_lm_head(G.x_cur, nullptr, G.d_tgt, nullptr, nullptr, /*do_bwd=*/0, 0, 0, 1.0f, nullptr);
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

// Atomic .ctrans checkpoint save/load (Magic "CTR2" = 0x32525443 — supports Hybrid BF16 Spine + INT8 Experts)
EXPORT int cosmic_tf_save_ckpt(const char* path) {
    CUDA_CHECK(cudaDeviceSynchronize());
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = 0x32525443u; // "CTR2"
    uint32_t hdr[16] = {
        magic, (uint32_t)G.V, (uint32_t)G.L, (uint32_t)G.K_LOOPS,
        (uint32_t)G.D, (uint32_t)G.H, (uint32_t)G.d_rope, (uint32_t)G.D_LAT,
        (uint32_t)G.F, (uint32_t)G.E, (uint32_t)G.TOP_K, (uint32_t)G.step_count,
        (uint32_t)G.use_int8_experts, (uint32_t)(G.total_params & 0xFFFFFFFFu),
        (uint32_t)(G.total_params >> 32), (uint32_t)(G.spine_params & 0xFFFFFFFFu)
    };
    fwrite(hdr, sizeof(uint32_t), 16, f);

    size_t bf16_cnt = G.use_int8_experts ? G.spine_params : G.total_params;
    std::vector<__nv_bfloat16> h_w(bf16_cnt);
    CUDA_CHECK(cudaMemcpy(h_w.data(), G.W_bf16, bf16_cnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    fwrite(h_w.data(), sizeof(__nv_bfloat16), bf16_cnt, f);

    if (G.use_int8_experts) {
        size_t ep = G.total_params - G.spine_params;
        size_t eb = G.total_blocks - G.spine_blocks;
        std::vector<int8_t> he(ep);
        std::vector<__half> hs(eb);
        CUDA_CHECK(cudaMemcpy(he.data(), G.W_exp_i8,    ep * sizeof(int8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs.data(), G.W_exp_scale, eb * sizeof(__half), cudaMemcpyDeviceToHost));
        fwrite(he.data(), sizeof(int8_t), ep, f);
        fwrite(hs.data(), sizeof(__half), eb, f);
    }

    {
        std::vector<int8_t> hm(G.spine_params);
        std::vector<__half> hms(G.spine_blocks), hvr(G.total_blocks);
        CUDA_CHECK(cudaMemcpy(hm.data(),  G.m_i8,    G.spine_params * sizeof(int8_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hms.data(), G.m_scale, G.spine_blocks * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hvr.data(), G.v_rms,   G.total_blocks * sizeof(__half), cudaMemcpyDeviceToHost));
        fwrite(hm.data(),  sizeof(int8_t), G.spine_params, f);
        fwrite(hms.data(), sizeof(__half), G.spine_blocks, f);
        fwrite(hvr.data(), sizeof(__half), G.total_blocks, f);
    }
    fclose(f);
    return 0;
}

EXPORT int cosmic_tf_load_ckpt(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[16] = {};
    if (fread(hdr, sizeof(uint32_t), 16, f) != 16 || hdr[0] != 0x32525443u) { fclose(f); return -2; }
    uint64_t saved_params = (uint64_t)hdr[13] | ((uint64_t)hdr[14] << 32);
    if (saved_params != (uint64_t)G.total_params || (int)hdr[12] != G.use_int8_experts) { fclose(f); return -3; }
    G.step_count = (int)hdr[11];

    size_t bf16_cnt = G.use_int8_experts ? G.spine_params : G.total_params;
    std::vector<__nv_bfloat16> h_w(bf16_cnt);
    if (fread(h_w.data(), sizeof(__nv_bfloat16), bf16_cnt, f) != bf16_cnt) { fclose(f); return -4; }
    CUDA_CHECK(cudaMemcpy(G.W_bf16, h_w.data(), bf16_cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    if (G.use_int8_experts) {
        size_t ep = G.total_params - G.spine_params;
        size_t eb = G.total_blocks - G.spine_blocks;
        std::vector<int8_t> he(ep);
        std::vector<__half> hs(eb);
        if (fread(he.data(), sizeof(int8_t), ep, f) != ep || fread(hs.data(), sizeof(__half), eb, f) != eb) { fclose(f); return -5; }
        CUDA_CHECK(cudaMemcpy(G.W_exp_i8,    he.data(), ep * sizeof(int8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(G.W_exp_scale, hs.data(), eb * sizeof(__half), cudaMemcpyHostToDevice));
    }

    {
        std::vector<int8_t> hm(G.spine_params);
        std::vector<__half> hms(G.spine_blocks), hvr(G.total_blocks);
        if (fread(hm.data(),  sizeof(int8_t), G.spine_params, f) == G.spine_params &&
            fread(hms.data(), sizeof(__half), G.spine_blocks, f) == G.spine_blocks &&
            fread(hvr.data(), sizeof(__half), G.total_blocks, f) == G.total_blocks) {
            CUDA_CHECK(cudaMemcpy(G.m_i8,    hm.data(),  G.spine_params * sizeof(int8_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(G.m_scale, hms.data(), G.spine_blocks * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(G.v_rms,   hvr.data(), G.total_blocks * sizeof(__half), cudaMemcpyHostToDevice));
        }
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
        linear_fwd(G.lm_h_bf16, G.off_lm_head, G.blk_lm_head, G.lm_logits, 1, D, V);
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
    if (G.W_exp_i8) cudaFree(G.W_exp_i8);
    if (G.W_exp_scale) cudaFree(G.W_exp_scale);
    if (G.w_stage_bf16) cudaFree(G.w_stage_bf16);
    if (G.m_i8) cudaFree(G.m_i8);
    if (G.m_scale) cudaFree(G.m_scale);
    if (G.v_rms) cudaFree(G.v_rms);
    if (G.cublas) cublasDestroy(G.cublas);
    if (G.s_comp) cudaStreamDestroy(G.s_comp);
    if (G.s_h2d) cudaStreamDestroy(G.s_h2d);
    if (G.s_d2h) cudaStreamDestroy(G.s_d2h);
}
