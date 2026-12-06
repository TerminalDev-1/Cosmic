/*
 * ============================================================================
 *  COSMIC v0.6 — Active-Brain Sparse Cosmic + Cosmic Optimizer v4 + Codebook
 * ============================================================================
 *  Pure-Rust FFI + Native CUDA (ZERO PyTorch, ZERO Q*K^T attention, ZERO KV cache!)
 *
 *  Key v0.6 Upgrades:
 *    1. Cosmic Optimizer v4: Block-64 INT8 momentum + FP16 block RMS + BF16 SR
 *       AND Zero-VRAM Gradient Accumulation (0.00 B/param extra memory!)
 *    2. Active-Brain Sparse MoE Experts (E experts, Top-K active per token)
 *       combined natively with Scoped Attention + 2D Grid + knowledge.rs + WIPE!
 *    3. Pure-Speed Engine Overhaul:
 *       - Fused mem_ug (D -> 2D) Tensor Core GEMM
 *       - Direct BF16 activation outputs from RMSNorm / Memory / Knowledge / SwiGLU
 *         (cuts memory traffic in half & eliminates redundant FP32->BF16 casts!)
 *       - 8,192-vocab on-chip SRAM knowledge.rs kernel (int16_t[8192] = 16 KB!)
 *    4. Cosmic Codebook Compression (.ccosmic-cb):
 *       - Block-64 custom 4-bit (16-value) or 2-bit (4-value) learned palette
 *         export + reload verification!
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#define CUDA_CHECK(call) do {                                                \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
        fprintf(stderr, "CUDA Error %s:%d: %s\n", __FILE__, __LINE__,        \
                cudaGetErrorString(err));                                    \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t st = (call);                                              \
    if (st != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "cuBLAS Error %s:%d: code %d\n", __FILE__, __LINE__, \
                (int)st);                                                    \
        exit(1);                                                             \
    }                                                                        \
} while (0)

#define MAX_LAYERS   64
#define MAX_EXPERTS  32
#define VOPT_BLK     64     // Block-64 quantization for Cosmic Optimizer v4, INT8 Weights & Codebook
#define KN_MAX_VOCAB 8192   // Up to 8,192 BPE tokens in 16 KB on-chip SRAM!

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return x;
}
static inline float rand_uniform(void) { return (float)(xorshift64() >> 40) * (1.0f / 16777216.0f); }
static float rand_normal(float std) {
    float u1 = fmaxf(rand_uniform(), 1e-7f);
    float u2 = rand_uniform();
    return std * sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// ---------------------------------------------------------------------------
// 0. Fast FP32 <-> BF16 Cast Helpers & Hardware-Grade Stochastic Rounding
// ---------------------------------------------------------------------------
__device__ __forceinline__ __nv_bfloat16 float_to_bf16_sr(float x, uint32_t seed) {
    if (!isfinite(x)) return __float2bfloat16(0.0f);
    uint32_t bits = __float_as_uint(x);
    uint32_t h = seed;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    uint32_t r = h & 0xFFFFu;
    if ((bits & 0x7F800000u) < 0x7F000000u) {
        bits += r;
    }
    return __ushort_as_bfloat16((uint16_t)(bits >> 16));
}

__device__ __forceinline__ float hash_u01(uint32_t seed) {
    uint32_t h = seed;
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

// Unbiased stochastic rounding to the INT8 grid [-127, 127]: E[result] == x.
// Momentum must use this, not round-to-nearest: with Zero-VRAM gradient accumulation each
// micro-batch adds only (1 - beta1) / accum of its gradient to m, which is often < 0.5 of an
// INT8 step, so round-to-nearest silently threw those contributions away.
__device__ __forceinline__ int8_t quant_i8_sr(float x, uint32_t seed) {
    float lo = floorf(x);
    float q = lo + (hash_u01(seed) < (x - lo) ? 1.0f : 0.0f);
    return (int8_t)fmaxf(-127.0f, fminf(127.0f, q));
}

// FP16-stored block scales: quantize against the value that is actually written to memory,
// so dequantize(quantize(x)) uses the same scale (previously off by up to ~0.05% per update).
__device__ __forceinline__ float half_roundtrip(float x) {
    return __half2float(__float2half(x));
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

__global__ void bf16_to_fp32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __bfloat162float(src[i]);
}

// Block-64 INT8 <-> BF16 Master Weight Staging (1.03125 B/param for 4B on 8 GB VRAM!)
__global__ void quantize_bf16_to_block64_i8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16, int8_t* __restrict__ dst_i8,
    __half* __restrict__ dst_scale, size_t count
) {
    size_t blk_id = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk_id * VOPT_BLK + (size_t)tid;
    int valid = (idx < count);
    __shared__ float sm_abs[VOPT_BLK];
    __shared__ float s_scale;
    float v = valid ? __bfloat162float(src_bf16[idx]) : 0.0f;
    if (!isfinite(v)) v = 0.0f;
    sm_abs[tid] = fabsf(v);
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_abs[tid] = fmaxf(sm_abs[tid], sm_abs[tid + st]); __syncthreads(); }
    if (tid == 0) {
        float s_exact = fmaxf(sm_abs[0], 1e-6f);
        dst_scale[blk_id] = __float2half(s_exact);
        s_scale = fmaxf(half_roundtrip(s_exact), 1e-7f);
    }
    __syncthreads();
    if (valid) {
        float q = rintf((v / s_scale) * 127.0f);
        dst_i8[idx] = (int8_t)fmaxf(-127.0f, fminf(127.0f, q));
    }
}

__global__ void dequant_block64_i8_to_bf16_kernel(
    const int8_t* __restrict__ src_i8, const __half* __restrict__ src_scale,
    __nv_bfloat16* __restrict__ dst_bf16, size_t count
) {
    size_t blk_id = (size_t)blockIdx.x;
    int tid = threadIdx.x;
    size_t idx = blk_id * VOPT_BLK + (size_t)tid;
    if (idx < count) {
        float s = __half2float(src_scale[blk_id]) * (1.0f / 127.0f);
        dst_bf16[idx] = __float2bfloat16((float)src_i8[idx] * s);
    }
}

// ---------------------------------------------------------------------------
// 1. Embedding Lookup + Local Causal Conv5 (k=5, BF16 weights)
// ---------------------------------------------------------------------------
__global__ void emb_fwd_kernel(
    const uint16_t* __restrict__ idx, const __nv_bfloat16* __restrict__ emb,
    const __nv_bfloat16* __restrict__ conv5, float* __restrict__ out, int B, int T, int D,
    const uint16_t* __restrict__ lpos
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T * D) return;
    int d = n % D, bt = n / D, t = bt % T, b = bt / T;
    int lt = lpos ? (int)lpos[bt] : t; // position inside its own example (packing): never look across a boundary
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        if (lt >= k) {
            int tok = (int)idx[b * T + (t - k)];
            s += __bfloat162float(conv5[k * D + d]) * __bfloat162float(emb[(size_t)tok * D + d]);
        }
    }
    out[n] = s;
}

__global__ void emb_bwd_w_kernel(
    const float* __restrict__ dout, const uint16_t* __restrict__ idx, const __nv_bfloat16* __restrict__ emb,
    float* __restrict__ dconv5, int B, int T, int D, const uint16_t* __restrict__ lpos
) {
    int kd = blockIdx.x;
    int k = kd / D, d = kd % D;
    __shared__ float sm[256];
    float acc = 0.0f;
    int N = B * T;
    for (int bt = threadIdx.x; bt < N; bt += 256) {
        int t = bt % T;
        int lt = lpos ? (int)lpos[bt] : t;
        if (lt >= k) {
            int b = bt / T;
            int tok = (int)idx[b * T + (t - k)];
            acc += dout[(size_t)bt * D + d] * __bfloat162float(emb[(size_t)tok * D + d]);
        }
    }
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st]; __syncthreads(); }
    if (threadIdx.x == 0) dconv5[kd] = sm[0];
}

__global__ void emb_bwd_emb_kernel(
    const float* __restrict__ dout, const uint16_t* __restrict__ idx, const __nv_bfloat16* __restrict__ conv5,
    float* __restrict__ demb, int B, int T, int D, const uint16_t* __restrict__ lpos
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= B * T * D) return;
    int d = n % D, bt = n / D, t = bt % T, b = bt / T;
    int tok = (int)idx[bt];
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; k++) {
        // output t+k used this token only if t+k is still in the same example (its local position >= k)
        if (t + k < T && (!lpos || (int)lpos[b * T + t + k] >= k)) acc += dout[(size_t)(b * T + t + k) * D + d] * __bfloat162float(conv5[k * D + d]);
    }
    atomicAdd(&demb[(size_t)tok * D + d], acc);
}

// ---------------------------------------------------------------------------
// 2. Zero-Atomic RMSNorm Forward (direct BF16 output!) & Backward
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fwd_bf16_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ inv_rms_out, int N, int D
) {
    int row = blockIdx.x;
    if (row >= N) return;
    extern __shared__ float smem[];
    const float* xr = x + (size_t)row * D;
    __nv_bfloat16* orow = out_bf16 + (size_t)row * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st]; __syncthreads(); }
    float ir = rsqrtf(smem[0] / (float)D + 1e-6f);
    if (threadIdx.x == 0) inv_rms_out[row] = ir;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        orow[i] = __float2bfloat16(xr[i] * ir * __bfloat162float(w[i]));
    }
}

__global__ void rmsnorm_bwd_dx_kernel(
    const float* __restrict__ dout, const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ inv_rms,
    float* __restrict__ dx, int N, int D
) {
    int row = blockIdx.x;
    if (row >= N) return;
    extern __shared__ float smem[];
    const float* xr = x + (size_t)row * D;
    const float* dr = dout + (size_t)row * D;
    float* dxr = dx + (size_t)row * D;
    float ir = inv_rms[row];
    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += dr[i] * __bfloat162float(w[i]) * xr[i];
    smem[threadIdx.x] = dot;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st]; __syncthreads(); }
    float coeff = ir * ir * ir * (smem[0] / (float)D);
    for (int i = threadIdx.x; i < D; i += blockDim.x) dxr[i] += dr[i] * __bfloat162float(w[i]) * ir - xr[i] * coeff;
}

__global__ void rmsnorm_bwd_dw_kernel(
    const float* __restrict__ dout, const float* __restrict__ x,
    const float* __restrict__ inv_rms, float* __restrict__ dw, int N, int D
) {
    int d = blockIdx.x;
    if (d >= D) return;
    __shared__ float sm[256];
    float acc = 0.0f;
    for (int row = threadIdx.x; row < N; row += 256) acc += dout[(size_t)row * D + d] * x[(size_t)row * D + d] * inv_rms[row];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) { if (threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st]; __syncthreads(); }
    if (threadIdx.x == 0) dw[d] = sm[0];
}

// ---------------------------------------------------------------------------
// 3. FUSED SCOPED ATTENTION v2 + 2D GRID + WIPE KERNEL (v0.7 true long-range decay!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float channel_decay(int d, int D) {
    float frac = (float)d / (float)(D - 1);
    float hl = 2.0f * powf(512.0f, frac); // half-life 2 -> 1024 tokens
    return expf(-0.69314718f / hl);
}

__global__ void cosmic_memory_fwd_fused_kernel(
    const float* __restrict__ ug, __nv_bfloat16* __restrict__ mem_out_bf16,
    int* __restrict__ wipe_counter, int B, int T, int D, const uint16_t* __restrict__ lpos
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int d = idx % D, b = idx / D;
    float base_a = channel_decay(d, D);
    float base_forget = 1.0f - base_a;

    float state = 0.0f;
    size_t row_base = (size_t)b * T;
    int local_wipes = 0;

    for (int t = 0; t < T; t++) {
        size_t row = row_base + (size_t)t;
        int lt = lpos ? (int)lpos[row] : t;
        if (lt == 0) state = 0.0f; // new example: state starts from zero, exactly as at t = 0
        float u = ug[row * (2 * D) + d];
        float g_in = ug[row * (2 * D) + D + d];
        float g = 1.0f / (1.0f + expf(-g_in));
        // Scale forget rate (1 - base_a) by [0.25x .. 2.0x] instead of crushing base_a!
        float forget = base_forget * (0.25f + 1.75f * g);
        float a = fmaxf(0.0f, 1.0f - forget);
        state = a * state + (1.0f - a) * u;
        if ((lt & 127) == 127 && fabsf(state) > 3.5f) {
            state *= 0.65f;
            local_wipes++;
        }
        mem_out_bf16[row * D + d] = __float2bfloat16(state);
    }
    if (d == 0 && local_wipes > 0 && wipe_counter) atomicAdd(wipe_counter, local_wipes);
}

// Backward of the gated recurrence, including the WIPE shrink.
// Forward per step:  pre_t = a_t * s_{t-1} + (1 - a_t) * u_t ;  s_t = c_t * pre_t
// where c_t = 0.65 when WIPE fires at step t, else 1 (the firing decision itself has no gradient).
// Pass 1 replays the forward in FP32 into state_f32 (exactly the forward's arithmetic, so the
// WIPE decisions match bit-for-bit) instead of reading back the BF16-rounded states.
// Pass 2 runs the reverse sweep with the exact s_{t-1} and the c_t factor.
__global__ void cosmic_memory_bwd_fused_kernel(
    const float* __restrict__ dmem, const float* __restrict__ ug,
    float* __restrict__ state_f32, float* __restrict__ dug,
    int B, int T, int D, const uint16_t* __restrict__ lpos
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int d = idx % D, b = idx / D;
    float base_a = channel_decay(d, D);
    float base_forget = 1.0f - base_a;
    size_t row_base = (size_t)b * T;

    float state = 0.0f;
    for (int t = 0; t < T; t++) {
        size_t row = row_base + (size_t)t;
        int lt = lpos ? (int)lpos[row] : t;
        if (lt == 0) state = 0.0f;
        float u = ug[row * (2 * D) + d];
        float g_in = ug[row * (2 * D) + D + d];
        float g = 1.0f / (1.0f + expf(-g_in));
        float forget = base_forget * (0.25f + 1.75f * g);
        float a = fmaxf(0.0f, 1.0f - forget);
        state = a * state + (1.0f - a) * u;
        if ((lt & 127) == 127 && fabsf(state) > 3.5f) state *= 0.65f;
        state_f32[row * D + d] = state;
    }

    float dstate = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        size_t row = row_base + (size_t)t;
        dstate += dmem[row * D + d];
        float u = ug[row * (2 * D) + d];
        float g_in = ug[row * (2 * D) + D + d];
        float g = 1.0f / (1.0f + expf(-g_in));
        float forget = base_forget * (0.25f + 1.75f * g);
        float a = fmaxf(0.0f, 1.0f - forget);
        int lt = lpos ? (int)lpos[row] : t;
        float s_prev = (lt > 0) ? state_f32[(row - 1) * D + d] : 0.0f;
        float pre = a * s_prev + (1.0f - a) * u;
        if ((lt & 127) == 127 && fabsf(pre) > 3.5f) dstate *= 0.65f; // d s_t / d pre_t = c_t
        dug[row * (2 * D) + d] = dstate * (1.0f - a);
        float da = dstate * (s_prev - u);
        float dg = (forget < 1.0f) ? (da * (-1.75f * base_forget)) : 0.0f;
        dug[row * (2 * D) + D + d] = dg * g * (1.0f - g);
        dstate = (lt == 0) ? 0.0f : dstate * a; // nothing flows back into the previous example
    }
}

// ---------------------------------------------------------------------------
// 4. DIRECT-INDEXED SURGICAL knowledge.rs GPU KERNEL (8,192 vocab in 16 KB SRAM!)
// ---------------------------------------------------------------------------
// Lookup modes:
//   legacy = 0 (induction, default for new models): at position t holding token A, recall the
//     state of the position that FOLLOWED the most recent earlier occurrence of A. That state has
//     seen the token that came after A last time, so the model can copy "A -> B" pairs
//     (hex colors, identifiers, key -> value). Same lookup as receipt2_needle_recall.py.
//   legacy = 1 (pre-fix, kept only so CSM6/CSM7/CCB6 checkpoints trained with it still load and
//     evaluate exactly as before): recall the state AT the most recent earlier occurrence of A.
//     That state only contains context up to A, never what followed it.
// Both modes only ever read positions < t, so they are strictly causal.
// The trailing __syncthreads() in each loop iteration is required: without it, thread 0 can
// overwrite s_lp for step t+1 while threads in other warps are still reading it for step t.
static int g_kn_legacy = 0;

__device__ __forceinline__ int kn_lookup_step(int16_t* key_pos, const uint16_t* idx_b, int t, int lt, int legacy) {
    int tok = (int)idx_b[t];
    int lp = (tok < KN_MAX_VOCAB) ? (int)key_pos[tok] : -1;
    if (legacy) {
        if (tok < KN_MAX_VOCAB) key_pos[tok] = (int16_t)t;
    } else if (lt > 0) {
        int prev = (int)idx_b[t - 1];
        if (prev < KN_MAX_VOCAB) key_pos[prev] = (int16_t)t;
    }
    return lp;
}

__global__ void knowledge_surgical_fwd_bf16_kernel(
    const uint16_t* __restrict__ idx, const float* __restrict__ role_in,
    __nv_bfloat16* __restrict__ kn_out_bf16, int* __restrict__ recall_counter,
    int B, int T, int KN_D, int legacy, const uint16_t* __restrict__ lpos
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= KN_D) return;

    __shared__ int16_t key_pos[KN_MAX_VOCAB];
    __shared__ int s_lp;
    for (int i = d; i < KN_MAX_VOCAB; i += KN_D) key_pos[i] = -1;
    __syncthreads();

    int local_hits = 0;
    size_t b_off = (size_t)b * T;
    for (int t = 0; t < T; t++) {
        int lt = lpos ? (int)lpos[b_off + t] : t;
        if (lt == 0 && t > 0) { // new example: forget every earlier position (block-uniform branch)
            for (int i = d; i < KN_MAX_VOCAB; i += KN_D) key_pos[i] = -1;
            __syncthreads();
        }
        if (d == 0) {
            int lp = kn_lookup_step(key_pos, idx + b_off, t, lt, legacy);
            s_lp = lp;
            if (lp >= 0) local_hits++;
        }
        __syncthreads();
        int lp = s_lp;
        float val = 0.0f;
        if (lp >= 0) {
            float age = (float)(t - lp);
            float fresh = 1.0f / (1.0f + age * 0.0025f); // inverse-linear freshness (57% weight at 300 tokens)
            val = role_in[(b_off + (size_t)lp) * KN_D + d] * fresh;
        }
        kn_out_bf16[(b_off + (size_t)t) * KN_D + d] = __float2bfloat16(val);
        __syncthreads();
    }
    if (d == 0 && recall_counter) atomicAdd(recall_counter, local_hits);
}

__global__ void knowledge_surgical_bwd_kernel(
    const uint16_t* __restrict__ idx, const float* __restrict__ dkn_out,
    float* __restrict__ drole_in, int B, int T, int KN_D, int legacy, const uint16_t* __restrict__ lpos
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= KN_D) return;

    __shared__ int16_t key_pos[KN_MAX_VOCAB];
    __shared__ int s_lp;
    for (int i = d; i < KN_MAX_VOCAB; i += KN_D) key_pos[i] = -1;
    size_t b_off = (size_t)b * T;
    for (int t = 0; t < T; t++) drole_in[(b_off + (size_t)t) * KN_D + d] = 0.0f;
    __syncthreads();

    for (int t = 0; t < T; t++) {
        int lt = lpos ? (int)lpos[b_off + t] : t;
        if (lt == 0 && t > 0) {
            for (int i = d; i < KN_MAX_VOCAB; i += KN_D) key_pos[i] = -1;
            __syncthreads();
        }
        if (d == 0) s_lp = kn_lookup_step(key_pos, idx + b_off, t, lt, legacy);
        __syncthreads();
        int lp = s_lp;
        if (lp >= 0) {
            float age = (float)(t - lp);
            float fresh = 1.0f / (1.0f + age * 0.0025f);
            drole_in[(b_off + (size_t)lp) * KN_D + d] += dkn_out[(b_off + (size_t)t) * KN_D + d] * fresh;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 5. SwiGLU (BF16 out!), Active-Brain Sparse MoE Routing, Residual & CE Loss
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 4b. COSMIC ATTENTION (Cosmic V2): M memory slots per layer, read and written by content.
// ---------------------------------------------------------------------------
// Each sequence carries M slots, every slot a key K_i (S floats) and a value V_i (S floats), all zero
// at t = 0. A token never compares itself with other tokens: it only talks to the M slots, so the cost
// per token is O(M * S) whatever the context length (no T x T table, no KV cache).
// Per token t, from its projection p_t = [q (S) | kw (S) | vw (S) | z (1) | addr (M)]:
//   READ  (from the slots as they were BEFORE this token, strictly causal):
//         s_i = (q . K_i) / sqrt(S),  pr = softmax(s),  r_t = sum_i pr_i V_i        -> r_t (S) is the output
//   WRITE (after the read):
//         w = softmax(addr),  g = sigmoid(z),  a_i = g * w_i  (in [0, 1])
//         K_i <- K_i + a_i (kw - K_i),  V_i <- V_i + a_i (vw - V_i)
// Slots are convex blends of written vectors, so they stay bounded (no WIPE needed).
// Backward replays the forward from snapshots taken every SLOT_CHUNK tokens (same idea as the WIPE
// backward): per chunk it recomputes the slot states, then sweeps the chunk in reverse.
#define SLOT_CHUNK 32
static int g_slots_m = 0, g_slots_s = 64; // M = 0: off (exact v0.7 model)

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One block per sequence. Shared layout (floats): sq[S] skw[S] svw[S] sr[S] sp[M] sw[M] sa[M] misc[4]
// One forward step for the block: reads/updates K, V (global, private to this sequence).
__device__ void slot_fwd_step(const float* __restrict__ pt, float* K, float* V, float* sh,
                              float* r_out, __nv_bfloat16* r_out_bf16, int M, int S) {
    int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
    float *sq = sh, *skw = sh + S, *svw = sh + 2 * S, *sr = sh + 3 * S;
    float *sp = sh + 4 * S, *sw = sp + M, *sa = sw + M, *misc = sa + M;
    const float c = rsqrtf((float)S);
    for (int i = tid; i < S; i += nth) { sq[i] = pt[i]; skw[i] = pt[S + i]; svw[i] = pt[2 * S + i]; }
    __syncthreads();
    // read scores: one warp per slot
    for (int i = warp; i < M; i += nw) {
        float acc = 0.0f;
        for (int s = lane; s < S; s += 32) acc += sq[s] * K[(size_t)i * S + s];
        acc = warp_sum(acc);
        if (lane == 0) sp[i] = acc * c;
    }
    __syncthreads();
    if (warp == 0) {          // read softmax
        float mx = -1e30f;
        for (int i = lane; i < M; i += 32) mx = fmaxf(mx, sp[i]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        for (int i = lane; i < M; i += 32) { float e = expf(sp[i] - mx); sp[i] = e; sum += e; }
        sum = warp_sum(sum);
        float inv = 1.0f / sum;
        for (int i = lane; i < M; i += 32) sp[i] *= inv;
    } else if (warp == 1) {   // write address softmax + gate
        const float* addr = pt + 3 * S + 1;
        float mx = -1e30f;
        for (int i = lane; i < M; i += 32) mx = fmaxf(mx, addr[i]);
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.0f;
        for (int i = lane; i < M; i += 32) { float e = expf(addr[i] - mx); sw[i] = e; sum += e; }
        sum = warp_sum(sum);
        float inv = 1.0f / sum;
        float g = 1.0f / (1.0f + expf(-pt[3 * S]));
        for (int i = lane; i < M; i += 32) { sw[i] *= inv; sa[i] = g * sw[i]; }
        if (lane == 0) misc[0] = g;
    }
    __syncthreads();
    for (int s = tid; s < S; s += nth) {
        float acc = 0.0f;
        for (int i = 0; i < M; i++) acc += sp[i] * V[(size_t)i * S + s];
        sr[s] = acc;
        if (r_out) r_out[s] = acc;
        if (r_out_bf16) r_out_bf16[s] = __float2bfloat16(acc);
    }
    __syncthreads();
    for (int e = tid; e < M * S; e += nth) {
        int i = e / S, s = e - i * S;
        float a = sa[i];
        K[e] += a * (skw[s] - K[e]);
        V[e] += a * (svw[s] - V[e]);
    }
    __syncthreads();
}

// Forward over the whole sequence. P = 3S + 1 + M. state: B x 2MS scratch.
__global__ void cosmic_slots_fwd_kernel(const float* __restrict__ proj, __nv_bfloat16* __restrict__ r_bf16,
                                        float* __restrict__ r_f32, float* __restrict__ state, int T, int M, int S,
                                        const uint16_t* __restrict__ lpos) {
    extern __shared__ float sh[];
    int b = blockIdx.x, P = 3 * S + 1 + M;
    float* K = state + (size_t)b * 2 * M * S;
    float* V = K + (size_t)M * S;
    for (int e = threadIdx.x; e < M * S; e += blockDim.x) { K[e] = 0.0f; V[e] = 0.0f; }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        size_t row = (size_t)b * T + t;
        if (t > 0 && lpos && lpos[row] == 0) { // new example: empty slots, exactly as at t = 0
            for (int e = threadIdx.x; e < M * S; e += blockDim.x) { K[e] = 0.0f; V[e] = 0.0f; }
            __syncthreads();
        }
        slot_fwd_step(proj + row * P, K, V, sh, r_f32 ? r_f32 + row * S : NULL, r_bf16 ? r_bf16 + row * S : NULL, M, S);
    }
}

// Backward. dr: N x S (grad of r), dproj: N x P (output). Scratch per sequence:
//   state 2MS (current K,V), dstate 2MS (grad wrt state AFTER the current step),
//   snap nch x 2MS (state at each chunk start), cbuf SLOT_CHUNK x 2MS (state BEFORE each step of a chunk).
__global__ void cosmic_slots_bwd_kernel(const float* __restrict__ proj, const float* __restrict__ dr,
                                        float* __restrict__ dproj, float* __restrict__ state, float* __restrict__ dstate,
                                        float* __restrict__ snap, float* __restrict__ cbuf, int T, int M, int S,
                                        const uint16_t* __restrict__ lpos) {
    extern __shared__ float sh[];
    int b = blockIdx.x, P = 3 * S + 1 + M, MS = M * S;
    int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
    int nch = (T + SLOT_CHUNK - 1) / SLOT_CHUNK;
    float* K = state + (size_t)b * 2 * MS;
    float* V = K + MS;
    float* dK = dstate + (size_t)b * 2 * MS;
    float* dV = dK + MS;
    float* sn = snap + (size_t)b * nch * 2 * MS;
    float* cb = cbuf + (size_t)b * SLOT_CHUNK * 2 * MS;
    const float c = rsqrtf((float)S);

    // pass 1: forward, keep the state at every chunk start
    for (int e = tid; e < MS; e += nth) { K[e] = 0.0f; V[e] = 0.0f; dK[e] = 0.0f; dV[e] = 0.0f; }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        if (t > 0 && lpos && lpos[(size_t)b * T + t] == 0) {
            for (int e = tid; e < 2 * MS; e += nth) K[e] = 0.0f; // K and V
            __syncthreads();
        }
        if (t % SLOT_CHUNK == 0) {
            float* dst = sn + (size_t)(t / SLOT_CHUNK) * 2 * MS;
            for (int e = tid; e < 2 * MS; e += nth) dst[e] = K[e]; // K and V are contiguous
            __syncthreads();
        }
        slot_fwd_step(proj + ((size_t)b * T + t) * P, K, V, sh, NULL, NULL, M, S);
    }

    // shared: sq skw svw sdr (S each) | sp sw sa sda sds (M each) | misc
    float *sq = sh, *skw = sh + S, *svw = sh + 2 * S, *sdr = sh + 3 * S;
    float *sp = sh + 4 * S, *sw = sp + M, *sa = sw + M, *sda = sa + M, *sds = sda + M, *misc = sds + M;

    // pass 2: chunks in reverse
    for (int ch = nch - 1; ch >= 0; ch--) {
        int t0 = ch * SLOT_CHUNK, t1 = min(T, t0 + SLOT_CHUNK);
        const float* src = sn + (size_t)ch * 2 * MS;
        for (int e = tid; e < 2 * MS; e += nth) K[e] = src[e];
        __syncthreads();
        for (int t = t0; t < t1; t++) {
            if (t > t0 && lpos && lpos[(size_t)b * T + t] == 0) { // (the snapshot at t0 is already post-reset)
                for (int e = tid; e < 2 * MS; e += nth) K[e] = 0.0f;
                __syncthreads();
            }
            float* dst = cb + (size_t)(t - t0) * 2 * MS;
            for (int e = tid; e < 2 * MS; e += nth) dst[e] = K[e];
            __syncthreads();
            slot_fwd_step(proj + ((size_t)b * T + t) * P, K, V, sh, NULL, NULL, M, S);
        }
        for (int t = t1 - 1; t >= t0; t--) {
            const float* Kb = cb + (size_t)(t - t0) * 2 * MS; // state BEFORE step t
            const float* Vb = Kb + MS;
            size_t row = (size_t)b * T + t;
            const float* pt = proj + row * P;
            float* dpt = dproj + row * P;
            for (int i = tid; i < S; i += nth) { sq[i] = pt[i]; skw[i] = pt[S + i]; svw[i] = pt[2 * S + i]; sdr[i] = dr[row * S + i]; }
            __syncthreads();
            // recompute read scores
            for (int i = warp; i < M; i += nw) {
                float acc = 0.0f;
                for (int s = lane; s < S; s += 32) acc += sq[s] * Kb[(size_t)i * S + s];
                acc = warp_sum(acc);
                if (lane == 0) sp[i] = acc * c;
            }
            __syncthreads();
            if (warp == 0) {
                float mx = -1e30f;
                for (int i = lane; i < M; i += 32) mx = fmaxf(mx, sp[i]);
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                float sum = 0.0f;
                for (int i = lane; i < M; i += 32) { float e = expf(sp[i] - mx); sp[i] = e; sum += e; }
                sum = warp_sum(sum);
                float inv = 1.0f / sum;
                for (int i = lane; i < M; i += 32) sp[i] *= inv;
            } else if (warp == 1) {
                const float* addr = pt + 3 * S + 1;
                float mx = -1e30f;
                for (int i = lane; i < M; i += 32) mx = fmaxf(mx, addr[i]);
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                float sum = 0.0f;
                for (int i = lane; i < M; i += 32) { float e = expf(addr[i] - mx); sw[i] = e; sum += e; }
                sum = warp_sum(sum);
                float inv = 1.0f / sum;
                float g = 1.0f / (1.0f + expf(-pt[3 * S]));
                for (int i = lane; i < M; i += 32) { sw[i] *= inv; sa[i] = g * sw[i]; }
                if (lane == 0) misc[0] = g;
            }
            __syncthreads();
            // per slot: da_i (write) and dp_i (read), one warp per slot
            for (int i = warp; i < M; i += nw) {
                float da = 0.0f, dp = 0.0f;
                for (int s = lane; s < S; s += 32) {
                    size_t e = (size_t)i * S + s;
                    da += dK[e] * (skw[s] - Kb[e]) + dV[e] * (svw[s] - Vb[e]);
                    dp += sdr[s] * Vb[e];
                }
                da = warp_sum(da);
                dp = warp_sum(dp);
                if (lane == 0) { sda[i] = da; sds[i] = dp; }
            }
            __syncthreads();
            if (warp == 0) {          // read softmax backward: ds = p (dp - sum p dp)
                float acc = 0.0f;
                for (int i = lane; i < M; i += 32) acc += sp[i] * sds[i];
                acc = warp_sum(acc);
                for (int i = lane; i < M; i += 32) sds[i] = sp[i] * (sds[i] - acc);
            } else if (warp == 1) {   // write address + gate backward
                float g = misc[0];
                float dg = 0.0f, wdw = 0.0f;
                for (int i = lane; i < M; i += 32) { dg += sw[i] * sda[i]; wdw += sw[i] * (g * sda[i]); }
                dg = warp_sum(dg);
                wdw = warp_sum(wdw);
                for (int i = lane; i < M; i += 32) dpt[3 * S + 1 + i] = sw[i] * (g * sda[i] - wdw);
                if (lane == 0) dpt[3 * S] = dg * g * (1.0f - g);
            }
            __syncthreads();
            // dq, dkw, dvw (per s, loop over slots)
            for (int s = tid; s < S; s += nth) {
                float dq = 0.0f, dkw = 0.0f, dvw = 0.0f;
                for (int i = 0; i < M; i++) {
                    size_t e = (size_t)i * S + s;
                    dq += sds[i] * Kb[e];
                    dkw += sa[i] * dK[e];
                    dvw += sa[i] * dV[e];
                }
                dpt[s] = dq * c;
                dpt[S + s] = dkw;
                dpt[2 * S + s] = dvw;
            }
            __syncthreads();
            // carry the state gradient to BEFORE step t (zero at an example start: that state was reset)
            int seg0 = (t > 0 && lpos && lpos[row] == 0);
            for (int e = tid; e < MS; e += nth) {
                int i = e / S, s = e - i * S;
                float a = sa[i];
                dK[e] = seg0 ? 0.0f : (1.0f - a) * dK[e] + c * sds[i] * sq[s];
                dV[e] = seg0 ? 0.0f : (1.0f - a) * dV[e] + sp[i] * sdr[s];
            }
            __syncthreads();
        }
    }
}

static size_t slots_smem_bytes(int M, int S) { return (size_t)(4 * S + 5 * M + 4) * sizeof(float); }

__global__ void swiglu_fwd_bf16_kernel(const float* __restrict__ gu, __nv_bfloat16* __restrict__ out_bf16, int N, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * F) return;
    int row = idx / F, col = idx % F;
    float g = gu[(size_t)row * (2 * F) + col];
    float u = gu[(size_t)row * (2 * F) + F + col];
    out_bf16[idx] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void swiglu_bwd_kernel(const float* __restrict__ dout, const float* __restrict__ gu, float* __restrict__ dgu, int N, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * F) return;
    int row = idx / F, col = idx % F;
    float g = gu[(size_t)row * (2 * F) + col];
    float u = gu[(size_t)row * (2 * F) + F + col];
    float dy = dout[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    dgu[(size_t)row * (2 * F) + col] = dy * u * sig * (1.0f + g * (1.0f - sig));
    dgu[(size_t)row * (2 * F) + F + col] = dy * (g * sig);
}

// Sparse MoE Top-K Softmax Router (runs purely on current token t -> 100% causal!)
__global__ void moe_topk_route_kernel(
    const float* __restrict__ r_logits, // [N, E]
    int* __restrict__ top_idx,          // [N, K]
    float* __restrict__ top_w,          // [N, K]
    float* __restrict__ probs_out,      // [N, E]
    int* __restrict__ exp_counts,       // [E]
    int N, int E, int K,
    const float* __restrict__ sel_bias  // [E] expert balance bias, added for the top-k CHOICE only (NULL = none)
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* lr = r_logits + (size_t)row * E;
    float mx = lr[0];
    for (int e = 1; e < E; e++) if (lr[e] > mx) mx = lr[e];
    float sm = 0.0f;
    float p[MAX_EXPERTS];
    for (int e = 0; e < E; e++) { p[e] = expf(lr[e] - mx); sm += p[e]; }
    float inv_sm = 1.0f / fmaxf(sm, 1e-12f);
    for (int e = 0; e < E; e++) { p[e] *= inv_sm; probs_out[(size_t)row * E + e] = p[e]; }

    // Select Top-K experts by logit + balance bias (the bias only steers the choice; mixing weights stay the
    // router's own softmax probabilities, renormalised over the chosen experts)
    int chosen[MAX_EXPERTS];
    float cw[MAX_EXPERTS];
    float wsum = 0.0f;
    for (int k = 0; k < K; k++) {
        int best_e = 0;
        float best_s = -3.0e38f;
        for (int e = 0; e < E; e++) {
            int used = 0;
            for (int j = 0; j < k; j++) if (chosen[j] == e) used = 1;
            float sc = lr[e] + (sel_bias ? sel_bias[e] : 0.0f);
            if (!used && sc > best_s) { best_s = sc; best_e = e; }
        }
        chosen[k] = best_e;
        cw[k] = p[best_e];
        wsum += p[best_e];
    }
    float inv_w = 1.0f / fmaxf(wsum, 1e-8f);
    for (int k = 0; k < K; k++) {
        top_idx[(size_t)row * K + k] = chosen[k];
        top_w[(size_t)row * K + k] = cw[k] * inv_w;
        atomicAdd(&exp_counts[chosen[k]], 1);
    }
}

// Exclusive prefix sum of the per-expert counts on the GPU (E <= 32: one thread), and reset the dispatch cursors.
// Replaces the host round trip (counts -> host, offsets -> device) that used to sit between routing and dispatch.
__global__ void moe_offsets_scan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int* __restrict__ cursors, int E) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int off = 0;
    for (int e = 0; e < E; e++) { offsets[e] = off; off += counts[e]; cursors[e] = 0; }
}

// Build flat per-expert token list [exp_offset[e] .. exp_offset[e]+count[e]]
__global__ void moe_build_dispatch_kernel(
    const int* __restrict__ top_idx, const float* __restrict__ top_w,
    const int* __restrict__ exp_offsets, int* __restrict__ exp_cursors,
    int* __restrict__ disp_tok, float* __restrict__ disp_w, int* __restrict__ disp_kslot,
    int N, int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)row * K + k];
        int pos = exp_offsets[e] + atomicAdd(&exp_cursors[e], 1);
        disp_tok[pos] = row;
        disp_w[pos] = top_w[(size_t)row * K + k];
        disp_kslot[pos] = k;
    }
}

__global__ void moe_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, const int* __restrict__ tok_ids,
    __nv_bfloat16* __restrict__ dst, int M, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * D) return;
    int m = (int)(i / D), d = (int)(i % D);
    dst[i] = src[(size_t)tok_ids[m] * D + d];
}

__global__ void moe_gather_weighted_fp32_kernel(
    const float* __restrict__ src, const int* __restrict__ tok_ids, const float* __restrict__ weights,
    float* __restrict__ dst, int M, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * D) return;
    int m = (int)(i / D), d = (int)(i % D);
    dst[i] = src[(size_t)tok_ids[m] * D + d] * weights[m];
}

__global__ void moe_scatter_add_weighted_kernel(
    const float* __restrict__ exp_out, const int* __restrict__ tok_ids, const float* __restrict__ weights,
    float* __restrict__ dst, int M, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * D) return;
    int m = (int)(i / D), d = (int)(i % D);
    atomicAdd(&dst[(size_t)tok_ids[m] * D + d], exp_out[i] * weights[m]);
}

__global__ void moe_scatter_add_fp32_kernel(
    const float* __restrict__ src, const int* __restrict__ tok_ids,
    float* __restrict__ dst, int M, int D
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * D) return;
    int m = (int)(i / D), d = (int)(i % D);
    atomicAdd(&dst[(size_t)tok_ids[m] * D + d], src[i]);
}

// Compute d_top_w[tok, kslot] = dot(d_out[tok], exp_out[m])
__global__ void moe_router_dw_kernel(
    const float* __restrict__ d_out, const float* __restrict__ exp_out,
    const int* __restrict__ tok_ids, const int* __restrict__ kslots,
    float* __restrict__ d_top_w, int M, int D, int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    extern __shared__ float sm[];
    int tok = tok_ids[m];
    const float* dy = d_out + (size_t)tok * D;
    const float* eo = exp_out + (size_t)m * D;
    float acc = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) acc += dy[d] * eo[d];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) { if (threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st]; __syncthreads(); }
    if (threadIdx.x == 0) d_top_w[(size_t)tok * K + kslots[m]] = sm[0];
}

// Router softmax + load-balance + z-loss backward: d_top_w -> d_router_logits [N, E]
__global__ void moe_router_bwd_logits_kernel(
    const float* __restrict__ r_logits, const float* __restrict__ probs, const int* __restrict__ top_idx,
    const float* __restrict__ top_w, const float* __restrict__ d_top_w,
    const int* __restrict__ exp_counts, float* __restrict__ d_logits,
    int N, int E, int K, float aux_alpha, float z_alpha
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float dp[MAX_EXPERTS];
    for (int e = 0; e < E; e++) dp[e] = 0.0f;

    // Gradient through top-k renormalization w_k = p_{e_k} / sum_j p_{e_j}
    float wsum = 0.0f, dot_dw_w = 0.0f;
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)row * K + k];
        wsum += probs[(size_t)row * E + e];
        dot_dw_w += d_top_w[(size_t)row * K + k] * top_w[(size_t)row * K + k];
    }
    float inv_wsum = 1.0f / fmaxf(wsum, 1e-8f);
    for (int k = 0; k < K; k++) {
        int e = top_idx[(size_t)row * K + k];
        dp[e] += (d_top_w[(size_t)row * K + k] - dot_dw_w) * inv_wsum;
    }

    // Load-balancing auxiliary gradient: push probability away from overloaded experts
    float inv_NK = 1.0f / (float)(N * K);
    for (int e = 0; e < E; e++) {
        float frac = (float)exp_counts[e] * inv_NK; // ideal = 1/E
        dp[e] += aux_alpha * (float)E * frac / (float)N;
    }

    // Router z-loss: L_z = z_alpha * mean(logsumexp(r_logits)^2)
    // Keeps router logits calm in BF16 so 1B+ 8-expert MoE never spikes!
    const float* lr = r_logits + (size_t)row * E;
    float mx = lr[0];
    for (int e = 1; e < E; e++) if (lr[e] > mx) mx = lr[e];
    float sm = 0.0f;
    for (int e = 0; e < E; e++) sm += expf(lr[e] - mx);
    float lse = mx + logf(fmaxf(sm, 1e-12f));
    float z_grad_scale = (2.0f * z_alpha * lse) / (float)N;

    // Softmax Jacobian + z-loss gradient: d_logit_i = p_i * (dp_i - sum_j p_j * dp_j + z_grad_scale)
    float s = 0.0f;
    for (int e = 0; e < E; e++) s += probs[(size_t)row * E + e] * dp[e];
    for (int e = 0; e < E; e++) {
        float pe = probs[(size_t)row * E + e];
        d_logits[(size_t)row * E + e] = pe * (dp[e] - s + z_grad_scale);
    }
}

__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) a[i] += b[i];
}

// Targets: 0xFFFF = masked; bit 15 set (ATTR_FLAG) = an attribute token (--attr-weight): its gradient is scaled by
// attr_w. The reported loss stays the plain, unweighted cross-entropy, so loss / BPC numbers remain comparable.
#define ATTR_FLAG 0x8000u
__global__ void fused_ce_loss_bwd_kernel(
    const float* __restrict__ logits, const uint16_t* __restrict__ targets,
    float* __restrict__ dlogits, float* __restrict__ loss_sum, int N, int V, int compute_grad, int denom, float attr_w
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int tgt = (int)targets[row];
    float gw = 1.0f;
    if (tgt != 0xFFFF && (tgt & ATTR_FLAG)) { tgt &= ~ATTR_FLAG; gw = attr_w; }
    if (tgt == 0xFFFF || tgt >= V) {
        if (compute_grad) {
            float* dr = dlogits + (size_t)row * V;
            for (int v = tid; v < V; v += 32) dr[v] = 0.0f;
        }
        return;
    }
    const float* lr = logits + (size_t)row * V;

    float lmax = -1e30f;
    for (int v = tid; v < V; v += 32) lmax = fmaxf(lmax, lr[v]);
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffff, lmax, off));
    float maxv = __shfl_sync(0xffffffff, lmax, 0);

    float lsum = 0.0f;
    for (int v = tid; v < V; v += 32) lsum += expf(lr[v] - maxv);
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffff, lsum, off);
    float inv_sum = 1.0f / __shfl_sync(0xffffffff, lsum, 0);
    float inv_D = 1.0f / (float)(denom > 0 ? denom : N);
    float g_D = gw * inv_D;

    if (tid == 0) {
        float pt = expf(lr[tgt] - maxv) * inv_sum;
        atomicAdd(loss_sum, -logf(fmaxf(pt, 1e-12f)) * inv_D);
    }
    if (compute_grad) {
        float* dr = dlogits + (size_t)row * V;
        for (int v = tid; v < V; v += 32) {
            float p = expf(lr[v] - maxv) * inv_sum;
            dr[v] = (p - (v == tgt ? 1.0f : 0.0f)) * g_D;
        }
    }
}

// ---------------------------------------------------------------------------
// 5c. 4-BIT MOMENTUM CODEC (--opt4): sign + 3-bit level k, value = +-(k/7)^2 * block scale (levels denser near
//     zero, where most momentum sits). Two values per byte: element 2i in the low nibble, 2i+1 in the high one.
//     Quantization is stochastic between the two neighbouring levels, so E[decode(encode(x))] = x, as for INT8.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float m4_level(int k) { return (float)(k * k) * (1.0f / 49.0f); }

// x = m / block scale, in [-1, 1]. Returns the nibble.
__device__ __forceinline__ unsigned m4_encode_sr(float x, uint32_t seed) {
    unsigned sg = x < 0.0f ? 8u : 0u;
    float a = fminf(fabsf(x), 1.0f);
    int k0 = (int)floorf(sqrtf(a) * 7.0f);
    if (k0 >= 7) return sg | 7u;
    float lo = m4_level(k0), hi = m4_level(k0 + 1);
    int k = k0 + (hash_u01(seed) < (a - lo) / (hi - lo) ? 1 : 0);
    return k == 0 ? 0u : (sg | (unsigned)k);
}
__device__ __forceinline__ float m4_decode(unsigned nib) {
    float v = m4_level((int)(nib & 7u));
    return (nib & 8u) ? -v : v;
}
// Momentum load / store for both formats. m_store must be called by ALL 64 threads of the block (it pairs
// neighbouring threads with a warp shuffle to build each byte); invalid tail elements store 0.
__device__ __forceinline__ float m_load(const int8_t* m, size_t idx, int m4, float scale) {
    if (!m4) return (float)m[idx] * (scale / 127.0f);
    unsigned byte = (unsigned)(uint8_t)m[idx >> 1];
    return m4_decode((idx & 1) ? (byte >> 4) : (byte & 15u)) * scale;
}
__device__ __forceinline__ void m_store(int8_t* m, size_t idx, int valid, float x, uint32_t seed, int m4) {
    if (!m4) { if (valid) m[idx] = quant_i8_sr(x * 127.0f, seed); return; }
    unsigned nib = valid ? m4_encode_sr(x, seed) : 0u;
    unsigned hi = __shfl_down_sync(0xffffffffu, nib, 1);
    if (((threadIdx.x & 1) == 0) && valid) m[idx >> 1] = (int8_t)(uint8_t)(nib | (hi << 4));
}

// --step-stats: per-tensor max over blocks of (update RMS / lr) and of the raw gradient RMS (atomicMax on the
// float bits, values are >= 0). Called by all 64 threads of the block; sm is a free 64-float shared buffer.
__device__ __forceinline__ void opt_stat_block(float* stat, float dw, float lr, float g_rms, float* sm) {
    __syncthreads();
    sm[threadIdx.x] = dw * dw;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if ((int)threadIdx.x < st) sm[threadIdx.x] += sm[threadIdx.x + st]; __syncthreads(); }
    if (threadIdx.x == 0) {
        float u = sqrtf(sm[0] / (float)VOPT_BLK) / fmaxf(lr, 1e-12f);
        if (!isfinite(u)) u = 3.0e38f;
        float gr = isfinite(g_rms) ? g_rms : 3.0e38f;
        atomicMax((int*)&stat[0], __float_as_int(u));
        atomicMax((int*)&stat[1], __float_as_int(gr));
    }
}
__global__ void absmax_into_kernel(const float* __restrict__ x, size_t n, float* __restrict__ out) {
    float mx = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float a = fabsf(x[i]);
        mx = isfinite(a) ? fmaxf(mx, a) : 3.0e38f;
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) atomicMax((int*)out, __float_as_int(mx));
}

// ---------------------------------------------------------------------------
// 6. COSMIC OPTIMIZER v4: Block-64 INT8 Momentum + FP16 Block RMS + BF16 SR
//    + ZERO-VRAM Gradient Accumulation (0.00 B/param extra memory!)
//    - is_first_micro: decays old m by beta1 before adding g / accum_steps
//    - is_last_micro:  updates v_rms and applies BF16-SR weight update!
// ---------------------------------------------------------------------------
__global__ void cosmic_optimizer_v4_block64_kernel(
    __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ grads,
    int8_t* __restrict__ m_i8,
    __half* __restrict__ m_scale,
    __half* __restrict__ v_rms,
    size_t count,
    float lr, float beta1, float beta2,
    float bc1_inv, float bc2_sqrt_inv,
    float weight_decay, uint32_t step_seed,
    int is_first_micro, int is_last_micro, float inv_accum, size_t rng_off, int m4, float* __restrict__ stat
) {
    // rng_off: index of element 0 of this launch inside its whole tensor (chunked launches use the same
    // stochastic-rounding stream as one launch over the whole tensor, so results are bit-identical)
    size_t blk_id = (size_t)blockIdx.x;
    int tid = threadIdx.x; // 0 .. 63
    size_t idx = blk_id * VOPT_BLK + (size_t)tid;
    int valid = (idx < count);

    __shared__ float sm_g2[VOPT_BLK];
    __shared__ float sm_mabs[VOPT_BLK];
    __shared__ float s_gclip;
    __shared__ float s_new_mscale;
    __shared__ float s_vhat;
    __shared__ float s_grms;

    float g = valid ? grads[idx] : 0.0f;
    if (!isfinite(g)) g = 0.0f;

    // 1. Per-block RMS gradient norm + local safety clip (max_rms = 1.0)
    sm_g2[tid] = g * g;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_g2[tid] += sm_g2[tid + st]; __syncthreads(); }
    if (tid == 0) {
        int n_in_blk = (int)((blk_id * VOPT_BLK + VOPT_BLK <= count) ? VOPT_BLK : (count - blk_id * VOPT_BLK));
        float g_rms = sqrtf(sm_g2[0] / (float)(n_in_blk > 0 ? n_in_blk : 1));
        s_grms = g_rms;
        s_gclip = (g_rms > 1.0f) ? (1.0f / (g_rms + 1e-6f)) : 1.0f;
        float g_rms_clipped = g_rms * s_gclip;

        // Block second moment accumulated over ALL micro-batches, the same way as m (spike fix 2026-12-05):
        // first micro decays the old v by beta2, every micro adds (1 - beta2) * inv_accum * g_rms^2. It used to
        // see only the last micro's g_rms, so a block with gradient in earlier micros but ~none in the last one
        // divided a full momentum by a tiny v and took a huge step (CSM2A-1.5B stage 1 loss spikes).
        float prev_s = __half2float(v_rms[blk_id]) * (1.0f / 1024.0f);
        float v_old = prev_s * prev_s;
        float v_add = (1.0f - beta2) * inv_accum * (g_rms_clipped * g_rms_clipped);
        float v_new = is_first_micro ? (beta2 * v_old + v_add) : (v_old + v_add);
        float s_new = sqrtf(v_new);
        v_rms[blk_id] = __float2half(fmaxf(0.0f, fminf(60000.0f, s_new * 1024.0f)));
        s_vhat = s_new * bc2_sqrt_inv;
    }
    __syncthreads();

    g *= s_gclip;

    // 2. Dequantize INT8 momentum, accumulate micro-batch gradient directly into m!
    float old_mscale = __half2float(m_scale[blk_id]) * (1.0f / 1024.0f);
    float m = valid ? m_load(m_i8, idx, m4, old_mscale) : 0.0f;
    if (is_first_micro) {
        m = beta1 * m + (1.0f - beta1) * inv_accum * g;
    } else {
        m = m + (1.0f - beta1) * inv_accum * g;
    }

    sm_mabs[tid] = valid ? fabsf(m) : 0.0f;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_mabs[tid] = fmaxf(sm_mabs[tid], sm_mabs[tid + st]); __syncthreads(); }
    if (tid == 0) {
        float mmax = sm_mabs[0];
        __half stored = __float2half(fmaxf(0.0f, fminf(60000.0f, fmaxf(mmax, 1e-8f) * 1024.0f)));
        m_scale[blk_id] = stored;
        s_new_mscale = fmaxf(__half2float(stored) * (1.0f / 1024.0f), 1e-12f);
    }
    __syncthreads();

    // 3. Re-quantize INT8 momentum (unbiased SR); apply BF16-SR weight update ONLY on last micro-batch!
    m_store(m_i8, idx, valid, m / s_new_mscale, (step_seed * 0x9E3779B1u) ^ (uint32_t)(idx + rng_off) ^ 0x5bd1e995u, m4);
    float dw = 0.0f;
    if (valid) {
        if (is_last_micro) {
            float w = __bfloat162float(w_bf16[idx]);
            float m_hat = m * bc1_inv;
            float w_new = w * (1.0f - lr * weight_decay) - lr * (m_hat / (s_vhat + 1e-7f));
            w_bf16[idx] = float_to_bf16_sr(w_new, step_seed ^ (uint32_t)(idx + rng_off));
            dw = w_new - w;
        }
    }
    if (stat && is_last_micro) opt_stat_block(stat, dw, lr, s_grms, sm_g2);
}

// Cosmic v0.7: Block-64 INT8 Master Weight Variant with Unbiased Stochastic Rounding!
__global__ void cosmic_optimizer_v4_i8w_block64_kernel(
    int8_t* __restrict__ w_i8,
    __half* __restrict__ w_scale,
    const float* __restrict__ grads,
    int8_t* __restrict__ m_i8,
    __half* __restrict__ m_scale,
    __half* __restrict__ v_rms,
    size_t count,
    float lr, float beta1, float beta2,
    float bc1_inv, float bc2_sqrt_inv,
    float weight_decay, uint32_t step_seed,
    int is_first_micro, int is_last_micro, float inv_accum, size_t rng_off, int m4,
    uint8_t* __restrict__ sq_codes, const uint8_t* __restrict__ sq_lut, float* __restrict__ stat
) {
    // rng_off: index of element 0 of this launch inside its whole tensor (chunked launches use the same
    // stochastic-rounding stream as one launch over the whole tensor, so results are bit-identical)
    // sq_codes / sq_lut (Cosmic Quantization, else NULL): w_i8 is the INT8 master (staged from pinned RAM);
    // after the update its 4-bit palette code (lut[q + 128]) is written to the GPU copy, two codes per byte.
    size_t blk_id = (size_t)blockIdx.x;
    int tid = threadIdx.x; // 0 .. 63
    size_t idx = blk_id * VOPT_BLK + (size_t)tid;
    int valid = (idx < count);

    __shared__ float sm_g2[VOPT_BLK];
    __shared__ float sm_mabs[VOPT_BLK];
    __shared__ float sm_wabs[VOPT_BLK];
    __shared__ uint8_t sm_code[VOPT_BLK];
    __shared__ float s_gclip;
    __shared__ float s_new_mscale;
    __shared__ float s_new_wscale;
    __shared__ float s_vhat;
    __shared__ float s_grms;

    float g = valid ? grads[idx] : 0.0f;
    if (!isfinite(g)) g = 0.0f;

    sm_g2[tid] = g * g;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_g2[tid] += sm_g2[tid + st]; __syncthreads(); }
    if (tid == 0) {
        int n_in_blk = (int)((blk_id * VOPT_BLK + VOPT_BLK <= count) ? VOPT_BLK : (count - blk_id * VOPT_BLK));
        float g_rms = sqrtf(sm_g2[0] / (float)(n_in_blk > 0 ? n_in_blk : 1));
        s_grms = g_rms;
        s_gclip = (g_rms > 1.0f) ? (1.0f / (g_rms + 1e-6f)) : 1.0f;
        float g_rms_clipped = g_rms * s_gclip;

        // Block second moment accumulated over ALL micro-batches, the same way as m (spike fix 2026-12-05):
        // first micro decays the old v by beta2, every micro adds (1 - beta2) * inv_accum * g_rms^2. It used to
        // see only the last micro's g_rms, so a block with gradient in earlier micros but ~none in the last one
        // divided a full momentum by a tiny v and took a huge step (CSM2A-1.5B stage 1 loss spikes).
        float prev_s = __half2float(v_rms[blk_id]) * (1.0f / 1024.0f);
        float v_old = prev_s * prev_s;
        float v_add = (1.0f - beta2) * inv_accum * (g_rms_clipped * g_rms_clipped);
        float v_new = is_first_micro ? (beta2 * v_old + v_add) : (v_old + v_add);
        float s_new = sqrtf(v_new);
        v_rms[blk_id] = __float2half(fmaxf(0.0f, fminf(60000.0f, s_new * 1024.0f)));
        s_vhat = s_new * bc2_sqrt_inv;
    }
    __syncthreads();

    g *= s_gclip;

    float old_mscale = __half2float(m_scale[blk_id]) * (1.0f / 1024.0f);
    float m = valid ? m_load(m_i8, idx, m4, old_mscale) : 0.0f;
    if (is_first_micro) {
        m = beta1 * m + (1.0f - beta1) * inv_accum * g;
    } else {
        m = m + (1.0f - beta1) * inv_accum * g;
    }

    sm_mabs[tid] = valid ? fabsf(m) : 0.0f;
    __syncthreads();
    for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_mabs[tid] = fmaxf(sm_mabs[tid], sm_mabs[tid + st]); __syncthreads(); }
    if (tid == 0) {
        __half stored = __float2half(fmaxf(0.0f, fminf(60000.0f, fmaxf(sm_mabs[0], 1e-8f) * 1024.0f)));
        m_scale[blk_id] = stored;
        s_new_mscale = fmaxf(__half2float(stored) * (1.0f / 1024.0f), 1e-12f);
    }
    __syncthreads();

    m_store(m_i8, idx, valid, m / s_new_mscale, (step_seed * 0x9E3779B1u) ^ (uint32_t)(idx + rng_off) ^ 0x5bd1e995u, m4);

    if (is_last_micro) {
        float old_wscale = __half2float(w_scale[blk_id]);
        float w = valid ? ((float)w_i8[idx] * (old_wscale * (1.0f / 127.0f))) : 0.0f;
        float m_hat = m * bc1_inv;
        float w_new = valid ? (w * (1.0f - lr * weight_decay) - lr * (m_hat / (s_vhat + 1e-7f))) : 0.0f;
        if (!isfinite(w_new)) w_new = 0.0f;

        sm_wabs[tid] = valid ? fabsf(w_new) : 0.0f;
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) { if (tid < st) sm_wabs[tid] = fmaxf(sm_wabs[tid], sm_wabs[tid + st]); __syncthreads(); }
        if (tid == 0) {
            __half stored = __float2half(fmaxf(sm_wabs[0], 1e-6f));
            w_scale[blk_id] = stored;
            s_new_wscale = fmaxf(__half2float(stored), 1e-7f);
        }
        __syncthreads();

        if (valid) {
            float q_f = (w_new / s_new_wscale) * 127.0f;
            float q_lo = floorf(q_f);
            float frac = q_f - q_lo;
            float r = hash_u01(step_seed ^ (uint32_t)(idx + rng_off));
            float q_sr = q_lo + (r < frac ? 1.0f : 0.0f);
            int8_t qv = (int8_t)fmaxf(-127.0f, fminf(127.0f, q_sr));
            w_i8[idx] = qv;
            if (sq_codes) sm_code[tid] = sq_lut[(int)qv + 128];
        } else if (sq_codes) {
            sm_code[tid] = 0;
        }
        if (sq_codes) {
            __syncthreads();
            if (((tid & 1) == 0) && valid) sq_codes[idx >> 1] = (uint8_t)(sm_code[tid] | (sm_code[tid + 1] << 4));
        }
        if (stat) opt_stat_block(stat, valid ? (w_new - w) : 0.0f, lr, s_grms, sm_g2);
    }
}

// Cosmic Quantization (CQ, formerly Cosmic Quantization / SQ; code identifiers keep the sq_ prefix): expert weight = palette[code] * block scale. The palette (16 values in [-1, 1],
// learned per expert tensor by Lloyd-Max on the INT8 masters) is shared by the whole tensor, the FP16 scale is
// the master's block-64 absmax, so the GPU copy costs 4 bits + 2/64 bytes = 0.53 B/param (INT8: 1.03 B/param).
__global__ void sq_dequant_kernel(const uint8_t* __restrict__ codes, const __half* __restrict__ scale,
    const float* __restrict__ pal, __nv_bfloat16* __restrict__ dst, size_t cnt) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    unsigned c = (codes[i >> 1] >> ((i & 1) * 4)) & 15u;
    dst[i] = __float2bfloat16(pal[c] * __half2float(scale[i / VOPT_BLK]));
}

// Encode INT8 masters to 4-bit codes through the tensor's lookup table (nearest palette value), 2 codes / byte.
__global__ void sq_encode_kernel(const int8_t* __restrict__ w_i8, const uint8_t* __restrict__ lut,
    uint8_t* __restrict__ codes, size_t cnt) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x; // byte index
    if (2 * j >= cnt) return;
    unsigned lo = lut[(int)w_i8[2 * j] + 128];
    unsigned hi = (2 * j + 1 < cnt) ? lut[(int)w_i8[2 * j + 1] + 128] : 0u;
    codes[j] = (uint8_t)(lo | (hi << 4));
}

// Histogram of INT8 master values of one tensor (256 bins, value q in bin q + 128).
__global__ void sq_hist_kernel(const int8_t* __restrict__ w_i8, size_t cnt, unsigned int* __restrict__ hist) {
    __shared__ unsigned int h[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) h[k] = 0;
    __syncthreads();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        atomicAdd(&h[(int)w_i8[i] + 128], 1u);
    __syncthreads();
    for (int k = threadIdx.x; k < 256; k += blockDim.x) if (h[k]) atomicAdd(&hist[k], h[k]);
}

// ---------------------------------------------------------------------------
// Global Cosmic v0.7 Engine State (BF16 OR Block-64 INT8 Weights + GPU/Pinned Opt!)
// ---------------------------------------------------------------------------
typedef struct {
    int V, B, T, L, D, F, KN_D;
    int E, TOP_K; // E=1: Dense SwiGLU; E>1: Active-Brain Sparse MoE (E experts, TOP_K active!)
    int use_int8_w;     // 0: BF16 master weights (2.0 B/p); 1: Block-64 INT8-SR master weights (1.03 B/p)!
    int use_pinned_opt; // 0: GPU-resident opt; 1: Pinned Host RAM opt streamed per-tensor (~4.2 GB RAM for 4B!)
    size_t num_params;
    size_t active_params;
    size_t num_blocks;
    size_t trunk_params;   // [0 .. trunk_params): always BF16-SR!
    size_t trunk_blocks;
    size_t expert_params;  // [trunk_params .. num_params): Block-64 INT8-SR when use_int8_w=1 (~96% of 4B!)
    size_t expert_blocks;
    size_t max_w_elems;
    size_t max_w_blks;
    int step;
    cublasHandle_t cublas;

    // 1. Compact Weights (BF16 OR Block-64 INT8-SR) + Cosmic Optimizer v4 (GPU OR Pinned RAM!)
    __nv_bfloat16 *params_bf16;
    int8_t *params_i8;
    int sq_master_pageable;   // CQ masters fell back to pageable RAM (page-locked budget full)
    __half *w_scale;
    __nv_bfloat16 *w_stage_bf16;   // Reusable single-tensor BF16 staging buffer (used when use_int8_w=1)
    __nv_bfloat16 *w_stage2_bf16;  // Tiny 5*D staging buffer for emb_conv5

    int8_t *m_i8;                  // GPU or Pinned Host RAM
    __half *m_scale;               // GPU or Pinned Host RAM
    __half *v_rms;                 // GPU or Pinned Host RAM
    // Optimizer overlap (use_pinned_opt=1): the staging buffer is split into two halves (slots). Tensors are
    // streamed through them in chunks: copy-in of one chunk, the optimizer kernel of another and copy-out of a
    // third run at the same time on separate streams (s_h2d / s_d2h), so PCIe no longer stalls compute.
    // Same buffer as before: zero extra VRAM.
    cudaStream_t s_h2d, s_d2h;
    cudaEvent_t ev_in[2], ev_done[2], ev_free[2];
    int opt_slot;
    // MoE routing: per-expert counts of the last routed layer, copied once into pinned RAM (sizes the expert GEMMs)
    int *h_moe_counts; int h_moe_offsets[MAX_EXPERTS]; cudaEvent_t ev_moe;
    int8_t *opt_m_i8_dev;          // GPU staging buffer (when use_pinned_opt=1), max_w_blks * 64 bytes
    __half *opt_m_scale_dev;
    __half *opt_v_rms_dev;

    // Weight offsets & block offsets
    size_t off_tok_emb, blk_tok_emb;
    size_t off_emb_conv5, blk_emb_conv5;
    size_t off_ln1_w[MAX_LAYERS],    blk_ln1_w[MAX_LAYERS];
    size_t off_mem_ug[MAX_LAYERS],   blk_mem_ug[MAX_LAYERS];   // FUSED mem_u + mem_g (D x 2D)!
    size_t off_mem_out[MAX_LAYERS],  blk_mem_out[MAX_LAYERS];
    size_t off_kn_in[MAX_LAYERS],    blk_kn_in[MAX_LAYERS];
    size_t off_kn_out[MAX_LAYERS],   blk_kn_out[MAX_LAYERS];
    size_t off_sl_in[MAX_LAYERS],    blk_sl_in[MAX_LAYERS];    // Cosmic Attention: D x (3S + 1 + M)
    size_t off_sl_out[MAX_LAYERS],   blk_sl_out[MAX_LAYERS];   // Cosmic Attention: S x D
    size_t off_ln2_w[MAX_LAYERS],    blk_ln2_w[MAX_LAYERS];
    size_t off_router[MAX_LAYERS],   blk_router[MAX_LAYERS];   // Sparse MoE router (D x E)
    size_t off_ffn_gu[MAX_LAYERS][MAX_EXPERTS],   blk_ffn_gu[MAX_LAYERS][MAX_EXPERTS];
    size_t off_ffn_down[MAX_LAYERS][MAX_EXPERTS], blk_ffn_down[MAX_LAYERS][MAX_EXPERTS];
    size_t off_ln_f_w, blk_ln_f_w;
    size_t off_lm_head, blk_lm_head;

    // 2. Single reusable scratch gradient buffer (ZERO global grad buffer!)
    float *grad_scratch;
    size_t grad_scratch_elems;

    // 3. BF16 Layer Checkpoints x_ckpt[0..L]
    __nv_bfloat16 *x_ckpt_buf;
    __nv_bfloat16 *x_ckpt[MAX_LAYERS + 1];

    // 4. Single-Layer Reusable Workspace (FP32 residuals + BF16 GEMM activations!)
    float *act_buf;
    float *x_cur, *inv1, *ug_a, *kn_r, *x_mid, *inv2, *gu_a;
    float *inv_final, *logits;
    float *dx, *dlogits, *t1, *t2, *t3, *t4;

    __nv_bfloat16 *act_bf16_buf;
    __nv_bfloat16 *h1_bf16, *m_a_bf16, *kn_a_bf16, *h2_bf16, *silu_a_bf16, *h_final_bf16;
    __nv_bfloat16 *gemm_a_bf16, *gemm_b_bf16;

    // 5. Sparse MoE Workspace (allocated only when E > 1)
    float *moe_r_logits, *moe_probs, *moe_top_w, *moe_d_top_w, *moe_d_r_logits, *moe_disp_w;
    int   *moe_top_idx, *moe_exp_counts, *moe_exp_offsets, *moe_exp_cursors, *moe_disp_tok, *moe_disp_kslot;
    __nv_bfloat16 *moe_in_bf16;
    float *moe_exp_out, *moe_d_in;

    // 6. Cosmic Attention workspace (allocated only when SLOTS_M > 0)
    int SLOTS_M, SLOTS_S, SLOTS_P;
    float *sl_proj, *sl_dproj, *sl_state, *sl_dstate, *sl_snap, *sl_cbuf;
    __nv_bfloat16 *sl_r_bf16;

    float *d_loss;
    int *d_recalls, *d_wipes;
    uint16_t *d_idx, *d_tgt;
    // Sequence packing: position of every token inside its own example (0 = an example starts here).
    // Used by every kernel that carries state along the sequence, only while pack_on = 1.
    uint16_t *d_lpos;
    int pack_on;
    // Cosmic Quantization (--cq): experts on the GPU as 4-bit palette codes + the FP16 block scales (w_scale);
    // the INT8 masters (params_i8) live in pinned RAM and cross PCIe only for the last micro-step's update.
    int use_sq, sq_ntens;
    uint8_t *sq_codes;   // GPU, expert_params / 2 bytes
    float *sq_pal;       // GPU, 16 per expert tensor
    uint8_t *sq_lut;     // GPU, 256 per expert tensor (INT8 value -> code)
    int8_t *opt_w_i8_dev; // GPU staging for master chunks (same slots as the momentum staging)
} CosmicV6Engine;

static CosmicV6Engine G;
#define LPOS() ((const uint16_t*)(G.pack_on ? G.d_lpos : NULL))

static int g_sq = 0, g_sq_refit = 100; // --cq, --cq-refit N (aliases --sq, --sq-refit) (optimizer steps between palette re-fits; 0 = never)
static int g_sq_master_fwd = 0;        // forward from the INT8 masters instead of the SQ codes (routing agreement)
static int* g_route_cap = NULL;        // when set, forward_layer copies each layer's top-k expert ids here
// Expert tensor id: tensors are registered (layer, expert) major, gate/up (D x 2F) then down (F x D)
static inline int sq_tid(size_t w_off) {
    size_t rel = w_off - G.trunk_params, pair_sz = (size_t)3 * G.D * G.F;
    size_t pair = rel / pair_sz, within = rel - pair * pair_sz;
    return (int)(pair * 2 + (within >= (size_t)2 * G.D * G.F ? 1 : 0));
}

// Fetch weight tensor as BF16 pointer:
// Trunk tensors (< trunk_params) are always BF16; Expert FFNs (>= trunk_params) dequantize on-the-fly when use_int8_w=1!
static inline const __nv_bfloat16* get_w_bf16(size_t w_off, size_t blk_off, size_t cnt, __nv_bfloat16* stage) {
    if (!G.use_int8_w || w_off < G.trunk_params) return G.params_bf16 + w_off;
    size_t nblk = (cnt + VOPT_BLK - 1) / VOPT_BLK;
    size_t rel = w_off - G.trunk_params;
    if (G.use_sq && !g_sq_master_fwd) {
        sq_dequant_kernel<<<(unsigned int)((cnt + 255) / 256), 256>>>(
            G.sq_codes + rel / 2, G.w_scale + (blk_off - G.trunk_blocks), G.sq_pal + (size_t)sq_tid(w_off) * 16, stage, cnt);
        return stage;
    }
    const int8_t* src = G.params_i8 + rel;
    if (G.use_sq) { // masters are in pinned RAM: stage the tensor first
        CUDA_CHECK(cudaMemcpyAsync(G.opt_w_i8_dev, src, cnt, cudaMemcpyHostToDevice, 0));
        src = G.opt_w_i8_dev;
    }
    dequant_block64_i8_to_bf16_kernel<<<(unsigned int)nblk, VOPT_BLK>>>(
        src, G.w_scale + (blk_off - G.trunk_blocks), stage, cnt);
    return stage;
}

// Run Cosmic Optimizer v4 on a single tensor (Hybrid BF16-Trunk + INT8-SR Experts + GPU/Pinned-RAM opt!)
static int g_m4 = 0; // --opt4: 4-bit momentum (set before cosmic_gpu_init)
static int g_moe_async = 1; // --no-moe-async: old blocking count / offset round trips around MoE routing
#define MB(e) (g_m4 ? (size_t)(e) / 2 : (size_t)(e)) // momentum bytes for e elements
static int8_t m4_nib_to_i8(unsigned nib) {
    float v = (float)((nib & 7u) * (nib & 7u)) / 49.0f * 127.0f;
    int q = (int)lrintf(v);
    return (int8_t)((nib & 8u) ? -q : q);
}
static unsigned m4_i8_to_nib(int8_t q) {
    float a = fabsf((float)q) / 127.0f;
    int k = (int)floorf(sqrtf(a) * 7.0f);
    if (k < 7 && a - (float)(k * k) / 49.0f > (float)((k + 1) * (k + 1)) / 49.0f - a) k++;
    if (k > 7) k = 7;
    return k == 0 ? 0u : ((q < 0 ? 8u : 0u) | (unsigned)k);
}

// Expert balance bias (2026-12-05 spike fix): per layer / expert, added to the router logits for the top-k
// choice only. After every training micro-step each layer moves it toward equal expert load:
// b_e += gamma * clamp((mean - count_e) / mean, -1, 1), then re-centred to zero mean. Saved in checkpoints.
static float* g_rbias_dev = NULL;                       // [MAX_LAYERS][MAX_EXPERTS] on the GPU
static float g_rbias_h[MAX_LAYERS * MAX_EXPERTS];
static float g_rbias_gamma = 0.01f;                     // --route-balance G (0 = frozen bias)
static float g_router_lr_scale = 0.1f;                  // --router-lr S (router weights train at S x lr)
static void rbias_ensure(void) {
    if (!g_rbias_dev && G.E > 1) {
        CUDA_CHECK(cudaMalloc(&g_rbias_dev, sizeof(g_rbias_h)));
        CUDA_CHECK(cudaMemcpy(g_rbias_dev, g_rbias_h, sizeof(g_rbias_h), cudaMemcpyHostToDevice));
    }
}
static void rbias_update(int l, const int* counts, int E, float inv_accum) {
    if (g_rbias_gamma <= 0.0f || !g_rbias_dev) return;
    float tot = 0.0f;
    for (int e = 0; e < E; e++) tot += (float)counts[e];
    if (tot <= 0.0f) return;
    float mean = tot / (float)E, mb = 0.0f;
    float* b = g_rbias_h + (size_t)l * MAX_EXPERTS;
    for (int e = 0; e < E; e++) {
        float err = (mean - (float)counts[e]) / mean;
        err = fmaxf(-1.0f, fminf(1.0f, err));
        b[e] += g_rbias_gamma * inv_accum * err;
        mb += b[e];
    }
    mb /= (float)E;
    for (int e = 0; e < E; e++) b[e] -= mb;
    CUDA_CHECK(cudaMemcpyAsync(g_rbias_dev + (size_t)l * MAX_EXPERTS, b, (size_t)E * sizeof(float), cudaMemcpyHostToDevice, 0));
}

// --step-stats state (see cosmic_gpu_set_step_stats)
#define STAT_MAX 8192
static FILE* g_stat_fp = NULL;
static float* g_stat_dev = NULL;   // [STAT_MAX][2]: max update RMS / lr, max raw gradient RMS
static float* g_act_dev = NULL;    // [0] = lm logit absmax, [1 + l] = router logit absmax of layer l
static float* g_stat_cur = NULL;   // this run_opt_step's slot (NULL = off)
static int g_stat_n = 0;
static int g_stat_live = 0;      // set only inside a stats-collecting train step
static size_t g_stat_woff[STAT_MAX];
static int g_cnt_min[MAX_LAYERS], g_cnt_max[MAX_LAYERS];

// One optimizer launch over [e0, e0 + ne) of a tensor (block-aligned), momentum at m / ms / vr.
static void opt_launch(size_t w_off, size_t blk_off, size_t e0, size_t ne, int8_t* m, __half* ms, __half* vr,
    float lr, float wd, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, uint32_t seed,
    int is_first_micro, int is_last_micro, float inv_accum, int8_t* wst = NULL) {
    // wst (SQ only): this chunk's INT8 master, staged on the GPU
    size_t nb = (ne + VOPT_BLK - 1) / VOPT_BLK, b0 = e0 / VOPT_BLK;
    if (G.use_int8_w && w_off >= G.trunk_params) {
        size_t rel = w_off - G.trunk_params;
        int8_t* wp = G.params_i8 + rel + e0;
        uint8_t* codes = NULL; const uint8_t* lut = NULL;
        if (G.use_sq) { wp = wst; codes = G.sq_codes + (rel + e0) / 2; lut = G.sq_lut + (size_t)sq_tid(w_off) * 256; }
        cosmic_optimizer_v4_i8w_block64_kernel<<<(unsigned int)nb, VOPT_BLK>>>(
            wp, G.w_scale + (blk_off - G.trunk_blocks) + b0, G.grad_scratch + e0,
            m, ms, vr, ne, lr, b1, b2, bc1_inv, bc2_sqrt_inv, wd, seed ^ (uint32_t)w_off,
            is_first_micro, is_last_micro, inv_accum, e0, g_m4, codes, lut, g_stat_cur);
    } else {
        cosmic_optimizer_v4_block64_kernel<<<(unsigned int)nb, VOPT_BLK>>>(
            G.params_bf16 + w_off + e0, G.grad_scratch + e0,
            m, ms, vr, ne, lr, b1, b2, bc1_inv, bc2_sqrt_inv, wd, seed ^ (uint32_t)w_off,
            is_first_micro, is_last_micro, inv_accum, e0, g_m4, g_stat_cur);
    }
}

// Zero-token expert optimizer steps (first / last micro-step) since start-up; see the MoE backward loop.
static unsigned long long g_zero_tok_first = 0, g_zero_tok_last = 0;
extern "C" EXPORT void cosmic_gpu_zero_tok_stats(unsigned long long* first, unsigned long long* last) {
    *first = g_zero_tok_first; *last = g_zero_tok_last;
}

static int g_opt_overlap = 1; // --no-opt-overlap: old serial copy -> kernel -> copy on one stream

// Run Cosmic Optimizer v4 on a single tensor (Hybrid BF16-Trunk + INT8-SR Experts + GPU/Pinned-RAM opt!)
static void run_opt_step(
    size_t w_off, size_t blk_off, size_t cnt,
    float lr, float wd, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, uint32_t seed,
    int is_first_micro, int is_last_micro, float inv_accum
) {
    size_t nblk = (cnt + VOPT_BLK - 1) / VOPT_BLK;
    g_stat_cur = NULL;
    if (g_stat_live && is_last_micro && g_stat_n < STAT_MAX) { g_stat_woff[g_stat_n] = w_off; g_stat_cur = g_stat_dev + 2 * (size_t)g_stat_n; g_stat_n++; }
    if (g_m4 && ((w_off | cnt) & 1)) { fprintf(stderr, "[FATAL] --opt4 needs even tensor offsets/sizes\n"); exit(1); }
    // SQ: the INT8 master moves only when the weights change (last micro-step)
    int sq_w = G.use_sq && w_off >= G.trunk_params && is_last_micro;
    const int8_t* h_w = sq_w ? G.params_i8 + (w_off - G.trunk_params) : NULL;
    if (!G.use_pinned_opt) { // momentum lives on the GPU
        opt_launch(w_off, blk_off, 0, cnt, G.m_i8 + MB(w_off), G.m_scale + blk_off, G.v_rms + blk_off,
            lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first_micro, is_last_micro, inv_accum);
        return;
    }
    if (!g_opt_overlap || G.max_w_blks < 2) { // serial: whole tensor through the staging buffer on the compute stream
        CUDA_CHECK(cudaMemcpyAsync(G.opt_m_i8_dev,    G.m_i8 + MB(w_off),  MB(cnt),               cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(G.opt_m_scale_dev, G.m_scale + blk_off, nblk * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(G.opt_v_rms_dev,   G.v_rms + blk_off,   nblk * sizeof(__half), cudaMemcpyHostToDevice));
        if (sq_w) CUDA_CHECK(cudaMemcpyAsync(G.opt_w_i8_dev, h_w, cnt, cudaMemcpyHostToDevice));
        opt_launch(w_off, blk_off, 0, cnt, G.opt_m_i8_dev, G.opt_m_scale_dev, G.opt_v_rms_dev,
            lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first_micro, is_last_micro, inv_accum, G.opt_w_i8_dev);
        if (sq_w) CUDA_CHECK(cudaMemcpyAsync((void*)h_w, G.opt_w_i8_dev, cnt, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(G.m_i8 + MB(w_off),  G.opt_m_i8_dev,    MB(cnt),               cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(G.m_scale + blk_off, G.opt_m_scale_dev, nblk * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(G.v_rms + blk_off,   G.opt_v_rms_dev,   nblk * sizeof(__half), cudaMemcpyDeviceToHost));
        return;
    }
    // Overlapped: chunks of at most half the staging buffer, alternating between its two halves.
    //   s_h2d: wait until the slot's previous chunk was copied out, copy this chunk in
    //   compute stream: wait for the copy-in, run the optimizer kernel
    //   s_d2h: wait for the kernel, copy the chunk out (frees the slot)
    size_t ch_blk = G.max_w_blks / 2;
    for (size_t b0 = 0; b0 < nblk; b0 += ch_blk) {
        size_t nb = (nblk - b0 < ch_blk) ? (nblk - b0) : ch_blk;
        size_t e0 = b0 * VOPT_BLK;
        size_t ne = (cnt - e0 < nb * VOPT_BLK) ? (cnt - e0) : nb * VOPT_BLK;
        int sl = G.opt_slot; G.opt_slot ^= 1;
        int8_t* m  = G.opt_m_i8_dev    + MB((size_t)sl * ch_blk * VOPT_BLK);
        __half* ms = G.opt_m_scale_dev + (size_t)sl * ch_blk;
        __half* vr = G.opt_v_rms_dev   + (size_t)sl * ch_blk;
        int8_t* wst = G.use_sq ? G.opt_w_i8_dev + (size_t)sl * ch_blk * VOPT_BLK : NULL;
        CUDA_CHECK(cudaStreamWaitEvent(G.s_h2d, G.ev_free[sl], 0));
        if (sq_w) CUDA_CHECK(cudaMemcpyAsync(wst, h_w + e0, ne, cudaMemcpyHostToDevice, G.s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(m,  G.m_i8 + MB(w_off + e0),  MB(ne),              cudaMemcpyHostToDevice, G.s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(ms, G.m_scale + blk_off + b0, nb * sizeof(__half), cudaMemcpyHostToDevice, G.s_h2d));
        CUDA_CHECK(cudaMemcpyAsync(vr, G.v_rms + blk_off + b0,   nb * sizeof(__half), cudaMemcpyHostToDevice, G.s_h2d));
        CUDA_CHECK(cudaEventRecord(G.ev_in[sl], G.s_h2d));
        CUDA_CHECK(cudaStreamWaitEvent(0, G.ev_in[sl], 0));
        opt_launch(w_off, blk_off, e0, ne, m, ms, vr,
            lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first_micro, is_last_micro, inv_accum, wst);
        CUDA_CHECK(cudaEventRecord(G.ev_done[sl], 0));
        CUDA_CHECK(cudaStreamWaitEvent(G.s_d2h, G.ev_done[sl], 0));
        if (sq_w) CUDA_CHECK(cudaMemcpyAsync((void*)(h_w + e0), wst, ne, cudaMemcpyDeviceToHost, G.s_d2h));
        CUDA_CHECK(cudaMemcpyAsync(G.m_i8 + MB(w_off + e0),  m,  MB(ne),              cudaMemcpyDeviceToHost, G.s_d2h));
        CUDA_CHECK(cudaMemcpyAsync(G.m_scale + blk_off + b0, ms, nb * sizeof(__half), cudaMemcpyDeviceToHost, G.s_d2h));
        CUDA_CHECK(cudaMemcpyAsync(G.v_rms + blk_off + b0,   vr, nb * sizeof(__half), cudaMemcpyDeviceToHost, G.s_d2h));
        CUDA_CHECK(cudaEventRecord(G.ev_free[sl], G.s_d2h));
    }
}

// Host momentum must be fully written back before anyone reads it (next micro-step, checkpoint save).
static void opt_drain(void) {
    if (G.use_pinned_opt && G.s_d2h) CUDA_CHECK(cudaStreamSynchronize(G.s_d2h));
}

static int g_qa_deterministic = 0;

// Row-invariant exact FP32 matmul used ONLY inside cosmic_gpu_causality_qa() so dynamic MoE M_e
// never triggers cuBLAS warp-tile non-associativity (which can flip a 1-ULP Top-2 router tie!).
__global__ void linear_fwd_bf16_row_invariant_kernel(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, int N, int K, int O
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * O) return;
    int o = idx % O, n = idx / O;
    const __nv_bfloat16* xr = X + (size_t)n * K;
    const __nv_bfloat16* wr = W + (size_t)o * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += __bfloat162float(xr[k]) * __bfloat162float(wr[k]);
    Y[idx] = acc;
}

// Direct BF16 Tensor Core GEMM (ZERO extra FP32->BF16 cast when input is already BF16!)
static void linear_fwd_bf16_in(const __nv_bfloat16* X_bf16, size_t w_off, size_t blk_off, float* Y, int N, int K, int O) {
    if (N == 0) return;
    const __nv_bfloat16* W = get_w_bf16(w_off, blk_off, (size_t)K * O, G.w_stage_bf16);
    if (g_qa_deterministic) {
        size_t no = (size_t)N * O;
        linear_fwd_bf16_row_invariant_kernel<<<(int)((no + 255) / 256), 256>>>(X_bf16, W, Y, N, K, O);
        return;
    }
    const float a = 1.0f, b = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_T, CUBLAS_OP_N, O, N, K,
        &a, W, CUDA_R_16BF, K, X_bf16, CUDA_R_16BF, K, &b, Y, CUDA_R_32F, O,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)); // Tensor Cores, FP32 accumulate (same as backward);
                                                              // _PEDANTIC forced the slow non-Tensor-Core path
}

// Compute dX (FP32) and dW (FP32 into G.grad_scratch) + IMMEDIATELY run Cosmic Optimizer v4!
static void linear_bwd_bf16in_and_step(
    const float* dY, const __nv_bfloat16* X_bf16,
    size_t w_off, size_t blk_off,
    float* dX, int N, int K, int O, int accum_dx,
    float lr, float wd, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, uint32_t seed,
    int is_first_micro, int is_last_micro, float inv_accum
) {
    if (N == 0) return;
    size_t cnt = (size_t)K * O;
    size_t no = (size_t)N * O;
    fp32_to_bf16_kernel<<<(int)((no + 255) / 256), 256>>>(dY, G.gemm_a_bf16, no);

    const float a = 1.0f, b_dx = accum_dx ? 1.0f : 0.0f, b_dw = 0.0f;
    // 1. dX = dY @ W (using OLD weights BEFORE optimizer update!)
    if (dX) {
        const __nv_bfloat16* W = get_w_bf16(w_off, blk_off, cnt, G.w_stage_bf16);
        CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, N, O,
            &a, W, CUDA_R_16BF, K, G.gemm_a_bf16, CUDA_R_16BF, O, &b_dx, dX, CUDA_R_32F, K,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    // 2. dW (into single shared grad_scratch) = X^T @ dY
    CUBLAS_CHECK(cublasGemmEx(G.cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, O, N,
        &a, X_bf16, CUDA_R_16BF, K, G.gemm_a_bf16, CUDA_R_16BF, O, &b_dw, G.grad_scratch, CUDA_R_32F, K,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    // 3. Fused Immediate Cosmic Optimizer v4 Update (ZERO global gradient buffer!)
    run_opt_step(w_off, blk_off, cnt, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first_micro, is_last_micro, inv_accum);
}

static void step_1d_param(
    size_t w_off, size_t blk_off, size_t cnt,
    float lr, float wd, float b1, float b2, float bc1_inv, float bc2_sqrt_inv, uint32_t seed,
    int is_first_micro, int is_last_micro, float inv_accum
) {
    run_opt_step(w_off, blk_off, cnt, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first_micro, is_last_micro, inv_accum);
}

// Compute a single Cosmic v0.7 layer forward from G.x_cur into single-layer workspace (and x_out)
// When skip_moe_experts=1 (during backward recompute), runs router/dispatch only — expert FFN runs once inside bwd loop!
// ---------------------------------------------------------------------------
// Cosmic Inference Engine (COSMIC_ENGINE.md): one-token decode steps with carried state.
// Same arithmetic as the training kernels, but the recurrence / lookup state lives between calls
// instead of being rebuilt by scanning the whole context.
// ---------------------------------------------------------------------------
// Per (layer, expert) location of the 4-bit expert tensors (Cosmic Quantization) for the fused single-token GEMV.
struct DecExp { size_t gu_rel, dn_rel, gu_blk, dn_blk; int gu_tid, dn_tid; };
struct DecState {
    DecExp* exp_tab = NULL;     // [L][E], NULL = no fused MoE path (non-CQ weights)
    int active = 0;
    int lt = 0;                 // position of the token being decoded (0 = first token)
    int prev_tok = -1;          // token at position lt-1
    float* mem = NULL;          // [L][D]      Scoped Attention state
    int16_t* kp = NULL;         // [L][KN_MAX_VOCAB] knowledge.rs key -> position table
    float* kh = NULL;           // [L][T][KN_D] knowledge.rs recall vectors of every earlier position
    int* d_toks = NULL;         // [5] the last 5 token ids (newest first), device copy
    int hist[5] = {0, 0, 0, 0, 0};
    int T = 0;
};
static DecState g_dec;

__global__ void emb_decode_kernel(const int* __restrict__ toks, const __nv_bfloat16* __restrict__ emb,
                                  const __nv_bfloat16* __restrict__ conv5, float* __restrict__ out, int D, int lt) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; k++)
        if (lt >= k) s += __bfloat162float(conv5[k * D + d]) * __bfloat162float(emb[(size_t)toks[k] * D + d]);
    out[d] = s;
}

__global__ void memory_decode_kernel(const float* __restrict__ ug, float* __restrict__ state,
                                     __nv_bfloat16* __restrict__ mem_out, int D, int lt) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float base_a = channel_decay(d, D);
    float base_forget = 1.0f - base_a;
    float s = (lt == 0) ? 0.0f : state[d];
    float u = ug[d];
    float g_in = ug[D + d];
    float g = 1.0f / (1.0f + expf(-g_in));
    float forget = base_forget * (0.25f + 1.75f * g);
    float a = fmaxf(0.0f, 1.0f - forget);
    s = a * s + (1.0f - a) * u;
    if ((lt & 127) == 127 && fabsf(s) > 3.5f) s *= 0.65f;
    state[d] = s;
    mem_out[d] = __float2bfloat16(s);
}

// One block of KN_D threads; mirrors knowledge_surgical_fwd_bf16_kernel for a single position.
__global__ void knowledge_decode_kernel(int tok, int prev_tok, int lt, int legacy, int16_t* key_pos, float* hist,
                                        const float* __restrict__ role_in, __nv_bfloat16* __restrict__ out, int KN_D) {
    __shared__ int s_lp;
    int d = threadIdx.x;
    if (lt == 0) for (int i = d; i < KN_MAX_VOCAB; i += KN_D) key_pos[i] = -1;
    __syncthreads();
    if (d == 0) {
        int lp = (tok < KN_MAX_VOCAB) ? (int)key_pos[tok] : -1;
        if (legacy) { if (tok < KN_MAX_VOCAB) key_pos[tok] = (int16_t)lt; }
        else if (lt > 0 && prev_tok >= 0 && prev_tok < KN_MAX_VOCAB) key_pos[prev_tok] = (int16_t)lt;
        s_lp = lp;
    }
    __syncthreads();
    int lp = s_lp;
    hist[(size_t)lt * KN_D + d] = role_in[d];  // lp < lt always, so storing this position now is safe
    float val = 0.0f;
    if (lp >= 0) {
        float age = (float)(lt - lp);
        val = hist[(size_t)lp * KN_D + d] * (1.0f / (1.0f + age * 0.0025f));
    }
    out[d] = __float2bfloat16(val);
}

// Fused 4-bit expert GEMV for one token: out[k][o] = sum_i bf16(pal[code(o,i)] * scale(o,i)) * x[i] for the K chosen
// experts (device-side routing result, no host sync). A weight row is contiguous (index o*IN + i), one warp per row.
__global__ void moe_dec_gu_kernel(const DecExp* __restrict__ tab, int layer_base, const int* __restrict__ top_idx,
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ pal, float* __restrict__ out, int IN, int OUT, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= OUT) return;
    for (int k = 0; k < K; k++) {
        DecExp ex = tab[layer_base + top_idx[k]];
        const float* pl = pal + (size_t)ex.gu_tid * 16;
        size_t base = ex.gu_rel + (size_t)warp * IN;
        const uint8_t* cp = codes + (base >> 1);
        const __half* sp = scales + ex.gu_blk + (((size_t)warp * IN) >> 6);
        float acc = 0.0f;
        for (int j = lane; j < IN / 2; j += 32) {
            unsigned b = cp[j];
            float s = __half2float(sp[(2 * j) >> 6]);
            float w0 = __bfloat162float(__float2bfloat16(pl[b & 15u] * s));
            float w1 = __bfloat162float(__float2bfloat16(pl[b >> 4] * s));
            acc += w0 * __bfloat162float(x[2 * j]) + w1 * __bfloat162float(x[2 * j + 1]);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        if (lane == 0) out[(size_t)k * OUT + warp] = acc;
    }
}

// Down projection of the K experts, router-weighted sum and the residual: x_out[o] = x_mid[o] + sum_k w_k * (W_k a_k)[o]
__global__ void moe_dec_down_kernel(const DecExp* __restrict__ tab, int layer_base, const int* __restrict__ top_idx,
    const float* __restrict__ top_w, const __nv_bfloat16* __restrict__ a, const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales, const float* __restrict__ pal, const float* __restrict__ x_mid,
    float* __restrict__ x_out, int IN, int OUT, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= OUT) return;
    float total = 0.0f;
    for (int k = 0; k < K; k++) {
        DecExp ex = tab[layer_base + top_idx[k]];
        const float* pl = pal + (size_t)ex.dn_tid * 16;
        size_t base = ex.dn_rel + (size_t)warp * IN;
        const uint8_t* cp = codes + (base >> 1);
        const __half* sp = scales + ex.dn_blk + (((size_t)warp * IN) >> 6);
        const __nv_bfloat16* ak = a + (size_t)k * IN;
        float acc = 0.0f;
        for (int j = lane; j < IN / 2; j += 32) {
            unsigned b = cp[j];
            float s = __half2float(sp[(2 * j) >> 6]);
            float w0 = __bfloat162float(__float2bfloat16(pl[b & 15u] * s));
            float w1 = __bfloat162float(__float2bfloat16(pl[b >> 4] * s));
            acc += w0 * __bfloat162float(ak[2 * j]) + w1 * __bfloat162float(ak[2 * j + 1]);
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
        total += top_w[k] * acc;
    }
    if (lane == 0) x_out[warp] = x_mid[warp] + total;
}

static void forward_layer(int l, int B, int T, const uint16_t* d_idx, int track_stats, float* x_out, int skip_moe_experts) {
    int N = B * T, D = G.D, F = G.F, KN_D = G.KN_D, blk = 256;
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float)>>>(
        G.x_cur, get_w_bf16(G.off_ln1_w[l], G.blk_ln1_w[l], (size_t)D, G.w_stage_bf16), G.h1_bf16, G.inv1, N, D);
    CUDA_CHECK(cudaMemcpyAsync(G.x_mid, G.x_cur, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, 0));

    // 1. Fused Scoped Attention v2 + 2D Grid + Native WIPE (single D -> 2D GEMM!)
    linear_fwd_bf16_in(G.h1_bf16, G.off_mem_ug[l], G.blk_mem_ug[l], G.ug_a, N, D, 2 * D);
    if (g_dec.active)
        memory_decode_kernel<<<(D + blk - 1) / blk, blk>>>(G.ug_a, g_dec.mem + (size_t)l * D, G.m_a_bf16, D, g_dec.lt);
    else
    cosmic_memory_fwd_fused_kernel<<<(B * D + blk - 1) / blk, blk>>>(
        G.ug_a, G.m_a_bf16, track_stats ? G.d_wipes : NULL, B, T, D, LPOS());
    linear_fwd_bf16_in(G.m_a_bf16, G.off_mem_out[l], G.blk_mem_out[l], G.t3, N, D, D);
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk>>>(G.x_mid, G.t3, (size_t)N * D);

    // 2. Direct-Indexed Surgical knowledge.rs v2 Archive Pull (8,192 vocab in 16 KB SRAM!)
    linear_fwd_bf16_in(G.h1_bf16, G.off_kn_in[l], G.blk_kn_in[l], G.kn_r, N, D, KN_D);
    if (g_dec.active)
        knowledge_decode_kernel<<<1, KN_D>>>(g_dec.hist[0], g_dec.prev_tok, g_dec.lt, g_kn_legacy,
            g_dec.kp + (size_t)l * KN_MAX_VOCAB, g_dec.kh + (size_t)l * g_dec.T * KN_D, G.kn_r, G.kn_a_bf16, KN_D);
    if (g_dec.active && getenv("COSMIC_KN_OFF")) cudaMemsetAsync(G.kn_a_bf16, 0, (size_t)KN_D * sizeof(__nv_bfloat16)); // diagnostic: knowledge.rs recall output zeroed at inference (state still updated)
    if (g_dec.active) {}
    else
    knowledge_surgical_fwd_bf16_kernel<<<B, KN_D>>>(
        d_idx, G.kn_r, G.kn_a_bf16, track_stats ? G.d_recalls : NULL, B, T, KN_D, g_kn_legacy, LPOS());
    linear_fwd_bf16_in(G.kn_a_bf16, G.off_kn_out[l], G.blk_kn_out[l], G.t3, N, KN_D, D);
    add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk>>>(G.x_mid, G.t3, (size_t)N * D);

    // 2b. Cosmic Attention: M memory slots read & written by content (Cosmic V2, off when SLOTS_M = 0)
    if (G.SLOTS_M > 0) {
        int SM = G.SLOTS_M, SS = G.SLOTS_S, SP = G.SLOTS_P;
        linear_fwd_bf16_in(G.h1_bf16, G.off_sl_in[l], G.blk_sl_in[l], G.sl_proj, N, D, SP);
        cosmic_slots_fwd_kernel<<<B, 256, slots_smem_bytes(SM, SS)>>>(G.sl_proj, G.sl_r_bf16, NULL, G.sl_state, T, SM, SS, LPOS());
        linear_fwd_bf16_in(G.sl_r_bf16, G.off_sl_out[l], G.blk_sl_out[l], G.t3, N, SS, D);
        add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk>>>(G.x_mid, G.t3, (size_t)N * D);
    }

    // 3. SwiGLU Core (E=1 Dense OR E>1 Active-Brain Sparse MoE!)
    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float)>>>(
        G.x_mid, get_w_bf16(G.off_ln2_w[l], G.blk_ln2_w[l], (size_t)D, G.w_stage_bf16), G.h2_bf16, G.inv2, N, D);
    if (G.E == 1) {
        linear_fwd_bf16_in(G.h2_bf16, G.off_ffn_gu[l][0], G.blk_ffn_gu[l][0], G.gu_a, N, D, 2 * F);
        swiglu_fwd_bf16_kernel<<<((size_t)N * F + blk - 1) / blk, blk>>>(G.gu_a, G.silu_a_bf16, N, F);
        linear_fwd_bf16_in(G.silu_a_bf16, G.off_ffn_down[l][0], G.blk_ffn_down[l][0], x_out, N, F, D);
        add_inplace_kernel<<<((size_t)N * D + blk - 1) / blk, blk>>>(x_out, G.x_mid, (size_t)N * D);
    } else {
        int E = G.E, K = G.TOP_K;
        linear_fwd_bf16_in(G.h2_bf16, G.off_router[l], G.blk_router[l], G.moe_r_logits, N, D, E);
        CUDA_CHECK(cudaMemset(G.moe_exp_counts, 0, (size_t)E * sizeof(int)));
        moe_topk_route_kernel<<<(N + blk - 1) / blk, blk>>>(
            G.moe_r_logits, G.moe_top_idx, G.moe_top_w, G.moe_probs, G.moe_exp_counts, N, E, K,
            g_rbias_dev ? g_rbias_dev + (size_t)l * MAX_EXPERTS : NULL);
        if (g_route_cap)
            CUDA_CHECK(cudaMemcpyAsync(g_route_cap + (size_t)l * N * K, G.moe_top_idx, (size_t)N * K * sizeof(int), cudaMemcpyDeviceToDevice, 0));
        if (g_dec.active && g_dec.exp_tab && N == 1) { // Cosmic Inference Engine: fused 4-bit experts, no host sync
            moe_dec_gu_kernel<<<(2 * F * 32 + 255) / 256, 256>>>(g_dec.exp_tab, l * E, G.moe_top_idx, G.h2_bf16,
                G.sq_codes, G.w_scale, G.sq_pal, G.gu_a, D, 2 * F, K);
            swiglu_fwd_bf16_kernel<<<(K * F + 255) / 256, 256>>>(G.gu_a, G.silu_a_bf16, K, F);
            moe_dec_down_kernel<<<(D * 32 + 255) / 256, 256>>>(g_dec.exp_tab, l * E, G.moe_top_idx, G.moe_top_w,
                G.silu_a_bf16, G.sq_codes, G.w_scale, G.sq_pal, G.x_mid, x_out, F, D, K);
            return;
        }

        int *h_counts = G.h_moe_counts, *h_offsets = G.h_moe_offsets;
        if (g_moe_async) {
            // offsets on the GPU; the counts (needed on the host to size each expert's GEMMs) go to pinned RAM
            // asynchronously, and the host waits on them only after the dispatch build and residual copy are queued
            moe_offsets_scan_kernel<<<1, 1>>>(G.moe_exp_counts, G.moe_exp_offsets, G.moe_exp_cursors, E);
            CUDA_CHECK(cudaMemcpyAsync(h_counts, G.moe_exp_counts, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost, 0));
            CUDA_CHECK(cudaEventRecord(G.ev_moe, 0));
        } else {
            CUDA_CHECK(cudaMemcpy(h_counts, G.moe_exp_counts, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost));
            int off = 0;
            for (int e = 0; e < E; e++) { h_offsets[e] = off; off += h_counts[e]; }
            CUDA_CHECK(cudaMemcpy(G.moe_exp_offsets, h_offsets, (size_t)E * sizeof(int), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(G.moe_exp_cursors, 0, (size_t)E * sizeof(int)));
        }
        moe_build_dispatch_kernel<<<(N + blk - 1) / blk, blk>>>(
            G.moe_top_idx, G.moe_top_w, G.moe_exp_offsets, G.moe_exp_cursors,
            G.moe_disp_tok, G.moe_disp_w, G.moe_disp_kslot, N, K);
        if (!skip_moe_experts)
            CUDA_CHECK(cudaMemcpyAsync(x_out, G.x_mid, (size_t)N * D * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        if (g_moe_async) {
            CUDA_CHECK(cudaEventSynchronize(G.ev_moe));
            int off = 0;
            for (int e = 0; e < E; e++) { h_offsets[e] = off; off += h_counts[e]; }
        }

        if (!skip_moe_experts) {
            for (int e = 0; e < E; e++) {
                int M = h_counts[e];
                if (M == 0) continue;
                int e_off = h_offsets[e];
                moe_gather_bf16_kernel<<<((size_t)M * D + blk - 1) / blk, blk>>>(
                    G.h2_bf16, G.moe_disp_tok + e_off, G.moe_in_bf16, M, D);
                linear_fwd_bf16_in(G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
                swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk>>>(G.gu_a, G.silu_a_bf16, M, F);
                linear_fwd_bf16_in(G.silu_a_bf16, G.off_ffn_down[l][e], G.blk_ffn_down[l][e], G.moe_exp_out, M, F, D);
                moe_scatter_add_weighted_kernel<<<((size_t)M * D + blk - 1) / blk, blk>>>(
                    G.moe_exp_out, G.moe_disp_tok + e_off, G.moe_disp_w + e_off, x_out, M, D);
            }
        }
    }
}

static void forward_pass(int B, int T, const uint16_t* d_idx, int track_stats, int save_ckpts) {
    int N = B * T, D = G.D, blk = 256;
    rbias_ensure();
    size_t nd = (size_t)N * D;
    const __nv_bfloat16* w_emb = get_w_bf16(G.off_tok_emb, G.blk_tok_emb, (size_t)G.V * D, G.w_stage_bf16);
    const __nv_bfloat16* w_c5  = get_w_bf16(G.off_emb_conv5, G.blk_emb_conv5, (size_t)5 * D, G.w_stage2_bf16);
    emb_fwd_kernel<<<(int)((nd + blk - 1) / blk), blk>>>(d_idx, w_emb, w_c5, G.x_cur, B, T, D, LPOS());

    for (int l = 0; l < G.L; l++) {
        if (save_ckpts) fp32_to_bf16_kernel<<<(int)((nd + 255) / 256), 256>>>(G.x_cur, G.x_ckpt[l], nd);
        forward_layer(l, B, T, d_idx, track_stats, G.t4, 0);
        CUDA_CHECK(cudaMemcpyAsync(G.x_cur, G.t4, nd * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    }
    if (save_ckpts) fp32_to_bf16_kernel<<<(int)((nd + 255) / 256), 256>>>(G.x_cur, G.x_ckpt[G.L], nd);

    rmsnorm_fwd_bf16_kernel<<<N, 128, 128 * sizeof(float)>>>(
        G.x_cur, get_w_bf16(G.off_ln_f_w, G.blk_ln_f_w, (size_t)D, G.w_stage_bf16), G.h_final_bf16, G.inv_final, N, D);
    linear_fwd_bf16_in(G.h_final_bf16, G.off_lm_head, G.blk_lm_head, G.logits, N, D, G.V);
}

// ---------------------------------------------------------------------------
// Cosmic Quantization host side: per-tensor palette fit (Lloyd-Max on the INT8 master histogram) + re-encode
// ---------------------------------------------------------------------------
struct SqTensor { size_t off, blk, cnt; };
static std::vector<SqTensor> g_sq_tens; // index = sq_tid(off)

// 16 palette values (normalized units q / 127, sorted) minimizing the squared error over the histogram, and
// the INT8 -> code lookup table (nearest palette value, ties to the lower one).
static void sq_fit_palette(const unsigned long long* hist, float* pal, uint8_t* lut) {
    double w[256], x[256], tot = 0.0;
    for (int j = 0; j < 256; j++) { w[j] = (double)hist[j]; x[j] = (double)(j - 128) / 127.0; tot += w[j]; }
    double c[16];
    if (tot <= 0.0) {
        for (int k = 0; k < 16; k++) c[k] = -1.0 + 2.0 * k / 15.0;
    } else { // start at the 16 quantile midpoints, then Lloyd iterations (exact on 255 distinct values)
        double cum = 0.0; int k = 0;
        for (int j = 0; j < 256 && k < 16; j++) {
            cum += w[j];
            while (k < 16 && cum >= tot * (k + 0.5) / 16.0) c[k++] = x[j];
        }
        for (; k < 16; k++) c[k] = x[255];
        for (int it = 0; it < 100; it++) {
            for (int k2 = 1; k2 < 16; k2++) if (c[k2] <= c[k2 - 1]) c[k2] = c[k2 - 1] + 1.0 / 127.0;
            double sw[16] = {0}, sx[16] = {0};
            for (int j = 0; j < 256; j++) {
                if (w[j] == 0.0) continue;
                int b = 0; double bd = fabs(x[j] - c[0]);
                for (int k2 = 1; k2 < 16; k2++) { double d = fabs(x[j] - c[k2]); if (d < bd) { bd = d; b = k2; } }
                sw[b] += w[j]; sx[b] += w[j] * x[j];
            }
            double moved = 0.0;
            for (int k2 = 0; k2 < 16; k2++) if (sw[k2] > 0.0) { double nc = sx[k2] / sw[k2]; moved += fabs(nc - c[k2]); c[k2] = nc; }
            if (moved < 1e-9) break;
        }
        for (int k2 = 1; k2 < 16; k2++) if (c[k2] <= c[k2 - 1]) c[k2] = c[k2 - 1] + 1.0 / 127.0;
    }
    for (int k = 0; k < 16; k++) pal[k] = (float)c[k];
    for (int j = 0; j < 256; j++) {
        float xv = (float)(j - 128) / 127.0f;
        int b = 0; float bd = fabsf(xv - pal[0]);
        for (int k = 1; k < 16; k++) { float d = fabsf(xv - pal[k]); if (d < bd) { bd = d; b = k; } }
        lut[j] = (uint8_t)b;
    }
}

// Re-fit every expert tensor's palette from its INT8 master and re-encode all GPU codes. Runs at start-up,
// after a load and every --sq-refit optimizer steps (step boundary only: masters must be fully written back).
static void sq_refresh_all(void) {
    if (!G.use_sq) return;
    opt_drain();
    CUDA_CHECK(cudaDeviceSynchronize());
    int nt = G.sq_ntens;
    unsigned int* d_hist;
    CUDA_CHECK(cudaMalloc(&d_hist, (size_t)nt * 256 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_hist, 0, (size_t)nt * 256 * sizeof(unsigned int)));
    for (int t = 0; t < nt; t++) {
        const SqTensor& q = g_sq_tens[t];
        CUDA_CHECK(cudaMemcpyAsync(G.opt_w_i8_dev, G.params_i8 + (q.off - G.trunk_params), q.cnt, cudaMemcpyHostToDevice, 0));
        sq_hist_kernel<<<256, 256>>>(G.opt_w_i8_dev, q.cnt, d_hist + (size_t)t * 256);
    }
    std::vector<unsigned int> h((size_t)nt * 256);
    CUDA_CHECK(cudaMemcpy(h.data(), d_hist, h.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    cudaFree(d_hist);
    std::vector<float> pal((size_t)nt * 16);
    std::vector<uint8_t> lut((size_t)nt * 256);
    for (int t = 0; t < nt; t++) {
        unsigned long long hh[256];
        for (int j = 0; j < 256; j++) hh[j] = h[(size_t)t * 256 + j];
        sq_fit_palette(hh, pal.data() + (size_t)t * 16, lut.data() + (size_t)t * 256);
    }
    CUDA_CHECK(cudaMemcpy(G.sq_pal, pal.data(), pal.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.sq_lut, lut.data(), lut.size(), cudaMemcpyHostToDevice));
    for (int t = 0; t < nt; t++) {
        const SqTensor& q = g_sq_tens[t];
        size_t rel = q.off - G.trunk_params;
        CUDA_CHECK(cudaMemcpyAsync(G.opt_w_i8_dev, G.params_i8 + rel, q.cnt, cudaMemcpyHostToDevice, 0));
        sq_encode_kernel<<<(unsigned int)((q.cnt / 2 + 256) / 256), 256>>>(G.opt_w_i8_dev, G.sq_lut + (size_t)t * 256, G.sq_codes + rel / 2, q.cnt);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// Extern "C" Rust FFI Exports
// ---------------------------------------------------------------------------
#define REG_W(off_var, blk_var, cnt_expr) do { \
    size_t _c = (size_t)(cnt_expr);            \
    off_var = p_off; p_off += _c;              \
    blk_var = b_off; b_off += (_c + VOPT_BLK - 1) / VOPT_BLK; \
    if (_c > max_w) max_w = _c;                \
} while(0)

#define ALLOC_A(p, c) do { size_t _c=(size_t)(c); p=ac; ac+=_c; } while(0)
#define ALLOC_B(p, c) do { size_t _c=(size_t)(c); p=ab; ab+=_c; } while(0)

extern "C" {

EXPORT void cosmic_gpu_free(void) {
    if (G.cublas) { cublasDestroy(G.cublas); G.cublas = NULL; }
    if (G.sl_proj)  { cudaFree(G.sl_proj);  G.sl_proj = NULL; }
    if (G.sl_dproj) { cudaFree(G.sl_dproj); G.sl_dproj = NULL; }
    if (G.sl_state) { cudaFree(G.sl_state); G.sl_state = NULL; }
    if (G.sl_dstate){ cudaFree(G.sl_dstate);G.sl_dstate = NULL; }
    if (G.sl_snap)  { cudaFree(G.sl_snap);  G.sl_snap = NULL; }
    if (G.sl_cbuf)  { cudaFree(G.sl_cbuf);  G.sl_cbuf = NULL; }
    if (G.sl_r_bf16){ cudaFree(G.sl_r_bf16);G.sl_r_bf16 = NULL; }
    if (G.params_bf16) { cudaFree(G.params_bf16); G.params_bf16 = NULL; }
    if (G.params_i8) {
        if (G.use_sq) { if (G.sq_master_pageable) free(G.params_i8); else cudaFreeHost(G.params_i8); }
        else cudaFree(G.params_i8);
        G.params_i8 = NULL; G.sq_master_pageable = 0;
    }
    if (G.sq_codes) { cudaFree(G.sq_codes); G.sq_codes = NULL; }
    if (G.sq_pal) { cudaFree(G.sq_pal); G.sq_pal = NULL; }
    if (G.sq_lut) { cudaFree(G.sq_lut); G.sq_lut = NULL; }
    if (G.opt_w_i8_dev) { cudaFree(G.opt_w_i8_dev); G.opt_w_i8_dev = NULL; }
    if (G.w_scale) { cudaFree(G.w_scale); G.w_scale = NULL; }
    if (G.w_stage_bf16) { cudaFree(G.w_stage_bf16); G.w_stage_bf16 = NULL; }
    if (G.w_stage2_bf16) { cudaFree(G.w_stage2_bf16); G.w_stage2_bf16 = NULL; }
    if (G.use_pinned_opt) {
        if (G.m_i8) { cudaFreeHost(G.m_i8); G.m_i8 = NULL; }
        if (G.m_scale) { cudaFreeHost(G.m_scale); G.m_scale = NULL; }
        if (G.v_rms) { cudaFreeHost(G.v_rms); G.v_rms = NULL; }
    } else {
        if (G.m_i8) { cudaFree(G.m_i8); G.m_i8 = NULL; }
        if (G.m_scale) { cudaFree(G.m_scale); G.m_scale = NULL; }
        if (G.v_rms) { cudaFree(G.v_rms); G.v_rms = NULL; }
    }
    if (G.opt_m_i8_dev) { cudaFree(G.opt_m_i8_dev); G.opt_m_i8_dev = NULL; }
    if (G.s_h2d) {
        cudaStreamSynchronize(G.s_h2d); cudaStreamSynchronize(G.s_d2h);
        cudaStreamDestroy(G.s_h2d); cudaStreamDestroy(G.s_d2h); G.s_h2d = G.s_d2h = NULL;
        for (int k = 0; k < 2; k++) { cudaEventDestroy(G.ev_in[k]); cudaEventDestroy(G.ev_done[k]); cudaEventDestroy(G.ev_free[k]); }
    }
    if (G.opt_m_scale_dev) { cudaFree(G.opt_m_scale_dev); G.opt_m_scale_dev = NULL; }
    if (G.opt_v_rms_dev) { cudaFree(G.opt_v_rms_dev); G.opt_v_rms_dev = NULL; }
    if (G.grad_scratch) { cudaFree(G.grad_scratch); G.grad_scratch = NULL; }
    if (G.x_ckpt_buf) { cudaFree(G.x_ckpt_buf); G.x_ckpt_buf = NULL; }
    if (G.act_buf) { cudaFree(G.act_buf); G.act_buf = NULL; }
    if (G.act_bf16_buf) { cudaFree(G.act_bf16_buf); G.act_bf16_buf = NULL; }
    if (G.moe_r_logits) { cudaFree(G.moe_r_logits); G.moe_r_logits = NULL; }
    if (G.moe_probs) { cudaFree(G.moe_probs); G.moe_probs = NULL; }
    if (G.moe_top_w) { cudaFree(G.moe_top_w); G.moe_top_w = NULL; }
    if (G.moe_d_top_w) { cudaFree(G.moe_d_top_w); G.moe_d_top_w = NULL; }
    if (G.moe_d_r_logits) { cudaFree(G.moe_d_r_logits); G.moe_d_r_logits = NULL; }
    if (G.moe_disp_w) { cudaFree(G.moe_disp_w); G.moe_disp_w = NULL; }
    if (G.moe_top_idx) { cudaFree(G.moe_top_idx); G.moe_top_idx = NULL; }
    if (G.moe_exp_counts) { cudaFree(G.moe_exp_counts); G.moe_exp_counts = NULL; }
    if (G.h_moe_counts) { cudaFreeHost(G.h_moe_counts); G.h_moe_counts = NULL; cudaEventDestroy(G.ev_moe); }
    if (G.moe_exp_offsets) { cudaFree(G.moe_exp_offsets); G.moe_exp_offsets = NULL; }
    if (G.moe_exp_cursors) { cudaFree(G.moe_exp_cursors); G.moe_exp_cursors = NULL; }
    if (G.moe_disp_tok) { cudaFree(G.moe_disp_tok); G.moe_disp_tok = NULL; }
    if (G.moe_disp_kslot) { cudaFree(G.moe_disp_kslot); G.moe_disp_kslot = NULL; }
    if (G.moe_in_bf16) { cudaFree(G.moe_in_bf16); G.moe_in_bf16 = NULL; }
    if (G.moe_exp_out) { cudaFree(G.moe_exp_out); G.moe_exp_out = NULL; }
    if (G.moe_d_in) { cudaFree(G.moe_d_in); G.moe_d_in = NULL; }
    if (G.d_loss) { cudaFree(G.d_loss); G.d_loss = NULL; }
    if (G.d_recalls) { cudaFree(G.d_recalls); G.d_recalls = NULL; }
    if (G.d_wipes) { cudaFree(G.d_wipes); G.d_wipes = NULL; }
    if (G.d_idx) { cudaFree(G.d_idx); G.d_idx = NULL; }
    if (G.d_lpos) { cudaFree(G.d_lpos); G.d_lpos = NULL; }
    G.pack_on = 0;
    if (G.d_tgt) { cudaFree(G.d_tgt); G.d_tgt = NULL; }
}

EXPORT uint64_t cosmic_gpu_init(
    int V, int B, int T, int L, int D, int F, int KN_D,
    int E, int TOP_K,
    int use_int8_w, int use_pinned_opt,
    double* out_vram_mb, double* out_opt_mb, uint64_t* out_active_params
) {
    cosmic_gpu_free();
    memset(&G, 0, sizeof(G));
    g_kn_legacy = 0; // fresh models use the fixed induction lookup (loading an old checkpoint switches to legacy)
    if (L > MAX_LAYERS) { fprintf(stderr, "L > MAX_LAYERS\n"); exit(1); }
    if (E < 1 || E > MAX_EXPERTS) { fprintf(stderr, "E out of range [1..%d]\n", MAX_EXPERTS); exit(1); }
    if (TOP_K < 1 || TOP_K > E) TOP_K = (E >= 2) ? 2 : 1;
    if (V > KN_MAX_VOCAB) { fprintf(stderr, "V > KN_MAX_VOCAB (%d)\n", KN_MAX_VOCAB); exit(1); }
    if (T > 32767) { fprintf(stderr, "T > 32767 (knowledge.rs stores int16 positions)\n"); exit(1); }

    G.V = V; G.B = B; G.T = T; G.L = L; G.D = D; G.F = F; G.KN_D = KN_D;
    G.E = E; G.TOP_K = TOP_K; G.step = 0;
    G.SLOTS_M = g_slots_m; G.SLOTS_S = g_slots_s; G.SLOTS_P = 3 * g_slots_s + 1 + g_slots_m;
    int SM = G.SLOTS_M, SS = G.SLOTS_S, SP = G.SLOTS_P;
    G.use_int8_w = use_int8_w ? 1 : 0;
    G.use_pinned_opt = use_pinned_opt ? 1 : 0;
    G.use_sq = g_sq;
    if (G.use_sq && (!G.use_int8_w || !G.use_pinned_opt)) {
        fprintf(stderr, "[FATAL] --cq needs --int8-weights and --pinned-opt (on by default with CQ)\n"); exit(1);
    }
    if (G.use_sq && (D % VOPT_BLK || F % VOPT_BLK)) { fprintf(stderr, "[FATAL] --cq needs D and F to be multiples of 64\n"); exit(1); }
    int N = B * T;
    CUBLAS_CHECK(cublasCreate(&G.cublas));
    CUBLAS_CHECK(cublasSetMathMode(G.cublas, CUBLAS_DEFAULT_MATH));

    // Register ALL shared trunk tensors FIRST (contiguous [0 .. trunk_params), always BF16-SR!)
    size_t p_off = 0, b_off = 0, max_w = 0, active_p = 0;
    REG_W(G.off_tok_emb,   G.blk_tok_emb,   (size_t)V * D); active_p += (size_t)V * D;
    REG_W(G.off_emb_conv5, G.blk_emb_conv5, (size_t)5 * D); active_p += (size_t)5 * D;
    for (int l = 0; l < L; l++) {
        REG_W(G.off_ln1_w[l],   G.blk_ln1_w[l],   (size_t)D);          active_p += (size_t)D;
        REG_W(G.off_mem_ug[l],  G.blk_mem_ug[l],  (size_t)D * (2 * D));active_p += (size_t)D * (2 * D);
        REG_W(G.off_mem_out[l], G.blk_mem_out[l], (size_t)D * D);      active_p += (size_t)D * D;
        REG_W(G.off_kn_in[l],   G.blk_kn_in[l],   (size_t)D * KN_D);   active_p += (size_t)D * KN_D;
        REG_W(G.off_kn_out[l],  G.blk_kn_out[l],  (size_t)KN_D * D);   active_p += (size_t)KN_D * D;
        if (SM > 0) {
            REG_W(G.off_sl_in[l],  G.blk_sl_in[l],  (size_t)D * SP);  active_p += (size_t)D * SP;
            REG_W(G.off_sl_out[l], G.blk_sl_out[l], (size_t)SS * D);  active_p += (size_t)SS * D;
        }
        REG_W(G.off_ln2_w[l],   G.blk_ln2_w[l],   (size_t)D);          active_p += (size_t)D;
        if (E > 1) {
            REG_W(G.off_router[l], G.blk_router[l], (size_t)D * E);    active_p += (size_t)D * E;
        }
    }
    REG_W(G.off_ln_f_w,  G.blk_ln_f_w,  (size_t)D);     active_p += (size_t)D;
    REG_W(G.off_lm_head, G.blk_lm_head, (size_t)D * V); active_p += (size_t)D * V;
    G.trunk_params = p_off;
    G.trunk_blocks = b_off;

    // Register ALL Expert FFN tensors SECOND ([trunk_params .. num_params): Block-64 INT8-SR when use_int8_w=1!)
    for (int l = 0; l < L; l++) {
        for (int e = 0; e < E; e++) {
            REG_W(G.off_ffn_gu[l][e],   G.blk_ffn_gu[l][e],   (size_t)D * (2 * F));
            REG_W(G.off_ffn_down[l][e], G.blk_ffn_down[l][e], (size_t)F * D);
        }
        active_p += (size_t)TOP_K * ((size_t)D * (2 * F) + (size_t)F * D);
    }
    G.num_params = p_off;
    G.active_params = active_p;
    G.num_blocks = b_off;
    G.expert_params = p_off - G.trunk_params;
    G.expert_blocks = b_off - G.trunk_blocks;
    G.max_w_elems = max_w;
    G.max_w_blks = (max_w + VOPT_BLK - 1) / VOPT_BLK;
    G.grad_scratch_elems = max_w;
    g_sq_tens.clear();
    for (int l = 0; l < L; l++)
        for (int e = 0; e < E; e++) {
            g_sq_tens.push_back({G.off_ffn_gu[l][e],   G.blk_ffn_gu[l][e],   (size_t)D * (2 * F)});
            g_sq_tens.push_back({G.off_ffn_down[l][e], G.blk_ffn_down[l][e], (size_t)F * D});
        }
    G.sq_ntens = (int)g_sq_tens.size();

    // 1. Allocate Weights: Hybrid BF16 Trunk + Block-64 INT8-SR Experts (1.03 B/p on ~96% of 4B!)
    if (G.use_int8_w) {
        CUDA_CHECK(cudaMalloc(&G.params_bf16,   G.trunk_params * sizeof(__nv_bfloat16)));
        if (G.use_sq) { // 4-bit codes + palettes on the GPU; the INT8 masters are allocated after the momentum
            CUDA_CHECK(cudaMalloc(&G.sq_codes, G.expert_params / 2 + 1));
            CUDA_CHECK(cudaMalloc(&G.sq_pal,   (size_t)G.sq_ntens * 16 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&G.sq_lut,   (size_t)G.sq_ntens * 256));
        } else {
            CUDA_CHECK(cudaMalloc(&G.params_i8, G.expert_params * sizeof(int8_t)));
        }
        CUDA_CHECK(cudaMalloc(&G.w_scale,       G.expert_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&G.w_stage_bf16,  max_w * sizeof(__nv_bfloat16)));
    } else {
        CUDA_CHECK(cudaMalloc(&G.params_bf16,   p_off * sizeof(__nv_bfloat16)));
    }

    // Cosmic Optimizer v4 (1.0625 B/param): GPU VRAM OR Pinned System RAM!
    if (G.use_pinned_opt) {
        CUDA_CHECK(cudaMallocHost(&G.m_i8,    MB(p_off) + 1));
        CUDA_CHECK(cudaMallocHost(&G.m_scale, b_off * sizeof(__half)));
        CUDA_CHECK(cudaMallocHost(&G.v_rms,   b_off * sizeof(__half)));
        memset(G.m_i8,    0, MB(p_off) + 1);
        memset(G.m_scale, 0, b_off * sizeof(__half));
        memset(G.v_rms,   0, b_off * sizeof(__half));
        CUDA_CHECK(cudaMalloc(&G.opt_m_i8_dev,    G.max_w_blks * VOPT_BLK * sizeof(int8_t)));
        if (G.use_sq) CUDA_CHECK(cudaMalloc(&G.opt_w_i8_dev, G.max_w_blks * VOPT_BLK * sizeof(int8_t)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&G.s_h2d, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&G.s_d2h, cudaStreamNonBlocking));
        for (int k = 0; k < 2; k++) {
            CUDA_CHECK(cudaEventCreateWithFlags(&G.ev_in[k], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&G.ev_done[k], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&G.ev_free[k], cudaEventDisableTiming));
        }
        G.opt_slot = 0;
        // CQ masters: pinned RAM if the page-locked budget allows (Windows lets CUDA lock only ~half of physical
        // RAM, ~7.5 GB on gpupc), else ordinary pageable RAM. Masters only cross PCIe on the last micro-step and
        // every access is a host-side copy (never a zero-copy kernel read), so pageable works, just with less
        // copy/compute overlap. Momentum (touched every micro-step) gets the pinned budget first.
        if (G.use_sq) {
            size_t mbytes = G.expert_params * sizeof(int8_t);
            if (cudaMallocHost(&G.params_i8, mbytes) != cudaSuccess) {
                cudaGetLastError();
                G.params_i8 = (int8_t*)malloc(mbytes);
                if (!G.params_i8) { fprintf(stderr, "[FATAL] cannot allocate %.1f MB of CQ masters\n", mbytes / 1048576.0); exit(1); }
                G.sq_master_pageable = 1;
                printf("  [CQ] page-locked RAM budget full: INT8 masters (%.1f MB) in pageable RAM (slower last micro-step)\n", mbytes / 1048576.0);
            }
        }
        CUDA_CHECK(cudaMalloc(&G.opt_m_scale_dev, G.max_w_blks * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&G.opt_v_rms_dev,   G.max_w_blks * sizeof(__half)));
    } else {
        CUDA_CHECK(cudaMalloc(&G.m_i8,        MB(p_off) + 1));
        CUDA_CHECK(cudaMalloc(&G.m_scale,     b_off * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&G.v_rms,       b_off * sizeof(__half)));
        CUDA_CHECK(cudaMemset(G.m_i8,    0,   MB(p_off) + 1));
        CUDA_CHECK(cudaMemset(G.m_scale, 0,   b_off * sizeof(__half)));
        CUDA_CHECK(cudaMemset(G.v_rms,   0,   b_off * sizeof(__half)));
    }

    // 2. Single reusable scratch gradient buffer
    CUDA_CHECK(cudaMalloc(&G.grad_scratch, max_w * sizeof(float)));

    // Stream-initialize weights per tensor (works identically for BF16 and Block-64 INT8!)
    __nv_bfloat16* hc = (__nv_bfloat16*)malloc(max_w * sizeof(__nv_bfloat16));
    float std_base = 0.02f;
    float rstd = 0.02f / sqrtf(2.0f * (float)L);
    auto init_tensor = [&](size_t off, size_t blk, size_t cnt, int is_const, float val_or_std) {
        if (is_const) {
            for (size_t i = 0; i < cnt; i++) hc[i] = __float2bfloat16(val_or_std);
        } else {
            for (size_t i = 0; i < cnt; i++) hc[i] = __float2bfloat16(rand_normal(val_or_std));
        }
        if (G.use_int8_w && off >= G.trunk_params) {
            CUDA_CHECK(cudaMemcpy(G.w_stage_bf16, hc, cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            size_t nblk = (cnt + VOPT_BLK - 1) / VOPT_BLK;
            int8_t* dst = G.use_sq ? G.opt_w_i8_dev : G.params_i8 + (off - G.trunk_params);
            quantize_bf16_to_block64_i8_kernel<<<(unsigned int)nblk, VOPT_BLK>>>(
                G.w_stage_bf16, dst, G.w_scale + (blk - G.trunk_blocks), cnt);
            if (G.use_sq) CUDA_CHECK(cudaMemcpy(G.params_i8 + (off - G.trunk_params), dst, cnt, cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(G.params_bf16 + off, hc, cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
    };
    init_tensor(G.off_tok_emb, G.blk_tok_emb, (size_t)V * D, 0, std_base);
    // emb_conv5: k=0 is 1.0, k=1..4 is normal(0.05) (always in BF16 trunk!)
    for (size_t i = 0; i < (size_t)5 * D; i++) hc[i] = __float2bfloat16((i < (size_t)D) ? 1.0f : rand_normal(0.05f));
    CUDA_CHECK(cudaMemcpy(G.params_bf16 + G.off_emb_conv5, hc, (size_t)5 * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (int l = 0; l < L; l++) {
        init_tensor(G.off_ln1_w[l],   G.blk_ln1_w[l],   (size_t)D,          1, 1.0f);
        init_tensor(G.off_mem_ug[l],  G.blk_mem_ug[l],  (size_t)D * (2 * D),0, std_base);
        init_tensor(G.off_mem_out[l], G.blk_mem_out[l], (size_t)D * D,      0, rstd);
        init_tensor(G.off_kn_in[l],   G.blk_kn_in[l],   (size_t)D * KN_D,   0, std_base);
        init_tensor(G.off_kn_out[l],  G.blk_kn_out[l],  (size_t)KN_D * D,   0, rstd);
        if (SM > 0) {
            init_tensor(G.off_sl_in[l],  G.blk_sl_in[l],  (size_t)D * SP, 0, std_base);
            init_tensor(G.off_sl_out[l], G.blk_sl_out[l], (size_t)SS * D, 0, rstd);
        }
        init_tensor(G.off_ln2_w[l],   G.blk_ln2_w[l],   (size_t)D,          1, 1.0f);
        if (E > 1) init_tensor(G.off_router[l], G.blk_router[l], (size_t)D * E, 0, 0.01f);
        for (int e = 0; e < E; e++) {
            init_tensor(G.off_ffn_gu[l][e],   G.blk_ffn_gu[l][e],   (size_t)D * (2 * F), 0, std_base);
            init_tensor(G.off_ffn_down[l][e], G.blk_ffn_down[l][e], (size_t)F * D,       0, rstd);
        }
    }
    init_tensor(G.off_ln_f_w,  G.blk_ln_f_w,  (size_t)D,     1, 1.0f);
    init_tensor(G.off_lm_head, G.blk_lm_head, (size_t)D * V, 0, std_base);
    free(hc);
    if (G.use_sq) {
        sq_refresh_all();
        printf("  [CQ] Cosmic Quantization: FFN/experts on the GPU as 4-bit palette codes (%.1f MB codes + %.1f MB scales, %d palettes) | INT8 masters in %s RAM (%.1f MB)\n",
            (G.expert_params / 2) / 1048576.0, G.expert_blocks * 2 / 1048576.0, G.sq_ntens,
            G.sq_master_pageable ? "pageable" : "pinned", G.expert_params / 1048576.0);
        fflush(stdout);
    }

    // 3. BF16 Layer Checkpoints
    size_t ckpt_elems = (size_t)(L + 1) * N * D;
    CUDA_CHECK(cudaMalloc(&G.x_ckpt_buf, ckpt_elems * sizeof(__nv_bfloat16)));
    for (int l = 0; l <= L; l++) G.x_ckpt[l] = G.x_ckpt_buf + (size_t)l * N * D;

    // 4. Lean FP32 Residual + BF16 GEMM Activation Workspace (cuts memory traffic in half!)
    size_t max_gu = (size_t)N * (2 * F);
    if (2ULL * N * D > max_gu) max_gu = 2ULL * N * D;
    size_t af = 0;
    af += 2ULL * N * D + 2ULL * N + 2ULL * N * D + (size_t)N * KN_D + (size_t)N * (2 * F);
    af += (size_t)N + (size_t)N * V;
    af += (size_t)N * D + (size_t)N * V + 2ULL * max_gu + 2ULL * N * D;
    CUDA_CHECK(cudaMalloc(&G.act_buf, af * sizeof(float)));
    float* ac = G.act_buf;
    ALLOC_A(G.x_cur, (size_t)N * D);
    ALLOC_A(G.inv1,  (size_t)N);
    ALLOC_A(G.ug_a,  (size_t)N * (2 * D));
    ALLOC_A(G.kn_r,  (size_t)N * KN_D);
    ALLOC_A(G.x_mid, (size_t)N * D);
    ALLOC_A(G.inv2,  (size_t)N);
    ALLOC_A(G.gu_a,  (size_t)N * (2 * F));
    ALLOC_A(G.inv_final, (size_t)N);
    ALLOC_A(G.logits, (size_t)N * V);
    ALLOC_A(G.dx, (size_t)N * D);
    ALLOC_A(G.dlogits, (size_t)N * V);
    ALLOC_A(G.t1, max_gu);
    ALLOC_A(G.t2, max_gu);
    ALLOC_A(G.t3, (size_t)N * D);
    ALLOC_A(G.t4, (size_t)N * D);

    size_t max_gemm_act = max_gu;
    if ((size_t)N * V > max_gemm_act) max_gemm_act = (size_t)N * V;
    if ((size_t)N * D > max_gemm_act) max_gemm_act = (size_t)N * D;
    size_t bf = 4ULL * N * D + (size_t)N * KN_D + (size_t)N * F + 2ULL * max_gemm_act;
    CUDA_CHECK(cudaMalloc(&G.act_bf16_buf, bf * sizeof(__nv_bfloat16)));
    __nv_bfloat16* ab = G.act_bf16_buf;
    ALLOC_B(G.h1_bf16,      (size_t)N * D);
    ALLOC_B(G.m_a_bf16,     (size_t)N * D);
    ALLOC_B(G.kn_a_bf16,    (size_t)N * KN_D);
    ALLOC_B(G.h2_bf16,      (size_t)N * D);
    ALLOC_B(G.silu_a_bf16,  (size_t)N * F);
    ALLOC_B(G.h_final_bf16, (size_t)N * D);
    ALLOC_B(G.gemm_a_bf16,  max_gemm_act);
    ALLOC_B(G.gemm_b_bf16,  max_gemm_act);

    // 5. Sparse MoE buffers (only when E > 1)
    if (E > 1) {
        CUDA_CHECK(cudaMalloc(&G.moe_r_logits,   (size_t)N * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_probs,      (size_t)N * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_top_w,      (size_t)N * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_d_top_w,    (size_t)N * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_d_r_logits, (size_t)N * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_w,     (size_t)N * TOP_K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_top_idx,    (size_t)N * TOP_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_exp_counts, (size_t)E * sizeof(int)));
        CUDA_CHECK(cudaMallocHost(&G.h_moe_counts, MAX_EXPERTS * sizeof(int)));
        CUDA_CHECK(cudaEventCreateWithFlags(&G.ev_moe, cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc(&G.moe_exp_offsets,(size_t)E * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_exp_cursors,(size_t)E * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_tok,   (size_t)N * TOP_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_disp_kslot, (size_t)N * TOP_K * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&G.moe_in_bf16,    (size_t)N * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&G.moe_exp_out,    (size_t)N * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.moe_d_in,       (size_t)N * D * sizeof(float)));
    }

    if (SM > 0) {
        size_t MS2 = 2ULL * SM * SS;
        int nch = (T + SLOT_CHUNK - 1) / SLOT_CHUNK;
        CUDA_CHECK(cudaMalloc(&G.sl_proj,   (size_t)N * SP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_dproj,  (size_t)N * SP * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_state,  (size_t)B * MS2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_dstate, (size_t)B * MS2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_snap,   (size_t)B * nch * MS2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_cbuf,   (size_t)B * SLOT_CHUNK * MS2 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&G.sl_r_bf16, (size_t)N * SS * sizeof(__nv_bfloat16)));
    }

    CUDA_CHECK(cudaMalloc(&G.d_loss, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&G.d_recalls, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&G.d_wipes, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&G.d_idx, (size_t)N * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&G.d_lpos, (size_t)N * sizeof(uint16_t)));
    G.pack_on = 0;
    CUDA_CHECK(cudaMalloc(&G.d_tgt, (size_t)N * sizeof(uint16_t)));

    size_t fm = 0, tm = 0;
    CUDA_CHECK(cudaMemGetInfo(&fm, &tm));
    if (out_vram_mb) *out_vram_mb = (double)(tm - fm) / (1024.0 * 1024.0);
    if (out_opt_mb)  *out_opt_mb  = (double)(MB(p_off) + 2 * b_off * sizeof(__half)) / (1024.0 * 1024.0);
    if (out_active_params) *out_active_params = (uint64_t)active_p;
    return (uint64_t)p_off;
}

EXPORT void cosmic_gpu_causality_qa(float* out_past_diff, float* out_fut_diff) {
    int B = 1, T = G.T, N = B * T, V = G.V;
    uint16_t* h_idx = (uint16_t*)malloc((size_t)N * sizeof(uint16_t));
    for (int i = 0; i < N; i++) h_idx[i] = (uint16_t)(xorshift64() % V);
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    g_qa_deterministic = 1;
    forward_pass(B, T, G.d_idx, 0, 0);
    float* l1 = (float*)malloc((size_t)T * V * sizeof(float));
    float* l2 = (float*)malloc((size_t)T * V * sizeof(float));
    CUDA_CHECK(cudaMemcpy(l1, G.logits, (size_t)T * V * sizeof(float), cudaMemcpyDeviceToHost));

    int split = T / 2;
    for (int b = 0; b < B; b++)
        for (int t = split; t < T; t++)
            h_idx[b * T + t] = (uint16_t)((h_idx[b * T + t] + 17) % V);
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    forward_pass(B, T, G.d_idx, 0, 0);
    g_qa_deterministic = 0;
    CUDA_CHECK(cudaMemcpy(l2, G.logits, (size_t)T * V * sizeof(float), cudaMemcpyDeviceToHost));

    float pd = 0.0f, fd = 0.0f;
    for (int t = 0; t < split; t++)
        for (int v = 0; v < V; v++) pd = fmaxf(pd, fabsf(l1[t * V + v] - l2[t * V + v]));
    for (int t = split; t < T; t++)
        for (int v = 0; v < V; v++) fd = fmaxf(fd, fabsf(l1[t * V + v] - l2[t * V + v]));
    free(h_idx); free(l1); free(l2);
    *out_past_diff = pd;
    *out_fut_diff = fd;
}

// knowledge.rs lookup mode: 0 = induction (fixed, default for new models), 1 = legacy (pre-fix).
EXPORT void cosmic_gpu_set_kn_legacy(int legacy) { g_kn_legacy = legacy ? 1 : 0; }
EXPORT int cosmic_gpu_get_kn_legacy(void) { return g_kn_legacy; }

// Cosmic Attention slot count M (0 = off, exact v0.7 model) and slot width S. Call BEFORE cosmic_gpu_init.
EXPORT void cosmic_gpu_set_slots(int m, int s) {
    g_slots_m = m > 0 ? m : 0;
    g_slots_s = s > 0 ? s : 64;
}

// CPU reference of the Cosmic Attention forward (one sequence), used by the self-test.
static void slots_ref_fwd(const double* proj, double* r, int T, int M, int S) {
    int P = 3 * S + 1 + M;
    double c = 1.0 / sqrt((double)S);
    double* K = (double*)calloc((size_t)M * S, sizeof(double));
    double* V = (double*)calloc((size_t)M * S, sizeof(double));
    double* p = (double*)malloc(M * sizeof(double));
    double* a = (double*)malloc(M * sizeof(double));
    for (int t = 0; t < T; t++) {
        const double* pt = proj + (size_t)t * P;
        double mx = -1e300;
        for (int i = 0; i < M; i++) { double s = 0; for (int k = 0; k < S; k++) s += pt[k] * K[(size_t)i * S + k]; p[i] = s * c; mx = fmax(mx, p[i]); }
        double sum = 0; for (int i = 0; i < M; i++) { p[i] = exp(p[i] - mx); sum += p[i]; }
        for (int i = 0; i < M; i++) p[i] /= sum;
        for (int k = 0; k < S; k++) { double acc = 0; for (int i = 0; i < M; i++) acc += p[i] * V[(size_t)i * S + k]; r[(size_t)t * S + k] = acc; }
        double g = 1.0 / (1.0 + exp(-pt[3 * S]));
        mx = -1e300; for (int i = 0; i < M; i++) mx = fmax(mx, pt[3 * S + 1 + i]);
        sum = 0; for (int i = 0; i < M; i++) { a[i] = exp(pt[3 * S + 1 + i] - mx); sum += a[i]; }
        for (int i = 0; i < M; i++) a[i] = g * a[i] / sum;
        for (int i = 0; i < M; i++) for (int k = 0; k < S; k++) {
            size_t e = (size_t)i * S + k;
            K[e] += a[i] * (pt[S + k] - K[e]);
            V[e] += a[i] * (pt[2 * S + k] - V[e]);
        }
    }
    free(K); free(V); free(p); free(a);
}

// Self-test of the Cosmic Attention CUDA kernels: forward vs the CPU reference, and backward vs
// central finite differences of the CPU reference (loss = sum r * R for a fixed random R).
// T spans several SLOT_CHUNKs plus a partial one, so the chunked replay is exercised.
// Returns the number of failed checks (0 = pass).
EXPORT int cosmic_gpu_slots_selftest(int M, int S, float* out_fwd_err, float* out_bwd_err) {
    const int B = 2, T = 3 * SLOT_CHUNK + 11;
    int P = 3 * S + 1 + M, nch = (T + SLOT_CHUNK - 1) / SLOT_CHUNK;
    size_t N = (size_t)B * T, MS2 = 2ULL * M * S;
    float* h_proj = (float*)malloc(N * P * sizeof(float));
    float* h_R = (float*)malloc(N * S * sizeof(float));
    for (size_t i = 0; i < N * P; i++) h_proj[i] = rand_normal(1.0f);
    for (size_t i = 0; i < N * S; i++) h_R[i] = rand_normal(1.0f);
    float *d_proj, *d_r, *d_R, *d_dproj, *d_state, *d_dstate, *d_snap, *d_cbuf;
    CUDA_CHECK(cudaMalloc(&d_proj, N * P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dproj, N * P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r, N * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R, N * S * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, B * MS2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dstate, B * MS2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_snap, (size_t)B * nch * MS2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cbuf, (size_t)B * SLOT_CHUNK * MS2 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_proj, h_proj, N * P * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R, h_R, N * S * sizeof(float), cudaMemcpyHostToDevice));
    cosmic_slots_fwd_kernel<<<B, 256, slots_smem_bytes(M, S)>>>(d_proj, NULL, d_r, d_state, T, M, S, NULL);
    cosmic_slots_bwd_kernel<<<B, 256, slots_smem_bytes(M, S)>>>(d_proj, d_R, d_dproj, d_state, d_dstate, d_snap, d_cbuf, T, M, S, NULL);
    CUDA_CHECK(cudaDeviceSynchronize());
    float* h_r = (float*)malloc(N * S * sizeof(float));
    float* h_dproj = (float*)malloc(N * P * sizeof(float));
    CUDA_CHECK(cudaMemcpy(h_r, d_r, N * S * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_dproj, d_dproj, N * P * sizeof(float), cudaMemcpyDeviceToHost));

    int fails = 0;
    double max_fwd = 0.0, max_bwd = 0.0;
    double* dp = (double*)malloc((size_t)T * P * sizeof(double));
    double* rr = (double*)malloc((size_t)T * S * sizeof(double));
    for (int b = 0; b < B; b++) {
        for (size_t i = 0; i < (size_t)T * P; i++) dp[i] = h_proj[(size_t)b * T * P + i];
        slots_ref_fwd(dp, rr, T, M, S);
        for (size_t i = 0; i < (size_t)T * S; i++) {
            double e = fabs(rr[i] - h_r[(size_t)b * T * S + i]);
            max_fwd = fmax(max_fwd, e);
            if (e > 1e-3 * (1.0 + fabs(rr[i]))) fails++;
        }
        // finite differences on a spread of entries (every field of p: q, kw, vw, z, addr), early and late t
        for (int trial = 0; trial < 48; trial++) {
            int t = (trial * 37) % T, f = (trial * 53 + b * 7) % P;
            size_t idx = (size_t)t * P + f;
            double h = 1e-4, orig = dp[idx], lp = 0, lm = 0;
            dp[idx] = orig + h; slots_ref_fwd(dp, rr, T, M, S);
            for (size_t i = 0; i < (size_t)T * S; i++) lp += rr[i] * h_R[(size_t)b * T * S + i];
            dp[idx] = orig - h; slots_ref_fwd(dp, rr, T, M, S);
            for (size_t i = 0; i < (size_t)T * S; i++) lm += rr[i] * h_R[(size_t)b * T * S + i];
            dp[idx] = orig;
            double num = (lp - lm) / (2 * h);
            double ana = h_dproj[(size_t)b * T * P + idx];
            double e = fabs(num - ana);
            max_bwd = fmax(max_bwd, e / (1.0 + fabs(num)));
            if (e > 2e-3 * (1.0 + fabs(num))) fails++;
        }
    }
    *out_fwd_err = (float)max_fwd;
    *out_bwd_err = (float)max_bwd;
    free(dp); free(rr); free(h_proj); free(h_R); free(h_r); free(h_dproj);
    cudaFree(d_proj); cudaFree(d_dproj); cudaFree(d_r); cudaFree(d_R);
    cudaFree(d_state); cudaFree(d_dstate); cudaFree(d_snap); cudaFree(d_cbuf);
    return fails;
}

// Known-answer test of the knowledge.rs CUDA kernels against a plain CPU reference.
// Runs the real forward and backward kernels on a repeat-heavy random sequence (4 warps per
// block, so the old s_lp race would show up as mismatches) and checks:
//   - forward output == role[lp] * freshness, with lp from the reference lookup
//   - backward gradient == reference scatter-add
//   - in induction mode every hit satisfies idx[lp - 1] == idx[t] (recalls what FOLLOWED A)
//   - in legacy mode every hit satisfies idx[lp] == idx[t]
// Returns the number of failed checks (0 = pass). Independent of the model weights.
EXPORT int cosmic_gpu_knowledge_selftest(int legacy, float* out_fwd_err, float* out_bwd_err, int* out_hits) {
    const int B = 4, T = 2048, KN = 128, VOC = 48;
    const size_t N = (size_t)B * T;
    uint16_t* h_idx = (uint16_t*)malloc(N * sizeof(uint16_t));
    float* h_role = (float*)malloc(N * KN * sizeof(float));
    float* h_dkn = (float*)malloc(N * KN * sizeof(float));
    float* h_out = (float*)malloc(N * KN * sizeof(float));
    float* h_drole = (float*)malloc(N * KN * sizeof(float));
    float* r_out = (float*)calloc(N * KN, sizeof(float));
    float* r_drole = (float*)calloc(N * KN, sizeof(float));
    uint64_t st = 0x243F6A8885A308D3ULL;
    auto nxt = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    for (size_t i = 0; i < N; i++) h_idx[i] = (uint16_t)(nxt() % VOC);
    for (size_t i = 0; i < N * KN; i++) h_role[i] = (float)((int)(nxt() % 2001) - 1000) / 1000.0f;
    for (size_t i = 0; i < N * KN; i++) h_dkn[i] = (float)((int)(nxt() % 2001) - 1000) / 1000.0f;

    uint16_t* d_idx; float *d_role, *d_dkn, *d_drole, *d_outf; __nv_bfloat16* d_out; int* d_hits;
    CUDA_CHECK(cudaMalloc(&d_idx, N * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_role, N * KN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dkn, N * KN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_drole, N * KN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_outf, N * KN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * KN * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_hits, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_idx, h_idx, N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_role, h_role, N * KN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dkn, h_dkn, N * KN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hits, 0, sizeof(int)));

    knowledge_surgical_fwd_bf16_kernel<<<B, KN>>>(d_idx, d_role, d_out, d_hits, B, T, KN, legacy, NULL);
    knowledge_surgical_bwd_kernel<<<B, KN>>>(d_idx, d_dkn, d_drole, B, T, KN, legacy, NULL);
    bf16_to_fp32_kernel<<<(int)((N * KN + 255) / 256), 256>>>(d_out, d_outf, N * KN);
    CUDA_CHECK(cudaDeviceSynchronize());
    int g_hits = 0;
    CUDA_CHECK(cudaMemcpy(&g_hits, d_hits, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out, d_outf, N * KN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_drole, d_drole, N * KN * sizeof(float), cudaMemcpyDeviceToHost));

    int fails = 0, ref_hits = 0;
    for (int b = 0; b < B; b++) {
        int key_pos[VOC];
        for (int v = 0; v < VOC; v++) key_pos[v] = -1;
        const uint16_t* ib = h_idx + (size_t)b * T;
        for (int t = 0; t < T; t++) {
            int tok = ib[t];
            int lp = key_pos[tok];
            if (legacy) key_pos[tok] = t;
            else if (t > 0) key_pos[ib[t - 1]] = t;
            if (lp < 0) continue;
            ref_hits++;
            if (lp >= t) fails++;                                // causality
            if (legacy ? (ib[lp] != tok) : (lp < 1 || ib[lp - 1] != tok)) fails++; // semantics
            float fresh = 1.0f / (1.0f + (float)(t - lp) * 0.0025f);
            size_t rt = ((size_t)b * T + t) * KN, rl = ((size_t)b * T + lp) * KN;
            for (int d = 0; d < KN; d++) {
                r_out[rt + d] = h_role[rl + d] * fresh;
                r_drole[rl + d] += h_dkn[rt + d] * fresh;
            }
        }
    }
    float fe = 0.0f, be = 0.0f;
    for (size_t i = 0; i < N * KN; i++) {
        float ef = fabsf(h_out[i] - r_out[i]);
        if (ef > 0.0079f * fabsf(r_out[i]) + 1e-6f) fails++;    // BF16 output rounding
        fe = fmaxf(fe, ef);
        float eb = fabsf(h_drole[i] - r_drole[i]);
        if (eb > 1e-4f * (1.0f + fabsf(r_drole[i]))) fails++;
        be = fmaxf(be, eb);
    }
    if (g_hits != ref_hits) fails++;
    *out_fwd_err = fe; *out_bwd_err = be; *out_hits = g_hits;

    cudaFree(d_idx); cudaFree(d_role); cudaFree(d_dkn); cudaFree(d_drole);
    cudaFree(d_outf); cudaFree(d_out); cudaFree(d_hits);
    free(h_idx); free(h_role); free(h_dkn); free(h_out); free(h_drole); free(r_out); free(r_drole);
    return fails;
}

// Sequence-packing self-test. Three examples (lengths 200 / 140 / 172) packed back to back in ONE row must give
// exactly the same forward outputs and gradients as the same three examples each in its own row starting at
// t = 0 (padded with zeros, zero upstream gradient on the padding). Covers every kernel that carries state along
// the sequence: embedding conv5 (fwd, d conv5, d emb), memory recurrence + WIPE (fwd, bwd), knowledge.rs (fwd,
// bwd, both lookups) and Cosmic Attention slots (fwd, bwd). out_err[0] = worst mismatch with packing on (must be
// ~0); out_err[1] = the same packed row WITHOUT the resets (must be large: proves the test can see a leak).
// Returns the number of failed checks.
} // extern "C" (C++ templates below)
template <typename TT> static TT* pk_dev(const TT* h, size_t n) {
    TT* d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(TT)));
    if (h) CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(TT), cudaMemcpyHostToDevice)); else CUDA_CHECK(cudaMemset(d, 0, n * sizeof(TT)));
    return d;
}
template <typename TT> static void pk_get(TT* h, const TT* d, size_t n) {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h, d, n * sizeof(TT), cudaMemcpyDeviceToHost));
}

extern "C" {

EXPORT int cosmic_gpu_pack_selftest(float* out_err, int* out_wipes) {
    const int NS = 3, LEN[NS] = {200, 140, 172}, T = 512; // 200 + 140 + 172 = 512: one full packed row
    const int D = 64, KN = 128, VOC = 12, M = 8, S = 32, P = 3 * S + 1 + M;
    int OFF[NS]; OFF[0] = 0; for (int i = 1; i < NS; i++) OFF[i] = OFF[i - 1] + LEN[i - 1];
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    auto rnd = [&](float sc) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return sc * ((float)(st % 20001) / 10000.0f - 1.0f); };

    // packed inputs (B = 1); unpacked inputs (B = 3) are copied from them example by example
    const int PW = 2 * D > P ? (2 * D > KN ? 2 * D : KN) : (P > KN ? P : KN); // widest per-token vector
    std::vector<uint16_t> idx_p(T), idx_u((size_t)NS * T, 0), lpos(T);
    std::vector<float> in_p((size_t)T * PW), dout_p((size_t)T * PW), in_u((size_t)NS * T * PW, 0.0f), dout_u((size_t)NS * T * PW, 0.0f);
    for (int s = 0; s < NS; s++) for (int t = 0; t < LEN[s]; t++) lpos[OFF[s] + t] = (uint16_t)t;
    for (int t = 0; t < T; t++) idx_p[t] = (uint16_t)(rnd(1.0f) * 1e4f + 2e4f) % VOC;
    for (size_t i = 0; i < in_p.size(); i++) { in_p[i] = rnd(4.0f); dout_p[i] = rnd(1.0f); }
    // channel 0 (the one the WIPE counter reports) far over the 3.5 threshold at each example's local t = 127,
    // so the WIPE path is exercised (and counted) in every example
    for (int s = 0; s < NS; s++) { in_p[(size_t)(OFF[s] + 127) * PW + 0] = 4.0f; in_p[(size_t)(OFF[s] + 127) * PW + D] = 4.0f; }
    for (int s = 0; s < NS; s++) for (int t = 0; t < LEN[s]; t++) {
        idx_u[(size_t)s * T + t] = idx_p[OFF[s] + t];
        for (int k = 0; k < PW; k++) {
            in_u[((size_t)s * T + t) * PW + k] = in_p[(size_t)(OFF[s] + t) * PW + k];
            dout_u[((size_t)s * T + t) * PW + k] = dout_p[(size_t)(OFF[s] + t) * PW + k];
        }
    }
    // compact per-kernel copies (row width w) of the shared random rows
    auto narrow = [&](const std::vector<float>& src, int rows, int w) {
        std::vector<float> o((size_t)rows * w);
        for (int r = 0; r < rows; r++) for (int k = 0; k < w; k++) o[(size_t)r * w + k] = src[(size_t)r * PW + k];
        return o;
    };
    std::vector<float> emb_h((size_t)VOC * D), c5_h((size_t)5 * D);
    for (auto& v : emb_h) v = rnd(1.0f);
    for (auto& v : c5_h) v = rnd(1.0f);
    std::vector<__nv_bfloat16> emb_b(emb_h.size()), c5_b(c5_h.size());
    for (size_t i = 0; i < emb_h.size(); i++) emb_b[i] = __float2bfloat16(emb_h[i]);
    for (size_t i = 0; i < c5_h.size(); i++) c5_b[i] = __float2bfloat16(c5_h[i]);
    __nv_bfloat16 *d_emb = pk_dev(emb_b.data(), emb_b.size()), *d_c5 = pk_dev(c5_b.data(), c5_b.size());
    uint16_t* d_lpos = pk_dev(lpos.data(), (size_t)T);
    int* d_wipes = pk_dev<int>(NULL, 1);
    int nch = (T + SLOT_CHUNK - 1) / SLOT_CHUNK;

    // runs every kernel on one layout; returns outputs flattened per token: [emb D | mem D | dug 2D | kn KN |
    // drole KN | slot r S | dproj P] plus the global sums dconv5 (5D) and demb (VOC*D)
    const int OW = D + D + 2 * D + KN + KN + S + P;
    auto run = [&](int B, const uint16_t* idx, const float* inr, const float* doutr, const uint16_t* lp,
                   int legacy, std::vector<float>& tok_out, std::vector<float>& glob, int* wipes) {
        int N = B * T;
        std::vector<float> ug = narrow(std::vector<float>(inr, inr + (size_t)N * PW), N, 2 * D);
        std::vector<float> dm = narrow(std::vector<float>(doutr, doutr + (size_t)N * PW), N, D);
        std::vector<float> ro = narrow(std::vector<float>(inr, inr + (size_t)N * PW), N, KN);
        std::vector<float> dk = narrow(std::vector<float>(doutr, doutr + (size_t)N * PW), N, KN);
        std::vector<float> pj = narrow(std::vector<float>(inr, inr + (size_t)N * PW), N, P);
        for (auto& v : pj) v *= 0.25f;
        for (auto& v : ug) v *= 3.0f; // |u| up to 12: the memory state crosses the 3.5 WIPE threshold
        std::vector<float> dr = narrow(std::vector<float>(doutr, doutr + (size_t)N * PW), N, S);
        std::vector<float> de = narrow(std::vector<float>(doutr, doutr + (size_t)N * PW), N, D);
        uint16_t* d_idx = pk_dev(idx, (size_t)N);
        float *d_ug = pk_dev(ug.data(), ug.size()), *d_dm = pk_dev(dm.data(), dm.size()), *d_st = pk_dev<float>(NULL, (size_t)N * D);
        float *d_dug = pk_dev<float>(NULL, (size_t)N * 2 * D);
        __nv_bfloat16* d_mo = pk_dev<__nv_bfloat16>(NULL, (size_t)N * D);
        float *d_ro = pk_dev(ro.data(), ro.size()), *d_dk = pk_dev(dk.data(), dk.size()), *d_drole = pk_dev<float>(NULL, (size_t)N * KN);
        __nv_bfloat16* d_ko = pk_dev<__nv_bfloat16>(NULL, (size_t)N * KN);
        float *d_pj = pk_dev(pj.data(), pj.size()), *d_dr = pk_dev(dr.data(), dr.size()), *d_r = pk_dev<float>(NULL, (size_t)N * S);
        float *d_dpj = pk_dev<float>(NULL, (size_t)N * P), *d_sst = pk_dev<float>(NULL, (size_t)B * 2 * M * S);
        float *d_sdst = pk_dev<float>(NULL, (size_t)B * 2 * M * S), *d_snap = pk_dev<float>(NULL, (size_t)B * nch * 2 * M * S);
        float *d_cbuf = pk_dev<float>(NULL, (size_t)B * SLOT_CHUNK * 2 * M * S);
        float *d_eo = pk_dev<float>(NULL, (size_t)N * D), *d_de = pk_dev(de.data(), de.size());
        float *d_dc5 = pk_dev<float>(NULL, (size_t)5 * D), *d_demb = pk_dev<float>(NULL, (size_t)VOC * D);
        CUDA_CHECK(cudaMemset(d_wipes, 0, sizeof(int)));
        int nd = N * D;
        emb_fwd_kernel<<<(nd + 255) / 256, 256>>>(d_idx, d_emb, d_c5, d_eo, B, T, D, lp);
        emb_bwd_w_kernel<<<5 * D, 256>>>(d_de, d_idx, d_emb, d_dc5, B, T, D, lp);
        emb_bwd_emb_kernel<<<(nd + 255) / 256, 256>>>(d_de, d_idx, d_c5, d_demb, B, T, D, lp);
        cosmic_memory_fwd_fused_kernel<<<(B * D + 255) / 256, 256>>>(d_ug, d_mo, d_wipes, B, T, D, lp);
        cosmic_memory_bwd_fused_kernel<<<(B * D + 255) / 256, 256>>>(d_dm, d_ug, d_st, d_dug, B, T, D, lp);
        knowledge_surgical_fwd_bf16_kernel<<<B, KN>>>(d_idx, d_ro, d_ko, NULL, B, T, KN, legacy, lp);
        knowledge_surgical_bwd_kernel<<<B, KN>>>(d_idx, d_dk, d_drole, B, T, KN, legacy, lp);
        cosmic_slots_fwd_kernel<<<B, 256, slots_smem_bytes(M, S)>>>(d_pj, NULL, d_r, d_sst, T, M, S, lp);
        cosmic_slots_bwd_kernel<<<B, 256, slots_smem_bytes(M, S)>>>(d_pj, d_dr, d_dpj, d_sst, d_sdst, d_snap, d_cbuf, T, M, S, lp);
        std::vector<float> eo((size_t)nd), st_((size_t)nd), dug((size_t)N * 2 * D), drole((size_t)N * KN), r((size_t)N * S), dpj((size_t)N * P);
        std::vector<__nv_bfloat16> mo((size_t)nd), ko((size_t)N * KN);
        pk_get(eo.data(), d_eo, eo.size()); pk_get(mo.data(), d_mo, mo.size()); pk_get(dug.data(), d_dug, dug.size());
        pk_get(ko.data(), d_ko, ko.size()); pk_get(drole.data(), d_drole, drole.size()); pk_get(r.data(), d_r, r.size());
        pk_get(dpj.data(), d_dpj, dpj.size());
        glob.assign((size_t)5 * D + (size_t)VOC * D, 0.0f);
        pk_get(glob.data(), d_dc5, (size_t)5 * D); pk_get(glob.data() + 5 * D, d_demb, (size_t)VOC * D);
        pk_get(wipes, d_wipes, 1);
        tok_out.assign((size_t)N * OW, 0.0f);
        for (int n = 0; n < N; n++) {
            float* o = tok_out.data() + (size_t)n * OW;
            for (int k = 0; k < D; k++) o[k] = eo[(size_t)n * D + k];
            for (int k = 0; k < D; k++) o[D + k] = __bfloat162float(mo[(size_t)n * D + k]);
            for (int k = 0; k < 2 * D; k++) o[2 * D + k] = dug[(size_t)n * 2 * D + k];
            for (int k = 0; k < KN; k++) o[4 * D + k] = __bfloat162float(ko[(size_t)n * KN + k]);
            for (int k = 0; k < KN; k++) o[4 * D + KN + k] = drole[(size_t)n * KN + k];
            for (int k = 0; k < S; k++) o[4 * D + 2 * KN + k] = r[(size_t)n * S + k];
            for (int k = 0; k < P; k++) o[4 * D + 2 * KN + S + k] = dpj[(size_t)n * P + k];
        }
        cudaFree(d_idx); cudaFree(d_ug); cudaFree(d_dm); cudaFree(d_st); cudaFree(d_dug); cudaFree(d_mo);
        cudaFree(d_ro); cudaFree(d_dk); cudaFree(d_drole); cudaFree(d_ko); cudaFree(d_pj); cudaFree(d_dr);
        cudaFree(d_r); cudaFree(d_dpj); cudaFree(d_sst); cudaFree(d_sdst); cudaFree(d_snap); cudaFree(d_cbuf);
        cudaFree(d_eo); cudaFree(d_de); cudaFree(d_dc5); cudaFree(d_demb);
    };
    // worst relative mismatch between the packed row and the per-example rows
    auto compare = [&](const std::vector<float>& tp, const std::vector<float>& gp,
                       const std::vector<float>& tu, const std::vector<float>& gu) {
        float worst = 0.0f;
        for (int s = 0; s < NS; s++) for (int t = 0; t < LEN[s]; t++) for (int k = 0; k < OW; k++) {
            float a = tp[(size_t)(OFF[s] + t) * OW + k], b = tu[((size_t)s * T + t) * OW + k];
            worst = fmaxf(worst, fabsf(a - b) / (1.0f + fabsf(b)));
        }
        for (size_t i = 0; i < gp.size(); i++) worst = fmaxf(worst, fabsf(gp[i] - gu[i]) / (1.0f + fabsf(gu[i])) * 1e-2f);
        return worst; // global sums (dconv5, demb) add in a different order: scaled so 1e-4 relative stays under 1e-6
    };
    int fails = 0, wp = 0, wu = 0, wl = 0; // wu counts padding WIPEs too, so only wp is checked
    float err = 0.0f, leak = 1e30f;
    for (int legacy = 0; legacy <= 1; legacy++) {
        std::vector<float> tp, gp, tu, gu, tl, gl;
        run(1, idx_p.data(), in_p.data(), dout_p.data(), d_lpos, legacy, tp, gp, &wp);
        run(NS, idx_u.data(), in_u.data(), dout_u.data(), NULL, legacy, tu, gu, &wu);
        run(1, idx_p.data(), in_p.data(), dout_p.data(), NULL, legacy, tl, gl, &wl);
        float e = compare(tp, gp, tu, gu), l = compare(tl, gl, tu, gu);
        err = fmaxf(err, e); leak = fminf(leak, l);
        if (e > 1e-5f) fails++;     // packed must match per-example rows
        if (l < 1e-2f) fails++;     // without resets it must NOT match (test sensitivity)
        if (wp == 0) fails++;       // WIPE must actually fire inside the examples (its outputs are compared above)
    }
    out_err[0] = err; out_err[1] = leak; *out_wipes = wp;
    cudaFree(d_emb); cudaFree(d_c5); cudaFree(d_lpos); cudaFree(d_wipes);
    return fails;
}

__global__ void fill_hash_grad_kernel(float* g, size_t n, uint32_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = (hash_u01(seed ^ (uint32_t)i * 2654435761u) * 2.0f - 1.0f) * ((i % 97) == 0 ? 8.0f : 0.05f);
}

// Optimizer-overlap exactness test (pinned-RAM optimizer only). For the largest trunk tensor (BF16 path) and the
// first INT8 expert tensor (when present): same random gradient, same starting weights and momentum, one serial
// update vs one overlapped (chunked, multi-stream) update. Weights and host momentum must be bit-identical.
// Everything is restored afterwards. Returns failed checks; *out_bytes_diff = differing bytes; *out_chunks =
// chunks the largest tensor was split into (>= 2 means the multi-chunk path was exercised).
EXPORT int cosmic_gpu_opt_overlap_selftest(long long* out_bytes_diff, int* out_chunks) {
    *out_bytes_diff = 0; *out_chunks = 0;
    if (!G.use_pinned_opt) return 0;
    size_t tens[2][3]; int nt = 0; // {w_off, blk_off, cnt}
    tens[nt][0] = G.off_tok_emb; tens[nt][1] = G.blk_tok_emb; tens[nt][2] = (size_t)G.V * G.D; nt++;
    if (G.use_int8_w) { tens[nt][0] = G.off_ffn_gu[0][0]; tens[nt][1] = G.blk_ffn_gu[0][0]; tens[nt][2] = (size_t)G.D * 2 * G.F; nt++; }
    size_t ch_blk = G.max_w_blks / 2;
    *out_chunks = ch_blk ? (int)(((tens[0][2] + VOPT_BLK - 1) / VOPT_BLK + ch_blk - 1) / ch_blk) : 1;
    int fails = 0; long long diff = 0;
    int saved_overlap = g_opt_overlap;
    for (int k = 0; k < nt; k++) {
        size_t w_off = tens[k][0], blk_off = tens[k][1], cnt = tens[k][2], nblk = (cnt + VOPT_BLK - 1) / VOPT_BLK;
        int i8 = G.use_int8_w && w_off >= G.trunk_params;
        size_t wbytes = i8 ? cnt : cnt * 2, sbytes = i8 ? nblk * 2 : 0;
        void* wdev = i8 ? (void*)(G.params_i8 + (w_off - G.trunk_params)) : (void*)(G.params_bf16 + w_off);
        void* sdev = i8 ? (void*)(G.w_scale + (blk_off - G.trunk_blocks)) : NULL;
        // SQ: the 4-bit GPU codes are part of the state too (stored after the scales)
        void* cdev = (i8 && G.use_sq) ? (void*)(G.sq_codes + (w_off - G.trunk_params) / 2) : NULL;
        size_t cbytes = cdev ? cnt / 2 : 0;
        sbytes += cbytes;
        size_t mb = MB(cnt), hm = mb + nblk * 4; // host momentum bytes: m + m_scale + v_rms
        std::vector<char> w0(wbytes), s0(sbytes), m0(hm), wA(wbytes), sA(sbytes), mA(hm), wB(wbytes), sB(sbytes), mB(hm);
        auto grab = [&](std::vector<char>& w, std::vector<char>& sc, std::vector<char>& m) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(w.data(), wdev, wbytes, cudaMemcpyDefault));
            if (sbytes) CUDA_CHECK(cudaMemcpy(sc.data(), sdev, sbytes - cbytes, cudaMemcpyDeviceToHost));
            if (cbytes) CUDA_CHECK(cudaMemcpy(sc.data() + (sbytes - cbytes), cdev, cbytes, cudaMemcpyDeviceToHost));
            memcpy(m.data(), G.m_i8 + MB(w_off), mb);
            memcpy(m.data() + mb, G.m_scale + blk_off, nblk * 2);
            memcpy(m.data() + mb + nblk * 2, G.v_rms + blk_off, nblk * 2);
        };
        auto put = [&](const std::vector<char>& w, const std::vector<char>& sc, const std::vector<char>& m) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(wdev, w.data(), wbytes, cudaMemcpyDefault));
            if (sbytes) CUDA_CHECK(cudaMemcpy(sdev, sc.data(), sbytes - cbytes, cudaMemcpyHostToDevice));
            if (cbytes) CUDA_CHECK(cudaMemcpy(cdev, sc.data() + (sbytes - cbytes), cbytes, cudaMemcpyHostToDevice));
            memcpy(G.m_i8 + MB(w_off), m.data(), mb);
            memcpy(G.m_scale + blk_off, m.data() + mb, nblk * 2);
            memcpy(G.v_rms + blk_off, m.data() + mb + nblk * 2, nblk * 2);
        };
        grab(w0, s0, m0);
        for (int mode = 0; mode < 2; mode++) {
            g_opt_overlap = mode;
            for (int micro = 0; micro < 2; micro++) { // accumulate (first) then step (last)
                fill_hash_grad_kernel<<<(unsigned)((cnt + 255) / 256), 256>>>(G.grad_scratch, cnt, 1234u + micro * 77u + (uint32_t)k);
                run_opt_step(w_off, blk_off, cnt, 1e-3f, 0.02f, 0.9f, 0.95f, 1.5f, 1.2f, 4242u, micro == 0, micro == 1, 0.5f);
                opt_drain();
            }
            if (mode == 0) grab(wA, sA, mA); else grab(wB, sB, mB);
            put(w0, s0, m0);
        }
        for (size_t i = 0; i < wbytes; i++) diff += wA[i] != wB[i];
        for (size_t i = 0; i < sbytes; i++) diff += sA[i] != sB[i];
        for (size_t i = 0; i < hm; i++) diff += mA[i] != mB[i];
        size_t moved = 0; for (size_t i = 0; i < wbytes; i++) moved += wA[i] != w0[i];
        if (moved == 0) fails++; // the update must actually change the weights
    }
    g_opt_overlap = saved_overlap;
    if (diff != 0) fails++;
    *out_bytes_diff = diff;
    return fails;
}

EXPORT void cosmic_gpu_set_opt_overlap(int on) { g_opt_overlap = on ? 1 : 0; }
EXPORT void cosmic_gpu_set_m4(int on) { g_m4 = on ? 1 : 0; } // call before cosmic_gpu_init
// --attr-weight W: gradient multiplier for attribute-flagged targets (bit 15). 1 = off.
static float g_attr_w = 1.0f;
EXPORT void cosmic_gpu_set_attr_weight(float w) { g_attr_w = w > 0.0f ? w : 1.0f; }
// Self-test of the attribute weighting: the same logits through the CE kernel with flagged targets at weight w and
// with plain targets at weight 1. The loss must match exactly; flagged rows' gradients must be exactly w x the plain
// ones, all other rows identical; masked rows zero. Returns the max abs error (0 = pass), -1 on CUDA failure.
EXPORT float cosmic_gpu_attr_weight_selftest(float w) {
    const int N = 6, V = 97;
    std::vector<float> h_lg((size_t)N * V);
    uint32_t s = 12345u;
    for (auto& x : h_lg) { s = s * 1664525u + 1013904223u; x = ((s >> 8) * (1.0f / 16777216.0f) - 0.5f) * 6.0f; }
    const uint16_t plain[N] = {5, 17, 0xFFFF, 96, 0, 40};
    const uint16_t flagged[N] = {5, (uint16_t)(17 | ATTR_FLAG), 0xFFFF, (uint16_t)(96 | ATTR_FLAG), 0, (uint16_t)(40 | ATTR_FLAG)};
    float *d_lg = NULL, *d_g = NULL, *d_l = NULL; uint16_t* d_t = NULL;
    if (cudaMalloc(&d_lg, h_lg.size() * 4) || cudaMalloc(&d_g, h_lg.size() * 4) || cudaMalloc(&d_l, 4) || cudaMalloc(&d_t, N * 2)) return -1.0f;
    cudaMemcpy(d_lg, h_lg.data(), h_lg.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> g0(h_lg.size()), g1(h_lg.size());
    float l0 = 0.0f, l1 = 0.0f, zero = 0.0f;
    for (int pass = 0; pass < 2; pass++) {
        cudaMemcpy(d_t, pass ? flagged : plain, N * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_l, &zero, 4, cudaMemcpyHostToDevice);
        fused_ce_loss_bwd_kernel<<<N, 32>>>(d_lg, d_t, d_g, d_l, N, V, 1, 5, pass ? w : 1.0f);
        cudaMemcpy(pass ? g1.data() : g0.data(), d_g, h_lg.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(pass ? &l1 : &l0, d_l, 4, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_lg); cudaFree(d_g); cudaFree(d_l); cudaFree(d_t);
    if (cudaGetLastError() != cudaSuccess) return -1.0f;
    float err = fabsf(l0 - l1);
    for (int r = 0; r < N; r++) {
        float k = (flagged[r] != 0xFFFF && (flagged[r] & ATTR_FLAG)) ? w : 1.0f;
        for (int v = 0; v < V; v++) {
            size_t i = (size_t)r * V + v;
            err = fmaxf(err, fabsf(g1[i] - k * g0[i]));
            if (r == 2) err = fmaxf(err, fabsf(g1[i]));
        }
    }
    return err;
}
EXPORT void cosmic_gpu_set_moe_async(int on) { g_moe_async = on ? 1 : 0; }

// 4-bit momentum codec test. (1) Unbiased: each of 16,384 values in [-1, 1] is encoded with 4,096 different seeds;
// bias = mean decoded value - input, z = bias / its standard error. Unbiased rounding gives z ~ N(0, 1): max |z|
// must stay under 6 and the RMS of z must be near 1 (a real bias pushes both up). (2) Every level decodes and
// re-encodes to itself. (3) Checkpoint conversion: nibble -> INT8 -> nibble is the identity for all 15 codes.
__global__ void m4_bias_kernel(float* z, int n, int seeds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = -1.0f + 2.0f * (float)i / (float)(n - 1);
    double acc = 0.0, acc2 = 0.0;
    for (int s = 0; s < seeds; s++) {
        double d = (double)m4_decode(m4_encode_sr(x, (uint32_t)i * 2654435761u ^ (uint32_t)s * 0x9E3779B1u)) - x;
        acc += d; acc2 += d * d;
    }
    double mean = acc / seeds, var = acc2 / seeds - mean * mean;
    // all draws landed on one level (x sits on a level, or the other outcome is rarer than ~1 / seeds): the bias
    // can then be at most (rare probability) x (level spacing), under 5e-4 here
    z[i] = var > 1e-12 ? (float)(mean / sqrt(var / seeds)) : (fabs(mean) < 5e-4 ? 0.0f : 99.0f);
    if (i < 15) { // level round trip: 0, +-1..7
        int k = i < 8 ? i : i - 7; float v = m4_level(k) * (i < 8 ? 1.0f : -1.0f);
        if (m4_decode(m4_encode_sr(v, 12345u)) != v) z[i] = 99.0f;
    }
}
EXPORT int cosmic_gpu_m4_selftest(float* out_max_z, float* out_rms_z) {
    const int n = 16384, seeds = 4096;
    float* d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    m4_bias_kernel<<<(n + 255) / 256, 256>>>(d, n, seeds);
    std::vector<float> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d);
    float mz = 0.0f; double s2 = 0.0; int fails = 0;
    for (float zz : h) { mz = fmaxf(mz, fabsf(zz)); s2 += (double)zz * zz; }
    float rz = (float)sqrt(s2 / n);
    if (mz > 6.0f || rz < 0.8f || rz > 1.2f) fails++;
    for (unsigned nib = 0; nib < 16; nib++) {
        if (nib == 8) continue; // -0 is never written
        if (m4_i8_to_nib(m4_nib_to_i8(nib)) != nib) fails++;
    }
    *out_max_z = mz; *out_rms_z = rz;
    return fails;
}

// Sequence packing: h_lpos = position of every token inside its own example (B*T values, 0 = an example starts
// here), or NULL to switch packing off (one example per row, state reset only at t = 0).
EXPORT void cosmic_gpu_set_packing(const uint16_t* h_lpos) {
    if (!h_lpos) { G.pack_on = 0; return; }
    CUDA_CHECK(cudaMemcpy(G.d_lpos, h_lpos, (size_t)G.B * G.T * sizeof(uint16_t), cudaMemcpyHostToDevice));
    G.pack_on = 1;
}

__global__ void argmax_correct_kernel(
    const float* __restrict__ logits, const uint16_t* __restrict__ targets,
    int* __restrict__ correct, int* __restrict__ total, int N, int V
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    int tgt = (int)targets[row];
    if (tgt != 0xFFFF) tgt &= ~ATTR_FLAG;
    if (tgt == 0xFFFF || tgt >= V) return;
    const float* lr = logits + (size_t)row * V;
    int best = 0;
    float bv = lr[0];
    for (int v = 1; v < V; v++) if (lr[v] > bv) { bv = lr[v]; best = v; }
    atomicAdd(total, 1);
    if (best == tgt) atomicAdd(correct, 1);
}

// Exact-match (greedy argmax) accuracy over all unmasked target positions of one batch.
EXPORT void cosmic_gpu_eval_accuracy(const uint16_t* h_idx, const uint16_t* h_tgt, int* out_correct, int* out_total) {
    int B = G.B, T = G.T, N = B * T;
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.d_tgt, h_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    forward_pass(B, T, G.d_idx, 0, 0);
    int* d_cnt;
    CUDA_CHECK(cudaMalloc(&d_cnt, 2 * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_cnt, 0, 2 * sizeof(int)));
    argmax_correct_kernel<<<(N + 255) / 256, 256>>>(G.logits, G.d_tgt, d_cnt, d_cnt + 1, N, G.V);
    int h[2] = {0, 0};
    CUDA_CHECK(cudaMemcpy(h, d_cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    cudaFree(d_cnt);
    *out_correct = h[0];
    *out_total = h[1];
}

// Micro-batch training step with Zero-VRAM Gradient Accumulation!
// micro_idx in [0 .. accum_steps - 1]
// Tensor group of a parameter offset (for --step-stats).
enum { SG_EMB, SG_CONV5, SG_LMHEAD, SG_NORM, SG_MEM_UG, SG_MEM_OUT, SG_KN_IN, SG_KN_OUT, SG_SLOTS, SG_ROUTER, SG_EXP_GU, SG_EXP_DOWN, SG_N };
static const char* SG_NAME[SG_N] = { "emb", "conv5", "lm_head", "norm", "mem_ug", "mem_out", "kn_in", "kn_out", "slots", "router", "exp_gu", "exp_down" };
static int stat_group(size_t w, int* layer) {
    *layer = -1;
    if (w == G.off_tok_emb) return SG_EMB;
    if (w == G.off_emb_conv5) return SG_CONV5;
    if (w == G.off_lm_head) return SG_LMHEAD;
    if (w == G.off_ln_f_w) return SG_NORM;
    for (int l = 0; l < G.L; l++) {
        *layer = l;
        if (w == G.off_ln1_w[l] || w == G.off_ln2_w[l]) return SG_NORM;
        if (w == G.off_mem_ug[l]) return SG_MEM_UG;
        if (w == G.off_mem_out[l]) return SG_MEM_OUT;
        if (w == G.off_kn_in[l]) return SG_KN_IN;
        if (w == G.off_kn_out[l]) return SG_KN_OUT;
        if (G.SLOTS_M > 0 && (w == G.off_sl_in[l] || w == G.off_sl_out[l])) return SG_SLOTS;
        if (G.E > 1 && w == G.off_router[l]) return SG_ROUTER;
        for (int e = 0; e < G.E; e++) {
            if (w == G.off_ffn_gu[l][e]) return SG_EXP_GU;
            if (w == G.off_ffn_down[l][e]) return SG_EXP_DOWN;
        }
    }
    *layer = -1;
    return SG_NORM;
}

// One CSV line per optimizer step: per group max(update RMS / lr) and max raw gradient RMS (+ worst layer),
// lm-head / router logit absmax, expert load min/max.
static void step_stats_write(float loss_bits, float lr, int N) {
    static float h_stat[STAT_MAX * 2];
    float h_act[MAX_LAYERS + 1];
    CUDA_CHECK(cudaMemcpy(h_stat, g_stat_dev, (size_t)g_stat_n * 2 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_act, g_act_dev, (size_t)(G.L + 1) * sizeof(float), cudaMemcpyDeviceToHost));
    static int header = 0;
    if (!header) {
        fprintf(g_stat_fp, "step,loss_bits,lr,lm_logit_absmax,router_logit_absmax,router_layer,cnt_min,cnt_max,tokens");
        for (int gi = 0; gi < SG_N; gi++) fprintf(g_stat_fp, ",%s_upd,%s_upd_layer,%s_grms", SG_NAME[gi], SG_NAME[gi], SG_NAME[gi]);
        fprintf(g_stat_fp, "\n");
        header = 1;
    }
    float gu[SG_N], gg[SG_N]; int gl[SG_N];
    for (int gi = 0; gi < SG_N; gi++) { gu[gi] = 0.0f; gg[gi] = 0.0f; gl[gi] = -1; }
    for (int i = 0; i < g_stat_n; i++) {
        int layer; int gi = stat_group(g_stat_woff[i], &layer);
        if (h_stat[2 * i] > gu[gi]) { gu[gi] = h_stat[2 * i]; gl[gi] = layer; }
        if (h_stat[2 * i + 1] > gg[gi]) gg[gi] = h_stat[2 * i + 1];
    }
    float rmax = 0.0f; int rl = -1, cmin = 1 << 30, cmax = 0;
    for (int l = 0; l < G.L; l++) {
        if (G.E > 1) {
            if (h_act[1 + l] > rmax) { rmax = h_act[1 + l]; rl = l; }
            if (g_cnt_min[l] < cmin) cmin = g_cnt_min[l];
            if (g_cnt_max[l] > cmax) cmax = g_cnt_max[l];
        }
    }
    if (G.E <= 1) { cmin = 0; cmax = 0; }
    fprintf(g_stat_fp, "%d,%.5f,%.3e,%.3f,%.3f,%d,%d,%d,%d", G.step, loss_bits, lr, h_act[0], rmax, rl, cmin, cmax, N * G.TOP_K);
    for (int gi = 0; gi < SG_N; gi++) fprintf(g_stat_fp, ",%.4g,%d,%.4g", gu[gi], gl[gi], gg[gi]);
    fprintf(g_stat_fp, "\n");
    fflush(g_stat_fp);
}

EXPORT void cosmic_gpu_set_route_balance(float gamma, float router_lr_scale) {
    if (gamma >= 0.0f) g_rbias_gamma = gamma;
    if (router_lr_scale > 0.0f) g_router_lr_scale = router_lr_scale;
}

// Trailing checkpoint section "RBIA" + L x E floats (expert balance bias). Old loaders stop reading before it;
// old checkpoints without it load with a zero bias.
static int rbias_write(FILE* fp) {
    if (G.E <= 1) return 0;
    uint32_t mg = 0x41494252u; // "RBIA"
    if (fwrite(&mg, sizeof(uint32_t), 1, fp) != 1) return -6;
    for (int l = 0; l < G.L; l++)
        if (fwrite(g_rbias_h + (size_t)l * MAX_EXPERTS, sizeof(float), (size_t)G.E, fp) != (size_t)G.E) return -6;
    return 0;
}
static void rbias_read(FILE* fp) {
    memset(g_rbias_h, 0, sizeof(g_rbias_h));
    uint32_t mg = 0;
    if (G.E > 1 && fread(&mg, sizeof(uint32_t), 1, fp) == 1 && mg == 0x41494252u) {
        for (int l = 0; l < G.L; l++)
            if (fread(g_rbias_h + (size_t)l * MAX_EXPERTS, sizeof(float), (size_t)G.E, fp) != (size_t)G.E) {
                memset(g_rbias_h, 0, sizeof(g_rbias_h)); break;
            }
    }
    if (g_rbias_dev) CUDA_CHECK(cudaMemcpy(g_rbias_dev, g_rbias_h, sizeof(g_rbias_h), cudaMemcpyHostToDevice));
}

EXPORT void cosmic_gpu_set_step_stats(const char* path) {
    if (g_stat_fp) { fclose(g_stat_fp); g_stat_fp = NULL; }
    if (path && path[0]) {
        g_stat_fp = fopen(path, "w");
        if (!g_stat_fp) fprintf(stderr, "[WARN] --step-stats: cannot open %s\n", path);
    }
}

EXPORT float cosmic_gpu_train_micro_step(
    const uint16_t* h_idx, const uint16_t* h_tgt,
    float lr, float wd, int micro_idx, int accum_steps,
    int* out_recalls, int* out_wipes
) {
    int B = G.B, T = G.T, N = B * T, D = G.D, F = G.F, KN_D = G.KN_D, blk = 256;
    size_t nd = (size_t)N * D;
    if (accum_steps < 1) accum_steps = 1;
    int is_first = (micro_idx == 0) ? 1 : 0;
    int is_last  = (micro_idx == accum_steps - 1) ? 1 : 0;
    float inv_accum = 1.0f / (float)accum_steps;

    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.d_tgt, h_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(G.d_recalls, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(G.d_wipes, 0, sizeof(int)));

    int stats = (g_stat_fp != NULL) && is_last;
    if (stats) {
        if (!g_stat_dev) {
            CUDA_CHECK(cudaMalloc(&g_stat_dev, (size_t)STAT_MAX * 2 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&g_act_dev, (size_t)(MAX_LAYERS + 1) * sizeof(float)));
        }
        g_stat_n = 0;
        g_stat_live = 1;
        CUDA_CHECK(cudaMemset(g_stat_dev, 0, (size_t)STAT_MAX * 2 * sizeof(float)));
        CUDA_CHECK(cudaMemset(g_act_dev, 0, (size_t)(MAX_LAYERS + 1) * sizeof(float)));
    }

    // 1. Forward pass saving ONLY BF16 layer-input checkpoints x_ckpt[0..L]!
    forward_pass(B, T, G.d_idx, 1, 1);
    if (stats) absmax_into_kernel<<<256, 256>>>(G.logits, (size_t)N * G.V, g_act_dev);

    if (is_last) G.step++;
    int eff_step = G.step > 0 ? G.step : 1;
    float b1 = 0.9f, b2 = 0.95f;
    float bc1_inv = 1.0f / (1.0f - powf(b1, (float)eff_step));
    float bc2_sqrt_inv = 1.0f / sqrtf(1.0f - powf(b2, (float)eff_step));
    uint32_t seed = (uint32_t)(eff_step * 2654435761u + (uint32_t)micro_idx * 17u);

    // 2. Loss + Output Head Fused Backward & Cosmic Optimizer v4 Step
    int denom = 0;
    for (int i = 0; i < N; i++) if (h_tgt[i] != 0xFFFFu) denom++;
    if (denom <= 0) denom = N;
    CUDA_CHECK(cudaMemset(G.d_loss, 0, sizeof(float)));
    fused_ce_loss_bwd_kernel<<<N, 32>>>(G.logits, G.d_tgt, G.dlogits, G.d_loss, N, G.V, 1, denom, g_attr_w);

    linear_bwd_bf16in_and_step(G.dlogits, G.h_final_bf16, G.off_lm_head, G.blk_lm_head,
        G.t3, N, D, G.V, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

    bf16_to_fp32_kernel<<<(int)((nd + 255) / 256), 256>>>(G.x_ckpt[G.L], G.x_cur, nd);
    CUDA_CHECK(cudaMemset(G.dx, 0, nd * sizeof(float)));
    rmsnorm_bwd_dx_kernel<<<N, 128, 128 * sizeof(float)>>>(
        G.t3, G.x_cur, get_w_bf16(G.off_ln_f_w, G.blk_ln_f_w, (size_t)D, G.w_stage_bf16), G.inv_final, G.dx, N, D);
    rmsnorm_bwd_dw_kernel<<<D, 256>>>(G.t3, G.x_cur, G.inv_final, G.grad_scratch, N, D);
    step_1d_param(G.off_ln_f_w, G.blk_ln_f_w, (size_t)D, lr, 0.0f, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

    // 3. Layer-by-Layer Checkpointed Backward + Cosmic Optimizer v4 Update!
    for (int l = G.L - 1; l >= 0; l--) {
        bf16_to_fp32_kernel<<<(int)((nd + 255) / 256), 256>>>(G.x_ckpt[l], G.x_cur, nd);
        forward_layer(l, B, T, G.d_idx, 0, G.t4, 1);

        // SwiGLU Core backward (Dense OR Active-Brain Sparse MoE!)
        if (G.E == 1) {
            linear_bwd_bf16in_and_step(G.dx, G.silu_a_bf16, G.off_ffn_down[l][0], G.blk_ffn_down[l][0],
                G.t1, N, F, D, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
            swiglu_bwd_kernel<<<((size_t)N * F + blk - 1) / blk, blk>>>(G.t1, G.gu_a, G.t2, N, F);
            linear_bwd_bf16in_and_step(G.t2, G.h2_bf16, G.off_ffn_gu[l][0], G.blk_ffn_gu[l][0],
                G.t3, N, D, 2 * F, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
        } else {
            int E = G.E, K = G.TOP_K;
            // counts / offsets of this layer's routing, from the forward_layer recompute just above (no second round trip)
            int h_counts[MAX_EXPERTS], h_offsets[MAX_EXPERTS];
            if (g_moe_async) { memcpy(h_counts, G.h_moe_counts, E * sizeof(int)); memcpy(h_offsets, G.h_moe_offsets, E * sizeof(int)); }
            else {
                CUDA_CHECK(cudaMemcpy(h_counts, G.moe_exp_counts, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_offsets, G.moe_exp_offsets, (size_t)E * sizeof(int), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemset(G.t3, 0, nd * sizeof(float)));
            CUDA_CHECK(cudaMemset(G.moe_d_top_w, 0, (size_t)N * K * sizeof(float)));
            if (stats) {
                absmax_into_kernel<<<64, 256>>>(G.moe_r_logits, (size_t)N * E, g_act_dev + 1 + l);
                int mn = h_counts[0], mx = h_counts[0];
                for (int e = 1; e < E; e++) { if (h_counts[e] < mn) mn = h_counts[e]; if (h_counts[e] > mx) mx = h_counts[e]; }
                g_cnt_min[l] = mn; g_cnt_max[l] = mx;
            }

            for (int e = 0; e < E; e++) {
                int M = h_counts[e];
                if (M == 0) {
                    // Spike fix (2026-12-05): an expert with no tokens still has to take its optimizer step on the
                    // first micro-step (momentum / v decay) and the last one (weight update). Skipping it let the
                    // momentum of a starved expert pile up undecayed. Middle micro-steps add nothing: skip them.
                    if (is_first || is_last) {
                        if (is_first) g_zero_tok_first++;
                        if (is_last) g_zero_tok_last++;
                        size_t c_down = (size_t)F * D, c_gu = (size_t)D * 2 * F;
                        CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, c_down * sizeof(float), 0));
                        run_opt_step(G.off_ffn_down[l][e], G.blk_ffn_down[l][e], c_down,
                            lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
                        CUDA_CHECK(cudaMemsetAsync(G.grad_scratch, 0, c_gu * sizeof(float), 0));
                        run_opt_step(G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], c_gu,
                            lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
                    }
                    continue;
                }
                int e_off = h_offsets[e];
                // Recompute this expert's local forward (fast, only M tokens!)
                moe_gather_bf16_kernel<<<((size_t)M * D + blk - 1) / blk, blk>>>(
                    G.h2_bf16, G.moe_disp_tok + e_off, G.moe_in_bf16, M, D);
                linear_fwd_bf16_in(G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e], G.gu_a, M, D, 2 * F);
                swiglu_fwd_bf16_kernel<<<((size_t)M * F + blk - 1) / blk, blk>>>(G.gu_a, G.silu_a_bf16, M, F);
                linear_fwd_bf16_in(G.silu_a_bf16, G.off_ffn_down[l][e], G.blk_ffn_down[l][e], G.moe_exp_out, M, F, D);

                // Router weight gradient d_top_w = dot(dx[tok], exp_out[m])
                moe_router_dw_kernel<<<M, 128, 128 * sizeof(float)>>>(
                    G.dx, G.moe_exp_out, G.moe_disp_tok + e_off, G.moe_disp_kslot + e_off, G.moe_d_top_w, M, D, K);

                // Weighted d_exp_out = dx[tok] * w[m] -> backward through ffn_down & ffn_gu
                moe_gather_weighted_fp32_kernel<<<((size_t)M * D + blk - 1) / blk, blk>>>(
                    G.dx, G.moe_disp_tok + e_off, G.moe_disp_w + e_off, G.moe_exp_out, M, D);
                linear_bwd_bf16in_and_step(G.moe_exp_out, G.silu_a_bf16, G.off_ffn_down[l][e], G.blk_ffn_down[l][e],
                    G.t1, M, F, D, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
                swiglu_bwd_kernel<<<((size_t)M * F + blk - 1) / blk, blk>>>(G.t1, G.gu_a, G.t2, M, F);
                linear_bwd_bf16in_and_step(G.t2, G.moe_in_bf16, G.off_ffn_gu[l][e], G.blk_ffn_gu[l][e],
                    G.moe_d_in, M, D, 2 * F, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

                moe_scatter_add_fp32_kernel<<<((size_t)M * D + blk - 1) / blk, blk>>>(
                    G.moe_d_in, G.moe_disp_tok + e_off, G.t3, M, D);
            }
            // Router backward + load-balancing aux gradient (alpha=0.01) + router z-loss (z_alpha=0.002)
            moe_router_bwd_logits_kernel<<<(N + blk - 1) / blk, blk>>>(
                G.moe_r_logits, G.moe_probs, G.moe_top_idx, G.moe_top_w, G.moe_d_top_w, G.moe_exp_counts,
                G.moe_d_r_logits, N, E, K, 0.01f, 0.002f);
            linear_bwd_bf16in_and_step(G.moe_d_r_logits, G.h2_bf16, G.off_router[l], G.blk_router[l],
                G.t3, N, D, E, 1, lr * g_router_lr_scale, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
            // this layer's routing is done for this micro-step (forward + recompute used the same bias): rebalance
            rbias_update(l, h_counts, E, inv_accum);
        }

        rmsnorm_bwd_dx_kernel<<<N, 128, 128 * sizeof(float)>>>(
            G.t3, G.x_mid, get_w_bf16(G.off_ln2_w[l], G.blk_ln2_w[l], (size_t)D, G.w_stage_bf16), G.inv2, G.dx, N, D);
        rmsnorm_bwd_dw_kernel<<<D, 256>>>(G.t3, G.x_mid, G.inv2, G.grad_scratch, N, D);
        step_1d_param(G.off_ln2_w[l], G.blk_ln2_w[l], (size_t)D, lr, 0.0f, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

        CUDA_CHECK(cudaMemset(G.t4, 0, nd * sizeof(float)));

        // Direct-Indexed Surgical knowledge.rs backward
        linear_bwd_bf16in_and_step(G.dx, G.kn_a_bf16, G.off_kn_out[l], G.blk_kn_out[l],
            G.t1, N, KN_D, D, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
        knowledge_surgical_bwd_kernel<<<B, KN_D>>>(G.d_idx, G.t1, G.t2, B, T, KN_D, g_kn_legacy, LPOS());
        linear_bwd_bf16in_and_step(G.t2, G.h1_bf16, G.off_kn_in[l], G.blk_kn_in[l],
            G.t4, N, D, KN_D, 1, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

        // Cosmic Attention backward (slot replay from chunk snapshots)
        if (G.SLOTS_M > 0) {
            int SM = G.SLOTS_M, SS = G.SLOTS_S, SP = G.SLOTS_P;
            linear_bwd_bf16in_and_step(G.dx, G.sl_r_bf16, G.off_sl_out[l], G.blk_sl_out[l],
                G.t1, N, SS, D, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
            cosmic_slots_bwd_kernel<<<B, 256, slots_smem_bytes(SM, SS)>>>(
                G.sl_proj, G.t1, G.sl_dproj, G.sl_state, G.sl_dstate, G.sl_snap, G.sl_cbuf, T, SM, SS, LPOS());
            linear_bwd_bf16in_and_step(G.sl_dproj, G.h1_bf16, G.off_sl_in[l], G.blk_sl_in[l],
                G.t4, N, D, SP, 1, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
        }

        // Fused Scoped Attention + 2D Grid + WIPE backward (single D -> 2D GEMM!)
        linear_bwd_bf16in_and_step(G.dx, G.m_a_bf16, G.off_mem_out[l], G.blk_mem_out[l],
            G.t3, N, D, D, 0, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
        cosmic_memory_bwd_fused_kernel<<<(B * D + blk - 1) / blk, blk>>>(
            G.t3, G.ug_a, G.t2, G.t1, B, T, D, LPOS()); // t2 is free here: FP32 state replay scratch
        linear_bwd_bf16in_and_step(G.t1, G.h1_bf16, G.off_mem_ug[l], G.blk_mem_ug[l],
            G.t4, N, D, 2 * D, 1, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

        rmsnorm_bwd_dx_kernel<<<N, 128, 128 * sizeof(float)>>>(
            G.t4, G.x_cur, get_w_bf16(G.off_ln1_w[l], G.blk_ln1_w[l], (size_t)D, G.w_stage_bf16), G.inv1, G.dx, N, D);
        rmsnorm_bwd_dw_kernel<<<D, 256>>>(G.t4, G.x_cur, G.inv1, G.grad_scratch, N, D);
        step_1d_param(G.off_ln1_w[l], G.blk_ln1_w[l], (size_t)D, lr, 0.0f, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);
    }

    // 4. Embedding + Local Causal Conv5 backward
    emb_bwd_w_kernel<<<5 * D, 256>>>(
        G.dx, G.d_idx, get_w_bf16(G.off_tok_emb, G.blk_tok_emb, (size_t)G.V * D, G.w_stage_bf16), G.grad_scratch, B, T, D, LPOS());
    step_1d_param(G.off_emb_conv5, G.blk_emb_conv5, (size_t)5 * D, lr, 0.0f, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

    CUDA_CHECK(cudaMemset(G.grad_scratch, 0, (size_t)G.V * D * sizeof(float)));
    emb_bwd_emb_kernel<<<(int)((nd + blk - 1) / blk), blk>>>(
        G.dx, G.d_idx, get_w_bf16(G.off_emb_conv5, G.blk_emb_conv5, (size_t)5 * D, G.w_stage2_bf16), G.grad_scratch, B, T, D, LPOS());
    step_1d_param(G.off_tok_emb, G.blk_tok_emb, (size_t)G.V * D, lr, wd, b1, b2, bc1_inv, bc2_sqrt_inv, seed, is_first, is_last, inv_accum);

    float h_loss = 0.0f;
    int hr = 0, hw = 0;
    opt_drain();
    if (G.use_sq && is_last && g_sq_refit > 0 && G.step % g_sq_refit == 0) sq_refresh_all();
    CUDA_CHECK(cudaMemcpy(&h_loss, G.d_loss, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hr, G.d_recalls, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&hw, G.d_wipes, sizeof(int), cudaMemcpyDeviceToHost));
    if (out_recalls) *out_recalls = hr;
    if (out_wipes) *out_wipes = hw;
    g_stat_cur = NULL;
    g_stat_live = 0;
    if (stats) step_stats_write(h_loss / 0.69314718f, lr, N);
    return h_loss / 0.69314718f;
}

EXPORT float cosmic_gpu_eval_batch(const uint16_t* h_idx, const uint16_t* h_tgt) {
    int B = G.B, T = G.T, N = B * T;
    int denom = 0;
    for (int i = 0; i < N; i++) if (h_tgt[i] != 0xFFFFu) denom++;
    if (denom <= 0) denom = N;
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(G.d_tgt, h_tgt, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    forward_pass(B, T, G.d_idx, 0, 0);
    CUDA_CHECK(cudaMemset(G.d_loss, 0, sizeof(float)));
    fused_ce_loss_bwd_kernel<<<N, 32>>>(G.logits, G.d_tgt, G.dlogits, G.d_loss, N, G.V, 0, denom, g_attr_w);
    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_loss, G.d_loss, sizeof(float), cudaMemcpyDeviceToHost));
    return h_loss / 0.69314718f;
}

EXPORT void cosmic_gpu_sample(const uint16_t* prompt, int prompt_len, uint16_t* out_buf, int max_new, float temp, uint64_t seed) {
    if (prompt_len <= 0 || max_new <= 0) return; // empty prompt would read logits at position -1
    uint64_t saved = g_rng;
    // Mix small integer seeds with SplitMix64 multiplier so xorshift64 never draws 0.0 on step 0!
    g_rng = ((seed ? seed : 42ULL) ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
    xorshift64(); xorshift64(); xorshift64();
    int B = G.B, T = G.T, V = G.V;
    uint16_t* h_idx = (uint16_t*)calloc((size_t)B * T, sizeof(uint16_t));
    float* h_log = (float*)malloc((size_t)V * sizeof(float));

    // Keep the WHOLE prompt in out_buf (callers read generated tokens from out_buf[prompt_len..]);
    // the loop below already feeds only the most recent T tokens to the model.
    // (Previously a prompt longer than T-1 was cut to its FIRST T-1 tokens, dropping the newest
    // context and writing generated tokens at the wrong offset.)
    int cur_len = prompt_len > 0 ? prompt_len : 0;
    memcpy(out_buf, prompt, (size_t)cur_len * sizeof(uint16_t));

    for (int s = 0; s < max_new; s++) {
        int ctx_len = (cur_len < T) ? cur_len : T;
        int start = cur_len - ctx_len;
        memcpy(h_idx, out_buf + start, (size_t)ctx_len * sizeof(uint16_t));
        // Run only the tokens that exist (rounded up to 64 for Tensor-Core-friendly shapes)
        // instead of the full T window: the model is causal (past_diff = 0), so the logits at
        // position ctx_len-1 are identical, and short contexts become up to T/64x cheaper.
        int Tc = ((ctx_len + 63) / 64) * 64;
        if (Tc > T) Tc = T;
        if (ctx_len < Tc) memset(h_idx + ctx_len, 0, (size_t)(Tc - ctx_len) * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)Tc * sizeof(uint16_t), cudaMemcpyHostToDevice));
        forward_pass(1, Tc, G.d_idx, 0, 0);
        CUDA_CHECK(cudaMemcpy(h_log, G.logits + (size_t)(ctx_len - 1) * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));

        // Mask reserved @ meta-tokens (0..7) during plain-text sampling
        int v_start = (V > 16) ? 8 : 0;
        for (int v = 0; v < v_start; v++) h_log[v] = -1e30f;
        float mx = h_log[v_start];
        for (int v = v_start + 1; v < V; v++) if (h_log[v] > mx) mx = h_log[v];
        float sm = 0.0f;
        for (int v = v_start; v < V; v++) { h_log[v] = expf((h_log[v] - mx) / fmaxf(temp, 1e-4f)); sm += h_log[v]; }
        float r = rand_uniform() * sm, cdf = 0.0f;
        uint16_t nxt = (uint16_t)(V - 1);
        for (int v = v_start; v < V; v++) { cdf += h_log[v]; if (r <= cdf) { nxt = (uint16_t)v; break; } }
        out_buf[cur_len++] = nxt;
    }
    free(h_idx); free(h_log);
    g_rng = saved;
}

// ---------------------------------------------------------------------------
// Cosmic Inference Engine: session API (begin = prefill the prompt, next = sample one token and advance).
// ---------------------------------------------------------------------------
static void dec_alloc(void) {
    if (g_dec.mem) return;
    size_t L = (size_t)G.L, D = (size_t)G.D, T = (size_t)G.T, KN = (size_t)G.KN_D;
    CUDA_CHECK(cudaMalloc(&g_dec.mem, L * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_dec.kp, L * KN_MAX_VOCAB * sizeof(int16_t)));
    CUDA_CHECK(cudaMalloc(&g_dec.kh, L * T * KN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&g_dec.d_toks, 5 * sizeof(int)));
    g_dec.T = G.T;
    if (G.use_sq && !g_sq_master_fwd && G.E > 1) { // table of every expert's 4-bit tensor locations
        std::vector<DecExp> h((size_t)L * G.E);
        for (int l = 0; l < G.L; l++) for (int e = 0; e < G.E; e++) {
            DecExp& x = h[(size_t)l * G.E + e];
            x.gu_rel = G.off_ffn_gu[l][e] - G.trunk_params; x.dn_rel = G.off_ffn_down[l][e] - G.trunk_params;
            x.gu_blk = G.blk_ffn_gu[l][e] - G.trunk_blocks; x.dn_blk = G.blk_ffn_down[l][e] - G.trunk_blocks;
            x.gu_tid = sq_tid(G.off_ffn_gu[l][e]); x.dn_tid = sq_tid(G.off_ffn_down[l][e]);
        }
        CUDA_CHECK(cudaMalloc(&g_dec.exp_tab, h.size() * sizeof(DecExp)));
        CUDA_CHECK(cudaMemcpy(g_dec.exp_tab, h.data(), h.size() * sizeof(DecExp), cudaMemcpyHostToDevice));
    }
}

// Runs the token at position g_dec.lt through the whole model; its logits end up in G.logits row 0.
static void dec_step(int tok) {
    int D = G.D, blk = 256;
    for (int k = 4; k > 0; k--) g_dec.hist[k] = g_dec.hist[k - 1];
    g_dec.hist[0] = tok;
    CUDA_CHECK(cudaMemcpy(g_dec.d_toks, g_dec.hist, 5 * sizeof(int), cudaMemcpyHostToDevice));
    rbias_ensure();
    const __nv_bfloat16* w_emb = get_w_bf16(G.off_tok_emb, G.blk_tok_emb, (size_t)G.V * D, G.w_stage_bf16);
    const __nv_bfloat16* w_c5  = get_w_bf16(G.off_emb_conv5, G.blk_emb_conv5, (size_t)5 * D, G.w_stage2_bf16);
    emb_decode_kernel<<<(D + blk - 1) / blk, blk>>>(g_dec.d_toks, w_emb, w_c5, G.x_cur, D, g_dec.lt);
    for (int l = 0; l < G.L; l++) {
        forward_layer(l, 1, 1, NULL, 0, G.t4, 0);
        CUDA_CHECK(cudaMemcpyAsync(G.x_cur, G.t4, (size_t)D * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    }
    rmsnorm_fwd_bf16_kernel<<<1, 128, 128 * sizeof(float)>>>(
        G.x_cur, get_w_bf16(G.off_ln_f_w, G.blk_ln_f_w, (size_t)D, G.w_stage_bf16), G.h_final_bf16, G.inv_final, 1, D);
    linear_fwd_bf16_in(G.h_final_bf16, G.off_lm_head, G.blk_lm_head, G.logits, 1, D, G.V);
    g_dec.prev_tok = tok;
    g_dec.lt++;
}

// Prefill the prompt (state afterwards = state of the training forward after those tokens).
// Returns the number of prompt tokens consumed, or -1 if the prompt does not fit in --seq.
EXPORT int cosmic_gpu_dec_begin(const uint16_t* prompt, int prompt_len, uint64_t seed) {
    if (prompt_len <= 0 || prompt_len >= G.T) return -1;
    dec_alloc();
    g_dec.active = 1; g_dec.lt = 0; g_dec.prev_tok = -1;
    for (int k = 0; k < 5; k++) g_dec.hist[k] = 0;
    g_rng = ((seed ? seed : 42ULL) ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
    xorshift64(); xorshift64(); xorshift64();
    for (int i = 0; i < prompt_len; i++) dec_step((int)prompt[i]);
    return prompt_len;
}

// Copy the current next-token logits (V floats) to the host.
EXPORT void cosmic_gpu_dec_logits(float* out) {
    CUDA_CHECK(cudaMemcpy(out, G.logits, (size_t)G.V * sizeof(float), cudaMemcpyDeviceToHost));
}

// Sample the next token from the current logits (same rule as cosmic_gpu_sample: reserved meta tokens masked,
// temperature softmax) and advance the state by that token. Returns -1 when the context is full.
EXPORT int cosmic_gpu_dec_next(float temp, float rep_penalty, const uint16_t* recent, int n_recent) {
    if (!g_dec.active || g_dec.lt >= g_dec.T) return -1;
    int V = G.V;
    std::vector<float> h_log((size_t)V);
    CUDA_CHECK(cudaMemcpy(h_log.data(), G.logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    if (rep_penalty > 1.0f && recent && n_recent > 0) { // classic repetition penalty over the recent tokens
        for (int i = 0; i < n_recent; i++) {
            int tk = (int)recent[i];
            if (tk < 0 || tk >= V) continue;
            h_log[tk] = h_log[tk] > 0.0f ? h_log[tk] / rep_penalty : h_log[tk] * rep_penalty;
        }
    }
    int v_start = (V > 16) ? 8 : 0;
    for (int v = 0; v < v_start; v++) h_log[v] = -1e30f;
    float mx = h_log[v_start];
    for (int v = v_start + 1; v < V; v++) if (h_log[v] > mx) mx = h_log[v];
    float sm = 0.0f;
    for (int v = v_start; v < V; v++) { h_log[v] = expf((h_log[v] - mx) / fmaxf(temp, 1e-4f)); sm += h_log[v]; }
    float r = rand_uniform() * sm, cdf = 0.0f;
    int nxt = V - 1;
    for (int v = v_start; v < V; v++) { cdf += h_log[v]; if (r <= cdf) { nxt = v; break; } }
    dec_step(nxt);
    return nxt;
}

EXPORT void cosmic_gpu_dec_end(void) { g_dec.active = 0; }

// Gate test: the logits of the stateful decoder after `ctx` must equal the training forward's logits at the last
// position. Reports the max abs difference over the V logits, whether the argmax agrees, and the largest logit.
EXPORT void cosmic_gpu_dec_check(const uint16_t* ctx, int n, float* max_abs_diff, int* argmax_equal, float* max_logit) {
    int T = G.T, V = G.V;
    std::vector<uint16_t> h_idx((size_t)T, 0);
    memcpy(h_idx.data(), ctx, (size_t)n * sizeof(uint16_t));
    int Tc = ((n + 63) / 64) * 64; if (Tc > T) Tc = T;
    g_dec.active = 0;
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx.data(), (size_t)Tc * sizeof(uint16_t), cudaMemcpyHostToDevice));
    forward_pass(1, Tc, G.d_idx, 0, 0);
    std::vector<float> a((size_t)V), b((size_t)V);
    CUDA_CHECK(cudaMemcpy(a.data(), G.logits + (size_t)(n - 1) * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
    // Noise floor: the same training forward at a different padded length (different GEMM shapes, same causal
    // logits). MoE top-2 routing can flip between near-tied experts when the rounding changes, so this tells how
    // much of any decoder difference is inherent to the model rather than a decoder bug.
    {
        int Tc2 = Tc + 64 <= T ? Tc + 64 : Tc - 64;
        if (Tc2 >= n) {
            CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx.data(), (size_t)Tc2 * sizeof(uint16_t), cudaMemcpyHostToDevice));
            forward_pass(1, Tc2, G.d_idx, 0, 0);
            std::vector<float> c((size_t)V);
            CUDA_CHECK(cudaMemcpy(c.data(), G.logits + (size_t)(n - 1) * V, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost));
            float fl = 0.0f; for (int v = 0; v < V; v++) fl = fmaxf(fl, fabsf(a[v] - c[v]));
            printf("  [DECODE CHECK] shape noise floor (training forward at T=%d vs T=%d): max |logit diff| = %.3e\n", Tc, Tc2, fl);
        }
    }
    cosmic_gpu_dec_begin(ctx, n, 1);
    cosmic_gpu_dec_logits(b.data());
    g_dec.active = 0;
    float md = 0.0f, ml = 0.0f; int ia = 0, ib = 0;
    for (int v = 0; v < V; v++) {
        md = fmaxf(md, fabsf(a[v] - b[v])); ml = fmaxf(ml, fabsf(a[v]));
        if (a[v] > a[ia]) ia = v;
        if (b[v] > b[ib]) ib = v;
    }
    *max_abs_diff = md; *argmax_equal = (ia == ib); *max_logit = ml;
}

// ---------------------------------------------------------------------------
// 7. Native `.ccosmic` (CSM6 BF16 / CSM7 Block-64 INT8) Checkpoint Save/Load
// ---------------------------------------------------------------------------
static int stream_d2f(FILE* fp, const void* d_ptr, size_t total_bytes) {
    const size_t CHUNK = 16 * 1024 * 1024;
    void* buf = malloc(CHUNK);
    if (!buf) return -1;
    const char* p = (const char*)d_ptr;
    size_t left = total_bytes;
    while (left > 0) {
        size_t n = left < CHUNK ? left : CHUNK;
        CUDA_CHECK(cudaMemcpy(buf, p, n, cudaMemcpyDefault)); // Default: SQ masters live in pinned RAM
        if (fwrite(buf, 1, n, fp) != n) { free(buf); return -2; }
        p += n; left -= n;
    }
    free(buf);
    return 0;
}

static int stream_f2d(FILE* fp, void* d_ptr, size_t total_bytes) {
    const size_t CHUNK = 16 * 1024 * 1024;
    void* buf = malloc(CHUNK);
    if (!buf) return -1;
    char* p = (char*)d_ptr;
    size_t left = total_bytes;
    while (left > 0) {
        size_t n = left < CHUNK ? left : CHUNK;
        if (fread(buf, 1, n, fp) != n) { free(buf); return -2; }
        CUDA_CHECK(cudaMemcpy(p, buf, n, cudaMemcpyDefault));
        p += n; left -= n;
    }
    free(buf);
    return 0;
}

static int stream_h2f(FILE* fp, const void* h_ptr, size_t total_bytes) {
    return (fwrite(h_ptr, 1, total_bytes, fp) == total_bytes) ? 0 : -2;
}

static int stream_f2h(FILE* fp, void* h_ptr, size_t total_bytes) {
    return (fread(h_ptr, 1, total_bytes, fp) == total_bytes) ? 0 : -2;
}

// Checkpoints always store momentum in the INT8 layout (value = i8 / 127 * block scale), so --opt4 runs can
// resume any checkpoint and any run can resume an --opt4 checkpoint. Save expands each nibble to the nearest
// INT8 value; load picks the nearest 4-bit level (deterministic).
static int m4_save_as_i8(FILE* fp) {
    const size_t CH = (size_t)1 << 24; // elements per chunk (even)
    std::vector<int8_t> packed(CH / 2), out(CH);
    for (size_t e = 0; e < G.num_params; e += CH) {
        size_t n = (G.num_params - e < CH) ? G.num_params - e : CH;
        size_t nb = (n + 1) / 2;
        if (G.use_pinned_opt) memcpy(packed.data(), G.m_i8 + e / 2, nb);
        else CUDA_CHECK(cudaMemcpy(packed.data(), G.m_i8 + e / 2, nb, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; i++) {
            unsigned b = (unsigned)(uint8_t)packed[i / 2];
            out[i] = m4_nib_to_i8((i & 1) ? (b >> 4) : (b & 15u));
        }
        if (fwrite(out.data(), 1, n, fp) != n) return -4;
    }
    return 0;
}
static int m4_load_from_i8(FILE* fp) {
    const size_t CH = (size_t)1 << 24;
    std::vector<int8_t> in(CH), packed(CH / 2);
    for (size_t e = 0; e < G.num_params; e += CH) {
        size_t n = (G.num_params - e < CH) ? G.num_params - e : CH;
        size_t nb = (n + 1) / 2;
        if (fread(in.data(), 1, n, fp) != n) return -5;
        for (size_t i = 0; i < nb; i++) {
            unsigned lo = m4_i8_to_nib(in[2 * i]), hi = (2 * i + 1 < n) ? m4_i8_to_nib(in[2 * i + 1]) : 0u;
            packed[i] = (int8_t)(uint8_t)(lo | (hi << 4));
        }
        if (G.use_pinned_opt) memcpy(G.m_i8 + e / 2, packed.data(), nb);
        else CUDA_CHECK(cudaMemcpy(G.m_i8 + e / 2, packed.data(), nb, cudaMemcpyHostToDevice));
    }
    return 0;
}

EXPORT int cosmic_gpu_save_ckpt(const char* path) {
    opt_drain();
    FILE* fp = fopen(path, "wb");
    if (!fp) return -1;
    CUDA_CHECK(cudaDeviceSynchronize());
    // Magic encodes weight format AND knowledge.rs lookup mode:
    //   "CSM6"/"CSM7" = BF16 / INT8-SR weights, legacy lookup (all checkpoints before the fix)
    //   "CSK6"/"CSK7" = BF16 / INT8-SR weights, induction lookup
    //   "CSV2"/"CSV3" = Cosmic V2 (Cosmic Attention slots on), BF16 / INT8-SR weights, induction lookup
    uint32_t magic = g_kn_legacy ? (G.use_int8_w ? 0x43534D37u : 0x43534D36u)
                                 : (G.use_int8_w ? 0x43534B37u : 0x43534B36u);
    if (G.SLOTS_M > 0) {
        if (g_kn_legacy) { fclose(fp); return -4; }
        magic = G.use_int8_w ? 0x43535633u : 0x43535632u;
    }
    uint32_t hdr[12] = {
        magic,
        (uint32_t)G.V, (uint32_t)G.L, (uint32_t)G.D, (uint32_t)G.F, (uint32_t)G.KN_D,
        (uint32_t)G.E, (uint32_t)G.TOP_K,
        (uint32_t)G.step, (uint32_t)(G.num_params & 0xFFFFFFFFULL),
        (uint32_t)(G.num_params >> 32), (uint32_t)G.num_blocks
    };
    if (fwrite(hdr, sizeof(uint32_t), 12, fp) != 12) { fclose(fp); return -2; }
    int rc = 0;
    if (G.use_int8_w) {
        rc |= stream_d2f(fp, G.params_bf16, G.trunk_params * sizeof(__nv_bfloat16));
        rc |= stream_d2f(fp, G.params_i8,   G.expert_params * sizeof(int8_t));
        rc |= stream_d2f(fp, G.w_scale,     G.expert_blocks * sizeof(__half));
    } else {
        rc |= stream_d2f(fp, G.params_bf16, G.num_params * sizeof(__nv_bfloat16));
    }
    if (g_m4) {
        rc |= m4_save_as_i8(fp);
        if (G.use_pinned_opt) {
            rc |= stream_h2f(fp, G.m_scale, G.num_blocks * sizeof(__half));
            rc |= stream_h2f(fp, G.v_rms,   G.num_blocks * sizeof(__half));
        } else {
            rc |= stream_d2f(fp, G.m_scale, G.num_blocks * sizeof(__half));
            rc |= stream_d2f(fp, G.v_rms,   G.num_blocks * sizeof(__half));
        }
    } else if (G.use_pinned_opt) {
        rc |= stream_h2f(fp, G.m_i8,    G.num_params * sizeof(int8_t));
        rc |= stream_h2f(fp, G.m_scale, G.num_blocks * sizeof(__half));
        rc |= stream_h2f(fp, G.v_rms,   G.num_blocks * sizeof(__half));
    } else {
        rc |= stream_d2f(fp, G.m_i8,    G.num_params * sizeof(int8_t));
        rc |= stream_d2f(fp, G.m_scale, G.num_blocks * sizeof(__half));
        rc |= stream_d2f(fp, G.v_rms,   G.num_blocks * sizeof(__half));
    }
    rc |= rbias_write(fp);
    fclose(fp);
    return rc;
}

EXPORT int cosmic_gpu_load_ckpt(const char* path) {
    opt_drain();
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[12];
    if (fread(hdr, sizeof(uint32_t), 12, fp) != 12) { fclose(fp); return -2; }
    uint32_t legacy_magic = G.use_int8_w ? 0x43534D37u : 0x43534D36u;
    uint32_t fixed_magic  = G.use_int8_w ? 0x43534B37u : 0x43534B36u;
    if (G.SLOTS_M > 0) { legacy_magic = 0xFFFFFFFFu; fixed_magic = G.use_int8_w ? 0x43535633u : 0x43535632u; }
    size_t file_params = (size_t)hdr[9] | ((size_t)hdr[10] << 32);
    if ((hdr[0] != legacy_magic && hdr[0] != fixed_magic) || (int)hdr[1] != G.V || (int)hdr[2] != G.L ||
        file_params != G.num_params || (size_t)hdr[11] != G.num_blocks ||
        (int)hdr[3] != G.D || (int)hdr[4] != G.F || (int)hdr[5] != G.KN_D ||
        (int)hdr[6] != G.E || (int)hdr[7] != G.TOP_K) {
        fclose(fp);
        return -3;
    }
    G.step = (int)hdr[8];
    g_kn_legacy = (hdr[0] == legacy_magic) ? 1 : 0; // run the model with the lookup it was trained with
    int rc = 0;
    if (G.use_int8_w) {
        rc |= stream_f2d(fp, G.params_bf16, G.trunk_params * sizeof(__nv_bfloat16));
        rc |= stream_f2d(fp, G.params_i8,   G.expert_params * sizeof(int8_t));
        rc |= stream_f2d(fp, G.w_scale,     G.expert_blocks * sizeof(__half));
    } else {
        rc |= stream_f2d(fp, G.params_bf16, G.num_params * sizeof(__nv_bfloat16));
    }
    if (g_m4) {
        rc |= m4_load_from_i8(fp);
        if (G.use_pinned_opt) {
            rc |= stream_f2h(fp, G.m_scale, G.num_blocks * sizeof(__half));
            rc |= stream_f2h(fp, G.v_rms,   G.num_blocks * sizeof(__half));
        } else {
            rc |= stream_f2d(fp, G.m_scale, G.num_blocks * sizeof(__half));
            rc |= stream_f2d(fp, G.v_rms,   G.num_blocks * sizeof(__half));
        }
    } else if (G.use_pinned_opt) {
        rc |= stream_f2h(fp, G.m_i8,    G.num_params * sizeof(int8_t));
        rc |= stream_f2h(fp, G.m_scale, G.num_blocks * sizeof(__half));
        rc |= stream_f2h(fp, G.v_rms,   G.num_blocks * sizeof(__half));
    } else {
        rc |= stream_f2d(fp, G.m_i8,    G.num_params * sizeof(int8_t));
        rc |= stream_f2d(fp, G.m_scale, G.num_blocks * sizeof(__half));
        rc |= stream_f2d(fp, G.v_rms,   G.num_blocks * sizeof(__half));
    }
    if (rc == 0) rbias_read(fp);
    fclose(fp);
    if (rc == 0) sq_refresh_all(); // SQ: palettes + codes from the loaded INT8 masters
    return rc == 0 ? G.step : rc;
}

// ---------------------------------------------------------------------------
// 8. COSMIC CODEBOOK COMPRESSION (.ccosmic-cb): Block-64 Custom 4-Bit / 2-Bit Palette!
//    Each block of 64 weights learns its own optimal 16-value (4-bit) or 4-value (2-bit)
//    palette via 4-step Lloyd-Max k-means — zero rigid 1-bit/ternary collapse!
// ---------------------------------------------------------------------------
static inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(float));
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// ---------------------------------------------------------------------------
// Cosmic Quantization (--cq) exports: switch, self-test, routing agreement
// ---------------------------------------------------------------------------
EXPORT void cosmic_gpu_set_sq(int on, int refit) { g_sq = on ? 1 : 0; if (refit >= 0) g_sq_refit = refit; } // before init

// Self-test (SQ on only). (1) Palettes: sorted, inside [-1, 1], lookup table = nearest palette value.
// (2) Dequant: GPU expert weights vs a CPU reference (palette[code] * scale -> BF16), must be bit-identical.
// (3) Codes: every GPU code is the nearest palette value to its INT8 master, for start-up codes AND for codes
//     written by one real optimizer update (the update is undone afterwards). (4) SQ vs master relative RMSE.
EXPORT int cosmic_gpu_sq_selftest(long long* out_dq_bad, long long* out_code_bad, double* out_rel_rmse, int* out_moved) {
    *out_dq_bad = 0; *out_code_bad = 0; *out_rel_rmse = 0.0; *out_moved = 0;
    if (!G.use_sq) return 0;
    opt_drain();
    CUDA_CHECK(cudaDeviceSynchronize());
    int nt = G.sq_ntens, fails = 0;
    std::vector<float> pal((size_t)nt * 16);
    std::vector<uint8_t> lut((size_t)nt * 256);
    CUDA_CHECK(cudaMemcpy(pal.data(), G.sq_pal, pal.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lut.data(), G.sq_lut, lut.size(), cudaMemcpyDeviceToHost));
    auto nearest = [&](int t, float xv) {
        const float* p = pal.data() + (size_t)t * 16;
        int b = 0; float bd = fabsf(xv - p[0]);
        for (int k = 1; k < 16; k++) { float d = fabsf(xv - p[k]); if (d < bd) { bd = d; b = k; } }
        return b;
    };
    for (int t = 0; t < nt; t++) {
        const float* p = pal.data() + (size_t)t * 16;
        for (int k = 0; k < 16; k++) if (!(fabsf(p[k]) <= 1.02f) || (k && !(p[k] > p[k - 1]))) { fails++; break; }
        for (int j = 1; j < 256; j++) if (lut[(size_t)t * 256 + j] != nearest(t, (float)(j - 128) / 127.0f)) { fails++; break; }
    }
    long long dq_bad = 0, code_bad = 0;
    double se = 0.0, sw = 0.0;
    auto check_tensor = [&](int t) {
        const SqTensor& q = g_sq_tens[t];
        size_t rel = q.off - G.trunk_params, nblk = q.cnt / VOPT_BLK;
        std::vector<uint8_t> codes(q.cnt / 2);
        std::vector<__half> sc(nblk);
        std::vector<uint16_t> gw(q.cnt);
        CUDA_CHECK(cudaMemcpy(codes.data(), G.sq_codes + rel / 2, codes.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sc.data(), G.w_scale + (q.blk - G.trunk_blocks), nblk * sizeof(__half), cudaMemcpyDeviceToHost));
        const __nv_bfloat16* W = get_w_bf16(q.off, q.blk, q.cnt, G.w_stage_bf16);
        CUDA_CHECK(cudaMemcpy(gw.data(), W, q.cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        const int8_t* mst = G.params_i8 + rel;
        const float* p = pal.data() + (size_t)t * 16;
        for (size_t i = 0; i < q.cnt; i++) {
            int c = (codes[i >> 1] >> ((i & 1) * 4)) & 15;
            float s = __half2float(sc[i / VOPT_BLK]);
            if (f32_to_bf16_bits(p[c] * s) != gw[i]) dq_bad++;
            if (c != nearest(t, (float)mst[i] / 127.0f)) code_bad++;
            double m = (double)mst[i] * s / 127.0, v = (double)p[c] * s;
            se += (v - m) * (v - m); sw += m * m;
        }
    };
    int pick[4] = {0, 1, nt - 2, nt - 1};
    for (int k = 0; k < 4; k++) if (pick[k] >= 0 && (k == 0 || pick[k] > pick[k - 1])) check_tensor(pick[k]);

    { // one real update of tensor 0 through the SQ optimizer path, check its new codes, then undo it
        const SqTensor& q = g_sq_tens[0];
        size_t rel = q.off - G.trunk_params, nblk = q.cnt / VOPT_BLK, mb = MB(q.cnt);
        std::vector<int8_t> w0(q.cnt); std::vector<__half> s0(nblk); std::vector<uint8_t> c0(q.cnt / 2);
        std::vector<int8_t> m0(mb); std::vector<__half> ms0(nblk), vr0(nblk);
        memcpy(w0.data(), G.params_i8 + rel, q.cnt);
        CUDA_CHECK(cudaMemcpy(s0.data(), G.w_scale + (q.blk - G.trunk_blocks), nblk * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(c0.data(), G.sq_codes + rel / 2, c0.size(), cudaMemcpyDeviceToHost));
        memcpy(m0.data(), G.m_i8 + MB(q.off), mb);
        memcpy(ms0.data(), G.m_scale + q.blk, nblk * sizeof(__half));
        memcpy(vr0.data(), G.v_rms + q.blk, nblk * sizeof(__half));
        fill_hash_grad_kernel<<<(unsigned)((q.cnt + 255) / 256), 256>>>(G.grad_scratch, q.cnt, 99u);
        run_opt_step(q.off, q.blk, q.cnt, 1e-3f, 0.02f, 0.9f, 0.95f, 1.5f, 1.2f, 777u, 1, 1, 1.0f);
        opt_drain();
        CUDA_CHECK(cudaDeviceSynchronize());
        long long moved = 0;
        for (size_t i = 0; i < q.cnt; i++) moved += G.params_i8[rel + i] != w0[i];
        *out_moved = (int)(moved > 2147483647LL ? 2147483647LL : moved);
        if (moved == 0) fails++;
        check_tensor(0);
        memcpy(G.params_i8 + rel, w0.data(), q.cnt);
        CUDA_CHECK(cudaMemcpy(G.w_scale + (q.blk - G.trunk_blocks), s0.data(), nblk * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(G.sq_codes + rel / 2, c0.data(), c0.size(), cudaMemcpyHostToDevice));
        memcpy(G.m_i8 + MB(q.off), m0.data(), mb);
        memcpy(G.m_scale + q.blk, ms0.data(), nblk * sizeof(__half));
        memcpy(G.v_rms + q.blk, vr0.data(), nblk * sizeof(__half));
    }
    double rel_rmse = sw > 0.0 ? sqrt(se / sw) : 0.0;
    if (dq_bad || code_bad) fails++;
    if (!(rel_rmse < 0.25)) fails++;
    *out_dq_bad = dq_bad; *out_code_bad = code_bad; *out_rel_rmse = rel_rmse;
    return fails;
}

// Routing agreement on one batch: top-k expert set of every (layer, token) with the SQ experts vs with the INT8
// masters, each model running its own full forward. Tokens past the last scored target of a row (padding) are
// skipped. Returns 0 (or -1 when SQ is off / dense).
EXPORT int cosmic_gpu_sq_route_agreement(const uint16_t* h_idx, const uint16_t* h_tgt, long long* out_match, long long* out_total) {
    *out_match = 0; *out_total = 0;
    if (!G.use_sq || G.E <= 1) return -1;
    opt_drain();
    int B = G.B, T = G.T, N = B * T, K = G.TOP_K, L = G.L;
    size_t n_cap = (size_t)L * N * K;
    int* d_cap;
    CUDA_CHECK(cudaMalloc(&d_cap, n_cap * sizeof(int)));
    std::vector<int> a(n_cap), b(n_cap);
    CUDA_CHECK(cudaMemcpy(G.d_idx, h_idx, (size_t)N * sizeof(uint16_t), cudaMemcpyHostToDevice));
    g_route_cap = d_cap;
    forward_pass(B, T, G.d_idx, 0, 0);
    CUDA_CHECK(cudaMemcpy(a.data(), d_cap, n_cap * sizeof(int), cudaMemcpyDeviceToHost));
    g_sq_master_fwd = 1;
    forward_pass(B, T, G.d_idx, 0, 0);
    g_sq_master_fwd = 0;
    CUDA_CHECK(cudaMemcpy(b.data(), d_cap, n_cap * sizeof(int), cudaMemcpyDeviceToHost));
    g_route_cap = NULL;
    cudaFree(d_cap);
    long long match = 0, total = 0;
    for (int r = 0; r < B; r++) {
        int last = -1;
        for (int t = 0; t < T; t++) if (h_tgt[(size_t)r * T + t] != 0xFFFFu) last = t;
        for (int l = 0; l < L; l++)
            for (int t = 0; t <= last; t++) {
                const int* pa = a.data() + ((size_t)l * N + (size_t)r * T + t) * K;
                const int* pb = b.data() + ((size_t)l * N + (size_t)r * T + t) * K;
                int same = 1;
                for (int i = 0; i < K && same; i++) {
                    int found = 0;
                    for (int j = 0; j < K; j++) if (pa[i] == pb[j]) found = 1;
                    same = found;
                }
                match += same; total++;
            }
    }
    *out_match = match; *out_total = total;
    return 0;
}

EXPORT int cosmic_gpu_export_codebook(const char* path, int bits, double* out_rmse, double* out_mb) {
    opt_drain();
    if (G.SLOTS_M > 0) return -9; // codebook format does not record Cosmic Attention slots yet
    if (bits != 4 && bits != 2) bits = 4;
    int K = (bits == 4) ? 16 : 4;
    FILE* fp = fopen(path, "wb");
    if (!fp) return -1;

    uint32_t hdr[12] = {
        g_kn_legacy ? 0x43434236u : 0x43434B36u, // "CCB6" = legacy knowledge.rs lookup, "CCK6" = induction lookup
        (uint32_t)bits, (uint32_t)G.V, (uint32_t)G.L, (uint32_t)G.D, (uint32_t)G.F,
        (uint32_t)G.KN_D, (uint32_t)G.E, (uint32_t)G.TOP_K,
        (uint32_t)(G.num_params & 0xFFFFFFFFULL), (uint32_t)(G.num_params >> 32), (uint32_t)VOPT_BLK
    };
    if (fwrite(hdr, sizeof(uint32_t), 12, fp) != 12) { fclose(fp); return -2; }

    const size_t CHUNK_BLKS = 65536; // 65536 * 64 = 4M weights per chunk (~8 MB RAM)
    const size_t CHUNK_W = CHUNK_BLKS * VOPT_BLK;
    uint16_t* h_w = (uint16_t*)malloc(CHUNK_W * sizeof(uint16_t));
    size_t packed_per_blk = (bits == 4) ? (VOPT_BLK / 2) : (VOPT_BLK / 4);
    size_t out_blk_bytes = (size_t)K * sizeof(uint16_t) + packed_per_blk;
    uint8_t* out_buf = (uint8_t*)malloc(CHUNK_BLKS * out_blk_bytes);
    if (!h_w || !out_buf) { free(h_w); free(out_buf); fclose(fp); return -3; }

    double sq_err = 0.0;
    size_t total_bytes = 12 * sizeof(uint32_t);
    size_t done = 0;

    while (done < G.num_params) {
        size_t n = G.num_params - done;
        if (n > CHUNK_W) n = CHUNK_W;
        if (G.use_int8_w && done < G.trunk_params && done + n > G.trunk_params) {
            n = G.trunk_params - done;
        }
        size_t n_blks = (n + VOPT_BLK - 1) / VOPT_BLK;
        if (G.use_int8_w && done >= G.trunk_params) {
            size_t e_off = done - G.trunk_params;
            size_t e_blk = e_off / VOPT_BLK;
            int8_t* h_i8 = (int8_t*)malloc(n * sizeof(int8_t));
            __half* h_sc = (__half*)malloc(n_blks * sizeof(__half));
            CUDA_CHECK(cudaMemcpy(h_i8, G.params_i8 + e_off, n * sizeof(int8_t), cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(h_sc, G.w_scale + e_blk, n_blks * sizeof(__half), cudaMemcpyDeviceToHost));
            for (size_t b = 0; b < n_blks; b++) {
                float s = __half2float(h_sc[b]) * (1.0f / 127.0f);
                size_t cnt = (b * VOPT_BLK + VOPT_BLK <= n) ? VOPT_BLK : (n - b * VOPT_BLK);
                for (size_t i = 0; i < cnt; i++) {
                    h_w[b * VOPT_BLK + i] = f32_to_bf16_bits((float)h_i8[b * VOPT_BLK + i] * s);
                }
            }
            free(h_i8); free(h_sc);
        } else {
            CUDA_CHECK(cudaMemcpy(h_w, G.params_bf16 + done, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        }

        for (size_t b = 0; b < n_blks; b++) {
            float vals[VOPT_BLK];
            size_t cnt = (b * VOPT_BLK + VOPT_BLK <= n) ? VOPT_BLK : (n - b * VOPT_BLK);
            float mn = 1e30f, mx = -1e30f;
            for (size_t i = 0; i < cnt; i++) {
                float v = bf16_bits_to_f32(h_w[b * VOPT_BLK + i]);
                vals[i] = v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            for (size_t i = cnt; i < VOPT_BLK; i++) vals[i] = 0.0f;

            // Initialize K custom palette centers evenly across [mn, mx]
            float pal[16];
            float span = (mx - mn) > 1e-8f ? (mx - mn) : 1e-8f;
            for (int k = 0; k < K; k++) pal[k] = mn + span * ((float)k / (float)(K - 1));

            uint8_t idx[VOPT_BLK];
            // 4-iteration 1D Lloyd-Max k-means for optimal block-64 custom palette!
            for (int iter = 0; iter < 4; iter++) {
                float sum[16] = {0};
                int   num[16] = {0};
                for (size_t i = 0; i < cnt; i++) {
                    int best = 0;
                    float bd = fabsf(vals[i] - pal[0]);
                    for (int k = 1; k < K; k++) {
                        float d = fabsf(vals[i] - pal[k]);
                        if (d < bd) { bd = d; best = k; }
                    }
                    idx[i] = (uint8_t)best;
                    sum[best] += vals[i];
                    num[best]++;
                }
                for (int k = 0; k < K; k++) {
                    if (num[k] > 0) pal[k] = sum[k] / (float)num[k];
                }
            }
            for (size_t i = cnt; i < VOPT_BLK; i++) idx[i] = 0;

            uint8_t* dst = out_buf + b * out_blk_bytes;
            uint16_t pal_bf16[16];
            for (int k = 0; k < K; k++) pal_bf16[k] = f32_to_bf16_bits(pal[k]);
            memcpy(dst, pal_bf16, (size_t)K * sizeof(uint16_t));
            uint8_t* pdst = dst + (size_t)K * sizeof(uint16_t);

            for (size_t i = 0; i < cnt; i++) {
                float rec = bf16_bits_to_f32(pal_bf16[idx[i]]);
                double err = (double)vals[i] - (double)rec;
                sq_err += err * err;
            }
            if (bits == 4) {
                for (size_t i = 0; i < VOPT_BLK; i += 2) {
                    pdst[i / 2] = (uint8_t)((idx[i] & 0x0Fu) | ((idx[i + 1] & 0x0Fu) << 4));
                }
            } else {
                for (size_t i = 0; i < VOPT_BLK; i += 4) {
                    pdst[i / 4] = (uint8_t)((idx[i] & 3u) | ((idx[i + 1] & 3u) << 2) |
                                            ((idx[i + 2] & 3u) << 4) | ((idx[i + 3] & 3u) << 6));
                }
            }
        }
        size_t wb = n_blks * out_blk_bytes;
        if (fwrite(out_buf, 1, wb, fp) != wb) { free(h_w); free(out_buf); fclose(fp); return -4; }
        total_bytes += wb;
        done += n;
    }

    free(h_w); free(out_buf);
    if (rbias_write(fp) != 0) { fclose(fp); return -4; }
    total_bytes += G.E > 1 ? sizeof(uint32_t) + (size_t)G.L * G.E * sizeof(float) : 0;
    fclose(fp);
    if (out_rmse) *out_rmse = sqrt(sq_err / (double)G.num_params);
    if (out_mb)   *out_mb   = (double)total_bytes / (1024.0 * 1024.0);
    return 0;
}

EXPORT int cosmic_gpu_load_codebook(const char* path) {
    if (G.SLOTS_M > 0) return -9;
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[12];
    if (fread(hdr, sizeof(uint32_t), 12, fp) != 12) { fclose(fp); return -2; }
    if ((hdr[0] != 0x43434236u && hdr[0] != 0x43434B36u) || (int)hdr[2] != G.V || (int)hdr[3] != G.L ||
        (int)hdr[4] != G.D || (int)hdr[5] != G.F || (int)hdr[6] != G.KN_D ||
        (int)hdr[7] != G.E || (int)hdr[8] != G.TOP_K) {
        fclose(fp);
        return -3;
    }
    g_kn_legacy = (hdr[0] == 0x43434236u) ? 1 : 0;
    int bits = (int)hdr[1];
    int K = (bits == 4) ? 16 : 4;
    const size_t CHUNK_BLKS = 65536;
    const size_t CHUNK_W = CHUNK_BLKS * VOPT_BLK;
    size_t packed_per_blk = (bits == 4) ? (VOPT_BLK / 2) : (VOPT_BLK / 4);
    size_t in_blk_bytes = (size_t)K * sizeof(uint16_t) + packed_per_blk;
    uint16_t* h_w = (uint16_t*)malloc(CHUNK_W * sizeof(uint16_t));
    uint8_t* in_buf = (uint8_t*)malloc(CHUNK_BLKS * in_blk_bytes);
    if (!h_w || !in_buf) { free(h_w); free(in_buf); fclose(fp); return -4; }

    size_t done = 0;
    while (done < G.num_params) {
        size_t n = G.num_params - done;
        if (n > CHUNK_W) n = CHUNK_W;
        if (G.use_int8_w && done < G.trunk_params && done + n > G.trunk_params) {
            n = G.trunk_params - done;
        }
        size_t n_blks = (n + VOPT_BLK - 1) / VOPT_BLK;
        size_t rb = n_blks * in_blk_bytes;
        if (fread(in_buf, 1, rb, fp) != rb) { free(h_w); free(in_buf); fclose(fp); return -5; }
        for (size_t b = 0; b < n_blks; b++) {
            const uint8_t* src = in_buf + b * in_blk_bytes;
            uint16_t pal[16];
            memcpy(pal, src, (size_t)K * sizeof(uint16_t));
            const uint8_t* psrc = src + (size_t)K * sizeof(uint16_t);
            size_t cnt = (b * VOPT_BLK + VOPT_BLK <= n) ? VOPT_BLK : (n - b * VOPT_BLK);
            for (size_t i = 0; i < cnt; i++) {
                uint8_t code = (bits == 4)
                    ? (uint8_t)((psrc[i / 2] >> ((i & 1) * 4)) & 0x0Fu)
                    : (uint8_t)((psrc[i / 4] >> ((i & 3) * 2)) & 3u);
                h_w[b * VOPT_BLK + i] = pal[code];
            }
        }
        if (G.use_int8_w && done >= G.trunk_params) {
            size_t e_off = done - G.trunk_params;
            size_t e_blk = e_off / VOPT_BLK;
            int8_t* h_i8 = (int8_t*)malloc(n * sizeof(int8_t));
            __half* h_sc = (__half*)malloc(n_blks * sizeof(__half));
            for (size_t b = 0; b < n_blks; b++) {
                size_t cnt = (b * VOPT_BLK + VOPT_BLK <= n) ? VOPT_BLK : (n - b * VOPT_BLK);
                float amax = 1e-6f;
                for (size_t i = 0; i < cnt; i++) {
                    float v = fabsf(bf16_bits_to_f32(h_w[b * VOPT_BLK + i]));
                    if (v > amax) amax = v;
                }
                h_sc[b] = __float2half(amax);
                float inv_s = 127.0f / amax;
                for (size_t i = 0; i < cnt; i++) {
                    float q = rintf(bf16_bits_to_f32(h_w[b * VOPT_BLK + i]) * inv_s);
                    h_i8[b * VOPT_BLK + i] = (int8_t)fmaxf(-127.0f, fminf(127.0f, q));
                }
            }
            CUDA_CHECK(cudaMemcpy(G.params_i8 + e_off, h_i8, n * sizeof(int8_t), cudaMemcpyDefault));
            CUDA_CHECK(cudaMemcpy(G.w_scale + e_blk, h_sc, n_blks * sizeof(__half), cudaMemcpyHostToDevice));
            free(h_i8); free(h_sc);
        } else {
            CUDA_CHECK(cudaMemcpy(G.params_bf16 + done, h_w, n * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        done += n;
    }
    free(h_w); free(in_buf);
    rbias_read(fp);
    fclose(fp);
    sq_refresh_all();
    return 0;
}

} // extern "C"
