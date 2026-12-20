/*
 * Bespoke SM121 MoE Kernels for thinkingmachines/Inkling-2-Mini:
 *   - FP32 Sigmoid Top-8 Router (biased selection, unbiased normalized weights * 8.0):
 *       * M == 1  : Single-kernel 64-CTA fused scores + L2-coherent 1-warp register top-8
 *       * M >= 128: BF16 Tensor-Core tiled router GEMM + 1-warp register top-8
 *       * 2..127  : Multi-CTA vectorized 256-bit scores + 1-warp register top-8
 *   - Native NVFP4 (L0..19) & MXFP8 (L20..23) MoE Experts:
 *       * M < 8   : Tail-free 128-bit/256-bit L2::evict_first decode kernels
 *       * M >= 8  : Zero-host-sync, CUDA-Graph-safe GPU token-sorted BF16 Tensor-Core
 *                   grouped MoE (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
 *                   with overlapped weight prefetch, STS.128 activation staging,
 *                   register-fused lane^4 SoftcappedSwiGLU(4, 25), and deterministic
 *                   FP32 weighted scatter-reduce.
 */

#include "core/sm121_nvfp4_prefill.cuh"
#include "inkling2_common.cuh"
#include "inkling2_kernels.h"

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace sparkles {
namespace ink2 {

namespace {

/* ============================================================================
 * 0. SM121 Device Helpers for Coherent Loads, MXFP8/NVFP4 BF16 TC Unpack, Subwarps
 * ============================================================================ */

/* Belady final-pass L2 cache policy selector (branchless in K-loop!):
 *   - evict_w == true  (final or single pass over expert): L2::evict_first (streaming, zero L2 pollution)
 *   - evict_w == false (earlier pass of multi-tile expert): L2::evict_normal (keep L2-warm for next tile) */
__device__ __forceinline__ uint64_t l2_policy_for_tile(bool evict_w) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_w) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_w;
#endif
    return (uint64_t)pol;
}

__device__ __forceinline__ float ld_coherent_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t atom_global_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
#else
    prev = atomicAdd(addr, val);
#endif
    return prev;
}

bool ink2_prefill_moe_want_nvfp4_2term() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_PREFILL_MOE");
        if (v && (std::strcmp(v, "nvfp4_2term") == 0 || std::strcmp(v, "1") == 0)) {
            cached = 1;
        } else if (v && (std::strcmp(v, "w4a16") == 0 || std::strcmp(v, "0") == 0)) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

bool ink2_prefill_mxfp8_moe_want_omma() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_PREFILL_MXFP8_MOE");
        if (v && (std::strcmp(v, "bf16") == 0 || std::strcmp(v, "0") == 0 ||
                  std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

__device__ __forceinline__ float subwarp_sum16(float v, uint32_t hmask) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(hmask, v, off);
    return v;
}

__device__ __forceinline__ float subwarp_sum8(float v, uint32_t qmask) {
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(qmask, v, off);
    return v;
}

/* Multiply packed BF16x2 by BF16x2 scale on SM121. */
__device__ __forceinline__ uint32_t mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Convert MXFP8 UE8M0 scale byte 2^(s - 127) to packed BF16x2 (exact power of 2 in BF16). */
__device__ __forceinline__ uint32_t ue8m0_to_bf16x2(uint8_t s) {
    uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

/* SM121 hardware MUFU.TANH (~2 ULP) + 1-step NR sigmoid for prefill MoE SwiGLU epilogue (0 CALL.REL). */
__device__ __forceinline__ float fast_tanh_f32_sm121(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_softcapped_swiglu(float g, float u) {
    const float sg = fast_tanh_f32_sm121(g * (1.0f / INK2_GATE_SOFTCAP)) * INK2_GATE_SOFTCAP;
    const float su = fast_tanh_f32_sm121(u * (1.0f / INK2_UP_SOFTCAP)) * INK2_UP_SOFTCAP;
    return sg * fast_sigmoid_f32(g) * su;
}

__device__ __forceinline__ uint32_t swiz_k64_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ (tok & 1u);
}

__device__ __forceinline__ uint32_t swiz_sw8(uint32_t row, uint32_t c_u4) {
    return c_u4 ^ (row & 7u);
}

/* 1-warp (32-thread) register-only exact top-8 selection over 128 experts (4 experts/lane).
 * Matches exact biased selection + unbiased normalized weights * 8.0 + smaller-ID tie break. */
__device__ __forceinline__ void router_warp_topk_128(
    const float (&bv_in)[4],
    const float (&sv_in)[4],
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_w)
{
    const uint32_t lane = threadIdx.x & 31u;
    float bv[4] = {bv_in[0], bv_in[1], bv_in[2], bv_in[3]};
    int32_t sel_i[INK2_TOP_K];
    float   sel_s[INK2_TOP_K];
    float   sum_w = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        float best_v = bv[0];
        uint32_t best_id = lane;
        #pragma unroll
        for (uint32_t i = 1u; i < 4u; ++i) {
            const uint32_t eid = lane + i * 32u;
            if (bv[i] > best_v || (bv[i] == best_v && eid < best_id)) {
                best_v = bv[i];
                best_id = eid;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        float win_s = 0.0f;
        if ((best_id & 31u) == lane) {
            const uint32_t wi = best_id >> 5;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i == wi) {
                    win_s = sv_in[i];
                    bv[i] = -FLT_MAX;
                }
            }
        }
        win_s = __shfl_sync(0xffffffffu, win_s, (int)(best_id & 31u));
        if (lane == 0u) {
            sel_i[k] = (int32_t)best_id;
            sel_s[k] = win_s;
            sum_w += win_s;
        }
    }

    if (lane == 0u) {
        const float scale = INK2_ROUTE_SCALE / (sum_w + 1.0e-20f);
        #pragma unroll
        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
            out_idx[k] = sel_i[k];
            out_w[k]   = sel_s[k] * scale;
        }
    }
}

/* ============================================================================
 * 1. Lazy Zero-Sync GPU Scratch (Prefill Grouped MoE + M=1 Router Done Counter)
 *    Never calls cudaFree in static destructor (safe on CUDA runtime teardown).
 * ============================================================================ */

struct TileMeta {
    uint16_t expert;
    uint16_t tok_cnt;
    uint32_t tok_start;
    uint32_t done_cnt;
    uint32_t _pad;
};

struct MoeScratchState {
    std::mutex mu;
    uint32_t* d_router_done = nullptr;     /* [1] self-resetting atomic counter for M=1 fused router */

    uint32_t  cap_M = 0u;
    uint32_t* d_counts = nullptr;          /* [128] */
    uint32_t* d_offsets = nullptr;         /* [128] */
    uint32_t* d_write_pos = nullptr;       /* [128] */
    uint32_t* d_num_tiles = nullptr;       /* [4] [0]=n_tc (or n_tiles), [1]=n_gemv */
    TileMeta* d_tiles = nullptr;           /* [max_tiles] */
    int32_t*  d_sorted_tok = nullptr;      /* [cap_M * 8] -> mk */
    int32_t*  d_tok_to_sorted = nullptr;   /* [cap_M * 8] -> sorted pos */
    __nv_bfloat16* d_sorted_out = nullptr; /* [cap_M * 8, INK2_H] BF16 (also hosts SM121 2-term MoePrefillScratch) */
    size_t    sorted_out_bytes = 0u;

    sparkles::sm121::nvfp4_prefill::MoePrefillScratch nvfp4_2term_scratch() const {
        sparkles::sm121::nvfp4_prefill::MoePrefillScratch s{};
        s.base  = reinterpret_cast<uint8_t*>(d_sorted_out);
        s.bytes = sorted_out_bytes;
        return s;
    }

    uint32_t* ensure_router_done(cudaStream_t stream) {
        if (d_router_done != nullptr) return d_router_done;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (d_router_done == nullptr) {
            uint32_t* p = nullptr;
            if (cudaMalloc(&p, sizeof(uint32_t)) == cudaSuccess) {
                if (cudaMemsetAsync(p, 0, sizeof(uint32_t), stream) == cudaSuccess) {
                    d_router_done = p;
                } else {
                    cudaFree(p);
                }
            }
        }
        return d_router_done;
    }

    void release_prefill_locked() {
        if (d_counts)        { cudaFree(d_counts);        d_counts = nullptr; }
        if (d_offsets)       { cudaFree(d_offsets);       d_offsets = nullptr; }
        if (d_write_pos)     { cudaFree(d_write_pos);     d_write_pos = nullptr; }
        if (d_num_tiles)     { cudaFree(d_num_tiles);     d_num_tiles = nullptr; }
        if (d_tiles)         { cudaFree(d_tiles);         d_tiles = nullptr; }
        if (d_sorted_tok)    { cudaFree(d_sorted_tok);    d_sorted_tok = nullptr; }
        if (d_tok_to_sorted) { cudaFree(d_tok_to_sorted); d_tok_to_sorted = nullptr; }
        if (d_sorted_out)    { cudaFree(d_sorted_out);    d_sorted_out = nullptr; }
        sorted_out_bytes = 0u;
        cap_M = 0u;
    }

    bool ensure_prefill(uint32_t M, cudaStream_t stream) {
        if (M <= cap_M && d_tiles != nullptr) return true;
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (M <= cap_M && d_tiles != nullptr) return true;
        release_prefill_locked();
        const uint32_t new_cap = (M > 4096u) ? M : 4096u;
        const size_t cap_P = (size_t)new_cap * INK2_TOP_K;
        const size_t max_tiles = (cap_P / 16u) + INK2_N_EXP * 2u + 64u;
        const size_t w4a16_sorted_bytes = cap_P * INK2_H * sizeof(__nv_bfloat16);
        const size_t nvfp4_2term_bytes =
            sparkles::sm121::nvfp4_prefill::moe_prefill_scratch_bytes(
                new_cap, INK2_TOP_K, INK2_N_EXP, INK2_H, INK2_I);
        const size_t alloc_sorted_bytes =
            (w4a16_sorted_bytes > nvfp4_2term_bytes) ? w4a16_sorted_bytes : nvfp4_2term_bytes;
        if (cudaMalloc(&d_counts,        INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_offsets,       INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_write_pos,     INK2_N_EXP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_num_tiles,     4u * sizeof(uint32_t))         != cudaSuccess ||
            cudaMalloc(&d_tiles,         max_tiles * sizeof(TileMeta))  != cudaSuccess ||
            cudaMalloc(&d_sorted_tok,    cap_P * sizeof(int32_t))       != cudaSuccess ||
            cudaMalloc(&d_tok_to_sorted, cap_P * sizeof(int32_t))       != cudaSuccess ||
            cudaMalloc(&d_sorted_out,    alloc_sorted_bytes)            != cudaSuccess) {
            release_prefill_locked();
            return false;
        }
        sorted_out_bytes = alloc_sorted_bytes;
        cap_M = new_cap;
        return true;
    }
    void release_all() {
        std::lock_guard<std::mutex> lk(mu);
        if (d_router_done) { cudaFree(d_router_done); d_router_done = nullptr; }
        release_prefill_locked();
    }
};

static MoeScratchState g_moe_scratch;

} /* anonymous namespace */

void release_moe_scratch() {
    g_moe_scratch.release_all();
}

/* ============================================================================
 * 2. MoE Router Kernels (M=1 Fused Single-Kernel, M>=128 BF16-TC, M=2..127 Vec)
 * ============================================================================ */

__global__ void __launch_bounds__(64) k_moe_router_fused_m1(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t* __restrict__ done_ctas)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t e = blockIdx.x * 2u + warp;

    const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(x + k);
        const uint4 xv1 = *(const uint4*)(x + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        const float sc = dev_sigmoid(acc);
        out_scores[e] = sc;
        out_biased[e] = sc + bias[e];
    }

    __syncthreads();
    __threadfence();
    __shared__ uint32_t s_is_last;
    if (tid == 0u) {
        s_is_last = (atomicAdd(done_ctas, 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid == 0u) done_ctas[0] = 0u;

    if (warp == 0u) {
        float bv[4], sv[4];
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t idx = lane + i * 32u;
            bv[i] = ld_coherent_f32(out_biased + idx);
            sv[i] = ld_coherent_f32(out_scores + idx);
        }
        router_warp_topk_128(bv, sv, top_idx, top_w);
    }
}

__global__ void __launch_bounds__(128) k_moe_router_scores(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t e = blockIdx.x * 4u + warp;
    if (m >= M || e >= INK2_N_EXP) return;

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const __nv_bfloat16* wp = w + (size_t)e * INK2_H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < INK2_H; k += 512u) {
        const uint4 xv0 = *(const uint4*)(xp + k);
        const uint4 xv1 = *(const uint4*)(xp + k + 8u);
        uint4 wa, wb;
        ld_stream_256b_u8(wp + k, wa, wb);
        acc += bf16_oct_dot(wa,
                            make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y)),
                            make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w)));
        acc += bf16_oct_dot(wb,
                            make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y)),
                            make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w)));
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        const float sc = dev_sigmoid(acc);
        out_scores[(size_t)m * INK2_N_EXP + e] = sc;
        out_biased[(size_t)m * INK2_N_EXP + e] = sc + bias[e];
    }
}

__global__ void __launch_bounds__(128) k_moe_router_scores_tc(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    uint32_t M)
{
    const uint32_t e_base = blockIdx.x * 64u;
    const uint32_t m_base = blockIdx.y * 32u;
    if (m_base >= M || e_base >= INK2_N_EXP) return;
    const uint32_t batch = (M - m_base < 32u) ? (M - m_base) : 32u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    __shared__ uint32_t s_x[32][20];
    __shared__ uint32_t s_w[64][20];

    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 32u) {
        {
            const uint32_t t_loc = tid >> 2;
            const uint32_t c8    = tid & 3u;
            const uint4 xv = (t_loc < batch)
                ? *(const uint4*)(x + (size_t)(m_base + t_loc) * INK2_H + k0 + c8 * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(&s_x[t_loc][c8 * 4u]) = xv;
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx = tid + step * 128u;
            const uint32_t e_loc = idx >> 2;
            const uint32_t c8    = idx & 3u;
            const uint4 wv = *(const uint4*)(w + (size_t)(e_base + e_loc) * INK2_H + k0 + c8 * 8u);
            *(uint4*)(&s_w[e_loc][c8 * 4u]) = wv;
        }
        __syncthreads();

        const uint32_t wr0 = warp * 16u + gid;
        const uint32_t wr1 = wr0 + 8u;
        #pragma unroll
        for (uint32_t kb = 0u; kb < 2u; ++kb) {
            const uint32_t a0 = s_w[wr0][kb * 8u + tid4];
            const uint32_t a1 = s_w[wr1][kb * 8u + tid4];
            const uint32_t a2 = s_w[wr0][kb * 8u + tid4 + 4u];
            const uint32_t a3 = s_w[wr1][kb * 8u + tid4 + 4u];
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t b0 = s_x[ns * 8u + gid][kb * 8u + tid4];
                const uint32_t b1 = s_x[ns * 8u + gid][kb * 8u + tid4 + 4u];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    const uint32_t e0 = e_base + warp * 16u + gid;
    const uint32_t e1 = e0 + 8u;
    const float b_e0 = bias[e0];
    const float b_e1 = bias[e1];

    #pragma unroll
    for (uint32_t ns = 0u; ns < 4u; ++ns) {
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const size_t base_a = (size_t)(m_base + ta) * INK2_N_EXP;
            const float s0 = dev_sigmoid(d0[ns]);
            const float s2 = dev_sigmoid(d2[ns]);
            out_scores[base_a + e0] = s0;
            out_biased[base_a + e0] = s0 + b_e0;
            out_scores[base_a + e1] = s2;
            out_biased[base_a + e1] = s2 + b_e1;
        }
        if (tb < batch) {
            const size_t base_b = (size_t)(m_base + tb) * INK2_N_EXP;
            const float s1 = dev_sigmoid(d1[ns]);
            const float s3 = dev_sigmoid(d3[ns]);
            out_scores[base_b + e0] = s1;
            out_biased[base_b + e0] = s1 + b_e0;
            out_scores[base_b + e1] = s3;
            out_biased[base_b + e1] = s3 + b_e1;
        }
    }
}

__global__ void __launch_bounds__(32) k_moe_router_topk_warp(
    const float* __restrict__ in_scores,
    const float* __restrict__ in_biased,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_w,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t lane = threadIdx.x;
    const size_t off = (size_t)m * INK2_N_EXP;
    float bv[4], sv[4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t e = lane + i * 32u;
        bv[i] = in_biased[off + e];
        sv[i] = in_scores[off + e];
    }
    router_warp_topk_128(bv, sv,
                         top_idx + (size_t)m * INK2_TOP_K,
                         top_w   + (size_t)m * INK2_TOP_K);
}

/* Small-batch (4 <= M <= 127) BF16 Tensor-Core router scores:
 * 16 experts/CTA x 3 K-warps (96 th) -> 8 x ceil(M/BM) CTAs, reads router_w ONCE with LDG.256! */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_moe_router_scores_tc_small(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out_scores,
    float* __restrict__ out_biased,
    uint32_t M)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t e_base = blockIdx.x * 16u;
    const uint32_t m_base = blockIdx.y * BM;
    if (m_base >= M || e_base >= INK2_N_EXP) return;
    const uint32_t batch = (M - m_base < BM) ? (M - m_base) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5; /* 0..2 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t e0 = e_base + g;
    const uint32_t e1 = e0 + 8u;
    const __nv_bfloat16* w0p = w + (size_t)e0 * INK2_H;
    const __nv_bfloat16* w1p = w + (size_t)e1 * INK2_H;

    __shared__ uint2 s_x[3][BM][17];   /* BM=8: 3.2 KiB, BM=16: 6.5 KiB, BM=32: 13.1 KiB */
    __shared__ float s_red[3][16][BM]; /* BM=8: 1.5 KiB, BM=16: 3.1 KiB, BM=32:  6.1 KiB */

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_evict_first_policy();
    /* INK2_H = 2304 = 12 * 192 (exact: 3 K-warps x 64 elems/warp) */
    for (uint32_t k0 = kw * 64u; k0 < INK2_H; k0 += 192u) {
        const uint32_t k_lane = k0 + t * 16u;
        uint4 w0a, w0b, w1a, w1b;
        if (gridDim.y == 1u) {
            ld_evict_first_256b_u8(w0p + k_lane, pol, w0a, w0b);
            ld_evict_first_256b_u8(w1p + k_lane, pol, w1a, w1b);
        } else {
            ld_stream_256b_u8(w0p + k_lane, w0a, w0b);
            ld_stream_256b_u8(w1p + k_lane, w1a, w1b);
        }

        #pragma unroll
        for (uint32_t idx = lane; idx < BM * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = idx & 15u;
            s_x[kw][tok][c] = (tok < batch)
                ? *(const uint2*)(x + (size_t)(m_base + tok) * INK2_H + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t row = ns * 8u + g;
            const uint2 xv0 = s_x[kw][row][t * 4u + 0u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0a.x, w1a.x, w0a.y, w1a.y, xv0.x, xv0.y);
            const uint2 xv1 = s_x[kw][row][t * 4u + 1u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0a.z, w1a.z, w0a.w, w1a.w, xv1.x, xv1.y);
            const uint2 xv2 = s_x[kw][row][t * 4u + 2u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0b.x, w1b.x, w0b.y, w1b.y, xv2.x, xv2.y);
            const uint2 xv3 = s_x[kw][row][t * 4u + 3u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0b.z, w1b.z, w0b.w, w1b.w, xv3.x, xv3.y);
        }
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < batch) {
            const uint32_t e = e_base + r_loc;
            const float acc = s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
            const float sc = dev_sigmoid(acc);
            const size_t off = (size_t)(m_base + tok) * INK2_N_EXP + e;
            out_scores[off] = sc;
            out_biased[off] = sc + bias[e];
        }
    }
}

void launch_moe_router(const __nv_bfloat16* d_x,
                       const __nv_bfloat16* d_w,
                       const float* d_bias,
                       float* d_router_scores,
                       float* d_router_biased,
                       int32_t* d_top_idx,
                       float* d_top_w,
                       uint32_t M,
                       cudaStream_t stream) {
    if (M == 0u) return;
    if (M == 1u) {
        uint32_t* d_done = g_moe_scratch.ensure_router_done(stream);
        if (d_done != nullptr) {
            k_moe_router_fused_m1<<<INK2_N_EXP / 2u, 64, 0, stream>>>(
                d_x, d_w, d_bias, d_router_scores, d_router_biased, d_top_idx, d_top_w, d_done);
            return;
        }
    }
    if (M >= 128u) {
        (void)g_moe_scratch.ensure_router_done(stream);
        dim3 g1(INK2_N_EXP / 64u, (M + 31u) / 32u);
        k_moe_router_scores_tc<<<g1, 128, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
    } else if (M >= 4u) {
        (void)g_moe_scratch.ensure_router_done(stream);
        if (M <= 8u) {
            dim3 g1(INK2_N_EXP / 16u, 1u);
            k_moe_router_scores_tc_small<8u><<<g1, 96, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
        } else if (M <= 16u) {
            dim3 g1(INK2_N_EXP / 16u, 1u);
            k_moe_router_scores_tc_small<16u><<<g1, 96, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
        } else {
            dim3 g1(INK2_N_EXP / 16u, (M + 31u) / 32u);
            k_moe_router_scores_tc_small<32u><<<g1, 96, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
        }
    } else {
        dim3 g1(INK2_N_EXP / 4u, M);
        k_moe_router_scores<<<g1, 128, 0, stream>>>(d_x, d_w, d_bias, d_router_scores, d_router_biased, M);
    }
    k_moe_router_topk_warp<<<M, 32, 0, stream>>>(d_router_scores, d_router_biased, d_top_idx, d_top_w, M);
}

/* ============================================================================
 * 3. Zero-Sync GPU Token-Sorting, Tile Builder & Deterministic Scatter-Reduce
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(256) k_moe_build_tiles(
    const int32_t* __restrict__ top_idx,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_write_pos,
    TileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    uint32_t P)
{
    __shared__ uint32_t s_counts[INK2_N_EXP];
    __shared__ uint32_t s_sort[INK2_N_EXP];
    const uint32_t tid = threadIdx.x;

    if (tid < INK2_N_EXP) s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 256u) {
        const uint32_t e = (uint32_t)top_idx[p];
        if (e < INK2_N_EXP) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid < INK2_N_EXP) {
        s_sort[tid] = (s_counts[tid] << 7) | (127u - tid);
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= INK2_N_EXP; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < INK2_N_EXP) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_sort[tid];
                    const uint32_t b = s_sort[ixj];
                    const bool desc = ((tid & k) == 0u);
                    if (desc ? (a < b) : (a > b)) {
                        s_sort[tid] = b;
                        s_sort[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t i = 0u; i < INK2_N_EXP; ++i) {
            const uint32_t key = s_sort[i];
            const uint32_t c = key >> 7;
            if (c == 0u) break;
            const uint32_t e = 127u - (key & 127u);
            d_counts[e]    = c;
            d_offsets[e]   = acc;
            d_write_pos[e] = acc;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                TileMeta tm;
                tm.expert    = (uint16_t)(e | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = acc + off;
                tm.done_cnt  = 0u;
                tm._pad      = 0u;
                d_tiles[n_tiles++] = tm;
            }
            acc += c;
        }
        d_num_tiles[0] = n_tiles;
    }
}

/* Fused single-CTA tile builder + SMEM-atomic token scatter for small/medium batches (P <= 1024).
 * Encodes per-tile Belady final-pass L2::evict_first flag in bit 15 of TileMeta::expert. */
template <uint32_t BM>
__global__ void __launch_bounds__(256) k_moe_build_and_scatter(
    const int32_t* __restrict__ top_idx,
    TileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ tok_to_sorted,
    uint32_t P)
{
    __shared__ uint32_t s_counts[INK2_N_EXP];
    __shared__ uint32_t s_sort[INK2_N_EXP];
    __shared__ uint32_t s_write_pos[INK2_N_EXP];
    const uint32_t tid = threadIdx.x;

    if (tid < INK2_N_EXP) s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 256u) {
        const uint32_t e = (uint32_t)top_idx[p];
        if (e < INK2_N_EXP) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid < INK2_N_EXP) {
        s_sort[tid] = (s_counts[tid] << 7) | (127u - tid);
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= INK2_N_EXP; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < INK2_N_EXP) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_sort[tid];
                    const uint32_t b = s_sort[ixj];
                    const bool desc = ((tid & k) == 0u);
                    if (desc ? (a < b) : (a > b)) {
                        s_sort[tid] = b;
                        s_sort[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t i = 0u; i < INK2_N_EXP; ++i) {
            const uint32_t key = s_sort[i];
            const uint32_t c = key >> 7;
            if (c == 0u) break;
            const uint32_t e = 127u - (key & 127u);
            s_write_pos[e] = acc;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                TileMeta tm;
                tm.expert    = (uint16_t)(e | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = acc + off;
                tm.done_cnt  = 0u;
                tm._pad      = 0u;
                d_tiles[n_tiles++] = tm;
            }
            acc += c;
        }
        d_num_tiles[0] = n_tiles;
    }
    __syncthreads();

    for (uint32_t mk = tid; mk < P; mk += 256u) {
        const uint32_t e = (uint32_t)top_idx[mk];
        if (e < INK2_N_EXP) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            sorted_tok[pos]   = (int32_t)mk;
            tok_to_sorted[mk] = (int32_t)pos;
        }
    }
}

/* Hybrid single-CTA tile builder + SMEM-atomic token scatter:
 * Splits experts by token count:
 *   - c > K_GEMV      -> TC tiles written to d_tiles[0 .. d_num_tiles[0]-1] (bit 15 = final-pass evict_first)
 *   - 1 <= c <= K_GEMV -> multi-token GEMV tiles written to d_tiles[tc_cap .. tc_cap + d_num_tiles[1]-1]
 * Zero host syncs, CUDA-Graph safe! */
template <uint32_t BM, uint32_t K_GEMV>
__global__ void __launch_bounds__(256) k_moe_build_and_scatter_hybrid(
    const int32_t* __restrict__ top_idx,
    TileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ tok_to_sorted,
    uint32_t P,
    uint32_t tc_cap)
{
    __shared__ uint32_t s_counts[INK2_N_EXP];
    __shared__ uint32_t s_sort[INK2_N_EXP];
    __shared__ uint32_t s_write_pos[INK2_N_EXP];
    const uint32_t tid = threadIdx.x;

    if (tid < INK2_N_EXP) s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 256u) {
        const uint32_t e = (uint32_t)top_idx[p];
        if (e < INK2_N_EXP) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid < INK2_N_EXP) {
        s_sort[tid] = (s_counts[tid] << 7) | (127u - tid);
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= INK2_N_EXP; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < INK2_N_EXP) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_sort[tid];
                    const uint32_t b = s_sort[ixj];
                    const bool desc = ((tid & k) == 0u);
                    if (desc ? (a < b) : (a > b)) {
                        s_sort[tid] = b;
                        s_sort[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tc = 0u;
        uint32_t n_gemv = 0u;
        for (uint32_t i = 0u; i < INK2_N_EXP; ++i) {
            const uint32_t key = s_sort[i];
            const uint32_t c = key >> 7;
            if (c == 0u) break;
            const uint32_t e = 127u - (key & 127u);
            s_write_pos[e] = acc;
            if (c <= K_GEMV) {
                TileMeta tm;
                tm.expert    = (uint16_t)e;
                tm.tok_cnt   = (uint16_t)c;
                tm.tok_start = acc;
                tm.done_cnt  = 0u;
                tm._pad      = 0u;
                d_tiles[tc_cap + n_gemv++] = tm;
            } else {
                for (uint32_t off = 0u; off < c; off += BM) {
                    const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                    TileMeta tm;
                    tm.expert    = (uint16_t)(e | ((off + BM >= c) ? 0x8000u : 0u));
                    tm.tok_cnt   = (uint16_t)cnt;
                    tm.tok_start = acc + off;
                    tm.done_cnt  = 0u;
                    tm._pad      = 0u;
                    d_tiles[n_tc++] = tm;
                }
            }
            acc += c;
        }
        d_num_tiles[0] = n_tc;
        d_num_tiles[1] = n_gemv;
    }
    __syncthreads();

    for (uint32_t mk = tid; mk < P; mk += 256u) {
        const uint32_t e = (uint32_t)top_idx[mk];
        if (e < INK2_N_EXP) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            sorted_tok[pos]   = (int32_t)mk;
            tok_to_sorted[mk] = (int32_t)pos;
        }
    }
}

__global__ void __launch_bounds__(256) k_moe_scatter_tokens(
    const int32_t* __restrict__ top_idx,
    uint32_t* __restrict__ write_pos,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ tok_to_sorted,
    uint32_t P)
{
    const uint32_t mk = blockIdx.x * 256u + threadIdx.x;
    if (mk >= P) return;
    const uint32_t e = (uint32_t)top_idx[mk];
    if (e < INK2_N_EXP) {
        const uint32_t pos = atomicAdd(&write_pos[e], 1u);
        sorted_tok[pos] = (int32_t)mk;
        tok_to_sorted[mk] = (int32_t)pos;
    }
}

/* Deterministic FP32 weighted scatter-reduce:
 * Block = 288 threads (9 warps) = 1 thread per uint4 (8 BF16s) -> EXACTLY 2304 elems/token! */
__global__ void __launch_bounds__(288) k_moe_scatter_reduce(
    const __nv_bfloat16* __restrict__ sorted_out,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; /* 0..287 */

    __shared__ int32_t s_pos[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (tid < INK2_TOP_K) {
        const size_t mk = (size_t)m * INK2_TOP_K + tid;
        s_pos[tid] = tok_to_sorted[mk];
        s_w[tid]   = top_w[mk];
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const uint64_t pol = l2_evict_first_policy();
    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        const float w = s_w[k];
        const uint4 v = ld_evict_first_u4((const uint4*)(sorted_out + (size_t)(uint32_t)s_pos[k] * INK2_H) + tid, pol);
        a0 = fmaf(w, bf16x2_lo_f32(v.x), a0);
        a1 = fmaf(w, bf16x2_hi_f32(v.x), a1);
        a2 = fmaf(w, bf16x2_lo_f32(v.y), a2);
        a3 = fmaf(w, bf16x2_hi_f32(v.y), a3);
        a4 = fmaf(w, bf16x2_lo_f32(v.z), a4);
        a5 = fmaf(w, bf16x2_hi_f32(v.z), a5);
        a6 = fmaf(w, bf16x2_lo_f32(v.w), a6);
        a7 = fmaf(w, bf16x2_hi_f32(v.w), a7);
    }

    /* All 8 lanes in each 128B line group (within the same warp) have finished reading CTA-private
     * dead scratch sorted_out[s_pos[k]] (4608B = 36 exact 128B lines, bijective single-reader!). */
    __syncwarp();
    if ((((uintptr_t)sorted_out) & 127u) == 0u && (tid & 7u) == 0u) {
        const size_t line_off = (size_t)(tid >> 3) * 128u;
        #pragma unroll
        for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(
                sorted_out + (size_t)(uint32_t)s_pos[k] * INK2_H) + line_off);
        }
    }

    const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
    const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
    ((uint4*)(out + (size_t)m * INK2_H))[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* Exact FP32 weighted scatter-reduce for small-batch grouped8 MoE (matches M=1 FP32 accumulation to 0 ULP!) */
__global__ void __launch_bounds__(288) k_moe_scatter_reduce_f32(
    const float* __restrict__ sorted_out_f32,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x; /* 0..287 -> 8 elems/thread = 2304 elems */

    __shared__ int32_t s_pos[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (tid < INK2_TOP_K) {
        const size_t mk = (size_t)m * INK2_TOP_K + tid;
        s_pos[tid] = tok_to_sorted[mk];
        s_w[tid]   = top_w[mk];
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        const float w = s_w[k];
        const float* sp = sorted_out_f32 + (size_t)(uint32_t)s_pos[k] * INK2_H + tid * 8u;
        const float4 v0 = *(const float4*)(sp + 0u);
        const float4 v1 = *(const float4*)(sp + 4u);
        a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1);
        a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
        a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5);
        a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
    }

    const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
    const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
    ((uint4*)(out + (size_t)m * INK2_H))[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* Multi-CTA zero-sync 1-warp scatter-reduce for small M (<= 32):
 * Grid = (9, M), Block = 32 -> 72 CTAs @ M=8, 144 CTAs @ M=16 (saturates all 48 SMs!), ZERO __syncthreads()! */
template <bool IN_F32>
__global__ void __launch_bounds__(32) k_moe_scatter_reduce_warp(
    const void* __restrict__ sorted_out_raw,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t M)
{
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t lane = threadIdx.x; /* 0..31 */
    const uint32_t chunk_id = blockIdx.x * 32u + lane; /* 0..287 -> 8 elems/lane = 2304 elems */

    int32_t my_pos = 0;
    float   my_w   = 0.0f;
    if (lane < INK2_TOP_K) {
        const size_t mk = (size_t)m * INK2_TOP_K + lane;
        my_pos = tok_to_sorted[mk];
        my_w   = top_w[mk];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll
    for (uint32_t k = 0u; k < INK2_TOP_K; ++k) {
        const uint32_t pos = (uint32_t)__shfl_sync(0xffffffffu, my_pos, (int)k);
        const float    w   = __shfl_sync(0xffffffffu, my_w, (int)k);
        if constexpr (IN_F32) {
            const float* sp = reinterpret_cast<const float*>(sorted_out_raw) + (size_t)pos * INK2_H + chunk_id * 8u;
            const float4 v0 = *(const float4*)(sp + 0u);
            const float4 v1 = *(const float4*)(sp + 4u);
            a0 = fmaf(w, v0.x, a0); a1 = fmaf(w, v0.y, a1);
            a2 = fmaf(w, v0.z, a2); a3 = fmaf(w, v0.w, a3);
            a4 = fmaf(w, v1.x, a4); a5 = fmaf(w, v1.y, a5);
            a6 = fmaf(w, v1.z, a6); a7 = fmaf(w, v1.w, a7);
        } else {
            const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sorted_out_raw) + (size_t)pos * INK2_H;
            const uint4 v = ((const uint4*)sp)[chunk_id];
            a0 = fmaf(w, bf16x2_lo_f32(v.x), a0);
            a1 = fmaf(w, bf16x2_hi_f32(v.x), a1);
            a2 = fmaf(w, bf16x2_lo_f32(v.y), a2);
            a3 = fmaf(w, bf16x2_hi_f32(v.y), a3);
            a4 = fmaf(w, bf16x2_lo_f32(v.z), a4);
            a5 = fmaf(w, bf16x2_hi_f32(v.z), a5);
            a6 = fmaf(w, bf16x2_lo_f32(v.w), a6);
            a7 = fmaf(w, bf16x2_hi_f32(v.w), a7);
        }
    }

    const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
    const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
    ((uint4*)(out + (size_t)m * INK2_H))[chunk_id] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* ============================================================================
 * 4. Native NVFP4 Experts (L0..19)
 *    - Zero-Shuffle 256-bit LDG.256 SM121 BF16-TC Grouped MoE (M >= 2):
 *      * BM in {8, 16, 32} (K_TILE=256) and BM=64 (K_TILE=128)
 *      * Weight LDG.256 issued BEFORE s_x STS & __syncthreads() (DRAM overlap)
 *      * Bank-conflict-free swizzled s_x[BM][65/33], ZERO warp shuffles
 *      * Register-fused lane^4 SoftcappedSwiGLU(4.0, 25.0) in w13!
 *    - Tail-Free 100%-Util 128-bit Decode (M == 1)
 * ============================================================================ */

/* Zero-bank-conflict uint4 SMEM swizzles for SM121 LDS.128 & STS.128:
 *   - K=256 (32 uint4s/row): quarter-warp reads c8 = t*8 + p (t=0..3, g&1=0..1) -> all 8 bank groups!
 *   - K=128 (16 uint4s/row): quarter-warp reads c8 = t*4 + p (t=0..3, g&1=0..1) -> all 8 bank groups! */
__device__ __forceinline__ uint32_t swiz_k256_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ ((c8 >> 3) & 3u) ^ ((tok & 1u) << 2);
}

__device__ __forceinline__ uint32_t swiz_k128_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ ((c8 & 8u) >> 2) ^ (tok & 1u);
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void moe_nvfp4_mma_step8_k256(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][32], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t c8 = t * 8u + p;
    const uint32_t cs = swiz_k256_u4(g, c8);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint4 xv = s_x[ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM, uint32_t SX_COLS>
__device__ __forceinline__ void moe_nvfp4_mma_step8_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][SX_COLS], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t c8 = t * 4u + p;
    const uint32_t cs = swiz_k128_u4(g, c8);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint4 xv = s_x[ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void moe_nvfp4_mma_block_k256(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& q0a, const uint4& q0b, const uint4& q1a, const uint4& q1b,
    uint32_t raw_sc0, uint32_t raw_sc1,
    const uint4 (&s_x)[BM][32], uint32_t g, uint32_t t)
{
    uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
    e4m3x4_to_bf16x2_quad_sm121(raw_sc0, s0a, s0b, s0c, s0d);
    e4m3x4_to_bf16x2_quad_sm121(raw_sc1, s1a, s1b, s1c, s1d);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_x, g, t, 0u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_x, g, t, 1u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_x, g, t, 2u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_x, g, t, 3u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_x, g, t, 4u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_x, g, t, 5u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_x, g, t, 6u);
    moe_nvfp4_mma_step8_k256<NS_RUN>(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_x, g, t, 7u);
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM, uint32_t SX_COLS>
__device__ __forceinline__ void moe_nvfp4_mma_block_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& q0, const uint4& q1, uint16_t raw_sc0, uint16_t raw_sc1,
    const uint4 (&s_x)[BM][SX_COLS], uint32_t g, uint32_t t)
{
    uint32_t s0a, s0b, s1a, s1b;
    e4m3x2_to_bf16x2_pair_sm121(raw_sc0, s0a, s0b);
    e4m3x2_to_bf16x2_pair_sm121(raw_sc1, s1a, s1b);
    moe_nvfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.x, q1.x, s0a, s1a, s_x, g, t, 0u);
    moe_nvfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.y, q1.y, s0a, s1a, s_x, g, t, 1u);
    moe_nvfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.z, q1.z, s0b, s1b, s_x, g, t, 2u);
    moe_nvfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.w, q1.w, s0b, s1b, s_x, g, t, 3u);
}

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_tc_k256(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    const float* __restrict__ d_w13_factor,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w13       + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 2u);
    const uint8_t* wr1 = d_w13       + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 2u);
    const uint8_t* sr0 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 16u);
    const uint8_t* sr1 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 16u);
    const float factor = d_w13_factor[e];

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][32];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 31u;
    const uint32_t row_off = tid >> 5; /* 0..3 */
    /* INK2_H = 2304 = 9 * 256 exact! */
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a, q0b, q1a, q1b;
        ld_evict_first_256b_u8(wr0 + (k_lane >> 1), pol, q0a, q0b);
        ld_evict_first_256b_u8(wr1 + (k_lane >> 1), pol, q1a, q1b);
        const uint32_t raw_sc0 = ld_nc_u32(sr0 + (k_lane >> 4));
        const uint32_t raw_sc1 = ld_nc_u32(sr1 + (k_lane >> 4));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 4u) {
            if constexpr (NS >= 2u) {
                if (rb >= 8u && batch <= 8u) break;
            }
            if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k256_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_x + (size_t)s_toks[tok] * INK2_H + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 1u) {
            moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k256<2u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else if (batch <= 16u) {
                moe_nvfp4_mma_block_k256<2u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k256<4u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else {
            moe_nvfp4_mma_block_k256<NS>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
        }
        __syncthreads();
    }

    const uint32_t i0 = r0 >> 1;
    const uint32_t i1 = r1 >> 1;
    const bool is_gate = ((g & 1u) == 0u);

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const float v0 = d0[ns] * factor;
        const float v1 = d1[ns] * factor;
        const float v2 = d2[ns] * factor;
        const float v3 = d3[ns] * factor;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if (is_gate) {
            const uint32_t ta = ns * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + ta) * INK2_I;
                dst[i0] = f32_to_bf16(fast_softcapped_swiglu(v0, p0));
                dst[i1] = f32_to_bf16(fast_softcapped_swiglu(v2, p2));
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + tb) * INK2_I;
                dst[i0] = f32_to_bf16(fast_softcapped_swiglu(v1, p1));
                dst[i1] = f32_to_bf16(fast_softcapped_swiglu(v3, p3));
            }
        }
    }
}

template <uint32_t BM, bool OUT_F32>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_tc_k256(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    const float* __restrict__ d_w2_factor,
    void* __restrict__ d_sorted_out_raw)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w2       + ((size_t)e * INK2_H + r0) * (INK2_I / 2u);
    const uint8_t* wr1 = d_w2       + ((size_t)e * INK2_H + r1) * (INK2_I / 2u);
    const uint8_t* sr0 = d_w2_scale + ((size_t)e * INK2_H + r0) * (INK2_I / 16u);
    const uint8_t* sr1 = d_w2_scale + ((size_t)e * INK2_H + r1) * (INK2_I / 16u);
    const float factor = d_w2_factor[e];

    __shared__ uint4 s_x[BM][32];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 31u;
    const uint32_t row_off = tid >> 5; /* 0..3 */
    /* INK2_I = 1152 = 4 * 256 + 128 */
    for (uint32_t k0 = 0u; k0 < 1024u; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a, q0b, q1a, q1b;
        ld_evict_first_256b_u8(wr0 + (k_lane >> 1), pol, q0a, q0b);
        ld_evict_first_256b_u8(wr1 + (k_lane >> 1), pol, q1a, q1b);
        const uint32_t raw_sc0 = ld_nc_u32(sr0 + (k_lane >> 4));
        const uint32_t raw_sc1 = ld_nc_u32(sr1 + (k_lane >> 4));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 4u) {
            if constexpr (NS >= 2u) {
                if (rb >= 8u && batch <= 8u) break;
            }
            if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k256_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + tok) * INK2_I + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 1u) {
            moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k256<2u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k256<1u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else if (batch <= 16u) {
                moe_nvfp4_mma_block_k256<2u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k256<4u>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else {
            moe_nvfp4_mma_block_k256<NS>(d0, d1, d2, d3, q0a, q0b, q1a, q1b, raw_sc0, raw_sc1, s_x, g, t);
        }
        __syncthreads();
    }

    /* Final 128 elements (k0 = 1024..1151): 128-bit coalesced load (64B/row), zero waste! */
    {
        const uint32_t k0 = 1024u;
        const uint32_t k_lane = k0 + t * 32u;
        const uint4 q0 = ld_evict_first_u4(wr0 + (k_lane >> 1), pol);
        const uint4 q1 = ld_evict_first_u4(wr1 + (k_lane >> 1), pol);
        const uint16_t raw_sc0 = ld_nc_u16(sr0 + (k_lane >> 4));
        const uint16_t raw_sc1 = ld_nc_u16(sr1 + (k_lane >> 4));

        const uint32_t c8_t = tid & 15u;
        const uint32_t ro_t = tid >> 4; /* 0..7 */
        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if constexpr (NS >= 2u) {
                if (rb >= 8u && batch <= 8u) break;
            }
            if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + ro_t;
            const uint32_t cs  = swiz_k128_u4(tok, c8_t);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + tok) * INK2_I + k0 + c8_t * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 1u) {
            moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else if (batch <= 16u) {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else {
            moe_nvfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        }
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if constexpr (OUT_F32) {
            float* d_out_f32 = reinterpret_cast<float*>(d_sorted_out_raw);
            if (ta < batch) {
                float* dst = d_out_f32 + (size_t)(tok_start + ta) * INK2_H;
                dst[r0] = d0[ns] * factor;
                dst[r1] = d2[ns] * factor;
            }
            if (tb < batch) {
                float* dst = d_out_f32 + (size_t)(tok_start + tb) * INK2_H;
                dst[r0] = d1[ns] * factor;
                dst[r1] = d3[ns] * factor;
            }
        } else {
            __nv_bfloat16* d_out_bf16 = reinterpret_cast<__nv_bfloat16*>(d_sorted_out_raw);
            if (ta < batch) {
                __nv_bfloat16* dst = d_out_bf16 + (size_t)(tok_start + ta) * INK2_H;
                dst[r0] = f32_to_bf16(d0[ns] * factor);
                dst[r1] = f32_to_bf16(d2[ns] * factor);
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_out_bf16 + (size_t)(tok_start + tb) * INK2_H;
                dst[r0] = f32_to_bf16(d1[ns] * factor);
                dst[r1] = f32_to_bf16(d3[ns] * factor);
            }
        }
    }
}

/* Medium/Large-batch (BM=32/64) K_TILE=128 zero-shuffle NVFP4 TC kernels (0 tail on 2304 & 1152, low REG!) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_tc_k128(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    const float* __restrict__ d_w13_factor,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w13       + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 2u);
    const uint8_t* wr1 = d_w13       + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 2u);
    const uint8_t* sr0 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 16u);
    const uint8_t* sr1 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r1) * (INK2_H / 16u);
    const float factor = d_w13_factor[e];

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4 q0 = ld_evict_first_u4(wr0 + (k_lane >> 1), pol);
        const uint4 q1 = ld_evict_first_u4(wr1 + (k_lane >> 1), pol);
        const uint16_t raw_sc0 = ld_nc_u16(sr0 + (k_lane >> 4));
        const uint16_t raw_sc1 = ld_nc_u16(sr1 + (k_lane >> 4));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if constexpr (NS == 2u) {
                if (rb >= 8u && batch <= 8u) break;
            } else if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_x + (size_t)s_toks[tok] * INK2_H + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 1u) {
            moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 16u) {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else {
            moe_nvfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        }
        __syncthreads();
    }

    const uint32_t i0 = r0 >> 1;
    const uint32_t i1 = r1 >> 1;
    const bool is_gate = ((g & 1u) == 0u);

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const float v0 = d0[ns] * factor;
        const float v1 = d1[ns] * factor;
        const float v2 = d2[ns] * factor;
        const float v3 = d3[ns] * factor;
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if (is_gate) {
            const uint32_t ta = ns * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + ta) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v0, p0));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v2, p2));
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + tb) * INK2_I;
                dst[i0] = f32_to_bf16(dev_softcapped_swiglu(v1, p1));
                dst[i1] = f32_to_bf16(dev_softcapped_swiglu(v3, p3));
            }
        }
    }
}

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_tc_k128(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    const float* __restrict__ d_w2_factor,
    __nv_bfloat16* __restrict__ d_sorted_out)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w2       + ((size_t)e * INK2_H + r0) * (INK2_I / 2u);
    const uint8_t* wr1 = d_w2       + ((size_t)e * INK2_H + r1) * (INK2_I / 2u);
    const uint8_t* sr0 = d_w2_scale + ((size_t)e * INK2_H + r0) * (INK2_I / 16u);
    const uint8_t* sr1 = d_w2_scale + ((size_t)e * INK2_H + r1) * (INK2_I / 16u);
    const float factor = d_w2_factor[e];

    __shared__ uint4 s_x[BM][16];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */
    for (uint32_t k0 = 0u; k0 < INK2_I; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4 q0 = ld_evict_first_u4(wr0 + (k_lane >> 1), pol);
        const uint4 q1 = ld_evict_first_u4(wr1 + (k_lane >> 1), pol);
        const uint16_t raw_sc0 = ld_nc_u16(sr0 + (k_lane >> 4));
        const uint16_t raw_sc1 = ld_nc_u16(sr1 + (k_lane >> 4));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if constexpr (NS == 2u) {
                if (rb >= 8u && batch <= 8u) break;
            } else if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + tok) * INK2_I + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 1u) {
            moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_nvfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 16u) {
                moe_nvfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            } else {
                moe_nvfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
            }
        } else {
            moe_nvfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, raw_sc0, raw_sc1, s_x, g, t);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + ta) * INK2_H;
            dst[r0] = f32_to_bf16(d0[ns] * factor);
            dst[r1] = f32_to_bf16(d2[ns] * factor);
        }
        if (tb < batch) {
            __nv_bfloat16* dst = d_sorted_out + (size_t)(tok_start + tb) * INK2_H;
            dst[r0] = f32_to_bf16(d1[ns] * factor);
            dst[r1] = f32_to_bf16(d3[ns] * factor);
        }
    }
}

/* Decode NVFP4 w13 (M < 8):
 * 16-thread half-warp (8 channels/CTA -> 1152 CTAs = 24 exact waves on 48 SMs):
 *   - Blocks 0..127: 4 x 128-bit ld_evict_first_u4 (256B coalesced!) + 16-bit uint16_t scales (32B full sector!)
 *   - Blocks 128..143: 1 x 64-bit ld_evict_first_u2 (128B coalesced!) + 8-bit scale
 *   - 100.0% lane utilization, REG=48, 0 spills! */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       const float* __restrict__ w13_factor,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t hw = threadIdx.x >> 4;   /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u;  /* 0..15 */
    const uint32_t i = blockIdx.x * 8u + hw;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const float factor = w13_factor[e];
    const uint64_t pol = l2_evict_first_policy();

    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * (INK2_H / 2u);
    const uint8_t* wu = w13 + u_row * (INK2_H / 2u);
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 16u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 16u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t pblk = it * 16u + hl;
        const uint4 qg = ld_evict_first_u4(wg + pblk * 16u, pol);
        const uint4 qu = ld_evict_first_u4(wu + pblk * 16u, pol);
        const float2 sg2 = fp8x2_to_f32x2(ld_nc_u16(sg + pblk * 2u));
        const float2 su2 = fp8x2_to_f32x2(ld_nc_u16(su + pblk * 2u));

        const __nv_bfloat16* xb = xp + pblk * 32u;
        {
            const uint4 xv0 = *(const uint4*)(xb + 0u);
            const uint4 xv1 = *(const uint4*)(xb + 8u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), sg2.x, acc_g);
            acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), su2.x, acc_u);
        }
        {
            const uint4 xv2 = *(const uint4*)(xb + 16u);
            const uint4 xv3 = *(const uint4*)(xb + 24u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));
            acc_g = fmaf(fp4_block16_dot_reg(qg.z, qg.w, x0, x1, x2, x3), sg2.y, acc_g);
            acc_u = fmaf(fp4_block16_dot_reg(qu.z, qu.w, x0, x1, x2, x3), su2.y, acc_u);
        }
    }

    {
        const uint32_t blk = 128u + hl;
        const uint2 qg = ld_evict_first_u2(wg + blk * 8u, pol);
        const uint2 qu = ld_evict_first_u2(wu + blk * 8u, pol);
        const __nv_bfloat16* xb = xp + blk * 16u;
        const uint4 xv0 = *(const uint4*)(xb + 0u);
        const uint4 xv1 = *(const uint4*)(xb + 8u);
        const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
        const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
        const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
        const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
        acc_g = fmaf(fp4_block16_dot_reg(qg.x, qg.y, x0, x1, x2, x3), e4m3_to_f32(sg[blk]), acc_g);
        acc_u = fmaf(fp4_block16_dot_reg(qu.x, qu.y, x0, x1, x2, x3), e4m3_to_f32(su[blk]), acc_u);
    }

    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    acc_g = subwarp_sum16(acc_g, hmask) * factor;
    acc_u = subwarp_sum16(acc_u, hmask) * factor;
    if (hl == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

/* Decode NVFP4 w2 (M < 8):
 * 16 quarter-warps -> 144 CTAs = 3 waves. Full unroll 2-expert MLP 128-bit loads (59.2 us!). */
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      const float* __restrict__ w2_factor,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t qw = threadIdx.x >> 3;   /* 0..15 */
    const uint32_t ql = threadIdx.x & 7u;   /* 0..7 */
    const uint32_t r = blockIdx.x * 16u + qw;
    if (m >= M || r >= INK2_H) return;

    __shared__ int32_t s_e[INK2_TOP_K];
    __shared__ float   s_sc[INK2_TOP_K];
    if (threadIdx.x < INK2_TOP_K) {
        const int32_t e = top_idx[(size_t)m * INK2_TOP_K + threadIdx.x];
        s_e[threadIdx.x]  = e;
        s_sc[threadIdx.x] = w2_factor[e] * top_w[(size_t)m * INK2_TOP_K + threadIdx.x];
    }
    __syncthreads();

    const uint64_t pol = l2_evict_first_policy();
    const uint32_t qmask = 0xffu << (threadIdx.x & 24u);

    float total = 0.0f;
    for (uint32_t sk = 0u; sk < INK2_TOP_K; sk += 2u) {
        const size_t w_row0 = (size_t)s_e[sk]      * INK2_H + r;
        const size_t w_row1 = (size_t)s_e[sk + 1u] * INK2_H + r;
        const uint8_t* wp0 = w2       + w_row0 * (INK2_I / 2u);
        const uint8_t* wp1 = w2       + w_row1 * (INK2_I / 2u);
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 16u);
        const uint8_t* sp1 = w2_scale + w_row1 * (INK2_I / 16u);
        const __nv_bfloat16* ap0 = act_buf + ((size_t)m * INK2_TOP_K + sk)      * INK2_I;
        const __nv_bfloat16* ap1 = act_buf + ((size_t)m * INK2_TOP_K + sk + 1u) * INK2_I;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t pblk = p * 8u + ql;
            const uint4 q0 = ld_evict_first_u4(wp0 + pblk * 16u, pol);
            const uint4 q1 = ld_evict_first_u4(wp1 + pblk * 16u, pol);
            const float2 sc0 = fp8x2_to_f32x2(ld_nc_u16(sp0 + pblk * 2u));
            const float2 sc1 = fp8x2_to_f32x2(ld_nc_u16(sp1 + pblk * 2u));

            const __nv_bfloat16* ab0 = ap0 + pblk * 32u;
            {
                const uint4 av0 = *(const uint4*)(ab0 + 0u);
                const uint4 av1 = *(const uint4*)(ab0 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.x, q0.y, a0, a1, a2, a3), sc0.x, acc0);
            }
            {
                const uint4 av2 = *(const uint4*)(ab0 + 16u);
                const uint4 av3 = *(const uint4*)(ab0 + 24u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.z, q0.w, a0, a1, a2, a3), sc0.y, acc0);
            }

            const __nv_bfloat16* ab1 = ap1 + pblk * 32u;
            {
                const uint4 av0 = *(const uint4*)(ab1 + 0u);
                const uint4 av1 = *(const uint4*)(ab1 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.x, q1.y, a0, a1, a2, a3), sc1.x, acc1);
            }
            {
                const uint4 av2 = *(const uint4*)(ab1 + 16u);
                const uint4 av3 = *(const uint4*)(ab1 + 24u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.z, q1.w, a0, a1, a2, a3), sc1.y, acc1);
            }
        }

        {
            const uint32_t blk = 64u + ql;
            const uint2 q0 = ld_evict_first_u2(wp0 + blk * 8u, pol);
            const uint2 q1 = ld_evict_first_u2(wp1 + blk * 8u, pol);
            {
                const __nv_bfloat16* ab0 = ap0 + blk * 16u;
                const uint4 av0 = *(const uint4*)(ab0 + 0u);
                const uint4 av1 = *(const uint4*)(ab0 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc0 = fmaf(fp4_block16_dot_reg(q0.x, q0.y, a0, a1, a2, a3), e4m3_to_f32(sp0[blk]), acc0);
            }
            {
                const __nv_bfloat16* ab1 = ap1 + blk * 16u;
                const uint4 av0 = *(const uint4*)(ab1 + 0u);
                const uint4 av1 = *(const uint4*)(ab1 + 8u);
                const float4 a0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 a1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 a2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 a3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                acc1 = fmaf(fp4_block16_dot_reg(q1.x, q1.y, a0, a1, a2, a3), e4m3_to_f32(sp1[blk]), acc1);
            }
        }

        total = fmaf(subwarp_sum8(acc0, qmask), s_sc[sk],      total);
        total = fmaf(subwarp_sum8(acc1, qmask), s_sc[sk + 1u], total);
    }

    if (ql == 0u) {
        out[(size_t)m * INK2_H + r] = f32_to_bf16(total);
    }
}

/* ============================================================================
 * 4B. Zero-Sync Coalesced 256B-Burst Multi-Token NVFP4 MoE GEMV (1..8 tokens/expert)
 *     - Modeled on 250.8 GB/s M=1 decode kernels: ZERO __syncthreads() in K-loop!
 *     - 16-lane half-warp: 256B coalesced weight loads + 32B full-sector scales.
 *     - 1x native SM121 E2M1->BF16x2 unpack amortized across all NT tokens in expert!
 *     - CTA-uniform NT specialization (1, 2, 4, 8): zero warp divergence, REG <= 56, STACK:0 LOCAL:0.
 * ============================================================================ */

__device__ __forceinline__ float moe_dot_bf16x8_reg(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const uint4& xv)
{
    float p = bf16x2_lo_f32(w0) * bf16x2_lo_f32(xv.x);
    p = fmaf(bf16x2_hi_f32(w0), bf16x2_hi_f32(xv.x), p);
    p = fmaf(bf16x2_lo_f32(w1), bf16x2_lo_f32(xv.y), p);
    p = fmaf(bf16x2_hi_f32(w1), bf16x2_hi_f32(xv.y), p);
    p = fmaf(bf16x2_lo_f32(w2), bf16x2_lo_f32(xv.z), p);
    p = fmaf(bf16x2_hi_f32(w2), bf16x2_hi_f32(xv.z), p);
    p = fmaf(bf16x2_lo_f32(w3), bf16x2_lo_f32(xv.w), p);
    p = fmaf(bf16x2_hi_f32(w3), bf16x2_hi_f32(xv.w), p);
    return p;
}

template <uint32_t NT>
__device__ __forceinline__ void moe_nvfp4_w13_hw_exec(
    const __nv_bfloat16* __restrict__ d_x,
    const uint32_t (&s_tok)[8],
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg,
    const uint8_t* __restrict__ su,
    float factor,
    uint32_t hl,
    uint32_t hmask,
    uint32_t tok_start,
    uint32_t batch,
    uint32_t i,
    uint64_t pol,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    float acc_g[NT];
    float acc_u[NT];
    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        acc_g[tb] = 0.0f;
        acc_u[tb] = 0.0f;
    }

    auto accum_oct = [&](uint32_t qg_oct, uint32_t qu_oct, float fg, float fu, uint32_t k_off) {
        uint32_t w0, w1, w2, w3;
        e2m1x8_to_bf16x2x4_sm121(qg_oct, w0, w1, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint4 xv = __ldg((const uint4*)(d_x + (size_t)s_tok[tb] * INK2_H + k_off));
            acc_g[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), fg, acc_g[tb]);
        }
        e2m1x8_to_bf16x2x4_sm121(qu_oct, w0, w1, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint4 xv = __ldg((const uint4*)(d_x + (size_t)s_tok[tb] * INK2_H + k_off));
            acc_u[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), fu, acc_u[tb]);
        }
    };

    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t pblk = it * 16u + hl;
        const uint4 qg = ld_evict_first_u4(wg + pblk * 16u, pol);
        const uint4 qu = ld_evict_first_u4(wu + pblk * 16u, pol);
        const float2 sg2 = fp8x2_to_f32x2(ld_nc_u16(sg + pblk * 2u));
        const float2 su2 = fp8x2_to_f32x2(ld_nc_u16(su + pblk * 2u));
        const uint32_t k_base = pblk * 32u;
        accum_oct(qg.x, qu.x, sg2.x, su2.x, k_base +  0u);
        accum_oct(qg.y, qu.y, sg2.x, su2.x, k_base +  8u);
        accum_oct(qg.z, qu.z, sg2.y, su2.y, k_base + 16u);
        accum_oct(qg.w, qu.w, sg2.y, su2.y, k_base + 24u);
    }

    {
        const uint32_t blk = 128u + hl;
        const uint2 qg = ld_evict_first_u2(wg + blk * 8u, pol);
        const uint2 qu = ld_evict_first_u2(wu + blk * 8u, pol);
        const float fg = e4m3_to_f32(sg[blk]);
        const float fu = e4m3_to_f32(su[blk]);
        const uint32_t k_base = blk * 16u;
        accum_oct(qg.x, qu.x, fg, fu, k_base + 0u);
        accum_oct(qg.y, qu.y, fg, fu, k_base + 8u);
    }

    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        const float g_val = subwarp_sum16(acc_g[tb], hmask) * factor;
        const float u_val = subwarp_sum16(acc_u[tb], hmask) * factor;
        if (hl == 0u && tb < batch) {
            d_act_buf[(size_t)(tok_start + tb) * INK2_I + i] =
                f32_to_bf16(dev_softcapped_swiglu(g_val, u_val));
        }
    }
}

template <uint32_t K_MAX>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_multitok(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    const float* __restrict__ d_w13_factor,
    __nv_bfloat16* __restrict__ d_act_buf,
    uint32_t tile_off,
    uint32_t num_idx)
{
    const uint32_t n_tiles = d_num_tiles[num_idx];
    const uint32_t hw = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u; /* 0..15 */
    const uint32_t i  = blockIdx.x * 8u + hw;
    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    const uint64_t pol = l2_evict_first_policy();

    __shared__ uint32_t s_tok[8];

    for (uint32_t tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {
        const TileMeta tm = d_tiles[tile_off + tile_id];
        const uint32_t e         = tm.expert;
        const uint32_t batch     = tm.tok_cnt;
        const uint32_t tok_start = tm.tok_start;

        if (threadIdx.x < 8u) {
            const uint32_t idx = (threadIdx.x < batch) ? threadIdx.x : 0u;
            s_tok[threadIdx.x] = (uint32_t)d_sorted_tok[tok_start + idx] >> 3;
        }
        __syncthreads();

        const float factor = d_w13_factor[e];
        const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
        const size_t u_row = g_row + 1u;
        const uint8_t* wg = d_w13       + g_row * (INK2_H / 2u);
        const uint8_t* wu = d_w13       + u_row * (INK2_H / 2u);
        const uint8_t* sg = d_w13_scale + g_row * (INK2_H / 16u);
        const uint8_t* su = d_w13_scale + u_row * (INK2_H / 16u);

        if (batch == 1u) {
            moe_nvfp4_w13_hw_exec<1u>(d_x, s_tok, wg, wu, sg, su, factor, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else if (batch == 2u) {
            moe_nvfp4_w13_hw_exec<2u>(d_x, s_tok, wg, wu, sg, su, factor, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else if constexpr (K_MAX <= 4u) {
            moe_nvfp4_w13_hw_exec<4u>(d_x, s_tok, wg, wu, sg, su, factor, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else {
            if (batch <= 4u) {
                moe_nvfp4_w13_hw_exec<4u>(d_x, s_tok, wg, wu, sg, su, factor, hl, hmask, tok_start, batch, i, pol, d_act_buf);
            } else {
                moe_nvfp4_w13_hw_exec<8u>(d_x, s_tok, wg, wu, sg, su, factor, hl, hmask, tok_start, batch, i, pol, d_act_buf);
            }
        }
        if (tile_id + gridDim.y < n_tiles) __syncthreads();
    }
}

/* 2-row-per-half-warp NVFP4 w2 multi-token GEMV:
 * 16 output rows/CTA -> 144 CTAs/expert (3 exact waves on 48 SMs!), 2x activation reuse, 2x DRAM MLP! */
template <uint32_t NT, bool OUT_F32>
__device__ __forceinline__ void moe_nvfp4_w2_2row_hw_exec(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ wp1,
    const uint8_t* __restrict__ sp0,
    const uint8_t* __restrict__ sp1,
    float factor,
    uint32_t hl,
    uint32_t hmask,
    uint32_t tok_start,
    uint32_t batch,
    uint32_t r0,
    uint64_t pol,
    void* __restrict__ d_sorted_out_raw)
{
    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        acc0[tb] = 0.0f;
        acc1[tb] = 0.0f;
    }

    auto accum_oct = [&](uint32_t q0_oct, uint32_t q1_oct, float sc0, float sc1, uint32_t k_off) {
        uint32_t w0, w1, w2, w3;
        e2m1x8_to_bf16x2x4_sm121(q0_oct, w0, w1, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint32_t t_clamped = (NT <= 2u) ? tb : ((tb < batch) ? tb : 0u);
            const uint4 xv = __ldg((const uint4*)(d_act_buf + (size_t)(tok_start + t_clamped) * INK2_I + k_off));
            acc0[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), sc0, acc0[tb]);
        }
        e2m1x8_to_bf16x2x4_sm121(q1_oct, w0, w1, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint32_t t_clamped = (NT <= 2u) ? tb : ((tb < batch) ? tb : 0u);
            const uint4 xv = __ldg((const uint4*)(d_act_buf + (size_t)(tok_start + t_clamped) * INK2_I + k_off));
            acc1[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), sc1, acc1[tb]);
        }
    };

    #pragma unroll 1
    for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t pblk = it * 16u + hl;
        const uint4 q0 = ld_evict_first_u4(wp0 + pblk * 16u, pol);
        const uint4 q1 = ld_evict_first_u4(wp1 + pblk * 16u, pol);
        const float2 sc0 = fp8x2_to_f32x2(ld_nc_u16(sp0 + pblk * 2u));
        const float2 sc1 = fp8x2_to_f32x2(ld_nc_u16(sp1 + pblk * 2u));
        const uint32_t k_base = pblk * 32u;
        accum_oct(q0.x, q1.x, sc0.x, sc1.x, k_base +  0u);
        accum_oct(q0.y, q1.y, sc0.x, sc1.x, k_base +  8u);
        accum_oct(q0.z, q1.z, sc0.y, sc1.y, k_base + 16u);
        accum_oct(q0.w, q1.w, sc0.y, sc1.y, k_base + 24u);
    }

    /* Final 128 elems (blocks 64..71, 64 bytes/row): 16 lanes x 4B = 64B coalesced, 100% lane util! */
    {
        const uint32_t q0_tail = ld_evict_first_u32(wp0 + 512u + hl * 4u, pol);
        const uint32_t q1_tail = ld_evict_first_u32(wp1 + 512u + hl * 4u, pol);
        const float sc0_t = e4m3_to_f32(sp0[64u + (hl >> 1)]);
        const float sc1_t = e4m3_to_f32(sp1[64u + (hl >> 1)]);
        accum_oct(q0_tail, q1_tail, sc0_t, sc1_t, 1024u + hl * 8u);
    }

    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        const float v0 = subwarp_sum16(acc0[tb], hmask) * factor;
        const float v1 = subwarp_sum16(acc1[tb], hmask) * factor;
        if (hl == 0u && tb < batch) {
            const size_t off = (size_t)(tok_start + tb) * INK2_H + r0;
            if constexpr (OUT_F32) {
                *reinterpret_cast<float2*>(reinterpret_cast<float*>(d_sorted_out_raw) + off) = make_float2(v0, v1);
            } else {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(d_sorted_out_raw) + off) = __floats2bfloat162_rn(v0, v1);
            }
        }
    }
}

template <uint32_t K_MAX, bool OUT_F32>
__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_multitok(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    const float* __restrict__ d_w2_factor,
    void* __restrict__ d_sorted_out_raw,
    uint32_t tile_off,
    uint32_t num_idx)
{
    const uint32_t n_tiles = d_num_tiles[num_idx];
    const uint32_t hw = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u; /* 0..15 */
    const uint32_t r0 = (blockIdx.x * 8u + hw) * 2u;
    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {
        const TileMeta tm = d_tiles[tile_off + tile_id];
        const uint32_t e         = tm.expert;
        const uint32_t batch     = tm.tok_cnt;
        const uint32_t tok_start = tm.tok_start;
        const float factor       = d_w2_factor[e];

        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = d_w2       + w_row0 * (INK2_I / 2u);
        const uint8_t* wp1 = wp0        + (INK2_I / 2u);
        const uint8_t* sp0 = d_w2_scale + w_row0 * (INK2_I / 16u);
        const uint8_t* sp1 = sp0        + (INK2_I / 16u);

        if (batch == 1u) {
            moe_nvfp4_w2_2row_hw_exec<1u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, factor, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else if (batch == 2u) {
            moe_nvfp4_w2_2row_hw_exec<2u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, factor, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else if constexpr (K_MAX <= 4u) {
            moe_nvfp4_w2_2row_hw_exec<4u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, factor, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else {
            if (batch <= 4u) {
                moe_nvfp4_w2_2row_hw_exec<4u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, factor, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
            } else {
                moe_nvfp4_w2_2row_hw_exec<8u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, factor, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
            }
        }
    }
}

template <uint32_t BM, uint32_t K_GEMV, bool OUT_F32>
static void dispatch_moe_nvfp4_hybrid(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_gemv = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t gemv_gy  = (max_gemv < 48u) ? max_gemv : 48u;
    const bool need_tc = (M > K_GEMV);
    const uint32_t tc_cap = need_tc
        ? ((M <= BM) ? (P / (K_GEMV + 1u)) : (P / (K_GEMV + 1u) + P / BM))
        : 0u;

    k_moe_build_and_scatter_hybrid<BM, K_GEMV><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P, tc_cap);

    /* 1. Sparse experts (1 <= tok_cnt <= K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[cold] L2-hot! */
    k_moe_nvfp4_w13_multitok<K_GEMV><<<dim3(INK2_I / 8u, gemv_gy), 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf, tc_cap, 1u);

    k_moe_nvfp4_w2_multitok<K_GEMV, OUT_F32><<<dim3(INK2_H / 16u, gemv_gy), 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out, tc_cap, 1u);

    /* 2. Hot experts (tok_cnt > K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[hot] & d_sorted_out[hot] L2-hot! */
    if (need_tc && tc_cap > 0u) {
        k_moe_nvfp4_w13_tc_k256<BM><<<dim3(INK2_W13_ROWS / 64u, tc_cap), 128, 0, stream>>>(
            d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
            d_w13, d_w13_scale, d_w13_factor, d_act_buf);

        k_moe_nvfp4_w2_tc_k256<BM, OUT_F32><<<dim3(INK2_H / 64u, tc_cap), 128, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);
    }

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<OUT_F32><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else if constexpr (OUT_F32) {
        k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
            reinterpret_cast<const float*>(g_moe_scratch.d_sorted_out),
            g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

template <uint32_t BM, bool OUT_F32>
static void dispatch_moe_nvfp4_tc(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t k_max = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t max_tiles = k_max + (P - k_max) / BM;

    if (P <= 1024u) {
        k_moe_build_and_scatter<BM><<<1, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P);
    } else {
        k_moe_build_tiles<BM><<<1, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
            g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

        k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
            g_moe_scratch.d_tok_to_sorted, P);
    }

    dim3 g_w13(INK2_W13_ROWS / 64u, max_tiles);
    dim3 g_w2(INK2_H / 64u, max_tiles);

    if constexpr (BM <= 32u) {
        k_moe_nvfp4_w13_tc_k256<BM><<<g_w13, 128, 0, stream>>>(
            d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
            d_w13, d_w13_scale, d_w13_factor, d_act_buf);

        k_moe_nvfp4_w2_tc_k256<BM, OUT_F32><<<g_w2, 128, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);
    } else {
        k_moe_nvfp4_w13_tc_k128<BM><<<g_w13, 128, 0, stream>>>(
            d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
            d_w13, d_w13_scale, d_w13_factor, d_act_buf);

        k_moe_nvfp4_w2_tc_k128<BM><<<g_w2, 128, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);
    }

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<OUT_F32><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else if constexpr (OUT_F32) {
        k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
            reinterpret_cast<const float*>(g_moe_scratch.d_sorted_out),
            g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

/* Single-CTA prefill tile builder + SMEM-atomic scatter with per-tile Belady L2::evict_first flag
 * stored in bit 15 of TileMeta::expert (1 on each expert's final/only tile -> preserves d_x & d_act_buf in L2,
 * 0 on non-final tiles of hot multi-tile experts -> keeps hot expert weights resident in 24 MiB L2!). */
template <uint32_t BM>
__global__ void __launch_bounds__(256) k_moe_build_and_scatter_prefill(
    const int32_t* __restrict__ top_idx,
    TileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ tok_to_sorted,
    uint32_t P)
{
    __shared__ uint32_t s_counts[INK2_N_EXP];
    __shared__ uint32_t s_sort[INK2_N_EXP];
    __shared__ uint32_t s_write_pos[INK2_N_EXP];
    const uint32_t tid = threadIdx.x;

    if (tid < INK2_N_EXP) s_counts[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < P; p += 256u) {
        const uint32_t e = (uint32_t)top_idx[p];
        if (e < INK2_N_EXP) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    if (tid < INK2_N_EXP) {
        s_sort[tid] = (s_counts[tid] << 7) | (127u - tid);
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= INK2_N_EXP; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < INK2_N_EXP) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_sort[tid];
                    const uint32_t b = s_sort[ixj];
                    const bool desc = ((tid & k) == 0u);
                    if (desc ? (a < b) : (a > b)) {
                        s_sort[tid] = b;
                        s_sort[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t acc = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t i = 0u; i < INK2_N_EXP; ++i) {
            const uint32_t key = s_sort[i];
            const uint32_t c = key >> 7;
            if (c == 0u) break;
            const uint32_t e = 127u - (key & 127u);
            s_write_pos[e] = acc;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                TileMeta tm;
                tm.expert    = (uint16_t)(e | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = acc + off;
                tm.done_cnt  = 0u;
                tm._pad      = 0u;
                d_tiles[n_tiles++] = tm;
            }
            acc += c;
        }
        d_num_tiles[0] = n_tiles;
    }
    __syncthreads();

    for (uint32_t mk = tid; mk < P; mk += 256u) {
        const uint32_t e = (uint32_t)top_idx[mk];
        if (e < INK2_N_EXP) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            sorted_tok[pos]   = (int32_t)mk;
            tok_to_sorted[mk] = (int32_t)pos;
        }
    }
}

/* ============================================================================
 * 4C. Prefill (M >= 192) 2D Warp-Tiled LDG.256 + 2-Stage cp.async NVFP4 MoE TC
 *     - BN=128, BM=64, NW=4, MW=2 (256 threads): 2x4 MMA/warp (32 FP32 accs)
 *     - K_TILE=256 (128B full-line LDG.256 weight burst) + K_SUB=64 2-stage cp.async s_x
 *     - Halves d_x & d_act_buf reads (18 CTAs/tile), bank-conflict-free swizzled s_w & s_x,
 *       per-tile Belady L2::evict_first, coalesced STG.128 SMEM epilogue, STACK:0 LOCAL:0!
 * ============================================================================ */
template <uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, bool IS_W13, bool DISCARD_ACT = false>
__global__ void __launch_bounds__(NW * MW * 32u) k_moe_nvfp4_prefill_tc(
    const __nv_bfloat16* __restrict__ d_in,
    TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w,
    const uint8_t* __restrict__ d_w_scale,
    const float* __restrict__ d_w_factor,
    __nv_bfloat16* __restrict__ d_out)
{
    constexpr uint32_t K_DIM        = IS_W13 ? INK2_H : INK2_I;
    constexpr uint32_t N_DIM        = IS_W13 ? INK2_W13_ROWS : INK2_H;
    constexpr uint32_t OUT_DIM      = IS_W13 ? INK2_I : INK2_H;
    constexpr uint32_t OUT_N        = IS_W13 ? (BN / 2u) : BN;
    constexpr uint32_t THREADS      = NW * MW * 32u;
    constexpr uint32_t RN_W         = BN / NW;
    constexpr uint32_t N_TILES      = RN_W / 16u;
    constexpr uint32_t BM_W         = BM / MW;
    constexpr uint32_t NS           = BM_W / 8u;
    constexpr uint32_t K_FULL       = K_DIM & ~255u;
    constexpr bool     HAS_128_TAIL = ((K_DIM & 255u) == 128u);
    constexpr uint32_t W_TOTAL      = BN * 4u;
    constexpr uint32_t W_ITERS      = (W_TOTAL + THREADS - 1u) / THREADS;
    constexpr uint32_t X_PASSES     = (BM * 8u) / THREADS;
    constexpr uint32_t ROWS_PASS    = THREADS / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp % NW;
    const uint32_t mw   = warp / NW;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t bn0   = blockIdx.x * BN;
    const uint32_t m_off = mw * BM_W;
    const float factor   = d_w_factor[e];

    __shared__ uint4    s_x[2][BM][8];
    __shared__ uint4    s_w[BN][8];
    __shared__ uint32_t s_sc[BN][4];
    __shared__ uint32_t s_toks[IS_W13 ? BM : 1u];
    __shared__ uint32_t s_is_last;

    if constexpr (IS_W13) {
        if (tid < BM) {
            s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
        }
        __syncthreads();
    }

    const uint64_t pol    = l2_evict_first_policy();
    const uint8_t* w_exp  = d_w       + ((size_t)e * N_DIM + bn0) * (K_DIM / 2u);
    const uint8_t* sc_exp = d_w_scale + ((size_t)e * N_DIM + bn0) * (K_DIM / 16u);

    auto issue_x64 = [&](uint32_t stage, uint32_t k_sub) {
        const uint32_t r0 = tid >> 3;
        const uint32_t c8 = tid & 7u;
        #pragma unroll
        for (uint32_t pass = 0u; pass < X_PASSES; ++pass) {
            const uint32_t row_base = pass * ROWS_PASS;
            if (pass == 0u || row_base < batch) {
                const uint32_t tok = row_base + r0;
                const uint32_t cs  = swiz_k64_u4(tok, c8);
                const int sz = (tok < batch) ? 16 : 0;
                const __nv_bfloat16* src;
                if constexpr (IS_W13) {
                    src = d_in + (size_t)s_toks[tok] * INK2_H + k_sub + c8 * 8u;
                } else {
                    const uint32_t t_safe = (tok < batch) ? tok : 0u;
                    src = d_in + (size_t)(tok_start + t_safe) * INK2_I + k_sub + c8 * 8u;
                }
                cp_async_ca_16(&s_x[stage][tok][cs], src, sz);
            }
        }
        cp_async_commit();
    };

    uint4 rw_a[W_ITERS], rw_b[W_ITERS];
    uint32_t rsc[W_ITERS];

    auto prefetch_w256 = [&](uint32_t k0) {
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_ITERS; ++wi) {
            const uint32_t idx = tid + wi * THREADS;
            if (idx < W_TOTAL) {
                const uint32_t row = idx >> 2;
                const uint32_t c4  = idx & 3u;
                const uint8_t* ptr = w_exp + (size_t)row * (K_DIM / 2u) + (k0 >> 1) + c4 * 32u;
                if (evict_w) ld_evict_first_256b_u8(ptr, pol, rw_a[wi], rw_b[wi]);
                else         ld_stream_256b_u8(ptr, rw_a[wi], rw_b[wi]);
                rsc[wi] = ld_nc_u32(sc_exp + (size_t)row * (K_DIM / 16u) + (k0 >> 4) + c4 * 4u);
            }
        }
    };
    auto store_w256_smem = [&]() {
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_ITERS; ++wi) {
            const uint32_t idx = tid + wi * THREADS;
            if (idx < W_TOTAL) {
                const uint32_t row = idx >> 2;
                const uint32_t c4  = idx & 3u;
                s_w[row][swiz_sw8(row, c4 * 2u + 0u)] = rw_a[wi];
                s_w[row][swiz_sw8(row, c4 * 2u + 1u)] = rw_b[wi];
                s_sc[row][c4] = rsc[wi];
            }
        }
    };

    float d0[N_TILES][NS], d1[N_TILES][NS], d2[N_TILES][NS], d3[N_TILES][NS];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[nt][ns] = 0.0f; d1[nt][ns] = 0.0f; d2[nt][ns] = 0.0f; d3[nt][ns] = 0.0f;
        }
    }

    const uint32_t warp_toks = (batch > m_off) ? ((batch - m_off < BM_W) ? (batch - m_off) : BM_W) : 0u;
    const uint32_t active_ns = (warp_toks + 7u) >> 3;

    auto compute_sub64 = [&](uint32_t x_stage, uint32_t sub_idx) {
        if (active_ns == 0u) return;
        const uint32_t sc_shift = t * 8u;
        const uint32_t u4_col   = sub_idx * 2u + (t >> 1);
        const uint32_t u2_half  = t & 1u;
        uint32_t q0_x[N_TILES], q0_y[N_TILES], q1_x[N_TILES], q1_y[N_TILES];
        uint32_t sc0[N_TILES], sc1[N_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1_loc = r0_loc + 8u;
            const uint2 v0 = reinterpret_cast<const uint2*>(&s_w[r0_loc][swiz_sw8(r0_loc, u4_col)])[u2_half];
            const uint2 v1 = reinterpret_cast<const uint2*>(&s_w[r1_loc][swiz_sw8(r1_loc, u4_col)])[u2_half];
            q0_x[nt] = v0.x; q0_y[nt] = v0.y; q1_x[nt] = v1.x; q1_y[nt] = v1.y;
            sc0[nt] = e4m3_to_bf16x2_sm121((uint8_t)(s_sc[r0_loc][sub_idx] >> sc_shift));
            sc1[nt] = e4m3_to_bf16x2_sm121((uint8_t)(s_sc[r1_loc][sub_idx] >> sc_shift));
        }
        auto run_step = [&](uint32_t p, const uint32_t (&qa)[N_TILES], const uint32_t (&qb)[N_TILES]) {
            uint32_t a0_0[N_TILES], a2_0[N_TILES], a0_1[N_TILES], a2_1[N_TILES];
            uint32_t a1_0[N_TILES], a3_0[N_TILES], a1_1[N_TILES], a3_1[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                e2m1x8_scaled_to_bf16x2x4_sm121(qa[nt], sc0[nt], a0_0[nt], a2_0[nt], a0_1[nt], a2_1[nt]);
                e2m1x8_scaled_to_bf16x2x4_sm121(qb[nt], sc1[nt], a1_0[nt], a3_0[nt], a1_1[nt], a3_1[nt]);
            }
            const uint32_t cs = swiz_k64_u4(g, t * 2u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                if (ns >= active_ns) break;
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    mma_m16n8k16_bf16_f32(d0[nt][ns], d1[nt][ns], d2[nt][ns], d3[nt][ns],
                                          a0_0[nt], a1_0[nt], a2_0[nt], a3_0[nt], xv.x, xv.y);
                    mma_m16n8k16_bf16_f32(d0[nt][ns], d1[nt][ns], d2[nt][ns], d3[nt][ns],
                                          a0_1[nt], a1_1[nt], a2_1[nt], a3_1[nt], xv.z, xv.w);
                }
            }
        };
        run_step(0u, q0_x, q1_x);
        run_step(1u, q0_y, q1_y);
    };

    prefetch_w256(0u);
    issue_x64(0u, 0u);
    store_w256_smem();
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < K_FULL; k0 += 256u) {
        issue_x64(1u, k0 + 64u);
        compute_sub64(0u, 0u);
        cp_async_wait_all();
        __syncthreads();

        issue_x64(0u, k0 + 128u);
        compute_sub64(1u, 1u);
        cp_async_wait_all();
        __syncthreads();

        issue_x64(1u, k0 + 192u);
        compute_sub64(0u, 2u);
        cp_async_wait_all();
        __syncthreads();

        const bool has_next_256 = (k0 + 256u < K_FULL);
        if (has_next_256) prefetch_w256(k0 + 256u);
        if (has_next_256 || HAS_128_TAIL) issue_x64(0u, k0 + 256u);
        compute_sub64(1u, 3u);
        __syncthreads();

        if (has_next_256) {
            store_w256_smem();
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if constexpr (HAS_128_TAIL) {
        const uint32_t k0 = K_FULL;
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_ITERS; ++wi) {
            const uint32_t idx = tid + wi * THREADS;
            if (idx < W_TOTAL) {
                const uint32_t row = idx >> 2;
                const uint32_t c4  = idx & 3u;
                const uint8_t* ptr = w_exp + (size_t)row * (K_DIM / 2u) + (k0 >> 1) + c4 * 16u;
                const uint4 qv = evict_w ? ld_evict_first_u4(ptr, pol) : ld_cs_u4(ptr);
                s_w[row][swiz_sw8(row, c4)] = qv;
                if ((c4 & 1u) == 0u) {
                    s_sc[row][c4 >> 1] = ld_nc_u32(sc_exp + (size_t)row * (K_DIM / 16u) + (k0 >> 4) + (c4 >> 1) * 4u);
                }
            }
        }
        cp_async_wait_all();
        __syncthreads();
        issue_x64(1u, k0 + 64u);
        compute_sub64(0u, 0u);
        cp_async_wait_all();
        __syncthreads();
        compute_sub64(1u, 1u);
        __syncthreads();
    }

    /* Guaranteed last-reader L2 discard of dead d_moe_act rows for this tile (2304B = 18 exact 128B lines).
     * All sibling blockIdx.x CTAs for tile_id finish K-loop reads before acq_rel atomic arrival. */
    if constexpr (!IS_W13 && DISCARD_ACT) {
        if (tid == 0u) {
            const uint32_t prev = atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
            s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last && ((((uintptr_t)d_in) & 127u) == 0u)) {
            constexpr uint32_t LINES_PER_ROW = (INK2_I * sizeof(__nv_bfloat16)) / 128u; /* 18 */
            const uint32_t total_lines = batch * LINES_PER_ROW;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(d_in) +
                                  (size_t)tok_start * (INK2_I * sizeof(__nv_bfloat16));
            for (uint32_t li = tid; li < total_lines; li += THREADS) {
                l2_discard_128b(base + (size_t)li * 128u);
            }
        }
    }

    __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(&s_x[0][0][0]);
    if (active_ns > 0u) {
        if constexpr (IS_W13) {
            const bool is_gate = ((g & 1u) == 0u);
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
                const uint32_t i0_loc = r0_loc >> 1;
                const uint32_t i1_loc = (r0_loc + 8u) >> 1;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    if (ns >= active_ns) break;
                    const float v0 = d0[nt][ns] * factor, v1 = d1[nt][ns] * factor;
                    const float v2 = d2[nt][ns] * factor, v3 = d3[nt][ns] * factor;
                    const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
                    const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
                    const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
                    const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
                    if (is_gate) {
                        const uint32_t ta = m_off + ns * 8u + t * 2u;
                        const uint32_t tb = ta + 1u;
                        if (ta < batch) {
                            s_epi[ta * OUT_N + i0_loc] = f32_to_bf16(fast_softcapped_swiglu(v0, p0));
                            s_epi[ta * OUT_N + i1_loc] = f32_to_bf16(fast_softcapped_swiglu(v2, p2));
                        }
                        if (tb < batch) {
                            s_epi[tb * OUT_N + i0_loc] = f32_to_bf16(fast_softcapped_swiglu(v1, p1));
                            s_epi[tb * OUT_N + i1_loc] = f32_to_bf16(fast_softcapped_swiglu(v3, p3));
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
                const uint32_t r1_loc = r0_loc + 8u;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    if (ns >= active_ns) break;
                    const uint32_t ta = m_off + ns * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < batch) {
                        s_epi[ta * OUT_N + r0_loc] = f32_to_bf16(d0[nt][ns] * factor);
                        s_epi[ta * OUT_N + r1_loc] = f32_to_bf16(d2[nt][ns] * factor);
                    }
                    if (tb < batch) {
                        s_epi[tb * OUT_N + r0_loc] = f32_to_bf16(d1[nt][ns] * factor);
                        s_epi[tb * OUT_N + r1_loc] = f32_to_bf16(d3[nt][ns] * factor);
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t U4_PER_ROW = OUT_N / 8u;
    const uint32_t out_col0 = IS_W13 ? (bn0 >> 1) : bn0;
    const uint32_t total_u4 = batch * U4_PER_ROW;
    const uint4* s_epi_u4 = reinterpret_cast<const uint4*>(s_epi);
    for (uint32_t idx = tid; idx < total_u4; idx += THREADS) {
        const uint32_t tok = idx / U4_PER_ROW;
        const uint32_t c8  = idx % U4_PER_ROW;
        *(uint4*)(d_out + (size_t)(tok_start + tok) * OUT_DIM + out_col0 + c8 * 8u) = s_epi_u4[idx];
    }
}

static void dispatch_moe_nvfp4_prefill(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    constexpr uint32_t BN = 128u;
    constexpr uint32_t BM = 64u;
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t k_max = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t max_tiles = k_max + (P - k_max) / BM;

    k_moe_build_and_scatter_prefill<BM><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P);

    k_moe_nvfp4_prefill_tc<BN, BM, 4u, 2u, true, false><<<dim3(INK2_W13_ROWS / BN, max_tiles), 256, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf);

    k_moe_nvfp4_prefill_tc<BN, BM, 4u, 2u, false, true><<<dim3(INK2_H / BN, max_tiles), 256, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
        d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);

    k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
        g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

/* ============================================================================
 * 4D. Native SM121 Early-TMA 2-Term Residual NVFP4 Grouped MoE Prefill (M >= 128)
 *     - Delegates to shared src/core/sm121_nvfp4_prefill.cuh:
 *       MoeGateUpLayout::FusedInterleaved + WeightScaleLayout::LinearRowMajor
 *       + SoftcappedSwiGluActivation(4.0, 25.0).
 *     - Adaptive BM=64 / BM=128 kicks in automatically at P >= E*80 (M >= 1280).
 *     - Reuses g_moe_scratch.d_sorted_out as flat 256B-aligned MoePrefillScratch
 *       (zero internal cudaMalloc, zero extra UMA, supports M up to 4096+).
 *     - Controlled via SPARKLES_PREFILL_MOE=nvfp4_2term|1 vs w4a16|0.
 * ============================================================================ */

static bool dispatch_moe_nvfp4_prefill_2term(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    (void)d_act_buf;
    namespace np = sparkles::sm121::nvfp4_prefill;
    np::MoeNvfp4WeightsView w{};
    w.w_gate       = d_w13;
    w.w_gate_scale = d_w13_scale;
    w.w_gate_sc    = d_w13_factor;
    w.w_down       = d_w2;
    w.w_down_scale = d_w2_scale;
    w.w_down_sc    = d_w2_factor;
    w.E            = INK2_N_EXP;
    w.H            = INK2_H;
    w.I            = INK2_I;

    np::MoeLaunchConfig cfg{};
    cfg.force_bm       = 0u; /* adaptive: BM=64 for M < 1280, BM=128 for M >= 1280 */
    cfg.mid_scale2     = 0.125f;
    cfg.enable_pdl     = true;
    cfg.discard_l2     = true;
    cfg.accumulate_out = false;

    const np::SoftcappedSwiGluActivation act_fn(INK2_GATE_SOFTCAP, INK2_UP_SOFTCAP);
    const cudaError_t err = np::launch_nvfp4_moe_prefill_2term<
        np::MoeGateUpLayout::FusedInterleaved,
        np::WeightScaleLayout::LinearRowMajor,
        np::SoftcappedSwiGluActivation>(
        d_x, d_top_idx, d_top_w, w, d_out,
        g_moe_scratch.nvfp4_2term_scratch(),
        M, INK2_TOP_K, cfg, stream, act_fn);
    return err == cudaSuccess;
}

/* Hybrid Prefill-TC + Multi-Token GEMV for batched decode/verify (M = 9..160):
 *   - Cold experts (1 <= cnt <= K_GEMV): zero-sync 256B-burst multitok GEMV (~250 GB/s, 6-7 CTAs/SM!)
 *   - Hot experts (cnt > K_GEMV): 2D warp-tiled cp.async + LDG.256 TC + Belady final-pass evict_first! */
template <uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, uint32_t K_GEMV>
static void dispatch_moe_nvfp4_hybrid_prefill(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const float* d_w13_factor,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    const float* d_w2_factor,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    constexpr uint32_t THREADS = NW * MW * 32u;
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_gemv = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t gemv_gy  = (max_gemv < 48u) ? max_gemv : 48u;
    const uint32_t tc_cap   = (M <= BM) ? (P / (K_GEMV + 1u)) : (P / (K_GEMV + 1u) + P / BM);

    k_moe_build_and_scatter_hybrid<BM, K_GEMV><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P, tc_cap);

    /* Cold experts (1 <= cnt <= K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[cold] L2-hot */
    k_moe_nvfp4_w13_multitok<K_GEMV><<<dim3(INK2_I / 8u, gemv_gy), 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf, tc_cap, 1u);

    k_moe_nvfp4_w2_multitok<K_GEMV, false><<<dim3(INK2_H / 16u, gemv_gy), 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out, tc_cap, 1u);

    /* Hot experts (cnt > K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[hot] & d_sorted_out[hot] L2-hot */
    k_moe_nvfp4_prefill_tc<BN, BM, NW, MW, true, false><<<dim3(INK2_W13_ROWS / BN, tc_cap), THREADS, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_w13_factor, d_act_buf);

    if (M >= 128u) {
        k_moe_nvfp4_prefill_tc<BN, BM, NW, MW, false, true><<<dim3(INK2_H / BN, tc_cap), THREADS, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
            d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);
    } else {
        k_moe_nvfp4_prefill_tc<BN, BM, NW, MW, false, false><<<dim3(INK2_H / BN, tc_cap), THREADS, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
            d_w2, d_w2_scale, d_w2_factor, g_moe_scratch.d_sorted_out);
    }

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<false><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

void launch_moe_nvfp4(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const float* d_w13_factor,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      const float* d_w2_factor,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 2u && g_moe_scratch.ensure_prefill(M, stream)) {
        if (M >= 128u && ink2_prefill_moe_want_nvfp4_2term()) {
            if (dispatch_moe_nvfp4_prefill_2term(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                                 d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream)) {
                return;
            }
        }
        if (M <= 8u) {
            dispatch_moe_nvfp4_hybrid<8u, 8u, true>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                                    d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else if (M <= 16u) {
            dispatch_moe_nvfp4_hybrid<16u, 8u, true>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                                     d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else if (M <= 40u) {
            dispatch_moe_nvfp4_hybrid<32u, 4u, false>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                                      d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else if (M <= 96u) {
            dispatch_moe_nvfp4_hybrid_prefill<128u, 64u, 4u, 2u, 4u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else if (M <= 160u) {
            dispatch_moe_nvfp4_hybrid_prefill<128u, 64u, 4u, 2u, 8u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        } else {
            dispatch_moe_nvfp4_prefill(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale, d_w13_factor,
                                       d_w2, d_w2_scale, d_w2_factor, d_act_buf, d_out, M, stream);
        }
        return;
    }
    dim3 g1((INK2_I + 7u) / 8u, M * INK2_TOP_K);
    k_moe_nvfp4_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_w13_factor, d_act_buf, M);
    dim3 g2((INK2_H + 15u) / 16u, M);
    k_moe_nvfp4_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_w2_factor, d_out, M);
}

/* ============================================================================
 * 5. Native MXFP8 Experts (L20..23)
 *    - Zero-Shuffle 256-bit LDG.256 SM121 BF16-TC Grouped MoE (M >= 2):
 *      * BM in {8, 16, 32, 64}, K_TILE=128 (divides 2304=18*128 & 1152=9*128 exact!)
 *      * 1 lane loads 32B = 1 exact MXFP8 scale block -> 1 scale byte/lane, ZERO shuffles!
 *    - 256-bit Full-Warp Low-Register Decode (M == 1)
 * ============================================================================ */

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void moe_mxfp8_mma_step4_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t qw0, uint32_t qw1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t, uint32_t p8, uint32_t half)
{
    uint32_t b0, b1, b2, b3;
    e4m3x4_to_bf16x2x2_sm121(qw0, b0, b1);
    e4m3x4_to_bf16x2x2_sm121(qw1, b2, b3);
    const uint32_t a0 = mul_bf16x2_sm121(b0, sc0);
    const uint32_t a2 = mul_bf16x2_sm121(b1, sc0);
    const uint32_t a1 = mul_bf16x2_sm121(b2, sc1);
    const uint32_t a3 = mul_bf16x2_sm121(b3, sc1);

    const uint32_t c8 = t * 4u + p8;
    const uint32_t cs = swiz_k128_u4(g, c8);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint2 bv = reinterpret_cast<const uint2*>(&s_x[ns * 8u + g][cs])[half];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, bv.x, bv.y);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void moe_mxfp8_mma_block_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& w0a, const uint4& w0b, const uint4& w1a, const uint4& w1b,
    uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t)
{
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0a.x, w1a.x, sc0, sc1, s_x, g, t, 0u, 0u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0a.y, w1a.y, sc0, sc1, s_x, g, t, 0u, 1u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0a.z, w1a.z, sc0, sc1, s_x, g, t, 1u, 0u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0a.w, w1a.w, sc0, sc1, s_x, g, t, 1u, 1u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0b.x, w1b.x, sc0, sc1, s_x, g, t, 2u, 0u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0b.y, w1b.y, sc0, sc1, s_x, g, t, 2u, 1u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0b.z, w1b.z, sc0, sc1, s_x, g, t, 3u, 0u);
    moe_mxfp8_mma_step4_k128<NS_RUN>(d0, d1, d2, d3, w0b.w, w1b.w, sc0, sc1, s_x, g, t, 3u, 1u);
}

template <uint32_t BM>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13_tc(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w13       + ((size_t)e * INK2_W13_ROWS + r0) * INK2_H;
    const uint8_t* sr0 = d_w13_scale + ((size_t)e * INK2_W13_ROWS + r0) * (INK2_H / 32u);

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */
    /* INK2_H = 2304 = 18 * 128 exact! */
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wr0 + k_lane, pol, w0a, w0b);
        ld_evict_first_256b_u8(wr0 + 8u * INK2_H + k_lane, pol, w1a, w1b);
        const uint8_t s0_b = __ldg(sr0 + (k_lane >> 5));
        const uint8_t s1_b = __ldg(sr0 + 8u * (INK2_H / 32u) + (k_lane >> 5));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if constexpr (NS >= 2u) {
                if (rb >= 8u && batch <= 8u) break;
            }
            if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_x + (size_t)s_toks[tok] * INK2_H + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t sc0 = ue8m0_to_bf16x2(s0_b);
        const uint32_t sc1 = ue8m0_to_bf16x2(s1_b);

        if constexpr (NS == 1u) {
            moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else {
                moe_mxfp8_mma_block_k128<2u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 8u) {
                moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                moe_mxfp8_mma_block_k128<2u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else {
                moe_mxfp8_mma_block_k128<4u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            }
        } else {
            moe_mxfp8_mma_block_k128<NS>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    const uint32_t i0 = r0 >> 1;
    const uint32_t i1 = r1 >> 1;
    const bool is_gate = ((g & 1u) == 0u);

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const float v0 = d0[ns];
        const float v1 = d1[ns];
        const float v2 = d2[ns];
        const float v3 = d3[ns];
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
        if (is_gate) {
            const uint32_t ta = ns * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + ta) * INK2_I;
                dst[i0] = f32_to_bf16(fast_softcapped_swiglu(v0, p0));
                dst[i1] = f32_to_bf16(fast_softcapped_swiglu(v2, p2));
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_act_buf + (size_t)(tok_start + tb) * INK2_I;
                dst[i0] = f32_to_bf16(fast_softcapped_swiglu(v1, p1));
                dst[i1] = f32_to_bf16(fast_softcapped_swiglu(v3, p3));
            }
        }
    }
}

template <uint32_t BM, bool OUT_F32>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w2_tc(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    void* __restrict__ d_sorted_out_raw)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0 = m_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wr0 = d_w2       + ((size_t)e * INK2_H + r0) * INK2_I;
    const uint8_t* wr1 = d_w2       + ((size_t)e * INK2_H + r1) * INK2_I;
    const uint8_t* sr0 = d_w2_scale + ((size_t)e * INK2_H + r0) * (INK2_I / 32u);
    const uint8_t* sr1 = d_w2_scale + ((size_t)e * INK2_H + r1) * (INK2_I / 32u);

    __shared__ uint4 s_x[BM][16];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */
    /* INK2_I = 1152 = 9 * 128 exact! */
    for (uint32_t k0 = 0u; k0 < INK2_I; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        ld_evict_first_256b_u8(wr0 + k_lane, pol, w0a, w0b);
        ld_evict_first_256b_u8(wr1 + k_lane, pol, w1a, w1b);
        const uint8_t s0_b = __ldg(sr0 + (k_lane >> 5));
        const uint8_t s1_b = __ldg(sr1 + (k_lane >> 5));

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if constexpr (NS >= 2u) {
                if (rb >= 8u && batch <= 8u) break;
            }
            if constexpr (NS == 4u) {
                if (rb >= 16u && batch <= 16u) break;
            }
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(d_act_buf + (size_t)(tok_start + tok) * INK2_I + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t sc0 = ue8m0_to_bf16x2(s0_b);
        const uint32_t sc1 = ue8m0_to_bf16x2(s1_b);

        if constexpr (NS == 1u) {
            moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
        } else if constexpr (NS == 2u) {
            if (batch <= 8u) {
                moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else {
                moe_mxfp8_mma_block_k128<2u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 4u) {
            if (batch <= 8u) {
                moe_mxfp8_mma_block_k128<1u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                moe_mxfp8_mma_block_k128<2u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            } else {
                moe_mxfp8_mma_block_k128<4u>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
            }
        } else {
            moe_mxfp8_mma_block_k128<NS>(d0, d1, d2, d3, w0a, w0b, w1a, w1b, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if constexpr (OUT_F32) {
            float* d_out_f32 = reinterpret_cast<float*>(d_sorted_out_raw);
            if (ta < batch) {
                float* dst = d_out_f32 + (size_t)(tok_start + ta) * INK2_H;
                dst[r0] = d0[ns];
                dst[r1] = d2[ns];
            }
            if (tb < batch) {
                float* dst = d_out_f32 + (size_t)(tok_start + tb) * INK2_H;
                dst[r0] = d1[ns];
                dst[r1] = d3[ns];
            }
        } else {
            __nv_bfloat16* d_out_bf16 = reinterpret_cast<__nv_bfloat16*>(d_sorted_out_raw);
            if (ta < batch) {
                __nv_bfloat16* dst = d_out_bf16 + (size_t)(tok_start + ta) * INK2_H;
                dst[r0] = f32_to_bf16(d0[ns]);
                dst[r1] = f32_to_bf16(d2[ns]);
            }
            if (tb < batch) {
                __nv_bfloat16* dst = d_out_bf16 + (size_t)(tok_start + tb) * INK2_H;
                dst[r0] = f32_to_bf16(d1[ns]);
                dst[r1] = f32_to_bf16(d3[ns]);
            }
        }
    }
}

__device__ __forceinline__ float fp8_block16_dot_reg(
    const uint4& wv,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3) {
    return fp8_quad_dot(wv.x, x0) + fp8_quad_dot(wv.y, x1) +
           fp8_quad_dot(wv.z, x2) + fp8_quad_dot(wv.w, x3);
}

/* Decode MXFP8 w13 (M < 8):
 * Full warp (32 threads) x 256-bit L2::evict_first loads + split 16-elem reg reuse (REG=48!). */
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13(const __nv_bfloat16* __restrict__ x,
                                                       const int32_t* __restrict__ top_idx,
                                                       const uint8_t* __restrict__ w13,
                                                       const uint8_t* __restrict__ w13_scale,
                                                       __nv_bfloat16* __restrict__ act_buf,
                                                       uint32_t M) {
    const uint32_t mk = blockIdx.y;
    const uint32_t m  = mk / INK2_TOP_K;
    const uint32_t slot_k = mk % INK2_TOP_K;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t i = blockIdx.x * 4u + warp;
    if (m >= M || i >= INK2_I) return;

    const int32_t e = top_idx[(size_t)m * INK2_TOP_K + slot_k];
    const uint64_t pol = l2_evict_first_policy();
    const __nv_bfloat16* xp = x + (size_t)m * INK2_H;
    const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
    const size_t u_row = g_row + 1u;
    const uint8_t* wg = w13 + g_row * INK2_H;
    const uint8_t* wu = w13 + u_row * INK2_H;
    const uint8_t* sg = w13_scale + g_row * (INK2_H / 32u);
    const uint8_t* su = w13_scale + u_row * (INK2_H / 32u);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t blk = lane; blk < (INK2_H / 32u); blk += 32u) {
        uint4 wg0, wg1, wu0, wu1;
        ld_evict_first_256b_u8(wg + blk * 32u, pol, wg0, wg1);
        ld_evict_first_256b_u8(wu + blk * 32u, pol, wu0, wu1);
        const float sc_g = ue8m0_to_f32(sg[blk]);
        const float sc_u = ue8m0_to_f32(su[blk]);

        const __nv_bfloat16* xb = xp + blk * 32u;
        float dg, du;
        {
            const uint4 xv0 = *(const uint4*)(xb + 0u);
            const uint4 xv1 = *(const uint4*)(xb + 8u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv0.x), bf16x2_hi_f32(xv0.x), bf16x2_lo_f32(xv0.y), bf16x2_hi_f32(xv0.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv0.z), bf16x2_hi_f32(xv0.z), bf16x2_lo_f32(xv0.w), bf16x2_hi_f32(xv0.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv1.x), bf16x2_hi_f32(xv1.x), bf16x2_lo_f32(xv1.y), bf16x2_hi_f32(xv1.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv1.z), bf16x2_hi_f32(xv1.z), bf16x2_lo_f32(xv1.w), bf16x2_hi_f32(xv1.w));
            dg = fp8_block16_dot_reg(wg0, x0, x1, x2, x3);
            du = fp8_block16_dot_reg(wu0, x0, x1, x2, x3);
        }
        {
            const uint4 xv2 = *(const uint4*)(xb + 16u);
            const uint4 xv3 = *(const uint4*)(xb + 24u);
            const float4 x0 = make_float4(bf16x2_lo_f32(xv2.x), bf16x2_hi_f32(xv2.x), bf16x2_lo_f32(xv2.y), bf16x2_hi_f32(xv2.y));
            const float4 x1 = make_float4(bf16x2_lo_f32(xv2.z), bf16x2_hi_f32(xv2.z), bf16x2_lo_f32(xv2.w), bf16x2_hi_f32(xv2.w));
            const float4 x2 = make_float4(bf16x2_lo_f32(xv3.x), bf16x2_hi_f32(xv3.x), bf16x2_lo_f32(xv3.y), bf16x2_hi_f32(xv3.y));
            const float4 x3 = make_float4(bf16x2_lo_f32(xv3.z), bf16x2_hi_f32(xv3.z), bf16x2_lo_f32(xv3.w), bf16x2_hi_f32(xv3.w));
            dg += fp8_block16_dot_reg(wg1, x0, x1, x2, x3);
            du += fp8_block16_dot_reg(wu1, x0, x1, x2, x3);
        }
        acc_g = fmaf(dg, sc_g, acc_g);
        acc_u = fmaf(du, sc_u, acc_u);
    }

    acc_g = warp_sum(acc_g);
    acc_u = warp_sum(acc_u);
    if (lane == 0u) {
        act_buf[(size_t)mk * INK2_I + i] = f32_to_bf16(dev_softcapped_swiglu(acc_g, acc_u));
    }
}

/* Decode MXFP8 w2 (M < 8):
 * Full warp x 2 output rows (288 CTAs = 6 exact waves!) + 256-bit L2::evict_first loads + SMEM preload! */
__global__ void __launch_bounds__(128) k_moe_mxfp8_w2(const __nv_bfloat16* __restrict__ act_buf,
                                                      const int32_t* __restrict__ top_idx,
                                                      const float* __restrict__ top_w,
                                                      const uint8_t* __restrict__ w2,
                                                      const uint8_t* __restrict__ w2_scale,
                                                      __nv_bfloat16* __restrict__ out,
                                                      uint32_t M) {
    const uint32_t m = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0 = (blockIdx.x * 4u + warp) * 2u;
    if (m >= M || r0 >= INK2_H) return;

    __shared__ int32_t s_e[INK2_TOP_K];
    __shared__ float   s_w[INK2_TOP_K];
    if (threadIdx.x < INK2_TOP_K) {
        s_e[threadIdx.x] = top_idx[(size_t)m * INK2_TOP_K + threadIdx.x];
        s_w[threadIdx.x] = top_w[(size_t)m * INK2_TOP_K + threadIdx.x];
    }
    __syncthreads();

    const uint64_t pol = l2_evict_first_policy();

    float total0 = 0.0f, total1 = 0.0f;
    for (uint32_t slot_k = 0u; slot_k < INK2_TOP_K; ++slot_k) {
        const int32_t e = s_e[slot_k];
        const float rw = s_w[slot_k];
        const __nv_bfloat16* ap = act_buf + ((size_t)m * INK2_TOP_K + slot_k) * INK2_I;
        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = w2 + w_row0 * INK2_I;
        const uint8_t* wp1 = wp0 + INK2_I;
        const uint8_t* sp0 = w2_scale + w_row0 * (INK2_I / 32u);
        const uint8_t* sp1 = sp0 + (INK2_I / 32u);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t blk = lane; blk < (INK2_I / 32u); blk += 32u) {
            uint4 w0a, w0b, w1a, w1b;
            ld_evict_first_256b_u8(wp0 + blk * 32u, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + blk * 32u, pol, w1a, w1b);
            const float sc0 = ue8m0_to_f32(sp0[blk]);
            const float sc1 = ue8m0_to_f32(sp1[blk]);

            const __nv_bfloat16* ab = ap + blk * 32u;
            float d0, d1;
            {
                const uint4 av0 = *(const uint4*)(ab + 0u);
                const uint4 av1 = *(const uint4*)(ab + 8u);
                const float4 x0 = make_float4(bf16x2_lo_f32(av0.x), bf16x2_hi_f32(av0.x), bf16x2_lo_f32(av0.y), bf16x2_hi_f32(av0.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(av0.z), bf16x2_hi_f32(av0.z), bf16x2_lo_f32(av0.w), bf16x2_hi_f32(av0.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(av1.x), bf16x2_hi_f32(av1.x), bf16x2_lo_f32(av1.y), bf16x2_hi_f32(av1.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(av1.z), bf16x2_hi_f32(av1.z), bf16x2_lo_f32(av1.w), bf16x2_hi_f32(av1.w));
                d0 = fp8_block16_dot_reg(w0a, x0, x1, x2, x3);
                d1 = fp8_block16_dot_reg(w1a, x0, x1, x2, x3);
            }
            {
                const uint4 av2 = *(const uint4*)(ab + 16u);
                const uint4 av3 = *(const uint4*)(ab + 24u);
                const float4 x0 = make_float4(bf16x2_lo_f32(av2.x), bf16x2_hi_f32(av2.x), bf16x2_lo_f32(av2.y), bf16x2_hi_f32(av2.y));
                const float4 x1 = make_float4(bf16x2_lo_f32(av2.z), bf16x2_hi_f32(av2.z), bf16x2_lo_f32(av2.w), bf16x2_hi_f32(av2.w));
                const float4 x2 = make_float4(bf16x2_lo_f32(av3.x), bf16x2_hi_f32(av3.x), bf16x2_lo_f32(av3.y), bf16x2_hi_f32(av3.y));
                const float4 x3 = make_float4(bf16x2_lo_f32(av3.z), bf16x2_hi_f32(av3.z), bf16x2_lo_f32(av3.w), bf16x2_hi_f32(av3.w));
                d0 += fp8_block16_dot_reg(w0b, x0, x1, x2, x3);
                d1 += fp8_block16_dot_reg(w1b, x0, x1, x2, x3);
            }
            acc0 = fmaf(d0, sc0, acc0);
            acc1 = fmaf(d1, sc1, acc1);
        }
        total0 = fmaf(warp_sum(acc0), rw, total0);
        total1 = fmaf(warp_sum(acc1), rw, total1);
    }

    if (lane == 0u) {
        out[(size_t)m * INK2_H + r0]      = f32_to_bf16(total0);
        out[(size_t)m * INK2_H + r0 + 1u] = f32_to_bf16(total1);
    }
}

/* ============================================================================
 * 5B. Zero-Sync Coalesced 256B-Burst Multi-Token MXFP8 MoE GEMV (1..8 tokens/expert)
 *     - 16-lane half-warp, 100.0% lane utilization, ZERO tail divergence, ZERO sync in K-loop!
 *       * w13 (K=2304): 9 x 256B coalesced uint4 loads (exact!)
 *       * w2  (K=1152): 4 x 256B coalesced uint4 + 1 x 128B uint2 load (exact!)
 *     - 1x native SM121 E4M3->BF16x2 unpack amortized across all NT tokens in expert!
 * ============================================================================ */

template <uint32_t NT>
__device__ __forceinline__ void moe_mxfp8_w13_hw_exec(
    const __nv_bfloat16* __restrict__ d_x,
    const uint32_t (&s_tok)[8],
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const uint8_t* __restrict__ sg,
    const uint8_t* __restrict__ su,
    uint32_t hl,
    uint32_t hmask,
    uint32_t tok_start,
    uint32_t batch,
    uint32_t i,
    uint64_t pol,
    __nv_bfloat16* __restrict__ d_act_buf)
{
    float acc_g[NT];
    float acc_u[NT];
    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        acc_g[tb] = 0.0f;
        acc_u[tb] = 0.0f;
    }

    auto accum_oct = [&](uint32_t qg_lo, uint32_t qg_hi, uint32_t qu_lo, uint32_t qu_hi,
                         float fg, float fu, uint32_t k_off) {
        uint32_t w0, w1, w2, w3;
        e4m3x4_to_bf16x2x2_sm121(qg_lo, w0, w1);
        e4m3x4_to_bf16x2x2_sm121(qg_hi, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint4 xv = __ldg((const uint4*)(d_x + (size_t)s_tok[tb] * INK2_H + k_off));
            acc_g[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), fg, acc_g[tb]);
        }
        e4m3x4_to_bf16x2x2_sm121(qu_lo, w0, w1);
        e4m3x4_to_bf16x2x2_sm121(qu_hi, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint4 xv = __ldg((const uint4*)(d_x + (size_t)s_tok[tb] * INK2_H + k_off));
            acc_u[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), fu, acc_u[tb]);
        }
    };

    /* 2304 = 9 * 256 bytes EXACT (low-reg 7 CTAs/SM = 28 warps/SM)! */
    #pragma unroll 1
    for (uint32_t it = 0u; it < 9u; ++it) {
        const uint32_t k_base = it * 256u + hl * 16u;
        const uint32_t blk    = k_base >> 5;
        const uint4 qg = ld_evict_first_u4(wg + k_base, pol);
        const uint4 qu = ld_evict_first_u4(wu + k_base, pol);
        const float fg = ue8m0_to_f32(sg[blk]);
        const float fu = ue8m0_to_f32(su[blk]);
        accum_oct(qg.x, qg.y, qu.x, qu.y, fg, fu, k_base + 0u);
        accum_oct(qg.z, qg.w, qu.z, qu.w, fg, fu, k_base + 8u);
    }

    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        const float g_val = subwarp_sum16(acc_g[tb], hmask);
        const float u_val = subwarp_sum16(acc_u[tb], hmask);
        if (hl == 0u && tb < batch) {
            d_act_buf[(size_t)(tok_start + tb) * INK2_I + i] =
                f32_to_bf16(dev_softcapped_swiglu(g_val, u_val));
        }
    }
}

template <uint32_t K_MAX>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w13_multitok(
    const __nv_bfloat16* __restrict__ d_x,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w13,
    const uint8_t* __restrict__ d_w13_scale,
    __nv_bfloat16* __restrict__ d_act_buf,
    uint32_t tile_off,
    uint32_t num_idx)
{
    const uint32_t n_tiles = d_num_tiles[num_idx];
    const uint32_t hw = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u; /* 0..15 */
    const uint32_t i  = blockIdx.x * 8u + hw;
    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    const uint64_t pol = l2_evict_first_policy();

    __shared__ uint32_t s_tok[8];

    for (uint32_t tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {
        const TileMeta tm = d_tiles[tile_off + tile_id];
        const uint32_t e         = tm.expert;
        const uint32_t batch     = tm.tok_cnt;
        const uint32_t tok_start = tm.tok_start;

        if (threadIdx.x < 8u) {
            const uint32_t idx = (threadIdx.x < batch) ? threadIdx.x : 0u;
            s_tok[threadIdx.x] = (uint32_t)d_sorted_tok[tok_start + idx] >> 3;
        }
        __syncthreads();

        const size_t g_row = (size_t)e * INK2_W13_ROWS + (2u * i);
        const size_t u_row = g_row + 1u;
        const uint8_t* wg = d_w13       + g_row * INK2_H;
        const uint8_t* wu = d_w13       + u_row * INK2_H;
        const uint8_t* sg = d_w13_scale + g_row * (INK2_H / 32u);
        const uint8_t* su = d_w13_scale + u_row * (INK2_H / 32u);

        if (batch == 1u) {
            moe_mxfp8_w13_hw_exec<1u>(d_x, s_tok, wg, wu, sg, su, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else if (batch == 2u) {
            moe_mxfp8_w13_hw_exec<2u>(d_x, s_tok, wg, wu, sg, su, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else if constexpr (K_MAX <= 4u) {
            moe_mxfp8_w13_hw_exec<4u>(d_x, s_tok, wg, wu, sg, su, hl, hmask, tok_start, batch, i, pol, d_act_buf);
        } else {
            if (batch <= 4u) {
                moe_mxfp8_w13_hw_exec<4u>(d_x, s_tok, wg, wu, sg, su, hl, hmask, tok_start, batch, i, pol, d_act_buf);
            } else {
                moe_mxfp8_w13_hw_exec<8u>(d_x, s_tok, wg, wu, sg, su, hl, hmask, tok_start, batch, i, pol, d_act_buf);
            }
        }
        if (tile_id + gridDim.y < n_tiles) __syncthreads();
    }
}

template <uint32_t NT, bool OUT_F32>
__device__ __forceinline__ void moe_mxfp8_w2_2row_hw_exec(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ wp1,
    const uint8_t* __restrict__ sp0,
    const uint8_t* __restrict__ sp1,
    uint32_t hl,
    uint32_t hmask,
    uint32_t tok_start,
    uint32_t batch,
    uint32_t r0,
    uint64_t pol,
    void* __restrict__ d_sorted_out_raw)
{
    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        acc0[tb] = 0.0f;
        acc1[tb] = 0.0f;
    }

    auto accum_oct = [&](uint32_t q0_lo, uint32_t q0_hi, uint32_t q1_lo, uint32_t q1_hi,
                         float sc0, float sc1, uint32_t k_off) {
        uint32_t w0, w1, w2, w3;
        e4m3x4_to_bf16x2x2_sm121(q0_lo, w0, w1);
        e4m3x4_to_bf16x2x2_sm121(q0_hi, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint32_t t_clamped = (NT <= 2u) ? tb : ((tb < batch) ? tb : 0u);
            const uint4 xv = __ldg((const uint4*)(d_act_buf + (size_t)(tok_start + t_clamped) * INK2_I + k_off));
            acc0[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), sc0, acc0[tb]);
        }
        e4m3x4_to_bf16x2x2_sm121(q1_lo, w0, w1);
        e4m3x4_to_bf16x2x2_sm121(q1_hi, w2, w3);
        #pragma unroll
        for (uint32_t tb = 0u; tb < NT; ++tb) {
            const uint32_t t_clamped = (NT <= 2u) ? tb : ((tb < batch) ? tb : 0u);
            const uint4 xv = __ldg((const uint4*)(d_act_buf + (size_t)(tok_start + t_clamped) * INK2_I + k_off));
            acc1[tb] = fmaf(moe_dot_bf16x8_reg(w0, w1, w2, w3, xv), sc1, acc1[tb]);
        }
    };

    /* 1152 = 4 * 256 + 128 bytes EXACT (low-reg 7 CTAs/SM = 28 warps/SM)! */
    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t k_base = it * 256u + hl * 16u;
        const uint32_t blk    = k_base >> 5;
        const uint4 q0 = ld_evict_first_u4(wp0 + k_base, pol);
        const uint4 q1 = ld_evict_first_u4(wp1 + k_base, pol);
        const float sc0 = ue8m0_to_f32(sp0[blk]);
        const float sc1 = ue8m0_to_f32(sp1[blk]);
        accum_oct(q0.x, q0.y, q1.x, q1.y, sc0, sc1, k_base + 0u);
        accum_oct(q0.z, q0.w, q1.z, q1.w, sc0, sc1, k_base + 8u);
    }

    {
        const uint32_t k_base = 1024u + hl * 8u;
        const uint32_t blk    = k_base >> 5;
        const uint2 q0 = ld_evict_first_u2(wp0 + k_base, pol);
        const uint2 q1 = ld_evict_first_u2(wp1 + k_base, pol);
        const float sc0 = ue8m0_to_f32(sp0[blk]);
        const float sc1 = ue8m0_to_f32(sp1[blk]);
        accum_oct(q0.x, q0.y, q1.x, q1.y, sc0, sc1, k_base);
    }

    #pragma unroll
    for (uint32_t tb = 0u; tb < NT; ++tb) {
        const float v0 = subwarp_sum16(acc0[tb], hmask);
        const float v1 = subwarp_sum16(acc1[tb], hmask);
        if (hl == 0u && tb < batch) {
            const size_t off = (size_t)(tok_start + tb) * INK2_H + r0;
            if constexpr (OUT_F32) {
                float* dst = reinterpret_cast<float*>(d_sorted_out_raw) + off;
                dst[0] = v0;
                dst[1] = v1;
            } else {
                *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(d_sorted_out_raw) + off) = __floats2bfloat162_rn(v0, v1);
            }
        }
    }
}

template <uint32_t K_MAX, bool OUT_F32>
__global__ void __launch_bounds__(128) k_moe_mxfp8_w2_multitok(
    const __nv_bfloat16* __restrict__ d_act_buf,
    const TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ d_w2,
    const uint8_t* __restrict__ d_w2_scale,
    void* __restrict__ d_sorted_out_raw,
    uint32_t tile_off,
    uint32_t num_idx)
{
    const uint32_t n_tiles = d_num_tiles[num_idx];
    const uint32_t hw = threadIdx.x >> 4;  /* 0..7 */
    const uint32_t hl = threadIdx.x & 15u; /* 0..15 */
    const uint32_t r0 = (blockIdx.x * 8u + hw) * 2u;
    const uint32_t hmask = 0xffffu << (threadIdx.x & 16u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t tile_id = blockIdx.y; tile_id < n_tiles; tile_id += gridDim.y) {
        const TileMeta tm = d_tiles[tile_off + tile_id];
        const uint32_t e         = tm.expert;
        const uint32_t batch     = tm.tok_cnt;
        const uint32_t tok_start = tm.tok_start;

        const size_t w_row0 = (size_t)e * INK2_H + r0;
        const uint8_t* wp0 = d_w2       + w_row0 * INK2_I;
        const uint8_t* wp1 = wp0        + INK2_I;
        const uint8_t* sp0 = d_w2_scale + w_row0 * (INK2_I / 32u);
        const uint8_t* sp1 = sp0        + (INK2_I / 32u);

        if (batch == 1u) {
            moe_mxfp8_w2_2row_hw_exec<1u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else if (batch == 2u) {
            moe_mxfp8_w2_2row_hw_exec<2u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else if constexpr (K_MAX <= 4u) {
            moe_mxfp8_w2_2row_hw_exec<4u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
        } else {
            if (batch <= 4u) {
                moe_mxfp8_w2_2row_hw_exec<4u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
            } else {
                moe_mxfp8_w2_2row_hw_exec<8u, OUT_F32>(d_act_buf, wp0, wp1, sp0, sp1, hl, hmask, tok_start, batch, r0, pol, d_sorted_out_raw);
            }
        }
    }
}

template <uint32_t BM, uint32_t K_GEMV, bool OUT_F32>
static void dispatch_moe_mxfp8_hybrid(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_gemv = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t gemv_gy  = (max_gemv < 48u) ? max_gemv : 48u;
    const bool need_tc = (M > K_GEMV);
    const uint32_t tc_cap = need_tc
        ? ((M <= BM) ? (P / (K_GEMV + 1u)) : (P / (K_GEMV + 1u) + P / BM))
        : 0u;

    k_moe_build_and_scatter_hybrid<BM, K_GEMV><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P, tc_cap);

    /* Cold experts (1 <= cnt <= K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[cold] L2-hot */
    k_moe_mxfp8_w13_multitok<K_GEMV><<<dim3(INK2_I / 8u, gemv_gy), 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf, tc_cap, 1u);

    k_moe_mxfp8_w2_multitok<K_GEMV, OUT_F32><<<dim3(INK2_H / 16u, gemv_gy), 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, g_moe_scratch.d_sorted_out, tc_cap, 1u);

    /* Hot experts (cnt > K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[hot] & d_sorted_out[hot] L2-hot */
    if (need_tc && tc_cap > 0u) {
        k_moe_mxfp8_w13_tc<BM><<<dim3(INK2_W13_ROWS / 64u, tc_cap), 128, 0, stream>>>(
            d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
            d_w13, d_w13_scale, d_act_buf);

        k_moe_mxfp8_w2_tc<BM, OUT_F32><<<dim3(INK2_H / 64u, tc_cap), 128, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);
    }

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<OUT_F32><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else if constexpr (OUT_F32) {
        k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
            reinterpret_cast<const float*>(g_moe_scratch.d_sorted_out),
            g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

template <uint32_t BM, bool OUT_F32>
static void dispatch_moe_mxfp8_tc(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t k_max = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t max_tiles = k_max + (P - k_max) / BM;

    if (P <= 1024u) {
        k_moe_build_and_scatter<BM><<<1, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
            g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P);
    } else {
        k_moe_build_tiles<BM><<<1, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_counts, g_moe_scratch.d_offsets,
            g_moe_scratch.d_write_pos, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, P);

        k_moe_scatter_tokens<<<(P + 255u) / 256u, 256, 0, stream>>>(
            d_top_idx, g_moe_scratch.d_write_pos, g_moe_scratch.d_sorted_tok,
            g_moe_scratch.d_tok_to_sorted, P);
    }

    dim3 g_w13(INK2_W13_ROWS / 64u, max_tiles);
    k_moe_mxfp8_w13_tc<BM><<<g_w13, 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf);

    dim3 g_w2(INK2_H / 64u, max_tiles);
    k_moe_mxfp8_w2_tc<BM, OUT_F32><<<g_w2, 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<OUT_F32><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else if constexpr (OUT_F32) {
        k_moe_scatter_reduce_f32<<<M, 288, 0, stream>>>(
            reinterpret_cast<const float*>(g_moe_scratch.d_sorted_out),
            g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

/* ============================================================================
 * 5C. Prefill (M >= 192) 2D Warp-Tiled LDG.256 + 2-Stage cp.async MXFP8 MoE TC
 *     - BN=64, BM=96, NW=2, MW=3 (192 threads): 2x4 MMA/warp (32 FP32 accs)
 *     - BM=96 fits 99.8% of uniform M=1024 experts in 1 single tile (zero weight re-reads!)
 *     - K_TILE=128 (128B full-line LDG.256 burst) + K_SUB=64 2-stage cp.async s_x
 *     - Swizzled s_w & s_x, per-tile Belady L2::evict_first, coalesced STG.128, STACK:0 LOCAL:0!
 * ============================================================================ */
template <uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, bool IS_W13, bool DISCARD_ACT = false>
__global__ void __launch_bounds__(NW * MW * 32u) k_moe_mxfp8_prefill_tc(
    const __nv_bfloat16* __restrict__ d_in,
    TileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const uint8_t* __restrict__ d_w,
    const uint8_t* __restrict__ d_w_scale,
    __nv_bfloat16* __restrict__ d_out)
{
    constexpr uint32_t K_DIM     = IS_W13 ? INK2_H : INK2_I;
    constexpr uint32_t N_DIM     = IS_W13 ? INK2_W13_ROWS : INK2_H;
    constexpr uint32_t OUT_DIM   = IS_W13 ? INK2_I : INK2_H;
    constexpr uint32_t OUT_N     = IS_W13 ? (BN / 2u) : BN;
    constexpr uint32_t THREADS   = NW * MW * 32u;
    constexpr uint32_t RN_W      = BN / NW;
    constexpr uint32_t N_TILES   = RN_W / 16u;
    constexpr uint32_t BM_W      = BM / MW;
    constexpr uint32_t NS        = BM_W / 8u;
    constexpr uint32_t W_TOTAL   = BN * 4u;
    constexpr uint32_t W_ITERS   = (W_TOTAL + THREADS - 1u) / THREADS;
    constexpr uint32_t X_PASSES  = (BM * 8u) / THREADS;
    constexpr uint32_t ROWS_PASS = THREADS / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const TileMeta tm        = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp % NW;
    const uint32_t mw   = warp / NW;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t bn0   = blockIdx.x * BN;
    const uint32_t m_off = mw * BM_W;

    __shared__ uint4    s_x[2][BM][8];
    __shared__ uint4    s_w[BN][8];
    __shared__ uint32_t s_sc[BN];
    __shared__ uint32_t s_toks[IS_W13 ? BM : 1u];
    __shared__ uint32_t s_is_last;

    if constexpr (IS_W13) {
        if (tid < BM) {
            s_toks[tid] = (tid < batch) ? ((uint32_t)d_sorted_tok[tok_start + tid] >> 3) : 0u;
        }
        __syncthreads();
    }

    const uint64_t pol    = l2_evict_first_policy();
    const uint8_t* w_exp  = d_w       + ((size_t)e * N_DIM + bn0) * K_DIM;
    const uint8_t* sc_exp = d_w_scale + ((size_t)e * N_DIM + bn0) * (K_DIM / 32u);

    auto issue_x64 = [&](uint32_t stage, uint32_t k_sub) {
        const uint32_t r0 = tid >> 3;
        const uint32_t c8 = tid & 7u;
        #pragma unroll
        for (uint32_t pass = 0u; pass < X_PASSES; ++pass) {
            const uint32_t row_base = pass * ROWS_PASS;
            if (pass == 0u || row_base < batch) {
                const uint32_t tok = row_base + r0;
                const uint32_t cs  = swiz_k64_u4(tok, c8);
                const int sz = (tok < batch) ? 16 : 0;
                const __nv_bfloat16* src;
                if constexpr (IS_W13) {
                    src = d_in + (size_t)s_toks[tok] * INK2_H + k_sub + c8 * 8u;
                } else {
                    const uint32_t t_safe = (tok < batch) ? tok : 0u;
                    src = d_in + (size_t)(tok_start + t_safe) * INK2_I + k_sub + c8 * 8u;
                }
                cp_async_ca_16(&s_x[stage][tok][cs], src, sz);
            }
        }
        cp_async_commit();
    };

    uint4 rw_a[W_ITERS], rw_b[W_ITERS];
    uint32_t rsc_val = 0u;

    auto prefetch_w128 = [&](uint32_t k0) {
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_ITERS; ++wi) {
            const uint32_t idx = tid + wi * THREADS;
            if (idx < W_TOTAL) {
                const uint32_t row = idx >> 2;
                const uint32_t c4  = idx & 3u;
                const uint8_t* ptr = w_exp + (size_t)row * K_DIM + k0 + c4 * 32u;
                if (evict_w) ld_evict_first_256b_u8(ptr, pol, rw_a[wi], rw_b[wi]);
                else         ld_stream_256b_u8(ptr, rw_a[wi], rw_b[wi]);
            }
        }
        if (tid < BN) rsc_val = ld_nc_u32(sc_exp + (size_t)tid * (K_DIM / 32u) + (k0 >> 5));
    };
    auto store_w128_smem = [&]() {
        #pragma unroll
        for (uint32_t wi = 0u; wi < W_ITERS; ++wi) {
            const uint32_t idx = tid + wi * THREADS;
            if (idx < W_TOTAL) {
                const uint32_t row = idx >> 2;
                const uint32_t c4  = idx & 3u;
                s_w[row][swiz_sw8(row, c4 * 2u + 0u)] = rw_a[wi];
                s_w[row][swiz_sw8(row, c4 * 2u + 1u)] = rw_b[wi];
            }
        }
        if (tid < BN) s_sc[tid] = rsc_val;
    };

    float d0[N_TILES][NS], d1[N_TILES][NS], d2[N_TILES][NS], d3[N_TILES][NS];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[nt][ns] = 0.0f; d1[nt][ns] = 0.0f; d2[nt][ns] = 0.0f; d3[nt][ns] = 0.0f;
        }
    }

    const uint32_t warp_toks = (batch > m_off) ? ((batch - m_off < BM_W) ? (batch - m_off) : BM_W) : 0u;
    const uint32_t active_ns = (warp_toks + 7u) >> 3;

    auto compute_sub64 = [&](uint32_t x_stage, uint32_t sub_idx) {
        if (active_ns == 0u) return;
        const uint32_t sc_shift = (sub_idx * 2u + (t >> 1)) * 8u;
        const uint32_t w_col    = sub_idx * 4u + t;
        uint4 w0[N_TILES], w1[N_TILES];
        uint32_t sc0[N_TILES], sc1[N_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1_loc = r0_loc + 8u;
            w0[nt]  = s_w[r0_loc][swiz_sw8(r0_loc, w_col)];
            w1[nt]  = s_w[r1_loc][swiz_sw8(r1_loc, w_col)];
            sc0[nt] = ue8m0_to_bf16x2((uint8_t)(s_sc[r0_loc] >> sc_shift));
            sc1[nt] = ue8m0_to_bf16x2((uint8_t)(s_sc[r1_loc] >> sc_shift));
        }
        auto run_step = [&](uint32_t p, bool hi_half) {
            uint32_t a0_0[N_TILES], a1_0[N_TILES], a2_0[N_TILES], a3_0[N_TILES];
            uint32_t a0_1[N_TILES], a1_1[N_TILES], a2_1[N_TILES], a3_1[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t q0a = hi_half ? w0[nt].z : w0[nt].x;
                const uint32_t q0b = hi_half ? w0[nt].w : w0[nt].y;
                const uint32_t q1a = hi_half ? w1[nt].z : w1[nt].x;
                const uint32_t q1b = hi_half ? w1[nt].w : w1[nt].y;
                uint32_t b0, b1, b2, b3;
                e4m3x4_to_bf16x2x2_sm121(q0a, b0, b1); e4m3x4_to_bf16x2x2_sm121(q1a, b2, b3);
                a0_0[nt] = mul_bf16x2_sm121(b0, sc0[nt]); a2_0[nt] = mul_bf16x2_sm121(b1, sc0[nt]);
                a1_0[nt] = mul_bf16x2_sm121(b2, sc1[nt]); a3_0[nt] = mul_bf16x2_sm121(b3, sc1[nt]);
                e4m3x4_to_bf16x2x2_sm121(q0b, b0, b1); e4m3x4_to_bf16x2x2_sm121(q1b, b2, b3);
                a0_1[nt] = mul_bf16x2_sm121(b0, sc0[nt]); a2_1[nt] = mul_bf16x2_sm121(b1, sc0[nt]);
                a1_1[nt] = mul_bf16x2_sm121(b2, sc1[nt]); a3_1[nt] = mul_bf16x2_sm121(b3, sc1[nt]);
            }
            const uint32_t cs = swiz_k64_u4(g, t * 2u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                if (ns >= active_ns) break;
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    mma_m16n8k16_bf16_f32(d0[nt][ns], d1[nt][ns], d2[nt][ns], d3[nt][ns],
                                          a0_0[nt], a1_0[nt], a2_0[nt], a3_0[nt], xv.x, xv.y);
                    mma_m16n8k16_bf16_f32(d0[nt][ns], d1[nt][ns], d2[nt][ns], d3[nt][ns],
                                          a0_1[nt], a1_1[nt], a2_1[nt], a3_1[nt], xv.z, xv.w);
                }
            }
        };
        run_step(0u, false);
        run_step(1u, true);
    };

    prefetch_w128(0u);
    issue_x64(0u, 0u);
    store_w128_smem();
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < K_DIM; k0 += 128u) {
        const bool has_next = (k0 + 128u < K_DIM);
        issue_x64(1u, k0 + 64u);
        compute_sub64(0u, 0u);
        cp_async_wait_all();
        __syncthreads();

        if (has_next) prefetch_w128(k0 + 128u);
        if (has_next) issue_x64(0u, k0 + 128u);
        compute_sub64(1u, 1u);
        __syncthreads();

        if (has_next) {
            store_w128_smem();
            cp_async_wait_all();
            __syncthreads();
        }
    }

    /* Guaranteed last-reader L2 discard of dead d_moe_act rows for this tile (2304B = 18 exact 128B lines). */
    if constexpr (!IS_W13 && DISCARD_ACT) {
        if (tid == 0u) {
            const uint32_t prev = atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
            s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
        }
        __syncthreads();
        if (s_is_last && ((((uintptr_t)d_in) & 127u) == 0u)) {
            constexpr uint32_t LINES_PER_ROW = (INK2_I * sizeof(__nv_bfloat16)) / 128u; /* 18 */
            const uint32_t total_lines = batch * LINES_PER_ROW;
            const uint8_t* base = reinterpret_cast<const uint8_t*>(d_in) +
                                  (size_t)tok_start * (INK2_I * sizeof(__nv_bfloat16));
            for (uint32_t li = tid; li < total_lines; li += THREADS) {
                l2_discard_128b(base + (size_t)li * 128u);
            }
        }
    }

    __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(&s_x[0][0][0]);
    if (active_ns > 0u) {
        if constexpr (IS_W13) {
            const bool is_gate = ((g & 1u) == 0u);
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
                const uint32_t i0_loc = r0_loc >> 1;
                const uint32_t i1_loc = (r0_loc + 8u) >> 1;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    if (ns >= active_ns) break;
                    const float v0 = d0[nt][ns], v1 = d1[nt][ns], v2 = d2[nt][ns], v3 = d3[nt][ns];
                    const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
                    const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
                    const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
                    const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
                    if (is_gate) {
                        const uint32_t ta = m_off + ns * 8u + t * 2u;
                        const uint32_t tb = ta + 1u;
                        if (ta < batch) {
                            s_epi[ta * OUT_N + i0_loc] = f32_to_bf16(fast_softcapped_swiglu(v0, p0));
                            s_epi[ta * OUT_N + i1_loc] = f32_to_bf16(fast_softcapped_swiglu(v2, p2));
                        }
                        if (tb < batch) {
                            s_epi[tb * OUT_N + i0_loc] = f32_to_bf16(fast_softcapped_swiglu(v1, p1));
                            s_epi[tb * OUT_N + i1_loc] = f32_to_bf16(fast_softcapped_swiglu(v3, p3));
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
                const uint32_t r1_loc = r0_loc + 8u;
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    if (ns >= active_ns) break;
                    const uint32_t ta = m_off + ns * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < batch) {
                        s_epi[ta * OUT_N + r0_loc] = f32_to_bf16(d0[nt][ns]);
                        s_epi[ta * OUT_N + r1_loc] = f32_to_bf16(d2[nt][ns]);
                    }
                    if (tb < batch) {
                        s_epi[tb * OUT_N + r0_loc] = f32_to_bf16(d1[nt][ns]);
                        s_epi[tb * OUT_N + r1_loc] = f32_to_bf16(d3[nt][ns]);
                    }
                }
            }
        }
    }
    __syncthreads();

    constexpr uint32_t U4_PER_ROW = OUT_N / 8u;
    const uint32_t out_col0 = IS_W13 ? (bn0 >> 1) : bn0;
    const uint32_t total_u4 = batch * U4_PER_ROW;
    const uint4* s_epi_u4 = reinterpret_cast<const uint4*>(s_epi);
    for (uint32_t idx = tid; idx < total_u4; idx += THREADS) {
        const uint32_t tok = idx / U4_PER_ROW;
        const uint32_t c8  = idx % U4_PER_ROW;
        *(uint4*)(d_out + (size_t)(tok_start + tok) * OUT_DIM + out_col0 + c8 * 8u) = s_epi_u4[idx];
    }
}

static void dispatch_moe_mxfp8_prefill(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    constexpr uint32_t BN = 64u;
    constexpr uint32_t BM = 96u;
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t k_max = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t max_tiles = k_max + (P - k_max) / BM;

    k_moe_build_and_scatter_prefill<BM><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P);

    k_moe_mxfp8_prefill_tc<BN, BM, 2u, 3u, true, false><<<dim3(INK2_W13_ROWS / BN, max_tiles), 192, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf);

    k_moe_mxfp8_prefill_tc<BN, BM, 2u, 3u, false, true><<<dim3(INK2_H / BN, max_tiles), 192, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
        d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);

    k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
        g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
}

/* Hybrid Prefill-TC + Multi-Token GEMV for batched decode/verify (M = 9..160):
 *   - Cold experts (1 <= cnt <= K_GEMV): zero-sync 256B-burst multitok GEMV (~250 GB/s, 7 CTAs/SM!)
 *   - Hot experts (cnt > K_GEMV): 2D warp-tiled cp.async + LDG.256 TC + Belady final-pass evict_first! */
template <uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, uint32_t K_GEMV>
static void dispatch_moe_mxfp8_hybrid_prefill(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_act_buf,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    constexpr uint32_t THREADS = NW * MW * 32u;
    const uint32_t P = M * INK2_TOP_K;
    const uint32_t max_gemv = (P < INK2_N_EXP) ? P : INK2_N_EXP;
    const uint32_t gemv_gy  = (max_gemv < 48u) ? max_gemv : 48u;
    const uint32_t tc_cap   = (M <= BM) ? (P / (K_GEMV + 1u)) : (P / (K_GEMV + 1u) + P / BM);

    k_moe_build_and_scatter_hybrid<BM, K_GEMV><<<1, 256, 0, stream>>>(
        d_top_idx, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        g_moe_scratch.d_sorted_tok, g_moe_scratch.d_tok_to_sorted, P, tc_cap);

    /* Cold experts (1 <= cnt <= K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[cold] L2-hot */
    k_moe_mxfp8_w13_multitok<K_GEMV><<<dim3(INK2_I / 8u, gemv_gy), 128, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf, tc_cap, 1u);

    k_moe_mxfp8_w2_multitok<K_GEMV, false><<<dim3(INK2_H / 16u, gemv_gy), 128, 0, stream>>>(
        d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles,
        d_w2, d_w2_scale, g_moe_scratch.d_sorted_out, tc_cap, 1u);

    /* Hot experts (cnt > K_GEMV): w13 -> w2 back-to-back keeps d_act_buf[hot] & d_sorted_out[hot] L2-hot */
    k_moe_mxfp8_prefill_tc<BN, BM, NW, MW, true, false><<<dim3(INK2_W13_ROWS / BN, tc_cap), THREADS, 0, stream>>>(
        d_x, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, g_moe_scratch.d_sorted_tok,
        d_w13, d_w13_scale, d_act_buf);

    if (M >= 128u) {
        k_moe_mxfp8_prefill_tc<BN, BM, NW, MW, false, true><<<dim3(INK2_H / BN, tc_cap), THREADS, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
            d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);
    } else {
        k_moe_mxfp8_prefill_tc<BN, BM, NW, MW, false, false><<<dim3(INK2_H / BN, tc_cap), THREADS, 0, stream>>>(
            d_act_buf, g_moe_scratch.d_tiles, g_moe_scratch.d_num_tiles, nullptr,
            d_w2, d_w2_scale, g_moe_scratch.d_sorted_out);
    }

    if (M <= 32u) {
        k_moe_scatter_reduce_warp<false><<<dim3(9u, M), 32, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    } else {
        k_moe_scatter_reduce<<<M, 288, 0, stream>>>(
            g_moe_scratch.d_sorted_out, g_moe_scratch.d_tok_to_sorted, d_top_w, d_out, M);
    }
}

/* ============================================================================
 * 5D. Native SM121 Early-TMA MXFP8 (OMMA.SF.16832, block-32 UE8M0) MoE Prefill
 *     - Replaces BF16-TC on L20..23 for M >= 128 (BM=64 for 128..1279, BM=128 for M >= 1280)
 *     - Reuses g_moe_scratch.d_sorted_out (ZERO extra VRAM, ZERO internal cudaMalloc)
 *     - Stage 0+1: Concurrent tile builder/scatter + coalesced BF16->MXFP8 quant & cs zero acc
 *     - Stage 2:   128t 2-CTA/SM TMA W13 + cp.async X + OMMA.SF.16832 + fused SoftcappedSwiGLU(4,25)
 *                  directly quantized to tile-contiguous MXFP8 mid_e4m3 + mid_sf_rm
 *     - Stage 3:   128t 2-CTA/SM 3-stage full-TMA W2 + mid_e4m3 + OMMA.SF.16832 + weighted
 *                  red.global.add.v4.f32 scatter-add + last-reader L2 discard of mid_e4m3
 *     - Stage 4:   Vectorized acc_f32 -> BF16 d_out + L2 discard of acc_f32
 *     - Controlled via SPARKLES_PREFILL_MXFP8_MOE=mxfp8|1 (default) vs bf16|0.
 * ============================================================================ */

namespace {

static constexpr uint32_t INK2_MOE_MXFP8_GU_SMEM_BM128 = 36864u; /* 2 CTAs/SM */
static constexpr uint32_t INK2_MOE_MXFP8_GU_SMEM_BM64  = 28672u; /* 2 CTAs/SM */
static constexpr uint32_t INK2_MOE_MXFP8_DN_SMEM_BM128 = 49280u; /* 2 CTAs/SM */
static constexpr uint32_t INK2_MOE_MXFP8_DN_SMEM_BM64  = 37888u; /* 2 CTAs/SM */

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void moe_mma_m16n8k32_mxf8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ void moe_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_s) {
    if (amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        sf    = static_cast<uint8_t>(e);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    } else {
        sf    = 0u;
        inv_s = 0.0f;
    }
}

__device__ __forceinline__ uint32_t moe_bf16x4_to_e4m3x4(uint32_t b01, uint32_t b23, float inv_s) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo)
        : "f"(bf16x2_lo_f32(b01) * inv_s), "f"(bf16x2_hi_f32(b01) * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi)
        : "f"(bf16x2_lo_f32(b23) * inv_s), "f"(bf16x2_hi_f32(b23) * inv_s));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

/* 128-thread 64x64 (BM=128) or 64x32 (BM=64) warp-tile MXFP8 OMMA.SF.16832 compute helper (4.0 OMMA/LDSM). */
template <uint32_t BM, uint16_t B0, uint16_t B1>
__device__ __forceinline__ void moe_mxfp8_compute_k64_128t(
    float (&d0)[4][BM >> 4], float (&d1)[4][BM >> 4], float (&d2)[4][BM >> 4], float (&d3)[4][BM >> 4],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[BM][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0, uint32_t sfa1, uint32_t sfa2, uint32_t sfa3, uint32_t sfb_q0, uint32_t sfb_q1)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    uint32_t a0[4], a1[4], a2[4], a3[4];
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
    const uint32_t sfa[4] = {sfa0, sfa1, sfa2, sfa3};
    const uint32_t c4x = 2u + ldm_c4_half;
    const uint32_t c4w = 2u + ldm_w_c4_off;

    if constexpr (BM == 128u) {
        /* ks = 0 (B0) */
        nd::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][nd::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][nd::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &s_x[x0 +  0u][nd::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
        nd::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][nd::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][nd::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
        }
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][nd::swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
        }
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][nd::swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
        }
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][nd::swiz_w64_u4(x0, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
            const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
            nd::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][nd::swiz_w64_u4(rw, c4w)]);
        }

        /* ks = 1 (B1) */
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
        }
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][nd::swiz_w64_u4(x0 + 32u, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
        }
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][nd::swiz_w64_u4(x0 + 48u, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
        }
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
        }
    } else {
        (void)sfb_q1;
        /* BM == 64: 64x32 warp tile (4x4 = 16 OMMAs per k32) */
        nd::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][nd::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][nd::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &s_x[x0 +  0u][nd::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
        nd::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][nd::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][nd::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
        }
        nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][nd::swiz_w64_u4(x0, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
            const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
            nd::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][nd::swiz_w64_u4(rw, c4w)]);
        }

        /* ks = 1 (B1) */
        nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, c4x)]);
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
        }
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
            moe_mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
        }
    }
}

/* Stage 1: Quantize d_x [M, INK2_H] BF16 -> MXFP8 (x_e4m3 + row-major x_sf_rm [M, 18])
 * AND streaming-zero acc_f32 [M, INK2_H] so zeroing acc_f32 never evicts x_e4m3 from L2! */
__global__ void __launch_bounds__(256) k_moe_mxfp8_quant_x_zero_acc(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_rm,
    float* __restrict__ acc_f32,
    uint32_t M,
    uint32_t pdl_flags)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    constexpr uint32_t N_K128 = INK2_H >> 7; /* 18 */
    const uint32_t k128    = blockIdx.x;
    const uint32_t t0      = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t tok_loc = tid >> 3; /* 0..31 */
    const uint32_t lane8   = tid & 7u; /* 0..7 */
    const uint32_t tok     = t0 + tok_loc;
    const bool     active  = (tok < M);

    const uint64_t ef_pol = l2_evict_first_policy();
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    const size_t elem_off = static_cast<size_t>(tok) * INK2_H + static_cast<size_t>(k128) * 128u + static_cast<size_t>(lane8) * 16u;
    if (active) {
        const uint4* src = reinterpret_cast<const uint4*>(X + elem_off);
        if ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = nd::bf16x2_max(nd::bf16x2_absmax(u0.x, u0.y), nd::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = nd::bf16x2_max(nd::bf16x2_absmax(u1.x, u1.y), nd::bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = nd::bf16x2_max(m0, m1);
        amax = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t sf = 0u;
    float inv_s = 0.0f;
    if (active) {
        moe_ue8m0_from_amax(amax, sf, inv_s);
        *reinterpret_cast<uint4*>(X_e4m3 + elem_off) = make_uint4(
            moe_bf16x4_to_e4m3x4(u0.x, u0.y, inv_s),
            moe_bf16x4_to_e4m3x4(u0.z, u0.w, inv_s),
            moe_bf16x4_to_e4m3x4(u1.x, u1.y, inv_s),
            moe_bf16x4_to_e4m3x4(u1.z, u1.w, inv_s));
        /* Streaming-zero acc_f32 (64B/thread = 100% coalesced, zero L2 pollution!). */
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        float* ap = acc_f32 + elem_off;
        nd::st_cs_u4(ap +  0u, z4);
        nd::st_cs_u4(ap +  4u, z4);
        nd::st_cs_u4(ap +  8u, z4);
        nd::st_cs_u4(ap + 12u, z4);
    }

    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 2) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 4) << 16);
    if (active && lane8 == 0u) {
        X_sf_rm[static_cast<size_t>(tok) * N_K128 + k128] = sf03;
    }
    __syncthreads();
    nd::pdl_wait_flags(pdl_flags);
    nd::pdl_signal_flags(pdl_flags);
}

/* Stage 2: Native SM121 TMA W13 + cp.async X MXFP8 OMMA.SF.16832 Gate+Up
 *          + Fused SoftcappedSwiGLU(4.0, 25.0) -> Direct MXFP8 mid_e4m3 + mid_sf_rm. */
template <uint32_t BM>
__global__ void __launch_bounds__(128, 2) k_moe_mxfp8_gate_up_tma(
    const __grid_constant__ CUtensorMap tmapW13,
    const uint8_t* __restrict__ d_w13_scale,
    const uint8_t* __restrict__ x_e4m3,
    const uint32_t* __restrict__ x_sf_rm,
    const sparkles::sm121::nvfp4_prefill::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    uint8_t* __restrict__ mid_e4m3,
    uint32_t* __restrict__ mid_sf_rm,
    uint32_t x_disc_lines,
    uint32_t pdl_flags,
    uint32_t use_l2_hints = 1u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    constexpr uint32_t N_K128  = INK2_H >> 7; /* 18 */
    constexpr uint32_t N_K64   = INK2_H >> 6; /* 36 */
    constexpr uint32_t kWarpIn = BM >> 4;     /* 4 (BM=64) or 8 (BM=128) */

    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_w[2][128][4]; /* 16,384 B (TMA SWIZZLE_64B) */
                alignas(128) uint4 s_x[2][BM][4];  /* 16,384 B (BM=128) or 8,192 B (BM=64) */
            } p;
            alignas(128) float s_ep[BM][68];       /* 34,816 B (BM=128) or 17,408 B (BM=64) */
        } u;
        uint32_t s_toks[BM];
        uint32_t s_gw_row0;
        uint32_t s_tok_start;
        uint32_t s_num_tiles;
        uint32_t s_is_last;
        uint64_t s_w_pol;
        uint64_t mb[2];
    };
    static_assert(sizeof(Sm) <= ((BM == 128u) ? INK2_MOE_MXFP8_GU_SMEM_BM128 : INK2_MOE_MXFP8_GU_SMEM_BM64),
                  "MXFP8 MoE Gate+Up SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nd::mbar_init(&sm.mb[0], 1u);
        nd::mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    nd::pdl_wait_flags(pdl_flags);

    const uint32_t num_tiles = nd::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) {
        /* Do NOT fire premature PREEXIT from idle padding CTAs before active Stage-2 tiles finish. */
        return;
    }

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    nd::moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t col64 = blockIdx.x * 64u;
    const uint32_t bn0   = blockIdx.x * 128u;
    if (tid == 0u) {
        sm.s_gw_row0   = e * INK2_W13_ROWS + bn0;
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_w_pol     = nd::l2_policy_for_tile(evict_w);
    }
    if (tid < BM) {
        sm.s_toks[tid] = (tid < batch)
            ? nd::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]))
            : 0u;
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            nd::mbar_expect_tx(&sm.mb[st], 8192u);
            if (use_l2_hints != 0u) {
                nd::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW13, &sm.mb[st],
                                     static_cast<int32_t>(k64 << 6), static_cast<int32_t>(sm.s_gw_row0), sm.s_w_pol);
            } else {
                nd::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW13, &sm.mb[st],
                                static_cast<int32_t>(k64 << 6), static_cast<int32_t>(sm.s_gw_row0));
            }
        }
    };
    auto issue_x = [&](uint32_t st, uint32_t k64) {
        const uint32_t r0 = tid >> 2; /* 0..31 */
        const uint32_t c4 = tid & 3u; /* 0..3 */
        const size_t k_off = static_cast<size_t>(k64 << 6) + static_cast<size_t>(c4) * 16u;
        constexpr uint32_t X_PASSES = BM >> 5; /* 4 (BM=128) or 2 (BM=64) */
        #pragma unroll
        for (uint32_t pass = 0u; pass < X_PASSES; ++pass) {
            const uint32_t base = pass * 32u;
            if (pass == 0u || base < batch) {
                const uint32_t tok = base + r0;
                const uint32_t cs  = nd::swiz_w64_u4(tok, c4);
                const bool     v   = (tok < batch);
                cp_async_ca_16(&sm.u.p.s_x[st][tok][cs],
                               v ? (x_e4m3 + static_cast<size_t>(sm.s_toks[tok]) * INK2_H + k_off) : x_e4m3,
                               v ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    issue_w(0u, 0u);
    issue_x(0u, 0u);

    const uint32_t warp      = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t wm        = warp >> 1; /* 0..1 -> 64 W rows/warp */
    const uint32_t wn        = warp & 1u; /* 0..1 -> BM/2 toks/warp */
    const uint32_t g         = lane >> 2;
    const uint32_t t         = lane & 3u;
    const uint32_t warp_tok0 = wn * (BM >> 1);
    const bool     wn_active = (warp_tok0 < batch);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint32_t r0            = bn0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t tok0_id       = (t0_loc < batch) ? sm.s_toks[t0_loc] : 0u;
    const uint32_t tok1_id       = (BM == 128u && t1_loc < batch) ? sm.s_toks[t1_loc] : 0u;
    const uint32_t* w_sc_u32     = reinterpret_cast<const uint32_t*>(d_w13_scale) + static_cast<size_t>(e) * INK2_W13_ROWS * N_K128;

    auto load_scales = [&](uint32_t k128, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                           uint32_t& b0, uint32_t& b1) __attribute__((always_inline)) {
        a0 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 +  0u) * N_K128 + k128]) : 0u;
        a1 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 16u) * N_K128 + k128]) : 0u;
        a2 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 32u) * N_K128 + k128]) : 0u;
        a3 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 48u) * N_K128 + k128]) : 0u;
        b0 = (t0_loc < batch) ? nd::pdl_ld_u32(&x_sf_rm[static_cast<size_t>(tok0_id) * N_K128 + k128]) : 0u;
        if constexpr (BM == 128u) {
            b1 = (t1_loc < batch) ? nd::pdl_ld_u32(&x_sf_rm[static_cast<size_t>(tok1_id) * N_K128 + k128]) : 0u;
        } else {
            b1 = 0u;
        }
    };

    float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < kWarpIn; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    uint32_t sfa0, sfa1, sfa2, sfa3, sfb0, sfb1;
    load_scales(0u, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);

    uint32_t ph_mask = 0u;
    #pragma unroll 1
    for (uint32_t k64 = 0u; k64 < N_K64; k64 += 2u) {
        /* Sub-step 0: stage 0, overlap stage 1 fetch */
        issue_w(1u, k64 + 1u);
        issue_x(1u, k64 + 1u);
        nd::mbar_wait(&sm.mb[0], (ph_mask >> 0) & 1u);
        ph_mask ^= 1u;
        nd::cp_async_wait<1>();
        __syncthreads();

        if (wn_active) {
            moe_mxfp8_compute_k64_128t<BM, 0u, 1u>(
                d0, d1, d2, d3, sm.u.p.s_w[0], sm.u.p.s_x[0],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();

        /* Sub-step 1: stage 1, overlap next stage 0 fetch */
        const bool has_next = (k64 + 2u < N_K64);
        if (has_next) {
            issue_w(0u, k64 + 2u);
            issue_x(0u, k64 + 2u);
        }
        nd::mbar_wait(&sm.mb[1], (ph_mask >> 1) & 1u);
        ph_mask ^= 2u;
        if (has_next) nd::cp_async_wait<1>();
        else          nd::cp_async_wait<0>();
        __syncthreads();

        uint32_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u, nb0 = 0u, nb1 = 0u;
        if (has_next) {
            load_scales((k64 + 2u) >> 1, n0, n1, n2, n3, nb0, nb1);
        }
        if (wn_active) {
            moe_mxfp8_compute_k64_128t<BM, 2u, 3u>(
                d0, d1, d2, d3, sm.u.p.s_w[1], sm.u.p.s_x[1],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();
        sfa0 = n0; sfa1 = n1; sfa2 = n2; sfa3 = n3; sfb0 = nb0; sfb1 = nb1;
    }

    /* Signal Stage 3 early so it can prefetch W_down(k=0) while Stage 2 finishes its epilogue! */
    nd::pdl_signal_flags(pdl_flags);

    /* Fused register-shuffle SoftcappedSwiGLU(4.0, 25.0) -> FP32 s_ep[BM][68] */
    if (wn_active) {
        const bool is_gate = ((g & 1u) == 0u);
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t i0  = rr0 >> 1;
            const uint32_t i1  = (rr0 + 8u) >> 1;
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                const float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
                const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
                const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
                const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
                if (is_gate) {
                    const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < batch) {
                        sm.u.s_ep[ta][i0] = fast_softcapped_swiglu(v0, p0);
                        sm.u.s_ep[ta][i1] = fast_softcapped_swiglu(v2, p2);
                    }
                    if (tb < batch) {
                        sm.u.s_ep[tb][i0] = fast_softcapped_swiglu(v1, p1);
                        sm.u.s_ep[tb][i1] = fast_softcapped_swiglu(v3, p3);
                    }
                }
            }
        }
    }
    if (tid == 0u && x_disc_lines > 0u) {
        const uint32_t total_ctas = gridDim.x * sm.s_num_tiles;
        const uint32_t prev = nd::atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u);
        sm.s_is_last = (prev == (total_ctas - 1u)) ? 1u : 0u;
    } else if (tid == 0u) {
        sm.s_is_last = 0u;
    }
    __syncthreads();

    /* Direct MXFP8 block-32 quantization of s_ep[0..batch-1][0..63] -> mid_e4m3 & mid_sf_rm (100% coalesced!). */
    const uint32_t tok_start = sm.s_tok_start;
    const uint32_t blk       = lane >> 4; /* 0..1 -> 2 exact block-32s per 64 channels */
    const uint32_t sub       = lane & 15u;
    const uint32_t hmask     = blk ? 0xffff0000u : 0x0000ffffu;
    const uint32_t c0        = blk * 32u + sub * 2u;
    uint16_t* mid_sf_u16     = reinterpret_cast<uint16_t*>(mid_sf_rm);

    for (uint32_t tok = warp; tok < batch; tok += 4u) {
        const float f0 = sm.u.s_ep[tok][c0];
        const float f1 = sm.u.s_ep[tok][c0 + 1u];
        float am = fmaxf(fabsf(f0), fabsf(f1));
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(hmask, am, off));
        }
        uint8_t sf = 0u;
        float inv_s = 0.0f;
        moe_ue8m0_from_amax(am, sf, inv_s);

        uint16_t q2;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q2) : "f"(f0 * inv_s), "f"(f1 * inv_s));
        const size_t p_slot = static_cast<size_t>(tok_start + tok);
        reinterpret_cast<uint16_t*>(mid_e4m3 + p_slot * INK2_I + col64)[blk * 16u + sub] = q2;

        const uint32_t sf_other = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf), 16);
        if (lane == 0u) {
            mid_sf_u16[p_slot * (INK2_I / 64u) + blockIdx.x] =
                static_cast<uint16_t>(static_cast<uint32_t>(sf) | (sf_other << 8));
        }
    }

    if (sm.s_is_last && x_disc_lines > 0u && (reinterpret_cast<uintptr_t>(x_e4m3) & 127u) == 0u) {
        #pragma unroll 4
        for (uint32_t li = tid; li < x_disc_lines; li += 128u) {
            l2_discard_128b(x_e4m3 + static_cast<size_t>(li) * 128u);
        }
    }
#else
    (void)tmapW13; (void)d_w13_scale; (void)x_e4m3; (void)x_sf_rm;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)mid_e4m3; (void)mid_sf_rm;
    (void)x_disc_lines; (void)pdl_flags; (void)use_l2_hints;
#endif
}

/* Stage 3: Native SM121 3-Stage Full-Hardware-TMA MXFP8 OMMA.SF.16832 MoE Down-Proj
 *          + Weighted red.global.add.v4.f32 Scatter-Add. */
template <uint32_t BM>
__global__ void __launch_bounds__(128, 2) k_moe_mxfp8_down_tma(
    const __grid_constant__ CUtensorMap tmapW2,
    const __grid_constant__ CUtensorMap tmapMid,
    const uint8_t* __restrict__ d_w2_scale,
    const uint32_t* __restrict__ mid_sf_rm,
    sparkles::sm121::nvfp4_prefill::MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    float* __restrict__ acc_f32,
    const uint8_t* __restrict__ mid_disc,
    uint32_t pdl_flags,
    uint32_t use_l2_hints = 1u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    (void)mid_disc;
    constexpr uint32_t N_K128   = INK2_I >> 7; /* 9 */
    constexpr uint32_t N_K64    = INK2_I >> 6; /* 18 */
    constexpr uint32_t kWarpIn  = BM >> 4;     /* 4 (BM=64) or 8 (BM=128) */
    constexpr uint32_t kMidTx   = BM * 64u;
    constexpr uint32_t kTxBytes = 8192u + kMidTx; /* 16384 (BM=128) or 12288 (BM=64) */

    const uint32_t num_tiles = nd::pdl_ld_u32(&d_num_tiles[0]);
    if (blockIdx.y >= num_tiles) {
        nd::pdl_wait_flags(pdl_flags);
        /* Do NOT fire premature PREEXIT from idle padding CTAs before active Stage-3 tiles finish. */
        return;
    }

    /* Reverse tile order so Stage-2 tail tiles stay L2-hot! */
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;
    uint32_t e, batch, tok_start;
    bool evict_dummy;
    nd::moe_load_tile_meta(&d_tiles[tile_id], e, evict_dummy, batch, tok_start);
    uint32_t prev_ex = 0xffffffffu;
    if (tile_id > 0u) {
        const uint32_t pw = nd::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
        prev_ex = pw & 0x7fffu;
    }
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wm       = warp >> 1; /* 0..1 -> 64 H-rows/warp */
    const uint32_t wn       = warp & 1u; /* 0..1 -> BM/2 toks/warp */
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t g_w_row0 = e * INK2_H + row_base;
    const uint64_t w_pol    = (tid == 0u) ? nd::l2_policy_for_tile(evict_w) : 0ull;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][BM][4];
                alignas(128) uint4 s_w[3][128][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[BM][136];
                alignas(16)  uint32_t      s_toks[BM];
                alignas(16)  float         s_rw[BM];
            } e;
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= ((BM == 128u) ? INK2_MOE_MXFP8_DN_SMEM_BM128 : INK2_MOE_MXFP8_DN_SMEM_BM64),
                  "MXFP8 MoE Down TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nd::mbar_init(&sm.mb[0], 1u);
        nd::mbar_init(&sm.mb[1], 1u);
        nd::mbar_init(&sm.mb[2], 1u);
        nd::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    /* Early-TMA: prefetch static W_down(k=0) onto its own dedicated mb_early barrier while Stage 2
     * finishes its epilogue — zero split expect_tx across ACQBULK! */
    if (tid == 0u) {
        nd::mbar_expect_tx(&sm.mb_early, 8192u);
        if (use_l2_hints != 0u) {
            nd::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW2, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
        } else {
            nd::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW2, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
        }
    }

    nd::pdl_wait_flags(pdl_flags);

    auto issue_tma = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            nd::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k64 << 6);
            nd::tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapMid, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            if (use_l2_hints != 0u) {
                nd::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW2, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
            } else {
                nd::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW2, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
            }
        }
    };
    if (tid == 0u) {
        nd::mbar_expect_tx(&sm.mb[0], kMidTx);
        nd::tma_load_2d(&sm.u.p.s_x[0][0][0], &tmapMid, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
    }
    issue_tma(1u, 1u);

    float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < kWarpIn; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t warp_tok0     = wn * (BM >> 1);
    const bool     wn_active     = (warp_tok0 < batch);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint32_t* w_sc_u32     = reinterpret_cast<const uint32_t*>(d_w2_scale) + static_cast<size_t>(e) * INK2_H * N_K128;

    auto load_scales = [&](uint32_t k128, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                           uint32_t& b0, uint32_t& b1) __attribute__((always_inline)) {
        a0 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 +  0u) * N_K128 + k128]) : 0u;
        a1 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 16u) * N_K128 + k128]) : 0u;
        a2 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 32u) * N_K128 + k128]) : 0u;
        a3 = vt ? ld_nc_u32(&w_sc_u32[static_cast<size_t>(r0 + 48u) * N_K128 + k128]) : 0u;
        b0 = (t0_loc < batch) ? nd::pdl_ld_u32(&mid_sf_rm[static_cast<size_t>(tok_start + t0_loc) * N_K128 + k128]) : 0u;
        if constexpr (BM == 128u) {
            b1 = (t1_loc < batch) ? nd::pdl_ld_u32(&mid_sf_rm[static_cast<size_t>(tok_start + t1_loc) * N_K128 + k128]) : 0u;
        } else {
            b1 = 0u;
        }
    };

    uint32_t sfa0, sfa1, sfa2, sfa3, sfb0, sfb1;
    load_scales(0u, sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k64 = 0u; k64 < N_K64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k64 + 2u < N_K64) issue_tma(st2, k64 + 2u);
        if (k64 == 0u) nd::mbar_wait(&sm.mb_early, 0u);
        nd::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            moe_mxfp8_compute_k64_128t<BM, 0u, 1u>(
                d0, d1, d2, d3, sm.u.p.s_w[st], sm.u.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();

        if (k64 + 3u < N_K64) issue_tma(st, k64 + 3u);
        nd::mbar_wait(&sm.mb[st1], (ph_mask >> st1) & 1u);
        ph_mask ^= (1u << st1);

        uint32_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u, nb0 = 0u, nb1 = 0u;
        if (k64 + 2u < N_K64) {
            load_scales((k64 + 2u) >> 1, n0, n1, n2, n3, nb0, nb1);
        }
        if (wn_active) {
            moe_mxfp8_compute_k64_128t<BM, 2u, 3u>(
                d0, d1, d2, d3, sm.u.p.s_w[st1], sm.u.p.s_x[st1],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();
        sfa0 = n0; sfa1 = n1; sfa2 = n2; sfa3 = n3; sfb0 = nb0; sfb1 = nb1;
        st = st2;
    }

    nd::pdl_signal_flags(pdl_flags);

    if (tid < BM) {
        if (tid < batch) {
            sm.u.e.s_toks[tid] = nd::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]));
            sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[tok_start + tid]);
        } else {
            sm.u.e.s_toks[tid] = 0u;
            sm.u.e.s_rw[tid]   = 0.0f;
        }
    }
    __syncthreads();

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const float sa = sm.u.e.s_rw[ta];
                    sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                    sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                }
                if (tb < batch) {
                    const float sb = sm.u.e.s_rw[tb];
                    sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                    sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                }
            }
        }
    }
    __syncthreads();

    /* Vectorized 128-bit FP32 scatter-add into acc_f32[tok, row_base..row_base+127]. */
    for (uint32_t tok = warp; tok < batch; tok += 4u) {
        float* dst = acc_f32 + static_cast<size_t>(sm.u.e.s_toks[tok]) * INK2_H + row_base;
        const uint32_t c0 = lane * 4u;
        const uint2 v = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
        nd::red_add_f32x4(dst + c0,
                          bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                          bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
    }

    /* NOTE: Do NOT issue l2_discard_128b on mid_e4m3 here — partial expert tiles (batch < BM)
     * issue BM-row 2D TMA box loads [tok_start, tok_start + BM) that cross into subsequent tile rows,
     * racing with concurrent discard.global.L2 from reverse-ordered CTAs. */
#else
    (void)tmapW2; (void)tmapMid; (void)d_w2_scale; (void)mid_sf_rm;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w;
    (void)acc_f32; (void)mid_disc; (void)pdl_flags; (void)use_l2_hints;
#endif
}

} /* anonymous namespace */

static bool dispatch_moe_mxfp8_omma_tma(
    const __nv_bfloat16* d_x,
    const int32_t* d_top_idx,
    const float* d_top_w,
    const uint8_t* d_w13,
    const uint8_t* d_w13_scale,
    const uint8_t* d_w2,
    const uint8_t* d_w2_scale,
    __nv_bfloat16* d_out,
    uint32_t M,
    cudaStream_t stream)
{
    namespace np = sparkles::sm121::nvfp4_prefill;
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;

    if (!d_x || !d_top_idx || !d_top_w || !d_w13 || !d_w13_scale || !d_w2 || !d_w2_scale || !d_out) {
        return false;
    }

    const uint32_t P      = M * INK2_TOP_K;
    const uint32_t use_bm = (P >= INK2_N_EXP * 80u) ? 128u : 64u;
    const uint32_t max_tiles = (P < (INK2_N_EXP + (P / use_bm) + 1u))
                                   ? P : (INK2_N_EXP + (P / use_bm) + 1u);

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~static_cast<size_t>(255u); };
    size_t off = 0u;
    const size_t off_num_tiles  = off; off += align256(4u * sizeof(uint32_t));
    const size_t off_tiles      = off; off += align256(static_cast<size_t>(max_tiles) * sizeof(np::MoeTileMeta));
    const size_t off_sorted_tok = off; off += align256(static_cast<size_t>(P) * sizeof(int32_t));
    const size_t off_sorted_w   = off; off += align256(static_cast<size_t>(P) * sizeof(float));
    const size_t off_x_e4m3     = off; off += align256(static_cast<size_t>(M) * INK2_H);
    const size_t off_x_sf_rm    = off; off += align256(static_cast<size_t>(M) * (INK2_H >> 7) * sizeof(uint32_t));
    const size_t off_mid_e4m3   = off; off += align256(static_cast<size_t>(P) * INK2_I);
    const size_t off_mid_sf_rm  = off; off += align256(static_cast<size_t>(P) * (INK2_I >> 7) * sizeof(uint32_t));
    const size_t off_acc_f32    = off; off += align256(static_cast<size_t>(M) * INK2_H * sizeof(float));
    if (off > g_moe_scratch.sorted_out_bytes || g_moe_scratch.d_sorted_out == nullptr) {
        return false;
    }

    uint8_t*         base         = reinterpret_cast<uint8_t*>(g_moe_scratch.d_sorted_out);
    uint32_t*        d_num_tiles  = reinterpret_cast<uint32_t*>(base + off_num_tiles);
    np::MoeTileMeta* d_tiles      = reinterpret_cast<np::MoeTileMeta*>(base + off_tiles);
    int32_t*         d_sorted_tok = reinterpret_cast<int32_t*>(base + off_sorted_tok);
    float*           d_sorted_w   = reinterpret_cast<float*>(base + off_sorted_w);
    uint8_t*         d_x_e4m3     = base + off_x_e4m3;
    uint32_t*        d_x_sf_rm    = reinterpret_cast<uint32_t*>(base + off_x_sf_rm);
    uint8_t*         d_mid_e4m3   = base + off_mid_e4m3;
    uint32_t*        d_mid_sf_rm  = reinterpret_cast<uint32_t*>(base + off_mid_sf_rm);
    float*           d_acc_f32    = reinterpret_cast<float*>(base + off_acc_f32);

    auto& tma = nd::TmaRuntime::instance();
    CUtensorMap tmW13, tmW2, tmMid;
    if (!tma.encode_2d_u8_64xB(tmW13, d_w13, INK2_N_EXP * INK2_W13_ROWS, INK2_H, 128u, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !tma.encode_2d_u8_64xB(tmW2,  d_w2,  INK2_N_EXP * INK2_H,        INK2_I, 128u, CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
        !tma.encode_2d_u8_64xB(tmMid, d_mid_e4m3, P, INK2_I, use_bm, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return false;
    }

    const bool     use_pdl      = np::pdl_env_enabled();
    const bool     use_disc     = np::l2_discard_env_enabled();
    const uint32_t use_hints    = np::h1_hints_env_enabled() ? 1u : 0u;
    const uint32_t x_disc_lines = (use_disc && M >= 512u) ? static_cast<uint32_t>((static_cast<size_t>(M) * INK2_H) >> 7) : 0u;
    const uint8_t* mid_disc     = nullptr;
    const bool     acc_disc     = use_disc && (M >= 512u);

    /* Stage 0 + Stage 1: Tile builder & scatter runs concurrently with BF16->MXFP8 quant + acc zeroing! */
    if (use_bm == 128u) {
        nd::k_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
            d_top_idx, d_top_w, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            P, INK2_TOP_K, INK2_N_EXP, use_pdl ? 2u : 0u);
    } else {
        nd::k_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
            d_top_idx, d_top_w, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            P, INK2_TOP_K, INK2_N_EXP, use_pdl ? 2u : 0u);
    }

    const dim3 qgrid(INK2_H >> 7, (M + 31u) >> 5);
    if (pdl_launch(k_moe_mxfp8_quant_x_zero_acc, qgrid, 256u, 0, stream, use_pdl,
                   d_x, d_x_e4m3, d_x_sf_rm, d_acc_f32, M, use_pdl ? 3u : 0u) != cudaSuccess) {
        return false;
    }

    /* Stage 2 & Stage 3: Gate+Up TMA MXFP8 -> Down TMA MXFP8 */
    constexpr uint32_t GU_GRID_X = INK2_W13_ROWS / 128u; /* 18 */
    constexpr uint32_t DN_GRID_X = INK2_H / 128u;        /* 18 */
    if (use_bm == 128u) {
        constexpr auto k_gu = k_moe_mxfp8_gate_up_tma<128u>;
        constexpr auto k_dn = k_moe_mxfp8_down_tma<128u>;
        if (!nd::ensure_kernel_smem<k_gu>(INK2_MOE_MXFP8_GU_SMEM_BM128) ||
            !nd::ensure_kernel_smem<k_dn>(INK2_MOE_MXFP8_DN_SMEM_BM128)) {
            return false;
        }
        if (pdl_launch(k_gu, dim3(GU_GRID_X, max_tiles), 128u, INK2_MOE_MXFP8_GU_SMEM_BM128, stream, use_pdl,
                       tmW13, d_w13_scale, d_x_e4m3, d_x_sf_rm, d_tiles, d_num_tiles, d_sorted_tok,
                       d_mid_e4m3, d_mid_sf_rm, x_disc_lines, use_pdl ? 3u : 0u, use_hints) != cudaSuccess) {
            return false;
        }
        if (pdl_launch(k_dn, dim3(DN_GRID_X, max_tiles), 128u, INK2_MOE_MXFP8_DN_SMEM_BM128, stream, use_pdl,
                       tmW2, tmMid, d_w2_scale, d_mid_sf_rm, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                       d_acc_f32, mid_disc, use_pdl ? 3u : 0u, use_hints) != cudaSuccess) {
            return false;
        }
    } else {
        constexpr auto k_gu = k_moe_mxfp8_gate_up_tma<64u>;
        constexpr auto k_dn = k_moe_mxfp8_down_tma<64u>;
        if (!nd::ensure_kernel_smem<k_gu>(INK2_MOE_MXFP8_GU_SMEM_BM64) ||
            !nd::ensure_kernel_smem<k_dn>(INK2_MOE_MXFP8_DN_SMEM_BM64)) {
            return false;
        }
        if (pdl_launch(k_gu, dim3(GU_GRID_X, max_tiles), 128u, INK2_MOE_MXFP8_GU_SMEM_BM64, stream, use_pdl,
                       tmW13, d_w13_scale, d_x_e4m3, d_x_sf_rm, d_tiles, d_num_tiles, d_sorted_tok,
                       d_mid_e4m3, d_mid_sf_rm, x_disc_lines, use_pdl ? 3u : 0u, use_hints) != cudaSuccess) {
            return false;
        }
        if (pdl_launch(k_dn, dim3(DN_GRID_X, max_tiles), 128u, INK2_MOE_MXFP8_DN_SMEM_BM64, stream, use_pdl,
                       tmW2, tmMid, d_w2_scale, d_mid_sf_rm, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                       d_acc_f32, mid_disc, use_pdl ? 3u : 0u, use_hints) != cudaSuccess) {
            return false;
        }
    }

    /* Stage 4: Vectorized acc_f32 -> BF16 d_out + L2 discard of acc_f32 */
    const uint64_t total_elems = static_cast<uint64_t>(M) * INK2_H;
    const uint32_t cast_grid   = static_cast<uint32_t>(((total_elems >> 2) + 255ull) >> 8);
    return pdl_launch(nd::k_moe_f32_to_bf16_vec<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                      d_acc_f32, d_out, total_elems, acc_disc, use_pdl ? 1u : 0u) == cudaSuccess;
}

void launch_moe_mxfp8(const __nv_bfloat16* d_x,
                      const int32_t* d_top_idx,
                      const float* d_top_w,
                      const uint8_t* d_w13,
                      const uint8_t* d_w13_scale,
                      const uint8_t* d_w2,
                      const uint8_t* d_w2_scale,
                      __nv_bfloat16* d_act_buf,
                      __nv_bfloat16* d_out,
                      uint32_t M,
                      cudaStream_t stream) {
    if (M == 0u) return;
    if (M >= 2u && g_moe_scratch.ensure_prefill(M, stream)) {
        if (M >= 128u && ink2_prefill_mxfp8_moe_want_omma() &&
            dispatch_moe_mxfp8_omma_tma(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                        d_w2, d_w2_scale, d_out, M, stream)) {
            return;
        }
        if (M <= 8u) {
            dispatch_moe_mxfp8_hybrid<8u, 8u, true>(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                                    d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else if (M <= 16u) {
            dispatch_moe_mxfp8_hybrid_prefill<128u, 16u, 4u, 1u, 8u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else if (M <= 40u) {
            dispatch_moe_mxfp8_hybrid_prefill<128u, 32u, 4u, 2u, 8u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else if (M <= 96u) {
            dispatch_moe_mxfp8_hybrid_prefill<64u, 96u, 2u, 3u, 8u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else if (M <= 160u) {
            dispatch_moe_mxfp8_hybrid_prefill<128u, 32u, 4u, 2u, 8u>(
                d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        } else {
            dispatch_moe_mxfp8_prefill(d_x, d_top_idx, d_top_w, d_w13, d_w13_scale,
                                       d_w2, d_w2_scale, d_act_buf, d_out, M, stream);
        }
        return;
    }
    dim3 g1((INK2_I + 3u) / 4u, M * INK2_TOP_K);
    k_moe_mxfp8_w13<<<g1, 128, 0, stream>>>(d_x, d_top_idx, d_w13, d_w13_scale, d_act_buf, M);
    dim3 g2((INK2_H + 7u) / 8u, M);
    k_moe_mxfp8_w2<<<g2, 128, 0, stream>>>(d_act_buf, d_top_idx, d_top_w, d_w2, d_w2_scale, d_out, M);
}

} /* namespace ink2 */
} /* namespace sparkles */
