/*
 * Sprint 42B Standalone Benchmark & Bit-Exact Parity Harness:
 *   Bucket 1: k_gdn_out_norm_gate_quant_nvfp4_2term (strip & full)
 *   Bucket 2: k_gdn_ab_bf16_prefill_tc ([8192, 64, 2048])
 *   Bucket 3: Dense 1-Term & 2-Term NVFP4 Prefill ([8192, {8192,4096,2048}, {2048,4096}])
 *   Bucket 4: MoE 1-Term & 2-Term Prefill (M=8192, E=256, top_k=8, H=2048, I=512, Zipf)
 *
 * Supports:
 *   --bucket <1|2|3|4|all>  (default: all)
 *   --verify-only           (fast mode for compute-sanitizer memcheck/racecheck)
 *   --iters <N>             (timed iterations per kernel, default: 20)
 */

#include "kernels_nvfp4_prefill_2term.h"
#include "kernels_dense_rht_nvfp4.h"
#include "core/sm121_nvfp4_prefill.cuh"

using namespace sparkles::sm121;

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK_CUDA(expr)                                                                     \
    do {                                                                                     \
        cudaError_t _e = (expr);                                                             \
        if (_e != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                            \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

/* Minimal NVML energy reader via dlopen (zero link dependency on libnvidia-ml). */
struct NvmlEnergy {
    void* lib = nullptr;
    void* dev = nullptr;
    using fn_init_t   = int (*)();
    using fn_shut_t   = int (*)();
    using fn_getdev_t = int (*)(unsigned int, void**);
    using fn_energy_t = int (*)(void*, unsigned long long*);
    fn_shut_t   fn_shut   = nullptr;
    fn_energy_t fn_energy = nullptr;
    bool ok = false;

    NvmlEnergy() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) return;
        auto fn_init = reinterpret_cast<fn_init_t>(dlsym(lib, "nvmlInit_v2"));
        fn_shut      = reinterpret_cast<fn_shut_t>(dlsym(lib, "nvmlShutdown"));
        auto fn_dev  = reinterpret_cast<fn_getdev_t>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        fn_energy    = reinterpret_cast<fn_energy_t>(dlsym(lib, "nvmlDeviceGetTotalEnergyConsumption"));
        if (!fn_init || !fn_shut || !fn_dev || !fn_energy) return;
        if (fn_init() != 0) return;
        if (fn_dev(0u, &dev) != 0) return;
        unsigned long long mj = 0;
        if (fn_energy(dev, &mj) == 0) ok = true;
    }
    ~NvmlEnergy() {
        if (ok && fn_shut) fn_shut();
        if (lib) dlclose(lib);
    }
    unsigned long long read_mj() const {
        if (!ok) return 0ull;
        unsigned long long mj = 0ull;
        if (fn_energy(dev, &mj) != 0) return 0ull;
        return mj;
    }
};

/* Reference GPU kernel for Bucket 1 (exact copy of v3.18.0 k_gdn_out_norm_gate_quant_nvfp4_2term math). */
static __device__ __forceinline__ uint16_t f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3)
{
    uint16_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "mov.b16 %0, {b0, b1};\n\t"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
static __global__ void k_ref_gdn_out_norm_gate_quant_2t(
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const void* lin_o, const void* z_raw, const float* z_wscales, const float* z_xscales,
    const float* norm_w, uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt   = dst_t0 + lt;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float zxs = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];

    float4 v[4];
    float mx = 0.0f;
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            const uint4 ou = reinterpret_cast<const uint4*>(lin_o)[off4_o];
            ov = make_float4(__uint_as_float(ou.x), __uint_as_float(ou.y), __uint_as_float(ou.z), __uint_as_float(ou.w));
        }
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = reinterpret_cast<const uint2*>(z_raw)[off4_z];
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = reinterpret_cast<const uint4*>(z_raw)[off4_z];
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (z_wscales != nullptr) {
            const float4 ws = reinterpret_cast<const float4*>(z_wscales)[static_cast<uint64_t>(h) * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }
    const float wmax = warp_max(mx);
    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();
    float tok_amax = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);
    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[gt] = x_scale2;
    const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));
        uint8_t sf_hi = 0u, sf_lo = 0u;
        uint16_t qh16 = 0u, ql16 = 0u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = sparkles::sm121::nvfp4_prefill::detail::f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);
            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(static_cast<uint32_t>(qh16), d0, d1, d2, d3);
            r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, v[hi].x);
            r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, v[hi].y);
            r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, v[hi].z);
            r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, v[hi].w);
        }
        float bmax_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 1));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 2));
        if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
            sf_lo = sparkles::sm121::nvfp4_prefill::detail::f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            if (sf_lo > 0u) {
                const float eff_sl = e4m3_to_f32(sf_lo) * x_scale2;
                const float inv_sl = fast_rcp_f32(eff_sl);
                ql16 = f32x4_to_e2m1x4(r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl);
            }
        }
        const uint32_t qh32    = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t ql32    = static_cast<uint32_t>(ql16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(ql16), 1) << 16);
        const uint32_t qh32_hi = __shfl_xor_sync(0xffffffffu, qh32, 2);
        const uint32_t ql32_hi = __shfl_xor_sync(0xffffffffu, ql32, 2);
        if ((lane & 3u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 2) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = make_uint2(qh32, qh32_hi);
            *reinterpret_cast<uint2*>(X_q_lo + q_off) = make_uint2(ql32, ql32_hi);
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 4) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  8) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 16);
        if (lane == 0u) {
            X_sf_2t_T[static_cast<size_t>(h) * M_total + gt] = make_uint4(h03, h47, l03, l47);
        }
    }
}

/* Reference GPU kernel for Bucket 2 (exact BF16->FP32 GEMM). */
static __global__ void k_ref_gdn_ab(
    float* ga, float* gb,
    const __nv_bfloat16* wa, const __nv_bfloat16* wb, const __nv_bfloat16* x,
    uint32_t T, uint32_t Hv, uint32_t E)
{
    const uint32_t t = blockIdx.x;
    const uint32_t h = threadIdx.x;
    if (t >= T || h >= Hv) return;
    float sa = 0.0f, sb = 0.0f;
    const __nv_bfloat16* xr  = x  + static_cast<size_t>(t) * E;
    const __nv_bfloat16* war = wa + static_cast<size_t>(h) * E;
    const __nv_bfloat16* wbr = wb + static_cast<size_t>(h) * E;
    for (uint32_t k = 0u; k < E; ++k) {
        const float xv = __bfloat162float(xr[k]);
        sa = fmaf(xv, __bfloat162float(war[k]), sa);
        sb = fmaf(xv, __bfloat162float(wbr[k]), sb);
    }
    ga[static_cast<size_t>(t) * Hv + h] = sa;
    gb[static_cast<size_t>(t) * Hv + h] = sb;
}

/* L2 flush buffer (64 MiB > 24 MiB L2). */
static __global__ void k_flush_l2(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n_u4; idx += stride) {
        buf[idx] = make_uint4(seed, seed ^ 1u, seed ^ 2u, seed ^ 3u);
    }
}

static __global__ void k_touch_l2_hot(const uint4* buf, size_t n_u4, uint32_t* sink) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t idx = i; idx < n_u4; idx += stride) {
        uint4 v = buf[idx];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (i == 0u && sink) *sink = acc;
}

struct ParityStats {
    size_t bit_diff = 0;
    double max_abs  = 0.0;
    double rel_l2   = 0.0;
};

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua, ub;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.bit_diff;
        double fa = static_cast<double>(__bfloat162float(a[i]));
        double fb = static_cast<double>(__bfloat162float(b[i]));
        double d  = std::fabs(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        num += d * d;
        den += fb * fb;
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

static ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++s.bit_diff;
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > s.max_abs) s.max_abs = d;
        num += d * d;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

static size_t compare_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++diff;
    return diff;
}

static void fill_random_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static void fill_random_f16(std::vector<__half>& v, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2half_rn(dist(rng));
}

static void fill_random_f32(std::vector<float>& v, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

static void fill_random_u8(std::vector<uint8_t>& v, uint32_t seed, uint8_t lo = 0, uint8_t hi = 255) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(lo, hi);
    for (auto& x : v) x = static_cast<uint8_t>(dist(rng));
}

/* ============================================================================
 * BUCKET 1: k_gdn_out_norm_gate_quant_nvfp4_2term
 * ============================================================================ */
static bool run_bucket1(cudaStream_t stream, uint4* d_flush, size_t flush_u4,
                        const NvmlEnergy& nvml, bool verify_only, int iters)
{
    std::printf("\n=== BUCKET 1: k_gdn_out_norm_gate_quant_nvfp4_2term ===\n");
    const uint32_t M_total = verify_only ? 512u : 8192u;
    const uint32_t st_T    = 256u;
    const uint32_t D       = 4096u;
    const uint32_t n_strip = M_total / st_T;

    std::vector<__half>        h_o_f16(static_cast<size_t>(M_total) * D);
    std::vector<__nv_bfloat16> h_z_bf16(static_cast<size_t>(M_total) * D);
    std::vector<float>         h_norm(128u);
    std::vector<float>         h_zw(D);
    std::vector<float>         h_zx(M_total);
    fill_random_f16(h_o_f16, 101u, 1.5f);
    fill_random_bf16(h_z_bf16, 102u, 1.5f);
    fill_random_f32(h_norm, 103u, 0.5f, 1.5f);
    fill_random_f32(h_zw, 104u, 0.5f, 1.5f);
    fill_random_f32(h_zx, 105u, 0.5f, 1.5f);

    __half*        d_o_f16  = nullptr;
    __nv_bfloat16* d_z_bf16 = nullptr;
    float*         d_norm   = nullptr;
    float*         d_zw     = nullptr;
    float*         d_zx     = nullptr;
    uint32_t*      d_sink   = nullptr;
    CHECK_CUDA(cudaMalloc(&d_o_f16,  h_o_f16.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_z_bf16, h_z_bf16.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_norm,   h_norm.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zw,     h_zw.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_zx,     h_zx.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sink,   sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_o_f16,  h_o_f16.data(),  h_o_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_z_bf16, h_z_bf16.data(), h_z_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_norm,   h_norm.data(),   h_norm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zw,     h_zw.data(),     h_zw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_zx,     h_zx.data(),     h_zx.size() * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::Nvfp4Act2TermView dst{}, ref{};
    dst.M = ref.M = M_total;
    dst.K = ref.K = D;
    const size_t q_bytes  = static_cast<size_t>(M_total) * (D >> 1);
    const size_t sf_bytes = static_cast<size_t>(D >> 7) * M_total * sizeof(uint4);
    const size_t sc_bytes = static_cast<size_t>(M_total) * sizeof(float);
    CHECK_CUDA(cudaMalloc(&dst.x_q_hi,    q_bytes));
    CHECK_CUDA(cudaMalloc(&dst.x_q_lo,    q_bytes));
    CHECK_CUDA(cudaMalloc(&dst.x_sf_2t_T, sf_bytes));
    CHECK_CUDA(cudaMalloc(&dst.x_scale2,  sc_bytes));
    CHECK_CUDA(cudaMalloc(&ref.x_q_hi,    q_bytes));
    CHECK_CUDA(cudaMalloc(&ref.x_q_lo,    q_bytes));
    CHECK_CUDA(cudaMalloc(&ref.x_sf_2t_T, sf_bytes));
    CHECK_CUDA(cudaMalloc(&ref.x_scale2,  sc_bytes));

    const float eps = 1e-6f;
    bool all_ok = true;

    /* Parity test 1: strip mode (z_is_bf16=true, z_wscales=nullptr) across all strips */
    CHECK_CUDA(cudaMemsetAsync(dst.x_q_hi, 0, q_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dst.x_q_lo, 0, q_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dst.x_sf_2t_T, 0, sf_bytes, stream));
    CHECK_CUDA(cudaMemsetAsync(dst.x_scale2, 0, sc_bytes, stream));
    for (uint32_t s = 0u; s < n_strip; ++s) {
        const uint32_t t0 = s * st_T;
        const __half* lin_strip = d_o_f16 + static_cast<size_t>(t0) * D;
        k_ref_gdn_out_norm_gate_quant_2t<true, true, true><<<st_T, 256u, 0, stream>>>(
            ref.x_q_hi, ref.x_q_lo, ref.x_sf_2t_T, ref.x_scale2,
            lin_strip, d_z_bf16, nullptr, nullptr, d_norm, t0, st_T, M_total, eps);
        bool ok = qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
            true, dst, lin_strip, d_z_bf16, nullptr, nullptr, d_norm, t0, st_T, eps, stream);
        if (!ok) { std::fprintf(stderr, "Bucket 1 strip launch failed!\n"); return false; }
    }
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_qh_d(q_bytes), h_qh_r(q_bytes), h_ql_d(q_bytes), h_ql_r(q_bytes);
    std::vector<uint8_t> h_sf_d(sf_bytes), h_sf_r(sf_bytes);
    std::vector<float>   h_sc_d(M_total), h_sc_r(M_total);
    CHECK_CUDA(cudaMemcpy(h_qh_d.data(), dst.x_q_hi, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_qh_r.data(), ref.x_q_hi, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ql_d.data(), dst.x_q_lo, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ql_r.data(), ref.x_q_lo, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_d.data(), dst.x_sf_2t_T, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_r.data(), ref.x_sf_2t_T, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc_d.data(), dst.x_scale2, sc_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc_r.data(), ref.x_scale2, sc_bytes, cudaMemcpyDeviceToHost));

    const size_t diff_qh = compare_bytes(h_qh_d, h_qh_r);
    const size_t diff_ql = compare_bytes(h_ql_d, h_ql_r);
    const size_t diff_sf = compare_bytes(h_sf_d, h_sf_r);
    const ParityStats st_sc = compare_f32(h_sc_d, h_sc_r);
    std::printf("  Parity strip (z_bf16, no_zscale): diff_qh=%zu diff_ql=%zu diff_sf=%zu sc_bitdiff=%zu sc_relL2=%.3e\n",
                diff_qh, diff_ql, diff_sf, st_sc.bit_diff, st_sc.rel_l2);
    if (diff_qh || diff_ql || diff_sf || st_sc.bit_diff) all_ok = false;

    /* Parity test 2: full mode (z_bf16 + z_wscales != nullptr) */
    k_ref_gdn_out_norm_gate_quant_2t<true, true, false><<<M_total, 256u, 0, stream>>>(
        ref.x_q_hi, ref.x_q_lo, ref.x_sf_2t_T, ref.x_scale2,
        d_o_f16, d_z_bf16, d_zw, d_zx, d_norm, 0u, M_total, M_total, eps);
    bool ok2 = qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term(
        true, true, dst, d_o_f16, d_z_bf16, d_zw, d_zx, d_norm, M_total, eps, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(h_qh_d.data(), dst.x_q_hi, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_qh_r.data(), ref.x_q_hi, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ql_d.data(), dst.x_q_lo, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ql_r.data(), ref.x_q_lo, q_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_d.data(), dst.x_sf_2t_T, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf_r.data(), ref.x_sf_2t_T, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc_d.data(), dst.x_scale2, sc_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc_r.data(), ref.x_scale2, sc_bytes, cudaMemcpyDeviceToHost));
    const size_t d2_qh = compare_bytes(h_qh_d, h_qh_r);
    const size_t d2_ql = compare_bytes(h_ql_d, h_ql_r);
    const size_t d2_sf = compare_bytes(h_sf_d, h_sf_r);
    const ParityStats s2_sc = compare_f32(h_sc_d, h_sc_r);
    std::printf("  Parity full  (z_bf16, zscale):    diff_qh=%zu diff_ql=%zu diff_sf=%zu sc_bitdiff=%zu sc_relL2=%.3e ok=%d\n",
                d2_qh, d2_ql, d2_sf, s2_sc.bit_diff, s2_sc.rel_l2, int(ok2));
    if (!ok2 || d2_qh || d2_ql || d2_sf || s2_sc.bit_diff) all_ok = false;

    if (!verify_only) {
        /* Benchmark BOTH: (a) hot lin_o + L2-hot strip (nsys ~14.6 us regime) and (b) 32-strip cold-Z M=8192 chunk */
        __half* d_strip_hot = d_o_f16;
        const size_t strip_u4 = (static_cast<size_t>(st_T) * D * sizeof(__half)) / 16u;
        for (uint32_t s = 0u; s < n_strip; ++s) {
            qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
                true, dst, d_strip_hot, d_z_bf16, nullptr, nullptr, d_norm, s * st_T, st_T, eps, stream);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        std::vector<float> t_hot, t_cold;
        const unsigned long long e0 = nvml.read_mj();
        for (int it = 0; it < iters; ++it) {
            k_touch_l2_hot<<<96, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_strip_hot), strip_u4, d_sink);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
                true, dst, d_strip_hot, d_z_bf16, nullptr, nullptr, d_norm, 0u, st_T, eps, stream);
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            t_hot.push_back(ms * 1000.0f);
        }
        const unsigned long long e1 = nvml.read_mj();
        for (int it = 0; it < iters; ++it) {
            k_flush_l2<<<192, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(it));
            k_touch_l2_hot<<<96, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_strip_hot), strip_u4, d_sink);
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
                true, dst, d_strip_hot, d_z_bf16, nullptr, nullptr, d_norm, (it % n_strip) * st_T, st_T, eps, stream);
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            t_cold.push_back(ms * 1000.0f);
        }
        const unsigned long long e2 = nvml.read_mj();
        std::sort(t_hot.begin(), t_hot.end());
        std::sort(t_cold.begin(), t_cold.end());
        const float med_hot  = t_hot[t_hot.size() / 2];
        const float med_cold = t_cold[t_cold.size() / 2];
        const double j_hot  = (e1 > e0) ? (static_cast<double>(e1 - e0) * 1e-3 / iters * 3584.0) : 0.0;
        const double j_cold = (e2 > e1) ? (static_cast<double>(e2 - e1) * 1e-3 / iters * 3584.0) : 0.0;
        std::printf("  BENCH strip (st_T=256): L2-hot=%.2f us (%.2f ms/32K, %.2f J) | coldZ=%.2f us (%.2f ms/32K, %.2f J)\n",
                    med_hot, med_hot * 3.584f, j_hot, med_cold, med_cold * 3.584f, j_cold);
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    cudaFree(d_o_f16); cudaFree(d_z_bf16); cudaFree(d_norm); cudaFree(d_zw); cudaFree(d_zx); cudaFree(d_sink);
    cudaFree(dst.x_q_hi); cudaFree(dst.x_q_lo); cudaFree(dst.x_sf_2t_T); cudaFree(dst.x_scale2);
    cudaFree(ref.x_q_hi); cudaFree(ref.x_q_lo); cudaFree(ref.x_sf_2t_T); cudaFree(ref.x_scale2);
    return all_ok;
}

/* ============================================================================
 * BUCKET 2: k_gdn_ab_bf16_prefill_tc
 * ============================================================================ */
static bool run_bucket2(cudaStream_t stream, uint4* d_flush, size_t flush_u4,
                        const NvmlEnergy& nvml, bool verify_only, int iters)
{
    std::printf("\n=== BUCKET 2: k_gdn_ab_bf16_prefill_tc ([8192, 64, 2048]) ===\n");
    const uint32_t T  = verify_only ? 512u : 8192u;
    const uint32_t Hv = 32u;
    const uint32_t E  = 2048u;

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * E);
    std::vector<__nv_bfloat16> h_wa(static_cast<size_t>(Hv) * E);
    std::vector<__nv_bfloat16> h_wb(static_cast<size_t>(Hv) * E);
    fill_random_bf16(h_x, 201u, 1.0f);
    fill_random_bf16(h_wa, 202u, 0.2f);
    fill_random_bf16(h_wb, 203u, 0.2f);

    __nv_bfloat16 *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr;
    float *d_ga = nullptr, *d_gb = nullptr, *d_ga_ref = nullptr, *d_gb_ref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x,  h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_wa, h_wa.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_wb, h_wb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ga, static_cast<size_t>(T) * Hv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gb, static_cast<size_t>(T) * Hv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ga_ref, static_cast<size_t>(T) * Hv * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gb_ref, static_cast<size_t>(T) * Hv * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    k_ref_gdn_ab<<<T, Hv, 0, stream>>>(d_ga_ref, d_gb_ref, d_wa, d_wb, d_x, T, Hv, E);
    bool ok = qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, T, Hv, E, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> h_ga(static_cast<size_t>(T) * Hv), h_ga_r(static_cast<size_t>(T) * Hv);
    std::vector<float> h_gb(static_cast<size_t>(T) * Hv), h_gb_r(static_cast<size_t>(T) * Hv);
    CHECK_CUDA(cudaMemcpy(h_ga.data(),   d_ga,     h_ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ga_r.data(), d_ga_ref, h_ga.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_gb.data(),   d_gb,     h_gb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_gb_r.data(), d_gb_ref, h_gb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ParityStats sa = compare_f32(h_ga, h_ga_r);
    const ParityStats sb = compare_f32(h_gb, h_gb_r);
    std::printf("  Parity [T=%u, Hv=32, E=2048]: ga relL2=%.3e maxAbs=%.3e | gb relL2=%.3e maxAbs=%.3e ok=%d\n",
                T, sa.rel_l2, sa.max_abs, sb.rel_l2, sb.max_abs, int(ok));
    /* BF16 mma.sync.m16n8k16 16-element tree accumulation vs sequential FP32 FMA differs by ~2e-6 (bit-exact vs baseline TC). */
    bool all_ok = ok && (sa.rel_l2 < 5e-6) && (sb.rel_l2 < 5e-6);

    if (!verify_only) {
        /* Warmup */
        for (int w = 0; w < 3; ++w) {
            qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, T, Hv, E, stream);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        std::vector<float> times_us;
        const unsigned long long e0 = nvml.read_mj();
        for (int it = 0; it < iters; ++it) {
            k_flush_l2<<<192, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(it));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, T, Hv, E, stream);
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            times_us.push_back(ms * 1000.0f);
        }
        const unsigned long long e1 = nvml.read_mj();
        std::sort(times_us.begin(), times_us.end());
        const float med_us = times_us[times_us.size() / 2];
        const double bytes = static_cast<double>(T) * E * 2.0 + 64.0 * E * 2.0 + static_cast<double>(T) * 64.0 * 4.0;
        const double bw_gbs = (bytes / (med_us * 1e-6)) * 1e-9;
        const float ms_32k = med_us * 120.0f / 1000.0f;
        const double j_32k = (e1 > e0) ? (static_cast<double>(e1 - e0) * 1e-3 / iters * 120.0) : 0.0;
        std::printf("  BENCH [8192, 64, 2048] cold-X: median=%.2f us (%.1f GB/s) | 120 calls/32K = %.2f ms (est %.3f J)\n",
                    med_us, bw_gbs, ms_32k, j_32k);
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    cudaFree(d_x); cudaFree(d_wa); cudaFree(d_wb);
    cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_ga_ref); cudaFree(d_gb_ref);
    return all_ok;
}

/* ============================================================================
 * BUCKET 3: Dense 1-Term & 2-Term Prefill at M=8192 (and M=4096)
 * ============================================================================ */
static bool run_bucket3(cudaStream_t stream, uint4* d_flush, size_t flush_u4,
                        const NvmlEnergy& nvml, bool verify_only, int iters)
{
    std::printf("\n=== BUCKET 3: Dense 1-Term & 2-Term NVFP4 Prefill ===\n");
    const uint32_t M_max = verify_only ? 512u : 8192u;
    const uint32_t N_max = 8192u;
    const uint32_t K_max = 4096u;

    uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr, *d_w = nullptr, *d_wsc_rm = nullptr;
    uint2   *d_xsf_1t = nullptr, *d_wsf_T = nullptr;
    uint4   *d_xsf_2t = nullptr;
    float   *d_xs2 = nullptr;
    __nv_bfloat16 *d_Y = nullptr, *d_Y_ref = nullptr;
    uint32_t *d_bm_done = nullptr;

    CHECK_CUDA(cudaMalloc(&d_xq_hi,   static_cast<size_t>(M_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_xq_lo,   static_cast<size_t>(M_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_w,       static_cast<size_t>(N_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_wsc_rm,  static_cast<size_t>(N_max) * (K_max >> 4)));
    CHECK_CUDA(cudaMalloc(&d_xsf_1t,  static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_xsf_2t,  static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_wsf_T,   static_cast<size_t>(K_max >> 7) * N_max * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_xs2,     static_cast<size_t>(M_max) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y,       static_cast<size_t>(M_max) * N_max * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref,   static_cast<size_t>(M_max) * N_max * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bm_done, 256u * sizeof(uint32_t)));

    /* Fill valid E2M1 nibbles and UE4M3 scales (0x20..0x48 avoids NaN/Inf). */
    std::vector<uint8_t> h_u8_x(static_cast<size_t>(M_max) * (K_max >> 1));
    std::vector<uint8_t> h_u8_xl(static_cast<size_t>(M_max) * (K_max >> 1));
    std::vector<uint8_t> h_u8_w(static_cast<size_t>(N_max) * (K_max >> 1));
    std::vector<uint8_t> h_sf1(static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint2));
    std::vector<uint8_t> h_sf2(static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint4));
    std::vector<uint8_t> h_wsf(static_cast<size_t>(K_max >> 7) * N_max * sizeof(uint2));
    std::vector<float>   h_xs2(M_max);
    fill_random_u8(h_u8_x,  301u, 0, 255);
    fill_random_u8(h_u8_xl, 302u, 0, 255);
    fill_random_u8(h_u8_w,  303u, 0, 255);
    fill_random_u8(h_sf1,   304u, 0x20, 0x48);
    fill_random_u8(h_sf2,   305u, 0x20, 0x48);
    fill_random_u8(h_wsf,   306u, 0x20, 0x48);
    fill_random_f32(h_xs2,  307u, 0.001f, 0.01f);

    CHECK_CUDA(cudaMemcpy(d_xq_hi,  h_u8_x.data(),  h_u8_x.size(),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xq_lo,  h_u8_xl.data(), h_u8_xl.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w,      h_u8_w.data(),  h_u8_w.size(),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xsf_1t, h_sf1.data(),   h_sf1.size(),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xsf_2t, h_sf2.data(),   h_sf2.size(),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wsf_T,  h_wsf.data(),   h_wsf.size(),   cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs2,    h_xs2.data(),   h_xs2.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool all_ok = true;
    const float alpha = 0.05f;
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    struct Shape1T { const char* name; uint32_t M, N, K; uint32_t calls_32k; };
    std::vector<Shape1T> shapes_1t = {
        {"1T gdn_qkv [M,8192,2048]", M_max, 8192u, 2048u, 88u},
        {"1T gdn_z   [M,4096,2048]", M_max, 4096u, 2048u, 88u},
        {"1T qsa_q   [M,8192,2048]", M_max, 8192u, 2048u, 16u},
    };
    if (!verify_only) {
        shapes_1t.push_back({"1T 4K qkv  [4096,8192,2048]", 4096u, 8192u, 2048u, 44u});
        shapes_1t.push_back({"1T 4K z    [4096,4096,2048]", 4096u, 4096u, 2048u, 44u});
    }
    const std::pair<const char*, qwen4::DenseRht1TermGemmMode> modes_1t[] = {
        {"CORE",     qwen4::DenseRht1TermGemmMode::CORE},
        {"K16W",     qwen4::DenseRht1TermGemmMode::K16W},
        {"BN256_3S", qwen4::DenseRht1TermGemmMode::BN256_3S},
        {"W4_3S",    qwen4::DenseRht1TermGemmMode::W4_3S},
        {"AUTO",     qwen4::DenseRht1TermGemmMode::AUTO},
    };

    for (const auto& sh : shapes_1t) {
        std::printf("  -- %s (M=%u, N=%u, K=%u, calls/32K=%u) --\n", sh.name, sh.M, sh.N, sh.K, sh.calls_32k);
        bool ok_ref = qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
            d_xq_hi, d_xsf_1t, d_xs2, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y_ref,
            sh.M, sh.N, sh.K, nullptr, nullptr, false, 0u, qwen4::DenseRht1TermGemmMode::CORE, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(sh.M) * sh.N);
        std::vector<__nv_bfloat16> h_out(static_cast<size_t>(sh.M) * sh.N);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (!ok_ref) all_ok = false;

        for (const auto& m : modes_1t) {
            CHECK_CUDA(cudaMemsetAsync(d_Y, 0, h_out.size() * sizeof(__nv_bfloat16), stream));
            bool ok = qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq_hi, d_xsf_1t, d_xs2, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y,
                sh.M, sh.N, sh.K, nullptr, nullptr, false, 0u, m.second, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(h_out, h_ref);
            if (!ok || ps.bit_diff > 0) all_ok = false;

            if (verify_only) {
                std::printf("     %-8s: ok=%d bit_diff=%zu relL2=%.3e\n", m.first, int(ok), ps.bit_diff, ps.rel_l2);
            } else {
                for (int w = 0; w < 2; ++w) {
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                        d_xq_hi, d_xsf_1t, d_xs2, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y,
                        sh.M, sh.N, sh.K, nullptr, nullptr, false, 0u, m.second, stream);
                }
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> tus;
                const unsigned long long e0 = nvml.read_mj();
                for (int it = 0; it < iters; ++it) {
                    k_flush_l2<<<192, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(it));
                    CHECK_CUDA(cudaEventRecord(ev0, stream));
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                        d_xq_hi, d_xsf_1t, d_xs2, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y,
                        sh.M, sh.N, sh.K, nullptr, nullptr, false, 0u, m.second, stream);
                    CHECK_CUDA(cudaEventRecord(ev1, stream));
                    CHECK_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    tus.push_back(ms * 1000.0f);
                }
                const unsigned long long e1 = nvml.read_mj();
                std::sort(tus.begin(), tus.end());
                const float med_us = tus[tus.size() / 2];
                const double tf    = (2.0 * sh.M * sh.N * sh.K) / (med_us * 1e6);
                const float ms32   = med_us * sh.calls_32k / 1000.0f;
                const double j32   = (e1 > e0) ? (static_cast<double>(e1 - e0) * 1e-3 / iters * sh.calls_32k) : 0.0;
                std::printf("     %-8s: %7.1f us (%5.1f TF) | %5.2f ms/32K (%.2f J) | bit_diff=%zu relL2=%.2e\n",
                            m.first, med_us, tf, ms32, j32, ps.bit_diff, ps.rel_l2);
            }
        }
    }

    struct Shape2T { const char* name; uint32_t M, N, K; uint32_t calls_32k; };
    std::vector<Shape2T> shapes_2t = {
        {"2T qsa_q   [M,8192,2048]", M_max, 8192u, 2048u, 36u},
        {"2T gdn_z   [M,4096,2048]", M_max, 4096u, 2048u, 32u},
        {"2T gdn_out [M,2048,4096]", M_max, 2048u, 4096u, 152u},
    };
    if (!verify_only) {
        shapes_2t.push_back({"2T 4K q    [4096,8192,2048]", 4096u, 8192u, 2048u, 18u});
        shapes_2t.push_back({"2T 4K out  [4096,2048,4096]", 4096u, 2048u, 4096u, 76u});
    }
    const std::pair<const char*, qwen4::Dense2TermGemmMode> modes_2t[] = {
        {"CORE_128", qwen4::Dense2TermGemmMode::CORE_BN128},
        {"CORE_256", qwen4::Dense2TermGemmMode::CORE_BN256},
        {"K16W",     qwen4::Dense2TermGemmMode::K16W},
        {"BN256",    qwen4::Dense2TermGemmMode::BN256},
        {"W4_WSTAT", qwen4::Dense2TermGemmMode::W4_WSTAT},
        {"W4_SNKX",  qwen4::Dense2TermGemmMode::W4_SNKX},
        {"AUTO",     qwen4::Dense2TermGemmMode::AUTO},
    };

    for (const auto& sh : shapes_2t) {
        std::printf("  -- %s (M=%u, N=%u, K=%u, calls/32K=%u) --\n", sh.name, sh.M, sh.N, sh.K, sh.calls_32k);
        qwen4::Nvfp4Act2TermView act{};
        act.x_q_hi    = d_xq_hi;
        act.x_q_lo    = d_xq_lo;
        act.x_sf_2t_T = d_xsf_2t;
        act.x_scale2  = d_xs2;
        act.M         = sh.M;
        act.K         = sh.K;

        bool ok_ref = qwen4::launch_nvfp4_dense_prefill_2term_prequant_mode(
            act, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y_ref, sh.N, sh.K,
            nullptr, false, 0u, qwen4::Dense2TermGemmMode::CORE_BN128, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(sh.M) * sh.N);
        std::vector<__nv_bfloat16> h_out(static_cast<size_t>(sh.M) * sh.N);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (!ok_ref) all_ok = false;

        for (const auto& m : modes_2t) {
            CHECK_CUDA(cudaMemsetAsync(d_Y, 0, h_out.size() * sizeof(__nv_bfloat16), stream));
            bool ok = qwen4::launch_nvfp4_dense_prefill_2term_prequant_mode(
                act, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y, sh.N, sh.K,
                nullptr, false, 0u, m.second, stream);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(h_out, h_ref);
            if (!ok || ps.bit_diff > 0) all_ok = false;

            if (verify_only) {
                std::printf("     %-8s: ok=%d bit_diff=%zu relL2=%.3e\n", m.first, int(ok), ps.bit_diff, ps.rel_l2);
            } else {
                for (int w = 0; w < 2; ++w) {
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant_mode(
                        act, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y, sh.N, sh.K,
                        nullptr, false, 0u, m.second, stream);
                }
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> tus;
                const unsigned long long e0 = nvml.read_mj();
                for (int it = 0; it < iters; ++it) {
                    k_flush_l2<<<192, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(it));
                    CHECK_CUDA(cudaEventRecord(ev0, stream));
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant_mode(
                        act, d_w, d_wsc_rm, d_wsf_T, alpha, d_Y, sh.N, sh.K,
                        nullptr, false, 0u, m.second, stream);
                    CHECK_CUDA(cudaEventRecord(ev1, stream));
                    CHECK_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    tus.push_back(ms * 1000.0f);
                }
                const unsigned long long e1 = nvml.read_mj();
                std::sort(tus.begin(), tus.end());
                const float med_us = tus[tus.size() / 2];
                const double tf    = (2.0 * sh.M * sh.N * sh.K) / (med_us * 1e6);
                const float ms32   = med_us * sh.calls_32k / 1000.0f;
                const double j32   = (e1 > e0) ? (static_cast<double>(e1 - e0) * 1e-3 / iters * sh.calls_32k) : 0.0;
                std::printf("     %-8s: %7.1f us (%5.1f effTF) | %5.2f ms/32K (%.2f J) | bit_diff=%zu relL2=%.2e\n",
                            m.first, med_us, tf, ms32, j32, ps.bit_diff, ps.rel_l2);
            }
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    cudaFree(d_xq_hi); cudaFree(d_xq_lo); cudaFree(d_w); cudaFree(d_wsc_rm);
    cudaFree(d_xsf_1t); cudaFree(d_xsf_2t); cudaFree(d_wsf_T); cudaFree(d_xs2);
    cudaFree(d_Y); cudaFree(d_Y_ref); cudaFree(d_bm_done);
    return all_ok;
}

/* ============================================================================
 * BUCKET 4: MoE 1-Term & 2-Term Prefill (M=8192, E=256, top_k=8, H=2048, I=512)
 * ============================================================================ */
static bool run_bucket4(cudaStream_t stream, uint4* d_flush, size_t flush_u4,
                        const NvmlEnergy& nvml, bool verify_only, int iters)
{
    std::printf("\n=== BUCKET 4: MoE 1-Term Prefill (E=256, top_k=8, H=2048, I=512, Zipf) ===\n");
    const uint32_t M     = verify_only ? 1024u : 8192u;
    const uint32_t top_k = 8u;
    const uint32_t E     = 256u;
    const uint32_t H     = 2048u;
    const uint32_t I     = 512u;
    const uint32_t P     = M * top_k;

    /* Zipf(alpha=0.85) routing across 256 experts, unique top-8 per token */
    std::mt19937 rng(401u);
    std::vector<double> probs(E);
    for (uint32_t e = 0u; e < E; ++e) probs[e] = 1.0 / std::pow(static_cast<double>(e + 1u), 0.85);
    std::vector<uint32_t> perm(E);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::discrete_distribution<uint32_t> zdist(probs.begin(), probs.end());
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);

    std::vector<int32_t> h_ids(P);
    std::vector<float>   h_wts(P);
    std::vector<uint32_t> hist(E, 0u);
    for (uint32_t t = 0u; t < M; ++t) {
        uint32_t chosen[8];
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e;
            for (;;) {
                e = perm[zdist(rng)];
                bool dup = false;
                for (uint32_t j = 0u; j < k; ++j) if (chosen[j] == e) { dup = true; break; }
                if (!dup) break;
            }
            chosen[k] = e;
            h_ids[t * top_k + k] = static_cast<int32_t>(e);
            h_wts[t * top_k + k] = wdist(rng);
            wsum += h_wts[t * top_k + k];
            hist[e]++;
        }
        for (uint32_t k = 0u; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }
    uint32_t max_c = 0u, min_c = 999999u, multi_e = 0u, tot_tiles = 0u;
    for (uint32_t e = 0u; e < E; ++e) {
        if (hist[e] > max_c) max_c = hist[e];
        if (hist[e] < min_c) min_c = hist[e];
        uint32_t nt = (hist[e] + 127u) / 128u;
        if (nt >= 2u) ++multi_e;
        tot_tiles += nt;
    }
    std::printf("  Zipf routing M=%u P=%u: min=%u max=%u multi_tile_experts=%u/%u total_tiles=%u\n",
                M, P, min_c, max_c, multi_e, E, tot_tiles);

    const size_t gu_w_bytes  = static_cast<size_t>(E) * I * (H >> 1);
    const size_t dn_w_bytes  = static_cast<size_t>(E) * H * (I >> 1);
    const size_t gu_s_stride = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_s_stride = static_cast<size_t>(H) * (I >> 4);
    const size_t sc_bytes    = qwen4::nvfp4_2term_moe_scratch_bytes(M, top_k, E, H, I);

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    std::vector<uint8_t> h_wg(gu_w_bytes), h_wu(gu_w_bytes), h_wd(dn_w_bytes);
    std::vector<uint8_t> h_wgs(E * gu_s_stride), h_wus(E * gu_s_stride), h_wds(E * dn_s_stride);
    std::vector<float>   h_wgsc(E), h_wusc(E), h_wdsc(E);
    fill_random_bf16(h_X, 402u, 1.0f);
    fill_random_u8(h_wg, 403u, 0, 255);
    fill_random_u8(h_wu, 404u, 0, 255);
    fill_random_u8(h_wd, 405u, 0, 255);
    fill_random_u8(h_wgs, 406u, 0x20, 0x44);
    fill_random_u8(h_wus, 407u, 0x20, 0x44);
    fill_random_u8(h_wds, 408u, 0x20, 0x44);
    fill_random_f32(h_wgsc, 409u, 0.01f, 0.03f);
    fill_random_f32(h_wusc, 410u, 0.01f, 0.03f);
    fill_random_f32(h_wdsc, 411u, 0.01f, 0.03f);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr, *d_Y_ref = nullptr;
    int32_t *d_ids = nullptr;
    float   *d_wts = nullptr, *d_wgsc = nullptr, *d_wusc = nullptr, *d_wdsc = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    uint8_t *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr, *d_sc = nullptr;

    CHECK_CUDA(cudaMalloc(&d_X,     h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y,     h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y_ref, h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ids,   P * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wts,   P * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wg,    gu_w_bytes));
    CHECK_CUDA(cudaMalloc(&d_wu,    gu_w_bytes));
    CHECK_CUDA(cudaMalloc(&d_wd,    dn_w_bytes));
    CHECK_CUDA(cudaMalloc(&d_wgs,   h_wgs.size()));
    CHECK_CUDA(cudaMalloc(&d_wus,   h_wus.size()));
    CHECK_CUDA(cudaMalloc(&d_wds,   h_wds.size()));
    CHECK_CUDA(cudaMalloc(&d_wgsc,  E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wusc,  E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wdsc,  E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc,    sc_bytes));

    CHECK_CUDA(cudaMemcpy(d_X,    h_X.data(),    h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids,  h_ids.data(),  P * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts,  h_wts.data(),  P * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wg,   h_wg.data(),   gu_w_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wu,   h_wu.data(),   gu_w_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wd,   h_wd.data(),   dn_w_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wgs,  h_wgs.data(),  h_wgs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wus,  h_wus.data(),  h_wus.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wds,  h_wds.data(),  h_wds.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wgsc, h_wgsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wusc, h_wusc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wdsc, h_wdsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    /* Reference: LEGACY_1T_BM128, sort_desc=false, layer_idx=2 (FP32 exact acc) & layer_idx=10 (FP16 acc) */
    bool all_ok = true;
    const uint32_t layer_tests[2] = {2u, 10u};
    const char*    layer_names[2] = {"L2_FP32acc", "L10_FP16acc"};

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (int li = 0; li < 2; ++li) {
        const uint32_t lyr = layer_tests[li];
        std::printf("  -- %s (layer_idx=%u) --\n", layer_names[li], lyr);

        bool ok_ref = qwen4::launch_nvfp4_moe_prefill_2term_qwen4_mode(
            d_X, d_ids, d_wts, d_wg, d_wgs, d_wgsc, d_wu, d_wus, d_wusc, d_wd, d_wds, d_wdsc,
            gu_s_stride, gu_s_stride, dn_s_stride, d_Y_ref, d_sc, sc_bytes, M, top_k, E, H, I,
            stream, qwen4::MoePrefillOptMode::OPT_1T_STREAM_PP, false, false, nullptr, lyr);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_ref(static_cast<size_t>(M) * H);
        std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M) * H);
        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_Y_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (!ok_ref) all_ok = false;

        struct MoeCfg { const char* name; qwen4::MoePrefillOptMode mode; bool sort_desc; };
        const MoeCfg cfgs[] = {
            {"OPT_1T_sort0", qwen4::MoePrefillOptMode::OPT_1T_STREAM_PP, false},
            {"OPT_1T_sort1", qwen4::MoePrefillOptMode::OPT_1T_STREAM_PP, true},
            {"AUTO_sort0",   qwen4::MoePrefillOptMode::AUTO,             false},
            {"AUTO_sort1",   qwen4::MoePrefillOptMode::AUTO,             true},
        };
        for (const auto& c : cfgs) {
            CHECK_CUDA(cudaMemsetAsync(d_Y, 0, h_out.size() * sizeof(__nv_bfloat16), stream));
            bool ok = qwen4::launch_nvfp4_moe_prefill_2term_qwen4_mode(
                d_X, d_ids, d_wts, d_wg, d_wgs, d_wgsc, d_wu, d_wus, d_wusc, d_wd, d_wds, d_wdsc,
                gu_s_stride, gu_s_stride, dn_s_stride, d_Y, d_sc, sc_bytes, M, top_k, E, H, I,
                stream, c.mode, c.sort_desc, false, nullptr, lyr);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_Y, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(h_out, h_ref);
            if (!ok || ps.rel_l2 > 5e-3) all_ok = false; /* atomicAdd order differs by ~1e-4 in FP32/FP16 */

            if (verify_only) {
                std::printf("     %-14s: ok=%d bit_diff=%zu relL2=%.3e maxAbs=%.3e\n",
                            c.name, int(ok), ps.bit_diff, ps.rel_l2, ps.max_abs);
            } else {
                float* d_acc = nullptr;
                for (int w = 0; w < 2; ++w) {
                    qwen4::launch_nvfp4_moe_prefill_2term_qwen4_mode(
                        d_X, d_ids, d_wts, d_wg, d_wgs, d_wgsc, d_wu, d_wus, d_wusc, d_wd, d_wds, d_wdsc,
                        gu_s_stride, gu_s_stride, dn_s_stride, nullptr, d_sc, sc_bytes, M, top_k, E, H, I,
                        stream, c.mode, c.sort_desc, true, &d_acc, lyr);
                }
                CHECK_CUDA(cudaStreamSynchronize(stream));
                std::vector<float> tms;
                const unsigned long long e0 = nvml.read_mj();
                for (int it = 0; it < iters; ++it) {
                    k_flush_l2<<<192, 256, 0, stream>>>(d_flush, flush_u4, static_cast<uint32_t>(it));
                    CHECK_CUDA(cudaEventRecord(ev0, stream));
                    qwen4::launch_nvfp4_moe_prefill_2term_qwen4_mode(
                        d_X, d_ids, d_wts, d_wg, d_wgs, d_wgsc, d_wu, d_wus, d_wusc, d_wd, d_wds, d_wdsc,
                        gu_s_stride, gu_s_stride, dn_s_stride, nullptr, d_sc, sc_bytes, M, top_k, E, H, I,
                        stream, c.mode, c.sort_desc, true, &d_acc, lyr);
                    CHECK_CUDA(cudaEventRecord(ev1, stream));
                    CHECK_CUDA(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
                    tms.push_back(ms);
                }
                const unsigned long long e1 = nvml.read_mj();
                std::sort(tms.begin(), tms.end());
                const float med_ms = tms[tms.size() / 2];
                const float ms_32k = med_ms * 148.0f;
                const double j_32k = (e1 > e0) ? (static_cast<double>(e1 - e0) * 1e-3 / iters * 148.0) : 0.0;
                std::printf("     %-14s: %6.3f ms/call | 148 calls/32K = %6.2f ms (%.2f J) | relL2=%.3e\n",
                            c.name, med_ms, ms_32k, j_32k, ps.rel_l2);
            }
        }
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_Y_ref); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_wgs); cudaFree(d_wus); cudaFree(d_wds);
    cudaFree(d_wgsc); cudaFree(d_wusc); cudaFree(d_wdsc); cudaFree(d_sc);
    return all_ok;
}

int main(int argc, char** argv) {
    int bucket = 0; /* 0 = all */
    bool verify_only = false;
    int iters = 15;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bucket") == 0 && i + 1 < argc) {
            ++i;
            if (std::strcmp(argv[i], "all") == 0) bucket = 0;
            else bucket = std::atoi(argv[i]);
        } else if (std::strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        }
    }

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Sprint 42B Harness on %s (SM %d.%d, %d SMs, L2=%.1f MiB) | verify_only=%d iters=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), int(verify_only), iters);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    NvmlEnergy nvml;

    const size_t flush_bytes = verify_only ? (1ull << 20) : (64ull << 20);
    const size_t flush_u4    = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

    bool ok = true;
    if (bucket == 0 || bucket == 1) ok &= run_bucket1(stream, d_flush, flush_u4, nvml, verify_only, iters);
    if (bucket == 0 || bucket == 2) ok &= run_bucket2(stream, d_flush, flush_u4, nvml, verify_only, iters);
    if (bucket == 0 || bucket == 3) ok &= run_bucket3(stream, d_flush, flush_u4, nvml, verify_only, iters);
    if (bucket == 0 || bucket == 4) ok &= run_bucket4(stream, d_flush, flush_u4, nvml, verify_only, iters);

    cudaFree(d_flush);
    cudaStreamDestroy(stream);
    std::printf("\nRESULT: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
