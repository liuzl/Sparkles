/*
 * Sprint 30D: Clean-Room SM121 TMA + QMMA.16832 FP8 Dense Prefill GEMM
 * Parity & Cold-DRAM Head-to-Head Microbenchmark vs Live cuBLASLt (+ Epilogues)
 * across EVERY Qwen4-35B-A3B Prefill FP8 Shape.
 */

#include "kernels_fp8_prefill_tc.h"
#include "core/sm121_primitives.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));\
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

#define CUBLAS_CHECK(call)                                                                        \
    do {                                                                                          \
        cublasStatus_t _s = (call);                                                               \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                        \
            fprintf(stderr, "cuBLASLt error %s:%d: status=%d\n", __FILE__, __LINE__, (int)_s);    \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

/* Reference post-GEMM epilogues matching qwen4_engine.cu + kernels_prefill_hc.cu */

static __global__ void ref_cublaslt_scale_epilogue_bf16_to_f32(
    float* __restrict__ Y_out,
    const __nv_bfloat16* __restrict__ raw_in,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t M, uint32_t N)
{
    const uint32_t N4 = N >> 2;
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total4 = static_cast<uint64_t>(M) * N4;
    if (idx4 >= total4) return;
    const uint32_t m = static_cast<uint32_t>(idx4 / N4);
    const uint32_t r = static_cast<uint32_t>(idx4 - static_cast<uint64_t>(m) * N4) << 2;
    const uint64_t off = static_cast<uint64_t>(m) * N + r;
    const uint2 b = *reinterpret_cast<const uint2*>(raw_in + off);
    const float4 v = make_float4(
        __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b.x)),
        __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&b.x) + 1)),
        __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b.y)),
        __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&b.y) + 1)));
    const float xs = x_scales[m];
    const float4 ws = *reinterpret_cast<const float4*>(w_scales + r);
    *reinterpret_cast<float4*>(Y_out + off) =
        make_float4(v.x * ws.x * xs, v.y * ws.y * xs, v.z * ws.z * xs, v.w * ws.w * xs);
}

static __global__ void __launch_bounds__(128) ref_hc_down_scale_act_quant_bf16(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ raw_in,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t M, uint32_t Tp, uint32_t N, uint32_t hc)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint8_t* out_row = dst_fp8 + static_cast<uint64_t>(t) * N;
    if (t >= M) {
        for (uint32_t r = tid; r < N; r += 128u) out_row[r] = 0u;
        if (tid == 0u) dst_scales[t] = 1.0f;
        return;
    }
    const float xs = x_scales[t] / static_cast<float>(hc);
    __shared__ float smem[4];
    if (N == 256u) {
        const uint32_t c0 = tid * 2u;
        const float r0 = __bfloat162float(raw_in[static_cast<uint64_t>(t) * 256ull + c0]);
        const float r1 = __bfloat162float(raw_in[static_cast<uint64_t>(t) * 256ull + c0 + 1u]);
        const float v0 = sparkles::sm121::dev_silu(r0 * w_scales[c0] * xs);
        const float v1 = sparkles::sm121::dev_silu(r1 * w_scales[c0 + 1u] * xs);
        float mx = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        uint16_t h0, h1;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h0) : "f"(v0 * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h1) : "f"(v1 * inv_s));
        out_row[c0]      = static_cast<uint8_t>(h0 & 0xFFu);
        out_row[c0 + 1u] = static_cast<uint8_t>(h1 & 0xFFu);
    }
}

static __global__ void __launch_bounds__(256) ref_swiglu_scale_quant_fp8_bf16(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ gate_raw,
    const float* __restrict__ gate_wsc,
    const __nv_bfloat16* __restrict__ up_raw,
    const float* __restrict__ up_wsc,
    const float* __restrict__ x_scales,
    uint32_t M, uint32_t Tp, uint32_t FF)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint8_t* out_row = dst_fp8 + static_cast<uint64_t>(t) * FF;
    if (t >= M) {
        for (uint32_t c = tid; c < FF; c += 256u) out_row[c] = 0u;
        if (tid == 0u) dst_scales[t] = 1.0f;
        return;
    }
    const float xs = x_scales[t];
    __shared__ float smem[8];
    const uint32_t c0 = tid * 2u;
    const uint64_t off = static_cast<uint64_t>(t) * FF + c0;
    const float g0 = __bfloat162float(gate_raw[off])     * gate_wsc[c0]     * xs;
    const float g1 = __bfloat162float(gate_raw[off + 1]) * gate_wsc[c0 + 1] * xs;
    const float u0 = __bfloat162float(up_raw[off])       * up_wsc[c0]       * xs;
    const float u1 = __bfloat162float(up_raw[off + 1])   * up_wsc[c0 + 1]   * xs;
    const float v0 = sparkles::sm121::dev_silu(g0) * u0;
    const float v1 = sparkles::sm121::dev_silu(g1) * u1;
    float mx = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        dst_scales[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    uint16_t h0, h1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h0) : "f"(v0 * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h1) : "f"(v1 * inv_s));
    out_row[c0]     = static_cast<uint8_t>(h0 & 0xFFu);
    out_row[c0 + 1] = static_cast<uint8_t>(h1 & 0xFFu);
}

static __global__ void l2_flush_kernel(uint4* __restrict__ buf, uint64_t n_u4) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        buf[i] = make_uint4(static_cast<uint32_t>(i), static_cast<uint32_t>(i ^ 0xA5A5A5A5u),
                            static_cast<uint32_t>(i + 1u), static_cast<uint32_t>(i + 2u));
    }
}

struct CublasLtFp8Runner {
    cublasLtHandle_t handle = nullptr;
    void*  d_ws = nullptr;
    size_t ws_bytes = 32ull * 1024ull * 1024ull;
    float* d_one = nullptr;

    void init() {
        CUBLAS_CHECK(cublasLtCreate(&handle));
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_one, sizeof(float)));
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice));
    }
    void destroy() {
        if (d_one) cudaFree(d_one);
        if (d_ws) cudaFree(d_ws);
        if (handle) cublasLtDestroy(handle);
    }

    struct Plan {
        cublasLtMatmulDesc_t   desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        bool valid = false;
        void destroy() {
            if (layA) cublasLtMatrixLayoutDestroy(layA);
            if (layB) cublasLtMatrixLayoutDestroy(layB);
            if (layC) cublasLtMatrixLayoutDestroy(layC);
            if (layD) cublasLtMatrixLayoutDestroy(layD);
            if (desc) cublasLtMatmulDescDestroy(desc);
            layA = layB = layC = layD = nullptr;
            desc = nullptr;
            valid = false;
        }
    };

    bool build_plan(Plan& p, uint32_t N, uint32_t Tp, uint32_t K, cudaDataType_t out_type) {
        p.destroy();
        if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        const void* pScale = d_one;
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pScale, sizeof(pScale));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pScale, sizeof(pScale));
        if (cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, Tp, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.layC, out_type, N, Tp, N) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.layD, out_type, N, Tp, N) != CUBLAS_STATUS_SUCCESS) {
            p.destroy();
            return false;
        }
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur[8];
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle, p.desc, p.layA, p.layB, p.layC, p.layD, pref, 8, heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && ret > 0) {
            for (int a = 0; a < ret; ++a) {
                if (heur[a].state == CUBLAS_STATUS_SUCCESS) {
                    p.algo = heur[a].algo;
                    p.valid = true;
                    break;
                }
            }
        }
        if (!p.valid) p.destroy();
        return p.valid;
    }

    void run(const Plan& p, const uint8_t* d_W, const uint8_t* d_X, void* d_out, cudaStream_t stream) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(
            handle, p.desc, &alpha,
            d_W, p.layA, d_X, p.layB,
            &beta, d_out, p.layC, d_out, p.layD,
            &p.algo, d_ws, ws_bytes, stream));
    }
};

static uint8_t host_f32_to_e4m3(float v) {
    __nv_fp8_e4m3 fp8(v);
    return *reinterpret_cast<const uint8_t*>(&fp8);
}

static float host_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 fp8;
    std::memcpy(&fp8, &b, 1);
    return static_cast<float>(fp8);
}

static void fill_deterministic_fp8(std::vector<uint8_t>& buf, uint32_t seed) {
    uint64_t st = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (size_t i = 0; i < buf.size(); ++i) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const float u = static_cast<float>(static_cast<int32_t>((st >> 33) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
        buf[i] = host_f32_to_e4m3(u * 2.5f);
    }
}

static void fill_deterministic_scales(std::vector<float>& buf, uint32_t seed, float base) {
    uint64_t st = seed * 2862933555777941757ull + 3037000493ull;
    for (size_t i = 0; i < buf.size(); ++i) {
        st = st * 2862933555777941757ull + 3037000493ull;
        const float u = static_cast<float>((st >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        buf[i] = base * (0.5f + u);
    }
}

struct ParityStats {
    double max_abs = 0.0;
    double cosine  = 0.0;
    double rel_l2  = 0.0;
};

static ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i];
        const double vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff2 += d * d;
    }
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : 0.0;
    return s;
}

static void bf16_vec_to_f32(const std::vector<__nv_bfloat16>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = __bfloat162float(in[i]);
}

static void fp16_vec_to_f32(const std::vector<__half>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i) out[i] = __half2float(in[i]);
}

static const char* tile_name(qwen4::Fp8TcTileMode m) {
    switch (m) {
        case qwen4::FP8_TC_TILE_AUTO:           return "AUTO";
        case qwen4::FP8_TC_TILE_128x128x64_S3:  return "128x128x64_S3";
        case qwen4::FP8_TC_TILE_128x128x64_W8:  return "128x128x64_W8";
        case qwen4::FP8_TC_TILE_128x128x128_S3: return "128x128x128_S3";
        case qwen4::FP8_TC_TILE_128x256x64_S4:  return "128x256x64_S4";
        case qwen4::FP8_TC_TILE_256x128x64_S4:  return "256x128x64_S4";
        case qwen4::FP8_TC_TILE_64x128x64_S3:   return "64x128x64_S3";
        case qwen4::FP8_TC_TILE_64x128x128_S3:  return "64x128x128_S3";
        case qwen4::FP8_TC_TILE_64x256x64_S2:   return "64x256x64_S2";
        case qwen4::FP8_TC_TILE_32x256x64_S2:   return "32x256x64_S2";
        case qwen4::FP8_TC_TILE_SPLITK_64x128:  return "SplitK_64x128";
        case qwen4::FP8_TC_TILE_SPLITK_32x256:  return "SplitK_32x256";
        default: return "UNKNOWN";
    }
}

struct TileCand {
    qwen4::Fp8TcTileMode mode;
    uint32_t sk;
    const char* lbl;
};

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool sweep_tiles    = true;
    bool verbose_tiles  = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) {
            sanitizer_mode = true;
            sweep_tiles = false;
        } else if (std::strcmp(argv[i], "--no-sweep") == 0) {
            sweep_tiles = false;
        } else if (std::strcmp(argv[i], "--verbose") == 0) {
            verbose_tiles = true;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("===============================================================================\n");
    printf("Sprint 30D Clean-Room SM121 QMMA.16832 FP8 Prefill GEMM Suite (Final)\n");
    printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB) | Mode: %s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0),
           sanitizer_mode ? "SANITIZER" : "PARITY + COLD-DRAM BENCH");
    printf("===============================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    CublasLtFp8Runner lt;
    if (!sanitizer_mode) {
        lt.init();
    }

    constexpr size_t kFlushBytes = 48ull * 1024ull * 1024ull;
    uint4* d_flush = nullptr;
    if (!sanitizer_mode) {
        CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    }
    auto flush_l2 = [&]() {
        if (!d_flush) return;
        const uint64_t n_u4 = kFlushBytes / sizeof(uint4);
        l2_flush_kernel<<<static_cast<uint32_t>((n_u4 + 255ull) / 256ull), 256, 0, stream>>>(d_flush, n_u4);
    };

    /* PART 1: Exhaustive Correctness Parity */
    printf("\n[PART 1] Correctness Parity (vs CPU FP32 exact & live cuBLASLt)\n");

    auto verify_cpu_small = [&](uint32_t M, uint32_t N, uint32_t K,
                                qwen4::Fp8TcOutDtype out_dt,
                                bool use_scales,
                                qwen4::Fp8TcTileMode tile_mode,
                                uint32_t splitk = 0u) -> bool {
        std::vector<uint8_t> hX(static_cast<size_t>(M) * K);
        std::vector<uint8_t> hW(static_cast<size_t>(N) * K);
        std::vector<float> hAs(M), hBs(N);
        fill_deterministic_fp8(hX, 101u + M);
        fill_deterministic_fp8(hW, 202u + N);
        fill_deterministic_scales(hAs, 303u + M, 0.05f);
        fill_deterministic_scales(hBs, 404u + N, 0.04f);

        std::vector<float> ref(static_cast<size_t>(M) * N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            const float sa = use_scales ? hAs[m] : 1.0f;
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += static_cast<double>(host_e4m3_to_f32(hX[static_cast<size_t>(m) * K + k])) *
                           static_cast<double>(host_e4m3_to_f32(hW[static_cast<size_t>(n) * K + k]));
                }
                const float sb = use_scales ? hBs[n] : 1.0f;
                ref[static_cast<size_t>(m) * N + n] = static_cast<float>(acc) * (sa * sb);
            }
        }

        uint8_t *dX = nullptr, *dW = nullptr;
        float *dAs = nullptr, *dBs = nullptr, *dSk = nullptr;
        void* dY = nullptr;
        const size_t elem_b = (out_dt == qwen4::FP8_TC_OUT_FP32) ? 4u : 2u;
        const size_t sk_bytes = qwen4::fp8_prefill_tc_splitk_ws_bytes(M, N, std::max(4u, splitk));
        CUDA_CHECK(cudaMalloc(&dX, hX.size()));
        CUDA_CHECK(cudaMalloc(&dW, hW.size()));
        CUDA_CHECK(cudaMalloc(&dAs, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dBs, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * elem_b));
        CUDA_CHECK(cudaMalloc(&dSk, sk_bytes));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAs, hAs.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBs, hBs.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dY, 0, static_cast<size_t>(M) * N * elem_b));

        const bool ok = qwen4::launch_fp8_prefill_tc(
            dY, out_dt, dX, dW,
            use_scales ? dAs : nullptr, use_scales ? dBs : nullptr,
            M, N, K, stream, 1.0f, dSk, sk_bytes, tile_mode, splitk);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> got(static_cast<size_t>(M) * N);
        if (out_dt == qwen4::FP8_TC_OUT_BF16) {
            std::vector<__nv_bfloat16> hb(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(hb.data(), dY, hb.size() * 2u, cudaMemcpyDeviceToHost));
            bf16_vec_to_f32(hb, got);
        } else if (out_dt == qwen4::FP8_TC_OUT_FP16) {
            std::vector<__half> hh(static_cast<size_t>(M) * N);
            CUDA_CHECK(cudaMemcpy(hh.data(), dY, hh.size() * 2u, cudaMemcpyDeviceToHost));
            fp16_vec_to_f32(hh, got);
        } else {
            CUDA_CHECK(cudaMemcpy(got.data(), dY, got.size() * 4u, cudaMemcpyDeviceToHost));
        }

        const ParityStats st = compare_f32(got, ref);
        const double tol_cos = (out_dt == qwen4::FP8_TC_OUT_BF16) ? 0.99995 : 0.999999;
        const double tol_abs = (out_dt == qwen4::FP8_TC_OUT_FP32) ? 1e-4 : (use_scales ? 1e-2 : 0.5);
        const bool pass = ok && (st.cosine >= tol_cos) && (st.max_abs <= tol_abs);
        printf("  %-14s M=%-4u N=%-4u K=%-4u dt=%-4s sc=%d | max_abs=%.6f rel_l2=%.6f cos=%.7f -> %s\n",
               tile_name(tile_mode), M, N, K,
               (out_dt == qwen4::FP8_TC_OUT_BF16) ? "BF16" : ((out_dt == qwen4::FP8_TC_OUT_FP16) ? "FP16" : "FP32"),
               use_scales ? 1 : 0, st.max_abs, st.rel_l2, st.cosine, pass ? "PASS" : "FAIL");

        cudaFree(dX); cudaFree(dW); cudaFree(dAs); cudaFree(dBs); cudaFree(dY); cudaFree(dSk);
        return pass;
    };

    bool all_pass = true;
    const qwen4::Fp8TcTileMode all_tiles[] = {
        qwen4::FP8_TC_TILE_128x128x64_S3,
        qwen4::FP8_TC_TILE_128x128x64_W8,
        qwen4::FP8_TC_TILE_128x128x128_S3,
        qwen4::FP8_TC_TILE_128x256x64_S4,
        qwen4::FP8_TC_TILE_256x128x64_S4,
        qwen4::FP8_TC_TILE_64x128x64_S3,
        qwen4::FP8_TC_TILE_64x128x128_S3,
        qwen4::FP8_TC_TILE_64x256x64_S2,
        qwen4::FP8_TC_TILE_32x256x64_S2,
        qwen4::FP8_TC_TILE_SPLITK_64x128,
        qwen4::FP8_TC_TILE_SPLITK_32x256,
    };
    for (auto tm : all_tiles) {
        const uint32_t sk = (tm == qwen4::FP8_TC_TILE_SPLITK_64x128 || tm == qwen4::FP8_TC_TILE_SPLITK_32x256) ? 3u : 0u;
        all_pass &= verify_cpu_small(137u, 256u, 384u, qwen4::FP8_TC_OUT_FP32, true, tm, sk);
    }
    all_pass &= verify_cpu_small(1u,   256u, 128u, qwen4::FP8_TC_OUT_BF16, true,  qwen4::FP8_TC_TILE_AUTO);
    all_pass &= verify_cpu_small(17u,  512u, 256u, qwen4::FP8_TC_OUT_FP16, true,  qwen4::FP8_TC_TILE_AUTO);
    all_pass &= verify_cpu_small(63u,  256u, 256u, qwen4::FP8_TC_OUT_FP32, false, qwen4::FP8_TC_TILE_AUTO);
    all_pass &= verify_cpu_small(313u, 512u, 192u, qwen4::FP8_TC_OUT_BF16, true,  qwen4::FP8_TC_TILE_128x128x64_W8);

    /* Verify ALL 6 Fused HC Down modes */
    {
        const uint32_t M = sanitizer_mode ? 137u : 1024u;
        const uint32_t Tp = (M + 15u) & ~15u;
        const uint32_t N = 256u;
        const uint32_t K = sanitizer_mode ? 512u : 8192u;
        const uint32_t hc = 4u;

        std::vector<uint8_t> hX(static_cast<size_t>(Tp) * K, 0u);
        std::vector<uint8_t> hW(static_cast<size_t>(N) * K, 0u);
        std::vector<float> hXs(Tp, 1.0f), hWs(N, 1.0f);
        fill_deterministic_fp8(hX, 777u);
        fill_deterministic_fp8(hW, 888u);
        fill_deterministic_scales(hXs, 999u, 0.02f);
        fill_deterministic_scales(hWs, 1111u, 0.03f);

        uint8_t *dX = nullptr, *dW = nullptr, *dOutRef = nullptr, *dOutTc = nullptr;
        float *dXs = nullptr, *dWs = nullptr, *dScRef = nullptr, *dScTc = nullptr, *dSk = nullptr;
        __nv_bfloat16* dRawBf16 = nullptr;
        const size_t sk_bytes = qwen4::fp8_prefill_tc_splitk_ws_bytes(M, N, 6u);
        CUDA_CHECK(cudaMalloc(&dX, hX.size()));
        CUDA_CHECK(cudaMalloc(&dW, hW.size()));
        CUDA_CHECK(cudaMalloc(&dXs, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dWs, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRawBf16, static_cast<size_t>(Tp) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dOutRef, static_cast<size_t>(Tp) * N));
        CUDA_CHECK(cudaMalloc(&dOutTc, static_cast<size_t>(Tp) * N));
        CUDA_CHECK(cudaMalloc(&dScRef, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dScTc, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dSk, sk_bytes));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dXs, hXs.data(), Tp * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWs, hWs.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<uint8_t> hTcQ(static_cast<size_t>(Tp) * N);
        std::vector<float> hTcS(Tp);
        std::vector<float> dqRef(static_cast<size_t>(M) * N), dqTc(static_cast<size_t>(M) * N);
        CublasLtFp8Runner::Plan pl;
        if (sanitizer_mode) {
            for (uint32_t m = 0u; m < M; ++m) {
                float bmx = 0.0f;
                std::vector<float> row_v(N);
                const float xs = hXs[m] / static_cast<float>(hc);
                for (uint32_t n = 0u; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += static_cast<double>(host_e4m3_to_f32(hX[static_cast<size_t>(m) * K + k])) *
                               static_cast<double>(host_e4m3_to_f32(hW[static_cast<size_t>(n) * K + k]));
                    }
                    const float x = static_cast<float>(acc) * hWs[n] * xs;
                    const float v = x / (1.0f + std::exp(-x));
                    row_v[n] = v;
                    bmx = std::max(bmx, std::fabs(v));
                }
                const float sc = (bmx / 448.0f > 1e-30f) ? (bmx / 448.0f) : 1.0f;
                for (uint32_t n = 0u; n < N; ++n) {
                    dqRef[static_cast<size_t>(m) * N + n] = host_e4m3_to_f32(host_f32_to_e4m3(row_v[n] / sc)) * sc;
                }
            }
        } else {
            if (!lt.build_plan(pl, N, Tp, K, CUDA_R_16BF)) return 1;
            lt.run(pl, dW, dX, dRawBf16, stream);
            ref_hc_down_scale_act_quant_bf16<<<Tp, 128, 0, stream>>>(
                dOutRef, dScRef, dRawBf16, dWs, dXs, M, Tp, N, hc);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hRefQ(static_cast<size_t>(Tp) * N);
            std::vector<float> hRefS(Tp);
            CUDA_CHECK(cudaMemcpy(hRefQ.data(), dOutRef, hRefQ.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hRefS.data(), dScRef, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    dqRef[static_cast<size_t>(m) * N + n] = host_e4m3_to_f32(hRefQ[static_cast<size_t>(m) * N + n]) * hRefS[m];
                }
            }
        }

        const char* hc_names[6] = {"FUSED_16x256", "FUSED_32x256_128", "FUSED_32x256_64", "SK3_32x256_128", "SK3_64x128_S3", "SK3_64x128_W8"};
        for (uint32_t hm = 1u; hm <= 6u; ++hm) {
            CUDA_CHECK(cudaMemset(dOutTc, 0xFF, static_cast<size_t>(Tp) * N));
            const bool ok_hc = qwen4::launch_fp8_hc_down_silu_quant_tc(
                dOutTc, dScTc, dX, dXs, dW, dWs,
                (hm <= 3u) ? nullptr : dSk, (hm <= 3u) ? 0u : sk_bytes,
                M, Tp, N, K, hc, stream, (hm <= 3u) ? 0u : 3u, hm);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(hTcQ.data(), dOutTc, hTcQ.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hTcS.data(), dScTc, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    dqTc[static_cast<size_t>(m) * N + n] = host_e4m3_to_f32(hTcQ[static_cast<size_t>(m) * N + n]) * hTcS[m];
                }
            }
            const ParityStats st = compare_f32(dqTc, dqRef);
            bool pad_ok = true;
            for (uint32_t m = M; m < Tp; ++m) {
                if (hTcS[m] != 1.0f) pad_ok = false;
                for (uint32_t n = 0u; n < N; ++n) {
                    if (hTcQ[static_cast<size_t>(m) * N + n] != 0u) pad_ok = false;
                }
            }
            const bool pass = ok_hc && pad_ok && (st.cosine >= 0.9999);
            printf("  %-16s M=%-4u N=%-4u K=%-4u HC_DOWN_FUSED | max_abs=%.6f rel_l2=%.6f cos=%.7f pad=%d -> %s\n",
                   hc_names[hm - 1u], M, N, K, st.max_abs, st.rel_l2, st.cosine, pad_ok ? 1 : 0, pass ? "PASS" : "FAIL");
            all_pass &= pass;
        }

        pl.destroy();
        cudaFree(dX); cudaFree(dW); cudaFree(dXs); cudaFree(dWs);
        cudaFree(dRawBf16); cudaFree(dOutRef); cudaFree(dOutTc);
        cudaFree(dScRef); cudaFree(dScTc); cudaFree(dSk);
    }

    /* Verify Fused MoE Shared Gate + Up + SwiGLU + FP8 Quantize (BM=16 and BM=32) */
    {
        const uint32_t M = sanitizer_mode ? 137u : 1024u;
        const uint32_t Tp = (M + 15u) & ~15u;
        const uint32_t N = 512u;
        const uint32_t K = sanitizer_mode ? 256u : 2048u;

        std::vector<uint8_t> hX(static_cast<size_t>(Tp) * K, 0u);
        std::vector<uint8_t> hWg(static_cast<size_t>(N) * K, 0u);
        std::vector<uint8_t> hWu(static_cast<size_t>(N) * K, 0u);
        std::vector<float> hXs(Tp, 1.0f), hWgs(N, 1.0f), hWus(N, 1.0f);
        fill_deterministic_fp8(hX, 123u);
        fill_deterministic_fp8(hWg, 234u);
        fill_deterministic_fp8(hWu, 345u);
        fill_deterministic_scales(hXs, 456u, 0.03f);
        fill_deterministic_scales(hWgs, 567u, 0.02f);
        fill_deterministic_scales(hWus, 678u, 0.02f);

        uint8_t *dX = nullptr, *dWg = nullptr, *dWu = nullptr, *dOutRef = nullptr, *dOutTc = nullptr;
        float *dXs = nullptr, *dWgs = nullptr, *dWus = nullptr, *dScRef = nullptr, *dScTc = nullptr;
        __nv_bfloat16 *dRawG = nullptr, *dRawU = nullptr;
        CUDA_CHECK(cudaMalloc(&dX, hX.size()));
        CUDA_CHECK(cudaMalloc(&dWg, hWg.size()));
        CUDA_CHECK(cudaMalloc(&dWu, hWu.size()));
        CUDA_CHECK(cudaMalloc(&dXs, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dWgs, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dWus, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRawG, static_cast<size_t>(Tp) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dRawU, static_cast<size_t>(Tp) * N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&dOutRef, static_cast<size_t>(Tp) * N));
        CUDA_CHECK(cudaMalloc(&dOutTc, static_cast<size_t>(Tp) * N));
        CUDA_CHECK(cudaMalloc(&dScRef, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dScTc, Tp * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWg, hWg.data(), hWg.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWu, hWu.data(), hWu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dXs, hXs.data(), Tp * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWgs, hWgs.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWus, hWus.data(), N * sizeof(float), cudaMemcpyHostToDevice));

        /* Use FP32 cuBLASLt (or exact CPU double ref in sanitizer mode) for exact parity reference. */
        CublasLtFp8Runner::Plan pl;
        std::vector<float> hG32(static_cast<size_t>(Tp) * N, 0.0f), hU32(static_cast<size_t>(Tp) * N, 0.0f);
        if (sanitizer_mode) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const double xv = static_cast<double>(host_e4m3_to_f32(hX[static_cast<size_t>(m) * K + k]));
                        ag += xv * static_cast<double>(host_e4m3_to_f32(hWg[static_cast<size_t>(n) * K + k]));
                        au += xv * static_cast<double>(host_e4m3_to_f32(hWu[static_cast<size_t>(n) * K + k]));
                    }
                    hG32[static_cast<size_t>(m) * N + n] = static_cast<float>(ag);
                    hU32[static_cast<size_t>(m) * N + n] = static_cast<float>(au);
                }
            }
        } else {
            if (!lt.build_plan(pl, N, Tp, K, CUDA_R_32F)) return 1;
            float *dRawG32 = nullptr, *dRawU32 = nullptr;
            CUDA_CHECK(cudaMalloc(&dRawG32, static_cast<size_t>(Tp) * N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dRawU32, static_cast<size_t>(Tp) * N * sizeof(float)));
            lt.run(pl, dWg, dX, dRawG32, stream);
            lt.run(pl, dWu, dX, dRawU32, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(hG32.data(), dRawG32, hG32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hU32.data(), dRawU32, hU32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            cudaFree(dRawG32);
            cudaFree(dRawU32);
        }

        std::vector<uint8_t> hTcQ(static_cast<size_t>(Tp) * N);
        std::vector<float> hTcS(Tp);
        std::vector<float> dqRef(static_cast<size_t>(M) * N), dqTc(static_cast<size_t>(M) * N);
        for (uint32_t m = 0u; m < M; ++m) {
            float bmx = 0.0f;
            std::vector<float> row_mid(N);
            for (uint32_t n = 0u; n < N; ++n) {
                const float g = hG32[static_cast<size_t>(m) * N + n] * hWgs[n] * hXs[m];
                const float u = hU32[static_cast<size_t>(m) * N + n] * hWus[n] * hXs[m];
                const float sig = 1.0f / (1.0f + std::exp(-g));
                const float v = (g * sig) * u;
                row_mid[n] = v;
                bmx = std::max(bmx, std::fabs(v));
            }
            const float sc = (bmx / 448.0f > 1e-30f) ? (bmx / 448.0f) : 1.0f;
            for (uint32_t n = 0u; n < N; ++n) {
                dqRef[static_cast<size_t>(m) * N + n] = host_e4m3_to_f32(host_f32_to_e4m3(row_mid[n] / sc)) * sc;
            }
        }

        const char* sw_names[3] = {"SWIGLU_BM16", "SWIGLU_BM32", "SWIGLU_BM48"};
        for (uint32_t sm = 1u; sm <= 3u; ++sm) {
            CUDA_CHECK(cudaMemset(dOutTc, 0xFF, static_cast<size_t>(Tp) * N));
            const bool ok_sw = qwen4::launch_fp8_shared_gate_up_swiglu_quant_tc(
                dOutTc, dScTc, dX, dXs, dWg, dWgs, dWu, dWus, M, Tp, N, K, stream, sm);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(hTcQ.data(), dOutTc, hTcQ.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hTcS.data(), dScTc, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    dqTc[static_cast<size_t>(m) * N + n] = host_e4m3_to_f32(hTcQ[static_cast<size_t>(m) * N + n]) * hTcS[m];
                }
            }
            const ParityStats st = compare_f32(dqTc, dqRef);
            bool pad_ok = true;
            for (uint32_t m = M; m < Tp; ++m) {
                if (hTcS[m] != 1.0f) pad_ok = false;
                for (uint32_t n = 0u; n < N; ++n) {
                    if (hTcQ[static_cast<size_t>(m) * N + n] != 0u) pad_ok = false;
                }
            }
            const bool pass = ok_sw && pad_ok && (st.cosine >= 0.9999);
            printf("  %-16s M=%-4u N=%-4u K=%-4u SHARED_SWIGLU | max_abs=%.6f rel_l2=%.6f cos=%.7f pad=%d -> %s\n",
                   sw_names[sm - 1u], M, N, K, st.max_abs, st.rel_l2, st.cosine, pad_ok ? 1 : 0, pass ? "PASS" : "FAIL");
            all_pass &= pass;
        }

        pl.destroy();
        cudaFree(dX); cudaFree(dWg); cudaFree(dWu); cudaFree(dXs); cudaFree(dWgs); cudaFree(dWus);
        cudaFree(dRawG); cudaFree(dRawU); cudaFree(dOutRef); cudaFree(dOutTc); cudaFree(dScRef); cudaFree(dScTc);
    }

    if (!all_pass) {
        fprintf(stderr, "PARITY FAILURE! Aborting.\n");
        lt.destroy();
        if (d_flush) cudaFree(d_flush);
        cudaStreamDestroy(stream);
        return 1;
    }
    printf("[PART 1] ALL PARITY TESTS PASSED!\n");

    if (sanitizer_mode) {
        printf("[SANITIZER MODE] Completed cleanly.\n");
        lt.destroy();
        cudaStreamDestroy(stream);
        return 0;
    }

    /* PART 2: Cold-DRAM & L2-Hot Head-to-Head Benchmark vs Live cuBLASLt */
    enum BenchKind { KIND_GEMM = 0, KIND_HC_DOWN = 1, KIND_SHARED_SWIGLU = 2 };
    struct BenchShape {
        const char* name;
        uint32_t M, N, K;
        uint32_t calls_32k;
        qwen4::Fp8TcOutDtype out_dt;
        bool lt_needs_scale_epilogue;
        BenchKind kind;
        bool l2_hot;
    };

    const BenchShape shapes[] = {
        {"GDN in_proj_qkv / QSA L39 q_proj", 4096, 8192, 2048, 248, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"GDN L0/L1 in_proj_z",              4096, 4096, 2048,  16, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"GDN L0/L1 out_proj / QSA L39 o",   4096, 2048, 4096,  24, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"QSA k_proj / v_proj (->FP32)",     4096,  512, 2048, 160, qwen4::FP8_TC_OUT_FP32, true,  KIND_GEMM,          false},
        {"MoE shared_gate+up+SwiGLU+FP8",    4096,  512, 2048, 320, qwen4::FP8_TC_OUT_BF16, false, KIND_SHARED_SWIGLU, false},
        {"MoE shared_down",                  4096, 2048,  512, 320, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"HC hc.down (1024, Cold-DRAM)",     1024,  256, 8192, 2560,qwen4::FP8_TC_OUT_BF16, false, KIND_HC_DOWN,       false},
        {"HC hc.down (1024, L2-HOT real)",   1024,  256, 8192,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_HC_DOWN,       true},
        /* Secondary M sweep */
        {"GDN in_proj_qkv (M=2048)",         2048, 8192, 2048,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"GDN in_proj_qkv (M=1024)",         1024, 8192, 2048,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"GDN in_proj_qkv (M=512)",           512, 8192, 2048,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"MoE shared_gate+up+SwiGLU(M=1024)",1024,  512, 2048,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_SHARED_SWIGLU, false},
        {"MoE shared_down (M=1024)",         1024, 2048,  512,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_GEMM,          false},
        {"HC hc.down (M=512, Cold-DRAM)",     512,  256, 8192,   0, qwen4::FP8_TC_OUT_BF16, false, KIND_HC_DOWN,       false},
    };

    printf("\n[PART 2] Head-to-Head vs Live cuBLASLt (+ Epilogue) | 48 MiB L2 Flush\n");
    printf("%-33s | %-15s | %7s %6s | %7s %6s | %7s | %-16s | %8s\n",
           "Shape", "MxNxK", "LT ms", "LT TF", "TC ms", "TC TF", "Speedup", "Best Tile", "32K dms");
    printf("----------------------------------------------------------------------------------------------------------------------\n");

    double total_lt_32k_ms = 0.0;
    double total_best_32k_ms = 0.0;
    double total_win_saved_ms = 0.0;

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (const auto& s : shapes) {
        const uint32_t M = s.M, N = s.N, K = s.K;
        const uint32_t Tp = (M + 15u) & ~15u;
        const double flops = ((s.kind == KIND_SHARED_SWIGLU) ? 4.0 : 2.0) * static_cast<double>(M) * N * K;

        uint8_t *dX = nullptr, *dW = nullptr, *dW2 = nullptr, *dQRef = nullptr, *dQTc = nullptr;
        float *dAs = nullptr, *dBs = nullptr, *dBs2 = nullptr, *dScRef = nullptr, *dScTc = nullptr, *dSk = nullptr;
        void *dRawLt = nullptr, *dRawLt2 = nullptr, *dOutRef = nullptr, *dOutTc = nullptr;
        const size_t sk_bytes = qwen4::fp8_prefill_tc_splitk_ws_bytes(M, N, 8u);
        const size_t elem_b = (s.out_dt == qwen4::FP8_TC_OUT_FP32) ? 4u : 2u;

        CUDA_CHECK(cudaMalloc(&dX, static_cast<size_t>(Tp) * K));
        CUDA_CHECK(cudaMalloc(&dW, static_cast<size_t>(N) * K));
        CUDA_CHECK(cudaMalloc(&dAs, Tp * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dBs, N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRawLt, static_cast<size_t>(Tp) * N * 2u));
        CUDA_CHECK(cudaMalloc(&dOutRef, static_cast<size_t>(Tp) * N * elem_b));
        CUDA_CHECK(cudaMalloc(&dOutTc, static_cast<size_t>(Tp) * N * elem_b));
        CUDA_CHECK(cudaMalloc(&dSk, sk_bytes));
        if (s.kind != KIND_GEMM) {
            CUDA_CHECK(cudaMalloc(&dQRef, static_cast<size_t>(Tp) * N));
            CUDA_CHECK(cudaMalloc(&dQTc, static_cast<size_t>(Tp) * N));
            CUDA_CHECK(cudaMalloc(&dScRef, Tp * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dScTc, Tp * sizeof(float)));
        }
        if (s.kind == KIND_SHARED_SWIGLU) {
            CUDA_CHECK(cudaMalloc(&dW2, static_cast<size_t>(N) * K));
            CUDA_CHECK(cudaMalloc(&dBs2, N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dRawLt2, static_cast<size_t>(Tp) * N * 2u));
        }

        std::vector<uint8_t> hX(static_cast<size_t>(Tp) * K, 0x38u);
        std::vector<uint8_t> hW(static_cast<size_t>(N) * K, 0x38u);
        std::vector<float> hAs(Tp, 0.05f), hBs(N, 0.04f);
        fill_deterministic_fp8(hX, 13u + M);
        fill_deterministic_fp8(hW, 29u + N);
        fill_deterministic_scales(hAs, 41u + M, 0.05f);
        fill_deterministic_scales(hBs, 53u + N, 0.04f);
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dAs, hAs.data(), Tp * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dBs, hBs.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        if (s.kind == KIND_SHARED_SWIGLU) {
            CUDA_CHECK(cudaMemcpy(dW2, hW.data(), hW.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dBs2, hBs.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        }

        CublasLtFp8Runner::Plan pl;
        if (!lt.build_plan(pl, N, Tp, K, CUDA_R_16BF)) return 1;

        auto run_lt = [&]() {
            if (s.kind == KIND_SHARED_SWIGLU) {
                lt.run(pl, dW,  dX, dRawLt,  stream);
                lt.run(pl, dW2, dX, dRawLt2, stream);
                ref_swiglu_scale_quant_fp8_bf16<<<Tp, 256, 0, stream>>>(
                    dQRef, dScRef,
                    reinterpret_cast<const __nv_bfloat16*>(dRawLt), dBs,
                    reinterpret_cast<const __nv_bfloat16*>(dRawLt2), dBs2,
                    dAs, M, Tp, N);
            } else if (s.kind == KIND_HC_DOWN) {
                lt.run(pl, dW, dX, dRawLt, stream);
                ref_hc_down_scale_act_quant_bf16<<<Tp, 128, 0, stream>>>(
                    dQRef, dScRef, reinterpret_cast<const __nv_bfloat16*>(dRawLt), dBs, dAs, M, Tp, N, 4u);
            } else {
                lt.run(pl, dW, dX, s.lt_needs_scale_epilogue ? dRawLt : dOutRef, stream);
                if (s.lt_needs_scale_epilogue) {
                    const uint64_t total4 = static_cast<uint64_t>(M) * (N >> 2);
                    const uint32_t blocks = static_cast<uint32_t>((total4 + 255ull) / 256ull);
                    ref_cublaslt_scale_epilogue_bf16_to_f32<<<blocks, 256, 0, stream>>>(
                        reinterpret_cast<float*>(dOutRef),
                        reinterpret_cast<const __nv_bfloat16*>(dRawLt), dBs, dAs, M, N);
                }
            }
        };

        auto bench_fn = [&](auto fn, int warmup, int iters) -> double {
            for (int w = 0; w < warmup; ++w) {
                if (!s.l2_hot) flush_l2();
                fn();
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> times;
            times.reserve(iters);
            for (int it = 0; it < iters; ++it) {
                if (!s.l2_hot) flush_l2();
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                fn();
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return static_cast<double>(times[times.size() / 2]);
        };

        const int iters = 15;
        const double lt_ms = bench_fn(run_lt, 3, iters);
        const double lt_tf = flops / (lt_ms * 1e9);

        double best_tc_ms = 1e9;
        char best_label[64] = "AUTO";

        if (s.kind == KIND_SHARED_SWIGLU) {
            const char* lbls[3] = {"SWIGLU_BM16", "SWIGLU_BM32", "SWIGLU_BM48"};
            for (uint32_t sm = 1u; sm <= 3u; ++sm) {
                auto run_sw = [&]() {
                    qwen4::launch_fp8_shared_gate_up_swiglu_quant_tc(
                        dQTc, dScTc, dX, dAs, dW, dBs, dW2, dBs2, M, Tp, N, K, stream, sm);
                };
                const double ms = bench_fn(run_sw, 3, iters);
                if (verbose_tiles) printf("    [swiglu] %-16s -> %.3f ms (%.1f TF)\n", lbls[sm - 1u], ms, flops / (ms * 1e9));
                if (ms < best_tc_ms) {
                    best_tc_ms = ms;
                    std::snprintf(best_label, sizeof(best_label), "%s", lbls[sm - 1u]);
                }
            }
        } else if (s.kind == KIND_HC_DOWN) {
            struct HcCfg { uint32_t hm; uint32_t sk; const char* lbl; };
            const HcCfg cfgs[] = {
                {1u, 0u, "FUSED_16x256_S2"},
                {2u, 0u, "FUSED_32x256_128"},
                {3u, 0u, "FUSED_32x256_64"},
                {4u, 2u, "SK2_32x256_128"},
                {4u, 3u, "SK3_32x256_128"},
                {5u, 3u, "SK3_64x128_S3"},
                {5u, 4u, "SK4_64x128_S3"},
                {5u, 6u, "SK6_64x128_S3"},
                {6u, 3u, "SK3_64x128_W8"},
                {6u, 4u, "SK4_64x128_W8"},
            };
            for (const auto& c : cfgs) {
                auto run_hc = [&]() {
                    qwen4::launch_fp8_hc_down_silu_quant_tc(
                        dQTc, dScTc, dX, dAs, dW, dBs,
                        (c.hm <= 3u) ? nullptr : dSk, (c.hm <= 3u) ? 0u : sk_bytes,
                        M, Tp, N, K, 4u, stream, c.sk, c.hm);
                };
                const double ms = bench_fn(run_hc, 3, iters);
                if (verbose_tiles) printf("    [hc] %-16s -> %.3f ms (%.1f TF)\n", c.lbl, ms, flops / (ms * 1e9));
                if (ms < best_tc_ms) {
                    best_tc_ms = ms;
                    std::snprintf(best_label, sizeof(best_label), "%s", c.lbl);
                }
            }
        } else {
            std::vector<TileCand> cands;
            cands.reserve(10);
            if (sweep_tiles) {
                cands.push_back({qwen4::FP8_TC_TILE_128x128x64_S3,  0u, "128x128x64_S3"});
                cands.push_back({qwen4::FP8_TC_TILE_128x128x64_W8,  0u, "128x128x64_W8"});
                cands.push_back({qwen4::FP8_TC_TILE_128x128x128_S3, 0u, "128x128x128_S3"});
                cands.push_back({qwen4::FP8_TC_TILE_128x256x64_S4,  0u, "128x256x64_S4"});
                cands.push_back({qwen4::FP8_TC_TILE_256x128x64_S4,  0u, "256x128x64_S4"});
                cands.push_back({qwen4::FP8_TC_TILE_64x128x64_S3,   0u, "64x128x64_S3"});
                cands.push_back({qwen4::FP8_TC_TILE_64x256x64_S2,   0u, "64x256x64_S2"});
            } else {
                cands.push_back({qwen4::FP8_TC_TILE_AUTO, 0u, "AUTO"});
            }
            const float* as_ptr = s.lt_needs_scale_epilogue ? dAs : nullptr;
            const float* bs_ptr = s.lt_needs_scale_epilogue ? dBs : nullptr;
            for (const auto& c : cands) {
                auto run_tc = [&]() {
                    qwen4::launch_fp8_prefill_tc(
                        dOutTc, s.out_dt, dX, dW, as_ptr, bs_ptr,
                        M, N, K, stream, 1.0f, dSk, sk_bytes, c.mode, c.sk);
                };
                const double ms = bench_fn(run_tc, 3, iters);
                if (verbose_tiles) printf("    [tile] %-16s -> %.3f ms (%.1f TF)\n", c.lbl, ms, flops / (ms * 1e9));
                if (ms < best_tc_ms) {
                    best_tc_ms = ms;
                    std::snprintf(best_label, sizeof(best_label), "%s", c.lbl);
                }
            }
        }

        const double tc_tf = flops / (best_tc_ms * 1e9);
        const double pct   = (lt_ms / best_tc_ms - 1.0) * 100.0;
        const double saved_32k = (s.calls_32k > 0u) ? ((lt_ms - best_tc_ms) * s.calls_32k) : 0.0;

        if (s.calls_32k > 0u) {
            total_lt_32k_ms   += lt_ms * s.calls_32k;
            total_best_32k_ms += std::min(lt_ms, best_tc_ms) * s.calls_32k;
            if (best_tc_ms < lt_ms) total_win_saved_ms += saved_32k;
        }

        char dim_buf[32];
        std::snprintf(dim_buf, sizeof(dim_buf), "%ux%ux%u", M, N, K);
        printf("%-33s | %-15s | %7.3f %6.1f | %7.3f %6.1f | %+6.1f%% | %-16s | %+7.2f\n",
               s.name, dim_buf, lt_ms, lt_tf, best_tc_ms, tc_tf, pct, best_label, saved_32k);

        pl.destroy();
        cudaFree(dX); cudaFree(dW); cudaFree(dAs); cudaFree(dBs);
        cudaFree(dRawLt); cudaFree(dOutRef); cudaFree(dOutTc); cudaFree(dSk);
        if (s.kind != KIND_GEMM) {
            cudaFree(dQRef); cudaFree(dQTc); cudaFree(dScRef); cudaFree(dScTc);
        }
        if (s.kind == KIND_SHARED_SWIGLU) {
            cudaFree(dW2); cudaFree(dBs2); cudaFree(dRawLt2);
        }
    }

    printf("----------------------------------------------------------------------------------------------------------------------\n");
    printf("32K Prefill Summary (Cold-DRAM): cuBLASLt+Epilogue = %.2f ms | Hybrid Best = %.2f ms | Net Saved = %+.2f ms (%.1f%%)\n",
           total_lt_32k_ms, total_best_32k_ms, total_win_saved_ms,
           (total_lt_32k_ms > 0.0) ? (100.0 * total_win_saved_ms / total_lt_32k_ms) : 0.0);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    if (d_flush) cudaFree(d_flush);
    lt.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
