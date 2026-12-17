# Qwen4-35B-A3B quantization co-design for NVIDIA GB10

Research date: 2026-12-04. Scope: text trunk, resident PLE, optional MTP, batch-one decode and chunked prefill on DGX Spark / `sm_121a`, CUDA 13.0. All GB units below are decimal unless explicitly marked GiB.

## Decision and evidence boundary

**Primary candidate: Recipe B, calibrated NVFP4 for routed experts and large GDN/QSA/shared-expert matrices, FP8 for the LM head and HC down/up matrices, BF16 for control and retrieval tensors, FP32 recurrent state.** Start implementation and quality validation with Recipe C; enable B only after the recurrent and sparse-routing tests below pass. Recipe A is a speed experiment, not an accuracy claim.

The main opportunity is quantizing dense matrices, not pushing experts below four bits. Routed experts contribute only 30.3% of active parameters. Protecting the LM head and HC matrices costs B about 375 MB/token relative to A, while moving C's other dense matrices to NVFP4 saves about 617 MB/token. B's compulsory-traffic ceiling is **93.2 tok/s at an assumed 230 GB/s**, versus A's 109.9 and C's 74.6, before context-dependent traffic and execution overhead. With one MTP draft, assumed acceptance probability 0.75, a 32K draft vocabulary and ideal expert/weight reuse, B's corresponding ceiling is 127.7 tok/s. At the hardware profiler's measured ~255 GB/s streaming-read roof, those B bounds become 103.3 and 141.5 tok/s. These are arithmetic upper bounds, not engine benchmarks.

No model weights were downloaded or evaluated in this research. Actual Qwen4 quantization KL, perplexity and acceptance rates are **unknown**. A small, reproducible synthetic CPU experiment was run; its SNR results are explicitly separated from model evidence. No GPU benchmark or other agent's process was started or stopped. The hardware profiler completed [hardware_profile.md](hardware_profile.md) during this research. Its local measurements are incorporated below and attributed to that report; I did not independently rerun them. Probe sources/binaries are in [bench/hw](../bench/hw).

Architecture accounting comes from [research.md](research.md), [config.json](model_meta/config.json) and the [checkpoint index](model_meta/model.safetensors.index.json), with local converter/kernel cross-checks. The index has 1,466 tensors and 113,646,523,896 total source bytes. Its tensor names confirm all recipes' selectors. No independent weight-header/weight-value audit was possible without the shards.

## 1. Hardware contracts that constrain the design

### 1.1 Supported operation versus useful implementation

GB10 supports native FP8 and block-scaled FP4 matrix operations. The completed hardware profile reports CUDA Toolkit 13.0.3, nvcc 13.0.88, cuBLASLt 13.1.1.3, 48 SMs and 24 MiB L2. Use explicit `-gencode arch=compute_121a,code=sm_121a`: the profiler found that plain `-arch=sm_121a` in this nvcc invocation lost the architecture-specific virtual target and rejected block-scaled MMA. Recheck this toolchain-specific behaviour if the compiler changes. SM12x is a warp-MMA target; do not copy a B200 `tcgen05`/TMEM kernel into this engine. NVIDIA's SM12x [CUTLASS warp-MMA documentation](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_warp.html) explicitly lists `sm_121a` and the NVFP4 `(16,8,64)` operation. The [cuBLASDx architecture distinction](https://docs.nvidia.com/cuda/cublasdx/0.8.0/performance_guide_api_blackwell.html) also separates the SM1200-class path from `tcgen05`.

Relevant NVFP4 instruction form:

```ptx
mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
    .m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 ...;
```

MXFP4 uses `kind::mxf4`, `scale_vec::2X`, and `ue8m0`. FP8 uses, for example, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`. Register/lane scale selectors must follow the actual instruction's fragment map, not the global-memory scale layout. The [CUDA 13.0 PTX specification](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) is the versioned ISA authority. Local [isa_probe.cu](../bench/hw/isa_probe.cu) contains these instructions. The hardware profile reports executed numerical probes and native SASS: NVFP4/MXFP4 `OMMA.SF.16864`, FP8 `QMMA.16832`, FP4 unpack `F2FP.F16.E2M1`; raw dense FP32-accumulation peaks were ~491.8 TFLOP/s NVFP4 and ~246.8 TFLOP/s FP8. Importantly, the tested INT4 MMA lowered through an unpacking helper into INT8 MMA (~112.3 TOPS), rather than being a comparable full-rate native FP4 operation.

**Native NVFP4 GEMM is W4A4, not W4A16.** Storing NVFP4 weights does not allow feeding BF16 activations directly to this FP4 MMA. Decode can use W4A16/FP32 accumulation in a custom dequantizing GEMV; prefill must separately validate dynamic activation FP4 quantization. Preserve a same-weight W4A16 tiled fallback. This fallback expands only the current tile in registers/shared memory; it does not allocate another complete weight copy.

### 1.2 Format definitions and actual storage

For one logical weight matrix, define `W_hat[r,k] = g * s[r,k//16] * f4(code[r,k])` for NVFP4. `g` is a positive FP32 dequantization multiplier; `s` is a nonnegative E4M3 block scale. This report consistently uses *multipliers*, not their reciprocals.

| Format | Values and scales | Logical bytes/weight | Native prefill implication |
|---|---|---:|---|
| NVFP4 | Two E2M1 nibbles/byte; positive E4M3 scale/16; FP32 `g`/matrix | `1/2 + 1/16 = 0.5625`, plus `4/(N*K)` | Native W4A4, block-16 |
| MXFP4 | E2M1; UE8M0 scale/32 | `1/2 + 1/32 = 0.53125` | Native W4A4 ISA; installed cuBLASLt probe returned INVALID_VALUE, so custom MMA/CUTLASS required |
| FP8 E4M3, row scaled | One byte/value, FP32 scale/output row | `1 + 4/K` | FP8 GEMM plus output-row scaling |
| FP8, FP32 block-128 scales | One byte/value and four-byte scale/128 | `1.03125` | CUDA 13.0 cuBLAS support is architecture dependent; not a universal SM12x path |
| Q4_0 / symmetric INT4 group32 | 16 bytes codes + two-byte scale/32 | `0.5625` | Dequantizing W4A16, or a separately calibrated integer-activation path |
| Symmetric INT4 group16 | 8 bytes codes + two-byte scale/16 | `0.625` | Same caveat |
| Affine INT4 group32, FP16 scale + offset | 16 + 2 + 2 bytes/32 | `0.625` | Offset correction also required |
| Q4_K | 144 bytes/256 values | `0.5625` | Hierarchical integer dequantization |

AWQ is a calibration method, not one unique binary format; group size and zero representation determine its bytes. For example, an FP16 scale and a packed four-bit zero per group128 add 2.5/128 bytes/weight. All formats also incur tensor alignment, metadata and possible dimension padding.

E2M1 uses bit3 for sign, bits2:1 for exponent and bit0 for mantissa. Codes `0..7` are `[0, .5, 1, 1.5, 2, 3, 4, 6]`; `8..15` negate them, including negative zero. There are no infinity/NaN encodings in E2M1. NVFP4's positive scale uses the positive E4M3 code space: zero `0x00`, one `0x38`, maximum finite 448 at `0x7e`; never emit NaN `0x7f` or a set sign bit. UE8M0's finite scale code `e` represents `2^(e-127)` for `0..254`; `255` is NaN, and it has no zero scale code. Represent an all-zero MX block using zero data codes with an arbitrary finite scale.

NVIDIA describes the two-level NVFP4 scaling and its purpose in [Introducing NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). Its accuracy examples concern other models, not Qwen4. The CUDA FP4 conversion header (`cuda_fp4.hpp:245`) confirms adjacent-element low/high-nibble packing and native conversion. This differs from ds4's GGML MXFP4 arrangement, where one byte's low nibble represents element `j` and high nibble `j+16`.

### 1.3 Decode cost: native conversion, not a software codebook

`cvt.rn.satfinite.e2m1x2.f32` **encodes** two FP32 inputs. For decode, the useful reverse conversion is `cvt.rn.f16x2.e2m1x2`; CUDA's `__nv_cvt_fp4x2_to_halfraw2` exposes it. FP4 values convert exactly to FP16 before scaling. FP8 similarly has packed native conversions. See the [CUDA 13.0 FP4 Math API](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html).

An illustrative NVFP4 64-weight fragment loads 32 code bytes and four scale bytes. It needs 32 pair conversions, byte extraction/packing instructions, dot products, and four scale applications. Compute each block's `sum(f4(code_i) * x_i)` in FP32, multiply that subtotal by its scale, then apply `g` once to the final row sum. This saves multiplying every decoded weight by the same block scale. Actual SASS instruction counts depend on packing, compiler scheduling and activation dtype; PTX is not a one-to-one SASS cost model.

Use 16-byte aligned vector loads for codes, a short pipeline and limited live fragments. A starting target is ≤64 registers/thread with no local-memory spill, not an asserted optimum. Profile `ld.global.v4.u32` lowering, register occupancy, DRAM sectors and achieved read bandwidth on real matrix dimensions. FP8 is simpler; symmetric INT4 can also dequantize cheaply with integer bit operations and packed conversion tricks. A LUT in constant memory can serialize divergent lookups, and a shared LUT consumes instructions/ports. Native conversion should be the first candidate; no universal speed ranking follows without measurement.

The whole decode is **not literally 100% memory bound**. Large GEMVs are expected to be bandwidth limited after tuning, but QSA top-k, GDN recurrence, small HC bottlenecks, reductions and launch overhead remain. The hardware profile measured ~254.9 GB/s streaming reads from `cudaMalloc` and ~258.9 GB/s from `cudaMallocAsync`; 230 GB/s is a useful conservative kernel target, while 260 GB/s is an optimistic sensitivity case. Its cold-L2 `1x4096x4096` NVFP4 cuBLASLt probe attained ~222.8 GB/s, versus ~249.1 GB/s for the larger FFN-shaped matrix. No one rate applies to every GEMV.

### 1.4 FP8 scaling portability caveat

CUDA 13.0's cuBLAS scaling support table restricts outer-vector and FP32 block128 schemes to particular architectures, including Hopper paths. Do not select `VEC128_32F` on GB10 merely because the enum exists. The proposed portable FP8 representation stores a scalar per **weight output row**. Run ordinary scalar-scaled FP8 GEMM, then multiply output row `r` by the stored `g_r` in the following custom epilogue. This keeps one weight copy and works without native per-channel scale support. Per-token activation scaling can likewise be applied along the other output dimension. Validate kernel availability for every shape.

The [archived CUDA 13.0 cuBLAS scaling support table](https://docs.nvidia.com/cuda/archive/13.0.0/pdf/CUBLAS_Library.pdf#page=192) distinguishes these modes. A true custom block128 FP8 kernel remains possible, but requires K-block rescaling during accumulation; it is not equivalent to one final row multiplier.

### 1.5 Prefill throughput: a roofline, not a promise

DGX Spark's advertised 1 PFLOP FP4 uses sparsity; the dense arithmetic reference is approximately half that. Qwen's weights are not trained with the required structured sparsity. Never claim 1 PFLOP of usable dense performance or prune weights to match that number. The official [DGX Spark specifications](https://www.nvidia.com/en-us/products/workstations/dgx-spark/) state 273 GB/s and identify the sparsity assumption.

The hardware profile measured 212.34 TFLOP/s FP8 and 368.57 TFLOP/s NVFP4 at 4096³, and 189.60/333.29 TFLOP/s for cold-L2 `1024x4096x4096` FP8/NVFP4. These validate the hardware advantage, not end-to-end model throughput. As conservative mixed-graph planning assumptions, 100 TFLOP/s useful FP8 GEMM and 200 TFLOP/s useful NVFP4 GEMM imply ~16.7K and ~33.4K tok/s for a 4K-context graph with ~5.99 GFLOP/token. These assume all major work could run at the selected throughput and exclude scheduling inefficiency. Some GDN/QSA operations remain higher precision. Short MoE groups, HC's rank-256 intermediates, activation conversion and unbalanced experts reduce these numbers.

Reading all 256 routed experts in NVFP4 costs exactly 18,119,393,280 code/scale bytes across the trunk, before tiny global scales. At 230 GB/s that alone costs ~78.8 ms. A prefill chunk of 2,048 tokens therefore has an expert-read ceiling around 26.0K tok/s even before compute; 4,096 tokens raises this floor-derived ceiling to ~52.0K. Average per-expert rows are only `chunk*8/256`, or 64/128 respectively. Thus a large-square GEMM TFLOPS result cannot establish MoE prefill throughput. Use grouped SM12x MMA for experts; autotune per tensor family. W4A16 can remain competitive for small groups despite a lower asymptotic compute ceiling.

## 2. Accuracy, scales and transformations

### 2.1 Why NVFP4 usually improves on MXFP4

MXFP4 saves `(0.5625-0.53125)/0.5625 = 5.5556%` of the code-plus-scale bytes. A power-of-two scale rounded upward to avoid clipping may be nearly twice the desired scale, wasting representable range; logarithmic nearest rounding can instead clip. NVFP4's normal E4M3 scales have much finer relative spacing, and block16 isolates outliers from half as many neighbours. Both advantages matter; comparing them is not solely comparing scale bitfields.

Using optimized power-of-two scale selection reduces the MXFP4 penalty; it does not remove its constraints. MXFP4 can still win on well-conditioned expert tensors, an existing MXFP4 checkpoint, a memory-fit threshold, or a proven faster kernel. For this model, changing only routed experts from NVFP4 to MXFP4 saves **31,457,280 active bytes/token** and **1,006,632,960 resident bytes**. That is only ~1.3% of B's baseline traffic. The hardware profile additionally found cuBLASLt MXFP4 `VEC32_UE8M0` invalid for the tested FP4 type combinations despite working native MXFP4 ISA. NVFP4 therefore has a concrete library-availability advantage on this installed stack. It is not worth compromising quality or maintaining a second prefill backend without measured benefit.

### 2.2 An actual synthetic SNR experiment

CPU-only, Python 3 standard library, seed 121, 32,768 values/distribution, unit Gaussian and Student-t with 3 degrees of freedom. NVFP4 searched all 126 positive finite E4M3 scale codes with `g=max(abs(W))/(6*448)`. MXFP4 searched five neighbouring power-of-two scales. INT4 used symmetric levels `[-7..7]` and 41 scale candidates from `0.5*amax/7` through `1.5*amax/7`. SNR is `10*log10(sum(w^2)/sum((w-w_hat)^2))`; it is not activation-weighted. No actual model weights were used.

| Distribution | NVFP4 block16 | MXFP4 block32 | Symmetric INT4 block16 | Symmetric INT4 block32 |
|---|---:|---:|---:|---:|
| Gaussian | 21.809 dB | 19.084 dB | 22.098 dB | 20.923 dB |
| Student-t3 | 21.489 dB | 17.150 dB | 19.258 dB | 17.173 dB |

The comparison is intentionally qualified: INT4 block16 has higher scale storage than NVFP4, INT4's grid search is approximate, and affine/asymmetric quantization may improve it. NVFP4 is not intrinsically higher-SNR than all INT4 quantizers on Gaussian data. It handles this heavy-tailed synthetic case better and provides a useful native prefill route. Measure actual weight kurtosis, clipping, channel outliers and **output error under real activations** for GDN, HC and experts.

Reproduction details: generate Gaussian values with `random.Random(121).gauss(0,1)`; generate t3 as `z/sqrt((z1*z1+z2*z2+z3*z3)/3)` with new independent Gaussian draws, continuing the same RNG after the Gaussian experiment. E4M3 code `c<8` decodes to `c/512`; other positive finite codes decode to `(1+(c%8)/8)*2**(c//8-7)`. Quantize absolute FP4 values to nearest `[0,.5,1,1.5,2,3,4,6]`, restore sign, and minimize block SSE over candidates.

### 2.3 Sub-four-bit experts and sparse exceptions

With a one-byte block16 scale, a hypothetical 3-bit format costs 0.4375 B/weight and a 2-bit format 0.3125. Relative to NVFP4 routed experts, they save 125,829,120 and 251,658,240 active bytes/token. Even with free dequantization, B's ceiling rises only about 5.4% or 11.4%. Resident savings of ~4.03 or ~8.05 GB are useful only if the workload needs that RAM; the BF16 PLE already fits with these recipes. Bit unpacking, codebooks, no direct native FP4 weight reuse and accuracy loss can erase the decode benefit. Under MTP/concurrency the routed-expert union grows, so the trade changes; recompute rather than reuse the c1 percentage.

NVFP4 plus sparse BF16 outliers is an option if a handful of columns dominate output error. With two-byte values and two-byte indices, a 1% exception rate adds roughly 0.04 B/original weight, plus row offsets and correction reads. A sparse correction GEMM/GEMV is required in both paths; weight preprocessing alone does not make the correction free. Prefer promoting a few rows/tiles or matrices to FP8 first. Do not silently drop exception corrections during prefill.

A six-bit LM head would have a raw 0.75 B/weight payload, saving 127,139,840 bytes over FP8 before scales and packing overhead. Arbitrary packed six-bit formats do not automatically map to native FP6 operands, and CUDA 13.0 cuBLASLt does not make a custom W6A16 pack a free GEMM. FP8 provides the simpler first implementation. A heterogeneous FP8/NVFP4 head can be grouped into separate row ranges with a vocabulary permutation, but introduces two epilogues and a remapping step; evaluate only after measuring head-only sensitivity.

### 2.4 Calibration and mathematically valid transformations

**First lever: MSE-optimal scale selection in the existing NVFP4 representation.** This changes no runtime format or bytes and is the highest-confidence addition. Test `/6` and `/4` initial scales, clipping factors and adjacent E4M3 codes, always recomputing codes against the **stored, rounded scale**. The [Four Over Six paper](https://arxiv.org/abs/2512.02010) motivates adaptive scaling for the nonuniform E2M1 grid. A richer offline search subsumes those two candidates.

**Second lever: activation-aware diagonal scaling.** For column-vector activations, `W*x = (W*D)*(D^-1*x)` for an invertible positive diagonal D. Collect channel second moments and optimize output MSE, rather than maximize weight SNR alone. This is the general principle behind [AWQ](https://arxiv.org/abs/2306.00978) and [SmoothQuant](https://arxiv.org/abs/2211.10438); their published results do not establish this model's four-bit accuracy. Test a small alpha grid, clipping/channel-scale bounds and calibration-domain splits. SmoothQuant can make weight quantization harder while helping activations; judge the complete W4A4 path.

The least risky implementation multiplies a **branch-local copy** of a projection's input by `D^-1`. If fusing D into a preceding norm, update every fan-out consumer, including routers and small control projections, or preserve their unscaled input. Do not globally change the residual representation merely to scale one projection. Store D once per shared input branch; the base byte tables exclude optional D vectors, which add `2*K` or `4*K` bytes per branch and small activation-kernel traffic.

**Third lever: branch-local randomized Walsh-Hadamard rotation.** With normalized orthogonal R, define `x'=R*x`, `W'=W*R^T`; then `W'*x'=W*x`. Offline-rotate W and online-rotate x immediately before that linear operation. This is valid even adjacent to nonlinearities because the paired rotation is contained inside one linear operation. Use power-of-two K dimensions (256/512/2048/4096/8192), a fixed sign seed, and no dense R matrix. A block-diagonal 128/256 transform reduces scratch and has ~K*log2(block) additions per vector; compare full-width rotations only when needed. Fuse online rotation into activation preparation where practical, and include its cost in decode timing.

**An offline-only `W*R^T` is not an equivalent model.** Nor may arbitrary rotations be moved through SiLU, sigmoid gates, HC stream gates, RoPE, depthwise convolution, or recurrent state updates. Global QuaRot/SpinQuant transformations need a new proof for this architecture; a transformer implementation is not sufficient. [QuaRot](https://arxiv.org/abs/2404.00456) and [SpinQuant](https://arxiv.org/abs/2405.16406) provide useful methods, not a plug-in guarantee. [MambaQuant](https://arxiv.org/abs/2501.13484) is direct evidence that even rotation-based quantization can require architecture-specific handling in recurrent models. Use branch-local paired rotations first, beginning with MoE down projections and high-error GDN projection inputs, not with the GDN state basis.

No combination of WHT, AWQ and MSE search can presently be called “near-lossless” for Qwen4's dense tensors. That is a hypothesis tested below. As adjacent-model evidence, NVIDIA's [Nemotron 3.5 quantization recipe](https://docs.nvidia.com/nemotron/latest/nemotron/super35/quantization.html) protects attention, recurrent projections and the LM head with FP8, uses MSE NVFP4 experts, and employs additional distillation. Its sensitivity ordering supports a conservative starting point; its quality recovery numbers must not be assigned to this model.

## 3. Tensor-by-tensor sensitivity and policy

All sensitivity rankings in this section are engineering hypotheses unless stated as a mathematical consequence. Protect tiny control tensors even in A. The exact BF16 control set below is larger than a “<46 MB” shorthand because it also protects the QSA indexer, PLE dense projections, HC injectors and all associated small tensors.

| Family / exact trunk parameters | Role and likely failure | A | B | C |
|---|---|---|---|---|
| GDN qkv, z, out: **1,006,632,960** | Recurrent input/update/readout and output gating | NVFP4 | Calibrated NVFP4; FP8 promotion if needed | FP8 |
| GDN remaining: **4,920,960** | a/b, decay parameters, conv and norm | BF16, FP32 math where required | Same | Same |
| Routed experts: **32,212,254,720** total; **1,006,632,960** active | Routing makes error/data coverage nonuniform | NVFP4 | NVFP4 | NVFP4 |
| Untied LM head: **508,559,360** | Logit ordering, tail tokens, MTP acceptance | NVFP4 | FP8 | FP8 |
| HC down/up: **339,738,624** | Repeated rank-256 stream mixing | NVFP4 | FP8 | FP8 |
| HC inject/norm: **3,284,992** | Residual injection and normalization | BF16 | BF16 | BF16 |
| QSA q/k/v/o: **272,629,760** | Attention logits, cached K/V, output gate | NVFP4 | Calibrated NVFP4 | FP8 |
| QSA indexer/norms: **13,114,880** | Sparse block selection discontinuities | BF16 | BF16 | BF16 |
| Shared expert linears: **125,829,120** | Always active, systematic error across tokens | NVFP4 | NVFP4 | FP8 |
| Shared scalar gates: **81,920** | Shared-versus-routed balance | BF16 | BF16 | BF16 |
| Routers: **20,971,520** | Top-8 changes alter expert set | BF16, FP32 softmax | Same | Same |
| PLE dense: **21,028,864** | Memory retrieval and residual injection | BF16 | BF16 | BF16 |
| Token embedding: **508,559,360** | One row gather, no full-table decode read | BF16 | BF16 | BF16 |

### 3.1 GDN: protect dynamics, assess q/k/v and gates separately

Per layer the three large matrices are `in_proj_qkv=[8192,2048]` (16,777,216 weights), `in_proj_z=[4096,2048]` (8,388,608), and `out_proj=[2048,4096]` (8,388,608). The qkv projection concatenates 2,048 Q, 2,048 K and 4,096 V outputs. Use separately reported Q/K/V error even if they share one stored matrix/global scale; a later mixed policy can split row ranges without changing mathematical ordering.

Q/K directions affect both state update and query readout. L2 normalization removes magnitude error, not angular error. K perturbation changes the state repeatedly; V error enters every update. `out_proj` does not directly write the recurrent state, but changes the next layer's residual and therefore future routing/control. `in_proj_z` feeds a sigmoid output gate and cannot be declared safe merely because sigmoids are bounded. Measure saturation and gate-error distributions.

Keep `in_proj_a` and `in_proj_b` (each `[32,2048]`) BF16. For `u=a+dt_bias`, `d=exp(-exp(A_log)*softplus(u))`, the first-order relative perturbation is

```
delta(d)/d ≈ -exp(A_log)*sigmoid(u)*delta(u)
             -exp(A_log)*softplus(u)*delta(A_log).
```

Preserving a/b and scalar constants avoids a large direct source of timescale/update error; quantized upstream activations can still perturb them. Keep `A_log`, `dt_bias`, exp/softplus, beta, state arithmetic and reductions FP32. Convert BF16 source constants to FP32 at load time if useful; any extra storage is explicitly additional to the BF16 payload model. Keep depthwise conv weights and history arithmetic at BF16/FP32, and preserve the correct **sigmoid** output gate.

A useful error model is a contractive update `d*(I-beta*k*k^T)` under normalized k and valid beta, plus injected quantization perturbations. This does not imply unstable explosion by default; it explains why persistent errors and lost small updates can accumulate over long timescales. Compare teacher-forced state relative error and output error at 2K, 8K, 32K, 128K and full supported context. Do not infer safety from a 512-token PPL sample.

If B fails, promote Q/K row ranges first when angular error is the cause; otherwise promote whole qkv/out matrices according to measured loss per added byte. One whole GDN layer's three large projections cost ~14.74 MB extra/token to promote from NVFP4 to the row-scaled FP8 format, including its row scales. Protecting the first/last layer is an optional measured policy, not an assumed universal rule.

### 3.2 HC: a small rank bottleneck with large bandwidth impact

There are 81 mixers: 80 sub-block mixers and one final mixer. Each `W_down=[256,8192]` and `W_up=[8192,256]` contains 2,097,152 weights. Down compresses all four normalized streams before SiLU; up produces the gates that select their contributions. Quantization can induce coherent gate bias across many residual injections. The SiLU input divider and sigmoid derivative can attenuate some perturbations, but do not protect information removed in the rank-256 down projection.

Do not assume down is more sensitive than up: test down-only, up-only and paired NVFP4 ablations for every depth. B protects both, costing 151,372,800 extra bytes/token over A including FP8 row scales. Keep `W_inject=[4,8192]` and all HC norms BF16. The final HC mixer deserves a separate logit-sensitivity test. Do not apply a generic four-stream residual rotation through per-channel sigmoid mixing.

### 3.3 QSA: routing error differs from value error

For each of 10 layers: `q_proj=[8192,2048]` contains interleaved Q and sigmoid-gate channels; `k_proj=v_proj=[512,2048]`; `o_proj=[2048,4096]`. Q/K quantization changes softmax scores; V errors are cached and reused. K and V are small enough that selective FP8 promotion is inexpensive. Keep Q/K head normalization and RoPE math at the reference precision.

The indexer projection `[640,2048]` has 13,107,200 weights across the trunk. Protect it in BF16 along with indexer norms and FP16/FP32 block-key handling. Block selection is discontinuous near the 512th score: tiny perturbations can remove a needed block. A protected indexer can still change selections because upstream states changed; track selected-block Jaccard, score margins and retrieval of deliberately placed needles. Cover the dense-to-sparse switch around positions 2,048–2,052 explicitly. Do not reduce indexer keys to FP4 merely because another architecture used QAT for them.

### 3.4 Experts, shared branch and routers

Each expert has three `[512,2048]` / `[2048,512]` matrices totalling 3,145,728 weights. Gate/up nonlinear products can amplify activation outliers; down projection is a natural branch-local rotation site. Per-expert global scaling prevents one unusually large expert from setting every other expert's scale range. Calibrate layer/expert occupancy and record which experts receive too few samples. Underrepresented experts require conservative weight-only calibration, extra routed samples or FP8 promotion, not fabricated activation statistics.

Top-8 weighted averaging can reduce uncorrelated expert error, but trained experts' errors need not be independent. The shared expert has no routing sparsity and is always active; coherent errors there can matter disproportionately. C protects it with FP8. B initially quantizes it because promotion of all shared linears costs only 55.54 MB/token including scales and can be added if the ablation warrants it. Routers and shared scalar gates remain BF16 with FP32 softmax/top-k normalization in all recipes. Preserving router weights is not enough if their input changes.

### 3.5 LM head, MTP and draft vocabulary

`lm_head=[248320,2048]` is untied and reads 508,559,360 parameters per ordinary decode step. The cost of changing it from NVFP4 to row-scaled FP8 is 223,488,000 bytes/token. There is no vocabulary redundancy argument that makes FP4 lossless: low-margin logits, uncommon tokens, code symbols and multilingual text all matter. Test this tensor alone using reference final hidden states, then full-graph errors.

A 32,768-row draft head contains 67,108,864 values. It reads 37,748,736 code/scale bytes in NVFP4 or 67,239,936 bytes in row-scaled FP8, versus 286,064,640 or 509,552,640 for the full head. Choose vocabulary by held-out coverage, retaining EOS/control/tool/code/multilingual symbols. Measure acceptance by depth and domain rather than assume 75% everywhere.

A pruned draft is **distribution-preserving only under a correct speculative algorithm relative to the chosen quantized target**. Greedy drafting is verified against the full target argmax. Sampling needs the actual truncated proposal q, acceptance `min(1,p/q)` on proposal support and the correct residual distribution; tokens outside the draft vocabulary have q=0. Simple target-score threshold acceptance is not exact. Quantization itself still changes the BF16 model.

Keep one shared full head. Decode can read selected vocabulary rows directly, using a row-id map and the original full scale strides. No persistent second 32K weight copy is necessary. A contiguous cuBLASLt operation over arbitrary selected rows requires a temporary gather or a custom grouped/row-gather kernel; do not pretend a discontiguous subset is one ordinary dense view. Quantize the separate MTP layer conservatively: FP8 dense linears, NVFP4 experts, BF16 controls for all three trunk recipes, with the shared head's dtype. Inferred active MTP parameter count is 78,484,224 before the head, not an exact 77.9M.

### 3.6 PLE residency, KV cache and recurrent state

**PLE:** keep the 20,480,458,752-value table resident BF16: exactly 40,960,917,504 bytes. Its 16 gathered rows cost just 4,096 payload bytes/token. Compressing it does not materially improve decode bandwidth. FP8 with one FP16 scale per 128-value row costs 20,800,465,920 bytes, saving 20,160,451,584 bytes; a per-row FP32 scale would add 640,014,336 bytes rather than being “free.” Use FP8 PLE only for concurrency/context capacity, then revalidate rare hashes, multilingual/code and retrieval. Avoid SSD misses and host round trips inside decode. **Hot quantized matrices must reside in `cudaMalloc`/`cudaMallocAsync` memory.** The hardware profile measured ~162–170 GB/s for managed/pageable/registered-mmap paths versus ~255 GB/s for GPU allocations; registration, huge pages and prefetch did not close the gap. A directly mapped PLE table may still be acceptable because its random lookup payload is only 4 KB/token; measure lookup latency separately. If RAM permits, stream PLE into a CUDA allocation too. GPU accessibility is not evidence of equivalent bandwidth.

**KV:** the 10 trunk QSA layers store 20,480 B/token of FP16 K/V plus 640 B/token of amortized FP16 indexer block keys = 21,120 B/token. FP8 K/V with one FP16 scale per 256-value K or V head adds 80 B/token: `10,240+80+640 = 10,960 B/token`, not a scale-free 10,880. At 1,048,576 tokens these are 22,145,925,120 and 11,492,392,960 bytes. The one-layer MTP cache, if retaining the same context, adds another tenth. Keep indexer block keys FP16 and reductions FP32. First test FP8 K/V with dequantization to FP16 for attention; “FP8 cache” need not mean native FP8 dot products. Measure K and V separately, especially long-context retrieval.

**GDN state:** `30*32*128*128*4 = 62,914,560` bytes FP32; compulsory read/write is 125,829,120 bytes/token. GDN conv histories add 2,949,120 bytes and PLE conv history 294,912 bytes with FP32 storage. Combined state/history read+write is **132,317,184 bytes/token**. Keep FP32 in the recommended recipe. The config explicitly selects FP32 recurrent state, and rounding the stored state every token can lose small updates indefinitely when decay is close to one. BF16 is particularly coarse for these updates; FP16 also adds range risk. Compression is not mathematically impossible, but needs a separate recurrent quantization research result. Half-state storage could save only 62.9 MB/token, ~2.5% of B's baseline traffic; FP8 state saves ~94.4 MB, ~3.8%, before scales and quantization work. This is a poor first trade.

## 4. Three concrete recipes and exact accounting

### 4.1 Precisely defined selector sets

Let:

```
R = 32,212,254,720 routed expert weights; active R/32 = 1,006,632,960
G =  1,006,632,960 large GDN weights
Q =    272,629,760 QSA q/k/v/o weights
H =    339,738,624 HC down/up weights
S =    125,829,120 shared expert linears
L =    508,559,360 LM-head weights
E =    508,559,360 embedding weights (lookup, BF16)
C =     63,403,136 all remaining trunk weights (BF16)
```

These sum to the 35,037,607,040 trunk parameters. The exact active-matrix/control total is `R/32+G+Q+H+S+L+C = 3,323,425,920`; the embedding contributes only a gathered row, not its full parameter count. C includes PLE dense weights, indexer, routers, GDN a/b, conv/norm and HC inject/norm. There is no unassigned trunk tensor.

| Rank/use | NVFP4 set | Row-scaled FP8 set | BF16 |
|---|---|---|---|
| **1. B: primary candidate** | R, G, Q, S | H, L | C, E, PLE table |
| **2. C: qualification baseline** | R | G, Q, H, S, L | C, E, PLE table |
| **3. A: maximum-speed candidate** | R, G, Q, H, S, L | None in trunk | C, E, PLE table |

NVFP4 uses one FP32 global scale per expert matrix and per dense matrix. Counts: routed `40*256*3=30,720`; GDN 90; QSA 40; HC 162; shared 120; head 1. BF16 controls have no quantization scales. FP8 row-scale counts are G 430,080; Q 112,640; H 684,288; S 122,880; L 248,320. These exact overheads are included below.

The uniform MTP policy has 805,306,368 NVFP4 expert values, 51,380,224 FP8 dense values and 1,938,176 BF16 controls. Its FP8 row scales take 175,104 bytes and 768 global NVFP4 scales take 3,072 bytes. Thus its resident payload is **508,419,584 bytes**; its active weight/scale payload per draft step is **69,587,552 bytes**, plus one 4,096-byte embedding row, the shared head, cache and activation traffic. MTP's FC-hidden weights are read once and reused over four HC streams in this bound.

### 4.2 Exact logical payload and short-context traffic

The table is an exact **compulsory-payload model**, not an assertion that all physical DRAM transactions equal these numbers. Weight payload includes BF16 controls and all quantization scales, even if some small tensors hit L2. Recurrent/history traffic assumes one read and write each step. The 8,192 B lookup term is embedding plus PLE rows. Logit/activation scratch traffic, cache reads/writes, padding and allocator overhead are separate.

| Quantity, bytes | A | B | C |
|---|---:|---:|---:|
| Resident trunk weights/scales, including BF16 embedding | 20,530,974,580 | 20,905,834,728 | 21,523,223,808 |
| Active trunk weights/scales per target step | 1,960,574,580 | 2,335,434,728 | 2,952,823,808 |
| FP32 state/history read+write | 132,317,184 | 132,317,184 | 132,317,184 |
| Embedding + PLE row payload | 8,192 | 8,192 | 8,192 |
| **Baseline bytes/target step** | **2,092,899,956** | **2,467,760,104** | **3,085,149,184** |
| **Resident text + BF16 PLE + MTP + 280 B hash metadata** | **62,000,311,948** | **62,375,172,096** | **62,992,561,176** |
| No-MTP ceiling at 230 GB/s | 109.90 tok/s | 93.20 tok/s | 74.55 tok/s |
| No-MTP ceiling at measured ~255 GB/s read roof | 121.84 tok/s | 103.33 tok/s | 82.65 tok/s |
| No-MTP sensitivity case at 260 GB/s | 124.23 tok/s | 105.36 tok/s | 84.28 tok/s |
| No-MTP ceiling at 273 GB/s specification | 130.44 tok/s | 110.63 tok/s | 88.49 tok/s |

Physical RAM must additionally budget allocator alignment, metadata, 66,158,592 B live state/history per stream, graph arenas/workspaces, cache capacity and speculative state snapshots. Vision, if kept BF16, adds **893,142,496 bytes**, with no ordinary text-decode traffic. No-MTP residency subtracts 508,419,584 B plus its cache/workspaces. A conservative eight-GB OS reserve and four-GB runtime/workspace reserve are budgeting choices, not measured requirements. Under a strict 128e9-byte total budget, B with those reserves, one FP16 trunk+MTP 1M cache and one live state uses about 98.80 GB before speculative snapshots; the FP8 cache version uses about 87.08 GB. The completed device inventory reports 128,453,013,504 B unified capacity; keep the OS/runtime reserve rather than treating every reported byte as allocatable model memory. The 255 GB/s column optimistically applies read bandwidth to all counted traffic; the profile measured a lower ~223 GB/s read/write copy rate, so a refined bound should add `weight_reads/BW_read + state_RW/BW_RW + other_stage_time`.

For exact serialized size use `align(x,a)=a*ceil(x/a)` and sum the explicit arrays in §5. BF16 controls are a packed, 16-byte-aligned slab; all listed large matrices' payload and FP8 scale arrays are multiples of 256 bytes. Global scalar arrays may need up to 255 B padding each. Manifest records, optional transform vectors and runtime scratch are not hidden in the payload totals. This separation is necessary to avoid claiming an “exact total RAM” before allocator/workspace choices exist.

### 4.3 Context-dependent traffic that must be added

At target history length T, the compulsory FP16 QSA KV read payload approaches 41,943,040 B/token after the sparse budget saturates; FP8 reduces this to 20,971,520 data bytes plus ~163,840 scale bytes for 2,048 selected tokens across 10 layers. Tail tokens and alignment add a small amount. Indexer block-key scans read `2,560*floor(T/4)` bytes, or about `640*T`, unless reuse/cache changes the physical traffic. Add KV writes, indexer scores and selection scratch as measured.

For example, B with FP16 KV reads at 32K has a payload bound of roughly 2.531 GB/token (~90.9 tok/s at 230 GB/s); at 1M it is about 3.181 GB/token (~72.3 tok/s), before indexer compute and scratch. A protected FP16 indexer still scans 671,088,640 B/token at 1M. Quantization does not make long-context decode context independent.

### 4.4 MTP model, acceptance and reuse assumptions

Let `m=k+1`, `u_m=1-(31/32)^m`, and `a=1+p1+p1*p2+...+p1*...*pk` for sequential conditional draft-acceptance probabilities. The illustrative `a` values are 1.75, 2.30 and 2.80 for k=1,2,3; they are independent assumptions, not all produced by a constant 0.75 acceptance. They include the target bonus token.

For each recipe use:

```
expert_resident = 18,119,393,280 + 122,880  # NVFP4 payload + global scales
D = active_trunk_weight_bytes - expert_resident/32
B_cycle ≈ D + expert_resident*u_m + 132,317,184
          + m*8,192
          + k*(69,587,552 + 4,096 + draft_head_bytes)
B_per_emitted = B_cycle/a
```

This is the optimistic short-context case: dense/head weights read once for all verify tokens, expert union deduplicated, state/history loaded/stored once per multi-token verify block, and enough scratch for correct rollback. Correct recurrence still performs each token's math. Temporal expert routes need not be independent; measure union sizes. With perfectly correlated routes expert cost is only one token's set; with disjoint routes it grows toward `m/32`. Running independent token-by-token GEMVs does not realize the D amortization.

| Recipe | k=1 full draft head, 230 GB/s | k=1 32K draft, 230 / 260 GB/s | k=2 32K draft, 230 GB/s | k=3 32K draft, 230 GB/s |
|---|---:|---:|---:|---:|
| A | 134.30 | 146.43 / 165.53 | 156.16 | 160.61 |
| B | 111.95 | 127.65 / 144.30 | 138.43 | 143.97 |
| C | 95.54 | 106.75 / 120.67 | 119.18 | 126.51 |

Units are ideal emitted tok/s. At the measured ~255 GB/s read roof the k=1 32K bounds are A 162.34, B 141.53 and C 118.35 tok/s; B's k=2/3 bounds are 153.48/159.62. These do not incorporate a measured acceptance rate. For B's k=1 32K case the arithmetic expected traffic is ~1,801,794,240 B/emitted token. If state/history is read/written separately for every verify token, add `k*132,317,184/a`; B's k=1 ceiling then falls to ~122.5 tok/s, before snapshots, cache and compute. Boundary snapshots needed for rejection recovery can add writes even in a fused verify kernel. A pointer swap cannot undo an in-place recurrent update unless a correct earlier state exists. Use intermediate snapshots, recomputation or a proven reversible scheme and measure its traffic.

Acceptance reduction can erase the apparent gain. For k=1 in B, this optimistic 32K cycle costs ~3.153 GB, so the byte-model break-even is `a > 3.153/2.468 ≈ 1.278`, or conditional acceptance above ~27.8%, before overhead. The full draft head raises that threshold. Use `a / measured_cycle_latency`, not a borrowed speedup percentage, to choose depth.

### 4.5 Expected quality: ordering and explicit admission gates

There is no defensible numeric Qwen4 PPL/KL prediction without weights and representative data. Expected risk ordering is **C < B < A**, with exceptions possible for a calibrated tensor. B is a candidate for approaching C, not a proven substitute. W4A4 prefill adds an independent error source to every recipe's NVFP4 matrices.

The following are proposed **acceptance targets**, deliberately not measured results or statistical confidence intervals:

| Recipe | Mean forward KL target, nats/token | Held-out ΔNLL target | PPL ratio implied by ΔNLL | Teacher-forced top-1 target |
|---|---:|---:|---:|---:|
| A, speed experiment | ≤0.030 | ≤0.030 | ≤exp(.030)=1.03045 | ≥95% |
| B, primary candidate | ≤0.010 | ≤0.010 | ≤exp(.010)=1.01005 | ≥97% |
| C, conservative reference quant | ≤0.005 | ≤0.005 | ≤exp(.005)=1.00501 | ≥98% |

Report actual results even if no recipe passes. KL does not determine ΔNLL on the evaluation corpus, and near-tied top-1 flips do not all have equal severity. Require per-domain results, tail KL and margin-conditioned disagreement, not just aggregate averages. “Ultra-safe” describes C's relative precision policy, not a guarantee of lossless quality or greedy equivalence. If C fails, use FP8 experts or selective BF16 recovery as the diagnostic reference before judging B.

## 5. Primary recipe's single-copy binary layout

### 5.1 Canonical matrix representation

Specify a custom container, `Q4GB10` v1, with little-endian integer fields, an explicit byte-order marker, model/revision/tokenizer hash, shape/order metadata, quantizer/calibration identifiers and per-region checksums. Store source-to-runtime head/row permutations explicitly. A manifest records original shape, stored padded shape, dtype, code/scale/global offsets, optional diagonal/rotation metadata, global-scale convention and norm-fold flags. Never infer these from a filename.

Each ordinary projection is logical row-major `[N,K]`, where K is input dimension. Each expert projection is an independent matrix, grouped as `[layer][expert][gate/up/down]`; gate/up ordering is explicit. Pack adjacent K elements:

```
Q[r*K/2 + j] = code[r,2*j] | (code[r,2*j+1] << 4)
```

Code arrays start at 256-byte alignment; row starts and 16-byte vector loads are aligned because the model's relevant K dimensions are multiples of 256. Global scales are a dense FP32 table; no 256-byte allocation per four-byte scalar. FP8 arrays are row-major bytes and FP32 row-scale arrays, both starting on 256-byte boundaries. Store all BF16 control arrays in one 16-byte-aligned slab with individual shape/offset records. Keep norms in their source form plus a manifest fold flag, or fold once with audited selectors; do not apply `1+weight` twice. PLE shards can form one logical row space with a shard-offset table rather than require another 40.96 GB concatenation.

Large NVFP4 matrices use **separate code and scale arrays**, not interleaved nine-byte or 36-byte GGML blocks. This avoids misaligned code rows and allows scale tiling independently of weight loads. There is no persistent BF16 expanded copy and no second decode-only weight pack. The offline file is streamed once into GPU-native allocations: `mmap` is a source-loading mechanism, not the hot weight allocator. With B, serving all its baseline traffic through a 165 GB/s ATS/managed path would lower the simple ceiling from ~103.3 to ~66.9 tok/s. That allocation penalty dwarfs MXFP4's scale-byte saving.

For a reproducible **exact v1 file size**, fix the header at 256 bytes and each tensor record at 256 bytes. All integer fields are little endian. Header offsets are: magic[8] at 0; u32 version/header-size/record-size/record-count at 8/12/16/20; u64 file-size/record-table-offset/data-offset at 24/32/40; SHA256 model-revision/tokenizer/record-table digests at 48/80/112; u32 recipe-id/flags at 144/148; calibration digest at 152; reserved zero bytes through 255. Record-table offset is 256. Digest definitions and algorithm versions are part of v1, not implementation-dependent strings.

Each record contains: NUL-terminated UTF-8 name[96] at 0; u32 dtype/rank at 96/100; four u64 logical dimensions at 104; four u64 stored dimensions at 136; u64 data-offset/data-length at 168/176; block-scale offset/length at 184/192; global-or-row-scale offset/length at 200/208; transform-metadata offset/length at 216/224; u32 flags/CRC32 at 232/236; 16 reserved zero bytes at 240. Offsets are absolute file byte offsets, absent regions use zero, and expert-array records have rank three `[E,N,K]` with independently contiguous code/scale slices per expert. Define dtype ids BF16=1, NVFP4=2, FP8-row=3, I64=4; define flag bits for norm folding, head permutation and transform presence. Reject unknown flags or incompatible versions. The CRC covers the record's data, block scales and global/row scales in that order. The record's scale-length, rank and dtype determine scalar-versus-row scale interpretation; a grouped expert has E global scalars.

Drop the 333 vision records, merge 128 PLE shards into one logical table record, and split each of 41 expert gate/up records into gate and up. That produces `1466-333-127+41 = 1047` records, so header plus records is **268,288 bytes**. The longest source tensor name is 81 bytes and fits the name field; reject oversized future names. Keep optional transforms absent in the base format described here.

Serialize in deterministic record-name order within these regions: BF16 embedding/PLE arrays; all NVFP4 code/block-scale and FP8 data/row-scale arrays (each 256-byte aligned); one packed BF16 control slab (each tensor 16-byte aligned, slab start/end 256 aligned); one packed FP32 NVFP4-global table (end rounded to 256); then the three I64 hash arrays, each 16 aligned, with the whole I64 region rounded to 256. Every selected large matrix array already has a multiple-of-256 size. The I64 values occupy 280 logical bytes but this region takes 512 including inter-array/end padding. The combined trunk+MTP global table adds 140/24/0 padding bytes for A/B/C respectively. Under exactly this no-transform, text+MTP, no-vision specification, the final files are **A 62,000,580,608 B; B 62,375,440,640 B; C 62,992,829,696 B**. These are engineering-spec file sizes, not existing generated artifacts. GPU RAM includes resident arrays plus implementation-chosen pointer tables/workspaces; a file mapping must not create another permanent physical weight copy.

### 5.2 Exact scale swizzle

Choose `Np=align(N,128)`, `Kp=align(K,64)`, `J=Kp/16`. Store one positive E4M3 scale per logical `[r,j]`. Its offset is:

```c
// r < Np, j < J; tile is 128 output rows x 4 scale columns.
uint64_t tile = ((uint64_t)(r / 128) * (J / 4) + j / 4) * 512;
uint64_t in_tile = (r % 32) * 16 + ((r % 128) / 32) * 4 + j % 4;
uint64_t scale_offset = tile + in_tile;
```

Array length is `Np*J` bytes. Codes use `Np*Kp/2` bytes, zero padded; fill padded scale entries with zero. These tensor dimensions already meet N/K padding requirements for all recipe-selected matrices, including the 248,320-row head; `248320 % 128 == 0`. Never apply the matrix's logical transpose to the scale array.

This scale-address mapping is the chosen cuBLASLt-compatible contract, based on the [CUDA 13.0 documented 128×4 scale tiles](https://docs.nvidia.com/cuda/archive/13.0.0/pdf/CUBLAS_Library.pdf#page=195). It intentionally makes four neighbouring scales of one row adjacent inside a tile, but a long row's scale groups are separated by 512-byte tile strides. A GEMV kernel must assign rows/K tiles so neighbouring lanes or warps share these scale sectors; using a warp per isolated row can over-fetch scales. Stage scale tiles or distribute warps across adjacent rows. Verify actual sectors/read bytes before treating 0.5625 B/weight as achieved traffic.

A scalar decode reader can address the same swizzled scales directly. A custom prefill kernel stages data and scale tiles into MMA fragment order. The global-memory layout is not the register fragment map, and need not equal a CUTLASS-private packed layout. Reject any implementation that requires permanent repacking of the full code buffer to use a chosen library kernel.

### 5.3 cuBLASLt operation without a weight transpose or duplicate

For `Y = X * W^T`, with X row-major `[T,K]` and W row-major `[N,K]`, invoke column-major output `Y^T=[N,T]`:

```
A storage = W, described column-major [K,N], lda=K, op(A)=T
B storage = X, described column-major [K,T], ldb=K, op(B)=N
D storage = Y^T, column-major [N,T], ldd=N
M=N, N=T, K=K
```

Thus the required TN operation consumes the original row-major W bytes. Use `CUDA_R_4F_E2M1` for A/B, `CUBLAS_COMPUTE_32F`, BF16 or FP32 output, and `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3` for both block-scale modes. Set A/B scale pointers to the swizzled arrays. With this report's dequantization convention, alpha is `g_W*g_X`, beta zero. Do not also multiply that factor into the stored block scales or the output a second time. CUDA 13.0's [cuBLASLt FP4 requirements](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cublasltmatmul) specify TN, scaling mode and alignment; NVIDIA's [FP4 sample](https://github.com/NVIDIA/CUDALibrarySamples/blob/main/cuBLASLt/LtNvfp4Matmul/sample_cublasLt_LtNvfp4Matmul.cu) demonstrates the relevant descriptor/pointer setup.

X must be dynamically quantized to adjacent-nibble NVFP4 with its own block scales. Pad short/tail prefill activation rows and scale tiles as required by the selected algorithm, or use a custom MMA/fallback path. For T=1 decode and T=2..4 verification, prefer custom weight-reusing W4A16/FP32 kernels. This avoids activation-FP4 prefill error in verification and makes low-M scheduling explicit.

Per-expert global scales differ. A single uniform-alpha strided batched GEMM cannot blindly consume them. Either dispatch expert matrices with their own alpha, use a supported grouped API with per-problem alpha, or use a custom grouped MMA epilogue that applies each expert's factor. Fusing gate/up with different globals similarly needs branch-specific output factors. This does not require duplicating weights.

For FP8 H/L matrices, the same storage reinterpretation works. Quantize W rows as `W_hat[r,k]=g_r*fp8(code)`. An ordinary FP8 product yields unscaled row results; apply `g_r*g_X` along output row r, preferably fused into the next consumer. This does not depend on SM12x outer-vector scale-mode support.

### 5.4 Acceptance tests for the storage contract

Before quantizing 35B weights, create one small CPU-authored matrix with unique row/K-block scales and all 16 FP4 codes. For every matrix family, verify: scalar CPU decode, custom GEMV, tiled W4A16 prefill, native FP4 MMA and cuBLASLt all use the same bytes. Compare the native FP4 path against a reference using **the same quantized activation values** so layout bugs are not confused with activation error. Test multiple scale tiles, first/last rows, tails, K=256/512/2048/4096/8192, T=1/2/4/32/128 and expert slicing. Ensure checksums of resident code/scale buffers do not change between paths. Native Tensor Core FP32 accumulation may differ in reduction order; use scale-aware numerical tolerances and inspect maximum/tail error rather than require bitwise GEMM equality.

## 6. Offline quantizer engineering specification

### 6.1 Dependency-light streaming converter

Use Python 3 standard library for `json`, `struct`, `mmap`, shard/header parsing and orchestration. Use one standalone CUDA/C++ executable compiled by installed nvcc for BF16 conversion, statistics, NVFP4/FP8 quantization and optional transforms. No torch/numpy/safetensors Python dependency is necessary. Python parses each safetensors file's 8-byte little-endian header length and JSON tensor metadata, validates dtype/shape/offsets and sends bounded tensor slices to the helper. It must not import or execute the model repository's remote code to parse weights.

Read source shards sequentially. Bypass numeric quantization for BF16 PLE, embeddings and control tensors; copy/stream them directly into their output regions or reference immutable resident PLE shards. Split expert gate/up and reorder GDN heads only according to audited source metadata. Limit BF16 staging to ~1–4 GB and FP32 scratch to a small tile; never materialize the entire 113.65 GB source plus a second expanded model in 128 GB RAM. On unified RAM, GPU allocations and CPU staging share the same physical capacity.

The converter is specified here, not implemented or run in this task. It cannot truthfully be promised to finish in a few minutes before source disk throughput, quantizer throughput and availability of local shards are known. A rough I/O lower bound for reading 113.65 GB and writing ~62.38 GB is ~59 seconds at an ideal aggregate 3 GB/s; at 1 GB/s it is ~176 seconds, before computation, checksum cost, file-system overhead or rereads. Multi-pass scale search and activation calibration increase that time. A few-minute **weight-only** conversion is plausible; full representative calibration plus repeated model evaluation is a separate workload.

### 6.2 Exact NVFP4 numerical algorithm

For each logical matrix (each expert projection separately):

1. Read BF16 values as FP32, reject nonfinite source data, and apply only audited norm/head/row transforms. Optional branch-local rotation or diagonal scaling happens before selecting quantization scales.
2. Initial global multiplier: `g = amax(W)/(6*448)` for nonzero matrices. For an all-zero matrix set `g=1`, codes zero, scales zero. Keep g in FP32. Compare this max-safe g to a small **matrix-global** MSE grid if outlier statistics justify it, accounting for saturation in the complete score. g remains one scalar, so binary compatibility is unchanged.
3. For each contiguous K block of 16, let `a=max(abs(w_i))`. If a=0, emit zero codes/scales. Otherwise search candidate **stored E4M3 codes** near `(a/6)/g` and `(a/4)/g`, their neighbours, and clipped initial scales such as `c*a/6` for `c in {0.70,0.80,0.90,1.00,1.10,1.25,1.50}` after division by g. Deduplicate and include positive finite values only. A 16–32-candidate fast mode is an approximate MSE search, not an exact optimizer.
4. Exact mode: enumerate E4M3 positive finite codes `1..126`. For each scale `s`, quantize `w_i/(g*s)` with nearest-even E2M1 saturated finite conversion and compute `sum_i (w_i-g*s*q_i)^2` in FP32 or FP64. Select minimum error; tie-break by lower scale code and then canonical positive zero. The candidate must use the **same rounded scale** for code assignment and error. This is the exact minimum over scale codes for fixed g and independent nearest-code rounding.
5. Activation-aware mode replaces SSE with `sum_i h_i*(w_i-g*s*q_i)^2`, `h_i=E[x_i^2]`, collected on held-out calibration inputs. This diagonal objective approximates output error; it does not capture off-diagonal activation covariance. Validate with actual projection outputs. Exactness then refers only to the enumerated diagonal objective, not model loss.
6. Pack adjacent nibbles and write each scale directly at §5.2's offset. Record total/percentile reconstruction error, zero/maximum-code fractions, clipped-value counts and per-row outliers. Compare a CPU reference on random and adversarial blocks, including ties, tiny scales and signed zero.

The eight positive FP4 levels have midpoint thresholds `.25,.75,1.25,1.75,2.5,3.5,5`; native nearest-even handles exact ties, but a CPU encoder must explicitly reproduce tie parity. Do not use a naive threshold encoder whose tie policy differs from CUDA.

Fast mode can load one block once and keep it in registers while evaluating candidates; select the winning code and write once. Full 126-code search is useful for calibration/sensitivity samples and as an oracle, then compare the fast grid's excess error. If fast mode frequently misses meaningful improvements, use exact search for sensitive dense matrices. FP8 row quantization uses `g_r=amax(row)/448`, nearest finite E4M3 values, with optional calibration-selected clipping; zero rows use `g_r=1` and zero data. Because FP8 scaling overhead is included, row-scale safety does not require pretending it costs exactly 1 B/weight.

### 6.3 Calibration sequence

First produce C with weight-only scales and verify graph parity/quality. Capture representative branch-input moments and selected activation samples in a streaming manner, without storing every layer's full activations. Train/calibration split and evaluation split must be disjoint; include prose, code, math, tool syntax, multilingual text and long-context examples. Gather enough routed tokens per expert or explicitly mark missing coverage. Calibrate GDN with continuous long sequences rather than resetting state every short sample.

Next create B with weight MSE search only, then evaluate one optional transform at a time: diagonal scaling; then branch-local RHT for the worst tensors. Do not pile all transforms into one untraceable recipe. Preserve source BF16 tensors on disk for re-quantization, not as a second resident model. The primary byte/performance tables represent **no optional runtime rotations or diagonal vectors**; enabling them creates a new measured variant with explicit overhead.

## 7. Empirical verification plan before locking a recipe

This plan is future work requiring authorized access to real local weights and the immutable benchmark harness; no such results are claimed here. Apply the measurement discipline in the local inference optimisation skill and its ceiling methodology. The user restriction to one report overrides that skill's suggestion to create extra logs during this research task.

### 7.1 Establish the correct BF16 oracle first

Pin model revision/shard hashes, tokenizer, config, engine/kernel revisions and CUDA/library versions. Confirm embedding/PLE hashing and EOS resets; norm `1+weight` folding; GDN value-head pairing; sigmoid output gating; QSA interleaved q/gate layout; sparse tie-breaking; top-8 renormalization; and MTP FC/HC semantics. The local Qwen CUDA implementation and converter are references, not substitutes for BF16 source-model parity.

The BF16 full model plus resident PLE is large; evaluate sequentially, not by simultaneously loading BF16 and quantized full models. If necessary use exact BF16 PLE row gathers from a prefaulted mapping for the oracle and stream small reference outputs. Do not evade the 128 GB limit by paging unpredictably during a timing run. Stream evaluation logits/distribution statistics in blocks; one FP32 full-vocabulary logit vector is already 993,280 bytes, so retaining every token's logits is expensive.

### 7.2 Separate weight error from activation error and backend error

Use the following controlled comparisons:

1. Source BF16 graph versus quantized weights reconstructed into the reference computation, with unchanged activation/state precision: isolates weight quantization.
2. Custom W4A16 GEMV/prefill versus that reconstructed-weight graph: isolates kernel/layout/reduction error.
3. Native W4A4 prefill versus a reference that explicitly uses the same quantized activation values: isolates implementation correctness.
4. End-to-end W4A4 prefill plus W4A16 decode versus the original BF16 model: measures actual served quality.
5. Chunk sizes 1/32/128/2048/4096 and repeated prefill/decode transitions: catches recurrent/cache discrepancies. Quantized prefill and decode need not have identical logits; bound their drift explicitly.

The local ds4 MXFP4 implementation deliberately uses Q8 activations in its routed-expert MMQ/MMVQ paths and warns about FP4 activation accuracy. Its four-bit checkpoint support is not proof of native NVFP4 W4A4 quality. Its MXFP4 parity test and staged-kernel test provide useful test structure, but use a different pack from §5.

### 7.3 Sensitivity sweep and held-out metrics

Start with 32–64 disjoint calibration sequences of 2K–8K tokens for screening, plus longer GDN trajectories; scale up to ~0.5–1M calibration tokens if expert coverage requires it. Evaluate at least ~100K held-out tokens across separate prose/code/math/multilingual/tool domains; report confidence intervals by resampling sequences. These are practical sample-budget suggestions, not claims that a fixed token count guarantees coverage.

Run single-family and selected per-layer ablations from C: GDN qkv, z, out; QSA q, k, v, o; HC down/up; shared gate/up/down; head alone. Test error amplification on continuous state, not just projection MSE. Rank promotions by held-out quality recovered per added **active** byte and per resident byte. If B fails, promote the worst tensors until it passes or choose C. Only then test A's head/HC reductions. Include an FP8-expert diagnostic if C itself regresses.

For a fixed teacher-forced token stream, compute:

```
p = softmax(logits_BF16), q = softmax(logits_candidate)
forward_KL = sum_v p_v * (log(p_v)-log(q_v))
NLL = -log(q[next_ground_truth_token])
PPL_ratio = exp(mean(NLL_candidate)-mean(NLL_BF16))
```

Use stable FP32/FP64 log-sum-exp and the **entire 248,320-token vocabulary**, not top-k renormalization. Report mean, p95/p99 and worst sequence KL; top-1 and top-5 overlap; logit RMSE/cosine; margin-bucketed top-1 disagreements; ΔNLL/PPL by domain. Keep generation drift/quality separate from teacher-forced agreement. Report routing-set agreement, expert occupancy, HC gate error and QSA block-selection overlap alongside end metrics.

### 7.4 Long-context and recurrent qualification

Test needle retrieval at 4K, 32K, 128K and, within the intended RAM/service limit, approximately half and full 1M context. Use multiple seeds and needles at early/middle/late positions, exact random code strings, distractors, near-duplicate keys, multi-needle joins and code/multilingual payloads. Compare A/B/C to the BF16 oracle or a sequentially produced reference; an architecture failure in BF16 must not be attributed to quantization.

For GDN, teacher-force continuous sequences while sampling state norms, relative state error and output error at exponentially spaced positions. Include repetitive inputs, long low-entropy spans, abrupt topic changes, decay-near-one heads and small-update regimes. For QSA, test exactly around the sparse transition and top-512 score ties; for KV, separately evaluate FP16 versus FP8 K and V. Require no new nonfinite values, runaway loops or deterministic needle failures attributable to quantization.

### 7.5 Speculative correctness and performance qualification

For each accepted quant recipe, compare no-MTP against k=1/2/3 using full and 32K draft heads. Greedy output must agree with the **same quantized target** except explicitly inspected numerical ties; for stochastic decoding test the correct acceptance/residual implementation and distributional equivalence. Force reject at each draft depth and compare restored GDN/conv/PLE histories, KV lengths, indexer summaries and next logits to a clean target replay. A rejected token's PLE hash history must not leak into committed state.

Serialize GPU tests with the profiler/other agents, use an idle fixed-power host and ≥6 warm timing samples, and interleave control/candidate/control. Record clocks, temperature, actual read bandwidth, dram sectors, register spills, stage latency, accepted tokens/cycle and peak unified residency. Use true tokenizer output counts, not streamed chunk counts. Measure short/32K/128K/target-max context, prefill 4K/32K and selected concurrency. Report achieved speed as a fraction of the updated **measured** roofline, including cache/indexer and rollback traffic. Never multiply a theoretical bandwidth ratio by another paper's MTP speedup.

## 8. Implementation priorities and unresolved facts

1. Prove the single-copy adjacent-nibble + swizzled-scale contract on small matrices with the installed CUDA 13.0 stack. Check actual FP4 heuristics on every family; fall back to custom SM12x MMA/tiled dequantization when unavailable.
2. Bring up C as the numerical/engineering baseline with FP32 state, resident BF16 PLE and protected indexer/router/control tensors.
3. Implement MSE NVFP4 quantization and compare B to C under continuous GDN and long sparse attention. B's head/HC FP8 protection is deliberate; promote individual GDN/QSA tensors if the gates demand it.
4. Optimize vectorized decode, expert fusion and low-M weight reuse. Only then judge whether native W4A4 prefill, RHT, a smaller head or sub-four-bit experts pay for their quality/engineering cost.
5. Lock a recipe only after quality, long-context, speculative rollback and measured full-flow speed all pass. Publish measured KL/PPL/acceptance rather than the admission targets in §4.5.

Resolved by the hardware profiler: native NVFP4/FP8 instructions, ~255 GB/s GPU-allocation streaming reads, large GEMM throughput, the INT4 lowering caveat and tested MXFP4 cuBLASLt failure. Remaining unknowns are algorithm coverage on this model's exact shapes, nonuniform-scale layout correctness, real weight/activation distributions, Qwen4 tensor sensitivity, W4A4 prefill drift, actual expert-union sizes and MTP acceptance by domain. None is safely inferable from format names or theoretical TFLOPS.
