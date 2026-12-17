# NVIDIA Hyperflare Deep Research Report — SM121 / GB10 / Qwen4-35B-A3B Optimization Blueprint

> **Scope**: Exhaustive engineering extraction from NVIDIA's local inference stack cloned under `refs/hyperflare-inference/` and mapped directly onto our standalone C/CUDA `Qwen/Qwen4-35B-A3B` engine ([src/models/qwen4/qwen4_kernels.h](../src/models/qwen4/qwen4_kernels.h), [src/models/qwen4/qwen4_engine.cu](../src/models/qwen4/qwen4_engine.cu)) running on DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2 @ 2.25 TB/s, 255–259 GB/s LPDDR5X unified RAM, CUDA 13.0).

---

## 1. Repository Map & Architectural Fit

Hyperflare is a 3-repository stack, all cloned strictly inside `refs/hyperflare-inference/`:

| Component | Local Path | Role |
|---|---|---|
| **Hyperflare Runtime** (`NVIDIA/hyperflare-inference`) | `refs/hyperflare-inference/` | Rust (`helios`, `heliopause`, `eos`, `flare-cli`) + Python (`ignition`) serving engine, VMM allocator, `io_uring` storage, MTP/CUDA-Graph scheduler, GPU sampling. |
| **Hyperflare Recipes** (`local-inference-lab/hyperflare-recipes`) | `refs/hyperflare-inference/_ext/hyperflare-recipes/` | Model recipes. **Contains `recipes/qwen38/`**, whose architecture is an **exact match** to Qwen4-35B-A3B (`H=2048`, `256` routed experts, `top_k=8`, `I=512`, shared expert, 4-stream HyperConnections, 30 GDN + 10 QSA hybrid layers, PLE, MTP). |
| **b12x Blackwell Kernels** (`local-inference-lab/flashinfer`, `b12x`) | `refs/hyperflare-inference/_ext/flashinfer/flashinfer/experimental/b12x/` | Native SM120/SM121 (`sm_120a`/`sm_121a`) CuTe/PTX kernels: NVFP4/MXFP8/BF16 Tensor-Core GEMV, micro/fused/W4A16/W4A4 MoE, DSMEM-cluster GDN decode/verify/recovery, WY GDN prefill, QSA Tensor-Core indexer & sparse GQA, `io_uring`+`O_DIRECT` weight loader. |

Every technique below is cited with exact `file:line` paths inside `refs/hyperflare-inference/`.

---

## 2. Deep Technical Extraction by Subsystem

### 2.1 SM121 / GB10 / DGX Spark Specific Code Paths & Hardware Hazards

1. **SM121 Multi-Wave DSMEM Cluster Split-K (48-SM Sweet Spot)**
   - **Refs**: `b12x/_lib/utils/dsmem.py:247-278, 352-450`; `b12x/_lib/intrinsics/dsmem.py:26-111`; `b12x/gemm/bf16_gemv/_tensor_core.py:422-470`.
   - **Mechanism**: For `split_k ∈ {2, 4}`, CTAs launch in a 1D cluster `cluster=(1, split_k, 1)`. Partial FP32 accumulators are reduced directly across peer CTA shared memory via `mapa.shared::cluster` + `ld.shared::cluster.v4.f32` (`dsmem.py:26-111`) with cluster barriers (`barrier.cluster.arrive/wait`), eliminating BOTH global partial buffers and atomic/flag-zero traffic.
   - **GB10-Specific Policy (`dsmem.py:247-278, 391-409`)**:
     - On SM120 (RTX 5090 / PRO 6000, large SM count), `b12x` caps auto-DSMEM to `<= 1` cluster wave.
     - On **SM121 (GB10, 48 SMs)**, `b12x` **explicitly enables multi-wave automatic DSMEM** because 48 SMs puts almost every split-K decode GEMV above 1 wave, and DSMEM still beats global split-K on LPDDR5X!
     - **Hard constraints discovered empirically by NVIDIA**:
       - `split_k == 8` **regresses** on SM121/SM120 (crosses 8-SM GPC cluster barrier boundary) — restrict DSMEM clusters strictly to `split_k ∈ {2, 4}`.
       - Multi-N-tile CTAs (`n_tiles > 1`) regress under DSMEM due to 2× register pressure.

2. **SM120/SM121 TMA + `mma.sync` Generic-Proxy Fence Hazard (Correctness Critical)**
   - **Refs**: `b12x/_lib/pipeline.py:3-15, 97-106, 148-163`.
   - **Hazard**: Unlike Hopper `wgmma`, SM12x uses `mma.sync` fed by generic-proxy `LDSM`/`LDS`, while TMA writes SMEM via the async proxy. Without an explicit `fence.proxy.async.shared::cta` (`__fence_proxy_async_shared_cta` / `cute.arch.fence_view_async_shared`) **before** consumer `mbarrier.arrive`, `ptxas` hoists `SYNCS.ARRIVE` above in-flight `LDSM`/`LDS` and the next TMA stage overwrites SMEM while it is still being read. Any TMA kernel we add on GB10 MUST emit this fence before every consumer stage release.

3. **Programmatic Dependent Launch (PDL) Coherent-Load Rule**
   - **Refs**: `b12x/_lib/utils/pdl.py:45-76`; `b12x/gemm/blockscaled/_nvfp4_tc_gemv.py:869-878`.
   - **Mechanism**: SM121 supports `griddepcontrol.launch_dependents` (producer) and `griddepcontrol.wait` (`ACQBULK`, consumer) to overlap kernel tail epilogues with dependent kernel grid launch + weight prefetch.
   - **Hazard**: A consumer using PDL **must** load dependent activations with coherent `ld.global` (NOT `ld.global.nc`). Using `.nc` lets `ptxas` emit `LDG.E.CONSTANT` and hoist activation loads *above* `ACQBULK`, reading stale data.

4. **GB10 Unified Memory Allocator, Page-Cache Eviction & THP Compaction Guard**
   - **Refs**: `heliopause/src/allocator.rs:479-495, 675-696`; `helios/src/cuda.rs:552-557`; `ignition/preparation/host_memory.py:131-139, 222-237`; `eos/src/unix.rs:570-715`; `flare-cli/src/doctor/spark.rs`.
   - **Findings**:
     - Allocates all weight/KV/scratch pools via native GPU CUDA VMM (`cuMemAddressReserve` + `cuMemCreate(CU_MEM_LOCATION_TYPE_DEVICE)` + `cuMemMap`), **never** `cudaMallocManaged` (confirms our `docs/hardware_profile.md`: 255–259 GB/s vs 162–170 GB/s).
     - Clears `gpuDirectRDMACapable` whenever `CU_DEVICE_ATTRIBUTE_INTEGRATED != 0` (`allocator.rs:489-495`), and gracefully handles `CU_MEM_LOCATION_TYPE_HOST_NUMA` returning `INVALID_VALUE`/`NOT_SUPPORTED` on integrated GPUs (`cuda.rs:552-557`).
     - On unified-RAM Linux (DGX Spark), `cudaMemGetInfo` under-reports free memory because Linux file page cache holds recently read checkpoints. Hyperflare reads `/proc/meminfo` `MemAvailable` AND calls `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` immediately after reading checkpoint files (`host_memory.py:222-237`).
     - Before populating large host buffers (e.g., PLE), `eos/src/unix.rs:570-715` checks `/sys/kernel/mm/transparent_hugepage/{enabled,defrag}`, `/proc/buddyinfo`, and `/proc/vmstat` (`compact_stall`) so `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` does not stall in Linux kernel memory compaction.

---

### 2.2 NVFP4 / FP8 / BF16 Decode TC-GEMV & Prefill GEMM Kernels

This is the **single highest-impact kernel delta** versus our current `src/qwen4_kernels.cuh`.

1. **Lossless W4A16 BF16 Tensor-Core Decode GEMV (`_nvfp4_tc_gemv.py`)**
   - **Refs**: `b12x/gemm/blockscaled/_nvfp4_tc_gemv.py:1-28, 198-270, 344-358, 595-687, 740-745, 822-1200`; `b12x/_lib/intrinsics/mma.py:27-75`.
   - **Core Mathematical Insight**: Every finite `E2M1` value (1-bit mantissa) × `E4M3` block scale (3-bit mantissa) product is **100% exact in BF16** (7-bit mantissa, 8-bit exponent) — zero precision loss!
   - **Native SM120/SM121 PTX Dequantization**:
     - `_e4m3x4_to_bf16x2_quad_sm120` (`_nvfp4_tc_gemv.py:198-225`): Reads **4 consecutive E4M3 scales in ONE 32-bit `ld.global.nc.u32`** directly from `F8_128x4` swizzled layout (`_f8_128x4_offset`, lines 595–602). Because `chunk_k = 256` makes the scale-group index `g0` 4-aligned, 4 scales per row sit in 4 contiguous bytes inside the `128×4` tile, and 32 threads read **perfectly coalesced 128-byte sectors** with **zero sector over-fetch**! Unpacks via 2× `cvt.rn.bf16x2.e4m3x2` + 4× `prmt.b32` (`0x1010`/`0x3232`).
     - `_e2m1x8_scaled_to_bf16x2x4_sm120` (`_nvfp4_tc_gemv.py:229-270`): Unpacks 8 FP4 nibbles + multiplies by BF16 scale in **4× `cvt.rn.bf16x2.e2m1x2` + 4× `mul.bf16x2`**.
   - **256-Bit Vectorized Streaming Loads + L2 Retention Heuristic**:
     - Uses **256-bit `ld.global.nc.L2::evict_first.v8.b32`** (`_nvfp4_tc_gemv.py:344-358, 650-651`) whenever the row is 32-byte aligned and `chunk_k=256` (2× wider than our 128-bit `v4.u32`!).
     - **L2 Cache Retention Policy (`_nvfp4_tc_gemv.py:740-745`)**: Only enables `L2::evict_first` when `M > 16` or matrix payload `>= 16 MiB`! Smaller dense matrices (attention projections, GDN projections, HC weights, shared expert) stay warm in GB10's 24 MiB L2 across MTP verify steps / layers. *(Our engine currently forces `ld.global.cs` evict-first on EVERY matrix regardless of size!)*
   - **Weights-as-A / Tokens-as-B Tensor-Core Mapping (`m16n8k16`)**:
     - Feeds 16 output rows (`N`) as MMA operand **A**, and up to **8 tokens (`T=1..8`)** as BF16 MMA operand **B** into `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`_lib/intrinsics/mma.py:27-75`).
     - **Huge win for MTP (`T=2..4`)**: Normal decode (`T=1`) AND MTP verification (`T=2..4`) execute in the **exact same single Tensor Core instruction** — zero inner token loop, weights read **ONCE** from DRAM across all verify tokens!
     - **Two CTA Modes**:
       - `n_per_cta ∈ {16, 32}` (K-warp mode): **Zero `__syncthreads()` inside the K-loop** — best for skinny-N matrices (`N=32..512`) and large-vocab `lm_head` at `M<=8`.
       - `n_per_cta == 64` (4-N-warp mode): Stages BF16 activations in 2-stage double-buffered SMEM, cutting L2 activation traffic 4× for `M=1..32`.
   - **Single-Launch Self-Clearing Split-K (`_nvfp4_tc_gemv.py:996-1058`)**:
     - Each split-K CTA writes FP32 partials with `st.global.wb.v4.f32`, then increments an N-tile arrival counter with `atom.acq_rel.gpu.global.add.u32`.
     - The last arriving CTA (`arrived == split_k - 1`) reduces partials via `ld.global.cg.v4.f32`, writes final BF16 output, and **self-resets the flag to 0** via `st.global.release.gpu.u32`.
     - Result: **Zero second reduction kernel, zero `cudaMemsetAsync` on counters, 100% CUDA-Graph capture safe!** (And for `split_k ∈ {2, 4}`, SM121 DSMEM cluster reduction eliminates the global partial buffer entirely.)
   - **Direct Generalization to `FP8_ROW` & `BF16`**:
     - `b12x/gemm/blockscaled/_mxfp8_tc_gemv.py:1-350` and `b12x/gemm/bf16_gemv/_tensor_core.py:182-470` apply the exact same `m16n8k16` + DSMEM/single-launch split-K pattern to FP8 (`cvt.rn.bf16x2.e4m3x2`, row scale applied once in epilogue) and BF16.
     - Directly eliminates our severe under-occupancy on GB10's 48 SMs for skinny-N layers (`hc_inject` N=4, `gdn_a/b` N=32, `hc_down` N=256, `qsa_k/v` N=512) and cuts activation traffic 2× (BF16 vs FP32).

2. **Prefill GEMM: Eliminate Separate Dequant-to-BF16 DRAM Round-Trip**
   - **Refs**: `b12x/_lib/dense_gemm/kernel.py:104-250`.
   - **Mechanism**: Warp-specialized SM120/SM121 GEMM (`256 MMA + 32 DMA = 288 threads`, fenced `PipelineTmaAsync`) running native `MmaMXF4NVF4Op` (`m16n8k64`, `atom_layout=(4,2,1)`), `MXFP8`, or fused TMA W4A16 (`weight_only="nvfp4"`).
   - **Compare to our engine**: In `src/qwen4_engine.cu:321-350`, `linear_forward_bf16_cublas` launches `dequant_nvfp4_to_bf16_kernel` to write a full `[tile_n, K]` BF16 tile to DRAM, then `cublasGemmEx` reads that BF16 tile back from DRAM! On GB10, our own `docs/hardware_profile.md` already measured **cuBLASLt native NVFP4 at 333–369 TFLOPS** and **cuBLASLt FP8 at 190–212 TFLOPS** (vs ~110 TFLOPS BF16). Switching prefill linear projections to native cuBLASLt FP8/NVFP4 (with on-the-fly activation quantization) eliminates BOTH the DRAM dequant round-trip AND doubles/triples prefill compute throughput.

---

### 2.3 MoE Routing, Fused Decode & Grouped Expert Kernels

Hyperflare's `recipes/qwen38/moe.py` and `b12x/moe/` were literally co-designed for our exact `H=2048, I=512, E=256, top_k=8` geometry.

1. **Dual-ILP Fused Gate+Up FP4 Dot (`fp4_dot8_dual_sum`)**
   - **Refs**: `b12x/_lib/intrinsics/dot.py:350-456`.
   - **Mechanism**: Computes `up` and `gate` dot products **simultaneously** against the **same 8 `f16x2` activation registers** in a single inline PTX block using two interleaved `fma.rn.f16x2` chains (2× ILP, half the activation loads, half the epilogue ops).
   - **Delta vs our code**: `src/qwen4_kernels.cuh:1362-1363` calls `warp_row_dot_multi` sequentially for `gate` and then again for `up`, reading `x` twice with zero dual-chain ILP.

2. **Micro / Fused W4A16 Small-M Decode MoE (`T <= 4` on SM121)**
   - **Refs**: `_ext/flashinfer/docs/sm120_w4a16_decode.md:1-60`; `b12x/moe/_shared/kernels/micro/{kernel.py,config.py,sync.py,arithmetic.py}`; `b12x/moe/_shared/kernels/w4a16/kernel/{direct.py,fused.py}`; `b12x/moe/_shared/kernels/tiny_decode.py:1-250`.
   - **Benchmarked Speedup on Our Exact Shape (`H=2048, I=512`)**: **1.89–2.57× faster** than baseline MoE (`sm120_w4a16_decode.md:3-8`), targeting `T <= 4` on SM121 (`T <= 8` on SM120).
   - **Key Techniques**:
     - Caches BF16/FP16 input activations `x` in SMEM with `+1` padded stride to eliminate bank conflicts (`micro/config.py:154`).
     - **Single-Launch Fused FC1+SwiGLU+FC2** (`micro/sync.py:15-43`, `_token_publish_fc1_ready` / `_token_wait_fc1_ready`): FC1 CTAs publish per-token completion counters in global memory (`st.release` / `atom.acq_rel`), and FC2 waves consume the SwiGLU intermediate immediately without returning to the host or splitting into a second kernel launch.
     - **Direct-Route + Atomic/Reduced BF16 Epilogue** (`w4a16/kernel/fused.py`, `tc_decode_fused_sum`): Skips route-sorting overhead completely at `T=1`, writing weighted `top_k=8` expert outputs directly into a zeroed accumulator or fused per-token reduction.

3. **Single-Kernel Route Packing & Expert Deduplication for MTP Verify (`T=2..4`) and Prefill**
   - **Refs**: `b12x/moe/_shared/kernels/w4a16/route_pack.py:34-106`.
   - **Mechanism**: For `T * top_k <= 512` (covers up to **`T = 64`** for Qwen4's `top_k = 8`, including MTP verify `T = 2..4` and short prefills!): `_pack_topk_routes_sorted_kernel` sorts `(expert_id << shift) | route_idx` in SMEM in **ONE single CUDA kernel**, runs a warp/block associative scan to identify unique active expert runs, and emits Tensor-Core-aligned (`BLOCK_SIZE = 8` or `16`) tile descriptors with **zero host sync**.
   - **Huge MTP Impact on GB10**: During `T=4` MTP verification (32 expert slots across 4 tokens), overlapping experts are shared across tokens! Our current `moe_gate_up_swiglu_kernel` (`src/qwen4_kernels.cuh:1345-1367`) and `moe_down_reduce_hc_kernel` (`1396-1433`) launch `(FF/4, NS, T)` with **zero deduplication** — reading duplicate expert weights from 255 GB/s LPDDR5X up to 4× per step! Grouping identical `(expert_id)` tokens into one Tensor-Core `m16n8k16` pass reads each unique active expert's weights **ONCE** across all verify tokens.

4. **Shared Expert Auxiliary Stream Overlap**
   - **Refs**: `hyperflare_recipes/recipes/qwen38/moe.py:240-251, 288-300`; `docs/performance-work.md:134-135`.
   - **Mechanism**: For `T <= 256`, launches the shared expert (`gate_up` fused + SwiGLU + `down` + `shared_gate`) on an **auxiliary CUDA stream** concurrently with `router_gemv + topk + routed_experts` on the primary stream, synchronizing via a lightweight CUDA event before the final residual add (100% capturable inside a CUDA Graph as parallel graph branches!).

5. **Single-Copy W4A16 Decode + W4A4 (or 2-Term Residual NVFP4) Prefill**
   - **Refs**: `b12x/moe/_shared/kernels/w4a16/prefill_a4.py:1-40, 150-160`; `b12x/moe/fused_moe/README.md:9-46, 181-189`.
   - **Mechanism**: Reuses the **exact same single-copy NVFP4 expert weights** for SM121 `OMMA.SF.16864` (`nvfp4_mma_m16n8k64_f32_e2m1`) during prefill (`T >= 16`). Even supports **2-term residual NVFP4 activation quantization** (`a4_prefill_terms=2`: `x ≈ q1 + q2` where `q2 = quant(x - q1)`) for near-FP8 accuracy at 2× NVFP4 Tensor Core throughput!

---

### 2.4 HyperConnections (HC), GDN Linear Attention, QSA Sparse Attention & PLE

1. **Aggressive Projection Packing & HC Kernel Fusion (Saves ~180+ Launches/Token)**
   - **Refs**: `hyperflare_recipes/recipes/qwen38/hyperconnection.py:51-66, 218-250`; `b12x/gemm/hyperconnection_gate/_kernel.py:8-59`; `hyperflare_recipes/recipes/qwen38/decoder.py:1-300`; `hyperflare_recipes/recipes/qwen38/attention_overlap.py:59-152`; `docs/performance-work.md:66-70, 133-138`.
   - **Concrete Fusions Directly Applicable to Qwen4-35B-A3B**:
     - **Pack `hc_down [256, 8192]` + `hc_inject [4, 8192]` → `[272, 8192]`** (`hyperconnection.py:51-66`): Eliminates 80 tiny 1-block `hc_inject` launches/step AND reads the 8192-wide normalized `d_xn` vector once instead of twice.
     - **Fuse `hc_up [8192, 256]` + `sigmoid` + `* xn` + 4-stream mean** (`hyperconnection_gate/_kernel.py:8-59`): Eliminates 81 separate epilogue launches and an 8192-element intermediate DRAM round-trip per layer.
     - **Pack GDN `in_proj_qkv + in_proj_z`** and **`in_proj_a + in_proj_b`** (cuts 60 kernel launches/step across 30 GDN layers; overlaps `qkvz` and `ab` on an aux stream for `T <= 16`).
     - **Pack QSA `q_proj + k_proj + v_proj`** (cuts 20 launches/step across 10 QSA layers) AND **overlap `index_qk_proj` + indexer scoring/selection on an aux stream** concurrently with `qkv_proj + QK-norm + RoPE + KV-cache write` (`attention_overlap.py:59-152`).

2. **GDN: 1-Launch DSMEM-Cluster Fused Decode + Compact MTP Recovery + WY TC Prefill**
   - **1-Launch Fused Conv1d + GDN Recurrence + Gated RMSNorm** (`b12x/sequence/gdn_decode/_fused_verify.py:1-200`):
     - Launches a 4-CTA DSMEM cluster per `(req, v_head)`, broadcasts Q/K and partial BF16 outputs across CTAs via `st.shared::cluster.f32` + cluster barrier, and fuses conv1d + SiLU + L2-norm + state update + gated RMSNorm into **1 kernel** instead of our 3 separate launches (`gdn_conv_silu_kernel` + `gdn_recurrence_kernel` + `gdn_gated_rmsnorm_kernel`), eliminating `mixed_qkv` and `lin_o` DRAM round-trips across all 30 GDN layers.
   - **Compact Rank-One Recurrent Recovery for MTP — MASSIVE GB10 Bandwidth Win!**
     - **Refs**: `b12x/sequence/gdn_decode/_recovery.py:1-200`; `docs/mtp-design.md:246-274`; `hyperflare_recipes/recipes/qwen38/speculative_model.py:255-261, 371-372`.
     - **Our Current Bottleneck (`src/qwen4_engine.cu:2182-2207`)**: Every MTP step snapshots the full FP32 GDN state (`30 layers × 32 heads × 128 × 128 × 4 B = 62.9 MB` **per snapshot × 3 buffers = 189 MB VRAM**), then on rejection copies 62.9 MB back to restore state — spending **~415 MB of LPDDR5X traffic per MTP cycle** (~1.6 ms on GB10!).
     - **Hyperflare's Solution**: During MTP verify (`T=K+1`), the GDN verify kernel reads live FP32 state **ONCE without mutating it in DRAM**, propagates the state in registers across the `K+1` tokens, and writes out ONLY the tiny rank-one update vectors `delta_v = (v_t - S_{t-1} k_t) * beta_t`, `k_t`, and scalar `decay_t` (**~491 KB/token across all 30 layers** — 128× smaller!). After acceptance returns `n_acc`, a tiny `commit` kernel replays ONLY the `n_acc + 1` accepted rank-one updates directly onto live state.
     - **Net Saving**: Cuts MTP state DRAM traffic from **~415 MB → ~191 MB/cycle** (**>220 MB saved per MTP round = ~0.87 ms saved per cycle on GB10**) AND frees 189 MB VRAM!
   - **16-Token Tensor-Core Chunkwise WY GDN Prefill** (`b12x/sequence/gdn_prefill/README.md:7`; `b12x/sequence/_shared/delta_prefill/_cute_kernels.py:1-160`):
     - Uses `bf16_mma_m16n8k16_f32` + XOR-swizzled `[16×128]` SMEM tiles (`row & 7`) for bank-conflict-free `ldmatrix` + 6-tile L2 value prefetch, replacing our scalar sequential token-by-token loop (`src/qwen4_kernels.cuh:807`) during prefill!

3. **QSA: Tensor-Core Indexer Scoring, Coalesced Warp-Span Radix Top-K & FP8 Split-K Sparse GQA**
   - **Tensor-Core Indexer Scoring (`b12x/attention/qsa/_score_cute.py:6-8, 96-180`)**:
     - Runs `bf16_mma_m16n8k16_f32` with A = 16 block keys (`[16, 128]`), B = up to 8 index heads (Qwen4 has 4 heads, dim 128). Loads each `block_key` **ONCE** across all 4 heads instead of 4× in our scalar loop (`src/qwen4_kernels.cuh:1015-1025`). Also supports FP8 block keys (2× less indexer memory traffic at long context).
   - **Coalesced Warp-Span Radix Selection (`b12x/attention/qsa/_stable_select_cute.py:113-178`)**:
     - Each warp scans a contiguous span (`start + tile * 32 + lane`) for 100% coalesced 128-byte loads and uses a 5-step warp-shuffle prefix sum, replacing our uncoalesced per-thread strided scan and sequential 256-iteration `tid == 0` prefix sum (`src/qwen4_kernels.cuh:1109-1142`).
   - **FP8 KV + `cp.async.cg.L2::128B` + Split-K Tensor-Core Selected GQA (`b12x/attention/paged/_selected_forward.py:1-200`)**:
     - Specializes `head_dim=256` (our exact QSA head_dim), supports **FP8 E4M3 KV cache** (`fp8x4_e4m3_to_bfloat2x2_native_sm120`), uses `cp.async.cg.shared.global.L2::128B` zero-filled loads (`line 157`), `ex2.approx.ftz.f32` (`line 87`), fused output gate (`lines 117-132`), and **split-K partials + merge** (`launch_sparse_gqa_split` / `launch_sparse_gqa_merge`) for decode latency alongside direct BF16 output for prefill.

---

### 2.5 Speculative Decoding / MTP / CUDA Graphs / Zero-Sync Execution

1. **Single-Graph End-to-End Speculative Round (Massive Win Over Our Eager MTP Loop)**
   - **Refs**: `hyperflare_recipes/recipes/qwen38/speculative_model.py:173-385`; `docs/mtp-design.md:182-212, 346-411`.
   - **Our Current Bottleneck (`src/qwen4_engine.cu:2276-2353`)**:
     - Regular `T=1` decode uses a CUDA Graph, **but our MTP loop runs 100% eager (no CUDA Graph)**, executes **3+ `cudaStreamSynchronize` host stalls per cycle** (after every `run_mtp_forward`, after verify, and after MTP cache refresh), and uses host-driven `restore_snapshot` copies. At ~800+ kernel launches per MTP cycle × 2.02 us eager launch overhead (`docs/hardware_profile.md`), eager launch overhead alone burns **~1.6–2.0 ms/cycle** before counting sync bubbles!
   - **Hyperflare's Design (`speculative_model.py:173-385`)**:
     - Captures the **entire speculative round inside ONE CUDA Graph**:
       1. `K` recursive MTP draft steps (writing draft tokens directly into GPU device buffer `d_tokens[1..K]`),
       2. Target verification forward pass (`T = K + 1`, updating GDN recovery buffers without mutating live state),
       3. On-GPU verification & rejection/greedy acceptance kernel (computes `n_acc`, `bonus_token`, updates GPU `pos` / `seq_len` / `last_hidden` via device-side indirect indexing),
       4. On-GPU GDN compact rank-one state commit + conv suffix commit + KV length advance,
       5. MTP KV/cache absorb (`cache_only=True`) for the accepted tokens.
     - Zero host syncs between draft, verify, commit, and absorb!

2. **Two-Frame Pipelined Graph Replay & On-GPU Stochastic Sampling**
   - **Refs**: `docs/mtp-design.md:392-411, 455-504`; `ignition/components/sampling.py:72-220`.
   - Keeps `pending_token`, `seq_len`, `status`, and Philox RNG counters in persistent GPU memory; launches 2 graphs in flight (`slot 0`, `slot 1`) and reads tiny 16-byte completion records asynchronously.
   - Moves temperature / top-k / top-p / speculative rejection sampling completely onto GPU (`sampling.py`) — eliminating our `src/qwen4_engine.cu:1994-2013` 993 KB D2H logit copy + CPU `std::sort` whenever `temperature > 0`!

3. **Draft QSA Selection Reuse & Quantized/Pruned Draft LM Head**
   - **Refs**: `hyperflare_recipes/recipes/qwen38/mtp.py:232-238`; `docs/mtp-design.md:81`.
   - `mtp.py` binds a separate quantized `draft_head` (NVFP4/FP8 `a16`, reading only ~0.25 GB instead of BF16/FP8 full head) — and supports vocabulary pruning / top-N draft head for even lower MTP draft cost.
   - `docs/mtp-design.md:81` introduces `DraftSelectionReuse`: reuses the sparse QSA selected block indices across recursive draft steps instead of re-scoring the QSA indexer on every draft step.

---

### 2.6 Fast Weight Loading on DGX Spark (Fixing Our 51s Cold Load)

- **Root Cause of Our 51s Load (`src/qwen4_engine.cu:1426-1518`)**:
  1. Single-threaded synchronous `fread` into a pageable `std::vector<uint8_t>` (64 MiB), followed by synchronous `cudaMemcpy(..., cudaMemcpyHostToDevice)`.
  2. Double memory copy (NVMe → Linux page cache → pageable `vector` → CUDA pinned staging → GPU `cudaMalloc`), zero overlap between NVMe I/O and H2D copy.
  3. Pollutes ~25–60 GB of Linux page cache on GB10's unified RAM, causing kernel page-reclaim stalls when `cudaMalloc` allocates GPU buffers simultaneously!
- **Hyperflare's High-Throughput Loader Architecture**:
  - **Refs**: `b12x/loader/_bounce.c:1-345`; `b12x/loader/_direct.c:41-58`; `b12x/loader/_batch.c:67-188`; `b12x/loader/_ple_reader.c:1-160`; `eos/src/unix.rs:37-85`; `ignition/preparation/host_memory.py:222-237`.
  - **5 Key Techniques**:
    1. **`O_DIRECT` file opens (`_direct.c:41-58`, `unix.rs:37-59`)**: Bypasses Linux page cache completely (zero unified-RAM contention with `cudaMalloc`). Always pair any buffered fallback with `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` after reads (`host_memory.py:232`).
    2. **`io_uring` fixed-buffer ring (`_bounce.c:143-280`)**: `16 slots × 1 MiB = 16 MiB` aligned ring using `io_uring_prep_read_fixed` (queue depth 16) to saturate PCIe Gen4/Gen5 NVMe IOPS.
    3. **CRITICAL ARM64 / GB10 Pinning Order (`_bounce.c:143-167`)**: You **MUST** call `io_uring_register_buffers()` **BEFORE** `cudaHostRegister()`! On ARM64/Grace/GB10, NVIDIA's `cudaHostRegister` is not a long-term kernel pin and can migrate/fault pages from CMA, causing a subsequent `io_uring_register_buffers` to fail with `EFAULT`.
    4. **Dedicated Overlapped H2D Copier Thread (`bounce_copy_worker`, `_bounce.c:75-118`)**: Dedicated thread pulls completed NVMe bounce slots and issues `cudaMemcpyAsync` / `cudaMemcpy2DAsync` on a non-blocking CUDA stream while 15 other NVMe reads remain in flight (and performs in-place BF16→FP32 expansion in the bounce buffer for norms/vectors while still L3-hot).
    5. **Strict `(fd, offset)` Request Sorting (`_batch.c:180`)**: Sorts all tensor slices by file offset before issuing I/O so NVMe reads are strictly sequential.
  - **Zero-Dependency C++ Fallback (no `liburing`)**: 4–8 worker threads issuing aligned `pread()` on an `O_DIRECT` fd into an 8–16 × 4 MiB `cudaMallocHost` pinned ring buffer + `cudaMemcpyAsync` on a dedicated copy stream. On DGX Spark's NVMe (~5–7 GB/s), loading a ~21–24 GB Q4GB10 v1 model drops from **~51s → ~4–8s**!
  - *(Note: `_ple_reader.c` also shows on-demand `io_uring` NVMe streaming for PLE tables when RAM is scarce, though on 128 GB DGX Spark keeping PLE in RAM is faster during inference.)*

---

## 3. Direct Side-by-Side Comparison: Our Engine vs Hyperflare / `b12x`

| Subsystem | Our Engine (`src/qwen4_kernels.cuh` + `src/qwen4_engine.cu`) | Hyperflare / `b12x` (`refs/hyperflare-inference/`) | Estimated GB10 Impact |
|---|---|---|---|
| **NVFP4 Decode GEMV** | `nvfp4_matvec_kernel` (`qwen4_kernels.cuh:120-260`): Scalar/warp `v4.u32` (128b), 1-byte scale loads, FP32 activations, forces `ld.global.cs` on ALL matrices, serial `T` loop, separate split-K/no split-K on skinny N. | `_nvfp4_tc_gemv.py:198-1200`: Lossless `cvt.rn.bf16x2.{e2m1x2,e4m3x2}` + `mma.sync m16n8k16` (A=16 N-rows, B=1..8 tokens!), **1× `u32` load for 4 contiguous `F8_128x4` scales**, `v8.b32` (256b) loads, `L2::evict_first` only if `>=16 MiB` or `M>16`, single-launch self-clearing split-K + SM121 multi-wave DSMEM cluster (`split_k∈{2,4}`). | **Very High** (+20–35% dense GEMV BW, 2–3.5× faster MTP `T=2..4` dense layers, fixes skinny-N occupancy). |
| **FP8_ROW & BF16 Decode GEMV** | `fp8_row_matvec_kernel` / `bf16_matvec_kernel` (`qwen4_kernels.cuh:265-430`): Vector warp-per-row, FP32 activations, skinny-N (`N=4,32,256,512`) leaves most of GB10's 48 SMs idle. | `_mxfp8_tc_gemv.py:1-350`, `bf16_gemv/_tensor_core.py:182-470`: Same `m16n8k16` TC-GEMV + SM121 DSMEM cluster split-K (`split_k∈{2,4}`), BF16 activations (2× less act traffic). | **High** (eliminates skinny-N under-occupancy + 2–3× MTP `T=2..4` speedup on attention/GDN/LM-head). |
| **Prefill Dense GEMM** | `linear_forward_bf16_cublas` (`qwen4_engine.cu:321-350`): Launches `dequant_nvfp4_to_bf16_kernel` → writes BF16 tile to DRAM → `cublasGemmEx` reads it back! | `dense_gemm/kernel.py:104-250`: Native SM121 `MmaMXF4NVF4Op` (`m16n8k64`) / `MXFP8` / fused TMA W4A16 (zero BF16 DRAM round-trip). Or cuBLASLt native NVFP4/FP8 (333–369 / 190–212 TFLOPS on GB10!). | **Very High** (2–3× faster prefill tok/s). |
| **MoE Decode (`T=1`)** | `moe_gate_up_swiglu_kernel` (`qwen4_kernels.cuh:1345-1367`) calls `warp_row_dot_multi` twice serially (no gate/up ILP, reloads `x`); separate `moe_down_reduce_hc_kernel` (`1396-1433`); sequential shared expert. | `dot.py:350-456` (`fp4_dot8_dual_sum` 2-way ILP gate+up), SMEM-cached BF16 `x` (`micro/config.py:154`), single-launch FC1+FC2 (`micro/sync.py:15-43`), concurrent shared expert on aux CUDA stream (`qwen38/moe.py:240-300`). | **Very High** (1.5–2.2× faster MoE decode, largest weight component of Qwen4-35B-A3B). |
| **MoE Verify (`T=2..4`) & Prefill** | Launches `(FF/4, NS, T)` with **NO expert deduplication across tokens** (`qwen4_kernels.cuh:1345-1433`), re-reading duplicate active experts up to 4× from LPDDR5X! | `w4a16/route_pack.py:34-106` (single-kernel bitonic sort + unique-expert TC tile packing for `T*k <= 512`), `prefill_a4.py` (single-copy NVFP4 W4A4 `OMMA.SF.16864` / 2-term residual for prefill). | **Critical for MTP** (cuts MTP MoE DRAM reads by 1.4–2.5×; 3–4× faster MoE prefill). |
| **HC & Projection Launch Count** | Separate launches for `hc_down`, `hc_inject` (1-block!), `hc_up`, `hc_sigmoid_mix`, GDN `qkv`/`z`/`a`/`b`, QSA `q`/`k`/`v` (~200+ tiny launches/token). | Packed `hc_down+inject` (`hyperconnection.py:51-66`), fused `hc_up+sigmoid+mix` (`hyperconnection_gate/_kernel.py:8-59`), packed GDN `qkv+z` & `a+b`, packed QSA `q+k+v` + aux-stream indexer overlap (`attention_overlap.py:59-152`). | **Medium-High** (cuts ~180 launches/token + eliminates intermediate DRAM traffic). |
| **GDN Decode, MTP State & Prefill** | 3 separate kernels (`conv_silu`, `recurrence`, `gated_rmsnorm`); full 62.9 MB FP32 state snapshots/restores per MTP cycle (~415 MB/cycle!); scalar sequential prefill (`qwen4_kernels.cuh:807`). | 1-launch DSMEM-cluster fused GDN (`_fused_verify.py:1-200`), **compact rank-one MTP recovery** (`_recovery.py:1-200`, ~491 KB/tok → saves >220 MB/cycle & 189 MB VRAM!), 16-tok WY TC prefill (`delta_prefill/_cute_kernels.py:1-160`). | **Very High** (~0.87 ms/cycle saved in MTP + >5× faster GDN prefill). |
| **QSA Indexer, Top-K & Sparse Attn** | Scalar indexer scoring reloading `block_key` 4× (`qwen4_kernels.cuh:1015-1025`); uncoalesced strided top-k + serial `tid==0` prefix sum (`1109-1142`); BF16 KV cache without split-K. | TC `m16n8k16` indexer (`_score_cute.py:96-180`, 1× `block_key` load), coalesced warp-span radix top-k (`_stable_select_cute.py:113-178`), FP8 KV + `cp.async.cg.L2::128B` + split-K TC GQA (`_selected_forward.py:1-200`). | **Medium-High** (major win at 4K–128K context lengths). |
| **MTP & CUDA Graphs** | Eager MTP loop (`qwen4_engine.cu:2276-2353`) with **3+ `cudaStreamSynchronize`/cycle**; host-side stochastic sampling with 993 KB D2H copy (`1994-2013`). | **Single CUDA Graph** capturing draft (`K` steps) + verify (`K+1`) + on-GPU accept + compact GDN commit + MTP absorb (`speculative_model.py:173-385`); 2-frame pipelining; on-GPU sampling (`sampling.py`); draft QSA selection reuse. | **Critical** (eliminates ~1.6–2.0 ms/cycle launch + sync bubbles, unlocks true MTP speedup!). |
| **Model Loading** | Single-threaded `fread` → 64 MiB pageable `vector` → sync `cudaMemcpy` (`qwen4_engine.cu:1426-1518`) → **51s load time**. | `O_DIRECT` + `io_uring` 16×1 MiB fixed ring (register buffers BEFORE `cudaHostRegister` on ARM64!) + `(fd, offset)` sort + overlapped async H2D copier thread (`_bounce.c:1-345`, `_batch.c:67-188`). | **High UX/Iteration Win** (~51s → ~4–8s cold load; zero unified-RAM page-cache bloat). |

---

## 4. Prioritized `autoresearch` Porting Roadmap (Ordered by Impact / Effort)

### P0 — Immediate Highest-ROI Wins (Target First in `autoresearch`)

1. **NVFP4 + FP8 + BF16 `m16n8k16` Tensor-Core Decode GEMV with Single-Launch Split-K & 256-bit Loads**
   - **Source**: `_nvfp4_tc_gemv.py:198-270, 344-358, 595-687, 740-745, 996-1058`; `_lib/utils/dsmem.py:247-278, 391-409`.
   - **Action**:
     - Switch decode activation pipeline from FP32 to **BF16**.
     - Implement lossless SM121 PTX `cvt.rn.bf16x2.e2m1x2` + `cvt.rn.bf16x2.e4m3x2` + `mul.bf16x2` with `ld.global.nc.u32` (4 contiguous `F8_128x4` scales per `chunk_k=256`) and `ld.global.nc.v8.b32` (256-bit weight loads).
     - Apply `L2::evict_first` **only** when matrix bytes `>= 16 MiB` or `M > 16` (keep small weights resident in GB10's 24 MiB L2!).
     - Feed `N=16` as MMA **A** and `T=1..8` as MMA **B** (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) so `T=1` and MTP `T=2..4` share one fast TC path.
     - Add single-launch self-clearing split-K (and SM121 DSMEM cluster reduction for `split_k ∈ {2, 4}` on skinny-N layers).

2. **MoE Decode Overhaul: `fp4_dot8_dual_sum` + SMEM Activation Cache + Single-Kernel Route Packing (Expert Deduplication) + Shared-Expert Aux Stream**
   - **Source**: `dot.py:350-456`; `w4a16/route_pack.py:34-106`; `qwen38/moe.py:240-300`; `micro/sync.py:15-43`.
   - **Action**:
     - Fuse `gate`+`up` with dual interleaved FP4 dot chains sharing cached BF16 SMEM activations (`+1` bank-conflict-free stride).
     - Launch shared expert on an auxiliary CUDA stream overlapped with router + routed experts (capturable inside CUDA Graph).
     - Add `_pack_topk_routes_sorted_kernel` (single-kernel bitonic sort for `T*k <= 512`) so MTP verify (`T=2..4`) deduplicates shared active experts and runs `m16n8k16` reading each unique expert weight **once**.

3. **Full-Cycle MTP CUDA Graph Capture + Compact Rank-One GDN Recovery**
   - **Source**: `qwen38/speculative_model.py:173-385`; `b12x/sequence/gdn_decode/_recovery.py:1-200`; `docs/mtp-design.md:246-274, 346-411`.
   - **Action**:
     - Replace 62.9 MB full GDN state snapshots with compact rank-one recovery buffers (`delta_v, k, decay`: ~491 KB/token) + on-GPU `commit(n_acc)` kernel (saves >220 MB LPDDR5X traffic/cycle + 189 MB VRAM).
     - Move greedy & stochastic acceptance/sampling completely onto GPU so **draft (`K` steps) + verify (`T=K+1`) + accept + GDN/conv commit + MTP cache absorb** capture into **ONE CUDA Graph** with zero inter-stage host syncs.

4. **Fast `O_DIRECT` + Pinned Ring + Overlapped Async H2D Loader**
   - **Source**: `b12x/loader/_bounce.c:75-167`; `_batch.c:180`; `host_memory.py:222-237`.
   - **Action**: Replace single-threaded `fread` + pageable buffer + sync `cudaMemcpy` with `(fd, offset)`-sorted `O_DIRECT` reads (via `io_uring` fixed buffers — remembering `io_uring_register_buffers` **before** `cudaHostRegister` on ARM64! — or 4–8 `pread` threads into `cudaMallocHost` 16×4 MiB ring) overlapped with `cudaMemcpyAsync` on a non-blocking stream. Cuts load time from **51s → ~4–8s** and prevents unified-RAM page-cache eviction stalls.

---

### P1 — High-Value Second Wave (Prefill, Fusion & Long-Context)

5. **Native cuBLASLt NVFP4 / FP8 Prefill GEMM + Single-Copy W4A4 MoE Prefill**
   - **Source**: `dense_gemm/kernel.py:104-250`; `w4a16/prefill_a4.py:1-40, 150-160`.
   - **Action**: Delete the BF16 tile DRAM round-trip in `linear_forward_bf16_cublas`; invoke cuBLASLt native NVFP4/FP8 (333–369 / 190–212 TFLOPS on GB10) for prefill `T >= 16` and SM121 `OMMA.SF.16864` W4A4 (or 2-term residual NVFP4) for MoE prefill.

6. **HC + GDN + QSA Projection Packing & Aux-Stream Overlap**
   - **Source**: `qwen38/hyperconnection.py:51-66, 218-250`; `hyperconnection_gate/_kernel.py:8-59`; `qwen38/attention_overlap.py:59-152`.
   - **Action**: Pack `hc_down + hc_inject` into `[272, 8192]`; fuse `hc_up + sigmoid + mix`; pack GDN `qkv+z` and `a+b`; pack QSA `q+k+v` and overlap QSA indexer on an aux stream during QKV + RoPE + KV write.

7. **1-Launch DSMEM-Cluster Fused GDN Decode + 16-Token WY Tensor-Core GDN Prefill**
   - **Source**: `gdn_decode/_fused_verify.py:1-200`; `delta_prefill/_cute_kernels.py:1-160`.
   - **Action**: Fuse conv1d + GDN recurrence + gated RMSNorm into 1 cluster kernel for decode/verify; replace scalar GDN prefill loop with 16-token `m16n8k16` WY chunkwise recurrence.

8. **QSA Long-Context Upgrades: TC Indexer Scoring + Coalesced Warp-Span Radix Top-K + FP8 Split-K Sparse GQA**
   - **Source**: `qsa/_score_cute.py:96-180`; `qsa/_stable_select_cute.py:113-178`; `paged/_selected_forward.py:1-200`.
   - **Action**: Tensor-Core `m16n8k16` indexer scoring (1× `block_key` load across 4 heads), coalesced warp-span radix selection, FP8 KV cache + `cp.async.cg.L2::128B` + split-K selected GQA (with `DraftSelectionReuse` in MTP).

---

### P2 — Polish & Edge-Case Optimizations

9. **Programmatic Dependent Launch (PDL)** between adjacent decode kernels (e.g., RMSNorm → GEMV, MoE FC1 → FC2), strictly enforcing coherent `ld.global` (no `.nc`) on dependent activations (`_nvfp4_tc_gemv.py:869-878`).
10. **Two-Frame Pipelined CUDA Graph Execution + On-GPU Stochastic Sampling** (`sampling.py:72-220`) to eliminate the remaining inter-step host wakeup bubble and 993 KB D2H logit copy at `temperature > 0`.
11. **Quantized / Pruned MTP Draft Head** (`qwen38/mtp.py:232-238`) if MTP draft latency remains non-trivial after single-graph capture.
12. **Safety Checklist for Porting**:
    - Always emit `fence.proxy.async.shared::cta` before consumer `mbarrier.arrive` in any SM121 TMA kernel (`b12x/_lib/pipeline.py:3-15`).
    - Cap DSMEM split-K clusters to `split_k ∈ {2, 4}` with `n_tiles == 1` (`dsmem.py:352-450`).
    - On ARM64/GB10 `io_uring`, register fixed buffers **before** `cudaHostRegister` (`_bounce.c:143-167`).
    - Keep FP32 deterministic reduction (or verify quality tolerance) before enabling atomic BF16 MoE epilogues.
