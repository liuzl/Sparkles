# Theoretical rooflines and performance ceilings: `{{DISPLAY_NAME}}` on NVIDIA DGX Spark (GB10)

- **Model ID:** `{{HF_ID}}`
- **Architecture slug:** `{{SLUG}}`
- **Speculative target:** `{{SPECULATIVE}}`
- **Multimodal vision:** `{{MULTIMODAL}}`
- **Units:** SI decimal GB (`1e9 B`) and MB (`1e6 B`) unless explicitly labeled GiB (`2^30 B`).

## 1. Empirically measured GB10 hardware rooflines

Use measured GB10 microbenchmark numbers instead of datasheet peak claims. Re-measure only if targeting a new GPU or CUDA driver family.

| Hardware metric | Measured GB10 value | Notes |
|---|---:|---|
| `cudaMalloc` streaming read (`ld.global.cs`) | `254.92 GB/s` | 512 MiB buffer (`> 21x` L2); `cudaMallocAsync` reaches `258.86 GB/s` |
| Streaming D2D copy (R+W traffic) | `223.23 GB/s` | 256 to 256 MiB device copy; pure streaming write is `194.65 GB/s` |
| Practical decode GEMV target | `230.00 GB/s` | ~90% of `cudaMalloc` read ceiling |
| ATS / `mmap` / `cudaMallocManaged` read cliff | `162 to 170 GB/s` | ~35% slower; hot weights must reside in `cudaMalloc` |
| L2 cache capacity and bandwidth | `24.0 MiB` / `2,250 GB/s` | Up to 18 MiB persisting L2 window |
| NVFP4 GEMM (`cuBLASLt`, FP32 accum) | `368.57 TFLOPS` | Raw `OMMA.SF.16864` peak is `491.82 TFLOPS` |
| FP8 E4M3 GEMM (`cuBLASLt`, FP32 accum) | `212.34 TFLOPS` | Raw `QMMA.16832` peak is `246.84 TFLOPS` |
| BF16 GEMM (`cuBLASLt`, FP32 accum) | `110.39 TFLOPS` | Raw `HMMA.16816` peak is `124.34 TFLOPS` |
| CUDA Graph node replay floor | `0.53 us / node` | Compare to `2.02 us / kernel` eager launch |
| Unified system memory ceiling | `119.63 GiB` | Hard Sparkles operational cap is `112.0 GiB` |
| Compute-to-bandwidth ridge point | `~400 to 430 FLOPs/byte` | Verify and small-batch GEMM latency stays flat from `M = 1` to `M = 64` |

## 2. Resident and active per-token byte accounting

Populate this table directly from `model.safetensors.index.json` or safetensors headers during Phase 0. Do not estimate from model cards.

| Component | Shipped dtype | Physical layers | Active visits / token | Resident bytes (MB) | Active read / `c1` token (MB) | Share of `c1` |
|---|---|---:|---:|---:|---:|---:|
| Dense attention (`Q, K, V, O`, gates) | TBD | TBD | TBD | TBD | TBD | TBD |
| Routed MoE experts (if MoE) | TBD | TBD | TBD | TBD | TBD | TBD |
| Shared experts or dense MLP | TBD | TBD | TBD | TBD | TBD | TBD |
| LM head (`vocab x hidden`) | TBD | 1 | 1 | TBD | TBD | TBD |
| Norms, routers, convs, misc | TBD | TBD | TBD | TBD | TBD | TBD |
| Token embedding (1-row gather) | TBD | 1 | 1 | TBD | ~0.01 | ~0% |
| Recurrent or conv state R+W (`S_rw`) | TBD | TBD | TBD | TBD | TBD | TBD |
| Speculative drafter (`{{SPECULATIVE}}`) | TBD | TBD | TBD | TBD | TBD | TBD |
| Vision encoder (`{{MULTIMODAL}}`) | TBD | TBD | 0 (text) | TBD | 0.00 | 0% |
| **Total active bytes (`B_base`)** | | | | **TBD GB** | **TBD GB** | **100%** |

## 3. Axis 1: Single-stream (`c1`) decode and speculative ceilings

Compute each recipe ceiling using Split-BW (`254.92 GB/s` read plus `223.23 GB/s` state R/W) plus estimated CUDA Graph floor (`T_graph = N_nodes * 0.53 us`):

`T_split = (W_act / 254.92 GB/s) + (S_rw / 223.23 GB/s) + T_graph`

| Recipe | Weight precision summary | `W_act` (GB) | `S_rw` (GB) | Split-BW + Graph roof (`tok/s`) | Practical target (`230 GB/s + G`) | `mmap` cliff (`165 GB/s`) |
|---|---|---:|---:|---:|---:|---:|
| Native baseline | Shipped weights | TBD | TBD | TBD | TBD | TBD |
| Primary canonical | TBD | TBD | TBD | TBD | TBD | TBD |
| Aggressive fast | TBD | TBD | TBD | TBD | TBD | TBD |

### Speculative ceiling (`{{SPECULATIVE}}`)

- Draft cycle weight read (`W_draft`): TBD MB (note whether a pruned 32K/64K or ASCII draft shortlist is needed to avoid full-vocab LM head stalls).
- Verify batch size `M`: TBD; unique active expert fraction `u_M = 1 - ((E - k) / E)^M`: TBD.
- Projected effective `c1` throughput at `a = 0.65 M` (general) and `a = 0.85 M` (code/JSON): TBD `tok/s`.

## 4. Axis 2: Prefill and long-context scaling (`8K` to `256K+`)

- **KV bytes per token per layer (BF16 / FP8 / NVFP4):** TBD B / TBD B / TBD B.
- **Full-attention vs sliding/linear layers:** TBD full, TBD local or recurrent.
- **KV pool budget at `32K`, `128K`, `256K` (`c1` and `c16`):** TBD GiB (verify total resident footprint stays strictly below `112.0 GiB`).
- **Prefill compute roof (`C = 1024..4096`):** TBD `tok/s` (compute-bound FLOPs / token divided by measured Tensor Core TFLOPS).

## 5. Axis 3: Concurrent serving saturation (`c4` to `c32`)

- **Weight amortization ridge:** Batch size `B` where dense and MoE projections transition from memory-bandwidth bound to compute bound (`~400 FLOPs/byte`).
- **Target `c16` / `c32` aggregate throughput:** TBD `tok/s` with `lazy_graph_captures = 0` and pre-allocated paged KV pool.
- **Top three bottlenecks to attack first:**
  1. TBD
  2. TBD
  3. TBD
