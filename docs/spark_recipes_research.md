# Qwen4-35B-A3B on DGX Spark (GB10): External NVFP4 Recipes, SOTA Benchmarks & `Recipe B+` Design

> **Date**: 2026-12-04 · **Scope**: Analysis of SGLang Qwen4 Cookbook (sglang_qwen4_cookbook.md), `sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe`, `tonyd2wild/Qwen4-35B-A3B-DGX-Spark`, and the upstream HuggingFace quantization configs of `RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `Qwen/Qwen4-35B-A3B-FP8` (saved under `refs/spark_recipes/hf_meta/`).
>
> **Baseline Comparison**: Our standalone GB10 CUDA engine (`results.tsv`, [quantization_research.md](quantization_research.md), and `bench/THEORY.md` on `autoresearch/qwen4-gb10`): **`83.01 tok/s`** plain Recipe B `mtp=0`, **`68.46 tok/s`** plain Recipe C `mtp=0`, **`95.86 tok/s`** Recipe B `mtp=1` (Exp 5), **`11.9 s`** cold load.

---

## 1. Exact NVFP4 Quantization Recipe Extraction & Audit

### 1.1 Key Discovery: All Three External Spark Recipes Use One Checkpoint — `RadixArk/Qwen4-35B-A3B-NVFP4`

All three resources (`docs.sglang.io`, `sojufx`, and `tonyd2wild`) deploy the exact same NVFP4 checkpoint, [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (46.9 GB across 11 shards), produced with **NVIDIA Model Optimizer (`modelopt` v0.48.0, commit `56e8d564`)** (radixark_nvfp4_readme.md:75-96, radixark_nvfp4_hf_quant_config.json:1-425).

For comparison, we also audited Qwen's official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (qwen4_fp8_config.json) `modules_to_not_convert` (809 entries).

**Critical Structural Finding**: **BOTH `RadixArk/Qwen4-35B-A3B-NVFP4` AND `Qwen/Qwen4-35B-A3B-FP8` are strictly routed-experts-only + FP8 PLE quantizations.** Neither quantizes *any* dense attention (`GDN` or `QSA`), Hyper-Connection, shared expert, or `lm_head` matrix — they keep all 1,258 non-expert trunk/MTP/vision tensors byte-for-byte in **BF16**!

| Tensor Family (Trunk Params) | `Qwen/Qwen4-35B-A3B-FP8` (Official) | `RadixArk/Qwen4-35B-A3B-NVFP4` (SGLang / `sojufx` / `tonyd2wild`) | Our **Recipe C** (`KL=0.121`, `ΔNLL=+0.0088`) | Our **Recipe B** (`KL=0.242`, `code_cuda ΔNLL=+0.324`) | Recommended **`Recipe B+`** |
|---|---|---|---|---|---|
| **Routed Experts `R`** (`32.21B`, `1.01B` act) | FP8 `[128,128]` block, dynamic act | **NVFP4 W4A4** (`group_size=16`, FP8-E4M3 block scale, static per-tensor act scale) | **NVFP4** (MSE-opt W4A16) | **NVFP4** (MSE-opt W4A16) | **NVFP4** (Hessian/MSE-opt) |
| **GDN `in_proj_qkv`** (`503.3M`) | **BF16** (excluded) | **BF16** (`linear_attn*` excluded) | **FP8_ROW** | NVFP4 *(root cause of `code_cuda` error)* | **FP8_ROW** *(protects recurrent Q/K/V state writes)* |
| **GDN `in_proj_z`, `out_proj`** (`503.3M`) | **BF16** (excluded) | **BF16** (`linear_attn*` excluded) | **FP8_ROW** | NVFP4 | **NVFP4** (L2–L38); **FP8_ROW** on L0, L1 |
| **QSA `k_proj`, `v_proj`** (`20.97M`) | **BF16** (excluded) | **BF16** (`self_attn*` excluded) | **FP8_ROW** | NVFP4 | **FP8_ROW** *(only +9.2 MB/tok; protects cached K/V)* |
| **QSA `q_proj`, `o_proj`** (`251.7M`) | **BF16** (excluded) | **BF16** (`self_attn*` excluded) | **FP8_ROW** | NVFP4 | **NVFP4** (L3–L35); **FP8_ROW** on L39 |
| **HC `down` / `up` `H`** (`339.7M`) | **BF16** (excluded) | **BF16** (`*hyper_connection*` excluded) | **FP8_ROW** | **FP8_ROW** | **FP8_ROW** |
| **Shared Experts `S`** (`125.8M`) | **BF16** (excluded) | **BF16** (`shared_expert*` excluded) | **FP8_ROW** | NVFP4 | **FP8_ROW** *(only +55.5 MB/tok; always-active)* |
| **Untied `lm_head` `L`** (`508.6M`) | **BF16** (excluded) | **BF16** (`lm_head` excluded) | **FP8_ROW** (+ lossless pruned ~137 MB) | **FP8_ROW** (+ lossless pruned ~137 MB) | **FP8_ROW** (+ lossless 4-plane pruned ~137 MB) |
| **Controls `C`** (GDN `a/b/conv`, QSA indexer, routers, HC inject, PLE dense, norms; `63.4M`) | **BF16** | **BF16** | **BF16 / F32** | **BF16 / F32** | **BF16 / F32** |
| **Token Embedding `E`** (`508.6M`) | **BF16** | **BF16** | **BF16** | **BF16** | **BF16** |
| **PLE N-gram Table** (`20.48B`) | **FP8-E4M3** (`~20.5 GB`) | **FP8-E4M3** scalar scale (`~20.5 GB`) | BF16 (`40.96 GB`) | BF16 (`40.96 GB`) | **BF16** default / **`--ple-fp8` (`20.48 GB`)** for Sprint 2/3 |
| **MTP Layer** (`858.6M`) | Experts FP8, dense BF16 | **All 31 tensors BF16** (`mtp*` excluded) | Experts NVFP4, dense FP8 | Experts NVFP4, dense FP8 | Experts NVFP4, dense FP8 |
| **KV Cache (runtime)** | Model QAT'd for NVFP4; Spark uses **FP8** (vLLM) or **BF16** (SGLang+DFlash2) | Unquantized in ckpt; Spark uses **FP8** (vLLM) or **BF16** (SGLang+DFlash2) | BF16/FP16 | BF16/FP16 | **FP8 KV + FP8 Indexer** (Sprint 2), then **NVFP4 KV** |
| **GDN Recurrent State (runtime)** | BF16 (SGLang `--mamba-ssm-dtype bfloat16`) | BF16 (SGLang `--mamba-ssm-dtype bfloat16`) | FP32 (`132.3 MB` R+W) | FP32 (`132.3 MB` R+W) | FP32 (ablate BF16/FP16 in Sprint 2) |
| **Active Trunk + State Bytes/tok** | `5.710 GB` (BF16 SSM) | **`5.266 GB`** (BF16 SSM) | `3.085 GB` (**`2.713 GB`** pruned) | `2.468 GB` (**`2.095 GB`** pruned) | `2.779 GB` (**`2.407 GB`** pruned) |
| **Plain `mtp=0` Roof (`255R/223RW + Graph`)** | `44.15 tok/s` | **`47.83 tok/s`** | `80.72` (**`91.51`** pruned) | `100.34` (**`117.57`** pruned) | `89.37` (**`102.79`** pruned) |

### 1.2 Calibration Method & RadixArk Accuracy Validation

- **RadixArk ModelOpt Calibration** (radixark_nvfp4_readme.md:75-96, 122-132):
  - **Tool**: NVIDIA Model Optimizer `v0.48.0`, `MIXED_PRECISION` (`group_0` NVFP4 `group_size=16` on all 40 `layers.*.mlp.experts` = 30,720 linear entries; `group_1` FP8 scalar on `layers.1.ple.ple_embedding.ngram_embedding`).
  - **Dataset**: **512 zero-padding packed samples** at sequence length **2,048** from [`nvidia/Nemotron-Post-Training-Dataset-v3`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v3).
  - **Algorithm**: **`local_hessian`** (second-order activation-weighted quantization error minimization) with **layerwise QDQ activation propagation** (propagating quantized activations layer-by-layer during calibration rather than teacher-forced BF16 inputs). Static per-tensor activation scales (`"dynamic": false`) for W4A4; FP8-E4M3 per-16 weight block scales. No SmoothQuant / Hadamard / Four-Over-Six explicitly reported.
  - **Reported Quality on 2× GB300 (`TP=2`, SGLang NEXTN 3/1/4)**:
    - **GSM8K** (200-ex, thinking, `T=0`): **`98.5%`** (197/200) vs **`99.0%`** BF16 reference (`-0.5%`, NEXTN AL=`2.88`).
    - **AIME 2025** (30×2, thinking, `T=0.6`): **`88.33%`** (53/60) vs **`88.33%`** BF16 reference (`0.0%` delta!).
    - **Terminal-Bench 2.1** (89 tasks, pass@1, thinking `high`, 131K max): **`67.42%`** (60/89, NEXTN AL=`2.42`).
- **Comparison to Our Quantizer ([quant_helper.cu:289-448](../tools/quant_helper.cu#L289-L448))**:
  - Our `quant_helper.cu` uses **weight-only MSE-optimal UE4M3 block-scale search** sweeping `[0.65*amax/(6g) - 2 .. 1.50*amax/(4g) + 2]` (~18–22 codes, subsuming Four-Over-Six `/6` vs `/4`), with **zero activation calibration (`H_jj = 1`)**.
  - **Why our Recipe C is simultaneously faster AND near-lossless (`KL=0.121`, `ΔNLL=+0.0088`)**: Unlike RadixArk (which kept dense matrices in BF16 = `5.27 GB/tok`), our Recipe C quantized dense `{G, Q, H, S, L}` to **row-scaled FP8** (`2.95 GB/tok` full / `2.58 GB/tok` pruned) — cutting active weight traffic **in half** while keeping `ΔNLL = +0.0088`!
  - **Why our Recipe B degraded on `code_cuda` (`KL=0.242`, `ΔNLL=+0.324`)**: Moving all 3 dense families (`G`, `Q`, `S`) to **uncalibrated weight-only NVFP4** simultaneously exposed the exact three sensitive pathways that Qwen4-FP8 and RadixArk-NVFP4 both refused to touch:
    1. **`G_qkv` (`linear_attn.in_proj_qkv`, 503.3M)**: Writes Q/K/V directly into the 30-layer contractive GDN recurrent state; 4-bit angular/value errors compound token-by-token on long structured code (`code_cuda`).
    2. **`S` (`mlp.shared_expert.*`, 125.8M)**: Always active on 100% of tokens across all 40 layers (no 8-way routing averaging), yet costs only **`55.54 MB/tok`** to protect in FP8.
    3. **`Q_kv` (`self_attn.{k,v}_proj`, 20.97M)**: Writes directly into the persistent KV cache reused by every future token across 10 QSA layers, yet costs only **`9.22 MB/tok`** to protect in FP8.

---

## 2. Concrete **`Recipe B+`** Selector Diff for `tools/quantize_q4gb10.py`

### 2.1 Byte Accounting & Calibrated Throughput Projections

Using the empirical marginal bandwidth between our verified Exp 4 Recipe C (`68.46 tok/s`, `14.61 ms/tok`) and Exp 4 Recipe B (`83.01 tok/s`, `12.05 ms/tok`) — `617.39 MB / 2.56 ms = 241.2 GB/s`:

| Recipe Variant | Protected in `FP8_ROW` | Quantized to `NVFP4` | Active Bytes/tok (Unpruned / **Pruned**) | Split-BW+Graph Roof (Pruned) | Projected Plain `mtp=0` (`c1`) | Resident RAM (BF16 PLE / **FP8 PLE**) |
|---|---|---|---|---:|---:|---:|
| **Recipe C** *(verified)* | `G, Q, H, S, L` | `R` | `3.085` / **`2.713 GB`** | `91.51 tok/s` | **`68.46 tok/s`** *(measured)* | `62.99` / `42.51 GB` |
| **`Recipe B+_safe`** *(fallback)* | `G_qkv, G_z, Q_kv, S, H, L` + L0/1/39 | `R, G_out(2..38), Q_q/o(3..35)` | `2.883` / **`2.510 GB`** | `98.69 tok/s` | `~72.6 tok/s` | `62.79` / `42.31 GB` |
| **`Recipe B+` *(recommended)*** | **`G_qkv, Q_kv, S, H, L` + L0/1/39** | **`R, G_z/out(2..38), Q_q/o(3..35)`** | **`2.779` / `2.407 GB`** | **`102.79 tok/s`** | **`~75.0 tok/s`** (`~88–90` `mtp=1`) | **`62.69` / `42.21 GB`** |
| **Recipe B** *(verified)* | `H, L` | `R, G, Q, S` | `2.468` / **`2.095 GB`** | `117.57 tok/s` | **`83.01 tok/s`** *(measured)* | `62.38` / `41.90 GB` |

### 2.2 Exact Selector Diff for [`tools/quantize_q4gb10.py`](../tools/quantize_q4gb10.py#L40-L52) (`classify_family` & `target_dtype_for_family`)

```diff
--- a/tools/quantize_q4gb10.py
+++ b/tools/quantize_q4gb10.py
@@ -41,11 +41,15 @@ Q4GB10_RECIPE_A = 1
 Q4GB10_RECIPE_B = 2
 Q4GB10_RECIPE_C = 3
 Q4GB10_RECIPE_BF16 = 4
+Q4GB10_RECIPE_B_PLUS = 5
+Q4GB10_RECIPE_B_PLUS_SAFE = 6
 
 RECIPE_MAP = {
     "a": Q4GB10_RECIPE_A,
     "b": Q4GB10_RECIPE_B,
+    "b_plus": Q4GB10_RECIPE_B_PLUS,
+    "b_plus_safe": Q4GB10_RECIPE_B_PLUS_SAFE,
     "c": Q4GB10_RECIPE_C,
     "bf16": Q4GB10_RECIPE_BF16,
 }
@@ -267,6 +271,32 @@ def target_dtype_for_family(family: str, name: str, recipe: str) -> int:
         if family in ("R", "G", "Q", "H", "S", "L"):
             return Q4GB10_DTYPE_NVFP4
     elif recipe == "b":
         if family in ("R", "G", "Q", "S"):
             return Q4GB10_DTYPE_NVFP4
         if family in ("H", "L"):
             return Q4GB10_DTYPE_FP8_ROW
+    elif recipe in ("b_plus", "b_plus_safe"):
+        # Boundary layers: L0 (input), L1 (PLE injection), L39 (final QSA pre-lm_head)
+        is_boundary = any(f".layers.{l}." in name for l in (0, 1, 39))
+        if family == "R":
+            return Q4GB10_DTYPE_NVFP4
+        if family in ("H", "L", "S"):
+            # Protect HC, untied lm_head (pruned at decode), and always-active shared experts (+55.5 MB)
+            return Q4GB10_DTYPE_FP8_ROW
+        if family == "G":
+            # Always protect state-writing GDN in_proj_qkv (+221.2 MB) and boundary layers L0/L1
+            if is_boundary or name.endswith(".linear_attn.in_proj_qkv.weight"):
+                return Q4GB10_DTYPE_FP8_ROW
+            if recipe == "b_plus_safe" and name.endswith(".linear_attn.in_proj_z.weight"):
+                return Q4GB10_DTYPE_FP8_ROW
+            return Q4GB10_DTYPE_NVFP4  # out_proj (and in_proj_z in b_plus)
+        if family == "Q":
+            # Always protect persistent KV-cache writers k_proj/v_proj (+9.2 MB) and L39
+            if is_boundary or name.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight")):
+                return Q4GB10_DTYPE_FP8_ROW
+            return Q4GB10_DTYPE_NVFP4  # q_proj, o_proj (L3..L35)
     elif recipe == "c":
         if family == "R":
             return Q4GB10_DTYPE_NVFP4
```

> **Zero-Byte Calibration Bonus (`tools/quant_helper.cu`)**: Adding a diagonal activation-Hessian weight `H_jj = E[x_j^2]` (collected on 256–512 code+prose calibration samples, mirroring RadixArk's `local_hessian`) into `nvfp4_quant_kernel`'s SSE objective (`H[j]*(w - gs*dq)^2`) requires **zero format/kernel changes** and further reduces `G_z`, `G_out`, `Q_q`, `Q_o`, and `R` output error.

---

## 3. Complete External DGX Spark / GB10 SOTA Benchmark Compendium

Every measured DGX Spark (`GB10`, `sm_121`, 128 GB / 121.6 GiB unified RAM) benchmark across all three sources, compared directly against our engine (results.tsv):

### 3.1 Single-User (`c1`), Concurrent (`c2` / `c4`), Prefill & Memory Matrix

| Engine / Setup (Source) | Checkpoint / KV / PLE | Speculation | `c1` Decode (tok/s) | `c2` / `c4` Agg. Decode (tok/s) | Prefill / TTFT | Ctx / KV Pool | Peak Mem / `MemAvailable` Low | Cold Boot |
|---|---|---|---:|---:|---|---|---|---|
| **SGLang + DFlash2** (`sojufx` README:17-34) | RadixArk NVFP4, BF16 KV, **FP8 PLE in RAM** (`--no-ple-offload-embedding`) | **DFlash2** (block 8, BF16 draft KV) | **178.7** (code) / **80.8** (prose) *(T=0, 400 out)* | **309.2 / 480.7** (code) · **125.1 / 181.8** (prose) | 8K: `4.38 s` (~1.9K tok/s); 32K: `7.61 s` (~4.3K tok/s) | 262K (`max_running=4`) | `mem=0.65`, **~32 GiB avail** (~90 GiB used) | "several min" |
| **vLLM NVFP4 + MTP=1 (RAM)** (`sojufx` README:30) | RadixArk NVFP4, FP8 KV, **FP8 PLE in RAM** (`util 0.68`) | MTP=1 (`index_share`) | **56.9** (code) / **52.9** (prose) *(T=0, 400 out)* | **110.6 / 189.7** (code) · **96.3 / 152.5** (prose) | **8K: `1.34 s` (~6.1K tok/s); 32K: `5.13 s` (~6.4K tok/s)** | 262K (`1.58M` KV tok) | `util=0.68` | ~2 min |
| **vLLM NVFP4 + MTP=1 (SSD)** (`sojufx` README:31) | RadixArk NVFP4, FP8 KV, **FP8 PLE on SSD** (`util 0.62`) | MTP=1 (`index_share`) | 49.9 (code) / 42.3 (prose) *(T=0, 400 out)* | 86.7 / 151.1 (code) · 74.4 / 139.3 (prose) | 8K: `1.36 s`; 32K: `5.22 s` | 262K (`3.62M` KV tok) | `util=0.62` | ~2 min |
| **vLLM NVFP4 + MTP=1 (CONTEXT)** (`tonyd2wild` README:166-177, ab_vllm_nvfp4_mtp1.json) | RadixArk NVFP4, FP8 KV, **PLE on SSD** (`util 0.62`) | MTP=1 (AL=`1.70`) | **48.06** A/B (`48.18–49.14` full) *(prose essay, T=0.7, 512 out)* | — / **140.9** A/B (**144.4** full; `35.7–37.5` /user) | Short: `0.109 s`; **9K cold: `1.793 s` (`5.03K tok/s`)**, warm `1.757 s`; 9.6K: `1.846 s` (`5.22K tok/s`) | 256K (**`3,577,711`** KV tok = `46.1 GiB`, 13.6× @ 256K) | `24.8 GiB` wts / `27.4 GiB` cons., **40 GiB avail** (`minFree 14 GiB`) | **~1m 50s** |
| **SGLang NVFP4 + DFlash2** (`tonyd2wild` README:219-231, ab_sgl_nvfp4_dflash2.json) | RadixArk NVFP4, BF16 KV, **FP8 PLE in RAM** (`mem 0.65`) | DFlash2 block 8 (AL=`2.09` prose) | **49.10** (`48.23–49.68`) *(prose essay, T=0.7, pp=1.5)* | — / **115.6** (`29.2–30.4` /user) | Short: `0.116 s`; 9K cold: `2.151 s` (`4.20K tok/s`), warm `2.074 s` | 256K (`858,816` BF16 KV tok) | `45.15 GB` + `1.31 GB` draft, **32 GiB avail** (`minFree 3 GiB`) | **8m 45s** |
| **vLLM FP8 (SPEED vs CONTEXT)** (`tonyd2wild` README:119-130) | Qwen4-FP8, FP8 KV, PLE RAM (`0.68`) vs SSD (`0.68`/`0.62`) | MTP=1 (AL=`1.71–1.73`) | **42.79** (RAM) / **42.17** (SSD, `-1.4%`) | — / **103.6** (RAM) / **102.1** (SSD, `-1.5%`) | 9K cold: `2.315 s` (RAM) / `2.357 s` (SSD, `+42 ms`) | 256K (`596K` RAM vs `3.15M`/`2.58M` SSD) | `73.3` vs `40.7 GiB` cons.; **33–40 GiB avail** | ~2m 10s (warm 1m 40s) |
| **vLLM FP8 MTP Sweep** (`tonyd2wild` README:145-153) | Qwen4-FP8, FP8 KV, PLE SSD (`util 0.62`) | `MTP=0` / **`MTP=1`** / `MTP=3` | `30.6` / **`41–43`** / `35.0` | — / `88.8` / **`101–106`** / `81.5` | 9.6K: `2.38 s` (MTP=1), `2.42 s` (MTP=3) | 256K (`MTP=3`: 64K) | `~81.6 GiB` used, 40 GiB avail | ~2m 10s |
| **SGLang FP8 + DFlash2** (`tonyd2wild` README:219-231) | Qwen4-FP8, BF16 KV, FP8 PLE RAM (`mem 0.65`) | DFlash2 block 8 (AL=`2.15`) | 40.41 | — / 91.5 (`23.5–26.0` /user) | 9K cold: `2.445 s`, warm `1.942 s` | 256K (`385K` BF16 KV tok) | `58.9 + 1.4 GB` | ~13 min |
| **Our Engine — Recipe C `mtp=0`** (results.tsv:10) | Q4GB10 Recipe C + pruned head, BF16 PLE RAM | **None (`mtp=0`)** | **68.46** (`67.55–69.92`) | *(Sprint 3)* | `256.7 tok/s` *(short unopt.)* | *(Sprint 2)* | `66.2 GiB` peak | **11.9 s** |
| **Our Engine — Recipe B `mtp=0`** (results.tsv:9) | Q4GB10 Recipe B + pruned head, BF16 PLE RAM | **None (`mtp=0`)** | **83.01** (`82.11–84.00`) | *(Sprint 3)* | `265.5 tok/s` *(short unopt.)* | *(Sprint 2)* | `65.7 GiB` peak | **11.9 s** |
| **Our Engine — Recipe B `mtp=1`** (results.tsv:11) | Q4GB10 Recipe B + pruned head + rank-1 GDN | **MTP=1** (AL=`1.842`) | **95.86** (`86.93–104.73`) | *(Sprint 3)* | `267.7 tok/s` *(short unopt.)* | *(Sprint 2)* | `65.8 GiB` peak | **11.9 s** |

*(Note: SGLang cookbook §2.2 lists DGX Spark verified deployment configs for BF16/FP8/NVFP4 × None/MTP/DFlash2, leaving `~27–31 GiB` RAM headroom, but only publishes numeric throughput tables for RTX PRO 6000 [`320.3` c1 / `1,167.8` c8 / `1,757.2` c32 tok/s NVFP4+DFlash2 ShareGPT; `400.91` median decode NEXTN 3/1/4 @ 8K→1K] and RTX 5090 [`248.74` end-to-end tok/s NEXTN 3/1/4 @ 8K→1K]. Neither `sojufx` nor `tonyd2wild` tested `c8`, `c16`, or `1M` context on Spark — those are wide open for us to claim SOTA!)*

### 3.2 Where We Already Win vs. External SOTA Targets Still to Beat

- **Already decisively beaten**:
  - **Plain `c1` decode (`mtp=0`)**: Our **`83.01 tok/s`** (Recipe B) and **`68.46 tok/s`** (Recipe C, `ΔNLL=+0.0088`) crush vLLM FP8 `mtp=0` (**`30.6 tok/s`**) by **2.24–2.71×**, and beat **every** vLLM NVFP4 `mtp=1` result (**`48.1–56.9 tok/s`**) *without speculation*. Our Recipe B plain decode even beats SGLang NVFP4 + DFlash2 on prose (**`80.8 tok/s`**)!
  - **MTP=1 `c1` decode**: Our **`95.86 tok/s`** (Exp 5) beats vLLM NVFP4 `mtp=1` (**`48.1–56.9 tok/s`**) by **1.68–1.99×**.
  - **Cold startup time**: Our **`11.9 s`** beats vLLM (**`~110 s`**) by **9.2×** and SGLang (**`525 s`**) by **44×**.
- **External DGX Spark SOTA targets still to beat**:
  1. **`c1` Code Decode**: **`178.7 tok/s`** (`sojufx` SGLang NVFP4 + DFlash2 block-8, `T=0`). Because our per-verify active bytes are **2.2–2.5× lower** than RadixArk's (`2.1–2.4 GB` vs `5.27 GB`), adding **DFlash2** (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.75 GB, AL 4.5–5.8 on code/math) to our engine projects to **`220–300+ tok/s`** on GB10!
  2. **Prefill Throughput**: **`6,387 tok/s`** (`sojufx` vLLM NVFP4 32K TTFT = `5.13 s`; 8K = `1.34 s` = `6,110 tok/s`). Our current `267.7 tok/s` is unoptimized — native cuBLASLt NVFP4/FP8 + 32-tok WY GDN + W4A8/W4A4 MoE prefill targets **`10,000–20,000+ tok/s`**!
  3. **Concurrent `c2` / `c4` Aggregate Decode**: **`125.1` / `181.8 tok/s`** (prose) and **`309.2` / `480.7 tok/s`** (code) (`sojufx` SGLang + DFlash2); **`140.9–152.5`** (prose) and **`189.7 tok/s`** (code) (`vLLM NVFP4 MTP=1`).
  4. **KV Capacity & Memory Efficiency**: **`3.58M` KV tokens** (`46.1 GiB` FP8 KV, `40 GiB` `MemAvailable` in `tonyd2wild` vLLM NVFP4 CONTEXT) and **66K+ needle recall** (`sojufx` `canary.py`), plus unclaimed **1M context** and **`c8`/`c16`** GB10 benchmarks.

---

## 4. Net-New Kernel, Runtime & GB10 Serving Insights (Not in `hyperflare_research.md` or `seppia_research.md`)

1. **Qwen4 Was QAT-Trained for NVFP4 KV Cache** (`tonyd2wild` README:298, 314):
   - Official vLLM/SGLang B300 recipes default to `--kv-cache-dtype nvfp4` + `--attention-config.indexer_kv_dtype fp8` (`cake_qsa_nvfp4` failed on Spark only because stock FlashInfer wheels stripped `csrc/`).
   - **Implication for Sprint 2**: FP8 KV cache (`10.96 KB/tok`, `11.5 GB @ 1M`) is *higher precision* than what Qwen4 was QAT'd for — expect near-zero quality drop — and native **NVFP4 KV cache** (`~5.5 KB/tok`, `~5.8 GB @ 1M`) is natively trained without requiring SealKV's Viterbi trellis encoder!
2. **FP8-E4M3 Resident PLE Table (`~20.5 GB`) vs. NVMe SSD Offload Penalty Scaling** (radixark_nvfp4_readme.md:93, `sojufx` README:30-31, 93-94):
   - Quantizing the 20.48B PLE table to **FP8-E4M3 with a single scalar scale** (validated by both Qwen4-FP8 and RadixArk-NVFP4) saves **20.48 GB of unified RAM** (`65.8 → ~46.5 GiB`) with **zero decode latency cost** (only 16 rows = 2 KB gathered/tok).
   - Crucial empirical lesson: NVMe SSD offload (`disk_offload`) only cost `-1.5%` on slow 42 tok/s FP8 vLLM (`tonyd2wild`), **but cost `-9.5%` to `-29%`** on faster 57 tok/s NVFP4 vLLM (`sojufx`) because NVMe random-read latency is exposed at higher tok/s! On our `83–96+ tok/s` engine, **FP8 resident PLE** strictly dominates SSD offload.
3. **GB10 Hard-Freeze on `MemFree` Collapse (Not OOM-Kill)** (`tonyd2wild` README:308-320, memguard.sh):
   - During weight loads on Spark, Linux page cache can drive `MemFree < 3 GiB` while `MemAvailable` still reports `33–41 GiB`, causing GB10's GPU allocator to **hard-freeze the entire machine** before page reclaim catches up.
   - **Action**: Call `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` incrementally during our Exp 1 `pread` loader (or use `O_DIRECT`) AND add a `MemFree` check alongside `MemAvailable` in our runtime watchdog; keep static GPU allocations ≤68–75% of 121.6 GiB when launching large KV pools.
4. **Empirically Measured GB10 MTP Depth Ceiling (`MTP=1 > MTP=3`) & Concurrency Anti-Synergy** (`tonyd2wild` README:141-153):
   - On GB10's 255 GB/s bus, `MTP=3` regresses below `MTP=1` at `c1` (`35.0` vs `42 tok/s`) and **below `MTP=0`** at `c4` (`81.5` vs `88.8 tok/s`) because conditional acceptance collapses (`0.70 / 0.34 / ~0.10`) while MoE expert union traffic scales with `m`. At `c4+`, dense weights are already amortized across concurrent requests — adaptive speculation (disable or cap to `MTP=1` at high batch) is critical!
5. **DFlash2 Workload Bimodality & Exact Deployment Contract** (radixark_dflash2_readme.md:19-55, radixark_dflash2_config.json):
   - `DFlash2DraftModel`: 5 sliding-window (`W=2048`) GQA layers (`H=2048, I=6144, 16Q/2KV, D=128`), 395.2M BF16 params (754 MB), taps target layers **`[19, 23, 27, 31, 35]`**, `block_size=8` (1 anchor + 7 proposals), selector rank 256 / top-k 16, `mask_token_id=248077`. Draft KV is only `5,120 B/tok` (`≤10.5 MB/session` due to `W=2048`!) and **must stay BF16** (FP4 draft KV breaks CUDA graph capture).
   - **Bimodality**: Massive AL on code/math (`4.52–5.80` greedy, `178.7 tok/s` code `c1`), but drops to **`AL = 2.09`** on sampled prose (`temp=0.7, presence_penalty=1.5`), where `tonyd2wild` saw SGLang+DFlash2 (`115.6 tok/s` `c4`) lose to vLLM MTP=1 (`140.9 tok/s` `c4`)! Also note `sojufx`'s SGLang+DFlash2 had to pass `--disable-radix-cache`, hurting multi-turn TTFT (`4.38 s` vs `1.34 s`); our engine must keep prefix caching enabled.
6. **BF16 GDN Recurrent State (`--mamba-ssm-dtype bfloat16`)** (sglang_qwen4_cookbook.md:75, 89):
   - Every verified SGLang Qwen4 recipe runs GDN recurrent state in BF16 (saving `66.16 MB/tok` R+W = `~0.30 ms/tok` at `c1` and **2× state bandwidth/RAM at `c8`/`c16`**). Worth an explicit long-context KL + needle ablation in Sprint 2/3 (keeping FP32 math in registers, testing BF16/FP16 state storage).
7. **SM12x MoE Backend Split: W4A16 Decode vs. W4A4 Prefill** (sglang_qwen4_cookbook.md:120):
   - SGLang empirically confirmed on SM12x that **W4A16 (NVFP4 weights, BF16 activations)** wins `c1`–`c32` decode and DFlash2, whereas **W4A4 (`flashinfer_cutlass`)** wins 8K prompt TTFT (`-9–10%`) — directly validating our hybrid W4A16 decode / W4A4-or-W4A8 prefill split.

---

## 5. Concrete Action Items by Sprint

### `Recipe B+` (Immediate Quality + Speed Sweet Spot)
1. Apply the [`tools/quantize_q4gb10.py`](../tools/quantize_q4gb10.py#L250-L279) `b_plus` / `b_plus_safe` selector diff (protect `G_qkv`, `Q_kv`, `S`, and boundary layers `0, 1, 39` in `FP8_ROW`; keep `R`, `G_z(2..38)`, `G_out(2..38)`, `Q_q/o(3..35)` in NVFP4). Target: **`KL ≤ 0.14`, `code_cuda ΔNLL ≤ +0.02`** at **`~75 tok/s` plain / `~88–90 tok/s` `mtp=1`**.
2. Add optional **`--ple-fp8`** mode to `tools/quantize_q4gb10.py` (FP8-E4M3 scalar-scaled PLE table, matching RadixArk & Qwen4-FP8) to reclaim **`20.48 GB`** unified RAM (`65.8 → ~46.5 GiB`) with zero decode speed regression.
3. *(Follow-up)* Upgrade [`tools/quant_helper.cu`](../tools/quant_helper.cu#L396-L414) to optional diagonal **activation-Hessian MSE (`local_hessian`)** on 256–512 code/prose calibration samples (zero format change).

### Sprint 2 — Context Scaling (`32K → 128K → 256K → 1M`) & Prefill (`>6.4K tok/s` SOTA)
1. **Prefill Engine**: Replace BF16-dequant prefill round-trip with native **cuBLASLt NVFP4/FP8 GEMM** + **pure-CUDA 32-tok WY GDN prefill** + **W4A4/W4A8 grouped MoE prefill** (`chunk=2048–4096`) to crush vLLM's `6.39K tok/s` (32K TTFT `5.13 s`) and target `10K–20K+ tok/s`.
2. **FP8 KV + FP8 QSA Indexer Pool (Then Native NVFP4 KV)**: Leverage Qwen4's native NVFP4-KV QAT! Ship **FP8 KV** (`10.96 KB/tok`, `11.5 GB @ 1M`) + **FP8 E4M3 QSA indexer keys** (halving 1M indexer scan `671 → 335 MB/tok`) + Cody-Waite RoPE, then validate **NVFP4 KV** (`~5.8 GB @ 1M`, beating every external Spark recipe which stopped at 256K!).
3. **Loader Page-Cache Hygiene**: Add incremental `POSIX_FADV_DONTNEED` (or `O_DIRECT`) to our Exp 1 loader and `MemFree` + `MemAvailable` tracking to `bench/harness.py` to prevent GB10 unified-RAM freeze under 1M KV allocation.
4. **Long-Context Validation**: Verify needle recall at `66K` (matching `sojufx/scripts/canary.py`), `256K`, and `1M`, plus ablate BF16/FP16 vs FP32 GDN state storage (`-66 MB/tok` R+W).

### Sprint 3 — Concurrent Sessions (`c2`, `c4`, `c8`, `c16`) & DFlash2 (`>179 / >481 tok/s` SOTA)
1. **Unlock Capacity with FP8 PLE + FP8/NVFP4 KV**: With `~46.5 GiB` engine + FP8 PLE (`~75 GiB` free on Spark), we easily fit **`c4–c16` concurrent sessions @ 128K–256K** with `≥30 GiB` OS headroom (beating `sojufx`'s `max_running=4` cap and claiming uncontested GB10 `c8`/`c16` SOTA).
2. **Batched Continuous-Batching Decode (`M = B × (k+1)`)**: Reuse our `m16n8k16` TC-GEMV + warp-ballot MoE dedup across concurrent users (`c2..c16`); keep prefix/radix KV caching enabled; **adaptively cap/disable MTP at `c4+`** (respecting `tonyd2wild`'s finding that `MTP=3` hurts `c4`, and even `MTP=1` should gate on batch size once dense weights are amortized).
3. **DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) Integration**: Tap target layers `[19, 23, 27, 31, 35]`, keep draft KV in **BF16** (`W=2048`, `≤10.5 MB/session`), pair with our `2.1–2.4 GB/verify` Recipe B+/B engine + lossless pruned verify `lm_head` + warp-ballot MoE dedup to smash `sojufx`'s **`178.7 tok/s` (`c1` code)** and **`480.7 tok/s` (`c4` code)** Spark records!
