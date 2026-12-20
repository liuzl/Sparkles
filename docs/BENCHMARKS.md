# Sparkles benchmarks on NVIDIA DGX Spark (GB10)

## 1. Measurement methodology and GB10 hardware envelope

All benchmarks ran uncontested on a single NVIDIA DGX Spark GB10 host (`sm_121a`, `48` SMs, `24 MiB` L2 cache, `119.6 GiB` unified LPDDR5X, `255` to `259 GB/s` sustained `cudaMalloc` streaming bandwidth, CUDA 13.5, cuBLASLt 13.10). See [`docs/hardware_profile.md`](hardware_profile.md) for the full microbenchmark and roofline profile.

- **Sampling default.** Measurements use deterministic greedy decoding (`temperature = 0.0`) unless a table explicitly specifies a stochastic setting (such as `T=0.7, k=20`).
- **A/B discipline.** Relative speedups come from interleaved A/B runs on the same build environment and warm GPU state.
- **Checkpoints.** Qwen4-35B-A3B numbers use `models/qwen4_recipe_b_plus_h2.q4gb10` (`21.7 GB`, `--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Inkling-2-Mini numbers use `models/Inkling-2-Mini` (`--kv-fp8 --dense-int8 --dspark-nvfp4`). Mistral 5 Nano numbers use `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `--arch m5`, canonical zero-flag default `R5` MSE-NVFP4 where `--dense-mode auto` selects `nvfp4`): native `MXFP4` routed experts with zero-VRAM in-place load-time `w2_col` transpose across trunk and MTP (`+0.000000 GiB` VRAM, `+0.052 s` load delta), ReLU² activation-sparse FC2 decode and verify (`82.19%` empirical zeros across `344M` real neuron evaluations, `T=1` split-K sparse FC2, `T=2..8` pair/singleton sparse FC2, dense col-major `c16/c32`, `SPARKLES_M5_SPARSE_FC2=0` kill switch), persistent `192`-CTA dynamic-M decode kernels (`79/96` regs, atomic work-stealing, `M_TILE=128` 2-pass Up-Proj for `T=5..8`), and Early-TMA MXFP4 prefill pairing 2-CTA TMA64 double-prefetch up-projection with TMA `SWIZZLE_128B` Latin-Square `OMMA.SF.16864` down-projection directly from `w2_col` (`ldmatrix.m8n8.x4.trans` nibble-transpose, fused acc-zero, L2 discard); on-load per-group MSE-optimal NVFP4 non-attention dense weights (`k_quantize_bf16_to_nvfp4_blocks_mse` and exact Frobenius norm compensation `k_apply_nvfp4_norm_comp`, with `k_linear_nvfp4_t1_fast`, `k_linear_nvfp4_tm_smem`, 256-bit `k_linear_nvfp4_hmma_k256`, `192`-CTA `fc1_latent`, `lm_head` `ST_EF` at `T=16`, and Stage-2 fused 0-ULP `Clamped ReLU²` in SM121 2-term NVFP4 `OMMA.SF.16864` Early-TMA prefill); attention, router, `lm_head`, DSA indexer, and MTP kept in `MXFP8` or `BF16` (`--dense-mode fp8` and `--dense-mode bf16` remain opt-in fallbacks); fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²` decode, shared exact 2-stage Q2 greedy `lm_head` (`src/core/lm_head_q2.cuh`, `+0.313 GiB` VRAM, `12.7 ms` on-GPU build, `--no-lm-head-q2` / `SPARKLES_M5_LM_HEAD_Q2=0` opt-out); split `196K / 65K` Q2 MTP draft head reusing resident `eng->q2_lm_head` (`-108.0 MiB` VRAM, `41 us` O(1) 32-bin histogram Top-64 exact rescore, `SPARKLES_M5_MTP_Q2_DRAFT=0` ablation override); persistent ring WY GDP prefill (`k_gdp_wy_ring_f16`, `3.56 MiB` L2 ring, fused `k_gdp_discard_l2` and `RMSNormGated`); default-on SM121 PDL (`SPARKLES_M5_PDL=0` opt-out); Group-32 `FP8` KV cache and `FP8` DSA Lightning Indexer on `VmmSlab` certified to `1M` context with phase-disjoint 3-pass ragged super-batch attention and per-lane range-mapped MTP VMM slabs (`5ead7fc`); hybrid `M5ConsensusSuffix` (`Tier-0/1/2`, `--no-suffix` opt-out) with adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` `MTP-3`; C4 SRPT decoupled batched spec ticks and exact `N-1` immediate CoW replay (`303037e`); V15 tokenizer hardening (`7ecf3af`); and zero-overhead CUDA-Graph-safe `.svec` steering. Muse-Glimmer-1.5-30B numbers use Meta's official QAD ModelOpt NVFP4 checkpoint `models/Muse-Glimmer-1.5-30B-NVFP4` (`17.4 GB`) with auto-discovered sibling DFlash-2 assistant `models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.87 GB`), exact 2-stage Q2 greedy `lm_head`, 2-term BF16-P `HMMA.16816` FA2 + Early-TMA prefill (`--prefill-chunk 512`), `VmmSlab` KV (BF16 or optional `--kv-nvfp4`), hybrid CPU `SuffixIndex`, and 50-layer ViT-G/14 vision.
- **Historical ledgers.** Per-sprint experiment logs and superseded intermediate ablations live on `autoresearch/qwen4-gb10`, `autoresearch/inkling2-gb10`, `autoresearch/m5-nano-gb10` (Sprint 1 to Wave 18), and `autoresearch/glimmer-gb10`.

---

## 2. Qwen4-35B-A3B (`v1.9.0`)

### Cross-engine comparison

| Engine and configuration | Quantization and state | Speculation | `c1` decode (tok/s) | Prefill (tok/s) | Concurrency | Peak RAM | Startup |
|---|---|---|---:|---:|---:|---:|---:|
| Sparkles `v1.9.0` H2 (plain) | Block-16 GPTQ NVFP4, FP8 PLE/Idx, NVFP4 KV, BF16 GDN, VMM KV | Off | `81.61` (`81.3%` DRAM) | `7,535` (`4K`) / `7,665` (`8K`) / `7,227` (`32K`) / `7,115` (`128K`) canonical W4A16; `7,844` / `8,195` / `7,994` / `7,803` opt-in `nvfp4_2term` | `c1` to `c32` | `46.15 GB` (`128K c1`) | `~2.8 s` warm |
| Sparkles `v1.9.0` H2 (zero-flag server) | Same H2 stack, VMM demand-paged KV, Cortex-X925 P-core pinning | Leviathan sampled and chained DFlash2 (`kd=10..14`), SuffixIndex, adaptive `B=32` MTP-1 to MTP-3 | `161.1` greedy 6-domain mean; `151.24` sampled `T=0.7 k=20`; `139.03` sampled `T=1.0 k=0` | Same W4A16 canonical and opt-in `nvfp4_2term` | `c4` `337.70` code / `698.84` JSON; `B=32` `1,809.40` (`4K`) / `1,703.48` (`8K`); `c32` SSE `949.28` `code_json` | `50.88 GB` (`1M c32`), `50.82 GB` (`128K c32`) | `~3.5 s` warm (`18.3 s` cold) |
| Sparkles H2 (`--ple-disk`) | Same H2 stack with disk-paged FP8 PLE | Same tiered DFlash2, SuffixIndex, adaptive MTP | `170.7` code (`0.000e+00` logit diff) | `8,382` warm / `8,302` cold (`8K`, legacy W4A4) | `c1` to `c32` | `40.28 GB` (`1M c32`, `-20.47 GB`) | `9.02 s` cold (`2.03x`) |
| `vLLM` NVFP4 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense, FP8 PLE/KV | MTP-1 | `52.9` prose / `56.9` code | `~6,110` (`8K`) / `~6,387` (`32K`) | Continuous | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (`400t`) | `~1,900` (`8K`) / `~4,300` (`32K`) | Continuous | `~90 GiB` | `~525 s` |
| `antirez/ds4` (`83356ca`) | `Q4_K` routed experts, BF16 dense/LM-head, FP16 KV, disk PLE | MTP-1 (`65K` draft) | `33.9` to `36.7` plain / `44.6` to `66.2` MTP | `1,758` (`8K`) / `1,752` (`16K`) | Single-session | `22.7 GiB` + disk PLE | `<2 s` |

### Single-user and low-concurrency decode (`c1` and `c4`)

Default-on lossless Leviathan sampled DFlash2 (`draft_tau = 1.00`, `slot_tau_slope = +0.02`, opt out with `SPARKLES_DF2_LEVIATHAN_SHAPE=0`) uses exact FP64 residual rejection sampling and adds `0.0%` overhead at `temperature = 0.0`.

| Workload | Baseline (tok/s) | Sparkles `v1.9.0` (tok/s) | Delta | Notes |
|---|---:|---:|---:|---|
| `c1` plain decode (`128t`) | n/a | `81.61` | `81.3%` DRAM | Zero speculative overhead |
| `c1` greedy DFlash2 (6-domain mean) | `161.1` | `161.1` | `0.0%` overhead | `6/6` domains bit-exact |
| `c1` adaptive MTP-3 (`--draft-vocab auto`) | n/a | `93.91` to `168.25` | `+1.5%` to `+10.5%` vs full vocab | `93.91` prose, `128.14` code, `141.90` math, `168.25` JSON, `96.04` multilingual |
| `c1` sampled Leviathan `T=0.7 k=20` (25 rollouts) | `146.43` | `151.24` | `+3.28%` | Mean accept/round `3.344` to `3.452` (`+3.23%`) |
| `c1` sampled Leviathan `T=1.0 k=0` (20 rollouts) | `133.63` | `139.03` | `+4.04%` | Mean accept/round `2.954` to `3.143` (`+6.38%`) |
| `B=2` sampled Leviathan `T=0.7 k=20` (agg) | `148.95` | `171.14` | `+14.90%` | Mean accept/round `2.204` to `2.563` (`+16.28%`) |
| `B=4` sampled Leviathan `T=0.7 k=20` (agg) | `204.64` | `215.59` | `+5.35%` | Mean accept/round `2.214` to `2.321` (`+4.84%`) |
| `c4` greedy Chained DFlash2 (code / JSON) | n/a | `337.70` / `698.84` | `400t`: `461.02` / `772.07` | 1-pass `N_TILE=16, K_TILE=256` batched MoE |
| Live E2E `c4 T=0.6` warm HTTP/SSE (agg) | `309.5` | `328.8` | `+6.2%` | Continuous batching |

### High-concurrency decode (`B=16`, `B=32`, and live `c32` SSE)

Multi-step `K1`-shared QSA verify reduces per-layer QSA launches from `24` to `7` (`0` extra allocations). Live `sparkles_server` pre-captures tiled FP8 `lm_head` online-argmax graphs (`lazy_graph_captures = 0`, warmup `1,919.7 ms`).

| Workload | Configuration | Aggregate (tok/s) | Per-user (tok/s) | Notes |
|---|---|---:|---:|---|
| Long-context `B=16 @ 4K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,242.55` | `77.66` | `3.432` avg accepted, `57.38 GB` peak |
| Long-context `B=16 @ 8K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,370.79` | `85.67` | `3.611` avg accepted, `57.83 GB` peak |
| Long-context `B=32 @ 4K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,809.40` | `56.54` | `3.373` avg accepted, `61.67 GB` peak |
| Long-context `B=32 @ 8K` (`64t`) | `--mtp 3 --draft-vocab 65536` | `1,703.48` | `53.23` | `3.290` avg accepted, `62.57 GB` peak |
| Standalone `B=32` adaptive MTP-3 (`128t`) | `--mtp 3 --mtp-adaptive` | `750.65` prose / `1,450.06` code / `1,035.98` math / `1,996.23` JSON / `1,070.07` multilingual | `23.46` to `62.38` | `95.0%` multilingual auto-escalation to full vocab |
| Live `c32` SSE `code_json` (`256t`, `T=0.0`) | `sparkles_server --mtp 3 --mtp-adaptive` | `949.28` avg (`982.17` peak) | `30.69` peak | `cached=0`, `lazy_graph_captures=0` |
| Live `c32` SSE `mixed6` (`256t`, `T=0.0`) | `sparkles_server --mtp 3 --mtp-adaptive` | `739.28` avg (`743.39` peak) | `23.23` peak | `cached=0`, `lazy_graph_captures=0` |
| Live `c32` SSE `code_json` (`256t`, `T=0.7`) | `sparkles_server --mtp 3 --mtp-adaptive` | `835.02` avg | `26.09` | 1-pass Top-20 GPU sampler (`+3.53%` on `mixed6 T=0.7 k=20`) |

### Prefill (`4K` to `128K`)

Default `--prefill-mode 1` runs W4A8 FP8 dense projections across all 40 layers with the SM121a W4A16 BF16 Tensor Core MoE kernel, `discard.global.L2` dead-buffer eviction, and WY `ldmatrix` ping-pong (`+1.02%` to `+2.19%` bit-exact over `v1.8.0`). Setting `SPARKLES_PREFILL_MOE=nvfp4_2term` opts into 2-term residual NVFP4 (`OMMA.SF.16864`) MoE prefill.

| Prefill MoE mode | `4K` (tok/s) | `8K` (tok/s) | `32K` (tok/s) | `128K` (tok/s) | Quality and vector gate |
|---|---:|---:|---:|---:|---|
| Canonical `w4a16` (`--prefill-mode 1`) | `7,535` | `7,665` | `7,227` | `7,115` | `+1.02%` to `+2.19%` bit-exact in `v1.9.0`; Redis C OOD delta PPL `-0.323%`; `qsa_boundary_2500` KL `0.040584` (`100.00%` Top-1); `4/4` offline vectors PASS |
| Opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term` | `7,844` | `8,195` | `7,994` | `7,803` | `+6.6%` to `+9.3%` prefill; `1.73x` to `2.05x` lower `qsa_boundary_2500` KL than `w4a8`; `4/4` offline vectors PASS |
| Opt-in `SPARKLES_PREFILL_MOE=w4a8` | `7,955` | `8,333` | n/a | n/a | `3/4` offline vectors PASS (higher throughput, looser KL) |

### Long context (`1M`), 4-tier OpenCode stress, memory, and latency

- **`1M` needle and decode.** At `1,047,000` tokens, plain `c1` decode sustains `73.59 tok/s` (`4/4` needles PASS across `128K`, `256K`, `512K`, and `1M`, including `M9X4V7KP` at `1M`).
- **4-tier live OpenCode stress gate.** One zero-flag `sparkles_server` process completed all four tiers (`burst` `c8` + 2 cancels at `32K`, `128k` `c10`, `256k` `c5`, and `1m` `c1` at `136.88 tok/s` live decode) in `951.7 s` with `24/24` `unittest` PASS, `219/219` valid tool calls, `0` restarts, `0` HTTP 5xx, `0` memory leaks, and clean `SIGTERM` exit `0`.
- **VMM demand-paged KV UMA savings (`src/core/vmm_slab.h`).** Startup UMA drops from `61.66` to `50.88 GB` (`-10.78 GB`) at `1M c32`, `54.64` to `50.82 GB` (`-3.82 GB`) at `128K c32`, and `48.19` to `46.15 GB` (`-2.03 GB`) at `128K c1`. Live `128K` prefill expands UMA to `46.85 GB` with `lazy_graph_captures = 0` (`SPARKLES_DISABLE_VMM=1` to opt out). Random 4K paged gather matches `cudaMalloc` bandwidth (`+0.24%`).
- **Low-memory `--ple-disk`, disk KV cache, Sarathi piggybacking, and P-core pinning.** `--ple-disk` lowers `1M c32` UMA by `20.47 GB` (`40.28 GB` on eager KV baseline) and cuts cold startup to `9.02 s` (`2.03x`). `--kv-disk-dir` cuts cold-restart TTFT to `0.51 s` at `32K` (`7.86x`) and `1.09 s` at `128K` (`17.33x`) with exact parity. Mixed `2x58.7K + 4dec` piggybacking lowers short TTFT by `53.3%` (`415.6 ms`) and ITL p99 by `46.2%` (`297.0 ms`). Default-on Cortex-X925 P-core pinning reduces `c1` TTFT jitter by `11.5%` (`3.02` to `2.67 ms` std, `p95` `85.72` to `84.53 ms`).

### Vision encoder (`27`-layer CUDA ViT)

| Resolution | ViT patches / tokens | BF16 ViT (`--bench-vit`) | Opt-in `--vision-fp8` | Speedup |
|---|---:|---:|---:|---:|
| `384x192` | `288` / `72` | `6.53 ms` | `4.07 ms` | `1.60x` |
| `768x768` | `2,304` / `576` | `40.49 ms` | `32.83 ms` | `1.23x` |
| `1024x1024` | `4,096` / `1,024` | `83.62 ms` | `75.02 ms` | `1.11x` |
| `1536x1536` | `9,216` / `2,304` | `277.01 ms` | `257.99 ms` | `1.07x` |

`--vision-fp8` shrinks ViT weight VRAM from `893.4 MB` to `462.2 MB` (`-431.2 MB`) and matches BF16 ViT bit-exact across `85/85` Mode 3 E2E tokens. Live multimodal E2E passes `12/12` checks with `0.0%` text-only overhead.

### Quality baselines (`344` paired and `hard-smoke`)

Exact paired greedy evaluation (non-thinking, unsteered) comparing the `110 GB` BF16 reference (`15.27 tok/s`) against `21.7 GB` Sparkles H2 NVFP4 (`307` to `326 tok/s`, `~20x` faster):

| Suite | Matched N | Exact BF16 | Sparkles H2 NVFP4 | Retention | McNemar `p` |
|---|---:|---:|---:|---:|---:|
| HumanEval | `164` | `92.07%` (`151/164`) | `95.12%` (`156/164`) | `103.31%` | `0.1797` |
| GSM8K | `60` | `98.33%` (`59/60`) | `95.00%` (`57/60`) | `96.61%` | `0.5000` |
| MMLU-Pro (`5`/subject) | `70` | `75.71%` (`53/70`) | `77.14%` (`54/70`) | `101.89%` | `1.0000` |
| IFEval (prompt strict) | `50` | `70.00%` (`35/50`) | `74.00%` (`37/50`) | `105.71%` | `0.7266` |
| **Pooled** | **`344`** | **`86.63%` (`298/344`)** | **`88.37%` (`304/344`)** | **`102.01%`** | **`0.3616`** |

On the curated `hard-smoke` suite (`12` items, greedy), `v1.9.0` scores `11/12` (`91.67%`, `3/3` MMLU-Pro, `2/3` Olympiad math, `3/3` LiveBench, `3/3` Code security, `257.3 agg tok/s`, DFlash2 `6.906` accept/round), matching `bench/baselines/qwen4_v1_8_0_hard_smoke.json`. `make test-vectors-qwen4` passes `4/4` with `0.00000` diff and KL.

### Canonical Qwen4 CLI recipes

```bash
# Universal zero-flag server (c1 to c32, 1K to 1M context, VMM KV, Leviathan DFlash2)
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10

# Adaptive batched MTP-3 with auto 64K draft shortlist and opt-in FP8 ViT
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --mtp 3 --mtp-adaptive --draft-vocab auto --vision-fp8

# Low-memory 1M server with disk PLE and persistent disk KV prefix cache
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-disk --kv-disk-dir /var/cache/sparkles_kv --kv-disk-max-gb 32

# Opt-in 2-term residual NVFP4 MoE prefill and standalone B=32 adaptive MTP-3
SPARKLES_PREFILL_MOE=nvfp4_2term ./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --prefill-mode 1 \
  --token-ids-file prompt_ids.txt --max-tokens 16 --bench

./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --mtp 3 --mtp-adaptive --draft-vocab auto \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-reps 2 --bench
```

---

## 3. Inkling-2-Mini (Sprint 12)

Measured on `models/Inkling-2-Mini` (`30B-A3B` looped MoE, `--kv-fp8 --dense-int8 --dspark-nvfp4 --prefill-chunk 4096`) with native SM121 Early-TMA 2-term NVFP4 MoE prefill (`L0` to `L19`, default on, `SPARKLES_PREFILL_MOE=w4a16` opt-out), SM121 MXFP8 `OMMA.SF.16832` dense and `L20` to `L23` MoE prefill (`SPARKLES_INK2_DENSE_PREFILL=bf16` and `SPARKLES_PREFILL_MXFP8_MOE=bf16` opt-outs), bit-exact BF16-rounded on-the-fly `FUSE_REL` attention, Ozaki 2-term fused `MessageGate` + RMSNorm (`M >= 256`), 2D vectorized `sconv` prefill, shared exact 2-stage Q2 greedy `lm_head` (`SPARKLES_DISABLE_Q2_LM_HEAD=1` opt-out), calibrated lossless adaptive `B=1` DSpark depth (`K_ver in {2, 3, 4, 6, 8}`, `SPARKLES_INK2_ADAPTIVE_K=0` opt-out), zero-`-lcuda` CUDA VMM demand-paged Full, SWA, and DSpark Layer-1 KV, 256B-aligned `d_phase_arena`, 1-pass Top-20 GPU sampling, default-on lossless Leviathan sampled DSpark, and C4 SRPT decoupled speculative scheduling (`303037e`).

### Decode, concurrency, long context, and memory

| Gate or workload | Measured result | Notes |
|---|---|---|
| `c1` calibrated decode (`256t`, greedy + Q2 + adaptive `K_ver`) | Prose 3-prompt mean `64.73 tok/s` (`+26.48%`, peak `+49.04%` on `prose_hist`); structured 3-prompt mean `112.43 tok/s` (`+7.35%`); pure AR `K=1` `55.77 tok/s` (`+7.2%`) | `512/512` bit-exact greedy code match (`Q2` ON `75.28` vs OFF `72.73 tok/s`, `0` mismatches); `0` cross-request `K_ver` contamination on `restore_snapshot` |
| `c1` Leviathan sampled DSpark (`T=0.7, k=20, p=0.95`) | `prose_hist` `56.42 tok/s` (`+34.12%`); `code_py` `109.94 tok/s` (`+40.55%`) | Adaptive `K_ver` + 1-pass Top-20 GPU sampler (`97.9 us` at `c16`, `156.1 us` at `c32`, `12.4x` to `19.4x`) |
| Live serving concurrency (`292t` uncached + `c16`/`c32`) | `C1` `80.25`, `C2` `100.63`, `C4` `196.99`, `C8` `226.60 agg tok/s`; `c32` `959.5` greedy / `478.0` sampled mixed / `524.1` sampled code/JSON | 4-turn tool-call + `tool_result` smoke PASS (`0` HTTP 502); `lazy_graph_captures = 0`, `q2_lm_head = true`, `vmm_active = true` |
| Cold prefill and `8K` to `256K` needle gate (`chunk=4096`) | `1K` `4,229`; `8K` `5,166` (`5,068` needle / `84.9` dec, `+84.0%`); `32K` `4,541` (`4,510` / `84.3`, `+73.8%`); `128K` `2,785` / `65.1` (`+38.4%`); `256K` `2,030` / `54.8` (`+30.9%`): `12/12` PASS | Single-boot `--batch-cases` sweep (`peak RAM 44.08 GiB`, `19.63 GB` GPU); `1024t` KL vs W4A16 BF16 `kl_mean = 0.00185`, `16/16` tokens |
| Zero-`-lcuda` VMM UMA (`Full + SWA + DSpark`) | `c1 @ 1M`: `19.64 GB` GPU (`19,672 MiB` reserved, `8 MiB` idle mapped, `79.59 GiB` OS `MemAvailable`); `c32 @ 1M`: `20.38 GB` (`614.66 GiB` VA) | `0` `libcuda.so` `DT_NEEDED`, `-77.9 MiB` `d_phase_arena` (`M=1024`), `lazy_graph_captures = 0`, clean `SIGTERM rc=0` |
| Disk prefix cache (`--kv-disk-dir`) and `.svec` steering | `8.4K` prompt `1,867.3 ms` cold to `459.5 ms` warm TTFT (`4.06x`, `8,192/8,377` cached); `.svec` (`48L, H=2304`) + protocols PASS | Exact cold-restart parity, changed-fingerprint miss, corrupted `.skv` rejection, `initcheck` `0` errors spill+restore (`tests/test_inkling2_serving.py`) |
| Multimodal Vision E2E (`23`-layer ViT) | `100%` PASS (BF16 `19.64 GB` and `--vision-fp8` `19.43 GB`, `8/8` agreement, `-195.4 MiB`) | OpenAI and Anthropic endpoints, anti-collision, `640x640` chunk-split parity (`tests/test_inkling2_vision_e2e.py`) |
| Quality, vectors, and sanitizer | `hard-smoke` (`c=4`) `11/12` (`91.67%`, `98.8 agg tok/s`, `+39.9%` vs Sprint 11 `70.6`, `accept = 4.10`); `4/4` vectors PASS (`0.00000` diff/KL) | `3/3` MMLU-Pro (`155.6`), `2/3` Olympiad math (`142.5`), `3/3` LiveBench (`112.2`), `3/3` Code security (`47.3`); `624/624` and `2,184/2,184` `STACK:0 LOCAL:0`; `0` `CALL.REL`; sanitizer clean (`test_dspark_parity` 4/4 tools, `test_lm_head_q2`, `test_sm121_nvfp4_prefill`, `inkling2_engine` `2100t`+`T=0.7` `memcheck`, serving `initcheck`) |

### Canonical Inkling-2-Mini CLI recipes

```bash
# Production server with VMM FP8 KV, INT8 dense, exact Q2 lm_head, adaptive Leviathan DSpark, and 4096 prefill chunks
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --prefill-chunk 4096 --kv-disk-dir /var/cache/sparkles_ink2_kv

# Opt-out toggles for NVFP4/MXFP8 prefill, Q2 greedy lm_head, adaptive K_ver, VMM KV, or Leviathan shaping
SPARKLES_PREFILL_MOE=w4a16 SPARKLES_INK2_DENSE_PREFILL=bf16 SPARKLES_DISABLE_Q2_LM_HEAD=1 \
  SPARKLES_INK2_ADAPTIVE_K=0 ./build/inkling2_engine --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --token-ids-file prompt_ids.txt --max-tokens 16
```

---

## 4. Mistral 5 Nano (Wave 18 certified)

Measured on `models/Mistral-5-Nano` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total and `6.7B` active parameters, `--arch m5`, Tekken V15 tokenizer, and `default_min_p = 0.005`) at Wave 18 (`39bd5ae` on `origin/main`, plus `5ead7fc` multi-slot `128K` hardening, ledger `f7d91c6`, Sprint 1 to Wave 18), unified on top of `303037e` (cross-model C4 SRPT decoupled batched speculation tick and exact `N-1` immediate replay checkpoint) and `906e483` (`v2.0.0`). Nano runs 44 merged layers built from 3-stream Wide Residual, 3-Householder GDP, NoPE MQA with a 4-head DSA Lightning Indexer (`topk = 2048`), 512-expert top-10 Shortcut Latent MoE with a shared expert and Clamped Squared-ReLU, hybrid `M5ConsensusSuffix`, adaptive deep MTP `k=4..7` (`B == 1`) and batched `c1..c8` `mtp_history` MTP-3 with a split `196K / 65K` Q2 draft head, shared exact 2-stage Q2 greedy `lm_head`, and 30-layer Pixtral Vision.

Wave 18 keeps the canonical zero-flag R5 MSE-NVFP4 default (`--dense-mode auto` selects `nvfp4`, preserving Wave 17 fidelity gains of `-39.5%` mean KL and `-63.7%` max KL vs Wave 16 absmax NVFP4, `-23.4%` Long `32K` delta NLL vs FP8, and `-1.42 GiB` VRAM vs FP8; `--dense-mode fp8` and `--dense-mode bf16` remain opt-in fallbacks) and transposes MXFP4 MoE down-projection weights in place at load time into neuron-major `w2_col` (`+0.000000 GiB` permanent VRAM, `17.09 s` cold load, `+0.052 s` delta) across both trunk and MTP 1-layer MoE. ReLU² activation-sparse FC2 uses the `82.19%` empirical exact-zero rate measured across `344M` real `Clamped ReLU²` neuron evaluations to skip zero-activation rows (`SPARKLES_M5_SPARSE_FC2=0` kill switch), cutting `nsys`-verified `T=1` FC2 Stage 1 latency from `84.53` to `33.93 us/layer` (`-59.9%`, `2.49x` faster, `-1.417 ms/tok`). On prefill, a TMA `SWIZZLE_128B` Latin-Square `OMMA.SF.16864` kernel runs zero-bank-conflict `ldmatrix.m8n8.x4.trans` register nibble-transpose directly from `w2_col`, cutting `4K` prefill MoE down-projection from `93.21` to `86.32 ms` (`-7.4%`).

At Wave 18, canonical zero-flag R5 MSE-NVFP4 runs `69.52` to `69.75 tok/s` pure AR `c1` (`--batch-cases`, `+9.0%` to `+9.5%` vs Wave 17 `63.5` to `63.9`; standalone `--no-mtp` `71.7` to `72.1 tok/s`; `ar_code_512` `69.60 tok/s`, `Q2=1` vs `Q2=0` `512/512` bit-exact), `111.17 tok/s` `math_short` (`+3.5%`), `110.40` `json_clean` (`+6.8%`, `68/68` exact), `133.07` `code_raw` (`+9.4%`, `128/128` exact), `100.20` `prose_greedy` (`+11.1%`, `128/128` exact), and `146.57` `rm_structured` (`945t`, `+9.7%`, `945/945` exact) under adaptive MTP-7, hybrid suffix, and the split `196K / 65K` Q2 draft head. Raw prefill (`--prefill-chunk 4096 --no-mtp`, `100%` first-token exact) reaches `8,233.1 peak / 8,188.3 avg tok/s` at `4,096t` (`+1.1%`), `7,886.5 peak / 7,864.6 avg tok/s` at `32,768t` (`+0.9%`), and `7,031.0 tok/s` at `131,072t` (`+0.5%`). Live serving concurrency (`--max-batch 32 --max-ctx 4096`, `53.7 GiB` GPU / `51.3 GiB` engine, `76.84 GiB` peak UMA) reaches `82.78 tok/s` at `c1` (`+16.9%`), `145.48` on `struct_c1` (`+12.3%`), `586.76` at `c32` (`+16.3%`, `18.34`/stream), `967.43` on `64t` warm `c32` (`+33.7%`), and `6.056 s` wall / `162.47 agg tok/s` (`+28.6%`) / `0.362 s` worst max gap on staggered C4 SRPT. Curated `hard-smoke` (`12` items, `c=4`) scores `12/12` (`100.00%`) at `141.4 agg tok/s` (`+3.4%` vs Wave 17 `136.7`), Wave 14C full `hard-32` (`32/32`) remains certified, and real-workload Q2 screening logs `0 / 32,919` (`0.0000%`) fallbacks.

### Axis 1: Single-user decode and prefill (`c1`, `--no-vision`)

Wave 18 production commits on `origin/main` (`5ead7fc..39bd5ae`):

- **Zero-VRAM load-time `w2` to `w2_col` transpose (`39bd5ae`).** Transposes MoE down-projection weights in place from `[n_exp, D_lat=768, H_exp/2=2048]` to `[n_exp, H_exp=4096, D_lat/2=384]` and MXFP4 scales from `[n_exp, 768, 128]` to `[n_exp, 128, 768]` overlapping NVMe `BulkCopyQueue` (`+0.000000 GiB` permanent VRAM, cold load `17.09 s`, `+0.052 s` delta) across both trunk layers and MTP 1-layer MoE.
- **ReLU² activation-sparse FC2 decode and verify (`39bd5ae`, `SPARKLES_M5_SPARSE_FC2=0` kill switch).** Skips zero-activation rows in FC2 using the `82.19%` empirical exact-zero rate measured across `344M` real `Clamped ReLU²` neuron evaluations (`T=1` split-K sparse FC2, `T=2..8` pair/singleton sparse FC2, and dense col-major `c16/c32`), cutting `nsys`-verified `T=1` FC2 Stage 1 latency from `84.53` to `33.93 us/layer` (`-59.9%`, `2.49x` faster, `-1.417 ms/tok`).
- **TMA `SWIZZLE_128B` Latin-Square `OMMA.SF.16864` prefill down (`39bd5ae`).** Runs zero-bank-conflict `ldmatrix.m8n8.x4.trans` register nibble-transpose feeding `OMMA.SF.16864` directly from `w2_col`, cutting `4K` prefill MoE down-projection from `93.21` to `86.32 ms` (`-7.4%`).
- **Multi-slot `4x128K` hardening (`5ead7fc`, Issue #7).** Splits ragged super-batch attention into three disjoint passes (`kv_write`, `sdsa_select_topk`, `nope_mqa_prefill`), gathers completing-slot epilogue hidden vectors into persistent `d_moe_routed_in`, and maps MTP VMM slabs per lane (`VmmSlab::ensure_range_mapped`).

| Workload | Measured result | Notes |
|---|---|---|
| Engine memory (`--no-vision`, canonical R5 default) | `51.3 GiB` GPU (`51.32 GiB` exact) | `+0.000000 GiB` permanent VRAM vs Wave 17 for in-place `w2_col` transpose; cold load `17.09 s` (`+0.052 s` delta); `-1.42 GiB` vs FP8 (`53.06 GiB`) |
| Server boot (`B=32, 4K`, `VmmSlab`, Wave 16 warm baseline) | `5.45 s` warm load / `6.61 s` ready | `MemFree >= 53 GiB` during load, `+0.313 GiB` / `12.7 ms` Q2 `lm_head` on-GPU build, `lazy_graph_captures = 0` |
| Server boot (`--max-ctx 1048576`, `1M`, `VmmSlab`, Wave 14C) | `53.01 GiB` GPU alloc | `65,536` `VmmSlab` pages, `d_sdsa_scores <= 256 MiB`, `2.87 GiB` peak server `VmRSS`, `87.27 GiB` peak UMA, `lazy_graph_captures = 0` |
| Pure AR `c1` (canonical R5 zero-flag, `--batch-cases`, greedy) | `69.52` to `69.75 tok/s` (`ar_code_512` `69.60`; standalone `--no-mtp` `71.7` to `72.1`) | `+9.0%` to `+9.5%` vs Wave 17 (`63.5` to `63.9`); `Q2=1` vs `Q2=0` `512/512` bit-exact; `T=1` FC2 Stage 1 `84.53` to `33.93 us/layer` (`-59.9%`, `2.49x`) |
| Adaptive MTP-7 + Hybrid Suffix + 196K/65K Q2 Draft `c1` (canonical R5) | `111.17` `math_short` (`+3.5%`), `110.40` `json_clean` (`+6.8%`, `68/68` exact), `133.07` `code_raw` (`+9.4%`, `128/128` exact), `100.20` `prose_greedy` (`+11.1%`, `128/128` exact) | `8/8` MTP cases beat Wave 17 (`+2.0%` to `+11.1%`); `T=2..8` pair/singleton ReLU² sparse FC2 on `w2_col` |
| RigMark-style long decode `c1` (canonical R5 zero-flag) | `146.57` `rm_structured` (`945t`, `+9.7%`, `945/945` exact), `82.97` `rm_code` (`1024t`, `+9.4%`), `78.06` `rm_prose` (`1024t`, `+3.4%`), `83.75` `code_edit_512` (`+2.0%`) | `0 / 32,919` (`0.0000%`) Q2 fallbacks across real workloads |
| Opt-in `--dense-mode fp8` smoke (`4/4` PASS) | `49.8` to `50.0` AR; `81.0` to `91.6` MTP | `53.06 GiB` GPU, opt-in fallback retained |
| `4,096t` prefill (`--prefill-chunk 4096 --no-mtp`) | `8,233.1 peak / 8,188.3 avg tok/s` (`+1.1%`) | `100%` first-token exact; TMA `SWIZZLE_128B` Latin-Square `OMMA.SF.16864` cuts `4K` MoE down from `93.21` to `86.32 ms` (`-7.4%`) |
| `32,768t` raw prefill (`--prefill-chunk 4096 --no-mtp`) | `7,886.5 peak / 7,864.6 avg tok/s` (`+0.9%`) | `100%` first-token exact; canonical R5 zero-flag |
| `131,072t` (`128K`) raw prefill (`--prefill-chunk 4096 --no-mtp`) | `7,031.0 tok/s` (`+0.5%`) | `100%` first-token exact; 3-CTA/SM `LDG.256` sparse MQA (`ctx > 49,152`) and 3-CTA/SM SDSA Top-K |

### Axis 2: Long-context needles (`32K`, `128K`, `256K`, and `1M`)

Measured with `--no-vision` and active MTP. Both trunk attention and MTP run the native Group-32 `FP8` DSA Lightning Indexer on `VmmSlab` (`k_sdsa_score_rows_fp8_d128_qmma` with uniform scale loads, monotonic BF16 scores, 3-CTA/SM exact ascending-index 2-pass `12+4`-bit radix Top-K, and L2 sub-batching). At Wave 18, canonical zero-flag `32K` (`--max-batch 4 --max-ctx 32768`) passes `3/3` needles at `7,049.6 tok/s` cold server prefill, sustains `92.65` to `113.44 tok/s` active MTP decode, completes exact `N-1` CoW replay (`cached=31,747/31,748`, `text_exact=True`) in `29.35 ms` (`141.9x`), and holds `52.789 GiB` GPU (`+0.0000 GiB`), `2.066 GiB` `peak_rss`, and `75.80 GiB` peak UMA (`lazy_graph_captures = 0`, `SIGTERM rc = 0`). With `5ead7fc` (Issue #7) multi-slot `4x128K` hardening, `tests/test_m5_concurrent_128k.py` completes `4x128K` simultaneous uncached retrieval (`512,022t`) in `77.8 s` (`6,584 tok/s`) with `4/4` exact passkeys, `0` cross-request leakage, `55.36 GiB` GPU, and `78.04 GiB` UMA. Wave 14C full `1M` (`1,048,576`) certification numbers remain retained below: cold `1,003,835`-token prefill runs at `3,079.8 tok/s` (`325.94 s`, `2.20x` faster than Wave 10B `715.68 s`), retrieves `3/3` exact needles at `10%`, `50%`, and `90%` depth, completes `99.997%` cache hits in `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`), and sustains `52.50 tok/s` pooled (peak `58.42 tok/s`) active MTP at `2.87 GiB` peak server `VmRSS` and `87.27 GiB / 119.63 GiB` peak UMA (`+8.67 GiB` net boot-to-`1M` UMA delta).

| Context length | Prefill throughput (TTFT) | Active MTP decode | Memory and graph state |
|---|---|---|---|
| `32K` (`--max-batch 4 --max-ctx 32768`, Wave 18 canonical R5) | `7,049.6 tok/s` live cold; exact `N-1` CoW replay (`cached=31,747/31,748`) `29.35 ms` (`141.9x`, `text_exact=True`); Wave 18 raw `32,768t` `7,886.5 peak / 7,864.6 avg tok/s` (`+0.9%`) | `92.65` to `113.44 tok/s` (`3/3` exact needles PASS) | `52.789 GiB` GPU (`+0.0000 GiB`), `2.066 GiB` `peak_rss`, `75.80 GiB` peak UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| `128K` (`--max-ctx 131072`) and live `4x128K` (`5ead7fc`) | Wave 18 raw `131,072t` `7,031.0 tok/s` (`+0.5%`); live `4x128K` simultaneous uncached (`512,022t`, `tests/test_m5_concurrent_128k.py`) `6,584 tok/s` (`77.8 s` wall); single-slot live needle (`125,923t`) `4,359.7 tok/s` (`28.88 s` TTFT) | `4/4` exact (`0` leakage) on `4x128K`; `56.53` to `70.48 tok/s` single-slot live needle | `4x128K`: `55.36 GiB` GPU, `78.04 GiB` UMA, `lazy_graph_captures = 0`; single-slot `128K`: `55.47 GiB` GPU (`+0.83 GiB` `VmmSlab`) |
| `256K` (`249,906t`, `--max-ctx 262144`) | `3,162.3 tok/s` (`79.03 s` TTFT) | `60.97` to `64.44 tok/s` | `58.28 GiB` GPU alloc / `69.76 GiB` peak UMA (`+42.24 GiB` headroom to `112.0 GiB` ceiling), `lazy_graph_captures = 0`, exact passkey PASS |
| `1M` (`1,048,576t`, `1,003,835t` prompt, Wave 14C retained) | `3,079.8 tok/s` (`325.94 s` cold, `2.20x` faster vs Wave 10B `715.68 s`); `99.997%` cache hits `0.294 s` (`1,107x`) and `0.318 s` (`1,026x`) TTFT | `52.50 tok/s` pooled (peak `58.42 tok/s`, `54.12%` accept) | `53.01` to `59.64 GiB` GPU (`+6.63 GiB` `VmmSlab`, `65,536` pages), peak server `VmRSS` `2.87 GiB` (`6.34x` smaller / `-15.34 GiB` vs Wave 10B `18.21 GiB`), peak UMA `87.27 / 119.63 GiB` (`+24.73 GiB` below `112.0 GiB` ceiling, `+8.67 GiB` net boot-to-`1M` UMA delta), `lazy_graph_captures = 0`, `3/3` exact needles at `10%`, `50%`, and `90%` depth |

### Axis 3: Live serving concurrency, `/tokenize`, disk KV, and Pixtral vision

Live HTTP/SSE concurrency runs zero-flag canonical R5 MSE-NVFP4 (`sparkles_server --arch m5 --model models/Mistral-5-Nano --max-batch 32 --max-ctx 4096 --no-vision`, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0`). Single-stream `B == 1` pairs `Tier-0/1` hybrid `M5ConsensusSuffix` with adaptive deep MTP `k=4..7` (`width <= 8`, `--mtp-depth <0..7>`, default `7` adaptive), ReLU² activation-sparse FC2 on `w2_col`, and the split `196K / 65K` Q2 MTP draft head over pre-warmed `K in {2, 3, 4, 6, 8}` graphs and demand-paged `VmmSlab` deep GDP checkpoints. Batched `c2..c8` serving clamps MTP depth `<= 3` (`B=1..8, K=2..4` Fork-Join CUDA Graphs) alongside `T=2..8` pair/singleton sparse FC2, `Tier-2` batched all-hit suffix bypass, SM121 PDL, C4 SRPT decoupled batched speculation ticks (`303037e`), fused `WideWrite+WideReadRMSNorm`, fused `Linear + Clamped ReLU²`, transactional EOS rollback, `T=2..8` 2-CTA register-resident GDP verify, and Shared-Expert Fork-Join overlap. Higher concurrency (`c9..c32`) switches to batched Fork-Join decode using the dense column-major `c16/c32` path on `w2_col` and the shared exact 2-stage Q2 greedy `lm_head`.

On the Wave 18 live serving concurrency sweep (`c1` to `c32`, `max-batch=32`, `max-ctx=4096`, `256t` uncached code prompts with `reasoning_effort=low`, `struct_c1`, and `64t` warm `c32`), canonical zero-flag R5 MSE-NVFP4 (`53.7 GiB` GPU / `51.3 GiB` engine, `76.84 GiB` peak UMA, `Q2` fallback `0 / 32,919` across real workloads) delivers `82.78 tok/s` at `c1` (`+16.9%` vs Wave 17; `struct_c1` `145.48 tok/s`, `+12.3%`), `123.71` at `c2` (`+5.5%`), `198.72` at `c4` (`+17.6%`), `289.10` at `c8` (`+12.8%`), `414.17` at `c16` (`+23.4%`), and `586.76 tok/s` at `c32` (`+16.3%`, `18.34`/stream), plus `967.43 agg tok/s` on `64t` warm `c32` (`+33.7%` vs Wave 17 `723.46`). Staggered C4 SRPT completes in `6.056 s` wall time at `162.47 agg tok/s` (`+28.6%`) with `0.362 s` worst max gap. Opt-in `--dense-mode fp8` remains verified on smoke (`4/4` PASS, `53.06 GiB` engine GPU). Model-agnostic CPU-only `POST /tokenize` (`7a2a062`) handles vLLM and OpenAI `prompt` and `messages` modes across `--arch qwen4|inkling2|m5` without acquiring the GPU scheduler lock.

| Concurrency or subsystem | Wave 18 canonical R5 (`--dense-mode auto`) | Notes |
|---|---|---|
| Live HTTP/SSE `c1` (`256t` uncached code, `reasoning_effort=low`) | `82.78 tok/s` (`+16.9%`) | `0` HTTP 5xx, `lazy_graph_captures = 0`, ReLU² sparse FC2 + `Tier-0/1` `M5ConsensusSuffix` + deep MTP `k=4..7` + split `196K/65K` Q2 draft + Q2 greedy `lm_head` |
| Live HTTP/SSE `struct_c1` | `145.48 tok/s` (`+12.3%`) | Wave 18 `w2_col` sparse FC2 + adaptive MTP-7 + hybrid suffix |
| Live HTTP/SSE `c2` (`256t` uncached code) | `123.71 tok/s` (`+5.5%`) | `T=2..8` sparse FC2 + `Tier-2` batched all-hit suffix bypass + batched `MTP-3` (`<= 3` clamp) + Q2 greedy `lm_head` |
| Live HTTP/SSE `c4` (`256t` uncached code) | `198.72 tok/s` (`+17.6%`) | `T=2..8` sparse FC2 + batched `MTP-3` + `Tier-2` suffix bypass + SM121 PDL + Q2 greedy `lm_head` |
| Live HTTP/SSE `c8` (`256t` uncached code) | `289.10 tok/s` (`+12.8%`) | `T=2..8` sparse FC2 + batched `MTP-3` + persistent MoE with work-stealing + Q2 greedy `lm_head` |
| Live HTTP/SSE `c16` (`256t` uncached code) | `414.17 tok/s` (`+23.4%`) | Batched Fork-Join decode (dense col-major `c16/c32` `w2_col` MoE + `k_linear_nvfp4_hmma_k256` + Q2 greedy `lm_head`) |
| Live HTTP/SSE `c32` (`256t` uncached code / `64t` warm) | `586.76` (`+16.3%`, `18.34`/stream) / `967.43` `64t` warm (`+33.7%`) | `53.7 GiB` GPU (`51.3 GiB` engine), `76.84 GiB` peak UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| Staggered C4 SRPT | `6.056 s` wall, `162.47 agg tok/s` (`+28.6%`), `0.362 s` worst max gap | Decoupled batched spec tick + ReLU² sparse FC2 |
| CPU-only `POST /tokenize` (`qwen4`, `inkling2`, `m5`) | `{"tokens":[...],"count":N,"max_model_len":M}` | Zero GPU scheduler lock; supports `prompt` and `messages` modes |
| Disk prefix cache (`--kv-disk-dir`) | `100%` restart parity (`40.4 ms` restore) | Restored `1,146/1,183` cached tokens across server restart (`2.36x` faster TTFT); v2 checkpoint backward-compatible with v1 |
| Pixtral Vision `504x504` (`30`-layer ViT) | `72.9 ms` | `cuBLASLt`, SM121 `HMMA.16816` `cp.async` tiled FlashAttention, persistent scratch arena |
| Pixtral Vision `1036x1036` (`5,476` patches, `25.28 TFLOP`) | `351.9 ms` (`~72 TFLOPS`) | `test_m5_vision_e2e.py` ALL PASS: BF16 `54.94 GiB` total (`3.110 GiB` ViT), `--vision-fp8` `53.44 GiB` total (`1.605 GiB` ViT, `-1.505 GiB`) |

### Quality, stress, and five-tier QA certification

- **Build, SASS, and determinism.** Clean 4-backend rebuild (`Qwen4 + Inkling2 + M5 + Glimmer`) passes with `0` compiler warnings, `0` `-lcuda` (`libcuda.so` `DT_NEEDED`), `665/665` (`100%`) SM121 SASS kernels at `STACK:0 LOCAL:0`, and `CALL.REL == 0`. `make test-cpu` passes all checks (including `test_docs_hygiene.py`, `test_m5_host` `12/12`, and `test_protocol_adapters.py`), `512/512` `Q2=1` vs `Q2=0` greedy code AR tokens match bit-exact, and Q2 greedy screening logs `0 / 32,919` (`0.0000%`) fallbacks across real workloads.
- **Compute Sanitizer.** `4/4` tools clean (`memcheck`, `initcheck`, `racecheck`, and `synccheck`): `0` errors, `0 B` leaked, and `0` shared-memory hazards.
- **Vectors, host, protocol, serving, `4x128K`, and vision gates.** Canonical golden logprob vectors pass `4/4` at `0.00000` KLMax (`make test-vectors-m5`). `tests/test_m5_host` passes `12/12`, `tests/test_protocol_adapters.py` passes all checks (including `POST /tokenize`), `tests/test_m5_serving.py` passes `11/11`, `tests/test_m5_concurrent_128k.py` (`5ead7fc`) passes live `4x128K` simultaneous uncached retrieval (`512,022t` in `77.8 s`, `6,584 tok/s`, `4/4` exact, `0` leakage, `55.36 GiB` GPU, `78.04 GiB` UMA), and `tests/test_m5_vision_e2e.py` passes in both BF16 (`54.94 GiB` total) and `--vision-fp8` (`53.44 GiB` total, `-1.505 GiB`).
- **Curated `hard-smoke` and full `hard-32` suites.** On Wave 18 canonical zero-flag `hard-smoke` (`12` items, `c=4`, [`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)), R5 MSE-NVFP4 scores `12/12` (`100%`) at `141.4 agg tok/s` (`+3.4%` vs Wave 17 `136.7`). Full `hard-32` (`32/32`, Wave 14C, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json)) and Wave 17 MSE-NVFP4 fidelity improvements (`-39.5%` mean KL, `-63.7%` max KL vs Wave 16) remain preserved cleanly.
- **OpenCode stress gates.** `opencode_stress` `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `opencode_stress` `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

### Canonical Mistral 5 Nano CLI recipes

```bash
# Zero-flag production server (canonical R5 MSE-NVFP4 via --dense-mode auto, zero-VRAM w2_col transpose + ReLU2 sparse FC2 + TMA OMMA.SF.16864 prefill, split 196K/65K Q2 MTP draft head, exact 2-stage Q2 greedy lm_head, hybrid M5ConsensusSuffix + adaptive MTP-7 and c1..c8 batched MTP-3, SM121 PDL ON, FP8 KV + FP8 DSA on VmmSlab, exact N-1 CoW replay, .svec steering, Pixtral vision)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --port 8080

# Opt-in MXFP8 or BF16 dense fallback (retains native MXFP4 experts and exact Q2 greedy lm_head)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano --dense-mode fp8 --port 8080

# Opt-out toggles for ReLU2 sparse FC2, adaptive MTP depth, hybrid consensus-suffix, split Q2 MTP draft head, exact Q2 greedy lm_head, or SM121 PDL
SPARKLES_M5_SPARSE_FC2=0 SPARKLES_M5_PDL=0 SPARKLES_M5_MTP_Q2_DRAFT=0 ./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --mtp-depth 3 --no-suffix --no-lm-head-q2 --port 8080

# High-concurrency text server (c1..c8 batched MTP + Tier-2 suffix and c9..c32 Fork-Join graph tiering)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 32 --max-ctx 4096 --no-vision

# 1M (1,048,576) long-context text server with active MTP, CoW 4096-token checkpoints, and sub-batched VmmSlab FP8 DSA
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --max-batch 1 --max-ctx 1048576 --no-vision

# Disk prefix caching and MXFP8 vision (-1.505 GiB VRAM; 53.44 GiB total)
./build/sparkles_server --arch m5 --model models/Mistral-5-Nano \
  --kv-disk-dir /var/cache/sparkles_m5_kv --vision-fp8

# CPU-only POST /tokenize across any architecture (prompt or messages mode, no GPU scheduler lock)
curl -s http://127.0.0.1:8080/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# Standalone CLI benchmarks: zero-flag canonical R5 adaptive MTP-7 + hybrid suffix, opt-in FP8 dense, and plain AR (--no-mtp)
./build/m5_engine --model models/Mistral-5-Nano --no-vision \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_mtp.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --dense-mode fp8 \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_fp8.json
./build/m5_engine --model models/Mistral-5-Nano --no-vision --no-mtp \
  --token-ids-file prompt_ids.txt --max-tokens 128 --bench-json bench_m5_ar.json
```

---

## 5. Muse-Glimmer-1.5-30B (`v3.0.0`)

Measured on `models/Muse-Glimmer-1.5-30B-NVFP4` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `29.78B` total parameters = `27.85B` 52-layer dense text trunk + `1.92B` 50-layer ViT-G/14, `26.51B` active parameters/token = `14.91 GB` active NVFP4 weights, `17.03 tok/s` raw GB10 LPDDR5X AR bandwidth roof) with auto-discovered `models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`1.87 GB` 5-layer NVFP4 DFlash-2, `block_size = 16`, `K <= 15`), exact 2-stage Q2 greedy `lm_head`, pre-warmed decode (`B = 1..8`) and greedy verify (`W <= 16`) CUDA Graphs, 2Nx2K `HMMA.16816` `M <= 16` W4A16 verify GEMMs, 2-term BF16-P `HMMA.16816` FA2 prefill (`D = 128` Full BF16, Full `--kv-nvfp4`, and SWA-2048), SM121 2-term NVFP4 Early-TMA prefill (`--prefill-chunk 512`), hybrid CPU `SuffixIndex`, and C4 SRPT decoupled batched speculation (`303037e`).

### Single-user decode, prefill sweep, concurrency, and serving gates

| Gate or workload | Measured result | Notes |
|---|---|---|
| Pure AR `c1` (`--no-dflash2 --no-vision`) | `14.87 tok/s` (`87.3%` GB10 SOL) | `15.56 GiB` GPU, `512/512` bit-exact `no_lm_head_q2: true` vs `false` (`0` Q2 fallbacks) |
| `c1` DFlash-2 + `SuffixIndex` (`--no-vision`, greedy) | `38.5` factual, `48.7` code, `83.2` math, `84.6` JSON (`63.8 tok/s` 4-prompt mean = `4.32x` AR) | `17.48 GiB` GPU, `5.47 s` cold load, pre-warmed `verify_q2[W<=16]` CUDA Graph, `0` Q2 fallbacks, `lazy_graph_captures = 0` |
| Prefill sweep (`--prefill-chunk 512`, BF16 KV, `16.02 GiB`) | `512`: `2,601.9`; `2K`: `2,526.7` (`1.70x` vs SIMT); `4K`: `2,457.3` (`2.10x`); `8K`: `2,372.0`; `32K`: `2,001.4 tok/s` | 2-term BF16-P `HMMA.16816` FA2 + Early-TMA NVFP4 (`33.7 W / 63 C`), `548 MiB` VMM KV at `32K` |
| Prefill sweep (`--prefill-chunk 512`, `--kv-nvfp4`, `15.69 GiB`) | `512`: `2,460.0`; `2K`: `2,321.5`; `4K`: `2,237.2`; `8K`: `2,151.3`; `32K`: `1,805.0 tok/s` | `208 MiB` VMM KV at `32K` (`2.63x` smaller KV than BF16), `0` token drift on `32K` needle |
| Live serving concurrency (`~380t` uncached, `128` out, `--kv-nvfp4`) | `C1` `44.0`, `C2` `51.0`, `C4` `69.1`, `C8` `82.7`, `C16` `98.6 agg tok/s` | DFlash-2 + Suffix ON, `0` HTTP 5xx, `lazy_graph_captures = 0`, `SIGTERM rc = 0` |
| `32K` needle and `--kv-disk-dir` `8.4K` cold restart | `32K` (`32,683t`, `--kv-nvfp4`): exact `ZQ7-4918-KX` in `18.87 s`; `8.4K` disk KV (`8,438t`): `5.663 s` cold to `2.114 s` warm (`2.68x`, `210.3 ms` restore, exact match) | `6` `.skv` files (`1.03 GiB`), `kv_disk_hits = 1`, `lazy_graph_captures = 0` |
| Serving E2E, ATEM tools, and ViT-G/14 Vision E2E | `9/9` `test_glimmer_serving.py` PASS (4-turn chained `<atem:function_calls>` + `tool_result`, `0` HTTP 502; prefix cache `661.8 ms -> 106.1 ms`); `test_glimmer_vision_e2e.py` ALL PASS (`1.65 GiB` mixed NVFP4/MXFP8 ViT-G/14) | PNG/JPEG colors, non-square checkerboard, 4-window `560x560`, OCR `"42"`, prefix-cache collision safety, text-only non-regression |
| Quality, vectors, and Compute Sanitizer | `hard-smoke` (`12` items, `c = 4`, `--kv-nvfp4`): `12/12` (`100.00%`, `56.0 agg tok/s`, DFlash-2 `6.14 a/r`, `McNemar p = 1.0000`); `4/4` golden vectors PASS (`0.00000` diff/KL) | `3/3` MMLU-Pro (`58.8`), `3/3` Olympiad math (`67.1`), `3/3` LiveBench (`51.8`), `3/3` Code security (`40.2`); `STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` `libcuda.so`; synthetic FA2 `4/4` sanitizer tools + real-30B `memcheck` (`0` errors) and filtered FA2 `racecheck` (`0` hazards) |

### Canonical Muse-Glimmer-1.5-30B CLI recipes

```bash
# Zero-flag production server (NVFP4, auto-discovered DFlash-2 + SuffixIndex, Q2 greedy lm_head, 2-term FA2 + Early-TMA, ViT-G/14, prefill_chunk capped at 512)
./build/sparkles_server --arch glimmer --model models/Muse-Glimmer-1.5-30B-NVFP4 --port 8080

# Long-context text server with QAD unit-scale NVFP4 KV (2.63x smaller KV) and persistent disk prefix cache
./build/sparkles_server --arch glimmer --model models/Muse-Glimmer-1.5-30B-NVFP4 \
  --no-vision --kv-nvfp4 --kv-disk-dir /var/cache/sparkles_glimmer_kv --max-ctx 32768 --port 8080

# Standalone single-boot batch benchmark (loads weights once via core/batch_cases.h)
./build/glimmer_engine --model models/Muse-Glimmer-1.5-30B-NVFP4 --no-vision \
  --batch-cases manifest.json
```
