# Sparkles benchmarks on NVIDIA DGX Spark (GB10)

All measurements below ran uncontested on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 24 MiB L2, 119.6 GiB unified LPDDR5X, ~255 to 259 GB/s `cudaMalloc` bandwidth, CUDA 13.5, cuBLASLt 13.10). Qwen4-35B-A3B numbers use canonical checkpoint `models/qwen4_recipe_b_plus_h2.q4gb10` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Inkling-2-Mini numbers use `models/Inkling-2-Mini` (`--kv-fp8 --dense-int8 --dspark-nvfp4`). Historical per-model experiment ledgers live on the `autoresearch/qwen4-gb10` and `autoresearch/inkling2-gb10` branches.

## Inkling-2-Mini (Sprint 10C) benchmarks on DGX Spark GB10

Sprint 10C completes the Inkling-2-Mini (`30B-A3B` looped MoE) SM121 backend with BF16-TC SWA prefill FA-2 (up to `9.4x` at `T=256`, `5.6x` at `T=1024`), 48-SM split-K fused `MessageGate` (`4.9x` cold), DSpark Layer-1 Group-32 FP8 KV cache with SM121 BF16-TC split-KV (`5x` at `1M`), permuted ASCII+special draft shortlist (`103,343` tokens), zero-DRAM online-argmax `lm_head`, and native 23-layer CUDA ViT (`--vision-fp8` opt-in).

| Gate or workload | Configuration | Measured result | Notes |
|---|---|---|---|
| `8K` to `256K` long-context needle gate | `--kv-fp8 --dense-int8 --dspark-nvfp4` | `12/12` needles PASS | Exact needle retrieval across `8K`, `32K`, `128K`, and `256K` |
| `c32` live concurrent serving | `--kv-fp8 --dense-int8 --dspark-nvfp4` | `959.5` agg / `1,122.6` dec_agg `tok/s` | Batched `K=1..3` DSpark graph saturation + zero-DRAM online-argmax `lm_head` |
| Live `opencode_stress` | `--kv-fp8 --dense-int8 --dspark-nvfp4` | `4/4` PASS at `48.69` dec `tok/s` | Zero 5xx errors, zero tool-call parse failures, `lazy_graph_captures = 0` |
| Disk prefix cache (`--kv-disk-dir`) | Cold restart (`tests/test_inkling2_serving.py`) | `1,434 ms` cold to `364 ms` warm TTFT (`3.94x`) | Exact greedy parity across cold server restart |
| Multimodal Vision E2E | BF16 ViT and `--vision-fp8` (`tests/test_inkling2_vision_e2e.py`) | `100%` PASS | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, prefix-cache collision safety, `640x640` chunk-split parity |
| Build and `compute-sanitizer` | `make all build/test_dspark_parity build/test_inkling2_vision` | `0` warnings, `STACK:0 LOCAL:0`, `0` errors | `memcheck` and `synccheck` clean |
| Offline logprob vectors | `make test-vectors-inkling2` (`--dense-int8 --kv-fp8`) | `4/4` PASS (`0.00000` max diff and KL) | Locked in `tests/test-vectors/inkling2/local-golden.vec.json` |
| Curated `hard-smoke` gate | `--kv-fp8 --dense-int8 --dspark-nvfp4` (`c4`, greedy) | `11/12` (`91.67%`) pooled at `70.6 agg tok/s` | `3/3` MMLU-Pro, `2/3` Olympiad math, `3/3` LiveBench, `3/3` Code security (`bench/baselines/inkling2_sprint10c_hard_smoke.json`) |

## Qwen4-35B-A3B (`v1.9.0`) offline vectors, QA status, and `hard-smoke` baseline

`make test-vectors-qwen4` passes `4/4` prompts (`0.00000` chosen and top-20 logprob diff, `0.00000` KL) against `tests/test-vectors/qwen4/local-golden.vec.json`. Live `build/sparkles_server --arch qwen4` scores `11/12` (`91.67%`) pooled on `tools/eval_suite.py --suite hard-smoke --arch qwen4 --retry-incomplete` (`3/3` MMLU-Pro, `2/3` Olympiad math, `3/3` LiveBench reasoning, `3/3` Code security, `257.3 agg tok/s`, DFlash2 `6.906` accept/round, `lazy_graph_captures = 0`), matching the locked baseline in `bench/baselines/qwen4_v1_8_0_hard_smoke.json`.

Full `v1.9.0` 5-tier QA passes with `0` compiler warnings, `0` `libcuda.so` `DT_NEEDED` entries (`readelf -d`), `STACK:0 LOCAL:0` across `921` `qwen4_engine` and `1,440` `sparkles_server` device functions, `make test-cpu` PASS, `16/16` parity, `28/28` serving, `0` errors / `0` leaks / `0` hazards under `memcheck`, `initcheck`, and UMA-safe `racecheck`, and `22/22` `tests/test_server_e2e.py` PASS.

## Qwen4-35B-A3B (`v1.9.0`) cross-engine comparison on DGX Spark GB10

| Engine and recipe | Quantization and state | Speculation | `c1` decode (tok/s) | Prefill (tok/s) | Concurrency | Peak RAM | Startup |
|---|---|---|---:|---:|---:|---:|---:|
| Sparkles `v1.9.0` H2 (plain) | Block-16 GPTQ NVFP4 + FP8 PLE/Idx + NVFP4 KV + BF16 GDN + VMM KV | off | `81.61` (`81.3%` DRAM) | `+1.02%` to `+2.19%` bit-exact over `v1.8.0` (`7,535` / `7,665` / `7,227` / `7,115` mode 1); opt-in `nvfp4_2term`: `7,844` (4K) / `8,195` (8K) / `7,994` (32K) / `7,803` (128K) | `c1..c32` | `46.15 GB` startup `128K c1` (`-2.03 GB` VMM) | `~2.8 s` warm |
| Sparkles `v1.9.0` H2 (zero-flag server) | Same canonical H2 stack + zero-`-lcuda` VMM demand-paged KV + P-core pinning | Default-on Leviathan sampled and chained DFlash2 (`kd=10..14`) + 37-node tree + Suffix + 1-pass Top-20 sampler + adaptive `B=32` `MTP-1..3` + `K1`-shared QSA verify | `161.1` greedy 6-domain mean (`6/6` bit-exact); sampled `T=0.7 k=20` `151.24` (`+3.28%`); sampled `T=1.0 k=0` `139.03` (`+4.04%`) | Mode 1 bit-exact (`+1.02%` to `+2.19%`); opt-in `nvfp4_2term` `7,844` / `8,195` / `7,994` / `7,803` | Greedy `B=4` `337.70` code / `698.84` JSON (`400t` `461` / `776`); sampled `T=0.7 k=20` `B=2` `171.14` (`+14.90%`), `B=4` `215.59` (`+5.35%`); E2E `c4 T=0.6` warm `328.8` (`+6.2%`); `B=32` `4K`/`8K` `1,809.40` / `1,703.48`; `c32` `949.28` avg `code_json` (`T=0.0`), `+3.53%` live `mixed6` (`T=0.7 k=20`) | `50.88 GB` startup `1M c32` (`-10.78 GB`), `50.82 GB` `128K c32` (`-3.82 GB`), `46.15 GB` `128K c1` (`-2.03 GB`) | `~3.5 s` warm (`18.3 s` cold; `lazy_graph_captures = 0`) |
| Sparkles `v1.8.0` H2 (`--ple-disk`) | Same canonical H2 stack + demand-paged disk FP8 PLE | Same tiered DFlash2 + Suffix + adaptive `B=32` `MTP-1..3` | `170.7` code (`-2.6%`, `0.000e+00` logit diff) | `8,382` warm / `8,302` cold (8K) | `c1..c32` (`B=4` `161.4` agg) | `40.28 GB` (`1M`, `c32`, `-20.47 GB`) | `9.02 s` cold (`2.03x`) |
| `vLLM` NVFP4 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense, FP8 PLE/KV | MTP=1 | `52.9` prose / `56.9` code | `~6,110` (8K) / `~6,387` (32K) | continuous | `util=0.68` | `~110 s` |
| `SGLang` + DFlash2 (`sojufx`) | RadixArk NVFP4 experts, BF16 dense/KV, FP8 PLE | DFlash2 (block 8) | `80.8` prose / `178.7` code (400t) | `~1,900` (8K) / `~4,300` (32K) | continuous | `~90 GiB` | `~525 s` |
| `antirez/ds4` (`83356ca`) | `Q4_K` routed experts, BF16 dense/shared/LM-head, FP16 KV, disk PLE | MTP-1 (65K draft) | `33.9..36.7` plain / `44.6..66.2` MTP | `1,758` (8K) / `1,752` (16K) | single-session CUDA | `22.7 GiB` + disk PLE | `<2 s` |

## Sprints 21, 22, and 23 (`v1.9.0`) lossless wave, VMM demand-paged KV, 2-term NVFP4 MoE, and Leviathan sampled DFlash2

Sprints 21, 22, and 23 (`v1.9.0`) deliver bit-exact prefill and sampler speedups, cut `1M c32` startup UMA by `10.78 GB` with zero-`-lcuda` CUDA VMM demand-paged KV, add opt-in 2-term residual NVFP4 MoE prefill, and enable unbiased Leviathan sampled DFlash2 by default.

### Sprint 21 bit-exact lossless wave (`510c496`)

- **Dead-buffer L2 eviction and WY `ldmatrix` ping-pong.** Issuing PTX `discard.global.L2` (`l2_discard_128b`) on 9 CTA-private dead prefill scratch buffers plus `ldmatrix` ping-pong in `gdn_wy_recurrence_tc_f16` speeds up mode-1 prefill by `+1.02%` to `+2.19%` across `4K` to `128K` with `0.000000e+00` logit diff.
- **1-pass register-resident Top-20 sampler.** For `top_k in [2..20]`, `__shfl_up_sync` insertion, inline `presence_penalty`, and Split-V PDL for `B < 16` lift live `c32 mixed6 T=0.7 k=20` throughput by `+3.53%` with exact sampling parity.
- **`c1` DFlash2 lazy GDN commit and ring fusion.** Lazy double-buffered `c1` DFlash2 GDN state commit covers all 6 `SWITCH` and `IF` graph paths, paired with a single-launch 5-layer KV ring store, warp bitonic `topk16` merge, and next-slot `succ_codebook` prefetch.
- **QSA prefill and verify tightening.** Adds reverse-LPT dense MQ4 prefill, `-8,448 B` `s_V`-over-`s_K` SMEM aliasing in `batch_verify_k1`, and an `n_blocks <= 8192` SMEM key cache in `qsa_idx_select_expand_kernel`.

### Sprint 22 VMM demand-paged KV, phase arena, and opt-in 2-term NVFP4 MoE (`7fb9334`)

- **Zero-`-lcuda` CUDA VMM demand-paged KV pool (`src/core/vmm_slab.h`).** Loads all 8 `cuMem*` Driver API symbols at runtime via `cudaGetDriverEntryPointByVersion(..., 12000, ...)` (`0` `libcuda.so` `DT_NEEDED` entries). Random 4K paged gather across 4 GiB measures `+0.24%` (`0%` bandwidth penalty versus eager `cudaMalloc`). Fixed virtual-address demand expansion requires zero CUDA Graph recaptures (`lazy_graph_captures = 0`). Set `SPARKLES_DISABLE_VMM=1` to opt out.
- **Phase workspace arena and capped `aux_stream` overlap.** A mutually-exclusive phase workspace arena (`d_phase_arena`) cuts transient workspace overhead, and `aux_stream` prefill overlap runs for `T in (64, 512]` (MoE shared expert, GDN `in_proj_a/b`, and QSA `index_qk_proj`). Ablations showed `T > 512` regressed 48-SM GB10 because of SM and L2 contention, so the overlap caps at `T <= 512`.

#### Live `sparkles_server` startup UMA savings with VMM demand-paged KV

Live `128K` VMM demand expansion was verified from `46.15 GB` at startup to `46.85 GB` during `128K` prefill with `lazy_graph_captures = 0`.

| Server configuration | Eager `cudaMalloc` startup UMA | `v1.9.0` VMM startup UMA | UMA saved |
|---|---:|---:|---:|
| `1M c32` (`--max-ctx 1048576 --max-batch 32`) | `61.66 GB` | `50.88 GB` | `-10.78 GB` |
| `128K c32` (`--max-ctx 131072 --max-batch 32`) | `54.64 GB` | `50.82 GB` | `-3.82 GB` |
| `128K c1` (`--max-ctx 131072 --max-batch 1`) | `48.19 GB` | `46.15 GB` | `-2.03 GB` |

#### Opt-in 2-term residual NVFP4 MoE prefill (`SPARKLES_PREFILL_MOE=nvfp4_2term`)

Canonical default `--prefill-mode 1` stays bit-exact `w4a16` (Redis C OOD delta PPL `-0.323%` vs BF16, `qsa_boundary_2500 c2048` KL `0.040584`, `100.00%` Top-1). Opting into `SPARKLES_PREFILL_MOE=nvfp4_2term` runs 2-term residual NVFP4 (`OMMA.SF.16864`) MoE prefill for `+6.6%` to `+9.3%` higher throughput while cutting `qsa_boundary_2500` KL by `1.73x` to `2.05x` relative to `w4a8`.

| Prefill MoE kernel | `4K` (`tok/s`) | `8K` (`tok/s`) | `32K` (`tok/s`) | `128K` (`tok/s`) | Quality and vector gate |
|---|---:|---:|---:|---:|---|
| Default `w4a16` (canonical mode 1) | `+1.02%` to `+2.19%` over `v1.8.0` | `+1.02%` to `+2.19%` over `v1.8.0` | `+1.02%` to `+2.19%` over `v1.8.0` | `+1.02%` to `+2.19%` over `v1.8.0` | `4/4` `test-vectors-qwen4` PASS; Redis C `-0.323%` delta PPL; `qsa_boundary_2500 c2048` KL `0.040584` (`100.00%` Top-1) |
| Opt-in `SPARKLES_PREFILL_MOE=nvfp4_2term` | `7,844` | `8,195` | `7,994` | `7,803` | `+6.6%` to `+9.3%` prefill; `1.73x` to `2.05x` lower `qsa_boundary_2500` KL than `w4a8`; `4/4` `test-vectors-qwen4` PASS (vs `w4a8` `3/4`) |

### Sprint 23 lossless Leviathan sampled DFlash2 draft shaping (`9671766`, default on)

Sprint 23 enables mathematically unbiased per-slot tempered Top-`K_d <= 20` stochastic Leviathan draft shaping by default (`draft_tau = 1.00`, `slot_tau_slope = +0.02`, opt out with `SPARKLES_DF2_LEVIATHAN_SHAPE=0`). Exact FP64 residual sampling computes `max(0, p_target - q_j) / Z_res` across both the 1-pass Top-20 Split-V sampler and the 248K full-vocab radix sampler (using a 2-word register bloom filter with zero PDL), paired with `T=1.0` tail-corrected `slot_p_t1` adaptive-`kd` calibration.

| Workload | Baseline (`tok/s`) | `v1.9.0` Leviathan (`tok/s`) | Speedup | Mean accept/round (`a/r`) |
|---|---:|---:|---:|---|
| `c1 T=0.7 k=20` (25 rollouts) | `146.43` | `151.24` | `+3.28%` | `3.344` to `3.452` (`+3.23%`) |
| `c1 T=1.0 k=0` (20 rollouts) | `133.63` | `139.03` | `+4.04%` | `2.954` to `3.143` (`+6.38%`) |
| `B=2 T=0.7 k=20` (agg) | `148.95` | `171.14` | `+14.90%` | `2.204` to `2.563` (`+16.28%`) |
| `B=4 T=0.7 k=20` (agg) | `204.64` | `215.59` | `+5.35%` | `2.214` to `2.321` (`+4.84%`) |
| Live E2E `c4 T=0.6` warm (agg) | `309.5` | `328.8` | `+6.2%` | Live HTTP/SSE continuous batching |
| Greedy `T=0.0` (6-domain mean) | `161.1` | `161.1` | `0.0%` overhead | `6/6` domains bit-exact |

- **Negative evidence (Track 23A reverted).** A fused `1x64` FP8 `QMMA.16832` dense prefill kernel regressed prefill throughput by `-8.4%` to `-10.9%` and increased KL by `2.91x` compared to `cuBLASLt` FP8 on GB10, so it was reverted.

## Sprint 19 and Sprint 20 (`v1.8.0`) `K1`-shared QSA verify, adaptive-`k` unfreezing, 1-pass `N_TILE=16` MoE, and Track 16E pilot

Sprint 19 and Sprint 20 (`v1.8.0`) cut long-context batched MTP QSA launches by `3.4x`, unfreeze adaptive-`k` depth selection, pre-capture live greedy tiled FP8 `lm_head` graphs, eliminate `cnt in [9..16]` MoE weight double-sweeps on DFlash2 verify, tune prefill memory traffic, and record the empirical Track 16E 3,000-rollout DFlash2 pilot result.

### Sprint 19A multi-step `K1`-shared QSA verify (`kernels_qsa.cu`, `qwen4_kernels.h`, `qwen4_engine.cu`)

Multi-step `K1`-shared QSA verify replaces `6 * K1 = 24` QSA kernel launches per layer with `7` launches per layer (`qsa_attn_prep_batch_verify_k1`, `qsa_idx_score_batch_verify_k1`, `qsa_idx_select_blocks_batch_verify_1024`, `qsa_union_blocks_batch_verify`, and `qsa_attention_gqa8_d256_batch_verify_k1`). The path streams `block_key` once from DRAM and streams the exact union-bitmask NVFP4/FP8/FP16 KV cache once across all `K1 in {2, 3, 4}` verify steps with `0` extra GPU allocations (`REG:64`, `2` CTAs/SM at `K1=4`, `STACK:0 LOCAL:0`).

#### Long-context batched MTP-3 (`1207` pack, `--draft-vocab 65536`, `64t` decode)

| Batch and context | Aggregate (`tok/s`) | Per-user (`tok/s`) | Mean accepted (`avg_acc`) | Peak VRAM |
|---|---:|---:|---:|---:|
| `B=16 @ 4K` | `1,242.55` | `77.66` | `3.432` | `57.38 GB` |
| `B=16 @ 8K` | `1,370.79` | `85.67` | `3.611` | `57.83 GB` |
| `B=32 @ 4K` | `1,809.40` | `56.54` | `3.373` | `61.67 GB` |
| `B=32 @ 8K` | `1,703.48` | `53.23` | `3.290` | `62.57 GB` |

### Sprint 19B adaptive-`k` unfreezing and live server greedy tiled FP8 `lm_head` pre-capture (`sparkles_scheduler.cpp`, `qwen4_engine.cu`)

Sprint 19B resolves the 32-cycle `k=1` lock-in inside `BatchMtpAdaptiveState` with upward-only censored-survival floors (`STALE_C2/C3_CYCLES=4`, `BETA_CENSOR=0.12`), reachable `S1_JUMP_THRESH=0.08`, adaptive probe backoff (`16` to `32`, `BETA_PROBE=0.35`, direct `k=3` probe at `s1 >= 0.75`), and `v1.7.0` calibrated `R_PRIOR`. Warmup also pre-captures `serving_batch_mtp_graph[b][kd]` whenever `(kd + 1) * b > pruned_cap` (`+0.19 s` warmup, total `1,919.7 ms`, `lazy_graph_captures = 0`) so live `sparkles_server` `temperature=0` waves automatically run L2-hot tiled FP8 `lm_head` online argmax without `254 MB` FP32 `d_logits` R/W.

#### Standalone `B=32 --mtp 3 --mtp-adaptive` (`128t`, `1207` pack)

| Domain | `v1.8.0` agg (`tok/s`) | `v1.8.0` per-user (`tok/s`) | Delta vs reference | Notes |
|---|---:|---:|---:|---|
| `prose` | `750.65` | `23.46` | `+9.1%` vs `v1.6.0` (`688.3`) | Unfrozen adaptive depth |
| `code_cuda` | `1,450.06` | `45.31` | `+17.3%` vs `v1.7.0` (`1,236.7`) | `k1/k2/k3 = 0/11/35` |
| `math_reasoning` | `1,035.98` | `32.37` | `+2.7%` vs `v1.6.0` (`1,008.7`) | Lossless |
| `tool_json` | `1,996.23` | `62.38` | `+14.2%` vs `v1.6.0` (`1,748.6`) | Lossless |
| `multilingual` | `1,070.07` | `33.44` | `+7.6%` vs `v1.6.0` (`994.6`) | `95.0%` auto-escalated |

#### Live `build/sparkles_server` HTTP `c32` (`256` tok/req = `8,192` tok/wave, `cached=0`, `lazy_graph_captures=0`, warmup `1,919.7 ms`, `58.76 GB`)

| Workload and sampling | `v1.8.0` avg (`tok/s`) | `v1.8.0` peak (`tok/s`) | Peak per-user (`tok/s`) | Delta vs `v1.6.0` |
|---|---:|---:|---:|---|
| `code_json` (`T=0.0`, apples-to-apples templates) | `949.28` | `982.17` | `30.69` | `+11.9%` to `+14.0%` vs `861.8` to `877.4` |
| `mixed6` (`T=0.0`, apples-to-apples templates) | `739.28` | `743.39` | `23.23` | `+6.9%` to `+8.1%` vs `688.0` |
| `code_json` (`T=0.7` stochastic) | `835.02` | - | `26.09` | `lazy_graph_captures = 0` |

### Sprint 20 1-pass `N_TILE=16, K_TILE=256` batched MoE, coarsened `gdn_conv_silu_prep`, and L1-cached `inj_w`

Sprint 20 updates `kernels_moe.cu`, `kernels_gdn_ple.cu`, and `kernels_prefill_hc.cu`:

- **1-pass `N_TILE=16, K_TILE=256` batched MoE (`kernels_moe.cu`).** Eliminates `cnt in [9..16]` weight double-sweeps on `T=5..16` DFlash2 verify, gates `ld_evict_first` on the final pass (`tb + 16 >= cnt`), and upgrades `gate_up` to `K_TILE=256` (`256-bit` loads, `REG:120/116`, `17.9 KiB` SMEM, `4` CTAs/SM, `STACK:0 LOCAL:0`).
- **Prefill and memory-system tuning (`kernels_gdn_ple.cu`, `kernels_prefill_hc.cu`, `kernels_moe.cu`).** Coarsens `gdn_conv_silu_prep` to `Block=128` and `64` tok/CTA with `__ldg` (keeping `dev_silu` after catching a `ptxas 13.5` `fast_silu_f32` register-ceiling codegen issue) and switches `inj_w` loads to L1-cached `__ldg` `uint4`. Mode-1 prefill keeps exact `v1.6.0` quality (`qsa_boundary_2500` KL `0.040584`, `100.00%` Top-1, `0/16` conf_dis; Redis C `0.77545` `-0.32%` at `c1024` and `0.78354` `+0.49%` at `c2048`).

#### 6-domain `c1` and batched `B=4` DFlash2 (`1207` pack, `--dflash2-nvfp4 --dflash2-adaptive`)

| Workload | `v1.8.0` (`tok/s`) | Per-user (`tok/s`) | Delta vs prior 1-pass baseline |
|---|---:|---:|---|
| `c1` `prose` | `99.64` | `99.64` | Included in 6-domain mean |
| `c1` `code_cuda` | `130.33` | `130.33` | Included in 6-domain mean |
| `c1` `math_reasoning` | `183.07` | `183.07` | `+5.3%` |
| `c1` `multilingual` | `127.23` | `127.23` | `+9.7%` |
| `c1` `tool_json` | `268.92` | `268.92` | `+8.4%` |
| `c1` `multiturn_chat` | `125.22` | `125.22` | `+26.5%` |
| **`c1` 6-domain mean** | **`155.74`** | **`155.74`** | **`+7.5%` (`144.92` to `155.74`)** |
| `B=4` `code_cuda` | `337.70` | `84.43` | 1-pass `N_TILE=16` batched MoE |
| `B=4` `tool_json` | `698.84` | `174.71` | 1-pass `N_TILE=16` batched MoE |

#### Sprint 20 (`v1.8.0`) mode-1 and opt-in `w4a8` prefill throughput

| Context | Mode 1 cold / warm (`tok/s`) | Opt-in `SPARKLES_PREFILL_MOE=w4a8` (`tok/s`) | Quality check |
|---|---:|---:|---|
| `4K` | `7,534.6` (`7,583.3` warm) | `7,955.4` | Exact `v1.6.0` mode-1 quality |
| `8K` | `7,665.1` (`7,698.0` warm) | `8,333.0` | Exact `v1.6.0` mode-1 quality |
| `32K` | `7,226.9` | - | Exact `v1.6.0` mode-1 quality |
| `128K` | `7,115.1` | - | Redis C `0.77545` (`c1024`) / `0.78354` (`c2048`), `qsa_boundary_2500` KL `0.040584` (`100.00%` Top-1, `0/16` conf_dis) |

### Track 16E 3,000-rollout balanced DFlash2 pilot (empirical result)

The end-to-end local GB10 on-policy distillation pipeline ran in `~54 min`: `3,000` balanced 60/40 rollouts (`1.46M` tokens), `27.88 GiB` post-`attn_hc` `.taps` captured at `3,484 tok/s`, and a `600`-step 5-layer fine-tune in `11m03s` (`val_loss` `3.5425` to `3.2367`, `val AL` `3.8258` to `3.8473`, `0 / 721` greedy token diffs on fixed verify width).

| Evaluation split | Stock `RadixArk/Dflash2` | Track 16E 3k pilot | Delta | Disposition |
|---|---:|---:|---:|---|
| 6-domain standard adaptive bench | `146.52 tok/s` | `153.45 tok/s` | `+4.73%` (`tool_json` `276.95` `+11.2%`, `multiturn_chat` `+11.1%`) | In-domain gain |
| 6 fresh OOD held-out prompts | baseline | regressed | `-3.75%` | OOD regression |
| Combined 12-prompt mean | baseline | `+0.11%` net | `+0.11%` | **Keep Stock `RadixArk/Dflash2` as default** |

Stock `RadixArk/Dflash2` remains the default drafter. Scaling to 15k to 30k diverse prompts with KL anchoring is left for a future track.

## Sprint 18 (`v1.7.0`) batched MTP trunk fusion, lazy GDN commit, and INT8-TC pruned `lm_head`

Sprint 18 (`v1.7.0`) accelerates batched speculative verification (`B=2..32`, `Tv=33..128`), moves `M=5..16` pruned `lm_head` Pass-1 onto SM121 INT8 Tensor Cores, completes `--dflash2-fp8` CUDA Graph capture, and adds Track 16E on-policy DFlash2 rollout and training tools with 100% lossless output parity:

- **Lazy double-buffered GDN state commit and coarsened 128-bit `uint4` BF16 state I/O (`serving_batch_mtp` and `serving_batch_df`).** Eliminates the `2,013 MB/cyc` eager `commit_recovery` DRAM pass at `B=32` by fusing the previous cycle's commit lazily into the next cycle's `scan_verify` prologue with double-buffered slot-indexed recovery banks and full boundary flush coverage across all 14 non-MTP slot transitions. Coarsened `DV_PER_CTA = 16` (`4x` fewer CTAs, `32,768` to `8,192` CTAs/layer at `B=32`) uses 16-lane half-warp `uint4` (`__ldcs`/`__stcs`) software-pipelined prefetch, shared `q/k/rec_k` reuse, deduplicated `rec_k`/`rec_decay` writes, and coalesced output staging. `nsys` verification on `B=32 math_reasoning` shows `serving_batch_mtp_gdn_scan_verify_kernel` drops `-33.1%` (`14.58` to `9.75 ms/cyc`, `-4.82 ms/cyc`, `231.5` to `238 GB/s` LPDDR5X) and flush `commit_recovery` drops from `10.01` to `9.01 ms`.
- **Batched MTP verify trunk fusion (`Tv = 33..128`).** Four fused paths cut verify cycle latency: NVFP4 MoE tail-skip in `kernels_moe.cu` (exact `16-tok` `cp.async`/`ldmatrix` plus `8-tok` `OMMA.16864` tail-skip, `4x` fewer `ldmatrix` and `8x` fewer `OMMA` on `cnt <= 8` experts while lowering registers from `128` to `117-122`), 1-pass multi-row shared expert `moe_shared_gate_up_swiglu_tc_multirow_kernel` (`grid.y = 1` for all `T <= 128`, `16x` fewer weight sweeps at `T=128`, `ld_evict_first`), L2-hot tiled FP8 `lm_head` online argmax `cublaslt_scale_argmax_tile_kernel` (`16384`-row `4.0 MiB` L2-resident tiles, `2.85 ms/cyc` total at `Tv=128`, eliminating 2x `lm_head` streaming at `Tv=64` with `kd=1` and `254 MB` FP32 `d_logits` R/W), and verify HC/MoE/GDN-AB fusion in `qwen4_engine.cu` (`launch_gdn_ab_proj_bf16` enabled for `Tv > 32` plus `HcMixFusedOut`, Lever E `hc_up_mix_prefill_fp8_tc`, and `moe_reduce_hc_norm_quant_inject_prefill` wired into `enqueue_serving_batch_mtp_verify_forward`).
- **SM121 INT8-TC lossless pruned `lm_head` argmax for `M = 5..16` (`kernels_decode.cu`).** Exact 2-slice `int8` decomposition (`y = 64 * y_hi + y_lo`) on SM121 `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` produces IEEE-754 bit-identical `est2` and `est3` to scalar Pass-1 with zero new allocations (`REG:85/110`, `10.3 KiB` static SMEM, `0` `__syncthreads()` in the vocab loop).
- **`--dflash2-fp8` CUDA Graph capture fix (`dflash2.cu`).** Removes artificial `N <= 2048u` caps in `dflash2_linear_forward` (`T <= 32`) so `qkv_proj` (`N=2560`) and `gate_up_proj` (`N=12288`) stay 100% pure-CUDA FP8 TC inside conditional IF Step-2 (`T=16`) and batched DFlash2 (`B=2..4`) CUDA Graphs, and clears stale `cudaGetLastError()` plus graph leaks in fallback paths.
- **On-policy DFlash2 tap-dump and training tooling (Track 16E).** Adds `--dump-dflash2-taps <out.taps>` (`Q4DFTAPS` v1 container, `4,741 tok/s` sustained prefill-only tap dump, `0.000000` reset determinism), `tools/collect_dflash2_rollouts.py` (balanced 60% non-thinking / 40% thinking collector with 1,506-item 8-gram eval dedup), and `tools/train_dflash2_onpolicy.py` (exact 81-tensor `DFlash2DraftModel` PyTorch trainer verified at `31.27%` versus `31.17%` CUDA step-0 accept-rate parity).

### Controlled fixed-depth `B=32 --mtp 3 --no-mtp-adaptive --draft-vocab 65536` (`128t`, `1207` MTP)

Measured with 100% bit-exact parity across all 4 domains.

| Domain | `v1.6.0` agg (`tok/s`) | `v1.7.0` agg (`tok/s`) | `v1.7.0` per-user (`tok/s`) | Speedup vs `v1.6.0` |
|---|---:|---:|---:|---:|
| `tool_json` | `1,849.3` | `2,131.48` | `66.61` | `+15.3%` |
| `code_cuda` | `1,252.6` | `1,455.67` | `45.49` | `+16.2%` |
| `math_reasoning` | `976.9` | `1,030.02` | `32.19` | `+5.4%` |
| `prose` | `630.1` | `701.64` | `21.93` | `+11.4%` |

### Standalone `B=32` adaptive and `MTP-1` highlights (`128t`, `1207` MTP) and `c1` non-regression

| Workload | Configuration | Aggregate (`tok/s`) | Per-user (`tok/s`) | Notes |
|---|---|---:|---:|---|
| `multilingual` (`B=32`) | `--mtp 3 --mtp-adaptive` | `1,046.30` | `32.70` | `95.1%` auto-escalated, lossless |
| `prose` (`B=32`) | `--mtp 1 --draft-vocab 65536` | `757.22` | `23.66` | Lossless |
| `c1` plain decode | `qwen4_engine` (`c1`, `128t`) | `81.61` | `81.61` | `81.3%` DRAM ceiling, `0.0%` regression |

### Live `sparkles_server` HTTP `c32` (`256` tok/req = `8,192` tok/wave, `cached=0`, `lazy_graph_captures=0`, `1207` MTP)

| Workload | `v1.6.0` agg (`tok/s`) | `v1.7.0` agg (`tok/s`) | `v1.7.0` per-user (`tok/s`) | Delta vs `v1.6.0` |
|---|---:|---:|---:|---|
| `mixed6` (apples-to-apples templates) | `688.0` | `729.72` avg / `733.05` peak | `22.80` to `22.91` | `+6.1%` avg |
| `code_json` (apples-to-apples raw templates) | `861.8` to `877.4` | `910.78` avg / `927.48` peak | `28.46` to `28.98` | `+4.7%` avg |
| `code_json` (chat-templated `c32`) | - | up to `1,018.64` | `31.83` | Chat-templated live wave |

### SM121 INT8-TC pruned `lm_head` `c1` DFlash2 6-domain parity (`0 / 721` token diffs)

Verified 100% bit-exact (`0 / 721` token diffs) against the full 248K FP8 `lm_head` across all 6 domains (`M = 5..16`):

| Domain | `c1` DFlash2 (`tok/s`) | Diffs vs full 248K FP8 `lm_head` |
|---|---:|---|
| `prose` | `102.25` | `0` |
| `code_cuda` | `130.23` | `0` |
| `math_reasoning` | `173.87` | `0` |
| `multilingual` | `116.03` | `0` |
| `tool_json` | `248.08` | `0` |
| `multiturn_chat` | `99.01` | `0` |

## Zero-quality-loss mode-1 prefill recovery (`v1.6.0` Levers D, A, and E)

Sprint 16 (`v1.6.0`) recovers prefill throughput on default `--prefill-mode 1` with zero quality loss across three levers:

- **Lever D (auto-chunk `8192` and `w4a8` guard).** Auto-chunk rises to `8192` up to `256K` (`4096` above `256K`) and adds a `w4a8` `T<=4096` `slice_group` guard.
- **Lever A (`moe_prefill_w4a16_bf16_tc` v4).** Uses `Block=256`, `2 CTAs/SM`, `K_TILE=64`, `N_TILE=128` with a 16-token tail skip, on-the-fly NVFP4-to-BF16 unpack, `slice_group=4` for `T<=8192`, and `cp_async_ca` on `mid_bf16`.
- **Lever E (bit-exact fused FP8-TC HC up-mix).** Fuses `QMMA.16832` `hc_up_mix_prefill_fp8_tc` and `hc_post_mix_quant_shgate` with `HC_L2_STRIP=1024`, achieving `0 / 2,097,152` byte diffs against `cuBLASLt + hc_up_scale_mix_fused` (`cos = 1.0000000`, `STACK:0 LOCAL:0`).

### Sprint 16 (`v1.6.0`) auto-chunk prefill speeds on `qwen4_recipe_b_plus_h2.q4gb10`

Measured with default `--prefill-mode 1`, auto chunk, NVFP4 KV, FP8 indexer, BF16 GDN state, and resident FP8 PLE.

| Context (auto chunk) | `v1.5.0` mode 1 (`tok/s`) | `v1.6.0` mode 1 (`tok/s`) | Wall time | Speedup | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `4K` (`c4096`) | `7,021.8` | `7,551.9` | `542.4 ms` | `+7.5%` | `45.50 GB` |
| `8K` (`c8192`) | `6,688.5` | `7,696.9` | `1,064.3 ms` | `+15.1%` | `48.10 GB` |
| `32K` (`c8192`) | `6,575.2` | `7,313.3` | `4,480.6 ms` | `+11.2%` | `48.26 GB` |
| `128K` (`c8192`) | `5,800.3` | `7,189.7` | `18,230.6 ms` | `+24.0%` (`-4.37 s`) | `48.87 GB` |

- **Quality and decode parity preserved.** On `1,536` out-of-distribution Redis C tokens (HF BF16 reference `0.77869`), `v1.6.0` default `--prefill-mode 1` scores `0.77545` at `c1024` (`-0.32%`) and `0.78354` at `c2048` (`+0.49%`). On `qsa_boundary_2500`, KL is `0.040584` with `100.00%` Top-1 and `0/16` confident disagreements. Plain `c1` decode measures `81.38 tok/s` (`0.0%` regression).

## Near-BF16 mode-1 prefill quality and throughput (`v1.5.0` attribution baseline)

Default `--prefill-mode 1` now runs W4A8 FP8 dense across all 40 layers with the SM121a `Block=512` W4A16 BF16 routed MoE kernel (`launch_moe_prefill_w4a16_bf16_tc`). Four dense W4A4 NVFP4 projections (`gdn.in_proj_z`, `gdn.out_proj`, `qsa.q_proj`, `qsa.o_proj`) are gated to `--prefill-mode 0` so mode 1 uses zero 4-bit activation quantization across the trunk. A bit-exact (`0.000000` `max_abs`) 256-token L2-hot FP8 GDN output strip (`gdn_out_norm_gate_quant_fp8_prefill_strip_kernel`) recovers `+278` to `+310 tok/s` at `4K`.

`launch_moe_prefill_w4a16_bf16_tc` uses `HMMA.16816.BF16`, double-buffered `cp.async` shared memory, `ldmatrix.m8n8.x4`, exact `e2m1x8_scaled_to_bf16x2x4_sm121` (`0.0000%` weight error), an `exp_meta` hot-first split-N worklist, `exp_off` expert-contiguous `mid_bf16`, and deterministic `red.global.add.u64` `ATOMIC_REDUCE` with `MOE_ATOMIC_FIXED_SCALE = 65536.0f` (`1.53e-5` step, `4x` finer early-layer precision, `REG:128, STACK:0, LOCAL:0`, `0` extra VRAM). Both default `--prefill-mode 1` and `--prefill-mode 2` use this MoE kernel. Setting `SPARKLES_PREFILL_MOE=w4a8` opts into the SM121a W4A8 FP8 routed MoE kernel (`launch_moe_prefill_w4a8_fp8_tc`, `QMMA.16832.F32.E4M3.E4M3` with exact power-of-2 `* 0.125f` NVFP4-to-E4M3 in-register unpack, `REG:126/124, STACK:0, LOCAL:0`) for higher prefill throughput. Both `t64_verify_moe` (Batched `MTP-1/2/3` verify `T = 33..128`) and `--prefill-mode 0` stay untouched with `0.0%` decode regression.

Attribution on mode 1 shows that `Dense FP8` accounts for only `+0.00009` nats (`0.4%`) of the prefill loss. Routed MoE `gate/up` W4A4 (`77.9%`), routed MoE `down_proj` W4A4 (`21.7%`), and the 4 dense W4A4 projections drove the prior `+3.06%` prefill PPL gap.

### OOD Redis C log-PPL, 112-pos KL, and GB10 prefill throughput

Evaluated on `models/qwen4_recipe_b_plus_h2.q4gb10` (`--ple-fp8-file --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`) across `1,536` consecutive out-of-distribution Redis C tokens (`aof.c`, `t_zset.c`, `dict.c`) against the 110 GB HF BF16 reference (`0.77869` log-PPL).

| Prefill configuration | Redis C log-PPL (delta PPL) | Mean KL | Top-1 | `qsa_boundary_2500` KL (Top-1) | `4K` (tok/s) | `8K` (tok/s) | `128K` (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Old `mode 1` (W4A4 MoE + 4 dense W4A4) | `0.80884` (`+3.06%`) | `0.08972` | `92.51%` | `0.14899` (`93.75%`) | `9,093` | `8,873` | - |
| **New default `mode 1` (W4A8 dense + SM121 W4A16 BF16 MoE)** | **`0.78403` (`+0.54%`)** | **`0.05946`** | **`94.08%`** | **`0.06221` (`100.0%`)** | **`7,090`** | **`6,954`** | **`5,815` (`22.54 s`)** |
| Opt-in `mode 1` + `SPARKLES_PREFILL_MOE=w4a8` (W4A8 dense + SM121 W4A8 FP8 MoE) | `0.80128` (`+2.28%`) | `0.05898` | `92.90%` | `0.08328` (`100.0%`) | `7,751` | `7,538` | `6,258` (`20.94 s`) |
| **New `mode 2` (BF16 dense + SM121 W4A16 BF16 MoE)** | **`0.78169` (`+0.30%`)** | **`0.04042`** | **`94.73%`** | **`0.05357` (`100.0%`)** | **`3,145`** | **`3,095`** | **`2,731`** |

- **Default `mode 1` versus old `mode 1` and old `mode 2`.** New default `mode 1` reduces OOD Redis C delta PPL by `5.7x` compared to old `mode 1` (`+3.06%` to `+0.54%`), lowers Mean KL by `33.7%`, increases Top-1 by `+1.57 pp`, and cuts `qsa_boundary_2500` KL by `58.2%` to `100.0%` Top-1. At `256t`, TTFT is `104.4 ms` (`2,453 tok/s`). At `4K`, new default `mode 1` runs `2.65x` faster than old `mode 2` (`2,675 tok/s`) while achieving lower OOD delta PPL (`+0.54%` versus old `mode 2` `+0.87%`).
- **New `mode 2` versus old `mode 2`.** Replacing the legacy MoE kernel with `launch_moe_prefill_w4a16_bf16_tc` lowers `mode 2` OOD Redis C delta PPL from `+0.87%` to `+0.30%` and raises throughput by `+17.6%`. Across the 112-position KL suite, new `mode 2` scores `0.08065` Mean KL (`93.75%` Top-1, `100%` Top-5, and `0.05357` KL with `100%` Top-1 on `qsa_boundary_2500`).
- **Kernel parity and build.** Clean builds produce `0` compiler warnings and `0` `ptxas` local-memory spills (`REG:126/124/128, STACK:0, LOCAL:0`). `test_engine_parity` passes `16/16` (including Test 15 W4A8 MoE `cos = 0.998325` and Test 16 W4A16 BF16 MoE `cos = 0.9999958` against FP64 CPU reference), and `test_serving_engine` passes `26/26`.

## Batched MTP-2 and MTP-3 benchmarks on Qwen 1207

Unified Batched `MTP-1/2/3` (`B = 2..32`, `kd = 1..3`) runs in both `sparkles_server` (`B = 5..32` serving tier, `--mtp 1|2|3`, paged KV, mixed greedy and stochastic sampling, `presence_penalty`, `.svec` steering, `--ple-disk`, and DFlash2 tap ring sync) and standalone `qwen4_engine` (`--batch 2..32 --mtp 1..3`). Two kernel updates drive scaling at `kd > 1`: single-pass `T = kd * B` batched MTP KV absorb (`enqueue_batch_mtp_absorb_device`) and tiled direct cuBLASLt FP8 `lm_head` (`<= 65536` rows per tile, eliminating FP8-to-BF16 DRAM bounce for `Tv > 32`). Both `BackendCapabilities` and `/health` expose `batch_mtp_depth`.

The default stays `--mtp 1` for zero regression on Dec-4 prose and zero extra VRAM. Use `--mtp 2` for Qwen `1207` mixed serving and `--mtp 3` for structured, code, and JSON workloads.

### Upstream Qwen 1207 MTP weights and `c1` solo MTP-3 (`256t`)

Upstream `Qwen/Qwen4-35B-A3B` commit `e45bb952` ("Update MTP weights (1207)") keeps `1,207/1,207` non-MTP tensors byte-identical and updates `31/31` `mtp.*` tensors. Hot-patching `32/32` `Q4GB10` `mtp.*` records passes `1046/1046` CRC32 checks.

| Prompt (`c1`, `256t`, `MTP-3`) | Dec-4 (`tok/s`) | Qwen `1207` (`tok/s`) | Delta |
|---|---:|---:|---:|
| `prose` | `76.05` | `84.58` | `+11.2%` |
| `multilingual` | `82.77` | `92.36` | `+11.6%` |
| `multiturn_chat` | `84.77` | `101.28` | `+19.5%` |
| `math_reasoning` | `121.89` | `152.93` | `+25.5%` |
| `code_cuda` | `101.35` | `132.70` | `+30.9%` |
| `tool_json` | `111.54` | `164.24` | `+47.2%` (`3.905` tok/cyc) |

### Standalone `qwen4_engine` batched MTP-1/2/3 (`128t`, Dec-4 vs `1207`)

Measured on homogeneous single-domain batches (`128t`, 2 warm reps, `--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`). Values report aggregate `tok/s` with per-user `tok/s` in parentheses.

#### `B = 32` aggregate (per-user) `tok/s`

| Domain | Plain | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---:|---:|---:|---:|---:|---|
| `prose` | `671.2` (`21.0`) | `721.2` (`22.5`) | `724.4` (`22.6`) | `706.0` (`22.1`) | `599.4` (`18.7`) | `--mtp 1` remains fastest on prose |
| `math_reasoning` | `706.5` (`22.1`) | `827.2` (`25.9`) | `839.9` (`26.3`) | `916.2` (`28.6`) | `902.7` (`28.2`) | `MTP-2`: `2.47` tok/cyc (`+10.8%` vs Dec-4 `MTP-1`); `MTP-3`: `2.98` tok/cyc |
| `code_cuda` | `912.1` (`28.5`) | `1,146.7` (`35.8`) | `1,112.8` (`34.8`) | `1,157.4` (`36.2`) | `1,303.6` (`40.7`) | `MTP-2`: `2.35` tok/cyc; `MTP-3`: `2.89` tok/cyc (`+13.7%` vs Dec-4 `MTP-1`, `1.43x` vs plain) |
| `tool_json` | `892.0` (`27.9`) | `1,255.1` (`39.2`) | `1,207.8` (`37.7`) | `1,481.2` (`46.3`) | `1,665.9` (`52.1`) | `MTP-2`: `2.95` tok/cyc; `MTP-3`: `3.92` tok/cyc (`97.5%` acc, `+32.7%` vs Dec-4 `MTP-1`, `+40.9%` vs Dec-4 `MTP-3`, `1.87x` vs plain) |

Peak GPU RAM at `B = 32` (`prose` and `math`): `47.46 GB` (`MTP-1`), `47.63 GB` (`MTP-2`, `+0.17 GB`), and `47.79 GB` (`MTP-3`, `+0.33 GB`).

#### `B = 8` aggregate (per-user) `tok/s`

| Domain | Plain | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---:|---:|---:|---:|---:|---|
| `prose` | `449.9` (`56.2`) | - | `500.0` (`62.5`) | `492.2` (`61.5`) | - | `1207 MTP-1` leads on prose |
| `math_reasoning` | `449.0` (`56.1`) | `561.4` (`70.2`) | - | `605.4` (`75.7`) | - | `1207 MTP-2` peaks at `75.7` tok/s per user |
| `code_cuda` | `350.0` (`43.8`) | `409.4` (`51.2`) | `428.9` (`53.6`) | `422.9` (`52.9`) | `413.6` (`51.7`) | `1207 MTP-3` is `+16.9%` vs Dec-4 `MTP-3` (`353.9`) |
| `tool_json` | `409.3` (`51.2`) | `558.3` (`69.8`) | - | `585.8` (`73.2`) | `657.4` (`82.2`) | `1207 MTP-3`: `3.83` tok/cyc (`+62.7%` vs Dec-4 `MTP-3` `404.0`) |

### Live `sparkles_server` HTTP/SSE continuous batching (`128t`, Dec-4 vs `1207`)

Measured on `sparkles_server --max-ctx 8192 --max-batch 32 --no-dflash2` (`128t`, `temperature = 0.0`). Values report aggregate HTTP/SSE `tok/s`.

| Workload | Concurrency | Dec-4 `MTP-1` | `1207 MTP-1` | `1207 MTP-2` | `1207 MTP-3` | Highlights |
|---|---|---:|---:|---:|---:|---|
| `mixed6` | `c8` | `299.9` | `293.2` | `308.8` | `297.4` | `MTP-2`: `+3.0%` vs Dec-4 `MTP-1` (`66.7%` acc) |
| `mixed6` | `c16` | `445.8` | `445.0` | `481.6` | `486.4` | `MTP-2`: `+8.0%`; `MTP-3`: `+9.1%` (`60.2%` acc) |
| `mixed6` | `c32` | `647.4` | `623.9` | `701.0` | `683.9` | `MTP-2`: `+8.3%` vs Dec-4 `MTP-1`, `+12.4%` vs `1207 MTP-1` (`67.6%` acc) |
| `code_json` | `c8` | `323.5` | `319.6` | `329.5` | `317.4` | `MTP-2`: `+1.9%` (`68.2%` acc) |
| `code_json` | `c16` | `468.4` | `462.5` | `502.0` | `505.7` | `MTP-2`: `+7.2%`; `MTP-3`: `+8.0%` (`55.1%` acc) |
| `code_json` | `c32` | `683.9` | `674.9` | `703.5` | `699.0` | `MTP-2`: `+2.9%` (`65.7%` acc) |

### Adaptive batched MTP (`--mtp-adaptive`) and auto-gated draft shortlist (`--draft-vocab auto`, `v1.6.0`)

Sprint 16 adds runtime depth adaptation and zero-extra-graph draft vocabulary shortlisting on top of unified Batched `MTP-1/2/3`:

- **Scheduler and 2D `[B][kd]` CUDA Graphs.** `BatchMtpAdaptiveState` tracks conditional step-survival probabilities `(s1, c2, c3)` and online latency EMA `L_hat[bucket][k]` with `2%` hysteresis, a `32`-cycle probe, and a context-headroom clamp. Warmup pre-captures all `[B][kd=1..3]` graph slices with `lazy_graph_captures = 0`.
- **Zero-extra-graph dynamic `d_V_limit` (`--draft-vocab 65536` / `--draft-vocab auto`, `65536` to `248320`).** `MtpCycleInput::draft_vocab_limit` and `ServingBatchMtpInput::draft_vocab_limit` are read inside fixed-grid `lm_head_fp8_tc_argmax_kernel`, `pruned_pass1`, and `pruned_filter2` with `0` extra CUDA graphs. Per-slot prompt pre-check (`>= 20%` OOV), EWMA (`0.80/0.20` escalate `> 0.38`, `0.975/0.025` de-escalate `< 0.03`), and wave gating (`B<=4`: any; `B>4`: `>= 25%`) keep output exact (`0` token diffs across all 6 domains) while preventing multilingual OOV collapse.

#### Standalone `1207` adaptive MTP-3 (`--mtp 3 --mtp-adaptive`) with auto-gated 64K draft shortlist

| Domain | `c1` auto-64K (`tok/s`) | `c1` vs `dv=0` | `B=32` agg (`tok/s`) | `B=32` per-user | Notes (`0` token diffs) |
|---|---:|---:|---:|---:|---|
| `prose` | `93.91` | `+10.5%` | `688.3` | `21.5` | `B=32` `+12.1%` vs static `k=3` |
| `code_cuda` | `128.14` | `+7.7%` | `1,304.5` | `40.8` | Exact parity vs full vocab |
| `math_reasoning` | `141.90` | `+9.8%` | `1,008.7` | `31.5` | Exact parity vs full vocab |
| `tool_json` | `168.25` | `+1.5%` | `1,748.6` | `54.6` | Exact parity vs full vocab |
| `multiturn_chat` | `98.05` | `+8.5%` | - | - | Exact parity vs full vocab |
| `multilingual` | `96.04` | Avoids `-27.7%` collapse | `994.6` | `31.1` | Auto-escalated `94.3%` (`c1`) and `93.3%` (`B=32`) |

#### Live `sparkles_server` HTTP/SSE `c32` (`--mtp 3 --mtp-adaptive`, `0` lazy captures)

| Workload | Tokens per request | Aggregate (`tok/s`) | Per-user (`tok/s`) | Reference or notes |
|---|---:|---:|---:|---|
| `code_json` | `256` (`8,192` tok/wave) | `861.8 to 877.4` | `26.9 to 27.4` | `+22.5%` to `+24.7%` vs `v1.5.0` `703.5` |
| `mixed6` | `256` (`8,192` tok/wave) | `688.0` | `21.5` | Includes GB10 P-core affinity |
| `code_json` | `128` (single-domain wave) | `806.4` | `25.2` | `0` lazy captures |
| `prose` | `128` (single-domain wave) | `748.1` | `23.4` | `0` lazy captures |
| `multilingual` | `128` (single-domain wave) | `830.5` | `26.0` | Auto-escalated full vocab, `0` lazy captures |

## Qwen4 vision and multimodal benchmarks

Sparkles runs native CUDA Qwen4 vision encoding from a standalone `Q4VIS1` BF16 sidecar (`models/qwen4_vision.bin`, `851.81 MiB`, `333/333` CRC32 verified, packed from `models/Qwen4-35B-A3B` via `tools/pack_qwen4_vision.py`). Loading the sidecar adds `+0.89 GB` UMA (`47.97 GB` to `48.87 GB`). Passing `--no-vision` disables vision with `0` extra RAM and `0.0%` text-only overhead.

The 27-layer CUDA ViT (`hidden=1152`, `heads=16`, `head_dim=72`, `depth=27`, `MLP=4304` `gelu_pytorch_tanh`, pre-concat `LayerNorm` plus exact erf `GELU` 2x2 spatial merger projecting to `2048` hidden) pairs SM121 BF16 Tensor Core MMA FlashAttention (`BR=64, BC=64, HD_PAD=80`, `mma_m16n8k16_bf16_f32`, software-pipelined `cp.async`, `0` spills) with `cublasLt` BF16-out fused epilogues (`BIAS`, `GELU_BIAS`, `beta=1.0` residual fusion), 1-pass `uint4` vectorized LayerNorm, packed 288-thread 2D RoPE, an 8-entry LRU shape-keyed CUDA Graph cache, and GPU LRU `VisionEmbedCache`.

### GB10 (`sm_121a`) ViT encode latency (`--bench-vit`, 100% BF16 lossless)

Measured with CUDA events as the median of 5 warm repetitions on `models/qwen4_vision.bin`.

| Resolution | ViT patches | Output tokens | Naive CUDA baseline | SM121 optimized CUDA | Speedup |
|---|---:|---:|---:|---:|---:|
| `384x192` | `288` | `72` | `15.19 ms` | `6.54 ms` | `2.32x` |
| `768x768` | `2,304` | `576` | `539.49 ms` | `40.32 ms` | `13.38x` |
| `1024x1024` | `4,096` | `1,024` | `1,654.31 ms` | `82.59 ms` | `20.03x` |
| `1536x1536` | `9,216` | `2,304` | `8,227.44 ms` | `278.24 ms` | `29.57x` |

### Opt-in `--vision-fp8` W8A8 FP8-E4M3 ViT (`-431.2 MB` VRAM, up to `1.60x` faster, `v1.6.0`)

Passing `--vision-fp8` (strictly opt-in; default stays BF16) quantizes all 108 ViT block GEMMs and `merger.fc1` to per-row FP8 E4M3 on GPU, shrinking ViT weight VRAM from `893.4 MB` to `462.2 MB` (`-431.2 MB`). Fused `norm` to FP8 and `mlp.fc1` to FP8 kernels feed `cublasLt` FP8 Tensor Cores inside the shape-keyed CUDA Graph cache.

| Resolution | BF16 ViT (`--bench-vit`) | `--vision-fp8` (`--bench-vit`) | Speedup vs BF16 |
|---|---:|---:|---:|
| `384x192` | `6.53 ms` | `4.07 ms` | `1.60x` |
| `768x768` | `40.49 ms` | `32.83 ms` | `1.23x` |
| `1024x1024` | `83.62 ms` | `75.02 ms` | `1.11x` |
| `1536x1536` | `277.01 ms` | `257.99 ms` | `1.07x` |

- **Quality gate.** Mode 3 35B E2E matches `85/85` tokens bit-exact against BF16 ViT across `ocr_banner`, `small_grid`, and `chart_bars`. Mode 2 HF PyTorch ViT cosines span `0.974` to `0.996`, so BF16 remains the default and `--vision-fp8` stays opt-in.

## GB10 Cortex-X925 P-core affinity pinning (`v1.6.0`, default on)

Header-only [`src/core/sparkles_cpu_affinity.h`](../src/core/sparkles_cpu_affinity.h) auto-detects heterogeneous CPUs via `cpuinfo_max_freq` (on GB10: `10x Cortex-X925 P-cores [5-9,15-19] @ 3.90 GHz` versus `10x Cortex-A725 E-cores [0-4,10-14] @ 2.81 GHz`). By default (opt out with `--no-pin-pcores`), it pins the `SparklesScheduler` worker to `pcores[0]` (`cpu5`) and HTTP/SSE workers to `pcores[1..N-1]` (`cpus 6-9,15-19`), leaves `--kv-disk-dir` spill I/O unpinned, acts as a no-op on homogeneous CPUs, and reports `"pcore_affinity"` in `/health`.

| Live `sparkles_server` A/B metric | Unpinned (`--no-pin-pcores`) | P-core pinned (default) | Delta |
|---|---:|---:|---:|
| Short-prompt `c1` TTFT std | `3.02 ms` | `2.67 ms` | `-11.5%` jitter |
| Short-prompt `c1` TTFT p95 | `85.72 ms` | `84.53 ms` | `-1.19 ms` |
| Short-prompt `c1` TTFT mean | `81.45 ms` | `80.84 ms` | `-0.61 ms` |
| `c1` DFlash2 decode floor | `89.82 tok/s` | `90.94 tok/s` | `+1.12 tok/s` |
| `c32 mixed6` average throughput | `682.9 tok/s` | `688.0 tok/s` | `+5.1 tok/s` |

### HF PyTorch BF16 reference parity and 35B E2E validation

Verified in `tests/test_qwen4_vision.cu` (Mode 2 and Mode 3) against HF PyTorch BF16 and full 35B multimodal generation (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --mtp 1`) with exact interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`, `axis = lane % 3` across `64` rotary dims) on both QSA main `Q/K` and QSA indexer `idx_q` plus group-start 4-token compressed `idx_k` (with cross-chunk `pending_ik_pos3d` tracking).

| Check | Result | Notes |
|---|---|---|
| CPU RGB preprocessor (`smart_resize` + PIL antialiased bicubic) | `cos = 1.000000`, `max_abs = 0.000000` | Bit-exact on all 4 images (including `275x197` to `320x224`) |
| 27-layer CUDA ViT + 2x2 merger (`small_grid`) | `cos = 0.999640`, `0` NaNs | vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`ocr_banner`) | `cos = 0.995256`, `0` NaNs | vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`non_multiple`) | `cos = 0.999597`, `0` NaNs | `275x197` resized to `320x224`, vs HF PyTorch BF16 |
| 27-layer CUDA ViT + 2x2 merger (`chart_bars`) | `cos = 0.998741`, `0` NaNs | vs HF PyTorch BF16 |
| 35B E2E `ocr_banner` (`--mtp 1`) | Reads `SPARKLES 2026 GB10 CODE: 48291` | Exact `mrope_delta` (`-60`, `-12`, `-70`), `10/10` MTP-1 lossless |
| 35B E2E `chart_bars` (`--mtp 1`) | Matches HF `#1` token (`1919`) | `15/16` MTP-1 lossless |
| 35B E2E `small_grid` (`--mtp 1`) | Identifies all 4 colored quadrants | `14/17` MTP-1 lossless |
| Mid-image non-4-aligned chunked prefill | `cos = 1.000000` | Cross-chunk `pending_ik_pos3d` tracking |
| Text-only regression gate | `80.91 tok/s` `c1` plain (`0.0%` regression) | `test_engine_parity` `14/14`, `test_serving_engine` `26/26`, `lazy_graph_captures = 0` |
| Zero-dep C++17 image decoder (`src/core/sparkles_image.h`) | `max_err = 0` vs PIL/libjpeg-turbo | PNG, Baseline and Progressive JPEG, BMP, PPM; `8192x8192` progressive JPEG SOS bombs rejected in `0.011 ms` |
| Live multimodal E2E (`tests/test_vision_server_e2e.py`) | All suites PASS | OpenAI `/v1/chat/completions`, `/v1/responses`, Anthropic `/v1/messages`, Turn-2 RAM and `--kv-disk-dir` prefix hits, same-resolution anti-collision, mixed `c4`, HTTP 400 validation, `--no-vision`, `lazy_graph_captures = 0` |

## Sprint 16 (`v1.5.0`) additions on canonical H2

| Feature or kernel benchmark | Baseline (`v1.4.0` / cold) | Sparkles `v1.5.0` | Delta |
|---|---:|---:|---:|
| `--ple-disk` 1M `sparkles_server` UMA footprint | `60.75 GB` (resident FP8 PLE) | `40.28 GB` (`--ple-disk`) | `-20.47 GB` (`-33.7%`) |
| `--ple-disk` cold page-cache server startup | `18.31 s` | `9.02 s` | `2.03x` faster |
| `--ple-disk` 8K prefill / `c1` code DFlash2 (`256t`) | `8,359 tok/s` / `175.3 tok/s` | `8,382` warm (`8,302` cold) / `170.7 tok/s` | `+0.27%` (`-0.68%` cold) / `-2.6%`, `0.000e+00` diff |
| `--kv-disk-dir` cold-restart `32K` TTFT (`271.2 MB` `.skv`) | `4,010.1 ms` | `510.4 ms` | `7.86x` faster (`100%` exact parity) |
| `--kv-disk-dir` cold-restart `128K` TTFT (`865.3 MB` `.skv`) | `18,832.3 ms` | `1,086.6 ms` | `17.33x` faster (`100%` exact parity) |
| Parallel batched QSA decode `B=4 @ 128K` end-to-end | `225.49 agg tok/s` (`70.16 us` select) | `232.61 agg tok/s` (`20.61 us` select) | `+3.16%` (`3.40x` kernel; `5.79x` at `256K`) |
| Parallel batched QSA decode `B=8 @ 128K` end-to-end | `344.89 agg tok/s` | `352.64 agg tok/s` | `+2.25%` (`2.50x` kernel at `B=8 32K`) |
| `qsa_idx_select_blocks_kernel` / 2D-tiled `ple_conv` | Serial `tid==0` / 1D channel launch | Warp-shuffle prefix / `(T_tile=64, C)` tiled | `3.35x to 3.59x` / `1.30x to 1.98x` (`~213 GB/s`) |
| GPU `presence_penalty` + `/v1/messages` + `/v1/responses` | Not available | `<1 MB` bitset (`B=32`), `0.0%` overhead at `0.0f` | `lazy_graph_captures = 0`, in-step DFlash2/MTP tracking |

## Sprint 15 (`v1.4.0`) versus `v1.3.0` on canonical H2

| Benchmark | `v1.3.0` | `v1.4.0` | Delta |
|---|---:|---:|---:|
| `1M` prefill (`1,047,000` tok, `c8192`, `M9X4V7KP` PASS) | `7,744.8 tok/s` (`135.19 s`) | `8,603.9 tok/s` (`121.69 s`) | `+11.1%` (`-13.50 s`) |
| `512K` prefill (`524,000` tok, `NV4K512Z` PASS) | `7,925.8 tok/s` | `8,619.9 tok/s` | `+8.8%` |
| `256K` prefill (`262,000` tok, `NV4K256Y` PASS) | `8,119.4 tok/s` | `8,681.9 tok/s` | `+6.9%` |
| `128K` prefill (`131,000` tok, `NV4K128X` PASS) | `8,328.5 tok/s` | `8,767.3 tok/s` | `+5.3%` |
| `1M` decode (`c1` plain) | `70.43 tok/s` | `73.59 tok/s` (`74.89` solo 15C) | `+4.5%` |
| `c1` `math_reasoning` `256t` (Chained DFlash2) | `165.97 tok/s` | `182.62 tok/s` | `+10.0%` |
| `c1` `400t code_cuda` (Chained DFlash2) | `164.72 tok/s` | `175.43 tok/s` | `+6.5%` |
| `c4` `400t code_cuda` (Chained DFlash2) | `444.19 tok/s` | `461.02 tok/s` | `+3.8%` |
| `32K` DFlash2 needles (`3/3` PASS) | `128.63 tok/s` | `134.23 tok/s` | `+4.4%` |
| Mixed `2x58.7K + 4dec + 1 short` TTFT / ITL p99 | `889.4 ms` / `552.4 ms` | `415.6 ms` / `297.0 ms` | `-53.3%` / `-46.2%` |
| Mixed `4x4K + 4dec + 1 short` TTFT / ITL p99 | `479.6 ms` / `309.3 ms` | `218.5 ms` / `178.9 ms` | `-54.4%` / `-42.2%` |
| `c24` / `c32` live HTTP/SSE Batched MTP-1 (`64t`) | `498.1` / `576.5 tok/s` | `535.8` / `627.2 tok/s` (`753.4` E2E) | `+7.6%` / `+8.8%` |
| Steady-state engine `B=24` / `B=32` Batched MTP-1 | `493.7` / `559.3 tok/s` | `651.9` / `700.3 tok/s` | `1.32x` / `1.25x` |
| `1M` OpenCode `c1` wall time / decode (`seed=42`) | `188.93 s` / `131.03 tok/s` | `179.42 s` / `136.88 tok/s` | `-9.51 s` / `+4.5%` |

## Per-prompt `c1` and `c4` decode (canonical H2 NVFP4)

| Prompt | `c1` plain (`128t`) | `c1` Chained DFlash2 (`256t`) | `c1` Chained DFlash2 (`400t`) | `c4` Chained DFlash2 (`400t` agg) |
|---|---:|---:|---:|---:|
| `prose` | `80.34` | `97.96` | `97.84` | `216.44` |
| `code_cuda` | `81.81` | `177.77` | `175.43` | `461.02` |
| `math_reasoning` | `81.40` | `182.62` | `175.47` | `334.63` |
| `multilingual` | `80.32` | `107.73` | `108.18` | `281.71` |
| `tool_json` | `81.75` | `261.90` | `261.52` | `772.07` (`775.65` at `256t`) |
| `multiturn_chat` | `81.25` | `112.73` | `108.63` | `378.86` |

## Long-context scaling (`8K` to `1M`, canonical H2, Sprint 15 legacy W4A4 mode 1)

These `8K` to `1M` scaling measurements were recorded in Sprint 15 on the prior W4A4 `mode 1` prefill path (`--prefill-mode 0` keeps the 4 dense W4A4 projections). For current default `mode 1` (`4K` / `8K` / `128K`), `SPARKLES_PREFILL_MOE=w4a8`, and `mode 2` prefill throughput, see the near-BF16 mode-1 prefill table above.

| Context | Tokens | Prefill (tok/s) | Prefill wall | Decode (tok/s) | Needle verification |
|---|---:|---:|---:|---:|---|
| `8K` (`c8192`) | `8,199` | `8,359.3` | `0.98 s` | `80.62` | `4/4` PASS (`8LOTACUD`, `T4ON3JF4`, `9JGEHNIT`, `NWVIAR4G`) |
| `32K` DFlash2 (`c8192`) | `32,814` | `7,920.5` | `4.14 s` | `134.23` | `3/3` PASS (`S9C0YWQX`, `THAOXPOE`, `5KJWE0W7`) |
| `128K` (`c8192`) | `131,000` | `8,767.3` | `14.94 s` | `77.15` (`232.6` `c4`, `352.6` `c8`) | `1/1` PASS (`NV4K128X`) |
| `256K` (`c8192`) | `262,000` | `8,681.9` | `30.18 s` | `76.13` | `1/1` PASS (`NV4K256Y`) |
| `512K` (`c8192`) | `524,000` | `8,619.9` | `60.79 s` | `74.94` | `1/1` PASS (`NV4K512Z`) |
| `1M` (`c8192`) | `1,047,000` | `8,603.9` | `121.69 s` | `73.59` | `1/1` PASS (`M9X4V7KP`) |

Prefill throughput drops by only `1.86%` across an `8x` context expansion from `128K` (`8,767 tok/s`) to `1,047,000` tokens (`8,604 tok/s`).

## Single-server zero-flag 4-tier live Rex OpenCode stress gate

All 4 tiers ran sequentially against one zero-flag `./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10` process (`max_batch=32`, `batch_mtp_cap=32`, `max_ctx=1048576`, `89,600` NVFP4 pages, `60.75 GB` GPU, `seed=42`, `TUI_MODE=grid`, zero restarts between tiers).

| Tier | Concurrency and context | Wall time | Pass and unittest | Valid tool calls | TTFT p50 | Decode tok/s | Active spec (`DF2` / `MTP1`, acc) | Errors / leaks |
|---|---|---:|---:|---:|---:|---:|---|---|
| `burst` | `c8` + 2 cancels (`32K`) | `50.03 s` | `8/8` | `56/56` | `0.434 s` | `40.6` | `127` DF2 / `477` MTP1 (`4,073/5,190`) | `0` / `0` |
| `128k` | `c10` (`131,072`) | `396.04 s` | `10/10` | `102/102` | `0.590 s` | `33.17` | `579` DF2 / `1,378` MTP1 (`15,574/19,829`) | `0` / `0` |
| `256k` | `c5` (`262,144`) | `326.23 s` | `5/5` | `50/50` | `0.717 s` | `45.87` | `345` DF2 / `1,079` MTP1 (`8,078/10,744`) | `0` / `0` |
| `1m` | `c1` (`1,048,576`) | `179.42 s` | `1/1` | `11/11` | `0.222 s` | `136.88` | `872` DF2 / `0` MTP1 (`3,014/5,879`) | `0` / `0` |
| **Total** | **1 server, 0 restarts** | **951.7 s** | **`24/24` (`100%`)** | **`219/219` (`100%`)** | - | - | `1,923` DF2 + `2,934` MTP1 | `0` 5xx, `0` parse, `0` leaks, `SIGTERM exit=0` |

## Paired exact BF16 versus Sparkles H2 quality baseline

Exact paired evaluation across 344 items (non-thinking, unsteered, greedy) comparing the 110 GB BF16 reference (`15.27 tok/s`) against 21.7 GB Sparkles NVFP4 H2 (`307 to 326 tok/s`, ~20x faster). Full methodology, full 844-item and thinking-low baselines, and McNemar flip tables are in [`docs/quality_baseline_v1_3_1.md`](quality_baseline_v1_3_1.md).

| Suite | Matched N | Exact BF16 | Sparkles H2 NVFP4 | Retention | McNemar `p` |
|---|---:|---:|---:|---:|---:|
| HumanEval | `164` | `92.07%` (`151/164`) | `95.12%` (`156/164`) | `103.31%` | `0.1797` |
| GSM8K | `60` | `98.33%` (`59/60`) | `95.00%` (`57/60`) | `96.61%` | `0.5000` |
| MMLU-Pro (5/subject) | `70` | `75.71%` (`53/70`) | `77.14%` (`54/70`) | `101.89%` | `1.0000` |
| IFEval (prompt strict) | `50` | `70.00%` (`35/50`) | `74.00%` (`37/50`) | `105.71%` | `0.7266` |
| **Pooled** | **`344`** | **`86.63%` (`298/344`)** | **`88.37%` (`304/344`)** | **`102.01%`** | **`0.3616`** |

## Standalone CLI benchmark commands

```bash
# Single-user Chained 2-Step DFlash2 (256t)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# Low-memory demand-paged FP8 PLE (-20.47 GB UMA)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --ple-disk \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 256 --bench

# Real 1M-context (1,047,000 tok) prefill and decode
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1048576 --prefill-chunk 8192 \
  --token-ids-file prompt_1m_ids.txt \
  --max-tokens 24 --bench

# Batched c4 Chained DFlash2
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dflash2-nvfp4 \
  --dflash2-adaptive --suffix-spec \
  --token-ids-file prompt_ids.txt \
  --max-tokens 400 --bench-reps 3 --bench

# Batched B=32 fixed-depth MTP-3 with 64K draft shortlist (128t)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --mtp 3 --no-mtp-adaptive --draft-vocab 65536 \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench-reps 2 --bench

# Batched B=32 adaptive MTP-3 with auto-gated 64K draft shortlist (128t)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --batch 32 --mtp 3 --mtp-adaptive --draft-vocab auto \
  --token-ids-file prompt_ids.txt \
  --max-tokens 128 --bench-reps 2 --bench

# On-policy DFlash2 prefill-only tap dump (Q4DFTAPS v1 container)
./build/qwen4_engine \
  --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --dump-dflash2-taps out.taps --token-ids-file prompt_ids.txt

# Native CUDA Qwen4 27-layer ViT encode latency benchmark (BF16 default and opt-in --vision-fp8)
./build/test_qwen4_vision --vision-weights models/qwen4_vision.bin --bench-vit
./build/test_qwen4_vision --vision-weights models/qwen4_vision.bin --vision-fp8 --bench-vit

# Live server with adaptive MTP-3, auto draft shortlist, opt-in FP8 ViT, and P-core pinning (or --no-pin-pcores)
./build/sparkles_server --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --mtp 3 --mtp-adaptive --draft-vocab auto --vision-fp8

# Prefill modes: default mode 1 (W4A8 dense + W4A16 BF16 MoE), opt-in 2-term NVFP4 MoE, opt-in W4A8 MoE, and mode 2
./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --prefill-mode 1 --token-ids-file prompt_ids.txt --max-tokens 16 --bench

SPARKLES_PREFILL_MOE=nvfp4_2term ./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --prefill-mode 1 --token-ids-file prompt_ids.txt --max-tokens 16 --bench

SPARKLES_PREFILL_MOE=w4a8 ./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --prefill-mode 1 --token-ids-file prompt_ids.txt --max-tokens 16 --bench

./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --prefill-mode 2 --token-ids-file prompt_ids.txt --max-tokens 16 --bench

# Optional opt-out toggles for VMM demand-paged KV and Leviathan sampled DFlash2
SPARKLES_DISABLE_VMM=1 SPARKLES_DF2_LEVIATHAN_SHAPE=0 ./build/sparkles_server \
  --model models/qwen4_recipe_b_plus_h2.q4gb10

# Inkling-2-Mini live server (Sprint 10C: FP8 KV, INT8 dense, NVFP4 DSpark, disk prefix cache)
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --kv-disk-dir /var/cache/sparkles_ink2_kv

# Inkling-2-Mini standalone engine and E2E verification suites
make test-inkling2 INKLING2_MODEL=models/Inkling-2-Mini
```
