# Sparkles testing and pre-release QA guide

Sparkles validates changes across five tiers before merge or release. Start at Tier 1 on CPU, then run the GPU tiers covering the backends and files you changed.

## Tier 1: Model-free CPU unit tests

Run the CPU gate after every edit. It requires no GPU and no model weights.

```bash
make test-cpu
```

`make test-cpu` builds and runs nine checks:

- `build/test_sparkles_image`: RFC 4648 base64, data URI, PNG, baseline and progressive JPEG, BMP, and PPM decoding with zip-bomb and SOS-bomb limits.
- `build/test_m5_host`: `18/18` checks covering Mistral 5 Nano and Flash hybrid pattern parsing, sharded safetensors reader, Tekken V15 tokenizer, parallel memoized BPE (`BpeThreadPool`, open-addressing rank table, L2 piece cache), chat template, V15 protocol hardening (`!in_think_` gating on `id_tool_calls`, strict JSON object validation with UTF-8 plain-content fallback, empty and reasoning-only turn normalization with prefix-cache isolation, collision-free `call_<seed>_<index>` IDs), `M5VocabNumTable` and Cycle/Advancing-Counter Suffix unit tests, CPU Pixtral image preprocessing, `.svec` Wide Residual parity, and FP64 math invariants (built when `ENABLE_M5=1`).
- `build/test_glimmer_host`: `4/4` checks covering Muse-Glimmer-1.5-30B `config.json` and 3:1 layer-schedule parsing, sharded safetensors reader, o200k BPE tokenizer, ATEM tool-call streaming decoder, and ViT-G/14 CPU image preprocessing (built when `ENABLE_GLIMMER=1`).
- `tools/test_rex_board.py`: Rex live telemetry board layout, event parsing, and JSONL replay.
- `tools/svec_lab/test_svec_lab.py`: Activation steering spec parsing, synthesis math, and `.svec` binary serialization.
- `tools/eval_suite.py --self-test`: Evaluation prompt formatting, grading, architecture detection (`qwen4`, `inkling2`, `m5`, `glimmer`), and McNemar comparison math.
- `tests/test_logprob_vectors.py --self-test`: Compact logprob vector parser, comparator, and tolerance checks across `qwen4`, `inkling2`, `m5`, and `glimmer`.
- `.agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --self-test`: Model bootstrap generator checks.
- `make test-opencode-stress-selftest`: OpenCode stress driver and Rex orchestration self-tests.

Run the tokenizer parity suite whenever you touch `qwen4_bpe.{h,cpp}`, `inkling2_tokenizer.{h,cpp}`, `m5_tokenizer.{h,cpp}`, `glimmer_tokenizer.{h,cpp}`, or `src/sparkles_jinja.h`:

```bash
python3 tests/test_tokenizer_parity.py
```

## Tier 2: Isolated CUDA kernel parity and Compute Sanitizer

Build all targets cleanly and confirm zero compiler warnings, zero `libcuda.so` `DT_NEEDED` entries (`readelf -d`), zero `ptxas` local-memory spills (`STACK:0 LOCAL:0`), and zero ABI `CALL.REL` instructions.

```bash
make clean && make -j$(nproc) all \
  build/test_engine_parity \
  build/test_serving_engine \
  build/test_qwen4_vision \
  build/test_dspark_parity \
  build/test_inkling2_vision \
  build/test_m5_parity \
  build/test_glimmer_parity \
  build/quant_helper
readelf -d build/sparkles_server build/qwen4_engine build/inkling2_engine build/m5_engine build/glimmer_engine | grep -c libcuda.so || true
```

Run the standalone CUDA parity suites:

```bash
./build/quant_helper --self-test
make test                        # build/test_engine_parity (16/16: Qwen4 kernels, MTP, DFlash2, .svec, --ple-disk)
make test-serving                # build/test_serving_engine (34/34: scheduler, VMM KV, Top-20 & Leviathan samplers, K1-shared QSA, adaptive MTP, vocab bitmask, --kv-disk-dir)
# Sprint 29–42 standalone Qwen4 unit & sanitizer targets (tests/test_s29*.cu, tests/test_s30*.cu, tests/test_moe_int3_down.cu, tests/test_s31*.cu, tests/test_pack_moe_int3_down.py, tests/test_pack_dense_rht_nvfp4.py, tests/test_dense_rht_nvfp4.cu, tests/test_s32*.cu, tests/test_s33*.cu, tests/test_s34*.cu, tests/test_s35*.cu, tests/test_s36*.cu, tests/test_s37*.cu, tests/test_s38*.cu, tests/test_s39*.cu, tests/test_s40*.cu, tests/test_s41*.cu, tests/test_s42*.cu):
#   test_s29b_prefill_unit, test_s29c_unit, test_s30a_dispatch, test_s30b_hc_fusion, test_s30c_moe_down, test_s30d_fp8_tc,
#   test_pack_moe_int3_down.py, test_moe_int3_down, test_s31b_prefill_leap, test_s31c_decode_opt,
#   test_pack_dense_rht_nvfp4.py, test_dense_rht_nvfp4, test_s32b_prefill_opt, test_s32c_df2_opt,
#   test_s33a_prefill_opt, test_s33b_gdn_qsa_opt, test_s33c_decode_df2_opt, test_s33d_dspark24,
#   test_s34a_dflash2_code_lazy, test_s34b_qsa_gdn_opt, test_s34c_prefill_leap, test_s34d_decode_trunk_opt,
#   test_s35a_prefill_leap, test_s35b_dflash2_code_leap, test_s35c_c8_gdn_qsa_opt, test_s35d_trunk_bw_opt,
#   test_s36a_moe_trellis, test_s36b_code_spec_leap, test_s36c_prefill_8k_leap, test_s36d_gdn_qsa_prefill,
#   test_s37a_prefill_15k, test_s37b_qsa_mq4_gdn_prefill, test_s37c_dspark24_overlap, test_s37d_trellis_prefill_pilot,
#   test_s38a_moe_trellis_fp8_prefill, test_s38b_hc_prefill_overhaul, test_s38c_dense_rht_pareto, test_s38d_qsa_gdn_prefill,
#   test_s39b_hc_compressed_r, test_s39c_async_chunk_audit,
#   test_s40a_m8192_fallbacks, test_s40b_hc_tc_floor, test_s40c_gdn_qsa_prefill, test_s40d_staggered_c4_decode,
#   test_s41a_pareto_moe_dense, test_s41b_hc_256t_coresident, test_s41c_gdn_qsa_push, test_s41d_c4_decode_push,
#   test_s42a_c4_decode_clincher, test_s42b_dense_moe_gdn_quant, test_s42c_router_hc_prefill, test_s42d_gdn_qsa_verify_prefill,
#   test_lm_head_q2 (extended with 19 gate checks + 9 (temp, top_p) exact 0-KL AffQ4 tests), test_s3c_df2_sampled_1m, test_s3c_qsa_1m_c32
./build/test_qwen4_vision        # Qwen4 BF16 and --vision-fp8 ViT parity and VisionEmbedCache
./build/test_dspark_parity       # Inkling-2-Mini DSpark parity
./build/test_inkling2_vision     # Inkling-2-Mini BF16 and --vision-fp8 ViT parity
make test-m5                     # build/test_m5_host (18/18) + tests/test_m5_reference.py FP64 oracle + build/test_m5_parity (Stage 3B certified: --sparse-fc2-only, --wave19a-only, --wave21a-only; VmmSlab GDP/KV/DSA pools and live trim, bucketed graphs, graph-captured exact GPU top_p/top_k MTP + AffQ4 verify, lossless 256K to 1M DSA attention, m5_exact_replay_min_pos() = 128, WHT-16 DENSEW4R1, 4x-ILP sparse-FC2 MXFP4 MoE, K=64 BigJump, M5PrefillGraphCache)
make test-glimmer                # build/test_glimmer_host (4/4) + tests/test_glimmer_reference.py FP64 oracle + build/test_glimmer_parity (BF16, NVFP4, FA2 D=128)
```

Run NVIDIA Compute Sanitizer on every touched CUDA kernel before release. When running CUDA 13.0 `compute-sanitizer` on CUDA 13.5 binaries on DGX Spark GB10, set `LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`.

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool initcheck --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool synccheck --error-exitcode 1 ./build/test_engine_parity
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 ./build/test_serving_engine
```

### UMA-safe `racecheck` rule on 119.6 GiB GB10

Never run unfiltered `compute-sanitizer --tool racecheck` on full resident 30B to 95B model weights on 119.6 GiB unified memory. Shadow tracking tables allocate 75+ GiB on top of resident weights and trigger the Linux OOM killer.

Always bound `racecheck` memory well below `80 GiB` using one of two methods:

1. Run `racecheck` on synthetic `< 2 GiB` unit tests (`./build/test_engine_parity`, `./build/test_serving_engine`, `./build/test_dspark_parity`, `./build/test_s29b_prefill_unit`, `./build/test_s29c_unit`, `./build/test_s30a_dispatch`, `./build/test_s30b_hc_fusion`, `./build/test_s30c_moe_down`, `./build/test_s30d_fp8_tc`, `./build/test_moe_int3_down`, `./build/test_s31b_prefill_leap`, `./build/test_s31c_decode_opt`, `./build/test_dense_rht_nvfp4`, `./build/test_s32b_prefill_opt`, `./build/test_s32c_df2_opt`, `./build/test_s33a_prefill_opt`, `./build/test_s33b_gdn_qsa_opt`, `./build/test_s33c_decode_df2_opt`, `./build/test_s33d_dspark24`, `./build/test_s34a_dflash2_code_lazy`, `./build/test_s34b_qsa_gdn_opt`, `./build/test_s34c_prefill_leap`, `./build/test_s34d_decode_trunk_opt`, `./build/test_s35a_prefill_leap`, `./build/test_s35b_dflash2_code_leap`, `./build/test_s35c_c8_gdn_qsa_opt`, `./build/test_s35d_trunk_bw_opt`, `./build/test_s36a_moe_trellis`, `./build/test_s36b_code_spec_leap`, `./build/test_s36c_prefill_8k_leap`, `./build/test_s36d_gdn_qsa_prefill`, `./build/test_s37a_prefill_15k`, `./build/test_s37b_qsa_mq4_gdn_prefill`, `./build/test_s37c_dspark24_overlap`, `./build/test_s37d_trellis_prefill_pilot`, `./build/test_s38a_moe_trellis_fp8_prefill`, `./build/test_s38b_hc_prefill_overhaul`, `./build/test_s38c_dense_rht_pareto`, `./build/test_s38d_qsa_gdn_prefill`, `./build/test_s39b_hc_compressed_r`, `./build/test_s39c_async_chunk_audit`, `./build/test_s40a_m8192_fallbacks`, `./build/test_s40b_hc_tc_floor`, `./build/test_s40c_gdn_qsa_prefill`, `./build/test_s40d_staggered_c4_decode`, `./build/test_s41a_pareto_moe_dense`, `./build/test_s41b_hc_256t_coresident`, `./build/test_s41c_gdn_qsa_push`, `./build/test_s41d_c4_decode_push`, `./build/test_s42a_c4_decode_clincher`, `./build/test_s42b_dense_moe_gdn_quant`, `./build/test_s42c_router_hc_prefill`, `./build/test_s42d_gdn_qsa_verify_prefill`, `./build/test_lm_head_q2`, `./build/test_s3c_df2_sampled_1m`, `./build/test_s3c_qsa_1m_c32`, `./build/test_m5_parity --sparse-fc2-only`, `./build/test_m5_parity --wave19a-only`, `./build/test_m5_parity --wave21a-only`, or `./build/test_m5_parity` on a synthetic checkpoint from `tests/test_m5_reference.py`).
2. When targeting a specific kernel inside a full engine binary, filter with `--kernel-name kns=<target_substring>` and cap model residency (for example `--ple-disk --max-ctx 1024 --prefill-chunk 512 --max-tokens 16 --sanitizer` on `qwen4_engine`):

```bash
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 \
  --kernel-name kns=<target_substring> \
  ./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-fp8-file models/qwen4_ple_fp8.bin --ple-disk \
  --kv-nvfp4 --indexer-fp8 --gdn-state-bf16 \
  --max-ctx 1024 --prefill-chunk 512 --max-tokens 16 --sanitizer --token-ids 1,2,3,4
```

A release requires `0` errors, `0` leaked bytes, and `0` shared-memory race hazards.

## Tier 3: Compact offline logprob vectors

Compact reference fixtures live under `tests/test-vectors/<model>/local-golden.vec.json`. Each fixture locks top-20 next-token log-probability distributions across four prompts (factual prose, Python code, short math, and JSON output) without loading a 100 GB PyTorch reference model during routine QA.

Verify one or all architectures:

```bash
make test-vectors-qwen4
make test-vectors-inkling2
make test-vectors-m5
make test-vectors-glimmer
# Or parameterize ARCH, MODEL, and VECTOR_ARGS:
make test-vectors ARCH=qwen4 MODEL=models/qwen4_recipe_b_plus_h2.q4gb10
```

- `make test-vectors-qwen4` checks `build/qwen4_engine` (`--ple-fp8-file models/qwen4_ple_fp8.bin --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`) against `tests/test-vectors/qwen4/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-inkling2` checks `build/inkling2_engine` (`--dense-int8 --kv-fp8`) against `tests/test-vectors/inkling2/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL).
- `make test-vectors-m5` checks `build/m5_engine` (`--no-vision` zero-flag Stage 3B canonical R5 WHT-16 MSE-NVFP4 + MXFP4 default `M5_VEC_FLAGS`) against `tests/test-vectors/m5/local-golden.vec.json` (`4/4` PASS, `0.00000` KLMax). Exact SparkModelBench `fidelity.py` (BOS enabled) measures `1.455773` (`+0.00707`, `0` non-finite, `lossy: null`) on short and `0.650277` (`+0.00468`) on `32K` (opt-in `--dense-mode fp8` reference floor: `1.45518` short / `0.64818` `32K`). Recapture when intentionally changing numerics with `python3 tests/test_logprob_vectors.py --capture --arch m5 --model models/Mistral-5-Nano --extra-args "--no-vision" --out tests/test-vectors/m5/local-golden.vec.json`.
- `make test-vectors-glimmer` checks `build/glimmer_engine` (`--no-vision`) against `tests/test-vectors/glimmer/local-golden.vec.json` (`4/4` PASS, `0.00000` diff and KL in a single boot).

## Tier 4: Curated hard capability evaluation

Run the curated hard suite against a live `build/sparkles_server` process to catch numerical, template, or sampler regressions that pass short token parity checks.

Fast pre-merge smoke gate:

```bash
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=m5
make test-quality-smoke BASE_URL=http://127.0.0.1:8000 ARCH=glimmer
```

Full curated hard gate before tagging a release:

```bash
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=qwen4
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=inkling2
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=m5
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=glimmer
```

Locked GB10 `hard-smoke` baselines (`12` items, greedy `temperature = 0.0`, `--retry-incomplete`):

| Model and baseline file | `mmlu_pro` | `olympiad_math` | `livebench_reasoning` | `code_security` | Pooled | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B `v1.9.0` (`bench/baselines/qwen4_v1_8_0_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `257.3 agg tok/s` (`6.906 a/r`) |
| Inkling-2-Mini Sprint 11 (`bench/baselines/inkling2_sprint10c_hard_smoke.json`) | `3/3` | `2/3` | `3/3` | `3/3` | `11/12` (`91.67%`) | `70.6 agg tok/s` |
| Mistral 5 Nano Sprint 4E reference ([`bench/baselines/m5_nano_hard_smoke.json`](../bench/baselines/m5_nano_hard_smoke.json)) | `3/3` | `3/3` | `2/3` | `3/3` | `11/12` (`91.67%`) | `38.94 agg tok/s` |
| Mistral 5 Nano Wave 20 canonical zero-flag R5 (`--dense-mode auto`, `MASK=1` 4-MLP MXFP8, grouped FP8 DSA verify, fused LN+MXFP8 `idx_q_proj`, `T >= 1024` 1-term gate, Q2 greedy + `AffQ4-b64` `T > 0` `lm_head`, `effort=high, max_tokens=1536, c=4`) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `lazy_graph_captures = 0` |
| Muse-Glimmer-1.5-30B `v3.0.0` ([`bench/baselines/glimmer_hard_smoke.json`](../bench/baselines/glimmer_hard_smoke.json), NVFP4, DFlash-2 + suffix, `--kv-nvfp4`) | `3/3` | `3/3` | `3/3` | `3/3` | `12/12` (`100.00%`) | `56.0 agg tok/s` (`6.14 a/r`, `McNemar p = 1.0000`) |

At Stage 3B (`aa9efdb` on `origin/main`), exact SparkModelBench `fidelity.py` (BOS enabled, zero-flag default) certifies `1.455773` on short (`+0.00707`, `0` non-finite, `lossy: null`) and `0.650277` on `32K` (`+0.00468`) against SparkChonk 0.3.0 Strict (`1.44870` and `0.64560`). Wave 20 canonical zero-flag `hard-smoke` (`12` items, `effort=high, max_tokens=1536, c=4`, `12/12` `100.00%`, `lazy_graph_captures = 0`) and Wave 14C full `hard-32` (`32` items, `c=4`, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json), `32/32` `100.00%`) remain retained. For full paired comparisons against locked baselines in `bench/baselines/`, run `tools/eval_suite.py` with `--compare-baseline` and `--rex`.

## Tier 5: Live serving, vision, and stress E2E

Verify the full HTTP/SSE stack, OpenAI and Anthropic protocol adapters, multimodal vision, disk prefix caching, and long-context concurrency.

### Fast pre-promotion live regression gate (~45 s)

Run three fast checks against one already-running `build/sparkles_server` instance before promoting any optimization wave to `main`. Together they take about `45 s` and replace slow full `opencode_stress.py` per-wave runs. Reserve full `opencode_stress.py` suites for major releases (`vX.0.0`) or scheduler refactors.

1. **Multi-turn tool-call smoke (`10` to `15 s` inside existing serving E2E).** Run `3` to `4` multi-turn tool-call and `tool_result` exchanges against the live server. Confirm HTTP `200`, valid parsed `tool_calls`, and `0` HTTP `502` `tool_call_error` responses.
2. **Short-prompt `c1`, `c2`, `c4`, and `c8` concurrency check (`~20 s` on the same live server).** Send short (`~256t`) decode-bound requests across `c1`, `c2`, `c4`, and `c8`. This catches decode-bound `c2` and `c4` throughput regressions that prefill-heavy `4K` sweeps hide.
3. **Long-horizon `512t` greedy exactness check (`~10 s` inside `--batch-cases`).** Run one `512`-token greedy code prompt in a single loaded engine boot. Compare `no_lm_head_q2: true` against `no_lm_head_q2: false` (or compare baseline against candidate speculative decoding or prefill). This catches long-horizon `lm_head` argmax drift that `32`-token golden logprob checks miss.

**Post-merge re-check rule.** Whenever a branch merges a shared `src/sparkles_scheduler.*` or `src/core/*` change, re-run this `45 s` live gate before pushing to `origin/main`.

Qwen4-35B-A3B live suites and permanent 4-lane SMB Pre-Push Gate:

```bash
python3 tests/test_server_e2e.py       # 22/22 live HTTP/SSE serving, VMM KV, and sampler checks
python3 tests/test_protocol_adapters.py # OpenAI, Anthropic, and CPU-only POST /tokenize checks across all architectures
make test-vision ARCH=qwen4
make test-opencode-stress-quick-rex    # Fast burst c4 + cancel smoke gate
make test-opencode-stress-rex          # Full 4-tier gate: burst, 128k, 256k, 1m
```

Qwen4-35B-A3B Sprint 29–42 & Stage 3C certification and permanent 5-lane SMB Pre-Push Gate (exact production server flags, zero custom `SPARKLES_*` env overrides, no `--prefill-chunk` CLI flag):

- **Unit, parity, and 4-tool sanitizer gates (Stage 3C `cad99d6`).** Clean 4-backend rebuild (`qwen4`, `m5`, `inkling2`, `glimmer`) finishes with `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, `0` PDL in `dflash2`/`dspark16`, and `0` `CALL.REL` on new/modified kernels. `test_qwen4_bpe`, `test_m5_host`, `test_engine_parity` (`16/16`), `test_serving_engine`, `test_lm_head_q2` (19 gate checks + 9 `(temp, top_p)` exact 0-KL `AffQ4-b64` checks + `512/512` Q2 bit-exact), `test_s3c_df2_sampled_1m` (zero-sync sampled `SWITCH` overlap, lossless suffix `k_eff = 0` guard, FP64 RoPE `2.99e-7` at `1M`, `rows > 2048` tap-commit WAW fix), `test_s3c_qsa_1m_c32` (`1M` 64-bit QSA + bin-0 guard + `uint4` `B=16/32` batch indexer + bit-exact tiny-ring `d_ik_cache` + `MOETRL1` `T <= 256` LPT/`M_CHUNK=32`), live 35B `AffQ4` `T=0.7, top_p=0.95` (`64/64` exact match, `max_KL = 0.0000000`), and live 35B `response_format: json_schema` all PASS. All 4 Compute Sanitizer tools report `0` errors and `0` hazards (`memcheck` `0` errors, `racecheck` `0` hazards across `B=1/2/4` lean 35B + unit tests, `synccheck` and `initcheck` `0` errors).
- **Stage 3C 5-lane SMB Pre-Push Gate (`16x270K`, zero env overrides) & Single-Boot `32x1M` 2D Matrix (`cad99d6`).** Every Qwen4 promotion passes all five canonical lanes vs `v3.20.0` (`69f6e0f`, `#1` `93.2`): (1) Decode (`15/15` gates, `0` caps/loops — `GM 262.49`, Run 1 `263.14`, `251.0 / 142.7 / 504.9`); (2) Concurrency (`C8 493.4` peak `502.8`, `C4` peak `428.5`); (3) Staggered C4 (`11.905 s` median, Run 1 `11.834 s`, max gap `0.550 s`); (4) Cold Prefill (`8K 13,203`, `32K 13,288`, `64K 13,256`, `128K 13,099`, `256K 12,825 tok/s`, warm replay `15–73 ms`); and (5) Fidelity (`20.0/20`, `lossy: null`, `nf = 0` — `Short 1.326873`, `32K 0.617779`, `-0.0018` better than `v3.20.0`), with `16x270K` Boot UMA `79.78 GiB`, peak UMA `86.34 GiB`, peak temp `85.0°C`, `lazy = 0`, `SIGTERM rc = 0`, and `0` stray procs. The single-boot `32x1M` matrix (`--max-batch 32 --max-ctx 1048576 --prefix-cache-slots 8`, zero env overrides) further certifies `80.49 GiB` Boot UMA (`-9.3 GiB` vs `89.80 GiB`, `gpu_allocated_gb = 59.83 GB`, `MemFree = 45.36 GiB`, `warmup = 2.25 s`, `lazy = 0`), live `Qwen4Backend::trim_kv_vmm()` after `512K` (`63.2164 -> 59.8253 GB`, `-3.39 GB` exact return to boot / `-3.19 GiB` host UMA), `1M x C1` (`10,507–11,107 tok/s`, `163.9 ms` `6.36M tok/s` warm replay, `102.1` greedy / `93.4` sampled `91.5%`), `512K x C1..C4` (`512K x C4` `11,206 tok/s`, `108.2 ms` `19.03M tok/s` warm, `260.1` greedy / `265.4` sampled `102.0%`), and `short(256)` `C8 / C16 / C32` (`C8 510.5 / 481.9`, `C16 714.1 / 687.0`, `C32 1,089.0 / 968.4 tok/s`, peak UMA `<= 99.8 GiB`, peak temp `<= 85.0°C`).

Inkling-2-Mini live suites:

```bash
make test-inkling2 INKLING2_MODEL=models/Inkling-2-Mini
make test-vision ARCH=inkling2 INKLING2_MODEL=models/Inkling-2-Mini
```

Mistral 5 Nano live suites:

```bash
# 11/11 live serving certification: /health, [THINK] separation, SSE, prefix cache, batched MTP, Mistral V15 tools, transactional EOS cache hit, ignore_eos=true (lazy=0)
python3 tests/test_m5_serving.py --server build/sparkles_server --model models/Mistral-5-Nano

# Multi-slot 4x128K simultaneous uncached retrieval (65.99 s, 7,760 tok/s, 4/4 exact, 0 leakage, peak_gpu=57.09 GB, peak_uma=83.16 GiB, lazy=0, SIGTERM rc=0)
python3 tests/test_m5_concurrent_128k.py --server build/sparkles_server --model models/Mistral-5-Nano

# Multimodal Pixtral vision E2E in both BF16 (54.94 GiB total, 3.110 GiB ViT) and --vision-fp8 MXFP8 (53.44 GiB total, 1.605 GiB ViT, -1.505 GiB) modes
python3 tests/test_m5_vision_e2e.py --server-bin build/sparkles_server --model models/Mistral-5-Nano
```

Muse-Glimmer-1.5-30B live suites:

```bash
# 9/9 live serving certification: /health, to=self reasoning, SSE, prefix cache, 4-turn ATEM tool calls, DFlash-2 + suffix, SIGTERM rc=0
python3 tests/test_glimmer_serving.py --server build/sparkles_server --model models/Muse-Glimmer-1.5-30B-NVFP4

# Multimodal 50-layer ViT-G/14 vision E2E (PNG/JPEG, non-square checkerboard, 560x560, OCR "42", prefix-cache collision safety, text-only non-regression)
python3 tests/test_glimmer_vision_e2e.py --server-bin build/sparkles_server --model models/Muse-Glimmer-1.5-30B-NVFP4
```

Mistral 5 Nano Stage 3B certification summary (`aa9efdb` on `origin/main`, Sprint 1 to Stage 3B):

- **Build, static audit, unit tests, sanitizer, and determinism.** Clean rebuild passes with `0` compiler warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, and `CALL.REL == 0` across all 8 `build/models/m5/*.o`. `test_m5_host` passes `18/18`, `test_m5_parity` passes (`--sparse-fc2-only`, `--wave19a-only`, and `--wave21a-only`), and all 4 `compute-sanitizer` tools (`memcheck --leak-check full`, `racecheck`, `initcheck`, and `synccheck`) report `0` errors, `0` hazards, and `0` bytes leaked. `tests/test_logprob_vectors.py --arch m5 --verify` passes `4/4` (`0.00000` KLMax), and `tests/test_m5_serving.py` passes `11/11` (`lazy = 0`, `SIGTERM rc = 0`). Exact SparkModelBench `fidelity.py` (BOS ON, zero-flag default) certifies `Short = 1.455773` (`+0.00707`) and `32K = 0.650277` (`+0.00468`) with `lossy: null` and `0` non-finite. Pixtral Vision E2E remains certified in both BF16 (`54.94 GiB` total) and `--vision-fp8` (`53.44 GiB` total, `-1.505 GiB`).
- **Prefill, warm replay, `4x128K`, and `512K` to `1M` certification (`lazy = 0`).** Zero-flag 5-lane cold prefill and immediate replay certify `8K = 8,859 tok/s / 4 ms`, `32K = 8,818 tok/s / 10 ms`, `64K = 8,586 tok/s / 11 ms`, `128K = 8,176 tok/s / 33 ms`, and `262K = 7,346 tok/s / 64 ms` (`+207 tok/s` or `+2.9%` vs `v3.22.0`). Lowering `m5_exact_replay_min_pos()` from `512` to `128` with pre-warmed `B=1` decode graph dispatch on `T=1` replay tails cuts `short(256)` 2-message chat `N-1` replay TTFT from approximately `153 ms` to `2.5` to `3.4 ms`. Live `4x128K` retrieval (`tests/test_m5_concurrent_128k.py`) passes `4/4` exact (`0` leakage) in `65.99 s` (`7,760 tok/s`, `peak_uma = 83.16 GiB`, `peak_gpu = 57.09 GB`, `lazy = 0`, `SIGTERM rc = 0`). Standalone `m5_engine` certifies `512K` at `6,309 tok/s` (`+11.79%`, `-9.79 s`, decode `62.3 tok/s` `+3.22%`) and `1M` (`1,048,000` tokens, `60.28 GiB` GPU, `81 GiB` UMA) at `4,815 tok/s` (`+30.26%`, `-65.85 s`, decode `50.4 tok/s` `+6.35%`) with `0.00000` KL and `100%` bit-exact parity.
- **Decode, live concurrency, 2D matrix, Staggered C4, and thermal envelope.** The zero-flag 5-lane SMB Pre-Push Gate (`--effort low`, `boot gpu = 53.78 GB`, `peak_uma = 92.00 GiB`, `peak_temp = 85.0°C`, `lazy = 0`, `SIGTERM rc = 0`) passes `15/15` Decode gates (`code 102.88`, `prose 113.71`, `structured 159.91 tok/s`), `code` concurrency (`C1 78.85`, `C2 131.61`, `C4 210.57`, `C8 321.77 agg tok/s`), and Staggered C4 at `16.18 s` median (`16.02 / 16.18 / 16.33 s`, `max_gap <= 0.553 s`, beating `v3.22.0`'s `16.34 s`). The live server 2D matrix (`--max-batch 32 --max-ctx 1048576 --no-vision`, `799.7 ms` warmup, `168` graphs, `53.91 GB` boot GPU, `lazy = 0`, `SIGTERM rc = 0`) certifies `short(256)` steady greedy `C1..C32` (`95.3` to `600.2 tok/s`) and sampled (`T=0.7, top_p=0.95`, `84.2` to `524.9 tok/s`, `85.6%` to `88.4%` of greedy, `98.86%` screened by `AffQ4-b64`, `0.000000` KL), `8K` sampled vs greedy (`C1 96.2%`, `C4 97.6%`, `C8 94.1%`, `C32 414.6 / 440.2 tok/s` or `94.2%`), and `256K` / `512K` across `C1..C2` (`0` findings, `0` cliffs, `512K` peak UMA capped at `99.7 GiB` and trimmed back to `96.34 GiB`). Wave 20 canonical `hard-smoke` (`effort=high, 1536t, c=4`, `12/12` `100.00%`), parallel memoized BPE (`32K` `0.36 ms`, `128K` `1.48 ms`), 1-launch GPU snapshots (`0.278 ms` save, `0.218 ms` restore, `0.006 ms` CoW KV page), CPU-only `POST /tokenize`, and `--kv-disk-dir` cold-restart parity (`40.4 ms` restore) remain certified.
- **OpenCode stress gates.** `burst` (`c=8`) passes `9/9` HARD-GATE (`8/8` sessions and `unittest`, `86/86` valid tools, `0` HTTP 5xx, `0` parse errors, `0` leaks) at `16.85 tok/s` per-session decode (`+35.5%`), `58.53 tok/s` aggregate, and `8/8` Turn-2 prefix cache hits (`+38.2%` cached tokens). `256k` (`c=1`, `~216K` context) passes `1/1` session and `unittest` with `4/4` buried needles and Turn-2 arithmetic exact at `59.63 tok/s` decode (`70.55 GiB` peak UMA).

On an idle listener, `python3 tests/test_disconnect.py --port PORT` checks that closing a connection frees running and queued requests. Half-closing the write side also cancels a request.

Every live serving test must finish with `lazy_graph_captures == 0`, `0` HTTP 5xx errors, `0` tool-call JSON parse errors, and clean `SIGTERM` shutdown with exit code `0`.

## Pre-release checklist

1. `make test-cpu` passes on a clean tree.
2. `make clean && make -j$(nproc) all` finishes with `0` warnings, `0` `libcuda.so` `DT_NEEDED` entries, `0` SASS `CALL.REL` instructions, and `0` `ptxas` local-memory spills (`STACK:0 LOCAL:0`).
3. Tier 2 CUDA parity tests (`make test`, `make test-serving`, `make test-m5`, `make test-glimmer`, and vision/DSpark parity binaries) and `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, `synccheck`, and UMA-safe `racecheck`) report `0` errors, `0` leaks, and `0` shared-memory hazards.
4. `make test-vectors-qwen4`, `make test-vectors-inkling2`, `make test-vectors-m5`, and `make test-vectors-glimmer` pass `4/4` with `0.00000` diff and KL.
5. `make test-quality-hard` passes for each affected model architecture.
6. Live serving, protocol adapter, vision (`tests/test_m5_serving.py`, `tests/test_m5_vision_e2e.py`, Qwen4, and Inkling-2-Mini suites), and the fast `45 s` pre-promotion live regression gate pass with `lazy_graph_captures == 0` (plus full `opencode_stress.py` for major `vX.0.0` releases or scheduler refactors).
7. Repository hygiene checks pass: zero broken markdown links and zero host-local filesystem paths or internal URI schemes in tracked files.

### Release tagging cadence

Publish releases from `origin/main` on a strict `Major.Minor.Patch` cadence:

- **Major (`vX.0.0`).** Every new model architecture promoted to `main` (for example, `v1.0.0` Qwen4-35B-A3B, `v2.0.0` Mistral 5 Nano, `v3.0.0` Muse-Glimmer-1.5-30B).
- **Minor (`vX.Y.0`).** Every complete certified optimization wave or sprint landed on `main` in any engine (`qwen4`, `inkling2`, `m5`, `glimmer`, and future backends).
- **Patch (`vX.Y.Z`).** Standalone CLI, serving or scheduler, protocol, or bugfix releases between waves.

Every release tag must sit on `origin/main` after passing `make test-cpu` (including `make test-cli` and `tests/test_docs_hygiene.py`), `0` compiler warnings, `0` `libcuda.so` `DT_NEEDED` entries, `STACK:0 LOCAL:0`, and `0` local path leaks. Publish each release as both an annotated git tag (`git tag -a vX.Y.Z <sha>`) and a GitHub Release (`gh release create`). When multiple model threads run in parallel, each model thread reports its final `origin/main` commit SHA and certified summary to the central orchestrator instead of creating tags concurrently, so version numbers increment sequentially without tag collisions.

### Pre-tag and SparkModelBench non-regression gates

1. **Pre-Tag Non-Regression Gate (MANDATORY before cutting any `vX.Y.Z` tag):**
   - Run the model's exact **SparkModelBench-matched launch & `--effort` configuration** (e.g., `--effort low` for M5, canonical zero-flag default for Qwen4/Glimmer) against the previous tagged release baseline BEFORE pushing or tagging:
     - **Fidelity (BOS-matched):** Both Short and `32K` `ΔNLL <= +0.012` (margin below the `+0.015` `lossy` cliff) and `0` non-finite.
     - **Decode & Concurrency:** `code`, `prose`, `structured`, and `C1/C2/C4/C8` aggregate throughput must not regress beyond noise (`<= 2%`) vs the previous tagged release.
     - **Prefill & Replay:** Cold prefill (`8K..128K`) and immediate replay TTFT must not regress vs the previous tagged release.
   - If ANY metric regresses, **fix BEFORE tagging** — never cut a release tag on an unverified `--effort` mismatch or decode/concurrency regression.
2. **SparkModelBench PR Submission Gate (MANDATORY before pushing a branch or opening a PR):**
   - Never push a branch or open a PR against `Enntity/sparkmodelbench` unless ALL of the following pass:
     1. `badges.lossy is None` and `badges.incomplete is None`,
     2. `Fidelity == 20.0 / 20.0`,
     3. **Total SparkIndex strictly beats (or matches with clear raw-metric wins and zero major pillar regressions) our currently live merged Sparkles entry** for that model.
   - If the run fails any gate, **HOLD the PR locally** (do NOT push or create a PR), archive the receipts for diagnosis, and report the exact regression immediately.

## Branch split for model autoresearch

Production engine code, unified serving tests, and locked evaluation baselines live on `main`. Per-model optimization logs, full Hugging Face BF16 oracle scripts, and autoresearch ledgers live on dedicated branches:

- `autoresearch/qwen4-gb10`
- `autoresearch/inkling2-gb10`
- `autoresearch/m5-nano-gb10` (Sprint 1 to Stage 3B)
- `autoresearch/glimmer-gb10`
