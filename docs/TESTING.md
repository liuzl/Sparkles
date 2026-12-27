# Sparkles testing and pre-release QA guide

Sparkles validates changes across five tiers before merge or release. Start at Tier 1 on CPU, then run the GPU tiers covering the backends and files you changed.

## Tier 1: Model-free CPU unit tests

Run the CPU gate after every edit. It requires no GPU and no model weights.

```bash
make test-cpu
```

`make test-cpu` builds and runs nine checks:

- `build/test_sparkles_image`: RFC 4648 base64, data URI, PNG, baseline and progressive JPEG, BMP, and PPM decoding with zip-bomb and SOS-bomb limits.
- `build/test_m5_host`: `15/15` checks covering Mistral 5 Nano and Flash hybrid pattern parsing, sharded safetensors reader, Tekken V15 tokenizer, parallel memoized BPE (`BpeThreadPool`, open-addressing rank table, L2 piece cache), chat template, V15 protocol hardening (`!in_think_` gating on `id_tool_calls`, strict JSON object validation with UTF-8 plain-content fallback, empty and reasoning-only turn normalization with prefix-cache isolation, collision-free `call_<seed>_<index>` IDs), CPU Pixtral image preprocessing, `.svec` Wide Residual parity, and FP64 math invariants (built when `ENABLE_M5=1`).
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
# Sprint 29–38 standalone Qwen4 unit & sanitizer targets (tests/test_s29*.cu, tests/test_s30*.cu, tests/test_moe_int3_down.cu, tests/test_s31*.cu, tests/test_pack_moe_int3_down.py, tests/test_pack_dense_rht_nvfp4.py, tests/test_dense_rht_nvfp4.cu, tests/test_s32*.cu, tests/test_s33*.cu, tests/test_s34*.cu, tests/test_s35*.cu, tests/test_s36*.cu, tests/test_s37*.cu, tests/test_s38*.cu):
#   test_s29b_prefill_unit, test_s29c_unit, test_s30a_dispatch, test_s30b_hc_fusion, test_s30c_moe_down, test_s30d_fp8_tc,
#   test_pack_moe_int3_down.py, test_moe_int3_down, test_s31b_prefill_leap, test_s31c_decode_opt,
#   test_pack_dense_rht_nvfp4.py, test_dense_rht_nvfp4, test_s32b_prefill_opt, test_s32c_df2_opt,
#   test_s33a_prefill_opt, test_s33b_gdn_qsa_opt, test_s33c_decode_df2_opt, test_s33d_dspark24,
#   test_s34a_dflash2_code_lazy, test_s34b_qsa_gdn_opt, test_s34c_prefill_leap, test_s34d_decode_trunk_opt,
#   test_s35a_prefill_leap, test_s35b_dflash2_code_leap, test_s35c_c8_gdn_qsa_opt, test_s35d_trunk_bw_opt,
#   test_s36a_moe_trellis, test_s36b_code_spec_leap, test_s36c_prefill_8k_leap, test_s36d_gdn_qsa_prefill,
#   test_s37a_prefill_15k, test_s37b_qsa_mq4_gdn_prefill, test_s37c_dspark24_overlap, test_s37d_trellis_prefill_pilot,
#   test_s38a_moe_trellis_fp8_prefill, test_s38b_hc_prefill_overhaul, test_s38c_dense_rht_pareto, test_s38d_qsa_gdn_prefill
./build/test_qwen4_vision        # Qwen4 BF16 and --vision-fp8 ViT parity and VisionEmbedCache
./build/test_dspark_parity       # Inkling-2-Mini DSpark parity
./build/test_inkling2_vision     # Inkling-2-Mini BF16 and --vision-fp8 ViT parity
make test-m5                     # build/test_m5_host (15/15) + tests/test_m5_reference.py FP64 oracle + build/test_m5_parity (Wave 21A certified: --wave21a-only B=1 K=16/32 Q2 verify graphs & strided GDP rollback rem_r in {0..3} bit-exact lazy=0, SPARKLES_M5_SUFFIX_BIGJUMP=1, SPARKLES_M5_SUFFIX_BIGJUMP_MAX_K=32, SPARKLES_M5_NVFP4_PROTECT_MASK=0, SPARKLES_M5_PREFILL_MXFP8_MASK=3, SPARKLES_M5_SDSA_VERIFY_GROUPED=1 56/56 parity, SPARKLES_M5_FUSED_LN_MXFP8=1 27/27 0-ULP parity, SPARKLES_M5_PREFILL_1TERM=2, SPARKLES_M5_PREFILL_1TERM_MIN_T=1024, SPARKLES_M5_L43_TAIL_SKIP=1, SPARKLES_M5_SPARSE_FC2=1, SPARKLES_M5_PDL=1)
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

1. Run `racecheck` on synthetic `< 2 GiB` unit tests (`./build/test_engine_parity`, `./build/test_serving_engine`, `./build/test_dspark_parity`, `./build/test_s29b_prefill_unit`, `./build/test_s29c_unit`, `./build/test_s30a_dispatch`, `./build/test_s30b_hc_fusion`, `./build/test_s30c_moe_down`, `./build/test_s30d_fp8_tc`, `./build/test_moe_int3_down`, `./build/test_s31b_prefill_leap`, `./build/test_s31c_decode_opt`, `./build/test_dense_rht_nvfp4`, `./build/test_s32b_prefill_opt`, `./build/test_s32c_df2_opt`, `./build/test_s33a_prefill_opt`, `./build/test_s33b_gdn_qsa_opt`, `./build/test_s33c_decode_df2_opt`, `./build/test_s33d_dspark24`, `./build/test_s34a_dflash2_code_lazy`, `./build/test_s34b_qsa_gdn_opt`, `./build/test_s34c_prefill_leap`, `./build/test_s34d_decode_trunk_opt`, `./build/test_s35a_prefill_leap`, `./build/test_s35b_dflash2_code_leap`, `./build/test_s35c_c8_gdn_qsa_opt`, `./build/test_s35d_trunk_bw_opt`, `./build/test_s36a_moe_trellis`, `./build/test_s36b_code_spec_leap`, `./build/test_s36c_prefill_8k_leap`, `./build/test_s36d_gdn_qsa_prefill`, `./build/test_s37a_prefill_15k`, `./build/test_s37b_qsa_mq4_gdn_prefill`, `./build/test_s37c_dspark24_overlap`, `./build/test_s37d_trellis_prefill_pilot`, `./build/test_s38a_moe_trellis_fp8_prefill`, `./build/test_s38b_hc_prefill_overhaul`, `./build/test_s38c_dense_rht_pareto`, `./build/test_s38d_qsa_gdn_prefill`, `./build/test_m5_parity --wave21a-only`, or `./build/test_m5_parity` on a synthetic checkpoint from `tests/test_m5_reference.py`).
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
- `make test-vectors-m5` checks `build/m5_engine` (`--no-vision` zero-flag R5 MSE-NVFP4 + dual-resident prefill MXFP8 + Wave 21A big-jump default `M5_VEC_FLAGS`) against refreshed `tests/test-vectors/m5/local-golden.vec.json` (`4/4` PASS, `0.00000` KLMax with both `SPARKLES_M5_SUFFIX_BIGJUMP=1` and `0`, and `20A+20B ON`/`OFF`). Exact SparkModelBench `fidelity.py` (BOS enabled) measures `1.45710` (`+0.00840` vs SparkChonk 0.3.0 Strict `1.44870`, `0.000000` drift, `<= +0.010`, `lossy: null`, `20.0/20.0` Fidelity) on short and `0.65245` (`+0.00685` vs `0.64560`, `<= +0.008`) on `32K` (opt-in `--dense-mode fp8` reference floor: `1.45518` short / `0.64818` `32K`). Recapture when intentionally changing numerics with `python3 tests/test_logprob_vectors.py --capture --arch m5 --model models/Mistral-5-Nano --extra-args "--no-vision" --out tests/test-vectors/m5/local-golden.vec.json`.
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

At Wave 21A (`d25a4b0` on `origin/main`), exact SparkModelBench `fidelity.py` (BOS enabled) holds at `+0.00840` on short (`1.45710`, `22,711` tokens, `0.000000` drift, `<= +0.010`, `lossy: null`, `20.0/20.0` Fidelity) and `+0.00685` on `32K` (`0.65245`, `29,673` tokens, `<= +0.008`) against SparkChonk 0.3.0 Strict (`1.44870` and `0.64560`). Wave 20 canonical zero-flag `hard-smoke` (`12` items, `effort=high, max_tokens=1536, c=4`, `12/12` `100.00%`, `lazy_graph_captures = 0`) and Wave 14C full `hard-32` (`32` items, `c=4`, locked in [`bench/baselines/m5_nano_hard_36.json`](../bench/baselines/m5_nano_hard_36.json), `32/32` `100.00%`) remain retained. For full paired comparisons against locked baselines in `bench/baselines/`, run `tools/eval_suite.py` with `--compare-baseline` and `--rex`.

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

Qwen4-35B-A3B Sprint 29–37 certification and permanent 5-lane SMB Pre-Push Gate (exact production server flags, zero custom `SPARKLES_*` env overrides):

- **Unit, parity, and sanitizer gates.** `test_qwen4_bpe` PASS, `test_m5_host` (`15/15`), `test_engine_parity` (`16/16`), `test_serving_engine` (`33/33`), `test_lm_head_q2` PASS (`512/512` bit-exact), `64/64` cross-mode `MOETRL1` greedy parity, and standalone Sprint 29–37 unit/sanitizer suites (`test_s29b_prefill_unit`, `test_s29c_unit`, `test_s30a_dispatch`, `test_s30b_hc_fusion`, `test_s30c_moe_down`, `test_s30d_fp8_tc`, `tests/test_pack_moe_int3_down.py`, `test_moe_int3_down`, `test_s31b_prefill_leap`, `test_s31c_decode_opt`, `tests/test_pack_dense_rht_nvfp4.py`, `test_dense_rht_nvfp4`, `test_s32b_prefill_opt`, `test_s32c_df2_opt`, `test_s33a_prefill_opt`, `test_s33b_gdn_qsa_opt`, `test_s33c_decode_df2_opt`, `test_s33d_dspark24`, `test_s34a_dflash2_code_lazy`, `test_s34b_qsa_gdn_opt`, `test_s34c_prefill_leap`, `test_s34d_decode_trunk_opt`, `test_s35a_prefill_leap`, `test_s35b_dflash2_code_leap`, `test_s35c_c8_gdn_qsa_opt`, `test_s35d_trunk_bw_opt`, `test_s36a_moe_trellis`, `test_s36b_code_spec_leap`, `test_s36c_prefill_8k_leap`, `test_s36d_gdn_qsa_prefill`, `test_s37a_prefill_15k`, `test_s37b_qsa_mq4_gdn_prefill`, `test_s37c_dspark24_overlap`, `test_s37d_trellis_prefill_pilot`) certify Sprint 37 zero-sync CUDA 13.5 Conditional `SWITCH` verify graph + 1-round-ahead async overlap for `Q4-DSpark-24` + fused 5-layer commit (`23 -> 4` launches), fused + CUDA-Graphed batched `B=2..4` `DFlash2` commit, double-buffered HC NQI v2 (`3` barriers/tok), 3-stage bit-exact MoE `gate_up_1term_3s` (`S35A_MOE_OPT=2`) + fast `E<=256` bitonic build+scatter, fused FP8 Shared-GU TC & fused BF16 Router TC, fused GDN epilogue L2 discard (`-1,206` CUDA graph nodes `12,849 -> 11,643`), QSA gate `LDG.128` overlap + zero-SMEM P-transpose, `LMHeadQ2` `T>8` CTA-skip, and cliff-free `--prefill-chunk 8192` ladder alongside all Sprint 29–36 wins with `0` warnings, `0` `libcuda.so`, `100% STACK:0 LOCAL:0`, `CALL.REL == 0`, `0` PDL in `dflash2`/`dspark16`, `memcheck` `0` errors, and UMA-safe `racecheck` `0` hazards (unit tests + lean 35B `B=1` & `B=2`).
- **5-lane SMB Pre-Push Gate (Sprint 37, exact production server flags, zero custom `SPARKLES_*` env overrides, vs `v3.14.0` `ff34115`).** Every Qwen4 promotion must pass all five lanes on one clean build before pushing: (1) Decode (`15/15` gates, `0` caps/loops — **NEW RECORD GM `268.39 tok/s`** vs `267.53`: `code 253.52`, `prose 148.81`, **`structured 512.45`** NEW RECORD vs `505.37`); (2) Concurrency (**NEW RECORDS `C1 181.28`** / `197.88` str & **`C2 276.79`**, `C4 405.44` / `112.64` str `+29.81` vs same-day `375.63`, `C8 492.36` / `65.69` str); (3) Staggered C4 (`3/3`, gap `0.60 s` — **`12.32 s`** `[12.22, 12.79, 12.32]`, `-0.32 s` vs `v3.14.0` `12.64 s`, `-0.72 s` same-day vs `13.04 s`); (4) Cold Prefill (`--prefill-chunk 4096`: `8K 11,016` / `17 ms` replay `+104`, `32K 11,268` / `21 ms` `+264` / iso `11,296` @ `-4.4 W` / `-3 C`, `64K 11,188` / `29 ms`, `128K 11,089` / `42 ms`, `256K 10,869` / `70 ms`; `-1,206` CUDA graph nodes `12,849 -> 11,643`; plus opt-in cliff-free `--prefill-chunk 8192`: `8K 11,252`, `32K 11,745`, `64K 11,690`, `128K 11,581`, `256K 11,323`, `32K NLL 0.618267`, `85 C`, `90.63 GiB`, `lazy = 0`); and (5) Fidelity (`20.0/20`, `lossy: null`, `0` non-finite — `Short 1.326873` bit-exact, `32K 0.617997`, `Overall 0.926207`), with clean host safety (`boot 18.75 s`, GPU alloc `59.92 -> 62.99 GB`, `dec+conc+c4+fid mean 58.28 W`, `85 C` peak, `89.69 GiB` peak UMA, `lazy_graph_captures = 0`, `SIGTERM rc = 0`, `0` stray procs).

Inkling-2-Mini live suites:

```bash
make test-inkling2 INKLING2_MODEL=models/Inkling-2-Mini
make test-vision ARCH=inkling2 INKLING2_MODEL=models/Inkling-2-Mini
```

Mistral 5 Nano live suites:

```bash
# 11/11 live serving certification: /health, [THINK] separation, SSE, prefix cache, batched MTP, Mistral V15 tools, transactional EOS cache hit, ignore_eos=true (52.87 GiB boot / 53.34 GiB end GPU, lazy=0)
python3 tests/test_m5_serving.py --server build/sparkles_server --model models/Mistral-5-Nano

# Multi-slot 4x128K simultaneous uncached retrieval (512,022t in 71.83 s, 7,128.4 agg tok/s, 4/4 exact, 0 leakage, 56.25 GiB GPU, 80.37 GiB UMA, lazy=0, SIGTERM rc=0)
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

Mistral 5 Nano Wave 21A certification summary (`d25a4b0` on `origin/main`, `Sprint 1 to Wave 21A`):

- **Build, unit tests, sanitizer, and determinism.** Clean rebuild passes with `0` compiler warnings, `STACK:0 LOCAL:0`, `CALL.REL == 0`, and `0` `-lcuda` (`libcuda.so` `DT_NEEDED`) entries. Self-contained synthetic parity `./build/test_m5_parity --wave21a-only` certifies pre-warmed `B=1, K=16/32` Q2 verify graphs and strided GDP rollback across `rem_r in {0..3}` (`100%` bit-exact, `lazy_graph_captures = 0`). `4/4` `compute-sanitizer` tools (`memcheck --leak-check full`, `racecheck`, `initcheck`, and `synccheck`) on `./build/test_m5_parity --wave21a-only` report `0` errors, `0` shared-memory hazards, and `0 B` leaked. `test_m5_host` passes `15/15`, `test_serving_engine` passes `33/33`, `tests/test_m5_serving.py` passes `11/11` (`52.87 GiB` boot / `53.34 GiB` end GPU, `lazy_graph_captures = 0`), Track 20A grouped FP8 DSA verify parity passes `56/56` (`100%` identical Top-K, `0.00000` KL), and Track 20B fused LN+MXFP8 `idx_q_proj` parity passes `27/27` (`0`-ULP, `cos = 1.0000000`). Canonical golden logprob vectors (`tests/test_logprob_vectors.py --verify --arch m5`) pass `4/4` (`0.00000` KLMax with both `SPARKLES_M5_SUFFIX_BIGJUMP=1` and `0`, and `20A+20B ON`/`OFF`). Exact SparkModelBench `fidelity.py` (BOS enabled, canonical zero-flag default vs SparkChonk 0.3.0 Strict `1.44870` short / `0.64560` `32K`) certifies `1.45710` (`+0.00840`, `22,711t`, `0.000000` drift, `lossy: null`, `20.0/20.0` Fidelity) on short and `0.65245` (`+0.00685`, `29,673t`, `<= +0.008`) on `32K` (opt-in `--dense-mode fp8` floor `1.45518` / `0.64818`). CLI `512t` big-jump A/B (`52.66` vs `52.64 GiB` GPU, `+20 MiB`) matches `512/512` bit-exact on verbatim code edit (`201.54` vs `165.44 tok/s`, `+21.8%`, `2.98x` AR; `bj16 = 4` `60/60` `100.0%`, `bj32 = 17` `465/527` `88.2%`) and structured JSON (`175.25` vs `151.17 tok/s`, `+15.9%`, `2.59x` AR), with zero overhead on free-form prose (`77.40` vs `77.06 tok/s`, `+0.4%`), free-form code (`75.95` vs `75.91 tok/s`, `+0.1%`), and stochastic `T=0.6` (`69.45` vs `69.81 tok/s`), and bit-exact opt-in `--dense-mode fp8` big-jump vs AR. `Q2` greedy (`ar_code_512`) matches `512/512` bit-exact (`68.06` vs `58.72 tok/s`, `+15.9%`), `AffQ4` `T=0.6` matches `128/128` bit-exact (`64.95` vs `58.59 tok/s`, `+10.9%`), and Pixtral Vision E2E remains certified in both BF16 (`54.94 GiB` total) and `--vision-fp8` (`53.44 GiB` total, `-1.505 GiB`).
- **Prefill, long-context needles, and gated exact-direct replay (`32K`, `4x128K`, `256K`, and `1M`, `lazy_graph_captures == 0`).** Live multi-slot `4x128K` simultaneous uncached unique-needle retrieval (`tests/test_m5_concurrent_128k.py`) completes `512,022t` in `71.83 s` (`7,128.4 agg tok/s`) with `4/4` exact passkeys, `0` leakage, `56.25 GiB` peak GPU, `80.37 GiB` peak UMA, `lazy_graph_captures = 0`, and `SIGTERM rc = 0`, while sparse long-context `B=1, K in {16, 32}` big-jumps chunk the grouped FP8 DSA verify scorer at `K=8`. Wave 20.1 CLI prefill (`--prefill-chunk 4096`) at `7,660.3 tok/s` (`4K`), `8,097.7 tok/s` (`32K`), `7,153.3 tok/s` (`128K`), and `200.49 tok/s` (`128K` MTP-7 verify, bit-exact), live raw `32K` (`33,251t`) cold prefill (`4.16 s`, `7,990.4 tok/s`) and exact `N-1` replay (`4.65 ms` median, `4.25 ms` min, `cached = 33,250`), and Wave 14C full `1M` (`1,048,576t`, `3,079.8 tok/s` cold, `2.87 GiB` `VmRSS`, `3/3` needles) remain certified.
- **Decode, live concurrency, `hard-smoke`, and serving subsystems (`53.04 GiB` boot / `54.06 GiB` end GPU).** Live runs finish with `0` HTTP 5xx, `lazy_graph_captures == 0`, and `SIGTERM rc = 0`. Exact `sparkmodelbench-v1` `--effort low` decode (`--max-batch 8`, `15/15` gates PASS) delivers `96.18 tok/s` on `code` (`+0.51%` vs Wave 20.1 `95.69`), `102.61 tok/s` on `prose` (`+5.87%` vs `96.92`), and `149.17 tok/s` on `structured` (`+0.45%` vs `148.50`), lifting geometric mean to `113.76 tok/s` (`+2.25%` / `+2.50 tok/s` vs `111.26`). Exact `sparkmodelbench-v1` `--effort low` concurrency (3 rounds, `output=256`) measures `C1` `82.51`, `C2` `128.53`, `C4` `202.89`, and `C8` `295.19 tok/s` (`+0.82%` vs `292.79`, peak `297.8`). Wave 20 canonical `hard-smoke` (`effort=high, 1536t, c=4`, `12/12` `100.00%`), parallel memoized BPE (`32K` `0.36 ms`, `128K` `1.48 ms`), 1-launch GPU snapshots (`0.278 ms` save, `0.218 ms` restore, `0.006 ms` CoW KV page), Wave 19 `64t` warm `c32` (`960.1 agg tok/s`), Staggered C4 SRPT (`worst_gap = 0.185 s`, `163.26 agg tok/s`), CPU-only `POST /tokenize`, and `--kv-disk-dir` cold-restart parity (`40.4 ms` restore) remain certified.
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
- `autoresearch/m5-nano-gb10` (Sprint 1 to Wave 21A)
- `autoresearch/glimmer-gb10`
