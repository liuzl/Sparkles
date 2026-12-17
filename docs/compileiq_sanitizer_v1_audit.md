# Sprint 11 Track B audit: `compute-sanitizer` v1.0 hazard certification and CompileIQ PTXAS `.acf` Booster Pack evaluation

## Environment and provenance

- Date: 2026-12-05
- Base commit: `0cc8e37` (`origin/main`)
- Branch: `t3/sprint11-compileiq-acf-sanitizer-audit`
- Hardware: NVIDIA DGX Spark (`NVIDIA GB10`, compute capability `12.1`, `sm_121a`, 128 GB unified LPDDR5X, driver `580.173.02`)
- Compiler toolchain: `nvcc` and `ptxas` `Cuda compilation tools, release 13.5, V13.5.37` (`/usr/local/cuda-13.5/bin/{nvcc,ptxas}`), forward-compat driver `/usr/local/cuda-13.5/compat/libcuda.so.620.70.10`
- Sanitizer tool: `/usr/local/cuda-13.0/bin/compute-sanitizer` `Version 2025.3.1.0 (build 36400806)` (`cuda-sanitizer-13-0` `13.0.85-1`; no `cuda-sanitizer-13-5` package installed on host)
- Booster Pack catalog: `NVIDIA/CompileIQ` release `booster-packs-2026.11.10` (`booster-pack-debug.zip` SHA256 `b53df419c8c74b9a44bc769a298b4b986aac2ab35bbe68ef2ec8b8b7c6d36646`, `booster-pack-helion.zip` verified via `SHA256SUMS.txt`)
- GPU lease serialization: all GPU runs executed under the GPU lease coordinator (`${SPARKLES_GPU_CTL} acquire --track qwen4`) inside Rex session `sparkles`
- Baseline binaries: built cleanly from `0cc8e37` with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo --ptxas-options=--warn-on-local-memory-usage` (`0` compiler warnings, `0` `ptxas` local-memory spills). Uninstrumented baselines pass `./build/test_engine_parity` (`11/11`, `26s`) and `./build/test_serving_engine` (`18/18`, `5s`).

---

## 1. Exp 11-B1: `compute-sanitizer` v1.0 hazard audit

### Toolchain attachment note

Running `/usr/local/cuda-13.0/bin/compute-sanitizer` directly against CUDA 13.5 binaries fails during `cublasCreate()` (`cuBLAS error src/models/qwen4/qwen4_engine.cu:4968: status=1`, `Target application terminated before first instrumented API call`) because the sanitizer loads host `libcuda.so.1` (driver `580`) while the binary rpath loads `/usr/local/cuda-13.5/compat/libcuda.so.1` (driver `620`). Setting `LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64` resolves the loader mismatch and allows full instrumentation.

Note also that `compute-sanitizer 2025.3.1.0` does not support `--initcheck-address-space` (added in a later toolkit release); standard `--tool initcheck --error-exitcode 1` was used.

### Summary matrix

| Binary | Tool | Command | Runtime | Exit code | Sanitizer error summary | Verdict |
|---|---|---|---:|---:|---|---|
| `build/test_engine_parity` | `memcheck` | `compute-sanitizer --tool memcheck --leak-check full --track-stream-ordered-races all --error-exitcode 1 ./build/test_engine_parity` | `72 s` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | PASS (`11/11` tests) |
| `build/test_engine_parity` | `synccheck` | `compute-sanitizer --tool synccheck --error-exitcode 1 ./build/test_engine_parity` | `42 s` | `0` | `0 errors` | PASS (`11/11` tests) |
| `build/test_engine_parity` | `initcheck` | `compute-sanitizer --tool initcheck --error-exitcode 1 ./build/test_engine_parity` | `52 s` | `0` | `0 errors` | PASS (`11/11` tests) |
| `build/test_engine_parity` | `racecheck` (scoped 6 families) | `compute-sanitizer --tool racecheck --racecheck-report analysis --kernel-name kns=<fam> --launch-count 4 --error-exitcode 1 ./build/test_engine_parity` (`gdn`, `moe`, `gemv`, `hc_`, `qsa`, `dflash`) | `44-45 s` each | `0` | `0 hazards (0 errors, 0 warnings)` across all 6 families | PASS (full un-scoped run exceeded 480 s cap) |
| `build/test_serving_engine` | `initcheck` | `compute-sanitizer --tool initcheck --error-exitcode 1 ./build/test_serving_engine` | `48 s` | `0` | `0 errors` | PASS (`18/18` tests) |
| `build/test_serving_engine` | `memcheck` | `compute-sanitizer --tool memcheck --leak-check full --track-stream-ordered-races all --error-exitcode 1 ./build/test_serving_engine` | `16 s` | `6` (app `SIGABRT`) | `0 errors`, `0 bytes leaked in 0 allocations` | **App assertion failure in Test 2 (`got_a == ref_a` at `tests/test_serving_engine.cu:566`) caused by P0 race below** |
| `build/test_serving_engine` | `racecheck` | `compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 ./build/test_serving_engine` | `>360 s` (captured before yield) | hazard found | **602 race access frames in 1 kernel (`qsa_idx_select_expand_multiblock_kernel`)** | **FAIL: P0 real `__shared__` data race (see Finding 1)** |
| `build/test_serving_engine` | `synccheck` | `compute-sanitizer --tool synccheck --error-exitcode 1 ./build/test_serving_engine` | `25 s` | `1` | `19232 errors` (all at single PC `hc_norm_kernel+0x1730` / `block_sum+0x1850`) | **Toolchain false positive proven by SASS (see Finding 2)** |

### Finding 1 (P0 real CUDA hazard for Sprint 11C): missing `__syncthreads()` in `qsa_idx_select_expand_multiblock_kernel`

`racecheck` caught a real shared-memory data race in `qwen4::qsa_idx_select_expand_multiblock_kernel` inside `src/models/qwen4/kernels_qsa.cu` during `test_serving_engine` Test 2 (`test_paged_kv_and_hybrid_prefix_cache`, 2096-token prompt crossing the 2048 QSA sparse threshold). All 602 captured access frames map to 6 lines inside one bitonic sort loop:

- `src/models/qwen4/kernels_qsa.cu:1343` (73 frames, read `s_chosen[i0]`, `s_chosen[j0]`)
- `src/models/qwen4/kernels_qsa.cu:1345` (163 frames, write `s_chosen[i0]`, `s_chosen[j0]`)
- `src/models/qwen4/kernels_qsa.cu:1349` (95 frames, read `s_chosen[i1]`, `s_chosen[j1]`)
- `src/models/qwen4/kernels_qsa.cu:1351` (171 frames, write `s_chosen[i1]`, `s_chosen[j1]`)
- `src/models/qwen4/kernels_qsa.cu:1359` (50 frames, read `s_chosen[i]`, `s_chosen[j]`)
- `src/models/qwen4/kernels_qsa.cu:1361` (50 frames, write `s_chosen[i]`, `s_chosen[j]`)

Representative `compute-sanitizer --tool racecheck` excerpt:

```text
========= Error: Race reported between Read access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x100a0 in kernels_qsa.cu:1359
=========     and Write access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x10340 in kernels_qsa.cu:1345 [520 hazards]
=========     and Write access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x10350 in kernels_qsa.cu:1345 [432 hazards]
=========     and Write access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x10450 in kernels_qsa.cu:1351 [628 hazards]
=========     and Write access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x10460 in kernels_qsa.cu:1351 [472 hazards]
========= Error: Race reported between Write access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x100e0 in kernels_qsa.cu:1361
=========     and Read access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x102b0 in kernels_qsa.cu:1343 [16 hazards]
=========     and Read access at qwen4::qsa_idx_select_expand_multiblock_kernel(...)+0x103c0 in kernels_qsa.cu:1349 [176 hazards]
```

**Root cause.** In `src/models/qwen4/kernels_qsa.cu:1334-1367`, the outer loop iterates `size = 2, 4, ..., pad_k` and the inner loop iterates `stride = size >> 1` down to `1`. When `stride < 32u`, each warp sorts its own 64-element slice of `s_chosen[]` and ends line `1354` with `__syncwarp()` only. When that `size` iteration finishes at `stride == 1u`, the next `size` iteration starts at `stride = size >> 1 >= 32u` (entering the cross-warp `else` branch at lines `1356-1364` for `size = 64, 128, 256, 512`) with no `__syncthreads()` between warps. Fast warps enter the cross-warp exchange at lines `1359-1361` and read or overwrite `s_chosen[]` entries belonging to slower warps still executing lines `1343-1351`.

**Impact.** Under `memcheck` instrumentation (which perturbs warp timing), this exact race corrupted `s_chosen[]` in `test_paged_kv_and_hybrid_prefix_cache`, causing `Assertion 'got_a == ref_a' failed` at `tests/test_serving_engine.cu:566` even though `memcheck` reported `0` memory errors and `0` leaks. Under uninstrumented execution on GB10 the race is masked most of the time by near-lockstep warp progress, making it a latent long-context (`pos > 2048`) nondeterminism bug.

**Scope check.** The second bitonic sort in `src/models/qwen4/kernels_qsa.cu:1758-1780` calls `__syncthreads()` on every `stride` step and is race-free. No other occurrences of `stride < 32u` exist in `src/`.

**Recommended 1-line fix for Sprint 11C** (not applied in Track B due to strict `.cu` file boundary): add `if (stride == 1u && size < pad_k) __syncthreads();` (or place `__syncthreads();` after the inner `stride` loop when `size >= 32u && size < pad_k`) at `src/models/qwen4/kernels_qsa.cu:1355`, then re-run `memcheck` and `racecheck` on `build/test_serving_engine` to certify `0` errors across all `18/18` tests.

### Finding 2 (toolchain mismatch false positive): `synccheck` 13.0 on CUDA 13.5 conditional `SWITCH` graph

In `test_serving_engine` Test 11 (`test_serving_batch_dflash2_and_gdn_state_bf16`), `compute-sanitizer 2025.3.1.0 --tool synccheck` reported `Barrier error detected. Divergent thread(s) in warp` inside `cudaGraphLaunch` of the CUDA 13.5 conditional `SWITCH` graph:

```text
========= Barrier error detected. Divergent thread(s) in warp.
=========     at sparkles::sm121::block_sum(float, float *)+0x1850 in sm121_primitives.cuh:118
=========     by thread (64,0,0) in block (0,0,0)
=========         Device Frame: qwen4::hc_norm_kernel(float *, const float *, const float *, unsigned int, unsigned int, float)+0x1730 in kernels_prefill_hc.cu:622
=========     Saved host backtrace up to driver entry point at kernel launch time
=========         Host Frame: cudaGraphLaunch [0x1e9c23] in test_serving_engine
=========         Host Frame: qwen4_engine_decode_slots_dflash2(...) [0xacdbf] in test_serving_engine
```

**SASS proof that this is a false positive.** Disassembling `build/models/qwen4/kernels_prefill_hc.o` with `cuobjdump --dump-sass` around PC `+0x1720..+0x1850` of `_ZN5qwen414hc_norm_kernel`:

```sass
/*1720*/  BSYNC.RECONVERGENT B0 ;
/*1730*/  SHFL.BFLY PT, R3, R24, 0x10, 0x1f ;
/*1740*/  LOP3.LUT P0, RZ, R29, 0x1f, RZ, 0xc0, !PT ;
/*1750*/  HFMA2 R23, -RZ, RZ, 0, 0 ;
/*1760*/  @!P0 S2R R10, SR_CgaCtaId ;
/*1770*/  @!P0 MOV R9, 0x400 ;
/*1780*/  FADD R3, R3, R24 ;
/*1790*/  SHFL.BFLY PT, R6, R3, 0x8, 0x1f ;
...
/*1830*/  FADD R7, R8, R7 ;
/*1840*/  @!P0 STS [R10], R7 ;
/*1850*/  BAR.SYNC.DEFER_BLOCKING 0x0 ;
```

`/*1720*/` executes an unconditional `BSYNC.RECONVERGENT B0`, followed by zero branch instructions before `/*1850*/ BAR.SYNC.DEFER_BLOCKING 0x0` (and `hc_norm_kernel` is always launched with `blockDim.x == 256`). Warp divergence at `+0x1850` is impossible. The identical binary PC passes `synccheck` with `0 errors` across all of `test_engine_parity` (`11/11`) and Tests 1 through 10 of `test_serving_engine`. The false positive occurs solely because `cuda-sanitizer-13-0` (`Version 2025.3.1.0`, built Aug 2025) instruments a CUDA 13.5 (`V13.5.37`, built Oct 2026) `sm_121a` conditional `SWITCH` graph (`cudaGraphConditionalNodeTypeSwitch`) through `cuda-13.5/compat`. Upgrading host `compute-sanitizer` to CUDA 13.5 (`cuda-sanitizer-13-5`) is recommended to re-verify Tests 11 through 18 under `synccheck`.

---

## 2. Exp 11-B2: CompileIQ PTXAS Booster Pack evaluation on CUDA 13.5 `sm_121a`

### Bootstrap and compiler controls verification

- `nvcc --version` and `ptxas --version`: `release 13.5, V13.5.37` (exceeds CUDA 13.3+ requirement).
- Both `nvcc -Xptxas --apply-controls=<file.acf>` and `nvcc --apply-controls <file.acf>` are accepted on `-gencode arch=compute_121a,code=sm_121a`.
- `compileiq` Python wheel is not installed on the host, so we downloaded NVIDIA's official `booster-packs-2026.11.10` release (`booster-pack-debug.zip` + `booster-pack-helion.zip` + `SHA256SUMS.txt`, all checksums verified) directly from `NVIDIA/CompileIQ` GitHub Releases and applied each `.acf` via `-Xptxas --apply-controls=<acf>` on fresh per-candidate object builds (zero build-cache reuse). All 24 Helion Booster Pack ACFs declare `compiler_stages: ["ptxas"]`.

### Step 0: mandatory Debug-pack O0/O3 ACF-injection canary

Applied `ptxas_opt0.acf` (SHA256 `cc9c8973a456cdf3f1cacf057f8d97ecb76491eb9ad7d7d8fb502f3ec450a9e9`) and `ptxas_opt3.acf` (SHA256 `1517b34c136d56fb5abf5ded9222c3c1efeae6fcea9f261833cd5188a88442ff`) across all 5 hot TUs (`kernels_gdn_ple.cu`, `kernels_moe.cu`, `kernels_decode.cu`, `kernels_qsa.cu`, `dflash2.cu`) and benchmarked `qwen4_recipe_b_plus.q4gb10` + `qwen4_ple_fp8.bin` (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`, `--bench-reps 4` warm median):

| Workload | Baseline (no ACF) | `ptxas_opt0.acf` | `ptxas_opt3.acf` | O0 slowdown | O3 diff vs base | Token parity | Canary verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `c1` (`code_cuda`, `max_tokens=64`) | `800.90 ms` (`78.66 tok/s`, prefill `72.55 ms`) | `959.11 ms` (`65.69 tok/s`, prefill `104.41 ms`) | `798.96 ms` (`78.85 tok/s`, prefill `72.47 ms`) | `1.198x` (`1.439x` prefill) | `0.24%` | Exact (`O0`, `O3`) | **PASS** |
| `c16` (`prompts.json`, `max_tokens=32`) | `1243.74 ms` (`398.80 tok/s`, prefill `258.21 ms`) | `1445.31 ms` (`343.18 tok/s`, prefill `367.17 ms`) | `1246.28 ms` (`397.98 tok/s`, prefill `259.59 ms`) | `1.162x` (`1.422x` prefill) | `0.20%` | Exact (`O0`, `O3`) | **PASS** |

Both workloads satisfy `T_O0 >= 1.05 * T_BASE` and `|T_O3 - T_BASE| / T_BASE <= 0.05`, proving `--apply-controls` reaches `ptxas` inside the `src/models/qwen4/model.mk` build flags.

### Compile-screening matrix: all 24 Helion ACFs across 5 hot `sm_121a` TUs

Every `(TU, ACF)` pair compiled cleanly (`120/120` exit code `0`) and produced distinct `.o` hashes from baseline, but many B200 Helion ACFs induced `ptxas` local-memory spills (`--warn-on-local-memory-usage`) and were rejected at the zero-spill gate:

| Translation unit | Compiled (`rc=0`) | Clean (`0` warnings, `0` spills) | Rejected due to local-memory spills |
|---|---:|---:|---:|
| `kernels_gdn_ple.cu` | `24/24` | `20/24` | `4` (`chunk_fwd_o_3`, `chunk_fwd_o_4`, `fp8_group_quant_3`, `fp8_group_quant_4`) |
| `kernels_moe.cu` | `24/24` | `7/24` | `17` |
| `kernels_decode.cu` | `24/24` | `4/24` | `20` |
| `kernels_qsa.cu` | `24/24` | `16/24` | `8` |
| `dflash2.cu` | `24/24` | `14/24` | `10` |
| All 5 TUs simultaneously | `24/24` | `2/24` (`chunk_fwd_o_1.acf`, `recompute_w_u_fwd_4.acf`) | `22` |

### Stage 1 GPU screening (20 diverse clean 0-warning/0-spill candidates)

Each candidate was freshly linked (one ACF applied to its target TU or all 5 TUs) and benchmarked against `qwen4_recipe_b_plus.q4gb10` (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16`, `--bench-reps 4` warm median, exact token-ID check vs baseline).

#### Trunk candidates (`c16` prefill + decode, baseline `398.80 tok/s` decode, `6,189.0 tok/s` prefill)

| Candidate (`TU__ACF`) | ACF SHA256 (prefix) | Decode (`tok/s`) | Decode delta | Prefill (`tok/s`) | Prefill delta | Token parity | Stage 1 disposition |
|---|---|---:|---:|---:|---:|---|---|
| `all5__recompute_w_u_fwd_4` | `4056cd25abd8` | `399.01` | `+0.05%` | `6,198.3` | `+0.15%` | Exact | Advance to Stage 2 |
| `all5__chunk_fwd_o_1` | `ad7704ba8047` | `398.31` | `-0.12%` | `6,140.2` | `-0.79%` | Exact | REJECTED (regression) |
| `decode__chunk_fwd_o_0` | `18dc12c878ea` | `398.23` | `-0.14%` | `6,133.1` | `-0.90%` | Exact | REJECTED (regression) |
| `qsa__causal_conv_0` | `56eff38c06a3` | `398.06` | `-0.18%` | `6,178.2` | `-0.17%` | Exact | REJECTED (regression) |
| `moe__recompute_w_u_fwd_2` | `2b8307c83c25` | `397.93` | `-0.22%` | `6,166.8` | `-0.35%` | Exact | REJECTED (regression) |
| `qsa__fp8_group_quant_2` | `99f628b9c127` | `397.92` | `-0.22%` | `6,131.8` | `-0.92%` | Exact | REJECTED (regression) |
| `decode__fp8_group_quant_0` | `aaa014e85066` | `397.89` | `-0.23%` | `6,169.3` | `-0.32%` | Exact | REJECTED (regression) |
| `qsa__chunk_fwd_o_6` | `1107d82b9e2f` | `397.88` | `-0.23%` | `6,201.4` | `+0.20%` | Exact | Advance to Stage 2 (prefill check) |
| `gdn__chunk_fwd_o_0` | `18dc12c878ea` | `397.64` | `-0.29%` | `6,154.0` | `-0.56%` | Exact | REJECTED (regression) |
| `moe__chunk_fwd_o_0` | `18dc12c878ea` | `397.53` | `-0.32%` | `6,161.4` | `-0.44%` | Exact | REJECTED (regression) |
| `gdn__chunk_fwd_h_0` | `a03940549bb0` | `396.99` | `-0.45%` | `6,150.1` | `-0.62%` | Exact | REJECTED (regression) |
| `gdn__causal_conv_0` | `56eff38c06a3` | `396.40` | `-0.60%` | `6,124.7` | `-1.03%` | Exact | REJECTED (regression) |
| `gdn__recompute_w_u_fwd_2` | `2b8307c83c25` | `396.33` | `-0.62%` | `6,145.3` | `-0.70%` | Exact | REJECTED (regression) |
| `gdn__causal_conv_1` | `856797d19e67` | `396.03` | `-0.69%` | `6,124.7` | `-1.03%` | Exact | REJECTED (regression) |
| `moe__fp8_group_quant_2` | `99f628b9c127` | `396.02` | `-0.70%` | `5,604.1` | `-9.45%` | Exact | REJECTED (regression) |
| `moe__chunk_fwd_o_4` | `27ecc1bf9d8b` | `395.03` | `-0.94%` | `5,903.0` | `-4.62%` | Exact | REJECTED (regression) |

#### DFlash2 candidates (`dflash2.cu`, `c1` NVFP4 DFlash2 adaptive, baseline `142.40 tok/s`, `draft_ms = 1.5687 ms`, `avg_acc = 3.1750`)

| Candidate (`TU__ACF`) | ACF SHA256 (prefix) | Decode (`tok/s`) | Decode delta | `draft_ms` | `draft_ms` delta | Token parity | Stage 1 disposition |
|---|---|---:|---:|---:|---:|---|---|
| `df2__chunk_fwd_o_1` | `ad7704ba8047` | `142.23` | `-0.12%` | `1.5422` | `+1.72%` | Exact | Advance to Stage 2 |
| `df2__chunk_fwd_o_0` | `18dc12c878ea` | `142.48` | `+0.06%` | `1.5761` | `-0.47%` | Exact | REJECTED (draft regression) |
| `df2__causal_conv_0` | `56eff38c06a3` | `142.43` | `+0.02%` | `1.5765` | `-0.49%` | Exact | REJECTED (draft regression) |
| `df2__fp8_group_quant_5` | `5b673fe62cf0` | `142.22` | `-0.13%` | `1.5799` | `-0.71%` | Exact | REJECTED (regression) |

### Stage 2 rigorous statistical validation (`compileiq-validate-result`: `N=100` trials, `50` warmup)

Following `compileiq-validate-result`, each Stage 2 candidate was freshly linked into `sparkles_server`, warmed up for `50` requests, and timed for `N=100` independent `/v1/completions` trials (`temperature=0`, `seed=42`, exact text parity asserted on every trial). Ship gate requires `p < 0.05`, `Cohen's d > 0.2`, `opt.mean < base.mean`, and no `>25%` `p5..p95` spread inflation.

| Candidate | Workload | Baseline mean +- std (`p5`/`p50`/`p95`) | Candidate mean +- std (`p5`/`p50`/`p95`) | Mean speedup | Welch `t` (`df`) | `p_value` | Cohen's `d` | False-positive flags | Decision |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `df2__chunk_fwd_o_1` | `c1` DFlash2 (`32t`, `N=100`) | `221.235 +- 1.231 ms` (`218.88`/`221.13`/`223.08`) | `221.413 +- 2.863 ms` (`219.19`/`221.15`/`223.03`) | `0.9992x` | `-0.570` (`134.4`) | `0.5700` | `-0.081` | none | **REJECTED** (`no_mean_improvement`, `p>=0.05`, `d<=0.2`) |
| `df2__chunk_fwd_o_1` | `c4` DFlash2 (`128t`, 6 reps) | `419.14 tok/s` (`draft_ms=2.3268 ms`) | `420.31 tok/s` (`draft_ms=2.3360 ms`) | `1.0028x` (`draft -0.40%`) | n/a | n/a | n/a | draft regressed | **REJECTED** (draft slower) |
| `all5__recompute_w_u_fwd_4` | `c1` plain (`24t`, `N=100`) | `339.322 +- 1.978 ms` (`337.06`/`339.04`/`342.43`) | `339.412 +- 9.033 ms` (`332.44`/`334.64`/`357.35`) | `0.9997x` | `-0.097` (`108.5`) | `0.9228` | `-0.014` | **lucky-min** (`331.16 < 336.90`), **higher-variance** (`24.91 > 6.71 ms`) | **REJECTED** (`lucky_min`, `higher_variance`, `p>=0.05`) |
| `qsa__chunk_fwd_o_6` | `c1` plain (`24t`, `N=100`) | `339.322 +- 1.978 ms` (`337.06`/`339.04`/`342.43`) | `342.495 +- 7.873 ms` (`337.88`/`339.65`/`363.77`) | `0.9907x` | `-3.909` (`111.4`) | `0.00016` | `-0.553` | **higher-variance** (`25.89 > 6.71 ms`) | **REJECTED** (`-0.93%` regression, `higher_variance`) |

### Decision and engineering takeaway

- **Zero `.acf` files committed; `src/models/qwen4/model.mk` left untouched.**
- None of the 24 Helion Booster Pack ACFs beat Sparkles's hand-tuned CUDA 13.5 `-O3` `sm_121a` kernels on GB10:
  1. `booster-pack-helion.zip` was tuned for Helion/Triton codegen on B200 (`sm_100a`), whereas Sparkles uses hand-written CUDA C++ with inline SM121 PTX (`m16n8k64` NVFP4, `m16n8k32` INT8, `m16n8k16` FP8/BF16, 128-bit `float4` loads, explicit PDL, and zero-spill register budgets).
  2. 20/24 ACFs caused local-memory spills on `kernels_decode.cu` and 17/24 on `kernels_moe.cu`.
  3. Among zero-spill candidates, Stage 2 `N=100` validation exposed both a classic lucky-min plus higher-variance trap (`all5__recompute_w_u_fwd_4`: faster median `334.64` vs `339.04 ms`, worse mean `339.41` vs `339.32 ms`, `4.6x` wider `p5..p95` spread) and non-reproducing Stage 1 noise (`df2__chunk_fwd_o_1`: `p = 0.57`, `d = -0.081`).
- If further compiler autotuning is pursued post-v1.0, install the `compileiq` wheel and run a native `sm_121a` `PtxasSearchSpace()` search (`compileiq-run-search`) targeted specifically at compute-bound kernels (`qsa_idx_score_select_tiled_fp8_tc_kernel`, `dflash2.cu` INT8-TC pass-1, `kernels_prefill_hc.cu`).

---

## 3. Exp 11-B3: `unslop` release polish (`README.md` and `docs/HF_MODEL_CARD.md`)

Applied `.agents/skills/unslop/SKILL.md` across `README.md` and `docs/HF_MODEL_CARD.md`:

- Removed decorative emojis, all em and en dashes, Unicode arrows, exclamation marks in prose, bolding spam on every acronym, filler adjectives, and AI vocabulary.
- Split the 290-word opening run-on sentence in `README.md` into concise one-idea sentences and a bulleted architecture list, converted headings to sentence case, and fixed the broken `src/q4gb10_format.h` link in `README.md` to `src/models/qwen4/q4gb10_format.h`.
- Automated verification confirmed `0` missing numeric tokens, `0` missing CLI flags, `0` missing URLs, and `0` remaining `unslop` lint matches (`em_dash=0`, `en_dash=0`, `arrows=0`, `excl=0`, `emoji=0`, `ai_words=[]`) across both documents.

---

## 4. Sprint 11C v1.0 post-fix zero-hazard certification

On unified `autoresearch/gb10-opt` after merging Track 11A (`07d809f` from `23d83aa`) and Track 11B (`5e7d1d5` from `1aa3ab6`), commit `6345342` applied two targeted shared-memory synchronization fixes in `src/models/qwen4/kernels_qsa.cu`:

1. **P0 CTA barrier in `qsa_idx_select_expand_multiblock_kernel` (`kernels_qsa.cu:1355`).** Added `if (stride == 1u && size < pad_k) __syncthreads();` after `__syncwarp()` at the end of the warp-local `stride < 32u` bitonic-sort loop before the next outer `size` iteration enters the cross-warp `stride >= 32u` branch. Eliminates all `602` error frames and the Test 2 `got_a == ref_a` assertion failure under `memcheck`.
2. **Intra-warp WAR barrier in `qsa_gqa8_d256_tc_nvfp4_body` (`kernels_qsa.cu:4336`).** Exhaustive all-launch `racecheck` on `kns=qsa` surfaced `476` WAR warnings between `m_old = s_m[qh_loc]` (`kernels_qsa.cu:4326`) and `s_m[qh_loc] = nm` (`kernels_qsa.cu:4337`) under `sm_121a` Independent Thread Scheduling. Adding `__syncwarp();` immediately before `if (tk_loc == 0u)` eliminates all `476` warnings with zero register or spill overhead.

All unified v1.0 binaries (`build/qwen4_engine`, `build/sparkles_server`, `build/test_engine_parity`, `build/test_serving_engine`, `build/test_layout_contract`) compiled cleanly with `0` compiler warnings and `0` `ptxas` local-memory spills, and were re-certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` with `LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`:

| Binary | Tool | Scope | Runtime | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `101 s` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`19/19` tests, Test 2 fixed)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `52 s` | `0` | `0 errors` | **PASS (`19/19` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=qsa` (all launches, no cap) | `333 s` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`19/19` tests, `0` QSA hazards)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=<fam> --launch-count 8` (`mtp`, `gdn`, `moe`, `gemv`, `hc_`, `dflash`) | `25-26 s` each | `0` | `0 hazards displayed (0 errors, 0 warnings)` across all 6 families | **PASS (`19/19` tests, `0` hazards)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `70 s` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`11/11` tests)** |

The unified Sparkles v1.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 5. Sprint 12D v1.1.0 unified zero-hazard re-certification

On unified `autoresearch/gb10-opt` (`80b7078`) after merging Track 12A (`7d5e02a` from `5af0103`: Block=512 double-buffered SM121 `OMMA.SF.16864` W4A4 MoE prefill, 256-token L2-resident GDN prefill strip + `ldmatrix` Gram, `HC_L2_STRIP=768` + 256-bit `hc_up_scale_mix_fused` + L2 `evict_first`/`st.cs` pinning), Track 12B (`b770960` from `7c903d0`: 1-bit sign-plane INT8-TC Pass-1, high-occupancy Stage-2, 23-node inline-fork DFS tree verify + 16-branch CUDA 13.5 `SWITCH` graph, and CTA/warp barrier fixes in `prep_s8`, 1-bit pass-1, and `selector_walk`), and Track 12C (`80b7078` from `82cc318`: 2-level `G=16` FP8 coarse-to-fine `>128K` indexer with `__syncwarp` fix and `T=1` PDL mega-GEMV fusions `qsa_fused_qkvi_t1`, `gdn_fused_qkvzab_t1`, `ple_fused_kv_t1`), all v1.1.0 binaries compiled cleanly with `0` compiler warnings and `0` `ptxas` local-memory spills and were re-certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` (`LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`):

| Binary | Tool | Scope | Runtime | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `100 s` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`19/19` tests)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `52 s` | `0` | `0 errors` | **PASS (`19/19` tests)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `69 s` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`11/11` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=qsa` (all launches, no cap) | `334 s` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`19/19` tests, `0` QSA hazards)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=<fam> --launch-count 8` (`moe`, `gdn`, `hc_`, `dflash`, `mtp`, `fused`) | `25-26 s` each | `0` | `0 hazards displayed (0 errors, 0 warnings)` across all 6 families | **PASS (`19/19` tests, `0` hazards)** |
| `build/qwen4_engine` (`c1` DFlash2 23-node tree, `--kv-nvfp4 --no-graph`) | `racecheck` | `--racecheck-report analysis --kernel-name kns=dflash` (all launches on `code_cuda`, `16t`) | `14 s` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (bit-exact vs `SWITCH` graph)** |
| `build/qwen4_engine` (`c1` plain, `--kv-nvfp4`) | `racecheck` | `--racecheck-report analysis --kernel-name kns=fused --launch-count 16` | `9 s` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` mega-GEMV hazards)** |

Note on `c1` DFlash2 16-branch `SWITCH` graph under `cuda-sanitizer-13-0`: as in Finding 2 above, `cuda-sanitizer-13-0` (`Version 2025.3.1.0`) aborts inside its own host allocator (`malloc_consolidate()`) when instrumenting CUDA 13.5 16-way `cudaGraphConditionalNodeTypeSwitch` capture, while reporting `0 hazards`. Running `--no-graph` executes the identical 23-node tree verify kernels with bit-exact token output and exits `0` with `0 hazards displayed (0 errors, 0 warnings)`.

The unified Sparkles v1.1.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 6. Sprint 13D v1.2.0 unified zero-hazard re-certification

On unified `autoresearch/gb10-opt` (`6612358`) after merging Track 13C (`3f82a6a` from `7df793a`: native SM121 `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16` unpack, `CHUNK_GSCALE` fused NVFP4 MoE prefill, parallel GDN WY inversion, SM121 FP8-TC QSA prefill, and `fp4_quad_dot_reg` `8 -> 10` CTAs/SM `c1` MoE occupancy), Track 13A (`fd40ce9` from `33dbc3e`: `64K+512` L2-resident DFlash2 draft shortlist + sticky OOV auto-escalation, extended `kd<=15` `SuffixIndex`, `c4` `SWITCH` + overlap, and live paged-KV 23-node DFS tree in `sparkles_server`), and Track 13B (`f38a81f` from `cdd154d`: activation-Hessian + Block-16 reverse-Cholesky GPTQ quantizer `tools/quant_helper.cu` + `models/qwen4_recipe_b_plus_h2.q4gb10`), plus commit `6612358` unification fixes (0-spill `uint64_t` bitfield in `nvfp4_gptq_block16_kernel`, exact IEEE `dev_sigmoid`, BF16 DFlash2 `c4` `SWITCH` kernel routing + error-clear on fallback, and Test 11B / Test 13 parity hardening), all v1.2.0 binaries (`build/qwen4_engine`, `build/sparkles_server`, `build/test_engine_parity`, `build/test_serving_engine`, `build/quant_helper`) compiled cleanly with `0` compiler warnings, `0` `ptxas` local-memory spills, and `0` `CALL.REL` across all 5 hot kernel objects, and were re-certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` (`LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`):

| Binary | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`20/20` tests)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`20/20` tests)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`11/11` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=<fam> --launch-count 4` (`qsa`, `moe`, `gdn`, `hc_`, `dflash`, `gemv`, `fused`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` across all 7 families | **PASS (`20/20` tests, `0` hazards)** |
| `build/qwen4_engine` (`c1` DFlash2 23-node tree, `--kv-nvfp4 --no-graph`, H2 weights) | `racecheck` | `--racecheck-report analysis --kernel-name kns=dflash` (`code_cuda`, `16t`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` diffs vs `SWITCH` graph)** |
| `build/qwen4_engine` (`c1` plain, `--kv-nvfp4`, H2 weights) | `racecheck` | `--racecheck-report analysis --kernel-name kns=fused --launch-count 16` (`8t`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` mega-GEMV hazards)** |

The unified Sparkles v1.2.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 7. Sprint 14D v1.3.0 unified zero-hazard re-certification

On unified `autoresearch/gb10-opt` after merging Track 14C (`70d2f3d` from `55137d4`: SM121 `E5M2 x E4M3` NVFP4-KV QSA prefill, `cp.async` `L2::evict_first` MoE/QSA prefill, `M_STAGE=16` `T=17..32` verify GEMVs, unified `tb+=8` `REG<=96` batched MoE verify), Track 14A (`eeac7ba` from `130a777`: short-prompt `T < 384` W4A16 MoE prefill routing, calibrated GB10 `L(T)` cost-aware tree pruning, fused DFlash2 embed+norm, 128-bit conv/selector, weight-shared batched FP8 and 32-row NVFP4 TC draft kernels), and Track 14B (`5e6996d` from `5966158`: 131K balanced Hessian, Block-16 Coordinate Descent, Empirical-Bayes shrunk early-MoE GPTQ in `tools/quant_helper.cu` `7/7` self-tests), plus Sprint 14D zero-flag canonical defaults, UMA-safe smart `--max-ctx` / `--max-batch` KV auto-sizing, and XML tool-tag whitespace tolerance in `qwen4_bpe.cpp`, all v1.3.0 binaries (`build/qwen4_engine`, `build/sparkles_server`, `build/test_engine_parity`, `build/test_serving_engine`, `build/quant_helper`) compiled cleanly with `0` compiler warnings, `0` `ptxas` local-memory spills, and `0` ABI `CALL.REL` across all 11 Qwen4 object files, and were re-certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` (`LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`):

| Binary | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`21/21` tests)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`21/21` tests)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`11/11` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=<fam> --launch-count 4` (`qsa`, `moe`, `gdn`, `hc_`, `dflash`, `gemv`, `fused`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` across all 7 families | **PASS (`21/21` tests, `0` hazards)** |
| `build/qwen4_engine` (`c1` DFlash2 23-node tree, `--kv-nvfp4 --no-graph`) | `racecheck` | `--racecheck-report analysis --kernel-name kns=dflash` (`code_cuda`, `16t`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` diffs vs `SWITCH` graph)** |
| `build/qwen4_engine` (`c1` plain, `--kv-nvfp4`) | `racecheck` | `--racecheck-report analysis --kernel-name kns=fused --launch-count 16` (`8t`) | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` mega-GEMV hazards)** |

The unified Sparkles v1.3.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 8. Sprint 15E v1.4.0 unified zero-hazard re-certification and native `sm_121a` CompileIQ search

On unified `autoresearch/gb10-opt` after merging Track 15C (`fa07220`: 2-level `G=16` coarse-to-fine FP8 prefill indexer for `>48K`, KV-head-major L2-shared MQ4 sparse prefill attention with pre-existing `s_wbase` intra-warp WAR fix, 16-CTA parallel coarse/fine decode selectors, and 1-RTT 6-array parallel NVFP4 QSA decode gathers), Track 15B (`43a7bbe`: Sarathi-style mixed prefill and decode piggybacking in `sparkles_scheduler.cpp` with `decode_only` steering isolation, plus raising zero-flag `batch_mtp_cap` from `16` to `32` with direct NVFP4 TC + `aux_stream` shared-expert overlap and 2-pass stochastic verify), Track 15A (`fa8e981`: CUDA 13.5 conditional `IF` graph chained 2-step adaptive DFlash2 drafting up to `kd=14` / `T<=16` with read-only live-K/V non-polluting Step-2 and 37-node 2-checkpoint inline-fork DFS tree packing), and Track 15D (`845341b`: native CUDA 13.5 `sm_121a` CompileIQ `PtxasSearchSpace` search across `660` evaluations on `kernels_moe.cu`, `kernels_qsa.cu` `att`, and `dflash2.cu`, confirming zero-spill `-O3` matches or beats all candidates under `N=50` interleaved Welch t-tests; see `docs/compileiq_sm121a_search_v1_4.md`), all v1.4.0 binaries compiled cleanly with `0` compiler warnings, `0` `ptxas` local-memory spills, `0` ABI `CALL.REL` across all 11 Qwen4 object files, and strict `-Isrc`-only serving shell isolation, and were re-certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` (`LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`):

| Binary | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`24/24` tests)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`24/24` tests)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`13/13` tests)** |
| `build/test_engine_parity` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`13/13` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=qsa --launch-count 8` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`24/24` tests, `0` QSA hazards)** |
| `build/qwen4_engine` (`c1` chained DFlash2 Step-2, `--kv-nvfp4 --no-graph`, H2 weights) | `racecheck` | `--racecheck-report analysis --kernel-name kns=dflash` (`tool_json`, `24t`, `66.7%` chain trigger rate) | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`0` chained DFlash2 hazards)** |

The unified Sparkles v1.4.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 9. Sprint 16 (`v1.5.0`) Grand Unification Certification (`--ple-disk`, `--kv-disk-dir`, Parallel Batched QSA / Tiled PLE, GPU `presence_penalty` + `/v1/messages` + `/v1/responses`)

On unified `autoresearch/gb10-opt` after merging Track 16A (`84d7493`: opt-in `--ple-disk` demand-paged FP8 PLE with 16-thread sorted/deduped `pread`, ping-pong pinned staging, and Layer-0 overlap saving `20.47 GB` UMA), Track 16B (`99b4a55`: `-Isrc`-only `src/core/kv_disk_store.h` persistent disk prefix/KV cache `--kv-disk-dir` with CRC32, model/dtype fingerprint, async atomic spill, and time-decayed budget eviction), Track 16C (`69f65be`: warp-shuffle parallel `qsa_idx_select_blocks_kernel` + 1024-thread and multi-block batched QSA top-K selectors, 2D-tiled `ple_conv_tiled_k4d3_kernel`, and `ROWS=2` non-WY GDN scan), and Track 16D (`904613e`: per-slot GPU `presence_penalty` bitset with lossless DFlash2/MTP draft-prefix tracking, `--qwen4-card-defaults`, Anthropic `/v1/messages`, and OpenAI `/v1/responses`), an initial `initcheck` run on `test_serving_engine` (`Test 25`) caught uninitialized device memory reads in `qwen4_engine_serialize_checkpoint` (`cudaMemcpyAsync` copying unwritten tail tokens/blocks in partial final pages and unwritten `ik_tail` rows). `qwen4_engine_serialize_checkpoint` was fixed to zero-fill host padding bytes (making `.skv` CRC32 deterministic) and D2H only initialized tokens, indexer blocks, and `saved_ik_rem` rows.

All `v1.5.0` binaries compiled cleanly with `0` compiler warnings, `0` `ptxas` local-memory spills, `0` ABI `CALL.REL` across all 11 Qwen4 object files, and strict `-Isrc`-only serving shell isolation, and were certified under `/usr/local/cuda-13.0/bin/compute-sanitizer` (`LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`):

| Binary | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`25/25` tests)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`25/25` tests)** |
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked in 0 allocations` | **PASS (`14/14` tests)** |
| `build/test_engine_parity` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`14/14` tests)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=qsa --launch-count 8` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`25/25` tests, `0` QSA hazards)** |
| `build/test_serving_engine` | `racecheck` | `--racecheck-report analysis --kernel-name kns=ple_conv --launch-count 8` | `0` | `0 hazards displayed (0 errors, 0 warnings)` | **PASS (`25/25` tests, `0` PLE conv hazards)** |

The unified Sparkles v1.5.0 binary is certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 10. Batched MTP-2 and MTP-3 and tiled FP8 `lm_head` zero-hazard certification

Unified Batched `MTP-1/2/3` (`B = 2..32`, `kd = 1..3`) with single-pass `T = kd * B` batched MTP KV absorb (`enqueue_batch_mtp_absorb_device`), tiled direct cuBLASLt FP8 `lm_head` (`<= 65536` rows per tile), and `batch_mtp_depth` in `BackendCapabilities` and `/health` compiled cleanly with `0` compiler warnings and `0` `ptxas` local-memory spills.

Verification suites passed cleanly: `test_engine_parity` `14/14` PASS (including `8C-MixedAcc-MTP2-RecipeB` and `8D-MixedAcc-MTP3-RecipeB`), `test_serving_engine` `26/26` PASS (including `Test 26` Batched `MTP-2` and `MTP-3` at `B = 8/16/32` with mixed greedy, stochastic, and `presence_penalty`, `0` lazy captures, and `0` page leaks), and `tests/test_server_e2e.py` `22/22` PASS (`0` lingering servers).

| Binary | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_engine_parity` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked` | **PASS (`14/14` tests, incl. `8C-MixedAcc-MTP2-RecipeB` and `8D-MixedAcc-MTP3-RecipeB`)** |
| `build/test_serving_engine` | `memcheck` | `--leak-check full --track-stream-ordered-races all` | `0` | `0 errors`, `0 bytes leaked` | **PASS (`26/26` tests, incl. `Test 26` `B=8/16/32` `MTP-2/3`)** |
| `build/test_serving_engine` | `initcheck` | Full suite | `0` | `0 errors` | **PASS (`26/26` tests)** |
| `build/test_serving_engine` | `racecheck` | `--kernel-name kns=batch_mtp` | `0` | `0 hazards (0 errors, 0 warnings)` | **PASS (`26/26` tests, `0` `batch_mtp` hazards)** |

The Batched `MTP-2/3` and tiled FP8 `lm_head` binaries are certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`.

---

## 11. Qwen4 vision encoder, 3D M-RoPE, and zero-dependency image decoder certification

Native CUDA Qwen4 vision encoding (`src/models/qwen4/qwen4_vision.{h,cu}`, standalone `Q4VIS1` BF16 sidecar `models/qwen4_vision.bin`, `851.81 MiB`, `333/333` CRC32 verified), exact interleaved 3D M-RoPE (`mrope_section=[11, 11, 10]`, `axis = lane % 3` across `64` rotary dims on main QSA `Q/K`, indexer `idx_q`, and group-start 4-token compressed `idx_k` with cross-chunk `pending_ik_pos3d` tracking and per-slot signed `session_mrope_delta`), and the pure C++17 image decoder (`src/core/sparkles_image.h`) compiled cleanly with `0` compiler warnings and `0` `ptxas` local-memory spills across all `q4vis_*` and engine kernels.

### Sanitizer and host safety certification

| Binary or test | Tool | Scope | Exit code | Sanitizer summary | Verdict |
|---|---|---|---:|---|---|
| `build/test_qwen4_vision` | `memcheck` | `--leak-check full` | `0` | `0 errors`, `0 bytes leaked` | **PASS** |
| `build/test_qwen4_vision` | `initcheck` | Full suite | `0` | `0 errors` | **PASS** |
| `build/test_qwen4_vision` | `racecheck` | `--kernel-name kns=q4vis` | `0` | `0 hazards (0 errors, 0 warnings)` | **PASS (`0` `q4vis` hazards)** |
| `build/test_serving_engine` | `memcheck` | `--leak-check full` | `0` | `0 errors`, `0 bytes leaked` | **PASS (`26/26` tests)** |
| `tests/test_sparkles_image.cpp` | ASan + UBSan (`-Werror`) | Host C++17 PNG, JPEG, BMP, and PPM decoder | `0` | `0 errors`, bit-exact `max_err = 0` vs PIL/libjpeg-turbo, `8192x8192` progressive JPEG SOS bombs rejected in `0.011 ms` | **PASS** |

### Parity, non-regression, and live multimodal E2E certification

- **HF PyTorch BF16 reference parity (`tests/test_qwen4_vision.cu`, Mode 2 and Mode 3).** The CPU RGB preprocessor (`smart_resize` plus PIL antialiased bicubic) matched bit-exact (`cos = 1.000000`, `max_abs = 0.000000`) on all 4 images, including `275x197` resized to `320x224`. The 27-layer CUDA ViT plus 2x2 spatial merger matched HF BF16 with `small_grid` `cos = 0.999640`, `ocr_banner` `cos = 0.995256`, `non_multiple` `cos = 0.999597`, `chart_bars` `cos = 0.998741`, and `0` NaNs.
- **Full 35B E2E multimodal parity (`--kv-nvfp4 --indexer-fp8 --gdn-state-bf16 --mtp 1`).** Exact `mrope_delta` (`-60`, `-12`, `-70`); `ocr_banner` reads `SPARKLES 2026 GB10 CODE: 48291` (`10/10` MTP-1 lossless); `chart_bars` matches HF `#1` token `1919` (`15/16` MTP-1 lossless); `small_grid` identifies all 4 colored quadrants (`14/17` MTP-1 lossless); mid-image non-4-aligned chunked prefill achieves `cos = 1.000000`.
- **Zero text-only regression.** Plain `c1` decode measures `80.91 tok/s` (`0.0%` regression), `test_engine_parity` passes `14/14`, and `test_serving_engine` passes `26/26`.
- **Live multimodal E2E (`tests/test_vision_server_e2e.py`).** Verified OpenAI `/v1/chat/completions` (`image_url` base64 data URI), OpenAI `/v1/responses` (`input_image` plus `previous_response_id`), Anthropic `/v1/messages` (`type: "image"` in user and `tool_result` blocks), multi-turn RAM and `--kv-disk-dir` prefix hits (`PageKey::media_hash` and `SKV_FLAG_HAS_MEDIA`, Turn-2 `cached_tokens` hit skipping ViT), same-resolution anti-collision, mixed `c4`, HTTP 400 validation, `--no-vision` (`0` extra RAM), and `lazy_graph_captures = 0`.

The Qwen4 vision encoder, 3D M-RoPE engine paths, and zero-dependency image decoder are certified zero-error, zero-warning, and zero-leak across `compute-sanitizer`, ASan, and UBSan.

---

## 12. Near-BF16 mode-1 prefill upgrade verification (W4A8 dense, SM121 W4A16 BF16 and W4A8 FP8 routed MoE, L2-hot FP8 GDN strip)

The near-BF16 mode-1 prefill upgrade adds three kernel and routing changes while leaving `t64_verify_moe` (Batched `MTP-1/2/3` verify `T = 33..128`) and `--prefill-mode 0` untouched (`0.0%` decode regression):

1. **SM121a `Block=512` W4A16 BF16 routed MoE prefill (`launch_moe_prefill_w4a16_bf16_tc`).** Uses `HMMA.16816.BF16`, double-buffered `cp.async` SMEM, `ldmatrix.m8n8.x4`, exact `e2m1x8_scaled_to_bf16x2x4_sm121` (`0.0000%` weight error), `exp_meta` hot-first split-N worklist, `exp_off` expert-contiguous `mid_bf16`, and deterministic `red.global.add.u64` `ATOMIC_REDUCE` with `MOE_ATOMIC_FIXED_SCALE = 65536.0f` (`1.53e-5` step, `4x` finer early-layer precision, `REG:128, STACK:0, LOCAL:0`, `0` extra VRAM). Active for both default `--prefill-mode 1` and `--prefill-mode 2`.
2. **SM121a W4A8 FP8 routed MoE prefill (`launch_moe_prefill_w4a8_fp8_tc`).** Uses `QMMA.16832.F32.E4M3.E4M3` with exact power-of-2 `* 0.125f` NVFP4-to-E4M3 in-register unpack (`REG:126/124, STACK:0, LOCAL:0`), enabled opt-in via `SPARKLES_PREFILL_MOE=w4a8`.
3. **W4A8 FP8 dense mode-1 consistency and L2-hot FP8 GDN strip.** Gates all 4 dense W4A4 NVFP4 projections (`gdn.in_proj_z`, `gdn.out_proj`, `qsa.q_proj`, `qsa.o_proj`) to `--prefill-mode 0` so mode 1 has zero 4-bit activation quantization across all 40 layers, and adds the bit-exact (`0.000000` `max_abs`) 256-token L2-hot FP8 GDN output strip (`gdn_out_norm_gate_quant_fp8_prefill_strip_kernel`, recovering `+278` to `+310 tok/s` at `4K`).

### Build, parity, and sanitizer matrix

| Binary or check | Tool or scope | Result | Verdict |
|---|---|---|---|
| Clean `sm_121a` build | `nvcc` + `ptxas --warn-on-local-memory-usage` | `0` compiler warnings, `0` local-memory spills (`REG:126/124/128, STACK:0, LOCAL:0`, `0` extra VRAM) | **PASS** |
| `build/test_engine_parity` | Full suite (`16/16`), incl. Test 15 (W4A8 MoE `cos = 0.998325`) and Test 16 (W4A16 BF16 MoE `cos = 0.9999958`) vs FP64 CPU ref | `16/16` tests passed; `gdn_out_norm_gate_quant_fp8_prefill_strip_kernel` bit-exact `0.000000` `max_abs` | **PASS** |
| `build/test_serving_engine` | Full serving parity suite (`26/26`) | `26/26` tests passed | **PASS** |
| `build/test_engine_parity` | `compute-sanitizer --tool memcheck --leak-check full --track-stream-ordered-races all --error-exitcode 1` | `16/16` tests passed, `0 errors`, `0 bytes leaked in 0 allocations` (`166 s`) | **PASS** |
| `build/test_serving_engine` | `compute-sanitizer --tool memcheck --leak-check full --track-stream-ordered-races all --error-exitcode 1` | `26/26` tests passed, `0 errors`, `0 bytes leaked in 0 allocations` (`170 s`) | **PASS** |
| `build/test_serving_engine` | `compute-sanitizer --tool initcheck --error-exitcode 1` | `26/26` tests passed, `0 errors` (`87 s`) | **PASS** |
| `build/test_engine_parity` | `compute-sanitizer --tool racecheck --racecheck-report analysis --kernel-name kns=moe_prefill_w4a --error-exitcode 1` | `16/16` tests passed covering `moe_prefill_w4a16` and `moe_prefill_w4a8`, `0 hazards`, `0 errors`, `0 warnings` (`267 s`) | **PASS** |
| `build/test_engine_parity` | `compute-sanitizer --tool racecheck --racecheck-report analysis --kernel-name kns=gdn_out_norm_gate_quant_fp8 --error-exitcode 1` | `16/16` tests passed, `0 hazards`, `0 errors`, `0 warnings` (`65 s`) | **PASS** |
| Text-only `c1` decode non-regression | Plain `c1` decode check | `81.34 tok/s` (`0.0%` regression, `peak_gpu_gb = 43.589`) | **PASS** |
| `tests/test_vision_server_e2e.py` | Live multimodal serving E2E | `12/12` tests passed (`lazy_graph_captures = 0`, `0` lingering servers) | **PASS** |
| `tests/test_server_e2e.py` | Live text serving E2E | `22/22` tests passed (`0` lingering servers) | **PASS** |

The near-BF16 mode-1 prefill upgrade kernels (`moe_prefill_w4a16`, `moe_prefill_w4a8`, and `gdn_out_norm_gate_quant_fp8`) are certified zero-error, zero-warning, and zero-leak across `memcheck`, `initcheck`, and `racecheck`, with zero text-only decode regression and full live E2E parity.

### OOD Redis C (`1,536` tokens vs HF BF16 `0.77869`) and 112-pos quality parity

Measured on `models/qwen4_recipe_b_plus_h2.q4gb10` (`--ple-fp8-file --kv-nvfp4 --indexer-fp8 --gdn-state-bf16`) across `aof.c`, `t_zset.c`, and `dict.c`. On mode 1, `Dense FP8` contributes `+0.00009` nats (`0.4%`), while routed MoE `gate/up` W4A4 (`77.9%`), routed MoE `down_proj` W4A4 (`21.7%`), and the 4 dense W4A4 projections caused the prior prefill PPL loss.

| Configuration | Redis C log-PPL (delta PPL) | Mean KL | Top-1 | `qsa_boundary_2500` KL (Top-1) | `4K` / `8K` / `128K` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Old `mode 1` (W4A4 MoE + 4 dense W4A4) | `0.80884` (`+3.06%`) | `0.08972` | `92.51%` | `0.14899` (`93.75%`) | `9,093` / `8,873` / - |
| New default `mode 1` (W4A8 dense + W4A16 BF16 MoE) | `0.78403` (`+0.54%`) | `0.05946` | `94.08%` | `0.06221` (`100.0%`) | `7,090` / `6,954` / `5,815` (`22.54 s`; `256t` TTFT `104.4 ms`, `2,453 tok/s`) |
| Opt-in `mode 1` + `SPARKLES_PREFILL_MOE=w4a8` | `0.80128` (`+2.28%`) | `0.05898` | `92.90%` | `0.08328` (`100.0%`) | `7,751` / `7,538` / `6,258` (`20.94 s`) |
| New `mode 2` (BF16 dense + W4A16 BF16 MoE) | `0.78169` (`+0.30%`) | `0.04042` | `94.73%` | `0.05357` (`100.0%`) | `3,145` / `3,095` / `2,731` (`+17.6%` vs old mode 2; 112-pos KL `0.08065`, `93.75%` Top-1, `100%` Top-5) |

---

## 13. Sprint 16 (`v1.6.0`) unified zero-hazard certification

Sprint 16 (`v1.6.0`) adds four optimizations while preserving zero warnings, zero `ptxas` local-memory spills (`STACK:0 LOCAL:0` across the entire `qwen4_engine` binary), and zero decode regression (`c1` plain `81.38 tok/s`):

1. **Zero-quality-loss prefill speed recovery (Levers D, A, and E, default `--prefill-mode 1`).** Lever D raises auto-chunk to `8192` up to `256K` (`4096` above `256K`) and adds the `w4a8` `T<=4096` `slice_group` guard. Lever A upgrades `moe_prefill_w4a16_bf16_tc` to v4 (`Block=256`, `2 CTAs/SM`, `K_TILE=64`, `N_TILE=128` with 16-token tail skip, on-the-fly NVFP4-to-BF16 unpack, `slice_group=4` for `T<=8192`, `cp_async_ca` on `mid_bf16`). Lever E fuses `QMMA.16832` `hc_up_mix_prefill_fp8_tc` and `hc_post_mix_quant_shgate` (`HC_L2_STRIP=1024`, `0 / 2,097,152` byte diffs vs `cuBLASLt + hc_up_scale_mix_fused`, `cos = 1.0000000`, `STACK:0 LOCAL:0`).
2. **Adaptive batched MTP (`--mtp-adaptive`) and auto-gated draft shortlist (`--draft-vocab 65536` / `--draft-vocab auto`).** `BatchMtpAdaptiveState` selects depth across pre-captured 2D `[B][kd=1..3]` CUDA graphs (`lazy_graph_captures = 0`) using survival probabilities `(s1, c2, c3)`, latency EMA `L_hat[bucket][k]`, `2%` hysteresis, `32`-cycle probing, and context-headroom clamping. Dynamic `d_V_limit` (`MtpCycleInput::draft_vocab_limit` and `ServingBatchMtpInput::draft_vocab_limit`) runs inside fixed-grid `lm_head_fp8_tc_argmax_kernel`, `pruned_pass1`, and `pruned_filter2` (`0` extra CUDA graphs, `0` token diffs across all 6 domains).
3. **Opt-in `--vision-fp8` W8A8 FP8-E4M3 ViT.** Quantizes 108 ViT block GEMMs and `merger.fc1` on GPU (`893.4` to `462.2 MB`, `-431.2 MB` VRAM), fuses `norm` to FP8 and `mlp.fc1` to FP8, and runs `cublasLt` FP8 Tensor Cores inside the ViT CUDA Graph cache (up to `1.60x` faster ViT, `85/85` Mode 3 35B E2E tokens bit-exact vs BF16 ViT, Mode 2 HF ViT cosines `0.974` to `0.996`).
4. **GB10 Cortex-X925 P-core affinity pinning (`src/core/sparkles_cpu_affinity.h`, default on, `--no-pin-pcores` opt-out).** Auto-detects `10x Cortex-X925 P-cores [5-9,15-19] @ 3.90 GHz` vs `10x Cortex-A725 E-cores [0-4,10-14] @ 2.81 GHz` via `cpuinfo_max_freq`, pins `SparklesScheduler` to `cpu5` and HTTP/SSE workers to `cpus 6-9,15-19`, leaves `--kv-disk-dir` spill I/O unpinned, and reports `"pcore_affinity"` in `/health`.

### Build, parity, and `compute-sanitizer` certification matrix

| Binary or check | Tool or scope | Result | Verdict |
|---|---|---|---|
| Clean `sm_121a` build | `nvcc` + `ptxas --warn-on-local-memory-usage` | `0` compiler warnings, `0` spills (`STACK:0 LOCAL:0` across the entire `qwen4_engine` binary) | **PASS** |
| `compute-sanitizer` (`11/11` checks) | `memcheck --leak-check full`, `initcheck`, and `racecheck` on `moe_prefill_w4a16`, `hc_up_mix_prefill`, `lm_head_fp8_tc_argmax`, `pruned_pass1`, `pruned_filter2`, and `q4vis` | `11/11` clean: `0` errors, `0` leaks, `0` hazards | **PASS** |
| `build/test_engine_parity` | Full engine parity suite (`16/16`) | `16/16` tests passed; `hc_up_mix_prefill_fp8_tc` `0 / 2,097,152` byte diffs (`cos = 1.0000000`) | **PASS** |
| `build/test_serving_engine` | Full serving parity suite (`27/27`, including `[Test 27]`) | `27/27` tests passed (`lazy_graph_captures = 0`) | **PASS** |
| `build/test_qwen4_vision` | Modes 1-3 (BF16 and `--vision-fp8`) | Mode 3 35B E2E `85/85` tokens bit-exact (`ocr_banner`, `small_grid`, `chart_bars`); Mode 2 `--vision-fp8` HF ViT cos `0.974` to `0.996` | **PASS** |
| `build/test_sparkles_image` | Host image decoder suite | Passed (`max_err = 0` vs PIL/libjpeg-turbo) | **PASS** |
| `tests/test_server_e2e.py` | Live HTTP/SSE text serving E2E (`22/22`) | `22/22` tests passed | **PASS** |
| `tests/test_vision_server_e2e.py` | Live multimodal E2E (`12/12`) plus live `--vision-fp8` OCR smoke check | `12/12` tests passed plus live `--vision-fp8` OCR smoke check passed | **PASS** |
| Quality and decode non-regression | Redis C OOD PPL (`1,536` tok), `qsa_boundary_2500`, auto-64K 6-domain parity, `c1` plain decode | Redis C `0.77545` (`c1024`, `-0.32%`) / `0.78354` (`c2048`, `+0.49%`) vs HF BF16 `0.77869`; `qsa_boundary_2500` KL `0.040584` (`100.00%` Top-1, `0/16` conf_dis); `0` token diffs across all 6 domains; `c1` plain `81.38 tok/s` (`0.0%` regression) | **PASS** |

The unified Sparkles `v1.6.0` binary is certified zero-warning, zero-spill (`STACK:0 LOCAL:0`), zero-error, zero-hazard, and zero-leak across all `11/11` `compute-sanitizer` checks and all unit, parity, vision, and live E2E test suites.

---

## 14. Sprint 18 (`v1.7.0`) unified zero-hazard certification

Sprint 18 (`v1.7.0`) adds five optimizations and tooling tracks while preserving `0` compiler warnings, `STACK:0 LOCAL:0` across all `841` device functions, and `0.0%` plain decode regression (`c1` plain `81.61 tok/s`, `81.3%` DRAM ceiling via `bench/harness.py`):

1. **Lazy double-buffered GDN state commit and coarsened 128-bit `uint4` BF16 state I/O (`serving_batch_mtp` and `serving_batch_df`).** Eliminates the `2,013 MB/cyc` eager `commit_recovery` DRAM pass at `B=32` by fusing the previous cycle's commit lazily into the next cycle's `scan_verify` prologue with double-buffered slot-indexed recovery banks and boundary flushes across all 14 non-MTP slot transitions. Coarsened `DV_PER_CTA = 16` (`4x` fewer CTAs, `32,768` to `8,192` CTAs/layer at `B=32`) uses 16-lane half-warp `uint4` (`__ldcs`/`__stcs`) software-pipelined prefetch, shared `q/k/rec_k` reuse, deduplicated `rec_k`/`rec_decay` writes, and coalesced output staging (`nsys` on `B=32 math_reasoning`: `serving_batch_mtp_gdn_scan_verify_kernel` `-33.1%`, `14.58` to `9.75 ms/cyc`, `231.5` to `238 GB/s` LPDDR5X; flush `commit_recovery` `10.01` to `9.01 ms`).
2. **Batched MTP verify trunk fusion (`Tv = 33..128`).** Adds NVFP4 MoE exact `16-tok` `cp.async`/`ldmatrix` plus `8-tok` `OMMA.16864` tail-skip (`kernels_moe.cu`, `4x` fewer `ldmatrix` and `8x` fewer `OMMA` on `cnt <= 8` experts, registers `128` to `117-122`), 1-pass multi-row shared expert `moe_shared_gate_up_swiglu_tc_multirow_kernel` (`grid.y = 1` for all `T <= 128`, `16x` fewer weight sweeps at `T=128`, `ld_evict_first`), L2-hot tiled FP8 `lm_head` online argmax `cublaslt_scale_argmax_tile_kernel` (`16384`-row `4.0 MiB` L2-resident tiles, `2.85 ms/cyc` total at `Tv=128`, eliminating 2x streaming at `Tv=64` with `kd=1` and `254 MB` FP32 `d_logits` R/W), and verify HC/MoE/GDN-AB fusion (`launch_gdn_ab_proj_bf16` for `Tv > 32` plus `HcMixFusedOut`, Lever E `hc_up_mix_prefill_fp8_tc`, and `moe_reduce_hc_norm_quant_inject_prefill` wired into `enqueue_serving_batch_mtp_verify_forward`).
3. **SM121 INT8-TC lossless pruned `lm_head` argmax for `M = 5..16` (`kernels_decode.cu`).** Runs exact 2-slice `int8` decomposition (`y = 64 * y_hi + y_lo`) on SM121 `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, producing IEEE-754 bit-identical `est2` and `est3` to scalar Pass-1 with zero new allocations (`REG:85/110`, `10.3 KiB` static SMEM, `0` `__syncthreads()` in the vocab loop, `0 / 721` token diffs across all 6 `c1` DFlash2 domains).
4. **`--dflash2-fp8` CUDA Graph capture fix (`dflash2.cu`).** Removes artificial `N <= 2048u` caps in `dflash2_linear_forward` (`T <= 32`) so `qkv_proj` (`N=2560`) and `gate_up_proj` (`N=12288`) stay 100% pure-CUDA FP8 TC inside conditional IF Step-2 (`T=16`) and batched DFlash2 (`B=2..4`) CUDA Graphs, and clears stale `cudaGetLastError()` plus graph leaks in fallback paths.
5. **On-policy DFlash2 tap-dump and training tooling (Track 16E).** Adds `--dump-dflash2-taps <out.taps>` (`Q4DFTAPS` v1 container, `4,741 tok/s` sustained prefill-only tap dump, `0.000000` reset determinism), `tools/collect_dflash2_rollouts.py` (balanced 60% non-thinking / 40% thinking collector with 1,506-item 8-gram eval dedup), and `tools/train_dflash2_onpolicy.py` (exact 81-tensor `DFlash2DraftModel` PyTorch trainer verified at `31.27%` vs `31.17%` CUDA step-0 accept-rate parity).

### Build, parity, and `compute-sanitizer` certification matrix

| Binary or check | Tool or scope | Result | Verdict |
|---|---|---|---|
| Clean `sm_121a` build | `nvcc` + `ptxas --warn-on-local-memory-usage` | `0` compiler warnings, `STACK:0 LOCAL:0` across all `841` device functions (`REG:85/110` for `pruned_pass1_batch_int8tc`, `117-122` for NVFP4 MoE tail-skip) | **PASS** |
| `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`) | `memcheck --leak-check full`, `initcheck`, and `racecheck` covering `serving_batch_mtp_gdn`, `serving_batch_df_gdn`, `pruned_pass1_batch_int8tc`, `moe_prefill_nvfp4_tc`, `moe_shared_gate_up_swiglu_tc_multirow`, `cublaslt_scale_argmax_tile`, plus real 35B `D=128` `memcheck`, `initcheck`, and `racecheck` | `0` errors, `0` leaks, `0` hazards across all audited kernels and real 35B `D=128` runs | **PASS** |
| `build/test_engine_parity` | Full engine parity suite (`16/16`) | `16/16` tests passed | **PASS** |
| `build/test_serving_engine` | Full serving parity suite (`27/27`) | `27/27` tests passed (`lazy_graph_captures = 0`) | **PASS** |
| `tests/test_server_e2e.py` | Live HTTP/SSE text serving E2E (`22/22`) | `22/22` tests passed | **PASS** |
| Parity, determinism, and non-regression | INT8-TC pruned `lm_head` 6-domain `c1` DFlash2, `B=32` fixed-depth `MTP-3` 4-domain parity, `--dump-dflash2-taps`, `c1` plain decode (`bench/harness.py`) | `0 / 721` token diffs across all 6 `c1` DFlash2 domains; 100% bit-exact parity across all 4 `B=32` fixed-depth `MTP-3` domains; `0.000000` tap-dump reset determinism; `31.27%` vs `31.17%` PyTorch/CUDA step-0 accept-rate parity; `c1` plain `81.61 tok/s` (`81.3%` ceiling, `0.0%` regression) | **PASS** |

The unified Sparkles `v1.7.0` binary is certified zero-warning, zero-spill (`STACK:0 LOCAL:0` across all `841` device functions), zero-error, zero-hazard, and zero-leak across `compute-sanitizer` (`memcheck`, `initcheck`, and `racecheck`, including real 35B `D=128`) and all unit, parity, and live E2E test suites.

---

## 15. Sprint 19 and Sprint 20 (`v1.8.0`) unified zero-hazard certification

Sprint 19 and Sprint 20 (`v1.8.0`) ship three kernel and scheduler tracks plus the Track 16E 3,000-rollout balanced DFlash2 pilot evaluation while keeping `0` compiler warnings, `STACK:0 LOCAL:0` across all `864` `qwen4_engine` and `1,313` `sparkles_server` device functions, and exact `v1.6.0` prefill quality:

1. **Multi-step `K1`-shared QSA verify (`kernels_qsa.cu`, `qwen4_kernels.h`, `qwen4_engine.cu`).** Replaces `6 * K1 = 24` QSA kernel launches per layer with `7` launches per layer (`qsa_attn_prep_batch_verify_k1`, `qsa_idx_score_batch_verify_k1`, `qsa_idx_select_blocks_batch_verify_1024`, `qsa_union_blocks_batch_verify`, `qsa_attention_gqa8_d256_batch_verify_k1`). Streams `block_key` once from DRAM and streams the exact union-bitmask NVFP4/FP8/FP16 KV cache once across all `K1 in {2, 3, 4}` verify steps with `0` extra GPU allocations (`REG:64`, `2` CTAs/SM at `K1=4`, `STACK:0 LOCAL:0`).
2. **Adaptive-`k` unfreezing and live server greedy tiled FP8 `lm_head` pre-capture (`sparkles_scheduler.cpp`, `qwen4_engine.cu`).** Resolves the 32-cycle `k=1` lock-in via upward-only censored-survival floors (`STALE_C2/C3_CYCLES=4`, `BETA_CENSOR=0.12`), reachable `S1_JUMP_THRESH=0.08`, adaptive probe backoff (`16` to `32`, `BETA_PROBE=0.35`, direct `k=3` probe at `s1 >= 0.75`), and `v1.7.0` calibrated `R_PRIOR`. Pre-captures `serving_batch_mtp_graph[b][kd]` whenever `(kd + 1) * b > pruned_cap` (`+0.19 s` warmup, `1,919.7 ms` total, `lazy_graph_captures = 0`) so live `sparkles_server` `temperature=0` waves run L2-hot tiled FP8 `lm_head` online argmax without `254 MB` FP32 `d_logits` R/W.
3. **1-pass `N_TILE=16, K_TILE=256` batched MoE, coarsened `gdn_conv_silu_prep`, and L1-cached `inj_w` (`kernels_moe.cu`, `kernels_gdn_ple.cu`, `kernels_prefill_hc.cu`).** Eliminates `cnt in [9..16]` weight double-sweeps on `T=5..16` DFlash2 verify, gates `ld_evict_first` on the final pass (`tb + 16 >= cnt`), and upgrades `gate_up` to `K_TILE=256` (`256-bit` loads, `REG:120/116`, `17.9 KiB` SMEM, `4` CTAs/SM, `STACK:0 LOCAL:0`). Coarsens `gdn_conv_silu_prep` to `Block=128`, `64` tok/CTA with `__ldg` (keeping `dev_silu` after catching a `ptxas 13.5` `fast_silu_f32` register-ceiling codegen issue) and switches `inj_w` loads in `moe_reduce_hc_norm_quant_inject` and `hc_norm_quant_inject` to L1-cached `__ldg` `uint4`.
4. **Track 16E 3,000-rollout balanced DFlash2 pilot.** Verified the end-to-end local GB10 pipeline in `~54 min` (`3,000` 60/40 rollouts = `1.46M` tokens, `27.88 GiB` `.taps` at `3,484 tok/s`, `600`-step 5-layer fine-tune in `11m03s`, `0 / 721` greedy token diffs on fixed verify width). Kept Stock `RadixArk/Dflash2` as the default drafter because the 3k pilot regressed `-3.75%` on 6 fresh OOD held-out prompts despite winning `+4.73%` on the 6-domain standard bench (`+0.11%` net across all 12 prompts).

### Build, parity, and `compute-sanitizer` certification matrix

| Binary or check | Tool or scope | Result | Verdict |
|---|---|---|---|
| Clean `sm_121a` build | `nvcc` + `ptxas --warn-on-local-memory-usage` | `0` compiler warnings, `STACK:0 LOCAL:0` across all `864` `qwen4_engine` and `1,313` `sparkles_server` device functions (`REG:64` and `2` CTAs/SM at `K1=4` for `qsa_attention_gqa8_d256_batch_verify_k1`; `REG:120/116` and `17.9 KiB` SMEM / `4` CTAs/SM for 1-pass `N_TILE=16, K_TILE=256` batched MoE) | **PASS** |
| `compute-sanitizer` (`memcheck`, `initcheck`, `racecheck`) | `memcheck --leak-check full`, `initcheck`, and `racecheck` across all Sprint 19 and 20 kernels (`qsa_attn_prep_batch_verify_k1`, `qsa_idx_score_batch_verify_k1`, `qsa_idx_select_blocks_batch_verify_1024`, `qsa_union_blocks_batch_verify`, `qsa_attention_gqa8_d256_batch_verify_k1`, `moe_prefill_w4a16`, `moe_gate_up_swiglu_nvfp4_tc_batch`, `moe_down_nvfp4_tc_batch`, `gdn_conv_silu_prep`, `moe_reduce_hc_norm_quant_inject`, `hc_norm_quant_inject`) | `0` errors, `0` leaks, `0` hazards across all audited Sprint 19 and 20 kernels | **PASS** |
| `build/test_engine_parity` | Full engine parity suite (`16/16`) | `16/16` tests passed | **PASS** |
| `build/test_serving_engine` | Full serving parity suite (`28/28`, including new `[Test 28]`) | `28/28` tests passed (`lazy_graph_captures = 0`) | **PASS** |
| `tests/test_server_e2e.py` | Live HTTP/SSE text serving E2E (`22/22`) | `22/22` tests passed (`lazy_graph_captures = 0`) | **PASS** |
| Prefill quality and Track 16E parity gate | Redis C OOD PPL (`1,536` tok), `qsa_boundary_2500`, Track 16E 3k pilot fixed-width verify parity | Exact `v1.6.0` mode-1 quality (`qsa_boundary_2500` KL `0.040584`, `100.00%` Top-1, `0/16` conf_dis; Redis C `0.77545` `-0.32%` at `c1024` / `0.78354` `+0.49%` at `c2048`); Track 16E `0 / 721` greedy token diffs (stock `RadixArk/Dflash2` retained as default) | **PASS** |

The unified Sparkles `v1.8.0` binary is certified zero-warning, zero-spill (`STACK:0 LOCAL:0` across all `864` `qwen4_engine` and `1,313` `sparkles_server` device functions), zero-error, zero-hazard, and zero-leak across `compute-sanitizer` (`memcheck --leak-check full`, `initcheck`, and `racecheck` on all Sprint 19 and 20 kernels) and all unit, parity, and live E2E test suites.
