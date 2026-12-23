# Quality and certification gates

Sparkles validates model backends across five tiers grounded in [../../../../docs/TESTING.md](../../../../docs/TESTING.md). Every sprint unification pass and every promotion to `main` must pass the relevant gates in order.

## 1. Build hygiene and SASS resource audit

Compile every target cleanly with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage`:

```bash
make clean && nice -n 19 ionice -c 3 make -j6 all build/test_engine_parity build/test_serving_engine
```

Required build invariants:

- Zero compiler warnings across `nvcc` and `g++`.
- Zero `ptxas` local-memory spills and zero stack frames across all hot kernels. Verify with `cuobjdump`:

```bash
cuobjdump --dump-resource-usage build/<slug>_engine | grep -E "Function|REG:|STACK:|LOCAL:"
cuobjdump --dump-sass build/<slug>_engine | grep -c "CALL\.REL" || true
```

Every hot kernel must report `STACK:0` and `LOCAL:0`, and `CALL.REL` count must be `0`.

## 2. NVIDIA Compute Sanitizer (zero errors)

Run all four sanitizer tools on every touched CUDA binary before sprint closeout or release. When invoking CUDA 13.0 `compute-sanitizer` against CUDA 13.5 binaries on DGX Spark GB10, set `LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64`.

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/test_<slug>_parity
compute-sanitizer --tool initcheck --error-exitcode 1 ./build/test_<slug>_parity
compute-sanitizer --tool synccheck --error-exitcode 1 ./build/test_<slug>_parity
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 ./build/test_<slug>_parity
```

### UMA-safe `racecheck` rule on 119.6 GiB GB10

Never run unfiltered `compute-sanitizer --tool racecheck` on full resident multi-10B weights on GB10 (`119.6 GiB` UMA). Resident weights of `40+ GiB` plus `75+ GiB` of `racecheck` shared-memory shadow tracking tables exceed total unified RAM and trigger the Linux OOM killer.

Keep peak UMA below `80 GiB` with two bounded modes:

1. **Synthetic unit tests (`< 2 GiB` UMA).** Run full unfiltered `racecheck` on small-weight binaries: `build/test_engine_parity`, `build/test_serving_engine`, and `build/test_<slug>_parity`.
2. **Real model weights.** To cover a specific new or modified kernel in `build/<slug>_engine`, filter with `--kernel-name kns=<kernel_substr>`. Pair the filter with short context and decode lengths (`--max-ctx 2048`, `--prefill-chunk 512`, and `--max-tokens` from `1` to `8`, plus disk offload flags such as `--ple-disk` when supported) so peak UMA stays below `80 GiB`:

```bash
compute-sanitizer --tool racecheck --racecheck-report analysis --error-exitcode 1 \
  --kernel-name kns=<kernel_substr> \
  ./build/<slug>_engine --model <canonical_model_path> \
  --max-ctx 2048 --prefill-chunk 512 --max-tokens 8 --token-ids 1,2,3,4
```

For Qwen4-35B-A3B on GB10, also pass `--ple-fp8-file models/qwen4_ple_fp8.bin --ple-disk --kv-nvfp4 --indexer-fp8 --gdn-state-bf16` as shown in [../../../../docs/TESTING.md](../../../../docs/TESTING.md).

Release acceptance requires `0` errors, `0` leaked bytes, and `0` shared-memory race hazards. Because `compute-sanitizer` and `nsys` slow kernel execution substantially, always budget realistic `5x` to `20x` compute-time multipliers in `--est-min` when acquiring a GB10 GPU lease (`ceil((num_cold_boots * boot_s + compute_s) / 60)`). See [../../compute-sanitizer-diagnose-cuda-bugs/SKILL.md](../../compute-sanitizer-diagnose-cuda-bugs/SKILL.md) for triage workflows.

## 3. FP32 exact layer-probe parity diagnostics

When bringing up a new model or debugging a subtle KL discrepancy against Hugging Face BF16 weights, do not guess from final logits alone. MoE models with tight top-K router margins can flip a single routed expert under benign BF16 rounding differences, producing apparent logit drift even when every kernel is correct.

Follow the `FP32_exact` layer-probe procedure:

1. Run both the Hugging Face reference and `build/<slug>_engine --debug-layers` on the same short prompt token IDs.
2. Compare per-layer hidden-state L2 error, max abs error, and MoE top-K expert indices (plus router weights) starting at embedding output and layer 0.
3. If layer `L` diverges on MoE top-K indices while router logits match within `1e-3`, re-run the Hugging Face reference in `FP32_exact` mode (or lock router indices from reference) to confirm whether the downstream block matches to `1e-5`.
4. Fix any genuine math discrepancy (norm epsilon, `1 + w` offset, RoPE half-split versus interleaved layout, conv tap order, softcap, residual scale) until native precision hits `KL <= 0.0005` and top-1 agreement `>= 99.5%`.

## 4. Interleaved A/B benchmarking against `.best`

Thermal drift, LPDDR5X page placement, and background OS jitter can skew single-run timings by 2 to 5 percent. Never claim a speed win from a single timing run.

Always run an interleaved A/B sequence under an uncontested GPU lock (`ctl_a`, then `cand`, then `ctl_b`) comparing `build/<slug>_engine` against the promoted `build/<slug>_engine.best` binary:

1. Pass `--compare-control build/<slug>_engine.best` to `bench/<slug>/harness.py --mode bench --reps 6`.
2. Admit the candidate only when:
   - `quality_pass == true` for the active recipe (`KL`, `|delta NLL|`, `top-1 agree`, and needle gate).
   - `ab_verdict == PASS` (candidate beats both neighboring control runs `ctl_a` and `ctl_b`).
   - Prefill throughput does not regress by more than 3 percent.
   - Simplicity criterion holds (reject marginal gains under 0.5 percent that add complex, brittle code).
3. On keep, copy `build/<slug>_engine` to `build/<slug>_engine.best` and append a `keep` row to `results_<slug>.tsv`. On reject, revert the commit and keep the `discard` row in `results_<slug>.tsv`.

## 5. Offline top-20 logprob vectors (Tier 3)

Lock compact top-20 next-token logprob vectors in `tests/test-vectors/<slug>/local-golden.vec.json` so routine QA verifies numerical stability without loading a 100 GB PyTorch model. Both `--capture` and `--verify` invoke `build/<slug>_engine --batch-cases <tmp_manifest.json>` so all 4 golden prompts execute in **1 single engine boot** with full per-case state resets (pass `--no-batch` only for legacy fallback).

Capture once when the canonical recipe stabilizes:

```bash
python3 tests/test_logprob_vectors.py --capture \
  --arch <slug> \
  --model <canonical_model_path> \
  --out tests/test-vectors/<slug>/local-golden.vec.json \
  --extra-args "<canonical_flags>"
```

Verify after every engine or kernel change:

```bash
make test-vectors ARCH=<slug> MODEL=<canonical_model_path>
```

Target `4/4` prompts passing with exact token match and near-zero chosen logprob diff and KL on GB10.

## 6. Curated hard capability evaluation (Tier 4)

Run `tools/eval_suite.py` against a live `build/sparkles_server --arch <slug>` process to catch template, sampler, or reasoning regressions that short logit probes miss.

Pre-merge smoke gate (`12` items across `mmlu_pro`, `olympiad_math`, `livebench_reasoning`, `code_security`):

```bash
python3 tools/eval_suite.py \
  --suite hard-smoke \
  --server-url http://127.0.0.1:8000 \
  --arch <slug> \
  --retry-incomplete \
  --out-summary bench/baselines/<slug>_hard_smoke.json
```

Pre-release full gate:

```bash
make test-quality-hard BASE_URL=http://127.0.0.1:8000 ARCH=<slug>
```

Pass `--rex` to stream live progress to a native Rex board (see [../../rex-live-board/SKILL.md](../../rex-live-board/SKILL.md)). For full paired regressions, run `--compare-baseline` and inspect exact McNemar flip counts.

## 7. Live serving, needles, and pre-push leak scan (Tier 5)

Verify live serving and long-context invariants under the GPU lock:

1. Run `python3 tests/test_<slug>_serving.py` (chat SSE, prefix cache, disk KV restart parity, concurrency, tool calling) and `python3 tests/test_<slug>_vision_e2e.py` if multimodal.
2. Run the fast `45 s` pre-promotion live regression gate below before promoting any optimization wave to `main`. Reserve full `opencode_stress.py` (`burst`, `128K`, `256K+`) via [../../verify-sparkles-serving/SKILL.md](../../verify-sparkles-serving/SKILL.md) for major releases (`vX.0.0`) or scheduler refactors. Confirm `lazy_graph_captures == 0`, `0` HTTP 5xx responses, `0` tool-call JSON parse errors, `100%` needle retrieval, and clean `SIGTERM` exit code `0`.
3. Run `make test-cpu` to confirm zero regressions in CPU unit tests, C11 CLI tests, self-tests, and `tests/test_docs_hygiene.py`.
4. Enforce the replace-only `README.md` policy on every doc update. Overwrite stale headline metrics in place and never append kernel symbols, register counts, wave or sprint labels, or delta clauses (`+X% vs W...`). Deep sweeps and wave history belong exclusively in `docs/BENCHMARKS.md` and `docs/ARCHITECTURE.md`. `tests/test_docs_hygiene.py` enforces `README.md` limits (`<= 8,500 B`, `<= 150` lines, max prose line `480` chars, max table row `420` chars), forbids wave and kernel sprawl, verifies relative markdown links across `README.md`, `docs/*.md`, and `.agents/skills/**/*.md`, and blocks local path leaks.
5. Run the repository hygiene and leak scan before any commit or push (checks for host-local home paths, workspace metadata paths, local file URIs, internal launcher URIs, and hardcoded GPU lock helper paths):

```bash
git grep -n -E "[/]home[/]|[.]t3[/]|file[:]//|mcp[:]launch[:]|/tmp/sparkles_gpu_ctl[.]py" -- \
  src/ tests/ docs/ tools/ Makefile nix/ README.md .agents/skills/sparkles-model-bootstrap/
```

The leak scan must return `0` matches.

### Fast pre-promotion live regression gate (~45 s)

Run three fast checks against one already-running `build/sparkles_server` instance before promoting any optimization wave to `main`. Together they take about `45 s` and replace slow full `opencode_stress.py` per-wave runs. Reserve full `opencode_stress.py` suites for major releases (`vX.0.0`) or scheduler refactors.

1. **Multi-turn tool-call smoke (`10` to `15 s` inside existing serving E2E).** Run `3` to `4` multi-turn tool-call and `tool_result` exchanges against the live server. Confirm HTTP `200`, valid parsed `tool_calls`, and `0` HTTP `502` `tool_call_error` responses.
2. **Short-prompt `c1`, `c2`, `c4`, and `c8` concurrency check (`~20 s` on the same live server).** Send short (`~256t`) decode-bound requests across `c1`, `c2`, `c4`, and `c8`. This catches decode-bound `c2` and `c4` throughput regressions that prefill-heavy `4K` sweeps hide.
3. **Long-horizon `512t` greedy exactness check (`~10 s` inside `--batch-cases`).** Run one `512`-token greedy code prompt in a single loaded engine boot. Compare `no_lm_head_q2: true` against `no_lm_head_q2: false` (or compare baseline against candidate speculative decoding or prefill). This catches long-horizon `lm_head` argmax drift that `32`-token golden logprob checks miss.

**Post-merge re-check rule.** Whenever a branch merges a shared `src/sparkles_scheduler.*` or `src/core/*` change, re-run this `45 s` live gate before pushing to `origin/main`.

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
