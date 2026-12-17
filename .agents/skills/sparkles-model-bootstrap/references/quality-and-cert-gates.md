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

Release acceptance requires `0` errors, `0` leaked bytes, and `0` shared-memory race hazards. See [../../compute-sanitizer-diagnose-cuda-bugs/SKILL.md](../../compute-sanitizer-diagnose-cuda-bugs/SKILL.md) for triage workflows.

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

Lock compact top-20 next-token logprob vectors in `tests/test-vectors/<slug>/local-golden.vec.json` so routine QA verifies numerical stability without loading a 100 GB PyTorch model.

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
2. Run `opencode_stress` (burst, `128K`, `256K+`) via [../../verify-sparkles-serving/SKILL.md](../../verify-sparkles-serving/SKILL.md). Confirm `lazy_graph_captures == 0`, `0` HTTP 5xx responses, `0` tool-call JSON parse errors, `100%` needle retrieval, and clean `SIGTERM` exit code `0`.
3. Run `make test-cpu` to confirm zero regressions in CPU unit tests and self-tests.
4. Run the repository hygiene and leak scan before any commit or push (checks for host-local home paths, workspace metadata paths, local file URIs, internal launcher URIs, and hardcoded GPU lock helper paths):

```bash
git grep -n -E "[/]home[/]|[.]t3[/]|file[:]//|mcp[:]launch[:]|/tmp/sparkles_gpu_ctl[.]py" -- \
  src/ tests/ docs/ tools/ Makefile nix/ README.md .agents/skills/sparkles-model-bootstrap/
```

The leak scan must return `0` matches.
