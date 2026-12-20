---
name: sparkles-model-bootstrap
description: >-
  Bootstraps and optimizes new LLM and VLM architectures in the Sparkles SM121
  CUDA inference engine on NVIDIA DGX Spark GB10. Use when integrating a new
  model architecture into sparkles_server, starting an autoresearch/<slug>-gb10
  optimization loop, building a bespoke src/models/<slug>/ backend, or planning
  dynamic N-way parallel exploration and unification sprints.
---

# Sparkles model bootstrap and autoresearch

Use this playbook to bring a new model from raw Hugging Face weights to a certified, canonical `sparkles_server --arch <slug>` backend on NVIDIA DGX Spark (`GB10`, `sm_121a`, 119.6 GiB unified LPDDR5X). The workflow distills the Qwen4-35B-A3B (`v1.9.0`) and Inkling-2-Mini (Sprint 10C) integrations into five phases.

Three rules govern every phase:

1. **Dynamic N-way parallel fan-out, then solo unification.** The main thread acts as a lean orchestrator. Every wave fans out into as many orthogonal workstreams (`N = 1, 2, 3, 4, 5+`) as partition cleanly across disjoint files or compute domains, then merges into one unification and solo certification pass. Do not cap sprints to a rigid two-track loop. See [references/parallel-orchestration.md](references/parallel-orchestration.md).
2. **One canonical zero-flag default with dynamic runtime tiering.** Converge early on a single winning recipe (weights, KV precision, and speculative drafter) as the zero-flag default. Adapt across short to `256K+` contexts and `c1` to `c32` concurrency at runtime with `lazy_graph_captures = 0` and zero server restarts.
3. **3-axis scorecard with single-lever evidence.** Track `c1` decode and prefill throughput, long-context scaling and needles, and live `c16/c32` serving on every milestone. Gate every speed claim with interleaved A/B testing (`ctl_a`, candidate, `ctl_b`) and log discarded experiments as permanent negative evidence.

## Phase 0. Parallel bootstrap and roofline audit

Scaffold the autoresearch branch and starter files from a clean `main` checkout:

```bash
python3 .agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py \
  --slug <slug> \
  --display-name "<Model Name>" \
  --hf-id "<org/model>" \
  --speculative <none|mtp|dflash|dspark> \
  --create-branch
```

Pass `--multimodal` if the model includes a vision encoder. The script creates `autoresearch/<slug>-gb10` plus `program_<slug>.md`, `results_<slug>.tsv`, `bench/<slug>/THEORY.md`, `bench/<slug>/hf_math_audit.md`, and `bench/<slug>/prompts.json`.

Immediately fan out 3 to 4 parallel bootstrap workstreams:

- **Infra track.** Download weights and tokenizer under `models/`, verify disk space and Python reference environment, and record tensor names, dtypes, and byte counts from safetensors headers.
- **Researcher track.** Read Hugging Face `config.json` and modeling code to complete `bench/<slug>/hf_math_audit.md` from [resources/math_audit_template.md](resources/math_audit_template.md). Document every norm offset (`1 + w` versus `w`), RoPE layout, attention gate, MoE routing scale, and special token ID.
- **Hardware profiler track.** Reuse the measured GB10 profile (`254.9 GB/s` `cudaMalloc` read, `223.2 GB/s` D2D copy, `165 GB/s` `mmap` cliff, `0.53 us/node` CUDA Graph) or run microbenchmarks if targeting a new GPU. Fill `bench/<slug>/THEORY.md` from [resources/theory_template.md](resources/theory_template.md) with exact active-byte rooflines and candidate quantization recipes.
- **Reference oracle track (optional fourth track).** Dump exact Hugging Face reference logits on the four prompts in `bench/<slug>/prompts.json` under the GPU lock.

## Phase 1. Lean plugin and bit-exact parity

Build `src/models/<slug>/` following [references/multi-model-contract.md](references/multi-model-contract.md). Start lean like the initial `src/models/inkling2/` layout (around eight core files: `model.mk`, `<slug>_config.h`, `<slug>_kernels.h`, `<slug>_common.cuh`, `kernels_core.cu`, `kernels_moe.cu`, `<slug>_engine.cu`, `main.cu`) with `ENABLE_<SLUG>=1`.

Fan out parallel build tracks where files are disjoint: engine and kernels, offline weight converter or quantizer (if needed), tokenizer and chat-template implementation, and a read-only cross-model math audit.

Wire required standalone CLI flags into `build/<slug>_engine` from day one:

- `--model`, `--token-ids`, `--token-ids-file`, `--max-tokens`, `--max-ctx`, `--prefill-chunk`, `--greedy`
- `--dump-tokens <path>`
- `--dump-logprobs <json> --logprobs-top-k 20`
- `--eval-positions <csv> --dump-logits <bin> --debug-layers`

Verify two parity gates before optimizing speed:

1. **Tokenizer and chat-template parity.** Compare `<slug>_tokenizer` against Hugging Face `AutoTokenizer` and `apply_chat_template` across prose, code, tool calls, and thinking toggles.
2. **Numerical forward parity.** Compare `build/<slug>_engine` logits against the Hugging Face reference. If MoE top-K router boundary flips add BF16 KL noise, run `FP32_exact` layer-by-layer probes to separate real math bugs from BF16 tie-breaks. See [references/quality-and-cert-gates.md](references/quality-and-cert-gates.md).

## Phase 2. Unified serving, canonical default, and quality lock

Wire `src/models/<slug>/<slug>_backend.{h,cpp}` and register it in `src/core/sparkles_registry.cpp` with zero edits to `src/sparkles_scheduler.{h,cpp}` or `src/sparkles_server.cpp`. Add `ENABLE_<SLUG>` support to root `Makefile` and `nix/package.nix`.

Complete four locks before launching optimization sprints:

1. **Canonical default recipe.** Pick one zero-flag default configuration for weights, KV cache, and drafter that satisfies quality thresholds and fits under the `112.0 GiB` GB10 unified memory cap.
2. **Offline top-20 logprob vectors.** Register `<slug>` in `tests/test_logprob_vectors.py`, capture `tests/test-vectors/<slug>/local-golden.vec.json`, and wire `make test-vectors-<slug>`.
3. **Hard-smoke capability baseline.** Register `<slug>` in `tools/eval_suite.py` and lock `bench/baselines/<slug>_hard_smoke.json` using `--suite hard-smoke --arch <slug> --retry-incomplete`.
4. **Live serving tests.** Add `tests/test_<slug>_serving.py` (plus `tests/test_<slug>_vision_e2e.py` if multimodal) and verify live HTTP/SSE behavior with [../verify-sparkles-serving/SKILL.md](../verify-sparkles-serving/SKILL.md).

## Phase 3. N-way parallel exploration and unification loop

Run iterative sprints driven by `program_<slug>.md` (generated from [resources/program_template.md](resources/program_template.md)) and logged in `results_<slug>.tsv` (header in [resources/results_header.tsv](resources/results_header.tsv)).

For each sprint, inspect the roofline gap and file dependency graph, then fan out `N` orthogonal workstreams:

- **Axis 1 (`c1` decode and speculation).** `cudaMalloc` residency, 128-bit coalesced GEMV, fused MoE and attention blocks, full-step CUDA 13.5 `SWITCH` graphs, speculative drafters (`MTP`, `DFlash`, `DSpark`, `SuffixIndex`), lossless Leviathan sampled drafting, 1-pass register-resident Top-20 sampling, and pruned draft shortlists.
- **Axis 2 (prefill and long context).** Tensor Core prefill (`cuBLASLt` or native `OMMA.SF`/`QMMA.SF`/`HMMA`), PTX `discard.global.L2` dead-buffer eviction, mutually-exclusive phase workspace arenas (`d_phase_arena`), zero-`-lcuda` CUDA VMM demand-paged KV (`src/core/vmm_slab.h`), paged FP8 or NVFP4 KV cache, disk prefix caching (`--kv-disk-dir`), and `8K` to `256K+` needle verification.
- **Axis 3 (live serving saturation and compiler tuning).** Batched speculative graphs (`c4` to `c32`), Sarathi prefill-decode piggybacking, Cortex-X925 P-core affinity, `opencode_stress` stability, PTXAS tuning via [../compileiq-bootstrap/SKILL.md](../compileiq-bootstrap/SKILL.md), and live telemetry via [../rex-live-board/SKILL.md](../rex-live-board/SKILL.md).
- **Non-blocking side tracks.** Read-only architecture blueprints, cross-model numerical or SASS audits, and remote-GPU hardware-independent quantization or sanitizer sweeps that need zero local GB10 lock time.

End every sprint with a **unification and solo certification pass**. Merge winning tracks into one branch, revert losing tracks while keeping their `results_<slug>.tsv` rows as negative evidence, run uncontested interleaved A/B benchmarks against `build/<slug>_engine.best`, pass all gates in [references/quality-and-cert-gates.md](references/quality-and-cert-gates.md), and promote the new `.best` binary.

## Phase 4. Promotion to main and hygiene

Promote only production code and locked baselines to `main`:

- **Promote to `main`.** `src/models/<slug>/`, `src/core/sparkles_registry.cpp`, `Makefile`, `nix/package.nix`, `tests/`, `tests/test-vectors/<slug>/`, `bench/baselines/<slug>_*.json`, and `README.md`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, and `docs/TESTING.md`.
- **Keep strictly on `autoresearch/<slug>-gb10`.** `program_<slug>.md`, `results_<slug>.tsv`, `bench/<slug>/` oracle scripts, roofline notes, and raw experiment artifacts.
- **`README.md` is replace-only, never append-only.** Overwrite stale headline numbers in place on every promotion. Never append internal kernel symbols, register counts, wave or sprint labels, or delta clauses (`+X% vs W...`) into `README.md`. Put deep sweeps and wave receipts in `docs/BENCHMARKS.md` and present-tense design details in `docs/ARCHITECTURE.md`. `tests/test_docs_hygiene.py` (run by `make test-cpu`) enforces `README.md` budgets (`<= 8,500 B`, `<= 150` lines, max `480`-char prose lines, max `420`-char table rows), zero sprawl, zero broken links, and zero local path leaks.
- **Release tagging cadence.** Version tags on `origin/main` increment sequentially as Major (`vX.0.0`) for each new model architecture promoted to `main`, Minor (`vX.Y.0`) for each complete certified optimization wave or sprint in any engine, and Patch (`vX.Y.Z`) for standalone CLI, serving, protocol, or bugfix releases between waves. Parallel model threads report their final `origin/main` commit SHA and certified summary to the central orchestrator rather than creating tags concurrently. See [references/quality-and-cert-gates.md](references/quality-and-cert-gates.md).

Before merging or pushing, run `make test-cpu` (which runs `tests/test_docs_hygiene.py`), confirm `0` `libcuda.so` `DT_NEEDED` entries (`readelf -d`) and `STACK:0 LOCAL:0`, run `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, and UMA-safe `racecheck`), `make test-vectors-<slug>`, `make test-quality-hard`, the leak scan in [references/quality-and-cert-gates.md](references/quality-and-cert-gates.md), and [../unslop/SKILL.md](../unslop/SKILL.md) on all modified documentation.

**UMA-safe `racecheck` rule on 119.6 GiB GB10.** Never run unfiltered `compute-sanitizer --tool racecheck` on full 35B resident weights on 119.6 GiB unified memory. Shadow tracking tables allocate 75+ GiB on top of 42.6 GiB weights and trigger the Linux OOM killer. Always run `racecheck` on `< 2 GiB` synthetic unit tests (`test_engine_parity`, `test_serving_engine`) or filter strictly with `--kernel-name kns=<target_substring>` plus `--ple-disk --max-ctx 2048 --prefill-chunk 512 --max-tokens 16` so total unified memory stays well below `80 GiB`.

## References and related skills

- Orchestration manual: [references/parallel-orchestration.md](references/parallel-orchestration.md)
- Five-tier certification gates: [references/quality-and-cert-gates.md](references/quality-and-cert-gates.md)
- Multi-model plugin contract: [references/multi-model-contract.md](references/multi-model-contract.md)
- Starter templates: [resources/program_template.md](resources/program_template.md), [resources/theory_template.md](resources/theory_template.md), [resources/math_audit_template.md](resources/math_audit_template.md), [resources/results_header.tsv](resources/results_header.tsv)
- Bootstrap CLI: [scripts/bootstrap_model.py](scripts/bootstrap_model.py)
- Sibling skills: [../verify-sparkles-serving/SKILL.md](../verify-sparkles-serving/SKILL.md), [../rex-live-board/SKILL.md](../rex-live-board/SKILL.md), [../compute-sanitizer-diagnose-cuda-bugs/SKILL.md](../compute-sanitizer-diagnose-cuda-bugs/SKILL.md), [../compileiq-bootstrap/SKILL.md](../compileiq-bootstrap/SKILL.md), [../cccl/SKILL.md](../cccl/SKILL.md), [../unslop/SKILL.md](../unslop/SKILL.md)
