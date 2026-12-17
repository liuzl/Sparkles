# {{DISPLAY_NAME}} GB10 autoresearch protocol

Autonomous optimization protocol for single-host inference of `{{HF_ID}}` (`--arch {{SLUG}}`, branch `{{BRANCH}}`) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 119.6 GiB unified LPDDR5X).

- **Architecture slug:** `{{SLUG}}` (`ENABLE_{{SLUG_UPPER}}=1`)
- **Speculative strategy:** `{{SPECULATIVE}}`
- **Multimodal vision:** `{{MULTIMODAL}}`

## 1. Setup and ground truth

Read these files before running the first experiment:

- `bench/{{SLUG}}/THEORY.md`: exact measured GB10 rooflines (`254.9 GB/s` `cudaMalloc` read, `223.2 GB/s` D2D copy, `165 GB/s` `mmap` cliff, `0.53 us/node` CUDA Graph) and active-byte ceilings for `{{DISPLAY_NAME}}`.
- `bench/{{SLUG}}/hf_math_audit.md`: verified Hugging Face `config.json` and layer-by-layer mathematical audit for `{{HF_ID}}`.
- `bench/{{SLUG}}/prompts.json`: deterministic four-prompt probe aligned with `tests/test_logprob_vectors.py`.
- `results_{{SLUG}}.tsv`: experiment ledger tracking every kept, discarded, and crashed hypothesis.
- `src/models/{{SLUG}}/`: mutable SM121 CUDA engine, kernels, tokenizer, and `SparklesBackend` adapter.

## 2. Hard rules and GPU coordination

**Mutable files:**
- Everything under `src/models/{{SLUG}}/`.
- Outside `src/models/{{SLUG}}/`: only the `ENABLE_{{SLUG_UPPER}}` block in `Makefile`, `nix/package.nix`, the registration block in `src/core/sparkles_registry.cpp`, and arch hooks in `tests/test_logprob_vectors.py` and `tools/eval_suite.py`. Keep zero edits in `src/sparkles_scheduler.{h,cpp}`, `src/sparkles_server.cpp`, and sibling model directories.
- Compile every CUDA translation unit with `-gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 --ptxas-options=--warn-on-local-memory-usage` and enforce `0` warnings, `0` local-memory spills (`STACK:0`, `LOCAL:0`), and `0` ABI `CALL.REL` instructions.

**Immutable ground truth during optimization:**
- `bench/{{SLUG}}/THEORY.md`, `bench/{{SLUG}}/hf_math_audit.md`, `bench/{{SLUG}}/prompts.json`, and captured reference oracle logits.

**GPU exclusivity and memory guardrails:**
- CPU work (`CUDA_VISIBLE_DEVICES=""`, `nice -n 19 ionice -c 3 make -j6`, `make test-cpu`, code edits, read-only audits) runs freely in parallel.
- Every local GPU run (oracle dump, parity test, `compute-sanitizer`, benchmark, `sparkles_server`) must acquire the single-lease lock via `${SPARKLES_GPU_CTL}` (when configured) or `flock /tmp/qwen4_gpu.lock`.
- Any command that starts `sparkles_server` must register `trap cleanup EXIT INT TERM` to terminate its exact PID cleanly. Never spawn detached `setsid` or `nohup` GPU daemons, and never run `pkill` or `killall`.
- Keep total system unified RAM usage strictly at or below `112.0 GiB`.

## 3. Three-axis scorecard and canonical recipe

Track all three axes on every milestone so gains on one axis never regress another:

1. **Axis 1 (`tok/s`).** Single-stream decode (`c1_decode_tok_s` as percent of GB10 Split-BW plus Graph roof), speculative decode (`{{SPECULATIVE}}` plus `SuffixIndex`), prefill throughput (`prefill_tok_s`), and startup time (`load_s`).
2. **Axis 2 (context scaling).** Long-context decode and prefill plus `100%` needle retrieval from `8K` to `256K+` with paged KV cache and `--kv-disk-dir` persistence.
3. **Axis 3 (concurrent sessions).** Live `build/sparkles_server --arch {{SLUG}}` saturation at `c4`, `c8`, `c16`, and `c32`, plus `opencode_stress` stability with `lazy_graph_captures = 0`, `0` HTTP 5xx errors, and `0` tool-call parse failures.

| Recipe tier | Target quantization | Max forward KL | Max `|delta NLL|` | Min top-1 agree | Needle gate |
|---|---|---:|---:|---:|---|
| Native baseline | Shipped checkpoint precision | `<= 0.0005` | `<= 0.0005` | `>= 99.5%` | `100%` (`8K/32K+`) |
| Primary canonical | Fill from `bench/{{SLUG}}/THEORY.md` | `<= 0.0050` | `<= 0.0050` | `>= 98.0%` | `100%` (`8K/32K+`) |
| Aggressive fast | Fill from `bench/{{SLUG}}/THEORY.md` | `<= 0.0150` | `<= 0.0150` | `>= 97.0%` | `100%` (`8K/32K+`) |

Converge early on **one canonical zero-flag default recipe** (weights, KV cache, and drafter) for `build/sparkles_server --arch {{SLUG}}`. Adapt across context lengths and batch sizes at runtime with pre-captured graph buckets instead of carrying combinatorial flag matrices.

## 4. Dynamic N-way parallel exploration and unification

The main thread acts as a lean orchestrator. For each sprint, inspect the roofline gap and file dependency graph, then fan out into `N` (`1, 2, 3, 4, 5+`) orthogonal workstreams rather than capping work to two tracks:

- Assign disjoint files and isolated git worktrees (`isolation: "worktree"`) to each code-writing child.
- Run read-only research blueprints, Hugging Face math checks, and cross-model `cuobjdump -sass` audits concurrently without holding the GPU lock.
- Offload hardware-independent sweeps (quantization calibration, Hessian collection, PyTorch oracle checks) to a remote GPU when available; keep final `sm_121a` benchmarks and solo certification on local GB10.
- End every wave with one **unification and solo certification pass** that merges winning levers, resolves cross-track interactions, reverts rejected tracks, and logs every negative result in `results_{{SLUG}}.tsv`.

## 5. Single-lever experiment loop

Log every run to `results_{{SLUG}}.tsv`:
`commit	c1_tok_s	prefill_tok_s	kl_mean	mem_gb	ceiling_pct	status	description`

1. **Inspect state.** Review `git log -n 5`, `results_{{SLUG}}.tsv`, and the latest `nsys` or CUDA event profile so you never re-test a logged dead end.
2. **Pick one bottleneck change.** Target the largest `(ceiling_gap * likelihood)` gap:
   - Tier 1: `cudaMalloc` weight residency (`255` vs `165 GB/s`), 128-bit coalesced GEMV, full-step CUDA Graph capture, on-GPU argmax and sampling.
   - Tier 2: Fused MoE gate, up, and activation kernels, fused residual and norm blocks, fused QKV and output projections, zero-DRAM online-argmax `lm_head`.
   - Tier 3: Speculative decoding (`{{SPECULATIVE}}` plus `SuffixIndex`), pruned draft vocabulary shortlist, CUDA 13.5 Conditional `SWITCH` verify graph, lossless rejection sampling.
   - Tier 4: Tensor Core prefill (`cuBLASLt` or native SM121 MMA), paged FP8 or NVFP4 KV cache, disk prefix cache serialization (`--kv-disk-dir`).
   - Tier 5: Batched `c4` to `c32` graph saturation, P-core affinity, PTXAS search (`compileiq-*`), and multimodal vision encoder (`{{MULTIMODAL}}`).
3. **Commit and build.** Commit the single hypothesis, build cleanly (`nice -n 19 ionice -c 3 make -j6`), and verify `0` warnings and `STACK:0 LOCAL:0`.
4. **Gate quality first.** Run Hugging Face parity or `FP32_exact` layer probes (`--debug-layers` when MoE top-K router ties mask BF16 KL), plus `tests/test_logprob_vectors.py`.
5. **Run interleaved A/B.** Under an uncontested GPU lock, compare `build/{{SLUG}}_engine` against `build/{{SLUG}}_engine.best` (`ctl_a`, candidate, `ctl_b`).
6. **Keep or discard.**
   - **Keep:** only when `quality_pass == true`, `ab_verdict == PASS` (beats both `ctl_a` and `ctl_b`), prefill regression is at most `3%`, and simplicity holds. Copy `build/{{SLUG}}_engine` to `build/{{SLUG}}_engine.best`.
   - **Discard:** run `git reset --hard HEAD~1` and preserve the `discard` or `crash` row in `results_{{SLUG}}.tsv` as permanent negative evidence.
7. **Plateau rule.** After three consecutive neutral runs, run `nsys profile` and `cuobjdump -sass` on the hottest kernel before writing the next patch.

## 6. Promotion to main

Promote only production files (`src/models/{{SLUG}}/`, `src/core/sparkles_registry.cpp`, `Makefile`, `nix/package.nix`, `tests/`, `tests/test-vectors/{{SLUG}}/`, `bench/baselines/{{SLUG}}_*.json`, and updated docs) to `main` after passing all five QA tiers in `docs/TESTING.md`. Keep `program_{{SLUG}}.md`, `results_{{SLUG}}.tsv`, and `bench/{{SLUG}}/` strictly on `{{BRANCH}}`.
