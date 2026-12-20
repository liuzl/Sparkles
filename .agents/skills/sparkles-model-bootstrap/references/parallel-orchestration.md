# Parallel orchestration manual

This manual specifies how the main thread orchestrates model integration and optimization waves in Sparkles. It captures the dynamic N-way fan-out and solo unification pattern used to deliver Qwen4-35B-A3B (`v1.8.0`) and Inkling-2-Mini (Sprint 10C).

## 1. Orchestrator role and dynamic N-way sizing

The main thread stays lean. It owns roofline planning, dependency-graph decomposition, gate review, canonical recipe selection, and the `results_<slug>.tsv` ledger. It delegates heavy implementation, research, and audit tasks to parallel child agents.

Choose the fan-out width `N` directly from the roofline bottleneck list and file dependency graph. Never default to a rigid two-track `Track A / Track B` template.

- **`N = 1` (serial track).** Use when a change touches tightly coupled shared state, such as rewriting core CUDA Graph capture plumbing or resolving a subtle numerical bug across one engine file.
- **`N = 2` to `N = 5+` (orthogonal fan-out).** Fan out whenever tasks own disjoint files, disjoint subsystems, or disjoint compute domains (local CPU build, local GPU probe, read-only code audit, remote GPU sweep).
- **Never block read-only tracks on GPU locks.** Architecture blueprints, Hugging Face math audits, SASS inspections, and documentation drafts run concurrently with active GPU jobs.

## 2. Standard Sparkles wave patterns

Select the wave shape that matches the current phase.

| Wave type | Typical `N` | Workstream breakdown | Synchronization gate |
|---|---:|---|---|
| Bootstrap wave | 3 to 4 | `infra` (weights, disk, safetensors manifest) + `researcher` (HF `config.json` and math audit) + `hw-profiler` (GB10 roofline or reuse existing profile) + optional `oracle` (HF logit dump) | Completed `hf_math_audit.md`, `THEORY.md`, and reference logits |
| Bringup wave | 3 to 4 | `engine-builder` (`kernels_*.cu`, `<slug>_engine.cu`) + `tokenizer-adapter` (`<slug>_tokenizer`, `<slug>_backend`) + `quantizer` (offline packing or Hessian calibration, if needed) + `math-auditor` (read-only cross-model check) | Clean build (`0` warnings, `0` spills) and bit-exact parity |
| Multi-axis sprint wave | 3 to 5+ | Mix disjoint `worktree` tracks: speculative drafter, quantization or Hessian recipe, prefill or verify kernels, scheduler or CPU affinity, vision encoder, plus read-only blueprints, SASS audits, and optional remote GPU sweeps | Dedicated unification and solo certification pass |
| Feature or modality wave | 2 to 4 | Parallel modality encoder (ViT), protocol adapter tests, disk prefix-cache serialization, and sanitizer hardening | Unified E2E suite plus zero regression on text-only path |
| Release convergence wave | 2 to 3 | `certifier` (Tier 1 to Tier 5 solo QA and sanitizers) + `docs-writer` (`unslop`-checked docs once numbers lock) + `hygiene-auditor` (leak scan and link check) | Clean `main` promotion and tagged release |

## 3. Worktree isolation and disjoint file ownership

Every code-writing child runs in its own isolated git worktree (`isolation: "worktree"`, `mode: "async"`).

1. **Assign explicit file ownership in every brief.** State the exact files each child may edit (for example, Track 1 owns `dspark.{h,cu}`, Track 2 owns `kernels_dense_quant.cu`, Track 3 owns `<slug>_vision.{h,cu}`). When two tracks must touch `model.mk` or `<slug>_config.h`, keep edits additive and reconcile them during unification.
2. **End the orchestrator turn cleanly after launching async delegates.** Wait for child completion notifications instead of polling in a loop or running shell sleep timers.
3. **Enforce single-lever commits.** Each workstream commits one testable hypothesis at a time with a concise description of the mechanism and measured delta.
4. **Log negative evidence permanently.** If a track fails quality, adds complexity without beating control, or shows a neutral A/B verdict, revert the code change during unification and keep a `discard` or `crash` row in `results_<slug>.tsv`. Future sprints read `results_<slug>.tsv` first so they never re-test dead ends.

## 4. Model routing discipline

Route workstreams to the model strength that fits the task:

- **Primary implementation and unification.** Use `gemini-4-neon` for CUDA kernels, PTX/SM121 optimization, serving engine C++17 code, Python test drivers, and unification passes.
- **Cross-model numerical and SASS audits.** Use Codex or GPT models strictly for read-only numerical parity reviews, Hugging Face modeling audits, and `cuobjdump -sass` second opinions.
- **Kernel exclusion rule.** Do not assign CUDA kernel authoring or low-level GPU optimization work to Claude models.

## 5. GPU lock, unified memory, and remote offload rules

DGX Spark GB10 shares 119.6 GiB unified LPDDR5X across CPU and GPU. Overlapping two heavy GPU processes causes UMA thrashing or OOM kills.

1. **Single-lease GPU coordination.** Every local GPU process (oracle dump, parity test, `compute-sanitizer`, benchmark, `sparkles_server`) must acquire the GPU lock before allocating VRAM. Use `${SPARKLES_GPU_CTL}` when configured (for example, `"${SPARKLES_GPU_CTL}" acquire ...`) or `flock /tmp/qwen4_gpu.lock`.
2. **Mandatory `trap` teardown.** Any script that launches `sparkles_server` must register `trap cleanup EXIT INT TERM` to send `SIGTERM` to its own recorded PID and wait for clean exit. Never leave detached `setsid` or `nohup` GPU daemons running after a command returns, and never run blanket `pkill` or `killall` against shared GPU processes.
3. **112.0 GiB unified memory cap.** Keep total system used RAM strictly at or below `112.0 GiB` (leaving headroom for the OS and CUDA runtime).
4. **Parallel CPU work.** Builds (`nice -n 19 ionice -c 3 make -j6`), `make test-cpu`, static analysis, and code edits run freely with `CUDA_VISIBLE_DEVICES=""` while another task holds the GPU lock.
5. **Optional remote GPU offload.** Hardware-independent workloads may run in parallel on a linked remote GPU host with zero local GB10 lock contention:
   - Good candidates for remote offload: Hessian calibration, quantization recipe ablations (GPTQ, AWQ, coordinate descent), PyTorch BF16 oracle sweeps, dataset evaluation prototypes, and non-SM121 sanitizer logic checks.
   - Must run uncontested on local GB10: final `sm_121a` SASS and register checks, `c1`/`c4`/`c32` interleaved A/B speed benchmarks, UMA memory accounting, and solo certification gates.

### GPU Lease Efficiency & Calibrated `--est-min`

Cold-loading 20 to 60 GB checkpoints from SSD with page-cache eviction takes tens of seconds per process. Amortize every GPU lease across one boot instead of burning lease time on repeated cold starts:

1. **Load once per build or weight configuration.** Loop prompts in-process via `build/<slug>_engine --batch-cases <manifest.json>` (with full per-case KV/SSM/drafter/RNG state resets) or drive a single live `sparkles_server` process with fresh sessions or cache-busting prefixes. Never spawn 20 to 70 cold engine subprocesses inside a throughput sweep or multi-prompt verification pass.
2. **Keep `POSIX_FADV_DONTNEED` strictly ON by default.** Never disable page-cache eviction to mask slow loops. Measure cold-start `load_s` explicitly once per build, then run warm multi-prompt or A/B measurements inside that single loaded process.
3. **Sweep runtime-toggleable flags inside one session.** Whenever weights do not change, vary runtime-toggleable knobs (`mtp_depth`, `K_ver`, `Q2`, `temp`, `no_mtp`, `no_dflash`, `no_dspark`, `no_suffix`) across cases in one `--batch-cases` manifest or one server instance instead of rebooting per point.
4. **Budget calibrated `--est-min` on every lease.** Always pass a calibrated `--est-min` to `"${SPARKLES_GPU_CTL}" acquire`:

   ```text
   est_min = ceil((num_cold_boots * boot_s + compute_s) / 60)
   ```

   Apply a `5x` to `20x` multiplier to `compute_s` (and a `2x` to `4x` multiplier to `boot_s` if weight loading runs under instrumentation) whenever acquiring a lease for `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) or `nsys` profiling so leases never expire mid-run or starve waiting tracks.

## 6. Unification and solo certification pass

After parallel wave tracks finish, run one dedicated unification pass on the integration branch:

1. Review each child diff for file overlap, compile warnings, `ptxas` spills, and code simplicity.
2. Cherry-pick or merge winning tracks in dependency order. Record rejected or reverted tracks in `results_<slug>.tsv` with exact failure reasons or measured deltas.
3. Resolve cross-track interactions (for example, fused MoE tile sizes interacting with batched speculative verify graphs or KV cache memory budgets).
4. Build cleanly (`make clean && make -j6`), acquire an uncontested local GB10 GPU lease, and run the solo certification gates in [quality-and-cert-gates.md](quality-and-cert-gates.md).
5. Promote `build/<slug>_engine` to `build/<slug>_engine.best` only when every gate passes.

## 7. Canonical zero-flag default and dynamic runtime tiering

Avoid shipping a combinatorial matrix of mutually dependent CLI flags. As soon as a recipe (weight quantization, KV precision, and speculative drafter) proves dominant across all three axes:

- Make that recipe the zero-flag default for `sparkles_server --arch <slug>`.
- Keep alternative modes only when they serve a clear operational niche (for example, `--ple-disk` for low-memory 1M serving or `--vision-fp8` for opt-in VRAM reduction).
- Handle changing context lengths (`short` to `256K+`) and changing batch sizes (`c1` to `c32`) dynamically inside one running server process by pre-capturing graph buckets at boot (`lazy_graph_captures = 0`) and adapting speculation depth per step.
