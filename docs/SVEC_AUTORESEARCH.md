# Sparkles .svec auto-research guide

`tools/svec_lab` builds, tunes, and validates `.svec` steering files for Sparkles.
You define a behavior in a JSON specification file.
The pipeline extracts BF16 activations once, synthesizes candidate `.svec` binaries, evaluates them against Sparkles, refines the top candidates, and writes a promoted `champion.svec` file with `champion_config.json`.

## Pipeline overview

Each run executes four stages in order:

1. `tools/svec_lab/extract.py` runs the BF16 Qwen4 text trunk over contrastive training pairs and saves an FP16 `.npz` or `.pt` cache.
2. `tools/svec_lab/synthesize.py` computes per-layer orthonormal subspaces of rank 1 to 4, ranks layers by Fisher separation signal-to-noise ratio, and packs CRC32-verified `SVEC0001` binaries.
3. `tools/svec_lab/autoresearch.py` scores candidates on behavioral effect, utility retention, and decode speed retention against an unsteered baseline.
4. `tools/svec_lab/autoresearch.py` refines top Round 1 Pareto survivors with finer projection scales, additive scales, and layer-mask ablations, logs every trial to `results_svec.tsv`, and copies the winning binary to `champion.svec`.

## Behavior specification schema

A behavior specification file is a JSON object validated by `tools/svec_lab/spec.py`.
Two ready-to-run specifications ship in `tools/svec_lab/examples/`:

- `tools/svec_lab/examples/concise.json` targets shorter technical explanations with 16 training pairs, 8 held-out prompts, and 4 utility guards.
- `tools/svec_lab/examples/structured_reasoning.json` targets responses with explicit Problem, numbered Steps, and Answer sections.

Each specification contains these top-level sections:

- `name` is an ASCII identifier of 1 to 63 characters matching `^[a-zA-Z0-9._-]{1,63}$`.
- `model_defaults` sets `num_layers` to 40 for Qwen4-35B-A3B, `hidden_size` to 2048, and `system_prompt`.
- `extraction` sets `position` to `last_prompt`, `mean_prompt`, `assistant_prefix`, or `all_non_pad`, `hooks` to `ffn` and `attn`, `max_seq_len`, `assistant_prefix`, and `enable_thinking`.
- `train_pairs` lists contrastive items with `id`, `positive`, `negative`, and optional `positive_system`, `negative_system`, `positive_assistant`, and `negative_assistant` fields.
- `val_prompts` lists held-out prompts scored by `target_evaluator`.
- `target_evaluator` configures how validation responses are graded.
- `utility_guards` lists held-out coding, math, JSON tool-call, and factual checks with optional `required` flags and weights.
- `search` sets `methods`, `hooks`, `ranks`, `layer_windows`, `proj_scales` in `[-8, 8]`, `add_scales` in `[-64, 64]`, `decode_only`, `tool_safe`, `utility_floor`, `speed_floor`, `kl_max`, `top_k_refine`, and `weights`.

### Built-in evaluators

`tools/svec_lab/spec.py` provides eight evaluators:

- `length_reduction` scores word-count compression relative to the unsteered baseline or `reference_words`, and penalizes empty or degenerate replies below `min_words`.
- `word_count_band` gives score 1.0 inside `[min_words, max_words]` with linear decay outside the band.
- `regex_match` checks `patterns` in `all`, `any`, or `fraction` mode and rejects outputs that match `forbid_patterns`.
- `json_structure` parses raw JSON, fenced JSON code blocks, or `<tool_call>` blocks and validates `root_type`, `required_keys`, `key_types`, and `exact_values`.
- `numeric_answer` extracts numeric tokens and checks agreement with `expected` within `tol`.
- `python_expr` evaluates an abstract syntax tree restricted expression over `response`, `words`, `chars`, `lines`, `baseline_words`, `has_code_block`, `json_valid`, and `re_search`.
- `external_script` passes response JSON to a subprocess on standard input and reads `{"score", "passed", "details"}` from standard output.
- `composite` combines weighted sub-evaluators and enforces `required` sub-checks.

## Extracting BF16 activations

`tools/svec_lab/extract.py` hooks the exact post-attention and post-MoE sub-layer outputs of Qwen4 before the Hyper-Connection residual up-mix:

- The `attn` hook attaches to `layer.linear_attn` on linear-attention layers and to `layer.self_attn` on full-attention layers, and reads output element 0 when `self_attn` returns a tuple.
- The `ffn` hook attaches to `layer.mlp` on every decoder layer.

These hook locations match the CUDA steering injection points in `src/models/qwen4/qwen4_engine.cu`.
When `tools/collect_hessian.py` exists in the repository, `extract.py` imports its `ShardedMmapPLEEmbedding` and `load_text_only_bf16_model` functions.
When `tools/collect_hessian.py` is absent, `extract.py` uses its built-in sharded memory-mapped PLE loader so the BF16 text trunk fits in about 69 GiB of GPU memory on a Colab G4 96 GB GPU or a local DGX Spark GB10.

### Local GB10 extraction

Pass `--gpu-lock` on DGX Spark GB10 when `SPARKLES_GPU_CTL` points to a GPU lease coordinator script:

```bash
.venv-ref/bin/python -m tools.svec_lab.extract \
  --spec tools/svec_lab/examples/concise.json \
  --model models/Qwen4-35B-A3B \
  --out runs/concise/activations.npz \
  --gpu-lock
```

### Remote Colab G4 extraction

`tools/svec_lab/run_colab.sh` runs extraction on a remote Colab G4 runtime through the `colab` CLI (`$COLAB_BIN`, `PATH`, or `~/.local/bin/colab`).
The script unsets `COLAB_CLI_PUBLIC_API` to stay on the default tunnel API, acquires zero local GB10 locks, passes `--no-gpu-lock` remotely, downloads the `.npz` cache, and stops the session inside an `EXIT INT TERM` trap.

```bash
tools/svec_lab/run_colab.sh \
  --spec tools/svec_lab/examples/concise.json \
  --out runs/concise/activations.npz \
  --model Qwen/Qwen4-35B-A3B \
  --gpu G4
```

Pass `--dry-run` to print the planned Colab commands without starting a virtual machine.

## Synthesizing and verifying .svec files

`tools/svec_lab/synthesize.py` supports four synthesis methods on cached `[N, L, H]` activations:

- `diff_means` computes the rank-1 mean difference between positive and negative activations at each layer.
- `pca_diff` computes rank 1 to 4 principal components of centered paired differences and aligns their signs to the mean difference.
- `svd_subspace` computes rank 1 to 4 right singular directions of uncentered paired differences.
- `whitened_lda` computes Oracle Approximating Shrinkage whitened Fisher discriminants via the exact Woodbury identity in `O(M^2 * H + M^3)` time. This method suppresses high-variance nuisance noise without forming an `H x H` inverse.

Every active layer block passes through 2-pass Modified Gram-Schmidt orthonormalization in FP64 before IEEE round-to-nearest-even BF16 quantization.
The packer writes the 128-byte little-endian `SVEC0001` header defined in `src/core/steering_svec.h`, with CRC32 over `[header(crc32=0) || ffn_payload || attn_payload]`.
When `tools/pack_svec.py` is present, `pack_svec_from_arrays` delegates to it.
Otherwise, `synthesize.py` runs its built-in byte-identical encoder.

Inspect per-layer leave-one-out Fisher separation signal-to-noise ratio and proposed masks:

```bash
.venv-ref/bin/python -m tools.svec_lab.synthesize \
  --cache runs/concise/activations.npz \
  --hook ffn \
  --snr-report
```

Synthesize and verify a single candidate:

```bash
.venv-ref/bin/python -m tools.svec_lab.synthesize \
  --cache runs/concise/activations.npz \
  --method whitened_lda \
  --hook ffn \
  --rank 2 \
  --layers top12 \
  --name concise_lda_r2 \
  -o runs/concise/concise_lda_r2.svec

.venv-ref/bin/python -m tools.svec_lab.synthesize \
  --verify runs/concise/concise_lda_r2.svec
```

## Running the Pareto auto-research loop

`tools/svec_lab/autoresearch.py` measures three quantities on every candidate:

1. `target_score` is the mean `target_evaluator` score across `val_prompts`.
2. `utility_score` is the weighted score across `utility_guards`, enforced by `utility_floor`, `required` guard checks, and optional `--kl-guard` teacher-forced logit KL divergence against `kl_max`.
3. `speed_retention` combines decode tokens per second ratio and speculative decoding acceptance ratio relative to the Round 0 unsteered baseline, enforced by `speed_floor`.

Round 1 sweeps `method`, `hook`, `rank`, and `layer_window` with seed `proj_scale` and `add_scale` pairs.
Round 2 selects the top `top_k_refine` Pareto survivors, tests local scale perturbations around each survivor, and runs layer-mask ablations that trim edge layers, drop the lowest signal-to-noise ratio 25 percent of layers, and drop the single lowest signal-to-noise ratio layer.

### Offline mock mode

Run the complete pipeline without a GPU to test a new specification or evaluator:

```bash
.venv-ref/bin/python -m tools.svec_lab.autoresearch \
  --spec tools/svec_lab/examples/concise.json \
  --out-dir runs/concise_mock \
  --mock --kl-guard
```

### Sparkles HTTP server mode

Start `build/sparkles_server` with preloaded `.svec` candidates, then sweep scales and runtime options with zero server restarts:

```bash
.venv-ref/bin/python -m tools.svec_lab.autoresearch \
  --spec tools/svec_lab/examples/concise.json \
  --cache runs/concise/activations.npz \
  --out-dir runs/concise_http \
  --server-url http://127.0.0.1:8000 \
  --use-loaded-vector concise_lda_r2
```

In HTTP mode, `autoresearch.py` sends `extra_body.steering` on `POST /v1/chat/completions` and reads `spec_drafted_tokens` and `spec_accepted_tokens` deltas from `GET /health`.

### Sparkles native binary mode

Evaluate newly synthesized `.svec` files directly through `build/qwen4_engine`, with optional `--kl-guard` using `--dump-logits`:

```bash
.venv-ref/bin/python -m tools.svec_lab.autoresearch \
  --spec tools/svec_lab/examples/structured_reasoning.json \
  --cache runs/structured/activations.npz \
  --out-dir runs/structured_cli \
  --engine-bin build/qwen4_engine \
  --model models/qwen4_35b_a3b.q4gb10 \
  --ple-fp8-file models/qwen4_ple.fp8 \
  --dflash2 models/dflash2 \
  --kl-guard
```

### Output artifacts

Each run writes three outputs inside `--out-dir`:

- `results_svec.tsv` records every Round 0, Round 1, and Round 2 trial with status, hyperparameters, scores, throughput, acceptance ratio, KL divergence, and Pareto flag.
- `champion.svec` holds the verified winning binary from the non-dominated Pareto set.
- `champion_config.json` stores the full Pareto frontier, baseline comparison, `sparkles_server_flags`, and an `openai_extra_body` snippet ready for serving.

## Running the unit test suite

Run the zero-GPU test suite with Python `unittest`:

```bash
.venv-ref/bin/python -m unittest tools/svec_lab/test_svec_lab.py -v
```
