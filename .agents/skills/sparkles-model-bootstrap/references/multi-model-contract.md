# Multi-model plugin contract

Sparkles keeps zero generic abstractions on the CUDA hot path. Each model owns its compile-time specialized kernels, memory layout, CUDA Graphs, and speculative drafter inside `src/models/<slug>/`. The shared serving shell (`src/sparkles_scheduler.{h,cpp}`, `src/sparkles_server.cpp`) compiles with `-Isrc` only and never includes any model header. See [../../../../docs/ARCHITECTURE.md](../../../../docs/ARCHITECTURE.md) for the full design.

## 1. Lean directory layout (`src/models/<slug>/`)

Start lean during Phase 1 (modeled on the initial `src/models/inkling2/` plugin), then add optional drafter, quantization, or vision files as later phases require them.

| File | Phase | Responsibility |
|---|---:|---|
| `model.mk` | 1 | Compiles `build/models/<slug>/*.o`, sets `MODEL_BACKEND_OBJS`, `MODEL_REGISTRY_DEPS`, `MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_<SLUG_UPPER>=1`, and defines `build/<slug>_engine` |
| `<slug>_config.h` | 1 | Compile-time model dimensions, runtime options struct, and C engine API aliasing `sparkles::SamplingParams` and `sparkles::RaggedChunkItem` |
| `<slug>_kernels.h` | 1 | Pure host kernel launcher declarations (no device code) |
| `<slug>_common.cuh` | 1 | Includes `core/sm121_primitives.cuh` plus model-specific RoPE, norm, and quant helpers |
| `kernels_core.cu` | 1 | Dense attention, norm, RoPE, KV write, prefill, and sampler kernels |
| `kernels_moe.cu` | 1 | Router, MoE gate/up/down kernels, and shared expert reductions (omit if dense) |
| `<slug>_engine.cu` | 1 | Weight loader (`cudaMalloc` residency), forward pass, paged KV tables, CUDA Graphs |
| `main.cu` | 1 | Standalone CLI binary (`build/<slug>_engine`) for parity dumps, vectors, needles, and solo A/B bench |
| `<slug>_tokenizer.{h,cpp}` | 1 to 2 | `SparklesTokenizer` and `SparklesStreamDecoder` implementations, chat template, thinking separation, tool-call parsing |
| `<slug>_backend.{h,cpp}` | 2 | Thin `SparklesBackend` and `BackendFactory` adapter (`make_<slug>_backend_factory()`) |
| `<drafter>.{h,cu}` | 3 | Optional speculative drafter (`MTP`, `DFlash`, `DSpark`, or `core/suffix_draft.h`) |
| `<slug>_vision.{h,cu}` | 3 | Optional CUDA ViT encoder using `src/core/sparkles_image.h` |

## 2. Core C++ interface hooks

Implement three contracts under `src/core/` with zero edits to `sparkles_scheduler.{h,cpp}` or `sparkles_server.cpp`.

### `SparklesBackend` (`src/core/sparkles_backend.h`)

Invoked at most once per scheduler tick:

- **Capabilities and telemetry.** `caps()` fills `BackendCapabilities` (`model_arch`, `default_model_name`, `max_batch`, `max_ctx`, `vocab_size`, `prefill_chunk_cap`, `paged_kv`, `kv_page_tokens`, `kv_pool_pages`, `max_pages_per_seq`, `uses_state_snapshots`, `eos_token_ids`, speculation flags, and vision flags). Implement `gpu_allocated_gb()` and `extra_health_fields()`.
- **Lifecycle.** Implement `warmup_serving_graphs()`, `lazy_graph_captures()`, and `sync_stream()`.
- **Slots and paged KV.** Implement `reset_session()`, `session_pos()`, `set_session_pages()`, and `copy_kv_page()`.
- **State snapshots.** Recurrent or hybrid models set `uses_state_snapshots = true` and implement `alloc_snapshot()`, `free_snapshot()`, `snapshot_bytes()`, `save_snapshot()`, and `restore_snapshot()`. Pure paged-KV Transformers set `uses_state_snapshots = false` and simply update `pos[sess] = restored_pos` inside `restore_snapshot(sess, nullptr, restored_pos)`.
- **Optional disk prefix cache (`--kv-disk-dir`).** Override `snapshot_fingerprint()`, `serialize_checkpoint()`, and `deserialize_checkpoint()`.
- **Execution.** Implement `prefill_chunk()` and `decode_batch()`. `prefill_ragged_chunks()` defaults to sequential `prefill_chunk()` calls during bringup. Override `prepare_image()` and `prefill_chunk_multimodal()` if multimodal.
- **Speculation.** Opt in through `BackendCapabilities` and override `spec_step_slot0()` and `spec_step_batch()`.

### `SparklesTokenizer` and `SparklesStreamDecoder` (`src/core/sparkles_tokenizer.h`)

- Implement `load()`, `vocab_size()`, `eos_id()`, `encode()`, `encode_bounded()`, `decode()`, `decode_token_bytes()`, and `is_special_token()`.
- Implement `apply_chat_template()` with `ProtocolBoundary` offsets so prefix-cache suffix slicing preserves `allow_special = false` anti-injection checks.
- Implement `create_stream_decoder()` for strict UTF-8 assembly, `<think>` separation, stop sequences, and incremental tool-call JSON emission.

### `BackendFactory` (`src/core/sparkles_registry.h`)

Implement `arch_name()`, `default_model_name()`, `can_load_model()` (for `--arch auto`), `print_options_help()`, `validate_options()`, `default_tokenizer_dir()`, `create_tokenizer()`, and `create_backend()`.

## 3. Standalone CLI flags (wire on day 1)

`build/<slug>_engine` must accept these flags from Phase 1 so `tests/test_logprob_vectors.py` and `bench/<slug>/harness.py` work immediately:

| Flag | Purpose |
|---|---|
| `--model <path>` | Model checkpoint file or directory |
| `--token-ids <csv>` and `--token-ids-file <path>` | Deterministic token ID input (bypasses tokenizer drift during math bringup) |
| `--batch-cases <json>` | Load weights and warm up once, then run all cases in a JSON manifest sequentially with full per-case state resets (KV/VMM, recurrent SSM/conv, drafter KV/controllers, `SuffixIndex`, RNG seed) |
| `--max-tokens <N>`, `--max-ctx <N>`, `--prefill-chunk <N>` | Generation and context bounds |
| `--greedy` and `--temperature <T>` | Deterministic argmax versus stochastic sampling |
| `--dump-tokens <path>` | Write generated token IDs for parity checks |
| `--dump-logprobs <json> --logprobs-top-k <K>` | Write schema v1 FP64 per-step `chosen_id`, `chosen_logprob`, and sorted `top_k` pairs (`K` clamped to `1..64`, default `20`) |
| `--eval-positions <csv> --dump-logits <bin>` | Dump FP32 logits at selected prompt positions for HF oracle KL calculation |
| `--debug-layers` | Emit per-layer hidden-state statistics and MoE router probes for `FP32_exact` debugging |
| `--bench-json <path>` | Emit structured timing, throughput, and memory telemetry |

### `--batch-cases <json>` manifest schema

Parsed via `src/core/batch_cases.h` (built on `src/sparkles_json.h`, zero external dependencies). Each case starts from a full clean state reset so outputs match a fresh cold process bit-for-bit, applies per-case overrides, and restores defaults before the next case:

```json
{
  "summary_out": "/optional/path/summary.json",
  "cases": [
    {
      "name": "factual_prose",
      "token_ids": [1, 2, 3],
      "max_tokens": 32,
      "greedy": true,
      "temp": 0.0,
      "top_p": 1.0,
      "top_k": 0,
      "min_p": 0.0,
      "seed": 42,
      "logprobs_top_k": 20,
      "dump_logprobs": "/tmp/case0.json",
      "dump_tokens": "/tmp/case0.txt",
      "prefill_only": false,
      "no_mtp": false,
      "mtp_depth": -1
    }
  ]
}
```

Each case must specify `token_ids` (or optional `prompt` string tokenized via the engine's tokenizer). Optional runtime-toggleable speculation keys (`no_mtp`, `mtp_depth`, `no_dflash`, `no_dspark`, `no_suffix`) override speculation depth or disable drafters without reloading weights. When `summary_out` is set, the engine writes top-level `arch`, `load_s`, and per-case `name`, `prompt_tokens`, `gen_tokens`, `prefill_ms`, `prefill_tok_s`, `decode_ms`, `decode_tok_s`, `wall_ms`, and `tokens`.

## 4. Build, registry, and test registration points

Adding `<slug>` requires minimal additive edits outside `src/models/<slug>/`:

1. **`src/core/sparkles_registry.cpp`.** Include `models/<slug>/<slug>_backend.h` under `#ifdef SPARKLES_ENABLE_<SLUG_UPPER>` and call `reg.register_factory(make_<slug>_backend_factory());` inside `register_builtin_backends()`.
2. **Root `Makefile`.** Add `ENABLE_<SLUG_UPPER> ?= 1`, conditionally `include src/models/<slug>/model.mk`, append `<SLUG_UPPER>_ENGINE` to `ALL_TARGETS`, and add `test-vectors-<slug>` and `test-<slug>` targets.
3. **`nix/package.nix`.** Add `enable<CamelName> ? true`, pass `ENABLE_<SLUG_UPPER>` in `makeFlags`, append `build/<slug>_engine` to `buildFlags`, and install `build/<slug>_engine` in `installPhase`.
4. **`tests/test_logprob_vectors.py`.** Add `<slug>` to `SUPPORTED_ARCHES`, add its non-thinking chat template to `render_prompt_for_arch()`, add any custom tokenizer hook if not Hugging Face `AutoTokenizer`, and update `--self-test`.
5. **`tools/eval_suite.py`.** Add `<slug>` to `SUPPORTED_ARCHES`, update `detect_model_arch()` for explicit and auto detection, and update `--self-test`.
