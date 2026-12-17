# Sparkles Multi-Model Bespoke Architecture (`ds4`-Style)

Sparkles is a **bespoke SM121 (NVIDIA DGX Spark / GB10) inference engine** modeled on the `ds4` philosophy: **each model architecture owns its own compile-time-specialized CUDA kernels, memory layout, mega-fusions, CUDA 13.5 `SWITCH` graphs, and speculative drafter**.

Sparkles is explicitly **not** a generic layer- or op-dispatch inference framework (such as vLLM, SGLang, or Flare).

---

## 1. Core Architectural Principle (Non-Negotiable)

- **Zero generic abstractions on the hot path**:
  - No virtual calls, dynamic tensor descriptors, or generic `Linear` / `Attention` / `MoE` / `Layer` interfaces inside any model's forward pass.
  - Every model compiles its kernel translation units with `-rdc=false`, full intra-TU inlining, compile-time dimensions, and `--ptxas-options=--warn-on-local-memory-usage` (strictly **0 compiler warnings** and **0 local-memory spills**).
- **Only two zero-overhead shared layers**:
  1. **Header-only SM121 CUDA primitives & core utilities (`src/core/` + `src/sparkles_{json,jinja}.h`)**:
     - `src/core/sm121_primitives.cuh`: `__device__ __forceinline__` Blackwell SM121 PTX helpers (fenced PDL, warp/block reductions, activations, L2 `evict_first` / `L2::256B` streaming loads, BF16/FP8/NVFP4 converters, `mma.sync.aligned.m16n8k16` FP16/BF16 Tensor-Core MMA).
     - `src/core/suffix_draft.h`: header-only, zero-VRAM CPU `SuffixIndex` n-gram drafter.
     - `src/core/sparkles_types.h`: POD `SamplingParams`, `RaggedChunkItem`, and `HealthField`.
     - `src/sparkles_json.h` & `src/sparkles_jinja.h`: zero-dependency JSON parser/serializer and provenance-tracking Jinja chat template engine.
  2. **The outer serving shell (`src/sparkles_scheduler.{h,cpp}`, `src/sparkles_server.cpp`)**:
     - Continuous batching scheduler, dynamic slot affinity routing, paged KV block pool + O(1)-stack Radix Tree prefix cache, `AsyncSseWorker` (`epoll` + `eventfd` + lock-free SPSC token ring), HTTP/1.1 + OpenAI SSE endpoints (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`).
     - Communicates with each model backend strictly through a **coarse-grained per-step boundary** (`SparklesBackend`), called **at most once per scheduler tick** (prefill wave, batched decode step, speculative cycle, or snapshot), never per layer.

### Compiler-Enforced Isolation

In the root `Makefile`, `build/sparkles_scheduler.o` and `build/sparkles_server.o` are compiled with **`-Isrc` only** (never `-Isrc/models/*`). Any accidental `#include` of a model-specific header in the serving shell fails to compile immediately.

---

## 2. Repository Layout & Build Conventions

```text
src/
├── core/
│   ├── sm121_primitives.cuh      # Header-only SM121 CUDA PTX/MMA/PDL/load primitives
│   ├── suffix_draft.h            # Header-only zero-VRAM CPU SuffixIndex drafter
│   ├── sparkles_types.h          # SamplingParams, RaggedChunkItem, HealthField
│   ├── sparkles_backend.h        # Coarse-grained per-step SparklesBackend contract
│   ├── sparkles_tokenizer.h      # SparklesTokenizer & SparklesStreamDecoder contracts
│   ├── sparkles_registry.h       # BackendFactory, BackendRegistry, CommonLoadOptions
│   └── sparkles_registry.cpp     # Compile-time enabled backend registration & --arch dispatch
├── sparkles_json.h               # Shared zero-dependency JSON parser/serializer
├── sparkles_jinja.h              # Shared zero-dependency Jinja chat template engine
├── sparkles_scheduler.h          # Model-agnostic scheduler + paged KV / Radix cache
├── sparkles_scheduler.cpp        # Talks ONLY to SparklesBackend*
├── sparkles_server.cpp           # Model-agnostic OpenAI HTTP/SSE server + AsyncSseWorker
└── models/
    └── qwen4/                    # Bespoke Qwen4-35B-A3B SM121 backend
        ├── model.mk              # Modular Makefile fragment (build/models/qwen4/*.o)
        ├── q4gb10_format.h       # Q4GB10 v1 weight container format
        ├── qwen4_config.h        # Qwen4 config & C engine API (aliases core types)
        ├── qwen4_kernels.h       # Pure host kernel launcher declarations
        ├── qwen4_common.cuh      # Re-exports core/sm121_primitives.cuh + Qwen4 RoPE/dot
        ├── qwen4_engine.cu       # Bespoke Qwen4 trunk, CUDA 13.5 SWITCH graphs, paged QSA
        ├── kernels_*.cu          # Modular SM121 kernel TUs (decode/moe/gdn_ple/qsa/prefill_hc/sampler)
        ├── dflash2.{h,cu}        # Bespoke DFlash2 block-8 parallel drafter
        ├── qwen4_bpe.{h,cpp}     # Qwen4Tokenizer : SparklesTokenizer, StreamTextDecoder : SparklesStreamDecoder
        ├── qwen4_unicode_tables.h
        ├── qwen4_tokenizer.h
        ├── qwen4_backend.{h,cpp} # Thin SparklesBackend + BackendFactory adapter
        └── main.cu               # Standalone CLI binary (build/qwen4_engine)
```

### Modular `Makefile` Rules

- Each model owns `src/models/<arch>/model.mk` and compiles its object files into `build/models/<arch>/*.o` so distinct backends can freely name kernel files (`kernels_decode.cu`, `kernels_moe.cu`, etc.) with zero object-file collisions.
- Model backends are toggled at build time via `ENABLE_<ARCH> ?= 1` (e.g., `ENABLE_QWEN4 ?= 1`), appending to:
  - `MODEL_BACKEND_OBJS` (linked into `build/sparkles_server` and `build/test_serving_engine`)
  - `MODEL_REGISTRY_DEPS` (header dependencies for `build/core/sparkles_registry.o`)
  - `MODEL_REGISTRY_DEFS` (`-DSPARKLES_ENABLE_<ARCH>=1` passed to `sparkles_registry.cpp`)
- All existing targets remain 100% backwards-compatible:
  - `make` / `make all` -> `build/qwen4_engine` + `build/sparkles_server`
  - `make server` -> `build/sparkles_server`
  - `make test` -> `build/test_engine_parity`
  - `make test-serving` -> `build/test_serving_engine`
  - `make test-opencode-stress[-quick|-selftest]`
- Kernel compilation flags stay identical across all SM121 backends:
  ```makefile
  -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
  --ptxas-options=--warn-on-local-memory-usage
  ```

---

## 3. Core Interface Contracts

### 3.1 `SparklesBackend` (`src/core/sparkles_backend.h`)

A coarse-grained per-step execution boundary invoked at most once per scheduler tick:

| Group | Methods | Notes |
|---|---|---|
| **Capabilities & Telemetry** | `caps()`, `gpu_allocated_gb()`, `extra_health_fields()` | `BackendCapabilities` advertises `model_arch`, `max_batch`, `max_ctx`, `vocab_size`, `prefill_chunk_cap`, `paged_kv`, `kv_page_tokens` (1..64, e.g. 16 or 32), `kv_pool_pages`, `max_pages_per_seq`, `uses_state_snapshots`, `eos_token_ids`, and speculation caps. `extra_health_fields()` emits typed model-specific `/health` JSON fields without polluting `sparkles_server.cpp`. |
| **Lifecycle** | `warmup_serving_graphs()`, `sync_stream()` | Pre-captures serving CUDA Graphs at boot (`--no-graph` skips warmup). |
| **Slots & Paged KV** | `reset_session()`, `session_pos()`, `set_session_pages()`, `copy_kv_page()` | Scheduler manages logical-to-physical KV page tables, refcounting, and partial-tail copy-on-write (`copy_kv_page`). |
| **State Snapshots** | `alloc_snapshot()`, `free_snapshot()`, `snapshot_bytes()`, `save_snapshot()`, `restore_snapshot()`, `snapshot_has_mtp()`, `snapshot_has_block_spec()` | **Hybrid recurrent models** (like Qwen4 GDN+PLE+QSA) set `uses_state_snapshots = true` and allocate GPU snapshot buffers. **Pure paged-KV Transformers** set `uses_state_snapshots = false`: the scheduler skips GPU snapshot allocation, retains only KV pages per checkpoint, and calls `restore_snapshot(sess, nullptr, restored_pos)` so the backend simply updates `pos[sess] = restored_pos`. |
| **Execution** | `prefill_chunk()`, `prefill_ragged_chunks()`, `decode_batch()` | One virtual call dispatches an entire ragged prefill wave or a full `B`-slot CUDA-Graph decode step. `prefill_ragged_chunks()` has a default sequential fallback to `prefill_chunk()` for rapid bringup. |
| **Speculation (Optional)** | `spec_step_slot0()`, `spec_step_batch(BatchSpecMode, ...)`, `mtp_slot_pos()`, `block_spec_slot_valid()`, `suffix_reset_slot()`, `suffix_observe_slot()` | Opt-in via `BackendCapabilities`. Backends without speculative decoding inherit safe no-op defaults. |

### 3.2 `SparklesTokenizer` & `SparklesStreamDecoder` (`src/core/sparkles_tokenizer.h`)

Decouples `sparkles_server.cpp` from every tokenizer format (Tiktoken, HF `tokenizer.json` BPE, SentencePiece), special token ID, and chat/tool wire protocol:

- **Tokenization**: `load()`, `vocab_size()`, `eos_id()`, `encode()`, `encode_bounded(text, allow_special, max_tokens, out)`, `decode()`, `decode_token_bytes()`, `is_special_token()`.
- **Chat rendering**:
  - `apply_chat_template(messages, opts, max_tokens)` returns `RenderedChat` including canonical `ProtocolBoundary` offsets (so prefix-cache suffix slicing preserves per-segment `allow_special=false` anti-injection guarantees).
  - `annotate_jinja_render(RenderedChat&)` lets the model inspect Jinja-rendered tokens to detect open reasoning state (e.g. trailing `<think>`) and turn-boundary checkpoint offsets (e.g. `<|im_start|>`).
  - `build_completed_turn_visible_key(...)` enables `<think>`-stripped multi-turn prefix cache hits (default returns `""` to disable).
  - `native_chat_template_alias()`, `native_chat_mode_name()`, `is_valid_reasoning_effort()`, `valid_reasoning_efforts_desc()` keep `--chat-template`, `/health`, and OpenAI request validation accurate per model.
- **Streaming decoding**: `create_stream_decoder(StreamDecoderOptions)` returns a `std::unique_ptr<SparklesStreamDecoder>` handling strict RFC 3629 UTF-8 assembly, reasoning separation (`reasoning_content` vs `content`), stop-sequence matching, and model-native incremental tool-call JSON emission.

### 3.3 `BackendFactory` & `BackendRegistry` (`src/core/sparkles_registry.{h,cpp}`)

- `sparkles_server` parses shared serving flags (`--arch`, `--model`, `--host`, `--port`, `--model-name`, `--tokenizer-dir`, `--chat-template`, `--max-batch`, `--max-ctx`, `--prefill-quantum`, `--prefill-chunk`, `--kv-pages`, `--prefix-cache-slots`, `--max-queue`, `--no-paged-kv`, `--no-graph`) and forwards any remaining arguments cleanly to the resolved `BackendFactory`.
- `--arch auto` (default) probes each registered factory's `can_load_model(model_path)` (e.g., `.q4gb10` extension or `Q4GB10` 8-byte header magic for Qwen4). Passing `--arch <name>` selects a backend explicitly.
- `validate_options()` runs before tokenizer or weight loading so typos fail immediately.

---

## 4. Checklist: Bringing Up a New Bespoke Model Backend (Blueprint: `inkling2`)

> **Reusable bootstrap skill:** Follow [`.agents/skills/sparkles-model-bootstrap/SKILL.md`](../.agents/skills/sparkles-model-bootstrap/SKILL.md) for the full five-phase integration, N-way parallel sprint orchestration, and certification workflow. Run `python3 .agents/skills/sparkles-model-bootstrap/scripts/bootstrap_model.py --slug <slug> --display-name "<Name>" --hf-id "<org/model>" --create-branch` to generate the autoresearch branch and starter files.

Use this concrete checklist when starting a separate track for a new model such as **ThinkingMachines Inkling-2-Mini** (`--arch inkling2`). Zero edits are required in `src/sparkles_scheduler.{h,cpp}` or `src/sparkles_server.cpp`.

### Phase 1: Directory & Build Plumbing
1. Create `src/models/inkling2/` with:
   - `inkling2_format.h` (native safetensors/NVFP4/MXFP8 loader or compact container header + magic bytes for `can_load_model()`)
   - `inkling2_config.h` (model hyperparameters, runtime options, C engine API aliasing `sparkles::SamplingParams` / `sparkles::RaggedChunkItem`)
   - `inkling2_kernels.h` (pure host kernel launcher declarations)
   - `inkling2_common.cuh` (`#include "core/sm121_primitives.cuh"` + Inkling-2-specific RoPE/norm/MXFP8 helpers)
   - `kernels_decode.cu`, `kernels_moe.cu`, `kernels_attn.cu`, `kernels_prefill.cu`, `kernels_sampler.cu` (or share a core sampler if identical)
   - `inkling2_engine.cu` (bespoke forward pass, paged KV cache, CUDA Graphs)
   - `inkling2_tokenizer.{h,cpp}` (`Inkling2Tokenizer : public sparkles::SparklesTokenizer`, `Inkling2StreamDecoder : public sparkles::SparklesStreamDecoder`)
   - `inkling2_backend.{h,cpp}` (`Inkling2Backend : public sparkles::SparklesBackend`, `make_inkling2_backend_factory()`)
   - `main.cu` (optional standalone `build/inkling2_engine` CLI for solo bench & logits dumping)
   - `model.mk` (compiles into `build/models/inkling2/*.o`, appends to `MODEL_BACKEND_OBJS`, `MODEL_REGISTRY_DEPS`, `MODEL_REGISTRY_DEFS += -DSPARKLES_ENABLE_INKLING2=1`)
2. Wire into root `Makefile` (3 lines):
   ```makefile
   ENABLE_INKLING2 ?= 1
   ifeq ($(ENABLE_INKLING2),1)
   include src/models/inkling2/model.mk
   endif
   ```
3. Register in `src/core/sparkles_registry.cpp` (4 lines):
   ```cpp
   #ifdef SPARKLES_ENABLE_INKLING2
   #include "models/inkling2/inkling2_backend.h"
   #endif
   // Inside register_builtin_backends():
   #ifdef SPARKLES_ENABLE_INKLING2
   reg.register_factory(make_inkling2_backend_factory());
   #endif
   ```

### Phase 2: Backend Capability Choices (Pure Transformer/MoE Example)
- **Paged KV without recurrent state**: Set `caps_.paged_kv = true`, `caps_.kv_page_tokens = 16` (or `32` / `64`, up to `64`), and `caps_.uses_state_snapshots = false`. Implement `set_session_pages()`, `copy_kv_page()`, and `restore_snapshot(sess, /*snap=*/nullptr, restored_pos)` (which simply sets `pos[sess] = restored_pos`). `SparklesScheduler` immediately provides Radix Tree prefix caching, CoW tail pages, slot affinity, and continuous batching with zero snapshot VRAM overhead.
- **Prefill bringup**: Implement `prefill_chunk()` first; `SparklesBackend::prefill_ragged_chunks()` provides a working sequential fallback until you add a fused ragged super-batch kernel.
- **Speculation**: Start with `has_speculation = false` (all spec hooks default cleanly). Later, reuse `src/core/suffix_draft.h` (`sparkles::SuffixIndex`) or add an Inkling-2-specific drafter and wire `spec_step_slot0()` / `spec_step_batch()`.
- **Telemetry**: Return model-specific `/health` metrics (e.g., `kv_mode`, `mxfp8_dense`, `nvfp4_experts`) from `extra_health_fields()`.

### Phase 3: Verification Gate
1. **Zero warnings / zero spills**: `make clean && make -j4 all build/test_engine_parity build/test_serving_engine` (plus `build/test_inkling2_parity`).
2. **Numerical parity**: Independent FP64 CPU reference & HF BF16 logits comparison (KL / top-1 match).
3. **Tokenizer & chat parity**: Compare `Inkling2Tokenizer` against HF `AutoTokenizer` + `apply_chat_template`.
4. **Live serving verification**: Launch `build/sparkles_server --arch inkling2 --model <path> ...` under `/tmp/qwen4_gpu.lock` and verify `/health` (`"model_arch": "inkling2"`), `/v1/models`, streaming SSE, prefix caching, tool calling, and concurrency via `.agents/skills/verify-sparkles-serving/`.
5. **Cross-model non-regression**: Confirm Qwen4 (`build/test_engine_parity`, `build/test_serving_engine`, and live `sparkles_server --arch qwen4`) stays 100% unchanged in behavior and speed.
