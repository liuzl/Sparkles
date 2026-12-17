# Sparkles

Sparkles is a zero-dependency C++17 and CUDA 13.5 inference engine and HTTP/SSE server for NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). One serving binary (`build/sparkles_server --arch <qwen4|inkling2>`) runs two bespoke SM121 model backends with zero shared hot-path abstractions:

- **Qwen4-35B-A3B (`v1.8.0`)**: 40-layer hybrid Gated DeltaNet and Qwen Sparse Attention MoE, 1M context, 27-layer CUDA vision encoder with 3D M-RoPE, chained DFlash2 and adaptive batched MTP-1..3 speculation, disk-persisted prefix caching, and runtime `.svec` steering.
- **Inkling-2-Mini (Sprint 10C)**: 30B-A3B looped hybrid Sliding-Window and Full Attention MoE (24 physical layers executed as 48 logical layers), 256K+ long context, 23-layer CUDA vision encoder, DSpark NVFP4 speculative drafter with Group-32 FP8 KV cache and permuted ASCII shortlist, and disk-persisted prefix caching.

Links:

- Source code: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized `Q4GB10` checkpoints and quality baselines: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)
- Qwen4 weights and drafter: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Inkling-2-Mini weights: `thinkingmachines/Inkling-2-Mini`

---

## Metrics at a glance on DGX Spark GB10

Measured uncontested on NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 119.6 GiB unified LPDDR5X, `255 to 259 GB/s` DRAM, CUDA 13.5, cuBLASLt 13.10) at `temperature = 0.0` unless noted.

### Qwen4-35B-A3B (`v1.8.0`, canonical `qwen4_recipe_b_plus_h2.q4gb10`, `21.7 GB`)

| Workload | Plain | Speculative (`DFlash2` / `MTP-1..3`) | Reference or notes |
|---|---:|---:|---|
| `c1` decode (`128t` to `400t`) | `81.61` (`81.3%` DRAM) | `155.74` 6-domain mean (`99.64` prose / `130.33` code / `183.07` math / `127.23` multilingual / `268.92` JSON / `125.22` chat, DFlash2); `93.91` to `168.25` adaptive MTP-3 | `+7.5%` 6-domain DFlash2 mean vs `144.92` (`N_TILE=16, K_TILE=256` 1-pass MoE); `52.9` vLLM, `178.7` SGLang, `33.9 to 66.2` `ds4` |
| `c4` concurrent decode | - | `337.70` code / `698.84` JSON (1-pass `B=4` DFlash2); `216` prose / `461` code / `776` JSON (`400t` chained) | Chained 2-step DFlash2 (`B=1..4`) with 1-pass `N_TILE=16` MoE |
| `B=16` / `B=32` long context (`4K` / `8K`, `64t`) | - | `B=16`: `1,242.55` (`4K`) / `1,370.79` (`8K`); `B=32`: `1,809.40` (`4K`) / `1,703.48` (`8K`) agg (`--mtp 3 --draft-vocab 65536`) | `K1`-shared QSA verify (`7` vs `24` launches/layer, `0` extra allocs, `57.38` to `62.57 GB`) |
| `c32` live HTTP/SSE (`256t`) | - | `949.28` avg / `982.17` peak `code_json` (`T=0.0`), `739.28` avg / `743.39` peak `mixed6` (`T=0.0`), `835.02` `code_json` (`T=0.7`) (`--mtp 3 --mtp-adaptive`) | `+11.9%` to `+14.0%` `code_json` and `+6.9%` to `+8.1%` `mixed6` vs `v1.6.0`; `cached=0`, `lazy_graph_captures=0`, `58.76 GB` |
| Prefill (`4K` / `8K` / `32K` / `128K`, mode 1) | `7,534.6` (`7,583.3` warm) / `7,665.1` (`7,698.0` warm) / `7,226.9` / `7,115.1` | - | Opt-in `w4a8`: `7,955.4` (`4K`) / `8,333.0` (`8K`); Redis C `0.77545` (`c1024`) vs HF BF16 `0.77869` |
| `1M` decode (`c1`) and 4-tier OpenCode | `73.6` | `136.9` (live OpenCode `1M`), `24/24` `unittest`, `219/219` valid tools | `4/4` needles PASS (`M9X4V7KP` at `1M`), single zero-flag server, `0` restarts, `0` 5xx |
| Paired quality (`344` items, greedy) | `88.37%` pooled (`304/344`) | HumanEval `95.1%`, GSM8K `95.0%`, MMLU-Pro `77.1%`, IFEval `74.0%` | Exact 110 GB BF16 reference: `86.63%` (`p = 0.3616`, `~20x` faster) |
| Vision ViT (`384x192` / `1024x1024`) | BF16: `6.53` / `83.62 ms`; `--vision-fp8`: `4.07` / `75.02 ms` | `85/85` Mode 3 E2E tokens bit-exact (`--vision-fp8` vs BF16), `12/12` live vision E2E PASS | Opt-in `--vision-fp8` saves `431.2 MB` VRAM (`893.4` to `462.2 MB`); `0.0%` text-only overhead |

### Inkling-2-Mini (Sprint 10C, `30B-A3B` looped MoE, `--kv-fp8 --dense-int8 --dspark-nvfp4`)

| Workload or gate | Measured result | Notes |
|---|---|---|
| `8K` to `256K` long-context needle gate | `12/12` needles PASS | SM121 BF16-TC SWA prefill FA-2 + DSpark Layer-1 Group-32 FP8 KV cache |
| `c32` live concurrency | `959.5` agg / `1,122.6` dec_agg `tok/s` | Batched `K=1..3` DSpark graph saturation + zero-DRAM online-argmax `lm_head` |
| Live `opencode_stress` | `4/4` PASS at `48.69` dec `tok/s` | Zero HTTP 5xx, zero parse failures, `lazy_graph_captures = 0` |
| Disk prefix cache (`--kv-disk-dir`) | Cold `1,434 ms` to warm `364 ms` TTFT (`3.94x`) | Exact greedy parity across cold server restart (`tests/test_inkling2_serving.py`) |
| Multimodal Vision E2E | `100%` PASS (BF16 ViT and `--vision-fp8`) | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, collision safety, `640x640` chunk-split parity (`tests/test_inkling2_vision_e2e.py`) |

### Latency, memory, and startup (Qwen4 `v1.8.0`)

| Metric | Sparkles `v1.8.0` | Baseline or trade-off |
|---|---|---|
| Mixed prefill and decode (`2x58.7K + 4dec`) | `415.6 ms` short TTFT / `297.0 ms` ITL p99 | `-53.3%` TTFT and `-46.2%` ITL p99 (Sarathi piggybacking) |
| GB10 Cortex-X925 P-core affinity (default on) | `c1` TTFT jitter `-11.5%` (`std 3.02` to `2.67 ms`) | `p95 85.72` to `84.53 ms`, `c32 mixed6` `682.9` to `688.0 tok/s` (`--no-pin-pcores` opt-out) |
| Disk prefix cache restart (`--kv-disk-dir`) | `0.51 s` (`32K`) / `1.09 s` (`128K`) TTFT | `7.86x` / `17.33x` faster than cold prefill (`100%` exact) |
| Resident server UMA (`1M` / `32K`, `c32`) | `60.75 GB` / `52.88 GB`, `~3.5 s` warm (`18.3 s` cold) | SGLang `~90 GiB` / `~525 s`, vLLM `~110 s` |
| Low-memory `--ple-disk` (`1M`, `c32`) | `40.28 GB`, `9.02 s` cold boot (`2.03x`) | `-20.47 GB` UMA, `170.7` code DFlash2 (`0.000e+00` logit diff) |

Full cross-engine tables, Qwen4 `v1.8.0` ablations, Inkling-2-Mini Sprint 10C results, and CLI benchmark commands are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Quick start

### 1. Requirements

- NVIDIA DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x GPU
- CUDA Toolkit 13.5 (`/usr/local/cuda-13.5`, cuBLASLt 13.10+) and `g++` (C++17)

### 2. Get the weights

For **Qwen4-35B-A3B**, place the pre-quantized checkpoint, tokenizer files, and DFlash2 drafter under `models/`:

```bash
mkdir -p models
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin --local-dir models
hf download Qwen/Qwen4-35B-A3B --include "tiktoken.model" --include "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

If you downloaded the full BF16 `Qwen/Qwen4-35B-A3B` shards instead of `qwen4_ple_fp8.bin`, run the one-time FP8 PLE pre-bake (`~2.8 s` warm startup afterward), and optionally pack the `Q4VIS1` BF16 vision sidecar (`851.81 MiB`, `333/333` CRC32 verified):

```bash
./build/qwen4_engine --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-dir models/Qwen4-35B-A3B --save-ple-fp8 models/qwen4_ple_fp8.bin

python3 tools/pack_qwen4_vision.py --src models/Qwen4-35B-A3B \
  --out models/qwen4_vision.bin --verify
```

For **Inkling-2-Mini**, place the model directory at `models/Inkling-2-Mini` (or pass `--model <path>`). `build/sparkles_server --arch inkling2` loads the native safetensors, tokenizer, DSpark drafter, and 23-layer vision encoder directly from that directory.

### 3. Build

```bash
make clean && make -j8 all
```

`make all` builds `build/sparkles_server`, `build/qwen4_engine`, and `build/inkling2_engine` (toggle backends with `ENABLE_QWEN4=0` or `ENABLE_INKLING2=0`). Clean builds compile with `0` warnings, `0` `ptxas` local-memory spills, and `0` ABI `CALL.REL` instructions.

### 4. Start serving

Qwen4 builds also support an optional [native Clef-2 decision endpoint](docs/CLEF2.md).
It is disabled by default and requires separate Clef-2 weights.

```bash
# Qwen4-35B-A3B zero-flag universal server: c1..c32, 1K..1M context (60.75 GB UMA)
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10
# Or:
make serve

# Qwen4 low-memory 1M server with persistent disk KV cache (40.28 GB UMA)
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --ple-disk --kv-disk-dir /var/cache/sparkles_kv --kv-disk-max-gb 32 --qwen4-card-defaults

# Qwen4 adaptive batched MTP-3 with auto-gated 64K draft shortlist and opt-in FP8 ViT
./build/sparkles_server --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
  --mtp 3 --mtp-adaptive --draft-vocab auto --vision-fp8

# Inkling-2-Mini production server with FP8 KV, INT8 dense, NVFP4 DSpark, and vision
./build/sparkles_server --arch inkling2 --model models/Inkling-2-Mini \
  --kv-fp8 --dense-int8 --dspark-nvfp4 --kv-disk-dir /var/cache/sparkles_ink2_kv
```

`--arch auto` (default) inspects the `--model` path and selects the matching backend automatically. `sparkles_server` exposes OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`, Anthropic `/v1/messages`, and `/health`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a CUDA warp reduction in 10 lines."}],
    "max_tokens": 256,
    "temperature": 0.0
  }'
```

---

## Core capabilities

- **Unified `-Isrc`-isolated serving shell for multiple models.** Continuous batching, Sarathi-style mixed prefill and decode piggybacking, CoW paged KV caching, 2Q pinned Radix prefix caching, `--kv-disk-dir` persistent `.skv` checkpoints, `epoll`/`eventfd` lock-free SSE streaming, and Cortex-X925 P-core affinity (`src/core/sparkles_cpu_affinity.h`, `--no-pin-pcores` opt-out) serve both `qwen4` and `inkling2` through one coarse-grained `SparklesBackend` boundary.
- **Bespoke SM121a Qwen4-35B-A3B backend.** Uses Block-16 reverse-Cholesky GPTQ NVFP4 (`Recipe B+ H2`), W4A16 BF16 Tensor Core MoE prefill (`--prefill-mode 1`), lazy double-buffered BF16 GDN state commits, `K1`-shared QSA verify (`7` vs `24` launches/layer), chained 2-step DFlash2 (`B=1..4`) with 1-pass `N_TILE=16, K_TILE=256` batched MoE, adaptive batched MTP-1..3 (`B=5..32`) with pre-captured tiled FP8 `lm_head` online argmax, opt-in `--ple-disk`, native 27-layer CUDA ViT with 3D M-RoPE (`--vision-fp8` opt-in), and zero-overhead `.svec` activation steering.
- **Bespoke SM121a Inkling-2-Mini backend.** Runs 24 physical layers looped into 48 logical layers (40 SWA + 8 Full Attention, NVFP4 L0..19 + MXFP8 L20..23 experts) with SM121 BF16-TC SWA prefill FA-2, 48-SM split-K fused `MessageGate`, on-load `--dense-int8` and Group-32 `--kv-fp8`, DSpark NVFP4 speculation with Layer-1 Group-32 FP8 KV cache and permuted ASCII+special shortlist (`--draft-vocab auto`), zero-DRAM online-argmax `lm_head`, and a native 23-layer CUDA ViT (`--vision-fp8` opt-in).
- **OpenAI and Anthropic protocol support.** Serves `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (with `previous_response_id` chaining), and Anthropic `/v1/messages` (streaming SSE, thinking blocks, tool-use deltas, and base64 images via zero-dependency `src/core/sparkles_image.h`).
- **Live Rex telemetry and sanitizer certification.** Monitor concurrent serving (`make test-opencode-stress-rex`) and quality evaluations (`tools/eval_suite.py --rex`) on native multi-pane Rex boards (`tools/rex_board.py`). Releases pass `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`) with `0` errors and `0` leaked bytes.

---

## Quality testing and verification

Sparkles follows a 5-tier QA workflow modeled on `antirez/ds4`. Full instructions and pre-release criteria are in [`docs/TESTING.md`](docs/TESTING.md).

```bash
# Tier 1: Model-free CPU unit tests (no GPU or weights required)
make test-cpu

# Tier 2: CUDA kernel parity and serving unit tests
make test
make test-serving
./build/quant_helper --self-test
./build/test_qwen4_vision
./build/test_dspark_parity

# Tier 3: Compact offline logprob reference vectors (tests/test-vectors/<model>/)
make test-vectors-qwen4
make test-vectors-inkling2

# Tier 4: Curated hard capability eval against a live server
make test-quality-smoke BASE_URL=http://127.0.0.1:8080 ARCH=qwen4
make test-quality-hard  BASE_URL=http://127.0.0.1:8080 ARCH=qwen4

# Tier 5: Live serving, vision, Inkling-2-Mini, and OpenCode stress E2E
python3 tests/test_server_e2e.py
python3 tests/test_protocol_adapters.py
make test-vision ARCH=qwen4
make test-inkling2 INKLING2_MODEL=models/Inkling-2-Mini
make test-opencode-stress-quick-rex
make test-opencode-stress-rex
```

---

## Branch model

- `main`: Production CUDA backends (`qwen4`, `inkling2`), unified `sparkles_server`, shared tools (`tools/`), locked evaluation baselines (`bench/baselines/`), and the 5-tier test suite (`tests/`, `docs/TESTING.md`).
- `autoresearch/qwen4-gb10`: Qwen4-35B-A3B autoresearch protocol (`program.md`), full BF16 oracle and tuning scripts, CompileIQ search report, and full Sprint 1 through 20 experiment ledger.
- `autoresearch/inkling2-gb10`: Inkling-2-Mini autoresearch protocol (`program_inkling2.md`), HF oracle and tuning scripts, long-context benchmark script, and experiment ledger.

---

## Documentation map

| Topic | Document |
|---|---|
| 5-tier QA gate and pre-release testing guide | [`docs/TESTING.md`](docs/TESTING.md) |
| Qwen4 `v1.8.0` and Inkling-2-Mini Sprint 10C benchmarks and CLI recipes | [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) |
| Engine architecture, SM121a kernel overview, and repository map | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Multi-model backend registry and `-Isrc` serving shell contract | [`docs/MULTI_MODEL_ARCHITECTURE.md`](docs/MULTI_MODEL_ARCHITECTURE.md) |
| Locked BF16 versus Sparkles H2 quality baseline (`344` paired + `844` full) | [`docs/quality_baseline_v1_3_1.md`](docs/quality_baseline_v1_3_1.md) |
| Block-16 reverse-Cholesky GPTQ (`H2`) and Coordinate Descent (`H3`) ablations | [`docs/quantization_v2_ablation.md`](docs/quantization_v2_ablation.md), [`docs/quantization_v3_ablation.md`](docs/quantization_v3_ablation.md) |
| Runtime `.svec` activation steering and Pareto search pipeline | [`docs/SVEC_AUTORESEARCH.md`](docs/SVEC_AUTORESEARCH.md) |
| `compute-sanitizer` v1.0 through v1.8.0 certifications | [`docs/compileiq_sanitizer_v1_audit.md`](docs/compileiq_sanitizer_v1_audit.md) |
| Composable native Rex live telemetry boards (`tools/rex_board.py`) | [`.agents/skills/rex-live-board/SKILL.md`](.agents/skills/rex-live-board/SKILL.md) |
| New model integration and autoresearch bootstrap skill | [`.agents/skills/sparkles-model-bootstrap/SKILL.md`](.agents/skills/sparkles-model-bootstrap/SKILL.md) |
| Hugging Face model card | [`docs/HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md) |

---

## License and credits

Licensed under the [MIT License](LICENSE). Built for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0 base weights), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and `thinkingmachines/Inkling-2-Mini`. Informed by hardware roofline methodology, `antirez/ds4` architectural audits and testing workflows, and NVIDIA DGX Spark (`sm_121a`) benchmarking.
