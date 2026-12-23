# Sparkles

Sparkles is a C++17 and CUDA 13.5 inference engine, HTTP/SSE server (`build/sparkles_server`), and C11 monitor CLI (`build/sparkles`) for NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified LPDDR5X). Each backend compiles its own SM121 kernels with no shared hot-path abstractions.

- Source: [`devteapot/Sparkles`](https://github.com/devteapot/Sparkles)
- Pre-quantized Qwen4 checkpoints: [`carlid/Sparkles`](https://huggingface.co/carlid/Sparkles)

## Supported models

- **Qwen4-35B-A3B (`--arch qwen4`).** 40-layer GDN/QSA MoE (21.7 GB NVFP4, 2.675 bpw trellis), 1M VMM KV, 27-layer ViT, DFlash2/DSpark24 Dual-Drafter, MTP, `.svec`. Weights: [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **Inkling-2-Mini (`--arch inkling2`).** 30B-A3B looped hybrid SWA/Full MoE (24 physical, 48 logical layers), native SM121 NVFP4 and MXFP8 prefill, exact 2-stage Q2 greedy `lm_head`, 1M VMM FP8 KV, 23-layer CUDA ViT, adaptive Leviathan DSpark NVFP4. Weights: `thinkingmachines/Inkling-2-Mini`.
- **Mistral 5 Nano and Flash (`--arch m5`).** 95.2B-A6.7B Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and 422B-A24B Flash (`NemotronShortcut`). Sparse MXFP4 experts, MSE-NVFP4 dense default with prefill-only MXFP8 (`--dense-mode fp8` opt-in), Q2/AffQ4 `lm_head`, 1M VMM FP8 KV/DSA (grouped verify, fused LN+MXFP8 `idx_q_proj`), split Q2 MTP (`k=4..7`, `c1..c8`), `K=16/32` suffix big-jump, 30-layer Pixtral ViT (`--vision-fp8`), `.svec` steering.
- **Muse-Glimmer-1.5-30B (`--arch glimmer`).** 52-layer dense hybrid SWA/NoPE transformer (17.4 GB ModelOpt NVFP4), 2-term FA2 and Early-TMA prefill, Q2 greedy `lm_head`, optional `--kv-nvfp4` VMM KV, 50-layer ViT-G/14, Leviathan DFlash-2 NVFP4, suffix. Weights: `meta-models/Muse-Glimmer-1.5-30B-NVFP4`.

## Headline performance on DGX Spark GB10

Measured uncontested on GB10 (`sm_121a`, 48 SMs, 119.6 GiB UMA, CUDA 13.5) at `temperature = 0.0` unless noted. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full sweeps, cross-engine tables, and methodology.

| Model | `c1` decode (tok/s) | Concurrent (tok/s) | Prefill (tok/s) | Memory / load | Quality and context |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B** (Q4GB10 H2) | 81.6 AR; 252.5 code, 148.3 prose, 506.1 struct | c1 179.0, c2 275.1, c4 405.7, c8 492.0; c32 949.3 | 11,057 (8K), 11,360 (32K), 11,157 (128K), 10,909 (256K) | 50.9 GB (1M c32), 8.1 s | 20/20 Fidelity, 32/32 hard, 1M needles |
| **Inkling-2-Mini** (FP8 KV, INT8, DSpark) | 55.8 AR; 112.4 code/JSON, 64.7 prose (109.9/56.4 sampled) | c4 197.0, c8 226.6, c32 959.5 greedy / 478.0 sampled | 5,166 (8K), 4,541 (32K), 2,785 (128K), 2,030 (256K) | 19.6 GB (1M VMM, 79.6 GiB free) | 11/12 smoke (98.8), 12/12 needles (8K to 256K) |
| **Mistral 5 Nano** (NVFP4 + MXFP8) | 68.1 AR (65.0 sampled); serving 102.6 prose, 96.2 code, 149.2 structured (113.8 gm, 201.5 edit) | c1 82.5, c2 128.5, c4 202.9, c8 295.2; c32 960.1 warm | 7,660 (4K), 8,098 (32K), 7,153 (128K), 7,128 (4x128K), 3,080 (1M) | 52.66 GiB CLI / 53.04 GiB server | 12/12 smoke, +0.0084/+0.0069 NLL, 32K (4.65 ms replay)/4x128K/1M |
| **Muse-Glimmer-1.5-30B** (NVFP4, DFlash-2) | 14.8 AR; DFlash-2+suffix 38.5 to 84.6 (63.8 mean) | c1 44.0, c4 69.1, c8 82.7, c16 98.6 | 2,602 (512), 2,457 (4K), 2,001 (32K) | 17.5 GiB (15.7 GiB `--kv-nvfp4`), 5.5 s | 12/12 smoke (56.0), 32K needle, ViT-G/14 |

## Quickstart

### Build

Sparkles requires DGX Spark (`GB10`, `sm_121a`) or Blackwell SM12x, CUDA 13.5, `g++` (C++17), and `gcc` (C11).

```bash
make -j$(nproc) all
make -j$(nproc) all ENABLE_QWEN4=1 ENABLE_INKLING2=0 ENABLE_M5=0 ENABLE_GLIMMER=0
nix build .#sparkles
```

### Get weights

```bash
mkdir -p models
hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin --local-dir models
hf download Qwen/Qwen4-35B-A3B --include "tiktoken.model" --include "*.json" --local-dir models/Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
```

Place Inkling-2-Mini, Mistral 5 Nano, or Muse-Glimmer-1.5-30B safetensors under `models/` and pass that path to `--model`.

### Serve and monitor

`build/sparkles` launches `sparkles_server`, lists live instances, and attaches the terminal monitor (`--arch auto` detects the backend from `--model`).

```bash
./build/sparkles serve --arch m5 --model models/Mistral-5-Nano --port 8080
./build/sparkles top --attach
./build/sparkles ps
./build/sparkles health --json
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Mistral-5-Nano","messages":[{"role":"user","content":"Write a CUDA warp reduction."}],"max_tokens":256,"temperature":0.0}'
```

Endpoints include OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), CPU-only `POST /tokenize`, `/stats`, and `/health`.

## Key capabilities

- **Zero-`-lcuda` VMM KV and disk prefix cache.** `src/core/vmm_slab.h` commits physical KV pages on demand without graph recaptures, paired with CoW paged KV and `--kv-disk-dir` `.skv` caching.
- **Lossless speculative decoding.** Leviathan sampled DFlash2 (`qwen4`, `glimmer`), DSpark NVFP4 (`inkling2`), adaptive MTP (`qwen4`, `m5`), `K=16/32` suffix big-jump (`m5`), and CPU `SuffixIndex`.
- **Native CUDA vision encoders.** 27-layer 3D M-RoPE ViT (`qwen4`), 23-layer ViT (`inkling2`), 30-layer Pixtral ViT (`m5`, `--vision-fp8`), and 50-layer ViT-G/14 (`glimmer`), fed by a C++17 image decoder.
- **OpenAI and Anthropic serving plus `sparkles` CLI.** Pairs Sarathi batching, `epoll`/`eventfd` SSE streaming, tool calling, and GB10 P-core pinning with the pure-C11 `build/sparkles` CLI.
- **Runtime `.svec` steering and Rex telemetry.** Runs rank 1 to 4 `.svec` steering with zero unsteered overhead ([SVEC_AUTORESEARCH.md](docs/SVEC_AUTORESEARCH.md)) and Rex boards (`tools/rex_board.py`).

## Quality and testing

Sparkles validates changes across five tiers. See [TESTING.md](docs/TESTING.md) for Compute Sanitizer rules and release checklists.

Qwen4 builds also support an optional [native Clef-2 decision endpoint](docs/CLEF2.md).
It is disabled by default and requires separate Clef-2 weights.

```bash
make test-cpu && make test-cli                                    # Tier 1: CPU, docs, CLI
make test && make test-serving && make test-m5 && make test-glimmer # Tier 2: CUDA parity
make test-vectors-qwen4 && make test-vectors-inkling2 && make test-vectors-m5 && make test-vectors-glimmer # Tier 3
make test-quality-smoke BASE_URL=http://127.0.0.1:8080 ARCH=glimmer # Tier 4
```

## Branch model

- **`main`.** Production backends (`qwen4`, `inkling2`, `m5`, `glimmer`), `sparkles_server`, `sparkles` CLI, shared tools, locked baselines, and the 5-tier QA suite.
- **`autoresearch/qwen4-gb10`.** Qwen4-35B-A3B protocol, BF16 oracle logs, and ledgers.
- **`autoresearch/inkling2-gb10`.** Inkling-2-Mini protocol, HF oracle scripts, and ledgers.
- **`autoresearch/m5-nano-gb10`.** Mistral 5 Nano protocol, profiling scripts, and `results_m5.tsv`.
- **`autoresearch/glimmer-gb10`.** Muse-Glimmer-1.5-30B protocol, roofline notes, and `results_glimmer.tsv`.

## Documentation map

| Topic | Document |
|---|---|
| Architecture, serving shell, CLI, and file maps | [ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Verified GB10 benchmarks across all models | [BENCHMARKS.md](docs/BENCHMARKS.md) |
| 5-tier QA, UMA-safe `racecheck`, and release checks | [TESTING.md](docs/TESTING.md) |
| Empirical GB10 (`sm_121a`) hardware roofline | [hardware_profile.md](docs/hardware_profile.md) |
| Runtime `.svec` steering and Pareto search | [SVEC_AUTORESEARCH.md](docs/SVEC_AUTORESEARCH.md) |
| Native Rex telemetry boards (`tools/rex_board.py`) | [rex-live-board](.agents/skills/rex-live-board/SKILL.md) |
| New model integration and bootstrap workflow | [sparkles-model-bootstrap](.agents/skills/sparkles-model-bootstrap/SKILL.md) |
| Contributor policy and pull request rules | [CONTRIBUTING.md](CONTRIBUTING.md) |

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request. Sparkles does not accept contributions written, modified, reviewed, or generated with Claude, Claude Code, or any Anthropic model. This policy covers contributor tooling and models only. The server keeps its `/v1/messages` compatibility endpoint.

## License and credits

Licensed under the [MIT License](LICENSE). Built for Qwen4-35B-A3B, Inkling-2-Mini, Mistral 5 Nano, and Muse-Glimmer-1.5-30B, informed by `antirez/ds4` and DGX Spark (`sm_121a`) roofline analysis.
