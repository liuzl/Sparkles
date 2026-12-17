# Hugging Face reference math audit: `{{DISPLAY_NAME}}`

- **Model ID:** `{{HF_ID}}`
- **Architecture slug:** `{{SLUG}}`
- **Speculative module:** `{{SPECULATIVE}}`
- **Multimodal vision:** `{{MULTIMODAL}}`
- **HF `transformers` version and commit SHA:** TBD (fill during Phase 0)
- **Config SHA-256 (`config.json`):** TBD
- **Tokenizer SHA-256:** TBD

Record every exact equation, dtype cast, tensor name, and edge case directly from the Hugging Face modeling file and safetensors index. Never assume standard Llama defaults without checking the source code.

## 1. Architecture hyperparameters (`config.json`)

| Parameter | Exact value | Notes |
|---|---:|---|
| `hidden_size` | TBD | |
| `num_hidden_layers` (physical / logical) | TBD | Note looped or hybrid schedules |
| `vocab_size` (unpadded / padded) | TBD | Note untied vs tied `lm_head` |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | TBD | |
| Attention pattern (full, SWA window, sparse, linear/GDN) | TBD | Record exact layer indices |
| MoE (`num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, shared experts) | TBD | Mark N/A if dense |
| `max_position_embeddings` and RoPE theta / scaling | TBD | |
| Special token IDs (`bos`, `eos`, `pad`, `<think>`, tool tags, image tokens) | TBD | |

## 2. Precision, normalization, and residual math gotchas

Check every item below against the HF modeling code and record the exact formula and accumulation dtype:

1. **RMSNorm weight parameterization.** Plain `w * norm(x)` or `(1.0 + w) * norm(x)`? Exact `eps` value and FP32 accumulation?
2. **QK-Norm and output gates.** Does attention apply per-head QK-Norm (and is it plain `w` or `1 + w`)? Is there an interleaved `[Q, gate]` projection, attention sink, or logit softcap (`tanh(x / cap) * cap`)?
3. **RoPE layout and partial rotation.** Half-split (`rotate_half`) or interleaved pairs? Full `head_dim` or partial `rotary_dim`? 1D RoPE or 3D M-RoPE for multimodal inputs?
4. **Residual stream structure.** Standard `x + sublayer(norm(x))`, Hyper-Connections, Block Attention Residuals, or cross-pass loop message gates? Record exact FP32 versus BF16 cast boundaries.
5. **Short convolutions or linear recurrence (if present).** Exact tap ordering, static versus dynamic weights, bias presence, causal padding, and state dtype (FP32 versus BF16).

## 3. MoE routing and MLP math (if applicable)

1. **Router logits and activation.** Softmax or sigmoid? Top-K before or after activation? Router bias or auxiliary-loss-free score correction?
2. **Weight renormalization and scaling.** Are top-K weights renormalized to sum to 1? Is there a `routed_scaling_factor`?
3. **MLP activation and gating.** Standard SwiGLU (`silu(gate) * up`), softcapped SwiGLU, GeGLU, or ReLU squared? Note interleaved `w13` versus split `gate_proj` / `up_proj` weight layout in safetensors.
4. **Shipped weight quantization format.** Native BF16, NVFP4 (block-16 UE4M3 plus global tensor scale), MXFP8 (block-32 UE8M0), or FP8 per-tensor/per-block? Verify scale tensor names and swizzle layouts.

## 4. Tokenizer, chat template, and protocol rules

- **Tokenizer backend:** Tiktoken, HF `tokenizer.json` BPE, or SentencePiece?
- **Exact non-thinking prompt format** (must match `tests/test_logprob_vectors.py` `render_prompt_for_arch("{{SLUG}}")`):
  ```text
  TBD
  ```
- **Thinking separation tags:** exact open and close tags and default state when reasoning effort is `off` versus `on`.
- **Tool-calling format:** exact wrapper tags, argument JSON format, and stop token IDs.
- **Multi-turn `<think>` stripping rule:** confirm whether completed-turn visible-key prefix caching applies.

## 5. Speculative drafter and multimodal notes

- **Speculative drafter (`{{SPECULATIVE}}`):** checkpoint path, hidden-state tap layers, draft block size, KV cache layout, and EOS boundary rules.
- **Vision encoder (`{{MULTIMODAL}}`):** image resize and patch-merge rules, vision normalization mean/std, spatial merge factor, `image_token_id`, and projector layer names.

## 6. Layer-by-layer parity verification log

Use `FP32_exact` layer probes (`--debug-layers`) to confirm bit-exact math before any optimization:

| Checkpoint | Max abs diff vs HF | L2 rel diff | MoE top-K match | Status |
|---|---:|---:|---:|---|
| Token embedding | TBD | TBD | N/A | PENDING |
| Layer 0 attention out | TBD | TBD | N/A | PENDING |
| Layer 0 MLP / MoE out | TBD | TBD | TBD | PENDING |
| Final hidden state | TBD | TBD | TBD | PENDING |
| Final logits (4-prompt KL / top-1) | TBD | TBD | TBD | PENDING |
