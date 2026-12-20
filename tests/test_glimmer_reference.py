#!/usr/bin/env python3
"""
Pure-CPU PyTorch Reference Generator & Oracle for Muse-Glimmer-1.5-30B (`--arch glimmer`).

Strictly CPU-only (sets no CUDA calls, creates all tensors on CPU, safe with
CUDA_VISIBLE_DEVICES=""). Generates tiny deterministic 4-layer
`MuseGlimmerForConditionalGeneration` checkpoints in BOTH:
  - `<out_dir>/bf16_ckpt/`  (BF16 safetensors + config.json + generation_config.json)
  - `<out_dir>/nvfp4_ckpt/` (ModelOpt NVFP4 safetensors: U8 packed E2M1 + F8_E4M3
    block-16 weight_scale + F32 weight_scale_2 = amax / 2688.0 shared across fused
    [q, k, v, gate] and [gate, up], BF16 norms, NVFP4 embed_tokens & lm_head,
    config.json + generation_config.json + hf_quant_config.json)

Runs the EXACT `MuseGlimmerTextModel` + `lm_head` forward pass in FP32 (using exact
dequantized NVFP4 weights for the NVFP4 reference) on a deterministic 14-token prompt
(exceeding sliding_window=8 so pos >= W wraparound is exercised) plus 4 greedy decode
steps (crossing the 16-token KV page boundary), and writes:
  - `<out_dir>/bf16_ref_logits.bin`      (FP32 [seq_len, V])
  - `<out_dir>/bf16_ref_greedy.json`     (prompt_ids, greedy_ids, prompt_top1, ...)
  - `<out_dir>/bf16_ref_layer_stats.json` (per-layer L2/RMS/max_abs/head4 stats)
  - `<out_dir>/nvfp4_ref_logits.bin`     (FP32 [seq_len, V])
  - `<out_dir>/nvfp4_ref_greedy.json`
  - `<out_dir>/nvfp4_ref_layer_stats.json`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

# Force CPU-only execution before importing torch so no GPU context is ever touched.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
import torch.nn.functional as F

# Tiny deterministic Muse-Glimmer architecture matching all 30B structural invariants
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 512
NUM_LAYERS = 4
NUM_ATTN_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = 128
VOCAB_SIZE = 512
SLIDING_WINDOW = 8
MAX_POSITION_EMBEDDINGS = 4096
ROPE_THETA = 500000.0
RMS_NORM_EPS = 1.0e-5
POST_NORM_EPS = 1.0e-8
QK_SCALE_FACTOR = 3.87
OUTPUT_MULTIPLIER = 0.19611613513818404
FINAL_LOGIT_SOFTCAPPING = 20.0

BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
EOT_TOKEN_ID = 2
EOM_TOKEN_ID = 3
PAD_TOKEN_ID = 4
VIDEO_TOKEN_ID = 5
IMAGE_TOKEN_ID = 6

LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]
LAYER_ROPE_THETA = [ROPE_THETA, ROPE_THETA, ROPE_THETA, 0.0]

# Length 14 (> W=8 so pos >= W sliding window wraparound is exercised; +4 decode -> pos 17 > 16 KV page)
DEFAULT_PROMPT_IDS = [0, 17, 42, 105, 231, 88, 319, 12, 404, 67, 255, 193, 350, 73]
DEFAULT_DECODE_STEPS = 4

# Exact IEEE/PTX E2M1 magnitude lookup table (codes 0..7; bit 3 is sign)
E2M1_MAGS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
# Exact E2M1 16-entry signed decode table (0..7 positive, 8..15 negative)
E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
NVFP4_GLOBAL_SCALE_DIV = 2688.0  # 6.0 (max E2M1) * 448.0 (max E4M3FN)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Pure-Python safetensors writer (zero external safetensors dependency required)."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    blobs: list[bytes] = []
    for name in sorted(tensors.keys()):
        dtype_str, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with ASCII spaces for clean mmap alignment
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in blobs:
            f.write(blob)


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    bf = t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return bytes(bf.view(torch.uint16).reshape(-1).numpy().tobytes()) if _has_numpy() else _bf16_tensor_bytes_pure(bf)


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except Exception:
        return False


def _bf16_tensor_bytes_pure(bf: torch.Tensor) -> bytes:
    vals = bf.view(torch.int16).reshape(-1).tolist()
    return struct.pack(f"<{len(vals)}h", *vals)


def tensor_to_u8_bytes(t: torch.Tensor) -> bytes:
    u = t.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    if _has_numpy():
        return bytes(u.reshape(-1).numpy().tobytes())
    return bytes(u.reshape(-1).tolist())


def scalar_f32_bytes(v: float) -> bytes:
    return struct.pack("<f", float(v))


def build_config_json(is_nvfp4: bool = False) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "tie_word_embeddings": False,
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": [EOS_TOKEN_ID, EOT_TOKEN_ID],
        "eom_token_id": EOM_TOKEN_ID,
        "eot_token_id": EOT_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": INTERMEDIATE_SIZE,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": NUM_ATTN_HEADS,
            "num_key_value_heads": NUM_KV_HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB_SIZE,
            "max_position_embeddings": MAX_POSITION_EMBEDDINGS,
            "sliding_window": SLIDING_WINDOW,
            "attention_bias": False,
            "tie_word_embeddings": False,
            "hidden_activation": "silu",
            "rms_norm_eps": RMS_NORM_EPS,
            "post_norm_eps": POST_NORM_EPS,
            "qk_scale_factor": QK_SCALE_FACTOR,
            "output_multiplier": OUTPUT_MULTIPLIER,
            "final_logit_softcapping": FINAL_LOGIT_SOFTCAPPING,
            "rope_theta": ROPE_THETA,
            "layer_types": list(LAYER_TYPES),
            "layer_rope_theta": list(LAYER_ROPE_THETA),
            "bos_token_id": BOS_TOKEN_ID,
            "eos_token_id": [EOS_TOKEN_ID, EOT_TOKEN_ID],
            "eom_token_id": EOM_TOKEN_ID,
            "eot_token_id": EOT_TOKEN_ID,
            "pad_token_id": PAD_TOKEN_ID,
        },
    }
    if is_nvfp4:
        cfg["quantization_config"] = {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4",
            "group_size": 16,
            "exclude_modules": ["*norm*", "*vision*"],
        }
    return cfg


def build_generation_config_json() -> dict[str, Any]:
    return {
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": [EOS_TOKEN_ID, EOT_TOKEN_ID],
        "pad_token_id": PAD_TOKEN_ID,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
    }


def build_hf_quant_config_json() -> dict[str, Any]:
    return {
        "producer": {
            "name": "modelopt",
            "version": "0.27.0",
        },
        "quantization": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": ["*norm*", "*vision*"],
        },
    }


def quantize_tensor_nvfp4(
    w_f32: torch.Tensor,
    shared_scale_2: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """
    Quantize a 2D [rows, cols] FP32 tensor (cols % 16 == 0) into exact ModelOpt NVFP4:
      - packed_u8:  [rows, cols // 2] uint8 (low nibble = even col, high nibble = odd col)
      - scale_u8:   [rows, cols // 16] uint8 raw bytes of float8_e4m3fn block-16 scales
      - scale_2:    float32 scalar (amax / 2688.0, optionally shared across fused projections)
      - deq_f32:    [rows, cols] exact FP32 dequantized tensor matching SM121 CUDA kernels
    """
    assert w_f32.ndim == 2
    rows, cols = w_f32.shape
    assert cols % 16 == 0, f"NVFP4 requires cols % 16 == 0, got {cols}"

    w = w_f32.detach().to(device="cpu", dtype=torch.float32)
    if shared_scale_2 is None:
        amax = float(w.abs().max().item())
        scale_2 = float(torch.tensor(max(amax, 1.0e-12) / NVFP4_GLOBAL_SCALE_DIV, dtype=torch.float32).item())
    else:
        scale_2 = float(torch.tensor(max(shared_scale_2, 1.0e-12), dtype=torch.float32).item())

    blocks = w.reshape(rows, cols // 16, 16)
    blk_amax = blocks.abs().amax(dim=-1)  # [rows, cols // 16]
    raw_sc = (blk_amax / (6.0 * scale_2)).clamp(min=0.0, max=448.0)
    sc_e4m3 = raw_sc.to(torch.float8_e4m3fn)
    sc_u8 = sc_e4m3.view(torch.uint8).contiguous()
    sc_f32 = sc_e4m3.to(torch.float32)  # exact E4M3FN decode

    eff_sc = (sc_f32 * scale_2).unsqueeze(-1)  # [rows, cols // 16, 1]
    safe_eff = torch.where(eff_sc > 0.0, eff_sc, torch.ones_like(eff_sc))
    scaled = torch.where(eff_sc > 0.0, blocks / safe_eff, torch.zeros_like(blocks))

    # Nearest E2M1 magnitude code (0..7) + sign bit (bit 3)
    signs = (scaled < 0.0).to(torch.uint8)
    abs_s = scaled.abs().clamp(max=6.0)
    # Distance to the 8 representable E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    diffs = (abs_s.unsqueeze(-1) - E2M1_MAGS).abs()
    mag_code = diffs.argmin(dim=-1).to(torch.uint8)
    # Avoid negative zero nibble for cleanliness
    signs = torch.where(mag_code == 0, torch.zeros_like(signs), signs)
    nibbles = ((signs << 3) | mag_code).reshape(rows, cols)

    # Pack two 4-bit nibbles per byte: low nibble = even index, high nibble = odd index
    lo = nibbles[:, 0::2]
    hi = nibbles[:, 1::2]
    packed_u8 = (lo | (hi << 4)).contiguous()

    # Exact dequantization matching SM121 cvt.rn.bf16x2.e2m1x2 * e4m3_to_f32 * scale_2
    deq_f32 = dequantize_nvfp4(packed_u8, sc_u8, scale_2)
    return packed_u8, sc_u8, scale_2, deq_f32


def dequantize_nvfp4(packed_u8: torch.Tensor, scale_u8: torch.Tensor, scale_2: float) -> torch.Tensor:
    """Exact FP32 dequantization of ModelOpt NVFP4 (U8 packed E2M1 + F8_E4M3 + F32 scale_2)."""
    rows, half_cols = packed_u8.shape
    cols = half_cols * 2
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    nibbles = torch.empty((rows, cols), dtype=torch.long)
    nibbles[:, 0::2] = lo
    nibbles[:, 1::2] = hi

    vals = E2M1_LUT[nibbles].reshape(rows, cols // 16, 16)
    sc_f32 = scale_u8.view(torch.float8_e4m3fn).to(torch.float32)
    eff = (sc_f32 * float(torch.tensor(scale_2, dtype=torch.float32).item())).unsqueeze(-1)
    return (vals * eff).reshape(rows, cols).contiguous()


def init_bf16_weights(seed: int) -> dict[str, torch.Tensor]:
    """Generate deterministic BF16-rounded FP32 weights for the 4-layer synthetic Muse-Glimmer model."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def rand_bf16(shape: tuple[int, ...], std: float) -> torch.Tensor:
        t = torch.randn(shape, generator=gen, dtype=torch.float32) * std
        return t.to(torch.bfloat16).to(torch.float32)

    def centered_norm_bf16(dim: int, offset: float = 0.0) -> torch.Tensor:
        # CenteredRMSNorm uses (1.0 + w); non-zero offset tests (1+w) vs plain w semantics
        # while keeping 4-layer residual branch gain well-conditioned for tight BF16 parity.
        t = offset + torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.05
        return t.to(torch.bfloat16).to(torch.float32)

    def standard_norm_bf16(dim: int) -> torch.Tensor:
        # Final MuseGlimmerRMSNorm uses plain w (NOT 1.0 + w), so w centered near 1.0 catches any 1+w bug!
        t = 1.0 + torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.05
        return t.to(torch.bfloat16).to(torch.float32)

    lm = "model.language_model."
    q_dim = NUM_ATTN_HEADS * HEAD_DIM
    kv_dim = NUM_KV_HEADS * HEAD_DIM
    w: dict[str, torch.Tensor] = {}

    embed_w = rand_bf16((VOCAB_SIZE, HIDDEN_SIZE), 0.12)
    w[lm + "embed_tokens.weight"] = embed_w
    w[lm + "norm.weight"] = standard_norm_bf16(HIDDEN_SIZE)
    # Untied lm_head with mild shifted-bigram correlation (like a real trained LM) so every
    # position has a crisp, unambiguous top-1 margin far above BF16 rounding noise while
    # remaining completely untied and sensitive to every attention/MLP/norm/softcap term.
    lm_head_w = rand_bf16((VOCAB_SIZE, HIDDEN_SIZE), 0.11) + 0.55 * torch.roll(embed_w, shifts=7, dims=0)
    w["lm_head.weight"] = lm_head_w.to(torch.bfloat16).to(torch.float32)

    for l in range(NUM_LAYERS):
        lp = f"{lm}layers.{l}."
        w[lp + "input_layernorm.weight"] = centered_norm_bf16(HIDDEN_SIZE, offset=0.0)
        w[lp + "post_attention_layernorm.weight"] = centered_norm_bf16(HIDDEN_SIZE, offset=-0.65)
        w[lp + "pre_feedforward_layernorm.weight"] = centered_norm_bf16(HIDDEN_SIZE, offset=0.0)
        w[lp + "post_feedforward_layernorm.weight"] = centered_norm_bf16(HIDDEN_SIZE, offset=-0.65)

        w[lp + "self_attn.q_proj.weight"] = rand_bf16((q_dim, HIDDEN_SIZE), 0.08)
        w[lp + "self_attn.k_proj.weight"] = rand_bf16((kv_dim, HIDDEN_SIZE), 0.08)
        w[lp + "self_attn.v_proj.weight"] = rand_bf16((kv_dim, HIDDEN_SIZE), 0.08)
        w[lp + "self_attn.gate_proj.weight"] = rand_bf16((q_dim, HIDDEN_SIZE), 0.08)
        w[lp + "self_attn.o_proj.weight"] = rand_bf16((HIDDEN_SIZE, q_dim), 0.08)

        w[lp + "mlp.gate_proj.weight"] = rand_bf16((INTERMEDIATE_SIZE, HIDDEN_SIZE), 0.07)
        w[lp + "mlp.up_proj.weight"] = rand_bf16((INTERMEDIATE_SIZE, HIDDEN_SIZE), 0.07)
        w[lp + "mlp.down_proj.weight"] = rand_bf16((HIDDEN_SIZE, INTERMEDIATE_SIZE), 0.07)

    return w


def save_bf16_checkpoint(ckpt_dir: Path, weights: dict[str, torch.Tensor]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(build_config_json(is_nvfp4=False), f, indent=2)
    with open(ckpt_dir / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump(build_generation_config_json(), f, indent=2)

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    for name, t in weights.items():
        tensors[name] = ("BF16", list(t.shape), tensor_to_bf16_bytes(t))
    write_safetensors(ckpt_dir / "model.safetensors", tensors)


def build_and_save_nvfp4_checkpoint(
    ckpt_dir: Path,
    bf16_weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """
    Quantize bf16_weights to exact ModelOpt NVFP4 format and write `<ckpt_dir>/`:
      - BF16 norms (input/post_attn/pre_ffn/post_ffn/final)
      - NVFP4 embed_tokens & lm_head
      - NVFP4 attention & MLP linears with shared weight_scale_2 = amax / 2688.0
        across fused [q_proj, k_proj, v_proj, gate_proj] and fused [mlp.gate_proj, mlp.up_proj]
    Returns the exact FP32 dequantized weight dictionary for the FP32 reference forward pass.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(build_config_json(is_nvfp4=True), f, indent=2)
    with open(ckpt_dir / "generation_config.json", "w", encoding="utf-8") as f:
        json.dump(build_generation_config_json(), f, indent=2)
    with open(ckpt_dir / "hf_quant_config.json", "w", encoding="utf-8") as f:
        json.dump(build_hf_quant_config_json(), f, indent=2)

    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    deq_weights: dict[str, torch.Tensor] = {}

    def add_bf16(name: str) -> None:
        t = bf16_weights[name]
        tensors[name] = ("BF16", list(t.shape), tensor_to_bf16_bytes(t))
        deq_weights[name] = t.clone()

    def add_nvfp4_group(prefixes: list[str]) -> None:
        group_amax = max(float(bf16_weights[p + ".weight"].abs().max().item()) for p in prefixes)
        shared_s2 = float(
            torch.tensor(max(group_amax, 1.0e-12) / NVFP4_GLOBAL_SCALE_DIV, dtype=torch.float32).item()
        )
        for p in prefixes:
            w = bf16_weights[p + ".weight"]
            pk, sc, s2, deq = quantize_tensor_nvfp4(w, shared_scale_2=shared_s2)
            tensors[p + ".weight"] = ("U8", list(pk.shape), tensor_to_u8_bytes(pk))
            tensors[p + ".weight_scale"] = ("F8_E4M3", list(sc.shape), tensor_to_u8_bytes(sc))
            tensors[p + ".weight_scale_2"] = ("F32", [], scalar_f32_bytes(s2))
            deq_weights[p + ".weight"] = deq

    lm = "model.language_model."
    add_bf16(lm + "norm.weight")
    add_nvfp4_group([lm + "embed_tokens"])
    add_nvfp4_group(["lm_head"])

    for l in range(NUM_LAYERS):
        lp = f"{lm}layers.{l}."
        add_bf16(lp + "input_layernorm.weight")
        add_bf16(lp + "post_attention_layernorm.weight")
        add_bf16(lp + "pre_feedforward_layernorm.weight")
        add_bf16(lp + "post_feedforward_layernorm.weight")

        # Shared weight_scale_2 across fused [q, k, v, gate] and fused [gate, up]
        add_nvfp4_group(
            [
                lp + "self_attn.q_proj",
                lp + "self_attn.k_proj",
                lp + "self_attn.v_proj",
                lp + "self_attn.gate_proj",
            ]
        )
        add_nvfp4_group([lp + "self_attn.o_proj"])
        add_nvfp4_group([lp + "mlp.gate_proj", lp + "mlp.up_proj"])
        add_nvfp4_group([lp + "mlp.down_proj"])

    write_safetensors(ckpt_dir / "model.safetensors", tensors)
    return deq_weights


def _row_stats(x_last: torch.Tensor) -> dict[str, Any]:
    v = x_last.to(torch.float64)
    l2 = float(torch.linalg.vector_norm(v).item())
    rms = float(math.sqrt(float(torch.mean(v * v).item())))
    max_abs = float(v.abs().max().item())
    head4 = [round(float(v[i].item()), 6) for i in range(min(4, v.numel()))]
    return {"l2": round(l2, 6), "rms": round(rms, 6), "max_abs": round(max_abs, 6), "head4": head4}


def rmsnorm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(ms + eps)


def rmsnorm_standard(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(ms + eps)) * weight


def rmsnorm_centered(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    return (x * torch.rsqrt(ms + eps)) * (1.0 + weight)


def apply_rope_half_split(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """
    Exact half-split rotate_half RoPE over head_dim D:
      x: [S, H, D] float32, positions: [S] int64/float64
    """
    d = x.shape[-1]
    half = d // 2
    idx = torch.arange(0, half, dtype=torch.float64)
    inv_freq = 1.0 / (float(theta) ** (2.0 * idx / float(d)))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, D/2]
    cos = torch.cos(angles).to(torch.float32).unsqueeze(1)  # [S, 1, D/2]
    sin = torch.sin(angles).to(torch.float32).unsqueeze(1)
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def forward_glimmer_fp32(
    weights: dict[str, torch.Tensor],
    token_ids: list[int],
    collect_stats: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """
    Exact FP32 forward pass of MuseGlimmerTextModel + lm_head on CPU.
    Returns (logits [S, V] float32, optional layer_stats list).
    """
    lm = "model.language_model."
    S = len(token_ids)
    toks = torch.tensor(token_ids, dtype=torch.long)
    positions = torch.arange(S, dtype=torch.long)
    stats: list[dict[str, Any]] = []

    # 1. MuseGlimmerTextNormedEmbedding (weightless RMSNorm, eps=1e-5, NO sqrt(H))
    raw_emb = weights[lm + "embed_tokens.weight"][toks]  # [S, H]
    x = rmsnorm_weightless(raw_emb, RMS_NORM_EPS)
    if collect_stats:
        stats.append({"layer": -1, "tag": "embed_normed", **_row_stats(x[-1])})

    gqa_groups = NUM_ATTN_HEADS // NUM_KV_HEADS
    sdpa_scale = 1.0 / math.sqrt(float(HEAD_DIM))

    # Precompute causal full & sliding window attention masks [S, S]
    q_idx = positions.unsqueeze(1)  # [S, 1]
    k_idx = positions.unsqueeze(0)  # [1, S]
    full_mask = k_idx <= q_idx
    swa_mask = (k_idx <= q_idx) & ((q_idx - k_idx) < SLIDING_WINDOW)

    # 2. 4 Decoder layers (3 SWA RoPE + 1 Full NoPE)
    for l in range(NUM_LAYERS):
        lp = f"{lm}layers.{l}."
        is_full = LAYER_TYPES[l] == "full_attention"
        theta = LAYER_ROPE_THETA[l]

        # 2a. Pre-attention CenteredRMSNorm (1 + w, eps=1e-5)
        r1 = x
        x_norm = rmsnorm_centered(r1, weights[lp + "input_layernorm.weight"], RMS_NORM_EPS)

        # 2b. Q, K, V, Gate linear projections
        q = F.linear(x_norm, weights[lp + "self_attn.q_proj.weight"]).view(S, NUM_ATTN_HEADS, HEAD_DIM)
        k = F.linear(x_norm, weights[lp + "self_attn.k_proj.weight"]).view(S, NUM_KV_HEADS, HEAD_DIM)
        v = F.linear(x_norm, weights[lp + "self_attn.v_proj.weight"]).view(S, NUM_KV_HEADS, HEAD_DIM)
        g = F.linear(x_norm, weights[lp + "self_attn.gate_proj.weight"])  # [S, Hq * D]

        # 2c. Weightless QK-Norm + asymmetric Q-only qk_scale_factor=3.87
        q = rmsnorm_weightless(q, RMS_NORM_EPS) * QK_SCALE_FACTOR
        k = rmsnorm_weightless(k, RMS_NORM_EPS)

        # 2d. RoPE (SWA layers) / NoPE (Full layer 3)
        if theta > 0.0:
            q = apply_rope_half_split(q, positions, theta)
            k = apply_rope_half_split(k, positions, theta)

        # 2e. GQA causal / sliding-window attention
        k_rep = k.repeat_interleave(gqa_groups, dim=1)  # [S, Hq, D]
        v_rep = v.repeat_interleave(gqa_groups, dim=1)
        # [Hq, S, D] @ [Hq, D, S] -> [Hq, S, S]
        scores = torch.matmul(q.transpose(0, 1), k_rep.transpose(0, 1).transpose(-2, -1)) * sdpa_scale
        mask = full_mask if is_full else swa_mask
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_rep.transpose(0, 1)).transpose(0, 1).contiguous().view(S, -1)

        # 2f. Attention output sigmoid gate * o_proj + post-attention CenteredRMSNorm (eps=1e-8) + residual
        attn_gated = attn_out * torch.sigmoid(g)
        o = F.linear(attn_gated, weights[lp + "self_attn.o_proj.weight"])
        x = r1 + rmsnorm_centered(o, weights[lp + "post_attention_layernorm.weight"], POST_NORM_EPS)
        if collect_stats:
            tag = "after_full_attn" if is_full else "after_swa_attn"
            stats.append({"layer": l, "tag": tag, **_row_stats(x[-1])})

        # 2g. Pre-FFN CenteredRMSNorm (1 + w, eps=1e-5) + dense SwiGLU + post-FFN CenteredRMSNorm (eps=1e-8)
        r2 = x
        h = rmsnorm_centered(r2, weights[lp + "pre_feedforward_layernorm.weight"], RMS_NORM_EPS)
        mlp_gate = F.linear(h, weights[lp + "mlp.gate_proj.weight"])
        mlp_up = F.linear(h, weights[lp + "mlp.up_proj.weight"])
        mlp_act = F.silu(mlp_gate) * mlp_up
        m = F.linear(mlp_act, weights[lp + "mlp.down_proj.weight"])
        x = r2 + rmsnorm_centered(m, weights[lp + "post_feedforward_layernorm.weight"], POST_NORM_EPS)
        if collect_stats:
            stats.append({"layer": l, "tag": "after_mlp", **_row_stats(x[-1])})

    # 3. Final StandardRMSNorm (plain w, NOT 1 + w!, eps=1e-5)
    h_final = rmsnorm_standard(x, weights[lm + "norm.weight"], RMS_NORM_EPS)
    if collect_stats:
        stats.append({"layer": NUM_LAYERS, "tag": "final_norm", **_row_stats(h_final[-1])})

    # 4. Untied LM head + output_multiplier + final_logit_softcapping (20.0 * tanh(z / 20.0))
    logits = F.linear(h_final, weights["lm_head.weight"])
    logits = logits * OUTPUT_MULTIPLIER
    logits = FINAL_LOGIT_SOFTCAPPING * torch.tanh(logits / FINAL_LOGIT_SOFTCAPPING)
    return logits, stats


def run_reference_and_save(
    out_dir: Path,
    prefix: str,
    weights: dict[str, torch.Tensor],
    prompt_ids: list[int],
    decode_steps: int,
) -> dict[str, Any]:
    """Run FP32 reference on prompt_ids + greedy decode_steps and save bin/json artifacts."""
    prompt_logits, layer_stats = forward_glimmer_fp32(weights, prompt_ids, collect_stats=True)
    assert prompt_logits.shape == (len(prompt_ids), VOCAB_SIZE)
    assert torch.isfinite(prompt_logits).all().item(), f"Non-finite reference logits for {prefix}"

    # Write FP32 [seq_len, V] binary logits
    logits_bin = out_dir / f"{prefix}_ref_logits.bin"
    flat = prompt_logits.to(torch.float32).contiguous().reshape(-1)
    if _has_numpy():
        logits_bin.write_bytes(flat.numpy().tobytes())
    else:
        vals = flat.tolist()
        logits_bin.write_bytes(struct.pack(f"<{len(vals)}f", *vals))

    prompt_top1 = [int(x) for x in prompt_logits.argmax(dim=-1).tolist()]

    # Greedy rollout: first token comes from prompt_logits[-1], followed by decode_steps more tokens
    seq = list(prompt_ids)
    first_tok = prompt_top1[-1]
    greedy_tokens = [first_tok]
    seq.append(first_tok)
    for _ in range(decode_steps):
        step_logits, _ = forward_glimmer_fp32(weights, seq, collect_stats=False)
        next_tok = int(step_logits[-1].argmax(dim=-1).item())
        greedy_tokens.append(next_tok)
        seq.append(next_tok)

    greedy_doc = {
        "variant": prefix,
        "hidden_size": HIDDEN_SIZE,
        "intermediate_size": INTERMEDIATE_SIZE,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NUM_ATTN_HEADS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB_SIZE,
        "sliding_window": SLIDING_WINDOW,
        "prompt_ids": list(prompt_ids),
        "prompt_top1": prompt_top1,
        "first_token_from_prefill": first_tok,
        "decode_tokens": greedy_tokens[1:],
        "greedy_tokens": greedy_tokens,
        "last_logit_max": round(float(prompt_logits[-1].max().item()), 6),
        "last_logit_min": round(float(prompt_logits[-1].min().item()), 6),
    }
    with open(out_dir / f"{prefix}_ref_greedy.json", "w", encoding="utf-8") as f:
        json.dump(greedy_doc, f, indent=2)

    stats_doc = {
        "variant": prefix,
        "prompt_len": len(prompt_ids),
        "layers": layer_stats,
    }
    with open(out_dir / f"{prefix}_ref_layer_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_doc, f, indent=2)

    return greedy_doc


def generate_all(out_dir: Path, seed: int = 1234, decode_steps: int = DEFAULT_DECODE_STEPS) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    bf16_weights = init_bf16_weights(seed)
    save_bf16_checkpoint(out_dir / "bf16_ckpt", bf16_weights)
    nvfp4_deq_weights = build_and_save_nvfp4_checkpoint(out_dir / "nvfp4_ckpt", bf16_weights)

    bf16_doc = run_reference_and_save(
        out_dir, "bf16", bf16_weights, DEFAULT_PROMPT_IDS, decode_steps
    )
    nvfp4_doc = run_reference_and_save(
        out_dir, "nvfp4", nvfp4_deq_weights, DEFAULT_PROMPT_IDS, decode_steps
    )
    return {"bf16": bf16_doc, "nvfp4": nvfp4_doc}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Generate synthetic BF16 + ModelOpt NVFP4 Muse-Glimmer checkpoints and CPU FP32 reference logits."
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints and reference files")
    ap.add_argument("--seed", type=int, default=1234, help="Deterministic RNG seed (default: 1234)")
    ap.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS, help="Greedy decode steps (default: 4)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = generate_all(args.out_dir, seed=args.seed, decode_steps=args.decode_steps)
    print(
        f"[test_glimmer_reference] generated BF16 + NVFP4 checkpoints in {args.out_dir}\n"
        f"  BF16  prompt_len={len(DEFAULT_PROMPT_IDS)} greedy={summary['bf16']['greedy_tokens']}\n"
        f"  NVFP4 prompt_len={len(DEFAULT_PROMPT_IDS)} greedy={summary['nvfp4']['greedy_tokens']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
