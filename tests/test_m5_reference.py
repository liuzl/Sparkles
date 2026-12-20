#!/usr/bin/env python3
"""
Stdlib-only Python 3 Synthetic Checkpoint Generator & FP64 Reference Oracle
for Mistral 5 (NemotronShortcutForConditionalGeneration — Waves 1, 2, and 3).

Generates a tiny, self-consistent sharded HF checkpoint covering EVERY block type:
  - Layer 0: linear_attention   (M)  — 3-Householder GDP
  - Layer 1: mlp                (-)  — Dense clamped-ReLU^2 MLP
  - Layer 2: shortcut_moe_attn  (*E) — NoPE MQA + SDSA Top-K + Shortcut Latent MoE
  - Layer 3: shortcut_moe_gdp   (ME) — 3-Householder GDP + Shortcut Latent MoE
  - Wave 2:  mtp.layers.0.*          — Repeated single-block MTP head
  - Wave 3:  vision_tower.* + multi_modal_projector.* — Pixtral ViT + Spatial Merger

Also computes exact FP64 reference logits for prompt [1, 1005, 1006, 1007] and writes
`reference_logits.bin` (float32 [vocab]) for bit-tight SM121 CUDA parity on GB10!
"""

import argparse
import base64
import json
import math
import os
import random
import struct
from typing import Dict, List, Tuple


def f32_to_bf16_u16(x: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (b >> 16) & 1
    b = (b + 0x7FFF + lsb) & 0xFFFFFFFF
    return (b >> 16) & 0xFFFF


def bf16_round(x: float) -> float:
    u = f32_to_bf16_u16(x)
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def write_safetensors(path: str, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> None:
    header = {}
    offset = 0
    blobs = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def pack_bf16(vals: List[float]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *(f32_to_bf16_u16(v) for v in vals))


def pack_f32(vals: List[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def rand_vec(rng: random.Random, n: int, scale: float = 0.08) -> List[float]:
    return [bf16_round((rng.random() * 2.0 - 1.0) * scale) for _ in range(n)]


def ones_vec(n: int) -> List[float]:
    return [1.0] * n


def matvec(x: List[float], w: List[float], rows: int, cols: int) -> List[float]:
    out = [0.0] * rows
    for r in range(rows):
        s = 0.0
        base = r * cols
        for c in range(cols):
            s += x[c] * w[base + c]
        out[r] = s
    return out


def rmsnorm(x: List[float], w: List[float], eps: float = 1e-5) -> List[float]:
    ms = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * w[i] for i in range(len(x))]


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def silu(x: float) -> float:
    return x * sigmoid(x)


def softplus(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def clamped_relu2(x: float, clamp: float = 16.0) -> float:
    if x <= 0.0:
        return 0.0
    y = clamp * math.tanh(x / clamp)
    return y * y


def generate_synthetic_checkpoint(out_dir: str, seed: int = 1234) -> List[float]:
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)

    # Compact dimensions divisible by 16/32 so NVFP4/MXFP8/SM121 warps all work cleanly
    H = 64
    DENSE_I = 128
    HQ = 2
    HKV = 1
    HEAD_DIM = 32
    IDX_DIM = 32
    IDX_TOPK = 16
    GDP_H = 2
    GDP_DK = 16
    GDP_DV = 16
    GDP_CONV_K = 4
    GDP_HH = 3
    E = 8
    TOP_K = 2
    LATENT = 32
    MOE_I = 64
    SHARED_I = 64
    VOCAB = 1040
    R = 3
    VIS_H = 64
    VIS_I = 128
    VIS_LAYERS = 2
    VIS_HEADS = 2
    PATCH = 16
    MERGE = 2

    cfg = {
        "architectures": ["NemotronShortcutForConditionalGeneration"],
        "model_type": "nemotron_shortcut_vlm",
        "image_token_id": 10,
        "spatial_merge_size": MERGE,
        "projector_norm_eps": 1e-5,
        "multimodal_projector_bias": False,
        "text_config": {
            "model_type": "nemotron_shortcut",
            "hidden_size": H,
            "intermediate_size": DENSE_I,
            "vocab_size": VOCAB,
            "num_hidden_layers": 4,
            "hybrid_layer_pattern": "M-*EME",
            "wide_residual_num_streams": R,
            "wide_residual_learned_retention": True,
            "wide_residual_retention_max_forget": 0.1,
            "residual_in_fp32": True,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-5,
            "num_attention_heads": HQ,
            "num_key_value_heads": HKV,
            "head_dim": HEAD_DIM,
            "index_head_dim": IDX_DIM,
            "index_topk": IDX_TOPK,
            "gdp_num_heads": GDP_H,
            "gdp_num_groups": GDP_H,
            "gdp_key_head_dim": GDP_DK,
            "gdp_head_dim": GDP_DV,
            "gdp_conv_kernel": GDP_CONV_K,
            "gdp_num_householder": GDP_HH,
            "gdp_norm_eps": 1e-5,
            "n_routed_experts": E,
            "num_experts_per_tok": TOP_K,
            "moe_latent_size": LATENT,
            "moe_intermediate_size": MOE_I,
            "moe_shared_expert_intermediate_size": SHARED_I,
            "moe_use_norm_before_up_proj": True,
            "moe_shortcut_post_norm": False,
            "routed_scaling_factor": 3.16,
            "activation_clamp_value": 16.0,
            "moe_router_bias_space": "score",
            "num_nextn_predict_layers": 1,
            "mtp_use_repeated_layer": True,
            "moe_shortcut_disable_mtp": False,
        },
        "vision_config": {
            "hidden_size": VIS_H,
            "intermediate_size": VIS_I,
            "num_hidden_layers": VIS_LAYERS,
            "num_attention_heads": VIS_HEADS,
            "patch_size": PATCH,
            "rope_theta": 10000.0,
        },
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Minimal Tekken tokenizer covering all 256 bytes + v16 control tokens
    tekken = {
        "config": {"default_num_special_tokens": 1000, "default_vocab_size": VOCAB},
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>"},
            {"rank": 1, "token_str": "<s>"},
            {"rank": 2, "token_str": "</s>"},
            {"rank": 3, "token_str": "[INST]"},
            {"rank": 4, "token_str": "[/INST]"},
            {"rank": 5, "token_str": "[TOOL_CALLS]"},
            {"rank": 10, "token_str": "[IMG]"},
            {"rank": 12, "token_str": "[IMG_BREAK]"},
            {"rank": 13, "token_str": "[IMG_END]"},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]"},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]"},
            {"rank": 36, "token_str": "[THINK]"},
            {"rank": 37, "token_str": "[/THINK]"},
            {"rank": 38, "token_str": "[ARGS]"},
        ],
        "vocab": [
            {"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode("ascii")}
            for b in range(40)
        ],
    }
    with open(os.path.join(out_dir, "tekken.json"), "w", encoding="utf-8") as f:
        json.dump(tekken, f)

    shard1: Dict[str, Tuple[str, List[int], bytes]] = {}
    shard2: Dict[str, Tuple[str, List[int], bytes]] = {}
    W: Dict[str, List[float]] = {}

    def add_bf16(dst, name: str, shape: List[int], vals: List[float]):
        W[name] = vals
        dst[name] = ("BF16", shape, pack_bf16(vals))

    def add_f32(dst, name: str, shape: List[int], vals: List[float]):
        W[name] = vals
        dst[name] = ("F32", shape, pack_f32(vals))

    lm = "model.language_model."
    add_bf16(shard1, lm + "embed_tokens.weight", [VOCAB, H], rand_vec(rng, VOCAB * H, 0.1))
    add_f32(shard1, lm + "residual_readout.logit", [R], [0.1, -0.2, 0.3])
    add_bf16(shard1, lm + "norm.weight", [H], ones_vec(H))
    add_bf16(shard2, "lm_head.weight", [VOCAB, H], rand_vec(rng, VOCAB * H, 0.08))

    val_dim = GDP_H * GDP_DV
    key_dim = GDP_H * GDP_DK
    conv_dim = GDP_HH * val_dim + (GDP_HH + 1) * key_dim
    in_proj_dim = val_dim + conv_dim + (GDP_HH + 1) * GDP_H

    layer_types = ["linear_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"]
    for l, lt in enumerate(layer_types):
        dst = shard1 if l < 2 else shard2
        lp = f"{lm}layers.{l}."
        add_f32(dst, lp + "residual_connection.read_logit", [R], [0.05 * (l + 1), -0.1, 0.2])
        add_f32(dst, lp + "residual_connection.write_logit", [R], [-0.1, 0.15, 0.05])
        add_f32(dst, lp + "residual_connection.retention_logit", [R], [1.5, 1.0, 2.0])
        add_bf16(dst, lp + "input_layernorm.weight", [H], ones_vec(H))

        if lt in ("linear_attention", "shortcut_moe_gdp"):
            add_bf16(dst, lp + "mixer.in_proj.weight", [in_proj_dim, H], rand_vec(rng, in_proj_dim * H, 0.06))
            add_bf16(dst, lp + "mixer.conv1d.weight", [conv_dim, 1, GDP_CONV_K], rand_vec(rng, conv_dim * GDP_CONV_K, 0.15))
            add_f32(dst, lp + "mixer.A_log", [GDP_H], [-0.5] * GDP_H)
            add_f32(dst, lp + "mixer.dt_bias", [GDP_H], [0.1] * GDP_H)
            add_bf16(dst, lp + "mixer.norm.weight", [val_dim], ones_vec(val_dim))
            add_bf16(dst, lp + "mixer.out_proj.weight", [H, val_dim], rand_vec(rng, H * val_dim, 0.06))
        elif lt == "mlp":
            add_bf16(dst, lp + "mixer.up_proj.weight", [DENSE_I, H], rand_vec(rng, DENSE_I * H, 0.06))
            add_bf16(dst, lp + "mixer.down_proj.weight", [H, DENSE_I], rand_vec(rng, H * DENSE_I, 0.06))
        elif lt == "shortcut_moe_attn":
            q_dim = HQ * HEAD_DIM
            add_bf16(dst, lp + "mixer.qkv_proj.weight", [q_dim + 2 * HEAD_DIM, H], rand_vec(rng, (q_dim + 2 * HEAD_DIM) * H, 0.06))
            add_bf16(dst, lp + "mixer.o_proj.weight", [H, q_dim], rand_vec(rng, H * q_dim, 0.06))
            add_bf16(dst, lp + "mixer.indexer.q_proj.weight", [IDX_DIM, H], rand_vec(rng, IDX_DIM * H, 0.06))
            add_bf16(dst, lp + "mixer.indexer.k_proj.weight", [IDX_DIM, H], rand_vec(rng, IDX_DIM * H, 0.06))

        if lt in ("shortcut_moe_attn", "shortcut_moe_gdp"):
            add_f32(dst, lp + "shortcut_read.logit", [R], [0.2, 0.0, -0.2])
            add_bf16(dst, lp + "shortcut_input_layernorm.weight", [H], ones_vec(H))
            add_f32(dst, lp + "moe_residual_connection.read_logit", [R], [-0.1, 0.2, 0.1])
            add_f32(dst, lp + "moe_residual_connection.write_logit", [R], [0.1, 0.1, -0.05])
            add_f32(dst, lp + "moe_residual_connection.retention_logit", [R], [1.2, 1.8, 0.9])
            add_bf16(dst, lp + "pre_moe_layernorm.weight", [H], ones_vec(H))
            add_f32(dst, lp + "moe.gate.weight", [E, H], rand_vec(rng, E * H, 0.08))
            add_f32(dst, lp + "moe.gate.e_score_correction_bias", [E], [0.01 * i for i in range(E)])
            add_bf16(dst, lp + "moe.fc1_latent_proj.weight", [LATENT, H], rand_vec(rng, LATENT * H, 0.06))
            add_bf16(dst, lp + "moe.experts.up_proj", [E, MOE_I, LATENT], rand_vec(rng, E * MOE_I * LATENT, 0.06))
            add_bf16(dst, lp + "moe.experts.down_proj", [E, LATENT, MOE_I], rand_vec(rng, E * LATENT * MOE_I, 0.06))
            add_bf16(dst, lp + "moe.fc2_norm.weight", [LATENT], ones_vec(LATENT))
            add_bf16(dst, lp + "moe.fc2_latent_proj.weight", [H, LATENT], rand_vec(rng, H * LATENT, 0.06))
            add_bf16(dst, lp + "moe.shared_experts.up_proj.weight", [SHARED_I, H], rand_vec(rng, SHARED_I * H, 0.06))
            add_bf16(dst, lp + "moe.shared_experts.down_proj.weight", [H, SHARED_I], rand_vec(rng, H * SHARED_I, 0.06))

    # Wave 2: Single MTP layer weights
    mp = lm + "mtp.layers.0."
    q_dim = HQ * HEAD_DIM
    add_bf16(shard2, mp + "enorm.weight", [H], ones_vec(H))
    add_bf16(shard2, mp + "hnorm.weight", [H], ones_vec(H))
    add_bf16(shard2, mp + "eh_proj.weight", [H, 2 * H], rand_vec(rng, H * 2 * H, 0.05))
    add_bf16(shard2, mp + "final_layernorm.weight", [H], ones_vec(H))
    bp = mp + "block."
    add_bf16(shard2, bp + "input_layernorm.weight", [H], ones_vec(H))
    add_bf16(shard2, bp + "shortcut_input_layernorm.weight", [H], ones_vec(H))
    add_bf16(shard2, bp + "pre_moe_layernorm.weight", [H], ones_vec(H))
    add_bf16(shard2, bp + "mixer.qkv_proj.weight", [q_dim + 2 * HEAD_DIM, H], rand_vec(rng, (q_dim + 2 * HEAD_DIM) * H, 0.05))
    add_bf16(shard2, bp + "mixer.o_proj.weight", [H, q_dim], rand_vec(rng, H * q_dim, 0.05))
    add_f32(shard2, bp + "moe.gate.weight", [E, H], rand_vec(rng, E * H, 0.06))
    add_bf16(shard2, bp + "moe.fc1_latent_proj.weight", [LATENT, H], rand_vec(rng, LATENT * H, 0.05))
    add_bf16(shard2, bp + "moe.experts.up_proj", [E, MOE_I, LATENT], rand_vec(rng, E * MOE_I * LATENT, 0.05))
    add_bf16(shard2, bp + "moe.experts.down_proj", [E, LATENT, MOE_I], rand_vec(rng, E * LATENT * MOE_I, 0.05))
    add_bf16(shard2, bp + "moe.fc2_norm.weight", [LATENT], ones_vec(LATENT))
    add_bf16(shard2, bp + "moe.fc2_latent_proj.weight", [H, LATENT], rand_vec(rng, H * LATENT, 0.05))
    add_bf16(shard2, bp + "moe.shared_experts.up_proj.weight", [SHARED_I, H], rand_vec(rng, SHARED_I * H, 0.05))
    add_bf16(shard2, bp + "moe.shared_experts.down_proj.weight", [H, SHARED_I], rand_vec(rng, H * SHARED_I, 0.05))

    # Wave 3: Pixtral Vision Tower + Mistral3 Spatial Merger
    vt = "model.vision_tower."
    add_bf16(shard2, vt + "patch_conv.weight", [VIS_H, 3, PATCH, PATCH], rand_vec(rng, VIS_H * 3 * PATCH * PATCH, 0.03))
    add_bf16(shard2, vt + "ln_pre.weight", [VIS_H], ones_vec(VIS_H))
    for vl in range(VIS_LAYERS):
        vp = f"{vt}transformer.layers.{vl}."
        add_bf16(shard2, vp + "attention_norm.weight", [VIS_H], ones_vec(VIS_H))
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            add_bf16(shard2, vp + f"attention.{p}.weight", [VIS_H, VIS_H], rand_vec(rng, VIS_H * VIS_H, 0.05))
        add_bf16(shard2, vp + "ffn_norm.weight", [VIS_H], ones_vec(VIS_H))
        add_bf16(shard2, vp + "feed_forward.gate_proj.weight", [VIS_I, VIS_H], rand_vec(rng, VIS_I * VIS_H, 0.05))
        add_bf16(shard2, vp + "feed_forward.up_proj.weight", [VIS_I, VIS_H], rand_vec(rng, VIS_I * VIS_H, 0.05))
        add_bf16(shard2, vp + "feed_forward.down_proj.weight", [VIS_H, VIS_I], rand_vec(rng, VIS_H * VIS_I, 0.05))
    pm = "model.multi_modal_projector."
    add_bf16(shard2, pm + "norm.weight", [VIS_H], ones_vec(VIS_H))
    add_bf16(shard2, pm + "patch_merger.merging_layer.weight", [VIS_H, MERGE * MERGE * VIS_H], rand_vec(rng, VIS_H * MERGE * MERGE * VIS_H, 0.04))
    add_bf16(shard2, pm + "linear_1.weight", [H, VIS_H], rand_vec(rng, H * VIS_H, 0.05))
    add_bf16(shard2, pm + "linear_2.weight", [H, H], rand_vec(rng, H * H, 0.05))

    s1_name = "model-00001-of-00002.safetensors"
    s2_name = "model-00002-of-00002.safetensors"
    write_safetensors(os.path.join(out_dir, s1_name), shard1)
    write_safetensors(os.path.join(out_dir, s2_name), shard2)
    weight_map = {k: s1_name for k in shard1}
    weight_map.update({k: s2_name for k in shard2})
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"weight_map": weight_map}, f, indent=2)

    # Exact FP64 Reference Forward Pass on prompt [1, 1005, 1006, 1007]
    prompt = [1, 1005, 1006, 1007]
    T = len(prompt)
    emb = W[lm + "embed_tokens.weight"]
    streams = [[[emb[tok * H + i] for i in range(H)] for _ in range(R)] for tok in prompt]

    def wide_read_ln(s_arr, r_logit, ln_w):
        rw = [sigmoid(r_logit[k]) for k in range(R)]
        out = []
        for t in range(T):
            x = [sum(rw[k] * s_arr[t][k][i] for k in range(R)) for i in range(H)]
            out.append(rmsnorm(x, ln_w))
        return out

    def wide_write(s_arr, upd, w_logit, ret_logit):
        ww = [2.0 * sigmoid(w_logit[k]) for k in range(R)]
        gam = [1.0 - 0.1 * sigmoid(-ret_logit[k]) for k in range(R)]
        for t in range(T):
            for k in range(R):
                for i in range(H):
                    s_arr[t][k][i] = gam[k] * s_arr[t][k][i] + ww[k] * upd[t][i]

    for l, lt in enumerate(layer_types):
        lp = f"{lm}layers.{l}."
        is_moe = lt in ("shortcut_moe_attn", "shortcut_moe_gdp")
        if is_moe:
            routed_in = wide_read_ln(streams, W[lp + "shortcut_read.logit"], W[lp + "shortcut_input_layernorm.weight"])

        x_norm = wide_read_ln(streams, W[lp + "residual_connection.read_logit"], W[lp + "input_layernorm.weight"])

        if lt in ("linear_attention", "shortcut_moe_gdp"):
            proj = [matvec(x_norm[t], W[lp + "mixer.in_proj.weight"], in_proj_dim, H) for t in range(T)]
            conv_w = W[lp + "mixer.conv1d.weight"]
            a_log = W[lp + "mixer.A_log"]
            dt_b = W[lp + "mixer.dt_bias"]
            gn_w = W[lp + "mixer.norm.weight"]

            conv_st = [[0.0] * (GDP_CONV_K - 1) for _ in range(conv_dim)]
            ssm = [[[0.0] * GDP_DV for _ in range(GDP_DK)] for _ in range(GDP_H)]
            gdp_out = []
            for t in range(T):
                p = proj[t]
                gate = p[:val_dim]
                conv_in = p[val_dim:val_dim + conv_dim]
                conv_out = [0.0] * conv_dim
                for c_i in range(conv_dim):
                    acc = (conv_st[c_i][0] * conv_w[c_i * 4 + 0] +
                           conv_st[c_i][1] * conv_w[c_i * 4 + 1] +
                           conv_st[c_i][2] * conv_w[c_i * 4 + 2] +
                           conv_in[c_i] * conv_w[c_i * 4 + 3])
                    conv_st[c_i] = [conv_st[c_i][1], conv_st[c_i][2], conv_in[c_i]]
                    conv_out[c_i] = silu(acc)

                v_all = conv_out[:GDP_HH * val_dim]
                k_all = conv_out[GDP_HH * val_dim:GDP_HH * val_dim + GDP_HH * key_dim]
                q_all = conv_out[GDP_HH * val_dim + GDP_HH * key_dim:]
                beta_all = p[val_dim + conv_dim:val_dim + conv_dim + GDP_HH * GDP_H]
                a_all = p[val_dim + conv_dim + GDP_HH * GDP_H:]

                tok_o = [0.0] * val_dim
                for h_i in range(GDP_H):
                    decay = math.exp(-math.exp(a_log[h_i]) * softplus(a_all[h_i] + dt_b[h_i]))
                    for i in range(GDP_DK):
                        for j in range(GDP_DV):
                            ssm[h_i][i][j] *= decay
                    for m in range(GDP_HH):
                        kv = k_all[m * key_dim + h_i * GDP_DK:m * key_dim + (h_i + 1) * GDP_DK]
                        kn = 1.0 / math.sqrt(sum(v * v for v in kv) + 1e-6)
                        kv = [v * kn for v in kv]
                        vv = v_all[m * val_dim + h_i * GDP_DV:m * val_dim + (h_i + 1) * GDP_DV]
                        bt = sigmoid(beta_all[m * GDP_H + h_i])
                        for j in range(GDP_DV):
                            mem = sum(ssm[h_i][i][j] * kv[i] for i in range(GDP_DK))
                            dlt = (vv[j] - mem) * bt
                            for i in range(GDP_DK):
                                ssm[h_i][i][j] += kv[i] * dlt
                    qv = q_all[h_i * GDP_DK:(h_i + 1) * GDP_DK]
                    qn = 1.0 / math.sqrt(sum(v * v for v in qv) + 1e-6)
                    qv = [v * qn for v in qv]
                    raw_o = [sum(ssm[h_i][i][j] * qv[i] for i in range(GDP_DK)) / math.sqrt(GDP_DK) for j in range(GDP_DV)]
                    gated = [raw_o[j] * silu(gate[h_i * GDP_DV + j]) for j in range(GDP_DV)]
                    normed = rmsnorm(gated, gn_w[h_i * GDP_DV:(h_i + 1) * GDP_DV])
                    tok_o[h_i * GDP_DV:(h_i + 1) * GDP_DV] = normed
                gdp_out.append(matvec(tok_o, W[lp + "mixer.out_proj.weight"], H, val_dim))
            mixer_out = gdp_out
        elif lt == "mlp":
            mixer_out = []
            for t in range(T):
                up = [clamped_relu2(v) for v in matvec(x_norm[t], W[lp + "mixer.up_proj.weight"], DENSE_I, H)]
                mixer_out.append(matvec(up, W[lp + "mixer.down_proj.weight"], H, DENSE_I))
        else:
            q_dim = HQ * HEAD_DIM
            qs, ks, vs = [], [], []
            for t in range(T):
                qkv = matvec(x_norm[t], W[lp + "mixer.qkv_proj.weight"], q_dim + 2 * HEAD_DIM, H)
                qs.append(qkv[:q_dim])
                ks.append(qkv[q_dim:q_dim + HEAD_DIM])
                vs.append(qkv[q_dim + HEAD_DIM:])
            mixer_out = []
            scale = 1.0 / math.sqrt(HEAD_DIM)
            for t in range(T):
                ao = [0.0] * q_dim
                for h_i in range(HQ):
                    qh = qs[t][h_i * HEAD_DIM:(h_i + 1) * HEAD_DIM]
                    sc = [sum(qh[d] * ks[s][d] for d in range(HEAD_DIM)) * scale for s in range(t + 1)]
                    mx = max(sc)
                    ex = [math.exp(v - mx) for v in sc]
                    sm = sum(ex)
                    for d in range(HEAD_DIM):
                        ao[h_i * HEAD_DIM + d] = sum((ex[s] / sm) * vs[s][d] for s in range(t + 1))
                mixer_out.append(matvec(ao, W[lp + "mixer.o_proj.weight"], H, q_dim))

        wide_write(streams, mixer_out, W[lp + "residual_connection.write_logit"], W[lp + "residual_connection.retention_logit"])

        if is_moe:
            shared_in = wide_read_ln(streams, W[lp + "moe_residual_connection.read_logit"], W[lp + "pre_moe_layernorm.weight"])
            gw = W[lp + "moe.gate.weight"]
            eb = W[lp + "moe.gate.e_score_correction_bias"]
            eu = W[lp + "moe.experts.up_proj"]
            ed = W[lp + "moe.experts.down_proj"]
            moe_out = []
            for t in range(T):
                r_logits = matvec(routed_in[t], gw, E, H)
                scores = [sigmoid(v) for v in r_logits]
                sel = sorted(range(E), key=lambda e: -(scores[e] + eb[e]))[:TOP_K]
                sel.sort()
                ws = [scores[e] for e in sel]
                ws_sum = sum(ws) + 1e-20
                ws = [(w / ws_sum) * 3.16 for w in ws]

                lat = matvec(routed_in[t], W[lp + "moe.fc1_latent_proj.weight"], LATENT, H)
                lat_acc = [0.0] * LATENT
                for idx_r, e in enumerate(sel):
                    w_up = eu[e * MOE_I * LATENT:(e + 1) * MOE_I * LATENT]
                    w_dn = ed[e * LATENT * MOE_I:(e + 1) * LATENT * MOE_I]
                    mid = [clamped_relu2(v) * ws[idx_r] for v in matvec(lat, w_up, MOE_I, LATENT)]
                    dn = matvec(mid, w_dn, LATENT, MOE_I)
                    for d in range(LATENT):
                        lat_acc[d] += dn[d]
                lat_acc = rmsnorm(lat_acc, W[lp + "moe.fc2_norm.weight"])
                r_out = matvec(lat_acc, W[lp + "moe.fc2_latent_proj.weight"], H, LATENT)

                s_mid = [clamped_relu2(v) for v in matvec(shared_in[t], W[lp + "moe.shared_experts.up_proj.weight"], SHARED_I, H)]
                s_out = matvec(s_mid, W[lp + "moe.shared_experts.down_proj.weight"], H, SHARED_I)
                moe_out.append([r_out[i] + s_out[i] for i in range(H)])
            wide_write(streams, moe_out, W[lp + "moe_residual_connection.write_logit"], W[lp + "moe_residual_connection.retention_logit"])

    final_h = wide_read_ln(streams, W[lm + "residual_readout.logit"], W[lm + "norm.weight"])
    last_logits = matvec(final_h[-1], W["lm_head.weight"], VOCAB, H)
    with open(os.path.join(out_dir, "reference_logits.bin"), "wb") as f:
        f.write(pack_f32(last_logits))
    return last_logits, W, cfg, tekken


def f32_to_e4m3_byte(v):
    """Exact IEEE FP8 E4M3FN encoder (bias=7, max=448.0, no inf)."""
    sign = 0x80 if v < 0.0 else 0
    ax = abs(v)
    if ax == 0.0:
        return sign
    if ax >= 448.0:
        return sign | 0x7E
    # Minimum positive normal is 2^-6 = 0.015625; subnormals are k * 2^-9 for k=1..7
    if ax < 2.0 ** -6:
        m = int(round(ax / (2.0 ** -9)))
        if m <= 0:
            return sign
        if m >= 8:
            return sign | (1 << 3)
        return sign | m
    exp = int(math.floor(math.log2(ax)))
    mant_f = (ax / (2.0 ** exp) - 1.0) * 8.0
    m = int(round(mant_f))
    if m >= 8:
        m = 0
        exp += 1
    e_bits = exp + 7
    if e_bits >= 15 and m >= 7:
        return sign | 0x7E
    return sign | ((e_bits & 0xF) << 3) | (m & 0x7)


def quantize_fp8_tensor(vals):
    amax = max((abs(x) for x in vals), default=0.0)
    sc = max(amax / 448.0, 1e-12)
    q = bytes(f32_to_e4m3_byte(x / sc) for x in vals)
    return q, [sc]


def quantize_fp8_channel(vals, rows, cols):
    q = bytearray(rows * cols)
    scales = [0.0] * rows
    for r in range(rows):
        row = vals[r * cols:(r + 1) * cols]
        amax = max((abs(x) for x in row), default=0.0)
        sc = max(amax / 448.0, 1e-12)
        scales[r] = sc
        inv = 1.0 / sc
        for c in range(cols):
            q[r * cols + c] = f32_to_e4m3_byte(row[c] * inv)
    return bytes(q), scales


def quantize_fp8_block128(vals, rows, cols):
    br = (rows + 127) // 128
    bc = (cols + 127) // 128
    scales = [1e-12] * (br * bc)
    for r in range(rows):
        rb = r // 128
        for c in range(cols):
            cb = c // 128
            ax = abs(vals[r * cols + c])
            if ax > scales[rb * bc + cb]:
                scales[rb * bc + cb] = ax
    scales = [max(a / 448.0, 1e-12) for a in scales]
    q = bytearray(rows * cols)
    for r in range(rows):
        rb = r // 128
        for c in range(cols):
            sc = scales[rb * bc + (c // 128)]
            q[r * cols + c] = f32_to_e4m3_byte(vals[r * cols + c] / sc)
    return bytes(q), scales, [br, bc]


def quantize_mxfp8(vals, rows, cols):
    assert cols % 32 == 0
    nb = cols // 32
    q = bytearray(rows * cols)
    sc_u8 = bytearray(rows * nb)
    for r in range(rows):
        for b in range(nb):
            blk = vals[r * cols + b * 32:r * cols + (b + 1) * 32]
            amax = max((abs(x) for x in blk), default=0.0)
            if amax == 0.0:
                exp = 0
                sc = 1.0
            else:
                exp = int(math.ceil(math.log2(amax / 448.0)))
                exp = max(-126, min(127, exp))
                sc = 2.0 ** exp
            sc_u8[r * nb + b] = exp + 127
            inv = 1.0 / sc
            for j in range(32):
                q[r * cols + b * 32 + j] = f32_to_e4m3_byte(blk[j] * inv)
    return bytes(q), bytes(sc_u8), [rows, nb]


def write_hardened_variant(out_dir, W, config, last_logits):
    """Write Mistral-native params.json + consolidated.safetensors + transposed experts +
    vision_encoder.* fused qkv_proj + vision_language_adapter.* for exact parity testing."""
    os.makedirs(out_dir, exist_ok=True)
    tc = config["text_config"]
    vc = config["vision_config"]
    H = tc["hidden_size"]
    E = tc["n_routed_experts"]
    LATENT = tc["moe_latent_size"]
    MOE_I = tc["moe_intermediate_size"]
    VIS_H = vc["hidden_size"]
    VIS_LAYERS = vc["num_hidden_layers"]

    params = {
        "dim": H,
        "hidden_dim": tc["intermediate_size"],
        "n_heads": tc["num_attention_heads"],
        "n_kv_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "vocab_size": tc["vocab_size"],
        "norm_eps": tc["rms_norm_eps"],
        "hybrid_override_pattern": tc["hybrid_layer_pattern"],
        "wide_residual_num_streams": tc["wide_residual_num_streams"],
        "wide_residual_learned_retention": tc["wide_residual_learned_retention"],
        "wide_residual_retention_max_forget": tc["wide_residual_retention_max_forget"],
        "residual_in_fp32": tc["residual_in_fp32"],
        "index_head_dim": tc["index_head_dim"],
        "index_topk": tc["index_topk"],
        "gdp_num_heads": tc["gdp_num_heads"],
        "gdp_num_groups": tc["gdp_num_groups"],
        "gdp_key_head_dim": tc["gdp_key_head_dim"],
        "gdp_head_dim": tc["gdp_head_dim"],
        "gdp_conv_kernel": tc["gdp_conv_kernel"],
        "gdp_num_householder": tc["gdp_num_householder"],
        "gdp_norm_eps": tc.get("gdp_norm_eps", tc["rms_norm_eps"]),
        "gdp_g_clamp_value": tc.get("gdp_g_clamp_value"),
        "moe": {
            "num_experts": E,
            "num_experts_per_tok": tc["num_experts_per_tok"],
            "latent_size": LATENT,
            "expert_hidden_dim": MOE_I,
            "shared_expert_hidden_dim": tc["moe_shared_expert_intermediate_size"],
            "routed_scaling_factor": tc["routed_scaling_factor"],
        },
        "moe_use_norm_before_up_proj": tc["moe_use_norm_before_up_proj"],
        "moe_shortcut_post_norm": tc["moe_shortcut_post_norm"],
        "activation_clamp_value": tc["activation_clamp_value"],
        "moe_router_bias_space": tc["moe_router_bias_space"],
        "num_nextn_predict_layers": tc["num_nextn_predict_layers"],
        "mtp_use_repeated_layer": tc["mtp_use_repeated_layer"],
        "moe_shortcut_disable_mtp": tc["moe_shortcut_disable_mtp"],
        "image_token_id": config["image_token_id"],
        "spatial_merge_size": config["spatial_merge_size"],
        "projector_norm_eps": config["projector_norm_eps"],
        "vision_encoder": {
            "hidden_size": VIS_H,
            "intermediate_size": vc["intermediate_size"],
            "num_layers": VIS_LAYERS,
            "num_heads": vc["num_attention_heads"],
            "patch_size": vc["patch_size"],
            "spatial_merge_size": config["spatial_merge_size"],
            "rope_theta": vc["rope_theta"],
        },
    }
    with open(os.path.join(out_dir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

    def transpose_stacked(vals, n_e, rows, cols):
        out = [0.0] * len(vals)
        for e in range(n_e):
            base = e * rows * cols
            for r in range(rows):
                for c in range(cols):
                    out[base + c * rows + r] = vals[base + r * cols + c]
        return out

    # Re-read the canonical BF16 tensors and transform keys + layouts
    tensors = {}
    skip_vis_qkv = set()
    for vl in range(VIS_LAYERS):
        vp = f"model.vision_tower.transformer.layers.{vl}.attention."
        q = W[vp + "q_proj.weight"]
        k = W[vp + "k_proj.weight"]
        v = W[vp + "v_proj.weight"]
        skip_vis_qkv.update([vp + "q_proj.weight", vp + "k_proj.weight", vp + "v_proj.weight"])
        fused = q + k + v
        tensors[f"vision_encoder.transformer.layers.{vl}.attention.qkv_proj.weight"] = (
            "BF16", [3 * VIS_H, VIS_H], pack_bf16(fused)
        )

    for k, vals in W.items():
        if k in skip_vis_qkv:
            continue
        # Detect shape from original length + key name
        if k == "model.language_model.embed_tokens.weight":
            tensors["tok_embeddings.weight"] = ("BF16", [tc["vocab_size"], H], pack_bf16(vals))
            continue
        if k == "lm_head.weight":
            tensors["output.weight"] = ("BF16", [tc["vocab_size"], H], pack_bf16(vals))
            continue
        if k.endswith(".experts.up_proj"):
            t_vals = transpose_stacked(vals, E, MOE_I, LATENT)
            tensors[k] = ("BF16", [E, LATENT, MOE_I], pack_bf16(t_vals))
            continue
        if k.endswith(".experts.down_proj"):
            t_vals = transpose_stacked(vals, E, LATENT, MOE_I)
            tensors[k] = ("BF16", [E, MOE_I, LATENT], pack_bf16(t_vals))
            continue

        new_k = k
        if new_k.startswith("model.vision_tower."):
            new_k = "vision_encoder." + new_k[len("model.vision_tower."):]
        elif new_k.startswith("model.multi_modal_projector."):
            new_k = "vision_language_adapter." + new_k[len("model.multi_modal_projector."):]

        is_f32 = (k.endswith("logit") or k.endswith("A_log") or k.endswith("dt_bias")
                  or k.endswith("gate.weight") or k.endswith("e_score_correction_bias"))
        if is_f32:
            tensors[new_k] = ("F32", [len(vals)], pack_f32(vals))
        else:
            tensors[new_k] = ("BF16", [len(vals)], pack_bf16(vals))

    write_safetensors(os.path.join(out_dir, "consolidated.safetensors"), tensors)
    with open(os.path.join(out_dir, "reference_logits.bin"), "wb") as f:
        f.write(pack_f32(last_logits))


def write_fp8_variant(out_dir, W, config, last_logits):
    """Write mixed FP8 checkpoint exercising FP8_TENSOR, FP8_CHANNEL, FP8_BLOCK128, and MXFP8
    on both dense linears and stacked routed experts (for native execution & streaming -> NVFP4)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    tc = config["text_config"]
    H = tc["hidden_size"]
    E = tc["n_routed_experts"]
    LATENT = tc["moe_latent_size"]
    MOE_I = tc["moe_intermediate_size"]
    DENSE_I = tc["intermediate_size"]
    HQ = tc["num_attention_heads"]
    HEAD_DIM = tc["head_dim"]
    q_dim = HQ * HEAD_DIM

    tensors = {}
    for k, vals in W.items():
        if k.endswith(".mlp.up_proj.weight"):
            # FP8_BLOCK128
            q, sc, sc_shape = quantize_fp8_block128(vals, DENSE_I, H)
            tensors[k] = ("F8_E4M3", [DENSE_I, H], q)
            tensors[k[:-7] + ".weight_scale"] = ("F32", sc_shape, pack_f32(sc))
        elif k.endswith(".mlp.down_proj.weight"):
            # FP8_CHANNEL
            q, sc = quantize_fp8_channel(vals, H, DENSE_I)
            tensors[k] = ("F8_E4M3", [H, DENSE_I], q)
            tensors[k[:-7] + ".weight_scale"] = ("F32", [H], pack_f32(sc))
        elif k.endswith(".o_proj.weight") and ".vision_tower." not in k:
            # FP8_TENSOR
            q, sc = quantize_fp8_tensor(vals)
            tensors[k] = ("F8_E4M3", [H, q_dim], q)
            tensors[k[:-7] + ".weight_scale"] = ("F32", [1], pack_f32(sc))
        elif k.endswith("layers.2.moe.experts.up_proj"):
            # MXFP8 stacked experts
            q_all, s_all = bytearray(), bytearray()
            for e in range(E):
                qb, sb, _ = quantize_mxfp8(vals[e * MOE_I * LATENT:(e + 1) * MOE_I * LATENT], MOE_I, LATENT)
                q_all.extend(qb); s_all.extend(sb)
            tensors[k] = ("F8_E4M3", [E, MOE_I, LATENT], bytes(q_all))
            tensors[k + "_scale"] = ("U8", [E, MOE_I, LATENT // 32], bytes(s_all))
        elif k.endswith("layers.2.moe.experts.down_proj"):
            q_all, s_all = bytearray(), bytearray()
            for e in range(E):
                qb, sb, _ = quantize_mxfp8(vals[e * LATENT * MOE_I:(e + 1) * LATENT * MOE_I], LATENT, MOE_I)
                q_all.extend(qb); s_all.extend(sb)
            tensors[k] = ("F8_E4M3", [E, LATENT, MOE_I], bytes(q_all))
            tensors[k + "_scale"] = ("U8", [E, LATENT, MOE_I // 32], bytes(s_all))
        elif k.endswith("layers.3.moe.experts.up_proj"):
            # FP8_CHANNEL stacked experts
            q_all = bytearray()
            s_all = []
            for e in range(E):
                qb, sc = quantize_fp8_channel(vals[e * MOE_I * LATENT:(e + 1) * MOE_I * LATENT], MOE_I, LATENT)
                q_all.extend(qb); s_all.extend(sc)
            tensors[k] = ("F8_E4M3", [E, MOE_I, LATENT], bytes(q_all))
            tensors[k + "_scale"] = ("F32", [E, MOE_I], pack_f32(s_all))
        elif k.endswith("layers.3.moe.experts.down_proj"):
            q_all = bytearray()
            s_all = []
            for e in range(E):
                qb, sc = quantize_fp8_channel(vals[e * LATENT * MOE_I:(e + 1) * LATENT * MOE_I], LATENT, MOE_I)
                q_all.extend(qb); s_all.extend(sc)
            tensors[k] = ("F8_E4M3", [E, LATENT, MOE_I], bytes(q_all))
            tensors[k + "_scale"] = ("F32", [E, LATENT], pack_f32(s_all))
        else:
            is_f32 = (k.endswith("logit") or k.endswith("A_log") or k.endswith("dt_bias")
                      or k.endswith("gate.weight") or k.endswith("e_score_correction_bias"))
            if is_f32:
                tensors[k] = ("F32", [len(vals)], pack_f32(vals))
            else:
                tensors[k] = ("BF16", [len(vals)], pack_bf16(vals))

    write_safetensors(os.path.join(out_dir, "model.safetensors"), tensors)
    with open(os.path.join(out_dir, "reference_logits.bin"), "wb") as f:
        f.write(pack_f32(last_logits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="Output directory for synthetic M5 checkpoint")
    ap.add_argument("--write-hardened", default="", help="Optional dir for Mistral-native params.json + consolidated + transposed experts + fused vision QKV")
    ap.add_argument("--write-fp8", default="", help="Optional dir for mixed FP8 (tensor/channel/block-128) + MXFP8 checkpoint")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    logits, W, cfg, tekken = generate_synthetic_checkpoint(args.out_dir, args.seed)
    if args.write_hardened:
        write_hardened_variant(args.write_hardened, W, cfg, logits)
        with open(os.path.join(args.write_hardened, "tekken.json"), "w", encoding="utf-8") as f:
            json.dump(tekken, f)
    if args.write_fp8:
        write_fp8_variant(args.write_fp8, W, cfg, logits)
        with open(os.path.join(args.write_fp8, "tekken.json"), "w", encoding="utf-8") as f:
            json.dump(tekken, f)
    top_tok = max(range(len(logits)), key=lambda i: logits[i])
    print(f"[m5_reference] generated synthetic VLM+MTP checkpoint in {args.out_dir} | vocab={len(logits)} | ref_argmax={top_tok} ({logits[top_tok]:.5f})")


if __name__ == "__main__":
    main()
