#!/usr/bin/env python3
"""Exact HuggingFace PyTorch BF16 Reference Oracle for Inkling-2-Mini Vision Encoder.

Loads ONLY the 422 `model.visual.*` BF16 tensors (607.03 MiB) from
`model-00001-of-00001.safetensors` into official `transformers` `Inkling2VisionModel`
(zero Pillow / torchvision dependency; deterministic synthetic RGB arrays in NumPy).

Tests 3 canonical geometries:
  1. 41 x 81   (R=2,  C=3,  Gh=4,  Gw=6,  N_vis=6,   S=25)   - non-multiple-of-40, -1 pad, 2D bilinear downscale
  2. 640 x 640 (R=16, C=16, Gh=32, Gw=32, N_vis=256, S=1025) - exact 32x32 identity pos-emb grid
  3. 1024 x 768(R=26, C=20, Gh=52, Gw=40, N_vis=520, S=2081) - upscaled >32 pos-emb grid, non-square, multi-tile FA2

Dumps per case to --out-dir (default: /tmp/ink2_vis_oracle):
  - <name>_rgb.bin          : raw uint8 [H, W, 3]
  - <name>_ln_pre_bf16.bin  : raw uint16 BF16 [S, 1024] after embeddings + ln_pre
  - <name>_block0_bf16.bin  : raw uint16 BF16 [S, 1024] after transformer layer 0
  - <name>_block22_bf16.bin : raw uint16 BF16 [S, 1024] after transformer layer 22
  - <name>_out_bf16.bin     : raw uint16 BF16 [N_vis, 2304] projector output
  - manifest.json           : case geometries, tensor stats, and file names

Usage:
  python3 /tmp/sparkles_gpu_ctl.py acquire --track inkling2 --thread sprint9b-vision --purpose "Inkling2 vision HF oracle" -- \\
      timeout --kill-after=10 180 python3 bench/inkling2/vision_oracle.py \\
      --model-dir "$INKLING2_MODEL_DIR" --out-dir /tmp/ink2_vis_oracle
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel


CASES = [
    ("case_41x81", 41, 81, 101),
    ("case_640x640", 640, 640, 202),
    ("case_1024x768", 1024, 768, 303),
]


def default_model_dir() -> Path:
    env = os.environ.get("INKLING2_MODEL_DIR", "").strip()
    if env:
        return Path(env)
    return Path("models/Inkling-2-Mini")


def make_synthetic_rgb(height: int, width: int, seed: int) -> np.ndarray:
    """Deterministic high-entropy synthetic RGB uint8 [H, W, 3] with anisotropic gradients,
    sharp step edges, checkerboard texture, and pseudo-random detail to expose any H/W swap,
    padding error, RoPE axis error, or interpolation mismatch."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Distinct patterns per channel + asymmetric spatial frequencies
    r = 127.5 + 80.0 * np.sin(2.0 * math.pi * (1.7 * xx + 0.6 * yy)) + 30.0 * (yy > 0.37)
    g = 127.5 + 75.0 * np.cos(2.0 * math.pi * (0.9 * xx + 2.3 * yy)) + 35.0 * ((xx > 0.25) & (xx < 0.72))
    b = 127.5 + 70.0 * np.sin(2.0 * math.pi * (3.1 * xx - 1.4 * yy))
    checker = (((np.arange(height)[:, None] // 7) + (np.arange(width)[None, :] // 11)) & 1).astype(np.float32)
    r = r + 18.0 * checker
    b = b - 22.0 * checker

    noise = rng.integers(-16, 17, size=(height, width, 3), dtype=np.int32).astype(np.float32)
    img = np.stack([r, g, b], axis=-1) + noise
    return np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)


def preprocess_inkling2_rgb(rgb_hwc: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact bit-for-bit match to `Inkling2ImageProcessor._preprocess` without torchvision."""
    h, w, c = rgb_hwc.shape
    assert c == 3
    tile = 40
    rows = math.ceil(h / tile)
    cols = math.ceil(w / tile)
    pad_h = rows * tile - h
    pad_w = cols * tile - w

    # [3, H, W] FP32 -> bottom/right pad with -1.0 on 0..255 scale
    img = torch.from_numpy(rgb_hwc).permute(2, 0, 1).to(torch.float32)
    if pad_h > 0 or pad_w > 0:
        img = F.pad(img, (0, pad_w, 0, pad_h), mode="constant", value=-1.0)
    # Rescale (1/255) + normalize (mean=0.5, std=0.5)
    img = (img * (1.0 / 255.0) - 0.5) / 0.5
    # Reshape into [rows*cols, 40, 40, 3]
    patches = img.reshape(3, rows, tile, cols, tile).permute(1, 3, 2, 4, 0).flatten(0, 1).contiguous()
    image_grid_thw = torch.tensor([[1, rows, cols]], dtype=torch.long)
    return patches, image_grid_thw


def map_visual_key(ckpt_key: str) -> str:
    """Exact checkpoint key mapping from `transformers.conversion_mapping` for Inkling2 vision."""
    assert ckpt_key.startswith("model.visual.")
    k = ckpt_key[len("model.visual."):]
    if k.startswith("backbone.embeddings."):
        k = "embeddings." + k[len("backbone.embeddings."):]
        if k == "embeddings.position_embedding":
            k = "embeddings.position_embedding.weight"
        return k
    if k.startswith("backbone.ln_pre."):
        return "pre_layernorm." + k[len("backbone.ln_pre."):]
    if k.startswith("backbone.layers."):
        k = "layers." + k[len("backbone.layers."):]
        k = re.sub(r"^(layers\.\d+)\.ln_1\.", r"\1.layernorm_before.", k)
        k = re.sub(r"^(layers\.\d+)\.ln_2\.", r"\1.layernorm_after.", k)
        k = re.sub(r"^(layers\.\d+)\.mlp\.c_fc\.", r"\1.mlp.fc1.", k)
        k = re.sub(r"^(layers\.\d+)\.mlp\.c_proj\.", r"\1.mlp.fc2.", k)
        k = re.sub(r"^(layers\.\d+)\.ls_1\.gamma$", r"\1.lambda_1", k)
        k = re.sub(r"^(layers\.\d+)\.ls_2\.gamma$", r"\1.lambda_2", k)
        return k
    if k.startswith("proj_in."):
        return "merger.linear_1." + k[len("proj_in."):]
    if k.startswith("proj_out."):
        return "merger.linear_2." + k[len("proj_out."):]
    raise KeyError(f"Unmapped visual checkpoint key: {ckpt_key}")


def load_vision_model(model_dir: Path, device: torch.device, attn_impl: str) -> Inkling2VisionModel:
    cfg_path = model_dir / "config.json"
    st_path = model_dir / "model-00001-of-00001.safetensors"
    with open(cfg_path, "r", encoding="utf-8") as f:
        root_cfg = json.load(f)
    vcfg = Inkling2VisionConfig(**root_cfg["vision_config"])
    vcfg._attn_implementation = attn_impl

    model = Inkling2VisionModel(vcfg).to(dtype=torch.bfloat16)

    state_dict: dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if not k.startswith("model.visual."):
                continue
            mapped = map_visual_key(k)
            state_dict[mapped] = sf.get_tensor(k)

    assert len(state_dict) == 422, f"Expected 422 visual tensors, found {len(state_dict)}"
    res = model.load_state_dict(state_dict, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    return model


def save_bf16_raw(path: Path, t: torch.Tensor) -> dict:
    tb = t.detach().to(torch.bfloat16).contiguous().cpu()
    u16 = tb.view(torch.uint16).numpy()
    u16.tofile(path)
    tf = tb.float()
    return {
        "file": path.name,
        "shape": list(tb.shape),
        "l2": float(torch.linalg.vector_norm(tf).item()),
        "absmax": float(tf.abs().max().item()),
        "mean": float(tf.mean().item()),
        "head8": [round(float(x), 6) for x in tf.flatten()[:8].tolist()],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="HF PyTorch BF16 oracle for Inkling-2-Mini vision encoder")
    ap.add_argument("--model-dir", type=Path, default=default_model_dir())
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ink2_vis_oracle"))
    ap.add_argument("--attn-impl", type=str, default="sdpa", choices=["sdpa", "eager"])
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    model = load_vision_model(args.model_dir, device=device, attn_impl=args.attn_impl)
    load_s = time.perf_counter() - t0
    print(f"[vision_oracle] Loaded Inkling2VisionModel (422 BF16 tensors, attn={args.attn_impl}) "
          f"on {device} in {load_s:.2f}s", flush=True)

    manifest = {
        "attn_impl": args.attn_impl,
        "device": str(device),
        "cases": [],
    }

    for name, h, w, seed in CASES:
        rgb = make_synthetic_rgb(h, w, seed)
        rgb_path = args.out_dir / f"{name}_rgb.bin"
        rgb.tofile(rgb_path)

        pixel_values, image_grid_thw = preprocess_inkling2_rgb(rgb)
        rows = int(image_grid_thw[0, 1].item())
        cols = int(image_grid_thw[0, 2].item())
        gh = rows * 2
        gw = cols * 2
        n_vis = rows * cols
        seq_len = 4 * n_vis + 1

        captured: dict[str, torch.Tensor] = {}

        def _hook(tag: str):
            def fn(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[tag] = t.detach()
            return fn

        handles = [
            model.pre_layernorm.register_forward_hook(_hook("ln_pre")),
            model.layers[0].register_forward_hook(_hook("block0")),
            model.layers[-1].register_forward_hook(_hook("block22")),
        ]
        try:
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            with torch.no_grad():
                out = model(
                    pixel_values=pixel_values.to(device),
                    image_grid_thw=image_grid_thw.to(device),
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - ts) * 1000.0
        finally:
            for hh in handles:
                hh.remove()

        pooler = out.pooler_output
        assert list(pooler.shape) == [n_vis, 2304], f"Unexpected pooler shape: {pooler.shape}"
        assert list(captured["ln_pre"].shape) == [seq_len, 1024]

        rec = {
            "name": name,
            "height": h,
            "width": w,
            "seed": seed,
            "R": rows,
            "C": cols,
            "grid_h": gh,
            "grid_w": gw,
            "num_tokens": n_vis,
            "seq_len": seq_len,
            "hf_ms": round(dt_ms, 3),
            "rgb_file": rgb_path.name,
            "ln_pre": save_bf16_raw(args.out_dir / f"{name}_ln_pre_bf16.bin", captured["ln_pre"]),
            "block0": save_bf16_raw(args.out_dir / f"{name}_block0_bf16.bin", captured["block0"]),
            "block22": save_bf16_raw(args.out_dir / f"{name}_block22_bf16.bin", captured["block22"]),
            "out": save_bf16_raw(args.out_dir / f"{name}_out_bf16.bin", pooler),
        }
        manifest["cases"].append(rec)
        print(
            f"[vision_oracle] {name}: {h}x{w} -> R={rows}, C={cols}, Gh={gh}, Gw={gw}, "
            f"N_vis={n_vis}, S={seq_len} | hf={dt_ms:.2f} ms | "
            f"out_l2={rec['out']['l2']:.4f} absmax={rec['out']['absmax']:.4f}",
            flush=True,
        )

    manifest_path = args.out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[vision_oracle] Wrote manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
