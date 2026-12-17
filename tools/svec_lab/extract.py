#!/usr/bin/env python3
"""BF16 Qwen4 activation extractor for Sparkles .svec auto-research.

Hooks the exact post-attention (`layer.linear_attn` or `layer.self_attn`) and
post-MoE (`layer.mlp`) sub-layer outputs y in R^2048 BEFORE Hyper-Connection
residual up-mix, matching the Sparkles CUDA steering hook points in
`qwen4_engine.cu`.

Reuses `ShardedMmapPLEEmbedding` and `load_text_only_bf16_model` from
`tools/collect_hessian.py` when present (with a standalone bit-exact fallback
for Colab G4 and branches without `collect_hessian.py`), keeping resident VRAM
around ~69 GiB on Colab G4 (96 GB) or local DGX Spark GB10 (128 GB UMA).

Usage:
  # Local GB10 (acquires optional ${SPARKLES_GPU_CTL} lease)
  .venv-ref/bin/python -m tools.svec_lab.extract \
      --spec tools/svec_lab/examples/concise.json \
      --model models/Qwen4-35B-A3B \
      --out runs/concise/activations.npz \
      --gpu-lock

  # Remote Colab G4 (no local GB10 lock)
  python3 -m tools.svec_lab.extract \
      --spec concise.json \
      --model Qwen/Qwen4-35B-A3B \
      --out activations.npz \
      --no-gpu-lock
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import importlib.util
import json
import math
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np

from .spec import BehaviorSpec, ContrastPair, VALID_POSITIONS, load_spec

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen4-35B-A3B"
GPU_CTL_ENV = "SPARKLES_GPU_CTL"


def _get_gpu_ctl_script() -> Path | None:
    raw = os.environ.get(GPU_CTL_ENV, "").strip()
    return Path(raw) if raw else None


def _get_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return -1.0


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    avail = _get_mem_available_gib()
    suffix = f" (avail={avail:.2f} GiB)" if avail >= 0.0 else ""
    print(f"[{ts}] [svec_lab.extract] {msg}{suffix}", flush=True)


# ============================================================================
# Chat Prompt Construction (Qwen4 ChatML Format)
# ============================================================================

def format_qwen4_chat(
    user_text: str,
    *,
    system_text: str | None = None,
    assistant_prefix: str = "",
    enable_thinking: bool = False,
    tokenizer: Any | None = None,
) -> tuple[str, str]:
    """Return (prompt_only_text, full_text) in Qwen4 ChatML format.

    If `assistant_prefix` is non-empty, `prompt_only_text` ends right before
    `assistant_prefix` so `assistant_prefix` pooling can isolate those tokens.
    """
    sys_msg = system_text if system_text is not None else "You are a helpful assistant."
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_text},
            ]
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            try:
                prompt_text = tokenizer.apply_chat_template(
                    msgs, enable_thinking=enable_thinking, **kwargs
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)
            return prompt_text, prompt_text + assistant_prefix
        except Exception:
            pass

    think_stub = "" if enable_thinking else "<think>\n\n</think>\n\n"
    prompt_text = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_stub}"
    )
    return prompt_text, prompt_text + assistant_prefix


def build_pair_texts(
    pair: ContrastPair,
    spec: BehaviorSpec,
    tokenizer: Any | None = None,
) -> tuple[tuple[str, str], tuple[str, str]]:
    """Build ((pos_prompt, pos_full), (neg_prompt, neg_full)) for one ContrastPair."""
    base_sys = pair.system if pair.system is not None else spec.system_prompt
    pos_sys = pair.positive_system if pair.positive_system is not None else base_sys
    neg_sys = pair.negative_system if pair.negative_system is not None else base_sys

    pos_asst = (
        pair.positive_assistant
        if pair.positive_assistant is not None
        else spec.extraction.assistant_prefix
    )
    neg_asst = (
        pair.negative_assistant
        if pair.negative_assistant is not None
        else spec.extraction.assistant_prefix
    )
    pos_pair = format_qwen4_chat(
        pair.positive,
        system_text=pos_sys,
        assistant_prefix=pos_asst,
        enable_thinking=spec.extraction.enable_thinking,
        tokenizer=tokenizer,
    )
    neg_pair = format_qwen4_chat(
        pair.negative,
        system_text=neg_sys,
        assistant_prefix=neg_asst,
        enable_thinking=spec.extraction.enable_thinking,
        tokenizer=tokenizer,
    )
    return pos_pair, neg_pair


# ============================================================================
# Model Loader (Reuses tools/collect_hessian.py when available)
# ============================================================================

def _try_import_collect_hessian() -> Any | None:
    cand = ROOT / "tools" / "collect_hessian.py"
    if not cand.is_file():
        return None
    try:
        mod_spec = importlib.util.spec_from_file_location("_sparkles_collect_hessian", str(cand))
        if mod_spec is None or mod_spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        if hasattr(mod, "ShardedMmapPLEEmbedding") and hasattr(mod, "load_text_only_bf16_model"):
            return mod
    except Exception as exc:
        _log(f"Could not import tools/collect_hessian.py ({exc}); using standalone loader.")
    return None


def _build_standalone_mmap_ple_class() -> type:
    """Standalone bit-exact ShardedMmapPLEEmbedding matching tools/collect_hessian.py."""
    import torch
    from torch import nn

    class ShardedMmapPLEEmbedding(nn.Module):
        def __init__(
            self,
            model_dir: Path,
            weight_map: dict[str, str],
            num_shards: int = 128,
            rows_per_shard: int = 1_250_028,
        ):
            super().__init__()
            self.model_dir = model_dir
            self.num_shards = num_shards
            self.rows_per_shard = rows_per_shard
            self._shard_meta: list[tuple[Path, int, int]] = []
            for i in range(num_shards):
                k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
                p = model_dir / weight_map[k]
                with p.open("rb") as f:
                    hdr_len = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hdr_len))
                    info = hdr[k]
                    b, _e = info["data_offsets"]
                    nrows = int(info["shape"][0])
                    self._shard_meta.append((p, 8 + hdr_len + b, nrows))
            self._fds: list[int | None] = [None] * num_shards
            self._mmaps: list[mmap.mmap | None] = [None] * num_shards
            self._views: list[np.ndarray | None] = [None] * num_shards
            self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)

        def _get_view(self, shard_idx: int) -> np.ndarray:
            v = self._views[shard_idx]
            if v is None:
                p, abs_off, nrows = self._shard_meta[shard_idx]
                fd = os.open(str(p), os.O_RDONLY)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                v = np.frombuffer(mm, dtype=np.uint16, offset=abs_off, count=nrows * 128).reshape(nrows, 128)
                self._fds[shard_idx] = fd
                self._mmaps[shard_idx] = mm
                self._views[shard_idx] = v
            return v

        def close(self) -> None:
            self._views = [None] * self.num_shards
            for i, mm in enumerate(self._mmaps):
                if mm is not None:
                    mm.close()
                    self._mmaps[i] = None
            for i, fd in enumerate(self._fds):
                if fd is not None:
                    os.close(fd)
                    self._fds[i] = None

        def forward(self, indices: Any) -> Any:
            orig_shape = indices.shape
            flat = indices.detach().cpu().numpy().reshape(-1)
            shard_ids = flat // self.rows_per_shard
            local_rows = flat % self.rows_per_shard
            out_u16 = np.empty((flat.size, 128), dtype=np.uint16)
            order = np.argsort(shard_ids, kind="mergesort")
            s_shards = shard_ids[order]
            s_rows = local_rows[order]
            uniq_shards, starts, counts = np.unique(s_shards, return_index=True, return_counts=True)
            for sh, st, cnt in zip(uniq_shards.tolist(), starts.tolist(), counts.tolist()):
                pos = order[st : st + cnt]
                rows = s_rows[st : st + cnt]
                out_u16[pos] = self._get_view(sh)[rows]
            return torch.from_numpy(out_u16).view(torch.bfloat16).view(*orig_shape, 128)

    return ShardedMmapPLEEmbedding


def load_qwen4_bf16_for_extraction(model_path: str | Path, device: str = "cuda") -> tuple[Any, Any]:
    """Load Qwen4 BF16 text trunk with sharded mmap PLE (~69 GiB) + tokenizer.

    Reuses `tools/collect_hessian.py` when present; otherwise uses the built-in
    sharded mmap PLE loader or falls back to standard `AutoModelForCausalLM`
    for non-Qwen4 architectures.
    """
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    model_str = str(model_path)
    model_dir = Path(model_str)

    # Resolve HuggingFace Hub repo ID to local snapshot directory when needed
    if not model_dir.exists():
        from huggingface_hub import snapshot_download

        _log(f"Downloading/resolving HuggingFace snapshot for {model_str}...")
        model_dir = Path(snapshot_download(repo_id=model_str))

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    # Prefer Qwen4 text-only sharded mmap PLE loader when index + Qwen4MoeConfig exist
    index_file = model_dir / "model.safetensors.index.json"
    is_qwen4 = False
    try:
        cfg_probe = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
        is_qwen4 = "qwen4" in str(getattr(cfg_probe, "model_type", "")).lower()
    except Exception:
        pass

    if is_qwen4 and index_file.is_file():
        ch = _try_import_collect_hessian()
        if ch is not None:
            _log("Reusing load_text_only_bf16_model + ShardedMmapPLEEmbedding from tools/collect_hessian.py")
            model = ch.load_text_only_bf16_model(model_dir, device=device)
            return model, tokenizer

        from safetensors import safe_open
        from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

        _log("Loading Qwen4 BF16 text trunk via built-in ShardedMmapPLEEmbedding...")
        cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
        text_cfg = cfg.text_config
        text_cfg.dtype = torch.bfloat16

        with index_file.open("r", encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]

        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(text_cfg)

        model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)
        ple_cls = _build_standalone_mmap_ple_class()
        model.model.layers[1].ple.ple_embedding.ngram_embedding = ple_cls(model_dir, weight_map)

        model_sd_keys = set(model.state_dict().keys())
        by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for ck, fname in weight_map.items():
            if ck.startswith("model.visual.") or ck.startswith("mtp.") or ".ngram_embedding.shard_" in ck:
                continue
            mk = ck.replace("model.language_model.", "model.", 1) if ck.startswith("model.language_model.") else ck
            if mk not in model_sd_keys:
                raise KeyError(f"Unexpected checkpoint key {ck} -> {mk}")
            by_shard[fname].append((ck, mk))

        def assign_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
            parts = dotted_name.split(".")
            mod = root
            for p in parts[:-1]:
                mod = getattr(mod, p)
            leaf = parts[-1]
            if leaf in mod._parameters:
                mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
            elif leaf in mod._buffers:
                mod._buffers[leaf] = tensor
            else:
                raise KeyError(f"Leaf {dotted_name} not found")

        for shard_i, fname in enumerate(sorted(by_shard.keys()), start=1):
            avail = _get_mem_available_gib()
            if 0.0 <= avail < 10.0:
                raise RuntimeError(f"Aborting before OOM: MemAvailable={avail:.2f} GiB at {fname}")
            with safe_open(str(model_dir / fname), framework="pt", device=device) as sf:
                for ck, mk in by_shard[fname]:
                    assign_tensor(model, mk, sf.get_tensor(ck))
            if shard_i % 8 == 0 or shard_i == len(by_shard):
                gc.collect()
                _log(f"Loaded shard {shard_i}/{len(by_shard)}")

        meta_left = [
            n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"
        ]
        if meta_left:
            raise RuntimeError(f"Unloaded meta tensors remain: {meta_left[:8]}")
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return model, tokenizer

    _log(f"Loading generic BF16 causal LM from {model_dir}...")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=torch.bfloat16,
        device_map=device if device != "cpu" else None,
        trust_remote_code=True,
    )
    if device == "cpu":
        model = model.to("cpu")
    model.eval()
    return model, tokenizer


# ============================================================================
# Exact Post-Attn & Post-MoE Hook Alignment (Before HC Up-Mix)
# ============================================================================

def _find_decoder_layers(model: Any) -> Any:
    """Locate the ModuleList of decoder layers across Qwen4 and standard HF layouts."""
    for path in (("model", "layers"), ("model", "language_model", "layers"), ("transformer", "h"), ("layers",)):
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and len(cur) > 0:
            return cur
    raise AttributeError("Could not locate decoder layers on model")


def _unwrap_tensor(output: Any) -> Any:
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def pool_sequence_activation(
    act_1_t_h: np.ndarray,
    position: str,
    *,
    prompt_len: int | None = None,
    valid_len: int | None = None,
) -> np.ndarray:
    """Pool a [T, H] float32 activation sequence into a single [H] vector."""
    if position not in VALID_POSITIONS:
        raise ValueError(f"Unsupported position mode '{position}' (expected one of {VALID_POSITIONS})")
    T = act_1_t_h.shape[0]
    n_valid = min(T, valid_len) if valid_len is not None else T
    if n_valid <= 0:
        raise ValueError("Empty sequence activation")

    seq = act_1_t_h[:n_valid]
    if position == "last_prompt":
        idx = (min(prompt_len, n_valid) - 1) if (prompt_len is not None and prompt_len > 0) else (n_valid - 1)
        return seq[idx]
    if position == "mean_prompt":
        end = min(prompt_len, n_valid) if (prompt_len is not None and prompt_len > 0) else n_valid
        return seq[:end].mean(axis=0)
    if position == "assistant_prefix":
        if prompt_len is not None and prompt_len < n_valid:
            return seq[prompt_len:n_valid].mean(axis=0)
        return seq[n_valid - 1]
    if position == "all_non_pad":
        return seq.mean(axis=0)
    raise AssertionError(position)


def compute_fisher_snr_arrays(pos: np.ndarray, neg: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-layer isotropic & directional Fisher separation SNR from [N, L, H] arrays.

    Returns (snr_iso[L], snr_dir[L]) as float32 arrays.
    """
    pos64 = pos.astype(np.float64, copy=False)
    neg64 = neg.astype(np.float64, copy=False)
    L = pos64.shape[1]
    H = pos64.shape[2]
    snr_iso = np.zeros(L, dtype=np.float32)
    snr_dir = np.zeros(L, dtype=np.float32)

    for il in range(L):
        xp = pos64[:, il, :]
        xn = neg64[:, il, :]
        mp = xp.mean(axis=0)
        mn = xn.mean(axis=0)
        diff = mp - mn
        diff_norm2 = float(np.dot(diff, diff))

        vp = float(np.mean(np.sum((xp - mp) ** 2, axis=1))) / max(1, H)
        vn = float(np.mean(np.sum((xn - mn) ** 2, axis=1))) / max(1, H)
        snr_iso[il] = float(diff_norm2 / (vp + vn + eps))

        if diff_norm2 > eps:
            if xp.shape[0] >= 2 and xn.shape[0] >= 2:
                # Leave-one-out directional Fisher SNR prevents H >> N in-sample overfitting
                np_cnt = float(xp.shape[0])
                nn_cnt = float(xn.shape[0])
                loo_mp = (np_cnt * mp[None, :] - xp) / (np_cnt - 1.0)
                loo_mn = (nn_cnt * mn[None, :] - xn) / (nn_cnt - 1.0)
                dp = loo_mp - mn[None, :]
                dn = mp[None, :] - loo_mn
                up = dp / (np.linalg.norm(dp, axis=1, keepdims=True) + eps)
                un = dn / (np.linalg.norm(dn, axis=1, keepdims=True) + eps)
                proj_p = np.sum(xp * up, axis=1)
                proj_n = np.sum(xn * un, axis=1)
            else:
                u = diff / math.sqrt(diff_norm2)
                proj_p = xp @ u
                proj_n = xn @ u
            gap = max(0.0, float(proj_p.mean() - proj_n.mean()))
            var_dir = float(np.var(proj_p) + np.var(proj_n))
            snr_dir[il] = float((gap * gap) / (var_dir + eps))
        else:
            snr_dir[il] = 0.0
    return snr_iso, snr_dir


def extract_activations_from_model(
    model: Any,
    tokenizer: Any,
    spec: BehaviorSpec,
    *,
    position: str | None = None,
    max_seq_len: int | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run forward passes over spec.train_pairs and collect post-attn & post-MoE [N, L, H] FP16 activations.

    Hooks attach directly to:
      - `layer.linear_attn` (GDN) or `layer.self_attn` (QSA) -> exact post-attention y in R^H before HC up-mix
      - `layer.mlp` -> exact post-MoE y in R^H before HC up-mix
    """
    import torch

    pos_mode = position or spec.extraction.position
    if pos_mode not in VALID_POSITIONS:
        raise ValueError(f"Invalid position '{pos_mode}'; expected one of {VALID_POSITIONS}")
    seq_cap = max_seq_len or spec.extraction.max_seq_len

    layers = _find_decoder_layers(model)
    num_layers = len(layers)
    hidden_size: int | None = None

    current_attn: list[np.ndarray | None] = [None] * num_layers
    current_ffn: list[np.ndarray | None] = [None] * num_layers
    handles: list[Any] = []

    def make_hook(store: list[np.ndarray | None], layer_idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = _unwrap_tensor(out)
            if t.ndim == 3:
                arr = t[0].detach().to(dtype=torch.float32, device="cpu").numpy()
            elif t.ndim == 2:
                arr = t.detach().to(dtype=torch.float32, device="cpu").numpy()
            else:
                raise ValueError(f"Unexpected hook tensor shape {tuple(t.shape)} at layer {layer_idx}")
            store[layer_idx] = arr

        return _hook

    for il, layer in enumerate(layers):
        attn_mod = getattr(layer, "linear_attn", None)
        if attn_mod is None:
            attn_mod = getattr(layer, "self_attn", None)
        if attn_mod is None:
            attn_mod = getattr(layer, "attn", None)
        if attn_mod is not None:
            handles.append(attn_mod.register_forward_hook(make_hook(current_attn, il)))

        ffn_mod = getattr(layer, "mlp", None)
        if ffn_mod is None:
            ffn_mod = getattr(layer, "feed_forward", None)
        if ffn_mod is not None:
            handles.append(ffn_mod.register_forward_hook(make_hook(current_ffn, il)))

    def encode_one(prompt_only: str, full_text: str) -> tuple[Any, int]:
        tok_full = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=seq_cap,
            add_special_tokens=False,
        )
        tok_prompt = tokenizer(
            prompt_only,
            return_tensors="pt",
            truncation=True,
            max_length=seq_cap,
            add_special_tokens=False,
        )
        ids = tok_full["input_ids"]
        if ids.shape[1] == 0:
            raise ValueError("Tokenizer produced zero tokens for input text")
        prompt_len = int(tok_prompt["input_ids"].shape[1])
        return ids, prompt_len

    def run_single(prompt_only: str, full_text: str) -> tuple[np.ndarray, np.ndarray]:
        nonlocal hidden_size
        for i in range(num_layers):
            current_attn[i] = None
            current_ffn[i] = None

        input_ids, prompt_len = encode_one(prompt_only, full_text)
        valid_len = int(input_ids.shape[1])
        input_ids = input_ids.to(device)
        with torch.no_grad():
            try:
                model(input_ids=input_ids, use_cache=False)
            except TypeError:
                model(input_ids=input_ids)

        if hidden_size is None:
            for arr in current_ffn + current_attn:
                if arr is not None:
                    hidden_size = int(arr.shape[-1])
                    break
        if hidden_size is None:
            raise RuntimeError("No activations captured from model hooks")

        ffn_out = np.zeros((num_layers, hidden_size), dtype=np.float32)
        attn_out = np.zeros((num_layers, hidden_size), dtype=np.float32)
        for il in range(num_layers):
            if current_ffn[il] is not None:
                ffn_out[il] = pool_sequence_activation(
                    current_ffn[il], pos_mode, prompt_len=prompt_len, valid_len=valid_len
                )
            if current_attn[il] is not None:
                attn_out[il] = pool_sequence_activation(
                    current_attn[il], pos_mode, prompt_len=prompt_len, valid_len=valid_len
                )
        return ffn_out, attn_out

    n_pairs = len(spec.train_pairs)
    pos_ffn_list: list[np.ndarray] = []
    neg_ffn_list: list[np.ndarray] = []
    pos_attn_list: list[np.ndarray] = []
    neg_attn_list: list[np.ndarray] = []
    pair_ids: list[str] = []

    try:
        for idx, pair in enumerate(spec.train_pairs, start=1):
            (pos_prompt, pos_full), (neg_prompt, neg_full) = build_pair_texts(pair, spec, tokenizer)
            pf, pa = run_single(pos_prompt, pos_full)
            nf, na = run_single(neg_prompt, neg_full)
            pos_ffn_list.append(pf)
            pos_attn_list.append(pa)
            neg_ffn_list.append(nf)
            neg_attn_list.append(na)
            pair_ids.append(pair.id)
            if idx % 8 == 0 or idx == n_pairs:
                _log(f"Extracted {idx}/{n_pairs} contrast pairs (position={pos_mode})")
    finally:
        for h in handles:
            h.remove()

    pos_ffn = np.stack(pos_ffn_list, axis=0)
    neg_ffn = np.stack(neg_ffn_list, axis=0)
    pos_attn = np.stack(pos_attn_list, axis=0)
    neg_attn = np.stack(neg_attn_list, axis=0)

    snr_ffn, fisher_dir_ffn = compute_fisher_snr_arrays(pos_ffn, neg_ffn)
    snr_attn, fisher_dir_attn = compute_fisher_snr_arrays(pos_attn, neg_attn)

    meta = {
        "schema": "svec_lab_cache_v1",
        "spec_name": spec.name,
        "position": pos_mode,
        "num_layers": int(num_layers),
        "hidden_size": int(hidden_size or spec.hidden_size),
        "num_pos": int(pos_ffn.shape[0]),
        "num_neg": int(neg_ffn.shape[0]),
        "paired": True,
        "pair_ids": pair_ids,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    return {
        "pos_ffn": pos_ffn.astype(np.float16),
        "neg_ffn": neg_ffn.astype(np.float16),
        "pos_attn": pos_attn.astype(np.float16),
        "neg_attn": neg_attn.astype(np.float16),
        "snr_ffn": snr_ffn,
        "snr_attn": snr_attn,
        "fisher_dir_ffn": fisher_dir_ffn,
        "fisher_dir_attn": fisher_dir_attn,
        "meta": meta,
    }


def save_activation_cache(cache: dict[str, Any], out_path: str | Path) -> Path:
    """Save compact FP16 activation cache to `.npz` (default) or `.pt`."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(cache["meta"], sort_keys=True)
    if p.suffix.lower() == ".pt":
        import torch

        payload = {
            "pos_ffn": torch.from_numpy(np.asarray(cache["pos_ffn"], dtype=np.float16)),
            "neg_ffn": torch.from_numpy(np.asarray(cache["neg_ffn"], dtype=np.float16)),
            "pos_attn": torch.from_numpy(np.asarray(cache["pos_attn"], dtype=np.float16)),
            "neg_attn": torch.from_numpy(np.asarray(cache["neg_attn"], dtype=np.float16)),
            "snr_ffn": torch.from_numpy(np.asarray(cache["snr_ffn"], dtype=np.float32)),
            "snr_attn": torch.from_numpy(np.asarray(cache["snr_attn"], dtype=np.float32)),
            "fisher_dir_ffn": torch.from_numpy(np.asarray(cache["fisher_dir_ffn"], dtype=np.float32)),
            "fisher_dir_attn": torch.from_numpy(np.asarray(cache["fisher_dir_attn"], dtype=np.float32)),
            "meta_json": meta_json,
        }
        torch.save(payload, str(p))
    else:
        np.savez_compressed(
            str(p),
            pos_ffn=np.asarray(cache["pos_ffn"], dtype=np.float16),
            neg_ffn=np.asarray(cache["neg_ffn"], dtype=np.float16),
            pos_attn=np.asarray(cache["pos_attn"], dtype=np.float16),
            neg_attn=np.asarray(cache["neg_attn"], dtype=np.float16),
            snr_ffn=np.asarray(cache["snr_ffn"], dtype=np.float32),
            snr_attn=np.asarray(cache["snr_attn"], dtype=np.float32),
            fisher_dir_ffn=np.asarray(cache["fisher_dir_ffn"], dtype=np.float32),
            fisher_dir_attn=np.asarray(cache["fisher_dir_attn"], dtype=np.float32),
            meta_json=np.array(meta_json),
        )
    return p


def _reexec_with_gpu_lock(argv: list[str], purpose: str, mem_gib: float) -> int:
    if os.environ.get("SVEC_LAB_GPU_LOCKED") == "1":
        return -1
    gpu_ctl_script = _get_gpu_ctl_script()
    if gpu_ctl_script is None:
        _log(f"Warning: {GPU_CTL_ENV} is not set; continuing without GPU lease wrapper.")
        return -1
    if not gpu_ctl_script.is_file():
        _log(f"Warning: {gpu_ctl_script} not found; continuing without GPU lease wrapper.")
        return -1
    filtered = [a for a in argv if a != "--gpu-lock"]
    if "--no-gpu-lock" not in filtered:
        filtered.append("--no-gpu-lock")
    cmd = [
        sys.executable,
        str(gpu_ctl_script),
        "acquire",
        "--track",
        "qwen4",
        "--thread",
        "svec_lab_extract",
        "--purpose",
        purpose,
        "--mem-gib",
        f"{mem_gib:.1f}",
        "--",
        sys.executable,
        "-m",
        "tools.svec_lab.extract",
        *filtered,
    ]
    env = os.environ.copy()
    env["SVEC_LAB_GPU_LOCKED"] = "1"
    _log(f"Acquiring GB10 GPU lease via {gpu_ctl_script}...")
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        description="Extract exact BF16 post-attn & post-MoE Qwen4 activations for .svec synthesis"
    )
    ap.add_argument("--spec", required=True, help="Path to declarative behavior spec JSON")
    ap.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_DIR),
        help="Local Qwen4 BF16 checkpoint directory or HF repo ID",
    )
    ap.add_argument("--out", required=True, help="Output activation cache path (.npz or .pt)")
    ap.add_argument(
        "--position",
        choices=VALID_POSITIONS,
        default=None,
        help="Override token position pooling mode (default: from spec)",
    )
    ap.add_argument("--max-seq-len", type=int, default=None, help="Override max sequence length")
    ap.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    lock_group = ap.add_mutually_exclusive_group()
    lock_group.add_argument(
        "--gpu-lock",
        action="store_true",
        help="Wrap extraction with ${SPARKLES_GPU_CTL} acquire when set (for local GB10)",
    )
    lock_group.add_argument(
        "--no-gpu-lock",
        action="store_true",
        help="Run directly without local GB10 GPU lock (for remote Colab G4)",
    )
    ap.add_argument(
        "--mem-gib",
        type=float,
        default=78.0,
        help="Peak UMA GiB requested when --gpu-lock is set (default: 78.0)",
    )
    args = ap.parse_args(raw_argv)

    spec = load_spec(args.spec)
    if args.gpu_lock:
        rc = _reexec_with_gpu_lock(raw_argv, purpose=f"svec_extract:{spec.name}", mem_gib=args.mem_gib)
        if rc >= 0:
            return rc

    t0 = time.time()
    model, tokenizer = load_qwen4_bf16_for_extraction(args.model, device=args.device)
    try:
        cache = extract_activations_from_model(
            model,
            tokenizer,
            spec,
            position=args.position,
            max_seq_len=args.max_seq_len,
            device=args.device,
        )
    finally:
        # Close mmap PLE file descriptors cleanly if present
        try:
            ple_emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
            if hasattr(ple_emb, "close"):
                ple_emb.close()
        except Exception:
            pass

    out_path = save_activation_cache(cache, args.out)
    elapsed = time.time() - t0
    top_ffn = np.argsort(cache["snr_ffn"])[::-1][:5].tolist()
    top_attn = np.argsort(cache["snr_attn"])[::-1][:5].tolist()
    _log(
        f"Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MiB) in {elapsed:.1f}s | "
        f"top FFN SNR layers={top_ffn}, top Attn SNR layers={top_attn}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
