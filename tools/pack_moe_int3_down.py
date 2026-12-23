#!/usr/bin/env python3
"""
Clean-Room MIT Offline Packer for Sub-3.25-bpw Routed MoE Down Sidecar ("MOEI3DN1").

Quantizes routed MoE `exp_down` (`down_proj`, [E=256, H=2048, I=512]) across trunk layers
`first_layer..end_layer` (default L2..L38, 37 layers) of Qwen4-35B-A3B into hardware-exact
asymmetric INT3-G128 (3.250 bpw) with Block-16 Walsh-Hadamard RHT (`rht_block=16`,
`rht_seed=0xCAFEBABE`) and streaming layer-by-layer per-expert Hessian GPTQ, matching
`MOEI3GU1` (`tools/pack_moe_int3_gu.py`) and `LOP3 0xEA` + `{0x6400, 0x5800, 0x4C00}`
bit-for-bit.

Binary Contract ("MOEI3DN1", v1):
  Header (256 B little-endian, zero-padded to data_offset = 4096):
    0..8    char[8]   magic         = b"MOEI3DN1"
    8..12   uint32    version       = 1
    12..16  uint32    num_layers    = 40   (total model layers)
    16..20  uint32    first_layer   = 2    (inclusive)
    20..24  uint32    end_layer     = 38   (inclusive; stored_layers = end_layer - first_layer + 1 = 37)
    24..28  uint32    num_experts   = 256
    28..32  uint32    H             = 2048 (output rows of exp_down)
    32..36  uint32    I             = 512  (input cols of exp_down)
    36..40  uint32    group_size    = 128  (I // 128 = 4 groups per row)
    40..44  uint32    rht_block     = 16
    44..48  uint32    rht_seed      = 0xCAFEBABE
    48..52  uint32    flags         = 0
    52..56  uint32    reserved0     = 0
    56..64  uint64    data_offset   = 4096
    64..72  uint64    file_size     = 4096 + stored_layers * (num_experts * H * (I // group_size)) * 52
    72..76  uint32    sample_crc32  = crc32(payload[:4096] + payload[-4096:])
    76..80  uint32    header_crc32  = crc32(header[0:76])
    80..256 uint8[176] reserved     = zeros

  Payload (starting at byte 4096):
    For each stored layer sl in 0..stored_layers-1 (model layer l = first_layer + sl):
      G_l = num_experts * H * (I // 128), indexed by g_idx = (e * H + h_row) * (I // 128) + sub_g.
      4 contiguous SoA planes in exact order:
        1. w0: uint4[G_l]    (G_l * 16 bytes)
        2. w1: uint4[G_l]    (G_l * 16 bytes)
        3. w2: uint4[G_l]    (G_l * 16 bytes)
        4. sz: uint32[G_l]   (G_l *  4 bytes; low 16b = fp16 scale, high 16b = fp16 zp)

  Dequantization formula (in B16-RHT domain):
    w_rot_hat[i] = (float(q[i]) - 4.0) * scale + zp,  q[i] in {0..7},  q_c[i] = q[i] - 4 in {-4..+3}.

Zero hardcoded local paths: pass --model-dir and --out explicitly via CLI.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
import gc
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zlib

import numpy as np
import torch
from torch import nn
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pack_moe_int3_gu import (
    DEFAULT_SHRINK_GRID,
    MOEI3_BYTES_PER_GROUP,
    MOEI3_DATA_OFFSET,
    MOEI3_GROUP_SIZE,
    MOEI3_HEADER_SIZE,
    MOEI3_RHT_BLOCK,
    MOEI3_RHT_SEED,
    build_hadamard_matrix,
    compute_moei3_sample_crc32,
    deterministic_rht_signs,
    deterministic_rht_signs_np,
    pack_int3_g128_words_torch,
    unpack_int3_g128_cpu,
    unpack_int3_g128_lop3_sim_cpu,
)


# ============================================================================
# MOEI3DN1 Binary Format Constants & Header Serialization
# ============================================================================

MOEI3DN_MAGIC = b"MOEI3DN1"
MOEI3DN_VERSION = 1
MOEI3DN_HEADER_SIZE = MOEI3_HEADER_SIZE  # 256
MOEI3DN_DATA_OFFSET = MOEI3_DATA_OFFSET  # 4096
MOEI3DN_GROUP_SIZE = MOEI3_GROUP_SIZE  # 128
MOEI3DN_BYTES_PER_GROUP = MOEI3_BYTES_PER_GROUP  # 52
MOEI3DN_RHT_BLOCK = MOEI3_RHT_BLOCK  # 16
MOEI3DN_RHT_SEED = MOEI3_RHT_SEED  # 0xCAFEBABE

# Header: 8 + 12*4 + 2*8 + 2*4 + 176 = 256 bytes
MOEI3DN_HEADER_STRUCT = struct.Struct("<8sIIIIIIIIIIIIQQII176s")
assert MOEI3DN_HEADER_STRUCT.size == MOEI3DN_HEADER_SIZE
MOEI3DN_HEADER_CRC_END = 76


def _posix_fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _evict_file_cache(path: Path) -> None:
    try:
        rfd = os.open(str(path), os.O_RDONLY)
        try:
            _posix_fadvise_dontneed(rfd, 0, 0)
        finally:
            os.close(rfd)
    except OSError:
        pass


def _get_mem_stats_gib() -> Tuple[float, float, float]:
    """Return (mem_total_gib, mem_avail_gib, uma_used_gib)."""
    total_kb = -1
    avail_kb = -1
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb >= 0 and avail_kb >= 0:
                    break
    except OSError:
        pass
    if total_kb < 0 or avail_kb < 0:
        return -1.0, -1.0, -1.0
    tot = total_kb / (1024.0 * 1024.0)
    avail = avail_kb / (1024.0 * 1024.0)
    return tot, avail, tot - avail


def _sample_gpu_power_temp() -> Tuple[Optional[float], Optional[float]]:
    """Sample instantaneous (power_watts, temp_c) via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None, None
        first = out.splitlines()[0].split(",")
        pwr = float(first[0].strip())
        tmp = float(first[1].strip())
        return pwr, tmp
    except Exception:
        return None, None


@dataclasses.dataclass
class MOEI3DownHeader:
    magic: bytes
    version: int
    num_layers: int
    first_layer: int
    end_layer: int
    num_experts: int
    hidden_size: int
    inter_size: int
    group_size: int
    rht_block: int
    rht_seed: int
    flags: int
    reserved0: int
    data_offset: int
    file_size: int
    sample_crc32: int
    header_crc32: int

    @property
    def stored_layers(self) -> int:
        return self.end_layer - self.first_layer + 1


def expected_moei3_down_file_size(
    first_layer: int,
    end_layer: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    group_size: int = MOEI3DN_GROUP_SIZE,
    data_offset: int = MOEI3DN_DATA_OFFSET,
) -> int:
    if end_layer < first_layer:
        raise ValueError(f"end_layer ({end_layer}) < first_layer ({first_layer})")
    if inter_size % group_size != 0:
        raise ValueError(f"inter_size ({inter_size}) must be divisible by group_size ({group_size})")
    stored_layers = end_layer - first_layer + 1
    g_l = num_experts * hidden_size * (inter_size // group_size)
    return data_offset + stored_layers * g_l * MOEI3DN_BYTES_PER_GROUP


def pack_moei3_down_header(
    num_layers: int,
    first_layer: int,
    end_layer: int,
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    sample_crc32: int,
    group_size: int = MOEI3DN_GROUP_SIZE,
    rht_block: int = MOEI3DN_RHT_BLOCK,
    rht_seed: int = MOEI3DN_RHT_SEED,
    flags: int = 0,
    reserved0: int = 0,
    data_offset: int = MOEI3DN_DATA_OFFSET,
) -> bytes:
    if first_layer < 0 or end_layer < first_layer or end_layer >= num_layers:
        raise ValueError(f"Invalid layer range [{first_layer}..{end_layer}] for num_layers={num_layers}")
    file_size = expected_moei3_down_file_size(
        first_layer=first_layer,
        end_layer=end_layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        group_size=group_size,
        data_offset=data_offset,
    )
    raw0 = MOEI3DN_HEADER_STRUCT.pack(
        MOEI3DN_MAGIC,
        MOEI3DN_VERSION,
        num_layers,
        first_layer,
        end_layer,
        num_experts,
        hidden_size,
        inter_size,
        group_size,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        reserved0 & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        0,
        b"\x00" * 176,
    )
    hcrc = zlib.crc32(raw0[:MOEI3DN_HEADER_CRC_END]) & 0xFFFFFFFF
    return MOEI3DN_HEADER_STRUCT.pack(
        MOEI3DN_MAGIC,
        MOEI3DN_VERSION,
        num_layers,
        first_layer,
        end_layer,
        num_experts,
        hidden_size,
        inter_size,
        group_size,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        reserved0 & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        hcrc,
        b"\x00" * 176,
    )


def parse_moei3_down_header(raw: bytes) -> MOEI3DownHeader:
    if len(raw) < MOEI3DN_HEADER_SIZE:
        raise ValueError(f"Header too short: {len(raw)} < {MOEI3DN_HEADER_SIZE}")
    fields = MOEI3DN_HEADER_STRUCT.unpack(raw[:MOEI3DN_HEADER_SIZE])
    magic = fields[0]
    (
        version,
        num_layers,
        first_layer,
        end_layer,
        num_experts,
        hidden_size,
        inter_size,
        group_size,
        rht_block,
        rht_seed,
        flags,
        reserved0,
    ) = fields[1:13]
    data_offset, file_size = fields[13:15]
    sample_crc32, header_crc32 = fields[15:17]
    reserved = fields[17]

    if magic != MOEI3DN_MAGIC:
        raise ValueError(f"Bad magic: {magic!r} != {MOEI3DN_MAGIC!r}")
    if version != MOEI3DN_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    if num_layers == 0 or num_experts == 0 or hidden_size == 0 or inter_size == 0:
        raise ValueError("Zero dimension in MOEI3DN1 header")
    if first_layer > end_layer or end_layer >= num_layers:
        raise ValueError(f"Invalid layer range [{first_layer}..{end_layer}] for num_layers={num_layers}")
    if group_size != MOEI3DN_GROUP_SIZE or (inter_size % group_size) != 0:
        raise ValueError(f"Invalid group_size={group_size} for I={inter_size}")
    if rht_block != MOEI3DN_RHT_BLOCK or (inter_size % rht_block) != 0:
        raise ValueError(f"Invalid rht_block={rht_block} for I={inter_size}")
    if data_offset < MOEI3DN_HEADER_SIZE or (data_offset & 15) != 0:
        raise ValueError(f"Invalid data_offset={data_offset}")
    expect_size = expected_moei3_down_file_size(
        first_layer=first_layer,
        end_layer=end_layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        group_size=group_size,
        data_offset=data_offset,
    )
    if file_size != expect_size:
        raise ValueError(f"Header file_size mismatch: {file_size} != {expect_size}")
    expect_hcrc = zlib.crc32(raw[:MOEI3DN_HEADER_CRC_END]) & 0xFFFFFFFF
    if header_crc32 != expect_hcrc:
        raise ValueError(f"Header CRC32 mismatch: got 0x{header_crc32:08X}, expected 0x{expect_hcrc:08X}")
    if any(b != 0 for b in reserved):
        raise ValueError("Non-zero reserved bytes in MOEI3DN1 header")

    return MOEI3DownHeader(
        magic=magic,
        version=version,
        num_layers=num_layers,
        first_layer=first_layer,
        end_layer=end_layer,
        num_experts=num_experts,
        hidden_size=hidden_size,
        inter_size=inter_size,
        group_size=group_size,
        rht_block=rht_block,
        rht_seed=rht_seed,
        flags=flags,
        reserved0=reserved0,
        data_offset=data_offset,
        file_size=file_size,
        sample_crc32=sample_crc32,
        header_crc32=header_crc32,
    )


def verify_moei3_down_file(path: Path) -> MOEI3DownHeader:
    st = path.stat()
    with path.open("rb") as f:
        hdr = parse_moei3_down_header(f.read(MOEI3DN_HEADER_SIZE))
        if st.st_size != hdr.file_size:
            raise ValueError(f"Disk size mismatch: {st.st_size} != {hdr.file_size}")
        payload_len = hdr.file_size - hdr.data_offset
        expect_crc = compute_moei3_sample_crc32(f, hdr.data_offset, payload_len)
        if hdr.sample_crc32 != expect_crc:
            raise ValueError(f"sample_crc32 mismatch: got 0x{hdr.sample_crc32:08X}, expected 0x{expect_crc:08X}")
    return hdr


def read_moei3_down_expert_cpu(
    path: Path,
    layer: int,
    expert: int,
    hdr: Optional[MOEI3DownHeader] = None,
    return_rotated: bool = False,
) -> np.ndarray:
    """
    Read and dequantize a single expert's [H, I] exp_down matrix from MOEI3DN1.
    Returns un-rotated weight [H, I] FP32 by default (or B16-RHT weight if return_rotated=True).
    """
    with path.open("rb") as f:
        if hdr is None:
            hdr = parse_moei3_down_header(f.read(MOEI3DN_HEADER_SIZE))
        if layer < hdr.first_layer or layer > hdr.end_layer:
            raise ValueError(f"Layer {layer} outside stored range [{hdr.first_layer}..{hdr.end_layer}]")
        if expert < 0 or expert >= hdr.num_experts:
            raise ValueError(f"Expert {expert} outside [0..{hdr.num_experts - 1}]")

        sl = layer - hdr.first_layer
        num_groups = hdr.inter_size // hdr.group_size
        g_l = hdr.num_experts * hdr.hidden_size * num_groups
        layer_stride = g_l * MOEI3DN_BYTES_PER_GROUP
        layer_base = hdr.data_offset + sl * layer_stride

        exp_groups = hdr.hidden_size * num_groups
        g0 = expert * exp_groups

        f.seek(layer_base + g0 * 16)
        w0 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.hidden_size, num_groups, 4)
        f.seek(layer_base + g_l * 16 + g0 * 16)
        w1 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.hidden_size, num_groups, 4)
        f.seek(layer_base + g_l * 32 + g0 * 16)
        w2 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.hidden_size, num_groups, 4)
        f.seek(layer_base + g_l * 48 + g0 * 4)
        sz = np.frombuffer(f.read(exp_groups * 4), dtype="<u4").reshape(hdr.hidden_size, num_groups)

    w_rot = unpack_int3_g128_cpu(w0, w1, w2, sz).reshape(hdr.hidden_size, hdr.inter_size)
    if return_rotated:
        return w_rot
    H_blk = build_hadamard_matrix(hdr.rht_block, torch.device("cpu"))
    signs = deterministic_rht_signs(hdr.inter_size, hdr.rht_seed, torch.device("cpu"))
    return inv_rht_right_batched(torch.from_numpy(w_rot), H_blk, signs).numpy()


# ============================================================================
# Batched B16-RHT & Per-Expert GPU INT3-G128 GPTQ
# ============================================================================

def apply_rht_right_batched(X: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply Block-16 RHT on the last dimension K: (X * signs) @ block_diag(H_blk.T)."""
    K = X.shape[-1]
    B = H_blk.shape[0]
    assert K % B == 0
    Xs = X * signs
    if B == K:
        return Xs @ H_blk.T
    return (Xs.reshape(*X.shape[:-1], K // B, B) @ H_blk.T).reshape(X.shape)


def inv_rht_right_batched(X_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Invert Block-16 RHT on the last dimension K."""
    K = X_rot.shape[-1]
    B = H_blk.shape[0]
    assert K % B == 0
    if B == K:
        X_un = X_rot @ H_blk
    else:
        X_un = (X_rot.reshape(*X_rot.shape[:-1], K // B, B) @ H_blk).reshape(X_rot.shape)
    return X_un * signs


@torch.no_grad()
def precompute_gptq_hinv_u_batched(
    H_batch: torch.Tensor,
    counts: Optional[torch.Tensor] = None,
    damp: float = 0.02,
    min_tokens: int = 16,
    n_eff: Optional[torch.Tensor] = None,
    diag_shrink: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    Batched per-expert Cholesky inverse factor Hinv_U [E, K, K] (upper triangular)
    and diagonal h_diag [E, K] for GPU-batched GPTQ.

    When `n_eff` (Kish effective sample size = (sum w^2)^2 / sum(w^4)) and
    `diag_shrink > 0` are provided, applies Empirical Bayes off-diagonal Ledoit-Wolf
    shrinkage toward diag(H):
      lam_e = clamp(diag_shrink * K / (K + n_eff_e), 0.02, 0.75)
      H_e <- (1 - lam_e) * H_e + lam_e * diag(H_e)
    This preserves exact per-channel variances while eliminating finite-sample
    off-diagonal overfitting in H_down^{-1} when n_eff ~ K.

    Experts with fewer than `min_tokens` routed tokens (or near-zero Hessian trace)
    gracefully fall back to identity I_K (exact RHT-RTN without error amplification).

    Returns: (Hinv_U [E, K, K], h_diag [E, K], n_low_tok_fallback, n_chol_escalated).
    """
    E, K, K2 = H_batch.shape
    assert K == K2
    dev = H_batch.device

    H_f32 = 0.5 * (H_batch.to(torch.float32) + H_batch.to(torch.float32).transpose(-1, -2))
    diag_raw = H_f32.diagonal(dim1=-2, dim2=-1)
    dmean = diag_raw.mean(dim=-1)

    eye = torch.eye(K, dtype=torch.float32, device=dev)
    Hinv_U = eye.unsqueeze(0).expand(E, K, K).clone()
    h_diag = torch.ones((E, K), dtype=torch.float32, device=dev)

    valid_mask = dmean > 1e-12
    if counts is not None:
        valid_mask = valid_mask & (counts.to(dev) >= min_tokens)
    n_low_tok = int((~valid_mask).sum().item())

    valid_idx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return Hinv_U, h_diag, n_low_tok, 0

    Hv = H_f32[valid_idx]
    dv = dmean[valid_idx].clamp(min=1e-8)
    h_diag[valid_idx] = Hv.diagonal(dim1=-2, dim2=-1).clamp(min=1e-8)

    if n_eff is not None and diag_shrink > 0.0:
        ne_v = n_eff.to(device=dev, dtype=torch.float32)[valid_idx].clamp(min=1.0)
        lam = (float(diag_shrink) * float(K) / (float(K) + ne_v)).clamp(0.02, 0.75).view(-1, 1, 1)
        Hv_diag = torch.diag_embed(Hv.diagonal(dim1=-2, dim2=-1))
        Hv = (1.0 - lam) * Hv + lam * Hv_diag

    # Fast batched Cholesky pass at primary `damp`
    ar = torch.arange(K, device=dev)
    H_reg = Hv.clone()
    H_reg[:, ar, ar] += damp * dv.unsqueeze(1)
    L, info1 = torch.linalg.cholesky_ex(H_reg)

    ok1 = info1 == 0
    retry_local: List[int] = []
    if ok1.any():
        ok1_pos = ok1.nonzero(as_tuple=False).squeeze(-1)
        Hinv_ok = torch.cholesky_inverse(L[ok1_pos])
        Hinv_ok = 0.5 * (Hinv_ok + Hinv_ok.transpose(-1, -2))
        U_ok, info2 = torch.linalg.cholesky_ex(Hinv_ok, upper=True)
        ok2 = info2 == 0
        if ok2.any():
            good_pos = ok1_pos[ok2]
            Hinv_U[valid_idx[good_pos]] = U_ok[ok2]
        if (~ok2).any():
            retry_local.extend(ok1_pos[~ok2].tolist())
    if (~ok1).any():
        retry_local.extend((~ok1).nonzero(as_tuple=False).squeeze(-1).tolist())

    # Scalar damping escalation only for rare ill-conditioned experts
    n_escalated = 0
    for loc_i in retry_local:
        n_escalated += 1
        e_id = int(valid_idx[loc_i].item())
        Hi = Hv[loc_i]
        dm = float(dv[loc_i].item())
        solved = False
        for d_try in (damp * 2.0, damp * 5.0, 0.1, 0.25, 0.5):
            Hr = Hi.clone()
            Hr[ar, ar] += d_try * dm
            try:
                Li = torch.linalg.cholesky(Hr)
                Hinv_i = torch.cholesky_inverse(Li)
                Hinv_i = 0.5 * (Hinv_i + Hinv_i.T)
                Hinv_U[e_id] = torch.linalg.cholesky(Hinv_i, upper=True)
                solved = True
                break
            except RuntimeError:
                continue
        if not solved:
            Hinv_U[e_id] = eye
            h_diag[e_id] = 1.0

    return Hinv_U, h_diag, n_low_tok, n_escalated


@torch.no_grad()
def fit_int3_group_params_f16_batched(
    W_blk: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    shrink_grid: Sequence[float] = DEFAULT_SHRINK_GRID,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched FP16 (scale, zp) grid-search for asymmetric INT3:
      W_blk: [eb, H, G_sz] FP32
      h_diag: [eb, G_sz] FP32 or None
    Returns: (best_sc_f16 [eb, H], best_zp_f16 [eb, H]) of dtype torch.float16.
    """
    w_min = W_blk.amin(dim=-1)
    w_max = W_blk.amax(dim=-1)
    mid = 0.5 * (w_min + w_max)
    half = (0.5 * (w_max - w_min)).clamp(min=1e-7)

    best_err = torch.full_like(mid, float("inf"))
    best_sc_f16 = (2.0 * half / 7.0).clamp(min=1e-7).to(torch.float16)
    best_sc_f32 = best_sc_f16.float().clamp(min=1e-7)
    best_zp_f16 = (mid + 0.5 * best_sc_f32).to(torch.float16)

    hw = h_diag.unsqueeze(1) if h_diag is not None else None  # [eb, 1, G_sz]

    for alpha in shrink_grid:
        lo = mid - alpha * half
        hi = mid + alpha * half
        sc_f16 = ((hi - lo) / 7.0).clamp(min=1e-7).to(torch.float16)
        sc_safe = sc_f16.float().clamp(min=1e-7)
        zp_f16 = (lo + 4.0 * sc_safe).to(torch.float16)
        zp_f32 = zp_f16.float()

        q_c = torch.round((W_blk - zp_f32.unsqueeze(-1)) / sc_safe.unsqueeze(-1)).clamp(-4.0, 3.0)
        recon = q_c * sc_f16.float().unsqueeze(-1) + zp_f32.unsqueeze(-1)
        diff2 = (W_blk - recon).pow(2)
        err = (diff2 * hw).sum(dim=-1) if hw is not None else diff2.sum(dim=-1)

        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc_f16 = torch.where(better, sc_f16, best_sc_f16)
        best_zp_f16 = torch.where(better, zp_f16, best_zp_f16)

    return best_sc_f16, best_zp_f16


@torch.no_grad()
def quantize_int3_g128_down_batched(
    W: torch.Tensor,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    Hinv_U: Optional[torch.Tensor],
    h_rot_diag: Optional[torch.Tensor],
    group_size: int = MOEI3DN_GROUP_SIZE,
    use_gptq: bool = True,
    pack_words: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], torch.Tensor]:
    """
    Rotate batched expert weights W [eb, H, I] into B16-RHT domain, run per-expert
    asymmetric INT3-G128 GPTQ (or RTN if use_gptq=False), and optionally pack into
    exact LOP3 early-start SoA arrays (w0, w1, w2, sz) of shape:
      w0, w1, w2: uint32[eb, H, I//128, 4]
      sz:         uint32[eb, H, I//128]
    Also returns Q_dom [eb, H, I] FP32 in the B16-RHT domain.
    """
    eb, H, I = W.shape
    assert I % group_size == 0
    num_groups = I // group_size

    W_dom = apply_rht_right_batched(W, H_blk, signs)
    q_c_all = torch.empty((eb, H, num_groups, group_size), dtype=torch.int8, device=W.device) if pack_words else None
    sc_all = torch.empty((eb, H, num_groups), dtype=torch.float16, device=W.device) if pack_words else None
    zp_all = torch.empty((eb, H, num_groups), dtype=torch.float16, device=W.device) if pack_words else None
    Q_dom = torch.empty_like(W_dom)

    if not use_gptq:
        for g in range(num_groups):
            b0 = g * group_size
            b1 = b0 + group_size
            W_blk = W_dom[:, :, b0:b1]
            hd = h_rot_diag[:, b0:b1] if h_rot_diag is not None else None
            sc_f16, zp_f16 = fit_int3_group_params_f16_batched(W_blk, h_diag=hd)
            sc_f32 = sc_f16.float()
            sc_safe = sc_f32.clamp(min=1e-7)
            zp_f32 = zp_f16.float()
            q_c = torch.round((W_blk - zp_f32.unsqueeze(-1)) / sc_safe.unsqueeze(-1)).clamp(-4.0, 3.0)
            Q_dom[:, :, b0:b1] = q_c * sc_f32.unsqueeze(-1) + zp_f32.unsqueeze(-1)
            if pack_words:
                q_c_all[:, :, g, :] = q_c.to(torch.int8)
                sc_all[:, :, g] = sc_f16
                zp_all[:, :, g] = zp_f16
    else:
        assert Hinv_U is not None and Hinv_U.shape == (eb, I, I)
        Work = W_dom.clone()
        for g in range(num_groups):
            b0 = g * group_size
            b1 = b0 + group_size
            W_blk = Work[:, :, b0:b1]
            hd = h_rot_diag[:, b0:b1] if h_rot_diag is not None else None
            sc_f16, zp_f16 = fit_int3_group_params_f16_batched(W_blk, h_diag=hd)
            sc_f32 = sc_f16.float()
            sc_safe = sc_f32.clamp(min=1e-7)
            zp_f32 = zp_f16.float()
            if pack_words:
                sc_all[:, :, g] = sc_f16
                zp_all[:, :, g] = zp_f16

            Err = torch.zeros_like(W_blk)
            U_blk = Hinv_U[:, b0:b1, b0:b1]
            for j in range(group_size):
                w_col = W_blk[:, :, j]
                q_c = torch.round((w_col - zp_f32) / sc_safe).clamp(-4.0, 3.0)
                q_col = q_c * sc_f32 + zp_f32
                Q_dom[:, :, b0 + j] = q_col
                if pack_words:
                    q_c_all[:, :, g, j] = q_c.to(torch.int8)
                u_jj = U_blk[:, j, j].clamp(min=1e-8).unsqueeze(1)
                err_j = (w_col - q_col) / u_jj
                Err[:, :, j] = err_j
                if j + 1 < group_size:
                    W_blk[:, :, j + 1 :] -= err_j.unsqueeze(2) * U_blk[:, j, j + 1 :].unsqueeze(1)
            if b1 < I:
                Work[:, :, b1:] -= torch.bmm(Err, Hinv_U[:, b0:b1, b1:])

    if not pack_words:
        return None, None, None, None, Q_dom

    G = eb * H * num_groups
    w0, w1, w2, sz = pack_int3_g128_words_torch(
        q_c_all.reshape(G, group_size),
        sc_all.reshape(G),
        zp_all.reshape(G),
    )
    return (
        w0.reshape(eb, H, num_groups, 4),
        w1.reshape(eb, H, num_groups, 4),
        w2.reshape(eb, H, num_groups, 4),
        sz.reshape(eb, H, num_groups),
        Q_dom,
    )


# ============================================================================
# Streaming Layer-by-Layer BF16 Forward + Per-Expert H_down GPTQ Packer
# ============================================================================

def _assign_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor) -> None:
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
        raise KeyError(f"Leaf {dotted_name} not found in module")


def _load_single_decoder_layer(
    text_cfg,
    layer_idx: int,
    model_dir: Path,
    weight_map: Dict[str, str],
    device: torch.device,
):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    from tools.collect_hessian import ShardedMmapPLEEmbedding

    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx)

    ple_emb = None
    if getattr(layer, "ple", None) is not None:
        ple_emb = ShardedMmapPLEEmbedding(model_dir, weight_map)
        layer.ple.ple_embedding.ngram_embedding = ple_emb

    prefix = f"model.language_model.layers.{layer_idx}."
    by_shard: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for ck, fn in weight_map.items():
        if ck.startswith(prefix) and ".ngram_embedding.shard_" not in ck:
            by_shard[fn].append((ck, ck[len(prefix) :]))

    dev_str = str(device)
    for fn in sorted(by_shard.keys()):
        with safe_open(str(model_dir / fn), framework="pt", device=dev_str) as sf:
            for ck, lk in by_shard[fn]:
                _assign_tensor(layer, lk, sf.get_tensor(ck))

    meta_left = [
        n
        for n, p in list(layer.named_parameters()) + list(layer.named_buffers())
        if p.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Layer {layer_idx} has unloaded meta tensors: {meta_left[:8]}")

    layer.eval()
    return layer, ple_emb, set(by_shard.keys())


def _run_layer_batches(
    layer: nn.Module,
    hidden_cpu: torch.Tensor,
    input_ids_cpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
    rotary_emb: nn.Module,
    text_cfg,
) -> None:
    """Run one decoder layer in-place over `hidden_cpu` [N, S, hc*H] in mini-batches."""
    from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

    N, S, _ = hidden_cpu.shape
    mask_cache: Dict[int, Tuple[Tuple[torch.Tensor, torch.Tensor], object, object]] = {}

    def get_batch_aux(B: int):
        if B not in mask_cache:
            dummy = torch.empty((B, S, text_cfg.hidden_size), dtype=torch.bfloat16, device=device)
            pos_ids = torch.arange(S, device=device).view(1, 1, -1).expand(3, B, -1)
            pos_emb = rotary_emb(dummy, pos_ids)
            mask_kwargs = {
                "config": text_cfg,
                "inputs_embeds": dummy,
                "attention_mask": None,
                "cache": None,
            }
            idx_mask = create_compression_mask(**mask_kwargs)
            conv_mask = create_recurrent_attention_mask(**mask_kwargs)
            mask_cache[B] = (pos_emb, idx_mask, conv_mask)
        return mask_cache[B]

    with torch.no_grad():
        for b0 in range(0, N, batch_size):
            b1 = min(N, b0 + batch_size)
            B = b1 - b0
            pos_emb, idx_mask, conv_mask = get_batch_aux(B)
            h_b = hidden_cpu[b0:b1].to(device=device, non_blocking=False)
            ple_ids = input_ids_cpu[b0:b1].to(device=device) if getattr(layer, "ple", None) is not None else None
            out_b = layer(
                h_b,
                position_embeddings=pos_emb,
                attention_mask=idx_mask,
                conv_mask=conv_mask,
                cache=None,
                ple_input_ids=ple_ids,
            )
            hidden_cpu[b0:b1].copy_(out_b.to(device="cpu"))
            del h_b, out_b, ple_ids


def stream_pack_moe_int3_down(
    model_dir: Path,
    out_path: Optional[Path],
    first_layer: int = 2,
    end_layer: int = 38,
    num_seqs: int = 64,
    eval_seqs: int = 8,
    seq_len: int = 512,
    cal_batch_size: int = 8,
    seed: int = 20261206,
    damp: float = 0.02,
    diag_shrink: float = 0.5,
    min_tokens: int = 16,
    rht_block: int = MOEI3DN_RHT_BLOCK,
    rht_seed: int = MOEI3DN_RHT_SEED,
    group_size: int = MOEI3DN_GROUP_SIZE,
    expert_batch: int = 64,
    use_gptq: bool = True,
    device_str: str = "cuda",
    pilot_layers: Optional[Set[int]] = None,
    metrics_out: Optional[Path] = None,
    eval_hessian_out: Optional[Path] = None,
    eval_hessian_layers: Optional[Set[int]] = None,
    max_uma_gib: float = 90.0,
) -> dict:
    """
    Stream Qwen4 BF16 text trunk layer-by-layer (L0..max_needed_layer), collecting exact
    per-expert post-SwiGLU Hessians H_down_rot[e] in B16-RHT domain and immediately
    quantizing + packing `exp_down` into MOEI3DN1 (or running pilot diagnostics if
    `pilot_layers` is given).
    """
    from transformers import AutoTokenizer, Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    from tools.collect_hessian import DEFAULT_PROMPTS_GUARD, build_calibration_sequences

    t0 = time.monotonic()
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
    weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16
    if getattr(text_cfg, "_attn_implementation", None) is None:
        text_cfg._attn_implementation = "sdpa"

    num_layers = int(text_cfg.num_hidden_layers)
    num_experts = int(text_cfg.num_experts)
    hidden_size = int(text_cfg.hidden_size)
    inter_size = int(text_cfg.moe_intermediate_size)
    hc_count = int(text_cfg.hc_count)
    num_groups = inter_size // group_size
    assert inter_size % group_size == 0 and inter_size % rht_block == 0

    if pilot_layers is not None:
        target_layers = sorted(pilot_layers)
        if not target_layers or min(target_layers) < 0 or max(target_layers) >= num_layers:
            raise ValueError(f"Invalid pilot_layers={sorted(pilot_layers)} for num_layers={num_layers}")
        max_run_layer = max(target_layers)
        write_file = False
    else:
        if first_layer < 0 or end_layer < first_layer or end_layer >= num_layers:
            raise ValueError(f"Invalid layer range [{first_layer}..{end_layer}] for num_layers={num_layers}")
        target_layers = list(range(first_layer, end_layer + 1))
        max_run_layer = end_layer
        write_file = True
        if out_path is None:
            raise ValueError("out_path is required unless --pilot-layers is set")
    target_set = set(target_layers)

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    H_blk = build_hadamard_matrix(rht_block, device)
    signs = deterministic_rht_signs(inter_size, rht_seed, device)

    # Track the last layer that reads each safetensors shard so we evict immediately after
    shard_last_layer: Dict[str, int] = {}
    for ck, fn in weight_map.items():
        if ck.startswith("model.language_model.layers.") and ".ngram_embedding.shard_" not in ck:
            li = int(ck.split(".layers.")[1].split(".")[0])
            if li <= max_run_layer:
                shard_last_layer[fn] = max(shard_last_layer.get(fn, -1), li)

    # Build strictly disjoint calibration & held-out evaluation sequences
    total_seqs = num_seqs + eval_seqs
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    all_sequences = build_calibration_sequences(
        tokenizer,
        num_seqs=total_seqs,
        seq_len=seq_len,
        seed=seed,
        prompts_guard_path=DEFAULT_PROMPTS_GUARD,
    )
    if len(all_sequences) < total_seqs:
        raise RuntimeError(f"Requested {total_seqs} sequences but only built {len(all_sequences)}")
    cal_input_ids = torch.tensor(all_sequences[:num_seqs], dtype=torch.long, device="cpu")
    eval_input_ids = (
        torch.tensor(all_sequences[num_seqs : num_seqs + eval_seqs], dtype=torch.long, device="cpu")
        if eval_seqs > 0
        else None
    )

    # Embed input_ids once and immediately free embed_tokens
    emb_key = "model.language_model.embed_tokens.weight"
    emb_shard = model_dir / weight_map[emb_key]
    with safe_open(str(emb_shard), framework="pt", device="cpu") as sf:
        emb_w = sf.get_tensor(emb_key)
    cal_hidden = nn.functional.embedding(cal_input_ids, emb_w).repeat(1, 1, hc_count).contiguous()
    eval_hidden = (
        nn.functional.embedding(eval_input_ids, emb_w).repeat(1, 1, hc_count).contiguous()
        if eval_input_ids is not None
        else None
    )
    del emb_w
    _evict_file_cache(emb_shard)
    gc.collect()

    rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)

    mode_str = f"PILOT {target_layers}" if not write_file else f"FULL L{first_layer}..L{end_layer} ({len(target_layers)}L)"
    file_size = (
        expected_moei3_down_file_size(
            first_layer=first_layer,
            end_layer=end_layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            inter_size=inter_size,
            group_size=group_size,
            data_offset=MOEI3DN_DATA_OFFSET,
        )
        if write_file
        else 0
    )
    print(
        f"[MOEI3DN1] Starting {mode_str} on {device}: E={num_experts}, H={hidden_size}, I={inter_size}, "
        f"G={group_size}, RHT=B{rht_block} seed=0x{rht_seed:08X}, use_gptq={use_gptq}, damp={damp}, diag_shrink={diag_shrink}\n"
        f"  cal={num_seqs}x{seq_len}={num_seqs*seq_len:,d} tok, held-out={eval_seqs}x{seq_len}={eval_seqs*seq_len:,d} tok, "
        f"batch={cal_batch_size}, expert_batch={expert_batch}"
        + (f"\n  out={out_path} ({file_size:,d} B = {file_size / (1024**3):.4f} GiB)" if write_file else ""),
        flush=True,
    )

    fout = None
    tmp_path = None
    out_fd = -1
    last_evict_off = 0
    buf_w0 = buf_w1 = buf_w2 = buf_sz = None
    if write_file:
        assert out_path is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        fout = tmp_path.open("w+b")
        fout.write(b"\x00" * MOEI3DN_DATA_OFFSET)
        out_fd = fout.fileno()
        buf_w0 = np.empty((num_experts, hidden_size, num_groups, 4), dtype="<u4")
        buf_w1 = np.empty((num_experts, hidden_size, num_groups, 4), dtype="<u4")
        buf_w2 = np.empty((num_experts, hidden_size, num_groups, 4), dtype="<u4")
        buf_sz = np.empty((num_experts, hidden_size, num_groups), dtype="<u4")

    layer_metrics: List[dict] = []
    saved_eval_hessians: Dict[str, object] = {}
    eval_h_layer_set = eval_hessian_layers if eval_hessian_layers is not None else {2, 11, 19, 28, 38}
    eval_h_experts = [0, 32, 64, 96, 128, 160, 192, 255]

    peak_uma_gib = 0.0
    peak_pwr_w = 0.0
    peak_temp_c = 0.0

    def _record_telemetry() -> Tuple[float, Optional[float], Optional[float]]:
        nonlocal peak_uma_gib, peak_pwr_w, peak_temp_c
        _, avail, used = _get_mem_stats_gib()
        if used > peak_uma_gib:
            peak_uma_gib = used
        pwr, tmp = _sample_gpu_power_temp()
        if pwr is not None and pwr > peak_pwr_w:
            peak_pwr_w = pwr
        if tmp is not None and tmp > peak_temp_c:
            peak_temp_c = tmp
        if used > max_uma_gib:
            raise RuntimeError(
                f"Host UMA safety abort: used={used:.2f} GiB > ceiling={max_uma_gib:.1f} GiB (avail={avail:.2f} GiB)"
            )
        return avail, pwr, tmp

    try:
        for l_idx in range(0, max_run_layer + 1):
            t_l = time.monotonic()
            avail_start, _, _ = _record_telemetry()
            layer, ple_emb, used_shards = _load_single_decoder_layer(
                text_cfg=text_cfg,
                layer_idx=l_idx,
                model_dir=model_dir,
                weight_map=weight_map,
                device=device,
            )

            is_target = l_idx in target_set
            exp_mod = layer.mlp.experts

            # Phase 1: Calibration forward pass (collect per-expert H_down_rot[e] if is_target)
            H_down_rot = (
                torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
                if is_target
                else None
            )
            exp_counts = torch.zeros((num_experts,), dtype=torch.int64, device=device) if is_target else None
            exp_sum_w2 = torch.zeros((num_experts,), dtype=torch.float64, device=device) if is_target else None
            exp_sum_w4 = torch.zeros((num_experts,), dtype=torch.float64, device=device) if is_target else None

            def _make_cal_fwd(mod, collect: bool):
                def _fast_cal_fwd(
                    hidden_states: torch.Tensor,
                    top_k_index: torch.Tensor,
                    top_k_weights: torch.Tensor,
                ) -> torch.Tensor:
                    T = hidden_states.shape[0]
                    top_k = top_k_index.shape[1]
                    E = mod.num_experts
                    d = hidden_states.device

                    flat_exp = top_k_index.reshape(-1)
                    flat_tok = torch.arange(T, device=d, dtype=torch.long).repeat_interleave(top_k)
                    flat_rw = top_k_weights.reshape(-1).float()
                    order = torch.argsort(flat_exp, stable=True)
                    s_exp = flat_exp[order]
                    s_tok = flat_tok[order]
                    s_rw = flat_rw[order]
                    s_rw_bf16 = s_rw.to(hidden_states.dtype).unsqueeze(-1)
                    s_rw_f32 = s_rw.unsqueeze(-1)
                    counts = torch.bincount(s_exp, minlength=E)
                    counts_cpu = counts.tolist()

                    if collect:
                        exp_counts.add_(counts)
                        w2_d = (s_rw * s_rw).double()
                        exp_sum_w2.index_add_(0, s_exp, w2_d)
                        exp_sum_w4.index_add_(0, s_exp, w2_d * w2_d)

                    final_hidden_states = torch.zeros_like(hidden_states)
                    s_x = hidden_states[s_tok]
                    s_out = torch.empty_like(s_x)
                    off = 0
                    for e_idx, cnt in enumerate(counts_cpu):
                        if cnt == 0:
                            continue
                        end = off + cnt
                        gate, up = nn.functional.linear(s_x[off:end], mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                        mid = mod.act_fn(gate) * up
                        if collect:
                            a_w = mid.float() * s_rw_f32[off:end]
                            a_rot = apply_rht_right_batched(a_w, H_blk, signs)
                            H_down_rot[e_idx].addmm_(a_rot.T, a_rot)
                        out_e = nn.functional.linear(mid, mod.down_proj[e_idx])
                        s_out[off:end] = out_e * s_rw_bf16[off:end]
                        off = end
                    final_hidden_states.index_add_(0, s_tok, s_out)
                    return final_hidden_states

                return _fast_cal_fwd

            exp_mod.forward = _make_cal_fwd(exp_mod, collect=is_target)
            _run_layer_batches(
                layer=layer,
                hidden_cpu=cal_hidden,
                input_ids_cpu=cal_input_ids,
                batch_size=cal_batch_size,
                device=device,
                rotary_emb=rotary_emb,
                text_cfg=text_cfg,
            )

            # Phase 2: Quantize + Pack exp_down (if is_target)
            Q_dom_gptq_all = None
            Q_dom_rtn_all = None
            if is_target:
                # Normalize each expert Hessian by sum_w2[e] (scale-invariant, O(1) entries)
                denom = exp_sum_w2.clamp(min=1e-8).to(torch.float32).view(num_experts, 1, 1)
                H_down_rot.div_(denom)
                n_eff = ((exp_sum_w2 * exp_sum_w2) / exp_sum_w4.clamp(min=1e-12)).to(torch.float32)

                t_q = time.monotonic()
                Hinv_U_all, h_diag_all, n_low_tok, n_escalated = precompute_gptq_hinv_u_batched(
                    H_down_rot,
                    counts=exp_counts,
                    damp=damp,
                    min_tokens=min_tokens,
                    n_eff=n_eff,
                    diag_shrink=diag_shrink,
                )
                dt_chol = time.monotonic() - t_q

                Q_dom_gptq_all = torch.empty(
                    (num_experts, hidden_size, inter_size), dtype=torch.bfloat16, device=device
                )
                Q_dom_rtn_all = (
                    torch.empty((num_experts, hidden_size, inter_size), dtype=torch.bfloat16, device=device)
                    if eval_hidden is not None
                    else None
                )

                tot_w_err = 0.0
                tot_w_eng = 0.0
                tot_cal_h_err_g = 0.0
                tot_cal_h_err_r = 0.0
                tot_cal_h_eng = 0.0

                for e0 in range(0, num_experts, expert_batch):
                    e1 = min(num_experts, e0 + expert_batch)
                    W_chunk = exp_mod.down_proj[e0:e1].to(dtype=torch.float32)
                    Hinv_chunk = Hinv_U_all[e0:e1]
                    hd_chunk = h_diag_all[e0:e1]

                    w0, w1, w2, sz, Q_dom_g = quantize_int3_g128_down_batched(
                        W_chunk,
                        H_blk=H_blk,
                        signs=signs,
                        Hinv_U=Hinv_chunk if use_gptq else None,
                        h_rot_diag=hd_chunk,
                        group_size=group_size,
                        use_gptq=use_gptq,
                        pack_words=write_file,
                    )
                    if write_file:
                        buf_w0[e0:e1] = w0
                        buf_w1[e0:e1] = w1
                        buf_w2[e0:e1] = w2
                        buf_sz[e0:e1] = sz
                    Q_dom_gptq_all[e0:e1] = Q_dom_g.to(torch.bfloat16)

                    # Calibration H-RMSE + Frobenius + RTN baseline comparison
                    W_dom = apply_rht_right_batched(W_chunk, H_blk, signs)
                    E_g = W_dom - Q_dom_g
                    tot_w_err += float(E_g.pow(2).sum().item())
                    tot_w_eng += float(W_dom.pow(2).sum().item())

                    H_chunk = H_down_rot[e0:e1]
                    tot_cal_h_err_g += float((torch.bmm(E_g, H_chunk) * E_g).sum().item())
                    tot_cal_h_eng += float((torch.bmm(W_dom, H_chunk) * W_dom).sum().item())

                    if eval_hidden is not None:
                        _, _, _, _, Q_dom_r = quantize_int3_g128_down_batched(
                            W_chunk,
                            H_blk=H_blk,
                            signs=signs,
                            Hinv_U=None,
                            h_rot_diag=hd_chunk,
                            group_size=group_size,
                            use_gptq=False,
                            pack_words=False,
                        )
                        Q_dom_rtn_all[e0:e1] = Q_dom_r.to(torch.bfloat16)
                        E_r = W_dom - Q_dom_r
                        tot_cal_h_err_r += float((torch.bmm(E_r, H_chunk) * E_r).sum().item())
                        del Q_dom_r, E_r

                    del W_chunk, W_dom, Q_dom_g, E_g

                dt_quant = time.monotonic() - t_q

                if write_file:
                    fout.write(memoryview(buf_w0).cast("B"))
                    fout.write(memoryview(buf_w1).cast("B"))
                    fout.write(memoryview(buf_w2).cast("B"))
                    fout.write(memoryview(buf_sz).cast("B"))
                    fout.flush()
                    cur_off = fout.tell()
                    if cur_off > last_evict_off:
                        _posix_fadvise_dontneed(out_fd, last_evict_off, cur_off - last_evict_off)
                        last_evict_off = cur_off

                counts_np = exp_counts.cpu().numpy()
                del H_down_rot, Hinv_U_all, h_diag_all, exp_counts, exp_sum_w2, exp_sum_w4, n_eff
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Phase 3: Held-out evaluation forward pass (strictly disjoint from calibration!)
            ev_stats = {
                "gptq_err2": 0.0,
                "rtn_err2": 0.0,
                "ref_eng": 0.0,
                "moe_gptq_err2": 0.0,
                "moe_rtn_err2": 0.0,
                "moe_ref_eng": 0.0,
                "moe_gptq_dot": 0.0,
                "moe_gptq_norm2": 0.0,
                "moe_rtn_dot": 0.0,
                "moe_rtn_norm2": 0.0,
                "exp_cos_g_sum": 0.0,
                "exp_cos_r_sum": 0.0,
                "exp_cos_cnt": 0,
            }
            eval_h_save_buf = (
                torch.zeros((len(eval_h_experts), inter_size, inter_size), dtype=torch.float32, device=device)
                if (is_target and eval_hessian_out is not None and l_idx in eval_h_layer_set)
                else None
            )
            eval_h_exp_map = {e: idx for idx, e in enumerate(eval_h_experts)}

            if eval_hidden is not None:
                def _make_eval_fwd(mod, measure: bool):
                    def _fast_eval_fwd(
                        hidden_states: torch.Tensor,
                        top_k_index: torch.Tensor,
                        top_k_weights: torch.Tensor,
                    ) -> torch.Tensor:
                        T = hidden_states.shape[0]
                        top_k = top_k_index.shape[1]
                        E = mod.num_experts
                        d = hidden_states.device

                        flat_exp = top_k_index.reshape(-1)
                        flat_tok = torch.arange(T, device=d, dtype=torch.long).repeat_interleave(top_k)
                        flat_rw = top_k_weights.reshape(-1).float()
                        order = torch.argsort(flat_exp, stable=True)
                        s_exp = flat_exp[order]
                        s_tok = flat_tok[order]
                        s_rw = flat_rw[order]
                        s_rw_bf16 = s_rw.to(hidden_states.dtype).unsqueeze(-1)
                        s_rw_f32 = s_rw.unsqueeze(-1)
                        counts_cpu = torch.bincount(s_exp, minlength=E).tolist()

                        final_hidden_states = torch.zeros_like(hidden_states)
                        s_x = hidden_states[s_tok]
                        s_out = torch.empty_like(s_x)
                        s_out_g = torch.empty((s_x.shape[0], hidden_size), dtype=torch.float32, device=d) if measure else None
                        s_out_r = torch.empty((s_x.shape[0], hidden_size), dtype=torch.float32, device=d) if measure else None

                        off = 0
                        for e_idx, cnt in enumerate(counts_cpu):
                            if cnt == 0:
                                continue
                            end = off + cnt
                            gate, up = nn.functional.linear(s_x[off:end], mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                            mid = mod.act_fn(gate) * up
                            out_e = nn.functional.linear(mid, mod.down_proj[e_idx])
                            rw_b = s_rw_bf16[off:end]
                            s_out[off:end] = out_e * rw_b

                            if measure:
                                mid_rot = apply_rht_right_batched(mid.float(), H_blk, signs)
                                rw_f = s_rw_f32[off:end]
                                if eval_h_save_buf is not None and e_idx in eval_h_exp_map:
                                    aw = mid.float() * rw_f
                                    eval_h_save_buf[eval_h_exp_map[e_idx]].addmm_(aw.T, aw)

                                y_ref_f = out_e.float()
                                y_g_f = nn.functional.linear(mid_rot, Q_dom_gptq_all[e_idx].float())
                                y_r_f = nn.functional.linear(mid_rot, Q_dom_rtn_all[e_idx].float())

                                yr_w = y_ref_f * rw_f
                                yg_w = y_g_f * rw_f
                                yrt_w = y_r_f * rw_f
                                s_out_g[off:end] = yg_w
                                s_out_r[off:end] = yrt_w

                                ev_stats["gptq_err2"] += float((yr_w - yg_w).pow(2).sum().item())
                                ev_stats["rtn_err2"] += float((yr_w - yrt_w).pow(2).sum().item())
                                ev_stats["ref_eng"] += float(yr_w.pow(2).sum().item())

                                # Per-token expert output cosine similarity
                                n_ref = y_ref_f.norm(dim=-1).clamp(min=1e-8)
                                cos_g = (y_ref_f * y_g_f).sum(dim=-1) / (n_ref * y_g_f.norm(dim=-1).clamp(min=1e-8))
                                cos_r = (y_ref_f * y_r_f).sum(dim=-1) / (n_ref * y_r_f.norm(dim=-1).clamp(min=1e-8))
                                ev_stats["exp_cos_g_sum"] += float(cos_g.sum().item())
                                ev_stats["exp_cos_r_sum"] += float(cos_r.sum().item())
                                ev_stats["exp_cos_cnt"] += int(cnt)
                            off = end

                        final_hidden_states.index_add_(0, s_tok, s_out)
                        if measure:
                            y_moe_ref = final_hidden_states.float()
                            y_moe_g = torch.zeros_like(y_moe_ref)
                            y_moe_r = torch.zeros_like(y_moe_ref)
                            y_moe_g.index_add_(0, s_tok, s_out_g)
                            y_moe_r.index_add_(0, s_tok, s_out_r)
                            ev_stats["moe_gptq_err2"] += float((y_moe_ref - y_moe_g).pow(2).sum().item())
                            ev_stats["moe_rtn_err2"] += float((y_moe_ref - y_moe_r).pow(2).sum().item())
                            ev_stats["moe_ref_eng"] += float(y_moe_ref.pow(2).sum().item())
                            ev_stats["moe_gptq_dot"] += float((y_moe_ref * y_moe_g).sum().item())
                            ev_stats["moe_gptq_norm2"] += float(y_moe_g.pow(2).sum().item())
                            ev_stats["moe_rtn_dot"] += float((y_moe_ref * y_moe_r).sum().item())
                            ev_stats["moe_rtn_norm2"] += float(y_moe_r.pow(2).sum().item())
                        return final_hidden_states

                    return _fast_eval_fwd

                exp_mod.forward = _make_eval_fwd(exp_mod, measure=is_target)
                _run_layer_batches(
                    layer=layer,
                    hidden_cpu=eval_hidden,
                    input_ids_cpu=eval_input_ids,
                    batch_size=cal_batch_size,
                    device=device,
                    rotary_emb=rotary_emb,
                    text_cfg=text_cfg,
                )

            if eval_h_save_buf is not None:
                saved_eval_hessians[f"L{l_idx}"] = eval_h_save_buf.cpu()
                del eval_h_save_buf

            # Cleanup layer, PLE mmaps, and completed safetensors shards
            if ple_emb is not None:
                ple_emb.close()
            del layer, ple_emb, Q_dom_gptq_all, Q_dom_rtn_all
            for fn in used_shards:
                if shard_last_layer.get(fn, -1) <= l_idx:
                    _evict_file_cache(model_dir / fn)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            avail_end, pwr_w, tmp_c = _record_telemetry()
            dt_l = time.monotonic() - t_l

            if is_target:
                rel_frob = math.sqrt(tot_w_err / max(tot_w_eng, 1e-12))
                cal_h_rmse_g = math.sqrt(max(tot_cal_h_err_g, 0.0) / max(tot_cal_h_eng, 1e-12))
                cal_h_rmse_r = (
                    math.sqrt(max(tot_cal_h_err_r, 0.0) / max(tot_cal_h_eng, 1e-12))
                    if eval_hidden is not None
                    else 0.0
                )
                ev_h_rmse_g = (
                    math.sqrt(max(ev_stats["gptq_err2"], 0.0) / max(ev_stats["ref_eng"], 1e-12))
                    if ev_stats["ref_eng"] > 0.0
                    else 0.0
                )
                ev_h_rmse_r = (
                    math.sqrt(max(ev_stats["rtn_err2"], 0.0) / max(ev_stats["ref_eng"], 1e-12))
                    if ev_stats["ref_eng"] > 0.0
                    else 0.0
                )
                ev_moe_cos_g = (
                    ev_stats["moe_gptq_dot"]
                    / max(math.sqrt(ev_stats["moe_ref_eng"] * ev_stats["moe_gptq_norm2"]), 1e-12)
                    if ev_stats["moe_ref_eng"] > 0.0
                    else 0.0
                )
                ev_moe_cos_r = (
                    ev_stats["moe_rtn_dot"]
                    / max(math.sqrt(ev_stats["moe_ref_eng"] * ev_stats["moe_rtn_norm2"]), 1e-12)
                    if ev_stats["moe_ref_eng"] > 0.0
                    else 0.0
                )
                ev_exp_cos_g = ev_stats["exp_cos_g_sum"] / max(ev_stats["exp_cos_cnt"], 1)
                ev_exp_cos_r = ev_stats["exp_cos_r_sum"] / max(ev_stats["exp_cos_cnt"], 1)

                m = {
                    "layer": l_idx,
                    "rel_frob": rel_frob,
                    "cal_h_rmse_gptq": cal_h_rmse_g,
                    "cal_h_rmse_rtn": cal_h_rmse_r,
                    "eval_h_rmse_gptq": ev_h_rmse_g,
                    "eval_h_rmse_rtn": ev_h_rmse_r,
                    "eval_moe_cos_gptq": ev_moe_cos_g,
                    "eval_moe_cos_rtn": ev_moe_cos_r,
                    "eval_exp_cos_gptq": ev_exp_cos_g,
                    "eval_exp_cos_rtn": ev_exp_cos_r,
                    "exp_tok_min": int(counts_np.min()),
                    "exp_tok_p10": float(np.percentile(counts_np, 10)),
                    "exp_tok_med": float(np.median(counts_np)),
                    "exp_tok_max": int(counts_np.max()),
                    "n_low_tok_fallback": n_low_tok,
                    "n_chol_escalated": n_escalated,
                    "dt_chol_s": dt_chol,
                    "dt_quant_s": dt_quant,
                    "dt_total_s": dt_l,
                }
                layer_metrics.append(m)
                pwr_str = f"{pwr_w:.1f}W/{tmp_c:.0f}C" if (pwr_w is not None and tmp_c is not None) else "n/a"
                print(
                    f"  [L{l_idx:02d}] frob={rel_frob*100:.2f}% | "
                    f"held-out H-RMSE GPTQ={ev_h_rmse_g*100:.2f}% vs RTN={ev_h_rmse_r*100:.2f}% "
                    f"(drop {(1.0 - ev_h_rmse_g / max(ev_h_rmse_r, 1e-12))*100:+.1f}%) | "
                    f"cos(moe/exp) GPTQ={ev_moe_cos_g:.5f}/{ev_exp_cos_g:.5f} vs RTN={ev_moe_cos_r:.5f}/{ev_exp_cos_r:.5f} | "
                    f"tok[min/med]={m['exp_tok_min']}/{m['exp_tok_med']:.0f} fb={n_low_tok}/{n_escalated} | "
                    f"dt={dt_l:.1f}s (q={dt_quant:.2f}s) avail={avail_end:.1f}G {pwr_str}",
                    flush=True,
                )
            else:
                print(
                    f"  [L{l_idx:02d}] passthrough (bf16 hidden updated) dt={dt_l:.1f}s avail={avail_end:.1f}G",
                    flush=True,
                )

        header_info = {}
        if write_file:
            assert fout is not None and tmp_path is not None and out_path is not None
            assert fout.tell() == file_size, f"Size mismatch: {fout.tell()} != {file_size}"
            payload_len = file_size - MOEI3DN_DATA_OFFSET
            sample_crc32 = compute_moei3_sample_crc32(fout, MOEI3DN_DATA_OFFSET, payload_len)
            header_bytes = pack_moei3_down_header(
                num_layers=num_layers,
                first_layer=first_layer,
                end_layer=end_layer,
                num_experts=num_experts,
                hidden_size=hidden_size,
                inter_size=inter_size,
                sample_crc32=sample_crc32,
                group_size=group_size,
                rht_block=rht_block,
                rht_seed=rht_seed,
                flags=0,
                reserved0=0,
                data_offset=MOEI3DN_DATA_OFFSET,
            )
            fout.seek(0)
            fout.write(header_bytes)
            fout.flush()
            os.fsync(out_fd)
            _posix_fadvise_dontneed(out_fd, 0, file_size)
            fout.close()
            fout = None
            os.replace(tmp_path, out_path)
            hdr = verify_moei3_down_file(out_path)
            header_info = {
                "out_path": str(out_path),
                "file_size": hdr.file_size,
                "file_size_gib": hdr.file_size / (1024.0 ** 3),
                "num_layers": hdr.num_layers,
                "first_layer": hdr.first_layer,
                "end_layer": hdr.end_layer,
                "stored_layers": hdr.stored_layers,
                "num_experts": hdr.num_experts,
                "H": hdr.hidden_size,
                "I": hdr.inter_size,
                "group_size": hdr.group_size,
                "rht_block": hdr.rht_block,
                "rht_seed": f"0x{hdr.rht_seed:08X}",
                "sample_crc32": f"0x{hdr.sample_crc32:08X}",
                "header_crc32": f"0x{hdr.header_crc32:08X}",
            }
    finally:
        if fout is not None:
            fout.close()
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if eval_hessian_out is not None and saved_eval_hessians:
        eval_hessian_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_eh = eval_hessian_out.with_suffix(eval_hessian_out.suffix + ".tmp")
        torch.save(
            {
                "experts": eval_h_experts,
                "eval_seqs": eval_seqs,
                "seq_len": seq_len,
                "seed": seed,
                "layers": saved_eval_hessians,
            },
            tmp_eh,
        )
        os.replace(tmp_eh, eval_hessian_out)
        print(f"[MOEI3DN1] Saved held-out H_down eval cache ({len(saved_eval_hessians)}L) -> {eval_hessian_out}", flush=True)

    elapsed = time.monotonic() - t0
    summary = {
        **header_info,
        "mode": "pilot" if not write_file else "full",
        "num_seqs": num_seqs,
        "eval_seqs": eval_seqs,
        "seq_len": seq_len,
        "damp": damp,
        "diag_shrink": diag_shrink,
        "min_tokens": min_tokens,
        "use_gptq": use_gptq,
        "mean_rel_frob": float(np.mean([m["rel_frob"] for m in layer_metrics])),
        "mean_eval_h_rmse_gptq": float(np.mean([m["eval_h_rmse_gptq"] for m in layer_metrics])),
        "mean_eval_h_rmse_rtn": float(np.mean([m["eval_h_rmse_rtn"] for m in layer_metrics])),
        "mean_eval_moe_cos_gptq": float(np.mean([m["eval_moe_cos_gptq"] for m in layer_metrics])),
        "mean_eval_moe_cos_rtn": float(np.mean([m["eval_moe_cos_rtn"] for m in layer_metrics])),
        "mean_eval_exp_cos_gptq": float(np.mean([m["eval_exp_cos_gptq"] for m in layer_metrics])),
        "mean_eval_exp_cos_rtn": float(np.mean([m["eval_exp_cos_rtn"] for m in layer_metrics])),
        "min_eval_moe_cos_gptq": float(np.min([m["eval_moe_cos_gptq"] for m in layer_metrics])),
        "total_low_tok_fallbacks": int(sum(m["n_low_tok_fallback"] for m in layer_metrics)),
        "total_chol_escalated": int(sum(m["n_chol_escalated"] for m in layer_metrics)),
        "elapsed_s": elapsed,
        "peak_uma_gib": peak_uma_gib,
        "peak_gpu_power_w": peak_pwr_w,
        "peak_gpu_temp_c": peak_temp_c,
        "layers": layer_metrics,
    }

    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"[MOEI3DN1] DONE ({mode_str}) in {elapsed:.1f}s | "
        f"mean held-out H-RMSE GPTQ={summary['mean_eval_h_rmse_gptq']*100:.2f}% vs "
        f"RTN={summary['mean_eval_h_rmse_rtn']*100:.2f}% | "
        f"mean cos(moe/exp) GPTQ={summary['mean_eval_moe_cos_gptq']:.5f}/{summary['mean_eval_exp_cos_gptq']:.5f} vs "
        f"RTN={summary['mean_eval_moe_cos_rtn']:.5f}/{summary['mean_eval_exp_cos_rtn']:.5f} | "
        f"min_moe_cos={summary['min_eval_moe_cos_gptq']:.5f} | "
        f"peak UMA={peak_uma_gib:.1f} GiB, pwr={peak_pwr_w:.1f} W, temp={peak_temp_c:.0f} C",
        flush=True,
    )
    if write_file:
        print(
            f"[MOEI3DN1] VERIFIED {out_path}: {header_info['file_size']:,d} B ({header_info['file_size_gib']:.4f} GiB) | "
            f"L{header_info['first_layer']}..L{header_info['end_layer']} ({header_info['stored_layers']}L) | "
            f"sample_crc32={header_info['sample_crc32']} header_crc32={header_info['header_crc32']}",
            flush=True,
        )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline MOEI3DN1 INT3-G128 (B16-RHT + per-expert H_down GPTQ) Down Packer")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4 safetensors directory")
    ap.add_argument("--out", type=Path, default=None, help="Output MOEI3DN1 .bin file path")
    ap.add_argument("--first-layer", type=int, default=2, help="First layer to pack inclusive (default: 2)")
    ap.add_argument("--end-layer", type=int, default=38, help="Last layer to pack inclusive (default: 38)")
    ap.add_argument("--num-seqs", type=int, default=64, help="Calibration sequences for H_down collection (default: 64)")
    ap.add_argument("--eval-seqs", type=int, default=8, help="Strictly disjoint held-out eval sequences (default: 8)")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per sequence (default: 512)")
    ap.add_argument("--cal-batch-size", type=int, default=8, help="Mini-batch size for BF16 layer forward (default: 8)")
    ap.add_argument("--seed", type=int, default=20261206, help="Calibration corpus RNG seed")
    ap.add_argument("--damp", type=float, default=0.02, help="GPTQ adaptive damping ratio (default: 0.02)")
    ap.add_argument(
        "--diag-shrink",
        type=float,
        default=0.5,
        help="Empirical Bayes off-diagonal shrinkage factor alpha for lam=clamp(alpha*I/(I+n_eff), 0.02, 0.75) (default: 0.5; 0 disables)",
    )
    ap.add_argument("--min-tokens", type=int, default=16, help="Min routed tokens per expert before identity fallback (default: 16)")
    ap.add_argument("--rht-block", type=int, default=MOEI3DN_RHT_BLOCK, help="RHT block size (default: 16)")
    ap.add_argument("--rht-seed", type=lambda s: int(s, 0), default=MOEI3DN_RHT_SEED, help="RHT sign seed (default: 0xCAFEBABE)")
    ap.add_argument("--expert-batch", type=int, default=64, help="Experts quantized per GPU batch (default: 64)")
    ap.add_argument("--no-gptq", action="store_true", help="Disable GPTQ (RTN in RHT domain; for ablation/testing only)")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device: cuda or cpu (default: cuda)")
    ap.add_argument(
        "--pilot-layers",
        type=str,
        default=None,
        help="Comma-separated pilot layers (e.g. '2,19,38') to run GPTQ vs RTN check without writing full output",
    )
    ap.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path to save layer/run diagnostics")
    ap.add_argument(
        "--eval-hessian-out",
        type=Path,
        default=None,
        help="Optional .pt path to save held-out sampled-layer H_down Hessians for offline test verification",
    )
    ap.add_argument("--max-uma-gib", type=float, default=90.0, help="Host UMA safety ceiling in GiB (default: 90.0)")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing MOEI3DN1 file and exit")
    args = ap.parse_args()

    if args.verify is not None:
        hdr = verify_moei3_down_file(args.verify)
        print(
            f"[MOEI3DN1] VERIFIED {args.verify}: L{hdr.first_layer}..L{hdr.end_layer}/{hdr.num_layers} "
            f"({hdr.stored_layers}L) x {hdr.num_experts}E x H={hdr.hidden_size} x I={hdr.inter_size} "
            f"G={hdr.group_size} RHT=B{hdr.rht_block} seed=0x{hdr.rht_seed:08X} "
            f"size={hdr.file_size:,d}B sample_crc32=0x{hdr.sample_crc32:08X} header_crc32=0x{hdr.header_crc32:08X}"
        )
        return 0

    if args.model_dir is None:
        ap.error("--model-dir is required unless --verify is given")

    pilot_set = None
    if args.pilot_layers is not None:
        pilot_set = {int(s.strip()) for s in args.pilot_layers.split(",") if s.strip()}
    elif args.out is None:
        ap.error("--out is required unless --verify or --pilot-layers is given")

    stream_pack_moe_int3_down(
        model_dir=args.model_dir,
        out_path=args.out,
        first_layer=args.first_layer,
        end_layer=args.end_layer,
        num_seqs=args.num_seqs,
        eval_seqs=args.eval_seqs,
        seq_len=args.seq_len,
        cal_batch_size=args.cal_batch_size,
        seed=args.seed,
        damp=args.damp,
        diag_shrink=args.diag_shrink,
        min_tokens=args.min_tokens,
        rht_block=args.rht_block,
        rht_seed=args.rht_seed,
        group_size=MOEI3DN_GROUP_SIZE,
        expert_batch=args.expert_batch,
        use_gptq=not args.no_gptq,
        device_str=args.device,
        pilot_layers=pilot_set,
        metrics_out=args.metrics_out,
        eval_hessian_out=args.eval_hessian_out,
        max_uma_gib=args.max_uma_gib,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
