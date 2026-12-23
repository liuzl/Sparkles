#!/usr/bin/env python3
"""
Clean-Room MIT Offline Packer for Hybrid INT3-G128 MoE Gate/Up Sidecar ("MOEI3GU1").

Quantizes all 40 layers x 256 routed experts Gate (rows 0..511) and Up (rows 512..1023)
projections of Qwen4-35B-A3B into hardware-exact asymmetric INT3-G128 (3.250 bpw) with
Block-16 Walsh-Hadamard RHT (rht_block=16, rht_seed=0xCAFEBABE) and Hessian-guided GPTQ,
matching bench/hw/int3_lop3_bench.cu (LOP3 0xEA + {0x6400, 0x5800, 0x4C00} FP16 bit-trick)
and tools/eval_int3_moe_pilot.py bit-for-bit.

Binary Contract ("MOEI3GU1", v1):
  Header (256 B little-endian, zero-padded to data_offset = 4096):
    0..8    char[8]  magic         = b"MOEI3GU1"
    8..12   uint32   version       = 1
    12..16  uint32   num_layers    = 40
    16..20  uint32   num_experts   = 256
    20..24  uint32   I             = 512
    24..28  uint32   H             = 2048
    28..32  uint32   group_size    = 128
    32..36  uint32   rht_block     = 16
    36..40  uint32   rht_seed      = 0xCAFEBABE
    40..44  uint32   flags         = 0
    44..48  uint32   reserved0     = 0
    48..56  uint64   data_offset   = 4096
    56..64  uint64   file_size     = 4096 + num_layers * 2 * (num_experts * I * (H // group_size)) * 52
    64..68  uint32   sample_crc32  = crc32(payload[:4096] + payload[-4096:])
    68..72  uint32   header_crc32  = crc32(header[0:68])
    72..256 uint8[184] reserved    = zeros

  Payload (starting at byte 4096):
    For each layer l in 0..num_layers-1, for each projection p in (0=gate, 1=up):
      G_lp = num_experts * I * (H // 128), indexed by g_idx = (e * I + r) * (H // 128) + sub_g.
      4 contiguous SoA arrays in exact order:
        1. w0: uint4[G_lp]    (G_lp * 16 bytes)
        2. w1: uint4[G_lp]    (G_lp * 16 bytes)
        3. w2: uint4[G_lp]    (G_lp * 16 bytes)
        4. sz: uint32[G_lp]   (G_lp *  4 bytes; low 16 bits = fp16 scale, high 16 bits = fp16 zp)

  Dequantization formula (in B16-RHT domain):
    w_rot_hat[i] = (float(q[i]) - 4.0) * scale + zp,  q[i] in {0..7},  q_c[i] = q[i] - 4 in {-4..+3}.

Zero hardcoded local paths: pass --model-dir, --out, and --hessian-cache explicitly.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open


# ============================================================================
# MOEI3GU1 Binary Format Constants
# ============================================================================

MOEI3_MAGIC = b"MOEI3GU1"
MOEI3_VERSION = 1
MOEI3_HEADER_SIZE = 256
MOEI3_DATA_OFFSET = 4096
MOEI3_GROUP_SIZE = 128
MOEI3_BYTES_PER_GROUP = 52  # w0(16) + w1(16) + w2(16) + sz(4)
MOEI3_RHT_BLOCK = 16
MOEI3_RHT_SEED = 0xCAFEBABE

# Header: 8 + 10*4 + 2*8 + 2*4 + 184 = 256 bytes
MOEI3_HEADER_STRUCT = struct.Struct("<8sIIIIIIIIIIQQII184s")
assert MOEI3_HEADER_STRUCT.size == MOEI3_HEADER_SIZE
MOEI3_HEADER_CRC_END = 68

DEFAULT_SHRINK_GRID: Tuple[float, ...] = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64)


def _posix_fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _get_mem_avail_gib() -> float:
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return -1.0


@dataclasses.dataclass
class MOEI3Header:
    magic: bytes
    version: int
    num_layers: int
    num_experts: int
    inter_size: int
    hidden_size: int
    group_size: int
    rht_block: int
    rht_seed: int
    flags: int
    reserved0: int
    data_offset: int
    file_size: int
    sample_crc32: int
    header_crc32: int


def expected_moei3_file_size(
    num_layers: int,
    num_experts: int,
    inter_size: int,
    hidden_size: int,
    group_size: int = MOEI3_GROUP_SIZE,
    data_offset: int = MOEI3_DATA_OFFSET,
) -> int:
    assert hidden_size % group_size == 0
    g_lp = num_experts * inter_size * (hidden_size // group_size)
    return data_offset + num_layers * 2 * g_lp * MOEI3_BYTES_PER_GROUP


def pack_moei3_header(
    num_layers: int,
    num_experts: int,
    inter_size: int,
    hidden_size: int,
    sample_crc32: int,
    group_size: int = MOEI3_GROUP_SIZE,
    rht_block: int = MOEI3_RHT_BLOCK,
    rht_seed: int = MOEI3_RHT_SEED,
    flags: int = 0,
    reserved0: int = 0,
    data_offset: int = MOEI3_DATA_OFFSET,
) -> bytes:
    file_size = expected_moei3_file_size(
        num_layers, num_experts, inter_size, hidden_size, group_size=group_size, data_offset=data_offset
    )
    raw0 = MOEI3_HEADER_STRUCT.pack(
        MOEI3_MAGIC,
        MOEI3_VERSION,
        num_layers,
        num_experts,
        inter_size,
        hidden_size,
        group_size,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        reserved0 & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        0,
        b"\x00" * 184,
    )
    hcrc = zlib.crc32(raw0[:MOEI3_HEADER_CRC_END]) & 0xFFFFFFFF
    return MOEI3_HEADER_STRUCT.pack(
        MOEI3_MAGIC,
        MOEI3_VERSION,
        num_layers,
        num_experts,
        inter_size,
        hidden_size,
        group_size,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        reserved0 & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        hcrc,
        b"\x00" * 184,
    )


def parse_moei3_header(raw: bytes) -> MOEI3Header:
    if len(raw) < MOEI3_HEADER_SIZE:
        raise ValueError(f"Header too short: {len(raw)} < {MOEI3_HEADER_SIZE}")
    fields = MOEI3_HEADER_STRUCT.unpack(raw[:MOEI3_HEADER_SIZE])
    magic = fields[0]
    (
        version,
        num_layers,
        num_experts,
        inter_size,
        hidden_size,
        group_size,
        rht_block,
        rht_seed,
        flags,
        reserved0,
    ) = fields[1:11]
    data_offset, file_size = fields[11:13]
    sample_crc32, header_crc32 = fields[13:15]
    reserved = fields[15]

    if magic != MOEI3_MAGIC:
        raise ValueError(f"Bad magic: {magic!r} != {MOEI3_MAGIC!r}")
    if version != MOEI3_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    expect_hcrc = zlib.crc32(raw[:MOEI3_HEADER_CRC_END]) & 0xFFFFFFFF
    if header_crc32 != expect_hcrc:
        raise ValueError(f"Header CRC32 mismatch: got 0x{header_crc32:08X}, expected 0x{expect_hcrc:08X}")
    if any(b != 0 for b in reserved):
        raise ValueError("Non-zero reserved bytes in MOEI3GU1 header")

    return MOEI3Header(
        magic=magic,
        version=version,
        num_layers=num_layers,
        num_experts=num_experts,
        inter_size=inter_size,
        hidden_size=hidden_size,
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


def compute_moei3_sample_crc32(f, data_offset: int, payload_len: int) -> int:
    n = min(4096, payload_len)
    f.seek(data_offset)
    head = f.read(n)
    f.seek(data_offset + payload_len - n)
    tail = f.read(n)
    crc = zlib.crc32(head, 0)
    crc = zlib.crc32(tail, crc)
    return crc & 0xFFFFFFFF


# ============================================================================
# Block-16 Walsh-Hadamard RHT (Matches bench/hw/int3_lop3_bench.cu)
# ============================================================================

def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    assert (n & (n - 1)) == 0 and n > 0
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def deterministic_rht_signs_np(n: int, seed: int = MOEI3_RHT_SEED) -> np.ndarray:
    """Exact match to rht_sign(col, seed) in bench/hw/int3_lop3_bench.cu."""
    idx = np.arange(n, dtype=np.uint32)
    h = (idx ^ np.uint32(seed & 0xFFFFFFFF)) * np.uint32(0x27D4EB2D)
    h ^= h >> np.uint32(15)
    return np.where((h & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)


def deterministic_rht_signs(n: int, seed: int, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(deterministic_rht_signs_np(n, seed)).to(device)


def apply_rht_right(W: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W.shape
    B = H_blk.shape[0]
    assert K % B == 0
    Ws = W * signs.unsqueeze(0)
    if B == K:
        return Ws @ H_blk.T
    return (Ws.reshape(N, K // B, B) @ H_blk.T).reshape(N, K)


def inv_rht_right(W_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    N, K = W_rot.shape
    B = H_blk.shape[0]
    assert K % B == 0
    if B == K:
        W_un = W_rot @ H_blk
    else:
        W_un = (W_rot.reshape(N, K // B, B) @ H_blk).reshape(N, K)
    return W_un * signs.unsqueeze(0)


def apply_rht_hessian(H: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    K = H.shape[0]
    B = H_blk.shape[0]
    assert K % B == 0
    Hs = H * signs.unsqueeze(1) * signs.unsqueeze(0)
    if B == K:
        return (H_blk @ Hs) @ H_blk.T
    nb = K // B
    t = Hs.reshape(nb, B, nb, B)
    t = torch.einsum("ij,ajbk->aibk", H_blk, t)
    t = torch.einsum("aibk,lk->aibl", t, H_blk)
    return t.reshape(K, K)


# ============================================================================
# Exact INT3-G128 Early-Start LOP3 Bit-Packer & CPU Reference Unpacker
# ============================================================================

def pack_int3_g128_words_torch(
    q_c: torch.Tensor,
    sc_f16: torch.Tensor,
    zp_f16: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pack quantized centered INT3 groups q_c in {-4..+3} of shape [G, 128] and FP16
    (sc_f16, zp_f16) of shape [G] into exact early-start LOP3 SoA arrays:
      w0: uint32[G, 4]  (uint4[G])
      w1: uint32[G, 4]  (uint4[G])
      w2: uint32[G, 4]  (uint4[G])
      sz: uint32[G]     (low 16b = scale fp16, high 16b = zp fp16)

    Matches bench/hw/int3_lop3_bench.cu host_decode_g128 / int3_g128_dot_u4_t* bit-for-bit.
    """
    G, K = q_c.shape
    assert K == 128
    assert sc_f16.shape == (G,) and zp_f16.shape == (G,)

    # Shift to unsigned 3-bit integers q in {0..7}, use int64 for overflow-free bit shifts
    q = (q_c.to(torch.int64) + 4).clamp(0, 7).reshape(G, 4, 32)

    wa = (
        (q[:, :, 0] << 0)
        | (q[:, :, 2] << 3)
        | (q[:, :, 4] << 6)
        | (q[:, :, 6] << 9)
        | (q[:, :, 8] << 12)
        | ((q[:, :, 30] & 1) << 15)
        | (q[:, :, 1] << 16)
        | (q[:, :, 3] << 19)
        | (q[:, :, 5] << 22)
        | (q[:, :, 7] << 25)
        | (q[:, :, 9] << 28)
        | ((q[:, :, 31] & 1) << 31)
    )
    wb = (
        (q[:, :, 10] << 0)
        | (q[:, :, 12] << 3)
        | (q[:, :, 14] << 6)
        | (q[:, :, 16] << 9)
        | (q[:, :, 18] << 12)
        | (((q[:, :, 30] >> 1) & 1) << 15)
        | (q[:, :, 11] << 16)
        | (q[:, :, 13] << 19)
        | (q[:, :, 15] << 22)
        | (q[:, :, 17] << 25)
        | (q[:, :, 19] << 28)
        | (((q[:, :, 31] >> 1) & 1) << 31)
    )
    wc = (
        (q[:, :, 20] << 0)
        | (q[:, :, 22] << 3)
        | (q[:, :, 24] << 6)
        | (q[:, :, 26] << 9)
        | (q[:, :, 28] << 12)
        | (((q[:, :, 30] >> 2) & 1) << 15)
        | (q[:, :, 21] << 16)
        | (q[:, :, 23] << 19)
        | (q[:, :, 25] << 22)
        | (q[:, :, 27] << 25)
        | (q[:, :, 29] << 28)
        | (((q[:, :, 31] >> 2) & 1) << 31)
    )

    # Early-start layout: 4 chunks x 3 words = 12 uint32 words -> split into w0[0..3], w1[4..7], w2[8..11]
    words_u32 = torch.stack((wa, wb, wc), dim=-1).reshape(G, 12).cpu().numpy().astype("<u4", copy=False)
    w0 = np.ascontiguousarray(words_u32[:, 0:4])
    w1 = np.ascontiguousarray(words_u32[:, 4:8])
    w2 = np.ascontiguousarray(words_u32[:, 8:12])

    sc_u16 = sc_f16.detach().cpu().numpy().astype("<f2", copy=False).view("<u2").astype("<u4")
    zp_u16 = zp_f16.detach().cpu().numpy().astype("<f2", copy=False).view("<u2").astype("<u4")
    sz = np.ascontiguousarray(sc_u16 | (zp_u16 << np.uint32(16)), dtype="<u4")
    return w0, w1, w2, sz


def _unpack10_cpu(w: np.ndarray) -> np.ndarray:
    """Matches host_unpack10 in bench/hw/int3_lop3_bench.cu: returns float32 [..., 10] in {-4..+3}."""
    w = np.asarray(w, dtype=np.uint32)
    out = np.empty(w.shape + (10,), dtype=np.float32)
    out[..., 0] = ((w >> 0) & 7).astype(np.int32) - 4
    out[..., 1] = ((w >> 16) & 7).astype(np.int32) - 4
    out[..., 2] = ((w >> 3) & 7).astype(np.int32) - 4
    out[..., 3] = ((w >> 19) & 7).astype(np.int32) - 4
    out[..., 4] = ((w >> 6) & 7).astype(np.int32) - 4
    out[..., 5] = ((w >> 22) & 7).astype(np.int32) - 4
    out[..., 6] = ((w >> 9) & 7).astype(np.int32) - 4
    out[..., 7] = ((w >> 25) & 7).astype(np.int32) - 4
    out[..., 8] = ((w >> 12) & 7).astype(np.int32) - 4
    out[..., 9] = ((w >> 28) & 7).astype(np.int32) - 4
    return out


def _unpack32_cpu(wa: np.ndarray, wb: np.ndarray, wc: np.ndarray) -> np.ndarray:
    """Matches host_unpack32 in bench/hw/int3_lop3_bench.cu: returns float32 [..., 32] in {-4..+3}."""
    out = np.empty(wa.shape + (32,), dtype=np.float32)
    out[..., 0:10] = _unpack10_cpu(wa)
    out[..., 10:20] = _unpack10_cpu(wb)
    out[..., 20:30] = _unpack10_cpu(wc)
    q30 = ((wa >> 15) & 1) | (((wb >> 15) & 1) << 1) | (((wc >> 15) & 1) << 2)
    q31 = ((wa >> 31) & 1) | (((wb >> 31) & 1) << 1) | (((wc >> 31) & 1) << 2)
    out[..., 30] = q30.astype(np.int32) - 4
    out[..., 31] = q31.astype(np.int32) - 4
    return out


def unpack_int3_g128_cpu(
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    sz: np.ndarray,
) -> np.ndarray:
    """
    Bit-exact CPU FP32 reference unpacker matching host_decode_g128 in bench/hw/int3_lop3_bench.cu.
    Inputs:
      w0, w1, w2: uint32[..., 4]
      sz:         uint32[...]
    Returns:
      dequantized weights in RHT domain: float32[..., 128]
    """
    w0 = np.asarray(w0, dtype=np.uint32)
    w1 = np.asarray(w1, dtype=np.uint32)
    w2 = np.asarray(w2, dtype=np.uint32)
    sz = np.asarray(sz, dtype=np.uint32)

    sc = (sz & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32)
    zp = (sz >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32)

    out = np.empty(sz.shape + (128,), dtype=np.float32)
    out[..., 0:32] = _unpack32_cpu(w0[..., 0], w0[..., 1], w0[..., 2])
    out[..., 32:64] = _unpack32_cpu(w0[..., 3], w1[..., 0], w1[..., 1])
    out[..., 64:96] = _unpack32_cpu(w1[..., 2], w1[..., 3], w2[..., 0])
    out[..., 96:128] = _unpack32_cpu(w2[..., 1], w2[..., 2], w2[..., 3])
    return out * sc[..., None] + zp[..., None]


def unpack_int3_g128_lop3_sim_cpu(
    w0: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    sz: np.ndarray,
) -> np.ndarray:
    """
    Direct bit-level simulation of the GPU LOP3 0xEA + {0x6400, 0x5800, 0x4C00} FP16 bit-trick
    from bench/hw/int3_lop3_bench.cu (unpack10_int3_h2 + unpack_sideband_h2) to prove exact parity.
    """
    def lop3_h2(w: np.ndarray, mask: int, imm: int, bias: float) -> Tuple[np.ndarray, np.ndarray]:
        bits = (w & np.uint32(mask)) | np.uint32(imm)
        lo = (bits & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32) - bias
        hi = (bits >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32) - bias
        return lo, hi

    def unpack32_lop3(wa: np.ndarray, wb: np.ndarray, wc: np.ndarray) -> np.ndarray:
        out = np.empty(wa.shape + (32,), dtype=np.float32)
        ws_list = []
        for idx, ww in enumerate((wa, wb, wc)):
            base = idx * 10
            out[..., base + 0], out[..., base + 1] = lop3_h2(ww, 0x00070007, 0x64006400, 1028.0)
            out[..., base + 2], out[..., base + 3] = lop3_h2(ww, 0x00380038, 0x58005800, 132.0)
            out[..., base + 4], out[..., base + 5] = lop3_h2(ww, 0x01C001C0, 0x4C004C00, 20.0)
            ws = ww >> np.uint32(9)
            ws_list.append(ws)
            out[..., base + 6], out[..., base + 7] = lop3_h2(ws, 0x00070007, 0x64006400, 1028.0)
            out[..., base + 8], out[..., base + 9] = lop3_h2(ws, 0x00380038, 0x58005800, 132.0)
        t = (ws_list[0] & np.uint32(0x00400040)) | np.uint32(0x4C004C00)
        t = ((ws_list[1] << np.uint32(1)) & np.uint32(0x00800080)) | t
        t = ((ws_list[2] << np.uint32(2)) & np.uint32(0x01000100)) | t
        out[..., 30] = (t & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32) - 20.0
        out[..., 31] = (t >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32) - 20.0
        return out

    w0 = np.asarray(w0, dtype=np.uint32)
    w1 = np.asarray(w1, dtype=np.uint32)
    w2 = np.asarray(w2, dtype=np.uint32)
    sz = np.asarray(sz, dtype=np.uint32)
    sc = (sz & np.uint32(0xFFFF)).astype("<u2").view("<f2").astype(np.float32)
    zp = (sz >> np.uint32(16)).astype("<u2").view("<f2").astype(np.float32)

    out = np.empty(sz.shape + (128,), dtype=np.float32)
    out[..., 0:32] = unpack32_lop3(w0[..., 0], w0[..., 1], w0[..., 2])
    out[..., 32:64] = unpack32_lop3(w0[..., 3], w1[..., 0], w1[..., 1])
    out[..., 64:96] = unpack32_lop3(w1[..., 2], w1[..., 3], w2[..., 0])
    out[..., 96:128] = unpack32_lop3(w2[..., 1], w2[..., 2], w2[..., 3])
    return out * sc[..., None] + zp[..., None]


# ============================================================================
# Hardware-Exact Asymmetric INT3-G128 GPTQ (Matches eval_int3_moe_pilot.py)
# ============================================================================

def precompute_gptq_hinv_u(H: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    K = H.shape[0]
    H_f32 = H.to(torch.float32)
    # Ensure exact symmetry
    H_f32 = 0.5 * (H_f32 + H_f32.T)
    dmean = torch.diag(H_f32).mean().clamp(min=1e-8)
    idx = torch.arange(K, device=H.device)

    for d_try in (damp, damp * 2.0, damp * 5.0, 0.1, 0.25):
        H_reg = H_f32.clone()
        H_reg[idx, idx] += d_try * dmean
        try:
            L = torch.linalg.cholesky(H_reg)
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.T)
            return torch.linalg.cholesky(Hinv, upper=True)
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even with damp=0.25")


@torch.no_grad()
def fit_int3_group_params_f16(
    W_blk: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    shrink_grid: Sequence[float] = DEFAULT_SHRINK_GRID,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fit hardware-exact FP16 (scale, zp) per row for asymmetric INT3:
      w_hat = q_c * scale + zp,  q_c in {-4, -3, -2, -1, 0, +1, +2, +3}.
    Returns (best_sc_f16, best_zp_f16) of dtype torch.float16.
    """
    w_min = W_blk.amin(dim=-1)
    w_max = W_blk.amax(dim=-1)
    mid = 0.5 * (w_min + w_max)
    half = (0.5 * (w_max - w_min)).clamp(min=1e-7)

    best_err = torch.full_like(mid, float("inf"))
    best_sc_f16 = (2.0 * half / 7.0).clamp(min=1e-7).to(torch.float16)
    best_sc_f32 = best_sc_f16.float().clamp(min=1e-7)
    best_zp_f16 = (mid + 0.5 * best_sc_f32).to(torch.float16)

    hw = h_diag.unsqueeze(0) if h_diag is not None else None

    for alpha in shrink_grid:
        lo = mid - alpha * half
        hi = mid + alpha * half
        sc_f16 = ((hi - lo) / 7.0).clamp(min=1e-7).to(torch.float16)
        sc_safe = sc_f16.float().clamp(min=1e-7)
        zp_f16 = (lo + 4.0 * sc_safe).to(torch.float16)
        zp_f32 = zp_f16.float()

        q_c = torch.round((W_blk - zp_f32.unsqueeze(1)) / sc_safe.unsqueeze(1)).clamp(-4.0, 3.0)
        recon = q_c * sc_safe.unsqueeze(1) + zp_f32.unsqueeze(1)
        diff2 = (W_blk - recon).pow(2)
        err = (diff2 * hw).sum(dim=-1) if hw is not None else diff2.sum(dim=-1)

        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc_f16 = torch.where(better, sc_f16, best_sc_f16)
        best_zp_f16 = torch.where(better, zp_f16, best_zp_f16)

    return best_sc_f16, best_zp_f16


@torch.no_grad()
def quantize_int3_g128_gptq_packed(
    W: torch.Tensor,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    Hinv_U: Optional[torch.Tensor],
    h_rot_diag: Optional[torch.Tensor],
    group_size: int = MOEI3_GROUP_SIZE,
    use_gptq: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Rotate W [N, K] into B16-RHT domain, run asymmetric INT3-G128 GPTQ (or RTN if use_gptq=False),
    and return packed SoA arrays (w0, w1, w2, sz) plus the rotated quantized tensor Q_dom [N, K]
    for immediate verification/diagnostics.
    """
    N, K = W.shape
    assert K % group_size == 0
    num_groups = K // group_size

    W_dom = apply_rht_right(W, H_blk, signs)
    q_c_all = torch.empty((N, num_groups, group_size), dtype=torch.int8, device=W.device)
    sc_all = torch.empty((N, num_groups), dtype=torch.float16, device=W.device)
    zp_all = torch.empty((N, num_groups), dtype=torch.float16, device=W.device)
    Q_dom = torch.empty_like(W_dom)

    if not use_gptq:
        for g in range(num_groups):
            b0 = g * group_size
            b1 = b0 + group_size
            W_blk = W_dom[:, b0:b1]
            hd = h_rot_diag[b0:b1] if h_rot_diag is not None else None
            sc_f16, zp_f16 = fit_int3_group_params_f16(W_blk, h_diag=hd)
            sc = sc_f16.float()
            zp = zp_f16.float()
            q_c = torch.round((W_blk - zp.unsqueeze(1)) / sc.unsqueeze(1)).clamp(-4.0, 3.0)
            Q_dom[:, b0:b1] = q_c * sc.unsqueeze(1) + zp.unsqueeze(1)
            q_c_all[:, g, :] = q_c.to(torch.int8)
            sc_all[:, g] = sc_f16
            zp_all[:, g] = zp_f16
    else:
        assert Hinv_U is not None
        Work = W_dom.clone()
        for g in range(num_groups):
            b0 = g * group_size
            b1 = b0 + group_size
            W_blk = Work[:, b0:b1]
            hd = h_rot_diag[b0:b1] if h_rot_diag is not None else None
            sc_f16, zp_f16 = fit_int3_group_params_f16(W_blk, h_diag=hd)
            sc = sc_f16.float()
            zp = zp_f16.float()
            sc_all[:, g] = sc_f16
            zp_all[:, g] = zp_f16

            Err = torch.zeros_like(W_blk)
            U_blk = Hinv_U[b0:b1, b0:b1]
            for j in range(group_size):
                w_col = W_blk[:, j]
                q_c = torch.round((w_col - zp) / sc).clamp(-4.0, 3.0)
                q_col = q_c * sc + zp
                Q_dom[:, b0 + j] = q_col
                q_c_all[:, g, j] = q_c.to(torch.int8)
                err_j = (w_col - q_col) / U_blk[j, j].clamp(min=1e-8)
                Err[:, j] = err_j
                if j + 1 < group_size:
                    W_blk[:, j + 1 :] -= err_j.unsqueeze(1) * U_blk[j, j + 1 :].unsqueeze(0)
            if b1 < K:
                Work[:, b1:] -= Err @ Hinv_U[b0:b1, b1:]

    G = N * num_groups
    w0, w1, w2, sz = pack_int3_g128_words_torch(
        q_c_all.reshape(G, group_size),
        sc_all.reshape(G),
        zp_all.reshape(G),
    )
    return w0, w1, w2, sz, Q_dom


# ============================================================================
# Fast 40-Layer MoE Input Hessian Collector (H_x[L] ONLY, 640 MiB total!)
# ============================================================================

def collect_or_load_moe_hx(
    model_dir: Path,
    hessian_cache: Optional[Path],
    num_seqs: int = 96,
    seq_len: int = 512,
    batch_size: int = 4,
    seed: int = 20261206,
    device_str: str = "cuda",
) -> torch.Tensor:
    """
    Load cached 40L layer-level MoE input Hessians H_x [L, H, H] FP32 from hessian_cache,
    or collect ONLY the 40 layer-level MoE input Hessians via BF16 forward pass with
    ShardedMmapPLEEmbedding (skipping down_full and dense stats) and save to hessian_cache.
    """
    if hessian_cache is not None and hessian_cache.is_file():
        print(f"[MOEI3GU1] Loading cached 40L MoE input Hessians from {hessian_cache}...", flush=True)
        payload = torch.load(hessian_cache, map_location="cpu", weights_only=True)
        hx = payload["H_x"] if isinstance(payload, dict) else payload
        print(f"  loaded H_x shape={tuple(hx.shape)} dtype={hx.dtype}", flush=True)
        return hx.to(torch.float32)

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from transformers import AutoTokenizer
    from tools.collect_hessian import (
        DEFAULT_PROMPTS_GUARD,
        build_calibration_sequences,
        load_text_only_bf16_model,
    )

    t0 = time.monotonic()
    print(
        f"[MOEI3GU1] Collecting 40L MoE input Hessians H_x (num_seqs={num_seqs}, seq_len={seq_len}, "
        f"batch_size={batch_size}, skipping down_full)...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    sequences = build_calibration_sequences(
        tokenizer,
        num_seqs=num_seqs,
        seq_len=seq_len,
        seed=seed,
        prompts_guard_path=DEFAULT_PROMPTS_GUARD,
    )

    model = load_text_only_bf16_model(model_dir, device=device_str)
    num_layers = len(model.model.layers)
    hidden_size = int(model.config.hidden_size)
    dev = torch.device(device_str)

    hx_accum = [torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=dev) for _ in range(num_layers)]
    n_tokens = [0 for _ in range(num_layers)]
    orig_forwards = []

    for l_idx, layer in enumerate(model.model.layers):
        exp_mod = layer.mlp.experts
        orig_forwards.append((exp_mod, exp_mod.forward))

        def _make_fast_fwd(li: int, mod):
            def _fast_forward(
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                T = hidden_states.shape[0]
                top_k = top_k_index.shape[1]
                E = mod.num_experts
                d = hidden_states.device

                xf = hidden_states.float()
                hx_accum[li].addmm_(xf.T, xf)
                n_tokens[li] += int(T)

                flat_exp = top_k_index.reshape(-1)
                flat_tok = torch.arange(T, device=d, dtype=torch.long).repeat_interleave(top_k)
                flat_rw = top_k_weights.reshape(-1)
                order = torch.argsort(flat_exp, stable=True)
                s_exp = flat_exp[order]
                s_tok = flat_tok[order]
                s_rw = flat_rw[order].to(hidden_states.dtype).unsqueeze(-1)
                counts_cpu = torch.bincount(s_exp, minlength=E).tolist()

                final_hidden_states = torch.zeros_like(hidden_states)
                s_x = hidden_states[s_tok]
                s_out = torch.empty_like(s_x)
                off = 0
                for e_idx, cnt in enumerate(counts_cpu):
                    if cnt == 0:
                        continue
                    end = off + cnt
                    gate, up = torch.nn.functional.linear(s_x[off:end], mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                    mid = mod.act_fn(gate) * up
                    out_e = torch.nn.functional.linear(mid, mod.down_proj[e_idx])
                    s_out[off:end] = out_e * s_rw[off:end]
                    off = end
                final_hidden_states.index_add_(0, s_tok, s_out)
                return final_hidden_states
            return _fast_forward

        exp_mod.forward = _make_fast_fwd(l_idx, exp_mod)

    t_fwd = time.monotonic()
    with torch.no_grad():
        done = 0
        for start in range(0, len(sequences), batch_size):
            avail = _get_mem_avail_gib()
            if avail > 0.0 and avail < 12.0:
                raise RuntimeError(f"Aborting before OOM: MemAvailable={avail:.2f} GiB at seq {start}")
            batch = sequences[start : start + batch_size]
            input_ids = torch.tensor(batch, dtype=torch.long, device=dev)
            _ = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
            del input_ids
            done += len(batch)
            if done % (batch_size * 4) == 0 or done == len(sequences):
                el = max(1e-6, time.monotonic() - t_fwd)
                print(
                    f"  [H_x cal {done:3d}/{len(sequences)}] {done * seq_len:,d} tok in {el:.1f}s "
                    f"({done * seq_len / el:.1f} tok/s, avail={_get_mem_avail_gib():.1f} GiB)",
                    flush=True,
                )

    for exp_mod, orig_fwd in orig_forwards:
        exp_mod.forward = orig_fwd
    ple_emb = model.model.layers[1].ple.ple_embedding.ngram_embedding
    if hasattr(ple_emb, "close"):
        ple_emb.close()
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    hx_cpu = torch.stack(
        [(hx_accum[l] / float(max(n_tokens[l], 1))).cpu() for l in range(num_layers)],
        dim=0,
    ).contiguous()
    del hx_accum
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if hessian_cache is not None:
        hessian_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp_cache = hessian_cache.with_suffix(hessian_cache.suffix + ".tmp")
        torch.save(
            {
                "H_x": hx_cpu,
                "num_seqs": len(sequences),
                "seq_len": seq_len,
                "n_tokens": n_tokens,
                "seed": seed,
            },
            tmp_cache,
        )
        os.replace(tmp_cache, hessian_cache)
        print(
            f"[MOEI3GU1] Saved 40L H_x cache ({hx_cpu.numel() * 4 / (1024**2):.1f} MiB) -> {hessian_cache} "
            f"in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

    return hx_cpu


# ============================================================================
# Streaming MOEI3GU1 Packer & Verifier
# ============================================================================

def pack_moe_int3_gu_file(
    model_dir: Path,
    out_path: Path,
    hx_all: Optional[torch.Tensor],
    damp: float = 0.01,
    rht_block: int = MOEI3_RHT_BLOCK,
    rht_seed: int = MOEI3_RHT_SEED,
    group_size: int = MOEI3_GROUP_SIZE,
    expert_batch: int = 32,
    use_gptq: bool = True,
    device_str: str = "cuda",
    num_layers_override: Optional[int] = None,
) -> dict:
    t0 = time.monotonic()
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
    weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    # Discover layers and geometry from gate_up_proj keys
    gu_keys = sorted(
        [k for k in weight_map if k.endswith(".mlp.experts.gate_up_proj") and k.startswith("model.language_model.layers.")],
        key=lambda s: int(s.split(".layers.")[1].split(".")[0]),
    )
    if not gu_keys:
        raise ValueError(f"No MoE gate_up_proj keys found in {idx_path}")
    if num_layers_override is not None:
        gu_keys = gu_keys[:num_layers_override]
    num_layers = len(gu_keys)

    with safe_open(model_dir / weight_map[gu_keys[0]], framework="pt", device="cpu") as sf:
        sh0 = sf.get_slice(gu_keys[0]).get_shape()
    num_experts, two_i, hidden_size = int(sh0[0]), int(sh0[1]), int(sh0[2])
    assert two_i % 2 == 0 and hidden_size % group_size == 0
    inter_size = two_i // 2
    num_groups = hidden_size // group_size
    g_lp = num_experts * inter_size * num_groups
    file_size = expected_moei3_file_size(num_layers, num_experts, inter_size, hidden_size, group_size=group_size)
    payload_len = file_size - MOEI3_DATA_OFFSET

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    H_blk = build_hadamard_matrix(rht_block, device)
    signs = deterministic_rht_signs(hidden_size, rht_seed, device)

    print(
        f"[MOEI3GU1] Packing {num_layers}L x 2(gate/up) x {num_experts}E x {inter_size}x{hidden_size} -> {out_path}\n"
        f"  device={device}, group_size={group_size}, rht_block={rht_block}, rht_seed=0x{rht_seed:08X}, "
        f"use_gptq={use_gptq}, damp={damp}, expert_batch={expert_batch}\n"
        f"  G_lp={g_lp:,d} groups/proj, file_size={file_size:,d} B ({file_size / (1024**3):.4f} GiB)",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    # Reusable per-projection host SoA buffers (~104 MiB total)
    buf_w0 = np.empty((num_experts, inter_size, num_groups, 4), dtype="<u4")
    buf_w1 = np.empty((num_experts, inter_size, num_groups, 4), dtype="<u4")
    buf_w2 = np.empty((num_experts, inter_size, num_groups, 4), dtype="<u4")
    buf_sz = np.empty((num_experts, inter_size, num_groups), dtype="<u4")

    layer_metrics: List[dict] = []

    with tmp_path.open("w+b") as fout:
        fout.write(b"\x00" * MOEI3_DATA_OFFSET)
        out_fd = fout.fileno()
        last_evict_off = 0

        for l_idx, gu_key in enumerate(gu_keys):
            t_l = time.monotonic()
            if use_gptq:
                assert hx_all is not None and hx_all.shape[0] > l_idx
                H_x = hx_all[l_idx].to(device=device, dtype=torch.float32)
                H_rot = apply_rht_hessian(H_x, H_blk, signs)
                Hinv_U = precompute_gptq_hinv_u(H_rot, damp=damp)
                h_rot_diag = torch.diag(H_rot).clamp(min=1e-8)
            else:
                H_rot = None
                Hinv_U = None
                h_rot_diag = None

            shard_path = model_dir / weight_map[gu_key]
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                sl = sf.get_slice(gu_key)
                # Process p=0 (gate: rows 0..I-1) then p=1 (up: rows I..2I-1)
                proj_h_rmse = {}
                proj_w_rmse = {}
                for p_idx, (p_name, r0, r1) in enumerate((("gate", 0, inter_size), ("up", inter_size, 2 * inter_size))):
                    tot_w_err = 0.0
                    tot_w_eng = 0.0
                    tot_h_err = 0.0
                    tot_h_eng = 0.0

                    for e0 in range(0, num_experts, expert_batch):
                        e1 = min(num_experts, e0 + expert_batch)
                        eb = e1 - e0
                        W_chunk = sl[e0:e1, r0:r1, :].to(device=device, dtype=torch.float32).reshape(eb * inter_size, hidden_size)

                        w0, w1, w2, sz, Q_dom = quantize_int3_g128_gptq_packed(
                            W_chunk,
                            H_blk=H_blk,
                            signs=signs,
                            Hinv_U=Hinv_U,
                            h_rot_diag=h_rot_diag,
                            group_size=group_size,
                            use_gptq=use_gptq,
                        )
                        buf_w0[e0:e1] = w0.reshape(eb, inter_size, num_groups, 4)
                        buf_w1[e0:e1] = w1.reshape(eb, inter_size, num_groups, 4)
                        buf_w2[e0:e1] = w2.reshape(eb, inter_size, num_groups, 4)
                        buf_sz[e0:e1] = sz.reshape(eb, inter_size, num_groups)

                        # Diagnostics in rotated basis (orthogonal RHT preserves Frobenius & H_rot norm!)
                        W_dom = apply_rht_right(W_chunk, H_blk, signs)
                        E_dom = W_dom - Q_dom
                        tot_w_err += float(E_dom.pow(2).sum().item())
                        tot_w_eng += float(W_dom.pow(2).sum().item())
                        if H_rot is not None:
                            tot_h_err += float(((E_dom @ H_rot) * E_dom).sum().item())
                            tot_h_eng += float(((W_dom @ H_rot) * W_dom).sum().item())

                        del W_chunk, W_dom, Q_dom, E_dom

                    # Write 4 contiguous SoA arrays in exact order: w0, w1, w2, sz
                    fout.write(memoryview(buf_w0).cast("B"))
                    fout.write(memoryview(buf_w1).cast("B"))
                    fout.write(memoryview(buf_w2).cast("B"))
                    fout.write(memoryview(buf_sz).cast("B"))

                    proj_w_rmse[p_name] = math.sqrt(tot_w_err / max(tot_w_eng, 1e-12))
                    proj_h_rmse[p_name] = (
                        math.sqrt(max(tot_h_err, 0.0) / max(tot_h_eng, 1e-12)) if H_rot is not None else 0.0
                    )

            # Evict read safetensors shard & written output pages from Linux page cache
            try:
                rfd = os.open(str(shard_path), os.O_RDONLY)
                _posix_fadvise_dontneed(rfd, 0, 0)
                os.close(rfd)
            except OSError:
                pass
            fout.flush()
            cur_off = fout.tell()
            if cur_off > last_evict_off:
                _posix_fadvise_dontneed(out_fd, last_evict_off, cur_off - last_evict_off)
                last_evict_off = cur_off

            del H_rot, Hinv_U, h_rot_diag
            if device.type == "cuda":
                torch.cuda.empty_cache()

            layer_metrics.append({
                "layer": l_idx,
                "gate_w_rmse": proj_w_rmse["gate"],
                "gate_h_rmse": proj_h_rmse["gate"],
                "up_w_rmse": proj_w_rmse["up"],
                "up_h_rmse": proj_h_rmse["up"],
            })
            print(
                f"  [L{l_idx:02d}/{num_layers-1:02d}] "
                f"gate W/H={proj_w_rmse['gate']*100:.2f}%/{proj_h_rmse['gate']*100:.2f}% | "
                f"up W/H={proj_w_rmse['up']*100:.2f}%/{proj_h_rmse['up']*100:.2f}% | "
                f"dt={time.monotonic()-t_l:.1f}s avail={_get_mem_avail_gib():.1f} GiB",
                flush=True,
            )

        assert fout.tell() == file_size, f"Size mismatch: {fout.tell()} != {file_size}"
        sample_crc32 = compute_moei3_sample_crc32(fout, MOEI3_DATA_OFFSET, payload_len)
        header_bytes = pack_moei3_header(
            num_layers=num_layers,
            num_experts=num_experts,
            inter_size=inter_size,
            hidden_size=hidden_size,
            sample_crc32=sample_crc32,
            group_size=group_size,
            rht_block=rht_block,
            rht_seed=rht_seed,
            flags=0,
            reserved0=0,
            data_offset=MOEI3_DATA_OFFSET,
        )
        fout.seek(0)
        fout.write(header_bytes)
        fout.flush()
        os.fsync(out_fd)
        _posix_fadvise_dontneed(out_fd, 0, file_size)

    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    hdr = parse_moei3_header(header_bytes)

    mean_g_h = float(np.mean([m["gate_h_rmse"] for m in layer_metrics]))
    mean_u_h = float(np.mean([m["up_h_rmse"] for m in layer_metrics]))
    mean_g_w = float(np.mean([m["gate_w_rmse"] for m in layer_metrics]))
    mean_u_w = float(np.mean([m["up_w_rmse"] for m in layer_metrics]))

    summary = {
        "out_path": str(out_path),
        "file_size": file_size,
        "file_size_gib": file_size / (1024.0 ** 3),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "I": inter_size,
        "H": hidden_size,
        "group_size": group_size,
        "rht_block": rht_block,
        "rht_seed": f"0x{hdr.rht_seed:08X}",
        "sample_crc32": f"0x{hdr.sample_crc32:08X}",
        "header_crc32": f"0x{hdr.header_crc32:08X}",
        "mean_gate_w_rmse": mean_g_w,
        "mean_gate_h_rmse": mean_g_h,
        "mean_up_w_rmse": mean_u_w,
        "mean_up_h_rmse": mean_u_h,
        "elapsed_s": elapsed,
    }
    print(
        f"[MOEI3GU1] DONE in {elapsed:.1f}s: {out_path} ({file_size:,d} B = {file_size/(1024**3):.4f} GiB)\n"
        f"  mean gate W/H={mean_g_w*100:.2f}%/{mean_g_h*100:.2f}%, up W/H={mean_u_w*100:.2f}%/{mean_u_h*100:.2f}%\n"
        f"  rht_seed=0x{hdr.rht_seed:08X}, sample_crc32=0x{hdr.sample_crc32:08X}, header_crc32=0x{hdr.header_crc32:08X}",
        flush=True,
    )
    return summary


def read_moei3_expert_proj_cpu(
    path: Path,
    layer: int,
    proj: int,
    expert: int,
    hdr: Optional[MOEI3Header] = None,
) -> np.ndarray:
    """
    Read and dequantize a single expert's [I, H] matrix from MOEI3GU1 in original (un-rotated)
    weight space via bit-exact CPU unpack + inverse B16-RHT.
    proj: 0=gate, 1=up.
    """
    with path.open("rb") as f:
        if hdr is None:
            hdr = parse_moei3_header(f.read(MOEI3_HEADER_SIZE))
        num_groups = hdr.hidden_size // hdr.group_size
        g_lp = hdr.num_experts * hdr.inter_size * num_groups
        proj_stride = g_lp * MOEI3_BYTES_PER_GROUP
        proj_base = hdr.data_offset + (layer * 2 + proj) * proj_stride

        exp_groups = hdr.inter_size * num_groups
        g0 = expert * exp_groups

        off_w0 = proj_base + g0 * 16
        off_w1 = proj_base + g_lp * 16 + g0 * 16
        off_w2 = proj_base + g_lp * 32 + g0 * 16
        off_sz = proj_base + g_lp * 48 + g0 * 4

        f.seek(off_w0)
        w0 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.inter_size, num_groups, 4)
        f.seek(off_w1)
        w1 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.inter_size, num_groups, 4)
        f.seek(off_w2)
        w2 = np.frombuffer(f.read(exp_groups * 16), dtype="<u4").reshape(hdr.inter_size, num_groups, 4)
        f.seek(off_sz)
        sz = np.frombuffer(f.read(exp_groups * 4), dtype="<u4").reshape(hdr.inter_size, num_groups)

    w_rot = unpack_int3_g128_cpu(w0, w1, w2, sz).reshape(hdr.inter_size, hdr.hidden_size)
    H_blk = build_hadamard_matrix(hdr.rht_block, torch.device("cpu"))
    signs = deterministic_rht_signs(hdr.hidden_size, hdr.rht_seed, torch.device("cpu"))
    w_un = inv_rht_right(torch.from_numpy(w_rot), H_blk, signs).numpy()
    return w_un


def verify_moei3_file(path: Path) -> MOEI3Header:
    st = path.stat()
    with path.open("rb") as f:
        hdr = parse_moei3_header(f.read(MOEI3_HEADER_SIZE))
        expect_size = expected_moei3_file_size(
            hdr.num_layers, hdr.num_experts, hdr.inter_size, hdr.hidden_size,
            group_size=hdr.group_size, data_offset=hdr.data_offset,
        )
        if hdr.file_size != expect_size:
            raise ValueError(f"Header file_size mismatch: {hdr.file_size} vs {expect_size}")
        if st.st_size != hdr.file_size:
            raise ValueError(f"Disk size mismatch: {st.st_size} vs {hdr.file_size}")
        payload_len = hdr.file_size - hdr.data_offset
        expect_crc = compute_moei3_sample_crc32(f, hdr.data_offset, payload_len)
        if hdr.sample_crc32 != expect_crc:
            raise ValueError(f"sample_crc32 mismatch: got 0x{hdr.sample_crc32:08X}, expected 0x{expect_crc:08X}")
    return hdr


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline MOEI3GU1 INT3-G128 (B16-RHT + GPTQ) Gate/Up Packer")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4 safetensors directory")
    ap.add_argument("--out", type=Path, default=None, help="Output MOEI3GU1 .bin file path")
    ap.add_argument("--hessian-cache", type=Path, default=None, help="Path to load/save 40L H_x [40,2048,2048] FP32 cache (.pt)")
    ap.add_argument("--num-seqs", type=int, default=96, help="Calibration sequences for H_x collection (default: 96)")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per calibration sequence (default: 512)")
    ap.add_argument("--cal-batch-size", type=int, default=4, help="Batch size for H_x BF16 forward pass (default: 4)")
    ap.add_argument("--seed", type=int, default=20261206, help="Calibration corpus RNG seed")
    ap.add_argument("--damp", type=float, default=0.01, help="GPTQ Cholesky damping ratio (default: 0.01)")
    ap.add_argument("--rht-block", type=int, default=MOEI3_RHT_BLOCK, help="RHT block size (default: 16)")
    ap.add_argument("--rht-seed", type=lambda s: int(s, 0), default=MOEI3_RHT_SEED, help="RHT sign seed (default: 0xCAFEBABE)")
    ap.add_argument("--expert-batch", type=int, default=32, help="Experts quantized per GPU batch (default: 32)")
    ap.add_argument("--no-gptq", action="store_true", help="Disable GPTQ (RTN in RHT domain; for ablation/testing only)")
    ap.add_argument("--num-layers", type=int, default=None, help="Optional layer limit for testing")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device: cuda or cpu (default: cuda)")
    ap.add_argument("--collect-hessian-only", action="store_true", help="Only collect/save --hessian-cache and exit")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing MOEI3GU1 file and exit")
    args = ap.parse_args()

    if args.verify is not None:
        hdr = verify_moei3_file(args.verify)
        print(
            f"[MOEI3GU1] VERIFIED {args.verify}: {hdr.num_layers}L x {hdr.num_experts}E x {hdr.inter_size}x{hdr.hidden_size} "
            f"G={hdr.group_size} RHT=B{hdr.rht_block} seed=0x{hdr.rht_seed:08X} "
            f"size={hdr.file_size:,d}B sample_crc32=0x{hdr.sample_crc32:08X} header_crc32=0x{hdr.header_crc32:08X}"
        )
        return 0

    if args.model_dir is None:
        ap.error("--model-dir is required unless --verify is given")

    hx_all = None
    if not args.no_gptq or args.collect_hessian_only:
        hx_all = collect_or_load_moe_hx(
            model_dir=args.model_dir,
            hessian_cache=args.hessian_cache,
            num_seqs=args.num_seqs,
            seq_len=args.seq_len,
            batch_size=args.cal_batch_size,
            seed=args.seed,
            device_str=args.device,
        )
        if args.collect_hessian_only:
            return 0

    if args.out is None:
        ap.error("--out is required unless --verify or --collect-hessian-only is given")

    pack_moe_int3_gu_file(
        model_dir=args.model_dir,
        out_path=args.out,
        hx_all=hx_all,
        damp=args.damp,
        rht_block=args.rht_block,
        rht_seed=args.rht_seed,
        group_size=MOEI3_GROUP_SIZE,
        expert_batch=args.expert_batch,
        use_gptq=not args.no_gptq,
        device_str=args.device,
        num_layers_override=args.num_layers,
    )
    verify_moei3_file(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
