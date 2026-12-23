#!/usr/bin/env python3
"""
Clean-Room MIT Offline Packer & Fidelity Pilot for B16-RHT (WHT-16) H2-GPTQ Dense NVFP4
Sidecar ("DENSEW4R1") for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).

Quantizes dense trunk projections (`proj_kind 1..12`) across layers `first_layer..end_layer`
(default L2..L38, 37 layers -> 361 entries, ~854 MiB) into hardware-exact Sparkles
`Q4GB10_DTYPE_NVFP4` (adjacent-nibble E2M1 + row-major UE4M3 block-16 scales + FP32
global_scale) in the Block-16 Walsh-Hadamard RHT domain (`rht_block=16`,
`rht_seed=0xCAFEBABE`), using streaming BF16 layer-by-layer Hessian collection and
block-16-ordered H2-GPTQ.

Binary Contract ("DENSEW4R1", v1):
  Header (256 B little-endian, at offset 0):
    0..8    char[8]   magic         = b"DENSEW4R"
    8..12   uint32    version       = 1
    12..16  uint32    num_layers    = 40
    16..20  uint32    num_entries   = number of DenseRhtEntry records
    20..24  uint32    rht_block     = 16
    24..28  uint32    rht_seed      = 0xCAFEBABE
    28..32  uint32    flags         = 0
    32..40  uint64    dir_offset    = 256
    40..48  uint64    data_offset   = align_up(256 + num_entries * 64, 4096)
    48..56  uint64    file_size     = total file size in bytes
    56..60  uint32    sample_crc32  = crc32(payload[:4096] + payload[-4096:])
    60..64  uint32    header_crc32  = crc32(header[0:60] + dir_table)
    64..256 uint8[192] reserved     = zeros

  Directory Table (at dir_offset=256, num_entries x 64 B little-endian DenseRhtEntry):
    0..4    uint32    layer_id          (0..39)
    4..8    uint32    proj_kind         (1..12)
    8..12   uint32    N                 (output rows)
    12..16  uint32    K                 (input cols; divisible by 16)
    16..20  uint32    flags             (bit 0 = 1 => K-input is B16-RHT-rotated)
    20..24  float32   global_scale      (w_hat = e2m1(nib) * ue4m3(sf) * global_scale)
    24..32  uint64    data_rel_offset   (relative to data_offset, 256B-aligned)
    32..40  uint64    scale_rel_offset  (relative to data_offset, 256B-aligned)
    40..48  uint64    data_bytes        (N * (K // 2))
    48..56  uint64    scale_bytes       (N * (K // 16))
    56..64  uint64    reserved          = 0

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


# ============================================================================
# DENSEW4R1 Binary Contract Constants & Enums
# ============================================================================

DENSEW4R_MAGIC = b"DENSEW4R"
DENSEW4R_VERSION = 1
DENSEW4R_HEADER_SIZE = 256
DENSEW4R_ENTRY_SIZE = 64
DENSEW4R_DIR_OFFSET = 256
DENSEW4R_DATA_ALIGN = 4096
DENSEW4R_PAYLOAD_ALIGN = 256
DENSEW4R_RHT_BLOCK = 16
DENSEW4R_RHT_SEED = 0xCAFEBABE

DENSE_RHT_FLAG_ROTATED = 1 << 0

# Exact proj_kind enum shared with Track 32A-2 C++/CUDA runtime
DENSE_RHT_GDN_QKV = 1
DENSE_RHT_GDN_Z = 2
DENSE_RHT_GDN_OUT = 3
DENSE_RHT_QSA_Q = 4
DENSE_RHT_QSA_O = 5
DENSE_RHT_SH_GATE = 6
DENSE_RHT_SH_UP = 7
DENSE_RHT_SH_DOWN = 8
DENSE_RHT_HC_ATTN_DOWN = 9
DENSE_RHT_HC_ATTN_UP = 10
DENSE_RHT_HC_MLP_DOWN = 11
DENSE_RHT_HC_MLP_UP = 12

PROJ_KIND_SPECS: Dict[int, Tuple[str, str, str, int, int]] = {
    # proj_kind: (short_name, module_attr_path, input_group, expected_N, expected_K)
    DENSE_RHT_GDN_QKV: ("gdn_qkv", "linear_attn.in_proj_qkv", "attn_in", 8192, 2048),
    DENSE_RHT_GDN_Z: ("gdn_z", "linear_attn.in_proj_z", "attn_in", 4096, 2048),
    DENSE_RHT_GDN_OUT: ("gdn_out", "linear_attn.out_proj", "attn_out", 2048, 4096),
    DENSE_RHT_QSA_Q: ("qsa_q", "self_attn.q_proj", "attn_in", 8192, 2048),
    DENSE_RHT_QSA_O: ("qsa_o", "self_attn.o_proj", "attn_out", 2048, 4096),
    DENSE_RHT_SH_GATE: ("sh_gate", "mlp.shared_expert.gate_proj", "mlp_in", 512, 2048),
    DENSE_RHT_SH_UP: ("sh_up", "mlp.shared_expert.up_proj", "mlp_in", 512, 2048),
    DENSE_RHT_SH_DOWN: ("sh_down", "mlp.shared_expert.down_proj", "sh_down", 2048, 512),
    DENSE_RHT_HC_ATTN_DOWN: ("hc_attn_down", "attn_hyper_connection.input_mix_weight_down", "attn_hc_down", 256, 8192),
    DENSE_RHT_HC_ATTN_UP: ("hc_attn_up", "attn_hyper_connection.input_mix_weight_up", "attn_hc_up", 8192, 256),
    DENSE_RHT_HC_MLP_DOWN: ("hc_mlp_down", "mlp_hyper_connection.input_mix_weight_down", "mlp_hc_down", 256, 8192),
    DENSE_RHT_HC_MLP_UP: ("hc_mlp_up", "mlp_hyper_connection.input_mix_weight_up", "mlp_hc_up", 8192, 256),
}

PROJ_KIND_NAMES: Dict[int, str] = {k: v[0] for k, v in PROJ_KIND_SPECS.items()}

# Header: 8 + 6*4 + 3*8 + 2*4 + 192 = 256 bytes
DENSEW4R_HEADER_STRUCT = struct.Struct("<8sIIIIIIQQQII192s")
assert DENSEW4R_HEADER_STRUCT.size == DENSEW4R_HEADER_SIZE
DENSEW4R_HEADER_CRC_END = 60

# Entry: 5*4 + 4 + 5*8 = 64 bytes
DENSEW4R_ENTRY_STRUCT = struct.Struct("<IIIIIfQQQQQ")
assert DENSEW4R_ENTRY_STRUCT.size == DENSEW4R_ENTRY_SIZE


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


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
        return float(first[0].strip()), float(first[1].strip())
    except Exception:
        return None, None


# ============================================================================
# Header & Directory Serialization / Verification
# ============================================================================

@dataclasses.dataclass
class DenseRhtEntry:
    layer_id: int
    proj_kind: int
    N: int
    K: int
    flags: int
    global_scale: float
    data_rel_offset: int
    scale_rel_offset: int
    data_bytes: int
    scale_bytes: int
    reserved: int = 0

    def pack(self) -> bytes:
        return DENSEW4R_ENTRY_STRUCT.pack(
            self.layer_id,
            self.proj_kind,
            self.N,
            self.K,
            self.flags & 0xFFFFFFFF,
            float(self.global_scale),
            self.data_rel_offset,
            self.scale_rel_offset,
            self.data_bytes,
            self.scale_bytes,
            self.reserved,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "DenseRhtEntry":
        if len(raw) != DENSEW4R_ENTRY_SIZE:
            raise ValueError(f"DenseRhtEntry expects {DENSEW4R_ENTRY_SIZE}B, got {len(raw)}")
        vals = DENSEW4R_ENTRY_STRUCT.unpack(raw)
        return cls(
            layer_id=vals[0],
            proj_kind=vals[1],
            N=vals[2],
            K=vals[3],
            flags=vals[4],
            global_scale=float(vals[5]),
            data_rel_offset=vals[6],
            scale_rel_offset=vals[7],
            data_bytes=vals[8],
            scale_bytes=vals[9],
            reserved=vals[10],
        )


@dataclasses.dataclass
class DenseRhtHeader:
    magic: bytes
    version: int
    num_layers: int
    num_entries: int
    rht_block: int
    rht_seed: int
    flags: int
    dir_offset: int
    data_offset: int
    file_size: int
    sample_crc32: int
    header_crc32: int


def compute_sample_crc32(f, data_offset: int, payload_len: int) -> int:
    """IEEE CRC32 of first 4096B + last 4096B of payload [data_offset..data_offset+payload_len)."""
    if payload_len <= 0:
        return 0
    n = min(4096, payload_len)
    f.seek(data_offset)
    head = f.read(n)
    f.seek(data_offset + payload_len - n)
    tail = f.read(n)
    crc = zlib.crc32(head, 0)
    crc = zlib.crc32(tail, crc)
    return crc & 0xFFFFFFFF


def pack_dense_rht_header_and_dir(
    num_layers: int,
    entries: Sequence[DenseRhtEntry],
    file_size: int,
    sample_crc32: int,
    rht_block: int = DENSEW4R_RHT_BLOCK,
    rht_seed: int = DENSEW4R_RHT_SEED,
    flags: int = 0,
    dir_offset: int = DENSEW4R_DIR_OFFSET,
    data_offset: Optional[int] = None,
) -> Tuple[bytes, bytes]:
    num_entries = len(entries)
    if data_offset is None:
        data_offset = align_up(dir_offset + num_entries * DENSEW4R_ENTRY_SIZE, DENSEW4R_DATA_ALIGN)
    dir_bytes = b"".join(e.pack() for e in entries)
    assert len(dir_bytes) == num_entries * DENSEW4R_ENTRY_SIZE

    raw0 = DENSEW4R_HEADER_STRUCT.pack(
        DENSEW4R_MAGIC,
        DENSEW4R_VERSION,
        num_layers,
        num_entries,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        dir_offset,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        0,
        b"\x00" * 192,
    )
    hcrc = zlib.crc32(raw0[:DENSEW4R_HEADER_CRC_END], 0)
    hcrc = zlib.crc32(dir_bytes, hcrc) & 0xFFFFFFFF
    hdr_bytes = DENSEW4R_HEADER_STRUCT.pack(
        DENSEW4R_MAGIC,
        DENSEW4R_VERSION,
        num_layers,
        num_entries,
        rht_block,
        rht_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        dir_offset,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        hcrc,
        b"\x00" * 192,
    )
    return hdr_bytes, dir_bytes


def parse_dense_rht_header_and_dir(hdr_raw: bytes, dir_raw: bytes) -> Tuple[DenseRhtHeader, List[DenseRhtEntry]]:
    if len(hdr_raw) < DENSEW4R_HEADER_SIZE:
        raise ValueError(f"Header too short: {len(hdr_raw)} < {DENSEW4R_HEADER_SIZE}")
    fields = DENSEW4R_HEADER_STRUCT.unpack(hdr_raw[:DENSEW4R_HEADER_SIZE])
    magic = fields[0]
    version, num_layers, num_entries, rht_block, rht_seed, flags = fields[1:7]
    dir_offset, data_offset, file_size = fields[7:10]
    sample_crc32, header_crc32 = fields[10:12]
    reserved = fields[12]

    if magic != DENSEW4R_MAGIC:
        raise ValueError(f"Bad magic: {magic!r} != {DENSEW4R_MAGIC!r}")
    if version != DENSEW4R_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    if num_layers == 0 or num_entries == 0:
        raise ValueError(f"Invalid counts: num_layers={num_layers}, num_entries={num_entries}")
    if rht_block != DENSEW4R_RHT_BLOCK:
        raise ValueError(f"Unsupported rht_block: {rht_block}")
    if dir_offset != DENSEW4R_DIR_OFFSET:
        raise ValueError(f"Invalid dir_offset: {dir_offset} != {DENSEW4R_DIR_OFFSET}")
    expect_data_off = align_up(dir_offset + num_entries * DENSEW4R_ENTRY_SIZE, DENSEW4R_DATA_ALIGN)
    if data_offset != expect_data_off:
        raise ValueError(f"Invalid data_offset: {data_offset} != {expect_data_off}")
    if file_size < data_offset:
        raise ValueError(f"Invalid file_size: {file_size} < data_offset={data_offset}")
    if any(b != 0 for b in reserved):
        raise ValueError("Non-zero reserved bytes in DENSEW4R1 header")

    expect_dir_len = num_entries * DENSEW4R_ENTRY_SIZE
    if len(dir_raw) != expect_dir_len:
        raise ValueError(f"Directory length mismatch: {len(dir_raw)} != {expect_dir_len}")

    expect_hcrc = zlib.crc32(hdr_raw[:DENSEW4R_HEADER_CRC_END], 0)
    expect_hcrc = zlib.crc32(dir_raw, expect_hcrc) & 0xFFFFFFFF
    if header_crc32 != expect_hcrc:
        raise ValueError(f"header_crc32 mismatch: got 0x{header_crc32:08X}, expected 0x{expect_hcrc:08X}")

    entries: List[DenseRhtEntry] = []
    seen: Set[Tuple[int, int]] = set()
    payload_len = file_size - data_offset
    for i in range(num_entries):
        e = DenseRhtEntry.unpack(dir_raw[i * DENSEW4R_ENTRY_SIZE : (i + 1) * DENSEW4R_ENTRY_SIZE])
        if e.layer_id >= num_layers:
            raise ValueError(f"Entry {i}: layer_id={e.layer_id} >= num_layers={num_layers}")
        if e.proj_kind not in PROJ_KIND_SPECS:
            raise ValueError(f"Entry {i}: unknown proj_kind={e.proj_kind}")
        if (e.layer_id, e.proj_kind) in seen:
            raise ValueError(f"Duplicate entry (layer={e.layer_id}, proj_kind={e.proj_kind})")
        seen.add((e.layer_id, e.proj_kind))
        if e.N == 0 or e.K == 0 or (e.K % 16) != 0:
            raise ValueError(f"Entry {i}: invalid shape ({e.N}, {e.K})")
        if not math.isfinite(e.global_scale) or e.global_scale <= 0.0:
            raise ValueError(f"Entry {i}: invalid global_scale={e.global_scale}")
        if (e.data_rel_offset & (DENSEW4R_PAYLOAD_ALIGN - 1)) != 0:
            raise ValueError(f"Entry {i}: data_rel_offset={e.data_rel_offset} not 256B-aligned")
        if (e.scale_rel_offset & (DENSEW4R_PAYLOAD_ALIGN - 1)) != 0:
            raise ValueError(f"Entry {i}: scale_rel_offset={e.scale_rel_offset} not 256B-aligned")
        if e.data_bytes != e.N * (e.K // 2):
            raise ValueError(f"Entry {i}: data_bytes={e.data_bytes} != {e.N * (e.K // 2)}")
        if e.scale_bytes != e.N * (e.K // 16):
            raise ValueError(f"Entry {i}: scale_bytes={e.scale_bytes} != {e.N * (e.K // 16)}")
        if e.data_rel_offset + e.data_bytes > payload_len:
            raise ValueError(f"Entry {i}: data exceeds payload bounds")
        if e.scale_rel_offset + e.scale_bytes > payload_len:
            raise ValueError(f"Entry {i}: scale exceeds payload bounds")
        if e.reserved != 0:
            raise ValueError(f"Entry {i}: non-zero reserved={e.reserved}")
        entries.append(e)

    hdr = DenseRhtHeader(
        magic=magic,
        version=version,
        num_layers=num_layers,
        num_entries=num_entries,
        rht_block=rht_block,
        rht_seed=rht_seed,
        flags=flags,
        dir_offset=dir_offset,
        data_offset=data_offset,
        file_size=file_size,
        sample_crc32=sample_crc32,
        header_crc32=header_crc32,
    )
    return hdr, entries


def verify_dense_rht_file(path: Path) -> Tuple[DenseRhtHeader, List[DenseRhtEntry]]:
    st = path.stat()
    with path.open("rb") as f:
        hdr_raw = f.read(DENSEW4R_HEADER_SIZE)
        if len(hdr_raw) < DENSEW4R_HEADER_SIZE:
            raise ValueError(f"Truncated file: {len(hdr_raw)} < {DENSEW4R_HEADER_SIZE}")
        num_entries = struct.unpack("<I", hdr_raw[16:20])[0]
        dir_offset = struct.unpack("<Q", hdr_raw[32:40])[0]
        f.seek(dir_offset)
        dir_raw = f.read(num_entries * DENSEW4R_ENTRY_SIZE)
        hdr, entries = parse_dense_rht_header_and_dir(hdr_raw, dir_raw)
        if st.st_size != hdr.file_size:
            raise ValueError(f"Disk size mismatch: {st.st_size} != {hdr.file_size}")
        payload_len = hdr.file_size - hdr.data_offset
        expect_scrc = compute_sample_crc32(f, hdr.data_offset, payload_len)
        if hdr.sample_crc32 != expect_scrc:
            raise ValueError(
                f"sample_crc32 mismatch: got 0x{hdr.sample_crc32:08X}, expected 0x{expect_scrc:08X}"
            )
    return hdr, entries


# ============================================================================
# Exact Sparkles NVFP4 (E2M1 + UE4M3) & B16-RHT Primitives
# ============================================================================

E2M1_MAG_LUT_NP = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_NIB_LUT_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_ue4m3_lut_np() -> np.ndarray:
    """Exact Sparkles UE4M3 LUT matching tools/quant_helper.cu c_ue4m3[0..127]."""
    lut = np.zeros(128, dtype=np.float32)
    for c in range(1, 8):
        lut[c] = float(c) / 512.0
    for c in range(8, 127):
        exp = (c >> 3) - 7
        mant = c & 7
        lut[c] = math.ldexp(1.0 + float(mant) / 8.0, exp)
    lut[127] = 0.0
    return lut


UE4M3_LUT_NP = _build_ue4m3_lut_np()


def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized Sylvester Walsh-Hadamard matrix H_n (symmetric, orthogonal, H_n @ H_n^T = I)."""
    assert (n & (n - 1)) == 0 and n > 0
    h = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def deterministic_rht_signs_np(K: int, seed: int = DENSEW4R_RHT_SEED) -> np.ndarray:
    """Exact B16-RHT sign formula matching sidecar_format.h::moe_int3_rht_sign."""
    idx = np.arange(K, dtype=np.uint64)
    h = ((idx ^ np.uint64(seed & 0xFFFFFFFF)) * np.uint64(0x27D4EB2D)) & np.uint64(0xFFFFFFFF)
    h ^= (h >> np.uint64(15))
    return np.where((h & np.uint64(1)) != 0, -1.0, 1.0).astype(np.float32)


def deterministic_rht_signs(K: int, seed: int, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(deterministic_rht_signs_np(K, seed)).to(device=device)


def apply_rht_right(X: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply Block-16 RHT along the last dimension K: (X * signs) @ block_diag(H_blk.T)."""
    K = X.shape[-1]
    B = H_blk.shape[0]
    assert K % B == 0
    Xs = X * signs
    if B == K:
        return Xs @ H_blk.T
    return (Xs.reshape(*X.shape[:-1], K // B, B) @ H_blk.T).reshape(X.shape)


def inv_rht_right(X_rot: torch.Tensor, H_blk: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Invert Block-16 RHT along the last dimension K."""
    K = X_rot.shape[-1]
    B = H_blk.shape[0]
    assert K % B == 0
    if B == K:
        X_un = X_rot @ H_blk
    else:
        X_un = (X_rot.reshape(*X_rot.shape[:-1], K // B, B) @ H_blk).reshape(X_rot.shape)
    return X_un * signs


def quant_e2m1_torch(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact IEEE/PTX cvt.rn.satfinite.e2m1x2.f32 tie-to-even E2M1 quantization matching
    tools/quant_helper.cu::quant_e2m1_scalar bit-for-bit (canonical zero 0x00, never 0x08).

    Returns (nibbles: uint8 in 0..15, values: float32 in {-6..+6}).
    """
    neg = x < 0.0
    a = x.abs()
    # Exact tie-to-even boundaries: 0.25(<=), 0.75(<), 1.25(<=), 1.75(<), 2.50(<=), 3.50(<), 5.00(<=)
    mag = (
        (a > 0.25).to(torch.int64)
        + (a >= 0.75).to(torch.int64)
        + (a > 1.25).to(torch.int64)
        + (a >= 1.75).to(torch.int64)
        + (a > 2.50).to(torch.int64)
        + (a >= 3.50).to(torch.int64)
        + (a > 5.00).to(torch.int64)
    )
    mag_lut = torch.tensor(E2M1_MAG_LUT_NP, device=x.device, dtype=torch.float32)
    q_abs = mag_lut[mag]
    q_val = torch.where(neg & (mag > 0), -q_abs, q_abs)
    nib = torch.where(neg & (mag > 0), mag | 8, mag).to(torch.uint8)
    return nib, q_val


def quant_e2m1_vals_only_torch(x: torch.Tensor, mag_lut: torch.Tensor) -> torch.Tensor:
    """Fast value-only E2M1 quantization matching quant_e2m1_torch bit-for-bit."""
    a = x.abs()
    mag = (
        (a > 0.25).to(torch.int64)
        + (a >= 0.75).to(torch.int64)
        + (a > 1.25).to(torch.int64)
        + (a >= 1.75).to(torch.int64)
        + (a > 2.50).to(torch.int64)
        + (a >= 3.50).to(torch.int64)
        + (a > 5.00).to(torch.int64)
    )
    q_abs = mag_lut[mag]
    return torch.where(x < 0.0, -q_abs, q_abs)


def float_to_ue4m3_code_torch(v: torch.Tensor, allow_zero: bool = False) -> torch.Tensor:
    """
    Convert non-negative FP32 scale(s) to UE4M3 code in [1..126] (or [0..126] if allow_zero),
    matching __nv_cvt_float_to_fp8(..., __NV_SATFINITE, __NV_E4M3) and never emitting 0x7F NaN.
    """
    clamped = v.clamp(min=0.0, max=448.0)
    codes = clamped.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64).clamp(max=126)
    if allow_zero:
        return torch.where(v > 0.0, codes.clamp(min=1), torch.zeros_like(codes))
    return codes.clamp(min=1)


def pack_nvfp4_nibbles_torch(nibbles: torch.Tensor) -> np.ndarray:
    """
    Pack uint8 nibble matrix [N, K] (values 0..15, canonical 0x00) into exact Sparkles
    Q4GB10_DTYPE_NVFP4 adjacent-nibble bytes uint8[N, K // 2]:
      low nibble  = even col 2*j
      high nibble = odd  col 2*j + 1
    """
    assert nibbles.ndim == 2 and (nibbles.shape[1] % 2) == 0
    nib = nibbles.to(torch.uint8)
    lo = nib[:, 0::2] & 0x0F
    hi = nib[:, 1::2] & 0x0F
    packed = (lo | (hi << 4)).contiguous()
    return packed.cpu().numpy()


def unpack_nvfp4_cpu(
    q_bytes: np.ndarray,
    sf_bytes: np.ndarray,
    global_scale: float,
) -> np.ndarray:
    """
    Exact CPU reference dequantizer matching Sparkles Q4GB10_DTYPE_NVFP4:
      w_hat[r, c] = e2m1(nib[r, c]) * ue4m3(sf[r, c // 16]) * global_scale
    """
    assert q_bytes.ndim == 2 and sf_bytes.ndim == 2
    N, K_half = q_bytes.shape
    K = K_half * 2
    assert sf_bytes.shape == (N, K // 16)
    if np.any(sf_bytes >= 127):
        raise ValueError("Invalid UE4M3 scale byte >= 127 (NaN/negative) in NVFP4 payload")

    lo = (q_bytes & 0x0F).astype(np.int64)
    hi = ((q_bytes >> 4) & 0x0F).astype(np.int64)
    nibs = np.empty((N, K), dtype=np.int64)
    nibs[:, 0::2] = lo
    nibs[:, 1::2] = hi

    vals = E2M1_NIB_LUT_NP[nibs]  # [N, K] float32
    sf_f = UE4M3_LUT_NP[sf_bytes.astype(np.int64)] * np.float32(global_scale)  # [N, K // 16]
    return (vals.reshape(N, K // 16, 16) * sf_f[:, :, None]).reshape(N, K).astype(np.float32)


def read_dense_rht_entry_cpu(
    path: Path,
    layer_id: int,
    proj_kind: int,
    hdr: Optional[DenseRhtHeader] = None,
    entries: Optional[Sequence[DenseRhtEntry]] = None,
    return_rotated: bool = False,
) -> np.ndarray:
    """Read and dequantize one dense weight matrix [N, K] FP32 from a DENSEW4R1 file."""
    if hdr is None or entries is None:
        hdr, entries = verify_dense_rht_file(path)
    match = None
    for e in entries:
        if e.layer_id == layer_id and e.proj_kind == proj_kind:
            match = e
            break
    if match is None:
        raise KeyError(f"No entry for (layer_id={layer_id}, proj_kind={proj_kind}) in {path}")

    with path.open("rb") as f:
        f.seek(hdr.data_offset + match.data_rel_offset)
        q_bytes = np.frombuffer(f.read(match.data_bytes), dtype=np.uint8).reshape(match.N, match.K // 2)
        f.seek(hdr.data_offset + match.scale_rel_offset)
        sf_bytes = np.frombuffer(f.read(match.scale_bytes), dtype=np.uint8).reshape(match.N, match.K // 16)

    w_dom = unpack_nvfp4_cpu(q_bytes, sf_bytes, match.global_scale)
    if return_rotated or (match.flags & DENSE_RHT_FLAG_ROTATED) == 0:
        return w_dom
    H_blk = build_hadamard_matrix(hdr.rht_block, torch.device("cpu"))
    signs = deterministic_rht_signs(match.K, hdr.rht_seed, torch.device("cpu"))
    return inv_rht_right(torch.from_numpy(w_dom), H_blk, signs).numpy()


@torch.no_grad()
def quantize_activations_1term_nvfp4(
    X: torch.Tensor,
    ue4m3_lut: torch.Tensor,
    mag_lut: torch.Tensor,
) -> torch.Tensor:
    """
    Exact SM121 1-Term OMMA.SF.16864 per-token dynamic NVFP4 activation quantization
    matching src/core/sm121_nvfp4_prefill.cuh::quant_block16_2term_f32_regs primary term:
      x_scale2[m] = tok_amax[m] / (448 * 6)
      sf[m, b]    = ue4m3_rn(blk_amax[m, b] / (6 * x_scale2[m])) (clamped >= 1 if blk_amax > 0)
      x_hat       = e2m1_rn(x / (ue4m3(sf) * x_scale2)) * (ue4m3(sf) * x_scale2)
    """
    orig_shape = X.shape
    K = orig_shape[-1]
    assert K % 16 == 0
    X2 = X.reshape(-1, K).float()
    M = X2.shape[0]
    n_blk = K // 16

    tok_amax = X2.abs().amax(dim=-1)  # [M]
    x_scale2 = torch.where(tok_amax > 0.0, tok_amax / (448.0 * 6.0), torch.ones_like(tok_amax))
    inv_xs2_div6 = torch.where(tok_amax > 0.0, 448.0 / tok_amax.clamp(min=1e-30), torch.zeros_like(tok_amax))

    Xb = X2.view(M, n_blk, 16)
    blk_amax = Xb.abs().amax(dim=-1)  # [M, n_blk]
    raw_sf = blk_amax * inv_xs2_div6.unsqueeze(1)
    sf_code = float_to_ue4m3_code_torch(raw_sf, allow_zero=True)
    eff_s = ue4m3_lut[sf_code] * x_scale2.unsqueeze(1)  # [M, n_blk]
    inv_s = torch.where(eff_s > 0.0, 1.0 / eff_s.clamp(min=1e-30), torch.zeros_like(eff_s))

    q_vals = quant_e2m1_vals_only_torch(Xb * inv_s.unsqueeze(-1), mag_lut)
    X_hat = (q_vals * eff_s.unsqueeze(-1)).reshape(orig_shape)
    return X_hat


# ============================================================================
# GPU H2-GPTQ & RTN NVFP4 Quantizers
# ============================================================================

@torch.no_grad()
def precompute_gptq_hinv_u(
    H: torch.Tensor,
    n_tokens: int,
    damp: float = 0.01,
    diag_shrink: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    Compute upper-triangular Cholesky inverse factor U (U^T U = H_reg^{-1}) and
    regularized diagonal h_diag [K] for dense H2-GPTQ.

    Applies mild Empirical Bayes off-diagonal Ledoit-Wolf shrinkage toward diag(H):
      lam = clamp(diag_shrink * K / (K + n_tokens), 0.0, 0.35)
      H <- (1 - lam) * H + lam * diag(H)
    followed by standard GPTQ relative damping + automatic escalation if ill-conditioned.
    """
    K = H.shape[0]
    assert H.shape == (K, K)
    dev = H.device

    H_f32 = 0.5 * (H.to(torch.float32) + H.to(torch.float32).T)
    diag_raw = H_f32.diagonal()
    dmean = float(diag_raw.mean().item())
    eye = torch.eye(K, dtype=torch.float32, device=dev)

    if not math.isfinite(dmean) or dmean <= 1e-12:
        return eye, torch.ones(K, dtype=torch.float32, device=dev), 1

    h_diag = diag_raw.clamp(min=1e-8).clone()

    if diag_shrink > 0.0 and n_tokens > 0:
        lam = max(0.0, min(0.35, float(diag_shrink) * float(K) / float(K + n_tokens)))
        if lam > 0.0:
            H_f32 = (1.0 - lam) * H_f32 + lam * torch.diag(diag_raw)

    ar = torch.arange(K, device=dev)
    damp_trials = [damp, max(damp * 2.0, 0.02), max(damp * 5.0, 0.05), 0.1, 0.25, 0.5]
    for idx_try, d_try in enumerate(damp_trials):
        Hr = H_f32.clone()
        Hr[ar, ar] += d_try * dmean
        try:
            L = torch.linalg.cholesky(Hr)
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.T)
            U = torch.linalg.cholesky(Hinv, upper=True)
            if torch.isfinite(U).all():
                return U, h_diag, 0 if idx_try == 0 else 1
        except RuntimeError:
            continue

    return eye, h_diag, 1


@torch.no_grad()
def _search_best_ue4m3_block16(
    W_blk: torch.Tensor,
    global_scale: float,
    col_weights: Optional[torch.Tensor],
    ue4m3_lut: torch.Tensor,
    mag_lut: torch.Tensor,
    search_lo: int = -8,
    search_hi: int = 4,
) -> torch.Tensor:
    """
    Vectorized per-row MSE-optimal UE4M3 block-16 scale search on W_blk [N, 16].
    Returns uint8/int64 scale codes [N] in 0..126 (0 iff block amax == 0).
    """
    N = W_blk.shape[0]
    dev = W_blk.device
    blk_amax = W_blk.abs().amax(dim=-1)  # [N]
    nonzero = blk_amax > 0.0

    # Base code around amax / (6 * global_scale)
    c0 = float_to_ue4m3_code_torch((blk_amax / (6.0 * global_scale)), allow_zero=False)  # [N] in 1..126
    offsets = torch.arange(search_lo, search_hi + 1, device=dev, dtype=torch.int64)  # [C]
    cands = (c0.unsqueeze(1) + offsets.unsqueeze(0)).clamp(1, 126)  # [N, C]

    gs = ue4m3_lut[cands] * global_scale  # [N, C]
    inv_gs = 1.0 / gs.clamp(min=1e-30)  # [N, C]

    # [N, C, 16]
    scaled = W_blk.unsqueeze(1) * inv_gs.unsqueeze(2)
    q_vals = quant_e2m1_vals_only_torch(scaled, mag_lut)
    diff2 = (W_blk.unsqueeze(1) - q_vals * gs.unsqueeze(2)).pow(2)
    if col_weights is not None:
        err = (diff2 * col_weights.view(1, 1, 16)).sum(dim=-1)  # [N, C]
    else:
        err = diff2.sum(dim=-1)

    best_idx = err.argmin(dim=-1)  # [N]
    best_code = cands[torch.arange(N, device=dev), best_idx]
    return torch.where(nonzero, best_code, torch.zeros_like(best_code))


@torch.no_grad()
def quantize_dense_nvfp4_rtn(
    W: torch.Tensor,
    ue4m3_lut: torch.Tensor,
    mag_lut: torch.Tensor,
    mse_search: bool = False,
    h_diag: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, float, torch.Tensor]:
    """
    Standard RTN NVFP4 quantization on W [N, K] (unrotated or rotated domain):
      - mse_search=False: exact amax/6 RTN (the baseline that tripped Sprint 31E A3)
      - mse_search=True: per-block-16 MSE-optimal UE4M3 scale search
    Returns: (q_bytes [N, K//2], sf_bytes [N, K//16], global_scale, Q_hat [N, K] FP32).
    """
    W_f = W.to(torch.float32)
    N, K = W_f.shape
    assert K % 16 == 0
    n_blk = K // 16
    dev = W_f.device

    w_amax = float(W_f.abs().max().item())
    if w_amax <= 0.0:
        return (
            np.zeros((N, K // 2), dtype=np.uint8),
            np.zeros((N, n_blk), dtype=np.uint8),
            1.0,
            torch.zeros_like(W_f),
        )
    global_scale = float(w_amax / (6.0 * 448.0))

    Wb = W_f.view(N, n_blk, 16)
    if not mse_search:
        blk_amax = Wb.abs().amax(dim=-1)  # [N, n_blk]
        sf_code = float_to_ue4m3_code_torch(blk_amax / (6.0 * global_scale), allow_zero=True)
        gs = ue4m3_lut[sf_code] * global_scale  # [N, n_blk]
        inv_gs = torch.where(gs > 0.0, 1.0 / gs.clamp(min=1e-30), torch.zeros_like(gs))
        nib_b, q_val_b = quant_e2m1_torch(Wb * inv_gs.unsqueeze(-1))
        Q_hat = (q_val_b * gs.unsqueeze(-1)).reshape(N, K)
        nib = nib_b.reshape(N, K)
    else:
        sf_code = torch.zeros((N, n_blk), dtype=torch.int64, device=dev)
        nib = torch.zeros((N, K), dtype=torch.uint8, device=dev)
        Q_hat = torch.zeros((N, K), dtype=torch.float32, device=dev)
        for b in range(n_blk):
            c0, c1 = b * 16, (b + 1) * 16
            cw = h_diag[c0:c1] if h_diag is not None else None
            sc_b = _search_best_ue4m3_block16(W_f[:, c0:c1], global_scale, cw, ue4m3_lut, mag_lut)
            sf_code[:, b] = sc_b
            gs_b = (ue4m3_lut[sc_b] * global_scale).unsqueeze(1)
            inv_gs_b = torch.where(gs_b > 0.0, 1.0 / gs_b.clamp(min=1e-30), torch.zeros_like(gs_b))
            nib_b, qv_b = quant_e2m1_torch(W_f[:, c0:c1] * inv_gs_b)
            nib[:, c0:c1] = nib_b
            Q_hat[:, c0:c1] = qv_b * gs_b

    q_bytes = pack_nvfp4_nibbles_torch(nib)
    sf_bytes = sf_code.to(torch.uint8).contiguous().cpu().numpy()
    return q_bytes, sf_bytes, global_scale, Q_hat


@torch.no_grad()
def quantize_dense_nvfp4_rht_gptq(
    W: torch.Tensor,
    H_blk: torch.Tensor,
    signs: torch.Tensor,
    H_rot: Optional[torch.Tensor],
    n_tokens: int,
    ue4m3_lut: torch.Tensor,
    mag_lut: torch.Tensor,
    use_rht: bool = True,
    use_gptq: bool = True,
    block_actorder: bool = True,
    damp: float = 0.01,
    diag_shrink: float = 0.1,
    headroom: float = 1.05,
    super_block: int = 128,
) -> Tuple[np.ndarray, np.ndarray, float, torch.Tensor, int]:
    """
    Rotate dense weight W [N, K] into B16-RHT domain (if use_rht=True), run block-16-ordered
    H2-GPTQ NVFP4 with MSE-optimal UE4M3 block-16 scale search, and pack into exact Sparkles
    Q4GB10_DTYPE_NVFP4 bytes (row-major nibbles [N, K//2] + row-major UE4M3 scales [N, K//16]).

    Returns: (q_bytes, sf_bytes, global_scale, Q_dom [N, K] FP32 in target domain, chol_escalated).
    """
    W_f = W.to(torch.float32)
    N, K = W_f.shape
    assert K % 16 == 0
    n_blk = K // 16
    dev = W_f.device

    W_dom = apply_rht_right(W_f, H_blk, signs) if use_rht else W_f
    w_amax = float(W_dom.abs().max().item())
    if w_amax <= 0.0:
        return (
            np.zeros((N, K // 2), dtype=np.uint8),
            np.zeros((N, n_blk), dtype=np.uint8),
            1.0,
            torch.zeros_like(W_dom),
            0,
        )

    if not use_gptq or H_rot is None:
        h_d = H_rot.diagonal().clamp(min=1e-8) if H_rot is not None else None
        qb, sfb, g, qh = quantize_dense_nvfp4_rtn(W_dom, ue4m3_lut, mag_lut, mse_search=True, h_diag=h_d)
        return qb, sfb, g, qh, 0

    global_scale = float((w_amax * headroom) / (6.0 * 448.0))

    # Optional block-16 descending-Hessian ordering (keeps every 16-col NVFP4 block intact!)
    if block_actorder:
        h_diag_raw = H_rot.diagonal().float()
        blk_imp = h_diag_raw.view(n_blk, 16).mean(dim=1)
        blk_order = torch.argsort(blk_imp, descending=True)  # [n_blk]
        col_perm = (blk_order.unsqueeze(1) * 16 + torch.arange(16, device=dev).unsqueeze(0)).reshape(K)
        H_ord = H_rot.index_select(0, col_perm).index_select(1, col_perm)
        Work = W_dom.index_select(1, col_perm).clone()
    else:
        blk_order = torch.arange(n_blk, device=dev)
        H_ord = H_rot
        Work = W_dom.clone()

    U, _, chol_esc = precompute_gptq_hinv_u(H_ord, n_tokens=n_tokens, damp=damp, diag_shrink=diag_shrink)
    u_diag = U.diagonal().clamp(min=1e-8)
    schur_w = 1.0 / (u_diag * u_diag)  # Exact GPTQ Schur-complement column weights

    nib_out = torch.zeros((N, K), dtype=torch.uint8, device=dev)
    sf_out = torch.zeros((N, n_blk), dtype=torch.uint8, device=dev)
    Q_out = torch.zeros((N, K), dtype=torch.float32, device=dev)

    # Outer super-block loop (lazy GEMM update for trailing columns)
    assert super_block % 16 == 0
    for b0 in range(0, K, super_block):
        b1 = min(K, b0 + super_block)
        B_cur = b1 - b0
        W_sb = Work[:, b0:b1]  # view into Work
        U_sb = U[b0:b1, b0:b1]
        Err_sb = torch.zeros((N, B_cur), dtype=torch.float32, device=dev)

        for rel_c0 in range(0, B_cur, 16):
            rel_c1 = rel_c0 + 16
            abs_blk = (b0 + rel_c0) // 16
            orig_blk = int(blk_order[abs_blk].item())
            orig_c0 = orig_blk * 16

            W_16 = W_sb[:, rel_c0:rel_c1]
            cw_16 = schur_w[b0 + rel_c0 : b0 + rel_c1]
            sc_16 = _search_best_ue4m3_block16(W_16, global_scale, cw_16, ue4m3_lut, mag_lut)
            sf_out[:, orig_blk] = sc_16.to(torch.uint8)

            gs = ue4m3_lut[sc_16] * global_scale  # [N]
            inv_gs = torch.where(gs > 0.0, 1.0 / gs.clamp(min=1e-30), torch.zeros_like(gs))

            # Exact 16-step intra-block GPTQ update
            U_16 = U_sb[rel_c0:rel_c1, rel_c0:rel_c1]
            for j in range(16):
                w_col = W_16[:, j]
                nib_j, qv_j = quant_e2m1_torch(w_col * inv_gs)
                q_col = qv_j * gs
                nib_out[:, orig_c0 + j] = nib_j
                Q_out[:, orig_c0 + j] = q_col

                u_jj = U_16[j, j].clamp(min=1e-8)
                err_j = (w_col - q_col) / u_jj
                Err_sb[:, rel_c0 + j] = err_j
                if j + 1 < 16:
                    W_16[:, j + 1 :] -= err_j.unsqueeze(1) * U_16[j, j + 1 :].unsqueeze(0)

            # Update remaining 16-blocks within this super-block via single matmul
            if rel_c1 < B_cur:
                W_sb[:, rel_c1:] -= Err_sb[:, rel_c0:rel_c1] @ U_sb[rel_c0:rel_c1, rel_c1:]

        # Lazy trailing update across remaining columns [b1:K]
        if b1 < K:
            Work[:, b1:] -= Err_sb @ U[b0:b1, b1:]

    q_bytes = pack_nvfp4_nibbles_torch(nib_out)
    sf_bytes = sf_out.contiguous().cpu().numpy()
    return q_bytes, sf_bytes, global_scale, Q_out, chol_esc


# ============================================================================
# Streaming BF16 Layer-by-Layer Forward, Fidelity Pilot & Full DENSEW4R1 Packer
# ============================================================================

def _get_submod(root: nn.Module, dotted: str) -> nn.Module:
    mod = root
    for p in dotted.split("."):
        mod = getattr(mod, p)
    return mod


def _layer_proj_kinds(layer: nn.Module) -> List[int]:
    """Return ordered list of proj_kind integers present in this decoder layer."""
    kinds: List[int] = []
    if hasattr(layer, "linear_attn") and layer.linear_attn is not None:
        kinds.extend([DENSE_RHT_GDN_QKV, DENSE_RHT_GDN_Z, DENSE_RHT_GDN_OUT])
    if hasattr(layer, "self_attn") and layer.self_attn is not None:
        kinds.extend([DENSE_RHT_QSA_Q, DENSE_RHT_QSA_O])
    kinds.extend(
        [
            DENSE_RHT_SH_GATE,
            DENSE_RHT_SH_UP,
            DENSE_RHT_SH_DOWN,
            DENSE_RHT_HC_ATTN_DOWN,
            DENSE_RHT_HC_ATTN_UP,
            DENSE_RHT_HC_MLP_DOWN,
            DENSE_RHT_HC_MLP_UP,
        ]
    )
    return kinds


def _make_fast_moe_fwd(mod: nn.Module):
    """Fast sorted-token BF16 MoE forward (matches tools/pack_moe_int3_down.py)."""
    def _fast_fwd(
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
        flat_rw = top_k_weights.reshape(-1).to(hidden_states.dtype)
        order = torch.argsort(flat_exp, stable=True)
        s_exp = flat_exp[order]
        s_tok = flat_tok[order]
        s_rw = flat_rw[order].unsqueeze(-1)
        counts_cpu = torch.bincount(s_exp, minlength=E).tolist()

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
            out_e = nn.functional.linear(mid, mod.down_proj[e_idx])
            s_out[off:end] = out_e * s_rw[off:end]
            off = end
        final_hidden_states.index_add_(0, s_tok, s_out)
        return final_hidden_states

    return _fast_fwd


def _plan_entries_for_layers(
    layer_types: Sequence[str],
    first_layer: int,
    end_layer: int,
    use_rht: bool,
) -> Tuple[List[DenseRhtEntry], int, int]:
    """Deterministic directory plan & byte offsets for all packed dense entries."""
    entries: List[DenseRhtEntry] = []
    cur_rel = 0
    flags = DENSE_RHT_FLAG_ROTATED if use_rht else 0

    for l_idx in range(first_layer, end_layer + 1):
        is_gdn = layer_types[l_idx] == "linear_attention"
        kinds = (
            [DENSE_RHT_GDN_QKV, DENSE_RHT_GDN_Z, DENSE_RHT_GDN_OUT]
            if is_gdn
            else [DENSE_RHT_QSA_Q, DENSE_RHT_QSA_O]
        ) + [
            DENSE_RHT_SH_GATE,
            DENSE_RHT_SH_UP,
            DENSE_RHT_SH_DOWN,
            DENSE_RHT_HC_ATTN_DOWN,
            DENSE_RHT_HC_ATTN_UP,
            DENSE_RHT_HC_MLP_DOWN,
            DENSE_RHT_HC_MLP_UP,
        ]
        for pk in kinds:
            _, _, _, N, K = PROJ_KIND_SPECS[pk]
            dbytes = N * (K // 2)
            sbytes = N * (K // 16)
            cur_rel = align_up(cur_rel, DENSEW4R_PAYLOAD_ALIGN)
            d_rel = cur_rel
            cur_rel += dbytes
            cur_rel = align_up(cur_rel, DENSEW4R_PAYLOAD_ALIGN)
            s_rel = cur_rel
            cur_rel += sbytes
            entries.append(
                DenseRhtEntry(
                    layer_id=l_idx,
                    proj_kind=pk,
                    N=N,
                    K=K,
                    flags=flags,
                    global_scale=1.0,
                    data_rel_offset=d_rel,
                    scale_rel_offset=s_rel,
                    data_bytes=dbytes,
                    scale_bytes=sbytes,
                    reserved=0,
                )
            )

    payload_total = align_up(cur_rel, DENSEW4R_PAYLOAD_ALIGN)
    data_offset = align_up(DENSEW4R_DIR_OFFSET + len(entries) * DENSEW4R_ENTRY_SIZE, DENSEW4R_DATA_ALIGN)
    file_size = data_offset + payload_total
    return entries, data_offset, file_size


def _finalize_eval_metric(acc: Dict[str, float]) -> Dict[str, float]:
    ref_eng = max(acc["ref_eng"], 1e-12)
    out = {}
    for tag in ("rtn_w4a16", "rtn_w4a4", "rht_w4a16", "rht_w4a4"):
        h_rmse = math.sqrt(max(acc[f"{tag}_err2"], 0.0) / ref_eng)
        norm_q = max(acc[f"{tag}_norm2"], 1e-12)
        cos = acc[f"{tag}_dot"] / math.sqrt(ref_eng * norm_q)
        out[f"{tag}_h_rmse"] = h_rmse
        out[f"{tag}_cos"] = cos
    return out


def stream_pack_dense_rht_nvfp4(
    model_dir: Path,
    out_path: Optional[Path],
    first_layer: int = 2,
    end_layer: int = 38,
    num_seqs: int = 64,
    eval_seqs: int = 8,
    seq_len: int = 512,
    cal_batch_size: int = 8,
    seed: int = 20261206,
    damp: float = 0.01,
    diag_shrink: float = 0.1,
    headroom: float = 1.05,
    rht_block: int = DENSEW4R_RHT_BLOCK,
    rht_seed: int = DENSEW4R_RHT_SEED,
    use_rht: bool = True,
    use_gptq: bool = True,
    block_actorder: bool = True,
    device_str: str = "cuda",
    pilot_layers: Optional[Set[int]] = None,
    metrics_out: Optional[Path] = None,
    eval_cache_out: Optional[Path] = None,
    eval_cache_layers: Optional[Set[int]] = None,
    eval_cache_tokens: int = 256,
    max_uma_gib: float = 90.0,
) -> dict:
    """
    Stream Qwen4 BF16 trunk layer-by-layer, collect exact input Hessians in B16-RHT domain
    for all 12 dense projection families, quantize with H2-GPTQ NVFP4, measure strictly
    held-out W4A16 decode & 1-Term W4A4 prefill fidelity vs unrotated RTN NVFP4, and
    pack the verified DENSEW4R1 sidecar.
    """
    from transformers import AutoTokenizer, Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    from tools.collect_hessian import DEFAULT_PROMPTS_GUARD, build_calibration_sequences
    from tools.pack_moe_int3_down import _load_single_decoder_layer, _run_layer_batches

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
    hc_count = int(text_cfg.hc_count)
    layer_types = list(text_cfg.layer_types)

    if pilot_layers is not None:
        target_layers = sorted(pilot_layers)
        if not target_layers or min(target_layers) < 0 or max(target_layers) >= num_layers:
            raise ValueError(f"Invalid pilot_layers={sorted(pilot_layers)} for num_layers={num_layers}")
        max_run_layer = max(target_layers)
        write_file = False
        entries: List[DenseRhtEntry] = []
        entry_map: Dict[Tuple[int, int], DenseRhtEntry] = {}
        data_offset = 0
        file_size = 0
    else:
        if first_layer < 0 or end_layer < first_layer or end_layer >= num_layers:
            raise ValueError(f"Invalid layer range [{first_layer}..{end_layer}] for num_layers={num_layers}")
        target_layers = list(range(first_layer, end_layer + 1))
        max_run_layer = end_layer
        write_file = True
        if out_path is None:
            raise ValueError("out_path is required unless --pilot-layers is set")
        entries, data_offset, file_size = _plan_entries_for_layers(
            layer_types=layer_types,
            first_layer=first_layer,
            end_layer=end_layer,
            use_rht=use_rht,
        )
        entry_map = {(e.layer_id, e.proj_kind): e for e in entries}
    target_set = set(target_layers)

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    H_blk = build_hadamard_matrix(rht_block, device)
    ue4m3_lut = torch.from_numpy(UE4M3_LUT_NP).to(device=device)
    mag_lut = torch.from_numpy(E2M1_MAG_LUT_NP).to(device=device)
    signs_cache: Dict[int, torch.Tensor] = {}

    def get_signs(K: int) -> torch.Tensor:
        if K not in signs_cache:
            signs_cache[K] = deterministic_rht_signs(K, rht_seed, device)
        return signs_cache[K]

    # Track last layer touching each safetensors shard for immediate page-cache eviction
    shard_last_layer: Dict[str, int] = {}
    for ck, fn in weight_map.items():
        if ck.startswith("model.language_model.layers.") and ".ngram_embedding.shard_" not in ck:
            li = int(ck.split(".layers.")[1].split(".")[0])
            if li <= max_run_layer:
                shard_last_layer[fn] = max(shard_last_layer.get(fn, -1), li)

    # Strictly disjoint calibration & held-out evaluation sequences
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

    # Embed once & evict embedding shard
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

    mode_str = f"PILOT {target_layers}" if not write_file else f"FULL L{first_layer}..L{end_layer} ({len(target_layers)}L, {len(entries)} entries)"
    print(
        f"[DENSEW4R1] Starting {mode_str} on {device}: "
        f"RHT={'B'+str(rht_block) if use_rht else 'OFF'} seed=0x{rht_seed:08X}, "
        f"gptq={use_gptq}, block_actorder={block_actorder}, damp={damp}, diag_shrink={diag_shrink}, headroom={headroom}\n"
        f"  cal={num_seqs}x{seq_len}={num_seqs*seq_len:,d} tok, held-out={eval_seqs}x{seq_len}={eval_seqs*seq_len:,d} tok, "
        f"batch={cal_batch_size}"
        + (f"\n  out={out_path} ({file_size:,d} B = {file_size / (1024**2):.2f} MiB = {file_size / (1024**3):.4f} GiB)" if write_file else ""),
        flush=True,
    )

    fout = None
    tmp_path = None
    out_fd = -1
    if write_file:
        assert out_path is not None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        fout = tmp_path.open("w+b")
        fout.truncate(file_size)
        out_fd = fout.fileno()

    eval_cache_layer_set = eval_cache_layers if eval_cache_layers is not None else {2, 11, 19, 28, 38}
    saved_eval_cache: Dict[str, Dict[str, torch.Tensor]] = {}

    layer_metrics: List[dict] = []
    agg_by_kind: Dict[int, Dict[str, float]] = {}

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
            _record_telemetry()
            layer, ple_emb, used_shards = _load_single_decoder_layer(
                text_cfg=text_cfg,
                layer_idx=l_idx,
                model_dir=model_dir,
                weight_map=weight_map,
                device=device,
            )
            layer.mlp.experts.forward = _make_fast_moe_fwd(layer.mlp.experts)
            is_target = l_idx in target_set
            proj_kinds = _layer_proj_kinds(layer) if is_target else []

            # Phase 1: Calibration forward pass — collect per-input-group Hessians in B16-RHT domain
            H_groups: Dict[str, torch.Tensor] = {}
            tok_counts: Dict[str, int] = {}
            hooks = []
            if is_target:
                group_rep: Dict[str, Tuple[str, int]] = {}
                for pk in proj_kinds:
                    _, attr_path, grp, exp_N, exp_K = PROJ_KIND_SPECS[pk]
                    mod = _get_submod(layer, attr_path)
                    assert tuple(mod.weight.shape) == (exp_N, exp_K), (
                        f"L{l_idx} {attr_path}: shape {tuple(mod.weight.shape)} != ({exp_N}, {exp_K})"
                    )
                    if grp not in group_rep:
                        group_rep[grp] = (attr_path, exp_K)
                        H_groups[grp] = torch.zeros((exp_K, exp_K), dtype=torch.float32, device=device)
                        tok_counts[grp] = 0

                for grp, (attr_path, K_dim) in group_rep.items():
                    mod = _get_submod(layer, attr_path)
                    signs_k = get_signs(K_dim)

                    def _make_cal_hook(g_name: str, k_d: int, s_k: torch.Tensor):
                        def _hook(_m, inputs):
                            x = inputs[0].reshape(-1, k_d).float()
                            if use_rht:
                                x = apply_rht_right(x, H_blk, s_k)
                            H_groups[g_name].addmm_(x.T, x)
                            tok_counts[g_name] += int(x.shape[0])

                        return _hook

                    hooks.append(mod.register_forward_pre_hook(_make_cal_hook(grp, K_dim, signs_k)))

            _run_layer_batches(
                layer=layer,
                hidden_cpu=cal_hidden,
                input_ids_cpu=cal_input_ids,
                batch_size=cal_batch_size,
                device=device,
                rotary_emb=rotary_emb,
                text_cfg=text_cfg,
            )
            for h in hooks:
                h.remove()
            hooks.clear()

            # Phase 2: Quantize & pack all dense projections in this layer
            Q_rht_map: Dict[int, torch.Tensor] = {}
            Q_rtn_map: Dict[int, torch.Tensor] = {}
            chol_esc_total = 0
            t_q = time.monotonic()

            if is_target:
                for grp, H_mat in H_groups.items():
                    H_mat.div_(max(float(tok_counts[grp]), 1.0))

                for pk in proj_kinds:
                    _, attr_path, grp, exp_N, exp_K = PROJ_KIND_SPECS[pk]
                    W_bf16 = _get_submod(layer, attr_path).weight.data
                    signs_k = get_signs(exp_K)

                    qb, sfb, g_scale, Q_dom, c_esc = quantize_dense_nvfp4_rht_gptq(
                        W_bf16,
                        H_blk=H_blk,
                        signs=signs_k,
                        H_rot=H_groups[grp],
                        n_tokens=tok_counts[grp],
                        ue4m3_lut=ue4m3_lut,
                        mag_lut=mag_lut,
                        use_rht=use_rht,
                        use_gptq=use_gptq,
                        block_actorder=block_actorder,
                        damp=damp,
                        diag_shrink=diag_shrink,
                        headroom=headroom,
                    )
                    chol_esc_total += c_esc

                    if write_file:
                        ent = entry_map[(l_idx, pk)]
                        ent.global_scale = float(g_scale)
                        assert qb.nbytes == ent.data_bytes and sfb.nbytes == ent.scale_bytes
                        fout.seek(data_offset + ent.data_rel_offset)
                        fout.write(qb.tobytes())
                        fout.seek(data_offset + ent.scale_rel_offset)
                        fout.write(sfb.tobytes())

                    if eval_hidden is not None:
                        Q_rht_map[pk] = Q_dom
                        _, _, _, Q_rtn = quantize_dense_nvfp4_rtn(
                            W_bf16, ue4m3_lut=ue4m3_lut, mag_lut=mag_lut, mse_search=False
                        )
                        Q_rtn_map[pk] = Q_rtn

                if write_file:
                    fout.flush()
                    # Evict written layer payload from OS page cache
                    layer_ents = [entry_map[(l_idx, pk)] for pk in proj_kinds]
                    lo_off = data_offset + min(e.data_rel_offset for e in layer_ents)
                    hi_off = data_offset + max(e.scale_rel_offset + e.scale_bytes for e in layer_ents)
                    _posix_fadvise_dontneed(out_fd, lo_off, hi_off - lo_off)

                H_groups.clear()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            dt_quant = time.monotonic() - t_q

            # Phase 3: Strictly held-out evaluation pass (W4A16 decode & 1-Term W4A4 prefill)
            ev_acc: Dict[int, Dict[str, float]] = {}
            ev_cache_layer_buf: Dict[str, List[torch.Tensor]] = defaultdict(list)
            ev_cache_toks_got: Dict[str, int] = defaultdict(int)
            save_this_eval = (
                is_target and eval_cache_out is not None and l_idx in eval_cache_layer_set
            )

            if eval_hidden is not None:
                if is_target:
                    # Group proj_kinds by input group so we quantize X_eval once per input group!
                    grp_to_pks: Dict[str, List[int]] = defaultdict(list)
                    for pk in proj_kinds:
                        _, _, grp, _, _ = PROJ_KIND_SPECS[pk]
                        grp_to_pks[grp].append(pk)
                        ev_acc[pk] = {
                            "ref_eng": 0.0,
                            "rtn_w4a16_err2": 0.0,
                            "rtn_w4a16_dot": 0.0,
                            "rtn_w4a16_norm2": 0.0,
                            "rtn_w4a4_err2": 0.0,
                            "rtn_w4a4_dot": 0.0,
                            "rtn_w4a4_norm2": 0.0,
                            "rht_w4a16_err2": 0.0,
                            "rht_w4a16_dot": 0.0,
                            "rht_w4a16_norm2": 0.0,
                            "rht_w4a4_err2": 0.0,
                            "rht_w4a4_dot": 0.0,
                            "rht_w4a4_norm2": 0.0,
                        }

                    for grp, pks in grp_to_pks.items():
                        rep_attr, _, _, _, K_dim = (
                            PROJ_KIND_SPECS[pks[0]][1],
                            None,
                            None,
                            None,
                            PROJ_KIND_SPECS[pks[0]][4],
                        )
                        rep_mod = _get_submod(layer, rep_attr)
                        signs_k = get_signs(K_dim)

                        def _make_eval_hook(g_name: str, pk_list: List[int], k_d: int, s_k: torch.Tensor):
                            def _hook(_m, inputs):
                                x_raw = inputs[0].reshape(-1, k_d).float()
                                if save_this_eval and ev_cache_toks_got[g_name] < eval_cache_tokens:
                                    need = eval_cache_tokens - ev_cache_toks_got[g_name]
                                    # Strided sample across tokens for diversity
                                    step = max(1, x_raw.shape[0] // max(need, 1))
                                    take = x_raw[::step][:need].to(torch.float16).cpu()
                                    ev_cache_layer_buf[g_name].append(take)
                                    ev_cache_toks_got[g_name] += int(take.shape[0])

                                x_rot = apply_rht_right(x_raw, H_blk, s_k) if use_rht else x_raw
                                x_raw_q4 = quantize_activations_1term_nvfp4(x_raw, ue4m3_lut, mag_lut)
                                x_rot_q4 = quantize_activations_1term_nvfp4(x_rot, ue4m3_lut, mag_lut)

                                for pk_i in pk_list:
                                    w_ref = _get_submod(layer, PROJ_KIND_SPECS[pk_i][1]).weight.data.float()
                                    y_ref = nn.functional.linear(x_raw, w_ref)
                                    acc = ev_acc[pk_i]
                                    acc["ref_eng"] += float(y_ref.pow(2).sum().item())

                                    # 1. Unrotated RTN W4A16 (decode baseline)
                                    y_rtn_16 = nn.functional.linear(x_raw, Q_rtn_map[pk_i])
                                    acc["rtn_w4a16_err2"] += float((y_ref - y_rtn_16).pow(2).sum().item())
                                    acc["rtn_w4a16_dot"] += float((y_ref * y_rtn_16).sum().item())
                                    acc["rtn_w4a16_norm2"] += float(y_rtn_16.pow(2).sum().item())

                                    # 2. Unrotated RTN 1-Term W4A4 (prefill baseline)
                                    y_rtn_4 = nn.functional.linear(x_raw_q4, Q_rtn_map[pk_i])
                                    acc["rtn_w4a4_err2"] += float((y_ref - y_rtn_4).pow(2).sum().item())
                                    acc["rtn_w4a4_dot"] += float((y_ref * y_rtn_4).sum().item())
                                    acc["rtn_w4a4_norm2"] += float(y_rtn_4.pow(2).sum().item())

                                    # 3. B16-RHT + H2-GPTQ W4A16 (decode target)
                                    y_rht_16 = nn.functional.linear(x_rot, Q_rht_map[pk_i])
                                    acc["rht_w4a16_err2"] += float((y_ref - y_rht_16).pow(2).sum().item())
                                    acc["rht_w4a16_dot"] += float((y_ref * y_rht_16).sum().item())
                                    acc["rht_w4a16_norm2"] += float(y_rht_16.pow(2).sum().item())

                                    # 4. B16-RHT + H2-GPTQ 1-Term W4A4 (prefill target)
                                    y_rht_4 = nn.functional.linear(x_rot_q4, Q_rht_map[pk_i])
                                    acc["rht_w4a4_err2"] += float((y_ref - y_rht_4).pow(2).sum().item())
                                    acc["rht_w4a4_dot"] += float((y_ref * y_rht_4).sum().item())
                                    acc["rht_w4a4_norm2"] += float(y_rht_4.pow(2).sum().item())

                            return _hook

                        hooks.append(rep_mod.register_forward_pre_hook(_make_eval_hook(grp, pks, K_dim, signs_k)))

                _run_layer_batches(
                    layer=layer,
                    hidden_cpu=eval_hidden,
                    input_ids_cpu=eval_input_ids,
                    batch_size=cal_batch_size,
                    device=device,
                    rotary_emb=rotary_emb,
                    text_cfg=text_cfg,
                )
                for h in hooks:
                    h.remove()
                hooks.clear()

            if save_this_eval and ev_cache_layer_buf:
                saved_eval_cache[f"L{l_idx}"] = {
                    g: torch.cat(chunks, dim=0)[:eval_cache_tokens].contiguous()
                    for g, chunks in ev_cache_layer_buf.items()
                }

            # Cleanup layer, PLE mmaps, and completed safetensors shards
            if ple_emb is not None:
                ple_emb.close()
            Q_rht_map.clear()
            Q_rtn_map.clear()
            del layer, ple_emb
            for fn in used_shards:
                if shard_last_layer.get(fn, -1) <= l_idx:
                    _evict_file_cache(model_dir / fn)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            avail_end, pwr_w, tmp_c = _record_telemetry()
            dt_l = time.monotonic() - t_l

            if is_target:
                proj_summary = {}
                for pk in proj_kinds:
                    if pk in ev_acc:
                        pm = _finalize_eval_metric(ev_acc[pk])
                        proj_summary[PROJ_KIND_NAMES[pk]] = pm
                        if pk not in agg_by_kind:
                            agg_by_kind[pk] = {k: 0.0 for k in ev_acc[pk]}
                        for k, v in ev_acc[pk].items():
                            agg_by_kind[pk][k] += v

                layer_metrics.append(
                    {
                        "layer": l_idx,
                        "layer_type": layer_types[l_idx],
                        "chol_escalated": chol_esc_total,
                        "dt_quant_s": dt_quant,
                        "dt_total_s": dt_l,
                        "projections": proj_summary,
                    }
                )
                # Concise per-layer log highlighting headline projections
                key_proj = "gdn_qkv" if "gdn_qkv" in proj_summary else "qsa_q"
                kp = proj_summary.get(key_proj, {})
                hcd = proj_summary.get("hc_attn_down", {})
                pwr_str = f"{pwr_w:.1f}W/{tmp_c:.0f}C" if (pwr_w is not None and tmp_c is not None) else "n/a"
                print(
                    f"  [L{l_idx:02d} {layer_types[l_idx][:3]}] "
                    f"{key_proj} W4A16={kp.get('rht_w4a16_h_rmse', 0)*100:.2f}%(vs {kp.get('rtn_w4a16_h_rmse', 0)*100:.2f}%) "
                    f"W4A4={kp.get('rht_w4a4_h_rmse', 0)*100:.2f}%(vs {kp.get('rtn_w4a4_h_rmse', 0)*100:.2f}%) | "
                    f"hc_dn W4A16={hcd.get('rht_w4a16_h_rmse', 0)*100:.2f}%(vs {hcd.get('rtn_w4a16_h_rmse', 0)*100:.2f}%) | "
                    f"esc={chol_esc_total} dt={dt_l:.1f}s(q={dt_quant:.2f}s) avail={avail_end:.1f}G {pwr_str}",
                    flush=True,
                )
            else:
                print(
                    f"  [L{l_idx:02d}] passthrough (bf16 hidden updated) dt={dt_l:.1f}s avail={avail_end:.1f}G",
                    flush=True,
                )

        # Finalize binary sidecar header + directory + CRCs
        header_info = {}
        if write_file:
            assert fout is not None and tmp_path is not None and out_path is not None
            payload_len = file_size - data_offset
            sample_crc32 = compute_sample_crc32(fout, data_offset, payload_len)
            hdr_bytes, dir_bytes = pack_dense_rht_header_and_dir(
                num_layers=num_layers,
                entries=entries,
                file_size=file_size,
                sample_crc32=sample_crc32,
                rht_block=rht_block,
                rht_seed=rht_seed,
                flags=0,
                dir_offset=DENSEW4R_DIR_OFFSET,
                data_offset=data_offset,
            )
            fout.seek(0)
            fout.write(hdr_bytes)
            fout.seek(DENSEW4R_DIR_OFFSET)
            fout.write(dir_bytes)
            pad_len = data_offset - (DENSEW4R_DIR_OFFSET + len(dir_bytes))
            if pad_len > 0:
                fout.write(b"\x00" * pad_len)
            fout.flush()
            os.fsync(out_fd)
            _posix_fadvise_dontneed(out_fd, 0, file_size)
            fout.close()
            fout = None
            os.replace(tmp_path, out_path)
            hdr, ver_entries = verify_dense_rht_file(out_path)
            header_info = {
                "out_path": str(out_path),
                "file_size": hdr.file_size,
                "file_size_mib": hdr.file_size / (1024.0 ** 2),
                "file_size_gib": hdr.file_size / (1024.0 ** 3),
                "num_layers": hdr.num_layers,
                "first_layer": first_layer,
                "end_layer": end_layer,
                "num_entries": hdr.num_entries,
                "rht_block": hdr.rht_block,
                "rht_seed": f"0x{hdr.rht_seed:08X}",
                "dir_offset": hdr.dir_offset,
                "data_offset": hdr.data_offset,
                "sample_crc32": f"0x{hdr.sample_crc32:08X}",
                "header_crc32": f"0x{hdr.header_crc32:08X}",
            }
            assert len(ver_entries) == len(entries)
    finally:
        if fout is not None:
            fout.close()
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if eval_cache_out is not None and saved_eval_cache:
        eval_cache_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_ec = eval_cache_out.with_suffix(eval_cache_out.suffix + ".tmp")
        torch.save(
            {
                "eval_seqs": eval_seqs,
                "seq_len": seq_len,
                "seed": seed,
                "tokens_per_group": eval_cache_tokens,
                "layers": saved_eval_cache,
            },
            tmp_ec,
        )
        os.replace(tmp_ec, eval_cache_out)
        print(f"[DENSEW4R1] Saved held-out eval activations ({len(saved_eval_cache)}L) -> {eval_cache_out}", flush=True)

    # Aggregate table across all 12 proj_kind families
    by_proj_kind = {}
    print("\n[DENSEW4R1] === Held-Out Fidelity Summary Across All 12 Projection Families ===", flush=True)
    print(
        f"{'kind':>4} {'name':<13} | {'RTN W4A16':>18} | {'RHT+GPTQ W4A16':>18} | "
        f"{'RTN W4A4 (1T)':>18} | {'RHT+GPTQ W4A4 (1T)':>18} | {'W4A16 drop':>10} {'W4A4 drop':>10}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for pk in sorted(agg_by_kind.keys()):
        m = _finalize_eval_metric(agg_by_kind[pk])
        name = PROJ_KIND_NAMES[pk]
        drop16 = (1.0 - m["rht_w4a16_h_rmse"] / max(m["rtn_w4a16_h_rmse"], 1e-12)) * 100.0
        drop4 = (1.0 - m["rht_w4a4_h_rmse"] / max(m["rtn_w4a4_h_rmse"], 1e-12)) * 100.0
        by_proj_kind[str(pk)] = {"name": name, **m, "w4a16_rmse_drop_pct": drop16, "w4a4_rmse_drop_pct": drop4}
        print(
            f"{pk:>4} {name:<13} | "
            f"{m['rtn_w4a16_h_rmse']*100:6.2f}% / {m['rtn_w4a16_cos']:.5f} | "
            f"{m['rht_w4a16_h_rmse']*100:6.2f}% / {m['rht_w4a16_cos']:.5f} | "
            f"{m['rtn_w4a4_h_rmse']*100:6.2f}% / {m['rtn_w4a4_cos']:.5f} | "
            f"{m['rht_w4a4_h_rmse']*100:6.2f}% / {m['rht_w4a4_cos']:.5f} | "
            f"{drop16:+9.1f}% {drop4:+9.1f}%",
            flush=True,
        )

    elapsed = time.monotonic() - t0
    summary = {
        **header_info,
        "mode": "pilot" if not write_file else "full",
        "num_seqs": num_seqs,
        "eval_seqs": eval_seqs,
        "seq_len": seq_len,
        "damp": damp,
        "diag_shrink": diag_shrink,
        "headroom": headroom,
        "use_rht": use_rht,
        "use_gptq": use_gptq,
        "block_actorder": block_actorder,
        "elapsed_s": elapsed,
        "peak_uma_gib": peak_uma_gib,
        "peak_gpu_power_w": peak_pwr_w,
        "peak_gpu_temp_c": peak_temp_c,
        "by_proj_kind": by_proj_kind,
        "layers": layer_metrics,
    }

    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"\n[DENSEW4R1] DONE ({mode_str}) in {elapsed:.1f}s | "
        f"peak UMA={peak_uma_gib:.1f} GiB, pwr={peak_pwr_w:.1f} W, temp={peak_temp_c:.0f} C",
        flush=True,
    )
    if write_file:
        print(
            f"[DENSEW4R1] VERIFIED {out_path}: {header_info['file_size']:,d} B "
            f"({header_info['file_size_mib']:.2f} MiB / {header_info['file_size_gib']:.4f} GiB) | "
            f"entries={header_info['num_entries']} | data_offset={header_info['data_offset']} | "
            f"sample_crc32={header_info['sample_crc32']} header_crc32={header_info['header_crc32']}",
            flush=True,
        )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline DENSEW4R1 B16-RHT + H2-GPTQ Dense NVFP4 Packer & Pilot")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4 safetensors directory")
    ap.add_argument("--out", type=Path, default=None, help="Output DENSEW4R1 .bin file path")
    ap.add_argument("--first-layer", type=int, default=2, help="First layer to pack inclusive (default: 2)")
    ap.add_argument("--end-layer", type=int, default=38, help="Last layer to pack inclusive (default: 38)")
    ap.add_argument("--num-seqs", type=int, default=64, help="Calibration sequences (default: 64)")
    ap.add_argument("--eval-seqs", type=int, default=8, help="Strictly disjoint held-out eval sequences (default: 8)")
    ap.add_argument("--seq-len", type=int, default=512, help="Tokens per sequence (default: 512)")
    ap.add_argument("--cal-batch-size", type=int, default=8, help="Mini-batch size for BF16 forward (default: 8)")
    ap.add_argument("--seed", type=int, default=20261206, help="Calibration corpus RNG seed")
    ap.add_argument("--damp", type=float, default=0.01, help="GPTQ relative damping (default: 0.01)")
    ap.add_argument("--diag-shrink", type=float, default=0.1, help="Ledoit-Wolf shrinkage alpha (default: 0.1)")
    ap.add_argument("--headroom", type=float, default=1.05, help="Global scale headroom multiplier for GPTQ (default: 1.05)")
    ap.add_argument("--rht-block", type=int, default=DENSEW4R_RHT_BLOCK, help="RHT block size (default: 16)")
    ap.add_argument("--rht-seed", type=lambda s: int(s, 0), default=DENSEW4R_RHT_SEED, help="RHT sign seed (default: 0xCAFEBABE)")
    ap.add_argument("--no-rht", action="store_true", help="Disable B16-RHT (ablation/testing only)")
    ap.add_argument("--no-gptq", action="store_true", help="Disable H2-GPTQ (ablation/testing only)")
    ap.add_argument("--no-block-actorder", action="store_true", help="Disable block-16 descending-Hessian ordering")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device: cuda or cpu (default: cuda)")
    ap.add_argument(
        "--pilot-layers",
        type=str,
        default=None,
        help="Comma-separated pilot layers (e.g. '2,11,19,28,38') to run fidelity pilot without writing output",
    )
    ap.add_argument("--metrics-out", type=Path, default=None, help="Optional JSON path to save full diagnostics")
    ap.add_argument(
        "--eval-cache-out",
        type=Path,
        default=None,
        help="Optional .pt path to save sampled held-out activations for offline test verification",
    )
    ap.add_argument("--max-uma-gib", type=float, default=90.0, help="Host UMA safety ceiling in GiB (default: 90.0)")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing DENSEW4R1 file and exit")
    args = ap.parse_args()

    if args.verify is not None:
        hdr, entries = verify_dense_rht_file(args.verify)
        layers = sorted({e.layer_id for e in entries})
        print(
            f"[DENSEW4R1] VERIFIED {args.verify}: {hdr.num_entries} entries across "
            f"L{layers[0]}..L{layers[-1]}/{hdr.num_layers} ({len(layers)}L) | "
            f"RHT=B{hdr.rht_block} seed=0x{hdr.rht_seed:08X} | "
            f"data_offset={hdr.data_offset} size={hdr.file_size:,d}B ({hdr.file_size / (1024**2):.2f} MiB) | "
            f"sample_crc32=0x{hdr.sample_crc32:08X} header_crc32=0x{hdr.header_crc32:08X}"
        )
        return 0

    if args.model_dir is None:
        ap.error("--model-dir is required unless --verify is given")

    pilot_set = None
    if args.pilot_layers is not None:
        pilot_set = {int(s.strip()) for s in args.pilot_layers.split(",") if s.strip()}
    elif args.out is None:
        ap.error("--out is required unless --verify or --pilot-layers is given")

    stream_pack_dense_rht_nvfp4(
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
        headroom=args.headroom,
        rht_block=args.rht_block,
        rht_seed=args.rht_seed,
        use_rht=not args.no_rht,
        use_gptq=not args.no_gptq,
        block_actorder=not args.no_block_actorder,
        device_str=args.device,
        pilot_layers=pilot_set,
        metrics_out=args.metrics_out,
        eval_cache_out=args.eval_cache_out,
        max_uma_gib=args.max_uma_gib,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
