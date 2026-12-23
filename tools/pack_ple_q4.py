#!/usr/bin/env python3
"""
Clean-Room MIT Offline Packer for 4-Bit Block-32 Gaussian Lloyd-Max PLE ("PLEQ4LM1").

Packs the 128 sharded BF16 PLE n-gram embedding tables of Qwen4-35B-A3B
(160,003,584 x 128) in exact numeric shard order (shard_0 .. shard_127, matching
qwen4_ple_fp8.bin row-for-row) into a compact 4-bit Gaussian Lloyd-Max sidecar:
  - scale_dtype=1 (FP8_E4M3FN, 4 B/row): ~10.133 GiB (saves ~9.24 GiB vs FP8 PLE)
  - scale_dtype=2 (FP16,       8 B/row): ~10.729 GiB (saves ~8.64 GiB vs FP8 PLE)

Binary Contract ("PLEQ4LM1", v1):
  Header (256 B little-endian, zero-padded to codes_offset = 4096):
    0..8    char[8]   magic         = b"PLEQ4LM1"
    8..12   uint32    version       = 1
    12..16  uint32    row_dim       = 128
    16..20  uint32    block_size    = 32
    20..24  uint32    scale_dtype   = 1 (FP8_E4M3) | 2 (FP16)
    24..28  uint32    flags         = 0
    28..32  float32   global_scale  (dequant = codebook[nib] * blk_scale * global_scale)
    32..40  uint64    total_rows
    40..104 float32[16] codebook    (monotonically ascending 16-level N(0,1) Lloyd-Max)
    104..112 uint64   codes_offset  = 4096
    112..120 uint64   scales_offset = align_up(4096 + total_rows * (row_dim // 2), 4096)
    120..128 uint64   file_size     = scales_offset + total_rows * (row_dim // block_size) * scale_bytes
    128..132 uint32   sample_crc32  = crc32(codes[:4096] + scales[:4096] + scales[-4096:])
    132..136 uint32   header_crc32  = crc32(header[0:132])
    136..256 uint8[120] reserved    = zeros

  Payload:
    - At codes_offset:  total_rows * (row_dim // 2) bytes. Byte k packs even element 2*k
      in low nibble (& 0x0F) and odd element 2*k+1 in high nibble (<< 4).
    - At scales_offset: total_rows * (row_dim // block_size) scales (uint8 FP8_E4M3FN or
      float16 little-endian), block b = j // block_size.

Zero hardcoded local paths: pass --model-dir and --out explicitly.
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


# ============================================================================
# PLEQ4LM1 Binary Format Constants
# ============================================================================

PLEQ4_MAGIC = b"PLEQ4LM1"
PLEQ4_VERSION = 1
PLEQ4_HEADER_SIZE = 256
PLEQ4_ALIGN = 4096

PLEQ4_SCALE_FP8_E4M3 = 1
PLEQ4_SCALE_FP16 = 2

PLEQ4_CODEBOOK: Tuple[float, ...] = (
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9424, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9424,
     1.2562,  1.6180,  2.0690,  2.7326,
)

# Header layout: 8 + 5*4 + 4 + 8 + 16*4 + 3*8 + 2*4 + 120 = 256 bytes
PLEQ4_HEADER_STRUCT = struct.Struct("<8sIIIIIfQ16fQQQII120s")
assert PLEQ4_HEADER_STRUCT.size == PLEQ4_HEADER_SIZE
PLEQ4_HEADER_CRC_END = 132

NGRAM_SHARD_MARKER = ".ple.ple_embedding.ngram_embedding.shard_"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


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
class PLEQ4Header:
    magic: bytes
    version: int
    row_dim: int
    block_size: int
    scale_dtype: int
    flags: int
    global_scale: float
    total_rows: int
    codebook: Tuple[float, ...]
    codes_offset: int
    scales_offset: int
    file_size: int
    sample_crc32: int
    header_crc32: int


def pack_ple_q4_header(
    row_dim: int,
    block_size: int,
    scale_dtype: int,
    global_scale: float,
    total_rows: int,
    sample_crc32: int,
    codebook: Sequence[float] = PLEQ4_CODEBOOK,
    flags: int = 0,
    codes_offset: int = PLEQ4_ALIGN,
) -> bytes:
    assert len(codebook) == 16
    assert row_dim % 2 == 0 and row_dim % block_size == 0
    assert scale_dtype in (PLEQ4_SCALE_FP8_E4M3, PLEQ4_SCALE_FP16)
    bytes_per_row_codes = row_dim // 2
    num_blocks = row_dim // block_size
    scale_elem_bytes = 1 if scale_dtype == PLEQ4_SCALE_FP8_E4M3 else 2

    codes_len = total_rows * bytes_per_row_codes
    scales_offset = align_up(codes_offset + codes_len, PLEQ4_ALIGN)
    scales_len = total_rows * num_blocks * scale_elem_bytes
    file_size = scales_offset + scales_len

    # Pack first 132 bytes with placeholder header_crc32=0, compute CRC32 over [0..132)
    raw0 = PLEQ4_HEADER_STRUCT.pack(
        PLEQ4_MAGIC,
        PLEQ4_VERSION,
        row_dim,
        block_size,
        scale_dtype,
        flags,
        float(global_scale),
        total_rows,
        *(float(c) for c in codebook),
        codes_offset,
        scales_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        0,
        b"\x00" * 120,
    )
    hcrc = zlib.crc32(raw0[:PLEQ4_HEADER_CRC_END]) & 0xFFFFFFFF
    return PLEQ4_HEADER_STRUCT.pack(
        PLEQ4_MAGIC,
        PLEQ4_VERSION,
        row_dim,
        block_size,
        scale_dtype,
        flags,
        float(global_scale),
        total_rows,
        *(float(c) for c in codebook),
        codes_offset,
        scales_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        hcrc,
        b"\x00" * 120,
    )


def parse_ple_q4_header(raw: bytes) -> PLEQ4Header:
    if len(raw) < PLEQ4_HEADER_SIZE:
        raise ValueError(f"Header too short: {len(raw)} < {PLEQ4_HEADER_SIZE}")
    fields = PLEQ4_HEADER_STRUCT.unpack(raw[:PLEQ4_HEADER_SIZE])
    magic = fields[0]
    version, row_dim, block_size, scale_dtype, flags = fields[1:6]
    global_scale = fields[6]
    total_rows = fields[7]
    codebook = tuple(fields[8:24])
    codes_offset, scales_offset, file_size = fields[24:27]
    sample_crc32, header_crc32 = fields[27:29]
    reserved = fields[29]

    if magic != PLEQ4_MAGIC:
        raise ValueError(f"Bad magic: {magic!r} != {PLEQ4_MAGIC!r}")
    if version != PLEQ4_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    expect_hcrc = zlib.crc32(raw[:PLEQ4_HEADER_CRC_END]) & 0xFFFFFFFF
    if header_crc32 != expect_hcrc:
        raise ValueError(f"Header CRC32 mismatch: got 0x{header_crc32:08X}, expected 0x{expect_hcrc:08X}")
    if any(b != 0 for b in reserved):
        raise ValueError("Non-zero reserved bytes in PLEQ4LM1 header")

    return PLEQ4Header(
        magic=magic,
        version=version,
        row_dim=row_dim,
        block_size=block_size,
        scale_dtype=scale_dtype,
        flags=flags,
        global_scale=global_scale,
        total_rows=total_rows,
        codebook=codebook,
        codes_offset=codes_offset,
        scales_offset=scales_offset,
        file_size=file_size,
        sample_crc32=sample_crc32,
        header_crc32=header_crc32,
    )


def compute_ple_q4_sample_crc32(f, codes_offset: int, codes_len: int, scales_offset: int, scales_len: int) -> int:
    c_n = min(4096, codes_len)
    s_n = min(4096, scales_len)
    f.seek(codes_offset)
    c_head = f.read(c_n)
    f.seek(scales_offset)
    s_head = f.read(s_n)
    f.seek(scales_offset + scales_len - s_n)
    s_tail = f.read(s_n)
    crc = zlib.crc32(c_head, 0)
    crc = zlib.crc32(s_head, crc)
    crc = zlib.crc32(s_tail, crc)
    return crc & 0xFFFFFFFF


# ============================================================================
# Core Block-32 Gaussian Lloyd-Max Quantizer & Bit-Exact Unpacker
# ============================================================================

@torch.no_grad()
def quantize_ple_q4_chunk(
    x_f32: torch.Tensor,
    cb: torch.Tensor,
    mid: torch.Tensor,
    block_size: int = 32,
    scale_dtype: int = PLEQ4_SCALE_FP8_E4M3,
    global_scale: float = 1.0,
    ulp_radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Quantize [R, D] FP32 PLE rows into packed uint8 codes [R, D//2] and scales
    ([R, D//block_size] uint8 for FP8_E4M3FN, or float16 for FP16).

    For FP8_E4M3FN, searches discrete positive FP8 scales in [-ulp_radius..+ulp_radius]
    around the initial block RMS scale to directly minimize block reconstruction MSE
    under the discrete FP8 scale grid.

    Returns (codes_u8_np, scales_np, sum_sq_err, sum_sq_ref, sum_cos).
    """
    R, D = x_f32.shape
    assert D % block_size == 0 and D % 2 == 0
    num_blocks = D // block_size
    xb = x_f32.reshape(R * num_blocks, block_size)
    rms = xb.pow(2).mean(dim=-1).sqrt()
    nonzero = rms > 0.0
    gs = float(global_scale)

    if scale_dtype == PLEQ4_SCALE_FP8_E4M3:
        # Initial FP8 code from block RMS / global_scale (clamp to max finite E4M3FN = 448.0 -> 0x7E = 126)
        s0_scaled = (rms / gs).clamp(min=0.0, max=448.0)
        u0 = s0_scaled.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int16)

        best_err = torch.full((xb.shape[0],), float("inf"), dtype=torch.float32, device=xb.device)
        best_u = u0.clone()

        for du in range(-ulp_radius, ulp_radius + 1):
            uc = (u0 + du).clamp(1, 126).to(torch.uint8)
            sq = uc.view(torch.float8_e4m3fn).float() * gs
            nib = torch.bucketize(xb / sq.unsqueeze(1), mid)
            err = (xb - cb[nib] * sq.unsqueeze(1)).pow(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_u = torch.where(better, uc.to(torch.int16), best_u)

        # Preserve exact zero blocks as scale byte 0 (0.0)
        scales_u8 = torch.where(nonzero, best_u.to(torch.uint8), torch.zeros_like(best_u, dtype=torch.uint8))
        sq_final = scales_u8.view(torch.float8_e4m3fn).float() * gs
        safe_sq = torch.where(sq_final > 0.0, sq_final, torch.ones_like(sq_final))
        nib_final = torch.bucketize(xb / safe_sq.unsqueeze(1), mid).to(torch.uint8)
        nib_final = torch.where(nonzero.unsqueeze(1), nib_final, torch.zeros_like(nib_final))

        scales_out = scales_u8.reshape(R, num_blocks).cpu().numpy()
    elif scale_dtype == PLEQ4_SCALE_FP16:
        # Grid search multipliers around RMS + 1 ALS polish in FP16
        best_err = torch.full((xb.shape[0],), float("inf"), dtype=torch.float32, device=xb.device)
        best_s = rms.clamp(min=1e-7)
        for mult in (0.76, 0.82, 0.88, 0.94, 1.00, 1.06, 1.12, 1.18):
            sc = (rms * mult).clamp(min=1e-7)
            nib = torch.bucketize(xb / sc.unsqueeze(1), mid)
            err = (xb - cb[nib] * sc.unsqueeze(1)).pow(2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)

        # 1 ALS least-squares polish
        nib_p = torch.bucketize(xb / best_s.unsqueeze(1), mid)
        c_p = cb[nib_p]
        s_als = ((xb * c_p).sum(dim=-1) / c_p.pow(2).sum(dim=-1).clamp(min=1e-12)).clamp(min=0.0)
        s_fp16 = (s_als / gs).clamp(min=0.0, max=65504.0).to(torch.float16)
        s_fp16 = torch.where(nonzero, s_fp16, torch.zeros_like(s_fp16))
        sq_final = s_fp16.float() * gs
        safe_sq = torch.where(sq_final > 0.0, sq_final, torch.ones_like(sq_final))
        nib_final = torch.bucketize(xb / safe_sq.unsqueeze(1), mid).to(torch.uint8)
        nib_final = torch.where(nonzero.unsqueeze(1), nib_final, torch.zeros_like(nib_final))

        scales_out = s_fp16.reshape(R, num_blocks).cpu().numpy().astype("<f2", copy=False)
    else:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype}")

    # Reconstruction error and cosine similarity diagnostics
    recon = (cb[nib_final.long()] * sq_final.unsqueeze(1)).reshape(R, D)
    sum_sq_err = float((x_f32 - recon).pow(2).sum().item())
    sum_sq_ref = float(x_f32.pow(2).sum().item())
    cos_rows = torch.nn.functional.cosine_similarity(x_f32, recon, dim=-1, eps=1e-12)
    sum_cos = float(cos_rows.sum().item())

    # Pack nibbles: even element 2*k -> low nibble, odd element 2*k+1 -> high nibble
    nib_rows = nib_final.reshape(R, D // 2, 2)
    packed = (nib_rows[:, :, 0] & 0x0F) | ((nib_rows[:, :, 1] & 0x0F) << 4)
    codes_out = packed.cpu().numpy()

    return codes_out, scales_out, sum_sq_err, sum_sq_ref, sum_cos


def unpack_ple_q4_chunk_cpu(
    codes_u8: np.ndarray,
    scales: np.ndarray,
    codebook: Sequence[float] = PLEQ4_CODEBOOK,
    block_size: int = 32,
    scale_dtype: int = PLEQ4_SCALE_FP8_E4M3,
    global_scale: float = 1.0,
) -> np.ndarray:
    """Bit-exact CPU FP32 reference unpacker matching the PLEQ4LM1 contract."""
    R, half_d = codes_u8.shape
    D = half_d * 2
    assert D % block_size == 0
    num_blocks = D // block_size
    assert scales.shape == (R, num_blocks)

    cb = np.asarray(codebook, dtype=np.float32)
    lo = codes_u8 & 0x0F
    hi = (codes_u8 >> 4) & 0x0F
    nibs = np.empty((R, D), dtype=np.uint8)
    nibs[:, 0::2] = lo
    nibs[:, 1::2] = hi

    vals = cb[nibs]  # [R, D]

    if scale_dtype == PLEQ4_SCALE_FP8_E4M3:
        sc_f32 = torch.from_numpy(np.array(scales, dtype=np.uint8, copy=True)).view(torch.float8_e4m3fn).float().numpy()
    elif scale_dtype == PLEQ4_SCALE_FP16:
        sc_f32 = np.asarray(scales, dtype=np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unsupported scale_dtype={scale_dtype}")

    eff_sc = sc_f32 * np.float32(global_scale)
    out = (vals.reshape(R, num_blocks, block_size) * eff_sc[:, :, None]).reshape(R, D)
    return out


# ============================================================================
# Safetensors PLE Shard Metadata Discovery (Exact Numeric Shard Order 0..127)
# ============================================================================

@dataclasses.dataclass
class PLEShardMeta:
    shard_idx: int
    tensor_name: str
    path: Path
    file_offset: int
    num_rows: int
    row_dim: int


def discover_ple_shards(model_dir: Path) -> List[PLEShardMeta]:
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing safetensors index: {idx_path}")
    weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]

    ple_keys = [k for k in weight_map if NGRAM_SHARD_MARKER in k]
    if not ple_keys:
        raise ValueError(f"No PLE ngram_embedding shards found in {idx_path}")
    ple_keys.sort(key=lambda s: int(s.split("shard_")[1].split(".")[0]))

    # Cache parsed safetensors JSON headers per file
    hdr_cache: Dict[str, Tuple[int, dict]] = {}
    metas: List[PLEShardMeta] = []
    for k in ple_keys:
        shard_idx = int(k.split("shard_")[1].split(".")[0])
        fname = weight_map[k]
        fpath = model_dir / fname
        if fname not in hdr_cache:
            with fpath.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
            hdr_cache[fname] = (8 + hdr_len, hdr)
        data_base, hdr = hdr_cache[fname]
        info = hdr[k]
        if info["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 for {k}, got {info['dtype']}")
        b, e = info["data_offsets"]
        nrows, rdim = int(info["shape"][0]), int(info["shape"][1])
        if (e - b) != nrows * rdim * 2:
            raise ValueError(f"Byte length mismatch for {k}: {e - b} vs {nrows * rdim * 2}")
        metas.append(PLEShardMeta(
            shard_idx=shard_idx,
            tensor_name=k,
            path=fpath,
            file_offset=data_base + b,
            num_rows=nrows,
            row_dim=rdim,
        ))

    expected_indices = list(range(len(metas)))
    actual_indices = [m.shard_idx for m in metas]
    if actual_indices != expected_indices:
        raise ValueError(f"Non-contiguous PLE shard indices: {actual_indices[:10]} ...")
    return metas


# ============================================================================
# Streaming Packer & Verifier
# ============================================================================

def pack_ple_q4_file(
    model_dir: Path,
    out_path: Path,
    scale_dtype: int = PLEQ4_SCALE_FP8_E4M3,
    global_scale: float = 1.0,
    block_size: int = 32,
    ulp_radius: int = 4,
    chunk_rows: int = 65536,
    device_str: str = "cuda",
    max_shards: Optional[int] = None,
) -> dict:
    t0 = time.monotonic()
    shards = discover_ple_shards(model_dir)
    if max_shards is not None:
        shards = shards[:max_shards]

    row_dim = shards[0].row_dim
    for s in shards:
        if s.row_dim != row_dim:
            raise ValueError(f"Inconsistent PLE row_dim: {s.row_dim} vs {row_dim}")
    total_rows = sum(s.num_rows for s in shards)
    num_blocks = row_dim // block_size
    bytes_per_row_codes = row_dim // 2
    scale_elem_bytes = 1 if scale_dtype == PLEQ4_SCALE_FP8_E4M3 else 2

    codes_offset = PLEQ4_ALIGN
    codes_len = total_rows * bytes_per_row_codes
    scales_offset = align_up(codes_offset + codes_len, PLEQ4_ALIGN)
    scales_len = total_rows * num_blocks * scale_elem_bytes
    file_size = scales_offset + scales_len

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    cb = torch.tensor(PLEQ4_CODEBOOK, dtype=torch.float32, device=device)
    mid = 0.5 * (cb[:-1] + cb[1:])

    dtype_name = "FP8_E4M3" if scale_dtype == PLEQ4_SCALE_FP8_E4M3 else "FP16"
    print(
        f"[PLEQ4LM1] Packing {len(shards)} shards ({total_rows:,d} x {row_dim} rows) -> {out_path}\n"
        f"  device={device}, scale_dtype={scale_dtype} ({dtype_name}), global_scale={global_scale:g}, "
        f"block_size={block_size}, ulp_radius={ulp_radius}, chunk_rows={chunk_rows}\n"
        f"  codes_offset={codes_offset}, scales_offset={scales_offset:,d}, file_size={file_size:,d} B ({file_size / (1024**3):.4f} GiB)",
        flush=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    # Buffer compact scales in RAM (640 MiB for FP8 / 1.28 GiB for FP16) so output writes are 100% sequential
    if scale_dtype == PLEQ4_SCALE_FP8_E4M3:
        all_scales = np.empty((total_rows, num_blocks), dtype=np.uint8)
    else:
        all_scales = np.empty((total_rows, num_blocks), dtype="<f2")

    total_sq_err = 0.0
    total_sq_ref = 0.0
    total_cos = 0.0
    rows_done = 0

    with tmp_path.open("w+b") as fout:
        # Write 4096-byte placeholder header region
        fout.write(b"\x00" * codes_offset)
        out_fd = fout.fileno()

        last_evict_off = 0
        for s_i, sm in enumerate(shards):
            in_fd = os.open(str(sm.path), os.O_RDONLY)
            try:
                pos = 0
                while pos < sm.num_rows:
                    n = min(chunk_rows, sm.num_rows - pos)
                    byte_off = sm.file_offset + pos * row_dim * 2
                    raw = os.pread(in_fd, n * row_dim * 2, byte_off)
                    if len(raw) != n * row_dim * 2:
                        raise IOError(f"Short read on {sm.path}: {len(raw)} vs {n * row_dim * 2}")

                    # BF16 uint16 -> torch.bfloat16 -> float32 on target device
                    u16 = np.frombuffer(raw, dtype="<u2").reshape(n, row_dim)
                    x_bf16 = torch.from_numpy(u16.copy()).view(torch.bfloat16)
                    x_f32 = x_bf16.to(device=device, dtype=torch.float32, non_blocking=False)

                    codes_np, scales_np, sq_err, sq_ref, s_cos = quantize_ple_q4_chunk(
                        x_f32, cb, mid,
                        block_size=block_size,
                        scale_dtype=scale_dtype,
                        global_scale=global_scale,
                        ulp_radius=ulp_radius,
                    )
                    fout.write(codes_np.tobytes())
                    all_scales[rows_done : rows_done + n] = scales_np

                    total_sq_err += sq_err
                    total_sq_ref += sq_ref
                    total_cos += s_cos
                    rows_done += n
                    pos += n
            finally:
                _posix_fadvise_dontneed(in_fd, sm.file_offset, sm.num_rows * row_dim * 2)
                os.close(in_fd)

            # Periodically flush and drop output page cache to keep UMA flat
            if (s_i + 1) % 8 == 0 or (s_i + 1) == len(shards):
                fout.flush()
                cur_off = fout.tell()
                if cur_off > last_evict_off:
                    _posix_fadvise_dontneed(out_fd, last_evict_off, cur_off - last_evict_off)
                    last_evict_off = cur_off
                elapsed = time.monotonic() - t0
                rel_rmse = math.sqrt(total_sq_err / max(total_sq_ref, 1e-12))
                mean_cos = total_cos / max(rows_done, 1)
                print(
                    f"  [shard {s_i + 1:3d}/{len(shards)}] rows={rows_done:,d}/{total_rows:,d} "
                    f"rel_rmse={rel_rmse*100:.3f}% cos={mean_cos:.6f} "
                    f"avail={_get_mem_avail_gib():.1f} GiB elapsed={elapsed:.1f}s",
                    flush=True,
                )

        assert rows_done == total_rows
        # Pad from codes end to scales_offset
        pad_len = scales_offset - fout.tell()
        if pad_len > 0:
            fout.write(b"\x00" * pad_len)
        assert fout.tell() == scales_offset

        # Write scales sequentially in 64 MiB slices
        scales_view = memoryview(all_scales).cast("B")
        slice_bytes = 64 * 1024 * 1024
        for off in range(0, len(scales_view), slice_bytes):
            fout.write(scales_view[off : off + slice_bytes])
        fout.flush()
        assert fout.tell() == file_size

        sample_crc32 = compute_ple_q4_sample_crc32(fout, codes_offset, codes_len, scales_offset, scales_len)
        header_bytes = pack_ple_q4_header(
            row_dim=row_dim,
            block_size=block_size,
            scale_dtype=scale_dtype,
            global_scale=global_scale,
            total_rows=total_rows,
            sample_crc32=sample_crc32,
            codebook=PLEQ4_CODEBOOK,
            flags=0,
            codes_offset=codes_offset,
        )
        fout.seek(0)
        fout.write(header_bytes)
        fout.flush()
        os.fsync(out_fd)
        _posix_fadvise_dontneed(out_fd, 0, file_size)

    del all_scales
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    os.replace(tmp_path, out_path)
    elapsed = time.monotonic() - t0
    rel_rmse = math.sqrt(total_sq_err / max(total_sq_ref, 1e-12))
    mean_cos = total_cos / max(total_rows, 1)
    hdr = parse_ple_q4_header(header_bytes)

    summary = {
        "out_path": str(out_path),
        "file_size": file_size,
        "file_size_gib": file_size / (1024.0 ** 3),
        "total_rows": total_rows,
        "row_dim": row_dim,
        "block_size": block_size,
        "scale_dtype": scale_dtype,
        "global_scale": global_scale,
        "codes_offset": codes_offset,
        "scales_offset": scales_offset,
        "sample_crc32": f"0x{hdr.sample_crc32:08X}",
        "header_crc32": f"0x{hdr.header_crc32:08X}",
        "rel_rmse": rel_rmse,
        "mean_cosine": mean_cos,
        "elapsed_s": elapsed,
    }
    print(
        f"[PLEQ4LM1] DONE in {elapsed:.1f}s: {out_path} ({file_size:,d} B = {file_size/(1024**3):.4f} GiB)\n"
        f"  rel_rmse={rel_rmse*100:.3f}%, mean_cos={mean_cos:.6f}, "
        f"sample_crc32=0x{hdr.sample_crc32:08X}, header_crc32=0x{hdr.header_crc32:08X}",
        flush=True,
    )
    return summary


def verify_ple_q4_file(path: Path, model_dir: Optional[Path] = None, sample_rows: int = 1024) -> PLEQ4Header:
    st = path.stat()
    with path.open("rb") as f:
        raw_hdr = f.read(PLEQ4_HEADER_SIZE)
        hdr = parse_ple_q4_header(raw_hdr)
        if st.st_size != hdr.file_size:
            raise ValueError(f"File size mismatch: disk={st.st_size}, header={hdr.file_size}")
        bytes_per_row_codes = hdr.row_dim // 2
        num_blocks = hdr.row_dim // hdr.block_size
        scale_elem_bytes = 1 if hdr.scale_dtype == PLEQ4_SCALE_FP8_E4M3 else 2
        codes_len = hdr.total_rows * bytes_per_row_codes
        scales_len = hdr.total_rows * num_blocks * scale_elem_bytes

        expect_scales_off = align_up(hdr.codes_offset + codes_len, PLEQ4_ALIGN)
        if hdr.scales_offset != expect_scales_off:
            raise ValueError(f"scales_offset mismatch: {hdr.scales_offset} vs {expect_scales_off}")
        expect_crc = compute_ple_q4_sample_crc32(f, hdr.codes_offset, codes_len, hdr.scales_offset, scales_len)
        if hdr.sample_crc32 != expect_crc:
            raise ValueError(f"sample_crc32 mismatch: got 0x{hdr.sample_crc32:08X}, expected 0x{expect_crc:08X}")

        if model_dir is not None:
            shards = discover_ple_shards(model_dir)
            # Spot-check first shard head and last shard tail against BF16 source
            checks = [
                ("head", shards[0], 0, 0),
                ("tail", shards[-1], max(0, shards[-1].num_rows - sample_rows), hdr.total_rows - min(sample_rows, shards[-1].num_rows)),
            ]
            for label, sm, local_start, global_start in checks:
                n = min(sample_rows, sm.num_rows - local_start)
                with sm.path.open("rb") as sf:
                    sf.seek(sm.file_offset + local_start * hdr.row_dim * 2)
                    bf16_raw = sf.read(n * hdr.row_dim * 2)
                u16 = np.frombuffer(bf16_raw, dtype="<u2").reshape(n, hdr.row_dim)
                ref = torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()

                f.seek(hdr.codes_offset + global_start * bytes_per_row_codes)
                c_raw = np.frombuffer(f.read(n * bytes_per_row_codes), dtype=np.uint8).reshape(n, bytes_per_row_codes)
                f.seek(hdr.scales_offset + global_start * num_blocks * scale_elem_bytes)
                s_dtype = np.uint8 if hdr.scale_dtype == PLEQ4_SCALE_FP8_E4M3 else np.dtype("<f2")
                s_raw = np.frombuffer(f.read(n * num_blocks * scale_elem_bytes), dtype=s_dtype).reshape(n, num_blocks)

                rec = unpack_ple_q4_chunk_cpu(
                    c_raw, s_raw,
                    codebook=hdr.codebook,
                    block_size=hdr.block_size,
                    scale_dtype=hdr.scale_dtype,
                    global_scale=hdr.global_scale,
                )
                dot = np.sum(ref * rec, axis=-1)
                nrm = np.sqrt(np.sum(ref * ref, axis=-1)) * np.sqrt(np.sum(rec * rec, axis=-1))
                cos = float(np.mean(dot / np.maximum(nrm, 1e-12)))
                rel_rmse = float(np.sqrt(np.mean((ref - rec) ** 2) / max(float(np.mean(ref ** 2)), 1e-12)))
                print(f"  [verify {label}] rows={n} rel_rmse={rel_rmse*100:.3f}% cos={cos:.6f}", flush=True)
                if cos < 0.995:
                    raise ValueError(f"PLEQ4LM1 verify failed ({label}): cos={cos:.6f} < 0.995")
    return hdr


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline 4-bit Block-32 Gaussian Lloyd-Max PLE Packer (PLEQ4LM1)")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4 safetensors directory")
    ap.add_argument("--out", type=Path, default=None, help="Output PLEQ4LM1 .bin file path")
    ap.add_argument("--scale-dtype", choices=("fp8", "fp16"), default="fp8", help="Block scale dtype: fp8 (1) or fp16 (2)")
    ap.add_argument("--global-scale", type=float, default=1.0, help="Global FP32 scale multiplier (default: 1.0)")
    ap.add_argument("--block-size", type=int, default=32, help="Elements per scale block (default: 32)")
    ap.add_argument("--ulp-radius", type=int, default=4, help="FP8 ULP discrete scale search radius (default: 4)")
    ap.add_argument("--chunk-rows", type=int, default=65536, help="Rows processed per GPU batch (default: 65536)")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device: cuda or cpu (default: cuda)")
    ap.add_argument("--max-shards", type=int, default=None, help="Optional shard limit for testing")
    ap.add_argument("--verify", type=Path, default=None, help="Verify an existing PLEQ4LM1 file and exit")
    args = ap.parse_args()

    if args.verify is not None:
        hdr = verify_ple_q4_file(args.verify, model_dir=args.model_dir)
        print(
            f"[PLEQ4LM1] VERIFIED {args.verify}: rows={hdr.total_rows:,d}x{hdr.row_dim} "
            f"scale_dtype={hdr.scale_dtype} global_scale={hdr.global_scale:g} "
            f"sample_crc32=0x{hdr.sample_crc32:08X} header_crc32=0x{hdr.header_crc32:08X}"
        )
        return 0

    if args.model_dir is None or args.out is None:
        ap.error("--model-dir and --out are required unless --verify is given")

    scale_dtype = PLEQ4_SCALE_FP8_E4M3 if args.scale_dtype == "fp8" else PLEQ4_SCALE_FP16
    pack_ple_q4_file(
        model_dir=args.model_dir,
        out_path=args.out,
        scale_dtype=scale_dtype,
        global_scale=args.global_scale,
        block_size=args.block_size,
        ulp_radius=args.ulp_radius,
        chunk_rows=args.chunk_rows,
        device_str=args.device,
        max_shards=args.max_shards,
    )
    verify_ple_q4_file(args.out, model_dir=args.model_dir if args.max_shards is None else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
