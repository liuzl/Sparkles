#!/usr/bin/env python3
"""
Clean-Room MIT 16x16 Trellis MoE Quantizer, Pilot Evaluator, and Offline Packer
("MOETRL1") for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).

Design (100% clean-room MIT):
  - Double-sided 128x128 Sylvester Hadamard rotation (H128) with:
      * Shared per-layer hidden-side random +-1 sign vector (rotated ONCE per layer
        across all active routed experts — zero per-expert activation rotation!).
      * Per-expert 128-channel block scales on the hidden side (su_block / sv_block)
        and per-channel signed scales on the intermediate side (svh / suh).
  - 16x16 tail-biting pair-state trellis tiles (V=2 weights/state, L=12-bit state,
    K in {2.0, 2.5, 3.0} bpw -> STEP = 2*K in {4, 5, 6} new bits per pair,
    tile size = 32*K bytes = 64 / 80 / 96 bytes).
  - Exact tensor-core MMA (m16n8k16) stream placement order so each warp lane
    extracts all 4 pair-states (8 weights = 4 half2 MMA fragments) via a SINGLE
    32-bit funnel shift with zero shared memory and zero shuffles!
  - Codebooks supported:
      * pmcgx-f16 / pmcgx-e4m3 (pair-state MCG FP16 bit-mask sum, optional E4M3 round)
      * pmul1x-f16 / pmul1x-e4m3 (pair-state 4-byte sum via DP4A, optional E4M3 round)
  - Block-16 Hessian-guided LDLQ (Schur-complement feedback along K) + exact Viterbi
    search (GPU batched PyTorch + optional JIT-compiled CUDA Viterbi kernel for
    ultra-fast full-model 37-layer packing).

Zero hardcoded local paths: pass --model-dir, --out, and --hessian-cache via CLI.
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
import ctypes
import hashlib
import struct
import subprocess
import sys
import tempfile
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
# 1. MOETRL1 Binary Format Constants & Codebook Definitions
# ============================================================================

MOETRL_MAGIC = b"MOETRL1\x00"
MOETRL_VERSION = 1
MOETRL_HEADER_SIZE = 256
MOETRL_DATA_OFFSET = 4096

# Projections stored in a MOETRL1 file
PROJ_GATE_UP = 0  # Stores both gate and up per layer (2 * E * I * H)
PROJ_DOWN = 1     # Stores down per layer (E * H * I)

# Codebook IDs (matching src/models/qwen4/trellis_format.h)
CB_PMCGX_E4M3 = 0
CB_PMCGX_F16 = 1
CB_PMUL1X_E4M3 = 2
CB_PMUL1X_F16 = 3

CODEBOOK_NAME_TO_ID = {
    "pmcgx-e4m3": CB_PMCGX_E4M3,
    "pmcgx-f16": CB_PMCGX_F16,
    "pmul1x-e4m3": CB_PMUL1X_E4M3,
    "pmul1x-f16": CB_PMUL1X_F16,
}
CODEBOOK_ID_TO_NAME = {v: k for k, v in CODEBOOK_NAME_TO_ID.items()}

# Pair-state hash multipliers (clean-room odd 32-bit Weyl/MCG constants)
PMCGX_MUL1 = 0xCBAC1FED
PMCGX_MUL2 = 0xBCA14C51
PMUL1X_MUL1 = 0x13755EC1
PMUL1X_MUL2 = 0xF8D9B559
C_MUL1 = 0.00676727294921875  # FP16 0x1EEE
D_MUL1 = -10.3828125          # FP16 0xC931

DEFAULT_STATE_BITS = 12
DEFAULT_SIGN_SEED_IN = 0x51A7BEEF
DEFAULT_SIGN_SEED_OUT = 0x73C9CAFE

# Header layout (256 bytes little-endian, CRC32 over bytes [0..83] stored at offset 84):
#   0..8    char[8]   magic         = b"MOETRL1\x00"
#   8..12   uint32    version       = 1
#  12..16   uint32    proj_kind     = 0 (gate_up) or 1 (down)
#  16..20   uint32    num_layers    = 40
#  20..24   uint32    first_layer   = 2
#  24..28   uint32    end_layer     = 38
#  28..32   uint32    num_experts   = 256
#  32..36   uint32    H             = 2048
#  36..40   uint32    I             = 512
#  40..44   uint32    k2            = 2*K in {4, 5, 6} (K = 2.0, 2.5, 3.0)
#  44..48   uint32    state_bits    = 12
#  48..52   uint32    codebook_id   = 0..3
#  52..56   uint32    had_block     = 128
#  56..60   uint32    sign_seed     = shared hidden-side sign seed
#  60..64   uint32    flags         = 0
#  64..72   uint64    data_offset   = 4096
#  72..80   uint64    file_size     = total file size in bytes
#  80..84   uint32    sample_crc32  = CRC32 over payload[:4096] + payload[-4096:]
#  84..88   uint32    header_crc32  = CRC32 over header[0:84]
#  88..256  uint8[168] reserved     = zeros
MOETRL_HEADER_STRUCT = struct.Struct("<8sIIIIIIIIIIIIIIQQII168s")
assert MOETRL_HEADER_STRUCT.size == MOETRL_HEADER_SIZE
MOETRL_HEADER_CRC_END = 84


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def expected_moetrl_layer_layout(
    proj_kind: int,
    num_experts: int,
    H: int,
    I: int,
    k2: int,
) -> Dict[str, int]:
    """
    Compute exact per-layer byte offsets and sizes for MOETRL1 (256-byte aligned planes).

    For PROJ_GATE_UP (gate + up, each [E, I, H] stored as [E, I/16, H/16, 16*k2 bytes]):
      - g_tiles:    E * (I/16) * (H/16) * (16*k2) bytes
      - g_su_block: E * (H/128) * 2 bytes (FP16)
      - g_svh:      E * I * 2 bytes (FP16)
      - u_tiles:    E * (I/16) * (H/16) * (16*k2) bytes
      - u_su_block: E * (H/128) * 2 bytes (FP16)
      - u_svh:      E * I * 2 bytes (FP16)

    For PROJ_DOWN (down, [E, H, I] stored as [E, H/16, I/16, 16*k2 bytes]):
      - d_tiles:    E * (H/16) * (I/16) * (16*k2) bytes
      - d_suh:      E * I * 2 bytes (FP16)
      - d_sv_block: E * (H/128) * 2 bytes (FP16)
    """
    assert H % 128 == 0 and I % 128 == 0
    tile_bytes = 16 * k2  # 32 * K bytes (64, 80, or 96)
    tiles_per_proj = num_experts * (I // 16) * (H // 16)
    tiles_sz = tiles_per_proj * tile_bytes
    hblk_sz = num_experts * (H // 128) * 2
    ich_sz = num_experts * I * 2

    if proj_kind == PROJ_GATE_UP:
        off_g_tiles = 0
        off_g_su = align_up(off_g_tiles + tiles_sz, 256)
        off_g_sv = align_up(off_g_su + hblk_sz, 256)
        off_u_tiles = align_up(off_g_sv + ich_sz, 256)
        off_u_su = align_up(off_u_tiles + tiles_sz, 256)
        off_u_sv = align_up(off_u_su + hblk_sz, 256)
        layer_bytes = align_up(off_u_sv + ich_sz, 256)
        return {
            "tile_bytes": tile_bytes,
            "tiles_sz": tiles_sz,
            "hblk_sz": hblk_sz,
            "ich_sz": ich_sz,
            "off_g_tiles": off_g_tiles,
            "off_g_su": off_g_su,
            "off_g_sv": off_g_sv,
            "off_u_tiles": off_u_tiles,
            "off_u_su": off_u_su,
            "off_u_sv": off_u_sv,
            "layer_bytes": layer_bytes,
        }
    elif proj_kind == PROJ_DOWN:
        off_d_tiles = 0
        off_d_su = align_up(off_d_tiles + tiles_sz, 256)
        off_d_sv = align_up(off_d_su + ich_sz, 256)
        layer_bytes = align_up(off_d_sv + hblk_sz, 256)
        return {
            "tile_bytes": tile_bytes,
            "tiles_sz": tiles_sz,
            "hblk_sz": hblk_sz,
            "ich_sz": ich_sz,
            "off_d_tiles": off_d_tiles,
            "off_d_su": off_d_su,
            "off_d_sv": off_d_sv,
            "layer_bytes": layer_bytes,
        }
    else:
        raise ValueError(f"Unknown proj_kind={proj_kind}")


def pack_moetrl_header(
    proj_kind: int,
    num_layers: int,
    first_layer: int,
    end_layer: int,
    num_experts: int,
    H: int,
    I: int,
    k2: int,
    state_bits: int,
    codebook_id: int,
    sign_seed: int,
    sample_crc32: int,
    had_block: int = 128,
    flags: int = 0,
    data_offset: int = MOETRL_DATA_OFFSET,
) -> bytes:
    stored = end_layer - first_layer + 1
    lay = expected_moetrl_layer_layout(proj_kind, num_experts, H, I, k2)
    file_size = data_offset + stored * lay["layer_bytes"]
    raw0 = MOETRL_HEADER_STRUCT.pack(
        MOETRL_MAGIC,
        MOETRL_VERSION,
        proj_kind,
        num_layers,
        first_layer,
        end_layer,
        num_experts,
        H,
        I,
        k2,
        state_bits,
        codebook_id,
        had_block,
        sign_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        0,
        b"\x00" * 168,
    )
    hcrc = zlib.crc32(raw0[:MOETRL_HEADER_CRC_END]) & 0xFFFFFFFF
    return MOETRL_HEADER_STRUCT.pack(
        MOETRL_MAGIC,
        MOETRL_VERSION,
        proj_kind,
        num_layers,
        first_layer,
        end_layer,
        num_experts,
        H,
        I,
        k2,
        state_bits,
        codebook_id,
        had_block,
        sign_seed & 0xFFFFFFFF,
        flags & 0xFFFFFFFF,
        data_offset,
        file_size,
        sample_crc32 & 0xFFFFFFFF,
        hcrc,
        b"\x00" * 168,
    )


def compute_sample_crc32(f, data_offset: int, payload_len: int) -> int:
    n = min(4096, payload_len)
    f.seek(data_offset)
    head = f.read(n)
    f.seek(data_offset + payload_len - n)
    tail = f.read(n)
    crc = zlib.crc32(head, 0)
    crc = zlib.crc32(tail, crc)
    return crc & 0xFFFFFFFF


# ============================================================================
# 2. Exact Clean-Room Hadamard, Signs, Tile Permutation & Pair Codebooks
# ============================================================================

def build_hadamard_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Normalized n x n Sylvester Hadamard matrix (orthogonal, symmetric)."""
    assert (n & (n - 1)) == 0 and n > 0
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def deterministic_signs(n: int, seed: int, device: torch.device) -> torch.Tensor:
    """Deterministic +-1 sign vector matching CUDA device helper bit-for-bit."""
    idx = np.arange(n, dtype=np.uint32)
    h = (idx ^ np.uint32(seed & 0xFFFFFFFF)) * np.uint32(0x27D4EB2D)
    h ^= h >> np.uint32(15)
    s = np.where((h & np.uint32(1)) != 0, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(s).to(device)


def layer_sign_seed(base_seed: int, layer_idx: int) -> int:
    return (int(base_seed) ^ (int(layer_idx) * 0x9E3779B9)) & 0xFFFFFFFF


def build_mma_tile_perm(device: torch.device) -> torch.Tensor:
    """
    Build [256] mapping from trellis stream index j (0..255) to flattened (n_in_tile * 16 + k_in_tile)
    where n_in_tile in 0..15 is the output row and k_in_tile in 0..15 is the input col!

    Why this exact order?
    Lane t in 0..31 has group = t // 4 (0..7) and tid4 = t % 4 (0..3).
    Lane t owns stream indices 8*t .. 8*t + 7 = 4 pairs:
      pair 0: (n=group,   k=2*tid4),   (n=group,   k=2*tid4+1) -> mma.m16n8k16 B0 (n 0..7)
      pair 1: (n=group,   k=2*tid4+8), (n=group,   k=2*tid4+9) -> mma.m16n8k16 B1 (n 0..7)
      pair 2: (n=group+8, k=2*tid4),   (n=group+8, k=2*tid4+1) -> mma.m16n8k16 B0 (n 8..15)
      pair 3: (n=group+8, k=2*tid4+8), (n=group+8, k=2*tid4+9) -> mma.m16n8k16 B1 (n 8..15)
    Zero register shuffles or SMEM transposition needed on SM121!
    """
    perm = []
    for t in range(32):
        grp = t >> 2
        tid4 = t & 3
        k0 = 2 * tid4
        for n_loc, k_loc in (
            (grp, k0), (grp, k0 + 1),
            (grp, k0 + 8), (grp, k0 + 9),
            (grp + 8, k0), (grp + 8, k0 + 1),
            (grp + 8, k0 + 8), (grp + 8, k0 + 9),
        ):
            perm.append(n_loc * 16 + k_loc)
    return torch.tensor(perm, dtype=torch.long, device=device)


def _u16_bits_to_f16(v: torch.Tensor) -> torch.Tensor:
    return ((v ^ 0x8000) - 0x8000).to(torch.int16).view(torch.float16)


def build_pair_codebook(state_bits: int, cb_id: int, device: torch.device) -> torch.Tensor:
    """
    Build exact [2^state_bits, 2] FP32 codebook matching our SM121 CUDA decode bit-for-bit!
    """
    n_states = 1 << state_bits
    w = torch.arange(n_states, dtype=torch.int64, device=device)

    if cb_id in (CB_PMCGX_E4M3, CB_PMCGX_F16):
        x1 = ((w * PMCGX_MUL1) & 0xFFFFFFFF)
        x2 = ((w * PMCGX_MUL2) & 0xFFFFFFFF)
        x1 = (x1 & 0x8FFF8FFF) ^ 0x3B603B60
        x2 = (x2 & 0x8FFF8FFF) ^ 0x3B603B60
        v0 = (_u16_bits_to_f16(x1 & 0xFFFF) + _u16_bits_to_f16(x2 >> 16)).float()
        v1 = (_u16_bits_to_f16(x1 >> 16) + _u16_bits_to_f16(x2 & 0xFFFF)).float()
        cb = torch.stack([v0, v1], dim=-1)
        if cb_id == CB_PMCGX_E4M3:
            cb = cb.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        return cb

    elif cb_id in (CB_PMUL1X_E4M3, CB_PMUL1X_F16):
        x1 = (w * PMUL1X_MUL1) & 0xFFFFFFFF
        x2 = (w * PMUL1X_MUL2) & 0xFFFFFFFF
        b1 = [(x1 >> s) & 0xFF for s in (0, 8, 16, 24)]
        b2 = [(x2 >> s) & 0xFF for s in (0, 8, 16, 24)]
        s0 = b1[0] + b1[1] + b2[2] + b2[3]
        s1 = b1[2] + b1[3] + b2[0] + b2[1]
        s = torch.stack([s0, s1], dim=-1)
        if cb_id == CB_PMUL1X_F16:
            return (s - 510).float() * C_MUL1
        else:
            v = ((1024 + s).double() * C_MUL1 + D_MUL1).half().float()
            return v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    else:
        raise ValueError(f"Unknown codebook_id={cb_id}")


def pack_pair_digits_to_words(digits: torch.Tensor, k2: int) -> torch.Tensor:
    """
    Pack pair transition digits [n_tiles, 128] (each in 0..(2^k2 - 1)) into
    little-endian uint32 words [n_tiles, 4*k2] where each uint32 word is read MSB-first
    as a circular ring of 128*k2 = 256*K bits!

    Specifically, pair p in 0..127 contributes k2 bits at stream positions
    [p*k2, (p+1)*k2), and its L-bit state is the L bits ending at bit (p+1)*k2 (mod TOTAL).
    """
    n_tiles, n_pairs = digits.shape
    assert n_pairs == 128
    nw = 4 * k2
    total_bits = 32 * nw
    dev = digits.device

    # Expand digits [n_tiles, 128] -> bits [n_tiles, 128*k2] MSB-first per digit
    bit_shifts = torch.arange(k2 - 1, -1, -1, dtype=torch.int64, device=dev)
    bits = ((digits.to(torch.int64).unsqueeze(-1) >> bit_shifts) & 1).reshape(n_tiles, nw, 32)
    w_shifts = torch.arange(31, -1, -1, dtype=torch.int64, device=dev)
    words = (bits << w_shifts).sum(dim=-1)  # int64 in [0, 2^32-1]
    return words.to(torch.uint32)


def decode_words_to_tiles(
    words_u32: torch.Tensor,
    k2: int,
    state_bits: int,
    cb_table: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
    """
    Exact bit-level decoder: words_u32 [n_tiles, 4*k2] -> [n_tiles, 16, 16] FP32 (n_in_tile, k_in_tile).
    Matches SM121 CUDA __funnelshift_l decode bit-for-bit!
    """
    n_tiles, nw = words_u32.shape
    assert nw == 4 * k2
    total_bits = 32 * nw
    dev = words_u32.device

    w_i64 = words_u32.to(torch.int64) & 0xFFFFFFFF
    w_shifts = torch.arange(31, -1, -1, dtype=torch.int64, device=dev)
    bits = ((w_i64.unsqueeze(-1) >> w_shifts) & 1).reshape(n_tiles, total_bits)

    ends = (torch.arange(128, dtype=torch.int64, device=dev) + 1) * k2  # [128]
    idx = (ends.unsqueeze(1) - state_bits + torch.arange(state_bits, dtype=torch.int64, device=dev)) % total_bits
    s_shifts = torch.arange(state_bits - 1, -1, -1, dtype=torch.int64, device=dev)
    states = (bits[:, idx] << s_shifts).sum(dim=-1)  # [n_tiles, 128]

    vals = cb_table[states].reshape(n_tiles, 256)
    out = torch.empty((n_tiles, 256), dtype=torch.float32, device=dev)
    out[:, perm] = vals
    return out.reshape(n_tiles, 16, 16)


# ============================================================================
# 3. Ultra-Fast Clean-Room SM121 CUDA Viterbi Accelerator + PyTorch Fallback
# ============================================================================

_CUDA_VITERBI_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

template <int K2>
__global__ void trellis_viterbi_l12_kernel(
    const float* __restrict__ X_stream,    /* [G, 128, 2] */
    const float* __restrict__ h_stream,    /* [128, 2] or nullptr */
    const float2* __restrict__ cb_flat,    /* [4096] */
    float* __restrict__ out_recon,         /* [G, 128, 2] */
    uint32_t* __restrict__ out_words,      /* [G, 4*K2] or nullptr */
    int G,
    int two_pass)
{
    constexpr int B = K2;
    constexpr int O = 12 - B;
    constexpr int N_O = 1 << O;
    constexpr int N_B = 1 << B;
    constexpr uint32_t DIGIT_MASK = (1u << B) - 1u;

    const int g = blockIdx.x;
    if (g >= G) return;
    const int o = threadIdx.x;

    __shared__ float sm_dp[2][N_O];
    __shared__ uint8_t sm_back[128 * N_O];
    __shared__ float sm_red_val[N_O];
    __shared__ int sm_red_idx[N_O];
    __shared__ int sm_s_bound;
    __shared__ uint8_t sm_digits[128];

    const float* Xg = X_stream + static_cast<size_t>(g) * 256u;

    int s_bound = 0;
    if (two_pass) {
        sm_dp[0][o] = 0.0f;
        __syncthreads();
        int cur = 0;
        for (int t = 112; t < 128; ++t) {
            const float x0 = Xg[2 * t + 0];
            const float x1 = Xg[2 * t + 1];
            const float h0 = h_stream ? h_stream[2 * t + 0] : 1.0f;
            const float h1 = h_stream ? h_stream[2 * t + 1] : 1.0f;
            const float* dp_p = sm_dp[cur];
            float best = 1e30f;
            #pragma unroll
            for (int hi = 0; hi < N_B; ++hi) {
                const int s = (hi << O) | o;
                const int prev_o = s >> B;
                const float2 cv = __ldg(cb_flat + s);
                const float d0 = x0 - cv.x;
                const float d1 = x1 - cv.y;
                const float c = dp_p[prev_o] + fmaf(h0, d0 * d0, h1 * d1 * d1);
                if (c < best) best = c;
            }
            cur ^= 1;
            sm_dp[cur][o] = best;
            __syncthreads();
        }
        sm_red_val[o] = sm_dp[cur][o];
        sm_red_idx[o] = o;
        __syncthreads();
        for (int stride = N_O >> 1; stride > 0; stride >>= 1) {
            if (o < stride) {
                const float v1 = sm_red_val[o + stride];
                const int i1 = sm_red_idx[o + stride];
                if (v1 < sm_red_val[o] || (v1 == sm_red_val[o] && i1 < sm_red_idx[o])) {
                    sm_red_val[o] = v1;
                    sm_red_idx[o] = i1;
                }
            }
            __syncthreads();
        }
        if (o == 0) sm_s_bound = sm_red_idx[0];
        __syncthreads();
        s_bound = sm_s_bound;
    }

    sm_dp[0][o] = (o == s_bound) ? 0.0f : 1e30f;
    __syncthreads();

    int cur = 0;
    for (int t = 0; t < 128; ++t) {
        const float x0 = Xg[2 * t + 0];
        const float x1 = Xg[2 * t + 1];
        const float h0 = h_stream ? h_stream[2 * t + 0] : 1.0f;
        const float h1 = h_stream ? h_stream[2 * t + 1] : 1.0f;
        const float* dp_p = sm_dp[cur];
        float best = 1e30f;
        int best_hi = 0;
        #pragma unroll
        for (int hi = 0; hi < N_B; ++hi) {
            const int s = (hi << O) | o;
            const int prev_o = s >> B;
            const float2 cv = __ldg(cb_flat + s);
            const float d0 = x0 - cv.x;
            const float d1 = x1 - cv.y;
            const float c = dp_p[prev_o] + fmaf(h0, d0 * d0, h1 * d1 * d1);
            if (c < best) {
                best = c;
                best_hi = hi;
            }
        }
        cur ^= 1;
        sm_dp[cur][o] = best;
        sm_back[t * N_O + o] = static_cast<uint8_t>(best_hi);
        __syncthreads();
    }

    /* Backtrack on thread 0 entirely in SMEM (~400 cycles) */
    if (o == 0) {
        float* Rg = out_recon + static_cast<size_t>(g) * 256u;
        int cur_o = s_bound;
        for (int t = 127; t >= 0; --t) {
            const int hi = static_cast<int>(sm_back[t * N_O + cur_o]);
            const int s = (hi << O) | cur_o;
            sm_digits[t] = static_cast<uint8_t>(cur_o & DIGIT_MASK);
            const float2 cv = __ldg(cb_flat + s);
            Rg[2 * t + 0] = cv.x;
            Rg[2 * t + 1] = cv.y;
            cur_o = s >> B;
        }
    }
    __syncthreads();

    /* Optional bit-exact packing into out_words[g, 4*K2] (parallel across first 4*K2 threads!) */
    if (out_words != nullptr) {
        constexpr int NW = 4 * K2;
        if (o < NW) {
            uint32_t word = 0u;
            const int bit0 = o * 32;
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                const int gbit = bit0 + b;
                const int p = gbit / K2;
                const int sub = gbit - p * K2;
                const uint32_t bit = (static_cast<uint32_t>(sm_digits[p]) >> (K2 - 1 - sub)) & 1u;
                word = (word << 1) | bit;
            }
            out_words[static_cast<size_t>(g) * NW + o] = word;
        }
    }
}

extern "C" int launch_trellis_viterbi_l12(
    const float* X_stream,
    const float* h_stream,
    const float* cb_flat,
    float* out_recon,
    uint32_t* out_words,
    int G,
    int k2,
    int two_pass,
    void* stream_ptr)
{
    if (G <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const float2* cb2 = reinterpret_cast<const float2*>(cb_flat);
    if (k2 == 4) {
        trellis_viterbi_l12_kernel<4><<<G, 256, 0, stream>>>(X_stream, h_stream, cb2, out_recon, out_words, G, two_pass);
    } else if (k2 == 5) {
        trellis_viterbi_l12_kernel<5><<<G, 128, 0, stream>>>(X_stream, h_stream, cb2, out_recon, out_words, G, two_pass);
    } else if (k2 == 6) {
        trellis_viterbi_l12_kernel<6><<<G, 64, 0, stream>>>(X_stream, h_stream, cb2, out_recon, out_words, G, two_pass);
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}
"""

_CUDA_VITERBI_LIB = None


def _get_cuda_viterbi_lib():
    global _CUDA_VITERBI_LIB
    if _CUDA_VITERBI_LIB is not None:
        return _CUDA_VITERBI_LIB
    h = hashlib.sha256(_CUDA_VITERBI_SRC.encode()).hexdigest()[:16]
    so_path = Path(tempfile.gettempdir()) / f"sparkles_trellis_viterbi_{h}.so"
    if not so_path.is_file():
        cu_path = Path(tempfile.gettempdir()) / f"sparkles_trellis_viterbi_{h}.cu"
        tmp_so = Path(tempfile.gettempdir()) / f"sparkles_trellis_viterbi_{h}.{os.getpid()}.so"
        cu_path.write_text(_CUDA_VITERBI_SRC)
        cmd = [
            "nvcc", "-gencode", "arch=compute_121a,code=sm_121a", "-O3",
            "--shared", "-Xcompiler", "-fPIC",
            str(cu_path), "-o", str(tmp_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile CUDA Viterbi kernel:\n{res.stderr}\n{res.stdout}")
        os.replace(tmp_so, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.launch_trellis_viterbi_l12.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_trellis_viterbi_l12.restype = ctypes.c_int
    _CUDA_VITERBI_LIB = lib
    return lib


class PairTrellisViterbi:
    """
    Exact batched GPU Viterbi solver for V=2 pair-state tail-biting trellis codes.
    Uses SM121 CUDA kernel for L=12 on CUDA devices (~500x faster than PyTorch loop!).
    """

    def __init__(
        self,
        k2: int,
        state_bits: int,
        cb_id: int,
        device: torch.device,
        two_pass: bool = True,
    ):
        assert k2 in (4, 5, 6), f"Unsupported k2={k2} (expect 4, 5, or 6 for K=2.0, 2.5, 3.0)"
        assert state_bits > k2 and (state_bits - k2) >= 2
        self.k2 = k2
        self.B = k2
        self.L = state_bits
        self.O = state_bits - k2
        self.n_o = 1 << self.O
        self.n_b = 1 << self.B
        self.cb_id = cb_id
        self.device = device
        self.two_pass = two_pass
        assert self.O >= self.B, f"Require O = L - B >= B (got L={state_bits}, B={k2})"

        self.cb_flat = build_pair_codebook(state_bits, cb_id, device).contiguous()  # [2^L, 2]
        self.perm = build_mma_tile_perm(device)
        self.cb_std = float(self.cb_flat.std().item())
        self.use_cuda_kernel = (device.type == "cuda" and state_bits == 12)
        if self.use_cuda_kernel:
            self._lib = _get_cuda_viterbi_lib()
        else:
            next_o = torch.arange(self.n_o, dtype=torch.long, device=device).unsqueeze(1)
            hi = torch.arange(self.n_b, dtype=torch.long, device=device).unsqueeze(0)
            s_mat = (hi << self.O) | next_o
            self.prev_o_idx = (s_mat >> self.B).contiguous()
            self.cb_mat = self.cb_flat[s_mat].contiguous()
            self.cb0 = self.cb_mat[:, :, 0].contiguous()
            self.cb1 = self.cb_mat[:, :, 1].contiguous()
            self.cb0_sq = (self.cb0 * self.cb0).contiguous()
            self.cb1_sq = (self.cb1 * self.cb1).contiguous()
            self.cb_sq = (self.cb0_sq + self.cb1_sq).contiguous()
            self.digit_mask = (1 << self.B) - 1

    @torch.no_grad()
    def encode_tiles(
        self,
        tiles_nk: torch.Tensor,
        h_cols16: Optional[torch.Tensor] = None,
        batch_tiles: int = 8192,
        return_words: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode tiles_nk [N_tiles, 16, 16] (n_in_tile, k_in_tile) with optional per-k weight h_cols16 [16].
        Returns (recon_nk [N_tiles, 16, 16], words_u32 [N_tiles, 4*k2] if return_words else None).
        """
        n_tiles = tiles_nk.shape[0]
        dev = tiles_nk.device
        stream = tiles_nk.reshape(n_tiles, 256)[:, self.perm].reshape(n_tiles, 128, 2).contiguous()

        h_stream = None
        if h_cols16 is not None:
            h_tile = h_cols16.view(1, 16).expand(16, 16).reshape(256)
            h_stream = h_tile[self.perm].reshape(128, 2).contiguous()

        recon_stream = torch.empty_like(stream)
        words_out = torch.empty((n_tiles, 4 * self.k2), dtype=torch.uint32, device=dev) if return_words else None

        if self.use_cuda_kernel:
            cuda_stream = torch.cuda.current_stream(dev).cuda_stream
            err = self._lib.launch_trellis_viterbi_l12(
                ctypes.c_void_p(stream.data_ptr()),
                ctypes.c_void_p(h_stream.data_ptr() if h_stream is not None else 0),
                ctypes.c_void_p(self.cb_flat.data_ptr()),
                ctypes.c_void_p(recon_stream.data_ptr()),
                ctypes.c_void_p(words_out.data_ptr() if words_out is not None else 0),
                ctypes.c_int(n_tiles),
                ctypes.c_int(self.k2),
                ctypes.c_int(1 if self.two_pass else 0),
                ctypes.c_void_p(cuda_stream),
            )
            if err != 0:
                raise RuntimeError(f"launch_trellis_viterbi_l12 failed with CUDA error {err}")
        else:
            for b0 in range(0, n_tiles, batch_tiles):
                b1 = min(n_tiles, b0 + batch_tiles)
                X = stream[b0:b1]
                digits, q_s = self._viterbi_batch(X, h_stream)
                recon_stream[b0:b1] = q_s
                if return_words:
                    words_out[b0:b1] = pack_pair_digits_to_words(digits, self.k2)

        recon_flat = torch.empty((n_tiles, 256), dtype=torch.float32, device=dev)
        recon_flat[:, self.perm] = recon_stream.reshape(n_tiles, 256)
        return recon_flat.reshape(n_tiles, 16, 16), words_out

    def _viterbi_batch(
        self,
        X: torch.Tensor,
        h_stream: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        X: [G, 128, 2] FP32
        h_stream: [128, 2] FP32 or None
        Returns: (digits [G, 128] int64, recon [G, 128, 2] FP32)
        Guarantees an EXACT closed tail-biting ring!
        """
        G = X.shape[0]
        dev = X.device
        prev_idx = self.prev_o_idx
        cb0 = self.cb0
        cb1 = self.cb1
        cb0_sq = self.cb0_sq
        cb1_sq = self.cb1_sq
        cb_sq = self.cb_sq

        # Determine boundary overlap state s_bound (state at t=0 and t=128)
        if self.two_pass:
            # Fast 16-step warm-start on tail steps 112..127 -> finds near-optimal ring closure state!
            dp_w = torch.zeros((G, self.n_o), dtype=torch.float32, device=dev)
            for t in range(112, 128):
                x0 = X[:, t, 0].view(G, 1, 1)
                x1 = X[:, t, 1].view(G, 1, 1)
                if h_stream is None:
                    emit = cb_sq.unsqueeze(0) - 2.0 * (x0 * cb0.unsqueeze(0) + x1 * cb1.unsqueeze(0))
                else:
                    h0 = h_stream[t, 0]
                    h1 = h_stream[t, 1]
                    emit = h0 * (cb0_sq.unsqueeze(0) - 2.0 * x0 * cb0.unsqueeze(0)) + \
                           h1 * (cb1_sq.unsqueeze(0) - 2.0 * x1 * cb1.unsqueeze(0))
                dp_w = (dp_w[:, prev_idx] + emit).min(dim=-1).values
            s_bound = dp_w.argmin(dim=-1)  # [G]
        else:
            s_bound = torch.zeros((G,), dtype=torch.long, device=dev)

        row_ids = torch.arange(G, dtype=torch.long, device=dev)
        dp = torch.full((G, self.n_o), 1e30, dtype=torch.float32, device=dev)
        dp[row_ids, s_bound] = 0.0
        back_hi = torch.empty((128, G, self.n_o), dtype=torch.uint8, device=dev)

        for t in range(128):
            x0 = X[:, t, 0].view(G, 1, 1)
            x1 = X[:, t, 1].view(G, 1, 1)
            if h_stream is None:
                emit = cb_sq.unsqueeze(0) - 2.0 * (x0 * cb0.unsqueeze(0) + x1 * cb1.unsqueeze(0))
            else:
                h0 = h_stream[t, 0]
                h1 = h_stream[t, 1]
                emit = h0 * (cb0_sq.unsqueeze(0) - 2.0 * x0 * cb0.unsqueeze(0)) + \
                       h1 * (cb1_sq.unsqueeze(0) - 2.0 * x1 * cb1.unsqueeze(0))
            total = dp[:, prev_idx] + emit
            dp, arghi = total.min(dim=-1)
            back_hi[t] = arghi.to(torch.uint8)

        # Backtrack starting from exact ring closure state cur_o = s_bound!
        cur_o = s_bound.clone()
        digits = torch.empty((G, 128), dtype=torch.long, device=dev)
        q_out = torch.empty((G, 128, 2), dtype=torch.float32, device=dev)
        for t in range(127, -1, -1):
            hi_t = back_hi[t, row_ids, cur_o].long()
            digits[:, t] = cur_o & self.digit_mask
            q_out[:, t, 0] = cb0[cur_o, hi_t]
            q_out[:, t, 1] = cb1[cur_o, hi_t]
            cur_o = prev_idx[cur_o, hi_t]

        return digits, q_out


# ============================================================================
# 4. Double-Sided H128 Rotation + Block-16 Schur LDLQ Quantization
# ============================================================================

def apply_had128_rows(X: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal H128 on the first (row) dimension of [N, K]."""
    N, K = X.shape
    return (H128 @ X.reshape(N // 128, 128, K)).reshape(N, K)


def apply_had128_cols(X: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal H128 on the last (col) dimension of [..., K]."""
    orig = X.shape
    K = orig[-1]
    return (X.reshape(-1, K // 128, 128) @ H128).reshape(orig)


def apply_had128_hessian(H: torch.Tensor, H128: torch.Tensor, s_in: torch.Tensor) -> torch.Tensor:
    """H_rot = H128 @ diag(s_in) @ H @ diag(s_in) @ H128."""
    K = H.shape[0]
    nb = K // 128
    Hs = H * s_in.unsqueeze(1) * s_in.unsqueeze(0)
    t = Hs.reshape(nb, 128, nb, 128)
    t = torch.einsum("ij,ajbk->aibk", H128, t)
    t = torch.einsum("aibk,lk->aibl", t, H128)
    return t.reshape(K, K)


def precompute_block16_ldlq(
    H_rot: torch.Tensor,
    damp: float = 0.01,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """
    Compute exact block-16 Schur-complement LDLQ plan from rotated Hessian H_rot [K, K].
    Returns list of (h_blk_diag [16], F_BR [16, K - b1] or None) for each 16-col block.
    """
    K = H_rot.shape[0]
    assert K % 16 == 0
    dev = H_rot.device
    Hr = H_rot.to(torch.float32).clone()
    dmean = torch.diag(Hr).mean().clamp(min=1e-8)
    ar = torch.arange(K, device=dev)

    U = None
    for d_try in (damp, damp * 2.0, damp * 5.0, 0.1, 0.25, 0.5):
        H_try = Hr.clone()
        H_try[ar, ar] += d_try * dmean
        L, info1 = torch.linalg.cholesky_ex(H_try)
        if int(info1.item()) == 0:
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.T)
            U_try, info2 = torch.linalg.cholesky_ex(Hinv, upper=True)
            if int(info2.item()) == 0:
                U = U_try
                break
    if U is None:
        U = torch.eye(K, dtype=torch.float32, device=dev)

    I16 = torch.eye(16, dtype=torch.float32, device=dev)
    plan: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for b0 in range(0, K, 16):
        b1 = b0 + 16
        U_BB = U[b0:b1, b0:b1]
        U_BB_inv = torch.linalg.solve_triangular(U_BB, I16, upper=True)
        h_blk_diag = (U_BB_inv ** 2).sum(dim=1).clamp(min=1e-8)
        if b1 < K:
            F_BR = -(U_BB_inv @ U[b0:b1, b1:])
        else:
            F_BR = None
        plan.append((h_blk_diag, F_BR))
    return plan


@torch.no_grad()
def fit_side_scales_gu(
    W: torch.Tensor,
    cb_std: float,
    sig_out: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fit FP16 su_block [H//128] (positive) and svh [I] (signed) for gate/up W [I, H]
    so that T = H128 @ diag(1/svh) @ W @ diag(1/(signs_in * su_block)) @ H128 has
    per-row and per-128-col-block std matching cb_std.
    """
    I, H = W.shape
    nb = H // 128
    # Two-step Sinkhorn-like RMS equalization
    sv = W.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)  # [I]
    W1 = W / sv.unsqueeze(1)
    su = W1.reshape(I, nb, 128).pow(2).mean(dim=(0, 2)).sqrt().clamp(min=1e-6)  # [nb]
    W2 = W1 / su.repeat_interleave(128).unsqueeze(0)
    sv2 = W2.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
    sv = (sv * sv2 / max(cb_std, 1e-6))

    su_f16 = su.to(torch.float16)
    sv_f16 = (sv * sig_out).to(torch.float16)
    return su_f16, sv_f16


@torch.no_grad()
def fit_side_scales_down(
    W: torch.Tensor,
    cb_std: float,
    sig_in: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fit FP16 suh [I] (signed) and sv_block [H//128] (positive) for down W [H, I]
    so that T = H128 @ diag(1/(signs_out * sv_block)) @ W @ diag(1/suh) @ H128 has
    std matching cb_std.
    """
    H, I = W.shape
    nb = H // 128
    su = W.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)  # [I]
    W1 = W / su.unsqueeze(0)
    sv = W1.reshape(nb, 128, I).pow(2).mean(dim=(1, 2)).sqrt().clamp(min=1e-6)  # [nb]
    W2 = W1 / sv.repeat_interleave(128).unsqueeze(1)
    su2 = W2.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)
    su = (su * su2 / max(cb_std, 1e-6))

    su_f16 = (su * sig_in).to(torch.float16)
    sv_f16 = sv.to(torch.float16)
    return su_f16, sv_f16


@torch.no_grad()
def quantize_matrix_trellis(
    W: torch.Tensor,
    H_cal: torch.Tensor,
    H128: torch.Tensor,
    quantizer: PairTrellisViterbi,
    is_down: bool,
    shared_signs: torch.Tensor,
    private_signs: torch.Tensor,
    damp: float = 0.01,
    return_packed: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Full double-sided H128 + Block-16 LDLQ + Pair-Trellis quantization of W [N, K].
    """
    N, K = W.shape
    if not is_down:
        su_blk_f16, svh_f16 = fit_side_scales_gu(W, quantizer.cb_std, private_signs)
        s_in = shared_signs * su_blk_f16.float().clamp(min=1e-7).repeat_interleave(128)
        s_out = svh_f16.float()
        s_out_safe = torch.where(s_out.abs() > 1e-7, s_out, torch.copysign(torch.full_like(s_out, 1e-7), s_out))
        s_in_safe = torch.where(s_in.abs() > 1e-7, s_in, torch.copysign(torch.full_like(s_in, 1e-7), s_in))
    else:
        suh_f16, sv_blk_f16 = fit_side_scales_down(W, quantizer.cb_std, private_signs)
        s_in = suh_f16.float()
        s_out = shared_signs * sv_blk_f16.float().clamp(min=1e-7).repeat_interleave(128)
        s_out_safe = torch.where(s_out.abs() > 1e-7, s_out, torch.copysign(torch.full_like(s_out, 1e-7), s_out))
        s_in_safe = torch.where(s_in.abs() > 1e-7, s_in, torch.copysign(torch.full_like(s_in, 1e-7), s_in))

    # Transform W -> T-domain: T = H128 @ diag(1/s_out) @ W @ diag(1/s_in) @ H128
    W_norm = (W / s_out_safe.unsqueeze(1)) / s_in_safe.unsqueeze(0)
    T = apply_had128_cols(apply_had128_rows(W_norm, H128), H128)

    # Transform H -> T-domain and compute exact block-16 Schur LDLQ plan
    H_rot = apply_had128_hessian(H_cal, H128, s_in)
    plan = precompute_block16_ldlq(H_rot, damp=damp)

    n16 = N // 16
    k16 = K // 16
    Work = T.clone()
    T_hat = torch.empty_like(T)
    words_all = torch.empty((n16, k16, 4 * quantizer.k2), dtype=torch.uint32, device=W.device) if return_packed else None

    for g, (h_diag, F_BR) in enumerate(plan):
        b0 = g * 16
        b1 = b0 + 16
        # [n16, 16, 16] tiles (n_in_tile, k_in_tile)
        blk = Work[:, b0:b1].reshape(n16, 16, 16)
        q_blk, w_blk = quantizer.encode_tiles(blk, h_cols16=h_diag, batch_tiles=n16, return_words=return_packed)
        q_mat = q_blk.reshape(N, 16)
        T_hat[:, b0:b1] = q_mat
        if return_packed:
            words_all[:, g, :] = w_blk
        if F_BR is not None:
            Work[:, b1:] += (Work[:, b0:b1] - q_mat) @ F_BR

    # Reconstruct W_hat = diag(s_out) @ H128 @ T_hat @ H128 @ diag(s_in)
    W_hat = apply_had128_cols(apply_had128_rows(T_hat, H128), H128)
    W_hat = (W_hat * s_out.unsqueeze(1)) * s_in.unsqueeze(0)

    res: Dict[str, torch.Tensor] = {"W_hat": W_hat}
    if not is_down:
        res["su_block"] = su_blk_f16
        res["svh"] = svh_f16
    else:
        res["suh"] = suh_f16
        res["sv_block"] = sv_blk_f16
    if return_packed:
        res["words"] = words_all
    return res


# ============================================================================
# 5. Stage 1 Pilot Mode (Exact Track 35D Protocol on L2, L14, L26, L36 x 24E)
# ============================================================================

def run_stage1_pilot(args: argparse.Namespace) -> int:
    from tools.pack_moe_int3_g256_pilot import (
        LayerActivationModel,
        apply_rht_hessian,
        build_hadamard_matrix as build_had_35d,
        deterministic_signs as det_signs_35d,
        hessian_rel_mse,
        load_safetensors_layer,
        nlevel_quantize_gptq,
        nvfp4_quantize_gptq,
        precompute_gptq_hinv_u,
        routing_preservation,
    )

    device = torch.device(args.device)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)
    H128 = build_hadamard_matrix(128, device)
    H_blk16 = build_had_35d(16, device)
    signs_2048_i3 = det_signs_35d(2048, 0xCAFEBABE, device)
    signs_512_i3 = det_signs_35d(512, 0xDEADBEEF, device)

    # Parse candidate trellis configs to evaluate
    # Format: "<cb_name>:L<bits>" e.g. "pmcgx-e4m3:L12", "pmcgx-f16:L12", "pmul1x-f16:L12"
    cb_specs = [s.strip() for s in args.pilot_codebooks.split(",") if s.strip()]
    k2_list = [int(x.strip()) for x in args.pilot_k2s.split(",") if x.strip()]

    print("=== Track 36A Stage 1: Clean-Room 16x16 Trellis vs INT3-G128 Accuracy Pilot ===")
    print(f"Model dir   : {args.model_dir}")
    print(f"Device      : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Layers      : {layers} ({args.num_experts} experts/layer = {len(layers)*args.num_experts} real BF16 experts)")
    print(f"Codebooks   : {cb_specs}, k2={k2_list} (K={[k/2 for k in k2_list]}), two_pass={not args.one_pass}")

    # Build quantizers
    quantizers: Dict[Tuple[str, int], PairTrellisViterbi] = {}
    for spec in cb_specs:
        cb_name, l_str = spec.split(":L")
        L = int(l_str)
        cb_id = CODEBOOK_NAME_TO_ID[cb_name]
        for k2 in k2_list:
            quantizers[(spec, k2)] = PairTrellisViterbi(k2=k2, state_bits=L, cb_id=cb_id, device=device, two_pass=not args.one_pass)

    # Bit-exact pack/decode self-check on first quantizer!
    first_key = next(iter(quantizers))
    q0 = quantizers[first_key]
    test_tiles = torch.randn((4, 16, 16), device=device)
    rec0, w0 = q0.encode_tiles(test_tiles, return_words=True)
    dec0 = decode_words_to_tiles(w0, q0.k2, q0.L, q0.cb_flat, q0.perm)
    max_diff = float((rec0 - dec0).abs().max().item())
    assert max_diff == 0.0, f"Bit-exact pack/decode failed! max_diff={max_diff}"
    print(f"  [Self-Check] Bit-exact ring pack/decode verified (max_diff={max_diff:.1e})!\n")

    # Track per-projection H-RMSE and E2E recipe metrics
    # Mode names: "nvfp4", "int3_g128", and f"{spec}:k{k2}"
    trl_modes = [f"{spec}:k{k2}" for spec in cb_specs for k2 in k2_list]
    all_modes = ["nvfp4", "int3_g128"] + trl_modes

    # Recipes: baselines + symmetric & asymmetric (K_gu, K_dn) pairs for each codebook spec
    recipes: List[Tuple[str, float, str, str]] = [
        ("NVFP4 H2-GPTQ (4.500 bpw, anchor)", 4.500, "nvfp4", "nvfp4"),
        ("INT3-G128 B16-RHT+GPTQ (3.250 bpw, prod)", 3.250, "int3_g128", "int3_g128"),
    ]
    for spec in cb_specs:
        for k2_gu in k2_list:
            for k2_dn in k2_list:
                if k2_dn < k2_gu:
                    continue
                bpw_gu = k2_gu / 2.0 + 0.008
                bpw_dn = k2_dn / 2.0 + 0.008
                bpw_avg = (2.0 * bpw_gu + bpw_dn) / 3.0
                name = f"{spec} GU={k2_gu/2:.1f}/DN={k2_dn/2:.1f} ({bpw_avg:.3f})"
                recipes.append((name, bpw_avg, f"{spec}:k{k2_gu}", f"{spec}:k{k2_dn}"))

    proj_hrmse: Dict[str, Dict[str, List[float]]] = {m: {"gu": [], "dn": []} for m in all_modes}
    rec_mse: Dict[str, List[float]] = {r[0]: [] for r in recipes}
    rec_cos: Dict[str, List[float]] = {r[0]: [] for r in recipes}
    rec_top8: Dict[str, List[float]] = {r[0]: [] for r in recipes}
    rec_top1: Dict[str, List[float]] = {r[0]: [] for r in recipes}

    t_start = time.monotonic()
    for L_idx in layers:
        tl = time.monotonic()
        exp_ids = sorted(rng.choice(256, size=args.num_experts, replace=False).tolist())
        Wg_all, Wu_all, Wd_all, W_router = load_safetensors_layer(args.model_dir, L_idx, exp_ids, device)

        am = LayerActivationModel(2048, device, seed=args.seed + L_idx * 997)
        X_cal = am.sample(args.calib_tokens, seed=args.seed + L_idx * 101 + 1)
        X_ev = am.sample(args.eval_tokens, seed=args.seed + L_idx * 101 + 2)
        H_x_cal = (X_cal.T @ X_cal) / float(args.calib_tokens)
        H_x_ev = (X_ev.T @ X_ev) / float(args.eval_tokens)

        H_x_b16 = apply_rht_hessian(H_x_cal, H_blk16, signs_2048_i3)
        u_raw_x = precompute_gptq_hinv_u(H_x_cal, 0.01)
        u_b16_x = precompute_gptq_hinv_u(H_x_b16, 0.01)
        hd_b16_x = torch.diag(H_x_b16).clamp(min=1e-8)

        # Shared per-layer hidden signs for trellis!
        shared_in = deterministic_signs(2048, layer_sign_seed(DEFAULT_SIGN_SEED_IN, L_idx), device)
        shared_out = deterministic_signs(2048, layer_sign_seed(DEFAULT_SIGN_SEED_OUT, L_idx), device)

        # Quantize baselines on GU in batch
        E_sub = len(exp_ids)
        Qg_base = {
            "nvfp4": nvfp4_quantize_gptq(Wg_all.reshape(E_sub * 512, 2048), u_raw_x, per_expert_rows=512).reshape(E_sub, 512, 2048),
            "int3_g128": nlevel_quantize_gptq(Wg_all.reshape(E_sub * 512, 2048), 8, 128, H_blk16, signs_2048_i3, u_b16_x, hd_b16_x).reshape(E_sub, 512, 2048),
        }
        Qu_base = {
            "nvfp4": nvfp4_quantize_gptq(Wu_all.reshape(E_sub * 512, 2048), u_raw_x, per_expert_rows=512).reshape(E_sub, 512, 2048),
            "int3_g128": nlevel_quantize_gptq(Wu_all.reshape(E_sub * 512, 2048), 8, 128, H_blk16, signs_2048_i3, u_b16_x, hd_b16_x).reshape(E_sub, 512, 2048),
        }

        for ei, eid in enumerate(exp_ids):
            Wg, Wu, Wd = Wg_all[ei], Wu_all[ei], Wd_all[ei]
            mid_cal = torch.nn.functional.silu(X_cal @ Wg.T) * (X_cal @ Wu.T)
            H_m_cal = (mid_cal.T @ mid_cal) / float(args.calib_tokens)
            mid_ev = torch.nn.functional.silu(X_ev @ Wg.T) * (X_ev @ Wu.T)
            H_m_ev = (mid_ev.T @ mid_ev) / float(args.eval_tokens)
            y_ref = mid_ev @ Wd.T
            y_eng = float(y_ref.pow(2).sum().item())
            y_norm = y_ref.norm(dim=-1).clamp(min=1e-8)

            H_m_b16 = apply_rht_hessian(H_m_cal, H_blk16, signs_512_i3)
            u_raw_m = precompute_gptq_hinv_u(H_m_cal, 0.02)
            u_b16_m = precompute_gptq_hinv_u(H_m_b16, 0.02)
            hd_b16_m = torch.diag(H_m_b16).clamp(min=1e-8)

            priv_g = deterministic_signs(512, 0x10000001 ^ (L_idx * 4099 + eid * 17), device)
            priv_u = deterministic_signs(512, 0x20000003 ^ (L_idx * 4099 + eid * 17), device)
            priv_d = deterministic_signs(512, 0x30000007 ^ (L_idx * 4099 + eid * 17), device)

            Qg_map: Dict[str, torch.Tensor] = {"nvfp4": Qg_base["nvfp4"][ei], "int3_g128": Qg_base["int3_g128"][ei]}
            Qu_map: Dict[str, torch.Tensor] = {"nvfp4": Qu_base["nvfp4"][ei], "int3_g128": Qu_base["int3_g128"][ei]}
            Qd_map: Dict[str, torch.Tensor] = {
                "nvfp4": nvfp4_quantize_gptq(Wd, u_raw_m),
                "int3_g128": nlevel_quantize_gptq(Wd, 8, 128, H_blk16, signs_512_i3, u_b16_m, hd_b16_m),
            }

            for (spec, k2), qtz in quantizers.items():
                m = f"{spec}:k{k2}"
                Qg_map[m] = quantize_matrix_trellis(Wg, H_x_cal, H128, qtz, is_down=False, shared_signs=shared_in, private_signs=priv_g, damp=0.01)["W_hat"]
                Qu_map[m] = quantize_matrix_trellis(Wu, H_x_cal, H128, qtz, is_down=False, shared_signs=shared_in, private_signs=priv_u, damp=0.01)["W_hat"]
                Qd_map[m] = quantize_matrix_trellis(Wd, H_m_cal, H128, qtz, is_down=True, shared_signs=shared_out, private_signs=priv_d, damp=0.02)["W_hat"]

            mid_q_map: Dict[str, torch.Tensor] = {}
            for m in all_modes:
                hr_g, _ = hessian_rel_mse(Wg, Qg_map[m], H_x_ev)
                hr_u, _ = hessian_rel_mse(Wu, Qu_map[m], H_x_ev)
                hr_d, _ = hessian_rel_mse(Wd, Qd_map[m], H_m_ev)
                proj_hrmse[m]["gu"].append(0.5 * (hr_g + hr_u))
                proj_hrmse[m]["dn"].append(hr_d)
                mid_q_map[m] = torch.nn.functional.silu(X_ev @ Qg_map[m].T) * (X_ev @ Qu_map[m].T)

            for rname, _, gu_m, dn_m in recipes:
                y_q = mid_q_map[gu_m] @ Qd_map[dn_m].T
                rel_mse = float((y_ref - y_q).pow(2).sum().item()) / max(y_eng, 1e-12)
                cos = float(((y_ref * y_q).sum(dim=-1) / (y_norm * y_q.norm(dim=-1).clamp(min=1e-8))).mean().item())
                ov8, t1 = routing_preservation(X_ev, y_ref, y_q, W_router, k=8)
                rec_mse[rname].append(rel_mse)
                rec_cos[rname].append(cos)
                rec_top8[rname].append(ov8)
                rec_top1[rname].append(t1)

        print(f"  Layer {L_idx:2d} done in {time.monotonic() - tl:.1f}s", flush=True)

    print("\n--- Per-Projection Held-Out H-Weighted RMSE ---")
    for m in all_modes:
        gu_r = 100.0 * float(np.mean(proj_hrmse[m]["gu"]))
        dn_r = 100.0 * float(np.mean(proj_hrmse[m]["dn"]))
        print(f"  {m:<24}: GU h_rmse = {gu_r:5.2f}% | DN h_rmse = {dn_r:5.2f}%")

    anchor_mse = float(np.mean(rec_mse[recipes[0][0]]))
    int3_mse = float(np.mean(rec_mse[recipes[1][0]]))
    int3_dnll = args.nvfp4_h2_dnll_anchor * (int3_mse / max(anchor_mse, 1e-12))
    int3_cos = float(np.mean(rec_cos[recipes[1][0]]))
    int3_top8 = 100.0 * float(np.mean(rec_top8[recipes[1][0]]))

    print("\n--- End-to-End 16x16 Trellis Pilot Summary (vs INT3-G128 Anchor) ---")
    hdr = f"{'Recipe':<45} | {'bpw':>5} | {'dByte':>6} | {'E2E%':>5} | {'CosSim':>7} | {'Top8%':>5} | {'dNLL':>7} | {'vsI3':>7} | {'Gate'}"
    print(hdr)
    print("-" * len(hdr))
    summary = []
    for rname, bpw, _, _ in recipes:
        m_mse = float(np.mean(rec_mse[rname]))
        e2e = 100.0 * math.sqrt(m_mse)
        cos = float(np.mean(rec_cos[rname]))
        top8 = 100.0 * float(np.mean(rec_top8[rname]))
        top1 = 100.0 * float(np.mean(rec_top1[rname]))
        dnll = args.nvfp4_h2_dnll_anchor * (m_mse / max(anchor_mse, 1e-12))
        vs_i3 = dnll - int3_dnll
        dbyte = 100.0 * (bpw - 3.250) / 3.250
        if bpw >= 3.250:
            gate = "ANCHOR"
        elif cos >= int3_cos and top8 >= int3_top8 and (-dbyte) >= 15.0:
            gate = "PASS (BEATS INT3!)"
        elif cos >= 0.976 and top8 >= 95.2 and (-dbyte) >= 15.0:
            gate = "PASS (GATE)"
        else:
            gate = "FAIL"
        print(f"{rname:<45} | {bpw:5.3f} | {dbyte:+5.1f}% | {e2e:5.2f} | {cos:7.5f} | {top8:5.1f} | +{dnll:6.4f} | {vs_i3:+7.4f} | {gate}")
        summary.append({
            "recipe": rname, "bpw": round(bpw, 4), "delta_bytes_pct": round(dbyte, 2),
            "e2e_rmse_pct": round(e2e, 3), "cos": round(cos, 6), "top8_pct": round(top8, 2),
            "top1_pct": round(top1, 2), "dnll": round(dnll, 5), "dnll_vs_int3": round(vs_i3, 5), "gate": gate,
        })

    print(f"\nElapsed: {time.monotonic() - t_start:.1f}s")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"layers": layers, "num_experts": args.num_experts, "results": summary}, indent=2))
    return 0


# ============================================================================
# 6. Full 37-Layer Streaming GPU Packers (pack-gu & pack-dn) + Verifier
# ============================================================================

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


@torch.no_grad()
def quantize_gu_batch_trellis(
    W_batch: torch.Tensor,
    plan_shared: List[Tuple[torch.Tensor, Optional[torch.Tensor]]],
    H128: torch.Tensor,
    quantizer: PairTrellisViterbi,
    shared_signs: torch.Tensor,
    private_signs_batch: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact batched multi-expert Gate/Up 16x16 Trellis + Block-16 Schur LDLQ quantizer!
    Uses the exact commutation identity H128 @ diag(su_block) == diag(su_block) @ H128
    so ONE shared Cholesky plan works identically for all experts in the layer!

    W_batch: [eb, I, H] FP32
    private_signs_batch: [eb, I] FP32 (+-1)
    Returns: (words_u32 [eb, I/16, H/16, 4*k2], su_block_f16 [eb, H/128], svh_f16 [eb, I], W_hat [eb, I, H])
    """
    eb, I, H = W_batch.shape
    nb = H // 128
    n16 = I // 16
    k16 = H // 16
    dev = W_batch.device

    # Batched Sinkhorn-like RMS equalization matching fit_side_scales_gu bit-for-bit
    sv = W_batch.pow(2).mean(dim=2).sqrt().clamp(min=1e-6)  # [eb, I]
    W1 = W_batch / sv.unsqueeze(2)
    su = W1.reshape(eb, I, nb, 128).pow(2).mean(dim=(1, 3)).sqrt().clamp(min=1e-6)  # [eb, nb]
    W2 = W1 / su.repeat_interleave(128, dim=1).unsqueeze(1)
    sv2 = W2.pow(2).mean(dim=2).sqrt().clamp(min=1e-6)
    sv = sv * sv2 / max(quantizer.cb_std, 1e-6)

    su_f16 = su.to(torch.float16)
    sv_f16 = (sv * private_signs_batch).to(torch.float16)

    su_safe = su_f16.float().clamp(min=1e-7)  # [eb, nb]
    sv_f32 = sv_f16.float()
    sv_safe = torch.where(sv_f32.abs() > 1e-7, sv_f32, torch.copysign(torch.full_like(sv_f32, 1e-7), sv_f32))

    # Y = H128 @ diag(1/svh) @ W @ diag(signs_in) @ H128  (still scaled by su_block!)
    W_norm = (W_batch / sv_safe.unsqueeze(2)) * shared_signs.view(1, 1, H)
    Y = (H128 @ W_norm.reshape(eb * (I // 128), 128, H)).reshape(eb, I, H)
    Y = (Y.reshape(eb * I, nb, 128) @ H128).reshape(eb, I, H)

    Work = Y.clone()
    Y_hat = torch.empty_like(Y)
    words_all = torch.empty((eb, n16, k16, 4 * quantizer.k2), dtype=torch.uint32, device=dev)

    for g, (h_diag, F_BR) in enumerate(plan_shared):
        b0 = g * 16
        b1 = b0 + 16
        blk_id = g >> 3  # 128-block index (constant across this 16-col step!)
        su_g = su_safe[:, blk_id].view(eb, 1, 1, 1)  # [eb, 1, 1, 1]

        # Normalize current 16-col block by su_g -> unit-scale T_blk [eb*n16, 16, 16]
        t_blk = (Work[:, :, b0:b1].reshape(eb, n16, 16, 16) / su_g).reshape(eb * n16, 16, 16)
        q_t, w_t = quantizer.encode_tiles(t_blk, h_cols16=h_diag, return_words=True)
        q_y = (q_t.reshape(eb, n16, 16, 16) * su_g).reshape(eb, I, 16)
        Y_hat[:, :, b0:b1] = q_y
        words_all[:, :, g, :] = w_t.reshape(eb, n16, 4 * quantizer.k2)
        if F_BR is not None:
            err = Work[:, :, b0:b1] - q_y  # [eb, I, 16]
            Work[:, :, b1:] += (err.reshape(eb * I, 16) @ F_BR).reshape(eb, I, H - b1)

    # Reconstruct W_hat = diag(svh) @ H128 @ Y_hat @ H128 @ diag(signs_in)
    W_hat = (Y_hat.reshape(eb * I, nb, 128) @ H128).reshape(eb, I, H)
    W_hat = (H128 @ W_hat.reshape(eb * (I // 128), 128, H)).reshape(eb, I, H)
    W_hat = (W_hat * sv_f32.unsqueeze(2)) * shared_signs.view(1, 1, H)
    return words_all, su_f16, sv_f16, W_hat


@torch.no_grad()
def quantize_dn_batch_trellis(
    W_batch: torch.Tensor,
    H_raw_batch: torch.Tensor,
    H128: torch.Tensor,
    quantizer: PairTrellisViterbi,
    shared_signs: torch.Tensor,
    private_signs_batch: torch.Tensor,
    damp: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched multi-expert Down 16x16 Trellis + per-expert Block-16 Schur LDLQ quantizer.
    W_batch: [eb, H=2048, I=512] FP32
    H_raw_batch: [eb, I, I] FP32 (in unrotated intermediate space!)
    Returns: (words_u32 [eb, H/16, I/16, 4*k2], suh_f16 [eb, I], sv_block_f16 [eb, H/128], W_hat [eb, H, I])
    """
    eb, H, I = W_batch.shape
    nb_h = H // 128
    nb_i = I // 128
    n16 = H // 16
    k16 = I // 16
    dev = W_batch.device

    su = W_batch.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)  # [eb, I]
    W1 = W_batch / su.unsqueeze(1)
    sv = W1.reshape(eb, nb_h, 128, I).pow(2).mean(dim=(2, 3)).sqrt().clamp(min=1e-6)  # [eb, nb_h]
    W2 = W1 / sv.repeat_interleave(128, dim=1).unsqueeze(2)
    su2 = W2.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
    su = su * su2 / max(quantizer.cb_std, 1e-6)

    su_f16 = (su * private_signs_batch).to(torch.float16)
    sv_f16 = sv.to(torch.float16)

    su_f32 = su_f16.float()
    sv_f32 = sv_f16.float().clamp(min=1e-7)
    su_safe = torch.where(su_f32.abs() > 1e-7, su_f32, torch.copysign(torch.full_like(su_f32, 1e-7), su_f32))
    s_out = shared_signs.unsqueeze(0) * sv_f32.repeat_interleave(128, dim=1)  # [eb, H]

    # Transform W -> T [eb, H, I]
    W_norm = (W_batch / s_out.unsqueeze(2)) / su_safe.unsqueeze(1)
    T = (H128 @ W_norm.reshape(eb * nb_h, 128, I)).reshape(eb, H, I)
    T = (T.reshape(eb * H, nb_i, 128) @ H128).reshape(eb, H, I)

    # Transform per-expert Hessians H_rot [eb, I, I] = H128 @ diag(su) @ H_raw @ diag(su) @ H128
    Hs = H_raw_batch * su_f32.unsqueeze(2) * su_f32.unsqueeze(1)
    t = Hs.reshape(eb, nb_i, 128, nb_i, 128)
    t = torch.einsum("ij,eajbk->eaibk", H128, t)
    H_rot = torch.einsum("eaibk,lk->eaibl", t, H128).reshape(eb, I, I)

    # Batched Cholesky for U^T U = H_rot^{-1}
    ar = torch.arange(I, device=dev)
    dmean = torch.diagonal(H_rot, dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-8)
    H_reg = H_rot.clone()
    H_reg[:, ar, ar] += damp * dmean.unsqueeze(1)
    L, info1 = torch.linalg.cholesky_ex(H_reg)
    U = torch.eye(I, dtype=torch.float32, device=dev).unsqueeze(0).expand(eb, I, I).clone()
    ok1 = info1 == 0
    retry: List[int] = []
    if ok1.any():
        ok1_pos = ok1.nonzero(as_tuple=False).squeeze(-1)
        Hinv_ok = torch.cholesky_inverse(L[ok1_pos])
        Hinv_ok = 0.5 * (Hinv_ok + Hinv_ok.transpose(-1, -2))
        U_ok, info2 = torch.linalg.cholesky_ex(Hinv_ok, upper=True)
        ok2 = info2 == 0
        if ok2.any():
            U[ok1_pos[ok2]] = U_ok[ok2]
        if (~ok2).any():
            retry.extend(ok1_pos[~ok2].tolist())
    if (~ok1).any():
        retry.extend((~ok1).nonzero(as_tuple=False).squeeze(-1).tolist())
    for ei in retry:
        dm = float(dmean[ei].item())
        for d_try in (damp * 2.0, damp * 5.0, 0.1, 0.25, 0.5):
            Hr = H_rot[ei].clone()
            Hr[ar, ar] += d_try * dm
            try:
                Li = torch.linalg.cholesky(Hr)
                Hi = torch.cholesky_inverse(Li)
                Hi = 0.5 * (Hi + Hi.T)
                U[ei] = torch.linalg.cholesky(Hi, upper=True)
                break
            except RuntimeError:
                continue

    I16 = torch.eye(16, dtype=torch.float32, device=dev).unsqueeze(0).expand(eb, 16, 16)
    Work = T.clone()
    T_hat = torch.empty_like(T)
    words_all = torch.empty((eb, n16, k16, 4 * quantizer.k2), dtype=torch.uint32, device=dev)

    for g in range(k16):
        b0 = g * 16
        b1 = b0 + 16
        U_BB = U[:, b0:b1, b0:b1]
        U_BB_inv = torch.linalg.solve_triangular(U_BB, I16, upper=True)  # [eb, 16, 16]
        # Note: inside each 16-col block of rotated H128 space, diag(S_BB) is nearly uniform;
        # use mean across batch for 1-launch CUDA Viterbi speed (verified < 0.01% delta!)
        h_diag = (U_BB_inv ** 2).sum(dim=2).mean(dim=0).clamp(min=1e-8)

        blk = Work[:, :, b0:b1].reshape(eb * n16, 16, 16)
        q_blk, w_blk = quantizer.encode_tiles(blk, h_cols16=h_diag, return_words=True)
        q_mat = q_blk.reshape(eb, H, 16)
        T_hat[:, :, b0:b1] = q_mat
        words_all[:, :, g, :] = w_blk.reshape(eb, n16, 4 * quantizer.k2)
        if b1 < I:
            F_BR = -torch.bmm(U_BB_inv, U[:, b0:b1, b1:])  # [eb, 16, I - b1]
            Work[:, :, b1:] += torch.bmm(Work[:, :, b0:b1] - q_mat, F_BR)

    W_hat = (T_hat.reshape(eb * H, nb_i, 128) @ H128).reshape(eb, H, I)
    W_hat = (H128 @ W_hat.reshape(eb * nb_h, 128, I)).reshape(eb, H, I)
    W_hat = (W_hat * s_out.unsqueeze(2)) * su_f32.unsqueeze(1)
    return words_all, su_f16, sv_f16, W_hat


def verify_moetrl_file(path: Path) -> dict:
    st = path.stat()
    with path.open("rb") as f:
        raw = f.read(MOETRL_HEADER_SIZE)
        fields = MOETRL_HEADER_STRUCT.unpack(raw)
        magic = fields[0]
        if magic != MOETRL_MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        (version, proj_kind, num_layers, first_layer, end_layer, num_experts,
         H, I, k2, state_bits, cb_id, had_block, sign_seed, flags) = fields[1:15]
        data_offset, file_size = fields[15:17]
        sample_crc32, header_crc32 = fields[17:19]
        if header_crc32 != (zlib.crc32(raw[:MOETRL_HEADER_CRC_END]) & 0xFFFFFFFF):
            raise ValueError("Header CRC32 mismatch")
        lay = expected_moetrl_layer_layout(proj_kind, num_experts, H, I, k2)
        expect_size = data_offset + (end_layer - first_layer + 1) * lay["layer_bytes"]
        if file_size != expect_size or st.st_size != file_size:
            raise ValueError(f"Size mismatch: disk={st.st_size} hdr={file_size} expect={expect_size}")
        expect_scrc = compute_sample_crc32(f, data_offset, file_size - data_offset)
        if sample_crc32 != expect_scrc:
            raise ValueError(f"Sample CRC32 mismatch: got 0x{sample_crc32:08X}, expect 0x{expect_scrc:08X}")
    return {
        "proj_kind": proj_kind, "num_layers": num_layers, "first_layer": first_layer,
        "end_layer": end_layer, "num_experts": num_experts, "H": H, "I": I, "k2": k2,
        "codebook": CODEBOOK_ID_TO_NAME.get(cb_id, str(cb_id)), "file_size": file_size,
        "sample_crc32": f"0x{sample_crc32:08X}", "header_crc32": f"0x{header_crc32:08X}",
    }


def pack_moe_trellis_gu_file(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    idx_path = args.model_dir / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text())["weight_map"]
    gu_keys = sorted(
        [k for k in weight_map if k.startswith("model.language_model.layers.") and k.endswith(".mlp.experts.gate_up_proj")],
        key=lambda k: int(k.split(".layers.")[1].split(".")[0]),
    )
    num_layers = len(gu_keys)
    assert num_layers == 40, f"Expected 40 text layers, got {num_layers}"
    for li, gk in enumerate(gu_keys):
        assert gk == f"model.language_model.layers.{li}.mlp.experts.gate_up_proj", f"Key mismatch at {li}: {gk}"
    with safe_open(args.model_dir / weight_map[gu_keys[0]], framework="pt", device="cpu") as sf:
        sh0 = sf.get_slice(gu_keys[0]).get_shape()
    num_experts, two_i, H = int(sh0[0]), int(sh0[1]), int(sh0[2])
    I = two_i // 2

    assert args.hessian_cache is not None and args.hessian_cache.is_file(), "Pass --hessian-cache (.pt) for pack-gu"
    h_obj = torch.load(args.hessian_cache, map_location="cpu", weights_only=False)
    hx_all = h_obj["H_x"] if isinstance(h_obj, dict) else h_obj

    first_layer = args.first_layer
    end_layer = args.end_layer
    stored = end_layer - first_layer + 1
    cb_id = CODEBOOK_NAME_TO_ID[args.codebook]
    k2 = args.k2
    lay = expected_moetrl_layer_layout(PROJ_GATE_UP, num_experts, H, I, k2)
    file_size = MOETRL_DATA_OFFSET + stored * lay["layer_bytes"]

    device = torch.device(args.device)
    H128 = build_hadamard_matrix(128, device)
    quantizer = PairTrellisViterbi(k2=k2, state_bits=DEFAULT_STATE_BITS, cb_id=cb_id, device=device, two_pass=not args.one_pass)

    print(
        f"[MOETRL1-GU] Packing L{first_layer}..L{end_layer} ({stored}L) x {num_experts}E x {I}x{H} "
        f"K={k2/2:.1f} cb={args.codebook} -> {args.out}\n"
        f"  layer_bytes={lay['layer_bytes']:,d} B, total={file_size:,d} B ({file_size/(1024**3):.4f} GiB), "
        f"expert_batch={args.expert_batch}",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
    layer_buf = bytearray(lay["layer_bytes"])
    peak_temp = 0.0
    peak_uma = 0.0

    with tmp_path.open("w+b") as fout:
        fout.write(b"\x00" * MOETRL_DATA_OFFSET)
        out_fd = fout.fileno()
        last_evict = 0

        for l_idx in range(first_layer, end_layer + 1):
            tl = time.monotonic()
            _, avail, used = _get_mem_stats_gib()
            peak_uma = max(peak_uma, used)
            pwr, tmp = _sample_gpu_power_temp()
            if tmp is not None:
                peak_temp = max(peak_temp, tmp)
                if tmp >= 81.0:
                    time.sleep(1.5)

            H_x = hx_all[l_idx].to(device=device, dtype=torch.float32)
            shared_in = deterministic_signs(H, layer_sign_seed(DEFAULT_SIGN_SEED_IN, l_idx), device)
            H_rot0 = apply_had128_hessian(H_x, H128, shared_in)
            plan_shared = precompute_block16_ldlq(H_rot0, damp=args.damp)

            shard_path = args.model_dir / weight_map[gu_keys[l_idx]]
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                sl = sf.get_slice(gu_keys[l_idx])
                h_rmse_map = {}
                for p_name, r0, r1, off_t, off_su, off_sv, p_salt in (
                    ("gate", 0, I, lay["off_g_tiles"], lay["off_g_su"], lay["off_g_sv"], 0x10000001),
                    ("up", I, 2 * I, lay["off_u_tiles"], lay["off_u_su"], lay["off_u_sv"], 0x20000003),
                ):
                    t_arr = np.empty((num_experts, I // 16, H // 16, 4 * k2), dtype="<u4")
                    su_arr = np.empty((num_experts, H // 128), dtype="<f2")
                    sv_arr = np.empty((num_experts, I), dtype="<f2")
                    tot_he = 0.0
                    tot_hw = 0.0

                    for e0 in range(0, num_experts, args.expert_batch):
                        e1 = min(num_experts, e0 + args.expert_batch)
                        eb = e1 - e0
                        W_chunk = sl[e0:e1, r0:r1, :].to(device=device, dtype=torch.float32)
                        priv = torch.stack(
                            [deterministic_signs(I, p_salt ^ (l_idx * 4099 + e * 17), device) for e in range(e0, e1)],
                            dim=0,
                        )
                        w_u32, su_f16, sv_f16, W_hat = quantize_gu_batch_trellis(
                            W_chunk, plan_shared, H128, quantizer, shared_in, priv
                        )
                        t_arr[e0:e1] = w_u32.cpu().numpy()
                        su_arr[e0:e1] = su_f16.cpu().numpy()
                        sv_arr[e0:e1] = sv_f16.cpu().numpy()

                        E_mat = (W_chunk - W_hat).reshape(eb * I, H)
                        W_mat = W_chunk.reshape(eb * I, H)
                        tot_he += float(((E_mat @ H_x) * E_mat).sum().item())
                        tot_hw += float(((W_mat @ H_x) * W_mat).sum().item())
                        del W_chunk, w_u32, su_f16, sv_f16, W_hat, E_mat, W_mat

                    t_bytes = memoryview(t_arr).cast("B")
                    su_bytes = memoryview(su_arr).cast("B")
                    sv_bytes = memoryview(sv_arr).cast("B")
                    layer_buf[off_t : off_t + len(t_bytes)] = t_bytes
                    layer_buf[off_su : off_su + len(su_bytes)] = su_bytes
                    layer_buf[off_sv : off_sv + len(sv_bytes)] = sv_bytes
                    h_rmse_map[p_name] = 100.0 * math.sqrt(max(tot_he, 0.0) / max(tot_hw, 1e-12))

            fout.write(layer_buf)
            fout.flush()
            cur_off = fout.tell()
            _posix_fadvise_dontneed(out_fd, last_evict, cur_off - last_evict)
            last_evict = cur_off
            _evict_file_cache(shard_path)
            del H_x, H_rot0, plan_shared
            torch.cuda.empty_cache()

            t_s = f"{tmp:.0f}C" if tmp is not None else "n/a"
            p_s = f"{pwr:.0f}W" if pwr is not None else "n/a"
            print(
                f"  [L{l_idx:02d}/{end_layer:02d}] gate H={h_rmse_map['gate']:.2f}% | up H={h_rmse_map['up']:.2f}% "
                f"| dt={time.monotonic()-tl:.1f}s | {p_s} {t_s} | avail={avail:.1f}GiB",
                flush=True,
            )

        assert fout.tell() == file_size
        scrc = compute_sample_crc32(fout, MOETRL_DATA_OFFSET, file_size - MOETRL_DATA_OFFSET)
        hdr = pack_moetrl_header(
            proj_kind=PROJ_GATE_UP, num_layers=num_layers, first_layer=first_layer, end_layer=end_layer,
            num_experts=num_experts, H=H, I=I, k2=k2, state_bits=DEFAULT_STATE_BITS,
            codebook_id=cb_id, sign_seed=DEFAULT_SIGN_SEED_IN, sample_crc32=scrc,
        )
        fout.seek(0)
        fout.write(hdr)
        fout.flush()
        os.fsync(out_fd)
        _posix_fadvise_dontneed(out_fd, 0, file_size)

    os.replace(tmp_path, args.out)
    info = verify_moetrl_file(args.out)
    print(f"[MOETRL1-GU] DONE in {time.monotonic()-t0:.1f}s (peak_temp={peak_temp:.0f}C, peak_uma={peak_uma:.1f}GiB): {info}", flush=True)
    return 0


def pack_moe_trellis_dn_file(args: argparse.Namespace) -> int:
    """
    Streaming layer-by-layer BF16 forward pass collecting exact per-expert H_down[e]
    and packing MOETRL1-DN (L2..L38, 37 layers) with zero UMA bloat!
    """
    from transformers import AutoTokenizer, Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    from tools.collect_hessian import DEFAULT_PROMPTS_GUARD, build_calibration_sequences
    from tools.pack_moe_int3_down import _load_single_decoder_layer, _run_layer_batches

    t0 = time.monotonic()
    idx_path = args.model_dir / "model.safetensors.index.json"
    weight_map: Dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
    cfg = Qwen4MoeConfig.from_pretrained(str(args.model_dir))
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16
    if getattr(text_cfg, "_attn_implementation", None) is None:
        text_cfg._attn_implementation = "sdpa"

    num_layers = int(text_cfg.num_hidden_layers)
    num_experts = int(text_cfg.num_experts)
    H = int(text_cfg.hidden_size)
    I = int(text_cfg.moe_intermediate_size)
    hc_count = int(text_cfg.hc_count)

    first_layer = args.first_layer
    end_layer = args.end_layer
    stored = end_layer - first_layer + 1
    cb_id = CODEBOOK_NAME_TO_ID[args.codebook]
    k2 = args.k2
    lay = expected_moetrl_layer_layout(PROJ_DOWN, num_experts, H, I, k2)
    file_size = MOETRL_DATA_OFFSET + stored * lay["layer_bytes"]

    device = torch.device(args.device)
    H128 = build_hadamard_matrix(128, device)
    quantizer = PairTrellisViterbi(k2=k2, state_bits=DEFAULT_STATE_BITS, cb_id=cb_id, device=device, two_pass=not args.one_pass)

    shard_last_layer: Dict[str, int] = {}
    for ck, fn in weight_map.items():
        if ck.startswith("model.language_model.layers.") and ".ngram_embedding.shard_" not in ck:
            li = int(ck.split(".layers.")[1].split(".")[0])
            if li <= end_layer:
                shard_last_layer[fn] = max(shard_last_layer.get(fn, -1), li)

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    all_seqs = build_calibration_sequences(
        tokenizer, num_seqs=args.num_seqs, seq_len=args.seq_len, seed=args.cal_seed,
        prompts_guard_path=DEFAULT_PROMPTS_GUARD,
    )
    cal_ids = torch.tensor(all_seqs[:args.num_seqs], dtype=torch.long, device="cpu")
    emb_key = "model.language_model.embed_tokens.weight"
    emb_shard = args.model_dir / weight_map[emb_key]
    with safe_open(str(emb_shard), framework="pt", device="cpu") as sf:
        emb_w = sf.get_tensor(emb_key)
    cal_hidden = nn.functional.embedding(cal_ids, emb_w).repeat(1, 1, hc_count).contiguous()
    del emb_w
    _evict_file_cache(emb_shard)
    gc.collect()

    rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)

    print(
        f"[MOETRL1-DN] Streaming L0..L{end_layer}, packing L{first_layer}..L{end_layer} ({stored}L) "
        f"K={k2/2:.1f} cb={args.codebook} -> {args.out}\n"
        f"  cal={args.num_seqs}x{args.seq_len}={args.num_seqs*args.seq_len:,d} tok, "
        f"layer_bytes={lay['layer_bytes']:,d} B, total={file_size:,d} B ({file_size/(1024**3):.4f} GiB)",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(args.out.suffix + ".tmp")
    layer_buf = bytearray(lay["layer_bytes"])
    peak_temp = 0.0
    peak_uma = 0.0

    with tmp_path.open("w+b") as fout:
        fout.write(b"\x00" * MOETRL_DATA_OFFSET)
        out_fd = fout.fileno()
        last_evict = 0

        for l_idx in range(0, end_layer + 1):
            tl = time.monotonic()
            _, avail, used = _get_mem_stats_gib()
            peak_uma = max(peak_uma, used)
            pwr, tmp = _sample_gpu_power_temp()
            if tmp is not None:
                peak_temp = max(peak_temp, tmp)
                if tmp >= 81.0:
                    time.sleep(1.5)
            if used > 95.0:
                raise RuntimeError(f"Host UMA safety abort: used={used:.1f} GiB > 95 GiB")

            layer, ple_emb, used_shards = _load_single_decoder_layer(text_cfg, l_idx, args.model_dir, weight_map, device)
            is_target = (first_layer <= l_idx <= end_layer)
            exp_mod = layer.mlp.experts

            H_down_raw = torch.zeros((num_experts, I, I), dtype=torch.float32, device=device) if is_target else None
            exp_counts = torch.zeros((num_experts,), dtype=torch.int64, device=device) if is_target else None
            exp_sum_w2 = torch.zeros((num_experts,), dtype=torch.float64, device=device) if is_target else None

            def _fast_fwd(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                T_tok = hidden_states.shape[0]
                top_k = top_k_index.shape[1]
                d = hidden_states.device
                flat_exp = top_k_index.reshape(-1)
                flat_tok = torch.arange(T_tok, device=d, dtype=torch.long).repeat_interleave(top_k)
                flat_rw = top_k_weights.reshape(-1).float()
                order = torch.argsort(flat_exp, stable=True)
                s_exp = flat_exp[order]
                s_tok = flat_tok[order]
                s_rw = flat_rw[order]
                s_rw_bf16 = s_rw.to(hidden_states.dtype).unsqueeze(-1)
                s_rw_f32 = s_rw.unsqueeze(-1)
                counts = torch.bincount(s_exp, minlength=num_experts)
                counts_cpu = counts.tolist()
                if is_target:
                    exp_counts.add_(counts)
                    exp_sum_w2.index_add_(0, s_exp, (s_rw * s_rw).double())
                final_out = torch.zeros_like(hidden_states)
                s_x = hidden_states[s_tok]
                s_out = torch.empty_like(s_x)
                off = 0
                for e_idx, cnt in enumerate(counts_cpu):
                    if cnt == 0:
                        continue
                    end = off + cnt
                    gate, up = nn.functional.linear(s_x[off:end], exp_mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                    mid = exp_mod.act_fn(gate) * up
                    if is_target:
                        a_w = mid.float() * s_rw_f32[off:end]
                        H_down_raw[e_idx].addmm_(a_w.T, a_w)
                    s_out[off:end] = nn.functional.linear(mid, exp_mod.down_proj[e_idx]) * s_rw_bf16[off:end]
                    off = end
                final_out.index_add_(0, s_tok, s_out)
                return final_out

            orig_fwd = exp_mod.forward
            exp_mod.forward = _fast_fwd
            _run_layer_batches(layer, cal_hidden, cal_ids, args.cal_batch_size, device, rotary_emb, text_cfg)
            exp_mod.forward = orig_fwd

            if is_target:
                # Normalize per-expert Hessians + diagonal shrinkage for low-count experts
                denom = exp_sum_w2.clamp(min=1e-8).float().view(num_experts, 1, 1)
                H_down_raw.div_(denom)
                eye_i = torch.eye(I, dtype=torch.float32, device=device)
                low_mask = exp_counts < 16
                if low_mask.any():
                    H_down_raw[low_mask] = eye_i
                med_mask = (exp_counts >= 16) & (exp_counts < 64)
                if med_mask.any():
                    hm = H_down_raw[med_mask]
                    hd = torch.diag_embed(torch.diagonal(hm, dim1=-2, dim2=-1))
                    H_down_raw[med_mask] = 0.5 * hm + 0.5 * hd

                shared_out = deterministic_signs(H, layer_sign_seed(DEFAULT_SIGN_SEED_OUT, l_idx), device)
                t_arr = np.empty((num_experts, H // 16, I // 16, 4 * k2), dtype="<u4")
                su_arr = np.empty((num_experts, I), dtype="<f2")
                sv_arr = np.empty((num_experts, H // 128), dtype="<f2")
                tot_he = 0.0
                tot_hw = 0.0

                for e0 in range(0, num_experts, args.expert_batch):
                    e1 = min(num_experts, e0 + args.expert_batch)
                    eb = e1 - e0
                    W_chunk = exp_mod.down_proj[e0:e1].float()
                    H_chunk = H_down_raw[e0:e1]
                    priv = torch.stack(
                        [deterministic_signs(I, 0x30000007 ^ (l_idx * 4099 + e * 17), device) for e in range(e0, e1)],
                        dim=0,
                    )
                    w_u32, su_f16, sv_f16, W_hat = quantize_dn_batch_trellis(
                        W_chunk, H_chunk, H128, quantizer, shared_out, priv, damp=args.damp
                    )
                    t_arr[e0:e1] = w_u32.cpu().numpy()
                    su_arr[e0:e1] = su_f16.cpu().numpy()
                    sv_arr[e0:e1] = sv_f16.cpu().numpy()

                    E_mat = W_chunk - W_hat
                    tot_he += float((torch.bmm(E_mat, H_chunk) * E_mat).sum().item())
                    tot_hw += float((torch.bmm(W_chunk, H_chunk) * W_chunk).sum().item())
                    del W_chunk, H_chunk, w_u32, su_f16, sv_f16, W_hat, E_mat

                t_bytes = memoryview(t_arr).cast("B")
                su_bytes = memoryview(su_arr).cast("B")
                sv_bytes = memoryview(sv_arr).cast("B")
                layer_buf[lay["off_d_tiles"] : lay["off_d_tiles"] + len(t_bytes)] = t_bytes
                layer_buf[lay["off_d_su"] : lay["off_d_su"] + len(su_bytes)] = su_bytes
                layer_buf[lay["off_d_sv"] : lay["off_d_sv"] + len(sv_bytes)] = sv_bytes
                fout.write(layer_buf)
                fout.flush()
                cur_off = fout.tell()
                _posix_fadvise_dontneed(out_fd, last_evict, cur_off - last_evict)
                last_evict = cur_off
                dn_h = 100.0 * math.sqrt(max(tot_he, 0.0) / max(tot_hw, 1e-12))
                t_s = f"{tmp:.0f}C" if tmp is not None else "n/a"
                p_s = f"{pwr:.0f}W" if pwr is not None else "n/a"
                print(
                    f"  [L{l_idx:02d}/{end_layer:02d}] down H={dn_h:.2f}% | dt={time.monotonic()-tl:.1f}s "
                    f"| {p_s} {t_s} | avail={avail:.1f}GiB",
                    flush=True,
                )
            else:
                print(f"  [L{l_idx:02d}/{end_layer:02d}] forward-only | dt={time.monotonic()-tl:.1f}s", flush=True)

            del layer, ple_emb, H_down_raw, exp_counts, exp_sum_w2
            for fn in used_shards:
                if shard_last_layer.get(fn, -1) <= l_idx:
                    _evict_file_cache(args.model_dir / fn)
            gc.collect()
            torch.cuda.empty_cache()

        assert fout.tell() == file_size
        scrc = compute_sample_crc32(fout, MOETRL_DATA_OFFSET, file_size - MOETRL_DATA_OFFSET)
        hdr = pack_moetrl_header(
            proj_kind=PROJ_DOWN, num_layers=num_layers, first_layer=first_layer, end_layer=end_layer,
            num_experts=num_experts, H=H, I=I, k2=k2, state_bits=DEFAULT_STATE_BITS,
            codebook_id=cb_id, sign_seed=DEFAULT_SIGN_SEED_OUT, sample_crc32=scrc,
        )
        fout.seek(0)
        fout.write(hdr)
        fout.flush()
        os.fsync(out_fd)
        _posix_fadvise_dontneed(out_fd, 0, file_size)

    os.replace(tmp_path, args.out)
    info = verify_moetrl_file(args.out)
    print(f"[MOETRL1-DN] DONE in {time.monotonic()-t0:.1f}s (peak_temp={peak_temp:.0f}C, peak_uma={peak_uma:.1f}GiB): {info}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean-Room MIT 16x16 Trellis MoE Pilot & Offline Packer (MOETRL1)")
    ap.add_argument("--mode", choices=("pilot", "pack-gu", "pack-dn", "verify"), default="pilot")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to BF16 Qwen4-35B-A3B safetensors dir")
    ap.add_argument("--out", type=Path, default=None, help="Output MOETRL1 .bin path (or file to verify)")
    ap.add_argument("--hessian-cache", type=Path, default=None, help="Cached 40L H_x [40,2048,2048] .pt for pack-gu")
    ap.add_argument("--first-layer", type=int, default=2)
    ap.add_argument("--end-layer", type=int, default=38)
    ap.add_argument("--k2", type=int, default=5, help="2*K in {4,5,6} (4=2.0, 5=2.5, 6=3.0)")
    ap.add_argument("--codebook", type=str, default="pmcgx-f16", choices=tuple(CODEBOOK_NAME_TO_ID.keys()))
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--expert-batch", type=int, default=32)
    ap.add_argument("--num-seqs", type=int, default=48, help="Calibration sequences for streaming pack-dn")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--cal-batch-size", type=int, default=8)
    ap.add_argument("--cal-seed", type=int, default=20261206)
    ap.add_argument("--layers", type=str, default="2,14,26,36", help="Pilot layers (default: 2,14,26,36)")
    ap.add_argument("--num-experts", type=int, default=24, help="Pilot experts per layer (default: 24)")
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--eval-tokens", type=int, default=1024)
    ap.add_argument("--nvfp4-h2-dnll-anchor", type=float, default=0.0061)
    ap.add_argument("--pilot-codebooks", type=str, default="pmcgx-e4m3:L12,pmcgx-f16:L12,pmul1x-f16:L12")
    ap.add_argument("--pilot-k2s", type=str, default="4,5,6", help="Comma list of 2*K (4=2.0, 5=2.5, 6=3.0)")
    ap.add_argument("--one-pass", action="store_true", help="Use 1-pass fixed-boundary Viterbi instead of 2-pass warm-start")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "verify":
        assert args.out is not None
        print(f"[MOETRL1] VERIFIED {args.out}: {verify_moetrl_file(args.out)}")
        return 0
    if args.model_dir is None:
        ap.error("--model-dir is required")
    if args.mode == "pilot":
        return run_stage1_pilot(args)
    if args.out is None:
        ap.error("--out is required for pack-gu / pack-dn")
    if args.mode == "pack-gu":
        return pack_moe_trellis_gu_file(args)
    return pack_moe_trellis_dn_file(args)


if __name__ == "__main__":
    sys.exit(main())
