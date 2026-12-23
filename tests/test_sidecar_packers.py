#!/usr/bin/env python3
"""
Unit & Integration Tests for Sprint 28A-1 Offline Sidecar Packers:
  - tools/pack_moe_int3_gu.py ("MOEI3GU1")
  - tools/pack_ple_q4.py      ("PLEQ4LM1")

Zero hardcoded local paths. Pass real artifact paths via CLI arguments or environment
variables (SPARKLES_TEST_MODEL_DIR, SPARKLES_TEST_MOE_INT3, SPARKLES_TEST_PLE_Q4,
SPARKLES_TEST_PLE_FP8) to run the real-file accuracy & integrity gates in addition
to the deterministic synthetic unit tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pack_moe_int3_gu import (
    MOEI3_DATA_OFFSET,
    MOEI3_GROUP_SIZE,
    MOEI3_HEADER_SIZE,
    MOEI3_MAGIC,
    MOEI3_RHT_BLOCK,
    MOEI3_RHT_SEED,
    apply_rht_hessian,
    apply_rht_right,
    build_hadamard_matrix,
    compute_moei3_sample_crc32,
    deterministic_rht_signs,
    deterministic_rht_signs_np,
    expected_moei3_file_size,
    inv_rht_right,
    pack_int3_g128_words_torch,
    pack_moei3_header,
    parse_moei3_header,
    precompute_gptq_hinv_u,
    quantize_int3_g128_gptq_packed,
    read_moei3_expert_proj_cpu,
    unpack_int3_g128_cpu,
    unpack_int3_g128_lop3_sim_cpu,
    verify_moei3_file,
)
from tools.pack_ple_q4 import (
    PLEQ4_ALIGN,
    PLEQ4_CODEBOOK,
    PLEQ4_HEADER_SIZE,
    PLEQ4_MAGIC,
    PLEQ4_SCALE_FP8_E4M3,
    PLEQ4_SCALE_FP16,
    align_up,
    compute_ple_q4_sample_crc32,
    discover_ple_shards,
    pack_ple_q4_header,
    parse_ple_q4_header,
    quantize_ple_q4_chunk,
    unpack_ple_q4_chunk_cpu,
    verify_ple_q4_file,
)


def _env_path(name: str) -> Optional[Path]:
    v = os.environ.get(name, "").strip()
    return Path(v) if v else None


class TestMOEI3GU1Unit(unittest.TestCase):
    def test_header_layout_offsets_and_crc(self) -> None:
        raw = pack_moei3_header(
            num_layers=40,
            num_experts=256,
            inter_size=512,
            hidden_size=2048,
            sample_crc32=0x12345678,
            group_size=128,
            rht_block=16,
            rht_seed=0xCAFEBABE,
        )
        self.assertEqual(len(raw), 256)
        # Verify raw little-endian byte offsets explicitly per contract
        self.assertEqual(raw[0:8], b"MOEI3GU1")
        self.assertEqual(struct.unpack("<I", raw[8:12])[0], 1)
        self.assertEqual(struct.unpack("<I", raw[12:16])[0], 40)
        self.assertEqual(struct.unpack("<I", raw[16:20])[0], 256)
        self.assertEqual(struct.unpack("<I", raw[20:24])[0], 512)
        self.assertEqual(struct.unpack("<I", raw[24:28])[0], 2048)
        self.assertEqual(struct.unpack("<I", raw[28:32])[0], 128)
        self.assertEqual(struct.unpack("<I", raw[32:36])[0], 16)
        self.assertEqual(struct.unpack("<I", raw[36:40])[0], 0xCAFEBABE)
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], 0)
        self.assertEqual(struct.unpack("<I", raw[44:48])[0], 0)
        self.assertEqual(struct.unpack("<Q", raw[48:56])[0], 4096)
        expect_size = 4096 + 40 * 2 * (256 * 512 * 16) * 52
        self.assertEqual(struct.unpack("<Q", raw[56:64])[0], expect_size)
        self.assertEqual(struct.unpack("<I", raw[64:68])[0], 0x12345678)
        expect_hcrc = zlib.crc32(raw[0:68]) & 0xFFFFFFFF
        self.assertEqual(struct.unpack("<I", raw[68:72])[0], expect_hcrc)
        self.assertEqual(raw[72:256], b"\x00" * 184)

        hdr = parse_moei3_header(raw)
        self.assertEqual(hdr.file_size, expect_size)
        self.assertEqual(hdr.rht_seed, 0xCAFEBABE)
        self.assertEqual(hdr.header_crc32, expect_hcrc)

        # Flipping any byte must fail header CRC
        bad = bytearray(raw)
        bad[36] ^= 0x01
        with self.assertRaises(ValueError):
            parse_moei3_header(bytes(bad))

    def test_rht_sign_and_orthogonality(self) -> None:
        # Cross-check exact C reference formula from bench/hw/int3_lop3_bench.cu
        signs = deterministic_rht_signs_np(2048, MOEI3_RHT_SEED)
        for col in (0, 1, 15, 16, 127, 1023, 2047):
            h = ((col ^ MOEI3_RHT_SEED) * 0x27D4EB2D) & 0xFFFFFFFF
            h ^= (h >> 15)
            expect = -1.0 if (h & 1) else 1.0
            self.assertEqual(float(signs[col]), expect)

        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(16, dev)
        s_t = deterministic_rht_signs(2048, MOEI3_RHT_SEED, dev)
        torch.manual_seed(7)
        W = torch.randn(8, 2048, dtype=torch.float32)
        X = torch.randn(4, 2048, dtype=torch.float32)
        W_rot = apply_rht_right(W, H_blk, s_t)
        X_rot = apply_rht_right(X, H_blk, s_t)
        W_back = inv_rht_right(W_rot, H_blk, s_t)

        self.assertLess((W - W_back).abs().max().item(), 1e-5)
        dot_ref = X @ W.T
        dot_rot = X_rot @ W_rot.T
        self.assertLess((dot_ref - dot_rot).abs().max().item(), 1e-3)
        self.assertLess((dot_ref - dot_rot).norm().item() / dot_ref.norm().item(), 1e-5)

    def test_int3_g128_lop3_bit_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(12345)
        G = 64
        # Exhaustively test all q_c in {-4..+3}, including sideband indices 30, 31, 62, 63, 94, 95, 126, 127
        q_c_np = rng.integers(-4, 4, size=(G, 128), dtype=np.int8)
        for v in range(-4, 4):
            q_c_np[v + 4, :] = v
        sc_f16 = torch.from_numpy(rng.uniform(0.002, 0.05, size=(G,)).astype(np.float16))
        zp_f16 = torch.from_numpy(rng.uniform(-0.02, 0.02, size=(G,)).astype(np.float16))

        w0, w1, w2, sz = pack_int3_g128_words_torch(torch.from_numpy(q_c_np), sc_f16, zp_f16)
        self.assertEqual(w0.shape, (G, 4))
        self.assertEqual(w1.shape, (G, 4))
        self.assertEqual(w2.shape, (G, 4))
        self.assertEqual(sz.shape, (G,))

        # Reference FP32 values: w_hat = (q - 4) * scale + zp
        ref = q_c_np.astype(np.float32) * sc_f16.float().numpy()[:, None] + zp_f16.float().numpy()[:, None]
        dec_cpu = unpack_int3_g128_cpu(w0, w1, w2, sz)
        dec_lop3 = unpack_int3_g128_lop3_sim_cpu(w0, w1, w2, sz)

        np.testing.assert_array_equal(dec_cpu, ref)
        np.testing.assert_array_equal(dec_lop3, ref)

    def test_gptq_beats_rtn_and_roundtrips_binary_file(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(42)
        E, I, H = 2, 16, 256
        # Correlated activation covariance with outliers so GPTQ clearly beats RTN
        V = torch.randn(16, H) / math.sqrt(16.0)
        cscale = torch.ones(H)
        cscale[:8] = 6.0
        X_cal = (0.4 * torch.randn(1024, H) + 0.9 * (torch.randn(1024, 16) @ V)) * cscale
        X_ev = (0.4 * torch.randn(512, H) + 0.9 * (torch.randn(512, 16) @ V)) * cscale
        H_cal = (X_cal.T @ X_cal) / 1024.0
        H_ev = (X_ev.T @ X_ev) / 512.0

        W = torch.randn(E * I, H) * 0.04
        H_blk = build_hadamard_matrix(16, dev)
        signs = deterministic_rht_signs(H, MOEI3_RHT_SEED, dev)
        H_rot = apply_rht_hessian(H_cal, H_blk, signs)
        Hinv_U = precompute_gptq_hinv_u(H_rot, damp=0.01)
        h_diag = torch.diag(H_rot).clamp(min=1e-8)

        w0_g, w1_g, w2_g, sz_g, Q_dom_g = quantize_int3_g128_gptq_packed(
            W, H_blk, signs, Hinv_U, h_diag, group_size=128, use_gptq=True
        )
        _, _, _, _, Q_dom_r = quantize_int3_g128_gptq_packed(
            W, H_blk, signs, None, h_diag, group_size=128, use_gptq=False
        )

        # Verify packed bytes unpack bit-identically to Q_dom_g
        dec_g = unpack_int3_g128_cpu(w0_g, w1_g, w2_g, sz_g).reshape(E * I, H)
        np.testing.assert_allclose(dec_g, Q_dom_g.numpy(), atol=0.0, rtol=0.0)

        # Verify GPTQ beats RTN on held-out activation-weighted MSE
        Q_g = inv_rht_right(Q_dom_g, H_blk, signs)
        Q_r = inv_rht_right(Q_dom_r, H_blk, signs)
        mse_g = (((W - Q_g) @ H_ev) * (W - Q_g)).sum().item()
        mse_r = (((W - Q_r) @ H_ev) * (W - Q_r)).sum().item()
        self.assertLess(mse_g, mse_r * 0.90, f"Expected GPTQ ({mse_g:.4e}) << RTN ({mse_r:.4e})")

        # Write a miniature 1-layer MOEI3GU1 file and verify verify_moei3_file + read_moei3_expert_proj_cpu
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini.bin"
            payload = bytearray()
            for _proj in range(2):
                payload += w0_g.tobytes() + w1_g.tobytes() + w2_g.tobytes() + sz_g.tobytes()
            with p.open("w+b") as f:
                f.write(b"\x00" * MOEI3_DATA_OFFSET)
                f.write(payload)
                f.flush()
                scrc = compute_moei3_sample_crc32(f, MOEI3_DATA_OFFSET, len(payload))
                hdr_bytes = pack_moei3_header(
                    num_layers=1, num_experts=E, inter_size=I, hidden_size=H, sample_crc32=scrc
                )
                f.seek(0)
                f.write(hdr_bytes)
            hdr = verify_moei3_file(p)
            self.assertEqual(hdr.file_size, expected_moei3_file_size(1, E, I, H))
            w_read = read_moei3_expert_proj_cpu(p, layer=0, proj=0, expert=1, hdr=hdr)
            np.testing.assert_allclose(w_read, Q_g[I : 2 * I].numpy(), atol=1e-6, rtol=1e-5)


class TestPLEQ4LM1Unit(unittest.TestCase):
    def test_header_layout_offsets_and_crc(self) -> None:
        total_rows = 160_003_584
        for scale_dtype, expect_scale_bytes in ((PLEQ4_SCALE_FP8_E4M3, 4), (PLEQ4_SCALE_FP16, 8)):
            raw = pack_ple_q4_header(
                row_dim=128,
                block_size=32,
                scale_dtype=scale_dtype,
                global_scale=1.0,
                total_rows=total_rows,
                sample_crc32=0x89ABCDEF,
            )
            self.assertEqual(len(raw), 256)
            self.assertEqual(raw[0:8], b"PLEQ4LM1")
            self.assertEqual(struct.unpack("<I", raw[8:12])[0], 1)
            self.assertEqual(struct.unpack("<I", raw[12:16])[0], 128)
            self.assertEqual(struct.unpack("<I", raw[16:20])[0], 32)
            self.assertEqual(struct.unpack("<I", raw[20:24])[0], scale_dtype)
            self.assertEqual(struct.unpack("<I", raw[24:28])[0], 0)
            self.assertAlmostEqual(struct.unpack("<f", raw[28:32])[0], 1.0, places=6)
            self.assertEqual(struct.unpack("<Q", raw[32:40])[0], total_rows)
            cb = struct.unpack("<16f", raw[40:104])
            for i in range(15):
                self.assertLess(cb[i], cb[i + 1], "Codebook must be strictly monotonically ascending")
            self.assertEqual(struct.unpack("<Q", raw[104:112])[0], 4096)
            expect_soff = align_up(4096 + total_rows * 64, 4096)
            self.assertEqual(struct.unpack("<Q", raw[112:120])[0], expect_soff)
            self.assertEqual(struct.unpack("<Q", raw[120:128])[0], expect_soff + total_rows * expect_scale_bytes)
            self.assertEqual(struct.unpack("<I", raw[128:132])[0], 0x89ABCDEF)
            expect_hcrc = zlib.crc32(raw[0:132]) & 0xFFFFFFFF
            self.assertEqual(struct.unpack("<I", raw[132:136])[0], expect_hcrc)
            self.assertEqual(raw[136:256], b"\x00" * 120)

            hdr = parse_ple_q4_header(raw)
            self.assertEqual(hdr.scales_offset, expect_soff)

            bad = bytearray(raw)
            bad[28] ^= 0x01
            with self.assertRaises(ValueError):
                parse_ple_q4_header(bytes(bad))

    def test_nibble_and_scale_bit_exact_roundtrip(self) -> None:
        torch.manual_seed(99)
        R, D = 256, 128
        X = torch.randn(R, D, dtype=torch.float32) * 0.25
        # Make one row identically zero to verify zero-block handling
        X[0, :] = 0.0
        cb = torch.tensor(PLEQ4_CODEBOOK, dtype=torch.float32)
        mid = 0.5 * (cb[:-1] + cb[1:])

        for scale_dtype, gs in ((PLEQ4_SCALE_FP8_E4M3, 1.0), (PLEQ4_SCALE_FP8_E4M3, 0.25), (PLEQ4_SCALE_FP16, 1.0)):
            codes, scales, sq_err, sq_ref, s_cos = quantize_ple_q4_chunk(
                X, cb, mid, block_size=32, scale_dtype=scale_dtype, global_scale=gs, ulp_radius=4
            )
            self.assertEqual(codes.shape, (R, 64))
            self.assertEqual(scales.shape, (R, 4))

            rec = unpack_ple_q4_chunk_cpu(
                codes, scales, codebook=PLEQ4_CODEBOOK, block_size=32, scale_dtype=scale_dtype, global_scale=gs
            )
            # Zero row must dequantize to exact 0.0
            np.testing.assert_array_equal(rec[0], np.zeros(D, dtype=np.float32))

            # Explicit scalar bit-unpack check on row 1 (even -> low nibble, odd -> high nibble)
            cb_np = np.asarray(PLEQ4_CODEBOOK, dtype=np.float32)
            for k in range(64):
                byte = int(codes[1, k])
                n_even = byte & 0x0F
                n_odd = (byte >> 4) & 0x0F
                b_even = (2 * k) // 32
                b_odd = (2 * k + 1) // 32
                if scale_dtype == PLEQ4_SCALE_FP8_E4M3:
                    s_e = float(torch.tensor([scales[1, b_even]], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item())
                    s_o = float(torch.tensor([scales[1, b_odd]], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item())
                else:
                    s_e = float(np.float16(scales[1, b_even]).astype(np.float32))
                    s_o = float(np.float16(scales[1, b_odd]).astype(np.float32))
                self.assertAlmostEqual(float(rec[1, 2 * k]), float(cb_np[n_even]) * s_e * gs, places=6)
                self.assertAlmostEqual(float(rec[1, 2 * k + 1]), float(cb_np[n_odd]) * s_o * gs, places=6)

            # Check Gaussian cosine similarity >= 0.996 on non-zero rows
            x_nz = X[1:].numpy()
            r_nz = rec[1:]
            cos = float(np.mean(np.sum(x_nz * r_nz, axis=-1) / (
                np.linalg.norm(x_nz, axis=-1) * np.linalg.norm(r_nz, axis=-1)
            )))
            self.assertGreaterEqual(cos, 0.996, f"scale_dtype={scale_dtype} gs={gs}: cos={cos:.6f}")

            # Write miniature PLEQ4LM1 file and verify via verify_ple_q4_file
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "mini_ple.bin"
                codes_b = codes.tobytes()
                scales_b = scales.tobytes()
                scales_off = align_up(PLEQ4_ALIGN + len(codes_b), PLEQ4_ALIGN)
                with p.open("w+b") as f:
                    f.write(b"\x00" * PLEQ4_ALIGN)
                    f.write(codes_b)
                    f.write(b"\x00" * (scales_off - f.tell()))
                    f.write(scales_b)
                    f.flush()
                    scrc = compute_ple_q4_sample_crc32(f, PLEQ4_ALIGN, len(codes_b), scales_off, len(scales_b))
                    hdr_b = pack_ple_q4_header(
                        row_dim=128, block_size=32, scale_dtype=scale_dtype, global_scale=gs,
                        total_rows=R, sample_crc32=scrc,
                    )
                    f.seek(0)
                    f.write(hdr_b)
                hdr = verify_ple_q4_file(p)
                self.assertEqual(hdr.total_rows, R)
                self.assertEqual(hdr.scale_dtype, scale_dtype)


class TestRealPackedSidecars(unittest.TestCase):
    """Integration & held-out accuracy gate on real generated sidecars when paths are provided."""

    def test_real_ple_q4_sidecar(self) -> None:
        ple_path = _env_path("SPARKLES_TEST_PLE_Q4")
        model_dir = _env_path("SPARKLES_TEST_MODEL_DIR")
        if ple_path is None or model_dir is None:
            self.skipTest("Set SPARKLES_TEST_PLE_Q4 and SPARKLES_TEST_MODEL_DIR to run real PLEQ4LM1 check")

        hdr = verify_ple_q4_file(ple_path, model_dir=model_dir, sample_rows=2048)
        self.assertEqual(hdr.magic, PLEQ4_MAGIC)
        self.assertEqual(hdr.row_dim, 128)
        self.assertEqual(hdr.block_size, 32)
        self.assertEqual(hdr.total_rows, 160_003_584)
        self.assertEqual(hdr.codes_offset, 4096)
        self.assertEqual(hdr.scales_offset % 4096, 0)

        # Sample across 8 shards evenly spaced (shards 0, 16, 32, 48, 64, 80, 96, 112, 127)
        shards = discover_ple_shards(model_dir)
        row_offsets = [0]
        for s in shards:
            row_offsets.append(row_offsets[-1] + s.num_rows)
        self.assertEqual(row_offsets[-1], hdr.total_rows)

        s_dtype = np.uint8 if hdr.scale_dtype == PLEQ4_SCALE_FP8_E4M3 else np.dtype("<f2")
        s_elem = 1 if hdr.scale_dtype == PLEQ4_SCALE_FP8_E4M3 else 2
        cos_all = []
        sq_err = 0.0
        sq_ref = 0.0
        n_check = 2048

        with ple_path.open("rb") as pf:
            for si in (0, 16, 32, 48, 64, 80, 96, 112, 127):
                sm = shards[si]
                g_row = row_offsets[si] + 1000
                with sm.path.open("rb") as sf:
                    sf.seek(sm.file_offset + 1000 * 128 * 2)
                    u16 = np.frombuffer(sf.read(n_check * 128 * 2), dtype="<u2").reshape(n_check, 128)
                ref = torch.from_numpy(u16.copy()).view(torch.bfloat16).float().numpy()

                pf.seek(hdr.codes_offset + g_row * 64)
                c_raw = np.frombuffer(pf.read(n_check * 64), dtype=np.uint8).reshape(n_check, 64)
                pf.seek(hdr.scales_offset + g_row * 4 * s_elem)
                s_raw = np.frombuffer(pf.read(n_check * 4 * s_elem), dtype=s_dtype).reshape(n_check, 4)

                rec = unpack_ple_q4_chunk_cpu(
                    c_raw, s_raw, codebook=hdr.codebook, block_size=hdr.block_size,
                    scale_dtype=hdr.scale_dtype, global_scale=hdr.global_scale,
                )
                dot = np.sum(ref * rec, axis=-1)
                nrm = np.linalg.norm(ref, axis=-1) * np.linalg.norm(rec, axis=-1)
                cos_all.append(float(np.mean(dot / np.maximum(nrm, 1e-12))))
                sq_err += float(np.sum((ref - rec) ** 2))
                sq_ref += float(np.sum(ref ** 2))

        mean_cos = float(np.mean(cos_all))
        rel_rmse = math.sqrt(sq_err / max(sq_ref, 1e-12))
        print(f"[REAL PLEQ4LM1] 9-shard sample ({9*n_check} rows): mean_cos={mean_cos:.6f}, rel_rmse={rel_rmse*100:.3f}%")
        self.assertGreaterEqual(mean_cos, 0.995, f"PLE cosine {mean_cos:.6f} < 0.995")

        # Optional parity check against qwen4_ple_fp8.bin row count & row ordering
        ple_fp8_path = _env_path("SPARKLES_TEST_PLE_FP8")
        if ple_fp8_path is not None and ple_fp8_path.is_file():
            with ple_fp8_path.open("rb") as f8:
                raw8 = f8.read(72)
                fp8_total_rows = struct.unpack("<Q", raw8[32:40])[0]
                fp8_data_off = struct.unpack("<Q", raw8[40:48])[0]
                fp8_scales_off = struct.unpack("<Q", raw8[56:64])[0]
                self.assertEqual(hdr.total_rows, fp8_total_rows)
                # Spot-check row 50,000,000 matches FP8 PLE row 50,000,000 with cos >= 0.995
                test_row = 50_000_000
                f8.seek(fp8_data_off + test_row * 128)
                r8_u8 = np.frombuffer(f8.read(128), dtype=np.uint8)
                f8.seek(fp8_scales_off + test_row * 2)
                r8_sc = float(np.frombuffer(f8.read(2), dtype="<f2")[0])
                v8 = torch.from_numpy(r8_u8.copy()).view(torch.float8_e4m3fn).float().numpy() * r8_sc
            with ple_path.open("rb") as pf:
                pf.seek(hdr.codes_offset + test_row * 64)
                c1 = np.frombuffer(pf.read(64), dtype=np.uint8).reshape(1, 64)
                pf.seek(hdr.scales_offset + test_row * 4 * s_elem)
                s1 = np.frombuffer(pf.read(4 * s_elem), dtype=s_dtype).reshape(1, 4)
                v4 = unpack_ple_q4_chunk_cpu(
                    c1, s1, codebook=hdr.codebook, block_size=hdr.block_size,
                    scale_dtype=hdr.scale_dtype, global_scale=hdr.global_scale,
                )[0]
            cos_fp8 = float(np.dot(v8, v4) / (np.linalg.norm(v8) * np.linalg.norm(v4)))
            print(f"[REAL PLEQ4LM1 vs PLEFP8] row={test_row}: cos={cos_fp8:.6f}")
            self.assertGreaterEqual(cos_fp8, 0.994)

    def test_real_moe_int3_gu_sidecar(self) -> None:
        moe_path = _env_path("SPARKLES_TEST_MOE_INT3")
        model_dir = _env_path("SPARKLES_TEST_MODEL_DIR")
        if moe_path is None or model_dir is None:
            self.skipTest("Set SPARKLES_TEST_MOE_INT3 and SPARKLES_TEST_MODEL_DIR to run real MOEI3GU1 check")

        hdr = verify_moei3_file(moe_path)
        self.assertEqual(hdr.magic, MOEI3_MAGIC)
        self.assertEqual(hdr.num_layers, 40)
        self.assertEqual(hdr.num_experts, 256)
        self.assertEqual(hdr.inter_size, 512)
        self.assertEqual(hdr.hidden_size, 2048)
        self.assertEqual(hdr.group_size, 128)
        self.assertEqual(hdr.rht_block, 16)
        self.assertEqual(hdr.rht_seed, 0xCAFEBABE)
        self.assertEqual(hdr.data_offset, 4096)

        # Verify LOP3 bit-trick unpacker matches host_decode_g128 on real file bytes
        with moe_path.open("rb") as f:
            num_groups = hdr.hidden_size // hdr.group_size
            g_lp = hdr.num_experts * hdr.inter_size * num_groups
            f.seek(hdr.data_offset)
            w0_s = np.frombuffer(f.read(64 * 16), dtype="<u4").reshape(64, 4)
            f.seek(hdr.data_offset + g_lp * 16)
            w1_s = np.frombuffer(f.read(64 * 16), dtype="<u4").reshape(64, 4)
            f.seek(hdr.data_offset + g_lp * 32)
            w2_s = np.frombuffer(f.read(64 * 16), dtype="<u4").reshape(64, 4)
            f.seek(hdr.data_offset + g_lp * 48)
            sz_s = np.frombuffer(f.read(64 * 4), dtype="<u4")
        np.testing.assert_array_equal(
            unpack_int3_g128_cpu(w0_s, w1_s, w2_s, sz_s),
            unpack_int3_g128_lop3_sim_cpu(w0_s, w1_s, w2_s, sz_s),
        )

        # Held-out accuracy check on real packed file across L0, L13, L26, L39 (4 experts/layer)
        # Reuses eval_int3_moe_pilot.py NVFP4 H2 anchor (0.0061) on real activations (if H_x cache available)
        # or synthetic LayerActivationModel if H_x cache is not supplied.
        from tools.eval_int3_moe_pilot import LayerActivationModel, nvfp4_quantize_gptq

        wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        hx_cache_path = _env_path("SPARKLES_TEST_HX_CACHE")
        hx_real = None
        if hx_cache_path is not None and hx_cache_path.is_file():
            payload = torch.load(hx_cache_path, map_location="cpu", weights_only=True)
            hx_real = payload["H_x"] if isinstance(payload, dict) else payload

        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(16, dev)
        signs = deterministic_rht_signs(2048, MOEI3_RHT_SEED, dev)

        gptq_h_mses = []
        rtn_h_mses = []
        frob_errs = []
        e2e_hyb_mses = []
        e2e_nv4_mses = []

        for layer in (0, 13, 26, 39):
            gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
            dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
            exp_ids = [0, 64, 128, 255]

            # Build strict disjoint calibration (2048 tok) and held-out eval (1024 tok) activations
            if hx_real is not None:
                H_l = hx_real[layer].float()
                H_l = 0.5 * (H_l + H_l.T)
                eigvals, eigvecs = torch.linalg.eigh(H_l)
                s_ev = eigvals.clamp(min=0.0).sqrt().unsqueeze(0)
                gen_c = torch.Generator().manual_seed(111 + layer)
                gen_e = torch.Generator().manual_seed(777 + layer)
                X_cal = (torch.randn(2048, 2048, generator=gen_c) * s_ev) @ eigvecs.T
                X_ev = (torch.randn(1024, 2048, generator=gen_e) * s_ev) @ eigvecs.T
                H_cal = (X_cal.T @ X_cal) / 2048.0
                H_ev = (X_ev.T @ X_ev) / 1024.0
            else:
                am = LayerActivationModel(2048, dev, seed=20261220 + layer * 997)
                X_cal = am.sample(2048, seed=20261220 + layer * 101 + 1)
                X_ev = am.sample(1024, seed=20261220 + layer * 101 + 2)
                H_cal = (X_cal.T @ X_cal) / 2048.0
                H_ev = (X_ev.T @ X_ev) / 1024.0

            H_rot_cal = apply_rht_hessian(H_cal, H_blk, signs)
            h_rot_diag = torch.diag(H_rot_cal).clamp(min=1e-8)
            u_nv = precompute_gptq_hinv_u(H_cal, damp=0.01)

            with safe_open(model_dir / wm[gu_key], framework="pt", device="cpu") as sf_gu, \
                 safe_open(model_dir / wm[dn_key], framework="pt", device="cpu") as sf_dn:
                sl_gu = sf_gu.get_slice(gu_key)
                sl_dn = sf_dn.get_slice(dn_key)

                for e in exp_ids:
                    gu = sl_gu[e, :, :].float()
                    Wg = gu[:512, :]
                    Wu = gu[512:, :]
                    Wd = sl_dn[e, :, :].float()

                    Qg_file = torch.from_numpy(read_moei3_expert_proj_cpu(moe_path, layer, 0, e, hdr=hdr))
                    Qu_file = torch.from_numpy(read_moei3_expert_proj_cpu(moe_path, layer, 1, e, hdr=hdr))

                    # RTN comparison on same weight
                    _, _, _, _, Qg_rtn_dom = quantize_int3_g128_gptq_packed(
                        Wg, H_blk, signs, None, h_rot_diag, group_size=128, use_gptq=False
                    )
                    Qg_rtn = inv_rht_right(Qg_rtn_dom, H_blk, signs)
                    _, _, _, _, Qu_rtn_dom = quantize_int3_g128_gptq_packed(
                        Wu, H_blk, signs, None, h_rot_diag, group_size=128, use_gptq=False
                    )
                    Qu_rtn = inv_rht_right(Qu_rtn_dom, H_blk, signs)

                    for Wp, Qp, Qr in ((Wg, Qg_file, Qg_rtn), (Wu, Qu_file, Qu_rtn)):
                        frob_errs.append(float((Wp - Qp).norm().item() / max(Wp.norm().item(), 1e-12)))
                        Eg = Wp - Qp
                        Er = Wp - Qr
                        eng_h = max(float(((Wp @ H_ev) * Wp).sum().item()), 1e-12)
                        gptq_h_mses.append(max(float(((Eg @ H_ev) * Eg).sum().item()), 0.0) / eng_h)
                        rtn_h_mses.append(max(float(((Er @ H_ev) * Er).sum().item()), 0.0) / eng_h)

                    # End-to-end SwiGLU MLP proxy with strict cal->ev split:
                    # Hybrid (packed INT3 GU + NVFP4 Down) vs NVFP4 H2 (NVFP4 GU + NVFP4 Down)
                    mid_cal = torch.nn.functional.silu(X_cal @ Wg.T) * (X_cal @ Wu.T)
                    H_mid_cal = (mid_cal.T @ mid_cal) / float(X_cal.shape[0])
                    Qd_nv4 = nvfp4_quantize_gptq(Wd, H_mid_cal, damp=0.02)
                    Qg_nv4 = nvfp4_quantize_gptq(Wg, H_cal, Hinv_U=u_nv)
                    Qu_nv4 = nvfp4_quantize_gptq(Wu, H_cal, Hinv_U=u_nv)

                    mid_ev = torch.nn.functional.silu(X_ev @ Wg.T) * (X_ev @ Wu.T)
                    y_ref = mid_ev @ Wd.T
                    y_eng = max(float(y_ref.pow(2).sum().item()), 1e-12)
                    y_hyb = (torch.nn.functional.silu(X_ev @ Qg_file.T) * (X_ev @ Qu_file.T)) @ Qd_nv4.T
                    y_nv4 = (torch.nn.functional.silu(X_ev @ Qg_nv4.T) * (X_ev @ Qu_nv4.T)) @ Qd_nv4.T
                    e2e_hyb_mses.append(float((y_hyb - y_ref).pow(2).sum().item()) / y_eng)
                    e2e_nv4_mses.append(float((y_nv4 - y_ref).pow(2).sum().item()) / y_eng)

        mean_frob = float(np.mean(frob_errs))
        mean_gptq_h = float(np.mean(gptq_h_mses))
        mean_rtn_h = float(np.mean(rtn_h_mses))
        hyb_mse = float(np.mean(e2e_hyb_mses))
        nv4_mse = float(np.mean(e2e_nv4_mses))
        # Calibrated Sprint 26C NVFP4 H2 anchor: BF16->H2 = +0.0061 -> Delta-NLL vs H2 = 0.0061 * (hyb/nv4 - 1)
        ratio_vs_h2 = hyb_mse / max(nv4_mse, 1e-12)
        dnll_vs_h2 = 0.0061 * (ratio_vs_h2 - 1.0)
        print(
            f"[REAL MOEI3GU1] 4L x 4E held-out: rel_frob={mean_frob*100:.2f}%, "
            f"H-RMSE GPTQ={math.sqrt(mean_gptq_h)*100:.2f}% vs RTN={math.sqrt(mean_rtn_h)*100:.2f}% "
            f"| E2E Hybrid/NV4={ratio_vs_h2:.3f}x, proj ΔNLL_vs_H2={dnll_vs_h2:+.4f}"
        )
        self.assertLess(mean_gptq_h, mean_rtn_h, "Packed GPTQ must beat RTN on held-out H-MSE")
        self.assertLessEqual(dnll_vs_h2, 0.004, f"Projected ΔNLL vs H2 too high: {dnll_vs_h2:+.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run sidecar packer unit and integration tests")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--moe-int3", type=Path, default=None)
    ap.add_argument("--ple-q4", type=Path, default=None)
    ap.add_argument("--ple-fp8", type=Path, default=None)
    ap.add_argument("--hx-cache", type=Path, default=None)
    args, remaining = ap.parse_known_args()

    if args.model_dir is not None:
        os.environ["SPARKLES_TEST_MODEL_DIR"] = str(args.model_dir)
    if args.moe_int3 is not None:
        os.environ["SPARKLES_TEST_MOE_INT3"] = str(args.moe_int3)
    if args.ple_q4 is not None:
        os.environ["SPARKLES_TEST_PLE_Q4"] = str(args.ple_q4)
    if args.ple_fp8 is not None:
        os.environ["SPARKLES_TEST_PLE_FP8"] = str(args.ple_fp8)
    if args.hx_cache is not None:
        os.environ["SPARKLES_TEST_HX_CACHE"] = str(args.hx_cache)

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
