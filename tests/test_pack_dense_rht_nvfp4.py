#!/usr/bin/env python3
"""
Unit & Integration Tests for Sprint 32A-1 B16-RHT (WHT-16) H2-GPTQ Dense NVFP4 Packer:
  - tools/pack_dense_rht_nvfp4.py ("DENSEW4R1")

Zero hardcoded local paths. Pass real artifact paths via CLI arguments or environment
variables (SPARKLES_TEST_MODEL_DIR, SPARKLES_TEST_DENSE_RHT_NVFP4, and optionally
SPARKLES_TEST_DENSE_EVAL_CACHE) to run the real-file integrity & held-out accuracy
gates in addition to the deterministic synthetic unit tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib
from typing import Dict, Optional

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pack_dense_rht_nvfp4 import (
    DENSE_RHT_FLAG_ROTATED,
    DENSE_RHT_GDN_OUT,
    DENSE_RHT_GDN_QKV,
    DENSE_RHT_GDN_Z,
    DENSE_RHT_HC_ATTN_DOWN,
    DENSE_RHT_HC_ATTN_UP,
    DENSE_RHT_HC_MLP_DOWN,
    DENSE_RHT_HC_MLP_UP,
    DENSE_RHT_QSA_O,
    DENSE_RHT_QSA_Q,
    DENSE_RHT_SH_DOWN,
    DENSE_RHT_SH_GATE,
    DENSE_RHT_SH_UP,
    DENSEW4R_DATA_ALIGN,
    DENSEW4R_DIR_OFFSET,
    DENSEW4R_ENTRY_SIZE,
    DENSEW4R_HEADER_SIZE,
    DENSEW4R_MAGIC,
    DENSEW4R_PAYLOAD_ALIGN,
    DENSEW4R_RHT_BLOCK,
    DENSEW4R_RHT_SEED,
    DENSEW4R_VERSION,
    E2M1_MAG_LUT_NP,
    E2M1_NIB_LUT_NP,
    PROJ_KIND_NAMES,
    PROJ_KIND_SPECS,
    UE4M3_LUT_NP,
    DenseRhtEntry,
    align_up,
    apply_rht_right,
    build_hadamard_matrix,
    compute_sample_crc32,
    deterministic_rht_signs,
    deterministic_rht_signs_np,
    float_to_ue4m3_code_torch,
    inv_rht_right,
    pack_dense_rht_header_and_dir,
    pack_nvfp4_nibbles_torch,
    parse_dense_rht_header_and_dir,
    quant_e2m1_torch,
    quantize_activations_1term_nvfp4,
    quantize_dense_nvfp4_rht_gptq,
    quantize_dense_nvfp4_rtn,
    read_dense_rht_entry_cpu,
    unpack_nvfp4_cpu,
    verify_dense_rht_file,
)


def _env_path(name: str) -> Optional[Path]:
    v = os.environ.get(name, "").strip()
    return Path(v) if v else None


def _eval_h_rmse_and_cos(
    X: torch.Tensor,
    W_ref: torch.Tensor,
    X_q: torch.Tensor,
    W_q: torch.Tensor,
) -> tuple[float, float]:
    y_ref = torch.nn.functional.linear(X, W_ref)
    y_q = torch.nn.functional.linear(X_q, W_q)
    ref_eng = max(float(y_ref.pow(2).sum().item()), 1e-12)
    err2 = float((y_ref - y_q).pow(2).sum().item())
    q_eng = max(float(y_q.pow(2).sum().item()), 1e-12)
    dot = float((y_ref * y_q).sum().item())
    return math.sqrt(err2 / ref_eng), dot / math.sqrt(ref_eng * q_eng)


class TestDENSEW4R1Unit(unittest.TestCase):
    def test_header_and_directory_byte_layout_and_crc(self) -> None:
        e0 = DenseRhtEntry(
            layer_id=2,
            proj_kind=DENSE_RHT_GDN_QKV,
            N=8192,
            K=2048,
            flags=DENSE_RHT_FLAG_ROTATED,
            global_scale=0.000125,
            data_rel_offset=0,
            scale_rel_offset=align_up(8192 * 1024, 256),
            data_bytes=8192 * 1024,
            scale_bytes=8192 * 128,
            reserved=0,
        )
        e1 = DenseRhtEntry(
            layer_id=3,
            proj_kind=DENSE_RHT_QSA_Q,
            N=8192,
            K=2048,
            flags=DENSE_RHT_FLAG_ROTATED,
            global_scale=0.00025,
            data_rel_offset=align_up(e0.scale_rel_offset + e0.scale_bytes, 256),
            scale_rel_offset=align_up(e0.scale_rel_offset + e0.scale_bytes + 8192 * 1024, 256),
            data_bytes=8192 * 1024,
            scale_bytes=8192 * 128,
            reserved=0,
        )
        entries = [e0, e1]
        data_offset = align_up(DENSEW4R_DIR_OFFSET + len(entries) * DENSEW4R_ENTRY_SIZE, DENSEW4R_DATA_ALIGN)
        self.assertEqual(data_offset, 4096)
        payload_len = align_up(e1.scale_rel_offset + e1.scale_bytes, DENSEW4R_PAYLOAD_ALIGN)
        file_size = data_offset + payload_len

        hdr_raw, dir_raw = pack_dense_rht_header_and_dir(
            num_layers=40,
            entries=entries,
            file_size=file_size,
            sample_crc32=0xA1B2C3D4,
        )
        self.assertEqual(len(hdr_raw), 256)
        self.assertEqual(len(dir_raw), 2 * 64)

        # Verify every single header byte offset per Sprint 32A-1/32A-2 binary contract
        self.assertEqual(hdr_raw[0:8], b"DENSEW4R")
        self.assertEqual(struct.unpack("<I", hdr_raw[8:12])[0], 1)
        self.assertEqual(struct.unpack("<I", hdr_raw[12:16])[0], 40)
        self.assertEqual(struct.unpack("<I", hdr_raw[16:20])[0], 2)
        self.assertEqual(struct.unpack("<I", hdr_raw[20:24])[0], 16)
        self.assertEqual(struct.unpack("<I", hdr_raw[24:28])[0], 0xCAFEBABE)
        self.assertEqual(struct.unpack("<I", hdr_raw[28:32])[0], 0)
        self.assertEqual(struct.unpack("<Q", hdr_raw[32:40])[0], 256)
        self.assertEqual(struct.unpack("<Q", hdr_raw[40:48])[0], 4096)
        self.assertEqual(struct.unpack("<Q", hdr_raw[48:56])[0], file_size)
        self.assertEqual(struct.unpack("<I", hdr_raw[56:60])[0], 0xA1B2C3D4)
        expect_hcrc = zlib.crc32(dir_raw, zlib.crc32(hdr_raw[0:60], 0)) & 0xFFFFFFFF
        self.assertEqual(struct.unpack("<I", hdr_raw[60:64])[0], expect_hcrc)
        self.assertEqual(hdr_raw[64:256], b"\x00" * 192)

        # Verify every single DenseRhtEntry byte offset
        rec0 = dir_raw[0:64]
        self.assertEqual(struct.unpack("<I", rec0[0:4])[0], 2)
        self.assertEqual(struct.unpack("<I", rec0[4:8])[0], DENSE_RHT_GDN_QKV)
        self.assertEqual(struct.unpack("<I", rec0[8:12])[0], 8192)
        self.assertEqual(struct.unpack("<I", rec0[12:16])[0], 2048)
        self.assertEqual(struct.unpack("<I", rec0[16:20])[0], 1)
        self.assertAlmostEqual(struct.unpack("<f", rec0[20:24])[0], 0.000125, places=8)
        self.assertEqual(struct.unpack("<Q", rec0[24:32])[0], e0.data_rel_offset)
        self.assertEqual(struct.unpack("<Q", rec0[32:40])[0], e0.scale_rel_offset)
        self.assertEqual(struct.unpack("<Q", rec0[40:48])[0], 8192 * 1024)
        self.assertEqual(struct.unpack("<Q", rec0[48:56])[0], 8192 * 128)
        self.assertEqual(struct.unpack("<Q", rec0[56:64])[0], 0)

        hdr, parsed = parse_dense_rht_header_and_dir(hdr_raw, dir_raw)
        self.assertEqual(hdr.magic, DENSEW4R_MAGIC)
        self.assertEqual(hdr.num_entries, 2)
        self.assertEqual(hdr.header_crc32, expect_hcrc)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[1].proj_kind, DENSE_RHT_QSA_Q)

        # Flipping any header byte or directory byte must fail header_crc32
        bad_h = bytearray(hdr_raw)
        bad_h[24] ^= 0x01
        with self.assertRaises(ValueError):
            parse_dense_rht_header_and_dir(bytes(bad_h), dir_raw)

        bad_d = bytearray(dir_raw)
        bad_d[20] ^= 0x01
        with self.assertRaises(ValueError):
            parse_dense_rht_header_and_dir(hdr_raw, bytes(bad_d))

        # Non-zero reserved byte must fail
        bad_res = bytearray(hdr_raw)
        bad_res[200] = 1
        with self.assertRaises(ValueError):
            parse_dense_rht_header_and_dir(bytes(bad_res), dir_raw)

    def test_nvfp4_e2m1_ue4m3_bit_exact_roundtrip(self) -> None:
        # 1. UE4M3 LUT must match torch.float8_e4m3fn bit-for-bit across all 0..126
        u = torch.arange(127, dtype=torch.uint8)
        f_torch = u.view(torch.float8_e4m3fn).float().numpy()
        np.testing.assert_array_equal(UE4M3_LUT_NP[:127], f_torch)
        self.assertEqual(float(UE4M3_LUT_NP[126]), 448.0)
        self.assertEqual(float(UE4M3_LUT_NP[1]), 1.0 / 512.0)

        # Never emits 0x7F NaN even on overflow
        c_hi = float_to_ue4m3_code_torch(torch.tensor([0.0, 1e-9, 448.0, 9999.0]), allow_zero=True)
        self.assertEqual(c_hi.tolist(), [0, 1, 126, 126])

        # 2. E2M1 tie-to-even midpoints & canonical zero (0x00, never 0x08)
        test_vals = torch.tensor(
            [0.0, -0.0, -0.1, 0.25, -0.25, 0.251, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.01, -9.0],
            dtype=torch.float32,
        )
        expect_vals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -6.0]
        nibs, qv = quant_e2m1_torch(test_vals)
        np.testing.assert_array_equal(qv.numpy(), np.array(expect_vals, dtype=np.float32))
        self.assertFalse(bool((nibs == 8).any().item()), "Negative zero nibble 0x08 must be canonicalized to 0x00")
        np.testing.assert_array_equal(E2M1_NIB_LUT_NP[nibs.numpy()], qv.numpy())

        # 3. Full Q4GB10_DTYPE_NVFP4 nibble + row-major UE4M3 pack/unpack 0.0 max diff
        rng = np.random.default_rng(20261221)
        N, K = 64, 256
        nibs_np = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
        nibs_np[nibs_np == 8] = 0
        sf_np = rng.integers(1, 127, size=(N, K // 16), dtype=np.uint8)
        sf_np[0, 0] = 0
        nibs_np[0, :16] = 0
        g_scale = np.float32(0.0003125)

        q_bytes = pack_nvfp4_nibbles_torch(torch.from_numpy(nibs_np))
        # Explicit even=lo, odd=hi check
        for r in (0, 1, 63):
            for j in (0, 7, 127):
                self.assertEqual(q_bytes[r, j] & 0x0F, nibs_np[r, 2 * j])
                self.assertEqual((q_bytes[r, j] >> 4) & 0x0F, nibs_np[r, 2 * j + 1])

        dec = unpack_nvfp4_cpu(q_bytes, sf_np, float(g_scale))
        ref = (
            E2M1_NIB_LUT_NP[nibs_np.astype(np.int64)].reshape(N, K // 16, 16)
            * (UE4M3_LUT_NP[sf_np.astype(np.int64)] * g_scale)[:, :, None]
        ).reshape(N, K)
        self.assertEqual(float(np.max(np.abs(dec - ref))), 0.0)

    def test_rht_sign_formula_and_orthogonality(self) -> None:
        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(DENSEW4R_RHT_BLOCK, dev)
        for K in (256, 512, 2048):
            signs_np = deterministic_rht_signs_np(K, DENSEW4R_RHT_SEED)
            for col in (0, 1, 15, 16, K // 2, K - 1):
                h = ((col ^ DENSEW4R_RHT_SEED) * 0x27D4EB2D) & 0xFFFFFFFF
                h ^= (h >> 15)
                self.assertEqual(float(signs_np[col]), -1.0 if (h & 1) else 1.0)
            s_t = deterministic_rht_signs(K, DENSEW4R_RHT_SEED, dev)
            torch.manual_seed(42 + K)
            W = torch.randn(16, K)
            X = torch.randn(12, K)
            W_rot = apply_rht_right(W, H_blk, s_t)
            X_rot = apply_rht_right(X, H_blk, s_t)
            W_back = inv_rht_right(W_rot, H_blk, s_t)
            self.assertLess((W - W_back).abs().max().item(), 1e-5)
            y_ref = X @ W.T
            y_rot = X_rot @ W_rot.T
            self.assertLess((y_ref - y_rot).norm().item() / y_ref.norm().item(), 1e-5)

    def test_rht_gptq_beats_unrot_rtn_w4a16_and_w4a4_and_file_roundtrip(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(3201)
        N, K = 64, 256
        H_blk = build_hadamard_matrix(16, dev)
        signs = deterministic_rht_signs(K, DENSEW4R_RHT_SEED, dev)
        ue4m3_lut = torch.from_numpy(UE4M3_LUT_NP)
        mag_lut = torch.from_numpy(E2M1_MAG_LUT_NP)

        # Heavy-outlier correlated activations (high kurtosis, mimicking Qwen4 GDN/HC channels)
        V = torch.randn(16, K) / math.sqrt(16.0)
        cscale = torch.ones(K)
        cscale[0:128:16] = 14.0  # One massive outlier channel per 16-block
        X_cal = (0.3 * torch.randn(2048, K) + 0.9 * (torch.randn(2048, 16) @ V)) * cscale
        X_ev = (0.3 * torch.randn(512, K) + 0.9 * (torch.randn(512, 16) @ V)) * cscale

        W = torch.randn(N, K) * 0.04

        X_cal_rot = apply_rht_right(X_cal, H_blk, signs)
        H_rot = (X_cal_rot.T @ X_cal_rot) / float(X_cal.shape[0])

        qb_rht, sfb_rht, g_rht, Q_dom_rht, c_esc = quantize_dense_nvfp4_rht_gptq(
            W, H_blk, signs, H_rot, X_cal.shape[0], ue4m3_lut, mag_lut,
            use_rht=True, use_gptq=True, block_actorder=True, damp=0.01, diag_shrink=0.05,
        )
        self.assertEqual(c_esc, 0)
        # Bit-exact unpack check
        dec_dom = unpack_nvfp4_cpu(qb_rht, sfb_rht, g_rht)
        self.assertEqual(float(np.max(np.abs(dec_dom - Q_dom_rht.numpy()))), 0.0)

        _, _, _, Q_unrot_rtn = quantize_dense_nvfp4_rtn(W, ue4m3_lut, mag_lut, mse_search=False)

        X_ev_rot = apply_rht_right(X_ev, H_blk, signs)
        X_ev_q4 = quantize_activations_1term_nvfp4(X_ev, ue4m3_lut, mag_lut)
        X_ev_rot_q4 = quantize_activations_1term_nvfp4(X_ev_rot, ue4m3_lut, mag_lut)

        rmse_rtn_16, cos_rtn_16 = _eval_h_rmse_and_cos(X_ev, W, X_ev, Q_unrot_rtn)
        rmse_rht_16, cos_rht_16 = _eval_h_rmse_and_cos(X_ev, W, X_ev_rot, Q_dom_rht)
        rmse_rtn_4, cos_rtn_4 = _eval_h_rmse_and_cos(X_ev, W, X_ev_q4, Q_unrot_rtn)
        rmse_rht_4, cos_rht_4 = _eval_h_rmse_and_cos(X_ev, W, X_ev_rot_q4, Q_dom_rht)

        self.assertLess(rmse_rht_16, rmse_rtn_16 * 0.65, f"W4A16 RHT+GPTQ {rmse_rht_16:.4f} not << RTN {rmse_rtn_16:.4f}")
        self.assertLess(rmse_rht_4, rmse_rtn_4 * 0.90, f"W4A4 RHT+GPTQ {rmse_rht_4:.4f} not < 0.90*RTN {rmse_rtn_4:.4f}")
        self.assertGreater(cos_rht_16, cos_rtn_16)
        self.assertGreater(cos_rht_4, cos_rtn_4)

        # Miniature DENSEW4R1 file write, verify, and read roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini_dense_rht.bin"
            d_rel = 0
            s_rel = align_up(qb_rht.nbytes, DENSEW4R_PAYLOAD_ALIGN)
            payload_len = align_up(s_rel + sfb_rht.nbytes, DENSEW4R_PAYLOAD_ALIGN)
            ent = DenseRhtEntry(
                layer_id=2,
                proj_kind=DENSE_RHT_GDN_QKV,
                N=N,
                K=K,
                flags=DENSE_RHT_FLAG_ROTATED,
                global_scale=g_rht,
                data_rel_offset=d_rel,
                scale_rel_offset=s_rel,
                data_bytes=qb_rht.nbytes,
                scale_bytes=sfb_rht.nbytes,
            )
            data_offset = align_up(DENSEW4R_DIR_OFFSET + DENSEW4R_ENTRY_SIZE, DENSEW4R_DATA_ALIGN)
            file_size = data_offset + payload_len
            with p.open("w+b") as f:
                f.truncate(file_size)
                f.seek(data_offset + d_rel)
                f.write(qb_rht.tobytes())
                f.seek(data_offset + s_rel)
                f.write(sfb_rht.tobytes())
                f.flush()
                scrc = compute_sample_crc32(f, data_offset, payload_len)
                hdr_b, dir_b = pack_dense_rht_header_and_dir(
                    num_layers=40,
                    entries=[ent],
                    file_size=file_size,
                    sample_crc32=scrc,
                )
                f.seek(0)
                f.write(hdr_b)
                f.seek(DENSEW4R_DIR_OFFSET)
                f.write(dir_b)

            hdr, ents = verify_dense_rht_file(p)
            self.assertEqual(hdr.num_entries, 1)
            w_rot_read = read_dense_rht_entry_cpu(p, 2, DENSE_RHT_GDN_QKV, hdr, ents, return_rotated=True)
            np.testing.assert_array_equal(w_rot_read, Q_dom_rht.numpy())
            w_unrot_read = read_dense_rht_entry_cpu(p, 2, DENSE_RHT_GDN_QKV, hdr, ents, return_rotated=False)
            np.testing.assert_allclose(w_unrot_read, inv_rht_right(Q_dom_rht, H_blk, signs).numpy(), atol=1e-6)


class TestRealDENSEW4R1Sidecar(unittest.TestCase):
    """Real-file integrity & held-out accuracy gate when artifact paths are provided."""

    def test_real_dense_rht_nvfp4_sidecar(self) -> None:
        bin_path = _env_path("SPARKLES_TEST_DENSE_RHT_NVFP4")
        model_dir = _env_path("SPARKLES_TEST_MODEL_DIR")
        if bin_path is None or model_dir is None:
            self.skipTest(
                "Set SPARKLES_TEST_DENSE_RHT_NVFP4 and SPARKLES_TEST_MODEL_DIR to run real DENSEW4R1 verification"
            )

        hdr, entries = verify_dense_rht_file(bin_path)
        self.assertEqual(hdr.magic, DENSEW4R_MAGIC)
        self.assertEqual(hdr.version, DENSEW4R_VERSION)
        self.assertEqual(hdr.num_layers, 40)
        self.assertEqual(hdr.rht_block, 16)
        self.assertEqual(hdr.rht_seed, 0xCAFEBABE)
        self.assertEqual(hdr.dir_offset, 256)
        self.assertEqual(hdr.num_entries, 361)

        # Verify zero 0x7F scales & zero 0x08 negative-zero nibbles across sampled entries
        entry_map = {(e.layer_id, e.proj_kind): e for e in entries}
        with bin_path.open("rb") as f:
            for key in [(2, DENSE_RHT_GDN_QKV), (11, DENSE_RHT_QSA_Q), (19, DENSE_RHT_HC_ATTN_DOWN), (38, DENSE_RHT_SH_DOWN)]:
                e = entry_map[key]
                f.seek(hdr.data_offset + e.data_rel_offset)
                qb = np.frombuffer(f.read(e.data_bytes), dtype=np.uint8)
                self.assertFalse(bool(np.any((qb & 0x0F) == 8) or np.any(((qb >> 4) & 0x0F) == 8)))
                f.seek(hdr.data_offset + e.scale_rel_offset)
                sfb = np.frombuffer(f.read(e.scale_bytes), dtype=np.uint8)
                self.assertFalse(bool(np.any(sfb >= 127)))

        # Held-out accuracy check across sampled layers L2, L11, L19, L28, L38 (covers all 12 proj_kinds!)
        wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        eval_cache_path = _env_path("SPARKLES_TEST_DENSE_EVAL_CACHE")
        eval_cache = (
            torch.load(eval_cache_path, map_location="cpu", weights_only=True)
            if (eval_cache_path is not None and eval_cache_path.is_file())
            else None
        )

        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(16, dev)
        ue4m3_lut = torch.from_numpy(UE4M3_LUT_NP)
        mag_lut = torch.from_numpy(E2M1_MAG_LUT_NP)
        signs_cache: Dict[int, torch.Tensor] = {}

        def get_signs(K: int) -> torch.Tensor:
            if K not in signs_cache:
                signs_cache[K] = deterministic_rht_signs(K, hdr.rht_seed, dev)
            return signs_cache[K]

        sampled_layers = (2, 11, 19, 28, 38)
        agg: Dict[int, Dict[str, float]] = {}

        for layer_id in sampled_layers:
            layer_entries = [e for e in entries if e.layer_id == layer_id]
            layer_ev = eval_cache["layers"].get(f"L{layer_id}") if eval_cache is not None else None
            for e in layer_entries:
                pk = e.proj_kind
                _, attr_path, grp, _, K = PROJ_KIND_SPECS[pk]
                w_key = f"model.language_model.layers.{layer_id}.{attr_path}.weight"
                with safe_open(model_dir / wm[w_key], framework="pt", device="cpu") as sf:
                    W_ref = sf.get_tensor(w_key).float()

                Q_rht_dom = torch.from_numpy(
                    read_dense_rht_entry_cpu(bin_path, layer_id, pk, hdr, entries, return_rotated=True)
                )
                _, _, _, Q_rtn = quantize_dense_nvfp4_rtn(W_ref, ue4m3_lut, mag_lut, mse_search=False)

                if layer_ev is not None and grp in layer_ev:
                    X_ev = layer_ev[grp].float()
                else:
                    gen = torch.Generator().manual_seed(32000 + layer_id * 31 + pk)
                    X_ev = torch.randn(128, K, generator=gen) * 0.25

                s_k = get_signs(K)
                X_ev_rot = apply_rht_right(X_ev, H_blk, s_k)
                X_ev_q4 = quantize_activations_1term_nvfp4(X_ev, ue4m3_lut, mag_lut)
                X_ev_rot_q4 = quantize_activations_1term_nvfp4(X_ev_rot, ue4m3_lut, mag_lut)

                y_ref = torch.nn.functional.linear(X_ev, W_ref)
                y_rtn_16 = torch.nn.functional.linear(X_ev, Q_rtn)
                y_rht_16 = torch.nn.functional.linear(X_ev_rot, Q_rht_dom)
                y_rtn_4 = torch.nn.functional.linear(X_ev_q4, Q_rtn)
                y_rht_4 = torch.nn.functional.linear(X_ev_rot_q4, Q_rht_dom)

                if pk not in agg:
                    agg[pk] = {
                        "ref_eng": 0.0,
                        "rtn16_e2": 0.0, "rtn16_dot": 0.0, "rtn16_n2": 0.0,
                        "rht16_e2": 0.0, "rht16_dot": 0.0, "rht16_n2": 0.0,
                        "rtn4_e2": 0.0, "rtn4_dot": 0.0, "rtn4_n2": 0.0,
                        "rht4_e2": 0.0, "rht4_dot": 0.0, "rht4_n2": 0.0,
                    }
                a = agg[pk]
                a["ref_eng"] += float(y_ref.pow(2).sum().item())
                for tag, yq in (("rtn16", y_rtn_16), ("rht16", y_rht_16), ("rtn4", y_rtn_4), ("rht4", y_rht_4)):
                    a[f"{tag}_e2"] += float((y_ref - yq).pow(2).sum().item())
                    a[f"{tag}_dot"] += float((y_ref * yq).sum().item())
                    a[f"{tag}_n2"] += float(yq.pow(2).sum().item())

        self.assertEqual(set(agg.keys()), set(PROJ_KIND_SPECS.keys()), "All 12 proj_kind families must be verified")
        src_tag = "real BF16 held-out activations" if eval_cache is not None else "synthetic Gaussian activations"
        print(f"\n[REAL DENSEW4R1] Verified all 12 proj_kinds across {sampled_layers} ({src_tag}):")
        for pk in sorted(agg.keys()):
            a = agg[pk]
            ref = max(a["ref_eng"], 1e-12)
            r_rtn16 = math.sqrt(a["rtn16_e2"] / ref)
            r_rht16 = math.sqrt(a["rht16_e2"] / ref)
            c_rht16 = a["rht16_dot"] / math.sqrt(ref * max(a["rht16_n2"], 1e-12))
            r_rtn4 = math.sqrt(a["rtn4_e2"] / ref)
            r_rht4 = math.sqrt(a["rht4_e2"] / ref)
            c_rht4 = a["rht4_dot"] / math.sqrt(ref * max(a["rht4_n2"], 1e-12))
            print(
                f"  pk={pk:2d} {PROJ_KIND_NAMES[pk]:<13}: "
                f"W4A16 {r_rht16*100:5.2f}% vs RTN {r_rtn16*100:5.2f}% (cos={c_rht16:.5f}) | "
                f"W4A4 {r_rht4*100:5.2f}% vs RTN {r_rtn4*100:5.2f}% (cos={c_rht4:.5f})"
            )
            # RHT+GPTQ must strictly beat unrotated RTN on W4A16 decode for every family
            self.assertLess(r_rht16, r_rtn16, f"{PROJ_KIND_NAMES[pk]}: W4A16 RHT+GPTQ must beat unrot RTN")
            self.assertGreaterEqual(c_rht16, 0.995, f"{PROJ_KIND_NAMES[pk]}: W4A16 cos too low ({c_rht16:.5f})")
            if eval_cache is not None:
                # On real BF16 activations, B16-RHT + H2-GPTQ must strictly beat unrotated RTN on 1-Term W4A4 too!
                self.assertLess(r_rht4, r_rtn4, f"{PROJ_KIND_NAMES[pk]}: W4A4 RHT+GPTQ must beat unrot RTN")
                min_cos4 = 0.960 if pk == DENSE_RHT_QSA_O else 0.992
                self.assertGreaterEqual(c_rht4, min_cos4, f"{PROJ_KIND_NAMES[pk]}: W4A4 cos too low ({c_rht4:.5f})")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run DENSEW4R1 packer unit and integration tests")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--dense-rht-bin", type=Path, default=None)
    ap.add_argument("--eval-cache", type=Path, default=None)
    args, _ = ap.parse_known_args()

    if args.model_dir is not None:
        os.environ["SPARKLES_TEST_MODEL_DIR"] = str(args.model_dir)
    if args.dense_rht_bin is not None:
        os.environ["SPARKLES_TEST_DENSE_RHT_NVFP4"] = str(args.dense_rht_bin)
    if args.eval_cache is not None:
        os.environ["SPARKLES_TEST_DENSE_EVAL_CACHE"] = str(args.eval_cache)

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
