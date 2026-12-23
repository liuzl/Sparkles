#!/usr/bin/env python3
"""
Unit & Integration Tests for Sprint 31A-1 Sub-3.25-bpw MOEI3DN1 (`exp_down`) Offline Packer:
  - tools/pack_moe_int3_down.py ("MOEI3DN1")

Zero hardcoded local paths. Pass real artifact paths via CLI arguments or environment
variables (SPARKLES_TEST_MODEL_DIR, SPARKLES_TEST_MOE_INT3_DOWN, and optionally
SPARKLES_TEST_EVAL_HDOWN) to run the real-file integrity & held-out accuracy gates
in addition to the deterministic synthetic unit tests.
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
from typing import Optional

import numpy as np
import torch
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.pack_moe_int3_down import (
    MOEI3DN_BYTES_PER_GROUP,
    MOEI3DN_DATA_OFFSET,
    MOEI3DN_GROUP_SIZE,
    MOEI3DN_HEADER_CRC_END,
    MOEI3DN_HEADER_SIZE,
    MOEI3DN_MAGIC,
    MOEI3DN_RHT_BLOCK,
    MOEI3DN_RHT_SEED,
    apply_rht_right_batched,
    build_hadamard_matrix,
    compute_moei3_sample_crc32,
    deterministic_rht_signs,
    deterministic_rht_signs_np,
    expected_moei3_down_file_size,
    inv_rht_right_batched,
    pack_int3_g128_words_torch,
    pack_moei3_down_header,
    parse_moei3_down_header,
    precompute_gptq_hinv_u_batched,
    quantize_int3_g128_down_batched,
    read_moei3_down_expert_cpu,
    unpack_int3_g128_cpu,
    unpack_int3_g128_lop3_sim_cpu,
    verify_moei3_down_file,
)


def _env_path(name: str) -> Optional[Path]:
    v = os.environ.get(name, "").strip()
    return Path(v) if v else None


class TestMOEI3DN1Unit(unittest.TestCase):
    def test_header_layout_offsets_and_crc(self) -> None:
        raw = pack_moei3_down_header(
            num_layers=40,
            first_layer=2,
            end_layer=38,
            num_experts=256,
            hidden_size=2048,
            inter_size=512,
            sample_crc32=0x12345678,
            group_size=128,
            rht_block=16,
            rht_seed=0xCAFEBABE,
        )
        self.assertEqual(len(raw), 256)

        # Verify every byte offset explicitly per Sprint 31A-1 shared binary contract
        self.assertEqual(raw[0:8], b"MOEI3DN1")
        self.assertEqual(struct.unpack("<I", raw[8:12])[0], 1)
        self.assertEqual(struct.unpack("<I", raw[12:16])[0], 40)
        self.assertEqual(struct.unpack("<I", raw[16:20])[0], 2)
        self.assertEqual(struct.unpack("<I", raw[20:24])[0], 38)
        self.assertEqual(struct.unpack("<I", raw[24:28])[0], 256)
        self.assertEqual(struct.unpack("<I", raw[28:32])[0], 2048)
        self.assertEqual(struct.unpack("<I", raw[32:36])[0], 512)
        self.assertEqual(struct.unpack("<I", raw[36:40])[0], 128)
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], 16)
        self.assertEqual(struct.unpack("<I", raw[44:48])[0], 0xCAFEBABE)
        self.assertEqual(struct.unpack("<I", raw[48:52])[0], 0)
        self.assertEqual(struct.unpack("<I", raw[52:56])[0], 0)
        self.assertEqual(struct.unpack("<Q", raw[56:64])[0], 4096)
        expect_size = 4096 + 37 * (256 * 2048 * 4) * 52
        self.assertEqual(expect_size, 4_034_924_544)
        self.assertEqual(struct.unpack("<Q", raw[64:72])[0], expect_size)
        self.assertEqual(struct.unpack("<I", raw[72:76])[0], 0x12345678)
        expect_hcrc = zlib.crc32(raw[0:76]) & 0xFFFFFFFF
        self.assertEqual(struct.unpack("<I", raw[76:80])[0], expect_hcrc)
        self.assertEqual(raw[80:256], b"\x00" * 176)

        hdr = parse_moei3_down_header(raw)
        self.assertEqual(hdr.magic, MOEI3DN_MAGIC)
        self.assertEqual(hdr.first_layer, 2)
        self.assertEqual(hdr.end_layer, 38)
        self.assertEqual(hdr.stored_layers, 37)
        self.assertEqual(hdr.file_size, expect_size)
        self.assertEqual(hdr.rht_seed, 0xCAFEBABE)
        self.assertEqual(hdr.header_crc32, expect_hcrc)

        # Flipping any byte in 0..75 must fail header CRC
        bad = bytearray(raw)
        bad[44] ^= 0x01
        with self.assertRaises(ValueError):
            parse_moei3_down_header(bytes(bad))

        # Non-zero reserved tail byte must fail validation
        bad_res = bytearray(raw)
        bad_res[200] = 1
        with self.assertRaises(ValueError):
            parse_moei3_down_header(bytes(bad_res))

        # Invalid layer range must fail
        with self.assertRaises(ValueError):
            pack_moei3_down_header(40, 20, 10, 256, 2048, 512, 0)

    def test_rht_sign_and_orthogonality_i512(self) -> None:
        signs = deterministic_rht_signs_np(512, MOEI3DN_RHT_SEED)
        for col in (0, 1, 15, 16, 127, 255, 511):
            h = ((col ^ MOEI3DN_RHT_SEED) * 0x27D4EB2D) & 0xFFFFFFFF
            h ^= (h >> 15)
            expect = -1.0 if (h & 1) else 1.0
            self.assertEqual(float(signs[col]), expect)

        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(16, dev)
        s_t = deterministic_rht_signs(512, MOEI3DN_RHT_SEED, dev)
        torch.manual_seed(17)
        W = torch.randn(3, 16, 512, dtype=torch.float32)
        X = torch.randn(3, 8, 512, dtype=torch.float32)
        W_rot = apply_rht_right_batched(W, H_blk, s_t)
        X_rot = apply_rht_right_batched(X, H_blk, s_t)
        W_back = inv_rht_right_batched(W_rot, H_blk, s_t)

        self.assertLess((W - W_back).abs().max().item(), 1e-5)
        dot_ref = torch.bmm(X, W.transpose(-1, -2))
        dot_rot = torch.bmm(X_rot, W_rot.transpose(-1, -2))
        self.assertLess((dot_ref - dot_rot).abs().max().item(), 1e-3)
        self.assertLess((dot_ref - dot_rot).norm().item() / dot_ref.norm().item(), 1e-5)

    def test_int3_g128_lop3_bit_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(20261221)
        G = 64
        q_c_np = rng.integers(-4, 4, size=(G, 128), dtype=np.int8)
        for v in range(-4, 4):
            q_c_np[v + 4, :] = v
        sc_f16 = torch.from_numpy(rng.uniform(0.002, 0.05, size=(G,)).astype(np.float16))
        zp_f16 = torch.from_numpy(rng.uniform(-0.02, 0.02, size=(G,)).astype(np.float16))

        w0, w1, w2, sz = pack_int3_g128_words_torch(torch.from_numpy(q_c_np), sc_f16, zp_f16)
        ref = q_c_np.astype(np.float32) * sc_f16.float().numpy()[:, None] + zp_f16.float().numpy()[:, None]
        dec_cpu = unpack_int3_g128_cpu(w0, w1, w2, sz)
        dec_lop3 = unpack_int3_g128_lop3_sim_cpu(w0, w1, w2, sz)

        np.testing.assert_array_equal(dec_cpu, ref)
        np.testing.assert_array_equal(dec_lop3, ref)
        self.assertEqual(float(np.max(np.abs(dec_cpu - dec_lop3))), 0.0)

    def test_batched_per_expert_gptq_and_mini_file_roundtrip(self) -> None:
        dev = torch.device("cpu")
        torch.manual_seed(99)
        E, H, I = 4, 32, 256  # I=256 => 2 groups of 128
        H_blk = build_hadamard_matrix(16, dev)
        signs = deterministic_rht_signs(I, MOEI3DN_RHT_SEED, dev)

        # Build distinct per-expert correlated SwiGLU-like activations; expert 3 gets <16 tokens (identity fallback)
        H_cal_rot = torch.zeros((E, I, I), dtype=torch.float32)
        H_ev_list = []
        counts = torch.tensor([1024, 1024, 1024, 4], dtype=torch.int64)
        for e in range(E):
            V = torch.randn(16, I) / math.sqrt(16.0)
            cscale = torch.ones(I)
            cscale[e * 4 : e * 4 + 8] = 6.0
            X_c = (0.35 * torch.randn(1024, I) + 0.95 * (torch.randn(1024, 16) @ V)) * cscale
            X_e = (0.35 * torch.randn(512, I) + 0.95 * (torch.randn(512, 16) @ V)) * cscale
            if e < 3:
                Xr = apply_rht_right_batched(X_c, H_blk, signs)
                H_cal_rot[e] = (Xr.T @ Xr) / 1024.0
            else:
                # Tiny/rank-deficient expert triggers identity fallback
                Xr = apply_rht_right_batched(X_c[:4], H_blk, signs)
                H_cal_rot[e] = (Xr.T @ Xr) / 4.0
            H_ev_list.append((X_e.T @ X_e) / 512.0)

        Hinv_U, h_diag, n_low, n_esc = precompute_gptq_hinv_u_batched(
            H_cal_rot, counts=counts, damp=0.01, min_tokens=16
        )
        self.assertEqual(n_low, 1)
        self.assertEqual(n_esc, 0)
        torch.testing.assert_close(Hinv_U[3], torch.eye(I))

        W = torch.randn(E, H, I) * 0.04
        w0, w1, w2, sz, Q_dom_g = quantize_int3_g128_down_batched(
            W, H_blk, signs, Hinv_U, h_diag, group_size=128, use_gptq=True, pack_words=True
        )
        _, _, _, _, Q_dom_r = quantize_int3_g128_down_batched(
            W, H_blk, signs, None, h_diag, group_size=128, use_gptq=False, pack_words=False
        )

        # Packed words must unpack bit-identically to Q_dom_g (0.0 max diff)
        dec_cpu = unpack_int3_g128_cpu(w0, w1, w2, sz).reshape(E, H, I)
        dec_lop3 = unpack_int3_g128_lop3_sim_cpu(w0, w1, w2, sz).reshape(E, H, I)
        np.testing.assert_array_equal(dec_cpu, dec_lop3)
        np.testing.assert_allclose(dec_cpu, Q_dom_g.numpy(), atol=0.0, rtol=0.0)

        # GPTQ must strictly beat RTN on all 3 calibrated experts
        Q_g = inv_rht_right_batched(Q_dom_g, H_blk, signs)
        Q_r = inv_rht_right_batched(Q_dom_r, H_blk, signs)
        for e in range(3):
            He = H_ev_list[e]
            mse_g = (((W[e] - Q_g[e]) @ He) * (W[e] - Q_g[e])).sum().item()
            mse_r = (((W[e] - Q_r[e]) @ He) * (W[e] - Q_r[e])).sum().item()
            self.assertLess(mse_g, mse_r * 0.85, f"Expert {e}: GPTQ {mse_g:.4e} not << RTN {mse_r:.4e}")

        # Write miniature 2-layer MOEI3DN1 file (first_layer=2, end_layer=3, num_layers=6) & roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mini_down.bin"
            layer_payload = w0.tobytes() + w1.tobytes() + w2.tobytes() + sz.tobytes()
            payload = layer_payload * 2
            with p.open("w+b") as f:
                f.write(b"\x00" * MOEI3DN_DATA_OFFSET)
                f.write(payload)
                f.flush()
                scrc = compute_moei3_sample_crc32(f, MOEI3DN_DATA_OFFSET, len(payload))
                hdr_bytes = pack_moei3_down_header(
                    num_layers=6,
                    first_layer=2,
                    end_layer=3,
                    num_experts=E,
                    hidden_size=H,
                    inter_size=I,
                    sample_crc32=scrc,
                )
                f.seek(0)
                f.write(hdr_bytes)

            hdr = verify_moei3_down_file(p)
            self.assertEqual(hdr.stored_layers, 2)
            self.assertEqual(hdr.file_size, expected_moei3_down_file_size(2, 3, E, H, I))
            w_read = read_moei3_down_expert_cpu(p, layer=3, expert=2, hdr=hdr)
            np.testing.assert_allclose(w_read, Q_g[2].numpy(), atol=1e-6, rtol=1e-5)
            with self.assertRaises(ValueError):
                read_moei3_down_expert_cpu(p, layer=1, expert=0, hdr=hdr)
            with self.assertRaises(ValueError):
                read_moei3_down_expert_cpu(p, layer=4, expert=0, hdr=hdr)


class TestRealMOEI3DN1Sidecar(unittest.TestCase):
    """Real-file integrity & held-out accuracy gate when artifact paths are provided."""

    def test_real_moe_int3_down_sidecar(self) -> None:
        dn_path = _env_path("SPARKLES_TEST_MOE_INT3_DOWN")
        model_dir = _env_path("SPARKLES_TEST_MODEL_DIR")
        if dn_path is None or model_dir is None:
            self.skipTest(
                "Set SPARKLES_TEST_MOE_INT3_DOWN and SPARKLES_TEST_MODEL_DIR to run real MOEI3DN1 verification"
            )

        hdr = verify_moei3_down_file(dn_path)
        self.assertEqual(hdr.magic, MOEI3DN_MAGIC)
        self.assertEqual(hdr.version, 1)
        self.assertEqual(hdr.num_layers, 40)
        self.assertEqual(hdr.first_layer, 2)
        self.assertEqual(hdr.end_layer, 38)
        self.assertEqual(hdr.stored_layers, 37)
        self.assertEqual(hdr.num_experts, 256)
        self.assertEqual(hdr.hidden_size, 2048)
        self.assertEqual(hdr.inter_size, 512)
        self.assertEqual(hdr.group_size, 128)
        self.assertEqual(hdr.rht_block, 16)
        self.assertEqual(hdr.rht_seed, 0xCAFEBABE)
        self.assertEqual(hdr.data_offset, 4096)
        self.assertEqual(hdr.file_size, 4_034_924_544)

        # Bit-exact LOP3 0xEA parity directly on real packed bytes from L2, L19, L38
        num_groups = hdr.inter_size // hdr.group_size
        g_l = hdr.num_experts * hdr.hidden_size * num_groups
        layer_stride = g_l * MOEI3DN_BYTES_PER_GROUP
        with dn_path.open("rb") as f:
            for layer in (2, 19, 38):
                base = hdr.data_offset + (layer - hdr.first_layer) * layer_stride
                f.seek(base)
                w0_s = np.frombuffer(f.read(128 * 16), dtype="<u4").reshape(128, 4)
                f.seek(base + g_l * 16)
                w1_s = np.frombuffer(f.read(128 * 16), dtype="<u4").reshape(128, 4)
                f.seek(base + g_l * 32)
                w2_s = np.frombuffer(f.read(128 * 16), dtype="<u4").reshape(128, 4)
                f.seek(base + g_l * 48)
                sz_s = np.frombuffer(f.read(128 * 4), dtype="<u4")
                dec_cpu = unpack_int3_g128_cpu(w0_s, w1_s, w2_s, sz_s)
                dec_lop3 = unpack_int3_g128_lop3_sim_cpu(w0_s, w1_s, w2_s, sz_s)
                self.assertEqual(float(np.max(np.abs(dec_cpu - dec_lop3))), 0.0)

        # Held-out accuracy check across sampled trunk layers L2, L11, L19, L28, L38
        wm = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        eval_h_path = _env_path("SPARKLES_TEST_EVAL_HDOWN")
        eval_h_payload = (
            torch.load(eval_h_path, map_location="cpu", weights_only=True)
            if (eval_h_path is not None and eval_h_path.is_file())
            else None
        )

        dev = torch.device("cpu")
        H_blk = build_hadamard_matrix(16, dev)
        signs = deterministic_rht_signs(512, MOEI3DN_RHT_SEED, dev)

        sampled_layers = (2, 11, 19, 28, 38)
        exp_ids = eval_h_payload["experts"] if eval_h_payload is not None else [0, 64, 128, 255]

        gptq_h_mses = []
        rtn_h_mses = []
        gptq_cos_list = []
        rtn_cos_list = []
        frob_list = []
        tot_eng_ref = 0.0
        tot_eng_g = 0.0
        tot_eng_r = 0.0
        tot_dot_g = 0.0
        tot_dot_r = 0.0
        tot_err_g = 0.0
        tot_err_r = 0.0

        for layer in sampled_layers:
            dn_key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
            gu_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"

            H_ev_layer = (
                eval_h_payload["layers"].get(f"L{layer}")
                if eval_h_payload is not None
                else None
            )

            with safe_open(model_dir / wm[dn_key], framework="pt", device="cpu") as sf_dn, \
                 safe_open(model_dir / wm[gu_key], framework="pt", device="cpu") as sf_gu:
                sl_dn = sf_dn.get_slice(dn_key)
                sl_gu = sf_gu.get_slice(gu_key)

                gen = torch.Generator().manual_seed(3100 + layer)
                X_syn = torch.randn(512, 2048, generator=gen) * 0.25 if H_ev_layer is None else None

                for idx_e, e in enumerate(exp_ids):
                    Wd = sl_dn[e, :, :].float()  # [2048, 512]
                    Qd_file = torch.from_numpy(read_moei3_down_expert_cpu(dn_path, layer, e, hdr=hdr))

                    # RTN baseline on the same weight in B16-RHT domain
                    _, _, _, _, Qd_rtn_dom = quantize_int3_g128_down_batched(
                        Wd.unsqueeze(0), H_blk, signs, None, None, group_size=128, use_gptq=False, pack_words=False
                    )
                    Qd_rtn = inv_rht_right_batched(Qd_rtn_dom.squeeze(0), H_blk, signs)

                    frob_list.append(float((Wd - Qd_file).norm().item() / max(Wd.norm().item(), 1e-12)))

                    if H_ev_layer is not None:
                        H_ev = H_ev_layer[idx_e].float()
                        H_ev = 0.5 * (H_ev + H_ev.T)
                        if float(torch.diag(H_ev).sum().item()) <= 1e-10:
                            continue
                    else:
                        gu = sl_gu[e, :, :].float()
                        mid_ev = torch.nn.functional.silu(X_syn @ gu[:512, :].T) * (X_syn @ gu[512:, :].T)
                        H_ev = (mid_ev.T @ mid_ev) / float(mid_ev.shape[0])

                    Eg = Wd - Qd_file
                    Er = Wd - Qd_rtn
                    eng_ref = max(float(((Wd @ H_ev) * Wd).sum().item()), 1e-12)
                    eng_g = max(float(((Qd_file @ H_ev) * Qd_file).sum().item()), 1e-12)
                    eng_r = max(float(((Qd_rtn @ H_ev) * Qd_rtn).sum().item()), 1e-12)
                    dot_g = float(((Wd @ H_ev) * Qd_file).sum().item())
                    dot_r = float(((Wd @ H_ev) * Qd_rtn).sum().item())

                    err_g = max(float(((Eg @ H_ev) * Eg).sum().item()), 0.0)
                    err_r = max(float(((Er @ H_ev) * Er).sum().item()), 0.0)
                    gptq_h_mses.append(err_g / eng_ref)
                    rtn_h_mses.append(err_r / eng_ref)
                    gptq_cos_list.append(dot_g / math.sqrt(eng_ref * eng_g))
                    rtn_cos_list.append(dot_r / math.sqrt(eng_ref * eng_r))
                    tot_eng_ref += eng_ref
                    tot_eng_g += eng_g
                    tot_eng_r += eng_r
                    tot_dot_g += dot_g
                    tot_dot_r += dot_r
                    tot_err_g += err_g
                    tot_err_r += err_r

        mean_frob = float(np.mean(frob_list))
        h_rmse_g = math.sqrt(tot_err_g / max(tot_eng_ref, 1e-12))
        h_rmse_r = math.sqrt(tot_err_r / max(tot_eng_ref, 1e-12))
        global_cos_g = tot_dot_g / max(math.sqrt(tot_eng_ref * tot_eng_g), 1e-12)
        global_cos_r = tot_dot_r / max(math.sqrt(tot_eng_ref * tot_eng_r), 1e-12)
        mean_cos_g = float(np.mean(gptq_cos_list))
        mean_cos_r = float(np.mean(rtn_cos_list))
        src_tag = "real BF16 held-out H_down" if eval_h_payload is not None else "SwiGLU-proxy H_down"
        print(
            f"[REAL MOEI3DN1] {len(sampled_layers)}L x {len(exp_ids)}E ({src_tag}): "
            f"rel_frob={mean_frob*100:.2f}%, H-RMSE GPTQ={h_rmse_g*100:.2f}% vs RTN={h_rmse_r*100:.2f}%, "
            f"global_cos GPTQ={global_cos_g:.5f} vs RTN={global_cos_r:.5f}, "
            f"exp_cos GPTQ={mean_cos_g:.5f} vs RTN={mean_cos_r:.5f}"
        )
        self.assertLessEqual(mean_frob, 0.25, f"Relative Frobenius error too high: {mean_frob*100:.2f}%")
        if eval_h_payload is not None:
            self.assertLess(h_rmse_g, h_rmse_r * 0.92, "Packed MOEI3DN1 GPTQ must strictly beat RTN on held-out H-RMSE")
            self.assertGreater(global_cos_g, global_cos_r, "Packed MOEI3DN1 GPTQ must strictly beat RTN on global cosine")
            self.assertGreater(mean_cos_g, mean_cos_r, "Packed MOEI3DN1 GPTQ must strictly beat RTN on per-expert cosine")
            self.assertGreaterEqual(global_cos_g, 0.990, f"Held-out global cosine too low: {global_cos_g:.5f}")
        else:
            # Isotropic Gaussian proxy cannot reproduce real routed SwiGLU covariance; verify bounded error only
            self.assertGreaterEqual(global_cos_g, 0.970, f"Proxy cosine too low: {global_cos_g:.5f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run MOEI3DN1 packer unit and integration tests")
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--moe-int3-down", type=Path, default=None)
    ap.add_argument("--eval-hdown", type=Path, default=None)
    args, _ = ap.parse_known_args()

    if args.model_dir is not None:
        os.environ["SPARKLES_TEST_MODEL_DIR"] = str(args.model_dir)
    if args.moe_int3_down is not None:
        os.environ["SPARKLES_TEST_MOE_INT3_DOWN"] = str(args.moe_int3_down)
    if args.eval_hdown is not None:
        os.environ["SPARKLES_TEST_EVAL_HDOWN"] = str(args.eval_hdown)

    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
