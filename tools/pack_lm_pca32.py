#!/usr/bin/env python3
"""
Pack an L2-resident PCA-32 Exact-Certificate Greedy lm_head sidecar ("LMPCA321", v1).

Reads lm_head.weight from either:
  1. A Sparkles .q4gb10 model file (exact FP8_ROW or BF16 weights as executed on GPU), or
  2. A HuggingFace safetensors model directory (BF16/FP16/FP32).

Outputs a 4 KiB-aligned binary container (~16.37 MiB for V=248320, H=2048, K=32):
  [0..255]        LmPca32Header (256 B, magic="LMPCA321", IEEE CRC32 over [0..127])
  [u_offset..]    U  : float32 [H, K]     orthonormal columns (U^T U = I_K, FP64 QR)
  [c_offset..]    C  : float16 [V, K]     row-major projected coordinates (w_i - mu) @ U
  [r_offset..]    R  : float32 [V]        conservative residual L2 norm:
                                          ||(w_i - mu) - float32(c_i_fp16) U^T||_2 * (1 + 1e-3) + 1e-5
  [mu_offset..]   mu : float32 [H]        mean row vector (present when FLAG_HAS_MU is set)

Mathematical exactness guarantee (Cauchy-Schwarz):
  For any hidden vector x in R^H with x_p = x U and x_res = x - x_p U^T:
    (w_i - mu) . x <= c_i_fp16 . x_p + R[i] * ||x_res||_2 + token_eps
  where token_eps = (max_dc_norm * 1.05 + 1e-5 + u_orth_err * max_w_norm) * ||x_p||_2 + 1e-5 * ||x||_2.
  Because mu . x is independent of i, argmax_i (w_i . x) == argmax_i ((w_i - mu) . x).
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

LMPCA32_MAGIC = b"LMPCA321"
LMPCA32_VERSION = 1
LMPCA32_HEADER_SIZE = 256
LMPCA32_ALIGN = 4096
LMPCA32_FLAG_HAS_MU = 1 << 0

Q4GB10_MAGIC = b"Q4GB10\x00\x00"
Q4GB10_DTYPE_BF16 = 1
Q4GB10_DTYPE_FP8_ROW = 3


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def load_lm_head_from_q4gb10(path: Path) -> Tuple[torch.Tensor, str]:
    """Load exact lm_head.weight [V, H] as CPU float32 tensor from a .q4gb10 file."""
    with open(path, "rb") as f:
        hdr = f.read(256)
        magic, ver, hsz, rsz, rcnt, fsz, rtoff, doff = struct.unpack_from("<8sIIIIQQQ", hdr, 0)
        if magic != Q4GB10_MAGIC:
            raise ValueError(f"{path}: invalid Q4GB10 magic {magic!r}")
        f.seek(rtoff)
        rec_info = None
        for _ in range(rcnt):
            rec = f.read(rsz)
            name = rec[:96].split(b"\x00", 1)[0].decode("utf-8", "replace")
            if name in ("lm_head.weight", "model.language_model.lm_head.weight"):
                dtype, rank = struct.unpack_from("<II", rec, 96)
                ldims = struct.unpack_from("<4Q", rec, 104)
                sdims = struct.unpack_from("<4Q", rec, 136)
                do, dl, bso, bsl, gso, gsl, to, tl, flags, crc = struct.unpack_from("<8QII", rec, 168)
                rec_info = (name, dtype, ldims, do, dl, gso, gsl)
                break
        if rec_info is None:
            raise KeyError(f"{path}: lm_head.weight record not found")

        name, dtype, ldims, do, dl, gso, gsl = rec_info
        V, H = int(ldims[0]), int(ldims[1])
        if dtype == Q4GB10_DTYPE_FP8_ROW:
            if dl != V * H or gsl != V * 4:
                raise ValueError(f"Unexpected FP8_ROW sizes: dl={dl}, gsl={gsl}, V={V}, H={H}")
            f.seek(do)
            raw_u8 = np.frombuffer(f.read(dl), dtype=np.uint8).reshape(V, H).copy()
            f.seek(gso)
            row_scales = np.frombuffer(f.read(gsl), dtype=np.float32).reshape(V, 1).copy()
            w_fp8 = torch.from_numpy(raw_u8).view(torch.float8_e4m3fn)
            scales = torch.from_numpy(row_scales)
            return (w_fp8, scales), f"q4gb10:FP8_ROW ({name}, V={V}, H={H})"
        elif dtype == Q4GB10_DTYPE_BF16:
            if dl != V * H * 2:
                raise ValueError(f"Unexpected BF16 size: dl={dl}, V={V}, H={H}")
            f.seek(do)
            raw_u16 = np.frombuffer(f.read(dl), dtype=np.uint16).reshape(V, H).copy()
            w_bf16 = torch.from_numpy(raw_u16).view(torch.bfloat16)
            return (w_bf16, None), f"q4gb10:BF16 ({name}, V={V}, H={H})"
        else:
            raise ValueError(f"Unsupported lm_head dtype={dtype} in {path}")


def load_lm_head_from_hf(model_dir: Path) -> Tuple[Tuple[torch.Tensor, None], str]:
    """Load lm_head.weight [V, H] from a HuggingFace safetensors directory."""
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    candidates = ("lm_head.weight", "model.language_model.lm_head.weight", "model.embed_tokens.weight")
    shard_file = None
    tensor_name = None
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        for cand in candidates:
            if cand in weight_map:
                shard_file = model_dir / weight_map[cand]
                tensor_name = cand
                break
    else:
        for sf in sorted(model_dir.glob("*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for cand in candidates:
                    if cand in keys:
                        shard_file = sf
                        tensor_name = cand
                        break
            if shard_file is not None:
                break
    if shard_file is None or tensor_name is None:
        raise FileNotFoundError(f"Could not locate lm_head.weight in {model_dir}")

    with safe_open(str(shard_file), framework="pt", device="cpu") as f:
        w = f.get_tensor(tensor_name)
    V, H = int(w.shape[0]), int(w.shape[1])
    return (w, None), f"hf:{w.dtype} ({tensor_name}, V={V}, H={H})"


def dequant_chunk(
    w_raw: torch.Tensor,
    scales: torch.Tensor,
    r0: int,
    r1: int,
    device: torch.device,
) -> torch.Tensor:
    chunk = w_raw[r0:r1].to(device=device, dtype=torch.float32)
    if scales is not None:
        chunk.mul_(scales[r0:r1].to(device=device, dtype=torch.float32))
    return chunk


@torch.no_grad()
def compute_pca32(
    w_raw: torch.Tensor,
    scales: torch.Tensor,
    pca_dim: int,
    center: bool,
    oversample: int,
    power_iters: int,
    chunk_rows: int,
    device: torch.device,
    seed: int,
):
    V, H = int(w_raw.shape[0]), int(w_raw.shape[1])
    t0 = time.perf_counter()

    # Pass 0: compute column mean mu [H] in FP64 (if centering) and total Frobenius energy
    mu_f64 = torch.zeros(H, dtype=torch.float64, device=device)
    if center:
        for r0 in range(0, V, chunk_rows):
            r1 = min(r0 + chunk_rows, V)
            wc = dequant_chunk(w_raw, scales, r0, r1, device)
            mu_f64.add_(wc.sum(dim=0, dtype=torch.float64))
        mu_f64.div_(float(V))
    mu_f32 = mu_f64.to(torch.float32)

    # Randomized subspace iteration for top right singular vectors of W_c = W - 1 mu^T:
    # B_0 = Omega [H, L], then iterate Q = orth(W_c^T (W_c Q)) for q iterations!
    # Since H=2048 and L=pca_dim+oversample=64, W_c^T (W_c Q) is [H, L] -> tiny & ultra-accurate!
    L = min(H, pca_dim + oversample)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    Q = torch.randn((H, L), generator=gen, dtype=torch.float32).to(device)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    for it in range(power_iters + 1):
        Y = torch.zeros((H, L), dtype=torch.float32, device=device)
        for r0 in range(0, V, chunk_rows):
            r1 = min(r0 + chunk_rows, V)
            wc = dequant_chunk(w_raw, scales, r0, r1, device)
            if center:
                wc.sub_(mu_f32)
            # Z = wc @ Q  ([chunk, L]), Y += wc^T @ Z  ([H, L])
            Z = wc @ Q
            Y.addmm_(wc.T, Z)
        Q, _ = torch.linalg.qr(Y.to(torch.float64), mode="reduced")
        Q = Q.to(torch.float32)

    # Exact Rayleigh-Ritz on the converged L-dim right subspace Q:
    # G = Q^T (W_c^T W_c) Q = sum_chunks (wc @ Q)^T (wc @ Q) in FP64 -> exact top-K eigenvectors!
    G = torch.zeros((L, L), dtype=torch.float64, device=device)
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = dequant_chunk(w_raw, scales, r0, r1, device)
        if center:
            wc.sub_(mu_f32)
        Z = (wc @ Q).to(torch.float64)
        G.addmm_(Z.T, Z)
    evals, evecs = torch.linalg.eigh(G)
    top_idx = torch.argsort(evals, descending=True)[:pca_dim]
    U_f64 = Q.to(torch.float64) @ evecs[:, top_idx]
    U_f64, _ = torch.linalg.qr(U_f64, mode="reduced")
    U_f32 = U_f64.to(torch.float32).contiguous()

    # Check exact FP32 orthonormality error ||U^T U - I||_F
    gram = U_f32.T @ U_f32
    eye = torch.eye(pca_dim, dtype=torch.float32, device=device)
    u_orth_err = float(torch.linalg.norm(gram - eye).item())

    t_svd = time.perf_counter() - t0

    # Final pass: project C_f16 [V, K], exact residual norms R_f32 [V], max_dc_norm, max_w_norm, energy
    C_f16_cpu = torch.empty((V, pca_dim), dtype=torch.float16)
    R_f32_cpu = torch.empty((V,), dtype=torch.float32)
    max_dc_norm = 0.0
    max_w_norm = 0.0
    total_energy = 0.0
    captured_energy = 0.0

    U_T = U_f32.T.contiguous()
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = dequant_chunk(w_raw, scales, r0, r1, device)
        if center:
            wc.sub_(mu_f32)

        w_norm = torch.linalg.norm(wc, dim=1)
        max_w_norm = max(max_w_norm, float(w_norm.max().item()))
        total_energy += float((wc.to(torch.float64).pow(2)).sum().item())

        c_f32 = wc @ U_f32
        c_f16 = c_f32.to(torch.float16)
        c_f16_as_f32 = c_f16.to(torch.float32)

        dc_norm = torch.linalg.norm(c_f32 - c_f16_as_f32, dim=1)
        max_dc_norm = max(max_dc_norm, float(dc_norm.max().item()))
        captured_energy += float((c_f16_as_f32.to(torch.float64).pow(2)).sum().item())

        # Exact residual using quantized c_f16: e_i = w_c[i] - c_f16[i] @ U^T
        res = wc - c_f16_as_f32 @ U_T
        r_exact = torch.linalg.norm(res, dim=1)
        r_safe = r_exact * (1.0 + 1e-3) + 1e-5

        C_f16_cpu[r0:r1].copy_(c_f16.cpu())
        R_f32_cpu[r0:r1].copy_(r_safe.cpu())

    energy_captured = captured_energy / max(total_energy, 1e-12)
    t_total = time.perf_counter() - t0
    return {
        "U": U_f32.cpu().numpy(),
        "C": C_f16_cpu.numpy(),
        "R": R_f32_cpu.numpy(),
        "mu": mu_f32.cpu().numpy() if center else None,
        "max_dc_norm": max_dc_norm,
        "u_orth_err": u_orth_err,
        "max_w_norm": max_w_norm,
        "energy_captured": energy_captured,
        "t_svd": t_svd,
        "t_total": t_total,
    }


@torch.no_grad()
def self_verify(
    w_raw: torch.Tensor,
    scales: torch.Tensor,
    res: dict,
    center: bool,
    device: torch.device,
    chunk_rows: int,
):
    """Verify exact Cauchy-Schwarz upper bound & survivor counts on realistic hidden vectors."""
    V, H = int(w_raw.shape[0]), int(w_raw.shape[1])
    U = torch.from_numpy(res["U"]).to(device)
    C = torch.from_numpy(res["C"]).to(device)
    R = torch.from_numpy(res["R"]).to(device)
    mu = torch.from_numpy(res["mu"]).to(device) if center else None

    # Build 16 realistic hidden vectors: row-aligned (peaked like real decode) + random noise
    gen = torch.Generator(device="cpu")
    gen.manual_seed(12345)
    pick_rows = torch.randint(0, V, (16,), generator=gen)
    X = torch.empty((16, H), dtype=torch.float32, device=device)
    for i, ridx in enumerate(pick_rows.tolist()):
        w_row = dequant_chunk(w_raw, scales, ridx, ridx + 1, device)[0]
        w_row = w_row / (torch.linalg.norm(w_row) + 1e-6)
        noise = torch.randn(H, generator=gen, dtype=torch.float32).to(device)
        noise = noise / (torch.linalg.norm(noise) + 1e-6)
        # Mix mimicking RMSNorm hidden vector with cosine ~0.55 to winning vocab row
        x = (0.55 * w_row + 0.835 * noise) * 45.0
        X[i] = x

    Xp = X @ U
    X_res = X - Xp @ U.T
    x_res_norm = torch.linalg.norm(X_res, dim=1)
    x_p_norm = torch.linalg.norm(Xp, dim=1)
    x_norm = torch.linalg.norm(X, dim=1)
    mu_dot_x = (X @ mu) if center else torch.zeros(16, device=device)

    eps_coef = res["max_dc_norm"] * 1.05 + 1e-5 + res["u_orth_err"] * res["max_w_norm"]
    token_eps = eps_coef * x_p_norm + 1e-5 * x_norm

    dot_p = (C.to(torch.float32) @ Xp.T)  # [V, 16]
    if center:
        dot_p.add_(mu_dot_x.unsqueeze(0))
    ub = dot_p + R.unsqueeze(1) * x_res_norm.unsqueeze(0) + token_eps.unsqueeze(0)

    # Exact full logits for verification
    exact = torch.empty((V, 16), dtype=torch.float32, device=device)
    for r0 in range(0, V, chunk_rows):
        r1 = min(r0 + chunk_rows, V)
        wc = dequant_chunk(w_raw, scales, r0, r1, device)
        exact[r0:r1] = wc @ X.T

    max_viol = float((exact - ub).max().item())
    if max_viol > 0.0:
        raise RuntimeError(f"Cauchy-Schwarz bound violated! max(exact - ub) = {max_viol:.6e}")

    # Seed from top-1 argmax(dot_p) and measure survivor count
    seed_ids = dot_p.argmax(dim=0)
    seed_exact = exact[seed_ids, torch.arange(16, device=device)]
    surv_counts = (ub >= seed_exact.unsqueeze(0)).sum(dim=0).cpu().tolist()
    exact_argmax = exact.argmax(dim=0)
    for i in range(16):
        if ub[exact_argmax[i], i] < seed_exact[i]:
            raise RuntimeError(f"True argmax pruned on sample {i}!")
    print(
        f"[pack_lm_pca32] self-verify PASS: 16/16 exact, max(exact-ub)={max_viol:.4e} (<=0), "
        f"survivors min/avg/max={min(surv_counts)}/{sum(surv_counts)/len(surv_counts):.1f}/{max(surv_counts)}"
    )


def write_lmpca32(path: Path, V: int, H: int, K: int, res: dict) -> int:
    has_mu = res["mu"] is not None
    flags = LMPCA32_FLAG_HAS_MU if has_mu else 0

    u_bytes = res["U"].astype("<f4", copy=False).tobytes()
    c_bytes = res["C"].astype("<f2", copy=False).tobytes()
    r_bytes = res["R"].astype("<f4", copy=False).tobytes()
    mu_bytes = res["mu"].astype("<f4", copy=False).tobytes() if has_mu else b""

    u_offset = LMPCA32_ALIGN
    u_length = len(u_bytes)
    c_offset = align_up(u_offset + u_length, LMPCA32_ALIGN)
    c_length = len(c_bytes)
    r_offset = align_up(c_offset + c_length, LMPCA32_ALIGN)
    r_length = len(r_bytes)
    if has_mu:
        mu_offset = align_up(r_offset + r_length, LMPCA32_ALIGN)
        mu_length = len(mu_bytes)
        file_size = align_up(mu_offset + mu_length, LMPCA32_ALIGN)
    else:
        mu_offset = 0
        mu_length = 0
        file_size = align_up(r_offset + r_length, LMPCA32_ALIGN)

    hdr_prefix = struct.pack(
        "<8sIIIIIIQQQQQQQQQQffff",
        LMPCA32_MAGIC,
        LMPCA32_VERSION,
        LMPCA32_HEADER_SIZE,
        V,
        H,
        K,
        flags,
        u_offset,  # data_offset
        u_offset,
        u_length,
        c_offset,
        c_length,
        r_offset,
        r_length,
        mu_offset,
        mu_length,
        file_size,
        float(res["max_dc_norm"]),
        float(res["u_orth_err"]),
        float(res["max_w_norm"]),
        float(res["energy_captured"]),
    )
    assert len(hdr_prefix) == 128, f"Expected 128-byte header prefix, got {len(hdr_prefix)}"
    crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    hdr = hdr_prefix + struct.pack("<I", crc) + b"\x00" * (LMPCA32_HEADER_SIZE - 132)
    assert len(hdr) == LMPCA32_HEADER_SIZE

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as f:
        f.write(hdr)
        f.write(b"\x00" * (u_offset - len(hdr)))
        f.write(u_bytes)
        f.write(b"\x00" * (c_offset - (u_offset + u_length)))
        f.write(c_bytes)
        f.write(b"\x00" * (r_offset - (c_offset + c_length)))
        f.write(r_bytes)
        if has_mu:
            f.write(b"\x00" * (mu_offset - (r_offset + r_length)))
            f.write(mu_bytes)
            f.write(b"\x00" * (file_size - (mu_offset + mu_length)))
        else:
            f.write(b"\x00" * (file_size - (r_offset + r_length)))
    os.replace(tmp_path, path)
    return file_size


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack L2-resident PCA-32 exact-certificate lm_head sidecar.")
    ap.add_argument("--input", required=True, help="Path to .q4gb10 file or HuggingFace model directory")
    ap.add_argument("--output", required=True, help="Output .bin sidecar path (LMPCA321 format)")
    ap.add_argument("--pca-dim", type=int, default=32, help="PCA subspace dimension (default: 32)")
    ap.add_argument("--oversample", type=int, default=32, help="Randomized SVD oversampling (default: 32)")
    ap.add_argument("--power-iters", type=int, default=4, help="Subspace power iterations (default: 4)")
    ap.add_argument("--chunk-rows", type=int, default=32768, help="Rows per GPU chunk (default: 32768)")
    ap.add_argument("--no-center", action="store_true", help="Disable mean centering (mu=0)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for randomized SVD")
    ap.add_argument("--skip-verify", action="store_true", help="Skip post-pack bound self-verification")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if args.pca_dim != 32:
        raise ValueError("Only --pca-dim 32 is supported by the SM121 LMPCA321 kernels")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if in_path.is_dir():
        (w_raw, scales), desc = load_lm_head_from_hf(in_path)
    else:
        (w_raw, scales), desc = load_lm_head_from_q4gb10(in_path)

    V, H = int(w_raw.shape[0]), int(w_raw.shape[1])
    center = not args.no_center
    print(f"[pack_lm_pca32] source={desc} center={center} device={device}")

    res = compute_pca32(
        w_raw=w_raw,
        scales=scales,
        pca_dim=args.pca_dim,
        center=center,
        oversample=args.oversample,
        power_iters=args.power_iters,
        chunk_rows=args.chunk_rows,
        device=device,
        seed=args.seed,
    )
    print(
        f"[pack_lm_pca32] SVD={res['t_svd']:.2f}s total={res['t_total']:.2f}s "
        f"energy={res['energy_captured']*100:.2f}% max_dc={res['max_dc_norm']:.4e} "
        f"u_orth={res['u_orth_err']:.4e} max_w={res['max_w_norm']:.4f}"
    )

    if not args.skip_verify:
        self_verify(w_raw, scales, res, center, device, args.chunk_rows)

    file_size = write_lmpca32(out_path, V, H, args.pca_dim, res)
    print(f"[pack_lm_pca32] wrote {out_path} ({file_size / (1024.0 * 1024.0):.2f} MiB, {file_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
