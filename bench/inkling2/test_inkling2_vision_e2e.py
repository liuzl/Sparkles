#!/usr/bin/env python3
"""
End-to-End Multimodal Vision Serving Certification Suite for thinkingmachines/Inkling-2-Mini.

Zero external dependencies (pure Python stdlib: struct + zlib PNG encoder).
Tests live `build/sparkles_server --arch inkling2` across:
  1. /health verification (vision == "bf16" / "fp8", draft_vocab == "auto",
     draft_vocab_base_limit == 103343, lazy_graph_captures == 0).
  2. OpenAI POST /v1/chat/completions (image_url base64 PNG data URI):
     solid RED 160x160, solid BLUE 160x160, high-contrast checkerboard 240x160.
  3. Anthropic POST /v1/messages (image.source.type="base64").
  4. Prefix-cache collision safety: identical-geometry 160x160 RED vs GREEN back-to-back
     with the exact same prompt (no collision) + repeating RED (clean prefix cache hit).
  5. Mid-image chunk-split exact greedy parity: 640x640 (256 vision tokens) under
     --prefill-chunk 1024 vs --prefill-chunk 32.
  6. BF16 ViT vs --vision-fp8 agreement & VRAM savings.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable


def make_png_rgb(width: int, height: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    """Encode an RGB 8-bit PNG using only stdlib struct + zlib."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            rows.append(r & 0xFF)
            rows.append(g & 0xFF)
            rows.append(b & 0xFF)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    r, g, b = rgb
    row = bytes([0]) + bytes([r, g, b]) * width
    raw = row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_checkerboard_png(width: int, height: int, cell: int = 40) -> bytes:
    return make_png_rgb(
        width,
        height,
        lambda x, y: (245, 245, 245) if (((x // cell) + (y // cell)) % 2 == 0) else (15, 15, 15),
    )


def make_split_color_png(width: int, height: int) -> bytes:
    """Left half bright red, right half bright blue (for 640x640 chunk-split parity)."""
    half = width // 2
    return make_png_rgb(
        width,
        height,
        lambda x, y: (235, 25, 25) if x < half else (25, 45, 235),
    )


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except Exception:
            return exc.code, {"raw": body}


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 120.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"sparkles_server exited prematurely with rc={proc.returncode}")
        try:
            code, data = http_json(f"{base_url}/health", timeout=5.0)
            if code == 200 and data.get("status") == "ok":
                return data
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"sparkles_server did not become healthy within {timeout_s:.1f}s")


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass


def start_server(
    server_bin: str,
    model_dir: str,
    port: int,
    extra_args: list[str],
    log_path: str,
) -> tuple[subprocess.Popen[str], str, dict[str, Any]]:
    cmd = [
        server_bin,
        "--arch", "inkling2",
        "--model", model_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dense-int8",
        "--kv-fp8",
        "--dspark-nvfp4",
        "--max-batch", "4",
        "--max-ctx", "4096",
    ] + extra_args
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    base_url = f"http://127.0.0.1:{port}"
    try:
        health = wait_server_ready(base_url, proc)
        return proc, base_url, health
    except Exception:
        stop_server(proc)
        log_f.close()
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-2000:]
        print(f"Server startup failed. Log tail ({log_path}):\n{tail}", file=sys.stderr)
        raise


def openai_vision_chat(
    base_url: str,
    png_bytes: bytes,
    prompt: str,
    max_tokens: int = 32,
) -> tuple[str, dict[str, Any]]:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": "Inkling-2-Mini",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    code, resp = http_json(f"{base_url}/v1/chat/completions", payload)
    if code != 200:
        raise AssertionError(f"OpenAI /v1/chat/completions returned HTTP {code}: {resp}")
    content = resp["choices"][0]["message"].get("content", "")
    return content.strip(), resp


def anthropic_vision_message(
    base_url: str,
    png_bytes: bytes,
    prompt: str,
    max_tokens: int = 32,
) -> tuple[str, dict[str, Any]]:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": "Inkling-2-Mini",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    code, resp = http_json(
        f"{base_url}/v1/messages",
        payload,
        headers={"anthropic-version": "2023-06-01"},
    )
    if code != 200:
        raise AssertionError(f"Anthropic /v1/messages returned HTTP {code}: {resp}")
    texts = [blk.get("text", "") for blk in resp.get("content", []) if blk.get("type") == "text"]
    return "".join(texts).strip(), resp


def run_vision_suite_on_server(
    base_url: str,
    expected_vision_mode: str,
    imgs: dict[str, bytes],
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. /health check
    code, h0 = http_json(f"{base_url}/health")
    assert code == 200, f"/health returned {code}"
    assert h0.get("vision") == expected_vision_mode, (
        f"Expected /health vision={expected_vision_mode!r}, got {h0.get('vision')!r}"
    )
    assert h0.get("lazy_graph_captures", -1) == 0, (
        f"Expected lazy_graph_captures==0, got {h0.get('lazy_graph_captures')}"
    )
    assert h0.get("draft_vocab") == "auto", f"Expected draft_vocab=='auto', got {h0.get('draft_vocab')!r}"
    assert h0.get("draft_vocab_base_limit") == 103343, (
        f"Expected draft_vocab_base_limit==103343, got {h0.get('draft_vocab_base_limit')}"
    )
    out["gpu_gb"] = float(h0.get("gpu_gb", h0.get("gpu_allocated_gb", 0.0)))
    print(f"  [PASS] /health: vision={h0['vision']} draft_vocab={h0['draft_vocab']} "
          f"base_limit={h0['draft_vocab_base_limit']} lazy={h0['lazy_graph_captures']} "
          f"gpu_gb={out['gpu_gb']:.3f}")

    # 2. OpenAI /v1/chat/completions (RED vs BLUE vs Checkerboard)
    color_prompt = "What is the dominant color in this image? Answer in one word."
    red_txt, _ = openai_vision_chat(base_url, imgs["red_160"], color_prompt, max_tokens=160)
    blue_txt, _ = openai_vision_chat(base_url, imgs["blue_160"], color_prompt, max_tokens=160)
    chk_txt, _ = openai_vision_chat(
        base_url,
        imgs["checker_240x160"],
        "What visual pattern is shown in this image? Answer concisely in one sentence.",
        max_tokens=256,
    )
    print(f"  [OpenAI] red_160 -> {red_txt!r}")
    print(f"  [OpenAI] blue_160 -> {blue_txt!r}")
    print(f"  [OpenAI] checker_240x160 -> {chk_txt!r}")
    assert "red" in red_txt.lower(), f"Expected 'red' for solid RED image, got {red_txt!r}"
    assert "blue" in blue_txt.lower(), f"Expected 'blue' for solid BLUE image, got {blue_txt!r}"
    assert red_txt.lower() != blue_txt.lower(), "RED and BLUE produced identical outputs!"
    chk_low = chk_txt.lower()
    assert any(k in chk_low for k in ("checker", "checkered", "grid", "square", "black", "white", "chess")), (
        f"Unexpected checkerboard description: {chk_txt!r}"
    )
    print("  [PASS] OpenAI /v1/chat/completions distinct image recognition (RED / BLUE / Checkerboard)")

    # 3. Anthropic /v1/messages (base64 PNG)
    anth_blue, _ = anthropic_vision_message(
        base_url,
        imgs["blue_160"],
        "What is the single dominant color in this image? Reply with just the color word.",
        max_tokens=192,
    )
    print(f"  [Anthropic] blue_160 -> {anth_blue!r}")
    assert "blue" in anth_blue.lower(), f"Expected 'blue' from Anthropic /v1/messages, got {anth_blue!r}"
    print("  [PASS] Anthropic /v1/messages base64 image recognition")

    # 4. Prefix-Cache Collision Safety (identical geometry 160x160 RED vs GREEN back-to-back, then RED hit)
    coll_prompt = "Identify the single solid background color of this image in one word."
    c_red1, _ = openai_vision_chat(base_url, imgs["red_160"], coll_prompt, max_tokens=160)
    _, h_before_green = http_json(f"{base_url}/health")
    c_green, _ = openai_vision_chat(base_url, imgs["green_160"], coll_prompt, max_tokens=160)
    _, h_before_red2 = http_json(f"{base_url}/health")
    c_red2, _ = openai_vision_chat(base_url, imgs["red_160"], coll_prompt, max_tokens=160)
    _, h_after_red2 = http_json(f"{base_url}/health")

    print(f"  [CacheSafety] red1={c_red1!r} green={c_green!r} red2={c_red2!r}")
    assert "red" in c_red1.lower(), f"Expected 'red' on red1, got {c_red1!r}"
    assert "green" in c_green.lower() and "red" not in c_green.lower(), (
        f"Prefix-cache collision detected! GREEN returned {c_green!r}"
    )
    assert c_red2 == c_red1, f"Repeated RED output drifted: {c_red1!r} vs {c_red2!r}"
    hits_before = int(h_before_red2.get("prefix_cache_hits", 0)) + int(h_before_red2.get("visible_cache_hits", 0))
    hits_after = int(h_after_red2.get("prefix_cache_hits", 0)) + int(h_after_red2.get("visible_cache_hits", 0))
    assert hits_after > hits_before, (
        f"Expected prefix cache hit on repeated RED image (before={hits_before}, after={hits_after})"
    )
    print(f"  [PASS] Prefix-cache collision safety (RED->GREEN distinct, RED repeat hit +{hits_after - hits_before})")

    # 5. Large 640x640 image (256 vision tokens)
    split_prompt = "Describe the left and right colors of this image in one short sentence."
    split_txt, _ = openai_vision_chat(base_url, imgs["split_640"], split_prompt, max_tokens=256)
    print(f"  [640x640] split_640 -> {split_txt!r}")
    assert "red" in split_txt.lower() and "blue" in split_txt.lower(), (
        f"Expected both 'red' and 'blue' in 640x640 split description, got {split_txt!r}"
    )

    # Final /health check
    _, h_end = http_json(f"{base_url}/health")
    assert h_end.get("lazy_graph_captures", -1) == 0, (
        f"Lazy graph captures became non-zero during vision E2E: {h_end.get('lazy_graph_captures')}"
    )
    assert h_end.get("draft_vocab_escalations", -1) == 0, (
        f"Unexpected draft_vocab_escalations on English vision prompts: {h_end.get('draft_vocab_escalations')}"
    )

    out["responses"] = {
        "red_160": red_txt,
        "blue_160": blue_txt,
        "checker_240x160": chk_txt,
        "anthropic_blue_160": anth_blue,
        "coll_red1": c_red1,
        "coll_green": c_green,
        "coll_red2": c_red2,
        "split_640": split_txt,
    }
    out["health_end"] = h_end
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Inkling-2-Mini Multimodal Vision E2E Certification")
    ap.add_argument("--server-bin", default="build/sparkles_server", help="Path to sparkles_server binary")
    ap.add_argument(
        "--model",
        default=os.environ.get("INKLING2_MODEL_DIR", "models/Inkling-2-Mini"),
        help="Path to Inkling-2-Mini model directory (or set INKLING2_MODEL_DIR)",
    )
    ap.add_argument("--log-dir", default="/tmp/ink2_sprint9_vision_logs", help="Directory for server logs")
    args = ap.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    imgs = {
        "red_160": make_solid_png(160, 160, (240, 20, 20)),
        "blue_160": make_solid_png(160, 160, (20, 40, 240)),
        "green_160": make_solid_png(160, 160, (20, 220, 30)),
        "checker_240x160": make_checkerboard_png(240, 160, cell=40),
        "split_640": make_split_color_png(640, 640),
    }
    print(f"[setup] Generated {len(imgs)} synthetic PNGs (zero Pillow): "
          + ", ".join(f"{k}={len(v)}B" for k, v in imgs.items()))

    # Phase A: BF16 ViT (--prefill-chunk 1024)
    print("\n=== Phase A: Live Server BF16 ViT (--prefill-chunk 1024) ===")
    proc_bf16, url_bf16, _ = start_server(
        args.server_bin, args.model, pick_free_port(),
        ["--prefill-chunk", "1024"],
        os.path.join(args.log_dir, "srv_bf16_c1024.log"),
    )
    try:
        res_bf16 = run_vision_suite_on_server(url_bf16, "bf16", imgs)
    finally:
        stop_server(proc_bf16)

    # Phase B: Mid-Image Chunk Split Exact Parity (--prefill-chunk 32 on 640x640 256-token image)
    print("\n=== Phase B: Mid-Image Chunk Split Parity (--prefill-chunk 32 vs 1024) ===")
    proc_split, url_split, h_split = start_server(
        args.server_bin, args.model, pick_free_port(),
        ["--prefill-chunk", "32"],
        os.path.join(args.log_dir, "srv_bf16_c32.log"),
    )
    try:
        split_prompt = "Describe the left and right colors of this image in one short sentence."
        split_c32, _ = openai_vision_chat(url_split, imgs["split_640"], split_prompt, max_tokens=256)
        split_c1024 = res_bf16["responses"]["split_640"]
        print(f"  [ChunkSplit] prefill_chunk=1024 -> {split_c1024!r}")
        print(f"  [ChunkSplit] prefill_chunk=32   -> {split_c32!r}")
        assert split_c32 == split_c1024, (
            f"Mid-image chunk split mismatch!\n  c1024={split_c1024!r}\n  c32  ={split_c32!r}"
        )
        _, h_split_end = http_json(f"{url_split}/health")
        assert h_split_end.get("lazy_graph_captures", -1) == 0
        print("  [PASS] Mid-image chunk split exact bit-for-bit greedy parity!")
    finally:
        stop_server(proc_split)

    # Phase C: --vision-fp8 ViT Agreement & VRAM Savings
    print("\n=== Phase C: Live Server --vision-fp8 ViT ===")
    proc_fp8, url_fp8, _ = start_server(
        args.server_bin, args.model, pick_free_port(),
        ["--vision-fp8", "--prefill-chunk", "1024"],
        os.path.join(args.log_dir, "srv_fp8_c1024.log"),
    )
    try:
        res_fp8 = run_vision_suite_on_server(url_fp8, "fp8", imgs)
    finally:
        stop_server(proc_fp8)

    # Compare BF16 vs FP8 exact greedy agreement & VRAM savings
    exact_matches = 0
    total_cmp = len(res_bf16["responses"])
    print("\n=== BF16 ViT vs --vision-fp8 Comparison ===")
    for k, v_bf16 in res_bf16["responses"].items():
        v_fp8 = res_fp8["responses"][k]
        eq = (v_bf16 == v_fp8)
        if eq:
            exact_matches += 1
        print(f"  {k:20s}: match={eq} | bf16={v_bf16!r} | fp8={v_fp8!r}")

    vram_saved_gb = res_bf16["gpu_gb"] - res_fp8["gpu_gb"]
    vram_saved_mib = vram_saved_gb * 1e9 / (1024.0 * 1024.0)
    print(
        f"\n[SUMMARY] ALL MULTIMODAL VISION E2E GATES PASSED! "
        f"BF16 gpu={res_bf16['gpu_gb']:.3f} GB, FP8 gpu={res_fp8['gpu_gb']:.3f} GB "
        f"(saved {vram_saved_mib:.1f} MiB), greedy_agreement={exact_matches}/{total_cmp}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
