#!/usr/bin/env python3
"""
End-to-End Multimodal Vision Serving Certification Suite for Muse-Glimmer-1.5-30B (`--arch glimmer`).

Zero external dependencies (pure Python stdlib PNG + Baseline JPEG encoders).
Tests live `build/sparkles_server --arch glimmer` across:
  1. `/health` verification (`vision_enabled == true`, `lazy_graph_captures == 0`).
  2. OpenAI `POST /v1/chat/completions` with base64 PNG & JPEG data URIs:
       - Solid RED (224x224 PNG), solid BLUE (224x224 PNG), solid YELLOW (224x224 Baseline JPEG)
       - Non-square high-contrast checkerboard (336x224 PNG — exercises `use_ij_pos_encoding: true`)
       - Bold crisp pixel-font OCR banner ("42", 280x112 PNG)
       - Split RED/BLUE (560x560 PNG — 400 merged visual tokens)
  3. Prefix-cache collision safety & reuse:
       - Identical-geometry 224x224 RED -> GREEN -> RED with the exact same prompt
         (verifies no collision between RED and GREEN + clean prefix cache hit on repeated RED).
  4. Text-only non-regression on the same vision-enabled server.
  5. Clean `SIGTERM` teardown.

Also provides `--self-test` for strictly CPU-only validation of synthetic image encoders,
smart_resize geometry math, and request/response verification helpers without launching a GPU server.
"""
from __future__ import annotations

import argparse
import base64
import itertools
import json
import math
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


# ============================================================================
# 1. Zero-Dependency Synthetic Image Generators (PNG + Baseline JPEG)
# ============================================================================


def make_png_rgb(width: int, height: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    """Encode an 8-bit RGB PNG using only Python stdlib struct + zlib."""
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
    row = bytes([0]) + bytes([r & 0xFF, g & 0xFF, b & 0xFF]) * width
    raw = row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_checkerboard_png(width: int, height: int, cell: int = 28) -> bytes:
    return make_png_rgb(
        width,
        height,
        lambda x, y: (245, 245, 245) if (((x // cell) + (y // cell)) % 2 == 0) else (15, 15, 15),
    )


def make_split_color_png(width: int, height: int) -> bytes:
    """Left half bright red, right half bright blue."""
    half = width // 2
    return make_png_rgb(
        width,
        height,
        lambda x, y: (235, 25, 25) if x < half else (25, 45, 235),
    )


# 5x7 crisp bitmap font for OCR test ("42")
_FONT_5X7: dict[str, list[str]] = {
    "4": [
        "...#.",
        "..##.",
        ".#.#.",
        "#..#.",
        "#####",
        "...#.",
        "...#.",
    ],
    "2": [
        ".###.",
        "#...#",
        "....#",
        "..##.",
        ".#...",
        "#....",
        "#####",
    ],
}


def make_ocr_banner_png(text: str = "42", scale: int = 10, pad: int = 21) -> bytes:
    """Render bold black digits on a crisp white background (28-aligned)."""
    glyph_w = 5 * scale
    glyph_h = 7 * scale
    spacing = 2 * scale
    raw_w = 2 * pad + len(text) * glyph_w + max(0, len(text) - 1) * spacing
    raw_h = 2 * pad + glyph_h
    width = ((raw_w + 27) // 28) * 28
    height = ((raw_h + 27) // 28) * 28
    x_off = (width - (len(text) * glyph_w + max(0, len(text) - 1) * spacing)) // 2
    y_off = (height - glyph_h) // 2

    def pixel(x: int, y: int) -> tuple[int, int, int]:
        ry = y - y_off
        if 0 <= ry < glyph_h:
            gy = ry // scale
            cx = x_off
            for ch in text:
                glyph = _FONT_5X7.get(ch)
                if glyph is not None and cx <= x < cx + glyph_w:
                    gx = (x - cx) // scale
                    if glyph[gy][gx] == "#":
                        return (10, 10, 10)
                cx += glyph_w + spacing
        return (250, 250, 250)

    return make_png_rgb(width, height, pixel)


def make_solid_jpeg(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Encode a valid ITU-T T.81 Baseline 4:4:4 JPEG for a solid RGB color using only stdlib."""
    assert width > 0 and height > 0 and (width % 8 == 0) and (height % 8 == 0)
    r, g, b = rgb
    y_val = max(0.0, min(255.0, 0.299 * r + 0.587 * g + 0.114 * b))
    cb_val = max(0.0, min(255.0, 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b))
    cr_val = max(0.0, min(255.0, 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b))

    # Quantization value = 1 for all 64 coefficients -> exact DC = round(8 * (level - 128))
    dqt = b"\xFF\xDB" + struct.pack(">HB", 67, 0) + bytes([1] * 64)
    sof0 = (
        b"\xFF\xC0"
        + struct.pack(">HBHHB", 17, 8, height, width, 3)
        + bytes([1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0])
    )

    # Minimal canonical DC Huffman table (symbols 0..11, 4-bit codes 0000..1011)
    dc_bits = [0, 0, 0, 12] + [0] * 12
    dc_vals = list(range(12))
    dht_dc = b"\xFF\xC4" + struct.pack(">HB", 2 + 1 + 16 + len(dc_vals), 0x00) + bytes(dc_bits) + bytes(dc_vals)

    # Minimal AC Huffman table (only EOB=0x00 with 1-bit code 0)
    ac_bits = [1] + [0] * 15
    ac_vals = [0x00]
    dht_ac = b"\xFF\xC4" + struct.pack(">HB", 2 + 1 + 16 + len(ac_vals), 0x10) + bytes(ac_bits) + bytes(ac_vals)

    sos = b"\xFF\xDA" + struct.pack(">HB", 12, 3) + bytes([1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0])

    # Bit writer with JPEG 0xFF byte stuffing
    out_scan = bytearray()
    bitbuf = 0
    bitlen = 0

    def emit_bits(val: int, nbits: int) -> None:
        nonlocal bitbuf, bitlen
        bitbuf = (bitbuf << nbits) | (val & ((1 << nbits) - 1))
        bitlen += nbits
        while bitlen >= 8:
            bitlen -= 8
            byte = (bitbuf >> bitlen) & 0xFF
            out_scan.append(byte)
            if byte == 0xFF:
                out_scan.append(0x00)

    def encode_dc(diff: int) -> None:
        if diff == 0:
            emit_bits(0, 4)  # symbol 0
            return
        mag = abs(diff)
        cat = mag.bit_length()
        emit_bits(cat, 4)  # symbol = cat
        bits = diff if diff > 0 else ((1 << cat) - 1 + diff)
        emit_bits(bits, cat)

    dc_targets = [
        int(round((y_val - 128.0) * 8.0)),
        int(round((cb_val - 128.0) * 8.0)),
        int(round((cr_val - 128.0) * 8.0)),
    ]
    prev_dc = [0, 0, 0]
    num_mcus = (width // 8) * (height // 8)
    for _ in range(num_mcus):
        for comp in range(3):
            diff = dc_targets[comp] - prev_dc[comp]
            prev_dc[comp] = dc_targets[comp]
            encode_dc(diff)
            emit_bits(0, 1)  # AC EOB (1-bit code '0')

    if bitlen > 0:
        pad_bits = 8 - bitlen
        emit_bits((1 << pad_bits) - 1, pad_bits)

    return b"\xFF\xD8" + dqt + sof0 + dht_dc + dht_ac + sos + bytes(out_scan) + b"\xFF\xD9"


# ============================================================================
# 2. Exact Muse-Glimmer-1.5 Smart Resize Reference (for --self-test)
# ============================================================================


def smart_resize_ref(height: int, width: int, factor: int = 28, max_tokens: int = 4096) -> tuple[int, int]:
    ideal_h = height / factor
    ideal_w = width / factor
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = sorted(
        {
            (ph, pw)
            for ph, pw in itertools.product(
                [math.floor(ideal_h), math.ceil(ideal_h)],
                [math.floor(ideal_w), math.ceil(ideal_w)],
            )
            if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
        }
    )
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    ph, pw = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return ph * factor, pw * factor


# ============================================================================
# 3. HTTP & Server Lifecycle Helpers
# ============================================================================


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, headers=req_headers, method="POST" if data is not None else "GET"
    )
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


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> dict[str, Any]:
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
        "--arch", "glimmer",
        "--model", model_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-batch", "4",
        "--max-ctx", "8192",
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
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-2500:]
        print(f"Server startup failed. Log tail ({log_path}):\n{tail}", file=sys.stderr)
        raise


def build_openai_vision_payload(
    image_bytes: bytes,
    mime_type: str,
    prompt: str,
    max_tokens: int = 128,
    model_name: str = "Muse-Glimmer-1.5-30B",
) -> dict[str, Any]:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }


def build_openai_text_payload(
    prompt: str,
    max_tokens: int = 64,
    model_name: str = "Muse-Glimmer-1.5-30B",
) -> dict[str, Any]:
    return {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "off",
        "messages": [{"role": "user", "content": prompt}],
    }


def openai_vision_chat(
    base_url: str,
    image_bytes: bytes,
    mime_type: str,
    prompt: str,
    max_tokens: int = 128,
) -> tuple[str, dict[str, Any]]:
    payload = build_openai_vision_payload(image_bytes, mime_type, prompt, max_tokens=max_tokens)
    code, resp = http_json(f"{base_url}/v1/chat/completions", payload)
    if code != 200:
        raise AssertionError(f"OpenAI /v1/chat/completions returned HTTP {code}: {resp}")
    content = resp["choices"][0]["message"].get("content", "")
    return content.strip(), resp


def openai_text_chat(
    base_url: str,
    prompt: str,
    max_tokens: int = 64,
) -> tuple[str, dict[str, Any]]:
    payload = build_openai_text_payload(prompt, max_tokens=max_tokens)
    code, resp = http_json(f"{base_url}/v1/chat/completions", payload)
    if code != 200:
        raise AssertionError(f"OpenAI text /v1/chat/completions returned HTTP {code}: {resp}")
    content = resp["choices"][0]["message"].get("content", "")
    return content.strip(), resp


# ============================================================================
# 4. Self-Test (CPU-Only, Zero GPU / Zero Server Required)
# ============================================================================


def run_self_test() -> int:
    print("[self-test] Validating synthetic PNG/JPEG encoders, smart_resize math, and payload builders...")

    # 1. PNG encoder validation
    red_png = make_solid_png(224, 224, (235, 25, 25))
    blue_png = make_solid_png(224, 224, (25, 45, 235))
    green_png = make_solid_png(224, 224, (25, 220, 35))
    chk_png = make_checkerboard_png(336, 224, cell=28)
    ocr_png = make_ocr_banner_png("42")
    split_png = make_split_color_png(560, 560)
    for name, raw in [
        ("red_png", red_png),
        ("blue_png", blue_png),
        ("green_png", green_png),
        ("chk_png", chk_png),
        ("ocr_png", ocr_png),
        ("split_png", split_png),
    ]:
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{name}: bad PNG signature"
        assert raw[-12:] == b"\x00\x00\x00\x00IEND\xaeB`\x82", f"{name}: bad PNG IEND trailer"
    assert red_png != blue_png and blue_png != green_png

    # Verify IHDR dimensions of OCR banner are multiples of 28
    ocr_w, ocr_h = struct.unpack(">II", ocr_png[16:24])
    assert ocr_w % 28 == 0 and ocr_h % 28 == 0 and ocr_w > 0 and ocr_h > 0, (
        f"OCR banner dims not 28-aligned: {ocr_w}x{ocr_h}"
    )

    # 2. Baseline JPEG encoder validation
    yellow_jpg = make_solid_jpeg(224, 224, (245, 225, 20))
    assert yellow_jpg[:2] == b"\xFF\xD8", "bad JPEG SOI marker"
    assert yellow_jpg[-2:] == b"\xFF\xD9", "bad JPEG EOI marker"
    assert b"\xFF\xC0" in yellow_jpg and b"\xFF\xDA" in yellow_jpg, "missing SOF0 or SOS in JPEG"

    # 3. Muse-Glimmer-1.5 smart_resize invariants
    cases = [
        (224, 224, 224, 224),
        (336, 224, 336, 224),
        (10, 10, 28, 28),
        (1000, 500, 1008, 504),
        (4000, 4000, 1792, 1792),  # 64*64 = 4096 max_image_tokens
        (6000, 3000, 2520, 1260),  # 90*45 = 4050 <= 4096
    ]
    for h, w, exp_h, exp_w in cases:
        rh, rw = smart_resize_ref(h, w, factor=28, max_tokens=4096)
        assert rh % 28 == 0 and rw % 28 == 0
        assert (rh // 28) * (rw // 28) <= 4096
        assert (rh, rw) == (exp_h, exp_w), f"smart_resize({h},{w}) -> {(rh, rw)}, expected {(exp_h, exp_w)}"

    # 4. Payload builder validation
    p_png = build_openai_vision_payload(red_png, "image/png", "Describe color.")
    p_jpg = build_openai_vision_payload(yellow_jpg, "image/jpeg", "Describe color.")
    p_txt = build_openai_text_payload("What is 2 + 2?")
    assert p_png["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert p_jpg["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert p_txt["messages"][0]["content"] == "What is 2 + 2?"

    print(
        f"[self-test] PASS: PNG ({len(red_png)}B..{len(split_png)}B), "
        f"JPEG ({len(yellow_jpg)}B), OCR ({ocr_w}x{ocr_h}), smart_resize ({len(cases)} cases)."
    )
    return 0


# ============================================================================
# 5. Live Multimodal Serving E2E Suite
# ============================================================================


def run_live_suite(base_url: str) -> dict[str, Any]:
    imgs = {
        "red_224_png": make_solid_png(224, 224, (235, 25, 25)),
        "blue_224_png": make_solid_png(224, 224, (25, 45, 235)),
        "green_224_png": make_solid_png(224, 224, (25, 220, 35)),
        "yellow_224_jpg": make_solid_jpeg(224, 224, (245, 225, 20)),
        "checker_336x224_png": make_checkerboard_png(336, 224, cell=28),
        "ocr_42_png": make_ocr_banner_png("42"),
        "split_560_png": make_split_color_png(560, 560),
    }

    # 1. /health verification
    code, h0 = http_json(f"{base_url}/health")
    assert code == 200, f"/health returned {code}"
    assert h0.get("vision_enabled") is True, f"Expected vision_enabled=true in /health, got {h0}"
    assert h0.get("lazy_graph_captures", -1) == 0, f"Expected lazy_graph_captures==0, got {h0}"
    print(f"  [PASS] /health: vision_enabled={h0.get('vision_enabled')} "
          f"weight_format={h0.get('weight_format')} lazy_graph_captures={h0.get('lazy_graph_captures')}")

    # 2. Color recognition (PNG + JPEG)
    color_prompt = "What is the single dominant color in this image? Answer in one word."
    red_txt, _ = openai_vision_chat(base_url, imgs["red_224_png"], "image/png", color_prompt)
    blue_txt, _ = openai_vision_chat(base_url, imgs["blue_224_png"], "image/png", color_prompt)
    yellow_txt, _ = openai_vision_chat(base_url, imgs["yellow_224_jpg"], "image/jpeg", color_prompt)
    print(f"  [Color] red_png={red_txt!r} blue_png={blue_txt!r} yellow_jpg={yellow_txt!r}")
    assert "red" in red_txt.lower(), f"Expected 'red', got {red_txt!r}"
    assert "blue" in blue_txt.lower(), f"Expected 'blue', got {blue_txt!r}"
    assert any(k in yellow_txt.lower() for k in ("yellow", "gold")), (
        f"Expected 'yellow' for JPEG image, got {yellow_txt!r}"
    )
    print("  [PASS] PNG & JPEG solid color recognition")

    # 3. Non-square checkerboard (exercises use_ij_pos_encoding: true) & split color
    chk_txt, _ = openai_vision_chat(
        base_url,
        imgs["checker_336x224_png"],
        "image/png",
        "What visual pattern is shown in this image? Answer in one short sentence.",
    )
    split_txt, _ = openai_vision_chat(
        base_url,
        imgs["split_560_png"],
        "image/png",
        "Describe the left and right colors of this image in one short sentence.",
    )
    print(f"  [Pattern] checker_336x224={chk_txt!r}")
    print(f"  [Split]   split_560={split_txt!r}")
    assert any(k in chk_txt.lower() for k in ("checker", "checkered", "grid", "square", "black", "white", "chess")), (
        f"Unexpected checkerboard output: {chk_txt!r}"
    )
    assert "red" in split_txt.lower() and "blue" in split_txt.lower(), (
        f"Expected both 'red' and 'blue' in split_560 output, got {split_txt!r}"
    )
    print("  [PASS] Non-square checkerboard & 560x560 split-color recognition")

    # 4. Crisp pixel-font OCR verification ("42")
    ocr_txt, _ = openai_vision_chat(
        base_url,
        imgs["ocr_42_png"],
        "image/png",
        "Read the number written in this image. Reply with only the digits.",
    )
    print(f"  [OCR] ocr_42={ocr_txt!r}")
    assert "42" in ocr_txt, f"Expected '42' in OCR output, got {ocr_txt!r}"
    print("  [PASS] OCR digit reading ('42')")

    # 5. Prefix-cache collision safety & reuse (identical geometry RED -> GREEN -> RED)
    coll_prompt = "Identify the single solid background color of this image in one word."
    c_red1, _ = openai_vision_chat(base_url, imgs["red_224_png"], "image/png", coll_prompt)
    c_green, _ = openai_vision_chat(base_url, imgs["green_224_png"], "image/png", coll_prompt)
    _, h_before_repeat = http_json(f"{base_url}/health")
    c_red2, _ = openai_vision_chat(base_url, imgs["red_224_png"], "image/png", coll_prompt)
    _, h_after_repeat = http_json(f"{base_url}/health")
    print(f"  [Cache] red1={c_red1!r} green={c_green!r} red2={c_red2!r}")
    assert "red" in c_red1.lower(), f"Expected 'red' on red1, got {c_red1!r}"
    assert "green" in c_green.lower() and "red" not in c_green.lower(), (
        f"Prefix-cache collision detected! GREEN returned {c_green!r}"
    )
    assert c_red2 == c_red1, f"Repeated RED drifted: {c_red1!r} vs {c_red2!r}"
    hits_before = int(h_before_repeat.get("prefix_cache_hits", 0)) + int(h_before_repeat.get("visible_cache_hits", 0))
    hits_after = int(h_after_repeat.get("prefix_cache_hits", 0)) + int(h_after_repeat.get("visible_cache_hits", 0))
    assert hits_after > hits_before, (
        f"Expected prefix cache hit on repeated RED (before={hits_before}, after={hits_after})"
    )
    print(f"  [PASS] Prefix-cache collision safety & reuse (+{hits_after - hits_before} hit)")

    # 6. Text-only non-regression on the same vision-enabled server
    txt_reply, _ = openai_text_chat(base_url, "What is 17 + 25? Reply with just the number.")
    print(f"  [TextNonReg] 17+25 -> {txt_reply!r}")
    assert "42" in txt_reply, f"Expected '42' on text-only non-regression prompt, got {txt_reply!r}"
    print("  [PASS] Text-only non-regression")

    _, h_end = http_json(f"{base_url}/health")
    assert h_end.get("lazy_graph_captures", -1) == 0, (
        f"Lazy graph captures became non-zero during vision E2E: {h_end.get('lazy_graph_captures')}"
    )
    return {
        "red_224_png": red_txt,
        "blue_224_png": blue_txt,
        "yellow_224_jpg": yellow_txt,
        "checker_336x224_png": chk_txt,
        "split_560_png": split_txt,
        "ocr_42_png": ocr_txt,
        "text_non_reg": txt_reply,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B Multimodal Vision E2E Test Suite")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only self-test without launching server")
    ap.add_argument("--server-bin", default="build/sparkles_server", help="Path to sparkles_server binary")
    ap.add_argument(
        "--model",
        default=os.environ.get("GLIMMER_MODEL_DIR", ""),
        help="Path to Muse-Glimmer-1.5-30B model directory (or set GLIMMER_MODEL_DIR)",
    )
    ap.add_argument("--base-url", default="", help="Optional already-running server base URL")
    ap.add_argument("--log-dir", default="/tmp/glimmer_vision_e2e_logs", help="Directory for server logs")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.base_url:
        print(f"=== Running Muse-Glimmer Vision E2E against {args.base_url} ===")
        run_live_suite(args.base_url.rstrip("/"))
        print("\n[SUMMARY] ALL MUSE-GLIMMER MULTIMODAL VISION E2E GATES PASSED!")
        return 0

    if not args.model:
        print("Error: --model <path> (or GLIMMER_MODEL_DIR) is required for live server E2E.", file=sys.stderr)
        return 2

    os.makedirs(args.log_dir, exist_ok=True)
    port = pick_free_port()
    log_path = os.path.join(args.log_dir, f"glimmer_vision_e2e_{port}.log")
    print(f"=== Launching {args.server_bin} --arch glimmer on 127.0.0.1:{port} ===")
    proc, base_url, _ = start_server(args.server_bin, args.model, port, [], log_path)
    try:
        run_live_suite(base_url)
    finally:
        stop_server(proc)

    print("\n[SUMMARY] ALL MUSE-GLIMMER MULTIMODAL VISION E2E GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
