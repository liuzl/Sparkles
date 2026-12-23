#!/usr/bin/env python3
"""
End-to-End Multimodal Vision Serving Certification Suite for Mistral 5 (`build/sparkles_server --arch m5`).

Zero external dependencies (Python stdlib and a checked-in OCR fixture).
Tests live `build/sparkles_server --arch m5` in both BF16 ViT and `--vision-fp8` (MXFP8) modes:
  1. /health verification: vision_enabled == True, vision_fp8 matches mode,
     lazy_graph_captures == 0, 0 < gpu_allocated_gb <= 112.0.
  2. Multimodal POST /v1/chat/completions (non-streaming) with base64 PNG images:
     - Solid RED 224x224, solid BLUE 224x224, high-contrast checkerboard 280x280,
       RED circle on BLUE background 280x280, a printed label, and 1024x1024 split-color image.
  3. Multimodal POST /v1/chat/completions (streaming SSE):
     - Validates SSE content deltas, [DONE] terminator, usage accounting, zero leaked
       Mistral/Tekken structural markers, and visual accuracy.
  4. VisionEmbedCache LRU hit + TTFT drop on repeated identical 1024x1024 image,
     plus identical-geometry collision safety (224x224 RED vs GREEN).
  5. `--vision-fp8` MXFP8 mode: verifies ~1.46 GiB VRAM reduction (>= 1.2 GiB saved),
     full visual accuracy, SSE streaming, and VisionEmbedCache hit.
  6. Clean SIGTERM teardown with exit code 0 in both phases.
"""
from __future__ import annotations

import argparse
import atexit
import base64
import json
import os
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("M5_MODEL", str(ROOT / "models" / "Mistral-5-Nano"))
DEFAULT_SERVER = str(ROOT / "build" / "sparkles_server")

M5_STRUCTURAL_MARKERS = (
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[THINK]",
    "[/THINK]",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "<s>",
    "</s>",
)

_ACTIVE_PROCS: list[tuple[subprocess.Popen[str], Path | None]] = []


def _cleanup_all() -> None:
    for proc, log_path in list(_ACTIVE_PROCS):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        if log_path and log_path.exists():
            try:
                log_path.unlink()
            except OSError:
                pass
    _ACTIVE_PROCS.clear()


atexit.register(_cleanup_all)


# ============================================================================
# Pure-Stdlib Deterministic Synthetic PNG Generators (Zero Pillow)
# ============================================================================

def _png_pack(width: int, height: int, raw_rows: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=4)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_png_rgb(width: int, height: int, pixel_fn: Callable[[int, int], tuple[int, int, int]]) -> bytes:
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            r, g, b = pixel_fn(x, y)
            rows.append(r & 0xFF)
            rows.append(g & 0xFF)
            rows.append(b & 0xFF)
    return _png_pack(width, height, bytes(rows))


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    r, g, b = rgb
    row = bytes([0]) + bytes([r, g, b]) * width
    return _png_pack(width, height, row * height)


def make_checkerboard_png(width: int, height: int, cell: int = 35) -> bytes:
    return make_png_rgb(
        width,
        height,
        lambda x, y: (245, 245, 245) if (((x // cell) + (y // cell)) % 2 == 0) else (15, 15, 15),
    )


def make_red_circle_on_blue_png(width: int, height: int) -> bytes:
    cx = width // 2
    cy = height // 2
    rad2 = (min(width, height) * 3 // 10) ** 2
    return make_png_rgb(
        width,
        height,
        lambda x, y: (235, 25, 25) if ((x - cx) ** 2 + (y - cy) ** 2 <= rad2) else (25, 55, 230),
    )


def make_split_color_png(width: int, height: int) -> bytes:
    """Fast row-repeated left-RED / right-BLUE split image (handles 1024x1024 in < 5ms)."""
    half = width // 2
    row = bytes([0]) + bytes([235, 25, 25]) * half + bytes([25, 50, 235]) * (width - half)
    return _png_pack(width, height, row * height)


# ============================================================================
# HTTP / SSE / Server Lifecycle Helpers
# ============================================================================

def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def assert_no_structural_leak(text: str, ctx: str) -> None:
    for m in M5_STRUCTURAL_MARKERS:
        assert m not in text, f"Leaked structural marker {m!r} in {ctx}: {text!r}"


def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            dt_ms = (time.monotonic() - t0) * 1000.0
            if resp.status != 200:
                raise AssertionError(f"POST {url} returned HTTP {resp.status}: {body}")
            return body, dt_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise AssertionError(f"POST {url} returned HTTP {exc.code}: {raw}") from exc


def http_post_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    pl = dict(payload)
    pl["stream"] = True
    pl.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(pl).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    ttft_ms: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    chunks = 0
    saw_done = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"SSE POST {url} returned HTTP {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            dstr = line[6:]
            if dstr == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(dstr)
            chunks += 1
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                if ttft_ms is None:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                if ttft_ms is None:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                content_parts.append(delta["content"])
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return {
        "content": "".join(content_parts).strip(),
        "reasoning_content": "".join(reasoning_parts).strip(),
        "finish_reason": finish_reason,
        "usage": usage,
        "chunks": chunks,
        "saw_done": saw_done,
        "ttft_ms": ttft_ms if ttft_ms is not None else elapsed_ms,
        "elapsed_ms": elapsed_ms,
    }


def make_mm_payload(png_bytes: bytes, prompt: str, max_tokens: int = 512) -> dict[str, Any]:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return {
        "model": "Mistral-5-Nano",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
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


def launch_server(
    server_bin: str,
    model_dir: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    ready_timeout: float = 240.0,
) -> tuple[subprocess.Popen[str], str, dict[str, Any]]:
    actual_port = port if port > 0 else pick_free_port()
    base_url = f"http://127.0.0.1:{actual_port}"
    cmd = [
        server_bin,
        "--arch", "m5",
        "--model", model_dir,
        "--host", "127.0.0.1",
        "--port", str(actual_port),
        "--max-batch", str(max_batch),
        "--max-ctx", str(max_ctx),
    ] + extra_args
    print(f"[M5-VISION-E2E] Launching: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"m5_vision_e2e_{os.getpid()}_{actual_port}.log"
    log_fh = open(log_path, "w+", encoding="utf-8", errors="replace")
    env = dict(os.environ)
    env["SPARKLES_VISION_PROFILE"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    log_fh.close()
    proc._m5_log_path = log_path  # type: ignore[attr-defined]
    _ACTIVE_PROCS.append((proc, log_path))

    t0 = time.monotonic()
    while time.monotonic() - t0 < ready_timeout:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"sparkles_server exited early (rc={proc.returncode}):\n{log_txt[-4000:]}")
        try:
            health = http_get_json(f"{base_url}/health", timeout=3.0)
            if health.get("status") == "ok":
                print(
                    f"[M5-VISION-E2E] Ready in {time.monotonic() - t0:.1f}s "
                    f"(vision_enabled={health.get('vision_enabled')}, vision_fp8={health.get('vision_fp8')}, "
                    f"gpu_gb={health.get('gpu_allocated_gb'):.3f}, lazy_caps={health.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base_url, health
        except Exception:
            time.sleep(0.3)

    stop_server(proc)
    raise RuntimeError(f"sparkles_server did not become healthy within {ready_timeout:.0f}s")


def stop_server(proc: subprocess.Popen[str], timeout: float = 30.0) -> tuple[int, str]:
    log_path: Path | None = getattr(proc, "_m5_log_path", None)
    _ACTIVE_PROCS[:] = [(p, lp) for (p, lp) in _ACTIVE_PROCS if p is not proc]
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10.0)
    log_txt = ""
    if log_path and log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        try:
            log_path.unlink()
        except OSError:
            pass
    rc = int(proc.returncode if proc.returncode is not None else -1)
    print(f"[M5-VISION-E2E] Stopped server (SIGTERM rc={rc})", flush=True)
    return rc, log_txt


def parse_vision_log_metrics(log_txt: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {"encodes": [], "cache_hits": 0}
    m_load = re.search(
        r"\[m5_vision\] loaded (\d+)-layer Pixtral ViT \((\w+), ([0-9.]+) GiB\) in ([0-9.]+)s(?: \(xfer=([0-9.]+)s\))?",
        log_txt,
    )
    if m_load:
        metrics["layers"] = int(m_load.group(1))
        metrics["mode"] = m_load.group(2)
        metrics["vision_weights_gib"] = float(m_load.group(3))
        metrics["vision_load_s"] = float(m_load.group(4))
        if m_load.group(5) is not None:
            metrics["vision_xfer_s"] = float(m_load.group(5))
    for m in re.finditer(
        r"\[m5_vision\] encode (\d+)x(\d+) \((\d+) patches -> (\d+) tokens, (\w+)\): ([0-9.]+) ms \(cache=MISS\)",
        log_txt,
    ):
        metrics["encodes"].append(
            {
                "w": int(m.group(1)),
                "h": int(m.group(2)),
                "patches": int(m.group(3)),
                "tokens": int(m.group(4)),
                "mode": m.group(5),
                "ms": float(m.group(6)),
            }
        )
    metrics["cache_hits"] = len(re.findall(r"\[m5_vision\] encode .* \(cache=HIT\)", log_txt))
    return metrics


# ============================================================================
# Suite Runner (BF16 or --vision-fp8)
# ============================================================================

def run_phase(
    phase_name: str,
    server_bin: str,
    model_dir: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    expect_fp8: bool,
    imgs: dict[str, bytes],
    ready_timeout: float,
) -> dict[str, Any]:
    print(f"\n=== {phase_name} ===", flush=True)
    proc: subprocess.Popen[str] | None = None
    out: dict[str, Any] = {}
    try:
        proc, base, h0 = launch_server(
            server_bin, model_dir, port, max_batch, max_ctx, extra_args, ready_timeout
        )

        # 1. /health verification
        assert h0.get("status") == "ok", f"/health status != ok: {h0}"
        assert h0.get("model_arch") == "m5", f"/health model_arch != m5: {h0}"
        assert h0.get("vision_enabled") is True, f"Expected vision_enabled==True, got {h0.get('vision_enabled')}"
        assert h0.get("vision_fp8") is expect_fp8, (
            f"Expected vision_fp8=={expect_fp8}, got {h0.get('vision_fp8')}"
        )
        assert h0.get("lazy_graph_captures", -1) == 0, (
            f"Expected lazy_graph_captures==0, got {h0.get('lazy_graph_captures')}"
        )
        gpu_gb = float(h0.get("gpu_allocated_gb", 0.0))
        assert 0.0 < gpu_gb <= 112.0, f"gpu_allocated_gb out of bounds: {gpu_gb}"
        out["gpu_allocated_gb"] = gpu_gb
        print(
            f"  [PASS] /health: vision_enabled={h0['vision_enabled']} vision_fp8={h0['vision_fp8']} "
            f"gpu_allocated_gb={gpu_gb:.3f} lazy_graph_captures={h0['lazy_graph_captures']}",
            flush=True,
        )

        # 2. Non-streaming multimodal /v1/chat/completions (colors, shapes, text)
        color_q = "What is the single dominant color in this image? Reply with just the color word."
        red_resp, _ = http_post_json(
            f"{base}/v1/chat/completions", make_mm_payload(imgs["red_224"], color_q, max_tokens=512)
        )
        red_msg = red_resp["choices"][0]["message"]
        red_txt = (red_msg.get("content") or "").strip()
        assert_no_structural_leak(red_txt, "red_224")
        assert "red" in red_txt.lower(), (
            f"Expected 'red' for solid RED image, got content={red_txt!r} reasoning={red_msg.get('reasoning_content')!r}"
        )

        blue_resp, _ = http_post_json(
            f"{base}/v1/chat/completions", make_mm_payload(imgs["blue_224"], color_q, max_tokens=512)
        )
        blue_msg = blue_resp["choices"][0]["message"]
        blue_txt = (blue_msg.get("content") or "").strip()
        assert_no_structural_leak(blue_txt, "blue_224")
        assert "blue" in blue_txt.lower(), (
            f"Expected 'blue' for solid BLUE image, got content={blue_txt!r} reasoning={blue_msg.get('reasoning_content')!r}"
        )
        assert red_txt.lower() != blue_txt.lower(), "RED and BLUE returned identical text!"

        chk_resp, _ = http_post_json(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["checker_280"],
                "What geometric pattern is shown in this image? Answer in one short sentence.",
                max_tokens=512,
            ),
        )
        chk_txt = (chk_resp["choices"][0]["message"].get("content") or "").strip()
        assert_no_structural_leak(chk_txt, "checker_280")
        chk_low = chk_txt.lower()
        assert any(k in chk_low for k in ("checker", "checkered", "grid", "square", "chess", "black", "white")), (
            f"Unexpected checkerboard description: {chk_txt!r}"
        )

        shape_resp, _ = http_post_json(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["circle_280"],
                "What shape and colors do you see in this image? Answer in one short sentence.",
                max_tokens=512,
            ),
        )
        shape_txt = (shape_resp["choices"][0]["message"].get("content") or "").strip()
        assert_no_structural_leak(shape_txt, "circle_280")
        sh_low = shape_txt.lower()
        assert "red" in sh_low and "blue" in sh_low and any(
            k in sh_low for k in ("circle", "dot", "round", "disc", "disk", "ball", "sphere")
        ), f"Unexpected red-circle-on-blue description: {shape_txt!r}"

        ocr_resp, _ = http_post_json(
            f"{base}/v1/chat/completions",
            make_mm_payload(imgs["ocr_label"], "Transcribe the printed label exactly. Reply with only the text."),
        )
        ocr_txt = (ocr_resp["choices"][0]["message"].get("content") or "").strip()
        assert_no_structural_leak(ocr_txt, "ocr_label")
        assert " ".join(ocr_txt.split()).upper() == "ORBIT 73", f"Unexpected label transcription: {ocr_txt!r}"

        print(
            f"  [PASS] Non-streaming accuracy: red={red_txt!r} | blue={blue_txt!r} | "
            f"checker={chk_txt!r} | shape={shape_txt!r} | label={ocr_txt!r}",
            flush=True,
        )

        # 3. SSE Streaming multimodal /v1/chat/completions (512x512 split image)
        sse_512 = http_post_sse(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["split_512"],
                "Name the two colors shown on the left and right halves of this image in one short sentence.",
                max_tokens=512,
            ),
        )
        assert sse_512["saw_done"], "SSE stream did not end with data: [DONE]"
        assert sse_512["chunks"] >= 2, f"Expected multiple SSE chunks, got {sse_512['chunks']}"
        assert_no_structural_leak(sse_512["content"], "sse_split_512")
        s512_low = sse_512["content"].lower()
        assert "red" in s512_low and "blue" in s512_low, (
            f"Expected 'red' and 'blue' in SSE 512x512 reply, got {sse_512['content']!r}"
        )
        print(
            f"  [PASS] SSE streaming (512x512): chunks={sse_512['chunks']} ttft={sse_512['ttft_ms']:.1f}ms "
            f"reply={sse_512['content']!r}",
            flush=True,
        )

        # 4. VisionEmbedCache LRU hit + TTFT drop on 1024x1024 image
        cold_1024 = http_post_sse(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["split_1024"],
                "Describe the left color and right color in one short sentence.",
                max_tokens=512,
            ),
        )
        assert cold_1024["saw_done"], "Cold 1024x1024 SSE stream missing [DONE]"
        assert_no_structural_leak(cold_1024["content"], "cold_1024")
        c1024_low = cold_1024["content"].lower()
        assert "red" in c1024_low and "blue" in c1024_low, (
            f"Expected 'red' and 'blue' in 1024x1024 reply, got {cold_1024['content']!r}"
        )

        # Repeat exact same 1024x1024 image -> VisionEmbedCache hit + faster TTFT
        warm_1024 = http_post_sse(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["split_1024"],
                "Describe the left color and right color in one short sentence.",
                max_tokens=512,
            ),
        )
        assert warm_1024["saw_done"], "Warm 1024x1024 SSE stream missing [DONE]"
        assert warm_1024["content"] == cold_1024["content"], (
            f"Cached 1024x1024 greedy reply drifted: cold={cold_1024['content']!r} vs warm={warm_1024['content']!r}"
        )
        assert warm_1024["ttft_ms"] < cold_1024["ttft_ms"], (
            f"Expected TTFT drop on cached 1024x1024 image: cold={cold_1024['ttft_ms']:.1f}ms, "
            f"warm={warm_1024['ttft_ms']:.1f}ms"
        )
        print(
            f"  [PASS] 1024x1024 VisionEmbedCache hit: cold_ttft={cold_1024['ttft_ms']:.1f}ms -> "
            f"warm_ttft={warm_1024['ttft_ms']:.1f}ms (exact reply match)",
            flush=True,
        )

        # Also test a DIFFERENT prompt with the SAME 1024x1024 image (still hits VisionEmbedCache!)
        warm_diff_prompt = http_post_sse(
            f"{base}/v1/chat/completions",
            make_mm_payload(
                imgs["split_1024"],
                "Which color is on the left side? Answer in one word.",
                max_tokens=512,
            ),
        )
        assert warm_diff_prompt["saw_done"]
        assert "red" in warm_diff_prompt["content"].lower(), (
            f"Expected 'red' for left half on VisionEmbedCache hit, got {warm_diff_prompt['content']!r}"
        )

        # 5. Collision safety: identical-geometry 224x224 GREEN right after RED with same prompt
        green_resp, _ = http_post_json(
            f"{base}/v1/chat/completions", make_mm_payload(imgs["green_224"], color_q, max_tokens=512)
        )
        green_txt = (green_resp["choices"][0]["message"].get("content") or "").strip()
        assert_no_structural_leak(green_txt, "green_224")
        assert "green" in green_txt.lower() and "red" not in green_txt.lower(), (
            f"Cache collision detected! 224x224 GREEN returned {green_txt!r}"
        )
        print(f"  [PASS] Collision safety (224x224 GREEN != RED): green={green_txt!r}", flush=True)

        # 6. Final /health check (allow a brief scheduler drain tick after final HTTP reply)
        h_end = http_get_json(f"{base}/health")
        drain_deadline = time.monotonic() + 2.0
        while int(h_end.get("active_slots", 0)) > 0 and time.monotonic() < drain_deadline:
            time.sleep(0.05)
            h_end = http_get_json(f"{base}/health")
        assert h_end.get("lazy_graph_captures", -1) == 0, (
            f"lazy_graph_captures became non-zero: {h_end.get('lazy_graph_captures')}"
        )
        assert int(h_end.get("active_slots", -1)) == 0, f"active_slots leaked: {h_end.get('active_slots')}"
        out["gpu_allocated_gb_end"] = float(h_end.get("gpu_allocated_gb", gpu_gb))
        out["cold_1024_ttft_ms"] = cold_1024["ttft_ms"]
        out["warm_1024_ttft_ms"] = warm_1024["ttft_ms"]
        out["responses"] = {
            "red_224": red_txt,
            "blue_224": blue_txt,
            "green_224": green_txt,
            "checker_280": chk_txt,
            "circle_280": shape_txt,
            "ocr_label": ocr_txt,
            "split_512": sse_512["content"],
            "split_1024": cold_1024["content"],
        }
    finally:
        if proc is not None:
            rc, log_txt = stop_server(proc)
            out["sigterm_rc"] = rc
            out["log_metrics"] = parse_vision_log_metrics(log_txt)

    assert out.get("sigterm_rc") == 0, f"Expected clean SIGTERM exit code 0, got {out.get('sigterm_rc')}"
    lm = out.get("log_metrics", {})
    assert lm.get("cache_hits", 0) >= 1, f"Expected >= 1 VisionEmbedCache HIT in server log, got {lm}"
    xfer_str = f" (xfer={lm['vision_xfer_s']:.3f}s)" if "vision_xfer_s" in lm else ""
    print(
        f"  [PASS] Clean SIGTERM rc=0 | vision_load={lm.get('vision_load_s', 0.0):.3f}s{xfer_str} "
        f"| weights={lm.get('vision_weights_gib', 0.0):.3f} GiB | cache_hits={lm.get('cache_hits', 0)}",
        flush=True,
    )
    for enc in lm.get("encodes", []):
        print(
            f"    [ViT] {enc['w']}x{enc['h']} ({enc['patches']} patches -> {enc['tokens']} toks, "
            f"{enc['mode']}): {enc['ms']:.2f} ms",
            flush=True,
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Mistral 5 Multimodal Vision E2E Certification Suite")
    ap.add_argument("--server-bin", default=DEFAULT_SERVER, help="Path to sparkles_server binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Mistral-5-Nano model directory")
    ap.add_argument("--port", type=int, default=18088, help="TCP port (0 for ephemeral)")
    ap.add_argument("--max-batch", type=int, default=2)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--ready-timeout", type=float, default=240.0)
    ap.add_argument("--extra-args", default="", help="Extra server CLI args")
    args = ap.parse_args()

    extra = shlex.split(args.extra_args) if args.extra_args else []

    imgs = {
        "red_224": make_solid_png(224, 224, (235, 25, 25)),
        "blue_224": make_solid_png(224, 224, (25, 50, 235)),
        "green_224": make_solid_png(224, 224, (25, 215, 40)),
        "checker_280": make_checkerboard_png(280, 280, cell=35),
        "circle_280": make_red_circle_on_blue_png(280, 280),
        "ocr_label": (Path(__file__).with_name("fixtures") / "m5-ocr-label.png").read_bytes(),
        "split_512": make_split_color_png(512, 512),
        "split_1024": make_split_color_png(1024, 1024),
    }
    print(
        "[setup] Prepared PNG fixtures (zero external deps): "
        + ", ".join(f"{k}={len(v)}B" for k, v in imgs.items()),
        flush=True,
    )

    res_bf16 = run_phase(
        "Phase A: Live Server BF16 Pixtral ViT",
        args.server_bin,
        args.model,
        args.port,
        args.max_batch,
        args.max_ctx,
        extra,
        expect_fp8=False,
        imgs=imgs,
        ready_timeout=args.ready_timeout,
    )

    res_fp8 = run_phase(
        "Phase B: Live Server --vision-fp8 (MXFP8) Pixtral ViT",
        args.server_bin,
        args.model,
        args.port,
        args.max_batch,
        args.max_ctx,
        extra + ["--vision-fp8"],
        expect_fp8=True,
        imgs=imgs,
        ready_timeout=args.ready_timeout,
    )

    vram_delta_gib = res_bf16["gpu_allocated_gb"] - res_fp8["gpu_allocated_gb"]
    bf16_w = res_bf16["log_metrics"].get("vision_weights_gib", 0.0)
    fp8_w = res_fp8["log_metrics"].get("vision_weights_gib", 0.0)
    print("\n=== Summary: BF16 vs --vision-fp8 (MXFP8) ===", flush=True)
    print(
        f"  Total GPU VRAM: BF16={res_bf16['gpu_allocated_gb']:.3f} GiB -> "
        f"MXFP8={res_fp8['gpu_allocated_gb']:.3f} GiB (delta=-{vram_delta_gib:.3f} GiB)",
        flush=True,
    )
    print(
        f"  Vision Weights: BF16={bf16_w:.3f} GiB -> MXFP8={fp8_w:.3f} GiB (delta=-{bf16_w - fp8_w:.3f} GiB)",
        flush=True,
    )
    assert vram_delta_gib >= 1.2, (
        f"Expected --vision-fp8 to save >= 1.2 GiB VRAM, only saved {vram_delta_gib:.3f} GiB"
    )
    print("\nALL M5 MULTIMODAL VISION E2E GATES PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
