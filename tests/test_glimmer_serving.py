#!/usr/bin/env python3
"""
End-to-end live serving certification suite for Muse-Glimmer-1.5-30B
(`build/sparkles_server --arch glimmer --model <path>`).

Certifies:
  1. GET /health, GET /v1/models, GET /stats, POST /tokenize:
     - status == "ok", model_arch == "glimmer", lazy_graph_captures == 0,
       0 < gpu_allocated_gb <= 112.0, paged_kv == True, valid full/swa layer counts.
     - /tokenize works in both raw `prompt` and chat `messages` modes.
  2. POST /v1/chat/completions (non-streaming):
     - Reasoning mode (`reasoning_effort="low"`): separates `reasoning_content` (from `to=self`)
       and `content` (from `to=user`) with zero leaked Glimmer/ATEM structural tokens.
     - Non-thinking mode (`enable_thinking=False`): bypasses `to=self` reasoning cleanly.
  3. POST /v1/chat/completions (streaming SSE):
     - Streamed `reasoning_content` + `content` deltas, `[DONE]` terminator,
       `stream_options.include_usage` accounting, and non-leaking `stop` sequences.
  4. POST /v1/completions (`echo=True`, `logprobs=5`):
     - Exercises chunked prompt logprobs and validates `tokens`, `token_logprobs`,
       `top_logprobs`, and `text_offset` schema and finiteness.
  5. POST /v1/messages (Anthropic Messages API):
     - Non-streaming + streaming named SSE events (`message_start`, `content_block_delta`,
       `message_stop`) with zero leaked control markers.
  6. Prefix cache hit verification:
     - Shared multi-page system prompt yields `cached_tokens > 0`, increments `/health`
       `prefix_cache_hits` and `total_cached_tokens`, and tracks TTFT speedup.
  7. Concurrent `c4` streaming SSE burst:
     - 4 barrier-synchronized concurrent streaming requests complete cleanly.
  8. Tool calling (`<atem:function_calls>`) schema check + streaming + `role="tool"` replay:
     - Validates `finish_reason == "tool_calls"`, `tool_calls[0]` schema, JSON arguments,
       zero leaked `<atem:...>` tags, and multi-turn tool output replay.
  9. Final /health check (`lazy_graph_captures == 0`, `active_slots == 0`) & clean `SIGTERM` exit 0.

Pure-CPU `--self-test` mode validates all payload builders, SSE parsers, and schema validators
without touching any GPU or spawning `sparkles_server`.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("GLIMMER_MODEL", str(ROOT / "models" / "Muse-Glimmer-1.5-30B-NVFP4"))
DEFAULT_SERVER = str(ROOT / "build" / "sparkles_server")

GLIMMER_STRUCTURAL_MARKERS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|eom|>",
    "<|eot|>",
    "<|start|>",
    "<|message|>",
    "<|finetune_right_pad|>",
    "assistant to=self",
    "assistant to=user",
    "assistant to=commentary",
    "<atem:function_calls>",
    "</atem:function_calls>",
    "<atem:invoke",
    "</atem:invoke>",
    "<atem:parameter",
    "</atem:parameter>",
    "<tool_output",
    "</tool_output>",
)

_ACTIVE_PROCS: list[tuple[subprocess.Popen, Path | None]] = []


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


def _install_signal_traps() -> None:
    def _on_signal(signum: int, _frame: Any) -> None:
        _cleanup_all()
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass


atexit.register(_cleanup_all)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def assert_no_structural_leak(text: str, ctx: str) -> None:
    for marker in GLIMMER_STRUCTURAL_MARKERS:
        assert marker not in text, f"Leaked Glimmer/ATEM structural marker {marker!r} in {ctx}: {text!r}"


# ---------------------------------------------------------------------------
# Payload Builders & Pure-Python Parsers / Validators (tested by --self-test)
# ---------------------------------------------------------------------------

def build_shared_system_prompt() -> str:
    """Build a multi-page (~500-token) system prompt for prefix-cache verification."""
    header = (
        "You are an operations assistant auditing Project AURORA-942 in cluster region us-west-4. "
        "Always answer questions concisely using only the provided ledger facts.\n"
    )
    entries = [
        (
            f"[RECORD {i:03d}] subsystem=glimmer_bus_{i % 7:02d} shard={i % 5} "
            f"status=NOMINAL checksum=0x{(i * 2654435761) & 0xFFFFFFFF:08x} "
            f"latency_ms={(i * 11) % 37}.{i % 10} verified_epoch={200 + i}\n"
        )
        for i in range(1, 24)
    ]
    return header + "".join(entries)


def build_tokenize_payload(
    *, prompt: str | None = None, messages: list[dict[str, Any]] | None = None, add_special_tokens: bool = True
) -> dict[str, Any]:
    if prompt is not None and messages is not None:
        raise ValueError("Specify either prompt or messages, not both")
    if prompt is not None:
        return {"prompt": prompt, "add_special_tokens": bool(add_special_tokens)}
    if messages is not None:
        return {"messages": messages, "add_generation_prompt": True}
    raise ValueError("Must specify prompt or messages")


def build_chat_payload(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    reasoning_effort: str | None = "low",
    enable_thinking: bool | None = None,
    stream: bool = False,
    stop: list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if stop is not None:
        payload["stop"] = list(stop)
    if tools is not None:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    return payload


def build_completions_echo_logprobs_payload(
    prompt: str, *, logprobs: int = 5, max_tokens: int = 8, temperature: float = 0.0
) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "echo": True,
        "logprobs": int(logprobs),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }


def build_anthropic_messages_payload(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    stream: bool = False,
    system: str | None = None,
    stop_sequences: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "Muse-Glimmer-1.5-30B",
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    if stream:
        payload["stream"] = True
    if system is not None:
        payload["system"] = system
    if stop_sequences is not None:
        payload["stop_sequences"] = list(stop_sequences)
    return payload


def build_weather_tool_spec() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "unit"],
                },
            },
        }
    ]


def parse_openai_sse_lines(lines: Iterable[str]) -> dict[str, Any]:
    """Parse OpenAI `/v1/chat/completions` SSE lines into structured reasoning/content/tool_calls/usage."""
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    tool_arg_chunks = 0
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    chunks = 0
    saw_done = False

    for raw in lines:
        line = raw.strip()
        if not line or not line.startswith("data: "):
            continue
        dstr = line[6:].strip()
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
            reasoning_parts.append(str(delta["reasoning_content"]))
        if delta.get("content"):
            content_parts.append(str(delta["content"]))
        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index", 0))
            entry = tool_calls.setdefault(
                idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
            )
            if tc.get("id"):
                entry["id"] = str(tc["id"])
            fn = tc.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] = str(fn["name"])
            if fn.get("arguments"):
                entry["function"]["arguments"] += str(fn["arguments"])
                tool_arg_chunks += 1
        if ch.get("finish_reason"):
            finish_reason = str(ch["finish_reason"])

    return {
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "tool_arg_chunks": tool_arg_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunks": chunks,
        "saw_done": saw_done,
    }


def parse_anthropic_sse_lines(lines: Iterable[str]) -> dict[str, Any]:
    """Parse Anthropic `/v1/messages` named SSE events into events, thinking, text, and usage."""
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = ""
    thinking_parts: list[str] = []
    text_parts: list[str] = []
    stop_reason: str | None = None
    usage: dict[str, Any] = {}

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("event: "):
            cur_event = line[7:].strip()
        elif line.startswith("data: "):
            dstr = line[6:].strip()
            if dstr == "[DONE]":
                break
            obj = json.loads(dstr)
            ev_name = cur_event or str(obj.get("type") or "")
            events.append((ev_name, obj))
            if ev_name == "message_start":
                msg_u = (obj.get("message") or {}).get("usage") or {}
                usage.update(msg_u)
            elif ev_name == "content_block_delta":
                delta = obj.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "thinking_delta" and delta.get("thinking"):
                    thinking_parts.append(str(delta["thinking"]))
                elif dtype == "text_delta" and delta.get("text"):
                    text_parts.append(str(delta["text"]))
            elif ev_name == "message_delta":
                delta = obj.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                if obj.get("usage"):
                    usage.update(obj["usage"])

    return {
        "events": events,
        "event_names": [e[0] for e in events],
        "thinking": "".join(thinking_parts),
        "text": "".join(text_parts),
        "stop_reason": stop_reason,
        "usage": usage,
    }


def validate_health_schema(health: dict[str, Any], min_batch: int = 1) -> dict[str, Any]:
    assert health.get("status") == "ok", f"Bad /health status: {health}"
    assert health.get("model_arch") == "glimmer", f"Expected model_arch=='glimmer': {health}"
    assert int(health.get("lazy_graph_captures", -1)) == 0, f"Expected lazy_graph_captures==0: {health}"
    gpu_gb = float(health.get("gpu_allocated_gb", -1.0))
    assert 0.0 < gpu_gb <= 112.0, f"gpu_allocated_gb out of bounds (0, 112]: {gpu_gb}"
    assert health.get("paged_kv") is True, f"Expected paged_kv==True: {health}"
    assert int(health.get("max_batch", 0)) >= min_batch, f"Bad max_batch: {health}"
    assert int(health.get("full_attn_layers", 0)) > 0, f"Expected full_attn_layers > 0: {health}"
    assert int(health.get("swa_layers", 0)) > 0, f"Expected swa_layers > 0: {health}"
    assert int(health.get("sliding_window", 0)) > 0, f"Expected sliding_window > 0: {health}"
    return {
        "model_arch": health["model_arch"],
        "weight_format": health.get("weight_format", "unknown"),
        "gpu_allocated_gb": round(gpu_gb, 3),
        "lazy_graph_captures": int(health["lazy_graph_captures"]),
        "full_attn_layers": int(health["full_attn_layers"]),
        "swa_layers": int(health["swa_layers"]),
        "sliding_window": int(health["sliding_window"]),
    }


def validate_tokenize_response(resp: dict[str, Any]) -> dict[str, Any]:
    toks = resp.get("tokens")
    assert isinstance(toks, list) and len(toks) > 0, f"Expected non-empty tokens list: {resp}"
    assert all(isinstance(t, int) and t >= 0 for t in toks), f"Invalid token IDs: {toks[:10]}"
    assert int(resp.get("count", -1)) == len(toks), f"count != len(tokens): {resp}"
    assert int(resp.get("max_model_len", 0)) > 0, f"Invalid max_model_len: {resp}"
    return {"count": len(toks), "max_model_len": int(resp["max_model_len"])}


def validate_completions_logprobs_response(resp: dict[str, Any], prompt: str) -> dict[str, Any]:
    assert resp.get("object") == "text_completion", f"Bad object: {resp}"
    ch = (resp.get("choices") or [{}])[0]
    text = ch.get("text") or ""
    assert text.startswith(prompt), f"echo=True text does not start with prompt: {text!r}"
    lp = ch.get("logprobs") or {}
    tokens = lp.get("tokens") or []
    token_lps = lp.get("token_logprobs") or []
    top_lps = lp.get("top_logprobs") or []
    offsets = lp.get("text_offset") or []
    assert len(tokens) >= 4, f"Expected >= 4 echoed+generated tokens: {lp}"
    assert len(token_lps) == len(tokens) == len(top_lps) == len(offsets), f"Logprobs array length mismatch: {lp}"
    finite_prompt_lps = [x for x in token_lps[1:] if isinstance(x, (int, float)) and math.isfinite(x)]
    assert len(finite_prompt_lps) >= 3, f"Expected finite non-null prompt/gen logprobs: {token_lps}"
    assert all(x <= 1e-4 for x in finite_prompt_lps), f"Logprobs must be <= 0: {finite_prompt_lps[:8]}"
    return {
        "num_tokens": len(tokens),
        "finite_logprobs": len(finite_prompt_lps),
        "mean_logprob": round(sum(finite_prompt_lps) / len(finite_prompt_lps), 4),
    }


def validate_tool_call_schema(tc: dict[str, Any], expected_name: str, expected_arg_substr: str) -> dict[str, Any]:
    assert tc.get("id") and tc.get("type") == "function", f"Malformed tool_call: {tc}"
    fn = tc.get("function") or {}
    assert fn.get("name") == expected_name, f"Expected tool {expected_name!r}, got {fn}"
    raw_args = fn.get("arguments")
    assert isinstance(raw_args, str) and raw_args.strip(), f"Empty tool arguments: {tc}"
    args_obj = json.loads(raw_args)
    assert isinstance(args_obj, dict), f"Tool arguments must decode to JSON object: {args_obj}"
    assert expected_arg_substr.lower() in json.dumps(args_obj).lower(), (
        f"Expected {expected_arg_substr!r} in tool args: {args_obj}"
    )
    return args_obj


def validate_prefix_cache_hit(
    usage_r2: dict[str, Any],
    hits_before: int,
    hits_after: int,
    cached_before: int,
    cached_after: int,
) -> dict[str, Any]:
    details = usage_r2.get("prompt_tokens_details") or {}
    cached_toks = int(details.get("cached_tokens", 0))
    assert cached_toks > 0, f"Expected cached_tokens > 0 on repeated prefix, got usage={usage_r2}"
    assert hits_after > hits_before, f"prefix_cache_hits did not increase: {hits_before} -> {hits_after}"
    assert cached_after > cached_before, f"total_cached_tokens did not increase: {cached_before} -> {cached_after}"
    return {
        "prompt_tokens": int(usage_r2.get("prompt_tokens", 0)),
        "cached_tokens": cached_toks,
        "prefix_cache_hits_delta": hits_after - hits_before,
    }


# ---------------------------------------------------------------------------
# HTTP / SSE Client Helpers
# ---------------------------------------------------------------------------

def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_raw(
    url: str,
    payload: dict[str, Any],
    timeout: float = 180.0,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(raw)
        except Exception:
            return int(exc.code), {"raw": raw}


def http_post_json(
    url: str,
    payload: dict[str, Any],
    timeout: float = 180.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    status, body = http_post_raw(url, payload, timeout=timeout, extra_headers=extra_headers)
    if status != 200:
        raise AssertionError(f"POST {url} returned HTTP {status}: {body}")
    return body


def http_post_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    pl = dict(payload)
    pl["stream"] = True
    pl.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(pl).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    ttft_s: float | None = None
    raw_lines: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"SSE POST {url} returned HTTP {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8")
            raw_lines.append(line)
            if ttft_s is None and line.startswith("data: ") and line[6:].strip() != "[DONE]":
                try:
                    chunk = json.loads(line[6:])
                    choices = chunk.get("choices") or []
                    if choices:
                        d = choices[0].get("delta") or {}
                        if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                            ttft_s = time.monotonic() - t0
                except Exception:
                    pass
    elapsed_s = time.monotonic() - t0
    parsed = parse_openai_sse_lines(raw_lines)
    parsed["ttft_ms"] = (ttft_s * 1000.0) if ttft_s is not None else (elapsed_s * 1000.0)
    parsed["elapsed_s"] = elapsed_s
    return parsed


def http_post_anthropic_sse(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    pl = dict(payload)
    pl["stream"] = True
    data = json.dumps(pl).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": "test-local-key",
        },
        method="POST",
    )
    t0 = time.monotonic()
    raw_lines: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"Anthropic SSE POST {url} returned HTTP {resp.status}"
        for raw_line in resp:
            raw_lines.append(raw_line.decode("utf-8"))
    parsed = parse_anthropic_sse_lines(raw_lines)
    parsed["elapsed_s"] = time.monotonic() - t0
    return parsed


# ---------------------------------------------------------------------------
# Server Lifecycle Management (strict PID-group SIGTERM teardown)
# ---------------------------------------------------------------------------

def launch_server(
    server_bin: str,
    model_path: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    ready_timeout: float = 240.0,
) -> tuple[subprocess.Popen, str, dict[str, Any]]:
    actual_port = port if port > 0 else pick_free_port()
    base = f"http://127.0.0.1:{actual_port}"
    cmd = [
        server_bin,
        "--arch", "glimmer",
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(actual_port),
        "--max-batch", str(max_batch),
        "--max-ctx", str(max_ctx),
    ] + extra_args
    print(f"[GLIMMER-SERVING] Launching: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"glimmer_serving_test_{os.getpid()}_{actual_port}.log"
    log_fh = open(log_path, "w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    log_fh.close()
    proc._glimmer_log_path = log_path  # type: ignore[attr-defined]
    _ACTIVE_PROCS.append((proc, log_path))

    t0 = time.monotonic()
    while time.monotonic() - t0 < ready_timeout:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(
                f"sparkles_server exited early (rc={proc.returncode}):\n{log_txt[-4000:]}"
            )
        try:
            health = http_get_json(f"{base}/health", timeout=3.0)
            if health.get("status") == "ok":
                print(
                    f"[GLIMMER-SERVING] Ready in {time.monotonic() - t0:.1f}s "
                    f"(arch={health.get('model_arch')}, fmt={health.get('weight_format')}, "
                    f"gpu_gb={float(health.get('gpu_allocated_gb', 0.0)):.2f}, "
                    f"lazy_caps={health.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base, health
        except Exception:
            time.sleep(0.3)

    stop_server(proc)
    raise RuntimeError(f"sparkles_server timed out waiting for /health after {ready_timeout:.0f}s")


def stop_server(proc: subprocess.Popen, timeout: float = 30.0) -> tuple[int, str]:
    log_path: Path | None = getattr(proc, "_glimmer_log_path", None)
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
    print(f"[GLIMMER-SERVING] Stopped server (rc={rc})", flush=True)
    return rc, log_txt


class TestRunner:
    def __init__(self) -> None:
        self.passed = 0
        self.total = 0
        self.details: dict[str, Any] = {}

    def run(self, name: str, fn) -> None:
        self.total += 1
        t0 = time.monotonic()
        res = fn()
        dt = time.monotonic() - t0
        self.passed += 1
        self.details[name] = res
        print(f"  [PASS] {name} ({dt:.2f}s)", flush=True)


# ---------------------------------------------------------------------------
# Live E2E Serving Suite
# ---------------------------------------------------------------------------

def run_suite(
    server_bin: str,
    model_path: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    ready_timeout: float,
) -> dict[str, Any]:
    _install_signal_traps()
    runner = TestRunner()
    proc: subprocess.Popen | None = None
    try:
        proc, base, health0 = launch_server(
            server_bin=server_bin,
            model_path=model_path,
            port=port,
            max_batch=max_batch,
            max_ctx=max_ctx,
            extra_args=extra_args,
            ready_timeout=ready_timeout,
        )

        # 1. /health, /v1/models, /stats, /tokenize
        def t_health_models_stats_tokenize() -> dict[str, Any]:
            h_summary = validate_health_schema(health0, min_batch=max_batch)

            models = http_get_json(f"{base}/v1/models")
            assert models.get("object") == "list" and len(models.get("data") or []) >= 1, (
                f"Bad /v1/models: {models}"
            )

            stats = http_get_json(f"{base}/stats")
            assert stats.get("model_arch") == "glimmer", f"Bad /stats model_arch: {stats}"
            assert isinstance(stats.get("slots"), list), f"Expected slots list in /stats: {stats}"

            tok_raw = http_post_json(
                f"{base}/tokenize",
                build_tokenize_payload(prompt="Hello, Muse-Glimmer 1.5!"),
            )
            tr_raw = validate_tokenize_response(tok_raw)

            tok_chat = http_post_json(
                f"{base}/tokenize",
                build_tokenize_payload(messages=[{"role": "user", "content": "Hello!"}]),
            )
            tr_chat = validate_tokenize_response(tok_chat)
            assert tr_chat["count"] > tr_raw["count"], (
                f"Chat template tokenization should exceed short raw prompt: {tr_chat} vs {tr_raw}"
            )
            return {
                **h_summary,
                "model_id": models["data"][0]["id"],
                "stats_slots": len(stats["slots"]),
                "tokenize_raw_count": tr_raw["count"],
                "tokenize_chat_count": tr_chat["count"],
            }

        runner.run("health_models_stats_tokenize", t_health_models_stats_tokenize)

        # 2. Non-streaming /v1/chat/completions (to=self reasoning + to=user content, and enable_thinking=false)
        def t_chat_non_streaming() -> dict[str, Any]:
            r_think = http_post_json(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [{"role": "user", "content": "Compute 17 * 13 and reply with the exact integer."}],
                    reasoning_effort="low",
                    max_tokens=512,
                ),
            )
            m_think = r_think["choices"][0]["message"]
            reasoning = (m_think.get("reasoning_content") or "").strip()
            content = (m_think.get("content") or "").strip()
            assert len(reasoning) > 0, f"Expected non-empty reasoning_content from to=self: {m_think!r}"
            assert len(content) > 0 and "221" in content, f"Expected '221' in to=user content: {m_think!r}"
            assert_no_structural_leak(reasoning, "non-streaming reasoning_content")
            assert_no_structural_leak(content, "non-streaming content")

            r_nothink = http_post_json(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [{"role": "user", "content": "What is 6 * 7? Answer with only the integer."}],
                    reasoning_effort=None,
                    enable_thinking=False,
                    max_tokens=128,
                ),
            )
            m_nt = r_nothink["choices"][0]["message"]
            nt_reasoning = (m_nt.get("reasoning_content") or "").strip()
            nt_content = (m_nt.get("content") or "").strip()
            assert nt_reasoning == "", f"Expected empty reasoning_content with enable_thinking=false: {m_nt!r}"
            assert "42" in nt_content, f"Expected '42' in enable_thinking=false content: {m_nt!r}"
            assert_no_structural_leak(nt_content, "enable_thinking=false content")
            return {
                "think_reasoning_chars": len(reasoning),
                "think_content": content[:80],
                "nothink_content": nt_content[:80],
            }

        runner.run("chat_non_streaming_thinking_and_disabled", t_chat_non_streaming)

        # 3. Streaming SSE /v1/chat/completions (to=self + to=user deltas, [DONE], stop sequence)
        def t_chat_streaming_sse() -> dict[str, Any]:
            res = http_post_sse(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [{"role": "user", "content": "What is 19 + 23? State the answer briefly."}],
                    reasoning_effort="low",
                    max_tokens=512,
                    stream=True,
                ),
            )
            assert res["saw_done"], "SSE stream missing [DONE] sentinel"
            assert res["chunks"] >= 2, f"Expected multi-chunk SSE stream: {res}"
            assert len(res["reasoning_content"].strip()) > 0, f"Expected streamed reasoning_content deltas: {res}"
            assert len(res["content"].strip()) > 0 and "42" in res["content"], f"Expected '42' in streamed content: {res}"
            assert_no_structural_leak(res["reasoning_content"], "SSE reasoning_content")
            assert_no_structural_leak(res["content"], "SSE content")
            usage = res.get("usage") or {}
            assert int(usage.get("prompt_tokens", 0)) > 0 and int(usage.get("completion_tokens", 0)) > 0, (
                f"Bad SSE usage: {usage}"
            )

            res_stop = http_post_sse(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [{"role": "user", "content": "Count from 1 to 9 separated by commas: 1, 2, 3, ..."}],
                    reasoning_effort=None,
                    enable_thinking=False,
                    max_tokens=128,
                    stream=True,
                    stop=["5"],
                ),
            )
            assert res_stop["saw_done"], "SSE stop stream missing [DONE]"
            assert len(res_stop["content"].strip()) > 0, f"Expected non-empty stop content: {res_stop}"
            assert "5" not in res_stop["content"], f"Stop sequence '5' leaked into content: {res_stop['content']!r}"
            assert_no_structural_leak(res_stop["content"], "SSE stop content")
            return {
                "sse_chunks": res["chunks"],
                "reasoning_chars": len(res["reasoning_content"]),
                "content_chars": len(res["content"]),
                "ttft_ms": round(res["ttft_ms"], 1),
                "stop_content": res_stop["content"].strip(),
            }

        runner.run("chat_streaming_sse_and_stop", t_chat_streaming_sse)

        # 4. /v1/completions with echo=true & logprobs=5 (chunked prompt logprobs)
        def t_completions_echo_logprobs() -> dict[str, Any]:
            prompt = (
                "The capital of France is Paris. The capital of Japan is Tokyo. "
                "The capital of Germany is Berlin. The capital of Italy is"
            )
            resp = http_post_json(
                f"{base}/v1/completions",
                build_completions_echo_logprobs_payload(prompt, logprobs=5, max_tokens=8),
            )
            return validate_completions_logprobs_response(resp, prompt)

        runner.run("completions_echo_chunked_logprobs", t_completions_echo_logprobs)

        # 5. /v1/messages (Anthropic Messages API: non-streaming + streaming SSE)
        def t_anthropic_messages() -> dict[str, Any]:
            anth_headers = {
                "anthropic-version": "2023-06-01",
                "x-api-key": "test-local-key",
            }
            resp = http_post_json(
                f"{base}/v1/messages",
                build_anthropic_messages_payload(
                    [{"role": "user", "content": "What is 9 * 8? Reply with only the integer."}],
                    max_tokens=256,
                ),
                extra_headers=anth_headers,
            )
            assert resp.get("type") == "message" and resp.get("role") == "assistant", (
                f"Unexpected /v1/messages response: {resp}"
            )
            blocks = resp.get("content") or []
            assert isinstance(blocks, list) and len(blocks) >= 1, f"Missing content blocks: {resp}"
            text_out = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            think_out = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
            assert "72" in text_out, f"Expected '72' in Anthropic text block: {resp}"
            assert_no_structural_leak(text_out, "Anthropic non-streaming text")
            assert_no_structural_leak(think_out, "Anthropic non-streaming thinking")
            u = resp.get("usage") or {}
            assert int(u.get("input_tokens", 0)) > 0 and int(u.get("output_tokens", 0)) > 0, (
                f"Bad Anthropic usage: {u}"
            )

            sse = http_post_anthropic_sse(
                f"{base}/v1/messages",
                build_anthropic_messages_payload(
                    [{"role": "user", "content": "What is 11 + 14? Reply with only the integer."}],
                    max_tokens=256,
                    stream=True,
                ),
            )
            assert "message_start" in sse["event_names"] and "message_stop" in sse["event_names"], (
                f"Missing required Anthropic SSE lifecycle events: {sse['event_names']}"
            )
            assert "25" in sse["text"], f"Expected '25' in Anthropic streamed text: {sse}"
            assert_no_structural_leak(sse["text"], "Anthropic SSE text")
            assert_no_structural_leak(sse["thinking"], "Anthropic SSE thinking")
            return {
                "non_stream_text": text_out.strip()[:60],
                "stream_events": len(sse["events"]),
                "stream_text": sse["text"].strip()[:60],
            }

        runner.run("anthropic_messages_api", t_anthropic_messages)

        # 6. Prefix cache hit verification (cached_tokens > 0 + faster TTFT)
        def t_prefix_cache_hit() -> dict[str, Any]:
            sys_prompt = build_shared_system_prompt()
            h_before = http_get_json(f"{base}/health")
            hits_before = int(h_before.get("prefix_cache_hits", 0))
            cached_before = int(h_before.get("total_cached_tokens", 0))

            r1 = http_post_sse(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "What is the project codename? Reply in one short sentence."},
                    ],
                    reasoning_effort=None,
                    enable_thinking=False,
                    max_tokens=128,
                    stream=True,
                ),
            )
            assert "AURORA-942" in r1["content"], f"Turn 1 missed project codename: {r1['content']!r}"
            assert_no_structural_leak(r1["content"], "prefix cache turn 1")

            r2 = http_post_sse(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "What is the cluster region? Reply in one short sentence."},
                    ],
                    reasoning_effort=None,
                    enable_thinking=False,
                    max_tokens=128,
                    stream=True,
                ),
            )
            assert "us-west-4" in r2["content"], f"Turn 2 missed cluster region: {r2['content']!r}"
            assert_no_structural_leak(r2["content"], "prefix cache turn 2")

            h_after = http_get_json(f"{base}/health")
            summary = validate_prefix_cache_hit(
                r2.get("usage") or {},
                hits_before,
                int(h_after.get("prefix_cache_hits", 0)),
                cached_before,
                int(h_after.get("total_cached_tokens", 0)),
            )
            summary["cold_ttft_ms"] = round(r1["ttft_ms"], 1)
            summary["warm_ttft_ms"] = round(r2["ttft_ms"], 1)
            return summary

        runner.run("prefix_cache_hit", t_prefix_cache_hit)

        # 7. Concurrent c4 streaming SSE burst
        def t_concurrent_c4() -> dict[str, Any]:
            prompts = [
                ("What is the capital of Japan? Reply in one word.", "tokyo"),
                ("What is 8 * 9? Reply with only the integer.", "72"),
                ("What chemical element has symbol Au? Reply in one word.", "gold"),
                ("What planet is known as the Red Planet? Reply in one word.", "mars"),
            ]
            barrier = threading.Barrier(len(prompts))

            def _call(item: tuple[str, str]) -> dict[str, Any]:
                q, expected = item
                barrier.wait()
                res = http_post_sse(
                    f"{base}/v1/chat/completions",
                    build_chat_payload(
                        [{"role": "user", "content": q}],
                        reasoning_effort=None,
                        enable_thinking=False,
                        max_tokens=128,
                        stream=True,
                    ),
                )
                return {"expected": expected, "res": res}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                outcomes = list(pool.map(_call, prompts))

            rows = []
            for out in outcomes:
                res = out["res"]
                exp = out["expected"]
                assert res["saw_done"], f"c4 request missing [DONE]: {res}"
                assert_no_structural_leak(res["content"], f"c4({exp})")
                assert exp in res["content"].lower(), f"c4 expected {exp!r} in {res['content']!r}"
                rows.append(
                    {"expected": exp, "content": res["content"].strip()[:40], "ttft_ms": round(res["ttft_ms"], 1)}
                )
            return {"concurrency": len(prompts), "results": rows}

        runner.run("concurrent_c4_burst", t_concurrent_c4)

        # 8. Tool calling (<atem:function_calls>) schema + streaming + role="tool" replay
        def t_tool_calling() -> dict[str, Any]:
            tools_spec = build_weather_tool_spec()
            user_prompt = "What is the current weather in Tokyo in celsius? Call the get_weather tool."
            tc_payload = build_chat_payload(
                [{"role": "user", "content": user_prompt}],
                reasoning_effort="low",
                max_tokens=512,
                tools=tools_spec,
                tool_choice="auto",
            )

            # 8a. Non-streaming tool call
            r_tc = http_post_json(f"{base}/v1/chat/completions", tc_payload)
            ch = r_tc["choices"][0]
            assert ch.get("finish_reason") == "tool_calls", f"Expected finish_reason=='tool_calls': {ch}"
            tcs = ch["message"].get("tool_calls") or []
            assert len(tcs) >= 1, f"Missing tool_calls: {ch}"
            tc0 = tcs[0]
            args_obj = validate_tool_call_schema(tc0, "get_weather", "tokyo")
            assert_no_structural_leak(ch["message"].get("content") or "", "tool_call content")

            # 8b. Streaming SSE tool call
            r_sse = http_post_sse(f"{base}/v1/chat/completions", tc_payload)
            assert r_sse["saw_done"], "Streaming tool_call missing [DONE]"
            assert r_sse["finish_reason"] == "tool_calls", f"Expected SSE finish_reason=='tool_calls': {r_sse}"
            assert len(r_sse["tool_calls"]) >= 1, f"Missing streamed tool_calls: {r_sse}"
            validate_tool_call_schema(r_sse["tool_calls"][0], "get_weather", "tokyo")
            assert_no_structural_leak(r_sse["content"], "SSE tool_call content")

            # 8c. Multi-turn (3-4 turn) role="tool" replay + follow-up tool call
            conv_msgs: list[dict[str, Any]] = [
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": "", "tool_calls": [tc0]},
                {
                    "role": "tool",
                    "tool_call_id": tc0["id"],
                    "content": json.dumps({"city": "Tokyo", "temperature_c": 22, "condition": "clear"}),
                },
            ]
            r_reply = http_post_json(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    conv_msgs,
                    reasoning_effort="low",
                    max_tokens=512,
                    tools=tools_spec,
                ),
            )
            final_text = r_reply["choices"][0]["message"].get("content") or ""
            assert_no_structural_leak(final_text, "tool replay content")
            assert "22" in final_text and "tokyo" in final_text.lower(), (
                f"Tool result not reflected in final reply: {final_text!r}"
            )

            # 8d. Turn 3-4: second chained tool call (Paris) + tool_result replay
            conv_msgs.append({"role": "assistant", "content": final_text})
            conv_msgs.append({"role": "user", "content": "Now check Paris in celsius using get_weather."})
            r_tc2 = http_post_json(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    conv_msgs,
                    reasoning_effort="low",
                    max_tokens=512,
                    tools=tools_spec,
                    tool_choice="auto",
                ),
            )
            ch2 = r_tc2["choices"][0]
            assert ch2.get("finish_reason") == "tool_calls", f"Turn-3 expected finish_reason=='tool_calls': {ch2}"
            tcs2 = ch2["message"].get("tool_calls") or []
            assert len(tcs2) >= 1, f"Turn-3 missing tool_calls: {ch2}"
            tc1 = tcs2[0]
            args_obj2 = validate_tool_call_schema(tc1, "get_weather", "paris")
            assert_no_structural_leak(ch2["message"].get("content") or "", "turn-3 tool_call content")

            conv_msgs.append({"role": "assistant", "content": "", "tool_calls": [tc1]})
            conv_msgs.append({
                "role": "tool",
                "tool_call_id": tc1["id"],
                "content": json.dumps({"city": "Paris", "temperature_c": 18, "condition": "cloudy"}),
            })
            r_reply2 = http_post_json(
                f"{base}/v1/chat/completions",
                build_chat_payload(
                    conv_msgs,
                    reasoning_effort="low",
                    max_tokens=512,
                    tools=tools_spec,
                ),
            )
            final_text2 = r_reply2["choices"][0]["message"].get("content") or ""
            assert_no_structural_leak(final_text2, "turn-4 tool replay content")
            assert "18" in final_text2 and "paris" in final_text2.lower(), (
                f"Turn-4 tool result not reflected in reply: {final_text2!r}"
            )
            return {
                "tool_name": tc0["function"]["name"],
                "tool_args": args_obj,
                "turn3_tool_args": args_obj2,
                "final_reply_preview": final_text2.strip()[:100],
            }

        runner.run("atem_tool_calling_schema_and_replay", t_tool_calling)

        # 9. Final /health check + clean SIGTERM exit 0
        h_final = http_get_json(f"{base}/health")
        drain_deadline = time.monotonic() + 2.0
        while int(h_final.get("active_slots", 0)) > 0 and time.monotonic() < drain_deadline:
            time.sleep(0.05)
            h_final = http_get_json(f"{base}/health")
        assert int(h_final.get("lazy_graph_captures", -1)) == 0, f"lazy_graph_captures != 0: {h_final}"
        assert float(h_final.get("gpu_allocated_gb", 999.0)) <= 112.0, f"gpu_allocated_gb > 112.0: {h_final}"
        assert int(h_final.get("active_slots", -1)) == 0, f"Expected active_slots == 0 at idle: {h_final}"

        rc, _ = stop_server(proc)
        proc = None

        def t_final_health_and_sigterm() -> dict[str, Any]:
            assert rc == 0, f"Expected clean SIGTERM exit code 0, got {rc}"
            return {
                "lazy_graph_captures": int(h_final["lazy_graph_captures"]),
                "gpu_allocated_gb": round(float(h_final["gpu_allocated_gb"]), 3),
                "active_slots": int(h_final["active_slots"]),
                "sigterm_exit_code": rc,
            }

        runner.run("final_health_and_clean_sigterm", t_final_health_and_sigterm)

        return {
            "passed": runner.passed,
            "total": runner.total,
            "all_passed": runner.passed == runner.total,
            "tests": runner.details,
        }
    finally:
        if proc is not None:
            stop_server(proc)


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (--self-test)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    # 1. Payload builders
    sys_prompt = build_shared_system_prompt()
    assert "AURORA-942" in sys_prompt and "us-west-4" in sys_prompt and len(sys_prompt) > 1000

    p_tok_raw = build_tokenize_payload(prompt="hello")
    assert p_tok_raw == {"prompt": "hello", "add_special_tokens": True}
    p_tok_msg = build_tokenize_payload(messages=[{"role": "user", "content": "hi"}])
    assert p_tok_msg["add_generation_prompt"] is True and len(p_tok_msg["messages"]) == 1

    p_chat = build_chat_payload(
        [{"role": "user", "content": "hi"}],
        reasoning_effort=None,
        enable_thinking=False,
        stream=True,
        stop=["5"],
        tools=build_weather_tool_spec(),
        tool_choice="auto",
    )
    assert p_chat["chat_template_kwargs"] == {"enable_thinking": False}
    assert p_chat["stream"] is True and p_chat["stop"] == ["5"]
    assert p_chat["tools"][0]["function"]["name"] == "get_weather"

    p_cmpl = build_completions_echo_logprobs_payload("Hello world", logprobs=5, max_tokens=4)
    assert p_cmpl["echo"] is True and p_cmpl["logprobs"] == 5

    p_anth = build_anthropic_messages_payload(
        [{"role": "user", "content": "2+2"}], max_tokens=64, stream=True, stop_sequences=["END"]
    )
    assert p_anth["stream"] is True and p_anth["stop_sequences"] == ["END"]

    # 2. Structural leak checks
    assert_no_structural_leak("Clean response: 42.", "clean")
    for marker in ("<|eot|>", "<|eom|>", "assistant to=self", "<atem:function_calls>", "<atem:invoke"):
        try:
            assert_no_structural_leak(f"prefix {marker} suffix", "negative")
            raise AssertionError(f"Leak detector failed to catch {marker!r}")
        except AssertionError as exc:
            assert "Leaked Glimmer/ATEM" in str(exc)

    # 3. OpenAI SSE parser (reasoning_content + content + tool_calls + usage + [DONE])
    fake_oai_sse = [
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"Thinking..."}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"content":"Answer: "}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"content":"42"}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":"}}]}}]}\n',
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"Tokyo\\",\\"unit\\":\\"celsius\\"}"}}]},"finish_reason":"tool_calls"}]}\n',
        'data: {"choices":[],"usage":{"prompt_tokens":32,"completion_tokens":16,"prompt_tokens_details":{"cached_tokens":24}}}\n',
        "data: [DONE]\n",
    ]
    oai = parse_openai_sse_lines(fake_oai_sse)
    assert oai["saw_done"] is True
    assert oai["reasoning_content"] == "Thinking..."
    assert oai["content"] == "Answer: 42"
    assert oai["finish_reason"] == "tool_calls"
    assert oai["tool_arg_chunks"] == 2
    args_obj = validate_tool_call_schema(oai["tool_calls"][0], "get_weather", "tokyo")
    assert args_obj["city"] == "Tokyo"

    # 4. Anthropic named SSE parser
    fake_anth_sse = [
        "event: message_start\n",
        'data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":18}}}\n',
        "event: content_block_delta\n",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"11+14=25"}}\n',
        "event: content_block_delta\n",
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"25"}}\n',
        "event: message_delta\n",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":6}}\n',
        "event: message_stop\n",
        'data: {"type":"message_stop"}\n',
    ]
    anth = parse_anthropic_sse_lines(fake_anth_sse)
    assert anth["thinking"] == "11+14=25"
    assert anth["text"] == "25"
    assert anth["stop_reason"] == "end_turn"
    assert anth["usage"]["input_tokens"] == 18 and anth["usage"]["output_tokens"] == 6

    # 5. Schema validators
    h = validate_health_schema(
        {
            "status": "ok",
            "model_arch": "glimmer",
            "weight_format": "nvfp4",
            "lazy_graph_captures": 0,
            "gpu_allocated_gb": 19.4,
            "paged_kv": True,
            "max_batch": 4,
            "full_attn_layers": 13,
            "swa_layers": 39,
            "sliding_window": 2048,
        },
        min_batch=4,
    )
    assert h["weight_format"] == "nvfp4"

    tv = validate_tokenize_response({"tokens": [200000, 12, 34], "count": 3, "max_model_len": 16384})
    assert tv["count"] == 3

    lv = validate_completions_logprobs_response(
        {
            "object": "text_completion",
            "choices": [
                {
                    "text": "Hello world!",
                    "logprobs": {
                        "tokens": ["Hello", " world", "!", ""],
                        "token_logprobs": [None, -1.2, -0.5, -0.1],
                        "top_logprobs": [None, {" world": -1.2}, {"!": -0.5}, {"": -0.1}],
                        "text_offset": [0, 5, 11, 12],
                    },
                }
            ],
        },
        "Hello world",
    )
    assert lv["finite_logprobs"] == 3

    pc = validate_prefix_cache_hit(oai["usage"], 0, 1, 0, 24)
    assert pc["cached_tokens"] == 24

    print("test_glimmer_serving.py --self-test PASSED (all payload builders, SSE parsers, and validators OK).", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Muse-Glimmer-1.5-30B live serving E2E test suite")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="Path to sparkles_server binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Muse-Glimmer model directory")
    ap.add_argument("--port", type=int, default=0, help="Server TCP port (0 = auto free port)")
    ap.add_argument("--max-batch", type=int, default=4, help="Server --max-batch (default: 4)")
    ap.add_argument("--max-ctx", type=int, default=16384, help="Server --max-ctx (default: 16384)")
    ap.add_argument("--extra-args", default="", help="Extra backend CLI flags (quoted string)")
    ap.add_argument("--ready-timeout", type=float, default=240.0, help="Server /health timeout in seconds")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-test without GPU/server")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    extra_args = shlex.split(args.extra_args) if args.extra_args else []
    summary = run_suite(
        server_bin=args.server,
        model_path=args.model,
        port=args.port,
        max_batch=args.max_batch,
        max_ctx=args.max_ctx,
        extra_args=extra_args,
        ready_timeout=args.ready_timeout,
    )
    print("\n=== GLIMMER SERVING E2E SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"ALL GLIMMER SERVING TESTS PASSED ({summary['passed']}/{summary['total']})!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
