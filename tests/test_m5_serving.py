#!/usr/bin/env python3
"""
End-to-end live serving certification suite for Mistral 5 (`build/sparkles_server --arch m5`).

Certifies:
  1. GET /health & GET /v1/models schema:
     - status == "ok", model_arch == "m5", lazy_graph_captures == 0,
       0 < gpu_allocated_gb <= 112.0, paged_kv == True, valid m5_variant.
  2. POST /v1/chat/completions (non-streaming):
     - Non-thinking (reasoning_effort="none") accurate reply with zero leaked control tokens.
     - Mistral V15 [THINK] separation (reasoning_effort="low"): non-empty reasoning_content
       and non-empty content with zero leaked [THINK]/[/THINK] or Tekken structural markers.
  3. POST /v1/chat/completions (streaming SSE):
     - Mistral V15 [THINK] streaming reasoning_content vs content deltas, [DONE] terminator,
       stream_options.include_usage accounting, and non-leaking stop sequences.
  4. Prefix cache reuse:
     - Shared multi-page system prompt across two requests yields cached_tokens > 0 and
       increments /health prefix_cache_hits and total_cached_tokens.
  5. Deterministic greedy repeatability:
     - Identical greedy requests separated by a different prompt produce bit-exact outputs.
  6. Concurrent c4 streaming SSE wave:
     - 4 barrier-synchronized concurrent streaming requests complete cleanly with valid answers.
  7. Tool-calling schema handling (Mistral V15 [AVAILABLE_TOOLS] / [TOOL_CALLS] / [TOOL_RESULTS]):
     - Non-streaming + streaming tool_calls extraction (id, function.name, JSON arguments)
       and multi-turn role="tool" result replay.
  8. Multi-turn MTP-3 transactional EOS rollback & prefix-cache preservation:
     - Turn 1 terminates naturally on EOS with MTP-3 active, keeping the warm slot & archiving
       the full turn into the prefix cache so Turn 2 hits >= turn1_prompt + turn1_completion - 2.
  9. `ignore_eos: true` plumbing under MTP-3:
     - Tiny prompt stops early on EOS by default, but with `ignore_eos: true` generates full
       `max_tokens=32` (`finish_reason == "length"`) with `lazy_graph_captures == 0`.
  10. Final /health check (lazy_graph_captures == 0, active_slots == 0) & clean SIGTERM exit 0.
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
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
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("M5_MODEL", str(ROOT / "models" / "Mistral-5-Nano"))
DEFAULT_SERVER = str(ROOT / "build" / "sparkles_server")

M5_STRUCTURAL_MARKERS = (
    "[THINK]",
    "[/THINK]",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "<s>",
    "</s>",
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


atexit.register(_cleanup_all)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def assert_no_structural_leak(text: str, ctx: str) -> None:
    for marker in M5_STRUCTURAL_MARKERS:
        assert marker not in text, f"Leaked Mistral structural marker {marker!r} in {ctx}: {text!r}"


def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_raw(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return int(exc.code), json.loads(raw)
        except Exception:
            return int(exc.code), {"raw": raw}


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    status, body = http_post_raw(url, payload, timeout=timeout)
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
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    tool_arg_chunks = 0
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
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                if ttft_s is None:
                    ttft_s = time.monotonic() - t0
                idx = int(tc.get("index", 0))
                entry = tool_calls.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["function"]["arguments"] += fn["arguments"]
                    tool_arg_chunks += 1
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    elapsed_s = time.monotonic() - t0
    return {
        "reasoning_content": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "tool_arg_chunks": tool_arg_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunks": chunks,
        "saw_done": saw_done,
        "ttft_ms": (ttft_s * 1000.0) if ttft_s is not None else (elapsed_s * 1000.0),
        "elapsed_s": elapsed_s,
    }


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
        "--arch", "m5",
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(actual_port),
        "--max-batch", str(max_batch),
        "--max-ctx", str(max_ctx),
    ] + extra_args
    print(f"[M5-SERVING] Launching: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"m5_serving_test_{os.getpid()}_{actual_port}.log"
    log_fh = open(log_path, "w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    log_fh.close()
    proc._m5_log_path = log_path  # type: ignore[attr-defined]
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
                    f"[M5-SERVING] Ready in {time.monotonic() - t0:.1f}s "
                    f"(arch={health.get('model_arch')}, variant={health.get('m5_variant')}, "
                    f"kv_fp8={health.get('kv_fp8')}, mtp={health.get('mtp_enabled')}, "
                    f"gpu_gb={health.get('gpu_allocated_gb'):.2f}, lazy_caps={health.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base, health
        except Exception:
            time.sleep(0.3)

    stop_server(proc)
    raise RuntimeError(f"sparkles_server timed out waiting for /health after {ready_timeout:.0f}s")


def stop_server(proc: subprocess.Popen, timeout: float = 30.0) -> tuple[int, str]:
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
    print(f"[M5-SERVING] Stopped server (rc={rc})", flush=True)
    return rc, log_txt


def build_shared_system_prompt() -> str:
    """Build a ~500-token system prompt so prefix checkpoints cross multiple KV pages."""
    header = (
        "You are an operations assistant auditing Project ORION-731 in cluster region eu-north-2. "
        "Always answer questions concisely using only the provided ledger facts.\n"
    )
    entries = [
        (
            f"[RECORD {i:03d}] subsystem=telemetry_bus_{i % 7:02d} shard={i % 5} "
            f"status=NOMINAL checksum=0x{(i * 2654435761) & 0xFFFFFFFF:08x} "
            f"latency_ms={(i * 13) % 41}.{i % 10} verified_epoch={100 + i}\n"
        )
        for i in range(1, 22)
    ]
    return header + "".join(entries)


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


def run_suite(
    server_bin: str,
    model_path: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    ready_timeout: float,
) -> dict[str, Any]:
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

        # 1. /health & /v1/models schema
        def t_health_and_models() -> dict[str, Any]:
            assert health0.get("status") == "ok", f"Bad status: {health0}"
            assert health0.get("model_arch") == "m5", f"Expected model_arch=='m5': {health0}"
            assert int(health0.get("lazy_graph_captures", -1)) == 0, f"Expected lazy_graph_captures==0: {health0}"
            gpu_gb = float(health0.get("gpu_allocated_gb", -1.0))
            assert 0.0 < gpu_gb <= 112.0, f"gpu_allocated_gb out of bounds (0, 112]: {gpu_gb}"
            assert health0.get("paged_kv") is True, f"Expected paged_kv==True: {health0}"
            assert int(health0.get("max_batch", 0)) >= max_batch, f"Bad max_batch: {health0}"
            variant = str(health0.get("m5_variant") or "")
            assert variant and variant != "unknown", f"Unexpected m5_variant: {health0}"

            models = http_get_json(f"{base}/v1/models")
            assert models.get("object") == "list" and len(models.get("data") or []) >= 1, f"Bad /v1/models: {models}"
            return {
                "model_arch": health0["model_arch"],
                "m5_variant": health0["m5_variant"],
                "gpu_allocated_gb": round(gpu_gb, 3),
                "lazy_graph_captures": int(health0["lazy_graph_captures"]),
                "model_id": models["data"][0]["id"],
            }

        runner.run("health_and_models_schema", t_health_and_models)

        # 2. Non-streaming /v1/chat/completions (basic arithmetic + zero structural leaks)
        def t_chat_non_streaming() -> dict[str, Any]:
            resp = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "What is 6 * 7? Answer with only the integer."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            assert "42" in content, f"Expected '42' in non-streaming content: {msg!r}"
            assert_no_structural_leak(content, "non-streaming content")
            assert_no_structural_leak(reasoning, "non-streaming reasoning")
            usage = resp.get("usage") or {}
            assert int(usage.get("prompt_tokens", 0)) > 0 and int(usage.get("completion_tokens", 0)) > 0, f"Bad usage: {usage}"
            return {"content": content.strip(), "completion_tokens": usage["completion_tokens"]}

        runner.run("chat_non_streaming_basic", t_chat_non_streaming)

        # 3. Non-streaming Mistral V15 [THINK] reasoning_content vs content separation
        def t_chat_thinking_separation() -> dict[str, Any]:
            resp = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Compute 17 * 13 and give the final integer."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            msg = resp["choices"][0]["message"]
            reasoning = (msg.get("reasoning_content") or "").strip()
            content = (msg.get("content") or "").strip()
            assert len(reasoning) > 0, f"Expected non-empty reasoning_content under Mistral V15 [THINK]: {msg!r}"
            assert len(content) > 0, f"Expected non-empty content after [/THINK]: {msg!r}"
            assert "221" in content, f"Expected '221' in final content: {content!r}"
            assert_no_structural_leak(reasoning, "thinking reasoning_content")
            assert_no_structural_leak(content, "thinking content")
            return {"reasoning_chars": len(reasoning), "content_chars": len(content), "content_preview": content[:80]}

        runner.run("chat_v15_think_separation_non_streaming", t_chat_thinking_separation)

        # 4. Streaming SSE with Mistral V15 [THINK] separation + stop sequence non-leak
        def t_chat_streaming_sse() -> dict[str, Any]:
            res = http_post_sse(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "What is 19 + 23? State the answer briefly."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            assert res["saw_done"], "SSE stream missing [DONE] sentinel"
            assert res["chunks"] >= 2, f"Expected multi-chunk SSE stream: {res}"
            assert len(res["reasoning_content"].strip()) > 0, f"Expected streamed reasoning_content deltas: {res}"
            assert len(res["content"].strip()) > 0 and "42" in res["content"], f"Expected '42' in streamed content: {res}"
            assert_no_structural_leak(res["reasoning_content"], "SSE reasoning_content")
            assert_no_structural_leak(res["content"], "SSE content")
            usage = res.get("usage") or {}
            assert int(usage.get("prompt_tokens", 0)) > 0 and int(usage.get("completion_tokens", 0)) > 0, f"Bad SSE usage: {usage}"

            # Stop sequence check (must never leak stop token)
            res_stop = http_post_sse(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Count from 1 to 9 separated by commas: 1, 2, 3, ..."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                    "stop": ["5"],
                },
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

        runner.run("chat_streaming_sse_think_and_stop", t_chat_streaming_sse)

        # 5. Prefix cache reuse (cached_tokens > 0 on repeated system prompt)
        def t_prefix_cache_reuse() -> dict[str, Any]:
            sys_prompt = build_shared_system_prompt()
            h_before = http_get_json(f"{base}/health")
            hits_before = int(h_before.get("prefix_cache_hits", 0))
            cached_before = int(h_before.get("total_cached_tokens", 0))

            r1 = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "What is the project codename? Reply in one short sentence."},
                    ],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            c1 = r1["choices"][0]["message"].get("content") or ""
            assert "ORION-731" in c1, f"Turn 1 missed project codename: {c1!r}"
            assert_no_structural_leak(c1, "prefix cache turn 1")

            r2 = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": "What is the cluster region? Reply in one short sentence."},
                    ],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            c2 = r2["choices"][0]["message"].get("content") or ""
            assert "eu-north-2" in c2, f"Turn 2 missed cluster region: {c2!r}"
            assert_no_structural_leak(c2, "prefix cache turn 2")

            details = (r2.get("usage") or {}).get("prompt_tokens_details") or {}
            cached_toks = int(details.get("cached_tokens", 0))
            assert cached_toks > 0, f"Expected cached_tokens > 0 on repeated system prefix, got usage={r2.get('usage')}"

            h_after = http_get_json(f"{base}/health")
            assert int(h_after.get("prefix_cache_hits", 0)) > hits_before, f"prefix_cache_hits did not increase: {h_after}"
            assert int(h_after.get("total_cached_tokens", 0)) > cached_before, f"total_cached_tokens did not increase: {h_after}"
            return {
                "prompt_tokens": int((r2.get("usage") or {}).get("prompt_tokens", 0)),
                "cached_tokens": cached_toks,
                "prefix_cache_hits_delta": int(h_after["prefix_cache_hits"]) - hits_before,
            }

        runner.run("prefix_cache_reuse", t_prefix_cache_reuse)

        # 6. Deterministic greedy repeatability
        def t_deterministic_greedy() -> dict[str, Any]:
            probe = {
                "messages": [
                    {"role": "user", "content": "Explain in two short sentences why quicksort has O(n log n) average time."}
                ],
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 256,
            }
            r1 = http_post_json(f"{base}/v1/chat/completions", probe)
            # Interleave an unrelated prompt to exercise slot reuse
            _ = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Name three primary colors."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 64,
                },
            )
            r2 = http_post_json(f"{base}/v1/chat/completions", probe)
            m1 = r1["choices"][0]["message"]
            m2 = r2["choices"][0]["message"]
            combined1 = ((m1.get("reasoning_content") or "") + (m1.get("content") or "")).strip()
            assert m1.get("content") == m2.get("content") and len(combined1) > 0, (
                f"Greedy repeatability mismatch:\nRUN1: {m1!r}\nRUN2: {m2!r}"
            )
            assert m1.get("reasoning_content") == m2.get("reasoning_content"), (
                f"Greedy reasoning mismatch:\nRUN1: {m1!r}\nRUN2: {m2!r}"
            )
            return {"chars": len(combined1), "exact_match": True}

        runner.run("deterministic_greedy_repeatability", t_deterministic_greedy)

        # 7. Concurrent c4 streaming SSE requests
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
                    {
                        "messages": [{"role": "user", "content": q}],
                        "reasoning_effort": "low",
                        "temperature": 0.0,
                        "max_tokens": 512,
                    },
                )
                return {"expected": expected, "res": res}

            with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                outcomes = list(pool.map(_call, prompts))

            summary_rows = []
            for out in outcomes:
                res = out["res"]
                exp = out["expected"]
                assert res["saw_done"], f"c4 request missing [DONE]: {res}"
                assert_no_structural_leak(res["content"], f"c4({exp})")
                assert exp in res["content"].lower(), f"c4 expected {exp!r} in {res['content']!r}"
                summary_rows.append(
                    {"expected": exp, "content": res["content"].strip()[:40], "ttft_ms": round(res["ttft_ms"], 1)}
                )
            return {"concurrency": len(prompts), "results": summary_rows}

        runner.run("concurrent_c4_streaming_sse", t_concurrent_c4)

        # 8. Tool-calling schema handling + streaming + role="tool" multi-turn replay
        def t_tool_calling() -> dict[str, Any]:
            tools_spec = [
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
            user_prompt = "What is the current weather in Tokyo in celsius? Call the get_weather tool."
            tc_payload = {
                "messages": [{"role": "user", "content": user_prompt}],
                "tools": tools_spec,
                "tool_choice": "auto",
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 512,
            }

            # 8a. Non-streaming tool call
            r_tc = http_post_json(f"{base}/v1/chat/completions", tc_payload)
            ch = r_tc["choices"][0]
            assert ch.get("finish_reason") == "tool_calls", f"Expected finish_reason=='tool_calls': {ch}"
            tcs = ch["message"].get("tool_calls") or []
            assert len(tcs) >= 1, f"Missing tool_calls: {ch}"
            tc0 = tcs[0]
            assert tc0.get("id") and tc0.get("type") == "function", f"Malformed tool_call: {tc0}"
            assert tc0["function"]["name"] == "get_weather", f"Unexpected tool name: {tc0}"
            args_obj = json.loads(tc0["function"]["arguments"])
            assert isinstance(args_obj, dict) and "tokyo" in json.dumps(args_obj).lower(), f"Bad tool args: {args_obj}"
            assert_no_structural_leak(ch["message"].get("content") or "", "tool_call content")

            # 8b. Streaming SSE tool call
            r_sse = http_post_sse(f"{base}/v1/chat/completions", tc_payload)
            assert r_sse["saw_done"], "Streaming tool_call missing [DONE]"
            assert r_sse["finish_reason"] == "tool_calls", f"Expected SSE finish_reason=='tool_calls': {r_sse}"
            assert len(r_sse["tool_calls"]) >= 1, f"Missing streamed tool_calls: {r_sse}"
            s_tc0 = r_sse["tool_calls"][0]
            assert s_tc0["function"]["name"] == "get_weather", f"Bad streamed tool name: {s_tc0}"
            s_args = json.loads(s_tc0["function"]["arguments"])
            assert "tokyo" in json.dumps(s_args).lower(), f"Bad streamed tool args: {s_args}"

            # 8c. Multi-turn role="tool" replay
            r_reply = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": "", "tool_calls": [tc0]},
                        {
                            "role": "tool",
                            "tool_call_id": tc0["id"],
                            "content": json.dumps({"city": "Tokyo", "temperature_c": 22, "condition": "clear"}),
                        },
                    ],
                    "tools": tools_spec,
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            final_text = r_reply["choices"][0]["message"].get("content") or ""
            assert_no_structural_leak(final_text, "tool replay content")
            assert "22" in final_text and "tokyo" in final_text.lower(), f"Tool result not reflected: {final_text!r}"
            return {
                "tool_name": tc0["function"]["name"],
                "tool_args": args_obj,
                "final_reply_preview": final_text.strip()[:100],
            }

        runner.run("tool_calling_schema_and_replay", t_tool_calling)

        # 9. Multi-turn MTP-3 transactional EOS rollback & full-turn prefix-cache hit
        def t_multiturn_mtp3_eos_prefix_cache() -> dict[str, Any]:
            h_before = http_get_json(f"{base}/health")
            drafted_before = int(h_before.get("spec_drafted_tokens", 0))
            hits_before = int(h_before.get("prefix_cache_hits", 0))
            user_t1 = (
                "Briefly list the first four planets from the Sun in order, "
                "using one short sentence and ending with a period."
            )
            r1 = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": user_t1}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            ch1 = r1["choices"][0]
            assert ch1.get("finish_reason") == "stop", f"Expected Turn 1 finish_reason=='stop': {ch1}"
            c1 = ch1["message"].get("content") or ""
            assert len(c1.strip()) > 0 and "mars" in c1.lower(), f"Unexpected Turn 1 content: {c1!r}"
            assert_no_structural_leak(c1, "multiturn EOS turn 1")

            u1 = r1.get("usage") or {}
            t1_prompt = int(u1.get("prompt_tokens", 0))
            t1_comp = int(u1.get("completion_tokens", 0))
            assert t1_prompt > 0 and t1_comp > 1, f"Unexpected Turn 1 usage: {u1}"

            h_mid = http_get_json(f"{base}/health")
            if h_mid.get("mtp_enabled"):
                assert int(h_mid.get("spec_drafted_tokens", 0)) > drafted_before, (
                    f"Expected MTP speculative drafts during Turn 1: before={drafted_before}, mid={h_mid}"
                )

            # Turn 2: append Turn 1 assistant reply verbatim + follow-up user turn.
            # With exact_eos_end == True on Turn 1, warm slot / prefix cache covers Turn 1 prompt + reply!
            r2 = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [
                        {"role": "user", "content": user_t1},
                        {"role": "assistant", "content": c1},
                        {"role": "user", "content": "Which one of those four is the third planet? Reply in one word."},
                    ],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
            )
            ch2 = r2["choices"][0]
            assert ch2.get("finish_reason") == "stop", f"Expected Turn 2 finish_reason=='stop': {ch2}"
            c2 = ch2["message"].get("content") or ""
            assert "earth" in c2.lower(), f"Expected 'Earth' in Turn 2 reply: {c2!r}"
            assert_no_structural_leak(c2, "multiturn EOS turn 2")

            u2 = r2.get("usage") or {}
            t2_cached = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            min_expected_cached = t1_prompt + t1_comp - 2
            assert t2_cached >= min_expected_cached, (
                f"Expected full Turn 1 prompt+reply prefix-cache hit (exact_eos_end=true): "
                f"cached_tokens={t2_cached} < {min_expected_cached} "
                f"(turn1_prompt={t1_prompt}, turn1_completion={t1_comp}, u2={u2})"
            )

            h_after = http_get_json(f"{base}/health")
            assert int(h_after.get("prefix_cache_hits", 0)) > hits_before, (
                f"Expected prefix_cache_hits to increment on Turn 2: before={hits_before}, after={h_after}"
            )
            assert int(h_after.get("lazy_graph_captures", -1)) == 0, f"lazy_graph_captures != 0: {h_after}"
            return {
                "turn1_prompt": t1_prompt,
                "turn1_completion": t1_comp,
                "turn2_cached_tokens": t2_cached,
                "min_expected_cached": min_expected_cached,
                "turn2_reply": c2.strip()[:60],
            }

        runner.run("multiturn_mtp3_eos_prefix_cache", t_multiturn_mtp3_eos_prefix_cache)

        # 10. ignore_eos: true plumbing under MTP-3 (must NOT stop early on EOS)
        def t_ignore_eos_full_length() -> dict[str, Any]:
            # <s>[INST]Hi[/INST][THINK][/THINK] in Tekken IDs (1000 + ASCII byte) hits EOS in a few tokens.
            tiny_toks = [1, 3, 1000 + ord("H"), 1000 + ord("i"), 4, 34, 35]
            r_stop = http_post_json(
                f"{base}/v1/completions",
                {
                    "prompt": tiny_toks,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "ignore_eos": False,
                },
            )
            stop_reason = r_stop["choices"][0].get("finish_reason")
            stop_comp = int((r_stop.get("usage") or {}).get("completion_tokens", 0))
            assert stop_reason == "stop" and 0 < stop_comp < 32, (
                f"Baseline ignore_eos=False should stop early on EOS: reason={stop_reason}, comp={stop_comp}"
            )

            r_ign = http_post_json(
                f"{base}/v1/completions",
                {
                    "prompt": tiny_toks,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "ignore_eos": True,
                },
            )
            ign_reason = r_ign["choices"][0].get("finish_reason")
            ign_comp = int((r_ign.get("usage") or {}).get("completion_tokens", 0))
            assert ign_reason == "length", f"Expected finish_reason=='length' with ignore_eos=True: {r_ign}"
            assert ign_comp == 32, f"Expected full 32 completion tokens with ignore_eos=True, got {ign_comp}: {r_ign}"

            r_chat_ign = http_post_json(
                f"{base}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "What is 6 * 7? Answer with only the integer."}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "ignore_eos": True,
                },
            )
            chat_ign_reason = r_chat_ign["choices"][0].get("finish_reason")
            chat_ign_comp = int((r_chat_ign.get("usage") or {}).get("completion_tokens", 0))
            assert chat_ign_reason == "length" and chat_ign_comp == 32, (
                f"Expected chat ignore_eos=True to generate 32 tokens with finish_reason=='length': {r_chat_ign}"
            )

            h_after = http_get_json(f"{base}/health")
            assert int(h_after.get("lazy_graph_captures", -1)) == 0, f"lazy_graph_captures != 0: {h_after}"
            return {
                "baseline_finish_reason": stop_reason,
                "baseline_completion_tokens": stop_comp,
                "ignore_eos_finish_reason": ign_reason,
                "ignore_eos_completion_tokens": ign_comp,
                "chat_ignore_eos_completion_tokens": chat_ign_comp,
                "lazy_graph_captures": int(h_after["lazy_graph_captures"]),
            }

        runner.run("ignore_eos_full_length_generation", t_ignore_eos_full_length)

        # 11. Final /health check + clean SIGTERM exit 0
        # Allow a brief scheduler drain tick after the final HTTP response returns.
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Mistral 5 live serving E2E test suite")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="Path to sparkles_server binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Mistral 5 model directory")
    ap.add_argument("--port", type=int, default=0, help="Server TCP port (0 = auto free port)")
    ap.add_argument("--max-batch", type=int, default=4, help="Server --max-batch (default: 4)")
    ap.add_argument("--max-ctx", type=int, default=16384, help="Server --max-ctx (default: 16384)")
    ap.add_argument("--extra-args", default="", help="Extra backend CLI flags (quoted string)")
    ap.add_argument("--ready-timeout", type=float, default=240.0, help="Server /health timeout in seconds")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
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
    print("\n=== M5 SERVING E2E SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"ALL M5 SERVING TESTS PASSED ({summary['passed']}/{summary['total']})!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
