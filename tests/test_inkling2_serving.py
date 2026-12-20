#!/usr/bin/env python3
"""
Sprint 6C v1.5.0 Serving Certification Suite for thinkingmachines/Inkling-2-Mini.

Certifies:
  1. Anthropic POST /v1/messages:
     - ordinary reply, thinking content / SSE reasoning deltas (zero leaked structural tokens),
       named SSE events, tool_use + tool_result multi-turn replay, stop_sequences, HTTP 400 validation.
  2. OpenAI POST /v1/responses:
     - text, named SSE events, previous_response_id multi-turn chaining, function_call +
       function_call_output replay, unknown predecessor HTTP 400.
  3. presence_penalty ([-2.0, 2.0] + presence_reset):
     - bit-exact 0.0 vs omitted (greedy & seeded stochastic), signed range validation (reject 2.5/-2.5 -> 400),
       presence_reset across turns, greedy & seeded stochastic repetition suppression (+1.5),
       and lazy_graph_captures == 0.
  4. --kv-disk-dir Persistent Hybrid Prefix/KV Cache:
     - Server #1 (--kv-fp8 --dense-int8 --dspark-nvfp4 --kv-disk-dir ...): short-SWA + partial-tail + 4K prompts,
       verifies kv_disk_writes > 0.
     - Server #2 (cold restart, same --kv-disk-dir): verifies kv_disk_hits > 0, exact greedy token parity vs cold
       prefill, and substantial TTFT drop on the 4K prompt.
     - Corrupted .skv payload rejection (graceful fallback without crash) and changed-fingerprint (--kv-bf16) miss.
  5. (--mode initcheck) Short-SWA + Partial-Tail compute-sanitizer --tool initcheck gate:
     - 1-slot --no-graph spill + restore of a short non-page-aligned prompt (< 1024 SWA, T % 16 != 0),
       verifying 0 uninitialized reads.
"""
from __future__ import annotations

import argparse
import atexit
import glob
import json
import math
import os
import shutil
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

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("INKLING2_MODEL", str(ROOT / "models" / "Inkling-2-Mini"))
DEFAULT_SERVER = str(ROOT / "build" / "sparkles_server")

_ACTIVE_PROCS: list[tuple[subprocess.Popen, Path | None]] = []


def _cleanup_all() -> None:
    for p, _ in list(_ACTIVE_PROCS):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10.0)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=5.0)
                except Exception:
                    pass
    _ACTIVE_PROCS.clear()


atexit.register(_cleanup_all)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def http_post_raw(url: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def http_post_json(url: str, payload: dict, timeout: float = 180.0) -> dict:
    status, body = http_post_raw(url, payload, timeout=timeout)
    if status != 200:
        raise AssertionError(f"POST {url} returned HTTP {status}: {body}")
    return body


def http_post_named_sse(url: str, payload: dict, timeout: float = 180.0) -> list[tuple[str, dict]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    events: list[tuple[str, dict]] = []
    cur_event = ""
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if not line:
                continue
            if line.startswith("event: "):
                cur_event = line[7:].strip()
            elif line.startswith("data: "):
                dstr = line[6:].strip()
                if dstr == "[DONE]":
                    break
                events.append((cur_event, json.loads(dstr)))
    return events


def http_post_chat_timed(base: str, payload: dict, timeout: float = 180.0) -> tuple[dict, float, float]:
    """Send streaming chat completion to measure exact TTFT and reconstruct content + usage."""
    pl = dict(payload)
    pl["stream"] = True
    pl["stream_options"] = {"include_usage": True}
    data = json.dumps(pl).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = 0.0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if not line.startswith("data: "):
                continue
            dstr = line[6:].strip()
            if dstr == "[DONE]":
                break
            chunk = json.loads(dstr)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt and ttft_ms == 0.0:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                if delta.get("content"):
                    content_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
    total_ms = (time.monotonic() - t0) * 1000.0
    if ttft_ms == 0.0:
        ttft_ms = total_ms
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "usage": usage,
    }, ttft_ms, total_ms


def launch_server(
    server_bin: str,
    model_path: str,
    extra_args: list[str],
    label: str,
    max_batch: int = 8,
    max_ctx: int = 16384,
    kv_pages: int = 4096,
    prefix_cmd: list[str] | None = None,
    env: dict[str, str] | None = None,
    ready_timeout: float = 240.0,
) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = (prefix_cmd or []) + [
        server_bin,
        "--arch", "inkling2",
        "--model", model_path,
        "--max-batch", str(max_batch),
        "--max-ctx", str(max_ctx),
        "--kv-pages", str(kv_pages),
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args
    print(f"[TEST:{label}] Launching: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"ink2_v15_{label}_{port}.log"
    log_fh = open(log_path, "w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )
    log_fh.close()
    proc._ink2_log_path = log_path  # type: ignore[attr-defined]
    proc._ink2_wrapped = bool(prefix_cmd)  # type: ignore[attr-defined]
    _ACTIVE_PROCS.append((proc, log_path))
    t0 = time.monotonic()
    while time.monotonic() - t0 < ready_timeout:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(
                f"Server ({label}) exited early (rc={proc.returncode}):\n{log_txt[-4000:]}"
            )
        try:
            h = http_get_json(f"{base}/health", timeout=3.0)
            if h.get("status") == "ok":
                print(
                    f"[TEST:{label}] Ready in {time.monotonic() - t0:.1f}s "
                    f"(arch={h.get('model_arch')}, dspark={h.get('dspark')}, kv_fp8={h.get('kv_fp8')}, "
                    f"lazy_caps={h.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base, h
        except Exception:
            time.sleep(0.3)
    stop_server(proc, label)
    raise RuntimeError(f"Server ({label}) timed out waiting for /health after {ready_timeout:.0f}s")


def stop_server(proc: subprocess.Popen, label: str, timeout: float = 30.0) -> tuple[int, str, str]:
    log_path: Path | None = getattr(proc, "_ink2_log_path", None)
    wrapped: bool = bool(getattr(proc, "_ink2_wrapped", False))
    _ACTIVE_PROCS[:] = [(p, lp) for (p, lp) in _ACTIVE_PROCS if p is not proc]
    if proc.poll() is None:
        if wrapped:
            # Signal ONLY sparkles_server inside this process group so compute-sanitizer finishes cleanly.
            subprocess.run(["pkill", "-TERM", "-g", str(proc.pid), "-x", "sparkles_server"], check=False)
        else:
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
    # Wait briefly for any remaining descendant in the process group to exit (e.g. disk flush teardown)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            break
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    log_txt = ""
    if log_path and log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        try:
            log_path.unlink()
        except OSError:
            pass
    print(f"[TEST:{label}] Stopped cleanly (rc={proc.returncode})", flush=True)
    return proc.returncode, log_txt, ""


def assert_no_structural_leak(text: str, ctx: str) -> None:
    for marker in ("<|content_", "<|message_", "<|end_message|>", "<|bos|>"):
        assert marker not in text, f"Leaked structural token {marker!r} in {ctx}: {text!r}"


def _combined_msg_text(msg: dict) -> str:
    return (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")


def run_presence_penalty_tests(base: str, label: str) -> dict:
    print(f"\n=== 1. presence_penalty Tests ({label}) ===", flush=True)

    # 1a. Bit-exact 0.0 vs omitted (greedy)
    p_base = {
        "messages": [{"role": "user", "content": "Explain in 2 short sentences why hash tables give O(1) lookup."}],
        "reasoning_effort": "none",
        "max_tokens": 128,
        "temperature": 0.0,
    }
    r_omit = http_post_json(f"{base}/v1/chat/completions", p_base)
    r_zero = http_post_json(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": 0.0})
    m_omit = r_omit["choices"][0]["message"]
    m_zero = r_zero["choices"][0]["message"]
    txt_omit = _combined_msg_text(m_omit).strip()
    txt_zero = _combined_msg_text(m_zero).strip()
    assert m_omit.get("content") == m_zero.get("content") and m_omit.get("reasoning_content") == m_zero.get("reasoning_content") and len(txt_omit) > 0, (
        f"Greedy presence_penalty=0.0 mismatch:\n{m_omit!r}\nvs\n{m_zero!r}"
    )
    print(f"  [PASS] Greedy presence_penalty=0.0 bit-exact vs omitted ({len(txt_omit)} chars)")

    # 1b. Bit-exact 0.0 vs omitted (seeded stochastic)
    p_stoch = {
        "messages": [{"role": "user", "content": "List 5 colors in a short sentence."}],
        "reasoning_effort": "none",
        "max_tokens": 96,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "seed": 12345,
    }
    rs_omit = http_post_json(f"{base}/v1/chat/completions", p_stoch)
    rs_zero = http_post_json(f"{base}/v1/chat/completions", {**p_stoch, "presence_penalty": 0.0})
    ms_omit = rs_omit["choices"][0]["message"]
    ms_zero = rs_zero["choices"][0]["message"]
    stxt_omit = _combined_msg_text(ms_omit).strip()
    assert ms_omit.get("content") == ms_zero.get("content") and ms_omit.get("reasoning_content") == ms_zero.get("reasoning_content") and len(stxt_omit) > 0, (
        f"Stochastic presence_penalty=0.0 mismatch:\n{ms_omit!r}\nvs\n{ms_zero!r}"
    )
    print(f"  [PASS] Seeded stochastic presence_penalty=0.0 bit-exact vs omitted ({len(stxt_omit)} chars)")

    # 1c. Greedy repetition suppression / lexical diversification with presence_penalty=+1.5
    rep_prompt = {
        "messages": [
            {
                "role": "user",
                "content": "Write 8 short lines where each line starts with 'The rain falls on' and names a place in London.",
            }
        ],
        "reasoning_effort": "none",
        "max_tokens": 160,
        "temperature": 0.0,
    }
    r_rep0 = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 0.0})
    r_rep15 = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 1.5})
    t0 = _combined_msg_text(r_rep0["choices"][0]["message"])
    t15 = _combined_msg_text(r_rep15["choices"][0]["message"])
    w0 = [w.strip(".,!?;:\"'()-*").lower() for w in t0.split() if w.strip(".,!?;:\"'()-*")]
    w15 = [w.strip(".,!?;:\"'()-*").lower() for w in t15.split() if w.strip(".,!?;:\"'()-*")]
    u0 = len(set(w0)) / max(len(w0), 1)
    u15 = len(set(w15)) / max(len(w15), 1)
    print(f"  [INFO] Greedy unique-word ratio: pp=0.0 -> {u0:.3f} ({len(set(w0))}/{len(w0)}), pp=1.5 -> {u15:.3f} ({len(set(w15))}/{len(w15)})")
    assert t0 != t15, "presence_penalty=1.5 had zero effect on greedy output!"
    assert u15 > u0, f"Expected presence_penalty=1.5 to increase unique-word ratio ({u15:.3f} not > {u0:.3f})"
    print(f"  [PASS] Greedy presence_penalty=1.5 suppressed repeats & raised lexical diversity ({u0:.3f} -> {u15:.3f})")

    # 1d. Seeded stochastic divergence + repetition suppression with presence_penalty=+1.5
    # Evaluate mean unique-word ratio across 3 deterministic seeds (777, 778, 779) to avoid
    # single-seed thinking-length variance, while keeping seed=777's exact output for reused-slot parity.
    rep_stoch = {
        **rep_prompt,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "seed": 777,
    }
    su0_list, su15_list = [], []
    st0, st15 = "", ""
    for s_val in (777, 778, 779):
        rs0 = http_post_json(f"{base}/v1/chat/completions", {**rep_stoch, "seed": s_val, "presence_penalty": 0.0})
        rs15 = http_post_json(f"{base}/v1/chat/completions", {**rep_stoch, "seed": s_val, "presence_penalty": 1.5})
        t_s0 = _combined_msg_text(rs0["choices"][0]["message"])
        t_s15 = _combined_msg_text(rs15["choices"][0]["message"])
        if s_val == 777:
            st0, st15 = t_s0, t_s15
        assert t_s0 != t_s15, f"presence_penalty=1.5 had zero effect on stochastic seed={s_val}!"
        w_s0 = [w.strip(".,!?;:\"'()-*").lower() for w in t_s0.split() if w.strip(".,!?;:\"'()-*")]
        w_s15 = [w.strip(".,!?;:\"'()-*").lower() for w in t_s15.split() if w.strip(".,!?;:\"'()-*")]
        su0_list.append(len(set(w_s0)) / max(len(w_s0), 1))
        su15_list.append(len(set(w_s15)) / max(len(w_s15), 1))
    su0 = sum(su0_list) / len(su0_list)
    su15 = sum(su15_list) / len(su15_list)
    print(f"  [INFO] Stochastic 3-seed mean unique-word ratio: pp=0.0 -> {su0:.3f}, pp=1.5 -> {su15:.3f}")
    assert su15 > su0, f"Expected stochastic presence_penalty=1.5 to increase 3-seed mean unique-word ratio ({su15:.3f} not > {su0:.3f})"
    print(f"  [PASS] Seeded stochastic presence_penalty=1.5 suppressed repeats & raised lexical diversity ({su0:.3f} -> {su15:.3f})")

    # 1e. presence_reset across turns (including reused-slot nonzero presence_penalty=+1.5!) & negative boundary (-1.5)
    r_rep0_again = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 0.0})
    assert _combined_msg_text(r_rep0_again["choices"][0]["message"]) == t0, (
        "Follow-up turn pp=0.0 diverged from baseline (presence_reset failed)!"
    )
    # Reused-slot nonzero presence_reset: pollute slot bitset with a different prompt, then re-run pp=+1.5
    # (both greedy and seeded stochastic) and assert bit-exact parity vs fresh-slot pp=+1.5!
    pollute_prompt = {
        "messages": [
            {
                "role": "user",
                "content": "Write 6 bullet points about umbrellas, puddles, rain, London streets, clouds, and fog.",
            }
        ],
        "reasoning_effort": "none",
        "max_tokens": 160,
        "temperature": 0.0,
        "presence_penalty": 0.0,
    }
    _ = http_post_json(f"{base}/v1/chat/completions", pollute_prompt)
    r_rep15_reused = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 1.5})
    t15_reused = _combined_msg_text(r_rep15_reused["choices"][0]["message"])
    assert t15_reused == t15, (
        f"Reused-slot greedy presence_penalty=+1.5 diverged from fresh slot (GPU presence_reset bug)!\n"
        f"FRESH:  {t15!r}\nREUSED: {t15_reused!r}"
    )
    _ = http_post_json(f"{base}/v1/chat/completions", pollute_prompt)
    rs_rep15_reused = http_post_json(f"{base}/v1/chat/completions", {**rep_stoch, "presence_penalty": 1.5})
    st15_reused = _combined_msg_text(rs_rep15_reused["choices"][0]["message"])
    assert st15_reused == st15, (
        f"Reused-slot stochastic presence_penalty=+1.5 diverged from fresh slot (GPU presence_reset bug)!\n"
        f"FRESH:  {st15!r}\nREUSED: {st15_reused!r}"
    )
    r_neg = http_post_json(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": -1.5})
    assert len(_combined_msg_text(r_neg["choices"][0]["message"]).strip()) > 0
    print("  [PASS] presence_reset across turns (fresh vs reused slot @ pp=+1.5 greedy & stochastic) & pp=-1.5 verified")

    # 1f. Signed range [-2.0, 2.0] validation -> 400
    code_hi, err_hi = http_post_raw(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": 2.5})
    assert code_hi == 400, f"Expected HTTP 400 for presence_penalty=2.5, got {code_hi}: {err_hi}"
    code_lo, err_lo = http_post_raw(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": -2.5})
    assert code_lo == 400, f"Expected HTTP 400 for presence_penalty=-2.5, got {code_lo}: {err_lo}"
    print("  [PASS] presence_penalty out-of-range (2.5, -2.5) rejected with HTTP 400")

    h = http_get_json(f"{base}/health")
    assert h.get("lazy_graph_captures", -1) == 0, f"lazy_graph_captures != 0: {h.get('lazy_graph_captures')}"
    print(f"  [PASS] lazy_graph_captures == 0 ({label})")
    return {"greedy_uniq_0": round(u0, 3), "greedy_uniq_15": round(u15, 3), "stoch_uniq_0": round(su0, 3), "stoch_uniq_15": round(su15, 3)}


def run_anthropic_messages_tests(base: str) -> dict:
    print("\n=== 2. Anthropic POST /v1/messages Tests ===", flush=True)

    # 2a. Ordinary non-streaming reply
    r1 = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Inkling-2-Mini",
            "max_tokens": 256,
            "system": "You are a concise assistant.",
            "messages": [{"role": "user", "content": "What is 6 * 7? Answer with just the number."}],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    assert r1["id"].startswith("msg_"), f"Bad Anthropic id: {r1}"
    assert r1["type"] == "message" and r1["role"] == "assistant"
    assert r1["stop_reason"] == "end_turn", f"Unexpected stop_reason: {r1['stop_reason']}"
    text_blocks = [b for b in r1["content"] if b["type"] == "text"]
    assert text_blocks and "42" in text_blocks[0]["text"], f"Expected 42: {r1['content']}"
    assert_no_structural_leak(text_blocks[0]["text"], "/v1/messages basic")
    print(f"  [PASS] Non-streaming /v1/messages basic: {text_blocks[0]['text']!r}")

    # 2b. Non-streaming with thinking enabled (no leaked structural tokens)
    r_think = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Inkling-2-Mini",
            "max_tokens": 384,
            "messages": [{"role": "user", "content": "What is 17 + 25? Reply briefly."}],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
        },
    )
    t_blocks = [b for b in r_think["content"] if b["type"] == "thinking"]
    a_blocks = [b for b in r_think["content"] if b["type"] == "text"]
    assert t_blocks and len(t_blocks[0]["thinking"]) > 0, f"Missing thinking block: {r_think['content']}"
    assert a_blocks and "42" in a_blocks[0]["text"], f"Missing 42 in answer: {r_think['content']}"
    assert_no_structural_leak(t_blocks[0]["thinking"], "/v1/messages thinking")
    assert_no_structural_leak(a_blocks[0]["text"], "/v1/messages thinking text")
    print(f"  [PASS] Non-streaming /v1/messages thinking ({len(t_blocks[0]['thinking'])} chars thinking + text)")

    # 2c. Streaming SSE with thinking enabled + named events
    evs = http_post_named_sse(
        f"{base}/v1/messages",
        {
            "model": "Inkling-2-Mini",
            "max_tokens": 384,
            "messages": [{"role": "user", "content": "What is 10 + 15? Reply briefly."}],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "stream": True,
        },
    )
    ev_names = [e[0] for e in evs]
    assert ev_names[0] == "message_start", f"First event must be message_start: {ev_names[:5]}"
    assert "content_block_start" in ev_names
    assert "content_block_delta" in ev_names
    assert "content_block_stop" in ev_names
    assert "message_delta" in ev_names
    assert ev_names[-1] == "message_stop", f"Last event must be message_stop: {ev_names[-3:]}"
    delta_types = {e[1]["delta"]["type"] for e in evs if e[0] == "content_block_delta"}
    assert "text_delta" in delta_types, f"Missing text_delta: {delta_types}"
    assert "thinking_delta" in delta_types, f"Missing thinking_delta: {delta_types}"
    stream_think = "".join(
        e[1]["delta"]["thinking"]
        for e in evs
        if e[0] == "content_block_delta" and e[1]["delta"]["type"] == "thinking_delta"
    )
    stream_text = "".join(
        e[1]["delta"]["text"]
        for e in evs
        if e[0] == "content_block_delta" and e[1]["delta"]["type"] == "text_delta"
    )
    assert_no_structural_leak(stream_think, "/v1/messages SSE thinking")
    assert_no_structural_leak(stream_text, "/v1/messages SSE text")
    assert "25" in stream_text, f"Expected 25 in streamed text: {stream_text!r}"
    print(f"  [PASS] Streaming SSE /v1/messages ({len(evs)} events, deltas={sorted(delta_types)}, text={stream_text!r})")

    # 2d. Tool use + tool_result multi-turn replay
    weather_tool = {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    }
    sys_blocks = [{"type": "text", "text": "You are a helpful assistant. Call get_weather when asked about weather."}]
    r_tu = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Inkling-2-Mini",
            "max_tokens": 256,
            "system": sys_blocks,
            "messages": [{"role": "user", "content": "What is the weather in Tokyo right now?"}],
            "tools": [weather_tool],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    assert r_tu["stop_reason"] == "tool_use", f"Expected stop_reason=tool_use: {r_tu}"
    tu_blocks = [b for b in r_tu["content"] if b["type"] == "tool_use"]
    assert len(tu_blocks) >= 1 and tu_blocks[0]["name"] == "get_weather", f"Bad tool_use: {r_tu['content']}"
    tu = tu_blocks[0]
    assert isinstance(tu["input"], dict) and "tokyo" in json.dumps(tu["input"]).lower(), f"Bad input: {tu}"
    print(f"  [PASS] /v1/messages tool_use: {tu['name']}({tu['input']})")

    r_tr = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Inkling-2-Mini",
            "max_tokens": 256,
            "system": sys_blocks,
            "messages": [
                {"role": "user", "content": "What is the weather in Tokyo right now?"},
                {"role": "assistant", "content": [tu]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tu["id"],
                            "content": '{"temperature_c": 23, "condition": "sunny"}',
                        }
                    ],
                },
            ],
            "tools": [weather_tool],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    tr_text = "".join(b["text"] for b in r_tr["content"] if b["type"] == "text")
    assert_no_structural_leak(tr_text, "/v1/messages tool_result")
    assert "23" in tr_text and "sun" in tr_text.lower(), f"Tool result not reflected: {tr_text!r}"
    print(f"  [PASS] /v1/messages tool_result replay (cache_read={r_tr['usage'].get('cache_read_input_tokens')}, text={tr_text!r})")

    # 2e. Invalid request -> HTTP 400 Anthropic error format
    code1, err1 = http_post_raw(
        f"{base}/v1/messages",
        {"model": "Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}]},  # missing max_tokens
    )
    assert code1 == 400 and err1.get("type") == "error" and err1["error"]["type"] == "invalid_request_error", (
        f"Expected Anthropic 400, got {code1}: {err1}"
    )
    code2, err2 = http_post_raw(
        f"{base}/v1/messages",
        {"model": "Inkling-2-Mini", "max_tokens": 16, "messages": []},
    )
    assert code2 == 400 and err2.get("type") == "error" and err2["error"]["type"] == "invalid_request_error"
    print("  [PASS] /v1/messages HTTP 400 invalid request validated")
    return {"sse_events": len(evs), "cache_read": r_tr["usage"].get("cache_read_input_tokens", 0)}


def run_openai_responses_tests(base: str) -> dict:
    print("\n=== 3. OpenAI POST /v1/responses Tests ===", flush=True)

    # 3a. Non-streaming text
    r1 = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Inkling-2-Mini",
            "instructions": "You are a concise assistant.",
            "input": "What is the capital of France? Answer in one word.",
            "max_output_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert r1["id"].startswith("resp_"), f"Bad resp id: {r1}"
    assert r1["object"] == "response" and r1["status"] == "completed"
    assert "paris" in r1["output_text"].lower(), f"Bad output_text: {r1['output_text']!r}"
    assert_no_structural_leak(r1["output_text"], "/v1/responses basic")
    print(f"  [PASS] Non-streaming /v1/responses basic: {r1['output_text']!r}")

    # 3b. Streaming SSE + previous_response_id chaining
    turn1_prompt = "The project codename is ORION-42 and its lead engineer is Ada. Reply with just Noted."
    evs = http_post_named_sse(
        f"{base}/v1/responses",
        {
            "model": "Inkling-2-Mini",
            "input": turn1_prompt,
            "max_output_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
            "stream": True,
        },
    )
    ev_names = [e[0] for e in evs]
    assert ev_names[0] == "response.created"
    assert "response.output_text.delta" in ev_names
    assert ev_names[-1] == "response.completed"
    stream_resp_id = evs[-1][1]["response"]["id"]
    stream_text = "".join(e[1]["delta"] for e in evs if e[0] == "response.output_text.delta")
    assert_no_structural_leak(stream_text, "/v1/responses SSE")
    print(f"  [PASS] Streaming SSE /v1/responses ({len(evs)} events, id={stream_resp_id}, text={stream_text!r})")

    turn2_prompt = "What is the project codename and who is the lead engineer?"
    r_cont = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Inkling-2-Mini",
            "previous_response_id": stream_resp_id,
            "input": turn2_prompt,
            "max_output_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert r_cont["previous_response_id"] == stream_resp_id
    assert "ORION-42" in r_cont["output_text"] and "Ada" in r_cont["output_text"], (
        f"previous_response_id lost memory: {r_cont['output_text']!r}"
    )
    print(
        f"  [PASS] /v1/responses previous_response_id chaining "
        f"(cached={r_cont['usage']['input_tokens_details']['cached_tokens']}, text={r_cont['output_text']!r})"
    )

    # 3c. Function call + function_call_output replay
    fn_tool = {
        "type": "function",
        "name": "get_stock_price",
        "description": "Look up a stock ticker price.",
        "parameters": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
    }
    evs_fc = http_post_named_sse(
        f"{base}/v1/responses",
        {
            "model": "Inkling-2-Mini",
            "input": "Check the stock price of NVDA.",
            "tools": [fn_tool],
            "tool_choice": {"type": "function", "name": "get_stock_price"},
            "max_output_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
            "stream": True,
        },
    )
    fc_ev_names = [e[0] for e in evs_fc]
    assert "response.function_call_arguments.delta" in fc_ev_names, f"Missing fc delta: {fc_ev_names}"
    assert fc_ev_names[-1] == "response.completed"
    completed_resp = evs_fc[-1][1]["response"]
    fc_items = [it for it in completed_resp["output"] if it["type"] == "function_call"]
    assert len(fc_items) >= 1 and fc_items[0]["name"] == "get_stock_price"
    fc_args = json.loads(fc_items[0]["arguments"])
    assert "nvda" in json.dumps(fc_args).lower(), f"Bad fc args: {fc_args}"
    print(f"  [PASS] /v1/responses function_call: {fc_items[0]['name']}({fc_args})")

    r_fco = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Inkling-2-Mini",
            "previous_response_id": completed_resp["id"],
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": fc_items[0]["call_id"],
                    "output": '{"symbol": "NVDA", "price": 195.50}',
                }
            ],
            "tools": [fn_tool],
            "max_output_tokens": 256,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert "195.5" in r_fco["output_text"], f"function_call_output not reflected: {r_fco['output_text']!r}"
    print(f"  [PASS] /v1/responses function_call_output replay: {r_fco['output_text']!r}")

    # 3d. Unknown predecessor -> HTTP 400
    code_bad, err_bad = http_post_raw(
        f"{base}/v1/responses",
        {"model": "Inkling-2-Mini", "previous_response_id": "resp_nonexistent_999", "input": "hello"},
    )
    assert code_bad == 400, f"Expected HTTP 400 for unknown previous_response_id, got {code_bad}: {err_bad}"
    print("  [PASS] /v1/responses HTTP 400 unknown predecessor validated")
    return {"sse_events": len(evs)}


def build_short_partial_prompt() -> str:
    """Build a prompt with 512 < T < 1024 tokens and T % 16 != 0 (short-SWA + partial tail page)."""
    header = (
        "You are reviewing a concise GPU architecture briefing for Project NOVA-7. "
        "Remember the token tag: NOVA-SIGMA-409. Briefing notes:\n"
    )
    lines = []
    for i in range(1, 22):
        lines.append(
            f"- Note {i:02d}: SM121 warp-tiled block-{16 if i % 2 == 0 else 32} "
            f"sliding-window ring layer {i} preserves exact causal ordering across speculative verification.\n"
        )
    footer = "\nQuestion: What is the token tag for Project NOVA-7? Reply in one short sentence."
    return header + "".join(lines) + footer


def build_4k_prompt() -> str:
    header = (
        "You are auditing a distributed telemetry log for Project HELIOS-9. "
        "Remember the critical verification code: HELIOS-ALPHA-7391. "
        "Below are archival system ledger entries:\n\n"
    )
    lines = []
    for i in range(1, 156):
        lines.append(
            f"[ENTRY {i:04d}] subsystem=storage_ring_{i%11:02d} region=eu-west-{i%4} "
            f"checksum=0x{(i*2654435761) & 0xFFFFFFFF:08x} latency_ms={(i*17)%97}.{i%10} "
            f"status=NOMINAL note=verified_block_integrity_epoch_{i//7}\n"
        )
    footer = (
        "\nQuestion: What is the critical verification code for Project HELIOS-9, "
        "and what was the status of ENTRY 0050? Answer concisely in one sentence."
    )
    return header + "".join(lines) + footer


def run_kv_disk_persistence_tests(server_bin: str, model_path: str, disk_dir: Path) -> dict:
    print(f"\n=== 4. --kv-disk-dir Cold-Restart Persistence Tests ({disk_dir}) ===", flush=True)
    if disk_dir.exists():
        shutil.rmtree(disk_dir)
    disk_dir.mkdir(parents=True, exist_ok=True)

    # Prompts:
    #   (1) short_partial: ~700-token system prompt (< 1024 SWA, >= 512 min, T % 16 != 0 partial tail page!)
    #       saved at the exact system-turn boundary during prefill, restored on cold restart!
    #   (2) long_8k: ~8400 tokens (> 1024 SWA); periodic 8192 checkpoint spills and restores on cold restart.
    short_sys = build_short_partial_prompt()
    short_msgs = [
        {"role": "system", "content": short_sys},
        {"role": "user", "content": "What is the token tag for Project NOVA-7? Reply in one short sentence."},
    ]
    long_prompt = build_4k_prompt()

    common_flags = [
        "--kv-fp8",
        "--dense-int8",
        "--dspark-nvfp4",
        "--prefix-cache-slots", "4",
        "--kv-disk-dir", str(disk_dir),
        "--kv-disk-max-gb", "16",
    ]

    # --- Server #1: cold prefill + live eviction spill + shutdown flush ---
    cold_outputs: dict[str, tuple[str, str]] = {}
    cold_ttfts: dict[str, float] = {}
    prompt_toks: dict[str, int] = {}
    spills1 = 0
    proc1 = None
    try:
        proc1, base1, _ = launch_server(
            server_bin, model_path, common_flags, "kvdisk-srv1", max_batch=4, max_ctx=16384, kv_pages=2048
        )
        # 1a. short_partial (system turn boundary at ~720 tok < 1024 SWA, partial tail page)
        res_s1, ttft_s1, tot_s1 = http_post_chat_timed(
            base1,
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        cold_outputs["short_partial"] = (res_s1["content"], res_s1["reasoning_content"])
        cold_ttfts["short_partial"] = ttft_s1
        prompt_toks["short_partial"] = int(res_s1["usage"].get("prompt_tokens", 0))
        assert "NOVA-SIGMA-409" in res_s1["content"], f"short_partial missed tag: {res_s1}"
        print(
            f"  [SRV1:short_partial] prompt_toks={prompt_toks['short_partial']} "
            f"(mod16={prompt_toks['short_partial']%16}) TTFT={ttft_s1:.1f}ms "
            f"content={res_s1['content']!r}",
            flush=True,
        )
        assert 512 <= prompt_toks["short_partial"] < 1024 and (prompt_toks["short_partial"] % 16) != 0, (
            f"Expected short_partial prompt in [512, 1024) with mod16!=0, got {prompt_toks['short_partial']}"
        )

        # 1b. long_8k (~8400 tokens -> periodic 8192 checkpoint + end-of-turn)
        res_l, ttft_l, tot_l = http_post_chat_timed(
            base1,
            {
                "messages": [{"role": "user", "content": long_prompt}],
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        cold_outputs["long_4k"] = (res_l["content"], res_l["reasoning_content"])
        cold_ttfts["long_4k"] = ttft_l
        prompt_toks["long_4k"] = int(res_l["usage"].get("prompt_tokens", 0))
        print(
            f"  [SRV1:long_4k] prompt_toks={prompt_toks['long_4k']} (mod16={prompt_toks['long_4k']%16}) "
            f"TTFT={ttft_l:.1f}ms total={tot_l:.1f}ms",
            flush=True,
        )
        assert "HELIOS-ALPHA-7391" in _combined_msg_text(res_l), f"4K needle missed on cold prefill: {res_l!r}"

        # 1c. Trigger live eviction spills (> 512 tok each)
        for tag, num in [("VEGA-8", "812"), ("LYRA-3", "915")]:
            evict_prompt = build_short_partial_prompt().replace("NOVA-7", tag).replace("409", num)
            http_post_chat_timed(
                base1,
                {
                    "messages": [{"role": "user", "content": evict_prompt}],
                    "reasoning_effort": "none",
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
            )
            time.sleep(1.0)
        h1 = http_get_json(f"{base1}/health")
        spills1 = int(h1.get("kv_disk_spills", 0))
        print(f"  [SRV1] kv_disk_spills={spills1}, kv_disk_entries={h1.get('kv_disk_entries')}", flush=True)
        assert spills1 > 0, f"Expected kv_disk_spills > 0 on Server #1: {h1}"
    finally:
        if proc1 is not None:
            stop_server(proc1, "kvdisk-srv1")

    skv_files = sorted(glob.glob(str(disk_dir / "**" / "*.skv"), recursive=True))
    print(f"  [DISK] Found {len(skv_files)} .skv file(s) on disk after Server #1 shutdown", flush=True)
    assert len(skv_files) >= 2, f"Expected >= 2 .skv files on disk, found {skv_files}"

    # --- Server #2: cold restart with SAME --kv-disk-dir -> verify hits, parity, TTFT drop ---
    warm_ttfts: dict[str, float] = {}
    hits2 = 0
    proc2 = None
    try:
        proc2, base2, h2_init = launch_server(
            server_bin, model_path, common_flags, "kvdisk-srv2", max_batch=4, max_ctx=16384, kv_pages=2048
        )
        print(f"  [SRV2:init] kv_disk_entries={h2_init.get('kv_disk_entries')}", flush=True)

        # 2a. short_partial -> restores short-SWA + partial-tail system checkpoint from disk!
        res_s2, ttft_s2, _ = http_post_chat_timed(
            base2,
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        warm_ttfts["short_partial"] = ttft_s2
        cached_s2 = int((res_s2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        print(
            f"  [SRV2:short_partial] cached={cached_s2}/{res_s2['usage'].get('prompt_tokens')} "
            f"(cached_mod16={cached_s2%16}) TTFT={ttft_s2:.1f}ms "
            f"(cold={cold_ttfts['short_partial']:.1f}ms, speedup={cold_ttfts['short_partial']/max(ttft_s2,0.1):.2f}x)",
            flush=True,
        )
        assert (res_s2["content"], res_s2["reasoning_content"]) == cold_outputs["short_partial"], (
            f"Cold-restart greedy parity MISMATCH for short_partial!\n"
            f"COLD: {cold_outputs['short_partial']!r}\nWARM: {(res_s2['content'], res_s2['reasoning_content'])!r}"
        )
        assert 512 <= cached_s2 < 1024 and (cached_s2 % 16) != 0, (
            f"Expected short_partial disk hit in [512, 1024) with mod16!=0, got {cached_s2}"
        )

        # 2b. long_8k -> restores 8192-token periodic checkpoint from disk with huge TTFT drop & exact parity!
        res_l2, ttft_l2, _ = http_post_chat_timed(
            base2,
            {
                "messages": [{"role": "user", "content": long_prompt}],
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        warm_ttfts["long_4k"] = ttft_l2
        cached_l2 = int((res_l2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        print(
            f"  [SRV2:long_4k] cached={cached_l2}/{res_l2['usage'].get('prompt_tokens')} "
            f"TTFT={ttft_l2:.1f}ms (cold={cold_ttfts['long_4k']:.1f}ms, speedup={cold_ttfts['long_4k']/max(ttft_l2,0.1):.2f}x)",
            flush=True,
        )
        assert (res_l2["content"], res_l2["reasoning_content"]) == cold_outputs["long_4k"], (
            f"Cold-restart greedy parity MISMATCH for long_4k!\n"
            f"COLD: {cold_outputs['long_4k']!r}\nWARM: {(res_l2['content'], res_l2['reasoning_content'])!r}"
        )
        assert cached_l2 >= 8192, f"Expected long_8k cached_tokens >= 8192 on Server #2: {res_l2['usage']}"

        h2 = http_get_json(f"{base2}/health")
        hits2 = int(h2.get("kv_disk_hits", 0))
        print(
            f"  [PASS] Server #2 cold-restart parity 100% EXACT! kv_disk_hits={hits2}, "
            f"4K TTFT {cold_ttfts['long_4k']:.1f}ms -> {warm_ttfts['long_4k']:.1f}ms "
            f"({cold_ttfts['long_4k']/max(warm_ttfts['long_4k'],0.1):.2f}x faster)",
            flush=True,
        )
        assert hits2 >= 2, f"Expected kv_disk_hits >= 2 on Server #2: {h2}"
        assert warm_ttfts["long_4k"] < cold_ttfts["long_4k"] * 0.65, (
            f"Expected substantial 4K TTFT drop: warm={warm_ttfts['long_4k']:.1f}ms vs cold={cold_ttfts['long_4k']:.1f}ms"
        )
    finally:
        if proc2 is not None:
            stop_server(proc2, "kvdisk-srv2")

    # --- Server #3: Changed fingerprint (--kv-bf16) -> clean miss ---
    bf16_flags = [
        "--kv-bf16",
        "--dense-int8",
        "--dspark-nvfp4",
        "--kv-disk-dir", str(disk_dir),
        "--kv-disk-max-gb", "16",
    ]
    proc3 = None
    try:
        proc3, base3, _ = launch_server(
            server_bin, model_path, bf16_flags, "kvdisk-fp-miss", max_batch=2, max_ctx=16384, kv_pages=1024
        )
        res3, ttft3, _ = http_post_chat_timed(
            base3,
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 32,
                "temperature": 0.0,
            },
        )
        h3 = http_get_json(f"{base3}/health")
        assert int(h3.get("kv_disk_hits", 0)) == 0, f"Changed fingerprint must NOT hit FP8 disk cache: {h3}"
        assert len(_combined_msg_text(res3).strip()) > 0
        print(f"  [PASS] Changed fingerprint (--kv-bf16) cleanly missed FP8 disk cache (kv_disk_hits=0, TTFT={ttft3:.1f}ms)")
    finally:
        if proc3 is not None:
            stop_server(proc3, "kvdisk-fp-miss")

    # --- Server #4: Corrupted .skv payload rejection -> graceful miss + cold parity cross-check! ---
    for corrupt_target in skv_files:
        with open(corrupt_target, "r+b") as f:
            f.seek(64)
            orig = f.read(16)
            f.seek(64)
            f.write(bytes(b ^ 0xFF for b in orig))
    print(f"  [CORRUPT] Flipped 16 bytes in all {len(skv_files)} .skv file(s)", flush=True)

    proc4 = None
    try:
        proc4, base4, _ = launch_server(
            server_bin, model_path, common_flags, "kvdisk-corrupt", max_batch=2, max_ctx=16384, kv_pages=1024
        )
        res4_s, _, _ = http_post_chat_timed(
            base4,
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        assert (res4_s["content"], res4_s["reasoning_content"]) == cold_outputs["short_partial"], (
            "Corrupt .skv fallback diverged for short_partial!"
        )
        res4_l, _, _ = http_post_chat_timed(
            base4,
            {
                "messages": [{"role": "user", "content": long_prompt}],
                "reasoning_effort": "none",
                "max_tokens": 160,
                "temperature": 0.0,
            },
        )
        assert (res4_l["content"], res4_l["reasoning_content"]) == cold_outputs["long_4k"], (
            "Corrupt .skv fallback diverged for long_4k!"
        )
        h4 = http_get_json(f"{base4}/health")
        assert int(h4.get("kv_disk_hits", 0)) == 0, f"Corrupt .skv must NOT count as disk hit: {h4}"
        print(
            f"  [PASS] Corrupted .skv rejected gracefully without crash "
            f"(kv_disk_hits={h4.get('kv_disk_hits')}, 100% exact parity on both short_partial & long_4k)",
            flush=True,
        )
    finally:
        if proc4 is not None:
            stop_server(proc4, "kvdisk-corrupt")

    return {
        "spills_srv1": spills1,
        "skv_files": len(skv_files),
        "hits_srv2": hits2,
        "short_cached_tokens": cached_s2,
        "long_prompt_tokens": prompt_toks["long_4k"],
        "cold_short_ttft_ms": round(cold_ttfts["short_partial"], 2),
        "warm_short_ttft_ms": round(warm_ttfts["short_partial"], 2),
        "cold_4k_ttft_ms": round(cold_ttfts["long_4k"], 2),
        "warm_4k_ttft_ms": round(warm_ttfts["long_4k"], 2),
        "ttft_4k_speedup": round(cold_ttfts["long_4k"] / max(warm_ttfts["long_4k"], 0.1), 2),
    }


def run_initcheck_gate(server_bin: str, model_path: str, disk_dir: Path) -> None:
    print(f"\n=== 5. Short-SWA + Partial-Tail compute-sanitizer --tool initcheck Gate ===", flush=True)
    if disk_dir.exists():
        shutil.rmtree(disk_dir)
    disk_dir.mkdir(parents=True, exist_ok=True)

    sanitizer = "/usr/local/cuda-13.0/bin/compute-sanitizer"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda-13.5/compat:/usr/local/cuda-13.5/lib64:" + env.get("LD_LIBRARY_PATH", "")

    prefix_cmd = [sanitizer, "--tool", "initcheck", "--error-exitcode", "1"]
    flags = [
        "--kv-fp8",
        "--dense-int8",
        "--dspark-nvfp4",
        "--no-graph",
        "--prefix-cache-slots", "2",
        "--kv-disk-dir", str(disk_dir),
        "--kv-disk-max-gb", "4",
    ]
    # System prompt (~720 tok < 1024 SWA, >= 512 kv_disk_min_tokens, partial tail page T % 16 != 0!)
    short_msgs = [
        {"role": "system", "content": build_short_partial_prompt()},
        {"role": "user", "content": "What is the token tag for Project NOVA-7?"},
    ]

    # Pass 1: Spill under initcheck (system-turn checkpoint flushed cleanly on SIGTERM shutdown!)
    cold_txt = ""
    proc1 = None
    try:
        proc1, base1, _ = launch_server(
            server_bin, model_path, flags, "initcheck-spill",
            max_batch=1, max_ctx=2048, kv_pages=128,
            prefix_cmd=prefix_cmd, env=env, ready_timeout=360.0,
        )
        r1 = http_post_json(
            f"{base1}/v1/chat/completions",
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 2,
                "temperature": 0.0,
            },
            timeout=180.0,
        )
        cold_txt = _combined_msg_text(r1["choices"][0]["message"])
        ptok = int(r1["usage"]["prompt_tokens"])
        print(f"  [INITCHECK:SPILL] prompt_tokens={ptok} (mod16={ptok%16}) text={cold_txt[:80]!r}", flush=True)
        assert 512 <= ptok < 1024, f"Expected short prompt in [512, 1024), got T={ptok}"
    finally:
        if proc1 is not None:
            rc1, out1, err1 = stop_server(proc1, "initcheck-spill", timeout=60.0)
            combined1 = out1 + "\n" + err1
            assert "ERROR SUMMARY: 0 errors" in combined1, f"initcheck spill failed (rc={rc1}):\n{combined1[:3000]}\n...\n{combined1[-2000:]}"
            print("  [PASS] initcheck spill: ERROR SUMMARY: 0 errors", flush=True)

    skv_files = sorted(glob.glob(str(disk_dir / "**" / "*.skv"), recursive=True))
    assert len(skv_files) >= 1, f"Expected >= 1 .skv file flushed on shutdown, found {skv_files}"
    print(f"  [INITCHECK:DISK] Verified {len(skv_files)} .skv file(s) flushed to disk", flush=True)

    # Pass 2: Cold restart + restore from disk under initcheck!
    proc2 = None
    try:
        proc2, base2, _ = launch_server(
            server_bin, model_path, flags, "initcheck-restore",
            max_batch=1, max_ctx=2048, kv_pages=128,
            prefix_cmd=prefix_cmd, env=env, ready_timeout=240.0,
        )
        r2 = http_post_json(
            f"{base2}/v1/chat/completions",
            {
                "messages": short_msgs,
                "reasoning_effort": "none",
                "max_tokens": 2,
                "temperature": 0.0,
            },
            timeout=180.0,
        )
        warm_txt = _combined_msg_text(r2["choices"][0]["message"])
        h2 = http_get_json(f"{base2}/health")
        cached = int((r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        print(
            f"  [INITCHECK:RESTORE] kv_disk_hits={h2.get('kv_disk_hits')} cached={cached} "
            f"(mod16={cached%16}) text={warm_txt[:80]!r}",
            flush=True,
        )
        assert int(h2.get("kv_disk_hits", 0)) > 0 and 512 <= cached < 1024 and (cached % 16) != 0, (
            f"Expected short-SWA partial-tail disk hit [512,1024) mod16!=0: {h2}, {r2['usage']}"
        )
        assert warm_txt == cold_txt, f"initcheck restore parity mismatch:\n{warm_txt!r}\nvs\n{cold_txt!r}"
    finally:
        if proc2 is not None:
            rc2, out2, err2 = stop_server(proc2, "initcheck-restore", timeout=60.0)
            combined2 = out2 + "\n" + err2
            assert "ERROR SUMMARY: 0 errors" in combined2, f"initcheck restore failed (rc={rc2}):\n{combined2[:3000]}\n...\n{combined2[-2000:]}"
            print("  [PASS] initcheck restore: ERROR SUMMARY: 0 errors", flush=True)


def write_synthetic_svec(
    path: Path,
    name: str = "s7c_probe",
    num_layers: int = 48,
    hidden_size: int = 2304,
    rank: int = 1,
    ffn_mask: int = 0x0000_00F0_00F0,
    attn_mask: int = 0x0000_0030_0030,
) -> Path:
    """Create a valid CRC32-verified .svec binary file matching src/core/steering_svec.h."""
    def f32_to_bf16_u16(val: float) -> int:
        u = struct.unpack("<I", struct.pack("<f", val))[0]
        lsb = (u >> 16) & 1
        u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
        return (u >> 16) & 0xFFFF

    def make_unit_payload(n_layers_active: int, phase_seed: int) -> bytes:
        out = bytearray()
        for li in range(n_layers_active):
            for r in range(rank):
                raw = [math.sin((li + 1) * 1.37 + (r + 1) * 0.71 + (d + phase_seed) * 0.13) for d in range(hidden_size)]
                norm = math.sqrt(sum(v * v for v in raw)) or 1.0
                for v in raw:
                    out += struct.pack("<H", f32_to_bf16_u16(v / norm))
        return bytes(out)

    n_ffn = bin(ffn_mask).count("1")
    n_attn = bin(attn_mask).count("1")
    ffn_bytes = make_unit_payload(n_ffn, 17)
    attn_bytes = make_unit_payload(n_attn, 53)

    flags = 1  # SVEC_FLAG_ORTHONORMALIZED
    if ffn_mask:
        flags |= (1 << 2)  # SVEC_FLAG_HAS_FFN
    if attn_mask:
        flags |= (1 << 1)  # SVEC_FLAG_HAS_ATTN

    name_bytes = name.encode("utf-8")[:63]
    name_padded = name_bytes + b"\x00" * (64 - len(name_bytes))
    hdr_no_crc = struct.pack(
        "<8s6I2Q64sI3I",
        b"SVEC0001",
        1,  # version
        num_layers,
        hidden_size,
        rank,
        1,  # SVEC_DTYPE_BF16
        flags,
        ffn_mask,
        attn_mask,
        name_padded,
        0,  # crc32 placeholder
        0, 0, 0,
    )
    assert len(hdr_no_crc) == 128
    crc = zlib.crc32(hdr_no_crc + ffn_bytes + attn_bytes) & 0xFFFFFFFF
    hdr = struct.pack(
        "<8s6I2Q64sI3I",
        b"SVEC0001",
        1,
        num_layers,
        hidden_size,
        rank,
        1,
        flags,
        ffn_mask,
        attn_mask,
        name_padded,
        crc,
        0, 0, 0,
    )
    path.write_bytes(hdr + ffn_bytes + attn_bytes)
    return path


def run_steering_and_reused_slot_tests(server_bin: str, model_path: str) -> dict:
    print("\n=== 6. Runtime .svec Steering (48L, H=2304) & Strict Reused-Slot Presence Reset Tests ===", flush=True)
    svec_path = Path(tempfile.gettempdir()) / f"ink2_s7c_probe_{os.getpid()}.svec"
    write_synthetic_svec(svec_path, name="s7c_probe", num_layers=48, hidden_size=2304, rank=1)

    proc = None
    try:
        # max_batch=1 forces 100% deterministic physical slot-0 reuse on every single request!
        proc, base, h = launch_server(
            server_bin,
            model_path,
            ["--kv-fp8", "--dense-int8", "--dspark-nvfp4", "--steering-vec", str(svec_path)],
            "svec-steer",
            max_batch=1,
            max_ctx=8192,
            kv_pages=512,
        )
        svecs = h.get("steering_vectors") or []
        assert "s7c_probe" in svecs, f"Expected 's7c_probe' in /health steering_vectors: {h}"
        assert int(h.get("steering_num_layers", 0)) == 48, f"Expected steering_num_layers=48: {h}"
        assert int(h.get("steering_hidden_size", 0)) == 2304, f"Expected steering_hidden_size=2304: {h}"
        assert int(h.get("steering_rank", 0)) == 1, f"Expected steering_rank=1: {h}"
        assert int(h.get("lazy_graph_captures", -1)) == 0, f"Expected 0 lazy_graph_captures after warmup: {h}"
        print(
            f"  [PASS] /health steering_vectors={svecs} "
            f"(num_layers={h.get('steering_num_layers')}, hidden_size={h.get('steering_hidden_size')}, rank={h.get('steering_rank')})",
            flush=True,
        )

        # 6a. Strict max_batch=1 physical slot-0 reused-slot nonzero presence_reset test!
        p_pp = {
            "messages": [{"role": "user", "content": "Write 6 short bullet points describing a rainy day in London."}],
            "reasoning_effort": "none",
            "max_tokens": 128,
            "temperature": 0.0,
            "presence_penalty": 1.5,
        }
        r_fresh = http_post_json(f"{base}/v1/chat/completions", p_pp)
        txt_fresh = _combined_msg_text(r_fresh["choices"][0]["message"])
        assert len(txt_fresh.strip()) > 0
        # Pollute physical slot 0's d_presence_bits with overlapping vocabulary
        _ = http_post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Write 6 short bullet points describing rain, umbrellas, puddles, and clouds in London."}],
                "reasoning_effort": "none",
                "max_tokens": 128,
                "temperature": 0.0,
                "presence_penalty": 0.0,
            },
        )
        r_reused = http_post_json(f"{base}/v1/chat/completions", p_pp)
        txt_reused = _combined_msg_text(r_reused["choices"][0]["message"])
        assert txt_reused == txt_fresh, (
            f"Strict slot-0 reused presence_penalty=+1.5 mismatch!\nFRESH:  {txt_fresh!r}\nREUSED: {txt_reused!r}"
        )
        print("  [PASS] Strict max_batch=1 slot-0 reused nonzero presence_reset (pp=+1.5) bit-exact!", flush=True)

        # 6b. Unsteered baseline vs zero-scale steering (proj_scale=0, add_scale=0) -> bit-exact + lazy_graph_captures==0!
        p_steer = {
            "messages": [{"role": "user", "content": "Write 2 concise sentences explaining how a binary search tree works."}],
            "reasoning_effort": "none",
            "max_tokens": 96,
            "temperature": 0.0,
        }
        r_base = http_post_json(f"{base}/v1/chat/completions", p_steer)
        base_msg = r_base["choices"][0]["message"]
        base_txt = _combined_msg_text(base_msg)
        assert len(base_txt.strip()) > 0
        assert_no_structural_leak(base_txt, "steering baseline")

        r_zero = http_post_json(
            f"{base}/v1/chat/completions",
            {**p_steer, "steering": {"vector": "s7c_probe", "proj_scale": 0.0, "add_scale": 0.0}},
        )
        zero_msg = r_zero["choices"][0]["message"]
        assert zero_msg.get("content") == base_msg.get("content") and zero_msg.get("reasoning_content") == base_msg.get("reasoning_content"), (
            f"Zero-scale steering diverged from unsteered baseline!\nBASE: {base_msg!r}\nZERO: {zero_msg!r}"
        )
        h_unsteered = http_get_json(f"{base}/health")
        assert int(h_unsteered.get("lazy_graph_captures", -1)) == 0, (
            f"Unsteered requests triggered lazy graph captures: {h_unsteered}"
        )
        print("  [PASS] Zero-scale steering (proj=0, add=0) bit-exact vs baseline & lazy_graph_captures == 0", flush=True)

        # 6c. Active decode-only steering (add_scale=12.0, proj_scale=0.5) cleanly changes output!
        r_active = http_post_json(
            f"{base}/v1/chat/completions",
            {
                **p_steer,
                "steering": {
                    "vector": "s7c_probe",
                    "proj_scale": 0.5,
                    "add_scale": 12.0,
                    "decode_only": True,
                },
            },
        )
        act_txt = _combined_msg_text(r_active["choices"][0]["message"])
        assert len(act_txt.strip()) > 0, f"Active steered output is empty: {r_active}"
        assert_no_structural_leak(act_txt, "steering active decode_only")
        assert act_txt != base_txt, "Active steering (proj=0.5, add=12.0) had zero effect on output!"
        print(f"  [PASS] Active decode_only steering cleanly altered output ({len(act_txt)} chars)", flush=True)

        # 6d. Active prefill+decode steering (decode_only=False) completes cleanly
        r_pref = http_post_json(
            f"{base}/v1/chat/completions",
            {
                **p_steer,
                "steering": {
                    "vector": "s7c_probe",
                    "proj_scale": 0.25,
                    "add_scale": 6.0,
                    "decode_only": False,
                },
            },
        )
        pref_txt = _combined_msg_text(r_pref["choices"][0]["message"])
        assert len(pref_txt.strip()) > 0, f"Prefill+decode steered output is empty: {r_pref}"
        assert_no_structural_leak(pref_txt, "steering prefill+decode")
        print(f"  [PASS] Active prefill+decode steering (decode_only=false) succeeded ({len(pref_txt)} chars)", flush=True)

        # 6e. Subsequent unsteered request on reused slot 0 matches baseline bit-for-bit (zero sticky state leak!)
        r_after = http_post_json(f"{base}/v1/chat/completions", p_steer)
        after_msg = r_after["choices"][0]["message"]
        assert after_msg.get("content") == base_msg.get("content") and after_msg.get("reasoning_content") == base_msg.get("reasoning_content"), (
            f"Post-steering unsteered request diverged (sticky slot steering leak)!\nBASE:  {base_msg!r}\nAFTER: {after_msg!r}"
        )

        # 6f. Unknown steering vector -> HTTP 400
        code_bad, err_bad = http_post_raw(
            f"{base}/v1/chat/completions",
            {**p_steer, "steering": {"vector": "nonexistent_vec", "add_scale": 1.0}},
        )
        assert code_bad == 400, f"Expected HTTP 400 for unknown steering vector, got {code_bad}: {err_bad}"

        h_end = http_get_json(f"{base}/health")
        assert int(h_end.get("lazy_graph_captures", -1)) == 0, f"Final steering lazy_graph_captures != 0: {h_end}"
        print("  [PASS] Post-steering cleanup bit-exact, HTTP 400 unknown vector validated, lazy_graph_captures == 0", flush=True)
        return {
            "steering_vectors": svecs,
            "num_layers": int(h.get("steering_num_layers", 0)),
            "hidden_size": int(h.get("steering_hidden_size", 0)),
            "rank": int(h.get("steering_rank", 0)),
            "reused_slot_pp15_exact": True,
            "zero_scale_bit_exact": True,
            "active_changed_output": True,
            "lazy_graph_captures": int(h_end.get("lazy_graph_captures", -1)),
        }
    finally:
        if proc is not None:
            stop_server(proc, "svec-steer")
        try:
            if svec_path.exists():
                svec_path.unlink()
        except OSError:
            pass


def run_dspark_eos_truncation_tests(base: str) -> dict:
    print("\n=== 3b. DSpark Transactional EOS Rollback, Multi-Turn Prefix Cache & ignore_eos ===", flush=True)

    # 1. Greedy multi-turn DSpark EOS rollback -> Turn 2 hits full Turn-1 prompt+reply warm slot / prefix cache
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
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    ch1 = r1["choices"][0]
    assert ch1.get("finish_reason") == "stop", f"Expected Turn 1 finish_reason=='stop': {ch1}"
    c1 = ch1["message"].get("content") or ""
    assert len(c1.strip()) > 0 and "mars" in c1.lower(), f"Unexpected Turn 1 content: {c1!r}"
    assert_no_structural_leak(c1, "dspark multiturn EOS turn 1")

    u1 = r1.get("usage") or {}
    t1_prompt = int(u1.get("prompt_tokens", 0))
    t1_comp = int(u1.get("completion_tokens", 0))
    assert t1_prompt > 0 and t1_comp > 1, f"Unexpected Turn 1 usage: {u1}"

    h_mid = http_get_json(f"{base}/health")
    assert int(h_mid.get("spec_drafted_tokens", 0)) > drafted_before, (
        f"Expected DSpark speculative drafts during Turn 1: before={drafted_before}, mid={h_mid}"
    )

    r2 = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": [
                {"role": "user", "content": user_t1},
                {"role": "assistant", "content": c1},
                {"role": "user", "content": "Which one of those four is the third planet? Reply in one word."},
            ],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    ch2 = r2["choices"][0]
    assert ch2.get("finish_reason") == "stop", f"Expected Turn 2 finish_reason=='stop': {ch2}"
    c2 = ch2["message"].get("content") or ""
    assert "earth" in c2.lower(), f"Expected 'Earth' in Turn 2 reply: {c2!r}"
    assert_no_structural_leak(c2, "dspark multiturn EOS turn 2")

    u2 = r2.get("usage") or {}
    t2_cached = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    min_expected_cached = t1_prompt + t1_comp - 2
    assert t2_cached >= min_expected_cached, (
        f"Expected full Turn 1 prompt+reply prefix-cache hit (exact_eos_end=true): "
        f"cached_tokens={t2_cached} < {min_expected_cached} "
        f"(turn1_prompt={t1_prompt}, turn1_completion={t1_comp}, u2={u2})"
    )

    h_after_g = http_get_json(f"{base}/health")
    assert int(h_after_g.get("prefix_cache_hits", 0)) > hits_before, (
        f"Expected prefix_cache_hits to increment on Turn 2: before={hits_before}, after={h_after_g}"
    )
    print(
        f"  [PASS] Greedy DSpark multi-turn EOS rollback: Turn 1 ({t1_prompt}+{t1_comp}) -> "
        f"Turn 2 cached={t2_cached} (>= {min_expected_cached}), reply={c2.strip()[:40]!r}",
        flush=True,
    )

    # 2. Seeded stochastic (Leviathan) DSpark multi-turn EOS rollback -> Turn 2 full-turn prefix-cache hit
    user_s1 = "Name the three primary colors in one short sentence."
    rs1 = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": user_s1}],
            "reasoning_effort": "none",
            "temperature": 0.6,
            "top_p": 0.9,
            "seed": 42,
            "max_tokens": 256,
        },
    )
    assert rs1["choices"][0].get("finish_reason") == "stop", f"Expected stochastic Turn 1 stop: {rs1}"
    cs1 = rs1["choices"][0]["message"].get("content") or ""
    assert len(cs1.strip()) > 0
    assert_no_structural_leak(cs1, "dspark stochastic EOS turn 1")
    us1 = rs1.get("usage") or {}
    s1_prompt = int(us1.get("prompt_tokens", 0))
    s1_comp = int(us1.get("completion_tokens", 0))

    rs2 = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": [
                {"role": "user", "content": user_s1},
                {"role": "assistant", "content": cs1},
                {"role": "user", "content": "Say OK in one word."},
            ],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 64,
        },
    )
    assert rs2["choices"][0].get("finish_reason") == "stop", f"Expected stochastic Turn 2 stop: {rs2}"
    us2 = rs2.get("usage") or {}
    s2_cached = int((us2.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    s2_min_cached = s1_prompt + s1_comp - 2
    assert s2_cached >= s2_min_cached, (
        f"Expected full stochastic Turn 1 prompt+reply prefix-cache hit: "
        f"cached={s2_cached} < {s2_min_cached} (s1_prompt={s1_prompt}, s1_comp={s1_comp}, us2={us2})"
    )
    print(
        f"  [PASS] Stochastic Leviathan DSpark multi-turn EOS rollback: Turn 1 ({s1_prompt}+{s1_comp}) -> "
        f"Turn 2 cached={s2_cached} (>= {s2_min_cached})",
        flush=True,
    )

    # 3. ignore_eos: true plumbing under DSpark (must NOT stop early on EOS)
    short_msg = [{"role": "user", "content": "Say OK in one word."}]
    ign_cap = 128
    r_stop = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": short_msg,
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": ign_cap,
            "ignore_eos": False,
        },
    )
    stop_reason = r_stop["choices"][0].get("finish_reason")
    stop_comp = int((r_stop.get("usage") or {}).get("completion_tokens", 0))
    assert stop_reason == "stop" and 0 < stop_comp < ign_cap, (
        f"Baseline ignore_eos=False should stop early on EOS: reason={stop_reason}, comp={stop_comp}"
    )

    r_ign = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": short_msg,
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": ign_cap,
            "ignore_eos": True,
        },
    )
    ign_reason = r_ign["choices"][0].get("finish_reason")
    ign_comp = int((r_ign.get("usage") or {}).get("completion_tokens", 0))
    assert ign_reason == "length" and ign_comp == ign_cap, (
        f"Expected ignore_eos=True to generate full {ign_cap} tokens with finish_reason=='length': "
        f"reason={ign_reason}, comp={ign_comp}"
    )

    h_end = http_get_json(f"{base}/health")
    assert int(h_end.get("lazy_graph_captures", -1)) == 0, f"lazy_graph_captures != 0: {h_end}"
    print(
        f"  [PASS] ignore_eos plumbing under DSpark: baseline stop @ {stop_comp} toks vs "
        f"ignore_eos=True length @ {ign_comp} toks (lazy_graph_captures == 0)",
        flush=True,
    )
    return {
        "greedy_t1_prompt": t1_prompt,
        "greedy_t1_comp": t1_comp,
        "greedy_t2_cached": t2_cached,
        "stoch_t1_prompt": s1_prompt,
        "stoch_t1_comp": s1_comp,
        "stoch_t2_cached": s2_cached,
        "baseline_stop_tokens": stop_comp,
        "ignore_eos_tokens": ign_comp,
        "lazy_graph_captures": int(h_end.get("lazy_graph_captures", -1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sprint 7C Inkling-2-Mini v1.5.0 Serving Certification")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", choices=["all", "protocols", "kvdisk", "steering", "initcheck"], default="all")
    ap.add_argument("--kv-disk-dir", default="/tmp/ink2_s6_kvdisk")
    args = ap.parse_args()

    summary: dict = {}

    if args.mode in ("all", "protocols"):
        proc = None
        try:
            proc, base, h = launch_server(
                args.server,
                args.model,
                ["--kv-fp8", "--dense-int8", "--dspark-nvfp4"],
                "v15-protocols",
                max_batch=8,
                max_ctx=16384,
                kv_pages=2048,
            )
            assert h.get("dspark") is True
            assert h.get("kv_fp8") is True
            summary["presence_penalty"] = run_presence_penalty_tests(base, "DSpark-NVFP4")
            summary["anthropic_messages"] = run_anthropic_messages_tests(base)
            summary["openai_responses"] = run_openai_responses_tests(base)
            summary["dspark_eos_truncation"] = run_dspark_eos_truncation_tests(base)
            h_end = http_get_json(f"{base}/health")
            assert h_end.get("lazy_graph_captures", -1) == 0, f"Final lazy_graph_captures != 0: {h_end}"
            summary["protocols_lazy_graph_captures"] = int(h_end.get("lazy_graph_captures", -1))
        finally:
            if proc is not None:
                stop_server(proc, "v15-protocols")

    if args.mode in ("all", "steering"):
        summary["steering_and_reused_presence"] = run_steering_and_reused_slot_tests(
            args.server, args.model
        )

    if args.mode in ("all", "kvdisk"):
        summary["kv_disk"] = run_kv_disk_persistence_tests(
            args.server, args.model, Path(args.kv_disk_dir)
        )

    if args.mode == "initcheck":
        run_initcheck_gate(args.server, args.model, Path(args.kv_disk_dir + "_initcheck"))
        summary["initcheck"] = "PASS (0 errors spill + restore)"

    print("\n=== SPRINT 7C v1.5.0 CERTIFICATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("ALL REQUESTED SPRINT 7C v1.5.0 TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
