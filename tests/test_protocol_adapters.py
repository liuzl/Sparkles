#!/usr/bin/env python3
"""
End-to-end live integration test for Sprint 16D:
  1. GPU presence_penalty (bit-exact 0.0 baseline + 1.5 repetition suppression)
     on BOTH flagship zero-flag DFlash2 speculative decoding AND plain decode,
     verifying lazy_graph_captures == 0.
  2. Anthropic POST /v1/messages (non-streaming, streaming SSE, thinking blocks,
     tool_use + tool_result multi-turn round-trip, cache_read_input_tokens,
     stop_sequences, and Anthropic-format HTTP 400 validation).
  3. OpenAI POST /v1/responses (non-streaming, streaming SSE, function calling +
     function_call_output, and previous_response_id multi-turn continuation).
"""
import argparse
import concurrent.futures
import http.server
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

MODEL_PATH = os.environ.get("SPARKLES_MODEL", "models/qwen4_recipe_b_plus_h2.q4gb10")
SERVER_BIN = os.environ.get("SPARKLES_SERVER", "./build/sparkles_server")


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def http_request_raw(
    url: str,
    method: str,
    payload: dict | None = None,
    raw_bytes: bytes | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict, dict[str, str]]:
    data = raw_bytes
    headers: dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw_bytes is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw.strip() else {}
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, body, hdrs
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        body = json.loads(raw) if raw.strip() else {}
        hdrs = {k.lower(): v for k, v in e.headers.items()}
        return e.code, body, hdrs


def http_post_raw(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    status, body, _ = http_request_raw(url, "POST", payload=payload, timeout=timeout)
    return status, body


def http_post_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    status, body = http_post_raw(url, payload, timeout=timeout)
    if status != 200:
        raise AssertionError(f"POST {url} returned HTTP {status}: {body}")
    return body


def http_post_named_sse(url: str, payload: dict, timeout: float = 120.0) -> list[tuple[str, dict]]:
    """Parse SSE stream with 'event: <name>' + 'data: <json>' frames."""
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


def launch_server(extra_args: list[str], label: str) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--max-batch", "8",
        "--max-ctx", "8192",
        "--kv-pages", "2048",
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args
    print(f"[TEST:{label}] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180.0:
        if proc.poll() is not None:
            err = proc.stderr.read()
            raise RuntimeError(f"Server ({label}) exited early ({proc.returncode}):\n{err}")
        try:
            h = http_get_json(f"{base}/health", timeout=2.0)
            if h.get("status") == "ok":
                print(
                    f"[TEST:{label}] Ready in {time.monotonic() - t0:.1f}s "
                    f"(dflash2={h.get('dflash2')}, lazy_caps={h.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base, h
        except Exception:
            time.sleep(0.25)
    proc.kill()
    proc.wait()
    raise RuntimeError(f"Server ({label}) timed out waiting for /health")


def stop_server(proc: subprocess.Popen, label: str) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    print(f"[TEST:{label}] Stopped cleanly (rc={proc.returncode})", flush=True)

def _assert_tokenize_response_schema(resp: dict, expected_max_ctx: int | None) -> list[int]:
    assert set(resp.keys()) == {"tokens", "count", "max_model_len"}, (
        f"Unexpected /tokenize response keys: {sorted(resp.keys())}"
    )
    tokens = resp["tokens"]
    count = resp["count"]
    max_model_len = resp["max_model_len"]
    assert isinstance(tokens, list), f"'tokens' must be a list: {resp}"
    assert all(isinstance(t, int) and not isinstance(t, bool) for t in tokens), (
        f"Every token ID must be an int: {tokens[:10]}"
    )
    assert isinstance(count, int) and not isinstance(count, bool), f"'count' must be int: {resp}"
    assert count == len(tokens), f"count ({count}) != len(tokens) ({len(tokens)})"
    assert isinstance(max_model_len, int) and not isinstance(max_model_len, bool) and max_model_len > 0, (
        f"'max_model_len' must be positive int: {resp}"
    )
    if expected_max_ctx is not None:
        assert max_model_len == expected_max_ctx, (
            f"max_model_len ({max_model_len}) != expected max_ctx ({expected_max_ctx})"
        )
    return tokens


def _assert_openai_error(status: int, body: dict, expected_status: int, label: str) -> None:
    assert status == expected_status, f"{label}: expected HTTP {expected_status}, got {status}: {body}"
    assert isinstance(body.get("error"), dict), f"{label}: missing OpenAI error envelope: {body}"
    assert isinstance(body["error"].get("message"), str) and len(body["error"]["message"]) > 0, (
        f"{label}: missing error.message: {body}"
    )
    assert body["error"].get("type") == "invalid_request_error", (
        f"{label}: unexpected error.type: {body}"
    )


def run_tokenize_tests(
    base: str,
    expected_max_ctx: int | None = None,
    arch: str | None = None,
    verify_completion_parity: bool = False,
) -> None:
    print("\n=== POST /tokenize Tests (vLLM / local-ai-registry compatible) ===", flush=True)

    if arch is None or expected_max_ctx is None:
        try:
            h = http_get_json(f"{base}/health", timeout=5.0)
            if arch is None:
                arch = str(h.get("model_arch", "qwen4"))
            if expected_max_ctx is None and isinstance(h.get("max_ctx"), int):
                expected_max_ctx = h["max_ctx"]
        except Exception:
            if arch is None:
                arch = "qwen4"

    # 1. OPTIONS preflight & GET 405 Method Not Allowed
    opt_code, _, opt_hdrs = http_request_raw(f"{base}/tokenize", "OPTIONS")
    assert opt_code == 204, f"OPTIONS /tokenize expected 204, got {opt_code}"
    assert opt_hdrs.get("access-control-allow-origin") == "*", f"Missing CORS header: {opt_hdrs}"
    assert "POST" in opt_hdrs.get("access-control-allow-methods", ""), f"Missing POST in CORS methods: {opt_hdrs}"

    get_code, get_body, get_hdrs = http_request_raw(f"{base}/tokenize", "GET")
    _assert_openai_error(get_code, get_body, 405, "GET /tokenize")
    assert "POST" in get_hdrs.get("allow", ""), f"Expected Allow header containing POST: {get_hdrs}"
    print("  [PASS] OPTIONS /tokenize (204 CORS) and GET /tokenize (405 Method Not Allowed)")

    # 2. Prompt mode: basic, determinism, optional model, empty string
    r_p1 = http_post_json(f"{base}/tokenize", {"prompt": "Hello, world!"})
    toks_p1 = _assert_tokenize_response_schema(r_p1, expected_max_ctx)
    assert len(toks_p1) > 0, f"Expected non-empty tokens for 'Hello, world!': {r_p1}"

    r_p1_model = http_post_json(f"{base}/tokenize", {"prompt": "Hello, world!", "model": "alias-model"})
    toks_p1_model = _assert_tokenize_response_schema(r_p1_model, expected_max_ctx)
    assert toks_p1_model == toks_p1, f"Optional model altered tokens: {toks_p1_model} vs {toks_p1}"

    r_empty = http_post_json(f"{base}/tokenize", {"prompt": ""})
    toks_empty = _assert_tokenize_response_schema(r_empty, expected_max_ctx)
    assert toks_empty == [] and r_empty["count"] == 0, f"Empty prompt should yield 0 tokens: {r_empty}"
    print(f"  [PASS] Prompt mode basic/empty/model (count={r_p1['count']}, max_model_len={r_p1['max_model_len']})")

    # 3. Prompt mode: add_special_tokens default(true) vs true vs false
    special_samples = {
        "m5": "[INST]hello[/INST]",
        "inkling2": "<|message_user|>hello<|end_message|>",
        "qwen4": "<|im_start|>user\nhello<|im_end|>",
    }
    sp_text = special_samples.get(arch, "<|im_start|>user\nhello<|im_end|>")
    r_sp_def = http_post_json(f"{base}/tokenize", {"prompt": sp_text})
    r_sp_true = http_post_json(f"{base}/tokenize", {"prompt": sp_text, "add_special_tokens": True})
    r_sp_false = http_post_json(f"{base}/tokenize", {"prompt": sp_text, "add_special_tokens": False})
    toks_sp_def = _assert_tokenize_response_schema(r_sp_def, expected_max_ctx)
    toks_sp_true = _assert_tokenize_response_schema(r_sp_true, expected_max_ctx)
    toks_sp_false = _assert_tokenize_response_schema(r_sp_false, expected_max_ctx)
    assert toks_sp_def == toks_sp_true, f"Default add_special_tokens != True: {toks_sp_def} vs {toks_sp_true}"
    assert toks_sp_true != toks_sp_false, (
        f"add_special_tokens=True vs False produced identical tokens for {sp_text!r}: {toks_sp_true}"
    )
    assert len(toks_sp_true) < len(toks_sp_false), (
        f"Expected fewer tokens with add_special_tokens=True ({len(toks_sp_true)}) "
        f"than False ({len(toks_sp_false)}) for {sp_text!r}"
    )
    print(
        f"  [PASS] Prompt mode add_special_tokens ({arch}): "
        f"default/true={len(toks_sp_true)} vs false={len(toks_sp_false)}"
    )

    # 4. Messages mode: basic, content array equivalence, multi-turn
    msg_basic = [{"role": "user", "content": "What is 2 + 2?"}]
    r_m1 = http_post_json(f"{base}/tokenize", {"messages": msg_basic})
    toks_m1 = _assert_tokenize_response_schema(r_m1, expected_max_ctx)
    assert len(toks_m1) > 0

    r_m1_arr = http_post_json(
        f"{base}/tokenize",
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is 2 + 2?"}]}]},
    )
    toks_m1_arr = _assert_tokenize_response_schema(r_m1_arr, expected_max_ctx)
    assert toks_m1_arr == toks_m1, "Text content array diverged from plain string content"

    r_m2 = http_post_json(
        f"{base}/tokenize",
        {
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
                {"role": "user", "content": "And plus 3?"},
            ]
        },
    )
    toks_m2 = _assert_tokenize_response_schema(r_m2, expected_max_ctx)
    assert len(toks_m2) > len(toks_m1), f"Multi-turn count ({len(toks_m2)}) should exceed single turn ({len(toks_m1)})"
    print(f"  [PASS] Messages mode basic/content-array/multi-turn ({len(toks_m1)} -> {len(toks_m2)} tokens)")

    # 5. Messages mode: tools, tool_choice='none', assistant tool_calls + role='tool'
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    r_tools = http_post_json(f"{base}/tokenize", {"messages": msg_basic, "tools": [weather_tool]})
    toks_tools = _assert_tokenize_response_schema(r_tools, expected_max_ctx)
    assert len(toks_tools) > len(toks_m1), (
        f"Tools should increase token count ({len(toks_tools)} vs {len(toks_m1)})"
    )

    r_tools_none = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "tools": [weather_tool], "tool_choice": "none"},
    )
    toks_tools_none = _assert_tokenize_response_schema(r_tools_none, expected_max_ctx)
    assert toks_tools_none == toks_m1, "tool_choice='none' should match no-tools tokenization"

    r_tool_turn = http_post_json(
        f"{base}/tokenize",
        {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c":20}'},
            ],
            "tools": [weather_tool],
        },
    )
    toks_tool_turn = _assert_tokenize_response_schema(r_tool_turn, expected_max_ctx)
    assert len(toks_tool_turn) > len(toks_tools)
    print(f"  [PASS] Messages mode tools + tool_calls/tool turn ({len(toks_m1)} -> {len(toks_tools)} -> {len(toks_tool_turn)})")

    # 6. Messages mode: chat_template_kwargs, enable_thinking, reasoning_effort, add_generation_prompt, add_special_tokens
    r_ctk_no_think = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "chat_template_kwargs": {"enable_thinking": False}},
    )
    r_top_no_think = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "enable_thinking": False},
    )
    toks_ctk_nt = _assert_tokenize_response_schema(r_ctk_no_think, expected_max_ctx)
    toks_top_nt = _assert_tokenize_response_schema(r_top_no_think, expected_max_ctx)
    assert toks_ctk_nt == toks_top_nt, "chat_template_kwargs.enable_thinking != top-level enable_thinking"

    r_ctk_eff = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    r_top_eff = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "reasoning_effort": "low"},
    )
    toks_ctk_eff = _assert_tokenize_response_schema(r_ctk_eff, expected_max_ctx)
    toks_top_eff = _assert_tokenize_response_schema(r_top_eff, expected_max_ctx)
    assert toks_ctk_eff == toks_top_eff, "chat_template_kwargs.reasoning_effort != top-level reasoning_effort"

    r_agp_true = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "add_generation_prompt": True, "add_special_tokens": True},
    )
    r_agp_false = http_post_json(
        f"{base}/tokenize",
        {"messages": msg_basic, "add_generation_prompt": False, "add_special_tokens": False},
    )
    toks_agp_t = _assert_tokenize_response_schema(r_agp_true, expected_max_ctx)
    toks_agp_f = _assert_tokenize_response_schema(r_agp_false, expected_max_ctx)
    assert len(toks_agp_t) >= len(toks_agp_f) > 0
    if arch == "qwen4":
        assert len(toks_agp_f) < len(toks_agp_t), (
            f"Expected add_generation_prompt=False ({len(toks_agp_f)}) < True ({len(toks_agp_t)}) on qwen4"
        )
    print(
        f"  [PASS] Messages mode chat_template_kwargs/enable_thinking/reasoning_effort/add_generation_prompt "
        f"(agp_true={len(toks_agp_t)}, agp_false={len(toks_agp_f)})"
    )

    # 7. Exact parity with /v1/completions & /v1/chat/completions usage.prompt_tokens
    if verify_completion_parity:
        r_tok_raw = http_post_json(f"{base}/tokenize", {"prompt": "Hello, world!", "add_special_tokens": False})
        if arch == "m5":
            r_cmpl_no_bos = http_post_json(
                f"{base}/v1/completions",
                {
                    "prompt": "Hello, world!",
                    "add_special_tokens": False,
                    "max_tokens": 1,
                    "temperature": 0.0,
                },
            )
            assert r_cmpl_no_bos["usage"]["prompt_tokens"] == r_tok_raw["count"], (
                f"/v1/completions (add_special_tokens=False) prompt_tokens "
                f"({r_cmpl_no_bos['usage']['prompt_tokens']}) != /tokenize count ({r_tok_raw['count']})"
            )
            r_cmpl = http_post_json(
                f"{base}/v1/completions",
                {"prompt": "Hello, world!", "max_tokens": 1, "temperature": 0.0},
            )
            expected_bos_count = r_tok_raw["count"] + 1
            assert r_cmpl["usage"]["prompt_tokens"] == expected_bos_count, (
                f"/v1/completions (default BOS) prompt_tokens ({r_cmpl['usage']['prompt_tokens']}) != "
                f"/tokenize raw count + 1 ({expected_bos_count})"
            )
            r_cmpl_leading_bos = http_post_json(
                f"{base}/v1/completions",
                {"prompt": "<s>Hello, world!", "max_tokens": 1, "temperature": 0.0},
            )
            assert r_cmpl_leading_bos["usage"]["prompt_tokens"] == expected_bos_count, (
                f"/v1/completions (leading <s>) prompt_tokens "
                f"({r_cmpl_leading_bos['usage']['prompt_tokens']}) != {expected_bos_count} (double-BOS)"
            )
        else:
            r_cmpl = http_post_json(
                f"{base}/v1/completions",
                {"prompt": "Hello, world!", "max_tokens": 1, "temperature": 0.0},
            )
            assert r_cmpl["usage"]["prompt_tokens"] == r_tok_raw["count"], (
                f"/v1/completions prompt_tokens ({r_cmpl['usage']['prompt_tokens']}) != "
                f"/tokenize count ({r_tok_raw['count']})"
            )

        chat_req = {
            "messages": msg_basic,
            "tools": [weather_tool],
            "enable_thinking": False,
        }
        r_tok_chat = http_post_json(f"{base}/tokenize", chat_req)
        r_chat = http_post_json(
            f"{base}/v1/chat/completions",
            {**chat_req, "max_tokens": 1, "temperature": 0.0},
        )
        assert r_chat["usage"]["prompt_tokens"] == r_tok_chat["count"], (
            f"/v1/chat/completions prompt_tokens ({r_chat['usage']['prompt_tokens']}) != "
            f"/tokenize count ({r_tok_chat['count']})"
        )
        cmpl_summary = (
            f"raw={r_tok_raw['count']}, bos={r_cmpl['usage']['prompt_tokens']}"
            if arch == "m5"
            else f"{r_tok_raw['count']}"
        )
        print(
            f"  [PASS] Exact parity with /v1/completions ({cmpl_summary}) & "
            f"/v1/chat/completions ({r_tok_chat['count']})"
        )

    # 8. Over-max_ctx sizing check (when max_ctx is compact, e.g. synthetic M5 --max-ctx 512)
    if expected_max_ctx is not None and expected_max_ctx <= 2048:
        long_text = "alpha beta " * (expected_max_ctx + 100)
        r_over_p = http_post_json(f"{base}/tokenize", {"prompt": long_text})
        toks_over_p = _assert_tokenize_response_schema(r_over_p, expected_max_ctx)
        assert len(toks_over_p) > expected_max_ctx, (
            f"Expected over-max_ctx prompt count > {expected_max_ctx}, got {len(toks_over_p)}"
        )
        r_over_m = http_post_json(
            f"{base}/tokenize",
            {"messages": [{"role": "user", "content": long_text}]},
        )
        toks_over_m = _assert_tokenize_response_schema(r_over_m, expected_max_ctx)
        assert len(toks_over_m) > expected_max_ctx, (
            f"Expected over-max_ctx messages count > {expected_max_ctx}, got {len(toks_over_m)}"
        )
        print(
            f"  [PASS] Over-max_ctx tokenization works unclamped "
            f"(prompt={len(toks_over_p)}, messages={len(toks_over_m)} > max_model_len={expected_max_ctx})"
        )

    # 9. HTTP 400 validation errors (+ thinking object parity on /tokenize & /v1/chat/completions)
    toks_think_dis = _assert_tokenize_response_schema(
        http_post_json(f"{base}/tokenize", {"messages": msg_basic, "thinking": {"type": "disabled"}}),
        expected_max_ctx,
    )
    assert toks_think_dis == toks_top_nt, "thinking={type:disabled} != enable_thinking=False"
    toks_think_en = _assert_tokenize_response_schema(
        http_post_json(
            f"{base}/tokenize",
            {"messages": msg_basic, "thinking": {"type": "enabled", "budget_tokens": 64}},
        ),
        expected_max_ctx,
    )
    assert len(toks_think_en) > 0
    toks_think_ad = _assert_tokenize_response_schema(
        http_post_json(
            f"{base}/tokenize",
            {"messages": msg_basic, "thinking": {"type": "adaptive", "budget_tokens": 64}},
        ),
        expected_max_ctx,
    )
    assert toks_think_ad == toks_think_en, "thinking={type:adaptive} != thinking={type:enabled}"

    bad_cases: list[tuple[str, dict]] = [
        ("empty object", {}),
        ("both null", {"prompt": None, "messages": None}),
        ("both prompt and messages", {"prompt": "hi", "messages": msg_basic}),
        ("non-string prompt int", {"prompt": 123}),
        ("non-string prompt array", {"prompt": ["hi"]}),
        ("non-array messages string", {"messages": "hi"}),
        ("empty messages array", {"messages": []}),
        ("invalid message role", {"messages": [{"role": "bogus", "content": "hi"}]}),
        ("non-bool add_special_tokens", {"prompt": "hi", "add_special_tokens": "true"}),
        ("non-bool add_generation_prompt", {"messages": msg_basic, "add_generation_prompt": "false"}),
        ("non-string model", {"prompt": "hi", "model": 42}),
        ("non-object chat_template_kwargs", {"messages": msg_basic, "chat_template_kwargs": "bad"}),
        (
            "conflicting thinking settings",
            {"messages": msg_basic, "enable_thinking": True, "reasoning_effort": "off"},
        ),
        ("non-object thinking", {"messages": msg_basic, "thinking": "enabled"}),
        ("invalid thinking.type", {"messages": msg_basic, "thinking": {"type": "bogus"}}),
        ("zero thinking.budget_tokens", {"messages": msg_basic, "thinking": {"type": "enabled", "budget_tokens": 0}}),
        ("negative thinking.budget_tokens", {"messages": msg_basic, "thinking": {"type": "enabled", "budget_tokens": -5}}),
        ("string thinking.budget_tokens", {"messages": msg_basic, "thinking": {"type": "enabled", "budget_tokens": "64"}}),
        (
            "budget_tokens on disabled thinking",
            {"messages": msg_basic, "thinking": {"type": "disabled", "budget_tokens": 32}},
        ),
        (
            "conflicting thinking and enable_thinking",
            {"messages": msg_basic, "thinking": {"type": "enabled"}, "enable_thinking": False},
        ),
        (
            "conflicting thinking and reasoning_effort off",
            {"messages": msg_basic, "thinking": {"type": "enabled"}, "reasoning_effort": "off"},
        ),
    ]
    if http_get_json(f"{base}/health").get("clef_ready"):
        for model in ("clef-2", "clef-2-q4gb10"):
            bad_cases.extend([
                (f"{model} prompt", {"model": model, "prompt": "hello"}),
                (f"{model} messages", {"model": model, "messages": msg_basic}),
            ])
    for label, bad_payload in bad_cases:
        code, err = http_post_raw(f"{base}/tokenize", bad_payload)
        _assert_openai_error(code, err, 400, f"/tokenize {label}")

    raw_code, raw_err, _ = http_request_raw(f"{base}/tokenize", "POST", raw_bytes=b"{not valid json")
    _assert_openai_error(raw_code, raw_err, 400, "/tokenize malformed JSON")
    print(f"  [PASS] All {len(bad_cases) + 1} HTTP 400 validation cases rejected cleanly")

    # 10. Concurrent CPU-only burst (thread-safety)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for idx in range(8):
            if idx % 2 == 0:
                futs.append((idx, ex.submit(http_post_json, f"{base}/tokenize", {"prompt": "Hello, world!"})))
            else:
                futs.append((idx, ex.submit(http_post_json, f"{base}/tokenize", {"messages": msg_basic})))
        for idx, fut in futs:
            res = fut.result(timeout=30.0)
            toks = _assert_tokenize_response_schema(res, expected_max_ctx)
            expected = toks_p1 if (idx % 2 == 0) else toks_m1
            assert toks == expected, f"Concurrent /tokenize worker {idx} mismatch"
    print("  [PASS] 8-way concurrent /tokenize burst bit-exact & thread-safe")


def run_tokenize_contract_self_test() -> int:
    """Pure-CPU offline contract test verifying POST /tokenize client & schema assertions (zero GPU)."""
    print("\n=== CPU-Only POST /tokenize Contract Self-Test ===", flush=True)
    mock_max_ctx = 512

    def mock_encode(text: str, allow_special: bool) -> list[int]:
        if not text:
            return []
        specials = {
            "<|im_start|>": 1001,
            "<|im_end|>": 1002,
            "<think>": 1003,
            "</think>": 1004,
        }
        out: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            if allow_special:
                for tok, tid in specials.items():
                    if text.startswith(tok, i):
                        out.append(tid)
                        i += len(tok)
                        matched = True
                        break
            if not matched:
                out.append(ord(text[i]) & 0xFF)
                i += 1
        return out

    class MockTokenizeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, code: int, obj: dict, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_err(self, code: int, msg: str, extra_headers: dict[str, str] | None = None) -> None:
            self._send_json(code, {"error": {"message": msg, "type": "invalid_request_error"}}, extra_headers)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model_arch": "qwen4", "max_ctx": mock_max_ctx})
            elif self.path == "/tokenize":
                self._send_err(405, "Method GET not allowed for /tokenize; use POST", {"Allow": "POST, OPTIONS"})
            else:
                self._send_err(404, "Not found")

        def do_POST(self) -> None:
            if self.path != "/tokenize":
                self._send_err(404, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_err(400, f"Invalid JSON body: {e}")
                return
            if not isinstance(body, dict):
                self._send_err(400, "JSON body must be an object")
                return
            if "model" in body and body["model"] is not None and not isinstance(body["model"], str):
                self._send_err(400, "Field 'model' must be a string")
                return
            add_sp = body.get("add_special_tokens", True)
            if add_sp is None:
                add_sp = True
            if not isinstance(add_sp, bool):
                self._send_err(400, "Field 'add_special_tokens' must be a boolean")
                return
            has_p = body.get("prompt") is not None
            has_m = body.get("messages") is not None
            if not has_p and not has_m:
                self._send_err(400, "Request must specify either 'prompt' or 'messages'")
                return
            if has_p and has_m:
                self._send_err(400, "Request cannot specify both 'prompt' and 'messages'")
                return
            if has_p:
                if not isinstance(body["prompt"], str):
                    self._send_err(400, "Field 'prompt' must be a string")
                    return
                toks = mock_encode(body["prompt"], add_sp)
            else:
                msgs = body["messages"]
                if not isinstance(msgs, list) or len(msgs) == 0:
                    self._send_err(400, "Field 'messages' must be a non-empty array")
                    return
                ctk = body.get("chat_template_kwargs")
                if ctk is not None and not isinstance(ctk, dict):
                    self._send_err(400, "'chat_template_kwargs' must be an object")
                    return
                agp = body.get("add_generation_prompt", True)
                if agp is None:
                    agp = True
                if not isinstance(agp, bool):
                    self._send_err(400, "'add_generation_prompt' must be a boolean")
                    return
                et = (ctk or {}).get("enable_thinking")
                if "enable_thinking" in body and body["enable_thinking"] is not None:
                    et = body["enable_thinking"]
                re_val = (ctk or {}).get("reasoning_effort", "")
                if "reasoning_effort" in body and body["reasoning_effort"] is not None:
                    re_val = body["reasoning_effort"]
                th = body.get("thinking")
                if th is not None:
                    if not isinstance(th, dict):
                        self._send_err(400, "'thinking' must be a JSON object")
                        return
                    tt = th.get("type")
                    if not isinstance(tt, str):
                        self._send_err(400, "'thinking.type' must be a string")
                        return
                    if tt in ("enabled", "adaptive"):
                        th_en = True
                        bt = th.get("budget_tokens")
                        if bt is not None:
                            if isinstance(bt, bool) or not isinstance(bt, int) or bt <= 0:
                                self._send_err(400, "'thinking.budget_tokens' must be a positive integer")
                                return
                    elif tt == "disabled":
                        th_en = False
                        if th.get("budget_tokens") is not None:
                            self._send_err(400, "'thinking.budget_tokens' cannot be set when 'thinking.type' is 'disabled'")
                            return
                    else:
                        self._send_err(400, "'thinking.type' must be 'enabled', 'adaptive', or 'disabled'")
                        return
                    if et is not None and et != th_en:
                        self._send_err(400, "Conflicting 'thinking' and 'enable_thinking' settings")
                        return
                    et = th_en
                if (et is True and re_val in ("off", "none")) or (
                    et is False and re_val not in ("", "off", "none")
                ):
                    self._send_err(400, "Conflicting 'enable_thinking' and 'reasoning_effort' settings")
                    return
                toks = []
                if body.get("tools") and body.get("tool_choice") != "none":
                    toks.extend(mock_encode(json.dumps(body["tools"], sort_keys=True), False))
                for m in msgs:
                    if not isinstance(m, dict) or m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                        self._send_err(400, "Invalid message role")
                        return
                    toks.extend(mock_encode(f"<|im_start|>{m['role']}\n", True))
                    c = m.get("content")
                    if isinstance(c, str):
                        toks.extend(mock_encode(c, False))
                    elif isinstance(c, list):
                        for part in c:
                            if isinstance(part, dict) and part.get("type") == "text":
                                toks.extend(mock_encode(part["text"], False))
                    if m.get("tool_calls"):
                        toks.extend(mock_encode(json.dumps(m["tool_calls"], sort_keys=True), False))
                    toks.extend(mock_encode("<|im_end|>\n", True))
                if agp:
                    toks.extend(mock_encode("<|im_start|>assistant\n<think>", True))
                    if et is False:
                        toks.extend(mock_encode("</think>", True))
            self._send_json(200, {"tokens": toks, "count": len(toks), "max_model_len": mock_max_ctx})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockTokenizeHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        run_tokenize_tests(
            f"http://127.0.0.1:{port}",
            expected_max_ctx=mock_max_ctx,
            arch="qwen4",
            verify_completion_parity=False,
        )
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5.0)
    if os.path.isfile(SERVER_BIN) and os.access(SERVER_BIN, os.X_OK):
        run_version_cli_test()
    run_usage_and_spec_counters_self_test()
    print("\nALL CPU-ONLY POST /tokenize & PROTOCOL ADAPTER SELF-TESTS PASSED!", flush=True)
    return 0


def run_usage_and_spec_counters_self_test() -> None:
    """Pure-CPU C++ & Python unit tests verifying:
      1. `SparklesScheduler` `reasoning_tokens` tracking on `TokenEvent`, `FastTokenEvent` (SPSC),
         and `RequestHandle` (forced `</think>`, natural `</think>`, `start_in_think=false`,
         and `reasoning_tokens <= completion_tokens` invariant).
      2. `SparklesScheduler` speculative step counters (`spec_dflash2_steps`, `spec_solo_mtp_steps`,
         `spec_suffix_steps`, `spec_batch_mtp_steps`) so non-DFlash2 backends (M5-like MTP+Suffix)
         never falsely increment `spec_dflash2_steps`.
      3. Real C++ `sparkles::proto` `/v1/responses` non-streaming & SSE `output_tokens_details.reasoning_tokens`
         plus clamping when `reasoning_tokens > output_tokens`.
      4. `src/sparkles_server.cpp` `/v1/chat/completions` `completion_tokens_details.reasoning_tokens`
         (non-streaming + SSE final chunk) and `/health`/`/stats` spec-step fields.
      5. `.agents/skills/verify-sparkles-serving/scripts/drive.py` `discover_model_id()` auto-discovery
         against `/v1/models` and `--model` override.
    """
    print("\n=== Pure-CPU Usage reasoning_tokens, Spec Counters & Model Discovery Self-Test ===", flush=True)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")

    # 1. Compile and run real C++17 CPU unit test against sparkles_scheduler + sparkles_protocol_adapters.h
    cpp_src = r'''
#include "sparkles_scheduler.h"
#include "sparkles_protocol_adapters.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace sparkles;

namespace {

class CpuMockBackend final : public SparklesBackend {
public:
    static constexpr int32_t TOK_THINK_OPEN  = 900;
    static constexpr int32_t TOK_THINK_CLOSE = 901;
    static constexpr int32_t TOK_EOS         = 902;

    enum class Mode { AR = 0, BLOCK_SPEC = 1, MTP_SUFFIX = 2 };

    explicit CpuMockBackend(Mode m) : mode_(m) {
        caps_.model_arch           = "cpu_mock";
        caps_.default_model_name   = "CPU-Mock";
        caps_.max_batch            = 4u;
        caps_.max_ctx              = 1024u;
        caps_.vocab_size           = 1024u;
        caps_.paged_kv             = true;
        caps_.kv_page_tokens       = 16u;
        caps_.kv_pool_pages        = 128u;
        caps_.max_pages_per_seq    = 64u;
        caps_.uses_state_snapshots = false;
        caps_.eos_token_ids        = {TOK_EOS};
        if (m == Mode::BLOCK_SPEC) {
            caps_.has_speculation     = true;
            caps_.has_block_spec      = true;
            caps_.max_block_spec_emit = 4u;
        } else if (m == Mode::MTP_SUFFIX) {
            caps_.has_speculation = true;
            caps_.has_block_spec  = false;
            caps_.has_mtp         = true;
            caps_.has_batch_mtp   = true;
            caps_.batch_mtp_cap   = 4u;
            caps_.batch_mtp_depth = 2u;
            caps_.has_suffix_spec = true;
        }
        pos_.assign(caps_.max_batch, 0u);
        saw_open_.assign(caps_.max_batch, false);
        saw_close_.assign(caps_.max_batch, false);
        think_n_.assign(caps_.max_batch, 0u);
        content_n_.assign(caps_.max_batch, 0u);
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return 0.0; }
    void sync_stream() override {}
    void reset_session(uint32_t s) override {
        pos_[s] = 0u;
        saw_open_[s] = false;
        saw_close_[s] = false;
        think_n_[s] = 0u;
        content_n_[s] = 0u;
    }
    uint32_t session_pos(uint32_t s) const override { return pos_[s]; }
    uint32_t mtp_slot_pos(uint32_t s) const override { return pos_[s] > 0u ? pos_[s] - 1u : 0u; }
    bool block_spec_slot_valid(uint32_t) const override { return caps_.has_block_spec; }
    bool suffix_batch_has_match(uint32_t, const uint32_t*) const override {
        return caps_.has_suffix_spec && ((slot0_calls_ % 2u) == 0u);
    }
    bool set_session_pages(uint32_t, const int32_t*, uint32_t) override { return true; }
    bool copy_kv_page(int32_t, int32_t) override { return true; }

    bool prefill_chunk(uint32_t s, const int32_t* toks, uint32_t T,
                       bool compute_next, const SamplingParams*, int32_t* out, bool) override {
        for (uint32_t i = 0u; i < T; ++i) ingest(s, toks[i]);
        if (compute_next && out) *out = next_tok(s);
        return true;
    }

    bool decode_batch(uint32_t B, const uint32_t* slots, const int32_t* in_toks,
                      const SamplingParams*, int32_t* out_toks) override {
        for (uint32_t i = 0u; i < B; ++i) {
            ingest(slots[i], in_toks[i]);
            out_toks[i] = next_tok(slots[i]);
        }
        return true;
    }

    bool spec_step_slot0_ex(int32_t cur_tok, uint32_t max_emit, bool, bool,
                            std::vector<int32_t>& emitted, uint64_t* drafted,
                            uint64_t* accepted, const SamplingParams*, bool) override {
        ++slot0_calls_;
        const uint32_t n = std::min<uint32_t>(max_emit, 4u);
        emitted.clear();
        int32_t t = cur_tok;
        for (uint32_t k = 0u; k < n; ++k) {
            ingest(0u, t);
            const int32_t nt = next_tok(0u);
            emitted.push_back(nt);
            t = nt;
            if (nt == TOK_EOS) break;
        }
        if (drafted)  *drafted  = n > 0u ? (uint64_t)(n - 1u) : 0ull;
        if (accepted) *accepted = !emitted.empty() ? (uint64_t)(emitted.size() - 1u) : 0ull;
        return true;
    }

    bool spec_step_batch_ex(BatchSpecMode mode, uint32_t B, const uint32_t* slots,
                            const int32_t* in_toks, const uint32_t* max_emit, bool,
                            BatchSpecResult& res, const SamplingParams*, const uint8_t*) override {
        res.ran_block_verify = (mode == BatchSpecMode::BLOCK_SPEC);
        const uint32_t cap = (mode == BatchSpecMode::MTP1) ? (caps_.batch_mtp_depth + 1u) : 4u;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t s = slots[i];
            const uint32_t lim = max_emit ? std::min<uint32_t>(max_emit[i], cap) : cap;
            int32_t t = in_toks[i];
            uint32_t cnt = 0u;
            for (uint32_t k = 0u; k < lim; ++k) {
                ingest(s, t);
                const int32_t nt = next_tok(s);
                res.out_tokens_stride8[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + k] = nt;
                ++cnt;
                t = nt;
                if (nt == TOK_EOS) break;
            }
            res.out_counts[i] = cnt;
            res.drafted  += lim > 0u ? (uint64_t)(lim - 1u) : 0ull;
            res.accepted += cnt > 0u ? (uint64_t)(cnt - 1u) : 0ull;
        }
        return true;
    }

    uint32_t natural_close_after = 0u;
    uint32_t content_target_len  = 4u;

private:
    void ingest(uint32_t s, int32_t tok) {
        pos_[s] += 1u;
        if (tok == TOK_THINK_OPEN)  saw_open_[s]  = true;
        if (tok == TOK_THINK_CLOSE) saw_close_[s] = true;
    }

    int32_t next_tok(uint32_t s) {
        if (saw_open_[s] && !saw_close_[s]) {
            if (natural_close_after > 0u && think_n_[s] >= natural_close_after) {
                return TOK_THINK_CLOSE;
            }
            return 100 + (int32_t)(think_n_[s]++);
        }
        if (content_n_[s] >= content_target_len) return TOK_EOS;
        return 200 + (int32_t)(content_n_[s]++);
    }

    Mode                  mode_;
    BackendCapabilities   caps_{};
    std::vector<uint32_t> pos_;
    std::vector<bool>     saw_open_;
    std::vector<bool>     saw_close_;
    std::vector<uint32_t> think_n_;
    std::vector<uint32_t> content_n_;
    mutable uint32_t      slot0_calls_ = 0u;
};

} // namespace

int main() {
    static_assert(sizeof(FastTokenEvent) <= 24u, "FastTokenEvent struct layout regression");

    SchedulerConfig cfg{};
    cfg.max_prefix_checkpoints = 4u;
    cfg.think_open_id          = CpuMockBackend::TOK_THINK_OPEN;
    cfg.think_close_id         = CpuMockBackend::TOK_THINK_CLOSE;

    const std::vector<int32_t> think_prompt = {1, 2, 3, CpuMockBackend::TOK_THINK_OPEN};
    const std::vector<int32_t> plain_prompt = {1, 2, 3, 4};

    // 1. AR forced </think> via thinking_budget_tokens=5 (blocking TokenEvent path)
    {
        CpuMockBackend be(CpuMockBackend::Mode::AR);
        SparklesScheduler sched(&be, cfg);
        RequestSpec r{};
        r.prompt_tokens          = think_prompt;
        r.max_tokens             = 32u;
        r.start_in_think         = true;
        r.thinking_budget_tokens = 5u;
        auto h = sched.submit(r);
        while (sched.has_pending_work()) sched.step_once();

        uint32_t last_comp = 0u, last_reas = 0u;
        bool saw_fin = false;
        TokenEvent ev{};
        while (h->pop_event(ev)) {
            assert(ev.reasoning_tokens <= ev.completion_tokens);
            assert(ev.reasoning_tokens >= last_reas);
            last_comp = ev.completion_tokens;
            last_reas = ev.reasoning_tokens;
            if (ev.finished) saw_fin = true;
        }
        assert(saw_fin);
        assert(last_reas == 5u);
        assert(last_comp == 11u); // 5 think + </think> + 4 content + EOS
        assert(h->reasoning_tokens == 5u);
    }

    // 2. SPSC FastTokenEvent path with start_in_think=true, natural close after 3
    {
        CpuMockBackend be(CpuMockBackend::Mode::BLOCK_SPEC);
        be.natural_close_after = 3u;
        SparklesScheduler sched(&be, cfg);
        RequestSpec r{};
        r.prompt_tokens  = think_prompt;
        r.max_tokens     = 32u;
        r.start_in_think = true;
        r.wakeup         = std::make_shared<EventWakeup>();
        auto h = sched.submit(r);
        while (sched.has_pending_work()) sched.step_once();

        uint32_t last_comp = 0u, last_reas = 0u;
        bool saw_fin = false;
        FastTokenEvent fe{};
        while (h->try_pop_fast_event(fe)) {
            assert(fe.reasoning_tokens <= fe.completion_tokens);
            assert(fe.reasoning_tokens >= last_reas);
            last_comp = fe.completion_tokens;
            last_reas = fe.reasoning_tokens;
            if (fe.flags & FastTokenEvent::FLAG_FINISHED) saw_fin = true;
        }
        assert(saw_fin);
        assert(last_reas == 3u);
        assert(last_comp == 9u); // 3 think + </think> + 4 content + EOS
        const SchedulerStats st = sched.stats();
        assert(st.spec_dflash2_steps > 0u);
        assert(st.spec_solo_mtp_steps == 0u);
        assert(st.spec_suffix_steps == 0u);
    }

    // 3. start_in_think=false => reasoning_tokens == 0
    {
        CpuMockBackend be(CpuMockBackend::Mode::AR);
        SparklesScheduler sched(&be, cfg);
        RequestSpec r{};
        r.prompt_tokens  = plain_prompt;
        r.max_tokens     = 16u;
        r.start_in_think = false;
        auto h = sched.submit(r);
        while (sched.has_pending_work()) sched.step_once();
        assert(h->reasoning_tokens == 0u);
        assert(h->completion_tokens == 5u);
    }

    // 4. M5-like non-block-spec MTP+Suffix backend: solo + batched MTP => spec_dflash2_steps MUST stay 0!
    {
        CpuMockBackend be(CpuMockBackend::Mode::MTP_SUFFIX);
        be.content_target_len = 16u;
        SparklesScheduler sched(&be, cfg);
        // Solo request first (exercises slot-0 solo MTP + suffix)
        {
            RequestSpec r{};
            r.prompt_tokens  = plain_prompt;
            r.max_tokens     = 24u;
            r.start_in_think = false;
            auto h = sched.submit(r);
            while (sched.has_pending_work()) sched.step_once();
            assert(h->reasoning_tokens == 0u);
        }
        const SchedulerStats st1 = sched.stats();
        assert(st1.spec_dflash2_steps == 0u);
        assert(st1.spec_solo_mtp_steps > 0u);
        assert(st1.spec_suffix_steps > 0u);
        assert(st1.spec_batch_mtp_steps == 0u);

        // Concurrent B=2 requests (exercises batched MTP)
        {
            RequestSpec r0{}, r1{};
            r0.prompt_tokens = {10, 11, 12}; r0.max_tokens = 24u;
            r1.prompt_tokens = {20, 21, 22}; r1.max_tokens = 24u;
            auto h0 = sched.submit(r0);
            auto h1 = sched.submit(r1);
            while (sched.has_pending_work()) sched.step_once();
            assert(h0->completion_tokens > 0u && h1->completion_tokens > 0u);
        }
        const SchedulerStats st2 = sched.stats();
        assert(st2.spec_dflash2_steps == 0u);
        assert(st2.spec_batch_mtp_steps > 0u);
        assert(st2.spec_solo_mtp_steps >= st1.spec_solo_mtp_steps);
        assert(st2.spec_suffix_steps >= st1.spec_suffix_steps);
    }

    // 5. Real C++ OpenAI /v1/responses non-streaming & SSE output_tokens_details.reasoning_tokens
    {
        const std::vector<CompletedToolCall> no_tools;
        std::string r_nonstream = proto::format_openai_responses_response(
            "resp_1", "Mistral-5-Nano", 1700000000, "",
            "thinking...", "42", no_tools, "stop", false,
            100u, 20u, 80u, 7u);
        assert(r_nonstream.find("\"output_tokens_details\":{\"reasoning_tokens\":7}") != std::string::npos);

        std::string r_clamped = proto::format_openai_responses_response(
            "resp_2", "Mistral-5-Nano", 1700000000, "",
            "thinking...", "42", no_tools, "stop", false,
            100u, 12u, 0u, 99u);
        assert(r_clamped.find("\"output_tokens_details\":{\"reasoning_tokens\":12}") != std::string::npos);

        std::string r_zero = proto::format_openai_responses_response(
            "resp_3", "Mistral-5-Nano", 1700000000, "",
            "", "42", no_tools, "stop", false,
            100u, 5u, 0u, 0u);
        assert(r_zero.find("\"output_tokens_details\":{\"reasoning_tokens\":0}") != std::string::npos);

        proto::ResponsesSseState sse{};
        sse.resp_id = "resp_sse_1";
        sse.model = "Mistral-5-Nano";
        sse.created_at = 1700000000;
        std::string sse_out;
        StreamDelta d{};
        d.reasoning = "step 1";
        d.content = "done";
        sse.emit_delta(sse_out, d);
        sse.emit_finalize(sse_out, no_tools, "stop", false, "", 50u, 15u, 32u, 9u);
        assert(sse_out.find("event: response.completed\n") != std::string::npos);
        assert(sse_out.find("\"output_tokens_details\":{\"reasoning_tokens\":9}") != std::string::npos);
    }

    printf("CPU_SCHEDULER_AND_ADAPTER_UNIT_TESTS_OK\n");
    return 0;
}
'''

    tmp_dir = tempfile.mkdtemp(prefix="sparkles_cpu_unit_")
    try:
        cpp_path = os.path.join(tmp_dir, "test_cpu_unit.cpp")
        bin_path = os.path.join(tmp_dir, "test_cpu_unit")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(cpp_src)
        cxx = shutil.which("g++") or shutil.which("c++") or "g++"
        cmd = [
            cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{src_dir}",
            cpp_path,
            os.path.join(src_dir, "sparkles_scheduler.cpp"),
            os.path.join(src_dir, "core", "json_schema_grammar.cpp"),
            "-lpthread",
            "-o", bin_path,
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0, env=env)
        assert comp.returncode == 0, f"CPU unit test compile failed:\nstdout={comp.stdout}\nstderr={comp.stderr}"
        run = subprocess.run([bin_path], capture_output=True, text=True, timeout=30.0, env=env)
        assert run.returncode == 0 and "CPU_SCHEDULER_AND_ADAPTER_UNIT_TESTS_OK" in run.stdout, (
            f"CPU unit test run failed (rc={run.returncode}):\nstdout={run.stdout}\nstderr={run.stderr}"
        )
        print("  [PASS] Real C++17 SparklesScheduler reasoning_tokens + FastTokenEvent + M5 spec counters + /v1/responses usage")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 2. Verify sparkles_server.cpp wires completion_tokens_details.reasoning_tokens & spec_solo_mtp_steps/spec_suffix_steps
    server_src = open(os.path.join(src_dir, "sparkles_server.cpp"), "r", encoding="utf-8").read()
    for needle in (
        '\\"completion_tokens_details\\":{\\"reasoning_tokens\\":',
        '\\"spec_solo_mtp_steps\\":',
        '\\"spec_suffix_steps\\":',
        'c.reasoning_toks',
    ):
        assert needle in server_src, f"Missing expected usage/telemetry wiring {needle!r} in src/sparkles_server.cpp"
    print("  [PASS] sparkles_server.cpp wires completion_tokens_details.reasoning_tokens & spec_solo_mtp/suffix telemetry")

    # 3. Verify drive.py discover_model_id() dynamically queries GET /v1/models and honors explicit override
    scripts_dir = os.path.join(repo_root, ".agents", "skills", "verify-sparkles-serving", "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import drive as verify_drive  # type: ignore

    class MockModelsHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                raw = json.dumps({"object": "list", "data": [{"id": "Mistral-5-Nano", "object": "model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    msrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockModelsHandler)
    mport = msrv.server_address[1]
    mt = threading.Thread(target=msrv.serve_forever, daemon=True)
    mt.start()
    try:
        mbase = f"http://127.0.0.1:{mport}"
        assert verify_drive.discover_model_id(mbase) == "Mistral-5-Nano"
        assert verify_drive.discover_model_id(mbase, override="Custom-Model") == "Custom-Model"
    finally:
        msrv.shutdown()
        msrv.server_close()
        mt.join(timeout=5.0)
    print("  [PASS] drive.py discover_model_id() auto-discovers GET /v1/models and respects --model override")


def run_version_cli_test() -> None:
    """Verify sparkles_server --version and -V exit 0 and print version + commit + CUDA info."""
    print("\n=== CLI Version Flag Test (--version / -V) ===", flush=True)
    for flag in ("--version", "-V"):
        res = subprocess.run([SERVER_BIN, flag], capture_output=True, text=True, timeout=10.0)
        assert res.returncode == 0, f"{SERVER_BIN} {flag} failed (rc={res.returncode}): stderr={res.stderr!r}"
        line = res.stdout.strip()
        assert line.startswith("sparkles_server "), f"Unexpected {flag} output: {line!r}"
        assert "commit " in line and "cuda " in line, f"Missing commit/cuda metadata in {flag}: {line!r}"
        print(f"  [PASS] {SERVER_BIN} {flag}: {line}", flush=True)


def run_synthetic_m5_tokenize_e2e(max_ctx: int = 512) -> int:
    """Live E2E POST /tokenize verification against build/sparkles_server --arch m5 on a tiny synthetic checkpoint."""
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    import test_m5_reference  # type: ignore

    tmp_dir = tempfile.mkdtemp(prefix="sparkles_tok_m5_")
    proc: subprocess.Popen | None = None
    try:
        test_m5_reference.generate_synthetic_checkpoint(tmp_dir, seed=1234)
        port = pick_free_port()
        base = f"http://127.0.0.1:{port}"
        cmd = [
            SERVER_BIN,
            "--arch", "m5",
            "--model", tmp_dir,
            "--no-vision",
            "--no-graph",
            "--max-batch", "2",
            "--max-ctx", str(max_ctx),
            "--kv-pages", "64",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        print(f"[TEST:synthetic-m5] Launching: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 60.0:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"Synthetic M5 server exited early ({proc.returncode}):\n{err}")
            try:
                h = http_get_json(f"{base}/health", timeout=2.0)
                if h.get("status") == "ok":
                    assert h.get("model_arch") == "m5", f"Unexpected model_arch: {h}"
                    assert h.get("max_ctx") == max_ctx, f"Unexpected max_ctx: {h}"
                    print(
                        f"[TEST:synthetic-m5] Ready in {time.monotonic() - t0:.2f}s "
                        f"(arch={h.get('model_arch')}, max_ctx={h.get('max_ctx')})",
                        flush=True,
                    )
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Synthetic M5 server timed out waiting for /health")

        run_tokenize_tests(
            base,
            expected_max_ctx=max_ctx,
            arch="m5",
            verify_completion_parity=True,
        )
        run_completion_logprobs_tests(base)
    finally:
        if proc is not None:
            stop_server(proc, "synthetic-m5")
            rc = proc.returncode
            shutil.rmtree(tmp_dir, ignore_errors=True)
            assert rc == 0, f"Synthetic M5 server did not exit cleanly on SIGTERM (rc={rc})"
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\nALL SYNTHETIC M5 LIVE POST /tokenize E2E TESTS PASSED (SIGTERM rc=0)!", flush=True)
    return 0


def cli_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sparkles protocol adapters & POST /tokenize test suite")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU offline POST /tokenize contract test")
    ap.add_argument(
        "--synthetic-m5",
        action="store_true",
        help="Run live POST /tokenize E2E test on a tiny synthetic M5 checkpoint",
    )
    ap.add_argument("--base-url", default=None, help="Run against an already-running Sparkles server URL")
    ap.add_argument("--tokenize-only", action="store_true", help="Run only POST /tokenize checks (with --base-url)")
    ap.add_argument("--max-ctx", type=int, default=512, help="max_ctx for --synthetic-m5 (default: 512)")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_tokenize_contract_self_test()

    if args.synthetic_m5:
        return run_synthetic_m5_tokenize_e2e(max_ctx=args.max_ctx)

    if args.base_url:
        b = args.base_url.rstrip("/")
        run_tokenize_tests(b, verify_completion_parity=not args.tokenize_only)
        if not args.tokenize_only:
            run_completion_logprobs_tests(b)
        return 0

    if not os.path.exists(MODEL_PATH):
        if "SPARKLES_MODEL" in os.environ:
            raise FileNotFoundError(f"SPARKLES_MODEL not found: {MODEL_PATH}")
        print(
            f"[INFO] Default Qwen4 checkpoint {MODEL_PATH!r} not present; "
            "running pure-CPU POST /tokenize contract self-test "
            "(pass --synthetic-m5 for live M5 E2E or set SPARKLES_MODEL for full Qwen4 E2E).",
            flush=True,
        )
        return run_tokenize_contract_self_test()

    return main()



def run_completion_logprobs_tests(base: str) -> None:
    print("\n=== POST /v1/completions Prompt & Token Logprobs Tests ===", flush=True)

    prompt = "The quick brown fox jumps over the lazy dog near the riverbank."
    # 1. echo=True, logprobs=1, max_tokens=1 (fidelity.py primary mode)
    r1 = http_post_json(
        f"{base}/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
        },
    )
    c1 = r1["choices"][0]
    u1 = r1["usage"]
    P = u1["prompt_tokens"]
    assert P >= 4, f"Expected >= 4 prompt tokens, got {P}"
    assert u1.get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0, (
        f"echo+logprobs must bypass prefix cache, got usage={u1}"
    )
    lp1 = c1.get("logprobs")
    assert isinstance(lp1, dict), f"Missing choices[0].logprobs: {c1}"
    toks1 = lp1["tokens"]
    tlps1 = lp1["token_logprobs"]
    tops1 = lp1["top_logprobs"]
    offs1 = lp1["text_offset"]
    assert len(toks1) == len(tlps1) == len(tops1) == len(offs1), (
        f"Mismatched logprob array lengths: {len(toks1)}, {len(tlps1)}, {len(tops1)}, {len(offs1)}"
    )
    assert len(tlps1) >= P, f"Expected >= {P} logprobs, got {len(tlps1)}"
    assert tlps1[0] is None and tops1[0] is None, f"Index 0 must be null: {tlps1[0]}, {tops1[0]}"
    for idx, val in enumerate(tlps1[1:], start=1):
        assert isinstance(val, (int, float)) and math.isfinite(val) and val <= 1e-5, (
            f"Invalid logprob at idx={idx}: {val}"
        )
        assert isinstance(tops1[idx], dict) and len(tops1[idx]) == 1, (
            f"Invalid top_logprobs at idx={idx}: {tops1[idx]}"
        )
    assert offs1 == sorted(offs1) and offs1[0] == 0, f"Non-monotonic text_offset: {offs1}"

    # Repeat immediately to prove cold prefill bypass (cached_tokens == 0) + determinism
    r1_rep = http_post_json(
        f"{base}/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
        },
    )
    assert r1_rep["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0) == 0, (
        f"Repeat echo+logprobs must bypass prefix cache: {r1_rep['usage']}"
    )
    tlps1_rep = r1_rep["choices"][0]["logprobs"]["token_logprobs"]
    assert len(tlps1_rep) == len(tlps1)
    for a, b in zip(tlps1[1:], tlps1_rep[1:]):
        assert abs(a - b) <= 1e-5, f"Non-deterministic prompt logprob: {a} vs {b}"
    print(f"  [PASS] echo=true, logprobs=1, max_tokens=1 (P={P}, len={len(tlps1)}, cached=0)")

    # 2. vLLM-compatible prompt_logprobs=0 fallback mode
    r2 = http_post_json(
        f"{base}/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 0,
        },
    )
    plp2 = r2["choices"][0].get("prompt_logprobs")
    assert isinstance(plp2, list) and len(plp2) == P, f"Bad prompt_logprobs len: {plp2}"
    assert plp2[0] is None, f"prompt_logprobs[0] must be null: {plp2[0]}"
    for idx in range(1, P):
        slot = plp2[idx]
        assert isinstance(slot, dict) and len(slot) == 1, f"Bad prompt_logprobs[{idx}]: {slot}"
        entry = next(iter(slot.values()))
        assert isinstance(entry, dict) and isinstance(entry.get("logprob"), (int, float)), (
            f"Bad prompt_logprobs[{idx}] entry: {slot}"
        )
        assert abs(entry["logprob"] - tlps1[idx]) <= 1e-5, (
            f"prompt_logprobs[{idx}]={entry['logprob']} != echo token_logprobs[{idx}]={tlps1[idx]}"
        )
    print(f"  [PASS] prompt_logprobs=0 matches echo=true, logprobs=1 across all {P - 1} scored tokens")

    # 3. max_tokens=0 with echo=True, logprobs=1
    r3 = http_post_json(
        f"{base}/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": 0,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
        },
    )
    c3 = r3["choices"][0]
    assert c3["finish_reason"] == "length", f"Expected finish_reason='length', got {c3['finish_reason']}"
    assert r3["usage"]["completion_tokens"] == 0, f"Expected 0 completion tokens: {r3['usage']}"
    tlps3 = c3["logprobs"]["token_logprobs"]
    assert len(tlps3) == P and tlps3[0] is None
    for idx in range(1, P):
        assert abs(tlps3[idx] - tlps1[idx]) <= 1e-5
    print(f"  [PASS] max_tokens=0 with echo=true, logprobs=1 (len={len(tlps3)}, finish_reason=length)")

    # 4. echo=False, logprobs=1, max_tokens=4 (generated token logprobs only)
    r4 = http_post_json(
        f"{base}/v1/completions",
        {
            "prompt": prompt,
            "max_tokens": 4,
            "temperature": 0.0,
            "ignore_eos": True,
            "echo": False,
            "logprobs": 1,
        },
    )
    c4 = r4["choices"][0]
    lp4 = c4["logprobs"]
    assert len(lp4["token_logprobs"]) == 4, f"Expected 4 gen logprobs, got {lp4}"
    for idx, val in enumerate(lp4["token_logprobs"]):
        assert isinstance(val, (int, float)) and math.isfinite(val) and val <= 1e-5, (
            f"Invalid gen logprob at idx={idx}: {val}"
        )
    if len(tlps1) > P:
        # Batched HMMA (mb=P) vs single-row GEMV (mb=1) FP32 reduction order may differ by ~1e-5
        assert abs(lp4["token_logprobs"][0] - tlps1[P]) <= 1e-3, (
            f"First gen logprob mismatch: {lp4['token_logprobs'][0]} vs {tlps1[P]}"
        )
    print(f"  [PASS] echo=false, logprobs=1, max_tokens=4 (gen_lps={[round(x, 4) for x in lp4['token_logprobs']]})")

    # 5. HTTP 400 validation on invalid logprobs / prompt_logprobs / stream+logprobs
    for bad_label, bad_payload in [
        ("logprobs=-1", {"prompt": "hi", "max_tokens": 1, "logprobs": -1}),
        ("logprobs=99", {"prompt": "hi", "max_tokens": 1, "logprobs": 99}),
        ("logprobs=str", {"prompt": "hi", "max_tokens": 1, "logprobs": "1"}),
        ("logprobs=bool", {"prompt": "hi", "max_tokens": 1, "logprobs": True}),
        ("prompt_logprobs=-1", {"prompt": "hi", "max_tokens": 1, "prompt_logprobs": -1}),
        ("prompt_logprobs=str", {"prompt": "hi", "max_tokens": 1, "prompt_logprobs": "0"}),
        ("stream+logprobs", {"prompt": "hi", "max_tokens": 1, "stream": True, "echo": True, "logprobs": 1}),
    ]:
        st, err_body = http_post_raw(f"{base}/v1/completions", bad_payload)
        _assert_openai_error(st, err_body, 400, f"/v1/completions {bad_label}")
    print("  [PASS] /v1/completions invalid logprobs/prompt_logprobs/stream HTTP 400 validation")


def run_presence_penalty_tests(base: str, mode_label: str) -> None:
    print(f"\n=== 1. presence_penalty Tests ({mode_label}) ===", flush=True)

    # 1a. Bit-exact 0.0 vs omitted (both greedy and stochastic!)
    p_base = {
        "messages": [{"role": "user", "content": "Explain in 2 sentences why hash tables offer O(1) average lookup."}],
        "enable_thinking": False,
        "max_tokens": 48,
        "temperature": 0.0,
    }
    r_omit = http_post_json(f"{base}/v1/chat/completions", p_base)
    r_zero = http_post_json(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": 0.0})
    txt_omit = r_omit["choices"][0]["message"]["content"]
    txt_zero = r_zero["choices"][0]["message"]["content"]
    assert txt_omit == txt_zero and len(txt_omit) > 0, f"Greedy bit-exact mismatch:\n{txt_omit!r}\nvs\n{txt_zero!r}"
    print(f"  [PASS] Greedy presence_penalty=0.0 bit-exact vs omitted ({len(txt_omit)} chars)")

    p_stoch = {
        "messages": [{"role": "user", "content": "List 5 colors in a short sentence."}],
        "enable_thinking": False,
        "max_tokens": 40,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 12345,
    }
    rs_omit = http_post_json(f"{base}/v1/chat/completions", p_stoch)
    rs_zero = http_post_json(f"{base}/v1/chat/completions", {**p_stoch, "presence_penalty": 0.0})
    stxt_omit = rs_omit["choices"][0]["message"]["content"]
    stxt_zero = rs_zero["choices"][0]["message"]["content"]
    assert stxt_omit == stxt_zero and len(stxt_omit) > 0, (
        f"Stochastic bit-exact mismatch:\n{stxt_omit!r}\nvs\n{stxt_zero!r}"
    )
    print(f"  [PASS] Stochastic presence_penalty=0.0 bit-exact vs omitted ({len(stxt_omit)} chars)")

    # 1b. Repetition suppression with presence_penalty=1.5 (greedy AND stochastic)
    rep_prompt = {
        "messages": [
            {
                "role": "user",
                "content": "Output the single word banana repeated 35 times separated by single spaces, nothing else.",
            }
        ],
        "enable_thinking": False,
        "max_tokens": 64,
        "temperature": 0.0,
    }
    r_rep0 = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 0.0})
    r_rep15 = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 1.5})
    t0 = r_rep0["choices"][0]["message"]["content"]
    t15 = r_rep15["choices"][0]["message"]["content"]
    c0 = t0.lower().count("banana")
    c15 = t15.lower().count("banana")
    print(f"  [INFO] Greedy repetition count 'banana': pp=0.0 -> {c0}, pp=1.5 -> {c15}")
    assert t0 != t15, "presence_penalty=1.5 had zero effect on greedy repetition!"
    assert c15 < c0, f"Expected presence_penalty=1.5 to suppress 'banana' ({c15} not < {c0})"
    print(f"  [PASS] Greedy presence_penalty=1.5 suppressed repetition ({c0} -> {c15})")

    # Stochastic repetition suppression
    rep_stoch = {
        **rep_prompt,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "seed": 777,
    }
    rs_rep0 = http_post_json(f"{base}/v1/chat/completions", {**rep_stoch, "presence_penalty": 0.0})
    rs_rep15 = http_post_json(f"{base}/v1/chat/completions", {**rep_stoch, "presence_penalty": 1.5})
    st0 = rs_rep0["choices"][0]["message"]["content"]
    st15 = rs_rep15["choices"][0]["message"]["content"]
    sc0 = st0.lower().count("banana")
    sc15 = st15.lower().count("banana")
    print(f"  [INFO] Stochastic repetition count 'banana': pp=0.0 -> {sc0}, pp=1.5 -> {sc15}")
    assert st0 != st15, "presence_penalty=1.5 had zero effect on stochastic repetition!"
    assert sc15 < sc0, f"Expected stochastic presence_penalty=1.5 to suppress 'banana' ({sc15} not < {sc0})"
    print(f"  [PASS] Stochastic presence_penalty=1.5 suppressed repetition ({sc0} -> {sc15})")

    # 1c. Verify presence_penalty resets cleanly on the next reply & validation rejects out-of-range
    r_rep0_again = http_post_json(f"{base}/v1/chat/completions", {**rep_prompt, "presence_penalty": 0.0})
    assert r_rep0_again["choices"][0]["message"]["content"] == t0, "Follow-up pp=0.0 diverged from baseline!"

    code_hi, err_hi = http_post_raw(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": 2.5})
    assert code_hi == 400, f"Expected HTTP 400 for presence_penalty=2.5, got {code_hi}: {err_hi}"
    code_lo, err_lo = http_post_raw(f"{base}/v1/chat/completions", {**p_base, "presence_penalty": -2.5})
    assert code_lo == 400, f"Expected HTTP 400 for presence_penalty=-2.5, got {code_lo}: {err_lo}"

    # 1d. Request-level qwen4_card sampling_preset works cleanly
    r_card = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Say hello in one sentence."}],
            "enable_thinking": False,
            "max_tokens": 32,
            "sampling_preset": "qwen4_card",
            "seed": 42,
        },
    )
    assert len(r_card["choices"][0]["message"]["content"]) > 0
    print("  [PASS] presence_penalty validation + qwen4_card preset passed")

    # 1e. Verify zero lazy CUDA graph captures
    h = http_get_json(f"{base}/health")
    assert h.get("lazy_graph_captures", -1) == 0, f"Unexpected lazy_graph_captures: {h.get('lazy_graph_captures')}"
    print(f"  [PASS] lazy_graph_captures == 0 ({mode_label})")


def run_anthropic_messages_tests(base: str) -> None:
    print("\n=== 2. Anthropic POST /v1/messages Tests ===", flush=True)

    # 2a. Non-streaming basic (thinking disabled)
    r1 = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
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
    assert text_blocks and "42" in text_blocks[0]["text"], f"Expected 42 in text block: {r1['content']}"
    assert r1["usage"]["input_tokens"] > 0 and r1["usage"]["output_tokens"] > 0
    assert "cache_read_input_tokens" in r1["usage"]
    print(f"  [PASS] Non-streaming /v1/messages basic: {text_blocks[0]['text']!r}")

    # 2b. Non-streaming with thinking enabled
    r_think = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "What is 17 + 25? Reply briefly."}],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
        },
    )
    t_blocks = [b for b in r_think["content"] if b["type"] == "thinking"]
    a_blocks = [b for b in r_think["content"] if b["type"] == "text"]
    assert t_blocks and len(t_blocks[0]["thinking"]) > 0, f"Expected thinking block: {r_think['content']}"
    assert a_blocks and "42" in a_blocks[0]["text"], f"Expected 42 in answer: {r_think['content']}"
    print(f"  [PASS] Non-streaming /v1/messages thinking ({len(t_blocks[0]['thinking'])} chars thinking + text)")

    # 2c. Streaming SSE with thinking enabled
    evs = http_post_named_sse(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 192,
            "messages": [{"role": "user", "content": "What is 10 + 15? Reply briefly."}],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 128},
            "stream": True,
        },
    )
    ev_names = [e[0] for e in evs]
    assert ev_names[0] == "message_start", f"First SSE event must be message_start: {ev_names[:5]}"
    assert "content_block_start" in ev_names
    assert "content_block_delta" in ev_names
    assert "content_block_stop" in ev_names
    assert "message_delta" in ev_names
    assert ev_names[-1] == "message_stop", f"Last SSE event must be message_stop: {ev_names[-3:]}"
    delta_types = {e[1]["delta"]["type"] for e in evs if e[0] == "content_block_delta"}
    assert "text_delta" in delta_types, f"Missing text_delta in SSE: {delta_types}"
    assert "thinking_delta" in delta_types, f"Missing thinking_delta in SSE: {delta_types}"
    stream_text = "".join(
        e[1]["delta"]["text"]
        for e in evs
        if e[0] == "content_block_delta" and e[1]["delta"]["type"] == "text_delta"
    )
    assert "25" in stream_text, f"Unexpected streamed text: {stream_text!r}"
    print(f"  [PASS] Streaming SSE /v1/messages ({len(evs)} events, deltas={sorted(delta_types)}, text={stream_text!r})")

    # 2d. Tool use + tool_result multi-turn round-trip (plus cache_read_input_tokens!)
    weather_tool = {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
            },
            "required": ["city"],
        },
    }
    sys_blocks = [{"type": "text", "text": "You are a helpful weather assistant. Use tools when asked about weather."}]
    r_tu = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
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
    assert len(tu_blocks) >= 1, f"Missing tool_use block: {r_tu['content']}"
    tu = tu_blocks[0]
    assert tu["name"] == "get_weather"
    assert isinstance(tu["input"], dict) and "tokyo" in json.dumps(tu["input"]).lower(), f"Bad tool_use input: {tu}"
    print(f"  [PASS] Non-streaming /v1/messages tool_use: {tu['name']}({tu['input']})")

    # Streaming tool_use check
    evs_tu = http_post_named_sse(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
            "system": sys_blocks,
            "messages": [{"role": "user", "content": "What is the weather in Tokyo right now?"}],
            "tools": [weather_tool],
            "tool_choice": {"type": "tool", "name": "get_weather"},
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
            "stream": True,
        },
    )
    tu_deltas = [
        e[1]["delta"]["partial_json"]
        for e in evs_tu
        if e[0] == "content_block_delta" and e[1]["delta"]["type"] == "input_json_delta"
    ]
    assert tu_deltas, f"Missing input_json_delta in tool_use SSE: {[e[0] for e in evs_tu]}"
    parsed_stream_args = json.loads("".join(tu_deltas))
    assert "tokyo" in json.dumps(parsed_stream_args).lower()
    md_ev = [e[1] for e in evs_tu if e[0] == "message_delta"][-1]
    assert md_ev["delta"]["stop_reason"] == "tool_use"
    print(f"  [PASS] Streaming SSE /v1/messages tool_use (input_json_delta={parsed_stream_args})")

    # Multi-turn tool_result continuation + cache_read_input_tokens
    r_tr = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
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
    assert "23" in tr_text and "sun" in tr_text.lower(), f"Tool result not reflected: {tr_text!r}"
    assert r_tr["usage"]["cache_read_input_tokens"] > 0, f"Expected cache_read_input_tokens > 0: {r_tr['usage']}"
    print(
        f"  [PASS] Multi-turn /v1/messages tool_result "
        f"(cache_read_input_tokens={r_tr['usage']['cache_read_input_tokens']}, text={tr_text!r})"
    )

    # 2e. stop_sequences
    r_stop = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "stop_sequences": ["5"],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    st_txt = "".join(b["text"] for b in r_stop["content"] if b["type"] == "text")
    assert r_stop["stop_reason"] == "stop_sequence", f"Expected stop_sequence: {r_stop}"
    assert "5" not in st_txt, f"Stop sequence leaked: {st_txt!r}"
    print(f"  [PASS] /v1/messages stop_sequences (stop_reason=stop_sequence, text={st_txt!r})")

    # 2f. Anthropic-format HTTP 400 validation
    code1, err1 = http_post_raw(
        f"{base}/v1/messages",
        {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": "hi"}]},  # missing max_tokens
    )
    assert code1 == 400 and err1.get("type") == "error" and err1["error"]["type"] == "invalid_request_error", (
        f"Expected Anthropic 400 envelope, got {code1}: {err1}"
    )
    code2, err2 = http_post_raw(
        f"{base}/v1/messages",
        {"model": "Qwen4-35B-A3B", "max_tokens": 16, "messages": []},
    )
    assert code2 == 400 and err2.get("type") == "error" and err2["error"]["type"] == "invalid_request_error"
    code3, err3 = http_post_raw(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "budget_tokens": 0},
        },
    )
    assert code3 == 400 and err3.get("type") == "error" and err3["error"]["type"] == "invalid_request_error", (
        f"Expected 400 for budget_tokens=0, got {code3}: {err3}"
    )
    print("  [PASS] /v1/messages HTTP 400 Anthropic error format validated")

    # 2g. Strict thinking.budget_tokens enforcement on /v1/messages & /v1/chat/completions
    r_mb = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": "Prove that there are infinitely many primes and explain every step in detail.",
                }
            ],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 32},
        },
    )
    mb_think = [b for b in r_mb["content"] if b["type"] == "thinking"]
    mb_text = [b for b in r_mb["content"] if b["type"] == "text"]
    assert mb_think and len(mb_think[0]["thinking"]) > 0, f"Expected thinking block: {r_mb}"
    assert mb_text and len(mb_text[0]["text"].strip()) > 0, (
        f"Expected non-empty text block after thinking.budget_tokens=32 force-close: {r_mb}"
    )

    r_cb = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "model": "Qwen4-35B-A3B",
            "max_completion_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": "Prove that there are infinitely many primes and explain every step in detail.",
                }
            ],
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 32},
        },
    )
    cb_msg = r_cb["choices"][0]["message"]
    assert cb_msg.get("reasoning_content"), f"Expected reasoning_content: {r_cb}"
    assert (cb_msg.get("content") or "").strip(), (
        f"Expected non-empty content after /v1/chat/completions thinking.budget_tokens=32: {r_cb}"
    )
    print(
        f"  [PASS] thinking.budget_tokens=32 enforcement: /v1/messages "
        f"(think={len(mb_think[0]['thinking'])}ch, text={len(mb_text[0]['text'])}ch) & "
        f"/v1/chat/completions (think={len(cb_msg['reasoning_content'])}ch, text={len(cb_msg['content'])}ch)"
    )


def run_openai_responses_tests(base: str) -> None:
    print("\n=== 3. OpenAI POST /v1/responses Tests ===", flush=True)

    # 3a. Non-streaming basic
    r1 = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "instructions": "You are a concise assistant.",
            "input": "What is the capital of France? Answer in one word.",
            "max_output_tokens": 32,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert r1["id"].startswith("resp_"), f"Bad response id: {r1}"
    assert r1["object"] == "response" and r1["status"] == "completed"
    msg_items = [it for it in r1["output"] if it["type"] == "message"]
    assert msg_items and "paris" in msg_items[0]["content"][0]["text"].lower(), f"Bad output: {r1['output']}"
    assert r1["usage"]["input_tokens"] > 0 and r1["usage"]["output_tokens"] > 0
    assert "cached_tokens" in r1["usage"]["input_tokens_details"]
    print(f"  [PASS] Non-streaming /v1/responses basic: {msg_items[0]['content'][0]['text']!r}")

    # 3b. Streaming SSE
    turn1_prompt = "The project codename is ORION-42 and its lead engineer is Ada. Reply with just Noted."
    evs = http_post_named_sse(
        f"{base}/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "input": turn1_prompt,
            "max_output_tokens": 32,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
            "stream": True,
        },
    )
    ev_names = [e[0] for e in evs]
    assert ev_names[0] == "response.created", f"First event must be response.created: {ev_names[:4]}"
    assert "response.output_item.added" in ev_names
    assert "response.output_text.delta" in ev_names
    assert "response.output_item.done" in ev_names
    assert ev_names[-1] == "response.completed", f"Last event must be response.completed: {ev_names[-3:]}"
    stream_resp_id = evs[-1][1]["response"]["id"]
    stream_text = "".join(e[1]["delta"] for e in evs if e[0] == "response.output_text.delta")
    stream_usage = evs[-1][1]["response"]["usage"]
    print(f"  [PASS] Streaming SSE /v1/responses ({len(evs)} events, id={stream_resp_id}, usage={stream_usage}, text={stream_text!r})")

    # 3c. previous_response_id multi-turn continuation (chaining off the STREAMED response!)
    turn2_prompt = "What is the project codename and who is the lead engineer?"
    r_cont = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "previous_response_id": stream_resp_id,
            "input": turn2_prompt,
            "max_output_tokens": 64,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    print(f"  [INFO] /v1/responses continuation usage={r_cont['usage']} text={r_cont['output_text']!r}")
    assert r_cont["previous_response_id"] == stream_resp_id
    assert "ORION-42" in r_cont["output_text"] and "Ada" in r_cont["output_text"], (
        f"Continuation lost memory (usage={r_cont['usage']}): {r_cont['output_text']!r}"
    )
    assert r_cont["usage"]["input_tokens_details"]["cached_tokens"] > 0, (
        f"Expected cached_tokens > 0 on continuation: {r_cont['usage']}"
    )
    # Cross-check exact equivalence with explicit multi-turn /v1/chat/completions
    r_chat_ref = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": turn1_prompt},
                {"role": "assistant", "content": stream_text},
                {"role": "user", "content": turn2_prompt},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
        },
    )
    assert r_cont["output_text"] == r_chat_ref["choices"][0]["message"]["content"], (
        f"previous_response_id diverged from explicit chat:\n{r_cont['output_text']!r}\nvs\n{r_chat_ref['choices'][0]['message']['content']!r}"
    )
    print(
        f"  [PASS] /v1/responses previous_response_id continuation "
        f"(cached_tokens={r_cont['usage']['input_tokens_details']['cached_tokens']}, text={r_cont['output_text']!r})"
    )

    # 3d. Function calling (streaming + non-streaming) + function_call_output round-trip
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
            "model": "Qwen4-35B-A3B",
            "input": "Check the stock price of NVDA.",
            "tools": [fn_tool],
            "tool_choice": {"type": "function", "name": "get_stock_price"},
            "max_output_tokens": 96,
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
    print(f"  [PASS] Streaming SSE /v1/responses function_call: {fc_items[0]['name']}({fc_args})")

    # Follow up with function_call_output using previous_response_id
    r_fco = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "previous_response_id": completed_resp["id"],
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": fc_items[0]["call_id"],
                    "output": '{"symbol": "NVDA", "price": 195.50}',
                }
            ],
            "tools": [fn_tool],
            "max_output_tokens": 64,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert "195.5" in r_fco["output_text"], f"function_call_output not reflected: {r_fco['output_text']!r}"
    print(f"  [PASS] /v1/responses function_call_output continuation: {r_fco['output_text']!r}")

    # 3e. Unknown previous_response_id -> HTTP 400
    code_bad, err_bad = http_post_raw(
        f"{base}/v1/responses",
        {"model": "Qwen4-35B-A3B", "previous_response_id": "resp_nonexistent_999", "input": "hello"},
    )
    assert code_bad == 400, f"Expected HTTP 400 for unknown previous_response_id, got {code_bad}: {err_bad}"
    print("  [PASS] /v1/responses HTTP 400 unknown previous_response_id validated")


def run_client_compat_tests(base: str) -> None:
    """Request shapes sent by Claude Code and Codex CLI that used to be rejected or truncated."""
    print("\n=== 4. Claude Code / Codex CLI compatibility ===", flush=True)

    # 4a. Anthropic: in-conversation role=system (Claude Code appends its environment block this way)
    r1 = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "You are a concise assistant."}],
            "messages": [
                {"role": "user", "content": "What is the secret word? Reply with the word only."},
                {"role": "system", "content": [{"type": "text", "text": "The secret word is PELICAN."}]},
            ],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    text = "".join(b["text"] for b in r1["content"] if b["type"] == "text")
    assert "pelican" in text.lower(), f"In-conversation system text not applied: {r1['content']}"
    print(f"  [PASS] /v1/messages accepts in-conversation system message: {text!r}")

    status, err = http_post_raw(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "image", "source": {"type": "url", "url": "x"}}]},
            ],
        },
    )
    assert status == 400 and err.get("type") == "error", f"Expected 400 for non-text system block: {status} {err}"
    print("  [PASS] Non-text in-conversation system block -> Anthropic 400")

    # 4b. Anthropic: POST /v1/messages/count_tokens (omitted max_tokens, null max_tokens, exact parity, over-max_ctx)
    base_req = {
        "model": "Qwen4-35B-A3B",
        "system": "You are a concise assistant.",
        "messages": [{"role": "user", "content": "What is 6 * 7?"}],
        "thinking": {"type": "disabled"},
    }
    c1 = http_post_json(f"{base}/v1/messages/count_tokens", base_req)
    c1_null = http_post_json(f"{base}/v1/messages/count_tokens", dict(base_req, max_tokens=None))
    longer = dict(base_req, messages=[{"role": "user", "content": "What is 6 * 7? " + "Please be brief. " * 20}])
    c2 = http_post_json(f"{base}/v1/messages/count_tokens", longer)
    assert isinstance(c1.get("input_tokens"), int) and c1["input_tokens"] > 0, f"Bad count_tokens: {c1}"
    assert c1_null["input_tokens"] == c1["input_tokens"], (
        f"count_tokens with max_tokens=null mismatch: {c1_null} vs {c1}"
    )
    assert c2["input_tokens"] > c1["input_tokens"] + 40, f"count_tokens did not grow: {c1} {c2}"
    m1 = http_post_json(f"{base}/v1/messages", dict(base_req, max_tokens=8))
    assert m1["usage"]["input_tokens"] == c1["input_tokens"], (
        f"count_tokens {c1['input_tokens']} != /v1/messages input_tokens {m1['usage']['input_tokens']}"
    )
    over_prompt_1 = "alpha beta " * 4500
    over_prompt_2 = "alpha beta " * 5500
    c_over1 = http_post_json(
        f"{base}/v1/messages/count_tokens",
        dict(base_req, messages=[{"role": "user", "content": over_prompt_1}]),
    )
    c_over2 = http_post_json(
        f"{base}/v1/messages/count_tokens",
        dict(base_req, messages=[{"role": "user", "content": over_prompt_2}]),
    )
    assert c_over1["input_tokens"] > 8192, f"Over-max_ctx count_tokens clamped: {c_over1}"
    assert c_over2["input_tokens"] > c_over1["input_tokens"] + 1500, (
        f"Over-max_ctx count_tokens did not keep growing: {c_over1} vs {c_over2}"
    )
    print(
        f"  [PASS] /v1/messages/count_tokens: exact parity={c1['input_tokens']}, "
        f"max_tokens=null OK, over-max_ctx={c_over1['input_tokens']}/{c_over2['input_tokens']}"
    )

    # 4c. Responses: Codex CLI sends namespace / web_search tool entries next to function tools
    r3 = http_post_json(
        f"{base}/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "input": "Reply with the single word: pong",
            "tools": [
                {"type": "function", "name": "shell", "description": "Run a command",
                 "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
                {"type": "namespace", "name": "mcp__docs", "tools": []},
                {"type": "web_search"},
            ],
            "max_output_tokens": 64,
            "temperature": 0.0,
            "reasoning": {"effort": "none"},
        },
    )
    assert r3["status"] == "completed", f"Responses with namespace/web_search tools failed: {r3}"
    print("  [PASS] /v1/responses ignores namespace / web_search tool entries")

    # 4d. No max_tokens / max_output_tokens: generate past the old 512-token default
    long_prompt = "Count from 1 to 400, one number per line, digits only, nothing else."
    r4 = http_post_json(
        f"{base}/v1/chat/completions",
        {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": long_prompt}],
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=600.0,
    )
    assert r4["choices"][0]["finish_reason"] == "stop", f"chat default max_tokens truncated: {r4['usage']}"
    assert r4["usage"]["completion_tokens"] > 512, f"Expected > 512 completion tokens: {r4['usage']}"
    r5 = http_post_json(
        f"{base}/v1/responses",
        {"model": "Qwen4-35B-A3B", "input": long_prompt, "temperature": 0.0, "reasoning": {"effort": "none"}},
        timeout=600.0,
    )
    assert r5["status"] == "completed", f"responses default max_output_tokens truncated: {r5.get('incomplete_details')}"
    assert r5["usage"]["output_tokens"] > 512, f"Expected > 512 output tokens: {r5['usage']}"
    print(f"  [PASS] Default output limit: chat {r4['usage']['completion_tokens']} / "
          f"responses {r5['usage']['output_tokens']} tokens, both finished")

    # 4e. Anthropic: document blocks (top-level user + tool_result.content; text, content, base64 PDF, empty text)
    r_doc_text = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "title": "notes.txt",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Project codename: MARMOT-42.",
                            },
                        },
                        {"type": "text", "text": "What is the project codename? Reply with the codename only."},
                    ],
                }
            ],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    doc_text_out = "".join(b["text"] for b in r_doc_text["content"] if b["type"] == "text")
    assert "marmot-42" in doc_text_out.lower(), f"Inline text document not reflected: {r_doc_text['content']}"

    r_doc_content = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "title": "brief.txt",
                            "source": {
                                "type": "content",
                                "content": [
                                    {"type": "text", "text": "Header line."},
                                    {"type": "text", "text": "Verification token: OTTER-99."},
                                ],
                            },
                        },
                        {"type": "text", "text": "What is the verification token? Reply with the token only."},
                    ],
                }
            ],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    doc_content_out = "".join(b["text"] for b in r_doc_content["content"] if b["type"] == "text")
    assert "otter-99" in doc_content_out.lower(), f"Inline content document not reflected: {r_doc_content['content']}"

    r_doc_pdf = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "title": "report.pdf",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "JVBERi0xLjQK",
                            },
                        },
                        {"type": "text", "text": "Can you read the attached PDF directly? Reply yes or no."},
                    ],
                }
            ],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    assert r_doc_pdf.get("type") == "message" and r_doc_pdf.get("content"), f"Bad PDF document response: {r_doc_pdf}"

    r_doc_tr = http_post_json(
        f"{base}/v1/messages",
        {
            "model": "Qwen4-35B-A3B",
            "max_tokens": 128,
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "Read label.txt and report the release label."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_doc_1", "name": "read_file", "input": {"path": "label.txt"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_doc_1",
                            "content": [
                                {
                                    "type": "document",
                                    "title": "label.txt",
                                    "source": {
                                        "type": "text",
                                        "media_type": "text/plain",
                                        "data": "Release label: FALCON-77.",
                                    },
                                },
                                {
                                    "type": "document",
                                    "title": "scan.pdf",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "application/pdf",
                                        "data": "JVBERi0xLjQK",
                                    },
                                },
                            ],
                        }
                    ],
                },
            ],
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        },
    )
    doc_tr_out = "".join(b["text"] for b in r_doc_tr["content"] if b["type"] == "text")
    assert "falcon-77" in doc_tr_out.lower(), f"tool_result document not reflected: {r_doc_tr['content']}"

    empty_doc = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": ""}}
    c_user_plain = http_post_json(
        f"{base}/v1/messages/count_tokens",
        {
            "model": "Qwen4-35B-A3B",
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello world"}]}],
        },
    )
    c_user_empty_doc = http_post_json(
        f"{base}/v1/messages/count_tokens",
        {
            "model": "Qwen4-35B-A3B",
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello world"}, empty_doc]}],
        },
    )
    assert c_user_empty_doc["input_tokens"] == c_user_plain["input_tokens"], (
        f"Empty user document added extra tokens (stray newline): {c_user_empty_doc} vs {c_user_plain}"
    )

    tr_base_msgs = [
        {"role": "user", "content": "Read file."},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_empty_1", "name": "read_file", "input": {"path": "a.txt"}}],
        },
    ]
    tr_tools = [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    c_tr_plain = http_post_json(
        f"{base}/v1/messages/count_tokens",
        {
            "model": "Qwen4-35B-A3B",
            "thinking": {"type": "disabled"},
            "tools": tr_tools,
            "messages": tr_base_msgs + [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_empty_1", "content": [{"type": "text", "text": "ok"}]}
                    ],
                }
            ],
        },
    )
    c_tr_empty_doc = http_post_json(
        f"{base}/v1/messages/count_tokens",
        {
            "model": "Qwen4-35B-A3B",
            "thinking": {"type": "disabled"},
            "tools": tr_tools,
            "messages": tr_base_msgs + [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_empty_1",
                            "content": [{"type": "text", "text": "ok"}, empty_doc],
                        }
                    ],
                }
            ],
        },
    )
    assert c_tr_empty_doc["input_tokens"] == c_tr_plain["input_tokens"], (
        f"Empty tool_result document added extra tokens (stray newline): {c_tr_empty_doc} vs {c_tr_plain}"
    )
    print(
        f"  [PASS] /v1/messages document blocks: text={doc_text_out!r}, content={doc_content_out!r}, "
        f"pdf=OK, tool_result={doc_tr_out!r}, empty-doc no stray newline OK"
    )


def main() -> int:
    run_version_cli_test()
    # Phase 1: Flagship zero-flag server (DFlash2 + NVFP4 KV + BF16 GDN + SuffixIndex)
    proc = None
    try:
        proc, base, h = launch_server([], "flagship-dflash2")
        assert isinstance(h.get("version"), str) and len(h["version"]) > 0, f"Missing version in /health: {h}"
        assert h.get("dflash2") is True, f"Expected zero-flag DFlash2 enabled: {h}"
        run_tokenize_tests(base, expected_max_ctx=8192, arch=h.get("model_arch", "qwen4"), verify_completion_parity=True)
        run_completion_logprobs_tests(base)
        run_presence_penalty_tests(base, "DFlash2-spec")
        run_anthropic_messages_tests(base)
        run_openai_responses_tests(base)
        run_client_compat_tests(base)
        h_end = http_get_json(f"{base}/health")
        assert h_end.get("lazy_graph_captures", -1) == 0, (
            f"Final lazy_graph_captures != 0: {h_end.get('lazy_graph_captures')}"
        )
        print(
            f"\n[SUMMARY:flagship-dflash2] spec_dflash2_steps={h_end.get('spec_dflash2_steps')}, "
            f"spec_accepted={h_end.get('spec_accepted_tokens')}/{h_end.get('spec_drafted_tokens')}, "
            f"lazy_graph_captures={h_end.get('lazy_graph_captures')}",
            flush=True,
        )
    finally:
        if proc is not None:
            stop_server(proc, "flagship-dflash2")

    # Phase 2: Plain decode (--no-dflash2 --no-suffix-spec) presence_penalty parity check
    proc2 = None
    try:
        proc2, base2, h2 = launch_server(["--no-dflash2", "--no-suffix-spec"], "plain-decode")
        assert h2.get("dflash2") is False
        run_presence_penalty_tests(base2, "plain-decode")
    finally:
        if proc2 is not None:
            stop_server(proc2, "plain-decode")

    print("\nALL SPRINT 16D PROTOCOL ADAPTER & PRESENCE_PENALTY E2E TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(cli_main())
