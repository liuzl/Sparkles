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
import json
import os
import signal
import socket
import subprocess
import sys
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


def http_post_raw(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        return e.code, json.loads(raw)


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
    print("  [PASS] /v1/messages HTTP 400 Anthropic error format validated")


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

    # 4b. Anthropic: POST /v1/messages/count_tokens (no max_tokens in the body)
    base_req = {
        "model": "Qwen4-35B-A3B",
        "system": "You are a concise assistant.",
        "messages": [{"role": "user", "content": "What is 6 * 7?"}],
    }
    c1 = http_post_json(f"{base}/v1/messages/count_tokens", base_req)
    longer = dict(base_req, messages=[{"role": "user", "content": "What is 6 * 7? " + "Please be brief. " * 20}])
    c2 = http_post_json(f"{base}/v1/messages/count_tokens", longer)
    assert isinstance(c1.get("input_tokens"), int) and c1["input_tokens"] > 0, f"Bad count_tokens: {c1}"
    assert c2["input_tokens"] > c1["input_tokens"] + 40, f"count_tokens did not grow: {c1} {c2}"
    m1 = http_post_json(f"{base}/v1/messages", dict(base_req, max_tokens=8, thinking={"type": "disabled"}))
    assert abs(m1["usage"]["input_tokens"] - c1["input_tokens"]) <= 8, (
        f"count_tokens {c1['input_tokens']} far from /v1/messages input_tokens {m1['usage']['input_tokens']}"
    )
    print(f"  [PASS] /v1/messages/count_tokens: {c1['input_tokens']} (messages usage {m1['usage']['input_tokens']})")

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


def main() -> int:
    # Phase 1: Flagship zero-flag server (DFlash2 + NVFP4 KV + BF16 GDN + SuffixIndex)
    proc = None
    try:
        proc, base, h = launch_server([], "flagship-dflash2")
        assert h.get("dflash2") is True, f"Expected zero-flag DFlash2 enabled: {h}"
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
    sys.exit(main())
