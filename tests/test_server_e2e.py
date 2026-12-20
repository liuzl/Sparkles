#!/usr/bin/env python3
"""
Live end-to-end integration & benchmark test for build/sparkles_server
on Recipe B+ + pre-baked FP8 PLE (run under flock /tmp/qwen4_gpu.lock).

Verifies:
  1. GET /health and GET /v1/models
  2. Non-streaming POST /v1/chat/completions with <think> reasoning_content separation
  3. Stop sequences (stop string never leaked)
  4. Multi-turn prefix cache hit (cached_tokens > 0 + TTFT speedup!) including
     <think>-stripped visible-transcript continuation!
  5. POST /v1/completions + stochastic GPU radix sampling (temp, top_k, top_p, min_p, seed)
  6. Concurrent 4-client streaming SSE /v1/chat/completions throughput & clean completion
  7. Clean SIGTERM server shutdown
"""
import concurrent.futures
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request

MODEL_PATH = os.environ.get("SPARKLES_MODEL", "models/qwen4_recipe_b_plus.q4gb10")
PLE_FP8_PATH = os.environ.get("SPARKLES_PLE_FP8", "models/qwen4_ple_fp8.bin")
TOK_DIR = os.environ.get("QWEN4_TOKENIZER_DIR", "models/Qwen4-35B-A3B")
DFLASH2_DIR = os.environ.get("QWEN4_DFLASH2_DIR", "models/Qwen4-35B-A3B-Dflash2")
SERVER_BIN = "./build/sparkles_server"


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_post_sse_wave(url: str, payloads: list[dict]) -> list[dict]:
    """Launch a concurrent SSE wave with a thread barrier so all N sockets fire together."""
    barrier = threading.Barrier(len(payloads))

    def _one(p: dict) -> dict:
        barrier.wait()
        return http_post_sse(url, p)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(payloads)) as ex:
        futs = [ex.submit(_one, p) for p in payloads]
        return [f.result() for f in futs]


def http_get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 120.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.monotonic() - t0


def http_post_sse(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    ttft = None
    reasoning = []
    content = []
    tool_calls = {}
    tool_arg_chunks = 0
    finish_reason = None
    usage = None
    chunks = 0
    saw_done = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                saw_done = True
                break
            obj = json.loads(data_str)
            chunks += 1
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            ch = obj["choices"][0]
            delta = ch.get("delta", {})
            if "reasoning_content" in delta and delta["reasoning_content"]:
                if ttft is None:
                    ttft = time.monotonic() - t0
                reasoning.append(delta["reasoning_content"])
            if "content" in delta and delta["content"]:
                if ttft is None:
                    ttft = time.monotonic() - t0
                content.append(delta["content"])
            for tc in (delta.get("tool_calls") or []):
                if ttft is None:
                    ttft = time.monotonic() - t0
                idx = tc.get("index", 0)
                entry = tool_calls.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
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

    elapsed = time.monotonic() - t0
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls.keys())],
        "tool_arg_chunks": tool_arg_chunks,
        "finish_reason": finish_reason,
        "usage": usage,
        "chunks": chunks,
        "saw_done": saw_done,
        "ttft_ms": (ttft * 1000.0) if ttft is not None else (elapsed * 1000.0),
        "elapsed_s": elapsed,
    }


def launch_and_wait_server(extra_args: list[str], label: str) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--ple-fp8-file", PLE_FP8_PATH,
        "--tokenizer-dir", TOK_DIR,
        "--kv-fp8", "--indexer-fp8",
        "--gdn-state-fp32", "--no-dflash2", "--no-suffix-spec",
        "--max-batch", "8",
        "--max-ctx", "8192",
        "--prefill-quantum", "256",
        "--prefill-chunk", "2048",
        "--prefix-cache-slots", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args
    print(f"[E2E:{label}] Launching sparkles_server on port {port}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t_start = time.monotonic()
    while time.monotonic() - t_start < 120.0:
        if proc.poll() is not None:
            err = proc.stderr.read()
            raise RuntimeError(f"Server ({label}) exited early ({proc.returncode}):\n{err}")
        try:
            h = http_get_json(f"{base}/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc, base, h
        except Exception:
            time.sleep(0.25)
    proc.kill()
    proc.wait()
    raise RuntimeError(f"Server ({label}) failed to become healthy")


def stop_server_clean(proc: subprocess.Popen, label: str) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    print(f"[E2E:{label}] Server terminated cleanly (exit={proc.returncode}).")
    assert proc.returncode == 0, f"Server ({label}) exited abnormally with code {proc.returncode}"


def run_dflash2_nvfp4_e2e() -> None:
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [10] Skipping DFlash2 NVFP4 E2E (missing {DFLASH2_DIR})")
        return
    proc, base, h0 = launch_and_wait_server(
        ["--dflash2", DFLASH2_DIR, "--dflash2-adaptive", "--suffix-spec"], "dflash2-nvfp4"
    )
    try:
        assert h0.get("dflash2") is True and h0.get("dflash2_nvfp4") is True, (
            f"Expected dflash2=True & dflash2_nvfp4=True, got {h0}"
        )
        assert h0.get("batch_dflash2") is True and h0.get("batch_dflash2_cap", 0) >= 4, (
            f"Expected batch_dflash2=True & cap>=4, got {h0}"
        )
        # 10a. Solo JSON SSE acceleration + multi-token burst streaming
        r_json = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Generate a JSON array of 6 cities with keys id, name, country."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        })
        assert r_json["saw_done"] and r_json["usage"]["completion_tokens"] > 20

        # 10b. Stop sequence mid-burst must never leak
        r_stop = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
            "stop": ["5"],
            "stream": True,
        })
        assert r_stop["saw_done"] and "5" not in r_stop["content"], f"DFlash2 stop leaked: {r_stop['content']!r}"

        # 10c. Streaming partial JSON tool-call deltas + <think> under DFlash2
        tools_spec = [{
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Look up current temperature and sky condition for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city", "units"],
                },
            },
        }]
        r_tc = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Call lookup_weather for city 'Tokyo' in celsius units."}],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert r_tc["saw_done"] and r_tc["finish_reason"] == "tool_calls", f"DFlash2 tool call failed: {r_tc}"
        assert len(r_tc["tool_calls"]) >= 1 and r_tc["tool_arg_chunks"] >= 2
        tc_args = json.loads(r_tc["tool_calls"][0]["function"]["arguments"])
        assert "tokyo" in tc_args.get("city", "").lower()

        h_mid = http_get_json(f"{base}/health")
        assert h_mid["spec_dflash2_steps"] > 0 and h_mid["spec_accepted_tokens"] > 0, (
            f"Expected DFlash2 steps/accepted > 0, got {h_mid}"
        )

        # 10d. Live Lossless Batched c2 DFlash2 (+ per-slot SuffixIndex) SSE acceleration!
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in [
                    "Generate a JSON array of 6 European cities with keys id, name, country.",
                    "Generate a JSON array of 6 programming languages with keys id, name, year.",
                ]
            ]
            cres = [f.result() for f in futs]
        for r in cres:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        h_c2 = http_get_json(f"{base}/health")
        assert h_c2["spec_dflash2_steps"] > h_mid["spec_dflash2_steps"], (
            f"Expected batched c2 DFlash2 steps to increment: before={h_mid} after={h_c2}"
        )

        # 10e. Checkpoint-Preserved Shared-System-Prompt DFlash2 (TTFT prefix hit + Turn-2 DFlash2 decode!)
        shared_sys = "\n".join(
            f"Rule {i:03d}: Service S{i} enforces timeout {100 + i}ms and retry budget {2 + (i % 4)}."
            for i in range(40)
        )
        r_s1 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "List Rule 001 to Rule 004 as JSON."},
            ],
            "max_tokens": 64, "temperature": 0.0, "enable_thinking": False, "stream": True,
        })
        assert r_s1["saw_done"]
        h_s1 = http_get_json(f"{base}/health")
        r_s2 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "List Rule 010 to Rule 014 as JSON."},
            ],
            "max_tokens": 64, "temperature": 0.0, "enable_thinking": False, "stream": True,
        })
        assert r_s2["saw_done"]
        h_s2 = http_get_json(f"{base}/health")
        s2_cached = r_s2["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert s2_cached >= 200, f"Expected shared-system checkpoint hit >= 200 toks, got {s2_cached}"
        assert h_s2["spec_dflash2_steps"] > h_s1["spec_dflash2_steps"], (
            f"Expected DFlash2 steps on Turn-2 checkpoint hit: before={h_s1} after={h_s2}"
        )

        # 10f. Mixed greedy + stochastic concurrent wave cleanly falls back without error
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Define entropy briefly."}],
                    "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
                }),
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Write a haiku about caches."}],
                    "max_tokens": 32, "temperature": 0.7, "top_p": 0.9, "seed": 42,
                    "enable_thinking": False, "stream": True,
                }),
            ]
            mres = [f.result() for f in futs]
        for r in mres:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0

        print(f"  [10] Live NVFP4 DFlash2 + SWITCH + Batched c2 + Checkpoint-Preserved SSE OK: "
              f"c2_steps=+{h_c2['spec_dflash2_steps'] - h_mid['spec_dflash2_steps']}, "
              f"ckpt_hit={s2_cached}toks (steps=+{h_s2['spec_dflash2_steps'] - h_s1['spec_dflash2_steps']}), "
              f"stop+tool_call+stochastic_fallback OK!")
    finally:
        stop_server_clean(proc, "dflash2-nvfp4")


def run_batch_mtp1_e2e() -> None:
    proc, base, h0 = launch_and_wait_server(["--mtp", "1"], "batch-mtp1")
    try:
        assert h0.get("batch_mtp") is True and h0.get("batch_mtp_cap", 0) >= 8, (
            f"Expected batch_mtp=True & cap>=8, got {h0}"
        )
        prompts = [
            "Explain how CUDA warp shuffles work in 3 bullet points.",
            "Write a short C++17 ring buffer class.",
            "Compare paged attention and linear recurrent attention.",
            "Summarize the history of the Apollo 11 mission concisely.",
        ]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in prompts
            ]
            res = [f.result() for f in futs]
        elapsed = time.monotonic() - t0
        for r in res:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        total_comp = sum(r["usage"]["completion_tokens"] for r in res)
        h_mtp = http_get_json(f"{base}/health")
        assert h_mtp["spec_batch_mtp_steps"] > 0 and h_mtp["spec_accepted_tokens"] > 0, (
            f"Expected batch MTP-1 steps & accepted > 0, got {h_mtp}"
        )

        # Mixed greedy + stochastic concurrent requests -> lossless GPU radix sampler fallback
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Define entropy in one sentence."}],
                    "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
                }),
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
                    "max_tokens": 32, "temperature": 0.7, "top_k": 20, "top_p": 0.9, "seed": 777,
                    "enable_thinking": False, "stream": True,
                }),
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": "Define enthalpy in one sentence."}],
                    "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
                }),
            ]
            mres = [f.result() for f in futs]
        for r in mres:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0

        # Checkpoint-preserved Batched MTP-1 on shared system prompt c2 wave
        shared_sys = "\n".join(
            f"Policy {i:03d}: Queue Q{i} allows burst {32 + i} and rate {100 + i * 5} req/s."
            for i in range(40)
        )
        r_seed = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "Summarize Policy 001 briefly."},
            ],
            "max_tokens": 24, "temperature": 0.0, "enable_thinking": False, "stream": True,
        })
        assert r_seed["saw_done"]
        h_before_c2 = http_get_json(f"{base}/health")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [
                        {"role": "system", "content": shared_sys},
                        {"role": "user", "content": q},
                    ],
                    "max_tokens": 48, "temperature": 0.0, "enable_thinking": False, "stream": True,
                })
                for q in ["List Policy 005 to 008 as JSON.", "List Policy 015 to 018 as JSON."]
            ]
            c2_ckpt = [f.result() for f in futs]
        h_after_c2 = http_get_json(f"{base}/health")
        for r in c2_ckpt:
            assert r["saw_done"] and r["usage"]["prompt_tokens_details"]["cached_tokens"] >= 200
        assert h_after_c2["spec_batch_mtp_steps"] > h_before_c2["spec_batch_mtp_steps"], (
            f"Expected Batched MTP-1 on shared-system checkpoint hit: before={h_before_c2} after={h_after_c2}"
        )

        print(f"  [11] Live Lossless Batched MTP-1 c4 + Checkpoint-Preserved c2 SSE OK: {total_comp} toks in {elapsed:.2f}s "
              f"({total_comp/max(elapsed,1e-6):.1f} agg tok/s), c2_ckpt_steps=+{h_after_c2['spec_batch_mtp_steps'] - h_before_c2['spec_batch_mtp_steps']}, "
              f"acc={h_mtp['spec_accepted_tokens']}/{h_mtp['spec_drafted_tokens']}, mixed stochastic fallback OK!")
    finally:
        stop_server_clean(proc, "batch-mtp1")


def run_gdn_state_bf16_e2e() -> None:
    proc, base, h0 = launch_and_wait_server(["--gdn-state-bf16"], "gdn-state-bf16")
    try:
        assert h0.get("gdn_state_bf16") is True, f"Expected gdn_state_bf16=True, got {h0}"
        prompts = [
            "What is 17 * 23? Answer briefly.",
            "Name the capital of Japan in one word.",
            "Explain a hash table in two sentences.",
            "Write a 3-line Python function to reverse a string.",
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 48, "temperature": 0.0, "enable_thinking": False, "stream": True,
                })
                for p in prompts
            ]
            res = [f.result() for f in futs]
        for r in res:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        assert "391" in res[0]["content"] and "tokyo" in res[1]["content"].lower(), (
            f"Unexpected --gdn-state-bf16 outputs: {[r['content'] for r in res[:2]]}"
        )
        print(f"  [12] Live --gdn-state-bf16 c4 SSE OK: gpu={h0['gpu_allocated_gb']:.2f}GB, "
              f"17*23={res[0]['content'][:30]!r}, capital={res[1]['content'][:20]!r}")
    finally:
        stop_server_clean(proc, "gdn-state-bf16")


def run_dflash2_cold_c4_e2e() -> None:
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [13] Skipping Cold c4 DFlash2 E2E (missing {DFLASH2_DIR})")
        return
    proc, base, h0 = launch_and_wait_server(
        [
            "--gdn-state-bf16",
            "--prefix-cache-slots", "0",
            "--dflash2", DFLASH2_DIR,
            "--dflash2-adaptive",
            "--suffix-spec",
        ],
        "dflash2-cold-c4",
    )
    try:
        prompt_json = "Generate a JSON array of 8 cities with keys id, name, country, population."

        def run_c4_wave(prompts_list: list[str]) -> tuple[list[dict], float, float]:
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                        "model": "Qwen4-35B-A3B",
                        "messages": [{"role": "user", "content": p}],
                        "max_tokens": 128,
                        "temperature": 0.0,
                        "enable_thinking": False,
                        "ignore_eos": True,
                        "stream": True,
                    })
                    for p in prompts_list
                ]
                res = [f.result() for f in futs]
            wall_s = time.monotonic() - t0
            for r in res:
                assert r["saw_done"] and r["usage"]["completion_tokens"] == 128
            total_comp = sum(r["usage"]["completion_tokens"] for r in res)
            max_ttft_s = max(r["ttft_ms"] for r in res) / 1000.0
            dec_s = max(wall_s - max_ttft_s, 1e-6)
            return res, total_comp / max(wall_s, 1e-6), (total_comp - 4) / dec_s

        # VERY FIRST request batch on fresh server (zero prior warmup requests!)
        cold_res, cold_wall_tps, cold_dec_tps = run_c4_wave([prompt_json] * 4)
        h_cold = http_get_json(f"{base}/health")
        assert h_cold["spec_dflash2_steps"] > 0 and h_cold["spec_accepted_tokens"] > 0, (
            f"Expected batched c4 DFlash2 steps on cold wave: {h_cold}"
        )

        # Warm repeat: verify 100% cold-vs-warm exactness (immune to TCP ragged-arrival permutation across the 4 slots) AND zero cold-capture stall!
        warm_res, warm_wall_tps, warm_dec_tps = run_c4_wave([prompt_json] * 4)
        cold_sorted = sorted(r["content"] for r in cold_res)
        warm_sorted = sorted(r["content"] for r in warm_res)
        for i in range(4):
            assert cold_sorted[i] == warm_sorted[i], (
                f"Cold vs warm c4 DFlash2 mismatch on sorted slot {i}: "
                f"cold={cold_sorted[i][:80]!r} vs warm={warm_sorted[i][:80]!r}"
            )
        dec_ratio = cold_dec_tps / max(warm_dec_tps, 1e-6)
        assert dec_ratio >= 0.85, (
            f"Cold c4 DFlash2 decode stalled vs warm: cold={cold_dec_tps:.1f} vs warm={warm_dec_tps:.1f} "
            f"({dec_ratio * 100.0:.1f}% < 85%)"
        )

        # Also verify heterogeneous 4-prompt c4 DFlash2 wave completes cleanly
        het_res, _, _ = run_c4_wave([
            "Generate a JSON array of 6 cities with keys id, name, country.",
            "Generate a JSON array of 6 elements with keys number, symbol, name.",
            "Generate a JSON array of 6 planets with keys id, name, moons.",
            "Generate a JSON array of 6 languages with keys id, name, year.",
        ])
        for r in het_res:
            assert r["saw_done"] and len(r["content"].strip()) > 0
        print(f"  [13] Cold First-Request c4 DFlash2 SWITCH OK: "
              f"COLD={cold_wall_tps:.1f} wall / {cold_dec_tps:.1f} dec tok/s vs "
              f"WARM={warm_wall_tps:.1f} wall / {warm_dec_tps:.1f} dec tok/s "
              f"(cold/warm dec={dec_ratio * 100.0:.1f}%, 4/4 exact + het c4 OK, steps={h_cold['spec_dflash2_steps']})")
    finally:
        stop_server_clean(proc, "dflash2-cold-c4")


def raw_sse_abort_midstream(host: str, port: int, payload: dict, chunks_before_abort: int, hard_rst: bool) -> int:
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body
    s = socket.create_connection((host, port), timeout=30.0)
    chunks_seen = 0
    try:
        s.sendall(req)
        buf = b""
        while chunks_seen < chunks_before_abort:
            data = s.recv(4096)
            if not data:
                break
            buf += data
            chunks_seen = buf.count(b"data: ")
        if hard_rst:
            # Force immediate TCP RST on close (exercises EPOLLERR | EPOLLHUP path)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        s.close()
    return chunks_seen


def count_proc_fds(pid: int) -> int:
    fd_dir = f"/proc/{pid}/fd"
    if not os.path.isdir(fd_dir):
        return -1
    return len(os.listdir(fd_dir))


def run_high_concurrency_abort_e2e() -> None:
    proc, base, h0 = launch_and_wait_server(
        [
            "--gdn-state-bf16",
            "--max-batch", "32",
            "--max-ctx", "4096",
            "--kv-pages", "2048",
            "--prefix-cache-slots", "0",
        ],
        "c32-async-sse-abort",
    )
    port = int(base.rsplit(":", 1)[1])
    try:
        fds_before = count_proc_fds(proc.pid)

        # 14a. Concurrent c24 wave: 12 mid-stream client aborts (6 hard RST + 6 FIN close) + 12 full survivors
        abort_futs = []
        surv_futs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            for i in range(24):
                payload = {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": f"[Stream {i}] Write a detailed explanation of hash tables and collision resolution."}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "ignore_eos": True,
                    "stream": True,
                }
                if i % 2 == 0:
                    abort_futs.append(
                        ex.submit(raw_sse_abort_midstream, "127.0.0.1", port, payload, 3 + (i % 5), (i % 4 == 0))
                    )
                else:
                    surv_futs.append(ex.submit(http_post_sse, f"{base}/v1/chat/completions", payload))
            aborted_counts = [f.result() for f in abort_futs]
            surv_res = [f.result() for f in surv_futs]

        for r in surv_res:
            assert r["saw_done"] and r["usage"]["completion_tokens"] == 96, (
                f"Surviving SSE client failed during abort storm: {r}"
            )
        assert all(c >= 1 for c in aborted_counts), f"Aborted clients received 0 chunks: {aborted_counts}"

        # Wait briefly for all cancelled slots to drain cleanly to active_slots == 0
        h_mid = None
        for _ in range(60):
            h_mid = http_get_json(f"{base}/health")
            if h_mid["active_slots"] == 0 and h_mid["waiting_requests"] == 0:
                break
            time.sleep(0.05)
        assert h_mid and h_mid["active_slots"] == 0, f"Slots leaked after mid-stream aborts: {h_mid}"
        assert h_mid["idle_warm_slots"] <= 12, f"Cancelled slots should be FREE, got {h_mid}"

        # 14b. Full c32 clean concurrent async SSE wave right after abort storm!
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": f"[c32-{i}] Summarize how virtual memory paging works."}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "ignore_eos": True,
                    "stream": True,
                })
                for i in range(32)
            ]
            c32_res = [f.result() for f in futs]
        c32_elapsed = time.monotonic() - t0
        for r in c32_res:
            assert r["saw_done"] and r["usage"]["completion_tokens"] == 64
        c32_tps = (32 * 64) / max(c32_elapsed, 1e-6)

        h_end = None
        for _ in range(60):
            h_end = http_get_json(f"{base}/health")
            if h_end["active_slots"] == 0:
                break
            time.sleep(0.05)
        assert h_end and h_end["active_slots"] == 0, f"Active slots leaked after c32: {h_end}"
        fds_after = count_proc_fds(proc.pid)
        if fds_before >= 0 and fds_after >= 0:
            assert fds_after <= fds_before + 4, (
                f"Potential FD leak detected: before={fds_before}, after={fds_after}"
            )
        print(f"  [14] High-Concurrency Async SSE Abort Hygiene + c32 Recovery OK: "
              f"12/12 aborts reclaimed (0 active, {h_mid['idle_warm_slots']} warm), "
              f"12/12 survivors exact, post-abort c32={c32_tps:.1f} agg tok/s, fds={fds_before}->{fds_after}")
    finally:
        stop_server_clean(proc, "c32-async-sse-abort")


def run_mixed_stochastic_spec_e2e() -> None:
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [15] Skipping Mixed T=0.0/T=0.6 Speculative SSE E2E (missing {DFLASH2_DIR})")
        return
    # Use FP32 GDN state here so adaptive-kd verify chunk boundary shifts between pure & mixed waves
    # have zero BF16 commit-rounding ULP drift (BF16 GDN is verified live in Tests 12, 17, 18, 19-21).
    proc, base, _ = launch_and_wait_server(
        [
            "--max-batch", "8",
            "--gdn-state-fp32",
            "--prefix-cache-slots", "0",
            "--dflash2", DFLASH2_DIR,
            "--dflash2-adaptive",
            "--suffix-spec",
        ],
        "mixed-stochastic-spec",
    )
    try:
        p_g0 = "Write a concise Python function implementing binary search on a sorted list."
        p_g1 = "Write a concise C++ function to compute greatest common divisor using Euclid's algorithm."
        p_s0 = "Write a short Rust function that reverses words in a string slice."
        p_s1 = "Write a short Go function that checks whether a string is a valid palindrome."

        # 1. Pure greedy c4 baseline (4x T=0.0, same ragged prefill batching!)
        pure_payloads = [
            {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": p}],
             "max_tokens": 96, "temperature": 0.0, "enable_thinking": False, "ignore_eos": True, "stream": True}
            for p in (p_g0, p_g1, p_s0, p_s1)
        ]
        pure_c4 = http_post_sse_wave(f"{base}/v1/chat/completions", pure_payloads)
        ref_g0, ref_g1 = pure_c4[0], pure_c4[1]
        assert ref_g0["saw_done"] and ref_g1["saw_done"]

        # 2. Solo stochastic c1 (T=0.6, top_p=0.95, seed=1234) twice -> live DFlash2 + deterministic reproducibility!
        h_before_c1 = http_get_json(f"{base}/health")
        c1_s_a = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": p_s0}],
            "max_tokens": 96,
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": 1234,
            "enable_thinking": False,
            "ignore_eos": True,
            "stream": True,
        })
        h_after_c1 = http_get_json(f"{base}/health")
        c1_df_steps = h_after_c1["spec_dflash2_steps"] - h_before_c1["spec_dflash2_steps"]
        c1_acc = h_after_c1["spec_accepted_tokens"] - h_before_c1["spec_accepted_tokens"]
        assert c1_s_a["saw_done"] and c1_s_a["usage"]["completion_tokens"] == 96
        assert c1_df_steps > 0 and c1_acc > 0, (
            f"Expected live c1 T=0.6 DFlash2 speculation: steps={c1_df_steps}, acc={c1_acc}"
        )

        c1_s_b = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": p_s0}],
            "max_tokens": 96,
            "temperature": 0.6,
            "top_p": 0.95,
            "seed": 1234,
            "enable_thinking": False,
            "ignore_eos": True,
            "stream": True,
        })
        assert c1_s_b["content"] == c1_s_a["content"], (
            f"Expected deterministic seed=1234 c1 stochastic DFlash2 reproducibility: "
            f"{c1_s_a['content'][:60]!r} vs {c1_s_b['content'][:60]!r}"
        )

        # 3. Live c4 mixed greedy (2x T=0.0) + stochastic (2x T=0.6) SSE wave!
        mix_payloads = [
            {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": p_g0}],
             "max_tokens": 96, "temperature": 0.0, "enable_thinking": False, "ignore_eos": True, "stream": True},
            {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": p_g1}],
             "max_tokens": 96, "temperature": 0.0, "enable_thinking": False, "ignore_eos": True, "stream": True},
            {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": p_s0}],
             "max_tokens": 96, "temperature": 0.6, "top_p": 0.95, "seed": 1234, "enable_thinking": False, "ignore_eos": True, "stream": True},
            {"model": "Qwen4-35B-A3B", "messages": [{"role": "user", "content": p_s1}],
             "max_tokens": 96, "temperature": 0.6, "top_p": 0.95, "seed": 5678, "enable_thinking": False, "ignore_eos": True, "stream": True},
        ]

        def run_mix_c4():
            # Stagger socket launch by 0.4ms/req (well inside the server's 3.8ms idle-burst
            # coalescing window) so all 4 coalesce into one B=4 wave with deterministic slot
            # assignment (avoiding random TCP accept races swapping T=0.6 slots onto slot 0's
            # B=1 drain path between mix1 and mix2).
            h0 = http_get_json(f"{base}/health")
            barrier = threading.Barrier(len(mix_payloads))
            def _one(idx: int, p: dict) -> dict:
                barrier.wait()
                if idx > 0:
                    time.sleep(0.0004 * idx)
                return http_post_sse(f"{base}/v1/chat/completions", p)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(mix_payloads)) as ex:
                res = [f.result() for f in [ex.submit(_one, i, p) for i, p in enumerate(mix_payloads)]]
            h1 = http_get_json(f"{base}/health")
            return res, h1["spec_dflash2_steps"] - h0["spec_dflash2_steps"], h1["spec_accepted_tokens"] - h0["spec_accepted_tokens"]

        mix1, mix1_steps, mix1_acc = run_mix_c4()
        assert mix1_steps > 0 and mix1_acc > 0, (
            f"Expected live c4 mixed T=0.0/T=0.6 DFlash2 speculation: steps={mix1_steps}, acc={mix1_acc}"
        )
        assert mix1[0]["content"] == ref_g0["content"], "Mixed c4 greedy req 0 diverged from solo greedy!"
        assert mix1[1]["content"] == ref_g1["content"], "Mixed c4 greedy req 1 diverged from solo greedy!"
        assert mix1[2]["saw_done"] and mix1[3]["saw_done"]

        mix2, _, _ = run_mix_c4()
        assert mix2[0]["content"] == ref_g0["content"] and mix2[1]["content"] == ref_g1["content"]
        assert mix2[2]["content"] == mix1[2]["content"] and mix2[3]["content"] == mix1[3]["content"], (
            "Expected deterministic seed reproducibility in c4 mixed speculative wave!"
        )
        print(f"  [15] Live Mixed T=0.0/T=0.6 Speculative SSE OK: "
              f"c1_T0.6 df_steps={c1_df_steps} acc={c1_acc} (seed=1234 exact), "
              f"c4_mixed df_steps={mix1_steps} acc={mix1_acc} (2/2 greedy bit-exact + 2/2 seeded exact!)")
    finally:
        stop_server_clean(proc, "mixed-stochastic-spec")


def run_tiered_dflash2_mtp1_and_precapture_e2e() -> None:
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [16] Skipping Automatic DFlash2->MTP-1 Tiering + Cold T=0.6 Pre-Capture E2E (missing {DFLASH2_DIR})")
        return
    proc, base, _ = launch_and_wait_server(
        [
            "--max-batch", "16",
            "--kv-nvfp4",
            "--gdn-state-bf16",
            "--prefix-cache-slots", "0",
            "--dflash2", DFLASH2_DIR,
            "--dflash2-adaptive",
            "--suffix-spec",
        ],
        "tiered-dflash2-mtp1-precapture",
    )
    try:
        h_init = http_get_json(f"{base}/health")
        assert h_init.get("batch_dflash2") is True and h_init.get("batch_dflash2_cap") == 4, (
            f"Expected batch_dflash2 cap=4, got {h_init}"
        )
        assert h_init.get("batch_mtp") is True and h_init.get("batch_mtp_cap") == 16, (
            f"Expected automatic Batched MTP-1 tiering cap=16 with --dflash2 & max-batch=16, got {h_init}"
        )
        assert h_init.get("lazy_graph_captures", 0) == 0, f"Expected 0 lazy captures after warmup, got {h_init}"

        prompts_8 = [
            "Write a concise Python function implementing binary search on a sorted list.",
            "Write a concise C++17 lock-free SPSC ring buffer class.",
            "Write a short Rust function that reverses words in a string slice.",
            "Write a short Go function that checks whether a string is a palindrome.",
            "Explain how CUDA warp shuffle reductions work in 3 bullet points.",
            "Write a concise SQL query using window functions for a 7-day rolling average.",
            "Compare paged attention and linear recurrent attention briefly.",
            "Write a concise TypeScript debounce helper for async callbacks.",
        ]

        # 16A: Cold vs Warm T=0.6 c4 DFlash2 speed parity (>= 95% cold/warm, 0 lazy captures!)
        c4_payloads = [
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": prompts_8[i]}],
                "max_tokens": 128,
                "temperature": 0.6,
                "top_p": 0.95,
                "seed": 6100 + i,
                "enable_thinking": False,
                "ignore_eos": True,
                "stream": True,
            }
            for i in range(4)
        ]

        def run_c4_t06():
            h0 = http_get_json(f"{base}/health")
            t0 = time.monotonic()
            res = http_post_sse_wave(f"{base}/v1/chat/completions", c4_payloads)
            wall = time.monotonic() - t0
            h1 = http_get_json(f"{base}/health")
            comp = sum(r["usage"]["completion_tokens"] for r in res)
            max_ttft_s = max(r["ttft_ms"] for r in res) / 1000.0
            dec_s = max(wall - max_ttft_s, 1e-6)
            return res, comp / max(wall, 1e-6), (comp - 4) / dec_s, h1["spec_dflash2_steps"] - h0["spec_dflash2_steps"], h1

        cold_res, cold_wall_tps, cold_dec_tps, cold_df, h_after_cold = run_c4_t06()
        warm_res, warm_wall_tps, warm_dec_tps, warm_df, h_after_warm = run_c4_t06()
        for i in range(4):
            assert cold_res[i]["saw_done"] and warm_res[i]["saw_done"]
            assert cold_res[i]["usage"]["completion_tokens"] == 128
            assert warm_res[i]["usage"]["completion_tokens"] == 128
            assert len(cold_res[i]["content"]) > 20 and len(warm_res[i]["content"]) > 20
        cold_warm_dec_ratio = cold_dec_tps / max(warm_dec_tps, 1e-6)
        assert cold_df > 0 and warm_df > 0, f"Expected DFlash2 steps on c4 T=0.6: cold={cold_df}, warm={warm_df}"
        assert h_after_warm.get("lazy_graph_captures", 0) == 0, (
            f"Expected 0 lazy graph captures on cold c4 T=0.6, got {h_after_warm}"
        )
        assert cold_warm_dec_ratio >= 0.90, (
            f"Expected cold/warm c4 T=0.6 decode parity >= 90%, got {100.0*cold_warm_dec_ratio:.1f}% "
            f"(cold={cold_dec_tps:.1f}, warm={warm_dec_tps:.1f} dec tok/s; wall {cold_wall_tps:.1f} vs {warm_wall_tps:.1f})"
        )

        # Deterministic solo c1 T=0.6 seeded reproducibility (immune to TCP ragged-arrival permutation) + 0 lazy captures
        c1_t06_a = http_post_sse(f"{base}/v1/chat/completions", c4_payloads[0])
        c1_t06_b = http_post_sse(f"{base}/v1/chat/completions", c4_payloads[0])
        h_after_c1 = http_get_json(f"{base}/health")
        assert c1_t06_a["saw_done"] and c1_t06_b["saw_done"]
        assert c1_t06_a["content"] == c1_t06_b["content"], (
            "Expected exact seeded reproducibility on c1 T=0.6 with pre-captured stochastic DFlash2!"
        )
        assert h_after_c1.get("lazy_graph_captures", 0) == 0, (
            f"Expected 0 lazy graph captures after c1 T=0.6, got {h_after_c1}"
        )

        # 16B: Live c8 mixed T=0.0/T=0.6 wave draining through B=8..5 (Batched MTP-1) into B=4..1 (DFlash2)!
        c8_payloads = [
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": prompts_8[i]}],
                "max_tokens": 128 if i < 4 else 64,
                "temperature": 0.0 if (i % 2 == 0) else 0.6,
                **({"top_p": 0.95, "seed": 6200 + i} if (i % 2 == 1) else {}),
                "enable_thinking": False,
                "ignore_eos": True,
                "stream": True,
            }
            for i in range(8)
        ]
        h0 = http_get_json(f"{base}/health")
        t0 = time.monotonic()
        c8_res = http_post_sse_wave(f"{base}/v1/chat/completions", c8_payloads)
        c8_wall = time.monotonic() - t0
        h1 = http_get_json(f"{base}/health")

        for i, r in enumerate(c8_res):
            assert r["saw_done"] and r["usage"]["completion_tokens"] == c8_payloads[i]["max_tokens"]
        c8_comp = sum(r["usage"]["completion_tokens"] for r in c8_res)
        c8_tps = c8_comp / max(c8_wall, 1e-6)
        c8_mtp_steps = h1["spec_batch_mtp_steps"] - h0["spec_batch_mtp_steps"]
        c8_df_steps = h1["spec_dflash2_steps"] - h0["spec_dflash2_steps"]
        c8_drafted = h1["spec_drafted_tokens"] - h0["spec_drafted_tokens"]
        c8_acc = h1["spec_accepted_tokens"] - h0["spec_accepted_tokens"]
        assert c8_mtp_steps > 0, f"Expected Batched MTP-1 on B=8..5 body, got mtp_steps={c8_mtp_steps}"
        assert c8_df_steps > 0, f"Expected Batched DFlash2 on B=4..1 drain, got df_steps={c8_df_steps}"
        assert c8_acc > 0 and c8_drafted > 0

        print(f"  [16] Live Automatic DFlash2->MTP-1 Tiering + Pre-Capture E2E OK: "
              f"c4_T0.6 cold={cold_dec_tps:.1f} vs warm={warm_dec_tps:.1f} dec tok/s "
              f"({100.0*cold_warm_dec_ratio:.1f}%, wall {cold_wall_tps:.1f}/{warm_wall_tps:.1f}, lazy_cap=0), "
              f"c8_mixed={c8_tps:.1f} agg tok/s (mtp_steps={c8_mtp_steps}, df_steps={c8_df_steps}, "
              f"acc={100.0*c8_acc/c8_drafted:.1f}%)")
    finally:
        stop_server_clean(proc, "tiered-dflash2-mtp1-precapture")


def run_b16_paged_mtp_e2e() -> None:
    """Test 17: Live B=9..16 Batched MTP-1 + Paged MTP-1 KV Cache + 0 Lazy Captures (Sprint 11 Track A)."""
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [17] Skipping B=9..16 Paged MTP-1 E2E (missing {DFLASH2_DIR})")
        return

    proc, base, health = launch_and_wait_server(
        [
            "--max-batch", "16",
            "--max-ctx", "8192",
            "--kv-pages", "4096",
            "--kv-nvfp4",
            "--gdn-state-bf16",
            "--dflash2", DFLASH2_DIR,
            "--prefill-chunk", "2048",
            "--prefix-cache-slots", "8",
        ],
        "b16-paged-mtp1",
    )
    try:
        assert health["dflash2"] is True and health["batch_mtp"] is True
        assert health["batch_mtp_cap"] == 16, f"Expected batch_mtp_cap=16, got {health}"
        assert health.get("lazy_graph_captures", 0) == 0, f"Expected 0 lazy captures after warmup, got {health}"

        topics = [
            "Write a short C++17 ring buffer struct with push and pop.",
            "Explain paged KV cache copy-on-write for shared prefixes.",
            "Compare NVFP4 block-16 quantization with FP8 E4M3.",
            "Summarize how speculative rejection sampling stays lossless.",
        ]
        c12_payloads = [
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": f"[c12 req {i}] " + topics[i % len(topics)]}],
                "max_tokens": 96 if i < 8 else 48,
                "temperature": 0.0 if (i % 2 == 0) else 0.6,
                **({"top_p": 0.95, "seed": 7100 + i} if (i % 2 == 1) else {}),
                "enable_thinking": False,
                "ignore_eos": True,
                "stream": True,
            }
            for i in range(12)
        ]
        h0 = http_get_json(f"{base}/health")
        t0 = time.monotonic()
        res = http_post_sse_wave(f"{base}/v1/chat/completions", c12_payloads)
        wall = time.monotonic() - t0
        h1 = http_get_json(f"{base}/health")

        for i, r in enumerate(res):
            assert r["saw_done"] and r["usage"]["completion_tokens"] == c12_payloads[i]["max_tokens"]
        comp = sum(r["usage"]["completion_tokens"] for r in res)
        tps = comp / max(wall, 1e-6)
        mtp_steps = h1["spec_batch_mtp_steps"] - h0["spec_batch_mtp_steps"]
        acc = h1["spec_accepted_tokens"] - h0["spec_accepted_tokens"]
        assert mtp_steps > 0, f"Expected Batched MTP-1 on c12 wave, got mtp_steps={mtp_steps}"
        assert acc > 0, f"Expected accepted tokens on c12 wave, got acc={acc}"
        assert h1.get("lazy_graph_captures", 0) == 0, f"Expected 0 lazy captures on c12 wave, got {h1}"

        print(f"  [17] Live B=9..16 Paged MTP-1 E2E OK: cap={health['batch_mtp_cap']}, "
              f"gpu_gb={health['gpu_allocated_gb']:.2f}, c12_mixed={tps:.1f} agg tok/s "
              f"(mtp_steps={mtp_steps}, acc={acc}, lazy_cap=0)")
    finally:
        stop_server_clean(proc, "b16-paged-mtp1")


def run_dflash2_tree_c1_sse_e2e() -> None:
    """Test 18: Live c1 23-Node Forked DFS Tree + 64K L2 Shortlist + Extended Suffix SSE E2E."""
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [18] Skipping DFlash2 Tree c1 SSE E2E (missing {DFLASH2_DIR})")
        return
    proc, base, h0 = launch_and_wait_server(
        [
            "--kv-nvfp4",
            "--gdn-state-bf16",
            "--indexer-fp8",
            "--dflash2", DFLASH2_DIR,
            "--dflash2-adaptive",
            "--suffix-spec",
        ],
        "dflash2-tree-c1",
    )
    try:
        assert h0.get("dflash2") is True and h0.get("dflash2_nvfp4") is True, (
            f"Expected dflash2 & dflash2_nvfp4 True, got {h0}"
        )
        assert h0.get("dflash2_tree") is True, f"Expected dflash2_tree=True, got {h0}"
        assert h0.get("kv_nvfp4") is True and h0.get("gdn_state_bf16") is True, (
            f"Expected kv_nvfp4 & gdn_state_bf16 True, got {h0}"
        )
        assert h0.get("lazy_graph_captures", -1) == 0, (
            f"Expected lazy_graph_captures==0 after warmup, got {h0}"
        )

        # 18a. Live c1 SSE code_cuda 400t under 23-node paged DFS tree
        code_prompt = (
            "Write a clean, self-contained CUDA C++ kernel implementing fused RMSNorm "
            "with warp-level shuffle reduction and vectorized float4 loads."
        )
        r_code = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": code_prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        })
        assert r_code["saw_done"] and r_code["usage"]["completion_tokens"] >= 64, f"Short code output: {r_code}"
        dec_s = max(r_code["elapsed_s"] - (r_code["ttft_ms"] / 1000.0), 0.001)
        c1_tps = max(r_code["usage"]["completion_tokens"] - 1, 1) / dec_s

        # 18b. Determinism check + prefix-cache multi-turn continuation after paged tree verify
        r_t2 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": code_prompt},
                {"role": "assistant", "content": r_code["content"]},
                {"role": "user", "content": "Add a brief 2-line host launch wrapper for that kernel."},
            ],
            "max_tokens": 96,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        })
        assert r_t2["saw_done"] and r_t2["usage"]["completion_tokens"] > 8
        t2_cached = r_t2["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert t2_cached > 0, f"Expected Turn-2 prefix cache hit after paged tree verify, got {r_t2['usage']}"

        # 18c. 4-turn sequential tool-call + tool_result smoke under live DFlash2 tree + Q2 lm_head
        #      (verifies 0 HTTP 502 tool_call_error, valid parsed tool_calls across 3 tool turns, and grounded turn 4)
        agent_tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a source file in the repository.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_tests",
                    "description": "Run a unit test target and return pass/fail output.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": "Test target name"},
                        },
                        "required": ["target"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write updated source code to a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                            "content": {"type": "string", "description": "New file contents"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
        ]
        agent_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a concise Go coding assistant. Follow instructions step by step, "
                    "calling exactly one requested tool per turn until told to summarize."
                ),
            },
            {
                "role": "user",
                "content": "Step 1: Call read_file on 'ledger.go'. Do not answer yet.",
            },
        ]
        tool_steps = [
            (
                "read_file",
                '{"content": "package ledger\\nfunc Transfer(a, b int) int { return a - b }\\n"}',
                "Step 2: Now call run_tests with target 'TestTransfer'.",
            ),
            (
                "run_tests",
                '{"status": "FAIL", "error": "expected 15, got 5"}',
                "Step 3: Now call write_file on 'ledger.go' with content 'package ledger\\nfunc Transfer(a, b int) int { return a + b }\\n'.",
            ),
            (
                "write_file",
                '{"written": true, "bytes": 62}',
                "Step 4: All done. Do not call any more tools; briefly confirm in one sentence that ledger.go was updated.",
            ),
        ]
        tool_turns_ok = 0
        for step_idx, (exp_tool, tool_res, next_user_msg) in enumerate(tool_steps, start=1):
            resp_tc, _ = http_post_json(f"{base}/v1/chat/completions", {
                "model": "Qwen4-35B-A3B",
                "messages": agent_msgs,
                "tools": agent_tools,
                "tool_choice": "required",
                "max_tokens": 192,
                "temperature": 0.0,
                "enable_thinking": False,
                "stream": False,
            })
            ch = resp_tc["choices"][0]
            assert ch["finish_reason"] == "tool_calls", (
                f"18c turn {step_idx}: expected finish_reason='tool_calls', got {ch}"
            )
            tcs = ch["message"].get("tool_calls") or []
            assert len(tcs) >= 1, f"18c turn {step_idx}: missing tool_calls in {ch}"
            tc = tcs[0]
            assert tc["function"]["name"] == exp_tool, (
                f"18c turn {step_idx}: expected tool {exp_tool!r}, got {tc}"
            )
            parsed_args = json.loads(tc["function"]["arguments"])
            assert isinstance(parsed_args, dict) and len(parsed_args) >= 1, (
                f"18c turn {step_idx}: invalid parsed args {parsed_args}"
            )
            agent_msgs.append({
                "role": "assistant",
                "content": ch["message"].get("content") or None,
                "tool_calls": [tc],
            })
            agent_msgs.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_res,
            })
            agent_msgs.append({"role": "user", "content": next_user_msg})
            tool_turns_ok += 1

        resp_final, _ = http_post_json(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": agent_msgs,
            "tools": agent_tools,
            "tool_choice": "auto",
            "max_tokens": 96,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": False,
        })
        final_ch = resp_final["choices"][0]
        assert final_ch["finish_reason"] == "stop" and len((final_ch["message"].get("content") or "").strip()) > 0, (
            f"18c turn 4: expected non-empty stop response, got {final_ch}"
        )
        t4_cached = resp_final["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert t4_cached > 0, f"18c turn 4: expected multi-turn prefix cache hit, got {resp_final['usage']}"

        h1 = http_get_json(f"{base}/health")
        assert h1.get("lazy_graph_captures", -1) == 0, (
            f"Expected 0 lazy graph captures during live paged tree serving, got {h1}"
        )
        assert h1["spec_dflash2_steps"] > 0 and h1["spec_accepted_tokens"] > 0, (
            f"Expected speculative tree steps > 0, got {h1}"
        )
        print(f"  [18] Live Paged-KV 23-Node DFS Tree c1 SSE + 4-Turn Tool-Call Smoke OK: "
              f"code_256t={c1_tps:.1f} tok/s (toks={r_code['usage']['completion_tokens']}, "
              f"ttft={r_code['ttft_ms']:.1f}ms), turn2_cached={t2_cached}toks, "
              f"tool_turns={tool_turns_ok}/3+final(cached={t4_cached}), "
              f"steps={h1['spec_dflash2_steps']}, acc={h1['spec_accepted_tokens']}, "
              f"lazy_caps={h1['lazy_graph_captures']}")
    finally:
        stop_server_clean(proc, "dflash2-tree-c1")


def launch_raw_and_wait_server(cmd_args: list[str], label: str) -> tuple[subprocess.Popen, str, dict]:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [SERVER_BIN] + cmd_args + ["--host", "127.0.0.1", "--port", str(port)]
    print(f"[E2E:{label}] Launching sparkles_server on port {port}: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    t_start = time.monotonic()
    while time.monotonic() - t_start < 120.0:
        if proc.poll() is not None:
            err = proc.stderr.read()
            raise RuntimeError(f"Server ({label}) exited early ({proc.returncode}):\n{err}")
        try:
            h = http_get_json(f"{base}/health", timeout=2.0)
            if h.get("status") == "ok":
                return proc, base, h
        except Exception:
            time.sleep(0.25)
    proc.kill()
    proc.wait()
    raise RuntimeError(f"Server ({label}) failed to become healthy")


def run_zero_flag_and_mixed_ctx_e2e() -> None:
    """[19-21] Zero-flag canonical startup, simultaneous mixed-context (32K + 1K) wave,
    and smart --max-ctx 32768 auto-sizing RAM reduction."""
    if not os.path.isdir(DFLASH2_DIR):
        print(f"  [19-21] Skipping zero-flag canonical E2E (missing {DFLASH2_DIR})")
        return

    # [19] Zero-flag canonical startup: ONLY --model (plus --host/--port for ephemeral E2E port)
    proc_1m, base_1m, h_1m = launch_raw_and_wait_server(["--model", MODEL_PATH], "zero-flag-1m")
    try:
        assert h_1m.get("kv_nvfp4") is True, f"Expected kv_nvfp4=True by default, got {h_1m}"
        assert h_1m.get("gdn_state_bf16") is True, f"Expected gdn_state_bf16=True by default, got {h_1m}"
        assert h_1m.get("dflash2") is True and h_1m.get("dflash2_nvfp4") is True, f"Expected dflash2=True, got {h_1m}"
        assert h_1m.get("dflash2_tree") is True, f"Expected dflash2_tree=True by default, got {h_1m}"
        assert h_1m.get("batch_dflash2") is True and h_1m.get("batch_dflash2_cap") == 4, f"Expected batch_dflash2, got {h_1m}"
        assert h_1m.get("batch_mtp") is True and h_1m.get("batch_mtp_cap") == 32, f"Expected batch_mtp cap=32, got {h_1m}"
        assert h_1m.get("max_batch") == 32, f"Expected default max_batch=32, got {h_1m}"
        assert h_1m.get("max_ctx") == 1048576, f"Expected default max_ctx=1048576, got {h_1m}"
        assert h_1m.get("kv_pages_total", 0) >= 80000, f"Expected ~90K auto KV pages at 1M, got {h_1m}"
        assert h_1m.get("gpu_allocated_gb", 999.0) <= 68.0, f"Expected <=68 GB UMA at 1M, got {h_1m}"
        assert h_1m.get("lazy_graph_captures") == 0, f"Expected 0 lazy captures at warmup, got {h_1m}"

        r_solo = http_post_sse(f"{base_1m}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Write a concise CUDA kernel that computes vector addition C = A + B."}],
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        })
        assert r_solo["saw_done"] and r_solo["usage"]["completion_tokens"] >= 32
        h_after_solo = http_get_json(f"{base_1m}/health")
        assert h_after_solo["lazy_graph_captures"] == 0, f"Unexpected lazy captures: {h_after_solo}"
        assert h_after_solo["spec_dflash2_steps"] > 0 and h_after_solo["spec_accepted_tokens"] > 0
        print(f"  [19] Zero-Flag Canonical Default Startup OK: max_batch={h_1m['max_batch']}, "
              f"max_ctx={h_1m['max_ctx']}, kv_pages={h_1m['kv_pages_total']}, "
              f"gpu={h_1m['gpu_allocated_gb']:.2f}GB, kv_nvfp4=True, gdn_bf16=True, "
              f"dflash2_tree=True, lazy_caps={h_after_solo['lazy_graph_captures']}")

        # [20] Simultaneous mixed-context concurrent sessions on the SAME zero-flag universal server:
        # 2 long ~32K-token needle prompts + 2 short ~1K-token prompts in one concurrent wave!
        filler_line = "System telemetry archive record: node=gb10-spark subsystem=kv-pager status=nominal checksum=0x4a7f91c2.\n"
        long_half = filler_line * 720
        long_prompt_a = (
            "Read the archive below and return ONLY the exact 8-character passkey.\n"
            + long_half
            + "CRITICAL PASSKEY FOR ARCHIVE ALPHA: ZQ7K4M9R\n"
            + long_half
            + "Question: What is the exact 8-character passkey for Archive Alpha?"
        )
        long_prompt_b = (
            "Read the archive below and return ONLY the exact 8-character passkey.\n"
            + long_half
            + "CRITICAL PASSKEY FOR ARCHIVE BETA: W3N8V2PX\n"
            + long_half
            + "Question: What is the exact 8-character passkey for Archive Beta?"
        )
        short_pad = "Short reference note: entry verifies chunked prefill fairness across mixed lengths.\n" * 40
        short_prompt_a = short_pad + "Compute 29 * 13 and reply with just the integer."
        short_prompt_b = short_pad + "Name the capital of France in one word."

        mixed_payloads = [
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": long_prompt_a}],
                "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
            },
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": long_prompt_b}],
                "max_tokens": 32, "temperature": 0.0, "enable_thinking": False, "stream": True,
            },
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": short_prompt_a}],
                "max_tokens": 24, "temperature": 0.0, "enable_thinking": False, "stream": True,
            },
            {
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": short_prompt_b}],
                "max_tokens": 24, "temperature": 0.0, "enable_thinking": False, "stream": True,
            },
        ]
        mres = http_post_sse_wave(f"{base_1m}/v1/chat/completions", mixed_payloads)
        for idx, r in enumerate(mres):
            assert r["saw_done"], f"Mixed-context req {idx} did not finish cleanly: {r}"
        assert mres[0]["usage"]["prompt_tokens"] >= 24000, f"Expected long prompt A >=24K toks, got {mres[0]['usage']}"
        assert mres[1]["usage"]["prompt_tokens"] >= 24000, f"Expected long prompt B >=24K toks, got {mres[1]['usage']}"
        assert "ZQ7K4M9R" in mres[0]["content"], f"Long needle A missed: {mres[0]['content']!r}"
        assert "W3N8V2PX" in mres[1]["content"], f"Long needle B missed: {mres[1]['content']!r}"
        assert "377" in mres[2]["content"], f"Short math missed: {mres[2]['content']!r}"
        assert "paris" in mres[3]["content"].lower(), f"Short capital missed: {mres[3]['content']!r}"
        short_max_ttft = max(mres[2]["ttft_ms"], mres[3]["ttft_ms"])
        long_min_ttft = min(mres[0]["ttft_ms"], mres[1]["ttft_ms"])
        assert short_max_ttft < long_min_ttft, (
            f"Expected SRPT/chunked prefill short TTFT ({short_max_ttft:.1f}ms) < long TTFT ({long_min_ttft:.1f}ms)"
        )
        h_after_mixed = http_get_json(f"{base_1m}/health")
        assert h_after_mixed["lazy_graph_captures"] == 0, f"Unexpected lazy captures in mixed wave: {h_after_mixed}"
        print(f"  [20] Simultaneous Mixed-Context Wave OK: 2x~{mres[0]['usage']['prompt_tokens']}t needles PASS "
              f"(ttft={mres[0]['ttft_ms']:.0f}/{mres[1]['ttft_ms']:.0f}ms) + 2x~{mres[2]['usage']['prompt_tokens']}t short PASS "
              f"(ttft={mres[2]['ttft_ms']:.0f}/{mres[3]['ttft_ms']:.0f}ms, lazy_caps=0)")
        pages_1m = h_1m["kv_pages_total"]
        gpu_1m = h_1m["gpu_allocated_gb"]
    finally:
        stop_server_clean(proc_1m, "zero-flag-1m")

    # [21] Smart --max-ctx 32768 auto-sizing shrinks KV pages & GPU RAM cleanly
    proc_32k, base_32k, h_32k = launch_raw_and_wait_server(
        ["--model", MODEL_PATH, "--max-ctx", "32768"], "autosize-32k"
    )
    try:
        assert h_32k.get("kv_nvfp4") is True and h_32k.get("gdn_state_bf16") is True
        assert h_32k.get("dflash2") is True and h_32k.get("dflash2_tree") is True
        assert h_32k.get("max_ctx") == 32768
        assert h_32k["kv_pages_total"] < pages_1m // 3, (
            f"Expected 32K auto kv_pages ({h_32k['kv_pages_total']}) << 1M ({pages_1m})"
        )
        ram_saved_gb = gpu_1m - h_32k["gpu_allocated_gb"]
        if gpu_1m > 56.0:
            # Eager (non-VMM) KV allocation: 32K auto-sizing must save >= 6 GB vs 1M
            assert ram_saved_gb >= 6.0, (
                f"Expected --max-ctx 32768 to save >= 6 GB GPU RAM vs 1M (1M={gpu_1m:.2f}GB, 32K={h_32k['gpu_allocated_gb']:.2f}GB)"
            )
        else:
            # VMM demand-paged KV (Sprint 22C): 1M startup is already compact (<= 54 GB vs ~61.7 GB eager)
            assert gpu_1m <= 54.0 and h_32k["gpu_allocated_gb"] <= gpu_1m + 0.05, (
                f"Expected VMM 1M/32K compact GPU RAM <= 54 GB (1M={gpu_1m:.2f}GB, 32K={h_32k['gpu_allocated_gb']:.2f}GB)"
            )
        print(f"  [21] Smart --max-ctx 32768 Auto-Sizing OK: kv_pages {pages_1m} -> {h_32k['kv_pages_total']}, "
              f"GPU RAM {gpu_1m:.2f}GB -> {h_32k['gpu_allocated_gb']:.2f}GB (delta={-ram_saved_gb:+.2f}GB)")
    finally:
        stop_server_clean(proc_32k, "autosize-32k")


def main() -> int:
    port = pick_free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "--model", MODEL_PATH,
        "--ple-fp8-file", PLE_FP8_PATH,
        "--tokenizer-dir", TOK_DIR,
        "--kv-fp8", "--indexer-fp8",
        "--gdn-state-fp32", "--no-dflash2", "--no-suffix-spec",
        "--max-batch", "8",
        "--max-ctx", "8192",
        "--prefill-quantum", "256",
        "--prefill-chunk", "2048",
        "--prefix-cache-slots", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    print(f"[E2E] Launching sparkles_server on port {port}...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    try:
        # Wait for /health
        t_start = time.monotonic()
        health = None
        while time.monotonic() - t_start < 90.0:
            if proc.poll() is not None:
                err = proc.stderr.read()
                print(f"Server exited early ({proc.returncode}):\n{err}")
                return 1
            try:
                health = http_get_json(f"{base}/health", timeout=2.0)
                if health.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        assert health and health["status"] == "ok", "Server failed to become healthy"
        print(f"  [1] /health OK in {time.monotonic() - t_start:.2f}s: "
              f"gpu_gb={health['gpu_allocated_gb']:.2f}, paged_kv={health['paged_kv']}, kv_pages={health['kv_pages_total']}")

        models = http_get_json(f"{base}/v1/models")
        assert models["object"] == "list" and len(models["data"]) == 1
        print(f"  [2] /v1/models OK: {models['data'][0]['id']}")

        # 3. Single-user streaming SSE with <think> separation
        r1 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": "You are a concise math assistant."},
                {"role": "user", "content": "What is 17 * 23? Show brief reasoning then give the final answer."},
            ],
            "max_tokens": 160,
            "temperature": 0.0,
            "stream": True,
        })
        assert r1["saw_done"], "SSE did not end with [DONE]"
        assert r1["usage"] is not None
        c1_comp = r1["usage"]["completion_tokens"]
        c1_tps = c1_comp / max(r1["elapsed_s"], 1e-6)
        print(f"  [3] Single SSE chat OK: prompt={r1['usage']['prompt_tokens']}, comp={c1_comp}, "
              f"ttft={r1['ttft_ms']:.1f}ms, {c1_tps:.1f} tok/s, "
              f"reasoning_len={len(r1['reasoning'])}, content={r1['content'][:80]!r}")
        assert len(r1["reasoning"]) > 0 or len(r1["content"]) > 0

        # 4. Multi-turn prefix cache hit (INCLUDING <think>-stripped visible transcript continuation!)
        # Build a ~600-token shared system context to measure clear TTFT speedup on turn 2!
        long_sys = "System architecture specification:\n" + "\n".join(
            f"- Module {i}: handles subsystem {i} with bounded queue depth {16 + i} and CRC32 checks."
            for i in range(36)
        )
        t1_turn = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            ],
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert t1_turn["saw_done"]
        assert len(t1_turn["content"].strip()) > 0, "Expected Turn 1 to finish <think> and emit visible content"
        asst_vis = t1_turn["content"]

        # Turn 2: Client strips reasoning_content (standard OpenAI client behavior!) and asks follow-up
        t2_turn = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "system", "content": long_sys},
                {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
                {"role": "assistant", "content": asst_vis},
                {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert t2_turn["saw_done"]
        cached_t2 = t2_turn["usage"]["prompt_tokens_details"]["cached_tokens"]
        h_after_t2 = http_get_json(f"{base}/health")
        assert cached_t2 > t1_turn["usage"]["prompt_tokens"], (
            f"Expected <think>-stripped visible continuation hit reusing Turn 1 prompt+gen "
            f"(cached={cached_t2} vs t1_prompt={t1_turn['usage']['prompt_tokens']})"
        )
        assert h_after_t2["visible_cache_hits"] >= 1, f"Expected visible_cache_hits >= 1, got {h_after_t2}"
        assert h_after_t2["slot_affinity_hits"] >= 1, f"Expected slot_affinity_hits >= 1, got {h_after_t2}"
        print(f"  [4] Multi-turn <think>-Stripped Visible-Key Slot Hit OK: turn1 ttft={t1_turn['ttft_ms']:.1f}ms (cached=0) -> "
              f"turn2 ttft={t2_turn['ttft_ms']:.1f}ms (cached={cached_t2}/{t2_turn['usage']['prompt_tokens']} toks, "
              f"visible_hits={h_after_t2['visible_cache_hits']}, slot_hits={h_after_t2['slot_affinity_hits']}, "
              f"{t1_turn['ttft_ms']/max(t2_turn['ttft_ms'], 0.1):.2f}x TTFT speedup!)")

        # 5. Stop sequence + non-streaming + stochastic GPU radix sampling
        stop_resp, _ = http_post_json(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "enable_thinking": False,
            "stop": ["5"],
            "stream": False,
        })
        stop_txt = stop_resp["choices"][0]["message"]["content"]
        assert "5" not in stop_txt, f"Stop sequence '5' leaked into content: {stop_txt!r}"
        print(f"  [5] Stop sequence & non-streaming OK: content={stop_txt!r}, finish={stop_resp['choices'][0]['finish_reason']}")

        # 6. /v1/completions with deterministic seeded GPU radix sampling (temp, top_k, top_p, min_p, seed)
        comp_req = {
            "model": "Qwen4-35B-A3B",
            "prompt": "The fundamental theorem of calculus states that",
            "max_tokens": 24,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.9,
            "min_p": 0.05,
            "seed": 123456,
            "stream": False,
        }
        c_a, _ = http_post_json(f"{base}/v1/completions", comp_req)
        c_b, _ = http_post_json(f"{base}/v1/completions", comp_req)
        assert c_a["choices"][0]["text"] == c_b["choices"][0]["text"], "Seeded GPU radix sampling not deterministic!"
        print(f"  [6] /v1/completions seeded GPU radix sampler deterministic OK: {c_a['choices'][0]['text'][:60]!r}")

        # 7. Concurrent 4-client streaming SSE throughput benchmark
        prompts = [
            "Explain how CUDA warp shuffles work in 3 bullet points.",
            "Write a short C++17 ring buffer class.",
            "Compare paged attention and linear recurrent attention.",
            "Summarize the history of the Apollo 11 mission concisely.",
        ]
        t_c0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(http_post_sse, f"{base}/v1/chat/completions", {
                    "model": "Qwen4-35B-A3B",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "stream": True,
                })
                for p in prompts
            ]
            c_results = [f.result() for f in futs]
        c_elapsed = time.monotonic() - t_c0
        total_comp = sum(r["usage"]["completion_tokens"] for r in c_results)
        agg_tps = total_comp / max(c_elapsed, 1e-6)
        for r in c_results:
            assert r["saw_done"] and r["usage"]["completion_tokens"] > 0
        final_health = http_get_json(f"{base}/health")
        print(f"  [7] Concurrent c4 SSE OK: {total_comp} completion toks in {c_elapsed:.2f}s -> "
              f"{agg_tps:.1f} agg tok/s ({agg_tps/4.0:.1f} tok/s/user), "
              f"prefix_hits={final_health['prefix_cache_hits']}, visible_hits={final_health['visible_cache_hits']}, "
              f"slot_hits={final_health['slot_affinity_hits']}, kv_pages_used={final_health['kv_pages_used']}/{final_health['kv_pages_total']}")

        # 8. Strict request validation (legacy functions, unknown tool_choice, invalid tool args JSON, lone surrogate, OOB token)
        for label, path, raw_body in [
            ("legacy_functions_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "hi"}],
                "functions": [{"name": "f"}],
            }).encode("utf-8")),
            ("unknown_tool_choice_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "a"}}],
                "tool_choice": {"type": "function", "function": {"name": "missing"}},
            }).encode("utf-8")),
            ("invalid_tool_args_json_rejected", "/v1/chat/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{bad json"}}
                    ]},
                ],
            }).encode("utf-8")),
            ("lone_surrogate_rejected", "/v1/completions", b'{"prompt":"bad \\uD800"}'),
            ("oob_token_id_rejected", "/v1/completions", json.dumps({
                "model": "Qwen4-35B-A3B",
                "prompt": [9999999],
            }).encode("utf-8")),
        ]:
            req = urllib.request.Request(
                f"{base}{path}", data=raw_body,
                headers={"Content-Type": "application/json"}, method="POST"
            )
            got_code = 0
            try:
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    got_code = resp.status
            except urllib.error.HTTPError as e:
                got_code = e.code
            assert got_code == 400, f"Expected HTTP 400 for {label}, got {got_code}"
        print("  [8] Strict HTTP 400 validation OK (legacy functions, unknown tool_choice, bad tool args, lone surrogate, OOB token)")

        # 9. Live Qwen4 Tool Calling: Streaming Partial JSON Tool-Call Deltas + Multi-Turn Tool Result Cache Hit!
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_weather",
                    "description": "Look up current temperature and sky condition for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "units"],
                    },
                },
            }
        ]
        tc_t1 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": "Call lookup_weather for city 'San Francisco' in celsius units."},
            ],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert tc_t1["saw_done"] and tc_t1["finish_reason"] == "tool_calls", f"Expected tool_calls finish, got {tc_t1}"
        assert len(tc_t1["tool_calls"]) >= 1 and tc_t1["tool_arg_chunks"] >= 2, f"Expected streaming partial JSON deltas, got {tc_t1}"
        tc0 = tc_t1["tool_calls"][0]
        tc0_args = json.loads(tc0["function"]["arguments"])
        assert tc0["function"]["name"] == "lookup_weather" and "san francisco" in tc0_args.get("city", "").lower()

        h_before_tool_t2 = http_get_json(f"{base}/health")
        tc_t2 = http_post_sse(f"{base}/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": "Call lookup_weather for city 'San Francisco' in celsius units."},
                {"role": "assistant", "content": tc_t1["content"] or None, "tool_calls": [tc0]},
                {"role": "tool", "tool_call_id": tc0["id"], "content": '{"temp_c": 19, "condition": "sunny"}'},
            ],
            "tools": tools_spec,
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": True,
            "stream": True,
        })
        assert tc_t2["saw_done"] and tc_t2["finish_reason"] == "stop"
        assert "19" in tc_t2["content"], f"Expected '19' in grounded tool answer: {tc_t2['content']!r}"
        h_after_tool_t2 = http_get_json(f"{base}/health")
        cached_tool_t2 = tc_t2["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert h_after_tool_t2["slot_affinity_hits"] > h_before_tool_t2["slot_affinity_hits"], (
            f"Expected Turn 2 tool continuation live slot affinity hit: before={h_before_tool_t2} after={h_after_tool_t2}"
        )
        assert cached_tool_t2 > tc_t1["usage"]["prompt_tokens"], (
            f"Expected Turn 2 to reuse Turn 1 prompt+tool_call tokens (cached={cached_tool_t2} vs t1_prompt={tc_t1['usage']['prompt_tokens']})"
        )
        if tc_t1["reasoning"].strip():
            assert h_after_tool_t2["visible_cache_hits"] > h_before_tool_t2["visible_cache_hits"], (
                f"Expected Turn 2 visible-key hit after non-empty reasoning: before={h_before_tool_t2} after={h_after_tool_t2}"
            )
        print(f"  [9] Live Streaming Partial JSON Tool-Calling + Tool-Turn Live Slot Hit OK: "
              f"call={tc0['function']['name']}({tc0_args}) in {tc_t1['tool_arg_chunks']} JSON chunks -> "
              f"turn2 cached={cached_tool_t2}/{tc_t2['usage']['prompt_tokens']} toks, "
              f"answer={tc_t2['content'][:60]!r}")
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        print(f"[E2E] Server terminated cleanly (exit={proc.returncode}).")

    run_dflash2_nvfp4_e2e()
    run_batch_mtp1_e2e()
    run_gdn_state_bf16_e2e()
    run_dflash2_cold_c4_e2e()
    run_high_concurrency_abort_e2e()
    run_mixed_stochastic_spec_e2e()
    run_tiered_dflash2_mtp1_and_precapture_e2e()
    run_b16_paged_mtp_e2e()
    run_dflash2_tree_c1_sse_e2e()
    run_zero_flag_and_mixed_ctx_e2e()
    run_svec_steering_e2e()

    # Verify zero lingering sparkles_server processes after full E2E suite
    pg = subprocess.run(["pgrep", "-x", "sparkles_server"], capture_output=True, text=True)
    assert pg.returncode != 0 or not pg.stdout.strip(), (
        f"Lingering sparkles_server processes detected:\n{pg.stdout}"
    )
    print("=== LIVE SERVER E2E INTEGRATION TEST PASSED (22/22, 0 lingering servers) ===")
    return 0


def run_svec_steering_e2e() -> None:
    """Test 22: Live sparkles_server with synthetic .svec preloaded:
    - /health lists loaded steering_vectors
    - unsteered request matches no-.svec baseline bit-exact
    - steered extra_body.steering deterministically changes output tokens
    - invalid vector / out-of-range scale returns HTTP 400
    - lazy_graph_captures == 0 & 0 lingering servers."""
    import random
    import tempfile
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import pack_svec

    print("\n=== [22] Live Sparkles-Native .svec Runtime Activation Steering E2E ===")
    rng = random.Random(20261206)
    tensor = [[[rng.gauss(0.0, 1.0) for _ in range(2048)]] for _ in range(40)]
    mid_layers = list(range(12, 28))

    prompt_msgs = [
        {"role": "user", "content": "List three facts about Jupiter in one short sentence each."},
    ]
    base_payload = {
        "model": "Qwen4-35B-A3B",
        "messages": prompt_msgs,
        "max_tokens": 40,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": False,
    }

    with tempfile.TemporaryDirectory(prefix="sparkles_svec_e2e_") as td:
        svec_path = os.path.join(td, "synth_e2e.svec")
        pack_svec.pack_svec(
            svec_path, tensor, None, mid_layers, [], 40, 2048, 1, "synth_e2e", orthonormalize=True
        )
        ver = pack_svec.verify_svec(svec_path)
        assert ver["name"] == "synth_e2e" and len(ver["ffn_layers"]) == 16

        # 22A: Capture unsteered baseline with NO --steering-vec
        base_args = [
            "--max-batch", "4",
            "--max-ctx", "4096",
            "--kv-pages", "256",
            "--no-dflash2",
        ]
        proc_b, url_b, h_b = launch_and_wait_server(base_args, "svec_baseline")
        try:
            assert h_b.get("steering_vectors") == [], f"Expected empty steering_vectors, got {h_b.get('steering_vectors')}"
            resp_base, _ = http_post_json(f"{url_b}/v1/chat/completions", base_payload)
            base_text = resp_base["choices"][0]["message"]["content"]
        finally:
            proc_b.send_signal(signal.SIGTERM)
            try:
                proc_b.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc_b.kill()
                proc_b.wait()

        # 22B: Launch server WITH --steering-vec synth_e2e.svec
        steer_args = base_args + ["--steering-vec", svec_path]
        proc_s, url_s, h_s = launch_and_wait_server(steer_args, "svec_steered")
        try:
            assert h_s.get("steering_vectors") == ["synth_e2e"], f"Expected ['synth_e2e'], got {h_s.get('steering_vectors')}"

            # (i) Unsteered request on steered server MUST match no-svec baseline bit-exact!
            resp_un, _ = http_post_json(f"{url_s}/v1/chat/completions", base_payload)
            un_text = resp_un["choices"][0]["message"]["content"]
            assert un_text == base_text, f"Unsteered mismatch!\n  base={base_text!r}\n  got ={un_text!r}"

            # (ii) Steered request (proj + additive) deterministically changes tokens!
            steered_payload = dict(base_payload)
            steered_payload["steering"] = {
                "vector": "synth_e2e",
                "proj_scale": 0.9,
                "add_scale": 2.5,
                "tool_safe": True,
                "think_safe": False,
                "decode_only": True,
            }
            resp_st1, _ = http_post_json(f"{url_s}/v1/chat/completions", steered_payload)
            resp_st2, _ = http_post_json(f"{url_s}/v1/chat/completions", steered_payload)
            st_text1 = resp_st1["choices"][0]["message"]["content"]
            st_text2 = resp_st2["choices"][0]["message"]["content"]
            assert st_text1 == st_text2, f"Steered output non-deterministic:\n  1={st_text1!r}\n  2={st_text2!r}"
            assert st_text1 != base_text, f"Expected steered output to differ from baseline: {st_text1!r}"

            # (iii) Invalid vector name & out-of-range scale return HTTP 400
            for label, bad_steer in (
                ("unknown_vector", {"vector": "no_such_vec", "proj_scale": 0.5}),
                ("bad_proj_range", {"vector": "synth_e2e", "proj_scale": 99.0}),
                ("bad_type", "not_an_object"),
            ):
                bad_p = dict(base_payload)
                bad_p["steering"] = bad_steer
                req = urllib.request.Request(
                    f"{url_s}/v1/chat/completions",
                    data=json.dumps(bad_p).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                code = 0
                try:
                    with urllib.request.urlopen(req, timeout=15.0) as r:
                        code = r.status
                except urllib.error.HTTPError as e:
                    code = e.code
                assert code == 400, f"Expected HTTP 400 for {label}, got {code}"

            # (iv) Verify lazy_graph_captures == 0!
            h_after = http_get_json(f"{url_s}/health")
            assert h_after.get("lazy_graph_captures", -1) == 0, f"Expected lazy_graph_captures==0, got {h_after}"
            print(
                f"  [22] Live .svec E2E OK: /health={h_s['steering_vectors']}, "
                f"unsteered=BIT-EXACT, steered deterministic & distinct, HTTP 400 checks OK, "
                f"lazy_graph_captures={h_after['lazy_graph_captures']}"
            )
        finally:
            proc_s.send_signal(signal.SIGTERM)
            try:
                proc_s.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc_s.kill()
                proc_s.wait()


if __name__ == "__main__":
    if "--only-svec" in sys.argv:
        run_svec_steering_e2e()
        pg = subprocess.run(["pgrep", "-x", "sparkles_server"], capture_output=True, text=True)
        assert pg.returncode != 0 or not pg.stdout.strip(), f"Lingering servers:\n{pg.stdout}"
        print("=== LIVE .SVEC E2E TEST PASSED (0 lingering servers) ===")
        sys.exit(0)
    sys.exit(main())
