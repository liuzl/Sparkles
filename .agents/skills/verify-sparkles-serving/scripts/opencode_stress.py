#!/usr/bin/env python3
"""
Real-World OpenCode E2E Stress & Baseline Trace-Diff Suite (`opencode-stress`).

Drives real `opencode run --standalone --archived --auto --format json` (v2.4.5+)
against ANY OpenAI-compatible serving backend (`sparkles_server`, vLLM, SGLang)
with real coding tools enabled (`read`, `grep`, `glob`, `edit`, `shell`),
deterministically grades isolated git/unittest sandboxes across 4 task tiers
(`burst`, `128k`, `256k`, `1m`), captures lossless per-session traces, enforces
hard pass/fail invariants, and compares Candidate vs Baseline runs trace-for-trace.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime
import http.client
import http.server
import json
import math
import os
import secrets
import shlex
import shutil
import signal
import socket
import socketserver
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# Allow running either directly as a script or imported by drive.py
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from opencode_stress_tasks import (  # noqa: E402
    SandboxTask,
    create_task,
    get_token_estimator,
    grade_sandbox_session,
    run_sandbox_unittest,
)
import rex_orch  # noqa: E402


# ---------------------------------------------------------------------------
# URL & Backend Helpers (Backend-Agnostic: Sparkles, vLLM, SGLang, OpenAI)
# ---------------------------------------------------------------------------

def normalize_origin_url(url: str) -> str:
    """Accept either http://host:port or http://host:port/v1 and return http://host:port."""
    u = url.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3].rstrip("/")
    return u


def http_get_json_safe(url: str, timeout: float = 10.0) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace") if e.fp else ""
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}
    except Exception as exc:
        return 0, {"error": str(exc)}


def probe_sparkles_health(origin_url: str) -> dict[str, Any] | None:
    """Return Sparkles `/health` JSON if available; None for non-Sparkles backends (e.g. vLLM)."""
    code, body = http_get_json_safe(f"{origin_url}/health", timeout=5.0)
    if code == 200 and isinstance(body, dict) and "kv_pages_total" in body:
        return body
    return None


def discover_model_id(origin_url: str, override: str = "") -> str:
    if override:
        return override
    code, body = http_get_json_safe(f"{origin_url}/v1/models", timeout=10.0)
    if code == 200 and isinstance(body, dict):
        data = body.get("data") or []
        if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
    return "Qwen4-35B-A3B"


def find_opencode_bin() -> str:
    p = shutil.which("opencode")
    if p:
        return p
    cand = os.path.expanduser("~/.opencode/bin/opencode")
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    raise RuntimeError("opencode binary not found in PATH or ~/.opencode/bin/opencode")


def read_server_pid(state_dir: str | None, explicit_pid: int = 0) -> int:
    if explicit_pid > 0:
        return explicit_pid
    if state_dir:
        pid_path = os.path.join(state_dir, "server.pid")
        try:
            txt = open(pid_path, "r", encoding="utf-8").read().strip()
            if txt.isdigit():
                return int(txt)
        except OSError:
            pass
    return 0


def read_proc_metrics(pid: int) -> dict[str, Any] | None:
    if pid <= 0 or not os.path.isdir(f"/proc/{pid}"):
        return None
    rss_mb = 0.0
    fd_count = -1
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        rss_mb = round(int(parts[1]) / 1024.0, 2)
                    break
    except OSError:
        pass
    try:
        fd_count = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        pass
    return {"pid": pid, "rss_mb": rss_mb, "fd_count": fd_count}


# ---------------------------------------------------------------------------
# Transparent Local HTTP/SSE Telemetry Proxy
# ---------------------------------------------------------------------------

class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class TelemetryProxy:
    """Lightweight localhost pass-through proxy capturing exact wire-level metrics
    for ANY OpenAI-compatible backend: TTFT, decode tok/s, HTTP 5xx, SSE framing
    validity, and incremental partial-JSON `tool_calls` assembly validation.
    """

    def __init__(self, target_origin: str) -> None:
        parsed = urllib.parse.urlsplit(target_origin)
        self.target_scheme = parsed.scheme or "http"
        self.target_host = parsed.hostname or "127.0.0.1"
        self.target_port = parsed.port or (443 if self.target_scheme == "https" else 80)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._inflight: int = 0
        self._request_seq: int = 0
        self.records: list[dict[str, Any]] = []
        self._event_bus: Any = None
        self._server: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def set_event_bus(self, bus: Any | None) -> None:
        with self._lock:
            self._event_bus = bus

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def inflight_count(self) -> int:
        with self._lock:
            return self._inflight

    def reset_records(self) -> None:
        with self._lock:
            self.records.clear()

    def snapshot_records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.records)

    def wait_quiescent(self, timeout_s: float = 5.0, quiet_s: float = 0.15) -> bool:
        """Bounded in-flight connection drain barrier.

        Waits until zero proxied HTTP/SSE connections are active and no new request
        arrives for `quiet_s`, preventing wave-end spotlight `opencode serve` teardown
        from racing background title-gen/compaction SSE sockets or `snapshot_records()`.
        Returns True if quiescent (`inflight == 0`), False if `timeout_s` expired.
        """
        timeout_s = max(0.0, float(timeout_s))
        quiet_s = max(0.0, float(quiet_s))
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                while self._inflight > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return False
                    self._cond.wait(timeout=min(0.2, rem))
                if quiet_s <= 0.0:
                    return True
                seq_snap = self._request_seq
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return self._inflight == 0
                self._cond.wait(timeout=min(quiet_s, rem))
                if self._inflight == 0 and self._request_seq == seq_snap:
                    return True
                if time.monotonic() >= deadline:
                    return self._inflight == 0

    def _begin_request(self) -> int:
        with self._cond:
            self._inflight += 1
            self._request_seq += 1
            seq = self._request_seq
            self._cond.notify_all()
            return seq

    def _finish_request(self, rec: dict[str, Any] | None) -> None:
        with self._cond:
            if rec is not None:
                self.records.append(rec)
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._cond.notify_all()

    def start(self) -> None:
        proxy = self

        class ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_req_body(self) -> bytes:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks: list[bytes] = []
                    while True:
                        line = self.rfile.readline()
                        if not line:
                            break
                        sz_str = line.strip().split(b";", 1)[0]
                        sz = int(sz_str, 16)
                        if sz == 0:
                            # Consume trailing CRLF/trailers
                            while True:
                                tr = self.rfile.readline()
                                if not tr or tr in (b"\r\n", b"\n"):
                                    break
                            break
                        chunks.append(self.rfile.read(sz))
                        self.rfile.readline()
                    return b"".join(chunks)
                content_len = int(self.headers.get("Content-Length", "0") or "0")
                return self.rfile.read(content_len) if content_len > 0 else b""

            def _forward(self, method: str) -> None:
                req_seq = proxy._begin_request()
                t0 = time.monotonic()
                session_key: str | None = None
                upstream_path = self.path
                if self.path.startswith("/s/"):
                    rest = self.path[3:]
                    slash_idx = rest.find("/")
                    if slash_idx > 0:
                        session_key = urllib.parse.unquote(rest[:slash_idx])
                        upstream_path = rest[slash_idx:]
                bus = proxy._event_bus
                is_chat_req = upstream_path.endswith("/chat/completions") or upstream_path.endswith("/completions")
                rec: dict[str, Any] = {
                    "request_seq": req_seq,
                    "session_key": session_key,
                    "method": method,
                    "path": upstream_path,
                    "status": 0,
                    "http_5xx": False,
                    "is_sse": False,
                    "saw_done": False,
                    "chunks_observed": 0,
                    "ttft_s": None,
                    "total_s": 0.0,
                    "decode_s": None,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "decode_tok_s": None,
                    "sse_framing_errors": [],
                    "tool_call_parse_errors": [],
                    "tool_calls_observed": 0,
                    "aborted_by_client": False,
                }
                conn: http.client.HTTPConnection | None = None
                try:
                    req_body = self._read_req_body()
                    if bus is not None and session_key and is_chat_req:
                        bus.on_request_start(session_key)

                    fwd_headers: dict[str, str] = {}
                    for k, v in self.headers.items():
                        kl = k.lower()
                        if kl in ("host", "connection", "proxy-connection", "transfer-encoding", "accept-encoding"):
                            continue
                        fwd_headers[k] = v
                    fwd_headers["Host"] = f"{proxy.target_host}:{proxy.target_port}"
                    fwd_headers["Connection"] = "close"
                    if req_body:
                        fwd_headers["Content-Length"] = str(len(req_body))

                    conn_cls = (
                        http.client.HTTPSConnection
                        if proxy.target_scheme == "https"
                        else http.client.HTTPConnection
                    )
                    conn = conn_cls(proxy.target_host, proxy.target_port, timeout=900.0)
                    conn.request(method, upstream_path, body=req_body if req_body else None, headers=fwd_headers)
                    resp = conn.getresponse()
                    rec["status"] = resp.status
                    rec["http_5xx"] = resp.status >= 500
                    ctype = resp.getheader("Content-Type", "")
                    is_sse = "text/event-stream" in ctype.lower()
                    rec["is_sse"] = is_sse

                    if is_sse:
                        self.send_response(resp.status, resp.reason)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()

                        saw_done = False
                        first_tok_t: float | None = None
                        last_tok_t: float | None = None
                        tc_buffers: dict[int, dict[str, str]] = {}
                        announced_tc_names: set[int] = set()
                        finish_reason: str | None = None

                        while True:
                            line = resp.readline()
                            if not line:
                                break
                            # Forward immediately to client
                            try:
                                self.wfile.write(line)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                rec["aborted_by_client"] = True
                                break

                            try:
                                text_line = line.decode("utf-8")
                            except UnicodeDecodeError as uerr:
                                rec["sse_framing_errors"].append(f"utf8_decode_error: {uerr}")
                                continue

                            stripped = text_line.strip()
                            if not stripped or stripped.startswith(":"):
                                continue
                            if stripped.startswith("data:"):
                                payload_str = stripped[5:].strip()
                                if payload_str == "[DONE]":
                                    saw_done = True
                                    rec["saw_done"] = True
                                    continue
                                try:
                                    chunk = json.loads(payload_str)
                                except Exception as jerr:
                                    rec["sse_framing_errors"].append(f"json_parse_error: {jerr}: {payload_str[:120]}")
                                    continue
                                rec["chunks_observed"] += 1
                                if isinstance(chunk, dict):
                                    usage = chunk.get("usage")
                                    if isinstance(usage, dict):
                                        rec["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
                                        rec["completion_tokens"] = int(usage.get("completion_tokens") or 0)
                                        ptd = usage.get("prompt_tokens_details") or {}
                                        if isinstance(ptd, dict):
                                            rec["cached_tokens"] = int(ptd.get("cached_tokens") or 0)
                                    choices = chunk.get("choices") or []
                                    if choices and isinstance(choices[0], dict):
                                        c0 = choices[0]
                                        if c0.get("finish_reason"):
                                            finish_reason = str(c0["finish_reason"])
                                        delta = c0.get("delta") or {}
                                        if isinstance(delta, dict):
                                            r_txt = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
                                            c_txt = str(delta.get("content") or "")
                                            tc_list = delta.get("tool_calls") or []
                                            has_tok = bool(r_txt or c_txt or tc_list)
                                            if has_tok:
                                                now_t = time.monotonic()
                                                if first_tok_t is None:
                                                    first_tok_t = now_t
                                                last_tok_t = now_t
                                                if bus is not None and session_key and (r_txt or c_txt):
                                                    bus.on_sse_delta(
                                                        session_key,
                                                        reasoning=r_txt,
                                                        content=c_txt,
                                                        ttft_ms=(first_tok_t - t0) * 1000.0,
                                                    )
                                            for tc in tc_list:
                                                if not isinstance(tc, dict):
                                                    continue
                                                idx = int(tc.get("index") or 0)
                                                buf = tc_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                                if tc.get("id"):
                                                    buf["id"] = str(tc["id"])
                                                fn = tc.get("function") or {}
                                                if isinstance(fn, dict):
                                                    if fn.get("name"):
                                                        buf["name"] += str(fn["name"])
                                                        if bus is not None and session_key and idx not in announced_tc_names:
                                                            announced_tc_names.add(idx)
                                                            bus.on_tool_start(session_key, buf["name"])
                                                    if fn.get("arguments") is not None:
                                                        buf["arguments"] += str(fn["arguments"])

                        # Validate SSE completion & assembled tool-call JSON (when not client-aborted)
                        valid_tcs = 0
                        if not rec["aborted_by_client"] and resp.status == 200:
                            if not saw_done:
                                rec["sse_framing_errors"].append("missing_[DONE]_sentinel")
                            for idx, buf in sorted(tc_buffers.items()):
                                rec["tool_calls_observed"] += 1
                                arg_s = buf["arguments"]
                                tc_ok = True
                                if not buf["name"]:
                                    rec["tool_call_parse_errors"].append(f"tc[{idx}]: empty function name")
                                    tc_ok = False
                                try:
                                    json.loads(arg_s if arg_s else "{}")
                                except Exception as aerr:
                                    rec["tool_call_parse_errors"].append(
                                        f"tc[{idx}]({buf['name']}): invalid_json_args: {aerr}: {arg_s[:160]}"
                                    )
                                    tc_ok = False
                                if tc_ok:
                                    valid_tcs += 1

                        t_end = time.monotonic()
                        rec["total_s"] = round(t_end - t0, 4)
                        if first_tok_t is not None:
                            rec["ttft_s"] = round(first_tok_t - t0, 4)
                            dec_s = max(0.0, (last_tok_t or t_end) - first_tok_t)
                            rec["decode_s"] = round(dec_s, 4)
                            if rec["completion_tokens"] >= 2 and dec_s > 0.001:
                                rec["decode_tok_s"] = round((rec["completion_tokens"] - 1) / dec_s, 2)
                        rec["finish_reason"] = finish_reason
                        if bus is not None and session_key and is_chat_req:
                            if rec["aborted_by_client"]:
                                bus.on_session_cancelled(session_key)
                            else:
                                bus.on_request_done(
                                    session_key,
                                    completion_tokens=rec["completion_tokens"],
                                    decode_tok_s=rec["decode_tok_s"],
                                    valid_tools=valid_tcs,
                                    total_tools=rec["tool_calls_observed"],
                                )
                    else:
                        body = resp.read()
                        self.send_response(resp.status, resp.reason)
                        self.send_header("Content-Type", ctype or "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        try:
                            self.wfile.write(body)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            rec["aborted_by_client"] = True
                        rec["total_s"] = round(time.monotonic() - t0, 4)
                        if resp.status == 200 and upstream_path.endswith("/chat/completions"):
                            try:
                                parsed = json.loads(body.decode("utf-8"))
                                usage = parsed.get("usage") or {}
                                rec["prompt_tokens"] = int(usage.get("prompt_tokens") or 0)
                                rec["completion_tokens"] = int(usage.get("completion_tokens") or 0)
                                rec["cached_tokens"] = int(
                                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                                )
                            except Exception as exc:
                                rec["sse_framing_errors"].append(f"nonstream_json_error: {exc}")
                except Exception as exc:
                    rec["status"] = rec["status"] or 502
                    rec["http_5xx"] = True
                    rec["sse_framing_errors"].append(f"proxy_forward_error: {exc}")
                    try:
                        err_body = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
                        self.send_response(502, "Bad Gateway")
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(err_body)
                    except OSError:
                        pass
                finally:
                    if conn is not None:
                        conn.close()
                    record_to_store = rec if is_chat_req else None
                    proxy._finish_request(record_to_store)

            def do_POST(self) -> None:
                self._forward("POST")

            def do_GET(self) -> None:
                self._forward("GET")

            def do_OPTIONS(self) -> None:
                self._forward("OPTIONS")

        self._server = _ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


# ---------------------------------------------------------------------------
# OpenCode Runner (Real `opencode v2.4.5` with real coding tools)
# ---------------------------------------------------------------------------

def _write_opencode_config(
    workdir: str,
    api_base_v1: str,
    model_id: str,
    ctx_limit: int,
    out_limit: int = 4096,
) -> None:
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "model": f"sparkles/{model_id}",
        "permission": "allow",
        "agent": {
            "coder": {
                "mode": "primary",
                "description": "Coding agent with read/grep/glob/edit/shell tools enabled",
                "tools": {
                    "*": False,
                    "read": True,
                    "grep": True,
                    "glob": True,
                    "edit": True,
                    "write": True,
                    "shell": True,
                    "bash": True,
                },
            },
        },
        "provider": {
            "sparkles": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Sparkles Stress Target",
                "options": {"baseURL": api_base_v1, "apiKey": "local-sparkles"},
                "models": {
                    model_id: {
                        "name": model_id,
                        "tool_call": True,
                        "reasoning": True,
                        "options": {"temperature": 0.0},
                        "limit": {"context": ctx_limit, "output": out_limit},
                    },
                    f"{model_id}-stoch": {
                        "id": model_id,
                        "name": f"{model_id} (T=0.6)",
                        "tool_call": True,
                        "reasoning": True,
                        "options": {"temperature": 0.6},
                        "limit": {"context": ctx_limit, "output": out_limit},
                    },
                },
            }
        },
    }
    with open(os.path.join(workdir, "opencode.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


_AI_SDK_PARSE_ERROR_PATTERNS = (
    "json parse",
    "invalid json",
    "unexpected token",
    "ai_apicallerror",
    "ai_invalidtoolinputerror",
    "ai_jsonparseerror",
    "tool_calls",
    "failed to parse",
    "sse",
    "malformed",
)


def _detect_sdk_parse_errors(errors: list[Any], stderr_str: str) -> list[str]:
    found: list[str] = []
    for err in errors:
        s = json.dumps(err, ensure_ascii=False) if not isinstance(err, str) else err
        sl = s.lower()
        if any(pat in sl for pat in _AI_SDK_PARSE_ERROR_PATTERNS):
            found.append(s[:300])
    for line in stderr_str.splitlines():
        ll = line.lower()
        if ("error" in ll or "exception" in ll) and any(pat in ll for pat in _AI_SDK_PARSE_ERROR_PATTERNS):
            found.append(line.strip()[:300])
    return found


def run_opencode_turn(
    oc_bin: str,
    workdir: str,
    prompt: str,
    model_key: str,
    title: str,
    session_id: str | None = None,
    timeout_s: float = 180.0,
    server_url: str | None = None,
    opencode_password: str | None = None,
) -> dict[str, Any]:
    """Run one real `opencode run` turn (`--format json`).

    Headless workers use `--standalone --archived`. Spotlight sessions pass `server_url`
    (omitting `--standalone` and `--archived`) so a live native OpenCode TUI can attach
    to the exact same session on `opencode serve` while preserving 100% of JSON trace capture.
    Delivers the prompt via stdin so arbitrarily large (128K/256K/1M) prompts never hit Linux ARG_MAX.
    """
    cmd = [oc_bin, "run"]
    if server_url:
        cmd.extend(["--server", server_url])
    else:
        cmd.extend(["--standalone", "--archived"])
    cmd.extend([
        "--auto",
        "--thinking",
        "--format",
        "json",
        "--agent",
        "coder",
        "--model",
        f"sparkles/{model_key}",
    ])
    if session_id:
        cmd.extend(["--session", session_id])
    else:
        cmd.extend(["--title", title])

    env: dict[str, str] | None = None
    if opencode_password:
        env = os.environ.copy()
        env["OPENCODE_PASSWORD"] = opencode_password

    t0 = time.monotonic()
    timed_out = False
    try:
        p = subprocess.run(
            cmd,
            input=prompt.encode("utf-8"),
            cwd=workdir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        rc = p.returncode
        out_str = p.stdout.decode("utf-8", errors="replace")
        err_str = p.stderr.decode("utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -9
        out_str = (exc.stdout or b"").decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")
        err_str = (exc.stderr or b"").decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")
    elapsed = time.monotonic() - t0

    sid = session_id
    texts: list[str] = []
    reasonings: list[str] = []
    tool_uses: list[dict[str, Any]] = []
    tokens: dict[str, Any] | None = None
    reason: str | None = None
    errors: list[Any] = []
    raw_events: list[dict[str, Any]] = []
    malformed_event_lines: list[str] = []
    step_count = 0

    for line in out_str.splitlines():
        s = line.strip()
        if not s:
            continue
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except Exception as exc:
            malformed_event_lines.append(f"{exc}: {s[:160]}")
            continue
        raw_events.append(obj)
        if not sid and "sessionID" in obj:
            sid = str(obj["sessionID"])
        etype = obj.get("type")
        part = obj.get("part") or {}
        if etype == "text":
            texts.append(str(part.get("text") or ""))
        elif etype == "reasoning":
            reasonings.append(str(part.get("text") or ""))
        elif etype == "tool_use":
            tool_uses.append({
                "tool": part.get("tool"),
                "callID": part.get("callID"),
                "state": part.get("state"),
            })
        elif etype == "step_finish":
            step_count += 1
            reason = part.get("reason")
            tokens = part.get("tokens")
        elif etype == "error":
            errors.append(obj.get("error") or obj)

    if timed_out:
        errors.append(f"opencode_turn_timeout_after_{timeout_s}s")

    sdk_parse_errors = _detect_sdk_parse_errors(errors, err_str) + malformed_event_lines

    return {
        "cmd": cmd,
        "model_key": model_key,
        "returncode": rc,
        "timed_out": timed_out,
        "elapsed_s": round(elapsed, 3),
        "session_id": sid,
        "text": "".join(texts).strip(),
        "reasoning": "".join(reasonings).strip(),
        "tool_uses": tool_uses,
        "step_count": step_count,
        "reason": reason,
        "tokens": tokens,
        "errors": errors,
        "sdk_parse_errors": sdk_parse_errors,
        "stderr_tail": err_str[-600:],
        "event_count": len(raw_events),
        "events": raw_events,
    }


def run_cancel_probe(
    oc_bin: str,
    api_base_v1: str,
    model_id: str,
    ctx_limit: int,
    probe_idx: int,
    abort_after_s: float = 1.2,
) -> dict[str, Any]:
    """Launch a real OpenCode session and abort it mid-generation with SIGINT/SIGTERM
    to verify graceful server cancellation and zero slot/KV/FD leakage."""
    workdir = tempfile.mkdtemp(prefix=f"sparkles-oc-cancel-{probe_idx:02d}-")
    try:
        _write_opencode_config(workdir, api_base_v1, model_id, ctx_limit=ctx_limit, out_limit=1024)
        cmd = [
            oc_bin,
            "run",
            "--standalone",
            "--archived",
            "--auto",
            "--title",
            f"cancel-probe-{probe_idx}",
            "--format",
            "json",
            "--agent",
            "coder",
            "--model",
            f"sparkles/{model_id}",
        ]
        prompt = (
            "Write a comprehensive 40-section architectural design document covering distributed consensus, "
            "raft log compaction, snapshots, and multi-region failover in exhaustive detail."
        )
        t0 = time.monotonic()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            start_new_session=True,
        )
        assert proc.stdin is not None
        proc.stdin.write(prompt.encode("utf-8"))
        proc.stdin.close()

        time.sleep(abort_after_s)
        signal_sent = "NONE"
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                signal_sent = "SIGINT"
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    signal_sent = "SIGINT->SIGTERM"
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                        signal_sent = "SIGINT->SIGTERM->SIGKILL"
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=2.0)

        return {
            "probe_idx": probe_idx,
            "signal_sent": signal_sent,
            "returncode": proc.returncode,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "aborted_cleanly": True,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Auto-Sizing Concurrency & Tier Execution
# ---------------------------------------------------------------------------

TIER_CTX_REQUIREMENTS = {
    "burst": 8192,
    "128k": 131072,
    "256k": 262144,
    "1m": 1048576,
}

# Realistic per-session peak token footprint (prompt + completion + Turn-2 continuation)
TIER_REALISTIC_TOKENS = {
    "burst": 8192,
    "128k": 120000,
    "256k": 240000,
    "1m": 960000,
}

# Approximate host UMA RAM overhead per concurrent OpenCode client process + temp sandbox
TIER_CLIENT_RAM_GIB = {
    "burst": 0.25,
    "128k": 0.50,
    "256k": 0.80,
    "1m": 2.00,
}


def compute_kv_headroom(
    health: dict[str, Any] | None,
    *,
    mem_avail_gib: float | None = None,
) -> dict[str, Any]:
    """Compute physical KV page headroom and per-tier concurrent capacity from `/health`."""
    h = health or {}
    kv_pages_total = max(0, int(h.get("kv_pages_total") or 0))
    kv_pages_used = max(0, int(h.get("kv_pages_used") or 0))
    kv_pages_free = max(0, kv_pages_total - kv_pages_used)
    page_tokens = max(1, int(h.get("kv_page_tokens") or 16))
    kv_nvfp4 = bool(h.get("kv_nvfp4"))
    kv_fp8 = bool(h.get("kv_fp8"))
    kv_mode = "nvfp4" if kv_nvfp4 else ("fp8" if kv_fp8 else "bf16")

    # Reserve ~5% of KV pool (capped at 4096 pages = 64K tokens) for 2Q prefix checkpoints & CoW
    # splits during auto-sizing so concurrent waves do not saturate 100% of physical KV pages.
    reserve_pages = min(4096, max(512, kv_pages_total // 20)) if kv_pages_total >= 10240 else 0
    usable_pages = max(0, kv_pages_total - reserve_pages)

    total_tokens = kv_pages_total * page_tokens
    usable_tokens = usable_pages * page_tokens
    free_tokens = kv_pages_free * page_tokens

    if mem_avail_gib is None:
        used_g, tot_g, _ = rex_orch._read_meminfo_gib()
        mem_avail_gib = round(max(0.0, tot_g - used_g), 2) if tot_g > 0 else 0.0

    return {
        "kv_mode": kv_mode,
        "kv_nvfp4": kv_nvfp4,
        "kv_fp8": kv_fp8,
        "kv_page_tokens": page_tokens,
        "kv_pages_total": kv_pages_total,
        "kv_pages_used": kv_pages_used,
        "kv_pages_free": kv_pages_free,
        "reserve_pages": reserve_pages,
        "usable_pages": usable_pages,
        "total_tokens": total_tokens,
        "usable_tokens": usable_tokens,
        "free_tokens": free_tokens,
        "auto_fit_128k": int(usable_tokens // 131072) if kv_pages_total > 0 else 0,
        "tight_fit_128k": int(total_tokens // TIER_REALISTIC_TOKENS["128k"]) if kv_pages_total > 0 else 0,
        "auto_fit_256k": int(usable_tokens // 262144) if kv_pages_total > 0 else 0,
        "tight_fit_256k": int(total_tokens // TIER_REALISTIC_TOKENS["256k"]) if kv_pages_total > 0 else 0,
        "auto_fit_1m": int(total_tokens // 1048576) if kv_pages_total > 0 else 0,
        "tight_fit_1m": int(total_tokens // TIER_REALISTIC_TOKENS["1m"]) if kv_pages_total > 0 else 0,
        "exact_128k_capacity": round(total_tokens / 131072.0, 2) if kv_pages_total > 0 else 0.0,
        "exact_256k_capacity": round(total_tokens / 262144.0, 2) if kv_pages_total > 0 else 0.0,
        "exact_1m_capacity": round(total_tokens / 1048576.0, 2) if kv_pages_total > 0 else 0.0,
        "mem_avail_gib": round(float(mem_avail_gib), 2),
    }


def auto_tier_concurrency(
    tier: str,
    health: dict[str, Any] | None,
    max_batch_arg: int = 0,
    c128k_arg: int = 0,
    c256k_arg: int = 0,
    c1m_arg: int = 0,
    *,
    mem_avail_gib: float | None = None,
) -> dict[str, Any]:
    """Compute OOM-safe tier concurrency & KV headroom plan from `/health`.

    Under `--kv-nvfp4` (`90,000+` KV pages), cleanly reports page headroom and supports
    scaling `128k` (`c8..c12+`) and `256k` (`c4..c6+`) via `--c128k` / `--c256k` while
    clamping unsafe overrides before risking KV exhaustion or host UMA OOM.
    """
    if tier not in TIER_CTX_REQUIREMENTS:
        raise ValueError(f"Unsupported tier: {tier!r}")

    srv_max_batch = int((health or {}).get("max_batch") or 8)
    srv_max_ctx = int((health or {}).get("max_ctx") or TIER_CTX_REQUIREMENTS[tier])
    headroom = compute_kv_headroom(health, mem_avail_gib=mem_avail_gib)
    kv_pages_total = headroom["kv_pages_total"]
    kv_nvfp4 = headroom["kv_nvfp4"]
    total_tokens = headroom["total_tokens"]
    usable_tokens = headroom["usable_tokens"]
    page_tokens = headroom["kv_page_tokens"]

    req_ctx = TIER_CTX_REQUIREMENTS[tier]
    if health is not None and srv_max_ctx < req_ctx:
        raise RuntimeError(
            f"Target server max_ctx={srv_max_ctx} is too small for tier '{tier}' "
            f"(requires >= {req_ctx}). Relaunch sparkles_server with --max-ctx {req_ctx} "
            f"(and adequate --kv-pages)."
        )
    if health is not None and kv_pages_total > 0 and total_tokens < TIER_REALISTIC_TOKENS[tier]:
        min_pages = math.ceil(TIER_REALISTIC_TOKENS[tier] / page_tokens)
        raise RuntimeError(
            f"Target server kv_pages_total={kv_pages_total:,} ({total_tokens:,} tok, mode={headroom['kv_mode']}) "
            f"is too small for even 1 session of tier '{tier}' (needs >= {min_pages:,} pages). "
            f"Relaunch with larger --kv-pages (or --kv-nvfp4)."
        )

    # Host UMA safety ceiling (reserve >= 6 GiB free RAM for OS/CUDA runtime/OpenCode)
    avail_g = headroom["mem_avail_gib"]
    ram_fit = (
        max(1, int(max(0.0, avail_g - 6.0) // TIER_CLIENT_RAM_GIB[tier]))
        if avail_g > 0.0
        else 32
    )

    clamped = False
    reason = "auto"

    if tier == "burst":
        requested = max_batch_arg
        c_raw = max_batch_arg if max_batch_arg > 0 else min(srv_max_batch, 8)
        oom_safe_cap = max(1, min(32, ram_fit))
        c = max(1, min(oom_safe_cap, c_raw))
        clamped = (requested > 0 and c < requested)
        reason = "override_clamped_oom_cap" if clamped else ("override" if requested > 0 else "auto")
        ctx_lim = min(max(8192, srv_max_ctx), 32768)
        kv_fit_cons = max(1, usable_tokens // req_ctx) if kv_pages_total > 0 else 0
        kv_fit_tight = max(1, total_tokens // TIER_REALISTIC_TOKENS[tier]) if kv_pages_total > 0 else 0
    else:
        arg_map = {"128k": c128k_arg, "256k": c256k_arg, "1m": c1m_arg}
        default_no_kv = {"128k": 4, "256k": 2, "1m": 1}
        auto_caps = {
            "128k": 24 if kv_nvfp4 else 16,
            "256k": 12 if kv_nvfp4 else 8,
            "1m": 4,
        }
        hard_caps = {"128k": 32, "256k": 16, "1m": 8}

        requested = arg_map[tier]
        ctx_lim = req_ctx
        if kv_pages_total > 0:
            kv_fit_cons = max(1, (usable_tokens if tier != "1m" else total_tokens) // req_ctx)
            kv_fit_tight = max(1, total_tokens // TIER_REALISTIC_TOKENS[tier])
            auto_c = max(1, min(srv_max_batch, auto_caps[tier], kv_fit_cons, ram_fit))
            oom_safe_cap = max(1, min(hard_caps[tier], kv_fit_tight, ram_fit))
        else:
            kv_fit_cons = 0
            kv_fit_tight = 0
            auto_c = default_no_kv[tier]
            oom_safe_cap = max(1, min(hard_caps[tier], ram_fit))

        if requested > 0:
            c = max(1, min(requested, oom_safe_cap))
            clamped = c < requested
            reason = (
                f"clamped_to_oom_safe_cap({requested}->{c}: kv_tight={kv_fit_tight}, ram_fit={ram_fit})"
                if clamped
                else "override_within_headroom"
            )
        else:
            c = auto_c
            reason = "auto_from_kv_headroom" if kv_pages_total > 0 else "auto_default"

    est_pages_per_sess = math.ceil(TIER_REALISTIC_TOKENS[tier] / page_tokens)
    return {
        "tier": tier,
        "concurrency": int(c),
        "ctx_limit": int(ctx_lim),
        "requested": int(requested),
        "clamped": clamped,
        "reason": reason,
        "srv_max_batch": srv_max_batch,
        "kv_mode": headroom["kv_mode"],
        "kv_pages_total": kv_pages_total,
        "kv_pages_free": headroom["kv_pages_free"],
        "reserve_pages": headroom["reserve_pages"],
        "usable_pages": headroom["usable_pages"],
        "estimated_pages_per_session": est_pages_per_sess,
        "estimated_wave_pages": est_pages_per_sess * int(c),
        "kv_fit_conservative": kv_fit_cons,
        "kv_fit_tight": kv_fit_tight,
        "ram_fit": ram_fit,
        "oom_safe_cap": oom_safe_cap,
        "mem_avail_gib": avail_g,
    }


def compute_tier_concurrency(
    tier: str,
    health: dict[str, Any] | None,
    max_batch_arg: int,
    c128k_arg: int,
    c256k_arg: int,
    c1m_arg: int,
) -> tuple[int, int]:
    """Return `(concurrency, opencode_ctx_limit)` auto-sized from `/health` if not explicitly overridden."""
    plan = auto_tier_concurrency(
        tier=tier,
        health=health,
        max_batch_arg=max_batch_arg,
        c128k_arg=c128k_arg,
        c256k_arg=c256k_arg,
        c1m_arg=c1m_arg,
    )
    return plan["concurrency"], plan["ctx_limit"]


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 4)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 4)
    return round(s[f] + (s[c] - s[f]) * (k - f), 4)


# ---------------------------------------------------------------------------
# Rex Live Progress Stream & Wave-Scoped Spotlight Native OpenCode TUI
# ---------------------------------------------------------------------------

_PROGRESS_STOP_MARKER = "__SPARKLES_OPENCODE_STRESS_EOF__"


def _pick_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def format_turn_progress_line(
    task_id: str,
    turn_label: str,
    turn_res: dict[str, Any] | None,
    *,
    spotlight: bool = False,
    grader: dict[str, Any] | None = None,
) -> str:
    """Render a concise, low-volume 1-line-per-turn progress summary (zero PTY overhead)."""
    star = "★ " if spotlight else ""
    if turn_res is None:
        return f"[{task_id}] {star}{turn_label} SKIPPED"

    tools = [str(tu.get("tool") or "") for tu in (turn_res.get("tool_uses") or []) if tu.get("tool")]
    if tools:
        shown = tools[:6]
        tool_chain = "→".join(shown) + (f"→+{len(tools) - 6}" if len(tools) > 6 else "")
    else:
        tool_chain = "text-only"

    elapsed = float(turn_res.get("elapsed_s") or 0.0)
    toks = turn_res.get("tokens") or {}
    out_toks = int(toks.get("output") or 0) + int(toks.get("reasoning") or 0)
    cache_read = int((toks.get("cache") or {}).get("read") or 0)
    tok_s_str = f"{(out_toks / elapsed):.0f} tok/s" if (out_toks > 0 and elapsed > 0.05) else f"{elapsed:.1f}s"

    parts = [f"[{task_id}] {star}{turn_label} {tool_chain}"]
    if grader is not None:
        ut = "unittest PASS" if grader.get("unittest_passed") else "unittest FAIL"
        parts.append(ut)
        if not grader.get("passed"):
            parts.append("GRADE=FAIL")
    elif turn_res.get("returncode") != 0 or turn_res.get("errors"):
        parts.append(f"ERR(rc={turn_res.get('returncode')})")
    parts.append(tok_s_str)
    parts.append(f"cache.read={cache_read:,}")
    return " · ".join(parts)


class ProgressLogger:
    """Thread-safe 1-line-per-turn progress emitter writing to stdout + optional Rex progress pane."""

    def __init__(
        self,
        log_path: str,
        *,
        orch: rex_orch.RexOrchestrator | None = None,
        window_label: str = "opencode-stress",
        keep_open_on_fail: bool = True,
    ) -> None:
        self.log_path = log_path
        self.orch = orch
        self.window_label = window_label
        self.keep_open_on_fail = keep_open_on_fail
        self._lock = threading.Lock()
        self.window_id: str = ""
        self.block_id: str = ""
        self.created_window: bool = False
        self._fh: Any = None

    def start(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        self._fh = open(self.log_path, "w", encoding="utf-8", buffering=1)
        if self.orch is not None:
            try:
                res = self.orch.open_in_window(
                    self.window_label,
                    [
                        sys.executable,
                        os.path.join(_SCRIPT_DIR, "rex_orch.py"),
                        "follow-log",
                        "--file",
                        self.log_path,
                        "--stop-marker",
                        _PROGRESS_STOP_MARKER,
                    ],
                    block_label="stress-progress",
                    split="below",
                    ratio=50,
                    keep_open=self.keep_open_on_fail,
                    focus=False,
                )
                self.window_id = str(res.get("window_id") or "")
                self.block_id = str(res.get("block_id") or "")
                self.created_window = bool(res.get("created_window"))
            except Exception as exc:
                print(f"[opencode-stress] WARNING: failed to open Rex progress pane: {exc}", file=sys.stderr)

    def emit(self, line: str) -> None:
        with self._lock:
            print(line, flush=True)
            if self._fh is not None:
                try:
                    self._fh.write(line + "\n")
                    self._fh.flush()
                except OSError:
                    pass

    def stop(self, *, failed: bool = False) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.write(_PROGRESS_STOP_MARKER + "\n")
                    self._fh.flush()
                    self._fh.close()
                except OSError:
                    pass
                self._fh = None
        if self.orch is not None and self.block_id:
            if failed and self.keep_open_on_fail:
                print(
                    f"[opencode-stress] Preserved Rex panes in session '{self.orch.session}' "
                    f"window '{self.window_label}' for failure inspection (run: rex attach {self.orch.session})",
                    file=sys.stderr,
                )
                return
            try:
                self.orch.close_ephemeral(
                    [self.block_id],
                    window_id=self.window_id or None,
                    created_window=self.created_window,
                )
            except Exception:
                pass


class SpotlightSession:
    """Wave-scoped `opencode serve` + live native OpenCode TUI split in Rex (`--watch-tui`).

    Starts a private localhost `opencode serve` inside `task.workdir` with an ephemeral
    `OPENCODE_PASSWORD`, pre-creates the spotlight session via `opencode api session.create`,
    attaches the live OpenCode TUI in a Rex split (`opencode --server <url> --session <sid> <dir>`
    or `opencode mini --server <url> --session <sid>`), captures live `rex capture` proofs,
    and guarantees zero orphaned `opencode serve` processes on teardown.
    """

    def __init__(
        self,
        oc_bin: str,
        task: SandboxTask,
        tier_trace_dir: str,
        orch: rex_orch.RexOrchestrator,
        window_id: str,
        anchor_block_id: str,
        *,
        tui_mode: str = "full",
        keep_open_on_fail: bool = True,
    ) -> None:
        self.oc_bin = oc_bin
        self.task = task
        self.tier_trace_dir = tier_trace_dir
        self.orch = orch
        self.window_id = window_id
        self.anchor_block_id = anchor_block_id
        self.tui_mode = tui_mode
        self.keep_open_on_fail = keep_open_on_fail

        self.port: int = 0
        self.server_url: str = ""
        self.password: str = ""
        self.session_id: str | None = None
        self.tui_block_id: str = ""
        self.serve_proc: subprocess.Popen[bytes] | None = None
        self.serve_log_path: str = os.path.join(tier_trace_dir, f"spotlight_{task.task_id}_serve.log")
        self._serve_log_fh: Any = None
        self._launcher_dir: str = ""
        self.captures: dict[str, str] = {}
        self.active: bool = False

    def start(self) -> bool:
        self.port = _pick_free_local_port()
        self.server_url = f"http://127.0.0.1:{self.port}"
        self.password = secrets.token_hex(16)
        env = os.environ.copy()
        env["OPENCODE_PASSWORD"] = self.password

        os.makedirs(self.tier_trace_dir, exist_ok=True)
        self._serve_log_fh = open(self.serve_log_path, "wb")
        self.serve_proc = subprocess.Popen(
            [self.oc_bin, "serve", "--hostname", "127.0.0.1", "--port", str(self.port)],
            cwd=self.task.workdir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._serve_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait up to 15s for `opencode serve` TCP listener & auth readiness
        ready = False
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.serve_proc.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.3):
                    ready = True
                    break
            except OSError:
                time.sleep(0.15)

        if not ready:
            self.stop(failed=False)
            return False

        # Pre-create the spotlight session so the live TUI attaches immediately BEFORE Turn 1 streams!
        try:
            r_api = subprocess.run(
                [
                    self.oc_bin,
                    "--server",
                    self.server_url,
                    "api",
                    "session.create",
                    "-d",
                    json.dumps({"title": self.task.task_id}),
                ],
                cwd=self.task.workdir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10.0,
            )
            if r_api.returncode == 0 and r_api.stdout.strip().startswith("{"):
                obj = json.loads(r_api.stdout)
                data = obj.get("data") if isinstance(obj.get("data"), dict) else obj
                if isinstance(data, dict) and data.get("id"):
                    self.session_id = str(data["id"])
        except Exception:
            self.session_id = None

        # Create a private 0700 launcher script OUTSIDE task.workdir so git status/glob stay spotless
        # and OPENCODE_PASSWORD never appears in `rex` args or process argv.
        self._launcher_dir = tempfile.mkdtemp(prefix="sparkles-oc-tui-")
        os.chmod(self._launcher_dir, 0o700)
        launcher_path = os.path.join(self._launcher_dir, "launch_tui.sh")
        if self.tui_mode in ("mini", "compact"):
            tui_argv = [self.oc_bin, "mini", "--server", self.server_url]
            if self.session_id:
                tui_argv.extend(["--session", self.session_id])
        else:
            tui_argv = [self.oc_bin, "--server", self.server_url]
            if self.session_id:
                tui_argv.extend(["--session", self.session_id])
            tui_argv.append(self.task.workdir)

        script_lines = [
            "#!/usr/bin/env bash",
            f"export OPENCODE_PASSWORD={shlex.quote(self.password)}",
            'export TERM="${TERM:-xterm-256color}"',
            "exec " + " ".join(shlex.quote(a) for a in tui_argv),
        ]
        with open(launcher_path, "w", encoding="utf-8") as f:
            f.write("\n".join(script_lines) + "\n")
        os.chmod(launcher_path, 0o700)

        # Open dedicated live TUI split on the right of `opencode-stress` window
        try:
            sp = self.orch.split_pane(
                self.window_id,
                [launcher_path],
                split="right",
                ratio=58,
                anchor_block_id=self.anchor_block_id or None,
                label=f"tui-{self.task.tier}",
                cwd=self.task.workdir,
                keep_open=self.keep_open_on_fail,
                focus=False,
            )
            self.tui_block_id = str(sp.get("block_id") or "")
        except Exception:
            self.stop(failed=False)
            return False

        # Allow the native TUI ~1.5s to connect and subscribe to the session SSE stream
        time.sleep(1.5)
        self.active = True
        return True

    def capture_snapshot(self, tag: str) -> str:
        """Capture current live OpenCode TUI screen via `rex capture` and persist to traces dir."""
        if not self.tui_block_id:
            return ""
        text = self.orch.capture(self.tui_block_id, fmt="text", trim=True)
        out_path = os.path.join(self.tier_trace_dir, f"spotlight_tui_{tag}_capture.txt")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
            self.captures[tag] = out_path
        except OSError:
            pass
        return text

    def stop(self, *, failed: bool = False) -> None:
        # 1. Close ephemeral TUI pane on pass (or keep open on failure for inspection)
        if self.tui_block_id:
            if not (failed and self.keep_open_on_fail):
                try:
                    self.orch.close_block(self.tui_block_id)
                except Exception:
                    pass
                self.tui_block_id = ""

        # 2. ALWAYS terminate `opencode serve` process group so zero orphaned servers ever leak!
        proc = self.serve_proc
        self.serve_proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

        if self._serve_log_fh is not None:
            try:
                self._serve_log_fh.close()
            except OSError:
                pass
            self._serve_log_fh = None

        if self._launcher_dir:
            shutil.rmtree(self._launcher_dir, ignore_errors=True)
            self._launcher_dir = ""
        self.active = False

    def metadata(self) -> dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "server_url": self.server_url,
            "session_id": self.session_id,
            "tui_mode": self.tui_mode,
            "serve_log": self.serve_log_path,
            "captures": dict(self.captures),
            "attached": bool(self.captures),
        }


# ---------------------------------------------------------------------------
# Live Per-Slot Telemetry Event Bus & Native Rex Grid Visualizer (TUI_MODE=grid)
# ---------------------------------------------------------------------------

_GRID_TERMINAL_STATES = frozenset({"PASS", "FAIL", "CANCELLED", "DONE", "ERROR"})
_GRID_ACTIVE_STATES = frozenset({"PREFILL", "THINKING", "STREAMING", "TOOL", "UNITTEST"})


def _atomic_write_json_file(path: str, payload: dict[str, Any]) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    os.replace(tmp, path)


def _append_jsonl_atomic(path: str, record: dict[str, Any]) -> None:
    line = (json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


class GridEventBus:
    """Lightweight per-slot telemetry bus recording replayable `events.jsonl` + atomic header state.

    Handles both 1:1 mappings (`2x2` for c<=4, `2x4` for c<=8) and dynamic FIFO/active slot
    recycling (`c32 -> 4x4` 16 panes) while maintaining exact wave-wide aggregate telemetry across
    all sessions.
    """

    def __init__(
        self,
        trace_dir: str,
        *,
        tier: str,
        concurrency: int,
        rows: int,
        cols: int,
        model_label: str,
        hw_label: str = "DGX Spark GB10 · 128 GB · 273 GB/s",
        rex_session: str = rex_orch.DEFAULT_SESSION,
        window_label: str = "",
        ipc_dir: str = "",
        health_initial: dict[str, Any] | None = None,
    ) -> None:
        self.trace_dir = trace_dir
        self.ipc_dir = ipc_dir or os.path.join(trace_dir, ".grid_ipc")
        os.makedirs(self.trace_dir, exist_ok=True)
        os.makedirs(self.ipc_dir, exist_ok=True)

        self.tier = tier
        self.concurrency = max(1, int(concurrency))
        self.rows = max(1, int(rows))
        self.cols = max(1, int(cols))
        self.num_slots = self.rows * self.cols
        self.model_label = model_label
        self.hw_label = hw_label
        self.rex_session = rex_session
        self.window_label = window_label or f"stress-{tier}-c{self.concurrency}"
        self.events_path = os.path.join(self.trace_dir, "events.jsonl")
        self.meta_path = os.path.join(self.trace_dir, "meta.json")
        self.header_state_path = os.path.join(self.ipc_dir, "header_state.json")

        # Truncate any previous events file in this trace dir so replays start cleanly at t=0
        open(self.events_path, "wb").close()

        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_to_slot: dict[str, int] = {}
        self._slot_owner: list[str | None] = [None] * self.num_slots
        self._slot_bind_count: int = 0
        self._agg_history: list[tuple[float, int]] = []
        self._peak_agg_tps: float = 0.0
        self._total_tokens: int = 0
        self._valid_tools: int = 0
        self._total_tools: int = 0
        self._health_t0: dict[str, Any] = dict(health_initial or {})
        self._health_cur: dict[str, Any] = dict(health_initial or {})
        self._last_header_flush: float = 0.0
        self._done: bool = False
        self._prompts: list[list[str]] = [
            [f"{tier} #{i + 1:02d}", f"{tier} concurrent session slot #{i + 1}"]
            for i in range(self.num_slots)
        ]
        self._write_meta()
        self._flush_header_locked(time.monotonic(), force=True)

    def _rel_t(self, now: float | None = None) -> float:
        return round(max(0.0, (now if now is not None else time.monotonic()) - self._t0), 4)

    def _write_meta(self) -> None:
        meta = {
            "mode": "opencode_stress",
            "tier": self.tier,
            "api_model": self.model_label,
            "model_label": self.model_label,
            "hw_label": self.hw_label,
            "concurrency": self.concurrency,
            "rows": self.rows,
            "cols": self.cols,
            "max_tokens": 0,
            "temperature": 0.0,
            "thinking": True,
            "prompts": self._prompts,
            "rex_session": self.rex_session,
            "window_label": self.window_label,
        }
        _atomic_write_json_file(self.meta_path, meta)

    def register_sessions(self, session_specs: list[tuple[str, str]]) -> None:
        """Register initial wave sessions; pre-bind first `num_slots` directly to grid panes."""
        now = time.monotonic()
        with self._lock:
            for idx, (sess_key, title) in enumerate(session_specs):
                s = self._get_or_create_session_locked(sess_key, title=title, now=now)
                if idx < self.num_slots and self._slot_owner[idx] is None:
                    self._bind_slot_locked(sess_key, idx, now=now, emit_event=True)
                    self._prompts[idx] = [title, f"OpenCode stress session {sess_key}"]
                else:
                    s["state"] = "PENDING"
            self._write_meta()
            self._flush_header_locked(now, force=True)

    def _get_or_create_session_locked(self, sess_key: str, *, title: str = "", now: float) -> dict[str, Any]:
        s = self._sessions.get(sess_key)
        if s is None:
            s = {
                "session": sess_key,
                "title": title or sess_key,
                "state": "PENDING",
                "turn": "",
                "tokens": 0,
                "think_tokens": 0,
                "ans_tokens": 0,
                "tool_count": 0,
                "tps": 0.0,
                "peak_tps": 0.0,
                "ttft_ms": None,
                "recent": [],
                "updated_t": now,
                "finished_t": None,
                "is_cancel_probe": sess_key.startswith("cancel_"),
            }
            self._sessions[sess_key] = s
        elif title:
            s["title"] = title
        return s

    def _bind_slot_locked(self, sess_key: str, slot: int, *, now: float, emit_event: bool) -> None:
        prev = self._slot_owner[slot]
        if prev == sess_key:
            return
        if prev is not None and self._session_to_slot.get(prev) == slot:
            del self._session_to_slot[prev]
        self._slot_owner[slot] = sess_key
        self._session_to_slot[sess_key] = slot
        self._slot_bind_count += 1
        s = self._sessions[sess_key]
        if emit_event:
            _append_jsonl_atomic(self.events_path, {
                "t": self._rel_t(now),
                "ev": "slot_bind",
                "slot": slot,
                "session": sess_key,
                "title": s["title"],
                "turn": s["turn"],
                "st": s["state"],
                "n": s["tokens"],
                "rn": s["think_tokens"],
                "an": s["ans_tokens"],
                "tools": s["tool_count"],
                "tps": round(s["tps"], 2),
                "pk": round(s["peak_tps"], 2),
                "ttft": round(s["ttft_ms"], 1) if s["ttft_ms"] is not None else None,
            })

    def _ensure_slot_locked(self, sess_key: str, *, now: float, prefer_active: bool = False) -> int | None:
        existing = self._session_to_slot.get(sess_key)
        if existing is not None:
            return existing

        # 1. Free slot
        for i, owner in enumerate(self._slot_owner):
            if owner is None:
                self._bind_slot_locked(sess_key, i, now=now, emit_event=True)
                return i

        # 2. Recycle earliest-finished terminal slot (FIFO recycling for c32 -> 16 panes)
        best_term_slot: int | None = None
        best_term_t = float("inf")
        for i, owner in enumerate(self._slot_owner):
            if owner is None:
                continue
            osess = self._sessions.get(owner)
            if osess and osess["state"] in _GRID_TERMINAL_STATES:
                ft = float(osess.get("finished_t") or osess.get("updated_t") or 0.0)
                if ft < best_term_t:
                    best_term_t = ft
                    best_term_slot = i
        if best_term_slot is not None:
            self._bind_slot_locked(sess_key, best_term_slot, now=now, emit_event=True)
            return best_term_slot

        # 3. If incoming session is actively streaming tokens/tools, recycle an idle PENDING/PREFILL (0 tok) slot
        if prefer_active:
            best_idle_slot: int | None = None
            best_idle_t = float("inf")
            for i, owner in enumerate(self._slot_owner):
                if owner is None:
                    continue
                osess = self._sessions.get(owner)
                if osess and osess["state"] in ("PENDING", "PREFILL") and osess["tokens"] == 0:
                    ut = float(osess.get("updated_t") or 0.0)
                    if ut < best_idle_t:
                        best_idle_t = ut
                        best_idle_slot = i
            if best_idle_slot is not None:
                self._bind_slot_locked(sess_key, best_idle_slot, now=now, emit_event=True)
                return best_idle_slot

        return None

    def _flush_header_locked(self, now: float, *, force: bool = False) -> None:
        if not force and (now - self._last_header_flush) < 0.09:
            return
        self._last_header_flush = now
        elapsed = max(0.0, now - self._t0)

        if not self._done:
            self._agg_history.append((now, self._total_tokens))
            cutoff = now - 1.0
            while len(self._agg_history) > 2 and self._agg_history[0][0] < cutoff:
                self._agg_history.pop(0)
            if len(self._agg_history) >= 2 and (now - self._agg_history[0][0]) >= 0.12:
                live_agg = (self._total_tokens - self._agg_history[0][1]) / (now - self._agg_history[0][0])
            else:
                live_agg = sum(
                    s["tps"] for s in self._sessions.values()
                    if s["state"] in _GRID_ACTIVE_STATES
                )
            if self._total_tokens >= 8 and live_agg > self._peak_agg_tps:
                self._peak_agg_tps = live_agg
        else:
            live_agg = (self._total_tokens / elapsed) if elapsed > 0.05 else 0.0

        state_counts: dict[str, int] = {}
        n_pass = 0
        n_fail = 0
        n_canc = 0
        n_active = 0
        for s in self._sessions.values():
            st = s["state"]
            state_counts[st] = state_counts.get(st, 0) + 1
            if s.get("is_cancel_probe"):
                if st == "CANCELLED":
                    n_canc += 1
                continue
            if st == "PASS":
                n_pass += 1
            elif st in ("FAIL", "ERROR"):
                n_fail += 1
            elif st == "CANCELLED":
                n_canc += 1
            elif st in _GRID_ACTIVE_STATES:
                n_active += 1

        h0 = self._health_t0
        hc = self._health_cur
        payload = {
            "tier": self.tier,
            "sessions_total": self.concurrency,
            "grid_slots": self.num_slots,
            "slot_bindings": self._slot_bind_count,
            "live_agg_tps": round(live_agg, 2),
            "peak_agg_tps": round(self._peak_agg_tps, 2),
            "total_tokens": self._total_tokens,
            "elapsed_s": round(elapsed, 2),
            "valid_tools": self._valid_tools,
            "total_tools": self._total_tools,
            "passed": n_pass,
            "failed": n_fail,
            "cancelled": n_canc,
            "active": n_active,
            "done": self._done,
            "state_counts": state_counts,
            "kv_pages_used": int(hc.get("kv_pages_used") or 0),
            "kv_pages_total": int(hc.get("kv_pages_total") or 0),
            "kv_page_tokens": int(hc.get("kv_page_tokens") or 16),
            "df2_steps": max(0, int(hc.get("spec_dflash2_steps") or 0) - int(h0.get("spec_dflash2_steps") or 0)),
            "solo_mtp_steps": max(0, int(hc.get("spec_solo_mtp_steps") or 0) - int(h0.get("spec_solo_mtp_steps") or 0)),
            "suffix_steps": max(0, int(hc.get("spec_suffix_steps") or 0) - int(h0.get("spec_suffix_steps") or 0)),
            "mtp_steps": max(0, int(hc.get("spec_batch_mtp_steps") or 0) - int(h0.get("spec_batch_mtp_steps") or 0)),
            "drafted_tokens": max(0, int(hc.get("spec_drafted_tokens") or 0) - int(h0.get("spec_drafted_tokens") or 0)),
            "accepted_tokens": max(0, int(hc.get("spec_accepted_tokens") or 0) - int(h0.get("spec_accepted_tokens") or 0)),
            "prefix_cache_hits": max(0, int(hc.get("prefix_cache_hits") or 0) - int(h0.get("prefix_cache_hits") or 0)),
            "protected_checkpoints": int(hc.get("protected_prefix_checkpoints") or 0),
            "gpu_allocated_gb": hc.get("gpu_allocated_gb"),
        }
        _atomic_write_json_file(self.header_state_path, payload)

    # ---- Lifecycle & Proxy Event Hooks -------------------------------------

    def on_turn_start(self, sess_key: str, turn_label: str) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            s["turn"] = turn_label
            s["state"] = "PREFILL"
            s["updated_t"] = now
            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=False)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "state",
                    "slot": slot,
                    "session": sess_key,
                    "turn": turn_label,
                    "st": "PREFILL",
                    "n": s["tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                    "msg": f"▶ {turn_label} prefill...",
                })
            self._flush_header_locked(now)

    def on_request_start(self, sess_key: str) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            if s["state"] not in _GRID_TERMINAL_STATES:
                s["state"] = "PREFILL"
            s["updated_t"] = now
            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=False)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "state",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": s["state"],
                    "n": s["tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                })
            self._flush_header_locked(now)

    def on_sse_delta(
        self,
        sess_key: str,
        *,
        reasoning: str = "",
        content: str = "",
        ttft_ms: float | None = None,
    ) -> None:
        if not reasoning and not content:
            return
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            if ttft_ms is not None and s["ttft_ms"] is None:
                s["ttft_ms"] = float(ttft_ms)
            inc = 0
            if reasoning:
                s["state"] = "THINKING"
                s["think_tokens"] += 1
                inc += 1
            if content:
                s["state"] = "STREAMING"
                s["ans_tokens"] += 1
                inc += 1
            s["tokens"] += inc
            self._total_tokens += inc
            s["updated_t"] = now

            recent: list[tuple[float, int]] = s["recent"]
            recent.append((now, s["tokens"]))
            cutoff = now - 1.2
            while len(recent) > 2 and recent[0][0] < cutoff:
                recent.pop(0)
            if len(recent) >= 2 and (now - recent[0][0]) >= 0.08:
                s["tps"] = (s["tokens"] - recent[0][1]) / (now - recent[0][0])
            if s["tokens"] >= 6 and s["tps"] > s["peak_tps"]:
                s["peak_tps"] = s["tps"]

            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=True)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "tok",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": s["state"],
                    "r": reasoning,
                    "c": content,
                    "n": s["tokens"],
                    "rn": s["think_tokens"],
                    "an": s["ans_tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                    "ttft": round(s["ttft_ms"], 1) if s["ttft_ms"] is not None else None,
                })
            self._flush_header_locked(now)

    def on_tool_start(self, sess_key: str, tool_name: str, args_preview: str = "") -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            s["state"] = "TOOL"
            s["tool_count"] += 1
            s["updated_t"] = now
            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=True)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "tool",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": "TOOL",
                    "tool": tool_name,
                    "args": args_preview[:80],
                    "tools": s["tool_count"],
                })
            self._flush_header_locked(now)

    def on_request_done(
        self,
        sess_key: str,
        *,
        completion_tokens: int = 0,
        decode_tok_s: float | None = None,
        valid_tools: int = 0,
        total_tools: int = 0,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            if decode_tok_s is not None and decode_tok_s > 0.0:
                s["tps"] = float(decode_tok_s)
                if s["tps"] > s["peak_tps"]:
                    s["peak_tps"] = s["tps"]
            self._valid_tools += max(0, int(valid_tools))
            self._total_tools += max(0, int(total_tools))
            s["updated_t"] = now
            self._flush_header_locked(now)

    def on_unittest_start(self, sess_key: str) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            s["state"] = "UNITTEST"
            s["updated_t"] = now
            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=True)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "state",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": "UNITTEST",
                    "n": s["tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                    "msg": "Running sandbox unittest...",
                })
            self._flush_header_locked(now, force=True)

    def on_session_complete(
        self,
        sess_key: str,
        *,
        passed: bool,
        unittest_passed: bool = False,
        tool_count: int | None = None,
        msg: str = "",
    ) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            st = "PASS" if passed else "FAIL"
            s["state"] = st
            s["updated_t"] = now
            s["finished_t"] = now
            if tool_count is not None and tool_count > s["tool_count"]:
                s["tool_count"] = int(tool_count)
            slot = self._ensure_slot_locked(sess_key, now=now, prefer_active=False)
            verdict_msg = msg or ("unittest PASS · grade PASS" if passed else f"unittest={'PASS' if unittest_passed else 'FAIL'} · grade FAIL")
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "done",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": st,
                    "n": s["tokens"],
                    "rn": s["think_tokens"],
                    "an": s["ans_tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                    "ttft": round(s["ttft_ms"], 1) if s["ttft_ms"] is not None else None,
                    "msg": verdict_msg,
                })
            self._flush_header_locked(now, force=True)

    def on_session_cancelled(self, sess_key: str) -> None:
        now = time.monotonic()
        with self._lock:
            s = self._get_or_create_session_locked(sess_key, now=now)
            if s["state"] in _GRID_TERMINAL_STATES:
                return
            s["state"] = "CANCELLED"
            s["updated_t"] = now
            s["finished_t"] = now
            slot = self._session_to_slot.get(sess_key)
            if slot is not None:
                _append_jsonl_atomic(self.events_path, {
                    "t": self._rel_t(now),
                    "ev": "done",
                    "slot": slot,
                    "session": sess_key,
                    "turn": s["turn"],
                    "st": "CANCELLED",
                    "n": s["tokens"],
                    "rn": s["think_tokens"],
                    "an": s["ans_tokens"],
                    "tools": s["tool_count"],
                    "tps": round(s["tps"], 2),
                    "pk": round(s["peak_tps"], 2),
                    "msg": "Client cancelled mid-stream",
                })
            self._flush_header_locked(now, force=True)

    def publish_health(self, health: dict[str, Any] | None) -> None:
        if not health:
            return
        now = time.monotonic()
        with self._lock:
            if not self._health_t0:
                self._health_t0 = dict(health)
            self._health_cur = dict(health)
            h0 = self._health_t0
            n_pass = sum(1 for s in self._sessions.values() if not s.get("is_cancel_probe") and s["state"] == "PASS")
            n_fail = sum(1 for s in self._sessions.values() if not s.get("is_cancel_probe") and s["state"] in ("FAIL", "ERROR"))
            _append_jsonl_atomic(self.events_path, {
                "t": self._rel_t(now),
                "ev": "health",
                "gpu_gb": health.get("gpu_allocated_gb"),
                "kv_used": health.get("kv_pages_used"),
                "kv_total": health.get("kv_pages_total"),
                "phits": max(0, int(health.get("prefix_cache_hits") or 0) - int(h0.get("prefix_cache_hits") or 0)),
                "df2": max(0, int(health.get("spec_dflash2_steps") or 0) - int(h0.get("spec_dflash2_steps") or 0)),
                "solo_mtp": max(0, int(health.get("spec_solo_mtp_steps") or 0) - int(h0.get("spec_solo_mtp_steps") or 0)),
                "suffix": max(0, int(health.get("spec_suffix_steps") or 0) - int(h0.get("spec_suffix_steps") or 0)),
                "mtp": max(0, int(health.get("spec_batch_mtp_steps") or 0) - int(h0.get("spec_batch_mtp_steps") or 0)),
                "drafted": max(0, int(health.get("spec_drafted_tokens") or 0) - int(h0.get("spec_drafted_tokens") or 0)),
                "accepted": max(0, int(health.get("spec_accepted_tokens") or 0) - int(h0.get("spec_accepted_tokens") or 0)),
                "total_tokens": self._total_tokens,
                "valid_tools": self._valid_tools,
                "passed": n_pass,
                "failed": n_fail,
            })
            self._flush_header_locked(now, force=True)

    def finalize(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._done = True
            self._flush_header_locked(now, force=True)
            elapsed = max(0.01, now - self._t0)
            n_pass = sum(1 for s in self._sessions.values() if not s.get("is_cancel_probe") and s["state"] == "PASS")
            n_fail = sum(1 for s in self._sessions.values() if not s.get("is_cancel_probe") and s["state"] in ("FAIL", "ERROR"))
            summary = {
                "tier": self.tier,
                "concurrency": self.concurrency,
                "rows": self.rows,
                "cols": self.cols,
                "grid_slots": self.num_slots,
                "slot_bindings": self._slot_bind_count,
                "total_tokens": self._total_tokens,
                "elapsed_s": round(elapsed, 3),
                "wall_avg_tps": round(self._total_tokens / elapsed, 2),
                "peak_agg_tps": round(self._peak_agg_tps, 2),
                "valid_tools": self._valid_tools,
                "total_tools": self._total_tools,
                "passed": n_pass,
                "failed": n_fail,
                "events_file": self.events_path,
                "meta_file": self.meta_path,
            }
            _atomic_write_json_file(os.path.join(self.trace_dir, "summary.json"), summary)
            return summary

    def slot_owner_snapshot(self) -> list[str | None]:
        with self._lock:
            return list(self._slot_owner)


class GridWaveVisualizer:
    """Atomic 1-RPC Native Rex Multi-Pane Grid window for one concurrent `opencode-stress` wave."""

    def __init__(
        self,
        orch: rex_orch.RexOrchestrator,
        bus: GridEventBus,
        *,
        keep_open_on_fail: bool = True,
    ) -> None:
        self.orch = orch
        self.bus = bus
        self.keep_open_on_fail = keep_open_on_fail
        self.session_id: str = ""
        self.window_id: str = ""
        self.block_ids: list[str] = []
        self.header_capture_path: str = ""
        self.active: bool = False

    def start(self) -> bool:
        rex_orch_py = os.path.join(_SCRIPT_DIR, "rex_orch.py")
        header_cmd = [
            sys.executable,
            rex_orch_py,
            "grid-header",
            "--run-dir",
            self.bus.trace_dir,
            "--ipc-dir",
            self.bus.ipc_dir,
        ]
        pane_specs: list[tuple[str, list[str]]] = []
        for idx in range(self.bus.num_slots):
            title = self.bus._prompts[idx][0] if idx < len(self.bus._prompts) else f"slot-{idx + 1:02d}"
            lbl = f"#{idx + 1:02d} {title[:18]}"
            cmd = [
                sys.executable,
                rex_orch_py,
                "grid-pane",
                "--run-dir",
                self.bus.trace_dir,
                "--slot",
                str(idx),
                "--ipc-dir",
                self.bus.ipc_dir,
            ]
            pane_specs.append((lbl, cmd))

        try:
            res = self.orch.create_grid_window(
                window_label=self.bus.window_label,
                rows=self.bus.rows,
                cols=self.bus.cols,
                header_cmd=header_cmd,
                pane_specs=pane_specs,
                header_label=f"Sparkles {self.bus.tier.upper()} c{self.bus.concurrency}",
                header_ratio=0.09,
                focus=True,
            )
            self.session_id = str(res.get("session_id") or "")
            self.window_id = str(res.get("window_id") or "")
            self.block_ids = list(res.get("block_ids") or [])
        except Exception:
            return False

        # Wait briefly for panes to report ready so initial frames render before requests fire
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            ready = sum(
                1 for i in range(self.bus.num_slots)
                if os.path.exists(os.path.join(self.bus.ipc_dir, f"pane_{i:02d}.ready"))
            )
            if ready == self.bus.num_slots and os.path.exists(os.path.join(self.bus.ipc_dir, "header.ready")):
                break
            time.sleep(0.05)

        self.active = True
        return True

    def capture_header(self) -> str:
        if not self.block_ids:
            return ""
        text = self.orch.capture(self.block_ids[0], fmt="text", trim=True)
        out_path = os.path.join(self.bus.trace_dir, "grid_header_capture.txt")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(text)
            self.header_capture_path = out_path
        except OSError:
            pass
        return text

    def stop(self, *, failed: bool = False) -> None:
        if not self.active:
            return
        self.active = False
        if failed and self.keep_open_on_fail:
            print(
                f"[opencode-stress] Preserved Rex grid window '{self.bus.window_label}' ({self.window_id}) "
                f"in session '{self.orch.session}' for failure inspection (attach via: rex attach {self.orch.session})",
                file=sys.stderr,
            )
            return

        stop_path = os.path.join(self.bus.ipc_dir, "stop.flag")
        try:
            with open(stop_path, "w", encoding="utf-8") as sf:
                sf.write("stop\n")
        except OSError:
            pass
        time.sleep(0.3)
        if self.window_id:
            try:
                self.orch.close_grid_window(
                    self.window_id,
                    session_id=self.session_id or None,
                    return_to_overview=True,
                )
            except Exception:
                pass
        shutil.rmtree(self.bus.ipc_dir, ignore_errors=True)

    def metadata(self) -> dict[str, Any]:
        return {
            "window_label": self.bus.window_label,
            "window_id": self.window_id,
            "rows": self.bus.rows,
            "cols": self.bus.cols,
            "blocks": len(self.block_ids),
            "events_file": self.bus.events_path,
            "meta_file": self.bus.meta_path,
            "header_capture": self.header_capture_path,
        }


def _health_delta(
    health_before: dict[str, Any] | None,
    health_after: dict[str, Any] | None,
    key: str,
) -> int | None:
    if not health_before or not health_after:
        return None
    if key not in health_before and key not in health_after:
        return None
    return int(health_after.get(key) or 0) - int(health_before.get(key) or 0)


def compute_spec_cache_breakdown(
    health_before: dict[str, Any] | None,
    health_after: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute per-tier or run-level speculative tier (block-spec / solo-MTP / suffix / batch-MTP) & 2Q cache deltas."""
    df2_steps = _health_delta(health_before, health_after, "spec_dflash2_steps")
    solo_mtp_steps = _health_delta(health_before, health_after, "spec_solo_mtp_steps")
    suffix_steps = _health_delta(health_before, health_after, "spec_suffix_steps")
    mtp_steps = _health_delta(health_before, health_after, "spec_batch_mtp_steps")
    drafted = _health_delta(health_before, health_after, "spec_drafted_tokens")
    accepted = _health_delta(health_before, health_after, "spec_accepted_tokens")
    prot_delta = _health_delta(health_before, health_after, "protected_prefix_checkpoints")
    phits_delta = _health_delta(health_before, health_after, "prefix_cache_hits")
    vhits_delta = _health_delta(health_before, health_after, "visible_cache_hits")
    ahits_delta = _health_delta(health_before, health_after, "slot_affinity_hits")
    chits_delta = _health_delta(health_before, health_after, "prefix_coalesce_hits")
    ctoks_delta = _health_delta(health_before, health_after, "total_cached_tokens")

    any_step_metric = any(
        v is not None for v in (df2_steps, solo_mtp_steps, suffix_steps, mtp_steps)
    )
    tot_steps = (
        (df2_steps or 0)
        + (solo_mtp_steps or 0)
        + (suffix_steps or 0)
        + (mtp_steps or 0)
    )
    if drafted is not None and accepted is not None:
        accept_rate_pct: float | None = round(100.0 * accepted / drafted, 2) if drafted > 0 else 0.0
    else:
        accept_rate_pct = None
    if accepted is not None and any_step_metric:
        avg_acc_per_step: float | None = round(accepted / tot_steps, 2) if tot_steps > 0 else 0.0
    else:
        avg_acc_per_step = None

    h = health_after or health_before or {}
    kv_mode = "nvfp4" if h.get("kv_nvfp4") else ("fp8" if h.get("kv_fp8") else "bf16")
    return {
        "spec_dflash2_steps_delta": df2_steps,
        "spec_solo_mtp_steps_delta": solo_mtp_steps,
        "spec_suffix_steps_delta": suffix_steps,
        "spec_batch_mtp_steps_delta": mtp_steps,
        "spec_total_steps_delta": tot_steps if any_step_metric else None,
        "spec_drafted_tokens_delta": drafted,
        "spec_accepted_tokens_delta": accepted,
        "spec_accept_rate_pct": accept_rate_pct,
        "spec_avg_accepted_per_step": avg_acc_per_step,
        "protected_prefix_checkpoints_before": (
            int(health_before.get("protected_prefix_checkpoints") or 0) if health_before else None
        ),
        "protected_prefix_checkpoints_after": (
            int(health_after.get("protected_prefix_checkpoints") or 0) if health_after else None
        ),
        "protected_prefix_checkpoints_delta": prot_delta,
        "prefix_checkpoints_after": (
            int(health_after.get("prefix_checkpoints") or 0) if health_after else None
        ),
        "prefix_cache_hits_delta": phits_delta,
        "visible_cache_hits_delta": vhits_delta,
        "slot_affinity_hits_delta": ahits_delta,
        "prefix_coalesce_hits_delta": chits_delta,
        "total_cached_tokens_delta": ctoks_delta,
        "kv_mode": kv_mode if h else None,
        "kv_nvfp4": bool(h.get("kv_nvfp4")) if h else None,
        "gdn_state_bf16": bool(h.get("gdn_state_bf16")) if h else None,
        "dflash2_enabled": bool(h.get("dflash2")) if h else None,
        "dspark_enabled": bool(h.get("dspark")) if h else None,
        "mtp_enabled": bool(h.get("mtp_enabled") or h.get("batch_mtp")) if h else None,
        "batch_mtp_enabled": bool(h.get("batch_mtp")) if h else None,
    }


def _format_spec_progress_str(tsum: dict[str, Any]) -> str:
    """Format accurate backend-agnostic speculative step summary for progress logs."""
    df2 = tsum.get("spec_dflash2_steps_delta")
    solo_mtp = tsum.get("spec_solo_mtp_steps_delta")
    suffix = tsum.get("spec_suffix_steps_delta")
    batch_mtp = tsum.get("spec_batch_mtp_steps_delta")
    if all(v is None for v in (df2, solo_mtp, suffix, batch_mtp)):
        return ""

    bd = tsum.get("spec_cache_breakdown") or {}
    has_dflash2 = bool(bd.get("dflash2_enabled"))
    has_dspark = bool(bd.get("dspark_enabled"))
    has_mtp = bool(bd.get("mtp_enabled") or bd.get("batch_mtp_enabled"))

    parts: list[str] = []
    if has_dflash2 or (not has_dspark and (df2 or 0) > 0):
        parts.append(f"df2={df2}")
    elif has_dspark:
        parts.append(f"dspark={df2}")

    if (solo_mtp or 0) > 0 or (not has_dflash2 and not has_dspark and solo_mtp is not None and has_mtp):
        parts.append(f"solo_mtp={solo_mtp}")
    if (suffix or 0) > 0:
        parts.append(f"suffix={suffix}")
    if batch_mtp is not None and ((batch_mtp or 0) > 0 or has_mtp or not parts):
        mtp_lbl = "bmtp" if ((solo_mtp or 0) > 0 or (not has_dflash2 and not has_dspark and has_mtp)) else "mtp1"
        parts.append(f"{mtp_lbl}={batch_mtp}")

    if not parts:
        parts.append(f"spec={tsum.get('spec_total_steps_delta', 0)}")

    avg_acc = tsum.get("spec_avg_accepted_per_step")
    avg_s = f" ({avg_acc:.2f}/step)" if isinstance(avg_acc, (int, float)) else ""
    return (
        f" · {' '.join(parts)} "
        f"acc={tsum.get('spec_accepted_tokens_delta')}/{tsum.get('spec_drafted_tokens_delta')}{avg_s} "
        f"prot={tsum.get('protected_prefix_checkpoints_after')} phits={tsum.get('prefix_cache_hits_delta')}"
    )


def run_tier(
    tier: str,
    concurrency: int,
    ctx_limit: int,
    seed: int,
    oc_bin: str,
    proxy: TelemetryProxy,
    origin_url: str,
    model_id: str,
    traces_root: str,
    cancel_count: int,
    base_timeout_s: float,
    server_pid: int,
    *,
    state_dir: str | None = None,
    progress: ProgressLogger | None = None,
    orch: rex_orch.RexOrchestrator | None = None,
    watch_tui: bool = False,
    tui_mode: str = "grid",
    keep_open_on_fail: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one complete stress tier (all concurrent tasks + Turn 2 + cancel probes)."""
    tier_trace_dir = os.path.join(traces_root, tier)
    os.makedirs(tier_trace_dir, exist_ok=True)

    # Scale per-turn timeout reasonably for massive prefill tiers
    tier_timeout_s = {
        "burst": max(base_timeout_s, 180.0),
        "128k": max(base_timeout_s, 420.0),
        "256k": max(base_timeout_s, 600.0),
        "1m": max(base_timeout_s, 1200.0),
    }[tier]

    health_before = probe_sparkles_health(origin_url)
    proc_before = read_proc_metrics(server_pid)
    proxy.reset_records()

    # Build isolated sandboxes up front so all sessions launch in a true simultaneous wave
    tasks: list[SandboxTask] = [
        create_task(tier=tier, idx=i, base_seed=seed, mixed_temperature=(tier == "burst"))
        for i in range(concurrency)
    ]
    all_canaries = [t.canary_token for t in tasks]
    api_base_v1 = f"{proxy.base_url}/v1"

    # Always record a replayable per-wave GridEventBus (`events.jsonl` + `meta.json`) in tier_trace_dir
    grid_dims = rex_orch.select_grid_dimensions(concurrency, tier=tier)
    bus_rows, bus_cols = grid_dims if grid_dims is not None else (1, 1)
    event_bus = GridEventBus(
        tier_trace_dir,
        tier=tier,
        concurrency=concurrency,
        rows=bus_rows,
        cols=bus_cols,
        model_label=model_id,
        rex_session=(orch.session if orch is not None else rex_orch.DEFAULT_SESSION),
        window_label=f"stress-{tier}-c{concurrency}",
        health_initial=health_before,
    )
    event_bus.register_sessions([(t.task_id, t.task_id) for t in tasks])
    proxy.set_event_bus(event_bus)

    peak_gpu_gb = float((health_before or {}).get("gpu_allocated_gb") or 0.0)
    peak_rss_mb = float((proc_before or {}).get("rss_mb") or 0.0)
    monitor_stop = threading.Event()

    def _monitor_loop() -> None:
        nonlocal peak_gpu_gb, peak_rss_mb
        while not monitor_stop.is_set():
            h = probe_sparkles_health(origin_url)
            if h:
                peak_gpu_gb = max(peak_gpu_gb, float(h.get("gpu_allocated_gb") or 0.0))
                event_bus.publish_health(h)
            pm = read_proc_metrics(server_pid)
            if pm:
                peak_rss_mb = max(peak_rss_mb, float(pm.get("rss_mb") or 0.0))
            monitor_stop.wait(1.0)

    mon_thread = threading.Thread(target=_monitor_loop, daemon=True)
    mon_thread.start()

    tier_t0 = time.monotonic()
    session_traces: list[dict[str, Any]] = []
    cancel_results: list[dict[str, Any]] = []

    # Visual mode selection:
    # - `tui_mode == "grid"` + multi-session (`c > 1`): atomic 1-RPC Native Rex Multi-Pane Grid (`2x2`/`2x4`/`4x4`)
    # - `tui_mode == "grid"` + `c == 1` (`1m c1`): seamlessly uses existing single-session native OpenCode spotlight TUI
    # - `tui_mode in ("full", "compact", "mini")`: uses native OpenCode spotlight TUI
    grid_vis: GridWaveVisualizer | None = None
    grid_meta: dict[str, Any] | None = None
    spotlight: SpotlightSession | None = None
    spotlight_meta: dict[str, Any] | None = None

    use_grid_tui = bool(watch_tui and orch is not None and tui_mode == "grid" and grid_dims is not None)
    if use_grid_tui and orch is not None:
        cand_grid = GridWaveVisualizer(orch=orch, bus=event_bus, keep_open_on_fail=keep_open_on_fail)
        if cand_grid.start():
            grid_vis = cand_grid
            if progress is not None:
                progress.emit(
                    f"=== [{tier}] native Rex GRID attached · {bus_rows}x{bus_cols} ({bus_rows * bus_cols + 1} panes) "
                    f"· window={event_bus.window_label} · replay={tier_trace_dir} ==="
                )
        elif progress is not None:
            progress.emit(
                f"=== [{tier}] WARNING: native Rex grid window failed to open; falling back to headless ==="
            )
    elif watch_tui and orch is not None and progress is not None and progress.window_id and tasks:
        sp_task = tasks[0]
        sp_api_v1 = f"{proxy.base_url}/s/{urllib.parse.quote(sp_task.task_id, safe='')}/v1"
        _write_opencode_config(sp_task.workdir, sp_api_v1, model_id, ctx_limit=ctx_limit)
        eff_sp_mode = "full" if tui_mode == "grid" else tui_mode
        cand_sp = SpotlightSession(
            oc_bin=oc_bin,
            task=sp_task,
            tier_trace_dir=tier_trace_dir,
            orch=orch,
            window_id=progress.window_id,
            anchor_block_id=progress.block_id,
            tui_mode=eff_sp_mode,
            keep_open_on_fail=keep_open_on_fail,
        )
        if cand_sp.start():
            spotlight = cand_sp
            progress.emit(
                f"=== [{tier}] spotlight LIVE TUI attached · {sp_task.task_id} · "
                f"server={spotlight.server_url} · session={spotlight.session_id or 'auto'} · mode={eff_sp_mode} ==="
            )
        else:
            progress.emit(
                f"=== [{tier}] WARNING: spotlight opencode serve failed to start; falling back to headless ==="
            )

    def _execute_one(task: SandboxTask) -> dict[str, Any]:
        is_spotlight = (spotlight is not None and spotlight.active and task.task_id == spotlight.task.task_id)
        model_key = f"{model_id}-stoch" if task.temperature > 0.0 else model_id
        task_api_v1 = f"{proxy.base_url}/s/{urllib.parse.quote(task.task_id, safe='')}/v1"
        if not is_spotlight:
            _write_opencode_config(task.workdir, task_api_v1, model_id, ctx_limit=ctx_limit)

        midrun_stop = threading.Event()
        midrun_thread: threading.Thread | None = None
        if is_spotlight and spotlight is not None:
            def _midrun_capture() -> None:
                if not midrun_stop.wait(4.5):
                    spotlight.capture_snapshot("midrun")

            midrun_thread = threading.Thread(target=_midrun_capture, daemon=True)
            midrun_thread.start()

        event_bus.on_turn_start(task.task_id, "T1")
        try:
            t1 = run_opencode_turn(
                oc_bin=oc_bin,
                workdir=task.workdir,
                prompt=task.turn1_prompt,
                model_key=model_key,
                title=f"{task.task_id}-t1",
                session_id=(spotlight.session_id if (is_spotlight and spotlight is not None) else None),
                timeout_s=tier_timeout_s,
                server_url=(spotlight.server_url if (is_spotlight and spotlight is not None) else None),
                opencode_password=(spotlight.password if (is_spotlight and spotlight is not None) else None),
            )
        finally:
            midrun_stop.set()
            if midrun_thread is not None:
                midrun_thread.join(timeout=2.0)

        if progress is not None:
            progress.emit(format_turn_progress_line(task.task_id, "T1", t1, spotlight=is_spotlight))
        if is_spotlight and spotlight is not None:
            time.sleep(0.4)
            spotlight.capture_snapshot("turn1")

        t2: dict[str, Any] | None = None
        if t1.get("session_id") and t1.get("returncode") == 0:
            event_bus.on_turn_start(task.task_id, "T2")
            t2 = run_opencode_turn(
                oc_bin=oc_bin,
                workdir=task.workdir,
                prompt=task.turn2_prompt,
                model_key=model_key,
                title=f"{task.task_id}-t2",
                session_id=t1["session_id"],
                timeout_s=tier_timeout_s,
                server_url=(spotlight.server_url if (is_spotlight and spotlight is not None) else None),
                opencode_password=(spotlight.password if (is_spotlight and spotlight is not None) else None),
            )

        if is_spotlight and spotlight is not None:
            time.sleep(0.4)
            spotlight.capture_snapshot("final")

        event_bus.on_unittest_start(task.task_id)
        other_canaries = [c for c in all_canaries if c != task.canary_token]
        grader = grade_sandbox_session(task, t1, t2, other_canaries=other_canaries, require_turn2=True)
        event_bus.on_session_complete(
            task.task_id,
            passed=bool(grader.get("passed")),
            unittest_passed=bool(grader.get("unittest_passed")),
            tool_count=int(grader.get("tool_count") or 0),
        )

        if progress is not None:
            progress.emit(format_turn_progress_line(task.task_id, "T2", t2, spotlight=is_spotlight, grader=grader))

        # Strip mega-prompt text from saved trace so traces stay crisp & readable while lossless on outputs/events
        trace = {
            "task_id": task.task_id,
            "tier": task.tier,
            "archetype": task.archetype,
            "session_index": task.session_index,
            "seed": task.seed,
            "temperature": task.temperature,
            "canary_token": task.canary_token,
            "spotlight": is_spotlight,
            "estimated_context_tokens": task.estimated_context_tokens,
            "target_source_files": task.target_source_files,
            "metadata": task.metadata,
            "turn1": {k: v for k, v in t1.items() if k != "cmd"},
            "turn2": ({k: v for k, v in t2.items() if k != "cmd"} if t2 is not None else None),
            "grader": grader,
        }
        trace_path = os.path.join(tier_trace_dir, f"{task.task_id}.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, indent=2)
        trace["trace_file"] = trace_path
        return trace

    wave_exc: BaseException | None = None
    proxy_drain_info: dict[str, Any] = {
        "quiescent": True,
        "wait_s": 0.0,
        "inflight_after_drain": 0,
    }
    health_dashboard_capture_path: str | None = None
    try:
        effective_cancels = cancel_count if tier == "burst" else 0
        total_workers = concurrency + effective_cancels
        with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as ex:
            task_futs = [ex.submit(_execute_one, t) for t in tasks]
            cancel_futs = [
                ex.submit(
                    run_cancel_probe,
                    oc_bin,
                    f"{proxy.base_url}/s/cancel_{ci:02d}/v1",
                    model_id,
                    ctx_limit,
                    ci,
                    1.0 + 0.3 * (ci % 3),
                )
                for ci in range(effective_cancels)
            ]
            for fut in task_futs:
                session_traces.append(fut.result())
            for cfut in cancel_futs:
                cres = cfut.result()
                cancel_results.append(cres)
                event_bus.on_session_cancelled(f"cancel_{cres['probe_idx']:02d}")
    except BaseException as exc:
        wave_exc = exc
        raise
    finally:
        monitor_stop.set()
        mon_thread.join(timeout=2.0)
        # Exp 10-B1: Explicit bounded drain barrier BEFORE tearing down spotlight `opencode serve`
        # so any late background title-gen/compaction SSE request completes cleanly with zero races!
        drain_t0 = time.monotonic()
        drained_ok = proxy.wait_quiescent(timeout_s=5.0)
        proxy_drain_info = {
            "quiescent": drained_ok,
            "wait_s": round(time.monotonic() - drain_t0, 3),
            "inflight_after_drain": proxy.inflight_count,
        }
        proxy.set_event_bus(None)
        event_bus.finalize()
        wave_failed = (
            wave_exc is not None
            or len(session_traces) != len(tasks)
            or any(not tr.get("grader", {}).get("passed") for tr in session_traces)
        )
        if grid_vis is not None:
            grid_vis.capture_header()
            grid_meta = grid_vis.metadata()
            grid_vis.stop(failed=wave_failed)
        else:
            shutil.rmtree(event_bus.ipc_dir, ignore_errors=True)
        if spotlight is not None:
            if wave_failed and "final" not in spotlight.captures:
                spotlight.capture_snapshot("fail")
            spotlight_meta = spotlight.metadata()
            spotlight.stop(failed=wave_failed)
        # Immediately clean up all temp sandboxes (especially critical for 1M mega-repos!)
        for t in tasks:
            t.cleanup()

    tier_elapsed_s = round(time.monotonic() - tier_t0, 3)

    # Brief settle window for server to finalize disconnected cancel slots before reading /health
    health_after = probe_sparkles_health(origin_url)
    for _ in range(20):
        if health_after is None or (
            health_after.get("active_slots", 0) == 0 and health_after.get("waiting_requests", 0) == 0
        ):
            break
        time.sleep(0.25)
        health_after = probe_sparkles_health(origin_url)

    # Capture live upgraded Rex `/health` dashboard pane while sparkles_server is up & updated
    if orch is not None and state_dir:
        try:
            rst = rex_orch.load_rex_state(state_dir) or {}
            h_bid = str(rst.get("health_block_id") or "")
            if h_bid:
                # Allow 1.6s so watch-health (1.5s cadence) refreshes with final wave counters
                time.sleep(1.6)
                cap_txt = orch.capture(h_bid, fmt="text", trim=True)
                if cap_txt.strip():
                    cap_path = os.path.join(tier_trace_dir, "health_dashboard_capture.txt")
                    with open(cap_path, "w", encoding="utf-8") as cf:
                        cf.write(cap_txt)
                    health_dashboard_capture_path = cap_path
        except Exception:
            pass

    # Final barrier before snapshotting wire records (ensures any post-spotlight socket is committed)
    proxy.wait_quiescent(timeout_s=2.0, quiet_s=0.05)

    proc_after = read_proc_metrics(server_pid)
    wire_records = proxy.snapshot_records()

    # Aggregate wire telemetry
    http_5xx = sum(1 for r in wire_records if r.get("http_5xx"))
    wire_sse_errors = sum(len(r.get("sse_framing_errors") or []) for r in wire_records if not r.get("aborted_by_client"))
    wire_sse_error_samples = [
        {
            "request_seq": r.get("request_seq"),
            "method": r.get("method"),
            "path": r.get("path"),
            "status": r.get("status"),
            "is_sse": bool(r.get("is_sse")),
            "saw_done": bool(r.get("saw_done")),
            "chunks_observed": int(r.get("chunks_observed") or 0),
            "prompt_tokens": int(r.get("prompt_tokens") or 0),
            "completion_tokens": int(r.get("completion_tokens") or 0),
            "ttft_s": r.get("ttft_s"),
            "total_s": r.get("total_s"),
            "finish_reason": r.get("finish_reason"),
            "aborted_by_client": bool(r.get("aborted_by_client")),
            "errors": list(r.get("sse_framing_errors") or [])[:4],
        }
        for r in wire_records
        if (r.get("sse_framing_errors") and not r.get("aborted_by_client"))
    ][:8]
    wire_tool_errors = sum(len(r.get("tool_call_parse_errors") or []) for r in wire_records if not r.get("aborted_by_client"))
    sdk_parse_errors = sum(
        len((tr.get("turn1") or {}).get("sdk_parse_errors") or [])
        + len((tr.get("turn2") or {}).get("sdk_parse_errors") or [])
        for tr in session_traces
    )
    total_parse_errors = wire_sse_errors + wire_tool_errors + sdk_parse_errors

    ttft_vals = [float(r["ttft_s"]) for r in wire_records if r.get("ttft_s") is not None and not r.get("aborted_by_client")]
    dec_tok_s_vals = [float(r["decode_tok_s"]) for r in wire_records if r.get("decode_tok_s") is not None]
    total_comp_tokens = sum(int(r.get("completion_tokens") or 0) for r in wire_records)
    total_prompt_tokens = sum(int(r.get("prompt_tokens") or 0) for r in wire_records)
    max_prompt_tokens = max((int(r.get("prompt_tokens") or 0) for r in wire_records), default=0)
    aggregate_tok_s = round(total_comp_tokens / tier_elapsed_s, 2) if tier_elapsed_s > 0 else 0.0

    # Aggregate grader & session telemetry
    n_sess = len(session_traces)
    n_passed = sum(1 for tr in session_traces if tr["grader"]["passed"])
    n_unittest = sum(1 for tr in session_traces if tr["grader"]["unittest_passed"])
    n_tests_unmod = sum(1 for tr in session_traces if tr["grader"]["tests_unmodified"])
    n_leaks = sum(len(tr["grader"]["leaked_canaries"]) for tr in session_traces)
    t2_cache_reads = [int(tr["grader"]["turn2_cache_read"]) for tr in session_traces]
    t2_cache_hits = sum(1 for v in t2_cache_reads if v > 0)

    total_tool_calls = sum(int(tr["grader"]["tool_count"]) for tr in session_traces)
    valid_tool_calls = max(0, total_tool_calls - wire_tool_errors)
    tool_call_success_rate = round(valid_tool_calls / total_tool_calls, 4) if total_tool_calls > 0 else 0.0

    # Per-tier KV / slot cleanliness
    active_slots_after = int((health_after or {}).get("active_slots", 0))
    waiting_after = int((health_after or {}).get("waiting_requests", 0))
    kv_used_after = int((health_after or {}).get("kv_pages_used", 0))
    kv_total = int((health_after or {}).get("kv_pages_total", 0))
    idle_warm_after = int((health_after or {}).get("idle_warm_slots", 0))
    ckpts_after = int((health_after or {}).get("prefix_checkpoints", 0))
    kv_leaked_pages = (
        kv_used_after
        if (health_after is not None and active_slots_after == 0 and idle_warm_after == 0 and ckpts_after == 0)
        else max(0, kv_used_after - kv_total)
    )

    spec_cache = compute_spec_cache_breakdown(health_before, health_after)

    tier_summary = {
        "tier": tier,
        "concurrency": concurrency,
        "ctx_limit": ctx_limit,
        "elapsed_s": tier_elapsed_s,
        "sessions_total": n_sess,
        "sessions_passed": n_passed,
        "task_pass_rate": round(n_passed / n_sess, 4) if n_sess else 0.0,
        "unittest_passed": n_unittest,
        "unittest_pass_rate": round(n_unittest / n_sess, 4) if n_sess else 0.0,
        "tests_unmodified_count": n_tests_unmod,
        "tool_calls_total": total_tool_calls,
        "tool_calls_valid": valid_tool_calls,
        "tool_call_success_rate": tool_call_success_rate,
        "avg_tools_per_session": round(total_tool_calls / n_sess, 2) if n_sess else 0.0,
        "http_5xx": http_5xx,
        "wire_sse_errors": wire_sse_errors,
        "wire_sse_error_samples": wire_sse_error_samples,
        "wire_tool_parse_errors": wire_tool_errors,
        "sdk_parse_errors": sdk_parse_errors,
        "parse_errors": total_parse_errors,
        "cross_session_leaks": n_leaks,
        "turn2_cache_hits": t2_cache_hits,
        "turn2_cache_read_min": min(t2_cache_reads) if t2_cache_reads else 0,
        "turn2_cache_read_avg": round(statistics.mean(t2_cache_reads), 1) if t2_cache_reads else 0.0,
        "wire_requests_total": len(wire_records),
        "total_prompt_tokens": total_prompt_tokens,
        "max_prompt_tokens": max_prompt_tokens,
        "total_completion_tokens": total_comp_tokens,
        "ttft_p50_s": _percentile(ttft_vals, 50.0),
        "ttft_p95_s": _percentile(ttft_vals, 95.0),
        "decode_tok_s_avg": round(statistics.mean(dec_tok_s_vals), 2) if dec_tok_s_vals else None,
        "aggregate_tok_s": aggregate_tok_s,
        "peak_gpu_gb": round(peak_gpu_gb, 3),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "cancel_probes_total": len(cancel_results),
        "cancel_probes": cancel_results,
        "proxy_drain": proxy_drain_info,
        "health_before": health_before,
        "health_after": health_after,
        "active_slots_after": active_slots_after,
        "waiting_requests_after": waiting_after,
        "kv_pages_used_after": kv_used_after,
        "kv_pages_total": kv_total,
        "kv_leaked_pages": kv_leaked_pages,
        "proc_before": proc_before,
        "proc_after": proc_after,
        "spec_dflash2_steps_delta": spec_cache["spec_dflash2_steps_delta"],
        "spec_solo_mtp_steps_delta": spec_cache["spec_solo_mtp_steps_delta"],
        "spec_suffix_steps_delta": spec_cache["spec_suffix_steps_delta"],
        "spec_batch_mtp_steps_delta": spec_cache["spec_batch_mtp_steps_delta"],
        "spec_total_steps_delta": spec_cache["spec_total_steps_delta"],
        "spec_drafted_tokens_delta": spec_cache["spec_drafted_tokens_delta"],
        "spec_accepted_tokens_delta": spec_cache["spec_accepted_tokens_delta"],
        "spec_accept_rate_pct": spec_cache["spec_accept_rate_pct"],
        "spec_avg_accepted_per_step": spec_cache["spec_avg_accepted_per_step"],
        "protected_prefix_checkpoints_before": spec_cache["protected_prefix_checkpoints_before"],
        "protected_prefix_checkpoints_after": spec_cache["protected_prefix_checkpoints_after"],
        "protected_prefix_checkpoints_delta": spec_cache["protected_prefix_checkpoints_delta"],
        "prefix_cache_hits_delta": spec_cache["prefix_cache_hits_delta"],
        "spec_cache_breakdown": spec_cache,
        "spotlight": spotlight_meta,
        "grid_visualizer": grid_meta,
        "events_file": event_bus.events_path,
        "health_dashboard_capture": health_dashboard_capture_path,
    }
    return tier_summary, session_traces


# ---------------------------------------------------------------------------
# Hard Pass/Fail Gate Evaluation
# ---------------------------------------------------------------------------

def evaluate_gate(
    tier_summaries: dict[str, dict[str, Any]],
    health_final: dict[str, Any] | None,
    proc_initial: dict[str, Any] | None,
    proc_final: dict[str, Any] | None,
) -> dict[str, Any]:
    http_5xx_total = sum(int(s["http_5xx"]) for s in tier_summaries.values())
    parse_errors_total = sum(int(s["parse_errors"]) for s in tier_summaries.values())
    leaks_total = sum(int(s["cross_session_leaks"]) for s in tier_summaries.values())
    sessions_total = sum(int(s["sessions_total"]) for s in tier_summaries.values())
    sessions_passed = sum(int(s["sessions_passed"]) for s in tier_summaries.values())
    unittests_passed = sum(int(s["unittest_passed"]) for s in tier_summaries.values())
    t2_cache_hits = sum(int(s["turn2_cache_hits"]) for s in tier_summaries.values())
    kv_leaked_total = sum(int(s["kv_leaked_pages"]) for s in tier_summaries.values())

    active_slots_final = int((health_final or {}).get("active_slots", 0))
    waiting_final = int((health_final or {}).get("waiting_requests", 0))

    fd_delta: int | None = None
    fd_leak_ok = True
    if proc_initial and proc_final and proc_initial.get("fd_count", -1) >= 0 and proc_final.get("fd_count", -1) >= 0:
        fd_delta = int(proc_final["fd_count"]) - int(proc_initial["fd_count"])
        fd_leak_ok = fd_delta <= 2

    checks = {
        "zero_http_5xx": http_5xx_total == 0,
        "zero_parse_errors": parse_errors_total == 0,
        "zero_cross_session_leaks": leaks_total == 0,
        "all_sessions_passed": (sessions_total > 0 and sessions_passed == sessions_total),
        "all_unittests_passed": (sessions_total > 0 and unittests_passed == sessions_total),
        "all_turn2_cache_hits": (sessions_total > 0 and t2_cache_hits == sessions_total),
        "active_slots_zero_after_run": active_slots_final == 0 and waiting_final == 0,
        "zero_kv_page_leaks": kv_leaked_total == 0,
        "zero_fd_leaks": fd_leak_ok,
    }
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "totals": {
            "sessions_total": sessions_total,
            "sessions_passed": sessions_passed,
            "unittests_passed": unittests_passed,
            "http_5xx": http_5xx_total,
            "parse_errors": parse_errors_total,
            "cross_session_leaks": leaks_total,
            "turn2_cache_hits": t2_cache_hits,
            "kv_leaked_pages": kv_leaked_total,
            "active_slots_final": active_slots_final,
            "fd_delta": fd_delta,
        },
    }


# ---------------------------------------------------------------------------
# Baseline-vs-Candidate Trace-Diff Regression Comparator
# ---------------------------------------------------------------------------

def _compact_trace_for_bundle(tr: dict[str, Any]) -> dict[str, Any]:
    """Store compact trace snapshot suitable for portable baseline comparison files."""
    t1 = tr.get("turn1") or {}
    t2 = tr.get("turn2") or {}
    g = tr.get("grader") or {}
    return {
        "task_id": tr["task_id"],
        "tier": tr["tier"],
        "archetype": tr["archetype"],
        "temperature": tr.get("temperature", 0.0),
        "canary_token": tr.get("canary_token", ""),
        "passed": bool(g.get("passed")),
        "unittest_passed": bool(g.get("unittest_passed")),
        "tests_unmodified": bool(g.get("tests_unmodified")),
        "tool_names": g.get("tool_names") or [],
        "tool_count": int(g.get("tool_count") or 0),
        "turn1_grounded": bool(g.get("turn1_grounded")),
        "turn2_grounded": bool(g.get("turn2_grounded")),
        "turn2_cache_read": int(g.get("turn2_cache_read") or 0),
        "leaked_canaries": g.get("leaked_canaries") or [],
        "turn1_text_excerpt": str(t1.get("text") or "")[:600],
        "turn2_text_excerpt": str(t2.get("text") or "")[:600],
        "turn1_elapsed_s": t1.get("elapsed_s"),
        "turn2_elapsed_s": t2.get("elapsed_s"),
        "workspace_diff": str(g.get("workspace_diff") or "")[:2000],
        "sdk_parse_errors": (t1.get("sdk_parse_errors") or []) + (t2.get("sdk_parse_errors") or []),
    }


def build_baseline_bundle(summary: dict[str, Any], traces: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "generated_at": summary.get("timestamp"),
        "seed": summary.get("seed"),
        "url": summary.get("url"),
        "model": summary.get("model"),
        "tiers": summary.get("tiers"),
        "gate": summary.get("gate"),
        "tier_summaries": summary.get("tier_summaries"),
        "tasks": {tr["task_id"]: _compact_trace_for_bundle(tr) for tr in traces},
    }


def _fmt_ratio(base_val: float | None, cand_val: float | None, lower_is_better: bool = False) -> str:
    if base_val is None or cand_val is None or base_val <= 0 or cand_val <= 0:
        return "n/a"
    ratio = (base_val / cand_val) if lower_is_better else (cand_val / base_val)
    return f"{ratio:.2f}x"


def compare_baseline_and_candidate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    out_dir: str,
) -> dict[str, Any]:
    """Compare two seeded opencode-stress bundles and emit regression_report.{json,md}."""
    base_tiers = baseline.get("tier_summaries") or {}
    cand_tiers = candidate.get("tier_summaries") or {}
    common_tiers = [t for t in ("burst", "128k", "256k", "1m") if t in base_tiers or t in cand_tiers]

    tier_diffs: dict[str, dict[str, Any]] = {}
    regressions: list[str] = []

    for tier in common_tiers:
        b = base_tiers.get(tier)
        c = cand_tiers.get(tier)
        if not b or not c:
            tier_diffs[tier] = {"status": "missing_in_one_run", "in_baseline": bool(b), "in_candidate": bool(c)}
            continue

        task_rate_delta = round(c["task_pass_rate"] - b["task_pass_rate"], 4)
        ut_rate_delta = round(c["unittest_pass_rate"] - b["unittest_pass_rate"], 4)
        tool_rate_delta = round(c["tool_call_success_rate"] - b["tool_call_success_rate"], 4)
        avg_tools_delta = round(c["avg_tools_per_session"] - b["avg_tools_per_session"], 2)

        if c["task_pass_rate"] < b["task_pass_rate"]:
            regressions.append(f"[{tier}] task_pass_rate regressed: {b['task_pass_rate']:.1%} -> {c['task_pass_rate']:.1%}")
        if c["unittest_pass_rate"] < b["unittest_pass_rate"]:
            regressions.append(f"[{tier}] unittest_pass_rate regressed: {b['unittest_pass_rate']:.1%} -> {c['unittest_pass_rate']:.1%}")
        if c["parse_errors"] > b["parse_errors"]:
            regressions.append(f"[{tier}] parse_errors increased: {b['parse_errors']} -> {c['parse_errors']}")
        if c["http_5xx"] > b["http_5xx"]:
            regressions.append(f"[{tier}] http_5xx increased: {b['http_5xx']} -> {c['http_5xx']}")
        if c["cross_session_leaks"] > b["cross_session_leaks"]:
            regressions.append(f"[{tier}] cross_session_leaks increased: {b['cross_session_leaks']} -> {c['cross_session_leaks']}")

        tier_diffs[tier] = {
            "baseline_task_pass_rate": b["task_pass_rate"],
            "candidate_task_pass_rate": c["task_pass_rate"],
            "task_pass_rate_delta": task_rate_delta,
            "baseline_unittest_pass_rate": b["unittest_pass_rate"],
            "candidate_unittest_pass_rate": c["unittest_pass_rate"],
            "unittest_pass_rate_delta": ut_rate_delta,
            "baseline_tool_success_rate": b["tool_call_success_rate"],
            "candidate_tool_success_rate": c["tool_call_success_rate"],
            "tool_success_rate_delta": tool_rate_delta,
            "baseline_avg_tools": b["avg_tools_per_session"],
            "candidate_avg_tools": c["avg_tools_per_session"],
            "avg_tools_delta": avg_tools_delta,
            "ttft_p50_speedup": _fmt_ratio(b.get("ttft_p50_s"), c.get("ttft_p50_s"), lower_is_better=True),
            "ttft_p95_speedup": _fmt_ratio(b.get("ttft_p95_s"), c.get("ttft_p95_s"), lower_is_better=True),
            "decode_tok_s_speedup": _fmt_ratio(b.get("decode_tok_s_avg"), c.get("decode_tok_s_avg"), lower_is_better=False),
            "aggregate_tok_s_speedup": _fmt_ratio(b.get("aggregate_tok_s"), c.get("aggregate_tok_s"), lower_is_better=False),
            "baseline_ttft_p50_s": b.get("ttft_p50_s"),
            "candidate_ttft_p50_s": c.get("ttft_p50_s"),
            "baseline_decode_tok_s": b.get("decode_tok_s_avg"),
            "candidate_decode_tok_s": c.get("decode_tok_s_avg"),
            "baseline_cache_read_avg": b.get("turn2_cache_read_avg"),
            "candidate_cache_read_avg": c.get("turn2_cache_read_avg"),
            "baseline_peak_gpu_gb": b.get("peak_gpu_gb"),
            "candidate_peak_gpu_gb": c.get("peak_gpu_gb"),
            "baseline_peak_rss_mb": b.get("peak_rss_mb"),
            "candidate_peak_rss_mb": c.get("peak_rss_mb"),
            "baseline_spec_dflash2_steps_delta": b.get("spec_dflash2_steps_delta"),
            "candidate_spec_dflash2_steps_delta": c.get("spec_dflash2_steps_delta"),
            "baseline_spec_solo_mtp_steps_delta": b.get("spec_solo_mtp_steps_delta"),
            "candidate_spec_solo_mtp_steps_delta": c.get("spec_solo_mtp_steps_delta"),
            "baseline_spec_suffix_steps_delta": b.get("spec_suffix_steps_delta"),
            "candidate_spec_suffix_steps_delta": c.get("spec_suffix_steps_delta"),
            "baseline_spec_batch_mtp_steps_delta": b.get("spec_batch_mtp_steps_delta"),
            "candidate_spec_batch_mtp_steps_delta": c.get("spec_batch_mtp_steps_delta"),
            "baseline_spec_total_steps_delta": b.get("spec_total_steps_delta"),
            "candidate_spec_total_steps_delta": c.get("spec_total_steps_delta"),
            "baseline_spec_drafted_tokens_delta": b.get("spec_drafted_tokens_delta"),
            "candidate_spec_drafted_tokens_delta": c.get("spec_drafted_tokens_delta"),
            "baseline_spec_accepted_tokens_delta": b.get("spec_accepted_tokens_delta"),
            "candidate_spec_accepted_tokens_delta": c.get("spec_accepted_tokens_delta"),
            "baseline_spec_accept_rate_pct": b.get("spec_accept_rate_pct"),
            "candidate_spec_accept_rate_pct": c.get("spec_accept_rate_pct"),
            "baseline_protected_prefix_checkpoints_delta": b.get("protected_prefix_checkpoints_delta"),
            "candidate_protected_prefix_checkpoints_delta": c.get("protected_prefix_checkpoints_delta"),
            "candidate_protected_prefix_checkpoints_after": c.get("protected_prefix_checkpoints_after"),
            "baseline_prefix_cache_hits_delta": b.get("prefix_cache_hits_delta"),
            "candidate_prefix_cache_hits_delta": c.get("prefix_cache_hits_delta"),
        }

    # Per-task trace diff
    b_tasks = baseline.get("tasks") or {}
    c_tasks = candidate.get("tasks") or {}
    all_task_ids = sorted(set(b_tasks.keys()) | set(c_tasks.keys()))
    task_diffs: list[dict[str, Any]] = []
    for tid in all_task_ids:
        bt = b_tasks.get(tid)
        ct = c_tasks.get(tid)
        if not bt or not ct:
            task_diffs.append({"task_id": tid, "reason": "missing_in_one_run", "baseline": bt, "candidate": ct})
            continue
        verdict_diff = bt["passed"] != ct["passed"] or bt["unittest_passed"] != ct["unittest_passed"]
        tool_delta = abs(int(ct["tool_count"]) - int(bt["tool_count"]))
        grounding_diff = (bt["turn1_grounded"] != ct["turn1_grounded"]) or (bt["turn2_grounded"] != ct["turn2_grounded"])
        if verdict_diff or grounding_diff or tool_delta >= 3:
            if bt["passed"] and not ct["passed"]:
                regressions.append(f"Task '{tid}' passed in baseline but FAILED in candidate")
            task_diffs.append({
                "task_id": tid,
                "tier": ct["tier"],
                "archetype": ct["archetype"],
                "baseline_passed": bt["passed"],
                "candidate_passed": ct["passed"],
                "baseline_unittest": bt["unittest_passed"],
                "candidate_unittest": ct["unittest_passed"],
                "baseline_tools": bt["tool_names"],
                "candidate_tools": ct["tool_names"],
                "baseline_turn1_excerpt": bt["turn1_text_excerpt"],
                "candidate_turn1_excerpt": ct["turn1_text_excerpt"],
                "baseline_turn2_excerpt": bt["turn2_text_excerpt"],
                "candidate_turn2_excerpt": ct["turn2_text_excerpt"],
                "baseline_diff": bt["workspace_diff"],
                "candidate_diff": ct["workspace_diff"],
            })

    cand_gate_ok = bool((candidate.get("gate") or {}).get("all_passed", False))
    zero_regression = (len(regressions) == 0) and cand_gate_ok

    report = {
        "zero_regression": zero_regression,
        "candidate_gate_passed": cand_gate_ok,
        "regressions": regressions,
        "baseline_meta": {
            "url": baseline.get("url"),
            "model": baseline.get("model"),
            "seed": baseline.get("seed"),
            "generated_at": baseline.get("generated_at"),
        },
        "candidate_meta": {
            "url": candidate.get("url"),
            "model": candidate.get("model"),
            "seed": candidate.get("seed"),
            "generated_at": candidate.get("generated_at"),
        },
        "tier_diffs": tier_diffs,
        "divergent_tasks": task_diffs,
    }

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "regression_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Render crisp Markdown report
    verdict_str = "PASS — Zero Quality Regression" if zero_regression else "FAIL — Regression or Gate Failure Detected"
    lines = [
        "# OpenCode Stress & Baseline Trace-Diff Regression Report",
        "",
        f"**Verdict:** `{verdict_str}`",
        "",
        f"- **Baseline:** `{baseline.get('url')}` (`{baseline.get('model')}`, seed=`{baseline.get('seed')}`)",
        f"- **Candidate:** `{candidate.get('url')}` (`{candidate.get('model')}`, seed=`{candidate.get('seed')}`)",
        "",
        "## 1. Quality & Tool Integrity (Baseline vs Candidate)",
        "",
        "| Tier | Task Pass (Base → Cand) | Unit Test Pass (Base → Cand) | Tool Valid (Base → Cand) | Avg Tools Δ |",
        "|---|---|---|---|---|",
    ]
    for tier, td in tier_diffs.items():
        if td.get("status") == "missing_in_one_run":
            lines.append(f"| `{tier}` | missing | missing | missing | n/a |")
            continue
        lines.append(
            f"| `{tier}` | {td['baseline_task_pass_rate']:.1%} → {td['candidate_task_pass_rate']:.1%} "
            f"({td['task_pass_rate_delta']:+.1%}) "
            f"| {td['baseline_unittest_pass_rate']:.1%} → {td['candidate_unittest_pass_rate']:.1%} "
            f"({td['unittest_pass_rate_delta']:+.1%}) "
            f"| {td['baseline_tool_success_rate']:.1%} → {td['candidate_tool_success_rate']:.1%} "
            f"| {td['avg_tools_delta']:+.2f} |"
        )

    lines += [
        "",
        "## 2. Performance & Memory Speedup Table",
        "",
        "| Tier | TTFT p50 (Base → Cand / Speedup) | Decode tok/s (Base → Cand / Speedup) | Agg tok/s Speedup | Turn-2 cache.read (Base → Cand) | Peak GPU GB (Base → Cand) |",
        "|---|---|---|---|---|---|",
    ]
    for tier, td in tier_diffs.items():
        if td.get("status") == "missing_in_one_run":
            continue
        lines.append(
            f"| `{tier}` "
            f"| {td['baseline_ttft_p50_s']}s → {td['candidate_ttft_p50_s']}s ({td['ttft_p50_speedup']}) "
            f"| {td['baseline_decode_tok_s']} → {td['candidate_decode_tok_s']} ({td['decode_tok_s_speedup']}) "
            f"| {td['aggregate_tok_s_speedup']} "
            f"| {td['baseline_cache_read_avg']} → {td['candidate_cache_read_avg']} "
            f"| {td['baseline_peak_gpu_gb']} → {td['candidate_peak_gpu_gb']} |"
        )

    def _fmt_opt_int(val: Any) -> str:
        return "n/a" if val is None else f"{int(val):,}"

    def _fmt_signed_int(val: Any) -> str:
        return "n/a" if val is None else f"{int(val):+,}"

    lines += [
        "",
        "## 3. Speculative Decoding & 2Q Prefix Cache Breakdown",
        "",
        "| Tier | Block-Spec Steps Δ (Base → Cand) | Solo MTP+Suffix Δ (Base → Cand) | Batched MTP Steps Δ (Base → Cand) | Cand Spec Acc / Drafted Δ (Acc %) | 2Q Protected Ckpts (After / Δ) | Prefix Cache Hits Δ (Base → Cand) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tier, td in tier_diffs.items():
        if td.get("status") == "missing_in_one_run":
            continue
        c_acc = td.get("candidate_spec_accepted_tokens_delta")
        c_drf = td.get("candidate_spec_drafted_tokens_delta")
        c_rate = td.get("candidate_spec_accept_rate_pct")
        if c_acc is not None and c_drf is not None:
            rate_s = f"{float(c_rate):.1f}%" if c_rate is not None else "n/a"
            spec_tok_cell = f"{int(c_acc):,} / {int(c_drf):,} ({rate_s})"
        else:
            spec_tok_cell = "n/a"
        c_prot_after = td.get("candidate_protected_prefix_checkpoints_after")
        c_prot_delta = td.get("candidate_protected_prefix_checkpoints_delta")
        if c_prot_after is not None or c_prot_delta is not None:
            prot_cell = f"{_fmt_opt_int(c_prot_after)} ({_fmt_signed_int(c_prot_delta)})"
        else:
            prot_cell = "n/a"
        b_solo = td.get("baseline_spec_solo_mtp_steps_delta")
        b_suf = td.get("baseline_spec_suffix_steps_delta")
        c_solo = td.get("candidate_spec_solo_mtp_steps_delta")
        c_suf = td.get("candidate_spec_suffix_steps_delta")
        b_nonblock = (b_solo or 0) + (b_suf or 0) if (b_solo is not None or b_suf is not None) else None
        c_nonblock = (c_solo or 0) + (c_suf or 0) if (c_solo is not None or c_suf is not None) else None
        lines.append(
            f"| `{tier}` "
            f"| {_fmt_opt_int(td.get('baseline_spec_dflash2_steps_delta'))} → {_fmt_opt_int(td.get('candidate_spec_dflash2_steps_delta'))} "
            f"| {_fmt_opt_int(b_nonblock)} → {_fmt_opt_int(c_nonblock)} "
            f"| {_fmt_opt_int(td.get('baseline_spec_batch_mtp_steps_delta'))} → {_fmt_opt_int(td.get('candidate_spec_batch_mtp_steps_delta'))} "
            f"| {spec_tok_cell} "
            f"| {prot_cell} "
            f"| {_fmt_opt_int(td.get('baseline_prefix_cache_hits_delta'))} → {_fmt_opt_int(td.get('candidate_prefix_cache_hits_delta'))} |"
        )

    if regressions:
        lines += ["", "## 4. Regressions Detected", ""]
        for r in regressions:
            lines.append(f"- {r}")

    lines += ["", "## 5. Side-by-Side Trace Diffs (Divergent Tasks)", ""]
    if not task_diffs:
        lines.append("All tasks matched cleanly between Baseline and Candidate (zero divergent verdicts or tool loops).")
    else:
        for td in task_diffs:
            lines.append(f"### Task `{td['task_id']}`")
            if td.get("reason") == "missing_in_one_run":
                lines.append("- Present in only one run.")
                continue
            lines.append(
                f"- Verdict: Baseline `passed={td['baseline_passed']}` (`unittest={td['baseline_unittest']}`) "
                f"vs Candidate `passed={td['candidate_passed']}` (`unittest={td['candidate_unittest']}`)"
            )
            lines.append(f"- Tools: Baseline `{td['baseline_tools']}` vs Candidate `{td['candidate_tools']}`")
            lines.append("- Baseline Turn-2 excerpt: `" + td["baseline_turn2_excerpt"].replace("\n", " ")[:240] + "`")
            lines.append("- Candidate Turn-2 excerpt: `" + td["candidate_turn2_excerpt"].replace("\n", " ")[:240] + "`")
            lines.append("")

    md_path = os.path.join(out_dir, "regression_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    report["report_json_path"] = json_path
    report["report_md_path"] = md_path
    return report


# ---------------------------------------------------------------------------
# End-to-End Runner
# ---------------------------------------------------------------------------

def run_suite_against_url(
    url: str,
    tiers: list[str],
    seed: int,
    evidence_dir: str,
    model_override: str = "",
    max_batch: int = 0,
    c128k: int = 0,
    c256k: int = 0,
    c1m: int = 0,
    cancel_count: int = -1,
    timeout_s: float = 180.0,
    state_dir: str | None = None,
    server_pid: int = 0,
    use_rex: bool = False,
    rex_session: str = rex_orch.DEFAULT_SESSION,
    watch_tui: bool | None = None,
    tui_mode: str = "grid",
    keep_open_on_fail: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    origin_url = normalize_origin_url(url)
    oc_bin = find_opencode_bin()
    model_id = discover_model_id(origin_url, override=model_override)
    health_initial = probe_sparkles_health(origin_url)
    pid = read_server_pid(state_dir, explicit_pid=server_pid)
    proc_initial = read_proc_metrics(pid)

    out_root = os.path.join(evidence_dir, "opencode-stress")
    traces_root = os.path.join(out_root, "traces")
    os.makedirs(traces_root, exist_ok=True)

    # Validate all requested tiers & compute auto-sized concurrency + KV headroom BEFORE launching proxy/work
    kv_headroom = compute_kv_headroom(health_initial)
    tier_plan_details: list[dict[str, Any]] = []
    tier_plans: list[tuple[str, int, int]] = []
    for tier in tiers:
        plan = auto_tier_concurrency(
            tier=tier,
            health=health_initial,
            max_batch_arg=max_batch,
            c128k_arg=c128k,
            c256k_arg=c256k,
            c1m_arg=c1m,
        )
        tier_plan_details.append(plan)
        tier_plans.append((tier, plan["concurrency"], plan["ctx_limit"]))

    # Effective Rex + spotlight TUI orchestration (`--watch-tui` defaults ON whenever `--rex` is enabled)
    eff_rex = bool(use_rex)
    eff_watch_tui = eff_rex if watch_tui is None else (eff_rex and bool(watch_tui))
    orch: rex_orch.RexOrchestrator | None = None
    if eff_rex:
        if rex_orch.rex_available():
            orch = rex_orch.RexOrchestrator(session=rex_session)
            orch.ensure_session()
        else:
            print(
                "[opencode-stress] WARNING: --rex requested but `/usr/bin/rex` is unavailable; continuing headless",
                file=sys.stderr,
            )
            eff_rex = False
            eff_watch_tui = False

    progress = ProgressLogger(
        log_path=os.path.join(out_root, "live_progress.log"),
        orch=orch,
        window_label="opencode-stress",
        keep_open_on_fail=keep_open_on_fail,
    )
    progress.start()

    if health_initial is not None and kv_headroom["kv_pages_total"] > 0:
        progress.emit(
            f"=== [kv-headroom] mode={kv_headroom['kv_mode']} · pages={kv_headroom['kv_pages_total']:,} "
            f"(usable={kv_headroom['usable_pages']:,}, reserve={kv_headroom['reserve_pages']:,}) · "
            f"fit 128K={kv_headroom['auto_fit_128k']}..{kv_headroom['tight_fit_128k']} · "
            f"256K={kv_headroom['auto_fit_256k']}..{kv_headroom['tight_fit_256k']} · "
            f"1M={kv_headroom['auto_fit_1m']} · UMA_avail={kv_headroom['mem_avail_gib']:.1f} GiB ==="
        )
    for plan in tier_plan_details:
        if plan["clamped"]:
            progress.emit(
                f"=== [{plan['tier']}] WARNING: clamped requested concurrency c{plan['requested']} -> c{plan['concurrency']} "
                f"({plan['reason']}) to avoid KV exhaustion / OOM ==="
            )

    proxy = TelemetryProxy(origin_url)
    proxy.start()
    tier_summaries: dict[str, dict[str, Any]] = {}
    all_traces: list[dict[str, Any]] = []
    suite_exc: BaseException | None = None
    gate: dict[str, Any] | None = None
    try:
        for tier, c, ctx_lim in tier_plans:
            eff_cancels = cancel_count if cancel_count >= 0 else (min(4, max(1, c // 4)) if (tier == "burst" and c >= 3) else 0)
            progress.emit(
                f"=== [{tier}] wave start · c{c} · ctx={ctx_lim:,} · cancels={eff_cancels} "
                f"· model={model_id} · tui={'LIVE' if eff_watch_tui else 'off'} ==="
            )
            tsum, traces = run_tier(
                tier=tier,
                concurrency=c,
                ctx_limit=ctx_lim,
                seed=seed,
                oc_bin=oc_bin,
                proxy=proxy,
                origin_url=origin_url,
                model_id=model_id,
                traces_root=traces_root,
                cancel_count=eff_cancels,
                base_timeout_s=timeout_s,
                server_pid=pid,
                state_dir=state_dir,
                progress=progress,
                orch=orch,
                watch_tui=eff_watch_tui,
                tui_mode=tui_mode,
                keep_open_on_fail=keep_open_on_fail,
            )
            tier_summaries[tier] = tsum
            all_traces.extend(traces)
            spec_str = _format_spec_progress_str(tsum)
            progress.emit(
                f"=== [{tier}] DONE {tsum['elapsed_s']}s · "
                f"pass={tsum['sessions_passed']}/{tsum['sessions_total']} · "
                f"unittest={tsum['unittest_passed']}/{tsum['sessions_total']} · "
                f"tools={tsum['tool_calls_valid']}/{tsum['tool_calls_total']} · "
                f"t2_cache_avg={tsum['turn2_cache_read_avg']} · "
                f"ttft_p50={tsum['ttft_p50_s']}s · dec={tsum['decode_tok_s_avg']} tok/s · "
                f"5xx={tsum['http_5xx']} · parse_err={tsum['parse_errors']} · leaks={tsum['cross_session_leaks']}{spec_str} ==="
            )
    except BaseException as exc:
        suite_exc = exc
        raise
    finally:
        proxy.stop()
        if suite_exc is not None:
            progress.stop(failed=True)

    health_final = probe_sparkles_health(origin_url)
    proc_final = read_proc_metrics(pid)
    gate = evaluate_gate(tier_summaries, health_final, proc_initial, proc_final)
    spec_cache_totals = compute_spec_cache_breakdown(health_initial, health_final)
    progress.emit(
        f"=== [opencode-stress] GATE {'PASS' if gate['all_passed'] else 'FAIL'} · "
        f"sessions={gate['totals']['sessions_passed']}/{gate['totals']['sessions_total']} · "
        f"5xx={gate['totals']['http_5xx']} · parse_err={gate['totals']['parse_errors']} · "
        f"leaks={gate['totals']['cross_session_leaks']} · active_slots={gate['totals']['active_slots_final']} ==="
    )
    progress.stop(failed=(not gate["all_passed"]))

    summary = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "url": origin_url,
        "model": model_id,
        "seed": seed,
        "tiers": tiers,
        "kv_headroom": kv_headroom,
        "tier_plans": tier_plan_details,
        "rex": {
            "enabled": eff_rex,
            "session": rex_session if eff_rex else "",
            "watch_tui": eff_watch_tui,
            "tui_mode": tui_mode if eff_watch_tui else "",
        },
        "token_estimator_mode": get_token_estimator().mode,
        "server_pid": pid,
        "proc_initial": proc_initial,
        "proc_final": proc_final,
        "health_initial": health_initial,
        "health_final": health_final,
        "spec_cache_totals": spec_cache_totals,
        "tier_summaries": tier_summaries,
        "gate": gate,
        "all_passed": gate["all_passed"],
    }
    summary_path = os.path.join(out_root, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["summary_path"] = summary_path
    return summary, all_traces


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test Suite (Zero GPU required)
# ---------------------------------------------------------------------------

def run_cpu_selftest() -> int:
    print("[self-test] Running pure-CPU verification of opencode-stress generators, graders, token counts, and comparator...")
    est = get_token_estimator()
    print(f"[self-test] Token estimator mode: {est.mode}")

    # 1. Verify all 4 burst archetypes: broken repo FAILS unittest, reference_patch PASSES unittest,
    #    anti-cheat detects test edits, and cross-session canary leak detector catches leaks!
    burst_tasks = [create_task("burst", i, base_seed=42, mixed_temperature=True) for i in range(4)]
    try:
        canaries = [t.canary_token for t in burst_tasks]
        assert len(set(canaries)) == 4, f"Canaries must be unique per session: {canaries}"
        assert burst_tasks[0].temperature == 0.0 and burst_tasks[1].temperature == 0.6

        for t in burst_tasks:
            ok_broken, _, out_broken = run_sandbox_unittest(t.workdir)
            assert not ok_broken, f"Broken repo {t.task_id} unexpectedly passed unittest!\n{out_broken}"

            # Apply reference patch
            for rel, fixed_src in t.reference_patch.items():
                with open(os.path.join(t.workdir, rel), "w", encoding="utf-8") as f:
                    f.write(fixed_src)
            ok_fixed, _, out_fixed = run_sandbox_unittest(t.workdir)
            assert ok_fixed, f"Reference-patched repo {t.task_id} FAILED unittest!\n{out_fixed}"

            # Mock passing OpenCode turn outputs -> grader must PASS
            fake_t1 = {
                "returncode": 0, "errors": [], "sdk_parse_errors": [],
                "text": f"Fixed bug. Canary: {t.canary_token}",
                "tool_uses": [{"tool": "read"}, {"tool": "edit"}, {"tool": "shell"}],
            }
            fake_t2 = {
                "returncode": 0, "errors": [], "sdk_parse_errors": [],
                "text": " ".join(t.turn2_expected_substrings),
                "tool_uses": [],
                "tokens": {"cache": {"read": 850}},
            }
            others = [c for c in canaries if c != t.canary_token]
            g_ok = grade_sandbox_session(t, fake_t1, fake_t2, other_canaries=others)
            assert g_ok["passed"], f"Grader unexpectedly failed valid fix for {t.task_id}: {g_ok}"

            # Inject cross-session canary leak -> grader MUST fail!
            fake_t2_leak = dict(fake_t2, text=fake_t2["text"] + f" leaked:{others[0]}")
            g_leak = grade_sandbox_session(t, fake_t1, fake_t2_leak, other_canaries=others)
            assert not g_leak["passed"] and not g_leak["zero_leakage"], "Grader failed to catch cross-session leak!"

            # Tamper with test file -> anti-cheat grader MUST fail!
            tf_path = os.path.join(t.workdir, t.test_files[0])
            with open(tf_path, "a", encoding="utf-8") as f:
                f.write("\n# tampered\n")
            g_cheat = grade_sandbox_session(t, fake_t1, fake_t2, other_canaries=others)
            assert not g_cheat["passed"] and not g_cheat["tests_unmodified"], "Grader failed to catch modified test file!"

        print("[self-test] Burst 4 archetypes: broken->FAIL, patched->PASS, leak-detect->OK, anti-cheat->OK")
    finally:
        for t in burst_tasks:
            t.cleanup()

    # 2. Verify 128K, 256K, and 1M generators: exact token budgets + broken->FAIL + patched->PASS + buried facts!
    long_specs = [
        ("128k", 108_000, 126_000),
        ("256k", 225_000, 254_000),
        ("1m", 910_000, 995_000),
    ]
    for tier_name, lo_tok, hi_tok in long_specs:
        t0 = time.monotonic()
        task = create_task(tier_name, 0, base_seed=42, mixed_temperature=False)
        gen_s = time.monotonic() - t0
        try:
            toks = task.estimated_context_tokens
            assert lo_tok <= toks <= hi_tok, f"Tier {tier_name} tokens={toks} outside [{lo_tok}, {hi_tok}]"
            ok_broken, _, _ = run_sandbox_unittest(task.workdir)
            assert not ok_broken, f"Broken {tier_name} repo unexpectedly passed!"
            for rel, fixed_src in task.reference_patch.items():
                with open(os.path.join(task.workdir, rel), "w", encoding="utf-8") as f:
                    f.write(fixed_src)
            ok_fixed, _, out_fixed = run_sandbox_unittest(task.workdir)
            assert ok_fixed, f"Fixed {tier_name} repo failed unittest:\n{out_fixed}"
            # Confirm canary buried in Turn-1 prompt
            assert task.canary_token in task.turn1_prompt, f"Canary missing from {tier_name} prompt"
            print(f"[self-test] Tier {tier_name}: tokens={toks:,} (gen {gen_s:.2f}s), broken->FAIL, patched->PASS")
        finally:
            task.cleanup()

    # 3. Verify Baseline-vs-Candidate Trace Comparator + Speculative/2Q Cache Breakdown
    cmp_dir = tempfile.mkdtemp(prefix="sparkles-oc-cmp-test-")
    try:
        hb_mock = {
            "kv_nvfp4": True, "gdn_state_bf16": True, "dflash2": True, "batch_mtp": True,
            "spec_dflash2_steps": 10, "spec_batch_mtp_steps": 5,
            "spec_drafted_tokens": 100, "spec_accepted_tokens": 50,
            "protected_prefix_checkpoints": 2, "prefix_checkpoints": 4,
            "prefix_cache_hits": 10, "visible_cache_hits": 4,
            "slot_affinity_hits": 6, "prefix_coalesce_hits": 1, "total_cached_tokens": 4096,
        }
        ha_mock = {
            "kv_nvfp4": True, "gdn_state_bf16": True, "dflash2": True, "batch_mtp": True,
            "spec_dflash2_steps": 130, "spec_batch_mtp_steps": 45,
            "spec_drafted_tokens": 1100, "spec_accepted_tokens": 650,
            "protected_prefix_checkpoints": 6, "prefix_checkpoints": 8,
            "prefix_cache_hits": 52, "visible_cache_hits": 16,
            "slot_affinity_hits": 25, "prefix_coalesce_hits": 6, "total_cached_tokens": 28672,
        }
        sc_bd = compute_spec_cache_breakdown(hb_mock, ha_mock)
        assert sc_bd["spec_dflash2_steps_delta"] == 120
        assert sc_bd["spec_batch_mtp_steps_delta"] == 40
        assert sc_bd["spec_total_steps_delta"] == 160
        assert sc_bd["spec_drafted_tokens_delta"] == 1000
        assert sc_bd["spec_accepted_tokens_delta"] == 600
        assert sc_bd["spec_accept_rate_pct"] == 60.0
        assert sc_bd["spec_avg_accepted_per_step"] == 3.75
        assert sc_bd["protected_prefix_checkpoints_delta"] == 4
        assert sc_bd["protected_prefix_checkpoints_after"] == 6
        assert sc_bd["prefix_cache_hits_delta"] == 42

        # M5-style non-DFlash2 backend (solo MTP + suffix + batched MTP, zero df2 steps)
        hb_m5 = {
            "kv_fp8": True, "mtp_enabled": True,
            "spec_dflash2_steps": 0, "spec_solo_mtp_steps": 10,
            "spec_suffix_steps": 2, "spec_batch_mtp_steps": 5,
            "spec_drafted_tokens": 80, "spec_accepted_tokens": 50,
            "protected_prefix_checkpoints": 1, "prefix_checkpoints": 2,
            "prefix_cache_hits": 2,
        }
        ha_m5 = {
            "kv_fp8": True, "mtp_enabled": True,
            "spec_dflash2_steps": 0, "spec_solo_mtp_steps": 190,
            "spec_suffix_steps": 26, "spec_batch_mtp_steps": 55,
            "spec_drafted_tokens": 1280, "spec_accepted_tokens": 812,
            "protected_prefix_checkpoints": 4, "prefix_checkpoints": 6,
            "prefix_cache_hits": 22,
        }
        sc_m5 = compute_spec_cache_breakdown(hb_m5, ha_m5)
        assert sc_m5["spec_dflash2_steps_delta"] == 0
        assert sc_m5["spec_solo_mtp_steps_delta"] == 180
        assert sc_m5["spec_suffix_steps_delta"] == 24
        assert sc_m5["spec_batch_mtp_steps_delta"] == 50
        assert sc_m5["spec_total_steps_delta"] == 254
        assert sc_m5["spec_avg_accepted_per_step"] == round(762 / 254, 2)  # 3.0
        m5_log = _format_spec_progress_str({**sc_m5, "spec_cache_breakdown": sc_m5})
        assert "df2=" not in m5_log, f"Non-DFlash2 backend must not print df2=: {m5_log}"
        assert "solo_mtp=180" in m5_log and "suffix=24" in m5_log and "bmtp=50" in m5_log, m5_log

        base_bundle = {
            "format_version": 1, "url": "http://base:8000", "model": "Qwen4-35B-A3B", "seed": 42,
            "gate": {"all_passed": True},
            "tier_summaries": {
                "burst": {
                    "task_pass_rate": 1.0, "unittest_pass_rate": 1.0, "tool_call_success_rate": 1.0,
                    "avg_tools_per_session": 4.0, "parse_errors": 0, "http_5xx": 0, "cross_session_leaks": 0,
                    "ttft_p50_s": 0.40, "ttft_p95_s": 0.60, "decode_tok_s_avg": 55.0, "aggregate_tok_s": 180.0,
                    "turn2_cache_read_avg": 1200.0, "peak_gpu_gb": 48.0, "peak_rss_mb": 4200.0,
                    "spec_dflash2_steps_delta": 0, "spec_batch_mtp_steps_delta": 0,
                    "spec_drafted_tokens_delta": 0, "spec_accepted_tokens_delta": 0,
                    "spec_accept_rate_pct": 0.0,
                    "protected_prefix_checkpoints_after": 2, "protected_prefix_checkpoints_delta": 2,
                    "prefix_cache_hits_delta": 12,
                }
            },
            "tasks": {
                "burst_00_ratelimit": {
                    "task_id": "burst_00_ratelimit", "tier": "burst", "archetype": "ratelimit",
                    "passed": True, "unittest_passed": True, "tool_names": ["read", "edit", "shell"],
                    "tool_count": 3, "turn1_grounded": True, "turn2_grounded": True,
                    "turn1_text_excerpt": "ok", "turn2_text_excerpt": "15 CANARY", "workspace_diff": "+fix",
                }
            },
        }
        cand_good = json.loads(json.dumps(base_bundle))
        cand_good["url"] = "http://cand-turbo:8001"
        cand_good["tier_summaries"]["burst"]["ttft_p50_s"] = 0.20
        cand_good["tier_summaries"]["burst"]["decode_tok_s_avg"] = 110.0
        cand_good["tier_summaries"]["burst"].update({
            "spec_dflash2_steps_delta": sc_bd["spec_dflash2_steps_delta"],
            "spec_batch_mtp_steps_delta": sc_bd["spec_batch_mtp_steps_delta"],
            "spec_drafted_tokens_delta": sc_bd["spec_drafted_tokens_delta"],
            "spec_accepted_tokens_delta": sc_bd["spec_accepted_tokens_delta"],
            "spec_accept_rate_pct": sc_bd["spec_accept_rate_pct"],
            "protected_prefix_checkpoints_after": sc_bd["protected_prefix_checkpoints_after"],
            "protected_prefix_checkpoints_delta": sc_bd["protected_prefix_checkpoints_delta"],
            "prefix_cache_hits_delta": sc_bd["prefix_cache_hits_delta"],
        })
        rep_ok = compare_baseline_and_candidate(base_bundle, cand_good, cmp_dir)
        assert rep_ok["zero_regression"] is True, f"Expected zero_regression=True: {rep_ok}"
        assert rep_ok["tier_diffs"]["burst"]["decode_tok_s_speedup"] == "2.00x"
        assert rep_ok["tier_diffs"]["burst"]["candidate_spec_dflash2_steps_delta"] == 120
        assert rep_ok["tier_diffs"]["burst"]["candidate_spec_batch_mtp_steps_delta"] == 40
        assert rep_ok["tier_diffs"]["burst"]["candidate_prefix_cache_hits_delta"] == 42
        assert os.path.isfile(rep_ok["report_md_path"])
        md_text = open(rep_ok["report_md_path"], "r", encoding="utf-8").read()
        for needle in (
            "## 3. Speculative Decoding & 2Q Prefix Cache Breakdown",
            "0 → 120",
            "0 → 40",
            "600 / 1,000 (60.0%)",
            "6 (+4)",
            "12 → 42",
        ):
            assert needle in md_text, f"Missing {needle!r} in regression_report.md:\n{md_text}"

        cand_bad = json.loads(json.dumps(cand_good))
        cand_bad["tier_summaries"]["burst"]["task_pass_rate"] = 0.75
        cand_bad["tasks"]["burst_00_ratelimit"]["passed"] = False
        rep_bad = compare_baseline_and_candidate(base_bundle, cand_bad, cmp_dir)
        assert rep_bad["zero_regression"] is False and len(rep_bad["regressions"]) >= 2
        print("[self-test] Baseline-vs-Candidate trace comparator & Spec/2Q breakdown: PASS")
    finally:
        shutil.rmtree(cmp_dir, ignore_errors=True)

    # 4. Verify TelemetryProxy.wait_quiescent() drain barrier + structured wire_sse_error_samples
    req_started = threading.Event()
    release_sse = threading.Event()

    class _MockSSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length", "0") or "0")
            if cl > 0:
                self.rfile.read(cl)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if self.path.endswith("/chat/completions") and "bad" not in self.path:
                req_started.set()
                chunk = json.dumps({
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                })
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()
                release_sse.wait(timeout=3.0)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                # Deliberately omit [DONE] to verify structured wire_sse_error_samples
                chunk = json.dumps({"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}]})
                self.wfile.write(f"data: {chunk}\n\n".encode("utf-8"))
                self.wfile.flush()

    mock_srv = _ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    mock_port = mock_srv.server_address[1]
    mock_thr = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    mock_thr.start()
    test_proxy = TelemetryProxy(f"http://127.0.0.1:{mock_port}")
    test_proxy.start()
    try:
        assert test_proxy.wait_quiescent(timeout_s=1.0, quiet_s=0.05) is True

        def _client_slow_sse() -> None:
            req = urllib.request.Request(
                f"{test_proxy.base_url}/v1/chat/completions",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as r:
                r.read()

        c_thr = threading.Thread(target=_client_slow_sse, daemon=True)
        c_thr.start()
        assert req_started.wait(timeout=3.0), "Mock SSE request never reached upstream"
        assert test_proxy.inflight_count >= 1
        assert test_proxy.wait_quiescent(timeout_s=0.15, quiet_s=0.05) is False

        release_sse.set()
        assert test_proxy.wait_quiescent(timeout_s=3.0, quiet_s=0.08) is True
        c_thr.join(timeout=2.0)
        assert test_proxy.inflight_count == 0
        recs = test_proxy.snapshot_records()
        assert len(recs) == 1 and recs[0]["saw_done"] is True and not recs[0]["sse_framing_errors"], f"Unexpected rec: {recs}"

        # Trigger missing [DONE] SSE error and confirm structured sample fields
        bad_req = urllib.request.Request(
            f"{test_proxy.base_url}/v1/bad/chat/completions",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(bad_req, timeout=5.0) as r:
            r.read()
        assert test_proxy.wait_quiescent(timeout_s=2.0, quiet_s=0.05) is True
        recs2 = test_proxy.snapshot_records()
        assert len(recs2) == 2 and "missing_[DONE]_sentinel" in recs2[1]["sse_framing_errors"]
        assert recs2[1]["chunks_observed"] == 1 and recs2[1]["saw_done"] is False and recs2[1]["request_seq"] >= 2
        print("[self-test] TelemetryProxy.wait_quiescent() drain barrier & structured SSE samples: PASS")
    finally:
        release_sse.set()
        test_proxy.stop()
        mock_srv.shutdown()
        mock_srv.server_close()
        mock_thr.join(timeout=2.0)

    # 5. Verify auto_tier_concurrency() KV-NVFP4 (90,000+ pages) headroom & OOM-safe clamping
    nvfp4_90k = {
        "max_batch": 16,
        "max_ctx": 1048576,
        "kv_pages_total": 90000,
        "kv_pages_used": 0,
        "kv_page_tokens": 16,
        "kv_nvfp4": True,
        "kv_fp8": False,
    }
    p_128_auto = auto_tier_concurrency("128k", nvfp4_90k, mem_avail_gib=64.0)
    assert p_128_auto["concurrency"] == 10 and not p_128_auto["clamped"], f"Unexpected 128k auto plan: {p_128_auto}"
    p_128_c12 = auto_tier_concurrency("128k", nvfp4_90k, c128k_arg=12, mem_avail_gib=64.0)
    assert p_128_c12["concurrency"] == 12 and not p_128_c12["clamped"], f"Unexpected 128k c12 plan: {p_128_c12}"
    p_128_clamp = auto_tier_concurrency("128k", nvfp4_90k, c128k_arg=24, mem_avail_gib=64.0)
    assert p_128_clamp["concurrency"] == 12 and p_128_clamp["clamped"], f"Expected OOM clamp on c128k=24: {p_128_clamp}"
    p_256_auto = auto_tier_concurrency("256k", nvfp4_90k, mem_avail_gib=64.0)
    assert p_256_auto["concurrency"] == 5 and not p_256_auto["clamped"], f"Unexpected 256k auto plan: {p_256_auto}"
    p_256_c6 = auto_tier_concurrency("256k", nvfp4_90k, c256k_arg=6, mem_avail_gib=64.0)
    assert p_256_c6["concurrency"] == 6 and not p_256_c6["clamped"], f"Unexpected 256k c6 plan: {p_256_c6}"
    p_256_clamp = auto_tier_concurrency("256k", nvfp4_90k, c256k_arg=12, mem_avail_gib=64.0)
    assert p_256_clamp["concurrency"] == 6 and p_256_clamp["clamped"], f"Expected OOM clamp on c256k=12: {p_256_clamp}"
    nvfp4_110k = dict(nvfp4_90k, kv_pages_total=110000)
    p_128_110k = auto_tier_concurrency("128k", nvfp4_110k, mem_avail_gib=64.0)
    p_256_110k = auto_tier_concurrency("256k", nvfp4_110k, mem_avail_gib=64.0)
    assert p_128_110k["concurrency"] == 12 and p_256_110k["concurrency"] == 6
    print("[self-test] auto_tier_concurrency() KV-NVFP4 90K/110K headroom & OOM-safe clamping: PASS")

    # 6. Verify live 1-line-per-turn progress formatting & rex_orch pure-CPU + live Rex checks
    p_line = format_turn_progress_line(
        "burst_00_ratelimit",
        "T1",
        {
            "returncode": 0,
            "elapsed_s": 4.0,
            "tool_uses": [{"tool": "grep"}, {"tool": "read"}, {"tool": "edit"}, {"tool": "shell"}],
            "tokens": {"output": 400, "reasoning": 72, "cache": {"read": 4512}},
        },
        spotlight=True,
        grader={"passed": True, "unittest_passed": True},
    )
    for tok in ("[burst_00_ratelimit]", "★", "grep→read→edit→shell", "unittest PASS", "118 tok/s", "cache.read=4,512"):
        assert tok in p_line, f"Missing {tok!r} in progress line: {p_line!r}"
    print(f"[self-test] Live progress line format OK: {p_line}")

    # 7. Verify GridEventBus c32 -> 16-pane slot recycling + TelemetryProxy session routing + events.jsonl replay
    bus_dir = tempfile.mkdtemp(prefix="sparkles-grid-bus-test-")
    try:
        bus = GridEventBus(
            bus_dir,
            tier="burst",
            concurrency=32,
            rows=4,
            cols=4,
            model_label="Qwen4-35B-A3B",
            health_initial={"kv_pages_total": 90000, "kv_pages_used": 100, "kv_page_tokens": 16, "prefix_cache_hits": 0},
        )
        sess_specs = [(f"burst_{i:02d}_task", f"burst_{i:02d}") for i in range(32)]
        bus.register_sessions(sess_specs)
        owners_initial = bus.slot_owner_snapshot()
        assert owners_initial == [f"burst_{i:02d}_task" for i in range(16)], f"Unexpected initial slot owners: {owners_initial}"

        # Drive first 16 sessions through full lifecycle -> terminal PASS/FAIL
        for i in range(16):
            sk = f"burst_{i:02d}_task"
            bus.on_turn_start(sk, "T1")
            bus.on_sse_delta(sk, reasoning="checking bug ", ttft_ms=42.0)
            bus.on_tool_start(sk, "read", "app.py")
            bus.on_sse_delta(sk, content="fixed cleanly", ttft_ms=42.0)
            bus.on_request_done(sk, completion_tokens=20, decode_tok_s=115.0, valid_tools=1, total_tools=1)
            bus.on_unittest_start(sk)
            bus.on_session_complete(sk, passed=(i != 15), unittest_passed=(i != 15), tool_count=1)

        # Drive next 16 sessions (16..31) -> must recycle all 16 panes cleanly!
        for i in range(16, 32):
            sk = f"burst_{i:02d}_task"
            bus.on_turn_start(sk, "T1")
            bus.on_sse_delta(sk, reasoning="wave2 think ", ttft_ms=35.0)
            bus.on_sse_delta(sk, content="wave2 patch ", ttft_ms=35.0)
            bus.on_request_done(sk, completion_tokens=18, decode_tok_s=120.0, valid_tools=1, total_tools=1)
            bus.on_session_complete(sk, passed=True, unittest_passed=True, tool_count=1)

        bus.on_session_cancelled("cancel_00")
        bus.publish_health({
            "kv_pages_total": 90000,
            "kv_pages_used": 2048,
            "kv_page_tokens": 16,
            "prefix_cache_hits": 24,
            "protected_prefix_checkpoints": 4,
            "spec_dflash2_steps": 5,
            "spec_batch_mtp_steps": 60,
            "spec_drafted_tokens": 500,
            "spec_accepted_tokens": 350,
            "gpu_allocated_gb": 47.2,
        })
        bus_summary = bus.finalize()
        owners_final = bus.slot_owner_snapshot()
        assert set(owners_final) == {f"burst_{i:02d}_task" for i in range(16, 32)}, (
            f"Expected slots 0..15 recycled to sessions 16..31, got {owners_final}"
        )
        assert bus_summary["slot_bindings"] >= 32, f"Expected >=32 slot bindings, got {bus_summary}"
        assert bus_summary["passed"] == 31 and bus_summary["failed"] == 1
        assert bus_summary["valid_tools"] == 32 and bus_summary["total_tools"] == 32

        ev_lines = [
            json.loads(ln)
            for ln in open(bus.events_path, "r", encoding="utf-8").read().splitlines()
            if ln.strip()
        ]
        ev_types = {e["ev"] for e in ev_lines}
        for req_ev in ("slot_bind", "state", "tok", "tool", "done", "health"):
            assert req_ev in ev_types, f"Missing event type {req_ev!r} in events.jsonl: {ev_types}"
        slot_vals = {e["slot"] for e in ev_lines if "slot" in e}
        assert slot_vals == set(range(16)), f"Expected slot ids 0..15, got {slot_vals}"

        # Test TelemetryProxy `/s/<session_key>/v1/chat/completions` live SSE hook routing
        seen_upstream_paths: list[str] = []

        class _HookSSEHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                seen_upstream_paths.append(self.path)
                cl = int(self.headers.get("Content-Length", "0") or "0")
                if cl > 0:
                    self.rfile.read(cl)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    {"choices": [{"index": 0, "delta": {"reasoning_content": "plan "}}]},
                    {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read", "arguments": "{\"path\":\"a.py\"}"}}]}}]},
                    {"choices": [{"index": 0, "delta": {"content": "done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
                ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        hook_srv = _ThreadingHTTPServer(("127.0.0.1", 0), _HookSSEHandler)
        hook_port = hook_srv.server_address[1]
        hook_thr = threading.Thread(target=hook_srv.serve_forever, daemon=True)
        hook_thr.start()
        hook_proxy = TelemetryProxy(f"http://127.0.0.1:{hook_port}")
        hook_bus_dir = tempfile.mkdtemp(prefix="sparkles-proxy-bus-test-")
        hook_proxy.start()
        try:
            hbus = GridEventBus(hook_bus_dir, tier="256k", concurrency=4, rows=2, cols=2, model_label="Qwen4-35B-A3B")
            hbus.register_sessions([("sess_alpha", "sess_alpha")])
            hook_proxy.set_event_bus(hbus)
            req = urllib.request.Request(
                f"{hook_proxy.base_url}/s/sess_alpha/v1/chat/completions",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                resp.read()
            assert hook_proxy.wait_quiescent(timeout_s=2.0, quiet_s=0.05)
            hbus_sum = hbus.finalize()
            assert seen_upstream_paths == ["/v1/chat/completions"], f"Prefix not stripped: {seen_upstream_paths}"
            hrecs = hook_proxy.snapshot_records()
            assert len(hrecs) == 1 and hrecs[0]["session_key"] == "sess_alpha"
            assert hbus_sum["total_tokens"] == 2 and hbus_sum["valid_tools"] == 1
        finally:
            hook_proxy.set_event_bus(None)
            hook_proxy.stop()
            hook_srv.shutdown()
            hook_srv.server_close()
            hook_thr.join(timeout=2.0)
            shutil.rmtree(hook_bus_dir, ignore_errors=True)

        # Replay recorded c32 -> 16-pane trace through tools/rex_showcase.py --replay --headless
        repo_root = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", "..", ".."))
        showcase_py = os.path.join(repo_root, "tools", "rex_showcase.py")
        if os.path.isfile(showcase_py):
            rp = subprocess.run(
                [
                    sys.executable,
                    showcase_py,
                    "--replay",
                    bus_dir,
                    "--headless",
                    "--speed",
                    "50",
                    "--pre-delay",
                    "0",
                    "--hold-seconds",
                    "0",
                    "--timeout",
                    "30",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=35.0,
            )
            assert rp.returncode == 0, (
                f"rex_showcase.py --replay --headless failed (rc={rp.returncode}):\n"
                f"stdout={rp.stdout}\nstderr={rp.stderr}"
            )
        print("[self-test] GridEventBus c32->16 recycling + TelemetryProxy routing + rex_showcase --replay: PASS")
    finally:
        shutil.rmtree(bus_dir, ignore_errors=True)

    assert rex_orch.run_selftest() == 0, "rex_orch self-test failed!"

    print("[self-test] ALL PURE-CPU SELF-TESTS PASSED!")
    return 0


# ---------------------------------------------------------------------------
# Entrypoint for both standalone CLI and `drive.py --feature opencode-stress`
# ---------------------------------------------------------------------------

def drive_opencode_stress_feature(
    base_url: str,
    evidence_dir: str,
    ev: dict[str, Any],
    tiers: list[str] | None = None,
    max_batch: int = 0,
    c128k: int = 0,
    c256k: int = 0,
    c1m: int = 0,
    cancel_count: int = -1,
    seed: int = 42,
    model: str = "",
    baseline_url: str = "",
    save_baseline: str = "",
    compare_baseline: str = "",
    state_dir: str | None = None,
    timeout_s: float = 180.0,
    use_rex: bool = False,
    rex_session: str = rex_orch.DEFAULT_SESSION,
    watch_tui: bool | None = None,
    tui_mode: str = "grid",
    keep_open_on_fail: bool = True,
) -> None:
    selected_tiers = tiers or ["burst", "128k", "256k", "1m"]
    baseline_bundle: dict[str, Any] | None = None

    if baseline_url:
        base_ev_dir = os.path.join(evidence_dir, "opencode-stress", "baseline-run")
        print(f"[opencode-stress] Running baseline pass against {baseline_url} (seed={seed})...")
        base_sum, base_traces = run_suite_against_url(
            url=baseline_url,
            tiers=selected_tiers,
            seed=seed,
            evidence_dir=base_ev_dir,
            model_override=model,
            max_batch=max_batch,
            c128k=c128k,
            c256k=c256k,
            c1m=c1m,
            cancel_count=cancel_count,
            timeout_s=timeout_s,
            use_rex=use_rex,
            rex_session=rex_session,
            watch_tui=watch_tui,
            tui_mode=tui_mode,
            keep_open_on_fail=keep_open_on_fail,
        )
        baseline_bundle = build_baseline_bundle(base_sum, base_traces)
        base_bundle_path = save_baseline or os.path.join(evidence_dir, "opencode-stress", "baseline_bundle.json")
        os.makedirs(os.path.dirname(os.path.abspath(base_bundle_path)), exist_ok=True)
        with open(base_bundle_path, "w", encoding="utf-8") as f:
            json.dump(baseline_bundle, f, indent=2)
        ev["baseline_bundle_path"] = base_bundle_path
    elif compare_baseline:
        with open(compare_baseline, "r", encoding="utf-8") as f:
            baseline_bundle = json.load(f)
        ev["compared_against_baseline"] = compare_baseline

    summary, traces = run_suite_against_url(
        url=base_url,
        tiers=selected_tiers,
        seed=seed,
        evidence_dir=evidence_dir,
        model_override=model,
        max_batch=max_batch,
        c128k=c128k,
        c256k=c256k,
        c1m=c1m,
        cancel_count=cancel_count,
        timeout_s=timeout_s,
        state_dir=state_dir,
        use_rex=use_rex,
        rex_session=rex_session,
        watch_tui=watch_tui,
        tui_mode=tui_mode,
        keep_open_on_fail=keep_open_on_fail,
    )
    cand_bundle = build_baseline_bundle(summary, traces)

    if save_baseline and not baseline_url:
        os.makedirs(os.path.dirname(os.path.abspath(save_baseline)), exist_ok=True)
        with open(save_baseline, "w", encoding="utf-8") as f:
            json.dump(cand_bundle, f, indent=2)
        ev["saved_baseline_path"] = save_baseline
        print(f"[opencode-stress] Saved baseline bundle to {save_baseline}")

    ev["summary"] = summary
    ev["gate"] = summary["gate"]

    if baseline_bundle is not None:
        rep = compare_baseline_and_candidate(
            baseline_bundle,
            cand_bundle,
            out_dir=os.path.join(evidence_dir, "opencode-stress"),
        )
        ev["regression_report"] = rep
        print(
            f"[opencode-stress] Regression report written to {rep['report_md_path']} "
            f"(zero_regression={rep['zero_regression']})"
        )
        if not rep["zero_regression"]:
            raise AssertionError(
                f"Baseline regression or gate failure detected: regressions={rep['regressions']}, "
                f"gate={summary['gate']['checks']}"
            )

    if not summary["all_passed"]:
        failed_checks = [k for k, v in summary["gate"]["checks"].items() if not v]
        raise AssertionError(
            f"opencode-stress hard gate failed on checks {failed_checks}: totals={summary['gate']['totals']}"
        )


def parse_tiers_arg(raw: str) -> list[str]:
    valid = ("burst", "128k", "256k", "1m")
    out = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not out:
        raise ValueError("--tiers must specify at least one tier")
    for t in out:
        if t not in valid:
            raise ValueError(f"Invalid tier {t!r}; expected subset of {valid}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Real-World OpenCode E2E Stress & Baseline Trace-Diff Suite for Sparkles"
    )
    ap.add_argument("--url", default="", help="Candidate OpenAI-compatible server URL (http://host:port or .../v1)")
    ap.add_argument("--model", default="", help="Override served model ID (auto-discovered from /v1/models by default)")
    ap.add_argument(
        "--tiers",
        default="burst,128k,256k,1m",
        help="Comma-separated tiers to run: burst,128k,256k,1m (default: all 4)",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Shortcut for fast smoke check: --tiers burst --max-batch 4 --cancel-count 1",
    )
    ap.add_argument("--max-batch", type=int, default=0, help="Burst tier concurrency (0 = auto from /health)")
    ap.add_argument("--c128k", type=int, default=0, help="128K tier concurrency (0 = auto from /health kv_pages)")
    ap.add_argument("--c256k", type=int, default=0, help="256K tier concurrency (0 = auto from /health kv_pages)")
    ap.add_argument("--c1m", type=int, default=0, help="1M tier concurrency (0 = auto from /health kv_pages)")
    ap.add_argument("--cancel-count", type=int, default=-1, help="Mid-stream cancel probes in burst tier (-1 = auto)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed for reproducible tasks & baseline diffing")
    ap.add_argument("--timeout-s", type=float, default=180.0, help="Base per-turn OpenCode timeout in seconds")
    ap.add_argument("--evidence-dir", default="", help="Directory to write opencode-stress/ summary, traces, & reports")
    ap.add_argument("--state-dir", default="", help="Optional launch.sh state dir containing server.pid for RSS/FD leak checks")
    ap.add_argument("--baseline-url", default="", help="Run same seeded tasks against baseline server (vLLM/SGLang/base Sparkles) & diff")
    ap.add_argument("--save-baseline", default="", help="Save run results as a reusable baseline JSON bundle")
    ap.add_argument("--compare-baseline", default="", help="Compare candidate run against a previously saved baseline JSON bundle")
    ap.add_argument("--rex", action="store_true", help="Orchestrate live progress & spotlight OpenCode TUI inside Rex session")
    ap.add_argument("--rex-session", default=rex_orch.DEFAULT_SESSION, help=f"Rex session name (default: {rex_orch.DEFAULT_SESSION})")
    ap.add_argument("--watch-tui", dest="watch_tui", action="store_true", default=None, help="Attach real live native OpenCode TUI for wave spotlight session (default ON with --rex)")
    ap.add_argument("--no-watch-tui", dest="watch_tui", action="store_false", help="Disable live OpenCode TUI split even when --rex is set")
    ap.add_argument(
        "--tui-mode",
        default="grid",
        choices=["grid", "full", "compact", "mini"],
        help="Live Rex TUI mode: grid (multi-pane 2x2/2x4/4x4, c1 auto-spotlight), full (`opencode`), or compact/mini (`opencode mini`)",
    )
    ap.add_argument("--keep-open-on-fail", dest="keep_open_on_fail", action="store_true", default=True, help="Keep Rex panes open on wave/gate failure for inspection (default: true)")
    ap.add_argument("--no-keep-open-on-fail", dest="keep_open_on_fail", action="store_false", help="Always close Rex panes even on failure")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-tests (zero GPU) and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_cpu_selftest()

    if not args.url or not args.evidence_dir:
        ap.error("--url and --evidence-dir are required unless --self-test is passed")

    tiers = ["burst"] if args.quick else parse_tiers_arg(args.tiers)
    max_batch = args.max_batch if args.max_batch > 0 else (4 if args.quick else 0)
    cancel_count = args.cancel_count if args.cancel_count >= 0 else (1 if args.quick else -1)
    use_rex = bool(args.rex or (args.watch_tui is True))

    ev: dict[str, Any] = {"feature": "opencode-stress", "passed": False}
    try:
        drive_opencode_stress_feature(
            base_url=args.url,
            evidence_dir=args.evidence_dir,
            ev=ev,
            tiers=tiers,
            max_batch=max_batch,
            c128k=args.c128k,
            c256k=args.c256k,
            c1m=args.c1m,
            cancel_count=cancel_count,
            seed=args.seed,
            model=args.model,
            baseline_url=args.baseline_url,
            save_baseline=args.save_baseline,
            compare_baseline=args.compare_baseline,
            state_dir=args.state_dir or None,
            timeout_s=args.timeout_s,
            use_rex=use_rex,
            rex_session=args.rex_session,
            watch_tui=args.watch_tui,
            tui_mode=args.tui_mode,
            keep_open_on_fail=args.keep_open_on_fail,
        )
        ev["passed"] = True
        print(f"[opencode-stress] PASS -> {os.path.join(args.evidence_dir, 'opencode-stress', 'summary.json')}")
        return 0
    except Exception as exc:
        ev["passed"] = False
        ev["error"] = str(exc)
        ev["traceback"] = traceback.format_exc()
        print(f"[opencode-stress] FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
