#!/usr/bin/env python3
"""
test_sparkles_top_e2e.py — end-to-end tests for the compiled sparkles CLI
(build/sparkles). Stdlib-only Python 3.

Spins up two mock Sparkles HTTP servers on ephemeral loopback ports:
  Server A: full /stats + /health with active prefill/decode/warm slots and
            counters that increment on every poll (live tok/s sparklines).
  Server B: legacy server serving ONLY /health (404 on /stats) to prove
            backwards compatibility.

Writes realistic session-<pid>-<port>.json files into a temp SPARKLES_RUN_DIR
(using the real /proc/self/stat starttime of this Python process so the CLI's
liveness + PID-reuse checks pass), plus one stale dead-PID session file that
must be filtered out.

Usage:
    python3 tests/test_sparkles_top_e2e.py [path-to-sparkles-binary]
"""

import base64
import fcntl
import hashlib
import json
import os
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------------------
# Test framework
# ---------------------------------------------------------------------------

CHECKS_RUN = 0
CHECKS_FAILED = 0
CURRENT_TEST = ""


def check(cond, msg=""):
    global CHECKS_RUN, CHECKS_FAILED
    CHECKS_RUN += 1
    if not cond:
        CHECKS_FAILED += 1
        print(f"FAIL [{CURRENT_TEST}]: {msg or cond}", file=sys.stderr)


def run_test(fn):
    global CURRENT_TEST
    CURRENT_TEST = fn.__name__
    print(f"--- {fn.__name__} ---")
    fn()


# ---------------------------------------------------------------------------
# Mock Sparkles servers
# ---------------------------------------------------------------------------

class MockStatsHandler(BaseHTTPRequestHandler):
    """Server A: full /stats + /health with incrementing counters."""

    protocol_version = "HTTP/1.1"

    # Class-level state shared across requests
    total_decode_tokens = 100000
    total_prefill_tokens = 50000
    total_requests = 100
    poll_count = 0
    lock = threading.Lock()

    def log_message(self, fmt, *args):
        pass  # silence

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/stats":
            with MockStatsHandler.lock:
                MockStatsHandler.poll_count += 1
                # Increment counters so live tok/s rates light up
                MockStatsHandler.total_decode_tokens += 500
                MockStatsHandler.total_prefill_tokens += 200
                MockStatsHandler.total_requests += 2
                snap = self._build_stats()
            self._send_json(snap)
        elif self.path == "/health":
            self._send_json(self._build_health())
        else:
            self._send_json({"error": "not found"}, status=404)

    def _build_health(self):
        return {
            "status": "ok",
            "model": "Model-Alpha",
            "model_arch": "m5",
            "max_batch": 8,
            "max_ctx": 65536,
            "paged_kv": True,
            "has_vision": False,
            "kv_page_tokens": 16,
            "active_slots": 3,
            "decoding_slots": 2,
            "prefilling_slots": 1,
            "idle_warm_slots": 1,
            "waiting_requests": 2,
            "kv_pages_used": 400,
            "kv_pages_total": 1024,
            "total_requests": MockStatsHandler.total_requests,
            "total_prefill_tokens": MockStatsHandler.total_prefill_tokens,
            "total_decode_tokens": MockStatsHandler.total_decode_tokens,
            "pid": os.getpid(),
            "host": "127.0.0.1",
            "port": self.server.server_port,
            "uptime_sec": 3600,
            "session_id": "session-alpha-0001",
            "chat_template_mode": "jinja",
            "pcore_affinity": "performance",
            "gpu_allocated_gb": 12.5,
        }

    def _build_stats(self):
        snap = self._build_health()
        snap.update({
            "max_queue": 32,
            "kv_nvfp4": True,
            "dflash2": True,
            "mtp_enabled": True,
            "dense_mode": "nvfp4",
            "prefix_checkpoints": 10,
            "protected_prefix_checkpoints": 4,
            "prefix_cache_hits": 1000,
            "visible_cache_hits": 500,
            "slot_affinity_hits": 250,
            "prefix_coalesce_hits": 75,
            "total_cached_tokens": 99999,
            "spec_dflash2_steps": 100,
            "spec_batch_mtp_steps": 50,
            "spec_drafted_tokens": 500,
            "spec_accepted_tokens": 400,
            "mixed_piggyback_waves": 7,
            "mixed_piggyback_decode_tokens": 350,
            "kv_disk_enabled": True,
            "kv_disk_entries": 5,
            "kv_disk_used_mb": 256.5,
            "kv_disk_hits": 30,
            "kv_disk_spills": 3,
            "timestamp_ms": int(time.time() * 1000),
            "slots": [
                {
                    "slot_id": 0, "state": 2, "request_id": 101,
                    "prompt_tokens": 128, "prefill_done": 128,
                    "cached_tokens": 64, "generated_tokens": 45 + MockStatsHandler.poll_count,
                    "max_tokens": 256, "kv_pages": 12,
                    "elapsed_ms": 1500.0, "ttft_ms": 85.0,
                    "decode_tok_s": 32.5,
                },
                {
                    "slot_id": 1, "state": 2, "request_id": 102,
                    "prompt_tokens": 256, "prefill_done": 256,
                    "cached_tokens": 0, "generated_tokens": 10 + MockStatsHandler.poll_count,
                    "max_tokens": 512, "kv_pages": 20,
                    "elapsed_ms": 500.0, "ttft_ms": 120.0,
                    "decode_tok_s": 28.0,
                },
                {
                    "slot_id": 2, "state": 1, "request_id": 103,
                    "prompt_tokens": 1024, "prefill_done": 512,
                    "cached_tokens": 128, "generated_tokens": 0,
                    "max_tokens": 128, "kv_pages": 40,
                    "elapsed_ms": 200.0, "ttft_ms": 0.0,
                    "decode_tok_s": 0.0,
                },
                {
                    "slot_id": 3, "state": 3, "request_id": 0,
                    "prompt_tokens": 0, "prefill_done": 0,
                    "cached_tokens": 0, "generated_tokens": 0,
                    "max_tokens": 0, "kv_pages": 4,
                    "elapsed_ms": 0.0, "ttft_ms": 0.0,
                    "decode_tok_s": 0.0,
                },
            ],
        })
        return snap


class MockLegacyHandler(BaseHTTPRequestHandler):
    """Server B: legacy server — ONLY /health, 404 on /stats."""

    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json({
                "status": "ok",
                "model": "Model-Beta-Legacy",
                "model_arch": "qwen4",
                "max_batch": 4,
                "max_ctx": 32768,
                "paged_kv": True,
                "has_vision": False,
                "kv_page_tokens": 16,
                "active_slots": 1,
                "decoding_slots": 1,
                "prefilling_slots": 0,
                "idle_warm_slots": 0,
                "waiting_requests": 0,
                "kv_pages_used": 100,
                "kv_pages_total": 512,
                "total_requests": 10,
                "total_prefill_tokens": 500,
                "total_decode_tokens": 5000,
                "pid": os.getpid(),
                "host": "127.0.0.1",
                "port": self.server.server_port,
                "uptime_sec": 120,
                "session_id": "session-beta-0002",
                "chat_template_mode": "native",
                "pcore_affinity": "auto",
                "gpu_allocated_gb": 4.0,
            })
        else:
            # /stats and everything else → 404
            self._send_json({"error": "not found"}, status=404)


def start_mock_server(handler_class):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


# ---------------------------------------------------------------------------
# Session registry helpers
# ---------------------------------------------------------------------------

def read_proc_starttime(pid):
    """Read /proc/<pid>/stat field 22 (starttime in clock ticks)."""
    with open(f"/proc/{pid}/stat", "r") as f:
        data = f.read()
    # comm (field 2) may contain spaces/parens; find the LAST ')'
    rparen = data.rfind(")")
    if rparen < 0:
        return 0
    fields = data[rparen + 1:].split()
    # fields[0] is state (field 3), so field 22 is at index 22 - 3 = 19
    return int(fields[19])


def write_session_file(run_dir, session_id, pid, starttime, port, model,
                       arch="test-arch", started_at=None):
    if started_at is None:
        started_at = int(time.time())
    fname = f"session-{session_id}.json"
    path = os.path.join(run_dir, fname)
    with open(path, "w") as f:
        json.dump({
            "session_id": session_id,
            "pid": pid,
            "starttime": starttime,
            "host": "127.0.0.1",
            "port": port,
            "model": model,
            "arch": arch,
            "started_at": started_at,
        }, f)
    return path


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------

SPARKLES_BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "build/sparkles")
RUN_DIR = None
PORT_A = None
PORT_B = None
SERVER_A = None
SERVER_B = None
SESSION_ID_A = "session-alpha-0001"
SESSION_ID_B = "session-beta-0002"


def cli_env():
    env = dict(os.environ)
    env["SPARKLES_RUN_DIR"] = RUN_DIR
    env.pop("SPARKLES_SERVER_BIN", None)
    return env


def run_cli(args, timeout=15, input_data=None):
    """Run the CLI and return (returncode, stdout, stderr)."""
    result = subprocess.run(
        [SPARKLES_BIN] + args,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=cli_env(),
        input=input_data,
    )
    return result.returncode, result.stdout, result.stderr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_version_and_help():
    rc, out, err = run_cli(["--version"])
    check(rc == 0, f"--version rc={rc}")
    check("sparkles" in out.lower(), f"--version output: {out!r}")
    check("0.1.0" in out, f"--version should print version: {out!r}")

    rc, out, err = run_cli(["--help"])
    check(rc == 0, f"--help rc={rc}")
    check("sparkles" in out.lower(), "--help should mention sparkles")
    check("top" in out, "--help should list top command")
    check("ps" in out, "--help should list ps command")
    check("health" in out, "--help should list health command")
    check("serve" in out, "--help should list serve command")

    rc, out, err = run_cli(["top", "--help"])
    check(rc == 0, f"top --help rc={rc}")
    check("--attach" in out, "top --help should document --attach")
    check("--json" in out, "top --help should document --json")
    check("--once" in out, "top --help should document --once")

    rc, out, err = run_cli(["ps", "--help"])
    check(rc == 0, f"ps --help rc={rc}")

    rc, out, err = run_cli(["health", "--help"])
    check(rc == 0, f"health --help rc={rc}")

    # Unknown command
    rc, out, err = run_cli(["nonexistent-command"])
    check(rc != 0, "unknown command should fail")


def test_ps_text():
    rc, out, err = run_cli(["ps"])
    check(rc == 0, f"ps rc={rc} stderr={err}")
    # Both live sessions should be listed
    check(SESSION_ID_A in out or "session-alpha" in out,
          f"ps should list session A: {out!r}")
    check(SESSION_ID_B in out or "session-beta" in out,
          f"ps should list session B: {out!r}")
    # Stale dead-PID session must be omitted
    check("dead-session" not in out,
          f"ps should NOT list stale session: {out!r}")
    check("Model-Alpha" in out, f"ps should show model A: {out!r}")
    check("Model-Beta-Legacy" in out, f"ps should show model B: {out!r}")


def test_ps_json():
    rc, out, err = run_cli(["ps", "--json"])
    check(rc == 0, f"ps --json rc={rc} stderr={err}")
    try:
        sessions = json.loads(out)
    except json.JSONDecodeError as e:
        check(False, f"ps --json invalid JSON: {e}\n{out!r}")
        return
    check(isinstance(sessions, list), "ps --json should be a JSON array")
    # Filter to only our two test sessions (ignore any real sparkles_server)
    ours = [s for s in sessions
            if s.get("session_id") in (SESSION_ID_A, SESSION_ID_B)]
    check(len(ours) == 2,
          f"ps --json should have exactly 2 test sessions, got {len(ours)}: {ours}")
    check(not any(s.get("session_id") == "dead-session-999" for s in sessions),
          "ps --json should NOT include stale session")

    ids = {s["session_id"] for s in ours}
    check(SESSION_ID_A in ids, f"missing session A in {ids}")
    check(SESSION_ID_B in ids, f"missing session B in {ids}")

    for s in ours:
        check("pid" in s, f"session missing pid: {s}")
        check("host" in s, f"session missing host: {s}")
        check("port" in s, f"session missing port: {s}")
        check("model" in s, f"session missing model: {s}")
        check("alive" in s, f"session missing alive: {s}")
        check("reachable" in s, f"session missing reachable: {s}")
        check(s.get("alive") is True, f"session should be alive: {s}")
        check(s.get("reachable") is True,
          f"session should be reachable (mock server running): {s}")

    sa = next(s for s in ours if s["session_id"] == SESSION_ID_A)
    check(sa["port"] == PORT_A, f"session A port {sa['port']} != {PORT_A}")
    check(sa["model"] == "Model-Alpha", f"session A model: {sa['model']}")
    sb = next(s for s in ours if s["session_id"] == SESSION_ID_B)
    check(sb["port"] == PORT_B, f"session B port {sb['port']} != {PORT_B}")
    check(sb["model"] == "Model-Beta-Legacy", f"session B model: {sb['model']}")


def test_health_attach():
    # health --attach (auto-discover): picks first reachable session
    rc, out, err = run_cli(["health", "--attach"])
    check(rc == 0, f"health --attach rc={rc} stderr={err}")
    check("Endpoint:" in out, f"health output should have Endpoint: {out!r}")
    check("Status:" in out, f"health output should have Status: {out!r}")
    check("Model:" in out, f"health output should have Model: {out!r}")

    # health --attach <portB> --json: explicit port, legacy server
    rc, out, err = run_cli(["health", "--attach", str(PORT_B), "--json"])
    check(rc == 0, f"health --attach {PORT_B} --json rc={rc} stderr={err}")
    try:
        doc = json.loads(out)
    except json.JSONDecodeError as e:
        check(False, f"health --json invalid JSON: {e}\n{out!r}")
        return
    check(doc.get("ok") is True, f"health --json ok: {doc}")
    check(doc.get("has_stats_endpoint") is False,
          f"Server B should use /health fallback: {doc}")
    check(doc.get("model") == "Model-Beta-Legacy",
          f"health --json model: {doc.get('model')}")


def test_top_once_no_color():
    rc, out, err = run_cli(["top", "--attach", "--once", "--no-color"])
    check(rc == 0, f"top --once rc={rc} stderr={err}")
    check(len(out) > 0, "top --once should produce output")
    # Should contain model name (auto-discover picks a reachable session)
    check("Model-" in out, f"top --once should show model: {out[:200]!r}")
    # Should contain slots/KV info
    check("KV" in out, f"top --once should show KV: {out[:200]!r}")
    # Should contain footer
    check("[q]" in out, f"top --once should show footer: {out[-200:]!r}")
    # No ANSI escapes with --no-color
    check("\x1b[" not in out, "top --once --no-color should have no ANSI escapes")


def test_top_once_ascii():
    rc, out, err = run_cli(["top", "--attach", "--once", "--ascii", "--no-color"])
    check(rc == 0, f"top --once --ascii rc={rc} stderr={err}")
    check(len(out) > 0, "top --once --ascii should produce output")
    # Pure ASCII check: no bytes >= 0x80.
    raw = out.encode("utf-8", errors="replace")
    has_high = any(b >= 0x80 for b in raw)
    check(not has_high, "top --once --ascii should be pure ASCII")
    check(out.count("[PagedKV]") == 1,
          f"[PagedKV] badge should appear once, got {out.count('[PagedKV]')}")
    # ASCII box-drawing: should use + - | instead of Unicode box chars
    check("─" not in out, "--ascii should not use Unicode box chars")


def test_top_attach_port_json():
    # Server A: full /stats endpoint
    rc, out, err = run_cli(["top", "--attach", str(PORT_A), "--json"])
    check(rc == 0, f"top --attach {PORT_A} --json rc={rc} stderr={err}")
    try:
        doc = json.loads(out)
    except json.JSONDecodeError as e:
        check(False, f"top --json invalid JSON: {e}\n{out!r}")
        return
    check(doc.get("ok") is True, f"top --json ok: {doc.get('ok')}")
    check(doc.get("has_stats_endpoint") is True,
          f"Server A should have /stats: {doc.get('has_stats_endpoint')}")
    check(doc.get("model") == "Model-Alpha",
          f"model: {doc.get('model')}")
    slots = doc.get("slots", [])
    check(len(slots) == 4, f"expected 4 slots, got {len(slots)}")
    check("rates" in doc, "JSON should have rates object")
    rates = doc.get("rates", {})
    check("decode_tok_s" in rates, "rates should have decode_tok_s")
    check("decode_tok_s_ema" in rates, "rates should have decode_tok_s_ema")
    check("prefill_tok_s" in rates, "rates should have prefill_tok_s")
    check("system" in doc, "JSON should have system object")
    sysm = doc.get("system", {})
    check("mem_total_gb" in sysm, "system should have mem_total_gb")
    check(sysm.get("mem_total_gb", 0) > 0, "mem_total_gb should be > 0")
    # Slot details
    if len(slots) >= 3:
        check(slots[0].get("state") == 2, f"slot 0 should be DECODE: {slots[0]}")
        check(slots[2].get("state") == 1, f"slot 2 should be PREFILL: {slots[2]}")
        check(slots[0].get("decode_tok_s", 0) > 0,
              f"slot 0 should have decode_tok_s > 0: {slots[0]}")


def test_top_attach_portb_json_fallback():
    # Server B: legacy /health only → automatic fallback
    rc, out, err = run_cli(["top", "--attach", str(PORT_B), "--json"])
    check(rc == 0, f"top --attach {PORT_B} --json rc={rc} stderr={err}")
    try:
        doc = json.loads(out)
    except json.JSONDecodeError as e:
        check(False, f"top --json invalid JSON: {e}\n{out!r}")
        return
    check(doc.get("ok") is True, f"top --json ok: {doc.get('ok')}")
    check(doc.get("has_stats_endpoint") is False,
          f"Server B should fall back to /health: {doc.get('has_stats_endpoint')}")
    check(doc.get("model") == "Model-Beta-Legacy",
          f"model: {doc.get('model')}")
    slots = doc.get("slots", [])
    check(len(slots) == 0,
          f"/health fallback should have no slots, got {len(slots)}")


def test_top_attach_session_prefix():
    # Attach via session_id prefix
    prefix = SESSION_ID_A[:12]  # "session-alph"
    rc, out, err = run_cli(["top", "--attach", prefix, "--once", "--no-color"])
    check(rc == 0, f"top --attach {prefix} rc={rc} stderr={err}")
    check("Model-Alpha" in out,
          f"session prefix attach should reach Server A: {out[:300]!r}")


def test_top_jsonl_stream():
    """top --attach --jsonl -i 100: read 3 lines, SIGINT, verify JSON + rates."""
    proc = subprocess.Popen(
        [SPARKLES_BIN, "top", "--attach", str(PORT_A), "--jsonl", "-i", "100"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=cli_env(),
        text=True,
    )

    lines = []
    deadline = time.time() + 10.0
    try:
        while len(lines) < 3 and time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line:
                lines.append(line)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    check(len(lines) >= 3,
          f"jsonl should produce >= 3 lines, got {len(lines)}")

    docs = []
    for i, line in enumerate(lines[:3]):
        try:
            docs.append(json.loads(line))
        except json.JSONDecodeError as e:
            check(False, f"jsonl line {i} invalid JSON: {e}\n{line!r}")

    if len(docs) >= 3:
        for i, d in enumerate(docs):
            check(d.get("ok") is True, f"jsonl line {i} ok: {d.get('ok')}")
            check("rates" in d, f"jsonl line {i} should have rates")
        # Line 0 establishes baseline (rate = 0).
        # Lines 1+ should have decode_tok_s > 0 (counters increment each poll).
        r1 = docs[1].get("rates", {}).get("decode_tok_s", 0)
        check(r1 > 0,
              f"jsonl line 1 decode_tok_s should be > 0, got {r1}")
        r2 = docs[2].get("rates", {}).get("decode_tok_s", 0)
        check(r2 > 0,
              f"jsonl line 2 decode_tok_s should be > 0, got {r2}")

    rc = proc.returncode
    check(rc == 0, f"jsonl exit code after SIGINT: {rc}")


# ---------------------------------------------------------------------------
# PTY interactive test
# ---------------------------------------------------------------------------

def read_pty_available(fd, timeout_ms):
    """Read whatever is available on the PTY master within timeout_ms."""
    buf = b""
    deadline = time.time() + timeout_ms / 1000.0
    while time.time() < deadline:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        r, _, _ = select.select([fd], [], [], min(remaining, 0.1))
        if r:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
    return buf


def test_top_interactive_pty():
    """Interactive PTY test: alt-screen, synchronized output, key handling."""
    master, slave = pty.openpty()

    # Set window size to 120x35 (cols x rows)
    winsz = struct.pack("HHHH", 35, 120, 0, 0)
    fcntl.ioctl(slave, termios.TIOCSWINSZ, winsz)

    env = cli_env()
    env["TERM"] = "xterm-256color"
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"

    proc = subprocess.Popen(
        [SPARKLES_BIN, "top", "--attach", "-i", "100"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)

    captured = b""
    exited_cleanly = False

    try:
        # Phase 1: wait for initial frames (alt-screen enter + first render)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            chunk = read_pty_available(master, 200)
            captured += chunk
            if b"\x1b[?1049h" in captured and b"Model-" in captured:
                break

        check(b"\x1b[?1049h" in captured,
              "PTY: alt-screen enter (\x1b[?1049h) not found")
        check(b"\x1b[?25l" in captured,
              "PTY: cursor hide (\x1b[?25l) not found")
        check(b"\x1b[?2026h" in captured,
              "PTY: synchronized output begin (\x1b[?2026h) not found")
        check(b"Model-" in captured,
              f"PTY: model name not found in output: {captured[-500:]!r}")

        # Phase 2: send keys with small delays
        def send_keys(keys, delay=0.3):
            nonlocal captured
            for k in keys:
                os.write(master, k)
                time.sleep(delay)
                captured += read_pty_available(master, 150)

        # p = pause, p = unpause
        send_keys([b"p"])
        check(b"PAUSED" in captured,
              "PTY: 'p' should show PAUSED status")
        send_keys([b"p"])

        # s = open session picker
        send_keys([b"s"])
        check(b"Session Picker" in captured or b"picker" in captured.lower(),
              "PTY: 's' should open session picker")

        # j = move down in picker, \r = attach to selected (Server B)
        send_keys([b"j"])
        send_keys([b"\r"], delay=0.5)

        # After attaching to Server B, the model should change to Model-Beta-Legacy
        # (give it a moment to poll the new session)
        time.sleep(0.5)
        captured += read_pty_available(master, 500)
        check(b"Model-Beta-Legacy" in captured or b"Model-Beta" in captured,
              f"PTY: after picker attach, should show Server B model. "
              f"Tail: {captured[-800:]!r}")

        # ? = open help overlay
        send_keys([b"?"])
        check(b"Help" in captured,
              "PTY: '?' should open help overlay")

        # Any non-quit key closes help overlay (matches "Press any key to close")
        send_keys([b"x"])

        # q = quit
        os.write(master, b"q")
        deadline = time.time() + 3.0
        while time.time() < deadline:
            chunk = read_pty_available(master, 200)
            captured += chunk
            if proc.poll() is not None:
                break

        # Wait for process exit
        try:
            proc.wait(timeout=2.0)
            exited_cleanly = True
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        # Drain remaining output
        captured += read_pty_available(master, 500)

    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)

    check(exited_cleanly, "PTY: process should exit cleanly within 2s of 'q'")
    check(proc.returncode == 0,
          f"PTY: exit code should be 0, got {proc.returncode}")
    check(b"\x1b[?1049l" in captured,
          "PTY: alt-screen exit (\x1b[?1049l) not found")
    check(b"\x1b[?25h" in captured,
          "PTY: cursor restore (\x1b[?25h) not found")
    # Raw mode disables OPOST, so interactive frames must emit \r\n line endings
    check(b"\x1b[K\r\n" in captured,
          "PTY: raw-mode frames must use CRLF (\\r\\n) line endings")
    check(b"\x1b[K\n" not in captured,
          "PTY: bare LF (\\n without \\r) found after clear-to-EOL in raw mode")
    # Verify every LF inside synchronized frames (\x1b[?2026h..\x1b[?2026l) is preceded by CR
    bare_lf = 0
    pos = 0
    while True:
        s_idx = captured.find(b"\x1b[?2026h", pos)
        if s_idx < 0:
            break
        e_idx = captured.find(b"\x1b[?2026l", s_idx)
        if e_idx < 0:
            break
        frame = captured[s_idx:e_idx]
        for idx, bval in enumerate(frame):
            if bval == 0x0A and (idx == 0 or frame[idx - 1] != 0x0D):
                bare_lf += 1
        pos = e_idx + 8
    check(bare_lf == 0,
          f"PTY: found {bare_lf} bare LF bytes inside raw-mode synchronized frames")


class Mock32SlotHandler(BaseHTTPRequestHandler):
    """Server C: 32-slot /stats server with scattered active + warm + free slots."""

    protocol_version = "HTTP/1.1"
    poll_count = 0
    total_decode_tokens = 250000
    total_prefill_tokens = 120000
    total_requests = 400
    lock = threading.Lock()

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/stats":
            with Mock32SlotHandler.lock:
                Mock32SlotHandler.poll_count += 1
                Mock32SlotHandler.total_decode_tokens += 800
                Mock32SlotHandler.total_prefill_tokens += 320
                Mock32SlotHandler.total_requests += 3
                snap = self._build_stats()
            self._send_json(snap)
        elif self.path == "/health":
            self._send_json(self._build_health())
        else:
            self._send_json({"error": "not found"}, status=404)

    def _build_health(self):
        return {
            "status": "ok",
            "model": "Model-32Slot-Wide",
            "model_arch": "qwen4",
            "max_batch": 32,
            "max_ctx": 131072,
            "paged_kv": True,
            "has_vision": False,
            "kv_page_tokens": 16,
            "active_slots": 6,
            "decoding_slots": 4,
            "prefilling_slots": 2,
            "idle_warm_slots": 24,
            "waiting_requests": 3,
            "kv_pages_used": 640,
            "kv_pages_total": 2048,
            "total_requests": Mock32SlotHandler.total_requests,
            "total_prefill_tokens": Mock32SlotHandler.total_prefill_tokens,
            "total_decode_tokens": Mock32SlotHandler.total_decode_tokens,
            "pid": os.getpid(),
            "host": "127.0.0.1",
            "port": self.server.server_port,
            "uptime_sec": 7200,
            "session_id": "session-32slot-0003",
            "chat_template_mode": "jinja",
            "pcore_affinity": "performance",
            "gpu_allocated_gb": 48.0,
        }

    def _build_stats(self):
        snap = self._build_health()
        slots = []
        for i in range(32):
            if i in (4, 9, 15, 22):
                slots.append({
                    "slot_id": i, "state": 2, "request_id": 3000 + i,
                    "prompt_tokens": 512, "prefill_done": 512,
                    "cached_tokens": 256,
                    "generated_tokens": 80 + Mock32SlotHandler.poll_count,
                    "max_tokens": 512, "kv_pages": 24,
                    "elapsed_ms": 1800.0 + i * 20.0, "ttft_ms": 72.0,
                    "decode_tok_s": 36.2,
                })
            elif i in (18, 29):
                slots.append({
                    "slot_id": i, "state": 1, "request_id": 3000 + i,
                    "prompt_tokens": 2048, "prefill_done": 1024,
                    "cached_tokens": 512, "generated_tokens": 0,
                    "max_tokens": 256, "kv_pages": 40,
                    "elapsed_ms": 220.0, "ttft_ms": 0.0,
                    "decode_tok_s": 0.0,
                })
            elif i in (0, 1):
                slots.append({
                    "slot_id": i, "state": 0, "request_id": 0,
                    "prompt_tokens": 0, "prefill_done": 0,
                    "cached_tokens": 0, "generated_tokens": 0,
                    "max_tokens": 0, "kv_pages": 0,
                    "elapsed_ms": 0.0, "ttft_ms": 0.0,
                    "decode_tok_s": 0.0,
                })
            else:
                slots.append({
                    "slot_id": i, "state": 3, "request_id": 0,
                    "prompt_tokens": 0, "prefill_done": 0,
                    "cached_tokens": 0, "generated_tokens": 0,
                    "max_tokens": 0, "kv_pages": 2,
                    "elapsed_ms": 0.0, "ttft_ms": 0.0,
                    "decode_tok_s": 0.0,
                })
        snap.update({
            "max_queue": 64,
            "kv_nvfp4": True,
            "batch_mtp": True,
            "prefix_checkpoints": 16,
            "protected_prefix_checkpoints": 6,
            "prefix_cache_hits": 2400,
            "visible_cache_hits": 1200,
            "slot_affinity_hits": 500,
            "prefix_coalesce_hits": 120,
            "total_cached_tokens": 250000,
            "spec_batch_mtp_steps": 180,
            "spec_drafted_tokens": 900,
            "spec_accepted_tokens": 720,
            "timestamp_ms": int(time.time() * 1000),
            "slots": slots,
        })
        return snap


_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ROW_POS_RE = re.compile(rb"\x1b\[(\d+);1H")


def extract_sync_frames(raw_bytes):
    """Extract complete DEC-2026 synchronized frames from PTY capture."""
    frames = []
    pos = 0
    while True:
        s = raw_bytes.find(b"\x1b[?2026h", pos)
        if s < 0:
            break
        e = raw_bytes.find(b"\x1b[?2026l", s + 8)
        if e < 0:
            break
        frames.append(raw_bytes[s + 8:e])
        pos = e + 8
    return frames


def parse_sync_frame(frame_bytes):
    """Parse positioned rows (1-based) from a DEC-2026 frame payload.

    Returns (rows_dict, raw_rows_dict, bare_lf_count).
    rows_dict maps row_num -> plain UTF-8 text with ANSI escapes stripped.
    """
    bare_lf = 0
    for idx, bval in enumerate(frame_bytes):
        if bval == 0x0A and (idx == 0 or frame_bytes[idx - 1] != 0x0D):
            bare_lf += 1

    matches = list(_ROW_POS_RE.finditer(frame_bytes))
    rows_plain = {}
    rows_raw = {}
    for idx, m in enumerate(matches):
        rnum = int(m.group(1))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(frame_bytes)
        seg = frame_bytes[start:end]
        rows_raw[rnum] = seg
        # Strip trailing CRLF and EL (\x1b[K) for visible-text inspection
        cleaned = seg
        if cleaned.endswith(b"\r\n"):
            cleaned = cleaned[:-2]
        if cleaned.endswith(b"\x1b[K"):
            cleaned = cleaned[:-3]
        text = _CSI_RE.sub("", cleaned.decode("utf-8", errors="replace"))
        rows_plain[rnum] = text
    return rows_plain, rows_raw, bare_lf


def _wait_for_frame(master, buf_holder, predicate, timeout=4.0):
    """Read PTY bytes into buf_holder[0] until a sync frame matches predicate."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        chunk = read_pty_available(master, 120)
        if chunk:
            buf_holder[0] += chunk
        frames = extract_sync_frames(buf_holder[0])
        for fr in reversed(frames):
            rows_plain, rows_raw, bare_lf = parse_sync_frame(fr)
            if predicate(rows_plain, rows_raw, bare_lf):
                return rows_plain, rows_raw, bare_lf
    frames = extract_sync_frames(buf_holder[0])
    if frames:
        return parse_sync_frame(frames[-1])
    return {}, {}, 0


def _assert_viewport_invariants(label, rows_plain, rows_raw, bare_lf,
                                term_cols, term_rows):
    check(bare_lf == 0, f"{label}: found {bare_lf} bare LF in sync frame")
    check(len(rows_plain) == term_rows,
          f"{label}: expected {term_rows} positioned rows, got {len(rows_plain)}")
    check(sorted(rows_plain.keys()) == list(range(1, term_rows + 1)),
          f"{label}: row indices mismatch: {sorted(rows_plain.keys())[:5]}..{sorted(rows_plain.keys())[-3:]}")
    if 1 in rows_plain:
        check("sparkles top" in rows_plain[1],
              f"{label}: row 1 missing header banner: {rows_plain[1]!r}")
    if 2 in rows_plain:
        check("Model-32Slot-Wide" in rows_plain[2],
              f"{label}: row 2 missing model name: {rows_plain[2]!r}")
    full_text = "\n".join(rows_plain.get(r, "") for r in range(1, term_rows + 1))
    check("Decode" in full_text,
          f"{label}: Decode throughput missing (clipped off!)")
    if term_rows in rows_plain:
        check("[q]" in rows_plain[term_rows],
              f"{label}: footer not pinned on row {term_rows}: {rows_plain[term_rows]!r}")
    if term_rows in rows_raw:
        check(not rows_raw[term_rows].endswith(b"\n") and
              not rows_raw[term_rows].endswith(b"\r\n"),
              f"{label}: final row {term_rows} must NOT emit trailing newline: {rows_raw[term_rows][-16:]!r}")
    max_w = max((len(t) for t in rows_plain.values()), default=0)
    check(max_w <= term_cols,
          f"{label}: row visible width {max_w} exceeds term_cols {term_cols}")


def test_top_interactive_32slot_viewport_and_scroll():
    """PTY E2E: 32-slot server at 140x32 and 80x24 — header/footer pinning,
    zero overflow, wide columns, j/k/G/g/PgUp/PgDn scrolling, and [a] filter."""
    srv_c, port_c = start_mock_server(Mock32SlotHandler)
    try:
        # ---- Subtest A: 140x32 wide terminal ----
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 140, 0, 0))
        env = cli_env()
        env["TERM"] = "xterm-256color"
        env["LANG"] = "C.UTF-8"
        env["LC_ALL"] = "C.UTF-8"

        proc = subprocess.Popen(
            [SPARKLES_BIN, "top", "--attach", f"127.0.0.1:{port_c}", "-i", "100"],
            stdin=slave, stdout=slave, stderr=slave, env=env, close_fds=True,
        )
        os.close(slave)
        buf = [b""]
        try:
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: 2 in p and "Model-32Slot-Wide" in p[2] and "[rows 1-" in "\n".join(p.values()),
                timeout=5.0,
            )
            _assert_viewport_invariants("140x32 init", rp, rr, blf, 140, 32)
            frame_txt = "\n".join(rp.values())
            check("PROGRESS" in frame_txt and "CACHE%" in frame_txt,
                  "140x32: wide table should include PROGRESS and CACHE% columns")
            check("3004" in frame_txt and "3029" in frame_txt,
                  "140x32: active-first sort should place active slots 4 and 29 at top")
            check("/32" in frame_txt,
                  "140x32: scroll indicator should show /32 total slots")

            # Scroll down 2 rows with j, j -> [rows 3-..
            buf[0] = b""
            os.write(master, b"jj")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "[rows 3-" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after jj", rp, rr, blf, 140, 32)
            check("[rows 3-" in "\n".join(rp.values()),
                  "140x32: jj should advance window to rows 3-")

            # Scroll up 1 row with k -> [rows 2-..
            buf[0] = b""
            os.write(master, b"k")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "[rows 2-" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after k", rp, rr, blf, 140, 32)
            check("[rows 2-" in "\n".join(rp.values()),
                  "140x32: k should move window back to rows 2-")

            # Jump to bottom with G -> ends with -32/32
            buf[0] = b""
            os.write(master, b"G")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "-32/32" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after G", rp, rr, blf, 140, 32)
            check("-32/32" in "\n".join(rp.values()),
                  "140x32: G should jump to bottom (-32/32)")

            # PgUp (\x1b[5~) moves off bottom
            buf[0] = b""
            os.write(master, b"\x1b[5~")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "[rows " in "\n".join(p.values()) and "-32/32" not in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after PgUp", rp, rr, blf, 140, 32)
            check("-32/32" not in "\n".join(rp.values()),
                  "140x32: PgUp should scroll up from bottom")

            # PgDn (\x1b[6~) scrolls back toward bottom
            buf[0] = b""
            os.write(master, b"\x1b[6~")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "-32/32" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after PgDn", rp, rr, blf, 140, 32)
            check("-32/32" in "\n".join(rp.values()),
                  "140x32: PgDn should scroll back to bottom")

            # g jumps back to top ([rows 1-)
            buf[0] = b""
            os.write(master, b"g")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "[rows 1-" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 after g", rp, rr, blf, 140, 32)
            check("[rows 1-" in "\n".join(rp.values()),
                  "140x32: g should jump back to top")

            # 'a' toggles active-only filter -> 6 active slots only, no WARM
            buf[0] = b""
            os.write(master, b"a")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "active-only" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 active-only", rp, rr, blf, 140, 32)
            act_txt = "\n".join(rp.values())
            check("active-only" in act_txt and "[rows 1-6/6]" in act_txt,
                  f"140x32: 'a' should filter to 6 active slots: {act_txt[:300]!r}")
            check("WARM" not in act_txt,
                  "140x32: active-only filter must hide WARM slots")
            check("DECODE" in act_txt and "PREFILL" in act_txt,
                  "140x32: active-only filter must retain DECODE and PREFILL slots")

            # 'a' again restores all 32 slots
            buf[0] = b""
            os.write(master, b"a")
            rp, rr, blf = _wait_for_frame(
                master, buf,
                lambda p, r, b: "/32" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("140x32 restore all", rp, rr, blf, 140, 32)
            check("/32" in "\n".join(rp.values()),
                  "140x32: second 'a' should restore all 32 slots")

            os.write(master, b"q")
            proc.wait(timeout=3.0)
            check(proc.returncode == 0, f"140x32: clean exit expected, got {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)

        # ---- Subtest B: 80x24 compact terminal ----
        master2, slave2 = pty.openpty()
        fcntl.ioctl(slave2, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        proc2 = subprocess.Popen(
            [SPARKLES_BIN, "top", "--attach", f"127.0.0.1:{port_c}", "-i", "100"],
            stdin=slave2, stdout=slave2, stderr=slave2, env=env, close_fds=True,
        )
        os.close(slave2)
        buf2 = [b""]
        try:
            rp, rr, blf = _wait_for_frame(
                master2, buf2,
                lambda p, r, b: 2 in p and "Model-32Slot-Wide" in p[2] and "[rows 1-" in "\n".join(p.values()),
                timeout=5.0,
            )
            _assert_viewport_invariants("80x24 init", rp, rr, blf, 80, 24)

            buf2[0] = b""
            os.write(master2, b"G")
            rp, rr, blf = _wait_for_frame(
                master2, buf2,
                lambda p, r, b: "-32/32" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("80x24 after G", rp, rr, blf, 80, 24)

            buf2[0] = b""
            os.write(master2, b"a")
            rp, rr, blf = _wait_for_frame(
                master2, buf2,
                lambda p, r, b: "active-only" in "\n".join(p.values()),
            )
            _assert_viewport_invariants("80x24 active-only", rp, rr, blf, 80, 24)

            os.write(master2, b"q")
            proc2.wait(timeout=3.0)
            check(proc2.returncode == 0, f"80x24: clean exit expected, got {proc2.returncode}")
        finally:
            if proc2.poll() is None:
                proc2.kill()
                proc2.wait()
            os.close(master2)
    finally:
        srv_c.shutdown()


# ---------------------------------------------------------------------------
# serve command test
# ---------------------------------------------------------------------------

def test_serve_argv_forwarding():
    """sparkles serve forwards all args to SPARKLES_SERVER_BIN verbatim."""
    with tempfile.TemporaryDirectory(prefix="sparkles_serve_test_") as tmpdir:
        mock_bin = os.path.join(tmpdir, "mock_sparkles_server")
        argv_file = os.path.join(tmpdir, "argv.json")

        # Mock server script: dumps its argv to a JSON file, exits 42
        with open(mock_bin, "w") as f:
            f.write(f"#!/usr/bin/env python3\n"
                    f"import json, sys\n"
                    f"with open({argv_file!r}, 'w') as f:\n"
                    f"    json.dump(sys.argv, f)\n"
                    f"sys.exit(42)\n")
        os.chmod(mock_bin, 0o755)

        env = cli_env()
        env["SPARKLES_SERVER_BIN"] = mock_bin

        test_args = ["--model", "/path/to/model", "--port", "9999",
                     "--max-batch", "16", "--kv-nvfp4", "--verbose"]
        result = subprocess.run(
            [SPARKLES_BIN, "serve"] + test_args,
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
        )

        # The mock exits 42; execv replaces the process so rc should be 42
        check(result.returncode == 42,
              f"serve should exit with mock's code 42, got {result.returncode}")

        check(os.path.exists(argv_file), "mock server should have been exec'd")
        if os.path.exists(argv_file):
            with open(argv_file) as f:
                argv = json.load(f)
            # argv[0] is the mock binary path, argv[1:] should be our args
            check(argv[1:] == test_args,
                  f"argv forwarding mismatch: {argv[1:]} != {test_args}")

        # Also test: serve with no SPARKLES_SERVER_BIN and no server available
        # should fail cleanly with a helpful error (rc=127). Copy the CLI into
        # tmpdir so a sibling build/sparkles_server is not discovered via
        # /proc/self/exe when `make all` has already built the server.
        isolated_cli = os.path.join(tmpdir, "sparkles")
        shutil.copy2(SPARKLES_BIN, isolated_cli)
        env2 = cli_env()
        env2.pop("SPARKLES_SERVER_BIN", None)
        # Use a PATH that definitely doesn't have sparkles_server
        env2["PATH"] = "/nonexistent"
        result2 = subprocess.run(
            [isolated_cli, "serve", "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            env=env2,
            cwd=tmpdir,  # avoid picking up ./build/sparkles_server
        )
        check(result2.returncode == 127,
              f"serve without server should exit 127, got {result2.returncode}")
        check("sparkles_server" in result2.stderr or "make server" in result2.stderr,
              f"serve failure should be helpful: {result2.stderr!r}")


# ---------------------------------------------------------------------------
# Sample frame capture (for visual inspection)
# ---------------------------------------------------------------------------

def capture_sample_frame(cols=110):
    """Capture one frame of `top --attach --once --no-color` at given width."""
    master, slave = pty.openpty()
    winsz = struct.pack("HHHH", 40, cols, 0, 0)
    fcntl.ioctl(slave, termios.TIOCSWINSZ, winsz)

    env = cli_env()
    env["TERM"] = "xterm-256color"
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"

    proc = subprocess.Popen(
        [SPARKLES_BIN, "top", "--attach", str(PORT_A), "--once", "--no-color"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)

    output = b""
    deadline = time.time() + 5.0
    while time.time() < deadline:
        chunk = read_pty_available(master, 200)
        output += chunk
        if proc.poll() is not None:
            break
    proc.wait(timeout=3)
    output += read_pty_available(master, 300)
    os.close(master)
    return output.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# OSC 7577 Program Resume Protocol PTY E2E tests
# ---------------------------------------------------------------------------

OSC7577_RE = re.compile(rb"\x1b\]7577;([^\x1b\x07]*)\x1b\\")


def parse_and_verify_osc7577(raw_bytes, token):
    """Extract all OSC 7577 sequences from PTY bytes and independently verify
    their SHA-256 MAC, key ordering, timestamp, base64 argv/cwd, and limits."""
    records = []
    for m in OSC7577_RE.finditer(raw_bytes):
        full = m.group(0)
        body_bytes = m.group(1)
        check(len(full) <= 2048,
              f"OSC 7577 sequence exceeds 2048 bytes: {len(full)}")
        body = body_bytes.decode("ascii")
        idx = body.rfind(":mac=")
        check(idx > 0, f"OSC 7577 missing trailing :mac= in {body!r}")
        if idx <= 0:
            continue
        prefix = body[:idx]
        got_mac = body[idx + 5:]
        check(re.fullmatch(r"[0-9a-f]{64}", got_mac) is not None,
              f"OSC 7577 mac is not 64 lowercase hex chars: {got_mac!r}")
        expected_mac = hashlib.sha256(f"{prefix}:{token}".encode("utf-8")).hexdigest()
        check(got_mac == expected_mac,
              f"OSC 7577 mac mismatch: got={got_mac} expected={expected_mac} body={prefix!r}")

        kv = {}
        for pair in prefix.split(":"):
            k, _, v = pair.partition("=")
            check(k not in kv, f"OSC 7577 duplicate key {k!r}")
            kv[k] = v

        check("pid" in kv and re.fullmatch(r"[1-9][0-9]*", kv["pid"]) is not None,
              f"OSC 7577 invalid pid: {kv.get('pid')!r}")
        check("time" in kv and re.fullmatch(r"[1-9][0-9]*", kv["time"]) is not None,
              f"OSC 7577 invalid time: {kv.get('time')!r}")

        has_argv = "argv" in kv
        has_clear = "clear" in kv
        check(has_argv != has_clear,
              f"OSC 7577 must have exactly one of argv or clear: {kv!r}")

        rec = {
            "pid": int(kv["pid"]),
            "time": int(kv["time"]),
            "mac": got_mac,
            "clear": kv.get("clear") == "1",
            "argv": None,
            "cwd": None,
        }
        if has_argv:
            elems = kv["argv"].split(",")
            decoded = [base64.b64decode(e.encode("ascii")).decode("utf-8") for e in elems]
            check(len(decoded) >= 1 and len(decoded) <= 64,
                  f"OSC 7577 invalid argv length: {len(decoded)}")
            check(decoded[0].startswith("/") or ("/" not in decoded[0] and not decoded[0].startswith("-")),
                  f"OSC 7577 argv[0] must be absolute or bare command: {decoded[0]!r}")
            rec["argv"] = decoded
        if "cwd" in kv:
            cwd = base64.b64decode(kv["cwd"].encode("ascii")).decode("utf-8")
            check(cwd.startswith("/"), f"OSC 7577 cwd must be absolute: {cwd!r}")
            rec["cwd"] = cwd
        records.append(rec)
    return records


def test_osc7577_top_pty_emit_update_and_clear_on_q():
    """sparkles top emits valid OSC 7577 on PTY startup, updates on interval/session change, and clears on 'q'."""
    token = "test-sparkles-osc7577-token-01"
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 35, 120, 0, 0))

    env = cli_env()
    env["TERM"] = "xterm-256color"
    env["LANG"] = "C.UTF-8"
    env["OSC7577_TOKEN"] = token

    t_start = int(time.time())
    proc = subprocess.Popen(
        [SPARKLES_BIN, "top", "--attach", "-i", "100"],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)

    captured = b""
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            captured += read_pty_available(master, 150)
            if b"\x1b]7577;" in captured and b"Model-" in captured:
                break

        # Raw token must NEVER leak into PTY output
        check(token.encode("ascii") not in captured,
              "OSC 7577 token leaked into PTY output!")

        initial_recs = parse_and_verify_osc7577(captured, token)
        check(len(initial_recs) >= 1,
              f"Expected initial OSC 7577 report, got {len(initial_recs)}")
        if initial_recs:
            r0 = initial_recs[0]
            check(not r0["clear"], "Initial OSC 7577 should be argv report, not clear")
            check(r0["pid"] == proc.pid,
                  f"OSC 7577 pid mismatch: {r0['pid']} != {proc.pid}")
            check(abs(r0["time"] - t_start) <= 60,
                  f"OSC 7577 timestamp out of window: {r0['time']} vs {t_start}")
            check(r0["argv"] is not None and "top" in r0["argv"],
                  f"OSC 7577 argv missing 'top': {r0['argv']}")
            check("--attach" in r0["argv"],
                  f"OSC 7577 argv missing '--attach': {r0['argv']}")
            check("-i" in r0["argv"] and "100" in r0["argv"],
                  f"OSC 7577 argv missing '-i 100': {r0['argv']}")

        # Change refresh interval with '+' -> should emit an updated report
        os.write(master, b"+")
        time.sleep(0.35)
        captured += read_pty_available(master, 150)

        # Clean quit with 'q' -> MUST emit clear=1
        os.write(master, b"q")
        rc = proc.wait(timeout=5)
        captured += read_pty_available(master, 200)
        check(rc == 0, f"sparkles top should exit 0 on 'q', got {rc}")
        check(token.encode("ascii") not in captured,
              "OSC 7577 token leaked into PTY output after quit!")

        all_recs = parse_and_verify_osc7577(captured, token)
        check(len(all_recs) >= 3,
              f"Expected initial + interval-update + clear reports, got {len(all_recs)}: {all_recs}")
        if len(all_recs) >= 2:
            # Verify monotonic timestamps
            for i in range(1, len(all_recs)):
                check(all_recs[i]["time"] >= all_recs[i - 1]["time"],
                      f"OSC 7577 timestamps not monotonic: {all_recs}")
            check(all_recs[-1]["clear"] is True,
                  f"Last OSC 7577 on 'q' must be clear=1, got {all_recs[-1]}")
            check(all_recs[-1]["pid"] == proc.pid,
                  f"Clear pid mismatch: {all_recs[-1]['pid']} != {proc.pid}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)


def test_osc7577_top_ctrl_c_clears_and_sigterm_sigkill_preserve():
    """Ctrl-C clears OSC 7577; SIGTERM and SIGKILL preserve record (no clear=1)."""
    token = "test-sparkles-osc7577-token-02"

    def run_case(exit_mode):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        env = cli_env()
        env["TERM"] = "xterm-256color"
        env["OSC7577_TOKEN"] = token
        proc = subprocess.Popen(
            [SPARKLES_BIN, "top", "--attach", f"127.0.0.1:{PORT_A}", "-i", "100"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        captured = b""
        try:
            deadline = time.time() + 5.0
            while time.time() < deadline:
                captured += read_pty_available(master, 150)
                if b"\x1b]7577;" in captured and b"Model-" in captured:
                    break

            if exit_mode == "ctrl_c":
                os.write(master, b"\x03")
                proc.wait(timeout=5)
            elif exit_mode == "sigterm":
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
            elif exit_mode == "sigkill":
                proc.kill()
                proc.wait(timeout=5)

            captured += read_pty_available(master, 200)
            return proc.pid, proc.returncode, parse_and_verify_osc7577(captured, token)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)

    pid_c, rc_c, recs_c = run_case("ctrl_c")
    check(rc_c == 0, f"Ctrl-C exit should be 0, got {rc_c}")
    check(len(recs_c) >= 2 and recs_c[-1]["clear"] is True and recs_c[-1]["pid"] == pid_c,
          f"Ctrl-C must emit clear=1, got {recs_c}")

    pid_t, rc_t, recs_t = run_case("sigterm")
    check(rc_t == 0, f"SIGTERM exit should be 0, got {rc_t}")
    check(len(recs_t) >= 1 and all(not r["clear"] for r in recs_t),
          f"SIGTERM must NOT emit clear=1 (per OSC 7577 spec), got {recs_t}")

    pid_k, _rc_k, recs_k = run_case("sigkill")
    check(len(recs_k) >= 1 and all(not r["clear"] for r in recs_k),
          f"SIGKILL must NOT emit clear=1, got {recs_k}")


def test_osc7577_top_suppressed_without_token_and_non_interactive():
    """Zero OSC 7577 bytes when OSC7577_TOKEN is unset/empty or in --once/--json/--jsonl."""
    token = "test-sparkles-osc7577-token-03"

    # 1. Interactive PTY with OSC7577_TOKEN unset
    for tok_val in (None, ""):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        env = cli_env()
        env["TERM"] = "xterm-256color"
        if tok_val is None:
            env.pop("OSC7577_TOKEN", None)
        else:
            env["OSC7577_TOKEN"] = tok_val
        proc = subprocess.Popen(
            [SPARKLES_BIN, "top", "--attach", f"127.0.0.1:{PORT_A}", "-i", "100"],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        captured = b""
        try:
            deadline = time.time() + 5.0
            while time.time() < deadline:
                captured += read_pty_available(master, 150)
                if b"Model-" in captured:
                    break
            os.write(master, b"q")
            proc.wait(timeout=5)
            captured += read_pty_available(master, 200)
            check(b"\x1b]7577;" not in captured,
                  f"OSC 7577 emitted when token={tok_val!r}!")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)

    # 2. --once and --json inside a real PTY with OSC7577_TOKEN set -> ZERO OSC 7577
    for mode_flag in ("--once", "--json"):
        master, slave = pty.openpty()
        env = cli_env()
        env["TERM"] = "xterm-256color"
        env["OSC7577_TOKEN"] = token
        proc = subprocess.Popen(
            [SPARKLES_BIN, "top", "--attach", f"127.0.0.1:{PORT_A}", mode_flag],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            close_fds=True,
        )
        os.close(slave)
        captured = b""
        try:
            proc.wait(timeout=5)
            captured += read_pty_available(master, 300)
            check(proc.returncode == 0, f"{mode_flag} exited {proc.returncode}")
            check(b"\x1b]7577;" not in captured,
                  f"OSC 7577 must NOT be emitted in {mode_flag} mode!")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)


def test_osc7577_serve_pty():
    """sparkles serve emits valid OSC 7577 before execv on PTY, preserves PID, and no-ops off-TTY."""
    token = "test-sparkles-osc7577-token-04"
    with tempfile.TemporaryDirectory(prefix="sparkles_serve_osc_") as tmpdir:
        mock_bin = os.path.join(tmpdir, "mock_sparkles_server")
        info_file = os.path.join(tmpdir, "info.json")
        with open(mock_bin, "w") as f:
            f.write(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                f"with open({info_file!r}, 'w') as fp:\n"
                "    json.dump({\n"
                "        'pid': os.getpid(),\n"
                "        'argv': sys.argv,\n"
                "        'reported': os.environ.get('SPARKLES_OSC7577_REPORTED'),\n"
                "        'has_token': bool(os.environ.get('OSC7577_TOKEN')),\n"
                "    }, fp)\n"
                "sys.exit(0)\n"
            )
        os.chmod(mock_bin, 0o755)

        serve_args = ["--model", "/tmp/demo.q4gb10", "--port", "9123", "--kv-nvfp4"]

        # 1. PTY + token -> valid OSC 7577 report with exact serve args, cwd, and matching PID
        master, slave = pty.openpty()
        env = cli_env()
        env["SPARKLES_SERVER_BIN"] = mock_bin
        env["OSC7577_TOKEN"] = token
        proc = subprocess.Popen(
            [SPARKLES_BIN, "serve"] + serve_args,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env=env,
            cwd=tmpdir,
            close_fds=True,
        )
        os.close(slave)
        captured = b""
        try:
            rc = proc.wait(timeout=5)
            captured += read_pty_available(master, 300)
            check(rc == 0, f"serve PTY mock exited {rc}")
            check(token.encode("ascii") not in captured,
                  "OSC 7577 token leaked in sparkles serve PTY output!")

            recs = parse_and_verify_osc7577(captured, token)
            check(len(recs) == 1, f"Expected 1 OSC 7577 report from serve, got {len(recs)}")
            if recs:
                r = recs[0]
                check(not r["clear"], "serve report must not be clear")
                check(r["pid"] == proc.pid,
                      f"serve OSC 7577 pid mismatch: {r['pid']} != {proc.pid}")
                check(r["argv"] is not None and r["argv"][1:] == ["serve"] + serve_args,
                      f"serve OSC 7577 argv mismatch: {r['argv']}")
                check(r["cwd"] == os.path.realpath(tmpdir),
                      f"serve OSC 7577 cwd mismatch: {r['cwd']} != {os.path.realpath(tmpdir)}")

            check(os.path.exists(info_file), "mock server should have executed")
            if os.path.exists(info_file):
                with open(info_file) as fp:
                    info = json.load(fp)
                check(info["pid"] == proc.pid,
                      f"execv did not preserve PID: {info['pid']} != {proc.pid}")
                check(info["reported"] == "1",
                      f"expected SPARKLES_OSC7577_REPORTED=1, got {info['reported']!r}")
                check(info["has_token"] is True,
                      "expected OSC7577_TOKEN preserved across execv for same-PID server clear")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            os.close(master)

        # 2. Non-TTY pipe + token -> ZERO OSC 7577 bytes
        res_pipe = subprocess.run(
            [SPARKLES_BIN, "serve"] + serve_args,
            capture_output=True,
            env=env,
            cwd=tmpdir,
            timeout=10,
        )
        check(res_pipe.returncode == 0, f"serve non-TTY exited {res_pipe.returncode}")
        check(b"\x1b]7577;" not in res_pipe.stdout and b"\x1b]7577;" not in res_pipe.stderr,
              "OSC 7577 must NOT be emitted when serve runs without a TTY!")

        # 3. Failed execv in PTY -> emits clear=1 after initial report
        isolated_cli = os.path.join(tmpdir, "sparkles")
        shutil.copy2(SPARKLES_BIN, isolated_cli)
        env_fail = cli_env()
        env_fail.pop("SPARKLES_SERVER_BIN", None)
        env_fail["PATH"] = "/nonexistent"
        env_fail["OSC7577_TOKEN"] = token
        master2, slave2 = pty.openpty()
        proc2 = subprocess.Popen(
            [isolated_cli, "serve", "--model", "/tmp/demo.q4gb10"],
            stdin=slave2,
            stdout=slave2,
            stderr=slave2,
            env=env_fail,
            cwd=tmpdir,
            close_fds=True,
        )
        os.close(slave2)
        cap2 = b""
        try:
            rc2 = proc2.wait(timeout=5)
            cap2 += read_pty_available(master2, 300)
            check(rc2 == 127, f"failed serve should exit 127, got {rc2}")
            recs2 = parse_and_verify_osc7577(cap2, token)
            check(len(recs2) == 2 and not recs2[0]["clear"] and recs2[1]["clear"],
                  f"failed execv should emit report then clear=1, got {recs2}")
        finally:
            if proc2.poll() is None:
                proc2.kill()
                proc2.wait()
            os.close(master2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global RUN_DIR, PORT_A, PORT_B, SERVER_A, SERVER_B

    print(f"=== sparkles CLI E2E tests ===")
    print(f"Binary: {SPARKLES_BIN}")
    if not os.path.isfile(SPARKLES_BIN):
        print(f"FATAL: binary not found: {SPARKLES_BIN}", file=sys.stderr)
        return 1
    if not os.access(SPARKLES_BIN, os.X_OK):
        print(f"FATAL: binary not executable: {SPARKLES_BIN}", file=sys.stderr)
        return 1

    # Start mock servers
    SERVER_A, PORT_A = start_mock_server(MockStatsHandler)
    SERVER_B, PORT_B = start_mock_server(MockLegacyHandler)
    print(f"Mock Server A (full /stats):  127.0.0.1:{PORT_A}")
    print(f"Mock Server B (legacy /health): 127.0.0.1:{PORT_B}")

    # Set up session registry
    RUN_DIR = tempfile.mkdtemp(prefix="sparkles_e2e_run_")
    print(f"SPARKLES_RUN_DIR: {RUN_DIR}")

    my_pid = os.getpid()
    my_starttime = read_proc_starttime(my_pid)
    print(f"Test process: pid={my_pid} starttime={my_starttime}")

    # Server A session: newer started_at so it sorts first
    write_session_file(RUN_DIR, SESSION_ID_A, my_pid, my_starttime, PORT_A,
                       "Model-Alpha", arch="m5",
                       started_at=int(time.time()))
    # Server B session: older started_at so it sorts second
    write_session_file(RUN_DIR, SESSION_ID_B, my_pid, my_starttime, PORT_B,
                       "Model-Beta-Legacy", arch="qwen4",
                       started_at=int(time.time()) - 100)
    # Stale session: dead PID (must be filtered out)
    write_session_file(RUN_DIR, "dead-session-999", 4194303, 12345, 19999,
                       "Model-Dead", arch="none",
                       started_at=int(time.time()) - 200)

    try:
        run_test(test_version_and_help)
        run_test(test_ps_text)
        run_test(test_ps_json)
        run_test(test_health_attach)
        run_test(test_top_once_no_color)
        run_test(test_top_once_ascii)
        run_test(test_top_attach_port_json)
        run_test(test_top_attach_portb_json_fallback)
        run_test(test_top_attach_session_prefix)
        run_test(test_top_jsonl_stream)
        run_test(test_top_interactive_pty)
        run_test(test_top_interactive_32slot_viewport_and_scroll)
        run_test(test_serve_argv_forwarding)
        run_test(test_osc7577_top_pty_emit_update_and_clear_on_q)
        run_test(test_osc7577_top_ctrl_c_clears_and_sigterm_sigkill_preserve)
        run_test(test_osc7577_top_suppressed_without_token_and_non_interactive)
        run_test(test_osc7577_serve_pty)

        # Capture sample frame for the report
        print("\n--- Sample frame (110 cols) ---")
        sample = capture_sample_frame(cols=110)
        print(sample)
        print("--- End sample frame ---\n")

    finally:
        SERVER_A.shutdown()
        SERVER_B.shutdown()
        # Cleanup session files
        import shutil
        shutil.rmtree(RUN_DIR, ignore_errors=True)

    print(f"\n=== Results: {CHECKS_RUN} checks, {CHECKS_FAILED} failed ===")
    if CHECKS_FAILED == 0:
        print("ALL E2E TESTS PASSED")
        return 0
    print("E2E FAILURES DETECTED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
