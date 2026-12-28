#!/usr/bin/env python3
"""CPU-only unit tests for tools/bench_perf_matrix.py.

Uses a local stdlib ThreadingHTTPServer mock OpenAI SSE + /health + /tokenize
server. Strictly 100% CPU-only: zero GPU usage, zero nvidia-smi calls, zero
external network calls.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_perf_matrix as bpm  # noqa: E402


def _mock_tokenize_count(text: str) -> int:
    """Deterministic ~4-char/token mock tokenizer matching realistic BPE density."""
    if not text:
        return 0
    # Split roughly on whitespace + punctuation chunks, scaled deterministically.
    words = text.split()
    return max(1, int(round(len(words) * 1.45)) + 8)


class MockServerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.max_ctx = 1048576
        self.max_batch = 32
        self.kv_page_tokens = 64
        self.kv_pages_total = 16384
        self.kv_pages_used = 128
        self.gpu_allocated_gb = 26.5
        self.lazy_graph_captures = 0
        self.prefix_cache_hits = 0
        self.total_cached_tokens = 0
        self.seen_prefixes: set[str] = set()
        self.enable_tokenize = True

        # Synthetic latency / fault knobs for deterministic testing.
        self.cold_ttft_s = 0.015
        self.warm_ttft_s = 0.002
        self.greedy_itl_s = 0.002
        self.sampled_itl_s = 0.002
        self.itl_schedule_s: list[float] | None = None
        self.trigger_lazy_on_sampled = False
        self.force_http_500 = False
        self.enforce_max_ctx_400 = False
        self.emit_empty_first_think_token = False
        self.requests_seen = 0


def _make_handler(state: MockServerState) -> type[BaseHTTPRequestHandler]:
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/healthz"):
                with state.lock:
                    payload = {
                        "status": "ok",
                        "version": "3.22.0-mock",
                        "model": "mock-sparkles-m5",
                        "model_arch": "m5",
                        "max_batch": state.max_batch,
                        "max_ctx": state.max_ctx,
                        "paged_kv": True,
                        "kv_page_tokens": state.kv_page_tokens,
                        "kv_pages_used": state.kv_pages_used,
                        "kv_pages_total": state.kv_pages_total,
                        "prefix_cache_hits": state.prefix_cache_hits,
                        "total_cached_tokens": state.total_cached_tokens,
                        "gpu_allocated_gb": state.gpu_allocated_gb,
                        "lazy_graph_captures": state.lazy_graph_captures,
                    }
                self._send_json(200, payload)
                return

            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [{"id": "mock-sparkles-m5", "object": "model", "owned_by": "sparkles"}],
                    },
                )
                return

            self._send_json(404, {"error": f"Unknown GET {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json(400, {"error": "Invalid JSON"})
                return

            if self.path == "/tokenize":
                if not state.enable_tokenize:
                    self._send_json(404, {"error": "tokenize disabled"})
                    return
                if "messages" in body and isinstance(body["messages"], list):
                    text = "\n".join(str(m.get("content", "")) for m in body["messages"])
                else:
                    text = str(body.get("prompt", ""))
                cnt = _mock_tokenize_count(text)
                self._send_json(200, {"count": cnt, "max_model_len": state.max_ctx})
                return

            if self.path == "/v1/chat/completions":
                if state.force_http_500:
                    self._send_json(500, {"error": "Simulated server failure"})
                    return

                messages = body.get("messages") or []
                prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
                prompt_tokens = _mock_tokenize_count(prompt_text)
                max_tokens = max(1, int(body.get("max_tokens", 16)))
                temp = float(body.get("temperature", 0.0))
                stream = bool(body.get("stream", False))

                if state.enforce_max_ctx_400 and (prompt_tokens + max_tokens > state.max_ctx):
                    self._send_json(
                        400,
                        {
                            "error": (
                                f"Prompt exceeds max_ctx: prompt_tokens={prompt_tokens} "
                                f"+ max_tokens={max_tokens} > max_ctx={state.max_ctx}"
                            )
                        },
                    )
                    return

                prefix_key = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
                with state.lock:
                    state.requests_seen += 1
                    is_cached = prefix_key in state.seen_prefixes
                    state.seen_prefixes.add(prefix_key)
                    cached_tokens = prompt_tokens if is_cached else 0
                    if is_cached:
                        state.prefix_cache_hits += 1
                        state.total_cached_tokens += cached_tokens
                    if state.trigger_lazy_on_sampled and temp > 0.0:
                        state.lazy_graph_captures += 1
                    state.kv_pages_used = min(
                        state.kv_pages_total,
                        128 + max(1, prompt_tokens // state.kv_page_tokens),
                    )
                    ttft_s = state.warm_ttft_s if is_cached else state.cold_ttft_s
                    itl_s = state.sampled_itl_s if temp > 0.0 else state.greedy_itl_s
                    itl_sched = list(state.itl_schedule_s) if state.itl_schedule_s is not None else None

                if not stream:
                    time.sleep(ttft_s)
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "Acknowledge nominal archive."},
                                    "finish_reason": "length" if max_tokens <= 4 else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": min(max_tokens, 4),
                                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                            },
                        },
                    )
                    return

                # SSE streaming mimicking sparkles_server.cpp exact wire format.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(line: str) -> None:
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()

                # Initial role-only chunk emitted immediately BEFORE prefill completes!
                _emit(
                    'data: {"id":"chatcmpl-mock","object":"chat.completion.chunk","choices":'
                    '[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}\n\n'
                )

                # Simulate prefill latency.
                time.sleep(ttft_s)

                words = [
                    "Archive", "telemetry", "confirms", "stable", "calibration", "margins",
                    "across", "all", "monitored", "subsystems", "with", "nominal", "variance",
                ]
                n_gen = max_tokens
                for idx in range(n_gen):
                    if idx > 0:
                        if itl_sched is not None and (idx - 1) < len(itl_sched):
                            time.sleep(itl_sched[idx - 1])
                        else:
                            time.sleep(itl_s)
                    if state.emit_empty_first_think_token and idx == 0:
                        # Simulate thinking-model control token ([THINK]) producing 0 visible SSE bytes.
                        chunk = {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                        }
                        _emit(f"data: {json.dumps(chunk)}\n\n")
                        continue
                    tok_txt = (" " if idx > 0 else "") + words[idx % len(words)]
                    chunk = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": tok_txt},
                                "finish_reason": None,
                            }
                        ],
                    }
                    _emit(f"data: {json.dumps(chunk)}\n\n")

                final_chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": n_gen,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
                _emit(f"data: {json.dumps(final_chunk)}\n\n")
                _emit("data: [DONE]\n\n")
                return

            self._send_json(404, {"error": f"Unknown POST {self.path}"})

    return MockOpenAIHandler


class MockServerContext:
    def __init__(self, state: MockServerState | None = None) -> None:
        self.state = state or MockServerState()
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> MockServerContext:
        handler_cls = _make_handler(self.state)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5.0)


class TestBenchPerfMatrix(unittest.TestCase):
    def test_dry_run_uma_gating_m5_and_qwen4(self) -> None:
        """Verify --dry-run makes zero network calls and gates 1M x C32 while scheduling 1M x C1 and short x C32."""
        for arch in ("m5", "qwen4"):
            with self.subTest(arch=arch):
                with tempfile.TemporaryDirectory() as td:
                    out_json = Path(td) / f"dry_{arch}.json"
                    out_md = Path(td) / f"dry_{arch}.md"
                    parser = bpm.build_arg_parser()
                    args = parser.parse_args(
                        [
                            "--arch",
                            arch,
                            "--base-url",
                            "http://127.0.0.1:1",  # Unreachable: proves --dry-run makes zero network calls.
                            "--dry-run",
                            "--no-gpu-telemetry",
                            "--quiet",
                            "--out-json",
                            str(out_json),
                            "--out-md",
                            str(out_md),
                        ]
                    )
                    report, cells, findings = bpm.run_matrix(args)
                    self.assertTrue(report["dry_run"])
                    self.assertEqual(findings, [])
                    self.assertTrue(out_json.is_file())
                    self.assertTrue(out_md.is_file())

                    by_key = {(c.ctx, c.concurrency): c for c in cells}
                    # 1M x C32 must be cleanly SKIPPED_UMA
                    self.assertEqual(by_key[(1048576, 32)].status, "SKIPPED_UMA")
                    self.assertIn("projected_uma=", by_key[(1048576, 32)].skip_reason)
                    # 1M x C1 and short(256) x C32 must be scheduled (DRY_RUN)
                    self.assertEqual(by_key[(1048576, 1)].status, "DRY_RUN")
                    self.assertEqual(by_key[(256, 32)].status, "DRY_RUN")

                    # Verify JSON & Markdown parse cleanly and mention SKIPPED_UMA
                    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
                    self.assertEqual(parsed_json["summary"]["skipped_uma"], report["summary"]["skipped_uma"])
                    self.assertGreater(parsed_json["summary"]["skipped_uma"], 0)
                    md_text = out_md.read_text(encoding="utf-8")
                    self.assertIn("SKIPPED_UMA", md_text)
                    self.assertIn("1M", md_text)

    def test_dry_run_cap_gating(self) -> None:
        """Verify SKIPPED_CAP triggers cleanly when ctx > max_ctx or C > max_batch."""
        parser = bpm.build_arg_parser()
        args = parser.parse_args(
            [
                "--arch",
                "qwen4",
                "--contexts",
                "256,8192,262144",
                "--concurrencies",
                "1,4,16",
                "--max-ctx",
                "65536",
                "--max-batch",
                "8",
                "--dry-run",
                "--no-gpu-telemetry",
                "--quiet",
            ]
        )
        _, cells, _ = bpm.run_matrix(args)
        by_key = {(c.ctx, c.concurrency): c for c in cells}
        self.assertEqual(by_key[(256, 1)].status, "DRY_RUN")
        self.assertEqual(by_key[(8192, 4)].status, "DRY_RUN")
        self.assertEqual(by_key[(262144, 1)].status, "SKIPPED_CAP")
        self.assertIn("max_ctx", by_key[(262144, 1)].skip_reason)
        self.assertEqual(by_key[(256, 16)].status, "SKIPPED_CAP")
        self.assertIn("max_batch", by_key[(256, 16)].skip_reason)

    def test_live_mock_mini_matrix_all_five_modes(self) -> None:
        """Run a full live mini matrix {256, 8192} x {1, 2, 4} across all 5 modes against mock SSE server."""
        state = MockServerState()
        state.cold_ttft_s = 0.012
        state.warm_ttft_s = 0.002
        state.greedy_itl_s = 0.002
        state.sampled_itl_s = 0.002

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "mini_matrix.json"
            out_md = Path(td) / "mini_matrix.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,8192",
                    "--concurrencies",
                    "1,2,4",
                    "--modes",
                    "all",
                    "--max-tokens",
                    "10",
                    "--prefill-max-tokens",
                    "1",
                    "--stagger-ms",
                    "15",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, _ = bpm.run_matrix(args, uma_reader=lambda: 28.0)

            self.assertFalse(report["aborted"])
            self.assertEqual(report["summary"]["total_cells"], 6)
            self.assertEqual(report["summary"]["completed"], 6)
            self.assertEqual(report["summary"]["errors"], 0)
            self.assertEqual(report["summary"]["lazy_graph_captures_total"], 0)

            for cell in cells:
                self.assertEqual(cell.status, "OK")
                self.assertEqual(set(cell.modes.keys()), set(bpm.ALL_MODES))

                # cold_prefill must defeat prefix cache (cached_tokens == 0) and hit target ctx within ±2%
                cp = cell.modes["cold_prefill"]
                self.assertEqual(cp.ok_requests, cell.concurrency)
                self.assertEqual(cp.failed_requests, 0)
                self.assertEqual(cp.total_cached_tokens, 0)
                self.assertGreater(cp.prefill_agg_tok_s, 0.0)
                for r in cp.requests:
                    rel_err = abs(r.prompt_tokens - cell.ctx) / float(cell.ctx)
                    self.assertLessEqual(
                        rel_err,
                        0.03,
                        f"Prompt calibration error {rel_err:.3f} for ctx={cell.ctx} (got {r.prompt_tokens})",
                    )

                # warm_replay must hit prefix cache (100% cached) and have lower TTFT than cold_prefill
                wr = cell.modes["warm_replay"]
                self.assertEqual(wr.ok_requests, cell.concurrency)
                self.assertGreaterEqual(wr.cache_hit_ratio, 0.99)
                self.assertLess(wr.ttft_p50_ms, cp.ttft_p50_ms)

                # decode_greedy & decode_sampled must produce non-degenerate completions
                for dm_name in ("decode_greedy", "decode_sampled", "mixed_stagger"):
                    dm = cell.modes[dm_name]
                    self.assertEqual(dm.ok_requests, cell.concurrency)
                    self.assertEqual(dm.degenerate_requests, 0)
                    self.assertGreater(dm.decode_agg_tok_s, 0.0)
                    self.assertGreater(dm.decode_per_stream_tok_s, 0.0)
                    self.assertGreater(dm.itl_p50_ms, 0.0)
                    self.assertGreaterEqual(dm.itl_p99_ms, dm.itl_p50_ms)

            # Verify JSON & Markdown outputs exist and include all key 2D matrix tables
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["schema_version"], bpm.SCHEMA_VERSION)
            self.assertEqual(len(parsed["cells"]), 6)

            md = out_md.read_text(encoding="utf-8")
            for heading in (
                "Cold Prefill Aggregate Throughput",
                "Warm Replay TTFT",
                "Decode Greedy Aggregate",
                "Decode Sampled Aggregate",
                "Decode ITL p99",
                "Peak Host UMA",
                "Automated Gap & Cliff Detection",
            ):
                self.assertIn(heading, md)

    def test_prompt_calibration_fallback_without_tokenize_endpoint(self) -> None:
        """Verify fallback calibration via /v1/chat/completions usage.prompt_tokens when /tokenize returns 404."""
        state = MockServerState()
        state.enable_tokenize = False
        state.cold_ttft_s = 0.002
        state.greedy_itl_s = 0.001

        with MockServerContext(state) as srv:
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "qwen4",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,2048",
                    "--concurrencies",
                    "1",
                    "--modes",
                    "cold_prefill",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "26.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                ]
            )
            _, cells, _ = bpm.run_matrix(args, uma_reader=lambda: 26.0)
            self.assertEqual(len(cells), 2)
            for cell in cells:
                self.assertEqual(cell.status, "OK")
                pt = cell.modes["cold_prefill"].requests[0].prompt_tokens
                rel_err = abs(pt - cell.ctx) / float(cell.ctx)
                self.assertLessEqual(rel_err, 0.05)

    def test_sse_ttft_and_itl_p50_p99_accuracy(self) -> None:
        """Verify SSE timing ignores initial role-only chunk and computes accurate TTFT, ITL p50, p99, max_gap."""
        # Direct math check on percentile()
        self.assertAlmostEqual(bpm.percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0), 30.0, places=5)
        self.assertAlmostEqual(bpm.percentile([10.0, 20.0, 30.0, 40.0, 100.0], 99.0), 97.6, places=5)

        state = MockServerState()
        state.cold_ttft_s = 0.045  # 45 ms prefill latency AFTER role-only header chunk
        # 10 generated tokens -> 9 ITL gaps: eight ~8 ms gaps + one 65 ms spike
        state.itl_schedule_s = [0.008, 0.008, 0.008, 0.008, 0.065, 0.008, 0.008, 0.008, 0.008]

        with MockServerContext(state) as srv:
            client = bpm.SparklesHttpClient(srv.base_url, timeout_s=30.0)
            req = client.stream_chat_completion(
                {
                    "model": "mock-sparkles-m5",
                    "messages": [{"role": "user", "content": "Measure exact TTFT and ITL timing."}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                },
                slot_idx=0,
            )
            self.assertIsNone(req.error)
            self.assertFalse(req.degenerate)
            self.assertEqual(req.completion_tokens, 10)
            self.assertEqual(req.itl_count, 9)
            self.assertIsNotNone(req.ttft_ms)
            # TTFT must reflect the 45 ms delay AFTER the role-only header chunk (not ~0 ms!).
            assert req.ttft_ms is not None
            self.assertGreaterEqual(req.ttft_ms, 38.0)
            self.assertLess(req.ttft_ms, 150.0)
            # Median ITL ~8 ms; p99 and max_gap must capture the ~65 ms spike.
            self.assertGreaterEqual(req.itl_p50_ms, 6.0)
            self.assertLess(req.itl_p50_ms, 20.0)
            self.assertGreaterEqual(req.max_gap_ms, 55.0)
            self.assertGreaterEqual(req.itl_p99_ms, 50.0)
            self.assertGreater(req.itl_p99_ms, req.itl_p50_ms * 3.0)

    def test_health_delta_lazy_graph_captures_detection(self) -> None:
        """Verify /health delta_lazy_graph_captures > 0 is captured and flagged in findings & Markdown."""
        state = MockServerState()
        state.cold_ttft_s = 0.005
        state.greedy_itl_s = 0.002
        state.sampled_itl_s = 0.002
        state.trigger_lazy_on_sampled = True

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_md = Path(td) / "lazy.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256",
                    "--concurrencies",
                    "2",
                    "--modes",
                    "decode_greedy,decode_sampled",
                    "--max-tokens",
                    "6",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, findings = bpm.run_matrix(args, uma_reader=lambda: 28.0)
            self.assertEqual(len(cells), 1)
            self.assertGreaterEqual(cells[0].health_diff.delta_lazy_graph_captures, 2)
            self.assertGreaterEqual(report["summary"]["lazy_graph_captures_total"], 2)
            lazy_findings = [f for f in findings if f.category == "LAZY_GRAPH_CAPTURE"]
            self.assertTrue(len(lazy_findings) >= 1)
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("LAZY_GRAPH_CAPTURE", md)
            self.assertIn("lazy!", md)

    def test_gap_and_cliff_detector_synthetic_regressions(self) -> None:
        """Verify automated detector flags synthetic sampled cliff, context cliffs, scaling drops, lazy captures, ITL spikes, and errors."""
        def _mk_mode(
            mode: str,
            prefill_agg: float = 10000.0,
            decode_agg: float = 100.0,
            itl_p50: float = 10.0,
            itl_p99: float = 14.0,
            failed: int = 0,
            lazy: int = 0,
        ) -> bpm.ModeResult:
            return bpm.ModeResult(
                mode=mode,
                status="ERROR" if failed else "OK",
                wall_ms=100.0,
                ok_requests=0 if failed else 1,
                failed_requests=failed,
                degenerate_requests=0,
                total_prompt_tokens=256,
                total_cached_tokens=0,
                cache_hit_ratio=0.0,
                total_completion_tokens=128,
                prefill_agg_tok_s=prefill_agg,
                prefill_per_stream_tok_s=prefill_agg,
                decode_agg_tok_s=decode_agg,
                decode_per_stream_tok_s=decode_agg,
                ttft_mean_ms=10.0,
                ttft_p50_ms=10.0,
                ttft_p95_ms=12.0,
                ttft_p99_ms=14.0,
                itl_mean_ms=itl_p50,
                itl_p50_ms=itl_p50,
                itl_p95_ms=itl_p99,
                itl_p99_ms=itl_p99,
                max_gap_ms=itl_p99,
                finish_reasons={"length": 1},
                health_diff=bpm.HealthDiff(delta_lazy_graph_captures=lazy),
            )

        def _mk_cell(
            ctx: int,
            conc: int,
            modes: dict[str, bpm.ModeResult],
            lazy: int = 0,
        ) -> bpm.CellResult:
            pf = bpm.estimate_cell_preflight(ctx, conc, 28.0, 16000.0, 1.15, 102.0, 1048576, 32, 16, 16384, 128)
            return bpm.CellResult(
                ctx=ctx,
                ctx_label=bpm.format_ctx_label(ctx),
                concurrency=conc,
                status="OK",
                skip_reason="",
                preflight=pf,
                peak_uma_gib=35.0,
                health_diff=bpm.HealthDiff(delta_lazy_graph_captures=lazy),
                modes=modes,
            )

        # Clean matrix: linear-ish scaling, steady across context, sampled ~= greedy, zero lazy captures.
        clean_cells = [
            _mk_cell(256, 1, {"cold_prefill": _mk_mode("cold_prefill", 9000), "decode_greedy": _mk_mode("decode_greedy", decode_agg=100), "decode_sampled": _mk_mode("decode_sampled", decode_agg=95)}),
            _mk_cell(256, 2, {"cold_prefill": _mk_mode("cold_prefill", 9200), "decode_greedy": _mk_mode("decode_greedy", decode_agg=170), "decode_sampled": _mk_mode("decode_sampled", decode_agg=162)}),
            _mk_cell(8192, 1, {"cold_prefill": _mk_mode("cold_prefill", 10000), "decode_greedy": _mk_mode("decode_greedy", decode_agg=92), "decode_sampled": _mk_mode("decode_sampled", decode_agg=88)}),
            _mk_cell(8192, 2, {"cold_prefill": _mk_mode("cold_prefill", 10100), "decode_greedy": _mk_mode("decode_greedy", decode_agg=155), "decode_sampled": _mk_mode("decode_sampled", decode_agg=148)}),
            _mk_cell(131072, 1, {"cold_prefill": _mk_mode("cold_prefill", 8500), "decode_greedy": _mk_mode("decode_greedy", decode_agg=82), "decode_sampled": _mk_mode("decode_sampled", decode_agg=79)}),
            _mk_cell(131072, 2, {"cold_prefill": _mk_mode("cold_prefill", 8600), "decode_greedy": _mk_mode("decode_greedy", decode_agg=140), "decode_sampled": _mk_mode("decode_sampled", decode_agg=133)}),
        ]
        self.assertEqual(bpm.detect_gaps_and_cliffs(clean_cells), [])

        # Regression matrix: inject every single failure class.
        reg_cells = [
            _mk_cell(
                256,
                1,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 9000),
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=100),
                    # Sampled cliff: 60 / 100 = 0.60 < 0.85
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=60),
                },
            ),
            _mk_cell(
                256,
                2,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 9100),
                    # Scaling drop: 108 / 100 = 1.08 < 1.15
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=108),
                    # Negative scaling: 50 / 60 = 0.83 < 1.0
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=50),
                },
            ),
            _mk_cell(
                8192,
                1,
                {
                    "cold_prefill": _mk_mode("cold_prefill", 10000),
                    # ITL p99 spike (p50=12ms, p99=280ms)
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=95, itl_p50=12.0, itl_p99=280.0),
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=90),
                },
                lazy=3,  # Lazy graph capture
            ),
            _mk_cell(
                131072,
                1,
                {
                    # Prefill context cliff: 4000 / 10000 = 0.40 < 0.65
                    "cold_prefill": _mk_mode("cold_prefill", 4000),
                    # Decode context cliff: 50 / 100 = 0.50 < 0.70
                    "decode_greedy": _mk_mode("decode_greedy", decode_agg=50),
                    # HTTP error
                    "decode_sampled": _mk_mode("decode_sampled", decode_agg=0, failed=1),
                },
            ),
        ]
        findings = bpm.detect_gaps_and_cliffs(reg_cells)
        cats = {f.category for f in findings}
        for expected in (
            "SAMPLED_VS_GREEDY_CLIFF",
            "SCALING_EFFICIENCY_DROP",
            "NEGATIVE_SCALING",
            "LAZY_GRAPH_CAPTURE",
            "ITL_P99_SPIKE",
            "CONTEXT_CLIFF_PREFILL",
            "CONTEXT_CLIFF_DECODE",
            "HTTP_OR_TIMEOUT_ERROR",
        ):
            self.assertIn(expected, cats, f"Missing expected finding category {expected}; got {cats}")

    def test_safety_watchdog_uma_and_temp_abort(self) -> None:
        """Verify live safety watchdog aborts cleanly on UMA spike and writes partial results."""
        # 1) Unit-test temp abort directly (no GPU touched: injected fake reader).
        wd_temp = bpm.SafetyWatchdog(
            uma_abort_gib=105.0,
            temp_abort_c=88.0,
            poll_interval_s=0.05,
            enable_gpu_telemetry=True,
            uma_reader=lambda: 40.0,
            temp_reader=lambda: 91.5,
        )
        wd_temp.sample_once()
        self.assertTrue(wd_temp.abort_event.is_set())
        self.assertIn("TEMP_ABORT", wd_temp.abort_reason or "")

        # 2) End-to-end matrix abort on UMA spike mid-run: first cell runs, then UMA spikes > 105 GiB.
        state = MockServerState()
        state.cold_ttft_s = 0.010
        state.greedy_itl_s = 0.002

        uma_val = {"gib": 30.0}
        calls = {"n": 0}

        def _spiking_uma() -> float:
            calls["n"] += 1
            # Spike after server has served at least 2 requests (after cell 1 completes).
            if state.requests_seen >= 2:
                uma_val["gib"] = 108.5
            return uma_val["gib"]

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "aborted.json"
            out_md = Path(td) / "aborted.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "qwen4",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,8192,32768",
                    "--concurrencies",
                    "1",
                    "--modes",
                    "cold_prefill,decode_greedy",
                    "--max-tokens",
                    "4",
                    "--cooldown-ms",
                    "80",
                    "--watchdog-interval-s",
                    "0.05",
                    "--uma-abort-gib",
                    "105.0",
                    "--base-uma-gib",
                    "30.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, findings = bpm.run_matrix(args, uma_reader=_spiking_uma)
            self.assertTrue(report["aborted"])
            self.assertIn("UMA_ABORT", report["abort_reason"] or "")
            # Must have stopped early before finishing all 3 cells cleanly.
            self.assertLess(report["summary"]["completed"], 3)
            self.assertGreaterEqual(report["summary"]["aborted_safety"], 1)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertTrue(any(f.category == "SAFETY_ABORT" for f in findings))
            self.assertIn("ABORTED_SAFETY", out_md.read_text(encoding="utf-8"))

    def test_1m_hard_cap_clamping_and_boundary_http_400_prevention(self) -> None:
        """Verify PromptCalibrator strictly clamps <= hard_max_tokens - 128 (even at 1M with +2% tol) and prevents HTTP 400."""
        # 1) Direct 1M calibration test with intentionally underestimated tokens_per_block
        # so the first probe overshoots hard_max_tokens and must step down cleanly.
        hard_cap_1m = 1048576 - 128 - 64  # 1,048,384
        cal = bpm.PromptCalibrator(client=None, model="mock-m5", use_tokenize=True)
        cal._calibrated = True
        cal._tokenize_supported = True
        cal.tokens_per_block = 20.0  # Intentionally too low -> initial est_blocks overshoots!
        cal.overhead_tokens = 40.0

        # Fast synthetic /tokenize returning exact linear+non-linear token count (~28.5 tok/block + 48 overhead)
        # without constructing 36k-line strings repeatedly.
        probe_counts: list[int] = []

        class _FakeClient:
            pass

        cal.client = _FakeClient()  # type: ignore[assignment]

        def _fake_count(prompt: str) -> int:
            # Count sensor lines (each starts with '[') as deterministic O(n) block counter.
            n_lines = prompt.count("\n[")
            cnt = int(round(n_lines * 28.5)) + 48
            probe_counts.append(cnt)
            return cnt

        cal.count_prompt_tokens = _fake_count  # type: ignore[method-assign]

        blocks, measured = cal.blocks_for_target(
            target_tokens=hard_cap_1m,
            purpose="decode",
            hard_max_tokens=hard_cap_1m,
        )
        self.assertGreater(blocks, 0)
        self.assertIsNotNone(measured)
        assert measured is not None
        # First probe intentionally overshot hard_cap_1m - 128; final calibrated count MUST be <= hard_cap_1m - 128.
        self.assertGreater(probe_counts[0], hard_cap_1m - 128)
        self.assertLessEqual(measured, hard_cap_1m - 128)
        self.assertGreaterEqual(measured, int(hard_cap_1m * 0.97))

        # Verify build_prompt with returned blocks also measures strictly <= hard_cap_1m - 128.
        actual_prompt = cal.build_prompt("CHECK-1M", blocks, 2, "decode")
        self.assertLessEqual(_fake_count(actual_prompt), hard_cap_1m - 128)

        # 2) Live mock server boundary test: server enforces HTTP 400 when prompt_tokens + max_tokens > max_ctx.
        state = MockServerState()
        state.max_ctx = 4096
        state.enforce_max_ctx_400 = True
        state.cold_ttft_s = 0.002
        state.warm_ttft_s = 0.001
        state.greedy_itl_s = 0.001

        with MockServerContext(state) as srv:
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "4096",
                    "--concurrencies",
                    "1",
                    "--modes",
                    "cold_prefill,decode_greedy,decode_steady_greedy",
                    "--max-tokens",
                    "64",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                ]
            )
            report, cells, findings = bpm.run_matrix(args, uma_reader=lambda: 28.0)
            self.assertEqual(report["summary"]["errors"], 0)
            self.assertEqual(len(cells), 1)
            self.assertEqual(cells[0].status, "OK")
            expected_hard_cap = 4096 - max(64, 4) - 64
            for mname in ("cold_prefill", "decode_greedy", "decode_steady_greedy"):
                mres = cells[0].modes[mname]
                self.assertEqual(mres.failed_requests, 0, f"{mname} hit HTTP 400 boundary!")
                self.assertEqual(mres.ok_requests, 1)
                self.assertLessEqual(mres.requests[0].prompt_tokens, expected_hard_cap - 128)
            self.assertFalse(any(f.category == "HTTP_OR_TIMEOUT_ERROR" for f in findings))

    def test_prefill_max_tokens_default_four_and_thinking_model_resilience(self) -> None:
        """Verify --prefill-max-tokens defaults to 4 and avoids false DEGENERATE_COMPLETION on thinking models."""
        parser = bpm.build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.prefill_max_tokens, 4)

        state = MockServerState()
        state.emit_empty_first_think_token = True
        state.cold_ttft_s = 0.004
        state.warm_ttft_s = 0.002
        state.greedy_itl_s = 0.001

        with MockServerContext(state) as srv:
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256",
                    "--concurrencies",
                    "2",
                    "--modes",
                    "cold_prefill,warm_replay",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                ]
            )
            self.assertEqual(args.prefill_max_tokens, 4)
            _, cells, findings = bpm.run_matrix(args, uma_reader=lambda: 28.0)
            self.assertEqual(cells[0].status, "OK")
            for mname in ("cold_prefill", "warm_replay"):
                mres = cells[0].modes[mname]
                self.assertEqual(mres.ok_requests, 2)
                self.assertEqual(mres.degenerate_requests, 0)
                self.assertGreater(mres.ttft_p50_ms, 0.0)
            self.assertFalse(any(f.category == "DEGENERATE_COMPLETION" for f in findings))

    def test_steady_state_decode_and_itl_split_on_staggered_prefill_streams(self) -> None:
        """Verify decode_steady_agg_tok_s and itl_steady_p99_ms vs itl_prefill_overlap_p99_ms on synthetic staggered streams."""
        def _mk_stream(slot_idx: int, t_start: float, ts: list[float]) -> bpm.RequestMetric:
            itls = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
            decode_s = ts[-1] - ts[0]
            return bpm.RequestMetric(
                slot_idx=slot_idx,
                launch_delay_ms=0.0,
                http_status=200,
                error=None,
                finish_reason="length",
                prompt_tokens=65536,
                cached_tokens=0,
                completion_tokens=len(ts),
                reasoning_tokens=0,
                output_chars=len(ts) * 6,
                degenerate=False,
                ttft_ms=(ts[0] - t_start) * 1000.0,
                total_ms=(ts[-1] - t_start) * 1000.0,
                decode_ms=decode_s * 1000.0,
                stream_prefill_tok_s=65536.0 / (ts[0] - t_start),
                stream_decode_tok_s=(len(ts) - 1) / decode_s,
                itl_p50_ms=bpm.percentile(itls, 50.0),
                itl_p95_ms=bpm.percentile(itls, 95.0),
                itl_p99_ms=bpm.percentile(itls, 99.0),
                max_gap_ms=max(itls),
                itl_count=len(itls),
                t_start=t_start,
                t_first_token=ts[0],
                t_last_token=ts[-1],
                t_end=ts[-1],
                itls_ms=itls,
                token_timestamps=ts,
            )

        # Stream 0 finishes prefill at t=1.00s, emits 2 fast tokens (10ms), then stalls 480ms while
        # Stream 1 runs cold prefill until t=1.50s, then BOTH decode smoothly at 10ms/tok (100 tok/s each = 200 agg)
        # during the simultaneous overlap window [1.50s, 2.00s] (500ms). Stream 1 drains until 2.50s.
        ts0 = [1.00, 1.01, 1.02] + [1.50 + 0.01 * i for i in range(51)]  # ends at 2.00s
        ts1 = [1.50 + 0.01 * i for i in range(101)]  # ends at 2.50s

        r0 = _mk_stream(0, 0.0, ts0)
        r1 = _mk_stream(1, 0.0, ts1)

        m_c2 = bpm.aggregate_mode_metrics(
            mode="decode_greedy",
            requests=[r0, r1],
            wall_ms=2500.0,
            health_diff=bpm.HealthDiff(),
        )
        # Overlap window is [1.50s, 2.00s] -> 500 ms; 50 tokens from stream 0 + 50 from stream 1 = 100 tokens -> 200 tok/s!
        self.assertAlmostEqual(m_c2.steady_overlap_ms, 500.0, places=2)
        self.assertAlmostEqual(m_c2.decode_steady_agg_tok_s, 200.0, places=1)
        # Arrival-to-drain decode_agg_tok_s is heavily diluted (~102 tok/s) by Stream 1's cold prefill & drain.
        self.assertLess(m_c2.decode_agg_tok_s, 110.0)
        # Steady ITL p99 is clean ~10 ms; prefill-overlap ITL p99 captures the 480 ms stall!
        self.assertAlmostEqual(m_c2.itl_steady_p99_ms, 10.0, places=1)
        self.assertGreater(m_c2.itl_prefill_overlap_p99_ms, 450.0)

        # Build C1 baseline (100 tok/s steady) + C2 staggered cell and verify gap detector behavior:
        # 1) NO false NEGATIVE_SCALING (uses decode_steady_agg_tok_s=200 vs C1=100 -> 2.0x!).
        # 2) PREFILL_INTERFERENCE_ITL_SPIKE IS flagged separately, while ITL_P99_SPIKE is NOT falsely flagged!
        ts_c1 = [0.50 + 0.01 * i for i in range(51)]  # 500 ms overlap, 100 tok/s steady
        m_c1 = bpm.aggregate_mode_metrics(
            mode="decode_greedy",
            requests=[_mk_stream(0, 0.0, ts_c1)],
            wall_ms=1000.0,
            health_diff=bpm.HealthDiff(),
        )
        self.assertAlmostEqual(m_c1.decode_steady_agg_tok_s, 100.0, places=1)
        self.assertEqual(m_c1.itl_prefill_overlap_p99_ms, 0.0)

        pf1 = bpm.estimate_cell_preflight(65536, 1, 28.0, 16000.0, 1.15, 102.0, 1048576, 32, 16, 16384, 128)
        pf2 = bpm.estimate_cell_preflight(65536, 2, 28.0, 16000.0, 1.15, 102.0, 1048576, 32, 16, 16384, 128)
        c1 = bpm.CellResult(ctx=65536, ctx_label="64K", concurrency=1, status="OK", skip_reason="", preflight=pf1, modes={"decode_greedy": m_c1})
        c2 = bpm.CellResult(ctx=65536, ctx_label="64K", concurrency=2, status="OK", skip_reason="", preflight=pf2, modes={"decode_greedy": m_c2})

        findings = bpm.detect_gaps_and_cliffs([c1, c2])
        cats = {f.category for f in findings}
        self.assertIn("PREFILL_INTERFERENCE_ITL_SPIKE", cats)
        self.assertNotIn("ITL_P99_SPIKE", cats)
        self.assertNotIn("NEGATIVE_SCALING", cats)
        self.assertNotIn("SCALING_EFFICIENCY_DROP", cats)

        # Verify NEGATIVE_SCALING and CONTEXT_CLIFF_DECODE DO fire when decode_steady_agg_tok_s actually drops.
        ts_slow_c2 = [1.00 + 0.03 * i for i in range(30)]  # ~33 tok/s per stream -> ~66 tok/s agg (< 100 C1)
        m_slow = bpm.aggregate_mode_metrics(
            mode="decode_greedy",
            requests=[_mk_stream(0, 0.0, ts_slow_c2), _mk_stream(1, 0.0, ts_slow_c2)],
            wall_ms=1900.0,
            health_diff=bpm.HealthDiff(),
        )
        self.assertGreater(m_slow.steady_overlap_ms, 200.0)
        self.assertLess(m_slow.decode_steady_agg_tok_s, 75.0)
        c2_slow = bpm.CellResult(ctx=65536, ctx_label="64K", concurrency=2, status="OK", skip_reason="", preflight=pf2, modes={"decode_greedy": m_slow})
        pf_short = bpm.estimate_cell_preflight(256, 2, 28.0, 16000.0, 1.15, 102.0, 1048576, 32, 16, 16384, 128)
        c2_short = bpm.CellResult(ctx=256, ctx_label="short(256)", concurrency=2, status="OK", skip_reason="", preflight=pf_short, modes={"decode_greedy": m_c2})
        reg_findings = bpm.detect_gaps_and_cliffs([c1, c2_short, c2_slow])
        reg_cats = {(f.category, f.metric) for f in reg_findings}
        self.assertIn(("NEGATIVE_SCALING", "decode_steady_agg_tok_s"), reg_cats)
        self.assertIn(("CONTEXT_CLIFF_DECODE", "decode_steady_agg_tok_s"), reg_cats)

    def test_decode_steady_greedy_and_sampled_modes_on_mock_server(self) -> None:
        """Verify decode_steady_greedy and decode_steady_sampled pre-prime KV and overlap cleanly on CPU mock server."""
        state = MockServerState()
        state.cold_ttft_s = 0.055  # Slow cold prefill
        state.warm_ttft_s = 0.002  # Fast warm replay after pre-priming
        state.greedy_itl_s = 0.004
        state.sampled_itl_s = 0.004

        with MockServerContext(state) as srv, tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "steady.json"
            out_md = Path(td) / "steady.md"
            parser = bpm.build_arg_parser()
            args = parser.parse_args(
                [
                    "--arch",
                    "m5",
                    "--base-url",
                    srv.base_url,
                    "--contexts",
                    "256,2048",
                    "--concurrencies",
                    "1,2,4",
                    "--modes",
                    "decode_steady_greedy,decode_steady_sampled",
                    "--max-tokens",
                    "14",
                    "--cooldown-ms",
                    "0",
                    "--base-uma-gib",
                    "28.0",
                    "--no-gpu-telemetry",
                    "--quiet",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ]
            )
            report, cells, _ = bpm.run_matrix(args, uma_reader=lambda: 28.0)
            self.assertFalse(report["aborted"])
            self.assertEqual(report["summary"]["completed"], 6)
            self.assertEqual(report["summary"]["errors"], 0)

            for cell in cells:
                self.assertEqual(cell.status, "OK")
                for mname in ("decode_steady_greedy", "decode_steady_sampled"):
                    mres = cell.modes[mname]
                    self.assertEqual(mres.ok_requests, cell.concurrency)
                    self.assertEqual(mres.failed_requests, 0)
                    self.assertEqual(mres.degenerate_requests, 0)
                    # Pre-priming must have warmed all C slots so replay hits prefix cache with fast TTFT.
                    self.assertGreaterEqual(mres.cache_hit_ratio, 0.99)
                    self.assertLess(mres.ttft_p99_ms, 45.0)
                    self.assertGreater(mres.steady_overlap_ms, 0.0)
                    self.assertGreater(mres.decode_steady_agg_tok_s, 0.0)
                    self.assertGreater(mres.itl_steady_p99_ms, 0.0)
                    self.assertIn("steady_primed=", mres.note)

            # Verify steady-state throughput scales positively from C1 -> C4 at 2048 ctx.
            by_key = {(c.ctx, c.concurrency): c for c in cells}
            c1_sg = by_key[(2048, 1)].modes["decode_steady_greedy"].decode_steady_agg_tok_s
            c4_sg = by_key[(2048, 4)].modes["decode_steady_greedy"].decode_steady_agg_tok_s
            self.assertGreater(c4_sg, c1_sg * 2.0)

            # Verify JSON & Markdown include steady metrics and tables.
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            sample_mode = parsed["cells"][-1]["modes"]["decode_steady_greedy"]
            for key in (
                "decode_steady_agg_tok_s",
                "steady_overlap_ms",
                "itl_steady_p99_ms",
                "itl_prefill_overlap_p99_ms",
            ):
                self.assertIn(key, sample_mode)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("Decode Steady Greedy Aggregate", md)
            self.assertIn("Decode Steady Sampled Aggregate", md)
            self.assertIn("steady ", md)
            self.assertIn("st=", md)


if __name__ == "__main__":
    unittest.main()
