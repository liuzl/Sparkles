#!/usr/bin/env python3
"""
HTTP/SSE behavioral verification driver for build/sparkles_server.
Exercises each mapped user-facing feature over real TCP/HTTP/SSE and saves
lossless structured evidence JSON artifacts (exact requests, full responses,
full SSE frame transcripts, and pass/fail verdicts even on failure) to --evidence-dir.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request


def record_exchange(ev: dict, label: str, request, response) -> None:
    ev.setdefault("exchanges", []).append({
        "label": label,
        "request": request,
        "response": response,
    })


def _safe_decode_json_body(raw_bytes: bytes) -> tuple[bool, bool, object]:
    """Safely decode raw HTTP body without ever raising on invalid UTF-8 or invalid JSON,
    retaining lossless base64 raw bytes on UTF-8 errors."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, False, {
            "utf8_error": str(exc),
            "raw_lossy": raw_bytes.decode("utf-8", errors="replace"),
            "raw_bytes_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }
    try:
        return True, True, json.loads(text)
    except Exception as exc:
        return True, False, {"json_error": str(exc), "raw": text}


_TCHAR = rb"[!#$%&'*+\-.^_`|~0-9A-Za-z]"
_TOKEN = _TCHAR + rb"+"
_BWS = rb"[ \t]*"
_QSTR = rb'"(?:[\t \x21\x23-\x5b\x5d-\x7e\x80-\xff]|\\[\t \x21-\x7e\x80-\xff])*"'
_CHUNK_EXT = rb"(?:" + _BWS + rb";" + _BWS + _TOKEN + rb"(?:" + _BWS + rb"=" + _BWS + rb"(?:" + _TOKEN + rb"|" + _QSTR + rb"))?)*"
_CHUNK_LINE_RE = re.compile(rb"^([0-9A-Fa-f]+)" + _CHUNK_EXT + rb"$")
_TRAILER_FIELD_RE = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+:[\x20\x09\x21-\x7e\x80-\xff]*$")


def _iter_resp_bytes_lossless(resp):
    """Yield raw decoded HTTP body chunks using single-recv read1() so partial data
    received before a TCP reset is never swallowed, while strictly enforcing both
    Content-Length and RFC 9112 chunked transfer-encoding termination (including
    the mandatory empty trailer CRLF after the zero-length chunk)."""
    inner = resp.fp if isinstance(resp, urllib.error.HTTPError) and getattr(resp, "fp", None) is not None else resp
    if getattr(inner, "chunked", False):
        raw_fp = getattr(inner, "fp", None)
        if raw_fp is None:
            raise ValueError("truncated chunked HTTP body: response stream already closed")
        raw_reader = getattr(raw_fp, "read1", raw_fp.read)
        buf = bytearray()
        state = "SIZE"
        chunk_rem = 0

        def _fill() -> bool:
            chunk = raw_reader(4096)
            if not chunk:
                return False
            buf.extend(chunk)
            return True

        while True:
            if state == "SIZE":
                nl = buf.find(b"\n")
                while nl == -1:
                    if not _fill():
                        raise ValueError("truncated chunked HTTP body: EOF reading chunk size")
                    nl = buf.find(b"\n")
                line = bytes(buf[:nl + 1])
                del buf[:nl + 1]
                if not line.endswith(b"\r\n"):
                    raise ValueError(f"malformed chunked HTTP body: chunk size missing CRLF: {line!r}")
                m_chunk = _CHUNK_LINE_RE.fullmatch(line[:-2])
                if m_chunk is None:
                    raise ValueError(f"malformed chunked HTTP body: invalid chunk size/ext line {line[:-2]!r}")
                chunk_rem = int(m_chunk.group(1), 16)
                state = "TRAILER" if chunk_rem == 0 else "DATA"
            elif state == "DATA":
                if not buf:
                    if not _fill():
                        raise ValueError(f"truncated chunked HTTP body: {chunk_rem} bytes remaining in chunk")
                take = min(chunk_rem, len(buf))
                if take > 0:
                    yield bytes(buf[:take])
                    del buf[:take]
                    chunk_rem -= take
                if chunk_rem == 0:
                    state = "DATA_CRLF"
            elif state == "DATA_CRLF":
                while len(buf) < 2:
                    if not _fill():
                        raise ValueError("truncated chunked HTTP body: EOF waiting for chunk CRLF")
                if buf[:2] != b"\r\n":
                    raise ValueError(f"malformed chunked HTTP body: expected CRLF after chunk, got {bytes(buf[:2])!r}")
                del buf[:2]
                state = "SIZE"
            elif state == "TRAILER":
                nl = buf.find(b"\n")
                while nl == -1:
                    if not _fill():
                        raise ValueError("truncated chunked HTTP body: EOF before final trailer CRLF")
                    nl = buf.find(b"\n")
                line = bytes(buf[:nl + 1])
                del buf[:nl + 1]
                if not line.endswith(b"\r\n"):
                    raise ValueError(f"malformed chunked HTTP body: trailer missing CRLF: {line!r}")
                if line == b"\r\n":
                    close_conn = getattr(inner, "_close_conn", None)
                    if callable(close_conn):
                        close_conn()
                    return
                if not _TRAILER_FIELD_RE.fullmatch(line[:-2]):
                    raise ValueError(f"malformed chunked HTTP body: invalid trailer header {line!r}")
    else:
        reader = getattr(inner, "read1", inner.read)
        while True:
            chunk = reader(4096)
            if not chunk:
                rem = getattr(inner, "length", None)
                if isinstance(rem, int) and rem > 0:
                    raise ValueError(f"truncated HTTP body: {rem} bytes remaining of Content-Length")
                return
            yield chunk


def _read_resp_bytes_lossless(resp) -> tuple[bytes, str | None]:
    """Read HTTP response body using single-recv read1() chunks so any partial body
    received before a mid-read TCP reset/IncompleteRead is never swallowed by BufferedReader,
    and verify at EOF that no Content-Length/chunked bytes or trailer CRLF remain owed."""
    buf = bytearray()
    err = None
    try:
        for chunk in _iter_resp_bytes_lossless(resp):
            buf.extend(chunk)
    except Exception as exc:
        partial = getattr(exc, "partial", None)
        if isinstance(partial, (bytes, bytearray)) and partial:
            buf.extend(partial)
        err = str(exc)
    return bytes(buf), err


def http_get_json(url: str, timeout: float = 10.0):
    status = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            status = resp.status
            raw, read_err = _read_resp_bytes_lossless(resp)
            if read_err is not None:
                return status, {
                    "malformed_response": True,
                    "read_error": read_err,
                    "raw_bytes_len": len(raw),
                    "raw_bytes_b64": base64.b64encode(raw).decode("ascii"),
                    "raw_lossy": raw.decode("utf-8", errors="replace"),
                }
            utf8_ok, json_ok, parsed = _safe_decode_json_body(raw)
            if not (utf8_ok and json_ok):
                return status, {"malformed_response": True, "detail": parsed}
            return status, parsed
    except urllib.error.HTTPError as e:
        raw, read_err = _read_resp_bytes_lossless(e)
        if read_err is not None:
            return e.code, {
                "malformed_response": True,
                "read_error": read_err,
                "raw_bytes_len": len(raw),
                "raw_bytes_b64": base64.b64encode(raw).decode("ascii"),
                "raw_lossy": raw.decode("utf-8", errors="replace"),
            }
        utf8_ok, json_ok, parsed = _safe_decode_json_body(raw)
        if not (utf8_ok and json_ok):
            return e.code, {"malformed_response": True, "detail": parsed}
        return e.code, parsed
    except Exception as exc:
        return status, {"transport_error": str(exc)}


def http_post_json(url: str, payload, timeout: float = 120.0):
    raw = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=raw, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    status = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            body_bytes, read_err = _read_resp_bytes_lossless(resp)
            if read_err is not None:
                return status, {
                    "malformed_response": True,
                    "read_error": read_err,
                    "raw_bytes_len": len(body_bytes),
                    "raw_bytes_b64": base64.b64encode(body_bytes).decode("ascii"),
                    "raw_lossy": body_bytes.decode("utf-8", errors="replace"),
                }, time.monotonic() - t0
            utf8_ok, json_ok, parsed = _safe_decode_json_body(body_bytes)
            if not (utf8_ok and json_ok):
                return status, {"malformed_response": True, "detail": parsed}, time.monotonic() - t0
            return status, parsed, time.monotonic() - t0
    except urllib.error.HTTPError as e:
        body_bytes, read_err = _read_resp_bytes_lossless(e)
        if read_err is not None:
            return e.code, {
                "malformed_response": True,
                "read_error": read_err,
                "raw_bytes_len": len(body_bytes),
                "raw_bytes_b64": base64.b64encode(body_bytes).decode("ascii"),
                "raw_lossy": body_bytes.decode("utf-8", errors="replace"),
            }, time.monotonic() - t0
        utf8_ok, json_ok, parsed = _safe_decode_json_body(body_bytes)
        if not (utf8_ok and json_ok):
            return e.code, {"malformed_response": True, "detail": parsed}, time.monotonic() - t0
        return e.code, parsed, time.monotonic() - t0
    except Exception as exc:
        return status, {"transport_error": str(exc)}, time.monotonic() - t0


def _has_nonempty_delta_fields(delta: dict) -> bool:
    for v in delta.values():
        if v not in (None, "", [], {}):
            return True
    return False


def parse_sse_lines(lines_iter, t0: float, status: int, content_type: str) -> dict:
    """Strictly parse an entire SSE stream through EOF without raising on malformed
    UTF-8, malformed JSON, or malformed choice schemas (recording raw bytes/frames so
    callers always persist lossless diagnostic evidence before asserting)."""
    ttft = None
    first_token_t = None
    reasoning = []
    content = []
    text_chunks = []
    tool_calls_map: dict[int, dict] = {}
    tool_arg_chunks = 0
    tool_call_indices = []
    raw_frames = []
    raw_bytes_buf = bytearray()
    invalid_utf8_lines = []
    framing_errors = []
    order_violations = []
    usage = None
    finish_reason = None
    saw_done = False
    done_count = 0
    frames_after_done = 0
    bad_framing_count = 0
    utf8_error_count = 0
    stream_read_error = None
    role_indices = []
    reasoning_indices = []
    content_indices = []
    finish_indices = []
    usage_indices = []
    done_idx = None
    sse_error = None

    cur_block: list[str] = []

    def process_block(lines: list[str]):
        nonlocal ttft, first_token_t, usage, finish_reason, saw_done, done_count
        nonlocal frames_after_done, bad_framing_count, done_idx, sse_error, tool_arg_chunks
        if not lines:
            return
        idx = len(raw_frames)
        if saw_done:
            frames_after_done += 1
            order_violations.append(f"frame {idx} appeared after [DONE]: {lines!r}")
        if len(lines) != 1 or not lines[0].startswith("data: "):
            bad_framing_count += 1
            framing_errors.append(f"malformed block at idx {idx}: {lines!r}")
            raw_frames.append("\n".join(lines))
            return

        body = lines[0][6:]
        raw_frames.append(body)

        if body == "[DONE]":
            done_count += 1
            if done_count > 1:
                order_violations.append(f"duplicate [DONE] at frame {idx}")
            if done_idx is None:
                done_idx = idx
            saw_done = True
            return

        try:
            obj = json.loads(body)
        except Exception as exc:
            bad_framing_count += 1
            framing_errors.append(f"invalid JSON at frame {idx}: {exc}")
            return

        if not isinstance(obj, dict):
            bad_framing_count += 1
            framing_errors.append(f"non-object JSON at frame {idx}")
            return

        if obj.get("error") is not None:
            sse_error = obj["error"]

        if "usage" in obj and obj["usage"] is not None:
            usage = obj["usage"]
            usage_indices.append(idx)

        choices = obj.get("choices", [])
        if choices is None:
            choices = []
        if not isinstance(choices, list):
            bad_framing_count += 1
            framing_errors.append(f"non-list choices at frame {idx}: {type(choices).__name__}")
            return

        for ci, ch in enumerate(choices):
            if not isinstance(ch, dict):
                bad_framing_count += 1
                framing_errors.append(f"non-object choice[{ci}] at frame {idx}: {ch!r}")
                continue

            raw_delta = ch.get("delta")
            if raw_delta is not None and not isinstance(raw_delta, dict):
                bad_framing_count += 1
                framing_errors.append(f"non-object delta in choice[{ci}] at frame {idx}: {raw_delta!r}")
                delta = {}
            else:
                delta = raw_delta or {}

            # Reject ANY non-empty delta field (content, reasoning_content, refusal, tool_calls,
            # role, etc.) or text field appearing after finish_reason across ALL choices!
            if finish_indices:
                if _has_nonempty_delta_fields(delta):
                    order_violations.append(
                        f"non-empty delta after finish_reason in choice[{ci}] at frame {idx}: {delta!r}"
                    )
                tx_late = ch.get("text")
                if tx_late not in (None, ""):
                    order_violations.append(
                        f"text after finish_reason in choice[{ci}] at frame {idx}: {tx_late!r}"
                    )

            # Validate token field types across ALL choices (not only choice[0])
            rc = delta.get("reasoning_content")
            if rc is not None and not isinstance(rc, str):
                bad_framing_count += 1
                framing_errors.append(f"non-string reasoning_content in choice[{ci}] at frame {idx}: {rc!r}")
                rc = None
            ct = delta.get("content")
            if ct is not None and not isinstance(ct, str):
                bad_framing_count += 1
                framing_errors.append(f"non-string content in choice[{ci}] at frame {idx}: {ct!r}")
                ct = None
            tx = ch.get("text")
            if tx is not None and not isinstance(tx, str):
                bad_framing_count += 1
                framing_errors.append(f"non-string text in choice[{ci}] at frame {idx}: {tx!r}")
                tx = None
            role_val = delta.get("role")
            if role_val is not None and not isinstance(role_val, str):
                bad_framing_count += 1
                framing_errors.append(f"non-string role in choice[{ci}] at frame {idx}: {role_val!r}")
            tcs_val = delta.get("tool_calls")
            if tcs_val is not None:
                if not isinstance(tcs_val, list):
                    bad_framing_count += 1
                    framing_errors.append(f"non-list tool_calls in choice[{ci}] at frame {idx}: {tcs_val!r}")
                    tcs_val = None
                else:
                    for tci, tc_item in enumerate(tcs_val):
                        if not isinstance(tc_item, dict):
                            bad_framing_count += 1
                            framing_errors.append(f"non-object tool_calls[{tci}] in choice[{ci}] at frame {idx}")
                            continue
                        fn_v = tc_item.get("function")
                        if fn_v is not None and not isinstance(fn_v, dict):
                            bad_framing_count += 1
                            framing_errors.append(f"non-object tool_calls[{tci}].function in choice[{ci}] at frame {idx}")
                        elif isinstance(fn_v, dict):
                            if fn_v.get("name") is not None and not isinstance(fn_v.get("name"), str):
                                bad_framing_count += 1
                                framing_errors.append(f"non-string tool_calls[{tci}].function.name in choice[{ci}] at frame {idx}")
                            if fn_v.get("arguments") is not None and not isinstance(fn_v.get("arguments"), str):
                                bad_framing_count += 1
                                framing_errors.append(f"non-string tool_calls[{tci}].function.arguments in choice[{ci}] at frame {idx}")

            if ci == 0:
                if "role" in delta:
                    if delta.get("role") != "assistant" or idx != 0 or role_indices:
                        order_violations.append(f"unexpected role delta at frame {idx}: {delta!r}")
                    role_indices.append(idx)

                if rc:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                        first_token_t = now
                    if content_indices or tool_call_indices:
                        order_violations.append(f"reasoning_content after content/tool_calls at frame {idx}")
                    reasoning_indices.append(idx)
                    reasoning.append(rc)

                if ct:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                        first_token_t = now
                    content_indices.append(idx)
                    content.append(ct)

                if tx:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                        first_token_t = now
                    content_indices.append(idx)
                    text_chunks.append(tx)

                if isinstance(tcs_val, list) and tcs_val:
                    now = time.monotonic()
                    if ttft is None:
                        ttft = now - t0
                        first_token_t = now
                    tool_call_indices.append(idx)
                    for tc_item in tcs_val:
                        if not isinstance(tc_item, dict):
                            continue
                        tc_idx = tc_item.get("index", 0)
                        if not isinstance(tc_idx, int):
                            tc_idx = 0
                        entry = tool_calls_map.setdefault(
                            tc_idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if isinstance(tc_item.get("id"), str) and tc_item["id"]:
                            entry["id"] = tc_item["id"]
                        fn_v = tc_item.get("function")
                        if isinstance(fn_v, dict):
                            if isinstance(fn_v.get("name"), str) and fn_v["name"]:
                                entry["function"]["name"] = fn_v["name"]
                            if isinstance(fn_v.get("arguments"), str) and fn_v["arguments"]:
                                entry["function"]["arguments"] += fn_v["arguments"]
                                tool_arg_chunks += 1

            if ch.get("finish_reason") is not None:
                if finish_indices:
                    order_violations.append(f"duplicate finish_reason in choice[{ci}] at frame {idx}")
                if ci == 0:
                    finish_reason = ch["finish_reason"]
                finish_indices.append(idx)

    line_no = 0
    try:
        for raw_line in lines_iter:
            line_no += 1
            if isinstance(raw_line, (bytes, bytearray)):
                raw_bytes_buf.extend(raw_line)
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    utf8_error_count += 1
                    bad_framing_count += 1
                    framing_errors.append(f"invalid UTF-8 at line {line_no}: {exc}")
                    invalid_utf8_lines.append({"line_no": line_no, "raw_hex": bytes(raw_line).hex()})
                    line = raw_line.decode("utf-8", errors="replace")
            else:
                raw_bytes_buf.extend(raw_line.encode("utf-8", errors="replace"))
                line = raw_line

            if line.endswith("\r\n"):
                line = line[:-2]
            elif line.endswith("\n"):
                line = line[:-1]
            if line == "":
                process_block(cur_block)
                cur_block = []
            else:
                cur_block.append(line)
    except Exception as exc:
        stream_read_error = str(exc)
        bad_framing_count += 1
        framing_errors.append(f"stream read error after {len(raw_frames)} frames: {exc}")

    if cur_block:
        # Trailing non-blank-line-terminated data violates SSE framing
        bad_framing_count += 1
        framing_errors.append(f"unterminated trailing SSE block: {cur_block!r}")
        if saw_done:
            frames_after_done += 1
            order_violations.append(f"unterminated data after [DONE]: {cur_block!r}")
        raw_frames.append("\n".join(cur_block))

    end_t = time.monotonic()
    elapsed = end_t - t0
    return {
        "status": status,
        "content_type": content_type,
        "saw_done": saw_done,
        "done_count": done_count,
        "frames_after_done": frames_after_done,
        "bad_framing_count": bad_framing_count,
        "utf8_error_count": utf8_error_count,
        "invalid_utf8_lines": invalid_utf8_lines,
        "stream_read_error": stream_read_error,
        "framing_errors": framing_errors,
        "order_violations": order_violations,
        "role_indices": role_indices,
        "reasoning_indices": reasoning_indices,
        "content_indices": content_indices,
        "finish_indices": finish_indices,
        "usage_indices": usage_indices,
        "first_role_idx": role_indices[0] if role_indices else None,
        "first_reasoning_idx": reasoning_indices[0] if reasoning_indices else None,
        "last_reasoning_idx": reasoning_indices[-1] if reasoning_indices else None,
        "first_content_idx": content_indices[0] if content_indices else None,
        "last_content_idx": content_indices[-1] if content_indices else None,
        "finish_idx": finish_indices[0] if finish_indices else None,
        "done_idx": done_idx,
        "frame_count": len(raw_frames),
        "raw_frames": raw_frames,
        "raw_bytes_len": len(raw_bytes_buf),
        "raw_bytes_b64": base64.b64encode(bytes(raw_bytes_buf)).decode("ascii") if (utf8_error_count > 0 or bad_framing_count > 0) else "",
        "sse_error": sse_error,
        "ttft_ms": (ttft if ttft is not None else elapsed) * 1e3,
        "elapsed_s": elapsed,
        "start_t": t0,
        "first_token_t": first_token_t,
        "end_t": end_t,
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "text": "".join(text_chunks),
        "tool_calls": [tool_calls_map[k] for k in sorted(tool_calls_map.keys())],
        "tool_arg_chunks": tool_arg_chunks,
        "tool_call_indices": tool_call_indices,
        "usage": usage,
        "finish_reason": finish_reason,
    }


def http_post_sse(url: str, payload: dict, timeout: float = 120.0) -> dict:
    """POST JSON to an SSE endpoint, reading to EOF and always returning a structured dict
    (even on HTTP errors or transport exceptions) so callers record full diagnostic evidence
    before asserting."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")

            def _iter_raw_lines_lossless():
                """Read raw chunks via single-recv _iter_resp_bytes_lossless before splitting into lines so even
                an unterminated partial line received right before ConnectionResetError is yielded, and
                chunked trailer CRLF / Content-Length truncation is strictly enforced!"""
                pending = bytearray()
                try:
                    for chunk in _iter_resp_bytes_lossless(resp):
                        pending.extend(chunk)
                        while True:
                            nl = pending.find(b"\n")
                            if nl == -1:
                                break
                            yield bytes(pending[:nl + 1])
                            del pending[:nl + 1]
                except Exception as exc:
                    partial = getattr(exc, "partial", None)
                    if isinstance(partial, (bytes, bytearray)) and partial:
                        pending.extend(partial)
                    if pending:
                        yield bytes(pending)
                        pending.clear()
                    raise
                if pending:
                    yield bytes(pending)
                    pending.clear()

            return parse_sse_lines(_iter_raw_lines_lossless(), t0, status, ctype)
    except urllib.error.HTTPError as e:
        body_bytes, read_err = _read_resp_bytes_lossless(e)
        body = body_bytes.decode("utf-8", errors="replace")
        end_t = time.monotonic()
        framing_errs = [f"HTTP {e.code}"]
        if read_err is not None:
            framing_errs.append(f"HTTP {e.code} body read error: {read_err}")
        return {
            "status": e.code,
            "content_type": e.headers.get("Content-Type", "") if e.headers else "",
            "http_error_body": body,
            "saw_done": False,
            "done_count": 0,
            "frames_after_done": 0,
            "bad_framing_count": 1 + (1 if read_err is not None else 0),
            "utf8_error_count": 0,
            "stream_read_error": read_err,
            "framing_errors": framing_errs,
            "order_violations": [f"HTTP {e.code}"],
            "role_indices": [],
            "reasoning_indices": [],
            "content_indices": [],
            "finish_indices": [],
            "usage_indices": [],
            "first_role_idx": None,
            "first_reasoning_idx": None,
            "last_reasoning_idx": None,
            "first_content_idx": None,
            "last_content_idx": None,
            "finish_idx": None,
            "done_idx": None,
            "frame_count": 0,
            "raw_frames": [],
            "raw_bytes_len": len(body_bytes),
            "raw_bytes_b64": base64.b64encode(body_bytes).decode("ascii"),
            "sse_error": {"http_status": e.code, "body": body, "read_error": read_err},
            "ttft_ms": (end_t - t0) * 1e3,
            "elapsed_s": end_t - t0,
            "start_t": t0,
            "first_token_t": None,
            "end_t": end_t,
            "reasoning": "",
            "content": "",
            "text": "",
            "tool_calls": [],
            "tool_arg_chunks": 0,
            "tool_call_indices": [],
            "usage": None,
            "finish_reason": None,
        }
    except Exception as exc:
        end_t = time.monotonic()
        return {
            "status": 0,
            "content_type": "",
            "http_error_body": str(exc),
            "saw_done": False,
            "done_count": 0,
            "frames_after_done": 0,
            "bad_framing_count": 1,
            "utf8_error_count": 0,
            "framing_errors": [f"transport error: {exc}"],
            "order_violations": [f"transport error: {exc}"],
            "role_indices": [],
            "reasoning_indices": [],
            "content_indices": [],
            "finish_indices": [],
            "usage_indices": [],
            "first_role_idx": None,
            "first_reasoning_idx": None,
            "last_reasoning_idx": None,
            "first_content_idx": None,
            "last_content_idx": None,
            "finish_idx": None,
            "done_idx": None,
            "frame_count": 0,
            "raw_frames": [],
            "raw_bytes_len": 0,
            "raw_bytes_hex_preview": "",
            "sse_error": {"transport_error": str(exc)},
            "ttft_ms": (end_t - t0) * 1e3,
            "elapsed_s": end_t - t0,
            "start_t": t0,
            "first_token_t": None,
            "end_t": end_t,
            "reasoning": "",
            "content": "",
            "text": "",
            "usage": None,
            "finish_reason": None,
        }


def assert_valid_sse_stream(r: dict, *, expect_chat: bool, expect_reasoning: bool = False) -> None:
    assert r["status"] == 200, f"Expected HTTP 200 SSE, got {r['status']}: {r.get('http_error_body', r.get('sse_error'))}"
    assert "text/event-stream" in r["content_type"], f"Expected text/event-stream, got {r['content_type']!r}"
    assert r["bad_framing_count"] == 0, f"Malformed SSE framing: {r['framing_errors']}"
    assert r["sse_error"] is None, f"Unexpected SSE error: {r['sse_error']}"
    assert not r["order_violations"], f"SSE event order violations: {r['order_violations']}"
    assert r["saw_done"] and r["done_count"] == 1 and r["frames_after_done"] == 0, (
        f"Invalid [DONE] termination: saw_done={r['saw_done']} done_count={r['done_count']} after={r['frames_after_done']}"
    )
    assert r["done_idx"] == r["frame_count"] - 1, f"[DONE] not final frame: done_idx={r['done_idx']} count={r['frame_count']}"
    assert len(r["finish_indices"]) == 1 and r["finish_idx"] < r["done_idx"], (
        f"Expected single finish_reason before [DONE], got {r['finish_indices']} vs done={r['done_idx']}"
    )
    if expect_chat:
        assert r["role_indices"] == [0], f"Expected single role delta at frame 0, got {r['role_indices']}"
    if expect_reasoning:
        assert len(r["reasoning"]) > 0 and r["reasoning_indices"], "Expected non-empty reasoning"
        assert len(r["content"]) > 0 and r["content_indices"], "Expected non-empty content"
        assert r["last_reasoning_idx"] < r["first_content_idx"], (
            f"Reasoning overlapped/followed content: last_r={r['last_reasoning_idx']} first_c={r['first_content_idx']}"
        )
        assert r["last_content_idx"] < r["finish_idx"], (
            f"Content did not precede finish_reason: last_c={r['last_content_idx']} finish={r['finish_idx']}"
        )


def raw_tcp_exchange(base_url: str, wire_bytes: bytes, timeout: float = 10.0) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(wire_bytes)
        chunks = []
        while True:
            try:
                buf = sock.recv(4096)
            except socket.timeout:
                break
            if not buf:
                break
            chunks.append(buf)
    resp = b"".join(chunks).decode("utf-8", errors="replace")
    first_line = resp.split("\r\n", 1)[0]
    parts = first_line.split(" ")
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return code, resp


def drive_chat_sse(base: str, ev: dict) -> None:
    sse_req = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": "You are a concise math assistant."},
            {"role": "user", "content": "What is 17 * 23? Show brief reasoning then give the final answer."},
        ],
        "max_tokens": 160,
        "temperature": 0.0,
        "enable_thinking": True,
        "stream": True,
    }
    r_sse = http_post_sse(f"{base}/v1/chat/completions", sse_req)
    record_exchange(ev, "chat_sse_thinking", sse_req, r_sse)
    ev["sse"] = {
        "status": r_sse["status"],
        "bad_framing_count": r_sse["bad_framing_count"],
        "order_violations": r_sse["order_violations"],
        "done_count": r_sse["done_count"],
        "frames_after_done": r_sse["frames_after_done"],
        "event_order": {
            "role_indices": r_sse["role_indices"],
            "first_reasoning_idx": r_sse["first_reasoning_idx"],
            "last_reasoning_idx": r_sse["last_reasoning_idx"],
            "first_content_idx": r_sse["first_content_idx"],
            "last_content_idx": r_sse["last_content_idx"],
            "finish_idx": r_sse["finish_idx"],
            "done_idx": r_sse["done_idx"],
        },
        "usage": r_sse["usage"],
        "ttft_ms": round(r_sse["ttft_ms"], 2),
        "tok_s": round(
            (r_sse["usage"]["completion_tokens"] if r_sse["usage"] else 0) / max(r_sse["elapsed_s"], 1e-6), 2
        ),
        "reasoning": r_sse["reasoning"],
        "content": r_sse["content"],
    }
    assert_valid_sse_stream(r_sse, expect_chat=True, expect_reasoning=True)
    assert r_sse["usage"] and r_sse["usage"]["completion_tokens"] > 0
    assert "391" in r_sse["content"], f"Expected 391 in content: {r_sse['content']!r}"

    stop_req = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas: 1, 2, 3, ..."}],
        "max_tokens": 64,
        "temperature": 0.0,
        "enable_thinking": False,
        "stop": ["5"],
        "stream": False,
    }
    st_code, stop_resp, _ = http_post_json(f"{base}/v1/chat/completions", stop_req)
    record_exchange(ev, "chat_nonstream_stop", stop_req, {"status": st_code, "body": stop_resp})
    ev["stop_nonstream"] = {"status": st_code, "response": stop_resp}
    assert st_code == 200, f"Expected 200 for stop_nonstream, got {st_code}: {stop_resp}"
    msg = stop_resp["choices"][0]["message"]
    assert "5" not in msg["content"], f"Stop sequence leaked: {msg['content']!r}"
    assert stop_resp["choices"][0]["finish_reason"] == "stop"
    assert not msg.get("reasoning_content"), "enable_thinking=False should not emit reasoning_content"


def drive_prefix_cache(base: str, ev: dict) -> None:
    st_hb, h_before = http_get_json(f"{base}/health")
    record_exchange(ev, "health_before", {"method": "GET", "path": "/health"}, {"status": st_hb, "body": h_before})
    ev["health_before"] = h_before
    assert st_hb == 200

    long_sys = "System architecture specification:\n" + "\n".join(
        f"- Module {i}: handles subsystem {i} with bounded queue depth {16 + i} and CRC32 checks."
        for i in range(36)
    )
    req_t1 = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
        "enable_thinking": True,
        "stream": True,
    }
    t1 = http_post_sse(f"{base}/v1/chat/completions", req_t1)
    record_exchange(ev, "turn1_cold", req_t1, t1)
    ev["turn1"] = {"usage": t1["usage"], "ttft_ms": round(t1["ttft_ms"], 2), "content": t1["content"]}
    assert_valid_sse_stream(t1, expect_chat=True, expect_reasoning=True)
    assert len(t1["content"].strip()) > 0

    req_t2 = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            {"role": "assistant", "content": t1["content"]},
            {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "enable_thinking": True,
        "stream": True,
    }
    t2 = http_post_sse(f"{base}/v1/chat/completions", req_t2)
    record_exchange(ev, "turn2_visible_hit", req_t2, t2)
    st_ht2, h_after_t2 = http_get_json(f"{base}/health")
    record_exchange(ev, "health_after_t2", {"method": "GET", "path": "/health"}, {"status": st_ht2, "body": h_after_t2})
    ev["health_after_t2"] = h_after_t2
    ev["turn2"] = {"usage": t2["usage"], "ttft_ms": round(t2["ttft_ms"], 2), "content": t2["content"]}
    assert_valid_sse_stream(t2, expect_chat=True, expect_reasoning=False)

    cached_t2 = t2["usage"]["prompt_tokens_details"]["cached_tokens"]
    vis_delta = h_after_t2["visible_cache_hits"] - h_before["visible_cache_hits"]
    slot_delta = h_after_t2["slot_affinity_hits"] - h_before["slot_affinity_hits"]
    ev["ttft_speedup"] = round(t1["ttft_ms"] / max(t2["ttft_ms"], 0.1), 2)
    ev["turn2_cached_tokens"] = cached_t2
    ev["visible_hit_delta"] = vis_delta
    ev["slot_hit_delta"] = slot_delta
    assert cached_t2 > t1["usage"]["prompt_tokens"], (
        f"Expected cached_t2 ({cached_t2}) > t1 prompt ({t1['usage']['prompt_tokens']})"
    )
    assert vis_delta >= 1 and slot_delta >= 1, f"Expected visible+slot hit, got vis={vis_delta}, slot={slot_delta}"

    # Negative test A (preserve_thinking=False stripping regression):
    # Keeps enable_thinking=True IDENTICAL so leading system turn matches, while passing
    # preserve_thinking=False + non-empty historical reasoning -> MUST NOT match \x01D0: visible key!
    req_t2_strip = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            {"role": "assistant", "reasoning_content": "Thought to strip on history.", "content": t1["content"]},
            {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "enable_thinking": True,
        "preserve_thinking": False,
        "stream": True,
    }
    t2_strip = http_post_sse(f"{base}/v1/chat/completions", req_t2_strip)
    record_exchange(ev, "turn2_preserve_thinking_false", req_t2_strip, t2_strip)
    st_hs, h_after_strip = http_get_json(f"{base}/health")
    record_exchange(ev, "health_after_strip", {"method": "GET", "path": "/health"}, {"status": st_hs, "body": h_after_strip})
    ev["health_after_strip"] = h_after_strip
    assert_valid_sse_stream(t2_strip, expect_chat=True, expect_reasoning=False)

    strip_vis_delta = h_after_strip["visible_cache_hits"] - h_after_t2["visible_cache_hits"]
    strip_cached = t2_strip["usage"]["prompt_tokens_details"]["cached_tokens"]
    ev["preserve_thinking_false_vis_delta"] = strip_vis_delta
    ev["preserve_thinking_false_cached"] = strip_cached
    assert strip_vis_delta == 0, f"preserve_thinking=False falsely matched visible key (delta={strip_vis_delta})"
    assert strip_cached <= t1["usage"]["prompt_tokens"], (
        f"preserve_thinking=False restored stripped assistant reasoning state (cached={strip_cached} > {t1['usage']['prompt_tokens']})"
    )

    # Negative test B: explicit historical reasoning with preserve_thinking=True & enable_thinking=True
    req_t2_exp = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with one short sentence confirming you read the spec."},
            {"role": "assistant", "reasoning_content": "Explicit custom reasoning override.", "content": t1["content"]},
            {"role": "user", "content": "Which module number has queue depth 26? Answer briefly."},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "enable_thinking": True,
        "preserve_thinking": True,
        "stream": True,
    }
    t2_exp = http_post_sse(f"{base}/v1/chat/completions", req_t2_exp)
    record_exchange(ev, "turn2_explicit_reasoning", req_t2_exp, t2_exp)
    st_he, h_after_exp = http_get_json(f"{base}/health")
    record_exchange(ev, "health_after_explicit", {"method": "GET", "path": "/health"}, {"status": st_he, "body": h_after_exp})
    ev["health_after_explicit"] = h_after_exp
    assert_valid_sse_stream(t2_exp, expect_chat=True, expect_reasoning=False)

    exp_vis_delta = h_after_exp["visible_cache_hits"] - h_after_strip["visible_cache_hits"]
    ev["explicit_reasoning_vis_delta"] = exp_vis_delta
    assert exp_vis_delta == 0, f"Explicit historical reasoning falsely matched visible key (delta={exp_vis_delta})"


def drive_sampling_completions(base: str, ev: dict) -> None:
    req_a = {
        "model": "Qwen4-35B-A3B",
        "prompt": "The fundamental theorem of calculus states that",
        "max_tokens": 24,
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.9,
        "min_p": 0.05,
        "seed": 9007199254740993,
        "stream": False,
    }
    s1, r1, _ = http_post_json(f"{base}/v1/completions", req_a)
    record_exchange(ev, "seeded_a_run1", req_a, {"status": s1, "body": r1})
    s2, r2, _ = http_post_json(f"{base}/v1/completions", req_a)
    record_exchange(ev, "seeded_a_run2", req_a, {"status": s2, "body": r2})
    assert s1 == 200 and s2 == 200, f"Expected 200 for seeded runs, got {s1}, {s2}"
    assert r1["choices"][0]["text"] == r2["choices"][0]["text"], "Deterministic seeded sampling diverged"

    req_b = dict(req_a, seed=9007199254740994)
    s3, r3, _ = http_post_json(f"{base}/v1/completions", req_b)
    record_exchange(ev, "seeded_b", req_b, {"status": s3, "body": r3})
    assert s3 == 200, f"Expected 200 for seeded_b, got {s3}: {r3}"

    req_toks = {
        "model": "Qwen4-35B-A3B",
        "prompt": [785, 3691, 2000],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    s4, r4, _ = http_post_json(f"{base}/v1/completions", req_toks)
    record_exchange(ev, "token_array", req_toks, {"status": s4, "body": r4})
    assert s4 == 200 and r4["usage"]["prompt_tokens"] == 3, f"Token array failed: {s4} {r4}"

    req_echo = {
        "model": "Qwen4-35B-A3B",
        "prompt": "Hello ",
        "max_tokens": 8,
        "temperature": 0.0,
        "echo": True,
        "stream": True,
    }
    r_echo = http_post_sse(f"{base}/v1/completions", req_echo)
    record_exchange(ev, "stream_echo", req_echo, r_echo)
    assert_valid_sse_stream(r_echo, expect_chat=False, expect_reasoning=False)
    assert r_echo["text"].startswith("Hello "), f"Echo did not start with 'Hello ': {r_echo['text']!r}"


def _probe_midstream_disconnect(base: str, req_obj: dict, timeout: float = 15.0) -> dict:
    """Connect over raw TCP, verify HTTP 200 text/event-stream AND read until at least
    2 SSE frames (role + >=1 generated token delta) arrive proving scheduler admission,
    sample /health while still connected, then abruptly close socket mid-stream."""
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    body = json.dumps(req_obj).encode("utf-8")
    wire = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode("utf-8") + body

    raw_buf = bytearray()
    header_done = False
    headers_text = ""
    status_code = 0
    sse_frames: list[str] = []
    trailing_fragment = ""
    saw_eof_before_close = False
    drain_socket_error: str | None = None
    health_during: dict | None = None
    deadline = time.monotonic() + timeout

    def _extract_frames() -> tuple[list[str], str]:
        sep = raw_buf.find(b"\r\n\r\n")
        if sep == -1:
            return [], ""
        body_str = raw_buf[sep + 4:].decode("utf-8", errors="replace").replace("\r\n", "\n")
        blocks = body_str.split("\n\n")
        complete = [b.strip() for b in blocks[:-1] if b.strip()]
        return complete, blocks[-1].strip()

    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(2.0)
        sock.sendall(wire)
        while time.monotonic() < deadline:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                continue
            if not chunk:
                saw_eof_before_close = True
                break
            raw_buf.extend(chunk)
            if not header_done:
                sep = raw_buf.find(b"\r\n\r\n")
                if sep != -1:
                    header_done = True
                    headers_text = raw_buf[:sep].decode("utf-8", errors="replace")
                    first_line = headers_text.split("\r\n", 1)[0]
                    parts = first_line.split(" ")
                    status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
                    if status_code != 200:
                        try:
                            sock.settimeout(0.5)
                            extra = sock.recv(4096)
                            if extra:
                                raw_buf.extend(extra)
                        except OSError:
                            pass
                        break
            if header_done:
                sse_frames, trailing_fragment = _extract_frames()
                if len(sse_frames) >= 2:
                    # Stream is admitted and actively emitting tokens -> sample /health before disconnect!
                    try:
                        _, health_during = http_get_json(f"{base}/health", timeout=3.0)
                    except Exception:
                        health_during = None
                    # Drain any bytes/EOF/reset that arrived on the SSE socket while /health was in flight
                    # so a server that finished naturally or reset the socket CANNOT pass as cancellation!
                    sock.setblocking(False)
                    while True:
                        try:
                            extra = sock.recv(4096)
                        except BlockingIOError:
                            break
                        except OSError as exc:
                            drain_socket_error = str(exc)
                            break
                        if not extra:
                            saw_eof_before_close = True
                            break
                        raw_buf.extend(extra)
                    sse_frames, trailing_fragment = _extract_frames()
                    break
        # Exiting `with` abruptly closes the TCP socket mid-stream!

    return {
        "status_code": status_code,
        "headers": headers_text,
        "received_bytes_len": len(raw_buf),
        "received_preview": raw_buf[:2048].decode("utf-8", errors="replace"),
        "received_sse_frames": sse_frames,
        "trailing_fragment": trailing_fragment,
        "saw_eof_before_close": saw_eof_before_close,
        "drain_socket_error": drain_socket_error,
        "health_during_stream": health_during,
    }


def drive_concurrency_batching(base: str, ev: dict) -> None:
    prompts = [
        "Explain how CUDA warp shuffles work in 3 bullet points.",
        "Write a short C++17 ring buffer class.",
        "Compare paged attention and linear recurrent attention.",
        "Summarize the history of the Apollo 11 mission concisely.",
    ]
    reqs = [
        {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 96,
            "temperature": 0.0,
            "enable_thinking": False,
            "stream": True,
        }
        for p in prompts
    ]

    stop_poll = threading.Event()
    health_samples: list[dict] = []
    t0 = time.monotonic()

    def poll_health():
        while not stop_poll.is_set():
            try:
                st, h = http_get_json(f"{base}/health", timeout=2.0)
                if st == 200 and isinstance(h, dict):
                    health_samples.append({
                        "t_rel_s": round(time.monotonic() - t0, 3),
                        "active_slots": h.get("active_slots", 0),
                        "waiting_requests": h.get("waiting_requests", 0),
                    })
            except Exception:
                pass
            stop_poll.wait(0.025)

    poller = threading.Thread(target=poll_health, daemon=True)
    poller.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(http_post_sse, f"{base}/v1/chat/completions", r) for r in reqs]
            results = [f.result() for f in futs]
    finally:
        stop_poll.set()
        poller.join(timeout=2.0)
    elapsed = time.monotonic() - t0

    for i, (req_i, res_i) in enumerate(zip(reqs, results)):
        record_exchange(ev, f"c4_client_{i}", req_i, res_i)

    # Compute real server-side overlap and client-side interval overlap
    max_active = max((s["active_slots"] for s in health_samples), default=0)
    events = []
    for r in results:
        events.append((r["start_t"], +1))
        events.append((r["end_t"], -1))
    events.sort(key=lambda x: (x[0], x[1]))
    cur_ov = 0
    max_client_overlap = 0
    for _, d in events:
        cur_ov += d
        if cur_ov > max_client_overlap:
            max_client_overlap = cur_ov

    total_comp = sum((r["usage"]["completion_tokens"] if r["usage"] else 0) for r in results)
    ev["c4_summary"] = {
        "total_completion_tokens": total_comp,
        "elapsed_s": round(elapsed, 3),
        "agg_tok_s": round(total_comp / max(elapsed, 1e-6), 2),
        "max_observed_active_slots": max_active,
        "max_client_overlap": max_client_overlap,
        "health_poll_count": len(health_samples),
        "health_samples_peak": [s for s in health_samples if s["active_slots"] >= 2][:10],
    }

    assert max_active >= 2, (
        f"Did not observe server-side continuous-batching overlap (max_observed_active_slots={max_active}, "
        f"samples={len(health_samples)})"
    )
    assert max_client_overlap >= 2, f"Expected concurrent client overlap >= 2, got {max_client_overlap}"
    for i, r in enumerate(results):
        assert_valid_sse_stream(r, expect_chat=True, expect_reasoning=False)
        assert r["usage"] and r["usage"]["completion_tokens"] > 0, f"c4 client {i} had 0 completion_tokens"
        assert len(r["content"].strip()) > 0, f"c4 client {i} returned empty content"

    # Intentional mid-stream client disconnect cancellation check:
    # MUST observe HTTP 200 text/event-stream + >=2 SSE frames (including real token delta),
    # NO finish_reason and NO [DONE] before close, AND /health active_slots >= 1 immediately
    # before closing socket (proving real mid-stream cancellation, not natural completion!).
    disc_req = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Write a detailed 800-word essay on compiler optimization passes."}],
        "max_tokens": 512,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": True,
    }
    disc_res = _probe_midstream_disconnect(base, disc_req)
    record_exchange(ev, "midstream_disconnect_probe", disc_req, disc_res)
    ev["disconnect_probe"] = disc_res

    assert disc_res["status_code"] == 200, f"Disconnect probe was not admitted (status={disc_res['status_code']}): {disc_res['received_preview']!r}"
    assert "text/event-stream" in disc_res["headers"].lower(), f"Disconnect probe missing SSE content-type: {disc_res['headers']!r}"
    assert not disc_res.get("saw_eof_before_close"), (
        f"Disconnect probe saw server EOF before socket close (natural completion, not cancellation): {disc_res!r}"
    )
    assert disc_res.get("drain_socket_error") is None, (
        f"Disconnect probe saw peer socket error before client close (reset, not cancellation): {disc_res!r}"
    )
    all_seen_frames = list(disc_res["received_sse_frames"])
    if disc_res.get("trailing_fragment"):
        all_seen_frames.append(disc_res["trailing_fragment"])
    assert len(disc_res["received_sse_frames"]) >= 2, (
        f"Disconnect probe did not receive >=2 SSE frames before disconnect: {all_seen_frames!r}"
    )
    assert not any("[DONE]" in f for f in all_seen_frames), (
        f"Disconnect probe received [DONE] before mid-stream close: {all_seen_frames!r}"
    )
    # Confirm at least one received frame carries an actual generated token delta AND no frame had finish_reason
    has_token_delta = False
    saw_finish_before_close = False
    for frame in all_seen_frames:
        if frame.startswith("data: ") and frame != "data: [DONE]":
            try:
                obj = json.loads(frame[6:])
            except Exception:
                if "finish_reason" in frame:
                    saw_finish_before_close = True
                continue
            for ch in (obj.get("choices") or []):
                if isinstance(ch, dict):
                    if ch.get("finish_reason") is not None:
                        saw_finish_before_close = True
                    delta = ch.get("delta") or {}
                    if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content")):
                        has_token_delta = True
    assert not saw_finish_before_close, (
        f"Disconnect probe already finished (finish_reason present) before socket close: {all_seen_frames!r}"
    )
    assert has_token_delta, f"Disconnect probe received no token delta before close: {all_seen_frames!r}"
    h_during = disc_res.get("health_during_stream")
    assert isinstance(h_during, dict) and h_during.get("active_slots", 0) >= 1, (
        f"Expected active_slots >= 1 immediately before socket close (proving active decode to cancel), got {h_during}"
    )

    drained = False
    h_after = {}
    for _ in range(40):
        st_h, h_after = http_get_json(f"{base}/health")
        if st_h == 200 and h_after.get("active_slots", 1) == 0 and h_after.get("waiting_requests", 1) == 0:
            drained = True
            break
        time.sleep(0.1)
    record_exchange(ev, "health_after_disconnect", {"method": "GET", "path": "/health"}, h_after)
    ev["disconnect_health_after"] = h_after
    assert drained, f"Server did not cancel disconnected client slot cleanly: {h_after}"

    # Follow-up request proves slots & KV pages were cleanly reclaimed and server remains healthy
    followup_req = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "What is 6 * 7? Reply with just the number."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": False,
    }
    fu_code, fu_resp, _ = http_post_json(f"{base}/v1/chat/completions", followup_req)
    record_exchange(ev, "post_disconnect_followup", followup_req, {"status": fu_code, "body": fu_resp})
    ev["post_disconnect_followup"] = {"status": fu_code, "response": fu_resp}
    assert fu_code == 200, f"Follow-up request after disconnect failed with {fu_code}: {fu_resp}"
    fu_content = fu_resp["choices"][0]["message"]["content"]
    assert "42" in fu_content, f"Expected '42' in post-disconnect follow-up, got {fu_content!r}"


def drive_protocol_hardening(base: str, ev: dict) -> None:
    checks = {}
    ev["checks"] = checks

    # 1. Valid chunked Transfer-Encoding POST /v1/completions -> 200
    payload = json.dumps({
        "model": "Qwen4-35B-A3B",
        "prompt": "2 + 2 =",
        "max_tokens": 4,
        "temperature": 0.0,
    }).encode("utf-8")
    p1, p2 = payload[:16], payload[16:]
    chunked_wire = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
        + f"{len(p1):x}\r\n".encode("ascii") + p1 + b"\r\n"
        + f"{len(p2):x}\r\n".encode("ascii") + p2 + b"\r\n"
        + b"0\r\n\r\n"
    )
    c_chunked, r_chunked = raw_tcp_exchange(base, chunked_wire)
    record_exchange(ev, "valid_chunked", chunked_wire.decode("utf-8"), {"status": c_chunked, "raw_response": r_chunked})
    checks["valid_chunked"] = {"status": c_chunked, "response_head": r_chunked[:200]}
    assert c_chunked == 200, f"Expected 200 for valid chunked request, got {c_chunked}: {r_chunked[:200]}"

    # 2. Conflicting Content-Length + Transfer-Encoding -> 400
    bad_framing = (
        b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
        b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    )
    c_conflict, r_conflict = raw_tcp_exchange(base, bad_framing)
    record_exchange(ev, "conflicting_cl_te", bad_framing.decode("utf-8"), {"status": c_conflict, "raw_response": r_conflict})
    checks["conflicting_cl_te"] = {"status": c_conflict, "response_head": r_conflict[:200]}
    assert c_conflict == 400, f"Expected 400 for conflicting CL+TE, got {c_conflict}"

    # 3..17: JSON / schema / invalid tool fields / float32+float64 rounding & underflow / nested kwargs conflict rejections -> 400
    bad_cases = [
        ("legacy_functions_rejected", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "functions": [{"name": "f"}],
        }),
        ("unknown_tool_choice_rejected", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "a"}}],
            "tool_choice": {"type": "function", "function": {"name": "nonexistent"}},
        }),
        ("invalid_tool_args_json_rejected", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{not valid json"}}
                ]},
            ],
        }),
        ("tool_calls_on_user_rejected", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hi", "tool_calls": [{"id": "c1", "function": {"name": "a"}}]}],
        }),
        ("lone_surrogate_rejected", "/v1/completions", b'{"prompt":"bad \\uD800"}'),
        ("oob_token_id_rejected", "/v1/completions", {"prompt": [9999999]}),
        ("bad_seed_rejected", "/v1/completions", {"prompt": "hi", "seed": 1.5}),
        ("top_p_zero_rejected", "/v1/completions", {"prompt": "hi", "top_p": 0.0}),
        ("top_p_round_to_1_f32_rejected", "/v1/completions", {"prompt": "hi", "top_p": 0.999999999}),
        ("top_p_round_to_1_f64_rejected", "/v1/completions", b'{"prompt":"hi","top_p":0.99999999999999999}'),
        ("top_p_gt_1_f64_rejected", "/v1/completions", b'{"prompt":"hi","top_p":1.00000000000000001}'),
        ("min_p_round_to_0_f32_rejected", "/v1/completions", {"prompt": "hi", "min_p": 1e-46}),
        ("min_p_underflow_f64_rejected", "/v1/completions", b'{"prompt":"hi","min_p":1e-400}'),
        ("temp_underflow_f64_rejected", "/v1/completions", b'{"prompt":"hi","temperature":1e-400}'),
        ("temp_neg_underflow_f64_rejected", "/v1/completions", b'{"prompt":"hi","temperature":-1e-400}'),
        ("nested_effort_conflict_rejected", "/v1/chat/completions", {
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "hi"}],
            "enable_thinking": False,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        }),
    ]
    for name, path, body in bad_cases:
        req_rec = body.decode("utf-8", errors="replace") if isinstance(body, (bytes, bytearray)) else body
        code, resp_obj, _ = http_post_json(f"{base}{path}", body)
        record_exchange(ev, name, {"path": path, "body": req_rec}, {"status": code, "body": resp_obj})
        checks[name] = {"status": code, "response": resp_obj}
        assert code == 400, f"Expected 400 for {name}, got {code}: {resp_obj}"

    # 16. Unknown route -> 404, OPTIONS -> 204
    c_404, r_404 = raw_tcp_exchange(base, b"GET /v1/unknown HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    record_exchange(ev, "unknown_route_404", "GET /v1/unknown", {"status": c_404, "raw_response": r_404})
    c_opt, r_opt = raw_tcp_exchange(base, b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    record_exchange(ev, "options_204", "OPTIONS /v1/chat/completions", {"status": c_opt, "raw_response": r_opt})
    checks["unknown_route_404"] = {"status": c_404}
    checks["options_204"] = {"status": c_opt}
    assert c_404 == 404 and c_opt == 204


def drive_tool_calling(base: str, ev: dict) -> None:
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Look up current temperature and condition for a city.",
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

    # 1. Streaming partial JSON tool-call deltas
    req_stream = {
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
    }
    r1 = http_post_sse(f"{base}/v1/chat/completions", req_stream)
    record_exchange(ev, "stream_tool_call", req_stream, r1)
    assert_valid_sse_stream(r1, expect_chat=True, expect_reasoning=False)
    assert r1["finish_reason"] == "tool_calls", f"Expected finish_reason='tool_calls', got {r1['finish_reason']!r}"
    assert len(r1["tool_calls"]) >= 1, f"Expected >=1 streamed tool call, got {r1['tool_calls']}"
    assert r1["tool_arg_chunks"] >= 2, f"Expected incremental partial JSON deltas (>=2 chunks), got {r1['tool_arg_chunks']}"
    tc0 = r1["tool_calls"][0]
    assert tc0["id"] and tc0["function"]["name"] == "lookup_weather", f"Unexpected streamed tool call: {tc0}"
    tc0_args = json.loads(tc0["function"]["arguments"])
    assert "san francisco" in str(tc0_args.get("city", "")).lower(), f"Unexpected tool args: {tc0_args}"

    # 2. Multi-turn tool result continuation -> verifies visible-key slot-affinity cache hit + grounded answer!
    _, h_before_t2 = http_get_json(f"{base}/health")
    req_t2 = {
        "model": "Qwen4-35B-A3B",
        "messages": [
            {"role": "user", "content": "Call lookup_weather for city 'San Francisco' in celsius units."},
            {"role": "assistant", "content": r1["content"] or None, "tool_calls": [tc0]},
            {"role": "tool", "tool_call_id": tc0["id"], "content": '{"temp_c": 19, "condition": "sunny"}'},
        ],
        "tools": tools_spec,
        "tool_choice": "auto",
        "max_tokens": 128,
        "temperature": 0.0,
        "enable_thinking": True,
        "stream": True,
    }
    r2 = http_post_sse(f"{base}/v1/chat/completions", req_t2)
    record_exchange(ev, "tool_result_continuation", req_t2, r2)
    _, h_after_t2 = http_get_json(f"{base}/health")
    record_exchange(ev, "health_after_tool_t2", {"method": "GET", "path": "/health"}, h_after_t2)
    assert_valid_sse_stream(r2, expect_chat=True, expect_reasoning=False)
    assert r2["finish_reason"] == "stop"
    assert "19" in r2["content"], f"Expected '19' in grounded tool response: {r2['content']!r}"
    vis_delta = h_after_t2["visible_cache_hits"] - h_before_t2["visible_cache_hits"]
    slot_delta = h_after_t2["slot_affinity_hits"] - h_before_t2["slot_affinity_hits"]
    cached_t2 = (r2["usage"] or {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if h_after_t2.get("chat_template_mode") == "jinja":
        assert cached_t2 >= 150, (
            f"Expected turn-boundary prefix cache hit in Jinja mode: cached={cached_t2}"
        )
    else:
        assert slot_delta >= 1 and cached_t2 > (r1["usage"] or {}).get("prompt_tokens", 0), (
            f"Expected live slot affinity hit reusing Turn 1 prompt+tool_call: slot_delta={slot_delta}, cached={cached_t2}, r1_prompt={(r1['usage'] or {}).get('prompt_tokens')}"
        )
        if r1["reasoning"].strip():
            assert vis_delta >= 1, f"Expected visible-key hit after non-empty Turn 1 reasoning: vis_delta={vis_delta}"

    # 3. Non-streaming tool call + tool_choice="none" suppression
    req_nonstream = dict(req_stream, stream=False)
    st_ns, resp_ns, _ = http_post_json(f"{base}/v1/chat/completions", req_nonstream)
    record_exchange(ev, "nonstream_tool_call", req_nonstream, {"status": st_ns, "body": resp_ns})
    assert st_ns == 200 and resp_ns["choices"][0]["finish_reason"] == "tool_calls"
    ns_tcs = resp_ns["choices"][0]["message"].get("tool_calls") or []
    assert len(ns_tcs) >= 1 and ns_tcs[0]["function"]["name"] == "lookup_weather"
    assert json.loads(ns_tcs[0]["function"]["arguments"]).get("city")

    req_none = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Say hello in 3 words without calling tools."}],
        "tools": tools_spec,
        "tool_choice": "none",
        "max_tokens": 32,
        "temperature": 0.0,
        "enable_thinking": False,
        "stream": False,
    }
    st_no, resp_no, _ = http_post_json(f"{base}/v1/chat/completions", req_none)
    record_exchange(ev, "tool_choice_none", req_none, {"status": st_no, "body": resp_no})
    assert st_no == 200 and resp_no["choices"][0]["finish_reason"] == "stop"
    assert not resp_no["choices"][0]["message"].get("tool_calls")

    ev["summary"] = {
        "streamed_call": tc0,
        "streamed_arg_chunks": r1["tool_arg_chunks"],
        "turn2_cached_tokens": cached_t2,
        "turn2_visible_hit_delta": vis_delta,
        "turn2_answer": r2["content"],
    }


def discover_model_id(base: str, override: str = "") -> str:
    """Discover the served model ID from GET /v1/models (respecting explicit override)."""
    if override:
        return override
    code, body = http_get_json(f"{base.rstrip('/')}/v1/models", timeout=10.0)
    if code == 200 and isinstance(body, dict):
        data = body.get("data") or []
        if isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
    return "Qwen4-35B-A3B"


def _find_opencode_bin() -> str | None:
    p = shutil.which("opencode")
    if p:
        return p
    cand = os.path.expanduser("~/.opencode/bin/opencode")
    return cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None


def _run_opencode_turn(oc_bin: str, workdir: str, prompt: str, session_id: str | None = None,
                       agent: str = "chat", timeout: float = 90.0,
                       model_id: str = "Qwen4-35B-A3B") -> dict:
    cmd = [
        oc_bin, "run", "--standalone", "--archived", "--format", "json",
        "--agent", agent, "--model", f"sparkles/{model_id}",
    ]
    if session_id:
        cmd.extend(["--session", session_id])
    cmd.append(prompt)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    elapsed = time.monotonic() - t0
    out_str = p.stdout.decode("utf-8", errors="replace")
    err_str = p.stderr.decode("utf-8", errors="replace")

    sid = session_id
    texts = []
    tool_uses = []
    tokens = None
    reason = None
    errors = []
    raw_events = []
    for line in out_str.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        raw_events.append(obj)
        if not sid and "sessionID" in obj:
            sid = obj["sessionID"]
        if obj.get("type") == "text":
            texts.append(obj.get("part", {}).get("text", ""))
        elif obj.get("type") == "tool_use":
            part = obj.get("part", {})
            tool_uses.append({"tool": part.get("tool"), "state": part.get("state")})
        elif obj.get("type") == "step_finish":
            part = obj.get("part", {})
            reason = part.get("reason")
            tokens = part.get("tokens")
        elif obj.get("type") == "error":
            errors.append(obj.get("error"))
    return {
        "cmd": cmd,
        "prompt": prompt,
        "agent": agent,
        "returncode": p.returncode,
        "stderr_tail": err_str[-400:],
        "session_id": sid,
        "text": "".join(texts).strip(),
        "tool_uses": tool_uses,
        "reason": reason,
        "tokens": tokens,
        "errors": errors,
        "elapsed_s": round(elapsed, 3),
        "raw_events": raw_events,
    }


def drive_opencode_sessions(base: str, ev: dict, model: str = "") -> None:
    oc_bin = _find_opencode_bin()
    if not oc_bin:
        raise RuntimeError("opencode binary not found in PATH or ~/.opencode/bin/opencode")

    model_id = discover_model_id(base, override=model)
    ev["model_id"] = model_id

    oc_dir = tempfile.mkdtemp(prefix="sparkles-opencode-")
    try:
        secret_tok = "SPARKLES_AGENT_TOOL_7913"
        with open(os.path.join(oc_dir, "secret_code.txt"), "w", encoding="utf-8") as sf:
            sf.write(f"Verification token: {secret_tok}\n")

        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"sparkles/{model_id}",
            "agent": {
                "chat": {
                    "mode": "primary",
                    "description": "Chat-only agent without tool calls",
                    "tools": {"*": False},
                },
                "reader": {
                    "mode": "primary",
                    "description": "Agent with read tool enabled for tool-calling E2E",
                    "tools": {"*": False, "read": True},
                },
            },
            "provider": {
                "sparkles": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Sparkles Local",
                    "options": {"baseURL": f"{base}/v1", "apiKey": "local-sparkles"},
                    "models": {
                        model_id: {
                            "name": model_id,
                            "tool_call": True,
                            "reasoning": True,
                            "limit": {"context": 8192, "output": 1024},
                        }
                    },
                }
            },
        }
        with open(os.path.join(oc_dir, "opencode.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        _, h_before = http_get_json(f"{base}/health")
        ev["health_before"] = h_before

        # 1. Real agentic tool-calling OpenCode session (invokes `read` tool via streaming partial JSON deltas!)
        ag = _run_opencode_turn(
            oc_bin, oc_dir,
            "Use the read tool to read the file secret_code.txt in the current directory and reply with the exact verification token.",
            agent="reader",
            model_id=model_id,
        )
        record_exchange(ev, "opencode_agentic_tool_call", ag["prompt"], ag)
        ev["agentic_tool_session"] = ag
        assert ag["returncode"] == 0 and not ag["errors"], f"opencode agentic tool session failed: {ag}"
        assert len(ag["tool_uses"]) >= 1, f"Expected OpenCode to invoke at least 1 real tool: {ag}"
        assert secret_tok in ag["text"], f"Expected {secret_tok!r} in OpenCode tool-grounded answer: {ag['text']!r}"

        # 2. Multi-turn chat continuation with prefix cache hit
        t1 = _run_opencode_turn(
            oc_bin, oc_dir, "What is 19 * 21? Reply with just the final number.",
            model_id=model_id,
        )
        record_exchange(ev, "opencode_turn1", t1["prompt"], t1)
        ev["turn1"] = t1
        assert t1["returncode"] == 0 and not t1["errors"], f"opencode Turn 1 failed: {t1}"
        assert t1["session_id"] and "399" in t1["text"], f"Expected '399' in Turn 1: {t1}"

        t2 = _run_opencode_turn(
            oc_bin, oc_dir,
            "Now add 1 to your previous answer and reply with just the number.",
            session_id=t1["session_id"],
            model_id=model_id,
        )
        record_exchange(ev, "opencode_turn2", t2["prompt"], t2)
        ev["turn2"] = t2
        assert t2["returncode"] == 0 and not t2["errors"], f"opencode Turn 2 failed: {t2}"
        assert "400" in t2["text"], f"Expected '400' in Turn 2: {t2}"
        cache_read_t2 = (t2["tokens"] or {}).get("cache", {}).get("read", 0)
        ev["turn2_cache_read"] = cache_read_t2
        assert cache_read_t2 >= 300, f"Expected OpenCode Turn 2 cache.read >= 300, got {t2['tokens']}"

        # 3. 3 parallel concurrent OpenCode sessions sharing system prompt prefix
        conc_specs = [
            ("What is 11 * 12? Reply with just the final number.", "132"),
            ("What is 13 * 14? Reply with just the final number.", "182"),
            ("What is 15 * 16? Reply with just the final number.", "240"),
        ]
        t_c0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(_run_opencode_turn, oc_bin, oc_dir, p, model_id=model_id)
                for p, _ in conc_specs
            ]
            conc_res = [f.result() for f in futs]
        conc_elapsed = time.monotonic() - t_c0
        ev["concurrent_3_elapsed_s"] = round(conc_elapsed, 3)
        ev["concurrent_results"] = conc_res
        for i, ((prompt, expect), res) in enumerate(zip(conc_specs, conc_res)):
            record_exchange(ev, f"opencode_concurrent_{i}", prompt, res)
            assert res["returncode"] == 0 and not res["errors"], f"Concurrent OpenCode {i} failed: {res}"
            assert expect in res["text"], f"Concurrent OpenCode mismatch for {prompt!r}: got {res['text']!r}"

        _, h_after = http_get_json(f"{base}/health")
        ev["health_after"] = h_after
        ev["prefix_cache_hits_delta"] = h_after["prefix_cache_hits"] - h_before["prefix_cache_hits"]
        assert h_after["active_slots"] == 0, f"Expected active_slots==0 after OpenCode runs: {h_after}"
        assert h_after["prefix_cache_hits"] > h_before["prefix_cache_hits"]
    finally:
        shutil.rmtree(oc_dir, ignore_errors=True)


DRIVERS = {
    "chat-sse": drive_chat_sse,
    "prefix-cache": drive_prefix_cache,
    "tool-calling": drive_tool_calling,
    "sampling-completions": drive_sampling_completions,
    "concurrency-batching": drive_concurrency_batching,
    "protocol-hardening": drive_protocol_hardening,
    "opencode-sessions": drive_opencode_sessions,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--feature", required=True, choices=list(DRIVERS.keys()) + ["opencode-stress", "all"])
    ap.add_argument("--evidence-dir", required=True)
    # Optional flags for `--feature opencode-stress`
    ap.add_argument("--tiers", default="burst,128k,256k,1m", help="opencode-stress tiers (burst,128k,256k,1m)")
    ap.add_argument("--quick", action="store_true", help="opencode-stress quick smoke shortcut (burst c4)")
    ap.add_argument("--max-batch", type=int, default=0, help="opencode-stress burst concurrency")
    ap.add_argument("--c128k", type=int, default=0, help="opencode-stress 128k concurrency")
    ap.add_argument("--c256k", type=int, default=0, help="opencode-stress 256k concurrency")
    ap.add_argument("--c1m", type=int, default=0, help="opencode-stress 1m concurrency")
    ap.add_argument("--cancel-count", type=int, default=-1, help="opencode-stress burst cancel probes")
    ap.add_argument("--seed", type=int, default=42, help="opencode-stress deterministic seed")
    ap.add_argument("--model", default="", help="Model ID override (auto-discovered from GET /v1/models if omitted)")
    ap.add_argument("--baseline-url", default="", help="opencode-stress baseline server URL for live trace-diff")
    ap.add_argument("--save-baseline", default="", help="opencode-stress path to save reusable baseline bundle")
    ap.add_argument("--compare-baseline", default="", help="opencode-stress path to saved baseline bundle")
    ap.add_argument("--state-dir", default="", help="Optional launch.sh state dir for RSS/FD leak tracking")
    ap.add_argument("--timeout-s", type=float, default=180.0, help="opencode-stress base per-turn timeout")
    ap.add_argument("--rex", action="store_true", help="Orchestrate live progress & spotlight OpenCode TUI inside Rex")
    ap.add_argument("--rex-session", default="sparkles", help="Rex session name (default: sparkles)")
    ap.add_argument("--watch-tui", dest="watch_tui", action="store_true", default=None, help="Attach live native OpenCode TUI for wave spotlight session (default ON with --rex)")
    ap.add_argument("--no-watch-tui", dest="watch_tui", action="store_false", help="Disable live OpenCode TUI split even when --rex is set")
    ap.add_argument(
        "--tui-mode",
        default="grid",
        choices=["grid", "full", "compact", "mini"],
        help="Live Rex TUI mode (grid, full, compact, or mini)",
    )
    ap.add_argument("--keep-open-on-fail", dest="keep_open_on_fail", action="store_true", default=True, help="Keep Rex panes open on failure")
    ap.add_argument("--no-keep-open-on-fail", dest="keep_open_on_fail", action="store_false", help="Close Rex panes even on failure")
    args = ap.parse_args()

    os.makedirs(args.evidence_dir, exist_ok=True)
    base = args.url.rstrip("/")
    targets = list(DRIVERS.keys()) if args.feature == "all" else [args.feature]

    summary = {"url": base, "features": {}, "all_passed": True}
    for name in targets:
        print(f"[drive] Running feature '{name}'...")
        out_path = os.path.join(args.evidence_dir, f"{name}.json")
        ev: dict = {"feature": name, "passed": False, "exchanges": []}
        try:
            if name == "opencode-stress":
                script_dir = os.path.dirname(os.path.abspath(__file__))
                if script_dir not in sys.path:
                    sys.path.insert(0, script_dir)
                import opencode_stress

                tiers = ["burst"] if args.quick else opencode_stress.parse_tiers_arg(args.tiers)
                max_batch = args.max_batch if args.max_batch > 0 else (4 if args.quick else 0)
                cancel_count = args.cancel_count if args.cancel_count >= 0 else (1 if args.quick else -1)
                use_rex = bool(args.rex or (args.watch_tui is True))
                opencode_stress.drive_opencode_stress_feature(
                    base_url=base,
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
            elif name == "opencode-sessions":
                drive_opencode_sessions(base, ev, model=args.model)
            else:
                DRIVERS[name](base, ev)
            ev["passed"] = True
        except Exception as exc:
            ev["passed"] = False
            ev["error"] = str(exc)
            ev["traceback"] = traceback.format_exc()
            summary["all_passed"] = False
            print(f"[drive] FAIL '{name}': {exc} -> {out_path}", file=sys.stderr)
        else:
            print(f"[drive] PASS '{name}' -> {out_path}")

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2)
        summary["features"][name] = ev

    sum_path = os.path.join(args.evidence_dir, "summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[drive] Summary written to {sum_path} (all_passed={summary['all_passed']})")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
