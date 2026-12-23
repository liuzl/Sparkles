#!/usr/bin/env python3
"""
Sparkles Composable Native Rex Live Telemetry & Visualization Framework.

Zero-dependency (Python stdlib only) declarative layout DSL, atomic 1-RPC Rex
window lifecycle manager, GB10 hardware telemetry poller, resize-safe
synchronized widget renderers, JSONL event emitter, deterministic replay, and
CLI gate runner.

Quick usage:
    from tools.rex_board import RexBoardContext, BoardEmitter, V, H, Grid, Pane

    with RexBoardContext("my-job", preset="eval", enabled=args.rex) as board:
        board.emit_header(title="Quality Eval", state="RUNNING", done=0, total=4)
        board.emit_row("humaneval", "HumanEval", done=164, total=164,
                       metrics={"acc": "89.6%", "delta": "+0.6%"}, badge="PASS")
        board.emit_stream("Finished HumanEval in 42.1s\\n", kind="ok")
        board.finish(ok=True, summary="All 4 benchmarks passed")

CLI usage:
    python3 tools/rex_board.py run-gate --name "Qual" \\
        --step "Compile:python3 -m py_compile tools/rex_board.py" \\
        --step "Tests:python3 -m unittest tools/test_rex_board.py" [--rex]

    python3 tools/rex_board.py replay <board.jsonl> [--speed 1.0] [--headless]
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable


DEFAULT_SESSION = "sparkles"
PROTECTED_WINDOWS = frozenset({"overview"})
DEFAULT_GPU_LOCK_PATH = "/tmp/qwen4_gpu.lock"

VALID_WIDGETS = frozenset({
    "telemetry_bar",
    "scoreboard",
    "bar_chart",
    "stream_pane",
    "checklist",
    "command",
})

VALID_PRESETS = frozenset({"eval", "autoresearch", "calibration", "gate"})

OSC7577_ENV_TOKEN = "OSC7577_TOKEN"
OSC7577_MAX_TOTAL_LEN = 2048
OSC7577_MAX_ARGV = 64


# ============================================================================
# OSC 7577 Program Resume Protocol (Rev 0.6)
# ============================================================================

def _osc7577_valid_text(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if cp <= 0x1F or cp == 0x7F or 0x80 <= cp <= 0x9F:
            return False
    return True


def _osc7577_valid_argv0(argv0: str) -> bool:
    if not argv0 or not _osc7577_valid_text(argv0):
        return False
    if argv0.startswith("/"):
        return True
    if argv0.startswith("-") or "/" in argv0:
        return False
    return True


def _osc7577_mac(body: str, token: str) -> str:
    return hashlib.sha256(f"{body}:{token}".encode("utf-8")).hexdigest()


def osc7577_format_report(
    argv: list[str],
    *,
    pid: int | None = None,
    timestamp: int | None = None,
    cwd: str | None = None,
    token: str | None = None,
) -> str | None:
    """Format an OSC 7577 report sequence, or return None if invalid/over-limit."""
    tok = os.environ.get(OSC7577_ENV_TOKEN, "") if token is None else token
    if not tok:
        return None
    eff_pid = os.getpid() if pid is None else pid
    eff_ts = int(time.time()) if timestamp is None else int(timestamp)
    if eff_pid <= 0 or eff_ts <= 0 or not argv or len(argv) > OSC7577_MAX_ARGV:
        return None
    if not _osc7577_valid_argv0(argv[0]):
        return None
    for a in argv[1:]:
        if not _osc7577_valid_text(a):
            return None
    encoded_args = [base64.b64encode(a.encode("utf-8")).decode("ascii") for a in argv]
    parts = [f"pid={eff_pid}", f"time={eff_ts}", f"argv={','.join(encoded_args)}"]
    if cwd is not None:
        if not cwd.startswith("/") or not _osc7577_valid_text(cwd):
            return None
        parts.append(f"cwd={base64.b64encode(cwd.encode('utf-8')).decode('ascii')}")
    body = ":".join(parts)
    mac = _osc7577_mac(body, tok)
    seq = f"\x1b]7577;{body}:mac={mac}\x1b\\"
    if len(seq.encode("utf-8")) > OSC7577_MAX_TOTAL_LEN:
        return None
    return seq


def osc7577_format_clear(
    *,
    pid: int | None = None,
    timestamp: int | None = None,
    token: str | None = None,
) -> str | None:
    """Format an OSC 7577 clear=1 sequence, or return None if token absent."""
    tok = os.environ.get(OSC7577_ENV_TOKEN, "") if token is None else token
    if not tok:
        return None
    eff_pid = os.getpid() if pid is None else pid
    eff_ts = int(time.time()) if timestamp is None else int(timestamp)
    if eff_pid <= 0 or eff_ts <= 0:
        return None
    body = f"pid={eff_pid}:time={eff_ts}:clear=1"
    mac = _osc7577_mac(body, tok)
    seq = f"\x1b]7577;{body}:mac={mac}\x1b\\"
    if len(seq.encode("utf-8")) > OSC7577_MAX_TOTAL_LEN:
        return None
    return seq


class Osc7577Reporter:
    """TTY + OSC7577_TOKEN gated emitter for interactive rex_board CLI runs."""

    def __init__(self, stream: Any = None, *, strip_env: bool = True) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._token = ""
        self._active = False
        self._reported = False
        self._last_time = 0
        try:
            is_tty = bool(self._stream.isatty())
        except Exception:
            is_tty = False
        if not is_tty:
            return
        tok = os.environ.get(OSC7577_ENV_TOKEN, "")
        if not tok:
            return
        self._token = tok
        self._active = True
        if strip_env:
            os.environ.pop(OSC7577_ENV_TOKEN, None)

    @property
    def active(self) -> bool:
        return self._active

    def _next_ts(self) -> int:
        now = max(1, int(time.time()))
        if now < self._last_time:
            now = self._last_time
        return now

    def report(self, argv: list[str], cwd: str | None = None) -> bool:
        if not self._active:
            return False
        ts = self._next_ts()
        seq = osc7577_format_report(argv, pid=os.getpid(), timestamp=ts, cwd=cwd, token=self._token)
        if seq is None:
            if self._reported:
                self.clear()
            return False
        try:
            self._stream.write(seq)
            self._stream.flush()
        except Exception:
            return False
        self._reported = True
        self._last_time = ts
        return True

    def clear(self) -> bool:
        if not self._active or not self._reported:
            return False
        ts = self._next_ts()
        seq = osc7577_format_clear(pid=os.getpid(), timestamp=ts, token=self._token)
        if seq is None:
            return False
        try:
            self._stream.write(seq)
            self._stream.flush()
        except Exception:
            self._reported = False
            return False
        self._reported = False
        self._last_time = ts
        return True


# ============================================================================
# ANSI & Synchronized Frame Primitives
# ============================================================================

ESC = "\x1b"
RESET = f"{ESC}[0m"
BOLD = f"{ESC}[1m"
DIM = f"{ESC}[2m"
ITALIC = f"{ESC}[3m"
HIDE_CURSOR = f"{ESC}[?25l"
SHOW_CURSOR = f"{ESC}[?25h"
ALT_SCREEN_ON = f"{ESC}[?1049h"
ALT_SCREEN_OFF = f"{ESC}[?1049l"
CLEAR_HOME = f"{ESC}[2J{ESC}[H"
SYNC_START = f"{ESC}[?2026h"
SYNC_END = f"{ESC}[?2026l"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def fg(r: int, g: int, b: int) -> str:
    return f"{ESC}[38;2;{r};{g};{b}m"


def bg(r: int, g: int, b: int) -> str:
    return f"{ESC}[48;2;{r};{g};{b}m"


C_TEXT = fg(234, 238, 245)
C_MUTED = fg(122, 134, 154)
C_THINK = fg(168, 152, 198)
C_GOLD = fg(245, 194, 66)
C_GREEN = fg(74, 222, 128)
C_CYAN = fg(56, 189, 248)
C_PURPLE = fg(192, 132, 252)
C_RED = fg(248, 113, 113)
C_AMBER = fg(251, 191, 36)
C_RULE = fg(52, 60, 74)

COLOR_MAP: dict[str, str] = {
    "text": C_TEXT,
    "muted": C_MUTED,
    "gold": C_GOLD,
    "green": C_GREEN,
    "cyan": C_CYAN,
    "purple": C_PURPLE,
    "red": C_RED,
    "amber": C_AMBER,
}

STATE_PILLS: dict[str, str] = {
    "IDLE": f"{bg(55, 62, 76)}{fg(200, 208, 220)}{BOLD} IDLE {RESET}",
    "PENDING": f"{bg(55, 62, 76)}{fg(200, 208, 220)}{BOLD} PENDING {RESET}",
    "RUNNING": f"{bg(20, 83, 45)}{fg(134, 239, 172)}{BOLD} RUNNING {RESET}",
    "RUN": f"{bg(92, 64, 16)}{fg(253, 224, 71)}{BOLD} RUN {RESET}",
    "LIVE": f"{bg(20, 83, 45)}{fg(134, 239, 172)}{BOLD} LIVE {RESET}",
    "DONE": f"{bg(14, 72, 102)}{fg(125, 211, 252)}{BOLD} DONE {RESET}",
    "PASS": f"{bg(22, 101, 52)}{fg(187, 247, 208)}{BOLD} PASS {RESET}",
    "PARETO": f"{bg(76, 54, 118)}{fg(230, 204, 255)}{BOLD} PARETO {RESET}",
    "CHAMP": f"{bg(113, 63, 18)}{fg(254, 240, 138)}{BOLD} CHAMP {RESET}",
    "BASE": f"{bg(38, 52, 76)}{fg(191, 219, 254)}{BOLD} BASE {RESET}",
    "WARN": f"{bg(113, 63, 18)}{fg(254, 240, 138)}{BOLD} WARN {RESET}",
    "REJ": f"{bg(100, 42, 30)}{fg(253, 186, 116)}{BOLD} REJ {RESET}",
    "SKIP": f"{bg(55, 62, 76)}{fg(160, 170, 185)}{BOLD} SKIP {RESET}",
    "FAIL": f"{bg(127, 29, 29)}{fg(254, 202, 202)}{BOLD} FAIL {RESET}",
    "FAILED": f"{bg(153, 27, 27)}{fg(254, 226, 226)}{BOLD} FAILED {RESET}",
    "ERR": f"{bg(127, 29, 29)}{fg(254, 202, 202)}{BOLD} ERR {RESET}",
    "ERROR": f"{bg(127, 29, 29)}{fg(254, 202, 202)}{BOLD} ERROR {RESET}",
}


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def clip_ansi(text: str, max_vis: int) -> str:
    """Truncate a single-line ANSI string to at most `max_vis` visible columns."""
    if max_vis <= 0:
        return ""
    out: list[str] = []
    vis = 0
    i = 0
    n = len(text)
    had_ansi = False
    while i < n and vis < max_vis:
        if text[i] == "\x1b":
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                had_ansi = True
                i = m.end()
                continue
        ch = text[i]
        if ch in ("\r", "\n"):
            ch = " "
        out.append(ch)
        vis += 1
        i += 1
    if had_ansi:
        out.append(RESET)
    return "".join(out)


def make_pill(state: str) -> str:
    key = (state or "IDLE").upper()
    if key in STATE_PILLS:
        return STATE_PILLS[key]
    return f"{bg(55, 62, 76)}{fg(215, 222, 232)}{BOLD} {key} {RESET}"


def make_sparkline(vals: list[float], width: int) -> str:
    if width <= 0 or not vals:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    tail = [float(v) for v in vals[-width:] if math.isfinite(float(v))]
    if not tail:
        return ""
    lo = min(tail)
    hi = max(tail)
    if hi <= lo + 1e-12:
        idx = 4 if hi > 0 else 0
        return blocks[idx] * len(tail)
    span = hi - lo
    return "".join(blocks[min(7, max(0, int(((v - lo) / span) * 7.99)))] for v in tail)


def make_progress_bar(frac: float, width: int) -> str:
    if width <= 0:
        return ""
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return ("█" * filled) + ("░" * (width - filled))


def make_subchar_bar(frac: float, width: int) -> str:
    """Smooth horizontal bar using 8-step Unicode fractional block glyphs."""
    if width <= 0:
        return ""
    f = max(0.0, min(1.0, float(frac)))
    eighths = int(round(f * width * 8))
    full = eighths // 8
    rem = eighths % 8
    partials = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
    bar = "█" * full
    if rem > 0 and full < width:
        bar += partials[rem]
        pad = width - full - 1
    else:
        pad = width - full
    return bar + ("░" * max(0, pad))


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--"
    s = int(round(seconds))
    if s < 60:
        return f"{seconds:.1f}s" if seconds < 10 else f"{s}s"
    m, rem = divmod(s, 60)
    if m < 60:
        return f"{m}m{rem:02d}s"
    hr, rem_m = divmod(m, 60)
    return f"{hr}h{rem_m:02d}m"


def _pack_synchronized_frame(lines: list[str], width: int, height: int) -> str:
    """Wrap lines in explicit row-addressed synchronized escape sequences."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)
    padded = [clip_ansi(ln, usable_w) for ln in lines[:h]]
    while len(padded) < h:
        padded.append("")
    buf = [SYNC_START]
    for r_i, ln in enumerate(padded, start=1):
        buf.append(f"{ESC}[{r_i};1H{ln}{ESC}[K")
    buf.append(SYNC_END)
    return "".join(buf)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, separators=(",", ":"), ensure_ascii=False))


# ============================================================================
# Declarative Composable Layout DSL -> 1-RPC Rex Binary Split Tree
# ============================================================================

class LayoutNode:
    """Base class for composable declarative Rex layout trees."""


@dataclass(frozen=True)
class Pane(LayoutNode):
    id: str
    title: str
    widget: str = "stream_pane"
    cmd: list[str] | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError("Pane.id must be a non-empty string")
        if self.widget not in VALID_WIDGETS:
            raise ValueError(f"Unknown widget {self.widget!r}; expected one of {sorted(VALID_WIDGETS)}")
        if self.widget == "command" and (not self.cmd or not isinstance(self.cmd, list)):
            raise ValueError("Pane with widget='command' requires a non-empty cmd list")


@dataclass(frozen=True)
class V(LayoutNode):
    """Vertical split (top `before`, bottom `after`, split at `ratio`)."""

    before: LayoutNode
    after: LayoutNode
    ratio: float = 0.5

    def __post_init__(self) -> None:
        if not (0.0 < float(self.ratio) < 1.0):
            raise ValueError(f"V split ratio must be in (0, 1), got {self.ratio}")


@dataclass(frozen=True)
class H(LayoutNode):
    """Horizontal split (left `before`, right `after`, split at `ratio`)."""

    before: LayoutNode
    after: LayoutNode
    ratio: float = 0.5

    def __post_init__(self) -> None:
        if not (0.0 < float(self.ratio) < 1.0):
            raise ValueError(f"H split ratio must be in (0, 1), got {self.ratio}")


@dataclass(frozen=True)
class Grid(LayoutNode):
    """Balanced `rows x cols` grid of child `LayoutNode`s."""

    rows: int
    cols: int
    panes: tuple[LayoutNode, ...]

    def __init__(self, rows: int, cols: int, panes: list[LayoutNode] | tuple[LayoutNode, ...]) -> None:
        r = int(rows)
        c = int(cols)
        if r < 1 or c < 1:
            raise ValueError(f"Grid rows and cols must be >= 1, got ({r}, {c})")
        p_tuple = tuple(panes)
        if len(p_tuple) < r * c:
            raise ValueError(f"Grid({r}, {c}) requires at least {r * c} panes, got {len(p_tuple)}")
        object.__setattr__(self, "rows", r)
        object.__setattr__(self, "cols", c)
        object.__setattr__(self, "panes", p_tuple[: r * c])


def collect_panes(node: LayoutNode) -> list[Pane]:
    """Return all leaf `Pane` objects in deterministic left-to-right / top-to-bottom order."""
    if isinstance(node, Pane):
        return [node]
    if isinstance(node, (V, H)):
        return collect_panes(node.before) + collect_panes(node.after)
    if isinstance(node, Grid):
        out: list[Pane] = []
        for child in node.panes:
            out.extend(collect_panes(child))
        return out
    raise TypeError(f"Unsupported layout node: {type(node)!r}")


def serialize_layout(node: LayoutNode) -> dict[str, Any]:
    """Serialize a declarative `V`/`H`/`Grid`/`Pane` tree to a JSON-safe dict."""
    if isinstance(node, Pane):
        out: dict[str, Any] = {
            "type": "Pane",
            "id": node.id,
            "title": node.title,
            "widget": node.widget,
        }
        if node.cmd is not None:
            out["cmd"] = [str(x) for x in node.cmd]
        if node.config:
            out["config"] = dict(node.config)
        return out
    if isinstance(node, V):
        return {
            "type": "V",
            "ratio": float(node.ratio),
            "before": serialize_layout(node.before),
            "after": serialize_layout(node.after),
        }
    if isinstance(node, H):
        return {
            "type": "H",
            "ratio": float(node.ratio),
            "before": serialize_layout(node.before),
            "after": serialize_layout(node.after),
        }
    if isinstance(node, Grid):
        return {
            "type": "Grid",
            "rows": int(node.rows),
            "cols": int(node.cols),
            "panes": [serialize_layout(child) for child in node.panes],
        }
    raise TypeError(f"Unsupported layout node: {type(node)!r}")


def deserialize_layout(data: dict[str, Any]) -> LayoutNode:
    """Deserialize a JSON dict produced by `serialize_layout` back into a `LayoutNode` tree."""
    if not isinstance(data, dict):
        raise ValueError(f"Expected layout dict, got {type(data)!r}")
    node_type = str(data.get("type") or "")
    if node_type == "Pane":
        cmd_raw = data.get("cmd")
        cmd = [str(x) for x in cmd_raw] if isinstance(cmd_raw, list) else None
        cfg_raw = data.get("config")
        cfg = dict(cfg_raw) if isinstance(cfg_raw, dict) else {}
        return Pane(
            id=str(data.get("id") or ""),
            title=str(data.get("title") or data.get("id") or ""),
            widget=str(data.get("widget") or "stream_pane"),
            cmd=cmd,
            config=cfg,
        )
    if node_type == "V":
        return V(
            before=deserialize_layout(data["before"]),
            after=deserialize_layout(data["after"]),
            ratio=float(data.get("ratio", 0.5)),
        )
    if node_type == "H":
        return H(
            before=deserialize_layout(data["before"]),
            after=deserialize_layout(data["after"]),
            ratio=float(data.get("ratio", 0.5)),
        )
    if node_type == "Grid":
        children_raw = data.get("panes")
        if not isinstance(children_raw, list):
            raise ValueError("Grid layout requires a 'panes' list")
        return Grid(
            rows=int(data["rows"]),
            cols=int(data["cols"]),
            panes=[deserialize_layout(ch) for ch in children_raw],
        )
    raise ValueError(f"Unknown serialized layout node type: {node_type!r}")


def compile_layout(
    node: LayoutNode,
    *,
    board_dir: str | Path,
    script_path: str | Path | None = None,
    python_bin: str | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    """Compile a declarative `V`/`H`/`Grid`/`Pane` tree into Rex's `session.new_window` JSON layout."""
    bdir = str(Path(board_dir).resolve())
    script = str(Path(script_path).resolve()) if script_path else str(Path(__file__).resolve())
    py = python_bin or sys.executable or "python3"

    seen_ids: set[str] = set()
    for p in collect_panes(node):
        if p.id in seen_ids:
            raise ValueError(f"Duplicate Pane.id in layout: {p.id!r}")
        seen_ids.add(p.id)

    def _split_balanced(items: list[dict[str, Any]], direction: str) -> dict[str, Any]:
        if len(items) == 1:
            return items[0]
        mid = len(items) // 2
        ratio = mid / len(items)
        return {
            "split": {
                "direction": direction,
                "ratio": ratio,
                "before": _split_balanced(items[:mid], direction),
                "after": _split_balanced(items[mid:], direction),
            }
        }

    def _compile(cur: LayoutNode) -> dict[str, Any]:
        if isinstance(cur, Pane):
            if cur.cmd is not None:
                cmd = [str(x) for x in cur.cmd]
            else:
                cmd = [
                    py,
                    script,
                    "_pane",
                    "--board-dir",
                    bdir,
                    "--pane-id",
                    cur.id,
                    "--widget",
                    cur.widget,
                    "--title",
                    cur.title,
                ]
            opts: dict[str, Any] = {
                "shell": "none",
                "command": cmd,
            }
            if cwd:
                opts["cwd"] = str(cwd)
            return {
                "block": {
                    "flavor": "com.superlogical.terminal.shell",
                    "label": cur.title,
                    "options": opts,
                }
            }
        if isinstance(cur, V):
            return {
                "split": {
                    "direction": "vertical",
                    "ratio": float(cur.ratio),
                    "before": _compile(cur.before),
                    "after": _compile(cur.after),
                }
            }
        if isinstance(cur, H):
            return {
                "split": {
                    "direction": "horizontal",
                    "ratio": float(cur.ratio),
                    "before": _compile(cur.before),
                    "after": _compile(cur.after),
                }
            }
        if isinstance(cur, Grid):
            row_nodes: list[dict[str, Any]] = []
            idx = 0
            for _r in range(cur.rows):
                col_nodes: list[dict[str, Any]] = []
                for _c in range(cur.cols):
                    col_nodes.append(_compile(cur.panes[idx]))
                    idx += 1
                row_nodes.append(_split_balanced(col_nodes, "horizontal"))
            return _split_balanced(row_nodes, "vertical")
        raise TypeError(f"Unsupported layout node: {type(cur)!r}")

    return _compile(node)


def count_layout_blocks(layout: dict[str, Any]) -> int:
    """Recursively validate a compiled Rex layout tree and return total leaf terminal blocks."""
    if "block" in layout:
        blk = layout["block"]
        if blk.get("flavor") != "com.superlogical.terminal.shell":
            raise ValueError(f"Unexpected block flavor: {blk.get('flavor')!r}")
        opts = blk.get("options") or {}
        if opts.get("shell") != "none":
            raise ValueError(f"Expected shell='none', got {opts.get('shell')!r}")
        cmd = opts.get("command")
        if not isinstance(cmd, list) or not cmd:
            raise ValueError(f"Block command must be a non-empty list: {opts!r}")
        return 1
    if "split" in layout:
        sp = layout["split"]
        if sp.get("direction") not in ("horizontal", "vertical"):
            raise ValueError(f"Invalid split direction: {sp.get('direction')!r}")
        ratio = float(sp.get("ratio", 0.0))
        if not (0.0 < ratio < 1.0):
            raise ValueError(f"Split ratio out of (0, 1): {ratio}")
        return count_layout_blocks(sp["before"]) + count_layout_blocks(sp["after"])
    raise ValueError(f"Layout node missing 'block' or 'split': {layout!r}")


def build_preset_layout(preset: str, *, title: str = "") -> LayoutNode:
    """Build one of the 4 standard Sparkles board archetypes."""
    p = (preset or "eval").lower()
    if p == "eval":
        return V(
            Pane("header", title or "Eval Telemetry", "telemetry_bar"),
            H(
                Pane("scores", "Benchmarks", "scoreboard"),
                Pane("stream", "Live Diff / Stream", "stream_pane"),
                ratio=0.48,
            ),
            ratio=0.11,
        )
    if p == "autoresearch":
        return V(
            Pane("header", title or "Autoresearch Telemetry", "telemetry_bar"),
            H(
                V(
                    Pane("scores", "Pareto Leaderboard", "scoreboard"),
                    Pane("bars", "Layer SNR", "bar_chart"),
                    ratio=0.55,
                ),
                Pane("stream", "Live Sample Diff", "stream_pane"),
                ratio=0.50,
            ),
            ratio=0.11,
        )
    if p == "calibration":
        return V(
            Pane("header", title or "Calibration Telemetry", "telemetry_bar"),
            H(
                Pane("bars", "Layer Coverage / SNR", "bar_chart"),
                Pane("stream", "Live Calibration Log", "stream_pane"),
                ratio=0.45,
            ),
            ratio=0.11,
        )
    if p == "gate":
        return V(
            Pane("header", title or "Qualification Gate", "telemetry_bar"),
            H(
                Pane("checks", "Gate Checklist", "checklist"),
                Pane("stream", "Live Gate Output", "stream_pane"),
                ratio=0.42,
            ),
            ratio=0.11,
        )
    raise ValueError(f"Unknown preset {preset!r}; expected one of {sorted(VALID_PRESETS)}")


# ============================================================================
# GB10 Live Hardware Telemetry Poller (100% Read-Only, Zero Lock Contention)
# ============================================================================

def _parse_float_opt(val: str) -> float | None:
    try:
        f = float(val.strip())
        return f if math.isfinite(f) else None
    except Exception:
        return None


def read_uma_meminfo(meminfo_path: str = "/proc/meminfo") -> dict[str, float]:
    """Read unified memory used/avail/total GiB from `/proc/meminfo`."""
    total_kb = 0
    avail_kb = 0
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
    except OSError:
        return {"uma_used_gib": 0.0, "uma_avail_gib": 0.0, "uma_total_gib": 0.0, "uma_pct": 0.0}
    if total_kb <= 0:
        return {"uma_used_gib": 0.0, "uma_avail_gib": 0.0, "uma_total_gib": 0.0, "uma_pct": 0.0}
    used_kb = max(0, total_kb - avail_kb)
    gib = 1024.0 * 1024.0
    return {
        "uma_used_gib": round(used_kb / gib, 2),
        "uma_avail_gib": round(avail_kb / gib, 2),
        "uma_total_gib": round(total_kb / gib, 2),
        "uma_pct": round(100.0 * used_kb / total_kb, 1),
    }


def inspect_gpu_lock_readonly(
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    proc_locks_path: str = "/proc/locks",
) -> dict[str, Any]:
    """Inspect `/tmp/qwen4_gpu.lock` lease status strictly read-only via `/proc/locks`.

    Never opens the lock file for writing and never invokes `flock()`.
    """
    info: dict[str, Any] = {
        "lock_path": lock_path,
        "lock_held": False,
        "lock_pid": None,
        "lock_status": "FREE",
    }
    try:
        st = os.stat(lock_path)
    except OSError:
        return info

    target_id = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    target_ino_suffix = f":{st.st_ino}"
    try:
        with open(proc_locks_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                # Format: idx: CLASS MODE TYPE PID MAJ:MIN:INO START END
                if len(parts) < 6:
                    continue
                dev_ino = parts[5]
                if dev_ino == target_id or dev_ino.endswith(target_ino_suffix):
                    pid = int(parts[4]) if parts[4].isdigit() else None
                    info["lock_held"] = True
                    info["lock_pid"] = pid
                    info["lock_status"] = f"LOCKED({pid})" if pid is not None else "LOCKED"
                    return info
    except OSError:
        info["lock_held"] = None
        info["lock_status"] = "N/A"
    return info


def read_nvidia_smi_stats(timeout_s: float = 1.5) -> dict[str, Any]:
    """Query `nvidia-smi` for GB10 GPU utilization, temperature, graphics clock, and power."""
    out: dict[str, Any] = {
        "gpu_name": "GPU",
        "util_pct": None,
        "temp_c": None,
        "clock_mhz": None,
        "power_w": None,
    }
    smi = shutil.which("nvidia-smi")
    if not smi:
        return out
    try:
        p = subprocess.run(
            [
                smi,
                "--query-gpu=name,utilization.gpu,temperature.gpu,clocks.gr,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return out
        parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
        if len(parts) >= 5:
            out["gpu_name"] = parts[0] or "GPU"
            out["util_pct"] = _parse_float_opt(parts[1])
            out["temp_c"] = _parse_float_opt(parts[2])
            out["clock_mhz"] = _parse_float_opt(parts[3])
            out["power_w"] = _parse_float_opt(parts[4])
    except Exception:
        pass
    return out


def poll_gb10_telemetry(
    *,
    lock_path: str = DEFAULT_GPU_LOCK_PATH,
    query_gpu: bool = True,
) -> dict[str, Any]:
    """Collect a full GB10 hardware telemetry snapshot gracefully (never raises)."""
    snap: dict[str, Any] = {}
    if query_gpu:
        snap.update(read_nvidia_smi_stats())
    else:
        snap.update({
            "gpu_name": "GB10",
            "util_pct": None,
            "temp_c": None,
            "clock_mhz": None,
            "power_w": None,
        })
    snap.update(read_uma_meminfo())
    snap.update(inspect_gpu_lock_readonly(lock_path=lock_path))
    snap["ts"] = round(time.time(), 2)
    return snap


# ============================================================================
# Native Rex RPC Client
# ============================================================================

def find_rex_bin() -> str | None:
    p = shutil.which("rex")
    if p:
        return p
    if os.path.isfile("/usr/bin/rex") and os.access("/usr/bin/rex", os.X_OK):
        return "/usr/bin/rex"
    return None


def _parse_first_json(text: str) -> Any:
    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s, i)
                return obj
            except Exception:
                continue
    return None


def rex_available(rex_bin: str | None = None) -> bool:
    rb = rex_bin or find_rex_bin()
    if not rb:
        return False
    try:
        p = subprocess.run(
            [rb, "session", "ls", "--json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5.0,
            check=False,
        )
        return p.returncode == 0
    except Exception:
        return False


class RexError(RuntimeError):
    """Raised when a Rex RPC/CLI command fails."""


class RexClient:
    """Thin, safe client for atomic Rex window orchestration in a named session."""

    def __init__(self, session: str = DEFAULT_SESSION, rex_bin: str | None = None) -> None:
        self.session = session or DEFAULT_SESSION
        self.rex_bin = rex_bin or find_rex_bin()
        if not self.rex_bin:
            raise RexError("rex binary not found in PATH or /usr/bin/rex")

    def _run(
        self,
        args: list[str],
        *,
        timeout: float | None = 15.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [str(self.rex_bin), *args]
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if check and p.returncode != 0:
            raise RexError(
                f"rex command failed (rc={p.returncode}): {' '.join(cmd)}\n"
                f"stdout={p.stdout.strip()[:300]}\nstderr={p.stderr.strip()[:300]}"
            )
        return p

    def resolve_session_id(self, first_window: str = "overview") -> str:
        """Resolve `session_id` via `rex api call session.list`, creating session if needed."""
        p = self._run(["api", "call", "session.list"], check=False)
        if p.returncode == 0:
            data = _parse_first_json(p.stdout) or {}
            for s in data.get("sessions") or []:
                sid = str(s.get("session_id") or s.get("id") or "")
                if sid and (s.get("label") == self.session or sid == self.session):
                    return sid
        p2 = self._run(["new", self.session, "--window", first_window, "--json"], check=False)
        if p2.returncode == 0:
            data2 = _parse_first_json(p2.stdout) or {}
            sid = str(data2.get("session_id") or "")
            if sid:
                return sid
        p3 = self._run(["api", "call", "session.list"], check=True)
        data3 = _parse_first_json(p3.stdout) or {}
        for s in data3.get("sessions") or []:
            sid = str(s.get("session_id") or s.get("id") or "")
            if sid and (s.get("label") == self.session or sid == self.session):
                return sid
        raise RexError(f"Unable to locate or create Rex session {self.session!r}")

    def list_windows(self) -> list[dict[str, Any]]:
        p = self._run(["window", "ls", "-s", self.session, "--json"], check=False)
        if p.returncode != 0:
            return []
        data = _parse_first_json(p.stdout) or {}
        return list(data.get("windows") or [])

    def find_window(self, window_id_or_label: str) -> dict[str, Any] | None:
        for w in self.list_windows():
            if w.get("window_id") == window_id_or_label or w.get("label") == window_id_or_label:
                return w
        return None

    def list_blocks(self, window_id: str | None = None) -> list[dict[str, Any]]:
        args = ["block", "ls", "-s", self.session, "--json"]
        if window_id:
            args.extend(["-w", window_id])
        p = self._run(args, check=False)
        if p.returncode != 0:
            return []
        data = _parse_first_json(p.stdout) or {}
        return list(data.get("blocks") or [])

    def focus_window(self, window_id_or_label: str) -> bool:
        p = self._run(["window", "focus", "-s", self.session, window_id_or_label], check=False)
        return p.returncode == 0

    def create_board_window(
        self,
        window_label: str,
        layout: dict[str, Any],
        *,
        focus: bool = True,
    ) -> dict[str, Any]:
        """Create a multi-pane board window in one atomic `session.new_window` RPC."""
        count_layout_blocks(layout)
        session_id = self.resolve_session_id()
        payload = {
            "session_id": session_id,
            "window_label": window_label,
            "focus": bool(focus),
            "layout": layout,
        }
        p = self._run(["api", "call", "session.new_window", json.dumps(payload)])
        data = _parse_first_json(p.stdout) or {}
        wid = str(data.get("window_id") or "")
        block_ids = [str(b) for b in (data.get("block_ids") or [])]
        if not wid:
            raise RexError(f"session.new_window returned no window_id: {p.stdout[:300]}")
        return {
            "session_id": session_id,
            "window_id": wid,
            "block_ids": block_ids,
            "window_label": window_label,
        }

    def close_board_window(
        self,
        window_id: str,
        *,
        session_id: str | None = None,
        return_to_overview: bool = True,
    ) -> bool:
        """Close an ephemeral board window safely (never closes `overview`) and refocus `overview`."""
        if not window_id or window_id in PROTECTED_WINDOWS:
            return False
        w = self.find_window(window_id)
        if w is not None and w.get("label") in PROTECTED_WINDOWS:
            return False
        closed = False
        if session_id:
            p = self._run(
                [
                    "api",
                    "call",
                    "session.close_window",
                    json.dumps({"session_id": session_id, "window_id": window_id}),
                ],
                check=False,
            )
            closed = p.returncode == 0
        if not closed:
            p2 = self._run(["window", "close", "-s", self.session, window_id], check=False)
            closed = p2.returncode == 0
        if return_to_overview:
            self.focus_window("overview")
        return closed


# ============================================================================
# BoardEmitter (Thread-Safe Headless-Ready JSONL Event Writer)
# ============================================================================

class BoardEmitter:
    """Minimal, thread-safe JSONL event emitter for any long-running job.

    Always writes `board.jsonl` cleanly even when Rex is absent or disabled,
    with near-zero overhead.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        title: str = "",
        preset: str = "eval",
        panes: list[dict[str, Any]] | None = None,
        layout: dict[str, Any] | LayoutNode | None = None,
        write_meta: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.title = title
        self.preset = preset
        if isinstance(layout, LayoutNode):
            self.layout: dict[str, Any] | None = serialize_layout(layout)
        elif isinstance(layout, dict):
            self.layout = dict(layout)
        else:
            self.layout = None
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._finished = False
        self._ok: bool = True
        self._seq = 0
        if write_meta:
            meta_rec: dict[str, Any] = {
                "ev": "meta",
                "title": title,
                "preset": preset,
                "panes": list(panes or []),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            if self.layout is not None:
                meta_rec["layout"] = self.layout
            self.emit_raw(meta_rec)

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def ok(self) -> bool:
        return self._ok

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._t0)

    def emit_raw(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._seq += 1
            rec = dict(record)
            rec.setdefault("t", round(time.monotonic() - self._t0, 4))
            rec.setdefault("seq", self._seq)
            line = (json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)

    def emit_header(
        self,
        *,
        title: str | None = None,
        state: str | None = None,
        done: int | None = None,
        total: int | None = None,
        elapsed_s: float | None = None,
        eta_s: float | None = None,
        kpis: dict[str, Any] | list[dict[str, Any]] | None = None,
        spark: float | None = None,
        subtitle: str | None = None,
        pane: str = "header",
    ) -> None:
        rec: dict[str, Any] = {"ev": "header", "pane": pane}
        if title is not None:
            rec["title"] = str(title)
        if state is not None:
            rec["state"] = str(state)
        if done is not None:
            rec["done"] = int(done)
        if total is not None:
            rec["total"] = int(total)
        rec["elapsed_s"] = round(float(elapsed_s if elapsed_s is not None else self.elapsed_s()), 2)
        if eta_s is not None and math.isfinite(float(eta_s)):
            rec["eta_s"] = round(max(0.0, float(eta_s)), 2)
        if kpis is not None:
            if isinstance(kpis, dict):
                rec["kpis"] = [{"label": str(k), "value": str(v)} for k, v in kpis.items()]
            else:
                rec["kpis"] = list(kpis)
        if spark is not None and math.isfinite(float(spark)):
            rec["spark"] = round(float(spark), 4)
        if subtitle is not None:
            rec["subtitle"] = str(subtitle)
        self.emit_raw(rec)

    def emit_row(
        self,
        key: str,
        label: str | None = None,
        *,
        progress: float | None = None,
        done: int | None = None,
        total: int | None = None,
        metrics: dict[str, Any] | list[str] | None = None,
        badge: str = "",
        rank: int | None = None,
        highlight: bool = False,
        sort_key: float | None = None,
        pane: str = "scores",
    ) -> None:
        rec: dict[str, Any] = {
            "ev": "row",
            "pane": pane,
            "key": str(key),
            "label": str(label if label is not None else key),
            "badge": str(badge),
            "highlight": bool(highlight),
        }
        if progress is not None:
            rec["progress"] = round(max(0.0, min(1.0, float(progress))), 4)
        elif done is not None and total is not None and total > 0:
            rec["progress"] = round(max(0.0, min(1.0, float(done) / float(total))), 4)
        if done is not None:
            rec["done"] = int(done)
        if total is not None:
            rec["total"] = int(total)
        if metrics is not None:
            if isinstance(metrics, dict):
                rec["metrics"] = {str(k): str(v) for k, v in metrics.items()}
            else:
                rec["metrics"] = [str(x) for x in metrics]
        if rank is not None:
            rec["rank"] = int(rank)
        if sort_key is not None and math.isfinite(float(sort_key)):
            rec["sort_key"] = float(sort_key)
        self.emit_raw(rec)

    def emit_bar(
        self,
        key: str,
        value: float,
        *,
        label: str | None = None,
        max_value: float | None = None,
        unit: str = "",
        color: str | None = None,
        tag: str = "",
        pane: str = "bars",
    ) -> None:
        rec: dict[str, Any] = {
            "ev": "bar",
            "pane": pane,
            "key": str(key),
            "label": str(label if label is not None else key),
            "value": round(float(value), 4) if math.isfinite(float(value)) else 0.0,
            "unit": str(unit),
            "tag": str(tag),
        }
        if max_value is not None and math.isfinite(float(max_value)) and float(max_value) > 0:
            rec["max_value"] = round(float(max_value), 4)
        if color:
            rec["color"] = str(color)
        self.emit_raw(rec)

    def emit_bars(
        self,
        items: list[dict[str, Any]],
        *,
        max_value: float | None = None,
        unit: str = "",
        clear: bool = False,
        subtitle: str = "",
        pane: str = "bars",
    ) -> None:
        clean_items: list[dict[str, Any]] = []
        for it in items:
            v = float(it.get("value", 0.0))
            clean_items.append({
                "key": str(it.get("key", it.get("label", ""))),
                "label": str(it.get("label", it.get("key", ""))),
                "value": round(v, 4) if math.isfinite(v) else 0.0,
                "color": it.get("color"),
                "tag": str(it.get("tag", "")),
            })
        rec: dict[str, Any] = {
            "ev": "bars",
            "pane": pane,
            "items": clean_items,
            "unit": str(unit),
            "clear": bool(clear),
        }
        if max_value is not None and math.isfinite(float(max_value)) and float(max_value) > 0:
            rec["max_value"] = round(float(max_value), 4)
        if subtitle:
            rec["subtitle"] = str(subtitle)
        self.emit_raw(rec)

    def emit_stream(
        self,
        text: str,
        *,
        kind: str = "text",
        state: str | None = None,
        subtitle: str | None = None,
        clear: bool = False,
        pane: str = "stream",
    ) -> None:
        rec: dict[str, Any] = {
            "ev": "stream",
            "pane": pane,
            "kind": str(kind),
            "text": str(text),
            "clear": bool(clear),
        }
        if state is not None:
            rec["state"] = str(state)
        if subtitle is not None:
            rec["subtitle"] = str(subtitle)
        self.emit_raw(rec)

    def emit_check(
        self,
        key: str,
        status: str = "PENDING",
        *,
        label: str | None = None,
        elapsed_s: float | None = None,
        detail: str = "",
        hazards: int | None = None,
        errors: int | None = None,
        pane: str = "checks",
    ) -> None:
        rec: dict[str, Any] = {
            "ev": "check",
            "pane": pane,
            "key": str(key),
            "label": str(label if label is not None else key),
            "status": str(status).upper(),
            "detail": str(detail),
        }
        if elapsed_s is not None and math.isfinite(float(elapsed_s)):
            rec["elapsed_s"] = round(max(0.0, float(elapsed_s)), 2)
        if hazards is not None:
            rec["hazards"] = int(hazards)
        if errors is not None:
            rec["errors"] = int(errors)
        self.emit_raw(rec)

    def emit_hw(self, hw: dict[str, Any], *, pane: str = "header") -> None:
        self.emit_raw({"ev": "hw", "pane": pane, "hw": dict(hw)})

    def finish(self, ok: bool = True, summary: str = "") -> None:
        self._finished = True
        self._ok = bool(ok)
        state = "DONE" if ok else "FAILED"
        self.emit_raw({
            "ev": "finish",
            "ok": bool(ok),
            "state": state,
            "summary": str(summary),
            "elapsed_s": round(self.elapsed_s(), 2),
        })


# ============================================================================
# Shared BoardState Reducer (Used by Live Panes + Headless/Live Replay)
# ============================================================================

class BoardState:
    """In-memory state reduced deterministically from a `board.jsonl` event stream."""

    def __init__(self, *, title: str = "", preset: str = "eval") -> None:
        self.title = title
        self.preset = preset
        self.panes_meta: list[dict[str, Any]] = []
        self.layout_meta: dict[str, Any] | None = None
        self.finished = False
        self.ok: bool | None = None
        self.finish_summary = ""
        self.event_count = 0

        self.headers: dict[str, dict[str, Any]] = {}
        self.scoreboards: dict[str, dict[str, Any]] = {}
        self.bar_charts: dict[str, dict[str, Any]] = {}
        self.streams: dict[str, dict[str, Any]] = {}
        self.checklists: dict[str, dict[str, Any]] = {}
        self.hw: dict[str, Any] = {}

    def _header(self, pane: str) -> dict[str, Any]:
        return self.headers.setdefault(
            pane,
            {
                "title": self.title or "Sparkles Board",
                "state": "RUNNING",
                "done": None,
                "total": None,
                "elapsed_s": 0.0,
                "eta_s": None,
                "kpis": [],
                "spark": [],
                "subtitle": "",
            },
        )

    def _scoreboard(self, pane: str) -> dict[str, Any]:
        return self.scoreboards.setdefault(pane, {"rows": {}, "order": []})

    def _barchart(self, pane: str) -> dict[str, Any]:
        return self.bar_charts.setdefault(
            pane,
            {"bars": {}, "order": [], "max_value": None, "unit": "", "subtitle": ""},
        )

    def _stream(self, pane: str) -> dict[str, Any]:
        return self.streams.setdefault(
            pane,
            {"state": "RUNNING", "subtitle": "", "segments": [], "seg_chars": 0},
        )

    def _checklist(self, pane: str) -> dict[str, Any]:
        return self.checklists.setdefault(pane, {"items": {}, "order": []})

    def _push_stream_seg(self, st: dict[str, Any], kind: str, text: str, max_chars: int = 16000) -> None:
        if not text:
            return
        segs: list[tuple[str, str]] = st["segments"]
        if segs and segs[-1][0] == kind:
            segs[-1] = (kind, segs[-1][1] + text)
        else:
            segs.append((kind, text))
        st["seg_chars"] = int(st.get("seg_chars", 0)) + len(text)
        while st["seg_chars"] > max_chars and len(segs) > 1:
            _, dropped = segs.pop(0)
            st["seg_chars"] -= len(dropped)

    def apply(self, ev: dict[str, Any]) -> str | None:
        """Apply one event dict; returns affected pane_id (or '*' for global)."""
        self.event_count += 1
        kind = str(ev.get("ev") or "")
        pane = str(ev.get("pane") or "")

        if kind == "meta":
            if ev.get("title"):
                self.title = str(ev["title"])
            if ev.get("preset"):
                self.preset = str(ev["preset"])
            if isinstance(ev.get("panes"), list):
                self.panes_meta = list(ev["panes"])
            if isinstance(ev.get("layout"), dict):
                self.layout_meta = dict(ev["layout"])
            return "*"

        if kind == "hw":
            hw = ev.get("hw")
            if isinstance(hw, dict):
                self.hw.update(hw)
            return pane or "header"

        if kind == "header":
            p = pane or "header"
            h = self._header(p)
            if ev.get("title"):
                h["title"] = str(ev["title"])
            if ev.get("state"):
                h["state"] = str(ev["state"]).upper()
            if "done" in ev and ev["done"] is not None:
                h["done"] = int(ev["done"])
            if "total" in ev and ev["total"] is not None:
                h["total"] = int(ev["total"])
            if "elapsed_s" in ev and ev["elapsed_s"] is not None:
                h["elapsed_s"] = float(ev["elapsed_s"])
            if "eta_s" in ev:
                h["eta_s"] = float(ev["eta_s"]) if ev["eta_s"] is not None else None
            if "kpis" in ev and ev["kpis"] is not None:
                h["kpis"] = list(ev["kpis"])
            if "subtitle" in ev and ev["subtitle"] is not None:
                h["subtitle"] = str(ev["subtitle"])
            if "spark" in ev and ev["spark"] is not None:
                h["spark"].append(float(ev["spark"]))
                if len(h["spark"]) > 160:
                    h["spark"] = h["spark"][-160:]
            return p

        if kind == "row":
            p = pane or "scores"
            sb = self._scoreboard(p)
            key = str(ev.get("key") or "")
            if key not in sb["rows"]:
                sb["order"].append(key)
            sb["rows"][key] = {
                "key": key,
                "label": str(ev.get("label") or key),
                "progress": ev.get("progress"),
                "done": ev.get("done"),
                "total": ev.get("total"),
                "metrics": ev.get("metrics"),
                "badge": str(ev.get("badge") or ""),
                "rank": ev.get("rank"),
                "highlight": bool(ev.get("highlight", False)),
                "sort_key": ev.get("sort_key"),
            }
            return p

        if kind == "bar":
            p = pane or "bars"
            bc = self._barchart(p)
            key = str(ev.get("key") or "")
            if key not in bc["bars"]:
                bc["order"].append(key)
            bc["bars"][key] = {
                "key": key,
                "label": str(ev.get("label") or key),
                "value": float(ev.get("value", 0.0)),
                "color": ev.get("color"),
                "tag": str(ev.get("tag") or ""),
            }
            if ev.get("max_value") is not None:
                bc["max_value"] = float(ev["max_value"])
            if ev.get("unit"):
                bc["unit"] = str(ev["unit"])
            return p

        if kind == "bars":
            p = pane or "bars"
            bc = self._barchart(p)
            if ev.get("clear"):
                bc["bars"].clear()
                bc["order"].clear()
            for it in ev.get("items") or []:
                key = str(it.get("key") or it.get("label") or "")
                if key not in bc["bars"]:
                    bc["order"].append(key)
                bc["bars"][key] = {
                    "key": key,
                    "label": str(it.get("label") or key),
                    "value": float(it.get("value", 0.0)),
                    "color": it.get("color"),
                    "tag": str(it.get("tag") or ""),
                }
            if ev.get("max_value") is not None:
                bc["max_value"] = float(ev["max_value"])
            if ev.get("unit"):
                bc["unit"] = str(ev["unit"])
            if ev.get("subtitle"):
                bc["subtitle"] = str(ev["subtitle"])
            return p

        if kind == "stream":
            p = pane or "stream"
            st = self._stream(p)
            if ev.get("clear"):
                st["segments"].clear()
                st["seg_chars"] = 0
            if ev.get("state"):
                st["state"] = str(ev["state"]).upper()
            if ev.get("subtitle") is not None:
                st["subtitle"] = str(ev["subtitle"])
            self._push_stream_seg(st, str(ev.get("kind") or "text"), str(ev.get("text") or ""))
            return p

        if kind == "check":
            p = pane or "checks"
            cl = self._checklist(p)
            key = str(ev.get("key") or "")
            if key not in cl["items"]:
                cl["order"].append(key)
            prev = cl["items"].get(key, {})
            cl["items"][key] = {
                "key": key,
                "label": str(ev.get("label") or prev.get("label") or key),
                "status": str(ev.get("status") or prev.get("status") or "PENDING").upper(),
                "elapsed_s": ev.get("elapsed_s", prev.get("elapsed_s")),
                "detail": str(ev.get("detail") if ev.get("detail") is not None else prev.get("detail", "")),
                "hazards": ev.get("hazards", prev.get("hazards")),
                "errors": ev.get("errors", prev.get("errors")),
            }
            return p

        if kind == "finish":
            self.finished = True
            self.ok = bool(ev.get("ok", True))
            self.finish_summary = str(ev.get("summary") or "")
            term_state = "DONE" if self.ok else "FAILED"
            for h in self.headers.values():
                h["state"] = term_state
                if ev.get("elapsed_s") is not None:
                    h["elapsed_s"] = float(ev["elapsed_s"])
                if self.finish_summary:
                    h["subtitle"] = self.finish_summary
            for st in self.streams.values():
                cur_st = str(st.get("state") or "").upper()
                if self.ok:
                    if cur_st in ("RUNNING", "RUN", "LIVE", ""):
                        st["state"] = "PASS"
                else:
                    if cur_st not in ("IDLE", "PASS"):
                        st["state"] = "FAILED"
            return "*"

        return None


# ============================================================================
# 5 Synchronized Resize-Safe Widget Renderers
# ============================================================================

def render_telemetry_bar(
    board_state: BoardState,
    *,
    pane_id: str = "header",
    title: str = "Sparkles Telemetry",
    width: int = 120,
    height: int = 4,
) -> str:
    """Widget 1: Top telemetry bar with state pill, GB10 HW stats, progress, KPIs, sparkline."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)

    hdr = board_state.headers.get(pane_id) or {
        "title": board_state.title or title,
        "state": "FAILED" if board_state.ok is False else ("DONE" if board_state.finished else "RUNNING"),
        "done": None,
        "total": None,
        "elapsed_s": 0.0,
        "eta_s": None,
        "kpis": [],
        "spark": [],
        "subtitle": board_state.finish_summary,
    }
    hw = board_state.hw

    st_name = str(hdr.get("state") or "RUNNING").upper()
    pill = make_pill(st_name)
    headline = str(hdr.get("title") or title)

    done = hdr.get("done")
    total = hdr.get("total")
    elapsed_s = float(hdr.get("elapsed_s") or 0.0)
    eta_s = hdr.get("eta_s")

    prog_parts: list[str] = []
    if done is not None and total is not None and total > 0:
        pct = 100.0 * min(done, total) / total
        prog_parts.append(f"{done}/{total} ({pct:3.0f}%)")
    elif done is not None:
        prog_parts.append(f"{done}")
    prog_parts.append(f"t={format_duration(elapsed_s)}")
    if eta_s is not None and st_name not in ("DONE", "PASS", "FAILED", "FAIL"):
        prog_parts.append(f"eta={format_duration(eta_s)}")
    prog_s = " · ".join(prog_parts)

    if st_name in ("FAILED", "FAIL", "ERROR"):
        brand = f"{bg(127, 29, 29)}{fg(254, 226, 226)}{BOLD} SPARKLES {RESET}"
        title_col = C_RED
    else:
        brand = f"{bg(38, 44, 58)}{C_GOLD}{BOLD} SPARKLES {RESET}"
        title_col = C_CYAN

    if usable_w >= 46:
        line1 = f"{brand} {title_col}{BOLD}{headline}{RESET}  {pill}  {C_TEXT}{prog_s}{RESET}"
    elif usable_w >= 26:
        short_h = headline[: max(4, usable_w - len(st_name) - len(prog_s) - 6)]
        line1 = f"{pill} {title_col}{BOLD}{short_h}{RESET} {C_MUTED}{prog_s}{RESET}"
    else:
        line1 = f"{pill} {title_col}{headline}{RESET}"

    lines = [line1]

    if h >= 2:
        hw_parts: list[str] = []
        if hw.get("util_pct") is not None:
            hw_parts.append(f"GPU {hw['util_pct']:.0f}%")
        if hw.get("temp_c") is not None:
            hw_parts.append(f"{hw['temp_c']:.0f}C")
        if hw.get("power_w") is not None:
            hw_parts.append(f"{hw['power_w']:.0f}W")
        if hw.get("uma_total_gib"):
            u_used = float(hw.get("uma_used_gib") or 0.0)
            u_tot = float(hw.get("uma_total_gib") or 0.0)
            u_avail = float(hw.get("uma_avail_gib") or 0.0)
            if usable_w >= 64:
                hw_parts.append(f"UMA {u_used:.1f}/{u_tot:.0f}G (free {u_avail:.1f}G)")
            else:
                hw_parts.append(f"UMA {u_used:.0f}/{u_tot:.0f}G")
        if hw.get("lock_status"):
            l_st = str(hw["lock_status"])
            hw_parts.append(f"lock:{l_st}")
        hw_str = " · ".join(hw_parts) if hw_parts else "GB10 telemetry pending"

        kpi_chips: list[str] = []
        for item in hdr.get("kpis") or []:
            lbl = str(item.get("label") or "")
            val = str(item.get("value") or "")
            col = COLOR_MAP.get(str(item.get("color") or "").lower(), C_GOLD)
            kpi_chips.append(f"{C_MUTED}{lbl}:{RESET}{col}{BOLD}{val}{RESET}")
        kpi_str = "  ".join(kpi_chips)

        if kpi_str and usable_w >= 54:
            line2 = f"{C_CYAN}{hw_str}{RESET}  {C_RULE}|{RESET}  {kpi_str}"
        elif kpi_str:
            line2 = kpi_str
        else:
            line2 = f"{C_CYAN}{hw_str}{RESET}"
        lines.append(line2)

    if h >= 3:
        sub = str(hdr.get("subtitle") or "")
        spark_vals = hdr.get("spark") or []
        sub_col = C_RED if st_name in ("FAILED", "FAIL", "ERROR") else C_MUTED
        prefix = f"{sub_col}{sub}{RESET}  " if sub else ""
        pref_vis = len(strip_ansi(prefix))
        rem_w = max(0, min(40, usable_w - pref_vis))
        if spark_vals and rem_w >= 4:
            sp = make_sparkline(spark_vals, rem_w)
            line3 = f"{prefix}{C_GOLD}{sp}{RESET}"
        elif sub:
            line3 = f"{sub_col}{sub}{RESET}"
        else:
            line3 = f"{C_RULE}{'─' * usable_w}{RESET}"
        lines.append(line3)

    if h >= 4:
        lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")

    return _pack_synchronized_frame(lines, w, h)


def _scoreboard_display_badge(badge: str) -> str:
    b = str(badge or "").upper()
    if b == "PENDING":
        return "PEND"
    return b


def _scoreboard_col_min_width(key: str, vals: list[str]) -> int:
    kl = key.lower()
    min_w = len(key)
    if kl in ("agg", "tps", "tok/s", "peak") or any(v.endswith("t/s") for v in vals):
        min_w = max(min_w, 6)
    elif kl in ("ok", "done", "tests", "pass") or any("/" in v for v in vals):
        min_w = max(min_w, 5)
    elif kl in ("scale", "speedup") or any(v.endswith("x") for v in vals):
        min_w = max(min_w, 5)
    elif kl in ("tools", "turns"):
        min_w = max(min_w, 5)
    return min_w


def render_scoreboard(
    board_state: BoardState,
    *,
    pane_id: str = "scores",
    title: str = "Scoreboard",
    width: int = 60,
    height: int = 16,
) -> str:
    """Widget 2: Fixed-width tabular scoreboard with adaptive progress bars & zero layout shift."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)

    sb = board_state.scoreboards.get(pane_id) or {"rows": {}, "order": []}
    rows_map: dict[str, dict[str, Any]] = sb["rows"]
    ordered_rows = [rows_map[k] for k in sb["order"] if k in rows_map]

    # Sort if explicit ranks or sort_keys are present
    if any(r.get("rank") is not None for r in ordered_rows):
        ordered_rows.sort(key=lambda r: (r["rank"] if r.get("rank") is not None else 999999))
    elif any(r.get("sort_key") is not None for r in ordered_rows):
        ordered_rows.sort(
            key=lambda r: -(float(r["sort_key"])) if r.get("sort_key") is not None else 1e18
        )

    n_rows = len(ordered_rows)
    n_pass = sum(1 for r in ordered_rows if str(r.get("badge") or "").upper() in ("PASS", "PARETO", "CHAMP", "DONE"))
    n_fail = sum(1 for r in ordered_rows if str(r.get("badge") or "").upper() in ("FAIL", "FAILED", "REJ", "ERROR"))

    summary = f"{n_rows}r"
    if usable_w >= 34:
        summary = f"{n_rows} rows · {n_pass} ok · {n_fail} rej"
    line1 = f"{C_CYAN}{BOLD}{title}{RESET}  {C_MUTED}{summary}{RESET}"
    header_lines = [line1]
    if h >= 3:
        header_lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")

    body_rows = max(0, h - len(header_lines))
    body_lines: list[str] = []

    if not ordered_rows and body_rows > 0:
        body_lines.append(f"{C_MUTED}Waiting for rows...{RESET}")
    elif body_rows > 0:
        # Collect ordered union of dict metric keys across all rows for zero-shift alignment
        metric_keys: list[str] = []
        seen_keys: set[str] = set()
        for r in ordered_rows:
            m = r.get("metrics")
            if isinstance(m, dict):
                for k in m.keys():
                    ks = str(k)
                    if ks not in seen_keys:
                        seen_keys.add(ks)
                        metric_keys.append(ks)

        has_rank = any(r.get("rank") is not None for r in ordered_rows)
        rank_w = 4 if has_rank else 0

        disp_badges = [_scoreboard_display_badge(str(r.get("badge") or "")) for r in ordered_rows]
        has_badge = any(bool(b) for b in disp_badges)
        if has_badge:
            max_b = max(len(b) for b in disp_badges)
            badge_w = 6 if (max_b > 4 and usable_w >= 34) else 4
        else:
            badge_w = 0

        raw_max_lbl = max((len(str(r.get("label") or r.get("key") or "")) for r in ordered_rows), default=6)
        lbl_cap = 16 if usable_w >= 68 else (10 if usable_w >= 40 else 8)
        lbl_floor = 8 if usable_w >= 40 else 6
        lbl_w = min(lbl_cap, max(lbl_floor, raw_max_lbl))

        has_prog = any(r.get("progress") is not None for r in ordered_rows)

        col_widths: dict[str, int] = {}
        for k in metric_keys:
            vals = [
                str(r["metrics"].get(k, ""))
                for r in ordered_rows
                if isinstance(r.get("metrics"), dict)
            ]
            col_widths[k] = max(_scoreboard_col_min_width(k, vals), max((len(v) for v in vals), default=0))

        prefix_w = rank_w + (badge_w + 1 if badge_w else 0) + lbl_w

        # Choose the widest crisp (bar_w, show_pct, col_gap) that fits ALL metric columns cleanly
        bar_w = 0
        show_pct = False
        col_gap = 1
        selected_keys = list(metric_keys)

        if has_prog:
            candidates = (
                [(8, True, 2), (8, False, 2), (6, False, 2), (6, False, 1), (4, False, 1), (0, False, 1)]
                if usable_w >= 68
                else [(8, False, 2), (6, False, 2), (6, False, 1), (4, False, 1), (0, False, 1)]
            )
        else:
            candidates = [(0, False, 2), (0, False, 1)]

        fit_found = False
        for cand_bar, cand_pct, cand_gap in candidates:
            prog_w = (1 + cand_bar + (5 if cand_pct else 0)) if cand_bar > 0 else 0
            if metric_keys:
                m_w = sum(col_widths[k] for k in metric_keys) + cand_gap * (len(metric_keys) - 1)
                total_w = prefix_w + prog_w + cand_gap + m_w
            else:
                total_w = prefix_w + prog_w
            if total_w <= usable_w:
                bar_w = cand_bar
                show_pct = cand_pct
                col_gap = cand_gap
                fit_found = True
                break

        if not fit_found and metric_keys:
            # Drop trailing columns cleanly at column boundaries so no token ever clips mid-word
            bar_w = 0
            show_pct = False
            col_gap = 1
            selected_keys = []
            used = prefix_w
            for k in metric_keys:
                cw = col_widths[k]
                if used + 1 + cw <= usable_w:
                    selected_keys.append(k)
                    used += 1 + cw
                else:
                    break
        elif not fit_found and not metric_keys and has_prog:
            rem_bar = usable_w - prefix_w - 1
            bar_w = max(0, min(6, rem_bar))

        # Emit fixed-width column header row when tabular dict metrics are present
        show_col_hdr = bool(selected_keys) and body_rows >= 2 and usable_w >= 30
        if show_col_hdr:
            is_wave_tbl = all(
                "vibe" in str(r.get("label") or "").lower()
                or bool(re.match(r"^\d+x\b", str(r.get("label") or "")))
                for r in ordered_rows
            )
            lbl_hdr = "WAVE" if is_wave_tbl else "ITEM"
            hdr_parts: list[str] = []
            if has_rank:
                hdr_parts.append(f"{'#':<4s}")
            if badge_w:
                hdr_parts.append(f"{'ST':<{badge_w}s} ")
            hdr_parts.append(f"{lbl_hdr:<{lbl_w}s}")
            if bar_w > 0:
                prog_hdr_w = bar_w + (5 if show_pct else 0)
                hdr_parts.append(f" {'PROG':<{prog_hdr_w}s}")
            gap_s = " " * col_gap
            m_hdr = gap_s.join(f"{k.upper():>{col_widths[k]}s}" for k in selected_keys)
            hdr_line = "".join(hdr_parts) + gap_s + m_hdr
            body_lines.append(f"{C_MUTED}{hdr_line}{RESET}")

        data_slots = max(0, body_rows - len(body_lines))
        for r in ordered_rows[:data_slots]:
            badge = str(r.get("badge") or "").upper()
            disp_b = _scoreboard_display_badge(badge)
            rank = r.get("rank")
            hl = bool(r.get("highlight"))
            lbl = str(r.get("label") or r.get("key") or "")
            prog = r.get("progress")
            metrics = r.get("metrics")

            row_parts: list[str] = []
            if has_rank:
                rank_s = f"#{int(rank):<2d} " if rank is not None else "    "
                row_parts.append(f"{C_MUTED}{rank_s}{RESET}")

            if badge_w:
                if badge in ("PASS", "PARETO", "CHAMP", "DONE"):
                    b_col = C_GREEN if badge != "PARETO" else C_PURPLE
                    b_txt = f"{b_col}{BOLD}{disp_b[:badge_w]:<{badge_w}s}{RESET}"
                elif badge in ("FAIL", "FAILED", "REJ", "ERROR", "ERR"):
                    b_col = C_RED if badge != "REJ" else C_AMBER
                    b_txt = f"{b_col}{BOLD}{disp_b[:badge_w]:<{badge_w}s}{RESET}"
                elif badge in ("BASE", "RUN"):
                    b_col = C_CYAN if badge == "BASE" else C_AMBER
                    b_txt = f"{b_col}{BOLD}{disp_b[:badge_w]:<{badge_w}s}{RESET}"
                elif disp_b:
                    b_txt = f"{C_MUTED}{disp_b[:badge_w]:<{badge_w}s}{RESET}"
                else:
                    b_txt = " " * badge_w
                row_parts.append(b_txt + " ")

            lbl_col = C_GOLD if hl else C_TEXT
            row_parts.append(f"{lbl_col}{lbl[:lbl_w]:<{lbl_w}s}{RESET}")

            if bar_w > 0:
                if prog is not None:
                    f_p = max(0.0, min(1.0, float(prog)))
                    filled = int(round(f_p * bar_w))
                    empty = bar_w - filled
                    p_col = C_GREEN if f_p >= 0.99 else C_CYAN
                    bar_s = f"{p_col}{'█' * filled}{RESET}" if filled > 0 else ""
                    if empty > 0:
                        bar_s += f"{C_RULE}{'░' * empty}{RESET}"
                    pct_s = f" {f_p * 100:3.0f}%" if show_pct else ""
                    row_parts.append(f" {bar_s}{pct_s}")
                else:
                    row_parts.append(" " * (1 + bar_w + (5 if show_pct else 0)))

            gap_s = " " * col_gap
            if selected_keys:
                m_dict = metrics if isinstance(metrics, dict) else {}
                cells: list[str] = []
                for k in selected_keys:
                    cw = col_widths[k]
                    raw_v = str(m_dict.get(k, "--"))
                    v_fmt = f"{raw_v[:cw]:>{cw}s}"
                    if raw_v in ("--", "", "0t/s"):
                        cells.append(f"{C_MUTED}{v_fmt}{RESET}")
                    elif hl:
                        cells.append(f"{C_GOLD}{v_fmt}{RESET}")
                    else:
                        cells.append(f"{C_TEXT}{v_fmt}{RESET}")
                row_parts.append(gap_s + gap_s.join(cells))
            elif isinstance(metrics, list) and metrics:
                m_str = " ".join(str(x) for x in metrics)
                row_parts.append(f" {C_MUTED}{m_str}{RESET}")

            body_lines.append("".join(row_parts))

        if len(ordered_rows) > data_slots and data_slots >= 2:
            body_lines[-1] = f"{C_MUTED}... +{len(ordered_rows) - data_slots + 1} more rows{RESET}"

    return _pack_synchronized_frame(header_lines + body_lines, w, h)


def render_bar_chart(
    board_state: BoardState,
    *,
    pane_id: str = "bars",
    title: str = "Bar Chart",
    width: int = 56,
    height: int = 16,
) -> str:
    """Widget 3: Crisp solid horizontal bar chart with right-aligned fixed-width labels."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)

    bc = board_state.bar_charts.get(pane_id) or {"bars": {}, "order": [], "max_value": None, "unit": "", "subtitle": ""}
    bars_map: dict[str, dict[str, Any]] = bc["bars"]
    items = [bars_map[k] for k in bc["order"] if k in bars_map]
    unit = str(bc.get("unit") or "")

    if items:
        vals = [float(it["value"]) for it in items]
        vmax = max(vals)
        vmean = sum(vals) / len(vals)
        scale_max = float(bc["max_value"]) if bc.get("max_value") else max(vmax, 1e-9)
        use_int = vmax >= 50.0 or scale_max >= 50.0
        if usable_w >= 44:
            if use_int:
                stats = f"{len(items)} · avg {vmean:.0f} · max {vmax:.0f}{unit}"
            else:
                stats = f"{len(items)} items · mean {vmean:.2f} · max {vmax:.2f}{unit}"
        else:
            if use_int:
                stats = f"{len(items)} · max {vmax:.0f}{unit}"
            else:
                stats = f"{len(items)} · max {vmax:.1f}{unit}"
    else:
        vmax = 0.0
        scale_max = 1.0
        use_int = False
        stats = "0 items"

    line1 = f"{C_PURPLE}{BOLD}{title}{RESET}  {C_MUTED}{stats}{RESET}"
    header_lines = [line1]
    if h >= 3:
        header_lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")

    body_rows = max(0, h - len(header_lines))
    body_lines: list[str] = []

    if not items and body_rows > 0:
        body_lines.append(f"{C_MUTED}Waiting for bar data...{RESET}")
    elif body_rows > 0:
        # Downsample evenly if items exceed available vertical rows (e.g., 40 layers in 12 rows)
        sampled = items
        truncated_note = ""
        if len(items) > body_rows:
            avail = max(1, body_rows - 1) if body_rows >= 3 else body_rows
            if avail == 1:
                sampled = [items[0]]
            else:
                idxs = [int(round(i * (len(items) - 1) / (avail - 1))) for i in range(avail)]
                seen: set[int] = set()
                sampled = []
                for idx in idxs:
                    if idx not in seen:
                        seen.add(idx)
                        sampled.append(items[idx])
            if body_rows >= 3:
                truncated_note = f"{C_MUTED}sampled {len(sampled)}/{len(items)} items (resize taller to expand){RESET}"

        def _fmt_val(v: float) -> str:
            if use_int:
                return f"{v:.0f}{unit}"
            return f"{v:.2f}{unit}" if abs(v) < 100 else f"{v:.0f}{unit}"

        max_lbl = min(12, max(3, max(len(str(it["label"])) for it in items)))
        val_strs = [_fmt_val(float(it["value"])) for it in sampled]
        scale_val_s = _fmt_val(scale_max)
        val_w = max(len(scale_val_s), max((len(s) for s in val_strs), default=4))

        tags = [str(it.get("tag") or "") for it in sampled]
        raw_max_tag = max((len(str(it.get("tag") or "")) for it in items), default=0)
        max_tag = max(5, raw_max_tag) if raw_max_tag > 0 else 0
        show_tag = max_tag > 0 and (usable_w - max_lbl - val_w - max_tag - 3 >= 6)
        if show_tag:
            bar_w = max(4, usable_w - max_lbl - val_w - max_tag - 3)
        else:
            bar_w = max(4, usable_w - max_lbl - val_w - 2)

        for it, val_s, tag in zip(sampled, val_strs, tags):
            lbl = str(it["label"])[:max_lbl]
            val = float(it["value"])
            frac = max(0.0, min(1.0, val / max(scale_max, 1e-9)))
            col_name = str(it.get("color") or "").lower()
            if col_name in COLOR_MAP:
                bar_col = COLOR_MAP[col_name]
            elif tag:
                bar_col = C_GOLD
            elif frac >= 0.70:
                bar_col = C_GREEN
            elif frac >= 0.35:
                bar_col = C_CYAN
            else:
                bar_col = C_MUTED

            filled = 0 if val <= 0.0 else min(bar_w, max(1, int(round(frac * bar_w))))
            empty = bar_w - filled
            bar_parts = ""
            if filled > 0:
                bar_parts += f"{bar_col}{'█' * filled}{RESET}"
            if empty > 0:
                bar_parts += f"{C_RULE}{'░' * empty}{RESET}"

            val_col = C_TEXT if val > 0.0 else C_MUTED
            val_fmt = f"{val_col}{val_s:>{val_w}s}{RESET}"
            if show_tag:
                t_col = C_MUTED if tag in ("", "PEND") else C_GOLD
                tag_s = f" {t_col}{tag:>{max_tag}s}{RESET}"
            else:
                tag_s = ""

            body_lines.append(
                f"{C_TEXT}{lbl:<{max_lbl}s}{RESET} {bar_parts} {val_fmt}{tag_s}"
            )
        if truncated_note and len(body_lines) < body_rows:
            body_lines.append(truncated_note)

    return _pack_synchronized_frame(header_lines + body_lines, w, h)


def wrap_stream_segments(segments: list[tuple[str, str]], width: int, max_lines: int) -> list[str]:
    """Word-boundary wrap `(kind, text)` segments to `width` and return the bottom `max_lines`."""
    if width < 2 or max_lines < 1:
        return []
    raw_lines: list[tuple[str, str]] = []
    for kind, text in segments:
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                raw_lines.append((kind, ""))
                continue
            if ch == "\t":
                ch = "  "
            for sub in ch:
                if not raw_lines:
                    raw_lines.append((kind, sub))
                    continue
                cur_k, cur_s = raw_lines[-1]
                if cur_k != kind:
                    if cur_s == "":
                        raw_lines[-1] = (kind, sub)
                    else:
                        raw_lines.append((kind, sub))
                    continue
                if len(cur_s) >= width:
                    sp = cur_s.rfind(" ")
                    if sp > width // 2 and sub != " ":
                        raw_lines[-1] = (cur_k, cur_s[:sp])
                        raw_lines.append((kind, cur_s[sp + 1 :] + sub))
                    else:
                        raw_lines.append((kind, "" if sub == " " else sub))
                else:
                    raw_lines[-1] = (cur_k, cur_s + sub)

    if len(raw_lines) > 1 and raw_lines[-1][1] == "":
        raw_lines.pop()

    visible = raw_lines[-max_lines:]
    out: list[str] = []
    for kind, chunk in visible:
        chunk = chunk[:width]
        if kind == "think":
            out.append(f"{C_THINK}{ITALIC}{chunk}{RESET}")
        elif kind == "label":
            out.append(f"{C_PURPLE}{BOLD}{chunk}{RESET}")
        elif kind == "tool":
            out.append(f"{C_CYAN}{BOLD}{chunk}{RESET}")
        elif kind == "ok":
            out.append(f"{C_GREEN}{chunk}{RESET}")
        elif kind == "warn":
            out.append(f"{C_AMBER}{chunk}{RESET}")
        elif kind == "err":
            out.append(f"{C_RED}{chunk}{RESET}")
        elif kind == "diff_base":
            out.append(f"{C_AMBER}{chunk}{RESET}")
        elif kind == "diff_cand":
            out.append(f"{C_GREEN}{chunk}{RESET}")
        else:
            out.append(f"{C_TEXT}{chunk}{RESET}")
    return out


def render_stream_pane(
    board_state: BoardState,
    *,
    pane_id: str = "stream",
    title: str = "Live Stream",
    width: int = 64,
    height: int = 16,
) -> str:
    """Widget 4: Word-wrapped live scrolling log / token stream / diff viewer with pinned header."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)

    st = board_state.streams.get(pane_id) or {"state": "RUNNING", "subtitle": "", "segments": []}
    state_name = str(st.get("state") or "RUNNING").upper()
    subtitle = str(st.get("subtitle") or "")
    pill = make_pill(state_name)

    pill_vis = len(strip_ansi(pill))
    rem = max(0, usable_w - pill_vis - 1)
    hdr_text = title[:rem]
    pad1 = max(1, usable_w - pill_vis - len(hdr_text)) if rem > 0 else 0
    if usable_w >= pill_vis + 4:
        line1 = f"{pill}{' ' * min(2, pad1)}{C_CYAN}{BOLD}{hdr_text}{RESET}"
    else:
        line1 = pill

    header_lines: list[str] = [line1]
    if h >= 4 and subtitle:
        header_lines.append(f"{C_MUTED}{subtitle[:usable_w]}{RESET}")
        if h >= 5:
            header_lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")
    elif h >= 3:
        header_lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")

    body_rows = max(0, h - len(header_lines))
    segs: list[tuple[str, str]] = st.get("segments") or []
    body_lines = wrap_stream_segments(segs, usable_w, body_rows) if segs else []
    if not body_lines and body_rows > 0:
        body_lines = [f"{C_MUTED}Waiting for stream events...{RESET}"]

    return _pack_synchronized_frame(header_lines + body_lines, w, h)


def render_checklist(
    board_state: BoardState,
    *,
    pane_id: str = "checks",
    title: str = "Checklist",
    width: int = 52,
    height: int = 16,
) -> str:
    """Widget 5: Stage checklist with live status badges, timings, and hazard/error counters."""
    w = max(2, int(width))
    h = max(1, int(height))
    usable_w = max(1, w - 1)

    cl = board_state.checklists.get(pane_id) or {"items": {}, "order": []}
    items_map: dict[str, dict[str, Any]] = cl["items"]
    items = [items_map[k] for k in cl["order"] if k in items_map]

    n_tot = len(items)
    n_pass = sum(1 for it in items if it["status"] == "PASS")
    n_fail = sum(1 for it in items if it["status"] == "FAIL")
    n_run = sum(1 for it in items if it["status"] == "RUN")
    tot_haz = sum(int(it["hazards"]) for it in items if it.get("hazards") is not None)
    tot_err = sum(int(it["errors"]) for it in items if it.get("errors") is not None)

    overall = "FAIL" if n_fail > 0 else ("RUN" if n_run > 0 else ("PASS" if n_tot > 0 and n_pass == n_tot else "PENDING"))
    pill = make_pill(overall)
    counts_s = f"{n_pass}/{n_tot}"
    if (tot_haz > 0 or tot_err > 0) and usable_w >= 34:
        counts_s += f" · haz:{tot_haz} err:{tot_err}"

    line1 = f"{pill} {C_CYAN}{BOLD}{title}{RESET}  {C_MUTED}{counts_s}{RESET}"
    header_lines = [line1]
    if h >= 3:
        header_lines.append(f"{C_RULE}{'─' * usable_w}{RESET}")

    body_rows = max(0, h - len(header_lines))
    body_lines: list[str] = []

    if not items and body_rows > 0:
        body_lines.append(f"{C_MUTED}No stages registered yet...{RESET}")
    else:
        for it in items[:body_rows]:
            st = str(it["status"]).upper()
            lbl = str(it["label"])
            el = it.get("elapsed_s")
            haz = it.get("hazards")
            err = it.get("errors")
            det = str(it.get("detail") or "")

            if st == "PASS":
                st_s = f"{C_GREEN}{BOLD}PASS{RESET}"
            elif st == "FAIL":
                st_s = f"{C_RED}{BOLD}FAIL{RESET}"
            elif st == "RUN":
                st_s = f"{C_AMBER}{BOLD}RUN {RESET}"
            elif st == "SKIP":
                st_s = f"{C_MUTED}SKIP{RESET}"
            else:
                st_s = f"{C_MUTED}PEND{RESET}"

            el_s = f" {C_MUTED}{format_duration(el):>5s}{RESET}" if el is not None else ""
            cnt_parts: list[str] = []
            if haz is not None:
                c = C_RED if int(haz) > 0 else C_GREEN
                cnt_parts.append(f"{c}h:{int(haz)}{RESET}")
            if err is not None:
                c = C_RED if int(err) > 0 else C_GREEN
                cnt_parts.append(f"{c}e:{int(err)}{RESET}")
            cnt_s = (" " + " ".join(cnt_parts)) if cnt_parts else ""
            det_s = f" {C_MUTED}{det}{RESET}" if (det and usable_w >= 36) else ""
            lbl_w = min(20, max(8, usable_w // 2))
            body_lines.append(f"{st_s} {C_TEXT}{lbl[:lbl_w]:<{lbl_w}s}{RESET}{el_s}{cnt_s}{det_s}")

        if len(items) > body_rows and body_rows >= 2:
            body_lines[-1] = f"{C_MUTED}... +{len(items) - body_rows + 1} more stages{RESET}"

    return _pack_synchronized_frame(header_lines + body_lines, w, h)


WIDGET_RENDERERS: dict[str, Callable[..., str]] = {
    "telemetry_bar": render_telemetry_bar,
    "scoreboard": render_scoreboard,
    "bar_chart": render_bar_chart,
    "stream_pane": render_stream_pane,
    "checklist": render_checklist,
}


def render_widget(
    widget: str,
    board_state: BoardState,
    *,
    pane_id: str,
    title: str,
    width: int,
    height: int,
) -> str:
    fn = WIDGET_RENDERERS.get(widget)
    if fn is None:
        raise ValueError(f"No renderer registered for widget {widget!r}")
    return fn(board_state, pane_id=pane_id, title=title, width=width, height=height)


# ============================================================================
# RexBoardContext (Lifecycle Manager: 1-RPC Create, Sync Barrier, HW Poller, Teardown)
# ============================================================================

class RexBoardContext:
    """Context manager for a live native Rex board with automatic headless fallback.

    - Creates the multi-pane window in 1 atomic `session.new_window` RPC when `enabled=True`
      and Rex is live.
    - Synchronizes pane startup via atomic `go.flag.tmp -> go.flag`.
    - Polls GB10 live hardware telemetry in a background daemon thread.
    - Closes the board window and refocuses `overview` on clean exit (`ok=True`).
    - Preserves the window with a red `FAILED` banner on exception or `ok=False`.
    - When `enabled=False` or Rex is unavailable, still writes `board.jsonl` cleanly.
    """

    def __init__(
        self,
        name: str,
        *,
        preset: str = "eval",
        layout: LayoutNode | None = None,
        board_dir: str | Path | None = None,
        enabled: bool = True,
        session: str = DEFAULT_SESSION,
        title: str | None = None,
        focus: bool = True,
        keep_open_on_fail: bool = True,
        hold_on_finish_s: float = 0.0,
        hw_poll_s: float = 1.5,
        poll_hw: bool = True,
        query_gpu: bool = True,
        ready_timeout_s: float = 1.5,
        cwd: str | None = None,
    ) -> None:
        self.name = name
        self.preset = preset
        self.title = title or name
        self.layout_node = layout if layout is not None else build_preset_layout(preset, title=self.title)
        self.panes = collect_panes(self.layout_node)

        self._owns_temp_dir = board_dir is None
        if board_dir is None:
            self.board_dir = Path(tempfile.mkdtemp(prefix=f"rex_board_{re.sub(r'[^a-zA-Z0-9_-]', '_', name)}_"))
        else:
            self.board_dir = Path(board_dir)
            self.board_dir.mkdir(parents=True, exist_ok=True)

        self.board_jsonl = self.board_dir / "board.jsonl"
        self.enabled = bool(enabled)
        self.session = session or DEFAULT_SESSION
        self.focus = bool(focus)
        self.keep_open_on_fail = bool(keep_open_on_fail)
        self.hold_on_finish_s = max(0.0, float(hold_on_finish_s))
        self.hw_poll_s = max(0.25, float(hw_poll_s))
        self.poll_hw = bool(poll_hw)
        self.query_gpu = bool(query_gpu)
        self.ready_timeout_s = max(0.1, float(ready_timeout_s))
        self.cwd = cwd

        self.rex_active = False
        self.client: RexClient | None = None
        self.window_id: str = ""
        self.session_id: str = ""
        self.block_ids: list[str] = []
        self.emitter: BoardEmitter | None = None

        self._hw_stop = threading.Event()
        self._hw_thread: threading.Thread | None = None
        self._failed_reason: str | None = None

    def mark_failed(self, reason: str = "") -> None:
        self._failed_reason = reason or "Job failed"

    def _hw_loop(self) -> None:
        hw_state_path = self.board_dir / "hw_state.json"
        last_emit = 0.0
        while not self._hw_stop.is_set():
            snap = poll_gb10_telemetry(query_gpu=self.query_gpu)
            try:
                atomic_write_json(hw_state_path, snap)
            except OSError:
                pass
            now = time.monotonic()
            if self.emitter is not None and (now - last_emit >= max(1.5, self.hw_poll_s)):
                try:
                    self.emitter.emit_hw(snap)
                    last_emit = now
                except Exception:
                    pass
            self._hw_stop.wait(self.hw_poll_s)

    def __enter__(self) -> BoardEmitter:
        panes_meta = [{"id": p.id, "title": p.title, "widget": p.widget} for p in self.panes]
        layout_dict = serialize_layout(self.layout_node)
        meta_payload = {
            "name": self.name,
            "title": self.title,
            "preset": self.preset,
            "session": self.session,
            "panes": panes_meta,
            "layout": layout_dict,
            "board_jsonl": str(self.board_jsonl),
        }
        atomic_write_json(self.board_dir / "board_meta.json", meta_payload)

        # Clean stale flags if reusing an existing directory
        for flag_name in ("go.flag", "stop.flag"):
            fp = self.board_dir / flag_name
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass

        self.emitter = BoardEmitter(
            self.board_jsonl,
            title=self.title,
            preset=self.preset,
            panes=panes_meta,
            layout=layout_dict,
            write_meta=True,
        )
        self.emitter.emit_header(title=self.title, state="RUNNING")

        if self.enabled and rex_available():
            try:
                self.client = RexClient(session=self.session)
                compiled = compile_layout(self.layout_node, board_dir=self.board_dir, cwd=self.cwd)
                res = self.client.create_board_window(self.name, compiled, focus=self.focus)
                self.window_id = res["window_id"]
                self.session_id = res["session_id"]
                self.block_ids = res["block_ids"]
                self.rex_active = True

                # Wait briefly for panes to report ready, then release atomic go.flag barrier
                widget_panes = [p for p in self.panes if p.cmd is None]
                deadline = time.monotonic() + self.ready_timeout_s
                while time.monotonic() < deadline:
                    if all((self.board_dir / f"pane_{p.id}.ready").exists() for p in widget_panes):
                        break
                    time.sleep(0.02)
                atomic_write_text(self.board_dir / "go.flag", f"{time.monotonic():.6f}\n")
            except Exception as exc:
                print(f"[rex_board] Falling back to headless mode ({exc})", file=sys.stderr)
                self.rex_active = False

        if self.poll_hw:
            # Capture one immediate snapshot before starting background poller
            snap = poll_gb10_telemetry(query_gpu=self.query_gpu)
            try:
                atomic_write_json(self.board_dir / "hw_state.json", snap)
            except OSError:
                pass
            self.emitter.emit_hw(snap)
            self._hw_thread = threading.Thread(target=self._hw_loop, name="rex-board-hw", daemon=True)
            self._hw_thread.start()

        return self.emitter

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self._hw_stop.set()
        if self._hw_thread is not None:
            self._hw_thread.join(timeout=1.5)

        emitter = self.emitter
        ok = (
            exc_type is None
            and self._failed_reason is None
            and (emitter is None or emitter.ok)
        )

        if emitter is not None:
            if not ok:
                reason = self._failed_reason or (f"{exc_type.__name__}: {exc_val}" if exc_type else "Failed")
                emitter.emit_header(title=self.title, state="FAILED", subtitle=f"FAILED: {reason}")
                if exc_type is not None:
                    tb_tail = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))[-1500:]
                    emitter.emit_stream(f"\n[FAILED] {reason}\n{tb_tail}\n", kind="err", state="FAILED")
                else:
                    emitter.emit_stream(f"\n[FAILED] {reason}\n", kind="err", state="FAILED")
                if not emitter.finished:
                    emitter.finish(ok=False, summary=reason)
            elif not emitter.finished:
                emitter.finish(ok=True, summary="Complete")

        if self.rex_active and self.client is not None and self.window_id:
            if ok or not self.keep_open_on_fail:
                if ok and self.hold_on_finish_s > 0:
                    time.sleep(self.hold_on_finish_s)
                try:
                    atomic_write_text(self.board_dir / "stop.flag", "stop\n")
                except OSError:
                    pass
                time.sleep(0.08)
                self.client.close_board_window(
                    self.window_id,
                    session_id=self.session_id,
                    return_to_overview=True,
                )
            else:
                print(
                    f"[rex_board] Preserved FAILED board window {self.window_id} in Rex session '{self.session}' "
                    f"(inspect via: rex attach {self.session})",
                    file=sys.stderr,
                )
        return False


# ============================================================================
# Live Pane Worker Loop (`_pane` subcommand inside Rex terminal blocks)
# ============================================================================

def run_pane_loop(
    board_dir: str | Path,
    pane_id: str,
    widget: str,
    title: str,
) -> int:
    """Tail `<board_dir>/board.jsonl` and render a resize-safe synchronized widget pane."""
    bdir = Path(board_dir)
    events_path = bdir / "board.jsonl"
    hw_path = bdir / "hw_state.json"
    go_flag = bdir / "go.flag"
    stop_flag = bdir / "stop.flag"
    ready_flag = bdir / f"pane_{pane_id}.ready"

    state = BoardState(title=title)
    stop = False
    resized = [False]

    def _on_stop(_sig: int, _frm: Any) -> None:
        nonlocal stop
        stop = True

    def _on_winch(_sig: int, _frm: Any) -> None:
        resized[0] = True

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGHUP, _on_stop)
    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    default_sz = (120, 4) if widget == "telemetry_bar" else (56, 16)

    def _render() -> None:
        sz = shutil.get_terminal_size(default_sz)
        frame = render_widget(
            widget,
            state,
            pane_id=pane_id,
            title=title,
            width=sz.columns,
            height=sz.lines,
        )
        sys.stdout.write(frame)
        sys.stdout.flush()

    sys.stdout.write(ALT_SCREEN_ON + HIDE_CURSOR + CLEAR_HOME)
    sys.stdout.flush()

    try:
        atomic_write_text(ready_flag, "ready\n")
    except OSError:
        pass

    _render()
    last_sz = shutil.get_terminal_size(default_sz)

    # Synchronize on go.flag while staying responsive to resizes and stop signals
    try:
        while not stop and not stop_flag.exists() and not go_flag.exists():
            cur_sz = shutil.get_terminal_size(default_sz)
            if resized[0] or cur_sz != last_sz:
                resized[0] = False
                last_sz = cur_sz
                _render()
            time.sleep(0.02)

        offset = 0
        partial = ""
        last_render = 0.0
        last_hw_mtime = 0.0

        while not stop and not stop_flag.exists():
            dirty = False

            if events_path.is_file():
                try:
                    with events_path.open("r", encoding="utf-8", errors="replace") as f:
                        f.seek(offset)
                        chunk = f.read()
                        offset = f.tell()
                    if chunk:
                        buf = partial + chunk
                        lines = buf.splitlines(keepends=True)
                        partial = ""
                        for raw_ln in lines:
                            if not raw_ln.endswith("\n"):
                                partial = raw_ln
                                break
                            s = raw_ln.strip()
                            if not s:
                                continue
                            try:
                                ev = json.loads(s)
                            except json.JSONDecodeError:
                                continue
                            affected = state.apply(ev)
                            if affected in ("*", pane_id) or (widget == "telemetry_bar" and ev.get("ev") == "hw"):
                                dirty = True
                except OSError:
                    pass

            if widget == "telemetry_bar" and hw_path.is_file():
                try:
                    mt = hw_path.stat().st_mtime
                    if mt > last_hw_mtime:
                        hw_obj = json.loads(hw_path.read_text(encoding="utf-8"))
                        if isinstance(hw_obj, dict):
                            state.hw.update(hw_obj)
                            last_hw_mtime = mt
                            dirty = True
                except Exception:
                    pass

            cur_sz = shutil.get_terminal_size(default_sz)
            now = time.monotonic()
            if resized[0] or cur_sz != last_sz:
                resized[0] = False
                last_sz = cur_sz
                _render()
                last_render = now
            elif dirty and (now - last_render >= 0.04 or state.finished):
                _render()
                last_render = now

            time.sleep(0.03)
    finally:
        sys.stdout.write(SHOW_CURSOR + ALT_SCREEN_OFF)
        sys.stdout.flush()
    return 0


# ============================================================================
# Deterministic Replay (`replay` subcommand)
# ============================================================================

def load_board_events(path: str | Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw_ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    return events


def _resolve_replay_layout(
    meta: dict[str, Any],
    *,
    fallback_preset: str = "eval",
    fallback_title: str = "",
) -> LayoutNode:
    """Reconstruct exact custom `LayoutNode` from `meta['layout']` or fall back to preset."""
    raw_layout = meta.get("layout")
    if isinstance(raw_layout, dict):
        try:
            return deserialize_layout(raw_layout)
        except Exception:
            pass
    preset = str(meta.get("preset") or fallback_preset or "eval")
    if preset not in VALID_PRESETS:
        preset = "eval"
    title = str(meta.get("title") or fallback_title)
    return build_preset_layout(preset, title=title)


def replay_board_headless(
    board_jsonl: str | Path,
    *,
    width: int = 100,
    height: int = 20,
) -> dict[str, Any]:
    """Deterministically replay a `board.jsonl` file purely in memory and render final frames."""
    events = load_board_events(board_jsonl)
    state = BoardState()
    for ev in events:
        state.apply(ev)

    reconstructed_layout: LayoutNode | None = None
    if isinstance(state.layout_meta, dict):
        try:
            reconstructed_layout = deserialize_layout(state.layout_meta)
        except Exception:
            reconstructed_layout = None

    if reconstructed_layout is not None:
        panes = [{"id": p.id, "title": p.title, "widget": p.widget} for p in collect_panes(reconstructed_layout)]
    elif state.panes_meta:
        panes = state.panes_meta
    else:
        layout = build_preset_layout(state.preset if state.preset in VALID_PRESETS else "eval", title=state.title)
        panes = [{"id": p.id, "title": p.title, "widget": p.widget} for p in collect_panes(layout)]

    frames: dict[str, str] = {}
    for p in panes:
        pid = str(p["id"])
        wname = str(p["widget"])
        if wname not in WIDGET_RENDERERS:
            continue
        ph = 4 if wname == "telemetry_bar" else height
        frames[pid] = render_widget(wname, state, pane_id=pid, title=str(p.get("title") or pid), width=width, height=ph)

    res: dict[str, Any] = {
        "board_jsonl": str(board_jsonl),
        "title": state.title,
        "preset": state.preset,
        "event_count": len(events),
        "finished": state.finished,
        "ok": state.ok,
        "summary": state.finish_summary,
        "panes": panes,
        "frames": frames,
    }
    if reconstructed_layout is not None:
        res["layout"] = serialize_layout(reconstructed_layout)
    return res


def replay_board_live(
    board_jsonl: str | Path,
    *,
    speed: float = 1.0,
    session: str = DEFAULT_SESSION,
    hold_s: float = 1.0,
) -> int:
    """Replay a recorded `board.jsonl` inside a native Rex window at `speed`x."""
    events = load_board_events(board_jsonl)
    if not events:
        print(f"[rex_board] No events found in {board_jsonl}", file=sys.stderr)
        return 1

    meta = next((e for e in events if e.get("ev") == "meta"), {})
    preset = str(meta.get("preset") or "eval")
    eff_preset = preset if preset in VALID_PRESETS else "eval"
    reconstructed_layout = _resolve_replay_layout(
        meta,
        fallback_preset=eff_preset,
        fallback_title=Path(board_jsonl).stem,
    )
    meta_title = str(meta.get("title") or "").strip()
    title = meta_title or Path(board_jsonl).stem
    window_name = meta_title or f"replay-{eff_preset}"
    spd = max(0.05, float(speed))

    with RexBoardContext(
        name=window_name,
        preset=eff_preset,
        layout=reconstructed_layout,
        enabled=True,
        session=session,
        title=title,
        poll_hw=False,
        hold_on_finish_s=hold_s,
    ) as emitter:
        t0 = time.monotonic()
        for ev in events:
            if ev.get("ev") == "meta":
                continue
            target_t = t0 + float(ev.get("t", 0.0)) / spd
            rem = target_t - time.monotonic()
            if rem > 0.002:
                time.sleep(rem)
            emitter.emit_raw(ev)
    return 0


# ============================================================================
# CLI Gate Runner (`run-gate` subcommand)
# ============================================================================

_SAN_ERR_RE = re.compile(r"ERROR SUMMARY:\s*(\d+)\s+error", re.IGNORECASE)
_SAN_RACE_RE = re.compile(r"Race reported|Hazard|ERROR SUMMARY:\s*[1-9]\d*", re.IGNORECASE)


def parse_gate_step(raw: str) -> tuple[str, str]:
    if ":" not in raw:
        raise ValueError(f"Gate step must be 'Label:command', got {raw!r}")
    label, cmd = raw.split(":", 1)
    label = label.strip()
    cmd = cmd.strip()
    if not label or not cmd:
        raise ValueError(f"Gate step label and command must be non-empty, got {raw!r}")
    return label, cmd


def run_gate(
    *,
    name: str,
    steps: list[tuple[str, str]],
    rex: bool = False,
    session: str = DEFAULT_SESSION,
    board_dir: str | Path | None = None,
    continue_on_fail: bool = False,
    hold_s: float = 0.0,
) -> int:
    """Execute sequential shell stages with a live `gate` board (`checklist` + `stream_pane`)."""
    all_ok = True
    failed_step = ""
    with RexBoardContext(
        name=name,
        preset="gate",
        board_dir=board_dir,
        enabled=rex,
        session=session,
        title=name,
        keep_open_on_fail=True,
        hold_on_finish_s=hold_s,
    ) as board:
        board.emit_header(title=name, state="RUNNING", done=0, total=len(steps))
        for idx, (lbl, _cmd) in enumerate(steps):
            board.emit_check(f"step_{idx}", "PENDING", label=lbl)

        done_count = 0
        pass_count = 0
        fail_count = 0
        for idx, (lbl, cmd) in enumerate(steps):
            key = f"step_{idx}"
            board.emit_check(key, "RUN", label=lbl, detail=cmd[:60])
            board.emit_stream(f"\n==> [{idx + 1}/{len(steps)}] {lbl}: {cmd}\n", kind="label", state="RUN", subtitle=lbl)
            t_s = time.monotonic()
            hazards = 0
            errors = 0

            child_env = os.environ.copy()
            child_env.pop(OSC7577_ENV_TOKEN, None)
            with subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=child_env,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    m_err = _SAN_ERR_RE.search(line)
                    if m_err:
                        errors = max(errors, int(m_err.group(1)))
                    elif _SAN_RACE_RE.search(line):
                        hazards += 1
                    ln_kind = "err" if ("error" in line.lower() or "fail" in line.lower()) else "text"
                    board.emit_stream(line, kind=ln_kind)
                rc = proc.wait()
            elapsed = time.monotonic() - t_s
            done_count += 1

            if rc == 0 and errors == 0:
                pass_count += 1
                board.emit_check(key, "PASS", label=lbl, elapsed_s=elapsed, hazards=hazards, errors=errors, detail="ok")
                board.emit_stream(f"[PASS] {lbl} ({elapsed:.2f}s)\n", kind="ok", state="PASS")
            else:
                all_ok = False
                fail_count += 1
                failed_step = f"{lbl} (rc={rc})"
                board.emit_check(
                    key,
                    "FAIL",
                    label=lbl,
                    elapsed_s=elapsed,
                    hazards=hazards,
                    errors=max(errors, 1 if rc != 0 else 0),
                    detail=f"rc={rc}",
                )
                board.emit_stream(f"[FAIL] {lbl} exited with rc={rc} ({elapsed:.2f}s)\n", kind="err", state="FAIL")

            board.emit_header(
                title=name,
                state="RUNNING" if all_ok else "FAILED",
                done=done_count,
                total=len(steps),
                spark=elapsed,
                kpis={"pass": pass_count, "fail": fail_count, "step": lbl[:16]},
            )
            if not all_ok and not continue_on_fail:
                for rem_i in range(idx + 1, len(steps)):
                    board.emit_check(f"step_{rem_i}", "SKIP", label=steps[rem_i][0], detail="skipped after fail")
                break

        if all_ok:
            board.finish(ok=True, summary=f"All {len(steps)} stages passed")
        else:
            board.finish(ok=False, summary=f"Failed at {failed_step}")

    return 0 if all_ok else 1


# ============================================================================
# CLI Entrypoint
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sparkles Composable Native Rex Live Board Framework")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    # Internal pane worker spawned inside Rex blocks
    p_pane = sub.add_parser("_pane", help="Internal Rex pane renderer loop")
    p_pane.add_argument("--board-dir", required=True)
    p_pane.add_argument("--pane-id", required=True)
    p_pane.add_argument("--widget", required=True, choices=sorted(WIDGET_RENDERERS))
    p_pane.add_argument("--title", default="")

    # Deterministic replay
    p_rep = sub.add_parser("replay", help="Deterministically replay a recorded board.jsonl")
    p_rep.add_argument("board_jsonl", help="Path to recorded board.jsonl")
    p_rep.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (live mode)")
    p_rep.add_argument("--headless", action="store_true", help="Replay in-memory without Rex and print JSON summary")
    p_rep.add_argument("--session", default=DEFAULT_SESSION, help="Rex session name")
    p_rep.add_argument("--hold", type=float, default=1.0, help="Seconds to hold finished replay window")
    p_rep.add_argument("--width", type=int, default=100)
    p_rep.add_argument("--height", type=int, default=20)

    # Sequential gate runner
    p_gate = sub.add_parser("run-gate", help="Run a multi-stage gate with live checklist + output stream")
    p_gate.add_argument("--name", default="Qualification Gate", help="Board & window title")
    p_gate.add_argument("--step", action="append", required=True, help="Stage spec 'Label:shell command' (repeatable)")
    p_gate.add_argument("--rex", action="store_true", help="Open native Rex board window")
    p_gate.add_argument("--rex-session", default=DEFAULT_SESSION, help="Rex session name")
    p_gate.add_argument("--board-dir", default=None, help="Directory for board.jsonl")
    p_gate.add_argument("--continue-on-fail", action="store_true", help="Continue running remaining steps after failure")
    p_gate.add_argument("--hold", type=float, default=0.0, help="Hold seconds after PASS before closing")

    args = ap.parse_args(argv)

    if args.subcmd == "_pane":
        return run_pane_loop(args.board_dir, args.pane_id, args.widget, args.title or args.pane_id)

    if args.subcmd == "replay":
        if args.headless or not rex_available():
            res = replay_board_headless(args.board_jsonl, width=args.width, height=args.height)
            summary = {k: v for k, v in res.items() if k != "frames"}
            summary["rendered_panes"] = sorted(res["frames"].keys())
            print(json.dumps(summary, indent=2))
            return 0
        osc = Osc7577Reporter(sys.stdout, strip_env=True)
        resume_argv = [os.path.abspath(sys.executable), os.path.abspath(__file__)] + (
            list(sys.argv[1:]) if argv is None else list(argv)
        )
        osc.report(resume_argv, cwd=os.getcwd())
        try:
            rc = replay_board_live(args.board_jsonl, speed=args.speed, session=args.session, hold_s=args.hold)
            osc.clear()
            return rc
        except KeyboardInterrupt:
            osc.clear()
            return 130

    if args.subcmd == "run-gate":
        parsed_steps = [parse_gate_step(s) for s in args.step]
        osc = Osc7577Reporter(sys.stdout, strip_env=True)
        resume_argv = [os.path.abspath(sys.executable), os.path.abspath(__file__)] + (
            list(sys.argv[1:]) if argv is None else list(argv)
        )
        osc.report(resume_argv, cwd=os.getcwd())
        try:
            rc = run_gate(
                name=args.name,
                steps=parsed_steps,
                rex=args.rex,
                session=args.rex_session,
                board_dir=args.board_dir,
                continue_on_fail=args.continue_on_fail,
                hold_s=args.hold,
            )
            osc.clear()
            return rc
        except KeyboardInterrupt:
            osc.clear()
            return 130

    return 2


if __name__ == "__main__":
    sys.exit(main())
