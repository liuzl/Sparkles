#!/usr/bin/env python3
"""Sparkles Mistral 5 Nano + Interactive Mistral Vibe TUI Rex Concurrency Scaling Demo.

Records and deterministically replays a live multi-wave Mistral Vibe coding-agent
concurrency scaling showcase (1x -> 2x -> 4x -> 8x -> 16x) in ONE native Rex window:

  ┌────────────────────────────────────────────────────────────────────────────┐
  │ TOP (11%): telemetry_bar (Sparkles · Mistral 5 Nano · GB10 · GPU/UMA)     │
  ├─────────────────────────┬────────────────────────┬────────────────────────┤
  │ LEFT (35%):             │ RIGHT (65%): 2x2 REAL MISTRAL VIBE TUI CLIs     │
  │  [1] Concurrency Waves  │ ┌────────────────────┐ ┌────────────────────┐   │
  │  [2] Throughput Chart   │ │ REAL `vibe` TUI #1 │ │ REAL `vibe` TUI #2 │   │
  │  [3] Compact Event Log  │ └────────────────────┘ └────────────────────┘   │
  │                         │ ┌────────────────────┐ ┌────────────────────┐   │
  │                         │ │ REAL `vibe` TUI #3 │ │ REAL `vibe` TUI #4 │   │
  │                         │ └────────────────────┘ └────────────────────┘   │
  └─────────────────────────┴────────────────────────┴────────────────────────┘

During recording:
  - Left panes + top bar emit live server & GB10 telemetry into `board.jsonl`.
  - Right 2x2 panes run real interactive `vibe` TUI CLIs inside synchronized PTY
    recorders, teeing raw ANSI frames into asciinema v2 `.cast` files
    (`vibe_0.cast` .. `vibe_3.cast`) locked to the exact same monotonic `t0`.
  - At 8x and 16x, 4 real interactive Vibe TUIs run live in the 2x2 grid while
    4 (at 8x) or 12 (at 16x) real headless Vibe coding agents run concurrently
    against Sparkles M5 Nano.
  - Every agent runs in an isolated temp `VIBE_HOME` (never touching `~/.vibe/`)
    and its own temp sandbox with ground-truth `unittest` verification.

During replay (zero GPU required):
  python3 tools/demo_m5_vibe_tui_rex.py replay <bundle_dir> --speed 1.5 --session sparkles --hold 30
  python3 tools/demo_m5_vibe_tui_rex.py replay <bundle_dir> --headless
"""

from __future__ import annotations

import argparse
import codecs
import fcntl
import json
import os
from pathlib import Path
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
import tty
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.demo_m5_vibe_rex import (
    AGENT_PROMPT_TEMPLATE,
    CODING_TASKS,
    CodingTask,
    WaveTelemetryPoller,
    _compact_one_line,
    _register_proc,
    _rmtree_force,
    _summarize_tool_effect,
    _terminate_proc,
    _unregister_proc,
    build_vibe_config_toml,
    cleanup_all,
    detect_vibe_version,
    http_json,
    launch_sparkles_server,
    parse_waves,
    run_silent_warmup,
    run_unittest_verify,
    sha256_file,
)
from tools.rex_board import (
    ALT_SCREEN_OFF,
    BOLD,
    C_CYAN,
    C_GOLD,
    C_GREEN,
    C_MUTED,
    C_PURPLE,
    C_RED,
    C_RULE,
    C_TEXT,
    CLEAR_HOME,
    DEFAULT_SESSION,
    DIM,
    Grid,
    H,
    HIDE_CURSOR,
    LayoutNode,
    Pane,
    RESET,
    RexBoardContext,
    SHOW_CURSOR,
    V,
    atomic_write_json,
    atomic_write_text,
    collect_panes,
    load_board_events,
    replay_board_headless,
    serialize_layout,
)


NUM_TUI_PANES = 4
SCRIPT_PATH = Path(__file__).resolve()

# Terminal query escape sequences that cause a live terminal emulator to reply on stdin.
# During live recording, Rex still receives these bytes directly so `vibe` auto-detects
# terminal capabilities cleanly; we scrub them ONLY from the persisted `.cast` stream so
# replay never triggers unsolicited query replies.
_TERM_QUERY_RE = re.compile(
    r"\x1b\[(?:0?c|>0?c|=0?c|6n|5n|\?6n|\?[0-9;]*\$p|[0-9;]*\$p)"
    r"|\x1b\](?:10|11|12|4;\d+);?\?(?:\x07|\x1b\\)"
    r"|\x1b\[\?u"
)


def scrub_terminal_queries(text: str) -> str:
    """Remove terminal-capability query sequences from recorded `.cast` output text."""
    return _TERM_QUERY_RE.sub("", text)


def format_tui_board_title(server_version: str, waves: list[int]) -> str:
    wave_span = f"{waves[0]}x→{waves[-1]}x"
    ver_short = re.sub(r"-\d+-g[0-9a-f]+$", "", (server_version or "v3.5.0").strip())
    return f"Sparkles {ver_short} · Mistral 5 Nano · Live Vibe TUIs ({wave_span})"


def build_tui_demo_layout(board_title: str, vibe_cmds: list[list[str]]) -> LayoutNode:
    """Build the shared Left-Condensed (35%) + Right 2x2 Real Vibe TUI Grid (65%) layout."""
    if len(vibe_cmds) != NUM_TUI_PANES:
        raise ValueError(f"Expected {NUM_TUI_PANES} vibe pane commands, got {len(vibe_cmds)}")
    return V(
        Pane("header", board_title, "telemetry_bar"),
        H(
            # Left split (35% width): ALL condensed metrics, scaling chart, and compact log
            V(
                Pane("scores", "Concurrency Waves", "scoreboard"),
                V(
                    Pane("bars", "Aggregate Throughput (tok/s)", "bar_chart"),
                    Pane("log", "Event Log", "stream_pane"),
                    ratio=0.45,
                ),
                ratio=0.34,
            ),
            # Right split (65% width): 2x2 REAL MISTRAL VIBE TUI CLIs
            Grid(
                2,
                2,
                [
                    Pane(f"vibe_{i}", f"Mistral Vibe TUI #{i + 1}", "command", cmd=vibe_cmds[i])
                    for i in range(NUM_TUI_PANES)
                ],
            ),
            ratio=0.35,
        ),
        ratio=0.11,
    )


def build_interactive_vibe_config_toml(
    *,
    api_base: str,
    model_name: str,
    alias: str = "sparkles-m5-nano",
) -> str:
    """Build isolated non-secret `config.toml` tuned for crisp interactive Vibe TUI sessions."""
    base = build_vibe_config_toml(api_base=api_base, model_name=model_name, alias=alias)
    return (
        'theme = "dark"\n'
        "disable_welcome_banner_animation = true\n"
        "disable_selection_animation = true\n"
        "enable_mouse_capture = false\n"
        "show_dangerous_directory_warning = false\n"
        + base
    )


def build_interactive_ui_startup_config(
    *,
    alias: str = "sparkles-m5-nano",
    display_name: str = "Mistral 5 Nano (Sparkles GB10)",
) -> dict[str, Any]:
    """Synthetic non-secret UI startup flags so interactive Vibe starts straight into the TUI."""
    return {
        "schemaVersion": 10,
        "theme": "dark",
        "disableWelcomeBannerAnimation": True,
        "disableSelectionAnimation": True,
        "autocopyToClipboard": False,
        "enableMouseCapture": False,
        "enableFileAutocomplete": False,
        "fileWatcherForAutocomplete": False,
        "cursorBlink": False,
        "showDangerousDirectoryWarning": False,
        "activeModel": alias,
        "activeModelDisplayName": display_name,
        "defaultAgent": "default",
        "defaultApprovalPolicy": "auto-approve",
        "narratorEnabled": False,
        "enableUpdateChecks": False,
    }


def provision_isolated_vibe_home(
    vibe_home: Path,
    *,
    api_base: str,
    model_name: str,
    interactive: bool,
) -> None:
    """Create a fresh isolated VIBE_HOME with zero credentials and zero `~/.vibe/` touches."""
    vibe_home.mkdir(parents=True, exist_ok=True)
    if interactive:
        cfg = build_interactive_vibe_config_toml(api_base=api_base, model_name=model_name)
        (vibe_home / "config.toml").write_text(cfg, encoding="utf-8")
        (vibe_home / "ui_startup_config.json").write_text(
            json.dumps(build_interactive_ui_startup_config(), indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        cfg = build_vibe_config_toml(api_base=api_base, model_name=model_name)
        (vibe_home / "config.toml").write_text(cfg, encoding="utf-8")


# ============================================================================
# Asciinema v2 `.cast` Writer & Reader
# ============================================================================

class CastWriter:
    """Thread-safe asciinema v2 `.cast` writer locked to a shared monotonic epoch `t0`."""

    def __init__(
        self,
        path: str | Path,
        *,
        width: int,
        height: int,
        t0_mono: float,
        title: str = "",
        timestamp: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0_mono = float(t0_mono)
        self._last_t = 0.0
        self._lock = threading.Lock()
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._fh = self.path.open("w", encoding="utf-8")
        header: dict[str, Any] = {
            "version": 2,
            "width": max(20, int(width)),
            "height": max(6, int(height)),
            "timestamp": int(time.time() if timestamp is None else timestamp),
            "env": {"TERM": "xterm-256color"},
        }
        if title:
            header["title"] = title
        self._fh.write(json.dumps(header, separators=(",", ":"), ensure_ascii=False) + "\n")
        self._fh.flush()

    def _next_dt(self, dt_override: float | None = None) -> float:
        raw = (time.monotonic() - self.t0_mono) if dt_override is None else float(dt_override)
        dt = max(self._last_t, max(0.0, raw))
        self._last_t = dt
        return round(dt, 4)

    def write_bytes(self, data: bytes, *, dt: float | None = None, scrub_queries: bool = True) -> None:
        if not data:
            return
        text = self._decoder.decode(data, final=False)
        if not text:
            return
        if scrub_queries:
            text = scrub_terminal_queries(text)
        if not text:
            return
        self.write_text(text, dt=dt, scrub_queries=False)

    def write_text(self, text: str, *, dt: float | None = None, scrub_queries: bool = False) -> None:
        if not text:
            return
        if scrub_queries:
            text = scrub_terminal_queries(text)
        if not text:
            return
        with self._lock:
            ts = self._next_dt(dt)
            self._fh.write(json.dumps([ts, "o", text], separators=(",", ":"), ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            tail = self._decoder.decode(b"", final=True)
            if tail:
                ts = self._next_dt()
                self._fh.write(json.dumps([ts, "o", tail], separators=(",", ":"), ensure_ascii=False) + "\n")
            self._fh.flush()
            self._fh.close()


def load_cast_file(path: str | Path) -> tuple[dict[str, Any], list[tuple[float, str, str]]]:
    """Parse an asciinema v2 `.cast` file into `(header, [(t, kind, data), ...])`."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines:
        raise ValueError(f"Empty cast file: {p}")
    header = json.loads(lines[0])
    if not isinstance(header, dict) or int(header.get("version") or 0) != 2:
        raise ValueError(f"Unsupported cast header in {p}: {header!r}")
    events: list[tuple[float, str, str]] = []
    for raw in lines[1:]:
        s = raw.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(row, list) and len(row) >= 3:
            events.append((float(row[0]), str(row[1]), str(row[2])))
    return header, events


# ============================================================================
# Vibe Interactive Session Journal Inspector (Completion + Tool/Turn Telemetry)
# ============================================================================

def inspect_vibe_session_state(vibe_home: Path) -> dict[str, Any]:
    """Read Vibe's unified session journal under `vibe_home` without touching `~/.vibe/`."""
    out: dict[str, Any] = {
        "session_found": False,
        "turn_completed": False,
        "session_idle": False,
        "tool_calls": 0,
        "turns": 0,
        "usage": {},
        "title": "",
    }
    unified = vibe_home / "logs" / "session" / "unified"
    if not unified.is_dir():
        return out

    sess_dirs = [d for d in unified.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if not sess_dirs:
        return out
    sess_dir = max(sess_dirs, key=lambda d: d.stat().st_mtime)
    out["session_found"] = True

    # 1. listing-summary.json is updated frequently with status + tokenUsage
    ls_path = sess_dir / "listing-summary.json"
    if ls_path.is_file():
        try:
            ls_data = json.loads(ls_path.read_text(encoding="utf-8", errors="replace"))
            sess = (ls_data.get("entry") or {}).get("session") or {}
            status_obj = sess.get("status") or {}
            out["session_idle"] = str(status_obj.get("type") or "").lower() == "idle"
            out["title"] = str(sess.get("title") or "")
            tu = sess.get("tokenUsage") or {}
            if isinstance(tu, dict) and tu:
                out["usage"] = {
                    "input_tokens": int(tu.get("inputTokens") or 0),
                    "output_tokens": int(tu.get("outputTokens") or 0),
                    "cached_input_tokens": int(tu.get("cachedInputTokens") or 0),
                    "total_tokens": int(tu.get("totalTokens") or 0),
                }
        except Exception:
            pass

    # 2. Latest generation projection-state.json has exact tool_calls & turn_outcomes
    gens_dir = sess_dir / "generations"
    if gens_dir.is_dir():
        gen_subs = sorted(d for d in gens_dir.iterdir() if d.is_dir())
        for gdir in reversed(gen_subs):
            proj_path = gdir / "projection-state.json"
            if not proj_path.is_file():
                continue
            try:
                proj = json.loads(proj_path.read_text(encoding="utf-8", errors="replace"))
                sess_api = proj.get("session_api") if isinstance(proj.get("session_api"), dict) else {}
                snap = proj.get("snapshot") if isinstance(proj.get("snapshot"), dict) else {}
                tcalls = sess_api.get("tool_calls") or proj.get("tool_calls")
                if isinstance(tcalls, dict):
                    out["tool_calls"] = max(out["tool_calls"], len(tcalls))
                toutcomes = sess_api.get("turn_outcomes") or proj.get("turn_outcomes")
                if isinstance(toutcomes, dict) and toutcomes:
                    out["turns"] = max(out["turns"], len(toutcomes))
                env_state = snap or proj.get("envelope") or proj.get("state") or proj
                latest_turn = env_state.get("latestTurn") if isinstance(env_state, dict) else None
                if isinstance(latest_turn, dict):
                    lt_status = str(latest_turn.get("status") or "").lower()
                    if lt_status in ("completed", "failed", "interrupted") or latest_turn.get("completedAt"):
                        out["turn_completed"] = True
                if not out["turn_completed"] and isinstance(toutcomes, dict):
                    for tv in toutcomes.values():
                        if isinstance(tv, dict) and (
                            tv.get("completedAt") or str(tv.get("status") or "").lower() == "completed"
                        ):
                            out["turn_completed"] = True
                            break
                break
            except Exception:
                continue

    # 3. Fallback: scan journal/*.jsonl for latestTurn.status == "completed"
    if not out["turn_completed"]:
        jdir = sess_dir / "journal"
        if jdir.is_dir():
            for jf in sorted(jdir.glob("*.jsonl"), reverse=True):
                try:
                    txt = jf.read_text(encoding="utf-8", errors="replace")
                    if '"status":"completed"' in txt and '"latestTurn"' in txt:
                        out["turn_completed"] = True
                        break
                except OSError:
                    continue

    return out


# ============================================================================
# Synchronized PTY Recorder Pane (`record-pane` subcommand)
# ============================================================================

def _get_tty_size(fd: int, default_cols: int = 80, default_rows: int = 24) -> tuple[int, int]:
    try:
        packed = fcntl.ioctl(fd, termios.TIOCGWINSZ, struct.pack("HHHH", 0, 0, 0, 0))
        rows, cols, _, _ = struct.unpack("HHHH", packed)
        if cols >= 20 and rows >= 6:
            return int(cols), int(rows)
    except Exception:
        pass
    sz = shutil.get_terminal_size((default_cols, default_rows))
    return max(20, int(sz.columns)), max(6, int(sz.lines))


def _set_pty_size(fd: int, cols: int, rows: int) -> None:
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", max(6, int(rows)), max(20, int(cols)), 0, 0))
    except Exception:
        pass


def _render_standby_screen(pane_idx: int, subtitle: str, cols: int, rows: int) -> str:
    slot_num = pane_idx + 1
    box_w = min(max(36, cols - 6), 54)
    inner = box_w - 2
    l1 = f"Mistral Vibe TUI · Slot {slot_num}"
    l2 = subtitle[:inner - 2]
    l3 = "Sparkles M5 Nano · GB10"
    top_pad = max(1, (rows - 6) // 2)
    left_pad = " " * max(0, (cols - box_w) // 2)
    lines = [CLEAR_HOME, HIDE_CURSOR, "\r\n" * top_pad]
    lines.append(f"{left_pad}{C_RULE}╭{'─' * inner}╮{RESET}\r\n")
    lines.append(f"{left_pad}{C_RULE}│{RESET} {C_CYAN}{BOLD}{l1:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n")
    lines.append(f"{left_pad}{C_RULE}│{RESET} {C_MUTED}{DIM}{l2:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n")
    lines.append(f"{left_pad}{C_RULE}│{RESET} {C_MUTED}{DIM}{l3:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n")
    lines.append(f"{left_pad}{C_RULE}╰{'─' * inner}╯{RESET}\r\n")
    return "".join(lines)


def _render_wave_banner(pane_idx: int, wave_n: int, slug: str, title: str, cols: int) -> str:
    usable = max(24, cols - 2)
    head = f"▶ Wave {wave_n}× · Mistral Vibe TUI #{pane_idx + 1} · {slug} ({title})"
    return (
        f"{ALT_SCREEN_OFF}{CLEAR_HOME}{SHOW_CURSOR}"
        f"{C_PURPLE}{BOLD}{head[:usable]}{RESET}\r\n"
        f"{C_RULE}{'─' * min(usable, 68)}{RESET}\r\n"
    )


def _render_wave_done_card(
    pane_idx: int,
    wave_n: int,
    slug: str,
    passed: bool,
    elapsed_s: float,
    tool_calls: int,
    next_wave: int | None,
    cols: int,
    rows: int,
) -> str:
    status_color = C_GREEN if passed else C_RED
    status_txt = "✓ PASS" if passed else "✗ FAIL"
    box_w = min(max(38, cols - 6), 58)
    inner = box_w - 2
    l1 = f"Wave {wave_n}× · Vibe TUI #{pane_idx + 1} · {slug}"
    l2 = f"{status_txt} · {elapsed_s:.1f}s · {tool_calls} tools"
    l3 = f"Ready for {next_wave}× wave..." if next_wave else "Demo complete"
    top_pad = max(1, (rows - 6) // 2)
    left_pad = " " * max(0, (cols - box_w) // 2)
    return "".join([
        ALT_SCREEN_OFF,
        CLEAR_HOME,
        HIDE_CURSOR,
        "\r\n" * top_pad,
        f"{left_pad}{C_RULE}╭{'─' * inner}╮{RESET}\r\n",
        f"{left_pad}{C_RULE}│{RESET} {C_TEXT}{BOLD}{l1[:inner - 2]:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n",
        f"{left_pad}{C_RULE}│{RESET} {status_color}{BOLD}{l2[:inner - 2]:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n",
        f"{left_pad}{C_RULE}│{RESET} {C_MUTED}{l3[:inner - 2]:<{inner - 2}s}{RESET} {C_RULE}│{RESET}\r\n",
        f"{left_pad}{C_RULE}╰{'─' * inner}╯{RESET}\r\n",
    ])


def _emit_to_live_and_cast(text: str, cast: CastWriter, *, record: bool = True) -> None:
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except Exception:
        pass
    if record:
        cast.write_text(text, scrub_queries=False)


def _run_mock_tui_job(
    job: dict[str, Any],
    pane_idx: int,
    cast: CastWriter,
    ctrl_dir: Path,
    cols: int,
    rows: int,
) -> dict[str, Any]:
    """Pure-CPU realistic simulated Mistral Vibe TUI animation for unit tests."""
    wave_n = int(job["wave_n"])
    agent_idx = int(job["agent_idx"])
    slug = str(job["slug"])
    title = str(job["title"])
    work_dir = Path(job["work_dir"])
    expected_sha = str(job["expected_test_sha"])
    mock_fix_py = str(job.get("mock_fix_py") or "")
    is_final_wave = bool(job.get("is_final_wave", False))
    next_wave = job.get("next_wave")
    live_path = ctrl_dir / f"slot_{pane_idx}_live.json"

    t0 = time.monotonic()
    frames = [
        (
            f"\x1b[?1049h{CLEAR_HOME}{SHOW_CURSOR}"
            f"{C_GOLD}{BOLD}Mistral Vibe v3.2.7{RESET}  {C_MUTED}Mistral 5 Nano (Sparkles GB10) [low] · auto approve{RESET}\r\n"
            f"{C_RULE}{'─' * min(cols - 2, 72)}{RESET}\r\n"
            f"{C_CYAN}> Fix all bugs in solution.py ({title}) and verify unittest passes.{RESET}\r\n\r\n"
            f"{C_MUTED}⠋ Thinking…{RESET}\r\n"
        ),
        f"{C_TEXT}  ● read_file solution.py & test_task.py [ok]{RESET}\r\n",
        f"{C_TEXT}  ● edit solution.py (fixed {slug}) [ok]{RESET}\r\n",
        f"{C_GREEN}  ● bash: python3 -m unittest test_task.py -> OK{RESET}\r\n\r\n"
        f"{C_TEXT}Fixed {title} in solution.py; all unit tests pass.{RESET}\r\n",
    ]
    tool_calls = 0
    for idx, chunk in enumerate(frames):
        _emit_to_live_and_cast(chunk, cast)
        if idx in (1, 2, 3):
            tool_calls += 1
            atomic_write_json(live_path, {"seq": job["seq"], "tool_calls": tool_calls})
        if idx == 2 and mock_fix_py:
            (work_dir / "solution.py").write_text(mock_fix_py, encoding="utf-8")
        time.sleep(0.08 + 0.03 * (pane_idx % 2))

    elapsed_s = time.monotonic() - t0
    passed, verify_msg = run_unittest_verify(work_dir, expected_sha)
    if not is_final_wave:
        card = _render_wave_done_card(pane_idx, wave_n, slug, passed, elapsed_s, tool_calls, next_wave, cols, rows)
        _emit_to_live_and_cast(card, cast)

    return {
        "agent_idx": agent_idx,
        "slug": slug,
        "title": title,
        "interactive": True,
        "pane_idx": pane_idx,
        "passed": passed,
        "verify_msg": verify_msg,
        "rc": 0,
        "vibe_outcome": "completed",
        "wall_s": round(elapsed_s, 2),
        "turns": 3,
        "tool_calls": tool_calls,
        "usage": {"input_tokens": 2100, "output_tokens": 310, "cached_input_tokens": 1700, "total_tokens": 2410},
        "summary": f"Fixed {title} in solution.py and verified unittest passes.",
        "stderr_tail": "",
    }


def _run_real_vibe_tui_job(
    job: dict[str, Any],
    pane_idx: int,
    cast: CastWriter,
    ctrl_dir: Path,
    cols: int,
    rows: int,
    stop_flag: Path,
) -> dict[str, Any]:
    """Launch real interactive `vibe` TUI in a child PTY, proxy to Rex, tee into `.cast`, and auto-exit cleanly."""
    wave_n = int(job["wave_n"])
    agent_idx = int(job["agent_idx"])
    slug = str(job["slug"])
    title = str(job["title"])
    work_dir = Path(job["work_dir"])
    vibe_home = Path(job["vibe_home"])
    expected_sha = str(job["expected_test_sha"])
    time_limit_s = float(job.get("time_limit_s", 90.0))
    cmd = [str(x) for x in job["cmd"]]
    is_final_wave = bool(job.get("is_final_wave", False))
    next_wave = job.get("next_wave")
    live_path = ctrl_dir / f"slot_{pane_idx}_live.json"

    # Wait on optional wave barrier file so all panes in a wave launch together
    barrier_file = job.get("barrier_file")
    if barrier_file:
        bf = Path(barrier_file)
        b_deadline = time.monotonic() + 30.0
        while not bf.exists() and not stop_flag.exists() and time.monotonic() < b_deadline:
            time.sleep(0.015)

    banner = _render_wave_banner(pane_idx, wave_n, slug, title, cols)
    _emit_to_live_and_cast(banner, cast)
    time.sleep(0.15)

    t0 = time.monotonic()
    master_fd, slave_fd = pty.openpty()
    _set_pty_size(slave_fd, cols, rows)

    env = os.environ.copy()
    env["VIBE_HOME"] = str(vibe_home)
    if job.get("env_path"):
        env["PATH"] = str(job["env_path"])
    env["TERM"] = env.get("TERM") or "xterm-256color"
    env["COLORTERM"] = "truecolor"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=str(work_dir),
        env=env,
        start_new_session=True,
    )
    os.close(slave_fd)

    stdin_is_tty = os.isatty(0)
    old_termios = None
    if stdin_is_tty:
        try:
            old_termios = termios.tcgetattr(0)
            tty.setraw(0)
        except Exception:
            old_termios = None

    resized = [False]

    def _on_winch(_sig: int, _frm: Any) -> None:
        resized[0] = True

    prev_winch = signal.getsignal(signal.SIGWINCH)
    try:
        signal.signal(signal.SIGWINCH, _on_winch)
    except Exception:
        pass

    last_pty_rx = t0
    last_journal_poll = 0.0
    last_unittest_poll = 0.0
    sol_path = work_dir / "solution.py"
    init_sol_mtime = sol_path.stat().st_mtime if sol_path.is_file() else 0.0
    last_sol_mtime = init_sol_mtime
    unittest_passed = False
    turn_completed_at: float | None = None
    last_reported_tools = 0
    exit_stage = 0  # 0=running, 1=sent first Ctrl-D, 2=sent second Ctrl-D, 3=sent SIGTERM
    exit_stage_at = 0.0
    recording_active = True
    last_session_state: dict[str, Any] = {}

    try:
        while True:
            now = time.monotonic()
            if resized[0]:
                resized[0] = False
                cols, rows = _get_tty_size(1, cols, rows)
                _set_pty_size(master_fd, cols, rows)

            # Drain PTY & proxy Rex stdin <-> child PTY
            watch_fds = [master_fd]
            if stdin_is_tty:
                watch_fds.append(0)
            try:
                rlist, _, _ = select.select(watch_fds, [], [], 0.08)
            except (InterruptedError, OSError):
                rlist = []

            if master_fd in rlist:
                try:
                    data = os.read(master_fd, 16384)
                except OSError:
                    data = b""
                if not data:
                    break
                last_pty_rx = time.monotonic()
                try:
                    os.write(1, data)
                except OSError:
                    pass
                if recording_active:
                    cast.write_bytes(data, scrub_queries=True)
                # If not running inside a real TTY (e.g. headless fallback), answer basic queries
                if not stdin_is_tty:
                    if b"\x1b[6n" in data:
                        try:
                            os.write(master_fd, b"\x1b[1;1R")
                        except OSError:
                            pass
                    if b"\x1b[c" in data or b"\x1b[0c" in data:
                        try:
                            os.write(master_fd, b"\x1b[?62;c")
                        except OSError:
                            pass

            if stdin_is_tty and 0 in rlist:
                try:
                    inp = os.read(0, 4096)
                    if inp and proc.poll() is None:
                        os.write(master_fd, inp)
                except OSError:
                    pass

            if proc.poll() is not None:
                # Drain any residual buffered PTY output
                while True:
                    r2, _, _ = select.select([master_fd], [], [], 0.03)
                    if not r2:
                        break
                    try:
                        rem = os.read(master_fd, 16384)
                        if not rem:
                            break
                        try:
                            os.write(1, rem)
                        except OSError:
                            pass
                        if recording_active:
                            cast.write_bytes(rem, scrub_queries=True)
                    except OSError:
                        break
                break

            now = time.monotonic()
            # Poll Vibe session journal for live tool count & deterministic turn completion
            if exit_stage == 0 and (now - last_journal_poll >= 0.40):
                last_journal_poll = now
                st = inspect_vibe_session_state(vibe_home)
                last_session_state = st
                tc = int(st.get("tool_calls") or 0)
                if tc > last_reported_tools:
                    last_reported_tools = tc
                    atomic_write_json(live_path, {"seq": job["seq"], "tool_calls": tc})
                if st.get("turn_completed") and st.get("session_idle"):
                    if turn_completed_at is None:
                        turn_completed_at = now
                else:
                    turn_completed_at = None

            # Poll ground-truth unittest whenever solution.py has changed (or after turn completion)
            if exit_stage == 0 and (now - last_unittest_poll >= 0.90):
                last_unittest_poll = now
                cur_mtime = sol_path.stat().st_mtime if sol_path.is_file() else init_sol_mtime
                if cur_mtime != last_sol_mtime or turn_completed_at is not None:
                    last_sol_mtime = cur_mtime
                    ok_now, _ = run_unittest_verify(work_dir, expected_sha)
                    if ok_now:
                        unittest_passed = True

            # Decide whether to cleanly exit interactive Vibe
            should_exit = False
            if stop_flag.exists():
                should_exit = True
            elif now - t0 >= time_limit_s:
                should_exit = True
            elif turn_completed_at is not None and (now - turn_completed_at >= 1.5):
                # Interactive Vibe finished its turn and returned to idle prompt
                should_exit = True
            elif unittest_passed and (now - t0 >= 4.0) and (now - last_pty_rx >= 2.5):
                should_exit = True

            if exit_stage == 0 and should_exit:
                # On the final wave, freeze the `.cast` recording on the live completed Vibe TUI
                # so the `--hold` screen showcases all 4 live Vibe TUIs instead of exit tear-down.
                if is_final_wave:
                    recording_active = False
                exit_stage = 1
                exit_stage_at = now
                try:
                    os.write(master_fd, b"\x04")  # First Ctrl+D
                except OSError:
                    pass
            elif exit_stage == 1 and (now - exit_stage_at >= 0.25):
                exit_stage = 2
                exit_stage_at = now
                try:
                    os.write(master_fd, b"\x04")  # Second Ctrl+D -> clean rc=0 exit
                except OSError:
                    pass
            elif exit_stage == 2 and (now - exit_stage_at >= 2.5):
                exit_stage = 3
                exit_stage_at = now
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
            elif exit_stage == 3 and (now - exit_stage_at >= 2.5):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                break
    finally:
        try:
            signal.signal(signal.SIGWINCH, prev_winch)
        except Exception:
            pass
        if old_termios is not None:
            try:
                termios.tcsetattr(0, termios.TCSADRAIN, old_termios)
            except Exception:
                pass
        try:
            os.close(master_fd)
        except OSError:
            pass
        rc = _terminate_proc(proc, timeout_s=3.0)

    elapsed_s = time.monotonic() - t0
    passed, verify_msg = run_unittest_verify(work_dir, expected_sha)
    final_st = inspect_vibe_session_state(vibe_home)
    if not final_st.get("session_found"):
        final_st = last_session_state
    tool_calls = max(last_reported_tools, int(final_st.get("tool_calls") or 0))
    turns = max(1, int(final_st.get("turns") or 0), tool_calls)
    usage = dict(final_st.get("usage") or {})

    if not is_final_wave:
        card = _render_wave_done_card(pane_idx, wave_n, slug, passed, elapsed_s, tool_calls, next_wave, cols, rows)
        _emit_to_live_and_cast(card, cast, record=True)

    return {
        "agent_idx": agent_idx,
        "slug": slug,
        "title": title,
        "interactive": True,
        "pane_idx": pane_idx,
        "passed": passed,
        "verify_msg": verify_msg,
        "rc": int(rc),
        "vibe_outcome": "completed" if final_st.get("turn_completed") else "exited",
        "wall_s": round(elapsed_s, 2),
        "turns": turns,
        "tool_calls": tool_calls,
        "usage": usage,
        "summary": str(final_st.get("title") or ""),
        "stderr_tail": "",
    }


def run_record_pane(args: argparse.Namespace) -> int:
    """Entry point for each right-split Rex pane during recording."""
    ctrl_dir = Path(args.ctrl_dir)
    pane_idx = int(args.pane_idx)
    cast_path = Path(args.cast_path)
    go_flag = Path(args.go_flag)
    stop_flag = Path(args.stop_flag)
    ready_file = ctrl_dir / f"pane_vibe_{pane_idx}.ready"
    job_file = ctrl_dir / f"slot_{pane_idx}_job.json"

    stop_requested = [False]

    def _on_sig(_sig: int, _frm: Any) -> None:
        stop_requested[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)

    cols, rows = _get_tty_size(1, 80, 24)
    atomic_write_json(ready_file, {"pane_idx": pane_idx, "cols": cols, "rows": rows})

    # Wait for synchronized t0 flag written by orchestrator
    while not go_flag.exists() and not stop_flag.exists() and not stop_requested[0]:
        time.sleep(0.02)

    if stop_flag.exists() or stop_requested[0]:
        return 0

    try:
        t0_mono = float(go_flag.read_text(encoding="utf-8").strip())
    except Exception:
        t0_mono = time.monotonic()

    cols, rows = _get_tty_size(1, cols, rows)
    cast = CastWriter(
        cast_path,
        width=cols,
        height=rows,
        t0_mono=t0_mono,
        title=f"Mistral Vibe TUI #{pane_idx + 1}",
    )

    last_seq = -1
    try:
        while not stop_flag.exists() and not stop_requested[0]:
            if job_file.is_file():
                try:
                    job = json.loads(job_file.read_text(encoding="utf-8"))
                except Exception:
                    time.sleep(0.03)
                    continue
                seq = int(job.get("seq", -1))
                if seq > last_seq:
                    last_seq = seq
                    cols, rows = _get_tty_size(1, cols, rows)
                    kind = str(job.get("kind") or "")
                    if kind == "standby":
                        screen = _render_standby_screen(
                            pane_idx,
                            str(job.get("subtitle") or "Standby"),
                            cols,
                            rows,
                        )
                        _emit_to_live_and_cast(screen, cast)
                        atomic_write_json(ctrl_dir / f"slot_{pane_idx}_done_{seq}.json", {"seq": seq, "ok": True})
                    elif kind == "run_vibe":
                        if job.get("mock"):
                            res = _run_mock_tui_job(job, pane_idx, cast, ctrl_dir, cols, rows)
                        else:
                            res = _run_real_vibe_tui_job(job, pane_idx, cast, ctrl_dir, cols, rows, stop_flag)
                        atomic_write_json(ctrl_dir / f"slot_{pane_idx}_done_{seq}.json", res)
                    elif kind == "complete":
                        atomic_write_json(ctrl_dir / f"slot_{pane_idx}_done_{seq}.json", {"seq": seq, "ok": True})
            time.sleep(0.03)
    finally:
        cast.close()
        try:
            atomic_write_text(ctrl_dir / f"pane_vibe_{pane_idx}.closed", "closed\n")
        except OSError:
            pass
        try:
            sys.stdout.write(ALT_SCREEN_OFF + SHOW_CURSOR + RESET)
            sys.stdout.flush()
        except Exception:
            pass
    return 0


# ============================================================================
# Synchronized `.cast` Replay Pane (`replay-pane` subcommand)
# ============================================================================

def run_replay_pane(args: argparse.Namespace) -> int:
    """Replay an asciinema v2 `.cast` file inside a Rex pane locked to `go_flag`."""
    cast_path = Path(args.cast_path)
    ready_file = Path(args.ready_file) if args.ready_file else None
    go_flag = Path(args.go_flag) if args.go_flag else None
    stop_flag = Path(args.stop_flag) if args.stop_flag else None
    speed = max(0.05, float(args.speed))

    stop_requested = [False]

    def _on_sig(_sig: int, _frm: Any) -> None:
        stop_requested[0] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGHUP, _on_sig)

    _header, events = load_cast_file(cast_path)

    # Put stdin in non-echo / non-canonical mode so any stray terminal replies never leak on screen
    stdin_is_tty = os.isatty(0)
    old_termios = None
    if stdin_is_tty:
        try:
            old_termios = termios.tcgetattr(0)
            new_termios = list(old_termios)
            new_termios[3] = new_termios[3] & ~(termios.ECHO | termios.ICANON)
            termios.tcsetattr(0, termios.TCSANOW, new_termios)
        except Exception:
            old_termios = None

    def _drain_stdin() -> None:
        if not stdin_is_tty:
            return
        while True:
            try:
                r, _, _ = select.select([0], [], [], 0.0)
                if not r:
                    break
                if not os.read(0, 4096):
                    break
            except OSError:
                break

    if ready_file is not None:
        atomic_write_text(ready_file, "ready\n")

    try:
        if go_flag is not None:
            while not go_flag.exists() and not stop_requested[0]:
                if stop_flag is not None and stop_flag.exists():
                    return 0
                _drain_stdin()
                time.sleep(0.015)

        if stop_requested[0] or (stop_flag is not None and stop_flag.exists()):
            return 0

        try:
            t0 = float(go_flag.read_text(encoding="utf-8").strip()) if go_flag is not None else time.monotonic()
        except Exception:
            t0 = time.monotonic()

        sys.stdout.write(CLEAR_HOME)
        sys.stdout.flush()

        for ev_t, ev_kind, ev_data in events:
            if stop_requested[0] or (stop_flag is not None and stop_flag.exists()):
                break
            if ev_kind != "o":
                continue
            target = t0 + (ev_t / speed)
            while True:
                rem = target - time.monotonic()
                if rem <= 0.002:
                    break
                if stop_requested[0] or (stop_flag is not None and stop_flag.exists()):
                    break
                _drain_stdin()
                time.sleep(min(0.05, rem))
            if stop_requested[0] or (stop_flag is not None and stop_flag.exists()):
                break
            clean_data = scrub_terminal_queries(ev_data)
            if clean_data:
                sys.stdout.write(clean_data)
                sys.stdout.flush()
            _drain_stdin()

        # Hold final Vibe TUI frame cleanly until `stop_flag` arrives (end of `--hold`)
        if stop_flag is not None:
            while not stop_flag.exists() and not stop_requested[0]:
                _drain_stdin()
                time.sleep(0.05)
    finally:
        if old_termios is not None:
            try:
                termios.tcsetattr(0, termios.TCSADRAIN, old_termios)
            except Exception:
                pass
        try:
            sys.stdout.write(ALT_SCREEN_OFF + SHOW_CURSOR + RESET)
            sys.stdout.flush()
        except Exception:
            pass
    return 0


# ============================================================================
# Headless Background Agent Runner (for Agents 5..16 in 8x & 16x Waves)
# ============================================================================

def run_background_headless_agent(
    *,
    wave_n: int,
    agent_idx: int,
    task: CodingTask,
    work_dir: Path,
    vibe_home: Path,
    out_dir: Path,
    expected_test_sha: str,
    barrier_file: Path,
    vibe_bin: str,
    thinking: str,
    max_turns: int,
    time_limit_s: int,
    board: Any,
    poller: WaveTelemetryPoller,
    mock: bool = False,
) -> dict[str, Any]:
    """Run headless `vibe --prompt ... --output streaming` concurrently with the 4 live Vibe TUIs."""
    b_deadline = time.monotonic() + 30.0
    while not barrier_file.exists() and time.monotonic() < b_deadline:
        time.sleep(0.015)

    t0 = time.monotonic()
    tool_calls = 0
    turns = 0
    rc = 0
    assistant_summary = ""
    stderr_tail = ""
    usage: dict[str, Any] = {}
    vibe_outcome = "finished"

    if mock:
        time.sleep(0.22 + 0.05 * (agent_idx % 4))
        (work_dir / "solution.py").write_text(task.mock_fix_py, encoding="utf-8")
        tool_calls = 3
        turns = 3
        for _ in range(tool_calls):
            poller.note_tool_call()
        usage = {"input_tokens": 2000, "output_tokens": 280, "cached_input_tokens": 1600, "total_tokens": 2280}
        assistant_summary = f"Fixed {task.title} in solution.py."
    else:
        env = os.environ.copy()
        env["VIBE_HOME"] = str(vibe_home)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            vibe_bin,
            "--workdir", str(work_dir),
            "--trust",
            "--auto-approve",
            "--output", "streaming",
            "--output-dir", str(out_dir),
            "--model", "sparkles-m5-nano",
            "--thinking", thinking,
            "--enabled-tools", "read_file",
            "--enabled-tools", "write_file",
            "--enabled-tools", "edit",
            "--enabled-tools", "bash",
            "--max-turns", str(max_turns),
            "--time-limit", str(time_limit_s),
            "--prompt", AGENT_PROMPT_TEMPLATE,
        ]
        stderr_path = out_dir / "vibe_stderr.log"
        err_fh = open(stderr_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=err_fh,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        err_fh.close()
        _register_proc(proc)
        seen_reasoning = 0
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                ev_type = str(ev.get("type") or "")
                if ev_type == "reasoning":
                    seen_reasoning += 1
                elif ev_type == "effect":
                    tool_calls += 1
                    poller.note_tool_call()
                    _summarize_tool_effect(ev)
                elif ev_type == "message" and ev.get("role") == "assistant":
                    content = ev.get("content")
                    if isinstance(content, list):
                        parts = [str(c.get("text") or "") for c in content if isinstance(c, dict)]
                        assistant_summary = _compact_one_line(" ".join(parts), 96)
                    elif isinstance(content, str):
                        assistant_summary = _compact_one_line(content, 96)
            try:
                rc = int(proc.wait(timeout=max(15.0, float(time_limit_s) + 15.0)))
            except subprocess.TimeoutExpired:
                rc = _terminate_proc(proc, timeout_s=5.0)
        finally:
            _unregister_proc(proc)
            if proc.poll() is None:
                _terminate_proc(proc, timeout_s=5.0)

        if stderr_path.is_file():
            stderr_tail = _compact_one_line(stderr_path.read_text(encoding="utf-8", errors="replace")[-400:], 120)
        exp_path = out_dir / "export.json"
        if exp_path.is_file():
            try:
                exp = json.loads(exp_path.read_text(encoding="utf-8"))
                usage = dict(exp.get("usage") or {})
                vibe_outcome = str(exp.get("outcome") or vibe_outcome)
                steps = exp.get("steps")
                if isinstance(steps, int) and steps > 0:
                    turns = steps
                elif isinstance(steps, list) and steps:
                    turns = len(steps)
            except Exception:
                pass
        if turns == 0:
            turns = max(1, seen_reasoning, tool_calls)

    elapsed_s = time.monotonic() - t0
    passed, verify_msg = run_unittest_verify(work_dir, expected_test_sha)
    poller.note_agent_done(passed, mock_tokens=int(usage.get("output_tokens") or 0) if mock else 0)
    if passed:
        board.emit_stream(
            f"✓ bg-{agent_idx + 1}/{task.slug} PASS ({elapsed_s:.1f}s, {tool_calls} tools)\n",
            pane="log",
            kind="ok",
        )
    else:
        board.emit_stream(
            f"✗ bg-{agent_idx + 1}/{task.slug} FAIL ({elapsed_s:.1f}s): {verify_msg}\n",
            pane="log",
            kind="err",
        )

    return {
        "agent_idx": agent_idx,
        "slug": task.slug,
        "title": task.title,
        "interactive": False,
        "pane_idx": None,
        "passed": passed,
        "verify_msg": verify_msg,
        "rc": rc,
        "vibe_outcome": vibe_outcome,
        "wall_s": round(elapsed_s, 2),
        "turns": turns,
        "tool_calls": tool_calls,
        "usage": usage,
        "summary": assistant_summary,
        "stderr_tail": stderr_tail if not passed else "",
    }


# ============================================================================
# Live Recording Orchestrator (`record` subcommand)
# ============================================================================

def _wait_for_slot_done(
    ctrl_dir: Path,
    pane_idx: int,
    seq: int,
    poller: WaveTelemetryPoller | None = None,
    timeout_s: float = 150.0,
) -> dict[str, Any]:
    done_file = ctrl_dir / f"slot_{pane_idx}_done_{seq}.json"
    live_file = ctrl_dir / f"slot_{pane_idx}_live.json"
    reported_tools = 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if poller is not None and live_file.is_file():
            try:
                live = json.loads(live_file.read_text(encoding="utf-8"))
                if int(live.get("seq", -1)) == seq:
                    tc = int(live.get("tool_calls", 0))
                    while reported_tools < tc:
                        poller.note_tool_call()
                        reported_tools += 1
            except Exception:
                pass
        if done_file.is_file():
            try:
                res = json.loads(done_file.read_text(encoding="utf-8"))
                if poller is not None:
                    final_tc = int(res.get("tool_calls", 0))
                    while reported_tools < final_tc:
                        poller.note_tool_call()
                        reported_tools += 1
                return res
            except Exception:
                pass
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for TUI pane {pane_idx} job seq={seq}")


def run_record(args: argparse.Namespace) -> int:
    waves = parse_waves(args.waves)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear prior recording outputs so every file starts cleanly at t = 0.0s
    for fname in ("board.jsonl", "manifest.json", "summary.json", *(f"vibe_{i}.cast" for i in range(NUM_TUI_PANES))):
        fp = out_dir / fname
        if fp.exists():
            fp.unlink()

    tmp_root = Path(tempfile.mkdtemp(prefix="sparkles-m5-vibe-tui-"))
    ctrl_dir = tmp_root / "ctrl"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    go_flag = ctrl_dir / "sync_t0.flag"
    stop_flag = ctrl_dir / "record_stop.flag"

    server_proc: subprocess.Popen[Any] | None = None
    local_pane_procs: list[subprocess.Popen[Any]] = []
    base_url: str | None = args.server_url.rstrip("/") if args.server_url else None
    model_name = args.model_name or "Mistral-5"
    server_version = "v3.5.0"
    server_health_init: dict[str, Any] = {}
    server_health_final: dict[str, Any] = {}
    server_log_path = tmp_root / "sparkles_server.log"
    resolved_vibe_bin = shutil.which(args.vibe_bin) or args.vibe_bin
    vibe_version = "mock" if args.mock else detect_vibe_version(resolved_vibe_bin)
    py_bin = sys.executable or shutil.which("python3") or "/usr/bin/python3"

    def _cleanup_local() -> None:
        try:
            atomic_write_text(stop_flag, "stop\n")
        except OSError:
            pass
        for p in local_pane_procs:
            _unregister_proc(p)
            _terminate_proc(p, timeout_s=5.0)
        local_pane_procs.clear()
        if server_proc is not None:
            _unregister_proc(server_proc)
            rc = _terminate_proc(server_proc, timeout_s=15.0)
            print(f"[demo-tui] sparkles_server exited with rc={rc}", flush=True)
        cleanup_all()
        _rmtree_force(tmp_root)

    try:
        if not args.mock:
            if not base_url:
                if not args.model:
                    raise SystemExit(
                        "ERROR: --model (or SPARKLES_M5_MODEL / M5_MODEL env var) is required unless --mock or --server-url is set."
                    )
                model_path = Path(args.model).resolve()
                server_bin = Path(args.server_bin).resolve()
                if not server_bin.is_file():
                    raise SystemExit(f"ERROR: sparkles_server binary not found: {server_bin}")
                if not model_path.exists():
                    raise SystemExit(f"ERROR: M5 model directory not found: {model_path}")
                print(f"[demo-tui] Launching sparkles_server --arch m5 ({server_bin})...", flush=True)
                server_proc, base_url, server_health_init = launch_sparkles_server(
                    server_bin=server_bin,
                    model_path=model_path,
                    host=args.host,
                    port=args.port,
                    extra_args=list(args.server_arg or []),
                    log_path=server_log_path,
                    ready_timeout_s=args.ready_timeout,
                )
            else:
                server_health_init = http_json(f"{base_url}/health", timeout=5.0)

            model_name = str(server_health_init.get("model") or model_name)
            server_version = str(server_health_init.get("version") or server_version)
            print(
                f"[demo-tui] Server healthy: {server_version} model={model_name} "
                f"max_batch={server_health_init.get('max_batch')} "
                f"lazy_graphs={server_health_init.get('lazy_graph_captures')}",
                flush=True,
            )
            print("[demo-tui] Running 1 silent warmup request before recording...", flush=True)
            warm_health = run_silent_warmup(base_url, model_name)
            print(
                f"[demo-tui] Warmup complete (lazy_graph_captures={warm_health.get('lazy_graph_captures', 0)}).",
                flush=True,
            )

        board_title = format_tui_board_title(server_version, waves)
        vibe_cmds = [
            [
                py_bin,
                str(SCRIPT_PATH),
                "record-pane",
                "--ctrl-dir", str(ctrl_dir),
                "--pane-idx", str(i),
                "--cast-path", str(out_dir / f"vibe_{i}.cast"),
                "--go-flag", str(go_flag),
                "--stop-flag", str(stop_flag),
            ]
            for i in range(NUM_TUI_PANES)
        ]
        demo_layout = build_tui_demo_layout(board_title, vibe_cmds)

        wave_summaries: list[dict[str, Any]] = []
        wave_results_by_n: dict[int, dict[str, Any]] = {}
        baseline_peak_tps: float | None = None
        all_waves_ok = True
        total_agents_all_waves = sum(waves)
        done_agents_total = 0
        global_peak_uma_gib = 0.0
        task_cursor = 0
        job_seq = 0

        with RexBoardContext(
            name=board_title,
            preset="autoresearch",
            layout=demo_layout,
            board_dir=out_dir,
            enabled=args.rex,
            session=args.rex_session,
            title=board_title,
            focus=True,
            poll_hw=not args.mock,
            query_gpu=not args.mock,
            hold_on_finish_s=args.hold,
            keep_open_on_fail=False,
            cwd=str(REPO_ROOT),
        ) as board:
            # If running headless (e.g. pure-CPU unit test with --no-rex), launch the 4 record-pane
            # helpers locally so `.cast` generation is tested end-to-end without a Rex window.
            if not args.rex:
                for cmd in vibe_cmds:
                    p = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    _register_proc(p)
                    local_pane_procs.append(p)

            # Wait for all 4 right-split record-pane workers to report ready, then release shared t0
            ready_deadline = time.monotonic() + 8.0
            while time.monotonic() < ready_deadline:
                if all((ctrl_dir / f"pane_vibe_{i}.ready").is_file() for i in range(NUM_TUI_PANES)):
                    break
                time.sleep(0.02)
            missing_ready = [i for i in range(NUM_TUI_PANES) if not (ctrl_dir / f"pane_vibe_{i}.ready").is_file()]
            if missing_ready:
                raise RuntimeError(f"TUI record-pane workers failed to report ready: {missing_ready}")

            # Lock board.jsonl and all 4 .cast streams to the EXACT same monotonic epoch!
            t0_shared = board._t0  # noqa: SLF001
            atomic_write_text(go_flag, f"{t0_shared:.6f}\n")

            # Initialize left telemetry panes cleanly
            board.emit_header(
                title=board_title,
                state="RUNNING",
                done=0,
                total=total_agents_all_waves,
                kpis=[
                    {"label": "wave", "value": f"{waves[0]}x", "color": "cyan"},
                    {"label": "agents", "value": f"0/{waves[0]}", "color": "gold"},
                    {"label": "agg", "value": "0t/s", "color": "green"},
                    {"label": "peak", "value": "0t/s", "color": "gold"},
                    {"label": "cache", "value": "--", "color": "purple"},
                    {"label": "spec", "value": "--", "color": "cyan"},
                ],
                subtitle=f"{vibe_version} · 4 live Vibe TUIs + parallel coding waves · unittest verified",
            )
            for wn in waves:
                board.emit_row(
                    f"wave_{wn}",
                    f"{wn}x Vibe",
                    done=0,
                    total=wn,
                    metrics={"ok": f"0/{wn}", "tools": "0", "agg": "--", "scale": "--"},
                    badge="PENDING",
                )
            board.emit_bars(
                [{"key": f"wave_{wn}", "label": f"{wn}x Vibe", "value": 0.0, "color": "muted", "tag": "PEND"} for wn in waves],
                max_value=100.0,
                unit=" t/s",
                subtitle="Peak Server Aggregate Decode Throughput (tok/s)",
            )
            board.emit_stream(
                f"Sparkles {server_version} · {model_name} · {vibe_version}\n"
                f"Waves: {', '.join(f'{w}x' for w in waves)} (4 live Vibe TUIs + bg scale)\n",
                pane="log",
                kind="label",
                state="RUNNING",
                subtitle="Wave & agent milestones",
            )

            for wave_idx, wn in enumerate(waves):
                is_final_wave = wave_idx == len(waves) - 1
                next_wave = waves[wave_idx + 1] if not is_final_wave else None
                wave_tasks = [CODING_TASKS[(task_cursor + i) % len(CODING_TASKS)] for i in range(wn)]
                task_cursor = (task_cursor + wn) % len(CODING_TASKS)

                # Pre-provision isolated sandboxes & VIBE_HOMEs before timing the wave
                wave_dir = tmp_root / f"wave_{wave_idx}_{wn}x"
                api_base = f"{base_url}/v1" if base_url else "http://127.0.0.1:0/v1"
                sandboxes: list[tuple[CodingTask, Path, Path, Path, str]] = []
                for i, task in enumerate(wave_tasks):
                    wdir = wave_dir / f"agent_{i:02d}_{task.slug}_work"
                    vhome = wave_dir / f"agent_{i:02d}_{task.slug}_vibe_home"
                    odir = wave_dir / f"agent_{i:02d}_{task.slug}_out"
                    wdir.mkdir(parents=True, exist_ok=True)
                    odir.mkdir(parents=True, exist_ok=True)
                    (wdir / "solution.py").write_text(task.starter_py, encoding="utf-8")
                    (wdir / "test_task.py").write_text(task.test_py, encoding="utf-8")
                    provision_isolated_vibe_home(
                        vhome,
                        api_base=api_base,
                        model_name=model_name,
                        interactive=(i < NUM_TUI_PANES),
                    )
                    sandboxes.append((task, wdir, vhome, odir, sha256_file(wdir / "test_task.py")))

                tui_count = min(wn, NUM_TUI_PANES)
                bg_count = max(0, wn - NUM_TUI_PANES)
                mode_desc = f"{tui_count} live TUI" + (f" + {bg_count} bg" if bg_count else "")
                board.emit_stream(
                    f"▶ Wave {wn}× started ({mode_desc})\n",
                    pane="log",
                    kind="label",
                    state="RUN",
                    subtitle=f"Wave {wave_idx + 1}/{len(waves)} · {wn}× concurrency",
                )

                # Put inactive TUI slots into crisp standby mode
                standby_seqs: list[tuple[int, int]] = []
                for slot in range(tui_count, NUM_TUI_PANES):
                    job_seq += 1
                    next_act = next((w for w in waves[wave_idx + 1 :] if w > slot), None)
                    sub = f"Standby — activates at {next_act}× wave" if next_act else "Standby"
                    atomic_write_json(
                        ctrl_dir / f"slot_{slot}_job.json",
                        {"seq": job_seq, "kind": "standby", "subtitle": sub},
                    )
                    standby_seqs.append((slot, job_seq))
                for slot, sq in standby_seqs:
                    _wait_for_slot_done(ctrl_dir, slot, sq, timeout_s=15.0)

                poller = WaveTelemetryPoller(
                    base_url=base_url,
                    board=board,
                    board_title=board_title,
                    wave_n=wn,
                    wave_idx=wave_idx,
                    total_waves=len(waves),
                    all_waves=waves,
                    wave_results=wave_results_by_n,
                    baseline_peak_tps=baseline_peak_tps,
                    done_agents_before_wave=done_agents_total,
                    total_agents_all_waves=total_agents_all_waves,
                    mock=args.mock,
                )
                poller.start()

                barrier_file = ctrl_dir / f"wave_{wave_idx}_go.flag"
                agent_results: list[dict[str, Any] | None] = [None] * wn
                threads: list[threading.Thread] = []

                # Dispatch active interactive Vibe TUI panes (slots 0 .. tui_count - 1)
                for slot in range(tui_count):
                    task_i, wdir_i, vhome_i, _odir_i, sha_i = sandboxes[slot]
                    job_seq += 1
                    this_seq = job_seq
                    vibe_cmd = [
                        resolved_vibe_bin,
                        "--workdir", str(wdir_i),
                        "--trust",
                        "--auto-approve",
                        "--model", "sparkles-m5-nano",
                        "--thinking", args.thinking,
                        "--enabled-tools", "read_file",
                        "--enabled-tools", "write_file",
                        "--enabled-tools", "edit",
                        "--enabled-tools", "bash",
                        AGENT_PROMPT_TEMPLATE,
                    ]
                    payload: dict[str, Any] = {
                        "seq": this_seq,
                        "kind": "run_vibe",
                        "wave_n": wn,
                        "agent_idx": slot,
                        "slug": task_i.slug,
                        "title": task_i.title,
                        "work_dir": str(wdir_i),
                        "vibe_home": str(vhome_i),
                        "expected_test_sha": sha_i,
                        "time_limit_s": args.time_limit,
                        "cmd": vibe_cmd,
                        "env_path": os.environ.get("PATH", ""),
                        "barrier_file": str(barrier_file),
                        "is_final_wave": is_final_wave,
                        "next_wave": next_wave,
                        "mock": bool(args.mock),
                    }
                    if args.mock:
                        payload["mock_fix_py"] = task_i.mock_fix_py
                    atomic_write_json(ctrl_dir / f"slot_{slot}_job.json", payload)

                    def _wait_tui(s_idx: int, s_seq: int, t_obj: CodingTask) -> None:
                        res = _wait_for_slot_done(
                            ctrl_dir,
                            s_idx,
                            s_seq,
                            poller=poller,
                            timeout_s=float(args.time_limit) + 45.0,
                        )
                        agent_results[s_idx] = res
                        poller.note_agent_done(
                            bool(res.get("passed")),
                            mock_tokens=int((res.get("usage") or {}).get("output_tokens") or 0) if args.mock else 0,
                        )
                        if res.get("passed"):
                            board.emit_stream(
                                f"✓ TUI#{s_idx + 1}/{t_obj.slug} PASS ({res.get('wall_s', 0):.1f}s, {res.get('tool_calls', 0)} tools)\n",
                                pane="log",
                                kind="ok",
                            )
                        else:
                            board.emit_stream(
                                f"✗ TUI#{s_idx + 1}/{t_obj.slug} FAIL ({res.get('wall_s', 0):.1f}s): {res.get('verify_msg', '')}\n",
                                pane="log",
                                kind="err",
                            )

                    threads.append(
                        threading.Thread(
                            target=_wait_tui,
                            args=(slot, this_seq, task_i),
                            name=f"tui-wait-{wn}x-{slot}",
                            daemon=True,
                        )
                    )

                # Dispatch background headless Vibe agents (indices 4 .. wn - 1)
                for idx in range(tui_count, wn):
                    task_i, wdir_i, vhome_i, odir_i, sha_i = sandboxes[idx]

                    def _run_bg(a_idx: int, t_obj: CodingTask, wd: Path, vh: Path, od: Path, sha: str) -> None:
                        agent_results[a_idx] = run_background_headless_agent(
                            wave_n=wn,
                            agent_idx=a_idx,
                            task=t_obj,
                            work_dir=wd,
                            vibe_home=vh,
                            out_dir=od,
                            expected_test_sha=sha,
                            barrier_file=barrier_file,
                            vibe_bin=resolved_vibe_bin,
                            thinking=args.thinking,
                            max_turns=args.max_turns,
                            time_limit_s=args.time_limit,
                            board=board,
                            poller=poller,
                            mock=args.mock,
                        )

                    threads.append(
                        threading.Thread(
                            target=_run_bg,
                            args=(idx, task_i, wdir_i, vhome_i, odir_i, sha_i),
                            name=f"bg-vibe-{wn}x-{idx}",
                            daemon=True,
                        )
                    )

                for th in threads:
                    th.start()
                time.sleep(0.08)
                t_wave0 = time.monotonic()
                atomic_write_text(barrier_file, f"{t_wave0:.6f}\n")
                for th in threads:
                    th.join()
                wave_wall_s = time.monotonic() - t_wave0

                srv_stats = poller.stop()
                agents_list = [r for r in agent_results if r is not None]
                passed_n = sum(1 for r in agents_list if r.get("passed"))
                tools_total = sum(int(r.get("tool_calls") or 0) for r in agents_list)
                turns_total = sum(int(r.get("turns") or 0) for r in agents_list)
                all_passed = passed_n == wn and len(agents_list) == wn
                if not all_passed:
                    all_waves_ok = False

                wall_agg_tps = (srv_stats["decode_tokens"] / wave_wall_s) if wave_wall_s > 0 else 0.0
                peak_agg_tps = max(float(srv_stats["peak_agg_tps"]), wall_agg_tps)
                if baseline_peak_tps is None and peak_agg_tps > 0:
                    baseline_peak_tps = peak_agg_tps
                scale_vs_1x = (peak_agg_tps / baseline_peak_tps) if (baseline_peak_tps and baseline_peak_tps > 0) else 1.0
                global_peak_uma_gib = max(global_peak_uma_gib, float(srv_stats["max_uma_gib"]))

                wave_rec = {
                    "wave": wn,
                    "interactive_tui_agents": tui_count,
                    "background_headless_agents": bg_count,
                    "agents_total": wn,
                    "agents_passed": passed_n,
                    "all_passed": all_passed,
                    "tool_calls_total": tools_total,
                    "turns_total": turns_total,
                    "wall_s": round(wave_wall_s, 2),
                    "decode_tokens": srv_stats["decode_tokens"],
                    "prefill_tokens": srv_stats["prefill_tokens"],
                    "cached_tokens": srv_stats["cached_tokens"],
                    "peak_agg_tps": round(peak_agg_tps, 1),
                    "avg_active_agg_tps": srv_stats["avg_active_agg_tps"],
                    "wall_agg_tps": round(wall_agg_tps, 1),
                    "scale_vs_1x": round(scale_vs_1x, 2),
                    "prefix_cache_pct": srv_stats["prefix_cache_pct"],
                    "spec_accept_pct": srv_stats["spec_accept_pct"],
                    "max_active_slots": srv_stats["max_active_slots"],
                    "max_decoding_slots": srv_stats["max_decoding_slots"],
                    "max_kv_pages_used": srv_stats["max_kv_pages_used"],
                    "kv_pages_total": srv_stats["kv_pages_total"],
                    "max_uma_gib": srv_stats["max_uma_gib"],
                    "lazy_graph_captures": srv_stats["lazy_graph_captures"],
                    "agents": agents_list,
                }
                wave_summaries.append(wave_rec)
                wave_results_by_n[wn] = wave_rec
                done_agents_total += wn

                best_peak = max((w["peak_agg_tps"] for w in wave_summaries), default=peak_agg_tps)
                board.emit_row(
                    f"wave_{wn}",
                    f"{wn}x Vibe",
                    done=wn,
                    total=wn,
                    metrics={
                        "ok": f"{passed_n}/{wn}",
                        "tools": str(tools_total),
                        "agg": f"{peak_agg_tps:.0f}t/s",
                        "scale": f"{scale_vs_1x:.2f}x",
                    },
                    badge="PASS" if all_passed else "FAIL",
                    highlight=peak_agg_tps >= best_peak - 1e-6,
                )

                bar_items = []
                for w_k in waves:
                    if w_k in wave_results_by_n:
                        wr = wave_results_by_n[w_k]
                        bar_items.append({
                            "key": f"wave_{w_k}",
                            "label": f"{w_k}x Vibe",
                            "value": wr["peak_agg_tps"],
                            "color": "green" if wr["all_passed"] else "red",
                            "tag": f"{wr['scale_vs_1x']:.2f}x",
                        })
                    else:
                        bar_items.append({
                            "key": f"wave_{w_k}",
                            "label": f"{w_k}x Vibe",
                            "value": 0.0,
                            "color": "muted",
                            "tag": "PEND",
                        })
                board.emit_bars(
                    bar_items,
                    max_value=max(100.0, best_peak * 1.12),
                    unit=" t/s",
                    subtitle="Peak Server Aggregate Decode Throughput (tok/s)",
                )
                board.emit_header(
                    title=board_title,
                    state="RUNNING",
                    done=done_agents_total,
                    total=total_agents_all_waves,
                    spark=peak_agg_tps,
                    kpis=[
                        {"label": "wave", "value": f"{wn}x", "color": "cyan"},
                        {"label": "agents", "value": f"{passed_n}/{wn}", "color": "green" if all_passed else "red"},
                        {"label": "agg", "value": f"{srv_stats['avg_active_agg_tps']:.0f}t/s", "color": "green"},
                        {"label": "peak", "value": f"{best_peak:.0f}t/s", "color": "gold"},
                        {"label": "cache", "value": f"{srv_stats['prefix_cache_pct']:.1f}%", "color": "purple"},
                        {"label": "spec", "value": f"{srv_stats['spec_accept_pct']:.0f}%", "color": "cyan"},
                    ],
                    subtitle=(
                        f"Wave {wn}x {'PASS' if all_passed else 'FAIL'}: "
                        f"{passed_n}/{wn} ok · {tools_total} tools · "
                        f"peak {peak_agg_tps:.0f} t/s ({scale_vs_1x:.2f}x) · {wave_wall_s:.1f}s"
                    ),
                )
                board.emit_stream(
                    f"★ Wave {wn}× {'PASS' if all_passed else 'FAIL'}: "
                    f"{passed_n}/{wn} ok · {tools_total} tools · "
                    f"{peak_agg_tps:.0f}t/s ({scale_vs_1x:.2f}x) · {wave_wall_s:.1f}s\n",
                    pane="log",
                    kind="ok" if all_passed else "err",
                    state="PASS" if all_passed else "FAIL",
                )
                print(
                    f"[demo-tui] Wave {wn}x {'PASS' if all_passed else 'FAIL'}: "
                    f"{passed_n}/{wn} pass ({tui_count} TUI + {bg_count} bg) | tools={tools_total} | "
                    f"peak={peak_agg_tps:.1f} tok/s ({scale_vs_1x:.2f}x) | "
                    f"active_avg={srv_stats['avg_active_agg_tps']:.1f} tok/s | "
                    f"cache={srv_stats['prefix_cache_pct']:.1f}% | spec={srv_stats['spec_accept_pct']:.1f}% | "
                    f"wall={wave_wall_s:.1f}s",
                    flush=True,
                )

            if not args.mock and base_url:
                server_health_final = http_json(f"{base_url}/health", timeout=5.0)
                if int(server_health_final.get("lazy_graph_captures") or 0) != 0:
                    all_waves_ok = False
                    board.emit_stream(
                        f"ERROR: lazy_graph_captures={server_health_final.get('lazy_graph_captures')} != 0\n",
                        pane="log",
                        kind="err",
                    )

            total_passed = sum(w["agents_passed"] for w in wave_summaries)
            total_agents = sum(w["agents_total"] for w in wave_summaries)
            total_tools = sum(w["tool_calls_total"] for w in wave_summaries)
            best_wave = max(wave_summaries, key=lambda w: w["peak_agg_tps"])
            final_summary = (
                f"{total_passed}/{total_agents} Vibe agents PASS across {len(wave_summaries)} waves "
                f"({waves[0]}x→{waves[-1]}x) · {total_tools} tools · "
                f"peak {best_wave['peak_agg_tps']:.1f} tok/s ({best_wave['scale_vs_1x']:.2f}x at {best_wave['wave']}x)"
            )
            board.finish(ok=all_waves_ok, summary=final_summary)

            # Stop all 4 record-pane workers cleanly and wait for `.cast` files to flush & close
            atomic_write_text(stop_flag, "stop\n")
            close_deadline = time.monotonic() + 2.5
            while time.monotonic() < close_deadline:
                if all((ctrl_dir / f"pane_vibe_{i}.closed").is_file() for i in range(NUM_TUI_PANES)):
                    break
                time.sleep(0.03)

        # Clean up ephemeral Rex control files from out_dir so bundle is spotless
        for stale in list(out_dir.glob("pane_*.ready")) + [out_dir / "go.flag", out_dir / "stop.flag"]:
            try:
                if stale.exists():
                    stale.unlink()
            except OSError:
                pass

        # Measure final `.cast` file stats
        cast_stats: list[dict[str, Any]] = []
        max_cast_duration_s = 0.0
        for i in range(NUM_TUI_PANES):
            cp = out_dir / f"vibe_{i}.cast"
            hdr, evs = load_cast_file(cp)
            dur = float(evs[-1][0]) if evs else 0.0
            max_cast_duration_s = max(max_cast_duration_s, dur)
            cast_stats.append({
                "pane_id": f"vibe_{i}",
                "file": cp.name,
                "bytes": cp.stat().st_size,
                "events": len(evs),
                "duration_s": round(dur, 2),
                "width": int(hdr.get("width") or 80),
                "height": int(hdr.get("height") or 24),
            })

        manifest = {
            "format": "sparkles.m5_vibe_tui_rex_bundle/v1",
            "title": board_title,
            "version": server_version,
            "model": model_name,
            "vibe_version": vibe_version,
            "waves": waves,
            "board_jsonl": "board.jsonl",
            "casts": [f"vibe_{i}.cast" for i in range(NUM_TUI_PANES)],
            "cast_stats": cast_stats,
            "duration_s": round(max_cast_duration_s, 2),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        summary_payload = {
            "ok": all_waves_ok,
            "mock": bool(args.mock),
            "version": server_version,
            "model": model_name,
            "vibe_version": vibe_version,
            "waves": waves,
            "total_agents": sum(w["agents_total"] for w in wave_summaries),
            "total_passed": sum(w["agents_passed"] for w in wave_summaries),
            "total_tool_calls": sum(w["tool_calls_total"] for w in wave_summaries),
            "total_turns": sum(w["turns_total"] for w in wave_summaries),
            "peak_uma_gib": round(global_peak_uma_gib, 2),
            "lazy_graph_captures": int(server_health_final.get("lazy_graph_captures") or 0),
            "cast_stats": cast_stats,
            "wave_summaries": wave_summaries,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[demo-tui] Wrote bundle to {out_dir}", flush=True)
        return 0 if all_waves_ok else 1
    finally:
        _cleanup_local()


# ============================================================================
# Synchronized Multi-Pane Replay (`replay` subcommand)
# ============================================================================

def verify_bundle_headless(bundle_dir: str | Path) -> dict[str, Any]:
    """Offline pure-CPU verification of `board.jsonl` + all 4 `.cast` recordings."""
    bdir = Path(bundle_dir).resolve()
    board_path = bdir / "board.jsonl"
    if not board_path.is_file():
        raise FileNotFoundError(f"Missing board.jsonl in {bdir}")

    board_rep = replay_board_headless(board_path, width=60, height=16)
    manifest: dict[str, Any] = {}
    mpath = bdir / "manifest.json"
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    cast_names = manifest.get("casts") or [f"vibe_{i}.cast" for i in range(NUM_TUI_PANES)]
    casts_summary: list[dict[str, Any]] = []
    all_casts_ok = True
    for idx, cname in enumerate(cast_names):
        cp = bdir / str(cname)
        if not cp.is_file():
            all_casts_ok = False
            casts_summary.append({"pane_id": f"vibe_{idx}", "file": str(cname), "exists": False})
            continue
        hdr, evs = load_cast_file(cp)
        times = [t for t, _, _ in evs]
        monotonic = all(times[k] <= times[k + 1] + 1e-6 for k in range(len(times) - 1))
        total_chars = sum(len(d) for _, kind, d in evs if kind == "o")
        dur = times[-1] if times else 0.0
        ok_cast = monotonic and len(evs) > 0 and total_chars > 0
        if not ok_cast:
            all_casts_ok = False
        casts_summary.append({
            "pane_id": f"vibe_{idx}",
            "file": cp.name,
            "exists": True,
            "bytes": cp.stat().st_size,
            "events": len(evs),
            "total_chars": total_chars,
            "duration_s": round(dur, 2),
            "monotonic": monotonic,
            "width": int(hdr.get("width") or 80),
            "height": int(hdr.get("height") or 24),
        })

    return {
        "bundle_dir": str(bdir),
        "ok": bool(board_rep["ok"] and board_rep["finished"] and all_casts_ok),
        "title": manifest.get("title") or board_rep["title"],
        "waves": manifest.get("waves") or [],
        "board_event_count": board_rep["event_count"],
        "board_finished": board_rep["finished"],
        "board_ok": board_rep["ok"],
        "board_summary": board_rep["summary"],
        "left_panes": sorted(board_rep["frames"].keys()),
        "casts": casts_summary,
    }


def run_replay(args: argparse.Namespace) -> int:
    bdir = Path(args.bundle_dir).resolve()
    if args.headless:
        rep = verify_bundle_headless(bdir)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    board_path = bdir / "board.jsonl"
    if not board_path.is_file():
        print(f"[demo-tui] Missing board.jsonl in {bdir}", file=sys.stderr)
        return 1

    events = load_board_events(board_path)
    if not events:
        print(f"[demo-tui] No events found in {board_path}", file=sys.stderr)
        return 1

    manifest: dict[str, Any] = {}
    if (bdir / "manifest.json").is_file():
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))

    meta = next((e for e in events if e.get("ev") == "meta"), {})
    title = str(manifest.get("title") or meta.get("title") or bdir.name)
    cast_names = manifest.get("casts") or [f"vibe_{i}.cast" for i in range(NUM_TUI_PANES)]
    cast_paths = [bdir / str(c) for c in cast_names]
    for cp in cast_paths:
        if not cp.is_file():
            print(f"[demo-tui] Missing cast file: {cp}", file=sys.stderr)
            return 1

    max_cast_t = 0.0
    for cp in cast_paths:
        _, evs = load_cast_file(cp)
        if evs:
            max_cast_t = max(max_cast_t, float(evs[-1][0]))

    speed = max(0.05, float(args.speed))
    hold_s = max(0.0, float(args.hold))

    py_bin = sys.executable or shutil.which("python3") or "/usr/bin/python3"
    replay_tmp = Path(tempfile.mkdtemp(prefix="sparkles-vibe-tui-replay-"))
    replay_go = replay_tmp / "replay_go.flag"
    stop_flag = replay_tmp / "stop.flag"
    vibe_cmds = [
        [
            py_bin,
            str(SCRIPT_PATH),
            "replay-pane",
            "--cast-path", str(cast_paths[i]),
            "--ready-file", str(replay_tmp / f"pane_vibe_{i}.ready"),
            "--go-flag", str(replay_go),
            "--stop-flag", str(stop_flag),
            "--speed", f"{speed:.4f}",
        ]
        for i in range(NUM_TUI_PANES)
    ]
    layout = build_tui_demo_layout(title, vibe_cmds)

    try:
        with RexBoardContext(
            name=title,
            preset="autoresearch",
            layout=layout,
            board_dir=replay_tmp,
            enabled=True,
            session=args.session,
            title=title,
            focus=not args.no_focus,
            poll_hw=False,
            hold_on_finish_s=hold_s,
            keep_open_on_fail=False,
        ) as emitter:
            # Wait for all 4 replay-pane players to initialize before releasing synchronized t0
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if all((replay_tmp / f"pane_vibe_{i}.ready").is_file() for i in range(NUM_TUI_PANES)):
                    break
                time.sleep(0.02)

            t0 = time.monotonic()
            atomic_write_text(replay_go, f"{t0:.6f}\n")

            for ev in events:
                if ev.get("ev") == "meta":
                    continue
                target_t = t0 + float(ev.get("t", 0.0)) / speed
                rem = target_t - time.monotonic()
                if rem > 0.002:
                    time.sleep(rem)
                if ev.get("ev") == "finish":
                    emitter.finish(
                        ok=bool(ev.get("ok", True)),
                        summary=str(ev.get("summary") or ""),
                    )
                else:
                    emitter.emit_raw(ev)

            # Ensure all 4 `.cast` streams reach their final frame before `--hold` begins
            cast_end_t = t0 + (max_cast_t / speed)
            rem_cast = cast_end_t - time.monotonic()
            if rem_cast > 0.005:
                time.sleep(rem_cast)
        return 0
    finally:
        try:
            atomic_write_text(stop_flag, "stop\n")
        except OSError:
            pass
        _rmtree_force(replay_tmp)


# ============================================================================
# CLI Entry Point
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Record and deterministically replay live interactive Mistral Vibe TUIs + Sparkles M5 Nano Rex concurrency telemetry."
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    # record
    p_rec = sub.add_parser("record", help="Record live interactive Vibe TUIs + Sparkles telemetry into a bundle directory.")
    p_rec.add_argument("--out-dir", required=True, help="Output directory for board.jsonl, vibe_0..3.cast, manifest.json, summary.json.")
    p_rec.add_argument(
        "--model",
        default=os.environ.get("SPARKLES_M5_MODEL") or os.environ.get("M5_MODEL") or "",
        help="Path to Mistral-5-Nano model directory (or set SPARKLES_M5_MODEL).",
    )
    p_rec.add_argument("--server-bin", default=str(REPO_ROOT / "build" / "sparkles_server"), help="Path to sparkles_server binary.")
    p_rec.add_argument("--server-url", default="", help="Optional URL of an already running sparkles_server.")
    p_rec.add_argument("--host", default="127.0.0.1")
    p_rec.add_argument("--port", type=int, default=0, help="Server TCP port (0 = auto free port).")
    p_rec.add_argument("--server-arg", action="append", default=[], help="Extra flag forwarded to sparkles_server.")
    p_rec.add_argument("--model-name", default="", help="Override model ID reported in Vibe config.")
    p_rec.add_argument("--vibe-bin", default="vibe", help="Path to Mistral Vibe CLI binary.")
    p_rec.add_argument("--waves", default="1,2,4,8,16", help="Comma-separated concurrency waves (default: 1,2,4,8,16).")
    p_rec.add_argument("--thinking", default="low", help="Vibe --thinking level (default: low).")
    p_rec.add_argument("--max-turns", type=int, default=12, help="Max turns for background headless agents.")
    p_rec.add_argument("--time-limit", type=int, default=150, help="Per-agent safety time limit in seconds.")
    p_rec.add_argument("--rex", action=argparse.BooleanOptionalAction, default=True, help="Open live native Rex window during recording (default: --rex).")
    p_rec.add_argument("--rex-session", default=DEFAULT_SESSION, help="Rex session name (default: sparkles).")
    p_rec.add_argument("--hold", type=float, default=0.0, help="Seconds to hold finished Rex window before closing.")
    p_rec.add_argument("--ready-timeout", type=float, default=240.0, help="Server startup timeout in seconds.")
    p_rec.add_argument("--mock", action="store_true", help="Pure-CPU mock mode (zero GPU, zero server, simulated Vibe TUIs).")

    # replay
    p_rep = sub.add_parser("replay", help="Replay a recorded Vibe TUI + Rex telemetry bundle.")
    p_rep.add_argument("bundle_dir", help="Path to recorded demo bundle directory.")
    p_rep.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default: 1.0).")
    p_rep.add_argument("--session", default=DEFAULT_SESSION, help="Rex session name (default: sparkles).")
    p_rep.add_argument("--hold", type=float, default=30.0, help="Seconds to hold finished Rex window open (default: 30).")
    p_rep.add_argument("--no-focus", action="store_true", help="Do not steal focus to the replay window.")
    p_rep.add_argument("--headless", action="store_true", help="Offline pure-CPU verification without Rex.")

    # internal record-pane
    p_rp = sub.add_parser("record-pane", help="Internal synchronized PTY recorder for one right-split Vibe pane.")
    p_rp.add_argument("--ctrl-dir", required=True)
    p_rp.add_argument("--pane-idx", type=int, required=True)
    p_rp.add_argument("--cast-path", required=True)
    p_rp.add_argument("--go-flag", required=True)
    p_rp.add_argument("--stop-flag", required=True)

    # internal replay-pane
    p_pp = sub.add_parser("replay-pane", help="Internal synchronized asciinema v2 `.cast` player for one right-split pane.")
    p_pp.add_argument("--cast-path", required=True)
    p_pp.add_argument("--ready-file", default="")
    p_pp.add_argument("--go-flag", default="")
    p_pp.add_argument("--stop-flag", default="")
    p_pp.add_argument("--speed", type=float, default=1.0)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.subcmd == "record":
        return run_record(args)
    if args.subcmd == "replay":
        return run_replay(args)
    if args.subcmd == "record-pane":
        return run_record_pane(args)
    if args.subcmd == "replay-pane":
        return run_replay_pane(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
