#!/usr/bin/env python3
"""Pure-CPU unit, mock, and safe live Rex RPC round-trip tests for tools/rex_board.py."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rex_board import (
    BoardEmitter,
    BoardState,
    Grid,
    H,
    OSC7577_ENV_TOKEN,
    Osc7577Reporter,
    Pane,
    RexBoardContext,
    RexClient,
    SYNC_END,
    SYNC_START,
    V,
    build_preset_layout,
    collect_panes,
    compile_layout,
    count_layout_blocks,
    deserialize_layout,
    inspect_gpu_lock_readonly,
    load_board_events,
    osc7577_format_clear,
    osc7577_format_report,
    parse_gate_step,
    read_uma_meminfo,
    render_widget,
    replay_board_headless,
    rex_available,
    run_gate,
    serialize_layout,
    strip_ansi,
)

_ROW_RE = re.compile(r"\x1b\[(\d+);1H(.*?)\x1b\[K")


def _extract_frame_rows(frame: str) -> list[tuple[int, str]]:
    return [(int(m.group(1)), m.group(2)) for m in _ROW_RE.finditer(frame)]


class TestLayoutDSL(unittest.TestCase):
    def test_all_four_presets_compile_and_validate(self) -> None:
        expected = {
            "eval": (3, ["header", "scores", "stream"]),
            "autoresearch": (4, ["header", "scores", "bars", "stream"]),
            "calibration": (3, ["header", "bars", "stream"]),
            "gate": (3, ["header", "checks", "stream"]),
        }
        with tempfile.TemporaryDirectory(prefix="rex_dsl_") as td:
            for preset, (exp_blocks, exp_ids) in expected.items():
                node = build_preset_layout(preset, title=f"Test {preset}")
                panes = collect_panes(node)
                self.assertEqual([p.id for p in panes], exp_ids, msg=f"preset={preset}")
                compiled = compile_layout(node, board_dir=td)
                self.assertEqual(count_layout_blocks(compiled), exp_blocks, msg=f"preset={preset}")
                self.assertEqual(compiled["split"]["direction"], "vertical")
                self.assertAlmostEqual(compiled["split"]["ratio"], 0.11, places=4)

    def test_custom_nested_v_h_grid_composition(self) -> None:
        grid_panes = [Pane(f"g{i}", f"Worker {i}", "stream_pane") for i in range(4)]
        tree = V(
            Pane("hdr", "Custom Telemetry", "telemetry_bar"),
            H(
                Grid(2, 2, grid_panes),
                V(
                    Pane("chk", "Checks", "checklist"),
                    Pane("bar", "Layers", "bar_chart"),
                    ratio=0.4,
                ),
                ratio=0.65,
            ),
            ratio=0.12,
        )
        with tempfile.TemporaryDirectory(prefix="rex_custom_") as td:
            compiled = compile_layout(tree, board_dir=td, cwd="/tmp")
            self.assertEqual(count_layout_blocks(compiled), 7)
            panes = collect_panes(tree)
            self.assertEqual(len(panes), 7)
            self.assertEqual(panes[0].id, "hdr")
            self.assertEqual(panes[-1].id, "bar")

    def test_layout_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            V(Pane("a", "A"), Pane("b", "B"), ratio=1.0)
        with self.assertRaises(ValueError):
            H(Pane("a", "A"), Pane("b", "B"), ratio=0.0)
        with self.assertRaises(ValueError):
            Grid(2, 2, [Pane("a", "A")])
        with self.assertRaises(ValueError):
            Pane("a", "A", widget="nonexistent_widget")
        with self.assertRaises(ValueError):
            compile_layout(H(Pane("dup", "A"), Pane("dup", "B")), board_dir="/tmp")

    def test_custom_v_h_grid_layout_serialize_deserialize_and_replay_round_trip(self) -> None:
        custom_title = "Sparkles v3.5.0 · Mistral 5 Nano · Vibe Coding Agents (1x→16x)"
        tree = V(
            Pane("header", custom_title, "telemetry_bar"),
            H(
                V(
                    Pane("scores", "Concurrency Waves", "scoreboard"),
                    V(
                        Pane("bars", "Aggregate Throughput (tok/s)", "bar_chart"),
                        Pane("log", "Event Log", "stream_pane"),
                        ratio=0.45,
                    ),
                    ratio=0.34,
                ),
                Grid(
                    2,
                    2,
                    [
                        Pane("agent_0", "Agent Lane 1", "stream_pane"),
                        Pane("agent_1", "Agent Lane 2", "stream_pane"),
                        Pane("agent_2", "Agent Lane 3", "stream_pane"),
                        Pane("agent_3", "Agent Lane 4", "stream_pane"),
                    ],
                ),
                ratio=0.36,
            ),
            ratio=0.11,
        )
        serialized = serialize_layout(tree)
        reconstructed = deserialize_layout(json.loads(json.dumps(serialized)))
        self.assertEqual(reconstructed, tree)
        self.assertEqual([p.id for p in collect_panes(reconstructed)], [
            "header", "scores", "bars", "log", "agent_0", "agent_1", "agent_2", "agent_3"
        ])
        with tempfile.TemporaryDirectory(prefix="rex_layout_rt_") as td:
            self.assertEqual(
                compile_layout(tree, board_dir=td),
                compile_layout(reconstructed, board_dir=td),
            )
            with RexBoardContext(
                name=custom_title,
                preset="autoresearch",
                layout=tree,
                board_dir=td,
                enabled=False,
                poll_hw=False,
                title=custom_title,
            ) as b:
                b.emit_row("wave_1", "1x Vibe", done=1, total=1, badge="PASS", metrics={"ok": "1/1", "tools": "4", "agg": "202t/s", "scale": "1.00x"})
                b.emit_bars([{"key": "wave_1", "label": "1x Vibe", "value": 201.7, "color": "green", "tag": "1.00x"}], max_value=240.0, unit=" t/s")
                b.emit_stream("▶ Wave 1× started\n", pane="log", kind="label", state="PASS", subtitle="Wave 1/1")
                b.emit_stream("think: inspect solution.py\n", pane="agent_0", kind="think", state="PASS", subtitle="[Wave 1×] vibe-1/lru · 4t · 4 tools · PASS", clear=True)
                b.emit_stream("Waiting for 2× wave...\n", pane="agent_1", kind="text", state="IDLE", subtitle="Waiting for 2× wave...", clear=True)
                b.finish(ok=True, summary="All passed")

            bpath = Path(td) / "board.jsonl"
            events = load_board_events(bpath)
            meta = next(e for e in events if e.get("ev") == "meta")
            self.assertEqual(meta["layout"], serialized)

            rep = replay_board_headless(bpath, width=60, height=14)
            self.assertEqual(rep["title"], custom_title)
            self.assertEqual(rep["layout"], serialized)
            self.assertEqual([p["title"] for p in rep["panes"]], [
                custom_title,
                "Concurrency Waves",
                "Aggregate Throughput (tok/s)",
                "Event Log",
                "Agent Lane 1",
                "Agent Lane 2",
                "Agent Lane 3",
                "Agent Lane 4",
            ])
            # Custom titles must NOT revert to hardcoded preset labels
            self.assertNotIn("Pareto Leaderboard", strip_ansi(rep["frames"]["scores"]))
            self.assertIn("Concurrency Waves", strip_ansi(rep["frames"]["scores"]))
            self.assertIn("Aggregate Throughput", strip_ansi(rep["frames"]["bars"]))
            self.assertIn("IDLE", strip_ansi(rep["frames"]["agent_1"]))
            self.assertIn("PASS", strip_ansi(rep["frames"]["agent_0"]))

            # Backwards compatibility: legacy board.jsonl with only preset (no layout/panes)
            legacy_path = Path(td) / "legacy.jsonl"
            legacy_events = [
                {"ev": "meta", "title": "Legacy Eval", "preset": "eval", "t": 0.0, "seq": 1},
                {"ev": "row", "pane": "scores", "key": "r1", "label": "Bench", "badge": "PASS", "progress": 1.0, "t": 0.1, "seq": 2},
                {"ev": "finish", "ok": True, "state": "DONE", "summary": "ok", "t": 0.2, "seq": 3},
            ]
            legacy_path.write_text("\n".join(json.dumps(e) for e in legacy_events) + "\n", encoding="utf-8")
            rep_legacy = replay_board_headless(legacy_path, width=80, height=14)
            self.assertEqual([p["id"] for p in rep_legacy["panes"]], ["header", "scores", "stream"])
            self.assertNotIn("layout", rep_legacy)


class TestSynchronizedWidgetRenderers(unittest.TestCase):
    def _build_rich_state(self) -> BoardState:
        st = BoardState(title="Quality Eval", preset="autoresearch")
        st.apply({
            "ev": "hw",
            "hw": {
                "gpu_name": "NVIDIA GB10",
                "util_pct": 94.0,
                "temp_c": 68.0,
                "clock_mhz": 2415.0,
                "power_w": 52.0,
                "uma_used_gib": 58.4,
                "uma_avail_gib": 61.2,
                "uma_total_gib": 119.6,
                "uma_pct": 48.8,
                "lock_status": "LOCKED(4242)",
            },
        })
        for i in range(12):
            st.apply({
                "ev": "header",
                "pane": "header",
                "title": "SVEC Pareto Autoresearch",
                "state": "RUNNING",
                "done": i + 1,
                "total": 24,
                "elapsed_s": 14.5 + i * 1.2,
                "eta_s": 18.0,
                "spark": 0.45 + 0.04 * i,
                "kpis": [
                    {"label": "best", "value": "0.842", "color": "gold"},
                    {"label": "pareto", "value": "5", "color": "purple"},
                    {"label": "tok/s", "value": "148.2", "color": "green"},
                ],
                "subtitle": "Round 2 refining whitened_lda ffn r=2 L=12:28",
            })
        for idx, (k, lbl, badge, prog) in enumerate([
            ("he", "HumanEval", "PASS", 1.0),
            ("gsm", "GSM8K", "PASS", 1.0),
            ("mmlu", "MMLU-Pro", "RUN", 0.62),
            ("ifeval", "IFEval", "BASE", 0.25),
            ("t5", "Candidate #05", "PARETO", 1.0),
            ("t6", "Candidate #06", "REJ", 1.0),
        ], start=1):
            st.apply({
                "ev": "row",
                "pane": "scores",
                "key": k,
                "label": lbl,
                "badge": badge,
                "progress": prog,
                "rank": idx,
                "highlight": (idx == 1),
                "metrics": {"acc": "88.4%", "delta": "+1.2%", "p": "0.03"},
            })
        st.apply({
            "ev": "bars",
            "pane": "bars",
            "unit": " SNR",
            "items": [
                {
                    "key": f"L{il:02d}",
                    "label": f"L{il:02d}",
                    "value": 0.2 + 3.5 * (1.0 - abs(il - 20) / 20.0),
                    "tag": "ACT" if 14 <= il <= 24 else "",
                }
                for il in range(40)
            ],
        })
        st.apply({
            "ev": "stream",
            "pane": "stream",
            "state": "RUNNING",
            "subtitle": "Trial #05 whitened_lda L=14:25",
            "kind": "label",
            "text": "Side-by-side response comparison\n",
        })
        st.apply({
            "ev": "stream",
            "pane": "stream",
            "kind": "diff_base",
            "text": "[BASE] " + ("Verbose unsteered baseline response word " * 14) + "\n",
        })
        st.apply({
            "ev": "stream",
            "pane": "stream",
            "kind": "diff_cand",
            "text": "[CAND] Concise structured response with bounded latency and clear steps.\n",
        })
        for idx, (lbl, status, haz, err) in enumerate([
            ("Build", "PASS", 0, 0),
            ("Memcheck", "PASS", 0, 0),
            ("Racecheck", "RUN", 0, 0),
            ("Synccheck", "PENDING", None, None),
            ("1M Gate", "FAIL", 2, 1),
        ]):
            st.apply({
                "ev": "check",
                "pane": "checks",
                "key": f"s{idx}",
                "label": lbl,
                "status": status,
                "elapsed_s": 3.4 + idx,
                "hazards": haz,
                "errors": err,
                "detail": f"stage {lbl.lower()} detail info",
            })
        return st

    def test_all_five_widgets_resize_safety_120x36_to_44x14_to_28x8(self) -> None:
        st = self._build_rich_state()
        widgets = [
            ("telemetry_bar", "header", "Telemetry", "RUNNING"),
            ("scoreboard", "scores", "Benchmarks", "Benchmarks"),
            ("bar_chart", "bars", "Layer SNR", "Layer SNR"),
            ("stream_pane", "stream", "Live Diff", "RUNNING"),
            ("checklist", "checks", "Gate Checklist", "FAIL"),
        ]
        sizes = [(120, 36), (44, 14), (28, 8)]

        for w, h in sizes:
            usable_w = max(1, w - 1)
            for widget_name, pane_id, title, expected_hdr_token in widgets:
                frame = render_widget(
                    widget_name,
                    st,
                    pane_id=pane_id,
                    title=title,
                    width=w,
                    height=h,
                )
                self.assertTrue(
                    frame.startswith(SYNC_START),
                    msg=f"{widget_name}@{w}x{h} missing synchronized start",
                )
                self.assertTrue(
                    frame.endswith(SYNC_END),
                    msg=f"{widget_name}@{w}x{h} missing synchronized end",
                )
                rows = _extract_frame_rows(frame)
                self.assertEqual(len(rows), h, msg=f"{widget_name}@{w}x{h} row count mismatch")
                self.assertEqual([r for r, _ in rows], list(range(1, h + 1)))

                for row_num, raw_line in rows:
                    vis = strip_ansi(raw_line)
                    self.assertNotIn("\n", vis, msg=f"{widget_name}@{w}x{h} row {row_num} has raw newline")
                    self.assertLessEqual(
                        len(vis),
                        usable_w,
                        msg=f"{widget_name}@{w}x{h} row {row_num} exceeded usable_w={usable_w}: {vis!r}",
                    )

                # Row 1 pinned header must preserve core identity even at 28x8
                row1_vis = strip_ansi(rows[0][1])
                self.assertIn(
                    expected_hdr_token[: min(len(expected_hdr_token), 6)],
                    row1_vis,
                    msg=f"{widget_name}@{w}x{h} Row 1 lost pinned header: {row1_vis!r}",
                )

    def test_failed_banner_rendering(self) -> None:
        st = self._build_rich_state()
        st.apply({"ev": "finish", "ok": False, "summary": "OOM guard triggered"})
        frame = render_widget("telemetry_bar", st, pane_id="header", title="Eval", width=80, height=4)
        rows = _extract_frame_rows(frame)
        self.assertIn("FAILED", strip_ansi(rows[0][1]))

    def test_scoreboard_zero_shift_alignment_and_no_truncation(self) -> None:
        st = BoardState(title="Scaling", preset="autoresearch")
        for wn in (1, 2, 4, 8, 16):
            st.apply({
                "ev": "row",
                "pane": "scores",
                "key": f"wave_{wn}",
                "label": f"{wn}x Vibe",
                "badge": "PENDING",
                "progress": 0.0,
                "metrics": {"ok": f"0/{wn}", "tools": "0", "agg": "--", "scale": "--"},
            })

        updates = [
            ("wave_1", "1x Vibe", "RUN", 0.0, {"ok": "0/1", "tools": "0", "agg": "0t/s", "scale": "--"}),
            ("wave_1", "1x Vibe", "PASS", 1.0, {"ok": "1/1", "tools": "4", "agg": "202t/s", "scale": "1.00x"}),
            ("wave_8", "8x Vibe", "RUN", 0.5, {"ok": "4/8", "tools": "19", "agg": "64t/s", "scale": "0.32x"}),
            ("wave_8", "8x Vibe", "PASS", 1.0, {"ok": "8/8", "tools": "33", "agg": "346t/s", "scale": "1.71x"}),
            ("wave_16", "16x Vibe", "RUN", 0.5625, {"ok": "9/16", "tools": "60", "agg": "302t/s", "scale": "1.50x"}),
            ("wave_16", "16x Vibe", "PASS", 1.0, {"ok": "16/16", "tools": "72", "agg": "305t/s", "scale": "1.51x"}),
        ]
        for width in (60, 52):
            hdr_lines: set[str] = set()
            for key, lbl, badge, prog, metrics in updates:
                st.apply({
                    "ev": "row",
                    "pane": "scores",
                    "key": key,
                    "label": lbl,
                    "badge": badge,
                    "progress": prog,
                    "metrics": metrics,
                })
                frame = render_widget("scoreboard", st, pane_id="scores", title="Concurrency Waves", width=width, height=12)
                rows = [strip_ansi(c) for _, c in _extract_frame_rows(frame)]
                hdr_lines.add(rows[2])
                for ln in rows[3:8]:
                    self.assertLessEqual(len(ln), width - 1)
                    self.assertNotIn("agg=", ln)
            self.assertEqual(len(hdr_lines), 1, msg=f"Column header shifted at width={width}: {hdr_lines}")

        final_frame = render_widget("scoreboard", st, pane_id="scores", title="Concurrency Waves", width=60, height=12)
        final_txt = "\n".join(strip_ansi(c) for _, c in _extract_frame_rows(final_frame))
        for tok in ("16/16", "72", "305t/s", "1.51x", "346t/s", "1.71x"):
            self.assertIn(tok, final_txt)

    def test_bar_chart_clean_solid_bars_and_zero_jitter(self) -> None:
        st = BoardState(title="Scaling", preset="autoresearch")
        snapshots = [
            [
                {"key": "w1", "label": "1x Vibe", "value": 0.0, "color": "gold", "tag": "RUN"},
                {"key": "w2", "label": "2x Vibe", "value": 0.0, "color": "muted", "tag": "PEND"},
                {"key": "w8", "label": "8x Vibe", "value": 0.0, "color": "muted", "tag": "PEND"},
            ],
            [
                {"key": "w1", "label": "1x Vibe", "value": 201.7, "color": "green", "tag": "1.00x"},
                {"key": "w2", "label": "2x Vibe", "value": 181.2, "color": "green", "tag": "0.90x"},
                {"key": "w8", "label": "8x Vibe", "value": 345.6, "color": "green", "tag": "1.71x"},
            ],
        ]
        unit_cols: set[int] = set()
        for items in snapshots:
            st.apply({"ev": "bars", "pane": "bars", "items": items, "max_value": 390.0, "unit": " t/s"})
            frame = render_widget("bar_chart", st, pane_id="bars", title="Aggregate Throughput (tok/s)", width=60, height=10)
            rows = [strip_ansi(c) for _, c in _extract_frame_rows(frame)]
            for ln in rows[2:5]:
                self.assertIn("t/s", ln)
                unit_cols.add(ln.index("t/s"))
                for frac_glyph in "▏▎▍▌▋▊▉":
                    self.assertNotIn(frac_glyph, ln, msg=f"Unexpected partial-block artifact in {ln!r}")
        self.assertEqual(len(unit_cols), 1, msg=f"Bar chart value labels jittered across updates: {unit_cols}")

    def test_stream_pane_per_pane_state_subtitle_and_clear(self) -> None:
        st = BoardState(title="Agents")
        st.apply({"ev": "stream", "pane": "agent_0", "state": "RUN", "subtitle": "vibe-1/lru · turn 1", "text": "old line\n", "kind": "think"})
        st.apply({"ev": "stream", "pane": "agent_1", "state": "IDLE", "subtitle": "Waiting for 2× wave...", "text": "Idle\n", "kind": "text"})
        st.apply({"ev": "stream", "pane": "agent_0", "state": "ERR", "subtitle": "vibe-1/lru · turn 2", "text": "fresh line\n", "kind": "err", "clear": True})

        f0 = "\n".join(strip_ansi(c) for _, c in _extract_frame_rows(render_widget("stream_pane", st, pane_id="agent_0", title="Agent Lane 1", width=54, height=8)))
        f1 = "\n".join(strip_ansi(c) for _, c in _extract_frame_rows(render_widget("stream_pane", st, pane_id="agent_1", title="Agent Lane 2", width=54, height=8)))

        self.assertIn("ERR", f0)
        self.assertIn("vibe-1/lru · turn 2", f0)
        self.assertIn("fresh line", f0)
        self.assertNotIn("old line", f0)
        self.assertIn("IDLE", f1)
        self.assertIn("Waiting for 2× wave...", f1)
        self.assertIn("Idle", f1)


class TestEmitterReplayAndTelemetry(unittest.TestCase):
    def test_emitter_jsonl_to_headless_replay_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rex_roundtrip_") as td:
            bpath = Path(td) / "board.jsonl"
            em = BoardEmitter(bpath, title="Eval Roundtrip", preset="eval")
            em.emit_header(title="Eval Roundtrip", state="RUNNING", done=1, total=2, spark=92.5, kpis={"acc": "89.6%"})
            em.emit_row("he", "HumanEval", done=164, total=164, metrics={"acc": "89.6%", "delta": "+0.6%"}, badge="PASS")
            em.emit_bar("L00", 2.4, unit=" SNR")
            em.emit_stream("Finished HumanEval\n", kind="ok", state="PASS")
            em.emit_check("c0", "PASS", label="Unit", elapsed_s=1.2, hazards=0, errors=0)
            em.finish(ok=True, summary="All passed")

            events = load_board_events(bpath)
            self.assertGreaterEqual(len(events), 7)
            seqs = [e["seq"] for e in events]
            self.assertEqual(seqs, sorted(seqs))

            rep = replay_board_headless(bpath, width=90, height=18)
            self.assertTrue(rep["finished"])
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["preset"], "eval")
            self.assertEqual(sorted(rep["frames"].keys()), ["header", "scores", "stream"])

            # CLI replay --headless round-trip
            proc = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "rex_board.py"), "replay", str(bpath), "--headless"],
                capture_output=True,
                text=True,
                check=True,
            )
            cli_out = json.loads(proc.stdout)
            self.assertTrue(cli_out["finished"])
            self.assertTrue(cli_out["ok"])
            self.assertEqual(cli_out["rendered_panes"], ["header", "scores", "stream"])

    def test_headless_context_pass_and_exception_preserve_failure_events(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rex_ctx_") as td:
            # Clean pass
            d_ok = Path(td) / "ok"
            with RexBoardContext("ctx-ok", preset="eval", board_dir=d_ok, enabled=False, poll_hw=False) as b:
                b.emit_row("r1", "Row 1", badge="PASS", progress=1.0)
            rep_ok = replay_board_headless(d_ok / "board.jsonl")
            self.assertTrue(rep_ok["finished"])
            self.assertTrue(rep_ok["ok"])

            # Exception failure
            d_fail = Path(td) / "fail"
            with self.assertRaises(RuntimeError):
                with RexBoardContext("ctx-fail", preset="eval", board_dir=d_fail, enabled=False, poll_hw=False) as b:
                    b.emit_stream("Starting work...\n")
                    raise RuntimeError("synthetic boom")
            rep_fail = replay_board_headless(d_fail / "board.jsonl")
            self.assertTrue(rep_fail["finished"])
            self.assertFalse(rep_fail["ok"])
            self.assertIn("synthetic boom", rep_fail["summary"])
            self.assertIn("FAILED", strip_ansi(rep_fail["frames"]["header"]))

    def test_read_uma_and_readonly_gpu_lock_inspector(self) -> None:
        uma = read_uma_meminfo()
        self.assertGreater(uma["uma_total_gib"], 0.0)
        self.assertGreaterEqual(uma["uma_avail_gib"], 0.0)

        missing = read_uma_meminfo("/nonexistent/meminfo")
        self.assertEqual(missing["uma_total_gib"], 0.0)

        with tempfile.TemporaryDirectory(prefix="rex_lock_") as td:
            fake_lock = Path(td) / "fake.lock"
            fake_lock.write_text("", encoding="utf-8")
            st = os.stat(fake_lock)
            dev_ino = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"

            fake_proc_locks_held = Path(td) / "proc_locks_held"
            fake_proc_locks_held.write_text(
                f"1: FLOCK  ADVISORY  WRITE 98765 {dev_ino} 0 EOF\n",
                encoding="utf-8",
            )
            res_held = inspect_gpu_lock_readonly(str(fake_lock), str(fake_proc_locks_held))
            self.assertTrue(res_held["lock_held"])
            self.assertEqual(res_held["lock_pid"], 98765)
            self.assertEqual(res_held["lock_status"], "LOCKED(98765)")

            fake_proc_locks_free = Path(td) / "proc_locks_free"
            fake_proc_locks_free.write_text("1: FLOCK  ADVISORY  WRITE 111 00:00:999999999 0 EOF\n", encoding="utf-8")
            res_free = inspect_gpu_lock_readonly(str(fake_lock), str(fake_proc_locks_free))
            self.assertFalse(res_free["lock_held"])
            self.assertEqual(res_free["lock_status"], "FREE")

    def test_run_gate_pass_and_fail_headless(self) -> None:
        self.assertEqual(parse_gate_step("Build:make -j4"), ("Build", "make -j4"))
        with self.assertRaises(ValueError):
            parse_gate_step("missing_colon")

        with tempfile.TemporaryDirectory(prefix="rex_gate_") as td:
            d_pass = Path(td) / "pass"
            rc = run_gate(
                name="Unit Gate Pass",
                steps=[("Echo", "echo hello_gate"), ("True", "true")],
                rex=False,
                board_dir=d_pass,
            )
            self.assertEqual(rc, 0)
            rep = replay_board_headless(d_pass / "board.jsonl")
            self.assertTrue(rep["ok"])
            self.assertIn("PASS", strip_ansi(rep["frames"]["checks"]))

            d_fail = Path(td) / "fail"
            rc2 = run_gate(
                name="Unit Gate Fail",
                steps=[("StepFail", "echo boom_err && exit 2"), ("SkippedStep", "echo never")],
                rex=False,
                board_dir=d_fail,
            )
            self.assertEqual(rc2, 1)
            rep2 = replay_board_headless(d_fail / "board.jsonl")
            self.assertFalse(rep2["ok"])
            checks_txt = strip_ansi(rep2["frames"]["checks"])
            self.assertIn("FAIL", checks_txt)
            self.assertIn("SKIP", checks_txt)


class TestAutoresearchMockBoardIntegration(unittest.TestCase):
    def test_svec_autoresearch_mock_emits_valid_board_jsonl(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed in this Python environment")
        spec_path = ROOT / "tools" / "svec_lab" / "examples" / "concise.json"
        self.assertTrue(spec_path.is_file(), msg=f"Example spec missing: {spec_path}")

        with tempfile.TemporaryDirectory(prefix="rex_svec_mock_") as td:
            out_dir = Path(td) / "out"
            board_dir = Path(td) / "board"
            cmd = [
                sys.executable,
                "-m",
                "tools.svec_lab.autoresearch",
                "--spec",
                str(spec_path),
                "--mock",
                "--out-dir",
                str(out_dir),
                "--board-dir",
                str(board_dir),
                "--max-round1-trials",
                "4",
                "--max-round2-trials",
                "2",
                "--quiet",
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"autoresearch --mock failed:\nstdout={proc.stdout}\nstderr={proc.stderr}",
            )
            bfile = board_dir / "board.jsonl"
            self.assertTrue(bfile.is_file(), msg="Expected board.jsonl to be emitted")

            events = load_board_events(bfile)
            ev_kinds = {e.get("ev") for e in events}
            self.assertTrue({"meta", "header", "row", "bars", "stream", "finish"}.issubset(ev_kinds))

            rep = replay_board_headless(bfile, width=100, height=24)
            self.assertTrue(rep["finished"])
            self.assertTrue(rep["ok"])
            self.assertEqual(rep["preset"], "autoresearch")
            self.assertEqual(sorted(rep["frames"].keys()), ["bars", "header", "scores", "stream"])
            self.assertIn("CHAMP", strip_ansi(rep["frames"]["scores"]))

    def test_collect_hessian_cli_exposes_rex_flags(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed in this Python environment")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "collect_hessian.py"), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"collect_hessian --help failed: {proc.stderr}")
        self.assertIn("--rex", proc.stdout)
        self.assertIn("--rex-session", proc.stdout)
        self.assertIn("--board-dir", proc.stdout)


class TestLiveRexRoundTrip(unittest.TestCase):
    def test_safe_live_rex_eval_board_create_and_clean_close(self) -> None:
        if not rex_available():
            self.skipTest("Rex daemon is not running; skipping live Rex RPC round-trip")

        client = RexClient(session="sparkles")
        before_windows = client.list_windows()
        before_ids = {w["window_id"] for w in before_windows}
        overview_win = next((w for w in before_windows if w.get("label") == "overview"), None)

        created_wid = ""
        with tempfile.TemporaryDirectory(prefix="rex_live_smoke_") as td:
            with RexBoardContext(
                name="test-rex-board-smoke",
                preset="eval",
                board_dir=td,
                enabled=True,
                session="sparkles",
                title="Live Rex Smoke",
                focus=False,
                poll_hw=False,
                ready_timeout_s=2.0,
            ) as board:
                # Verify window & 3 eval blocks were created atomically
                mid_windows = client.list_windows()
                new_wins = [w for w in mid_windows if w["window_id"] not in before_ids]
                self.assertEqual(len(new_wins), 1, msg=f"Expected 1 new Rex window, found {len(new_wins)}")
                created_wid = new_wins[0]["window_id"]
                self.assertEqual(new_wins[0].get("label"), "test-rex-board-smoke")

                blocks = client.list_blocks(window_id=created_wid)
                self.assertEqual(len(blocks), 3, msg=f"Expected 3 blocks in eval preset, got {len(blocks)}")
                self.assertTrue((Path(td) / "go.flag").is_file(), msg="Expected atomic go.flag barrier")

                board.emit_header(title="Live Rex Smoke", state="RUNNING", done=1, total=2, spark=1.0)
                board.emit_row("smoke", "Smoke Bench", done=2, total=2, badge="PASS", metrics={"acc": "100%"})
                board.emit_stream("Live Rex RPC round-trip verified.\n", kind="ok", state="PASS")
                board.finish(ok=True, summary="Smoke passed")
                time.sleep(0.15)

        # Wait briefly for Rex window teardown to reflect in session state
        deadline = time.monotonic() + 2.0
        after_windows = client.list_windows()
        while any(w["window_id"] == created_wid for w in after_windows) and time.monotonic() < deadline:
            time.sleep(0.05)
            after_windows = client.list_windows()

        after_ids = {w["window_id"] for w in after_windows}
        self.assertEqual(after_ids, before_ids, msg=f"Window leak or unexpected removal: before={before_ids} after={after_ids}")

        # Verify focus returned cleanly to overview
        if overview_win is not None:
            p = client._run(["window", "ls", "-s", "sparkles", "--json"], check=True)
            win_data = json.loads(p.stdout)
            self.assertEqual(
                win_data.get("active_window_id"),
                overview_win["window_id"],
                msg="Expected clean teardown to refocus overview",
            )


class TestOsc7577Helper(unittest.TestCase):
    def test_spec_vectors(self) -> None:
        tok = "dummy-token-replace-me"
        nvim_path = "/" + "home" + "/user/.local/state/nvim/sessions/8f2c1d.vim"
        seq1 = osc7577_format_report(["nvim", "-S", nvim_path], pid=74877, timestamp=1795543200, token=tok)
        self.assertEqual(
            seq1,
            "\x1b]7577;pid=74877:time=1795543200:"
            "argv=bnZpbQ==,LVM=,L2hvbWUvdXNlci8ubG9jYWwvc3RhdGUvbnZpbS9zZXNzaW9ucy84ZjJjMWQudmlt:"
            "mac=9dbb99bfb856749a87563839d7ce9062818d78cf25909db93f309e0cd3b1909b\x1b\\",
        )
        seq_clr = osc7577_format_clear(pid=74877, timestamp=1795543200, token=tok)
        self.assertEqual(
            seq_clr,
            "\x1b]7577;pid=74877:time=1795543200:clear=1:"
            "mac=c30603369f98fef581a4098be889175b0c74f0641e49f8b25f4326cb38f97c93\x1b\\",
        )
        lazy_cwd = "/" + "home" + "/user/src/project"
        seq2 = osc7577_format_report(["lazygit"], pid=74877, timestamp=1795543200, cwd=lazy_cwd, token=tok)
        self.assertEqual(
            seq2,
            "\x1b]7577;pid=74877:time=1795543200:"
            "argv=bGF6eWdpdA==:cwd=L2hvbWUvdXNlci9zcmMvcHJvamVjdA==:"
            "mac=35cb909805c380336efd3689a125acc774a9dec8422a1d21492ebec06ca758e1\x1b\\",
        )

    def test_validation_and_limits(self) -> None:
        tok = "dummy-token-replace-me"
        self.assertIsNone(osc7577_format_report(["./rel.sh"], pid=10, timestamp=100, token=tok))
        self.assertIsNone(osc7577_format_report(["-bad"], pid=10, timestamp=100, token=tok))
        self.assertIsNone(osc7577_format_report(["ok", "a\nb"], pid=10, timestamp=100, token=tok))
        self.assertIsNone(osc7577_format_report(["ok"], pid=10, timestamp=100, cwd="rel", token=tok))
        self.assertIsNone(osc7577_format_report(["ok"] + ["x"] * 64, pid=10, timestamp=100, token=tok))
        self.assertIsNone(osc7577_format_report(["ok", "A" * 2000], pid=10, timestamp=100, token=tok))
        self.assertIsNone(osc7577_format_report(["ok"], pid=10, timestamp=100, token=""))

    def test_reporter_tty_and_env_gating(self) -> None:
        class FakeStream:
            def __init__(self, tty: bool) -> None:
                self._tty = tty
                self.buf: list[str] = []

            def isatty(self) -> bool:
                return self._tty

            def write(self, s: str) -> int:
                self.buf.append(s)
                return len(s)

            def flush(self) -> None:
                pass

        old_tok = os.environ.get(OSC7577_ENV_TOKEN)
        try:
            os.environ[OSC7577_ENV_TOKEN] = "dummy-token-replace-me"
            # Non-TTY must strictly no-op
            s_pipe = FakeStream(False)
            rep_pipe = Osc7577Reporter(s_pipe, strip_env=True)
            self.assertFalse(rep_pipe.active)
            self.assertFalse(rep_pipe.report(["python3", "tools/rex_board.py"]))
            self.assertEqual(s_pipe.buf, [])

            # TTY + token emits report, strips env, and clears cleanly
            s_tty = FakeStream(True)
            rep_tty = Osc7577Reporter(s_tty, strip_env=True)
            self.assertTrue(rep_tty.active)
            self.assertNotIn(OSC7577_ENV_TOKEN, os.environ)
            self.assertTrue(rep_tty.report(["/usr/bin/python3", "tools/rex_board.py"], cwd="/tmp"))
            self.assertTrue(rep_tty.clear())
            self.assertEqual(len(s_tty.buf), 2)
            self.assertIn(":argv=", s_tty.buf[0])
            self.assertIn(":clear=1:", s_tty.buf[1])
            self.assertNotIn("dummy-token-replace-me", "".join(s_tty.buf))
        finally:
            if old_tok is None:
                os.environ.pop(OSC7577_ENV_TOKEN, None)
            else:
                os.environ[OSC7577_ENV_TOKEN] = old_tok


class TestVibeTuiRexDemo(unittest.TestCase):
    def test_cast_writer_reader_and_query_scrubbing(self) -> None:
        from tools.demo_m5_vibe_tui_rex import (
            CastWriter,
            load_cast_file,
            scrub_terminal_queries,
        )

        cleaned = scrub_terminal_queries("hi\x1b[6n\x1b[0c\x1b]11;?\x07\x1b[?2026hworld")
        self.assertEqual(cleaned, "hi\x1b[?2026hworld")

        with tempfile.TemporaryDirectory(prefix="rex_cast_test_") as td:
            cpath = Path(td) / "vibe_0.cast"
            t0 = time.monotonic()
            cw = CastWriter(cpath, width=76, height=22, t0_mono=t0, title="Vibe #1")
            cw.write_text("frame 1\r\n", dt=0.05)
            # Split multi-byte UTF-8 box-drawing char across two write_bytes calls
            box = "╭─✓─╮".encode("utf-8")
            cw.write_bytes(box[:2], dt=0.10)
            cw.write_bytes(box[2:] + b"\x1b[6n\x1b]10;?\x07ok", dt=0.12)
            # Non-monotonic override should clamp to previous timestamp
            cw.write_text("clamped", dt=0.01)
            cw.close()

            hdr, evs = load_cast_file(cpath)
            self.assertEqual(hdr["version"], 2)
            self.assertEqual(hdr["width"], 76)
            self.assertEqual(hdr["height"], 22)
            self.assertEqual(hdr["title"], "Vibe #1")
            times = [t for t, _, _ in evs]
            self.assertEqual(times, sorted(times))
            joined = "".join(d for _, k, d in evs if k == "o")
            self.assertIn("╭─✓─╮ok", joined)
            self.assertNotIn("\x1b[6n", joined)
            self.assertNotIn("\x1b]10;?", joined)

    def test_inspect_vibe_session_state_reads_nested_session_api_tool_calls(self) -> None:
        from tools.demo_m5_vibe_tui_rex import inspect_vibe_session_state

        with tempfile.TemporaryDirectory(prefix="rex_vibe_sess_") as td:
            vh = Path(td)
            gdir = vh / "logs" / "session" / "unified" / "sess-1" / "generations" / "0000000000000010"
            gdir.mkdir(parents=True)
            (vh / "logs" / "session" / "unified" / "sess-1" / "listing-summary.json").write_text(
                json.dumps({
                    "entry": {
                        "session": {
                            "status": {"type": "idle"},
                            "title": "Fixed LRU",
                            "tokenUsage": {"inputTokens": 100, "outputTokens": 20, "cachedInputTokens": 80, "totalTokens": 120},
                        }
                    }
                }),
                encoding="utf-8",
            )
            (gdir / "projection-state.json").write_text(
                json.dumps({
                    "session_api": {
                        "tool_calls": {"e1": {"toolCallId": "c1"}, "e2": {"toolCallId": "c2"}, "e3": {"toolCallId": "c3"}},
                        "turn_outcomes": {"t1": {"completedAt": 1234}},
                    },
                    "snapshot": {
                        "latestTurn": {"status": "completed", "completedAt": 1234},
                    },
                }),
                encoding="utf-8",
            )
            st = inspect_vibe_session_state(vh)
            self.assertTrue(st["session_found"])
            self.assertTrue(st["session_idle"])
            self.assertTrue(st["turn_completed"])
            self.assertEqual(st["tool_calls"], 3)
            self.assertEqual(st["turns"], 1)
            self.assertEqual(st["usage"]["total_tokens"], 120)

    def test_tui_demo_layout_ratios_and_command_panes(self) -> None:
        from tools.demo_m5_vibe_tui_rex import build_tui_demo_layout

        cmds = [[sys.executable, "-c", f"print({i})"] for i in range(4)]
        tree = build_tui_demo_layout("Sparkles v3.5.0 · Live Vibe TUIs (1x→16x)", cmds)
        panes = collect_panes(tree)
        self.assertEqual(
            [p.id for p in panes],
            ["header", "scores", "bars", "log", "vibe_0", "vibe_1", "vibe_2", "vibe_3"],
        )
        with tempfile.TemporaryDirectory(prefix="rex_tui_layout_") as td:
            compiled = compile_layout(tree, board_dir=td)
            self.assertEqual(count_layout_blocks(compiled), 8)
            self.assertAlmostEqual(compiled["split"]["ratio"], 0.11, places=4)
            self.assertAlmostEqual(compiled["split"]["after"]["split"]["ratio"], 0.35, places=4)

    def test_mock_record_and_headless_replay_bundle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rex_tui_mock_bundle_") as td:
            out_dir = Path(td) / "bundle"
            cmd_rec = [
                sys.executable,
                str(ROOT / "tools" / "demo_m5_vibe_tui_rex.py"),
                "record",
                "--out-dir",
                str(out_dir),
                "--waves",
                "1,2,4,8",
                "--no-rex",
                "--mock",
            ]
            p_rec = subprocess.run(cmd_rec, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(
                p_rec.returncode,
                0,
                msg=f"mock record failed:\nstdout={p_rec.stdout}\nstderr={p_rec.stderr}",
            )
            for req in ("board.jsonl", "manifest.json", "summary.json", "vibe_0.cast", "vibe_1.cast", "vibe_2.cast", "vibe_3.cast"):
                self.assertTrue((out_dir / req).is_file(), msg=f"Missing bundle file {req}")

            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["waves"], [1, 2, 4, 8])
            self.assertEqual(summary["total_agents"], 15)
            self.assertEqual(summary["total_passed"], 15)

            # Verify --headless replay verifier
            cmd_rep = [
                sys.executable,
                str(ROOT / "tools" / "demo_m5_vibe_tui_rex.py"),
                "replay",
                str(out_dir),
                "--headless",
            ]
            p_rep = subprocess.run(cmd_rep, cwd=str(ROOT), capture_output=True, text=True, check=False)
            self.assertEqual(p_rep.returncode, 0, msg=f"headless replay failed: {p_rep.stderr}")
            rep = json.loads(p_rep.stdout)
            self.assertTrue(rep["ok"])
            self.assertTrue(rep["board_finished"])
            self.assertEqual(rep["left_panes"], ["bars", "header", "log", "scores"])
            self.assertEqual(len(rep["casts"]), 4)
            for c in rep["casts"]:
                self.assertTrue(c["exists"])
                self.assertTrue(c["monotonic"])
                self.assertGreater(c["events"], 0)

            # Verify replay-pane directly on a cast file (fast speed, no go-flag)
            p_play = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "demo_m5_vibe_tui_rex.py"),
                    "replay-pane",
                    "--cast-path",
                    str(out_dir / "vibe_0.cast"),
                    "--speed",
                    "50.0",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            self.assertEqual(p_play.returncode, 0, msg=f"replay-pane failed: {p_play.stderr}")
            self.assertIn("Mistral Vibe", strip_ansi(p_play.stdout))


if __name__ == "__main__":
    unittest.main(verbosity=2)
