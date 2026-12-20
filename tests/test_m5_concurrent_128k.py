#!/usr/bin/env python3
"""
Regression test for M5 multi-slot concurrent 4x128K retrieval isolation & VMM budgeting.

Certifies against a live `build/sparkles_server --arch m5`:
  1. Fires 4 barrier-synchronized simultaneous ~128K-token retrieval requests
     (crossing the >72,817-token SDSA score-scratch overlap boundary under ragged superbatch).
  2. Each request uses a distinct haystack salt & vocabulary stream (preventing prefix-cache
     sharing across slots) and embeds a distinct unique passkey at a different depth
     (15%, 40%, 65%, 85%).
  3. Verifies:
     - 0 HTTP errors (all 4 requests succeed with HTTP 200)
     - 4/4 exact unique passkey retrieval
     - 0 cross-request leakage (no slot's passkey appears in any other slot's output)
     - 0 shared prefix-cache hits across the 4 salted prompts (`cached_tokens == 0`)
     - `lazy_graph_captures == 0` throughout and at idle
     - Peak UMA usage <= 112.0 GiB and peak `gpu_allocated_gb <= 112.0`
     - Clean SIGTERM exit code 0 (when launched by this harness)
"""
from __future__ import annotations

import argparse
import atexit
import concurrent.futures
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.environ.get("M5_MODEL", str(ROOT / "models" / "Mistral-5-Nano"))
DEFAULT_SERVER = str(ROOT / "build" / "sparkles_server")

SLOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slot_label": "slot_A",
        "depth_frac": 0.15,
        "passkey": "ORBITAL-QUARTZ-482917",
        "salt": "ALPHA-HYDRO-TELEMETRY",
        "nouns": ("turbine", "reservoir", "sluice", "manometer", "conduit", "spillway", "impeller", "aerator"),
        "verbs": ("calibrated", "logged", "stabilized", "verified", "monitored", "regulated", "measured", "recorded"),
        "sites": ("NorthBasin", "CascadeDock", "GraniteWeir", "FjordIntake", "DeltaLock", "GlacierBay"),
    },
    {
        "slot_label": "slot_B",
        "depth_frac": 0.40,
        "passkey": "COBALT-FALCON-739154",
        "salt": "BRAVO-ASTRO-CATALOG",
        "nouns": ("spectrometer", "ephemeris", "coronagraph", "parsec", "bolometer", "photometer", "zenith", "azimuth"),
        "verbs": ("charted", "indexed", "observed", "aligned", "triangulated", "tracked", "archived", "scanned"),
        "sites": ("AtacamaDome", "ParanalRidge", "MaunaPeak", "LaPalmaArray", "SutherlandPost", "KittStation"),
    },
    {
        "slot_label": "slot_C",
        "depth_frac": 0.65,
        "passkey": "AMBER-SOLSTICE-615802",
        "salt": "CHARLIE-BOTANY-LEDGER",
        "nouns": ("herbarium", "mycelium", "chloroplast", "cambium", "rhizome", "conifer", "bryophyte", "lichen"),
        "verbs": ("cataloged", "pressed", "sampled", "sequenced", "grafted", "cultivated", "annotated", "preserved"),
        "sites": ("KewGlasshouse", "CloudForest", "TaigaPlot", "SavannaTransect", "EstuaryMarsh", "AlpineMeadow"),
    },
    {
        "slot_label": "slot_D",
        "depth_frac": 0.85,
        "passkey": "VERDANT-CIPHER-294638",
        "salt": "DELTA-GEOLOGY-SURVEY",
        "nouns": ("basalt", "feldspar", "stratigraphy", "seismograph", "olivine", "caldera", "batholith", "quartzite"),
        "verbs": ("cored", "assayed", "mapped", "fractured", "dated", "drilled", "profiled", "sectioned"),
        "sites": ("RiftValley", "ShieldOutcrop", "CanyonBench", "AtollShelf", "TrenchMargin", "PlateauScarp"),
    },
)

_ACTIVE_PROCS: list[tuple[subprocess.Popen, Path | None]] = []


def _cleanup_all() -> None:
    for proc, log_path in list(_ACTIVE_PROCS):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15.0)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
        if log_path and log_path.exists():
            try:
                log_path.unlink()
            except OSError:
                pass
    _ACTIVE_PROCS.clear()


atexit.register(_cleanup_all)


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def read_uma_used_gib() -> float:
    """Read host/UMA used memory in GiB from /proc/meminfo (MemTotal - MemAvailable)."""
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
    except OSError:
        return 0.0
    if mem_total_kb <= 0:
        return 0.0
    return max(0.0, float(mem_total_kb - mem_avail_kb) / (1024.0 * 1024.0))


def http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200, f"GET {url} returned HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            assert resp.status == 200, f"POST {url} returned HTTP {resp.status}"
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise AssertionError(f"POST {url} returned HTTP {exc.code}: {raw[:1000]}") from exc


def make_haystack_line(spec: dict[str, Any], line_idx: int) -> str:
    nouns = spec["nouns"]
    verbs = spec["verbs"]
    sites = spec["sites"]
    salt = spec["salt"]
    n0 = nouns[line_idx % len(nouns)]
    n1 = nouns[(line_idx * 3 + 1) % len(nouns)]
    v0 = verbs[(line_idx * 5 + 2) % len(verbs)]
    s0 = sites[(line_idx * 7 + 3) % len(sites)]
    val_a = (line_idx * 37 + 19) % 997
    val_b = (line_idx * 53 + 11) % 883
    return (
        f"[{salt} #{line_idx:05d}] Station {s0} {v0} {n0} and {n1} "
        f"reading={val_a}.{val_b:03d} nominal status ok.\n"
    )


def build_prompt_for_spec(spec: dict[str, Any], num_lines: int) -> str:
    depth_frac = float(spec["depth_frac"])
    needle_idx = max(1, min(num_lines - 1, int(round(num_lines * depth_frac))))
    salt = spec["salt"]
    passkey = spec["passkey"]

    header = (
        f"ARCHIVE STREAM: {salt}\n"
        f"Read the entire log carefully. Exactly one record contains the secret verification passkey "
        f"for {salt}.\n\n"
    )
    needle_line = (
        f"\n*** PRIORITY RECORD [{salt}] *** "
        f"The secret verification passkey for {salt} is: {passkey} "
        f"*** END PRIORITY RECORD ***\n\n"
    )
    footer = (
        f"\nQUESTION: What is the exact secret verification passkey for {salt}? "
        f"Reply with ONLY the exact passkey string and nothing else."
    )

    parts = [header]
    for idx in range(num_lines):
        if idx == needle_idx:
            parts.append(needle_line)
        parts.append(make_haystack_line(spec, idx))
    parts.append(footer)
    return "".join(parts)


def calibrate_num_lines(base_url: str, spec: dict[str, Any], target_tokens: int) -> tuple[int, int]:
    """Use POST /tokenize on a small probe to accurately size the prompt to ~target_tokens."""
    probe_lines = 64
    probe_prompt = build_prompt_for_spec(spec, probe_lines)
    resp = http_post_json(
        f"{base_url}/tokenize",
        {"prompt": probe_prompt, "add_special_tokens": True},
        timeout=30.0,
    )
    probe_toks = int(resp.get("count") or len(resp.get("tokens") or []))
    assert probe_toks > 100, f"Unexpected probe token count: {resp}"

    # Reserve ~128 tokens for chat wrapper + header/footer overhead.
    toks_per_line = max(1.0, (probe_toks - 80.0) / float(probe_lines))
    est_lines = max(probe_lines, int(round((target_tokens - 160) / toks_per_line)))

    # One exact verification pass via /tokenize so we land tightly around target_tokens.
    cand_prompt = build_prompt_for_spec(spec, est_lines)
    cand_resp = http_post_json(
        f"{base_url}/tokenize",
        {"prompt": cand_prompt, "add_special_tokens": True},
        timeout=60.0,
    )
    cand_toks = int(cand_resp.get("count") or len(cand_resp.get("tokens") or []))
    if abs(cand_toks - target_tokens) > 2048 and cand_toks > 0:
        est_lines = max(probe_lines, int(round(est_lines * (float(target_tokens) / float(cand_toks)))))
        cand_prompt = build_prompt_for_spec(spec, est_lines)
        cand_resp = http_post_json(
            f"{base_url}/tokenize",
            {"prompt": cand_prompt, "add_special_tokens": True},
            timeout=60.0,
        )
        cand_toks = int(cand_resp.get("count") or len(cand_resp.get("tokens") or []))
    return est_lines, cand_toks


def launch_server(
    server_bin: str,
    model_path: str,
    port: int,
    max_batch: int,
    max_ctx: int,
    extra_args: list[str],
    ready_timeout: float = 240.0,
) -> tuple[subprocess.Popen, str, dict[str, Any]]:
    actual_port = port if port > 0 else pick_free_port()
    base = f"http://127.0.0.1:{actual_port}"
    cmd = [
        server_bin,
        "--arch", "m5",
        "--model", model_path,
        "--host", "127.0.0.1",
        "--port", str(actual_port),
        "--max-batch", str(max_batch),
        "--max-ctx", str(max_ctx),
    ] + extra_args
    print(f"[M5-4x128K] Launching: {' '.join(cmd)}", flush=True)
    log_path = Path(tempfile.gettempdir()) / f"m5_concurrent_128k_{os.getpid()}_{actual_port}.log"
    log_fh = open(log_path, "w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    log_fh.close()
    proc._m5_log_path = log_path  # type: ignore[attr-defined]
    _ACTIVE_PROCS.append((proc, log_path))

    t0 = time.monotonic()
    while time.monotonic() - t0 < ready_timeout:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(
                f"sparkles_server exited early (rc={proc.returncode}):\n{log_txt[-4000:]}"
            )
        try:
            health = http_get_json(f"{base}/health", timeout=3.0)
            if health.get("status") == "ok":
                print(
                    f"[M5-4x128K] Ready in {time.monotonic() - t0:.1f}s "
                    f"(arch={health.get('model_arch')}, variant={health.get('m5_variant')}, "
                    f"kv_fp8={health.get('kv_fp8')}, mtp={health.get('mtp_enabled')}, "
                    f"gpu_gb={float(health.get('gpu_allocated_gb', 0.0)):.2f}, "
                    f"uma_gb={read_uma_used_gib():.2f}, "
                    f"lazy_caps={health.get('lazy_graph_captures')})",
                    flush=True,
                )
                return proc, base, health
        except Exception:
            time.sleep(0.3)

    stop_server(proc)
    raise RuntimeError(f"sparkles_server timed out waiting for /health after {ready_timeout:.0f}s")


def stop_server(proc: subprocess.Popen, timeout: float = 30.0) -> tuple[int, str]:
    log_path: Path | None = getattr(proc, "_m5_log_path", None)
    _ACTIVE_PROCS[:] = [(p, lp) for (p, lp) in _ACTIVE_PROCS if p is not proc]
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10.0)
    log_txt = ""
    if log_path and log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="replace")
        try:
            log_path.unlink()
        except OSError:
            pass
    return int(proc.returncode or 0), log_txt


def verify_slot_results(
    results: list[dict[str, Any]],
    specs: tuple[dict[str, Any], ...],
    min_prompt_tokens: int,
) -> dict[str, Any]:
    """Validate 4/4 exact unique passkey retrieval and 0 cross-request leakage."""
    assert len(results) == len(specs), f"Expected {len(specs)} results, got {len(results)}"
    all_passkeys = [s["passkey"] for s in specs]
    exact_hits = 0
    leakage_events: list[str] = []

    for res, spec in zip(results, specs):
        label = spec["slot_label"]
        expected = spec["passkey"]
        combined_out = (res.get("content") or "") + "\n" + (res.get("reasoning_content") or "")
        prompt_toks = int(res.get("prompt_tokens", 0))
        cached_toks = int(res.get("cached_tokens", 0))

        assert prompt_toks >= min_prompt_tokens, (
            f"{label}: prompt_tokens={prompt_toks} < min_prompt_tokens={min_prompt_tokens}"
        )
        assert cached_toks == 0, (
            f"{label}: expected cached_tokens == 0 for uniquely salted haystack, got {cached_toks}"
        )
        if expected in combined_out:
            exact_hits += 1
        else:
            raise AssertionError(
                f"{label} (depth={spec['depth_frac']:.0%}): MISSED expected passkey {expected!r}; "
                f"reply={res.get('content')!r}"
            )
        for other_pk in all_passkeys:
            if other_pk != expected and other_pk in combined_out:
                leakage_events.append(f"{label} leaked {other_pk!r}")

    assert not leakage_events, f"Cross-request passkey leakage detected: {leakage_events}"
    assert exact_hits == len(specs), f"Expected {len(specs)}/{len(specs)} exact hits, got {exact_hits}"
    return {
        "exact_hits": exact_hits,
        "total_slots": len(specs),
        "leakage_count": len(leakage_events),
    }


def run_concurrent_128k(
    base_url: str,
    target_tokens: int = 128000,
    max_uma_gib: float = 112.0,
    request_timeout: float = 600.0,
) -> dict[str, Any]:
    h_before = http_get_json(f"{base_url}/health")
    assert h_before.get("status") == "ok", f"/health not ok: {h_before}"
    assert h_before.get("model_arch") == "m5", f"Expected model_arch=='m5', got {h_before.get('model_arch')}"
    assert int(h_before.get("lazy_graph_captures", -1)) == 0, f"Pre-run lazy_graph_captures != 0: {h_before}"

    # Size each uniquely salted prompt to ~target_tokens using pure-CPU /tokenize.
    prompts: list[str] = []
    cal_tokens: list[int] = []
    for spec in SLOT_SPECS:
        n_lines, tok_cnt = calibrate_num_lines(base_url, spec, target_tokens)
        prompts.append(build_prompt_for_spec(spec, n_lines))
        cal_tokens.append(tok_cnt)
        print(
            f"[M5-4x128K] Prepared {spec['slot_label']} (depth={spec['depth_frac']:.0%}, "
            f"lines={n_lines}, est_tokens={tok_cnt}, passkey={spec['passkey']})",
            flush=True,
        )

    # Background UMA + /health peak monitor while all 4 requests execute.
    stop_mon = threading.Event()
    mon_state: dict[str, Any] = {
        "peak_uma_gib": read_uma_used_gib(),
        "peak_gpu_allocated_gb": float(h_before.get("gpu_allocated_gb", 0.0)),
        "max_active_slots": 0,
        "max_lazy_graph_captures": int(h_before.get("lazy_graph_captures", 0)),
        "samples": 0,
    }

    def monitor_loop() -> None:
        while not stop_mon.is_set():
            uma = read_uma_used_gib()
            if uma > mon_state["peak_uma_gib"]:
                mon_state["peak_uma_gib"] = uma
            try:
                h = http_get_json(f"{base_url}/health", timeout=3.0)
                gpu_gb = float(h.get("gpu_allocated_gb", 0.0))
                if gpu_gb > mon_state["peak_gpu_allocated_gb"]:
                    mon_state["peak_gpu_allocated_gb"] = gpu_gb
                act = int(h.get("active_slots", 0))
                if act > mon_state["max_active_slots"]:
                    mon_state["max_active_slots"] = act
                lazy = int(h.get("lazy_graph_captures", 0))
                if lazy > mon_state["max_lazy_graph_captures"]:
                    mon_state["max_lazy_graph_captures"] = lazy
                mon_state["samples"] += 1
            except Exception:
                pass
            stop_mon.wait(0.5)

    mon_thread = threading.Thread(target=monitor_loop, daemon=True)
    mon_thread.start()

    barrier = threading.Barrier(len(SLOT_SPECS))

    def worker(idx: int) -> dict[str, Any]:
        spec = SLOT_SPECS[idx]
        payload = {
            "messages": [{"role": "user", "content": prompts[idx]}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "max_tokens": 64,
        }
        barrier.wait()
        t_req = time.monotonic()
        resp = http_post_json(
            f"{base_url}/v1/chat/completions",
            payload,
            timeout=request_timeout,
        )
        elapsed_s = time.monotonic() - t_req
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = resp.get("usage") or {}
        ptd = usage.get("prompt_tokens_details") or {}
        return {
            "slot_label": spec["slot_label"],
            "depth_frac": spec["depth_frac"],
            "expected_passkey": spec["passkey"],
            "content": str(msg.get("content") or ""),
            "reasoning_content": str(msg.get("reasoning_content") or ""),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "cached_tokens": int(ptd.get("cached_tokens", 0)),
            "elapsed_s": round(elapsed_s, 3),
        }

    wall_t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(SLOT_SPECS)) as pool:
            futs = [pool.submit(worker, i) for i in range(len(SLOT_SPECS))]
            results = [f.result() for f in futs]
    finally:
        stop_mon.set()
        mon_thread.join(timeout=5.0)
    wall_s = time.monotonic() - wall_t0

    # Wait briefly for scheduler slot drain.
    h_after = http_get_json(f"{base_url}/health")
    drain_deadline = time.monotonic() + 3.0
    while int(h_after.get("active_slots", 0)) > 0 and time.monotonic() < drain_deadline:
        time.sleep(0.05)
        h_after = http_get_json(f"{base_url}/health")

    final_uma = read_uma_used_gib()
    if final_uma > mon_state["peak_uma_gib"]:
        mon_state["peak_uma_gib"] = final_uma
    final_gpu_gb = float(h_after.get("gpu_allocated_gb", 0.0))
    if final_gpu_gb > mon_state["peak_gpu_allocated_gb"]:
        mon_state["peak_gpu_allocated_gb"] = final_gpu_gb
    final_lazy = int(h_after.get("lazy_graph_captures", -1))

    # Require each request to be well above the 72,817-token SDSA scratch overlap boundary
    # (for default 128K target, >= 120,000 tokens; scales proportionally if --target-tokens is overridden).
    min_prompt_tokens = int(target_tokens * 0.92)
    verdict = verify_slot_results(results, SLOT_SPECS, min_prompt_tokens=min_prompt_tokens)

    assert final_lazy == 0 and mon_state["max_lazy_graph_captures"] == 0, (
        f"lazy_graph_captures != 0 (max={mon_state['max_lazy_graph_captures']}, final={final_lazy})"
    )
    assert int(h_after.get("active_slots", -1)) == 0, f"Expected active_slots == 0 at idle: {h_after}"
    assert mon_state["peak_gpu_allocated_gb"] <= max_uma_gib, (
        f"Peak gpu_allocated_gb={mon_state['peak_gpu_allocated_gb']:.2f} > {max_uma_gib:.1f} GiB"
    )
    assert mon_state["peak_uma_gib"] <= max_uma_gib, (
        f"Peak UMA={mon_state['peak_uma_gib']:.2f} > {max_uma_gib:.1f} GiB"
    )

    total_prompt_tokens = sum(r["prompt_tokens"] for r in results)
    return {
        "all_passed": True,
        "verdict": verdict,
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "agg_prefill_tok_s": round(total_prompt_tokens / max(wall_s, 1e-6), 1),
        "peak_uma_gib": round(mon_state["peak_uma_gib"], 3),
        "peak_gpu_allocated_gb": round(mon_state["peak_gpu_allocated_gb"], 3),
        "final_gpu_allocated_gb": round(final_gpu_gb, 3),
        "max_active_slots": mon_state["max_active_slots"],
        "lazy_graph_captures": final_lazy,
        "monitor_samples": mon_state["samples"],
        "slots": results,
    }


def run_self_test() -> int:
    prompts = [build_prompt_for_spec(s, 40) for s in SLOT_SPECS]
    # Verify all 4 prefixes diverge immediately (zero shared prefix-cache pages possible).
    first_lines = [p.splitlines()[0] for p in prompts]
    assert len(set(first_lines)) == 4, f"Expected 4 unique headers, got {first_lines}"
    # Verify each prompt contains ONLY its own passkey at approximately the requested depth.
    all_pks = [s["passkey"] for s in SLOT_SPECS]
    for p, spec in zip(prompts, SLOT_SPECS):
        pos = p.find(spec["passkey"])
        assert pos > 0, f"Missing own passkey in {spec['slot_label']}"
        frac = pos / float(len(p))
        assert abs(frac - float(spec["depth_frac"])) < 0.12, (
            f"{spec['slot_label']} needle depth {frac:.2f} too far from {spec['depth_frac']:.2f}"
        )
        for other in all_pks:
            if other != spec["passkey"]:
                assert other not in p, f"Prompt {spec['slot_label']} contains foreign passkey {other}"

    # Positive verify_slot_results check.
    good = [
        {
            "content": s["passkey"],
            "reasoning_content": "",
            "prompt_tokens": 128000,
            "cached_tokens": 0,
        }
        for s in SLOT_SPECS
    ]
    v = verify_slot_results(good, SLOT_SPECS, min_prompt_tokens=120000)
    assert v["exact_hits"] == 4 and v["leakage_count"] == 0

    # Negative cross-request leakage check.
    leaked = [dict(r) for r in good]
    leaked[1]["content"] = f"{SLOT_SPECS[1]['passkey']} {SLOT_SPECS[0]['passkey']}"
    try:
        verify_slot_results(leaked, SLOT_SPECS, min_prompt_tokens=120000)
        raise RuntimeError("Expected leakage assertion to fire")
    except AssertionError as exc:
        assert "leakage" in str(exc).lower()

    print("[M5-4x128K] Self-test PASS (4 unique salted prompts, depth check, leak detector)", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="M5 concurrent 4x128K retrieval isolation & VMM regression test")
    ap.add_argument("--server", default=DEFAULT_SERVER, help="Path to sparkles_server binary")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Mistral 5 model directory")
    ap.add_argument("--base-url", default="", help="Use an already-running server URL instead of launching")
    ap.add_argument("--port", type=int, default=0, help="Server TCP port (0 = auto free port)")
    ap.add_argument("--max-batch", type=int, default=4, help="Server --max-batch (default: 4)")
    ap.add_argument("--max-ctx", type=int, default=262144, help="Server --max-ctx (default: 262144)")
    ap.add_argument("--target-tokens", type=int, default=128000, help="Target prompt tokens per slot (default: 128000)")
    ap.add_argument("--max-uma-gib", type=float, default=112.0, help="Peak UMA/GPU ceiling in GiB (default: 112.0)")
    ap.add_argument("--extra-args", default="--no-vision", help="Extra backend CLI flags (quoted string)")
    ap.add_argument("--ready-timeout", type=float, default=240.0, help="Server /health timeout in seconds")
    ap.add_argument("--request-timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-test and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    proc: subprocess.Popen | None = None
    try:
        if args.base_url:
            base = args.base_url.rstrip("/")
        else:
            extra_args = shlex.split(args.extra_args) if args.extra_args else []
            proc, base, _ = launch_server(
                server_bin=args.server,
                model_path=args.model,
                port=args.port,
                max_batch=args.max_batch,
                max_ctx=args.max_ctx,
                extra_args=extra_args,
                ready_timeout=args.ready_timeout,
            )

        summary = run_concurrent_128k(
            base_url=base,
            target_tokens=args.target_tokens,
            max_uma_gib=args.max_uma_gib,
            request_timeout=args.request_timeout,
        )

        if proc is not None:
            rc, _ = stop_server(proc)
            proc = None
            summary["sigterm_exit_code"] = rc
            assert rc == 0, f"Expected clean SIGTERM exit code 0, got {rc}"

        print("\n=== M5 CONCURRENT 4x128K SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        print(
            f"M5 CONCURRENT 4x128K PASS: {summary['verdict']['exact_hits']}/{summary['verdict']['total_slots']} "
            f"exact retrieval, 0 leakage, peak_uma={summary['peak_uma_gib']:.2f} GiB, "
            f"peak_gpu={summary['peak_gpu_allocated_gb']:.2f} GiB, wall={summary['wall_s']:.1f}s!",
            flush=True,
        )
        return 0
    finally:
        if proc is not None:
            stop_server(proc)


if __name__ == "__main__":
    sys.exit(main())
