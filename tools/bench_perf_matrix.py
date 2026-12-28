#!/usr/bin/env python3
"""Stage 3 2D Context x Concurrency Performance Matrix Harness for Sparkles.

Systematically maps (context_length x concurrency) across OpenAI-compatible
HTTP/SSE serving endpoints (e.g. Qwen4-35B-A3B and Mistral 5 Nano on DGX Spark
GB10) while enforcing strict pre-flight and live 1 Hz UMA/thermal guardrails.

Stdlib-only (Python 3.12+), zero third-party dependencies.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
import http.client
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time
from typing import Any, Callable
import urllib.parse

SCHEMA_VERSION = "1.0"

DEFAULT_CONTEXTS = (
    256,
    8192,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
)
DEFAULT_CONCURRENCIES = (1, 2, 4, 8, 16, 32)
ALL_MODES = (
    "cold_prefill",
    "warm_replay",
    "decode_greedy",
    "decode_sampled",
    "decode_steady_greedy",
    "decode_steady_sampled",
    "mixed_stagger",
)
DEFAULT_MODES = (
    "cold_prefill",
    "warm_replay",
    "decode_greedy",
    "decode_sampled",
)

# Conservative GB10 (119.6 GiB UMA) arch defaults for pre-flight estimation.
ARCH_DEFAULTS: dict[str, dict[str, Any]] = {
    "m5": {
        "display_name": "Mistral 5 Nano",
        "kv_bytes_per_tok": 6400.0,
        "base_uma_gib": 58.0,
        "default_max_ctx": 1048576,
        "default_max_batch": 32,
        "default_kv_page_tokens": 64,
    },
    "qwen4": {
        "display_name": "Qwen4-35B-A3B",
        "kv_bytes_per_tok": 7200.0,
        "base_uma_gib": 28.0,
        "default_max_ctx": 1048576,
        "default_max_batch": 32,
        "default_kv_page_tokens": 16,
    },
}

VALID_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "content_filter"})

# Distinct vocabulary banks so cold slots have non-overlapping token streams.
_VOCAB_BANKS: tuple[dict[str, tuple[str, ...]], ...] = (
    {
        "domain": ("hydrology", "reservoir", "turbine", "spillway", "manometer", "conduit", "impeller", "aerator"),
        "verb": ("calibrated", "logged", "stabilized", "verified", "monitored", "regulated", "measured", "recorded"),
        "site": ("NorthBasin", "CascadeDock", "GraniteWeir", "FjordIntake", "DeltaLock", "GlacierBay"),
        "unit": ("kPa", "m3s", "rpm", "degC", "mV", "Hz"),
    },
    {
        "domain": ("spectrometer", "ephemeris", "coronagraph", "parsec", "bolometer", "photometer", "zenith", "azimuth"),
        "verb": ("charted", "indexed", "observed", "aligned", "triangulated", "tracked", "archived", "scanned"),
        "site": ("AtacamaDome", "ParanalRidge", "MaunaPeak", "LaPalmaArray", "SutherlandPost", "KittStation"),
        "unit": ("arcsec", "mJy", "nm", "K", "rad", "mag"),
    },
    {
        "domain": ("herbarium", "mycelium", "chloroplast", "cambium", "rhizome", "conifer", "bryophyte", "lichen"),
        "verb": ("cataloged", "pressed", "sampled", "sequenced", "grafted", "cultivated", "annotated", "preserved"),
        "site": ("GlasshouseA", "CloudForest", "TaigaPlot", "SavannaGrid", "EstuaryMarsh", "AlpineMeadow"),
        "unit": ("ppm", "umol", "gL", "pH", "lux", "mm"),
    },
    {
        "domain": ("basalt", "feldspar", "stratigraphy", "seismograph", "olivine", "caldera", "batholith", "quartzite"),
        "verb": ("cored", "assayed", "mapped", "profiled", "dated", "drilled", "fractured", "sectioned"),
        "site": ("RiftValley", "ShieldOutcrop", "CanyonBench", "AtollShelf", "TrenchMargin", "PlateauScarp"),
        "unit": ("MPa", "km", "gCm3", "mGal", "nT", "Ma"),
    },
    {
        "domain": ("capacitor", "inductor", "oscillator", "waveguide", "attenuator", "rectifier", "modulator", "coupler"),
        "verb": ("biased", "swept", "terminated", "coupled", "filtered", "clocked", "shielded", "probed"),
        "site": ("BenchOne", "ChamberB", "RackFour", "BaySeven", "VaultNine", "NodeTwelve"),
        "unit": ("dBm", "GHz", "pF", "nH", "uA", "ns"),
    },
    {
        "domain": ("freighter", "manifest", "ballast", "bulkhead", "mooring", "gantry", "transponder", "buoyancy"),
        "verb": ("berthed", "dispatched", "stowed", "cleared", "routed", "inspected", "piloted", "tallied"),
        "site": ("PierNorth", "ChannelEast", "BasinSouth", "AnchorageWest", "LockAlpha", "BerthDelta"),
        "unit": ("knots", "TEU", "tonnes", "nmile", "hPa", "deg"),
    },
)


def format_ctx_label(ctx: int) -> str:
    if ctx == 256:
        return "short(256)"
    if ctx % 1048576 == 0:
        return f"{ctx // 1048576}M"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def parse_context_token(raw: str) -> int:
    s = raw.strip().lower()
    if not s:
        raise ValueError("Empty context token")
    if s == "short":
        return 256
    if s.endswith("m"):
        val = float(s[:-1])
        return int(round(val * 1048576))
    if s.endswith("k"):
        val = float(s[:-1])
        return int(round(val * 1024))
    val_i = int(s)
    if val_i <= 0:
        raise ValueError(f"Context length must be positive, got {raw!r}")
    return val_i


def parse_contexts_arg(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        val = parse_context_token(part)
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("No valid context lengths specified")
    return out


def parse_concurrencies_arg(raw: str) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s.startswith("c"):
            s = s[1:]
        val = int(s)
        if val <= 0:
            raise ValueError(f"Concurrency must be positive, got {part!r}")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("No valid concurrency levels specified")
    return out


def parse_modes_arg(raw: str) -> list[str]:
    out: list[str] = []
    for part in raw.split(","):
        s = part.strip().lower()
        if not s:
            continue
        if s == "all":
            for m in ALL_MODES:
                if m not in out:
                    out.append(m)
            continue
        if s not in ALL_MODES:
            raise ValueError(f"Unknown mode {part!r}; valid modes: {', '.join(ALL_MODES)}")
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError("No valid modes specified")
    return out


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (max(0.0, min(100.0, p)) / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(xs[lo])
    frac = k - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def read_uma_used_gib(meminfo_path: str = "/proc/meminfo") -> float:
    """Read host/UMA used memory in GiB from /proc/meminfo (MemTotal - MemAvailable)."""
    mem_total_kb = 0
    mem_avail_kb = 0
    try:
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                if mem_total_kb > 0 and mem_avail_kb > 0:
                    break
    except OSError:
        return 0.0
    if mem_total_kb <= 0:
        return 0.0
    return max(0.0, float(mem_total_kb - mem_avail_kb) / (1024.0 * 1024.0))


def read_gpu_temp_c(timeout: float = 2.0) -> float | None:
    """Read GPU0 temperature in Celsius via nvidia-smi if available."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s:
                return float(s)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None


def is_degenerate_text(text: str) -> bool:
    """Detect empty or trivially collapsed completions."""
    stripped = text.strip()
    if not stripped:
        return True
    if len(stripped) >= 32:
        # Check if >92% of characters are a single repeated character.
        counts: dict[str, int] = {}
        for ch in stripped:
            counts[ch] = counts.get(ch, 0) + 1
        max_freq = max(counts.values())
        if max_freq / len(stripped) > 0.92:
            return True
    return False


@dataclass
class PreflightEstimate:
    ctx: int
    concurrency: int
    base_uma_gib: float
    kv_bytes_per_tok: float
    kv_headroom_factor: float
    kv_est_gib: float
    projected_uma_gib: float
    uma_ceiling_gib: float
    max_ctx: int | None
    max_batch: int | None
    kv_pages_needed: int | None
    kv_pages_total: int | None
    status: str  # "RUN" | "SKIPPED_UMA" | "SKIPPED_CAP"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class RequestMetric:
    slot_idx: int
    launch_delay_ms: float
    http_status: int
    error: str | None
    finish_reason: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    output_chars: int
    degenerate: bool
    ttft_ms: float | None
    total_ms: float
    decode_ms: float
    stream_prefill_tok_s: float
    stream_decode_tok_s: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    max_gap_ms: float
    itl_count: int
    t_start: float = 0.0
    t_first_token: float | None = None
    t_last_token: float | None = None
    t_end: float = 0.0
    itls_ms: list[float] = field(default_factory=list, repr=False)
    token_timestamps: list[float] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_idx": self.slot_idx,
            "launch_delay_ms": round(self.launch_delay_ms, 3),
            "http_status": self.http_status,
            "error": self.error,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "output_chars": self.output_chars,
            "degenerate": self.degenerate,
            "ttft_ms": round(self.ttft_ms, 3) if self.ttft_ms is not None else None,
            "total_ms": round(self.total_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "stream_prefill_tok_s": round(self.stream_prefill_tok_s, 3),
            "stream_decode_tok_s": round(self.stream_decode_tok_s, 3),
            "itl_p50_ms": round(self.itl_p50_ms, 3),
            "itl_p95_ms": round(self.itl_p95_ms, 3),
            "itl_p99_ms": round(self.itl_p99_ms, 3),
            "max_gap_ms": round(self.max_gap_ms, 3),
            "itl_count": self.itl_count,
        }


@dataclass
class HealthDiff:
    delta_lazy_graph_captures: int = 0
    gpu_alloc_gb_before: float | None = None
    gpu_alloc_gb_after: float | None = None
    kv_pages_used_before: int | None = None
    kv_pages_used_after: int | None = None
    kv_pages_total: int | None = None
    delta_prefix_cache_hits: int = 0
    delta_total_cached_tokens: int = 0
    delta_spec_drafted_tokens: int = 0
    delta_spec_accepted_tokens: int = 0
    delta_lm_head_q2_fallbacks: int = 0
    delta_mixed_piggyback_waves: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def compute_health_diff(before: dict[str, Any], after: dict[str, Any]) -> HealthDiff:
    def _opt_float(d: dict[str, Any], *keys: str) -> float | None:
        for k in keys:
            v = d.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None

    def _opt_int(d: dict[str, Any], *keys: str) -> int | None:
        for k in keys:
            v = d.get(k)
            if v is not None:
                try:
                    return int(v)
                except (TypeError, ValueError):
                    return None
        return None

    def _delta_int(key: str) -> int:
        b = _opt_int(before, key)
        a = _opt_int(after, key)
        if b is None or a is None:
            return 0
        return a - b

    return HealthDiff(
        delta_lazy_graph_captures=_delta_int("lazy_graph_captures"),
        gpu_alloc_gb_before=_opt_float(before, "gpu_allocated_gb", "gpu_alloc_gb"),
        gpu_alloc_gb_after=_opt_float(after, "gpu_allocated_gb", "gpu_alloc_gb"),
        kv_pages_used_before=_opt_int(before, "kv_pages_used"),
        kv_pages_used_after=_opt_int(after, "kv_pages_used"),
        kv_pages_total=_opt_int(after, "kv_pages_total") or _opt_int(before, "kv_pages_total"),
        delta_prefix_cache_hits=_delta_int("prefix_cache_hits"),
        delta_total_cached_tokens=_delta_int("total_cached_tokens"),
        delta_spec_drafted_tokens=_delta_int("spec_drafted_tokens"),
        delta_spec_accepted_tokens=_delta_int("spec_accepted_tokens"),
        delta_lm_head_q2_fallbacks=_delta_int("lm_head_q2_fallbacks"),
        delta_mixed_piggyback_waves=_delta_int("mixed_piggyback_waves"),
    )


@dataclass
class ModeResult:
    mode: str
    status: str  # "OK" | "ERROR" | "ABORTED_SAFETY"
    wall_ms: float
    ok_requests: int
    failed_requests: int
    degenerate_requests: int
    total_prompt_tokens: int
    total_cached_tokens: int
    cache_hit_ratio: float
    total_completion_tokens: int
    prefill_agg_tok_s: float
    prefill_per_stream_tok_s: float
    decode_agg_tok_s: float
    decode_per_stream_tok_s: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_mean_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    max_gap_ms: float
    finish_reasons: dict[str, int]
    health_diff: HealthDiff
    requests: list[RequestMetric] = field(default_factory=list)
    note: str = ""
    decode_steady_agg_tok_s: float = 0.0
    steady_overlap_ms: float = 0.0
    itl_steady_p50_ms: float = 0.0
    itl_steady_p99_ms: float = 0.0
    itl_prefill_overlap_p99_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "status": self.status,
            "wall_ms": round(self.wall_ms, 3),
            "ok_requests": self.ok_requests,
            "failed_requests": self.failed_requests,
            "degenerate_requests": self.degenerate_requests,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "cache_hit_ratio": round(self.cache_hit_ratio, 4),
            "total_completion_tokens": self.total_completion_tokens,
            "prefill_agg_tok_s": round(self.prefill_agg_tok_s, 3),
            "prefill_per_stream_tok_s": round(self.prefill_per_stream_tok_s, 3),
            "decode_agg_tok_s": round(self.decode_agg_tok_s, 3),
            "decode_steady_agg_tok_s": round(self.decode_steady_agg_tok_s, 3),
            "steady_overlap_ms": round(self.steady_overlap_ms, 3),
            "decode_per_stream_tok_s": round(self.decode_per_stream_tok_s, 3),
            "ttft_mean_ms": round(self.ttft_mean_ms, 3),
            "ttft_p50_ms": round(self.ttft_p50_ms, 3),
            "ttft_p95_ms": round(self.ttft_p95_ms, 3),
            "ttft_p99_ms": round(self.ttft_p99_ms, 3),
            "itl_mean_ms": round(self.itl_mean_ms, 3),
            "itl_p50_ms": round(self.itl_p50_ms, 3),
            "itl_p95_ms": round(self.itl_p95_ms, 3),
            "itl_p99_ms": round(self.itl_p99_ms, 3),
            "itl_steady_p50_ms": round(self.itl_steady_p50_ms, 3),
            "itl_steady_p99_ms": round(self.itl_steady_p99_ms, 3),
            "itl_prefill_overlap_p99_ms": round(self.itl_prefill_overlap_p99_ms, 3),
            "max_gap_ms": round(self.max_gap_ms, 3),
            "finish_reasons": self.finish_reasons,
            "health_diff": self.health_diff.to_dict(),
            "requests": [r.to_dict() for r in self.requests],
            "note": self.note,
        }


@dataclass
class CellResult:
    ctx: int
    ctx_label: str
    concurrency: int
    status: str  # "OK" | "DRY_RUN" | "SKIPPED_UMA" | "SKIPPED_CAP" | "ABORTED_SAFETY" | "ERROR"
    skip_reason: str
    preflight: PreflightEstimate
    peak_uma_gib: float | None = None
    peak_gpu_temp_c: float | None = None
    health_diff: HealthDiff = field(default_factory=HealthDiff)
    modes: dict[str, ModeResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ctx": self.ctx,
            "ctx_label": self.ctx_label,
            "concurrency": self.concurrency,
            "status": self.status,
            "skip_reason": self.skip_reason,
            "preflight": self.preflight.to_dict(),
            "peak_uma_gib": round(self.peak_uma_gib, 3) if self.peak_uma_gib is not None else None,
            "peak_gpu_temp_c": round(self.peak_gpu_temp_c, 2) if self.peak_gpu_temp_c is not None else None,
            "health_diff": self.health_diff.to_dict(),
            "modes": {k: v.to_dict() for k, v in self.modes.items()},
        }


@dataclass
class Finding:
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM" | "INFO"
    category: str
    ctx: int
    concurrency: int
    mode: str
    metric: str
    value: float
    baseline: float | None
    ratio: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "ctx": self.ctx,
            "ctx_label": format_ctx_label(self.ctx),
            "concurrency": self.concurrency,
            "mode": self.mode,
            "metric": self.metric,
            "value": round(self.value, 4),
            "baseline": round(self.baseline, 4) if self.baseline is not None else None,
            "ratio": round(self.ratio, 4) if self.ratio is not None else None,
            "message": self.message,
        }


class SafetyWatchdog:
    """1 Hz background watchdog monitoring host UMA and optional GPU temperature."""

    def __init__(
        self,
        uma_abort_gib: float,
        temp_abort_c: float,
        poll_interval_s: float = 1.0,
        enable_gpu_telemetry: bool = True,
        uma_reader: Callable[[], float] | None = None,
        temp_reader: Callable[[], float | None] | None = None,
    ) -> None:
        self.uma_abort_gib = float(uma_abort_gib)
        self.temp_abort_c = float(temp_abort_c)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.enable_gpu_telemetry = enable_gpu_telemetry
        self._uma_reader = uma_reader or read_uma_used_gib
        self._temp_reader = temp_reader or read_gpu_temp_c

        self.abort_event = threading.Event()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

        self.abort_reason: str | None = None
        self.global_peak_uma_gib: float = 0.0
        self.global_peak_gpu_temp_c: float | None = None
        self._cell_peak_uma_gib: float = 0.0
        self._cell_peak_gpu_temp_c: float | None = None
        self.last_uma_gib: float = 0.0
        self.last_gpu_temp_c: float | None = None

    def sample_once(self) -> tuple[float, float | None]:
        uma = float(self._uma_reader())
        temp: float | None = None
        if self.enable_gpu_telemetry:
            temp = self._temp_reader()
        with self._lock:
            self.last_uma_gib = uma
            self.last_gpu_temp_c = temp
            if uma > self.global_peak_uma_gib:
                self.global_peak_uma_gib = uma
            if uma > self._cell_peak_uma_gib:
                self._cell_peak_uma_gib = uma
            if temp is not None:
                if self.global_peak_gpu_temp_c is None or temp > self.global_peak_gpu_temp_c:
                    self.global_peak_gpu_temp_c = temp
                if self._cell_peak_gpu_temp_c is None or temp > self._cell_peak_gpu_temp_c:
                    self._cell_peak_gpu_temp_c = temp

            if not self.abort_event.is_set():
                if self.uma_abort_gib > 0.0 and uma > self.uma_abort_gib:
                    self.abort_reason = (
                        f"UMA_ABORT: live UMA {uma:.2f} GiB > abort threshold {self.uma_abort_gib:.2f} GiB"
                    )
                    self.abort_event.set()
                elif temp is not None and self.temp_abort_c > 0.0 and temp > self.temp_abort_c:
                    self.abort_reason = (
                        f"TEMP_ABORT: GPU temp {temp:.1f} C > abort threshold {self.temp_abort_c:.1f} C"
                    )
                    self.abort_event.set()
        return uma, temp

    def reset_cell_peaks(self) -> None:
        uma, temp = self.sample_once()
        with self._lock:
            self._cell_peak_uma_gib = uma
            self._cell_peak_gpu_temp_c = temp

    def get_cell_peaks(self) -> tuple[float, float | None]:
        with self._lock:
            return self._cell_peak_uma_gib, self._cell_peak_gpu_temp_c

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.sample_once()
        self._thread = threading.Thread(target=self._run, name="perf-matrix-watchdog", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            self.sample_once()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.poll_interval_s * 3.0))
            self._thread = None


class SparklesHttpClient:
    """Stdlib http.client wrapper supporting JSON APIs and unbuffered SSE streaming."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 600.0,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme in {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def _make_conn(self, timeout_s: float | None = None) -> http.client.HTTPConnection:
        t = self.timeout_s if timeout_s is None else float(timeout_s)
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=t)
        return http.client.HTTPConnection(self.host, self.port, timeout=t)

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        hdrs = {
            "Accept": "application/json",
            "Connection": "close",
        }
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _full_path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_path}{path}"

    def get_json(self, path: str, timeout_s: float = 15.0) -> tuple[int, dict[str, Any]]:
        conn = self._make_conn(timeout_s=timeout_s)
        try:
            conn.request("GET", self._full_path(path), headers=self._headers())
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return resp.status, {"error": raw[:500]}
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        timeout_s: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        conn = self._make_conn(timeout_s=timeout_s)
        try:
            conn.request(
                "POST",
                self._full_path(path),
                body=body,
                headers=self._headers({"Content-Type": "application/json"}),
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return resp.status, {"error": raw[:500]}
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def stream_chat_completion(
        self,
        payload: dict[str, Any],
        slot_idx: int,
        launch_delay_ms: float = 0.0,
        abort_event: threading.Event | None = None,
        timeout_s: float | None = None,
    ) -> RequestMetric:
        """Send streaming POST /v1/chat/completions and measure exact TTFT & ITLs."""
        req_payload = dict(payload)
        req_payload["stream"] = True
        req_payload.setdefault("stream_options", {"include_usage": True})
        body = json.dumps(req_payload).encode("utf-8")

        conn = self._make_conn(timeout_s=timeout_s)
        t_start = time.perf_counter()
        token_timestamps: list[float] = []
        output_chunks: list[str] = []
        finish_reason: str | None = None
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        http_status = 0
        error: str | None = None

        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            t_start = time.perf_counter()
            conn.request(
                "POST",
                self._full_path("/v1/chat/completions"),
                body=body,
                headers=self._headers(
                    {
                        "Content-Type": "application/json",
                        "Accept": "text/event-stream",
                    }
                ),
            )
            resp = conn.getresponse()
            http_status = int(resp.status)
            if http_status != 200:
                raw_err = resp.read().decode("utf-8", errors="replace")
                error = f"HTTP {http_status}: {raw_err[:300]}"
            else:
                while True:
                    if abort_event is not None and abort_event.is_set():
                        error = "ABORTED_SAFETY"
                        break
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    now = time.perf_counter()
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk, dict) and "error" in chunk and chunk["error"]:
                        err_obj = chunk["error"]
                        if isinstance(err_obj, dict):
                            error = str(err_obj.get("message") or err_obj)
                        else:
                            error = str(err_obj)
                        break

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        pdet = usage.get("prompt_tokens_details")
                        if isinstance(pdet, dict) and pdet.get("cached_tokens") is not None:
                            cached_tokens = int(pdet["cached_tokens"])
                        cdet = usage.get("completion_tokens_details")
                        if isinstance(cdet, dict) and cdet.get("reasoning_tokens") is not None:
                            reasoning_tokens = int(cdet["reasoning_tokens"])

                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        ch0 = choices[0]
                        if isinstance(ch0, dict):
                            fr = ch0.get("finish_reason")
                            if fr is not None:
                                finish_reason = str(fr)
                            delta = ch0.get("delta")
                            piece = ""
                            if isinstance(delta, dict):
                                c_txt = delta.get("content")
                                r_txt = delta.get("reasoning_content")
                                if isinstance(r_txt, str) and r_txt:
                                    piece += r_txt
                                if isinstance(c_txt, str) and c_txt:
                                    piece += c_txt
                            elif isinstance(ch0.get("text"), str) and ch0["text"]:
                                piece = ch0["text"]
                            if piece:
                                token_timestamps.append(now)
                                output_chunks.append(piece)
        except (OSError, http.client.HTTPException, TimeoutError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                conn.close()
            except OSError:
                pass

        t_end = time.perf_counter()
        full_text = "".join(output_chunks)
        if completion_tokens <= 0:
            completion_tokens = len(token_timestamps)

        t_first = token_timestamps[0] if token_timestamps else None
        t_last = token_timestamps[-1] if token_timestamps else None
        ttft_ms = (t_first - t_start) * 1000.0 if t_first is not None else None
        total_ms = max(0.0, (t_end - t_start) * 1000.0)

        itls_ms: list[float] = []
        if len(token_timestamps) >= 2:
            for idx in range(1, len(token_timestamps)):
                itls_ms.append(max(0.0, (token_timestamps[idx] - token_timestamps[idx - 1]) * 1000.0))

        if t_first is not None and t_last is not None and t_last > t_first:
            decode_s = t_last - t_first
            decode_ms = decode_s * 1000.0
            stream_decode_tok_s = (
                float(max(1, completion_tokens - 1)) / decode_s if completion_tokens > 1 else 1.0 / decode_s
            )
        elif t_first is not None and t_end > t_first and completion_tokens > 0:
            decode_s = t_end - t_first
            decode_ms = decode_s * 1000.0
            stream_decode_tok_s = float(completion_tokens) / decode_s
        else:
            decode_ms = 0.0
            stream_decode_tok_s = 0.0

        stream_prefill_tok_s = 0.0
        if ttft_ms is not None and ttft_ms > 0.0 and prompt_tokens > 0:
            stream_prefill_tok_s = float(prompt_tokens) / (ttft_ms / 1000.0)

        degenerate = False
        if error is None:
            if completion_tokens <= 0 or is_degenerate_text(full_text):
                degenerate = True
            elif finish_reason not in VALID_FINISH_REASONS:
                degenerate = True

        return RequestMetric(
            slot_idx=slot_idx,
            launch_delay_ms=launch_delay_ms,
            http_status=http_status,
            error=error,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            output_chars=len(full_text),
            degenerate=degenerate,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            decode_ms=decode_ms,
            stream_prefill_tok_s=stream_prefill_tok_s,
            stream_decode_tok_s=stream_decode_tok_s,
            itl_p50_ms=percentile(itls_ms, 50.0),
            itl_p95_ms=percentile(itls_ms, 95.0),
            itl_p99_ms=percentile(itls_ms, 99.0),
            max_gap_ms=max(itls_ms) if itls_ms else 0.0,
            itl_count=len(itls_ms),
            t_start=t_start,
            t_first_token=t_first,
            t_last_token=t_last,
            t_end=t_end,
            itls_ms=itls_ms,
            token_timestamps=token_timestamps,
        )


class PromptCalibrator:
    """Deterministic prompt generator with exact token-budget calibration (±2%)."""

    def __init__(
        self,
        client: SparklesHttpClient | None,
        model: str,
        use_tokenize: bool = True,
        default_tokens_per_block: float = 28.0,
        default_overhead_tokens: float = 42.0,
    ) -> None:
        self.client = client
        self.model = model
        self.use_tokenize = use_tokenize
        self.tokens_per_block = float(default_tokens_per_block)
        self.overhead_tokens = float(default_overhead_tokens)
        self._tokenize_supported: bool | None = None
        self._calibrated = False
        self._block_count_cache: dict[tuple[int, str, int | None], int] = {}

    @staticmethod
    def build_prompt(
        salt: str,
        num_blocks: int,
        bank_idx: int,
        purpose: str,
        slot_tag: str | None = None,
    ) -> str:
        bank = _VOCAB_BANKS[bank_idx % len(_VOCAB_BANKS)]
        domains = bank["domain"]
        verbs = bank["verb"]
        sites = bank["site"]
        units = bank["unit"]
        nd = len(domains)
        nv = len(verbs)
        ns = len(sites)
        nu = len(units)

        header = (
            f"STREAM-SALT:{salt}\n"
            f"Telemetry archive stream {salt}. Every entry below is a distinct sensor log.\n"
        )
        if purpose == "decode_steady":
            tag = slot_tag or "SLOT-000"
            tag_hash = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(tag))
            sbank = _VOCAB_BANKS[tag_hash % len(_VOCAB_BANKS)]
            s_site = sbank["site"][tag_hash % len(sbank["site"])]
            s_dom = sbank["domain"][(tag_hash // 3) % len(sbank["domain"])]
            footer = (
                f"\nTASK [{salt}|{tag}|{s_site}|{s_dom}]: Provide a thorough, structured technical analysis "
                f"for branch {tag} ({s_site} {s_dom} channel), detailing trends, anomalies, calibration margins, "
                f"and subsystem dependencies observed in archive {salt}. Write at least 160 words in clear prose."
            )
        elif purpose == "decode":
            footer = (
                f"\nTASK [{salt}]: Provide a thorough, structured technical analysis of the trends, "
                f"anomalies, calibration margins, and subsystem dependencies observed in archive {salt}. "
                f"Write at least 160 words in clear prose."
            )
        else:
            footer = (
                f"\nTASK [{salt}]: Acknowledge receipt of archive {salt} and state the final record id."
            )

        # Fast pre-built 128-entry pattern + per-line index so 1M tokens (~36k lines) builds in ~15 ms.
        n_blocks = max(1, int(num_blocks))
        templates = [
            (
                f" {sites[(i * 7 + 3) % ns]} {verbs[(i * 5 + 2) % nv]} "
                f"{domains[i % nd]} and {domains[(i * 3 + 1) % nd]} "
                f"val={(i * 37 + 19) % 997}.{(i * 53 + 11) % 883:03d} {units[i % nu]} nominal.\n"
            )
            for i in range(128)
        ]
        # Include salt prefix on early lines and rolling index on every line to prevent BPE repetition collapse.
        lines = [header]
        lines.extend(
            f"[{salt[:10]}#{idx:06d}]{templates[idx & 127]}" for idx in range(n_blocks)
        )
        lines.append(footer)
        return "".join(lines)

    def count_prompt_tokens(self, prompt: str) -> int | None:
        if self.client is None:
            return None

        # Prefer POST /tokenize when supported.
        if self.use_tokenize and self._tokenize_supported is not False:
            try:
                status, data = self.client.post_json(
                    "/tokenize",
                    {"messages": [{"role": "user", "content": prompt}]},
                    timeout_s=60.0,
                )
                if status == 200 and isinstance(data.get("count"), int):
                    self._tokenize_supported = True
                    return int(data["count"])
                if status == 200 and isinstance(data.get("tokens"), list):
                    self._tokenize_supported = True
                    return len(data["tokens"])
                if status in (404, 405, 501):
                    self._tokenize_supported = False
            except (OSError, http.client.HTTPException, TimeoutError):
                self._tokenize_supported = False

        # Fallback: 1-token chat completion probe to read usage.prompt_tokens.
        try:
            payload: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }
            if self.model:
                payload["model"] = self.model
            status, data = self.client.post_json("/v1/chat/completions", payload, timeout_s=60.0)
            if status == 200:
                usage = data.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                    return int(usage["prompt_tokens"])
        except (OSError, http.client.HTTPException, TimeoutError):
            pass
        return None

    def ensure_calibrated(self) -> None:
        if self._calibrated or self.client is None:
            return
        self._calibrated = True
        p_small = self.build_prompt("CALIB-BASE-SMALL", 4, 0, "prefill")
        p_large = self.build_prompt("CALIB-BASE-LARGE", 64, 0, "prefill")
        t_small = self.count_prompt_tokens(p_small)
        t_large = self.count_prompt_tokens(p_large)
        if t_small is not None and t_large is not None and t_large > t_small:
            slope = float(t_large - t_small) / 60.0
            if slope > 1.0:
                self.tokens_per_block = slope
                self.overhead_tokens = max(0.0, float(t_small) - 4.0 * slope)

    def blocks_for_target(
        self,
        target_tokens: int,
        purpose: str,
        hard_max_tokens: int | None = None,
    ) -> tuple[int, int | None]:
        """Return (num_blocks, measured_tokens_or_None) calibrated within ±2% of target_tokens
        and strictly <= (hard_max_tokens - 128) when hard_max_tokens is set."""
        self.ensure_calibrated()
        cache_key = (target_tokens, purpose, hard_max_tokens)
        if cache_key in self._block_count_cache:
            return self._block_count_cache[cache_key], None

        hi_tol = int(math.ceil(target_tokens * 1.02))
        if hard_max_tokens is not None:
            safe_hard_hi = max(1, int(hard_max_tokens) - 128)
            hi_tol = min(hi_tol, safe_hard_hi)
        aim_tokens = min(target_tokens, hi_tol)
        lo_tol = min(int(math.floor(target_tokens * 0.98)), int(math.floor(hi_tol * 0.98)))

        if hard_max_tokens is not None:
            est_blocks = max(
                1,
                int(math.floor((aim_tokens - self.overhead_tokens) / max(1.0, self.tokens_per_block))),
            )
        else:
            est_blocks = max(
                1,
                int(round((aim_tokens - self.overhead_tokens) / max(1.0, self.tokens_per_block))),
            )
        measured: int | None = None

        # Refine with /tokenize (fast, no GPU prefill) for every unique (target_tokens, purpose, hard_max_tokens).
        if self.client is not None and self.use_tokenize and self._tokenize_supported is not False:
            blocks = est_blocks
            upper_forbidden: int | None = None
            for _ in range(16):
                probe_prompt = self.build_prompt(f"CALIB-T{target_tokens}-{purpose}", blocks, 0, purpose)
                cnt = self.count_prompt_tokens(probe_prompt)
                if cnt is None:
                    break
                measured = cnt
                if lo_tol <= cnt <= hi_tol:
                    est_blocks = blocks
                    break
                if cnt > 0:
                    # Proportional secant update using estimated overhead.
                    body_toks = max(1.0, float(cnt) - self.overhead_tokens)
                    eff_tpb = body_toks / max(1.0, float(blocks))
                    if eff_tpb > 1.0:
                        self.tokens_per_block = eff_tpb

                if cnt > hi_tol:
                    # NEVER exit while over hi_tol (step down cleanly unless already at 1 block).
                    upper_forbidden = blocks if upper_forbidden is None else min(upper_forbidden, blocks)
                    if blocks <= 1:
                        est_blocks = 1
                        break
                    excess_toks = cnt - hi_tol
                    step_down = max(1, int(math.ceil(float(excess_toks) / max(1.0, self.tokens_per_block))))
                    prop_blocks = max(
                        1,
                        int(math.floor((hi_tol - self.overhead_tokens) / max(1.0, self.tokens_per_block))),
                    )
                    new_blocks = min(prop_blocks, max(1, blocks - step_down))
                    if new_blocks >= blocks:
                        new_blocks = max(1, blocks - 1)
                    blocks = new_blocks
                    est_blocks = blocks
                else:
                    new_blocks = max(
                        1,
                        int(round((aim_tokens - self.overhead_tokens) / max(1.0, self.tokens_per_block))),
                    )
                    if upper_forbidden is not None:
                        new_blocks = min(new_blocks, max(1, upper_forbidden - 1))
                    if new_blocks <= blocks:
                        est_blocks = blocks
                        break
                    blocks = new_blocks
                    est_blocks = blocks
        self._block_count_cache[cache_key] = est_blocks
        return est_blocks, measured


def resolve_kv_bytes_per_tok(
    arch: str,
    cli_override: float | None,
    health: dict[str, Any],
) -> tuple[float, str]:
    """Determine conservative KV bytes/token from CLI override, /health, or arch defaults."""
    if cli_override is not None and cli_override > 0.0:
        return float(cli_override), "cli_override"

    if isinstance(health.get("kv_bytes_per_tok"), (int, float)) and float(health["kv_bytes_per_tok"]) > 0.0:
        return float(health["kv_bytes_per_tok"]), "health.kv_bytes_per_tok"

    kv_pages_total = health.get("kv_pages_total")
    kv_page_tokens = health.get("kv_page_tokens")
    kv_pool_gb = health.get("kv_pool_gb")
    if (
        isinstance(kv_pages_total, (int, float))
        and isinstance(kv_page_tokens, (int, float))
        and isinstance(kv_pool_gb, (int, float))
        and kv_pages_total > 0
        and kv_page_tokens > 0
        and kv_pool_gb > 0
    ):
        calc = (float(kv_pool_gb) * (1024.0**3)) / (float(kv_pages_total) * float(kv_page_tokens))
        if calc > 0.0:
            return calc, "health.kv_pool_gb/kv_pages_total"

    default_val = float(ARCH_DEFAULTS[arch]["kv_bytes_per_tok"])
    return default_val, f"arch_default({arch})"


def estimate_cell_preflight(
    ctx: int,
    concurrency: int,
    base_uma_gib: float,
    kv_bytes_per_tok: float,
    kv_headroom_factor: float,
    uma_ceiling_gib: float,
    max_ctx: int | None,
    max_batch: int | None,
    kv_page_tokens: int | None,
    kv_pages_total: int | None,
    max_tokens: int,
) -> PreflightEstimate:
    kv_raw_gib = (float(ctx) * float(concurrency) * float(kv_bytes_per_tok)) / (1024.0**3)
    kv_est_gib = kv_raw_gib * float(kv_headroom_factor)
    projected_uma_gib = float(base_uma_gib) + kv_est_gib

    kv_pages_needed: int | None = None
    if kv_page_tokens is not None and kv_page_tokens > 0:
        pages_per_slot = int(math.ceil(float(ctx + max_tokens) / float(kv_page_tokens)))
        kv_pages_needed = pages_per_slot * concurrency

    status = "RUN"
    reason = ""
    if max_ctx is not None and ctx > max_ctx:
        status = "SKIPPED_CAP"
        reason = f"ctx={ctx} exceeds server max_ctx={max_ctx}"
    elif max_batch is not None and concurrency > max_batch:
        status = "SKIPPED_CAP"
        reason = f"concurrency={concurrency} exceeds server max_batch={max_batch}"
    elif projected_uma_gib > uma_ceiling_gib:
        status = "SKIPPED_UMA"
        reason = (
            f"projected_uma={projected_uma_gib:.2f} GiB > uma_ceiling={uma_ceiling_gib:.2f} GiB "
            f"(base={base_uma_gib:.2f} + kv_est={kv_est_gib:.2f} GiB @ {kv_bytes_per_tok:.0f} B/tok x{kv_headroom_factor:.2f})"
        )

    return PreflightEstimate(
        ctx=ctx,
        concurrency=concurrency,
        base_uma_gib=round(base_uma_gib, 3),
        kv_bytes_per_tok=round(kv_bytes_per_tok, 2),
        kv_headroom_factor=round(kv_headroom_factor, 3),
        kv_est_gib=round(kv_est_gib, 3),
        projected_uma_gib=round(projected_uma_gib, 3),
        uma_ceiling_gib=round(uma_ceiling_gib, 3),
        max_ctx=max_ctx,
        max_batch=max_batch,
        kv_pages_needed=kv_pages_needed,
        kv_pages_total=kv_pages_total,
        status=status,
        reason=reason,
    )


def aggregate_mode_metrics(
    mode: str,
    requests: list[RequestMetric],
    wall_ms: float,
    health_diff: HealthDiff,
    aborted: bool = False,
    note: str = "",
) -> ModeResult:
    ok_reqs = [r for r in requests if r.error is None]
    failed_reqs = [r for r in requests if r.error is not None]
    degen_reqs = [r for r in ok_reqs if r.degenerate]

    total_prompt = sum(r.prompt_tokens for r in ok_reqs)
    total_cached = sum(r.cached_tokens for r in ok_reqs)
    total_comp = sum(r.completion_tokens for r in ok_reqs)
    cache_hit_ratio = (float(total_cached) / float(total_prompt)) if total_prompt > 0 else 0.0

    ttfts = [r.ttft_ms for r in ok_reqs if r.ttft_ms is not None]
    all_itls: list[float] = []
    for r in ok_reqs:
        all_itls.extend(r.itls_ms)

    prefill_per_stream = (
        statistics.fmean(r.stream_prefill_tok_s for r in ok_reqs if r.stream_prefill_tok_s > 0.0)
        if any(r.stream_prefill_tok_s > 0.0 for r in ok_reqs)
        else 0.0
    )
    decode_per_stream = (
        statistics.fmean(r.stream_decode_tok_s for r in ok_reqs if r.stream_decode_tok_s > 0.0)
        if any(r.stream_decode_tok_s > 0.0 for r in ok_reqs)
        else 0.0
    )

    # Aggregate prefill tok/s over the concurrent prefill window.
    prefill_agg_tok_s = 0.0
    valid_prefill = [r for r in ok_reqs if r.t_first_token is not None and r.prompt_tokens > 0]
    if valid_prefill:
        p_start = min(r.t_start for r in valid_prefill)
        p_end = max(r.t_first_token for r in valid_prefill if r.t_first_token is not None)
        p_span = max(1e-6, p_end - p_start)
        prefill_agg_tok_s = float(sum(r.prompt_tokens for r in valid_prefill)) / p_span

    # Aggregate decode tok/s over the active decode window.
    decode_agg_tok_s = 0.0
    valid_decode = [r for r in ok_reqs if r.t_first_token is not None and r.completion_tokens > 0]
    if valid_decode:
        if mode == "mixed_stagger":
            # Staggered launches don't share one aligned decode start; sum steady-state stream rates.
            decode_agg_tok_s = sum(r.stream_decode_tok_s for r in valid_decode)
        else:
            d_start = min(r.t_first_token for r in valid_decode if r.t_first_token is not None)
            d_end = max(
                (r.t_last_token if r.t_last_token is not None else r.t_end)
                for r in valid_decode
            )
            multi_tok = sum(max(0, r.completion_tokens - 1) for r in valid_decode)
            if multi_tok > 0 and d_end > d_start:
                decode_agg_tok_s = float(multi_tok) / (d_end - d_start)
            elif d_end > d_start:
                decode_agg_tok_s = float(sum(r.completion_tokens for r in valid_decode)) / (d_end - d_start)
            else:
                decode_agg_tok_s = sum(r.stream_decode_tok_s for r in valid_decode)

    # Steady-state concurrent decode window [t_s0 = max(t_first_token), t_s1 = min(t_last_token)]
    # plus split ITL telemetry (strictly inside [t_s0, t_s1] vs occurring before t_s0 during peer prefill).
    decode_steady_agg_tok_s = 0.0
    steady_overlap_ms = 0.0
    steady_itls_ms: list[float] = []
    prefill_overlap_itls_ms: list[float] = []

    valid_steady = [r for r in ok_reqs if r.t_first_token is not None and r.t_last_token is not None]
    if valid_steady:
        t_s0 = max(r.t_first_token for r in valid_steady if r.t_first_token is not None)
        t_s1 = min(r.t_last_token for r in valid_steady if r.t_last_token is not None)
        if t_s1 > t_s0:
            steady_span_s = t_s1 - t_s0
            steady_overlap_ms = steady_span_s * 1000.0
            steady_tok_count = sum(
                1
                for r in valid_steady
                for ts in r.token_timestamps
                if t_s0 < ts <= t_s1
            )
            if steady_tok_count > 0:
                decode_steady_agg_tok_s = float(steady_tok_count) / steady_span_s

        for r in valid_steady:
            ts_list = r.token_timestamps
            if len(ts_list) >= 2:
                for idx in range(1, len(ts_list)):
                    t_prev = ts_list[idx - 1]
                    t_curr = ts_list[idx]
                    gap_ms = max(0.0, (t_curr - t_prev) * 1000.0)
                    if t_prev < t_s0:
                        prefill_overlap_itls_ms.append(gap_ms)
                    elif t_s1 > t_s0 and t_prev >= t_s0 and t_curr <= t_s1:
                        steady_itls_ms.append(gap_ms)

    finish_reasons: dict[str, int] = {}
    for r in requests:
        key = r.finish_reason if r.finish_reason is not None else ("error" if r.error else "none")
        finish_reasons[key] = finish_reasons.get(key, 0) + 1

    if aborted or any(r.error == "ABORTED_SAFETY" for r in requests):
        status = "ABORTED_SAFETY"
    elif failed_reqs:
        status = "ERROR"
    else:
        status = "OK"

    return ModeResult(
        mode=mode,
        status=status,
        wall_ms=wall_ms,
        ok_requests=len(ok_reqs),
        failed_requests=len(failed_reqs),
        degenerate_requests=len(degen_reqs),
        total_prompt_tokens=total_prompt,
        total_cached_tokens=total_cached,
        cache_hit_ratio=cache_hit_ratio,
        total_completion_tokens=total_comp,
        prefill_agg_tok_s=prefill_agg_tok_s,
        prefill_per_stream_tok_s=prefill_per_stream,
        decode_agg_tok_s=decode_agg_tok_s,
        decode_per_stream_tok_s=decode_per_stream,
        ttft_mean_ms=statistics.fmean(ttfts) if ttfts else 0.0,
        ttft_p50_ms=percentile(ttfts, 50.0),
        ttft_p95_ms=percentile(ttfts, 95.0),
        ttft_p99_ms=percentile(ttfts, 99.0),
        itl_mean_ms=statistics.fmean(all_itls) if all_itls else 0.0,
        itl_p50_ms=percentile(all_itls, 50.0),
        itl_p95_ms=percentile(all_itls, 95.0),
        itl_p99_ms=percentile(all_itls, 99.0),
        max_gap_ms=max(all_itls) if all_itls else 0.0,
        finish_reasons=finish_reasons,
        health_diff=health_diff,
        requests=requests,
        note=note,
        decode_steady_agg_tok_s=decode_steady_agg_tok_s,
        steady_overlap_ms=steady_overlap_ms,
        itl_steady_p50_ms=percentile(steady_itls_ms, 50.0),
        itl_steady_p99_ms=percentile(steady_itls_ms, 99.0),
        itl_prefill_overlap_p99_ms=percentile(prefill_overlap_itls_ms, 99.0),
    )


def detect_gaps_and_cliffs(
    cells: list[CellResult],
    scaling_min_ratio: float = 1.15,
    context_decode_min_ratio: float = 0.70,
    context_prefill_min_ratio: float = 0.65,
    sampled_greedy_min_ratio: float = 0.85,
    itl_p99_warn_ms: float = 250.0,
    itl_tail_mult: float = 3.0,
) -> list[Finding]:
    """Automated Gap & Cliff Detector over completed matrix cells."""
    findings: list[Finding] = []
    executed = [c for c in cells if c.status in ("OK", "ERROR", "ABORTED_SAFETY")]

    decode_modes = (
        "decode_greedy",
        "decode_sampled",
        "decode_steady_greedy",
        "decode_steady_sampled",
    )
    itl_modes = decode_modes + ("mixed_stagger",)

    def _effective_decode_agg(mres: ModeResult) -> tuple[float, str]:
        if mres.steady_overlap_ms > 200.0 and mres.decode_steady_agg_tok_s > 0.0:
            return mres.decode_steady_agg_tok_s, "decode_steady_agg_tok_s"
        return mres.decode_agg_tok_s, "decode_agg_tok_s"

    # Index by (ctx, C)
    cell_map: dict[tuple[int, int], CellResult] = {(c.ctx, c.concurrency): c for c in executed}
    ctxs = sorted({c.ctx for c in executed})
    concs = sorted({c.concurrency for c in executed})

    # 1. Per-cell checks: errors, degenerate outputs, lazy graph captures, sampled-vs-greedy, ITL spikes.
    for cell in executed:
        if cell.status == "ABORTED_SAFETY":
            findings.append(
                Finding(
                    severity="CRITICAL",
                    category="SAFETY_ABORT",
                    ctx=cell.ctx,
                    concurrency=cell.concurrency,
                    mode="cell",
                    metric="uma_or_temp",
                    value=float(cell.peak_uma_gib or 0.0),
                    baseline=None,
                    ratio=None,
                    message=f"Cell {cell.ctx_label} x C{cell.concurrency} aborted by safety watchdog: {cell.skip_reason}",
                )
            )

        if cell.health_diff.delta_lazy_graph_captures > 0:
            findings.append(
                Finding(
                    severity="HIGH",
                    category="LAZY_GRAPH_CAPTURE",
                    ctx=cell.ctx,
                    concurrency=cell.concurrency,
                    mode="cell",
                    metric="delta_lazy_graph_captures",
                    value=float(cell.health_diff.delta_lazy_graph_captures),
                    baseline=0.0,
                    ratio=None,
                    message=(
                        f"Lazy CUDA graph captures detected (+{cell.health_diff.delta_lazy_graph_captures}) "
                        f"at {cell.ctx_label} x C{cell.concurrency}"
                    ),
                )
            )

        for mname, mres in cell.modes.items():
            if mres.failed_requests > 0:
                findings.append(
                    Finding(
                        severity="CRITICAL",
                        category="HTTP_OR_TIMEOUT_ERROR",
                        ctx=cell.ctx,
                        concurrency=cell.concurrency,
                        mode=mname,
                        metric="failed_requests",
                        value=float(mres.failed_requests),
                        baseline=0.0,
                        ratio=None,
                        message=(
                            f"{mres.failed_requests}/{mres.ok_requests + mres.failed_requests} requests failed "
                            f"in {mname} at {cell.ctx_label} x C{cell.concurrency}"
                        ),
                    )
                )
            if mres.degenerate_requests > 0:
                findings.append(
                    Finding(
                        severity="HIGH",
                        category="DEGENERATE_COMPLETION",
                        ctx=cell.ctx,
                        concurrency=cell.concurrency,
                        mode=mname,
                        metric="degenerate_requests",
                        value=float(mres.degenerate_requests),
                        baseline=0.0,
                        ratio=None,
                        message=(
                            f"{mres.degenerate_requests} degenerate/empty completions in {mname} "
                            f"at {cell.ctx_label} x C{cell.concurrency}"
                        ),
                    )
                )
            if mres.health_diff.delta_lazy_graph_captures > 0 and cell.health_diff.delta_lazy_graph_captures == 0:
                findings.append(
                    Finding(
                        severity="HIGH",
                        category="LAZY_GRAPH_CAPTURE",
                        ctx=cell.ctx,
                        concurrency=cell.concurrency,
                        mode=mname,
                        metric="delta_lazy_graph_captures",
                        value=float(mres.health_diff.delta_lazy_graph_captures),
                        baseline=0.0,
                        ratio=None,
                        message=(
                            f"Lazy graph captures (+{mres.health_diff.delta_lazy_graph_captures}) "
                            f"in {mname} at {cell.ctx_label} x C{cell.concurrency}"
                        ),
                    )
                )
            if mname in itl_modes and mres.ok_requests > 0:
                p50_ref = mres.itl_steady_p50_ms if mres.itl_steady_p50_ms > 0.0 else mres.itl_p50_ms
                if mres.itl_prefill_overlap_p99_ms > 0.0:
                    pre_p99 = mres.itl_prefill_overlap_p99_ms
                    pre_tail_ratio = (pre_p99 / p50_ref) if p50_ref > 0.0 else 0.0
                    if pre_p99 >= itl_p99_warn_ms or (
                        p50_ref > 0.0 and pre_tail_ratio >= itl_tail_mult and pre_p99 >= 50.0
                    ):
                        findings.append(
                            Finding(
                                severity="MEDIUM" if pre_p99 < itl_p99_warn_ms * 2.0 else "HIGH",
                                category="PREFILL_INTERFERENCE_ITL_SPIKE",
                                ctx=cell.ctx,
                                concurrency=cell.concurrency,
                                mode=mname,
                                metric="itl_prefill_overlap_p99_ms",
                                value=pre_p99,
                                baseline=p50_ref if p50_ref > 0.0 else itl_p99_warn_ms,
                                ratio=pre_tail_ratio if p50_ref > 0.0 else None,
                                message=(
                                    f"Prefill-interference ITL spike in {mname} at {cell.ctx_label} x C{cell.concurrency}: "
                                    f"prefill_overlap_p99={pre_p99:.1f} ms (steady_p99={mres.itl_steady_p99_ms:.1f} ms, "
                                    f"p50={p50_ref:.1f} ms)"
                                ),
                            )
                        )

                use_steady_itl = mres.steady_overlap_ms > 200.0 and mres.itl_steady_p99_ms > 0.0
                if use_steady_itl:
                    p99 = mres.itl_steady_p99_ms
                    p50 = mres.itl_steady_p50_ms if mres.itl_steady_p50_ms > 0.0 else mres.itl_p50_ms
                    itl_metric = "itl_steady_p99_ms"
                elif mres.itl_prefill_overlap_p99_ms > 0.0 and mres.itl_steady_p99_ms == 0.0:
                    # All ITLs were in prefill-overlap phase (no steady overlap); avoid double-flagging as ITL_P99_SPIKE.
                    p99 = 0.0
                    p50 = 0.0
                    itl_metric = "itl_steady_p99_ms"
                else:
                    p99 = mres.itl_p99_ms
                    p50 = mres.itl_p50_ms
                    itl_metric = "itl_p99_ms"

                tail_ratio = (p99 / p50) if p50 > 0.0 else 0.0
                if p99 > 0.0 and (p99 >= itl_p99_warn_ms or (p50 > 0.0 and tail_ratio >= itl_tail_mult and p99 >= 50.0)):
                    findings.append(
                        Finding(
                            severity="MEDIUM" if p99 < itl_p99_warn_ms * 2.0 else "HIGH",
                            category="ITL_P99_SPIKE",
                            ctx=cell.ctx,
                            concurrency=cell.concurrency,
                            mode=mname,
                            metric=itl_metric,
                            value=p99,
                            baseline=p50 if p50 > 0.0 else itl_p99_warn_ms,
                            ratio=tail_ratio if p50 > 0.0 else None,
                            message=(
                                f"Elevated ITL tail in {mname} at {cell.ctx_label} x C{cell.concurrency}: "
                                f"{itl_metric}={p99:.1f} ms (p50={p50:.1f} ms, max_gap={mres.max_gap_ms:.1f} ms)"
                            ),
                        )
                    )
                elif mname == "mixed_stagger" and mres.max_gap_ms >= itl_p99_warn_ms:
                    findings.append(
                        Finding(
                            severity="MEDIUM",
                            category="MIXED_STAGGER_STALL",
                            ctx=cell.ctx,
                            concurrency=cell.concurrency,
                            mode=mname,
                            metric="max_gap_ms",
                            value=mres.max_gap_ms,
                            baseline=itl_p99_warn_ms,
                            ratio=mres.max_gap_ms / max(1e-6, itl_p99_warn_ms),
                            message=(
                                f"Chunked-prefill stall in mixed_stagger at {cell.ctx_label} x C{cell.concurrency}: "
                                f"max_gap={mres.max_gap_ms:.1f} ms"
                            ),
                        )
                    )

        # Sampled vs greedy cliff (both cold-start and steady-state pairs)
        for greedy_mode, sampled_mode in (
            ("decode_greedy", "decode_sampled"),
            ("decode_steady_greedy", "decode_steady_sampled"),
        ):
            dg = cell.modes.get(greedy_mode)
            ds = cell.modes.get(sampled_mode)
            if dg and ds:
                if (
                    dg.steady_overlap_ms > 200.0
                    and ds.steady_overlap_ms > 200.0
                    and dg.decode_steady_agg_tok_s > 0.0
                    and ds.decode_steady_agg_tok_s > 0.0
                ):
                    g_val, s_val, m_name = (
                        dg.decode_steady_agg_tok_s,
                        ds.decode_steady_agg_tok_s,
                        "decode_steady_agg_tok_s",
                    )
                else:
                    g_val, s_val, m_name = dg.decode_agg_tok_s, ds.decode_agg_tok_s, "decode_agg_tok_s"
                if g_val > 0.0 and s_val > 0.0:
                    ratio = s_val / g_val
                    if ratio < sampled_greedy_min_ratio:
                        findings.append(
                            Finding(
                                severity="HIGH",
                                category="SAMPLED_VS_GREEDY_CLIFF",
                                ctx=cell.ctx,
                                concurrency=cell.concurrency,
                                mode=sampled_mode,
                                metric=m_name,
                                value=s_val,
                                baseline=g_val,
                                ratio=ratio,
                                message=(
                                    f"Sampled decode cliff ({sampled_mode} vs {greedy_mode}) at "
                                    f"{cell.ctx_label} x C{cell.concurrency}: "
                                    f"sampled={s_val:.1f} vs greedy={g_val:.1f} tok/s "
                                    f"({ratio * 100.0:.1f}% < {sampled_greedy_min_ratio * 100.0:.0f}%)"
                                ),
                            )
                        )

    # 2. Scaling efficiency across concurrency C -> 2*C for each ctx.
    for ctx in ctxs:
        ctx_label = format_ctx_label(ctx)
        for mname in decode_modes + ("cold_prefill",):
            avail: list[tuple[int, float, str]] = []
            for conc in concs:
                cell = cell_map.get((ctx, conc))
                if cell and mname in cell.modes:
                    mres = cell.modes[mname]
                    if mname == "cold_prefill":
                        val, metric_attr = float(mres.prefill_agg_tok_s), "prefill_agg_tok_s"
                    else:
                        val, metric_attr = _effective_decode_agg(mres)
                    if val > 0.0:
                        avail.append((conc, val, metric_attr))
            for idx in range(1, len(avail)):
                c_prev, v_prev, _ = avail[idx - 1]
                c_curr, v_curr, metric_attr = avail[idx]
                ratio = v_curr / v_prev
                if ratio < 1.0:
                    # Allow tiny 5% measurement jitter for compute-saturated cold_prefill.
                    if mname == "cold_prefill" and ratio >= 0.95:
                        continue
                    findings.append(
                        Finding(
                            severity="HIGH",
                            category="NEGATIVE_SCALING",
                            ctx=ctx,
                            concurrency=c_curr,
                            mode=mname,
                            metric=metric_attr,
                            value=v_curr,
                            baseline=v_prev,
                            ratio=ratio,
                            message=(
                                f"Negative scaling in {mname} at {ctx_label}: "
                                f"C{c_curr} ({v_curr:.1f} tok/s) < C{c_prev} ({v_prev:.1f} tok/s), "
                                f"ratio={ratio:.2f}x [{metric_attr}]"
                            ),
                        )
                    )
                elif mname in decode_modes and c_curr == c_prev * 2 and ratio < scaling_min_ratio:
                    # Flag scaling drop when doubling C fails to reach 1.15x before extreme saturation.
                    sev = "MEDIUM" if c_curr <= 16 else "INFO"
                    findings.append(
                        Finding(
                            severity=sev,
                            category="SCALING_EFFICIENCY_DROP",
                            ctx=ctx,
                            concurrency=c_curr,
                            mode=mname,
                            metric=metric_attr,
                            value=v_curr,
                            baseline=v_prev,
                            ratio=ratio,
                            message=(
                                f"Scaling efficiency drop in {mname} at {ctx_label}: "
                                f"C{c_curr}/C{c_prev} = {ratio:.2f}x ({v_curr:.1f} vs {v_prev:.1f} tok/s, "
                                f"threshold {scaling_min_ratio:.2f}x) [{metric_attr}]"
                            ),
                        )
                    )

    # 3. Context cliffs across ctx for each concurrency C.
    for conc in concs:
        # Decode context cliff vs shortest context (prefer 256).
        for mname in decode_modes:
            pts: list[tuple[int, float, str]] = []
            for ctx in ctxs:
                cell = cell_map.get((ctx, conc))
                if cell and mname in cell.modes:
                    val, metric_attr = _effective_decode_agg(cell.modes[mname])
                    if val > 0.0:
                        pts.append((ctx, val, metric_attr))
            if len(pts) < 2:
                continue
            base_ctx, base_val, _ = pts[0]
            for ctx, val, metric_attr in pts[1:]:
                ratio = val / base_val
                if ratio < context_decode_min_ratio:
                    findings.append(
                        Finding(
                            severity="HIGH",
                            category="CONTEXT_CLIFF_DECODE",
                            ctx=ctx,
                            concurrency=conc,
                            mode=mname,
                            metric=metric_attr,
                            value=val,
                            baseline=base_val,
                            ratio=ratio,
                            message=(
                                f"Decode context cliff in {mname} at {format_ctx_label(ctx)} x C{conc}: "
                                f"{val:.1f} vs {format_ctx_label(base_ctx)} baseline {base_val:.1f} tok/s "
                                f"({ratio * 100.0:.1f}% < {context_decode_min_ratio * 100.0:.0f}%) [{metric_attr}]"
                            ),
                        )
                    )

        # Prefill context cliff vs 8K (or smallest ctx >= 4096, else smallest ctx).
        prefill_pts: list[tuple[int, float]] = []
        for ctx in ctxs:
            cell = cell_map.get((ctx, conc))
            if cell and "cold_prefill" in cell.modes and cell.modes["cold_prefill"].prefill_agg_tok_s > 0.0:
                prefill_pts.append((ctx, cell.modes["cold_prefill"].prefill_agg_tok_s))
        if len(prefill_pts) >= 2:
            base_pair = next((p for p in prefill_pts if p[0] == 8192), None)
            if base_pair is None:
                base_pair = next((p for p in prefill_pts if p[0] >= 4096), prefill_pts[0])
            base_ctx, base_val = base_pair
            for ctx, val in prefill_pts:
                if ctx <= base_ctx:
                    continue
                ratio = val / base_val
                if ratio < context_prefill_min_ratio:
                    findings.append(
                        Finding(
                            severity="HIGH",
                            category="CONTEXT_CLIFF_PREFILL",
                            ctx=ctx,
                            concurrency=conc,
                            mode="cold_prefill",
                            metric="prefill_agg_tok_s",
                            value=val,
                            baseline=base_val,
                            ratio=ratio,
                            message=(
                                f"Prefill context cliff at {format_ctx_label(ctx)} x C{conc}: "
                                f"{val:.1f} vs {format_ctx_label(base_ctx)} baseline {base_val:.1f} tok/s "
                                f"({ratio * 100.0:.1f}% < {context_prefill_min_ratio * 100.0:.0f}%)"
                            ),
                        )
                    )

    return findings


def _render_2d_table(
    title: str,
    contexts: list[int],
    concurrencies: list[int],
    cell_map: dict[tuple[int, int], CellResult],
    formatter: Callable[[CellResult], str],
) -> str:
    lines = [f"### {title}", ""]
    header = "| Context | " + " | ".join(f"C{c}" for c in concurrencies) + " |"
    sep = "|---|" + "|".join("---:" for _ in concurrencies) + "|"
    lines.append(header)
    lines.append(sep)
    for ctx in contexts:
        row_vals = []
        for conc in concurrencies:
            cell = cell_map.get((ctx, conc))
            if cell is None:
                row_vals.append("—")
            elif cell.status in ("SKIPPED_UMA", "SKIPPED_CAP", "ABORTED_SAFETY"):
                row_vals.append(cell.status)
            else:
                row_vals.append(formatter(cell))
        lines.append(f"| {format_ctx_label(ctx)} | " + " | ".join(row_vals) + " |")
    lines.append("")
    return "\n".join(lines)


def render_markdown_report(report: dict[str, Any], cells: list[CellResult], findings: list[Finding]) -> str:
    cfg = report["config"]
    contexts: list[int] = list(cfg["contexts"])
    concurrencies: list[int] = list(cfg["concurrencies"])
    modes: list[str] = list(cfg["modes"])
    dry_run: bool = bool(report["dry_run"])
    cell_map = {(c.ctx, c.concurrency): c for c in cells}
    summary = report["summary"]
    health_init = report.get("server_health_initial") or {}

    lines: list[str] = [
        f"# Sparkles Stage 3 2D Performance Matrix Report ({cfg['arch'].upper()})",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Arch / Model:** `{cfg['arch']}` / `{cfg.get('model') or health_init.get('model', 'n/a')}`",
        f"- **Mode:** `{'DRY_RUN' if dry_run else 'LIVE'}` | **Server Version:** `{health_init.get('version', 'n/a')}`",
        f"- **Workloads:** `{', '.join(modes)}`",
        (
            f"- **GB10 Guardrails:** pre-flight ceiling `{cfg['uma_ceiling_gib']:.1f} GiB`, "
            f"live abort `{cfg['uma_abort_gib']:.1f} GiB`, temp abort `{cfg['temp_abort_c']:.1f} C`, "
            f"KV estimator `{cfg['kv_bytes_per_tok']:.0f} B/tok` (`{cfg['kv_bytes_source']}`, x`{cfg['kv_headroom_factor']:.2f}`)"
        ),
        (
            f"- **Cells:** total={summary['total_cells']}, completed={summary['completed']}, "
            f"dry_run={summary['dry_run']}, skipped_uma={summary['skipped_uma']}, "
            f"skipped_cap={summary['skipped_cap']}, aborted={summary['aborted_safety']}, "
            f"errors={summary['errors']}"
        ),
        (
            f"- **Lazy Graph Captures (total delta):** `{summary['lazy_graph_captures_total']}` | "
            f"**Findings:** `{summary['findings_count']}`"
        ),
    ]
    if report.get("aborted"):
        lines.append(f"- **ABORT REASON:** `{report.get('abort_reason')}`")
    lines.append("")

    if dry_run:
        lines.append(
            _render_2d_table(
                "Planned Schedule & Projected UMA (GiB)",
                contexts,
                concurrencies,
                cell_map,
                lambda c: f"RUN ({c.preflight.projected_uma_gib:.1f} GiB)",
            )
        )
    else:
        if "cold_prefill" in modes:
            lines.append(
                _render_2d_table(
                    "Cold Prefill Aggregate Throughput (tok/s | TTFT p50 ms)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: (
                        f"{c.modes['cold_prefill'].prefill_agg_tok_s:,.0f} ({c.modes['cold_prefill'].ttft_p50_ms:.0f} ms)"
                        if "cold_prefill" in c.modes and c.modes["cold_prefill"].ok_requests > 0
                        else ("ERR" if "cold_prefill" in c.modes else "—")
                    ),
                )
            )
        if "warm_replay" in modes:
            lines.append(
                _render_2d_table(
                    "Warm Replay TTFT p50 / p99 (ms | replay tok/s)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: (
                        f"{c.modes['warm_replay'].ttft_p50_ms:.1f} / {c.modes['warm_replay'].ttft_p99_ms:.1f} ms "
                        f"({c.modes['warm_replay'].prefill_agg_tok_s:,.0f})"
                        if "warm_replay" in c.modes and c.modes["warm_replay"].ok_requests > 0
                        else ("ERR" if "warm_replay" in c.modes else "—")
                    ),
                )
            )
        def _fmt_decode_cell(c: CellResult, mname: str) -> str:
            if mname not in c.modes:
                return "—"
            m = c.modes[mname]
            if m.ok_requests <= 0:
                return "ERR"
            if m.steady_overlap_ms > 0.0 and m.decode_steady_agg_tok_s > 0.0:
                return (
                    f"{m.decode_agg_tok_s:,.1f} / steady {m.decode_steady_agg_tok_s:,.1f} "
                    f"({m.decode_per_stream_tok_s:,.1f})"
                )
            return f"{m.decode_agg_tok_s:,.1f} ({m.decode_per_stream_tok_s:,.1f})"

        if "decode_greedy" in modes:
            lines.append(
                _render_2d_table(
                    "Decode Greedy Aggregate / Steady tok/s (per-stream tok/s)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: _fmt_decode_cell(c, "decode_greedy"),
                )
            )
        if "decode_sampled" in modes:
            lines.append(
                _render_2d_table(
                    "Decode Sampled Aggregate / Steady tok/s (per-stream tok/s)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: _fmt_decode_cell(c, "decode_sampled"),
                )
            )
        if "decode_steady_greedy" in modes:
            lines.append(
                _render_2d_table(
                    "Decode Steady Greedy Aggregate / Steady tok/s (per-stream tok/s)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: _fmt_decode_cell(c, "decode_steady_greedy"),
                )
            )
        if "decode_steady_sampled" in modes:
            lines.append(
                _render_2d_table(
                    "Decode Steady Sampled Aggregate / Steady tok/s (per-stream tok/s)",
                    contexts,
                    concurrencies,
                    cell_map,
                    lambda c: _fmt_decode_cell(c, "decode_steady_sampled"),
                )
            )
        if any(
            m in modes
            for m in (
                "decode_greedy",
                "decode_sampled",
                "decode_steady_greedy",
                "decode_steady_sampled",
                "mixed_stagger",
            )
        ):
            def _fmt_itl_entry(tag: str, m: ModeResult, show_gap: bool = False) -> str:
                sub: list[str] = []
                if m.steady_overlap_ms > 0.0 and m.itl_steady_p99_ms > 0.0:
                    sub.append(f"st={m.itl_steady_p99_ms:.1f}")
                if m.itl_prefill_overlap_p99_ms > 0.0:
                    sub.append(f"pre={m.itl_prefill_overlap_p99_ms:.1f}")
                if show_gap:
                    sub.append(f"gap={m.max_gap_ms:.1f}")
                if sub:
                    return f"{tag}:{m.itl_p99_ms:.1f}({','.join(sub)})"
                return f"{tag}:{m.itl_p99_ms:.1f}"

            def _fmt_itl(c: CellResult) -> str:
                parts: list[str] = []
                for tag, mname, show_gap in (
                    ("G", "decode_greedy", False),
                    ("S", "decode_sampled", False),
                    ("SG", "decode_steady_greedy", False),
                    ("SS", "decode_steady_sampled", False),
                    ("M", "mixed_stagger", True),
                ):
                    if mname in c.modes and c.modes[mname].ok_requests > 0:
                        parts.append(_fmt_itl_entry(tag, c.modes[mname], show_gap=show_gap))
                return " | ".join(parts) if parts else "ERR"

            lines.append(
                _render_2d_table(
                    "Decode ITL p99 (ms) [G=greedy, S=sampled, SG=steady_greedy, SS=steady_sampled, M=mixed_stagger; st=steady_p99, pre=prefill_overlap_p99]",
                    contexts,
                    concurrencies,
                    cell_map,
                    _fmt_itl,
                )
            )

        lines.append(
            _render_2d_table(
                "Peak Host UMA (GiB) & Lazy Graph Captures",
                contexts,
                concurrencies,
                cell_map,
                lambda c: (
                    f"{(c.peak_uma_gib if c.peak_uma_gib is not None else c.preflight.projected_uma_gib):.1f} GiB"
                    + (
                        f" (+{c.health_diff.delta_lazy_graph_captures} lazy!)"
                        if c.health_diff.delta_lazy_graph_captures > 0
                        else ""
                    )
                ),
            )
        )

    # Skipped cells rationale
    skipped = [c for c in cells if c.status in ("SKIPPED_UMA", "SKIPPED_CAP")]
    if skipped:
        lines.append("### Guardrail Skips")
        lines.append("")
        lines.append("| Cell | Status | Reason |")
        lines.append("|---|---|---|")
        for c in skipped:
            lines.append(f"| {c.ctx_label} x C{c.concurrency} | `{c.status}` | {c.skip_reason} |")
        lines.append("")

    # Automated Gap & Cliff Detection Summary
    lines.append("## Automated Gap & Cliff Detection")
    lines.append("")
    if not findings:
        lines.append("No performance cliffs, scaling regressions, lazy graph captures, or HTTP errors detected.")
        lines.append("")
    else:
        lines.append("| Severity | Category | Cell | Mode | Detail |")
        lines.append("|---|---|---|---|---|")
        for f in findings:
            lines.append(
                f"| **{f.severity}** | `{f.category}` | {format_ctx_label(f.ctx)} x C{f.concurrency} | "
                f"`{f.mode}` | {f.message} |"
            )
        lines.append("")

    return "\n".join(lines)


def render_dry_run_console(report: dict[str, Any], cells: list[CellResult]) -> str:
    cfg = report["config"]
    contexts: list[int] = list(cfg["contexts"])
    concurrencies: list[int] = list(cfg["concurrencies"])
    cell_map = {(c.ctx, c.concurrency): c for c in cells}
    summary = report["summary"]

    out: list[str] = [
        f"=== Sparkles Stage 3 2D Matrix DRY-RUN ({cfg['arch'].upper()} / {ARCH_DEFAULTS[cfg['arch']]['display_name']}) ===",
        (
            f"Base UMA: {cfg['base_uma_gib']:.1f} GiB | KV est: {cfg['kv_bytes_per_tok']:.0f} B/tok "
            f"(x{cfg['kv_headroom_factor']:.2f}) | Ceiling: {cfg['uma_ceiling_gib']:.1f} GiB | "
            f"Abort: {cfg['uma_abort_gib']:.1f} GiB | Caps: max_ctx={cfg['max_ctx']}, max_batch={cfg['max_batch']}"
        ),
        f"Modes: {', '.join(cfg['modes'])}",
        "",
    ]
    col_w = 18
    hdr = f"{'Context':<12}" + "".join(f"{'C' + str(c):>{col_w}}" for c in concurrencies)
    out.append(hdr)
    out.append("-" * len(hdr))
    for ctx in contexts:
        row = f"{format_ctx_label(ctx):<12}"
        for conc in concurrencies:
            cell = cell_map[(ctx, conc)]
            if cell.status == "DRY_RUN":
                txt = f"RUN({cell.preflight.projected_uma_gib:.1f}G)"
            elif cell.status == "SKIPPED_UMA":
                txt = f"SKIP_UMA({cell.preflight.projected_uma_gib:.0f}G)"
            else:
                txt = cell.status
            row += f"{txt:>{col_w}}"
        out.append(row)
    out.append("-" * len(hdr))
    out.append(
        f"Summary: {summary['dry_run']} RUN, {summary['skipped_uma']} SKIPPED_UMA, "
        f"{summary['skipped_cap']} SKIPPED_CAP (total {summary['total_cells']} cells)"
    )
    return "\n".join(out)


def execute_mode(
    mode: str,
    ctx: int,
    concurrency: int,
    client: SparklesHttpClient,
    calibrator: PromptCalibrator,
    model: str,
    run_id: str,
    max_tokens: int,
    prefill_max_tokens: int,
    sample_temp: float,
    sample_top_p: float,
    stagger_ms: float,
    effective_prompt_ctx: int,
    watchdog: SafetyWatchdog,
    request_timeout_s: float,
    hard_prompt_cap: int | None = None,
) -> ModeResult:
    """Execute one workload mode for a single (ctx, concurrency) cell."""
    if mode in ("decode_steady_greedy", "decode_steady_sampled"):
        purpose = "decode_steady"
    elif mode in ("decode_greedy", "decode_sampled", "mixed_stagger"):
        purpose = "decode"
    else:
        purpose = "prefill"
    num_blocks, _ = calibrator.blocks_for_target(
        effective_prompt_ctx,
        purpose,
        hard_max_tokens=hard_prompt_cap,
    )

    def _safe_health() -> dict[str, Any]:
        try:
            st, data = client.get_json("/health", timeout_s=10.0)
            return data if st == 200 and isinstance(data, dict) else {}
        except (OSError, http.client.HTTPException, TimeoutError):
            return {}

    note = ""
    # Warmup priming request for warm_replay before taking measurement health snapshot.
    shared_warm_prompt: str | None = None
    steady_prompts: list[str] | None = None
    if mode == "warm_replay":
        shared_salt = f"WARM-{run_id}-C{ctx}-B{concurrency}"
        shared_warm_prompt = calibrator.build_prompt(shared_salt, num_blocks, 0, "prefill")
        warm_payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": shared_warm_prompt}],
            "max_tokens": prefill_max_tokens,
            "temperature": 0.0,
        }
        if model:
            warm_payload["model"] = model
        prime = client.stream_chat_completion(
            warm_payload,
            slot_idx=-1,
            abort_event=watchdog.abort_event,
            timeout_s=request_timeout_s,
        )
        note = (
            f"warm_prime_ttft_ms={prime.ttft_ms:.1f}"
            if prime.ttft_ms is not None
            else f"warm_prime_err={prime.error}"
        )
    elif mode in ("decode_steady_greedy", "decode_steady_sampled"):
        # Share one warmed long prefix + unique ~32-token suffix per slot, and pre-prime all C prompts
        # (max_tokens>=4) so KV caches are hot and all C streams enter steady-state decode simultaneously.
        tag_mode = "SG" if mode == "decode_steady_greedy" else "SS"
        shared_salt = f"STEADY-{tag_mode}-{run_id}-T{ctx}-C{concurrency}"
        steady_prompts = [
            calibrator.build_prompt(
                shared_salt,
                num_blocks,
                0,
                "decode_steady",
                slot_tag=f"SLOT-{slot_idx:03d}",
            )
            for slot_idx in range(concurrency)
        ]
        prime_mt = max(4, prefill_max_tokens)
        prime_ttfts: list[float] = []
        primed_ok = 0
        for slot_idx, sprompt in enumerate(steady_prompts):
            if watchdog.abort_event.is_set():
                break
            prime_payload: dict[str, Any] = {
                "messages": [{"role": "user", "content": sprompt}],
                "max_tokens": prime_mt,
                "temperature": 0.0,
            }
            if model:
                prime_payload["model"] = model
            pm = client.stream_chat_completion(
                prime_payload,
                slot_idx=-(slot_idx + 1),
                abort_event=watchdog.abort_event,
                timeout_s=request_timeout_s,
            )
            if pm.error is None:
                primed_ok += 1
                if pm.ttft_ms is not None:
                    prime_ttfts.append(pm.ttft_ms)
        note = (
            f"steady_primed={primed_ok}/{concurrency}"
            + (f" prime0_ttft_ms={prime_ttfts[0]:.1f}" if prime_ttfts else "")
            + (f" prime_rest_p50_ms={percentile(prime_ttfts[1:], 50.0):.1f}" if len(prime_ttfts) > 1 else "")
        )

    health_before = _safe_health()

    # Build per-slot payloads.
    payloads: list[dict[str, Any]] = []
    for slot_idx in range(concurrency):
        if mode == "warm_replay":
            assert shared_warm_prompt is not None
            prompt = shared_warm_prompt
            mt = prefill_max_tokens
            temp = 0.0
            top_p = None
        elif mode == "decode_steady_greedy":
            assert steady_prompts is not None
            prompt = steady_prompts[slot_idx]
            mt = max_tokens
            temp = 0.0
            top_p = None
        elif mode == "decode_steady_sampled":
            assert steady_prompts is not None
            prompt = steady_prompts[slot_idx]
            mt = max_tokens
            temp = sample_temp
            top_p = sample_top_p
        else:
            salt = f"{mode.upper()[:6]}-{run_id}-T{ctx}-C{concurrency}-S{slot_idx}"
            prompt = calibrator.build_prompt(salt, num_blocks, slot_idx, purpose)
            if mode == "cold_prefill":
                mt = prefill_max_tokens
                temp = 0.0
                top_p = None
            elif mode == "decode_greedy":
                mt = max_tokens
                temp = 0.0
                top_p = None
            elif mode == "decode_sampled":
                mt = max_tokens
                temp = sample_temp
                top_p = sample_top_p
            elif mode == "mixed_stagger":
                mt = max_tokens
                temp = 0.0
                top_p = None
            else:
                raise ValueError(f"Unsupported mode: {mode}")

        p: dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": mt,
            "temperature": temp,
        }
        if top_p is not None:
            p["top_p"] = top_p
        if model:
            p["model"] = model
        payloads.append(p)

    barrier = threading.Barrier(concurrency)

    def _worker(slot_idx: int) -> RequestMetric:
        delay_ms = float(slot_idx) * stagger_ms if mode == "mixed_stagger" else 0.0
        try:
            barrier.wait(timeout=30.0)
        except threading.BrokenBarrierError:
            pass
        if delay_ms > 0.0:
            if watchdog.abort_event.wait(delay_ms / 1000.0):
                return RequestMetric(
                    slot_idx=slot_idx,
                    launch_delay_ms=delay_ms,
                    http_status=0,
                    error="ABORTED_SAFETY",
                    finish_reason=None,
                    prompt_tokens=0,
                    cached_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    output_chars=0,
                    degenerate=False,
                    ttft_ms=None,
                    total_ms=0.0,
                    decode_ms=0.0,
                    stream_prefill_tok_s=0.0,
                    stream_decode_tok_s=0.0,
                    itl_p50_ms=0.0,
                    itl_p95_ms=0.0,
                    itl_p99_ms=0.0,
                    max_gap_ms=0.0,
                    itl_count=0,
                )
        return client.stream_chat_completion(
            payloads[slot_idx],
            slot_idx=slot_idx,
            launch_delay_ms=delay_ms,
            abort_event=watchdog.abort_event,
            timeout_s=request_timeout_s,
        )

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_worker, i) for i in range(concurrency)]
        req_metrics = [f.result() for f in futs]
    wall_ms = (time.perf_counter() - t0) * 1000.0

    health_after = _safe_health()
    hdiff = compute_health_diff(health_before, health_after)

    return aggregate_mode_metrics(
        mode=mode,
        requests=req_metrics,
        wall_ms=wall_ms,
        health_diff=hdiff,
        aborted=watchdog.abort_event.is_set(),
        note=note,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Stage 3 2D Context x Concurrency Performance Matrix Harness for Sparkles "
            "(OpenAI-compatible HTTP/SSE + GB10 UMA/thermal guardrails)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--arch",
        choices=sorted(ARCH_DEFAULTS.keys()),
        default="m5",
        help="Target Sparkles model architecture (sets conservative KV & UMA defaults).",
    )
    p.add_argument(
        "--base-url",
        default=os.environ.get("SPARKLES_BASE_URL", "http://127.0.0.1:8000"),
        help="Base URL of OpenAI-compatible Sparkles server.",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("SPARKLES_API_KEY", ""),
        help="Optional Bearer API key for Authorization header.",
    )
    p.add_argument(
        "--model",
        default="",
        help="Optional model name override (auto-detected from /health or /v1/models when empty).",
    )
    p.add_argument(
        "--contexts",
        default=",".join(str(x) for x in DEFAULT_CONTEXTS),
        help="Comma-separated context lengths (supports numbers or short,8K,32K,64K,128K,256K,512K,1M).",
    )
    p.add_argument(
        "--concurrencies",
        default=",".join(str(x) for x in DEFAULT_CONCURRENCIES),
        help="Comma-separated concurrency levels (supports numbers or C1,C2,C4,...).",
    )
    p.add_argument(
        "--modes",
        default=",".join(DEFAULT_MODES),
        help=f"Comma-separated workload modes ({', '.join(ALL_MODES)}, or 'all').",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="max_tokens for decode_greedy, decode_sampled, decode_steady_greedy, decode_steady_sampled, and mixed_stagger.",
    )
    p.add_argument(
        "--prefill-max-tokens",
        type=int,
        default=4,
        help="max_tokens for cold_prefill and warm_replay (default 4 so thinking models emit visible/reasoning SSE chunks).",
    )
    p.add_argument(
        "--sample-temp",
        type=float,
        default=0.7,
        help="Sampling temperature for decode_sampled.",
    )
    p.add_argument(
        "--sample-top-p",
        type=float,
        default=0.95,
        help="Nucleus top_p for decode_sampled.",
    )
    p.add_argument(
        "--stagger-ms",
        type=float,
        default=1500.0,
        help="Inter-request launch stagger (ms) for mixed_stagger mode.",
    )
    p.add_argument(
        "--request-timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP/SSE socket timeout in seconds.",
    )
    p.add_argument(
        "--cooldown-ms",
        type=float,
        default=250.0,
        help="Cooldown pause (ms) between executed cells.",
    )

    # Guardrails
    p.add_argument(
        "--uma-ceiling-gib",
        type=float,
        default=102.0,
        help="Pre-flight UMA ceiling (GiB); cells projected above this are marked SKIPPED_UMA.",
    )
    p.add_argument(
        "--uma-abort-gib",
        type=float,
        default=105.0,
        help="Live 1 Hz watchdog UMA abort threshold (GiB).",
    )
    p.add_argument(
        "--temp-abort-c",
        type=float,
        default=88.0,
        help="Live 1 Hz watchdog GPU temperature abort threshold (Celsius).",
    )
    p.add_argument(
        "--kv-bytes-per-tok",
        type=float,
        default=None,
        help="Override KV bytes/token estimator (defaults: m5=6400, qwen4=7200, or auto-calibrated from /health).",
    )
    p.add_argument(
        "--base-uma-gib",
        type=float,
        default=None,
        help="Override base UMA footprint (GiB). Defaults to live /proc/meminfo in live mode, or arch baseline in --dry-run.",
    )
    p.add_argument(
        "--kv-headroom-factor",
        type=float,
        default=1.15,
        help="Safety multiplier applied to projected KV memory.",
    )
    p.add_argument(
        "--max-ctx",
        type=int,
        default=None,
        help="Optional max_ctx cap override (in live mode, capped by /health max_ctx).",
    )
    p.add_argument(
        "--max-batch",
        type=int,
        default=None,
        help="Optional max_batch cap override (in live mode, capped by /health max_batch).",
    )
    p.add_argument(
        "--watchdog-interval-s",
        type=float,
        default=1.0,
        help="Live safety watchdog poll interval in seconds.",
    )
    p.add_argument(
        "--no-gpu-telemetry",
        action="store_true",
        help="Disable nvidia-smi temperature polling (strictly CPU-only telemetry).",
    )
    p.add_argument(
        "--no-tokenize",
        action="store_true",
        help="Skip /tokenize probing and calibrate directly via /v1/chat/completions usage.prompt_tokens.",
    )

    # Gap detector thresholds
    p.add_argument("--scaling-min-ratio", type=float, default=1.15, help="Minimum C/C_prev scaling ratio for decode.")
    p.add_argument("--context-decode-min-ratio", type=float, default=0.70, help="Decode context cliff threshold vs short.")
    p.add_argument("--context-prefill-min-ratio", type=float, default=0.65, help="Prefill context cliff threshold vs 8K.")
    p.add_argument("--sampled-greedy-min-ratio", type=float, default=0.85, help="Sampled vs greedy decode cliff threshold.")
    p.add_argument("--itl-p99-warn-ms", type=float, default=250.0, help="Absolute ITL p99 tail warning threshold (ms).")

    # Output & dry-run
    p.add_argument("--out-json", default="", help="Write structured JSON report to this path.")
    p.add_argument("--out-md", default="", help="Write human-readable Markdown report to this path.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned 2D matrix, projected UMA per cell, and SKIPPED_UMA/SKIPPED_CAP decisions without network calls.",
    )
    p.add_argument("--quiet", action="store_true", help="Suppress stdout progress logs.")
    return p


def run_matrix(
    args: argparse.Namespace,
    uma_reader: Callable[[], float] | None = None,
    temp_reader: Callable[[], float | None] | None = None,
) -> tuple[dict[str, Any], list[CellResult], list[Finding]]:
    contexts = parse_contexts_arg(args.contexts)
    concurrencies = parse_concurrencies_arg(args.concurrencies)
    modes = parse_modes_arg(args.modes)
    arch = args.arch
    arch_cfg = ARCH_DEFAULTS[arch]

    generated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")

    health_initial: dict[str, Any] = {}
    health_final: dict[str, Any] = {}
    client: SparklesHttpClient | None = None
    model = args.model

    if not args.dry_run:
        client = SparklesHttpClient(
            base_url=args.base_url,
            api_key=args.api_key,
            timeout_s=args.request_timeout,
        )
        st, hdata = client.get_json("/health", timeout_s=15.0)
        if st != 200:
            raise RuntimeError(f"GET {args.base_url}/health failed with HTTP {st}: {hdata}")
        health_initial = hdata
        if not model:
            model = str(health_initial.get("model") or "")
            if not model:
                mst, mdata = client.get_json("/v1/models", timeout_s=10.0)
                if mst == 200 and isinstance(mdata.get("data"), list) and mdata["data"]:
                    model = str(mdata["data"][0].get("id") or "")
    else:
        if not model:
            model = f"sparkles-{arch}"

    kv_bytes_per_tok, kv_bytes_source = resolve_kv_bytes_per_tok(
        arch=arch,
        cli_override=args.kv_bytes_per_tok,
        health=health_initial,
    )

    # Determine server caps
    srv_max_ctx = int(health_initial["max_ctx"]) if isinstance(health_initial.get("max_ctx"), int) else None
    srv_max_batch = int(health_initial["max_batch"]) if isinstance(health_initial.get("max_batch"), int) else None
    if args.dry_run:
        eff_max_ctx = args.max_ctx if args.max_ctx is not None else int(arch_cfg["default_max_ctx"])
        eff_max_batch = args.max_batch if args.max_batch is not None else int(arch_cfg["default_max_batch"])
    else:
        eff_max_ctx = min(x for x in (srv_max_ctx, args.max_ctx) if x is not None) if (srv_max_ctx is not None or args.max_ctx is not None) else None
        eff_max_batch = min(x for x in (srv_max_batch, args.max_batch) if x is not None) if (srv_max_batch is not None or args.max_batch is not None) else None

    kv_page_tokens = (
        int(health_initial["kv_page_tokens"])
        if isinstance(health_initial.get("kv_page_tokens"), int)
        else int(arch_cfg["default_kv_page_tokens"])
    )
    kv_pages_total = (
        int(health_initial["kv_pages_total"])
        if isinstance(health_initial.get("kv_pages_total"), int)
        else None
    )

    _uma_fn = uma_reader or read_uma_used_gib
    _temp_fn = temp_reader or read_gpu_temp_c
    enable_gpu_tel = (not args.no_gpu_telemetry) and (not args.dry_run)

    if args.dry_run:
        initial_uma_gib = float(args.base_uma_gib) if args.base_uma_gib is not None else float(arch_cfg["base_uma_gib"])
        initial_temp_c: float | None = None
    else:
        live_uma = float(_uma_fn())
        gpu_alloc_init = float(health_initial.get("gpu_allocated_gb") or health_initial.get("gpu_alloc_gb") or 0.0)
        if args.base_uma_gib is not None:
            initial_uma_gib = float(args.base_uma_gib)
        else:
            initial_uma_gib = max(live_uma, gpu_alloc_init)
        initial_temp_c = _temp_fn() if enable_gpu_tel else None

    watchdog = SafetyWatchdog(
        uma_abort_gib=args.uma_abort_gib,
        temp_abort_c=args.temp_abort_c,
        poll_interval_s=args.watchdog_interval_s,
        enable_gpu_telemetry=enable_gpu_tel,
        uma_reader=_uma_fn,
        temp_reader=_temp_fn,
    )

    calibrator = PromptCalibrator(
        client=client,
        model=model,
        use_tokenize=not args.no_tokenize,
    )

    cells: list[CellResult] = []
    aborted = False
    abort_reason: str | None = None

    if not args.dry_run:
        watchdog.start()

    try:
        for ctx in contexts:
            ctx_label = format_ctx_label(ctx)
            for conc in concurrencies:
                # Re-sample base UMA dynamically in live mode unless explicitly overridden.
                if args.dry_run:
                    cell_base_uma = initial_uma_gib
                elif args.base_uma_gib is not None:
                    cell_base_uma = float(args.base_uma_gib)
                else:
                    cur_uma, _ = watchdog.sample_once()
                    gpu_alloc_cur = float(health_initial.get("gpu_allocated_gb") or health_initial.get("gpu_alloc_gb") or 0.0)
                    cell_base_uma = max(cur_uma, gpu_alloc_cur)

                preflight = estimate_cell_preflight(
                    ctx=ctx,
                    concurrency=conc,
                    base_uma_gib=cell_base_uma,
                    kv_bytes_per_tok=kv_bytes_per_tok,
                    kv_headroom_factor=args.kv_headroom_factor,
                    uma_ceiling_gib=args.uma_ceiling_gib,
                    max_ctx=eff_max_ctx,
                    max_batch=eff_max_batch,
                    kv_page_tokens=kv_page_tokens,
                    kv_pages_total=kv_pages_total,
                    max_tokens=args.max_tokens,
                )

                if preflight.status != "RUN":
                    cells.append(
                        CellResult(
                            ctx=ctx,
                            ctx_label=ctx_label,
                            concurrency=conc,
                            status=preflight.status,
                            skip_reason=preflight.reason,
                            preflight=preflight,
                        )
                    )
                    continue

                if args.dry_run:
                    cells.append(
                        CellResult(
                            ctx=ctx,
                            ctx_label=ctx_label,
                            concurrency=conc,
                            status="DRY_RUN",
                            skip_reason="",
                            preflight=preflight,
                        )
                    )
                    continue

                if watchdog.abort_event.is_set():
                    aborted = True
                    abort_reason = watchdog.abort_reason
                    cells.append(
                        CellResult(
                            ctx=ctx,
                            ctx_label=ctx_label,
                            concurrency=conc,
                            status="ABORTED_SAFETY",
                            skip_reason=abort_reason or "Watchdog abort triggered earlier",
                            preflight=preflight,
                        )
                    )
                    break

                assert client is not None
                watchdog.reset_cell_peaks()
                try:
                    st_b, cell_h_before = client.get_json("/health", timeout_s=10.0)
                    if st_b != 200:
                        cell_h_before = {}
                except (OSError, http.client.HTTPException, TimeoutError):
                    cell_h_before = {}

                # Leave headroom for generation + chat template when ctx approaches server max_ctx.
                hard_prompt_cap: int | None = None
                eff_prompt_ctx = ctx
                if eff_max_ctx is not None:
                    hard_prompt_cap = max(
                        16,
                        eff_max_ctx - max(args.max_tokens, args.prefill_max_tokens) - 64,
                    )
                    eff_prompt_ctx = min(ctx, hard_prompt_cap)

                mode_results: dict[str, ModeResult] = {}
                for mode in modes:
                    if watchdog.abort_event.is_set():
                        aborted = True
                        abort_reason = watchdog.abort_reason
                        break
                    mres = execute_mode(
                        mode=mode,
                        ctx=ctx,
                        concurrency=conc,
                        client=client,
                        calibrator=calibrator,
                        model=model,
                        run_id=run_id,
                        max_tokens=args.max_tokens,
                        prefill_max_tokens=args.prefill_max_tokens,
                        sample_temp=args.sample_temp,
                        sample_top_p=args.sample_top_p,
                        stagger_ms=args.stagger_ms,
                        effective_prompt_ctx=eff_prompt_ctx,
                        watchdog=watchdog,
                        request_timeout_s=args.request_timeout,
                        hard_prompt_cap=hard_prompt_cap,
                    )
                    mode_results[mode] = mres
                    if mres.status == "ABORTED_SAFETY" or watchdog.abort_event.is_set():
                        aborted = True
                        abort_reason = watchdog.abort_reason or "ABORTED_SAFETY"
                        break

                try:
                    st_a, cell_h_after = client.get_json("/health", timeout_s=10.0)
                    if st_a != 200:
                        cell_h_after = {}
                except (OSError, http.client.HTTPException, TimeoutError):
                    cell_h_after = {}

                cell_hdiff = compute_health_diff(cell_h_before, cell_h_after)
                peak_uma, peak_temp = watchdog.get_cell_peaks()

                if aborted:
                    cell_status = "ABORTED_SAFETY"
                    cell_reason = abort_reason or "Safety watchdog triggered"
                elif any(m.status == "ERROR" for m in mode_results.values()):
                    cell_status = "ERROR"
                    cell_reason = "One or more modes reported HTTP/timeout errors"
                else:
                    cell_status = "OK"
                    cell_reason = ""

                cells.append(
                    CellResult(
                        ctx=ctx,
                        ctx_label=ctx_label,
                        concurrency=conc,
                        status=cell_status,
                        skip_reason=cell_reason,
                        preflight=preflight,
                        peak_uma_gib=peak_uma,
                        peak_gpu_temp_c=peak_temp,
                        health_diff=cell_hdiff,
                        modes=mode_results,
                    )
                )

                if aborted:
                    break
                if args.cooldown_ms > 0.0:
                    watchdog.abort_event.wait(args.cooldown_ms / 1000.0)
            if aborted:
                break
    finally:
        if not args.dry_run:
            watchdog.stop()
            if client is not None:
                try:
                    st_f, hf = client.get_json("/health", timeout_s=10.0)
                    if st_f == 200:
                        health_final = hf
                except (OSError, http.client.HTTPException, TimeoutError):
                    health_final = {}

    findings = (
        []
        if args.dry_run
        else detect_gaps_and_cliffs(
            cells,
            scaling_min_ratio=args.scaling_min_ratio,
            context_decode_min_ratio=args.context_decode_min_ratio,
            context_prefill_min_ratio=args.context_prefill_min_ratio,
            sampled_greedy_min_ratio=args.sampled_greedy_min_ratio,
            itl_p99_warn_ms=args.itl_p99_warn_ms,
        )
    )

    total_lazy = sum(max(0, c.health_diff.delta_lazy_graph_captures) for c in cells)
    summary = {
        "total_cells": len(cells),
        "completed": sum(1 for c in cells if c.status == "OK"),
        "dry_run": sum(1 for c in cells if c.status == "DRY_RUN"),
        "skipped_uma": sum(1 for c in cells if c.status == "SKIPPED_UMA"),
        "skipped_cap": sum(1 for c in cells if c.status == "SKIPPED_CAP"),
        "aborted_safety": sum(1 for c in cells if c.status == "ABORTED_SAFETY"),
        "errors": sum(1 for c in cells if c.status == "ERROR"),
        "lazy_graph_captures_total": total_lazy,
        "findings_count": len(findings),
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at_utc,
        "dry_run": bool(args.dry_run),
        "aborted": aborted,
        "abort_reason": abort_reason,
        "config": {
            "arch": arch,
            "base_url": args.base_url,
            "model": model,
            "contexts": contexts,
            "concurrencies": concurrencies,
            "modes": modes,
            "max_tokens": args.max_tokens,
            "prefill_max_tokens": args.prefill_max_tokens,
            "sample_temp": args.sample_temp,
            "sample_top_p": args.sample_top_p,
            "stagger_ms": args.stagger_ms,
            "uma_ceiling_gib": args.uma_ceiling_gib,
            "uma_abort_gib": args.uma_abort_gib,
            "temp_abort_c": args.temp_abort_c,
            "base_uma_gib": round(initial_uma_gib, 3),
            "kv_bytes_per_tok": round(kv_bytes_per_tok, 2),
            "kv_bytes_source": kv_bytes_source,
            "kv_headroom_factor": args.kv_headroom_factor,
            "max_ctx": eff_max_ctx,
            "max_batch": eff_max_batch,
        },
        "server_health_initial": health_initial,
        "server_health_final": health_final,
        "host_telemetry": {
            "initial_uma_gib": round(initial_uma_gib, 3),
            "peak_uma_gib": round(
                watchdog.global_peak_uma_gib if not args.dry_run else initial_uma_gib, 3
            ),
            "initial_gpu_temp_c": initial_temp_c,
            "peak_gpu_temp_c": watchdog.global_peak_gpu_temp_c if not args.dry_run else None,
            "gpu_telemetry_enabled": enable_gpu_tel,
        },
        "summary": summary,
        "cells": [c.to_dict() for c in cells],
        "findings": [f.to_dict() for f in findings],
    }

    if args.out_json:
        out_j = Path(args.out_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_text = render_markdown_report(report, cells, findings)
    if args.out_md:
        out_m = Path(args.out_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md_text, encoding="utf-8")

    if not args.quiet:
        if args.dry_run:
            print(render_dry_run_console(report, cells))
        else:
            print(md_text)

    return report, cells, findings


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report, _, _ = run_matrix(args)
    if report["aborted"]:
        return 2
    if report["summary"]["errors"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
