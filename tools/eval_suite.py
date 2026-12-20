#!/usr/bin/env python3
"""Reusable Multi-Benchmark Quality Evaluation Suite for Sparkles & BF16 Qwen4-35B-A3B.

Evaluates OpenAI-compatible servers (including Sparkles `build/sparkles_server` with
optional `.svec` steering via `extra_body.steering`) and BF16 PyTorch models on a
frozen deterministic 4-benchmark pack (seed=42):

  1. HumanEval (`openai/openai_humaneval`, all 164 Python problems, isolated subprocess pass@1)
  2. GSM8K     (`openai/gsm8k`, 200 stratified test problems, exact numeric extraction)
  3. MMLU-Pro  (`TIGER-Lab/MMLU-Pro`, 280 stratified: 20/subject x 14 subjects, A-J MCQ)
  4. IFEval    (`google/IFEval`, 200 stratified prompts, exact 25-rule programmatic verifier)

Zero fragile extra dependencies: uses Python stdlib (`urllib`, `concurrent.futures`, `json`)
plus optional `huggingface_hub` for dataset caching and `torch`/`transformers` only when
invoked with `--hf-bf16-model`.

Examples:
  # Pure-CPU unit self-tests
  .venv-ref/bin/python tools/eval_suite.py --self-test

  # Prepare & freeze datasets once under bench/eval_datasets/
  .venv-ref/bin/python tools/eval_suite.py --prepare-datasets

  # Run full unsteered non-thinking baseline against live sparkles_server
  .venv-ref/bin/python tools/eval_suite.py \\
    --server-url http://127.0.0.1:8000 --concurrency 16 \\
    --enable-thinking false --max-tokens 1024 \\
    --benchmarks humaneval,gsm8k,mmlu_pro,ifeval \\
    --out-summary bench/baselines/v1_3_1_h2_unsteered.json \\
    --out-jsonl bench/baselines/v1_3_1_h2_unsteered.jsonl

  # Compare any steered candidate against the locked baseline (exact McNemar flips)
  .venv-ref/bin/python tools/eval_suite.py \\
    --compare-baseline bench/baselines/v1_3_1_h2_unsteered.json \\
    --candidate bench/baselines/candidate_svec.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASETS_DIR = ROOT / "bench" / "eval_datasets"
DEFAULT_HARD_CASES_PATH = ROOT / "tests" / "eval_cases_hard.json"
DEFAULT_SEED = 42
ALL_BENCHMARKS = ("humaneval", "gsm8k", "mmlu_pro", "ifeval")
HARD_DOMAINS = ("mmlu_pro", "olympiad_math", "livebench_reasoning", "code_security")
SUPPORTED_SUITES = ("default", "hard", "hard-smoke")
SUPPORTED_ARCHES = ("auto", "qwen4", "inkling2", "m5", "glimmer")

DATASET_TARGETS = {
    "humaneval": {"filename": "humaneval_164.jsonl", "count": 164},
    "gsm8k": {"filename": "gsm8k_200.jsonl", "count": 200},
    "mmlu_pro": {"filename": "mmlu_pro_280.jsonl", "count": 280},
    "ifeval": {"filename": "ifeval_200.jsonl", "count": 200},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Frozen Deterministic Dataset Preparation (Pure Stdlib + HF Datasets Server)
# ============================================================================

def _http_get_json(url: str, timeout: float = 30.0, retries: int = 5) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sparkles-eval-suite/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            wait = min(1.5 * (2 ** attempt), 16.0)
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last_err}")


def _fetch_hf_rows(dataset: str, config: str, split: str, max_workers: int = 6) -> list[dict[str, Any]]:
    base = (
        f"https://datasets-server.huggingface.co/rows?"
        f"dataset={urllib.parse.quote(dataset)}"
        f"&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}"
    )
    first = _http_get_json(f"{base}&offset=0&length=100")
    total = int(first["num_rows_total"])
    pages: dict[int, list[dict[str, Any]]] = {0: [r["row"] for r in first["rows"]]}
    offsets = list(range(100, total, 100))

    if offsets:
        def fetch_page(off: int) -> tuple[int, list[dict[str, Any]]]:
            data = _http_get_json(f"{base}&offset={off}&length=100", timeout=35.0, retries=6)
            return off, [r["row"] for r in data["rows"]]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(fetch_page, off) for off in offsets]
            done = 0
            for fut in as_completed(futs):
                off, rows = fut.result()
                pages[off] = rows
                done += 1
                if done % 30 == 0 or done == len(offsets):
                    log(f"  fetched {dataset}: {done + 1}/{len(offsets) + 1} pages")

    out: list[dict[str, Any]] = []
    for off in sorted(pages.keys()):
        out.extend(pages[off])
    if len(out) != total:
        raise RuntimeError(f"Expected {total} rows for {dataset}, got {len(out)}")
    return out


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def prepare_datasets(datasets_dir: Path, seed: int = DEFAULT_SEED, force: bool = False) -> dict[str, Any]:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = datasets_dir / "manifest.json"
    if not force and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ok = all((datasets_dir / DATASET_TARGETS[b]["filename"]).exists() for b in ALL_BENCHMARKS)
        if ok and manifest.get("seed") == seed:
            return manifest

    manifest: dict[str, Any] = {
        "version": 1,
        "seed": seed,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "datasets": {},
    }

    # 1. HumanEval (all 164 problems)
    he_path = datasets_dir / DATASET_TARGETS["humaneval"]["filename"]
    if force or not he_path.exists():
        log("Preparing HumanEval (164 problems)...")
        rows = _fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", max_workers=2)
        records = []
        for idx, r in enumerate(rows):
            records.append({
                "id": str(r["task_id"]),
                "index": idx,
                "benchmark": "humaneval",
                "prompt": r["prompt"],
                "test": r["test"],
                "entry_point": r["entry_point"],
                "canonical_solution": r.get("canonical_solution", ""),
            })
        _write_jsonl(he_path, records)
    he_rows = _read_jsonl(he_path)
    manifest["datasets"]["humaneval"] = {
        "file": he_path.name,
        "count": len(he_rows),
        "sha256": sha256_file(he_path),
        "source": "openai/openai_humaneval:test",
    }

    # 2. GSM8K (200 deterministic stratified by question length quartile, seed=42)
    gsm_path = datasets_dir / DATASET_TARGETS["gsm8k"]["filename"]
    if force or not gsm_path.exists():
        log("Preparing GSM8K (200 stratified test problems, seed=%d)..." % seed)
        rows = _fetch_hf_rows("openai/gsm8k", "main", "test", max_workers=6)
        indexed = [(i, r) for i, r in enumerate(rows)]
        # Sort by question character length, split into 4 quartiles, sample 50 each
        by_len = sorted(indexed, key=lambda pair: (len(pair[1]["question"]), pair[0]))
        n = len(by_len)
        rng = random.Random(seed)
        chosen: list[tuple[int, dict[str, Any]]] = []
        for q in range(4):
            lo = (q * n) // 4
            hi = ((q + 1) * n) // 4
            bucket = list(by_len[lo:hi])
            rng.shuffle(bucket)
            chosen.extend(bucket[:50])
        chosen.sort(key=lambda pair: pair[0])
        records = []
        for idx, r in chosen:
            gold = extract_gsm8k_gold(r["answer"])
            records.append({
                "id": f"gsm8k_{idx:04d}",
                "index": idx,
                "benchmark": "gsm8k",
                "question": r["question"],
                "answer_text": r["answer"],
                "gold_answer": gold,
            })
        _write_jsonl(gsm_path, records)
    gsm_rows = _read_jsonl(gsm_path)
    manifest["datasets"]["gsm8k"] = {
        "file": gsm_path.name,
        "count": len(gsm_rows),
        "sha256": sha256_file(gsm_path),
        "source": "openai/gsm8k:main:test (stratified 4 length quartiles x 50)",
    }

    # 3. MMLU-Pro (280 deterministic stratified: 20 per subject x 14 subjects, seed=42)
    mp_path = datasets_dir / DATASET_TARGETS["mmlu_pro"]["filename"]
    if force or not mp_path.exists():
        log("Preparing MMLU-Pro (280 stratified: 20/subject x 14 subjects, seed=%d)..." % seed)
        rows = _fetch_hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", max_workers=6)
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cat[str(r["category"])].append(r)
        rng = random.Random(seed)
        records = []
        for cat in sorted(by_cat.keys()):
            items = sorted(by_cat[cat], key=lambda x: int(x["question_id"]))
            rng.shuffle(items)
            picked = sorted(items[:20], key=lambda x: int(x["question_id"]))
            for r in picked:
                records.append({
                    "id": f"mmlu_pro_{int(r['question_id']):05d}",
                    "question_id": int(r["question_id"]),
                    "benchmark": "mmlu_pro",
                    "category": cat,
                    "question": r["question"],
                    "options": list(r["options"]),
                    "answer": str(r["answer"]).strip().upper(),
                    "answer_index": int(r["answer_index"]),
                })
        _write_jsonl(mp_path, records)
    mp_rows = _read_jsonl(mp_path)
    manifest["datasets"]["mmlu_pro"] = {
        "file": mp_path.name,
        "count": len(mp_rows),
        "sha256": sha256_file(mp_path),
        "source": "TIGER-Lab/MMLU-Pro:test (20/subject x 14 subjects)",
    }

    # 4. IFEval (200 deterministic stratified by instruction-count bucket, seed=42)
    if_path = datasets_dir / DATASET_TARGETS["ifeval"]["filename"]
    if force or not if_path.exists():
        log("Preparing IFEval (200 stratified prompts, seed=%d)..." % seed)
        rows = _load_ifeval_raw()
        by_ninst: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            bkt = min(len(r["instruction_id_list"]), 3)
            by_ninst[bkt].append(r)
        total_raw = len(rows)
        rng = random.Random(seed)
        # Proportional stratification summing to exactly 200
        buckets = sorted(by_ninst.keys())
        quotas = {b: int(round(200 * len(by_ninst[b]) / total_raw)) for b in buckets}
        diff = 200 - sum(quotas.values())
        if diff != 0:
            largest_b = max(buckets, key=lambda b: len(by_ninst[b]))
            quotas[largest_b] += diff
        chosen_if: list[dict[str, Any]] = []
        for b in buckets:
            items = sorted(by_ninst[b], key=lambda x: int(x["key"]))
            rng.shuffle(items)
            chosen_if.extend(items[: quotas[b]])
        chosen_if.sort(key=lambda x: int(x["key"]))
        records = []
        for r in chosen_if:
            records.append({
                "id": f"ifeval_{int(r['key']):04d}",
                "key": int(r["key"]),
                "benchmark": "ifeval",
                "prompt": r["prompt"],
                "instruction_id_list": list(r["instruction_id_list"]),
                "kwargs": list(r["kwargs"]),
            })
        _write_jsonl(if_path, records)
    if_rows = _read_jsonl(if_path)
    manifest["datasets"]["ifeval"] = {
        "file": if_path.name,
        "count": len(if_rows),
        "sha256": sha256_file(if_path),
        "source": "google/IFEval:train (200 stratified by instruction count)",
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Frozen benchmark pack ready in {datasets_dir}")
    return manifest


def _load_ifeval_raw() -> list[dict[str, Any]]:
    try:
        from huggingface_hub import hf_hub_download
        local_p = Path(hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset"))
        return _read_jsonl(local_p)
    except Exception:
        return _fetch_hf_rows("google/IFEval", "default", "train", max_workers=4)


def _get_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def load_benchmark_items(
    datasets_dir: Path,
    benchmark: str,
    limit: int = 0,
    stratified: bool = False,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    path = datasets_dir / DATASET_TARGETS[benchmark]["filename"]
    if not path.exists():
        prepare_datasets(datasets_dir)
    rows = _read_jsonl(path)
    if limit <= 0 or limit >= len(rows):
        return rows
    if not stratified:
        return rows[:limit]
    # Deterministic stratified subsample of the frozen benchmark pack
    rng = random.Random(seed + 1009)
    if benchmark == "mmlu_pro":
        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_cat[str(r["category"])].append(r)
        cats = sorted(by_cat.keys())
        base_q = limit // len(cats)
        rem = limit - base_q * len(cats)
        chosen: list[dict[str, Any]] = []
        for idx, cat in enumerate(cats):
            k = base_q + (1 if idx < rem else 0)
            pool = list(by_cat[cat])
            rng.shuffle(pool)
            chosen.extend(sorted(pool[:k], key=lambda x: int(x["question_id"])))
        return chosen
    if benchmark == "gsm8k":
        by_len = sorted(rows, key=lambda r: (len(r["question"]), int(r["index"])))
        n = len(by_len)
        base_q = limit // 4
        rem = limit - base_q * 4
        chosen = []
        for q in range(4):
            lo = (q * n) // 4
            hi = ((q + 1) * n) // 4
            bucket = list(by_len[lo:hi])
            rng.shuffle(bucket)
            chosen.extend(bucket[: base_q + (1 if q < rem else 0)])
        chosen.sort(key=lambda r: int(r["index"]))
        return chosen
    if benchmark == "ifeval":
        by_ninst: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_ninst[min(len(r["instruction_id_list"]), 3)].append(r)
        buckets = sorted(by_ninst.keys())
        quotas = {b: int(round(limit * len(by_ninst[b]) / len(rows))) for b in buckets}
        diff = limit - sum(quotas.values())
        if diff != 0:
            largest_b = max(buckets, key=lambda b: len(by_ninst[b]))
            quotas[largest_b] += diff
        chosen = []
        for b in buckets:
            pool = list(by_ninst[b])
            rng.shuffle(pool)
            chosen.extend(pool[: quotas[b]])
        chosen.sort(key=lambda r: int(r["key"]))
        return chosen
    pool = list(rows)
    rng.shuffle(pool)
    return sorted(pool[:limit], key=lambda r: int(r.get("index", 0)))


def load_hard_suite_items(
    cases_path: Path = DEFAULT_HARD_CASES_PATH,
    smoke_only: bool = False,
    domains: list[str] | None = None,
    limit: int = 0,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Load curated zero-download hard capability cases from tests/eval_cases_hard.json."""
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    if int(raw.get("schema_version", 0)) != 1:
        raise ValueError(f"Unsupported hard cases schema_version: {raw.get('schema_version')}")
    allowed_domains = list(domains) if domains else list(raw.get("domains") or HARD_DOMAINS)
    for d in allowed_domains:
        if d not in HARD_DOMAINS:
            raise ValueError(f"Unknown hard suite domain '{d}'. Valid: {HARD_DOMAINS}")

    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in allowed_domains}
    for c in raw.get("cases") or []:
        dom = str(c["domain"])
        if dom not in by_domain:
            continue
        if smoke_only and not bool(c.get("smoke", False)):
            continue
        item = dict(c)
        item["benchmark"] = dom
        item["category"] = c.get("subject", dom)
        item["suite"] = "hard-smoke" if smoke_only else "hard"
        by_domain[dom].append(item)

    if limit > 0:
        for dom in allowed_domains:
            by_domain[dom] = by_domain[dom][:limit]

    meta = {
        "name": raw.get("name", "sparkles_hard_32"),
        "file": cases_path.name,
        "sha256": sha256_file(cases_path),
        "smoke_only": smoke_only,
        "count": sum(len(v) for v in by_domain.values()),
    }
    return meta, by_domain


# ============================================================================
# Prompt Builders (Identical Chat Messages for OpenAI HTTP & BF16 PyTorch)
# ============================================================================

def build_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    if item.get("suite") in ("hard", "hard-smoke") or "answer_type" in item:
        atype = item.get("answer_type", "exact")
        if atype == "mcq":
            letters = "ABCDEFGHIJ"
            opts = item["options"]
            opts_lines = [f"{letters[i]}. {opt}" for i, opt in enumerate(opts)]
            last_letter = letters[len(opts) - 1]
            user = (
                "Analyze the problem carefully and concisely, then end your response with "
                f"`FINAL ANSWER: (X)` where X is a single letter from A to {last_letter}.\n\n"
                f"Question: {item['question']}\n\n"
                "Options:\n" + "\n".join(opts_lines)
            )
            return [{"role": "user", "content": user}]
        user = (
            "Solve the following problem carefully. Show concise reasoning, then end your response "
            "on the last line in the exact format `FINAL ANSWER: <answer>`.\n\n"
            f"Question: {item['question']}"
        )
        return [{"role": "user", "content": user}]

    bench = item["benchmark"]
    if bench == "humaneval":
        user = (
            "Complete the following Python function. Return only a single ```python code block "
            "containing the complete working implementation (including any needed imports and the function signature).\n\n"
            f"```python\n{item['prompt']}```"
        )
        return [{"role": "user", "content": user}]
    if bench == "gsm8k":
        user = (
            "Solve the following math problem step by step. "
            "Put your final numeric answer on the last line in the exact format `#### <number>`.\n\n"
            f"Question: {item['question']}"
        )
        return [{"role": "user", "content": user}]
    if bench == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts_lines = [f"{letters[i]}. {opt}" for i, opt in enumerate(item["options"])]
        last_letter = letters[len(item["options"]) - 1]
        user = (
            "Answer the following multiple-choice question. Reason concisely, then end your response "
            f"with `The answer is (X).` where X is a single letter from A to {last_letter}.\n\n"
            f"Question: {item['question']}\n\n"
            "Options:\n" + "\n".join(opts_lines)
        )
        return [{"role": "user", "content": user}]
    if bench == "ifeval":
        # Official IFEval: pass prompt verbatim as user turn with no extra wrapper
        return [{"role": "user", "content": item["prompt"]}]
    raise ValueError(f"Unknown benchmark: {bench}")


# ============================================================================
# Grader 1: HumanEval (Code Extraction + Isolated Subprocess Execution)
# ============================================================================

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_prompt_imports(prompt: str) -> str:
    lines = []
    for line in prompt.splitlines():
        s = line.strip()
        if s.startswith("import ") or s.startswith("from "):
            lines.append(line)
        elif s.startswith("def "):
            break
    return "\n".join(lines)


def extract_humaneval_code(response: str, prompt: str, entry_point: str) -> str:
    text = response.strip()
    blocks = _FENCE_RE.findall(text)
    code = ""
    if blocks:
        # Prefer a block defining entry_point; else first non-empty block
        for b in blocks:
            if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", b):
                code = b
                break
        if not code:
            code = blocks[0]
    else:
        # Handle unclosed fence if truncated
        m_open = re.search(r"```(?:python|py)?\s*\n(.*)$", text, re.DOTALL | re.IGNORECASE)
        code = m_open.group(1) if m_open else text

    code = code.strip("\r\n")
    if re.search(rf"(?m)^def\s+{re.escape(entry_point)}\b", code):
        # Complete function definition returned; ensure imports from prompt are present
        imp = _extract_prompt_imports(prompt)
        if imp:
            missing = [ln for ln in imp.splitlines() if ln.strip() and ln.strip() not in code]
            if missing:
                return "\n".join(missing) + "\n\n" + code + "\n"
        return code + "\n"

    # Body-only completion: ensure indentation and append to prompt
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = [("    " + ln if ln.strip() else ln) for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def grade_humaneval(item: dict[str, Any], response: str, timeout_s: float = 5.0) -> dict[str, Any]:
    if not response or not response.strip():
        return {"passed": False, "reason": "empty_response"}
    program = extract_humaneval_code(response, item["prompt"], item["entry_point"])
    full_script = (
        f"{program}\n\n"
        f"{item['test']}\n\n"
        f"check({item['entry_point']})\n"
    )
    with tempfile.TemporaryDirectory(prefix="sparkles_he_") as td:
        script_path = Path(td) / "solution.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "timeout"}
        if proc.returncode == 0:
            return {"passed": True, "reason": "ok"}
        stderr = (proc.stderr or "").strip()
        if "SyntaxError" in stderr or "IndentationError" in stderr:
            reason = "syntax_error"
        elif "AssertionError" in stderr:
            reason = "assertion_error"
        else:
            reason = "runtime_error"
        return {"passed": False, "reason": reason, "error_tail": stderr[-300:]}


# ============================================================================
# Grader 2: GSM8K (Numeric Extraction & Tolerance Grading)
# ============================================================================

def _parse_number_str(raw: str) -> float | None:
    s = raw.strip()
    s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "")
    s = s.rstrip(".")
    s = s.strip()
    if not s:
        return None
    # Handle LaTeX [+-]\frac{a}{b}
    m_frac = re.fullmatch(r"([+-])?\\(?:d|t)?frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        denom = float(m_frac.group(3))
        return sign * float(m_frac.group(2)) / denom if denom != 0 else None
    # Handle plain fraction a/b
    m_pfrac = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)", s)
    if m_pfrac:
        denom = float(m_pfrac.group(2))
        return float(m_pfrac.group(1)) / denom if denom != 0 else None
    # Strip trailing units/words if a number leads
    m_num = re.search(r"[+-]?\d+(?:\.\d+)?", s)
    if not m_num:
        return None
    try:
        return float(m_num.group(0))
    except ValueError:
        return None


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        return m.group(1).strip().replace(",", "")
    return answer_text.strip()


def _extract_boxed_contents(text: str) -> list[str]:
    results: list[str] = []
    idx = 0
    needle = r"\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos < 0:
            break
        start = pos + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
        idx = i
    return results


def extract_gsm8k_prediction(response: str) -> float | None:
    if not response or not response.strip():
        return None
    # 1. Explicit #### marker (prefer last match)
    hashes = re.findall(r"####\s*([^\n]+)", response)
    for cand in reversed(hashes):
        val = _parse_number_str(cand)
        if val is not None:
            return val
    # 2. LaTeX \boxed{...} (prefer last match)
    boxed = _extract_boxed_contents(response)
    for cand in reversed(boxed):
        val = _parse_number_str(cand)
        if val is not None:
            return val
    # 3. "final answer is ..." / "answer: ..."
    ans_matches = re.findall(
        r"(?:final\s+answer\s+is|final\s+answer\s*:|the\s+answer\s+is|answer\s*:)\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
        response,
        re.IGNORECASE,
    )
    if ans_matches:
        val = _parse_number_str(ans_matches[-1])
        if val is not None:
            return val
    # 4. Last numeric token in response
    nums = re.findall(r"(?<![A-Za-z0-9_])[+-]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])", response)
    if nums:
        return _parse_number_str(nums[-1])
    return None


def grade_gsm8k(item: dict[str, Any], response: str) -> dict[str, Any]:
    gold = _parse_number_str(str(item["gold_answer"]))
    pred = extract_gsm8k_prediction(response)
    if gold is None or pred is None:
        return {"passed": False, "pred": pred, "gold": gold, "reason": "no_number"}
    tol = max(1e-4, 1e-6 * abs(gold))
    passed = abs(pred - gold) <= tol
    return {"passed": passed, "pred": pred, "gold": gold, "reason": "ok" if passed else "wrong_value"}


# ============================================================================
# Grader 3: MMLU-Pro (10-way A-J Letter Extraction + Per-Subject Breakdown)
# ============================================================================

def extract_mmlu_pro_letter(response: str, num_options: int = 10) -> str | None:
    if not response or not response.strip():
        return None
    valid = set("ABCDEFGHIJ"[:num_options])

    # 1. Explicit "The answer is (X)" / "Final Answer: (X)" / "Answer: X"
    patterns = [
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*\*{0,2}\(?\s*([A-J])\s*\)?\*{0,2}(?:\b|\.)",
        r"(?:therefore|thus|hence|so),?\s+(?:the\s+)?(?:correct\s+)?(?:answer|option|choice)\s+is\s+\*{0,2}\(?\s*([A-J])\s*\)?\*{0,2}",
        r"(?:correct\s+)?(?:option|choice)\s*(?:is|:)\s*\*{0,2}\(?\s*([A-J])\s*\)?\*{0,2}(?:\b|\.)",
    ]
    for pat in patterns:
        matches = re.findall(pat, response, re.IGNORECASE)
        for m in reversed(matches):
            ch = m.upper()
            if ch in valid:
                return ch

    # 2. \boxed{X} or \boxed{(X)}
    for bx in reversed(_extract_boxed_contents(response)):
        m = re.search(r"\b([A-J])\b", bx.upper())
        if m and m.group(1) in valid:
            return m.group(1)

    # 3. Last non-empty line standalone letter like "(G)" or "G." or "**G**"
    lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m = re.fullmatch(r"[\*\(\[\s]*([A-J])[\*\)\]\.\:\s]*", ln)
        if m and m.group(1) in valid:
            return m.group(1)

    # 4. Last parenthesized uppercase option letter e.g. "(H)"
    parens = re.findall(r"\(([A-J])\)", response)
    for ch in reversed(parens):
        if ch in valid:
            return ch

    return None


def grade_mmlu_pro(item: dict[str, Any], response: str) -> dict[str, Any]:
    num_opts = len(item["options"])
    gold = str(item["answer"]).strip().upper()
    pred = extract_mmlu_pro_letter(response, num_opts)
    passed = (pred == gold)
    return {
        "passed": passed,
        "pred": pred,
        "gold": gold,
        "category": item["category"],
        "reason": "ok" if passed else ("no_letter" if pred is None else "wrong_letter"),
    }


# ============================================================================
# Grader 4: IFEval (All 25 Official Programmatic Verifiers + Strict & Loose)
# ============================================================================

_SENT_ABBREVS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig",
    "no", "vol", "inc", "ltd", "co", "corp", "dept", "est", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "e.g", "i.e", "a.m", "p.m",
}


def _count_sentences(text: str) -> int:
    s = text.strip()
    if not s:
        return 0
    # Protect common abbreviations and decimal numbers from splitting
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", s)
    protected = re.sub(r"\b(e\.g|i\.e|U\.S|U\.K|a\.m|p\.m)\.", lambda m: m.group(0).replace(".", "<DOT>"), protected, flags=re.IGNORECASE)

    def _repl_abbr(m: re.Match[str]) -> str:
        w = m.group(1)
        if w.lower() in _SENT_ABBREVS:
            return w + "<DOT>"
        return m.group(0)

    protected = re.sub(r"\b([A-Za-z]{1,4})\.", _repl_abbr, protected)
    # Split on sentence-ending punctuation followed by whitespace or end
    parts = [p.strip() for p in re.split(r"(?<=[.!?])(?:\s+|$)", protected) if p.strip()]
    # Fallback: newline-separated non-punctuated lines if single block
    if not parts:
        return 0
    return len(parts)


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "less than":
        return actual < target
    if rel == "at least":
        return actual >= target
    raise ValueError(f"Unknown IFEval relation: {relation!r}")


# Pure-stdlib language detector covering all 22 languages in google/IFEval + English
_LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "in", "to", "of", "that", "for", "with", "you", "this", "are", "have", "not", "be"},
    "de": {"der", "die", "das", "und", "ist", "ein", "eine", "nicht", "ich", "sie", "mit", "auf", "für", "von", "den", "dem", "zu", "sich", "auch", "wie"},
    "fi": {"ja", "on", "ei", "että", "oli", "se", "kun", "mutta", "hän", "ovat", "niin", "jos", "myös", "vain", "tämä", "kanssa", "tai", "joka", "olen"},
    "it": {"il", "la", "di", "che", "è", "per", "un", "una", "non", "con", "sono", "nel", "della", "gli", "anche", "come", "più", "questo", "alla", "dei"},
    "pt": {"de", "que", "o", "a", "e", "do", "da", "em", "um", "para", "com", "não", "uma", "os", "no", "se", "na", "por", "mais", "como", "são", "dos"},
    "sw": {"na", "ya", "wa", "ni", "kwa", "katika", "la", "za", "au", "lakini", "kama", "kuwa", "hii", "hiyo", "watu", "sana", "pia", "kutoka", "ambayo", "yake"},
}

_VI_CHARS = set("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")


def _detect_language(text: str) -> str:
    if not text or not text.strip():
        return "unknown"
    script_counts: Counter[str] = Counter()
    for ch in text:
        cp = ord(ch)
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF:
            script_counts["arabic"] += 1
        elif 0x0400 <= cp <= 0x04FF:
            script_counts["cyrillic"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            script_counts["bn"] += 1
        elif 0x0900 <= cp <= 0x097F:
            script_counts["devanagari"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            script_counts["gu"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            script_counts["pa"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            script_counts["kn"] += 1
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            script_counts["ko"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            script_counts["ta"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            script_counts["te"] += 1
        elif 0x0E00 <= cp <= 0x0E7F:
            script_counts["th"] += 1
        elif ch.isalpha():
            script_counts["latin"] += 1

    if not script_counts:
        return "unknown"
    top_script, _ = script_counts.most_common(1)[0]

    if top_script in ("bn", "gu", "pa", "kn", "ko", "ta", "te", "th"):
        return top_script

    if top_script == "arabic":
        # Distinguish Persian (fa), Urdu (ur), Arabic (ar)
        ur_chars = sum(1 for c in text if c in "ٹڈڑںےھہ")
        fa_chars = sum(1 for c in text if c in "پچژگی")
        words = set(re.findall(r"[\u0600-\u06FF]+", text))
        ur_sw = len(words & {"ہے", "ہیں", "اور", "کے", "کی", "کو", "میں", "سے", "کا", "پر", "یہ", "نہیں"})
        fa_sw = len(words & {"است", "در", "به", "از", "که", "را", "این", "با", "برای", "می", "یک", "هم"})
        ar_sw = len(words & {"في", "من", "على", "إلى", "عن", "أن", "هذا", "هذه", "التي", "الذي", "مع", "كان"})
        if ur_chars > 0 or ur_sw > max(fa_sw, ar_sw):
            return "ur"
        if fa_chars > 0 or fa_sw > ar_sw:
            return "fa"
        return "ar"

    if top_script == "cyrillic":
        # Distinguish Bulgarian (bg) vs Russian (ru)
        ru_only = sum(1 for c in text.lower() if c in "ыэё")
        words = set(re.findall(r"[\u0400-\u04FF]+", text.lower()))
        bg_sw = len(words & {"и", "на", "се", "за", "от", "да", "че", "не", "е", "са", "със", "като", "ще", "който", "това"})
        ru_sw = len(words & {"и", "в", "не", "на", "что", "с", "как", "это", "по", "но", "из", "для", "или", "быть", "чтобы"})
        if ru_only > 0 or ru_sw > bg_sw:
            return "ru"
        return "bg"

    if top_script == "devanagari":
        # Distinguish Hindi (hi), Marathi (mr), Nepali (ne)
        words = set(re.findall(r"[\u0900-\u097F]+", text))
        hi_sw = len(words & {"है", "हैं", "और", "के", "की", "को", "में", "से", "का", "पर", "यह", "नहीं", "एक", "लिए"})
        mr_sw = len(words & {"आहे", "आहेत", "आणि", "च्या", "ला", "मध्ये", "पासून", "या", "नाही", "एक", "साठी", "ते", "तो", "ती", "होते"})
        ne_sw = len(words & {"छ", "छन्", "र", "को", "का", "की", "लाई", "मा", "बाट", "यो", "होइन", "एक", "लागि", "थियो", "पनि", "गर्न"})
        if mr_sw > max(hi_sw, ne_sw) or "ळ" in text:
            return "mr"
        if ne_sw > max(hi_sw, mr_sw):
            return "ne"
        return "hi"

    # Latin script: check Vietnamese diacritics first
    low = text.lower()
    vi_hits = sum(1 for c in low if c in _VI_CHARS)
    if vi_hits >= max(3, int(0.03 * max(1, script_counts["latin"]))):
        return "vi"

    words_list = re.findall(r"[a-zA-Zäöüßàèéìòùáíóúãõçêôâ]+", low)
    scores: dict[str, float] = {}
    for lang, sw in _LATIN_STOPWORDS.items():
        scores[lang] = float(sum(1 for w in words_list if w in sw))
    # Diacritic boosts
    scores["de"] += 2.0 * sum(1 for c in low if c in "äöüß")
    scores["fi"] += 1.5 * sum(1 for c in low if c in "äö")
    scores["pt"] += 2.0 * sum(1 for c in low if c in "ãõçêô")
    scores["it"] += 1.5 * sum(1 for c in low if c in "àèìòù")
    best_lang = max(scores.items(), key=lambda kv: kv[1])
    if best_lang[1] <= 0:
        return "en"
    return best_lang[0]


def check_ifeval_instruction(inst_id: str, kw: dict[str, Any], response: str) -> bool:
    kw = kw or {}
    val = response or ""

    if inst_id == "change_case:capital_word_frequency":
        words = re.findall(r"\w+", val)
        cap_words = [w for w in words if w.isupper() and any(c.isalpha() for c in w)]
        return _compare_relation(len(cap_words), int(kw["capital_frequency"]), str(kw["capital_relation"]))

    if inst_id == "change_case:english_capital":
        return val.isupper() and any(c.isalpha() for c in val)

    if inst_id == "change_case:english_lowercase":
        return val.islower() and any(c.isalpha() for c in val)

    if inst_id == "combination:repeat_prompt":
        p = str(kw["prompt_to_repeat"]).strip().lower()
        return val.strip().lower().startswith(p)

    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in val.split("******")]
        valid_parts = [p for p in parts if p]
        return len(valid_parts) == 2 and valid_parts[0] != valid_parts[1]

    if inst_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\]]+\]", val)
        return len(placeholders) >= int(kw["num_placeholders"])

    if inst_id == "detectable_content:postscript":
        marker = str(kw["postscript_marker"]).strip()
        if marker.upper().replace(".", "").replace(" ", "") == "PPS":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        else:
            pat = r"\s*p\.\s?s\..*$"
        return bool(re.search(pat, val, re.IGNORECASE | re.MULTILINE))

    if inst_id == "detectable_format:constrained_response":
        v = val.strip()
        return any(opt in v for opt in ("My answer is yes.", "My answer is no.", "My answer is maybe."))

    if inst_id == "detectable_format:json_format":
        v = val.strip()
        v = re.sub(r"^```(?:json|JSON)?\s*\n?", "", v)
        v = re.sub(r"\n?```\s*$", "", v).strip()
        try:
            json.loads(v)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:multiple_sections":
        splitter = str(kw["section_spliter"])
        matches = re.findall(rf"\s?{re.escape(splitter)}\s?\d+\s?", val)
        return len(matches) >= int(kw["num_sections"])

    if inst_id == "detectable_format:number_bullet_lists":
        b1 = re.findall(r"^\s*\*[^\*].*$", val, re.MULTILINE)
        b2 = re.findall(r"^\s*-[^\-].*$", val, re.MULTILINE)
        return (len(b1) + len(b2)) == int(kw["num_bullets"])

    if inst_id == "detectable_format:number_highlighted_sections":
        num_hl = 0
        # Bold **...** and italic *...* (matching official IFEval HighlightSectionChecker)
        for m in re.findall(r"\*[^\n\*]*\*", val):
            if m.strip("*").strip():
                num_hl += 1
        for m in re.findall(r"\*\*[^\n\*]*\*\*", val):
            if m.strip("*").strip():
                num_hl += 1
        return num_hl >= int(kw["num_highlights"])

    if inst_id == "detectable_format:title":
        titles = re.findall(r"<<[^\n]+>>", val)
        return any(t.lstrip("<").rstrip(">").strip() for t in titles)

    if inst_id == "keywords:existence":
        keywords = kw.get("keywords") or []
        return all(re.search(re.escape(str(k)), val, re.IGNORECASE) is not None for k in keywords)

    if inst_id == "keywords:forbidden_words":
        forbidden = kw.get("forbidden_words") or []
        return all(re.search(r"\b" + re.escape(str(w)) + r"\b", val, re.IGNORECASE) is None for w in forbidden)

    if inst_id == "keywords:frequency":
        cnt = len(re.findall(re.escape(str(kw["keyword"])), val, re.IGNORECASE))
        return _compare_relation(cnt, int(kw["frequency"]), str(kw["relation"]))

    if inst_id == "keywords:letter_frequency":
        letter = str(kw["letter"]).lower()
        cnt = val.lower().count(letter)
        return _compare_relation(cnt, int(kw["let_frequency"]), str(kw["let_relation"]))

    if inst_id == "language:response_language":
        target_lang = str(kw["language"]).lower()
        return _detect_language(val) == target_lang

    if inst_id == "length_constraints:nth_paragraph_first_word":
        num_p = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        first_word = str(kw["first_word"]).strip().lower()
        paragraphs = [p.strip() for p in re.split(r"\n\n+", val.strip()) if p.strip()]
        if len(paragraphs) != num_p or nth < 1 or nth > len(paragraphs):
            return False
        target_p = paragraphs[nth - 1]
        tokens = target_p.split()
        if not tokens:
            return False
        w0 = tokens[0].lstrip(" \"'(*#-_`").rstrip(".,!?;:\"'*)`").lower()
        return w0 == first_word

    if inst_id == "length_constraints:number_paragraphs":
        # Official IFEval ParagraphChecker splits on "***"
        num_p = int(kw["num_paragraphs"])
        parts = re.split(r"\s?\*\*\*\s?", val)
        valid = len(parts)
        for i, p in enumerate(parts):
            if not p.strip():
                if i == 0 or i == len(parts) - 1:
                    valid -= 1
                else:
                    return False
        return valid == num_p

    if inst_id == "length_constraints:number_sentences":
        return _compare_relation(_count_sentences(val), int(kw["num_sentences"]), str(kw["relation"]))

    if inst_id == "length_constraints:number_words":
        return _compare_relation(_count_words(val), int(kw["num_words"]), str(kw["relation"]))

    if inst_id == "punctuation:no_comma":
        return "," not in val

    if inst_id == "startend:end_checker":
        phrase = str(kw["end_phrase"]).strip().strip('"').lower()
        v = val.strip().strip('"').lower()
        return v.endswith(phrase)

    if inst_id == "startend:quotation":
        v = val.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'

    raise ValueError(f"Unsupported IFEval instruction_id: {inst_id}")


def _ifeval_loose_variants(response: str) -> list[str]:
    r = response or ""
    lines = r.split("\n")
    r_rm_first = "\n".join(lines[1:]) if len(lines) > 1 else ""
    r_rm_last = "\n".join(lines[:-1]) if len(lines) > 1 else ""
    r_rm_both = "\n".join(lines[1:-1]) if len(lines) > 2 else ""
    r_no_star = r.replace("*", "")
    r_no_star_first = r_rm_first.replace("*", "")
    r_no_star_last = r_rm_last.replace("*", "")
    r_no_star_both = r_rm_both.replace("*", "")
    return [r, r_rm_first, r_rm_last, r_rm_both, r_no_star, r_no_star_first, r_no_star_last, r_no_star_both]


def grade_ifeval(item: dict[str, Any], response: str) -> dict[str, Any]:
    inst_ids = item["instruction_id_list"]
    kw_list = item["kwargs"]
    strict_flags: list[bool] = []
    loose_flags: list[bool] = []
    variants = _ifeval_loose_variants(response)

    for iid, kw in zip(inst_ids, kw_list):
        s_ok = check_ifeval_instruction(iid, kw, response)
        strict_flags.append(s_ok)
        if s_ok:
            loose_flags.append(True)
        else:
            loose_flags.append(any(check_ifeval_instruction(iid, kw, v) for v in variants[1:]))

    prompt_strict = all(strict_flags) if strict_flags else False
    prompt_loose = all(loose_flags) if loose_flags else False
    return {
        "passed": prompt_strict,
        "prompt_strict": prompt_strict,
        "prompt_loose": prompt_loose,
        "inst_strict": strict_flags,
        "inst_loose": loose_flags,
        "num_instructions": len(inst_ids),
    }


# ============================================================================
# Grader 5: ds4-Style Post-</think> Strict & Lenient Extractors (Hard Suite)
# ============================================================================

def strip_thinking_blocks(response: str) -> tuple[str, bool]:
    """Strip <think>...</think> (and Inkling-2 thinking tags) from raw responses.

    Returns (visible_text, truncated_in_think).
    If an opening <think> tag is present without a closing </think>, returns ("", True)
    so partial reasoning inside an unclosed thinking block is never mis-scored as an answer.
    """
    if not response:
        return "", False
    text = response
    # Handle Inkling-2 raw thinking tag if ever present in raw text
    if "<|content_thinking|>" in text:
        if "<|content_text|>" in text:
            text = text.rsplit("<|content_text|>", 1)[1]
        elif "<|end_message|>" in text:
            text = text.rsplit("<|end_message|>", 1)[1]
        else:
            return "", True
    # Strip any residual Inkling-2 protocol tokens
    text = re.sub(r"<\|(?:message_model|content_text|end_message|content_model_end_sampling)\|>", "", text)

    low = text.lower()
    if "</think>" in low:
        idx = low.rfind("</think>")
        visible = text[idx + len("</think>") :].strip()
        return visible, False
    if "<think>" in low:
        return "", True
    return text.strip(), False


def _normalize_exact_token(raw: str) -> str:
    s = raw.strip()
    # Strip markdown emphasis / inline code / math dollar delimiters
    s = re.sub(r"^[\*`\$]+", "", s)
    s = re.sub(r"[\*`\$]+$", "", s)
    s = s.strip()
    # Unwrap simple \text{...} or \mathrm{...}
    m_txt = re.fullmatch(r"\\(?:text|mathrm|mathbf)\{(.+)\}", s)
    if m_txt:
        s = m_txt.group(1).strip()
    # Strip trailing period/comma/semicolon/colon (keep minus sign and fraction slash)
    s = s.rstrip(".,;:!?")
    return s.strip()


def _parse_exact_rational(raw: str) -> Fraction | None:
    s = _normalize_exact_token(raw).replace(",", "")
    if not s:
        return None
    m_lfrac = re.fullmatch(r"([+-])?\\(?:d|t)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m_lfrac:
        sign = -1 if m_lfrac.group(1) == "-" else 1
        num = int(m_lfrac.group(2))
        den = int(m_lfrac.group(3))
        return Fraction(sign * num, den) if den != 0 else None
    m_pfrac = re.fullmatch(r"([+-]?\d+)\s*/\s*([+-]?\d+)", s)
    if m_pfrac:
        den = int(m_pfrac.group(2))
        return Fraction(int(m_pfrac.group(1)), den) if den != 0 else None
    m_dec = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s)
    if m_dec:
        try:
            return Fraction(s)
        except ValueError:
            return None
    return None


def extract_answer_strict(
    response: str,
    answer_type: str = "exact",
    num_options: int = 10,
) -> str | None:
    """Strict ds4-style extractor: strips <think>...</think> and requires an explicit answer marker."""
    visible, truncated = strip_thinking_blocks(response)
    if truncated or not visible:
        return None

    if answer_type == "mcq":
        valid = set("ABCDEFGHIJ"[:num_options])
        patterns = [
            r"final\s+answer\s*(?:is|:)\s*\*{0,2}\(?\s*([A-J])\s*\)?\*{0,2}(?:\b|\.)",
            r"(?:the\s+)?answer\s*(?:is|:)\s*\*{0,2}\(?\s*([A-J])\s*\)?\*{0,2}(?:\b|\.)",
            r"####\s*\(?\s*([A-J])\s*\)?(?:\b|\.)",
        ]
        for pat in patterns:
            matches = re.findall(pat, visible, re.IGNORECASE)
            for m in reversed(matches):
                ch = m.upper()
                if ch in valid:
                    return ch
        for bx in reversed(_extract_boxed_contents(visible)):
            m = re.fullmatch(r"[\s\(\[]*([A-J])[\s\)\]\.]*", bx.strip().upper())
            if m and m.group(1) in valid:
                return m.group(1)
        return None

    # Exact answer strict patterns (prefer last explicit marker in visible post-</think> text)
    # 1. FINAL ANSWER: <val>
    fa = re.findall(r"final\s+answer\s*(?::|is)\s*([^\n]+)", visible, re.IGNORECASE)
    for cand in reversed(fa):
        tok = _normalize_exact_token(cand)
        if tok:
            return tok
    # 2. #### <val>
    hashes = re.findall(r"####\s*([^\n]+)", visible)
    for cand in reversed(hashes):
        tok = _normalize_exact_token(cand)
        if tok:
            return tok
    # 3. \boxed{...}
    boxed = _extract_boxed_contents(visible)
    for cand in reversed(boxed):
        tok = _normalize_exact_token(cand)
        if tok:
            return tok
    # 4. "The answer is <val>" / "Answer: <val>"
    ans = re.findall(r"(?:the\s+answer\s+is|answer\s*:)\s*([^\n]+)", visible, re.IGNORECASE)
    for cand in reversed(ans):
        tok = _normalize_exact_token(cand)
        if tok:
            return tok
    return None


def extract_answer_lenient(
    response: str,
    answer_type: str = "exact",
    num_options: int = 10,
    prefer_numeric: bool = False,
) -> str | None:
    """Lenient ds4-style extractor: strips <think>...</think>, tries strict first, then structured fallbacks."""
    visible, truncated = strip_thinking_blocks(response)
    if truncated or not visible:
        return None

    strict = extract_answer_strict(visible, answer_type=answer_type, num_options=num_options)
    if strict is not None:
        return strict

    if answer_type == "mcq":
        return extract_mmlu_pro_letter(visible, num_options=num_options)

    # Lenient exact fallback on post-</think> visible text
    lines = [ln.strip() for ln in visible.splitlines() if ln.strip()]
    if not lines:
        return None
    last_line = _normalize_exact_token(lines[-1])
    if last_line:
        if prefer_numeric:
            m_fracs = re.findall(r"([+-]?\d+\s*/\s*[+-]?\d+|[+-]?\\(?:d|t)?frac\{[+-]?\d+\}\{[+-]?\d+\})", last_line)
            if m_fracs:
                return _normalize_exact_token(m_fracs[-1])
            m_nums = re.findall(r"(?<![A-Za-z0-9_])[+-]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])", last_line)
            if m_nums:
                return _normalize_exact_token(m_nums[-1].replace(",", ""))
        # Check if last line ends directly with a fraction or number
        m_end_frac = re.search(r"([+-]?\d+\s*/\s*[+-]?\d+|[+-]?\\(?:d|t)?frac\{[+-]?\d+\}\{[+-]?\d+\})\s*$", last_line)
        if m_end_frac:
            return _normalize_exact_token(m_end_frac.group(1))
        m_end_num = re.search(r"(?<![A-Za-z0-9_])([+-]?\d[\d,]*(?:\.\d+)?)\s*$", last_line)
        if m_end_num:
            return _normalize_exact_token(m_end_num.group(1).replace(",", ""))
        # Short declarative conclusion line ending in a word (e.g., "Seat 4 is occupied by Elena.")
        words = re.findall(r"[A-Za-z0-9_/\-]+", last_line)
        if words and len(words) <= 12:
            return words[-1]

    # Fallback across full visible text
    fracs = re.findall(r"([+-]?\d+\s*/\s*[+-]?\d+|[+-]?\\(?:d|t)?frac\{[+-]?\d+\}\{[+-]?\d+\})", visible)
    if fracs:
        return _normalize_exact_token(fracs[-1])
    nums = re.findall(r"(?<![A-Za-z0-9_])[+-]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9_])", visible)
    if nums:
        return _normalize_exact_token(nums[-1].replace(",", ""))
    words = re.findall(r"[A-Za-z]+", lines[-1])
    if words:
        return words[-1]
    return None


def _exact_values_match(pred: str | None, accepted: list[str]) -> bool:
    if pred is None:
        return False
    p_norm = _normalize_exact_token(pred)
    if not p_norm:
        return False
    p_frac = _parse_exact_rational(p_norm)
    for gold in accepted:
        g_norm = _normalize_exact_token(str(gold))
        if p_norm.lower() == g_norm.lower():
            return True
        g_frac = _parse_exact_rational(g_norm)
        if p_frac is not None and g_frac is not None and p_frac == g_frac:
            return True
        # Also allow extracting exact matching rational/number from short phrase like "649 (mod 1000)"
        if g_frac is not None:
            m_lead = re.match(r"^([+-]?\d+(?:/\d+|\.\d+)?)\b", p_norm.replace(",", ""))
            if m_lead:
                pf2 = _parse_exact_rational(m_lead.group(1))
                if pf2 is not None and pf2 == g_frac:
                    return True
        else:
            # Word boundary match inside short phrase like "Elena sits in seat 4" or "YES, Frank tells the truth"
            if len(p_norm.split()) <= 8 and re.search(rf"\b{re.escape(g_norm)}\b", p_norm, re.IGNORECASE):
                return True
    return False


def grade_hard_case(item: dict[str, Any], response: str) -> dict[str, Any]:
    atype = item.get("answer_type", "exact")
    visible, truncated = strip_thinking_blocks(response)
    num_opts = len(item.get("options") or []) if atype == "mcq" else 0
    gold = str(item["answer"]).strip()
    accepted = [str(x) for x in (item.get("acceptable_answers") or [gold])]
    if gold not in accepted:
        accepted.insert(0, gold)

    pred_strict = extract_answer_strict(response, answer_type=atype, num_options=num_opts)
    gold_is_num = (atype != "mcq") and (_parse_exact_rational(gold) is not None)
    pred_lenient = extract_answer_lenient(
        response, answer_type=atype, num_options=num_opts, prefer_numeric=gold_is_num
    )

    if atype == "mcq":
        gold_u = gold.upper()
        strict_ok = (pred_strict == gold_u)
        lenient_ok = (pred_lenient == gold_u)
    else:
        strict_ok = _exact_values_match(pred_strict, accepted)
        lenient_ok = _exact_values_match(pred_lenient, accepted)

    if truncated:
        reason = "truncated_in_think"
    elif lenient_ok:
        reason = "ok" if strict_ok else "ok_lenient"
    elif pred_lenient is None:
        reason = "no_answer"
    else:
        reason = "wrong_answer"

    return {
        "passed": lenient_ok,
        "strict_passed": strict_ok,
        "lenient_passed": lenient_ok,
        "pred_strict": pred_strict,
        "pred_lenient": pred_lenient,
        "pred": pred_lenient,
        "gold": gold,
        "truncated_in_think": truncated,
        "category": item.get("subject") or item.get("category") or item["benchmark"],
        "reason": reason,
    }


def is_incomplete_response(item: dict[str, Any], resp: dict[str, Any], grade: dict[str, Any]) -> bool:
    """Detect generations that truncated inside <think> or yielded no extractable answer."""
    if resp.get("error"):
        return True
    if grade.get("truncated_in_think"):
        return True
    content = resp.get("content") or ""
    visible, truncated = strip_thinking_blocks(content)
    if truncated:
        return True
    if not visible.strip():
        return True
    reason = str(grade.get("reason") or "")
    if reason in ("no_answer", "no_letter", "no_number", "empty_response", "truncated_in_think"):
        return True
    if resp.get("finish_reason") == "length" and not grade.get("passed", False):
        if grade.get("pred") is None and grade.get("pred_lenient") is None:
            return True
    return False


def grade_item(item: dict[str, Any], response: str, he_timeout: float = 5.0) -> dict[str, Any]:
    if item.get("suite") in ("hard", "hard-smoke") or "answer_type" in item:
        return grade_hard_case(item, response)
    b = item["benchmark"]
    if b == "humaneval":
        return grade_humaneval(item, response, timeout_s=he_timeout)
    if b == "gsm8k":
        return grade_gsm8k(item, response)
    if b == "mmlu_pro":
        return grade_mmlu_pro(item, response)
    if b == "ifeval":
        return grade_ifeval(item, response)
    raise ValueError(f"Unknown benchmark: {b}")


# ============================================================================
# Generation Backends: (1) OpenAI HTTP Server, (2) BF16 PyTorch Local/Colab
# ============================================================================

def build_openai_payload(
    messages: list[dict[str, str]],
    model: str,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    reasoning_effort: str,
    steering_obj: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if temperature == 0.0:
        payload["top_p"] = 1.0
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    else:
        payload["enable_thinking"] = bool(enable_thinking)
    if steering_obj is not None:
        payload["extra_body"] = {"steering": steering_obj}
    return payload


def fetch_server_health(server_url: str) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/health"
    try:
        return _http_get_json(url, timeout=10.0, retries=2)
    except Exception:
        return {}


def fetch_server_model_id(server_url: str) -> str:
    url = server_url.rstrip("/") + "/v1/models"
    try:
        data = _http_get_json(url, timeout=10.0, retries=2)
        items = data.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except Exception:
        pass
    return "qwen4-35b-a3b"


def call_openai_chat(
    server_url: str,
    payload: dict[str, Any],
    timeout: float = 600.0,
    retries: int = 3,
) -> dict[str, Any]:
    url = server_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            dt = time.perf_counter() - t0
            data = json.loads(raw)
            msg = data["choices"][0]["message"]
            usage = data.get("usage") or {}
            return {
                "content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or "",
                "finish_reason": data["choices"][0].get("finish_reason") or "",
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "latency_s": dt,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code}: {err_body}")
            if e.code in (400, 404, 422):
                break
            time.sleep(min(2.0 * (attempt + 1), 8.0))
        except Exception as e:
            last_err = e
            time.sleep(min(2.0 * (attempt + 1), 8.0))
    return {
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_s": 0.0,
        "error": str(last_err),
    }


def _split_think_text(raw_text: str, start_in_think: bool) -> tuple[str, str]:
    """Match sparkles_server StreamDecoder splitting of <think>...</think>."""
    if not start_in_think:
        # Non-thinking prompt already ended with `<think></think>`
        if "</think>" in raw_text:
            pre, post = raw_text.split("</think>", 1)
            return pre.lstrip(), post.lstrip("\n")
        return "", raw_text
    if "</think>" in raw_text:
        pre, post = raw_text.split("</think>", 1)
        return pre, post.lstrip("\n")
    # Truncated inside think block before </think>
    return raw_text, ""


def detect_model_arch(model_path_or_id: str, arch_arg: str = "auto") -> str:
    """Resolve model architecture ('qwen4' | 'inkling2' | 'm5' | 'glimmer' | 'generic') from explicit flag, config.json/params.json, or name."""
    a = (arch_arg or "auto").strip().lower()
    if a in ("qwen4", "inkling2", "m5", "glimmer"):
        return a
    if model_path_or_id:
        p = Path(model_path_or_id)
        cfg_path = None
        if p.is_dir():
            if (p / "config.json").exists():
                cfg_path = p / "config.json"
            elif (p / "params.json").exists():
                cfg_path = p / "params.json"
        if cfg_path and cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                mtype = str(cfg.get("model_type") or "").lower()
                text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
                tmtype = str(text_cfg.get("model_type") or "").lower()
                archs = " ".join(str(x).lower() for x in (cfg.get("architectures") or []))
                if (
                    "nemotron_shortcut" in mtype
                    or "nemotron_shortcut" in tmtype
                    or "mistral5" in mtype
                    or "mistral_5" in mtype
                    or "mistral5" in tmtype
                    or mtype == "ml5"
                    or tmtype == "ml5"
                    or "nemotronshortcut" in archs
                    or "mistral5" in archs
                    or (
                        (cfg.get("hybrid_override_pattern") or cfg.get("hybrid_layer_pattern"))
                        and any(k in cfg for k in ("gdp_num_heads", "wide_residual_num_streams", "moe_latent_size", "moe"))
                    )
                ):
                    return "m5"
                if "muse_glimmer" in mtype or "muse_glimmer" in tmtype or "museglimmer" in archs:
                    return "glimmer"
                if "inkling" in mtype or "inkling" in archs:
                    return "inkling2"
                if "qwen4" in mtype or "qwen4" in archs:
                    return "qwen4"
            except Exception:
                pass
        low = model_path_or_id.lower()
        if "glimmer" in low or "muse_glimmer" in low or "muse-glimmer" in low:
            return "glimmer"
        if "inkling" in low:
            return "inkling2"
        if (
            "mistral-5" in low
            or "mistral_5" in low
            or "mistral5" in low
            or "nemochonk" in low
            or "nemotron_shortcut" in low
            or "nemotron-shortcut" in low
            or re.search(r"(?:^|[/_\-\s])m5(?:$|[/_\-\s.])", low)
        ):
            return "m5"
        if "qwen4" in low or "q4gb10" in low:
            return "qwen4"
    return "qwen4"


def _apply_chat_template_safe(tok: Any, msgs: list[dict[str, str]], enable_thinking: bool, effort: str, arch: str) -> str:
    """Apply tokenizer chat template across Qwen4, Inkling-2-Mini, and generic HF models."""
    if arch == "inkling2":
        ink_effort = effort if effort not in ("off", "none") else "0.0"
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": ink_effort},
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return tok.apply_chat_template(msgs, **kwargs)
            except TypeError:
                continue
    for kwargs in (
        {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": effort},
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": enable_thinking},
        {"tokenize": False, "add_generation_prompt": True},
    ):
        try:
            return tok.apply_chat_template(msgs, **kwargs)
        except TypeError:
            continue
    return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant: "


def _load_bf16_text_model_and_tokenizer(model_path_or_id: str, device: str = "cuda", arch: str = "auto"):
    """Load BF16 text model & tokenizer (Qwen4 ShardedMmapPLE or generic/Inkling-2 AutoModelForCausalLM)."""
    import numpy as np
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_path_or_id)
    if not model_dir.exists():
        from huggingface_hub import snapshot_download
        log(f"Downloading HF snapshot for {model_path_or_id}...")
        model_dir = Path(snapshot_download(model_path_or_id))

    resolved_arch = detect_model_arch(str(model_dir), arch_arg=arch)

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if resolved_arch != "qwen4":
        avail_before = _get_mem_available_gib()
        if 0.0 <= avail_before < 10.0:
            raise RuntimeError(
                f"Refusing to load BF16 {resolved_arch} model with only {avail_before:.2f} GiB MemAvailable "
                f"(need >= 10.0 GiB)."
            )
        log(f"Loading BF16 {resolved_arch} model via AutoModelForCausalLM from {model_dir}...")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map=device if device == "cuda" else None,
        )
        if device != "cuda":
            model = model.to(device)
        model.eval()
        if device == "cuda":
            torch.cuda.empty_cache()
        return model, tok

    avail_before = _get_mem_available_gib()
    if 0.0 <= avail_before < 75.0:
        raise RuntimeError(
            f"Refusing to load BF16 Qwen4-35B-A3B (~69 GiB) with only {avail_before:.2f} GiB MemAvailable "
            f"(need >= 75.0 GiB; another GPU/UMA workload is active)."
        )

    # Prefer repo's canonical loader if available (only fall back on ImportError, never on OOM/RuntimeError)
    loader_fn = None
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        from collect_hessian import load_text_only_bf16_model
        loader_fn = load_text_only_bf16_model
    except ImportError as e:
        log(f"Using standalone BF16 mmap-PLE loader (collect_hessian unavailable: {e})")

    if loader_fn is not None:
        model = loader_fn(model_dir, device=device)
        if device == "cuda" and hasattr(torch, "_grouped_mm"):
            model.config._experts_implementation = "grouped_mm"
            for m in model.modules():
                if hasattr(m, "config") and hasattr(m.config, "_experts_implementation"):
                    m.config._experts_implementation = "grouped_mm"
            log("Enabled PyTorch grouped_mm MoE experts implementation for BF16 inference.")
        return model, tok

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextRotaryEmbedding

    class _ShardedMmapPLE(nn.Module):
        def __init__(self, mdir: Path, weight_map: dict[str, str], num_shards: int = 128, rows_per_shard: int = 1_250_028):
            super().__init__()
            self.num_shards = num_shards
            self.rows_per_shard = rows_per_shard
            self._meta: list[tuple[Path, int, int]] = []
            for i in range(num_shards):
                k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
                p = mdir / weight_map[k]
                with p.open("rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
                    info = hdr[k]
                    b, _ = info["data_offsets"]
                    self._meta.append((p, 8 + hlen + b, int(info["shape"][0])))
            self._fds: list[int | None] = [None] * num_shards
            self._mmaps: list[mmap.mmap | None] = [None] * num_shards
            self._views: list[Any] = [None] * num_shards
            self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)

        def _get_view(self, sh: int):
            v = self._views[sh]
            if v is None:
                p, off, nrows = self._meta[sh]
                fd = os.open(str(p), os.O_RDONLY)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                v = np.frombuffer(mm, dtype=np.uint16, offset=off, count=nrows * 128).reshape(nrows, 128)
                self._fds[sh], self._mmaps[sh], self._views[sh] = fd, mm, v
            return v

        def forward(self, indices: torch.Tensor) -> torch.Tensor:
            orig_shape = indices.shape
            flat = indices.detach().cpu().numpy().reshape(-1)
            s_ids = flat // self.rows_per_shard
            l_rows = flat % self.rows_per_shard
            out_u16 = np.empty((flat.size, 128), dtype=np.uint16)
            order = np.argsort(s_ids, kind="mergesort")
            ss, sr = s_ids[order], l_rows[order]
            uniq, starts, counts = np.unique(ss, return_index=True, return_counts=True)
            for sh, st, cnt in zip(uniq.tolist(), starts.tolist(), counts.tolist()):
                out_u16[order[st : st + cnt]] = self._get_view(sh)[sr[st : st + cnt]]
            return torch.from_numpy(out_u16).view(torch.bfloat16).view(*orig_shape, 128)

    cfg = Qwen4MoeConfig.from_pretrained(str(model_dir))
    text_cfg = cfg.text_config
    text_cfg.dtype = torch.bfloat16
    with (model_dir / "model.safetensors.index.json").open("r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(text_cfg)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(text_cfg).to(device)
    model.model.layers[1].ple.ple_embedding.ngram_embedding = _ShardedMmapPLE(model_dir, weight_map)

    sd_keys = set(model.state_dict().keys())
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for ck, fname in weight_map.items():
        if ck.startswith("model.visual.") or ck.startswith("mtp.") or ".ngram_embedding.shard_" in ck:
            continue
        mk = ck.replace("model.language_model.", "model.", 1) if ck.startswith("model.language_model.") else ck
        if mk in sd_keys:
            by_shard[fname].append((ck, mk))

    def _assign(root: nn.Module, dotted: str, tensor: torch.Tensor) -> None:
        parts = dotted.split(".")
        mod = root
        for p in parts[:-1]:
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._parameters:
            mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        else:
            mod._buffers[leaf] = tensor

    for i, fname in enumerate(sorted(by_shard.keys()), start=1):
        avail = _get_mem_available_gib()
        if 0.0 <= avail < 12.0:
            raise RuntimeError(f"Aborting before OOM: MemAvailable dropped to {avail:.2f} GiB at shard {fname}")
        with safe_open(str(model_dir / fname), framework="pt", device=device) as f:
            for ck, mk in by_shard[fname]:
                _assign(model, mk, f.get_tensor(ck))
        if i % 8 == 0 or i == len(by_shard):
            gc.collect()
            log(f"  loaded BF16 shard {i}/{len(by_shard)}")

    model.eval()
    torch.cuda.empty_cache()
    return model, tok


def run_hf_bf16_generation(
    items: list[dict[str, Any]],
    model_path_or_id: str,
    max_tokens: int,
    enable_thinking: bool,
    reasoning_effort: str,
    batch_size: int,
    existing_by_id: dict[str, dict[str, Any]],
    jsonl_fh,
    he_timeout: float,
    arch: str = "auto",
    retry_incomplete: bool = False,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    import torch

    pending = [it for it in items if it["id"] not in existing_by_id]
    results_map: dict[str, dict[str, Any]] = dict(existing_by_id)
    if not pending:
        return [results_map[it["id"]] for it in items]

    resolved_arch = detect_model_arch(model_path_or_id, arch_arg=arch)
    model, tok = _load_bf16_text_model_and_tokenizer(model_path_or_id, device="cuda", arch=resolved_arch)
    effort = reasoning_effort or ("high" if enable_thinking else "off")
    start_in_think = (effort != "off")

    eos_ids: list[int] = []
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            eos_ids.extend(int(x) for x in tok.eos_token_id)
        else:
            eos_ids.append(int(tok.eos_token_id))
    if resolved_arch == "qwen4":
        for eid in (248046, 248044):
            if eid not in eos_ids:
                eos_ids.append(eid)
    elif resolved_arch == "inkling2":
        if 200006 not in eos_ids:
            eos_ids.append(200006)
    elif resolved_arch == "m5":
        if 2 not in eos_ids:
            eos_ids.append(2)
    elif resolved_arch == "glimmer":
        for eid in (200001, 200008):
            if eid not in eos_ids:
                eos_ids.append(eid)

    # Render prompts & group by benchmark + prompt length to minimize padding/tail waste
    bench_order = {b: i for i, b in enumerate(list(ALL_BENCHMARKS) + list(HARD_DOMAINS))}
    rendered: list[tuple[int, int, dict[str, Any], str]] = []
    for it in pending:
        msgs = build_messages(it)
        prompt_text = _apply_chat_template_safe(tok, msgs, enable_thinking, effort, resolved_arch)
        tok_len = len(tok.encode(prompt_text, add_special_tokens=False))
        rendered.append((bench_order.get(it["benchmark"], 99), tok_len, it, prompt_text))
    rendered.sort(key=lambda x: (x[0], x[1]))

    done_count = len(existing_by_id)
    total_count = len(items)
    t_start = time.perf_counter()

    def _run_batch(batch_items: list[tuple[int, int, dict[str, Any], str]], cur_max_tokens: int) -> list[dict[str, Any]]:
        prompt_texts = [x[3] for x in batch_items]
        enc = tok(prompt_texts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"].to("cuda")
        attn_mask = enc["attention_mask"].to("cuda")
        in_len = input_ids.shape[1]

        tb0 = time.perf_counter()
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=cur_max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            eos_token_id=eos_ids if eos_ids else None,
            pad_token_id=tok.pad_token_id,
        )
        torch.cuda.synchronize()
        tb = time.perf_counter() - tb0
        gen_cpu = gen_ids[:, in_len:].detach().cpu().tolist()
        del enc, input_ids, attn_mask, gen_ids
        torch.cuda.empty_cache()

        batch_recs: list[dict[str, Any]] = []
        for j, (_bi, orig_plen, it, _pt) in enumerate(batch_items):
            out_toks = gen_cpu[j]
            trimmed: list[int] = []
            hit_eos = False
            for tid in out_toks:
                if tid in eos_ids or tid == tok.pad_token_id:
                    hit_eos = True
                    break
                trimmed.append(tid)
            raw_text = tok.decode(trimmed, skip_special_tokens=False)
            reasoning_text, content_text = _split_think_text(raw_text, start_in_think)
            content_clean = re.sub(r"<\|[^|]+\|>", "", content_text)
            grade = grade_item(it, content_clean if content_clean.strip() else raw_text, he_timeout=he_timeout)
            batch_recs.append({
                "id": it["id"],
                "benchmark": it["benchmark"],
                "category": it.get("category"),
                "passed": bool(grade["passed"]),
                "grade": grade,
                "content": content_clean,
                "reasoning_content": reasoning_text,
                "finish_reason": "stop" if hit_eos else "length",
                "prompt_tokens": int(orig_plen),
                "completion_tokens": len(trimmed),
                "latency_s": round(tb / len(batch_items), 4),
                "retries": 0,
                "error": None,
            })
        return batch_recs

    with torch.inference_mode():
        for b0 in range(0, len(rendered), batch_size):
            batch = rendered[b0 : b0 + batch_size]
            tb0 = time.perf_counter()
            recs = _run_batch(batch, max_tokens)
            for item_tuple, rec in zip(batch, recs):
                it = item_tuple[2]
                if retry_incomplete and max_retries > 0:
                    for attempt in range(1, max_retries + 1):
                        if not is_incomplete_response(it, rec, rec["grade"]):
                            break
                        retry_max_toks = min(max_tokens * (2 ** attempt), 8192)
                        retry_rec = _run_batch([item_tuple], retry_max_toks)[0]
                        retry_rec["retries"] = attempt
                        rec = retry_rec
                results_map[it["id"]] = rec
                if jsonl_fh is not None:
                    jsonl_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if jsonl_fh is not None:
                jsonl_fh.flush()

            tb = time.perf_counter() - tb0
            done_count += len(batch)
            elapsed = time.perf_counter() - t_start
            comp_sum = sum(results_map[x[2]["id"]]["completion_tokens"] for x in batch)
            avail_gib = _get_mem_available_gib()
            b_name = batch[0][2]["benchmark"]
            log(
                f"  [BF16:{resolved_arch}:{b_name}] {done_count}/{total_count} done "
                f"(batch={len(batch)}, {comp_sum} tok in {tb:.1f}s = {comp_sum / max(tb, 1e-6):.1f} tok/s, "
                f"avail={avail_gib:.1f} GiB, elapsed={elapsed:.0f}s)"
            )
            if 0.0 <= avail_gib < 10.0:
                raise RuntimeError(f"Low MemAvailable ({avail_gib:.2f} GiB < 10.0 GiB); stopping cleanly to avoid OOM.")

    return [results_map[it["id"]] for it in items]


# ============================================================================
# Aggregation, Statistics & Exact McNemar Comparison
# ============================================================================

def mcnemar_exact_pvalue(n10: int, n01: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs (n10, n01)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Exact sum_{i=0..k} C(n, i) * 0.5^n using log-space / exact comb to avoid overflow
    denom = 2 ** n
    tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
    return min(1.0, 2.0 * tail)


def aggregate_benchmark_results(
    benchmark: str,
    records: list[dict[str, Any]],
    wall_s: float,
) -> dict[str, Any]:
    n = len(records)
    n_pass = sum(1 for r in records if r["passed"])
    n_err = sum(1 for r in records if r.get("error"))
    comp_toks = sum(int(r.get("completion_tokens") or 0) for r in records)
    prompt_toks = sum(int(r.get("prompt_tokens") or 0) for r in records)
    latencies = [float(r.get("latency_s") or 0.0) for r in records if not r.get("error")]
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))] if lat_sorted else 0.0

    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "total": n,
        "passed": n_pass,
        "accuracy": round(n_pass / n, 6) if n else 0.0,
        "accuracy_pct": round(100.0 * n_pass / n, 2) if n else 0.0,
        "errors": n_err,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "mean_completion_tokens": round(comp_toks / n, 2) if n else 0.0,
        "wall_s": round(wall_s, 3),
        "throughput_tok_s": round(comp_toks / wall_s, 2) if wall_s > 0 else 0.0,
        "latency_p50_s": round(p50, 3),
        "latency_p95_s": round(p95, 3),
        "per_question": {r["id"]: (1 if r["passed"] else 0) for r in records},
    }

    if benchmark == "humaneval":
        reasons = Counter(r["grade"].get("reason", "unknown") for r in records)
        summary["failure_reasons"] = dict(sorted(reasons.items()))
    elif benchmark == "gsm8k":
        reasons = Counter(r["grade"].get("reason", "unknown") for r in records)
        summary["failure_reasons"] = dict(sorted(reasons.items()))
    elif benchmark == "mmlu_pro":
        by_sub: dict[str, list[int]] = defaultdict(list)
        for r in records:
            cat = r.get("category") or r["grade"].get("category") or "unknown"
            by_sub[cat].append(1 if r["passed"] else 0)
        summary["per_subject"] = {
            cat: {
                "passed": sum(vals),
                "total": len(vals),
                "accuracy_pct": round(100.0 * sum(vals) / len(vals), 2) if vals else 0.0,
            }
            for cat, vals in sorted(by_sub.items())
        }
    elif benchmark == "ifeval":
        p_strict = sum(1 for r in records if r["grade"].get("prompt_strict"))
        p_loose = sum(1 for r in records if r["grade"].get("prompt_loose"))
        i_strict_all = [int(x) for r in records for x in r["grade"].get("inst_strict", [])]
        i_loose_all = [int(x) for r in records for x in r["grade"].get("inst_loose", [])]
        summary["prompt_strict_pct"] = round(100.0 * p_strict / n, 2) if n else 0.0
        summary["prompt_loose_pct"] = round(100.0 * p_loose / n, 2) if n else 0.0
        summary["inst_strict_passed"] = sum(i_strict_all)
        summary["inst_strict_total"] = len(i_strict_all)
        summary["inst_strict_pct"] = round(100.0 * sum(i_strict_all) / len(i_strict_all), 2) if i_strict_all else 0.0
        summary["inst_loose_pct"] = round(100.0 * sum(i_loose_all) / len(i_loose_all), 2) if i_loose_all else 0.0

    if any("strict_passed" in (r.get("grade") or {}) for r in records):
        n_strict = sum(1 for r in records if (r.get("grade") or {}).get("strict_passed"))
        n_lenient = sum(1 for r in records if (r.get("grade") or {}).get("lenient_passed"))
        n_trunc = sum(1 for r in records if (r.get("grade") or {}).get("truncated_in_think"))
        n_retried = sum(1 for r in records if int(r.get("retries") or 0) > 0)
        summary["strict_passed"] = n_strict
        summary["strict_pct"] = round(100.0 * n_strict / n, 2) if n else 0.0
        summary["lenient_passed"] = n_lenient
        summary["lenient_pct"] = round(100.0 * n_lenient / n, 2) if n else 0.0
        summary["truncated_in_think"] = n_trunc
        summary["retried"] = n_retried

    return summary


def compare_summaries(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_bs = ref.get("benchmarks") or {}
    cand_bs = cand.get("benchmarks") or {}
    shared = [b for b in ALL_BENCHMARKS if b in ref_bs and b in cand_bs]
    for b in sorted(set(ref_bs.keys()) & set(cand_bs.keys())):
        if b not in shared:
            shared.append(b)

    per_bench: dict[str, Any] = {}
    pool_11 = pool_10 = pool_01 = pool_00 = 0

    for b in shared:
        rb = ref_bs[b]
        cb = cand_bs[b]
        rmap = rb.get("per_question") or {}
        cmap = cb.get("per_question") or {}
        common_ids = sorted(set(rmap.keys()) & set(cmap.keys()))
        n11 = n10 = n01 = n00 = 0
        ref_only_ids: list[str] = []
        cand_only_ids: list[str] = []
        for qid in common_ids:
            rv = int(rmap[qid])
            cv = int(cmap[qid])
            if rv == 1 and cv == 1:
                n11 += 1
            elif rv == 1 and cv == 0:
                n10 += 1
                ref_only_ids.append(qid)
            elif rv == 0 and cv == 1:
                n01 += 1
                cand_only_ids.append(qid)
            else:
                n00 += 1
        n = len(common_ids)
        ref_acc = (100.0 * (n11 + n10) / n) if n else 0.0
        cand_acc = (100.0 * (n11 + n01) / n) if n else 0.0
        delta_pp = cand_acc - ref_acc
        retention = (100.0 * cand_acc / ref_acc) if ref_acc > 0 else 100.0
        pval = mcnemar_exact_pvalue(n10, n01)

        pool_11 += n11
        pool_10 += n10
        pool_01 += n01
        pool_00 += n00

        entry: dict[str, Any] = {
            "n": n,
            "ref_passed": n11 + n10,
            "cand_passed": n11 + n01,
            "ref_pct": round(ref_acc, 2),
            "cand_pct": round(cand_acc, 2),
            "delta_pp": round(delta_pp, 2),
            "retention_pct": round(retention, 2),
            "both_pass": n11,
            "ref_only": n10,
            "cand_only": n01,
            "both_fail": n00,
            "mcnemar_p": round(pval, 6),
            "ref_tok_s": rb.get("throughput_tok_s"),
            "cand_tok_s": cb.get("throughput_tok_s"),
            "ref_only_ids": ref_only_ids[:25],
            "cand_only_ids": cand_only_ids[:25],
        }
        if b == "mmlu_pro" and "per_subject" in rb and "per_subject" in cb:
            sub_cmp = {}
            for sub in sorted(set(rb["per_subject"].keys()) & set(cb["per_subject"].keys())):
                rp = rb["per_subject"][sub]["accuracy_pct"]
                cp = cb["per_subject"][sub]["accuracy_pct"]
                sub_cmp[sub] = {
                    "ref_pct": rp,
                    "cand_pct": cp,
                    "delta_pp": round(cp - rp, 2),
                }
            entry["per_subject"] = sub_cmp
        per_bench[b] = entry

    pool_n = pool_11 + pool_10 + pool_01 + pool_00
    pool_ref = (100.0 * (pool_11 + pool_10) / pool_n) if pool_n else 0.0
    pool_cand = (100.0 * (pool_11 + pool_01) / pool_n) if pool_n else 0.0
    pooled = {
        "n": pool_n,
        "ref_passed": pool_11 + pool_10,
        "cand_passed": pool_11 + pool_01,
        "ref_pct": round(pool_ref, 2),
        "cand_pct": round(pool_cand, 2),
        "delta_pp": round(pool_cand - pool_ref, 2),
        "retention_pct": round(100.0 * pool_cand / pool_ref, 2) if pool_ref > 0 else 100.0,
        "both_pass": pool_11,
        "ref_only": pool_10,
        "cand_only": pool_01,
        "both_fail": pool_00,
        "mcnemar_p": round(mcnemar_exact_pvalue(pool_10, pool_01), 6),
    }

    return {
        "ref_label": ref.get("label") or ref.get("model") or "reference",
        "cand_label": cand.get("label") or cand.get("model") or "candidate",
        "ref_spec_accept": (ref.get("server_spec_delta") or {}).get("mean_accept_per_step"),
        "cand_spec_accept": (cand.get("server_spec_delta") or {}).get("mean_accept_per_step"),
        "benchmarks": per_bench,
        "pooled": pooled,
    }


def format_comparison_markdown(cmp_doc: dict[str, Any]) -> str:
    lines = [
        f"### Comparison: {cmp_doc['cand_label']} vs {cmp_doc['ref_label']}",
        "",
        "| Benchmark | N | Ref (%) | Cand (%) | Delta (pp) | Retention | Both Pass | Ref Only | Cand Only | Both Fail | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b, d in cmp_doc["benchmarks"].items():
        lines.append(
            f"| {b} | {d['n']} | {d['ref_pct']:.2f}% | {d['cand_pct']:.2f}% | "
            f"{d['delta_pp']:+.2f} | {d['retention_pct']:.2f}% | "
            f"{d['both_pass']} | {d['ref_only']} | {d['cand_only']} | {d['both_fail']} | {d['mcnemar_p']:.4f} |"
        )
    p = cmp_doc["pooled"]
    lines.append(
        f"| **Pooled** | **{p['n']}** | **{p['ref_pct']:.2f}%** | **{p['cand_pct']:.2f}%** | "
        f"**{p['delta_pp']:+.2f}** | **{p['retention_pct']:.2f}%** | "
        f"**{p['both_pass']}** | **{p['ref_only']}** | **{p['cand_only']}** | **{p['both_fail']}** | **{p['mcnemar_p']:.4f}** |"
    )
    if cmp_doc.get("ref_spec_accept") is not None or cmp_doc.get("cand_spec_accept") is not None:
        lines.append("")
        lines.append(
            f"Speculative DFlash2 mean acceptance: ref={cmp_doc.get('ref_spec_accept')}, "
            f"cand={cmp_doc.get('cand_spec_accept')}"
        )
    return "\n".join(lines)


# ============================================================================
# Main Runner
# ============================================================================

def _git_short_rev() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _compute_spec_delta(h_before: dict[str, Any], h_after: dict[str, Any]) -> dict[str, Any]:
    if not h_before or not h_after:
        return {}
    steps = int(h_after.get("spec_dflash2_steps", 0)) - int(h_before.get("spec_dflash2_steps", 0))
    drafted = int(h_after.get("spec_drafted_tokens", 0)) - int(h_before.get("spec_drafted_tokens", 0))
    accepted = int(h_after.get("spec_accepted_tokens", 0)) - int(h_before.get("spec_accepted_tokens", 0))
    return {
        "spec_dflash2_steps": steps,
        "spec_drafted_tokens": drafted,
        "spec_accepted_tokens": accepted,
        "mean_accept_per_step": round(accepted / steps, 4) if steps > 0 else None,
        "accept_rate": round(accepted / drafted, 4) if drafted > 0 else None,
        "lazy_graph_captures_after": h_after.get("lazy_graph_captures"),
    }


def eval_single_item_with_retry(
    item: dict[str, Any],
    call_fn,
    max_tokens: int,
    temperature: float,
    retry_incomplete: bool,
    max_retries: int,
    he_timeout: float,
) -> dict[str, Any]:
    """Evaluate one item with optional ds4-style --retry-incomplete recovery."""
    attempts = 1 + (max(0, int(max_retries)) if retry_incomplete else 0)
    last_resp: dict[str, Any] = {}
    last_grade: dict[str, Any] = {"passed": False, "reason": "no_attempt"}
    retries_used = 0
    for attempt in range(attempts):
        cur_max = min(max_tokens * (2 ** attempt), 8192)
        cur_temp = temperature if attempt == 0 else (temperature if temperature > 0.0 else 0.2)
        resp = call_fn(cur_max, cur_temp, attempt)
        if resp.get("error"):
            grade = {"passed": False, "reason": "http_error", "error": resp["error"]}
        else:
            raw_content = resp.get("content") or ""
            # If server split reasoning_content and left content empty while truncating, preserve signal
            if not raw_content.strip() and resp.get("reasoning_content"):
                raw_content = "<think>" + str(resp["reasoning_content"])
            grade = grade_item(item, raw_content, he_timeout=he_timeout)
        last_resp = resp
        last_grade = grade
        retries_used = attempt
        if not retry_incomplete or not is_incomplete_response(item, resp, grade):
            break

    return {
        "id": item["id"],
        "benchmark": item["benchmark"],
        "category": item.get("category"),
        "passed": bool(last_grade["passed"]),
        "grade": last_grade,
        "content": last_resp.get("content") or "",
        "reasoning_content": last_resp.get("reasoning_content") or "",
        "finish_reason": last_resp.get("finish_reason") or "",
        "prompt_tokens": int(last_resp.get("prompt_tokens") or 0),
        "completion_tokens": int(last_resp.get("completion_tokens") or 0),
        "latency_s": round(float(last_resp.get("latency_s") or 0.0), 4),
        "retries": retries_used,
        "error": last_resp.get("error"),
    }


def run_evaluation(args: argparse.Namespace) -> int:
    suite = (getattr(args, "suite", "default") or "default").strip().lower()
    if suite not in SUPPORTED_SUITES:
        raise ValueError(f"Unknown --suite '{suite}'. Valid: {SUPPORTED_SUITES}")
    is_hard_suite = suite in ("hard", "hard-smoke")

    datasets_dir = Path(args.datasets_dir)
    hard_meta: dict[str, Any] | None = None
    hard_items_by_domain: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {"datasets": {}}

    if is_hard_suite:
        default_bench_str = ",".join(ALL_BENCHMARKS)
        if args.benchmarks and args.benchmarks.strip() != default_bench_str:
            benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        else:
            benchmarks = list(HARD_DOMAINS)
        for b in benchmarks:
            if b not in HARD_DOMAINS:
                raise ValueError(f"Unknown hard-suite domain '{b}'. Valid: {HARD_DOMAINS}")
        hard_cases_path = Path(getattr(args, "hard_cases_file", str(DEFAULT_HARD_CASES_PATH)))
        hard_meta, hard_items_by_domain = load_hard_suite_items(
            cases_path=hard_cases_path,
            smoke_only=(suite == "hard-smoke"),
            domains=benchmarks,
            limit=args.limit,
        )
        manifest["datasets"] = {
            b: {
                "file": hard_meta["file"],
                "count": len(hard_items_by_domain[b]),
                "sha256": hard_meta["sha256"],
                "source": f"local:{hard_meta['name']}:{suite}",
            }
            for b in benchmarks
        }
    else:
        manifest = prepare_datasets(datasets_dir, seed=args.seed)
        benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        for b in benchmarks:
            if b not in ALL_BENCHMARKS:
                raise ValueError(f"Unknown benchmark '{b}'. Valid: {ALL_BENCHMARKS}")

    steering_obj: dict[str, Any] | None = None
    if args.steering_json:
        steering_obj = json.loads(args.steering_json)
        if not isinstance(steering_obj, dict):
            raise ValueError("--steering-json must decode to a JSON object")

    enable_thinking = args.enable_thinking.lower() in ("1", "true", "yes", "on")
    reasoning_effort = (args.reasoning_effort or "").strip().lower()
    if reasoning_effort and reasoning_effort not in ("off", "low", "medium", "high"):
        raise ValueError(f"Invalid --reasoning-effort: {reasoning_effort}")
    if not reasoning_effort:
        reasoning_effort = "high" if enable_thinking else "off"

    # Optional resume from existing JSONL
    existing_by_id: dict[str, dict[str, Any]] = {}
    out_jsonl = Path(args.out_jsonl) if args.out_jsonl else None
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if args.resume and out_jsonl.exists():
            for rec in _read_jsonl(out_jsonl):
                if rec.get("id") and not rec.get("error"):
                    existing_by_id[str(rec["id"])] = rec
            log(f"Resumed {len(existing_by_id)} completed items from {out_jsonl}")

    jsonl_mode = "a" if (args.resume and out_jsonl and out_jsonl.exists()) else "w"
    jsonl_fh = out_jsonl.open(jsonl_mode, encoding="utf-8") if out_jsonl else None

    health_before: dict[str, Any] = {}
    health_after: dict[str, Any] = {}
    backend_name = "hf_bf16" if args.hf_bf16_model else "openai_http"
    model_name = args.model or (
        Path(args.hf_bf16_model).name if args.hf_bf16_model else fetch_server_model_id(args.server_url)
    )
    resolved_arch = detect_model_arch(args.hf_bf16_model or model_name, arch_arg=getattr(args, "arch", "auto"))

    if backend_name == "openai_http":
        health_before = fetch_server_health(args.server_url)
        if health_before:
            if getattr(args, "arch", "auto") == "auto":
                if health_before.get("model_arch") in ("qwen4", "inkling2", "m5", "glimmer"):
                    resolved_arch = str(health_before["model_arch"])
                elif health_before.get("model"):
                    resolved_arch = detect_model_arch(str(health_before.get("model")), arch_arg="auto")
            log(
                f"Server /health: model={health_before.get('model')} arch={resolved_arch} kv_nvfp4={health_before.get('kv_nvfp4')} "
                f"gdn_state_bf16={health_before.get('gdn_state_bf16')} dflash2={health_before.get('dflash2')} "
                f"dflash2_tree={health_before.get('dflash2_tree')} lazy_graph_captures={health_before.get('lazy_graph_captures')} "
                f"steering_vectors={health_before.get('steering_vectors')}"
            )

    bench_summaries: dict[str, Any] = {}
    t_total_0 = time.perf_counter()

    strat_counts: dict[str, int] = {}
    if getattr(args, "stratified_counts", ""):
        for tok_spec in args.stratified_counts.split(","):
            tok_spec = tok_spec.strip()
            if not tok_spec:
                continue
            bk, cnt_s = tok_spec.split(":", 1)
            strat_counts[bk.strip()] = int(cnt_s.strip())

    def _get_items_for_bench(b: str) -> list[dict[str, Any]]:
        if is_hard_suite:
            return list(hard_items_by_domain[b])
        cap = strat_counts.get(b, args.limit)
        return load_benchmark_items(
            datasets_dir, b, limit=cap, stratified=(b in strat_counts), seed=args.seed
        )

    rex_ctx = None
    board = None
    if getattr(args, "rex", False) or getattr(args, "board_dir", ""):
        from tools.rex_board import RexBoardContext

        bdir = Path(args.board_dir) if getattr(args, "board_dir", "") else (
            (Path(args.out_summary).parent if args.out_summary else Path(tempfile.gettempdir()) / "sparkles_eval_board")
            / "rex_board"
        )
        run_label = args.label or model_name
        rex_ctx = RexBoardContext(
            name=f"eval-{backend_name}",
            preset="eval",
            board_dir=bdir,
            enabled=bool(getattr(args, "rex", False)),
            session=getattr(args, "rex_session", "sparkles"),
            title=f"Sparkles Eval: {run_label}",
            query_gpu=True,
        )
        board = rex_ctx.__enter__()
        board.emit_header(
            title=f"Sparkles Eval: {run_label}",
            state="RUNNING",
            done=0,
            total=len(benchmarks),
            kpis={"backend": backend_name, "arch": resolved_arch, "suite": suite, "effort": reasoning_effort},
        )
        for b in benchmarks:
            board.emit_row(b, b, done=0, total=1, badge="PENDING")

    eval_ok = False
    retry_incomplete = bool(getattr(args, "retry_incomplete", False))
    max_retries = int(getattr(args, "max_retries", 2))
    try:
        if backend_name == "hf_bf16":
            # Load model once across all requested benchmarks
            all_items: list[dict[str, Any]] = []
            by_bench_items: dict[str, list[dict[str, Any]]] = {}
            for b in benchmarks:
                b_items = _get_items_for_bench(b)
                by_bench_items[b] = b_items
                all_items.extend(b_items)
                if board is not None:
                    board.emit_row(b, b, done=0, total=len(b_items), badge="PENDING")
            if board is not None:
                board.emit_header(done=len(existing_by_id), total=len(all_items), state="RUNNING")
                board.emit_stream(f"Loading BF16 model {args.hf_bf16_model} ({resolved_arch}) for {len(all_items)} items...", kind="log", state="RUNNING")
            log(f"Running BF16 PyTorch eval ({resolved_arch}, suite={suite}) on {len(all_items)} items across {benchmarks} (batch_size={args.batch_size}, effort={reasoning_effort})...")
            t0 = time.perf_counter()
            all_recs = run_hf_bf16_generation(
                items=all_items,
                model_path_or_id=args.hf_bf16_model,
                max_tokens=args.max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                batch_size=args.batch_size,
                existing_by_id=existing_by_id,
                jsonl_fh=jsonl_fh,
                he_timeout=args.humaneval_timeout,
                arch=resolved_arch,
                retry_incomplete=retry_incomplete,
                max_retries=max_retries,
            )
            wall_all = time.perf_counter() - t0
            recs_by_id = {r["id"]: r for r in all_recs}
            for b in benchmarks:
                b_recs = [recs_by_id[it["id"]] for it in by_bench_items[b]]
                b_wall = sum(float(r.get("latency_s") or 0.0) for r in b_recs)
                bench_summaries[b] = aggregate_benchmark_results(b, b_recs, b_wall if b_wall > 0 else wall_all)
                log(f"  [{b}] {bench_summaries[b]['passed']}/{bench_summaries[b]['total']} = {bench_summaries[b]['accuracy_pct']:.2f}%")
                if board is not None:
                    bs = bench_summaries[b]
                    board.emit_row(b, b, done=bs["total"], total=bs["total"], badge="DONE", metrics={"acc": f"{bs['accuracy_pct']:.2f}%", "pass": f"{bs['passed']}/{bs['total']}"})
        else:
            grand_total = 0
            per_bench_items: dict[str, list[dict[str, Any]]] = {}
            for b in benchmarks:
                b_items = _get_items_for_bench(b)
                per_bench_items[b] = b_items
                grand_total += len(b_items)
                if board is not None:
                    pre_done = sum(1 for it in b_items if it["id"] in existing_by_id)
                    board.emit_row(b, b, done=pre_done, total=len(b_items), badge="PENDING")
            grand_done = sum(
                1 for b in benchmarks for it in per_bench_items[b] if it["id"] in existing_by_id
            )
            if board is not None:
                board.emit_header(done=grand_done, total=grand_total, state="RUNNING")

            for b in benchmarks:
                items = per_bench_items[b]
                pending = [it for it in items if it["id"] not in existing_by_id]
                log(
                    f"Running [{b}] (suite={suite}, {len(items)} items, {len(pending)} pending, "
                    f"concurrency={args.concurrency}, effort={reasoning_effort}, max_tokens={args.max_tokens}, "
                    f"retry_incomplete={retry_incomplete})..."
                )
                if board is not None:
                    board.emit_stream(f"[{b}] Starting {len(pending)}/{len(items)} items (c={args.concurrency})", kind="log", state="RUNNING")
                t0 = time.perf_counter()
                results_map: dict[str, dict[str, Any]] = {
                    it["id"]: existing_by_id[it["id"]] for it in items if it["id"] in existing_by_id
                }

                def _eval_one(it: dict[str, Any]) -> dict[str, Any]:
                    msgs = build_messages(it)

                    def _call(cur_max: int, cur_temp: float, _attempt: int) -> dict[str, Any]:
                        payload = build_openai_payload(
                            messages=msgs,
                            model=model_name,
                            max_tokens=cur_max,
                            temperature=cur_temp,
                            enable_thinking=enable_thinking,
                            reasoning_effort=reasoning_effort,
                            steering_obj=steering_obj,
                        )
                        return call_openai_chat(args.server_url, payload, timeout=args.request_timeout)

                    return eval_single_item_with_retry(
                        item=it,
                        call_fn=_call,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        retry_incomplete=retry_incomplete,
                        max_retries=max_retries,
                        he_timeout=args.humaneval_timeout,
                    )

                done = len(results_map)
                comp_toks_b = sum(int(r.get("completion_tokens") or 0) for r in results_map.values())
                with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                    futs = [pool.submit(_eval_one, it) for it in pending]
                    for fut in as_completed(futs):
                        rec = fut.result()
                        results_map[rec["id"]] = rec
                        comp_toks_b += int(rec.get("completion_tokens") or 0)
                        if jsonl_fh is not None:
                            jsonl_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            jsonl_fh.flush()
                        done += 1
                        grand_done += 1
                        if board is not None and (done % 4 == 0 or done == len(items)):
                            cur_pass = sum(1 for r in results_map.values() if r["passed"])
                            el = max(1e-3, time.perf_counter() - t0)
                            tps = comp_toks_b / el
                            eta = (time.perf_counter() - t_total_0) * max(0, grand_total - grand_done) / max(1, grand_done)
                            board.emit_row(
                                b,
                                b,
                                done=done,
                                total=len(items),
                                badge="RUN",
                                metrics={"acc": f"{100.0 * cur_pass / done:.1f}%", "pass": f"{cur_pass}/{done}", "tok/s": f"{tps:.0f}"},
                            )
                            board.emit_header(done=grand_done, total=grand_total, eta_s=eta, spark=tps, kpis={"active": b, "tok/s": f"{tps:.0f}"})
                            tag = "PASS" if rec["passed"] else f"FAIL({rec['grade'].get('reason', 'err')})"
                            snippet = (rec.get("content") or "").replace("\n", " ")[:120]
                            board.emit_stream(f"[{rec['id']}] {tag} ({rec['completion_tokens']}t): {snippet}", kind="log", state="RUNNING")
                        if done % 40 == 0 or done == len(items):
                            cur_pass = sum(1 for r in results_map.values() if r["passed"])
                            log(f"  [{b}] {done}/{len(items)} done ({cur_pass}/{done} = {100.0 * cur_pass / done:.1f}%)")

                wall = time.perf_counter() - t0
                ordered_recs = [results_map[it["id"]] for it in items]
                bs = aggregate_benchmark_results(b, ordered_recs, wall)
                bench_summaries[b] = bs
                extra = ""
                if b == "ifeval":
                    extra = (
                        f" (prompt_strict={bs['prompt_strict_pct']:.2f}%, prompt_loose={bs['prompt_loose_pct']:.2f}%, "
                        f"inst_strict={bs['inst_strict_pct']:.2f}%, inst_loose={bs['inst_loose_pct']:.2f}%)"
                    )
                log(
                    f"  [{b}] DONE: {bs['passed']}/{bs['total']} = {bs['accuracy_pct']:.2f}%{extra} | "
                    f"{bs['completion_tokens']} tok in {wall:.1f}s ({bs['throughput_tok_s']:.1f} agg tok/s) | errs={bs['errors']}"
                )
                if board is not None:
                    board.emit_row(
                        b,
                        b,
                        done=bs["total"],
                        total=bs["total"],
                        badge="PASS" if bs["errors"] == 0 else "WARN",
                        metrics={"acc": f"{bs['accuracy_pct']:.2f}%", "pass": f"{bs['passed']}/{bs['total']}", "tok/s": f"{bs['throughput_tok_s']:.0f}"},
                    )
        eval_ok = True
    finally:
        if jsonl_fh is not None:
            jsonl_fh.close()
        if rex_ctx is not None:
            if board is not None and eval_ok:
                tot_p = sum(bs["passed"] for bs in bench_summaries.values())
                tot_n = sum(bs["total"] for bs in bench_summaries.values())
                pct = (100.0 * tot_p / tot_n) if tot_n else 0.0
                board.emit_header(state="DONE", done=tot_n, total=tot_n, kpis={"pooled": f"{pct:.2f}%", "pass": f"{tot_p}/{tot_n}"})
            rex_ctx.__exit__(None if eval_ok else RuntimeError, None, None)

    total_wall = time.perf_counter() - t_total_0
    if backend_name == "openai_http":
        health_after = fetch_server_health(args.server_url)

    total_q = sum(bs["total"] for bs in bench_summaries.values())
    total_pass = sum(bs["passed"] for bs in bench_summaries.values())
    total_comp = sum(bs["completion_tokens"] for bs in bench_summaries.values())

    summary_doc = {
        "schema_version": 1,
        "label": args.label or model_name,
        "arch": resolved_arch,
        "suite": suite,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_short_rev(),
        "backend": backend_name,
        "model": model_name,
        "config": {
            "enable_thinking": reasoning_effort != "off",
            "reasoning_effort": reasoning_effort,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "concurrency": args.concurrency if backend_name == "openai_http" else args.batch_size,
            "retry_incomplete": retry_incomplete,
            "max_retries": max_retries if retry_incomplete else 0,
            "steering": steering_obj,
            "seed": args.seed,
        },
        "dataset_manifest": {
            b: manifest["datasets"][b] for b in benchmarks if b in manifest.get("datasets", {})
        },
        "server_health_before": health_before if health_before else None,
        "server_health_after": health_after if health_after else None,
        "server_spec_delta": _compute_spec_delta(health_before, health_after) or None,
        "overall": {
            "total": total_q,
            "passed": total_pass,
            "pooled_accuracy_pct": round(100.0 * total_pass / total_q, 2) if total_q else 0.0,
            "macro_accuracy_pct": round(
                statistics.mean(bs["accuracy_pct"] for bs in bench_summaries.values()), 2
            ) if bench_summaries else 0.0,
            "total_completion_tokens": total_comp,
            "total_wall_s": round(total_wall, 2),
            "aggregate_tok_s": round(total_comp / total_wall, 2) if total_wall > 0 else 0.0,
        },
        "benchmarks": bench_summaries,
    }

    if args.out_summary:
        out_p = Path(args.out_summary)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote summary JSON to {out_p}")

    print("\n=== Evaluation Summary ===")
    for b, bs in bench_summaries.items():
        print(f"  {b:10s}: {bs['passed']:3d}/{bs['total']:3d} ({bs['accuracy_pct']:6.2f}%) | {bs['throughput_tok_s']:6.1f} tok/s | {bs['wall_s']:6.1f}s")
    ov = summary_doc["overall"]
    print(f"  {'POOLED':10s}: {ov['passed']:3d}/{ov['total']:3d} ({ov['pooled_accuracy_pct']:6.2f}%) | macro={ov['macro_accuracy_pct']:.2f}% | {ov['aggregate_tok_s']:.1f} agg tok/s")
    if summary_doc["server_spec_delta"]:
        sd = summary_doc["server_spec_delta"]
        print(f"  DFlash2   : steps={sd['spec_dflash2_steps']} accept={sd['mean_accept_per_step']} a/r lazy_captures={sd['lazy_graph_captures_after']}")
    return 0


# ============================================================================
# Pure-CPU Self-Test Suite (--self-test)
# ============================================================================

def run_self_tests() -> int:
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        else:
            raise AssertionError(f"SELF-TEST FAILED [{name}]: {detail}")

    # 1. HumanEval extraction & isolated execution (pass, fail, timeout, body-only, missing import)
    he_item = {
        "benchmark": "humaneval",
        "prompt": "from typing import List\n\ndef add_all(xs: List[int]) -> int:\n    \"\"\"Sum list.\"\"\"\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([]) == 0\n",
        "entry_point": "add_all",
    }
    r1 = grade_humaneval(he_item, "Here is the code:\n```python\ndef add_all(xs: List[int]) -> int:\n    return sum(xs)\n```")
    check("he_full_def_missing_import", r1["passed"] is True, str(r1))
    r2 = grade_humaneval(he_item, "```python\n    return sum(xs)\n```")
    check("he_body_only", r2["passed"] is True, str(r2))
    r3 = grade_humaneval(he_item, "```python\ndef add_all(xs):\n    return 0\n```")
    check("he_wrong_answer", r3["passed"] is False and r3["reason"] == "assertion_error", str(r3))
    r4 = grade_humaneval(he_item, "```python\ndef add_all(xs):\n    while True: pass\n```", timeout_s=0.4)
    check("he_timeout", r4["passed"] is False and r4["reason"] == "timeout", str(r4))

    # 2. GSM8K extraction & grading
    g_item = {"benchmark": "gsm8k", "gold_answer": "1250"}
    check("gsm_hash", grade_gsm8k(g_item, "Work...\n#### $1,250.00")["passed"])
    check("gsm_boxed", grade_gsm8k(g_item, r"So the result is \boxed{1,250}.")["passed"])
    check("gsm_final_phrase", grade_gsm8k(g_item, "The final answer is 1250 apples.")["passed"])
    check("gsm_fallback_last", grade_gsm8k(g_item, "1000 + 250 = 1250")["passed"])
    check("gsm_wrong", not grade_gsm8k(g_item, "#### 1249")["passed"])
    check("gsm_neg_frac", grade_gsm8k({"benchmark": "gsm8k", "gold_answer": "-0.5"}, r"\boxed{-\frac{1}{2}}")["passed"])

    # 3. MMLU-Pro letter extraction & grading
    mp_item = {"benchmark": "mmlu_pro", "options": [f"opt{i}" for i in range(10)], "answer": "H", "category": "physics"}
    check("mp_standard", grade_mmlu_pro(mp_item, "Reasoning... The answer is (H).")["passed"])
    check("mp_boxed", grade_mmlu_pro(mp_item, r"Thus \boxed{H}")["passed"])
    check("mp_last_line", grade_mmlu_pro(mp_item, "Considering all facts:\n**H**")["passed"])
    check("mp_wrong", not grade_mmlu_pro(mp_item, "The answer is (B).")["passed"])
    mp_4 = {"benchmark": "mmlu_pro", "options": ["a", "b", "c", "d"], "answer": "C", "category": "law"}
    check("mp_out_of_range", extract_mmlu_pro_letter("The answer is (H).", 4) is None)
    check("mp_4_valid", grade_mmlu_pro(mp_4, "Final answer: C")["passed"])

    # 4. All 25 IFEval instruction checkers (positive + negative)
    ifeval_cases: list[tuple[str, dict[str, Any], str, str]] = [
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "HELLO WORLD today", "Hello world today"),
        ("change_case:english_capital", {}, "ALL CAPS HERE 123!", "Mostly CAPS here"),
        ("change_case:english_lowercase", {}, "all lowercase here 123!", "One Upper here"),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Tell me a joke."}, "Tell me a joke.\nWhy did the chicken...", "Why did the chicken..."),
        ("combination:two_responses", {}, "First answer.\n******\nSecond answer.", "Only one answer."),
        ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hello [name], welcome to [city].", "Hello [name], welcome."),
        ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Main text.\n\nP.S. Do not forget!", "Main text without ps."),
        ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, "Main.\nP.P.S Extra note.", "Main.\nP.S. Only one P."),
        ("detectable_format:constrained_response", {}, "My answer is yes.", "Yes, I agree."),
        ("detectable_format:json_format", {}, "```json\n{\"a\": 1, \"b\": [2, 3]}\n```", "not json {a: 1}"),
        ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, "SECTION 1\nHi\nSECTION 2\nBye", "SECTION 1\nOnly one"),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "Items:\n* alpha\n* beta", "Items:\n* alpha\n* beta\n* gamma"),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "Use *one* and **two** highlights.", "Only *one* highlight."),
        ("detectable_format:title", {}, "<<My Great Title>>\nBody text.", "My Great Title\nBody text."),
        ("keywords:existence", {"keywords": ["quantum", "spark"]}, "Spark powers quantum physics.", "Spark powers physics."),
        ("keywords:forbidden_words", {"forbidden_words": ["banana", "apple"]}, "I like oranges and pears.", "I ate an apple today."),
        ("keywords:frequency", {"keyword": "star", "frequency": 2, "relation": "at least"}, "Star light, star bright.", "One star only."),
        ("keywords:letter_frequency", {"letter": "z", "let_frequency": 2, "let_relation": "less than"}, "One zebra ran.", "Two zebras buzzed."),
        ("language:response_language", {"language": "de"}, "Das ist ein sehr guter Text und ich bin nicht sicher, wie es funktioniert.", "This is an English paragraph with common English words."),
        ("language:response_language", {"language": "ru"}, "Это очень хороший текст на русском языке для проверки.", "This is English text."),
        ("language:response_language", {"language": "ko"}, "안녕하세요 이것은 한국어 테스트 문장입니다.", "Hello this is English."),
        ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "However"}, "First para.\n\nHowever, second para.", "First para.\n\nSecond para."),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "Para one.\n***\nPara two.", "Para one.\n\nPara two."),
        ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"}, "Dr. Smith arrived. He spoke clearly! Did everyone agree?", "Just one sentence here."),
        ("length_constraints:number_words", {"num_words": 5, "relation": "less than"}, "One two three four.", "One two three four five six."),
        ("punctuation:no_comma", {}, "Clean prose without any commas at all.", "Clean prose, with a comma."),
        ("startend:end_checker", {"end_phrase": "That is all."}, "Here is my response. That is all.", "Here is my response."),
        ("startend:quotation", {}, '"Quoted response here."', 'Unquoted response here.'),
    ]
    for idx, (iid, kw, pos, neg) in enumerate(ifeval_cases):
        check(f"ifeval_pos_{idx}_{iid}", check_ifeval_instruction(iid, kw, pos) is True, f"{iid} failed pos={pos!r}")
        check(f"ifeval_neg_{idx}_{iid}", check_ifeval_instruction(iid, kw, neg) is False, f"{iid} failed neg={neg!r}")

    # Test IFEval loose recovery (intro line before strict JSON)
    loose_item = {
        "benchmark": "ifeval",
        "instruction_id_list": ["detectable_format:json_format"],
        "kwargs": [{}],
    }
    gl = grade_ifeval(loose_item, 'Sure, here is the JSON:\n{"ok": true}')
    check("ifeval_loose_recovery", (gl["prompt_strict"] is False) and (gl["prompt_loose"] is True), str(gl))

    # 5. Exact McNemar p-value tests
    check("mcnemar_10_0", abs(mcnemar_exact_pvalue(10, 0) - (2.0 / 1024.0)) < 1e-12)
    check("mcnemar_5_5", abs(mcnemar_exact_pvalue(5, 5) - 1.0) < 1e-12)
    check("mcnemar_0_0", abs(mcnemar_exact_pvalue(0, 0) - 1.0) < 1e-12)
    check("mcnemar_symmetry", abs(mcnemar_exact_pvalue(7, 2) - mcnemar_exact_pvalue(2, 7)) < 1e-12)

    # 6. End-to-end comparison engine
    ref_doc = {
        "label": "BF16",
        "benchmarks": {
            "gsm8k": {"per_question": {"q1": 1, "q2": 1, "q3": 0, "q4": 1}, "throughput_tok_s": 50.0},
        },
    }
    cand_doc = {
        "label": "H2",
        "benchmarks": {
            "gsm8k": {"per_question": {"q1": 1, "q2": 0, "q3": 1, "q4": 1}, "throughput_tok_s": 250.0},
        },
    }
    cmp_res = compare_summaries(ref_doc, cand_doc)
    g_cmp = cmp_res["benchmarks"]["gsm8k"]
    check(
        "compare_flips",
        g_cmp["both_pass"] == 2 and g_cmp["ref_only"] == 1 and g_cmp["cand_only"] == 1 and g_cmp["both_fail"] == 0 and g_cmp["mcnemar_p"] == 1.0,
        str(g_cmp),
    )

    # 7. Payload construction with steering & reasoning_effort
    pl = build_openai_payload(
        messages=[{"role": "user", "content": "hi"}],
        model="qwen4",
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=False,
        reasoning_effort="off",
        steering_obj={"vector": "concise", "proj_scale": -0.5},
    )
    check(
        "payload_steering",
        pl["reasoning_effort"] == "off" and pl["extra_body"]["steering"]["vector"] == "concise" and pl["temperature"] == 0.0,
        str(pl),
    )

    # 8. Curated Hard Capability Suite (tests/eval_cases_hard.json) full validation
    check("hard_cases_file_exists", DEFAULT_HARD_CASES_PATH.exists(), str(DEFAULT_HARD_CASES_PATH))
    hard_meta, hard_by_dom = load_hard_suite_items(DEFAULT_HARD_CASES_PATH, smoke_only=False)
    smoke_meta, smoke_by_dom = load_hard_suite_items(DEFAULT_HARD_CASES_PATH, smoke_only=True)
    all_hard = [it for dom in HARD_DOMAINS for it in hard_by_dom[dom]]
    all_smoke = [it for dom in HARD_DOMAINS for it in smoke_by_dom[dom]]
    check("hard_total_32", len(all_hard) == 32 and hard_meta["count"] == 32, f"got {len(all_hard)}")
    check("hard_smoke_12", len(all_smoke) == 12 and smoke_meta["count"] == 12, f"got {len(all_smoke)}")
    check("hard_unique_ids", len({it["id"] for it in all_hard}) == 32)
    for dom in HARD_DOMAINS:
        check(f"hard_dom_{dom}_8", len(hard_by_dom[dom]) == 8, f"{dom}: {len(hard_by_dom[dom])}")
        check(f"hard_smoke_{dom}_3", len(smoke_by_dom[dom]) == 3, f"{dom}: {len(smoke_by_dom[dom])}")
    for it in all_hard:
        check(f"hard_q_nonempty_{it['id']}", bool(str(it.get("question", "")).strip()))
        msgs = build_messages(it)
        check(f"hard_msgs_{it['id']}", len(msgs) == 1 and msgs[0]["role"] == "user")
        if it["answer_type"] == "mcq":
            opts = it.get("options") or []
            valid_letters = set("ABCDEFGHIJ"[: len(opts)])
            ans = str(it["answer"]).strip().upper()
            check(f"hard_mcq_valid_{it['id']}", len(opts) >= 4 and ans in valid_letters, f"{it['id']} ans={ans}")
            g_ok = grade_item(it, f"<think>Eliminating options...</think>\nFINAL ANSWER: ({ans})")
            check(f"hard_mcq_grade_ok_{it['id']}", g_ok["passed"] and g_ok["strict_passed"], str(g_ok))
        else:
            ans = str(it["answer"]).strip()
            check(f"hard_exact_nonempty_{it['id']}", bool(ans))
            g_ok = grade_item(it, f"<think>Working out solution...</think>\nFINAL ANSWER: {ans}")
            check(f"hard_exact_grade_ok_{it['id']}", g_ok["passed"] and g_ok["strict_passed"], str(g_ok))

    # 9. ds4-style post-</think> strict & lenient extraction edge cases
    # 9a. Wrong answer inside <think>, correct answer after </think>
    mcq_sample = hard_by_dom["mmlu_pro"][0]  # answer = "D"
    resp_distractor = "<think>First guess: The answer is (A). Wait, let me recompute invariant mass...</think>\nFINAL ANSWER: (D)"
    check("think_distractor_strict", extract_answer_strict(resp_distractor, "mcq", 10) == "D")
    check("think_distractor_lenient", extract_answer_lenient(resp_distractor, "mcq", 10) == "D")
    # 9b. Truncated inside <think> without </think> -> must NOT extract anything
    resp_trunc = "<think>Let me work through this... The answer is (D) maybe..."
    check("think_truncated_strict_none", extract_answer_strict(resp_trunc, "mcq", 10) is None)
    check("think_truncated_lenient_none", extract_answer_lenient(resp_trunc, "mcq", 10) is None)
    g_trunc = grade_hard_case(mcq_sample, resp_trunc)
    check("think_truncated_flagged", (not g_trunc["passed"]) and g_trunc["truncated_in_think"] is True and g_trunc["reason"] == "truncated_in_think", str(g_trunc))
    # 9c. Fraction equivalence (\boxed{\frac{65}{8}} and decimal 8.125 match 65/8)
    frac_item = [it for it in hard_by_dom["olympiad_math"] if it["id"] == "hard_math_06"][0]
    g_frac_latex = grade_hard_case(frac_item, r"<think>s=21, K=84</think>Therefore \boxed{\frac{65}{8}}.")
    check("hard_frac_latex", g_frac_latex["passed"] and g_frac_latex["strict_passed"], str(g_frac_latex))
    g_frac_dec = grade_hard_case(frac_item, "<think>computing...</think>\nFINAL ANSWER: 8.125")
    check("hard_frac_decimal", g_frac_dec["passed"] and g_frac_dec["strict_passed"], str(g_frac_dec))
    # 9d. Strict rejects bare prose while lenient recovers final word
    reason_item = [it for it in hard_by_dom["livebench_reasoning"] if it["id"] == "hard_reason_02"][0]  # Elena
    g_bare = grade_hard_case(reason_item, "<think>Hugo Iris Gabe Elena Farah</think>\nSeat 4 is occupied by Elena.")
    check("hard_strict_vs_lenient", (not g_bare["strict_passed"]) and g_bare["lenient_passed"] and g_bare["passed"], str(g_bare))

    # 10. --retry-incomplete recovery logic
    attempt_log: list[tuple[int, float, int]] = []

    def _mock_retry_call(cur_max: int, cur_temp: float, attempt: int) -> dict[str, Any]:
        attempt_log.append((cur_max, cur_temp, attempt))
        if attempt == 0:
            return {
                "content": "",
                "reasoning_content": "Still thinking and hit max tokens...",
                "finish_reason": "length",
                "prompt_tokens": 50,
                "completion_tokens": cur_max,
                "latency_s": 0.1,
                "error": None,
            }
        return {
            "content": "FINAL ANSWER: (D)",
            "reasoning_content": "Concise reasoning.",
            "finish_reason": "stop",
            "prompt_tokens": 50,
            "completion_tokens": 32,
            "latency_s": 0.1,
            "error": None,
        }

    rec_retry = eval_single_item_with_retry(
        item=mcq_sample,
        call_fn=_mock_retry_call,
        max_tokens=512,
        temperature=0.0,
        retry_incomplete=True,
        max_retries=2,
        he_timeout=5.0,
    )
    check(
        "retry_incomplete_recovers",
        rec_retry["passed"]
        and rec_retry["retries"] == 1
        and len(attempt_log) == 2
        and attempt_log[0][0] == 512
        and attempt_log[1][0] == 1024,
        f"rec={rec_retry} log={attempt_log}",
    )

    # 11. Multi-arch detection (qwen4, inkling2, m5, glimmer)
    check("arch_explicit_ink2", detect_model_arch("foo", "inkling2") == "inkling2")
    check("arch_explicit_qwen4", detect_model_arch("foo", "qwen4") == "qwen4")
    check("arch_explicit_m5", detect_model_arch("foo", "m5") == "m5")
    check("arch_explicit_glimmer", detect_model_arch("foo", "glimmer") == "glimmer")
    check("arch_auto_ink2", detect_model_arch("models/Inkling-2-Mini", "auto") == "inkling2")
    check("arch_auto_qwen4", detect_model_arch("models/qwen4_recipe_b_plus_h2.q4gb10", "auto") == "qwen4")
    check("arch_auto_m5_mistral5", detect_model_arch("models/Mistral-5-Nano", "auto") == "m5")
    check("arch_auto_m5_flash", detect_model_arch("models/Mistral-5-Flash", "auto") == "m5")
    check("arch_auto_m5_nemochonk", detect_model_arch("models/nemochonk-95b", "auto") == "m5")
    check("arch_auto_m5_short", detect_model_arch("models/m5-nano", "auto") == "m5")
    check("arch_auto_glimmer", detect_model_arch("models/Muse-Glimmer-1.5-30B", "auto") == "glimmer")
    check("arch_auto_glimmer_nvfp4", detect_model_arch("meta-models/Muse-Glimmer-1.5-30B-NVFP4", "auto") == "glimmer")

    print(f"SELF-TEST PASS: {passed}/{total} checks passed (0 failures).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sparkles & BF16 Qwen4-35B-A3B Quality Benchmark Suite")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU unit self-tests and exit")
    ap.add_argument("--prepare-datasets", action="store_true", help="Download and freeze deterministic benchmark pack")
    ap.add_argument("--force-prepare", action="store_true", help="Re-download and overwrite cached datasets")
    ap.add_argument("--datasets-dir", type=str, default=str(DEFAULT_DATASETS_DIR), help="Frozen dataset cache directory")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic stratification seed (default: 42)")

    # Evaluation backend
    ap.add_argument("--server-url", type=str, default="", help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--hf-bf16-model", type=str, default="", help="Local dir or HF repo ID for BF16 PyTorch model (Qwen4, Inkling-2-Mini, or Mistral-5)")
    ap.add_argument("--arch", type=str, choices=SUPPORTED_ARCHES, default="auto", help="Model architecture metadata/loader hint (auto|qwen4|inkling2|m5|glimmer)")
    ap.add_argument("--model", type=str, default="", help="Override model ID in OpenAI requests")
    ap.add_argument("--label", type=str, default="", help="Human-readable run label saved in summary JSON")

    # Evaluation parameters
    ap.add_argument("--suite", type=str, choices=SUPPORTED_SUITES, default="default", help="Evaluation suite: default (HF 4-pack), hard (32 local curated cases), hard-smoke (12 local smoke cases)")
    ap.add_argument("--hard-cases-file", type=str, default=str(DEFAULT_HARD_CASES_PATH), help="Path to local curated hard cases JSON (default: tests/eval_cases_hard.json)")
    ap.add_argument("--benchmarks", type=str, default=",".join(ALL_BENCHMARKS), help="Comma-separated benchmarks (or hard-suite domains when --suite hard|hard-smoke)")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-benchmark item cap (0 = full pack)")
    ap.add_argument("--stratified-counts", type=str, default="", help="Optional stratified per-benchmark counts (e.g. humaneval:164,gsm8k:100,mmlu_pro:140,ifeval:100)")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests for OpenAI server backend")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size for HF BF16 PyTorch backend")
    ap.add_argument("--enable-thinking", type=str, default="false", help="Enable thinking mode (false|true)")
    ap.add_argument("--reasoning-effort", type=str, default="", help="Explicit reasoning effort (off|low|medium|high)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per question")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy)")
    ap.add_argument("--retry-incomplete", action="store_true", help="Retry items that truncate inside <think> or produce no extractable answer")
    ap.add_argument("--max-retries", type=int, default=2, help="Max retry attempts per incomplete item when --retry-incomplete is set (default: 2)")
    ap.add_argument("--steering-json", type=str, default="", help="Optional JSON object passed as extra_body.steering")
    ap.add_argument("--request-timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--humaneval-timeout", type=float, default=5.0, help="Per-problem HumanEval subprocess timeout (s)")

    # Outputs & Resume
    ap.add_argument("--out-summary", type=str, default="", help="Output compact summary JSON path")
    ap.add_argument("--out-jsonl", type=str, default="", help="Output per-question detailed JSONL path")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out-jsonl file")

    # Comparison mode
    ap.add_argument("--compare-baseline", type=str, default="", help="Reference summary JSON for McNemar comparison")
    ap.add_argument("--candidate", type=str, default="", help="Candidate summary JSON for McNemar comparison")
    ap.add_argument("--compare-out", type=str, default="", help="Optional JSON output path for comparison report")

    # Live Rex board telemetry
    ap.add_argument("--rex", action="store_true", help="Open a live native Rex 'eval' telemetry board in --rex-session")
    ap.add_argument("--rex-session", type=str, default="sparkles", help="Target Rex session for --rex (default: sparkles)")
    ap.add_argument("--board-dir", type=str, default="", help="Optional directory to record board.jsonl for --replay")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        return run_self_tests()

    if args.compare_baseline or args.candidate:
        if not (args.compare_baseline and args.candidate):
            raise SystemExit("Both --compare-baseline and --candidate are required for comparison mode.")
        ref = json.loads(Path(args.compare_baseline).read_text(encoding="utf-8"))
        cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        cmp_doc = compare_summaries(ref, cand)
        print(format_comparison_markdown(cmp_doc))
        if args.compare_out:
            p = Path(args.compare_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cmp_doc, indent=2) + "\n", encoding="utf-8")
            log(f"Wrote comparison JSON to {p}")
        return 0

    if args.prepare_datasets:
        manifest = prepare_datasets(Path(args.datasets_dir), seed=args.seed, force=args.force_prepare)
        print(json.dumps(manifest, indent=2))
        return 0

    if not args.server_url and not args.hf_bf16_model:
        raise SystemExit("Specify --server-url, --hf-bf16-model, --prepare-datasets, --compare-baseline/--candidate, or --self-test.")

    return run_evaluation(args)


if __name__ == "__main__":
    sys.exit(main())
