#!/usr/bin/env python3
"""Compact offline logprob & greedy continuation vector verifier for Sparkles.

Modeled on antirez/ds4's `ds4_test --logprob-vectors` / `--local-golden-vectors`.
Supports Qwen4-35B-A3B (`build/qwen4_engine`), Inkling-2-Mini
(`build/inkling2_engine`), Mistral 5 (`build/m5_engine`), and Muse-Glimmer
(`build/glimmer_engine`).

Modes:
  1. Pure-CPU self-test (no model or GPU required):
       python3 tests/test_logprob_vectors.py --self-test

  2. Capture compact golden vectors from a reference engine run:
       python3 tests/test_logprob_vectors.py --capture \
         --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
         --tokenizer-dir models/Qwen4-35B-A3B \
         --out tests/test-vectors/qwen4/local-golden.vec.json

  3. Verify a candidate engine / flags against captured golden vectors:
       python3 tests/test_logprob_vectors.py --verify \
         --arch qwen4 --model models/qwen4_recipe_b_plus_h2.q4gb10 \
         --vectors tests/test-vectors/qwen4/local-golden.vec.json \
         --extra-args "--kv-nvfp4 --gdn-state-bf16"
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any

SCHEMA_VERSION = 1
SUPPORTED_ARCHES = ("qwen4", "inkling2", "m5", "glimmer")

# Curated deterministic 4-prompt probe covering factual/prose, code, math, and JSON.
CURATED_PROMPTS: list[dict[str, str]] = [
    {
        "id": "factual_prose",
        "category": "factual",
        "prompt": "In two short sentences, explain why the sky appears blue during the day.",
    },
    {
        "id": "code_python",
        "category": "code",
        "prompt": "Write a concise Python function `is_prime(n: int) -> bool` without extra commentary.",
    },
    {
        "id": "math_short",
        "category": "math",
        "prompt": "Compute 37 * 24 + 19 step by step and end with the exact integer.",
    },
    {
        "id": "json_instruction",
        "category": "json",
        "prompt": 'Return only a valid JSON object with keys "planet" (string) and "moons" (integer) for Mars.',
    },
]


@dataclasses.dataclass
class VerifyThresholds:
    max_chosen_diff: float = 0.05
    max_topk_diff: float = 0.10
    max_topk_mean_diff: float = 0.02
    min_top5_overlap: float = 0.80
    max_kl: float = 0.05
    require_exact_tokens: bool = True


@dataclasses.dataclass
class PromptCompareResult:
    prompt_id: str
    passed: bool
    ref_len: int
    cand_len: int
    exact_token_match: bool
    first_mismatch_step: int | None
    chosen_max_abs_diff: float
    chosen_mean_abs_diff: float
    topk_max_abs_diff: float
    topk_mean_abs_diff: float
    topk_shared_pairs: int
    top5_overlap_mean: float
    top5_rank_match_mean: float
    kl_mean: float
    kl_max: float
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def default_vectors_path(arch: str) -> Path:
    return Path("tests") / "test-vectors" / arch / "local-golden.vec.json"


def default_engine_path(arch: str) -> Path:
    return Path("build") / f"{arch}_engine"


def render_prompt_for_arch(prompt: str, arch: str, raw_prompt: bool = False) -> str:
    """Render a deterministic non-thinking chat prompt for Qwen4, Inkling-2-Mini, Mistral 5, or Muse-Glimmer."""
    if raw_prompt:
        return prompt
    if arch == "qwen4":
        # Matches Qwen4Tokenizer::apply_chat_template(..., reasoning_effort="off")
        return (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )
    if arch == "inkling2":
        # Matches Inkling2Tokenizer::apply_chat_template(..., reasoning_effort="off")
        return (
            "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>"
            f"<|message_user|><|content_text|>{prompt}<|end_message|>"
        )
    if arch == "m5":
        # Matches M5Tokenizer::apply_chat_template(..., enable_thinking=0 / reasoning_effort="off") (Mistral v15 Tekken)
        return f"<s>[INST]{prompt}[/INST]"
    if arch == "glimmer":
        # Matches GlimmerTokenizer::apply_chat_template(..., enable_thinking=0 / reasoning_effort="off")
        esc = prompt.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
        return (
            "<|begin_of_text|><|start|>system<|message|>"
            "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
            "Knowledge cutoff: 2026-02-28.\n\n"
            "Reasoning strength: 8.\n\n"
            "Use the appropriate recipient for each message:\n\n"
            '- "self": private reasoning and tool planning.\n'
            '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n'
            '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n'
            '# Valid recipients: "self", "commentary", "user".<|eot|>'
            f"<|start|>user<|message|>{esc}<|eot|>"
            "<|start|>assistant to=user<|message|>"
        )
    raise ValueError(f"Unsupported arch: {arch}")


def _round6(val: float) -> float:
    return round(float(val), 6)


def compact_step_record(step: dict[str, Any], top_k: int) -> dict[str, Any]:
    """Normalize and round a single step record to 6 decimal places for compact git diffs."""
    pairs = step.get("top_k") or []
    compact_pairs: list[list[Any]] = []
    for pair in pairs[:top_k]:
        tid = int(pair[0])
        lp = _round6(float(pair[1]))
        compact_pairs.append([tid, lp])
    return {
        "step": int(step["step"]),
        "chosen_id": int(step["chosen_id"]),
        "chosen_logprob": _round6(float(step["chosen_logprob"])),
        "top_k": compact_pairs,
    }


def compact_dump_payload(raw_dump: dict[str, Any], prompt_meta: dict[str, str], rendered_prompt: str, top_k: int) -> dict[str, Any]:
    """Convert raw engine --dump-logprobs JSON into a compact golden vector entry."""
    steps = [compact_step_record(s, top_k) for s in (raw_dump.get("steps") or [])]
    return {
        "id": prompt_meta["id"],
        "category": prompt_meta["category"],
        "prompt": prompt_meta["prompt"],
        "rendered_prompt": rendered_prompt,
        "prompt_token_ids": [int(x) for x in (raw_dump.get("prompt_token_ids") or [])],
        "generated_token_ids": [int(x) for x in (raw_dump.get("generated_token_ids") or [])],
        "generated_text": str(raw_dump.get("generated_text") or ""),
        "steps": steps,
    }


def _compute_step_kl_proxy(ref_topk: list[list[Any]], cand_topk: list[list[Any]]) -> float:
    """Compute D_KL(P_ref || P_cand) renormalized on the reference top-K support."""
    if not ref_topk:
        return 0.0
    ref_map = {int(tid): float(lp) for tid, lp in ref_topk}
    cand_map = {int(tid): float(lp) for tid, lp in cand_topk}

    # Renormalize ref distribution on its top-K support in log-space
    ref_max = max(ref_map.values())
    ref_weights = {tid: math.exp(lp - ref_max) for tid, lp in ref_map.items()}
    ref_z = sum(ref_weights.values())
    if ref_z <= 0.0:
        return 0.0
    p_ref = {tid: w / ref_z for tid, w in ref_weights.items()}

    # Missing candidate tokens receive a conservative tail logprob below candidate min
    cand_floor = (min(cand_map.values()) - 2.0) if cand_map else -20.0
    cand_lps = {tid: cand_map.get(tid, cand_floor) for tid in ref_map}
    cand_max = max(cand_lps.values())
    cand_z = sum(math.exp(lp - cand_max) for lp in cand_lps.values())
    if cand_z <= 0.0:
        return float("inf")
    log_cand_z = cand_max + math.log(cand_z)

    kl = 0.0
    for tid, pr in p_ref.items():
        if pr <= 0.0:
            continue
        log_pr = math.log(pr)
        log_pc = cand_lps[tid] - log_cand_z
        kl += pr * (log_pr - log_pc)
    return max(0.0, kl)


def compare_prompt_vectors(
    ref_entry: dict[str, Any],
    cand_entry: dict[str, Any],
    thresholds: VerifyThresholds,
) -> PromptCompareResult:
    """Compare one candidate prompt dump against a golden reference vector entry."""
    pid = str(ref_entry.get("id") or "unknown")
    ref_toks = [int(x) for x in (ref_entry.get("generated_token_ids") or [])]
    cand_toks = [int(x) for x in (cand_entry.get("generated_token_ids") or [])]

    exact_match = (ref_toks == cand_toks)
    first_mismatch: int | None = None
    if not exact_match:
        min_len = min(len(ref_toks), len(cand_toks))
        for idx in range(min_len):
            if ref_toks[idx] != cand_toks[idx]:
                first_mismatch = idx
                break
        if first_mismatch is None:
            first_mismatch = min_len

    ref_steps = ref_entry.get("steps") or []
    cand_steps = cand_entry.get("steps") or []
    n_steps = min(len(ref_steps), len(cand_steps))

    chosen_diffs: list[float] = []
    topk_diffs: list[float] = []
    top5_overlaps: list[float] = []
    top5_rank_matches: list[float] = []
    kl_vals: list[float] = []

    for s in range(n_steps):
        rs = ref_steps[s]
        cs = cand_steps[s]
        r_chosen_id = int(rs["chosen_id"])
        r_chosen_lp = float(rs["chosen_logprob"])
        c_chosen_id = int(cs["chosen_id"])
        c_chosen_lp = float(cs["chosen_logprob"])

        r_topk = rs.get("top_k") or []
        c_topk = cs.get("top_k") or []
        r_map = {int(tid): float(lp) for tid, lp in r_topk}
        c_map = {int(tid): float(lp) for tid, lp in c_topk}

        # Compare chosen logprob directly when chosen ID matches, or look up ref chosen ID in cand top-K
        if c_chosen_id == r_chosen_id:
            chosen_diffs.append(abs(c_chosen_lp - r_chosen_lp))
        elif r_chosen_id in c_map:
            chosen_diffs.append(abs(c_map[r_chosen_id] - r_chosen_lp))
        else:
            cand_floor = (min(c_map.values()) - 2.0) if c_map else -20.0
            chosen_diffs.append(abs(cand_floor - r_chosen_lp))

        # Shared top-K token logprob differences
        shared_ids = set(r_map.keys()) & set(c_map.keys())
        for tid in shared_ids:
            topk_diffs.append(abs(c_map[tid] - r_map[tid]))

        # Top-5 set overlap & exact rank agreement
        k5 = min(5, len(r_topk), len(c_topk))
        if k5 > 0:
            r5_ids = [int(p[0]) for p in r_topk[:k5]]
            c5_ids = [int(p[0]) for p in c_topk[:k5]]
            overlap = len(set(r5_ids) & set(c5_ids)) / float(k5)
            rank_match = sum(1 for a, b in zip(r5_ids, c5_ids) if a == b) / float(k5)
            top5_overlaps.append(overlap)
            top5_rank_matches.append(rank_match)

        # KL proxy on top-K support
        kl_vals.append(_compute_step_kl_proxy(r_topk, c_topk))

    chosen_max = max(chosen_diffs) if chosen_diffs else 0.0
    chosen_mean = (sum(chosen_diffs) / len(chosen_diffs)) if chosen_diffs else 0.0
    topk_max = max(topk_diffs) if topk_diffs else 0.0
    topk_mean = (sum(topk_diffs) / len(topk_diffs)) if topk_diffs else 0.0
    top5_ov_mean = (sum(top5_overlaps) / len(top5_overlaps)) if top5_overlaps else 1.0
    top5_rk_mean = (sum(top5_rank_matches) / len(top5_rank_matches)) if top5_rank_matches else 1.0
    kl_mean = (sum(kl_vals) / len(kl_vals)) if kl_vals else 0.0
    kl_max = max(kl_vals) if kl_vals else 0.0

    reasons: list[str] = []
    if len(ref_steps) != len(cand_steps):
        reasons.append(f"step_count_mismatch({len(cand_steps)}!={len(ref_steps)})")
    if thresholds.require_exact_tokens and not exact_match:
        reasons.append(f"token_flip@step={first_mismatch}")
    if chosen_max > thresholds.max_chosen_diff:
        reasons.append(f"chosen_max_diff={chosen_max:.4f}>{thresholds.max_chosen_diff:.4f}")
    if topk_max > thresholds.max_topk_diff:
        reasons.append(f"topk_max_diff={topk_max:.4f}>{thresholds.max_topk_diff:.4f}")
    if topk_mean > thresholds.max_topk_mean_diff:
        reasons.append(f"topk_mean_diff={topk_mean:.4f}>{thresholds.max_topk_mean_diff:.4f}")
    if top5_ov_mean < thresholds.min_top5_overlap:
        reasons.append(f"top5_overlap={top5_ov_mean:.3f}<{thresholds.min_top5_overlap:.3f}")
    if kl_max > thresholds.max_kl:
        reasons.append(f"kl_max={kl_max:.4f}>{thresholds.max_kl:.4f}")

    return PromptCompareResult(
        prompt_id=pid,
        passed=(len(reasons) == 0),
        ref_len=len(ref_toks),
        cand_len=len(cand_toks),
        exact_token_match=exact_match,
        first_mismatch_step=first_mismatch,
        chosen_max_abs_diff=round(chosen_max, 6),
        chosen_mean_abs_diff=round(chosen_mean, 6),
        topk_max_abs_diff=round(topk_max, 6),
        topk_mean_abs_diff=round(topk_mean, 6),
        topk_shared_pairs=len(topk_diffs),
        top5_overlap_mean=round(top5_ov_mean, 4),
        top5_rank_match_mean=round(top5_rk_mean, 4),
        kl_mean=round(kl_mean, 6),
        kl_max=round(kl_max, 6),
        reasons=reasons,
    )


def format_summary_table(results: list[PromptCompareResult], arch: str) -> str:
    """Format a crisp ds4-style PASS/FAIL table across all vector probes."""
    header = (
        f"Logprob Vector Verification [{arch}]\n"
        f"{'Prompt':<18} {'Tokens':<9} {'ChosenMax':>9} {'TopKMax':>9} "
        f"{'TopKMean':>9} {'Top5Ov':>7} {'KLMax':>8}  Status"
    )
    sep = "-" * len(header.splitlines()[-1])
    lines = [header, sep]
    for r in results:
        tok_col = f"{r.cand_len}/{r.ref_len}" + ("=" if r.exact_token_match else "!")
        status = "PASS" if r.passed else f"FAIL ({', '.join(r.reasons)})"
        lines.append(
            f"{r.prompt_id:<18} {tok_col:<9} {r.chosen_max_abs_diff:9.5f} "
            f"{r.topk_max_abs_diff:9.5f} {r.topk_mean_abs_diff:9.5f} "
            f"{r.top5_overlap_mean:7.3f} {r.kl_max:8.5f}  {status}"
        )
    lines.append(sep)
    n_pass = sum(1 for r in results if r.passed)
    overall = "PASS" if n_pass == len(results) else "FAIL"
    lines.append(f"OVERALL: {overall} ({n_pass}/{len(results)} prompts passed)")
    return "\n".join(lines)


def build_batch_engine_command(
    engine_path: str | Path,
    arch: str,
    model_path: str | Path,
    manifest_path: str | Path,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct load-once --batch-cases CLI invocation for qwen4_engine, inkling2_engine, or m5_engine."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch: {arch}")
    cmd = [
        str(engine_path),
        "--model",
        str(model_path),
        "--batch-cases",
        str(manifest_path),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_batch_cases_manifest(
    case_specs: list[dict[str, Any]],
    summary_out: str | Path | None = None,
) -> dict[str, Any]:
    """Build a uniform --batch-cases JSON manifest for Sparkles standalone engine binaries."""
    if not case_specs:
        raise ValueError("case_specs must not be empty")
    cases: list[dict[str, Any]] = []
    for idx, spec in enumerate(case_specs):
        name = str(spec.get("name") or f"case_{idx}")
        entry: dict[str, Any] = {"name": name}
        if "token_ids" in spec and spec["token_ids"] is not None:
            tids = [int(x) for x in spec["token_ids"]]
            if not tids:
                raise ValueError(f"case {name!r} has empty token_ids")
            entry["token_ids"] = tids
        elif "prompt" in spec and spec["prompt"] is not None:
            entry["prompt"] = str(spec["prompt"])
        else:
            raise ValueError(f"case {name!r} must specify token_ids or prompt")

        if "raw_prompt" in spec and spec["raw_prompt"] is not None:
            entry["raw_prompt"] = bool(spec["raw_prompt"])
        if "max_tokens" in spec and spec["max_tokens"] is not None:
            entry["max_tokens"] = max(0, int(spec["max_tokens"]))
        if "greedy" in spec and spec["greedy"] is not None:
            entry["greedy"] = bool(spec["greedy"])
        if "temp" in spec and spec["temp"] is not None:
            entry["temp"] = float(spec["temp"])
        elif "temperature" in spec and spec["temperature"] is not None:
            entry["temp"] = float(spec["temperature"])
        if "top_p" in spec and spec["top_p"] is not None:
            entry["top_p"] = float(spec["top_p"])
        if "top_k" in spec and spec["top_k"] is not None:
            entry["top_k"] = max(0, int(spec["top_k"]))
        if "min_p" in spec and spec["min_p"] is not None:
            entry["min_p"] = float(spec["min_p"])
        if "presence_penalty" in spec and spec["presence_penalty"] is not None:
            entry["presence_penalty"] = float(spec["presence_penalty"])
        if "seed" in spec and spec["seed"] is not None:
            entry["seed"] = int(spec["seed"])
        if "logprobs_top_k" in spec and spec["logprobs_top_k"] is not None:
            entry["logprobs_top_k"] = max(1, min(64, int(spec["logprobs_top_k"])))
        if spec.get("dump_logprobs"):
            entry["dump_logprobs"] = str(spec["dump_logprobs"])
        if spec.get("dump_tokens"):
            entry["dump_tokens"] = str(spec["dump_tokens"])
        if "prefill_only" in spec and spec["prefill_only"] is not None:
            entry["prefill_only"] = bool(spec["prefill_only"])
        if "no_mtp" in spec and spec["no_mtp"] is not None:
            entry["no_mtp"] = bool(spec["no_mtp"])
        if "mtp_depth" in spec and spec["mtp_depth"] is not None:
            entry["mtp_depth"] = int(spec["mtp_depth"])
        if "no_dflash" in spec and spec["no_dflash"] is not None:
            entry["no_dflash"] = bool(spec["no_dflash"])
        if "no_dspark" in spec and spec["no_dspark"] is not None:
            entry["no_dspark"] = bool(spec["no_dspark"])
        if "no_suffix" in spec and spec["no_suffix"] is not None:
            entry["no_suffix"] = bool(spec["no_suffix"])
        cases.append(entry)

    manifest: dict[str, Any] = {"cases": cases}
    if summary_out is not None and str(summary_out):
        manifest["summary_out"] = str(summary_out)
    return manifest


def engine_supports_batch_cases(engine_path: str | Path, timeout_s: float = 10.0) -> bool:
    """Probe `<engine> --help` to detect whether the binary supports `--batch-cases`."""
    try:
        proc = subprocess.run(
            [str(engine_path), "--help"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return "--batch-cases" in combined


def build_engine_command(
    engine_path: str | Path,
    arch: str,
    model_path: str | Path,
    token_ids_file: str | Path,
    out_logprobs_json: str | Path,
    max_tokens: int,
    top_k: int,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Construct exact CLI invocation for qwen4_engine, inkling2_engine, m5_engine, or glimmer_engine."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch: {arch}")
    cmd = [
        str(engine_path),
        "--model",
        str(model_path),
        "--token-ids-file",
        str(token_ids_file),
        "--max-tokens",
        str(int(max_tokens)),
        "--greedy",
        "--dump-logprobs",
        str(out_logprobs_json),
        "--logprobs-top-k",
        str(max(1, min(64, int(top_k)))),
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _tokenize_with_transformers(tokenizer_dir: Path, rendered_prompt: str) -> list[int]:
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    ids = tok.encode(rendered_prompt, add_special_tokens=False)
    return [int(x) for x in ids]


def _tokenize_inkling2_tiktoken(model_dir: Path, rendered_prompt: str) -> list[int]:
    """Fallback tokenizer for Inkling-2-Mini via tiktoken/tokenizer.model if transformers unavailable."""
    import base64
    import tiktoken  # type: ignore

    tiktoken_path = model_dir / "tiktoken" / "tokenizer.model"
    if not tiktoken_path.exists():
        raise FileNotFoundError(f"Missing {tiktoken_path}")
    mergeable_ranks: dict[bytes, int] = {}
    with tiktoken_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64_tok, rank_s = line.split()
            mergeable_ranks[base64.b64decode(b64_tok)] = int(rank_s)
    special_tokens = {
        "<|pad|>": 199999,
        "<|message_user|>": 200000,
        "<|message_model|>": 200001,
        "<|message_system|>": 200002,
        "<|message_tool|>": 200003,
        "<|content_text|>": 200004,
        "<|content_image|>": 200005,
        "<|content_model_end_sampling|>": 200006,
        "<|content_thinking|>": 200008,
        "<|end_message|>": 200010,
        "<|content_xml|>": 200024,
        "<|bos|>": 200028,
        "<|content_invoke_tool_json|>": 200049,
    }
    o200k_pat = (
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"""
        r"""|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"""
        r"""|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )
    enc = tiktoken.Encoding(
        name="inkling2",
        pat_str=o200k_pat,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    return [int(x) for x in enc.encode(rendered_prompt, allowed_special="all")]


def _tokenize_m5_tekken(model_dir: Path, rendered_prompt: str) -> list[int]:
    """Tokenize a rendered Mistral 5 prompt directly from tekken.json via tiktoken."""
    import base64
    import re
    import tiktoken  # type: ignore

    tekken_path = model_dir / "tekken.json"
    if not tekken_path.exists():
        raise FileNotFoundError(f"Missing {tekken_path}")
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = data.get("config") or {}
    num_special = int(cfg.get("default_num_special_tokens", 1000))
    default_vocab = int(cfg.get("default_vocab_size", 0))
    n4_v6_pat = (
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"""
        r"""|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"""
        r"""|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )
    pat_str = str(cfg.get("pattern") or n4_v6_pat)

    special_map: dict[str, int] = {}
    for st in data.get("special_tokens") or []:
        tstr = st.get("token_str")
        if tstr:
            special_map[str(tstr)] = int(st["rank"])

    mergeable_ranks: dict[bytes, int] = {}
    for entry in data.get("vocab") or []:
        rank = int(entry["rank"])
        if default_vocab > 0 and num_special + rank >= default_vocab:
            continue
        raw_b = base64.b64decode(entry["token_bytes"])
        if raw_b not in mergeable_ranks:
            mergeable_ranks[raw_b] = rank

    enc = tiktoken.Encoding(
        name="m5_tekken",
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens={},
    )
    if not special_map:
        return [num_special + int(t) for t in enc.encode(rendered_prompt, disallowed_special=())]

    sp_re = re.compile("|".join(re.escape(k) for k in sorted(special_map.keys(), key=len, reverse=True)))
    out: list[int] = []
    pos = 0
    for m in sp_re.finditer(rendered_prompt):
        if m.start() > pos:
            seg = rendered_prompt[pos : m.start()]
            out.extend(num_special + int(t) for t in enc.encode(seg, disallowed_special=()))
        out.append(special_map[m.group(0)])
        pos = m.end()
    if pos < len(rendered_prompt):
        seg = rendered_prompt[pos:]
        out.extend(num_special + int(t) for t in enc.encode(seg, disallowed_special=()))
    return out


def tokenize_prompt(
    prompt: str,
    arch: str,
    model_path: Path,
    tokenizer_dir: Path | None,
    raw_prompt: bool,
) -> tuple[str, list[int]]:
    """Render and tokenize a prompt for capture mode."""
    rendered = render_prompt_for_arch(prompt, arch, raw_prompt=raw_prompt)
    cand_dirs: list[Path] = []
    if tokenizer_dir is not None:
        cand_dirs.append(tokenizer_dir)
    if model_path.is_dir():
        cand_dirs.append(model_path)
    else:
        cand_dirs.append(model_path.parent)

    last_err: Exception | None = None
    for d in cand_dirs:
        if arch == "inkling2" and (d / "tiktoken" / "tokenizer.model").exists():
            try:
                return rendered, _tokenize_inkling2_tiktoken(d, rendered)
            except Exception as e:
                last_err = e
        if arch == "m5" and (d / "tekken.json").exists():
            try:
                return rendered, _tokenize_m5_tekken(d, rendered)
            except Exception as e:
                last_err = e
        if (d / "tokenizer.json").exists() or (d / "tokenizer_config.json").exists():
            try:
                return rendered, _tokenize_with_transformers(d, rendered)
            except Exception as e:
                last_err = e

    raise RuntimeError(
        f"Unable to tokenize prompt for arch={arch}; pass --tokenizer-dir <dir> "
        f"(or --prompt-tokens-json <file>). Last error: {last_err}"
    )


def run_engine_for_prompt(
    engine_path: Path,
    arch: str,
    model_path: Path,
    prompt_token_ids: list[int],
    max_tokens: int,
    top_k: int,
    extra_args: list[str],
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Invoke the compiled engine binary and parse its --dump-logprobs JSON output."""
    with tempfile.TemporaryDirectory(prefix="sparkles_lpvec_") as td:
        td_path = Path(td)
        ids_file = td_path / "prompt.ids"
        lp_json = td_path / "logprobs.json"
        ids_file.write_text(" ".join(str(x) for x in prompt_token_ids) + "\n", encoding="utf-8")
        cmd = build_engine_command(
            engine_path=engine_path,
            arch=arch,
            model_path=model_path,
            token_ids_file=ids_file,
            out_logprobs_json=lp_json,
            max_tokens=max_tokens,
            top_k=top_k,
            extra_args=extra_args,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Engine failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"stderr:\n{proc.stderr[-1500:]}"
            )
        if not lp_json.exists():
            raise RuntimeError(f"Engine succeeded but did not write {lp_json}")
        return json.loads(lp_json.read_text(encoding="utf-8"))


def run_engine_for_prompts_batch(
    engine_path: Path,
    arch: str,
    model_path: Path,
    prompt_items: list[tuple[str, list[int]]],
    max_tokens: int,
    top_k: int,
    extra_args: list[str],
    timeout_s: float = 600.0,
    case_overrides: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Invoke the compiled engine binary ONCE with `--batch-cases` for all prompts."""
    if not prompt_items:
        return {}, None
    clamped_top_k = max(1, min(64, int(top_k)))
    with tempfile.TemporaryDirectory(prefix="sparkles_lpvec_batch_") as td:
        td_path = Path(td)
        manifest_path = td_path / "batch_cases.json"
        summary_path = td_path / "summary.json"
        lp_paths: dict[str, Path] = {}
        case_specs: list[dict[str, Any]] = []
        for idx, (pid, tok_ids) in enumerate(prompt_items):
            safe_id = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in pid)
            lp_path = td_path / f"case_{idx:02d}_{safe_id}.logprobs.json"
            lp_paths[pid] = lp_path
            spec: dict[str, Any] = {
                "name": pid,
                "token_ids": [int(x) for x in tok_ids],
                "max_tokens": int(max_tokens),
                "greedy": True,
                "temp": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "seed": 42,
                "logprobs_top_k": clamped_top_k,
                "dump_logprobs": str(lp_path),
                "prefill_only": False,
            }
            if case_overrides and pid in case_overrides:
                spec.update(case_overrides[pid])
                spec["name"] = pid
                spec["dump_logprobs"] = str(lp_path)
            case_specs.append(spec)

        manifest = build_batch_cases_manifest(case_specs, summary_out=summary_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        cmd = build_batch_engine_command(
            engine_path=engine_path,
            arch=arch,
            model_path=model_path,
            manifest_path=manifest_path,
            extra_args=extra_args,
        )
        batch_timeout = float(timeout_s) * max(1, len(prompt_items))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=batch_timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Engine batch-cases run failed (rc={proc.returncode}): {' '.join(cmd)}\n"
                f"stderr:\n{proc.stderr[-1500:]}"
            )

        dumps: dict[str, dict[str, Any]] = {}
        for pid, _ in prompt_items:
            lp_path = lp_paths[pid]
            if not lp_path.exists():
                raise RuntimeError(f"Engine succeeded but did not write {lp_path} for case {pid!r}")
            dumps[pid] = json.loads(lp_path.read_text(encoding="utf-8"))

        summary_doc: dict[str, Any] | None = None
        if summary_path.exists():
            summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        return dumps, summary_doc


def run_engine_for_prompts(
    engine_path: Path,
    arch: str,
    model_path: Path,
    prompt_items: list[tuple[str, list[int]]],
    max_tokens: int,
    top_k: int,
    extra_args: list[str],
    timeout_s: float = 600.0,
    no_batch: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run all prompts in 1 single engine boot via `--batch-cases`, falling back if unavailable."""
    use_batch = (not no_batch) and len(prompt_items) > 0 and engine_supports_batch_cases(engine_path)
    if use_batch:
        dumps, _ = run_engine_for_prompts_batch(
            engine_path=engine_path,
            arch=arch,
            model_path=model_path,
            prompt_items=prompt_items,
            max_tokens=max_tokens,
            top_k=top_k,
            extra_args=extra_args,
            timeout_s=timeout_s,
        )
        return dumps

    if not no_batch and len(prompt_items) > 1:
        print(
            f"[vectors:{arch}] notice: {engine_path} --help lacks --batch-cases; "
            f"falling back to {len(prompt_items)} single-prompt invocations.",
            file=sys.stderr,
            flush=True,
        )
    dumps = {}
    for pid, tok_ids in prompt_items:
        dumps[pid] = run_engine_for_prompt(
            engine_path=engine_path,
            arch=arch,
            model_path=model_path,
            prompt_token_ids=tok_ids,
            max_tokens=max_tokens,
            top_k=top_k,
            extra_args=extra_args,
            timeout_s=timeout_s,
        )
    return dumps


def save_vector_fixture(path: Path, doc: dict[str, Any]) -> None:
    """Write a compact, deterministic, git-friendly vector fixture JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Compact inner arrays while keeping readable top-level & per-step lines
    lines = ["{"]
    meta_keys = [
        "schema_version",
        "arch",
        "created_at",
        "model_name",
        "engine_name",
        "max_tokens",
        "top_k",
        "raw_prompt",
        "extra_args",
    ]
    for k in meta_keys:
        lines.append(f"  {json.dumps(k)}: {json.dumps(doc[k], ensure_ascii=False)},")
    lines.append('  "prompts": [')
    prompts = doc["prompts"]
    for pi, p in enumerate(prompts):
        lines.append("    {")
        for pk in ("id", "category", "prompt", "rendered_prompt", "prompt_token_ids", "generated_token_ids", "generated_text"):
            lines.append(f"      {json.dumps(pk)}: {json.dumps(p[pk], ensure_ascii=False)},")
        lines.append('      "steps": [')
        steps = p["steps"]
        for si, st in enumerate(steps):
            comma = "," if si + 1 < len(steps) else ""
            lines.append(f"        {json.dumps(st, separators=(',', ':'), ensure_ascii=False)}{comma}")
        lines.append("      ]")
        p_comma = "," if pi + 1 < len(prompts) else ""
        lines.append(f"    }}{p_comma}")
    lines.append("  ]")
    lines.append("}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_vector_fixture(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if int(doc.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"Unsupported vector schema_version: {doc.get('schema_version')}")
    if doc.get("arch") not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch in vector fixture: {doc.get('arch')}")
    if not isinstance(doc.get("prompts"), list) or not doc["prompts"]:
        raise ValueError("Vector fixture contains no prompts")
    return doc


def cmd_capture(args: argparse.Namespace) -> int:
    arch = args.arch
    model_path = Path(args.model)
    engine_path = Path(args.engine) if args.engine else default_engine_path(arch)
    out_path = Path(args.out) if args.out else default_vectors_path(arch)
    tokenizer_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
    extra_args = shlex.split(args.extra_args) if args.extra_args else []
    top_k = max(1, min(64, int(args.top_k)))

    pretokenized: dict[str, list[int]] = {}
    if args.prompt_tokens_json:
        raw_pt = json.loads(Path(args.prompt_tokens_json).read_text(encoding="utf-8"))
        for k, v in raw_pt.items():
            pretokenized[str(k)] = [int(x) for x in v]

    prepared: list[tuple[dict[str, str], str, list[int]]] = []
    for pm in CURATED_PROMPTS:
        pid = pm["id"]
        if pid in pretokenized:
            rendered = render_prompt_for_arch(pm["prompt"], arch, raw_prompt=args.raw_prompt)
            tok_ids = pretokenized[pid]
        else:
            rendered, tok_ids = tokenize_prompt(
                pm["prompt"], arch, model_path, tokenizer_dir, raw_prompt=args.raw_prompt
            )
        prepared.append((pm, rendered, tok_ids))

    mode_label = "single-prompt (--no-batch)" if args.no_batch else "single-boot (--batch-cases)"
    print(
        f"[capture:{arch}] running {len(prepared)} curated prompts via {mode_label} "
        f"(max_tokens={args.max_tokens}, top_k={top_k})...",
        flush=True,
    )
    raw_dumps = run_engine_for_prompts(
        engine_path=engine_path,
        arch=arch,
        model_path=model_path,
        prompt_items=[(pm["id"], tok_ids) for pm, _, tok_ids in prepared],
        max_tokens=args.max_tokens,
        top_k=top_k,
        extra_args=extra_args,
        timeout_s=args.timeout,
        no_batch=bool(args.no_batch),
    )

    entries: list[dict[str, Any]] = []
    for pm, rendered, _ in prepared:
        entries.append(compact_dump_payload(raw_dumps[pm["id"]], pm, rendered, top_k=top_k))

    fixture = {
        "schema_version": SCHEMA_VERSION,
        "arch": arch,
        "created_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_name": model_path.name,
        "engine_name": engine_path.name,
        "max_tokens": int(args.max_tokens),
        "top_k": top_k,
        "raw_prompt": bool(args.raw_prompt),
        "extra_args": extra_args,
        "prompts": entries,
    }
    save_vector_fixture(out_path, fixture)
    print(f"[capture:{arch}] wrote {len(entries)} golden prompt vectors to {out_path}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    arch = args.arch
    model_path = Path(args.model)
    engine_path = Path(args.engine) if args.engine else default_engine_path(arch)
    vec_path = Path(args.vectors) if args.vectors else default_vectors_path(arch)
    extra_args = shlex.split(args.extra_args) if args.extra_args else []

    fixture = load_vector_fixture(vec_path)
    if fixture["arch"] != arch:
        raise SystemExit(f"Arch mismatch: --arch {arch} vs fixture arch {fixture['arch']}")

    max_tokens = int(args.max_tokens) if args.max_tokens > 0 else int(fixture.get("max_tokens", 32))
    top_k = max(1, min(64, int(args.top_k) if args.top_k > 0 else int(fixture.get("top_k", 20))))

    thresholds = VerifyThresholds(
        max_chosen_diff=args.max_chosen_diff,
        max_topk_diff=args.max_topk_diff,
        max_topk_mean_diff=args.max_topk_mean_diff,
        min_top5_overlap=args.min_top5_overlap,
        max_kl=args.max_kl,
        require_exact_tokens=not args.allow_token_diff,
    )

    prompt_items = [
        (str(ref_entry["id"]), [int(x) for x in ref_entry["prompt_token_ids"]])
        for ref_entry in fixture["prompts"]
    ]
    raw_dumps = run_engine_for_prompts(
        engine_path=engine_path,
        arch=arch,
        model_path=model_path,
        prompt_items=prompt_items,
        max_tokens=max_tokens,
        top_k=top_k,
        extra_args=extra_args,
        timeout_s=args.timeout,
        no_batch=bool(args.no_batch),
    )

    results: list[PromptCompareResult] = []
    for ref_entry in fixture["prompts"]:
        pid = str(ref_entry["id"])
        raw_dump = raw_dumps[pid]
        cand_entry = {
            "id": pid,
            "generated_token_ids": [int(x) for x in (raw_dump.get("generated_token_ids") or [])],
            "steps": raw_dump.get("steps") or [],
        }
        results.append(compare_prompt_vectors(ref_entry, cand_entry, thresholds))

    print(format_summary_table(results, arch))

    if args.json_out:
        out_doc = {
            "schema_version": SCHEMA_VERSION,
            "arch": arch,
            "vectors": vec_path.name,
            "extra_args": extra_args,
            "thresholds": dataclasses.asdict(thresholds),
            "passed": all(r.passed for r in results),
            "results": [r.to_dict() for r in results],
        }
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")

    return 0 if all(r.passed for r in results) else 1


# ============================================================================
# Model-Free CPU Self-Test Suite (--self-test)
# ============================================================================

def _make_synthetic_step(step_idx: int, base_id: int, chosen_lp: float = -0.15, shift: float = 0.0) -> dict[str, Any]:
    """Create a well-formed synthetic top-20 logprob step."""
    top_k: list[list[Any]] = []
    # 20 normalized-ish descending logprobs
    lps = [chosen_lp] + [-2.2 - 0.35 * i for i in range(1, 20)]
    for i, lp in enumerate(lps):
        tid = base_id + i
        adj = shift if i == 0 else (shift * 0.5 if i < 5 else 0.0)
        top_k.append([tid, round(lp + adj, 6)])
    return {
        "step": step_idx,
        "chosen_id": base_id,
        "chosen_logprob": top_k[0][1],
        "top_k": top_k,
    }


def run_self_test() -> int:
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        else:
            raise AssertionError(f"SELF-TEST FAILED [{name}]: {detail}")

    # 1. Curated prompts contract
    check("curated_count", len(CURATED_PROMPTS) == 4, f"got {len(CURATED_PROMPTS)}")
    check("curated_unique_ids", len({p["id"] for p in CURATED_PROMPTS}) == 4)
    check(
        "curated_categories",
        {p["category"] for p in CURATED_PROMPTS} == {"factual", "code", "math", "json"},
    )

    # 2. Chat template rendering (all architectures + raw prompt)
    q_ren = render_prompt_for_arch("Hello", "qwen4", raw_prompt=False)
    check("qwen4_template", "<|im_start|>user\nHello<|im_end|>" in q_ren and "<think></think>" in q_ren, q_ren)
    i_ren = render_prompt_for_arch("Hello", "inkling2", raw_prompt=False)
    check("inkling2_template", "Thinking effort level: 0.0" in i_ren and "<|message_user|><|content_text|>Hello<|end_message|>" in i_ren, i_ren)
    m5_ren = render_prompt_for_arch("Hello", "m5", raw_prompt=False)
    check("m5_template", m5_ren == "<s>[INST]Hello[/INST]", m5_ren)
    g_ren = render_prompt_for_arch("Hello", "glimmer", raw_prompt=False)
    check(
        "glimmer_template",
        g_ren.startswith("<|begin_of_text|><|start|>system<|message|>")
        and "Reasoning strength: 8." in g_ren
        and "<|start|>user<|message|>Hello<|eot|><|start|>assistant to=user<|message|>" in g_ren,
        g_ren,
    )
    check("raw_template", render_prompt_for_arch("Hello", "qwen4", raw_prompt=True) == "Hello")
    check("m5_raw_template", render_prompt_for_arch("Hello", "m5", raw_prompt=True) == "Hello")
    check("glimmer_raw_template", render_prompt_for_arch("Hello", "glimmer", raw_prompt=True) == "Hello")

    # 3. CLI command builder & engine path for all architectures
    check("m5_default_engine", default_engine_path("m5") == Path("build") / "m5_engine")
    check("glimmer_default_engine", default_engine_path("glimmer") == Path("build") / "glimmer_engine")
    q_cmd = build_engine_command("build/qwen4_engine", "qwen4", "m.q4gb10", "p.ids", "lp.json", 32, 20, ["--kv-nvfp4"])
    check("qwen4_cmd", "--dump-logprobs" in q_cmd and "--logprobs-top-k" in q_cmd and "--kv-nvfp4" in q_cmd, str(q_cmd))
    i_cmd = build_engine_command("build/inkling2_engine", "inkling2", "models/Inkling-2-Mini", "p.ids", "lp.json", 32, 99, ["--dspark-fp8"])
    check("inkling2_cmd_clamp", i_cmd[i_cmd.index("--logprobs-top-k") + 1] == "64", str(i_cmd))
    m5_cmd = build_engine_command("build/m5_engine", "m5", "models/Mistral-5-Nano", "p.ids", "lp.json", 32, 20, ["--kv-fp8", "--no-mtp"])
    check("m5_cmd", m5_cmd[0] == "build/m5_engine" and "--dump-logprobs" in m5_cmd and "--kv-fp8" in m5_cmd and "--no-mtp" in m5_cmd, str(m5_cmd))
    g_cmd = build_engine_command("build/glimmer_engine", "glimmer", "models/Muse-Glimmer-1.5-30B", "p.ids", "lp.json", 32, 20, ["--no-vision"])
    check("glimmer_cmd", g_cmd[0] == "build/glimmer_engine" and "--dump-logprobs" in g_cmd and "--no-vision" in g_cmd, str(g_cmd))

    # 4. Fixture round-trip save & load (6-decimal rounding)
    ref_steps = [_make_synthetic_step(s, 1000 + s * 100) for s in range(6)]
    raw_dump = {
        "schema_version": 1,
        "arch": "qwen4",
        "top_k": 20,
        "prompt_token_ids": [1, 2, 3, 4],
        "generated_token_ids": [1000 + s * 100 for s in range(6)],
        "generated_text": "synthetic test output",
        "steps": ref_steps,
    }
    entry = compact_dump_payload(raw_dump, CURATED_PROMPTS[0], q_ren, top_k=20)
    fixture = {
        "schema_version": SCHEMA_VERSION,
        "arch": "qwen4",
        "created_at": "2026-01-01T00:00:00Z",
        "model_name": "synthetic.q4gb10",
        "engine_name": "qwen4_engine",
        "max_tokens": 6,
        "top_k": 20,
        "raw_prompt": False,
        "extra_args": [],
        "prompts": [entry],
    }
    with tempfile.TemporaryDirectory(prefix="sparkles_lpvec_st_") as td:
        vec_p = Path(td) / "local-golden.vec.json"
        save_vector_fixture(vec_p, fixture)
        loaded = load_vector_fixture(vec_p)
        check("fixture_roundtrip_arch", loaded["arch"] == "qwen4")
        check("fixture_roundtrip_steps", len(loaded["prompts"][0]["steps"]) == 6)
        check("fixture_roundtrip_topk", len(loaded["prompts"][0]["steps"][0]["top_k"]) == 20)

        m5_fixture = dict(fixture, arch="m5", model_name="Mistral-5-Nano", engine_name="m5_engine")
        m5_vec_p = Path(td) / "m5-local-golden.vec.json"
        save_vector_fixture(m5_vec_p, m5_fixture)
        m5_loaded = load_vector_fixture(m5_vec_p)
        check("fixture_roundtrip_m5_arch", m5_loaded["arch"] == "m5")

        g_fixture = dict(fixture, arch="glimmer", model_name="Muse-Glimmer-1.5-30B", engine_name="glimmer_engine")
        g_vec_p = Path(td) / "glimmer-local-golden.vec.json"
        save_vector_fixture(g_vec_p, g_fixture)
        g_loaded = load_vector_fixture(g_vec_p)
        check("fixture_roundtrip_glimmer_arch", g_loaded["arch"] == "glimmer")

    thresholds = VerifyThresholds()

    # 5. Exact match -> PASS with zero diffs & zero KL
    res_exact = compare_prompt_vectors(entry, entry, thresholds)
    check(
        "exact_match_pass",
        res_exact.passed
        and res_exact.exact_token_match
        and res_exact.chosen_max_abs_diff == 0.0
        and res_exact.topk_max_abs_diff == 0.0
        and res_exact.top5_overlap_mean == 1.0
        and res_exact.kl_max == 0.0,
        str(res_exact),
    )

    # 6. Small numerical jitter within tolerances -> PASS
    jitter_steps = [_make_synthetic_step(s, 1000 + s * 100, shift=0.015) for s in range(6)]
    jitter_cand = {
        "id": entry["id"],
        "generated_token_ids": list(entry["generated_token_ids"]),
        "steps": jitter_steps,
    }
    res_jitter = compare_prompt_vectors(entry, jitter_cand, thresholds)
    check("small_jitter_pass", res_jitter.passed and res_jitter.chosen_max_abs_diff <= 0.02, str(res_jitter))

    # 7. Token flip rejection -> FAIL even if logprobs are close
    flip_cand = {
        "id": entry["id"],
        "generated_token_ids": list(entry["generated_token_ids"]),
        "steps": json.loads(json.dumps(ref_steps)),
    }
    flip_cand["generated_token_ids"][3] = 99999
    flip_cand["steps"][3]["chosen_id"] = 99999
    res_flip = compare_prompt_vectors(entry, flip_cand, thresholds)
    check(
        "token_flip_reject",
        (not res_flip.passed)
        and (not res_flip.exact_token_match)
        and res_flip.first_mismatch_step == 3
        and any("token_flip@step=3" in r for r in res_flip.reasons),
        str(res_flip),
    )

    # 8. Subtle top-K logprob drift rejection when top-1 chosen token stays identical!
    # 8a. Chosen logprob shifts by 0.08 (> 0.05) while top-1 token ID is unchanged
    drift_chosen_steps = [_make_synthetic_step(s, 1000 + s * 100, shift=(0.08 if s == 2 else 0.0)) for s in range(6)]
    drift_chosen_cand = {
        "id": entry["id"],
        "generated_token_ids": list(entry["generated_token_ids"]),
        "steps": drift_chosen_steps,
    }
    res_drift_chosen = compare_prompt_vectors(entry, drift_chosen_cand, thresholds)
    check(
        "subtle_chosen_drift_reject",
        (not res_drift_chosen.passed)
        and res_drift_chosen.exact_token_match
        and any("chosen_max_diff" in r for r in res_drift_chosen.reasons),
        str(res_drift_chosen),
    )

    # 8b. Runner-up top-K token logprob drifts by 0.25 (> 0.10) while top-1 chosen ID & chosen_logprob stay identical!
    drift_runnerup_steps = json.loads(json.dumps(ref_steps))
    drift_runnerup_steps[1]["top_k"][2][1] = round(drift_runnerup_steps[1]["top_k"][2][1] - 0.25, 6)
    drift_runnerup_cand = {
        "id": entry["id"],
        "generated_token_ids": list(entry["generated_token_ids"]),
        "steps": drift_runnerup_steps,
    }
    res_drift_ru = compare_prompt_vectors(entry, drift_runnerup_cand, thresholds)
    check(
        "subtle_runnerup_drift_reject",
        (not res_drift_ru.passed)
        and res_drift_ru.exact_token_match
        and res_drift_ru.chosen_max_abs_diff == 0.0
        and any("topk_max_diff" in r for r in res_drift_ru.reasons),
        str(res_drift_ru),
    )

    # 8c. Top-5 support displacement (top-1 identical, ranks 2..5 replaced by different tokens) -> FAIL on top5_overlap & KL
    displaced_steps = json.loads(json.dumps(ref_steps))
    for st in displaced_steps:
        for rank in range(1, 5):
            st["top_k"][rank][0] = 50000 + rank
    displaced_cand = {
        "id": entry["id"],
        "generated_token_ids": list(entry["generated_token_ids"]),
        "steps": displaced_steps,
    }
    res_disp = compare_prompt_vectors(entry, displaced_cand, thresholds)
    check(
        "top5_displacement_reject",
        (not res_disp.passed)
        and res_disp.exact_token_match
        and res_disp.top5_overlap_mean < 0.80
        and any("top5_overlap" in r for r in res_disp.reasons),
        str(res_disp),
    )

    # 9. Summary table formatting
    tbl = format_summary_table([res_exact, res_drift_ru], "qwen4")
    check("table_format", "PASS" in tbl and "FAIL" in tbl and "OVERALL: FAIL (1/2" in tbl, tbl)

    # 10. Batch-cases manifest construction, per-case overrides, and CLI builder
    batch_manifest = build_batch_cases_manifest(
        [
            {
                "name": "factual_prose",
                "token_ids": [1, 2, 3],
                "max_tokens": 32,
                "greedy": True,
                "temp": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "seed": 42,
                "logprobs_top_k": 99,
                "dump_logprobs": "/tmp/c0.json",
                "dump_tokens": "/tmp/c0.txt",
                "prefill_only": False,
                "no_mtp": False,
                "mtp_depth": -1,
            },
            {
                "name": "code_python",
                "token_ids": [4, 5, 6, 7],
                "max_tokens": 16,
                "greedy": False,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "min_p": 0.05,
                "seed": 123,
                "logprobs_top_k": 10,
                "dump_logprobs": "/tmp/c1.json",
                "no_mtp": True,
                "mtp_depth": 0,
                "no_dflash": True,
                "no_dspark": True,
                "no_suffix": True,
            },
        ],
        summary_out="/tmp/batch_summary.json",
    )
    check("batch_manifest_summary_out", batch_manifest.get("summary_out") == "/tmp/batch_summary.json")
    check("batch_manifest_count", len(batch_manifest["cases"]) == 2)
    check("batch_manifest_topk_clamp", batch_manifest["cases"][0]["logprobs_top_k"] == 64)
    check(
        "batch_manifest_overrides",
        batch_manifest["cases"][1]["greedy"] is False
        and abs(batch_manifest["cases"][1]["temp"] - 0.7) < 1e-6
        and batch_manifest["cases"][1]["no_mtp"] is True
        and batch_manifest["cases"][1]["mtp_depth"] == 0
        and batch_manifest["cases"][1]["no_dflash"] is True
        and batch_manifest["cases"][1]["no_dspark"] is True
        and batch_manifest["cases"][1]["no_suffix"] is True,
        str(batch_manifest["cases"][1]),
    )
    for b_arch in SUPPORTED_ARCHES:
        b_cmd = build_batch_engine_command(
            default_engine_path(b_arch), b_arch, "m.bin", "cases.json", ["--kv-fp8"]
        )
        check(
            f"batch_cmd_{b_arch}",
            b_cmd == [str(default_engine_path(b_arch)), "--model", "m.bin", "--batch-cases", "cases.json", "--kv-fp8"],
            str(b_cmd),
        )

    # 11. End-to-end single-boot --batch-cases execution + multi-case logprob parsing + fallback
    with tempfile.TemporaryDirectory(prefix="sparkles_lpvec_mock_") as td:
        td_path = Path(td)
        count_file = td_path / "boot_count.txt"
        mock_batch_bin = td_path / "mock_engine_batch.py"
        mock_batch_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "if '--help' in sys.argv or '-h' in sys.argv:\n"
            "    print('Usage: mock --model <m> --batch-cases <json>')\n"
            "    sys.exit(0)\n"
            f"cf = pathlib.Path({str(count_file)!r})\n"
            "cf.write_text(str(int(cf.read_text()) + 1 if cf.exists() else 1))\n"
            "if '--batch-cases' in sys.argv:\n"
            "    mpath = pathlib.Path(sys.argv[sys.argv.index('--batch-cases') + 1])\n"
            "    m = json.loads(mpath.read_text())\n"
            "    summary_cases = []\n"
            "    for idx, c in enumerate(m['cases']):\n"
            "        tids = c['token_ids']\n"
            "        k = int(c.get('logprobs_top_k', 20))\n"
            "        gen = [1000 + idx * 100 + s for s in range(4)]\n"
            "        steps = []\n"
            "        for s, tok in enumerate(gen):\n"
            "            tk = [[tok, -0.1]] + [[tok + j, round(-2.0 - 0.2 * j, 6)] for j in range(1, k)]\n"
            "            steps.append({'step': s, 'chosen_id': tok, 'chosen_logprob': -0.1, 'top_k': tk})\n"
            "        out_doc = {\n"
            "            'schema_version': 1, 'arch': 'qwen4', 'top_k': k,\n"
            "            'prompt_token_ids': tids, 'generated_token_ids': gen,\n"
            "            'generated_text': c['name'], 'steps': steps,\n"
            "        }\n"
            "        pathlib.Path(c['dump_logprobs']).write_text(json.dumps(out_doc))\n"
            "        summary_cases.append({'name': c['name'], 'prompt_tokens': len(tids), 'gen_tokens': len(gen), 'tokens': gen})\n"
            "    if m.get('summary_out'):\n"
            "        pathlib.Path(m['summary_out']).write_text(json.dumps({'load_s': 1.25, 'cases': summary_cases}))\n"
            "    sys.exit(0)\n"
            "if '--dump-logprobs' in sys.argv:\n"
            "    ids_p = pathlib.Path(sys.argv[sys.argv.index('--token-ids-file') + 1])\n"
            "    lp_p = pathlib.Path(sys.argv[sys.argv.index('--dump-logprobs') + 1])\n"
            "    tids = [int(x) for x in ids_p.read_text().split()]\n"
            "    gen = [2000 + tids[0], 2001 + tids[0]]\n"
            "    steps = [{'step': s, 'chosen_id': tok, 'chosen_logprob': -0.1, 'top_k': [[tok, -0.1], [tok + 1, -2.5]]} for s, tok in enumerate(gen)]\n"
            "    lp_p.write_text(json.dumps({'schema_version': 1, 'arch': 'qwen4', 'top_k': 2, 'prompt_token_ids': tids, 'generated_token_ids': gen, 'generated_text': '', 'steps': steps}))\n"
            "    sys.exit(0)\n"
            "sys.exit(2)\n",
            encoding="utf-8",
        )
        mock_batch_bin.chmod(0o755)
        check("engine_supports_batch_true", engine_supports_batch_cases(mock_batch_bin))

        four_prompts = [(pm["id"], [10 + i, 20 + i, 30 + i]) for i, pm in enumerate(CURATED_PROMPTS)]
        batch_dumps, batch_summary = run_engine_for_prompts_batch(
            engine_path=mock_batch_bin,
            arch="qwen4",
            model_path=td_path / "dummy.q4gb10",
            prompt_items=four_prompts,
            max_tokens=4,
            top_k=10,
            extra_args=[],
            timeout_s=30.0,
            case_overrides={"code_python": {"no_mtp": True, "mtp_depth": 0}},
        )
        check("batch_single_boot_count", count_file.read_text().strip() == "1", count_file.read_text())
        check("batch_all_four_parsed", set(batch_dumps.keys()) == {p["id"] for p in CURATED_PROMPTS})
        check("batch_summary_parsed", batch_summary is not None and len(batch_summary["cases"]) == 4)
        for idx, pm in enumerate(CURATED_PROMPTS):
            pid = pm["id"]
            c_entry = compact_dump_payload(batch_dumps[pid], pm, pm["prompt"], top_k=10)
            r_self = compare_prompt_vectors(c_entry, c_entry, thresholds)
            check(f"batch_case_verify_{idx}", r_self.passed and len(c_entry["steps"]) == 4, str(r_self))

        # Test explicit --no-batch fallback invokes engine once per prompt (2 prompts -> +2 boots = 3)
        fb_dumps = run_engine_for_prompts(
            engine_path=mock_batch_bin,
            arch="qwen4",
            model_path=td_path / "dummy.q4gb10",
            prompt_items=four_prompts[:2],
            max_tokens=2,
            top_k=2,
            extra_args=[],
            timeout_s=30.0,
            no_batch=True,
        )
        check("no_batch_fallback_boots", count_file.read_text().strip() == "3", count_file.read_text())
        check("no_batch_fallback_keys", set(fb_dumps.keys()) == {four_prompts[0][0], four_prompts[1][0]})

        # Test automatic fallback when binary --help lacks --batch-cases
        mock_legacy_bin = td_path / "mock_engine_legacy.py"
        mock_legacy_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "if '--help' in sys.argv:\n"
            "    print('Usage: legacy --model <m> --token-ids-file <f>')\n"
            "    sys.exit(0)\n"
            "ids_p = pathlib.Path(sys.argv[sys.argv.index('--token-ids-file') + 1])\n"
            "lp_p = pathlib.Path(sys.argv[sys.argv.index('--dump-logprobs') + 1])\n"
            "tids = [int(x) for x in ids_p.read_text().split()]\n"
            "lp_p.write_text(json.dumps({'schema_version': 1, 'arch': 'qwen4', 'top_k': 2, 'prompt_token_ids': tids, 'generated_token_ids': [7], 'generated_text': '', 'steps': [{'step': 0, 'chosen_id': 7, 'chosen_logprob': -0.2, 'top_k': [[7, -0.2], [8, -2.0]]}]}))\n",
            encoding="utf-8",
        )
        mock_legacy_bin.chmod(0o755)
        check("engine_supports_batch_false", not engine_supports_batch_cases(mock_legacy_bin))
        auto_fb_dumps = run_engine_for_prompts(
            engine_path=mock_legacy_bin,
            arch="qwen4",
            model_path=td_path / "dummy.q4gb10",
            prompt_items=four_prompts[:2],
            max_tokens=1,
            top_k=2,
            extra_args=[],
            timeout_s=30.0,
            no_batch=False,
        )
        check("auto_fallback_keys", set(auto_fb_dumps.keys()) == {four_prompts[0][0], four_prompts[1][0]})

    print(f"SELF-TEST PASS: {passed}/{total} checks passed (0 failures).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sparkles offline logprob & continuation vector verifier")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Run model-free CPU self-test suite")
    mode.add_argument("--capture", action="store_true", help="Capture golden logprob vectors from engine")
    mode.add_argument("--verify", action="store_true", help="Verify engine output against golden logprob vectors")

    ap.add_argument("--arch", choices=SUPPORTED_ARCHES, default="qwen4", help="Model architecture (qwen4|inkling2|m5|glimmer)")
    ap.add_argument("--model", type=str, default="", help="Model file (.q4gb10) or directory (Inkling-2-Mini / Mistral-5)")
    ap.add_argument("--engine", type=str, default="", help="Path to engine binary (default: build/<arch>_engine)")
    ap.add_argument("--tokenizer-dir", type=str, default="", help="Tokenizer directory for --capture")
    ap.add_argument("--prompt-tokens-json", type=str, default="", help="Optional JSON mapping prompt_id -> token_ids for --capture")
    ap.add_argument("--out", type=str, default="", help="Output fixture path for --capture")
    ap.add_argument("--vectors", type=str, default="", help="Input golden fixture path for --verify")
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON verification report output path")
    ap.add_argument("--max-tokens", type=int, default=32, help="Tokens to generate per prompt (default: 32)")
    ap.add_argument("--top-k", type=int, default=20, help="Top-K logprobs per step (1..64, default: 20)")
    ap.add_argument("--raw-prompt", action="store_true", help="Send raw prompts without chat template wrapper")
    ap.add_argument("--extra-args", type=str, default="", help="Extra engine CLI flags (quoted string)")
    ap.add_argument("--no-batch", action="store_true", help="Disable --batch-cases single-boot mode and invoke engine per prompt")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-prompt engine timeout in seconds")

    # Verification thresholds
    ap.add_argument("--max-chosen-diff", type=float, default=0.05, help="Max abs diff on chosen_logprob (default: 0.05)")
    ap.add_argument("--max-topk-diff", type=float, default=0.10, help="Max abs diff on shared top-K logprobs (default: 0.10)")
    ap.add_argument("--max-topk-mean-diff", type=float, default=0.02, help="Max mean abs diff on shared top-K logprobs (default: 0.02)")
    ap.add_argument("--min-top5-overlap", type=float, default=0.80, help="Min mean top-5 set overlap fraction (default: 0.80)")
    ap.add_argument("--max-kl", type=float, default=0.05, help="Max per-step top-K KL proxy (default: 0.05)")
    ap.add_argument("--allow-token-diff", action="store_true", help="Do not fail solely on greedy token mismatch")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.model:
        raise SystemExit("--model is required for --capture and --verify")
    if args.capture:
        return cmd_capture(args)
    if args.verify:
        return cmd_verify(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
