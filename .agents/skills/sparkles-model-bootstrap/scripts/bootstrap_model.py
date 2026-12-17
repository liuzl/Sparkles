#!/usr/bin/env python3
"""Bootstrap a new Sparkles model autoresearch branch and starter files.

Generates parameterized files from `.agents/skills/sparkles-model-bootstrap/resources/`:
  - program_<slug>.md
  - results_<slug>.tsv
  - bench/<slug>/THEORY.md
  - bench/<slug>/hf_math_audit.md
  - bench/<slug>/prompts.json

Pure Python 3 standard library. Run `--self-test` for model-free CPU verification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

SKILL_ROOT = Path(__file__).resolve().parent.parent
RESOURCES_DIR = SKILL_ROOT / "resources"
DEFAULT_REPO_ROOT = SKILL_ROOT.parent.parent.parent

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")
SPECULATIVE_CHOICES = ("none", "mtp", "dflash", "dspark")

# Aligned 1:1 with tests/test_logprob_vectors.py CURATED_PROMPTS.
STARTER_PROMPTS: list[dict[str, str]] = [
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

LEAK_PATTERNS = (
    "".join(["/", "home", "/"]),
    "".join([".", "t3", "/"]),
    "".join(["file", "://"]),
    "".join(["mcp", ":launch:"]),
    "".join(["/tmp/", "sparkles_gpu_ctl", ".py"]),
)


def validate_slug(slug: str) -> str:
    if not slug or not SLUG_RE.fullmatch(slug):
        raise ValueError(
            f"Invalid --slug '{slug}': must match ^[a-z0-9][a-z0-9_-]*$ "
            "(lowercase letters, digits, underscores, or hyphens, starting with alphanumeric)."
        )
    return slug


def make_slug_upper(slug: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", slug).upper()


def render_template(template_text: str, mapping: dict[str, str]) -> str:
    rendered = template_text
    for key, value in mapping.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    leftover = sorted(set(PLACEHOLDER_RE.findall(rendered)))
    if leftover:
        raise RuntimeError(f"Unreplaced template placeholders found: {', '.join(leftover)}")
    return rendered


def build_prompts_payload(
    slug: str,
    display_name: str,
    hf_id: str,
    speculative: str,
    multimodal: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "arch": slug,
        "display_name": display_name,
        "hf_id": hf_id,
        "speculative": speculative,
        "multimodal": multimodal,
        "prompts": [
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "rendered_prompt": "",
                "token_ids": [],
            }
            for item in STARTER_PROMPTS
        ],
    }


def plan_files(
    out_dir: Path,
    slug: str,
    display_name: str,
    hf_id: str,
    speculative: str,
    multimodal: bool,
) -> dict[Path, str]:
    slug_upper = make_slug_upper(slug)
    branch = f"autoresearch/{slug}-gb10"
    mapping = {
        "SLUG": slug,
        "SLUG_UPPER": slug_upper,
        "DISPLAY_NAME": display_name,
        "HF_ID": hf_id,
        "BRANCH": branch,
        "SPECULATIVE": speculative,
        "MULTIMODAL": "enabled" if multimodal else "disabled",
    }

    program_tpl = (RESOURCES_DIR / "program_template.md").read_text(encoding="utf-8")
    theory_tpl = (RESOURCES_DIR / "theory_template.md").read_text(encoding="utf-8")
    audit_tpl = (RESOURCES_DIR / "math_audit_template.md").read_text(encoding="utf-8")
    results_hdr = (RESOURCES_DIR / "results_header.tsv").read_text(encoding="utf-8")

    prompts_doc = build_prompts_payload(
        slug=slug,
        display_name=display_name,
        hf_id=hf_id,
        speculative=speculative,
        multimodal=multimodal,
    )
    prompts_json = json.dumps(prompts_doc, indent=2, ensure_ascii=False) + "\n"

    return {
        out_dir / f"program_{slug}.md": render_template(program_tpl, mapping),
        out_dir / f"results_{slug}.tsv": results_hdr,
        out_dir / "bench" / slug / "THEORY.md": render_template(theory_tpl, mapping),
        out_dir / "bench" / slug / "hf_math_audit.md": render_template(audit_tpl, mapping),
        out_dir / "bench" / slug / "prompts.json": prompts_json,
    }


def create_autoresearch_branch(repo_dir: Path, branch: str, dry_run: bool) -> None:
    def run_git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout.strip()

    cur_branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    if cur_branch != "main":
        raise RuntimeError(
            f"--create-branch requires starting from 'main', but current branch is '{cur_branch}'."
        )
    status = run_git("status", "--porcelain")
    if status:
        raise RuntimeError(
            "--create-branch requires a clean working tree on 'main' (uncommitted changes present)."
        )
    existing = subprocess.run(
        ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        cwd=str(repo_dir),
        check=False,
    )
    if existing.returncode == 0:
        raise RuntimeError(f"Branch '{branch}' already exists.")

    if dry_run:
        print(f"[dry-run] would run: git checkout -b {branch}")
        return
    run_git("checkout", "-b", branch)
    print(f"Created and checked out branch: {branch}")


def write_scaffold(
    out_dir: Path,
    slug: str,
    display_name: str,
    hf_id: str,
    speculative: str,
    multimodal: bool,
    dry_run: bool,
    force: bool,
) -> list[Path]:
    planned = plan_files(
        out_dir=out_dir,
        slug=slug,
        display_name=display_name,
        hf_id=hf_id,
        speculative=speculative,
        multimodal=multimodal,
    )

    conflicts = [p for p in planned if p.exists()]
    if conflicts and not force:
        rel_list = ", ".join(str(p.relative_to(out_dir)) for p in conflicts)
        raise FileExistsError(
            f"Refusing to overwrite existing files without --force: {rel_list}"
        )

    written: list[Path] = []
    for path, content in planned.items():
        rel = path.relative_to(out_dir)
        if dry_run:
            print(f"[dry-run] would write {rel} ({len(content)} bytes)")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {rel} ({len(content)} bytes)")
        written.append(path)
    return written


def print_next_steps(slug: str, display_name: str, hf_id: str, speculative: str, multimodal: bool) -> None:
    slug_upper = make_slug_upper(slug)
    branch = f"autoresearch/{slug}-gb10"
    print("")
    print(f"Next-step integration checklist for {display_name} (--arch {slug}):")
    print(f"  1. Branch: work on '{branch}' (keep program_{slug}.md, results_{slug}.tsv, bench/{slug}/ off main).")
    print(f"  2. Phase 0 parallel fan-out: download '{hf_id}' under models/, fill bench/{slug}/hf_math_audit.md and bench/{slug}/THEORY.md.")
    print(f"  3. Phase 1 plugin: build lean src/models/{slug}/ (model.mk, ENABLE_{slug_upper}=1, standalone build/{slug}_engine with --dump-tokens and --dump-logprobs).")
    print(f"  4. Phase 2 serving & locks: register make_{slug}_backend_factory() in src/core/sparkles_registry.cpp, wire Makefile + nix/package.nix,")
    print(f"     register '{slug}' in tests/test_logprob_vectors.py and tools/eval_suite.py, capture tests/test-vectors/{slug}/local-golden.vec.json,")
    print(f"     and lock bench/baselines/{slug}_hard_smoke.json.")
    if speculative != "none":
        print(f"  5. Speculative track ({speculative}): wire drafter + CUDA 13.5 SWITCH verify graph + SuffixIndex fallback.")
    if multimodal:
        print(f"  6. Multimodal track: add src/models/{slug}/{slug}_vision.{{h,cu}} using src/core/sparkles_image.h and tests/test_{slug}_vision_e2e.py.")
    print("  7. Run Tier 1 to Tier 5 gates in docs/TESTING.md and unslop + leak scan before promoting production files to main.")


def run_self_test() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            failures.append(f"{name}: {detail}" if detail else name)

    # 1. Slug validation
    for good in ("qwen5", "glm-5", "llama_4_scout", "a0"):
        try:
            check(f"valid_slug_{good}", validate_slug(good) == good)
        except Exception as exc:
            check(f"valid_slug_{good}", False, str(exc))

    for bad in ("", "Qwen5", "-bad", "_bad", "bad/slug", "bad slug", "../escape"):
        rejected = False
        try:
            validate_slug(bad)
        except ValueError:
            rejected = True
        check(f"invalid_slug_{bad!r}", rejected, "expected ValueError")

    with tempfile.TemporaryDirectory(prefix="sparkles_bootstrap_test_") as td:
        tmp = Path(td)

        # 2. Dry-run writes 0 files
        dry_dir = tmp / "dry"
        dry_dir.mkdir()
        write_scaffold(
            out_dir=dry_dir,
            slug="testmodel",
            display_name="TestModel-7B",
            hf_id="org/TestModel-7B",
            speculative="none",
            multimodal=False,
            dry_run=True,
            force=False,
        )
        check("dry_run_zero_files", list(dry_dir.rglob("*")) == [], str(list(dry_dir.rglob("*"))))

        # 3. Full text-only scaffold
        text_dir = tmp / "text_only"
        text_dir.mkdir()
        written_text = write_scaffold(
            out_dir=text_dir,
            slug="nova-mini",
            display_name="Nova-Mini-12B",
            hf_id="acme/Nova-Mini-12B",
            speculative="none",
            multimodal=False,
            dry_run=False,
            force=False,
        )
        check("text_file_count", len(written_text) == 5, f"got {len(written_text)}")
        for path in written_text:
            check(f"exists_{path.name}", path.is_file())
            txt = path.read_text(encoding="utf-8")
            leftover = PLACEHOLDER_RE.findall(txt)
            check(f"no_placeholders_{path.name}", not leftover, f"leftover={leftover}")
            for pat in LEAK_PATTERNS:
                check(f"no_leak_{path.name}_{pat}", pat not in txt, f"found {pat}")

        prompts_text = json.loads((text_dir / "bench" / "nova-mini" / "prompts.json").read_text(encoding="utf-8"))
        check("prompts_json_arch", prompts_text["arch"] == "nova-mini")
        check("prompts_json_count", len(prompts_text["prompts"]) == 4)
        check("prompts_json_multimodal_false", prompts_text["multimodal"] is False)
        check("prompts_json_spec_none", prompts_text["speculative"] == "none")

        # 4. Refusal to overwrite without --force, then success with --force
        refused = False
        try:
            write_scaffold(
                out_dir=text_dir,
                slug="nova-mini",
                display_name="Nova-Mini-12B",
                hf_id="acme/Nova-Mini-12B",
                speculative="none",
                multimodal=False,
                dry_run=False,
                force=False,
            )
        except FileExistsError:
            refused = True
        check("refuse_overwrite_no_force", refused)

        write_scaffold(
            out_dir=text_dir,
            slug="nova-mini",
            display_name="Nova-Mini-12B",
            hf_id="acme/Nova-Mini-12B",
            speculative="mtp",
            multimodal=False,
            dry_run=False,
            force=True,
        )
        check(
            "force_overwrite_updates",
            "mtp" in (text_dir / "program_nova-mini.md").read_text(encoding="utf-8"),
        )

        # 5. Full multimodal + dspark scaffold
        mm_dir = tmp / "multimodal"
        mm_dir.mkdir()
        written_mm = write_scaffold(
            out_dir=mm_dir,
            slug="inkling3",
            display_name="Inkling-3-Pro",
            hf_id="thinkingmachines/Inkling-3-Pro",
            speculative="dspark",
            multimodal=True,
            dry_run=False,
            force=False,
        )
        check("mm_file_count", len(written_mm) == 5)
        prog_mm = (mm_dir / "program_inkling3.md").read_text(encoding="utf-8")
        check("mm_contains_dspark", "dspark" in prog_mm)
        check("mm_contains_enabled", "enabled" in prog_mm)
        check("mm_contains_enable_macro", "ENABLE_INKLING3=1" in prog_mm)
        prompts_mm = json.loads((mm_dir / "bench" / "inkling3" / "prompts.json").read_text(encoding="utf-8"))
        check("mm_prompts_multimodal_true", prompts_mm["multimodal"] is True)
        check("mm_prompts_spec_dspark", prompts_mm["speculative"] == "dspark")
        for path in written_mm:
            txt = path.read_text(encoding="utf-8")
            check(f"mm_no_placeholders_{path.name}", not PLACEHOLDER_RE.findall(txt))
            for pat in LEAK_PATTERNS:
                check(f"mm_no_leak_{path.name}_{pat}", pat not in txt, f"found {pat}")

    if failures:
        print("FAIL: bootstrap_model.py --self-test encountered errors:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print("PASS: bootstrap_model.py --self-test (all checks passed)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scaffold a new Sparkles model autoresearch branch and starter files."
    )
    parser.add_argument("--slug", help="Model architecture slug (^[a-z0-9][a-z0-9_-]*$)")
    parser.add_argument("--display-name", help="Human-readable model name (e.g., 'Qwen5-30B-A3B')")
    parser.add_argument("--hf-id", help="Hugging Face model repository ID (e.g., 'org/model')")
    parser.add_argument(
        "--speculative",
        choices=SPECULATIVE_CHOICES,
        default="none",
        help="Target speculative decoding method (default: none)",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Include multimodal vision encoder markers in generated files",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Output root directory (defaults to Sparkles repository root)",
    )
    parser.add_argument(
        "--create-branch",
        action="store_true",
        help="Verify clean 'main' and create branch autoresearch/<slug>-gb10",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned actions without writing files or creating branches",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing generated files",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run model-free CPU self-tests and exit",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    missing = [
        flag
        for flag, val in (
            ("--slug", args.slug),
            ("--display-name", args.display_name),
            ("--hf-id", args.hf_id),
        )
        if not val
    ]
    if missing:
        print(f"Error: missing required arguments: {', '.join(missing)}", file=sys.stderr)
        return 2

    try:
        slug = validate_slug(args.slug)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    out_dir = args.out_dir.resolve()
    branch = f"autoresearch/{slug}-gb10"

    try:
        if args.create_branch:
            create_autoresearch_branch(out_dir, branch, dry_run=args.dry_run)
        write_scaffold(
            out_dir=out_dir,
            slug=slug,
            display_name=args.display_name,
            hf_id=args.hf_id,
            speculative=args.speculative,
            multimodal=args.multimodal,
            dry_run=args.dry_run,
            force=args.force,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_next_steps(
        slug=slug,
        display_name=args.display_name,
        hf_id=args.hf_id,
        speculative=args.speculative,
        multimodal=args.multimodal,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
