#!/usr/bin/env python3
"""Automated documentation hygiene, link integrity, and leak-scan guardrail.

Run directly (`python3 tests/test_docs_hygiene.py`) to validate the repository,
or with `--self-test` to also run synthetic negative/positive unit checks.
Stdlib-only (Python 3), zero GPU usage.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tempfile
from typing import Iterable, List, Tuple

README_MAX_BYTES = 8500
README_MAX_LINES = 150
README_MAX_PROSE_LINE = 480
README_MAX_TABLE_ROW = 420

README_FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("Wave N reference", re.compile(r"\bWave\s+\d+", re.IGNORECASE)),
    ("Sprint N reference", re.compile(r"\bSprint\s+\d+", re.IGNORECASE)),
    ("Track N reference", re.compile(r"\bTrack\s+\d+", re.IGNORECASE)),
    ("PTXAS register count", re.compile(r"\bREG:\d+")),
    ("PDL ACQBULK token", re.compile(r"\bACQBULK\b")),
    ("PDL PREEXIT token", re.compile(r"\bPREEXIT\b")),
    ("Internal CUDA kernel symbol", re.compile(r"\bk_[a-z0-9_]{6,}\b")),
    ("Internal graph capture field", re.compile(r"\blazy_graph_captures\b")),
    ("Wave-delta comparison", re.compile(r"\bvs\s+W\d+\b")),
)

# Split literals so this script itself never triggers repository leak scans.
FORBIDDEN_LOCAL_PATH_TOKENS: Tuple[str, ...] = (
    "/" + "home/",
    ".t" + "3/",
    "file:" + "//",
    "mcp:" + "launch:",
    "/tmp/" + "sparkles_gpu_ctl.py",
)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def iter_markdown_lines(text: str) -> Iterable[Tuple[int, str, bool]]:
    """Yield (1-based line_no, line, in_fenced_code_block)."""
    in_fence = False
    fence_marker = ""
    for lineno, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            yield lineno, line, True
            continue
        yield lineno, line, in_fence


def is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2


def check_readme(repo_root: Path) -> List[str]:
    errors: List[str] = []
    readme = repo_root / "README.md"
    if not readme.is_file():
        return ["README.md:1: file does not exist"]

    raw = readme.read_bytes()
    size_bytes = len(raw)
    text = raw.decode("utf-8")
    lines = text.splitlines()

    if size_bytes > README_MAX_BYTES:
        errors.append(
            f"README.md:1: size {size_bytes} bytes exceeds budget {README_MAX_BYTES} bytes"
        )
    if len(lines) > README_MAX_LINES:
        errors.append(
            f"README.md:1: line count {len(lines)} exceeds budget {README_MAX_LINES} lines"
        )

    for lineno, line, in_fence in iter_markdown_lines(text):
        if in_fence:
            continue

        if is_table_row(line):
            if len(line) > README_MAX_TABLE_ROW:
                errors.append(
                    f"README.md:{lineno}: table row length {len(line)} exceeds "
                    f"{README_MAX_TABLE_ROW} chars"
                )
        else:
            if len(line) > README_MAX_PROSE_LINE:
                errors.append(
                    f"README.md:{lineno}: prose line length {len(line)} exceeds "
                    f"{README_MAX_PROSE_LINE} chars"
                )

        for label, pattern in README_FORBIDDEN_PATTERNS:
            match = pattern.search(line)
            if match:
                errors.append(
                    f"README.md:{lineno}: forbidden README sprawl ({label}): "
                    f"{match.group(0)!r}"
                )

    return errors


def collect_doc_files(repo_root: Path) -> List[Path]:
    files: List[Path] = []
    readme = repo_root / "README.md"
    if readme.is_file():
        files.append(readme)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        files.extend(sorted(docs_dir.glob("*.md")))
    skills_dir = repo_root / ".agents" / "skills"
    if skills_dir.is_dir():
        files.extend(sorted(skills_dir.rglob("*.md")))
    return files


def check_relative_links(repo_root: Path, doc_files: List[Path]) -> List[str]:
    errors: List[str] = []
    for md_path in doc_files:
        rel_doc = md_path.relative_to(repo_root).as_posix()
        text = md_path.read_text(encoding="utf-8")
        for lineno, line, in_fence in iter_markdown_lines(text):
            if in_fence:
                continue
            for match in MD_LINK_RE.finditer(line):
                raw_target = match.group(1).strip()
                if not raw_target:
                    continue
                if raw_target.startswith("<") and ">" in raw_target:
                    target = raw_target[1 : raw_target.index(">")]
                else:
                    target = raw_target.split()[0]
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0]
                if not path_part:
                    continue
                resolved = (md_path.parent / path_part).resolve()
                if not resolved.exists():
                    errors.append(
                        f"{rel_doc}:{lineno}: broken relative link {target!r}"
                    )
    return errors


def check_local_path_leaks(repo_root: Path, doc_files: List[Path]) -> List[str]:
    errors: List[str] = []
    for md_path in doc_files:
        rel_doc = md_path.relative_to(repo_root).as_posix()
        text = md_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for token in FORBIDDEN_LOCAL_PATH_TOKENS:
                if token in line:
                    errors.append(
                        f"{rel_doc}:{lineno}: forbidden local path leak {token!r}"
                    )
    return errors


def run_repo_checks(repo_root: Path) -> Tuple[List[str], dict]:
    doc_files = collect_doc_files(repo_root)
    errors: List[str] = []
    errors.extend(check_readme(repo_root))
    errors.extend(check_relative_links(repo_root, doc_files))
    errors.extend(check_local_path_leaks(repo_root, doc_files))

    readme = repo_root / "README.md"
    readme_bytes = len(readme.read_bytes()) if readme.is_file() else 0
    readme_lines = (
        len(readme.read_text(encoding="utf-8").splitlines()) if readme.is_file() else 0
    )
    stats = {
        "readme_bytes": readme_bytes,
        "readme_lines": readme_lines,
        "doc_files_scanned": len(doc_files),
    }
    return errors, stats


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs").mkdir()
        (root / ".agents" / "skills" / "demo").mkdir(parents=True)
        (root / "docs" / "OK.md").write_text("# OK\n", encoding="utf-8")
        (root / "README.md").write_text(
            "# Demo\n\nSee [OK](docs/OK.md).\n\n```text\nWave 99 k_fake_kernel_name\n```\n",
            encoding="utf-8",
        )
        errs, _ = run_repo_checks(root)
        assert not errs, f"expected clean synthetic repo, got {errs}"

        # Oversized README + sprawl + long prose/table + broken link + local leak
        bad_readme = (
            "# Bad\n"
            + ("a" * (README_MAX_PROSE_LINE + 10))
            + "\n"
            + "| " + ("b" * (README_MAX_TABLE_ROW + 10)) + " |\n"
            + "Wave 15 Sprint 11 Track 3 REG:210 ACQBULK PREEXIT k_bad_kernel_fn lazy_graph_captures vs W14\n"
            + "See [Missing](docs/DOES_NOT_EXIST.md)\n"
            + f"Leak {FORBIDDEN_LOCAL_PATH_TOKENS[0]}user\n"
        )
        (root / "README.md").write_text(bad_readme, encoding="utf-8")
        errs, _ = run_repo_checks(root)
        joined = "\n".join(errs)
        for expected in (
            "prose line length",
            "table row length",
            "Wave N reference",
            "Sprint N reference",
            "Track N reference",
            "PTXAS register count",
            "PDL ACQBULK token",
            "PDL PREEXIT token",
            "Internal CUDA kernel symbol",
            "Internal graph capture field",
            "Wave-delta comparison",
            "broken relative link",
            "forbidden local path leak",
        ):
            assert expected in joined, f"missing expected diagnostic {expected!r} in:\n{joined}"

        # Size and line count budgets
        (root / "README.md").write_text("x\n" * (README_MAX_LINES + 5), encoding="utf-8")
        errs, _ = run_repo_checks(root)
        assert any("line count" in e for e in errs), f"expected line count error, got {errs}"

        (root / "README.md").write_text(
            ("a" * 100 + "\n") * 90, encoding="utf-8"
        )
        errs, _ = run_repo_checks(root)
        assert any("exceeds budget" in e and "bytes" in e for e in errs), (
            f"expected byte budget error, got {errs}"
        )

    print("test_docs_hygiene.py: self-test PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Sparkles docs hygiene.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic unit tests for the guardrail before checking the repo.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()

    errors, stats = run_repo_checks(args.repo_root.resolve())
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(
            f"test_docs_hygiene.py: FAIL ({len(errors)} issue(s), "
            f"README {stats['readme_bytes']}B/{stats['readme_lines']}L, "
            f"{stats['doc_files_scanned']} markdown files scanned)",
            file=sys.stderr,
        )
        return 1

    print(
        f"test_docs_hygiene.py: PASS "
        f"(README {stats['readme_bytes']}B/{stats['readme_lines']}L, "
        f"{stats['doc_files_scanned']} markdown files scanned, 0 broken links, 0 leaks)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
