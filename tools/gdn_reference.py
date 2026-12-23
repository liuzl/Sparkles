"""Materialize the pinned compatibility kernels from the fork's Git history."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys

BASE = "4c3031e90d49a428c7f513ab43e333e9befb5bc9"
ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "decode": "e7732296fce51efc8317cff824375a6c42adf34012bd881d0cf864d96448b08c",
    "qsa": "aa682f69c06e25b2e58c35cb3e0e9690064796ccd12c882c85cbd43eec213677",
    "prefill_hc": "1c72373901940609b4b6aceefaedabcb5d4a7364c64099ebf70bde2fcf5c7dc6",
    "gdn_ple": "0116c3fc49817a2fde6de49003600fca29cb2a817ce6ce1e5b7bc430e912bd99",
}


def read(path):
    return subprocess.check_output(["git", "show", f"{BASE}:src/{path}"], cwd=ROOT)


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "core").mkdir(exist_ok=True)
    for name in ("qwen4_common.cuh", "q4gb10_format.h", "qwen4_kernels.h"):
        (dest / name).write_bytes(read("models/qwen4/" + name))
    common = "core/sm121_primitives.cuh"
    (dest / common).write_bytes(read(common))
    for stem, expected in EXPECTED.items():
        name = f"kernels_{stem}.cu"
        source = read("models/qwen4/" + name).decode()
        names = sorted(set(re.findall(r"\blaunch_\w+(?=\s*\()", source)))
        macros = "".join(f"#define {n} parity_{n}\n" for n in names)
        result = (macros + source).encode()
        if hashlib.sha256(result).hexdigest() != expected:
            raise ValueError("unexpected compatibility source: " + name)
        (dest / name).write_bytes(result)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
