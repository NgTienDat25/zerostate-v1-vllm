#!/usr/bin/env python3
"""Check status & download outputs of `khiphmminhxxx/radixdelta-qwen35-gate1-t4x2` using KAGGLE_API_TOKEN (never touches ~/.kaggle/kaggle.json)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SLUG = "khiphmminhxxx/radixdelta-qwen35-gate1-t4x2"
DEFAULT_TOKEN = ""
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "kaggle_t4x2"


def main() -> int:
    env = os.environ.copy()
    env.setdefault("KAGGLE_API_TOKEN", DEFAULT_TOKEN)

    st = subprocess.run(["kaggle", "kernels", "status", SLUG], env=env, capture_output=True, text=True)
    print(st.stdout.strip(), st.stderr.strip())

    if "COMPLETE" in st.stdout.upper() or "--force" in sys.argv:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        dl = subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", str(OUT_DIR)], env=env, capture_output=True, text=True)
        print(dl.stdout.strip())
        if dl.stderr:
            print("STDERR:", dl.stderr.strip())
        print(f"Downloaded files in {OUT_DIR}:")
        for p in sorted(OUT_DIR.glob("*")):
            print(f"  - {p.name} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
