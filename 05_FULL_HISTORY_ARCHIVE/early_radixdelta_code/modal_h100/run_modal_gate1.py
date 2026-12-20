#!/usr/bin/env python3
"""
1-Command Modal H100 / A100 Gate-1 Launcher for RadixDelta (~$0.50-$0.80, ~8-12 min on 1x H100).

DO NOT RUN AUTOMATICALLY OVERNIGHT (requires explicit user confirmation to spend cloud credits).
Ready for tomorrow morning:
  - Dry-run syntax/import verification (local, $0.00):
      python d:/anti/radixdelta/modal_h100/run_modal_gate1.py --dry-run
  - Live 1-command H100 Gate-1 execution (tomorrow morning, ~$0.60):
      modal run d:/anti/radixdelta/modal_h100/run_modal_gate1.py --gpu h100
  - Or on A100-80GB (~$0.40):
      modal run d:/anti/radixdelta/modal_h100/run_modal_gate1.py --gpu a100
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent


def local_dry_run_check() -> int:
    """Zero-cost local AST + Modal definition validation (NO cloud calls, $0.00)."""
    files = [
        HERE / "triton_kernels.py",
        HERE / "bench_gate1_h100.py",
        HERE / "run_modal_gate1.py",
    ]
    for fp in files:
        src = fp.read_text(encoding="utf-8")
        ast.parse(src, filename=str(fp))
        print(f"[DRY-RUN AST OK] {fp.name} ({len(src.splitlines())} lines)")

    # Verify triton_kernels imports cleanly even without CUDA/Triton locally
    sys.path.insert(0, str(HERE))
    import triton_kernels  # noqa: F401
    print(f"[DRY-RUN IMPORT OK] triton_kernels (HAS_TRITON={triton_kernels.HAS_TRITON})")

    import modal
    print(f"[DRY-RUN MODAL SDK OK] modal=={modal.__version__}")
    print("\nReady for tomorrow morning (1-command H100 Gate-1):")
    print("  modal run d:/anti/radixdelta/modal_h100/run_modal_gate1.py --gpu h100")
    return 0


if "--dry-run" in sys.argv:
    raise SystemExit(local_dry_run_check())

import modal

APP_NAME = "radixdelta-gate1-triton-h100"
app = modal.App(APP_NAME)
res_vol = modal.Volume.from_name("radixdelta-gate1-results", create_if_missing=True)

h100_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "triton>=3.2.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
    )
    .add_local_dir(str(HERE), "/workspace/modal_h100", copy=True, ignore=["__pycache__", "*.pyc"])
)


@app.function(
    image=h100_image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol/results": res_vol},
)
def run_gate1_on_h100() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/workspace/modal_h100")
    from bench_gate1_h100 import run_h100_gate1_suite

    t0 = time.perf_counter()
    res = run_h100_gate1_suite()
    res["wall_sec"] = round(time.perf_counter() - t0, 2)
    out_p = Path("/vol/results/gate1_h100_kernel_results.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res_vol.commit()
    return res


@app.function(
    image=h100_image,
    gpu="A100-80GB",
    timeout=1800,
    volumes={"/vol/results": res_vol},
)
def run_gate1_on_a100() -> Dict[str, Any]:
    import sys
    sys.path.insert(0, "/workspace/modal_h100")
    from bench_gate1_h100 import run_h100_gate1_suite

    t0 = time.perf_counter()
    res = run_h100_gate1_suite()
    res["wall_sec"] = round(time.perf_counter() - t0, 2)
    out_p = Path("/vol/results/gate1_a100_kernel_results.json")
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res_vol.commit()
    return res


@app.local_entrypoint()
def main(gpu: str = "h100") -> None:
    gpu_l = gpu.strip().lower()
    if gpu_l == "h100":
        res = run_gate1_on_h100.remote()
    elif gpu_l == "a100":
        res = run_gate1_on_a100.remote()
    else:
        raise ValueError(f"Unsupported --gpu={gpu!r}; use 'h100' or 'a100'.")

    local_out = HERE.parent / "results" / f"gate1_{gpu_l}_kernel_results.json"
    local_out.parent.mkdir(parents=True, exist_ok=True)
    local_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Gate-1 {gpu_l.upper()} Complete] Wall={res['wall_sec']}s | Saved -> {local_out}")
