#!/usr/bin/env python3
"""
Zero-token-burn Kaggle kernel watcher for RadixDelta.
- Authenticates ONLY via KAGGLE_API_TOKEN env var (never touches ~/.kaggle/kaggle.json).
- Polls `kaggle kernels status <slug>` every --poll-sec (default 90s).
- Exits cleanly to wake the caller ONLY on:
    * COMPLETE (code 0) -> auto-downloads all outputs to --out-dir
    * ERROR / CANCELLED (code 1) -> auto-downloads logs/partial JSON to --out-dir
    * QUEUED > --max-queued-min (default 60 min) (code 2)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_TOKEN = ""


def ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def get_status(slug: str, env: dict[str, str]) -> tuple[int, str]:
    res = subprocess.run(
        ["kaggle", "kernels", "status", slug],
        env=env,
        capture_output=True,
        text=True,
    )
    return res.returncode, (res.stdout + " " + res.stderr).strip()


def pull_outputs(slug: str, out_dir: Path, env: dict[str, str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["kaggle", "kernels", "output", slug, "-p", str(out_dir)],
        env=env,
        capture_output=True,
        text=True,
    )
    print(f"[{ts()}] Pull stdout: {res.stdout.strip()}", flush=True)
    if res.stderr.strip():
        print(f"[{ts()}] Pull stderr: {res.stderr.strip()}", flush=True)
    print(f"[{ts()}] Files in {out_dir}:", flush=True)
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            print(f"  - {p.name} ({p.stat().st_size:,} bytes)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--token", default=None)
    ap.add_argument("--poll-sec", type=int, default=90)
    ap.add_argument("--initial-delay", type=int, default=15)
    ap.add_argument("--max-queued-min", type=int, default=60)
    ap.add_argument("--max-total-min", type=int, default=300)
    args = ap.parse_args()

    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = args.token or env.get("KAGGLE_API_TOKEN", DEFAULT_TOKEN)
    out_dir = Path(args.out_dir)

    t0 = time.monotonic()
    queued_since: float | None = None
    last_state = ""

    print(f"[{ts()}] Watching Kaggle kernel {args.slug} (initial_delay={args.initial_delay}s, poll={args.poll_sec}s, max_queued={args.max_queued_min}m)...", flush=True)
    if args.initial_delay > 0:
        time.sleep(args.initial_delay)

    while True:
        rc, raw = get_status(args.slug, env)
        upper = raw.upper()
        elapsed_m = (time.monotonic() - t0) / 60.0

        # Ignore transient local network/DNS/CLI failures and retry after poll_sec
        if rc != 0 or "KERNELWORKERSTATUS." not in upper:
            print(f"[{ts()}] Transient poll error (rc={rc}, {elapsed_m:.1f}m): {raw[:180].replace(chr(10), ' ')} -> retrying...", flush=True)
            if elapsed_m >= args.max_total_min:
                return 3
            time.sleep(args.poll_sec)
            continue

        if "KERNELWORKERSTATUS.COMPLETE" in upper:
            print(f"[{ts()}] COMPLETE after {elapsed_m:.1f} min! Raw: {raw}", flush=True)
            pull_outputs(args.slug, out_dir, env)
            return 0

        if "KERNELWORKERSTATUS.ERROR" in upper or "KERNELWORKERSTATUS.CANCEL" in upper:
            print(f"[{ts()}] FAILED ({raw}) after {elapsed_m:.1f} min! Pulling forensic logs...", flush=True)
            pull_outputs(args.slug, out_dir, env)
            return 1

        if "KERNELWORKERSTATUS.QUEUED" in upper:
            if queued_since is None:
                queued_since = time.monotonic()
            q_min = (time.monotonic() - queued_since) / 60.0
            state = "QUEUED"
            if state != last_state or int(q_min) % 10 == 0:
                print(f"[{ts()}] Status: QUEUED ({q_min:.1f} min queued / {elapsed_m:.1f} min total)", flush=True)
            if q_min >= args.max_queued_min:
                print(f"[{ts()}] ABORT: Stuck in QUEUED for {q_min:.1f} min (>= {args.max_queued_min} min).", flush=True)
                return 2
        else:
            queued_since = None
            state = "RUNNING" if "KERNELWORKERSTATUS.RUNNING" in upper else raw[:60]
            if state != last_state:
                print(f"[{ts()}] Status changed -> {raw} ({elapsed_m:.1f} min elapsed)", flush=True)

        last_state = state

        if elapsed_m >= args.max_total_min:
            print(f"[{ts()}] ABORT: Exceeded max_total_min={args.max_total_min} min. Last: {raw}", flush=True)
            return 3

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    raise SystemExit(main())
