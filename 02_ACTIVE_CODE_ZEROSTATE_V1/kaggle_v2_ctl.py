#!/usr/bin/env python3
"""
Leak-free Kaggle 2xT4 Controller for RadixDelta / Helmholtz-PIC V2 A* Phase 3.
Hard Infrastructure & Security Guarantees:
1. Auth EXCLUSIVELY via KAGGLE_API_TOKEN env var (NEVER writes token to disk or ~/.kaggle/kaggle.json).
2. Strictly enforces:
   - kernel_type = "notebook" (.ipynb)
   - machine_shape = "Gpu"
   - enable_gpu = True
   - enable_internet = True
   - keywords = ["gpu"]
   - dataset_sources = []
   - is_private = True
3. Enforces 2xT4 assertion in first executable cell of every pushed notebook.
4. Enforces 5-MINUTE QUEUED RULE: if QUEUED >= 300s, IMMEDIATELY cancels/deletes via
   kagglesdk ApiDeleteKernelRequest and exits with code 42 so hot-spare swap can run <20s.
5. Zero-token background watcher (sleeps --poll-sec, auto-pulls outputs on COMPLETE/ERROR).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List


REQUIRED_ASSERT = 'assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"'


def ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def get_token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN env var is missing! Pass strictly via environment variable.")
    return tok


def make_notebook(py_path: Path, nb_path: Path, pip_cmd: str = "", extra_files: List[Path] | None = None) -> None:
    src = py_path.read_text(encoding="utf-8")
    if "KGAT_" in src:
        raise RuntimeError(f"SECURITY VIOLATION: KGAT_ token detected in {py_path}!")
    if REQUIRED_ASSERT not in src:
        raise RuntimeError(f"INFRA VIOLATION: Missing required 2xT4 assertion in {py_path}!")
    extra_blobs = []
    for ef in (extra_files or []):
        ep = Path(ef).resolve()
        esrc = ep.read_text(encoding="utf-8")
        if "KGAT_" in esrc:
            raise RuntimeError(f"SECURITY VIOLATION: KGAT_ token detected in {ep}!")
        extra_blobs.append((ep.name, esrc))

    cells = []
    # Cell 1: Mandatory 2xT4 assertion FIRST line + environment check
    c1_lines = [
        "import os, sys, subprocess, torch\n",
        f'{REQUIRED_ASSERT}\n',
        'print("2xT4 VERIFIED:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)\n',
    ]
    if pip_cmd.strip():
        c1_lines.append(f'subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U"] + {pip_cmd.split()!r})\n')
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": c1_lines,
    })

    # Cell 2: Main experiment code written cleanly to /kaggle/working/run_exp.py and executed with unbuffered stdout
    # (Using script file enables clean multiprocessing 2xDP across GPU0 and GPU1 on Kaggle!)
    c2_lines = [
        "import pathlib, subprocess, sys\n",
    ]
    for ename, esrc in extra_blobs:
        c2_lines.append(f"pathlib.Path('/kaggle/working/{ename}').write_text({esrc!r}, encoding='utf-8')\n")
    c2_lines.extend([
        f"SCRIPT_SRC = {src!r}\n",
        'pathlib.Path("/kaggle/working/run_exp.py").write_text(SCRIPT_SRC, encoding="utf-8")\n',
        'rc = subprocess.call([sys.executable, "-u", "/kaggle/working/run_exp.py"])\n',
        'if rc != 0:\n',
        '    raise RuntimeError(f"Experiment exited with code {rc}")\n',
    ])
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": c2_lines,
    })

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


def write_metadata(stage_dir: Path, username: str, slug: str, title: str, nb_filename: str) -> None:
    meta = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": nb_filename,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "Gpu",
        "keywords": ["gpu"],
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def cancel_kernel_api(username: str, slug: str, token: str) -> str:
    """Cancels/deletes stuck kernel via official kagglesdk ApiDeleteKernelRequest."""
    try:
        from kagglesdk import KaggleClient
        from kagglesdk.kernels.types.kernels_api_service import ApiDeleteKernelRequest

        req = ApiDeleteKernelRequest()
        req.user_name = username
        req.kernel_slug = slug
        with KaggleClient(api_token=token) as client:
            resp = client.kernels.kernels_api_client.delete_kernel(req)
        return f"ApiDeleteKernelRequest OK: {resp}"
    except Exception as e:
        return f"ApiDeleteKernelRequest ERROR: {e}"


def get_status(full_slug: str, env: dict) -> tuple[int, str]:
    res = subprocess.run(["kaggle", "kernels", "status", full_slug], env=env, capture_output=True, text=True)
    return res.returncode, (res.stdout + " " + res.stderr).strip()


def pull_outputs(full_slug: str, out_dir: Path, env: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["kaggle", "kernels", "output", full_slug, "-p", str(out_dir)], env=env, capture_output=True, text=True)
    print(f"[{ts()}] Pull stdout: {res.stdout.strip()}", flush=True)
    if res.stderr.strip():
        print(f"[{ts()}] Pull stderr: {res.stderr.strip()}", flush=True)
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            print(f"  - {p.name} ({p.stat().st_size:,} bytes)", flush=True)


def push_and_watch(args) -> int:
    token = get_token()
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token

    py_path = Path(args.script).resolve()
    stage_dir = Path(args.stage_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    stage_dir.mkdir(parents=True, exist_ok=True)
    nb_name = f"{args.slug}.ipynb"
    nb_path = stage_dir / nb_name

    extra_files = [Path(x.strip()) for x in getattr(args, "extra_files", "").split(",") if x.strip()]
    make_notebook(py_path, nb_path, pip_cmd=args.pip, extra_files=extra_files)
    write_metadata(stage_dir, args.username, args.slug, args.title, nb_name)

    full_slug = f"{args.username}/{args.slug}"
    actual_user, actual_slug = args.username, args.slug
    print(f"[{ts()}] Pushing {full_slug} from {stage_dir}...", flush=True)
    pr = subprocess.run(["kaggle", "kernels", "push", "-p", str(stage_dir)], env=env, capture_output=True, text=True)
    push_text = (pr.stdout + "\n" + pr.stderr).strip()
    print(f"[{ts()}] Push rc={pr.returncode} | {push_text}", flush=True)
    if pr.returncode != 0 or "push error:" in push_text.lower() or "maximum batch gpu" in push_text.lower():
        return 42 if "maximum batch gpu" in push_text.lower() else 10

    # Parse ACTUAL Kaggle slug directly from push URL (e.g. https://www.kaggle.com/code/user/real-slug)
    m_url = re.search(r"kaggle\.com/code/([^/\s]+)/([^/\s]+)", push_text)
    if m_url:
        actual_user, actual_slug = m_url.group(1).strip(), m_url.group(2).strip().rstrip(".,)")
        full_slug = f"{actual_user}/{actual_slug}"
        print(f"[{ts()}] Locked actual pushed slug -> {full_slug}", flush=True)

    t0 = time.monotonic()
    queued_since = None
    last_state = ""
    consec_perm_err = 0
    if args.initial_delay > 0:
        time.sleep(args.initial_delay)

    while True:
        rc, raw = get_status(full_slug, env)
        upper = raw.upper()
        elapsed_s = time.monotonic() - t0

        if rc != 0 or "KERNELWORKERSTATUS." not in upper:
            print(f"[{ts()}] Poll error (rc={rc}, {elapsed_s/60:.1f}m): {raw[:220]}", flush=True)
            if "PERMISSION" in upper or "NOT FOUND" in upper or "403" in upper or "404" in upper:
                consec_perm_err += 1
                if consec_perm_err >= 3:
                    print(f"[{ts()}] FATAL: 3 consecutive permission/404 errors on {full_slug} — aborting watcher!", flush=True)
                    return 11
            if elapsed_s >= args.max_total_sec:
                return 3
            time.sleep(args.poll_sec)
            continue
        consec_perm_err = 0

        if "KERNELWORKERSTATUS.COMPLETE" in upper:
            print(f"[{ts()}] COMPLETE in {elapsed_s/60:.1f} min! {raw}", flush=True)
            pull_outputs(full_slug, out_dir, env)
            return 0

        if "KERNELWORKERSTATUS.ERROR" in upper or "KERNELWORKERSTATUS.CANCEL" in upper:
            print(f"[{ts()}] FAILED ({raw}) in {elapsed_s/60:.1f} min! Pulling forensic logs...", flush=True)
            pull_outputs(full_slug, out_dir, env)
            return 1

        if "KERNELWORKERSTATUS.QUEUED" in upper:
            if queued_since is None:
                queued_since = time.monotonic()
            q_sec = time.monotonic() - queued_since
            if last_state != "QUEUED" or int(q_sec) % 60 < args.poll_sec:
                print(f"[{ts()}] QUEUED ({q_sec:.0f}s / {args.max_queued_sec}s limit)", flush=True)
            last_state = "QUEUED"
            if q_sec >= args.max_queued_sec:
                print(f"[{ts()}] 5-MIN QUEUED RULE TRIGGERED ({q_sec:.0f}s >= {args.max_queued_sec}s)! Cancelling {full_slug} via ApiDeleteKernelRequest...", flush=True)
                msg = cancel_kernel_api(actual_user, actual_slug, token)
                print(f"[{ts()}] {msg}", flush=True)
                return 42
        else:
            queued_since = None
            state = "RUNNING" if "KERNELWORKERSTATUS.RUNNING" in upper else raw[:60]
            if state != last_state:
                print(f"[{ts()}] Status -> {raw} ({elapsed_s/60:.1f}m elapsed)", flush=True)
            last_state = state

        if elapsed_s >= args.max_total_sec:
            print(f"[{ts()}] Max total runtime exceeded ({elapsed_s/60:.1f}m). Pulling partial...", flush=True)
            pull_outputs(full_slug, out_dir, env)
            return 3

        time.sleep(args.poll_sec)


def _load_registry_tokens(reg_path: str) -> dict[str, str]:
    raw = json.loads(Path(reg_path).read_text(encoding="utf-8"))
    entries = raw if isinstance(raw, list) else list(raw.values())
    out: dict[str, str] = {}
    for e in entries:
        if isinstance(e, dict) and e.get("username") and e.get("token"):
            out[str(e["username"]).strip()] = str(e["token"]).strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run")
    p.add_argument("--username", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--script", required=True)
    p.add_argument("--stage-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pip", default="transformers accelerate rouge-score huggingface_hub scipy")
    p.add_argument("--extra-files", default="", help="Comma-separated extra local .py files placed into /kaggle/working/")
    p.add_argument("--registry", default="", help="Optional local JSON registry to load token in-memory (NEVER printed!)")
    p.add_argument("--poll-sec", type=int, default=30)
    p.add_argument("--initial-delay", type=int, default=15)
    p.add_argument("--max-queued-sec", type=int, default=300)
    p.add_argument("--max-total-sec", type=int, default=14400)

    c = sub.add_parser("cancel")
    c.add_argument("--username", required=True)
    c.add_argument("--slug", required=True)
    c.add_argument("--registry", default="")

    r = sub.add_parser("rotate")
    r.add_argument("--users", required=True, help="Comma-separated usernames matching --registry or KAGGLE_TOKEN_1..N")
    r.add_argument("--slug", required=True)
    r.add_argument("--title", required=True)
    r.add_argument("--script", required=True)
    r.add_argument("--stage-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--pip", default="transformers accelerate rouge-score huggingface_hub scipy")
    r.add_argument("--extra-files", default="", help="Comma-separated extra local .py files placed into /kaggle/working/")
    r.add_argument("--registry", default="", help="Optional local JSON registry to load tokens in-memory (NEVER printed!)")
    r.add_argument("--poll-sec", type=int, default=30)
    r.add_argument("--initial-delay", type=int, default=15)
    r.add_argument("--max-queued-sec", type=int, default=300)
    r.add_argument("--max-total-sec", type=int, default=14400)
    r.add_argument("--max-attempts", type=int, default=8)
    r.add_argument("--cooldown-sec", type=int, default=180)

    args = ap.parse_args()
    reg_map = _load_registry_tokens(args.registry) if getattr(args, "registry", "") else {}
    if args.cmd == "run":
        if reg_map and not os.environ.get("KAGGLE_API_TOKEN"):
            if args.username not in reg_map:
                raise RuntimeError(f"Username {args.username} not found in registry!")
            os.environ["KAGGLE_API_TOKEN"] = reg_map[args.username]
        return push_and_watch(args)
    if args.cmd == "cancel":
        if reg_map and not os.environ.get("KAGGLE_API_TOKEN"):
            if args.username not in reg_map:
                raise RuntimeError(f"Username {args.username} not found in registry!")
            os.environ["KAGGLE_API_TOKEN"] = reg_map[args.username]
        print(cancel_kernel_api(args.username, args.slug, get_token()), flush=True)
        return 0
    if args.cmd == "rotate":
        users = [u.strip() for u in args.users.split(",") if u.strip()]
        tokens = []
        for idx, u in enumerate(users, start=1):
            tk = reg_map.get(u, "") if reg_map else os.environ.get(f"KAGGLE_TOKEN_{idx}", "").strip()
            if not tk:
                raise RuntimeError(f"Missing token for user {u} (idx={idx})")
            tokens.append(tk)
        base_stage = Path(args.stage_dir)
        for att in range(args.max_attempts):
            ui = att % len(users)
            os.environ["KAGGLE_API_TOKEN"] = tokens[ui]
            args.username = users[ui]
            args.stage_dir = str(base_stage / f"u_{users[ui]}")
            print(f"[{ts()}] === ROTATE ATTEMPT {att+1}/{args.max_attempts} on {users[ui]} ===", flush=True)
            rc = push_and_watch(args)
            if rc != 42:
                return rc
            if att + 1 < args.max_attempts:
                print(f"[{ts()}] Cooling down {args.cooldown_sec}s before next account...", flush=True)
                time.sleep(args.cooldown_sec)
        print(f"[{ts()}] Exhausted {args.max_attempts} rotate attempts due to Kaggle 2xT4 queue.", flush=True)
        return 42
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
