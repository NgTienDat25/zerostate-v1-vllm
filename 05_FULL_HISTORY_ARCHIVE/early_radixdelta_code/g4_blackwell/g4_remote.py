#!/usr/bin/env python3
"""
Exclusive G4-Only Blackwell 96GB Remote Executor for RadixDelta.
STRICT RULES:
  - Filters ONLY `runtimeSpec["accelerator"] == "G4"` (NEVER touches A100/T4).
  - NEVER calls `stop --all`.
  - Uses `timeout=0` for long GPU runs and ALWAYS shuts down its own spawned kernel in `finally:`.
  - Invoke using `C:\\Users\\TienDat\\AppData\\Roaming\\uv\\tools\\google-colab-cli\\Scripts\\python.exe`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests
from colab_cli.auth import get_credentials
from colab_cli.runtime import ColabRuntime

BASE = "https://colaboratory.googleapis.com"


def get_g4_runtime(session: Any) -> Dict[str, Any]:
    r = session.get(f"{BASE}/v1beta/runtimes", headers={"Accept": "application/json"}, timeout=20)
    r.raise_for_status()
    rts = r.json().get("runtimes", [])
    g4s = [rt for rt in rts if rt.get("runtimeSpec", {}).get("accelerator", "").upper() == "G4"]
    if not g4s:
        raise RuntimeError("No active G4 runtime found! (Refusing to touch A100/T4.)")
    return g4s[0]


def upload_file(url: str, token: str, local_path: str, remote_path: str) -> None:
    content = Path(local_path).read_bytes()
    b64 = base64.b64encode(content).decode("ascii")
    r_path = remote_path.lstrip("/")
    # Ensure parent directories exist on remote Jupyter server
    parts = r_path.split("/")
    if len(parts) > 1:
        cur = ""
        for p in parts[:-1]:
            cur = f"{cur}/{p}" if cur else p
            requests.put(
                f"{url.rstrip('/')}/api/contents/{cur}",
                params={"authuser": "0", "colab-runtime-proxy-token": token},
                headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
                json={"type": "directory"},
                timeout=(30, 60),
            )
    api_url = f"{url.rstrip('/')}/api/contents/{r_path}"
    payload = {
        "name": parts[-1],
        "path": r_path,
        "type": "file",
        "format": "base64",
        "content": b64,
        "chunk": 1,
    }
    resp = requests.put(
        api_url,
        params={"authuser": "0", "colab-runtime-proxy-token": token},
        headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
        json=payload,
        timeout=(30, 300),
    )
    resp.raise_for_status()
    print(f"[G4 Upload OK] {local_path} -> /content/{r_path} ({len(content):,} bytes)", flush=True)


def download_file(url: str, token: str, remote_path: str, local_path: str) -> None:
    r_path = remote_path.lstrip("/")
    api_url = f"{url.rstrip('/')}/api/contents/{r_path}"
    resp = requests.get(
        api_url,
        params={"authuser": "0", "colab-runtime-proxy-token": token, "content": "1"},
        headers={"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token},
        timeout=(30, 300),
    )
    resp.raise_for_status()
    data = resp.json()
    content = data.get("content", "")
    fmt = data.get("format")
    if fmt == "base64":
        raw = base64.b64decode(content)
    elif fmt == "json":
        raw = json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")
    else:
        raw = str(content).encode("utf-8")
    lp = Path(local_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_bytes(raw)
    print(f"[G4 Download OK] /content/{r_path} -> {local_path} ({len(raw):,} bytes)", flush=True)


def run_code_on_g4(code: str, log_file: str | None = None) -> int:
    s = get_credentials()
    rt_info = get_g4_runtime(s)
    conn = rt_info["connectionInfo"]
    url, tok = conn["url"], conn["token"]
    print(f"[G4 Connect] runtime={rt_info['name']} | acc={rt_info['runtimeSpec']['accelerator']}", flush=True)

    rt = ColabRuntime(url=url, token=tok)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_file, "w", encoding="utf-8") if log_file else None
    had_error = False

    def on_out(o: Dict[str, Any]) -> None:
        nonlocal had_error
        otype = o.get("output_type")
        if otype == "stream":
            txt = o.get("text", "")
            sys.stdout.write(txt)
            sys.stdout.flush()
            if log_fp:
                log_fp.write(txt)
                log_fp.flush()
        elif otype == "error":
            had_error = True
            tb = "\n".join(o.get("traceback", []))
            msg = f"\n[REMOTE ERROR] {o.get('ename')}: {o.get('evalue')}\n{tb}\n"
            sys.stderr.write(msg)
            sys.stderr.flush()
            if log_fp:
                log_fp.write(msg)
                log_fp.flush()

    t0 = time.perf_counter()
    try:
        rt.execute_code(code, allow_stdin=False, output_hook=on_out, timeout=0)
    finally:
        try:
            rt.stop(shutdown_kernel=True)
            print(f"\n[G4 Kernel Closed Cleanly] elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        except Exception as e:
            print(f"\n[G4 Kernel Close Warn] {e}", file=sys.stderr, flush=True)
        if log_fp:
            log_fp.close()
    return 1 if had_error else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pu = sub.add_parser("upload")
    pu.add_argument("local_path")
    pu.add_argument("remote_path")

    pd = sub.add_parser("download")
    pd.add_argument("remote_path")
    pd.add_argument("local_path")

    pr = sub.add_parser("run-py")
    pr.add_argument("--code", default=None)
    pr.add_argument("--file", default=None)
    pr.add_argument("--log", default=None)

    args = ap.parse_args()
    if args.cmd == "upload":
        s = get_credentials()
        rt_info = get_g4_runtime(s)
        conn = rt_info["connectionInfo"]
        upload_file(conn["url"], conn["token"], args.local_path, args.remote_path)
    elif args.cmd == "download":
        s = get_credentials()
        rt_info = get_g4_runtime(s)
        conn = rt_info["connectionInfo"]
        download_file(conn["url"], conn["token"], args.remote_path, args.local_path)
    elif args.cmd == "run-py":
        code = Path(args.file).read_text(encoding="utf-8") if args.file else args.code
        if not code:
            raise ValueError("Provide --code or --file")
        raise SystemExit(run_code_on_g4(code, log_file=args.log))


if __name__ == "__main__":
    main()
