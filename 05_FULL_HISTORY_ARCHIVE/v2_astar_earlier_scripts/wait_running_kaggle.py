#!/usr/bin/env python3
"""Zero-token waiter for already-running Kaggle kernels (reads tokens ONLY from env vars)."""
import argparse, os, subprocess, sys, time, urllib.request
from pathlib import Path


def pull_json_and_log(slug: str, tok: str, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    user, kslug = slug.split("/", 1)
    pulled = 0
    try:
        from kagglesdk import KaggleClient
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

        cli = KaggleClient(api_token=tok)
        resp = cli.kernels.kernels_api.list_kernel_session_output(
            ApiListKernelSessionOutputRequest(user_name=user, kernel_slug=kslug)
        )
        for f in (getattr(resp, "files", None) or []):
            fn = getattr(f, "file_name", "") or ""
            url = getattr(f, "url", "") or ""
            if url and (fn.endswith(".json") or fn.endswith(".log")):
                dst = Path(out_dir) / Path(fn).name
                urllib.request.urlretrieve(url, str(dst))
                print(f"  [SDK] Downloaded {dst.name} ({dst.stat().st_size:,} B)", flush=True)
                pulled += 1
        log_url = getattr(resp, "log", "") or ""
        if log_url.startswith("http"):
            dst = Path(out_dir) / f"{kslug}.log"
            urllib.request.urlretrieve(log_url, str(dst))
            print(f"  [SDK] Downloaded log {dst.name} ({dst.stat().st_size:,} B)", flush=True)
            pulled += 1
    except Exception as e:
        print(f"  [WARN] SDK selective pull failed ({e}); falling back to kaggle CLI...", flush=True)
    if pulled == 0:
        env = dict(os.environ, KAGGLE_API_TOKEN=tok)
        subprocess.run(["kaggle", "kernels", "output", slug, "-p", out_dir], env=env, check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", action="append", required=True, help="NAME|SLUG|ENV_VAR|OUT_DIR")
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--max-sec", type=int, default=28800)
    args = ap.parse_args()

    jobs = []
    for spec in args.job:
        name, slug, env_var, out_dir = spec.split("|", 3)
        tok = os.environ.get(env_var, "")
        if not tok:
            raise RuntimeError(f"Missing env var {env_var} for {name}")
        jobs.append((name, slug, tok, out_dir))

    t0 = time.time()
    while time.time() - t0 < args.max_sec:
        for name, slug, tok, out_dir in jobs:
            env = dict(os.environ, KAGGLE_API_TOKEN=tok)
            r = subprocess.run(["kaggle", "kernels", "status", slug], env=env, capture_output=True, text=True)
            out = (r.stdout + " " + r.stderr).strip()
            if any(k in out for k in ("COMPLETE", "ERROR", "CANCELLED")):
                print(f"[{time.strftime('%H:%M:%S')}] {name} FINISHED: {out}", flush=True)
                pull_json_and_log(slug, tok, out_dir)
                print(f"DONE_JOB={name}", flush=True)
                return
        time.sleep(args.poll_sec)
    print("TIMEOUT waiting for jobs", flush=True)
    sys.exit(2)


if __name__ == "__main__":
    main()
