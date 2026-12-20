#!/usr/bin/env python3
"""3-minute X-ray diagnostic of vLLM 0.35.0 initialize_kv_cache, create_kv_cache_views, and CUDA_LAUNCH_BLOCKING=1 for R3D-Part1."""
from __future__ import annotations
import importlib, inspect, json, os, subprocess, sys, time
from pathlib import Path

import torch
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

# Reuse R3D-P1's exact isolated installer + patch writer from local copy embedded cleanly
R3D_SRC = Path("/kaggle/working/r3d_p1_copy.py")
# Instead, self-contained fast vllm 0.35.0 install into /tmp/vllm_v1_pkg
VLLM_TMP = Path("/tmp/vllm_v1_pkg")
VLLM_TMP.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env["PYTHONPATH"] = str(VLLM_TMP) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
env["VLLM_USE_V1"] = "1"
env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

pkgs = [
    "vllm", "apache-tvm-ffi", "blake3", "cachetools", "cbor2", "cloudpickle",
    "compressed-tensors", "depyf", "diskcache", "einops", "fastapi", "gguf",
    "ijson", "lark", "llguidance", "lm-format-enforcer", "loguru", "mistral-common",
    "msgspec", "ninja", "numba", "openai", "outlines-core", "partial-json-parser",
    "prometheus-fastapi-instrumentator", "py-cpuinfo", "pybase64", "pycountry",
    "pydantic-extra-types", "python-json-logger", "ray", "setproctitle", "tiktoken",
    "watchfiles", "xgrammar",
]
print("[DIAG] Installing vLLM 0.35.0 into /tmp/vllm_v1_pkg (--no-deps)...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP)] + pkgs, check=False)
sys.path.insert(0, str(VLLM_TMP))

out = {}
targets = [
    ("vllm.v1.kv_cache_interface", "create_kv_cache_views"),
    ("vllm.v1.kv_cache_interface", "MambaSpec"),
    ("vllm.v1.core.kv_cache_planning", "get_kv_cache_config_from_groups"),
    ("vllm.v1.core.kv_cache_planning", "get_kv_cache_configs"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
    ("vllm.v1.attention.backends.mamba2_attn", "Mamba2AttentionMetadataBuilder"),
    ("vllm.v1.core.single_type_kv_cache_manager", "MambaManager"),
]
for mod_name, sym in targets:
    try:
        m = importlib.import_module(mod_name)
        obj = getattr(m, sym)
        if sym == "GPUModelRunner":
            for meth in ("initialize_kv_cache", "_allocate_kv_cache_tensors", "initialize_kv_cache_tensors", "_initialize_kv_cache_tensors"):
                if hasattr(obj, meth):
                    out[f"{mod_name}.{sym}.{meth}"] = inspect.getsource(getattr(obj, meth))
            out[f"{mod_name}.{sym}._kv_methods"] = [k for k in dir(obj) if "kv" in k.lower() or "cache" in k.lower() or "mamba" in k.lower()]
        elif sym in ("Mamba2AttentionMetadataBuilder", "MambaManager"):
            for meth in ("__init__", "build", "allocate_new_blocks", "get_num_blocks_to_allocate"):
                if hasattr(obj, meth):
                    out[f"{mod_name}.{sym}.{meth}"] = inspect.getsource(getattr(obj, meth))
        else:
            out[f"{mod_name}.{sym}"] = inspect.getsource(obj)
    except Exception as e:
        out[f"{mod_name}.{sym}"] = f"ERR: {type(e).__name__}: {e}"

# Also dump all modules under vllm/v1/worker/gpu/ that mention create_kv_cache_views or kv_cache_tensors
hits = {}
gpu_dir = VLLM_TMP / "vllm" / "v1" / "worker"
for pyf in sorted(gpu_dir.rglob("*.py")):
    txt = pyf.read_text(encoding="utf-8", errors="replace")
    if "create_kv_cache_views" in txt or "kv_cache_tensors" in txt:
        lines = txt.splitlines()
        snips = []
        for idx, ln in enumerate(lines):
            if "create_kv_cache_views" in ln or "kv_cache_tensors" in ln or "bind_kv_cache" in ln:
                s0, e0 = max(0, idx - 5), min(len(lines), idx + 15)
                snips.append(f"--- L{s0+1}..L{e0} ---\n" + "\n".join(lines[s0:e0]))
        hits[str(pyf.relative_to(VLLM_TMP))] = snips[:8]
out["worker_kv_tensor_sites"] = hits

Path("/kaggle/working/vllm035_xray.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"[DIAG] Wrote /kaggle/working/vllm035_xray.json ({Path('/kaggle/working/vllm035_xray.json').stat().st_size:,} bytes)", flush=True)
