#!/usr/bin/env python3
"""2.5-minute CUDA_LAUNCH_BLOCKING=1 live smoke probe for vLLM 0.35.0 block_size=16 patch on granite-4.0-h-1b."""
from __future__ import annotations
import importlib, inspect, json, os, subprocess, sys, time
from pathlib import Path
import torch

assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

VLLM_TMP = Path("/tmp/vllm_v1_pkg")
VLLM_TMP.mkdir(parents=True, exist_ok=True)
pkgs = [
    "vllm", "apache-tvm-ffi", "blake3", "cachetools", "cbor2", "cloudpickle",
    "compressed-tensors", "depyf", "diskcache", "einops", "fastapi", "gguf",
    "ijson", "lark", "llguidance", "lm-format-enforcer", "loguru", "mistral-common",
    "msgspec", "ninja", "numba", "openai", "outlines-core", "partial-json-parser",
    "prometheus-fastapi-instrumentator", "py-cpuinfo", "pybase64", "pycountry",
    "pydantic-extra-types", "python-json-logger", "ray", "setproctitle", "tiktoken",
    "watchfiles", "xgrammar",
]
print("[PROBE] Installing vLLM into /tmp/vllm_v1_pkg...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP)] + pkgs, check=False)

# Copy exact ZEROSTATE_BLOCK16_PATCH_SRC from r3d_p1_live_vllm_block16.py (embedded below via loader)
sys.path.insert(0, str(VLLM_TMP))

# Dump _compute_common_metadata and KVCacheConfig.num_blocks_of first!
xray = {}
try:
    import vllm.v1.attention.backends.mamba2_attn as m2
    xray["Mamba2._compute_common_metadata"] = inspect.getsource(m2.Mamba2AttentionMetadataBuilder._compute_common_metadata)
except Exception as e:
    xray["Mamba2._compute_common_metadata"] = f"ERR: {e}"
try:
    import vllm.v1.kv_cache_interface as kvi
    xray["KVCacheConfig.num_blocks_of"] = inspect.getsource(kvi.KVCacheConfig.num_blocks_of)
    xray["MambaSpec.block_table_width"] = inspect.getsource(kvi.KVCacheGroup.block_table_width)
except Exception as e:
    xray["kvi_extra"] = f"ERR: {e}"
try:
    import vllm.model_executor.layers.mamba.abstract as ma
    xray["MambaBase.bind_kv_cache"] = inspect.getsource(ma.MambaBase.bind_kv_cache)
except Exception as e:
    xray["bind_kv_cache"] = f"ERR: {e}"

Path("/kaggle/working/probe_extra_xray.json").write_text(json.dumps(xray, indent=2), encoding="utf-8")
print("[PROBE] Wrote probe_extra_xray.json", flush=True)
for k, v in xray.items():
    print(f"=== {k} ===\n{v[:1500]}", flush=True)
