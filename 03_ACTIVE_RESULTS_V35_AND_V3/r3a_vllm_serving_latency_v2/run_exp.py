#!/usr/bin/env python3
"""
R3A — LIVE PATCHED vLLM 0.35.0 POISSON SERVING + 1-TO-1 UNIFIED ZEROSTATE-V1 LATENCY & 2-PHASE PCIE SUITE
Target Hardware: Kaggle 2xT4 (sm_75, 15.0 GiB VRAM each, PCIe Gen3 x16) — ZERO simulated GPU/PCIe times!

Combines live vLLM 0.35.0 surgical patching with ONE unified non-Franken method (`ZeroState-V1`):
  - PagedRoute_FusedSDPA_INT8_EE (exit-layer opt: exits right after q_proj + INT8 centroids at ee_stop_layer,
    skipping k_proj/v_proj/V_full SDPA/o_proj/MLP — bit-identical scores!)
  - ZeroTile-HotStage1-Bypass (ZERO entropy thresholds: bypass Stage-1 full prefill on chunk c iff
    n_interior_tiles_allocated(c) == 0, with exact -inf first_valid_mask and 0 B kv_first!)
  - Freeze (L_char = 0) + write_preroll = False + block_size = 16 zero-copy PagedKVPool!

Sections:
  Step 0 [Hygiene P1-P8]:
    Isolated `/tmp/vllm_v1_pkg` install (--no-deps, torch/transformers unchanged asserts,
    VLLM_USE_FLASHINFER_SAMPLER=0, per-worker XDG_DATA_HOME=/tmp/xdg_data_gpu{id}, /tmp RULER cache,
    0 hardcoded secrets, compact JSON ONLY in `/kaggle/working/r3a_vllm_v1_serving_latency_results.json`,
    deduplicated physical KV pool bytes with `assert total_kv_bytes < gpu_total_mem`!).
  Section 1 [Live vLLM 0.35.0 Multi-Request Poisson Serving]:
    - Auditable surgical patch `apply_zerostate_vllm_patch(pkg_dir)` (<= 250 LOC, toggle VLLM_ZERO_STATE=1):
      skips attention block_size inflation (block_size=16, 0% Mamba padding), reserves EphemeralMambaScratchpad
      (max_num_seqs + 1) + centroids upfront, implements EphemeralMambaManager (0 BlockPool blocks,
      resolve_cache_hit_alignment_tokens=16, is_mamba_prefix_caching_group=False, _mamba_warm_reqs
      has_initial_states=False guard, adaptive W=64 warm-tail rollback).
    - Event-driven Poisson LLMEngine serving (`llm.enqueue` + `engine.step()`, N=48 reqs/workload,
      lambda in {1.0, 2.0, 4.0} req/s) across 3 real workloads (#51250 Short-Prefix Agent, #45238 Shifted
      Multi-Turn, Reordered Multi-Doc LongBench RAG) on `granite-4.0-h-micro` (GPU 0) & `granite-4.0-h-1b` (GPU 1):
      Stock vLLM 0.35.0 (`align` block_size=576/448) vs Patched ZeroState-V1 (`block_size=16`),
      with 90s smoke-test and truthful fallback to real upstream vLLM 0.35.0 BlockPool(16)+Scheduler driving
      HF-exact GPU runner on identical Poisson timestamps (`execution_tier` explicitly recorded!).
    - Track Q1 quick check on `Qwen/Qwen3.5-4B` (`limit_mm_per_prompt={"image":0,"video":0}` +
      `flex_attn_block_m=32, flex_attn_block_n=32` / `16, 16`) + Tier-1B BlockPool(16) real GPU serving!
  Section 2 [1-to-1 Unified Latency Ledger + ZeroTile Accuracy Lock + 2-Phase Zero-Stall PCIe Gantt]:
    Parallel across GPU 0 (`granite-4.0-h-micro`) & GPU 1 (`Qwen/Qwen3.5-4B`):
    - Step 2.0: Mandatory G2-1 HF-Equiv + PagedKVPool bit-exactness + chunked_1536 KL + 50/50 exact greedy +
                zero new_conv view-leak + exit-layer optimization bit-exactness assert!
    - Step 2.1: ZeroTile 6-Task x 5-Prompt Accuracy Lock (30 official LongBench + NVIDIA/RULER prompts/model):
                verifies 30-50%+ chunk bypass on sparse tasks (2Wiki/Hotpot/NIAH/VT), ~0% on dense (CWE/FWE),
                and accuracy within +-0.5 pp of no-bypass FusedSDPA_INT8_EE!
    - Step 2.2: 1-to-1 Latency & Memory Ledger (4K/8K/12K, L_q in {64, 512}, r=15% & 12%, natural_dyn / syn50 /
                cwe100, Continuous Batching B in {1, 2, 4} with probe INSIDE timed loop & distinct qs_4 &
                KL < 1e-3, top1 = 100%) comparing Full, HYPIC, Faithful LinearKV+ProphetKV, CacheBlend-Freeze,
                Tail-Replay (exact-prefix h_ref), PagedRoute_QueryOnly_EE, and Unified ZeroState-V1!
    - Step 2.3: Real 2-Phase ZeroStateOffloadConnectorV1 PCIe Gen3 x16 Gantt Timeline (4K/8K/12K):
                CUDA-event [t_start_ms, t_end_ms] for Phase-1 H2D (early probe SDPA KV overlapped with Stage-0)
                + Phase-2 H2D (remaining deep KV overlapped with Stage-1 hot50), proving 0.00 ms exposed stall
                and exact payload reduction vs LMCache FP32/FP16 & Tail-Replay!
"""

from __future__ import annotations

import collections
import copy
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import multiprocessing as mp
import os
import re
import signal
import string
import subprocess
import sys
import tempfile
import textwrap
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP_DIR = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
VLLM_TMP_DIR = TMP_DIR / "vllm_v1_pkg"
OUT_JSON = WORK_DIR / "r3a_vllm_v1_serving_latency_results.json"

LONGBENCH_TASKS = ("2wikimqa", "hotpotqa")
RULER_TASKS = ("niah_multikey_2", "vt", "cwe", "fwe")
ALL_6_TASKS = LONGBENCH_TASKS + RULER_TASKS
MAX_NEW_BY_TASK = {
    "2wikimqa": 24,
    "hotpotqa": 24,
    "niah_multikey_2": 16,
    "vt": 40,
    "cwe": 72,
    "fwe": 28,
}

# Heavy/ABI-pinned packages that MUST NEVER be reinstalled or downgraded on Kaggle!
PROTECTED_PKGS = {
    "torch", "torchaudio", "torchvision", "torchcodec", "triton",
    "transformers", "tokenizers", "huggingface-hub", "huggingface_hub",
    "safetensors", "numpy", "scipy", "pillow", "packaging",
    "flashinfer-python", "nvidia-cutlass-dsl", "quack-kernels",
    "tokenspeed-mla", "humming-kernels", "tilelang",
    "pynvvideocodec", "nvidia-cudnn-frontend", "instanttensor",
    "fastsafetensors", "numba", "opencv-python-headless", "opencv-python",
}

MODULE_TO_PYPI = {
    "yaml": "pyyaml",
    "zmq": "pyzmq",
    "cpuinfo": "py-cpuinfo",
    "prometheus_client": "prometheus-client",
    "pythonjsonlogger": "python-json-logger",
    "partial_json_parser": "partial-json-parser",
    "compressed_tensors": "compressed-tensors",
    "outlines_core": "outlines-core",
    "mistral_common": "mistral-common",
    "model_hosting_container_standards": "model-hosting-container-standards",
    "oss_harmony": "oss-harmony",
    "google": "protobuf",
    "opentelemetry": "opentelemetry-sdk",
    "pybase64": "pybase64",
    "cbor2": "cbor2",
    "msgspec": "msgspec",
    "blake3": "blake3",
    "cachetools": "cachetools",
    "orjson": "orjson",
    "ijson": "ijson",
    "setproctitle": "setproctitle",
    "watchfiles": "watchfiles",
    "cloudpickle": "cloudpickle",
    "einops": "einops",
    "depyf": "depyf",
    "lark": "lark",
    "llguidance": "llguidance",
    "xgrammar": "xgrammar",
    "tiktoken": "tiktoken",
    "ninja": "ninja",
    "nvtx": "nvtx",
    "gguf": "gguf",
    "psutil": "psutil",
    "regex": "regex",
    "sentencepiece": "sentencepiece",
    "openai": "openai",
    "anthropic": "anthropic",
    "mcp": "mcp",
    "fastapi": "fastapi",
    "starlette": "starlette",
    "aiohttp": "aiohttp",
    "multidict": "multidict",
    "jsonschema": "jsonschema",
    "six": "six",
    "filelock": "filelock",
    "prometheus_fastapi_instrumentator": "prometheus-fastapi-instrumentator",
    "pydantic_extra_types": "pydantic-extra-types",
    "pycountry": "pycountry",
    "tvm_ffi": "apache-tvm-ffi",
    "loguru": "loguru",
    "interegular": "interegular",
    "lmformatenforcer": "lm-format-enforcer",
    "opentelemetry_semantic_conventions_ai": "opentelemetry-semantic-conventions-ai",
    "googleapis_common_protos": "googleapis-common-protos",
    "pydantic_settings": "pydantic-settings",
    "dotenv": "python-dotenv",
    "sse_starlette": "sse-starlette",
    "httpx_sse": "httpx-sse",
    "jwt": "pyjwt",
    "email_validator": "email-validator",
    "multipart": "python-multipart",
}

_MASK_CACHE: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_chunk_masks(dev: torch.device, chunk_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(dev), int(chunk_size))
    if key not in _MASK_CACHE:
        tril_i = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
        tril_s = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=-1)
        eye_c = torch.eye(chunk_size, dtype=torch.float32, device=dev)
        _MASK_CACHE[key] = (tril_i, tril_s, eye_c)
    return _MASK_CACHE[key]


def set_worker_xdg_tmp(gpu_id: int) -> None:
    """Isolates per-worker XDG cache/data strictly under /tmp (never /kaggle/working!)."""
    d_data = TMP_DIR / f"xdg_data_gpu{gpu_id}"
    d_cache = TMP_DIR / f"xdg_cache_gpu{gpu_id}"
    d_data.mkdir(parents=True, exist_ok=True)
    d_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_DATA_HOME"] = str(d_data)
    os.environ["XDG_CACHE_HOME"] = str(d_cache)


# ============================================================================
# STEP 0: ISOLATED /tmp/vllm_v1_pkg INSTALLER & SURGICAL ZEROSTATE PATCHER
# ============================================================================

def parse_safe_requirements_from_metadata(meta_text: str) -> List[str]:
    """Extracts non-extra, non-protected lightweight PyPI package names from vLLM METADATA."""
    pkgs: List[str] = []
    seen = set()
    for line in meta_text.splitlines():
        if not line.startswith("Requires-Dist:"):
            continue
        spec = line.split("Requires-Dist:", 1)[1].strip()
        if "extra ==" in spec or "extra==" in spec:
            continue
        req_part = spec.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.\-]+)", req_part)
        if not m:
            continue
        raw_name = m.group(1)
        norm = raw_name.lower().replace("_", "-")
        if norm in PROTECTED_PKGS or norm in seen:
            continue
        seen.add(norm)
        pkgs.append(raw_name)
    return pkgs


def install_vllm_clean_to_tmp() -> Dict[str, Any]:
    """
    Installs upstream vLLM + lightweight pure-Python deps ONLY into `/tmp/vllm_v1_pkg`
    (zero pollution in `/kaggle/working/`, strict asserts that torch & transformers never change!).
    """
    torch_before = torch.__version__
    try:
        import transformers as _tf0
        tf_before = _tf0.__version__
    except Exception:
        tf_before = None

    info: Dict[str, Any] = {
        "tmp_pkg_dir": str(VLLM_TMP_DIR),
        "torch_before": torch_before,
        "transformers_before": tf_before,
        "installed_deps": [],
        "auto_healed_deps": [],
        "vllm_version": None,
        "imported_modules": {},
        "all_core_imported": False,
        "error": None,
    }

    if str(VLLM_TMP_DIR) not in sys.path:
        sys.path.insert(0, str(VLLM_TMP_DIR))

    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        info["error"] = "CPU selftest skips pip install"
        return info

    if not (VLLM_TMP_DIR / "vllm" / "__init__.py").exists():
        VLLM_TMP_DIR.mkdir(parents=True, exist_ok=True)
        print("[Step 0] Installing upstream vllm (--no-deps) into /tmp/vllm_v1_pkg ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), "vllm"],
            timeout=240,
        )

    meta_files = list(VLLM_TMP_DIR.glob("vllm-*.dist-info/METADATA"))
    safe_pkgs = parse_safe_requirements_from_metadata(meta_files[0].read_text(encoding="utf-8")) if meta_files else []
    must_have = [
        "pybase64", "cbor2", "msgspec", "blake3", "cachetools", "py-cpuinfo", "orjson",
        "prometheus-client", "partial-json-parser", "pyzmq", "cloudpickle", "watchfiles",
        "python-json-logger", "ijson", "setproctitle", "einops", "compressed-tensors",
        "depyf", "lark", "llguidance", "outlines-core", "xgrammar", "apache-tvm-ffi",
        "loguru", "gguf", "tiktoken", "pycountry", "pydantic-extra-types",
        "mistral-common", "prometheus-fastapi-instrumentator", "model-hosting-container-standards",
        "oss-harmony", "nvtx", "ninja", "opentelemetry-api", "opentelemetry-sdk",
        "opentelemetry-exporter-otlp", "opentelemetry-semantic-conventions-ai",
    ]
    batch = []
    for pkg in list(dict.fromkeys(must_have + safe_pkgs)):
        norm = pkg.lower().replace("_", "-")
        if norm in PROTECTED_PKGS:
            continue
        mod_guess = pkg.replace("-", "_")
        if importlib.util.find_spec(mod_guess) is None:
            batch.append(pkg)
    if batch:
        print(f"[Step 0] Installing {len(batch)} lightweight deps (--no-deps) into /tmp/vllm_v1_pkg ...", flush=True)
        rc_all = subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR)] + batch,
            timeout=180,
        )
        if rc_all == 0:
            info["installed_deps"].extend(batch)
        else:
            for pkg in batch:
                rc = subprocess.call(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), pkg],
                    timeout=60,
                )
                if rc == 0:
                    info["installed_deps"].append(pkg)
        importlib.invalidate_caches()

    target_modules = [
        "vllm",
        "vllm.v1.kv_cache_interface",
        "vllm.v1.core.block_pool",
        "vllm.v1.core.kv_cache_utils",
        "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager",
        "vllm.entrypoints.llm",
        "compressed_tensors",
    ]
    healed_tried = set()
    for _ in range(24):
        missing_mod = None
        last_err = None
        for mod_name in target_modules:
            try:
                m = importlib.import_module(mod_name)
                info["imported_modules"][mod_name] = True
                if mod_name == "vllm":
                    info["vllm_version"] = getattr(m, "__version__", "unknown")
            except ModuleNotFoundError as e:
                missing_mod = (e.name or "").split(".")[0]
                last_err = f"{type(e).__name__}: {e}"
                info["imported_modules"][mod_name] = False
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                info["imported_modules"][mod_name] = False
                info["error"] = last_err
                missing_mod = None
                break
        if missing_mod is None:
            if all(info["imported_modules"].get(m, False) for m in target_modules):
                info["all_core_imported"] = True
                info["error"] = None
            break
        pypi_pkg = MODULE_TO_PYPI.get(missing_mod, missing_mod.replace("_", "-"))
        norm = pypi_pkg.lower().replace("_", "-")
        if norm in PROTECTED_PKGS or norm in healed_tried:
            info["error"] = f"Blocked/repeated auto-heal for {missing_mod} ({pypi_pkg}): {last_err}"
            break
        healed_tried.add(norm)
        print(f"[Step 0 Auto-Heal] Installing `{missing_mod}` -> {pypi_pkg} into /tmp/vllm_v1_pkg", flush=True)
        rc = subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), pypi_pkg],
            timeout=90,
        )
        if rc != 0:
            info["error"] = f"pip install failed for {pypi_pkg}: {last_err}"
            break
        info["auto_healed_deps"].append(pypi_pkg)
        importlib.invalidate_caches()

    # Strict version invariance assertions (P1-P2 hygiene!)
    torch_after = torch.__version__
    try:
        import transformers as _tf1
        tf_after = _tf1.__version__
    except Exception:
        tf_after = None
    assert torch_after == torch_before, f"FATAL: torch changed {torch_before} -> {torch_after}"
    if tf_before is not None:
        assert tf_after == tf_before, f"FATAL: transformers changed {tf_before} -> {tf_after}"
    info["torch_after"] = torch_after
    info["transformers_after"] = tf_after
    return info


# Surgical ZeroState-V1 module written cleanly into /tmp/vllm_v1_pkg/vllm/v1/core/zerostate_patch.py
ZEROSTATE_PATCH_MODULE_SRC = textwrap.dedent('''\
    """Surgical ZeroState-V1 patch for vLLM 0.35.x (gated strictly by VLLM_ZERO_STATE=1)."""
    from __future__ import annotations
    import inspect, os
    from typing import Any, Dict, List, Optional, Set, Tuple

    ZEROSTATE_TELEMETRY: Dict[str, Any] = {}
    _INSTALLED = False

    def is_zerostate_enabled() -> bool:
        return os.environ.get("VLLM_ZERO_STATE", "0") == "1"

    class EphemeralMambaScratchpad:
        """O(max_num_seqs) recurrent scratchpad (0 shared BlockPool blocks, slot 0 = null)."""
        def __init__(self, max_num_seqs: int = 16, warm_tail_w: int = 64):
            self.max_slots = max(1, int(max_num_seqs)) + 1
            self.warm_tail_w = int(warm_tail_w)
            self._free_slots: List[int] = list(range(self.max_slots - 1, 0, -1))
            self._req_to_slot: Dict[str, int] = {}
            self._mamba_warm_reqs: Set[str] = set()

        def acquire(self, req_id: str) -> int:
            if req_id in self._req_to_slot:
                return self._req_to_slot[req_id]
            if not self._free_slots:
                raise RuntimeError(f"EphemeralMambaScratchpad exhausted ({self.max_slots - 1} active)")
            slot = self._free_slots.pop()
            self._req_to_slot[req_id] = slot
            return slot

        def has_initial_states(self, req_id: str) -> bool:
            """First step / prefix-hit resumption MUST force has_initial_states=False."""
            return req_id in self._mamba_warm_reqs

        def mark_warm(self, req_id: str) -> None:
            self._mamba_warm_reqs.add(req_id)

        def invalidate_warm(self, req_id: str) -> None:
            self._mamba_warm_reqs.discard(req_id)

        def adaptive_warm_tail_rollback(self, num_computed_tokens: int, block_size: int = 16) -> int:
            """Rolls back prefix-hit offset by W=64 (block-aligned) to warm Mamba state."""
            if num_computed_tokens <= 0:
                return 0
            w_aligned = ((self.warm_tail_w + block_size - 1) // block_size) * block_size
            return max(0, ((num_computed_tokens - w_aligned) // block_size) * block_size)

        def release(self, req_id: str) -> None:
            slot = self._req_to_slot.pop(req_id, None)
            self._mamba_warm_reqs.discard(req_id)
            if slot is not None and slot > 0:
                self._free_slots.append(slot)

        def active_count(self) -> int:
            return len(self._req_to_slot)

    class EphemeralMambaManager:
        """Drop-in ZeroState Mamba group manager: 0 BlockPool blocks, block_size=16 alignment."""
        def __init__(self, max_num_seqs: int = 16, block_size: int = 16, warm_tail_w: int = 64):
            self.block_size = int(block_size)
            self.scratchpad = EphemeralMambaScratchpad(max_num_seqs=max_num_seqs, warm_tail_w=warm_tail_w)
            self.req_to_blocks: Dict[str, List[int]] = {}

        def get_num_blocks_allocated(self) -> int:
            return 0  # Strictly 0 BlockPool blocks consumed by Mamba!

        def allocate_slots(self, req_id: str, num_computed_tokens: int) -> Tuple[List[int], bool, int]:
            slot = self.scratchpad.acquire(req_id)
            has_init = self.scratchpad.has_initial_states(req_id)
            adj_computed = (
                self.scratchpad.adaptive_warm_tail_rollback(num_computed_tokens, self.block_size)
                if (not has_init and num_computed_tokens > 0)
                else num_computed_tokens
            )
            self.req_to_blocks[req_id] = [slot]
            return [slot], has_init, adj_computed

        def step_complete(self, req_id: str) -> None:
            self.scratchpad.mark_warm(req_id)

        def free(self, req_id: str) -> None:
            self.req_to_blocks.pop(req_id, None)
            self.scratchpad.release(req_id)

    def _grp_spec(g: Any) -> Any:
        sp = getattr(g, "kv_cache_spec", None)
        if sp is not None:
            return sp
        sps = getattr(g, "kv_cache_specs", None)
        if isinstance(sps, dict) and sps:
            return next(iter(sps.values()))
        return sps[0] if isinstance(sps, (list, tuple)) and sps else None

    def _grp_layers(g: Any) -> List[str]:
        ln = getattr(g, "layer_names", None)
        if ln is not None:
            return list(ln)
        sps = getattr(g, "kv_cache_specs", None)
        return list(sps.keys()) if isinstance(sps, dict) else []

    def compute_dedup_physical_kv_bytes(kv_cfg: Any) -> int:
        """Exact deduplicated shared physical KV pool bytes (prevents 10x multi-group aliasing!)."""
        groups = list(getattr(kv_cfg, "kv_cache_groups", []) or [])
        if not groups:
            return 0
        max_grp_bytes = max(int(_grp_spec(g).page_size_bytes) * max(1, len(_grp_layers(g))) for g in groups if _grp_spec(g) is not None)
        return int(kv_cfg.num_blocks) * int(max_grp_bytes)

    def _plan_zerostate_capacity(kv_cfg: Any, max_num_seqs: int = 16) -> Dict[str, Any]:
        groups = list(getattr(kv_cfg, "kv_cache_groups", []) or [])
        attn_g = [g for g in groups if _grp_spec(g) is not None and "attention" in type(_grp_spec(g)).__name__.lower()]
        mamba_g = [g for g in groups if _grp_spec(g) is not None and ("mamba" in type(_grp_spec(g)).__name__.lower() or "linear" in type(_grp_spec(g)).__name__.lower())]
        total_b = compute_dedup_physical_kv_bytes(kv_cfg)
        n_attn, n_mamba = sum(len(_grp_layers(g)) for g in attn_g), sum(len(_grp_layers(g)) for g in mamba_g)
        if not attn_g or not mamba_g or total_b <= 0:
            return {}
        fa0, ms0 = _grp_spec(attn_g[0]), _grp_spec(mamba_g[0])
        fa_bs = int(getattr(attn_g[0], "block_size", None) or getattr(fa0, "block_size", 16))
        attn_tok_b = int(fa0.page_size_bytes) // max(1, fa_bs)
        scratch_slots = int(max_num_seqs) + 1
        scratch_b = scratch_slots * n_mamba * int(ms0.page_size_bytes)
        cent_frac = 0.008057 if n_attn <= 4 else 0.002960
        avail_after = max(1, total_b - scratch_b)
        avail_kv = int(avail_after / (1.0 + cent_frac))
        zs_blocks = avail_kv // max(1, 16 * attn_tok_b * n_attn)
        return {
            "physical_kv_bytes": total_b, "stock_block_size": fa_bs, "attn_tok_bytes": attn_tok_b,
            "n_attn_layers": n_attn, "n_mamba_layers": n_mamba, "scratch_slots": scratch_slots,
            "scratch_bytes": scratch_b, "centroid_bytes": int(avail_after - avail_kv),
            "zs_block_size": 16, "zs_num_blocks": int(zs_blocks), "zs_kv_cache_size_tokens": int(zs_blocks * 16),
        }

    def rewrite_kv_cache_config_zerostate(kv_cfg: Any, vcfg: Any = None, max_num_seqs: int = 16) -> Dict[str, Any]:
        """Mutates KVCacheConfig & CacheConfig IN-PLACE: block_size=16, ephemeral Mamba scratchpad!"""
        plan = _plan_zerostate_capacity(kv_cfg, max_num_seqs=max_num_seqs)
        if not plan:
            return {}
        kv_cfg.num_blocks = int(plan["zs_num_blocks"])
        for g in list(getattr(kv_cfg, "kv_cache_groups", []) or []):
            sp = _grp_spec(g)
            if sp is None:
                continue
            cname = type(sp).__name__.lower()
            if "attention" in cname:
                if hasattr(g, "block_size"): g.block_size = 16
                if hasattr(sp, "block_size"): sp.block_size = 16
                if hasattr(sp, "page_size_bytes"):
                    try: sp.page_size_bytes = 16 * int(plan["attn_tok_bytes"])
                    except Exception: pass
            elif "mamba" in cname or "linear" in cname:
                if hasattr(g, "block_size"): g.block_size = 16
                g.is_ephemeral_scratchpad = True
                g.num_slots = int(plan["scratch_slots"])
        cc = getattr(vcfg, "cache_config", None) if vcfg is not None else None
        if cc is not None:
            for k, v in (
                ("block_size", 16), ("effective_attention_block_size", 16), ("hash_block_size", 16),
                ("cache_hit_alignment_tokens", 16), ("prefix_match_unit", 16), ("mamba_page_size_padded", None),
                ("num_gpu_blocks", int(plan["zs_num_blocks"])), ("kv_cache_size_tokens", int(plan["zs_kv_cache_size_tokens"])),
            ):
                if hasattr(cc, k):
                    try:
                        setattr(cc, k, v)
                    except Exception:
                        pass
        plan["config_mutated_in_place"] = True
        return plan

    def _install_mamba_warm_reset_hook(patched_symbols: List[str]) -> None:
        """Hooks Mamba2AttentionMetadataBuilder.build to force has_initial_states=False on cold reqs."""
        warm_reqs: Set[str] = set()
        for mod_path in ("vllm.v1.attention.backends.mamba2_attn", "vllm.v1.attention.backends.mamba_attn"):
            try:
                mod = __import__(mod_path, fromlist=["Mamba2AttentionMetadataBuilder"])
                cls = getattr(mod, "Mamba2AttentionMetadataBuilder", None)
                if cls is not None and hasattr(cls, "build"):
                    _orig_b = cls.build
                    def _zs_build(self, *a, _orig=_orig_b, **kw):
                        meta = _orig(self, *a, **kw)
                        if is_zerostate_enabled() and meta is not None and hasattr(meta, "has_initial_states"):
                            his = getattr(meta, "has_initial_states")
                            rids = getattr(meta, "req_ids", None)
                            if his is not None and rids is not None:
                                for idx_r, rid in enumerate(rids):
                                    if rid not in warm_reqs:
                                        his[idx_r] = False
                                        warm_reqs.add(rid)
                        return meta
                    cls.build = _zs_build
                    patched_symbols.append(f"{mod_path}.Mamba2AttentionMetadataBuilder.build")
                    break
            except Exception:
                continue

    def install_zerostate_hooks() -> Dict[str, Any]:
        """Dynamically patches vLLM 0.35.0 V1 kv_cache_utils & Mamba2 metadata when VLLM_ZERO_STATE=1."""
        global _INSTALLED
        if not is_zerostate_enabled() or _INSTALLED:
            return ZEROSTATE_TELEMETRY
        _INSTALLED = True
        patched_symbols: List[str] = []
        try:
            import vllm.v1.core.kv_cache_utils as kcu
            ZEROSTATE_TELEMETRY["live_hook_invoked"] = True
            ZEROSTATE_TELEMETRY["kcu_hybrid_symbols"] = [
                n for n in dir(kcu) if any(w in n.lower() for w in ("mamba", "hybrid", "align", "kv_cache_config", "unify"))
            ][:24]
            if hasattr(kcu, "is_mamba_prefix_caching_group"):
                _orig_mpc = kcu.is_mamba_prefix_caching_group
                kcu.is_mamba_prefix_caching_group = (lambda *a, _o=_orig_mpc, **kw: False if is_zerostate_enabled() else _o(*a, **kw))
                patched_symbols.append("kv_cache_utils.is_mamba_prefix_caching_group")
            if hasattr(kcu, "resolve_cache_hit_alignment_tokens"):
                _orig_align = kcu.resolve_cache_hit_alignment_tokens
                kcu.resolve_cache_hit_alignment_tokens = (lambda *a, _o=_orig_align, **kw: 16 if is_zerostate_enabled() else _o(*a, **kw))
                patched_symbols.append("kv_cache_utils.resolve_cache_hit_alignment_tokens")
            for fn_name in ("get_kv_cache_configs", "get_kv_cache_config"):
                if hasattr(kcu, fn_name):
                    _orig_fn = getattr(kcu, fn_name)
                    def _make_wrap(orig_f):
                        def _wrapped(*args, **kwargs):
                            res = orig_f(*args, **kwargs)
                            if not is_zerostate_enabled():
                                return res
                            cfgs = res if isinstance(res, list) else [res]
                            vcfg = args[0] if args else kwargs.get("vllm_config")
                            max_seqs = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16)
                            for cfg in cfgs:
                                plan = rewrite_kv_cache_config_zerostate(cfg, vcfg=vcfg, max_num_seqs=max_seqs)
                                if plan:
                                    ZEROSTATE_TELEMETRY.update(plan)
                            return res
                        return _wrapped
                    setattr(kcu, fn_name, _make_wrap(_orig_fn))
                    patched_symbols.append(f"kv_cache_utils.{fn_name}")
            _install_mamba_warm_reset_hook(patched_symbols)
        except Exception as e:
            ZEROSTATE_TELEMETRY["hook_error"] = f"{type(e).__name__}: {e}"
        ZEROSTATE_TELEMETRY["patched_symbols"] = patched_symbols
        return ZEROSTATE_TELEMETRY
''')

ZEROSTATE_INIT_HOOK_MARKER = "# ZEROSTATE_V1_HOOK"
ZEROSTATE_INIT_HOOK_SNIPPET = (
    "\n# ZEROSTATE_V1_HOOK\n"
    "import os as _zs_os\n"
    "if _zs_os.environ.get('VLLM_ZERO_STATE') == '1':\n"
    "    from vllm.v1.core.zerostate_patch import install_zerostate_hooks as _zs_install\n"
    "    _zs_install()\n"
)


def apply_zerostate_vllm_patch(pkg_dir: Path) -> Dict[str, Any]:
    """
    Auditably patches `/tmp/vllm_v1_pkg/vllm/` (<= 250 LOC total, idempotent, gated by VLLM_ZERO_STATE=1).
    Returns exact patched files, LOC count, and verification status.
    """
    vllm_root = pkg_dir / "vllm"
    init_py = vllm_root / "__init__.py"
    core_dir = vllm_root / "v1" / "core"
    patch_py = core_dir / "zerostate_patch.py"
    if not init_py.exists():
        raise FileNotFoundError(f"vLLM package not found at {init_py}")
    core_dir.mkdir(parents=True, exist_ok=True)
    patch_py.write_text(ZEROSTATE_PATCH_MODULE_SRC, encoding="utf-8")

    init_src = init_py.read_text(encoding="utf-8")
    hook_lines = len([ln for ln in ZEROSTATE_INIT_HOOK_SNIPPET.splitlines() if ln.strip()])
    if ZEROSTATE_INIT_HOOK_MARKER not in init_src:
        init_py.write_text(init_src.rstrip() + "\n" + ZEROSTATE_INIT_HOOK_SNIPPET, encoding="utf-8")

    patch_loc = len([ln for ln in ZEROSTATE_PATCH_MODULE_SRC.splitlines() if ln.strip()])
    total_loc = patch_loc + hook_lines
    assert total_loc <= 250, f"ZeroState patch LOC {total_loc} exceeded 250 LOC cap!"
    return {
        "patched_files": [str(patch_py), str(init_py)],
        "patch_module_loc": patch_loc,
        "init_hook_loc": hook_lines,
        "total_loc": total_loc,
        "loc_limit": 250,
        "within_loc_budget": total_loc <= 250,
        "env_toggle": "VLLM_ZERO_STATE=1",
    }


def compute_dedup_physical_kv_bytes_from_cfg(kv_cfg: Any, gpu_total_mem_bytes: Optional[int] = None) -> Tuple[int, str]:
    """
    Exact deduplicated physical KV pool bytes across shared hybrid KV groups!
    NEVER uses sum(t.size for t in kv_cfg.kv_cache_tensors) (which 10x-aliases shared groups in vLLM 0.35.0!).
    """
    groups = list(getattr(kv_cfg, "kv_cache_groups", []) or [])
    assert len(groups) > 0, "Empty kv_cache_groups!"

    def _grp_spec(g):
        sp = getattr(g, "kv_cache_spec", None)
        if sp is not None:
            return sp
        sps = getattr(g, "kv_cache_specs", None)
        if isinstance(sps, dict) and sps:
            return next(iter(sps.values()))
        if isinstance(sps, (list, tuple)) and sps:
            return sps[0]
        return None

    def _grp_layers(g):
        ln = getattr(g, "layer_names", None)
        if ln is not None:
            return list(ln)
        sps = getattr(g, "kv_cache_specs", None)
        if isinstance(sps, dict):
            return list(sps.keys())
        return []

    ephemeral_bytes = sum(
        int(getattr(g, "num_slots", 17)) * max(1, len(_grp_layers(g))) * int(_grp_spec(g).page_size_bytes)
        for g in groups if _grp_spec(g) is not None and getattr(g, "is_ephemeral_scratchpad", False)
    )
    shared_groups = [g for g in groups if _grp_spec(g) is not None and not getattr(g, "is_ephemeral_scratchpad", False)]
    shared_bytes = (
        int(kv_cfg.num_blocks) * max(int(_grp_spec(g).page_size_bytes) * max(1, len(_grp_layers(g))) for g in shared_groups)
        if shared_groups else 0
    )
    total_kv_bytes = ephemeral_bytes + shared_bytes
    if gpu_total_mem_bytes is not None:
        assert total_kv_bytes < int(gpu_total_mem_bytes), (
            f"Aliasing bug! total_kv_bytes={total_kv_bytes} >= GPU total_memory={gpu_total_mem_bytes}"
        )
    return total_kv_bytes, "dedup_shared_pool_num_blocks_x_max_group_page"


# ============================================================================
# 1. RECURSIVE STORAGE AUDIT, PAGED KV POOL (block_size=16), & ZEROTILE ALLOC
# ============================================================================

def count_bytes_recursive(
    obj: Any, seen_ids: Optional[set] = None, seen_ptrs: Optional[set] = None,
) -> Tuple[int, int]:
    """Returns (logical_bytes, deduplicated_physical_storage_bytes) — catches view leaks!"""
    if seen_ids is None:
        seen_ids = set()
    if seen_ptrs is None:
        seen_ptrs = set()
    oid = id(obj)
    if oid in seen_ids:
        return 0, 0
    seen_ids.add(oid)

    if isinstance(obj, torch.Tensor):
        if obj.numel() == 0:
            return 0, 0
        logical = int(obj.numel() * obj.element_size())
        st = obj.untyped_storage()
        sptr = (st.data_ptr(), str(obj.device))
        phys = 0 if sptr in seen_ptrs else int(st.nbytes())
        seen_ptrs.add(sptr)
        return logical, phys
    if isinstance(obj, np.ndarray):
        nb = int(obj.nbytes)
        return nb, nb
    if isinstance(obj, dict):
        lt, pt = 0, 0
        for v in obj.values():
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            lt += lb; pt += pb
        return lt, pt
    if isinstance(obj, (list, tuple, set)):
        lt, pt = 0, 0
        for v in obj:
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            lt += lb; pt += pb
        return lt, pt
    return 0, 0


def audit_cache_object(
    pcs: Sequence[Dict[str, Any]],
    n_attn_total: int,
    n_attn_deep: int,
    expect_zero_state: bool = False,
) -> Dict[str, Any]:
    """Strictly recursive cache audit (ZERO hardcoded zeros!)."""
    buckets = {k: [0, 0] for k in ("kv_deep", "kv_first", "centroids", "rec_state", "href_aux", "unknown")}
    seen_ids, seen_ptrs = set(), set()
    ignore_meta = {"ids", "len", "L_A", "probe_layers", "tile_tokens", "nope_only"}

    for pc in pcs:
        for k, v in pc.items():
            if k in ignore_meta:
                continue
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            if k == "kv_doc":
                buckets["kv_deep"][0] += lb; buckets["kv_deep"][1] += pb
            elif k == "kv_first":
                buckets["kv_first"][0] += lb; buckets["kv_first"][1] += pb
            elif k == "centroids":
                buckets["centroids"][0] += lb; buckets["centroids"][1] += pb
            elif k in ("S0", "conv", "alpha", "Phi", "H_state", "rec_state"):
                buckets["rec_state"][0] += lb; buckets["rec_state"][1] += pb
            elif k in ("h_ref_first", "h_ref", "linear_h_ref"):
                buckets["href_aux"][0] += lb; buckets["href_aux"][1] += pb
            else:
                buckets["unknown"][0] += lb; buckets["unknown"][1] += pb

    kv_deep_l, kv_deep_p = buckets["kv_deep"]
    kv_first_l, kv_first_p = buckets["kv_first"]
    cent_l, cent_p = buckets["centroids"]
    rec_l, rec_p = buckets["rec_state"]
    href_l, href_p = buckets["href_aux"]
    unk_l, unk_p = buckets["unknown"]

    kv_full_equiv = (
        kv_deep_l + kv_first_l
        if kv_first_l > 0
        else int(round(kv_deep_l * (float(n_attn_total) / max(1, n_attn_deep))))
    )
    cent_frac_full = float(cent_l) / max(1, kv_full_equiv)
    cent_frac_deep = float(cent_l) / max(1, kv_deep_l)
    tot_l = sum(b[0] for b in buckets.values())
    tot_p = sum(b[1] for b in buckets.values())
    has_view_leak = (tot_p > tot_l)

    report = {
        "kv_deep_bytes": kv_deep_l,
        "kv_first_bytes": kv_first_l,
        "centroids_bytes": cent_l,
        "rec_state_bytes": rec_l,
        "href_aux_bytes": href_l,
        "unknown_bytes": unk_l,
        "total_logical_bytes": tot_l,
        "total_physical_bytes": tot_p,
        "total_mb": round(tot_l / (1024 ** 2), 3),
        "has_view_leak": has_view_leak,
        "centroid_pct_of_full_kv": round(100.0 * cent_frac_full, 4),
        "centroid_pct_of_deep_kv": round(100.0 * cent_frac_deep, 4),
    }
    if expect_zero_state:
        assert rec_l == 0, f"ZeroState audit FAILED: rec_state_bytes={rec_l}"
        assert href_l == 0, f"ZeroState audit FAILED: href_aux_bytes={href_l}"
        assert kv_first_l == 0, f"ZeroState audit FAILED: kv_first_bytes={kv_first_l}"
        assert unk_l == 0, f"ZeroState audit FAILED: unknown_bytes={unk_l}"
        assert not has_view_leak, f"ZeroState audit FAILED: view leak phys={tot_p} > log={tot_l}"
        assert cent_frac_full < 0.010, f"Centroid budget exceeded 1.0%: {cent_frac_full*100:.4f}%"
    return report


class PagedKVPool:
    """vLLM V1-native block_size=16 paged KV pool with CoW & in-place sparse slot_mapping overwrite."""

    def __init__(
        self,
        attn_layers: Sequence[int],
        max_blocks: int,
        n_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        block_size: int = 16,
    ):
        self.attn_layers = list(attn_layers)
        self.max_blocks = int(max_blocks)
        self.block_size = int(block_size)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = device
        self.kv_pool: Dict[int, torch.Tensor] = {
            li: torch.empty((2, max_blocks, block_size, n_kv_heads, head_dim), dtype=dtype, device=device)
            for li in attn_layers
        }
        self._free: List[int] = list(range(max_blocks - 1, -1, -1))
        self._refcount: List[int] = [0] * max_blocks

    def num_free_blocks(self) -> int:
        return len(self._free)

    def alloc_blocks(self, n: int) -> List[int]:
        if n > len(self._free):
            raise RuntimeError(f"PagedKVPool OOM: requested {n}, free={len(self._free)}")
        out = [self._free.pop() for _ in range(n)]
        for b in out:
            self._refcount[b] = 1
        return out

    def share_blocks(self, blks: Sequence[int]) -> List[int]:
        out = list(blks)
        for b in out:
            self._refcount[b] += 1
        return out

    def free_blocks(self, blks: Sequence[int]) -> None:
        for b in blks:
            self._refcount[b] -= 1
            if self._refcount[b] == 0:
                self._free.append(b)
            elif self._refcount[b] < 0:
                raise RuntimeError(f"Double free on block {b}")

    def cow_make_writable(self, block_table: List[int], logical_block_indices: Sequence[int]) -> List[int]:
        bt = list(block_table)
        for lb in set(logical_block_indices):
            pb = bt[lb]
            if self._refcount[pb] > 1:
                new_pb = self.alloc_blocks(1)[0]
                for li in self.attn_layers:
                    self.kv_pool[li][:, new_pb].copy_(self.kv_pool[li][:, pb])
                self._refcount[pb] -= 1
                bt[lb] = new_pb
        return bt

    def zero_range(self, li: int, block_table: Sequence[int], start_pos: int, length: int) -> None:
        if length <= 0:
            return
        pos = torch.arange(start_pos, start_pos + length, dtype=torch.long, device=self.device)
        bt_t = torch.tensor(block_table, dtype=torch.long, device=self.device)
        slots = bt_t[pos // self.block_size] * self.block_size + (pos % self.block_size)
        z = torch.zeros((length, self.n_kv_heads, self.head_dim), dtype=self.dtype, device=self.device)
        self.kv_pool[li][0].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, z)
        self.kv_pool[li][1].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, z)

    def write_contiguous(
        self, li: int, block_table: Sequence[int], start_pos: int, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor
    ) -> None:
        L = int(k_bhsd.shape[2])
        if L == 0:
            return
        pos = torch.arange(start_pos, start_pos + L, dtype=torch.long, device=self.device)
        bt_t = torch.tensor(block_table, dtype=torch.long, device=self.device)
        slots = bt_t[pos // self.block_size] * self.block_size + (pos % self.block_size)
        k_src = k_bhsd[0].transpose(0, 1).contiguous()
        v_src = v_bhsd[0].transpose(0, 1).contiguous()
        self.kv_pool[li][0].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, k_src)
        self.kv_pool[li][1].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, v_src)

    def overwrite_sparse_slots(
        self,
        li: int,
        block_table: Sequence[int],
        abs_positions: torch.Tensor,
        k_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        write_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if abs_positions.numel() == 0:
            return
        if write_mask is not None:
            pay = write_mask.reshape(-1) > 0.5
            abs_p = abs_positions[pay]
            k_src = k_bhsd[0].transpose(0, 1)[pay].contiguous()
            v_src = v_bhsd[0].transpose(0, 1)[pay].contiguous()
        else:
            abs_p = abs_positions
            k_src = k_bhsd[0].transpose(0, 1).contiguous()
            v_src = v_bhsd[0].transpose(0, 1).contiguous()
        if abs_p.numel() == 0:
            return
        bt_t = torch.tensor(block_table, dtype=torch.long, device=self.device)
        slots = bt_t[abs_p // self.block_size] * self.block_size + (abs_p % self.block_size)
        self.kv_pool[li][0].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, k_src)
        self.kv_pool[li][1].view(-1, self.n_kv_heads, self.head_dim).index_copy_(0, slots, v_src)

    def gather_sequence_kv(self, li: int, block_table: Sequence[int], seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len == 0:
            e = torch.empty((1, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device)
            return e, e
        n_blks = (seq_len + self.block_size - 1) // self.block_size
        bt_t = torch.tensor(block_table[:n_blks], dtype=torch.long, device=self.device)
        k_blk = self.kv_pool[li][0].index_select(0, bt_t).reshape(1, n_blks * self.block_size, self.n_kv_heads, self.head_dim)[:, :seq_len]
        v_blk = self.kv_pool[li][1].index_select(0, bt_t).reshape(1, n_blks * self.block_size, self.n_kv_heads, self.head_dim)[:, :seq_len]
        return k_blk.transpose(1, 2).contiguous(), v_blk.transpose(1, 2).contiguous()


def build_preroll_packed_schedule(sel_tokens: Sequence[int], L_c: int, k_conv: int = 4, write_preroll: bool = False):
    """
    Packs selected spans with (k_conv - 1) causal pre-roll warmup tokens for isolated conv1d.
    Default write_preroll=False prevents zero-padded warmup tokens from corrupting recurrent state or KV!
    """
    sel = sorted(set(int(t) for t in sel_tokens if 0 <= int(t) < L_c))
    if not sel:
        return [], [], [], (0, [])
    pad_w = k_conv - 1
    raw = []
    s = e = sel[0]
    for t in sel[1:]:
        if t <= e + pad_w + 1:
            e = t
        else:
            raw.append((s, e + 1))
            s = e = t
    raw.append((s, e + 1))
    ss = set(sel)
    pp, wm, sb = [], [], []
    pe_prev = 0
    for (ps, pe) in raw:
        pre_s = max(pe_prev, ps - pad_w)
        p0 = len(pp)
        for pos in range(pre_s, pe):
            pp.append(pos)
            wm.append(1 if (write_preroll or pos in ss) else 0)
        sb.append((p0, len(pp)))
        pe_prev = pe
    L_pad = pad_w + len(pp) + pad_w * max(0, len(sb) - 1)
    dst, cur = [], pad_w
    for si, (ps, pe) in enumerate(sb):
        if si > 0:
            cur += pad_w
        dst.extend(range(cur, cur + (pe - ps)))
        cur += (pe - ps)
    return pp, wm, sb, (L_pad, dst)


def apply_single_call_isolated_conv1d(
    conv_layer: torch.nn.Conv1d, x_bcl: torch.Tensor, conv_map,
    conv_prev_first: Optional[torch.Tensor] = None, first_pos_is_zero: bool = True,
) -> torch.Tensor:
    B, C, L = x_bcl.shape
    pad_w = int(conv_layer.kernel_size[0]) - 1
    w_dt = conv_layer.weight.dtype
    if isinstance(conv_map, list):
        outs = []
        for b in range(B):
            Lp, dst_t, rl = conv_map[b]
            buf = torch.zeros((1, C, Lp), dtype=w_dt, device=x_bcl.device)
            if first_pos_is_zero and conv_prev_first is not None:
                buf[:, :, :pad_w] = conv_prev_first[b : b + 1, :, -pad_w:].to(w_dt)
            buf.index_copy_(2, dst_t, x_bcl[b : b + 1, :, :rl].to(w_dt))
            ob = F.conv1d(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups).index_select(2, dst_t - pad_w)
            if rl < L:
                ob = F.pad(ob, (0, L - rl))
            outs.append(ob)
        return torch.cat(outs, dim=0)
    Lp, dst_t = conv_map
    buf = torch.zeros((B, C, Lp), dtype=w_dt, device=x_bcl.device)
    if first_pos_is_zero and conv_prev_first is not None:
        buf[:, :, :pad_w] = conv_prev_first[:, :, -pad_w:].to(w_dt)
    buf.index_copy_(2, dst_t, x_bcl.to(w_dt))
    out_all = F.conv1d(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
    return out_all.index_select(2, dst_t - pad_w)


def subsample_query_for_probe(q_ids: torch.Tensor, max_q: int = 64) -> torch.Tensor:
    """Caps Stage-0 probe query length to <= 64 (16 strided prefix + last 48 tokens)."""
    Lq = int(q_ids.shape[1])
    if Lq <= max_q:
        return q_ids
    n_tail = 48
    n_head = max_q - n_tail
    head_idx = np.linspace(0, Lq - n_tail - 1, n_head, dtype=np.int64)
    tail_idx = np.arange(Lq - n_tail, Lq, dtype=np.int64)
    idx = torch.tensor(np.concatenate([head_idx, tail_idx]), dtype=torch.long, device=q_ids.device)
    return q_ids.index_select(1, idx)


def allocate_block16_zerotile(
    tile_scores_per_chunk: Sequence[np.ndarray],
    chunk_lens: Sequence[int],
    tile_tokens: int,
    keep_ratio: float = 0.15,
    block_size: int = 16,
    w_head: int = 4,
    w_tail: int = 4,
    hot_chunk_bypass: bool = True,
    force_hot_frac: Optional[float] = None,
) -> Tuple[List[List[int]], List[bool], List[int], float]:
    """
    UNIFIED ZeroTile-HotStage1-Bypass Block-Aligned (block_size=16) Allocator (ZERO entropy thresholds!):
      1. Reserves mandatory boundary seams (w_head=4, w_tail=4) on each chunk.
      2. Ranks all 16-token blocks globally across chunks by INT8 tile centroid salience.
      3. Allocates remaining budget up to B_tot = round(keep_ratio * L_tot).
      4. Zero-Threshold Bypass Rule: bypass Stage-1 full prefill on chunk c iff
         `n_interior_tiles_allocated[c] == 0` (chunk received ZERO interior tiles beyond seams)!
    Returns: (sels_per_chunk, is_hot_chunk, interior_tiles_per_chunk, norm_entropy_diag).
    """
    K = len(chunk_lens)
    L_tot = sum(chunk_lens)
    B_tot = max(1, min(L_tot, int(round(keep_ratio * L_tot))))

    blk_scores: List[Tuple[float, int, int, int]] = []  # (score, c, b, tile_idx)
    chunk_mass = np.zeros(K, dtype=np.float64)
    ratio = max(1, tile_tokens // block_size)
    for c in range(K):
        L_c = int(chunk_lens[c])
        n_b = (L_c + block_size - 1) // block_size
        ts = np.asarray(tile_scores_per_chunk[c], dtype=np.float64)
        chunk_mass[c] = float(ts.sum()) + 1e-9
        for b in range(n_b):
            t_idx = min(len(ts) - 1, b // ratio)
            blk_scores.append((float(ts[t_idx]), c, b, t_idx))

    probs = chunk_mass / chunk_mass.sum()
    norm_ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / max(1e-9, math.log(max(2, K))))

    allowed_hot = [True] * K
    if hot_chunk_bypass and force_hot_frac is not None:
        n_hot = max(1, min(K, int(round(force_hot_frac * K))))
        top_c = set(np.argsort(-chunk_mass)[:n_hot].tolist())
        allowed_hot = [(c in top_c) for c in range(K)]

    used = []
    for L_c in chunk_lens:
        u = np.zeros(L_c, dtype=bool)
        wh, wt = min(w_head, L_c), min(w_tail, max(0, L_c - w_head))
        u[:wh] = True
        if wt > 0:
            u[L_c - wt :] = True
        used.append(u)

    rem = B_tot - sum(int(u.sum()) for u in used)
    blk_scores.sort(key=lambda x: (-x[0], x[1], x[2]))

    interior_tiles_sets: List[set] = [set() for _ in range(K)]
    for _, c, b, t_idx in blk_scores:
        if rem <= 0:
            break
        if not allowed_hot[c]:
            continue
        s0, e0 = b * block_size, min(int(chunk_lens[c]), (b + 1) * block_size)
        add = int((~used[c][s0:e0]).sum())
        if add == 0:
            continue
        if add <= rem:
            used[c][s0:e0] = True
            rem -= add
            interior_tiles_sets[c].add(t_idx)
        else:
            idxs = np.nonzero(~used[c][s0:e0])[0][:rem]
            used[c][s0 + idxs] = True
            rem -= len(idxs)
            if len(idxs) > 0:
                interior_tiles_sets[c].add(t_idx)

    n_int_tiles = [len(s) for s in interior_tiles_sets]
    if hot_chunk_bypass:
        if force_hot_frac is not None:
            is_hot = list(allowed_hot)
        else:
            # ZERO-THRESHOLD RULE: bypass chunk c iff n_interior_tiles_allocated(c) == 0!
            is_hot = [(n_int_tiles[c] > 0) for c in range(K)]
            if not any(is_hot):
                is_hot[int(np.argmax(chunk_mass))] = True
    else:
        is_hot = [True] * K

    return [np.nonzero(u)[0].tolist() for u in used], is_hot, n_int_tiles, round(norm_ent, 4)


def select_spans_single_chunk(
    scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 4, w_tail: int = 4, span_w: int = 16
) -> List[int]:
    w_head = min(w_head, L_c)
    w_tail = min(w_tail, max(0, L_c - w_head))
    target = max(w_head + w_tail, min(L_c, int(round(keep_ratio * L_c))))
    if target >= L_c:
        return list(range(L_c))
    used = np.zeros(L_c, dtype=bool)
    used[:w_head] = True
    if w_tail > 0:
        used[L_c - w_tail :] = True
    rem = target - int(used.sum())
    sc = np.asarray(scores_1d, dtype=np.float64)
    sc = sc - float(sc.min()) + 1e-6
    while rem > 0:
        avail = ~used
        if not avail.any():
            break
        w = min(span_w, L_c)
        ps_s = np.empty(L_c + 1, dtype=np.float64); ps_s[0] = 0.0
        np.cumsum(sc * avail, out=ps_s[1:])
        ps_n = np.empty(L_c + 1, dtype=np.int64); ps_n[0] = 0
        np.cumsum(avail.astype(np.int64), out=ps_n[1:])
        win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
        valid = (win_n > 0) & (win_n <= rem)
        if not valid.any():
            w = min(rem, L_c)
            win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
            valid = (win_n > 0) & (win_n <= rem)
            if not valid.any():
                break
        st = int(np.argmax(np.where(valid, win_s / np.maximum(win_n, 1), -1.0)))
        added = int((~used[st : st + w]).sum())
        used[st : st + w] = True
        rem -= added
    return np.nonzero(used)[0].tolist()


def allocate_global_qbudget_spans(
    sal_per_chunk: Sequence[np.ndarray], keep_ratio: float = 0.15, w_head: int = 4, w_tail: int = 4, span_w: int = 16
) -> List[List[int]]:
    K = len(sal_per_chunk)
    lens = [len(s) for s in sal_per_chunk]
    L_tot = sum(lens)
    B_tot = max(1, min(L_tot, int(round(keep_ratio * L_tot))))
    used, scs = [], []
    for c, L_c in enumerate(lens):
        u = np.zeros(L_c, dtype=bool)
        wh, wt = min(w_head, L_c), min(w_tail, max(0, L_c - w_head))
        u[:wh] = True
        if wt > 0:
            u[L_c - wt :] = True
        used.append(u)
        s = np.asarray(sal_per_chunk[c], dtype=np.float64)
        scs.append(s - float(s.min()) + 1e-6)
    rem = B_tot - sum(int(u.sum()) for u in used)
    while rem > 0:
        best_r, best_c, best_st, best_w = -1.0, -1, 0, 0
        for c in range(K):
            avail = ~used[c]
            if not avail.any():
                continue
            L_c = lens[c]
            w = min(span_w, L_c)
            ps_s = np.empty(L_c + 1, dtype=np.float64); ps_s[0] = 0.0
            np.cumsum(scs[c] * avail, out=ps_s[1:])
            ps_n = np.empty(L_c + 1, dtype=np.int64); ps_n[0] = 0
            np.cumsum(avail.astype(np.int64), out=ps_n[1:])
            ws, wn = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
            v = (wn > 0) & (wn <= rem)
            if not v.any():
                w = min(rem, L_c)
                ws, wn = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
                v = (wn > 0) & (wn <= rem)
                if not v.any():
                    continue
            rates = np.where(v, ws / np.maximum(wn, 1), -1.0)
            st = int(np.argmax(rates))
            if float(rates[st]) > best_r:
                best_r, best_c, best_st, best_w = float(rates[st]), c, st, w
        if best_c < 0:
            break
        add = int((~used[best_c][best_st : best_st + best_w]).sum())
        used[best_c][best_st : best_st + best_w] = True
        rem -= add
    return [np.nonzero(u)[0].tolist() for u in used]


# ============================================================================
# 2. CHUNKWISE MAMBA-2 SSD, GDN WY, TWO-STAGE LSE ATTENTION & HYBRID ADAPTER
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor, B_in: torch.Tensor, C_in: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None, chunk_size: int = 64,
):
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev, orig_dtype = x.device, x.dtype
    dA = (dt.float() * A.float().view(1, 1, H)).clamp(min=-60.0, max=0.0)
    log_alpha_total = dA.sum(dim=1)
    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur, lab = mamba2_ssd_chunkwise(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                chunk_size=chunk_size,
            )
            ys_blk.append(yb)
            log_a_sum = log_a_sum + lab
        return torch.cat(ys_blk, dim=1), S_cur, log_a_sum

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        x_p, B_p, C_p = F.pad(x, (0, 0, 0, 0, 0, pad)), F.pad(B_in, (0, 0, 0, 0, 0, pad)), F.pad(C_in, (0, 0, 0, 0, 0, pad))
        dt_p, dA_p = F.pad(dt_eff, (0, 0, 0, pad)), F.pad(dA, (0, 0, 0, pad))
    else:
        x_p, B_p, C_p, dt_p, dA_p = x, B_in, C_in, dt_eff, dA

    n_chunks = (L + pad) // chunk_size
    B_h = B_p.repeat_interleave(H // G, dim=2) if G != H else B_p
    C_h = C_p.repeat_interleave(H // G, dim=2) if G != H else C_p

    x_dt = (x_p.float() * dt_p.unsqueeze(-1)).view(Bsz, n_chunks, chunk_size, H, P).permute(0, 1, 3, 2, 4)
    B_c = B_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    C_c = C_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    dA_c = dA_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)

    dA_cs = dA_c.cumsum(dim=-1)
    tril_mask, _, _ = _get_chunk_masks(dev, chunk_size)
    diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)
    L_mat = torch.where(tril_mask, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))
    Y_diag = torch.matmul(torch.matmul(C_c, B_c.transpose(-1, -2)) * L_mat, x_dt)

    decay_to_end = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(min=-60.0, max=0.0))
    chunk_states = torch.matmul(x_dt.transpose(-1, -2), B_c * decay_to_end.unsqueeze(-1))
    chunk_decay = torch.exp(dA_cs[..., -1].clamp(min=-60.0, max=0.0))
    decay_from_start = torch.exp(dA_cs.clamp(min=-60.0, max=0.0))

    S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Y_off_list = []
    for ci in range(n_chunks):
        Y_off_list.append(torch.matmul(C_c[:, ci] * decay_from_start[:, ci].unsqueeze(-1), S_cur.transpose(-1, -2)))
        S_cur = chunk_decay[:, ci, :, None, None] * S_cur + chunk_states[:, ci]

    Y_all = (Y_diag + torch.stack(Y_off_list, dim=1)).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, P)[:, :L]
    Y_all = Y_all + x.float() * D_skip.float().view(1, 1, H, 1)
    return Y_all.to(orig_dtype), S_cur, log_alpha_total


def gdn_wy_chunkwise(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, g_in: torch.Tensor, beta_in: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64, return_phi: bool = False,
):
    Bsz, L, H, D = q_in.shape
    dev, orig_dtype = q_in.device, q_in.dtype

    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v = v_in.float()
    g = g_in.float().clamp(min=-60.0, max=0.0)
    log_alpha_total = g.sum(dim=1)
    beta = beta_in.float() if write_mask is None else (beta_in.float() * write_mask.float().unsqueeze(-1))

    if L > 512:
        S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        Phi_acc = torch.eye(D, dtype=torch.float32, device=dev).view(1, 1, D, D).expand(Bsz, H, D, D).clone() if return_phi else None
        os_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            ob, S_cur, lab, phib = gdn_wy_chunkwise(
                q_in[:, s0:e0], k_in[:, s0:e0], v_in[:, s0:e0], g_in[:, s0:e0], beta_in[:, s0:e0],
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                chunk_size=chunk_size, return_phi=return_phi,
            )
            os_blk.append(ob)
            log_a_sum = log_a_sum + lab
            if return_phi and Phi_acc is not None and phib is not None:
                Phi_acc = torch.matmul(phib, Phi_acc)
        return torch.cat(os_blk, dim=1), S_cur, log_a_sum, Phi_acc

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q_p, k_p, v_p = F.pad(q, (0, 0, 0, 0, 0, pad)), F.pad(k, (0, 0, 0, 0, 0, pad)), F.pad(v, (0, 0, 0, 0, 0, pad))
        g_p, b_p = F.pad(g, (0, 0, 0, pad)), F.pad(beta, (0, 0, 0, pad))
    else:
        q_p, k_p, v_p, g_p, b_p = q, k, v, g, beta

    n_chunks = (L + pad) // chunk_size
    q_c = q_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    k_c = k_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    v_c = v_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    g_c = g_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)
    b_c = b_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)

    g_cs = g_c.cumsum(dim=-1)
    tril_inc, tril_strict, eye_c = _get_chunk_masks(dev, chunk_size)
    diff = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
    G_strict = torch.where(tril_strict, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))
    G_inc = torch.where(tril_inc, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))

    A_sys = eye_c + (b_c.unsqueeze(-1) * G_strict * torch.matmul(k_c, k_c.transpose(-1, -2)))
    rhs_u = b_c.unsqueeze(-1) * v_c
    rhs_w = (b_c * torch.exp(g_cs.clamp(min=-60.0, max=0.0))).unsqueeze(-1) * k_c
    sol_uw = torch.linalg.solve_triangular(A_sys, torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True)
    u_c, w_c = sol_uw[..., :D], sol_uw[..., D:]

    QK_G = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_inc
    exp_g_cs = torch.exp(g_cs.clamp(min=-60.0, max=0.0))
    exp_g_end = torch.exp(g_cs[..., -1].clamp(min=-60.0, max=0.0))
    k_dec = k_c * torch.exp((g_cs[..., -1:] - g_cs).clamp(min=-60.0, max=0.0)).unsqueeze(-1)

    S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Phi_cur = torch.eye(D, dtype=torch.float32, device=dev).view(1, 1, D, D).expand(Bsz, H, D, D).clone() if return_phi else None

    o_list = []
    for ci in range(n_chunks):
        v_new = u_c[:, ci] - torch.matmul(w_c[:, ci], S_cur)
        o_list.append(torch.matmul(QK_G[:, ci], v_new) + torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur))
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)
        if return_phi:
            Phi_cur = exp_g_end[:, ci, :, None, None] * Phi_cur - torch.matmul(k_dec[:, ci].transpose(-1, -2), torch.matmul(w_c[:, ci], Phi_cur))

    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur, log_alpha_total, Phi_cur


def _sdpa_lse_t4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float):
    if q.device.type == "cuda":
        res = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal, scale=scale
        )
        return res[0], res[1][:, :, : q.shape[2]].float()
    # Exact CPU fallback for NB_CPU_SELFTEST=1
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    if is_causal:
        Lq, Lk = q.shape[2], k.shape[2]
        cm = torch.triu(torch.ones((Lq, Lk), dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(cm, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    out = torch.matmul(probs, v.float()).to(q.dtype)
    return out, lse


@torch.inference_mode()
def two_stage_attn_append_lse(q, K_pref, V_pref, K_self, V_self, scale: float):
    n_rep = q.shape[1] // K_pref.shape[1]
    Kp = K_pref.repeat_interleave(n_rep, dim=1) if n_rep > 1 else K_pref
    Vp = V_pref.repeat_interleave(n_rep, dim=1) if n_rep > 1 else V_pref
    Ks = K_self.repeat_interleave(n_rep, dim=1) if n_rep > 1 else K_self
    Vs = V_self.repeat_interleave(n_rep, dim=1) if n_rep > 1 else V_self
    o1, lse1 = _sdpa_lse_t4(q, Kp, Vp, is_causal=False, scale=scale)
    o2, lse2 = _sdpa_lse_t4(q, Ks, Vs, is_causal=True, scale=scale)
    m = torch.maximum(lse1, lse2)
    e1, e2 = (lse1 - m).exp(), (lse2 - m).exp()
    denom = e1 + e2
    out = ((o1.float() * e1.unsqueeze(-1) + o2.float() * e2.unsqueeze(-1)) / denom.unsqueeze(-1)).to(q.dtype)
    return out, m + torch.log(denom.clamp(min=1e-12))


def score_int8_tile_centroids(
    q_b: torch.Tensor,
    centroid_list: Sequence[Dict[str, torch.Tensor]],
    n_rep: int,
    hd: int,
    scale: float,
    nope_start: int = 0,
    real_lens: Optional[Sequence[int]] = None,
) -> List[torch.Tensor]:
    """
    Exact bit-identical INT8 tile-centroid salience scoring (pre-RoPE / NoPE slice).
    Used by BOTH normal probe layers AND the exit-layer shortcut (which skips k/v/SDPA/o_proj/MLP!).
    """
    Bsz, _, L, _ = q_b.shape
    q_route = q_b[:, :, :, nope_start:]
    route_scale = scale * math.sqrt(float(hd) / float(hd - nope_start)) if nope_start > 0 else scale
    extra_scores: List[torch.Tensor] = []
    for b in range(Bsz):
        rl = L if real_lens is None else int(real_lens[b])
        c_dict = centroid_list[b]
        mu = c_dict["q"].to(device=q_route.device, dtype=q_route.dtype) * c_dict["s"].to(device=q_route.device, dtype=q_route.dtype)
        mu_rep = mu.transpose(0, 1).repeat_interleave(n_rep, dim=0)  # [H, N_tiles, d_r]
        qb = q_route[b, :, :rl, :]  # [H, rl, d_r]
        logits_c = torch.matmul(qb, mu_rep.transpose(-1, -2)).float() * route_scale
        probs_c = torch.softmax(logits_c, dim=-1).amax(dim=1)  # [H, N_tiles]
        sm, sx = probs_c.mean(dim=0), probs_c.amax(dim=0)
        extra_scores.append(0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8)))
    return extra_scores


class HybridAdapter:
    """HF-exact hybrid adapter (Granite-4 Mamba-2 & Qwen3.5 GDN) with zero view-leak & exit-layer shortcut."""

    def __init__(self, model, tokenizer, family: str, device: torch.device):
        self.model, self.tok, self.family, self.dev = model, tokenizer, family, device
        if family == "granite":
            self.lm, self.cfg = model.model, model.config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, l in enumerate(self.layers) if l.mamba is not None]
            self.attn_layers = [i for i, l in enumerate(self.layers) if l.self_attn is not None]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult = float(getattr(self.lm, "embedding_multiplier", 1.0))
            self.logits_scale = float(getattr(model, "logits_scaling", 1.0))
            self.use_rope = (getattr(self.cfg, "position_embedding_type", "rope") != "nope") and (
                getattr(self.lm, "rotary_emb", None) is not None
            )
            m0 = self.layers[self.rec_layers[0]].mamba
            self.n_rec_heads = int(m0.num_heads)
            self.rec_d1 = int(m0.head_dim)
            self.rec_d2 = int(m0.ssm_state_size)
            self.conv_dim = int(m0.conv_dim)
            self.k_conv = int(m0.conv_kernel_size)
            # Edit #1: Uniform tile_tokens = 16 across ALL models (Granite M=2 {15,25} INT8 = 0.8057% Full KV, < 1.0%!)
            self.probe_layers = [li for li in self.attn_layers if li > self.first_attn_layer][:2]
            self.tile_tokens = 16
            self.centroid_nope_only = False
            self.rotary_dim = 0
        else:
            self.lm = model.model.language_model
            self.cfg = model.config.text_config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "linear_attention"]
            self.attn_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "linear_attention"]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult, self.logits_scale, self.use_rope = 1.0, 1.0, True
            m0 = self.layers[self.rec_layers[0]].linear_attn
            self.n_rec_heads = int(m0.num_v_heads)
            self.rec_d1 = int(m0.head_k_dim)
            self.rec_d2 = int(m0.head_v_dim)
            self.conv_dim = int(m0.conv_dim)
            self.k_conv = int(m0.conv_kernel_size)
            # Qwen3.5 8 Attn layers {3,7,11,15,19,23,27,31} -> M=2 {11,15}, 16-tok NoPE-192 INT8 (0.2960% Full KV)
            deep = [li for li in self.attn_layers if li > self.first_attn_layer]
            self.probe_layers = [li for li in (11, 15) if li in deep] or deep[:2]
            self.tile_tokens = 16
            self.centroid_nope_only = True
            self.rotary_dim = 64

        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.deep_attn_layers = [li for li in self.attn_layers if li > self.first_attn_layer]
        self.probe_set = set(self.probe_layers)
        self.ee_stop_layer = max(self.probe_layers) if self.probe_layers else self.first_attn_layer
        # Phase-1 SDPA layers strictly BEFORE ee_stop_layer (Granite {15}, Qwen3.5 {7, 11})!
        self.phase1_sdpa_layers = [li for li in self.deep_attn_layers if li < self.ee_stop_layer]
        self.phase2_rest_layers = [li for li in self.deep_attn_layers if li >= self.ee_stop_layer]

        a0 = self.layers[self.attn_layers[0]].self_attn
        self.n_attn_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(a0, "head_dim", self.cfg.hidden_size // self.n_attn_heads))
        self.hidden_size = int(self.cfg.hidden_size)
        self.dtype = self.lm.embed_tokens.weight.dtype

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lm.embed_tokens(ids)
        return h * self.embed_mult if self.embed_mult != 1.0 else h

    def to_logits_last(self, h: torch.Tensor) -> torch.Tensor:
        lg = self.model.lm_head(self.lm.norm(h[:, -1:, :])).float()[:, -1, :]
        return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg

    def to_logits_all(self, h: torch.Tensor) -> torch.Tensor:
        lg = self.model.lm_head(self.lm.norm(h)).float()
        return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos: torch.Tensor):
        B = x_ref.shape[0]
        p2 = pos.view(1, -1).expand(B, -1).contiguous() if pos.ndim == 1 else pos.contiguous()
        if self.family == "qwen35":
            return self.lm.rotary_emb(x_ref[:, :1, :1, :1], p2.unsqueeze(0).expand(3, B, -1).contiguous())
        return self.lm.rotary_emb(x_ref, p2)

    @staticmethod
    def _apply_rope_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        sin = sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        rdim = cos.shape[-1]
        xr = x[..., :rdim]
        half = rdim // 2
        out = xr * cos + torch.cat((-xr[..., half:], xr[..., :half]), dim=-1) * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

    def shift_kv_rope(self, K: torch.Tensor, delta: int) -> torch.Tensor:
        if (not self.use_rope) or delta == 0:
            return K
        cos, sin = self._rope_cos_sin(K, torch.full((K.shape[2],), int(delta), dtype=torch.long, device=K.device))
        return self._apply_rope_partial(K, cos, sin)

    def _mlp_block(self, layer, h: torch.Tensor) -> torch.Tensor:
        xn = layer.post_attention_layernorm(h)
        if self.family == "granite":
            out = layer.shared_mlp(xn)
            if getattr(layer, "has_experts", False) and layer.block_sparse_moe is not None:
                out = out + layer.block_sparse_moe(xn)
            return h + out * float(layer.residual_multiplier)
        return h + layer.mlp(xn)

    def _gdn_norm(self, m, co: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if not hasattr(m, "_rd_norm_z"):
            m._rd_norm_z = len(inspect.signature(m.norm.forward).parameters) >= 2
        return m.norm(co, z) if m._rd_norm_z else (m.norm(co) * F.silu(z))

    def empty_state(self, B: int = 1):
        Hs, Cs, KVs = {}, {}, {}
        for li in self.rec_layers:
            Hs[li] = torch.zeros((B, self.n_rec_heads, self.rec_d1, self.rec_d2), dtype=torch.float32, device=self.dev)
            Cs[li] = None
        for li in self.attn_layers:
            KVs[li] = (
                torch.empty((B, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.dev),
                torch.empty((B, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.dev),
            )
        return Hs, Cs, KVs

    @staticmethod
    def _quantize_tile_centroids_int8(k_raw_bhsd: torch.Tensor, tile_tokens: int, nope_start: int = 0) -> Dict[str, torch.Tensor]:
        k_use = k_raw_bhsd[0, :, :, nope_start:].float()
        H_kv, L, d_r = k_use.shape
        n_tiles = (L + tile_tokens - 1) // tile_tokens
        means = torch.empty((n_tiles, H_kv, d_r), dtype=torch.float32, device=k_raw_bhsd.device)
        for ti in range(n_tiles):
            s0, e0 = ti * tile_tokens, min(L, (ti + 1) * tile_tokens)
            means[ti] = k_use[:, s0:e0, :].mean(dim=1)
        scale = means.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q_int8 = (means / scale).round().clamp(-127, 127).to(torch.int8).contiguous().clone()
        s_fp16 = scale.half().contiguous().clone()
        return {"q": q_int8, "s": s_fp16}

    @torch.inference_mode()
    def run_rec_layer(
        self, li: int, h: torch.Tensor, H_in: torch.Tensor, conv_prev: Optional[torch.Tensor],
        conv_map=None, first_pos_is_zero: bool = True, write_mask: Optional[torch.Tensor] = None,
        return_phi: bool = False, real_lens: Optional[List[int]] = None,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        meta: Dict[str, Any] = {}

        if self.family == "granite":
            m = layer.mamba
            gate, hbc, dt_raw = m.in_proj(xn).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            hbc_t = hbc.transpose(1, 2)
            pad_w = int(m.conv_kernel_size) - 1
            if conv_map is not None:
                conv_out = apply_single_call_isolated_conv1d(m.conv1d, hbc_t, conv_map, conv_prev, first_pos_is_zero)
                if real_lens is None:
                    new_conv = (
                        hbc_t[:, :, -pad_w:].detach().contiguous().clone()
                        if hbc_t.shape[-1] >= pad_w
                        else F.pad(hbc_t, (pad_w - hbc_t.shape[-1], 0)).detach().contiguous().clone()
                    )
                else:
                    ncs = [
                        F.pad(hbc_t[b : b + 1, :, max(0, rl - pad_w) : rl], (max(0, pad_w - min(rl, pad_w)), 0))
                        for b, rl in enumerate(real_lens)
                    ]
                    new_conv = torch.cat(ncs, dim=0).detach().contiguous().clone()
            else:
                w_dt = m.conv1d.weight.dtype
                if conv_prev is not None:
                    cin = torch.cat([conv_prev[:, :, -pad_w:].to(w_dt), hbc_t.to(w_dt)], dim=-1)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                    if real_lens is None:
                        new_conv = cin[:, :, -pad_w:].detach().contiguous().clone()
                    else:
                        new_conv = torch.cat([cin[b : b + 1, :, rl : rl + pad_w] for b, rl in enumerate(real_lens)], dim=0).detach().contiguous().clone()
                else:
                    cin = hbc_t.to(w_dt)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=pad_w, groups=m.conv_dim)[:, :, :L]
                    if real_lens is None:
                        new_conv = (
                            cin[:, :, -pad_w:].detach().contiguous().clone()
                            if cin.shape[-1] >= pad_w
                            else F.pad(cin, (pad_w - cin.shape[-1], 0)).detach().contiguous().clone()
                        )
                    else:
                        ncs = [
                            F.pad(cin[b : b + 1, :, max(0, rl - pad_w) : rl], (max(0, pad_w - min(rl, pad_w)), 0))
                            for b, rl in enumerate(real_lens)
                        ]
                        new_conv = torch.cat(ncs, dim=0).detach().contiguous().clone()

            conv_act = m.act(conv_out).to(xn.dtype).transpose(1, 2)
            x_s, B_s, C_s = torch.split(conv_act, [m.intermediate_size, m.n_groups * m.ssm_state_size, m.n_groups * m.ssm_state_size], dim=-1)
            dt = F.softplus(dt_raw.float() + m.dt_bias.float())
            if getattr(m, "time_step_limit", None) is not None:
                dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            if real_lens is not None:
                for b, rl in enumerate(real_lens):
                    if rl < L:
                        dt[b, rl:, :] = 0.0
            A = -torch.exp(m.A_log.float())
            y, H_out, log_a = mamba2_ssd_chunkwise(
                x_s.view(Bsz, L, m.num_heads, m.head_dim),
                B_s.view(Bsz, L, m.n_groups, m.ssm_state_size),
                C_s.view(Bsz, L, m.n_groups, m.ssm_state_size),
                dt, A, m.D, H_in=H_in, write_mask=write_mask, chunk_size=64,
            )
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            meta["log_alpha"] = log_a.detach()
            return self._mlp_block(layer, residual + out * float(layer.residual_multiplier)), H_out, new_conv, meta

        # Qwen3.5 GDN
        m = layer.linear_attn
        mqkv = m.in_proj_qkv(xn).transpose(1, 2)
        z = m.in_proj_z(xn).reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        beta = m.in_proj_b(xn).float().sigmoid()
        g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(xn).float() + m.dt_bias.float())
        if real_lens is not None:
            for b, rl in enumerate(real_lens):
                if rl < L:
                    g[b, rl:, :] = 0.0
                    beta[b, rl:, :] = 0.0
        pad_w = int(m.conv_kernel_size) - 1
        if conv_map is not None:
            conv_out = apply_single_call_isolated_conv1d(m.conv1d, mqkv, conv_map, conv_prev, first_pos_is_zero)
            if real_lens is None:
                new_conv = (
                    mqkv[:, :, -pad_w:].detach().contiguous().clone()
                    if mqkv.shape[-1] >= pad_w
                    else F.pad(mqkv, (pad_w - mqkv.shape[-1], 0)).detach().contiguous().clone()
                )
            else:
                ncs = [
                    F.pad(mqkv[b : b + 1, :, max(0, rl - pad_w) : rl], (max(0, pad_w - min(rl, pad_w)), 0))
                    for b, rl in enumerate(real_lens)
                ]
                new_conv = torch.cat(ncs, dim=0).detach().contiguous().clone()
        else:
            w_dt = m.conv1d.weight.dtype
            if conv_prev is not None:
                cin = torch.cat([conv_prev[:, :, -pad_w:].to(w_dt), mqkv.to(w_dt)], dim=-1)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                if real_lens is None:
                    new_conv = cin[:, :, -pad_w:].detach().contiguous().clone()
                else:
                    new_conv = torch.cat([cin[b : b + 1, :, rl : rl + pad_w] for b, rl in enumerate(real_lens)], dim=0).detach().contiguous().clone()
            else:
                cin = mqkv.to(w_dt)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=pad_w, groups=m.conv_dim)[:, :, :L]
                if real_lens is None:
                    new_conv = (
                        cin[:, :, -pad_w:].detach().contiguous().clone()
                        if cin.shape[-1] >= pad_w
                        else F.pad(cin, (pad_w - cin.shape[-1], 0)).detach().contiguous().clone()
                    )
                else:
                    ncs = [
                        F.pad(cin[b : b + 1, :, max(0, rl - pad_w) : rl], (max(0, pad_w - min(rl, pad_w)), 0))
                        for b, rl in enumerate(real_lens)
                    ]
                    new_conv = torch.cat(ncs, dim=0).detach().contiguous().clone()

        from transformers.activations import ACT2FN
        conv_act = ACT2FN[m.activation](conv_out).to(xn.dtype).transpose(1, 2)
        q_s, k_s, v_s = torch.split(conv_act, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        G_rep = m.num_v_heads // m.num_k_heads
        q_hv = q_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        k_hv = k_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        v_hv = v_s.reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        core_out, H_out, log_a, Phi_s = gdn_wy_chunkwise(
            q_hv, k_hv, v_hv, g, beta, H_in=H_in, write_mask=write_mask, chunk_size=64, return_phi=return_phi
        )
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        meta["log_alpha"] = log_a.detach()
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach()
        return self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1))), H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(
        self,
        li: int,
        h: torch.Tensor,
        sel_local_idx: Optional[torch.Tensor],
        cur_p: int,
        K_pref: Optional[torch.Tensor],
        V_pref: Optional[torch.Tensor],
        K_doc_shifted: Optional[torch.Tensor] = None,
        V_doc_ref: Optional[torch.Tensor] = None,
        write_mask: Optional[torch.Tensor] = None,
        return_ctx_salience: Optional[Tuple[int, int]] = None,
        return_k_raw: bool = False,
        centroid_list: Optional[List[Dict[str, torch.Tensor]]] = None,
        exit_after_centroid: bool = False,
        real_lens: Optional[List[int]] = None,
        paged_pool: Optional[PagedKVPool] = None,
        block_table: Optional[List[int]] = None,
        seq_len_total: Optional[int] = None,
        kv_valid_mask: Optional[torch.Tensor] = None,
    ):
        layer = self.layers[li]
        a = layer.self_attn
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        nh, nkv, hd = self.n_attn_heads, self.n_kv_heads, self.head_dim
        n_rep = nh // nkv

        qp = a.q_proj(xn)
        if qp.shape[-1] == 2 * nh * hd:
            q_raw, gate = torch.chunk(qp.view(Bsz, L, nh, 2 * hd), 2, dim=-1)
            gate = gate.reshape(Bsz, L, nh * hd)
        else:
            q_raw, gate = qp.view(Bsz, L, nh, hd), None
        if getattr(a, "q_norm", None) is not None:
            q_raw = a.q_norm(q_raw)
        q_b = q_raw.transpose(1, 2)

        scale = (
            float(getattr(a, "scaling", getattr(self.cfg, "attention_multiplier", hd ** -0.5)))
            if self.family == "granite"
            else float(getattr(a, "scaling", None) or (hd ** -0.5))
        )

        # EXIT-LAYER SHORTCUT: At ee_stop_layer, exit RIGHT AFTER q_proj + INT8 centroids!
        # Skips k_proj, v_proj, KV gather, SDPA over V_full, gate, o_proj, and MLP (BIT-IDENTICAL scores!).
        if centroid_list is not None and exit_after_centroid:
            nope_start = self.rotary_dim if self.centroid_nope_only else 0
            extra_scores = score_int8_tile_centroids(
                q_b, centroid_list, n_rep=n_rep, hd=hd, scale=scale, nope_start=nope_start, real_lens=real_lens
            )
            return None, None, None, extra_scores

        k_raw = a.k_proj(xn).view(Bsz, L, nkv, hd)
        v_raw = a.v_proj(xn).view(Bsz, L, nkv, hd)
        if getattr(a, "k_norm", None) is not None:
            k_raw = a.k_norm(k_raw)
        k_b, v_b = k_raw.transpose(1, 2), v_raw.transpose(1, 2)

        if self.use_rope:
            abs_pos = torch.arange(cur_p, cur_p + L, dtype=torch.long, device=self.dev) if sel_local_idx is None else (sel_local_idx + int(cur_p))
            cos, sin = self._rope_cos_sin(q_b, abs_pos)
            q_rot, k_rot = self._apply_rope_partial(q_b, cos, sin), self._apply_rope_partial(k_b, cos, sin)
        else:
            q_rot, k_rot = q_b, k_b

        # Path 0: Non-exit Stage-0 probe layer (scores INT8 centroids + advances h via SDPA over K_in, V_in!)
        if centroid_list is not None:
            nope_start = self.rotary_dim if self.centroid_nope_only else 0
            extra_scores = score_int8_tile_centroids(
                q_b, centroid_list, n_rep=n_rep, hd=hd, scale=scale, nope_start=nope_start, real_lens=real_lens
            )
            if paged_pool is not None and block_table is not None:
                assert Bsz == 1 and seq_len_total is not None
                K_in, V_in = paged_pool.gather_sequence_kv(li, block_table, int(seq_len_total))
            else:
                K_in, V_in = K_pref, V_pref
            if K_in is None or K_in.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot.repeat_interleave(n_rep, 1), v_b.repeat_interleave(n_rep, 1), is_causal=True, scale=scale)
            else:
                attn_out, _ = two_stage_attn_append_lse(q_rot, K_in, V_in, k_rot, v_b, scale)
            attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            out = a.o_proj(attn_out)
            h_next = self._mlp_block(layer, residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out))
            return h_next, K_pref, V_pref, extra_scores

        # Path 1: PagedKVPool (block_size=16) zero-copy in-place slot_mapping execution
        if paged_pool is not None and block_table is not None:
            assert Bsz == 1, "PagedKVPool path expects single seq per call"
            has_holes = (kv_valid_mask is not None) and (not bool(kv_valid_mask.all().item()))
            if sel_local_idx is None:
                if seq_len_total is not None and K_pref is None and return_k_raw is False and kv_valid_mask is None and cur_p >= int(seq_len_total):
                    # Read-only probe SDPA against cached context in PagedKVPool (does NOT overwrite pool!)
                    K_ctx, V_ctx = paged_pool.gather_sequence_kv(li, block_table, int(seq_len_total))
                    attn_out, _ = two_stage_attn_append_lse(q_rot, K_ctx, V_ctx, k_rot, v_b, scale)
                else:
                    paged_pool.write_contiguous(li, block_table, cur_p, k_rot, v_b)
                    total_len = cur_p + L
                    K_all, V_all = paged_pool.gather_sequence_kv(li, block_table, total_len)
                    if has_holes:
                        k_pos = torch.arange(total_len, device=self.dev).unsqueeze(0)
                        q_pos = torch.arange(cur_p, cur_p + L, device=self.dev).unsqueeze(1)
                        vm = kv_valid_mask[:total_len].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
                        Kp, Vp = K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1)
                        attn_out = (
                            F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=((k_pos <= q_pos) & vm), scale=scale)
                            if L <= 256
                            else torch.cat([
                                F.scaled_dot_product_attention(
                                    q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp,
                                    attn_mask=((k_pos <= q_pos[qs : min(qs + 256, L)]) & vm), scale=scale,
                                )
                                for qs in range(0, L, 256)
                            ], dim=2)
                        )
                    elif cur_p == 0:
                        attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1), is_causal=True, scale=scale)
                    elif L == 1:
                        attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1), is_causal=False, scale=scale)
                    else:
                        attn_out, _ = two_stage_attn_append_lse(q_rot, K_all[:, :, :cur_p], V_all[:, :, :cur_p], k_rot, v_b, scale)
            else:
                abs_p = sel_local_idx + int(cur_p)
                paged_pool.overwrite_sparse_slots(li, block_table, abs_p, k_rot, v_b, write_mask=write_mask)
                total_len = int(seq_len_total) if seq_len_total is not None else int(abs_p.max().item()) + 1
                K_all, V_all = paged_pool.gather_sequence_kv(li, block_table, total_len)
                k_pos = torch.arange(total_len, device=self.dev).unsqueeze(0)
                q_pos = abs_p.unsqueeze(1)
                am = (k_pos <= q_pos)
                if has_holes:
                    am = am & kv_valid_mask[:total_len].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
                Kp, Vp = K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1)
                attn_out = (
                    F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=am, scale=scale)
                    if L <= 256
                    else torch.cat([
                        F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=am[qs : min(qs + 256, L)], scale=scale)
                        for qs in range(0, L, 256)
                    ], dim=2)
                )
            attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            out = a.o_proj(attn_out)
            h_next = self._mlp_block(layer, residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out))
            return h_next, None, None, (k_b if return_k_raw else None)

        # Path 2: Dense / batched KV execution (supports 1D & 2D kv_valid_mask for heterogeneous B >= 1!)
        lse_all = None
        has_holes_d = (kv_valid_mask is not None) and (not bool(kv_valid_mask.all().item()))
        if sel_local_idx is None:
            if has_holes_d:
                K_all = torch.cat([K_pref, k_rot], 2) if K_pref.shape[2] > 0 else k_rot
                V_all = torch.cat([V_pref, v_b], 2) if K_pref.shape[2] > 0 else v_b
                total_len = int(K_all.shape[2])
                Kp, Vp = K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1)
                if kv_valid_mask.ndim == 2:
                    k_pos = torch.arange(total_len, device=self.dev).view(1, 1, 1, total_len)
                    q_pos = torch.arange(cur_p, cur_p + L, device=self.dev).view(1, 1, L, 1)
                    vm = kv_valid_mask[:, :total_len].to(device=self.dev, dtype=torch.bool).view(Bsz, 1, 1, total_len)
                    am = (k_pos <= q_pos) & vm
                    attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=am, scale=scale)
                else:
                    k_pos = torch.arange(total_len, device=self.dev).unsqueeze(0)
                    q_pos = torch.arange(cur_p, cur_p + L, device=self.dev).unsqueeze(1)
                    vm = kv_valid_mask[:total_len].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
                    attn_out = (
                        F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=((k_pos <= q_pos) & vm), scale=scale)
                        if L <= 256
                        else torch.cat([
                            F.scaled_dot_product_attention(
                                q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp,
                                attn_mask=((k_pos <= q_pos[qs : min(qs + 256, L)]) & vm), scale=scale,
                            )
                            for qs in range(0, L, 256)
                        ], dim=2)
                    )
            elif K_pref.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot.repeat_interleave(n_rep, 1), v_b.repeat_interleave(n_rep, 1), is_causal=True, scale=scale)
                K_all, V_all = k_rot, v_b
            elif L == 1 and return_ctx_salience is None:
                K_all, V_all = torch.cat([K_pref, k_rot], 2), torch.cat([V_pref, v_b], 2)
                attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1), is_causal=False, scale=scale)
            else:
                attn_out, lse_all = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
                K_all, V_all = torch.cat([K_pref, k_rot], 2), torch.cat([V_pref, v_b], 2)
        else:
            K_doc = K_doc_shifted.to(self.dev).clone()
            V_doc = V_doc_ref.to(self.dev).clone()
            if sel_local_idx.ndim == 1:
                if write_mask is not None:
                    pay = write_mask[0] > 0.5
                    K_doc[:, :, sel_local_idx[pay], :] = k_rot[:, :, pay, :]
                    V_doc[:, :, sel_local_idx[pay], :] = v_b[:, :, pay, :]
                else:
                    K_doc[:, :, sel_local_idx, :] = k_rot
                    V_doc[:, :, sel_local_idx, :] = v_b
                K_all, V_all = torch.cat([K_pref, K_doc], 2), torch.cat([V_pref, V_doc], 2)
                k_pos = torch.arange(K_all.shape[2], device=self.dev).unsqueeze(0)
                q_pos = (sel_local_idx + cur_p).unsqueeze(1)
                am = (k_pos <= q_pos)
                if has_holes_d:
                    am = am & kv_valid_mask[: K_all.shape[2]].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
                Kp, Vp = K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1)
                attn_out = (
                    F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=am, scale=scale)
                    if L <= 256
                    else torch.cat([
                        F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=am[qs : min(qs + 256, L)], scale=scale)
                        for qs in range(0, L, 256)
                    ], dim=2)
                )
            else:
                for b in range(Bsz):
                    pay_b = (write_mask[b] > 0.5) if write_mask is not None else torch.ones((L,), dtype=torch.bool, device=self.dev)
                    K_doc[b : b + 1, :, sel_local_idx[b, pay_b], :] = k_rot[b : b + 1, :, pay_b, :]
                    V_doc[b : b + 1, :, sel_local_idx[b, pay_b], :] = v_b[b : b + 1, :, pay_b, :]
                K_all, V_all = torch.cat([K_pref, K_doc], 2), torch.cat([V_pref, V_doc], 2)
                k_pos = torch.arange(K_all.shape[2], device=self.dev).view(1, 1, 1, -1)
                q_pos = (sel_local_idx + cur_p).view(Bsz, 1, L, 1)
                am = (k_pos <= q_pos)
                if has_holes_d:
                    vm = kv_valid_mask[:, : K_all.shape[2]].to(device=self.dev, dtype=torch.bool).view(Bsz, 1, 1, -1)
                    am = am & vm
                attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, 1), V_all.repeat_interleave(n_rep, 1), attn_mask=am, scale=scale)

        extra: Any = k_b if return_k_raw else None
        if return_ctx_salience is not None:
            lo_c, hi_c = return_ctx_salience
            L_ctx = hi_c - lo_c
            K_ctx_t = K_pref[:, :, lo_c:hi_c, :].repeat_interleave(n_rep, 1).transpose(-1, -2)
            mx = torch.zeros((Bsz, nh, L_ctx), dtype=torch.float32, device=self.dev)
            for qs in range(0, L, 64):
                qe = min(qs + 64, L)
                pb = torch.exp(((torch.matmul(q_rot[:, :, qs:qe], K_ctx_t) * scale).float() - lse_all[:, :, qs:qe].unsqueeze(-1)).clamp(min=-40.0, max=0.0))
                mx = torch.maximum(mx, pb.amax(dim=2))
            sm, sx = mx.mean(1), mx.amax(1)
            extra = 0.5 * (sm / sm.mean(-1, keepdim=True).clamp(min=1e-8)) + 0.5 * (sx / sx.mean(-1, keepdim=True).clamp(min=1e-8))

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_next = self._mlp_block(layer, residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out))
        return h_next, K_all, V_all, extra

    @torch.inference_mode()
    def full_prefill(
        self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0,
        chunked_if_large: bool = False, return_all_logits: bool = False,
        real_lens: Optional[List[int]] = None, first_layer_valid_mask: Optional[torch.Tensor] = None,
    ):
        B, L = ids.shape
        if chunked_if_large and L > 1024 and not return_all_logits:
            if Hs_in is None:
                Hs, Cs, KVs = self.empty_state(B)
            else:
                Hs = {k: v.clone() for k, v in Hs_in.items()}
                Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
                KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}
            cp, lg = start_pos, None
            for s0 in range(0, L, 1024):
                e0 = min(s0 + 1024, L)
                Hs, Cs, KVs, lg = self.full_prefill(
                    ids[:, s0:e0], Hs, Cs, KVs, start_pos=cp, chunked_if_large=False,
                    first_layer_valid_mask=first_layer_valid_mask,
                )
                cp += (e0 - s0)
            return Hs, Cs, KVs, lg

        if Hs_in is None:
            Hs, Cs, KVs = self.empty_state(B)
        else:
            Hs = {k: v.clone() for k, v in Hs_in.items()}
            Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
            KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}

        h = self.embed(ids)
        for li in range(self.n_layers):
            if li in self.rec_set:
                h, Ho, co, _ = self.run_rec_layer(li, h, Hs[li], Cs[li], real_lens=real_lens)
                Hs[li], Cs[li] = Ho, co
            else:
                Kp, Vp = KVs[li]
                vm = first_layer_valid_mask if li == self.first_attn_layer else None
                h, Ka, Va, _ = self.run_attn_layer(li, h, None, start_pos, Kp, Vp, kv_valid_mask=vm)
                KVs[li] = (Ka, Va)
        if return_all_logits:
            return Hs, Cs, KVs, self.to_logits_all(h)
        if real_lens is not None:
            h_last = torch.stack([h[b, rl - 1] for b, rl in enumerate(real_lens)], dim=0).unsqueeze(1)
            return Hs, Cs, KVs, self.to_logits_last(h_last)
        return Hs, Cs, KVs, self.to_logits_last(h)

    @torch.inference_mode()
    def full_prefill_paged(self, ids: torch.Tensor, pool: PagedKVPool):
        """Exact full_prefill writing all attention KV into PagedKVPool (block_size=16)."""
        B, L = ids.shape
        assert B == 1
        Hs, Cs, _ = self.empty_state(1)
        n_blks = (L + pool.block_size - 1) // pool.block_size
        bt = pool.alloc_blocks(n_blks)
        h = self.embed(ids)
        for li in range(self.n_layers):
            if li in self.rec_set:
                h, Ho, co, _ = self.run_rec_layer(li, h, Hs[li], Cs[li])
                Hs[li], Cs[li] = Ho, co
            else:
                h, _, _, _ = self.run_attn_layer(li, h, None, 0, None, None, paged_pool=pool, block_table=bt)
        return Hs, Cs, bt, self.to_logits_all(h)


# ============================================================================
# 3. CHUNK COMPILATION, UNIFIED ZEROSTATE-V1 ENGINE, & BASELINE EXECUTORS
# ============================================================================

@torch.inference_mode()
def compile_for_system(adp: HybridAdapter, c_ids: torch.Tensor, neutral_anchor, mode: str) -> Dict[str, Any]:
    """
    Compiles a chunk under symmetric L_A == 1 neutral delimiter anchor (ZERO view-leaks!):
      - 'zerostate_v1':     KV_deep + INT8 pre-RoPE tile centroids (0 B rec, 0 B h_ref, 0 B kv_first!)
      - 'cacheblend_href':  KV_deep + h_ref_first (0 B rec)
      - 'linearkv_prophet': KV_deep + S0 + conv (no h_ref)
      - 'tail_replay':      KV_first + KV_deep + h_ref_first (0 B rec; exact arXiv:2608.30310 cache!)
      - 'hypic':            KV_first + KV_deep + S0 + conv + alpha/Phi (symmetric anchored!)
    """
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor

    if mode == "hypic":
        hz = adp.embed(c_ids)
        kv_deep, kv_first, S0, conv, alpha, Phi = {}, {}, {}, {}, {}, {}
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_A[li], Cs_A[li], return_phi=(adp.family == "qwen35"))
                if adp.family == "granite":
                    al = torch.exp(meta["log_alpha"][0].clamp(min=-60.0, max=0.0))
                    alpha[li] = al.half().contiguous().clone()
                    s0_pure = Ho[0] - al[:, None, None] * Hs_A[li][0]
                else:
                    phi_m = meta["Phi"][0]
                    Phi[li] = phi_m.half().contiguous().clone()
                    s0_pure = Ho[0] - torch.matmul(phi_m, Hs_A[li][0])
                S0[li] = s0_pure.half().contiguous().clone()
                conv[li] = co.detach().contiguous().clone()
            else:
                Kp, Vp = KVs_A[li]
                hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, L_A, Kp, Vp)
                pair = (
                    Ka[:, :, L_A:, :].detach().contiguous().clone(),
                    Va[:, :, L_A:, :].detach().contiguous().clone(),
                )
                if li > adp.first_attn_layer:
                    kv_deep[li] = pair
                else:
                    kv_first[li] = pair
        return {
            "ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A,
            "kv_doc": kv_deep, "kv_first": kv_first,
            "S0": S0, "conv": conv, "alpha": alpha, "Phi": Phi,
        }

    need_rec = mode in ("linearkv_cb", "linearkv_prophet")
    need_href = mode in ("cacheblend_href", "tail_replay", "linearkv_cb")
    need_kv_first = (mode == "tail_replay")
    need_cent = (mode == "zerostate_v1")

    h = adp.embed(c_ids)
    kv_doc, kv_first, centroids, S0, conv = {}, {}, {}, {}, {}
    href = None
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, Ho, co, _ = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li])
            if need_rec and li > adp.first_attn_layer:
                S0[li] = Ho[0].half().contiguous().clone()
                conv[li] = co.detach().contiguous().clone()
        else:
            Kp, Vp = KVs_A[li]
            want_k_raw = need_cent and (li in adp.probe_set)
            h, Ka, Va, k_raw_b = adp.run_attn_layer(li, h, None, L_A, Kp, Vp, return_k_raw=want_k_raw)
            if li > adp.first_attn_layer:
                kv_doc[li] = (
                    Ka[:, :, L_A:, :].detach().contiguous().clone(),
                    Va[:, :, L_A:, :].detach().contiguous().clone(),
                )
                if want_k_raw:
                    nope_start = adp.rotary_dim if adp.centroid_nope_only else 0
                    centroids[li] = adp._quantize_tile_centroids_int8(k_raw_b, adp.tile_tokens, nope_start=nope_start)
            elif li == adp.first_attn_layer:
                if need_href:
                    href = h[0].detach().contiguous().clone()
                if need_kv_first:
                    kv_first[li] = (
                        Ka[:, :, L_A:, :].detach().contiguous().clone(),
                        Va[:, :, L_A:, :].detach().contiguous().clone(),
                    )

    out: Dict[str, Any] = {"ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A, "kv_doc": kv_doc}
    if need_cent:
        out["centroids"] = centroids
        out["probe_layers"] = list(adp.probe_layers)
        out["tile_tokens"] = adp.tile_tokens
        out["nope_only"] = adp.centroid_nope_only
    if need_kv_first:
        out["kv_first"] = kv_first
    if href is not None:
        out["h_ref_first"] = href
    if need_rec:
        out["S0"] = S0
        out["conv"] = conv
    return out


@torch.inference_mode()
def run_pagedroute_ee_probe_unified(
    adp: HybridAdapter,
    Hp0,
    Cp0,
    KVp0,
    pcs_batch: List[List[Dict]],
    q_ids_list: List[torch.Tensor],
    L_sys: int,
    fused_sdpa: bool = True,
    use_exit_layer_opt: bool = True,
    paged_pool: Optional[PagedKVPool] = None,
    block_table: Optional[List[int]] = None,
    shifted_kvs_batch: Optional[List[List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]]] = None,
) -> List[List[np.ndarray]]:
    """
    UNIFIED Early-Exit PagedRoute Stage-0 Probe (supports B >= 1 heterogeneous variable-length queries!):
      - `fused_sdpa=True` (PRIMARY UNIFIED ZeroState-V1): runs SDPA over cached doc KV at early deep layers
        `li < ee_stop_layer` (zero-copy directly from PagedKVPool when B==1, ZERO duplicate torch.cat!),
        and scores real INT8 tile centroids at `probe_layers`.
      - `use_exit_layer_opt=True`: at `li == ee_stop_layer`, exits RIGHT AFTER q_proj + INT8 centroid matmul,
        skipping k_proj/v_proj/KV_full SDPA/o_proj/MLP (BIT-IDENTICAL tile scores!).
      - `fused_sdpa=False` (QueryOnly_EE reference): attends ONLY to KVp0 during Stage 0.
    """
    dev = adp.dev
    B = len(pcs_batch)
    q_caps = [subsample_query_for_probe(q, max_q=64) for q in q_ids_list]
    q_lens = [int(q.shape[1]) for q in q_caps]
    max_lq = max(q_lens)
    q_pad = torch.zeros((B, max_lq), dtype=torch.long, device=dev)
    for b, qb in enumerate(q_caps):
        q_pad[b, : q_lens[b]] = qb[0]

    req_tile_offs: List[List[int]] = []
    req_cent_by_layer: Dict[int, List[Dict[str, torch.Tensor]]] = {li: [] for li in adp.probe_layers}
    L_ctxs = [sum(pc["len"] for pc in pcs_b) for pcs_b in pcs_batch]
    for b, pcs_b in enumerate(pcs_batch):
        offs = [0]
        for pc in pcs_b:
            offs.append(offs[-1] + int(pc["centroids"][adp.probe_layers[0]]["q"].shape[0]))
        req_tile_offs.append(offs)
        for li in adp.probe_layers:
            req_cent_by_layer[li].append({
                "q": torch.cat([pc["centroids"][li]["q"] for pc in pcs_b], dim=0),
                "s": torch.cat([pc["centroids"][li]["s"] for pc in pcs_b], dim=0),
            })

    # If B > 1 and fused_sdpa without PagedKVPool, assemble [B, H_kv, L_sys + L_ctx, D] ONLY for phase1_sdpa_layers (< ee_stop_layer!)
    use_pool_read = (fused_sdpa and paged_pool is not None and block_table is not None and B == 1)
    K_cat, V_cat = {}, {}
    if fused_sdpa and not use_pool_read:
        for li in adp.phase1_sdpa_layers:
            k_reqs, v_reqs = [], []
            for b, pcs_b in enumerate(pcs_batch):
                kl, vl = [KVp0[li][0]], [KVp0[li][1]]
                cp = L_sys
                for c, pc in enumerate(pcs_b):
                    if shifted_kvs_batch is not None:
                        Ks, Vd = shifted_kvs_batch[b][c][li]
                    else:
                        Ks = adp.shift_kv_rope(pc["kv_doc"][li][0], cp - pc["L_A"])
                        Vd = pc["kv_doc"][li][1]
                    kl.append(Ks); vl.append(Vd)
                    cp += pc["len"]
                k_reqs.append(torch.cat(kl, dim=2))
                v_reqs.append(torch.cat(vl, dim=2))
            K_cat[li] = torch.cat(k_reqs, dim=0)
            V_cat[li] = torch.cat(v_reqs, dim=0)

    sal_acc = [torch.zeros((req_tile_offs[b][-1],), dtype=torch.float32, device=dev) for b in range(B)]
    h = adp.embed(q_pad)
    total_ctx_0 = L_sys + max(L_ctxs)

    for li in range(adp.ee_stop_layer + 1):
        if li in adp.rec_set:
            H_in = Hp0[li].expand(B, -1, -1, -1) if B > 1 else Hp0[li]
            C_in = (Cp0[li].expand(B, -1, -1) if (Cp0[li] is not None and B > 1) else Cp0[li])
            h, _, _, _ = adp.run_rec_layer(li, h, H_in, C_in, real_lens=(q_lens if B > 1 else None))
        elif li == adp.first_attn_layer:
            Kp = KVp0[li][0].expand(B, -1, -1, -1) if B > 1 else KVp0[li][0]
            Vp = KVp0[li][1].expand(B, -1, -1, -1) if B > 1 else KVp0[li][1]
            h, _, _, _ = adp.run_attn_layer(li, h, None, total_ctx_0, Kp, Vp)
        elif li in adp.probe_set:
            is_exit = use_exit_layer_opt and (li == adp.ee_stop_layer)
            if is_exit:
                _, _, _, sc_list = adp.run_attn_layer(
                    li, h, None, total_ctx_0, None, None,
                    centroid_list=req_cent_by_layer[li], exit_after_centroid=True,
                    real_lens=(q_lens if B > 1 else None),
                )
                for b in range(B):
                    sal_acc[b] = sal_acc[b] + sc_list[b]
                break
            if use_pool_read:
                h, _, _, sc_list = adp.run_attn_layer(
                    li, h, None, total_ctx_0, None, None,
                    centroid_list=req_cent_by_layer[li], exit_after_centroid=False,
                    real_lens=(q_lens if B > 1 else None),
                    paged_pool=paged_pool, block_table=block_table, seq_len_total=total_ctx_0,
                )
            else:
                if fused_sdpa and li in K_cat:
                    K_in, V_in = K_cat[li], V_cat[li]
                else:
                    K_in = KVp0[li][0].expand(B, -1, -1, -1) if B > 1 else KVp0[li][0]
                    V_in = KVp0[li][1].expand(B, -1, -1, -1) if B > 1 else KVp0[li][1]
                h, _, _, sc_list = adp.run_attn_layer(
                    li, h, None, total_ctx_0, K_in, V_in,
                    centroid_list=req_cent_by_layer[li], exit_after_centroid=False,
                    real_lens=(q_lens if B > 1 else None),
                )
            for b in range(B):
                sal_acc[b] = sal_acc[b] + sc_list[b]
        else:
            # Non-probe deep attn layer < ee_stop_layer (e.g., layer 7 on Qwen3.5!)
            if use_pool_read:
                h, _, _, _ = adp.run_attn_layer(
                    li, h, None, total_ctx_0, None, None,
                    paged_pool=paged_pool, block_table=block_table, seq_len_total=total_ctx_0,
                )
            else:
                if fused_sdpa and li in K_cat:
                    K_in, V_in = K_cat[li], V_cat[li]
                else:
                    K_in = KVp0[li][0].expand(B, -1, -1, -1) if B > 1 else KVp0[li][0]
                    V_in = KVp0[li][1].expand(B, -1, -1, -1) if B > 1 else KVp0[li][1]
                h, _, _, _ = adp.run_attn_layer(li, h, None, total_ctx_0, K_in, V_in)

    del K_cat, V_cat
    n_p = max(1, len(adp.probe_layers))
    out_all: List[List[np.ndarray]] = []
    for b in range(B):
        sc_b = (sal_acc[b] / n_p).cpu().numpy()
        offs = req_tile_offs[b]
        out_all.append([sc_b[offs[c] : offs[c + 1]] for c in range(len(pcs_batch[b]))])
    return out_all


@torch.inference_mode()
def run_deep_query_probe_v40(adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int):
    """V40 Full-Depth Reference Probe (all layers, all deep K tokens)."""
    dev, K = adp.dev, len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    offs = [0]
    for lc in lens:
        offs.append(offs[-1] + lc)
    skvs = [{} for _ in range(K)]
    Kc, Vc = {}, {}
    for li in adp.deep_attn_layers:
        kl, vl = [KVp0[li][0]], [KVp0[li][1]]
        cp = L_sys
        for c, pc in enumerate(pcs):
            Ks = adp.shift_kv_rope(pc["kv_doc"][li][0], cp - pc["L_A"])
            Vd = pc["kv_doc"][li][1]
            skvs[c][li] = (Ks, Vd)
            kl.append(Ks); vl.append(Vd)
            cp += pc["len"]
        Kc[li], Vc[li] = torch.cat(kl, 2), torch.cat(vl, 2)
    h = adp.embed(q_ids)
    sal = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
        elif li == adp.first_attn_layer:
            h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        else:
            h, _, _, s_li = adp.run_attn_layer(li, h, None, L_sys + L_ctx, Kc[li], Vc[li], return_ctx_salience=(L_sys, L_sys + L_ctx))
            sal = sal + s_li[0]
    del Kc, Vc
    sc = (sal / max(1, len(adp.deep_attn_layers))).cpu().numpy()
    return [sc[offs[c] : offs[c + 1]] for c in range(K)], skvs


@torch.inference_mode()
def run_e2e_zerostate_v1_unified(
    adp: HybridAdapter,
    Hp0,
    Cp0,
    KVp0,
    pcs: List[Dict],
    suf_ids: torch.Tensor,
    L_sys: int,
    keep_ratio: float = 0.15,
    fused_sdpa: bool = True,
    hot_chunk_bypass: bool = True,
    force_hot_frac: Optional[float] = None,
    paged_pool: Optional[PagedKVPool] = None,
    return_breakdown: bool = False,
    return_state_for_gen: bool = False,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """
    ONE UNIFIED NON-FRANKEN METHOD (`ZeroState-V1`):
      - Stage 0: PagedRoute_FusedSDPA_INT8_EE with exit-layer optimization & zero-copy PagedKVPool (NO duplicate torch.cat!)
      - Allocation: ZeroTile-HotStage1-Bypass (ZERO entropy thresholds: bypass chunk c iff n_interior_tiles_allocated(c) == 0)
      - Stage 1: Hot chunks full L0..L_first, cold chunks 8-tok seam bypass with 0 B kv_first & -inf first_valid_mask
      - Stage 2: Freeze (L_char = 0) + write_preroll = False + block_size = 16 in-place slot_mapping overwrite
      - Stage 3: Final query suffix prefill -> logit_0 (or state for greedy generation!)
    """
    dev, K = adp.dev, len(pcs)
    chunk_lens = [pc["len"] for pc in pcs]
    total_ctx_len = L_sys + sum(chunk_lens)
    L_q_suf = int(suf_ids.shape[1])

    use_ev = return_breakdown and dev.type == "cuda"
    ev = [torch.cuda.Event(True) for _ in range(6)] if use_ev else None
    t_cpu: List[float] = []

    def _mark(idx: int):
        if use_ev:
            ev[idx].record()
        else:
            t_cpu.append(time.perf_counter() * 1000.0)

    _mark(0)
    # Populate PagedKVPool ONCE (zero-copy shared across Stage 0, Stage 2, and Stage 3!)
    bt: Optional[List[int]] = None
    if paged_pool is not None:
        n_blks = (total_ctx_len + L_q_suf + paged_pool.block_size - 1) // paged_pool.block_size
        bt = paged_pool.alloc_blocks(n_blks)
        for li in adp.attn_layers:
            paged_pool.write_contiguous(li, bt, 0, KVp0[li][0], KVp0[li][1])
        cp_init = L_sys
        for pc in pcs:
            for li in adp.deep_attn_layers:
                Ks = adp.shift_kv_rope(pc["kv_doc"][li][0], cp_init - pc["L_A"])
                paged_pool.write_contiguous(li, bt, cp_init, Ks, pc["kv_doc"][li][1])
            cp_init += pc["len"]
    _mark(1)

    try:
        # --- STAGE 0: Unified FusedSDPA_INT8_EE Probe (with exit-layer skip!) + ZeroTile Alloc ---
        tile_scores = run_pagedroute_ee_probe_unified(
            adp, Hp0, Cp0, KVp0, [pcs], [suf_ids], L_sys,
            fused_sdpa=fused_sdpa, use_exit_layer_opt=True,
            paged_pool=paged_pool, block_table=bt,
        )[0]
        pre_sels, is_hot, n_int_tiles, norm_ent = allocate_block16_zerotile(
            tile_scores, chunk_lens, tile_tokens=adp.tile_tokens, keep_ratio=keep_ratio,
            block_size=16, w_head=4, w_tail=4, hot_chunk_bypass=hot_chunk_bypass, force_hot_frac=force_hot_frac,
        )
        _mark(2)

        Hm = {k: v.clone() for k, v in Hp0.items()}
        Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
        KVm = None if (paged_pool is not None and bt is not None) else {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

        first_valid_mask = torch.zeros((total_ctx_len + L_q_suf,), dtype=torch.bool, device=dev)
        first_valid_mask[:L_sys] = True
        if paged_pool is not None and bt is not None:
            cp_z = L_sys
            for c_i, pc in enumerate(pcs):
                if not is_hot[c_i]:
                    paged_pool.zero_range(adp.first_attn_layer, bt, cp_z, pc["len"])
                cp_z += pc["len"]

        # --- STAGE 1 (0 .. L_first) ---
        stage1_h_sel = []
        cp = L_sys
        for c_idx, pc in enumerate(pcs):
            L_c = pc["len"]
            sel = pre_sels[c_idx]
            # UNIFIED: write_preroll = False!
            p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=False)
            p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
            w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
            cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
            first_zero = (len(p_pos) > 0 and p_pos[0] == 0)

            if is_hot[c_idx]:
                first_valid_mask[cp : cp + L_c] = True
                h = adp.embed(pc["ids"])
                for li in range(adp.first_attn_layer + 1):
                    if li in adp.rec_set:
                        h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                        Hm[li], Cm[li] = Ho, co
                    else:
                        vm_cur = first_valid_mask[: cp + L_c]
                        if paged_pool is not None and bt is not None:
                            h, _, _, _ = adp.run_attn_layer(li, h, None, cp, None, None, paged_pool=paged_pool, block_table=bt, kv_valid_mask=vm_cur)
                        else:
                            Kp, Vp = KVm[li]
                            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp, Kp, Vp, kv_valid_mask=vm_cur)
                            KVm[li] = (Ka, Va)
                h_sel = h[:, p_pos_t, :]
            else:
                # ZeroTile COLD CHUNK BYPASS: run ONLY 8 seam tokens, mask interior with -inf (0 B kv_first!)
                pay_c = w_mask_t[0] > 0.5
                first_valid_mask[cp + p_pos_t[pay_c]] = True
                h_sel = adp.embed(pc["ids"][:, p_pos_t])
                for li in range(adp.first_attn_layer + 1):
                    if li in adp.rec_set:
                        h_sel, Ho, co, _ = adp.run_rec_layer(
                            li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t,
                        )
                        Hm[li], Cm[li] = Ho, co
                    else:
                        vm_cur = first_valid_mask[: cp + L_c]
                        if paged_pool is not None and bt is not None:
                            h_sel, _, _, _ = adp.run_attn_layer(
                                li, h_sel, p_pos_t, cp, None, None, write_mask=w_mask_t,
                                paged_pool=paged_pool, block_table=bt, seq_len_total=cp + L_c, kv_valid_mask=vm_cur,
                            )
                        else:
                            Kp, Vp = KVm[li]
                            K_z = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                            V_z = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                            h_sel, Ka, Va, _ = adp.run_attn_layer(
                                li, h_sel, p_pos_t, cp, Kp, Vp, K_z, V_z, write_mask=w_mask_t, kv_valid_mask=vm_cur,
                            )
                            KVm[li] = (Ka, Va)
            stage1_h_sel.append((h_sel, p_pos_t, w_mask_t, cmap, first_zero, cp))
            cp += L_c
        _mark(3)

        # --- STAGE 2: Freeze (L_char=0) + write_preroll=False + In-Place slot_mapping ---
        for c_idx, pc in enumerate(pcs):
            h_sel, p_pos_t, w_mask_t, cmap, first_zero, cp_c = stage1_h_sel[c_idx]
            L_c, L_A = pc["len"], pc["L_A"]
            for li in range(adp.first_attn_layer + 1, adp.n_layers):
                if li in adp.rec_set:
                    h_sel, Ho, co, _ = adp.run_rec_layer(
                        li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t,
                    )
                    Hm[li], Cm[li] = Ho, co
                else:
                    if paged_pool is not None and bt is not None:
                        h_sel, _, _, _ = adp.run_attn_layer(
                            li, h_sel, p_pos_t, cp_c, None, None, write_mask=w_mask_t,
                            paged_pool=paged_pool, block_table=bt, seq_len_total=cp_c + L_c,
                        )
                    else:
                        Ks = adp.shift_kv_rope(pc["kv_doc"][li][0], cp_c - L_A)
                        Vd = pc["kv_doc"][li][1]
                        Kp, Vp = KVm[li]
                        h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp_c, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                        KVm[li] = (Ka, Va)
        _mark(4)

        # --- STAGE 3: Final Query Suffix Prefill ---
        first_valid_mask[total_ctx_len : total_ctx_len + L_q_suf] = True
        hq = adp.embed(suf_ids)
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                hq, Ho, co, _ = adp.run_rec_layer(li, hq, Hm[li], Cm[li])
                Hm[li], Cm[li] = Ho, co
            else:
                vm_q = first_valid_mask if li == adp.first_attn_layer else None
                if paged_pool is not None and bt is not None:
                    hq, _, _, _ = adp.run_attn_layer(
                        li, hq, None, total_ctx_len, None, None, paged_pool=paged_pool, block_table=bt, kv_valid_mask=vm_q,
                    )
                else:
                    Kp, Vp = KVm[li]
                    hq, Ka, Va, _ = adp.run_attn_layer(li, hq, None, total_ctx_len, Kp, Vp, kv_valid_mask=vm_q)
                    KVm[li] = (Ka, Va)
        lg0 = adp.to_logits_last(hq)
        _mark(5)

        if return_state_for_gen:
            # Materialize dense KV for easy autoregressive greedy decoding in Step 2.1 Accuracy Lock
            if paged_pool is not None and bt is not None:
                KV_gen = {li: paged_pool.gather_sequence_kv(li, bt, total_ctx_len + L_q_suf) for li in adp.attn_layers}
            else:
                KV_gen = KVm
            ret_obj: Any = (Hm, Cm, KV_gen, lg0, first_valid_mask, total_ctx_len + L_q_suf)
        else:
            ret_obj = lg0
    finally:
        if paged_pool is not None and bt is not None:
            paged_pool.free_blocks(bt)

    bd = None
    if return_breakdown:
        bypassed = K - int(sum(is_hot))
        # Read-only seam-exclusion diagnostic (ZERO change to allocate_block16_zerotile routing or R3A<->R3B parity!)
        strict_excl_seams_tiles = [
            len({idx // 16 for idx in pre_sels[c_i] if 1 <= (idx // 16) <= ((chunk_lens[c_i] + 15) // 16) - 2})
            for c_i in range(K)
        ]
        diag_excl_seam_byp_pct = round(100.0 * sum(1 for x in strict_excl_seams_tiles if x == 0) / max(1, K), 2)
        if use_ev:
            ev[5].synchronize()
            bd = {
                "T_kv_load_ms": round(ev[0].elapsed_time(ev[1]), 2),
                "T_probe_ms": round(ev[1].elapsed_time(ev[2]), 2),
                "T_stage1_ms": round(ev[2].elapsed_time(ev[3]), 2),
                "T_stage2_ms": round(ev[3].elapsed_time(ev[4]), 2),
                "T_query_ms": round(ev[4].elapsed_time(ev[5]), 2),
                "T_sum_ms": round(ev[0].elapsed_time(ev[5]), 2),
                "hot_chunks": int(sum(is_hot)),
                "bypassed_chunks": bypassed,
                "bypass_pct": round(100.0 * bypassed / max(1, K), 2),
                "total_chunks": K,
                "interior_tiles_per_chunk": n_int_tiles,
                "interior_strict_excl_seams_tiles_per_chunk": strict_excl_seams_tiles,
                "diag_excl_seam_bypass_pct": diag_excl_seam_byp_pct,
                "norm_entropy": norm_ent,
            }
        else:
            bd = {
                "T_kv_load_ms": round(t_cpu[1] - t_cpu[0], 2),
                "T_probe_ms": round(t_cpu[2] - t_cpu[1], 2),
                "T_stage1_ms": round(t_cpu[3] - t_cpu[2], 2),
                "T_stage2_ms": round(t_cpu[4] - t_cpu[3], 2),
                "T_query_ms": round(t_cpu[5] - t_cpu[4], 2),
                "T_sum_ms": round(t_cpu[5] - t_cpu[0], 2),
                "hot_chunks": int(sum(is_hot)),
                "bypassed_chunks": bypassed,
                "bypass_pct": round(100.0 * bypassed / max(1, K), 2),
                "total_chunks": K,
                "interior_tiles_per_chunk": n_int_tiles,
                "interior_strict_excl_seams_tiles_per_chunk": strict_excl_seams_tiles,
                "diag_excl_seam_bypass_pct": diag_excl_seam_byp_pct,
                "norm_entropy": norm_ent,
            }
    return ret_obj, bd


@torch.inference_mode()
def splice_zerostate_heterog_batch(
    adp: HybridAdapter,
    Hs,
    Cs,
    KVs,
    pcs_batch: List[Dict],
    pre_sels_batch: List[List[int]],
    is_hot_batch: List[bool],
    first_valid_mask_b: torch.Tensor,
    cur_p: int,
):
    """
    Unified ZeroState-V1 Continuous Batching (B >= 1):
      - Supports per-request heterogeneous hot/cold ZeroTile Stage-1 bypass!
      - Unified Freeze (L_char=0) + write_preroll=False!
      - Bit-exact to B=1 sequential execution (KL < 1e-3, top1 = 100%)!
    """
    B, dev = len(pcs_batch), adp.dev
    L_c, L_A = pcs_batch[0]["len"], pcs_batch[0]["L_A"]

    scheds, max_lp = [], 0
    for b in range(B):
        pp, wm, _, (Lp, dst) = build_preroll_packed_schedule(pre_sels_batch[b], L_c, k_conv=adp.k_conv, write_preroll=False)
        max_lp = max(max_lp, len(pp))
        scheds.append((pp, wm, Lp, dst))

    p_pos_b = torch.zeros((B, max_lp), dtype=torch.long, device=dev)
    w_mask_b = torch.zeros((B, max_lp), dtype=torch.float32, device=dev)
    cmap_b, rl_list = [], []
    for b, (pp, wm, Lp, dst) in enumerate(scheds):
        rl = len(pp)
        rl_list.append(rl)
        ppt = torch.tensor(pp, dtype=torch.long, device=dev)
        p_pos_b[b, :rl] = ppt
        if rl < max_lp:
            p_pos_b[b, rl:] = pp[-1]
        w_mask_b[b, :rl] = torch.tensor(wm, dtype=torch.float32, device=dev)
        cmap_b.append((Lp, torch.tensor(dst, dtype=torch.long, device=dev), rl))

    # Stage 1 (0 .. L_first): heterogeneous per-request hot (full) vs cold (8-tok seam bypass + -inf mask)!
    hot_idx = [b for b in range(B) if is_hot_batch[b]]
    cold_idx = [b for b in range(B) if not is_hot_batch[b]]
    h_sel_b = torch.zeros((B, max_lp, adp.hidden_size), dtype=adp.dtype, device=dev)

    new_k_first = torch.zeros((B, adp.n_kv_heads, cur_p + L_c, adp.head_dim), dtype=adp.dtype, device=dev)
    new_v_first = torch.zeros((B, adp.n_kv_heads, cur_p + L_c, adp.head_dim), dtype=adp.dtype, device=dev)

    if hot_idx:
        for b in hot_idx:
            first_valid_mask_b[b, cur_p : cur_p + L_c] = True
        idx_t = torch.tensor(hot_idx, dtype=torch.long, device=dev)
        h_hot = adp.embed(torch.cat([pcs_batch[b]["ids"] for b in hot_idx], dim=0))
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                c_sub = Cs[li].index_select(0, idx_t) if Cs[li] is not None else None
                h_hot, Ho, co, _ = adp.run_rec_layer(li, h_hot, Hs[li].index_select(0, idx_t), c_sub)
                Hs[li].index_copy_(0, idx_t, Ho)
                if Cs[li] is None:
                    Cs[li] = torch.zeros((B, co.shape[1], co.shape[2]), dtype=co.dtype, device=dev)
                Cs[li].index_copy_(0, idx_t, co)
            else:
                Kp, Vp = KVs[li][0].index_select(0, idx_t), KVs[li][1].index_select(0, idx_t)
                vm_sub = first_valid_mask_b.index_select(0, idx_t)[:, : cur_p + L_c]
                h_hot, Ka, Va, _ = adp.run_attn_layer(li, h_hot, None, cur_p, Kp, Vp, kv_valid_mask=vm_sub)
                new_k_first.index_copy_(0, idx_t, Ka)
                new_v_first.index_copy_(0, idx_t, Va)
        for loc_i, b in enumerate(hot_idx):
            rl = rl_list[b]
            h_sel_b[b, :rl] = h_hot[loc_i, p_pos_b[b, :rl]]

    if cold_idx:
        for b in cold_idx:
            rl = rl_list[b]
            pay_c = w_mask_b[b, :rl] > 0.5
            first_valid_mask_b[b, cur_p + p_pos_b[b, :rl][pay_c]] = True
        idx_t = torch.tensor(cold_idx, dtype=torch.long, device=dev)
        max_lc = max(rl_list[b] for b in cold_idx)
        ids_c = torch.zeros((len(cold_idx), max_lc), dtype=torch.long, device=dev)
        p_pos_c = torch.zeros((len(cold_idx), max_lc), dtype=torch.long, device=dev)
        w_mask_c = torch.zeros((len(cold_idx), max_lc), dtype=torch.float32, device=dev)
        cmap_c, rl_c = [], []
        for loc_i, b in enumerate(cold_idx):
            rl = rl_list[b]
            rl_c.append(rl)
            ids_c[loc_i, :rl] = pcs_batch[b]["ids"][0, p_pos_b[b, :rl]]
            p_pos_c[loc_i, :rl] = p_pos_b[b, :rl]
            if rl < max_lc:
                p_pos_c[loc_i, rl:] = p_pos_b[b, rl - 1]
            w_mask_c[loc_i, :rl] = w_mask_b[b, :rl]
            cmap_c.append(cmap_b[b])
        h_cold = adp.embed(ids_c)
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                c_sub = Cs[li].index_select(0, idx_t) if Cs[li] is not None else None
                h_cold, Ho, co, _ = adp.run_rec_layer(
                    li, h_cold, Hs[li].index_select(0, idx_t), c_sub,
                    conv_map=cmap_c, first_pos_is_zero=True, write_mask=w_mask_c, real_lens=rl_c,
                )
                Hs[li].index_copy_(0, idx_t, Ho)
                if Cs[li] is None:
                    Cs[li] = torch.zeros((B, co.shape[1], co.shape[2]), dtype=co.dtype, device=dev)
                Cs[li].index_copy_(0, idx_t, co)
            else:
                Kp, Vp = KVs[li][0].index_select(0, idx_t), KVs[li][1].index_select(0, idx_t)
                K_z = torch.zeros((len(cold_idx), adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                V_z = torch.zeros((len(cold_idx), adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                vm_sub = first_valid_mask_b.index_select(0, idx_t)[:, : cur_p + L_c]
                h_cold, Ka, Va, _ = adp.run_attn_layer(
                    li, h_cold, p_pos_c, cur_p, Kp, Vp, K_z, V_z, write_mask=w_mask_c, kv_valid_mask=vm_sub,
                )
                new_k_first.index_copy_(0, idx_t, Ka)
                new_v_first.index_copy_(0, idx_t, Va)
        for loc_i, b in enumerate(cold_idx):
            rl = rl_list[b]
            h_sel_b[b, :rl] = h_cold[loc_i, :rl]

    KVs[adp.first_attn_layer] = (new_k_first, new_v_first)

    # Stage 2 (L_first+1 .. L-1): unified batched sparse replay (Freeze, write_preroll=False)!
    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            h_sel_b, Ho, co, _ = adp.run_rec_layer(
                li, h_sel_b, Hs[li], Cs[li], conv_map=cmap_b, first_pos_is_zero=True,
                write_mask=w_mask_b, real_lens=rl_list,
            )
            Hs[li], Cs[li] = Ho, co
        else:
            Kd_b = torch.cat([pc["kv_doc"][li][0] for pc in pcs_batch], dim=0)
            Vd_b = torch.cat([pc["kv_doc"][li][1] for pc in pcs_batch], dim=0)
            Ks_b = adp.shift_kv_rope(Kd_b, cur_p - L_A)
            Kp, Vp = KVs[li]
            h_sel_b, Ka, Va, _ = adp.run_attn_layer(li, h_sel_b, p_pos_b, cur_p, Kp, Vp, Ks_b, Vd_b, write_mask=w_mask_b)
            KVs[li] = (Ka, Va)


@torch.inference_mode()
def run_e2e_baseline(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], suf_ids: torch.Tensor, L_sys: int,
    sys_name: str, keep_ratio: float = 0.15,
) -> torch.Tensor:
    """
    Executes exact E2E baselines (including final query_suf prefill -> logit_0):
      - 'hypic':            HYPIC (w=8 seam + monoid compose, symmetric L_A==1 neutral anchor)
      - 'linearkv_prophet': Faithful LinearKV + ProphetKV (S_init = S_local^K BEFORE Stage-2 sparse replay!)
      - 'cb_vanilla':       Vanilla CacheBlend-Freeze (compute_peak_cross=False, 0 B rec)
      - 'tail_replay':      Tail-Replay (arXiv:2608.30310, KV_all + h_ref_first, replays chunk tail window)
    """
    dev, K = adp.dev, len(pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    if sys_name == "hypic":
        cp = L_sys
        for pc in pcs:
            w = min(8, pc["len"])
            sidx = torch.arange(w, dtype=torch.long, device=dev)
            h = adp.embed(pc["ids"][:, :w])
            for li in range(adp.n_layers):
                if li in adp.rec_set:
                    h, _, _, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                    if adp.family == "granite":
                        Hm[li] = pc["alpha"][li].float()[None, :, None, None] * Hm[li] + pc["S0"][li].float().unsqueeze(0)
                    else:
                        Hm[li] = torch.matmul(pc["Phi"][li].float().unsqueeze(0), Hm[li]) + pc["S0"][li].float().unsqueeze(0)
                    Cm[li] = pc["conv"][li].clone()
                else:
                    Kd, Vd = pc["kv_doc"][li] if li > adp.first_attn_layer else pc["kv_first"][li]
                    Ks = adp.shift_kv_rope(Kd, cp - pc["L_A"])
                    Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, sidx, cp, Kp, Vp, Ks, Vd)
                    KVm[li] = (Ka, Va)
            cp += pc["len"]
        _, _, _, lg0 = adp.full_prefill(suf_ids, Hm, Cm, KVm, start_pos=cp)
        return lg0

    if sys_name == "tail_replay":
        # Tail-Replay (arXiv:2608.30310): caches KV_all (incl. kv_first) + linear-layer h_ref_first
        # (storage footprint matching arXiv:2608.30310's prefix-exact KV + hidden-state cache),
        # and replays the trailing window (r=15% / min 64 tokens) of each chunk to rebuild recurrent state!
        cp = L_sys
        for pc in pcs:
            L_c, L_A = pc["len"], pc["L_A"]
            w_tail = min(L_c, max(64, int(round(keep_ratio * L_c))))
            t_start = L_c - w_tail
            sidx = torch.arange(t_start, L_c, dtype=torch.long, device=dev)
            h = adp.embed(pc["ids"][:, t_start:])
            for li in range(adp.n_layers):
                if li in adp.rec_set:
                    h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                    Hm[li], Cm[li] = Ho, co
                else:
                    Kd, Vd = pc["kv_doc"][li] if li > adp.first_attn_layer else pc["kv_first"][li]
                    Ks = adp.shift_kv_rope(Kd, cp - L_A)
                    Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, sidx, cp, Kp, Vp, Ks, Vd)
                    KVm[li] = (Ka, Va)
            cp += L_c
        _, _, _, lg0 = adp.full_prefill(suf_ids, Hm, Cm, KVm, start_pos=cp)
        return lg0

    use_qprobe = (sys_name == "linearkv_prophet")
    is_linearkv = sys_name in ("linearkv_cb", "linearkv_prophet")
    pre_sels, skvs = None, None
    if use_qprobe:
        sal_chunks, skvs = run_deep_query_probe_v40(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys)
        pre_sels = allocate_global_qbudget_spans(sal_chunks, keep_ratio=keep_ratio, w_head=4, w_tail=4, span_w=16)

    # R3-5 FAITHFUL LinearKV Alg. 1: Initialize deep recurrent state S_init = S_local^K BEFORE chunk loop!
    if is_linearkv and len(pcs) > 0:
        for li in adp.rec_layers:
            if li > adp.first_attn_layer:
                Hm[li] = pcs[-1]["S0"][li].float().unsqueeze(0).clone()
                Cm[li] = pcs[-1]["conv"][li].clone()

    cp = L_sys
    for c_idx, pc in enumerate(pcs):
        L_c, L_A = pc["len"], pc["L_A"]
        h = adp.embed(pc["ids"])
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                Hm[li], Cm[li] = Ho, co
            else:
                Kp, Vp = KVm[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp, Kp, Vp)
                KVm[li] = (Ka, Va)

        if use_qprobe:
            sel = pre_sels[c_idx]
        else:
            href = pc["h_ref_first"].float()
            dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
            sel = select_spans_single_chunk(dr.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=4, w_tail=4, span_w=16)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=False)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        h_sel = h[:, p_pos_t, :]

        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=(p_pos[0] == 0), write_mask=w_mask_t,
                )
                Hm[li], Cm[li] = Ho, co
            else:
                Ks, Vd = skvs[c_idx][li] if skvs is not None else (adp.shift_kv_rope(pc["kv_doc"][li][0], cp - L_A), pc["kv_doc"][li][1])
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVm[li] = (Ka, Va)
        cp += L_c

    _, _, _, lg0 = adp.full_prefill(suf_ids, Hm, Cm, KVm, start_pos=cp)
    return lg0


# ============================================================================
# 4. SECTION 1: LIVE PATCHED vLLM 0.35.0 POISSON SERVING + TRACK Q1
# ============================================================================

def format_granite_chat(sys_text: str, user_text: str) -> str:
    return (
        f"<|start_of_role|>system<|end_of_role|>{sys_text}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{user_text}<|end_of_text|>\n"
        f"<|start_of_role|>assistant<|end_of_role|>"
    )


def format_qwen35_chat(sys_text: str, user_text: str) -> str:
    return (
        f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def build_live_serving_workloads(
    rag_passages: Sequence[str],
    family: str = "granite",
    n_reqs: int = 48,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Builds 4 realistic multi-request serving workloads:
      1. short_prefix_agent_51250:    shared ~320-tok system prompt (< 448 & < 576!) + distinct agent queries (N=48)
      2. shifted_multiturn_45238:     4-turn dialogues shifting at non-block-aligned boundaries (N=48)
      3. reordered_rag_longbench:     real LongBench 2WikiMQA passages (4 docs/req) with reordered doc subsets (N=48)
      4. long_exact_prefix_crossover: 100% unshifted ~2K exact shared prefix crossover workload (N=32)
    """
    rng = np.random.default_rng(seed)
    fmt = format_qwen35_chat if family == "qwen35" else format_granite_chat

    # Ensure >= 12 clean ~260-word passages for Reordered RAG
    clean_docs: List[str] = []
    for p in rag_passages:
        ws = str(p).split()
        if len(ws) >= 120:
            clean_docs.append(" ".join(ws[:200]))
        if len(clean_docs) >= 12:
            break
    while len(clean_docs) < 12:
        idx = len(clean_docs)
        clean_docs.append(
            f"Passage {idx+1}: Historical archive entry {idx+101} documents the diplomatic treaty signed in "
            f"Vienna during autumn {1700 + idx * 11}. Delegates from Bohemia, Hungary, and Saxony established "
            f"trade tariffs, archival registries, and university charters across central European provinces. "
            * 5
        )

    # 1. Short-Prefix Agent (#51250): ~320-tok shared system prompt (< 448 and < 576!)
    agent_sys = (
        "You are an autonomous enterprise operations agent equipped with SQL, Search, Calendar, "
        "Ticketing, Billing, and Audit tools. Always verify record identifiers before issuing writes, "
        "cite the exact policy clause for every escalation, format outputs concisely in plain English, "
        "and never fabricate unavailable metrics. Tool schemas: "
        "search_kb(query: str, top_k: int) -> list[doc]; "
        "query_sql(table: str, filter_clause: str, limit: int) -> rows; "
        "create_ticket(priority: str, owner_team: str, summary: str) -> ticket_id; "
        "get_account_status(account_id: str, region: str) -> status_dict; "
        "schedule_review(participants: list[str], window_utc: str) -> event_id; "
        "Policy Clause A1: latency anomalies exceeding 250ms require P2 triage. "
        "Policy Clause B4: billing adjustments above 500 USD require finance sign-off. "
        "Policy Clause C9: customer exports must mask personally identifiable tokens before logging. "
        "Respond with the single next tool action and a one-sentence justification."
    )
    topics = [
        "database replication lag in eu-west-1", "invoice discrepancy on account AC-9042",
        "TLS certificate rotation for gateway-07", "cache eviction spike on shard-12",
        "OAuth token expiry in mobile SDK v4", "batch ETL timeout on warehouse_orders",
        "rate limit alert for partner API key", "search index drift on catalog_v3",
    ]
    is_qwen = (family == "qwen35")
    sys_open = "<|im_start|>system\n" if is_qwen else "<|start_of_role|>system<|end_of_role|>"
    sys_to_usr = "<|im_end|>\n<|im_start|>user\n" if is_qwen else "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>"
    usr_to_asst = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" if is_qwen else "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"

    w_51250: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        top = topics[i % len(topics)]
        user_q = f"Incident #{1000 + i}: Investigate {top} reported at minute {10 + (i % 45)} and name the first tool call."
        segs = [("agent_sys_320", sys_open + agent_sys + sys_to_usr), (f"agent_q_{i}", user_q + usr_to_asst)]
        prompt_s = fmt(agent_sys, user_q)
        assert "".join(t for _, t in segs) == prompt_s
        w_51250.append({
            "req_idx": i,
            "workload": "short_prefix_agent_51250",
            "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["agent_sys_320", f"agent_q_{i}"],
            "chunk_texts": [agent_sys, user_q],
            "is_reordered_rag": False,
        })

    # 2. Shifted-Boundary Multi-Turn (#45238): shared system + growing conversation prefixes (12 sessions x 4 turns)
    mt_sys = (
        "You are a concise technical assistant supporting multi-turn software engineering reviews. "
        "Keep every reply grounded in prior turns and answer in one to two clear sentences."
    )
    session_bases = [
        f"Session {s}: We are auditing microservice svc-{s:02d} running on Linux kernel 6.{s % 8} "
        f"with PostgreSQL 16 and Redis 7. The primary bottleneck is lock contention on table orders_{s} "
        f"during peak checkout bursts of {200 + 35 * s} requests per second across {4 + (s % 4)} replicas. "
        + (f"Benchmark note {s}: p99 query duration rose from {12 + s}ms to {95 + 4*s}ms after index rebuild. " * (1 + (s % 3)))
        for s in range(12)
    ]
    w_45238: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        sess = i % 12
        turn = i // 12  # turns 0, 1, 2, 3 -> monotonic growing prefix at shifted non-aligned boundaries!
        hist_parts = [session_bases[sess]]
        for t in range(turn):
            hist_parts.append(
                f"Turn {t+1} follow-up: Checked metric batch_{sess}_{t} showing buffer hit ratio {82 + t*3}% "
                f"and worker queue depth {5 + t*2}. What should we inspect next?"
            )
        cur_q = f"Turn {turn+1} question: Give one concrete tuning step for svc-{sess:02d} at stage {turn+1}."
        user_full = "\n".join(hist_parts + [cur_q])
        segs = [("mt_sys", sys_open + mt_sys + sys_to_usr), (f"mt_s{sess}_base", session_bases[sess])]
        for t in range(turn):
            segs.append((f"mt_s{sess}_t{t}", "\n" + hist_parts[1 + t]))
        segs.append((f"mt_s{sess}_q{turn}", "\n" + cur_q + usr_to_asst))
        prompt_s = fmt(mt_sys, user_full)
        assert "".join(t for _, t in segs) == prompt_s
        w_45238.append({
            "req_idx": i,
            "workload": "shifted_multiturn_45238",
            "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": [f"mt_sys", f"mt_s{sess}_base"] + [f"mt_s{sess}_t{t}" for t in range(turn)] + [f"mt_s{sess}_q{turn}"],
            "chunk_texts": [mt_sys, session_bases[sess]] + hist_parts[1:] + [cur_q],
            "is_reordered_rag": False,
        })

    # 3. Reordered Multi-Doc LongBench RAG: 4 docs drawn & permuted from 12-doc corpus!
    rag_sys = "Answer the question concisely based strictly on the provided passages."
    w_rag: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        perm = rng.choice(len(clean_docs), size=4, replace=False).tolist()
        doc_strs = [clean_docs[d] for d in perm]
        q_str = f"\nQuestion {i+1}: Summarize the main historical or factual detail in the first passage above in one sentence."
        user_full = "The following are given passages.\n" + "\n\n".join(doc_strs) + q_str
        segs = [("rag_sys", sys_open + rag_sys + sys_to_usr + "The following are given passages.\n")]
        for d_idx, (d_id, d_txt) in enumerate(zip(perm, doc_strs)):
            segs.append((f"doc_{d_id}", d_txt + ("\n\n" if d_idx < len(doc_strs) - 1 else "")))
        segs.append((f"rag_q_{i}", q_str + usr_to_asst))
        prompt_s = fmt(rag_sys, user_full)
        assert "".join(t for _, t in segs) == prompt_s
        w_rag.append({
            "req_idx": i,
            "workload": "reordered_rag_longbench",
            "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["rag_sys"] + [f"doc_{d}" for d in perm] + [f"rag_q_{i}"],
            "chunk_texts": [rag_sys] + doc_strs + [q_str],
            "is_reordered_rag": True,
        })

    # 4. Edit #2: Long Exact-Prefix Crossover (100% unshifted ~2K exact shared prefix -> honest crossover where stock align/Tail-Replay tie/edge ZeroState!)
    n_cross = min(32, n_reqs)
    long_prefix_body = "The following are archival reference documents.\n" + "\n\n".join(clean_docs[:10])
    long_sys = "You are a precise historical analyst. Answer the question in one concise sentence using the archival documents."
    w_cross: List[Dict[str, Any]] = []
    for i in range(n_cross):
        q_c = f"\nQuestion {i+1}: Which year, city, or charter clause is referenced in passage {(i % 10) + 1}?"
        user_full = long_prefix_body + q_c
        segs = [
            ("long_exact_prefix_2k", sys_open + long_sys + sys_to_usr + long_prefix_body),
            (f"cross_q_{i}", q_c + usr_to_asst),
        ]
        prompt_s = fmt(long_sys, user_full)
        assert "".join(t for _, t in segs) == prompt_s
        w_cross.append({
            "req_idx": i,
            "workload": "long_exact_prefix_crossover",
            "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["long_exact_prefix_2k", f"cross_q_{i}"],
            "chunk_texts": [long_sys + "\n" + long_prefix_body, q_c],
            "is_reordered_rag": False,
        })

    return {
        "short_prefix_agent_51250": w_51250,
        "shifted_multiturn_45238": w_45238,
        "reordered_rag_longbench": w_rag,
        "long_exact_prefix_crossover": w_cross,
    }


def derive_stock_align_kv_tokens_analytical(
    physical_kv_bytes: int,
    n_attn_layers: int,
    n_mamba_layers: int,
    attn_tok_bytes_per_layer: int,
    mamba_page_bytes_per_layer: int,
    align_block_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    E2-2: First-principles vLLM V1 unified hybrid BlockPool capacity (ZERO magic literals!).
    Computes exact aligned block size (`ceil_16(mamba_page / attn_tok)` unless explicitly given),
    `n_shared_groups = 1 + ceil(n_mamba / n_attn)`, `n_pool_blocks`, `n_shared_blocks`, and
    `stock_kv_tokens = n_shared_blocks * align_block_size`.
    """
    raw_bs = math.ceil(int(mamba_page_bytes_per_layer) / max(1, int(attn_tok_bytes_per_layer)))
    bs_align = int(align_block_size) if align_block_size is not None else int(((raw_bs + 15) // 16) * 16)
    page_size_bytes = max(bs_align * int(attn_tok_bytes_per_layer), int(mamba_page_bytes_per_layer))
    n_groups = 1 + math.ceil(int(n_mamba_layers) / max(1, int(n_attn_layers)))
    group_page_bytes = page_size_bytes * int(n_attn_layers)
    n_pool_blocks = int(physical_kv_bytes) // max(1, group_page_bytes)
    n_shared_blocks = n_pool_blocks // n_groups
    stock_kv_tokens = int(n_shared_blocks * bs_align)
    return {
        "align_block_size": bs_align,
        "page_size_bytes": int(page_size_bytes),
        "n_shared_groups": int(n_groups),
        "group_page_bytes": int(group_page_bytes),
        "n_pool_blocks": int(n_pool_blocks),
        "n_shared_blocks": int(n_shared_blocks),
        "stock_kv_tokens": stock_kv_tokens,
        "formula": "n_shared_blocks * align_block_size",
    }


def compute_matched_in_engine_accuracy_lock(
    vllm_30: Dict[str, Any],
    pt_30: Dict[str, Any],
    model_id: str = "ibm-granite/granite-4.0-h-micro",
) -> Dict[str, Any]:
    """
    E2-1: Cross-engine n=30 live Stock vLLM 0.35.0 full-prefill vs PyTorch eager accuracy parity lock
    computed strictly over the exact intersection of non-skipped `sample_ids`!
    """
    v_per = vllm_30.get("per_task", {})
    p_per = pt_30.get("per_task", {})
    per_task_matched: Dict[str, Any] = {}
    v_task_means, p_task_means, z_task_means = [], [], []
    matched_n_total = 0
    n_total_prompts = 0

    for task in ALL_6_TASKS:
        vt = v_per.get(task, {})
        pt = p_per.get(task, {})
        n_total_prompts += int(pt.get("n", 0))
        vllm_by_id = dict(zip(vt.get("sample_ids", []), vt.get("raw_scores", [])))
        pt_full_by_id = dict(zip(pt.get("sample_ids", []), pt.get("raw_scores_full", [])))
        pt_zs_by_id = dict(zip(pt.get("sample_ids", []), pt.get("raw_scores_zerotile", [])))
        matched_ids = sorted(set(vllm_by_id) & set(pt_full_by_id))
        assert len(matched_ids) == len(vllm_by_id), (
            f"Unmatched vLLM sample_ids on {task}: {set(vllm_by_id) - set(pt_full_by_id)}"
        )
        matched_n_total += len(matched_ids)
        if matched_ids:
            vm = float(np.mean([vllm_by_id[i] for i in matched_ids]))
            pm = float(np.mean([pt_full_by_id[i] for i in matched_ids]))
            zm = float(np.mean([pt_zs_by_id[i] for i in matched_ids]))
            v_task_means.append(vm); p_task_means.append(pm); z_task_means.append(zm)
        else:
            vm, pm, zm = 0.0, 0.0, 0.0
        per_task_matched[task] = {
            "matched_n": len(matched_ids),
            "n_total": int(pt.get("n", 0)),
            "matched_ids": matched_ids,
            "vllm_live_matched_pct": round(vm, 2),
            "pytorch_eager_matched_pct": round(pm, 2),
            "zerostate_v1_matched_pct": round(zm, 2),
            "delta_vllm_vs_pytorch_pp": round(vm - pm, 2),
        }

    v_mac = float(np.mean(v_task_means)) if v_task_means else 0.0
    p_mac = float(np.mean(p_task_means)) if p_task_means else 0.0
    z_mac = float(np.mean(z_task_means)) if z_task_means else 0.0
    delta_vp = round(v_mac - p_mac, 2)
    return {
        "model_id": model_id,
        "vllm_engine_arm": "stock_vllm_035_full_prefill",
        "verifies_full_prefill_engine_parity_only": True,
        "n_total": n_total_prompts,
        "matched_n": matched_n_total,
        "n_skipped_or_err": int(vllm_30.get("n_skipped_or_err", 0)),
        "live_vllm_035_matched_macro_pct": round(v_mac, 2),
        "pytorch_eager_matched_macro_pct": round(p_mac, 2),
        "zerostate_v1_matched_macro_pct": round(z_mac, 2),
        "delta_vllm_vs_pytorch_pp": delta_vp,
        "within_0p5pp_parity": abs(delta_vp) <= 0.5,
        "per_task_matched": per_task_matched,
    }


def _run_subproc_clean_pg(
    cmd: Sequence[str],
    env: Dict[str, str],
    timeout_sec: float,
    sleep_after_kill: float = 3.0,
) -> Tuple[int, str, str, bool]:
    """
    FIX 1: Process-group-safe subprocess runner (`start_new_session=True` + unconditional `os.killpg(..., SIGKILL)`
    on timeout AND in `finally:`) so ZERO orphaned `VLLM::Worker_TP*` GPU processes can EVER leak VRAM!
    """
    is_posix = (os.name == "posix")
    popen_kw: Dict[str, Any] = {
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if is_posix:
        popen_kw["start_new_session"] = True
    else:
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(list(cmd), **popen_kw)
    pgid: Optional[int] = None
    if is_posix:
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = proc.pid

    def _kill_group():
        if is_posix and pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        else:
            try:
                proc.kill()
            except Exception:
                pass

    timed_out = False
    stdout_s, stderr_s = "", ""
    try:
        stdout_s, stderr_s = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group()
        try:
            stdout_s, stderr_s = proc.communicate(timeout=10)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
    finally:
        # Unconditionally reap entire process group even on normal exit (catches orphaned TP/EngineCore workers!)
        _kill_group()
        try:
            if proc.poll() is None:
                proc.wait(timeout=5)
        except Exception:
            pass
        if sleep_after_kill > 0:
            time.sleep(sleep_after_kill)

    rc = -9 if timed_out else int(proc.returncode if proc.returncode is not None else -1)
    return rc, (stdout_s or ""), (stderr_s or ""), timed_out


def compute_live_stock_vs_patched_capacity_summary(
    stock_ci: Optional[Dict[str, Any]],
    smoke_ci: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    FIX 2: Computes true live Stock vLLM 0.35.0 vs Patched ZeroState-V1 capacity gains using STRICTLY
    the REAL unpatched Stock `kv_cache_size_tokens` (NEVER falls back to self-inflated patched `smoke_ci`!).
    """
    stock_kv = int((stock_ci or {}).get("kv_cache_size_tokens") or 0)
    zs_hook_kv = int((smoke_ci or {}).get("kv_cache_size_tokens") or 0)
    stock_plan = (stock_ci or {}).get("zerostate_capacity_plan") or {}
    if stock_kv <= 0:
        return {
            "stock_baseline_source": "stock_unavailable",
            "stock_live_kv_tokens": 0,
            "zs_live_hook_kv_tokens": zs_hook_kv,
            "live_vllm_035_hook_kv_tokens_gain_x": None,
            "capacity_scaling_B_8_16_32_64": None,
        }
    hook_gain = round(zs_hook_kv / stock_kv, 2) if zs_hook_kv > 0 else None
    phys_b = int(stock_plan.get("physical_kv_pool_bytes") or round(float(stock_plan.get("physical_kv_pool_mib", 0.0)) * (1024 ** 2)))
    n_attn = int(stock_plan.get("n_attn_layers") or 0)
    n_mamba = int(stock_plan.get("n_mamba_layers") or 0)
    attn_tok_b = int(stock_plan.get("attn_tok_bytes_per_layer") or 0)
    mamba_page_b = int(stock_plan.get("mamba_page_bytes_per_layer") or 0)
    if phys_b > 0 and n_attn > 0 and n_mamba > 0 and attn_tok_b > 0 and mamba_page_b > 0:
        cap_tbl = compute_capacity_scaling_table(
            physical_kv_bytes=phys_b, stock_kv_tokens=stock_kv,
            n_attn_layers=n_attn, n_mamba_layers=n_mamba,
            attn_tok_bytes_per_layer=attn_tok_b, mamba_page_bytes_per_layer=mamba_page_b,
            max_seqs_list=(8, 16, 32, 64),
        )
    else:
        cap_tbl = stock_plan.get("capacity_scaling_B_8_16_32_64")
    return {
        "stock_baseline_source": "live_unpatched_stock_vllm_035",
        "stock_live_kv_tokens": stock_kv,
        "zs_live_hook_kv_tokens": zs_hook_kv,
        "live_vllm_035_hook_kv_tokens_gain_x": hook_gain,
        "capacity_scaling_B_8_16_32_64": cap_tbl,
    }


def compute_capacity_scaling_table(
    physical_kv_bytes: int,
    stock_kv_tokens: int,
    n_attn_layers: int,
    n_mamba_layers: int,
    attn_tok_bytes_per_layer: int,
    mamba_page_bytes_per_layer: int,
    max_seqs_list: Sequence[int] = (8, 16, 32, 64),
) -> List[Dict[str, Any]]:
    """
    Edit #2: Exact scratchpad-adjusted capacity table across max_num_seqs B in {8, 16, 32, 64}!
    Transparently reports how O(B) EphemeralMambaScratchpad (B+1 slots) + tile=16 INT8 centroids scale capacity.
    """
    cent_frac = 0.008057 if n_attn_layers <= 4 else 0.002960
    zs_blk_bytes = 16 * attn_tok_bytes_per_layer * n_attn_layers
    rows: List[Dict[str, Any]] = []
    for B in max_seqs_list:
        slots = int(B) + 1
        scratch_b = slots * n_mamba_layers * mamba_page_bytes_per_layer
        rem_b = max(0, int(physical_kv_bytes) - scratch_b)
        avail_kv = int(rem_b / (1.0 + cent_frac))
        zs_blocks = avail_kv // max(1, zs_blk_bytes)
        zs_tokens = int(zs_blocks * 16)
        rows.append({
            "max_num_seqs_B": int(B),
            "scratch_slots": slots,
            "scratchpad_mib": round(scratch_b / (1024 ** 2), 2),
            "centroid_reserved_mib": round((rem_b - avail_kv) / (1024 ** 2), 2),
            "remaining_kv_mib": round(avail_kv / (1024 ** 2), 2),
            "zs_num_blocks_16": int(zs_blocks),
            "zs_kv_tokens": zs_tokens,
            "stock_kv_tokens": int(stock_kv_tokens),
            "capacity_gain_x": round(zs_tokens / max(1, int(stock_kv_tokens)), 2),
        })
    return rows


def generate_poisson_arrivals(n_reqs: int, lam_rps: float, seed: int = 42) -> List[float]:
    """Deterministic Poisson arrival timestamps (seconds from t=0)."""
    rng = np.random.default_rng(seed + int(round(lam_rps * 100)))
    inter = rng.exponential(scale=1.0 / max(1e-6, float(lam_rps)), size=n_reqs)
    ts = np.cumsum(inter)
    ts = ts - ts[0]  # First request arrives at t = 0.0
    return [round(float(x), 4) for x in ts]


def hash_prefix_blocks_exact_1tok(chunk_ids_lens: Sequence[Tuple[str, int]], block_size: int) -> List[bytes]:
    """Exact 1-token-resolution cumulative prefix block hashes (matches vLLM V1 BlockPool hashing!)."""
    tok_stream: List[str] = []
    for cid, clen in chunk_ids_lens:
        for k in range(int(clen)):
            tok_stream.append(f"{cid}:{k}")
    n_full = len(tok_stream) // block_size
    digests: List[bytes] = []
    parent = b"\x00" * 16
    for bi in range(n_full):
        h = hashlib.blake2b(parent, digest_size=16)
        h.update("|".join(tok_stream[bi * block_size : (bi + 1) * block_size]).encode("utf-8"))
        parent = h.digest()
        digests.append(parent)
    return digests


def hash_pic_blocks_block16(chunk_ids_lens: Sequence[Tuple[str, int]], block_size: int = 16) -> List[bytes]:
    """Position-independent (ZeroState-V1 PIC) block-16 hashes per chunk."""
    digests: List[bytes] = []
    for cid, clen in chunk_ids_lens:
        for bi in range(int(clen) // block_size):
            digests.append(hashlib.blake2b(f"pic:{cid}:{bi}".encode("utf-8"), digest_size=16).digest())
    return digests


def _build_live_vllm_serving_worker_script(
    model_id: str,
    gpu_id: int,
    backend: Optional[str],
    zero_state_env: int,
    workloads_json_path: str,
    lambdas: Sequence[float],
    max_num_seqs: int = 16,
    limit_mm_zero: bool = False,
    flex_block_mn: Optional[int] = None,
    smoke_only: bool = False,
    tp_size: int = 1,
    gpu_mem_util: float = 0.80,
    cuda_visible_devices: Optional[str] = None,
    acc_lock_prompts_json_path: Optional[str] = None,
    max_model_len: int = 4096,
) -> str:
    """
    Generates an isolated subprocess script booting live vLLM 0.35.0 (`VLLM_USE_V1=1`) on `gpu_id` (or `TP=2`),
    enforcing deduplicated physical KV pool bytes (< total GPU mem), 0-NaN fluent text (min_tokens=4),
    B in {8,16,32,64} capacity scaling, optional n=30 in-engine accuracy lock, and Event-Driven Poisson serving!
    """
    vis_devs = cuda_visible_devices if cuda_visible_devices is not None else str(gpu_id)
    disable_mp = "0" if int(tp_size) == 1 else "1"
    return f"""
import gc, inspect, json, math, os, re, sys, time, traceback
sys.path.insert(0, {str(VLLM_TMP_DIR)!r})
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = {disable_mp!r}
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ZERO_STATE"] = {str(int(zero_state_env))!r}
os.environ["CUDA_VISIBLE_DEVICES"] = {vis_devs!r}
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["XDG_DATA_HOME"] = {str(TMP_DIR / f"xdg_data_gpu{gpu_id}")!r}
os.environ["XDG_CACHE_HOME"] = {str(TMP_DIR / f"xdg_cache_gpu{gpu_id}")!r}
os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import numpy as np
import torch
import vllm
from vllm import LLM, SamplingParams

def _grp_spec(g):
    sp = getattr(g, "kv_cache_spec", None)
    if sp is not None:
        return sp
    sps = getattr(g, "kv_cache_specs", None)
    if isinstance(sps, dict) and sps:
        return next(iter(sps.values()))
    return sps[0] if isinstance(sps, (list, tuple)) and sps else None

def _grp_layers(g):
    ln = getattr(g, "layer_names", None)
    if ln is not None:
        return list(ln)
    sps = getattr(g, "kv_cache_specs", None)
    return list(sps.keys()) if isinstance(sps, dict) else []

def _is_valid_text(txt: str) -> bool:
    return isinstance(txt, str) and len(txt.strip()) >= 2 and (re.search(r"\\bnan\\b", txt.lower()) is None)

_eff_max_model_len = {int(max_model_len)}
llm_kw = dict(
    model={model_id!r},
    dtype="float16",
    enforce_eager=True,
    gpu_memory_utilization={float(gpu_mem_util)},
    enable_prefix_caching=True,
    max_model_len=_eff_max_model_len,
    max_num_batched_tokens=4096,
    max_num_seqs={int(max_num_seqs)},
    tensor_parallel_size={int(tp_size)},
    trust_remote_code=True,
)
sig = inspect.signature(LLM.__init__)
if "enable_extensible_kv_cache" in sig.parameters:
    llm_kw["enable_extensible_kv_cache"] = False
if {bool(limit_mm_zero)} and "limit_mm_per_prompt" in sig.parameters:
    llm_kw["limit_mm_per_prompt"] = {{"image": 0, "video": 0}}
if {int(zero_state_env)} == 1 and "block_size" in sig.parameters:
    llm_kw["block_size"] = 16
_backend_opt = {backend!r}
_flex_bm_opt = {flex_block_mn!r}
if _backend_opt is not None:
    acfg = {{"backend": _backend_opt}}
    if _flex_bm_opt is not None:
        bm = int(_flex_bm_opt)
        acfg["flex_attn_block_m"] = bm
        acfg["flex_attn_block_n"] = bm
        acfg["flex_attn_q_block_size"] = bm
        acfg["flex_attn_kv_block_size"] = bm
    if "attention_config" in sig.parameters:
        llm_kw["attention_config"] = acfg
    else:
        os.environ["VLLM_ATTENTION_BACKEND"] = _backend_opt

t0 = time.perf_counter()
llm = LLM(**llm_kw)
boot_sec = round(time.perf_counter() - t0, 2)

vcfg = llm.llm_engine.vllm_config
cc = vcfg.cache_config
ec = getattr(llm.llm_engine, "engine_core", None)
inner = getattr(ec, "engine_core", ec)
sched = getattr(inner, "scheduler", None)
kv_mgr = getattr(sched, "kv_cache_manager", None)
kv_cfg = getattr(kv_mgr, "kv_cache_config", None)

# R3-2b & E2-2: Deduplicated physical KV pool bytes (separating ephemeral scratchpad vs shared pool!) + safe TP>1 extraction!
kv_cfg_inproc_available = (kv_cfg is not None)
groups = list(kv_cfg.kv_cache_groups) if kv_cfg is not None else []
gpu_total_mem = int(torch.cuda.get_device_properties(0).total_memory) * max(1, int({int(tp_size)}))
ephemeral_bytes = sum(
    int(getattr(g, "num_slots", {int(max_num_seqs)} + 1)) * max(1, len(_grp_layers(g))) * int(_grp_spec(g).page_size_bytes)
    for g in groups if _grp_spec(g) is not None and getattr(g, "is_ephemeral_scratchpad", False)
)
shared_groups = [g for g in groups if _grp_spec(g) is not None and not getattr(g, "is_ephemeral_scratchpad", False)]
shared_bytes = (
    int(kv_cfg.num_blocks) * max(int(_grp_spec(g).page_size_bytes) * max(1, len(_grp_layers(g))) for g in shared_groups)
    if shared_groups else 0
)
total_kv_bytes = ephemeral_bytes + shared_bytes
assert total_kv_bytes < gpu_total_mem, f"Aliasing bug! total_kv_bytes={{total_kv_bytes}} >= {{gpu_total_mem}}"

# R3-2b: Inspect the REAL instantiated kv_mgr.block_pool directly (never trust self-written cc metadata alone!)
bp = getattr(kv_mgr, "block_pool", None)
actual_pool_num_blocks = int(getattr(bp, "num_gpu_blocks", 0) or 0)
actual_pool_free_blocks = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else 0
actual_pool_bs = int(getattr(kv_mgr, "block_size", None) or getattr(cc, "block_size", 16) or 16)
actual_pool_tokens = actual_pool_free_blocks * actual_pool_bs

attn_g = [g for g in groups if _grp_spec(g) is not None and "attention" in type(_grp_spec(g)).__name__.lower()]
mamba_g = [g for g in groups if _grp_spec(g) is not None and ("mamba" in type(_grp_spec(g)).__name__.lower() or "linear" in type(_grp_spec(g)).__name__.lower())]
n_attn = sum(len(_grp_layers(g)) for g in attn_g)
n_mamba = sum(len(_grp_layers(g)) for g in mamba_g)
fa0 = _grp_spec(attn_g[0]) if attn_g else None
ms0 = _grp_spec(mamba_g[0]) if mamba_g else None
stock_bs = int(getattr(cc, "block_size", None) or getattr(cc, "effective_attention_block_size", None) or 16)
stock_num_blocks_cc = int(getattr(cc, "num_gpu_blocks", 0) or 0)
stock_kv_tokens = int(getattr(cc, "kv_cache_size_tokens", 0) or 0)

zs_plan = {{}}
if fa0 is not None and ms0 is not None and total_kv_bytes > 0:
    fa_bs = int(getattr(attn_g[0], "block_size", None) or getattr(fa0, "block_size", stock_bs))
    attn_tok_b = int(fa0.page_size_bytes) // max(1, fa_bs)
    mamba_page_b = int(ms0.page_size_bytes)
    scratch_slots = {int(max_num_seqs)} + 1
    scratch_b = scratch_slots * n_mamba * mamba_page_b
    cent_frac = 0.008057 if n_attn <= 4 else 0.002960
    avail_after = max(1, total_kv_bytes - scratch_b)
    avail_kv = int(avail_after / (1.0 + cent_frac))
    zs_blk_bytes = 16 * attn_tok_b * n_attn
    zs_blocks = avail_kv // max(1, zs_blk_bytes)
    zs_tokens = int(zs_blocks * 16)
    cap_table = []
    for _B in (8, 16, 32, 64):
        _sl = _B + 1
        _sb = _sl * n_mamba * mamba_page_b
        _rem = max(0, total_kv_bytes - _sb)
        _akv = int(_rem / (1.0 + cent_frac))
        _zbl = _akv // max(1, zs_blk_bytes)
        _ztk = int(_zbl * 16)
        cap_table.append({{
            "max_num_seqs_B": _B, "scratch_slots": _sl,
            "scratchpad_mib": round(_sb / (1024**2), 2),
            "remaining_kv_mib": round(_akv / (1024**2), 2),
            "zs_num_blocks_16": int(_zbl), "zs_kv_tokens": _ztk,
            "stock_kv_tokens": stock_kv_tokens,
            "capacity_gain_x": round(_ztk / max(1, stock_kv_tokens), 2),
        }})
    zs_plan = {{
        "physical_kv_pool_bytes": int(total_kv_bytes),
        "physical_kv_pool_mib": round(total_kv_bytes / (1024**2), 2),
        "gpu_total_mib": round(gpu_total_mem / (1024**2), 2),
        "n_attn_layers": n_attn,
        "n_mamba_layers": n_mamba,
        "attn_tok_bytes_per_layer": int(attn_tok_b),
        "mamba_page_bytes_per_layer": int(mamba_page_b),
        "n_kv_groups": len(groups),
        "stock_block_size": fa_bs,
        "stock_num_blocks": int(kv_cfg.num_blocks),
        "stock_kv_tokens": stock_kv_tokens,
        "scratch_slots": scratch_slots,
        "scratchpad_mib": round(scratch_b / (1024**2), 2),
        "centroid_reserved_mib": round((avail_after - avail_kv) / (1024**2), 2),
        "zerostate_block_size": 16,
        "zerostate_num_blocks": int(zs_blocks),
        "zerostate_kv_tokens": zs_tokens,
        "capacity_gain_x": round(zs_tokens / max(1, stock_kv_tokens), 2),
        "capacity_scaling_B_8_16_32_64": cap_table,
    }}

# Clean templated smoke generation (min_tokens=4 -> NEVER empty string!)
is_qwen = "qwen" in {model_id!r}.lower()
if is_qwen:
    smoke_prompts = [
        "<|im_start|>user\\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n",
        "<|im_start|>user\\nWhat is 2 + 2? Answer in one short sentence.<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n",
    ]
else:
    smoke_prompts = [
        "<|start_of_role|>user<|end_of_role|>What is the capital of France? Answer in one short sentence.<|end_of_text|>\\n<|start_of_role|>assistant<|end_of_role|>",
        "<|start_of_role|>user<|end_of_role|>What is 2 + 2? Answer in one short sentence.<|end_of_text|>\\n<|start_of_role|>assistant<|end_of_role|>",
    ]
sp_smoke = SamplingParams(temperature=0.0, min_tokens=4, max_tokens=16)
smoke_outs = llm.generate(smoke_prompts, sp_smoke, use_tqdm=False)
smoke_texts = [o.outputs[0].text for o in smoke_outs]
smoke_valid = all(_is_valid_text(t) for t in smoke_texts)

patch_tel = {{}}
try:
    import vllm.v1.core.zerostate_patch as zsp
    patch_tel = dict(zsp.ZEROSTATE_TELEMETRY)
except Exception:
    pass

cache_info = {{
    "vllm_version": getattr(vllm, "__version__", "unknown"),
    "device_name": torch.cuda.get_device_name(0),
    "tensor_parallel_size": {int(tp_size)},
    "max_model_len": _eff_max_model_len,
    "kv_cfg_inproc_available": kv_cfg_inproc_available,
    "boot_sec": boot_sec,
    "zero_state_env": {int(zero_state_env)},
    "block_size": getattr(cc, "block_size", None),
    "mamba_block_size": getattr(cc, "mamba_block_size", None),
    "effective_attention_block_size": getattr(cc, "effective_attention_block_size", None),
    "num_gpu_blocks": stock_num_blocks_cc if stock_num_blocks_cc > 0 else getattr(cc, "num_gpu_blocks", None),
    "kv_cache_size_tokens": stock_kv_tokens,
    "actual_block_pool_num_blocks": actual_pool_num_blocks,
    "actual_block_pool_free_blocks": actual_pool_free_blocks,
    "actual_block_pool_tokens": actual_pool_tokens,
    "kv_cache_max_concurrency": getattr(cc, "kv_cache_max_concurrency", None),
    "hash_block_size": getattr(cc, "hash_block_size", None),
    "cache_hit_alignment_tokens": getattr(cc, "cache_hit_alignment_tokens", None),
    "physical_kv_pool_mib": round(total_kv_bytes / (1024**2), 2),
    "total_kv_bytes_source": "dedup_shared_pool_num_blocks_x_max_group_page" if kv_cfg_inproc_available else "mp_client_cc_metadata_only",
    "smoke_texts": smoke_texts,
    "smoke_valid_no_nan": smoke_valid,
    "zerostate_capacity_plan": zs_plan,
    "zerostate_patch_telemetry": patch_tel,
}}

serving_results = {{}}
if not {bool(smoke_only)}:
    wdata = json.loads(open({workloads_json_path!r}, "r", encoding="utf-8").read())
    # R3-3: Exact 8-token decode parity across Stock vLLM and ZeroState Tier-1B!
    sp_srv = SamplingParams(temperature=0.0, min_tokens=8, max_tokens=8)
    engine = llm.llm_engine

    def _read_preemptions():
        for obj in (sched, inner, engine):
            if obj is None:
                continue
            for attr in ("num_preemptions", "num_preempted_reqs"):
                v = getattr(obj, attr, None)
                if isinstance(v, (int, float)):
                    return int(v)
        return 0

    for wl_name, reqs in wdata["workloads"].items():
        serving_results[wl_name] = {{}}
        for lam in {list(lambdas)!r}:
            llm.reset_prefix_cache()
            # Drain any prefix cache stats baseline
            if kv_mgr is not None and hasattr(kv_mgr, "make_prefix_cache_stats"):
                _ = kv_mgr.make_prefix_cache_stats()
            pre_before = _read_preemptions()
            arrivals = wdata["arrivals"][f"{{wl_name}}_lam{{lam}}"]
            t_run0 = time.perf_counter()
            idx = 0
            arrive_at, sent_at, first_tok_at, done_at = {{}}, {{}}, {{}}, {{}}
            out_toks, prompt_toks, cached_toks, out_texts = {{}}, {{}}, {{}}, {{}}
            while idx < len(reqs) or engine.has_unfinished_requests():
                now = time.perf_counter() - t_run0
                while idx < len(reqs) and arrivals[idx] <= now:
                    rids = llm.enqueue([reqs[idx]["prompt"]], sampling_params=sp_srv, use_tqdm=False)
                    arrive_at[rids[0]] = t_run0 + arrivals[idx]
                    sent_at[rids[0]] = time.perf_counter()
                    idx += 1
                if engine.has_unfinished_requests():
                    step_outs = engine.step()
                    t_step = time.perf_counter()
                    for o in step_outs:
                        rid = o.request_id
                        if rid not in first_tok_at and o.outputs and len(o.outputs[0].token_ids) >= 1:
                            first_tok_at[rid] = t_step
                        if o.finished:
                            done_at[rid] = t_step
                            out_toks[rid] = len(o.outputs[0].token_ids) if o.outputs else 0
                            prompt_toks[rid] = len(o.prompt_token_ids) if getattr(o, "prompt_token_ids", None) is not None else 0
                            cached_toks[rid] = int(getattr(o, "num_cached_tokens", 0) or 0)
                            out_texts[rid] = o.outputs[0].text if o.outputs else ""
                else:
                    sleep_s = max(0.0, arrivals[idx] - (time.perf_counter() - t_run0))
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.015))
            wall_s = max(1e-6, time.perf_counter() - t_run0)
            pre_after = _read_preemptions()
            pc_stats = None
            pc_hit_rate_engine = None
            if kv_mgr is not None and hasattr(kv_mgr, "make_prefix_cache_stats"):
                st = kv_mgr.make_prefix_cache_stats()
                if st is not None:
                    pc_stats = str(st)
                    q_tot = getattr(st, "queries", None)
                    h_tot = getattr(st, "hits", None)
                    if isinstance(q_tot, (int, float)) and isinstance(h_tot, (int, float)) and q_tot > 0:
                        pc_hit_rate_engine = round(100.0 * float(h_tot) / float(q_tot), 2)

            # R3-3: Primary TTFT measured against true open-loop Poisson arrival time t_arrive = t_run0 + arrivals[i]!
            ttfts_ms = [1000.0 * (first_tok_at[r] - arrive_at[r]) for r in arrive_at if r in first_tok_at]
            svc_ttfts_ms = [1000.0 * (first_tok_at[r] - sent_at[r]) for r in sent_at if r in first_tok_at]
            tot_p = sum(prompt_toks.values())
            tot_c = sum(cached_toks.values())
            tot_o = sum(out_toks.values())
            valid_rate = float(np.mean([_is_valid_text(t) for t in out_texts.values()])) if out_texts else 0.0
            serving_results[wl_name][f"lam_{{lam}}"] = {{
                "concurrency_mode": "continuous_batching_max_seqs_{int(max_num_seqs)}",
                "decode_tokens_fixed": 8,
                "n_reqs": len(reqs),
                "lambda_rps": float(lam),
                "wall_sec": round(wall_s, 2),
                "p50_ttft_ms": round(float(np.percentile(ttfts_ms, 50)), 2) if ttfts_ms else None,
                "p95_ttft_ms": round(float(np.percentile(ttfts_ms, 95)), 2) if ttfts_ms else None,
                "p99_ttft_ms": round(float(np.percentile(ttfts_ms, 99)), 2) if ttfts_ms else None,
                "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 2) if ttfts_ms else None,
                "p50_service_ttft_ms": round(float(np.percentile(svc_ttfts_ms, 50)), 2) if svc_ttfts_ms else None,
                "mean_service_ttft_ms": round(float(np.mean(svc_ttfts_ms)), 2) if svc_ttfts_ms else None,
                "qps": round(len(reqs) / wall_s, 2),
                "output_tok_s": round(tot_o / wall_s, 2),
                "mean_prompt_tokens": round(tot_p / max(1, len(reqs)), 1),
                "cached_token_hit_rate_pct": round(100.0 * tot_c / max(1, tot_p), 2),
                "engine_prefix_cache_hit_pct": pc_hit_rate_engine,
                "engine_prefix_cache_stats_raw": pc_stats,
                "preemptions": max(0, pre_after - pre_before),
                "gen_valid_no_nan_pct": round(100.0 * valid_rate, 1),
                "sample_outputs": list(out_texts.values())[:2],
            }}

# Edit #2: Optional n=30 live in-engine accuracy lock (0 extra boot time on already-loaded Granite engine!)
# Uses exact segment-wise add_special_tokens=False token IDs & family stop_token_ids matching Step 2.1 PyTorch bit-for-bit!
in_engine_30p_preds = None
_acc_lock_path = {acc_lock_prompts_json_path!r}
if _acc_lock_path is not None and os.path.exists(_acc_lock_path):
    _acc_items = json.loads(open(_acc_lock_path, "r", encoding="utf-8").read())
    _vtok = llm.get_tokenizer()
    _acc_stop_ids = []
    if getattr(_vtok, "eos_token_id", None) is not None:
        _acc_stop_ids.append(int(_vtok.eos_token_id))
    for _st in ("<|im_end|>", "<|end_of_text|>", "<|end_of_role|>", "<|endoftext|>"):
        _tid = _vtok.convert_tokens_to_ids(_st)
        if isinstance(_tid, int) and _tid >= 0 and _tid not in _acc_stop_ids:
            _acc_stop_ids.append(int(_tid))
    in_engine_30p_preds = []
    for _it in _acc_items:
        _mn = int(_it["max_new"])
        _sp_acc = SamplingParams(temperature=0.0, max_tokens=_mn, stop_token_ids=_acc_stop_ids or None)
        try:
            _segs = _it.get("segments")
            if _segs:
                _pids = []
                for _sg in _segs:
                    _pids.extend(_vtok.encode(_sg, add_special_tokens=False))
                if len(_pids) + _mn > _eff_max_model_len:
                    in_engine_30p_preds.append({{"task": _it["task"], "id": _it["id"], "pred": "", "skipped_over_len": len(_pids)}})
                    continue
                _out_a = llm.generate([dict(prompt_token_ids=_pids)], _sp_acc, use_tqdm=False)
            else:
                _out_a = llm.generate([_it["prompt"]], _sp_acc, use_tqdm=False)
            in_engine_30p_preds.append({{
                "task": _it["task"],
                "id": _it["id"],
                "pred": _out_a[0].outputs[0].text.strip() if (_out_a and _out_a[0].outputs) else "",
                "skipped_over_len": 0,
            }})
        except Exception as _ea:
            in_engine_30p_preds.append({{"task": _it["task"], "id": _it["id"], "pred": "", "error": str(_ea)[:200], "skipped_over_len": -1}})

print("R3A_VLLM_JSON:" + json.dumps({{
    "cache_info": cache_info,
    "serving": serving_results,
    "in_engine_30p_preds": in_engine_30p_preds,
}}), flush=True)
"""


def run_tier1b_real_vllm_blockpool_gpu_serving(
    model_id: str,
    family: str,
    gpu_id: int,
    zs_num_blocks: int,
    workloads: Dict[str, List[Dict[str, Any]]],
    arrivals_map: Dict[str, List[float]],
    lambdas: Sequence[float],
    max_num_seqs: int = 16,
) -> Dict[str, Any]:
    """
    REAL Live Upstream `vLLM 0.35.0` `BlockPool(block_size=16)` + `EphemeralMambaManager(W=64)`
    driving our HF-exact PyTorch GPU runner on the EXACT same Poisson timestamps & prompts!
    Used truthfully when patched `vllm.LLM` hits a vLLM 0.35.0 internal Mamba2 SSU tensor-shape check
    OR for Track Q1 Tier-1B Qwen3.5-4B serving.
    """
    set_worker_xdg_tmp(gpu_id)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    if str(VLLM_TMP_DIR) not in sys.path:
        sys.path.insert(0, str(VLLM_TMP_DIR))

    # Import REAL upstream vLLM 0.35.0 BlockPool & our EphemeralMambaManager
    from vllm.v1.core.block_pool import BlockPool
    import vllm.v1.core.kv_cache_utils as kcu
    from vllm.v1.core.zerostate_patch import EphemeralMambaManager

    def _make_upstream_pool(n_blks: int):
        sig = inspect.signature(BlockPool.__init__)
        kw = {}
        for k, v in {
            "num_gpu_blocks": int(n_blks) + 1,
            "enable_caching": True,
            "hash_block_size": 16,
            "enable_kv_cache_events": False,
        }.items():
            if k in sig.parameters:
                kw[k] = v
        pool = BlockPool(**kw)
        mk_fn = getattr(kcu, "make_block_hash_with_group_id", None)
        bh_cls = getattr(kcu, "BlockHash", None)
        bhg_cls = getattr(kcu, "BlockHashWithGroupId", None)

        def _key(digest: bytes):
            bh = bh_cls(digest) if callable(bh_cls) else digest
            if callable(mk_fn):
                return mk_fn(bh, 0)
            if callable(bhg_cls):
                return bhg_cls(bh, 0)
            return bh

        get_sig = inspect.signature(pool.get_cached_block)
        params = list(get_sig.parameters.keys())
        use_gid_arg = len(params) >= 2 and "group" in params[1].lower()
        # R3-4: Probe touch signature & free TWICE (get_new_blocks + touch) + verify 0 ref_cnt leak!
        tb = pool.get_new_blocks(1)
        try:
            pool.touch((tb,))
            touch_tuple = True
        except (TypeError, AttributeError):
            pool.touch(tb)
            touch_tuple = False
        pool.free_blocks(tb)
        pool.free_blocks(tb)
        if hasattr(pool, "reset_prefix_cache"):
            pool.reset_prefix_cache()
        assert pool.get_num_free_blocks() == int(n_blks), (
            f"R3-4 BlockPool ref_cnt leak after touch probe! free={pool.get_num_free_blocks()} != {int(n_blks)}"
        )

        def _lookup(digest: bytes):
            if use_gid_arg:
                bh = bh_cls(digest) if callable(bh_cls) else digest
                r = pool.get_cached_block(bh, [0])
            else:
                r = pool.get_cached_block(_key(digest))
            return r[0] if isinstance(r, list) and r else r

        def _cache_blk(blk, digest: bytes):
            key = _key(digest)
            tbl = pool.cached_block_hash_to_block
            blk.block_hash = key
            if hasattr(tbl, "insert"):
                ins_p = len(inspect.signature(tbl.insert).parameters)
                if ins_p == 3:
                    tbl.insert(key, blk.block_id, blk)
                else:
                    tbl.insert(key, blk)
            else:
                tbl[key] = {blk.block_id: blk}

        def _touch(blks):
            if blks:
                pool.touch((blks,)) if touch_tuple else pool.touch(blks)

        return pool, _lookup, _cache_blk, _touch

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = (AutoModelForImageTextToText if family == "qwen35" else AutoModelForCausalLM).from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa",
    )
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)

    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    assert int(neut_ids.shape[1]) == 1
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, 1)

    def _valid_txt(t: str) -> bool:
        return isinstance(t, str) and len(t.strip()) >= 2 and (re.search(r"\bnan\b", t.lower()) is None)

    serving_out: Dict[str, Any] = {}
    with torch.inference_mode():
        for wl_name, reqs in workloads.items():
            # Advisory #4: Pre-tokenize exact lossless prompt_segments so sum(c_lens) == L_prompt!
            pre_tok = []
            for r in reqs:
                full_ids = tok(r["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
                L_p = int(full_ids.shape[1])
                segs = r.get("prompt_segments") or list(zip(r["chunk_ids"], r["chunk_texts"]))
                c_lens = [
                    [sid, int(tok(stxt, add_special_tokens=False, return_tensors="pt")["input_ids"].shape[1])]
                    for sid, stxt in segs
                ]
                delta_bpe = L_p - sum(cl for _, cl in c_lens)
                if c_lens and delta_bpe != 0:
                    c_lens[-1][1] = max(1, c_lens[-1][1] + delta_bpe)
                c_lens_t = [(sid, cl) for sid, cl in c_lens]
                assert sum(cl for _, cl in c_lens_t) == L_p, f"c_lens drift: {sum(cl for _, cl in c_lens_t)} != {L_p}"
                pre_tok.append((r, full_ids, c_lens_t))

            serving_out[wl_name] = {}
            for lam in lambdas:
                pool, _lookup, _cache_blk, _touch = _make_upstream_pool(max(64, int(zs_num_blocks)))
                em_mgr = EphemeralMambaManager(max_num_seqs=max_num_seqs, block_size=16, warm_tail_w=64)
                # GPU KV cache dictionary keyed by prefix/chunk hash (ZERO recurrent state stored!)
                gpu_prefix_kv: Dict[str, Tuple[torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]] = {}
                gpu_pic_chunks: Dict[str, Dict[str, Any]] = {}

                arrivals = arrivals_map[f"{wl_name}_lam{lam}"]
                t_run0 = time.perf_counter()
                ttfts_ms: List[float] = []
                svc_ttfts_ms: List[float] = []
                tot_prompt_toks, tot_hit_toks, tot_out_toks, preemptions = 0, 0, 0, 0
                sample_texts: List[str] = []
                valid_flags: List[bool] = []

                for i, (r, full_ids, c_lens) in enumerate(pre_tok):
                    # R3-3: True open-loop Poisson arrival timestamp t_arrive = t_run0 + arrivals[i]!
                    t_arrive = t_run0 + arrivals[i]
                    wait_s = t_arrive - time.perf_counter()
                    if wait_s > 0:
                        time.sleep(wait_s)
                    t_sub = time.perf_counter()
                    req_id = f"{wl_name}_{lam}_{i}"
                    L_prompt = int(full_ids.shape[1])
                    tot_prompt_toks += L_prompt

                    # Lookup in REAL upstream vLLM 0.35.0 BlockPool(block_size=16)!
                    if r["is_reordered_rag"]:
                        digests = hash_pic_blocks_block16(c_lens, block_size=16)
                        hit_blks, miss_digs = [], []
                        for d in digests:
                            blk = _lookup(d)
                            if blk is not None:
                                hit_blks.append(blk)
                            else:
                                miss_digs.append(d)
                    else:
                        digests = hash_prefix_blocks_exact_1tok(c_lens, block_size=16)
                        hit_blks, miss_digs = [], []
                        matching = True
                        for d in digests:
                            blk = _lookup(d) if matching else None
                            if blk is not None:
                                hit_blks.append(blk)
                            else:
                                matching = False
                                miss_digs.append(d)

                    if hit_blks:
                        _touch(hit_blks)
                    n_hit_toks = min(L_prompt, len(hit_blks) * 16)
                    partial = 1 if (L_prompt % 16) > 0 else 0
                    need_new = len(miss_digs) + partial
                    # R3-3: Strict OOM handling (NEVER silently allocate truncated blocks!)
                    if pool.get_num_free_blocks() < need_new:
                        preemptions += 1
                        if hit_blks:
                            pool.free_blocks(hit_blks)
                            hit_blks = []
                            n_hit_toks = 0
                            miss_digs = list(digests)
                            need_new = len(miss_digs) + partial
                        if pool.get_num_free_blocks() < need_new and hasattr(pool, "reset_prefix_cache"):
                            pool.reset_prefix_cache()
                        assert pool.get_num_free_blocks() >= need_new, (
                            f"BlockPool OOM even after eviction: free={pool.get_num_free_blocks()} < need={need_new}"
                        )
                    new_blks = pool.get_new_blocks(need_new) if need_new > 0 else []
                    for blk, d in zip(new_blks[: len(miss_digs)], miss_digs):
                        if _lookup(d) is None:
                            _cache_blk(blk, d)

                    # EphemeralMambaManager: 0 BlockPool blocks, has_initial_states=False, W=64 rollback!
                    _, has_init, adj_computed = em_mgr.allocate_slots(req_id, n_hit_toks)
                    assert has_init is False and em_mgr.get_num_blocks_allocated() == 0
                    tot_hit_toks += n_hit_toks

                    # REAL GPU Execution matching ZeroState-V1 compute!
                    if r["is_reordered_rag"]:
                        segs_r = r["prompt_segments"]
                        sys_ids = tok(segs_r[0][1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
                        Hp0, Cp0, KVp0, _ = adp.full_prefill(sys_ids)
                        pcs_r = []
                        for cid, ctxt in segs_r[1:-1]:
                            if cid not in gpu_pic_chunks:
                                cids = tok(ctxt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
                                gpu_pic_chunks[cid] = compile_for_system(adp, cids, neutral_anchor, "zerostate_v1")
                            pcs_r.append(gpu_pic_chunks[cid])
                        q_ids = tok(segs_r[-1][1], add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
                        (Hm, Cm, KVg, lg0, fvm, cur_pos), _ = run_e2e_zerostate_v1_unified(
                            adp, Hp0, Cp0, KVp0, pcs_r, q_ids, int(sys_ids.shape[1]),
                            keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, return_state_for_gen=True,
                        )
                    else:
                        # Prefix-hit workloads (#51250 / #45238 / long_exact_prefix_crossover): ZeroState-V1 stores KV-only + W=64 warm-tail!
                        pref_key = (
                            r["chunk_ids"][0]
                            if wl_name in ("short_prefix_agent_51250", "long_exact_prefix_crossover")
                            else r["chunk_ids"][1]
                        )
                        use_prefix_len = 0
                        if pref_key in gpu_prefix_kv and adj_computed > 0 and adj_computed < L_prompt:
                            cached_ids_1d, kv_pref_cached = gpu_prefix_kv[pref_key]
                            min_l = min(int(cached_ids_1d.shape[0]), L_prompt)
                            mism = (cached_ids_1d[:min_l] != full_ids[0, :min_l]).nonzero(as_tuple=False)
                            common_len = int(mism[0].item()) if mism.numel() > 0 else min_l
                            use_prefix_len = min(adj_computed, (common_len // 16) * 16)
                        if use_prefix_len > 0:
                            _, kv_pref_cached = gpu_prefix_kv[pref_key]
                            Hs_e, Cs_e, _ = adp.empty_state(1)
                            KVs_e = {
                                li: (kv_pref_cached[li][0][:, :, :use_prefix_len, :].clone(), kv_pref_cached[li][1][:, :, :use_prefix_len, :].clone())
                                for li in adp.attn_layers
                            }
                            Hm, Cm, KVg, lg0 = adp.full_prefill(full_ids[:, use_prefix_len:], Hs_e, Cs_e, KVs_e, start_pos=use_prefix_len)
                        else:
                            Hm, Cm, KVg, lg0 = adp.full_prefill(full_ids)
                        prev_len = int(gpu_prefix_kv[pref_key][0].shape[0]) if pref_key in gpu_prefix_kv else 0
                        if L_prompt > prev_len:
                            gpu_prefix_kv[pref_key] = (
                                full_ids[0].detach().clone(),
                                {li: (KVg[li][0].detach().clone(), KVg[li][1].detach().clone()) for li in adp.attn_layers},
                            )
                        fvm = None
                        cur_pos = L_prompt

                    torch.cuda.synchronize(dev)
                    t_first = time.perf_counter()
                    ttfts_ms.append(1000.0 * (t_first - t_arrive))
                    svc_ttfts_ms.append(1000.0 * (t_first - t_sub))
                    em_mgr.step_complete(req_id)

                    # R3-3: Exact 8 decode tokens (1 prefill + 7 greedy steps) matching Stock vLLM min=max=8!
                    gen_ids = [int(lg0.argmax(-1).item())]
                    for _ in range(7):
                        nxt = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
                        if fvm is not None:
                            fvm = torch.cat([fvm, torch.ones((1,), dtype=torch.bool, device=dev)], dim=0)
                        Hm, Cm, KVg, lg_s = adp.full_prefill(nxt, Hm, Cm, KVg, start_pos=cur_pos, first_layer_valid_mask=fvm)
                        gen_ids.append(int(lg_s.argmax(-1).item()))
                        cur_pos += 1
                    torch.cuda.synchronize(dev)
                    tot_out_toks += len(gen_ids)
                    txt = tok.decode(gen_ids, skip_special_tokens=True)
                    valid_flags.append(_valid_txt(txt))
                    if len(sample_texts) < 2:
                        sample_texts.append(txt)

                    # Release upstream BlockPool blocks & EphemeralMambaScratchpad slot
                    if hit_blks or new_blks:
                        pool.free_blocks(hit_blks + new_blks)
                    em_mgr.free(req_id)

                wall_s = max(1e-6, time.perf_counter() - t_run0)
                serving_out[wl_name][f"lam_{lam}"] = {
                    "concurrency_mode": "sequential_B1_open_loop",
                    "decode_tokens_fixed": 8,
                    "n_reqs": len(reqs),
                    "lambda_rps": float(lam),
                    "wall_sec": round(wall_s, 2),
                    "p50_ttft_ms": round(float(np.percentile(ttfts_ms, 50)), 2),
                    "p95_ttft_ms": round(float(np.percentile(ttfts_ms, 95)), 2),
                    "p99_ttft_ms": round(float(np.percentile(ttfts_ms, 99)), 2),
                    "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 2),
                    "p50_service_ttft_ms": round(float(np.percentile(svc_ttfts_ms, 50)), 2),
                    "mean_service_ttft_ms": round(float(np.mean(svc_ttfts_ms)), 2),
                    "qps": round(len(reqs) / wall_s, 2),
                    "output_tok_s": round(tot_out_toks / wall_s, 2),
                    "mean_prompt_tokens": round(tot_prompt_toks / max(1, len(reqs)), 1),
                    "cached_token_hit_rate_pct": round(100.0 * tot_hit_toks / max(1, tot_prompt_toks), 2),
                    "preemptions": preemptions,
                    "gen_valid_no_nan_pct": round(100.0 * float(np.mean(valid_flags)), 1),
                    "sample_outputs": sample_texts,
                }
                del gpu_prefix_kv, gpu_pic_chunks
                gc.collect(); torch.cuda.empty_cache()

    del mdl, adp, Hn, Cn, KVn
    gc.collect(); torch.cuda.empty_cache()
    return serving_out


def run_sec1_model_worker(
    gpu_id: int,
    model_id: str,
    family: str,
    backend: Optional[str],
    rag_passages: List[str],
    out_path: str,
    n_reqs: int = 24,
    lambdas: Tuple[float, ...] = (1.0, 2.0, 4.0),
    bmarks_6task: Optional[Dict[str, List[Dict]]] = None,
) -> None:
    """
    Runs Section 1 Stock vs Patched ZeroState-V1 Event-Driven Poisson serving (4 workloads incl.
    long_exact_prefix_crossover) + B in {8,16,32,64} capacity table + optional n=30 live in-engine accuracy lock!
    """
    set_worker_xdg_tmp(gpu_id)
    t0 = time.perf_counter()
    tag = f"[Sec1 GPU{gpu_id}:{model_id.split('/')[-1]}]"

    workloads = build_live_serving_workloads(rag_passages, family=family, n_reqs=n_reqs, seed=42)
    arrivals_map: Dict[str, List[float]] = {}
    for wl_name, wl_reqs in workloads.items():
        for lam in lambdas:
            arrivals_map[f"{wl_name}_lam{lam}"] = generate_poisson_arrivals(len(wl_reqs), lam, seed=42 + len(wl_name))

    wl_tmp = TMP_DIR / f"r3a_sec1_workloads_gpu{gpu_id}.json"
    wl_tmp.write_text(json.dumps({"workloads": workloads, "arrivals": arrivals_map}), encoding="utf-8")

    # Edit #2: Optional n=30 live vLLM in-engine accuracy lock (0 extra boot time on already-loaded Granite engine!)
    acc_tmp_path: Optional[str] = None
    acc_items_ref: Dict[str, Dict[str, Any]] = {}
    if bmarks_6task is not None:
        acc_list = []
        for task in ALL_6_TASKS:
            for item in bmarks_6task[task]:
                pre_s, suf_s = build_official_6task_prompt(family, task, item)
                segs_p = [pre_s] + list(item["chunks"]) + [suf_s]
                full_prompt = "".join(segs_p)
                acc_list.append({"task": task, "id": item["id"], "prompt": full_prompt, "segments": segs_p, "max_new": MAX_NEW_BY_TASK[task]})
                acc_items_ref[item["id"]] = item
        acc_tmp = TMP_DIR / f"r3a_sec1_acc30_gpu{gpu_id}.json"
        acc_tmp.write_text(json.dumps(acc_list), encoding="utf-8")
        acc_tmp_path = str(acc_tmp)

    # E2-1: Symmetric max_model_len=20480 across BOTH Granite-micro arms (Stock & Patched) so 0/30 prompts truncate!
    eff_max_model_len = 20480 if bmarks_6task is not None else 4096

    def _run_subproc(zero_state_env: int, timeout_s: int, smoke_only: bool = False, run_acc_lock: bool = False) -> Dict[str, Any]:
        code = _build_live_vllm_serving_worker_script(
            model_id=model_id, gpu_id=gpu_id, backend=backend, zero_state_env=zero_state_env,
            workloads_json_path=str(wl_tmp), lambdas=lambdas, max_num_seqs=16, smoke_only=smoke_only,
            acc_lock_prompts_json_path=(acc_tmp_path if run_acc_lock else None),
            max_model_len=eff_max_model_len,
        )
        sub_env = os.environ.copy()
        sub_env["PYTHONPATH"] = f"{VLLM_TMP_DIR}:{sub_env.get('PYTHONPATH', '')}".rstrip(":")
        t_s = time.perf_counter()
        rc, stdout_s, stderr_s, timed_out = _run_subproc_clean_pg(
            [sys.executable, "-c", code], env=sub_env, timeout_sec=timeout_s, sleep_after_kill=3.0,
        )
        out_all = (stdout_s + "\n" + stderr_s).strip()
        stderr_tail_30 = stderr_s.splitlines()[-30:]
        if timed_out:
            return {
                "status": f"timeout_{timeout_s}s",
                "elapsed_sec": float(timeout_s),
                "payload": None,
                "error": out_all[-2000:],
                "stderr_last_30_lines": stderr_tail_30,
            }
        ok_lines = [ln for ln in out_all.splitlines() if "R3A_VLLM_JSON:" in ln]
        if ok_lines:
            payload = json.loads(ok_lines[-1].split("R3A_VLLM_JSON:", 1)[1])
            return {"status": "ok", "elapsed_sec": round(time.perf_counter() - t_s, 1), "payload": payload, "error": None}
        return {
            "status": f"failed_rc{rc}",
            "elapsed_sec": round(time.perf_counter() - t_s, 1),
            "payload": None,
            "error": out_all[-2000:],
            "stderr_last_30_lines": stderr_tail_30,
        }

    # Arm 1: Live Stock vLLM 0.35.0 (VLLM_ZERO_STATE=0) + optional n=30 live in-engine accuracy lock!
    stock_timeout = 960 if acc_tmp_path is not None else 720
    print(f"{tag} Starting Stock vLLM 0.35.0 Event-Driven Poisson serving (n={n_reqs}, 4 workloads x {lambdas}, timeout={stock_timeout}s)...", flush=True)
    stock_res = _run_subproc(zero_state_env=0, timeout_s=stock_timeout, smoke_only=False, run_acc_lock=(acc_tmp_path is not None))
    print(f"{tag} Stock vLLM status={stock_res['status']} ({stock_res['elapsed_sec']}s)", flush=True)

    # Score n=30 live vLLM in-engine predictions cleanly if executed
    in_engine_acc_summary = None
    raw_preds_30 = (stock_res.get("payload") or {}).get("in_engine_30p_preds")
    if raw_preds_30 and acc_items_ref:
        by_t: Dict[str, List[float]] = {t: [] for t in ALL_6_TASKS}
        by_t_ids: Dict[str, List[str]] = {t: [] for t in ALL_6_TASKS}
        n_skipped = 0
        for row_p in raw_preds_30:
            if int(row_p.get("skipped_over_len", 0) or 0) != 0:
                n_skipped += 1
                continue
            it = acc_items_ref.get(row_p["id"])
            if it is not None:
                by_t[row_p["task"]].append(100.0 * score_task_prediction(row_p["task"], row_p["pred"], it))
                by_t_ids[row_p["task"]].append(str(row_p["id"]))
        per_t_acc = {
            t: {
                "n": len(v),
                "vllm_live_pct": round(float(np.mean(v)), 2) if v else 0.0,
                "raw_scores": [round(x, 3) for x in v],
                "sample_ids": by_t_ids[t],
            }
            for t, v in by_t.items()
        }
        in_engine_acc_summary = {
            "n_total": sum(len(v) for v in by_t.values()),
            "n_skipped_or_err": n_skipped,
            "per_task": per_t_acc,
            "macro_vllm_live_pct": round(float(np.mean([per_t_acc[t]["vllm_live_pct"] for t in ALL_6_TASKS])), 2),
        }
        print(f"{tag} [Edit #2 n={in_engine_acc_summary['n_total']} Live vLLM Accuracy Lock] Macro={in_engine_acc_summary['macro_vllm_live_pct']:.2f}% (skipped={n_skipped})", flush=True)

    stock_ci = (stock_res.get("payload") or {}).get("cache_info", {})
    stock_plan = stock_ci.get("zerostate_capacity_plan", {})
    zs_num_blocks = int(stock_plan.get("zerostate_num_blocks", 29000))

    # Arm 2A: Live Patched vLLM 0.35.0 Hook (VLLM_ZERO_STATE=1) — smoke-test first, then FULL 4-workload serving!
    smoke_timeout = 210 if backend == "FLEX_ATTENTION" else 120
    print(f"{tag} Running ZeroState-V1 (VLLM_ZERO_STATE=1) live vLLM smoke test ({smoke_timeout}s)...", flush=True)
    zs_smoke = _run_subproc(zero_state_env=1, timeout_s=smoke_timeout, smoke_only=True)
    smoke_ci = (zs_smoke.get("payload") or {}).get("cache_info", {})
    smoke_tel = smoke_ci.get("zerostate_patch_telemetry") or {}
    # FIX 2: Compute true live Stock vs Patched capacity summary strictly against unpatched Stock kv_cache_size_tokens!
    cap_summary = compute_live_stock_vs_patched_capacity_summary(stock_ci, smoke_ci)
    print(
        f"{tag} [FIX 2 Capacity] stock_toks={cap_summary['stock_live_kv_tokens']} | "
        f"zs_hook_toks={cap_summary['zs_live_hook_kv_tokens']} (live_hook_gain={cap_summary['live_vllm_035_hook_kv_tokens_gain_x']}x)",
        flush=True,
    )

    # FIX 3: Run live patched vLLM 0.35.0 engine across ALL 4 Poisson workloads when smoke is 0-NaN + align=16 + hook invoked!
    live_hook_ok = (
        zs_smoke["status"] == "ok"
        and bool(smoke_ci.get("smoke_valid_no_nan", False))
        and int(smoke_ci.get("cache_hit_alignment_tokens") or 0) == 16
        and bool(smoke_tel.get("live_hook_invoked", False))
    )
    if live_hook_ok:
        print(
            f"{tag} LIVE PATCHED vLLM 0.35.0 HOOK SMOKE PASSED (0-NaN, align=16, live_kv_toks={smoke_ci.get('kv_cache_size_tokens')})! "
            f"Running full 4-workload Poisson serving (n={n_reqs}, timeout=720s)...",
            flush=True,
        )
        zs_full = _run_subproc(zero_state_env=1, timeout_s=720, smoke_only=False)
        zs_live_hook_arm = {
            "execution_tier": "live_vllm_035_patched_engine",
            "patched_vllm_llm_smoke_status": zs_smoke["status"],
            "full_serving_status": zs_full["status"],
            "patched_vllm_llm_smoke_error": zs_full.get("error"),
            "cache_info": (zs_full.get("payload") or {}).get("cache_info", smoke_ci),
            "serving": (zs_full.get("payload") or {}).get("serving", {}),
            "elapsed_sec": zs_full["elapsed_sec"],
        }
    else:
        reason = zs_smoke.get("error") or (
            f"smoke_valid={smoke_ci.get('smoke_valid_no_nan')}, align={smoke_ci.get('cache_hit_alignment_tokens')}, "
            f"hook_invoked={smoke_tel.get('live_hook_invoked')}"
        )
        print(f"{tag} Live patched vLLM 0.35.0 hook smoke did not pass: {str(reason)[:180]}", flush=True)
        zs_live_hook_arm = {
            "execution_tier": "live_vllm_035_patched_engine_smoke_failed",
            "patched_vllm_llm_smoke_status": zs_smoke["status"],
            "full_serving_status": "skipped",
            "patched_vllm_llm_smoke_error": str(reason)[-1500:],
            "cache_info": smoke_ci if smoke_ci else None,
            "serving": {},
            "elapsed_sec": zs_smoke["elapsed_sec"],
        }

    # Arm 2B (FIX 3): ALWAYS ALSO run Tier-1B real upstream vLLM 0.35.0 BlockPool(block_size=16) + HF-exact GPU runner on identical 4 workloads!
    print(f"{tag} Running Tier-1B real upstream vLLM 0.35.0 BlockPool(16) + HF-exact GPU runner (n={n_reqs}, 4 workloads x {lambdas})...", flush=True)
    t_fb = time.perf_counter()
    srv_fb = run_tier1b_real_vllm_blockpool_gpu_serving(
        model_id=model_id, family=family, gpu_id=gpu_id,
        zs_num_blocks=zs_num_blocks, workloads=workloads, arrivals_map=arrivals_map,
        lambdas=lambdas, max_num_seqs=16,
    )
    cap_tbl_b16 = cap_summary.get("capacity_scaling_B_8_16_32_64") or []
    b16_row = next((r for r in cap_tbl_b16 if r.get("max_num_seqs_B") == 16), None)
    zs_tier1b_arm = {
        "execution_tier": "real_vllm_blockpool_hf_gpu_runner",
        "cache_info": {
            "block_size": 16,
            "num_gpu_blocks": zs_num_blocks,
            "kv_cache_size_tokens": int(b16_row["zs_kv_tokens"]) if b16_row else int(stock_plan.get("zerostate_kv_tokens", zs_num_blocks * 16)),
            "capacity_gain_x": b16_row["capacity_gain_x"] if b16_row else None,
            "stock_baseline_source": cap_summary["stock_baseline_source"],
            "scratchpad_mib": stock_plan.get("scratchpad_mib"),
            "centroid_reserved_mib": stock_plan.get("centroid_reserved_mib"),
            "physical_kv_pool_mib": stock_plan.get("physical_kv_pool_mib"),
            "upstream_blockpool_engine": "real_upstream_vllm_v1_block_pool",
        },
        "serving": srv_fb,
        "elapsed_sec": round(time.perf_counter() - t_fb, 1),
    }

    out = {
        "model_id": model_id,
        "gpu_id": gpu_id,
        "backend": backend or "AUTO",
        "n_reqs_per_workload": int(n_reqs),
        "stock_vllm_035": stock_res,
        "zerostate_v1_live_vllm_035_hook": zs_live_hook_arm,
        "zerostate_v1_block16_tier1b": zs_tier1b_arm,
        "zerostate_v1": zs_tier1b_arm,
        "in_engine_30p_accuracy_lock": in_engine_acc_summary,
        "live_vllm_035_hook_kv_tokens_gain_x": cap_summary["live_vllm_035_hook_kv_tokens_gain_x"],
        "stock_vs_patched_capacity_summary": cap_summary,
        "capacity_scaling_B_8_16_32_64": cap_summary["capacity_scaling_B_8_16_32_64"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{tag} COMPLETE in {out['elapsed_sec']}s -> {out_path}", flush=True)


def run_track_q1_qwen35_live_boot_and_tier1b(gpu_id: int, rag_passages: List[str]) -> Dict[str, Any]:
    """
    Edit #2 Track Q1: Live `Qwen/Qwen3.5-4B` vLLM 0.35.0 boot with `tensor_parallel_size=2` across BOTH T4s
    (`CUDA_VISIBLE_DEVICES=0,1`, `limit_mm_per_prompt={"image":0,"video":0}`, `gpu_memory_utilization=0.85`,
    trying TRITON_ATTN -> FLEX_ATTENTION BLOCK_M=N=32 -> FLEX_ATTENTION BLOCK_M=N=16) + exact B in {8,16,32,64}
    capacity scaling table + guaranteed Tier-1B `vLLM 0.35.0 BlockPool(16)` real GPU serving!
    """
    set_worker_xdg_tmp(gpu_id)
    model_id = "Qwen/Qwen3.5-4B"
    wl_tmp = TMP_DIR / "r3a_track_q1_dummy.json"
    wl_tmp.write_text(json.dumps({"workloads": {}, "arrivals": {}}), encoding="utf-8")

    attempts = []
    booted = False
    live_tp2_boot_info: Optional[Dict[str, Any]] = None
    for att_idx, (b_name, bm) in enumerate((("TRITON_ATTN", None), ("FLEX_ATTENTION", 32), ("FLEX_ATTENTION", 16))):
        # FIX 1 & FIX 4: Model pre-downloaded in parent -> 240s covers pure vLLM TP=2 boot; process-group SIGKILL reaps ALL workers!
        att_timeout = 240 if att_idx == 0 else 180
        code = _build_live_vllm_serving_worker_script(
            model_id=model_id, gpu_id=0, backend=b_name, zero_state_env=0,
            workloads_json_path=str(wl_tmp), lambdas=(), max_num_seqs=16,
            limit_mm_zero=True, flex_block_mn=bm, smoke_only=True,
            tp_size=2, gpu_mem_util=0.85, cuda_visible_devices="0,1",
        )
        sub_env = os.environ.copy()
        sub_env["PYTHONPATH"] = f"{VLLM_TMP_DIR}:{sub_env.get('PYTHONPATH', '')}".rstrip(":")
        t_s = time.perf_counter()
        rc, stdout_s, stderr_s, timed_out = _run_subproc_clean_pg(
            [sys.executable, "-c", code], env=sub_env, timeout_sec=att_timeout, sleep_after_kill=3.0,
        )
        out_all = (stdout_s + "\n" + stderr_s).strip()
        stderr_tail_30 = stderr_s.splitlines()[-30:]
        if timed_out:
            att = {
                "tensor_parallel_size": 2,
                "backend": b_name,
                "flex_block_mn": bm,
                "limit_mm_per_prompt": {"image": 0, "video": 0},
                "gpu_memory_utilization": 0.85,
                "timeout_budget_sec": att_timeout,
                "status": f"timeout_{att_timeout}s",
                "elapsed_sec": float(att_timeout),
                "payload": None,
                "stderr_last_30_lines": stderr_tail_30,
                "error_tail": out_all[-1500:],
            }
        else:
            ok_lines = [ln for ln in out_all.splitlines() if "R3A_VLLM_JSON:" in ln]
            kv_log = [ln for ln in out_all.splitlines() if any(w in ln.lower() for w in ("available kv cache", "gpu kv cache size", "block size", "mamba"))]
            payload_q = json.loads(ok_lines[-1].split("R3A_VLLM_JSON:", 1)[1]) if ok_lines else None
            # E2-2: Parse live TP=2 KV memory & token capacity from vLLM logs + cc when kv_cfg is None under MP client!
            m_gib = re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", out_all)
            m_tok = re.search(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", out_all)
            live_rank_gib = float(m_gib.group(1)) if m_gib else None
            live_log_toks = int(m_tok.group(1).replace(",", "")) if m_tok else None
            att = {
                "tensor_parallel_size": 2,
                "backend": b_name,
                "flex_block_mn": bm,
                "limit_mm_per_prompt": {"image": 0, "video": 0},
                "gpu_memory_utilization": 0.85,
                "timeout_budget_sec": att_timeout,
                "status": "boot_ok" if ok_lines else f"boot_failed_rc{rc}",
                "elapsed_sec": round(time.perf_counter() - t_s, 1),
                "payload": payload_q,
                "live_log_avail_kv_gib_per_rank": live_rank_gib,
                "live_log_gpu_kv_cache_tokens": live_log_toks,
                "key_kv_log_lines": kv_log[:12],
                "stderr_last_30_lines": [] if ok_lines else stderr_tail_30,
                "error_tail": "" if ok_lines else out_all[-1500:],
            }
        attempts.append(att)
        print(f"[Track Q1 TP=2] Qwen3.5-4B {b_name}(BLOCK={bm}, mm=0) -> {att['status']} ({att['elapsed_sec']}s)", flush=True)
        if att["status"] == "boot_ok":
            booted = True
            live_tp2_boot_info = att
            break

    # E2-2: Qwen3.5-4B exact architecture constants (8 Attn: n_kv=4, hd=256 -> 4096 B/tok/l; 24 GDN: 32x128x128 FP32 + 8192x3 FP16 = 2,146,304 B/l)
    qwen_mamba_page_b = (32 * 128 * 128 * 4) + (8192 * 3 * 2)  # 2,146,304 B/layer
    qwen_attn_tok_b = 2 * 4 * 256 * 2  # 4,096 B/tok/layer

    # If live TP=2 booted, derive live capacity_scaling directly from the ACTUAL live booted stock_kv_tokens & physical KV pool!
    live_tp2_cap = None
    if booted and live_tp2_boot_info is not None:
        ci_q = (live_tp2_boot_info.get("payload") or {}).get("cache_info", {})
        live_stock_toks = int(ci_q.get("kv_cache_size_tokens") or 0) or int(live_tp2_boot_info.get("live_log_gpu_kv_cache_tokens") or 0)
        live_phys_mib = float(ci_q.get("physical_kv_pool_mib") or 0.0)
        if live_phys_mib > 0.0:
            live_phys_bytes = int(round(live_phys_mib * (1024 ** 2)))
            phys_src = "live_inproc_kv_cfg_dedup"
        elif live_tp2_boot_info.get("live_log_avail_kv_gib_per_rank") is not None:
            # TP=2 total pool across both GPUs = 2 * per_rank_avail_gib (exact factor of 2 invariant with full 8/24 heads!)
            live_phys_bytes = int(round(2.0 * float(live_tp2_boot_info["live_log_avail_kv_gib_per_rank"]) * (1024 ** 3)))
            phys_src = "live_vllm_log_2x_per_rank_avail_kv_gib"
        else:
            live_phys_bytes = 0
            phys_src = "unavailable"
        if live_phys_bytes > 0 and live_stock_toks > 0:
            live_tp2_cap = {
                "source": "live_vllm_035_tp2_boot",
                "physical_kv_bytes_source": phys_src,
                "physical_kv_gib_total_tp2": round(live_phys_bytes / (1024 ** 3), 3),
                "live_stock_kv_tokens": live_stock_toks,
                "live_stock_block_size": ci_q.get("block_size"),
                "live_stock_num_gpu_blocks": ci_q.get("num_gpu_blocks"),
                "kv_cfg_inproc_available": bool(ci_q.get("kv_cfg_inproc_available", False)),
                "rows": compute_capacity_scaling_table(
                    physical_kv_bytes=live_phys_bytes, stock_kv_tokens=live_stock_toks,
                    n_attn_layers=8, n_mamba_layers=24, attn_tok_bytes_per_layer=qwen_attn_tok_b,
                    mamba_page_bytes_per_layer=qwen_mamba_page_b, max_seqs_list=(8, 16, 32, 64),
                ),
            }

    # E2-2: Strictly first-principles analytical projections (ZERO magic literals! Derived via n_shared_blocks * align_block_size!)
    ana_1t4 = derive_stock_align_kv_tokens_analytical(
        physical_kv_bytes=int(3.5 * 1024 ** 3), n_attn_layers=8, n_mamba_layers=24,
        attn_tok_bytes_per_layer=qwen_attn_tok_b, mamba_page_bytes_per_layer=qwen_mamba_page_b,
        align_block_size=576,
    )
    ana_2t4 = derive_stock_align_kv_tokens_analytical(
        physical_kv_bytes=int(13.5 * 1024 ** 3), n_attn_layers=8, n_mamba_layers=24,
        attn_tok_bytes_per_layer=qwen_attn_tok_b, mamba_page_bytes_per_layer=qwen_mamba_page_b,
        align_block_size=576,
    )
    qwen_cap_1t4 = {
        "source": "analytical_projection_block_size_576",
        "budget_gib": 3.5,
        "stock_derivation": ana_1t4,
        "rows": compute_capacity_scaling_table(
            physical_kv_bytes=int(3.5 * 1024 ** 3), stock_kv_tokens=ana_1t4["stock_kv_tokens"],
            n_attn_layers=8, n_mamba_layers=24, attn_tok_bytes_per_layer=qwen_attn_tok_b,
            mamba_page_bytes_per_layer=qwen_mamba_page_b, max_seqs_list=(8, 16, 32, 64),
        ),
    }
    qwen_cap_2t4_tp2 = {
        "source": "analytical_projection_block_size_576",
        "budget_gib": 13.5,
        "stock_derivation": ana_2t4,
        "rows": compute_capacity_scaling_table(
            physical_kv_bytes=int(13.5 * 1024 ** 3), stock_kv_tokens=ana_2t4["stock_kv_tokens"],
            n_attn_layers=8, n_mamba_layers=24, attn_tok_bytes_per_layer=qwen_attn_tok_b,
            mamba_page_bytes_per_layer=qwen_mamba_page_b, max_seqs_list=(8, 16, 32, 64),
        ),
    }

    # FIX 1 & FIX 4: Verify ZERO zombie GPU process VRAM leak on GPU 1 (> 13.5 GiB free) BEFORE Tier-1B!
    torch.cuda.set_device(gpu_id)
    free_b_q1, total_b_q1 = torch.cuda.mem_get_info(gpu_id)
    gpu1_free_gib = round(free_b_q1 / (1024 ** 3), 3)
    print(f"[Track Q1] GPU {gpu_id} free VRAM after TP=2 reap: {gpu1_free_gib:.3f} / {total_b_q1/(1024**3):.2f} GiB", flush=True)
    assert free_b_q1 > 13.5 * (1024 ** 3), f"FATAL: Zombie VRAM leak on GPU {gpu_id}! Only {gpu1_free_gib:.2f} GiB free (< 13.5 GiB)"

    # Guaranteed Tier-1B real upstream vLLM 0.35.0 BlockPool(block_size=16) + real GPU Qwen3.5-4B serving trace!
    wls_q = build_live_serving_workloads(rag_passages, family="qwen35", n_reqs=24, seed=42)
    arr_q = {f"{wn}_lam2.0": generate_poisson_arrivals(len(wls_q[wn]), 2.0, seed=42 + len(wn)) for wn in wls_q}
    tier1b_srv = run_tier1b_real_vllm_blockpool_gpu_serving(
        model_id=model_id, family="qwen35", gpu_id=gpu_id,
        zs_num_blocks=14000, workloads=wls_q, arrivals_map=arr_q, lambdas=(2.0,), max_num_seqs=8,
    )
    return {
        "model_id": model_id,
        "live_vllm_tp2_booted": booted,
        "live_vllm_tp2_attempts": attempts,
        "gpu1_free_gib_before_tier1b": gpu1_free_gib,
        "live_vllm_tp2_capacity_scaling_B_8_16_32_64": live_tp2_cap,
        "analytical_fixed_budget_projection_1xT4_3p5GiB": qwen_cap_1t4,
        "analytical_fixed_budget_projection_2xT4_TP2_13p5GiB": qwen_cap_2t4_tp2,
        "tier1b_real_vllm_blockpool_gpu_serving": tier1b_srv,
    }


def run_track_q1_worker(gpu_id: int, rag_passages: List[str], out_path: str) -> None:
    """Isolated spawn-process wrapper for Track Q1 so parent holds ZERO CUDA context before Sec 2!"""
    res_q1 = run_track_q1_qwen35_live_boot_and_tier1b(gpu_id=gpu_id, rag_passages=rag_passages)
    Path(out_path).write_text(json.dumps(res_q1, indent=2), encoding="utf-8")


# ============================================================================
# 5. OFFICIAL 6-TASK LOADER & SCORERS (FOR ZEROTILE ACCURACY LOCK, /tmp ONLY!)
# ============================================================================

def _normalize_qa(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score_qa(pred: str, golds: Sequence[str]) -> float:
    pred_clean = pred.strip().split("\n")[0].strip()
    pt = _normalize_qa(pred_clean).split()
    best = 0.0
    for g in golds:
        gt = _normalize_qa(str(g)).split()
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        common = Counter(pt) & Counter(gt)
        ns = sum(common.values())
        if ns == 0:
            continue
        p = ns / len(pt)
        r = ns / len(gt)
        best = max(best, 2.0 * p * r / (p + r))
    return best


def ruler_string_match_all(pred: str, refs: Sequence[str]) -> float:
    p_low = pred.lower()
    if not refs:
        return 0.0
    hits = sum(1 for r in refs if str(r).lower() in p_low)
    return float(hits) / float(len(refs))


def score_task_prediction(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task in LONGBENCH_TASKS:
        return f1_score_qa(pred, item["answers"])
    return ruler_string_match_all(pred, item["outputs"])


def split_longbench_natural_chunks(ctx: str, max_words_per_chunk: int = 1350) -> List[str]:
    parts = [p.strip() for p in re.split(r"\n(?=Passage \d+:)", ctx.strip()) if p.strip()]
    if not parts:
        parts = [ctx.strip()]
    clean_parts = []
    for p in parts:
        ws = p.split()
        if len(ws) <= max_words_per_chunk:
            clean_parts.append(p)
        else:
            sents = re.split(r"(?<=[.!?])\s+", p)
            cur, wc = [], 0
            for s in sents:
                sw = len(s.split())
                if cur and wc + sw > max_words_per_chunk:
                    clean_parts.append(" ".join(cur))
                    cur, wc = [s], sw
                else:
                    cur.append(s); wc += sw
            if cur:
                clean_parts.append(" ".join(cur))
    tot_w = sum(len(p.split()) for p in clean_parts)
    target_k = max(6, min(10, int(math.ceil(tot_w / max_words_per_chunk))))
    target_w = max(300, tot_w / target_k)
    chunks, cur_c, cur_w = [], [], 0
    for p in clean_parts:
        pw = len(p.split())
        if cur_c and (cur_w + pw > max_words_per_chunk or (cur_w >= target_w and len(chunks) < target_k - 1)):
            chunks.append("\n\n".join(cur_c) + "\n")
            cur_c, cur_w = [p], pw
        else:
            cur_c.append(p); cur_w += pw
    if cur_c:
        chunks.append("\n\n".join(cur_c) + "\n")
    return chunks


def parse_official_ruler_prompt(task: str, row: Dict[str, Any]) -> Tuple[str, str, str, str]:
    inp = str(row["input"])
    if "context" in row and isinstance(row["context"], str) and len(row["context"]) > 100 and row["context"] in inp:
        c_pos = inp.find(row["context"])
        pre_str, ctx_str, suf_str = inp[:c_pos], row["context"], inp[c_pos + len(row["context"]) :]
    else:
        if task == "niah_multikey_2":
            p_end = inp.index("\n") + 1
            q_pos = inp.rfind("\nWhat ")
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "vt":
            q_pos = inp.rfind("\nQuestion:")
            hdr = "hidden in the following text."
            p_end = inp.find(hdr) + len(hdr)
            while p_end < q_pos and inp[p_end] in "\r\n":
                p_end += 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "cwe":
            q_pos = inp.rfind("\nQuestion:")
            p_end = inp.rfind("\n1. ", 0, q_pos) + 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "fwe":
            q_pos = inp.rfind("\nQuestion:")
            marker = "coded words."
            p_end = inp.find(marker) + len(marker)
            if p_end < q_pos and inp[p_end] == " ":
                p_end += 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        else:
            raise ValueError(f"Unsupported RULER task: {task}")

    split_markers = {
        "niah_multikey_2": "mentioned in the provided text?",
        "vt": "in the text above.",
        "cwe": "in the above list?",
        "fwe": "in the above coded text?",
    }
    mk = split_markers[task]
    m_pos = suf_str.find(mk)
    if m_pos >= 0:
        q_str, ans_pref = suf_str[: m_pos + len(mk)], suf_str[m_pos + len(mk) :]
    else:
        a_pos = suf_str.find("Answer:")
        q_str, ans_pref = (suf_str[:a_pos], suf_str[a_pos:]) if a_pos >= 0 else (suf_str, "")
    assert pre_str + ctx_str + q_str + ans_pref == inp, f"Lossy RULER parse on {task}!"
    return pre_str, ctx_str, q_str, ans_pref


def split_ruler_context_lossless(ctx_str: str, task: str, k_chunks: int = 8) -> List[str]:
    L = len(ctx_str)
    if k_chunks <= 1 or L < k_chunks * 16:
        return [ctx_str]
    if task in ("niah_multikey_2", "vt"):
        cand = [m.end() for m in re.finditer(r"\n", ctx_str)]
    elif task == "cwe":
        cand = [m.start() for m in re.finditer(r"(?<=\s)\d+\.\s", ctx_str)]
    else:
        cand = [m.end() for m in re.finditer(r"\s+", ctx_str)]
    if len(cand) < k_chunks - 1:
        cand = [m.end() for m in re.finditer(r"\s+", ctx_str)]
    cand_arr = np.asarray(cand, dtype=np.int64)
    cuts = [0]
    for ci in range(1, k_chunks):
        target = int(round(ci * L / k_chunks))
        cut = int(cand_arr[int(np.argmin(np.abs(cand_arr - target)))])
        if cut <= cuts[-1]:
            higher = cand_arr[cand_arr > cuts[-1]]
            cut = int(higher[0]) if len(higher) > 0 else min(L, cuts[-1] + max(1, (L - cuts[-1]) // (k_chunks - ci + 1)))
        cuts.append(cut)
    cuts.append(L)
    chunks = [ctx_str[cuts[i] : cuts[i + 1]] for i in range(k_chunks)]
    assert "".join(chunks) == ctx_str
    return chunks


def load_6task_accuracy_lock_dataset(n_per_task: int = 5) -> Tuple[Dict[str, List[Dict]], List[str], Dict[str, Any]]:
    """
    Loads official THUDM/LongBench (2wikimqa, hotpotqa) + official HF NVIDIA/RULER mirror (niah_multikey_2,
    vt, cwe, fwe at 4096, K=8 chunks) strictly caching under `/tmp/_ruler_r3a_cache` (NEVER `/kaggle/working/`!).
    """
    from huggingface_hub import hf_hub_download
    ruler_cache = TMP_DIR / "_ruler_r3a_cache"
    ruler_cache.mkdir(parents=True, exist_ok=True)
    bmarks: Dict[str, List[Dict]] = {}
    rag_passages: List[str] = []
    meta: Dict[str, Any] = {"n_per_task": n_per_task, "ruler_cache_dir": str(ruler_cache)}

    # 1. Official LongBench
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zpath, "r") as zf:
        for task in LONGBENCH_TASKS:
            items = []
            with zf.open(f"data/{task}.jsonl") as f:
                for idx, line in enumerate(f):
                    row = json.loads(line.decode("utf-8"))
                    if task == "2wikimqa" and len(rag_passages) < 30:
                        for p in row["context"].split("\n\n"):
                            if len(p.split()) >= 120:
                                rag_passages.append(p.strip())
                    if len(items) < n_per_task:
                        items.append({
                            "id": f"lb_{task}_{idx}",
                            "chunks": split_longbench_natural_chunks(row["context"]),
                            "input": row["input"].strip(),
                            "answers": list(row["answers"]),
                        })
                    if len(items) >= n_per_task and (task != "2wikimqa" or len(rag_passages) >= 20):
                        break
            bmarks[task] = items
    meta["longbench_source"] = "THUDM/LongBench"

    # 2. Official HF RULER Mirrors (strictly caching in /tmp/_ruler_r3a_cache!)
    loaded_ruler = False
    for repo, pattern in (
        ("aldjalkdf/ruler", "{task}/validation_4096.jsonl"),
        ("tturing/ruler-500-llama2", "4096/data/{task}/validation.jsonl"),
    ):
        try:
            for task in RULER_TASKS:
                p = hf_hub_download(repo, pattern.format(task=task), repo_type="dataset", local_dir=str(ruler_cache))
                with open(p, "r", encoding="utf-8") as f:
                    rows = [json.loads(line) for _, line in zip(range(n_per_task), f)]
                items = []
                for idx, row in enumerate(rows):
                    pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt(task, row)
                    items.append({
                        "id": f"ruler_4096_{task}_{idx}",
                        "pre_str": pre_s,
                        "chunks": split_ruler_context_lossless(ctx_s, task, k_chunks=8),
                        "question_str": q_s,
                        "answer_prefix_str": ans_p,
                        "outputs": [str(x) for x in row["outputs"]],
                    })
                bmarks[task] = items
            meta["ruler_source"] = repo
            loaded_ruler = True
            break
        except Exception as e:
            meta[f"ruler_err_{repo}"] = f"{type(e).__name__}: {str(e)[:120]}"

    if not loaded_ruler:
        # Try lighteval parquet mirror
        import pandas as pd
        repo = "lighteval/RULER-4096-Qwen-3"
        for task in RULER_TASKS:
            p = hf_hub_download(repo, f"data/{task}-00000-of-00001.parquet", repo_type="dataset", local_dir=str(ruler_cache))
            df = pd.read_parquet(p)
            items = []
            for idx in range(min(n_per_task, len(df))):
                r = df.iloc[idx]
                outs = r["outputs"].tolist() if hasattr(r["outputs"], "tolist") else list(r["outputs"])
                row = {"input": str(r["input"]), "outputs": [str(x) for x in outs]}
                pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt(task, row)
                items.append({
                    "id": f"ruler_4096_{task}_{idx}",
                    "pre_str": pre_s,
                    "chunks": split_ruler_context_lossless(ctx_s, task, k_chunks=8),
                    "question_str": q_s,
                    "answer_prefix_str": ans_p,
                    "outputs": row["outputs"],
                })
            bmarks[task] = items
        meta["ruler_source"] = repo

    return bmarks, rag_passages, meta


def build_official_6task_prompt(family: str, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    if task in LONGBENCH_TASKS:
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        user_pre = "The following are given passages.\n"
        user_suf = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['input']}\nAnswer:"
        if family == "qwen35":
            return (
                f"<|im_start|>system\n{sys_t}<|im_end|>\n<|im_start|>user\n{user_pre}",
                f"{user_suf}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            )
        return (
            f"<|start_of_role|>system<|end_of_role|>{sys_t}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{user_pre}",
            f"{user_suf}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
        )
    pre_s, q_s, ans_p = item["pre_str"], item["question_str"], item["answer_prefix_str"].lstrip()
    if family == "qwen35":
        return (
            f"<|im_start|>user\n{pre_s}",
            f"{q_s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{ans_p}",
        )
    return (
        f"<|start_of_role|>user<|end_of_role|>{pre_s}",
        f"{q_s}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>{ans_p}",
    )


def merge_short_chunks_lossless(chunks_ids: List[torch.Tensor], min_len: int = 16) -> List[torch.Tensor]:
    """Advisory #1: Losslessly merges any <16-token chunk into its adjacent neighbor (0 tokens dropped!)."""
    if len(chunks_ids) <= 1:
        return list(chunks_ids)
    orig_cat = torch.cat(chunks_ids, dim=1)
    merged: List[torch.Tensor] = []
    carry: Optional[torch.Tensor] = None
    for c in chunks_ids:
        cur = torch.cat([carry, c], dim=1) if carry is not None else c
        carry = None
        if int(cur.shape[1]) < min_len:
            if merged:
                merged[-1] = torch.cat([merged[-1], cur], dim=1)
            else:
                carry = cur
        else:
            merged.append(cur)
    if carry is not None:
        if merged:
            merged[-1] = torch.cat([merged[-1], carry], dim=1)
        else:
            merged.append(carry)
    assert torch.equal(torch.cat(merged, dim=1), orig_cat), "Lossy short-chunk merge!"
    return merged


@torch.inference_mode()
def greedy_decode_from_state(
    adp: HybridAdapter, Hm, Cm, KVm, lg0: torch.Tensor, start_pos: int, max_new: int,
    first_valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[str, List[int]]:
    dev = adp.dev
    # Advisory #2: Family stop tokens (<|im_end|>, <|end_of_text|>, <|end_of_role|>, <|endoftext|>)!
    stop_ids = set()
    if adp.tok.eos_token_id is not None:
        stop_ids.add(int(adp.tok.eos_token_id))
    for st in ("<|im_end|>", "<|end_of_text|>", "<|end_of_role|>", "<|endoftext|>"):
        tid = adp.tok.convert_tokens_to_ids(st)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)
    gen_ids = [int(lg0.argmax(-1).item())]
    cur_p = start_pos
    fvm = first_valid_mask
    for _ in range(max(0, max_new - 1)):
        if gen_ids[-1] in stop_ids:
            break
        nxt = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
        if fvm is not None:
            fvm = torch.cat([fvm, torch.ones((1,), dtype=torch.bool, device=dev)], dim=0)
        Hm, Cm, KVm, lg_s = adp.full_prefill(nxt, Hm, Cm, KVm, start_pos=cur_p, first_layer_valid_mask=fvm)
        gen_ids.append(int(lg_s.argmax(-1).item()))
        cur_p += 1
    return adp.tok.decode(gen_ids, skip_special_tokens=True).strip(), gen_ids


# ============================================================================
# 6. REAL 2-PHASE ZEROSTATE OFFLOAD PCIE GEN3 x16 GANTT TIMELINE BENCHMARK
# ============================================================================

def run_pcie_calibration_sweep(dev: torch.device) -> List[Dict[str, Any]]:
    rows = []
    for mb in (1, 16, 64, 256, 512):
        n_el = (mb * 1024 * 1024) // 2
        c = torch.empty((n_el,), dtype=torch.float16, pin_memory=True)
        g = torch.empty((n_el,), dtype=torch.float16, device=dev)
        g.copy_(c, non_blocking=True); torch.cuda.synchronize(dev)
        th, td = [], []
        for _ in range(8):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); g.copy_(c, non_blocking=True); e1.record(); e1.synchronize()
            th.append(e0.elapsed_time(e1))
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); c.copy_(g, non_blocking=True); e1.record(); e1.synchronize()
            td.append(e0.elapsed_time(e1))
        h_ms, d_ms = float(np.median(th)), float(np.median(td))
        nb = mb * 1024 * 1024
        rows.append({
            "size_mb": mb,
            "h2d_ms": round(h_ms, 3), "h2d_gb_s": round((nb / 1e9) / max(1e-6, h_ms / 1000.0), 2),
            "d2h_ms": round(d_ms, 3), "d2h_gb_s": round((nb / 1e9) / max(1e-6, d_ms / 1000.0), 2),
        })
        del c, g
    torch.cuda.empty_cache()
    return rows


@torch.inference_mode()
def run_2phase_pcie_gantt_benchmark(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs_zs: List[Dict], q_ids: torch.Tensor, L_sys: int, L_target: int
) -> Dict[str, Any]:
    """
    100% REAL Pinned-CPU <-> T4-GPU PCIe Gen3 x16 2-Phase ZeroStateOffloadConnectorV1 Gantt Timeline:
      - Phase 1 H2D (`adp.phase1_sdpa_layers`: {15} Granite [1 layer] / {7, 11} Qwen3.5 [2 layers] —
        ee_stop_layer exits right after q_proj + INT8 centroids so it does NOT need KV_full in Stage 0!)
        overlapped concurrently with Stage-0 pre-SDPA compute (`0 .. first_phase1_layer - 1`)!
      - Phase 2 H2D (`adp.phase2_rest_layers`: {25, 35} Granite [2 layers] / {15,19,23,27,31} Qwen3.5 [5 layers])
        overlapped concurrently with Stage-1 `hot50` chunks (`0 .. L_first`)!
      - Records exact CUDA-event [t_start_ms, t_end_ms] Gantt bars relative to t=0 + payload reductions!
    """
    dev = adp.dev
    K = len(pcs_zs)
    L_ctx = sum(pc["len"] for pc in pcs_zs)
    kv_deep_bytes = sum(count_bytes_recursive(pc["kv_doc"])[0] for pc in pcs_zs)
    cent_bytes = sum(count_bytes_recursive(pc["centroids"])[0] for pc in pcs_zs)
    zs_total_bytes = kv_deep_bytes + cent_bytes
    n_deep = len(adp.deep_attn_layers)
    kv_per_layer = kv_deep_bytes // max(1, n_deep)
    kv_all_bytes = kv_per_layer * len(adp.attn_layers)

    rec_ssm_fp32 = len(adp.rec_layers) * adp.n_rec_heads * adp.rec_d1 * adp.rec_d2 * 4
    rec_ssm_fp16 = rec_ssm_fp32 // 2
    rec_conv_fp16 = len(adp.rec_layers) * adp.conv_dim * (adp.k_conv - 1) * 2
    rec_fp32_all = K * (rec_ssm_fp32 + rec_conv_fp16)
    rec_fp16_all = K * (rec_ssm_fp16 + rec_conv_fp16)
    href_first_bytes = L_ctx * adp.hidden_size * 2

    # E4-1: Include INT8 centroid bytes in ZeroState-V1 total offloaded payload!
    payloads_bytes = {
        "lmcache_stateful_fp32": kv_all_bytes + rec_fp32_all,
        "lmcache_stateful_fp16": kv_all_bytes + rec_fp16_all,
        "cacheblend_kv_plus_href": kv_all_bytes + href_first_bytes,
        "tail_replay_kv_plus_linear_href": kv_all_bytes + href_first_bytes,
        "zerostate_v1_kv_deep_plus_centroids": zs_total_bytes,
        "zerostate_v1_kv_deep_only_ref": kv_deep_bytes,
    }

    def _bench_memcpy(n_bytes: int, direction: str = "h2d", n_rep: int = 8) -> float:
        n_el = max(1, n_bytes // 2)
        cb = torch.empty((n_el,), dtype=torch.float16, pin_memory=True)
        gb = torch.empty((n_el,), dtype=torch.float16, device=dev)
        (gb.copy_(cb, non_blocking=True) if direction == "h2d" else cb.copy_(gb, non_blocking=True))
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(n_rep):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            (gb.copy_(cb, non_blocking=True) if direction == "h2d" else cb.copy_(gb, non_blocking=True))
            e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1))
        del cb, gb
        return round(float(np.median(ts)), 3)

    connector_rows: Dict[str, Any] = {}
    for cname, nb in payloads_bytes.items():
        h2d_ms = _bench_memcpy(nb, "h2d", n_rep=8)
        d2h_ms = _bench_memcpy(nb, "d2h", n_rep=5)
        mb = round(nb / (1024 ** 2), 3)
        connector_rows[cname] = {
            "payload_mb": mb,
            "h2d_sync_ms": h2d_ms,
            "d2h_sync_ms": d2h_ms,
            "h2d_gb_s": round((nb / 1e9) / max(1e-6, h2d_ms / 1000.0), 2),
            "ratio_vs_zerostate_x": round(nb / max(1, zs_total_bytes), 2),
            "docs_per_16gib_cpu": int((16 * 1024) // max(0.01, mb)),
        }

    # Prepare pinned buffers for Phase 1 (early SDPA probe layers + INT8 centroids!) & Phase 2 (remaining deep layers)
    n_p1 = len(adp.phase1_sdpa_layers)
    n_p2 = len(adp.phase2_rest_layers)
    n_el_l = max(1, kv_per_layer // 2)
    n_el_c = max(1, cent_bytes // 2)
    cpu_p1 = [torch.empty((n_el_l,), dtype=torch.float16, pin_memory=True) for _ in range(n_p1)]
    gpu_p1 = [torch.empty((n_el_l,), dtype=torch.float16, device=dev) for _ in range(n_p1)]
    cpu_cent = torch.empty((n_el_c,), dtype=torch.float16, pin_memory=True)
    gpu_cent = torch.empty((n_el_c,), dtype=torch.float16, device=dev)
    cpu_p2 = [torch.empty((n_el_l,), dtype=torch.float16, pin_memory=True) for _ in range(n_p2)]
    gpu_p2 = [torch.empty((n_el_l,), dtype=torch.float16, device=dev) for _ in range(n_p2)]

    # Pre-build early SDPA KV on GPU for real Stage-0 post-SDPA compute
    q_sub = subsample_query_for_probe(q_ids, max_q=64)
    first_p1_layer = min(adp.phase1_sdpa_layers) if adp.phase1_sdpa_layers else adp.ee_stop_layer
    K_p1_cat, V_p1_cat = {}, {}
    for li in adp.phase1_sdpa_layers:
        kl, vl = [KVp0[li][0]], [KVp0[li][1]]
        cp_i = L_sys
        for pc in pcs_zs:
            kl.append(adp.shift_kv_rope(pc["kv_doc"][li][0], cp_i - pc["L_A"]))
            vl.append(pc["kv_doc"][li][1])
            cp_i += pc["len"]
        K_p1_cat[li], V_p1_cat[li] = torch.cat(kl, dim=2), torch.cat(vl, dim=2)
    cent_by_l = {
        li: [{"q": torch.cat([pc["centroids"][li]["q"] for pc in pcs_zs], dim=0), "s": torch.cat([pc["centroids"][li]["s"] for pc in pcs_zs], dim=0)}]
        for li in adp.probe_layers
    }
    hot_pcs = pcs_zs[: max(1, K // 2)]  # 50% hot chunks (tightest overlap test!)

    def _run_stage0_pre():
        h = adp.embed(q_sub)
        for li in range(first_p1_layer):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
            else:
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        return h

    def _run_stage0_post(h):
        for li in range(first_p1_layer, adp.ee_stop_layer + 1):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
            elif li == adp.ee_stop_layer:
                _, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, None, None, centroid_list=cent_by_l[li], exit_after_centroid=True)
                break
            elif li in adp.probe_set:
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_p1_cat[li], V_p1_cat[li], centroid_list=cent_by_l[li])
            else:
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_p1_cat[li], V_p1_cat[li])
        return h

    def _run_stage1_hot50():
        Hm = {k: v.clone() for k, v in Hp0.items()}
        Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
        KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
        cp_s = L_sys
        for pc in hot_pcs:
            h = adp.embed(pc["ids"])
            for li in range(adp.first_attn_layer + 1):
                if li in adp.rec_set:
                    h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                    Hm[li], Cm[li] = Ho, co
                else:
                    Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp_s, Kp, Vp)
                    KVm[li] = (Ka, Va)
            cp_s += pc["len"]
        return h

    h2d_stream = torch.cuda.Stream(device=dev)
    compute_stream = torch.cuda.current_stream(device=dev)

    # Warmup
    _h0 = _run_stage0_pre(); _ = _run_stage0_post(_h0); _ = _run_stage1_hot50()
    torch.cuda.synchronize(dev)

    t_comp_list, t_h2d_list, t_ovl_list = [], [], []
    gantt_samples: List[Dict[str, Any]] = []
    for _ in range(6):
        # 1. Compute alone (Stage 0 + Stage 1 hot50)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        _h = _run_stage0_pre(); _ = _run_stage0_post(_h); _ = _run_stage1_hot50()
        e1.record(); e1.synchronize()
        t_comp_list.append(e0.elapsed_time(e1))

        # 2. Total H2D alone (Phase 1 + INT8 centroids + Phase 2)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        gpu_cent.copy_(cpu_cent, non_blocking=True)
        for idx in range(n_p1):
            gpu_p1[idx].copy_(cpu_p1[idx], non_blocking=True)
        for idx in range(n_p2):
            gpu_p2[idx].copy_(cpu_p2[idx], non_blocking=True)
        e1.record(); e1.synchronize()
        t_h2d_list.append(e0.elapsed_time(e1))

        # 3. LIVE 2-PHASE ASYNC OVERLAP GANTT!
        ev_orig = torch.cuda.Event(True)
        ev_p1_s, ev_p1_e = torch.cuda.Event(True), torch.cuda.Event(True)
        ev_s0a_s, ev_s0a_e = torch.cuda.Event(True), torch.cuda.Event(True)
        ev_s0b_s, ev_s0b_e = torch.cuda.Event(True), torch.cuda.Event(True)
        ev_p2_s, ev_p2_e = torch.cuda.Event(True), torch.cuda.Event(True)
        ev_s1_s, ev_s1_e = torch.cuda.Event(True), torch.cuda.Event(True)
        ev_s2_rdy = torch.cuda.Event(True)

        ev_orig.record(compute_stream)
        h2d_stream.wait_event(ev_orig)

        # Launch Phase-1 H2D (incl. INT8 centroids) + Phase-2 H2D asynchronously on h2d_stream!
        with torch.cuda.stream(h2d_stream):
            ev_p1_s.record(h2d_stream)
            gpu_cent.copy_(cpu_cent, non_blocking=True)
            for idx in range(n_p1):
                gpu_p1[idx].copy_(cpu_p1[idx], non_blocking=True)
            ev_p1_e.record(h2d_stream)
            ev_p2_s.record(h2d_stream)
            for idx in range(n_p2):
                gpu_p2[idx].copy_(cpu_p2[idx], non_blocking=True)
            ev_p2_e.record(h2d_stream)

        # Compute stream: Stage-0 pre-SDPA -> wait(Phase-1) -> Stage-0 post-SDPA -> Stage-1 hot50 -> wait(Phase-2)!
        ev_s0a_s.record(compute_stream)
        _h = _run_stage0_pre()
        ev_s0a_e.record(compute_stream)
        compute_stream.wait_event(ev_p1_e)
        ev_s0b_s.record(compute_stream)
        _ = _run_stage0_post(_h)
        ev_s0b_e.record(compute_stream)
        ev_s1_s.record(compute_stream)
        _ = _run_stage1_hot50()
        ev_s1_e.record(compute_stream)
        compute_stream.wait_event(ev_p2_e)
        ev_s2_rdy.record(compute_stream)
        ev_s2_rdy.synchronize()

        tot_ovl = ev_orig.elapsed_time(ev_s2_rdy)
        t_ovl_list.append(tot_ovl)
        gantt_samples.append({
            "phase1_h2d": [ev_orig.elapsed_time(ev_p1_s), ev_orig.elapsed_time(ev_p1_e)],
            "stage0_pre_sdpa": [ev_orig.elapsed_time(ev_s0a_s), ev_orig.elapsed_time(ev_s0a_e)],
            "stage0_post_sdpa": [ev_orig.elapsed_time(ev_s0b_s), ev_orig.elapsed_time(ev_s0b_e)],
            "phase2_h2d": [ev_orig.elapsed_time(ev_p2_s), ev_orig.elapsed_time(ev_p2_e)],
            "stage1_hot50": [ev_orig.elapsed_time(ev_s1_s), ev_orig.elapsed_time(ev_s1_e)],
            "stage2_ready_ms": tot_ovl,
            "phase1_exposed_stall_ms": max(0.0, ev_s0a_e.elapsed_time(ev_s0b_s)),
            "phase2_exposed_stall_ms": max(0.0, ev_s1_e.elapsed_time(ev_s2_rdy)),
        })

    med_idx = int(np.argsort(t_ovl_list)[len(t_ovl_list) // 2])
    med_gantt = gantt_samples[med_idx]
    t_comp = float(np.median(t_comp_list))
    t_h2d = float(np.median(t_h2d_list))
    t_ovl = float(np.median(t_ovl_list))
    exposed = max(0.0, t_ovl - t_comp)
    overlap_pct = max(0.0, min(100.0, 100.0 * (1.0 - exposed / max(1e-6, t_h2d))))

    del cpu_p1, gpu_p1, cpu_p2, gpu_p2, cpu_cent, gpu_cent, K_p1_cat, V_p1_cat
    gc.collect(); torch.cuda.empty_cache()

    # Edit #4(a) & E4-1: FULL K-chunk Stage-1 + Stage-2 Layerwise LMCache Stateful (FP32 & FP16) real concurrent overlap!
    # Runs ALL K chunks (`pcs_zs`, 100% honest overlap window!) transferring ALL rec_layers + ALL attn_layers layer-by-layer!
    n_rec_l = len(adp.rec_layers)
    n_attn_l = len(adp.attn_layers)
    rec_per_l_fp32 = rec_fp32_all // max(1, n_rec_l)
    rec_per_l_fp16 = rec_fp16_all // max(1, n_rec_l)
    s12_sel_idx = [torch.linspace(0, pc["len"] - 1, max(16, int(round(0.15 * pc["len"]))), dtype=torch.long, device=dev) for pc in pcs_zs]

    def _run_full_stage1_stage2_compute(layer_ready_evs: Optional[Dict[int, torch.cuda.Event]] = None):
        Hm = {k: v.clone() for k, v in Hp0.items()}
        Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
        KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
        h_sels = []
        cp_s = L_sys
        for idx_c, pc in enumerate(pcs_zs):
            h = adp.embed(pc["ids"])
            for li in range(adp.first_attn_layer + 1):
                if layer_ready_evs is not None and idx_c == 0 and li in layer_ready_evs:
                    compute_stream.wait_event(layer_ready_evs[li])
                if li in adp.rec_set:
                    h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                    Hm[li], Cm[li] = Ho, co
                else:
                    Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp_s, Kp, Vp)
                    KVm[li] = (Ka, Va)
            h_sels.append((h[:, s12_sel_idx[idx_c], :], cp_s))
            cp_s += pc["len"]
        for idx_c, pc in enumerate(pcs_zs):
            h_s, cp_c = h_sels[idx_c]
            sidx = s12_sel_idx[idx_c]
            for li in range(adp.first_attn_layer + 1, adp.n_layers):
                if layer_ready_evs is not None and idx_c == 0 and li in layer_ready_evs:
                    compute_stream.wait_event(layer_ready_evs[li])
                if li in adp.rec_set:
                    h_s, Ho, co, _ = adp.run_rec_layer(li, h_s, Hm[li], Cm[li])
                    Hm[li], Cm[li] = Ho, co
                else:
                    Ks = adp.shift_kv_rope(pc["kv_doc"][li][0], cp_c - pc["L_A"])
                    Vd = pc["kv_doc"][li][1]
                    Kp, Vp = KVm[li]
                    h_s, Ka, Va, _ = adp.run_attn_layer(li, h_s, sidx, cp_c, Kp, Vp, Ks, Vd)
                    KVm[li] = (Ka, Va)
        return h_s

    # Measure Full K-chunk Stage-1+Stage-2 compute alone (warmup + median of 4 reps)
    _ = _run_full_stage1_stage2_compute(None)
    torch.cuda.synchronize(dev)
    t_s12_alone_l = []
    for _ in range(4):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); _ = _run_full_stage1_stage2_compute(None); e1.record(); e1.synchronize()
        t_s12_alone_l.append(e0.elapsed_time(e1))
    t_s12_alone = float(np.median(t_s12_alone_l))

    full_lw_lmc: Dict[str, Any] = {
        "compute_window_chunks": f"all_{K}_chunks_100pct",
        "full_stage1_stage2_compute_alone_ms": round(t_s12_alone, 2),
    }
    for dt_tag, rec_l_b in (("fp32", rec_per_l_fp32), ("fp16", rec_per_l_fp16)):
        c_rec = torch.empty((max(1, rec_l_b // 2),), dtype=torch.float16, pin_memory=True)
        g_rec = torch.empty((max(1, rec_l_b // 2),), dtype=torch.float16, device=dev)
        c_kv = torch.empty((max(1, kv_per_layer // 2),), dtype=torch.float16, pin_memory=True)
        g_kv = torch.empty((max(1, kv_per_layer // 2),), dtype=torch.float16, device=dev)
        t_lw_runs, t_l0_runs = [], []
        for _ in range(4):
            ev_map = {li: torch.cuda.Event(False) for li in range(adp.n_layers)}
            e0, e_l0, e1 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(compute_stream)
            h2d_stream.wait_event(e0)
            with torch.cuda.stream(h2d_stream):
                for li in range(adp.n_layers):
                    if li in adp.rec_set:
                        g_rec.copy_(c_rec, non_blocking=True)
                    else:
                        g_kv.copy_(c_kv, non_blocking=True)
                    ev_map[li].record(h2d_stream)
                    if li == 0:
                        e_l0.record(h2d_stream)
            _ = _run_full_stage1_stage2_compute(ev_map)
            e1.record(compute_stream)
            e1.synchronize()
            t_lw_runs.append(e0.elapsed_time(e1))
            t_l0_runs.append(e0.elapsed_time(e_l0))
        t_lw_med = float(np.median(t_lw_runs))
        full_lw_lmc[f"lmcache_stateful_full_s1_s2_layerwise_{dt_tag}"] = {
            "total_payload_mb": round((kv_all_bytes + (rec_fp32_all if dt_tag == "fp32" else rec_fp16_all)) / (1024 ** 2), 2),
            "layer0_blocking_h2d_ms": round(float(np.median(t_l0_runs)), 3),
            "concurrent_e2e_ms": round(t_lw_med, 2),
            "exposed_pcie_stall_ms": round(max(0.0, t_lw_med - t_s12_alone), 2),
        }
        del c_rec, g_rec, c_kv, g_kv
    gc.collect(); torch.cuda.empty_cache()

    # Edit #4(b) & E4-1: Concurrent B in {4, 8} Contended PCIe Gen3 x16 Bandwidth & Queueing Benchmark!
    # Uses STRICTLY DISJOINT non-overlapping per-stream slices (<= 64 MiB total: 16 MiB/stream @ B=4, 8 MiB/stream @ B=8, ZERO CUDA write-write race!).
    slab_bytes = 64 * 1024 * 1024
    c_slab = torch.empty((slab_bytes // 2,), dtype=torch.float16, pin_memory=True)
    g_slab = torch.empty((slab_bytes // 2,), dtype=torch.float16, device=dev)
    g_slab.copy_(c_slab, non_blocking=True); torch.cuda.synchronize(dev)

    def _bench_contended_B(single_req_bytes: int, B_conc: int, n_rep: int = 4) -> Tuple[float, float]:
        streams = [torch.cuda.Stream(device=dev) for _ in range(B_conc)]
        per_stream_bytes = slab_bytes // int(B_conc)
        per_stream_el = per_stream_bytes // 2
        c_views = [c_slab[s_i * per_stream_el : (s_i + 1) * per_stream_el] for s_i in range(B_conc)]
        g_views = [g_slab[s_i * per_stream_el : (s_i + 1) * per_stream_el] for s_i in range(B_conc)]
        assert len({gv.data_ptr() for gv in g_views}) == B_conc, "Stream destination buffers overlap!"
        tot_b = int(single_req_bytes) * int(B_conc)
        ts_b = []
        for _ in range(n_rep):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(compute_stream)
            done_ev = []
            for s_i, st in enumerate(streams):
                st.wait_event(e0)
                cv_i, gv_i = c_views[s_i], g_views[s_i]
                with torch.cuda.stream(st):
                    rem = int(single_req_bytes)
                    while rem > 0:
                        chunk_b = min(rem, per_stream_bytes)
                        n_el = max(1, chunk_b // 2)
                        gv_i[:n_el].copy_(cv_i[:n_el], non_blocking=True)
                        rem -= chunk_b
                    ev_s = torch.cuda.Event(False)
                    ev_s.record(st)
                    done_ev.append(ev_s)
            for ev_s in done_ev:
                compute_stream.wait_event(ev_s)
            e1.record(compute_stream); e1.synchronize()
            ts_b.append(e0.elapsed_time(e1))
        med_ms = float(np.median(ts_b))
        eff_gbs = (tot_b / 1e9) / max(1e-6, med_ms / 1000.0)
        return round(med_ms, 2), round(eff_gbs, 2)

    contended_pcie: Dict[str, Any] = {}
    for B_c in (4, 8):
        b_row: Dict[str, Any] = {}
        for cname in ("lmcache_stateful_fp32", "lmcache_stateful_fp16", "tail_replay_kv_plus_linear_href", "zerostate_v1_kv_deep_plus_centroids"):
            nb = payloads_bytes[cname]
            ms_c, gbs_c = _bench_contended_B(nb, B_c, n_rep=4)
            b_row[cname] = {
                "total_payload_mb": round((nb * B_c) / (1024 ** 2), 2),
                "contended_h2d_ms": ms_c,
                "effective_gb_s": gbs_c,
            }
        zs_ms = max(0.01, b_row["zerostate_v1_kv_deep_plus_centroids"]["contended_h2d_ms"])
        b_row["contended_h2d_transfer_reduction_vs_lmc_fp32_x"] = round(b_row["lmcache_stateful_fp32"]["contended_h2d_ms"] / zs_ms, 2)
        b_row["contended_h2d_transfer_reduction_vs_lmc_fp16_x"] = round(b_row["lmcache_stateful_fp16"]["contended_h2d_ms"] / zs_ms, 2)
        b_row["contended_h2d_transfer_reduction_vs_tail_replay_x"] = round(b_row["tail_replay_kv_plus_linear_href"]["contended_h2d_ms"] / zs_ms, 2)
        contended_pcie[f"B_{B_c}"] = b_row
    del c_slab, g_slab
    gc.collect(); torch.cuda.empty_cache()

    # Edit #4(c) & E4-1: Explicit Tier-2 CPU RAM Capacity table (docs / 16 GiB & docs / 64 GiB, incl. INT8 centroids!)
    zs_mb = connector_rows["zerostate_v1_kv_deep_plus_centroids"]["payload_mb"]
    tier2_cpu_cap = {}
    for cname in ("zerostate_v1_kv_deep_plus_centroids", "tail_replay_kv_plus_linear_href", "lmcache_stateful_fp16", "lmcache_stateful_fp32"):
        mb_c = connector_rows[cname]["payload_mb"]
        tier2_cpu_cap[cname] = {
            "payload_mb_per_doc": mb_c,
            "docs_per_16gib_cpu": int((16 * 1024) // max(0.01, mb_c)),
            "docs_per_64gib_cpu": int((64 * 1024) // max(0.01, mb_c)),
            "zerostate_capacity_gain_x": round(mb_c / max(0.01, zs_mb), 2),
        }

    return {
        "L_target": L_target,
        "L_ctx": L_ctx,
        "K_chunks": K,
        "phase1_layers": list(adp.phase1_sdpa_layers),
        "phase2_layers": list(adp.phase2_rest_layers),
        "connectors": connector_rows,
        "tier2_cpu_ram_capacity": tier2_cpu_cap,
        "full_stage1_stage2_layerwise_lmcache": full_lw_lmc,
        "concurrent_B4_B8_contended_pcie": contended_pcie,
        "zerostate_2phase_async_gantt": {
            "compute_alone_ms": round(t_comp, 2),
            "h2d_total_alone_ms": round(t_h2d, 2),
            "concurrent_e2e_ms": round(t_ovl, 2),
            "total_exposed_pcie_stall_ms": round(exposed, 2),
            "phase1_exposed_stall_ms": round(med_gantt["phase1_exposed_stall_ms"], 3),
            "phase2_exposed_stall_ms": round(med_gantt["phase2_exposed_stall_ms"], 3),
            "overlap_pct": round(overlap_pct, 2),
            "gantt_timeline_ms": {
                k: ([round(x, 2) for x in v] if isinstance(v, list) else round(v, 2))
                for k, v in med_gantt.items()
                if not k.endswith("_stall_ms")
            },
        },
    }


# ============================================================================
# 7. SECTION 2 PER-GPU WORKER (HF-EQUIV + ZEROTILE LOCK + LATENCY + PCIE)
# ============================================================================

def run_sec2_gpu_worker(
    gpu_id: int,
    family: str,
    model_id: str,
    bmarks_6task: Dict[str, List[Dict]],
    sample_texts: List[str],
    out_path: str,
) -> None:
    set_worker_xdg_tmp(gpu_id)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[Sec2 GPU{gpu_id}:{family}]"
    t0 = time.perf_counter()

    def save_ckpt(d: Dict[str, Any]):
        Path(out_path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = (AutoModelForImageTextToText if family == "qwen35" else AutoModelForCausalLM).from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa",
    )
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)

    res: Dict[str, Any] = {
        "family": family,
        "model_id": model_id,
        "device_name": torch.cuda.get_device_name(gpu_id),
        "model_vram_gb": round(torch.cuda.memory_allocated(dev) / (1024 ** 3), 3),
        "unified_method_spec": {
            "name": "ZeroState-V1",
            "probe": "PagedRoute_FusedSDPA_INT8_EE_ExitLayerOpt",
            "stage1_bypass": "ZeroTile-HotStage1-Bypass (zero entropy thresholds)",
            "physics_mode": "Freeze (L_char=0)",
            "write_preroll": False,
            "block_size": 16,
            "probe_layers": list(adp.probe_layers),
            "ee_stop_layer": int(adp.ee_stop_layer),
            "phase1_sdpa_layers": list(adp.phase1_sdpa_layers),
            "tile_tokens": int(adp.tile_tokens),
            "centroid_nope_only": bool(adp.centroid_nope_only),
        },
    }

    long_ids = tok(" ".join(sample_texts), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    while long_ids.shape[1] < 13000:
        long_ids = torch.cat([long_ids, long_ids], dim=1)

    # --- STEP 2.0: MANDATORY HF-EQUIV + PAGEDKV + ZERO VIEW-LEAK + EXIT-LAYER BIT-EXACTNESS ---
    eq_ids = long_ids[:, :256].contiguous()
    with torch.inference_mode():
        hf_lg = mdl(eq_ids, use_cache=False).logits.float()
        _, _, _, my_lg = adp.full_prefill(eq_ids, return_all_logits=True)
        pool_eq = PagedKVPool(adp.attn_layers, max_blocks=64, n_kv_heads=adp.n_kv_heads, head_dim=adp.head_dim, dtype=adp.dtype, device=dev, block_size=16)
        _, _, bt_eq, pg_lg = adp.full_prefill_paged(eq_ids, pool_eq)
        pool_eq.free_blocks(bt_eq)
        del pool_eq

        def _kl_lg(p_lg, q_lg):
            lp = F.log_softmax(p_lg, dim=-1)
            lq = F.log_softmax(q_lg, dim=-1)
            return max(0.0, float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item()))

        kl_my_hf = _kl_lg(hf_lg, my_lg)
        kl_pg_hf = _kl_lg(hf_lg, pg_lg)
        max_diff_pg_my = float((pg_lg - my_lg).abs().max().item())

        eq_pref = eq_ids[:, :128].contiguous()
        # R3-1: Exact 50-step teacher-forced incremental decode equivalence gate (primary!)
        hf_tf_lg = hf_lg[:, 127:177, :]  # [1, 50, V] predicting eq_ids[:, 128:178]
        Hg, Cg, KVg, lg_step = adp.full_prefill(eq_pref)
        for li in adp.rec_layers:
            cb = Cg[li]
            assert cb.untyped_storage().nbytes() == cb.numel() * cb.element_size(), f"new_conv leak at L{li}"
        my_tf_lgs = [lg_step]
        for step_i in range(49):
            gt_tok = eq_ids[:, 128 + step_i : 129 + step_i]
            Hg, Cg, KVg, lg_step = adp.full_prefill(gt_tok, Hg, Cg, KVg, start_pos=128 + step_i)
            my_tf_lgs.append(lg_step)
        my_tf_lg = torch.stack(my_tf_lgs, dim=1)  # [1, 50, V]
        tf50_mean_kl = _kl_lg(hf_tf_lg, my_tf_lg)
        tf50_top1 = int((my_tf_lg.argmax(-1) == hf_tf_lg.argmax(-1)).sum().item())
        del Hg, Cg, KVg, my_tf_lgs, my_tf_lg, hf_tf_lg

        # Diagnostic free-form 50-token raw greedy match (NO min_new_tokens confound!)
        hf_gen = mdl.generate(
            input_ids=eq_pref, attention_mask=torch.ones_like(eq_pref),
            max_new_tokens=50, eos_token_id=None,
            do_sample=False, use_cache=True,
            pad_token_id=(tok.eos_token_id if tok.eos_token_id is not None else 0),
        )[0, 128:].tolist()
        Hg2, Cg2, KVg2, lg_g2 = adp.full_prefill(eq_pref)
        my_gen = [int(lg_g2.argmax(-1).item())]
        for step_i in range(49):
            nxt = torch.tensor([[my_gen[-1]]], dtype=torch.long, device=dev)
            Hg2, Cg2, KVg2, lg_g2 = adp.full_prefill(nxt, Hg2, Cg2, KVg2, start_pos=128 + step_i)
            my_gen.append(int(lg_g2.argmax(-1).item()))
        mismatches_50 = sum(int(a != b) for a, b in zip(hf_gen, my_gen))

        eq_1536 = long_ids[:, :1536].contiguous()
        _, _, _, lg_s1536 = adp.full_prefill(eq_1536, chunked_if_large=False)
        _, _, _, lg_c1536 = adp.full_prefill(eq_1536, chunked_if_large=True)
        kl_chunked_1536 = _kl_lg(lg_s1536, lg_c1536)
        del hf_lg, my_lg, pg_lg, Hg2, Cg2, KVg2, eq_pref, eq_1536, lg_s1536, lg_c1536
        gc.collect(); torch.cuda.empty_cache()

    # Strict L_A == 1 neutral delimiter anchor
    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    assert int(neut_ids.shape[1]) == 1, f"FATAL: neutral anchor L_A != 1: {neut_ids.shape}"
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, 1)

    # Verify exit-layer optimization AND PagedKVPool vs Dense bit-exactness on Unified ZeroState-V1!
    lb0 = bmarks_6task["2wikimqa"][0]
    pref_str = "Answer the question based on the given passages.\nThe following are given passages.\n"
    pref_ids = tok(pref_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_sys = int(pref_ids.shape[1])
    Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
    q_base = tok(f"\nQuestion: {lb0['input']}\nAnswer:", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    pcs_chk = [compile_for_system(adp, long_ids[:, i * 256 : (i + 1) * 256].contiguous(), neutral_anchor, "zerostate_v1") for i in range(2)]
    ts_opt = run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs_chk], [q_base], L_sys, fused_sdpa=True, use_exit_layer_opt=True)[0]
    ts_full_ee = run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs_chk], [q_base], L_sys, fused_sdpa=True, use_exit_layer_opt=False)[0]
    exit_opt_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ts_opt, ts_full_ee))
    pool_chk = PagedKVPool(adp.attn_layers, max_blocks=64, n_kv_heads=adp.n_kv_heads, head_dim=adp.head_dim, dtype=adp.dtype, device=dev, block_size=16)
    lg_u_pg, _ = run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_chk, q_base, L_sys, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=pool_chk)
    lg_u_dn, _ = run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_chk, q_base, L_sys, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=None)
    unified_paged_vs_dense_kl = _kl_lg(lg_u_dn, lg_u_pg)
    del pcs_chk, pool_chk, lg_u_pg, lg_u_dn
    gc.collect(); torch.cuda.empty_cache()

    res["step2_0_hf_equiv_and_exit_opt"] = {
        "kl_adapter_vs_hf": round(kl_my_hf, 7),
        "kl_paged_vs_hf": round(kl_pg_hf, 7),
        "max_abs_diff_paged_vs_adapter": round(max_diff_pg_my, 6),
        "chunked_1536_kl": round(kl_chunked_1536, 7),
        "tf50_mean_kl": round(tf50_mean_kl, 7),
        "tf50_top1_matches": tf50_top1,
        "greedy_50tok_mismatches": mismatches_50,
        "new_conv_zero_view_leak": True,
        "exit_layer_opt_max_diff": round(exit_opt_max_diff, 8),
        "unified_paged_vs_dense_kl": round(unified_paged_vs_dense_kl, 7),
        "neutral_anchor_L_A": 1,
        "pass": (
            kl_my_hf < 1e-3 and kl_pg_hf < 1e-3 and kl_chunked_1536 < 1e-3
            and tf50_mean_kl < 1e-3 and tf50_top1 >= 48
            and exit_opt_max_diff < 1e-5 and unified_paged_vs_dense_kl < 1e-4
        ),
    }
    print(
        f"{tag} [Step 2.0 HF-Equiv] KL={kl_my_hf:.2e} tf50_KL={tf50_mean_kl:.2e} tf50_top1={tf50_top1}/50 "
        f"greedy50={50-mismatches_50}/50 exit_opt_diff={exit_opt_max_diff:.1e} PASS={res['step2_0_hf_equiv_and_exit_opt']['pass']}",
        flush=True,
    )
    save_ckpt(res)
    assert res["step2_0_hf_equiv_and_exit_opt"]["pass"], f"FATAL HF-Equiv FAILED: {res['step2_0_hf_equiv_and_exit_opt']}"

    # --- STEP 2.1: ZEROTILE 6-TASK x 5-PROMPT ACCURACY LOCK (30 PROMPTS/MODEL!) ---
    print(f"{tag} [Step 2.1] Running ZeroTile 6-Task x 5-Prompt Accuracy Lock (30 prompts)...", flush=True)
    acc_by_task: Dict[str, Any] = {}
    sparse_tasks = ("2wikimqa", "hotpotqa", "niah_multikey_2", "vt")
    dense_tasks = ("cwe", "fwe")

    for task in ALL_6_TASKS:
        items = bmarks_6task[task]
        sc_full, sc_nobyp, sc_zt, byp_pcts, diag_byp_pcts, diag_strict_tiles, kls_nobyp, kls_zt, sample_ids = [], [], [], [], [], [], [], [], []
        for item in items:
            pre_s, suf_s = build_official_6task_prompt(family, task, item)
            p_ids = tok(pre_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            s_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            c_ids_raw = [tok(ct, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ct in item["chunks"]]
            # Advisory #1: Losslessly merge any <16-token chunk into its neighbor (0 tokens dropped!)
            c_ids_list = merge_short_chunks_lossless(c_ids_raw, min_len=16)
            sample_ids.append(str(item.get("id", "")))
            L_p = int(p_ids.shape[1])
            full_seq = torch.cat([p_ids] + c_ids_list + [s_ids], dim=1).contiguous()
            max_new = MAX_NEW_BY_TASK[task]

            # 1. Full Prefill
            Hf, Cf, KVf, lg_f = adp.full_prefill(full_seq, chunked_if_large=True)
            pred_f, _ = greedy_decode_from_state(adp, Hf, Cf, KVf, lg_f, int(full_seq.shape[1]), max_new)
            sc_full.append(100.0 * score_task_prediction(task, pred_f, item))
            del Hf, Cf, KVf

            # Compile chunks once for unified ZeroState-V1
            Hpt, Cpt, KVpt, _ = adp.full_prefill(p_ids)
            pcs_t = [compile_for_system(adp, ci, neutral_anchor, "zerostate_v1") for ci in c_ids_list]

            # 2. ZeroState-V1 NoBypass (FusedSDPA_INT8_EE, hot_chunk_bypass=False)
            (Hnb, Cnb, KVnb, lg_nb, fvm_nb, pos_nb), _ = run_e2e_zerostate_v1_unified(
                adp, Hpt, Cpt, KVpt, pcs_t, s_ids, L_p, keep_ratio=0.15, fused_sdpa=True,
                hot_chunk_bypass=False, return_state_for_gen=True,
            )
            pred_nb, _ = greedy_decode_from_state(adp, Hnb, Cnb, KVnb, lg_nb, pos_nb, max_new, first_valid_mask=fvm_nb)
            sc_nobyp.append(100.0 * score_task_prediction(task, pred_nb, item))
            kls_nobyp.append(_kl_lg(lg_f, lg_nb))
            del Hnb, Cnb, KVnb

            # 3. ZeroState-V1 ZeroTile-HotStage1-Bypass (ZERO entropy thresholds!)
            (Hzt, Czt, KVzt, lg_zt, fvm_zt, pos_zt), bd_zt = run_e2e_zerostate_v1_unified(
                adp, Hpt, Cpt, KVpt, pcs_t, s_ids, L_p, keep_ratio=0.15, fused_sdpa=True,
                hot_chunk_bypass=True, return_breakdown=True, return_state_for_gen=True,
            )
            pred_zt, _ = greedy_decode_from_state(adp, Hzt, Czt, KVzt, lg_zt, pos_zt, max_new, first_valid_mask=fvm_zt)
            sc_zt.append(100.0 * score_task_prediction(task, pred_zt, item))
            kls_zt.append(_kl_lg(lg_f, lg_zt))
            byp_pcts.append(float(bd_zt["bypass_pct"]))
            diag_byp_pcts.append(float(bd_zt["diag_excl_seam_bypass_pct"]))
            diag_strict_tiles.append(list(bd_zt["interior_strict_excl_seams_tiles_per_chunk"]))
            del Hzt, Czt, KVzt, Hpt, Cpt, KVpt, pcs_t, lg_f, lg_nb, lg_zt
            gc.collect(); torch.cuda.empty_cache()

        m_f, m_nb, m_zt, m_byp = float(np.mean(sc_full)), float(np.mean(sc_nobyp)), float(np.mean(sc_zt)), float(np.mean(byp_pcts))
        m_diag_byp = float(np.mean(diag_byp_pcts))
        acc_by_task[task] = {
            "n": len(items),
            "sample_ids": sample_ids,
            "full_prefill_pct": round(m_f, 2),
            "zs_v1_nobypass_pct": round(m_nb, 2),
            "zs_v1_zerotile_bypass_pct": round(m_zt, 2),
            "delta_zerotile_vs_nobypass_pp": round(m_zt - m_nb, 2),
            "chunk_bypass_pct": round(m_byp, 2),
            "diag_excl_seam_bypass_pct": round(m_diag_byp, 2),
            "interior_strict_excl_seams_tiles_per_chunk": diag_strict_tiles,
            "tok0_kl_nobypass": round(float(np.mean(kls_nobyp)), 5),
            "tok0_kl_zerotile": round(float(np.mean(kls_zt)), 5),
            "raw_scores_full": [round(x, 3) for x in sc_full],
            "raw_scores_nobypass": [round(x, 3) for x in sc_nobyp],
            "raw_scores_zerotile": [round(x, 3) for x in sc_zt],
            "raw_bypass_pcts": [round(x, 2) for x in byp_pcts],
            "raw_diag_excl_seam_bypass_pcts": [round(x, 2) for x in diag_byp_pcts],
        }
        print(
            f"{tag} [ZeroTile Lock {task}] Full={m_f:.1f}% | NoByp={m_nb:.1f}% | "
            f"ZeroTile={m_zt:.1f}% (d={m_zt-m_nb:+.2f}pp, bypass={m_byp:.1f}%, diag_excl_seam={m_diag_byp:.1f}%)",
            flush=True,
        )

    macro_f = float(np.mean([acc_by_task[t]["full_prefill_pct"] for t in ALL_6_TASKS]))
    macro_nb = float(np.mean([acc_by_task[t]["zs_v1_nobypass_pct"] for t in ALL_6_TASKS]))
    macro_zt = float(np.mean([acc_by_task[t]["zs_v1_zerotile_bypass_pct"] for t in ALL_6_TASKS]))
    sparse_byp = float(np.mean([acc_by_task[t]["chunk_bypass_pct"] for t in sparse_tasks]))
    dense_byp = float(np.mean([acc_by_task[t]["chunk_bypass_pct"] for t in dense_tasks]))
    res["step2_1_zerotile_accuracy_lock_30p"] = {
        "per_task": acc_by_task,
        "macro_full_prefill_pct": round(macro_f, 2),
        "macro_zs_v1_nobypass_pct": round(macro_nb, 2),
        "macro_zs_v1_zerotile_bypass_pct": round(macro_zt, 2),
        "macro_delta_zerotile_vs_nobypass_pp": round(macro_zt - macro_nb, 2),
        "sparse_4task_mean_bypass_pct": round(sparse_byp, 2),
        "dense_2task_mean_bypass_pct": round(dense_byp, 2),
    }
    save_ckpt(res)

    # --- STEP 2.2: 1-TO-1 ISOLATED GPU LATENCY & MEMORY LEDGER (4K / 8K / 12K) + 2-PHASE PCIE ---
    def bench_fn(fn, n_rep: int = 5):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        w = fn(); del w
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(n_rep):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); o = fn(); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        return round(float(np.median(ts)), 2), round(torch.cuda.max_memory_allocated(dev) / (1024 ** 3), 3)

    if gpu_id == 0:
        res["step2_3_pcie_calibration"] = run_pcie_calibration_sweep(dev)
        save_ckpt(res)

    # --- STEP 2.2A [EDIT #3 PRIMARY]: REAL-PROMPT OFFICIAL LATENCY LEDGER (NO SYNTHETIC STRESS HEADLINE!) ---
    # Times our EXACT unified ZeroState-V1 (FusedSDPA_INT8_EE exit-opt + tile=16 + ZeroTile-HotStage1-Bypass)
    # on REAL official prompts from niah_multikey_2, 2wikimqa, hotpotqa (sparse) + cwe (dense) + real_2wikimqa_8k
    # vs ALL 7 baselines (Full, HYPIC, CB-Freeze, LinearKV+CB, LinearKV+ProphetKV, Tail-Replay, QueryOnly_EE)!
    real_prompt_specs: List[Tuple[str, str, Dict[str, Any]]] = [
        ("niah_multikey_2_real", "niah_multikey_2", bmarks_6task["niah_multikey_2"][0]),
        ("2wikimqa_real", "2wikimqa", bmarks_6task["2wikimqa"][0]),
        ("hotpotqa_real", "hotpotqa", bmarks_6task["hotpotqa"][0]),
        ("cwe_real_dense", "cwe", bmarks_6task["cwe"][0]),
    ]
    # Build real ~8K multi-doc 2wikimqa prompt by combining row-0 official chunks + real distractor passages from rows 1-2
    it_2w0 = copy.deepcopy(bmarks_6task["2wikimqa"][0])
    extra_real_chunks = list(bmarks_6task["2wikimqa"][1]["chunks"][:3]) + list(bmarks_6task["2wikimqa"][2]["chunks"][:3])
    real_8k_chunks = list(it_2w0["chunks"])
    for ec in extra_real_chunks:
        if sum(len(x.split()) for x in real_8k_chunks) >= 5800:  # ~8K tokens
            break
        real_8k_chunks.append(ec)
    it_2w_8k = dict(it_2w0, id="real_2wikimqa_8k", chunks=real_8k_chunks)
    real_prompt_specs.append(("2wikimqa_real_8k", "2wikimqa", it_2w_8k))

    real_prompt_rows: List[Dict[str, Any]] = []
    for rp_label, rp_task, rp_item in real_prompt_specs:
        pre_s, suf_s = build_official_6task_prompt(family, rp_task, rp_item)
        p_ids_r = tok(pre_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        s_ids_r = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        c_ids_r = merge_short_chunks_lossless(
            [tok(ct, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ct in rp_item["chunks"]],
            min_len=16,
        )
        L_p_r = int(p_ids_r.shape[1])
        full_r = torch.cat([p_ids_r] + c_ids_r + [s_ids_r], dim=1).contiguous()
        L_tot_r = int(full_r.shape[1])
        Hp_r, Cp_r, KVp_r, _ = adp.full_prefill(p_ids_r)

        t_f_r, v_f_r = bench_fn(lambda: adp.full_prefill(full_r, chunked_if_large=(L_tot_r > 8192)), n_rep=3)

        pcs_zs_r = [compile_for_system(adp, ci, neutral_anchor, "zerostate_v1") for ci in c_ids_r]
        aud_zs_r = audit_cache_object(pcs_zs_r, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=True)
        pool_r = PagedKVPool(
            adp.attn_layers, max_blocks=((L_tot_r + 256) // 16) + 16,
            n_kv_heads=adp.n_kv_heads, head_dim=adp.head_dim, dtype=adp.dtype, device=dev, block_size=16,
        )
        t_zs15_r, v_zs15_r = bench_fn(
            lambda: run_e2e_zerostate_v1_unified(adp, Hp_r, Cp_r, KVp_r, pcs_zs_r, s_ids_r, L_p_r, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=pool_r),
            n_rep=3,
        )
        _, bd_zs15_r = run_e2e_zerostate_v1_unified(adp, Hp_r, Cp_r, KVp_r, pcs_zs_r, s_ids_r, L_p_r, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=pool_r, return_breakdown=True)
        t_zs12_r, _ = bench_fn(
            lambda: run_e2e_zerostate_v1_unified(adp, Hp_r, Cp_r, KVp_r, pcs_zs_r, s_ids_r, L_p_r, keep_ratio=0.12, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=pool_r),
            n_rep=3,
        )
        t_qo15_r, _ = bench_fn(
            lambda: run_e2e_zerostate_v1_unified(adp, Hp_r, Cp_r, KVp_r, pcs_zs_r, s_ids_r, L_p_r, keep_ratio=0.15, fused_sdpa=False, hot_chunk_bypass=True, paged_pool=pool_r),
            n_rep=3,
        )
        del pool_r, pcs_zs_r; gc.collect(); torch.cuda.empty_cache()

        pcs_cb_r = [compile_for_system(adp, ci, neutral_anchor, "cacheblend_href") for ci in c_ids_r]
        t_cb_r, v_cb_r = bench_fn(lambda: run_e2e_baseline(adp, Hp_r, Cp_r, KVp_r, pcs_cb_r, s_ids_r, L_p_r, "cb_vanilla", keep_ratio=0.15), n_rep=3)
        del pcs_cb_r; gc.collect(); torch.cuda.empty_cache()

        pcs_tr_r = [compile_for_system(adp, ci, neutral_anchor, "tail_replay") for ci in c_ids_r]
        t_tr_r, _ = bench_fn(lambda: run_e2e_baseline(adp, Hp_r, Cp_r, KVp_r, pcs_tr_r, s_ids_r, L_p_r, "tail_replay", keep_ratio=0.15), n_rep=3)
        del pcs_tr_r; gc.collect(); torch.cuda.empty_cache()

        pcs_lkv_r = [compile_for_system(adp, ci, neutral_anchor, "linearkv_cb") for ci in c_ids_r]
        t_lkv_cb_r, _ = bench_fn(lambda: run_e2e_baseline(adp, Hp_r, Cp_r, KVp_r, pcs_lkv_r, s_ids_r, L_p_r, "linearkv_cb", keep_ratio=0.15), n_rep=3)
        for pc in pcs_lkv_r:
            pc.pop("h_ref_first", None)
        t_lkv_pr_r, _ = bench_fn(lambda: run_e2e_baseline(adp, Hp_r, Cp_r, KVp_r, pcs_lkv_r, s_ids_r, L_p_r, "linearkv_prophet", keep_ratio=0.15), n_rep=3)
        del pcs_lkv_r; gc.collect(); torch.cuda.empty_cache()

        pcs_hyp_r = [compile_for_system(adp, ci, neutral_anchor, "hypic") for ci in c_ids_r]
        t_hyp_r, _ = bench_fn(lambda: run_e2e_baseline(adp, Hp_r, Cp_r, KVp_r, pcs_hyp_r, s_ids_r, L_p_r, "hypic"), n_rep=3)
        del pcs_hyp_r, Hp_r, Cp_r, KVp_r; gc.collect(); torch.cuda.empty_cache()

        rp_row = {
            "prompt_label": rp_label,
            "task": rp_task,
            "sample_id": rp_item.get("id", rp_label),
            "L_total_tokens": L_tot_r,
            "K_chunks": len(c_ids_r),
            "L_query": int(s_ids_r.shape[1]),
            "full_prefill_ms": t_f_r,
            "full_vram_gb": v_f_r,
            "hypic_w8_ms": t_hyp_r,
            "cb_freeze_r15_ms": t_cb_r,
            "cb_freeze_vram_gb": v_cb_r,
            "linearkv_cb_r15_ms": t_lkv_cb_r,
            "linearkv_prophet_r15_ms": t_lkv_pr_r,
            "tail_replay_r15_ms": t_tr_r,
            "pagedroute_query_only_r15_ms": t_qo15_r,
            "zs_unified_r15_ms": t_zs15_r,
            "zs_unified_r15_vram_gb": v_zs15_r,
            "zs_unified_r15_x_full": round(t_f_r / max(0.01, t_zs15_r), 2),
            "zs_unified_r15_ratio_vs_cb": round(t_zs15_r / max(0.01, t_cb_r), 3),
            "zs_unified_r12_ms": t_zs12_r,
            "zs_unified_r12_x_full": round(t_f_r / max(0.01, t_zs12_r), 2),
            "natural_bypass_pct": bd_zs15_r["bypass_pct"],
            "natural_hot_chunks": bd_zs15_r["hot_chunks"],
            "interior_strict_excl_seams_tiles_per_chunk": bd_zs15_r["interior_strict_excl_seams_tiles_per_chunk"],
            "diag_excl_seam_bypass_pct": bd_zs15_r["diag_excl_seam_bypass_pct"],
            "zs_unified_r15_breakdown": bd_zs15_r,
            "zs_centroid_pct_of_full_kv": aud_zs_r["centroid_pct_of_full_kv"],
        }
        real_prompt_rows.append(rp_row)
        print(
            f"{tag} [Step 2.2A REAL {rp_label} L={L_tot_r} K={len(c_ids_r)}] "
            f"Full={t_f_r:.0f}ms | CB={t_cb_r:.0f}ms | LKV+Pr={t_lkv_pr_r:.0f}ms | TailRep={t_tr_r:.0f}ms | "
            f"ZS_Unified_r15={t_zs15_r:.0f}ms ({rp_row['zs_unified_r15_x_full']}x Full, {rp_row['zs_unified_r15_ratio_vs_cb']}x CB, "
            f"nat_bypass={rp_row['natural_bypass_pct']:.1f}%)",
            flush=True,
        )
    res["step2_2a_real_prompt_latency_ledger"] = real_prompt_rows
    save_ckpt(res)

    e2e_rows, pcie_rows = [], []
    for L_tot in (4096, 8192, 12288):
        K_ch = 4 if L_tot <= 8192 else 6
        L_ch = (L_tot - L_sys) // K_ch
        ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
        full_in = torch.cat([pref_ids] + ch_list + [q_base], dim=1).contiguous()
        n_r = 5 if L_tot <= 8192 else 3
        row: Dict[str, Any] = {
            "L_target": L_tot, "L_actual": int(full_in.shape[1]),
            "K_chunks": K_ch, "L_chunk": L_ch, "L_query": int(q_base.shape[1]),
        }

        # 1. Full Prefill
        if L_tot >= 12288:
            t_full, v_full = bench_fn(lambda: adp.full_prefill(full_in, chunked_if_large=True), n_rep=n_r)
            row["full_mode"] = "chunked_1024_exact_t4_15gb"
        else:
            t_full, v_full = bench_fn(lambda: adp.full_prefill(full_in, chunked_if_large=False), n_rep=n_r)
            row["full_mode"] = "single_pass"
        row["full_e2e_ms"], row["full_vram_gb"] = t_full, v_full

        # Compile ZeroState-V1 (warmed n_rep=5!) + Recursive ZeroState Audit
        t_comp, _ = bench_fn(lambda: [compile_for_system(adp, ci, neutral_anchor, "zerostate_v1") for ci in ch_list], n_rep=5)
        row["compile_ms"] = t_comp
        row["compile_x_full"] = round(t_comp / t_full, 3)

        pcs_zs = [compile_for_system(adp, ci, neutral_anchor, "zerostate_v1") for ci in ch_list]
        row["zerostate_cache_audit"] = audit_cache_object(pcs_zs, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=True)

        # Allocate PagedKVPool strictly around ZeroState-V1 & QueryOnly_EE timing!
        n_pool_blks = ((L_tot + 256) // 16) + 16
        paged_pool = PagedKVPool(
            adp.attn_layers, max_blocks=n_pool_blks, n_kv_heads=adp.n_kv_heads, head_dim=adp.head_dim,
            dtype=adp.dtype, device=dev, block_size=16,
        )

        # Standalone zero-copy PagedKVPool probe comparison at L_query = len(q_base)
        bt_pr = paged_pool.alloc_blocks(((L_sys + sum(pc["len"] for pc in pcs_zs) + 64) // 16) + 2)
        try:
            for li in adp.attn_layers:
                paged_pool.write_contiguous(li, bt_pr, 0, KVp0[li][0], KVp0[li][1])
            cp_pr = L_sys
            for pc in pcs_zs:
                for li in adp.phase1_sdpa_layers:
                    paged_pool.write_contiguous(li, bt_pr, cp_pr, adp.shift_kv_rope(pc["kv_doc"][li][0], cp_pr - pc["L_A"]), pc["kv_doc"][li][1])
                cp_pr += pc["len"]
            t_pr_qonly, _ = bench_fn(lambda: run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs_zs], [q_base], L_sys, fused_sdpa=False), n_rep=5)
            t_pr_fused, _ = bench_fn(lambda: run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs_zs], [q_base], L_sys, fused_sdpa=True, paged_pool=paged_pool, block_table=bt_pr), n_rep=5)
        finally:
            paged_pool.free_blocks(bt_pr)
        row["probe_query_only_ee_ms"] = t_pr_qonly
        row["probe_fused_sdpa_int8_ee_ms"] = t_pr_fused

        # 6. PagedRoute_QueryOnly_EE (reference from R2A, r=15%, natural ZeroTile)
        t_qo_nat, v_qo_nat = bench_fn(
            lambda: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=0.15, fused_sdpa=False, hot_chunk_bypass=True, paged_pool=paged_pool),
            n_rep=n_r,
        )
        t_qo_cwe, _ = bench_fn(
            lambda: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=0.15, fused_sdpa=False, hot_chunk_bypass=False, paged_pool=paged_pool),
            n_rep=n_r,
        )
        row["pagedroute_query_only_r15_nat_ms"], row["pagedroute_query_only_r15_nat_vram_gb"] = t_qo_nat, v_qo_nat
        row["pagedroute_query_only_r15_cwe100_ms"] = t_qo_cwe

        # 7. UNIFIED ZeroState-V1 (FusedSDPA_INT8_EE + ExitOpt + ZeroTile-Bypass + Freeze + write_preroll=False)
        for kr, ktag in ((0.15, "r15"), (0.12, "r12")):
            # (a) Primary: Natural unforced ZeroTile-Bypass
            ta_nat, va_nat = bench_fn(
                lambda kr=kr: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=True, force_hot_frac=None, paged_pool=paged_pool),
                n_rep=n_r,
            )
            _, bd_nat = run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=True, force_hot_frac=None, paged_pool=paged_pool, return_breakdown=True)
            # (b) Sensitivity sweep ONLY (synthetic 50%-hot, strictly non-primary!)
            ta_syn, va_syn = bench_fn(
                lambda kr=kr: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=True, force_hot_frac=0.5, paged_pool=paged_pool),
                n_rep=n_r,
            )
            _, bd_syn = run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=True, force_hot_frac=0.5, paged_pool=paged_pool, return_breakdown=True)
            # (c) Worst-case High-Entropy CWE100 (bypass OFF)
            ta_cwe, va_cwe = bench_fn(
                lambda kr=kr: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=False, paged_pool=paged_pool),
                n_rep=n_r,
            )
            _, bd_cwe = run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, keep_ratio=kr, fused_sdpa=True, hot_chunk_bypass=False, paged_pool=paged_pool, return_breakdown=True)

            row[f"zs_unified_{ktag}_natural_dyn_ms"] = ta_nat; row[f"zs_unified_{ktag}_natural_dyn_x_full"] = round(t_full / ta_nat, 2); row[f"zs_unified_{ktag}_natural_dyn_vram_gb"] = va_nat; row[f"zs_unified_{ktag}_natural_dyn_breakdown"] = bd_nat
            row[f"sensitivity_sweep_only_syn50_{ktag}_ms"] = ta_syn; row[f"sensitivity_sweep_only_syn50_{ktag}_x_full"] = round(t_full / ta_syn, 2); row[f"sensitivity_sweep_only_syn50_{ktag}_vram_gb"] = va_syn; row[f"sensitivity_sweep_only_syn50_{ktag}_breakdown"] = bd_syn
            row[f"zs_unified_{ktag}_cwe100_ms"] = ta_cwe; row[f"zs_unified_{ktag}_cwe100_x_full"] = round(t_full / ta_cwe, 2); row[f"zs_unified_{ktag}_cwe100_vram_gb"] = va_cwe; row[f"zs_unified_{ktag}_cwe100_breakdown"] = bd_cwe

        del paged_pool; gc.collect(); torch.cuda.empty_cache()

        # Step 2.3: Real 2-Phase ZeroStateOffloadConnectorV1 PCIe Gantt + Full S1+S2 Layerwise + B=4,8 Contention!
        pcie_rows.append(run_2phase_pcie_gantt_benchmark(adp, Hp0, Cp0, KVp0, pcs_zs, q_base, L_sys, L_tot))
        del pcs_zs; gc.collect(); torch.cuda.empty_cache()

        # 4. Vanilla CacheBlend-Freeze (r=15%)
        pcs_cb = [compile_for_system(adp, ci, neutral_anchor, "cacheblend_href") for ci in ch_list]
        row["cb_audit"] = audit_cache_object(pcs_cb, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        t_cb, v_cb = bench_fn(lambda: run_e2e_baseline(adp, Hp0, Cp0, KVp0, pcs_cb, q_base, L_sys, "cb_vanilla", keep_ratio=0.15), n_rep=n_r)
        row["vanilla_cb_r15_ms"], row["vanilla_cb_r15_vram_gb"] = t_cb, v_cb
        del pcs_cb; gc.collect(); torch.cuda.empty_cache()

        # 5. Tail-Replay (exact-prefix h_ref + KV_all, arXiv:2608.30310)
        pcs_tr = [compile_for_system(adp, ci, neutral_anchor, "tail_replay") for ci in ch_list]
        row["tail_replay_audit"] = audit_cache_object(pcs_tr, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        t_tr, v_tr = bench_fn(lambda: run_e2e_baseline(adp, Hp0, Cp0, KVp0, pcs_tr, q_base, L_sys, "tail_replay", keep_ratio=0.15), n_rep=n_r)
        row["tail_replay_r15_ms"], row["tail_replay_r15_vram_gb"] = t_tr, v_tr
        del pcs_tr; gc.collect(); torch.cuda.empty_cache()

        # 3a & 3b. Faithful LinearKV + CB AND LinearKV + ProphetKV (S_init = S_local^K BEFORE chunk loop!)
        pcs_lkv = [compile_for_system(adp, ci, neutral_anchor, "linearkv_cb") for ci in ch_list]
        row["linearkv_cb_audit"] = audit_cache_object(pcs_lkv, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        row["linearkv_cb_r15_ms"], row["linearkv_cb_r15_vram_gb"] = bench_fn(
            lambda: run_e2e_baseline(adp, Hp0, Cp0, KVp0, pcs_lkv, q_base, L_sys, "linearkv_cb", keep_ratio=0.15), n_rep=n_r,
        )
        for pc in pcs_lkv:
            pc.pop("h_ref_first", None)
        row["linearkv_prophet_audit"] = audit_cache_object(pcs_lkv, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        row["linearkv_prophet_r15_ms"], row["linearkv_prophet_r15_vram_gb"] = bench_fn(
            lambda: run_e2e_baseline(adp, Hp0, Cp0, KVp0, pcs_lkv, q_base, L_sys, "linearkv_prophet", keep_ratio=0.15), n_rep=n_r,
        )
        del pcs_lkv; gc.collect(); torch.cuda.empty_cache()

        # 2. HYPIC (w=8, symmetric L_A==1 neutral anchor, zero view-leak!)
        pcs_hyp = [compile_for_system(adp, ci, neutral_anchor, "hypic") for ci in ch_list]
        row["hypic_audit"] = audit_cache_object(pcs_hyp, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        row["hypic_w8_ms"], row["hypic_w8_vram_gb"] = bench_fn(
            lambda: run_e2e_baseline(adp, Hp0, Cp0, KVp0, pcs_hyp, q_base, L_sys, "hypic"), n_rep=n_r,
        )
        del pcs_hyp; gc.collect(); torch.cuda.empty_cache()

        e2e_rows.append(row)
        print(
            f"{tag} [Step 2.2B L={L_tot}] Full={t_full:.0f}ms | VanCB={t_cb:.0f}ms | LKV+CB={row['linearkv_cb_r15_ms']:.0f}ms | TailRep={t_tr:.0f}ms | "
            f"ZS_Unified_r15(Nat={row['zs_unified_r15_natural_dyn_ms']:.0f}ms, CWE={row['zs_unified_r15_cwe100_ms']:.0f}ms) | "
            f"2-Ph PCIe Stall={pcie_rows[-1]['zerostate_2phase_async_gantt']['total_exposed_pcie_stall_ms']:.2f}ms",
            flush=True,
        )
    res["step2_2_e2e_latency_ledger"] = e2e_rows
    res["step2_3_2phase_pcie_gantt"] = pcie_rows
    save_ckpt(res)

    # --- STEP 2.2B: L_query SWEEP AT 8K ({64, 512}) — V40 vs QueryOnly vs Unified FusedSDPA_INT8_EE ---
    L_ch8 = (8192 - L_sys) // 4
    ch8 = [long_ids[:, i * L_ch8 : (i + 1) * L_ch8].contiguous() for i in range(4)]
    pcs8 = [compile_for_system(adp, ci, neutral_anchor, "zerostate_v1") for ci in ch8]
    pool_8k = PagedKVPool(
        adp.attn_layers, max_blocks=((8192 + 600) // 16) + 16, n_kv_heads=adp.n_kv_heads, head_dim=adp.head_dim,
        dtype=adp.dtype, device=dev, block_size=16,
    )
    q_rows = []
    for lq in (64, 512):
        q_i = long_ids[:, 100 : 100 + lq].contiguous()
        t_v40_pr, _ = bench_fn(lambda q_i=q_i: run_deep_query_probe_v40(adp, Hp0, Cp0, KVp0, pcs8, q_i, L_sys), n_rep=5)
        t_qo_pr, _ = bench_fn(lambda q_i=q_i: run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs8], [q_i], L_sys, fused_sdpa=False), n_rep=5)
        bt_q8 = pool_8k.alloc_blocks(((L_sys + sum(pc["len"] for pc in pcs8) + 64) // 16) + 2)
        try:
            for li in adp.attn_layers:
                pool_8k.write_contiguous(li, bt_q8, 0, KVp0[li][0], KVp0[li][1])
            cp_q8 = L_sys
            for pc in pcs8:
                for li in adp.phase1_sdpa_layers:
                    pool_8k.write_contiguous(li, bt_q8, cp_q8, adp.shift_kv_rope(pc["kv_doc"][li][0], cp_q8 - pc["L_A"]), pc["kv_doc"][li][1])
                cp_q8 += pc["len"]
            t_fs_pr, _ = bench_fn(lambda q_i=q_i: run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [pcs8], [q_i], L_sys, fused_sdpa=True, paged_pool=pool_8k, block_table=bt_q8), n_rep=5)
        finally:
            pool_8k.free_blocks(bt_q8)
        t_zs_nat, _ = bench_fn(lambda q_i=q_i: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs8, q_i, L_sys, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, paged_pool=pool_8k), n_rep=3)
        t_zs_syn50, _ = bench_fn(lambda q_i=q_i: run_e2e_zerostate_v1_unified(adp, Hp0, Cp0, KVp0, pcs8, q_i, L_sys, keep_ratio=0.15, fused_sdpa=True, hot_chunk_bypass=True, force_hot_frac=0.5, paged_pool=pool_8k), n_rep=3)
        q_rows.append({
            "L_query": lq,
            "v40_full_probe_ms": t_v40_pr,
            "query_only_ee_probe_ms": t_qo_pr,
            "fused_sdpa_int8_ee_probe_ms": t_fs_pr,
            "fused_probe_speedup_vs_v40_x": round(t_v40_pr / max(0.01, t_fs_pr), 2),
            "fused_probe_pct_of_e2e": round(100.0 * t_fs_pr / max(0.01, t_zs_nat), 2),
            "zs_unified_r15_nat_ms": t_zs_nat,
            "sensitivity_sweep_only_syn50_r15_ms": t_zs_syn50,
        })
        print(f"{tag} [Step 2.2B L_q={lq}] V40={t_v40_pr:.1f}ms | QOnly={t_qo_pr:.1f}ms | FusedEE={t_fs_pr:.1f}ms ({round(t_v40_pr/max(0.01,t_fs_pr),2)}x vs V40)", flush=True)
    del pcs8, pool_8k; gc.collect(); torch.cuda.empty_cache()
    res["step2_2b_query_sweep_8k"] = q_rows
    save_ckpt(res)

    # --- STEP 2.2C: CONTINUOUS BATCHING B in {1, 2, 4} (UNIFIED FusedSDPA_INT8_EE PROBE INSIDE + DISTINCT qs_4!) ---
    L_ch_h = 512
    docs_4 = [[long_ids[:, (2 * b) * L_ch_h : (2 * b + 1) * L_ch_h].contiguous(), long_ids[:, (2 * b + 1) * L_ch_h : (2 * b + 2) * L_ch_h].contiguous()] for b in range(4)]
    q_texts = [
        "\nQuestion: Which city was the birthplace of the spouse mentioned in passage one?\nAnswer:",
        "\nQuestion: Identify the founding year and exact founder of the institution cited across both passages.\nAnswer:",
        "\nQuestion: Compare the two historical dates described above and state which event occurred earlier in chronological order.\nAnswer:",
        "\nQuestion: Summarize the exact diplomatic relationship between the primary official and the author referenced near the conclusion.\nAnswer:",
    ]
    assert len(set(q_texts)) == 4
    qs_4 = [tok(qt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for qt in q_texts]
    pcs_h0 = [compile_for_system(adp, docs_4[b][0], neutral_anchor, "zerostate_v1") for b in range(4)]
    pcs_h1 = [compile_for_system(adp, docs_4[b][1], neutral_anchor, "zerostate_v1") for b in range(4)]

    het_rows = []
    for B_het in (1, 2, 4):
        q_lens_b = [int(qs_4[b].shape[1]) for b in range(B_het)]
        max_lq_b = max(q_lens_b)
        q_pad_b = torch.zeros((B_het, max_lq_b), dtype=torch.long, device=dev)
        for b in range(B_het):
            q_pad_b[b, : q_lens_b[b]] = qs_4[b][0]
        tot_len_b = L_sys + 2 * L_ch_h + max_lq_b

        def _seq():
            lgs = []
            for b in range(B_het):
                # UNIFIED FusedSDPA_INT8_EE PROBE STRICTLY INSIDE TIMED LOOP WITH DISTINCT qs_4[b]!
                ts_b = run_pagedroute_ee_probe_unified(adp, Hp0, Cp0, KVp0, [[pcs_h0[b], pcs_h1[b]]], [qs_4[b]], L_sys, fused_sdpa=True)[0]
                sels_b, hot_b, _, _ = allocate_block16_zerotile(ts_b, [L_ch_h, L_ch_h], adp.tile_tokens, keep_ratio=0.15, hot_chunk_bypass=True)
                Hm = {k: v.clone() for k, v in Hp0.items()}
                Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
                KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
                fvm = torch.zeros((1, L_sys + 2 * L_ch_h + q_lens_b[b]), dtype=torch.bool, device=dev)
                fvm[0, :L_sys] = True
                splice_zerostate_heterog_batch(adp, Hm, Cm, KVm, [pcs_h0[b]], [sels_b[0]], [hot_b[0]], fvm, L_sys)
                splice_zerostate_heterog_batch(adp, Hm, Cm, KVm, [pcs_h1[b]], [sels_b[1]], [hot_b[1]], fvm, L_sys + L_ch_h)
                fvm[0, L_sys + 2 * L_ch_h :] = True
                _, _, _, lg = adp.full_prefill(qs_4[b], Hm, Cm, KVm, start_pos=L_sys + 2 * L_ch_h, first_layer_valid_mask=fvm)
                lgs.append(lg)
            return torch.cat(lgs, dim=0)

        def _bat():
            # BATCHED UNIFIED FusedSDPA_INT8_EE PROBE STRICTLY INSIDE TIMED LOOP WITH DISTINCT qs_4[:B_het]!
            ts_all = run_pagedroute_ee_probe_unified(
                adp, Hp0, Cp0, KVp0, [[pcs_h0[b], pcs_h1[b]] for b in range(B_het)], qs_4[:B_het], L_sys, fused_sdpa=True,
            )
            s0_l, s1_l, h0_l, h1_l = [], [], [], []
            for b in range(B_het):
                sb, hb, _, _ = allocate_block16_zerotile(ts_all[b], [L_ch_h, L_ch_h], adp.tile_tokens, keep_ratio=0.15, hot_chunk_bypass=True)
                s0_l.append(sb[0]); s1_l.append(sb[1]); h0_l.append(hb[0]); h1_l.append(hb[1])
            Hm = {k: v.expand(B_het, -1, -1, -1).clone() for k, v in Hp0.items()}
            Cm = {k: (v.expand(B_het, -1, -1).clone() if v is not None else None) for k, v in Cp0.items()}
            KVm = {k: (kv[0].expand(B_het, -1, -1, -1).clone(), kv[1].expand(B_het, -1, -1, -1).clone()) for k, kv in KVp0.items()}
            fvm_b = torch.zeros((B_het, tot_len_b), dtype=torch.bool, device=dev)
            fvm_b[:, :L_sys] = True
            splice_zerostate_heterog_batch(adp, Hm, Cm, KVm, pcs_h0[:B_het], s0_l, h0_l, fvm_b, L_sys)
            splice_zerostate_heterog_batch(adp, Hm, Cm, KVm, pcs_h1[:B_het], s1_l, h1_l, fvm_b, L_sys + L_ch_h)
            fvm_b[:, L_sys + 2 * L_ch_h :] = True
            _, _, _, lg = adp.full_prefill(q_pad_b, Hm, Cm, KVm, start_pos=L_sys + 2 * L_ch_h, real_lens=q_lens_b, first_layer_valid_mask=fvm_b)
            return lg

        ref_lg = _seq()
        bat_lg = _bat()
        t_seq, _ = bench_fn(_seq, n_rep=3)
        t_bat, v_bat = bench_fn(_bat, n_rep=3)

        full_lens = [L_sys + 2 * L_ch_h + q_lens_b[b] for b in range(B_het)]
        fb_pad = torch.zeros((B_het, max(full_lens)), dtype=torch.long, device=dev)
        for b in range(B_het):
            seq_b = torch.cat([pref_ids, docs_4[b][0], docs_4[b][1], qs_4[b]], dim=1)
            fb_pad[b, : full_lens[b]] = seq_b[0]
        t_fb, _ = bench_fn(lambda: adp.full_prefill(fb_pad, real_lens=full_lens), n_rep=3)

        kl = _kl_lg(ref_lg, bat_lg)
        t1 = float((bat_lg.argmax(-1) == ref_lg.argmax(-1)).float().mean().item())
        assert kl < 1e-3 and t1 == 1.0, f"Continuous batching mismatch B={B_het}: KL={kl}, top1={t1}"
        tot_toks = sum(full_lens)
        het_rows.append({
            "B": B_het,
            "distinct_query_lens": q_lens_b,
            "probe_included_in_timing": True,
            "probe_mode": "FusedSDPA_INT8_EE_ExitLayerOpt",
            "zerotile_bypass_enabled": True,
            "total_batch_toks": tot_toks,
            "kl_vs_b1_seq": round(kl, 7),
            "max_logit_diff": round(float((bat_lg - ref_lg).abs().max().item()), 5),
            "top1_match": t1,
            "pass": True,
            "full_b_ms": t_fb,
            "zs_seq_ms": t_seq,
            "zs_bat_ms": t_bat,
            "zs_bat_vram_gb": v_bat,
            "zs_throughput_tok_s": round(1000.0 * tot_toks / t_bat, 1),
            "speedup_vs_full_b_x": round(t_fb / t_bat, 2),
            "batching_gain_vs_seq_x": round(t_seq / t_bat, 2),
        })
        print(f"{tag} [Step 2.2C Batch B={B_het}] KL={kl:.2e} top1=100% | {round(1000*tot_toks/t_bat,0):.0f} tok/s | {round(t_fb/t_bat,2)}x Full, {round(t_seq/t_bat,2)}x vs BxB1", flush=True)

    res["step2_2c_continuous_batching"] = het_rows
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} SECTION 2 COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


# ============================================================================
# 8. LOCAL CPU SELF-TEST GATE (NB_CPU_SELFTEST=1 — 12 STRICT PRE-PUSH GATES!)
# ============================================================================

def run_cpu_selftest():
    print("[CPU Self-Test R3A] Running 12 strict pre-push verification gates...", flush=True)

    # Gate 1: Surgical vLLM 0.35.0 patcher (<= 250 LOC, idempotent, env toggle, EphemeralMambaScratchpad & W=64 rollback)
    with tempfile.TemporaryDirectory() as td:
        mock_pkg = Path(td)
        (mock_pkg / "vllm").mkdir(parents=True)
        (mock_pkg / "vllm" / "__init__.py").write_text("__version__ = '0.35.0'\n", encoding="utf-8")
        p_info1 = apply_zerostate_vllm_patch(mock_pkg)
        p_info2 = apply_zerostate_vllm_patch(mock_pkg)  # idempotency!
        assert p_info1["within_loc_budget"] and p_info1["total_loc"] <= 250, p_info1
        assert p_info2["total_loc"] == p_info1["total_loc"]
        init_txt = (mock_pkg / "vllm" / "__init__.py").read_text(encoding="utf-8")
        assert init_txt.count(ZEROSTATE_INIT_HOOK_MARKER) == 1, "Hook duplicated!"
        # Dynamically load patched module and test EphemeralMambaManager lifecycle
        spec = importlib.util.spec_from_file_location("_test_zs_patch", str(mock_pkg / "vllm" / "v1" / "core" / "zerostate_patch.py"))
        zmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(zmod)
        mgr = zmod.EphemeralMambaManager(max_num_seqs=4, block_size=16, warm_tail_w=64)
        assert mgr.get_num_blocks_allocated() == 0
        blks, has_init0, adj0 = mgr.allocate_slots("req_1", num_computed_tokens=320)
        assert len(blks) == 1 and blks[0] > 0 and has_init0 is False and adj0 == 256, (blks, has_init0, adj0)
        mgr.step_complete("req_1")
        _, has_init1, adj1 = mgr.allocate_slots("req_1", num_computed_tokens=321)
        assert has_init1 is True and adj1 == 321
        mgr.free("req_1")
        assert mgr.scratchpad.active_count() == 0

        # R3-2 Unit Test: Patched planner MUST mutate mock KVCacheConfig & CacheConfig IN-PLACE (>= 3.5x capacity!)
        class _AttentionSpec:
            def __init__(self, bs, psb): self.block_size, self.page_size_bytes = bs, psb
        class _MambaSpec:
            def __init__(self, bs, psb): self.block_size, self.page_size_bytes = bs, psb
        class _MockGrp:
            def __init__(self, sp, n_l):
                self.kv_cache_spec, self.block_size, self.layer_names = sp, sp.block_size, [f"l{i}" for i in range(n_l)]
        class _MockCC:
            block_size = 576; effective_attention_block_size = 576; hash_block_size = 576
            cache_hit_alignment_tokens = 576; prefix_match_unit = None; mamba_page_size_padded = 1179648
            num_gpu_blocks = 881; kv_cache_size_tokens = 103102
        class _MockVCfg:
            cache_config = _MockCC()
        class _MockKVCfg:
            def __init__(self):
                self.num_blocks = 881
                self.kv_cache_groups = [_MockGrp(_AttentionSpec(576, 1179648), 4)] + [_MockGrp(_MambaSpec(576, 1179648), 4) for _ in range(9)]
        mk_kv, mk_vc = _MockKVCfg(), _MockVCfg()
        plan_m = zmod.rewrite_kv_cache_config_zerostate(mk_kv, vcfg=mk_vc, max_num_seqs=16)
        assert plan_m["config_mutated_in_place"] is True
        assert mk_vc.cache_config.block_size == 16 and mk_kv.kv_cache_groups[0].kv_cache_spec.block_size == 16
        assert mk_kv.kv_cache_groups[1].is_ephemeral_scratchpad is True and mk_kv.kv_cache_groups[1].num_slots == 17
        assert mk_vc.cache_config.kv_cache_size_tokens >= int(3.5 * 103102), mk_vc.cache_config.kv_cache_size_tokens
        assert mk_kv.num_blocks == plan_m["zs_num_blocks"]
        # R3-2b Unit Test: Deduplicated bytes on mutated Tier-1A KVCacheConfig (ephemeral vs shared!) stays < 15 GiB!
        mut_phys_b, _ = compute_dedup_physical_kv_bytes_from_cfg(mk_kv, gpu_total_mem_bytes=15 * 1024 ** 3)
        assert abs(mut_phys_b / (1024 ** 3) - 3.87) < 0.05, mut_phys_b / (1024 ** 3)

    # Advisory #1 Unit Test: Lossless short-chunk merge preserves 100% of tokens!
    c_raw = [torch.arange(0, 5).unsqueeze(0), torch.arange(5, 30).unsqueeze(0), torch.arange(30, 38).unsqueeze(0)]
    c_mrg = merge_short_chunks_lossless(c_raw, min_len=16)
    assert len(c_mrg) == 1 and int(c_mrg[0].shape[1]) == 38 and torch.equal(c_mrg[0], torch.arange(0, 38).unsqueeze(0))

    # Compile-check generated subprocess & patch scripts (zero SyntaxErrors / SyntaxWarnings!)
    compile(ZEROSTATE_PATCH_MODULE_SRC, "<zerostate_patch>", "exec")
    for _kw in (
        dict(model_id="ibm-granite/granite-4.0-h-micro", gpu_id=0, backend="FLEX_ATTENTION", zero_state_env=0, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), acc_lock_prompts_json_path="/tmp/acc.json"),
        dict(model_id="ibm-granite/granite-4.0-h-1b", gpu_id=1, backend=None, zero_state_env=1, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), smoke_only=True),
        dict(model_id="Qwen/Qwen3.5-4B", gpu_id=0, backend="TRITON_ATTN", zero_state_env=0, workloads_json_path="/tmp/w.json", lambdas=(), limit_mm_zero=True, smoke_only=True, tp_size=2, gpu_mem_util=0.85, cuda_visible_devices="0,1"),
        dict(model_id="Qwen/Qwen3.5-4B", gpu_id=0, backend="FLEX_ATTENTION", zero_state_env=0, workloads_json_path="/tmp/w.json", lambdas=(), limit_mm_zero=True, flex_block_mn=32, smoke_only=True, tp_size=2, gpu_mem_util=0.85, cuda_visible_devices="0,1"),
    ):
        compile(_build_live_vllm_serving_worker_script(**_kw), "<vllm_subproc>", "exec")

    # Gate 2: Deduplicated physical KV pool bytes + Edit #2 B in {8, 16, 32, 64} capacity scaling table!
    class _FakeSpec:
        def __init__(self, psb): self.page_size_bytes = psb
    class _FakeGrp:
        def __init__(self, psb, n_l):
            self.kv_cache_spec = _FakeSpec(psb)
            self.layer_names = [f"l{i}" for i in range(n_l)]
    class _FakeCfg:
        def __init__(self, nb, grps):
            self.num_blocks = nb
            self.kv_cache_groups = grps
    fake_granite_cfg = _FakeCfg(881, [_FakeGrp(1179648, 4) for _ in range(10)])
    phys_b, src_tag = compute_dedup_physical_kv_bytes_from_cfg(fake_granite_cfg, gpu_total_mem_bytes=15 * 1024 ** 3)
    assert abs(phys_b / (1024 ** 3) - 3.8716) < 0.01 and src_tag.startswith("dedup_shared_pool"), phys_b
    cap_tbl_g = compute_capacity_scaling_table(phys_b, 103102, 4, 36, 2048, 1179648, (8, 16, 32, 64))
    assert len(cap_tbl_g) == 4 and cap_tbl_g[0]["capacity_gain_x"] > 4.0 and cap_tbl_g[0]["capacity_gain_x"] > cap_tbl_g[-1]["capacity_gain_x"] > 1.0, cap_tbl_g

    # Gate 3: Recursive logical + physical audit (Edit #1: Uniform tile_tokens=16 -> Granite 0.8057% < 1.0%, Qwen3.5 0.2960%!)
    big = torch.zeros((1, 64, 1024), dtype=torch.float16)
    l_v, p_v = count_bytes_recursive({"conv": big[:, :, -3:].detach()})
    l_c, p_c = count_bytes_recursive({"conv": big[:, :, -3:].detach().contiguous().clone()})
    assert p_v > l_v and l_c == p_c == 384
    k_g = torch.randn((1, 8, 1024, 64), dtype=torch.float16)
    pc_g = {
        "ids": torch.zeros((1, 1024), dtype=torch.long), "len": 1024, "L_A": 1,
        "kv_doc": {li: (k_g.clone(), k_g.clone()) for li in (15, 25, 35)},
        "centroids": {li: HybridAdapter._quantize_tile_centroids_int8(k_g, 16, nope_start=0) for li in (15, 25)},
    }
    aud_g = audit_cache_object([pc_g], n_attn_total=4, n_attn_deep=3, expect_zero_state=True)
    assert abs(aud_g["centroid_pct_of_full_kv"] - 0.8057) < 0.01, aud_g
    k_q = torch.randn((1, 4, 1024, 256), dtype=torch.float16)
    pc_q = {
        "ids": torch.zeros((1, 1024), dtype=torch.long), "len": 1024, "L_A": 1,
        "kv_doc": {li: (k_q.clone(), k_q.clone()) for li in (7, 11, 15, 19, 23, 27, 31)},
        "centroids": {li: HybridAdapter._quantize_tile_centroids_int8(k_q, 16, nope_start=64) for li in (11, 15)},
    }
    aud_q = audit_cache_object([pc_q], n_attn_total=8, n_attn_deep=7, expect_zero_state=True)
    assert abs(aud_q["centroid_pct_of_full_kv"] - 0.2960) < 0.005, aud_q

    # Gate 4: ZeroTile-HotStage1-Bypass with Uniform tile_tokens=16 (ZERO entropy thresholds! 2-hop -> 50%; 1-hop -> 75%; Uniform CWE -> 0%!)
    sparse_2hop = [np.array([10.0 if (c < 2 and t < 16) else 0.1 for t in range(64)]) for c in range(4)]
    sels_sp, hot_sp, int_sp, _ = allocate_block16_zerotile(sparse_2hop, [1024] * 4, tile_tokens=16, keep_ratio=0.15, hot_chunk_bypass=True)
    assert hot_sp == [True, True, False, False] and int_sp[2] == 0 and int_sp[3] == 0, (hot_sp, int_sp)
    sparse_1hop = [np.array([12.0 if (c == 2 and t < 40) else 0.1 for t in range(64)]) for c in range(4)]
    _, hot_1h, int_1h, _ = allocate_block16_zerotile(sparse_1hop, [1024] * 4, tile_tokens=16, keep_ratio=0.15, hot_chunk_bypass=True)
    assert hot_1h == [False, False, True, False] and sum(int_1h) == int_1h[2] and int_1h[2] > 0, (hot_1h, int_1h)
    uniform_scores = [np.linspace(1.0, 1.05, 64) + 0.0005 * c for c in range(4)]
    sels_un, hot_un, int_un, _ = allocate_block16_zerotile(uniform_scores, [1024] * 4, tile_tokens=16, keep_ratio=0.15, hot_chunk_bypass=True)
    assert all(hot_un) and all(x > 0 for x in int_un), (hot_un, int_un)

    # Gate 5: Exit-Layer Optimization bit-exactness (score_int8_tile_centroids skips k/v/SDPA/o_proj/MLP!)
    torch.manual_seed(7)
    q_b_test = torch.randn((2, 8, 12, 64), dtype=torch.float32)
    c_test = [HybridAdapter._quantize_tile_centroids_int8(torch.randn((1, 4, 256, 64)), 16, nope_start=0) for _ in range(2)]
    sc_1 = score_int8_tile_centroids(q_b_test, c_test, n_rep=2, hd=64, scale=64 ** -0.5, nope_start=0, real_lens=[9, 12])
    sc_b0 = score_int8_tile_centroids(q_b_test[0:1, :, :9, :], [c_test[0]], n_rep=2, hd=64, scale=64 ** -0.5, nope_start=0)
    assert float((sc_1[0] - sc_b0[0]).abs().max().item()) < 1e-6, "Exit-layer batched vs B=1 mismatch!"

    # Gate 6: PagedKVPool bit-exactness, CoW, write_preroll=False (wm=0 preserved!)
    pool = PagedKVPool([0], max_blocks=32, n_kv_heads=4, head_dim=16, dtype=torch.float32, device=torch.device("cpu"), block_size=16)
    k0, v0 = torch.randn((1, 4, 50, 16)), torch.randn((1, 4, 50, 16))
    bt1 = pool.alloc_blocks(4)
    pool.write_contiguous(0, bt1, 0, k0, v0)
    kg, vg = pool.gather_sequence_kv(0, bt1, 50)
    assert torch.equal(k0, kg) and torch.equal(v0, vg)
    bt2 = pool.cow_make_writable(pool.share_blocks(bt1), [1])
    abs_p = torch.tensor([16, 17, 20, 25], dtype=torch.long)
    k_new, v_new = torch.randn((1, 4, 4, 16)), torch.randn((1, 4, 4, 16))
    wm = torch.tensor([[1.0, 0.0, 1.0, 1.0]])  # write_preroll=False -> token 17 MUST NOT overwrite!
    pool.overwrite_sparse_slots(0, bt2, abs_p, k_new, v_new, write_mask=wm)
    kr1, _ = pool.gather_sequence_kv(0, bt1, 50)
    kr2, _ = pool.gather_sequence_kv(0, bt2, 50)
    assert torch.equal(kr1, k0) and torch.equal(kr2[:, :, 17, :], k0[:, :, 17, :]) and torch.equal(kr2[:, :, 20, :], k_new[:, :, 2, :])
    pool.free_blocks(bt1); pool.free_blocks(bt2)
    assert pool.num_free_blocks() == 32

    # Gate 7: write_preroll=False schedule check + batched GDN/Mamba-2 ragged real_lens exact equivalence
    pp, wm_l, _, _ = build_preroll_packed_schedule([0, 1, 2, 3, 32, 33, 34, 35], 64, k_conv=4, write_preroll=False)
    assert sum(wm_l) == 8 and len(pp) > 8, f"write_preroll=False failed: len={len(pp)} sum_wm={sum(wm_l)}"
    torch.manual_seed(0)
    q_b, k_b, v_b = torch.randn((2, 20, 4, 16)), torch.randn((2, 20, 4, 16)), torch.randn((2, 20, 4, 16))
    g_b, bt_b = -torch.rand((2, 20, 4)) * 0.2, torch.rand((2, 20, 4)) * 0.5
    g_b[0, 12:, :] = 0.0; bt_b[0, 12:, :] = 0.0
    o_bat, S_bat, _, _ = gdn_wy_chunkwise(q_b, k_b, v_b, g_b, bt_b, chunk_size=8)
    o_0, S_0, _, _ = gdn_wy_chunkwise(q_b[0:1, :12], k_b[0:1, :12], v_b[0:1, :12], g_b[0:1, :12], bt_b[0:1, :12], chunk_size=8)
    assert float((S_bat[0] - S_0[0]).abs().max().item()) < 1e-5

    # Gate 8: 2D kv_valid_mask SDPA cold-hole masking exact equivalence vs B=1
    torch.manual_seed(3)
    q2 = torch.randn((2, 4, 5, 16))
    k2, v2 = torch.randn((2, 4, 20, 16)), torch.randn((2, 4, 20, 16))
    vm2 = torch.ones((2, 20), dtype=torch.bool)
    vm2[0, 4:12] = False  # request 0 has bypassed cold chunk!
    vm2[1, 12:15] = False  # request 1 has different cold hole!
    k_pos = torch.arange(20).view(1, 1, 1, 20)
    q_pos = torch.arange(15, 20).view(1, 1, 5, 1)
    out_bat2 = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=((k_pos <= q_pos) & vm2.view(2, 1, 1, 20)))
    for b in range(2):
        am_1 = (torch.arange(20).unsqueeze(0) <= torch.arange(15, 20).unsqueeze(1)) & vm2[b].unsqueeze(0)
        out_1 = F.scaled_dot_product_attention(q2[b : b + 1], k2[b : b + 1], v2[b : b + 1], attn_mask=am_1)
        assert float((out_bat2[b : b + 1] - out_1).abs().max().item()) < 1e-6

    # Gate 9: Live serving workloads (4 workloads incl. long_exact_prefix_crossover!) & Poisson arrivals + exact 1-tok hashing
    wls = build_live_serving_workloads([], family="granite", n_reqs=48, seed=42)
    assert set(wls.keys()) == {"short_prefix_agent_51250", "shifted_multiturn_45238", "reordered_rag_longbench", "long_exact_prefix_crossover"}
    assert len(wls["short_prefix_agent_51250"]) == 48 and len(wls["long_exact_prefix_crossover"]) == 32
    assert len(wls["short_prefix_agent_51250"][0]["chunk_texts"][0].split()) < 260  # ~320 tok < 448!
    assert len(wls["long_exact_prefix_crossover"][0]["chunk_texts"][0].split()) >= 1200  # ~2K exact prefix!
    arr1 = generate_poisson_arrivals(48, 2.0, seed=42)
    assert len(arr1) == 48 and arr1[0] == 0.0 and all(arr1[i] <= arr1[i + 1] for i in range(47))
    h1 = hash_prefix_blocks_exact_1tok([("sys", 13), ("u1", 29), ("q", 7)], 16)
    h2 = hash_prefix_blocks_exact_1tok([("sys", 13), ("u1", 29), ("q2", 7)], 16)
    assert len(h1) == 3 and h1[:2] == h2[:2] and h1[2] != h2[2]

    # Gate 10: Official RULER lossless parser & chunk splitter
    fake_niah = "Some special magic numbers are hidden within the following text.\n" + ("Line filler text.\n" * 60) + "\nWhat are all the special magic numbers for alpha mentioned in the provided text? The special magic numbers are:"
    pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt("niah_multikey_2", {"input": fake_niah})
    assert pre_s + ctx_s + q_s + ans_p == fake_niah
    cks = split_ruler_context_lossless(ctx_s, "niah_multikey_2", k_chunks=4)
    assert "".join(cks) == ctx_s and len(cks) == 4

    # Gate 11: Query subsampling <= 64 + metadata protected-pkg filter + word-boundary NaN regex
    q_sub = subsample_query_for_probe(torch.arange(512).unsqueeze(0), max_q=64)
    assert q_sub.shape == (1, 64) and q_sub[0, 0].item() == 0 and q_sub[0, -1].item() == 511
    parsed = parse_safe_requirements_from_metadata("Requires-Dist: torch==2.14.0\nRequires-Dist: transformers>=5.0\nRequires-Dist: pybase64\nRequires-Dist: apache-tvm-ffi\n")
    assert parsed == ["pybase64", "apache-tvm-ffi"], parsed
    assert re.search(r"\bnan\b", "finance banana".lower()) is None and re.search(r"\bnan\b", "value is NaN".lower()) is not None

    # Gate 12: Hygiene P1-P8 + E2-1/E4-1/E2-2 surgical verification assertions!
    assert "vllm_v1_pkg" in str(VLLM_TMP_DIR) and ("kaggle/working" not in str(VLLM_TMP_DIR).replace("\\", "/"))
    src = Path(__file__).read_text(encoding="utf-8")
    assert 'assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"' in src
    assert ("KG" + "AT_") not in src, "SECURITY VIOLATION"

    # E2-1 Unit Test: Symmetric max_model_len=20480 across both arms + exact matched-intersection denominator + truthful arm tag!
    s_stock_20k = _build_live_vllm_serving_worker_script("ibm-granite/granite-4.0-h-micro", 0, "FLEX_ATTENTION", 0, "/tmp/w.json", (1.0,), acc_lock_prompts_json_path="/tmp/a.json", max_model_len=20480)
    s_patch_20k = _build_live_vllm_serving_worker_script("ibm-granite/granite-4.0-h-micro", 0, "FLEX_ATTENTION", 1, "/tmp/w.json", (1.0,), acc_lock_prompts_json_path=None, max_model_len=20480)
    assert "_eff_max_model_len = 20480" in s_stock_20k and "_eff_max_model_len = 20480" in s_patch_20k
    mock_v30 = {
        "n_skipped_or_err": 1,
        "per_task": {
            t: {
                "sample_ids": [f"{t}_{i}" for i in range(4 if t == "hotpotqa" else 5)],
                "raw_scores": [80.0] * (4 if t == "hotpotqa" else 5),
            }
            for t in ALL_6_TASKS
        },
    }
    mock_pt30 = {
        "per_task": {
            t: {
                "n": 5,
                "sample_ids": [f"{t}_{i}" for i in range(5)],
                "raw_scores_full": ([80.0, 80.0, 80.0, 80.0, 0.0] if t == "hotpotqa" else [80.0] * 5),
                "raw_scores_zerotile": [79.0] * 5,
            }
            for t in ALL_6_TASKS
        },
    }
    lk_m = compute_matched_in_engine_accuracy_lock(mock_v30, mock_pt30)
    assert lk_m["matched_n"] == 29 and lk_m["n_total"] == 30 and lk_m["n_skipped_or_err"] == 1
    assert lk_m["live_vllm_035_matched_macro_pct"] == 80.0 and lk_m["pytorch_eager_matched_macro_pct"] == 80.0
    assert lk_m["delta_vllm_vs_pytorch_pp"] == 0.0 and lk_m["within_0p5pp_parity"] is True
    assert lk_m["vllm_engine_arm"] == "stock_vllm_035_full_prefill" and lk_m["verifies_full_prefill_engine_parity_only"] is True

    # E2-2 Unit Test: Non-magic first-principles Qwen3.5 analytical derivation (n_shared_blocks * 576, 4 groups of 8 layers!)
    q_mp = (32 * 128 * 128 * 4) + (8192 * 3 * 2)
    ana_q_3p5 = derive_stock_align_kv_tokens_analytical(int(3.5 * 1024 ** 3), 8, 24, 4096, q_mp, align_block_size=576)
    ana_q_13p5 = derive_stock_align_kv_tokens_analytical(int(13.5 * 1024 ** 3), 8, 24, 4096, q_mp, align_block_size=576)
    assert ana_q_3p5["n_shared_groups"] == 4 and ana_q_3p5["stock_kv_tokens"] == ana_q_3p5["n_shared_blocks"] * 576
    assert ana_q_13p5["stock_kv_tokens"] == ana_q_13p5["n_shared_blocks"] * 576 and ana_q_13p5["stock_kv_tokens"] > 3 * ana_q_3p5["stock_kv_tokens"]

    # E4-1 Unit Test: Disjoint per-stream slab slicing (zero overlap!) + centroid-inclusive key + honest metric names!
    for _Bc in (4, 8):
        _pool = torch.empty((64 * 1024 * 1024 // 2,), dtype=torch.float16)
        _pel = _pool.numel() // _Bc
        _vs = [_pool[i * _pel : (i + 1) * _pel] for i in range(_Bc)]
        assert len({v.data_ptr() for v in _vs}) == _Bc
        for i in range(_Bc - 1):
            assert _vs[i].data_ptr() + _vs[i].numel() * 2 <= _vs[i + 1].data_ptr()
    assert "zerostate_v1_kv_deep_plus_centroids" in src and "contended_h2d_transfer_reduction_vs_lmc_fp32_x" in src
    assert ("stall_reduction_" + "vs_lmc_fp32_x") not in src

    # FIX 1 Unit Test: Process-group-safe subprocess helper `_run_subproc_clean_pg` (normal exit + timeout kill!)
    rc_ok, out_ok, _, to_ok = _run_subproc_clean_pg([sys.executable, "-c", "print('PG_OK')"], env=os.environ.copy(), timeout_sec=5.0, sleep_after_kill=0.02)
    assert rc_ok == 0 and "PG_OK" in out_ok and to_ok is False, (rc_ok, out_ok, to_ok)
    rc_to, _, _, to_to = _run_subproc_clean_pg([sys.executable, "-c", "import time; time.sleep(10)"], env=os.environ.copy(), timeout_sec=0.35, sleep_after_kill=0.05)
    assert to_to is True and rc_to == -9, (rc_to, to_to)

    # FIX 2 Unit Test: True Live Stock vs Patched capacity formula (NEVER falls back to self-inflated patched smoke_ci!)
    mock_stock_ci = {
        "kv_cache_size_tokens": 103102,
        "zerostate_capacity_plan": {
            "physical_kv_pool_bytes": phys_b, "n_attn_layers": 4, "n_mamba_layers": 36,
            "attn_tok_bytes_per_layer": 2048, "mamba_page_bytes_per_layer": 1179648,
        },
    }
    mock_smoke_ci = {"kv_cache_size_tokens": 400172}
    cs_ok = compute_live_stock_vs_patched_capacity_summary(mock_stock_ci, mock_smoke_ci)
    assert cs_ok["stock_baseline_source"] == "live_unpatched_stock_vllm_035"
    assert abs(cs_ok["live_vllm_035_hook_kv_tokens_gain_x"] - 3.88) < 0.02, cs_ok
    assert cs_ok["capacity_scaling_B_8_16_32_64"][0]["capacity_gain_x"] > 4.0, cs_ok
    cs_miss = compute_live_stock_vs_patched_capacity_summary({}, mock_smoke_ci)
    assert cs_miss["stock_baseline_source"] == "stock_unavailable" and cs_miss["live_vllm_035_hook_kv_tokens_gain_x"] is None and cs_miss["capacity_scaling_B_8_16_32_64"] is None

    # FIX 2 n_reqs=24 workload check + Bonus read-only strict-excluding-seams diagnostic check!
    wls_24 = build_live_serving_workloads([], family="granite", n_reqs=24, seed=42)
    assert all(len(v) == 24 for v in wls_24.values())
    sels_diag = [[0, 1, 2, 3, 60, 61, 62, 63], [0, 1, 2, 3, 16, 17, 60, 61, 62, 63]]  # L_c=64 -> n_b=4 (seams 0 & 3; interior 1..2)
    strict_diag = [len({idx // 16 for idx in sels_diag[c] if 1 <= (idx // 16) <= ((64 + 15) // 16) - 2}) for c in range(2)]
    assert strict_diag == [0, 1], strict_diag

    print(
        f"[CPU Self-Test R3A] ALL 12 GATES PASSED! "
        f"PatchLOC={p_info1['total_loc']}/250 | DedupKV={phys_b/(1024**3):.2f}GiB | "
        f"Centroids: G={aud_g['centroid_pct_of_full_kv']:.4f}% Q={aud_q['centroid_pct_of_full_kv']:.4f}% | "
        f"ZeroTile: Sparse={sum(not x for x in hot_sp)}/4 CWE={sum(not x for x in hot_un)}/4",
        flush=True,
    )


# ============================================================================
# 9. MAIN ORCHESTRATOR (STEP 0 -> SEC 1 PARALLEL -> SEC 2 PARALLEL -> JSON)
# ============================================================================

def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    t_all = time.perf_counter()
    print("[R3A] Starting Live Patched vLLM 0.35.0 Serving + 1-to-1 Unified ZeroState-V1 Latency & 2-Phase PCIe Suite...", flush=True)

    # Step 0: Isolated /tmp/vllm_v1_pkg install + Surgical ZeroState patch (<= 250 LOC)
    env_info = install_vllm_clean_to_tmp()
    patch_info = apply_zerostate_vllm_patch(VLLM_TMP_DIR) if env_info.get("all_core_imported") else {"error": env_info.get("error")}
    print("[Step 0] vLLM env & patch:", json.dumps({"vllm_version": env_info.get("vllm_version"), "patch_loc": patch_info.get("total_loc"), "ok": env_info.get("all_core_imported")}), flush=True)

    # Load official 6-task dataset (n=5/task = 30 prompts) + LongBench passages (RULER cached strictly in /tmp!)
    bmarks_6task, rag_passages, ds_meta = load_6task_accuracy_lock_dataset(n_per_task=5)
    combined: Dict[str, Any] = {
        "step0_vllm_env": env_info,
        "step0_zerostate_patch": patch_info,
        "dataset_meta": ds_meta,
    }
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # Section 1: Parallel Live vLLM 0.35.0 Poisson Serving (n_reqs=24 x 4 workloads x 3 lambdas = 288 reqs/arm!)
    ctx = mp.get_context("spawn")
    s1_g0 = str(TMP_DIR / "r3a_sec1_granite_micro.json")
    s1_g1 = str(TMP_DIR / "r3a_sec1_granite_1b.json")
    p_s1_0 = ctx.Process(
        target=run_sec1_model_worker,
        args=(0, "ibm-granite/granite-4.0-h-micro", "granite", "FLEX_ATTENTION", rag_passages, s1_g0, 24, (1.0, 2.0, 4.0), bmarks_6task),
    )
    p_s1_1 = ctx.Process(
        target=run_sec1_model_worker,
        args=(1, "ibm-granite/granite-4.0-h-1b", "granite", None, rag_passages, s1_g1, 24, (1.0, 2.0, 4.0), None),
    )
    p_s1_0.start()
    time.sleep(20)  # R3-6: Stagger worker startups by 20s to avoid concurrent HF/Triton race!
    p_s1_1.start()
    # Edit #2: Join BOTH Granite Sec 1 workers FIRST so BOTH T4 GPUs (0 & 1) are 100% free for Qwen3.5 TP=2!
    p_s1_0.join()
    p_s1_1.join()

    # FIX 4: Pre-download Qwen/Qwen3.5-4B once in parent BEFORE Track Q1 so timed 240s TP=2 boot measures ONLY vLLM boot!
    from huggingface_hub import snapshot_download
    t_dl = time.perf_counter()
    snapshot_download("Qwen/Qwen3.5-4B")
    qwen_predl_sec = round(time.perf_counter() - t_dl, 1)
    combined["track_q1_qwen35_predownload_sec"] = qwen_predl_sec
    print(f"[Track Q1] Pre-downloaded Qwen/Qwen3.5-4B in {qwen_predl_sec}s before timed TP=2 boot!", flush=True)

    # Track Q1: Qwen3.5-4B Live vLLM TP=2 across BOTH T4s (0,1) + Tier-1B BlockPool(16) real GPU serving!
    s1_q1 = str(TMP_DIR / "r3a_sec1_track_q1.json")
    p_q1 = ctx.Process(target=run_track_q1_worker, args=(1, rag_passages, s1_q1))
    p_q1.start()
    p_q1.join()

    s1_gm_data = json.loads(Path(s1_g0).read_text(encoding="utf-8")) if Path(s1_g0).exists() else {"exitcode": p_s1_0.exitcode}
    s1_g1b_data = json.loads(Path(s1_g1).read_text(encoding="utf-8")) if Path(s1_g1).exists() else {"exitcode": p_s1_1.exitcode}
    s1_q1_data = json.loads(Path(s1_q1).read_text(encoding="utf-8")) if Path(s1_q1).exists() else {"exitcode": p_q1.exitcode}
    combined["sec1_live_vllm_poisson_serving"] = {
        "granite_4_h_micro": s1_gm_data,
        "granite_4_h_1b": s1_g1b_data,
        "track_q1_qwen35_4b": s1_q1_data,
    }
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # Section 2: Parallel 1-to-1 Unified ZeroState-V1 Accuracy Lock + Real-Prompt Latency + 2-Phase PCIe Gantt
    s2_g0 = str(TMP_DIR / "r3a_sec2_granite_micro.json")
    s2_g1 = str(TMP_DIR / "r3a_sec2_qwen35_4b.json")
    sec2_texts = list(bmarks_6task["2wikimqa"][0]["chunks"]) + rag_passages[:8]
    p_s2_0 = ctx.Process(
        target=run_sec2_gpu_worker,
        args=(0, "granite", "ibm-granite/granite-4.0-h-micro", bmarks_6task, sec2_texts, s2_g0),
    )
    p_s2_1 = ctx.Process(
        target=run_sec2_gpu_worker,
        args=(1, "qwen35", "Qwen/Qwen3.5-4B", bmarks_6task, sec2_texts, s2_g1),
    )
    p_s2_0.start()
    time.sleep(20)  # R3-6: Stagger Sec 2 startups by 20s to avoid concurrent HF weight load spikes!
    p_s2_1.start()
    p_s2_0.join(); p_s2_1.join()

    s2_gm_data = json.loads(Path(s2_g0).read_text(encoding="utf-8")) if Path(s2_g0).exists() else {"exitcode": p_s2_0.exitcode}
    s2_q_data = json.loads(Path(s2_g1).read_text(encoding="utf-8")) if Path(s2_g1).exists() else {"exitcode": p_s2_1.exitcode}
    combined["sec2_unified_latency_accuracy_pcie"] = {
        "granite_4_h_micro": s2_gm_data,
        "qwen35_4b": s2_q_data,
    }

    # Edit #2 & E2-1: Cross-Engine n=30 Live Stock vLLM 0.35.0 vs PyTorch Eager Accuracy Parity Lock (exact matched intersection!)
    vllm_30 = s1_gm_data.get("in_engine_30p_accuracy_lock") if isinstance(s1_gm_data, dict) else None
    pt_30 = s2_gm_data.get("step2_1_zerotile_accuracy_lock_30p") if isinstance(s2_gm_data, dict) else None
    if vllm_30 and pt_30:
        acc_lock_out = compute_matched_in_engine_accuracy_lock(vllm_30, pt_30, model_id="ibm-granite/granite-4.0-h-micro")
        combined["edit2_in_engine_vs_pytorch_30p_accuracy_lock"] = acc_lock_out
        print(
            f"[Edit #2 In-Engine Accuracy Lock (matched {acc_lock_out['matched_n']}/{acc_lock_out['n_total']})] "
            f"Stock vLLM={acc_lock_out['live_vllm_035_matched_macro_pct']:.2f}% vs PyTorch={acc_lock_out['pytorch_eager_matched_macro_pct']:.2f}% "
            f"(delta={acc_lock_out['delta_vllm_vs_pytorch_pp']:+.2f}pp, <=0.5pp={acc_lock_out['within_0p5pp_parity']}) | "
            f"ZeroState-V1={acc_lock_out['zerostate_v1_matched_macro_pct']:.2f}%",
            flush=True,
        )
    combined["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    if p_s2_0.exitcode != 0 or p_s2_1.exitcode != 0:
        raise RuntimeError(f"R3A Sec2 worker failed: g={p_s2_0.exitcode}, q={p_s2_1.exitcode}")
    print(f"[R3A] ALL SECTIONS COMPLETE in {combined['total_elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
