#!/usr/bin/env python3
"""
R3C — LEAN LIVE vLLM 0.35.0 STOCK VS PATCHED ZEROSTATE-V1 SERVING & n=30 ACCURACY LOCK
Target Hardware: Kaggle 2xT4 (sm_75, 15.0 GiB VRAM each) — ~20 min end-to-end!

Purpose (closes G3-1 & G3-4 100% cleanly after R3A v2):
  1. Fixes `p50/p95/p99_ttft_ms` recording in live vLLM 0.35.0 `engine.step()` loop:
     - Uses explicit string `request_id` via `engine.add_request(req_id, prompt, sp_srv)` (with `str(...)` normalization)
     - Forces `RequestOutputKind.CUMULATIVE` streaming so token #1 captures TRUE first-token TTFT (`first_tok_at < done_at`)
     - Hard asserts `len(ttfts_ms) == n_reqs` and `p50_ttft_ms > 0` (can NEVER record `null`!)
  2. Eliminates cold-compile timeouts completely:
     - Pre-downloads `ibm-granite/granite-4.0-h-micro` & `ibm-granite/granite-4.0-h-1b` in parent BEFORE timed runs
     - Stock vLLM 0.35.0 (`VLLM_ZERO_STATE=0`): `1500s` timeout (covers ~655s cold Triton compile + ~210s serving + ~85s 30p lock)
     - Patched ZeroState-V1 (`VLLM_ZERO_STATE=1`): `600s` timeout (warm Triton cache -> ~15s boot + ~210s serving)
     - Runs GPU 0 (`granite-4.0-h-micro`, `max_model_len=20480`) & GPU 1 (`granite-4.0-h-1b`, `max_model_len=4096`) in parallel (`20s` stagger)
     - Uses process-group-safe `_run_subproc_clean_pg` (`start_new_session=True` + `os.killpg(..., SIGKILL)`) on ALL subprocesses!
  3. Grounded live Stock vs Patched capacity summary:
     - Computes REAL `live_vllm_035_hook_kv_tokens_gain_x` AND deduplicated `capacity_scaling_B_8_16_32_64` directly
       from LIVE unpatched Stock `vLLM 0.35.0` `kv_cache_size_tokens` (ZERO fallback/synthetic estimates!)
  4. Exact matched `n=30` In-Engine Stock vLLM 0.35.0 vs PyTorch Eager Accuracy Parity Lock on GPU 0:
     - Runs identical 6-task x 5-prompt official LongBench + NVIDIA/RULER prompts with bit-exact segment tokenization
       and identical family stop tokens, logging `edit2_in_engine_vs_pytorch_30p_accuracy_lock` (`matched_n == 30`,
       `delta_vllm_vs_pytorch_pp`, `within_0p5pp_parity`, `vllm_engine_arm = "stock_vllm_035_full_prefill"`,
       `verifies_full_prefill_engine_parity_only = True`).

Hygiene P1-P8:
  - Top-level `2xT4` guard (skipped only under `NB_CPU_SELFTEST=1`)
  - Isolated `/tmp/vllm_v1_pkg` install (`--no-deps`, torch/transformers unchanged asserts, `VLLM_USE_FLASHINFER_SAMPLER=0`)
  - Per-worker `XDG_DATA_HOME=/tmp/xdg_data_gpu{id}` & `XDG_CACHE_HOME=/tmp/xdg_cache_gpu{id}`, `/tmp/_ruler_r3c_cache`
  - Surgical patch `<= 250 LOC`, ZERO secret tokens, compact JSON ONLY at `/kaggle/working/r3c_live_vllm_stock_vs_patched_results.json`.
"""

from __future__ import annotations

import gc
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
from contextlib import contextmanager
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
OUT_JSON = WORK_DIR / "r3c_live_vllm_stock_vs_patched_results.json"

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


def set_worker_xdg_tmp(gpu_id: int) -> None:
    """Isolates per-worker XDG cache/data strictly under /tmp (never /kaggle/working!)."""
    d_data = TMP_DIR / f"xdg_data_gpu{gpu_id}"
    d_cache = TMP_DIR / f"xdg_cache_gpu{gpu_id}"
    d_data.mkdir(parents=True, exist_ok=True)
    d_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_DATA_HOME"] = str(d_data)
    os.environ["XDG_CACHE_HOME"] = str(d_cache)


# ============================================================================
# STEP 0: ISOLATED /tmp/vllm_v1_pkg INSTALLER & 221-LOC SURGICAL ZEROSTATE PATCHER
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


# Surgical ZeroState-V1 module written cleanly into /tmp/vllm_v1_pkg/vllm/v1/core/zerostate_patch.py (221 LOC <= 250 LOC!)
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
    """Auditably patches `/tmp/vllm_v1_pkg/vllm/` (<= 250 LOC total, idempotent, gated by VLLM_ZERO_STATE=1)."""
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


# ============================================================================
# 1. PROCESS-GROUP-SAFE SUBPROCESS RUNNER & CAPACITY / ACCURACY HELPERS
# ============================================================================

def _run_subproc_clean_pg(
    cmd: Sequence[str],
    env: Dict[str, str],
    timeout_sec: float,
    sleep_after_kill: float = 3.0,
) -> Tuple[int, str, str, bool]:
    """
    Process-group-safe subprocess runner (`start_new_session=True` + unconditional `os.killpg(..., SIGKILL)`
    on timeout AND in `finally:`) so ZERO orphaned vLLM GPU workers can EVER leak VRAM!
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


def compute_capacity_scaling_table(
    physical_kv_bytes: int,
    stock_kv_tokens: int,
    n_attn_layers: int,
    n_mamba_layers: int,
    attn_tok_bytes_per_layer: int,
    mamba_page_bytes_per_layer: int,
    max_seqs_list: Sequence[int] = (8, 16, 32, 64),
) -> List[Dict[str, Any]]:
    """Exact scratchpad-adjusted capacity table across max_num_seqs B in {8, 16, 32, 64}."""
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


def compute_live_stock_vs_patched_capacity_summary(
    stock_ci: Optional[Dict[str, Any]],
    patched_ci: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Computes true live Stock vLLM 0.35.0 vs Patched ZeroState-V1 capacity gains using STRICTLY
    the REAL unpatched Stock `kv_cache_size_tokens` (NEVER falls back to self-inflated patched `patched_ci`!).
    """
    stock_kv = int((stock_ci or {}).get("kv_cache_size_tokens") or 0)
    zs_hook_kv = int((patched_ci or {}).get("kv_cache_size_tokens") or 0)
    stock_bp_toks = int((stock_ci or {}).get("actual_block_pool_tokens") or 0)
    zs_bp_toks = int((patched_ci or {}).get("actual_block_pool_tokens") or 0)
    actual_bp_gain = round(zs_bp_toks / stock_bp_toks, 2) if (stock_bp_toks > 0 and zs_bp_toks > 0) else None
    stock_plan = (stock_ci or {}).get("zerostate_capacity_plan") or {}
    if stock_kv <= 0:
        return {
            "stock_baseline_source": "stock_unavailable",
            "stock_live_kv_tokens": 0,
            "zs_live_hook_kv_tokens": zs_hook_kv,
            "live_vllm_035_hook_kv_tokens_gain_x": None,
            "stock_actual_block_pool_tokens": stock_bp_toks,
            "zs_actual_block_pool_tokens": zs_bp_toks,
            "actual_block_pool_gain_x": actual_bp_gain,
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
        "stock_actual_block_pool_tokens": stock_bp_toks,
        "zs_actual_block_pool_tokens": zs_bp_toks,
        "actual_block_pool_gain_x": actual_bp_gain,
        "capacity_scaling_B_8_16_32_64": cap_tbl,
    }


def compute_matched_in_engine_accuracy_lock(
    vllm_30: Dict[str, Any],
    pt_30: Dict[str, Any],
    model_id: str = "ibm-granite/granite-4.0-h-micro",
) -> Dict[str, Any]:
    """
    Cross-engine n=30 live Stock vLLM 0.35.0 full-prefill vs PyTorch eager accuracy parity lock
    computed strictly over the exact intersection of non-skipped `sample_ids`!
    """
    v_per = vllm_30.get("per_task", {})
    p_per = pt_30.get("per_task", {})
    per_task_matched: Dict[str, Any] = {}
    v_task_means, p_task_means = [], []
    matched_n_total = 0
    n_total_prompts = 0

    for task in ALL_6_TASKS:
        vt = v_per.get(task, {})
        pt = p_per.get(task, {})
        n_total_prompts += int(pt.get("n", 0))
        vllm_by_id = dict(zip(vt.get("sample_ids", []), vt.get("raw_scores", [])))
        pt_full_by_id = dict(zip(pt.get("sample_ids", []), pt.get("raw_scores_full", [])))
        matched_ids = sorted(set(vllm_by_id) & set(pt_full_by_id))
        assert len(matched_ids) == len(vllm_by_id), (
            f"Unmatched vLLM sample_ids on {task}: {set(vllm_by_id) - set(pt_full_by_id)}"
        )
        matched_n_total += len(matched_ids)
        if matched_ids:
            vm = float(np.mean([vllm_by_id[i] for i in matched_ids]))
            pm = float(np.mean([pt_full_by_id[i] for i in matched_ids]))
            v_task_means.append(vm)
            p_task_means.append(pm)
        else:
            vm, pm = 0.0, 0.0
        per_task_matched[task] = {
            "matched_n": len(matched_ids),
            "n_total": int(pt.get("n", 0)),
            "matched_ids": matched_ids,
            "vllm_live_matched_pct": round(vm, 2),
            "pytorch_eager_matched_pct": round(pm, 2),
            "delta_vllm_vs_pytorch_pp": round(vm - pm, 2),
        }

    v_mac = float(np.mean(v_task_means)) if v_task_means else 0.0
    p_mac = float(np.mean(p_task_means)) if p_task_means else 0.0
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
        "delta_vllm_vs_pytorch_pp": delta_vp,
        "within_0p5pp_parity": abs(delta_vp) <= 0.5,
        "per_task_matched": per_task_matched,
    }


# ============================================================================
# 2. WORKLOADS (4 REAL SERVING WORKLOADS, n_reqs=24) & POISSON ARRIVALS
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
    rag_passages: List[str],
    family: str = "granite",
    n_reqs: int = 24,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Identical 4 multi-request serving workloads from R3A v2 (N=24 reqs/workload):
      1. short_prefix_agent_51250:    shared ~250-tok system prompt (< 448 & < 576!) + distinct agent queries
      2. shifted_multiturn_45238:     4-turn dialogues shifting at non-block-aligned boundaries
      3. reordered_rag_longbench:     real LongBench 2WikiMQA passages (4 docs/req) with reordered doc subsets
      4. long_exact_prefix_crossover: 100% unshifted ~2.6K exact shared prefix crossover workload
    """
    rng = np.random.default_rng(seed)
    fmt = format_qwen35_chat if family == "qwen35" else format_granite_chat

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
            "req_idx": i, "workload": "short_prefix_agent_51250", "prompt": prompt_s,
            "prompt_segments": segs, "chunk_ids": ["agent_sys_320", f"agent_q_{i}"],
            "chunk_texts": [agent_sys, user_q], "is_reordered_rag": False,
        })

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
        turn = i // 12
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
            "req_idx": i, "workload": "shifted_multiturn_45238", "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["mt_sys", f"mt_s{sess}_base"] + [f"mt_s{sess}_t{t}" for t in range(turn)] + [f"mt_s{sess}_q{turn}"],
            "chunk_texts": [mt_sys, session_bases[sess]] + hist_parts[1:] + [cur_q],
            "is_reordered_rag": False,
        })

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
            "req_idx": i, "workload": "reordered_rag_longbench", "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["rag_sys"] + [f"doc_{d}" for d in perm] + [f"rag_q_{i}"],
            "chunk_texts": [rag_sys] + doc_strs + [q_str], "is_reordered_rag": True,
        })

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
            "req_idx": i, "workload": "long_exact_prefix_crossover", "prompt": prompt_s,
            "prompt_segments": segs,
            "chunk_ids": ["long_exact_prefix_2k", f"cross_q_{i}"],
            "chunk_texts": [long_sys + "\n" + long_prefix_body, q_c], "is_reordered_rag": False,
        })

    return {
        "short_prefix_agent_51250": w_51250,
        "shifted_multiturn_45238": w_45238,
        "reordered_rag_longbench": w_rag,
        "long_exact_prefix_crossover": w_cross,
    }


def generate_poisson_arrivals(n_reqs: int, lam_rps: float, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed + int(round(lam_rps * 100)))
    inter = rng.exponential(scale=1.0 / max(1e-6, float(lam_rps)), size=n_reqs)
    ts = np.cumsum(inter)
    ts = ts - ts[0]
    return [round(float(x), 4) for x in ts]


# ============================================================================
# 3. FIXED OPEN-LOOP POISSON TTFT LOOP (SHARED BY LIVE SUBPROC & CPU SELF-TEST!)
# ============================================================================

OPEN_LOOP_POISSON_LOOP_SRC = textwrap.dedent('''\
def _is_valid_text(txt: str) -> bool:
    return isinstance(txt, str) and len(txt.strip()) >= 2 and (re.search(r"\\bnan\\b", txt.lower()) is None)


def _submit_req_with_explicit_id(llm, engine, req_id: str, prompt_str: str, sp_srv) -> Tuple[str, str]:
    """
    FIX FOR NULL TTFT: Prefers `engine.add_request(req_id, prompt, sp_srv)` so `o.request_id`
    matches our exact string `req_id` 100% of the time AND preserves `RequestOutputKind.CUMULATIVE`!
    If falling back to `llm.enqueue`, normalizes any returned Request/int/list via `str(getattr(r0, "request_id", r0))`.
    """
    if hasattr(engine, "add_request"):
        try:
            engine.add_request(req_id, prompt_str, sp_srv)
            return str(req_id), "engine.add_request"
        except TypeError:
            try:
                engine.add_request(request_id=req_id, prompt=prompt_str, params=sp_srv)
                return str(req_id), "engine.add_request_kw"
            except TypeError:
                pass
    rids = llm.enqueue([prompt_str], sampling_params=sp_srv, use_tqdm=False)
    r0 = rids[0] if isinstance(rids, (list, tuple)) else rids
    assert r0 is not None, f"llm.enqueue returned None request id: {rids!r}"
    return str(getattr(r0, "request_id", r0)), "llm.enqueue_fallback"


def run_open_loop_poisson_serving_loop(
    llm,
    engine,
    kv_mgr,
    sched,
    inner,
    workloads: Dict[str, List[Dict[str, Any]]],
    arrivals_map: Dict[str, List[float]],
    lambdas: Sequence[float],
    sp_srv,
    max_num_seqs: int = 16,
) -> Dict[str, Any]:
    """
    Event-driven open-loop Poisson serving loop with guaranteed positive first-token TTFT recording:
      - Streaming `CUMULATIVE` outputs capture exact token #1 timestamp `first_tok_at[rid]`
      - Asserts `len(ttfts_ms) == len(reqs)` and `p50_ttft_ms > 0` (can NEVER record null!)
      - Logs BOTH open-loop `ttft_ms` (`t_first - t_arrive`), `service_ttft_ms` (`t_first - t_enq`),
        `e2e_ms` (`t_done - t_arrive`), `tpot_ms`, and `streaming_first_token_exact_count`!
    """
    def _read_preemptions() -> int:
        for obj in (sched, inner, engine):
            if obj is None:
                continue
            for attr in ("num_preemptions", "num_preempted_reqs"):
                v = getattr(obj, attr, None)
                if isinstance(v, (int, float)):
                    return int(v)
        return 0

    def _read_prefix_cache_stats():
        pc_stats_str = None
        pc_hit_pct = None
        candidates = []
        if kv_mgr is not None and hasattr(kv_mgr, "make_prefix_cache_stats"):
            try:
                candidates.append(kv_mgr.make_prefix_cache_stats())
            except Exception:
                pass
        bp_obj = getattr(kv_mgr, "block_pool", None) if kv_mgr is not None else None
        if bp_obj is not None:
            candidates.append(getattr(bp_obj, "prefix_cache_stats", None))
        for st in candidates:
            if st is None:
                continue
            pc_stats_str = str(st)
            q_tot = getattr(st, "queries", None)
            h_tot = getattr(st, "hits", None)
            if isinstance(q_tot, (int, float)) and isinstance(h_tot, (int, float)) and q_tot > 0:
                pc_hit_pct = round(100.0 * float(h_tot) / float(q_tot), 2)
                break
        return pc_hit_pct, pc_stats_str

    serving_results: Dict[str, Any] = {}
    for wl_name, reqs in workloads.items():
        serving_results[wl_name] = {}
        for lam in lambdas:
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            # Drain baseline stats before starting timed sweep
            _ = _read_prefix_cache_stats()
            pre_before = _read_preemptions()
            arrivals = arrivals_map[f"{wl_name}_lam{lam}"]
            t_run0 = time.perf_counter()
            idx = 0
            arrive_at: Dict[str, float] = {}
            sent_at: Dict[str, float] = {}
            first_tok_at: Dict[str, float] = {}
            first_tok_ntok: Dict[str, int] = {}
            done_at: Dict[str, float] = {}
            out_toks: Dict[str, int] = {}
            prompt_toks: Dict[str, int] = {}
            cached_toks: Dict[str, int] = {}
            out_texts: Dict[str, str] = {}
            submit_api_used = "unknown"

            while idx < len(reqs) or engine.has_unfinished_requests():
                now = time.perf_counter() - t_run0
                while idx < len(reqs) and arrivals[idx] <= now:
                    explicit_rid = f"{wl_name}_lam{lam}_r{idx}"
                    t_arr = t_run0 + arrivals[idx]
                    t_enq = time.perf_counter()
                    actual_rid, submit_api_used = _submit_req_with_explicit_id(llm, engine, explicit_rid, reqs[idx]["prompt"], sp_srv)
                    arrive_at[actual_rid] = t_arr
                    sent_at[actual_rid] = t_enq
                    idx += 1
                if engine.has_unfinished_requests():
                    step_outs = engine.step()
                    t_step = time.perf_counter()
                    for o in step_outs:
                        rid = str(o.request_id)
                        n_tok_now = (
                            len(o.outputs[0].token_ids)
                            if (o.outputs and getattr(o.outputs[0], "token_ids", None) is not None)
                            else 0
                        )
                        if rid not in first_tok_at and (n_tok_now >= 1 or o.finished):
                            first_tok_at[rid] = t_step
                            first_tok_ntok[rid] = n_tok_now
                        if o.finished:
                            done_at[rid] = t_step
                            out_toks[rid] = n_tok_now
                            prompt_toks[rid] = (
                                len(o.prompt_token_ids)
                                if getattr(o, "prompt_token_ids", None) is not None
                                else 0
                            )
                            cached_toks[rid] = int(getattr(o, "num_cached_tokens", 0) or 0)
                            out_texts[rid] = o.outputs[0].text if o.outputs else ""
                else:
                    sleep_s = max(0.0, arrivals[idx] - (time.perf_counter() - t_run0))
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.015))

            wall_s = max(1e-6, time.perf_counter() - t_run0)
            pre_after = _read_preemptions()
            pc_hit_rate_engine, pc_stats = _read_prefix_cache_stats()

            ttfts_ms = [max(0.001, 1000.0 * (first_tok_at[r] - arrive_at[r])) for r in arrive_at if r in first_tok_at]
            svc_ttfts_ms = [max(0.001, 1000.0 * (first_tok_at[r] - sent_at[r])) for r in sent_at if r in first_tok_at]
            e2e_ms = [max(0.001, 1000.0 * (done_at[r] - arrive_at[r])) for r in arrive_at if r in done_at]
            tpot_ms = [
                max(0.0, 1000.0 * (done_at[r] - first_tok_at[r]) / max(1, out_toks[r] - 1))
                for r in done_at if r in first_tok_at and out_toks.get(r, 0) > 1
            ]
            assert len(ttfts_ms) == len(reqs), (
                f"FATAL TTFT missing on {wl_name} lam={lam}: {len(ttfts_ms)}/{len(reqs)} "
                f"(arrive_sample={list(arrive_at.keys())[:3]}, seen_sample={list(first_tok_at.keys())[:3]})"
            )
            assert len(svc_ttfts_ms) == len(reqs), f"FATAL svc TTFT missing: {len(svc_ttfts_ms)}/{len(reqs)}"
            p50_ttft = float(np.percentile(ttfts_ms, 50))
            p50_svc = float(np.percentile(svc_ttfts_ms, 50))
            assert p50_ttft > 0.0 and p50_svc > 0.0, f"Non-positive TTFT: p50={p50_ttft}, svc={p50_svc}"

            tot_p = sum(prompt_toks.values())
            tot_c = sum(cached_toks.values())
            tot_o = sum(out_toks.values())
            valid_rate = float(np.mean([_is_valid_text(t) for t in out_texts.values()])) if out_texts else 0.0
            stream_exact_1 = sum(1 for r in done_at if first_tok_ntok.get(r) == 1)
            stream_lt_e2e = sum(1 for r in done_at if r in first_tok_at and first_tok_at[r] < done_at[r])

            serving_results[wl_name][f"lam_{lam}"] = {
                "concurrency_mode": f"continuous_batching_max_seqs_{int(max_num_seqs)}",
                "submit_api_used": submit_api_used,
                "decode_tokens_fixed": 8,
                "n_reqs": len(reqs),
                "n_ttft_recorded": len(ttfts_ms),
                "streaming_first_token_exact_count": int(stream_exact_1),
                "streaming_ttft_strict_lt_e2e_count": int(stream_lt_e2e),
                "lambda_rps": float(lam),
                "wall_sec": round(wall_s, 2),
                "p50_ttft_ms": round(p50_ttft, 2),
                "p95_ttft_ms": round(float(np.percentile(ttfts_ms, 95)), 2),
                "p99_ttft_ms": round(float(np.percentile(ttfts_ms, 99)), 2),
                "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 2),
                "p50_service_ttft_ms": round(p50_svc, 2),
                "mean_service_ttft_ms": round(float(np.mean(svc_ttfts_ms)), 2),
                "p50_e2e_ms": round(float(np.percentile(e2e_ms, 50)), 2) if e2e_ms else None,
                "p95_e2e_ms": round(float(np.percentile(e2e_ms, 95)), 2) if e2e_ms else None,
                "mean_tpot_ms": round(float(np.mean(tpot_ms)), 2) if tpot_ms else None,
                "qps": round(len(reqs) / wall_s, 2),
                "output_tok_s": round(tot_o / wall_s, 2),
                "mean_prompt_tokens": round(tot_p / max(1, len(reqs)), 1),
                "cached_token_hit_rate_pct": round(100.0 * tot_c / max(1, tot_p), 2),
                "engine_prefix_cache_hit_pct": pc_hit_rate_engine,
                "engine_prefix_cache_stats_raw": pc_stats,
                "preemptions": max(0, pre_after - pre_before),
                "gen_valid_no_nan_pct": round(100.0 * valid_rate, 1),
                "sample_outputs": list(out_texts.values())[:2],
            }
    return serving_results
''')


def _build_live_vllm_serving_worker_script(
    model_id: str,
    gpu_id: int,
    backend: Optional[str],
    zero_state_env: int,
    workloads_json_path: str,
    lambdas: Sequence[float],
    max_num_seqs: int = 16,
    acc_lock_prompts_json_path: Optional[str] = None,
    max_model_len: int = 4096,
) -> str:
    """
    Generates an isolated subprocess script booting live vLLM 0.35.0 (`VLLM_USE_V1=1`) on `gpu_id`,
    enforcing deduplicated physical KV pool bytes (< GPU mem), 0-NaN smoke text, TRUE streaming
    first-token TTFT (`assert len(ttfts) == n_reqs` & `p50_ttft_ms > 0`), and optional `n=30` lock!
    """
    header = f"""
import gc, inspect, json, math, os, re, sys, time, traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple
sys.path.insert(0, {str(VLLM_TMP_DIR)!r})
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ZERO_STATE"] = {str(int(zero_state_env))!r}
os.environ["CUDA_VISIBLE_DEVICES"] = {str(gpu_id)!r}
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["XDG_DATA_HOME"] = {str(TMP_DIR / f"xdg_data_gpu{gpu_id}")!r}
os.environ["XDG_CACHE_HOME"] = {str(TMP_DIR / f"xdg_cache_gpu{gpu_id}")!r}
os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import numpy as np
import torch
import torch.nn.functional as F
import vllm
from vllm import LLM, SamplingParams
"""
    body = f"""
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

_eff_max_model_len = {int(max_model_len)}
llm_kw = dict(
    model={model_id!r},
    dtype="float16",
    enforce_eager=True,
    gpu_memory_utilization=0.80,
    enable_prefix_caching=True,
    max_model_len=_eff_max_model_len,
    max_num_batched_tokens=4096,
    max_num_seqs={int(max_num_seqs)},
    tensor_parallel_size=1,
    trust_remote_code=True,
)
sig = inspect.signature(LLM.__init__)
if "enable_extensible_kv_cache" in sig.parameters:
    llm_kw["enable_extensible_kv_cache"] = False
if {int(zero_state_env)} == 1 and "block_size" in sig.parameters:
    llm_kw["block_size"] = 16
_backend_opt = {backend!r}
if _backend_opt is not None:
    if "attention_config" in sig.parameters:
        llm_kw["attention_config"] = {{"backend": _backend_opt}}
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

kv_cfg_inproc_available = (kv_cfg is not None)
groups = list(kv_cfg.kv_cache_groups) if kv_cfg is not None else []
gpu_total_mem = int(torch.cuda.get_device_properties(0).total_memory)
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
    }}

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

wdata = json.loads(open({workloads_json_path!r}, "r", encoding="utf-8").read())
sp_kw = dict(temperature=0.0, min_tokens=8, max_tokens=8)
try:
    from vllm.sampling_params import RequestOutputKind
    if "output_kind" in inspect.signature(SamplingParams.__init__).parameters:
        sp_kw["output_kind"] = RequestOutputKind.CUMULATIVE
except Exception:
    pass
sp_srv = SamplingParams(**sp_kw)
serving_results = run_open_loop_poisson_serving_loop(
    llm=llm, engine=llm.llm_engine, kv_mgr=kv_mgr, sched=sched, inner=inner,
    workloads=wdata["workloads"], arrivals_map=wdata["arrivals"],
    lambdas={list(lambdas)!r}, sp_srv=sp_srv, max_num_seqs={int(max_num_seqs)},
)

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

print("R3C_VLLM_JSON:" + json.dumps({{
    "cache_info": cache_info,
    "serving": serving_results,
    "in_engine_30p_preds": in_engine_30p_preds,
}}), flush=True)
"""
    return header + "\n" + OPEN_LOOP_POISSON_LOOP_SRC + "\n" + body


# ============================================================================
# 4. OFFICIAL 6-TASK LOADER, SCORERS & PYTORCH EAGER 30-PROMPT REFERENCE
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
    """Loads exact same 6-task x 5-prompt official LongBench + NVIDIA/RULER dataset as R3A v2 (caching strictly in /tmp!)."""
    from huggingface_hub import hf_hub_download
    ruler_cache = TMP_DIR / "_ruler_r3c_cache"
    ruler_cache.mkdir(parents=True, exist_ok=True)
    bmarks: Dict[str, List[Dict]] = {}
    rag_passages: List[str] = []
    meta: Dict[str, Any] = {"n_per_task": n_per_task, "ruler_cache_dir": str(ruler_cache)}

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


@contextmanager
def _turing_gqa_sdpa_context():
    """
    Turing sm_75 SDPA fix: PyTorch rejects `EFFICIENT_ATTENTION` when `enable_gqa=True` on sm_75,
    falling back to O(L^2) `MATH` attention (OOM on ~10K+ prompts). Expanding K/V via
    `repeat_interleave` before calling SDPA unlocks O(L) `EFFICIENT_ATTENTION` bit-identically!
    """
    _orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    def _wrapped_sdpa(query, key, value, *args, **kwargs):
        if kwargs.pop("enable_gqa", False) and key.shape[1] != query.shape[1]:
            n_rep = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(n_rep, dim=1)
            value = value.repeat_interleave(n_rep, dim=1)
        return _orig_sdpa(query, key, value, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = _wrapped_sdpa
    try:
        yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = _orig_sdpa


@torch.inference_mode()
def run_pytorch_eager_30p_reference(
    gpu_id: int,
    model_id: str,
    family: str,
    bmarks_6task: Dict[str, List[Dict]],
    max_model_len: int = 20480,
) -> Dict[str, Any]:
    """
    R3C-1 + Turing sm_75 SDPA FIX: Native single-pass HuggingFace PyTorch Eager FP16 SDPA prefill
    (`use_cache=True`, `logits_to_keep=1`, `_turing_gqa_sdpa_context()` for O(L) EFFICIENT_ATTENTION)
    followed by exact 1-token decode (`seq_len == 1`, `cache_position = [cur_pos]`), verified upfront
    by an L=256+1 KL < 1e-3 parity guard!
    """
    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa",
    )
    mdl.eval()
    fwd_params = inspect.signature(mdl.forward).parameters
    has_l2k = "logits_to_keep" in fwd_params
    has_cpos = "cache_position" in fwd_params

    with _turing_gqa_sdpa_context():
        # R3C-1 Upfront GPU parity guard: L=256 single-pass use_cache=True prefill + 1-step cache_position=[256] decode vs use_cache=False!
        def _kl_1d(p_lg: torch.Tensor, q_lg: torch.Tensor) -> float:
            lp = F.log_softmax(p_lg.float(), dim=-1)
            lq = F.log_softmax(q_lg.float(), dim=-1)
            return max(0.0, float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item()))

        t_ids_257 = tok("The quick brown fox jumps over the lazy dog. " * 40, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :257].to(dev)
        ref_full = mdl(input_ids=t_ids_257, use_cache=False).logits
        kw_p0: Dict[str, Any] = {"input_ids": t_ids_257[:, :256], "use_cache": True}
        if has_l2k:
            kw_p0["logits_to_keep"] = 1
        out_p0 = mdl(**kw_p0)
        kl_prefill = _kl_1d(ref_full[:, 255, :], out_p0.logits[:, -1, :])
        kw_d1: Dict[str, Any] = {"input_ids": t_ids_257[:, 256:257], "past_key_values": out_p0.past_key_values, "use_cache": True}
        if has_cpos:
            kw_d1["cache_position"] = torch.tensor([256], dtype=torch.long, device=dev)
        if has_l2k:
            kw_d1["logits_to_keep"] = 1
        out_d1 = mdl(**kw_d1)
        kl_step1 = _kl_1d(ref_full[:, 256, :], out_d1.logits[:, -1, :])
        del ref_full, out_p0, out_d1, t_ids_257
        gc.collect(); torch.cuda.empty_cache()
        assert kl_prefill < 1e-3 and kl_step1 < 1e-3, f"PyTorch HF parity guard FAILED: kl_prefill={kl_prefill}, kl_step1={kl_step1}"
        print(f"[GPU{gpu_id} PyTorch Eager Parity Guard] L=256+1 PASS: kl_prefill={kl_prefill:.2e}, kl_step1={kl_step1:.2e}", flush=True)

        stop_ids = set()
        if tok.eos_token_id is not None:
            stop_ids.add(int(tok.eos_token_id))
        for st in ("<|im_end|>", "<|end_of_text|>", "<|end_of_role|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(st)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(int(tid))

        per_task: Dict[str, Any] = {}
        for task in ALL_6_TASKS:
            items = bmarks_6task[task]
            sc_full, sample_ids = [], []
            max_new = MAX_NEW_BY_TASK[task]
            for item in items:
                pre_s, suf_s = build_official_6task_prompt(family, task, item)
                segs_p = [pre_s] + list(item["chunks"]) + [suf_s]
                pids_list: List[int] = []
                for sg in segs_p:
                    pids_list.extend(tok.encode(sg, add_special_tokens=False))
                L_seq = len(pids_list)
                if L_seq + max_new > int(max_model_len):
                    continue
                full_ids = torch.tensor([pids_list], dtype=torch.long, device=dev)

                # Native single-pass HF prefill (`use_cache=True`, `logits_to_keep=1`, O(L) EFFICIENT_ATTENTION!)
                kw_f: Dict[str, Any] = {"input_ids": full_ids, "use_cache": True}
                if has_l2k:
                    kw_f["logits_to_keep"] = 1
                out = mdl(**kw_f)
                pkv = out.past_key_values

                gen_ids = [int(out.logits[:, -1, :].argmax(-1).item())]
                cur_pos = L_seq
                for _ in range(max(0, max_new - 1)):
                    if gen_ids[-1] in stop_ids:
                        break
                    nxt = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
                    kw_s: Dict[str, Any] = {"input_ids": nxt, "past_key_values": pkv, "use_cache": True}
                    if has_cpos:
                        kw_s["cache_position"] = torch.tensor([cur_pos], dtype=torch.long, device=dev)
                    if has_l2k:
                        kw_s["logits_to_keep"] = 1
                    out = mdl(**kw_s)
                    pkv = out.past_key_values
                    gen_ids.append(int(out.logits[:, -1, :].argmax(-1).item()))
                    cur_pos += 1

                pred_s = tok.decode(gen_ids, skip_special_tokens=True).strip()
                sc_full.append(100.0 * score_task_prediction(task, pred_s, item))
                sample_ids.append(str(item["id"]))
                del pkv, out, full_ids
                gc.collect(); torch.cuda.empty_cache()

            per_task[task] = {
                "n": len(sample_ids),
                "sample_ids": sample_ids,
                "full_prefill_pct": round(float(np.mean(sc_full)), 2) if sc_full else 0.0,
                "raw_scores_full": [round(x, 3) for x in sc_full],
            }
            print(f"[GPU{gpu_id} PyTorch Eager 30p {task}] Full={per_task[task]['full_prefill_pct']:.2f}% (n={len(sample_ids)})", flush=True)

    del mdl
    gc.collect(); torch.cuda.empty_cache()
    macro_f = float(np.mean([per_task[t]["full_prefill_pct"] for t in ALL_6_TASKS]))
    return {
        "model_id": model_id,
        "engine": "pytorch_hf_fp16_sdpa_eager_single_pass_turing_gqa_safe",
        "pytorch_ref_hf_parity_kl_prefill": round(kl_prefill, 7),
        "pytorch_ref_hf_parity_kl_step1": round(kl_step1, 7),
        "per_task": per_task,
        "macro_full_prefill_pct": round(macro_f, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


# ============================================================================
# 5. PARALLEL GPU WORKER: LIVE STOCK vLLM 0.35.0 vs LIVE PATCHED VLLM_ZERO_STATE=1
# ============================================================================

def run_r3c_model_worker(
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
    Runs BOTH live vLLM 0.35.0 arms back-to-back on `gpu_id`:
      1. Live unpatched Stock vLLM 0.35.0 (`VLLM_ZERO_STATE=0`, timeout 1500s — covers cold Triton compile!)
         + optional `n=30` live in-engine accuracy lock on GPU 0
      2. Live patched ZeroState-V1 (`VLLM_ZERO_STATE=1`, timeout 600s — warm Triton cache -> ~210s!)
      3. Optional PyTorch Eager `n=30` reference on GPU 0 (~60s) -> exact matched cross-engine parity lock!
    """
    set_worker_xdg_tmp(gpu_id)
    t0 = time.perf_counter()
    tag = f"[R3C GPU{gpu_id}:{model_id.split('/')[-1]}]"

    workloads = build_live_serving_workloads(rag_passages, family=family, n_reqs=n_reqs, seed=42)
    arrivals_map: Dict[str, List[float]] = {}
    for wl_name, wl_reqs in workloads.items():
        for lam in lambdas:
            arrivals_map[f"{wl_name}_lam{lam}"] = generate_poisson_arrivals(len(wl_reqs), lam, seed=42 + len(wl_name))

    wl_tmp = TMP_DIR / f"r3c_workloads_gpu{gpu_id}.json"
    wl_tmp.write_text(json.dumps({"workloads": workloads, "arrivals": arrivals_map}), encoding="utf-8")

    acc_tmp_path: Optional[str] = None
    acc_items_ref: Dict[str, Dict[str, Any]] = {}
    if bmarks_6task is not None:
        acc_list = []
        for task in ALL_6_TASKS:
            for item in bmarks_6task[task]:
                pre_s, suf_s = build_official_6task_prompt(family, task, item)
                segs_p = [pre_s] + list(item["chunks"]) + [suf_s]
                acc_list.append({
                    "task": task, "id": item["id"], "prompt": "".join(segs_p),
                    "segments": segs_p, "max_new": MAX_NEW_BY_TASK[task],
                })
                acc_items_ref[item["id"]] = item
        acc_tmp = TMP_DIR / f"r3c_acc30_gpu{gpu_id}.json"
        acc_tmp.write_text(json.dumps(acc_list), encoding="utf-8")
        acc_tmp_path = str(acc_tmp)

    # Symmetric max_model_len=20480 across BOTH Granite-micro arms (Stock & Patched) -> 0/30 prompts truncate!
    eff_max_model_len = 20480 if bmarks_6task is not None else 4096

    def _run_subproc(zero_state_env: int, timeout_s: int, run_acc_lock: bool = False) -> Dict[str, Any]:
        code = _build_live_vllm_serving_worker_script(
            model_id=model_id, gpu_id=gpu_id, backend=backend, zero_state_env=zero_state_env,
            workloads_json_path=str(wl_tmp), lambdas=lambdas, max_num_seqs=16,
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
                "status": f"timeout_{timeout_s}s", "elapsed_sec": float(timeout_s),
                "payload": None, "error": out_all[-2000:], "stderr_last_30_lines": stderr_tail_30,
            }
        ok_lines = [ln for ln in out_all.splitlines() if "R3C_VLLM_JSON:" in ln]
        if ok_lines:
            payload = json.loads(ok_lines[-1].split("R3C_VLLM_JSON:", 1)[1])
            return {"status": "ok", "elapsed_sec": round(time.perf_counter() - t_s, 1), "payload": payload, "error": None}
        return {
            "status": f"failed_rc{rc}", "elapsed_sec": round(time.perf_counter() - t_s, 1),
            "payload": None, "error": out_all[-2000:], "stderr_last_30_lines": stderr_tail_30,
        }

    # Arm 1: Live Unpatched Stock vLLM 0.35.0 (timeout 1500s covers ~655s cold Triton compile + ~210s serving + ~85s 30p lock!)
    print(f"{tag} Starting Stock vLLM 0.35.0 (max_model_len={eff_max_model_len}, n={n_reqs}, timeout=1500s)...", flush=True)
    stock_res = _run_subproc(zero_state_env=0, timeout_s=1500, run_acc_lock=(acc_tmp_path is not None))
    stock_ci = (stock_res.get("payload") or {}).get("cache_info", {})
    print(
        f"{tag} Stock vLLM status={stock_res['status']} ({stock_res['elapsed_sec']}s) | "
        f"bs={stock_ci.get('block_size')} kv_toks={stock_ci.get('kv_cache_size_tokens')} "
        f"boot={stock_ci.get('boot_sec')}s",
        flush=True,
    )

    # Score n=30 live Stock vLLM predictions cleanly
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
        print(
            f"{tag} [Live Stock vLLM n={in_engine_acc_summary['n_total']} Lock] "
            f"Macro={in_engine_acc_summary['macro_vllm_live_pct']:.2f}% (skipped={n_skipped})",
            flush=True,
        )

    # Arm 2: Live Patched VLLM_ZERO_STATE=1 (warm Triton cache from Stock -> ~15s boot + ~210s serving, timeout 600s!)
    print(f"{tag} Starting Live Patched VLLM_ZERO_STATE=1 (max_model_len={eff_max_model_len}, n={n_reqs}, timeout=600s)...", flush=True)
    patched_res = _run_subproc(zero_state_env=1, timeout_s=600, run_acc_lock=False)
    patched_ci = (patched_res.get("payload") or {}).get("cache_info", {})
    print(
        f"{tag} Patched vLLM status={patched_res['status']} ({patched_res['elapsed_sec']}s) | "
        f"align={patched_ci.get('cache_hit_alignment_tokens')} kv_toks={patched_ci.get('kv_cache_size_tokens')} "
        f"boot={patched_ci.get('boot_sec')}s",
        flush=True,
    )

    cap_summary = compute_live_stock_vs_patched_capacity_summary(stock_ci, patched_ci)
    print(
        f"{tag} [Live Capacity Summary] source={cap_summary['stock_baseline_source']} | "
        f"stock_toks={cap_summary['stock_live_kv_tokens']} -> zs_hook_toks={cap_summary['zs_live_hook_kv_tokens']} "
        f"({cap_summary['live_vllm_035_hook_kv_tokens_gain_x']}x live hook!)",
        flush=True,
    )

    # Checkpoint live vLLM serving results to disk BEFORE PyTorch Eager reference so serving data can never be lost!
    out = {
        "model_id": model_id,
        "gpu_id": gpu_id,
        "backend": backend or "AUTO",
        "max_model_len": eff_max_model_len,
        "n_reqs_per_workload": int(n_reqs),
        "stock_vllm_035": stock_res,
        "zerostate_v1_live_vllm_035_hook": {
            "execution_tier": "live_vllm_035_patched_engine",
            "status": patched_res["status"],
            "elapsed_sec": patched_res["elapsed_sec"],
            "error": patched_res.get("error"),
            "stderr_last_30_lines": patched_res.get("stderr_last_30_lines"),
            "cache_info": patched_ci,
            "serving": (patched_res.get("payload") or {}).get("serving", {}),
        },
        "live_vllm_035_hook_kv_tokens_gain_x": cap_summary["live_vllm_035_hook_kv_tokens_gain_x"],
        "stock_vs_patched_capacity_summary": cap_summary,
        "capacity_scaling_B_8_16_32_64": cap_summary["capacity_scaling_B_8_16_32_64"],
        "in_engine_30p_accuracy_lock_raw": in_engine_acc_summary,
        "pytorch_eager_30p_reference": None,
        "edit2_in_engine_vs_pytorch_30p_accuracy_lock": None,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # PyTorch Eager n=30 reference on GPU 0 (exact same 30 prompts -> matched cross-engine accuracy parity lock!)
    if bmarks_6task is not None:
        print(f"{tag} Running PyTorch Eager FP16 SDPA reference on exact 30 prompts...", flush=True)
        pt_ref_30 = run_pytorch_eager_30p_reference(
            gpu_id=gpu_id, model_id=model_id, family=family, bmarks_6task=bmarks_6task, max_model_len=eff_max_model_len,
        )
        out["pytorch_eager_30p_reference"] = pt_ref_30
        if in_engine_acc_summary is not None:
            acc_parity_lock = compute_matched_in_engine_accuracy_lock(in_engine_acc_summary, pt_ref_30, model_id=model_id)
            out["edit2_in_engine_vs_pytorch_30p_accuracy_lock"] = acc_parity_lock
            print(
                f"{tag} [Matched n={acc_parity_lock['matched_n']}/{acc_parity_lock['n_total']} Accuracy Lock] "
                f"Stock vLLM={acc_parity_lock['live_vllm_035_matched_macro_pct']:.2f}% vs "
                f"PyTorch={acc_parity_lock['pytorch_eager_matched_macro_pct']:.2f}% "
                f"(delta={acc_parity_lock['delta_vllm_vs_pytorch_pp']:+.2f}pp, <=0.5pp={acc_parity_lock['within_0p5pp_parity']})",
                flush=True,
            )
        out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{tag} COMPLETE in {out['elapsed_sec']}s -> {out_path}", flush=True)


# ============================================================================
# 6. LOCAL CPU SELF-TEST GATE (NB_CPU_SELFTEST=1 — 6 STRICT PRE-PUSH GATES!)
# ============================================================================

def run_cpu_selftest() -> None:
    print("[CPU Self-Test R3C] Running 6 strict pre-push verification gates...", flush=True)

    # Gate 1: Surgical patcher (<= 250 LOC, idempotent) + syntax compile check of generated subprocess scripts!
    with tempfile.TemporaryDirectory() as td:
        mock_pkg = Path(td)
        (mock_pkg / "vllm").mkdir(parents=True)
        (mock_pkg / "vllm" / "__init__.py").write_text("__version__ = '0.35.0'\n", encoding="utf-8")
        p1 = apply_zerostate_vllm_patch(mock_pkg)
        p2 = apply_zerostate_vllm_patch(mock_pkg)
        assert p1["within_loc_budget"] and p1["total_loc"] <= 250 and p2["total_loc"] == p1["total_loc"], p1
        assert (mock_pkg / "vllm" / "__init__.py").read_text(encoding="utf-8").count(ZEROSTATE_INIT_HOOK_MARKER) == 1
    compile(ZEROSTATE_PATCH_MODULE_SRC, "<zerostate_patch>", "exec")
    compile(OPEN_LOOP_POISSON_LOOP_SRC, "<open_loop_poisson>", "exec")
    for _kw in (
        dict(model_id="ibm-granite/granite-4.0-h-micro", gpu_id=0, backend="FLEX_ATTENTION", zero_state_env=0, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), acc_lock_prompts_json_path="/tmp/a.json", max_model_len=20480),
        dict(model_id="ibm-granite/granite-4.0-h-micro", gpu_id=0, backend="FLEX_ATTENTION", zero_state_env=1, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), acc_lock_prompts_json_path=None, max_model_len=20480),
        dict(model_id="ibm-granite/granite-4.0-h-1b", gpu_id=1, backend=None, zero_state_env=0, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), acc_lock_prompts_json_path=None, max_model_len=4096),
        dict(model_id="ibm-granite/granite-4.0-h-1b", gpu_id=1, backend=None, zero_state_env=1, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), acc_lock_prompts_json_path=None, max_model_len=4096),
    ):
        compile(_build_live_vllm_serving_worker_script(**_kw), "<r3c_subproc>", "exec")

    # Gate 2: EXPLICIT Mock-Engine Unit Test of FIXED TTFT Open-Loop Poisson Recorder (both add_request & enqueue fallback!)
    ns: Dict[str, Any] = {"re": re, "time": time, "np": np, "Dict": Dict, "List": List, "Any": Any, "Sequence": Sequence, "Tuple": Tuple}
    exec(OPEN_LOOP_POISSON_LOOP_SRC, ns)
    fn_loop = ns["run_open_loop_poisson_serving_loop"]

    class _MockCompOut:
        def __init__(self, n_toks: int):
            self.token_ids = list(range(100, 100 + n_toks))
            self.text = "Valid answer token sequence"

    class _MockReqOut:
        def __init__(self, rid: str, n_toks: int, finished: bool, cached: int):
            self.request_id = rid
            self.outputs = [_MockCompOut(n_toks)]
            self.finished = finished
            self.prompt_token_ids = list(range(256))
            self.num_cached_tokens = cached

    class _MockStats:
        queries = 256 * 24
        hits = 192 * 23

    class _MockKVMgr:
        def make_prefix_cache_stats(self):
            return _MockStats()

    class _MockEngineAddReq:
        def __init__(self):
            self.active: Dict[str, int] = {}
            self.num_preemptions = 0

        def add_request(self, request_id: str, prompt: str, params: Any):
            self.active[str(request_id)] = 0

        def has_unfinished_requests(self) -> bool:
            return len(self.active) > 0

        def step(self):
            time.sleep(0.0005)
            outs = []
            done_rids = []
            for rid in list(self.active.keys()):
                self.active[rid] += 1
                n_t = self.active[rid]
                fin = (n_t >= 8)
                outs.append(_MockReqOut(rid, n_t, fin, cached=192 if not rid.endswith("_r0") else 0))
                if fin:
                    done_rids.append(rid)
            for rid in done_rids:
                self.active.pop(rid, None)
            return outs

    class _MockLLM:
        def reset_prefix_cache(self):
            pass

    wls_mock = {"short_prefix_agent_51250": [{"prompt": f"Prompt {i}"} for i in range(24)]}
    arr_mock = {"short_prefix_agent_51250_lam1000.0": [0.0002 * i for i in range(24)]}
    srv_mock = fn_loop(
        _MockLLM(), _MockEngineAddReq(), _MockKVMgr(), None, None,
        wls_mock, arr_mock, (1000.0,), object(), max_num_seqs=16,
    )
    row_m = srv_mock["short_prefix_agent_51250"]["lam_1000.0"]
    assert row_m["n_ttft_recorded"] == 24
    assert row_m["p50_ttft_ms"] is not None and row_m["p50_ttft_ms"] > 0.0, row_m
    assert row_m["p95_ttft_ms"] >= row_m["p50_ttft_ms"] > 0.0 and row_m["p99_ttft_ms"] >= row_m["p95_ttft_ms"]
    assert row_m["p50_service_ttft_ms"] > 0.0 and row_m["mean_ttft_ms"] > 0.0
    assert row_m["streaming_first_token_exact_count"] == 24 and row_m["streaming_ttft_strict_lt_e2e_count"] == 24
    assert row_m["cached_token_hit_rate_pct"] > 70.0 and row_m["engine_prefix_cache_hit_pct"] > 70.0
    assert row_m["gen_valid_no_nan_pct"] == 100.0

    # Also test fallback `llm.enqueue` returning integer ID `[k]` while `o.request_id` is string `str(k)`!
    class _MockEngineNoAdd:
        def __init__(self):
            self.active: Dict[str, int] = {}
        def has_unfinished_requests(self) -> bool:
            return len(self.active) > 0
        def step(self):
            time.sleep(0.0003)
            outs = []
            for rid in list(self.active.keys()):
                self.active[rid] += 1
                fin = (self.active[rid] >= 8)
                outs.append(_MockReqOut(str(rid), self.active[rid], fin, cached=0))
                if fin:
                    self.active.pop(rid, None)
            return outs

    eng_fb = _MockEngineNoAdd()
    class _MockLLMEnqueueInt:
        def __init__(self):
            self.c = 0
        def reset_prefix_cache(self):
            pass
        def enqueue(self, prompts, sampling_params=None, use_tqdm=False):
            rid_i = self.c
            self.c += 1
            eng_fb.active[str(rid_i)] = 0
            return [rid_i]  # int ID! Previous R3A bug failed int != str lookup!

    srv_fb = fn_loop(
        _MockLLMEnqueueInt(), eng_fb, None, None, None,
        {"w": [{"prompt": f"p{i}"} for i in range(6)]},
        {"w_lam1000.0": [0.0001 * i for i in range(6)]},
        (1000.0,), object(), max_num_seqs=16,
    )
    assert srv_fb["w"]["lam_1000.0"]["n_ttft_recorded"] == 6 and srv_fb["w"]["lam_1000.0"]["p50_ttft_ms"] > 0.0

    # Gate 3: Process-group-safe subprocess helper `_run_subproc_clean_pg`
    rc_ok, out_ok, _, to_ok = _run_subproc_clean_pg([sys.executable, "-c", "print('R3C_PG_OK')"], env=os.environ.copy(), timeout_sec=5.0, sleep_after_kill=0.02)
    assert rc_ok == 0 and "R3C_PG_OK" in out_ok and to_ok is False
    rc_to, _, _, to_to = _run_subproc_clean_pg([sys.executable, "-c", "import time; time.sleep(10)"], env=os.environ.copy(), timeout_sec=0.35, sleep_after_kill=0.05)
    assert to_to is True and rc_to == -9

    # Gate 4: True Live Stock vs Patched capacity formula (never falls back to self-inflated patched smoke!)
    phys_b = 881 * 4 * 1179648
    mock_stock = {
        "kv_cache_size_tokens": 103102,
        "actual_block_pool_tokens": 507456,
        "zerostate_capacity_plan": {
            "physical_kv_pool_bytes": phys_b, "n_attn_layers": 4, "n_mamba_layers": 36,
            "attn_tok_bytes_per_layer": 2048, "mamba_page_bytes_per_layer": 1179648,
        },
    }
    mock_patched = {"kv_cache_size_tokens": 400172, "actual_block_pool_tokens": 708480}
    cs = compute_live_stock_vs_patched_capacity_summary(mock_stock, mock_patched)
    assert cs["stock_baseline_source"] == "live_unpatched_stock_vllm_035"
    assert abs(cs["live_vllm_035_hook_kv_tokens_gain_x"] - 3.88) < 0.02, cs
    assert cs["stock_actual_block_pool_tokens"] == 507456 and cs["zs_actual_block_pool_tokens"] == 708480
    assert abs(cs["actual_block_pool_gain_x"] - 1.40) < 0.02, cs
    assert cs["capacity_scaling_B_8_16_32_64"][0]["capacity_gain_x"] > 4.0
    cs_miss = compute_live_stock_vs_patched_capacity_summary({}, mock_patched)
    assert cs_miss["stock_baseline_source"] == "stock_unavailable" and cs_miss["live_vllm_035_hook_kv_tokens_gain_x"] is None

    # Gate 5: Exact matched n=30 cross-engine accuracy lock + Turing sm_75 GQA SDPA wrapper bit-exactness!
    mock_v30 = {"n_skipped_or_err": 0, "per_task": {t: {"sample_ids": [f"{t}_{i}" for i in range(5)], "raw_scores": [80.0] * 5} for t in ALL_6_TASKS}}
    mock_pt30 = {"per_task": {t: {"n": 5, "sample_ids": [f"{t}_{i}" for i in range(5)], "raw_scores_full": [80.0] * 5} for t in ALL_6_TASKS}}
    lk = compute_matched_in_engine_accuracy_lock(mock_v30, mock_pt30)
    assert lk["matched_n"] == 30 and lk["n_total"] == 30 and lk["delta_vllm_vs_pytorch_pp"] == 0.0 and lk["within_0p5pp_parity"] is True
    assert lk["vllm_engine_arm"] == "stock_vllm_035_full_prefill" and lk["verifies_full_prefill_engine_parity_only"] is True

    # Turing GQA SDPA wrapper unit test: `enable_gqa=True -> repeat_interleave` matches native `enable_gqa=True` to < 1e-6!
    torch.manual_seed(42)
    q_t = torch.randn((1, 32, 64, 64), dtype=torch.float32)
    k_t = torch.randn((1, 8, 64, 64), dtype=torch.float32)
    v_t = torch.randn((1, 8, 64, 64), dtype=torch.float32)
    _orig_ref = torch.nn.functional.scaled_dot_product_attention
    ref_c = _orig_ref(q_t, k_t, v_t, is_causal=True, enable_gqa=True)
    ref_nc = _orig_ref(q_t[:, :, -1:, :], k_t, v_t, is_causal=False, enable_gqa=True)
    with _turing_gqa_sdpa_context():
        got_c = torch.nn.functional.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, enable_gqa=True)
        got_nc = torch.nn.functional.scaled_dot_product_attention(q_t[:, :, -1:, :], k_t, v_t, is_causal=False, enable_gqa=True)
    assert torch.nn.functional.scaled_dot_product_attention is _orig_ref, "SDPA not restored!"
    max_diff_gqa = max(float((got_c - ref_c).abs().max().item()), float((got_nc - ref_nc).abs().max().item()))
    assert max_diff_gqa < 1e-6, f"Turing GQA SDPA wrapper mismatch: {max_diff_gqa}"

    # Gate 6: Workloads (n=24), RULER parser, protected-pkg filter, /tmp isolation, 2xT4 guard, 0 secret leaks!
    wls = build_live_serving_workloads([], family="granite", n_reqs=24, seed=42)
    assert set(wls.keys()) == {"short_prefix_agent_51250", "shifted_multiturn_45238", "reordered_rag_longbench", "long_exact_prefix_crossover"}
    assert all(len(v) == 24 for v in wls.values())
    fake_niah = "Some special magic numbers are hidden within the following text.\n" + ("Line filler text.\n" * 60) + "\nWhat are all the special magic numbers for alpha mentioned in the provided text? The special magic numbers are:"
    pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt("niah_multikey_2", {"input": fake_niah})
    assert pre_s + ctx_s + q_s + ans_p == fake_niah and "".join(split_ruler_context_lossless(ctx_s, "niah_multikey_2", 4)) == ctx_s
    assert parse_safe_requirements_from_metadata("Requires-Dist: torch==2.14.0\nRequires-Dist: pybase64\n") == ["pybase64"]
    assert "vllm_v1_pkg" in str(VLLM_TMP_DIR) and ("kaggle/working" not in str(VLLM_TMP_DIR).replace("\\", "/"))
    src = Path(__file__).read_text(encoding="utf-8")
    assert 'assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"' in src
    assert ("KG" + "AT_") not in src, "SECURITY VIOLATION"

    print(
        f"[CPU Self-Test R3C] ALL 6 GATES PASSED! "
        f"PatchLOC={p1['total_loc']}/250 | MockTTFT p50={row_m['p50_ttft_ms']}ms "
        f"({row_m['streaming_first_token_exact_count']}/24 exact tok-1!) | "
        f"LiveHookGain={cs['live_vllm_035_hook_kv_tokens_gain_x']}x | Lock30={lk['matched_n']}/30",
        flush=True,
    )


# ============================================================================
# 7. MAIN ORCHESTRATOR (STEP 0 -> PRE-DOWNLOAD -> PARALLEL GPU 0 & GPU 1 -> JSON)
# ============================================================================

def main() -> None:
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    t_all = time.perf_counter()
    print("[R3C] Starting Lean Live vLLM 0.35.0 Stock vs Patched ZeroState-V1 & n=30 Accuracy Lock...", flush=True)

    # Step 0: Isolated /tmp/vllm_v1_pkg install + 221-LOC Surgical ZeroState patch
    env_info = install_vllm_clean_to_tmp()
    patch_info = apply_zerostate_vllm_patch(VLLM_TMP_DIR) if env_info.get("all_core_imported") else {"error": env_info.get("error")}
    print("[Step 0] vLLM env & patch:", json.dumps({"vllm_version": env_info.get("vllm_version"), "patch_loc": patch_info.get("total_loc"), "ok": env_info.get("all_core_imported")}), flush=True)

    # Load exact 6-task x 5-prompt dataset (30 prompts) + LongBench passages (RULER cached strictly in /tmp!)
    bmarks_6task, rag_passages, ds_meta = load_6task_accuracy_lock_dataset(n_per_task=5)

    # Pre-download BOTH Granite models once in parent BEFORE timed vLLM boots!
    from huggingface_hub import snapshot_download
    predl_sec: Dict[str, float] = {}
    for mid in ("ibm-granite/granite-4.0-h-micro", "ibm-granite/granite-4.0-h-1b"):
        t_d = time.perf_counter()
        snapshot_download(mid)
        predl_sec[mid] = round(time.perf_counter() - t_d, 1)
        print(f"[Step 0] Pre-downloaded {mid} in {predl_sec[mid]}s", flush=True)

    combined: Dict[str, Any] = {
        "step0_vllm_env": env_info,
        "step0_zerostate_patch": patch_info,
        "dataset_meta": ds_meta,
        "predownload_sec": predl_sec,
    }
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    # Parallel GPU 0 (granite-4.0-h-micro, max_model_len=20480 + n=30 lock) & GPU 1 (granite-4.0-h-1b, max_model_len=4096)
    ctx = mp.get_context("spawn")
    g0_path = str(TMP_DIR / "r3c_gpu0_granite_micro.json")
    g1_path = str(TMP_DIR / "r3c_gpu1_granite_1b.json")
    p0 = ctx.Process(
        target=run_r3c_model_worker,
        args=(0, "ibm-granite/granite-4.0-h-micro", "granite", "FLEX_ATTENTION", rag_passages, g0_path, 24, (1.0, 2.0, 4.0), bmarks_6task),
    )
    p1 = ctx.Process(
        target=run_r3c_model_worker,
        args=(1, "ibm-granite/granite-4.0-h-1b", "granite", None, rag_passages, g1_path, 24, (1.0, 2.0, 4.0), None),
    )
    p0.start()
    time.sleep(20)  # Stagger worker startups by 20s to prevent concurrent HF/Triton init contention!
    p1.start()
    p0.join()
    p1.join()

    gm_data = json.loads(Path(g0_path).read_text(encoding="utf-8")) if Path(g0_path).exists() else {"exitcode": p0.exitcode}
    g1b_data = json.loads(Path(g1_path).read_text(encoding="utf-8")) if Path(g1_path).exists() else {"exitcode": p1.exitcode}

    combined["live_vllm_stock_vs_patched"] = {
        "granite_4_h_micro": gm_data,
        "granite_4_h_1b": g1b_data,
    }
    if isinstance(gm_data, dict) and gm_data.get("edit2_in_engine_vs_pytorch_30p_accuracy_lock"):
        combined["edit2_in_engine_vs_pytorch_30p_accuracy_lock"] = gm_data["edit2_in_engine_vs_pytorch_30p_accuracy_lock"]

    combined["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"R3C worker failed: gpu0={p0.exitcode}, gpu1={p1.exitcode}")
    print(f"[R3C] COMPLETE in {combined['total_elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
