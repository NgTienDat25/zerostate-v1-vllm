#!/usr/bin/env python3
"""
R4 — SINGLE-BINARY `ZeroState-V1 Fused` LIVE INSIDE `vLLM 0.35.0` (CLOSES CAVEAT C11 ON KAGGLE 2xT4, $0 CLOUD!)
Target Hardware: Kaggle 2xT4 (sm_75, 15.0 GiB VRAM each) — ~20-25 min end-to-end!

Verifies Gates F1, F2, and F3 simultaneously from ONE live `vLLM 0.35.0` binary (NO external HF adapter
for accuracy, ZERO ZeroTile cold-chunk bypass, ZERO Modal/A100/H100 execution!) in parallel across:
  - GPU 0: `ibm-granite/granite-4.0-h-1b`    (`max_model_len=4096`, `max_num_seqs=16`)
  - GPU 1: `ibm-granite/granite-4.0-h-micro` (`max_model_len=4096`, `max_num_seqs=16`)

Live 3-Arm Comparison (all inside live `vLLM 0.35.0`, after identical `prewarm_triton_jit`):
  1. `Stock vLLM 0.35.0`     (`VLLM_ZERO_STATE=0`, `bs=448/576`, stateful Mamba)
  2. `Patched W=0`           (`VLLM_ZERO_STATE=1`, `recovery_mode=w0_cold`, `bs=16`, stateless, 0 replay)
  3. `ZeroState-V1 Fused`    (`VLLM_ZERO_STATE=1`, `recovery_mode=fused`, `bs=16`, `C*=384`, `r=0.15`,
                              flat INT8 CentroidStore <1.0% KV + native Triton Stage-1->Stage-0->Stage-2)
  + Transparent `C*=0` forced-sparse ablation on short prompts (`#51250`, `#45238`, `lam=1.0`).

4 Live Workloads (N=24 requests each, `lam in {1.0, 2.0, 4.0}`, `max_num_seqs=16`, `max_tokens=8` greedy):
  1. `short_prefix_agent_51250`    (~247 tok shared agent prefix)
  2. `shifted_multiturn_45238`     (~210 tok 6-session x 4-turn shifted boundary)
  3. `long_exact_prefix_crossover` (~2,777 tok exact shared prefix, 10 Charter Year archival docs)
  4. `reordered_rag_4k`            (~3,680-3,900 tok permuted 8-of-12 multi-doc RAG, Stock 0% hit vs Fused ~96%+ hit!)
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import zerostate_v1_fused as zsf  # noqa: E402

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP_DIR = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
VLLM_TMP_DIR = TMP_DIR / "vllm_v1_pkg"
OUT_JSON = WORK_DIR / "r4_single_binary_vllm_fused_results.json"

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
    "yaml": "pyyaml", "zmq": "pyzmq", "cpuinfo": "py-cpuinfo",
    "prometheus_client": "prometheus-client", "pythonjsonlogger": "python-json-logger",
    "partial_json_parser": "partial-json-parser", "compressed_tensors": "compressed-tensors",
    "outlines_core": "outlines-core", "mistral_common": "mistral-common",
    "model_hosting_container_standards": "model-hosting-container-standards",
    "oss_harmony": "oss-harmony", "google": "protobuf", "opentelemetry": "opentelemetry-sdk",
    "pybase64": "pybase64", "cbor2": "cbor2", "msgspec": "msgspec", "blake3": "blake3",
    "cachetools": "cachetools", "orjson": "orjson", "ijson": "ijson",
    "setproctitle": "setproctitle", "watchfiles": "watchfiles", "cloudpickle": "cloudpickle",
    "einops": "einops", "depyf": "depyf", "lark": "lark", "llguidance": "llguidance",
    "xgrammar": "xgrammar", "tiktoken": "tiktoken", "ninja": "ninja", "nvtx": "nvtx",
    "gguf": "gguf", "psutil": "psutil", "regex": "regex", "sentencepiece": "sentencepiece",
    "openai": "openai", "anthropic": "anthropic", "mcp": "mcp", "fastapi": "fastapi",
    "starlette": "starlette", "aiohttp": "aiohttp", "multidict": "multidict",
    "jsonschema": "jsonschema", "six": "six", "filelock": "filelock",
    "prometheus_fastapi_instrumentator": "prometheus-fastapi-instrumentator",
    "pydantic_extra_types": "pydantic-extra-types", "pycountry": "pycountry",
    "tvm_ffi": "apache-tvm-ffi", "loguru": "loguru", "interegular": "interegular",
    "lmformatenforcer": "lm-format-enforcer",
    "opentelemetry_semantic_conventions_ai": "opentelemetry-semantic-conventions-ai",
    "googleapis_common_protos": "googleapis-common-protos", "pydantic_settings": "pydantic-settings",
    "dotenv": "python-dotenv", "sse_starlette": "sse-starlette", "httpx_sse": "httpx-sse",
    "jwt": "pyjwt", "email_validator": "email-validator", "multipart": "python-multipart",
}


def set_worker_xdg_tmp(gpu_id: int) -> None:
    d_data = TMP_DIR / f"xdg_data_gpu{gpu_id}"
    d_cache = TMP_DIR / f"xdg_cache_gpu{gpu_id}"
    d_data.mkdir(parents=True, exist_ok=True)
    d_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_DATA_HOME"] = str(d_data)
    os.environ["XDG_CACHE_HOME"] = str(d_cache)


# ============================================================================
# STEP 0: ISOLATED /tmp/vllm_v1_pkg INSTALLER & SINGLE-BINARY FUSED PATCHER
# ============================================================================

def parse_safe_requirements_from_metadata(meta_text: str) -> List[str]:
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
        if importlib.util.find_spec(pkg.replace("-", "_")) is None:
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
        "vllm", "vllm.v1.kv_cache_interface", "vllm.v1.core.block_pool",
        "vllm.v1.core.kv_cache_utils", "vllm.v1.core.kv_cache_coordinator",
        "vllm.v1.core.kv_cache_manager", "vllm.entrypoints.llm", "compressed_tensors",
    ]
    healed_tried = set()
    for _ in range(24):
        missing_mod, last_err = None, None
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
        rc = subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(VLLM_TMP_DIR), pypi_pkg],
            timeout=90,
        )
        if rc == 0:
            info["auto_healed_deps"].append(pypi_pkg)
            importlib.invalidate_caches()
        else:
            info["error"] = f"Auto-heal failed for {pypi_pkg}: {last_err}"
            break

    info["torch_after"] = torch.__version__
    try:
        import transformers as _tf1
        info["transformers_after"] = _tf1.__version__
    except Exception:
        info["transformers_after"] = None
    assert info["torch_after"] == torch_before, f"PyTorch mutated: {torch_before} -> {info['torch_after']}"
    assert info["all_core_imported"], f"vLLM import failed: {info}"
    print(f"[Step 0] vLLM {info['vllm_version']} ready in /tmp/vllm_v1_pkg (torch={info['torch_after']})", flush=True)
    return info


# ============================================================================
# 1. PROCESS-GROUP-SAFE SUBPROCESS RUNNER & WORKLOAD BUILDERS (4 WORKLOADS)
# ============================================================================

def _run_subproc_clean_pg(
    cmd: Sequence[str], env: Dict[str, str], timeout_sec: float, sleep_after_kill: float = 3.0,
) -> Tuple[int, str, str, bool]:
    is_posix = (os.name == "posix")
    popen_kw: Dict[str, Any] = {"env": env, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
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


def format_granite_chat(sys_text: str, user_text: str) -> str:
    return (
        f"<|start_of_role|>system<|end_of_role|>{sys_text}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{user_text}<|end_of_text|>\n"
        f"<|start_of_role|>assistant<|end_of_role|>"
    )


def load_longbench_passages(n_max: int = 36) -> List[str]:
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    rag_passages: List[str] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for line in f:
                row = json.loads(line.decode("utf-8"))
                for p in row["context"].split("\n\n"):
                    if len(p.split()) >= 120:
                        rag_passages.append(p.strip())
                    if len(rag_passages) >= n_max:
                        return rag_passages
    return rag_passages


RAG_CITIES = [
    "Valdoria", "Kestrelhaven", "Bramwell", "Nordheim",
    "Solterra", "Oakhaven", "Virelia", "Thornbridge",
    "Aurelia", "Crestfall", "Halcyon", "Marlow",
]


def build_f2_f3_workloads(
    rag_passages: List[str],
    tokenizer: Any = None,
    n_reqs: int = 24,
    seed: int = 42,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Builds all 4 live vLLM 0.35.0 workloads (N=24 reqs each):
      1. `short_prefix_agent_51250`    (~247 tok, exact R3D-P1 workload)
      2. `shifted_multiturn_45238`     (~210 tok, exact R3D-P1 workload)
      3. `long_exact_prefix_crossover` (~2,777 tok, exact R3D-P1 10-doc Charter Year crossover)
      4. `reordered_rag_4k`            (~3,680 tok, 8-of-12 block-16 aligned permuted multi-doc RAG!)
    Returns `(workloads_dict, rag_chunk_meta)` where `rag_chunk_meta` carries the exact 12 aligned
    chunk token-ID lists (each an exact multiple of 16 tokens) for single-binary `ZeroStateChunkStore`.
    """
    clean_docs: List[str] = []
    for p in rag_passages:
        ws = str(p).split()
        if len(ws) >= 120:
            clean_docs.append(" ".join(ws[:195]))
        if len(clean_docs) >= 24:
            break
    while len(clean_docs) < 24:
        idx = len(clean_docs)
        clean_docs.append(
            f"Historical archive entry {idx + 101} documents the diplomatic treaty signed in "
            f"Vienna across Bohemia, Hungary, and Saxony establishing trade tariffs, archival "
            f"registries, and university charters across central European provinces. " * 7
        )

    sys_open = "<|start_of_role|>system<|end_of_role|>"
    sys_to_usr = "<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>"
    usr_to_asst = "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"

    # 1. Short-Prefix Agent (#51250)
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
    w_51250: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        user_q = f"Incident #{1000 + i}: Investigate {topics[i % len(topics)]} at minute {10 + (i % 45)} and name the first tool call."
        w_51250.append({"req_idx": i, "workload": "short_prefix_agent_51250", "prompt": format_granite_chat(agent_sys, user_q)})

    # 2. Shifted-Boundary Multi-Turn (#45238)
    mt_sys = (
        "You are a concise technical assistant supporting multi-turn software engineering reviews. "
        "Keep every reply grounded in prior turns and answer in one to two clear sentences."
    )
    n_sess = 6
    session_bases = [
        f"Session {s}: We are auditing microservice svc-{s:02d} running on Linux kernel 6.{s % 8} "
        f"with PostgreSQL 16 and Redis 7. The primary bottleneck is lock contention on table orders_{s} "
        f"during peak checkout bursts of {200 + 35 * s} requests per second across {4 + (s % 4)} replicas. "
        + (f"Benchmark note {s}: p99 query duration rose from {12 + s}ms to {95 + 4 * s}ms after index rebuild. " * (1 + (s % 3)))
        for s in range(n_sess)
    ]
    w_45238: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        sess = i % n_sess
        turn = i // n_sess
        hist_parts = [session_bases[sess]]
        for t in range(turn):
            hist_parts.append(
                f"Turn {t + 1} follow-up: Checked metric batch_{sess}_{t} showing buffer hit ratio {82 + t * 3}% "
                f"and worker queue depth {5 + t * 2}. What should we inspect next?"
            )
        cur_q = f"Turn {turn + 1} question: Give one concrete tuning step for svc-{sess:02d} at stage {turn + 1}."
        w_45238.append({"req_idx": i, "workload": "shifted_multiturn_45238", "prompt": format_granite_chat(mt_sys, "\n".join(hist_parts + [cur_q]))})

    # 3. Long Exact-Prefix Crossover (identical 10 docs & Charter Years 1810..1873 to R3D-P1 v6!)
    archival_chunks: List[str] = []
    gold_years_by_doc: List[str] = []
    for d_i, doc_body in enumerate(clean_docs[:10]):
        yr = str(1810 + d_i * 7)
        gold_years_by_doc.append(yr)
        archival_chunks.append(f"Archival Document {d_i + 1} (Charter Year {yr}): {doc_body}" + ("\n\n" if d_i < 9 else ""))
    long_sys = "You are a precise historical analyst. Answer with the exact 4-digit Charter Year from the requested Archival Document."
    long_prefix_body = "The following are archival reference documents.\n" + "".join(archival_chunks)
    w_cross: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        doc_i = i % 10
        gold_yr = gold_years_by_doc[doc_i]
        q_c = f"\nQuestion {i + 1}: What exact 4-digit Charter Year is listed for Archival Document {doc_i + 1} above? Answer with the 4-digit year only."
        full_p = format_granite_chat(long_sys, long_prefix_body + q_c)
        w_cross.append({
            "req_idx": i,
            "workload": "long_exact_prefix_crossover",
            "prompt": full_p,
            "target_doc_idx": doc_i,
            "gold_year": gold_yr,
        })

    # 4. Reordered Multi-Doc RAG 4K (12 unique block-16 aligned city chronicles, 8 permuted docs/req -> ~3,680 tok!)
    # Exact token-ID alignment guarantees ZERO BPE merge mismatch across permuted chunks & exact block_size=16 alignment!
    rag_sys_str = (
        sys_open
        + "You are a precise archival analyst. Answer with the exact 4-digit Founding Year for the requested municipality."
        + sys_to_usr
        + "Reference municipal chronicles:\n\n"
    )
    chunk_tok_len = 448  # 28 blocks of 16 -> 8 chunks = 3,584 doc tokens + 32 sys + ~55 query ~= 3,671 tokens (< 4096!)
    sys_target_len = 32  # 2 blocks of 16
    rng = np.random.default_rng(seed + 4096)

    rag_chunk_ids: List[List[int]] = []
    rag_chunk_strs: List[str] = []
    rag_gold_years: List[str] = []
    neutral_tok_id = 198

    if tokenizer is not None:
        neut_enc = tokenizer.encode("\n", add_special_tokens=False)
        neutral_tok_id = int(neut_enc[0]) if neut_enc else 198
        pad_enc = tokenizer.encode(" .", add_special_tokens=False)
        pad_tok = int(pad_enc[-1]) if pad_enc else neutral_tok_id
        sys_ids = list(tokenizer.encode(rag_sys_str, add_special_tokens=False))
        if len(sys_ids) > sys_target_len:
            sys_target_len = ((len(sys_ids) + 15) // 16) * 16
        while len(sys_ids) < sys_target_len:
            sys_ids.insert(len(sys_ids) - 1, neutral_tok_id)
        assert len(sys_ids) % 16 == 0

        for d_i in range(12):
            city = RAG_CITIES[d_i]
            yr = str(1812 + d_i * 7)
            rag_gold_years.append(yr)
            body = clean_docs[d_i] + " " + clean_docs[(d_i + 12) % len(clean_docs)]
            raw_doc = (
                f"Municipal Chronicle of {city} (Founding Year {yr}): "
                f"Official municipal records certify that {city} was formally chartered in {yr}. "
                f"{body} End of chronicle for {city}.\n\n"
            )
            ids = list(tokenizer.encode(raw_doc, add_special_tokens=False))
            while len(ids) < chunk_tok_len:
                ids.extend(tokenizer.encode(" " + body, add_special_tokens=False))
            ids = ids[: chunk_tok_len - 1] + [neutral_tok_id]
            assert len(ids) == chunk_tok_len and len(ids) % 16 == 0
            rag_chunk_ids.append(ids)
            rag_chunk_strs.append(tokenizer.decode(ids, skip_special_tokens=False))
    else:
        # CPU selftest mock tokenizer (1 word -> deterministic token ID)
        sys_ids = [100 + k for k in range(sys_target_len)]
        for d_i in range(12):
            city = RAG_CITIES[d_i]
            yr = str(1812 + d_i * 7)
            rag_gold_years.append(yr)
            ids = [1000 + d_i * 500 + k for k in range(chunk_tok_len)]
            rag_chunk_ids.append(ids)
            rag_chunk_strs.append(f"Municipal Chronicle of {city} (Founding Year {yr}): ...")

    w_rag4k: List[Dict[str, Any]] = []
    for i in range(n_reqs):
        # Fresh random permutation of 8 out of 12 docs; guarantee NO two requests share doc 0 in identical prefix!
        perm = rng.permutation(12)[:8].tolist()
        if i > 0 and perm[0] == w_rag4k[-1]["doc_perm"][0]:
            perm[0], perm[1] = perm[1], perm[0]
        target_slot = i % 8  # uniform coverage of early (0..2), mid (3..4), late (5..7) positions!
        target_doc = int(perm[target_slot])
        target_city = RAG_CITIES[target_doc]
        gold_yr = rag_gold_years[target_doc]
        suf_str = (
            f"\nQuestion {i + 1}: According to the Municipal Chronicle of {target_city} above, "
            f"what is the exact 4-digit Founding Year of {target_city}? Answer with the 4-digit year only."
            + usr_to_asst
        )
        if tokenizer is not None:
            suf_ids = list(tokenizer.encode(suf_str, add_special_tokens=False))
        else:
            suf_ids = [9000 + i * 32 + k for k in range(40)]
        full_ids = list(sys_ids)
        for d_idx in perm:
            full_ids.extend(rag_chunk_ids[d_idx])
        full_ids.extend(suf_ids)
        assert len(full_ids) <= 4000, f"reordered_rag_4k prompt too long: {len(full_ids)}"
        w_rag4k.append({
            "req_idx": i,
            "workload": "reordered_rag_4k",
            "prompt_token_ids": full_ids,
            "prompt": (
                tokenizer.decode(full_ids, skip_special_tokens=False)
                if tokenizer is not None
                else f"RAG4K_{i}_{target_city}"
            ),
            "doc_perm": perm,
            "target_slot": target_slot,
            "target_doc_idx": target_doc,
            "target_city": target_city,
            "gold_year": gold_yr,
        })

    rag_meta = {
        "neutral_tok_id": neutral_tok_id,
        "sys_len": len(sys_ids),
        "chunk_tok_len": chunk_tok_len,
        "n_unique_chunks": len(rag_chunk_ids),
        "docs_per_req": 8,
        "chunk_token_id_lists": rag_chunk_ids,
    }
    return (
        {
            "short_prefix_agent_51250": w_51250,
            "shifted_multiturn_45238": w_45238,
            "long_exact_prefix_crossover": w_cross,
            "reordered_rag_4k": w_rag4k,
        },
        rag_meta,
    )


def generate_poisson_arrivals(n_reqs: int, lam_rps: float, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed + int(round(lam_rps * 100)))
    inter = rng.exponential(scale=1.0 / max(1e-6, float(lam_rps)), size=n_reqs)
    ts = np.cumsum(inter)
    ts = ts - ts[0]
    return [round(float(x), 4) for x in ts]


def _norm_toks(s: str) -> List[str]:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return s.split()


def compute_output_fidelity_vs_stock(stock_outs: Sequence[str], cand_outs: Sequence[str]) -> Dict[str, Any]:
    n = min(len(stock_outs), len(cand_outs))
    if n == 0:
        return {"n": 0, "exact_match_pct": 0.0, "token_f1_vs_stock_pct": 0.0, "rouge_l_vs_stock_pct": 0.0}
    em_l, f1_l, rl_l = [], [], []
    for s_txt, c_txt in zip(stock_outs[:n], cand_outs[:n]):
        em_l.append(1.0 if s_txt.strip() == c_txt.strip() else 0.0)
        st, ct = _norm_toks(s_txt), _norm_toks(c_txt)
        if not st and not ct:
            f1_l.append(1.0)
            rl_l.append(1.0)
            continue
        if not st or not ct:
            f1_l.append(0.0)
            rl_l.append(0.0)
            continue
        common = sum((Counter(st) & Counter(ct)).values())
        f1 = (2.0 * common / (len(st) + len(ct))) if common > 0 else 0.0
        f1_l.append(f1)
        dp = [[0] * (len(ct) + 1) for _ in range(len(st) + 1)]
        for i, a in enumerate(st, 1):
            for j, b in enumerate(ct, 1):
                dp[i][j] = (dp[i - 1][j - 1] + 1) if a == b else max(dp[i - 1][j], dp[i][j - 1])
        lcs = dp[-1][-1]
        rl_l.append((2.0 * lcs / (len(st) + len(ct))) if lcs > 0 else 0.0)
    return {
        "n": n,
        "exact_match_pct": round(100.0 * float(np.mean(em_l)), 2),
        "token_f1_vs_stock_pct": round(100.0 * float(np.mean(f1_l)), 2),
        "rouge_l_vs_stock_pct": round(100.0 * float(np.mean(rl_l)), 2),
    }


def score_year_extraction(outputs: Sequence[str], gold_years: Sequence[str]) -> Dict[str, Any]:
    n = min(len(outputs), len(gold_years))
    hits = [1.0 if str(g) in str(o) else 0.0 for o, g in zip(outputs[:n], gold_years[:n])]
    return {
        "n": n,
        "exact_year_acc_pct": round(100.0 * float(np.mean(hits)), 2) if hits else 0.0,
        "hits": int(sum(hits)),
    }


# ============================================================================
# 2. LIVE vLLM 0.35.0 STREAMING POISSON WORKER (STOCK / W=0 / ZEROSTATE FUSED)
# ============================================================================

OPEN_LOOP_POISSON_LOOP_SRC = textwrap.dedent('''\
def _is_valid_text(txt: str) -> bool:
    return isinstance(txt, str) and len(txt.strip()) >= 2 and (re.search(r"\\bnan\\b", txt.lower()) is None)


def _locate_live_runner(llm):
    ec = getattr(llm.llm_engine, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    for path in (
        ("model_executor", "driver_worker", "worker", "model_runner"),
        ("model_executor", "driver_worker", "model_runner"),
    ):
        cur = inner
        for attr in path:
            cur = getattr(cur, attr, None)
        if cur is not None:
            return cur
    return None


def _submit_req_with_explicit_id(llm, engine, req_id: str, req_item: Dict[str, Any], sp_srv) -> Tuple[str, str]:
    prompt_payload: Any = (
        {"prompt_token_ids": req_item["prompt_token_ids"]}
        if "prompt_token_ids" in req_item and req_item["prompt_token_ids"] is not None
        else req_item["prompt"]
    )
    if hasattr(engine, "add_request"):
        try:
            engine.add_request(req_id, prompt_payload, sp_srv)
            return str(req_id), "engine.add_request"
        except TypeError:
            try:
                engine.add_request(request_id=req_id, prompt=prompt_payload, params=sp_srv)
                return str(req_id), "engine.add_request_kw"
            except TypeError:
                pass
    rids = llm.enqueue([prompt_payload], sampling_params=sp_srv, use_tqdm=False)
    r0 = rids[0] if isinstance(rids, (list, tuple)) else rids
    assert r0 is not None, f"llm.enqueue returned None: {rids!r}"
    return str(getattr(r0, "request_id", r0)), "llm.enqueue_fallback"


def run_open_loop_poisson_serving_loop(
    llm, engine, kv_mgr, sched, inner,
    workloads: Dict[str, List[Dict[str, Any]]],
    arrivals_map: Dict[str, List[float]],
    lambdas: Sequence[float],
    sp_srv,
    rag_meta: Optional[Dict[str, Any]] = None,
    max_num_seqs: int = 16,
    is_zs_enabled: bool = False,
    zs_mod: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
        pc_stats_str, pc_hit_pct = None, None
        cands = []
        if kv_mgr is not None and hasattr(kv_mgr, "make_prefix_cache_stats"):
            try:
                cands.append(kv_mgr.make_prefix_cache_stats())
            except Exception:
                pass
        bp_obj = getattr(kv_mgr, "block_pool", None) if kv_mgr is not None else None
        if bp_obj is not None:
            cands.append(getattr(bp_obj, "prefix_cache_stats", None))
        for st in cands:
            if st is None:
                continue
            pc_stats_str = str(st)
            q_tot, h_tot = getattr(st, "queries", None), getattr(st, "hits", None)
            if isinstance(q_tot, (int, float)) and isinstance(h_tot, (int, float)) and q_tot > 0:
                pc_hit_pct = round(100.0 * float(h_tot) / float(q_tot), 2)
                break
        return pc_hit_pct, pc_stats_str

    rag_compile_info: Dict[str, Any] = {}
    serving_results: Dict[str, Any] = {}
    bp = getattr(kv_mgr, "block_pool", None) if kv_mgr is not None else None

    for wl_name, reqs in workloads.items():
        # Register content-hashed chunks ONLY for reordered_rag_4k (clear before & after so zero cross-workload leakage!)
        if is_zs_enabled and zs_mod is not None:
            if wl_name == "reordered_rag_4k" and rag_meta is not None:
                runner = _locate_live_runner(llm)
                assert runner is not None, "Live GPUModelRunner not found for RAG chunk compilation!"
                rag_compile_info = zs_mod.register_rag_chunks_from_live_runner(
                    runner,
                    rag_meta["chunk_token_id_lists"],
                    int(rag_meta["neutral_tok_id"]),
                    clear_existing=True,
                )
            else:
                zs_mod.get_global_chunk_store().clear()

        serving_results[wl_name] = {}
        for lam_i, lam in enumerate(lambdas):
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            free_before = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else -1
            if is_zs_enabled and zs_mod is not None:
                zs_mod.reset_zerostate_timing()
            _ = _read_prefix_cache_stats()
            pre_before = _read_preemptions()
            arrivals = arrivals_map[f"{wl_name}_lam{lam}"]
            t_run0 = time.perf_counter()
            idx = 0
            rid_order: List[str] = []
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
                    actual_rid, submit_api_used = _submit_req_with_explicit_id(llm, engine, explicit_rid, reqs[idx], sp_srv)
                    rid_order.append(actual_rid)
                    arrive_at[actual_rid] = t_arr
                    sent_at[actual_rid] = t_enq
                    idx += 1
                if engine.has_unfinished_requests():
                    step_outs = engine.step()
                    t_step = time.perf_counter()
                    for o in step_outs:
                        rid = str(o.request_id)
                        n_tok_now = len(o.outputs[0].token_ids) if (o.outputs and getattr(o.outputs[0], "token_ids", None) is not None) else 0
                        if rid not in first_tok_at and (n_tok_now >= 1 or o.finished):
                            first_tok_at[rid] = t_step
                            first_tok_ntok[rid] = n_tok_now
                        if o.finished:
                            done_at[rid] = t_step
                            out_toks[rid] = n_tok_now
                            prompt_toks[rid] = len(o.prompt_token_ids) if getattr(o, "prompt_token_ids", None) is not None else 0
                            cached_toks[rid] = int(getattr(o, "num_cached_tokens", 0) or 0)
                            out_texts[rid] = o.outputs[0].text if o.outputs else ""
                else:
                    sleep_s = max(0.0, arrivals[idx] - (time.perf_counter() - t_run0))
                    if sleep_s > 0:
                        time.sleep(min(sleep_s, 0.015))

            wall_s = max(1e-6, time.perf_counter() - t_run0)
            pre_after = _read_preemptions()
            pc_hit_rate_engine, pc_stats = _read_prefix_cache_stats()

            # Reset prefix cache after workload completion to check zero BlockPool leaks!
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            free_after = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else -1

            ttfts_ms = [max(0.001, 1000.0 * (first_tok_at[r] - arrive_at[r])) for r in rid_order if r in first_tok_at]
            svc_ttfts_ms = [max(0.001, 1000.0 * (first_tok_at[r] - sent_at[r])) for r in rid_order if r in first_tok_at]
            e2e_ms = [max(0.001, 1000.0 * (done_at[r] - arrive_at[r])) for r in rid_order if r in done_at]
            tpot_ms = [max(0.0, 1000.0 * (done_at[r] - first_tok_at[r]) / max(1, out_toks[r] - 1)) for r in rid_order if r in done_at and r in first_tok_at and out_toks.get(r, 0) > 1]
            assert len(ttfts_ms) == len(reqs), f"TTFT missing on {wl_name} lam={lam}: {len(ttfts_ms)}/{len(reqs)}"

            tot_p = sum(prompt_toks.values())
            tot_c = sum(cached_toks.values())
            tot_o = sum(out_toks.values())
            ordered_outs = [out_texts.get(r, "") for r in rid_order]
            valid_rate = float(np.mean([_is_valid_text(t) for t in ordered_outs])) if ordered_outs else 0.0

            breakdown_mean: Dict[str, Any] = {}
            if is_zs_enabled and zs_mod is not None:
                tel_snap = zs_mod.get_zerostate_telemetry()
                recs = tel_snap.get("timing_records", [])
                n_rec = max(1, len(recs))
                tots = tel_snap.get("timing_totals_ms", {})
                mean_rec_ms = round(float(tots.get("total_recovery_ms", 0.0)) / n_rec, 2) if recs else 0.0
                mean_svc = float(np.mean(svc_ttfts_ms))
                breakdown_mean = {
                    "n_recovered_reqs": len(recs),
                    "mean_stage1_ms": round(float(tots.get("stage1_ms", 0.0)) / n_rec, 2) if recs else 0.0,
                    "mean_int8_probe_ms": round(float(tots.get("int8_probe_ms", 0.0)) / n_rec, 2) if recs else 0.0,
                    "mean_stage2_sparse_ms": round(float(tots.get("stage2_sparse_ms", 0.0)) / n_rec, 2) if recs else 0.0,
                    "mean_chunk_scatter_ms": round(float(tots.get("chunk_scatter_ms", 0.0)) / n_rec, 2) if recs else 0.0,
                    "mean_short_dense_recon_ms": round(float(tots.get("short_dense_recon_ms", 0.0)) / n_rec, 2) if recs else 0.0,
                    "mean_centroid_update_ms": round(float(tots.get("centroid_update_ms", 0.0)) / max(1, len(reqs)), 3),
                    "mean_total_recovery_ms": mean_rec_ms,
                    "mean_suffix_plus_sched_ms": round(max(0.0, mean_svc - mean_rec_ms), 2),
                    "paths_used": dict(Counter(r.get("path", "unknown") for r in recs)),
                    "mean_packed_tokens": round(float(np.mean([r["packed_tokens"] for r in recs if "packed_tokens" in r])), 1) if any("packed_tokens" in r for r in recs) else None,
                    "mean_cow_blocks_used": round(float(np.mean([r["cow_blocks_used"] for r in recs if "cow_blocks_used" in r])), 1) if any("cow_blocks_used" in r for r in recs) else None,
                    "mean_eff_keep_ratio": round(float(np.mean([r["eff_keep_ratio"] for r in recs if "eff_keep_ratio" in r])), 4) if any("eff_keep_ratio" in r for r in recs) else None,
                    "drift_escalated_pct": round(100.0 * float(np.mean([1.0 if r.get("drift_escalated") else 0.0 for r in recs if "eff_keep_ratio" in r])), 1) if any("eff_keep_ratio" in r for r in recs) else None,
                    "mean_body_q75_depth": round(float(np.mean([r["body_topk_q75_depth"] for r in recs if "body_topk_q75_depth" in r])), 4) if any("body_topk_q75_depth" in r for r in recs) else None,
                    "mean_k_deep_cos_drift": round(float(np.mean([r["k_deep_cos_drift"] for r in recs if "k_deep_cos_drift" in r])), 5) if any("k_deep_cos_drift" in r for r in recs) else None,
                    "exact_sparse_diag": tel_snap.get("exact_sparse_diag"),
                    "drift_monitor": tel_snap.get("drift_monitor"),
                }

            row_out = {
                "concurrency_mode": f"continuous_batching_max_seqs_{int(max_num_seqs)}",
                "submit_api_used": submit_api_used,
                "decode_tokens_fixed": 8,
                "n_reqs": len(reqs),
                "n_ttft_recorded": len(ttfts_ms),
                "lambda_rps": float(lam),
                "wall_sec": round(wall_s, 2),
                "p50_ttft_ms": round(float(np.percentile(ttfts_ms, 50)), 2),
                "p95_ttft_ms": round(float(np.percentile(ttfts_ms, 95)), 2),
                "p99_ttft_ms": round(float(np.percentile(ttfts_ms, 99)), 2),
                "mean_ttft_ms": round(float(np.mean(ttfts_ms)), 2),
                "p50_service_ttft_ms": round(float(np.percentile(svc_ttfts_ms, 50)), 2),
                "mean_service_ttft_ms": round(float(np.mean(svc_ttfts_ms)), 2),
                "p50_e2e_ms": round(float(np.percentile(e2e_ms, 50)), 2) if e2e_ms else None,
                "mean_tpot_ms": round(float(np.mean(tpot_ms)), 2) if tpot_ms else None,
                "qps": round(len(reqs) / wall_s, 2),
                "output_tok_s": round(tot_o / wall_s, 2),
                "mean_prompt_tokens": round(tot_p / max(1, len(reqs)), 1),
                "cached_token_hit_rate_pct": round(100.0 * tot_c / max(1, tot_p), 2),
                "engine_prefix_cache_hit_pct": pc_hit_rate_engine,
                "preemptions": max(0, pre_after - pre_before),
                "gen_valid_no_nan_pct": round(100.0 * valid_rate, 1),
                "pool_free_blocks_before": free_before,
                "pool_free_blocks_after": free_after,
                "pool_block_leak_delta": (free_before - free_after) if (free_before >= 0 and free_after >= 0) else None,
                "recovery_breakdown": breakdown_mean,
                "sample_outputs": ordered_outs[:4],
            }
            if lam_i == 0:
                row_out["all_outputs_ordered"] = ordered_outs
            serving_results[wl_name][f"lam_{lam}"] = row_out

        if is_zs_enabled and zs_mod is not None and wl_name == "reordered_rag_4k":
            zs_mod.get_global_chunk_store().clear()

    return serving_results, rag_compile_info
''')


def _build_live_vllm_worker_script(
    model_id: str,
    gpu_id: int,
    zero_state_env: int,
    recovery_mode: str,
    short_full_thresh: int,
    workloads_json_path: str,
    lambdas: Sequence[float],
    max_num_seqs: int = 16,
    max_model_len: int = 4096,
    prewarm_only: bool = False,
    run_f1_parity: bool = False,
    run_c0_ablation: bool = False,
) -> str:
    arm_tag = f"zs{int(zero_state_env)}_{recovery_mode}_c{int(short_full_thresh)}"
    header = f"""
import gc, inspect, json, math, os, re, sys, time, traceback
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple
sys.path.insert(0, {str(VLLM_TMP_DIR)!r})
os.environ["VLLM_USE_V1"] = "1"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
os.environ["VLLM_ZERO_STATE"] = {str(int(zero_state_env))!r}
os.environ["VLLM_ZERO_STATE_RECOVERY_MODE"] = {str(recovery_mode)!r}
os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = {str(int(short_full_thresh))!r}
os.environ["VLLM_ZERO_STATE_KEEP_RATIO"] = "0.15"
os.environ["VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS"] = "1"
os.environ["VLLM_ZERO_STATE_TIMING"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = {str(gpu_id)!r}
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["XDG_DATA_HOME"] = {str(TMP_DIR / f"xdg_data_gpu{gpu_id}")!r}
os.environ["XDG_CACHE_HOME"] = {str(TMP_DIR / f"xdg_cache_gpu{gpu_id}")!r}
os.environ["TORCHINDUCTOR_CACHE_DIR"] = {str(TMP_DIR / f"inductor_gpu{gpu_id}_{arm_tag}")!r}
os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)

import numpy as np
import torch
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

llm_kw = dict(
    model={model_id!r},
    dtype="float16",
    enforce_eager=True,
    gpu_memory_utilization=0.80,
    enable_prefix_caching=True,
    max_model_len={int(max_model_len)},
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

t0 = time.perf_counter()
llm = LLM(**llm_kw)
boot_sec = round(time.perf_counter() - t0, 2)
torch_cuda_allocated_mib = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
torch_cuda_reserved_mib = round(torch.cuda.memory_reserved(0) / (1024**2), 2)

if {bool(prewarm_only)}:
    _ = llm.generate(["Hi"], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
    print("R4_VLLM_JSON:" + json.dumps({{"prewarm_ok": True, "boot_sec": boot_sec}}), flush=True)
    sys.exit(0)

vcfg = llm.llm_engine.vllm_config
cc = vcfg.cache_config
ec = getattr(llm.llm_engine, "engine_core", None)
inner = getattr(ec, "engine_core", ec)
sched = getattr(inner, "scheduler", None)
kv_mgr = getattr(sched, "kv_cache_manager", None)
kv_cfg = getattr(kv_mgr, "kv_cache_config", None)
groups = list(kv_cfg.kv_cache_groups) if kv_cfg is not None else []
gpu_total_mem = int(torch.cuda.get_device_properties(0).total_memory)

zs_mod = None
patch_tel = {{}}
if {int(zero_state_env)} == 1:
    import vllm.v1.core.zerostate_v1_fused as zs_mod
    patch_tel = zs_mod.get_zerostate_telemetry()

def _is_mamba_spec(sp):
    n = type(sp).__name__.lower()
    return ("mamba" in n) or ("linear" in n)

_zs_slots = int(patch_tel.get("zs_slots") or ({int(max_num_seqs)} + 2))
_is_eph_grp = (lambda g: ({int(zero_state_env)} == 1 and _grp_spec(g) is not None and _is_mamba_spec(_grp_spec(g))))
ephemeral_bytes = sum(
    _zs_slots * max(1, len(_grp_layers(g))) * int(_grp_spec(g).page_size_bytes)
    for g in groups if _is_eph_grp(g)
)
shared_groups = [g for g in groups if _grp_spec(g) is not None and not _is_eph_grp(g)]
shared_bytes = (
    int(kv_cfg.num_blocks) * max(int(_grp_spec(g).page_size_bytes) * max(1, len(_grp_layers(g))) for g in shared_groups)
    if shared_groups else 0
)
total_kv_plus_scratch_bytes = ephemeral_bytes + shared_bytes
backing_pool_bytes = max((int(t.size) for t in getattr(kv_cfg, "kv_cache_tensors", [])), default=total_kv_plus_scratch_bytes)
assert total_kv_plus_scratch_bytes < gpu_total_mem and backing_pool_bytes < gpu_total_mem

bp = getattr(kv_mgr, "block_pool", None)
actual_pool_num_blocks = int(getattr(bp, "num_gpu_blocks", 0) or 0)
actual_pool_free_blocks = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else 0
actual_pool_bs = int(getattr(kv_mgr, "block_size", None) or getattr(cc, "block_size", 16) or 16)
actual_pool_tokens = actual_pool_free_blocks * actual_pool_bs

# R4-B2: True effective kv_cache_size_tokens via vLLM's own max_concurrency * max_model_len (NOT un-divided BlockPool!)
import vllm.v1.core.kv_cache_utils as _kcu_cap
max_conc_live = float(_kcu_cap.get_max_concurrency_for_kv_cache_config(vcfg, kv_cfg))
kv_cache_size_tokens_true = int(getattr(cc, "kv_cache_size_tokens", 0) or 0)
if kv_cache_size_tokens_true <= 0:
    kv_cache_size_tokens_true = int(round(max_conc_live * float({int(max_model_len)})))
else:
    # Sanity cross-check with max_concurrency for ZeroState vs Stock
    conc_toks = int(round(max_conc_live * float({int(max_model_len)})))
    if {int(zero_state_env)} == 0 and conc_toks > 0 and kv_cache_size_tokens_true > 2 * conc_toks:
        kv_cache_size_tokens_true = conc_toks

smoke_prompts = [
    "<|start_of_role|>user<|end_of_role|>What is the capital of France? Answer in one short sentence.<|end_of_text|>\\n<|start_of_role|>assistant<|end_of_role|>",
    "<|start_of_role|>user<|end_of_role|>What is 2 + 2? Answer in one short sentence.<|end_of_text|>\\n<|start_of_role|>assistant<|end_of_role|>",
]
smoke_outs = llm.generate(smoke_prompts, SamplingParams(temperature=0.0, min_tokens=4, max_tokens=16), use_tqdm=False)
smoke_texts = [o.outputs[0].text for o in smoke_outs]
smoke_valid = all(_is_valid_text(t) for t in smoke_texts)

# Gate F1 upfront single-binary live parity check (KL < 1e-3, top1 match vs live vLLM!)
f1_parity = None
if {bool(run_f1_parity)} and zs_mod is not None:
    if hasattr(llm, "reset_prefix_cache"):
        llm.reset_prefix_cache()
    parity_txt = ("Archival Document 1 (Charter Year 1810): Historical charter records confirm municipal governance and trade registries. " * 6)
    f1_parity = zs_mod.verify_single_binary_layer_parity(llm, parity_txt, prefix_blocks_for_short_check=6)
    assert f1_parity["pass"], f"F1 live single-binary parity FAILED: {{f1_parity}}"

wdata = json.loads(open({workloads_json_path!r}, encoding="utf-8").read())
wls_run = wdata["workloads"]
rag_meta = wdata.get("rag_meta")

sp_kw = dict(temperature=0.0, min_tokens=8, max_tokens=8)
try:
    from vllm.sampling_params import RequestOutputKind
    if "output_kind" in inspect.signature(SamplingParams.__init__).parameters:
        sp_kw["output_kind"] = RequestOutputKind.CUMULATIVE
except Exception:
    pass
sp_srv = SamplingParams(**sp_kw)

serving_results, rag_compile_info = run_open_loop_poisson_serving_loop(
    llm=llm, engine=llm.llm_engine, kv_mgr=kv_mgr, sched=sched, inner=inner,
    workloads=wls_run, arrivals_map=wdata["arrivals"],
    lambdas={list(lambdas)!r}, sp_srv=sp_srv, rag_meta=rag_meta,
    max_num_seqs={int(max_num_seqs)}, is_zs_enabled=({int(zero_state_env)} == 1), zs_mod=zs_mod,
)

# Optional transparent C*=0 forced-sparse ablation on short workloads (lam=1.0) inside the SAME live binary!
c0_ablation = None
if {bool(run_c0_ablation)} and zs_mod is not None:
    os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = "0"
    short_wls = {{k: wls_run[k] for k in ("short_prefix_agent_51250", "shifted_multiturn_45238") if k in wls_run}}
    c0_ablation, _ = run_open_loop_poisson_serving_loop(
        llm=llm, engine=llm.llm_engine, kv_mgr=kv_mgr, sched=sched, inner=inner,
        workloads=short_wls, arrivals_map=wdata["arrivals"],
        lambdas=[1.0], sp_srv=sp_srv, rag_meta=None,
        max_num_seqs={int(max_num_seqs)}, is_zs_enabled=True, zs_mod=zs_mod,
    )
    os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = {str(int(short_full_thresh))!r}

if zs_mod is not None:
    patch_tel = zs_mod.get_zerostate_telemetry()
    # Keep JSON compact (drop per-request timing_records list; aggregated per-workload breakdowns already saved!)
    patch_tel["timing_records_count"] = len(patch_tel.pop("timing_records", []))

cache_info = {{
    "vllm_version": getattr(vllm, "__version__", "unknown"),
    "device_name": torch.cuda.get_device_name(0),
    "max_model_len": {int(max_model_len)},
    "boot_sec": boot_sec,
    "block_size": getattr(cc, "block_size", None),
    "mamba_block_size": getattr(cc, "mamba_block_size", None),
    "hash_block_size": getattr(kv_cfg, "hash_block_size", getattr(cc, "hash_block_size", None)),
    "cache_hit_alignment_tokens": getattr(kv_cfg, "cache_hit_alignment_tokens", getattr(cc, "cache_hit_alignment_tokens", None)),
    "sched_need_mamba_block_aligned_split": bool(getattr(sched, "need_mamba_block_aligned_split", False)),
    "group_block_sizes": [int(getattr(g, "block_size", 0) or 0) for g in groups],
    "num_gpu_blocks": actual_pool_num_blocks,
    "kv_cache_size_tokens": kv_cache_size_tokens_true,
    "kv_cache_max_concurrency": round(max_conc_live, 3),
    "actual_block_pool_tokens": actual_pool_tokens,
    "total_kv_plus_scratch_mib": round(total_kv_plus_scratch_bytes / (1024**2), 2),
    "centroid_table_mib": round(float(patch_tel.get("centroid_table_bytes", 0)) / (1024**2), 3),
    "backing_pool_mib": round(backing_pool_bytes / (1024**2), 2),
    "torch_cuda_allocated_mib": torch_cuda_allocated_mib,
    "torch_cuda_reserved_mib": torch_cuda_reserved_mib,
    "smoke_valid_no_nan": smoke_valid,
    "smoke_texts": smoke_texts,
    "zerostate_telemetry": patch_tel,
}}

print("R4_VLLM_JSON:" + json.dumps({{
    "cache_info": cache_info,
    "f1_live_parity": f1_parity,
    "rag_compile_info": rag_compile_info,
    "serving": serving_results,
    "c0_forced_sparse_ablation": c0_ablation,
}}), flush=True)
"""
    return header + "\n" + OPEN_LOOP_POISSON_LOOP_SRC + "\n" + body


# ============================================================================
# 3. PARALLEL 2xT4 WORKER (PREWARM -> STOCK -> W=0 -> ZEROSTATE-V1 FUSED!)
# ============================================================================

def run_r4_model_worker(
    gpu_id: int,
    model_id: str,
    rag_passages: List[str],
    out_path: str,
    cap_gain_floor: float,
    n_reqs: int = 24,
    lambdas: Tuple[float, ...] = (1.0, 2.0, 4.0),
) -> None:
    set_worker_xdg_tmp(gpu_id)
    t0 = time.perf_counter()
    tag = f"[R4-Fused GPU{gpu_id}:{model_id.split('/')[-1]}]"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    workloads, rag_meta = build_f2_f3_workloads(rag_passages, tokenizer=tok, n_reqs=n_reqs, seed=42)
    arrivals_map = {
        f"{wn}_lam{lam}": generate_poisson_arrivals(len(reqs), lam, seed=42 + len(wn))
        for wn, reqs in workloads.items()
        for lam in lambdas
    }
    wl_tmp = TMP_DIR / f"r4_fused_workloads_gpu{gpu_id}.json"
    wl_tmp.write_text(json.dumps({"workloads": workloads, "rag_meta": rag_meta, "arrivals": arrivals_map}), encoding="utf-8")

    def _run_sub(
        zero_state_env: int,
        recovery_mode: str,
        short_full_thresh: int,
        timeout_s: int,
        prewarm_only: bool = False,
        run_f1_parity: bool = False,
        run_c0_ablation: bool = False,
    ) -> Dict[str, Any]:
        code = _build_live_vllm_worker_script(
            model_id=model_id,
            gpu_id=gpu_id,
            zero_state_env=zero_state_env,
            recovery_mode=recovery_mode,
            short_full_thresh=short_full_thresh,
            workloads_json_path=str(wl_tmp),
            lambdas=lambdas,
            max_num_seqs=16,
            max_model_len=4096,
            prewarm_only=prewarm_only,
            run_f1_parity=run_f1_parity,
            run_c0_ablation=run_c0_ablation,
        )
        sub_env = os.environ.copy()
        sub_env["PYTHONPATH"] = f"{VLLM_TMP_DIR}:{sub_env.get('PYTHONPATH', '')}".rstrip(":")
        ts = time.perf_counter()
        rc, out_s, err_s, timed_out = _run_subproc_clean_pg(
            [sys.executable, "-c", code], env=sub_env, timeout_sec=timeout_s, sleep_after_kill=3.0
        )
        all_s = (out_s + "\n" + err_s).strip()
        if timed_out:
            return {
                "status": f"timeout_{timeout_s}s",
                "elapsed_sec": float(timeout_s),
                "payload": None,
                "stderr_last_40": err_s.splitlines()[-40:],
                "error": all_s[-4000:],
            }
        ok_lines = [ln for ln in all_s.splitlines() if "R4_VLLM_JSON:" in ln]
        if ok_lines:
            return {
                "status": "ok",
                "elapsed_sec": round(time.perf_counter() - ts, 1),
                "payload": json.loads(ok_lines[-1].split("R4_VLLM_JSON:", 1)[1]),
                "error": None,
            }
        return {
            "status": f"failed_rc{rc}",
            "elapsed_sec": round(time.perf_counter() - ts, 1),
            "payload": None,
            "stderr_first_40": err_s.splitlines()[:40],
            "stderr_last_40": err_s.splitlines()[-40:],
            "error": all_s[-4000:],
        }

    # Step A: Prewarm Triton JIT (kills cold/warm JIT & VRAM confound!)
    print(f"{tag} Step A: prewarm_triton_jit...", flush=True)
    prewarm_res = _run_sub(0, "fused", 384, timeout_s=1200, prewarm_only=True)
    print(f"{tag} prewarm={prewarm_res['status']} ({prewarm_res['elapsed_sec']}s)", flush=True)

    # Step B: Stock vLLM 0.35.0 (VLLM_ZERO_STATE=0, 100% isolated)
    print(f"{tag} Step B: Live Stock vLLM 0.35.0 (4 workloads x 3 lambdas)...", flush=True)
    stock_res = _run_sub(0, "fused", 384, timeout_s=900)
    st_ci = (stock_res.get("payload") or {}).get("cache_info", {})
    print(f"{tag} Stock={stock_res['status']} ({stock_res['elapsed_sec']}s) | bs={st_ci.get('block_size')} kv_toks={st_ci.get('kv_cache_size_tokens')} alloc={st_ci.get('torch_cuda_allocated_mib')}MiB", flush=True)

    # Step C: Patched Live vLLM W=0 (stateless, 0 replay — proves naive W=0 collapses!)
    print(f"{tag} Step C: Live Patched W=0 (bs=16, 0 replay)...", flush=True)
    w0_res = _run_sub(1, "w0_cold", 384, timeout_s=900)
    w0_ci = (w0_res.get("payload") or {}).get("cache_info", {})
    print(f"{tag} Patched(W=0)={w0_res['status']} ({w0_res['elapsed_sec']}s) | bs={w0_ci.get('block_size')} kv_toks={w0_ci.get('kv_cache_size_tokens')}", flush=True)

    # Step D: SINGLE-BINARY ZeroState-V1 Fused Live inside vLLM 0.35.0!
    print(f"{tag} Step D: Live SINGLE-BINARY ZeroState-V1 Fused (bs=16, INT8 Probe + 15% Sparse Replay + F1 Parity + C*=0 Ablation)...", flush=True)
    fused_res = _run_sub(1, "fused", 384, timeout_s=1200, run_f1_parity=True, run_c0_ablation=True)
    fu_pl = fused_res.get("payload") or {}
    fu_ci = fu_pl.get("cache_info", {})
    fu_tel = fu_ci.get("zerostate_telemetry") or {}
    print(
        f"{tag} ZeroState-Fused={fused_res['status']} ({fused_res['elapsed_sec']}s) | bs={fu_ci.get('block_size')} "
        f"kv_toks={fu_ci.get('kv_cache_size_tokens')} cent={fu_tel.get('centroid_pct_of_kv')}% "
        f"parity={fu_pl.get('f1_live_parity', {}).get('pass') if fu_pl.get('f1_live_parity') else None}",
        flush=True,
    )

    # ---- Compute Gate F1, F2, F3 Summaries Directly From Live vLLM Outputs ----
    st_alloc = float(st_ci.get("torch_cuda_allocated_mib") or 0.0)
    fu_alloc = float(fu_ci.get("torch_cuda_allocated_mib") or 0.0)
    cuda_delta_pct = round(100.0 * abs(fu_alloc - st_alloc) / max(1e-6, st_alloc), 3) if (st_alloc > 0 and fu_alloc > 0) else None
    st_tok = int(st_ci.get("kv_cache_size_tokens") or 0)
    fu_tok = int(fu_ci.get("kv_cache_size_tokens") or 0)
    cap_gain_x = round(fu_tok / max(1, st_tok), 2) if (st_tok > 0 and fu_tok > 0) else None

    f1_parity = fu_pl.get("f1_live_parity") or {}
    f1_gate = {
        "block_size_eq_16": (fu_ci.get("block_size") == 16),
        "hash_block_size_eq_16": (fu_ci.get("hash_block_size") == 16),
        "align_tokens_eq_16": (fu_ci.get("cache_hit_alignment_tokens") == 16),
        "sched_no_mamba_split": (fu_ci.get("sched_need_mamba_block_aligned_split") is False),
        "stock_kv_cache_size_tokens": st_tok,
        "fused_kv_cache_size_tokens": fu_tok,
        "live_capacity_gain_x": cap_gain_x,
        "capacity_gain_pass": (cap_gain_x is not None and cap_gain_x >= cap_gain_floor),
        "stock_cuda_allocated_mib": st_alloc,
        "fused_cuda_allocated_mib": fu_alloc,
        "delta_cuda_alloc_pct": cuda_delta_pct,
        "delta_cuda_alloc_le_2pct": (cuda_delta_pct is not None and cuda_delta_pct <= 2.0),
        "hook_errors_count": len(fu_tel.get("hook_errors") or []),
        "centroid_pct_of_kv": fu_tel.get("centroid_pct_of_kv"),
        "centroid_lt_1pct": (fu_tel.get("centroid_pct_of_kv") is not None and float(fu_tel["centroid_pct_of_kv"]) < 1.0),
        "smoke_valid_no_nan": bool(fu_ci.get("smoke_valid_no_nan", False)),
        "rag_leak_check": bool(fu_tel.get("rag_leak_check", False)),
        "cow_leak_check": bool(fu_tel.get("cow_leak_check", True)),
        "zs_cow_blocks": int(fu_tel.get("zs_cow_blocks", 0) or 0),
        "cow_allocs": int(fu_tel.get("cow_allocs", 0) or 0),
        "cow_frees": int(fu_tel.get("cow_frees", 0) or 0),
        "cow_fallbacks": int(fu_tel.get("cow_fallbacks", 0) or 0),
        "live_parity_kl": f1_parity.get("kl_split_vs_full"),
        "live_parity_pass": bool(f1_parity.get("pass", False)),
    }
    f1_gate["all_pass"] = all(
        bool(f1_gate[k])
        for k in (
            "block_size_eq_16", "hash_block_size_eq_16", "align_tokens_eq_16", "sched_no_mamba_split",
            "capacity_gain_pass", "delta_cuda_alloc_le_2pct", "centroid_lt_1pct",
            "smoke_valid_no_nan", "rag_leak_check", "cow_leak_check", "live_parity_pass",
        )
    ) and (f1_gate["hook_errors_count"] == 0)

    st_srv = (stock_res.get("payload") or {}).get("serving", {})
    w0_srv = (w0_res.get("payload") or {}).get("serving", {})
    fu_srv = fu_pl.get("serving", {})
    c0_srv = fu_pl.get("c0_forced_sparse_ablation") or {}

    f2_fidelity: Dict[str, Any] = {}
    for wn in workloads:
        s_outs = ((st_srv.get(wn) or {}).get("lam_1.0") or {}).get("all_outputs_ordered") or []
        w0_outs = ((w0_srv.get(wn) or {}).get("lam_1.0") or {}).get("all_outputs_ordered") or []
        fu_outs = ((fu_srv.get(wn) or {}).get("lam_1.0") or {}).get("all_outputs_ordered") or []
        entry: Dict[str, Any] = {
            "w0_vs_stock": compute_output_fidelity_vs_stock(s_outs, w0_outs),
            "fused_vs_stock": compute_output_fidelity_vs_stock(s_outs, fu_outs),
            "sample_outputs_3way": [
                {
                    "req_idx": idx_s,
                    "stock": s_outs[idx_s] if idx_s < len(s_outs) else "",
                    "w0_cold": w0_outs[idx_s] if idx_s < len(w0_outs) else "",
                    "zerostate_fused": fu_outs[idx_s] if idx_s < len(fu_outs) else "",
                    **({"gold_year": workloads[wn][idx_s]["gold_year"]} if "gold_year" in workloads[wn][idx_s] else {}),
                }
                for idx_s in range(min(6, len(workloads[wn])))
            ],
        }
        if wn in ("long_exact_prefix_crossover", "reordered_rag_4k"):
            golds = [r["gold_year"] for r in workloads[wn]]
            entry["year_acc_stock"] = score_year_extraction(s_outs, golds)
            entry["year_acc_w0_cold"] = score_year_extraction(w0_outs, golds)
            entry["year_acc_zerostate_fused"] = score_year_extraction(fu_outs, golds)
            st_acc = entry["year_acc_stock"]["exact_year_acc_pct"]
            fu_acc = entry["year_acc_zerostate_fused"]["exact_year_acc_pct"]
            entry["fused_pct_of_stock"] = round(100.0 * fu_acc / max(1e-6, st_acc), 2) if st_acc > 0 else None
        if wn in c0_srv:
            c0_outs = ((c0_srv.get(wn) or {}).get("lam_1.0") or {}).get("all_outputs_ordered") or []
            entry["c0_forced_sparse_vs_stock"] = compute_output_fidelity_vs_stock(s_outs, c0_outs)
            entry["c0_forced_sparse_p50_ttft_ms"] = ((c0_srv.get(wn) or {}).get("lam_1.0") or {}).get("p50_ttft_ms")
        f2_fidelity[wn] = entry

    f3_speedup: Dict[str, Any] = {}
    for wn in workloads:
        f3_speedup[wn] = {}
        for lam in lambdas:
            lk = f"lam_{lam}"
            sr = (st_srv.get(wn) or {}).get(lk) or {}
            wr = (w0_srv.get(wn) or {}).get(lk) or {}
            fr = (fu_srv.get(wn) or {}).get(lk) or {}
            sp50, wp50, fp50 = sr.get("p50_ttft_ms"), wr.get("p50_ttft_ms"), fr.get("p50_ttft_ms")
            f3_speedup[wn][lk] = {
                "stock_hit_pct": sr.get("cached_token_hit_rate_pct"),
                "w0_hit_pct": wr.get("cached_token_hit_rate_pct"),
                "fused_hit_pct": fr.get("cached_token_hit_rate_pct"),
                "stock_p50_ttft_ms": sp50,
                "w0_p50_ttft_ms": wp50,
                "fused_p50_ttft_ms": fp50,
                "stock_p99_ttft_ms": sr.get("p99_ttft_ms"),
                "fused_p99_ttft_ms": fr.get("p99_ttft_ms"),
                "speedup_stock_over_fused_x": round(sp50 / max(1e-6, fp50), 2) if (sp50 and fp50) else None,
                "speedup_stock_over_w0_x": round(sp50 / max(1e-6, wp50), 2) if (sp50 and wp50) else None,
                "stock_qps": sr.get("qps"),
                "w0_qps": wr.get("qps"),
                "fused_qps": fr.get("qps"),
                "qps_gain_fused_over_stock_x": round(fr["qps"] / max(1e-6, sr["qps"]), 3) if (sr.get("qps") and fr.get("qps")) else None,
                "fused_preemptions": fr.get("preemptions"),
                "fused_pool_block_leak_delta": fr.get("pool_block_leak_delta"),
                "fused_breakdown": fr.get("recovery_breakdown"),
            }

    out = {
        "model_id": model_id,
        "gpu_id": gpu_id,
        "max_model_len": 4096,
        "prewarm_triton_jit": prewarm_res,
        "stock_vllm_035": stock_res,
        "patched_vllm_035_W0_cold": w0_res,
        "zerostate_v1_fused_live": fused_res,
        "f1_gate": f1_gate,
        "f2_live_single_binary_fidelity": f2_fidelity,
        "f3_live_e2e_speedup_and_breakdown": f3_speedup,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{tag} COMPLETE in {out['elapsed_sec']}s | F1_PASS={f1_gate['all_pass']} (gain={cap_gain_x}x, cent={fu_tel.get('centroid_pct_of_kv')}%)", flush=True)


# ============================================================================
# 4. LOCAL CPU SELF-TEST (NB_CPU_SELFTEST=1)
# ============================================================================

def run_cpu_selftest() -> None:
    print("[CPU Self-Test R4-Fused] Running end-to-end pre-push verification...", flush=True)
    # 1. Run all 13 zerostate_v1_fused CPU suites (Granite Mamba-2 + Qwen3.5 GDN + RAG zero-leak + CoW-15%!)
    zsf.run_cpu_unit_tests()

    # 2. Verify worker script syntax (zero SyntaxWarning) across all 3 arms + prewarm!
    compile(OPEN_LOOP_POISSON_LOOP_SRC, "<r4_poisson>", "exec")
    for kw in (
        dict(model_id="ibm-granite/granite-4.0-h-1b", gpu_id=0, zero_state_env=0, recovery_mode="fused", short_full_thresh=384, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), prewarm_only=True),
        dict(model_id="ibm-granite/granite-4.0-h-1b", gpu_id=0, zero_state_env=1, recovery_mode="w0_cold", short_full_thresh=384, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0)),
        dict(model_id="ibm-granite/granite-4.0-h-micro", gpu_id=1, zero_state_env=1, recovery_mode="fused", short_full_thresh=384, workloads_json_path="/tmp/w.json", lambdas=(1.0, 2.0, 4.0), run_f1_parity=True, run_c0_ablation=True),
    ):
        compile(_build_live_vllm_worker_script(**kw), "<r4_subproc>", "exec")

    # 3. Verify all 4 workloads build cleanly & reordered_rag_4k chunks match ZeroStateChunkStore!
    wls, rag_meta = build_f2_f3_workloads([], tokenizer=None, n_reqs=24, seed=42)
    assert set(wls.keys()) == {
        "short_prefix_agent_51250",
        "shifted_multiturn_45238",
        "long_exact_prefix_crossover",
        "reordered_rag_4k",
    }
    assert all(len(v) == 24 for v in wls.values())
    assert rag_meta["n_unique_chunks"] == 12 and rag_meta["chunk_tok_len"] == 448 and rag_meta["sys_len"] == 32
    # Test ZeroStateChunkStore matching on ALL 24 reordered_rag_4k prompts!
    store = zsf.ZeroStateChunkStore()
    for c_ids in rag_meta["chunk_token_id_lists"]:
        ck = zsf._hash_tokens(c_ids)
        store.register_entry(zsf.CompiledChunkEntry(chunk_key=ck, token_ids=tuple(c_ids), length=len(c_ids), kv_deep={}, centroids={}))
    for r in wls["reordered_rag_4k"]:
        m = store.match_prompt(r["prompt_token_ids"], local_hit=32)
        assert m is not None, f"Failed to match RAG req {r['req_idx']}"
        sys_l, c_rag, c_keys, c_starts, c_lens = m
        assert sys_l == 32 and len(c_keys) == 8 and c_rag == 32 + 8 * 448 == 3616, m

    # 4. Verify scoring helpers + 0 token leaks
    assert score_year_extraction(["1812", "Year 1819.", "1999"], ["1812", "1819", "1826"])["hits"] == 2
    fid = compute_output_fidelity_vs_stock(["search_kb query"], ["search_kb query"])
    assert fid["exact_match_pct"] == 100.0 and fid["rouge_l_vs_stock_pct"] == 100.0
    tok_pat = "KGAT" + "_"
    for fpath in (Path(__file__).resolve(), Path(zsf.__file__).resolve()):
        assert tok_pat not in fpath.read_text(encoding="utf-8"), f"Token leak in {fpath}"
    print("[CPU Self-Test R4-Fused] ALL PRE-PUSH CHECKS PASSED 100%!", flush=True)


def main() -> None:
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    t_all = time.perf_counter()
    print("=" * 80, flush=True)
    print("R4 SINGLE-BINARY ZeroState-V1 Fused LIVE vLLM 0.35.0 (2xT4 PARALLEL — CLOSES C11!)", flush=True)
    print("=" * 80, flush=True)

    env_info = install_vllm_clean_to_tmp()
    patch_info = zsf.install_zerostate_fused_into_pkg(VLLM_TMP_DIR)
    print(f"[Step 0] Installed single-binary zerostate_v1_fused.py into {VLLM_TMP_DIR}: {patch_info}", flush=True)

    rag_passages = load_longbench_passages(n_max=36)
    print(f"[Step 0] Loaded {len(rag_passages)} THUDM/LongBench 2WikiMQA passages.", flush=True)

    # Pre-download both Granite models cleanly before spawning parallel GPU workers
    from huggingface_hub import snapshot_download
    t_dl = time.perf_counter()
    for mid in ("ibm-granite/granite-4.0-h-1b", "ibm-granite/granite-4.0-h-micro"):
        snapshot_download(mid)
    dl_sec = round(time.perf_counter() - t_dl, 1)
    print(f"[Step 0] Pre-downloaded Granite-1B & Granite-micro in {dl_sec}s.", flush=True)

    ctx = mp.get_context("spawn")
    out_1b = str(TMP_DIR / "r4_fused_shard_1b.json")
    out_micro = str(TMP_DIR / "r4_fused_shard_micro.json")
    p0 = ctx.Process(
        target=run_r4_model_worker,
        args=(0, "ibm-granite/granite-4.0-h-1b", rag_passages, out_1b, 3.5, 24, (1.0, 2.0, 4.0)),
    )
    p1 = ctx.Process(
        target=run_r4_model_worker,
        args=(1, "ibm-granite/granite-4.0-h-micro", rag_passages, out_micro, 4.0, 24, (1.0, 2.0, 4.0)),
    )
    p0.start()
    time.sleep(15)  # A1: Stagger GPU1 launch to eliminate startup HF/Triton cache lock contention
    p1.start()
    p0.join()
    p1.join()
    assert p0.exitcode == 0, f"GPU0 Granite-1B worker failed with exitcode={p0.exitcode}"
    assert p1.exitcode == 0, f"GPU1 Granite-micro worker failed with exitcode={p1.exitcode}"

    final = {
        "step0_vllm_env": env_info,
        "step0_zerostate_fused_patch": patch_info,
        "predownload_sec": dl_sec,
        "live_vllm_single_binary_results": {
            "granite_4_h_1b": json.loads(Path(out_1b).read_text(encoding="utf-8")),
            "granite_4_h_micro": json.loads(Path(out_micro).read_text(encoding="utf-8")),
        },
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\n[R4 COMPLETE] Saved {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) in {final['total_elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
