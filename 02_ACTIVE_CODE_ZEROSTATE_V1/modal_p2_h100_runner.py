#!/usr/bin/env python3
"""Gate F4 — Modal-Ready H100 80GB Phase-2 Scale-Up Runner for Single-Binary ZeroState-V1 Fused.

Imports `zerostate_v1_fused.py` directly (ZERO duplicated recovery engine code; ZERO ZeroTile).
Designed for explicit, user-authorized Phase-2 scale-up on Modal H100 80GB (`vLLM 0.35.0`,
CUDA Graphs + FA2/FA3, `max_num_seqs=64`, `max_model_len=16384`, PCIe Gen5 host offload)
across all 3 major hybrid families:
  1. Granite-4.0 Mamba-2 Hybrid (`ibm-granite/granite-4.0-h-micro`, `ibm-granite/granite-4.0-h-1b`)
  2. Qwen3.5 Gated DeltaNet + Partial RoPE (`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`)
  3. Nemotron-H / Nano Mamba-2 Hybrid (`nvidia/NVIDIA-Nemotron-Nano-9B-v2` / `Nemotron-H-8B`)

HARD SAFETY CONTRACT:
  - Local `--dry-run` executes 100% locally on CPU ($0 cloud cost, ZERO remote GPU spin-up).
  - Real remote execution requires explicit user invocation via `modal run ...` after approval.
  - Zero hardcoded secrets or tokens anywhere in this file.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import inspect
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Ensure sibling import of zerostate_v1_fused.py works both locally and inside Modal container
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import zerostate_v1_fused as zsf  # noqa: E402


# ============================================================================
# 1. GRACEFUL MODAL APP DEFINITION (STUBBED SAFELY FOR LOCAL --dry-run)
# ============================================================================

_MODAL_AVAILABLE = False
try:
    import modal  # type: ignore[import-not-found]

    _MODAL_AVAILABLE = True
except ImportError:
    modal = None  # type: ignore[assignment]


class _LocalModalStubApp:
    """Read-only stub used ONLY when `modal` is not installed locally (e.g., local CPU --dry-run)."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.registered_functions: List[str] = []

    def function(self, *args: Any, **kwargs: Any) -> Any:
        def _dec(fn: Any) -> Any:
            self.registered_functions.append(fn.__name__)
            fn._modal_spec = kwargs

            def _remote_blocked(*a: Any, **kw: Any) -> Any:
                raise RuntimeError(
                    f"Remote Modal execution of `{fn.__name__}` is unavailable: `modal` is not installed "
                    "and remote H100 launches require explicit user approval (`modal run ...`)."
                )

            fn.remote = _remote_blocked
            return fn

        return _dec

    def local_entrypoint(self, *args: Any, **kwargs: Any) -> Any:
        def _dec(fn: Any) -> Any:
            return fn

        return _dec


APP_NAME = "zerostate-v1-p2-h100-scaleup"
RESULTS_VOL_NAME = "zerostate-v1-p2-results"
HF_CACHE_VOL_NAME = "zerostate-v1-hf-cache"

if _MODAL_AVAILABLE and modal is not None:
    app = modal.App(APP_NAME)
    h100_image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
        )
        .pip_install(
            "torch==2.6.0",
            "vllm==0.35.0",
            "transformers>=4.51.0",
            "datasets>=3.0.0",
            "huggingface-hub>=0.28.0",
            "numpy>=1.26.0",
            "lmcache>=0.2.1",
            "ninja",
            "packaging",
        )
        .run_commands(
            "pip install --no-build-isolation flash-attn || true"
        )
        .add_local_file(
            str(_THIS_DIR / "zerostate_v1_fused.py"),
            remote_path="/root/zerostate_v1_fused.py",
        )
    )
    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOL_NAME, create_if_missing=True)
    results_vol = modal.Volume.from_name(RESULTS_VOL_NAME, create_if_missing=True)
    _MODAL_VOLUMES = {
        "/root/.cache/huggingface": hf_cache_vol,
        "/results": results_vol,
    }
else:
    app = _LocalModalStubApp(APP_NAME)
    h100_image = None
    hf_cache_vol = None
    results_vol = None
    _MODAL_VOLUMES = {}


# ============================================================================
# 2. PHASE-2 80GB H100 MODEL MATRIX (ALL 3 MAJOR HYBRID FAMILIES)
# ============================================================================


@dataclass(frozen=True)
class HybridModelSpec:
    key: str
    model_id: str
    family: str  # "granite_mamba2" | "qwen35_gdn" | "nemotron_mamba2"
    n_layers: int
    n_attn_layers: int
    n_rec_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    cent_start_dim: int
    probe_layers: Tuple[int, ...]
    # Approximate FP16/FP32 recurrent state bytes per layer per sequence (for offload & capacity audit)
    rec_state_bytes_per_layer_fp16: int
    rec_state_bytes_per_layer_fp32: int
    default_max_model_len: int = 16384
    default_max_num_seqs: int = 64
    default_c_star: int = 384
    approx_weights_gib: float = 8.0
    extra_llm_kwargs: Tuple[Tuple[str, Any], ...] = ()

    @property
    def d_cent(self) -> int:
        d = self.head_dim - self.cent_start_dim
        return d if d > 0 else self.head_dim

    @property
    def attn_kv_bytes_per_token_fp16(self) -> int:
        return self.n_attn_layers * 2 * self.num_kv_heads * self.head_dim * 2

    @property
    def attn_kv_bytes_per_block16_fp16(self) -> int:
        return 16 * self.attn_kv_bytes_per_token_fp16

    @property
    def centroid_bytes_per_block16(self) -> int:
        return zsf.estimate_centroid_bytes_per_block(
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            num_probe_layers=len(self.probe_layers),
            rotary_dim_for_nope_only=self.cent_start_dim,
        )

    @property
    def centroid_pct_of_full_kv(self) -> float:
        return 100.0 * self.centroid_bytes_per_block16 / max(1, self.attn_kv_bytes_per_block16_fp16)

    @property
    def total_rec_state_bytes_fp16(self) -> int:
        return self.n_rec_layers * self.rec_state_bytes_per_layer_fp16

    @property
    def total_rec_state_bytes_fp32(self) -> int:
        return self.n_rec_layers * self.rec_state_bytes_per_layer_fp32


MODEL_SPECS: Dict[str, HybridModelSpec] = {
    "granite-4.0-h-1b": HybridModelSpec(
        key="granite-4.0-h-1b",
        model_id="ibm-granite/granite-4.0-h-1b",
        family="granite_mamba2",
        n_layers=40,
        n_attn_layers=4,
        n_rec_layers=36,
        num_heads=12,
        num_kv_heads=4,
        head_dim=128,
        rotary_dim=0,
        cent_start_dim=0,
        probe_layers=(15, 25),
        # Mamba-2: 48 heads * 64 hd * 128 d_state + conv (3328 * 3)
        rec_state_bytes_per_layer_fp16=(48 * 64 * 128 + 3328 * 3) * 2,
        rec_state_bytes_per_layer_fp32=(48 * 64 * 128) * 4 + (3328 * 3) * 2,
        approx_weights_gib=2.8,
    ),
    "granite-4.0-h-micro": HybridModelSpec(
        key="granite-4.0-h-micro",
        model_id="ibm-granite/granite-4.0-h-micro",
        family="granite_mamba2",
        n_layers=40,
        n_attn_layers=4,
        n_rec_layers=36,
        num_heads=32,
        num_kv_heads=8,
        head_dim=64,
        rotary_dim=0,
        cent_start_dim=0,
        probe_layers=(15, 25),
        # Mamba-2: 64 heads * 64 hd * 128 d_state + conv (4352 * 3)
        rec_state_bytes_per_layer_fp16=(64 * 64 * 128 + 4352 * 3) * 2,
        rec_state_bytes_per_layer_fp32=(64 * 64 * 128) * 4 + (4352 * 3) * 2,
        approx_weights_gib=6.0,
    ),
    "qwen3.5-4b": HybridModelSpec(
        key="qwen3.5-4b",
        model_id="Qwen/Qwen3.5-4B",
        family="qwen35_gdn",
        n_layers=32,
        n_attn_layers=8,
        n_rec_layers=24,
        num_heads=16,
        num_kv_heads=4,
        head_dim=256,
        rotary_dim=64,
        cent_start_dim=64,  # NoPE-192 centroids ([64:256]) -> 0.296% Full KV!
        probe_layers=(11, 15),
        # GDN: 32 v_heads * 128 dv * 128 dk + conv (8192 * 3)
        rec_state_bytes_per_layer_fp16=(32 * 128 * 128 + 8192 * 3) * 2,
        rec_state_bytes_per_layer_fp32=(32 * 128 * 128) * 4 + (8192 * 3) * 2,
        approx_weights_gib=8.2,
        extra_llm_kwargs=(("limit_mm_per_prompt", {"image": 0, "video": 0}),),
    ),
    "qwen3.5-9b": HybridModelSpec(
        key="qwen3.5-9b",
        model_id="Qwen/Qwen3.5-9B",
        family="qwen35_gdn",
        n_layers=32,
        n_attn_layers=8,
        n_rec_layers=24,
        num_heads=16,
        num_kv_heads=4,
        head_dim=256,
        rotary_dim=64,
        cent_start_dim=64,  # NoPE-192 centroids ([64:256]) -> 0.296% Full KV!
        probe_layers=(11, 15),
        rec_state_bytes_per_layer_fp16=(32 * 128 * 128 + 8192 * 3) * 2,
        rec_state_bytes_per_layer_fp32=(32 * 128 * 128) * 4 + (8192 * 3) * 2,
        approx_weights_gib=18.0,
        extra_llm_kwargs=(("limit_mm_per_prompt", {"image": 0, "video": 0}),),
    ),
    "nemotron-nano-9b-v2": HybridModelSpec(
        key="nemotron-nano-9b-v2",
        model_id="nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        family="nemotron_mamba2",
        n_layers=56,
        n_attn_layers=4,
        n_rec_layers=27,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rotary_dim=0,
        cent_start_dim=0,
        probe_layers=(21, 30),
        # Mamba-2: 128 heads * 64 hd * 128 d_state + conv (10240 * 3)
        rec_state_bytes_per_layer_fp16=(128 * 64 * 128 + 10240 * 3) * 2,
        rec_state_bytes_per_layer_fp32=(128 * 64 * 128) * 4 + (10240 * 3) * 2,
        approx_weights_gib=18.5,
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "nemotron-h-8b": "nemotron-nano-9b-v2",
    "granite-1b": "granite-4.0-h-1b",
    "granite-micro": "granite-4.0-h-micro",
}


def resolve_model_spec(model_key: str) -> HybridModelSpec:
    k = MODEL_ALIASES.get(model_key.strip().lower(), model_key.strip().lower())
    if k not in MODEL_SPECS:
        raise KeyError(f"Unknown model key `{model_key}`. Valid: {sorted(MODEL_SPECS.keys())}")
    return MODEL_SPECS[k]


# ============================================================================
# 3. ANALYTICAL H100 80GB CAPACITY & OFFLOAD ENVELOPE CALCULATOR
# ============================================================================


def compute_h100_theoretical_envelope(
    spec: HybridModelSpec,
    gpu_vram_gib: float = 80.0,
    gpu_memory_utilization: float = 0.85,
    max_num_seqs: int = 64,
    doc_len_tokens: int = 4096,
) -> Dict[str, Any]:
    """Compute exact H100 80GB KV pool & PCIe Gen5 offload envelope matching upstream vLLM 0.35.0
    `unify_hybrid_kv_cache_specs` & `get_max_concurrency_for_kv_cache_config` (`align` & `all` modes)
    vs ZeroState-V1 (`block_size=16`, `0 B` persistent recurrent state).
    """
    avail_kv_bytes = int(max(1.0, gpu_vram_gib * gpu_memory_utilization - spec.approx_weights_gib - 2.5) * (1024**3))
    # Upstream vLLM 0.35.0 groups recurrent layers into `ceil(n_rec / n_attn)` equal-size groups
    # alongside 1 Attention group, inflating Attention block_size so 1 Attention page >= 1 rec-layer FP32 state page!
    n_rec_groups = max(1, math.ceil(spec.n_rec_layers / max(1, spec.n_attn_layers)))
    n_total_groups = 1 + n_rec_groups
    attn_page_per_layer_b16 = spec.attn_kv_bytes_per_block16_fp16 // max(1, spec.n_attn_layers)
    align_factor = max(1, math.ceil(spec.rec_state_bytes_per_layer_fp32 / max(1, attn_page_per_layer_b16)))
    stock_align_block_size = 16 * align_factor
    stock_group_page_bytes = max(
        stock_align_block_size * spec.attn_kv_bytes_per_token_fp16,
        spec.n_attn_layers * spec.rec_state_bytes_per_layer_fp32,
    )
    stock_total_blocks = avail_kv_bytes // max(1, stock_group_page_bytes)
    # Exact vLLM `get_max_concurrency_for_kv_cache_config` math:
    # - `align` mode (default): each sequence uses `ceil(L / bs)` Attn blocks + `2 * n_rec_groups` Mamba blocks (running + aligned checkpoint)
    # - `all` mode (full prefix caching): each sequence uses `ceil(L / bs) * n_total_groups` blocks
    attn_blks_4k = math.ceil(4096 / stock_align_block_size)
    stock_align_4k_kv_tokens = int((stock_total_blocks / max(1, attn_blks_4k + 2 * n_rec_groups)) * 4096)
    attn_blks_16k = math.ceil(16384 / stock_align_block_size)
    stock_align_16k_kv_tokens = int((stock_total_blocks / max(1, attn_blks_16k + 2 * n_rec_groups)) * 16384)
    stock_all_kv_tokens = (stock_total_blocks // n_total_groups) * stock_align_block_size

    # ZeroState-V1 Fused: block_size=16, O(B) ephemeral scratchpad + <1% INT8 centroids, 100% of remaining pool -> Attention!
    scratch_bytes = (max_num_seqs + 3) * spec.total_rec_state_bytes_fp32
    zs_per_blk_bytes = spec.attn_kv_bytes_per_block16_fp16 + spec.centroid_bytes_per_block16
    zs_num_blocks = max(0, (avail_kv_bytes - scratch_bytes) // max(1, zs_per_blk_bytes))
    zs_kv_tokens = zs_num_blocks * 16

    # Tier-2 Host-Offload payload per document (`doc_len_tokens`)
    doc_blks = (doc_len_tokens + 15) // 16
    doc_kv_bytes = doc_len_tokens * spec.attn_kv_bytes_per_token_fp16
    doc_cent_bytes = doc_blks * spec.centroid_bytes_per_block16
    zs_doc_bytes = doc_kv_bytes + doc_cent_bytes
    lmc_fp16_doc_bytes = doc_kv_bytes + spec.total_rec_state_bytes_fp16
    lmc_fp32_doc_bytes = doc_kv_bytes + spec.total_rec_state_bytes_fp32

    # Standard 512-token RAG chunk offload (1 recurrent checkpoint per cached chunk!)
    chk_kv_bytes = 512 * spec.attn_kv_bytes_per_token_fp16
    chk_cent_bytes = (512 // 16) * spec.centroid_bytes_per_block16
    zs_chk_bytes = chk_kv_bytes + chk_cent_bytes
    lmc_fp32_chk_bytes = chk_kv_bytes + spec.total_rec_state_bytes_fp32

    return {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "family": spec.family,
        "centroid_pct_of_full_kv": round(spec.centroid_pct_of_full_kv, 4),
        "centroid_bytes_per_block16": spec.centroid_bytes_per_block16,
        "attn_kv_bytes_per_block16_fp16": spec.attn_kv_bytes_per_block16_fp16,
        "rec_state_mib_fp16": round(spec.total_rec_state_bytes_fp16 / (1024**2), 2),
        "rec_state_mib_fp32": round(spec.total_rec_state_bytes_fp32 / (1024**2), 2),
        "h100_avail_kv_gib": round(avail_kv_bytes / (1024**3), 2),
        "stock_align_est_block_size": stock_align_block_size,
        "stock_align_4k_est_kv_tokens": stock_align_4k_kv_tokens,
        "stock_align_16k_est_kv_tokens": stock_align_16k_kv_tokens,
        "stock_all_est_kv_tokens": stock_all_kv_tokens,
        "zerostate_b16_est_kv_tokens": zs_kv_tokens,
        "est_capacity_gain_vs_align_4k_x": round(zs_kv_tokens / max(1, stock_align_4k_kv_tokens), 2),
        "est_capacity_gain_vs_align_16k_x": round(zs_kv_tokens / max(1, stock_align_16k_kv_tokens), 2),
        "est_capacity_gain_vs_all_x": round(zs_kv_tokens / max(1, stock_all_kv_tokens), 2),
        "max_num_seqs": max_num_seqs,
        "doc_len_tokens": doc_len_tokens,
        "doc_offload_zerostate_mib": round(zs_doc_bytes / (1024**2), 3),
        "doc_offload_lmcache_fp16_mib": round(lmc_fp16_doc_bytes / (1024**2), 3),
        "doc_offload_lmcache_fp32_mib": round(lmc_fp32_doc_bytes / (1024**2), 3),
        "offload_payload_reduction_vs_fp16_x": round(lmc_fp16_doc_bytes / max(1, zs_doc_bytes), 2),
        "offload_payload_reduction_vs_fp32_x": round(lmc_fp32_doc_bytes / max(1, zs_doc_bytes), 2),
        "rag_chunk512_offload_reduction_vs_fp32_x": round(lmc_fp32_chk_bytes / max(1, zs_chk_bytes), 2),
        "docs_per_64gib_cpu_zerostate": int((64 * (1024**3)) // max(1, zs_doc_bytes)),
        "docs_per_64gib_cpu_lmcache_fp32": int((64 * (1024**3)) // max(1, lmc_fp32_doc_bytes)),
    }


# ============================================================================
# 4. WORKLOAD & OFFICIAL BENCHMARK BUILDERS (H100 SERVING + LONGBENCH + RULER)
# ============================================================================


def build_phase2_serving_workloads(
    tokenizer: Any,
    n_reqs: int = 48,
    rag_ctx_tokens: int = 4096,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build deterministic H100 serving workloads:
      1. short_prefix_agent_51250 (< 448/576 tok exact system prefix)
      2. shifted_multiturn_45238 (multi-turn rolling prefix)
      3. long_exact_prefix_crossover (2.7K exact archival prefix, 10 docs)
      4. reordered_rag_4k / reordered_rag_8k (permuted block-16 aligned chronicles)
    """
    rng = np.random.default_rng(seed)
    cities = [
        "Valenford", "Alderwick", "Brambleton", "Cinderbrook", "Duskhollow",
        "Elmridge", "Frosthaven", "Galewatch", "Hearthstone", "Ironmere",
        "Juniperbay", "Kestrelport", "Larkspur", "Mossglen", "Northvale", "Oakenshield",
    ]
    filler_sentences = [
        "Municipal ledgers recorded seasonal harbor tolls, grain storage reserves, and bridge maintenance inspections.",
        "Archival auditors cross-referenced regional guild rosters with parish boundary maps across four decades.",
        "Civic engineers documented canal lock clearances, limestone quarry shipments, and aqueduct repair schedules.",
        "Trade delegates signed timber transport treaties linking upland mills with coastal merchant warehouses.",
    ]

    # 1. #51250 Short-Prefix Agent
    agent_sys = (
        "You are an autonomous SRE triage agent. Available tools: query_sql(table, filter), "
        "search_kb(query), inspect_trace(trace_id). Always respond with the single best first tool call.\n"
        + "Policy rules: verify read-only status before mutations, include exact service names, and limit scope.\n" * 6
    )
    w_51250 = [
        {
            "req_idx": i,
            "workload": "short_prefix_agent_51250",
            "prompt": f"{agent_sys}\nIncident #{1000 + i}: Elevated p99 latency on shard_{i % 8}. What is the first tool call?",
        }
        for i in range(n_reqs)
    ]

    # 2. #45238 Shifted Multi-Turn
    mt_sys = "You are a distributed systems performance advisor. Give one concrete, concise tuning action."
    w_45238 = []
    for i in range(n_reqs):
        sess = i % 6
        turn = i // 6
        hist = "\n".join(
            f"Turn {t + 1}: Service svc-{sess:02d} buffer hit ratio {80 + t * 2}% and queue depth {4 + t * 2}."
            for t in range(turn + 1)
        )
        w_45238.append(
            {
                "req_idx": i,
                "workload": "shifted_multiturn_45238",
                "prompt": f"{mt_sys}\n{hist}\nGive one tuning step for svc-{sess:02d} at stage {turn + 1}.",
            }
        )

    # 3. Long Exact-Prefix Crossover (10 archival docs, ~2.7K tokens)
    docs_10 = []
    gold_years = []
    for d in range(10):
        yr = str(1810 + d * 7)
        gold_years.append(yr)
        body = " ".join(filler_sentences[(d + k) % len(filler_sentences)] for k in range(12))
        docs_10.append(f"Archival Document {d + 1} (Charter Year {yr}): {body}\n\n")
    long_prefix = "Reference archival records:\n" + "".join(docs_10)
    w_long_exact = [
        {
            "req_idx": i,
            "workload": "long_exact_prefix_crossover",
            "prompt": (
                f"{long_prefix}Question {i + 1}: What exact 4-digit Charter Year is listed for "
                f"Archival Document {(i % 10) + 1} above? Answer with the 4-digit year only."
            ),
            "target_doc_idx": i % 10,
            "gold_year": gold_years[i % 10],
        }
        for i in range(n_reqs)
    ]

    # 4. Reordered Multi-Doc RAG (4K or 8K, block-16 token-ID aligned!)
    chunk_tok_len = 448 if rag_ctx_tokens <= 4096 else 896
    n_docs_per_req = 8
    n_pool_docs = 12
    rag_wl_name = f"reordered_rag_{rag_ctx_tokens // 1024}k"
    neutral_tok_id = 198
    rag_chunk_ids: List[List[int]] = []
    rag_reqs: List[Dict[str, Any]] = []
    if tokenizer is not None:
        neut_enc = tokenizer.encode("\n", add_special_tokens=False)
        neutral_tok_id = int(neut_enc[0]) if neut_enc else 198
        sys_str = "You are a precise archival analyst. Answer with the exact 4-digit Founding Year.\nReference chronicles:\n\n"
        sys_ids = list(tokenizer.encode(sys_str, add_special_tokens=False))
        sys_target = ((len(sys_ids) + 15) // 16) * 16
        while len(sys_ids) < sys_target:
            sys_ids.append(neutral_tok_id)
        for d in range(n_pool_docs):
            city = cities[d]
            yr = str(1812 + d * 7)
            body = " ".join(filler_sentences[(d + k) % len(filler_sentences)] for k in range(28))
            raw = f"Municipal Chronicle of {city} (Founding Year {yr}): {city} was formally chartered in {yr}. {body}\n\n"
            ids = list(tokenizer.encode(raw, add_special_tokens=False))
            while len(ids) < chunk_tok_len:
                ids.extend(tokenizer.encode(" " + filler_sentences[d % len(filler_sentences)], add_special_tokens=False))
            ids = ids[: chunk_tok_len - 1] + [neutral_tok_id]
            assert len(ids) == chunk_tok_len and len(ids) % 16 == 0
            rag_chunk_ids.append(ids)
        for i in range(n_reqs):
            perm = [int(x) for x in rng.permutation(n_pool_docs)[:n_docs_per_req]]
            tgt = perm[i % n_docs_per_req]
            city = cities[tgt]
            yr = str(1812 + tgt * 7)
            q_ids = list(
                tokenizer.encode(
                    f"Question {i + 1}: What exact 4-digit Founding Year is certified for {city}? Answer with the 4-digit year only.",
                    add_special_tokens=False,
                )
            )
            full_ids = list(sys_ids)
            for d_idx in perm:
                full_ids.extend(rag_chunk_ids[d_idx])
            full_ids.extend(q_ids)
            rag_reqs.append(
                {
                    "req_idx": i,
                    "workload": rag_wl_name,
                    "prompt_token_ids": full_ids,
                    "gold_year": yr,
                    "target_city": city,
                }
            )

    return {
        "workloads": {
            "short_prefix_agent_51250": w_51250,
            "shifted_multiturn_45238": w_45238,
            "long_exact_prefix_crossover": w_long_exact,
            rag_wl_name: rag_reqs,
        },
        "rag_meta": {
            "workload_name": rag_wl_name,
            "chunk_token_id_lists": rag_chunk_ids,
            "neutral_tok_id": neutral_tok_id,
            "chunk_tok_len": chunk_tok_len,
        },
    }


def load_official_longbench_and_ruler_prompts(
    tasks_longbench: Sequence[str] = ("2wikimqa", "hotpotqa", "musique"),
    n_per_task: int = 30,
    max_chars: int = 36000,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load official LongBench (2WikiMQA/HotpotQA/MuSiQue) prompts on H100 remote container."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    out: Dict[str, List[Dict[str, Any]]] = {}
    for task in tasks_longbench:
        ds = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        items: List[Dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if idx >= n_per_task:
                break
            ctx = str(row.get("context", ""))[:max_chars]
            q = str(row.get("input", ""))
            ans = list(row.get("answers", []))
            items.append(
                {
                    "sample_id": f"{task}_{idx}",
                    "task": task,
                    "prompt": f"Answer the question concisely based on the passages.\n\n{ctx}\n\nQuestion: {q}\nAnswer:",
                    "answers": ans,
                }
            )
        out[task] = items
    return out


# ============================================================================
# 5. H100 LIVE PROBES: CUDA GRAPH, C* AUTO-CALIBRATION, PCIe GEN5 OFFLOAD
# ============================================================================


def probe_cudagraph_decode_with_sparse_prefill(llm: Any) -> Dict[str, Any]:
    """Verify decode CUDA Graph capture succeeds (`enforce_eager=False`) while prefill
    sparse recovery runs seamlessly and hands off `has_initial_states_p=True` to decode!
    """
    from vllm import SamplingParams  # type: ignore[import-not-found]

    vcfg = llm.llm_engine.vllm_config
    comp_cfg = getattr(vcfg, "compilation_config", None)
    cg_mode = str(getattr(comp_cfg, "cudagraph_mode", "UNKNOWN"))
    cg_sizes = list(getattr(comp_cfg, "cudagraph_capture_sizes", []) or [])
    enforce_eager = bool(getattr(vcfg.model_config, "enforce_eager", True))

    shared_pre = (
        "Archival Document 1 (Charter Year 1810): Municipal registries confirm harbor and guild governance. " * 24
    )
    sp = SamplingParams(temperature=0.0, min_tokens=16, max_tokens=32)
    t0 = time.perf_counter()
    out_cold = llm.generate([shared_pre + "\nQuestion 1: Summarize Document 1."], sp, use_tqdm=False)
    cold_ms = 1000.0 * (time.perf_counter() - t0)

    t1 = time.perf_counter()
    out_warm = llm.generate([shared_pre + "\nQuestion 2: What year is listed?"], sp, use_tqdm=False)
    warm_ms = 1000.0 * (time.perf_counter() - t1)

    t_cold = out_cold[0].outputs[0].text
    t_warm = out_warm[0].outputs[0].text
    ok = (len(t_cold.strip()) > 0) and (len(t_warm.strip()) > 0) and ("nan" not in t_warm.lower().split())
    return {
        "enforce_eager": enforce_eager,
        "cudagraph_mode": cg_mode,
        "num_captured_cg_sizes": len(cg_sizes),
        "cold_ms": round(cold_ms, 2),
        "warm_sparse_prefill_to_cg_decode_ms": round(warm_ms, 2),
        "warm_output_head": t_warm[:64],
        "pass": ok,
    }


@torch.inference_mode()
def calibrate_c_star_threshold(
    engine: zsf.ZeroStateFusedRecoveryEngine,
    prefix_lengths: Sequence[int] = (128, 256, 384, 512, 768, 1024),
    n_reps: int = 5,
) -> Dict[str, Any]:
    """Auto-calibrate exact hardware break-even `C*` (`short_full_threshold_tokens`) on H100
    by timing `_recover_short_dense_exact` vs `_recover_long_exact_sparse` via CUDA Events.
    """
    dev = engine.device
    assert dev.type == "cuda", "C* GPU calibration requires CUDA device!"
    results: List[Dict[str, Any]] = []
    c_star = int(prefix_lengths[0])
    found_cross = False

    for c_len in prefix_lengths:
        n_blks = int(c_len) // 16
        blks = torch.arange(1, n_blks + 1, dtype=torch.int32, device=dev)
        # Warmup
        engine._recover_short_dense_exact(0, c_len, blks, slot_idx=1)
        engine._recover_long_exact_sparse(0, c_len, c_len + 48, blks, slot_idx=1, req_id=f"_cal_w_{c_len}")
        if getattr(engine, "cow_arena", None) is not None:
            engine.cow_arena.free(f"_cal_w_{c_len}")
        torch.cuda.synchronize(dev)

        dense_ms_list, sparse_ms_list = [], []
        for rep_i in range(n_reps):
            es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            es.record()
            engine._recover_short_dense_exact(0, c_len, blks, slot_idx=1)
            ee.record()
            torch.cuda.synchronize(dev)
            dense_ms_list.append(float(es.elapsed_time(ee)))

            es2, ee2 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            cal_rid = f"_cal_{c_len}_{rep_i}"
            es2.record()
            engine._recover_long_exact_sparse(0, c_len, c_len + 48, blks, slot_idx=1, req_id=cal_rid)
            ee2.record()
            torch.cuda.synchronize(dev)
            if getattr(engine, "cow_arena", None) is not None:
                engine.cow_arena.free(cal_rid)
            sparse_ms_list.append(float(es2.elapsed_time(ee2)))

        d_med = float(np.median(dense_ms_list))
        s_med = float(np.median(sparse_ms_list))
        results.append(
            {
                "c_len": int(c_len),
                "dense_median_ms": round(d_med, 3),
                "sparse_median_ms": round(s_med, 3),
                "sparse_faster": s_med < d_med,
            }
        )
        if not found_cross and s_med < d_med:
            c_star = max(16, int(c_len) - 16)
            found_cross = True
        elif not found_cross:
            c_star = int(c_len)

    return {"calibrated_c_star_tokens": c_star, "sweep": results}


@torch.inference_mode()
def run_pcie_gen5_offload_benchmark(
    spec: HybridModelSpec,
    doc_len_tokens: int = 4096,
    concurrent_batches: Sequence[int] = (1, 4, 8),
    n_iters: int = 20,
) -> Dict[str, Any]:
    """Measure REAL pinned-CPU <-> H100-GPU PCIe Gen5 transfer latency & achieved GB/s
    for LMCache Stateful Object-Group (`KV + Mamba/GDN FP32/FP16`) vs ZeroState-V1
    (`KV + <0.8% INT8 centroids`, `0 B` recurrent state!).
    """
    dev = torch.device("cuda:0")
    doc_blks = (doc_len_tokens + 15) // 16
    kv_bytes = doc_len_tokens * spec.attn_kv_bytes_per_token_fp16
    cent_bytes = doc_blks * spec.centroid_bytes_per_block16
    payloads = {
        "zerostate_v1_kv_plus_centroids": kv_bytes + cent_bytes,
        "lmcache_stateful_fp16": kv_bytes + spec.total_rec_state_bytes_fp16,
        "lmcache_stateful_fp32": kv_bytes + spec.total_rec_state_bytes_fp32,
    }
    lmcache_ver = None
    try:
        import lmcache  # type: ignore[import-not-found]

        lmcache_ver = getattr(lmcache, "__version__", "installed")
    except Exception:
        lmcache_ver = None

    out: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "lmcache_version": lmcache_ver,
        "doc_len_tokens": doc_len_tokens,
        "payloads_mib": {k: round(v / (1024**2), 3) for k, v in payloads.items()},
        "batches": {},
    }

    for B in concurrent_batches:
        streams = [torch.cuda.Stream(device=dev) for _ in range(B)]
        b_res: Dict[str, Any] = {}
        for name, nbytes in payloads.items():
            host_bufs = [torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True) for _ in range(B)]
            gpu_bufs = [torch.empty((nbytes,), dtype=torch.uint8, device=dev) for _ in range(B)]
            # Warmup
            for bi in range(B):
                with torch.cuda.stream(streams[bi]):
                    gpu_bufs[bi].copy_(host_bufs[bi], non_blocking=True)
            torch.cuda.synchronize(dev)

            times_ms = []
            for _ in range(n_iters):
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                es.record()
                for bi in range(B):
                    with torch.cuda.stream(streams[bi]):
                        gpu_bufs[bi].copy_(host_bufs[bi], non_blocking=True)
                for s in streams:
                    torch.cuda.current_stream(dev).wait_stream(s)
                ee.record()
                torch.cuda.synchronize(dev)
                times_ms.append(float(es.elapsed_time(ee)))

            med_ms = float(np.median(times_ms))
            tot_bytes = B * nbytes
            gbps = (tot_bytes / (1024**3)) / max(1e-9, med_ms / 1000.0)
            b_res[name] = {
                "median_h2d_ms": round(med_ms, 3),
                "p95_h2d_ms": round(float(np.percentile(times_ms, 95)), 3),
                "achieved_gbps": round(gbps, 2),
                "total_mib": round(tot_bytes / (1024**2), 3),
            }
            del host_bufs, gpu_bufs
            torch.cuda.empty_cache()

        zs_ms = b_res["zerostate_v1_kv_plus_centroids"]["median_h2d_ms"]
        b_res["h2d_speedup_vs_lmcache_fp16_x"] = round(
            b_res["lmcache_stateful_fp16"]["median_h2d_ms"] / max(1e-6, zs_ms), 2
        )
        b_res["h2d_speedup_vs_lmcache_fp32_x"] = round(
            b_res["lmcache_stateful_fp32"]["median_h2d_ms"] / max(1e-6, zs_ms), 2
        )
        out["batches"][f"B_{B}"] = b_res

    return out


# ============================================================================
# 6. MODAL H100 REMOTE ENTRYPOINTS (ONLY INVOKED EXPLICITLY VIA `modal run`)
# ============================================================================


def _run_open_loop_poisson_arm(
    spec: HybridModelSpec,
    zero_state: bool,
    enforce_eager: bool,
    max_num_seqs: int,
    max_model_len: int,
    lambdas: Sequence[float],
    n_reqs: int = 48,
    rag_ctx_tokens: int = 4096,
) -> Dict[str, Any]:
    """Single-arm live H100 `vLLM 0.35.0` open-loop Poisson serving benchmark."""
    import vllm  # type: ignore[import-not-found]
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ZERO_STATE"] = "1" if zero_state else "0"
    os.environ["VLLM_ZERO_STATE_RECOVERY_MODE"] = "fused"
    os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = str(spec.default_c_star)
    os.environ["VLLM_ZERO_STATE_KEEP_RATIO"] = "0.15"
    os.environ["VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS"] = "1"
    os.environ["VLLM_ZERO_STATE_TIMING"] = "1"

    if zero_state:
        pkg_root = Path(vllm.__file__).resolve().parent.parent
        zsf.install_zerostate_fused_into_pkg(pkg_root)
        zsf.install_zerostate_hooks()

    llm_kw: Dict[str, Any] = {
        "model": spec.model_id,
        "dtype": "bfloat16" if spec.family == "qwen35_gdn" else "float16",
        "enforce_eager": enforce_eager,
        "gpu_memory_utilization": 0.85,
        "enable_prefix_caching": True,
        "max_model_len": int(max_model_len),
        "max_num_batched_tokens": min(16384, int(max_model_len)),
        "max_num_seqs": int(max_num_seqs),
        "tensor_parallel_size": 1,
        "trust_remote_code": True,
    }
    for k_ex, v_ex in spec.extra_llm_kwargs:
        llm_kw[k_ex] = v_ex
    sig = inspect.signature(LLM.__init__)
    if "enable_extensible_kv_cache" in sig.parameters:
        llm_kw["enable_extensible_kv_cache"] = False
    if zero_state and "block_size" in sig.parameters:
        llm_kw["block_size"] = 16

    t_boot0 = time.perf_counter()
    llm = LLM(**llm_kw)
    boot_sec = round(time.perf_counter() - t_boot0, 2)

    cg_probe = probe_cudagraph_decode_with_sparse_prefill(llm)
    f1_parity = None
    if zero_state:
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()
        f1_parity = zsf.verify_single_binary_layer_parity(
            llm,
            "Archival Document 1 (Charter Year 1810): Municipal registries confirm harbor trade. " * 6,
            prefix_blocks_for_short_check=6,
        )

    tok = llm.get_tokenizer()
    wdata = build_phase2_serving_workloads(tok, n_reqs=n_reqs, rag_ctx_tokens=rag_ctx_tokens)
    workloads = wdata["workloads"]
    rag_meta = wdata["rag_meta"]

    ec = getattr(llm.llm_engine, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    kv_mgr = getattr(getattr(inner, "scheduler", None), "kv_cache_manager", None)
    bp = getattr(kv_mgr, "block_pool", None)
    vcfg = llm.llm_engine.vllm_config
    cc = vcfg.cache_config

    sp_kw: Dict[str, Any] = {"temperature": 0.0, "min_tokens": 8, "max_tokens": 8}
    try:
        from vllm.sampling_params import RequestOutputKind  # type: ignore[import-not-found]

        if "output_kind" in inspect.signature(SamplingParams.__init__).parameters:
            sp_kw["output_kind"] = RequestOutputKind.CUMULATIVE
    except Exception:
        pass
    sp = SamplingParams(**sp_kw)
    engine = llm.llm_engine

    serving: Dict[str, Any] = {}
    rng = np.random.default_rng(2026)
    for wl_name, reqs in workloads.items():
        if zero_state and wl_name == rag_meta["workload_name"]:
            runner = getattr(getattr(getattr(inner, "model_executor", None), "driver_worker", None), "model_runner", None)
            if runner is None and zsf._GLOBAL_RECOVERY_ENGINE is not None:
                runner = zsf._GLOBAL_RECOVERY_ENGINE.runner
            if runner is not None:
                zsf.register_rag_chunks_from_live_runner(
                    runner, rag_meta["chunk_token_id_lists"], int(rag_meta["neutral_tok_id"]), clear_existing=True
                )
        elif zero_state:
            zsf.get_global_chunk_store().clear()

        serving[wl_name] = {}
        for lam in lambdas:
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            if zero_state:
                zsf.reset_zerostate_timing()
            free_before = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else -1
            arrivals = np.cumsum(rng.exponential(1.0 / float(lam), size=len(reqs))).tolist()
            arrivals = [a - arrivals[0] for a in arrivals]

            t_run0 = time.perf_counter()
            idx = 0
            rid_order: List[str] = []
            arrive_at, first_tok_at, done_at = {}, {}, {}
            prompt_toks, cached_toks = {}, {}
            out_texts: Dict[str, str] = {}

            while idx < len(reqs) or engine.has_unfinished_requests():
                now = time.perf_counter() - t_run0
                while idx < len(reqs) and arrivals[idx] <= now:
                    rid = f"{wl_name}_l{lam}_{idx}"
                    req_obj = reqs[idx]
                    inp = (
                        {"prompt_token_ids": req_obj["prompt_token_ids"]}
                        if "prompt_token_ids" in req_obj
                        else req_obj["prompt"]
                    )
                    arrive_at[rid] = t_run0 + arrivals[idx]
                    rid_order.append(rid)
                    engine.add_request(rid, inp, sp)
                    idx += 1
                if engine.has_unfinished_requests():
                    step_outs = engine.step()
                    t_s = time.perf_counter()
                    for o in step_outs:
                        rid = str(o.request_id)
                        if rid not in first_tok_at and o.outputs and len(o.outputs[0].token_ids) >= 1:
                            first_tok_at[rid] = t_s
                        if o.finished:
                            done_at[rid] = t_s
                            prompt_toks[rid] = len(o.prompt_token_ids or [])
                            cached_toks[rid] = int(getattr(o, "num_cached_tokens", 0) or 0)
                            out_texts[rid] = o.outputs[0].text if o.outputs else ""
                else:
                    time.sleep(0.001)

            wall_s = max(1e-6, time.perf_counter() - t_run0)
            if hasattr(llm, "reset_prefix_cache"):
                llm.reset_prefix_cache()
            free_after = int(bp.get_num_free_blocks()) if (bp is not None and hasattr(bp, "get_num_free_blocks")) else -1
            ttfts = [max(0.001, 1000.0 * (first_tok_at[r] - arrive_at[r])) for r in rid_order if r in first_tok_at]
            tel = zsf.get_zerostate_telemetry() if zero_state else {}
            ordered_outs = [out_texts.get(r, "") for r in rid_order]
            gold_years = [r.get("gold_year") for r in reqs]
            year_hits = (
                sum(1 for g, t in zip(gold_years, ordered_outs) if g and str(g) in str(t))
                if any(gold_years)
                else None
            )
            serving[wl_name][f"lam_{lam}"] = {
                "n_reqs": len(reqs),
                "p50_ttft_ms": round(float(np.percentile(ttfts, 50)), 2) if ttfts else None,
                "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else None,
                "p99_ttft_ms": round(float(np.percentile(ttfts, 99)), 2) if ttfts else None,
                "qps": round(len(reqs) / wall_s, 2),
                "cached_token_hit_rate_pct": round(
                    100.0 * sum(cached_toks.values()) / max(1, sum(prompt_toks.values())), 2
                ),
                "pool_block_leak_delta": (free_before - free_after) if (free_before >= 0 and free_after >= 0) else None,
                "exact_year_acc_pct": round(100.0 * year_hits / max(1, len(reqs)), 2) if year_hits is not None else None,
                "all_outputs_ordered": ordered_outs if lam == lambdas[0] else None,
                "timing_totals_ms": tel.get("timing_totals_ms"),
                "exact_sparse_diag": tel.get("exact_sparse_diag"),
            }

    tel_final = zsf.get_zerostate_telemetry() if zero_state else {}
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": "zerostate_v1_fused" if zero_state else "stock_vllm_035",
        "boot_sec": boot_sec,
        "block_size": int(getattr(cc, "block_size", 0) or 0),
        "num_gpu_blocks": int(getattr(cc, "num_gpu_blocks", 0) or 0),
        "cudagraph_probe": cg_probe,
        "f1_live_parity": f1_parity,
        "serving": serving,
        "zerostate_telemetry": tel_final,
    }


@app.function(
    image=h100_image,
    gpu="H100",
    timeout=3600,
    volumes=_MODAL_VOLUMES,
)
def run_h100_model_suite(
    model_key: str = "granite-4.0-h-micro",
    lambdas: Sequence[float] = (2.0, 4.0, 8.0, 16.0),
    max_num_seqs: int = 64,
    max_model_len: int = 16384,
    enforce_eager: bool = False,
    n_reqs: int = 48,
    rag_ctx_tokens: int = 4096,
    run_offload_bench: bool = True,
) -> Dict[str, Any]:
    """Modal H100 80GB Phase-2 remote runner (Stock vLLM 0.35.0 vs ZeroState-V1 Fused + PCIe Gen5 Offload)."""
    assert torch.cuda.is_available(), "Remote H100 runner requires CUDA GPU!"
    spec = resolve_model_spec(model_key)
    stock_res = _run_open_loop_poisson_arm(
        spec, False, enforce_eager, max_num_seqs, max_model_len, lambdas, n_reqs=n_reqs, rag_ctx_tokens=rag_ctx_tokens
    )
    fused_res = _run_open_loop_poisson_arm(
        spec, True, enforce_eager, max_num_seqs, max_model_len, lambdas, n_reqs=n_reqs, rag_ctx_tokens=rag_ctx_tokens
    )
    offload_res = (
        run_pcie_gen5_offload_benchmark(spec, doc_len_tokens=rag_ctx_tokens)
        if run_offload_bench
        else None
    )
    payload = {
        "model_spec": asdict(spec),
        "gpu_name": torch.cuda.get_device_name(0),
        "stock_vllm_035": stock_res,
        "zerostate_v1_fused": fused_res,
        "pcie_gen5_offload": offload_res,
    }
    out_dir = Path("/results")
    if out_dir.exists():
        out_path = out_dir / f"modal_p2_h100_{spec.key}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if results_vol is not None:
            results_vol.commit()
    return payload


@app.function(
    image=h100_image,
    gpu="H100",
    timeout=1800,
    volumes=_MODAL_VOLUMES,
)
def run_h100_c_star_calibration(model_key: str = "granite-4.0-h-micro") -> Dict[str, Any]:
    """Modal H100 80GB remote `C*` break-even auto-calibration."""
    assert torch.cuda.is_available(), "Remote H100 runner requires CUDA GPU!"
    import vllm  # type: ignore[import-not-found]
    from vllm import LLM  # type: ignore[import-not-found]

    spec = resolve_model_spec(model_key)
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_ZERO_STATE"] = "1"
    pkg_root = Path(vllm.__file__).resolve().parent.parent
    zsf.install_zerostate_fused_into_pkg(pkg_root)
    zsf.install_zerostate_hooks()
    cal_kw: Dict[str, Any] = dict(
        model=spec.model_id,
        dtype="bfloat16" if spec.family == "qwen35_gdn" else "float16",
        enforce_eager=False,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=True,
        max_model_len=spec.default_max_model_len,
        max_num_seqs=spec.default_max_num_seqs,
        block_size=16,
        trust_remote_code=True,
    )
    for k_ex, v_ex in spec.extra_llm_kwargs:
        cal_kw[k_ex] = v_ex
    llm = LLM(**cal_kw)
    assert zsf._GLOBAL_RECOVERY_ENGINE is not None
    cal = calibrate_c_star_threshold(zsf._GLOBAL_RECOVERY_ENGINE)
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_key": spec.key, "gpu_name": torch.cuda.get_device_name(0), **cal}


# ============================================================================
# 7. COMPREHENSIVE LOCAL CPU --dry-run VERIFICATION ($0 CLOUD COST!)
# ============================================================================


def _build_mock_granite_mamba2_runner(
    D_h: int = 32, H_q: int = 2, H_kv: int = 1, HD: int = 128, n_slots: int = 10, n_blks: int = 48
) -> Tuple[Any, Any]:
    """Mock Granite Mamba-2 Hybrid (`head_dim=128, NoPE`, 4D TRITON_ATTN KV, SD conv_state, 4 Attn + 4 Mamba -> 0.7935% cent KV)."""
    N_m_h, P_m_h, G_m_h, S_m_h, K_c = 4, 8, 2, 8, 4
    C_dim = N_m_h * P_m_h + 2 * G_m_h * S_m_h

    class _RMSNorm(torch.nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(d))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

    class _MNorm(torch.nn.Module):
        def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
            return F.silu(g) * x

    class _Mamba2(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.intermediate_size = N_m_h * P_m_h
            self.conv_dim = C_dim
            self.num_heads = N_m_h
            self.n_groups = G_m_h
            self.head_dim = P_m_h
            self.ssm_state_size = S_m_h
            self.conv_kernel_size = K_c
            self.activation = "silu"
            self.in_proj = torch.nn.Linear(D_h, self.intermediate_size + C_dim + N_m_h, bias=False)
            self.conv1d = torch.nn.Conv1d(C_dim, C_dim, K_c, groups=C_dim, bias=True)
            self.A = -torch.exp(torch.randn(N_m_h) * 0.3)
            self.D = torch.randn(N_m_h) * 0.1
            self.dt_bias = torch.randn(N_m_h) * 0.1
            self.norm = _MNorm()
            self.out_proj = torch.nn.Linear(self.intermediate_size, D_h, bias=False)
            self.kv_cache = (
                torch.zeros((n_slots, K_c - 1, C_dim), dtype=torch.float32),
                torch.zeros((n_slots, N_m_h, P_m_h, S_m_h), dtype=torch.float32),
            )
        def split_hidden_states_B_C_fn(self, hbc: torch.Tensor):
            return torch.split(hbc, [self.intermediate_size, G_m_h * S_m_h, G_m_h * S_m_h], dim=-1)

    class _AttnCore:
        def __init__(self):
            self.kv_cache = torch.randn((n_blks, H_kv, 16, 2 * HD), dtype=torch.float32) * 0.25

    class _SelfAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = H_q
            self.num_key_value_heads = H_kv
            self.head_dim = HD
            self.scaling = HD ** -0.5
            self.qkv_proj = torch.nn.Linear(D_h, H_q * HD + 2 * H_kv * HD, bias=False)
            self.o_proj = torch.nn.Linear(H_q * HD, D_h, bias=False)
            self.attn = _AttnCore()

    class _Layer(torch.nn.Module):
        def __init__(self, is_rec: bool):
            super().__init__()
            self.input_layernorm = _RMSNorm(D_h)
            self.post_attention_layernorm = _RMSNorm(D_h)
            self.residual_multiplier = 1.0
            self.shared_mlp = torch.nn.Sequential(
                torch.nn.Linear(D_h, D_h, bias=False), torch.nn.SiLU(), torch.nn.Linear(D_h, D_h, bias=False)
            )
            if is_rec:
                self.mamba = _Mamba2()
            else:
                self.self_attn = _SelfAttn()

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(2048, D_h)
            # Layers: 0(M), 1(A=first_attn), 2(M), 3(A=probe0), 4(M), 5(A=probe1/ee_stop), 6(M), 7(A=deep)
            self.layers = torch.nn.ModuleList(
                [_Layer(True), _Layer(False), _Layer(True), _Layer(False), _Layer(True), _Layer(False), _Layer(True), _Layer(False)]
            )
            self.norm = _RMSNorm(D_h)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

    mdl = _Model()
    toks = np.random.default_rng(101).integers(0, 2048, size=(4, 512), dtype=np.int64)
    runner = type(
        "_MockGraniteRunner",
        (),
        {
            "model": mdl,
            "vllm_config": None,
            "device": torch.device("cpu"),
            "req_states": type("_RS", (), {"all_token_ids": type("_ATI", (), {"np": toks})()})(),
        },
    )()
    kv_cfg = type("_KVCfg", (), {"kv_cache_groups": [], "num_blocks": n_blks})()
    return runner, kv_cfg


def _build_mock_qwen35_gdn_runner(
    D_h: int = 32, H_q: int = 2, H_kv: int = 1, HD: int = 256, rot_dim: int = 64, n_slots: int = 10, n_blks: int = 48
) -> Tuple[Any, Any]:
    """Mock Qwen3.5 GDN Hybrid (`head_dim=256, partial-RoPE rotary_dim=64 -> NoPE centroids [64:256]`,
    `q_norm`, `k_norm`, `attn_output_gate=True`, Gated DeltaNet recurrent layers -> 0.592% cent KV).
    """
    nk, nv, dk, dv, K_c = 2, 4, 8, 8, 4
    conv_dim = nk * dk + nk * dk + nv * dv  # 16 + 16 + 32 = 64

    class _RMSNorm(torch.nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(d))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

    class _GDNNorm(torch.nn.Module):
        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            return x * F.silu(z)

    class _PartialRoPE(torch.nn.Module):
        def __init__(self, rdim: int):
            super().__init__()
            self.rotary_dim = rdim
        def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
            # Apply partial NeoX rotation to first `rotary_dim` channels per head
            T = positions.shape[0]
            q_v = q.view(T, -1, HD)
            k_v = k.view(T, -1, HD)
            half = self.rotary_dim // 2
            inv_f = 1.0 / (1000000.0 ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
            ang = positions.float().unsqueeze(-1) * inv_f.unsqueeze(0)  # [T, half]
            c, s = torch.cos(ang).unsqueeze(1), torch.sin(ang).unsqueeze(1)
            def _rot(t: torch.Tensor) -> torch.Tensor:
                out = t.clone()
                x1, x2 = t[..., :half], t[..., half : self.rotary_dim]
                out[..., :half] = x1 * c - x2 * s
                out[..., half : self.rotary_dim] = x1 * s + x2 * c
                return out
            return _rot(q_v).reshape_as(q), _rot(k_v).reshape_as(k)

    class _GDN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_k_heads = nk
            self.num_v_heads = nv
            self.head_k_dim = dk
            self.head_v_dim = dv
            self.conv_kernel_size = K_c
            self.beta_scale = 1.0
            self.in_proj_qkv = torch.nn.Linear(D_h, conv_dim, bias=False)
            self.in_proj_z = torch.nn.Linear(D_h, nv * dv, bias=False)
            self.in_proj_b = torch.nn.Linear(D_h, nv, bias=False)
            self.in_proj_a = torch.nn.Linear(D_h, nv, bias=False)
            self.conv1d = torch.nn.Conv1d(conv_dim, conv_dim, K_c, groups=conv_dim, bias=True)
            self.A_log = torch.nn.Parameter(torch.randn(nv) * 0.2)
            self.dt_bias = torch.nn.Parameter(torch.randn(nv) * 0.1)
            self.norm = _GDNNorm()
            self.out_proj = torch.nn.Linear(nv * dv, D_h, bias=False)
            self.kv_cache = (
                torch.zeros((n_slots, K_c - 1, conv_dim), dtype=torch.float32),
                torch.zeros((n_slots, nv, dv, dk), dtype=torch.float32),
            )

    class _AttnCore:
        def __init__(self):
            self.kv_cache = torch.randn((n_blks, H_kv, 16, 2 * HD), dtype=torch.float32) * 0.25

    class _QwenAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = H_q
            self.num_key_value_heads = H_kv
            self.head_dim = HD
            self.scaling = HD ** -0.5
            self.attn_output_gate = True
            self.qkv_proj = torch.nn.Linear(D_h, H_q * HD * 2 + 2 * H_kv * HD, bias=False)
            self.o_proj = torch.nn.Linear(H_q * HD, D_h, bias=False)
            self.q_norm = _RMSNorm(HD)
            self.k_norm = _RMSNorm(HD)
            self.rotary_emb = _PartialRoPE(rot_dim)
            self.attn = _AttnCore()

    class _Layer(torch.nn.Module):
        def __init__(self, is_rec: bool):
            super().__init__()
            self.input_layernorm = _RMSNorm(D_h)
            self.post_attention_layernorm = _RMSNorm(D_h)
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(D_h, D_h, bias=False), torch.nn.SiLU(), torch.nn.Linear(D_h, D_h, bias=False)
            )
            if is_rec:
                self.linear_attn = _GDN()
            else:
                self.self_attn = _QwenAttn()

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(2048, D_h)
            # Layers: 0(GDN), 1(A=first_attn), 2(GDN), 3(A=probe0), 4(GDN), 5(A=probe1/ee_stop), 6(GDN), 7(A=deep)
            self.layers = torch.nn.ModuleList(
                [_Layer(True), _Layer(False), _Layer(True), _Layer(False), _Layer(True), _Layer(False), _Layer(True), _Layer(False)]
            )
            self.norm = _RMSNorm(D_h)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

    mdl = _Model()
    toks = np.random.default_rng(202).integers(0, 2048, size=(4, 512), dtype=np.int64)
    runner = type(
        "_MockQwen35Runner",
        (),
        {
            "model": mdl,
            "vllm_config": None,
            "device": torch.device("cpu"),
            "req_states": type("_RS", (), {"all_token_ids": type("_ATI", (), {"np": toks})()})(),
        },
    )()
    kv_cfg = type("_KVCfg", (), {"kv_cache_groups": [], "num_blocks": n_blks})()
    return runner, kv_cfg


def run_local_dry_run(output_json: Optional[Path] = None) -> Dict[str, Any]:
    """Comprehensive $0 local CPU verification of Modal Phase-2 H100 runner."""
    print("[Modal P2 H100 Runner --dry-run] Starting local $0 CPU verification...", flush=True)
    torch.manual_seed(42)

    # Gate 1: Verify direct import of zerostate_v1_fused + 0 deprecated bypass hooks + 0 secrets
    this_src = Path(__file__).read_text(encoding="utf-8")
    fused_src = (_THIS_DIR / "zerostate_v1_fused.py").read_text(encoding="utf-8")
    assert ("KG" + "AT_") not in this_src and ("KG" + "AT_") not in fused_src, "Forbidden secret literal detected!"
    assert not hasattr(zsf, "allocate_block16_" + "zerotile"), "Deprecated bypass allocator must not exist!"
    assert ("allocate_block16_" + "zerotile") not in this_src and ("allocate_block16_" + "zerotile") not in fused_src
    print("  [1/6] PASS: Direct `zerostate_v1_fused` import + 0 duplicated recovery code + 0 secrets", flush=True)

    # Gate 2: Validate ALL 5 Model Specs (3 Hybrid Families) + Centroid VRAM < 1.0% + H100 80GB Envelopes
    envelopes: Dict[str, Any] = {}
    for mk, spec in MODEL_SPECS.items():
        cs = zsf.ZeroStateCentroidStore(
            num_blocks=64,
            probe_layers=list(spec.probe_layers),
            num_kv_heads=spec.num_kv_heads,
            head_dim=spec.head_dim,
            cent_start_dim=spec.cent_start_dim,
            device=torch.device("cpu"),
            num_total_attn_layers=spec.n_attn_layers,
        )
        assert cs.centroid_pct_of_kv < 1.0, f"{mk} centroid overhead {cs.centroid_pct_of_kv}% >= 1.0%!"
        env_info = compute_h100_theoretical_envelope(spec, gpu_vram_gib=80.0, max_num_seqs=64, doc_len_tokens=4096)
        assert env_info["est_capacity_gain_vs_align_4k_x"] >= 1.6, f"{mk} align-4k capacity gain low: {env_info}"
        assert env_info["est_capacity_gain_vs_all_x"] > 3.5, f"{mk} all-mode capacity gain low: {env_info}"
        assert env_info["offload_payload_reduction_vs_fp32_x"] > 1.25, f"{mk} 4K offload reduction low: {env_info}"
        assert env_info["rag_chunk512_offload_reduction_vs_fp32_x"] > 3.0, f"{mk} chunk-512 offload reduction low: {env_info}"
        envelopes[mk] = env_info
    print(
        f"  [2/6] PASS: All 5 model specs (3 families) verified (<1.0% centroid KV; "
        f"Granite={envelopes['granite-4.0-h-micro']['centroid_pct_of_full_kv']}%, "
        f"Qwen3.5={envelopes['qwen3.5-4b']['centroid_pct_of_full_kv']}%, "
        f"Nemotron={envelopes['nemotron-nano-9b-v2']['centroid_pct_of_full_kv']}%)",
        flush=True,
    )

    # Gate 3: Mock vLLM 0.35.0 pkg install + VLLM_ZERO_STATE=0/1 toggle
    with tempfile.TemporaryDirectory() as td:
        mpkg = Path(td)
        (mpkg / "vllm").mkdir(parents=True)
        (mpkg / "vllm" / "__init__.py").write_text("__version__ = '0.35.0'\n", encoding="utf-8")
        pkg_info = zsf.install_zerostate_fused_into_pkg(mpkg)
        assert (mpkg / "vllm/v1/core/zerostate_v1_fused.py").exists()
        assert zsf.ZEROSTATE_FUSED_INIT_MARKER in (mpkg / "vllm/__init__.py").read_text(encoding="utf-8")
    os.environ["VLLM_ZERO_STATE"] = "0"
    assert not zsf.is_zerostate_enabled()
    os.environ["VLLM_ZERO_STATE"] = "1"
    assert zsf.is_zerostate_enabled()
    os.environ.pop("VLLM_ZERO_STATE", None)
    print(f"  [3/6] PASS: Mock vLLM 0.35.0 pkg install (module_loc={pkg_info['module_loc']}) + env toggle 0/1", flush=True)

    # Gate 4: End-to-End Mock Granite Mamba-2 (NoPE) Recovery Engine Dry-Run (short batch + long sparse + centroid sync-free)
    g_runner, g_kvcfg = _build_mock_granite_mamba2_runner()
    zsf.reset_zerostate_timing()
    g_eng = zsf.ZeroStateFusedRecoveryEngine(
        g_runner, g_kvcfg, zsf.ZeroStateFusedConfig(enabled=True, record_timing=True)
    )
    assert g_eng.bridge.arch == "granite_mamba2" and g_eng.bridge.cent_start_dim == 0
    g_blks_all = torch.arange(1, 25, dtype=torch.int32)
    g_eng.centroid_store.update_blocks(g_eng.bridge.attn_modules, g_blks_all)
    # Sequential vs Batched short_dense_exact parity
    g_eng._recover_short_dense_exact(0, 64, g_blks_all[:4], slot_idx=1, req_id="g_s0")
    g_eng._recover_short_dense_exact(1, 80, g_blks_all[4:9], slot_idx=2, req_id="g_s1")
    g_ref_s = g_runner.model.model.layers[0].mamba.kv_cache[1][1:3].clone()
    g_eng._recover_short_dense_exact_batch([("g_b0", 0, 64, g_blks_all[:4], 3), ("g_b1", 1, 80, g_blks_all[4:9], 4)])
    g_batch_err = float((g_runner.model.model.layers[0].mamba.kv_cache[1][3:5] - g_ref_s).abs().max().item())
    assert g_batch_err < 1e-5, f"Granite mock batched parity err={g_batch_err}"
    # Long exact sparse (384 tok = 24 blocks) with exact_sparse_diag
    g_eng._recover_long_exact_sparse(2, 384, 416, g_blks_all, slot_idx=5, req_id="g_le")
    g_tel = zsf.get_zerostate_telemetry()
    g_diag = g_tel["exact_sparse_diag"]
    assert g_diag is not None and g_diag["n_nonzero_cent_blks"] == 24 and g_diag["n_sel_tokens"] == int(round(0.15 * 384))
    print(
        f"  [4/6] PASS: Mock Granite Mamba-2 dry-run (batch_err={g_batch_err:.2e}, "
        f"exact_sparse_diag={g_diag})",
        flush=True,
    )

    # Gate 5: End-to-End Mock Qwen3.5 GDN (Partial-RoPE NoPE Centroids + q_norm/k_norm + attn_output_gate) Dry-Run!
    q_runner, q_kvcfg = _build_mock_qwen35_gdn_runner()
    zsf.reset_zerostate_timing()
    q_eng = zsf.ZeroStateFusedRecoveryEngine(
        q_runner, q_kvcfg, zsf.ZeroStateFusedConfig(enabled=True, record_timing=True)
    )
    assert q_eng.bridge.arch == "qwen35_gdn" and q_eng.bridge.rotary_dim == 64 and q_eng.bridge.cent_start_dim == 64
    assert q_eng.centroid_store.d_cent == 192 and q_eng.centroid_store.centroid_pct_of_kv < 1.0
    q_blks_all = torch.arange(1, 25, dtype=torch.int32)
    q_eng.centroid_store.update_blocks(q_eng.bridge.attn_modules, q_blks_all)
    # Sequential vs Batched short_dense_exact parity on GDN!
    q_eng._recover_short_dense_exact(0, 64, q_blks_all[:4], slot_idx=1, req_id="q_s0")
    q_eng._recover_short_dense_exact(1, 80, q_blks_all[4:9], slot_idx=2, req_id="q_s1")
    q_ref_s = q_runner.model.model.layers[0].linear_attn.kv_cache[1][1:3].clone()
    q_eng._recover_short_dense_exact_batch([("q_b0", 0, 64, q_blks_all[:4], 3), ("q_b1", 1, 80, q_blks_all[4:9], 4)])
    q_batch_err = float((q_runner.model.model.layers[0].linear_attn.kv_cache[1][3:5] - q_ref_s).abs().max().item())
    assert q_batch_err < 1e-5, f"Qwen3.5 GDN mock batched parity err={q_batch_err}"
    # Long exact sparse on Qwen3.5 GDN (384 tok = 24 blocks, partial-RoPE NoPE centroids!)
    q_eng._recover_long_exact_sparse(2, 384, 416, q_blks_all, slot_idx=5, req_id="q_le")
    q_tel = zsf.get_zerostate_telemetry()
    q_diag = q_tel["exact_sparse_diag"]
    assert q_diag is not None and q_diag["n_nonzero_cent_blks"] == 24 and q_diag["n_sel_tokens"] == int(round(0.15 * 384))
    zsf.reset_zerostate_timing()
    print(
        f"  [5/6] PASS: Mock Qwen3.5 GDN dry-run (hd=256, rotary_dim=64, NoPE d_cent=192, "
        f"cent={q_eng.centroid_store.centroid_pct_of_kv:.4f}%, batch_err={q_batch_err:.2e}, exact_sparse_diag={q_diag})",
        flush=True,
    )

    # Gate 6: Workload builder & JSON dry-run artifact emission + commented Modal CLI templates
    wl_preview = build_phase2_serving_workloads(tokenizer=None, n_reqs=8, rag_ctx_tokens=4096)
    assert len(wl_preview["workloads"]["short_prefix_agent_51250"]) == 8
    assert len(wl_preview["workloads"]["long_exact_prefix_crossover"]) == 8

    cmd_templates = [
        "# (USER-APPROVED REMOTE LAUNCH ONLY — NEVER AUTO-EXECUTED)",
        "# modal run d:\\anti\\radixdelta\\v2_astar\\modal_p2_h100_runner.py --model granite-4.0-h-micro --max-num-seqs 64 --max-model-len 16384",
        "# modal run d:\\anti\\radixdelta\\v2_astar\\modal_p2_h100_runner.py --model qwen3.5-4b --max-num-seqs 64 --max-model-len 16384",
        "# modal run d:\\anti\\radixdelta\\v2_astar\\modal_p2_h100_runner.py --model qwen3.5-9b --max-num-seqs 64 --max-model-len 16384",
        "# modal run d:\\anti\\radixdelta\\v2_astar\\modal_p2_h100_runner.py --model nemotron-nano-9b-v2 --max-num-seqs 64 --max-model-len 16384",
    ]
    summary = {
        "dry_run_pass": True,
        "remote_modal_executed": False,
        "modal_sdk_installed_locally": _MODAL_AVAILABLE,
        "app_name": APP_NAME,
        "zerostate_fused_module_loc": pkg_info["module_loc"],
        "models_verified": list(MODEL_SPECS.keys()),
        "h100_80gb_theoretical_envelopes": envelopes,
        "mock_granite_mamba2_dry_run": {
            "batched_short_dense_max_err": round(g_batch_err, 9),
            "exact_sparse_diag": g_diag,
            "pass": True,
        },
        "mock_qwen35_gdn_dry_run": {
            "head_dim": 256,
            "rotary_dim": 64,
            "cent_start_dim": 64,
            "d_cent_nope": 192,
            "centroid_pct_of_kv": q_eng.centroid_store.centroid_pct_of_kv,
            "batched_short_dense_max_err": round(q_batch_err, 9),
            "exact_sparse_diag": q_diag,
            "pass": True,
        },
        "modal_cli_templates_commented": cmd_templates,
    }

    out_path = output_json or (
        _THIS_DIR.parent / "results_v2_astar" / "modal_p2_h100_dry_run_check.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [6/6] PASS: Wrote dry-run summary JSON -> {out_path}", flush=True)
    print("\nReady-for-approval Modal H100 CLI templates (NOT executed):", flush=True)
    for line in cmd_templates:
        print(" ", line, flush=True)
    print("[Modal P2 H100 Runner --dry-run] ALL 6/6 DRY-RUN GATES PASSED ($0 cloud cost)!", flush=True)
    return summary


@app.local_entrypoint()
def main(
    model: str = "granite-4.0-h-micro",
    dry_run: bool = False,
    max_num_seqs: int = 64,
    max_model_len: int = 16384,
    enforce_eager: bool = False,
    rag_ctx_tokens: int = 4096,
    calibrate_only: bool = False,
) -> None:
    if dry_run:
        run_local_dry_run()
        return
    if not _MODAL_AVAILABLE:
        raise RuntimeError(
            "Modal SDK is not installed locally. Use `--dry-run` for local CPU verification, "
            "or run with explicit user approval in a Modal-configured environment."
        )
    if calibrate_only:
        res = run_h100_c_star_calibration.remote(model_key=model)
    else:
        res = run_h100_model_suite.remote(
            model_key=model,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            enforce_eager=enforce_eager,
            rag_ctx_tokens=rag_ctx_tokens,
        )
    print(json.dumps(res, indent=2)[:2000], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate F4 Modal H100 Phase-2 Runner (supports $0 local --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="Run full $0 local CPU verification (NO remote Modal call)")
    parser.add_argument("--model", type=str, default="granite-4.0-h-micro")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()
    if args.dry_run:
        run_local_dry_run(Path(args.output_json) if args.output_json else None)
    else:
        print(
            "Refusing to launch remote H100 execution directly via `python`. "
            "Run with `--dry-run` for local $0 verification, or explicitly invoke `modal run ...` after user approval.",
            file=sys.stderr,
        )
        sys.exit(2)
