#!/usr/bin/env python3
"""Single-Binary ZeroState-V1 Fused Engine for live vLLM 0.35.x (VLLM_ZERO_STATE=1).

Fuses all three ZeroState-V1 pillars directly inside a single vLLM 0.35.0 process
(ZERO external HuggingFace adapter in VRAM, ZERO ZeroTile cold-chunk bypass):
  1. Stateless BlockPool(16) + EphemeralMambaScratchpad + Scheduler.no_mamba_split
     + MambaHybridModelState.prefix_caching=False (kills upstream stateful precopy/postprocess).
  2. Flat GPU ZeroStateCentroidStore (<1.0% Full KV, budgeted upfront) + content-hashed
     ZeroStateChunkStore compiled via `runner.model`'s OWN live weights (0 B Mamba/GDN state,
     0 B Layer-first_attn KV, 0 B h_ref) with zero-leak private RAG block allocation via
     vLLM 0.35.0's native `num_external_computed_tokens` + `delay_cache_blocks=True`.
  3. Native live reordered 3-stage pre-recovery (`Stage-1 -> Stage-0 -> Stage-2`) inside
     `MambaHybridModelState.preprocess_state` using `runner.model`'s own weights and native
     Triton `causal_conv1d_fn` + `mamba_chunk_scan_combined_varlen` (bit-exact `write_preroll=False`
     via `dt=-100.0`) / `chunk_gated_delta_rule` (bit-exact `g*wmask, beta*wmask`) + Turing-safe
     SDPA (explicit `repeat_interleave`, Turing-safe memory-efficient path).

Supports both Granite Mamba-2 (`GraniteMoeHybridForCausalLM`) and Qwen3.5 GDN
(`Qwen3_5ForConditionalGeneration` / `Qwen3NextForCausalLM`), and can be both installed into
`/tmp/vllm_v1_pkg/vllm/v1/core/zerostate_v1_fused.py` and imported directly for CPU self-tests.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# ============================================================================
# 1. CONFIGURATION, TELEMETRY & SHARED GLOBAL STATE
# ============================================================================


@dataclass
class ZeroStateFusedConfig:
    enabled: bool = False
    recovery_mode: str = "fused"  # "fused" | "w0_cold"
    keep_ratio: float = 0.15
    short_full_threshold_tokens: int = 384  # C* = 24 blocks of 16 (set 0 for forced-sparse)
    probe_max_q: int = 64
    warm_tail_tokens: int = 0
    enable_rag_chunks: bool = True
    record_timing: bool = True
    w_head: int = 4
    w_tail: int = 4
    stratified_floor: bool = True
    strat_window_blks: int = 16
    drift_monitor_enabled: bool = True
    max_keep_ratio: float = 0.30
    drift_depth_thresh: float = 0.50
    record_drift_telemetry: bool = True

    @classmethod
    def from_env(cls) -> "ZeroStateFusedConfig":
        enabled = os.environ.get("VLLM_ZERO_STATE", "0") == "1"
        mode = os.environ.get("VLLM_ZERO_STATE_RECOVERY_MODE", "fused").strip().lower()
        if mode not in ("fused", "w0_cold"):
            mode = "fused"
        base_r = float(os.environ.get("VLLM_ZERO_STATE_KEEP_RATIO", "0.15") or 0.15)
        max_r = max(base_r, float(os.environ.get("VLLM_ZERO_STATE_MAX_KEEP_RATIO", "0.30") or 0.30))
        return cls(
            enabled=enabled,
            recovery_mode=mode,
            keep_ratio=base_r,
            short_full_threshold_tokens=max(
                0, int(os.environ.get("VLLM_ZERO_STATE_SHORT_FULL_THRESH", "384") or 384)
            ),
            probe_max_q=max(1, int(os.environ.get("VLLM_ZERO_STATE_PROBE_MAX_Q", "64") or 64)),
            warm_tail_tokens=max(
                0, int(os.environ.get("VLLM_ZERO_STATE_WARM_TAIL", "0") or 0)
            ),
            enable_rag_chunks=os.environ.get("VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS", "1") == "1",
            record_timing=os.environ.get("VLLM_ZERO_STATE_TIMING", "1") == "1",
            stratified_floor=os.environ.get("VLLM_ZERO_STATE_STRATIFIED", "1") == "1",
            strat_window_blks=max(
                2, int(os.environ.get("VLLM_ZERO_STATE_STRAT_WINDOW_BLKS", "16") or 16)
            ),
            drift_monitor_enabled=os.environ.get("VLLM_ZERO_STATE_DRIFT_MONITOR", "1") == "1",
            max_keep_ratio=max_r,
            drift_depth_thresh=float(
                os.environ.get("VLLM_ZERO_STATE_DRIFT_DEPTH_THRESH", "0.50") or 0.50
            ),
            record_drift_telemetry=os.environ.get("VLLM_ZERO_STATE_DRIFT_TELEMETRY", "1") == "1",
        )


def is_zerostate_enabled() -> bool:
    return os.environ.get("VLLM_ZERO_STATE", "0") == "1"


def _warm_tail_tokens() -> int:
    return max(0, int(os.environ.get("VLLM_ZERO_STATE_WARM_TAIL", "0") or 0))


def _align_up(n: int, align: int = 4096) -> int:
    return ((int(n) + align - 1) // align) * align


ZEROSTATE_TELEMETRY: Dict[str, Any] = {
    "module": "zerostate_v1_fused",
    "patched_symbols": [],
    "hook_errors": [],
    "zs_slots": 19,
    "cold_guard_triggers": 0,
    "same_step_prefix_deferrals": 0,
    "centroid_table_bytes": 0,
    "full_kv_bytes": 0,
    "centroid_pct_of_kv": 0.0,
    "chunk_compile_ms": 0.0,
    "chunks_registered": 0,
    "rag_chunk_hits": 0,
    "rag_private_allocs": 0,
    "rag_private_frees": 0,
    "rag_private_oom_rollbacks": 0,
    "rag_leak_check": True,
    "zs_cow_blocks": 0,
    "zs_phys_attn_blocks": 0,
    "cow_allocs": 0,
    "cow_frees": 0,
    "cow_fallbacks": 0,
    "cow_active_reqs": 0,
    "cow_leak_check": True,
    "recovery_calls_short_dense": 0,
    "recovery_calls_exact_sparse": 0,
    "recovery_calls_rag_fused": 0,
    "recovery_calls_rag_w0_cold": 0,
    "timing_totals_ms": {
        "stage1_ms": 0.0,
        "int8_probe_ms": 0.0,
        "stage2_sparse_ms": 0.0,
        "chunk_scatter_ms": 0.0,
        "short_dense_recon_ms": 0.0,
        "centroid_update_ms": 0.0,
        "total_recovery_ms": 0.0,
    },
    "timing_records": [],
    "exact_sparse_diag": None,
    "drift_monitor": {
        "n_measured": 0,
        "n_escalated": 0,
        "mean_eff_r": 0.0,
        "mean_body_q75_depth": 0.0,
        "mean_k_deep_cos_drift": 0.0,
        "max_k_deep_cos_drift": 0.0,
    },
}

_COLD_SLOTS: Set[int] = set()
_MAMBA_LAYERS: Set[str] = set()
_INSTALLED: bool = False

# Non-blocking CUDA Event (or CPU perf_counter) deferred timing queue:
# Each entry: (metric_key, start_event_or_float, end_event_or_float, rec_list_or_None, add_to_total_recovery)
_PENDING_TIMING_EVENTS: List[Tuple[str, Any, Any, Optional[List[Dict[str, Any]]], bool]] = []
# Non-blocking GPU scalar drift queue: (scalar_tensor_or_None, rec_dict) — zero .item() inside live serving loop!
_PENDING_DRIFT_SAMPLES: List[Tuple[Optional[torch.Tensor], Dict[str, Any]]] = []

# RAG private-block coordination between KVCacheManager (scheduler) & GPUModelRunner (worker)
_PENDING_RAG_PLANS: Dict[str, "RagMatchPlan"] = {}
_ACTIVE_RAG_PLANS: Dict[str, "RagMatchPlan"] = {}
_PRIVATE_RAG_REQS: Set[str] = set()
_PRIVATE_RAG_BLOCK_COUNTS: Dict[str, int] = {}
_NEWLY_CACHED_ATTN_BLOCK_IDS: Set[int] = set()
_GLOBAL_CHUNK_STORE: Optional["ZeroStateChunkStore"] = None
_GLOBAL_RECOVERY_ENGINE: Optional["ZeroStateFusedRecoveryEngine"] = None


def _begin_timing(enabled: bool, device: torch.device) -> Any:
    if not enabled:
        return None
    if device.type == "cuda":
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev
    return time.perf_counter()


def _end_timing(
    metric_key: str,
    start_tok: Any,
    device: torch.device,
    rec_list: Optional[List[Dict[str, Any]]] = None,
    add_to_total_recovery: bool = True,
) -> None:
    if start_tok is None:
        return
    if device.type == "cuda" and isinstance(start_tok, torch.cuda.Event):
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_e.record()
        _PENDING_TIMING_EVENTS.append((metric_key, start_tok, ev_e, rec_list, add_to_total_recovery))
    else:
        _PENDING_TIMING_EVENTS.append((metric_key, start_tok, time.perf_counter(), rec_list, add_to_total_recovery))


def flush_zerostate_timing_events() -> int:
    """Resolve all deferred CUDA Event / CPU timing pairs AND async drift scalars ONCE
    (never inside the live serving loop)."""
    if not _PENDING_TIMING_EVENTS and not _PENDING_DRIFT_SAMPLES:
        return 0
    has_cuda_ev = any(isinstance(s, torch.cuda.Event) for _, s, _, _, _ in _PENDING_TIMING_EVENTS) or any(
        (t is not None and t.is_cuda) for t, _ in _PENDING_DRIFT_SAMPLES
    )
    if has_cuda_ev and torch.cuda.is_available():
        torch.cuda.synchronize()
    totals = ZEROSTATE_TELEMETRY["timing_totals_ms"]
    flushed = len(_PENDING_TIMING_EVENTS)
    for key, s_ev, e_ev, rec_list, add_tot in _PENDING_TIMING_EVENTS:
        if isinstance(s_ev, torch.cuda.Event) and isinstance(e_ev, torch.cuda.Event):
            ms = max(0.0, float(s_ev.elapsed_time(e_ev)))
        else:
            ms = max(0.0, 1000.0 * (float(e_ev) - float(s_ev)))
        totals[key] = float(totals.get(key, 0.0)) + ms
        if add_tot:
            totals["total_recovery_ms"] = float(totals.get("total_recovery_ms", 0.0)) + ms
        if rec_list:
            per_req = ms / max(1, len(rec_list))
            for rec in rec_list:
                rec[key] = round(float(rec.get(key, 0.0)) + per_req, 4)
                if add_tot:
                    rec["total_recovery_ms"] = round(float(rec.get("total_recovery_ms", 0.0)) + per_req, 4)
    for k in totals:
        totals[k] = round(float(totals[k]), 4)
    _PENDING_TIMING_EVENTS.clear()

    if _PENDING_DRIFT_SAMPLES:
        for d_t, rec in _PENDING_DRIFT_SAMPLES:
            if d_t is not None:
                rec["k_deep_cos_drift"] = round(float(d_t.item()), 5)
        _PENDING_DRIFT_SAMPLES.clear()
        recs_all = ZEROSTATE_TELEMETRY.get("timing_records", [])
        dr_recs = [r for r in recs_all if "eff_keep_ratio" in r]
        if dr_recs:
            k_vals = [float(r["k_deep_cos_drift"]) for r in dr_recs if "k_deep_cos_drift" in r]
            ZEROSTATE_TELEMETRY["drift_monitor"] = {
                "n_measured": len(dr_recs),
                "n_escalated": sum(1 for r in dr_recs if r.get("drift_escalated")),
                "mean_eff_r": round(float(np.mean([float(r["eff_keep_ratio"]) for r in dr_recs])), 4),
                "mean_body_q75_depth": round(
                    float(np.mean([float(r.get("body_topk_q75_depth", 0.0)) for r in dr_recs])), 4
                ),
                "mean_k_deep_cos_drift": round(float(np.mean(k_vals)), 5) if k_vals else 0.0,
                "max_k_deep_cos_drift": round(float(np.max(k_vals)), 5) if k_vals else 0.0,
            }
    return flushed


def _rec_err(tag: str, exc: Exception, fn: Any = None) -> None:
    src = ""
    if fn is not None:
        try:
            src = "\n".join(inspect.getsource(fn).splitlines()[:60])
        except Exception:
            src = ""
    ZEROSTATE_TELEMETRY["hook_errors"].append(
        {
            "tag": tag,
            "err": f"{type(exc).__name__}: {exc}",
            "tb": traceback.format_exc()[-1000:],
            "src_head": src,
        }
    )


def reset_zerostate_timing() -> None:
    _PENDING_TIMING_EVENTS.clear()
    _PENDING_DRIFT_SAMPLES.clear()
    for k in ZEROSTATE_TELEMETRY["timing_totals_ms"]:
        ZEROSTATE_TELEMETRY["timing_totals_ms"][k] = 0.0
    ZEROSTATE_TELEMETRY["timing_records"] = []
    ZEROSTATE_TELEMETRY["exact_sparse_diag"] = None
    ZEROSTATE_TELEMETRY["drift_monitor"] = {
        "n_measured": 0,
        "n_escalated": 0,
        "mean_eff_r": 0.0,
        "mean_body_q75_depth": 0.0,
        "mean_k_deep_cos_drift": 0.0,
        "max_k_deep_cos_drift": 0.0,
    }


def get_zerostate_telemetry() -> Dict[str, Any]:
    flush_zerostate_timing_events()
    out = copy.deepcopy(ZEROSTATE_TELEMETRY)
    allocs = int(out.get("rag_private_allocs", 0))
    frees = int(out.get("rag_private_frees", 0))
    out["rag_active_private_reqs"] = len(_PRIVATE_RAG_REQS)
    out["rag_leak_check"] = (allocs == frees) and (len(_PRIVATE_RAG_REQS) == 0)
    cow_a = int(out.get("cow_allocs", 0))
    cow_f = int(out.get("cow_frees", 0))
    cow_act = (
        len(_GLOBAL_RECOVERY_ENGINE.cow_arena.active)
        if (_GLOBAL_RECOVERY_ENGINE is not None and getattr(_GLOBAL_RECOVERY_ENGINE, "cow_arena", None) is not None)
        else 0
    )
    out["cow_active_reqs"] = cow_act
    out["cow_leak_check"] = (cow_a == cow_f) and (cow_act == 0)
    return out


# ============================================================================
# 2. MATHEMATICAL PRIMITIVES (FIXED nb4 SCHEDULE, PURE BLOCK-16 TOP-K, ROPE)
# ============================================================================


def build_preroll_packed_schedule(
    sel_pos: Sequence[int],
    L_chunk: int,
    k_conv: int = 4,
    write_preroll: bool = False,
) -> Tuple[List[int], List[float], List[int], Tuple[int, List[int]]]:
    """Fixed nb4 preroll schedule: merges spans separated by <= pad_w + 1 and
    clamps pre_s = max(prev_end, ps - pad_w), guaranteeing ZERO duplicate positions.

    Returns:
      packed_pos:      strictly increasing token positions to execute
      write_mask:      1.0 for payload tokens, 0.0 for preroll tokens (when write_preroll=False)
      span_cu_seqlens: varlen boundaries [0, len(span_0), ..., len(packed_pos)] for causal_conv1d_fn
      conv_pad_map:    (Lp, dst_idx) for PyTorch fallback conv1d
    """
    sel_set = {int(p) for p in sel_pos if 0 <= int(p) < int(L_chunk)}
    if not sel_set:
        return [], [], [0], (0, [])

    pad_w = max(0, int(k_conv) - 1)
    sorted_p = sorted(sel_set)

    # Merge spans separated by <= pad_w + 1 (exact nb4 invariant)
    spans: List[Tuple[int, int]] = []
    s0 = e0 = sorted_p[0]
    for t in sorted_p[1:]:
        if t <= e0 + pad_w + 1:
            e0 = t
        else:
            spans.append((s0, e0))
            s0 = e0 = t
    spans.append((s0, e0))

    packed_pos: List[int] = []
    write_mask: List[float] = []
    span_cu_seqlens: List[int] = [0]
    dst_idx: List[int] = []
    cur_pad = pad_w
    prev_end = 0

    for si, (ps, pe) in enumerate(spans):
        if si > 0:
            cur_pad += pad_w
        pre_s = max(prev_end, ps - pad_w)
        for p in range(pre_s, pe + 1):
            packed_pos.append(p)
            is_pay = p in sel_set
            write_mask.append(1.0 if (is_pay or write_preroll) else 0.0)
            dst_idx.append(cur_pad)
            cur_pad += 1
        prev_end = pe + 1
        span_cu_seqlens.append(len(packed_pos))

    assert len(packed_pos) == len(set(packed_pos)), (
        f"Duplicate positions in preroll packed schedule! {len(packed_pos)} vs {len(set(packed_pos))}"
    )
    return packed_pos, write_mask, span_cu_seqlens, (cur_pad, dst_idx)


def allocate_block16_topk(
    tile_scores: Sequence[np.ndarray],
    chunk_lens: Sequence[int],
    keep_ratio: float = 0.15,
    w_head: int = 4,
    w_tail: int = 4,
) -> List[List[int]]:
    """Pure Block-16 Top-K token selection with (w_head, w_tail) seam preservation.
    ZERO ZeroTile cold-chunk bypass: every chunk retains seam tokens and competes
    fairly for global Block-16 budget.
    """
    K = len(chunk_lens)
    L_tot = sum(int(x) for x in chunk_lens)
    if K == 0 or L_tot == 0:
        return [[] for _ in range(K)]

    B_tot = max(1, min(L_tot, int(round(float(keep_ratio) * L_tot))))
    used: List[np.ndarray] = []
    for L_c in chunk_lens:
        L_i = int(L_c)
        u = np.zeros(L_i, dtype=bool)
        wh = min(int(w_head), L_i)
        wt = min(int(w_tail), max(0, L_i - wh))
        if wh > 0:
            u[:wh] = True
        if wt > 0:
            u[L_i - wt :] = True
        used.append(u)

    rem = B_tot - sum(int(u.sum()) for u in used)
    blk_scores: List[Tuple[float, int, int]] = []
    for c in range(K):
        L_i = int(chunk_lens[c])
        n_b = (L_i + 15) // 16
        ts = np.asarray(tile_scores[c], dtype=np.float64)
        for b in range(n_b):
            sc = float(ts[min(len(ts) - 1, b)]) if len(ts) > 0 else 0.0
            blk_scores.append((sc, c, b))

    blk_scores.sort(key=lambda x: (-x[0], x[1], x[2]))
    for _, c, b in blk_scores:
        if rem <= 0:
            break
        L_i = int(chunk_lens[c])
        s0, e0 = b * 16, min(L_i, (b + 1) * 16)
        unselected = np.nonzero(~used[c][s0:e0])[0]
        if len(unselected) == 0:
            continue
        if len(unselected) <= rem:
            used[c][s0 + unselected] = True
            rem -= len(unselected)
        else:
            take = unselected[:rem]
            used[c][s0 + take] = True
            rem -= len(take)

    return [np.nonzero(u)[0].tolist() for u in used]


def score_exact_kv_blocks_pool(
    q_b: torch.Tensor,
    k_pre: torch.Tensor,
    n_rep: int,
    scale: float,
    block_size: int = 16,
    exclude_sink_blocks: int = 1,
    pool: str = "max",
) -> torch.Tensor:
    """Warm Layer-first_attn exact-KV block saliency (0 Stage-0 layers, ~0.3 ms on T4!):
      1. Computes exact token-level `softmax(q @ k^T * scale)` over non-sink tokens `[sink_toks .. c_len)`.
      2. Pools token probabilities into `block_size=16` blocks (`max` preserves single-token needles without 16x dilution!).
      3. Reduces across queries via `amax_q`, then `0.5 * mean_head + 0.5 * max_head` normalized saliency.
      4. Sets `out[:exclude_sink_blocks] = 0.0`.
    Args:
      q_b:   `[1, H_q, L_q, hd]` or `[H_q, L_q, hd]`
      k_pre: `[c_len, H_kv, hd]`
    Returns: `[n_blks]` float32 block saliency.
    """
    c_len = int(k_pre.shape[0])
    bs = max(1, int(block_size))
    n_blks = (c_len + bs - 1) // bs
    dev = q_b.device
    out = torch.zeros((n_blks,), dtype=torch.float32, device=dev)
    if c_len == 0 or n_blks == 0:
        return out
    excl = max(0, min(n_blks, int(exclude_sink_blocks)))
    sink_toks = min(c_len, excl * bs)
    if c_len <= sink_toks:
        return out

    q_3d = q_b[0] if q_b.ndim == 4 else q_b  # [H_q, L_q, hd]
    H_q, L_q, hd = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    H_kv = max(1, H_q // max(1, int(n_rep)))
    n_r = H_q // H_kv
    k_ns = k_pre[sink_toks:c_len].float()  # [L_ns, H_kv, hd]
    L_ns = int(k_ns.shape[0])

    # Batched GEMM per KV head: [H_kv, n_r * L_q, hd] @ [H_kv, hd, L_ns] -> [H_kv, n_r * L_q, L_ns]
    q_m = q_3d.float().reshape(H_kv, n_r * L_q, hd)
    k_m = k_ns.permute(1, 2, 0).contiguous()
    logits = torch.bmm(q_m, k_m) * float(scale)
    probs = torch.softmax(logits, dim=-1).view(H_q, L_q, L_ns)

    n_ns_blks = (L_ns + bs - 1) // bs
    pad_t = n_ns_blks * bs - L_ns
    if pad_t > 0:
        probs = F.pad(probs, (0, pad_t), value=0.0)
    probs_b = probs.view(H_q, L_q, n_ns_blks, bs)
    if pool == "max":
        blk_p = probs_b.amax(dim=-1)
    elif pool == "sum":
        blk_p = probs_b.sum(dim=-1)
    else:
        blk_p = probs_b.mean(dim=-1)

    p = blk_p.amax(dim=1)  # [H_q, n_ns_blks]
    sm, sx = p.mean(dim=0), p.amax(dim=0)
    sc_ns = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out[excl : excl + n_ns_blks] = sc_ns
    return out


def allocate_block16_topk_dilated(
    tile_scores_1d: Sequence[float] | np.ndarray,
    seq_len: int,
    keep_ratio: float = 0.15,
    w_head: int = 32,
    w_tail: int = 4,
) -> List[int]:
    """Warm-L5 Exact-KV Top-K + straddle-safe 1-block right-dilation allocator for flat exact prefixes:
      1. Preserves `w_head = min(w_head, max(4, B_tot // 8))` (32 tok = Blocks 0..1 at L>=1.7K) + `w_tail = 4`.
      2. Ranks all blocks `b in [0..n_b)` by descending score; for each `b` while `rem > 0`,
         selects unselected tokens in `b` AND `b + 1` (straddle-free 32-token windows!) up to exact `B_tot`.
    """
    L = int(seq_len)
    if L <= 0:
        return []
    B_tot = max(1, min(L, int(round(float(keep_ratio) * L))))
    u = np.zeros(L, dtype=bool)
    wh = min(int(w_head), max(4, B_tot // 8), L, B_tot)
    wt = min(int(w_tail), max(0, L - wh), max(0, B_tot - wh))
    if wh > 0:
        u[:wh] = True
    if wt > 0:
        u[L - wt :] = True

    rem = B_tot - int(u.sum())
    n_b = (L + 15) // 16
    ts = np.asarray(tile_scores_1d, dtype=np.float64).reshape(-1)

    def _sc(b: int) -> float:
        return float(ts[min(len(ts) - 1, b)]) if len(ts) > 0 else 0.0

    def _take_blk(b: int) -> None:
        nonlocal rem
        if rem <= 0 or b < 0 or b >= n_b:
            return
        s0, e0 = b * 16, min(L, (b + 1) * 16)
        unsel = np.nonzero(~u[s0:e0])[0]
        if len(unsel) == 0:
            return
        if len(unsel) <= rem:
            u[s0 + unsel] = True
            rem -= len(unsel)
        else:
            u[s0 + unsel[:rem]] = True
            rem = 0

    ranked = sorted(range(n_b), key=lambda b: (-_sc(b), b))
    for b in ranked:
        if rem <= 0:
            break
        _take_blk(b)
        if rem > 0 and (b + 1) < n_b:
            _take_blk(b + 1)

    return np.nonzero(u)[0].tolist()


def compute_warm_l5_drift_risk(
    tile_scores_1d: Sequence[float] | np.ndarray,
    w_head: int = 32,
) -> Dict[str, float]:
    """Zero-overhead (~0.005 ms), sink-immune, length-invariant Warm-L5 residual drift risk monitor.

    Strictly excludes pinned head/sink blocks `b < b_start = max(2, w_head // 16)` so system-prompt
    attention sinks never pollute depth estimation. Restricts to genuinely salient above-background
    peaks (`eff > max(1.5 * median, mean + 0.5 * std)`, capped at top-k) and takes their upper-quartile
    (`q75`) normalized position `body_topk_q75_depth in [0, 1]` — simultaneously immune to early
    template sinks, flat-background ties, AND multi-hop-aware (detects any late-context hop).
    """
    ts = np.asarray(tile_scores_1d, dtype=np.float64).reshape(-1)
    n = int(ts.shape[0])
    b_start = max(2, int(w_head) // 16)
    if n <= b_start + 2:
        return {"body_topk_q75_depth": 0.0, "body_weighted_depth": 0.0, "body_entropy": 0.0}
    eff = np.maximum(ts[b_start:], 0.0)
    n_body = int(eff.shape[0])
    u = np.arange(n_body, dtype=np.float64) / max(1.0, float(n_body - 1))
    s_sum = float(eff.sum())
    if s_sum <= 1e-12:
        return {"body_topk_q75_depth": 0.0, "body_weighted_depth": 0.0, "body_entropy": 0.0}
    p = eff / s_sum
    w_depth = float(np.sum(p * u))
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(max(2, n_body)))

    k_top = min(8, max(4, n_body // 16))
    peak_thr = max(1.5 * float(np.median(eff)), float(np.mean(eff)) + 0.5 * float(np.std(eff)))
    order = np.argsort(-eff)[:k_top]
    peak_idx = [int(i) for i in order if float(eff[i]) > peak_thr]
    if not peak_idx:
        # Genuinely flat/diffuse query: use weighted depth directly (immune to arbitrary tie order!)
        q75_depth = w_depth
    else:
        q75_depth = float(np.percentile(u[peak_idx], 75))
    return {
        "body_topk_q75_depth": round(q75_depth, 4),
        "body_weighted_depth": round(w_depth, 4),
        "body_entropy": round(ent, 4),
    }


def select_adaptive_keep_ratio(
    base_r: float,
    drift_sigs: Dict[str, float],
    rotary_dim: int = 0,
    max_r: float = 0.30,
    depth_thresh: float = 0.50,
    enabled: bool = True,
) -> Tuple[float, bool]:
    """Architecture- & Query-Adaptive Sample Range `r(q)`:
      - Partial-RoPE hybrids (`rotary_dim > 0`, e.g., Qwen3.5 GDN): proven drift-immune (R5B 100%) -> fixed `base_r`.
      - Pure-NoPE hybrids (`rotary_dim == 0`, e.g., Granite Mamba-2): keeps `base_r` on shallow queries
        (`body_topk_q75_depth <= depth_thresh`) and smoothly widens to `max_r` for deep/multi-hop queries!
    """
    b_r = float(base_r)
    m_r = max(b_r, float(max_r))
    if (not enabled) or int(rotary_dim) > 0 or m_r <= b_r + 1e-6:
        return (round(b_r, 4), False)
    d = float(drift_sigs.get("body_topk_q75_depth", 0.0))
    tau = float(depth_thresh)
    if d <= tau:
        return (round(b_r, 4), False)
    span = max(0.05, 0.90 - tau)
    frac = min(1.0, max(0.0, (d - tau) / span))
    return (round(b_r + (m_r - b_r) * frac, 4), True)


def allocate_block16_stratified_dilated(
    tile_scores_1d: Sequence[float] | np.ndarray,
    seq_len: int,
    keep_ratio: float = 0.15,
    w_head: int = 32,
    w_tail: int = 4,
    window_blks: int = 16,
    anchor_toks_per_win: int = 16,
) -> List[int]:
    """Stratified-256 Temporal Scaffolding + Top-K Right-Dilation Block-16 Allocator:
      1. Pins `w_head = min(w_head, max(4, B_tot // 8))` and `w_tail = 4`.
      2. Places 1 highest-saliency 16-tok anchor block per `window_blks` (256-tok) window across [0..C),
         preventing early-doc attractors from starving NoPE Mamba-2 decay scaffolding!
      3. Spends remaining budget via descending Top-K + 1-block right-dilation (`b` & `b+1`) up to exact `B_tot`.
    """
    L = int(seq_len)
    if L <= 0:
        return []
    B_tot = max(1, min(L, int(round(float(keep_ratio) * L))))
    u = np.zeros(L, dtype=bool)
    wh = min(int(w_head), max(4, B_tot // 8), L, B_tot)
    wt = min(int(w_tail), max(0, L - wh), max(0, B_tot - wh))
    if wh > 0:
        u[:wh] = True
    if wt > 0:
        u[L - wt :] = True

    rem = B_tot - int(u.sum())
    n_b = (L + 15) // 16
    ts = np.asarray(tile_scores_1d, dtype=np.float64).reshape(-1)
    wb = max(2, int(window_blks))
    atw = max(1, min(16, int(anchor_toks_per_win)))

    def _sc(b: int) -> float:
        return float(ts[min(len(ts) - 1, b)]) if len(ts) > 0 else 0.0

    def _take_blk(b: int, max_toks: int = 16) -> None:
        nonlocal rem
        if rem <= 0 or b < 0 or b >= n_b:
            return
        s0, e0 = b * 16, min(L, (b + 1) * 16)
        unsel = np.nonzero(~u[s0:e0])[0]
        if len(unsel) == 0:
            return
        take = unsel[: min(rem, max_toks)]
        u[s0 + take] = True
        rem -= len(take)

    # Pass 1: Stratified temporal anchor (1 best block per 256-tok window)
    skip_head_blks = max(1, wh // 16)
    for ws in range(0, n_b, wb):
        if rem <= 0:
            break
        we = min(n_b, ws + wb)
        cands = list(range(ws, we))
        if ws == 0 and len(cands) > skip_head_blks:
            cands = cands[skip_head_blks:]
        best_b = max(cands, key=lambda bb: (_sc(bb), -bb))
        _take_blk(best_b, max_toks=atw)

    # Pass 2: Descending Top-K + straddle-free 1-block right dilation
    ranked = sorted(range(n_b), key=lambda b: (-_sc(b), b))
    for b in ranked:
        if rem <= 0:
            break
        _take_blk(b)
        if rem > 0 and (b + 1) < n_b:
            _take_blk(b + 1)

    return np.nonzero(u)[0].tolist()


@dataclass
class _CausalConv1dMeta:
    """Precomputed `causal_conv1d_fn` metadata (eliminates hidden `query_start_loc.diff().to('cpu')` sync!)."""

    nums_dict: Dict[int, Dict[str, Any]]
    batch_ptr: torch.Tensor
    token_chunk_offset_ptr: torch.Tensor


@dataclass
class MambaStagePlan:
    """Zero-sync pure-Python precomputed stage plan reused across all Mamba-2 / GDN layers in a stage.
    Eliminates 100% of per-layer `compute_varlen_chunk_metadata` (.item()/.tolist()) and
    `causal_conv1d_fn` (.diff().to('cpu')) GPU->CPU pipeline stalls!
    """

    total_tokens: int
    seq_lens_cpu: Tuple[int, ...]
    qsl_ssm_cpu: Tuple[int, ...]
    qsl_conv_cpu: Tuple[int, ...]
    slot_indices_cpu: Tuple[int, ...]
    qsl_ssm: torch.Tensor
    cu_chunk: torch.Tensor
    last_chunk: torch.Tensor
    seq_idx: torch.Tensor
    fin_idx: torch.Tensor
    qsl_conv: torch.Tensor
    c_idx: torch.Tensor
    hi_conv: torch.Tensor
    n_spans: int
    is_multi_span: bool
    is_batched_seqs: bool
    has_init: bool
    use_init_from_slot: Optional[int]
    conv_metadata: Optional[_CausalConv1dMeta] = None
    tmp_conv: Optional[torch.Tensor] = None
    ssm_out: Optional[torch.Tensor] = None


def build_mamba_stage_plan(
    seq_lens_cpu: Sequence[int],
    slot_indices_cpu: Sequence[int],
    chunk_size: int,
    device: torch.device,
    span_cu_cpu: Optional[Sequence[int]] = None,
    use_init_from_slot: Optional[int] = None,
    conv_dim: Optional[int] = None,
    k_conv: int = 4,
    conv_dtype: Optional[torch.dtype] = None,
    ssm_out_dim: Optional[int] = None,
    ssm_out_dtype: Optional[torch.dtype] = None,
) -> MambaStagePlan:
    """Pure-Python CPU integer construction of `MambaStagePlan` matching upstream vLLM 0.35.0
    `compute_varlen_chunk_metadata` (`mamba2_attn.py:27-90`) & `causal_conv1d_fn` (`BLOCK_M=8`)
    with ONE tiny H2D transfer per stage and ZERO GPU->CPU syncs!
    """
    sl_tuple = tuple(int(x) for x in seq_lens_cpu)
    slot_tuple = tuple(int(s) for s in slot_indices_cpu)
    assert len(sl_tuple) == len(slot_tuple) and len(sl_tuple) >= 1
    assert all(s >= 1 for s in slot_tuple), f"R4-B1 invariant violated: slots={slot_tuple} must be >= 1"

    qsl_ssm_list = [0]
    for sl in sl_tuple:
        qsl_ssm_list.append(qsl_ssm_list[-1] + sl)
    total_tokens = qsl_ssm_list[-1]
    is_batched_seqs = len(sl_tuple) > 1
    has_init = (use_init_from_slot is not None) and (not is_batched_seqs)

    # Exact parity with upstream compute_varlen_chunk_metadata(query_start_loc, chunk_size):
    # Splits at BOTH sequence boundaries and physical `chunk_size` boundaries!
    cs = max(1, int(chunk_size))
    chunk_lens: List[int] = []
    seq_idx_chunks: List[int] = []
    last_chunk_indices: List[int] = [-1] * len(sl_tuple)
    for b_i in range(len(sl_tuple)):
        s, e = qsl_ssm_list[b_i], qsl_ssm_list[b_i + 1]
        if e <= s:
            continue
        pos = s
        while pos < e:
            room = cs - (pos % cs)
            take = min(room, e - pos)
            chunk_lens.append(int(take))
            seq_idx_chunks.append(b_i)
            last_chunk_indices[b_i] = len(chunk_lens) - 1
            pos += take

    cu_chunk_list = [0]
    acc = 0
    for cl in chunk_lens:
        acc += cl
        cu_chunk_list.append(acc)
    assert cu_chunk_list[-1] == total_tokens

    # Conv spans: either multi-span disconnected sparse replay (single seq) or 1 span per sequence
    is_multi_span = (span_cu_cpu is not None) and (len(span_cu_cpu) > 2) and (not is_batched_seqs)
    if is_multi_span:
        assert span_cu_cpu is not None
        qsl_conv_list = [int(v) for v in span_cu_cpu]
        assert qsl_conv_list[0] == 0 and qsl_conv_list[-1] == total_tokens
        n_spans = len(qsl_conv_list) - 1
        c_idx_list = list(range(n_spans))
        hi_conv_list = [bool(has_init)] + [False] * (n_spans - 1)
    else:
        qsl_conv_list = list(qsl_ssm_list)
        n_spans = len(sl_tuple)
        c_idx_list = list(slot_tuple)
        hi_conv_list = [bool(has_init)] if not is_batched_seqs else [False] * n_spans

    # Precompute causal_conv1d_fn metadata for BLOCK_M=8 (zero .diff().to('cpu') inside kernel!)
    conv_seqlens = [qsl_conv_list[i + 1] - qsl_conv_list[i] for i in range(n_spans)]
    block_m = 8
    mlist: List[int] = []
    offsetlist: List[int] = []
    for si, sl_c in enumerate(conv_seqlens):
        n_c = (int(sl_c) + block_m - 1) // block_m if sl_c > 0 else 0
        mlist.extend([si] * n_c)
        offsetlist.extend(range(n_c))
    tot_prog = len(mlist)
    bp_t = torch.tensor(mlist if tot_prog > 0 else [0], dtype=torch.int32, device=device)
    off_t = torch.tensor(offsetlist if tot_prog > 0 else [0], dtype=torch.int32, device=device)
    conv_meta = _CausalConv1dMeta(
        nums_dict={
            block_m: {
                "tot": tot_prog,
                "mlist": bp_t,
                "mlist_len": tot_prog,
                "offsetlist": off_t,
                "batch_ptr": bp_t,
                "token_chunk_offset_ptr": off_t,
            }
        },
        batch_ptr=bp_t,
        token_chunk_offset_ptr=off_t,
    )

    tmp_conv: Optional[torch.Tensor] = None
    if is_multi_span and conv_dim is not None and conv_dtype is not None and k_conv > 1:
        tmp_conv = torch.zeros((n_spans, int(conv_dim), int(k_conv) - 1), dtype=conv_dtype, device=device)
    ssm_out: Optional[torch.Tensor] = None
    if ssm_out_dim is not None and ssm_out_dtype is not None and total_tokens > 0:
        ssm_out = torch.empty((total_tokens, int(ssm_out_dim)), dtype=ssm_out_dtype, device=device)

    return MambaStagePlan(
        total_tokens=total_tokens,
        seq_lens_cpu=sl_tuple,
        qsl_ssm_cpu=tuple(qsl_ssm_list),
        qsl_conv_cpu=tuple(qsl_conv_list),
        slot_indices_cpu=slot_tuple,
        qsl_ssm=torch.tensor(qsl_ssm_list, dtype=torch.int32, device=device),
        cu_chunk=torch.tensor(cu_chunk_list, dtype=torch.int32, device=device),
        last_chunk=torch.tensor(last_chunk_indices, dtype=torch.int32, device=device),
        seq_idx=torch.tensor(seq_idx_chunks, dtype=torch.int32, device=device),
        fin_idx=torch.tensor(list(slot_tuple), dtype=torch.int32, device=device),
        qsl_conv=torch.tensor(qsl_conv_list, dtype=torch.int32, device=device),
        c_idx=torch.tensor(c_idx_list, dtype=torch.int32, device=device),
        hi_conv=torch.tensor(hi_conv_list, dtype=torch.bool, device=device),
        n_spans=n_spans,
        is_multi_span=is_multi_span,
        is_batched_seqs=is_batched_seqs,
        has_init=has_init,
        use_init_from_slot=int(use_init_from_slot) if has_init and use_init_from_slot is not None else None,
        conv_metadata=conv_meta,
        tmp_conv=tmp_conv,
        ssm_out=ssm_out,
    )


def score_int8_tile_centroids(
    q_b: torch.Tensor,
    cent_q: torch.Tensor,
    cent_s: torch.Tensor,
    n_rep: int,
    scale: float,
) -> torch.Tensor:
    """Unified ZeroState-V1 centroid saliency: amax_q(softmax_t(logits)) averaged
    with mean/max head reduction.
      q_b:    [1, H_q, L_q, d_cent] (or [H_q, L_q, d_cent])
      cent_q: [N_tiles, H_kv, d_cent] int8
      cent_s: [N_tiles, H_kv, 1] fp16/fp32
    Returns: [N_tiles] float32 normalized saliency.
    """
    if cent_q.shape[0] == 0:
        return torch.empty((0,), dtype=torch.float32, device=q_b.device)
    if q_b.ndim == 4:
        q_b = q_b[0]
    H_q, L_q, d_c = q_b.shape
    H_kv = H_q // int(n_rep)
    q_g = q_b.float().reshape(H_kv, int(n_rep), L_q, d_c)
    c_f = cent_q.float() * cent_s.float()  # [N_tiles, H_kv, d_c]
    logits = torch.einsum("hrqd,thd->hrqt", q_g, c_f) * float(scale)
    p = torch.softmax(logits, dim=-1).amax(dim=2).reshape(-1, c_f.shape[0])
    sm, sx = p.mean(0), p.amax(0)
    return 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))


def apply_rope_delta_neox(
    k: torch.Tensor,
    pos_delta: int,
    rotary_dim: int,
    inv_freq: Optional[torch.Tensor] = None,
    cos_sin_cache: Optional[torch.Tensor] = None,
    rope_theta: float = 1000000.0,
) -> torch.Tensor:
    """Apply exact scalar NeoX partial-RoPE position shift `pos_delta` to `k[..., :rotary_dim]`,
    leaving NoPE channels `k[..., rotary_dim:]` untouched.
      k: [..., head_dim]
    """
    if pos_delta == 0 or rotary_dim <= 0:
        return k
    half = int(rotary_dim) // 2
    orig_dtype = k.dtype
    dev = k.device

    if cos_sin_cache is not None and abs(int(pos_delta)) < cos_sin_cache.shape[0]:
        row = cos_sin_cache[abs(int(pos_delta))].float().to(dev)
        cos = row[:half]
        sin = row[half : 2 * half]
        if int(pos_delta) < 0:
            sin = -sin
    else:
        if inv_freq is None:
            inv_freq = 1.0 / (
                float(rope_theta)
                ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=torch.float32) / float(rotary_dim))
            )
        else:
            inv_freq = inv_freq.float().to(dev)
        angles = float(pos_delta) * inv_freq
        cos = torch.cos(angles)
        sin = torch.sin(angles)

    k_out = k.clone()
    x1 = k[..., :half].float()
    x2 = k[..., half:rotary_dim].float()
    shape = [1] * (x1.ndim - 1) + [half]
    c = cos.view(*shape)
    s = sin.view(*shape)
    k_out[..., :half] = (x1 * c - x2 * s).to(orig_dtype)
    k_out[..., half:rotary_dim] = (x1 * s + x2 * c).to(orig_dtype)
    return k_out


def split_kv_cache_views(attn_layer: Any, head_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backend-agnostic extraction of (K_view, V_view) shaped `(num_blocks, block_size, num_kv_heads, head_size)`.

    Handles:
      - vLLM 0.35.0 TRITON_ATTN 4D packed HND: `(num_blocks, num_kv_heads, block_size, 2 * head_size)`
      - Legacy / FlashAttn 5D: `(2, num_blocks, block_size, num_kv_heads, head_size)` or HND 5D
      - Tuple/list wrapper `(kv_tensor,)` or `(K_tensor, V_tensor)`
    """
    kv = getattr(attn_layer, "kv_cache", attn_layer)
    if isinstance(kv, (list, tuple)):
        if len(kv) == 2 and isinstance(kv[0], torch.Tensor) and isinstance(kv[1], torch.Tensor):
            return kv[0], kv[1]
        kv = kv[0]
    assert isinstance(kv, torch.Tensor), f"Unexpected kv_cache type: {type(kv)}"
    if kv.ndim == 4 and kv.shape[-1] == 2 * int(head_size):
        # vLLM 0.35.0 TRITON_ATTN: (num_blocks, nkv, block_size, 2 * hs) -> (num_blocks, block_size, nkv, hs)
        return kv.transpose(1, 2).split(int(head_size), dim=-1)
    if kv.ndim == 5 and kv.shape[0] == 2:
        k_v, v_v = kv[0], kv[1]
        # Ensure (num_blocks, block_size, nkv, hs)
        if k_v.shape[-1] == int(head_size):
            return k_v, v_v
    raise ValueError(f"Unsupported Attention.kv_cache shape {tuple(kv.shape)} for head_size={head_size}")


# ============================================================================
# 3. FLAT GPU ZeroStateCentroidStore (<1.0% KV) & ZeroStateChunkStore (0 B REC)
# ============================================================================


def estimate_centroid_bytes_per_block(
    num_kv_heads: int,
    head_dim: int,
    num_probe_layers: int = 2,
    rotary_dim_for_nope_only: int = 0,
) -> int:
    """Exact INT8 + FP16-scale centroid bytes per 16-token block across probe layers."""
    d_cent = int(head_dim) - int(rotary_dim_for_nope_only)
    if d_cent <= 0:
        d_cent = int(head_dim)
    return int(num_probe_layers) * int(num_kv_heads) * (d_cent * 1 + 2)


class ZeroStateCentroidStore:
    """Flat pre-allocated GPU INT8 centroid table indexed directly by physical `block_id`.
    Zero dict overhead, zero eviction tracking (reallocated blocks overwrite in-place),
    strictly < 1.0% of Full KV VRAM.
    """

    def __init__(
        self,
        num_blocks: int,
        probe_layers: Sequence[int],
        num_kv_heads: int,
        head_dim: int,
        cent_start_dim: int = 0,
        device: torch.device = torch.device("cpu"),
        num_total_attn_layers: int = 4,
        block_size: int = 16,
        kv_dtype_bytes: int = 2,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.probe_layers = [int(li) for li in probe_layers]
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.cent_start_dim = int(cent_start_dim)
        self.d_cent = self.head_dim - self.cent_start_dim
        self.device = device
        self.block_size = int(block_size)

        self.cent_q: Dict[int, torch.Tensor] = {}
        self.cent_s: Dict[int, torch.Tensor] = {}
        for li in self.probe_layers:
            self.cent_q[li] = torch.zeros(
                (self.num_blocks, self.num_kv_heads, self.d_cent),
                dtype=torch.int8,
                device=device,
            )
            self.cent_s[li] = torch.ones(
                (self.num_blocks, self.num_kv_heads, 1),
                dtype=torch.float16,
                device=device,
            )

        self.centroid_table_bytes = sum(
            t.numel() * t.element_size() for t in self.cent_q.values()
        ) + sum(t.numel() * t.element_size() for t in self.cent_s.values())
        self.full_kv_bytes = (
            self.num_blocks
            * int(num_total_attn_layers)
            * 2
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * int(kv_dtype_bytes)
        )
        self.centroid_pct_of_kv = (
            100.0 * self.centroid_table_bytes / max(1, self.full_kv_bytes)
        )
        assert self.centroid_pct_of_kv < 1.0, (
            f"Centroid overhead {self.centroid_pct_of_kv:.3f}% exceeded 1.0% ceiling!"
        )
        ZEROSTATE_TELEMETRY["centroid_table_bytes"] = int(self.centroid_table_bytes)
        ZEROSTATE_TELEMETRY["full_kv_bytes"] = int(self.full_kv_bytes)
        ZEROSTATE_TELEMETRY["centroid_pct_of_kv"] = round(self.centroid_pct_of_kv, 4)

    @staticmethod
    def quantize_keys_to_tiles(
        k_tiles: torch.Tensor, cent_start_dim: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize `[N_blk, block_size, H_kv, hd]` keys into `(int8[N_blk, H_kv, d_c], fp16[N_blk, H_kv, 1])`."""
        k_sub = k_tiles[..., cent_start_dim:] if cent_start_dim > 0 else k_tiles
        means = k_sub.float().mean(dim=1)  # [N_blk, H_kv, d_c]
        sc = means.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = (means / sc).round().clamp(-127, 127).to(torch.int8)
        return q, sc.to(torch.float16)

    @torch.inference_mode()
    def update_blocks(self, attn_layers_by_idx: Dict[int, Any], block_ids: torch.Tensor) -> None:
        """100% async GPU-only centroid update (zero host-sync deduplication or boolean-mask indexing).
        Maps any invalid (<=0) or CoW (>=num_blocks) block IDs safely to physical block 0 (unused
        NULL_BLOCK_ID) via `torch.where`, guaranteeing CoW blocks NEVER overwrite shared centroids!
        """
        if block_ids.numel() == 0:
            return
        bids_l = block_ids.to(device=self.device, dtype=torch.long)
        safe_bids = torch.where((bids_l > 0) & (bids_l < self.num_blocks), bids_l, torch.zeros_like(bids_l))
        for li in self.probe_layers:
            attn_mod = attn_layers_by_idx.get(li)
            if attn_mod is None:
                continue
            k_view, _ = split_kv_cache_views(attn_mod, self.head_dim)
            k_blks = k_view[safe_bids]  # [N_b, block_size, H_kv, hd]
            q, s = self.quantize_keys_to_tiles(k_blks, self.cent_start_dim)
            self.cent_q[li][safe_bids] = q
            self.cent_s[li][safe_bids] = s

    def gather(self, layer_idx: int, block_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bids = block_ids.to(device=self.device, dtype=torch.long)
        safe_bids = torch.where((bids >= 0) & (bids < self.num_blocks), bids, torch.zeros_like(bids))
        return self.cent_q[int(layer_idx)][safe_bids], self.cent_s[int(layer_idx)][safe_bids]


class EphemeralCoWBlockArena:
    """OS-style private Copy-on-Write (CoW-15%) Attention block arena living strictly at physical
    block IDs `[base_bid .. base_bid + num_cow_blocks - 1]` (invisible to `BlockPool`, which only
    manages logical shared IDs `1 .. base_bid - 1`!).

    Co-aligns the 15% refreshed payload deep Attention keys with the recovered sparse Mamba manifold
    without mutating ANY shared prefix block, working identically in both MP=0 and MP=1!
    """

    def __init__(self, base_bid: int, num_cow_blocks: int) -> None:
        self.base_bid = int(base_bid)
        self.num_cow_blocks = max(0, int(num_cow_blocks))
        self.free_list: deque[int] = deque(range(self.base_bid, self.base_bid + self.num_cow_blocks))
        self.active: Dict[str, List[int]] = {}
        self.active_prefix_blks: Dict[str, int] = {}

    def allocate(self, req_id: str, n_blocks: int, n_prefix_blks: int = 0) -> Optional[List[int]]:
        rid = str(req_id)
        if rid in self.active:
            self.free(rid)
        n = int(n_blocks)
        if n <= 0:
            return []
        if len(self.free_list) < n:
            ZEROSTATE_TELEMETRY["cow_fallbacks"] = int(ZEROSTATE_TELEMETRY.get("cow_fallbacks", 0)) + 1
            return None
        bids = [self.free_list.popleft() for _ in range(n)]
        self.active[rid] = bids
        self.active_prefix_blks[rid] = int(n_prefix_blks)
        ZEROSTATE_TELEMETRY["cow_allocs"] = int(ZEROSTATE_TELEMETRY.get("cow_allocs", 0)) + n
        return bids

    def free(self, req_id: str) -> int:
        rid = str(req_id)
        bids = self.active.pop(rid, None)
        self.active_prefix_blks.pop(rid, None)
        if not bids:
            return 0
        self.free_list.extend(bids)
        ZEROSTATE_TELEMETRY["cow_frees"] = int(ZEROSTATE_TELEMETRY.get("cow_frees", 0)) + len(bids)
        return len(bids)


@dataclass
class CompiledChunkEntry:
    chunk_key: str
    token_ids: Tuple[int, ...]
    length: int
    # Deep Attention KV ONLY (li > first_attn), each (K, V) shaped [L_c, H_kv, hd]
    kv_deep: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    # INT8 tile=16 centroids at probe_layers: li -> (q[nt, H_kv, d_c], s[nt, H_kv, 1])
    centroids: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    neutral_anchor_len: int = 1


@dataclass
class RagMatchPlan:
    req_id: str
    local_hit: int
    local_blocks: Any
    sys_len: int
    c_rag: int
    chunk_keys: List[str]
    chunk_starts: List[int]
    chunk_lens: List[int]


def _hash_tokens(toks: Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(toks, dtype=np.int32).tobytes())
    return h.hexdigest()[:24]


class ZeroStateChunkStore:
    """Content-hashed multi-doc RAG chunk store (0 B recurrent state, 0 B first-attn KV, 0 B h_ref).
    Compiled ONCE using `runner.model`'s OWN live weights (single binary!).
    """

    def __init__(self) -> None:
        self.chunks: Dict[str, CompiledChunkEntry] = {}
        # Fast lookup by (first_8_tokens) -> list of chunk_keys for O(K) prompt scanning
        self._by_head8: Dict[Tuple[int, ...], List[str]] = {}
        self.chunk_lengths_sorted: List[int] = []

    def register_entry(self, entry: CompiledChunkEntry) -> None:
        self.chunks[entry.chunk_key] = entry
        if entry.length >= 8:
            h8 = entry.token_ids[:8]
            bucket = self._by_head8.setdefault(h8, [])
            if entry.chunk_key not in bucket:
                bucket.append(entry.chunk_key)
        self.chunk_lengths_sorted = sorted({e.length for e in self.chunks.values()}, reverse=True)
        ZEROSTATE_TELEMETRY["chunks_registered"] = len(self.chunks)

    def clear(self) -> None:
        self.chunks.clear()
        self._by_head8.clear()
        self.chunk_lengths_sorted.clear()
        ZEROSTATE_TELEMETRY["chunks_registered"] = 0

    def match_prompt(
        self, prompt_token_ids: Sequence[int], local_hit: int = 0
    ) -> Optional[Tuple[int, int, List[str], List[int], List[int]]]:
        """Scan `prompt_token_ids` to locate a contiguous sequence of registered chunks
        starting at some `sys_len >= 0`. Returns `(sys_len, c_rag, chunk_keys, chunk_starts, chunk_lens)`
        if at least 1 chunk matches and `c_rag > local_hit`, else None.
        """
        if not self.chunks or len(prompt_token_ids) < 32:
            return None
        toks = tuple(int(t) for t in prompt_token_ids)
        n_tok = len(toks)

        # Find first position where a registered chunk starts
        start_pos: Optional[int] = None
        first_key: Optional[str] = None
        max_scan = min(n_tok - 8, 1024)
        for pos in range(0, max_scan):
            h8 = toks[pos : pos + 8]
            cands = self._by_head8.get(h8)
            if not cands:
                continue
            for ck in cands:
                ent = self.chunks[ck]
                if pos + ent.length <= n_tok - 2 and toks[pos : pos + ent.length] == ent.token_ids:
                    start_pos = pos
                    first_key = ck
                    break
            if start_pos is not None:
                break

        if start_pos is None or first_key is None:
            return None

        sys_len = start_pos
        chunk_keys: List[str] = []
        chunk_starts: List[int] = []
        chunk_lens: List[int] = []
        cur = start_pos
        while cur + 8 <= n_tok - 2:
            h8 = toks[cur : cur + 8]
            cands = self._by_head8.get(h8)
            matched_ent: Optional[CompiledChunkEntry] = None
            if cands:
                for ck in cands:
                    ent = self.chunks[ck]
                    if cur + ent.length <= n_tok - 2 and toks[cur : cur + ent.length] == ent.token_ids:
                        matched_ent = ent
                        break
            if matched_ent is None:
                break
            chunk_keys.append(matched_ent.chunk_key)
            chunk_starts.append(cur)
            chunk_lens.append(matched_ent.length)
            cur += matched_ent.length

        if not chunk_keys:
            return None

        c_rag = (min(cur, n_tok - 2) // 16) * 16
        if c_rag <= max(16, int(local_hit)):
            return None
        return sys_len, c_rag, chunk_keys, chunk_starts, chunk_lens


def get_global_chunk_store() -> ZeroStateChunkStore:
    global _GLOBAL_CHUNK_STORE
    if _GLOBAL_CHUNK_STORE is None:
        _GLOBAL_CHUNK_STORE = ZeroStateChunkStore()
    return _GLOBAL_CHUNK_STORE


# ============================================================================
# 4. MULTI-ARCHITECTURE HybridModelBridge (GRANITE MAMBA-2 & QWEN3.5 GDN)
# ============================================================================


def _try_import_triton_mamba_ops() -> Tuple[Any, Any, Any, Any]:
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
        from vllm.model_executor.layers.mamba.ops.ssd_combined import (
            mamba_chunk_scan_combined_varlen,
        )
        from vllm.v1.attention.backends.mamba2_attn import compute_varlen_chunk_metadata

        return (
            causal_conv1d_fn,
            mamba_chunk_scan_combined_varlen,
            compute_varlen_chunk_metadata,
            is_conv_state_dim_first,
        )
    except Exception:
        return None, None, None, (lambda: False)


def _try_import_gdn_ops() -> Tuple[Any, Any, Any]:
    try:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
        from vllm.third_party.flash_linear_attention.ops import (
            chunk_gated_delta_rule,
            fused_post_conv_prep,
        )

        return causal_conv1d_fn, fused_post_conv_prep, chunk_gated_delta_rule
    except Exception:
        return None, None, None


def _linear_out(mod: Any, x: torch.Tensor) -> torch.Tensor:
    out = mod(x)
    return out[0] if isinstance(out, tuple) else out


def _get_conv_state_view(rec_mod: Any, is_dim_first_fn: Callable[[], bool]) -> torch.Tensor:
    """Return `(num_slots, conv_dim, k_conv - 1)` view respecting vLLM DS vs SD layout."""
    cs = rec_mod.kv_cache[0]
    return cs if is_dim_first_fn() else cs.transpose(-1, -2)


def _pytorch_mamba2_ssd_ref(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    wmask: Optional[torch.Tensor] = None,
    dt_softplus: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference Mamba-2 SSM recurrence used for CPU unit tests & fallback.
    Input shapes (unbatched 2D/3D varlen):
      x: [L, H, P], dt_raw: [L, H], A: [H] (ALREADY negative -exp(A_log)!),
      B/C: [L, G, N], D: [H], dt_bias: [H], initial_state: [H, P, N] or None,
      wmask: [L] float/bool (1=payload, 0=preroll identity pass-through).
    """
    L, H, P = x.shape
    G, N = B.shape[1], B.shape[2]
    orig_dtype = x.dtype
    dev = x.device
    if dt_softplus:
        dt_in = dt_raw.float()
        if wmask is not None:
            dt_in = torch.where(wmask.bool().unsqueeze(-1), dt_in, torch.full_like(dt_in, -100.0))
        dt_val = F.softplus(dt_in + dt_bias.float().unsqueeze(0))
    else:
        dt_val = dt_raw.float()
        if wmask is not None:
            dt_val = dt_val * wmask.float().unsqueeze(-1)
    B_h = B.float().repeat_interleave(H // G, dim=1) if G != H else B.float()
    C_h = C.float().repeat_interleave(H // G, dim=1) if G != H else C.float()
    S = (
        torch.zeros((H, P, N), dtype=torch.float32, device=dev)
        if initial_state is None
        else initial_state.float().clone()
    )
    ys = []
    A_f = A.float()
    D_f = D.float().view(H, 1)
    x_f = x.float()
    for t in range(L):
        dA = torch.exp((dt_val[t] * A_f).clamp(min=-60.0, max=0.0))  # [H]
        dBx = (dt_val[t].view(H, 1) * x_f[t]).unsqueeze(-1) * B_h[t].unsqueeze(1)  # [H, P, N]
        S = dA.view(H, 1, 1) * S + dBx
        yt = torch.einsum("hpn,hn->hp", S, C_h[t]) + D_f * x_f[t]
        ys.append(yt)
    return torch.stack(ys, dim=0).to(orig_dtype), S


def _pytorch_gdn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    wmask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference GatedDeltaNet recurrence (CPU unit tests & fallback).
      q, k: [L, H_v, d_k], v: [L, H_v, d_v], g: [L, H_v] (log-space), beta: [L, H_v]
      initial_state: [H_v, d_v, d_k] (vLLM GDN layout).
    """
    L, H_v, d_k = k.shape
    d_v = v.shape[-1]
    orig_dtype = v.dtype
    dev = v.device
    g_f = g.float()
    b_f = beta.float()
    if wmask is not None:
        wm = wmask.float().unsqueeze(-1)
        g_f = g_f * wm
        b_f = b_f * wm
    S = (
        torch.zeros((H_v, d_v, d_k), dtype=torch.float32, device=dev)
        if initial_state is None
        else initial_state.float().clone()
    )
    q_f, k_f, v_f = q.float(), k.float(), v.float()
    ys = []
    for t in range(L):
        decay = torch.exp(g_f[t]).view(H_v, 1, 1)
        S_dec = decay * S  # [H_v, d_v, d_k]
        pred_v = torch.einsum("hvk,hk->hv", S_dec, k_f[t])
        delta_v = v_f[t] - pred_v
        S = S_dec + b_f[t].view(H_v, 1, 1) * torch.einsum("hv,hk->hvk", delta_v, k_f[t])
        yt = torch.einsum("hvk,hk->hv", S, q_f[t])
        ys.append(yt)
    return torch.stack(ys, dim=0).to(orig_dtype), S


class HybridModelBridge:
    """Unified single-binary bridge wrapping `runner.model`'s own vLLM layers."""

    def __init__(self, model: Any, vllm_config: Any, device: torch.device) -> None:
        self.top_model = model
        self.vllm_config = vllm_config
        self.device = device
        # Unwrap causal LM / multimodal container to reach `.layers` & `.embed_tokens`
        inner = getattr(model, "model", model)
        if hasattr(inner, "language_model"):
            inner = getattr(inner.language_model, "model", inner.language_model)
        self.inner = inner
        self.layers = list(inner.layers)
        self.n_layers = len(self.layers)

        self.rec_layers: List[int] = []
        self.attn_layers: List[int] = []
        self.attn_modules: Dict[int, Any] = {}
        self.rec_modules: Dict[int, Any] = {}
        self.arch: str = "granite_mamba2"

        for i, layer in enumerate(self.layers):
            if getattr(layer, "mamba", None) is not None:
                self.rec_layers.append(i)
                self.rec_modules[i] = layer.mamba
                self.arch = "granite_mamba2"
            elif getattr(layer, "linear_attn", None) is not None:
                self.rec_layers.append(i)
                self.rec_modules[i] = layer.linear_attn
                self.arch = "qwen35_gdn"
            elif getattr(layer, "self_attn", None) is not None:
                self.attn_layers.append(i)
                self.attn_modules[i] = layer.self_attn.attn

        self.rec_set = set(self.rec_layers)
        self.first_attn = self.attn_layers[0] if self.attn_layers else 0
        self.deep_attn = [i for i in self.attn_layers if i > self.first_attn]
        if self.arch == "granite_mamba2":
            self.probe_layers = [i for i in (15, 25) if i in self.deep_attn] or self.deep_attn[:2]
        else:
            self.probe_layers = [i for i in (11, 15) if i in self.deep_attn] or self.deep_attn[:2]
        self.ee_stop = max(self.probe_layers) if self.probe_layers else self.first_attn

        sa0 = self.layers[self.first_attn].self_attn
        self.num_heads = int(getattr(sa0, "num_heads", getattr(sa0.attn, "num_heads", 1)))
        self.num_kv_heads = int(
            getattr(sa0, "num_key_value_heads", getattr(sa0, "num_kv_heads", getattr(sa0.attn, "num_kv_heads", 1)))
        )
        self.head_dim = int(getattr(sa0, "head_dim", getattr(sa0.attn, "head_size", 128)))
        self.n_rep = max(1, self.num_heads // max(1, self.num_kv_heads))
        self.attn_scale = float(
            getattr(sa0, "attention_multiplier", getattr(sa0, "scaling", getattr(sa0.attn, "scale", self.head_dim**-0.5)))
        )
        self.rotary_emb = getattr(sa0, "rotary_emb", None)
        self.rotary_dim = int(getattr(self.rotary_emb, "rotary_dim", 0) or 0) if self.rotary_emb is not None else 0
        # On Qwen3.5 partial RoPE (rotary_dim=64 < head_dim=256), centroids live on NoPE [64:256]
        self.cent_start_dim = self.rotary_dim if (0 < self.rotary_dim < self.head_dim) else 0
        self.embedding_multiplier = float(getattr(inner, "embedding_multiplier", 1.0) or 1.0)

        rm0 = self.rec_modules[self.rec_layers[0]] if self.rec_layers else None
        self.k_conv = int(getattr(rm0, "conv_kernel_size", getattr(rm0, "d_conv", 4)) or 4)
        self.mamba_chunk_size = int(
            getattr(getattr(vllm_config, "model_config", None), "get_mamba_chunk_size", lambda: 256)() or 256
        )
        # R4-B1: Dedicated non-zero scratch slot (slot 0 == vLLM NULL_BLOCK_ID is skipped by causal_conv1d_fn!)
        n_state_slots = (
            int(rm0.kv_cache[1].shape[0])
            if (rm0 is not None and isinstance(getattr(rm0, "kv_cache", None), (tuple, list)) and len(rm0.kv_cache) >= 2 and rm0.kv_cache[1].ndim >= 1 and rm0.kv_cache[1].shape[0] > 1)
            else int(ZEROSTATE_TELEMETRY.get("zs_slots", 19) or 19)
        )
        self.scratch_slot = max(1, n_state_slots - 1)

        (
            self._causal_conv1d_fn,
            self._mamba_chunk_scan_varlen,
            self._compute_varlen_chunk_meta,
            self._is_conv_dim_first,
        ) = _try_import_triton_mamba_ops()
        _, self._gdn_post_conv_prep, self._gdn_chunk_rule = _try_import_gdn_ops()
        self._causal_conv1d_has_metadata = bool(
            self._causal_conv1d_fn is not None
            and "metadata" in inspect.signature(self._causal_conv1d_fn).parameters
        )

        # Cache recurrent buffer shapes/dtypes once for zero-alloc MambaStagePlan creation
        self.mamba_t_conv: Optional[int] = None
        self.mamba_ssm_out_dim: Optional[int] = None
        self.mamba_conv_dtype: Optional[torch.dtype] = None
        self.mamba_h_dtype: torch.dtype = torch.float16
        if hasattr(inner, "embed_tokens") and hasattr(inner.embed_tokens, "weight"):
            self.mamba_h_dtype = inner.embed_tokens.weight.dtype
        if rm0 is not None:
            if self.arch == "granite_mamba2":
                self.mamba_t_conv = int(getattr(rm0, "tped_conv_size", getattr(rm0, "conv_dim", 0)) or 0) or None
                nh0 = int(getattr(rm0, "tped_dt_size", getattr(rm0, "num_heads", 0)) or 0)
                hd0 = int(getattr(rm0, "head_dim", 0) or 0)
                self.mamba_ssm_out_dim = (nh0 * hd0) if (nh0 > 0 and hd0 > 0) else None
            else:
                if hasattr(rm0, "conv1d") and hasattr(rm0.conv1d, "weight"):
                    self.mamba_t_conv = int(rm0.conv1d.weight.shape[0])
            if isinstance(getattr(rm0, "kv_cache", None), (tuple, list)) and len(rm0.kv_cache) >= 1 and isinstance(rm0.kv_cache[0], torch.Tensor):
                self.mamba_conv_dtype = rm0.kv_cache[0].dtype

    def make_mamba_stage_plan(
        self,
        seq_lens_cpu: Sequence[int],
        slot_indices_cpu: Sequence[int],
        device: Optional[torch.device] = None,
        span_cu_cpu: Optional[Sequence[int]] = None,
        use_init_from_slot: Optional[int] = None,
        h_dtype: Optional[torch.dtype] = None,
        alloc_buffers: bool = True,
    ) -> MambaStagePlan:
        """Build a zero-sync pure-Python `MambaStagePlan` reused across all recurrent layers in a stage."""
        dev = self.device if device is None else device
        return build_mamba_stage_plan(
            seq_lens_cpu=seq_lens_cpu,
            slot_indices_cpu=slot_indices_cpu,
            chunk_size=self.mamba_chunk_size,
            device=dev,
            span_cu_cpu=span_cu_cpu,
            use_init_from_slot=use_init_from_slot,
            conv_dim=(self.mamba_t_conv if alloc_buffers else None),
            k_conv=self.k_conv,
            conv_dtype=(self.mamba_conv_dtype if alloc_buffers else None),
            ssm_out_dim=(self.mamba_ssm_out_dim if (alloc_buffers and self.arch == "granite_mamba2") else None),
            ssm_out_dtype=((h_dtype or self.mamba_h_dtype) if (alloc_buffers and self.arch == "granite_mamba2") else None),
        )

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(self.inner, "embed_input_ids"):
            h = self.inner.embed_input_ids(token_ids)
        else:
            h = self.inner.embed_tokens(token_ids)
        if self.embedding_multiplier != 1.0:
            h = h * self.embedding_multiplier
        return h

    def mlp_residual(self, layer: Any, h: torch.Tensor) -> torch.Tensor:
        res = h
        xn = layer.post_attention_layernorm(h)
        rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
        if self.arch == "granite_mamba2":
            shared = getattr(layer, "shared_mlp", None)
            moe = getattr(layer, "block_sparse_moe", None)
            if shared is None:
                out = moe(xn) if moe is not None else torch.zeros_like(xn)
            elif moe is not None:
                # Clone required because GraniteMoeMoE mutates its input in-place (granitemoehybrid.py:137)
                out = moe(xn.clone()) + shared(xn)
            else:
                out = shared(xn)
            return res + out * rm
        out = layer.mlp(xn)
        if getattr(layer, "layer_scale", False) and hasattr(layer, "ffn_layer_scale"):
            out = out * layer.ffn_layer_scale.view(1, -1)
        return res + out * rm

    def _run_mamba2_layer(
        self,
        li: int,
        h: torch.Tensor,
        slot_idx: int,
        span_cu_seqlens: Optional[torch.Tensor] = None,
        wmask: Optional[torch.Tensor] = None,
        use_init_from_slot: Optional[int] = None,
        write_final_to_slot: Optional[int] = None,
        stage_plan: Optional[MambaStagePlan] = None,
    ) -> torch.Tensor:
        layer = self.layers[li]
        m = layer.mamba
        T = int(h.shape[0])
        res = h
        xn = layer.input_layernorm(h)
        proj = _linear_out(m.in_proj, xn)  # [T, int + conv + dt]
        t_int = int(getattr(m, "tped_intermediate_size", m.intermediate_size))
        t_conv = int(getattr(m, "tped_conv_size", m.conv_dim))
        t_dt = int(getattr(m, "tped_dt_size", m.num_heads))
        gate = proj[:, :t_int]
        hbc, dt_p = torch.split(proj[:, t_int:], [t_conv, t_dt], dim=-1)

        n_heads = t_dt
        n_groups = int(m.n_groups) // max(1, int(getattr(m, "tp_size", 1)))
        hd = int(m.head_dim)
        d_state = int(m.ssm_state_size)

        conv_state = _get_conv_state_view(m, self._is_conv_dim_first)
        ssm_state = m.kv_cache[1]
        if stage_plan is not None:
            dst_slot = int(stage_plan.slot_indices_cpu[0])
            has_init = bool(stage_plan.has_init)
            init_slot = stage_plan.use_init_from_slot
            is_batched = bool(stage_plan.is_batched_seqs)
        else:
            dst_slot = int(slot_idx if write_final_to_slot is None else write_final_to_slot)
            has_init = use_init_from_slot is not None
            init_slot = int(use_init_from_slot) if has_init else None
            is_batched = False
        assert dst_slot >= 1, f"R4-B1 invariant violated: dst_slot={dst_slot} must be >= 1 (slot 0 is NULL_BLOCK_ID!)"

        use_triton = (
            h.is_cuda
            and self._causal_conv1d_fn is not None
            and self._mamba_chunk_scan_varlen is not None
            and (stage_plan is not None or self._compute_varlen_chunk_meta is not None)
        )

        if use_triton:
            conv_kw: Dict[str, Any] = {}
            if stage_plan is not None and self._causal_conv1d_has_metadata and stage_plan.conv_metadata is not None:
                conv_kw["metadata"] = stage_plan.conv_metadata

            # 1. Varlen causal_conv1d_fn across disconnected sparse spans or batched sequences (0 GPU->CPU syncs with stage_plan!)
            if stage_plan is not None:
                if stage_plan.is_multi_span:
                    n_spans = stage_plan.n_spans
                    tmp_conv = stage_plan.tmp_conv
                    if (
                        tmp_conv is not None
                        and tmp_conv.shape == (n_spans, t_conv, self.k_conv - 1)
                        and tmp_conv.dtype == conv_state.dtype
                        and tmp_conv.device == h.device
                    ):
                        tmp_conv.zero_()
                    else:
                        tmp_conv = torch.zeros(
                            (n_spans, t_conv, self.k_conv - 1),
                            dtype=conv_state.dtype,
                            device=h.device,
                        )
                    if has_init and init_slot is not None:
                        tmp_conv[0].copy_(conv_state[init_slot])
                    hbc_out = self._causal_conv1d_fn(
                        hbc.contiguous().transpose(0, 1),
                        m.conv_weights,
                        m.conv1d.bias,
                        activation=m.activation,
                        conv_states=tmp_conv,
                        has_initial_state=stage_plan.hi_conv,
                        cache_indices=stage_plan.c_idx,
                        query_start_loc=stage_plan.qsl_conv,
                        null_block_id=-1,
                        **conv_kw,
                    ).transpose(0, 1)[:T]
                    conv_state[dst_slot].copy_(tmp_conv[-1])
                else:
                    if (not is_batched) and has_init and init_slot is not None and init_slot != dst_slot:
                        conv_state[dst_slot].copy_(conv_state[init_slot])
                    hbc_out = self._causal_conv1d_fn(
                        hbc.contiguous().transpose(0, 1),
                        m.conv_weights,
                        m.conv1d.bias,
                        activation=m.activation,
                        conv_states=conv_state,
                        has_initial_state=stage_plan.hi_conv,
                        cache_indices=stage_plan.c_idx,
                        query_start_loc=stage_plan.qsl_conv,
                        null_block_id=-1,
                        **conv_kw,
                    ).transpose(0, 1)[:T]
            elif span_cu_seqlens is not None and span_cu_seqlens.numel() > 2:
                n_spans = int(span_cu_seqlens.numel()) - 1
                qsl_conv = span_cu_seqlens.to(device=h.device, dtype=torch.int32)
                tmp_conv = torch.zeros(
                    (n_spans, t_conv, self.k_conv - 1),
                    dtype=conv_state.dtype,
                    device=h.device,
                )
                hi_conv = torch.zeros((n_spans,), dtype=torch.bool, device=h.device)
                if has_init and init_slot is not None:
                    tmp_conv[0].copy_(conv_state[init_slot])
                    hi_conv[0] = True
                c_idx = torch.arange(n_spans, dtype=torch.int32, device=h.device)
                hbc_out = self._causal_conv1d_fn(
                    hbc.contiguous().transpose(0, 1),
                    m.conv_weights,
                    m.conv1d.bias,
                    activation=m.activation,
                    conv_states=tmp_conv,
                    has_initial_state=hi_conv,
                    cache_indices=c_idx,
                    query_start_loc=qsl_conv,
                    null_block_id=-1,
                ).transpose(0, 1)[:T]
                conv_state[dst_slot].copy_(tmp_conv[-1])
            else:
                if has_init and init_slot is not None and init_slot != dst_slot:
                    conv_state[dst_slot].copy_(conv_state[init_slot])
                qsl_conv = torch.tensor([0, T], dtype=torch.int32, device=h.device)
                c_idx = torch.tensor([dst_slot], dtype=torch.int32, device=h.device)
                hi_conv = torch.tensor([has_init], dtype=torch.bool, device=h.device)
                hbc_out = self._causal_conv1d_fn(
                    hbc.contiguous().transpose(0, 1),
                    m.conv_weights,
                    m.conv1d.bias,
                    activation=m.activation,
                    conv_states=conv_state,
                    has_initial_state=hi_conv,
                    cache_indices=c_idx,
                    query_start_loc=qsl_conv,
                    null_block_id=-1,
                ).transpose(0, 1)[:T]

            x_p, B_p, C_p = m.split_hidden_states_B_C_fn(hbc_out)

            # 2. Bit-exact write_preroll=False inside native already-compiled Triton SSD kernel:
            # Setting raw dt = -100.0 => softplus(-100 + dt_bias) == 0.0 EXACTLY in FP32
            # => exp(0 * A) == 1.0 (zero decay) & 0 * B * x == 0.0 (zero write) => h_t == h_{t-1}!
            if wmask is not None:
                dt_in = torch.where(
                    wmask.bool().unsqueeze(-1),
                    dt_p,
                    torch.full_like(dt_p, -100.0),
                )
            else:
                dt_in = dt_p

            if stage_plan is not None:
                qsl_ssm = stage_plan.qsl_ssm
                cu_chunk = stage_plan.cu_chunk
                last_chunk = stage_plan.last_chunk
                seq_idx = stage_plan.seq_idx
                fin_idx = stage_plan.fin_idx
                if (
                    stage_plan.ssm_out is not None
                    and stage_plan.ssm_out.shape == (T, n_heads * hd)
                    and stage_plan.ssm_out.dtype == h.dtype
                    and stage_plan.ssm_out.device == h.device
                ):
                    ssm_out = stage_plan.ssm_out
                else:
                    ssm_out = torch.empty((T, n_heads * hd), dtype=h.dtype, device=h.device)
            else:
                qsl_ssm = torch.tensor([0, T], dtype=torch.int32, device=h.device)
                cu_chunk, last_chunk, seq_idx = self._compute_varlen_chunk_meta(
                    qsl_ssm, self.mamba_chunk_size
                )
                ssm_out = torch.empty((T, n_heads * hd), dtype=h.dtype, device=h.device)
                fin_idx = torch.tensor([dst_slot], dtype=torch.int32, device=h.device)

            # Clone init_s to prevent in-place aliasing when use_init_from_slot == dst_slot (R4-B1)!
            init_s = (
                ssm_state[init_slot : init_slot + 1].clone()
                if (has_init and init_slot is not None and not is_batched)
                else None
            )
            self._mamba_chunk_scan_varlen(
                x_p.view(T, n_heads, hd),
                dt_in,
                m.A,  # ALREADY -exp(A_log) at weight load!
                B_p.view(T, n_groups, d_state),
                C_p.view(T, n_groups, d_state),
                chunk_size=self.mamba_chunk_size,
                D=m.D,
                z=None,
                dt_bias=m.dt_bias,
                seq_idx=seq_idx,
                cu_seqlens=qsl_ssm,
                cu_chunk_seqlens=cu_chunk,
                last_chunk_indices=last_chunk,
                initial_states=init_s,
                return_intermediate_states=False,
                dt_softplus=True,
                dt_limit=(0.0, float("inf")),
                out=ssm_out.view(T, n_heads, hd),
                state_dtype=ssm_state.dtype,
                final_states_out=ssm_state,
                final_state_indices=fin_idx,
            )
        else:
            # Pure-PyTorch exact fallback (CPU self-tests & non-Triton environments)
            pw = self.k_conv - 1
            w_dt = m.conv1d.weight.dtype
            if stage_plan is not None and stage_plan.is_batched_seqs:
                ys_b: List[torch.Tensor] = []
                for bi, sl_dst in enumerate(stage_plan.slot_indices_cpu):
                    s0, s1 = stage_plan.qsl_ssm_cpu[bi], stage_plan.qsl_ssm_cpu[bi + 1]
                    seg = hbc[s0:s1].transpose(0, 1).unsqueeze(0).to(w_dt)
                    cin = F.pad(seg, (pw, 0))
                    co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=t_conv)
                    co = F.silu(co) if m.activation in ("silu", "swish") else co
                    conv_state[sl_dst].copy_(cin[0, :, -pw:].detach().contiguous().clone().to(conv_state.dtype))
                    hbc_seg = co[0].transpose(0, 1).to(h.dtype)
                    x_s, B_s, C_s = m.split_hidden_states_B_C_fn(hbc_seg)
                    L_s = s1 - s0
                    y_s, fin_s = _pytorch_mamba2_ssd_ref(
                        x_s.view(L_s, n_heads, hd),
                        dt_p[s0:s1],
                        m.A,
                        B_s.view(L_s, n_groups, d_state),
                        C_s.view(L_s, n_groups, d_state),
                        m.D,
                        m.dt_bias,
                        initial_state=None,
                        wmask=(wmask[s0:s1] if wmask is not None else None),
                        dt_softplus=True,
                    )
                    ssm_state[sl_dst].copy_(fin_s.to(ssm_state.dtype))
                    ys_b.append(y_s.reshape(L_s, n_heads * hd))
                ssm_out = torch.cat(ys_b, dim=0)
            else:
                qsl_list = (
                    list(stage_plan.qsl_conv_cpu)
                    if stage_plan is not None
                    else ([0, T] if span_cu_seqlens is None else [int(v) for v in span_cu_seqlens.tolist()])
                )
                outs_c: List[torch.Tensor] = []
                for si in range(len(qsl_list) - 1):
                    s0, s1 = qsl_list[si], qsl_list[si + 1]
                    seg = hbc[s0:s1].transpose(0, 1).unsqueeze(0).to(w_dt)  # [1, D, L_s]
                    if si == 0 and has_init and init_slot is not None:
                        c_init = conv_state[init_slot].unsqueeze(0).to(w_dt)
                        cin = torch.cat([c_init, seg], dim=-1)
                    else:
                        cin = F.pad(seg, (pw, 0))
                    co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=t_conv)
                    co = F.silu(co) if m.activation in ("silu", "swish") else co
                    outs_c.append(co[0].transpose(0, 1).to(h.dtype))
                    if si == len(qsl_list) - 2:
                        tail_c = cin[0, :, -pw:].detach().contiguous().clone()
                        conv_state[dst_slot].copy_(tail_c.to(conv_state.dtype))
                hbc_out = torch.cat(outs_c, dim=0)
                x_p, B_p, C_p = m.split_hidden_states_B_C_fn(hbc_out)
                init_s = ssm_state[init_slot] if (has_init and init_slot is not None) else None
                y_ref, fin_s = _pytorch_mamba2_ssd_ref(
                    x_p.view(T, n_heads, hd),
                    dt_p,
                    m.A,
                    B_p.view(T, n_groups, d_state),
                    C_p.view(T, n_groups, d_state),
                    m.D,
                    m.dt_bias,
                    initial_state=init_s,
                    wmask=wmask,
                    dt_softplus=True,
                )
                ssm_state[dst_slot].copy_(fin_s.to(ssm_state.dtype))
                ssm_out = y_ref.reshape(T, n_heads * hd)

        normed = m.norm(ssm_out, gate)
        out = _linear_out(m.out_proj, normed)
        rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
        return self.mlp_residual(layer, res + out * rm)

    def _run_gdn_layer(
        self,
        li: int,
        h: torch.Tensor,
        slot_idx: int,
        span_cu_seqlens: Optional[torch.Tensor] = None,
        wmask: Optional[torch.Tensor] = None,
        use_init_from_slot: Optional[int] = None,
        write_final_to_slot: Optional[int] = None,
        stage_plan: Optional[MambaStagePlan] = None,
    ) -> torch.Tensor:
        layer = self.layers[li]
        gdn = layer.linear_attn
        T = int(h.shape[0])
        res = h
        xn = layer.input_layernorm(h)

        # Support both fused (in_proj_qkvz + in_proj_ba) and split mock layouts
        if hasattr(gdn, "in_proj_qkvz") and hasattr(gdn, "in_proj_ba"):
            qkvz = _linear_out(gdn.in_proj_qkvz, xn)
            ba = _linear_out(gdn.in_proj_ba, xn)
            mixed_qkv, z, b_g, a_g = gdn.prepare_gdn_attention_core_inputs(qkvz, ba, T)
        else:
            mixed_qkv = _linear_out(gdn.in_proj_qkv, xn)
            z = _linear_out(gdn.in_proj_z, xn)
            b_g = _linear_out(gdn.in_proj_b, xn)
            a_g = _linear_out(gdn.in_proj_a, xn)

        conv_state = _get_conv_state_view(gdn, self._is_conv_dim_first)
        ssm_state = gdn.kv_cache[1]
        if stage_plan is not None:
            dst_slot = int(stage_plan.slot_indices_cpu[0])
            has_init = bool(stage_plan.has_init)
            init_slot = stage_plan.use_init_from_slot
            is_batched = bool(stage_plan.is_batched_seqs)
        else:
            dst_slot = int(slot_idx if write_final_to_slot is None else write_final_to_slot)
            has_init = use_init_from_slot is not None
            init_slot = int(use_init_from_slot) if has_init else None
            is_batched = False
        assert dst_slot >= 1, f"R4-B1 invariant violated: dst_slot={dst_slot} must be >= 1"

        tp = max(1, int(getattr(gdn, "tp_size", 1)))
        nk = int(gdn.num_k_heads) // tp
        nv = int(gdn.num_v_heads) // tp
        dk = int(gdn.head_k_dim)
        dv = int(gdn.head_v_dim)
        beta_scale = float(getattr(gdn, "beta_scale", 1.0) or 1.0)

        use_triton = (
            h.is_cuda
            and self._causal_conv1d_fn is not None
            and self._gdn_post_conv_prep is not None
            and self._gdn_chunk_rule is not None
        )

        if use_triton:
            conv_w = gdn.conv1d.weight.view(gdn.conv1d.weight.size(0), gdn.conv1d.weight.size(2))
            t_conv_g = int(mixed_qkv.shape[-1])
            conv_kw: Dict[str, Any] = {}
            if stage_plan is not None and self._causal_conv1d_has_metadata and stage_plan.conv_metadata is not None:
                conv_kw["metadata"] = stage_plan.conv_metadata
            if stage_plan is not None:
                if stage_plan.is_multi_span:
                    n_spans = stage_plan.n_spans
                    tmp_conv = stage_plan.tmp_conv
                    if (
                        tmp_conv is not None
                        and tmp_conv.shape == (n_spans, t_conv_g, self.k_conv - 1)
                        and tmp_conv.dtype == conv_state.dtype
                        and tmp_conv.device == h.device
                    ):
                        tmp_conv.zero_()
                    else:
                        tmp_conv = torch.zeros(
                            (n_spans, t_conv_g, self.k_conv - 1),
                            dtype=conv_state.dtype,
                            device=h.device,
                        )
                    if has_init and init_slot is not None:
                        tmp_conv[0].copy_(conv_state[init_slot])
                    conv_out = self._causal_conv1d_fn(
                        mixed_qkv.contiguous().transpose(0, 1),
                        conv_w,
                        gdn.conv1d.bias,
                        activation=getattr(gdn, "activation", "silu"),
                        conv_states=tmp_conv,
                        has_initial_state=stage_plan.hi_conv,
                        cache_indices=stage_plan.c_idx,
                        query_start_loc=stage_plan.qsl_conv,
                        null_block_id=-1,
                        **conv_kw,
                    ).transpose(0, 1)[:T]
                    conv_state[dst_slot].copy_(tmp_conv[-1])
                else:
                    if (not is_batched) and has_init and init_slot is not None and init_slot != dst_slot:
                        conv_state[dst_slot].copy_(conv_state[init_slot])
                    conv_out = self._causal_conv1d_fn(
                        mixed_qkv.contiguous().transpose(0, 1),
                        conv_w,
                        gdn.conv1d.bias,
                        activation=getattr(gdn, "activation", "silu"),
                        conv_states=conv_state,
                        has_initial_state=stage_plan.hi_conv,
                        cache_indices=stage_plan.c_idx,
                        query_start_loc=stage_plan.qsl_conv,
                        null_block_id=-1,
                        **conv_kw,
                    ).transpose(0, 1)[:T]
            elif span_cu_seqlens is not None and span_cu_seqlens.numel() > 2:
                n_spans = int(span_cu_seqlens.numel()) - 1
                qsl_conv = span_cu_seqlens.to(device=h.device, dtype=torch.int32)
                tmp_conv = torch.zeros(
                    (n_spans, t_conv_g, self.k_conv - 1),
                    dtype=conv_state.dtype,
                    device=h.device,
                )
                hi_conv = torch.zeros((n_spans,), dtype=torch.bool, device=h.device)
                if has_init and init_slot is not None:
                    tmp_conv[0].copy_(conv_state[init_slot])
                    hi_conv[0] = True
                c_idx = torch.arange(n_spans, dtype=torch.int32, device=h.device)
                conv_out = self._causal_conv1d_fn(
                    mixed_qkv.contiguous().transpose(0, 1),
                    conv_w,
                    gdn.conv1d.bias,
                    activation=getattr(gdn, "activation", "silu"),
                    conv_states=tmp_conv,
                    has_initial_state=hi_conv,
                    cache_indices=c_idx,
                    query_start_loc=qsl_conv,
                    null_block_id=-1,
                ).transpose(0, 1)[:T]
                conv_state[dst_slot].copy_(tmp_conv[-1])
            else:
                if has_init and init_slot is not None and init_slot != dst_slot:
                    conv_state[dst_slot].copy_(conv_state[init_slot])
                qsl_conv = torch.tensor([0, T], dtype=torch.int32, device=h.device)
                c_idx = torch.tensor([dst_slot], dtype=torch.int32, device=h.device)
                hi_conv = torch.tensor([has_init], dtype=torch.bool, device=h.device)
                conv_out = self._causal_conv1d_fn(
                    mixed_qkv.contiguous().transpose(0, 1),
                    conv_w,
                    gdn.conv1d.bias,
                    activation=getattr(gdn, "activation", "silu"),
                    conv_states=conv_state,
                    has_initial_state=hi_conv,
                    cache_indices=c_idx,
                    query_start_loc=qsl_conv,
                    null_block_id=-1,
                ).transpose(0, 1)[:T]

            q_g, k_g, v_g, g_log, beta = self._gdn_post_conv_prep(
                conv_output=conv_out,
                a=a_g,
                b=b_g,
                A_log=gdn.A_log,
                dt_bias=gdn.dt_bias,
                num_k_heads=nk,
                head_k_dim=dk,
                head_v_dim=dv,
                apply_l2norm=True,
                output_g_exp=False,
                beta_scale=beta_scale,
            )
            # Bit-exact write_preroll=False inside FLA GDN Triton kernel: g=0 => exp(0)=1, beta=0 => S_t=S_{t-1}!
            if wmask is not None:
                wm = wmask.to(dtype=g_log.dtype).unsqueeze(-1)
                g_log = g_log * wm
                beta = beta * wmask.to(dtype=beta.dtype).unsqueeze(-1)

            n_seqs = len(stage_plan.seq_lens_cpu) if stage_plan is not None else 1
            init_s = (
                ssm_state[init_slot : init_slot + 1].to(torch.float32).clone()
                if (has_init and init_slot is not None and not is_batched)
                else torch.zeros((n_seqs, nv, dv, dk), dtype=torch.float32, device=h.device)
            )
            cu_s = stage_plan.qsl_ssm if stage_plan is not None else torch.tensor([0, T], dtype=torch.int32, device=h.device)
            core_out, fin_s = self._gdn_chunk_rule(
                q=q_g.unsqueeze(0),
                k=k_g.unsqueeze(0),
                v=v_g.unsqueeze(0),
                g=g_log.unsqueeze(0),
                beta=beta.unsqueeze(0),
                initial_state=init_s,
                output_final_state=True,
                cu_seqlens=cu_s,
                use_qk_l2norm_in_kernel=False,
            )
            if stage_plan is not None and is_batched:
                for bi, sl_dst in enumerate(stage_plan.slot_indices_cpu):
                    ssm_state[sl_dst].copy_(fin_s[bi].to(ssm_state.dtype))
            else:
                ssm_state[dst_slot].copy_(fin_s[0].to(ssm_state.dtype))
            core_out = core_out.squeeze(0)  # [T, nv, dv]
        else:
            pw = self.k_conv - 1
            t_conv = mixed_qkv.shape[-1]
            w_dt = gdn.conv1d.weight.dtype
            if stage_plan is not None and stage_plan.is_batched_seqs:
                ys_b = []
                for bi, sl_dst in enumerate(stage_plan.slot_indices_cpu):
                    s0, s1 = stage_plan.qsl_ssm_cpu[bi], stage_plan.qsl_ssm_cpu[bi + 1]
                    seg = mixed_qkv[s0:s1].transpose(0, 1).unsqueeze(0).to(w_dt)
                    cin = F.pad(seg, (pw, 0))
                    co = F.silu(F.conv1d(cin, gdn.conv1d.weight, gdn.conv1d.bias, padding=0, groups=t_conv))
                    conv_state[sl_dst].copy_(cin[0, :, -pw:].detach().contiguous().clone().to(conv_state.dtype))
                    co_seg = co[0].transpose(0, 1).to(h.dtype)
                    L_s = s1 - s0
                    q_g, k_g, v_g = torch.split(co_seg, [nk * dk, nk * dk, nv * dv], dim=-1)
                    q_g = F.normalize(q_g.view(L_s, nk, dk).float(), p=2, dim=-1)
                    k_g = F.normalize(k_g.view(L_s, nk, dk).float(), p=2, dim=-1)
                    if nv != nk:
                        q_g = q_g.repeat_interleave(nv // nk, dim=1)
                        k_g = k_g.repeat_interleave(nv // nk, dim=1)
                    v_g = v_g.view(L_s, nv, dv)
                    g_log = -torch.exp(gdn.A_log.float()).unsqueeze(0) * F.softplus(
                        a_g[s0:s1].float() + gdn.dt_bias.float().unsqueeze(0)
                    )
                    beta = torch.sigmoid(b_g[s0:s1].float()) * beta_scale
                    co_o, fin_s = _pytorch_gdn_ref(
                        q_g, k_g, v_g, g_log, beta, initial_state=None,
                        wmask=(wmask[s0:s1] if wmask is not None else None),
                    )
                    ssm_state[sl_dst].copy_(fin_s.to(ssm_state.dtype))
                    ys_b.append(co_o)
                core_out = torch.cat(ys_b, dim=0)
            else:
                qsl_list = (
                    list(stage_plan.qsl_conv_cpu)
                    if stage_plan is not None
                    else ([0, T] if span_cu_seqlens is None else [int(v) for v in span_cu_seqlens.tolist()])
                )
                outs_c = []
                for si in range(len(qsl_list) - 1):
                    s0, s1 = qsl_list[si], qsl_list[si + 1]
                    seg = mixed_qkv[s0:s1].transpose(0, 1).unsqueeze(0).to(w_dt)
                    if si == 0 and has_init and init_slot is not None:
                        cin = torch.cat([conv_state[init_slot].unsqueeze(0).to(w_dt), seg], dim=-1)
                    else:
                        cin = F.pad(seg, (pw, 0))
                    co = F.silu(F.conv1d(cin, gdn.conv1d.weight, gdn.conv1d.bias, padding=0, groups=t_conv))
                    outs_c.append(co[0].transpose(0, 1).to(h.dtype))
                    if si == len(qsl_list) - 2:
                        conv_state[dst_slot].copy_(cin[0, :, -pw:].detach().contiguous().clone().to(conv_state.dtype))
                conv_out = torch.cat(outs_c, dim=0)
                q_g, k_g, v_g = torch.split(conv_out, [nk * dk, nk * dk, nv * dv], dim=-1)
                q_g = F.normalize(q_g.view(T, nk, dk).float(), p=2, dim=-1)
                k_g = F.normalize(k_g.view(T, nk, dk).float(), p=2, dim=-1)
                if nv != nk:
                    q_g = q_g.repeat_interleave(nv // nk, dim=1)
                    k_g = k_g.repeat_interleave(nv // nk, dim=1)
                v_g = v_g.view(T, nv, dv)
                g_log = -torch.exp(gdn.A_log.float()).unsqueeze(0) * F.softplus(
                    a_g.float() + gdn.dt_bias.float().unsqueeze(0)
                )
                beta = torch.sigmoid(b_g.float()) * beta_scale
                init_s = ssm_state[init_slot] if (has_init and init_slot is not None) else None
                core_out, fin_s = _pytorch_gdn_ref(q_g, k_g, v_g, g_log, beta, initial_state=init_s, wmask=wmask)
                ssm_state[dst_slot].copy_(fin_s.to(ssm_state.dtype))

        normed = gdn.norm(core_out.reshape(T, nv * dv), z.reshape(T, nv * dv))
        out = _linear_out(gdn.out_proj, normed)
        if getattr(layer, "layer_scale", False) and hasattr(layer, "attn_layer_scale"):
            out = out * layer.attn_layer_scale.view(1, -1)
        return self.mlp_residual(layer, res + out)

    def rec_layer_forward(
        self,
        li: int,
        h: torch.Tensor,
        slot_idx: int,
        span_cu_seqlens: Optional[torch.Tensor] = None,
        wmask: Optional[torch.Tensor] = None,
        use_init_from_slot: Optional[int] = None,
        write_final_to_slot: Optional[int] = None,
        stage_plan: Optional[MambaStagePlan] = None,
    ) -> torch.Tensor:
        if self.arch == "granite_mamba2":
            return self._run_mamba2_layer(
                li, h, slot_idx, span_cu_seqlens, wmask, use_init_from_slot, write_final_to_slot, stage_plan=stage_plan
            )
        return self._run_gdn_layer(
            li, h, slot_idx, span_cu_seqlens, wmask, use_init_from_slot, write_final_to_slot, stage_plan=stage_plan
        )

    def _project_qkv_and_gate(
        self, sa: Any, xn: torch.Tensor, positions: torch.Tensor, q_only: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        T = int(xn.shape[0])
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        has_gate = bool(getattr(sa, "attn_output_gate", False))

        if (
            q_only
            and not has_gate
            and hasattr(sa.qkv_proj, "weight")
            and sa.qkv_proj.weight.ndim == 2
            and sa.qkv_proj.weight.shape[0] == q_dim + 2 * kv_dim
            and sa.qkv_proj.weight.dtype == xn.dtype
        ):
            # Fast q_proj-only early-exit GEMM (skips K/V projection on final probe layer!)
            w_q = sa.qkv_proj.weight[:q_dim]
            b_q = sa.qkv_proj.bias[:q_dim] if getattr(sa.qkv_proj, "bias", None) is not None else None
            q = F.linear(xn, w_q, b_q)
            k = v = gate = None
            if getattr(sa, "q_norm", None) is not None:
                q = sa.q_norm(q.view(T, self.num_heads, self.head_dim)).view(T, q_dim)
            if getattr(sa, "rotary_emb", None) is not None:
                dummy_k = torch.zeros((T, kv_dim), dtype=q.dtype, device=q.device)
                q, _ = sa.rotary_emb(positions, q, dummy_k)
            return q.view(T, self.num_heads, self.head_dim), k, v, gate

        qkv = _linear_out(sa.qkv_proj, xn)
        if has_gate and hasattr(sa, "_project_qkv_gate"):
            q, k, v, gate = sa._project_qkv_gate(qkv, positions)
            return (
                q.view(T, self.num_heads, self.head_dim),
                k.view(T, self.num_kv_heads, self.head_dim),
                v.view(T, self.num_kv_heads, self.head_dim),
                gate,
            )

        if has_gate:
            q_gate, k, v = qkv.split([q_dim * 2, kv_dim, kv_dim], dim=-1)
            q_gate = q_gate.view(T, self.num_heads, self.head_dim * 2)
            q, gate = q_gate.chunk(2, dim=-1)
            q = q.reshape(T, q_dim)
            gate = gate.reshape(T, q_dim)
        else:
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            gate = None

        if getattr(sa, "q_norm", None) is not None:
            q = sa.q_norm(q.view(T, self.num_heads, self.head_dim)).view(T, q_dim)
        if getattr(sa, "k_norm", None) is not None:
            k = sa.k_norm(k.view(T, self.num_kv_heads, self.head_dim)).view(T, kv_dim)
        if getattr(sa, "rotary_emb", None) is not None:
            q, k = sa.rotary_emb(positions, q, k)
        return (
            q.view(T, self.num_heads, self.head_dim),
            k.view(T, self.num_kv_heads, self.head_dim),
            v.view(T, self.num_kv_heads, self.head_dim),
            gate,
        )

    def attn_probe_q(self, li: int, h: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Compute `q_proj`-only `[1, H_q, L_q, d_cent]` for Stage-0 early-exit centroid scoring."""
        layer = self.layers[li]
        xn = layer.input_layernorm(h)
        q, _, _, _ = self._project_qkv_and_gate(layer.self_attn, xn, positions, q_only=True)
        q_sub = q[..., self.cent_start_dim :] if self.cent_start_dim > 0 else q
        return q_sub.transpose(0, 1).unsqueeze(0)  # [1, H_q, L_q, d_cent]

    def gather_kv_from_blocks(
        self, li: int, blk_ids: torch.Tensor, seq_len: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather `[seq_len, H_kv, hd]` (K, V) from `BlockPool(16)` physical blocks."""
        k_view, v_view = split_kv_cache_views(self.attn_modules[li], self.head_dim)
        bids = blk_ids.to(device=k_view.device, dtype=torch.long)
        k_g = k_view[bids].reshape(-1, self.num_kv_heads, self.head_dim)[:seq_len]
        v_g = v_view[bids].reshape(-1, self.num_kv_heads, self.head_dim)[:seq_len]
        return k_g, v_g

    def scatter_kv_to_blocks(
        self,
        li: int,
        blk_ids: torch.Tensor,
        positions: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
    ) -> None:
        """Scatter `[N, H_kv, hd]` (K, V) into `BlockPool(16)` physical blocks at `positions`."""
        if positions.numel() == 0:
            return
        k_view, v_view = split_kv_cache_views(self.attn_modules[li], self.head_dim)
        pos_l = positions.to(device=k_view.device, dtype=torch.long)
        b_idx = blk_ids.to(device=k_view.device, dtype=torch.long)[pos_l // 16]
        b_off = pos_l % 16
        k_view[b_idx, b_off] = k_src.to(dtype=k_view.dtype)
        v_view[b_idx, b_off] = v_src.to(dtype=v_view.dtype)

    def attn_layer_forward(
        self,
        li: int,
        h: torch.Tensor,
        positions: torch.Tensor,
        k_prefix: Optional[torch.Tensor] = None,
        v_prefix: Optional[torch.Tensor] = None,
        append_self_kv: bool = True,
        sparse_q_pos: Optional[torch.Tensor] = None,
        return_q_for_cent: bool = False,
        return_q_full: bool = False,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Turing-safe (`repeat_interleave`, O(L) memory-efficient SDPA) exact causal / sparse-causal
        Attention layer pass using `runner.model`'s own weights.
          - When `sparse_q_pos` is None and `append_self_kv=True`: query tokens attend to
            `[k_prefix, k_self]` with standard causal mask (`k_pos <= q_pos`).
          - When `sparse_q_pos` is None and `append_self_kv=False`: `k_prefix` ALREADY contains
            all `[0..T)` keys (read-only exact prefix reuse!), `is_causal=True`.
          - When `sparse_q_pos` is Tensor `[T]`: `k_prefix` contains `[0..C)` keys (with payload
            already updated in-place for RAG / CoW if applicable), and query `i` at `sparse_q_pos[i]`
            attends to `k_pos <= sparse_q_pos[i]`.
          - When `return_q_full=True`: returns full-`head_dim` `[1, H_q, T, hd]` `q` with ZERO extra GEMMs.
        """
        layer = self.layers[li]
        sa = layer.self_attn
        T = int(h.shape[0])
        res = h
        xn = layer.input_layernorm(h)
        q_only = (not append_self_kv) and (not return_kv)
        q, k_self, v_self, gate = self._project_qkv_and_gate(sa, xn, positions, q_only=q_only)

        q_cent = None
        if return_q_full:
            q_cent = q.transpose(0, 1).unsqueeze(0)  # [1, H_q, T, hd]
        elif return_q_for_cent:
            q_sub = q[..., self.cent_start_dim :] if self.cent_start_dim > 0 else q
            q_cent = q_sub.transpose(0, 1).unsqueeze(0)  # [1, H_q, T, d_c]

        if append_self_kv:
            assert k_self is not None and v_self is not None
            if k_prefix is not None and k_prefix.shape[0] > 0:
                K_all = torch.cat([k_prefix, k_self], dim=0)
                V_all = torch.cat([v_prefix, v_self], dim=0)
            else:
                K_all, V_all = k_self, v_self
        else:
            assert k_prefix is not None and v_prefix is not None
            K_all, V_all = k_prefix, v_prefix

        L_k = int(K_all.shape[0])
        # Format [1, H, L, hd] with explicit repeat_interleave (Turing sm_75 Memory-Efficient SDPA!)
        q_sdpa = q.transpose(0, 1).unsqueeze(0)  # [1, H_q, T, hd]
        k_sdpa = K_all.transpose(0, 1).unsqueeze(0)
        v_sdpa = V_all.transpose(0, 1).unsqueeze(0)
        if self.n_rep > 1:
            k_sdpa = k_sdpa.repeat_interleave(self.n_rep, dim=1)
            v_sdpa = v_sdpa.repeat_interleave(self.n_rep, dim=1)

        if sparse_q_pos is not None:
            k_pos = torch.arange(L_k, device=h.device)
            am = k_pos.unsqueeze(0) <= sparse_q_pos.to(h.device).unsqueeze(1)
            # A4: Float additive mask dispatches memory-efficient SDPA on Turing sm_75 instead of MATH!
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_sdpa.dtype)
            ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=am_f, scale=self.attn_scale)
        elif k_prefix is None or k_prefix.shape[0] == 0 or (not append_self_kv and L_k == T):
            ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=self.attn_scale)
        else:
            p_len = int(k_prefix.shape[0])
            k_pos = torch.arange(L_k, device=h.device)
            q_pos = torch.arange(p_len, p_len + T, device=h.device)
            am = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_sdpa.dtype)
            ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=am_f, scale=self.attn_scale)

        ao_flat = ao[0].transpose(0, 1).reshape(T, self.num_heads * self.head_dim)
        if gate is not None:
            ao_flat = ao_flat * torch.sigmoid(gate)
        out = _linear_out(sa.o_proj, ao_flat)
        rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
        if getattr(layer, "layer_scale", False) and hasattr(layer, "attn_layer_scale"):
            out = out * layer.attn_layer_scale.view(1, -1)
        h_out = self.mlp_residual(layer, res + out * rm)
        kv_ret = (k_self, v_self) if return_kv else None
        return h_out, q_cent, kv_ret


# ============================================================================
# 5. SINGLE-BINARY RECOVERY ENGINE (STAGE-1 -> STAGE-0 -> STAGE-2, NO ZEROTILE!)
# ============================================================================


def _sync_ms(t0: float, do_cuda_sync: bool, device: torch.device) -> float:
    if do_cuda_sync and device.type == "cuda":
        torch.cuda.synchronize(device)
    return 1000.0 * (time.perf_counter() - t0)


class ZeroStateFusedRecoveryEngine:
    """Executes single-binary ZeroState-V1 pre-recovery inside `MambaHybridModelState.preprocess_state`
    and flat INT8 centroid population right after `GPUModelRunner.execute_model`'s model forward.
    """

    def __init__(
        self,
        runner: Any,
        kv_cache_config: Any,
        cfg: Optional[ZeroStateFusedConfig] = None,
    ) -> None:
        self.runner = runner
        self.kv_cache_config = kv_cache_config
        self.cfg = cfg or ZeroStateFusedConfig.from_env()
        self.device = runner.device
        self.bridge = HybridModelBridge(runner.model, runner.vllm_config, self.device)

        groups = list(getattr(kv_cache_config, "kv_cache_groups", []) or [])
        self.attn_gid = next(
            (i for i, g in enumerate(groups) if not _is_mamba_obj(g)),
            0,
        )
        self.mamba_gid = next(
            (i for i, g in enumerate(groups) if _is_mamba_obj(g)),
            1 if len(groups) > 1 else 0,
        )
        num_blks = int(getattr(kv_cache_config, "num_blocks", 16) or 16)
        self.centroid_store = ZeroStateCentroidStore(
            num_blocks=num_blks,
            probe_layers=self.bridge.probe_layers,
            num_kv_heads=self.bridge.num_kv_heads,
            head_dim=self.bridge.head_dim,
            cent_start_dim=self.bridge.cent_start_dim,
            device=self.device,
            num_total_attn_layers=max(1, len(self.bridge.attn_layers)),
            block_size=16,
            kv_dtype_bytes=2,
        )
        self.chunk_store = get_global_chunk_store()
        # Ephemeral OS-style Copy-on-Write (CoW-15%) Attention block arena at [num_blks .. num_blks + cow_blks - 1]
        # Sized directly from live Attention KV tensor shape[0] - num_blks so it works identically in MP=0, MP=1 & mocks!
        phys_avail = num_blks
        if self.bridge.attn_layers:
            try:
                kv0, _ = split_kv_cache_views(self.bridge.attn_modules[self.bridge.first_attn], self.bridge.head_dim)
                phys_avail = int(kv0.shape[0])
            except Exception:
                phys_avail = num_blks
        cow_blks = max(0, phys_avail - num_blks)
        self.cow_arena = EphemeralCoWBlockArena(base_bid=num_blks, num_cow_blocks=cow_blks)

    def _get_prompt_ids_tensor(self, req_idx: int, length: int) -> torch.Tensor:
        ati = self.runner.req_states.all_token_ids
        if hasattr(ati, "gpu"):
            # StagedWriteTensor.gpu works in both dense-GPU and UVA-backed modes (vLLM 0.35.0 buffer_utils.py:195-200)!
            return ati.gpu[req_idx, :length].to(device=self.device, dtype=torch.long).contiguous()
        arr = ati.np[req_idx, :length]
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=self.device, dtype=torch.long)

    def _probe_stage0_and_select(
        self,
        h_q: torch.Tensor,
        q_pos: torch.Tensor,
        blk_ids_prefix: torch.Tensor,
        c_len: int,
        cent_override: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        chunk_lens_override: Optional[List[int]] = None,
        chunk_tile_offs: Optional[List[int]] = None,
        stage0_kv_out: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> List[int]:
        """Stage 0: Run `h_q` (`<=256` grounded suffix tokens) through layers `first_attn+1 .. ee_stop`
        with `q_proj`-only early-exit at `ee_stop`, score INT8 centroids at `probe_layers`,
        and return sorted global selected token positions inside `[0 .. c_len)` (NO ZeroTile!).

        For flat exact-prefix (`cent_override is None`, `K == 1`):
          - Excludes Block 0 (BOS/system attention sink) from centroid softmax (`sal[0] = 0.0`),
          - Uses `allocate_block16_stratified_dilated` (`window_blks=16`, straddle-safe 1-block right dilation).
        For multi-chunk RAG (`cent_override is not None`):
          - Preserves exact per-chunk `allocate_block16_topk` untouched.
        """
        b = self.bridge
        cfg = self.cfg
        n_tiles_total = (
            int(cent_override[b.probe_layers[0]][0].shape[0])
            if cent_override is not None
            else int(blk_ids_prefix.numel())
        )
        sal = torch.zeros((n_tiles_total,), dtype=torch.float32, device=self.device)
        exclude_sink = 1 if (cent_override is None and n_tiles_total > 1) else 0
        score_blk_ids = blk_ids_prefix[exclude_sink:] if cent_override is None else blk_ids_prefix
        hq = h_q
        s0_plan = b.make_mamba_stage_plan(
            [int(hq.shape[0])], [b.scratch_slot], device=self.device, h_dtype=hq.dtype
        )

        for li in range(b.first_attn + 1, b.ee_stop + 1):
            if li in b.rec_set:
                # R4-B1: Dedicated non-zero scratch slot + zero-sync precomputed Stage-0 MambaStagePlan!
                hq = b.rec_layer_forward(
                    li,
                    hq,
                    slot_idx=b.scratch_slot,
                    use_init_from_slot=None,
                    write_final_to_slot=b.scratch_slot,
                    stage_plan=s0_plan,
                )
            elif li == b.ee_stop:
                q_c = b.attn_probe_q(li, hq, q_pos)
                if q_c.shape[2] > cfg.probe_max_q:
                    q_c = q_c[:, :, -cfg.probe_max_q :, :]
                if cent_override is not None:
                    cq, cs = cent_override[li]
                    sal = sal + score_int8_tile_centroids(q_c, cq, cs, b.n_rep, b.attn_scale)
                else:
                    cq, cs = self.centroid_store.gather(li, score_blk_ids)
                    sal[exclude_sink:] = sal[exclude_sink:] + score_int8_tile_centroids(
                        q_c, cq, cs, b.n_rep, b.attn_scale
                    )
                break
            else:
                k_pre, v_pre = b.gather_kv_from_blocks(li, blk_ids_prefix, c_len)
                if stage0_kv_out is not None:
                    stage0_kv_out[li] = (k_pre, v_pre)
                want_c = li in b.probe_layers
                hq, q_c, _ = b.attn_layer_forward(
                    li,
                    hq,
                    q_pos,
                    k_prefix=k_pre,
                    v_prefix=v_pre,
                    append_self_kv=True,
                    return_q_for_cent=want_c,
                )
                if want_c and q_c is not None:
                    if q_c.shape[2] > cfg.probe_max_q:
                        q_c = q_c[:, :, -cfg.probe_max_q :, :]
                    if cent_override is not None:
                        cq, cs = cent_override[li]
                        sal = sal + score_int8_tile_centroids(q_c, cq, cs, b.n_rep, b.attn_scale)
                    else:
                        cq, cs = self.centroid_store.gather(li, score_blk_ids)
                        sal[exclude_sink:] = sal[exclude_sink:] + score_int8_tile_centroids(
                            q_c, cq, cs, b.n_rep, b.attn_scale
                        )

        sc_np = (sal / max(1, len(b.probe_layers))).detach().cpu().numpy()
        if chunk_lens_override is not None and chunk_tile_offs is not None:
            per_chunk_sc = [
                sc_np[chunk_tile_offs[ci] : chunk_tile_offs[ci + 1]]
                for ci in range(len(chunk_lens_override))
            ]
            sels = allocate_block16_topk(
                per_chunk_sc,
                chunk_lens_override,
                keep_ratio=cfg.keep_ratio,
                w_head=cfg.w_head,
                w_tail=cfg.w_tail,
            )
            return sels  # type: ignore[return-value]

        return allocate_block16_stratified_dilated(
            sc_np,
            c_len,
            keep_ratio=cfg.keep_ratio,
            w_head=cfg.w_head,
            w_tail=cfg.w_tail,
            window_blks=16,
        )

    @torch.inference_mode()
    def _recover_short_dense_exact(
        self, req_idx: int, c_len: int, attn_blks: torch.Tensor, slot_idx: int, req_id: str = ""
    ) -> Dict[str, Any]:
        """Exact prefix hit with `C <= C*`: 1 zero-sync dense pass (`stage0 = 0 ms`) reading exact
        cached Attention KV READ-ONLY and writing 100% exact Mamba/GDN state into `slot_idx`.
        """
        b = self.bridge
        rec_t = self.cfg.record_timing
        rec: Dict[str, Any] = {
            "req_id": req_id,
            "path": "short_dense_exact",
            "short_dense_recon_ms": 0.0,
            "stage1_ms": 0.0,
            "int8_probe_ms": 0.0,
            "stage2_sparse_ms": 0.0,
            "chunk_scatter_ms": 0.0,
            "total_recovery_ms": 0.0,
            "batch_size": 1,
        }
        if rec_t:
            ZEROSTATE_TELEMETRY["timing_records"].append(rec)
        t0 = _begin_timing(rec_t, self.device)
        ids = self._get_prompt_ids_tensor(req_idx, c_len)
        pos = torch.arange(c_len, device=self.device, dtype=torch.long)
        h = b.embed(ids)
        plan = b.make_mamba_stage_plan([c_len], [slot_idx], device=self.device, h_dtype=h.dtype)
        for li in range(b.n_layers):
            if li in b.rec_set:
                h = b.rec_layer_forward(
                    li, h, slot_idx=slot_idx, use_init_from_slot=None, write_final_to_slot=slot_idx, stage_plan=plan
                )
            else:
                k_pre, v_pre = b.gather_kv_from_blocks(li, attn_blks, c_len)
                h, _, _ = b.attn_layer_forward(
                    li, h, pos, k_prefix=k_pre, v_prefix=v_pre, append_self_kv=False
                )
        _end_timing("short_dense_recon_ms", t0, self.device, rec_list=[rec], add_to_total_recovery=True)
        ZEROSTATE_TELEMETRY["recovery_calls_short_dense"] += 1
        return rec

    @torch.inference_mode()
    def _recover_short_dense_exact_batch(
        self, items: Sequence[Tuple[str, int, int, torch.Tensor, int]]
    ) -> List[Dict[str, Any]]:
        """Batched multi-request `short_dense_exact` (`B >= 2` concurrent prefix hits in one step):
        packs all `B` sequences into ONE varlen `MambaStagePlan` sharing a single weight read across
        all 36 Mamba-2/GDN layers AND shared `input_layernorm` / `q_proj` / `o_proj` / `MLP` on the
        4 Attention layers (with per-request read-only SDPA over each request's cached prefix blocks).
        """
        b = self.bridge
        rec_t = self.cfg.record_timing
        B = len(items)
        recs: List[Dict[str, Any]] = []
        for req_id, _, _, _, _ in items:
            r: Dict[str, Any] = {
                "req_id": req_id,
                "path": "short_dense_exact",
                "short_dense_recon_ms": 0.0,
                "stage1_ms": 0.0,
                "int8_probe_ms": 0.0,
                "stage2_sparse_ms": 0.0,
                "chunk_scatter_ms": 0.0,
                "total_recovery_ms": 0.0,
                "batch_size": B,
            }
            recs.append(r)
            if rec_t:
                ZEROSTATE_TELEMETRY["timing_records"].append(r)

        t0 = _begin_timing(rec_t, self.device)
        seq_lens = [int(c_len) for _, _, c_len, _, _ in items]
        slots = [int(slot_i) for _, _, _, _, slot_i in items]
        ids_cat = torch.cat([self._get_prompt_ids_tensor(req_idx, c_len) for _, req_idx, c_len, _, _ in items], dim=0)
        pos_cat = torch.cat([torch.arange(c_len, device=self.device, dtype=torch.long) for c_len in seq_lens], dim=0)
        h = b.embed(ids_cat)
        plan = b.make_mamba_stage_plan(seq_lens, slots, device=self.device, h_dtype=h.dtype)

        for li in range(b.n_layers):
            if li in b.rec_set:
                h = b.rec_layer_forward(li, h, slot_idx=slots[0], stage_plan=plan)
            else:
                layer = b.layers[li]
                sa = layer.self_attn
                res = h
                xn = layer.input_layernorm(h)
                q_all, _, _, gate_all = b._project_qkv_and_gate(sa, xn, pos_cat, q_only=True)
                ao_parts: List[torch.Tensor] = []
                off = 0
                for _, _, c_i, attn_blks_i, _ in items:
                    q_i = q_all[off : off + c_i]
                    k_pre, v_pre = b.gather_kv_from_blocks(li, attn_blks_i, c_i)
                    q_sdpa = q_i.transpose(0, 1).unsqueeze(0)
                    k_sdpa = k_pre.transpose(0, 1).unsqueeze(0)
                    v_sdpa = v_pre.transpose(0, 1).unsqueeze(0)
                    if b.n_rep > 1:
                        k_sdpa = k_sdpa.repeat_interleave(b.n_rep, dim=1)
                        v_sdpa = v_sdpa.repeat_interleave(b.n_rep, dim=1)
                    ao_i = F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=True, scale=b.attn_scale
                    )
                    ao_parts.append(ao_i[0].transpose(0, 1).reshape(c_i, b.num_heads * b.head_dim))
                    off += c_i
                ao_flat = torch.cat(ao_parts, dim=0)
                if gate_all is not None:
                    ao_flat = ao_flat * torch.sigmoid(gate_all)
                out = _linear_out(sa.o_proj, ao_flat)
                rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
                if getattr(layer, "layer_scale", False) and hasattr(layer, "attn_layer_scale"):
                    out = out * layer.attn_layer_scale.view(1, -1)
                h = b.mlp_residual(layer, res + out * rm)

        _end_timing("short_dense_recon_ms", t0, self.device, rec_list=recs, add_to_total_recovery=True)
        ZEROSTATE_TELEMETRY["recovery_calls_short_dense"] += B
        return recs

    @torch.inference_mode()
    def _recover_long_exact_sparse(
        self,
        req_idx: int,
        c_len: int,
        prompt_len: int,
        attn_blks: torch.Tensor,
        slot_idx: int,
        req_id: str = "",
        batch_idx: int = -1,
        attn_bt_ref: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Exact prefix hit with `C > C*`:
          - Stage 1: Layers `0..first_attn-1` on prefix -> `slot_idx`; ground suffix `q_ids` through
            `0..first_attn` returning full-`head_dim` `q_f` (ZERO extra GEMMs!).
          - Stage 0 (`~0.3 ms`, 0 deep probe layers!): Warm Layer-`first_attn` Exact-KV MaxPool
            `score_exact_kv_blocks_pool` + `allocate_block16_topk_dilated` (`w_head=32`, 1-block right dilation).
          - OS-style Page-Table `CoW-15%`: Allocates private CoW blocks ONLY for the ~15% payload-touched
            prefix blocks, copies shared -> CoW across all Attention layers, atomically swaps BOTH
            `input_block_tables[attn_gid][bi]` and persistent `runner.block_tables.block_tables[attn_gid].gpu[req_idx]`.
          - Stage 2: Refreshes ONLY the 15% selected payload `(K_s, V_s)` in private CoW blocks (zero
            mutation of shared blocks!), co-aligning deep Attention keys with the sparse Mamba manifold!
        """
        b = self.bridge
        cfg = self.cfg
        rec_t = cfg.record_timing
        rec: Dict[str, Any] = {
            "req_id": req_id,
            "path": "long_exact_sparse",
            "short_dense_recon_ms": 0.0,
            "stage1_ms": 0.0,
            "int8_probe_ms": 0.0,
            "stage2_sparse_ms": 0.0,
            "chunk_scatter_ms": 0.0,
            "total_recovery_ms": 0.0,
            "c_len": c_len,
            "cow_blocks_used": 0,
        }
        if rec_t:
            ZEROSTATE_TELEMETRY["timing_records"].append(rec)

        full_ids = self._get_prompt_ids_tensor(req_idx, prompt_len)
        pre_ids = full_ids[:c_len]
        l_suf = prompt_len - c_len
        q_run = min(256, l_suf)
        q_start = c_len if l_suf <= 256 else (prompt_len - q_run)
        q_ids = full_ids[q_start:prompt_len]
        q_pos = torch.arange(q_start, prompt_len, device=self.device, dtype=torch.long)

        # Stage 1: layers 0..first_attn-1 on prefix -> writes slot_idx; ground suffix_q through 0..first_attn!
        t1 = _begin_timing(rec_t, self.device)
        h_pre = b.embed(pre_ids)
        s1_pre_plan = b.make_mamba_stage_plan([c_len], [slot_idx], device=self.device, h_dtype=h_pre.dtype)
        for li in range(b.first_attn):
            h_pre = b.rec_layer_forward(
                li, h_pre, slot_idx=slot_idx, use_init_from_slot=None, write_final_to_slot=slot_idx, stage_plan=s1_pre_plan
            )
        hq = b.embed(q_ids)
        s1_q_plan = b.make_mamba_stage_plan(
            [int(q_ids.shape[0])], [b.scratch_slot], device=self.device, use_init_from_slot=slot_idx, h_dtype=hq.dtype
        )
        for li in range(b.first_attn):
            hq = b.rec_layer_forward(
                li,
                hq,
                slot_idx=b.scratch_slot,
                use_init_from_slot=slot_idx,
                write_final_to_slot=b.scratch_slot,
                stage_plan=s1_q_plan,
            )
        k_f, v_f = b.gather_kv_from_blocks(b.first_attn, attn_blks, c_len)
        _, q_f, _ = b.attn_layer_forward(
            b.first_attn, hq, q_pos, k_prefix=k_f, v_prefix=v_f, append_self_kv=True, return_q_full=True
        )
        assert q_f is not None
        _end_timing("stage1_ms", t1, self.device, rec_list=[rec], add_to_total_recovery=True)

        # Stage 0 (~0.3 ms! ZERO deep probe layers): Warm Layer-first_attn Exact-KV MaxPool + Drift Risk Monitor!
        t0 = _begin_timing(rec_t, self.device)
        q_f_probe = q_f[:, :, -cfg.probe_max_q :, :] if q_f.shape[2] > cfg.probe_max_q else q_f
        sal = score_exact_kv_blocks_pool(
            q_f_probe, k_f, b.n_rep, b.attn_scale, block_size=16, exclude_sink_blocks=1, pool="max"
        )
        sal_np = sal.detach().cpu().numpy()
        drift_sigs = compute_warm_l5_drift_risk(sal_np, w_head=32)
        eff_keep_r, drift_escalated = select_adaptive_keep_ratio(
            cfg.keep_ratio,
            drift_sigs,
            rotary_dim=b.rotary_dim,
            max_r=cfg.max_keep_ratio,
            depth_thresh=cfg.drift_depth_thresh,
            enabled=cfg.drift_monitor_enabled,
        )
        rec["eff_keep_ratio"] = eff_keep_r
        rec["drift_escalated"] = bool(drift_escalated)
        rec["body_topk_q75_depth"] = drift_sigs["body_topk_q75_depth"]
        if cfg.stratified_floor:
            sel_pos = allocate_block16_stratified_dilated(
                sal_np,
                c_len,
                keep_ratio=eff_keep_r,
                w_head=32,
                w_tail=cfg.w_tail,
                window_blks=cfg.strat_window_blks,
            )
        else:
            sel_pos = allocate_block16_topk_dilated(
                sal_np, c_len, keep_ratio=eff_keep_r, w_head=32, w_tail=cfg.w_tail
            )
        # Ensure final w_tail tokens at C-1 are present so conv_state[slot_idx] is exact!
        sel_set = set(sel_pos)
        for p_tail in range(max(0, c_len - cfg.w_tail), c_len):
            sel_set.add(p_tail)
        pp, wm, span_cu, _ = build_preroll_packed_schedule(
            sorted(sel_set), c_len, k_conv=b.k_conv, write_preroll=False
        )
        rec["packed_tokens"] = len(pp)
        _end_timing("int8_probe_ms", t0, self.device, rec_list=[rec], add_to_total_recovery=True)

        # Stage 2: Page-Table CoW-15% setup + Layer first_attn (read-only) + deep layers (15% CoW KV refresh!)
        t2 = _begin_timing(rec_t, self.device)
        ppt = torch.tensor(pp, dtype=torch.long, device=self.device)
        wmt = torch.tensor(wm, dtype=torch.float32, device=self.device)
        pay_mask = wmt > 0.5
        pay_pos = ppt[pay_mask]

        # Allocate private CoW blocks ONLY for logical prefix blocks touched by payload tokens (~15%!)
        hot_blks_list = sorted({int(p) // 16 for p, w in zip(pp, wm) if w > 0.5 and (int(p) // 16) < int(attn_blks.numel())})
        cow_bids_list: Optional[List[int]] = None
        if hot_blks_list and self.cow_arena.num_cow_blocks > 0:
            cow_key = req_id if req_id else f"_anon_{req_idx}_{slot_idx}"
            cow_bids_list = self.cow_arena.allocate(cow_key, len(hot_blks_list), n_prefix_blks=int(attn_blks.numel()))

        # Clone shared prefix block IDs BEFORE in-place CoW swap on attn_bt_ref (which aliases attn_blks!)
        orig_shared_blks = attn_blks.clone()
        eff_attn_blks = orig_shared_blks
        if cow_bids_list is not None and len(cow_bids_list) == len(hot_blks_list):
            hot_idx_t = torch.tensor(hot_blks_list, dtype=torch.long, device=self.device)
            cow_bids_t = torch.tensor(cow_bids_list, dtype=torch.long, device=self.device)
            shared_bids_t = orig_shared_blks[hot_idx_t].to(device=self.device, dtype=torch.long)
            # Vectorized GPU CoW copy: shared -> private CoW across ALL Attention layers (< 0.15 ms)
            for li_a in b.attn_layers:
                kv_k, kv_v = split_kv_cache_views(b.attn_modules[li_a], b.head_dim)
                kv_k[cow_bids_t] = kv_k[shared_bids_t]
                kv_v[cow_bids_t] = kv_v[shared_bids_t]
            # Atomic Page-Table Swap (current step input_block_tables + persistent per-req block_tables.gpu!)
            eff_attn_blks = orig_shared_blks.clone()
            eff_attn_blks[hot_idx_t] = cow_bids_t.to(dtype=eff_attn_blks.dtype)
            if attn_bt_ref is not None and batch_idx >= 0:
                attn_bt_ref[batch_idx, hot_idx_t] = cow_bids_t.to(dtype=attn_bt_ref.dtype)
            r_bt_mgr = getattr(self.runner, "block_tables", None)
            if r_bt_mgr is not None:
                r_bts = getattr(r_bt_mgr, "block_tables", None)
                if r_bts is not None and len(r_bts) > self.attn_gid:
                    st_bt = r_bts[self.attn_gid]
                    g_bt = getattr(st_bt, "gpu", st_bt)
                    g_bt[req_idx, hot_idx_t] = cow_bids_t.to(dtype=g_bt.dtype)
            rec["cow_blocks_used"] = len(cow_bids_list)
        else:
            cow_bids_list = None

        # 1-line diagnostic telemetry once per reset_zerostate_timing() (uses un-aliased orig_shared_blks!)
        if ZEROSTATE_TELEMETRY.get("exact_sparse_diag") is None and b.probe_layers:
            cq_diag, _ = self.centroid_store.gather(b.probe_layers[0], orig_shared_blks)
            n_nz = int((cq_diag.abs().sum(dim=(1, 2)) > 0).sum().item())
            sel_blks = sorted({int(p) // 16 for p in sel_pos})
            qs = (
                [round(float(x), 1) for x in np.percentile(sel_blks, [25, 50, 75])]
                if sel_blks
                else [0.0, 0.0, 0.0]
            )
            ZEROSTATE_TELEMETRY["exact_sparse_diag"] = {
                "probe_source": "warm_l5_exact_kv_maxpool",
                "selector": "stratified_256_dilated" if cfg.stratified_floor else "topk_dilated",
                "drift_monitor_enabled": bool(cfg.drift_monitor_enabled),
                "eff_keep_ratio": eff_keep_r,
                "body_topk_q75_depth": drift_sigs["body_topk_q75_depth"],
                "c_len": int(c_len),
                "n_prefix_blks": int(attn_blks.numel()),
                "n_nonzero_cent_blks": n_nz,
                "n_sel_tokens": len(sel_pos),
                "sel_blk_q25_q50_q75": qs,
                "cow_blocks_used": int(rec["cow_blocks_used"]),
            }

        hs = h_pre[ppt]
        s2_plan = b.make_mamba_stage_plan(
            [len(pp)], [slot_idx], device=self.device, span_cu_cpu=span_cu, h_dtype=hs.dtype
        )
        # Layer first_attn READ-ONLY against cached exact K_f, V_f
        hs, _, _ = b.attn_layer_forward(
            b.first_attn, hs, ppt, k_prefix=k_f, v_prefix=v_f, append_self_kv=False, sparse_q_pos=ppt
        )
        for li in range(b.first_attn + 1, b.n_layers):
            if li in b.rec_set:
                hs = b.rec_layer_forward(
                    li,
                    hs,
                    slot_idx=slot_idx,
                    wmask=wmt,
                    use_init_from_slot=None,
                    write_final_to_slot=slot_idx,
                    stage_plan=s2_plan,
                )
            elif cow_bids_list is not None:
                # CoW-15% manifold co-alignment: refresh ONLY selected payload (K_s, V_s) in private CoW blocks!
                layer = b.layers[li]
                sa = layer.self_attn
                xn = layer.input_layernorm(hs)
                q_s, k_s, v_s, gate_s = b._project_qkv_and_gate(sa, xn, ppt, q_only=False)
                assert k_s is not None and v_s is not None
                if pay_pos.numel() > 0:
                    # Zero-sync online residual key-manifold drift monitor at first deep attention layer (0 B extra VRAM!)
                    if cfg.record_drift_telemetry and b.deep_attn and li == b.deep_attn[0]:
                        kv_k_orig, _ = split_kv_cache_views(b.attn_modules[li], b.head_dim)
                        pay_blks_sh = orig_shared_blks[pay_pos // 16].to(device=self.device, dtype=torch.long)
                        pay_offs_sh = (pay_pos % 16).to(device=self.device, dtype=torch.long)
                        k_cached_pay = kv_k_orig[pay_blks_sh, pay_offs_sh]
                        cos_drift_t = (
                            1.0
                            - F.cosine_similarity(
                                k_s[pay_mask].float(), k_cached_pay.float(), dim=-1
                            ).mean()
                        ).detach()
                        _PENDING_DRIFT_SAMPLES.append((cos_drift_t, rec))
                    b.scatter_kv_to_blocks(li, eff_attn_blks, pay_pos, k_s[pay_mask], v_s[pay_mask])
                k_d, v_d = b.gather_kv_from_blocks(li, eff_attn_blks, c_len)
                q_sdpa = q_s.transpose(0, 1).unsqueeze(0)
                k_sdpa = k_d.transpose(0, 1).unsqueeze(0)
                v_sdpa = v_d.transpose(0, 1).unsqueeze(0)
                if b.n_rep > 1:
                    k_sdpa = k_sdpa.repeat_interleave(b.n_rep, dim=1)
                    v_sdpa = v_sdpa.repeat_interleave(b.n_rep, dim=1)
                am = torch.arange(c_len, device=self.device).unsqueeze(0) <= ppt.unsqueeze(1)
                am_f = torch.where(am, 0.0, -1e4).to(dtype=q_sdpa.dtype)
                ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=am_f, scale=b.attn_scale)
                ao_flat = ao[0].transpose(0, 1).reshape(len(pp), b.num_heads * b.head_dim)
                if gate_s is not None:
                    ao_flat = ao_flat * torch.sigmoid(gate_s)
                out = _linear_out(sa.o_proj, ao_flat)
                rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
                if getattr(layer, "layer_scale", False) and hasattr(layer, "attn_layer_scale"):
                    out = out * layer.attn_layer_scale.view(1, -1)
                hs = b.mlp_residual(layer, hs + out * rm)
            else:
                k_d, v_d = b.gather_kv_from_blocks(li, attn_blks, c_len)
                hs, _, _ = b.attn_layer_forward(
                    li, hs, ppt, k_prefix=k_d, v_prefix=v_d, append_self_kv=False, sparse_q_pos=ppt
                )
        _end_timing("stage2_sparse_ms", t2, self.device, rec_list=[rec], add_to_total_recovery=True)

        ZEROSTATE_TELEMETRY["recovery_calls_exact_sparse"] += 1
        return rec

    @torch.inference_mode()
    def _recover_reordered_rag(
        self,
        req_idx: int,
        plan: RagMatchPlan,
        prompt_len: int,
        attn_blks: torch.Tensor,
        slot_idx: int,
        w0_cold_only: bool = False,
        req_id: str = "",
    ) -> Dict[str, Any]:
        """Reordered multi-doc RAG (`reordered_rag_4k`):
        Scatters chunk deep KV into request `i`'s PRIVATE blocks `[local_hit//16 .. C_rag//16)`,
        leaving shared prefix blocks `[0..local_hit//16)` strictly READ-ONLY.
        If `w0_cold_only=True`: zeroes Layer `first_attn` private blocks & leaves `slot_idx` cold (`W=0` baseline).
        Else: Stage-1 (0..first_attn grounding private Layer-5 KV + Mamba 0..4 into `slot_idx`) ->
        Stage-0 (INT8 EE probe over chunk centroids) -> Stage-2 (15% Block-16 sparse replay updating
        PRIVATE deep KV in-place & writing recovered Mamba/GDN `first_attn+1..L-1` into `slot_idx`).
        """
        b = self.bridge
        cfg = self.cfg
        rec_t = cfg.record_timing
        c_rag = int(plan.c_rag)
        local_hit = int(plan.local_hit)
        sys_len = int(plan.sys_len)
        entries = [self.chunk_store.chunks[ck] for ck in plan.chunk_keys]
        rec: Dict[str, Any] = {
            "req_id": req_id,
            "path": "rag_w0_cold" if w0_cold_only else "rag_fused",
            "short_dense_recon_ms": 0.0,
            "stage1_ms": 0.0,
            "int8_probe_ms": 0.0,
            "stage2_sparse_ms": 0.0,
            "chunk_scatter_ms": 0.0,
            "total_recovery_ms": 0.0,
            "c_len": c_rag,
        }
        if rec_t:
            ZEROSTATE_TELEMETRY["timing_records"].append(rec)

        # Step A: Scatter chunk deep KV [15, 25, 35] into PRIVATE blocks (pos >= max(local_hit, sys_len))
        tc = _begin_timing(rec_t, self.device)
        for li in b.deep_attn:
            k_parts: List[torch.Tensor] = []
            v_parts: List[torch.Tensor] = []
            pos_parts: List[torch.Tensor] = []
            for ent, c_start in zip(entries, plan.chunk_starts):
                c_end = min(c_rag, c_start + ent.length)
                if c_end <= c_start:
                    continue
                take = c_end - c_start
                kc, vc = ent.kv_deep[li]
                kc = kc[:take].to(device=self.device)
                vc = vc[:take].to(device=self.device)
                if b.rotary_dim > 0:
                    delta = int(c_start) - int(ent.neutral_anchor_len)
                    if delta != 0:
                        cs_cache = getattr(b.rotary_emb, "cos_sin_cache", None)
                        kc = apply_rope_delta_neox(
                            kc, delta, b.rotary_dim, cos_sin_cache=cs_cache
                        )
                p_seg = torch.arange(c_start, c_end, device=self.device, dtype=torch.long)
                if local_hit > c_start:
                    keep_m = p_seg >= local_hit
                    p_seg, kc, vc = p_seg[keep_m], kc[keep_m], vc[keep_m]
                if p_seg.numel() > 0:
                    pos_parts.append(p_seg)
                    k_parts.append(kc)
                    v_parts.append(vc)
            if pos_parts:
                b.scatter_kv_to_blocks(
                    li,
                    attn_blks,
                    torch.cat(pos_parts, dim=0),
                    torch.cat(k_parts, dim=0),
                    torch.cat(v_parts, dim=0),
                )
            # Zero any uncached sys_prefix private positions [local_hit .. sys_len) so Stage 0 / w0_cold never read uninitialized VRAM!
            if local_hit < min(sys_len, c_rag):
                z_pos = torch.arange(local_hit, min(sys_len, c_rag), device=self.device, dtype=torch.long)
                z_kv = torch.zeros((z_pos.numel(), b.num_kv_heads, b.head_dim), dtype=torch.float16, device=self.device)
                b.scatter_kv_to_blocks(li, attn_blks, z_pos, z_kv, z_kv)
        _end_timing("chunk_scatter_ms", tc, self.device, rec_list=[rec], add_to_total_recovery=True)

        if w0_cold_only:
            # Zero Layer first_attn private blocks so uninitialized VRAM never produces NaNs in W=0 baseline
            priv_start_blk = local_hit // 16
            priv_blks = attn_blks[priv_start_blk : c_rag // 16].to(device=self.device, dtype=torch.long)
            if priv_blks.numel() > 0:
                kf_v, vf_v = split_kv_cache_views(b.attn_modules[b.first_attn], b.head_dim)
                kf_v[priv_blks].zero_()
                vf_v[priv_blks].zero_()
            ZEROSTATE_TELEMETRY["recovery_calls_rag_w0_cold"] += 1
            return rec

        full_ids = self._get_prompt_ids_tensor(req_idx, prompt_len)
        pre_ids = full_ids[:c_rag]
        pre_pos = torch.arange(c_rag, device=self.device, dtype=torch.long)
        l_suf = prompt_len - c_rag
        q_run = min(256, l_suf)
        q_start = c_rag if l_suf <= 256 else (prompt_len - q_run)
        q_ids = full_ids[q_start:prompt_len]
        q_pos = torch.arange(q_start, prompt_len, device=self.device, dtype=torch.long)

        # Stage 1: Full layers 0..first_attn on ALL C_rag tokens (NO ZeroTile!) with zero-sync MambaStagePlan
        t1 = _begin_timing(rec_t, self.device)
        h_s1 = b.embed(pre_ids)
        s1_pre_plan = b.make_mamba_stage_plan([c_rag], [slot_idx], device=self.device, h_dtype=h_s1.dtype)
        for li in range(b.first_attn):
            h_s1 = b.rec_layer_forward(
                li, h_s1, slot_idx=slot_idx, use_init_from_slot=None, write_final_to_slot=slot_idx, stage_plan=s1_pre_plan
            )
        h_s1, _, kv_f = b.attn_layer_forward(
            b.first_attn, h_s1, pre_pos, k_prefix=None, v_prefix=None, append_self_kv=True, return_kv=True
        )
        assert kv_f is not None
        kf_full, vf_full = kv_f
        # Write freshly grounded Layer first_attn KV ONLY into PRIVATE positions [local_hit .. C_rag)
        if local_hit < c_rag:
            priv_pos = torch.arange(local_hit, c_rag, device=self.device, dtype=torch.long)
            b.scatter_kv_to_blocks(b.first_attn, attn_blks, priv_pos, kf_full[local_hit:c_rag], vf_full[local_hit:c_rag])

        # Ground suffix_q through 0..first_attn using slot_idx -> dedicated non-zero scratch_slot + grounded Layer-5 KV
        hq = b.embed(q_ids)
        s1_q_plan = b.make_mamba_stage_plan(
            [int(q_ids.shape[0])], [b.scratch_slot], device=self.device, use_init_from_slot=slot_idx, h_dtype=hq.dtype
        )
        for li in range(b.first_attn):
            hq = b.rec_layer_forward(
                li,
                hq,
                slot_idx=b.scratch_slot,
                use_init_from_slot=slot_idx,
                write_final_to_slot=b.scratch_slot,
                stage_plan=s1_q_plan,
            )
        hq, _, _ = b.attn_layer_forward(
            b.first_attn, hq, q_pos, k_prefix=kf_full, v_prefix=vf_full, append_self_kv=True
        )
        _end_timing("stage1_ms", t1, self.device, rec_list=[rec], add_to_total_recovery=True)

        # Stage 0: INT8 EE probe using ZeroStateChunkStore chunk centroids (with R4-B3 RoPE centroid shift!)
        t0 = _begin_timing(rec_t, self.device)
        cent_cat: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        eff_lens: List[int] = []
        eff_starts: List[int] = []
        tile_offs: List[int] = [0]
        for ent, c_start in zip(entries, plan.chunk_starts):
            c_end = min(c_rag, c_start + ent.length)
            if c_end <= c_start:
                continue
            eff_len = c_end - c_start
            eff_lens.append(eff_len)
            eff_starts.append(c_start)
            n_t = (eff_len + 15) // 16
            tile_offs.append(tile_offs[-1] + n_t)
        for li in b.probe_layers:
            qs, ss = [], []
            cs_cache = getattr(b.rotary_emb, "cos_sin_cache", None) if b.rotary_emb is not None else None
            for ent, eff_len, c_start in zip(entries, eff_lens, eff_starts):
                n_t = (eff_len + 15) // 16
                cq, cs = ent.centroids[li]
                cq_d = cq[:n_t].to(self.device)
                cs_d = cs[:n_t].to(self.device)
                # R4-B3: By RoPE linearity R(delta)*mean(k) == mean(R(delta)*k), shift full-RoPE centroids!
                if b.cent_start_dim == 0 and b.rotary_dim > 0:
                    delta = int(c_start) - int(ent.neutral_anchor_len)
                    if delta != 0:
                        c_f = cq_d.float() * cs_d.float()
                        c_rot = apply_rope_delta_neox(c_f, delta, b.rotary_dim, cos_sin_cache=cs_cache)
                        sc_r = c_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                        cq_d = (c_rot / sc_r).round().clamp(-127, 127).to(torch.int8)
                        cs_d = sc_r.to(torch.float16)
                qs.append(cq_d)
                ss.append(cs_d)
            cent_cat[li] = (torch.cat(qs, dim=0), torch.cat(ss, dim=0))

        per_chunk_sels = self._probe_stage0_and_select(
            hq,
            q_pos,
            attn_blks,
            c_rag,
            cent_override=cent_cat,
            chunk_lens_override=eff_lens,
            chunk_tile_offs=tile_offs,
        )
        global_sel: Set[int] = set()
        for c_start, local_sel in zip(eff_starts, per_chunk_sels):
            for p_loc in local_sel:
                gp = c_start + int(p_loc)
                if 0 <= gp < c_rag:
                    global_sel.add(gp)
        # Ensure any uncached sys_prefix tokens [local_hit .. sys_len) get exact deep KV & Mamba!
        for p_sys in range(local_hit, min(sys_len, c_rag)):
            global_sel.add(p_sys)
        # Ensure final w_tail tokens at C_rag - 1 are selected for exact conv_state handoff!
        for p_tail in range(max(0, c_rag - cfg.w_tail), c_rag):
            global_sel.add(p_tail)

        pp, wm, span_cu, _ = build_preroll_packed_schedule(
            sorted(global_sel), c_rag, k_conv=b.k_conv, write_preroll=False
        )
        rec["packed_tokens"] = len(pp)
        _end_timing("int8_probe_ms", t0, self.device, rec_list=[rec], add_to_total_recovery=True)

        # Stage 2: 15% Block-16 sparse replay (layers first_attn+1 .. L-1) with zero-sync MambaStagePlan
        # Scatters refreshed payload KV into PRIVATE blocks (pos >= local_hit) & writes Mamba/GDN -> slot_idx!
        t2 = _begin_timing(rec_t, self.device)
        ppt = torch.tensor(pp, dtype=torch.long, device=self.device)
        wmt = torch.tensor(wm, dtype=torch.float32, device=self.device)
        pay_mask = (wmt > 0.5) & (ppt >= local_hit)
        pay_pos = ppt[pay_mask]
        hs = h_s1[ppt]
        s2_plan = b.make_mamba_stage_plan(
            [len(pp)], [slot_idx], device=self.device, span_cu_cpu=span_cu, h_dtype=hs.dtype
        )
        for li in range(b.first_attn + 1, b.n_layers):
            if li in b.rec_set:
                hs = b.rec_layer_forward(
                    li,
                    hs,
                    slot_idx=slot_idx,
                    wmask=wmt,
                    use_init_from_slot=None,
                    write_final_to_slot=slot_idx,
                    stage_plan=s2_plan,
                )
            else:
                # Project fresh Q, K, V for sparse tokens, overwrite PRIVATE payload slots in-place,
                # then attend sparsely over the updated [0..C_rag) private+shared KV!
                layer = b.layers[li]
                sa = layer.self_attn
                xn = layer.input_layernorm(hs)
                q_s, k_s, v_s, gate_s = b._project_qkv_and_gate(sa, xn, ppt, q_only=False)
                assert k_s is not None and v_s is not None
                if pay_pos.numel() > 0:
                    b.scatter_kv_to_blocks(li, attn_blks, pay_pos, k_s[pay_mask], v_s[pay_mask])
                k_all, v_all = b.gather_kv_from_blocks(li, attn_blks, c_rag)
                q_sdpa = q_s.transpose(0, 1).unsqueeze(0)
                k_sdpa = k_all.transpose(0, 1).unsqueeze(0)
                v_sdpa = v_all.transpose(0, 1).unsqueeze(0)
                if b.n_rep > 1:
                    k_sdpa = k_sdpa.repeat_interleave(b.n_rep, dim=1)
                    v_sdpa = v_sdpa.repeat_interleave(b.n_rep, dim=1)
                am = torch.arange(c_rag, device=self.device).unsqueeze(0) <= ppt.unsqueeze(1)
                am_f = torch.where(am, 0.0, -1e4).to(dtype=q_sdpa.dtype)
                ao = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=am_f, scale=b.attn_scale)
                ao_flat = ao[0].transpose(0, 1).reshape(len(pp), b.num_heads * b.head_dim)
                if gate_s is not None:
                    ao_flat = ao_flat * torch.sigmoid(gate_s)
                out = _linear_out(sa.o_proj, ao_flat)
                rm = float(getattr(layer, "residual_multiplier", 1.0) or 1.0)
                if getattr(layer, "layer_scale", False) and hasattr(layer, "attn_layer_scale"):
                    out = out * layer.attn_layer_scale.view(1, -1)
                hs = b.mlp_residual(layer, hs + out * rm)
        _end_timing("stage2_sparse_ms", t2, self.device, rec_list=[rec], add_to_total_recovery=True)

        ZEROSTATE_TELEMETRY["recovery_calls_rag_fused"] += 1
        return rec

    @torch.inference_mode()
    def recover_batch(
        self,
        input_batch: Any,
        block_tables: Tuple[torch.Tensor, ...],
    ) -> None:
        """Called inside `MambaHybridModelState.preprocess_state` before `prepare_attn` & `self.model()`.
        O(1) zero-sync fast-exit on pure decode steps (`not _COLD_SLOTS`) and cold misses (`all C == 0`)!
        Batches concurrent `short_dense_exact` prefix hits into ONE varlen pass sharing 1 weight read!
        """
        if not _COLD_SLOTS:
            return
        num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
        if num_reqs == 0 or not block_tables or len(block_tables) <= max(self.attn_gid, self.mamba_gid):
            return
        comp_np = input_batch.num_computed_tokens_np
        has_any_computed = False
        for bi in range(num_reqs):
            if int(comp_np[bi]) > 0:
                has_any_computed = True
                break
        if not has_any_computed:
            return

        # Refresh dynamic config from env (allows per-workload mode switching in benchmarks)
        self.cfg = ZeroStateFusedConfig.from_env()
        m_slots = block_tables[self.mamba_gid][:num_reqs, 0].detach().cpu().tolist()
        attn_bt = block_tables[self.attn_gid]
        req_ids = input_batch.req_ids
        idx_map = input_batch.idx_mapping_np
        prefill_np = input_batch.prefill_len_np

        short_dense_items: List[Tuple[str, int, int, torch.Tensor, int]] = []
        for bi in range(num_reqs):
            slot_i = int(m_slots[bi])
            c_len = int(comp_np[bi])
            if slot_i <= 0 or c_len <= 0 or slot_i not in _COLD_SLOTS:
                continue

            req_id = str(req_ids[bi])
            req_idx = int(idx_map[bi])
            prompt_len = int(prefill_np[bi])
            n_prefix_blks = c_len // 16
            req_attn_blks = attn_bt[bi, :n_prefix_blks]

            rag_plan = _ACTIVE_RAG_PLANS.get(req_id)
            if rag_plan is not None:
                is_w0 = self.cfg.recovery_mode == "w0_cold"
                self._recover_reordered_rag(
                    req_idx, rag_plan, prompt_len, req_attn_blks, slot_i, w0_cold_only=is_w0, req_id=req_id
                )
                if not is_w0:
                    _COLD_SLOTS.discard(slot_i)  # Hand off recovered slot -> has_initial_states_p[i]=True!
            else:
                if self.cfg.recovery_mode == "w0_cold":
                    continue  # Leave slot_i in _COLD_SLOTS -> cold guard forces has_initial_states_p[i]=False!
                if c_len <= self.cfg.short_full_threshold_tokens:
                    short_dense_items.append((req_id, req_idx, c_len, req_attn_blks, slot_i))
                else:
                    self._recover_long_exact_sparse(
                        req_idx,
                        c_len,
                        prompt_len,
                        req_attn_blks,
                        slot_i,
                        req_id=req_id,
                        batch_idx=bi,
                        attn_bt_ref=attn_bt,
                    )
                    _COLD_SLOTS.discard(slot_i)

        if len(short_dense_items) == 1:
            req_id, req_idx, c_len, req_attn_blks, slot_i = short_dense_items[0]
            self._recover_short_dense_exact(req_idx, c_len, req_attn_blks, slot_i, req_id=req_id)
            _COLD_SLOTS.discard(slot_i)
        elif len(short_dense_items) >= 2:
            if len({it[4] for it in short_dense_items}) == len(short_dense_items):
                self._recover_short_dense_exact_batch(short_dense_items)
                for _, _, _, _, slot_i in short_dense_items:
                    _COLD_SLOTS.discard(slot_i)
            else:
                for req_id, req_idx, c_len, req_attn_blks, slot_i in short_dense_items:
                    self._recover_short_dense_exact(req_idx, c_len, req_attn_blks, slot_i, req_id=req_id)
                    _COLD_SLOTS.discard(slot_i)

    @torch.inference_mode()
    def post_forward_update_centroids(
        self,
        input_batch: Any,
        block_tables: Tuple[torch.Tensor, ...],
    ) -> None:
        """Called right after `self.model(**model_inputs)` on non-dummy batches.
        100% async GPU-only INT8 centroid update (0 GPU->CPU syncs, non-blocking CUDA Event timing).
        """
        if not is_zerostate_enabled() or os.environ.get("VLLM_ZERO_STATE_RECOVERY_MODE", "fused").strip().lower() == "w0_cold":
            return
        num_reqs = int(getattr(input_batch, "num_reqs", 0) or 0)
        if num_reqs == 0 or not block_tables or len(block_tables) <= self.attn_gid:
            return
        attn_bt = block_tables[self.attn_gid]
        comp_np = input_batch.num_computed_tokens_np
        sched_np = input_batch.num_scheduled_tokens
        req_ids = input_batch.req_ids

        bid_chunks: List[torch.Tensor] = []
        for bi in range(num_reqs):
            rid_s = str(req_ids[bi])
            if rid_s in _PRIVATE_RAG_REQS:
                continue  # Private mutated RAG blocks never pollute shared centroid store
            c0 = int(comp_np[bi])
            n_new = int(sched_np[bi])
            b_start = c0 // 16
            # Never touch CoW prefix blocks (belt-and-suspenders alongside update_blocks' torch.where guard!)
            cow_pre = self.cow_arena.active_prefix_blks.get(rid_s, 0)
            if cow_pre > b_start:
                b_start = cow_pre
            b_end = min((c0 + n_new) // 16, int(attn_bt.shape[1]))
            if b_end > b_start:
                bid_chunks.append(attn_bt[bi, b_start:b_end])
        if not bid_chunks:
            return
        t0 = _begin_timing(self.cfg.record_timing, self.device)
        all_bids = bid_chunks[0] if len(bid_chunks) == 1 else torch.cat(bid_chunks, dim=0)
        self.centroid_store.update_blocks(self.bridge.attn_modules, all_bids)
        _end_timing("centroid_update_ms", t0, self.device, rec_list=None, add_to_total_recovery=False)


# ============================================================================
# 6. LIVE SINGLE-BINARY CHUNK COMPILER & UPFRONT PARITY VERIFIER (F1)
# ============================================================================


@torch.inference_mode()
def register_rag_chunks_from_live_runner(
    runner: Any,
    chunk_token_id_lists: Sequence[Sequence[int]],
    neutral_token_id: int,
    clear_existing: bool = True,
) -> Dict[str, Any]:
    """Compile content-hashed RAG chunks ONCE using `runner.model`'s OWN live weights
    (neutral anchor `L_A = 1`, storing ONLY deep Attention KV `li > first_attn` +
    INT8 `tile=16` centroids, `0 B` Mamba/GDN state, `0 B` Layer-first_attn KV, `0 B` h_ref!).
    """
    global _GLOBAL_RECOVERY_ENGINE
    t0 = time.perf_counter()
    store = get_global_chunk_store()
    if clear_existing:
        store.clear()

    bridge = (
        _GLOBAL_RECOVERY_ENGINE.bridge
        if _GLOBAL_RECOVERY_ENGINE is not None
        else HybridModelBridge(runner.model, runner.vllm_config, runner.device)
    )
    dev = runner.device

    # Step 1: Run 1-token neutral anchor into dedicated non-zero scratch_slot to obtain neutral (conv, ssm, KV)
    sc_slot = bridge.scratch_slot
    neut_ids = torch.tensor([int(neutral_token_id)], dtype=torch.long, device=dev)
    neut_pos = torch.tensor([0], dtype=torch.long, device=dev)
    hn = bridge.embed(neut_ids)
    plan_neut = bridge.make_mamba_stage_plan([1], [sc_slot], device=dev, h_dtype=hn.dtype)
    neut_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    neut_conv: Dict[int, torch.Tensor] = {}
    neut_ssm: Dict[int, torch.Tensor] = {}
    for li in range(bridge.n_layers):
        if li in bridge.rec_set:
            hn = bridge.rec_layer_forward(
                li, hn, slot_idx=sc_slot, use_init_from_slot=None, write_final_to_slot=sc_slot, stage_plan=plan_neut
            )
            rm = bridge.rec_modules[li]
            neut_conv[li] = _get_conv_state_view(rm, bridge._is_conv_dim_first)[sc_slot].detach().clone()
            neut_ssm[li] = rm.kv_cache[1][sc_slot].detach().clone()
        else:
            hn, _, kv_n = bridge.attn_layer_forward(
                li, hn, neut_pos, k_prefix=None, v_prefix=None, append_self_kv=True, return_kv=True
            )
            assert kv_n is not None
            neut_kv[li] = (kv_n[0].detach().clone(), kv_n[1].detach().clone())

    # Step 2: Compile each unique chunk conditioned on the 1-token neutral anchor (strip anchor KV!)
    total_kv_bytes = 0
    total_cent_bytes = 0
    chunk_plans: Dict[int, MambaStagePlan] = {}
    for toks in chunk_token_id_lists:
        tok_tuple = tuple(int(t) for t in toks)
        ck = _hash_tokens(tok_tuple)
        if ck in store.chunks:
            continue
        L_c = len(tok_tuple)
        c_ids = torch.tensor(tok_tuple, dtype=torch.long, device=dev)
        c_pos = torch.arange(1, 1 + L_c, dtype=torch.long, device=dev)
        h = bridge.embed(c_ids)
        if L_c not in chunk_plans:
            chunk_plans[L_c] = bridge.make_mamba_stage_plan(
                [L_c], [sc_slot], device=dev, use_init_from_slot=sc_slot, h_dtype=h.dtype
            )
        plan_c = chunk_plans[L_c]
        kv_deep: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cents: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in range(bridge.n_layers):
            if li in bridge.rec_set:
                rm = bridge.rec_modules[li]
                _get_conv_state_view(rm, bridge._is_conv_dim_first)[sc_slot].copy_(neut_conv[li])
                rm.kv_cache[1][sc_slot].copy_(neut_ssm[li])
                h = bridge.rec_layer_forward(
                    li, h, slot_idx=sc_slot, use_init_from_slot=sc_slot, write_final_to_slot=sc_slot, stage_plan=plan_c
                )
            else:
                kn, vn = neut_kv[li]
                h, _, kv_c = bridge.attn_layer_forward(
                    li, h, c_pos, k_prefix=kn, v_prefix=vn, append_self_kv=True, return_kv=True
                )
                if li > bridge.first_attn:
                    assert kv_c is not None
                    kd = kv_c[0].detach().contiguous().clone()  # [L_c, H_kv, hd]
                    vd = kv_c[1].detach().contiguous().clone()
                    kv_deep[li] = (kd, vd)
                    total_kv_bytes += kd.numel() * kd.element_size() + vd.numel() * vd.element_size()
                    if li in bridge.probe_layers:
                        nt = (L_c + 15) // 16
                        k_sub = kd[..., bridge.cent_start_dim :] if bridge.cent_start_dim > 0 else kd
                        means = torch.stack(
                            [k_sub[ti * 16 : min(L_c, (ti + 1) * 16)].float().mean(0) for ti in range(nt)],
                            dim=0,
                        )
                        sc = means.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                        q = (means / sc).round().clamp(-127, 127).to(torch.int8)
                        s = sc.to(torch.float16)
                        cents[li] = (q, s)
                        total_cent_bytes += q.numel() * q.element_size() + s.numel() * s.element_size()
        store.register_entry(
            CompiledChunkEntry(
                chunk_key=ck,
                token_ids=tok_tuple,
                length=L_c,
                kv_deep=kv_deep,
                centroids=cents,
                neutral_anchor_len=1,
            )
        )

    compile_ms = _sync_ms(t0, True, dev)
    ZEROSTATE_TELEMETRY["chunk_compile_ms"] = round(compile_ms, 2)
    return {
        "chunks_registered": len(store.chunks),
        "chunk_compile_ms": round(compile_ms, 2),
        "deep_kv_mib": round(total_kv_bytes / (1024**2), 3),
        "centroids_mib": round(total_cent_bytes / (1024**2), 4),
        "rec_state_bytes": 0,
        "first_attn_kv_bytes": 0,
        "href_aux_bytes": 0,
    }


@torch.inference_mode()
def verify_single_binary_layer_parity(
    llm: Any,
    prompt_text: str,
    prefix_blocks_for_short_check: int = 8,
) -> Dict[str, Any]:
    """Upfront F1 live parity verifier:
      1. Compares `HybridModelBridge` full pass vs native `runner.model` logits via `llm.generate`
         (and direct `model.compute_logits(bridge_h)`) on a real prompt (`KL < 1e-3`, `top1_match`).
      2. Verifies `short_dense_exact` state recovery (`C <= C*`) matches full pass (`KL < 1e-3`).
    """
    ec = getattr(llm.llm_engine, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    # Locate runner inside in-process vLLM V1 engine
    runner = None
    for path in (
        ("model_executor", "driver_worker", "worker", "model_runner"),
        ("model_executor", "driver_worker", "model_runner"),
    ):
        cur = inner
        for attr in path:
            cur = getattr(cur, attr, None)
        if cur is not None:
            runner = cur
            break
    if runner is None and _GLOBAL_RECOVERY_ENGINE is not None:
        runner = _GLOBAL_RECOVERY_ENGINE.runner
    assert runner is not None, "Could not locate live GPUModelRunner for F1 parity check!"

    tok = llm.get_tokenizer()
    toks = tok.encode(prompt_text, add_special_tokens=False)[:128]
    L = len(toks)
    assert L >= 32, f"Parity prompt too short: {L}"
    dev = runner.device
    bridge = (
        _GLOBAL_RECOVERY_ENGINE.bridge
        if _GLOBAL_RECOVERY_ENGINE is not None
        else HybridModelBridge(runner.model, runner.vllm_config, dev)
    )

    ids = torch.tensor(toks, dtype=torch.long, device=dev)
    pos = torch.arange(L, dtype=torch.long, device=dev)

    # Pass A: Full bridge pass writing dedicated non-zero scratch_slot (uses MambaStagePlan!)
    sc_slot = bridge.scratch_slot
    h_full = bridge.embed(ids)
    plan_full = bridge.make_mamba_stage_plan([L], [sc_slot], device=dev, h_dtype=h_full.dtype)
    kv_full: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for li in range(bridge.n_layers):
        if li in bridge.rec_set:
            h_full = bridge.rec_layer_forward(
                li, h_full, slot_idx=sc_slot, use_init_from_slot=None, write_final_to_slot=sc_slot, stage_plan=plan_full
            )
        else:
            h_full, _, kv_l = bridge.attn_layer_forward(
                li, h_full, pos, k_prefix=None, v_prefix=None, append_self_kv=True, return_kv=True
            )
            assert kv_l is not None
            kv_full[li] = kv_l
    h_full_norm = bridge.inner.norm(h_full[-1:])
    lg_full = runner.model.compute_logits(h_full_norm).float()

    # Pass B: Split at C = prefix_blocks_for_short_check * 16 (<= C*), recover prefix -> continue suffix!
    c_split = min((L // 16 - 1) * 16, max(16, int(prefix_blocks_for_short_check) * 16))
    h_p = bridge.embed(ids[:c_split])
    pos_p = torch.arange(c_split, dtype=torch.long, device=dev)
    plan_p = bridge.make_mamba_stage_plan([c_split], [sc_slot], device=dev, h_dtype=h_p.dtype)
    for li in range(bridge.n_layers):
        if li in bridge.rec_set:
            h_p = bridge.rec_layer_forward(
                li, h_p, slot_idx=sc_slot, use_init_from_slot=None, write_final_to_slot=sc_slot, stage_plan=plan_p
            )
        else:
            k_p, v_p = kv_full[li][0][:c_split], kv_full[li][1][:c_split]
            h_p, _, _ = bridge.attn_layer_forward(
                li, h_p, pos_p, k_prefix=k_p, v_prefix=v_p, append_self_kv=False
            )
    # Suffix continuing from recovered scratch_slot
    h_s = bridge.embed(ids[c_split:])
    pos_s = torch.arange(c_split, L, dtype=torch.long, device=dev)
    plan_s = bridge.make_mamba_stage_plan(
        [L - c_split], [sc_slot], device=dev, use_init_from_slot=sc_slot, h_dtype=h_s.dtype
    )
    for li in range(bridge.n_layers):
        if li in bridge.rec_set:
            h_s = bridge.rec_layer_forward(
                li, h_s, slot_idx=sc_slot, use_init_from_slot=sc_slot, write_final_to_slot=sc_slot, stage_plan=plan_s
            )
        else:
            k_p, v_p = kv_full[li][0][:c_split], kv_full[li][1][:c_split]
            h_s, _, _ = bridge.attn_layer_forward(
                li, h_s, pos_s, k_prefix=k_p, v_prefix=v_p, append_self_kv=True
            )
    h_s_norm = bridge.inner.norm(h_s[-1:])
    lg_split = runner.model.compute_logits(h_s_norm).float()

    lp = F.log_softmax(lg_full, dim=-1)
    lq = F.log_softmax(lg_split, dim=-1)
    kl_split = max(0.0, float((lp.exp() * (lp - lq)).sum(-1).mean().item()))
    top1_full = int(lg_full.argmax(-1).item())
    top1_split = int(lg_split.argmax(-1).item())

    # Pass C: Live vllm `llm.generate` greedy next-token match against bridge full pass!
    from vllm import SamplingParams

    out_vllm = llm.generate(
        [{"prompt_token_ids": toks}],
        SamplingParams(temperature=0.0, max_tokens=1),
        use_tqdm=False,
    )
    top1_vllm = int(out_vllm[0].outputs[0].token_ids[0])
    return {
        "prompt_len": L,
        "c_split": c_split,
        "kl_split_vs_full": round(kl_split, 8),
        "top1_bridge_full": top1_full,
        "top1_bridge_split": top1_split,
        "top1_live_vllm": top1_vllm,
        "split_matches_full": (top1_full == top1_split and kl_split < 1e-3),
        "bridge_matches_live_vllm": (top1_full == top1_vllm),
        "pass": (top1_full == top1_split and top1_full == top1_vllm and kl_split < 1e-3),
    }


# ============================================================================
# 7. UPSTREAM vLLM 0.35.0 STATELESS BLOCK16 + FUSION HOOKS (HOOKS 1–8)
# ============================================================================


def _rep(obj: Any, **kw: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        u = {k: v for k, v in kw.items() if k in {f.name for f in dataclasses.fields(obj)}}
        return dataclasses.replace(obj, **u) if u else copy.copy(obj)
    c = copy.copy(obj)
    for k, v in kw.items():
        if hasattr(c, k):
            setattr(c, k, v)
    return c


def _force_cc_b16(cc: Any, num_blks: Optional[int] = None) -> None:
    if cc is None:
        return
    pairs = [
        ("block_size", 16),
        ("mamba_block_size", 16),
        ("effective_attention_block_size", 16),
        ("hash_block_size", 16),
        ("cache_hit_alignment_tokens", 16),
        ("mamba_page_size_padded", None),
    ]
    if num_blks is not None:
        pairs.append(("num_gpu_blocks", int(num_blks)))
    for k, v in pairs:
        if hasattr(cc, k):
            try:
                setattr(cc, k, v)
            except Exception:
                pass


def _spec_of(v: Any) -> Any:
    sps = getattr(v, "kv_cache_specs", None)
    if isinstance(sps, dict) and sps:
        return next(iter(sps.values()))
    return getattr(v, "spec", getattr(v, "kv_cache_spec", v))


def _is_mamba_obj(v: Any) -> bool:
    n = type(_spec_of(v)).__name__.lower()
    return ("mamba" in n) or ("linear" in n)


def _attn_only_groups(grps: Sequence[Any]) -> List[Any]:
    return [g for g in grps if not _is_mamba_obj(g)] or list(grps)


def build_zerostate_kv_cache_config(
    vcfg: Any,
    attn_cfg: Any,
    mamba_grps: List[Any],
    mamba_lc: Dict[str, Any],
    avail_b: int,
    m_cfg_fn: Any = None,
) -> Any:
    """Builds exact block_size=16 KVCacheConfig deducting EphemeralMambaScratchpad,
    EphemeralCoWBlockArena (CoW-15% private Attention blocks at [num_blks .. num_blks + cow_blocks)),
    AND flat GPU ZeroStateCentroidStore (<1.0% KV) upfront so physical VRAM stays exact.
    """
    m_specs = {ln: _spec_of(v) for ln, v in mamba_lc.items()}
    m0, m_layers = next(iter(m_specs.values())), list(m_specs.keys())
    _MAMBA_LAYERS.update(m_layers)
    # R4-B1: +3 slots -> slot 0 = vLLM NULL_BLOCK_ID (untouched), 1..sl-2 = request slots, sl-1 = dedicated scratch slot!
    max_seqs = int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16)
    slots = max_seqs + 3
    ZEROSTATE_TELEMETRY["zs_slots"] = slots

    m_page_b = _align_up(
        int(m0.page_size_bytes), max(1, int(getattr(m0, "block_stride_alignment", 1) or 1))
    )
    raw_m_b = slots * len(m_layers) * m_page_b
    min_scratch = _align_up(raw_m_b, 4096)
    m_ts: List[Any] = []
    if m_cfg_fn is not None:
        try:
            p_names = list(inspect.signature(m_cfg_fn).parameters)
            arg3 = min_scratch if (len(p_names) >= 3 and "mem" in p_names[2].lower()) else slots
            mc = m_cfg_fn(vcfg, mamba_grps, arg3)
            cand = list(getattr(mc, "kv_cache_tensors", None) or [])
            if (
                cand
                and int(getattr(mc, "num_blocks", slots)) >= slots
                and max(int(mt.size) for mt in cand) >= raw_m_b
            ):
                m_ts = cand
        except Exception as _em:
            _rec_err("mamba_cfg_from_groups", _em, m_cfg_fn)

    scratch_b = _align_up(max(int(mt.size) for mt in m_ts), 4096) if m_ts else min_scratch
    t0 = attn_cfg.kv_cache_tensors[0]
    a_layers = list(getattr(t0, "layers", None) or getattr(t0, "shared_by", []))
    a_spec = _spec_of(attn_cfg.kv_cache_groups[0])
    layer_outer = int(getattr(t0, "layer_stride", 1)) >= int(getattr(t0, "block_stride", 0))
    a_page_b = int(
        (getattr(t0, "block_stride", 0) if layer_outer else getattr(t0, "layer_stride", 0))
        or a_spec.page_size_bytes
    )

    # Budget flat GPU ZeroStateCentroidStore (<1.0% KV) upfront alongside scratchpad!
    n_kvh = int(getattr(a_spec, "num_kv_heads", 8) or 8)
    hd = int(getattr(a_spec, "head_size", 128) or 128)
    n_probe = min(2, max(1, len(a_layers) - 1))
    rot_nope = 64 if hd == 256 else 0
    cent_per_blk = estimate_centroid_bytes_per_block(n_kvh, hd, n_probe, rot_nope)

    num_blks = int(attn_cfg.num_blocks)
    # OS-style Page-Table CoW Arena: max_seqs * 56 blocks (accommodates adaptive r up to 0.30 across 16 seqs
    # with zero fallbacks, <1% VRAM impact), guarded so tiny mock configs in unit tests never fail!
    cow_blocks = min(max_seqs * 56, max(0, (num_blks - 64) // 4))
    a_blk_b = max(1, len(a_layers) * a_page_b)
    while num_blks > 1 and (
        _align_up((num_blks + cow_blocks) * a_blk_b, 4096)
        + scratch_b
        + _align_up(num_blks * cent_per_blk, 4096)
    ) > int(avail_b):
        num_blks -= 1
    while cow_blocks > 0 and (
        _align_up((num_blks + cow_blocks) * a_blk_b, 4096)
        + scratch_b
        + _align_up(num_blks * cent_per_blk, 4096)
    ) > int(avail_b):
        cow_blocks -= 1

    phys_attn_blks = num_blks + cow_blocks
    attn_span = _align_up(phys_attn_blks * a_blk_b, 4096)
    cent_reserve_b = _align_up(num_blks * cent_per_blk, 4096)
    tot_b = attn_span + scratch_b
    assert scratch_b >= raw_m_b and tot_b + cent_reserve_b <= int(avail_b), (
        f"ZeroState KV+CoW+Scratch+Cent overflow: {tot_b}+{cent_reserve_b} > {avail_b}"
    )

    t_attn = _rep(
        t0,
        size=tot_b,
        layers=a_layers,
        offset=0,
        layer_stride=(phys_attn_blks * a_page_b if layer_outer else a_page_b),
        block_stride=(a_page_b if layer_outer else a_blk_b),
    )
    m_tensors = (
        [_rep(mt, size=tot_b, offset=int(getattr(mt, "offset", 0)) + attn_span) for mt in m_ts]
        if m_ts
        else [
            _rep(
                t0,
                size=tot_b,
                layers=m_layers,
                offset=attn_span,
                layer_stride=(slots * m_page_b if layer_outer else m_page_b),
                block_stride=(m_page_b if layer_outer else len(m_layers) * m_page_b),
            )
        ]
    )
    new_cfg = _rep(
        attn_cfg,
        num_blocks=num_blks,
        kv_cache_tensors=[t_attn] + m_tensors,
        kv_cache_groups=list(attn_cfg.kv_cache_groups) + list(mamba_grps),
        hash_block_size=16,
        cache_hit_alignment_tokens=16,
    )
    _force_cc_b16(getattr(vcfg, "cache_config", None), num_blks=num_blks)
    ZEROSTATE_TELEMETRY.update(
        {
            "zs_config_built": True,
            "zs_num_blocks": num_blks,
            "zs_cow_blocks": cow_blocks,
            "zs_phys_attn_blocks": phys_attn_blks,
            "cow_allocs": 0,
            "cow_frees": 0,
            "cow_fallbacks": 0,
            "cow_active_reqs": 0,
            "cow_leak_check": True,
            "zs_slots": slots,
            "zs_native_mamba_tensor": bool(m_ts),
            "zs_attn_page_bytes": a_page_b,
            "zs_mamba_page_bytes": m_page_b,
            "zs_attn_kv_mib": round(attn_span / (1024**2), 2),
            "zs_scratchpad_mib": round(scratch_b / (1024**2), 2),
            "zs_centroid_budget_mib": round(cent_reserve_b / (1024**2), 2),
            "zs_total_kv_plus_scratch_mib": round(tot_b / (1024**2), 2),
            "zs_kv_cache_size_tokens": num_blks * 16,
            "zs_t_attn_offset": 0,
            "zs_t_mamba_offset": attn_span,
            "zs_layer_outer": layer_outer,
        }
    )
    return new_cfg


def _patch_mamba_manager_cls(mm_cls: type, blk_cls: type) -> None:
    _oinit = mm_cls.__init__
    _oanb = mm_cls.allocate_new_blocks
    _ofr = getattr(mm_cls, "free", None)

    def _init(self, *a, **kw):
        if is_zerostate_enabled():
            kw["enable_caching"] = False
        _oinit(self, *a, **kw)
        self._zs_ephemeral = bool(is_zerostate_enabled())
        if self._zs_ephemeral:
            sl = int(ZEROSTATE_TELEMETRY.get("zs_slots", 19) or 19)
            self._zs_slots = sl
            # Slot 0 = null_block, slots 1..sl-2 = active request slots, slot sl-1 = dedicated non-zero scratch slot!
            self._zs_free = deque(range(1, max(2, sl - 1)))
            self._zs_req_slot: Dict[str, int] = {}
            self._zs_blks = {s: blk_cls(block_id=s) for s in range(sl)}

    def _anb(self, request_id, num_tokens, *a, **kw):
        if not getattr(self, "_zs_ephemeral", False):
            return _oanb(self, request_id, num_tokens, *a, **kw)
        if request_id in self._zs_req_slot:
            return []
        if not self._zs_free:
            raise RuntimeError(f"EphemeralMambaScratchpad exhausted ({self._zs_slots - 1})")
        s = self._zs_free.popleft()
        self._zs_req_slot[request_id] = s
        _COLD_SLOTS.add(s)
        self.req_to_blocks[request_id] = [self._zs_blks[s]]
        return [self._zs_blks[s]]

    def _fr(self, request_id, *a, **kw):
        if not getattr(self, "_zs_ephemeral", False):
            return _ofr(self, request_id, *a, **kw)
        self.req_to_blocks.pop(request_id, None)
        s = self._zs_req_slot.pop(request_id, None)
        if s is not None:
            _COLD_SLOTS.discard(s)
            self._zs_free.append(s)

    mm_cls.__init__ = _init
    mm_cls.allocate_new_blocks = _anb
    if _ofr is not None:
        mm_cls.free = _fr

    # Include allocate_external_computed_blocks & add_local_computed_blocks so RAG external tokens touch 0 Mamba blocks!
    for fn_n, rv in (
        ("get_num_blocks_to_allocate", 0),
        ("save_new_computed_blocks", None),
        ("cache_blocks", None),
        ("cache_blocks_on_free", None),
        ("remove_skipped_blocks", None),
        ("get_num_common_prefix_blocks", 0),
        ("allocate_external_computed_blocks", None),
        ("add_local_computed_blocks", None),
    ):
        if hasattr(mm_cls, fn_n):
            _o = getattr(mm_cls, fn_n)
            setattr(
                mm_cls,
                fn_n,
                (lambda self, *a, _orig=_o, _rv=rv, **kw: _rv if getattr(self, "_zs_ephemeral", False) else _orig(self, *a, **kw)),
            )


def _patch_scheduler_cls(sch_cls: type) -> None:
    _oi = sch_cls.__init__

    def _init(self, *a, **kw):
        _oi(self, *a, **kw)
        if is_zerostate_enabled():
            for k in (
                "need_mamba_block_aligned_split",
                "mamba_partial_cache_hit",
                "mamba_shared_prefix_checkpoint",
                "mamba_has_prefill_checkpoint_blocks",
            ):
                if hasattr(self, k):
                    setattr(self, k, False)

    sch_cls.__init__ = _init
    if hasattr(sch_cls, "_mamba_block_aligned_split"):
        _os = sch_cls._mamba_block_aligned_split
        pns = list(inspect.signature(_os).parameters)
        nt_i = (pns.index("num_new_tokens") - (1 if pns and pns[0] == "self" else 0)) if "num_new_tokens" in pns else 1
        sch_cls._mamba_block_aligned_split = (
            lambda self, *a, _orig=_os, _i=nt_i, **kw: (
                (kw["num_new_tokens"] if "num_new_tokens" in kw else a[_i])
                if is_zerostate_enabled()
                else _orig(self, *a, **kw)
            )
        )


def _extract_attn_block_ids(blks_obj: Any) -> List[int]:
    if blks_obj is None:
        return []
    raw = getattr(blks_obj, "blocks", blks_obj)
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    if not isinstance(raw, (list, tuple)):
        return []
    return [int(getattr(b, "block_id", b)) for b in raw if b is not None]


def _patch_kv_cache_manager_for_rag(kcm_cls: type, fam_cls: Optional[type] = None) -> None:
    """Hook 8: Zero-leak private RAG allocation using vLLM 0.35.0's own `num_external_computed_tokens`
    + `delay_cache_blocks=True` + `cache_blocks_on_free` skip + R4-B4 same-step prefix-admission barrier!
    """
    _ogcb = kcm_cls.get_computed_blocks
    _oas = kcm_cls.allocate_slots
    _ofr = kcm_cls.free
    _onss = getattr(kcm_cls, "new_step_starts", None)

    def _nss(self, *a, **kw):
        _NEWLY_CACHED_ATTN_BLOCK_IDS.clear()
        return _onss(self, *a, **kw) if _onss is not None else None

    def _gcb(self, request, max_cache_hit_length=None, *a, **kw):
        blocks, num_comp, boundary = _ogcb(self, request, max_cache_hit_length, *a, **kw)
        if (
            not is_zerostate_enabled()
            or os.environ.get("VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS", "1") != "1"
        ):
            return blocks, num_comp, boundary
        store = get_global_chunk_store()
        if not store.chunks:
            return blocks, num_comp, boundary
        p_ids = getattr(request, "prompt_token_ids", None)
        if not p_ids:
            return blocks, num_comp, boundary
        matched = store.match_prompt(p_ids, local_hit=int(num_comp))
        if matched is None:
            return blocks, num_comp, boundary
        sys_len, c_rag, c_keys, c_starts, c_lens = matched
        # Respect request max_cache_hit_length if caller bounded it
        if max_cache_hit_length is not None:
            c_rag = min(c_rag, (int(max_cache_hit_length) // 16) * 16)
        if c_rag <= int(num_comp):
            return blocks, num_comp, boundary
        # DO NOT allocate any blocks inside get_computed_blocks! Stage plan only (A2: count hit in _as on success).
        _PENDING_RAG_PLANS[str(request.request_id)] = RagMatchPlan(
            req_id=str(request.request_id),
            local_hit=int(num_comp),
            local_blocks=blocks,
            sys_len=sys_len,
            c_rag=c_rag,
            chunk_keys=c_keys,
            chunk_starts=c_starts,
            chunk_lens=c_lens,
        )
        return blocks, c_rag, 0

    def _as(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        delay_cache_blocks=False,
        num_encoder_tokens=0,
        full_sequence_must_fit=False,
        reserved_blocks=0,
        has_scheduled_reqs=True,
        skip_zeroing_group_ids=(),
        *a,
        **kw,
    ):
        rid = str(request.request_id)
        plan = _PENDING_RAG_PLANS.get(rid) if is_zerostate_enabled() else None

        # R4-B4: Same-step prefix-admission barrier! If any hit block was cached earlier in THIS step
        # (before r0 has executed on GPU / updated CentroidStore), defer r1 by 1 step (return None)!
        if is_zerostate_enabled() and _NEWLY_CACHED_ATTN_BLOCK_IDS:
            check_blks = plan.local_blocks if plan is not None else new_computed_blocks
            hit_bids = _extract_attn_block_ids(check_blks)
            if any(bid in _NEWLY_CACHED_ATTN_BLOCK_IDS for bid in hit_bids):
                if plan is not None:
                    _PENDING_RAG_PLANS.pop(rid, None)
                ZEROSTATE_TELEMETRY["same_step_prefix_deferrals"] += 1
                return None

        if plan is not None:
            ext_toks = max(0, int(plan.c_rag) - int(plan.local_hit))
            res = _oas(
                self,
                request,
                num_new_tokens,
                num_new_computed_tokens=int(plan.local_hit),
                new_computed_blocks=plan.local_blocks,
                num_lookahead_tokens=num_lookahead_tokens,
                num_external_computed_tokens=int(num_external_computed_tokens) + ext_toks,
                delay_cache_blocks=True,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=tuple(set(skip_zeroing_group_ids) | {0}),
                *a,
                **kw,
            )
            if res is None:
                # OOM / admission rollback: 0 blocks allocated, 0 leaked!
                ZEROSTATE_TELEMETRY["rag_private_oom_rollbacks"] += 1
                _PENDING_RAG_PLANS.pop(rid, None)
                return None
            _PENDING_RAG_PLANS.pop(rid, None)
            _ACTIVE_RAG_PLANS[rid] = plan
            _PRIVATE_RAG_REQS.add(rid)
            n_priv = ext_toks // 16
            _PRIVATE_RAG_BLOCK_COUNTS[rid] = n_priv
            ZEROSTATE_TELEMETRY["rag_chunk_hits"] += 1
            ZEROSTATE_TELEMETRY["rag_private_allocs"] += n_priv
            return res

        # Keep delay_cache_blocks=True on ALL subsequent decode steps of private RAG requests!
        if rid in _PRIVATE_RAG_REQS:
            delay_cache_blocks = True
        return _oas(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens=num_new_computed_tokens,
            new_computed_blocks=new_computed_blocks,
            num_lookahead_tokens=num_lookahead_tokens,
            num_external_computed_tokens=num_external_computed_tokens,
            delay_cache_blocks=delay_cache_blocks,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=full_sequence_must_fit,
            reserved_blocks=reserved_blocks,
            has_scheduled_reqs=has_scheduled_reqs,
            skip_zeroing_group_ids=skip_zeroing_group_ids,
            *a,
            **kw,
        )

    def _fr(self, request, *a, **kw):
        rid = str(getattr(request, "request_id", request))
        try:
            return _ofr(self, request, *a, **kw)
        finally:
            _PENDING_RAG_PLANS.pop(rid, None)
            _ACTIVE_RAG_PLANS.pop(rid, None)
            if rid in _PRIVATE_RAG_REQS:
                _PRIVATE_RAG_REQS.discard(rid)
                ZEROSTATE_TELEMETRY["rag_private_frees"] += _PRIVATE_RAG_BLOCK_COUNTS.pop(rid, 0)
            if _GLOBAL_RECOVERY_ENGINE is not None and getattr(_GLOBAL_RECOVERY_ENGINE, "cow_arena", None) is not None:
                _GLOBAL_RECOVERY_ENGINE.cow_arena.free(rid)

    kcm_cls.get_computed_blocks = _gcb
    kcm_cls.allocate_slots = _as
    kcm_cls.free = _fr
    if _onss is not None:
        kcm_cls.new_step_starts = _nss

    if fam_cls is not None:
        if hasattr(fam_cls, "cache_blocks"):
            _orig_cb = getattr(fam_cls, "cache_blocks")

            def _zs_cb(self, request, *a, _om=_orig_cb, **kw):
                rid = str(getattr(request, "request_id", request))
                if rid in _PRIVATE_RAG_REQS:
                    return None
                before = self.num_cached_block.get(rid, 0) if hasattr(self, "num_cached_block") else 0
                ret = _om(self, request, *a, **kw)
                if is_zerostate_enabled() and hasattr(self, "num_cached_block") and hasattr(self, "req_to_blocks"):
                    after = self.num_cached_block.get(rid, 0)
                    if after > before:
                        for blk in self.req_to_blocks.get(rid, [])[before:after]:
                            _NEWLY_CACHED_ATTN_BLOCK_IDS.add(int(getattr(blk, "block_id", blk)))
                return ret

            setattr(fam_cls, "cache_blocks", _zs_cb)
        if hasattr(fam_cls, "cache_blocks_on_free"):
            _orig_cbf = getattr(fam_cls, "cache_blocks_on_free")

            def _skip_priv_free(self, request, *a, _om=_orig_cbf, **kw):
                rid = str(getattr(request, "request_id", request))
                if rid in _PRIVATE_RAG_REQS:
                    return None
                return _om(self, request, *a, **kw)

            setattr(fam_cls, "cache_blocks_on_free", _skip_priv_free)


def _hydrate_zs_telemetry_from_kv_cfg(kv_cfg: Any) -> None:
    """Hydrates worker-side ZeroState telemetry (`_MAMBA_LAYERS`, `zs_num_blocks`, `zs_phys_attn_blocks`,
    `zs_cow_blocks`, `zs_slots`) directly from `KVCacheConfig` so `MP=1` workers mirror EngineCore!
    """
    if kv_cfg is None:
        return
    num_blks = int(getattr(kv_cfg, "num_blocks", 0) or 0)
    groups = list(getattr(kv_cfg, "kv_cache_groups", None) or [])
    m_layer_names: Set[str] = set()
    for g in groups:
        if _is_mamba_obj(g):
            ln = getattr(g, "layer_names", None)
            if ln is not None:
                m_layer_names.update(str(x) for x in ln)
            sps = getattr(g, "kv_cache_specs", None)
            if isinstance(sps, dict):
                m_layer_names.update(str(x) for x in sps.keys())
    if m_layer_names:
        _MAMBA_LAYERS.update(m_layer_names)
    if num_blks <= 0:
        return
    tensors = list(getattr(kv_cfg, "kv_cache_tensors", None) or [])
    if not tensors:
        return
    # Identify Attention tensor (offset 0, non-Mamba) & Mamba tensor(s)
    attn_t = None
    mamba_off: Optional[int] = None
    for t in tensors:
        if getattr(t, "host_resident", False):
            continue
        t_layers = getattr(t, "layers", None) or getattr(t, "shared_by", ()) or ()
        is_m = any(str(ln) in _MAMBA_LAYERS for ln in t_layers)
        if is_m:
            off_v = int(getattr(t, "offset", 0) or 0)
            if off_v > 0 and (mamba_off is None or off_v < mamba_off):
                mamba_off = off_v
            ls = int(getattr(t, "layer_stride", 0) or 0)
            bs = int(getattr(t, "block_stride", 0) or 0)
            if bs > 0 and ls >= bs and (ls % bs) == 0:
                cand_sl = ls // bs
                if cand_sl >= 2 and not ZEROSTATE_TELEMETRY.get("zs_config_built"):
                    ZEROSTATE_TELEMETRY["zs_slots"] = cand_sl
        elif attn_t is None:
            attn_t = t

    if attn_t is not None and not ZEROSTATE_TELEMETRY.get("zs_phys_attn_blocks"):
        ls = int(getattr(attn_t, "layer_stride", 0) or 0)
        bs = int(getattr(attn_t, "block_stride", 0) or 0)
        phys_nb = 0
        if bs > 0 and ls >= bs and (ls % bs) == 0:
            phys_nb = ls // bs
        elif bs > 0 and mamba_off is not None and mamba_off >= num_blks * bs:
            phys_nb = mamba_off // bs
        if phys_nb >= num_blks:
            ZEROSTATE_TELEMETRY["zs_num_blocks"] = num_blks
            ZEROSTATE_TELEMETRY["zs_phys_attn_blocks"] = phys_nb
            ZEROSTATE_TELEMETRY["zs_cow_blocks"] = phys_nb - num_blks


def _zs_num_blocks_of(self_cfg: Any, tensor: Any, orig_fn: Any) -> int:
    if is_zerostate_enabled() and not getattr(tensor, "host_resident", False):
        t_layers = getattr(tensor, "layers", None) or getattr(tensor, "shared_by", ()) or ()
        is_mamba_t = any(ln in _MAMBA_LAYERS for ln in t_layers)
        if not is_mamba_t:
            for g in (getattr(self_cfg, "kv_cache_groups", None) or ()):
                if _is_mamba_obj(g):
                    g_lns = set(getattr(g, "layer_names", None) or ()) | set(
                        (getattr(g, "kv_cache_specs", None) or {}).keys()
                    )
                    if any(ln in g_lns for ln in t_layers):
                        is_mamba_t = True
                        break
        if is_mamba_t:
            return int(ZEROSTATE_TELEMETRY.get("zs_slots", 19))
        orig_nb = int(orig_fn(self_cfg, tensor))
        phys_nb = int(ZEROSTATE_TELEMETRY.get("zs_phys_attn_blocks", 0) or 0)
        zs_nb = int(ZEROSTATE_TELEMETRY.get("zs_num_blocks", 0) or 0)
        # MP=1 fallback when KVCacheConfig crossed IPC without engine-core telemetry:
        if phys_nb <= orig_nb:
            ls = int(getattr(tensor, "layer_stride", 0) or 0)
            bs = int(getattr(tensor, "block_stride", 0) or 0)
            t_sz = int(getattr(tensor, "size", 0) or 0)
            if bs > 0 and ls >= bs and (ls % bs) == 0:
                cand_nb = ls // bs
                if cand_nb > orig_nb and (t_sz == 0 or cand_nb * bs <= t_sz):
                    phys_nb = cand_nb
        if phys_nb > orig_nb and (zs_nb == 0 or orig_nb == zs_nb):
            return phys_nb
        return orig_nb
    return orig_fn(self_cfg, tensor)


def _zs_find_longest_cache_hit(
    coord: Any,
    block_hashes: Sequence[Any],
    max_len: int,
    ret_arity: int = 3,
    num_req_toks: Optional[int] = None,
) -> Any:
    attn_m = next(m for m in coord.single_type_managers if not getattr(m, "_zs_ephemeral", False))
    bs = int(getattr(attn_m, "block_size", 16) or 16)
    agid = getattr(attn_m, "kv_cache_group_id", getattr(attn_m, "group_id", 0))
    cap_tok = min(int(max_len) - 1, int(num_req_toks) - 2) if num_req_toks is not None else (int(max_len) - 1)
    hits = []
    for bh in block_hashes[: max(0, cap_tok // bs)]:
        b = coord.block_pool.get_cached_block(bh, [agid])
        if not b:
            break
        hits.append(b[0] if isinstance(b, (list, tuple)) else b)
    wt = _warm_tail_tokens()
    if wt > 0 and hits:
        hits = hits[: max(0, len(hits) - ((wt + bs - 1) // bs))]
    blk_t = tuple(([] if getattr(m, "_zs_ephemeral", False) else hits) for m in coord.single_type_managers)
    if ret_arity == 3:
        return (blk_t, len(hits) * bs, 0)
    if ret_arity == 2:
        return (blk_t, len(hits) * bs)
    return blk_t


def _apply_mamba_cold_guard(builder: Any, meta: Any, active_rids: Optional[Sequence[str]] = None) -> Any:
    """Dual Cold/Recovered Guard supporting BOTH:
      - Mamba-2 (`has_initial_states_p`, `state_indices_tensor_p`, `prep_initial_states`)
      - Qwen3.5 GDN (`prefill_has_initial_state`, `has_initial_state`, `prefill_state_indices`, `non_spec_state_indices_tensor`)
    Slots recovered by `ZeroStateFusedRecoveryEngine.recover_batch` were ALREADY discarded
    from `_COLD_SLOTS`, so they naturally retain `has_initial_state(s) = True`!
    """
    if meta is None:
        return meta

    # Pair (has_initial_attr, state_indices_attr) for Mamba-2 & GDN
    pairs = [
        ("has_initial_states_p", "state_indices_tensor_p"),
        ("prefill_has_initial_state", "prefill_state_indices"),
        ("has_initial_state", "non_spec_state_indices_tensor"),
    ]
    matched_any = False
    discard_after: Set[int] = set()

    for his_attr, idx_attr in pairs:
        his = getattr(meta, his_attr, None)
        if his is None or len(his) == 0:
            continue
        matched_any = True
        s_idx = getattr(meta, idx_attr, None)
        if s_idx is not None:
            raw_list = (s_idx.tolist() if hasattr(s_idx, "tolist") else list(s_idx))[: len(his)]
            for i, raw_s in enumerate(raw_list):
                sid = int(raw_s[0]) if isinstance(raw_s, (list, tuple)) else int(raw_s)
                if sid in _COLD_SLOTS:
                    his[i] = False
                    discard_after.add(sid)
                    ZEROSTATE_TELEMETRY["cold_guard_triggers"] += 1
        else:
            # Fail-safe when indices absent
            if hasattr(his, "fill_"):
                his.fill_(False)
            else:
                for i in range(len(his)):
                    his[i] = False
            ZEROSTATE_TELEMETRY["cold_guard_triggers"] += len(his)

    for sid in discard_after:
        _COLD_SLOTS.discard(sid)

    if matched_any and hasattr(meta, "prep_initial_states"):
        his_p = getattr(meta, "has_initial_states_p", None)
        if his_p is not None and len(his_p) > 0:
            try:
                meta.prep_initial_states = bool(his_p.any().item()) if hasattr(his_p, "any") else any(his_p)
            except Exception:
                pass
    return meta


def _strip_aligned_attr(obj: Any) -> None:
    if obj is None or not is_zerostate_enabled():
        return
    if hasattr(obj, "__dict__") and "mamba_aligned_state_indices" in obj.__dict__:
        delattr(obj, "mamba_aligned_state_indices")
    for c in getattr(type(obj), "__mro__", ()):
        if "mamba_aligned_state_indices" in c.__dict__:
            try:
                delattr(c, "mamba_aligned_state_indices")
            except Exception:
                pass


def _with_apc_off(self_b: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any:
    vc = getattr(self_b, "vllm_config", None) or next(
        (x for x in list(a) + list(kw.values()) if hasattr(x, "cache_config")), None
    )
    cc = getattr(vc, "cache_config", None)
    old_apc = getattr(cc, "enable_prefix_caching", None) if cc is not None else None
    if is_zerostate_enabled():
        if hasattr(self_b, "enable_prefix_caching"):
            self_b.enable_prefix_caching = False
        if hasattr(self_b, "mamba_cache_mode"):
            self_b.mamba_cache_mode = "none"
        if cc is not None:
            cc.enable_prefix_caching = False
        _strip_aligned_attr(self_b)
    try:
        return orig_fn(self_b, *a, **kw)
    finally:
        if cc is not None and old_apc is not None:
            cc.enable_prefix_caching = old_apc
        _strip_aligned_attr(self_b)


def _run_mamba_build_guarded(self_b: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any:
    return _apply_mamba_cold_guard(self_b, _with_apc_off(self_b, orig_fn, *a, **kw))


def _zs_mamba_get_bt(orig_fn: Any, block_table: Any, seq_lens: Any, kv_cache_spec: Any, *a: Any, **kw: Any) -> Any:
    if not is_zerostate_enabled():
        return orig_fn(block_table, seq_lens, kv_cache_spec, *a, **kw)
    n_spec = int(kw.get("num_speculative_blocks", a[1] if len(a) >= 2 else 0) or 0)
    return block_table[:, : min(int(block_table.shape[1]), 1 + n_spec)]


def _run_init_kv_zero_meta_guarded(runner_self: Any, orig_fn: Any, *a: Any, **kw: Any) -> Any:
    """Wrap `GPUModelRunner._init_kv_zero_meta` so `KVBlockZeroer.__init__` sees
    `num_blocks = phys_attn_blks` (`num_blks + cow_blocks`), satisfying upstream
    `assert kv.shape[0] % num_blocks == 0` with exact `blocks_per_logical == 1`
    and restoring `kv_cache_config.num_blocks = orig_nb` unconditionally in `finally:`.
    """
    if not is_zerostate_enabled():
        return orig_fn(runner_self, *a, **kw)
    kvc = getattr(runner_self, "kv_cache_config", None)
    if kvc is None or not hasattr(kvc, "num_blocks"):
        return orig_fn(runner_self, *a, **kw)
    orig_nb = int(kvc.num_blocks)
    phys_nb = int(ZEROSTATE_TELEMETRY.get("zs_phys_attn_blocks", 0) or 0)
    if phys_nb <= orig_nb:
        eng = (
            getattr(getattr(runner_self, "model_state", None), "_zs_recovery_engine", None)
            or _GLOBAL_RECOVERY_ENGINE
        )
        if eng is not None and getattr(eng, "bridge", None) is not None and eng.bridge.attn_layers:
            try:
                kv0, _ = split_kv_cache_views(
                    eng.bridge.attn_modules[eng.bridge.attn_layers[0]], eng.bridge.head_dim
                )
                if int(kv0.shape[0]) > orig_nb:
                    phys_nb = int(kv0.shape[0])
            except Exception:
                pass
    if phys_nb > orig_nb:
        kvc.num_blocks = phys_nb
    try:
        return orig_fn(runner_self, *a, **kw)
    finally:
        kvc.num_blocks = orig_nb


def install_zerostate_hooks() -> Dict[str, Any]:
    """Installs all 8 ZeroState-V1 Fused hooks into live vLLM 0.35.0 when VLLM_ZERO_STATE=1."""
    global _INSTALLED
    if not is_zerostate_enabled() or _INSTALLED:
        return ZEROSTATE_TELEMETRY
    _INSTALLED = True
    ps = ZEROSTATE_TELEMETRY["patched_symbols"]
    ZEROSTATE_TELEMETRY["live_hook_invoked"] = True

    # Hook 1: Platform + current_platform subclass (stop 16 -> 448/576 inflation)
    try:
        import vllm.platforms as vp
        import vllm.platforms.interface as pi

        p_classes = [pi.Platform]
        if getattr(vp, "current_platform", None) is not None:
            p_classes.append(type(vp.current_platform))
        for pc in dict.fromkeys(p_classes):
            for fn_n in ("_align_hybrid_block_size", "update_block_size_for_backend", "check_and_update_config"):
                if fn_n not in pc.__dict__:
                    continue
                _o = getattr(pc, fn_n)

                def _wp(cls, *a, _orig=_o, _is_al=(fn_n == "_align_hybrid_block_size"), **kw):
                    vc = next((x for x in list(a) + list(kw.values()) if hasattr(x, "cache_config")), None)
                    if _is_al and is_zerostate_enabled() and vc is not None:
                        _force_cc_b16(vc.cache_config)
                        return None
                    r = _orig.__func__(cls, *a, **kw) if hasattr(_orig, "__func__") else _orig(*a, **kw)
                    if not _is_al and is_zerostate_enabled() and vc is not None:
                        _force_cc_b16(vc.cache_config)
                    return r

                setattr(pc, fn_n, classmethod(_wp))
                ps.append(f"{pc.__name__}.{fn_n}")
    except Exception as e:
        _rec_err("platform", e)

    # Hook 2: MambaBase.get_kv_cache_config (unpadded block_size=16 + Mamba APC OFF)
    try:
        import vllm.model_executor.layers.mamba.abstract as ma

        _oml = ma.MambaBase.get_kv_cache_config

        def _zs_ml(self, vcfg, *a, **kw):
            if not is_zerostate_enabled():
                return _oml(self, vcfg, *a, **kw)
            cc = vcfg.cache_config
            _force_cc_b16(cc)
            ZEROSTATE_TELEMETRY["zs_slots"] = (
                int(getattr(getattr(vcfg, "scheduler_config", None), "max_num_seqs", 16) or 16) + 3
            )
            old_apc, cc.enable_prefix_caching = cc.enable_prefix_caching, False
            try:
                return _oml(self, vcfg, *a, **kw)
            finally:
                cc.enable_prefix_caching = old_apc

        ma.MambaBase.get_kv_cache_config = _zs_ml
        ps.append("MambaBase.get_kv_cache_config")
    except Exception as e:
        _rec_err("mamba_base", e)

    # Hook 3: kv_cache_planning + create_kv_cache_views + KVCacheConfig.num_blocks_of + kv_cache_utils + pad_kv_cache_segments
    try:
        import vllm.v1.core.kv_cache_planning as kcp
        import vllm.v1.core.kv_cache_utils as kcu
        import vllm.v1.kv_cache_interface as kvi

        if hasattr(kcp, "get_kv_cache_groups"):
            _ogg = kcp.get_kv_cache_groups
            kcp.get_kv_cache_groups = (
                lambda vc, lc, *a, _orig=_ogg, **kw: (
                    list(_orig(vc, {k: v for k, v in lc.items() if not _is_mamba_obj(v)}, *a, **kw))
                    + list(_orig(vc, {k: v for k, v in lc.items() if _is_mamba_obj(v)}, *a, **kw))
                )
                if (
                    is_zerostate_enabled()
                    and any(_is_mamba_obj(v) for v in lc.values())
                    and any(not _is_mamba_obj(v) for v in lc.values())
                )
                else _orig(vc, lc, *a, **kw)
            )
            ps.append("kcp.get_kv_cache_groups")

        if hasattr(kcp, "validate_kv_cache_layout"):
            _ovl = kcp.validate_kv_cache_layout
            kcp.validate_kv_cache_layout = (
                lambda ly, grps, *a, _orig=_ovl, **kw: _orig(
                    ly, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw
                )
            )
            ps.append("kcp.validate_kv_cache_layout")

        if hasattr(kcp, "_pool_bytes_per_block_from_builder"):
            _opb = kcp._pool_bytes_per_block_from_builder
            kcp._pool_bytes_per_block_from_builder = (
                lambda bld, vc, grps, *a, _orig=_opb, **kw: _orig(
                    bld, vc, _attn_only_groups(grps) if is_zerostate_enabled() else grps, *a, **kw
                )
            )
            ps.append("kcp._pool_bytes_per_block_from_builder")

        if hasattr(kcp, "get_kv_cache_configs"):
            _ogc = kcp.get_kv_cache_configs
            _mcfg_fn = getattr(kcp, "get_kv_cache_config_from_groups", None)
            _gc_p = list(inspect.signature(_ogc).parameters)
            _gc_4 = ("global_kv_cache_groups" in _gc_p) or (len(_gc_p) >= 4)

            def _zs_gc(vllm_config, layer_configs, available_memory, global_kv_cache_groups=None, *a, **kw):
                _call = lambda lcs, avs, grps: (
                    _ogc(vllm_config, lcs, avs, grps, *a, **kw)
                    if _gc_4
                    else _ogc(vllm_config, lcs, avs, *a, **kw)
                )
                if not is_zerostate_enabled():
                    return _call(layer_configs, available_memory, global_kv_cache_groups)
                if global_kv_cache_groups is None:
                    global_kv_cache_groups = kcp.get_kv_cache_groups(vllm_config, layer_configs[0])
                a_grps = [g for g in global_kv_cache_groups if not _is_mamba_obj(g)]
                m_grps = [g for g in global_kv_cache_groups if _is_mamba_obj(g)]
                if not a_grps or not m_grps:
                    return _call(layer_configs, available_memory, global_kv_cache_groups)
                a_lcs = [{k: v for k, v in lc.items() if not _is_mamba_obj(v)} for lc in layer_configs]
                m_lcs = [{k: v for k, v in lc.items() if _is_mamba_obj(v)} for lc in layer_configs]
                sl = int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 16) or 16) + 3
                ZEROSTATE_TELEMETRY["zs_slots"] = sl
                av_a = [
                    int(av)
                    - _align_up(
                        sl
                        * sum(
                            _align_up(
                                int(_spec_of(v).page_size_bytes),
                                max(1, int(getattr(_spec_of(v), "block_stride_alignment", 1) or 1)),
                            )
                            for v in ml.values()
                        ),
                        4096,
                    )
                    for av, ml in zip(available_memory, m_lcs)
                ]
                return [
                    build_zerostate_kv_cache_config(vllm_config, ac, m_grps, ml, int(av), m_cfg_fn=_mcfg_fn)
                    for ac, ml, av in zip(_call(a_lcs, av_a, a_grps), m_lcs, available_memory)
                ]

            kcp.get_kv_cache_configs = _zs_gc
            ps.append(f"kcp.get_kv_cache_configs(arity={4 if _gc_4 else 3})")

        if hasattr(kvi, "create_kv_cache_views"):
            _ocv = kvi.create_kv_cache_views

            def _zs_create_kv_cache_views(raw, spec, num_blocks, *a, _orig=_ocv, **kw):
                eff_nb = num_blocks
                if is_zerostate_enabled():
                    if _is_mamba_obj(spec):
                        eff_nb = int(ZEROSTATE_TELEMETRY.get("zs_slots", 19))
                    else:
                        phys_nb = int(ZEROSTATE_TELEMETRY.get("zs_phys_attn_blocks", 0) or 0)
                        zs_nb = int(ZEROSTATE_TELEMETRY.get("zs_num_blocks", 0) or 0)
                        if phys_nb > int(num_blocks) and (zs_nb == 0 or int(num_blocks) == zs_nb):
                            eff_nb = phys_nb
                return _orig(raw, spec, eff_nb, *a, **kw)

            kvi.create_kv_cache_views = _zs_create_kv_cache_views
            ps.append("kvi.create_kv_cache_views")
            for _cv_mod in ("vllm.v1.worker.utils", "vllm.v1.worker.gpu.attn_utils"):
                if _cv_mod in sys.modules and hasattr(sys.modules[_cv_mod], "create_kv_cache_views"):
                    sys.modules[_cv_mod].create_kv_cache_views = kvi.create_kv_cache_views

        if hasattr(kvi, "KVCacheConfig") and hasattr(kvi.KVCacheConfig, "num_blocks_of"):
            _onb = kvi.KVCacheConfig.num_blocks_of
            kvi.KVCacheConfig.num_blocks_of = lambda self, t, _orig=_onb: _zs_num_blocks_of(self, t, _orig)
            ps.append("KVCacheConfig.num_blocks_of")

        for re_n in ("get_kv_cache_groups", "get_kv_cache_configs", "validate_kv_cache_layout", "_pool_bytes_per_block_from_builder"):
            if hasattr(kcu, re_n) and hasattr(kcp, re_n):
                setattr(kcu, re_n, getattr(kcp, re_n))

        for nm, rv in (
            ("is_mamba_prefix_caching_group", False),
            ("resolve_cache_hit_alignment_tokens", 16),
            ("resolve_dcp_kv_block_size", 16),
        ):
            if hasattr(kcu, nm):
                _o = getattr(kcu, nm)
                setattr(kcu, nm, (lambda *a, _orig=_o, _rv=rv, **kw: _rv if is_zerostate_enabled() else _orig(*a, **kw)))
                ps.append(f"kcu.{nm}")

        if hasattr(kcu, "get_max_concurrency_for_kv_cache_config"):
            _omc = kcu.get_max_concurrency_for_kv_cache_config
            kcu.get_max_concurrency_for_kv_cache_config = (
                lambda vcfg, kv_cfg, *a, _orig=_omc, **kw: (
                    float(kv_cfg.num_blocks) / max(1.0, float(math.ceil(int(vcfg.model_config.max_model_len) / 16)))
                )
                if (is_zerostate_enabled() and any(_is_mamba_obj(g) for g in kv_cfg.kv_cache_groups))
                else _orig(vcfg, kv_cfg, *a, **kw)
            )
            ps.append("kcu.get_max_concurrency_for_kv_cache_config")

        for ek_m in ("vllm.v1.worker.extensible_kv_cache", "vllm.v1.worker.gpu_worker"):
            try:
                em_mod = sys.modules.get(ek_m) or (
                    __import__(ek_m, fromlist=["pad_kv_cache_segments"])
                    if ek_m.endswith("extensible_kv_cache")
                    else None
                )
                if em_mod is not None and hasattr(em_mod, "pad_kv_cache_segments"):
                    _opks = em_mod.pad_kv_cache_segments
                    em_mod.pad_kv_cache_segments = (
                        lambda kv_cfg, *a, _orig=_opks, **kw: kv_cfg if is_zerostate_enabled() else _orig(kv_cfg, *a, **kw)
                    )
                    ps.append(f"{ek_m.split('.')[-1]}.pad_kv_cache_segments")
            except Exception:
                pass
    except Exception as e:
        _rec_err("planning_kcu", e)

    # Hook 4 + Hook 8: MambaManager + HybridKVCacheCoordinator + Scheduler.no_mamba_split + KVCacheManager RAG
    try:
        import vllm.v1.core.kv_cache_coordinator as kcc
        import vllm.v1.core.kv_cache_manager as kcm
        import vllm.v1.core.single_type_kv_cache_manager as sm
        from vllm.v1.core.kv_cache_utils import KVCacheBlock

        if hasattr(sm, "MambaManager"):
            _patch_mamba_manager_cls(sm.MambaManager, KVCacheBlock)
            ps.append("MambaManager.ephemeral")
        if hasattr(kcc, "HybridKVCacheCoordinator") and hasattr(kcc.HybridKVCacheCoordinator, "find_longest_cache_hit"):
            _ofh = kcc.HybridKVCacheCoordinator.find_longest_cache_hit
            ann = str(getattr(_ofh, "__annotations__", {}).get("return", ""))
            arity = 3 if ("int, int" in ann) else (2 if ("int" in ann) else 1)
            kcc.HybridKVCacheCoordinator.find_longest_cache_hit = (
                lambda self, bh, ml, *a, _orig=_ofh, _ar=arity, **kw: _zs_find_longest_cache_hit(
                    self, bh, ml, ret_arity=_ar, num_req_toks=(a[0] if a else kw.get("num_request_tokens"))
                )
                if (is_zerostate_enabled() and any(getattr(m, "_zs_ephemeral", False) for m in self.single_type_managers))
                else _orig(self, bh, ml, *a, **kw)
            )
            ps.append(f"HybridKVCacheCoordinator.find_longest_cache_hit(arity={arity})")
        if hasattr(kcm, "KVCacheManager"):
            _patch_kv_cache_manager_for_rag(kcm.KVCacheManager, getattr(sm, "FullAttentionManager", None))
            ps.append("KVCacheManager.rag_external_private")
        try:
            import vllm.v1.core.sched.scheduler as _sch

            if hasattr(_sch, "Scheduler"):
                _patch_scheduler_cls(_sch.Scheduler)
                ps.append("Scheduler.no_mamba_split")
        except Exception as _es:
            _rec_err("scheduler", _es)
    except Exception as e:
        _rec_err("manager_coord", e)

    # Hook 5b: Seal mamba_get_block_table_tensor globally
    try:
        import vllm.v1.attention.backends.utils as abu

        if hasattr(abu, "mamba_get_block_table_tensor"):
            _ombt = abu.mamba_get_block_table_tensor
            _pbt = lambda bt, sl, sp, *a, _orig=_ombt, **kw: _zs_mamba_get_bt(_orig, bt, sl, sp, *a, **kw)
            abu.mamba_get_block_table_tensor = _pbt
            ps.append("backends.utils.mamba_get_block_table_tensor")
            for bmod in ("mamba_attn", "mamba2_attn", "gdn_attn", "short_conv_attn", "linear_attn"):
                try:
                    bm = __import__(f"vllm.v1.attention.backends.{bmod}", fromlist=["mamba_get_block_table_tensor"])
                    if hasattr(bm, "mamba_get_block_table_tensor"):
                        bm.mamba_get_block_table_tensor = _pbt
                        ps.append(f"{bmod}.mamba_get_block_table_tensor")
                except Exception:
                    pass
    except Exception as e:
        _rec_err("mamba_bt", e)

    # Hook 5a/5c: Mamba2 + GDN MetadataBuilder dual cold/recovered guard
    for mod_p, cns in (
        ("vllm.v1.attention.backends.mamba2_attn", ("BaseMambaAttentionMetadataBuilder", "Mamba2AttentionMetadataBuilder")),
        ("vllm.v1.attention.backends.mamba_attn", ("BaseMambaAttentionMetadataBuilder", "Mamba2AttentionMetadataBuilder")),
        ("vllm.v1.attention.backends.gdn_attn", ("GDNAttentionMetadataBuilder",)),
    ):
        try:
            bmod = __import__(mod_p, fromlist=list(cns))
            for cn in cns:
                cls = getattr(bmod, cn, None)
                if cls is None:
                    continue
                if "mamba_aligned_state_indices" in cls.__dict__:
                    delattr(cls, "mamba_aligned_state_indices")
                for mn, wrap_fn in (
                    ("__init__", _with_apc_off),
                    ("update_block_table", _with_apc_off),
                    ("build", _run_mamba_build_guarded),
                ):
                    if (
                        (mn == "build" and cn == "BaseMambaAttentionMetadataBuilder")
                        or (mn not in cls.__dict__ and mn != "build")
                        or not hasattr(cls, mn)
                        or getattr(getattr(cls, mn), "_zs_w", False)
                    ):
                        continue
                    _om = getattr(cls, mn)
                    _wm = lambda self, *a, _orig=_om, _wf=wrap_fn, **kw: _wf(self, _orig, *a, **kw)
                    _wm._zs_w = True  # type: ignore[attr-defined]
                    setattr(cls, mn, _wm)
                    ps.append(f"{cn}.{mn}")
        except Exception:
            continue

    # Hook 6: MambaHybridModelState (disable upstream stateful precopy/postprocess + inject fused recovery!)
    try:
        import vllm.v1.worker.gpu.model_states.mamba_hybrid as mh

        if hasattr(mh, "MambaHybridModelState"):
            mh_cls = mh.MambaHybridModelState
            _omh_init = mh_cls.__init__
            _omh_pre = mh_cls.preprocess_state

            def _zs_mh_init(self, *a, **kw):
                _omh_init(self, *a, **kw)
                if is_zerostate_enabled():
                    # Kills upstream _mamba_ctx, run_fused_precopy, compute_aligned_state_indices & run_fused_postprocess_align!
                    self.prefix_caching = False
                    self._zs_runner = None
                    self._zs_recovery_engine = None

            def _zs_mh_pre(self, input_batch, block_tables, kv_cache_config, num_computed_tokens):
                if is_zerostate_enabled():
                    eng = getattr(self, "_zs_recovery_engine", None)
                    if eng is not None:
                        eng.recover_batch(input_batch, block_tables)
                    return None
                return _omh_pre(self, input_batch, block_tables, kv_cache_config, num_computed_tokens)

            mh_cls.__init__ = _zs_mh_init
            mh_cls.preprocess_state = _zs_mh_pre
            if hasattr(mh_cls, "remove_request"):
                _omh_rem = mh_cls.remove_request

                def _zs_mh_rem(self, req_id, *a, **kw):
                    if is_zerostate_enabled():
                        eng = getattr(self, "_zs_recovery_engine", None)
                        if eng is not None and getattr(eng, "cow_arena", None) is not None:
                            eng.cow_arena.free(str(req_id))
                    return _omh_rem(self, req_id, *a, **kw)

                mh_cls.remove_request = _zs_mh_rem
                ps.append("MambaHybridModelState.remove_request.cow_free")
            ps.extend(["MambaHybridModelState.prefix_caching=False", "MambaHybridModelState.preprocess_state"])
    except Exception as e:
        _rec_err("mamba_hybrid_state", e)

    # Hook 7: GPUModelRunner (attach runner + allocate flat CentroidStore + CoW release + post-forward centroid update!)
    try:
        import vllm.v1.worker.gpu.model_runner as mr

        if hasattr(mr, "GPUModelRunner"):
            mr_cls = mr.GPUModelRunner
            _omr_ikv = mr_cls.initialize_kv_cache
            _omr_exec = mr_cls.execute_model

            def _zs_ikv(self, kv_cache_config, is_profiling=False, *a, **kw):
                global _GLOBAL_RECOVERY_ENGINE
                if is_zerostate_enabled() and not is_profiling:
                    _hydrate_zs_telemetry_from_kv_cfg(kv_cache_config)
                ret = _omr_ikv(self, kv_cache_config, is_profiling=is_profiling, *a, **kw)
                if is_zerostate_enabled() and not is_profiling and hasattr(self, "model_state"):
                    try:
                        eng = ZeroStateFusedRecoveryEngine(self, kv_cache_config)
                        self.model_state._zs_runner = self
                        self.model_state._zs_recovery_engine = eng
                        _GLOBAL_RECOVERY_ENGINE = eng
                    except Exception as _ei:
                        _rec_err("recovery_engine_init", _ei)
                return ret

            def _zs_exec(self, scheduler_output, *a, dummy_run=False, **kw):
                eng = (
                    getattr(getattr(self, "model_state", None), "_zs_recovery_engine", None)
                    or _GLOBAL_RECOVERY_ENGINE
                )
                # Release finished & preempted CoW blocks BEFORE _omr_exec so incoming requests in the
                # same step can immediately reuse them (works identically in MP=0, MP=1 & drain steps!).
                if is_zerostate_enabled() and not dummy_run and eng is not None and getattr(eng, "cow_arena", None) is not None:
                    for rid in (getattr(scheduler_output, "finished_req_ids", None) or ()):
                        eng.cow_arena.free(str(rid))
                    for rid in (getattr(scheduler_output, "preempted_req_ids", None) or ()):
                        eng.cow_arena.free(str(rid))
                ret = _omr_exec(self, scheduler_output, *a, dummy_run=dummy_run, **kw)
                if is_zerostate_enabled() and not dummy_run:
                    eng = (
                        getattr(getattr(self, "model_state", None), "_zs_recovery_engine", None)
                        or _GLOBAL_RECOVERY_ENGINE
                    )
                    ems = getattr(self, "execute_model_state", None)
                    if eng is not None and getattr(eng, "cow_arena", None) is not None and ems is not None:
                        for rid in (getattr(ems, "finished_req_ids", None) or ()):
                            eng.cow_arena.free(str(rid))
                    if (
                        eng is not None
                        and ems is not None
                        and getattr(self, "block_tables", None) is not None
                        and int(getattr(scheduler_output, "total_num_scheduled_tokens", 1) or 0) > 0
                    ):
                        try:
                            eng.post_forward_update_centroids(
                                ems.input_batch, tuple(self.block_tables.input_block_tables)
                            )
                        except Exception as _ec:
                            _rec_err("post_forward_centroids", _ec)
                return ret

            mr_cls.initialize_kv_cache = _zs_ikv
            mr_cls.execute_model = _zs_exec
            if hasattr(mr_cls, "_init_kv_zero_meta"):
                _omr_ikz = mr_cls._init_kv_zero_meta
                mr_cls._init_kv_zero_meta = (
                    lambda self, *a, _orig=_omr_ikz, **kw: _run_init_kv_zero_meta_guarded(self, _orig, *a, **kw)
                )
                ps.append("GPUModelRunner._init_kv_zero_meta.cow_guard")
            ps.extend(["GPUModelRunner.initialize_kv_cache", "GPUModelRunner.execute_model.centroids_and_cow"])
    except Exception as e:
        _rec_err("gpu_model_runner", e)

    return ZEROSTATE_TELEMETRY


ZEROSTATE_FUSED_INIT_MARKER = "# ZEROSTATE_V1_FUSED_HOOK"
ZEROSTATE_FUSED_INIT_SNIPPET = (
    "\n# ZEROSTATE_V1_FUSED_HOOK\n"
    "import os as _zs_os\n"
    "if _zs_os.environ.get('VLLM_ZERO_STATE') == '1':\n"
    "    from vllm.v1.core.zerostate_v1_fused import install_zerostate_hooks as _zs_install\n"
    "    _zs_install()\n"
)


def install_zerostate_fused_into_pkg(pkg_dir: Path) -> Dict[str, Any]:
    """Auditably installs this standalone module into `<pkg_dir>/vllm/v1/core/zerostate_v1_fused.py`
    and adds the 4-line env-gated hook to `<pkg_dir>/vllm/__init__.py`.
    """
    pkg_dir = Path(pkg_dir)
    vllm_root = pkg_dir / "vllm"
    init_py = vllm_root / "__init__.py"
    core_dir = vllm_root / "v1" / "core"
    dst_py = core_dir / "zerostate_v1_fused.py"
    if not init_py.exists():
        raise FileNotFoundError(f"vLLM package not found at {init_py}")
    core_dir.mkdir(parents=True, exist_ok=True)
    src_py = Path(__file__).resolve()
    shutil.copyfile(src_py, dst_py)

    init_src = init_py.read_text(encoding="utf-8")
    if ZEROSTATE_FUSED_INIT_MARKER not in init_src:
        init_py.write_text(init_src.rstrip() + "\n" + ZEROSTATE_FUSED_INIT_SNIPPET, encoding="utf-8")

    mod_loc = len([ln for ln in dst_py.read_text(encoding="utf-8").splitlines() if ln.strip()])
    hook_loc = len([ln for ln in ZEROSTATE_FUSED_INIT_SNIPPET.splitlines() if ln.strip()])
    return {
        "patched_files": [str(dst_py), str(init_py)],
        "module_loc": mod_loc,
        "init_hook_loc": hook_loc,
        "env_toggle": "VLLM_ZERO_STATE=1",
    }


# ============================================================================
# 8. COMPREHENSIVE CPU UNIT SELF-TEST SUITE (--selftest)
# ============================================================================


def run_cpu_unit_tests() -> None:
    print("[ZeroState-V1 Fused CPU Self-Test] Running all 13 verification suites...", flush=True)
    torch.manual_seed(42)

    # ---- Suite 1: Fixed nb4 build_preroll_packed_schedule (duplicate-free & gap-merge) ----
    for rem in range(16):
        L_c = 128 + rem
        for sel in (
            [0, 1, 2, 3, 6, 7, 15, 16, 17, 18, 22, 23, 50, 51, L_c - 4, L_c - 3, L_c - 2, L_c - 1],
            [2, 3, 4, 8, 9, 12, 13, L_c - 1],
            list(range(0, L_c, 5)),
        ):
            pp, wm, scu, (Lp, dst) = build_preroll_packed_schedule(sel, L_c, k_conv=4, write_preroll=False)
            assert len(pp) == len(set(pp)), f"Duplicate positions for L_c={L_c}"
            assert pp == sorted(pp), "packed_pos must be strictly increasing!"
            assert scu[0] == 0 and scu[-1] == len(pp)
            assert len(dst) == len(pp) and max(dst) < Lp
            sel_set = {p for p in sel if 0 <= p < L_c}
            for p, w in zip(pp, wm):
                assert (w == 1.0) == (p in sel_set), f"write_mask mismatch at pos {p}"
            # Verify every payload token p >= 3 has exact contiguous left context [p-3, p-2, p-1] in same span!
            for si in range(len(scu) - 1):
                seg = pp[scu[si] : scu[si + 1]]
                assert seg == list(range(seg[0], seg[0] + len(seg))), f"Non-contiguous span {seg}"
                for idx_in_seg, p in enumerate(seg):
                    if p in sel_set and p >= 3:
                        assert idx_in_seg >= 3, f"Payload token {p} missing 3 preroll tokens in {seg}"
    print("  [1/13] PASS: Fixed nb4 build_preroll_packed_schedule (L_c%16 in 0..15, 0 dupes, exact 3-tap preroll)", flush=True)

    # ---- Suite 2: Pure Block-16 Top-K allocation (NO ZeroTile!) ----
    ts_list = [np.array([10.0, 9.0, 0.1, 0.1]), np.array([0.05, 0.05, 0.05, 0.05])]
    sels = allocate_block16_topk(ts_list, [64, 64], keep_ratio=0.25, w_head=4, w_tail=4)
    assert len(sels) == 2
    assert set(sels[0][:4]) == {0, 1, 2, 3} and set(sels[0][-4:]) == {60, 61, 62, 63}
    assert set(sels[1][:4]) == {0, 1, 2, 3} and set(sels[1][-4:]) == {60, 61, 62, 63}
    assert sum(len(s) for s in sels) == 32  # exact 25% of 128
    print("  [2/13] PASS: Pure Block-16 Top-K (w_head=4, w_tail=4, ZERO ZeroTile)", flush=True)

    # ---- Suite 3: Flat ZeroStateCentroidStore (<1.0% KV overhead for Granite-1B, micro, Qwen3.5-4B) ----
    for name, n_blks, n_attn, h_kv, hd, c_start, probes in (
        ("Granite-1B", 64, 4, 4, 128, 0, [15, 25]),
        ("Granite-micro", 64, 4, 8, 128, 0, [15, 25]),
        ("Qwen3.5-4B", 64, 8, 4, 256, 64, [11, 15]),
    ):
        cs = ZeroStateCentroidStore(
            num_blocks=n_blks,
            probe_layers=probes,
            num_kv_heads=h_kv,
            head_dim=hd,
            cent_start_dim=c_start,
            device=torch.device("cpu"),
            num_total_attn_layers=n_attn,
        )
        assert cs.centroid_pct_of_kv < 1.0, f"{name} centroid overhead {cs.centroid_pct_of_kv}%"
        # Verify 4D TRITON_ATTN (B, H, N, 2*hs) update_blocks round-trip!
        fake_kv_4d = torch.randn((n_blks, h_kv, 16, 2 * hd), dtype=torch.float16)
        class _FakeAttn:
            kv_cache = fake_kv_4d
        cs.update_blocks({probes[0]: _FakeAttn(), probes[1]: _FakeAttn()}, torch.tensor([1, 5, 12]))
        cq, sc = cs.gather(probes[0], torch.tensor([1, 5, 12]))
        ref_mean = fake_kv_4d[torch.tensor([1, 5, 12]), :, :, c_start:hd].float().mean(dim=2)
        recon = cq.float() * sc.float()
        assert (recon - ref_mean).abs().max().item() < 0.05
    print("  [3/13] PASS: Flat ZeroStateCentroidStore (<1.0% KV on Granite-1B/micro/Qwen3.5-4B + 4D KV views)", flush=True)

    # ---- Suite 4: Mock GraniteMamba2Bridge (SD & DS conv_state, 4D KV, dt=-100 bit-exact preroll freeze!) ----
    L_t, H_m, P_m, G_m, N_m = 20, 4, 8, 2, 16
    x_m = torch.randn((L_t, H_m, P_m))
    dt_m = torch.randn((L_t, H_m))
    A_m = -torch.exp(torch.randn((H_m,)))  # pre-exponentiated negative A as in vLLM MambaMixer2!
    B_m = torch.randn((L_t, G_m, N_m))
    C_m = torch.randn((L_t, G_m, N_m))
    D_m = torch.randn((H_m,))
    dt_bias_m = torch.randn((H_m,)) * 0.5
    wm_m = torch.tensor([1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.float32)

    # Compare dt=-100.0 + softplus(dt + dt_bias) against explicit dt_eff = softplus(dt + dt_bias) * wmask!
    y_neg100, S_neg100 = _pytorch_mamba2_ssd_ref(x_m, dt_m, A_m, B_m, C_m, D_m, dt_bias_m, wmask=wm_m, dt_softplus=True)
    dt_explicit = F.softplus(dt_m + dt_bias_m.unsqueeze(0)) * wm_m.unsqueeze(-1)
    y_exp, S_exp = _pytorch_mamba2_ssd_ref(x_m, dt_explicit, A_m, B_m, C_m, D_m, dt_bias_m, wmask=None, dt_softplus=False)
    assert (S_neg100 - S_exp).abs().max().item() < 1e-6, f"Mamba2 dt=-100 state diff {(S_neg100 - S_exp).abs().max()}"
    assert (y_neg100 - y_exp).abs().max().item() < 1e-6, f"Mamba2 dt=-100 y diff {(y_neg100 - y_exp).abs().max()}"

    # Verify both SD (num_slots, k-1, dim) and DS (num_slots, dim, k-1) conv_state views mutate backing storage!
    for is_df in (False, True):
        shape = (4, 32, 3) if is_df else (4, 3, 32)
        buf = torch.zeros(shape)
        class _FakeRec:
            kv_cache = (buf, torch.zeros((4, H_m, P_m, N_m)))
        v = _get_conv_state_view(_FakeRec(), lambda df=is_df: df)
        assert v.shape == (4, 32, 3)
        val = torch.arange(96, dtype=torch.float32).view(32, 3)
        v[2].copy_(val)
        check = buf[2] if is_df else buf[2].transpose(-1, -2)
        assert torch.allclose(check, val)
    # R4-B1: Verify multi-span has_init=True reads donor conv_state, writes final span tail to dst_slot >= 1,
    # never touches slot 0 (NULL_BLOCK_ID), and never mutates donor slot!
    buf_sd = torch.zeros((5, 3, 12))
    donor_c = torch.arange(36, dtype=torch.float32).view(12, 3) + 1.0
    buf_sd[1].copy_(donor_c.transpose(-1, -2))
    slot0_before = buf_sd[0].clone()
    donor_before = buf_sd[1].clone()
    conv_v = _get_conv_state_view(type("_M", (), {"kv_cache": (buf_sd, None)})(), lambda: False)
    w_conv = torch.ones((12, 1, 4))
    b_conv = torch.zeros((12,))
    hbc_ms = torch.randn((15, 12))
    qsl_ms = [0, 5, 10, 15]
    # Simulate exact 3-span PyTorch fallback path writing dst_slot=4 with use_init_from_slot=1
    outs_ms = []
    for si in range(3):
        s0, s1 = qsl_ms[si], qsl_ms[si + 1]
        seg = hbc_ms[s0:s1].transpose(0, 1).unsqueeze(0)
        cin = torch.cat([conv_v[1].unsqueeze(0), seg], dim=-1) if si == 0 else F.pad(seg, (3, 0))
        outs_ms.append(F.silu(F.conv1d(cin, w_conv, b_conv, padding=0, groups=12))[0].transpose(0, 1))
        if si == 2:
            conv_v[4].copy_(cin[0, :, -3:])
    assert torch.equal(buf_sd[0], slot0_before), "R4-B1 regression: slot 0 (NULL_BLOCK_ID) mutated!"
    assert torch.equal(buf_sd[1], donor_before), "R4-B1 regression: donor slot 1 mutated!"
    assert torch.allclose(conv_v[4], hbc_ms[-3:].transpose(0, 1)), "R4-B1 regression: final span tail wrong!"
    print("  [4/13] PASS: GraniteMamba2Bridge (SD/DS + R4-B1 multi-span non-zero scratch + dt=-100 <1e-6)", flush=True)

    # ---- Suite 5: Mock Qwen35GDNBridge (g*wmask, beta*wmask freeze + NeoX RoPE delta + singular has_initial_state) ----
    q_g = F.normalize(torch.randn((L_t, 4, 16)), dim=-1)
    k_g = F.normalize(torch.randn((L_t, 4, 16)), dim=-1)
    v_g = torch.randn((L_t, 4, 16))
    g_g = -torch.rand((L_t, 4)) * 0.5
    b_g = torch.sigmoid(torch.randn((L_t, 4)))
    # Run ONLY payload tokens vs packed tokens with preroll masked -> MUST match to 0.0 / <1e-6!
    pay_idx = wm_m.bool()
    _, S_gdn_packed = _pytorch_gdn_ref(q_g, k_g, v_g, g_g, b_g, wmask=wm_m)
    _, S_gdn_pay_only = _pytorch_gdn_ref(q_g[pay_idx], k_g[pay_idx], v_g[pay_idx], g_g[pay_idx], b_g[pay_idx], wmask=None)
    assert (S_gdn_packed - S_gdn_pay_only).abs().max().item() < 1e-6, "GDN preroll freeze mismatch!"

    # Verify NeoX partial-RoPE delta equivariance: R(p2) == R(p2 - p1) @ R(p1) AND NoPE dims [64:256] unchanged!
    k_base = torch.randn((12, 4, 256))
    k_p1 = apply_rope_delta_neox(k_base, pos_delta=17, rotary_dim=64)
    k_p2_direct = apply_rope_delta_neox(k_base, pos_delta=53, rotary_dim=64)
    k_p2_shifted = apply_rope_delta_neox(k_p1, pos_delta=53 - 17, rotary_dim=64)
    assert (k_p2_direct - k_p2_shifted).abs().max().item() < 1e-5, "RoPE delta equivariance failed!"
    assert torch.equal(k_base[..., 64:], k_p2_shifted[..., 64:]), "NoPE dims were mutated!"

    # R4-B3: Verify exact RoPE linearity on block-16 centroids: R(delta) * mean(k) == mean(R(delta) * k)!
    k_tile = torch.randn((16, 4, 128))
    k_tile_shifted = apply_rope_delta_neox(k_tile, pos_delta=912, rotary_dim=128)
    mean_of_shifted = k_tile_shifted.mean(dim=0)
    shifted_of_mean = apply_rope_delta_neox(k_tile.mean(dim=0), pos_delta=912, rotary_dim=128)
    assert (mean_of_shifted - shifted_of_mean).abs().max().item() < 1e-5, "R4-B3 RoPE centroid linearity failed!"

    # Verify GDN singular `has_initial_state` & `prefill_has_initial_state` cold guard!
    _COLD_SLOTS.clear()
    _COLD_SLOTS.add(7)
    class _MockGDNMeta:
        def __init__(self):
            self.prefill_has_initial_state = torch.tensor([True, True])
            self.prefill_state_indices = torch.tensor([7, 8])  # 7=cold, 8=recovered!
            self.has_initial_state = torch.tensor([True, True])
            self.non_spec_state_indices_tensor = torch.tensor([7, 8])
    gm = _apply_mamba_cold_guard(None, _MockGDNMeta())
    assert (not bool(gm.prefill_has_initial_state[0].item())) and bool(gm.prefill_has_initial_state[1].item())
    assert (not bool(gm.has_initial_state[0].item())) and bool(gm.has_initial_state[1].item())
    assert 7 not in _COLD_SLOTS
    print("  [5/13] PASS: Qwen35GDNBridge (g*wm/beta*wm <1e-6 + RoPE delta <1e-5 + GDN cold guard)", flush=True)

    # ---- Suite 6: Mock KVCacheManager zero-leak private RAG (success + OOM rollback + 0 prefix-hash pollution!) ----
    os.environ["VLLM_ZERO_STATE"] = "1"
    os.environ["VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS"] = "1"
    try:
        store = get_global_chunk_store()
        store.clear()
        c0_toks = tuple(range(100, 148))  # 48 tokens
        c1_toks = tuple(range(200, 248))  # 48 tokens
        store.register_entry(CompiledChunkEntry(_hash_tokens(c0_toks), c0_toks, 48, {}, {}))
        store.register_entry(CompiledChunkEntry(_hash_tokens(c1_toks), c1_toks, 48, {}, {}))

        class _MockReq:
            def __init__(self, rid, toks):
                self.request_id = rid
                self.prompt_token_ids = list(toks)
                self.num_tokens = len(toks)

        class _MockFAM:
            def __init__(self):
                self.cached_reqs: List[str] = []
                self.num_cached_block: Dict[str, int] = {}
                self.req_to_blocks: Dict[str, List[int]] = {}
            def cache_blocks(self, req, *a, **kw):
                self.cached_reqs.append(req.request_id)
                blks = self.req_to_blocks.setdefault(req.request_id, [101, 102])
                self.num_cached_block[req.request_id] = len(blks)
            def cache_blocks_on_free(self, req, *a, **kw):
                self.cached_reqs.append(req.request_id)

        class _MockKCM:
            def __init__(self, free_blocks: int):
                self.free_blocks = free_blocks
                self.req_blks: Dict[str, int] = {}
                self.fam = _MockFAM()
                self.last_delay_flag = False
                self.last_ext_toks = 0
            def new_step_starts(self):
                pass
            def get_computed_blocks(self, req, max_len=None):
                return ([], 0, 0)
            def allocate_slots(
                self, req, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None,
                num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False, **kw
            ):
                need = (num_external_computed_tokens + num_new_tokens + 15) // 16
                if need > self.free_blocks:
                    return None
                self.free_blocks -= need
                self.req_blks[req.request_id] = self.req_blks.get(req.request_id, 0) + need
                self.last_delay_flag = delay_cache_blocks
                self.last_ext_toks = num_external_computed_tokens
                if not delay_cache_blocks:
                    self.fam.cache_blocks(req)
                return ["ok"]
            def free(self, req):
                self.fam.cache_blocks_on_free(req)
                self.free_blocks += self.req_blks.pop(req.request_id, 0)

        _patch_kv_cache_manager_for_rag(_MockKCM, _MockFAM)
        ZEROSTATE_TELEMETRY["rag_private_allocs"] = 0
        ZEROSTATE_TELEMETRY["rag_private_frees"] = 0
        ZEROSTATE_TELEMETRY["rag_private_oom_rollbacks"] = 0
        ZEROSTATE_TELEMETRY["same_step_prefix_deferrals"] = 0
        _NEWLY_CACHED_ATTN_BLOCK_IDS.clear()

        prompt_rag = list(range(10, 26)) + list(c1_toks) + list(c0_toks) + list(range(500, 520))  # 16 + 48 + 48 + 20 = 132 -> C_rag=112
        # Case A: OOM rollback (only 4 free blocks, needs 8) -> MUST leak 0 blocks!
        kcm_oom = _MockKCM(free_blocks=4)
        req_oom = _MockReq("rag_oom", prompt_rag)
        _, c_hit_oom, _ = kcm_oom.get_computed_blocks(req_oom)
        assert c_hit_oom == 112 and kcm_oom.free_blocks == 4  # get_computed_blocks allocated ZERO blocks!
        assert kcm_oom.allocate_slots(req_oom, num_new_tokens=20, num_new_computed_tokens=c_hit_oom) is None
        assert kcm_oom.free_blocks == 4 and "rag_oom" not in _PRIVATE_RAG_REQS and ZEROSTATE_TELEMETRY["rag_private_oom_rollbacks"] == 1

        # Case B: Success + decode step + free -> 0 leaks, 0 prefix-hash pollution!
        kcm_ok = _MockKCM(free_blocks=20)
        req_ok = _MockReq("rag_ok", prompt_rag)
        _, c_hit, _ = kcm_ok.get_computed_blocks(req_ok)
        assert c_hit == 112
        assert kcm_ok.allocate_slots(req_ok, num_new_tokens=20, num_new_computed_tokens=c_hit) == ["ok"]
        assert kcm_ok.last_ext_toks == 112 and kcm_ok.last_delay_flag is True
        # Subsequent decode step MUST also force delay_cache_blocks=True!
        assert kcm_ok.allocate_slots(req_ok, num_new_tokens=1, delay_cache_blocks=False) == ["ok"]
        assert kcm_ok.last_delay_flag is True
        kcm_ok.free(req_ok)
        assert kcm_ok.free_blocks == 20, f"Block leak! {kcm_ok.free_blocks} != 20"
        assert kcm_ok.fam.cached_reqs == [], f"Private RAG polluted prefix cache! {kcm_ok.fam.cached_reqs}"
        assert get_zerostate_telemetry()["rag_leak_check"] is True

        # Case C (R4-B4): Same-step prefix admission barrier!
        # r0 caches blocks [101, 102] in step t -> r1 hitting [101, 102] in step t MUST defer (return None)
        # until new_step_starts() clears the barrier at step t+1!
        class _FakeBlk:
            def __init__(self, bid): self.block_id = bid
        kcm_ss = _MockKCM(free_blocks=20)
        kcm_ss.new_step_starts()
        r0_ss = _MockReq("r0_cold", list(range(1, 33)))
        r1_ss = _MockReq("r1_hit", list(range(1, 33)))
        assert kcm_ss.allocate_slots(r0_ss, num_new_tokens=32, delay_cache_blocks=False) == ["ok"]
        assert 101 in _NEWLY_CACHED_ATTN_BLOCK_IDS and 102 in _NEWLY_CACHED_ATTN_BLOCK_IDS
        assert kcm_ss.allocate_slots(r1_ss, num_new_tokens=16, num_new_computed_tokens=32, new_computed_blocks=([_FakeBlk(101), _FakeBlk(102)], [])) is None
        assert ZEROSTATE_TELEMETRY["same_step_prefix_deferrals"] == 1
        kcm_ss.new_step_starts()
        assert len(_NEWLY_CACHED_ATTN_BLOCK_IDS) == 0
        assert kcm_ss.allocate_slots(r1_ss, num_new_tokens=16, num_new_computed_tokens=32, new_computed_blocks=([_FakeBlk(101), _FakeBlk(102)], [])) == ["ok"]
        store.clear()
    finally:
        _NEWLY_CACHED_ATTN_BLOCK_IDS.clear()
        os.environ.pop("VLLM_ZERO_STATE", None)
        os.environ.pop("VLLM_ZERO_STATE_ENABLE_RAG_CHUNKS", None)
    print("  [6/13] PASS: KVCacheManager zero-leak private RAG + R4-B4 same-step prefix barrier", flush=True)

    # ---- Suite 7: Hardware break-even C* dispatch + pkg install + hygiene check ----
    os.environ["VLLM_ZERO_STATE"] = "1"
    os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = "384"
    c1 = ZeroStateFusedConfig.from_env()
    assert c1.enabled and c1.short_full_threshold_tokens == 384
    assert (240 <= c1.short_full_threshold_tokens) and (2688 > c1.short_full_threshold_tokens)
    os.environ["VLLM_ZERO_STATE_SHORT_FULL_THRESH"] = "0"
    c2 = ZeroStateFusedConfig.from_env()
    assert c2.short_full_threshold_tokens == 0 and (240 > c2.short_full_threshold_tokens)
    os.environ.pop("VLLM_ZERO_STATE", None)
    os.environ.pop("VLLM_ZERO_STATE_SHORT_FULL_THRESH", None)

    with tempfile.TemporaryDirectory() as td:
        mpkg = Path(td)
        (mpkg / "vllm").mkdir(parents=True)
        (mpkg / "vllm" / "__init__.py").write_text("__version__ = '0.35.0'\n", encoding="utf-8")
        info = install_zerostate_fused_into_pkg(mpkg)
        assert (mpkg / "vllm/v1/core/zerostate_v1_fused.py").exists()
        assert ZEROSTATE_FUSED_INIT_MARKER in (mpkg / "vllm/__init__.py").read_text(encoding="utf-8")

    src_text = Path(__file__).read_text(encoding="utf-8")
    assert ("KG" + "AT_") not in src_text
    assert ("object." + "__setattr__") not in src_text
    print(
        f"  [7/13] PASS: C* break-even dispatch + pkg installer (module_loc={info['module_loc']}) + 0 forbidden patterns",
        flush=True,
    )

    # ---- Suite 8: allocate_block16_stratified_dilated (exact 15% budget, uniform 256-tok windows, sink excl, right-dilation) ----
    L_le = 2736
    n_b_le = L_le // 16  # 171 blocks
    rng_s8 = np.random.default_rng(1234)
    sc_s8 = rng_s8.uniform(0.1, 0.5, size=(n_b_le,))
    sc_s8[0] = 0.0  # Sink Block 0 excluded from centroid softmax
    sc_s8[120] = 10.0  # #1 global peak (inside window [112..128), selected in Step 1!)
    sc_s8[75] = 8.5  # #2 global peak (inside window [64..80), selected in Step 1!)
    sc_s8[121] = 0.11  # Low score right-neighbor of #1 peak -> MUST still be selected via straddle-safe dilation!
    sc_s8[76] = 0.11  # Low score right-neighbor of #2 peak -> MUST still be selected via straddle-safe dilation!
    sel_s8 = allocate_block16_stratified_dilated(sc_s8, L_le, keep_ratio=0.15, w_head=4, w_tail=4, window_blks=16)
    expected_b_tot = int(round(0.15 * L_le))
    assert len(sel_s8) == expected_b_tot, f"Budget mismatch: {len(sel_s8)} != {expected_b_tot}"
    assert sel_s8 == sorted(set(sel_s8)), "Selected positions must be strictly sorted & unique!"
    sel_s8_set = set(sel_s8)
    assert {0, 1, 2, 3}.issubset(sel_s8_set) and set(range(L_le - 4, L_le)).issubset(sel_s8_set)
    # Sink Block 0 interior [4..15] must NOT be selected when sal[0] == 0.0
    assert not any(p in sel_s8_set for p in range(4, 16)), "Sink Block 0 interior leaked into selection!"
    # Uniform coverage: EVERY 16-block (256-tok) window must have >= 1 full 16-token block selected!
    for w0 in range(0, n_b_le, 16):
        w1 = min(n_b_le, w0 + 16)
        has_full = any(all(p in sel_s8_set for p in range(b * 16, min(L_le, (b + 1) * 16))) for b in range(w0, w1))
        assert has_full, f"256-tok window [{w0}..{w1}) has no full block selected!"
    # Straddle-safe 1-block right-dilation around #1 and #2 peaks even though both were picked in Step 1!
    for pk in (120, 75):
        assert all(p in sel_s8_set for p in range(pk * 16, (pk + 1) * 16)), f"Peak block {pk} missing!"
        assert all(p in sel_s8_set for p in range((pk + 1) * 16, (pk + 2) * 16)), f"Right-dilated block {pk + 1} missing!"
    # Also verify sink-excluded centroid scoring keeps sal[0]==0 even if block 0 has 100x norm!
    q_s8 = torch.randn((1, 8, 4, 32))
    cq_s8 = torch.randint(-127, 127, (10, 4, 32), dtype=torch.int8)
    cs_s8 = torch.ones((10, 4, 1), dtype=torch.float16)
    cs_s8[0] = 100.0  # Huge sink block
    sal_s8 = torch.zeros((10,), dtype=torch.float32)
    sal_s8[1:] = score_int8_tile_centroids(q_s8, cq_s8[1:], cs_s8[1:], n_rep=2, scale=32**-0.5)
    assert float(sal_s8[0].item()) == 0.0 and float(sal_s8[1:].mean().item()) > 0.5
    print("  [8/13] PASS: allocate_block16_stratified_dilated (exact 15% = 410 tok, 11/11 windows, sink excl, right-dilation)", flush=True)

    # ---- Suite 9: Pure-Python build_mamba_stage_plan exact parity vs reference compute_varlen_chunk_metadata ----
    def _ref_varlen_meta(qsl_list: Sequence[int], chunk_size: int) -> Tuple[List[int], List[int], List[int]]:
        starts, ends = qsl_list[:-1], qsl_list[1:]
        clens, sidx, lci = [], [], [-1] * len(starts)
        for bi, (s, e) in enumerate(zip(starts, ends)):
            if e <= s:
                continue
            pos = s
            while pos < e:
                room = chunk_size - (pos % chunk_size)
                take = min(room, e - pos)
                clens.append(take)
                sidx.append(bi)
                lci[bi] = len(clens) - 1
                pos += take
        cu = [0]
        for c in clens:
            cu.append(cu[-1] + c)
        return cu, lci, sidx

    for seq_lens_case, slots_case, span_case in (
        ([128], [2], None),
        ([256], [3], None),
        ([257], [4], None),
        ([2736], [5], None),
        ([450], [6], [0, 20, 95, 210, 450]),
        ([192, 240, 256, 300], [1, 2, 3, 4], None),
        ([64, 96, 80], [5, 6, 7], None),
        ([255, 2, 513], [2, 3, 4], None),
    ):
        plan_t = build_mamba_stage_plan(
            seq_lens_case,
            slots_case,
            chunk_size=256,
            device=torch.device("cpu"),
            span_cu_cpu=span_case,
            use_init_from_slot=(1 if span_case is not None else None),
            conv_dim=32,
            k_conv=4,
            conv_dtype=torch.float32,
            ssm_out_dim=32,
            ssm_out_dtype=torch.float32,
        )
        qsl_exp = [0]
        for x in seq_lens_case:
            qsl_exp.append(qsl_exp[-1] + x)
        cu_ref, lci_ref, sidx_ref = _ref_varlen_meta(qsl_exp, 256)
        assert plan_t.cu_chunk.tolist() == cu_ref, f"cu_chunk mismatch for {seq_lens_case}: {plan_t.cu_chunk.tolist()} != {cu_ref}"
        assert plan_t.last_chunk.tolist() == lci_ref, f"last_chunk mismatch for {seq_lens_case}"
        assert plan_t.seq_idx.tolist() == sidx_ref, f"seq_idx mismatch for {seq_lens_case}"
        assert plan_t.qsl_ssm.tolist() == qsl_exp
        assert plan_t.fin_idx.tolist() == slots_case
        assert plan_t.conv_metadata is not None and 8 in plan_t.conv_metadata.nums_dict
        if span_case is not None:
            assert plan_t.is_multi_span and plan_t.qsl_conv.tolist() == span_case
            assert plan_t.tmp_conv is not None and tuple(plan_t.tmp_conv.shape) == (len(span_case) - 1, 32, 3)
        else:
            assert (not plan_t.is_multi_span) and plan_t.qsl_conv.tolist() == qsl_exp
            assert plan_t.c_idx.tolist() == slots_case
    print("  [9/13] PASS: build_mamba_stage_plan exact parity vs compute_varlen_chunk_metadata (single/multi-span/batched)", flush=True)

    # ---- Suite 10: Batched _recover_short_dense_exact_batch exact parity vs sequential (B=2 and B=3, diff lengths!) ----
    torch.manual_seed(77)
    D_h, H_q_m, H_kv_m, HD_m = 32, 4, 2, 8
    N_m_h, P_m_h, G_m_h, S_m_h, K_c_m = 4, 8, 2, 8, 4
    C_dim_m = N_m_h * P_m_h + 2 * G_m_h * S_m_h  # 32 + 32 = 64
    N_slots_m, N_blks_m = 10, 32

    class _MockRMSNorm(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(d))
        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

    class _MockMambaNorm(torch.nn.Module):
        def forward(self, x, gate):
            return F.silu(gate) * x

    class _MockMambaMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.intermediate_size = N_m_h * P_m_h
            self.conv_dim = C_dim_m
            self.num_heads = N_m_h
            self.n_groups = G_m_h
            self.head_dim = P_m_h
            self.ssm_state_size = S_m_h
            self.conv_kernel_size = K_c_m
            self.activation = "silu"
            self.in_proj = torch.nn.Linear(D_h, self.intermediate_size + C_dim_m + N_m_h, bias=False)
            self.conv1d = torch.nn.Conv1d(C_dim_m, C_dim_m, K_c_m, groups=C_dim_m, bias=True)
            self.A = -torch.exp(torch.randn(N_m_h) * 0.3)
            self.D = torch.randn(N_m_h) * 0.1
            self.dt_bias = torch.randn(N_m_h) * 0.1
            self.norm = _MockMambaNorm()
            self.out_proj = torch.nn.Linear(self.intermediate_size, D_h, bias=False)
            self.kv_cache = (
                torch.zeros((N_slots_m, K_c_m - 1, C_dim_m), dtype=torch.float32),
                torch.zeros((N_slots_m, N_m_h, P_m_h, S_m_h), dtype=torch.float32),
            )
        def split_hidden_states_B_C_fn(self, hbc):
            return torch.split(hbc, [self.intermediate_size, G_m_h * S_m_h, G_m_h * S_m_h], dim=-1)

    class _MockAttnCore:
        def __init__(self):
            self.kv_cache = torch.randn((N_blks_m, H_kv_m, 16, 2 * HD_m), dtype=torch.float32) * 0.2

    class _MockSelfAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = H_q_m
            self.num_key_value_heads = H_kv_m
            self.head_dim = HD_m
            self.scaling = HD_m ** -0.5
            self.qkv_proj = torch.nn.Linear(D_h, H_q_m * HD_m + 2 * H_kv_m * HD_m, bias=False)
            self.o_proj = torch.nn.Linear(H_q_m * HD_m, D_h, bias=False)
            self.attn = _MockAttnCore()

    class _MockLayer(torch.nn.Module):
        def __init__(self, is_mamba: bool):
            super().__init__()
            self.input_layernorm = _MockRMSNorm(D_h)
            self.post_attention_layernorm = _MockRMSNorm(D_h)
            self.residual_multiplier = 1.0
            self.shared_mlp = torch.nn.Sequential(torch.nn.Linear(D_h, D_h, bias=False), torch.nn.SiLU(), torch.nn.Linear(D_h, D_h, bias=False))
            if is_mamba:
                self.mamba = _MockMambaMod()
            else:
                self.self_attn = _MockSelfAttn()

    class _MockInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(1000, D_h)
            self.layers = torch.nn.ModuleList([_MockLayer(True), _MockLayer(False), _MockLayer(True), _MockLayer(False)])
            self.norm = _MockRMSNorm(D_h)

    class _MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _MockInner()

    mock_mdl = _MockModel()
    mock_toks = np.random.default_rng(99).integers(0, 1000, size=(3, 128), dtype=np.int64)
    class _MockATI:
        np = mock_toks
    class _MockReqStates:
        all_token_ids = _MockATI()
    class _MockRunner:
        model = mock_mdl
        vllm_config = None
        device = torch.device("cpu")
        req_states = _MockReqStates()
    class _MockKVCfg:
        kv_cache_groups = []
        num_blocks = N_blks_m

    eng_s10 = ZeroStateFusedRecoveryEngine(
        _MockRunner(), _MockKVCfg(), ZeroStateFusedConfig(enabled=True, record_timing=True)
    )
    req_specs_s10 = [
        ("r0", 0, 64, torch.tensor([1, 2, 3, 4], dtype=torch.int32)),
        ("r1", 1, 96, torch.tensor([5, 6, 7, 8, 9, 10], dtype=torch.int32)),
        ("r2", 2, 80, torch.tensor([11, 12, 13, 14, 15], dtype=torch.int32)),
    ]
    # Run sequential into slots 1, 2, 3
    for i_r, (rid, ridx, clen, blks) in enumerate(req_specs_s10):
        eng_s10._recover_short_dense_exact(ridx, clen, blks, slot_idx=1 + i_r, req_id=rid)
    ref_conv = {li: mock_mdl.model.layers[li].mamba.kv_cache[0][1:4].clone() for li in (0, 2)}
    ref_ssm = {li: mock_mdl.model.layers[li].mamba.kv_cache[1][1:4].clone() for li in (0, 2)}
    slot0_conv_before = {li: mock_mdl.model.layers[li].mamba.kv_cache[0][0].clone() for li in (0, 2)}
    slot0_ssm_before = {li: mock_mdl.model.layers[li].mamba.kv_cache[1][0].clone() for li in (0, 2)}

    # Run batched B=2 into slots 4, 5 AND batched B=3 into slots 6, 7, 8
    b2_items = [(rid, ridx, clen, blks, 4 + i_r) for i_r, (rid, ridx, clen, blks) in enumerate(req_specs_s10[:2])]
    b3_items = [(rid, ridx, clen, blks, 6 + i_r) for i_r, (rid, ridx, clen, blks) in enumerate(req_specs_s10)]
    eng_s10._recover_short_dense_exact_batch(b2_items)
    eng_s10._recover_short_dense_exact_batch(b3_items)

    max_err_s10 = 0.0
    for li in (0, 2):
        c_buf, s_buf = mock_mdl.model.layers[li].mamba.kv_cache
        assert torch.equal(c_buf[0], slot0_conv_before[li]) and torch.equal(s_buf[0], slot0_ssm_before[li]), "Slot 0 touched!"
        for bi in range(2):
            max_err_s10 = max(max_err_s10, float((c_buf[4 + bi] - ref_conv[li][bi]).abs().max().item()))
            max_err_s10 = max(max_err_s10, float((s_buf[4 + bi] - ref_ssm[li][bi]).abs().max().item()))
        for bi in range(3):
            max_err_s10 = max(max_err_s10, float((c_buf[6 + bi] - ref_conv[li][bi]).abs().max().item()))
            max_err_s10 = max(max_err_s10, float((s_buf[6 + bi] - ref_ssm[li][bi]).abs().max().item()))
    assert max_err_s10 < 1e-5, f"Batched short_dense_exact parity failed: max_err={max_err_s10}"
    print(f"  [10/13] PASS: Batched _recover_short_dense_exact_batch (B=2 & B=3, max_abs_err={max_err_s10:.2e} < 1e-5)", flush=True)

    # ---- Suite 11: Sync-free update_blocks (duplicates + block 0 + OOB clamp) + Deferred timing flush ----
    upd_src = inspect.getsource(ZeroStateCentroidStore.update_blocks)
    for forbidden_sync in ("torch.unique", ".item()", ".cpu()", "bids[valid]"):
        assert forbidden_sync not in upd_src, f"Sync primitive `{forbidden_sync}` found in update_blocks!"
    cs11 = ZeroStateCentroidStore(
        num_blocks=32, probe_layers=[15, 25], num_kv_heads=4, head_dim=64, device=torch.device("cpu")
    )
    kv11 = torch.randn((32, 4, 16, 128), dtype=torch.float16)
    class _FA11:
        kv_cache = kv11
    cs11.update_blocks({15: _FA11(), 25: _FA11()}, torch.tensor([0, 5, 5, 12, 9999, -3]))
    cq11, sc11 = cs11.gather(15, torch.tensor([5, 12]))
    ref11 = kv11[torch.tensor([5, 12]), :, :, :64].float().mean(dim=2)
    assert ((cq11.float() * sc11.float()) - ref11).abs().max().item() < 0.05

    reset_zerostate_timing()
    rec11 = {"req_id": "t11", "path": "long_exact_sparse", "stage1_ms": 0.0, "int8_probe_ms": 0.0, "total_recovery_ms": 0.0}
    ZEROSTATE_TELEMETRY["timing_records"].append(rec11)
    t_a = _begin_timing(True, torch.device("cpu"))
    time.sleep(0.002)
    _end_timing("stage1_ms", t_a, torch.device("cpu"), rec_list=[rec11], add_to_total_recovery=True)
    t_b = _begin_timing(True, torch.device("cpu"))
    time.sleep(0.002)
    _end_timing("int8_probe_ms", t_b, torch.device("cpu"), rec_list=[rec11], add_to_total_recovery=True)
    t_c = _begin_timing(True, torch.device("cpu"))
    time.sleep(0.001)
    _end_timing("centroid_update_ms", t_c, torch.device("cpu"), rec_list=None, add_to_total_recovery=False)
    assert len(_PENDING_TIMING_EVENTS) == 3
    tel11 = get_zerostate_telemetry()
    assert len(_PENDING_TIMING_EVENTS) == 0
    tots11 = tel11["timing_totals_ms"]
    assert tots11["stage1_ms"] > 0.0 and tots11["int8_probe_ms"] > 0.0 and tots11["centroid_update_ms"] > 0.0
    assert abs(tots11["total_recovery_ms"] - (tots11["stage1_ms"] + tots11["int8_probe_ms"])) < 1e-3
    tel11_again = get_zerostate_telemetry()
    assert tel11_again["timing_totals_ms"] == tots11, "get_zerostate_telemetry must be idempotent!"
    reset_zerostate_timing()
    print("  [11/13] PASS: Sync-free update_blocks (0 sync primitives, dup/0/OOB safe) + deferred timing flush", flush=True)

    # ---- Suite 12: Warm-L5 Exact-KV MaxPool needle superiority vs mean centroid + allocate_block16_topk_dilated ----
    torch.manual_seed(120)
    n_blks_12, bs_12, hq_12, hkv_12, hd_12 = 16, 16, 8, 4, 32
    u_dir = F.normalize(torch.randn((hkv_12, hd_12)), dim=-1)
    k_12 = torch.randn((n_blks_12 * bs_12, hkv_12, hd_12)) * 0.05
    # Block 0: massive BOS/system attention sink (50x norm) -> MUST be strictly zeroed by exclude_sink_blocks=1!
    k_12[:bs_12] = 50.0 * u_dir.unsqueeze(0)
    # Block 3: broad low-contrast distractor (mean = +0.5 * u_dir across all 16 tokens)
    k_12[3 * bs_12 : 4 * bs_12] = 0.5 * u_dir.unsqueeze(0)
    # Block 10: sharp 1-token needle (+5.0 * u_dir) inside 15 anti-aligned background tokens (-0.3 * u_dir)
    # Block mean is only (5.0 - 4.5)/16 = +0.031 * u_dir (diluted 16x below distractor Block 3!)
    k_12[10 * bs_12 : 11 * bs_12] = -0.3 * u_dir.unsqueeze(0)
    k_12[10 * bs_12 + 7] = 5.0 * u_dir
    q_12 = (2.5 * u_dir).repeat_interleave(hq_12 // hkv_12, dim=0).unsqueeze(1).expand(hq_12, 4, hd_12).unsqueeze(0).contiguous()
    sc_12 = hd_12 ** -0.5

    sal_max_12 = score_exact_kv_blocks_pool(q_12, k_12, n_rep=2, scale=sc_12, block_size=16, exclude_sink_blocks=1, pool="max")
    sal_sum_12 = score_exact_kv_blocks_pool(q_12, k_12, n_rep=2, scale=sc_12, block_size=16, exclude_sink_blocks=1, pool="sum")
    cq_12, cs_12 = ZeroStateCentroidStore.quantize_keys_to_tiles(k_12.view(n_blks_12, bs_12, hkv_12, hd_12))
    sal_cent_12 = score_int8_tile_centroids(q_12, cq_12[1:], cs_12[1:], n_rep=2, scale=sc_12)
    assert sal_max_12.shape == (n_blks_12,) and float(sal_max_12[0].item()) == 0.0, "Sink block 0 not excluded!"
    assert int(sal_max_12.argmax().item()) == 10, f"Exact-KV MaxPool missed needle block 10: got {int(sal_max_12.argmax())}"
    assert int(sal_sum_12.argmax().item()) == 10 and float(sal_sum_12[0].item()) == 0.0
    assert int(sal_cent_12.argmax().item()) + 1 == 3, "Expected mean centroid to be diluted by 16x averaging!"
    assert float(sal_max_12[10].item()) > 3.0 * float(sal_max_12[3].item()), "Exact-KV MaxPool needle margin too narrow!"
    sal_short_12 = score_exact_kv_blocks_pool(q_12, k_12[:bs_12], n_rep=2, scale=sc_12, block_size=16, exclude_sink_blocks=1)
    assert sal_short_12.shape == (1,) and float(sal_short_12[0].item()) == 0.0

    # allocate_block16_topk_dilated: w_head=32 (Blocks 0..1), exact 15% budget, straddle-safe 1-block right-dilation!
    L_12 = 2736
    n_b_12 = L_12 // 16
    sc_alloc_12 = np.full((n_b_12,), 0.1, dtype=np.float64)
    sc_alloc_12[0] = 0.0
    sc_alloc_12[1] = 0.0
    sc_alloc_12[95] = 12.0
    sc_alloc_12[140] = 9.0
    sc_alloc_12[96] = 0.05  # Low-score right neighbor of peak 95 -> MUST be dilated!
    sc_alloc_12[141] = 0.05  # Low-score right neighbor of peak 140 -> MUST be dilated!
    sel_12 = allocate_block16_topk_dilated(sc_alloc_12, L_12, keep_ratio=0.15, w_head=32, w_tail=4)
    assert len(sel_12) == int(round(0.15 * L_12)) == 410, f"Exact 15% mismatch: {len(sel_12)}"
    assert sel_12 == sorted(set(sel_12)), "Selected positions must be sorted & unique!"
    sel_12_set = set(sel_12)
    assert set(range(0, 32)).issubset(sel_12_set), "w_head=32 system prompt (Blocks 0..1) not fully preserved!"
    assert set(range(L_12 - 4, L_12)).issubset(sel_12_set), "w_tail=4 not preserved!"
    for pk in (95, 140):
        assert all(p in sel_12_set for p in range(pk * 16, (pk + 1) * 16)), f"Peak block {pk} missing!"
        assert all(p in sel_12_set for p in range((pk + 1) * 16, (pk + 2) * 16)), f"Right-dilated block {pk + 1} missing!"
    # Small-L cap check: wh = min(32, max(4, B_tot // 8), L, B_tot)
    sel_12_sm = allocate_block16_topk_dilated(np.ones(4), 64, keep_ratio=0.15, w_head=32, w_tail=4)
    assert len(sel_12_sm) == int(round(0.15 * 64)) == 10
    assert {0, 1, 2, 3}.issubset(set(sel_12_sm)) and {60, 61, 62, 63}.issubset(set(sel_12_sm))
    print(
        f"  [12/13] PASS: score_exact_kv_blocks_pool (needle #10={sal_max_12[10]:.2f} vs distractor #3={sal_max_12[3]:.2f}; "
        f"centroid fooled by #3) + allocate_block16_topk_dilated (w_head=32, exact 410 tok, right-dilation)",
        flush=True,
    )

    # ---- Suite 13: EphemeralCoWBlockArena + build_zerostate_kv_cache_config CoW + bitwise shared-KV immutability + update_blocks CoW guard ----
    global _GLOBAL_RECOVERY_ENGINE
    tel_backup_13 = copy.deepcopy(ZEROSTATE_TELEMETRY)
    prev_global_eng_13 = _GLOBAL_RECOVERY_ENGINE
    prev_mamba_layers_13 = set(_MAMBA_LAYERS)
    try:
        os.environ["VLLM_ZERO_STATE"] = "1"

        # 13a. build_zerostate_kv_cache_config physical CoW sizing + _zs_num_blocks_of + tiny-config guard!
        @dataclass
        class _MockAttnSpec13:
            page_size_bytes: int = 32768
            num_kv_heads: int = 4
            head_size: int = 128

        @dataclass
        class _MockMambaSpec13:
            page_size_bytes: int = 262144
            block_stride_alignment: int = 1

        @dataclass
        class _MockGrp13:
            spec: Any
            layer_names: List[str]

        @dataclass
        class _MockTensor13:
            size: int
            layers: List[str]
            offset: int = 0
            layer_stride: int = 32768 * 2000
            block_stride: int = 32768
            host_resident: bool = False

        @dataclass
        class _MockKVCfg13:
            num_blocks: int
            kv_cache_tensors: List[Any]
            kv_cache_groups: List[Any]
            hash_block_size: int = 16
            cache_hit_alignment_tokens: int = 16

        class _MockSchedCfg13:
            max_num_seqs = 16

        class _MockCacheCfg13:
            block_size = 16
            mamba_block_size = 16
            num_gpu_blocks = 0

        class _MockVCfg13:
            scheduler_config = _MockSchedCfg13()
            cache_config = _MockCacheCfg13()

        a_layers_13 = ["model.layers.5.self_attn.attn", "model.layers.15.self_attn.attn", "model.layers.25.self_attn.attn", "model.layers.35.self_attn.attn"]
        m_layers_13 = [f"model.layers.{i}.mamba" for i in range(40) if i not in (5, 15, 25, 35)]
        m_lc_13 = {ln: _MockMambaSpec13() for ln in m_layers_13}
        m_grps_13 = [_MockGrp13(_MockMambaSpec13(), m_layers_13)]
        a_cfg_13 = _MockKVCfg13(
            num_blocks=2000,
            kv_cache_tensors=[_MockTensor13(size=2000 * 4 * 32768, layers=a_layers_13)],
            kv_cache_groups=[_MockGrp13(_MockAttnSpec13(), a_layers_13)],
        )
        avail_13 = 512 * (1024**2)
        built_13 = build_zerostate_kv_cache_config(_MockVCfg13(), a_cfg_13, m_grps_13, m_lc_13, avail_13)
        cow_13 = int(ZEROSTATE_TELEMETRY["zs_cow_blocks"])
        phys_13 = int(ZEROSTATE_TELEMETRY["zs_phys_attn_blocks"])
        assert cow_13 == min(16 * 40, (2000 - 64) // 4) == 484, f"Unexpected cow_blocks={cow_13}"
        assert phys_13 == built_13.num_blocks + cow_13
        t_a_13, t_m_13 = built_13.kv_cache_tensors[0], built_13.kv_cache_tensors[1]
        assert t_a_13.layer_stride == phys_13 * 32768 and t_a_13.block_stride == 32768
        assert t_m_13.offset == _align_up(phys_13 * 4 * 32768, 4096)
        assert _zs_num_blocks_of(built_13, t_a_13, lambda c, t: c.num_blocks) == phys_13
        assert _zs_num_blocks_of(built_13, t_m_13, lambda c, t: c.num_blocks) == 19

        # Tiny mock config guard (num_blocks=32 -> cow_blocks=0, never fails!)
        a_cfg_tiny = _MockKVCfg13(
            num_blocks=32,
            kv_cache_tensors=[_MockTensor13(size=32 * 4 * 32768, layers=a_layers_13, layer_stride=32 * 32768)],
            kv_cache_groups=[_MockGrp13(_MockAttnSpec13(), a_layers_13)],
        )
        built_tiny = build_zerostate_kv_cache_config(_MockVCfg13(), a_cfg_tiny, m_grps_13, m_lc_13, 256 * (1024**2))
        assert int(ZEROSTATE_TELEMETRY["zs_cow_blocks"]) == 0 and built_tiny.num_blocks == 32

        # 13b. EphemeralCoWBlockArena allocate / fallback / idempotent re-alloc & free
        ZEROSTATE_TELEMETRY["cow_allocs"] = 0
        ZEROSTATE_TELEMETRY["cow_frees"] = 0
        ZEROSTATE_TELEMETRY["cow_fallbacks"] = 0
        arena_13 = EphemeralCoWBlockArena(base_bid=64, num_cow_blocks=10)
        b_a1 = arena_13.allocate("r1", 6)
        assert b_a1 == [64, 65, 66, 67, 68, 69]
        assert arena_13.allocate("r2", 5) is None and ZEROSTATE_TELEMETRY["cow_fallbacks"] == 1
        b_a1_re = arena_13.allocate("r1", 4)
        assert b_a1_re is not None and len(b_a1_re) == 4 and len(arena_13.free_list) == 6
        assert arena_13.free("r1") == 4 and arena_13.free("r1") == 0
        assert len(arena_13.free_list) == 10
        assert ZEROSTATE_TELEMETRY["cow_allocs"] == ZEROSTATE_TELEMETRY["cow_frees"]

        # 13c. End-to-end _recover_long_exact_sparse CoW-15% swap:
        #      shared KV blocks [0..32) stay BITWISE IDENTICAL while BOTH block tables swap hot blocks -> CoW [32..48)!
        torch.manual_seed(1313)
        N_shared_13, N_cow_13 = 32, 16
        N_phys_13 = N_shared_13 + N_cow_13

        class _MockAttnCore13:
            def __init__(self):
                self.kv_cache = torch.randn((N_phys_13, H_kv_m, 16, 2 * HD_m), dtype=torch.float32) * 0.25

        class _MockSelfAttn13(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = H_q_m
                self.num_key_value_heads = H_kv_m
                self.head_dim = HD_m
                self.scaling = HD_m ** -0.5
                self.qkv_proj = torch.nn.Linear(D_h, H_q_m * HD_m + 2 * H_kv_m * HD_m, bias=False)
                self.o_proj = torch.nn.Linear(H_q_m * HD_m, D_h, bias=False)
                self.attn = _MockAttnCore13()

        class _MockLayer13(torch.nn.Module):
            def __init__(self, is_mamba: bool):
                super().__init__()
                self.input_layernorm = _MockRMSNorm(D_h)
                self.post_attention_layernorm = _MockRMSNorm(D_h)
                self.residual_multiplier = 1.0
                self.shared_mlp = torch.nn.Sequential(
                    torch.nn.Linear(D_h, D_h, bias=False), torch.nn.SiLU(), torch.nn.Linear(D_h, D_h, bias=False)
                )
                if is_mamba:
                    self.mamba = _MockMambaMod()
                else:
                    self.self_attn = _MockSelfAttn13()

        class _MockInner13(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(1000, D_h)
                self.layers = torch.nn.ModuleList([_MockLayer13(True), _MockLayer13(False), _MockLayer13(True), _MockLayer13(False)])
                self.norm = _MockRMSNorm(D_h)

        class _MockModel13(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _MockInner13()

        mdl_13 = _MockModel13()
        toks_13 = np.random.default_rng(130).integers(0, 1000, size=(3, 320), dtype=np.int64)

        class _MockStagedBT13:
            def __init__(self, t):
                self.gpu = t

        class _MockBTMgr13:
            def __init__(self, t):
                self.block_tables = [_MockStagedBT13(t)]

        runner_bt_gpu_13 = torch.zeros((4, 24), dtype=torch.int32)
        input_bt_13 = torch.zeros((4, 24), dtype=torch.int32)
        prefix_blks_13 = torch.arange(1, 17, dtype=torch.int32)  # 16 prefix blocks = 256 tokens
        runner_bt_gpu_13[1, :16] = prefix_blks_13
        input_bt_13[0, :16] = prefix_blks_13

        class _MockRunner13:
            model = mdl_13
            vllm_config = None
            device = torch.device("cpu")
            req_states = type("_RS13", (), {"all_token_ids": type("_ATI13", (), {"np": toks_13})()})()
            block_tables = _MockBTMgr13(runner_bt_gpu_13)

        class _MockKVCfgRun13:
            kv_cache_groups = []
            num_blocks = N_shared_13

        ZEROSTATE_TELEMETRY["cow_allocs"] = 0
        ZEROSTATE_TELEMETRY["cow_frees"] = 0
        ZEROSTATE_TELEMETRY["cow_fallbacks"] = 0
        reset_zerostate_timing()
        eng_13 = ZeroStateFusedRecoveryEngine(
            _MockRunner13(), _MockKVCfgRun13(), ZeroStateFusedConfig(enabled=True, record_timing=True)
        )
        _GLOBAL_RECOVERY_ENGINE = eng_13
        assert eng_13.cow_arena.base_bid == N_shared_13 and eng_13.cow_arena.num_cow_blocks == N_cow_13

        shared_snap_13 = {
            li: mdl_13.model.layers[li].self_attn.attn.kv_cache[:N_shared_13].clone() for li in (1, 3)
        }
        rec_13 = eng_13._recover_long_exact_sparse(
            req_idx=1,
            c_len=256,
            prompt_len=288,
            attn_blks=prefix_blks_13,
            slot_idx=2,
            req_id="cow_req_1",
            batch_idx=0,
            attn_bt_ref=input_bt_13,
        )
        n_cow_used = int(rec_13["cow_blocks_used"])
        assert n_cow_used > 0 and n_cow_used <= N_cow_13, f"Expected CoW blocks used, got {n_cow_used}"
        # Shared blocks [0..N_shared_13) across ALL Attention layers MUST be BITWISE IDENTICAL!
        for li in (1, 3):
            assert torch.equal(mdl_13.model.layers[li].self_attn.attn.kv_cache[:N_shared_13], shared_snap_13[li]), (
                f"CoW-15% mutated shared KV block in layer {li}!"
            )
        # Both live block tables MUST have identical CoW swaps at hot blocks and untouched shared IDs elsewhere!
        assert torch.equal(input_bt_13[0, :16], runner_bt_gpu_13[1, :16])
        swapped_mask = input_bt_13[0, :16] >= N_shared_13
        assert int(swapped_mask.sum().item()) == n_cow_used
        assert torch.equal(input_bt_13[0, :16][~swapped_mask], prefix_blks_13[~swapped_mask])
        # Deep Attention layer (li=3) CoW blocks MUST reflect refreshed payload KV (not identical to untouched shared copy)
        first_hot_col = int(torch.nonzero(swapped_mask, as_tuple=False)[0].item())
        cow_bid0 = int(input_bt_13[0, first_hot_col].item())
        sh_bid0 = int(prefix_blks_13[first_hot_col].item())
        assert torch.equal(
            mdl_13.model.layers[1].self_attn.attn.kv_cache[cow_bid0],
            mdl_13.model.layers[1].self_attn.attn.kv_cache[sh_bid0],
        ), "first_attn CoW block should remain exact copy of shared block!"
        assert not torch.equal(
            mdl_13.model.layers[3].self_attn.attn.kv_cache[cow_bid0],
            mdl_13.model.layers[3].self_attn.attn.kv_cache[sh_bid0],
        ), "deep_attn CoW block should have refreshed payload KV!"
        # Idempotent free -> cow_leak_check == True!
        assert eng_13.cow_arena.free("cow_req_1") == n_cow_used
        assert eng_13.cow_arena.free("cow_req_1") == 0
        tel_13 = get_zerostate_telemetry()
        assert tel_13["cow_leak_check"] is True and tel_13["cow_active_reqs"] == 0

        # 13d. Sync-free ZeroStateCentroidStore.update_blocks MUST ignore CoW bid >= num_blocks without touching num_blocks - 1!
        cs_13 = ZeroStateCentroidStore(
            num_blocks=32, probe_layers=[15, 25], num_kv_heads=4, head_dim=64, device=torch.device("cpu")
        )
        kv_13 = torch.randn((48, 4, 16, 128), dtype=torch.float16)
        class _FA13:
            kv_cache = kv_13
        cs_13.cent_q[15][31].fill_(77)
        cs_13.cent_s[15][31].fill_(1.25)
        cs_13.update_blocks({15: _FA13(), 25: _FA13()}, torch.tensor([0, 5, 32, 35, 47, -2]))
        assert torch.equal(cs_13.cent_q[15][31], torch.full_like(cs_13.cent_q[15][31], 77)), (
            "CoW block ID clobbered shared centroid slot num_blocks - 1!"
        )
        assert torch.equal(cs_13.cent_s[15][31], torch.full_like(cs_13.cent_s[15][31], 1.25))
        cq5, sc5 = cs_13.gather(15, torch.tensor([5]))
        ref5 = kv_13[5:6, :, :, :64].float().mean(dim=2)
        assert ((cq5.float() * sc5.float()) - ref5).abs().max().item() < 0.05

        # 13e. Hook 7 `_init_kv_zero_meta` guard: satisfies upstream KVBlockZeroer `kv.shape[0] % num_blocks == 0`
        # when `kv.shape[0] == num_blks + cow_blocks`, and restores `kv_cache_config.num_blocks == num_blks`!
        @dataclasses.dataclass
        class _MockKVC13e:
            num_blocks: int
        class _MockRunner13e:
            def __init__(self, nb_log: int, kv_shape0: int):
                self.kv_cache_config = _MockKVC13e(num_blocks=nb_log)
                self.kv_shape0 = kv_shape0
                self.seen_num_blocks = -1
            def _orig_ikz(self):
                nb = int(self.kv_cache_config.num_blocks)
                assert self.kv_shape0 % nb == 0, f"{self.kv_shape0} % {nb} != 0"
                assert self.kv_shape0 // nb == 1
                self.seen_num_blocks = nb
        ZEROSTATE_TELEMETRY["zs_phys_attn_blocks"] = phys_13
        mr_13e = _MockRunner13e(nb_log=built_13.num_blocks, kv_shape0=phys_13)
        _run_init_kv_zero_meta_guarded(mr_13e, _MockRunner13e._orig_ikz)
        assert mr_13e.seen_num_blocks == phys_13
        assert mr_13e.kv_cache_config.num_blocks == built_13.num_blocks
    finally:
        os.environ.pop("VLLM_ZERO_STATE", None)
        _GLOBAL_RECOVERY_ENGINE = prev_global_eng_13
        _MAMBA_LAYERS.clear()
        _MAMBA_LAYERS.update(prev_mamba_layers_13)
        ZEROSTATE_TELEMETRY.clear()
        ZEROSTATE_TELEMETRY.update(tel_backup_13)
        reset_zerostate_timing()
    print(
        f"  [13/13] PASS: EphemeralCoWBlockArena + build_zerostate_kv_cache_config (phys={phys_13}={built_13.num_blocks}+{cow_13}) "
        f"+ CoW-15% swap (0 shared mutations, {n_cow_used} CoW blks, cow_leak_check=True) + CoW-safe update_blocks",
        flush=True,
    )

    # 14. Stratified-256 Allocator + Sink-Immune Warm-L5 Body-Q75 Drift Monitor + Zero-Sync Online K_deep Drift Telemetry!
    sc_sink = np.ones(171, dtype=np.float64)
    sc_sink[0] = 0.0
    sc_sink[1] = 25.0  # System-prompt sink in Block 1!
    sc_sink[2] = 10.0  # Early template block!
    sc_sink[15] = 8.0  # Shallow doc (u ~ 0.08)
    sigs_shallow = compute_warm_l5_drift_risk(sc_sink, w_head=32)
    r_sh, esc_sh = select_adaptive_keep_ratio(0.15, sigs_shallow, rotary_dim=0, max_r=0.30, depth_thresh=0.50, enabled=True)
    assert sigs_shallow["body_topk_q75_depth"] < 0.50 and r_sh == 0.15 and esc_sh is False, (sigs_shallow, r_sh, esc_sh)

    sc_deep = np.ones(171, dtype=np.float64)
    sc_deep[0] = 0.0
    sc_deep[1] = 25.0  # Huge sink in Block 1
    sc_deep[2] = 12.0  # Early template blocks
    sc_deep[3] = 11.0
    sc_deep[150] = 9.0  # Deep target header (u = 148/168 = 0.881)
    sc_deep[151] = 8.5  # Deep target body   (u = 149/168 = 0.887)
    sigs_deep = compute_warm_l5_drift_risk(sc_deep, w_head=32)
    r_dp_nope, esc_dp_nope = select_adaptive_keep_ratio(0.15, sigs_deep, rotary_dim=0, max_r=0.30, depth_thresh=0.50, enabled=True)
    r_dp_rope, esc_dp_rope = select_adaptive_keep_ratio(0.15, sigs_deep, rotary_dim=64, max_r=0.30, depth_thresh=0.50, enabled=True)
    assert sigs_deep["body_topk_q75_depth"] > 0.70, f"Sink polluted q75 depth: {sigs_deep}"
    assert r_dp_nope > 0.22 and r_dp_nope <= 0.30 and esc_dp_nope is True, (r_dp_nope, esc_dp_nope)
    assert r_dp_rope == 0.15 and esc_dp_rope is False, "Partial-RoPE model must stay at base_r=0.15!"

    # Stratified-256 allocator: exact budget + 1 anchor in every 256-tok window!
    sel_st = allocate_block16_stratified_dilated(sc_deep, 2736, keep_ratio=0.15, w_head=32, w_tail=4, window_blks=16)
    assert len(sel_st) == int(round(0.15 * 2736)), f"Expected {round(0.15 * 2736)}, got {len(sel_st)}"
    sel_st_blks = {p // 16 for p in sel_st}
    for ws in range(0, 171, 16):
        we = min(171, ws + 16)
        assert any(b in sel_st_blks for b in range(ws, we)), f"Stratified window [{ws},{we}) uncovered!"

    # Verify deferred k_deep_cos_drift flush was populated cleanly in Suite 13's _recover_long_exact_sparse run!
    assert "k_deep_cos_drift" in rec_13 and math.isfinite(float(rec_13["k_deep_cos_drift"])), rec_13
    assert "eff_keep_ratio" in rec_13 and "body_topk_q75_depth" in rec_13, rec_13
    assert tel_13["drift_monitor"]["n_measured"] == 1 and tel_13["drift_monitor"]["mean_k_deep_cos_drift"] >= 0.0, tel_13["drift_monitor"]
    print(
        f"  [14/14] PASS: Stratified-256 allocator (11/11 windows covered) + sink-immune q75 depth monitor "
        f"(shallow={sigs_shallow['body_topk_q75_depth']}->r={r_sh}, deep={sigs_deep['body_topk_q75_depth']}->NoPE r={r_dp_nope}/RoPE r={r_dp_rope}) "
        f"+ zero-sync online K_deep drift ({rec_13['k_deep_cos_drift']})",
        flush=True,
    )
    print("[ZeroState-V1 Fused CPU Self-Test] ALL 14/14 SUITES PASSED!", flush=True)


if __name__ == "__main__":
    if "--selftest" in sys.argv or os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_unit_tests()
    else:
        print("zerostate_v1_fused.py — import as vLLM 0.35.0 module or run with --selftest")
