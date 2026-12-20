#!/usr/bin/env python3
"""
R3D-PART2 — TRUE CONCURRENT 2-PHASE PCIE ASYNC OVERLAP GANTT (G3D-3) & FAITHFUL TAIL-REPLAY PARETO PLACEMENT (G3D-4)
Target Hardware: Kaggle 2xT4 (sm_75, 15.0 GiB VRAM each, PCIe Gen3 x16) — Parallel GPU 0 (Granite) + GPU 1 (Qwen3.5):
  - GPU 0: ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE, L_first=5, M=2 {15,25}, tile=16)
  - GPU 1: Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn     [24+8], RoPE, L_first=3, M=2 {11,15}, tile=16 NoPE-192)
  - Estimated runtime: ~20-25 min total on Kaggle 2xT4.

PART A — G3D-3 (True Hardware Concurrent 2-Phase PCIe Async Gantt at 4K / 8K / 12K, K = 4, 4, 6):
  - Root-cause fix for R3A v2's CUDA stream serialization bug:
      * Replaces legacy default stream (stream 0, which implicitly synchronizes with all blocking non-default streams!)
        with TWO dedicated non-default streams (`h2d_stream = Stream()`, `compute_stream = Stream()`).
      * Pre-allocates ALL pinned CPU source buffers (`pin_memory()`) and ALL GPU destination buffers OUTSIDE the timed
        region (ZERO cudaMalloc inside timed loop!), with 2 full warmup passes on both streams.
      * Records exact raw CUDA events anchored at shared t = 0 (`ev_t0` on `compute_stream`, `h2d_stream.wait_event(ev_t0)`):
        `phase1_h2d`, `phase2_h2d`, `stage0_pre_sdpa`, `stage0_post_sdpa`, `stage1`, `stage2_ready_ms`.
      * Transfers REAL compiled KV + INT8 centroid tensors (`kv_deep + centroids`) and consumes them causally after
        per-phase/per-layer `wait_event(...)`!
      * Computes BOTH end-to-end `exposed_pcie_stall_ms` / `true_dma_overlap_pct` AND exact raw-event interval-union
        intersection `gantt_hardware_overlap_ms` / `gantt_hardware_overlap_pct`, verifying G3D-3 Pass Bar!

PART B — G3D-4 (Faithful Tail-Replay arXiv:2608.30310 Hybrid Accuracy Placement on 4D Pareto Frontier, n=60 Prompts x 2 Models):
  - Loads EXACT R3B rows[0:10] x 6 official tasks = 60 official prompts/model (120 total):
      * Official THUDM/LongBench: `2wikimqa`, `hotpotqa` (pinned HF SHA)
      * Official NVIDIA/RULER 8192: `niah_multikey_2`, `vt`, `cwe`, `fwe` (Priority #1 `lighteval/RULER-8192-Qwen-3`,
        K=6 lossless chunks, strict 8K `mean_orig_chars >= 12000` guard, cryptographic content `sha_lock`!)
  - Evaluates 6 clean, causally valid, non-strawman methods (ALL TailReplay_* variants replay across ALL 0..N-1 layers
    using cached kv_first + kv_doc, L_A=1 neutral anchor, Freeze L_char=0, write_preroll=False, exact R3B normalize_answer & stops):
      1. `full_prefill`                     (Exact Oracle parity check vs R3B rows 0..9)
      2. `ZeroState_V1_Unified`             (r=15%, tile=16, Stage-1 hot + Stage-2, 0 B rec/href/kv_first, ZeroTile -inf mask!)
      3. `TailReplay_Trailing_r15`          (Exact R3A v2 / arXiv:2608.30310 trailing r=15% [min 64] across 0..N-1, kv_doc + kv_first)
      4. `TailReplay_Trailing_r30`          (Stronger 2x iso-FLOP trailing steelman: trailing r=30% [min 64] across 0..N-1, kv_doc + kv_first)
      5. `TailReplay_HeadTail_r15`          (Query-agnostic w_head=4 + trailing remainder to r=15% across 0..N-1, kv_doc + kv_first, 0 centroids!)
      6. `TailReplay_QBudget_AllLayers_r15` (Strongest query-aware Stage-1-skip steelman: replays sels_zs across 0..N-1, kv_doc + kv_first + centroids)
  - Strict recursive `audit_cache_object()` auditing exact used tensors per method (ZERO phantom h_ref_first charged to Tail-Replay:
    ~1.32x Granite / ~1.14x Qwen3.5 for kv_all vs ZeroState-V1) + 10,000-resample paired bootstrap CIs & Wilcoxon p-values + Gate D1 raw arrays!
  - Pre-Run Gates P1-P8 built in from line 1; 0 leaked API tokens.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import string
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

SUITE_TAG = "r3d_p2_pcie_tailreplay"
LONGBENCH_TASKS = ("2wikimqa", "hotpotqa")
RULER_TASKS = ("niah_multikey_2", "vt", "cwe", "fwe")
ALL_TASKS = LONGBENCH_TASKS + RULER_TASKS

RULER_SEQ_LEN = 8192
RULER_K_CHUNKS = 6
N_SAMPLES = 10
KEEP_RATIO = 0.15
UNIFORM_TILE_TOKENS = 16
BLOCK_SIZE = 16

PCIE_LENGTHS = (4096, 8192, 12288)
PCIE_K_MAP = {4096: 4, 8192: 4, 12288: 6}

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP_DIR = Path("/tmp/r3d_p2_cache") if Path("/tmp").exists() else (Path(tempfile.gettempdir()) / "r3d_p2_cache")
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = WORK_DIR / f"{SUITE_TAG}_results.json"


def set_worker_xdg_tmp(gpu_id: int) -> None:
    """Isolates per-worker XDG data/cache strictly under /tmp to eliminate multi-process file races."""
    base = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    xdg_data = base / f"xdg_data_gpu{gpu_id}"
    xdg_cache = base / f"xdg_cache_gpu{gpu_id}"
    xdg_data.mkdir(parents=True, exist_ok=True)
    xdg_cache.mkdir(parents=True, exist_ok=True)
    os.environ["XDG_DATA_HOME"] = str(xdg_data)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache)


# ============================================================================
# 0. STRICT RECURSIVE CACHE AUDIT & INTERVAL-UNION HARDWARE OVERLAP GEOMETRY
# ============================================================================

def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merges a list of [start, end] intervals into sorted disjoint intervals (ignoring empty/inverted ones)."""
    clean = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not clean:
        return []
    merged: List[Tuple[float, float]] = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def interval_union_len(intervals: Sequence[Tuple[float, float]]) -> float:
    return float(sum(b - a for a, b in merge_intervals(intervals)))


def interval_union_overlap(
    set_a: Sequence[Tuple[float, float]], set_b: Sequence[Tuple[float, float]]
) -> float:
    """Exact 1D Lebesgue measure of (Union set_a) intersect (Union set_b) for raw CUDA-event hardware overlap."""
    ma = merge_intervals(set_a)
    mb = merge_intervals(set_b)
    i, j, tot = 0, 0, 0.0
    while i < len(ma) and j < len(mb):
        lo = max(ma[i][0], mb[j][0])
        hi = min(ma[i][1], mb[j][1])
        if hi > lo:
            tot += (hi - lo)
        if ma[i][1] < mb[j][1]:
            i += 1
        else:
            j += 1
    return float(tot)


def count_bytes_recursive(
    obj: Any,
    seen_ids: Optional[set] = None,
    seen_ptrs: Optional[set] = None,
) -> Tuple[int, int]:
    """Returns (logical_bytes, physical_storage_bytes) with deduplicated tensor storage tracking."""
    if seen_ids is None:
        seen_ids = set()
    if seen_ptrs is None:
        seen_ptrs = set()
    oid = id(obj)
    if oid in seen_ids:
        return 0, 0
    seen_ids.add(oid)

    if isinstance(obj, torch.Tensor):
        logical = int(obj.numel() * obj.element_size())
        if obj.numel() == 0:
            return 0, 0
        st = obj.untyped_storage()
        sptr = (st.data_ptr(), str(obj.device))
        phys = 0 if sptr in seen_ptrs else int(st.nbytes())
        seen_ptrs.add(sptr)
        return logical, phys
    if isinstance(obj, np.ndarray):
        nb = int(obj.nbytes)
        return nb, nb
    if isinstance(obj, dict):
        l_tot, p_tot = 0, 0
        for v in obj.values():
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            l_tot += lb
            p_tot += pb
        return l_tot, p_tot
    if isinstance(obj, (list, tuple, set)):
        l_tot, p_tot = 0, 0
        for v in obj:
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            l_tot += lb
            p_tot += pb
        return l_tot, p_tot
    return 0, 0


def audit_cache_object(
    pcs: Sequence[Dict[str, Any]],
    n_attn_total: int,
    n_attn_deep: int,
    expect_zero_state: bool = False,
    max_centroid_frac: float = 0.010,
) -> Dict[str, Any]:
    """
    Strictly recursive cache audit (ZERO hardcoded zeros, ZERO fake INT8 estimates).
    Classifies EVERY key in every compiled chunk dictionary into:
      {kv_deep, kv_first, centroids, rec_state, href_aux, unknown}
    tracking BOTH logical and deduplicated physical storage bytes + view-leak assertion!
    """
    buckets = {
        "kv_deep": [0, 0],
        "kv_first": [0, 0],
        "centroids": [0, 0],
        "rec_state": [0, 0],
        "href_aux": [0, 0],
        "unknown": [0, 0],
    }
    seen_ids: set = set()
    seen_ptrs: set = set()
    ignore_meta = {"ids", "len", "L_A", "probe_layers", "tile_tokens", "nope_only"}

    for pc in pcs:
        for k, v in pc.items():
            if k in ignore_meta:
                continue
            lb, pb = count_bytes_recursive(v, seen_ids, seen_ptrs)
            if k == "kv_doc":
                buckets["kv_deep"][0] += lb
                buckets["kv_deep"][1] += pb
            elif k in ("kv_first", "tailreplay_kv_first"):
                buckets["kv_first"][0] += lb
                buckets["kv_first"][1] += pb
            elif k == "centroids":
                buckets["centroids"][0] += lb
                buckets["centroids"][1] += pb
            elif k in ("S0", "conv", "alpha", "Phi", "H_state", "rec_state", "anch_S_end", "anch_conv"):
                buckets["rec_state"][0] += lb
                buckets["rec_state"][1] += pb
            elif k in ("h_ref_first", "h_ref", "linear_h_ref"):
                buckets["href_aux"][0] += lb
                buckets["href_aux"][1] += pb
            else:
                buckets["unknown"][0] += lb
                buckets["unknown"][1] += pb

    kv_deep_l, kv_deep_p = buckets["kv_deep"]
    kv_first_l, kv_first_p = buckets["kv_first"]
    cent_l, cent_p = buckets["centroids"]
    rec_l, rec_p = buckets["rec_state"]
    href_l, href_p = buckets["href_aux"]
    unk_l, unk_p = buckets["unknown"]

    kv_full_equiv_bytes = (
        kv_deep_l + kv_first_l
        if kv_first_l > 0
        else int(round(kv_deep_l * (float(n_attn_total) / max(1, n_attn_deep))))
    )
    centroid_frac_full = float(cent_l) / max(1, kv_full_equiv_bytes)
    centroid_frac_deep = float(cent_l) / max(1, kv_deep_l)

    tot_l = sum(b[0] for b in buckets.values())
    tot_p = sum(b[1] for b in buckets.values())
    has_view_leak = (tot_p > tot_l)

    report = {
        "kv_deep_bytes": kv_deep_l,
        "kv_deep_phys_bytes": kv_deep_p,
        "kv_first_bytes": kv_first_l,
        "kv_full_equiv_bytes": kv_full_equiv_bytes,
        "centroid_bytes": cent_l,
        "centroid_phys_bytes": cent_p,
        "centroid_pct_of_full_kv": round(100.0 * centroid_frac_full, 4),
        "centroid_pct_of_deep_kv": round(100.0 * centroid_frac_deep, 4),
        "rec_state_bytes": rec_l,
        "rec_state_phys_bytes": rec_p,
        "href_aux_bytes": href_l,
        "unknown_bytes": unk_l,
        "total_logical_bytes": tot_l,
        "total_physical_bytes": tot_p,
        "zero_view_leak": (not has_view_leak),
    }

    assert not has_view_leak, f"VRAM VIEW LEAK DETECTED: physical={tot_p} > logical={tot_l} ({report})"
    if expect_zero_state:
        assert rec_l == 0 and rec_p == 0, f"ZeroState VIOLATION: rec_state_bytes={rec_l}/{rec_p}"
        assert href_l == 0, f"ZeroState VIOLATION: href_aux_bytes={href_l}"
        assert kv_first_l == 0, f"ZeroState VIOLATION: kv_first_bytes={kv_first_l}"
        assert unk_l == 0, f"ZeroState VIOLATION: unknown_bytes={unk_l}"
        assert centroid_frac_full < max_centroid_frac, (
            f"ZeroState centroid overhead VIOLATION: {centroid_frac_full*100:.4f}% >= {max_centroid_frac*100:.2f}%"
        )
    return report


# ============================================================================
# 1. CHUNKWISE MAMBA-2 SSD & GDN WY (FP32 STATE, OOM-SAFE 512-BLOCKING, FREEZE)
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
    tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev))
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
    H_in: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None, chunk_size: int = 64,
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
        os_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            ob, S_cur, lab = gdn_wy_chunkwise(
                q_in[:, s0:e0], k_in[:, s0:e0], v_in[:, s0:e0], g_in[:, s0:e0], beta_in[:, s0:e0],
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                chunk_size=chunk_size,
            )
            os_blk.append(ob)
            log_a_sum = log_a_sum + lab
        return torch.cat(os_blk, dim=1), S_cur, log_a_sum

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
    tril_strict = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=-1)
    tril_inc = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
    eye_c = torch.eye(chunk_size, dtype=torch.float32, device=dev)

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
    o_list = []
    for ci in range(n_chunks):
        v_new = u_c[:, ci] - torch.matmul(w_c[:, ci], S_cur)
        o_list.append(torch.matmul(QK_G[:, ci], v_new) + torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur))
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)

    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur, log_alpha_total


# ============================================================================
# 2. TWO-STAGE LSE ATTENTION, ISOLATED CONV1D, INT8 CENTROID SCORING & ALLOCATORS
# ============================================================================

def _sdpa_lse_t4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float):
    res = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal, scale=scale
    )
    return res[0], res[1][:, :, : q.shape[2]].float()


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
    """Exact bit-identical INT8 tile-centroid salience scoring (pre-RoPE / NoPE slice; matches R3A & R3B!)."""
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


def build_preroll_packed_schedule(sel_tokens: List[int], L_c: int, k_conv: int = 4, write_preroll: bool = False):
    sel = sorted(set(int(t) for t in sel_tokens if 0 <= int(t) < L_c))
    if not sel:
        return [], [], [], (0, [])
    pad_w = k_conv - 1
    raw_spans = []
    s = e = sel[0]
    for t in sel[1:]:
        if t <= e + pad_w + 1:
            e = t
        else:
            raw_spans.append((s, e + 1))
            s = e = t
    raw_spans.append((s, e + 1))

    sel_set = set(sel)
    packed_pos, write_mask, span_bounds = [], [], []
    prev_end = 0
    for (ps, pe) in raw_spans:
        pre_s = max(prev_end, ps - pad_w)
        p_idx_start = len(packed_pos)
        for pos in range(pre_s, pe):
            packed_pos.append(pos)
            write_mask.append(1 if (write_preroll or pos in sel_set) else 0)
        span_bounds.append((p_idx_start, len(packed_pos)))
        prev_end = pe

    n_sp = len(span_bounds)
    L_p = len(packed_pos)
    L_padded = pad_w + L_p + pad_w * max(0, n_sp - 1)
    dst_idx = []
    cur = pad_w
    for si, (ps, pe) in enumerate(span_bounds):
        if si > 0:
            cur += pad_w
        dst_idx.extend(range(cur, cur + (pe - ps)))
        cur += (pe - ps)
    return packed_pos, write_mask, span_bounds, (L_padded, dst_idx)


def apply_single_call_isolated_conv1d(
    conv_layer: torch.nn.Conv1d, x_bcl: torch.Tensor, conv_map: Tuple[int, torch.Tensor],
    conv_prev_first: Optional[torch.Tensor] = None, first_pos_is_zero: bool = True,
) -> torch.Tensor:
    B, C, _ = x_bcl.shape
    pad_w = int(conv_layer.kernel_size[0]) - 1
    w_dt = conv_layer.weight.dtype
    L_padded, dst_idx_t = conv_map
    buf = torch.zeros((B, C, L_padded), dtype=w_dt, device=x_bcl.device)
    if first_pos_is_zero and conv_prev_first is not None:
        buf[:, :, :pad_w] = conv_prev_first[:, :, -pad_w:].to(w_dt)
    buf.index_copy_(2, dst_idx_t, x_bcl.to(w_dt))
    out_all = F.conv1d(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
    return out_all.index_select(2, dst_idx_t - pad_w)


def subsample_query_for_probe(q_ids: torch.Tensor, max_q: int = 64) -> torch.Tensor:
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
    tile_tokens: int = UNIFORM_TILE_TOKENS,
    keep_ratio: float = KEEP_RATIO,
    block_size: int = BLOCK_SIZE,
    w_head: int = 4,
    w_tail: int = 4,
    hot_chunk_bypass: bool = True,
) -> Tuple[List[List[int]], List[bool], List[int], float]:
    """UNIFIED ZeroTile-HotStage1-Bypass Block-Aligned (block_size=16) Allocator (100% identical to R3B!)."""
    K = len(chunk_lens)
    L_tot = sum(chunk_lens)
    B_tot = max(1, min(L_tot, int(round(keep_ratio * L_tot))))

    blk_scores: List[Tuple[float, int, int, int]] = []
    chunk_mass = np.zeros(K, dtype=np.float64)
    ratio = max(1, int(tile_tokens) // int(block_size))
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
        is_hot = [(n_int_tiles[c] > 0) for c in range(K)]
        if not any(is_hot):
            is_hot[int(np.argmax(chunk_mass))] = True
    else:
        is_hot = [True] * K

    return [np.nonzero(u)[0].tolist() for u in used], is_hot, n_int_tiles, round(norm_ent, 4)


def merge_short_chunks_lossless(chunks_ids: List[torch.Tensor], min_len: int = 16) -> List[torch.Tensor]:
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


# ============================================================================
# 3. HYBRID MODEL ADAPTER (UNIFORM tile_tokens=16, EXIT-LAYER SHORTCUT, -INF MASK)
# ============================================================================

class HybridAdapter:
    def __init__(self, model: Any, tokenizer: Any, family: str, device: torch.device):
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
            self.use_rope = (getattr(self.cfg, "position_embedding_type", "rope") != "nope") and (getattr(self.lm, "rotary_emb", None) is not None)
            m0 = self.layers[self.rec_layers[0]].mamba
            self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_heads), int(m0.head_dim), int(m0.ssm_state_size), int(m0.conv_kernel_size)
            self.tile_tokens = UNIFORM_TILE_TOKENS
            self.centroid_nope_only = False
            self.rotary_dim = 0
        else:
            self.lm, self.cfg = model.model.language_model, model.config.text_config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "linear_attention"]
            self.attn_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "linear_attention"]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult, self.logits_scale, self.use_rope = 1.0, 1.0, True
            m0 = self.layers[self.rec_layers[0]].linear_attn
            self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_v_heads), int(m0.head_k_dim), int(m0.head_v_dim), int(m0.conv_kernel_size)
            self.tile_tokens = UNIFORM_TILE_TOKENS
            self.centroid_nope_only = True
            self.rotary_dim = 64

        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.deep_attn_layers = [li for li in self.attn_layers if li > self.first_attn_layer]
        self.deep_rec_layers = [li for li in self.rec_layers if li > self.first_attn_layer]
        if family == "granite":
            self.ee_probe_layers = [li for li in (15, 25) if li in self.deep_attn_layers]
        else:
            self.ee_probe_layers = [li for li in (11, 15) if li in self.deep_attn_layers]
        if not self.ee_probe_layers:
            self.ee_probe_layers = self.deep_attn_layers[: max(1, len(self.deep_attn_layers) // 2)]
        self.ee_stop_layer = max(self.ee_probe_layers)
        # 2-Phase PCIe split matching ZeroState-V1 exit-layer q_proj-only shortcut:
        # Phase 1: deep attn layers STRICTLY before ee_stop_layer (Granite {15}; Qwen3.5 {7, 11}) + INT8 centroids
        # Phase 2: remaining deep attn layers >= ee_stop_layer (Granite {25, 35}; Qwen3.5 {15, 19, 23, 27, 31})
        self.phase1_sdpa_layers = [li for li in self.deep_attn_layers if li < self.ee_stop_layer]
        self.phase2_rest_layers = [li for li in self.deep_attn_layers if li >= self.ee_stop_layer]

        a0 = self.layers[self.attn_layers[0]].self_attn
        self.n_attn_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(a0, "head_dim", self.cfg.hidden_size // self.n_attn_heads))
        self.hidden_size = int(self.cfg.hidden_size)
        self.dtype = self.lm.embed_tokens.weight.dtype

    @staticmethod
    def quantize_tile_centroids_int8(
        k_raw_bhsd: torch.Tensor, tile_tokens: int = UNIFORM_TILE_TOKENS, nope_start: int = 0
    ) -> Dict[str, torch.Tensor]:
        k_use = k_raw_bhsd[0, :, :, nope_start:].float()
        H_kv, L, d_r = k_use.shape
        n_tiles = (L + tile_tokens - 1) // tile_tokens
        means = torch.empty((n_tiles, H_kv, d_r), dtype=torch.float32, device=k_raw_bhsd.device)
        for ti in range(n_tiles):
            s0, e0 = ti * tile_tokens, min(L, (ti + 1) * tile_tokens)
            means[ti] = k_use[:, s0:e0, :].mean(dim=1)
        scale = means.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q_int8 = (means / scale).round().clamp(-127, 127).to(torch.int8).detach().contiguous().clone().cpu()
        s_fp16 = scale.half().detach().contiguous().clone().cpu()
        return {"q": q_int8, "s": s_fp16}

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lm.embed_tokens(ids)
        return h * self.embed_mult if self.embed_mult != 1.0 else h

    def to_logits_all(self, h: torch.Tensor) -> torch.Tensor:
        lg = self.model.lm_head(self.lm.norm(h)).float()
        return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg

    def to_logits_last(self, h: torch.Tensor) -> torch.Tensor:
        return self.to_logits_all(h[:, -1:, :])[:, -1, :]

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos: torch.Tensor):
        B = x_ref.shape[0]
        pos_2d = pos.view(1, -1).expand(B, -1).contiguous() if pos.ndim == 1 else pos.contiguous()
        if self.family == "qwen35":
            return self.lm.rotary_emb(x_ref[:, :1, :1, :1], pos_2d.unsqueeze(0).expand(3, B, -1).contiguous())
        return self.lm.rotary_emb(x_ref, pos_2d)

    @staticmethod
    def _apply_rope_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos, sin = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype), sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        rdim = cos.shape[-1]
        xr = x[..., :rdim]
        half = rdim // 2
        out = xr * cos + torch.cat((-xr[..., half:], xr[..., :half]), dim=-1) * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

    def shift_kv_rope(self, K: torch.Tensor, delta_pos: int) -> torch.Tensor:
        if (not self.use_rope) or delta_pos == 0:
            return K
        cos, sin = self._rope_cos_sin(K, torch.full((K.shape[2],), int(delta_pos), dtype=torch.long, device=K.device))
        return self._apply_rope_partial(K, cos, sin)

    def _mlp_block(self, layer: Any, h: torch.Tensor) -> torch.Tensor:
        xn = layer.post_attention_layernorm(h)
        if self.family == "granite":
            out = layer.shared_mlp(xn)
            if getattr(layer, "has_experts", False) and layer.block_sparse_moe is not None:
                out = out + layer.block_sparse_moe(xn)
            return h + out * float(layer.residual_multiplier)
        return h + layer.mlp(xn)

    def _gdn_norm(self, m: Any, core_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if not hasattr(m, "_rd_norm_z"):
            import inspect
            m._rd_norm_z = len(inspect.signature(m.norm.forward).parameters) >= 2
        return m.norm(core_out, z) if m._rd_norm_z else (m.norm(core_out) * F.silu(z))

    def empty_state(self, B: int = 1):
        Hs, Cs, KVs = {}, {}, {}
        for li in self.rec_layers:
            Hs[li] = torch.zeros((B, self.n_rec_heads, self.rec_d1, self.rec_d2), dtype=torch.float32, device=self.dev)
            Cs[li] = None
        for li in self.attn_layers:
            a = self.layers[li].self_attn
            nkv = int(self.cfg.num_key_value_heads)
            hd = int(getattr(a, "head_dim", self.cfg.hidden_size // self.cfg.num_attention_heads))
            dt = self.lm.embed_tokens.weight.dtype
            KVs[li] = (torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev), torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev))
        return Hs, Cs, KVs

    @torch.inference_mode()
    def run_rec_layer(
        self, li: int, h: torch.Tensor, H_in: torch.Tensor, conv_prev: Optional[torch.Tensor],
        conv_map=None, first_pos_is_zero: bool = True, write_mask=None,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)

        if self.family == "granite":
            m = layer.mamba
            gate, hbc, dt_raw = m.in_proj(xn).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            hbc_t = hbc.transpose(1, 2)
            k_sz = int(m.conv_kernel_size)
            if conv_map is not None:
                conv_out = apply_single_call_isolated_conv1d(m.conv1d, hbc_t, conv_map, conv_prev, first_pos_is_zero)
                nc_raw = hbc_t[:, :, -(k_sz - 1) :] if hbc_t.shape[-1] >= k_sz - 1 else F.pad(hbc_t, (k_sz - 1 - hbc_t.shape[-1], 0))
                new_conv = nc_raw.detach().contiguous().clone()
            else:
                w_dt = m.conv1d.weight.dtype
                if conv_prev is not None:
                    cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), hbc_t.to(w_dt)], dim=-1)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                    new_conv = cin[:, :, -(k_sz - 1) :].detach().contiguous().clone()
                else:
                    cin = hbc_t.to(w_dt)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                    nc_raw = cin[:, :, -(k_sz - 1) :] if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0))
                    new_conv = nc_raw.detach().contiguous().clone()
            conv_act = m.act(conv_out).to(xn.dtype).transpose(1, 2)
            x_s, B_s, C_s = torch.split(conv_act, [m.intermediate_size, m.n_groups * m.ssm_state_size, m.n_groups * m.ssm_state_size], dim=-1)
            x_h = x_s.view(Bsz, L, m.num_heads, m.head_dim)
            B_h = B_s.view(Bsz, L, m.n_groups, m.ssm_state_size)
            C_h = C_s.view(Bsz, L, m.n_groups, m.ssm_state_size)
            dt = F.softplus(dt_raw.float() + m.dt_bias.float())
            if getattr(m, "time_step_limit", None) is not None:
                dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            A = -torch.exp(m.A_log.float())

            y, H_out, _ = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, write_mask=write_mask, chunk_size=64)
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            h_out = self._mlp_block(layer, residual + out * float(layer.residual_multiplier))
            return h_out, H_out, new_conv

        m = layer.linear_attn
        mqkv = m.in_proj_qkv(xn).transpose(1, 2)
        z = m.in_proj_z(xn).reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        beta = m.in_proj_b(xn).float().sigmoid()
        g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(xn).float() + m.dt_bias.float())
        k_sz = int(m.conv_kernel_size)
        if conv_map is not None:
            conv_out = apply_single_call_isolated_conv1d(m.conv1d, mqkv, conv_map, conv_prev, first_pos_is_zero)
            nc_raw = mqkv[:, :, -(k_sz - 1) :] if mqkv.shape[-1] >= k_sz - 1 else F.pad(mqkv, (k_sz - 1 - mqkv.shape[-1], 0))
            new_conv = nc_raw.detach().contiguous().clone()
        else:
            w_dt = m.conv1d.weight.dtype
            if conv_prev is not None:
                cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), mqkv.to(w_dt)], dim=-1)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                new_conv = cin[:, :, -(k_sz - 1) :].detach().contiguous().clone()
            else:
                cin = mqkv.to(w_dt)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                nc_raw = cin[:, :, -(k_sz - 1) :] if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0))
                new_conv = nc_raw.detach().contiguous().clone()
        from transformers.activations import ACT2FN
        conv_act = ACT2FN[m.activation](conv_out).to(xn.dtype).transpose(1, 2)
        q_s, k_s, v_s = torch.split(conv_act, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        G_rep = m.num_v_heads // m.num_k_heads
        q_hv = q_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        k_hv = k_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        v_hv = v_s.reshape(Bsz, L, m.num_v_heads, m.head_v_dim)

        core_out, H_out, _ = gdn_wy_chunkwise(
            q_hv, k_hv, v_hv, g, beta, H_in=H_in, write_mask=write_mask, chunk_size=64
        )
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_out = self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1)))
        return h_out, H_out, new_conv

    @torch.inference_mode()
    def run_attn_layer(
        self, li: int, h: torch.Tensor, sel_local_idx: Optional[torch.Tensor], cur_p: int,
        K_pref: Optional[torch.Tensor], V_pref: Optional[torch.Tensor], K_doc_shifted=None, V_doc_ref=None,
        write_mask=None, return_pre_rope_k: bool = False,
        centroid_list: Optional[Sequence[Dict[str, torch.Tensor]]] = None,
        exit_after_centroid: bool = False,
        kv_valid_mask: Optional[torch.Tensor] = None,
    ):
        layer = self.layers[li]
        a = layer.self_attn
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        nh, nkv = int(self.cfg.num_attention_heads), int(self.cfg.num_key_value_heads)
        hd = int(getattr(a, "head_dim", self.cfg.hidden_size // nh))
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

        # EXIT-LAYER q_proj-ONLY SHORTCUT (bit-identical to R3A & R3B!)
        if centroid_list is not None and exit_after_centroid:
            nope_start = self.rotary_dim if self.centroid_nope_only else 0
            extra_scores = score_int8_tile_centroids(
                q_b, centroid_list, n_rep=n_rep, hd=hd, scale=scale, nope_start=nope_start
            )
            return None, None, None, extra_scores

        assert K_pref is not None and V_pref is not None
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

        if centroid_list is not None:
            nope_start = self.rotary_dim if self.centroid_nope_only else 0
            extra_scores = score_int8_tile_centroids(
                q_b, centroid_list, n_rep=n_rep, hd=hd, scale=scale, nope_start=nope_start
            )
            if K_pref.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1), is_causal=True, scale=scale
                )
            else:
                attn_out, _ = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
            attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
            if gate is not None:
                attn_out = attn_out * torch.sigmoid(gate)
            out = a.o_proj(attn_out)
            h_next = self._mlp_block(layer, residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out))
            return h_next, K_pref, V_pref, extra_scores

        has_holes = (kv_valid_mask is not None) and (not bool(kv_valid_mask.all().item()))
        if sel_local_idx is None:
            if has_holes and Bsz == 1:
                K_all = torch.cat([K_pref, k_rot], dim=2) if K_pref.shape[2] > 0 else k_rot
                V_all = torch.cat([V_pref, v_b], dim=2) if K_pref.shape[2] > 0 else v_b
                total_len = int(K_all.shape[2])
                vm = kv_valid_mask[:total_len].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
                Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
                if L == 1:
                    attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=vm.view(1, 1, 1, total_len), scale=scale)
                else:
                    k_pos = torch.arange(total_len, device=self.dev).unsqueeze(0)
                    q_pos = torch.arange(cur_p, cur_p + L, device=self.dev).unsqueeze(1)
                    if L <= 256:
                        attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=((k_pos <= q_pos) & vm), scale=scale)
                    else:
                        attn_out = torch.cat([
                            F.scaled_dot_product_attention(
                                q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp,
                                attn_mask=((k_pos <= q_pos[qs : min(qs + 256, L)]) & vm), scale=scale,
                            )
                            for qs in range(0, L, 256)
                        ], dim=2)
            elif K_pref.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(
                    q_rot, k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1), is_causal=True, scale=scale
                )
                K_all, V_all = k_rot, v_b
            elif L == 1:
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
                attn_out = F.scaled_dot_product_attention(
                    q_rot, K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale
                )
            else:
                attn_out, _ = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
        else:
            K_doc, V_doc = K_doc_shifted.to(self.dev).clone(), V_doc_ref.to(self.dev).clone()
            if write_mask is not None:
                pay = write_mask[0] > 0.5
                K_doc[:, :, sel_local_idx[pay], :] = k_rot[:, :, pay, :]
                V_doc[:, :, sel_local_idx[pay], :] = v_b[:, :, pay, :]
            else:
                K_doc[:, :, sel_local_idx, :] = k_rot
                V_doc[:, :, sel_local_idx, :] = v_b
            K_all, V_all = torch.cat([K_pref, K_doc], dim=2), torch.cat([V_pref, V_doc], dim=2)
            k_pos = torch.arange(K_all.shape[2], device=self.dev).unsqueeze(0)
            q_pos = (sel_local_idx + cur_p).unsqueeze(1)
            am = (k_pos <= q_pos)
            if has_holes:
                am = am & kv_valid_mask[: K_all.shape[2]].to(device=self.dev, dtype=torch.bool).unsqueeze(0)
            Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
            if L <= 256:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=am, scale=scale)
            else:
                outs = [
                    F.scaled_dot_product_attention(
                        q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=am[qs : min(qs + 256, L)], scale=scale
                    )
                    for qs in range(0, L, 256)
                ]
                attn_out = torch.cat(outs, dim=2)

        extra_out: Any = k_b.detach().contiguous().clone() if return_pre_rope_k else None
        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all, extra_out

    @torch.inference_mode()
    def full_prefill(
        self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None,
        start_pos: int = 0, return_all_logits: bool = False, inplace_state: bool = False,
        first_layer_valid_mask: Optional[torch.Tensor] = None, chunk_limit: int = 2048,
    ):
        B, L = ids.shape
        if L > chunk_limit and not return_all_logits:
            if Hs_in is None:
                Hs, Cs, KVs = self.empty_state(B)
            elif inplace_state:
                Hs, Cs, KVs = Hs_in, Cs_in, KVs_in
            else:
                Hs = {k: v.clone() for k, v in Hs_in.items()}
                Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
                KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}
            cp, lg = start_pos, None
            for s0 in range(0, L, chunk_limit):
                e0 = min(s0 + chunk_limit, L)
                Hs, Cs, KVs, lg = self.full_prefill(
                    ids[:, s0:e0], Hs, Cs, KVs, start_pos=cp, return_all_logits=False,
                    inplace_state=True, first_layer_valid_mask=first_layer_valid_mask, chunk_limit=chunk_limit,
                )
                cp += (e0 - s0)
            return Hs, Cs, KVs, lg

        if Hs_in is None:
            Hs, Cs, KVs = self.empty_state(B)
        elif inplace_state:
            Hs, Cs, KVs = Hs_in, Cs_in, KVs_in
        else:
            Hs = {k: v.clone() for k, v in Hs_in.items()}
            Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
            KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}
        h = self.embed(ids)
        for li in range(self.n_layers):
            if li in self.rec_set:
                h, Ho, co = self.run_rec_layer(li, h, Hs[li], Cs[li])
                Hs[li], Cs[li] = Ho, co
            else:
                Kp, Vp = KVs[li]
                vm_li = (
                    first_layer_valid_mask[: start_pos + L]
                    if (first_layer_valid_mask is not None and li == self.first_attn_layer)
                    else None
                )
                h, Ka, Va, _ = self.run_attn_layer(li, h, None, start_pos, Kp, Vp, kv_valid_mask=vm_li)
                KVs[li] = (Ka, Va)
        return Hs, Cs, KVs, (self.to_logits_all(h) if return_all_logits else self.to_logits_last(h))

    @torch.inference_mode()
    def greedy_decode_and_span_logits(
        self, Hs, Cs, KVs, q_ids: torch.Tensor, start_pos: int, max_new: int = 32,
        tf_ref_ids: Optional[List[int]] = None, compute_own_span: bool = False,
        first_layer_valid_mask: Optional[torch.Tensor] = None,
    ):
        L_q = int(q_ids.shape[1])
        vm_work: Optional[torch.Tensor] = None
        if first_layer_valid_mask is not None:
            need_len = start_pos + L_q + max(max_new, len(tf_ref_ids) if tf_ref_ids else 0) + 16
            vm_work = torch.zeros((need_len,), dtype=torch.bool, device=self.dev)
            copy_n = min(int(first_layer_valid_mask.shape[0]), need_len)
            vm_work[:copy_n] = first_layer_valid_mask[:copy_n]
            vm_work[start_pos : start_pos + L_q] = True

        Hs_w, Cs_w, KVs_w, lg0 = self.full_prefill(
            q_ids, Hs, Cs, KVs, start_pos=start_pos, inplace_state=False, first_layer_valid_mask=vm_work
        )
        cur_p = start_pos + L_q

        span_lgs = None
        if tf_ref_ids is not None and len(tf_ref_ids) >= 1:
            if len(tf_ref_ids) == 1:
                span_lgs = lg0.unsqueeze(1)
            else:
                tf_in = torch.tensor([tf_ref_ids[:-1]], dtype=torch.long, device=self.dev)
                vm_tf = None
                if vm_work is not None:
                    vm_tf = vm_work.clone()
                    vm_tf[cur_p : cur_p + int(tf_in.shape[1])] = True
                _, _, _, lg_rest = self.full_prefill(
                    tf_in, Hs_w, Cs_w, KVs_w, start_pos=cur_p, return_all_logits=True,
                    inplace_state=False, first_layer_valid_mask=vm_tf,
                )
                span_lgs = torch.cat([lg0.unsqueeze(1), lg_rest], dim=1)

        eos_ids = set()
        if self.tok.eos_token_id is not None:
            eos_ids.add(int(self.tok.eos_token_id))
        for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|end_of_role|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)

        gen = [int(lg0.argmax(dim=-1).item())]
        own_lgs_list = [lg0] if compute_own_span else None
        if gen[0] not in eos_ids:
            for _ in range(1, max_new):
                nxt = torch.tensor([[gen[-1]]], dtype=torch.long, device=self.dev)
                if vm_work is not None:
                    vm_work[cur_p] = True
                Hs_w, Cs_w, KVs_w, lgt = self.full_prefill(
                    nxt, Hs_w, Cs_w, KVs_w, start_pos=cur_p, inplace_state=True, first_layer_valid_mask=vm_work
                )
                cur_p += 1
                if own_lgs_list is not None and len(own_lgs_list) < 24:
                    own_lgs_list.append(lgt)
                nt = int(lgt.argmax(dim=-1).item())
                gen.append(nt)
                if nt in eos_ids:
                    break
        if compute_own_span and span_lgs is None and own_lgs_list is not None:
            span_lgs = torch.stack(own_lgs_list, dim=1)
        del Hs_w, Cs_w, KVs_w
        return self.tok.decode(gen, skip_special_tokens=True).strip(), gen, lg0, span_lgs


# ============================================================================
# 4. CHUNK COMPILER, STAGE-0 EE PROBE & UPFRONT HF-EQUIV GATE
# ============================================================================

@torch.inference_mode()
def compile_chunk_bundle(
    adp: HybridAdapter, c_ids: torch.Tensor, neutral_anchor: Tuple[Dict, Dict, Dict, int]
) -> Dict[str, Any]:
    """
    Compiles a chunk ONCE under the symmetric L_A=1 neutral anchor (NO return_phi, NO unused h_ref_first!).
    ZeroState-V1 payload:          {ids, len, L_A, kv_doc, centroids} ONLY! (0 B kv_first/h_ref/rec)
    TailReplay trailing/HT payload:{ids, len, L_A, kv_doc, kv_first}        (0 B h_ref/rec/centroids)
    TailReplay QBudget payload:    {ids, len, L_A, kv_doc, kv_first, centroids} (0 B h_ref/rec)
    """
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    assert L_A == 1, f"Expected L_A == 1, got {L_A}"
    h = adp.embed(c_ids)
    kv_doc: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    kv_first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    centroids: Dict[int, Dict[str, torch.Tensor]] = {}

    probe_set = set(adp.ee_probe_layers)
    nope_start = adp.rotary_dim if adp.centroid_nope_only else 0
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _ = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li])
        else:
            Kp, Vp = KVs_A[li]
            need_pre = li in probe_set
            h, Ka, Va, k_pre = adp.run_attn_layer(li, h, None, L_A, Kp, Vp, return_pre_rope_k=need_pre)
            Kd = Ka[:, :, L_A:, :].detach().contiguous().clone()
            Vd = Va[:, :, L_A:, :].detach().contiguous().clone()
            if li > adp.first_attn_layer:
                kv_doc[li] = (Kd.cpu(), Vd.cpu())
                if need_pre and k_pre is not None:
                    centroids[li] = HybridAdapter.quantize_tile_centroids_int8(
                        k_pre, tile_tokens=adp.tile_tokens, nope_start=nope_start
                    )
            elif li == adp.first_attn_layer:
                kv_first = (Kd.cpu(), Vd.cpu())

    return {
        "ids": c_ids,
        "len": int(c_ids.shape[1]),
        "L_A": L_A,
        "kv_doc": kv_doc,
        "centroids": centroids,
        "kv_first": kv_first,
    }


@torch.inference_mode()
def build_shifted_kvs(
    adp: HybridAdapter, pcs: List[Dict], L_sys: int, include_first: bool = False
) -> List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
    dev = adp.dev
    layers_use = ([adp.first_attn_layer] if include_first else []) + list(adp.deep_attn_layers)
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(pcs))]
    for li in layers_use:
        cp = L_sys
        for c, pc in enumerate(pcs):
            Kd_cpu, Vd_cpu = pc["kv_first"] if li == adp.first_attn_layer else pc["kv_doc"][li]
            Kd, Vd = Kd_cpu.to(dev), Vd_cpu.to(dev)
            shifted_kvs[c][li] = (adp.shift_kv_rope(Kd, cp - pc["L_A"]), Vd)
            cp += pc["len"]
    return shifted_kvs


@torch.inference_mode()
def run_early_exit_paged_probe_v1(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int,
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    use_exit_layer_opt: bool = True,
) -> List[np.ndarray]:
    dev = adp.dev
    K = len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    q_sub = subsample_query_for_probe(q_ids, max_q=64)

    n_tiles_per_chunk = [int(pc["centroids"][adp.ee_probe_layers[0]]["q"].shape[0]) for pc in pcs]
    tile_offs = [0]
    for nt in n_tiles_per_chunk:
        tile_offs.append(tile_offs[-1] + nt)
    tot_tiles = tile_offs[-1]

    K_cat, V_cat = {}, {}
    cat_int8: Dict[int, Dict[str, torch.Tensor]] = {}
    probe_set = set(adp.ee_probe_layers)

    for li in adp.deep_attn_layers:
        if li > adp.ee_stop_layer:
            continue
        need_kv = (li < adp.ee_stop_layer) or (not use_exit_layer_opt)
        if need_kv:
            K_cat[li] = torch.cat([KVp0[li][0]] + [shifted_kvs[c][li][0] for c in range(K)], dim=2)
            V_cat[li] = torch.cat([KVp0[li][1]] + [shifted_kvs[c][li][1] for c in range(K)], dim=2)
        if li in probe_set:
            cat_int8[li] = {
                "q": torch.cat([pc["centroids"][li]["q"] for pc in pcs], dim=0),
                "s": torch.cat([pc["centroids"][li]["s"] for pc in pcs], dim=0),
            }

    h = adp.embed(q_sub)
    tile_sal_acc = torch.zeros((tot_tiles,), dtype=torch.float32, device=dev)
    for li in range(adp.ee_stop_layer + 1):
        if li in adp.rec_set:
            h, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
        elif li == adp.first_attn_layer:
            h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        else:
            if li in probe_set:
                is_exit = bool(use_exit_layer_opt and (li == adp.ee_stop_layer))
                K_in, V_in = (None, None) if is_exit else (K_cat[li], V_cat[li])
                h, _, _, s_list = adp.run_attn_layer(
                    li, h, None, L_sys + L_ctx, K_in, V_in,
                    centroid_list=[cat_int8[li]], exit_after_centroid=is_exit,
                )
                if s_list is not None:
                    tile_sal_acc = tile_sal_acc + s_list[0]
            else:
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_cat[li], V_cat[li])

    tile_sal_mean = (tile_sal_acc / max(1, len(adp.ee_probe_layers))).cpu().numpy()
    del K_cat, V_cat, cat_int8
    return [tile_sal_mean[tile_offs[c] : tile_offs[c + 1]] for c in range(K)]


@torch.inference_mode()
def run_mandatory_hf_equiv_gate(
    adp: HybridAdapter, neutral_anchor: Tuple[Dict, Dict, Dict, int], n_gen: int = 50
) -> Dict[str, Any]:
    def _kl_lg(p_lg: torch.Tensor, q_lg: torch.Tensor) -> float:
        lp = F.log_softmax(p_lg, dim=-1)
        lq = F.log_softmax(q_lg, dim=-1)
        return max(0.0, float((lp.exp() * (lp - lq)).sum(dim=-1).mean().item()))

    test_txt = (
        "In modern long-context language modeling, hybrid state-space and transformer architectures "
        "combine linear-time recurrent memory layers (such as Mamba-2 structured state spaces or Gated "
        "DeltaNet orthogonal delta-rule recurrences) with periodic full softmax attention layers to "
        "achieve both linear scaling in sequence length and exact associative retrieval across distant "
        "passages. When serving multi-document retrieval-augmented generation workloads with "
        "position-independent caching, independent document chunks are compiled offline once and "
        "assembled in arbitrary orders at query time. Unlike pure transformers whose KV caches can be "
        "concatenated after rotary position realignment, recurrent hybrid layers carry nonlinearly "
        "coupled hidden states across layer boundaries, creating a deep basin mismatch whenever "
        "isolated chunk states are injected directly into a joint multi-chunk trajectory. Therefore, "
        "analyzing the exact spectral decay dynamics and query-guided sparse recomputation trajectories "
        "of hybrid models is essential for lossless high-throughput serving. Furthermore, paged block "
        "memory allocators in modern inference engines require fixed-stride block alignment and zero "
        "persistent recurrent cache overhead to avoid starving KV block pools under multi-tenant load. "
        "By combining lightweight quantized pre-RoPE tile centroids with exact zero-tile stage skipping, "
        "hybrid serving achieves high accuracy and predictable latency across diverse long-context tasks. "
    )
    base_ids = adp.tok(test_txt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(adp.dev)
    rep_eq = max(1, (260 // max(1, int(base_ids.shape[1]))) + 1)
    eq_ids = base_ids.repeat(1, rep_eq)[:, :256].contiguous()

    hf_lg_all = adp.model(input_ids=eq_ids, use_cache=False).logits.float()
    _, _, _, my_lg_all = adp.full_prefill(eq_ids, return_all_logits=True)
    kl0 = _kl_lg(hf_lg_all[:, -1, :], my_lg_all[:, -1, :])
    kl_all = _kl_lg(hf_lg_all, my_lg_all)
    max_abs = float((hf_lg_all[:, -1, :] - my_lg_all[:, -1, :]).abs().max().item())

    eq_pref = eq_ids[:, :128].contiguous()
    hf_tf_lg = hf_lg_all[:, 127 : 127 + n_gen, :]
    Hg, Cg, KVg, lg_step = adp.full_prefill(eq_pref)
    for li in adp.rec_layers:
        cb = Cg[li]
        assert cb is not None and cb.untyped_storage().nbytes() == cb.numel() * cb.element_size(), (
            f"FATAL new_conv view leak at L{li}"
        )
    my_tf_lgs = [lg_step]
    for step_i in range(n_gen - 1):
        gt_tok = eq_ids[:, 128 + step_i : 129 + step_i]
        Hg, Cg, KVg, lg_step = adp.full_prefill(gt_tok, Hg, Cg, KVg, start_pos=128 + step_i, inplace_state=True)
        my_tf_lgs.append(lg_step)
    my_tf_lg = torch.stack(my_tf_lgs, dim=1)
    tf50_mean_kl = float(np.mean([_kl_lg(hf_tf_lg[:, i, :], my_tf_lg[:, i, :]) for i in range(n_gen)]))
    tf50_top1 = int((my_tf_lg.argmax(-1) == hf_tf_lg.argmax(-1)).sum().item())
    del Hg, Cg, KVg, my_tf_lgs, my_tf_lg, hf_tf_lg, hf_lg_all, my_lg_all

    hf_toks = adp.model.generate(
        input_ids=eq_pref, attention_mask=torch.ones_like(eq_pref),
        max_new_tokens=n_gen, eos_token_id=None, do_sample=False, use_cache=True,
        pad_token_id=(adp.tok.eos_token_id if adp.tok.eos_token_id is not None else 0),
    )[0, 128 : 128 + n_gen].tolist()
    Hg2, Cg2, KVg2, lg_g2 = adp.full_prefill(eq_pref)
    my_toks = [int(lg_g2.argmax(dim=-1).item())]
    for step_i in range(n_gen - 1):
        nxt = torch.tensor([[my_toks[-1]]], dtype=torch.long, device=adp.dev)
        Hg2, Cg2, KVg2, lg_g2 = adp.full_prefill(nxt, Hg2, Cg2, KVg2, start_pos=128 + step_i, inplace_state=True)
        my_toks.append(int(lg_g2.argmax(dim=-1).item()))
    del Hg2, Cg2, KVg2

    rep_25 = max(1, (2500 // max(1, int(base_ids.shape[1]))) + 2)
    long_ids = base_ids.repeat(1, rep_25)[:, :2500].contiguous()
    _, _, _, lg_s25 = adp.full_prefill(long_ids, chunk_limit=4096)
    _, _, _, lg_c25 = adp.full_prefill(long_ids, chunk_limit=2048)
    kl_chunked_2500 = _kl_lg(lg_s25, lg_c25)
    del lg_s25, lg_c25

    pref_chk = eq_ids[:, :16].contiguous()
    q_chk = eq_ids[:, 16:48].contiguous()
    Hp_c, Cp_c, KVp_c, _ = adp.full_prefill(pref_chk)
    pcs_chk = [compile_chunk_bundle(adp, long_ids[:, i * 128 : (i + 1) * 128].contiguous(), neutral_anchor) for i in range(2)]
    sh_chk = build_shifted_kvs(adp, pcs_chk, L_sys=int(pref_chk.shape[1]), include_first=False)
    ts_opt = run_early_exit_paged_probe_v1(adp, Hp_c, Cp_c, KVp_c, pcs_chk, q_chk, int(pref_chk.shape[1]), sh_chk, use_exit_layer_opt=True)
    ts_full = run_early_exit_paged_probe_v1(adp, Hp_c, Cp_c, KVp_c, pcs_chk, q_chk, int(pref_chk.shape[1]), sh_chk, use_exit_layer_opt=False)
    exit_opt_max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ts_opt, ts_full))
    del pref_chk, q_chk, Hp_c, Cp_c, KVp_c, pcs_chk, sh_chk, long_ids, eq_ids, eq_pref
    torch.cuda.empty_cache()

    matches = sum(1 for a, b in zip(hf_toks, my_toks) if a == b)
    out = {
        "kl_my_vs_hf": round(kl0, 8),
        "kl_all_256_vs_hf": round(kl_all, 8),
        "max_abs_logit_diff": round(max_abs, 6),
        "tf50_mean_kl": round(tf50_mean_kl, 8),
        "tf50_top1_exact_matches": int(tf50_top1),
        "greedy_50_exact_matches": int(matches),
        "greedy_50_total": int(len(hf_toks)),
        "chunked_vs_single_2500_kl": round(kl_chunked_2500, 8),
        "exit_opt_max_diff": round(exit_opt_max_diff, 8),
        "new_conv_zero_view_leak": True,
    }
    assert kl0 < 1e-3 and kl_all < 1e-3, f"FATAL HF-Equiv KL fail: {out}"
    assert tf50_mean_kl < 1e-3 and tf50_top1 >= n_gen - 2, f"FATAL HF-Equiv TF50 fail: {out}"
    assert kl_chunked_2500 < 1e-3, f"FATAL chunked 2500 KL fail: {out}"
    assert exit_opt_max_diff < 1e-5, f"FATAL exit-opt diff fail: {out}"
    return out


# ============================================================================
# 5. PART A (G3D-3): TRUE CONCURRENT 2-PHASE PCIE ASYNC GANTT (2 NON-DEFAULT STREAMS!)
# ============================================================================

@torch.inference_mode()
def run_2phase_pcie_async_gantt_g3d3(
    adp: HybridAdapter,
    neutral_anchor: Tuple[Dict, Dict, Dict, int],
    seed_text: str,
    n_warmup: int = 2,
    n_repeats: int = 7,
) -> List[Dict[str, Any]]:
    """
    PART A (Gate G3D-3) — 100% Hardware Concurrent 2-Phase PCIe Gen3 x16 Async Gantt on Kaggle T4:
      - Fixes R3A v2's legacy stream-0 implicit synchronization bug by using TWO dedicated non-default streams:
          `h2d_stream = torch.cuda.Stream(device=dev)`
          `compute_stream = torch.cuda.Stream(device=dev)`
      - Pre-allocates ALL pinned CPU sources and GPU destinations OUTSIDE the timed region (ZERO cudaMalloc!).
      - Transfers REAL compiled deep KV tensors (Phase-1 early probe layers + INT8 centroids; Phase-2 remaining deep layers)
        and executes REAL Stage-0 pre-SDPA -> Stage-0 post-SDPA (exit-layer q_proj-only opt) -> Stage-1 hot50 compute
        consuming the REAL DMA'd tensors after fine-grained `compute_stream.wait_event(...)`!
      - Interleaves `compute_alone`, `h2d_alone`, and `concurrent_2phase` across 7 repeats (median) after 2 warmups,
        recording BOTH end-to-end `exposed_pcie_stall_ms` / `true_dma_overlap_pct` AND exact raw-event interval-union
        hardware overlap `gantt_hardware_overlap_ms` / `gantt_hardware_overlap_pct`!
    """
    dev = adp.dev
    pref_str = "Answer the question based on the given passages.\nThe following are given passages.\n"
    q_str = "\nAnswer the question based on the given passages. Only give me the answer.\n\nQuestion: Which film came out first and who directed it?\nAnswer:"
    pref_ids = adp.tok(pref_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    q_base = adp.tok(q_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    # Pad/repeat query cleanly to exact 64 probe tokens so Stage-0 reflects realistic 64-tok probe compute
    if int(q_base.shape[1]) < 64:
        q_sub = q_base.repeat(1, (64 // max(1, int(q_base.shape[1]))) + 1)[:, :64].contiguous()
    else:
        q_sub = subsample_query_for_probe(q_base, max_q=64).contiguous()
    L_sys = int(pref_ids.shape[1])
    Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)

    base_ctx_ids = adp.tok(seed_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    rep_max = max(1, (max(PCIE_LENGTHS) // max(1, int(base_ctx_ids.shape[1]))) + 2)
    long_pool_ids = base_ctx_ids.repeat(1, rep_max).contiguous()

    probe_set = set(adp.ee_probe_layers)
    p1_layers = list(adp.phase1_sdpa_layers)
    p2_layers = list(adp.phase2_rest_layers)
    first_p1_layer = min(p1_layers) if p1_layers else adp.ee_stop_layer

    h2d_stream = torch.cuda.Stream(device=dev)
    compute_stream = torch.cuda.Stream(device=dev)
    results: List[Dict[str, Any]] = []

    for L_target in PCIE_LENGTHS:
        K = PCIE_K_MAP[L_target]
        c_len = L_target // K
        c_ids_list = [long_pool_ids[:, i * c_len : (i + 1) * c_len].contiguous() for i in range(K)]
        pcs = [compile_chunk_bundle(adp, ci, neutral_anchor) for ci in c_ids_list]
        lens = [pc["len"] for pc in pcs]
        L_ctx = sum(lens)
        hot_pcs = pcs[: max(1, K // 2)]  # 50% hot chunks (K/2)

        # Exact true storage audit per method (ZERO phantom h_ref_first charged to Tail-Replay!)
        zs_payload_only = [
            {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "centroids": pc["centroids"]}
            for pc in pcs
        ]
        tr_trailing_payload = [
            {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "kv_first": pc["kv_first"]}
            for pc in pcs
        ]
        tr_qbudget_payload = [
            {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"],
             "kv_first": pc["kv_first"], "centroids": pc["centroids"]}
            for pc in pcs
        ]
        zs_aud = audit_cache_object(zs_payload_only, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=True, max_centroid_frac=0.010)
        tr_aud = audit_cache_object(tr_trailing_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
        tr_qb_aud = audit_cache_object(tr_qbudget_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)

        # Pre-allocate PINNED CPU source buffers & GPU destination buffers COMPLETELY OUTSIDE timed loop!
        # Concatenate chunks per layer into contiguous [1, nkv, L_ctx, hd] pinned buffers (real compiled KV!)
        cpu_p1_K: Dict[int, torch.Tensor] = {}
        cpu_p1_V: Dict[int, torch.Tensor] = {}
        gpu_p1_K: Dict[int, torch.Tensor] = {}
        gpu_p1_V: Dict[int, torch.Tensor] = {}
        for li in p1_layers:
            k_cat_cpu = torch.cat([pc["kv_doc"][li][0] for pc in pcs], dim=2).contiguous().pin_memory()
            v_cat_cpu = torch.cat([pc["kv_doc"][li][1] for pc in pcs], dim=2).contiguous().pin_memory()
            cpu_p1_K[li], cpu_p1_V[li] = k_cat_cpu, v_cat_cpu
            gpu_p1_K[li] = torch.empty_like(k_cat_cpu, device=dev)
            gpu_p1_V[li] = torch.empty_like(v_cat_cpu, device=dev)

        cpu_cent_q: Dict[int, torch.Tensor] = {}
        cpu_cent_s: Dict[int, torch.Tensor] = {}
        gpu_cent_q: Dict[int, torch.Tensor] = {}
        gpu_cent_s: Dict[int, torch.Tensor] = {}
        for li in adp.ee_probe_layers:
            cq = torch.cat([pc["centroids"][li]["q"] for pc in pcs], dim=0).contiguous().pin_memory()
            cs = torch.cat([pc["centroids"][li]["s"] for pc in pcs], dim=0).contiguous().pin_memory()
            cpu_cent_q[li], cpu_cent_s[li] = cq, cs
            gpu_cent_q[li] = torch.empty_like(cq, device=dev)
            gpu_cent_s[li] = torch.empty_like(cs, device=dev)

        cpu_p2_K: Dict[int, torch.Tensor] = {}
        cpu_p2_V: Dict[int, torch.Tensor] = {}
        gpu_p2_K: Dict[int, torch.Tensor] = {}
        gpu_p2_V: Dict[int, torch.Tensor] = {}
        for li in p2_layers:
            k_cat_cpu = torch.cat([pc["kv_doc"][li][0] for pc in pcs], dim=2).contiguous().pin_memory()
            v_cat_cpu = torch.cat([pc["kv_doc"][li][1] for pc in pcs], dim=2).contiguous().pin_memory()
            cpu_p2_K[li], cpu_p2_V[li] = k_cat_cpu, v_cat_cpu
            gpu_p2_K[li] = torch.empty_like(k_cat_cpu, device=dev)
            gpu_p2_V[li] = torch.empty_like(v_cat_cpu, device=dev)

        # Pre-populate GPU buffers once so compute_alone reads valid real weights/KV even without H2D!
        for li in p1_layers:
            gpu_p1_K[li].copy_(cpu_p1_K[li], non_blocking=False)
            gpu_p1_V[li].copy_(cpu_p1_V[li], non_blocking=False)
        for li in adp.ee_probe_layers:
            gpu_cent_q[li].copy_(cpu_cent_q[li], non_blocking=False)
            gpu_cent_s[li].copy_(cpu_cent_s[li], non_blocking=False)
        for li in p2_layers:
            gpu_p2_K[li].copy_(cpu_p2_K[li], non_blocking=False)
            gpu_p2_V[li].copy_(cpu_p2_V[li], non_blocking=False)

        # Pre-compute chunk delta RoPE shift cos/sin on GPU (for Qwen3.5) so zero host syncs occur in timed region!
        delta_pos_vec: Optional[torch.Tensor] = None
        shift_cos: Optional[torch.Tensor] = None
        shift_sin: Optional[torch.Tensor] = None
        if adp.use_rope and p1_layers:
            d_list = []
            cp_d = L_sys
            for pc in pcs:
                d_list.extend([cp_d - pc["L_A"]] * pc["len"])
                cp_d += pc["len"]
            delta_pos_vec = torch.tensor(d_list, dtype=torch.long, device=dev)
            shift_cos, shift_sin = adp._rope_cos_sin(gpu_p1_K[p1_layers[0]], delta_pos_vec)

        # Pre-build GPU centroid dict views pointing directly to persistent gpu_cent_q/s buffers
        gpu_cent_list = {li: [{"q": gpu_cent_q[li], "s": gpu_cent_s[li]}] for li in adp.ee_probe_layers}

        p1_bytes = sum(t.numel() * t.element_size() for t in list(cpu_p1_K.values()) + list(cpu_p1_V.values()) + list(cpu_cent_q.values()) + list(cpu_cent_s.values()))
        p2_bytes = sum(t.numel() * t.element_size() for t in list(cpu_p2_K.values()) + list(cpu_p2_V.values()))
        assert p1_bytes + p2_bytes == zs_aud["kv_deep_bytes"] + zs_aud["centroid_bytes"], "Phase1+Phase2 bytes mismatch!"

        def _run_stage0_pre():
            h = adp.embed(q_sub)
            for li in range(first_p1_layer):
                if li in adp.rec_set:
                    h, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
                else:
                    h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
            return h

        def _run_stage0_post(
            h: torch.Tensor,
            ev_p1_layer: Optional[Dict[int, torch.cuda.Event]] = None,
            ev_cent_ready: Optional[torch.cuda.Event] = None,
            ev_post_start: Optional[torch.cuda.Event] = None,
        ) -> Tuple[torch.Tensor, List[Tuple[torch.cuda.Event, torch.cuda.Event]], List[Tuple[torch.cuda.Event, torch.cuda.Event]]]:
            """
            Executes Stage-0 post-SDPA [first_p1_layer .. ee_stop_layer].
            When ev_post_start is provided, brackets EVERY internal `compute_stream.wait_event(...)` call so
            ONLY active non-waiting compute sub-intervals are included in `active_sub_evs` (ZERO wait-time inflation!)
            and ALL internal wait idle gaps are captured in `wait_gap_evs`!
            """
            active_sub_evs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
            wait_gap_evs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
            cur_seg_s = ev_post_start
            waited_layers = {first_p1_layer}  # caller already waited on first_p1_layer before ev_post_start!
            waited_cent = (first_p1_layer in probe_set)

            for li in range(first_p1_layer, adp.ee_stop_layer + 1):
                if li in adp.rec_set:
                    h, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
                elif li == adp.ee_stop_layer:
                    if ev_cent_ready is not None and not waited_cent:
                        if cur_seg_s is not None:
                            ev_pw = torch.cuda.Event(True); ev_pw.record(compute_stream)
                            active_sub_evs.append((cur_seg_s, ev_pw))
                            compute_stream.wait_event(ev_cent_ready)
                            ev_aw = torch.cuda.Event(True); ev_aw.record(compute_stream)
                            wait_gap_evs.append((ev_pw, ev_aw))
                            cur_seg_s = ev_aw
                        else:
                            compute_stream.wait_event(ev_cent_ready)
                        waited_cent = True
                    _, _, _, _ = adp.run_attn_layer(
                        li, h, None, L_sys + L_ctx, None, None,
                        centroid_list=gpu_cent_list[li], exit_after_centroid=True,
                    )
                    break
                else:
                    need_l_wait = (ev_p1_layer is not None and li in ev_p1_layer and li not in waited_layers)
                    need_c_wait = (ev_cent_ready is not None and li in probe_set and not waited_cent)
                    if need_l_wait or need_c_wait:
                        if cur_seg_s is not None:
                            ev_pw = torch.cuda.Event(True); ev_pw.record(compute_stream)
                            active_sub_evs.append((cur_seg_s, ev_pw))
                        if need_l_wait:
                            compute_stream.wait_event(ev_p1_layer[li])
                            waited_layers.add(li)
                        if need_c_wait:
                            compute_stream.wait_event(ev_cent_ready)
                            waited_cent = True
                        if cur_seg_s is not None:
                            ev_aw = torch.cuda.Event(True); ev_aw.record(compute_stream)
                            wait_gap_evs.append((ev_pw, ev_aw))
                            cur_seg_s = ev_aw
                    K_doc_gpu = adp._apply_rope_partial(gpu_p1_K[li], shift_cos, shift_sin) if (shift_cos is not None and shift_sin is not None) else gpu_p1_K[li]
                    K_in = torch.cat([KVp0[li][0], K_doc_gpu], dim=2)
                    V_in = torch.cat([KVp0[li][1], gpu_p1_V[li]], dim=2)
                    if li in probe_set:
                        h, _, _, _ = adp.run_attn_layer(
                            li, h, None, L_sys + L_ctx, K_in, V_in,
                            centroid_list=gpu_cent_list[li], exit_after_centroid=False,
                        )
                    else:
                        h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_in, V_in)

            if cur_seg_s is not None:
                ev_end = torch.cuda.Event(True); ev_end.record(compute_stream)
                active_sub_evs.append((cur_seg_s, ev_end))
            return h, active_sub_evs, wait_gap_evs

        def _run_stage1_hot50():
            Hm = {li: Hp0[li].clone() for li in adp.rec_layers if li <= adp.first_attn_layer}
            Cm = {li: (Cp0[li].clone() if Cp0[li] is not None else None) for li in adp.rec_layers if li <= adp.first_attn_layer}
            KV_f = (KVp0[adp.first_attn_layer][0].clone(), KVp0[adp.first_attn_layer][1].clone())
            cp_s = L_sys
            h_last = None
            for pc in hot_pcs:
                h = adp.embed(pc["ids"])
                for li in range(adp.first_attn_layer + 1):
                    if li in adp.rec_set:
                        h, Ho, co = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                        Hm[li], Cm[li] = Ho, co
                    else:
                        h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp_s, KV_f[0], KV_f[1])
                        KV_f = (Ka, Va)
                h_last = h
                cp_s += pc["len"]
            return h_last

        def _enqueue_h2d(record_evs: bool = False):
            evs_l: Dict[int, torch.cuda.Event] = {}
            ev_p1_s = torch.cuda.Event(True) if record_evs else None
            ev_p1_e = torch.cuda.Event(True) if record_evs else None
            ev_p2_s = torch.cuda.Event(True) if record_evs else None
            ev_p2_e = torch.cuda.Event(True) if record_evs else None
            with torch.cuda.stream(h2d_stream):
                if ev_p1_s is not None:
                    ev_p1_s.record(h2d_stream)
                for li in p1_layers:
                    gpu_p1_K[li].copy_(cpu_p1_K[li], non_blocking=True)
                    gpu_p1_V[li].copy_(cpu_p1_V[li], non_blocking=True)
                    if record_evs:
                        el = torch.cuda.Event(True)
                        el.record(h2d_stream)
                        evs_l[li] = el
                for li in adp.ee_probe_layers:
                    gpu_cent_q[li].copy_(cpu_cent_q[li], non_blocking=True)
                    gpu_cent_s[li].copy_(cpu_cent_s[li], non_blocking=True)
                if ev_p1_e is not None:
                    ev_p1_e.record(h2d_stream)
                if ev_p2_s is not None:
                    ev_p2_s.record(h2d_stream)
                for li in p2_layers:
                    gpu_p2_K[li].copy_(cpu_p2_K[li], non_blocking=True)
                    gpu_p2_V[li].copy_(cpu_p2_V[li], non_blocking=True)
                if ev_p2_e is not None:
                    ev_p2_e.record(h2d_stream)
            return ev_p1_s, ev_p1_e, ev_p2_s, ev_p2_e, evs_l

        # 2 full warmup passes on BOTH non-default streams so allocator pools & cuBLAS handles are 100% warm!
        for _ in range(n_warmup):
            with torch.cuda.stream(compute_stream):
                _h = _run_stage0_pre()
                _ = _run_stage0_post(_h)
                _ = _run_stage1_hot50()
            _ = _enqueue_h2d(record_evs=False)
            torch.cuda.synchronize(dev)

        t_comp_list: List[float] = []
        t_h2d_list: List[float] = []
        t_conc_list: List[float] = []
        gantt_repeats: List[Dict[str, Any]] = []

        for _ in range(n_repeats):
            # (i) Compute alone on dedicated non-default compute_stream (NO H2D)
            torch.cuda.synchronize(dev)
            e_cs, e_ce = torch.cuda.Event(True), torch.cuda.Event(True)
            with torch.cuda.stream(compute_stream):
                e_cs.record(compute_stream)
                _h = _run_stage0_pre()
                _ = _run_stage0_post(_h)
                _ = _run_stage1_hot50()
                e_ce.record(compute_stream)
            torch.cuda.synchronize(dev)
            t_comp_list.append(float(e_cs.elapsed_time(e_ce)))

            # (ii) H2D alone on dedicated non-default h2d_stream (Phase 1 + centroids + Phase 2)
            torch.cuda.synchronize(dev)
            e_hs, e_he = torch.cuda.Event(True), torch.cuda.Event(True)
            with torch.cuda.stream(h2d_stream):
                e_hs.record(h2d_stream)
            _ = _enqueue_h2d(record_evs=False)
            with torch.cuda.stream(h2d_stream):
                e_he.record(h2d_stream)
            torch.cuda.synchronize(dev)
            t_h2d_list.append(float(e_hs.elapsed_time(e_he)))

            # (iii) TRUE CONCURRENT 2-PHASE ASYNC RUN (TWO dedicated non-default streams, ZERO stream-0 sync!)
            ev_t0 = torch.cuda.Event(True)
            ev_s0_pre_s, ev_s0_pre_e = torch.cuda.Event(True), torch.cuda.Event(True)
            ev_s0_post_s, ev_s0_post_e = torch.cuda.Event(True), torch.cuda.Event(True)
            ev_s1_s, ev_s1_e = torch.cuda.Event(True), torch.cuda.Event(True)
            ev_s2_ready = torch.cuda.Event(True)

            torch.cuda.synchronize(dev)
            with torch.cuda.stream(compute_stream):
                ev_t0.record(compute_stream)
            h2d_stream.wait_event(ev_t0)

            # Enqueue lightweight non-blocking DMA transfers on h2d_stream FIRST (<0.1ms host dispatch)
            ev_p1_s, ev_p1_e, ev_p2_s, ev_p2_e, ev_p1_layer = _enqueue_h2d(record_evs=True)

            # Launch compute IMMEDIATELY on dedicated non-default compute_stream (ZERO initial wait on h2d_stream!)
            with torch.cuda.stream(compute_stream):
                ev_s0_pre_s.record(compute_stream)
                h_pre = _run_stage0_pre()
                ev_s0_pre_e.record(compute_stream)
                # Causally wait ONLY for first Phase-1 layer (+ centroids if first_p1_layer is a probe layer)
                if first_p1_layer in probe_set:
                    compute_stream.wait_event(ev_p1_e)
                elif first_p1_layer in ev_p1_layer:
                    compute_stream.wait_event(ev_p1_layer[first_p1_layer])
                ev_s0_post_s.record(compute_stream)
                _, active_s0b_evs, internal_wait_evs = _run_stage0_post(
                    h_pre, ev_p1_layer=ev_p1_layer, ev_cent_ready=ev_p1_e, ev_post_start=ev_s0_post_s
                )
                ev_s0_post_e.record(compute_stream)
                ev_s1_s.record(compute_stream)
                _ = _run_stage1_hot50()
                ev_s1_e.record(compute_stream)
                compute_stream.wait_event(ev_p2_e)
                ev_s2_ready.record(compute_stream)

            torch.cuda.synchronize(dev)

            p1_iv = (round(float(ev_t0.elapsed_time(ev_p1_s)), 3), round(float(ev_t0.elapsed_time(ev_p1_e)), 3))
            p2_iv = (round(float(ev_t0.elapsed_time(ev_p2_s)), 3), round(float(ev_t0.elapsed_time(ev_p2_e)), 3))
            s0a_iv = (round(float(ev_t0.elapsed_time(ev_s0_pre_s)), 3), round(float(ev_t0.elapsed_time(ev_s0_pre_e)), 3))
            s0b_iv = (round(float(ev_t0.elapsed_time(ev_s0_post_s)), 3), round(float(ev_t0.elapsed_time(ev_s0_post_e)), 3))
            s1_iv = (round(float(ev_t0.elapsed_time(ev_s1_s)), 3), round(float(ev_t0.elapsed_time(ev_s1_e)), 3))
            s2_rdy = round(float(ev_t0.elapsed_time(ev_s2_ready)), 3)

            # Strictly exclude EVERY internal wait_event idle gap from active compute intervals (FIX R3D-B3!)
            s0b_active_ivs = [
                (round(float(ev_t0.elapsed_time(ea)), 3), round(float(ev_t0.elapsed_time(eb)), 3))
                for ea, eb in active_s0b_evs
            ]
            internal_wait_ms = sum(
                max(0.0, float(ev_t0.elapsed_time(eb)) - float(ev_t0.elapsed_time(ea)))
                for ea, eb in internal_wait_evs
            )
            p1_wait_total_ms = max(0.0, s0b_iv[0] - s0a_iv[1]) + internal_wait_ms

            dma_ivs = [p1_iv, p2_iv]
            comp_ivs = [s0a_iv] + s0b_active_ivs + [s1_iv]
            hw_ovl_ms = interval_union_overlap(dma_ivs, comp_ivs)
            dma_tot_ms = interval_union_len(dma_ivs)
            hw_ovl_pct = 100.0 * hw_ovl_ms / max(1e-6, dma_tot_ms)

            t_conc_list.append(s2_rdy)
            gantt_repeats.append({
                "phase1_h2d": [p1_iv[0], p1_iv[1]],
                "phase2_h2d": [p2_iv[0], p2_iv[1]],
                "stage0_pre_sdpa": [s0a_iv[0], s0a_iv[1]],
                "stage0_post_sdpa": [s0b_iv[0], s0b_iv[1]],
                "stage0_post_active_sub_intervals": [[a, b] for a, b in s0b_active_ivs],
                "stage1": [s1_iv[0], s1_iv[1]],
                "stage2_ready_ms": s2_rdy,
                "phase1_wait_gap_ms": round(p1_wait_total_ms, 3),
                "phase2_wait_gap_ms": round(max(0.0, s2_rdy - s1_iv[1]), 3),
                "true_concurrent_dma_overlap_ms": round(hw_ovl_ms, 3),
                "dma_union_ms": round(dma_tot_ms, 3),
                "gantt_hardware_overlap_pct": round(hw_ovl_pct, 2),
            })

        med_idx = int(np.argsort(t_conc_list)[len(t_conc_list) // 2])
        med_g = gantt_repeats[med_idx]
        comp_med = float(np.median(t_comp_list))
        h2d_med = float(np.median(t_h2d_list))
        conc_med = float(np.median(t_conc_list))
        exposed_stall = max(0.0, conc_med - comp_med)
        true_dma_ovl_pct = max(0.0, min(100.0, 100.0 * (1.0 - exposed_stall / max(1e-6, h2d_med))))

        # Strict G3D-3 Causal Proof (ZERO <0.5ms backdoor; explicit gantt_hw_overlap >= 50%!)
        s0_before_p1 = bool(med_g["stage0_pre_sdpa"][0] < med_g["phase1_h2d"][1])
        p2_before_s2 = bool(med_g["phase2_h2d"][1] <= med_g["stage2_ready_ms"] + 1e-3)
        hw_ovl_ge_50 = bool(med_g["gantt_hardware_overlap_pct"] >= 50.0)
        g3d3_pass = bool(s0_before_p1 and p2_before_s2 and hw_ovl_ge_50 and (true_dma_ovl_pct >= 75.0) and (exposed_stall <= 2.5))

        row = {
            "L_target": int(L_target),
            "L_ctx_actual": int(L_ctx),
            "K_chunks": int(K),
            "hot_chunks": len(hot_pcs),
            "phase1_layers": p1_layers,
            "phase2_layers": p2_layers,
            "phase1_mb": round(p1_bytes / (1024 ** 2), 3),
            "phase2_mb": round(p2_bytes / (1024 ** 2), 3),
            "zerostate_total_mb": round((p1_bytes + p2_bytes) / (1024 ** 2), 3),
            "tailreplay_total_mb": round(tr_aud["total_logical_bytes"] / (1024 ** 2), 3),
            "tailreplay_vs_zerostate_payload_x": round(tr_aud["total_logical_bytes"] / max(1, zs_aud["total_logical_bytes"]), 3),
            "tailreplay_qbudget_total_mb": round(tr_qb_aud["total_logical_bytes"] / (1024 ** 2), 3),
            "tailreplay_qbudget_vs_zerostate_payload_x": round(tr_qb_aud["total_logical_bytes"] / max(1, zs_aud["total_logical_bytes"]), 3),
            "compute_alone_ms": round(comp_med, 3),
            "h2d_total_alone_ms": round(h2d_med, 3),
            "h2d_effective_gb_s": round(((p1_bytes + p2_bytes) / 1e9) / max(1e-6, h2d_med / 1000.0), 2),
            "concurrent_e2e_ms": round(conc_med, 3),
            "exposed_pcie_stall_ms": round(exposed_stall, 3),
            "true_dma_overlap_pct": round(true_dma_ovl_pct, 2),
            "gantt_median": med_g,
            "true_concurrent_dma_overlap_ms": med_g["true_concurrent_dma_overlap_ms"],
            "gantt_hardware_overlap_pct": med_g["gantt_hardware_overlap_pct"],
            "causal_proof": {
                "stage0_started_before_p1_done": s0_before_p1,
                "phase2_finished_before_stage2": p2_before_s2,
                "gantt_hw_overlap_ge_50pct": hw_ovl_ge_50,
                "exposed_stall_le_2p5ms": bool(exposed_stall <= 2.5),
                "true_dma_overlap_ge_75pct": bool(true_dma_ovl_pct >= 75.0),
                "g3d3_pass": g3d3_pass,
            },
            "raw_compute_alone_ms": [round(x, 3) for x in t_comp_list],
            "raw_h2d_alone_ms": [round(x, 3) for x in t_h2d_list],
            "raw_concurrent_e2e_ms": [round(x, 3) for x in t_conc_list],
            "gantt_all_repeats": gantt_repeats,
            "zerostate_cache_audit": zs_aud,
            "tailreplay_trailing_kv_all_audit": tr_aud,
            "tailreplay_qbudget_kv_all_plus_cent_audit": tr_qb_aud,
        }
        results.append(row)
        print(
            f"[G3D-3:{adp.family} L={L_target} K={K}] comp={comp_med:.2f}ms h2d={h2d_med:.2f}ms ({row['h2d_effective_gb_s']:.1f}GB/s) "
            f"conc={conc_med:.2f}ms | stall={exposed_stall:.2f}ms ovl={true_dma_ovl_pct:.1f}% "
            f"hw_ovl={med_g['gantt_hardware_overlap_pct']:.1f}% ({med_g['true_concurrent_dma_overlap_ms']:.2f}ms) | "
            f"p1={med_g['phase1_h2d']} s0a={med_g['stage0_pre_sdpa']} p2={med_g['phase2_h2d']} s1={med_g['stage1']} | "
            f"PASS={g3d3_pass}",
            flush=True,
        )

        del cpu_p1_K, cpu_p1_V, gpu_p1_K, gpu_p1_V, cpu_cent_q, cpu_cent_s, gpu_cent_q, gpu_cent_s
        del cpu_p2_K, cpu_p2_V, gpu_p2_K, gpu_p2_V, pcs, delta_pos_vec, shift_cos, shift_sin
        gc.collect()
        torch.cuda.empty_cache()

    del Hp0, Cp0, KVp0, long_pool_ids, base_ctx_ids
    torch.cuda.empty_cache()
    return results


# ============================================================================
# 6. PART B (G3D-4): ZEROSTATE-V1 + 4 NON-STRAWMAN FAITHFUL TAIL-REPLAY VARIANTS
# ============================================================================

@torch.inference_mode()
def run_zerostate_v1_unified(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int,
    sels_zs: List[List[int]], is_hot_chunks: List[bool],
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
) -> Tuple[Dict, Dict, Dict, float, float, float, Optional[torch.Tensor]]:
    """Exact ZeroState_V1_Unified (100% identical to R3B: 0 B rec/href/kv_first, -inf cold-slot mask, Freeze L_char=0)."""
    dev = adp.dev
    K = len(pcs)
    L_ctx = sum(pc["len"] for pc in pcs)

    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    has_cold = any(not h for h in is_hot_chunks)
    first_valid_mask: Optional[torch.Tensor] = None
    if has_cold:
        first_valid_mask = torch.zeros((L_sys + L_ctx,), dtype=torch.bool, device=dev)
        first_valid_mask[:L_sys] = True

    cp, tot_packed, tot_sel, n_bypassed = L_sys, 0, 0, 0
    for c_idx, pc in enumerate(pcs):
        L_c = pc["len"]
        sel = sels_zs[c_idx]
        tot_sel += len(sel)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=False)
        tot_packed += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (len(p_pos) > 0 and p_pos[0] == 0)

        if has_cold and (not is_hot_chunks[c_idx]):
            assert first_valid_mask is not None
            n_bypassed += 1
            pay_c = w_mask_t[0] > 0.5
            first_valid_mask[cp + p_pos_t[pay_c]] = True
            h_sel = adp.embed(pc["ids"][:, p_pos_t])
            for li in range(adp.first_attn_layer + 1):
                if li in adp.rec_set:
                    h_sel, Ho, co = adp.run_rec_layer(
                        li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t
                    )
                    Hm[li], Cm[li] = Ho, co
                else:
                    Kp, Vp = KVm[li]
                    K_zero = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                    V_zero = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                    h_sel, Ka, Va, _ = adp.run_attn_layer(
                        li, h_sel, p_pos_t, cp, Kp, Vp, K_zero, V_zero,
                        write_mask=w_mask_t, kv_valid_mask=first_valid_mask[: cp + L_c],
                    )
                    KVm[li] = (Ka, Va)
        else:
            if first_valid_mask is not None:
                first_valid_mask[cp : cp + L_c] = True
            h_full = adp.embed(pc["ids"])
            for li in range(adp.first_attn_layer + 1):
                if li in adp.rec_set:
                    h_full, Ho, co = adp.run_rec_layer(li, h_full, Hm[li], Cm[li])
                    Hm[li], Cm[li] = Ho, co
                else:
                    Kp, Vp = KVm[li]
                    vm_cur = first_valid_mask[: cp + L_c] if first_valid_mask is not None else None
                    h_full, Ka, Va, _ = adp.run_attn_layer(li, h_full, None, cp, Kp, Vp, kv_valid_mask=vm_cur)
                    KVm[li] = (Ka, Va)
            h_sel = h_full[:, p_pos_t, :]
            del h_full

        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co = adp.run_rec_layer(
                    li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t
                )
                Hm[li], Cm[li] = Ho, co
            else:
                Ks, Vd = shifted_kvs[c_idx][li]
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVm[li] = (Ka, Va)
        cp += L_c

    ret_vm = first_valid_mask if (first_valid_mask is not None and not bool(first_valid_mask.all().item())) else None
    return Hm, Cm, KVm, tot_packed / max(1, L_ctx), tot_sel / max(1, L_ctx), n_bypassed / max(1, K), ret_vm


@torch.inference_mode()
def run_tailreplay_trailing(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int,
    shifted_kvs_all: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    keep_ratio: float = KEEP_RATIO,
) -> Tuple[Dict, Dict, Dict, float, float]:
    """
    100% BIT-FOR-BIT EXACT MATCH to R3A v2 `tail_replay` (arXiv:2608.30310, r3a:2715-2738)!
    Skips full Stage-1 recomputation completely; replays ONLY the trailing `w_tail = min(L_c, max(64, round(keep_ratio*L_c)))`
    contiguous tokens of each chunk through ALL layers `0..n_layers-1` using cached shifted `kv_first + kv_doc`!
    Used for both `TailReplay_Trailing_r15` (r=0.15) and 2x iso-FLOP steelman `TailReplay_Trailing_r30` (r=0.30)!
    """
    dev = adp.dev
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    cp, tot_rep = L_sys, 0
    for c_idx, pc in enumerate(pcs):
        L_c = pc["len"]
        w_tail = min(L_c, max(64, int(round(keep_ratio * L_c))))
        t_start = L_c - w_tail
        tot_rep += w_tail
        sidx = torch.arange(t_start, L_c, dtype=torch.long, device=dev)
        h = adp.embed(pc["ids"][:, t_start:])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, Ho, co = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                Hm[li], Cm[li] = Ho, co
            else:
                Ks, Vd = shifted_kvs_all[c_idx][li]
                Kp, Vp = KVm[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, sidx, cp, Kp, Vp, Ks, Vd)
                KVm[li] = (Ka, Va)
        cp += L_c
    frac = tot_rep / max(1, L_ctx)
    return Hm, Cm, KVm, frac, frac


def build_headtail_selections(lens: Sequence[int], keep_ratio: float = KEEP_RATIO, w_head: int = 4) -> List[List[int]]:
    """Query-agnostic `w_head=4` chunk-opening seam + trailing remainder up to `round(keep_ratio * L_c)` (0 centroids!)."""
    out: List[List[int]] = []
    for L_c in lens:
        wh = min(w_head, int(L_c))
        target = max(wh, min(int(L_c), int(round(keep_ratio * int(L_c)))))
        n_tail = target - wh
        sel = list(range(wh)) + (list(range(max(wh, int(L_c) - n_tail), int(L_c))) if n_tail > 0 else [])
        out.append(sel)
    return out


@torch.inference_mode()
def run_tailreplay_selected_all_layers(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int,
    sels_per_chunk: List[List[int]],
    shifted_kvs_all: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
) -> Tuple[Dict, Dict, Dict, float, float]:
    """
    Non-strawman all-layer Stage-1-skip Tail-Replay executor (`TailReplay_HeadTail_r15` &
    `TailReplay_QBudget_AllLayers_r15` steelman):
      - ZERO 100%-token Stage-1 recomputation! Reuses cached `kv_first + kv_doc` (0 B rec, 0 B h_ref).
      - Replays ONLY the selected `r=15%` tokens `p_pos_t` (with `write_preroll=False`, `Freeze L_char=0`)
        across ALL layers `0..n_layers-1` so shallow recurrent layers `0..L_first-1` are NEVER frozen at Hp0!
    """
    dev = adp.dev
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    cp, tot_packed, tot_sel = L_sys, 0, 0
    for c_idx, pc in enumerate(pcs):
        L_c = pc["len"]
        sel = sels_per_chunk[c_idx]
        tot_sel += len(sel)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=False)
        tot_packed += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (len(p_pos) > 0 and p_pos[0] == 0)

        h_sel = adp.embed(pc["ids"][:, p_pos_t])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co = adp.run_rec_layer(
                    li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t
                )
                Hm[li], Cm[li] = Ho, co
            else:
                Ks, Vd = shifted_kvs_all[c_idx][li]
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVm[li] = (Ka, Va)
        cp += L_c

    return Hm, Cm, KVm, tot_packed / max(1, L_ctx), tot_sel / max(1, L_ctx)


# ============================================================================
# 7. GENUINE OFFICIAL BENCHMARK LOADERS (IDENTICAL TO R3B ROWS 0..9!)
# ============================================================================

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score_qa(pred: str, golds: List[str]) -> float:
    pred = pred.split("\n")[0].strip()
    best = 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks:
            best = max(best, float(p_toks == g_toks))
            continue
        common = Counter(p_toks) & Counter(g_toks)
        ns = sum(common.values())
        if ns == 0:
            continue
        prec, rec = ns / len(p_toks), ns / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def ruler_string_match_all(pred: str, refs: List[str]) -> float:
    pl = pred.lower()
    if not refs:
        return 0.0
    return sum(1.0 for r in refs if str(r).lower() in pl) / float(len(refs))


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task in LONGBENCH_TASKS:
        return f1_score_qa(pred, item["answers"])
    return ruler_string_match_all(pred, item["outputs"])


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    lp_r, lp_c = F.log_softmax(ref_span_lgs, dim=-1), F.log_softmax(cand_span_lgs, dim=-1)
    return max(0.0, float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()))


def paired_stats(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n = min(len(aa), len(bb))
    if n == 0:
        return {"n": 0, "diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "boot_p_one": 1.0, "wilcoxon_p_two": 1.0, "wilcoxon_p_gt": 1.0}
    diffs = aa[:n] - bb[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diffs[idx].mean(axis=1)
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) == 0:
        w_two, w_gt = 1.0, 1.0
    else:
        try:
            w_two = float(wilcoxon(diffs, alternative="two-sided", zero_method="wilcox").pvalue)
            w_gt = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        except Exception:
            w_two, w_gt = 1.0, 1.0
    return {
        "n": int(n),
        "diff": round(float(diffs.mean()), 3),
        "ci_lo": round(float(np.percentile(bm, 2.5)), 3),
        "ci_hi": round(float(np.percentile(bm, 97.5)), 3),
        "boot_p_one": round(float((bm <= 0.0).mean()), 5),
        "wilcoxon_p_two": round(w_two, 6),
        "wilcoxon_p_gt": round(w_gt, 6),
    }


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


def load_official_longbench(tasks: Tuple[str, ...], n_samples: int) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    from huggingface_hub import hf_hub_download, HfApi
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    try:
        lb_sha = HfApi().dataset_info("THUDM/LongBench").sha
    except Exception:
        lb_sha = "unknown"
    bmarks: Dict[str, List[Dict]] = {}
    with zipfile.ZipFile(zpath, "r") as zf:
        for task in tasks:
            items = []
            with zf.open(f"data/{task}.jsonl") as f:
                for idx, line in enumerate(f):
                    if len(items) >= n_samples:
                        break
                    row = json.loads(line.decode("utf-8"))
                    chunks = split_longbench_natural_chunks(row["context"])
                    items.append({
                        "id": f"longbench_{task}_row{idx}",
                        "chunks": chunks,
                        "input": row["input"].strip(),
                        "answers": list(row["answers"]),
                        "orig_words": len(row["context"].split()),
                    })
            assert len(items) == n_samples
            bmarks[task] = items
    meta = {
        "source_repo": "THUDM/LongBench",
        "source_revision": lb_sha,
        "pinned_revision": lb_sha,
        "untruncated_rows": f"0..{n_samples-1}",
    }
    return bmarks, meta


def parse_official_ruler_prompt(task: str, row: Dict[str, Any]) -> Tuple[str, str, str, str]:
    inp: str = str(row["input"])
    if "context" in row and isinstance(row["context"], str) and len(row["context"]) > 100 and row["context"] in inp:
        c_pos = inp.find(row["context"])
        pre_str, ctx_str, suf_str = inp[:c_pos], row["context"], inp[c_pos + len(row["context"]) :]
    else:
        if task == "niah_multikey_2":
            p_end = inp.index("\n") + 1
            q_pos = inp.rfind("\nWhat ")
            assert q_pos > p_end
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

    assert pre_str + ctx_str + q_str + ans_pref == inp
    assert len(ctx_str) >= 0.65 * len(inp)
    return pre_str, ctx_str, q_str, ans_pref


def split_ruler_context_lossless(ctx_str: str, task: str, k_chunks: int) -> List[str]:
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
    assert "".join(chunks) == ctx_str and all(len(c.strip()) > 0 for c in chunks)
    return chunks


def _try_hf_ruler_lighteval(tasks: Tuple[str, ...], seq_len: int, n_samples: int):
    from huggingface_hub import hf_hub_download, HfApi
    le_repo = f"lighteval/RULER-{seq_len}-Qwen-3"
    hf_cache_dir = str(TMP_DIR / "hf_cache") if Path("/kaggle/working").exists() else None
    try:
        import pandas as pd
        import pyarrow  # noqa: F401
        sha = HfApi().dataset_info(le_repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(le_repo, f"data/{task}-00000-of-00001.parquet", repo_type="dataset", cache_dir=hf_cache_dir)
            df = pd.read_parquet(p)
            rows = []
            for idx in range(min(n_samples, len(df))):
                r = df.iloc[idx]
                outs = r["outputs"].tolist() if hasattr(r["outputs"], "tolist") else list(r["outputs"])
                rows.append({"index": int(r.get("index", idx)), "input": str(r["input"]), "outputs": [str(x) for x in outs]})
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return (raw_by_task, {
            "source_method": "Priority1_Official_HF_LightEval",
            "source_repo": le_repo,
            "source_revision": sha,
            "pinned_revision": sha,
            "seq_len": seq_len,
        }), ""
    except Exception as e:
        return None, f"{le_repo}: {type(e).__name__}: {str(e)[:120]}"


def _try_hf_ruler_aldjalkdf(tasks: Tuple[str, ...], seq_len: int, n_samples: int):
    from huggingface_hub import hf_hub_download, HfApi
    repo = "aldjalkdf/ruler"
    hf_cache_dir = str(TMP_DIR / "hf_cache") if Path("/kaggle/working").exists() else None
    try:
        sha = HfApi().dataset_info(repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(repo, f"{task}/validation_{seq_len}.jsonl", repo_type="dataset", cache_dir=hf_cache_dir)
            with open(p, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for _, line in zip(range(n_samples), f)]
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return (raw_by_task, {
            "source_method": "Priority2_Official_HF_Mirror",
            "source_repo": repo,
            "source_revision": sha,
            "pinned_revision": sha,
            "seq_len": seq_len,
        }), ""
    except Exception as e:
        return None, f"{repo}: {type(e).__name__}: {str(e)[:120]}"


def _try_hf_ruler_tturing(tasks: Tuple[str, ...], seq_len: int, n_samples: int):
    from huggingface_hub import hf_hub_download, HfApi
    repo = "tturing/ruler-500-llama2"
    hf_cache_dir = str(TMP_DIR / "hf_cache") if Path("/kaggle/working").exists() else None
    try:
        sha = HfApi().dataset_info(repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(repo, f"{seq_len}/data/{task}/validation.jsonl", repo_type="dataset", cache_dir=hf_cache_dir)
            with open(p, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for _, line in zip(range(n_samples), f)]
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return (raw_by_task, {
            "source_method": "Priority3_Official_HF_Mirror",
            "source_repo": repo,
            "source_revision": sha,
            "pinned_revision": sha,
            "seq_len": seq_len,
        }), ""
    except Exception as e:
        return None, f"{repo}: {type(e).__name__}: {str(e)[:120]}"


def load_official_ruler(
    tasks: Tuple[str, ...], seq_len: int, n_samples: int, k_chunks: int
) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    errors: List[str] = []
    res = None
    for fn in (
        lambda: _try_hf_ruler_lighteval(tasks, seq_len, n_samples),
        lambda: _try_hf_ruler_aldjalkdf(tasks, seq_len, n_samples),
        lambda: _try_hf_ruler_tturing(tasks, seq_len, n_samples),
    ):
        cand, err = fn()
        if cand is not None:
            res = cand
            break
        errors.append(err)
    if res is None:
        raise RuntimeError("FATAL: All official RULER sources failed! Errors: " + " | ".join(errors))
    raw_by_task, meta = res

    bmarks: Dict[str, List[Dict]] = {}
    task_char_stats: Dict[str, Dict[str, Any]] = {}
    for task in tasks:
        items = []
        for idx, row in enumerate(raw_by_task[task]):
            pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt(task, row)
            chunks = split_ruler_context_lossless(ctx_s, task, k_chunks)
            outs = [str(x) for x in row["outputs"]]
            items.append({
                "id": f"ruler_{seq_len}_{task}_idx{row.get('index', idx)}",
                "pre_str": pre_s,
                "chunks": chunks,
                "question_str": q_s,
                "answer_prefix_str": ans_p,
                "outputs": outs,
                "orig_chars": len(row["input"]),
            })
        char_lens = [it["orig_chars"] for it in items]
        mean_orig_chars = float(np.mean(char_lens))
        min_orig_chars = int(min(char_lens))
        task_char_stats[task] = {"mean_orig_chars": round(mean_orig_chars, 1), "min_orig_chars": min_orig_chars}
        if seq_len >= 8192:
            assert mean_orig_chars >= 12000.0 and min_orig_chars >= 12000, (
                f"FATAL 8K length guard failed on {task}: mean={mean_orig_chars:.1f}, min={min_orig_chars}"
            )
        bmarks[task] = items
    meta["k_chunks"] = k_chunks
    meta["task_char_stats"] = task_char_stats
    return bmarks, meta


def compute_content_sha_lock(
    benchmarks: Dict[str, List[Dict]], lb_meta: Dict[str, Any], ru_meta: Dict[str, Any], tasks_order: Tuple[str, ...] = ALL_TASKS
) -> str:
    payload = {
        "longbench_source": {
            "source_repo": lb_meta.get("source_repo"),
            "pinned_revision": lb_meta.get("pinned_revision", lb_meta.get("source_revision")),
        },
        "ruler_source": {
            "source_repo": ru_meta.get("source_repo"),
            "pinned_revision": ru_meta.get("pinned_revision", ru_meta.get("source_revision")),
        },
        "tasks": {
            t: [
                [
                    it.get("id"), it.get("chunks"), it.get("pre_str"), it.get("question_str"),
                    it.get("answer_prefix_str"), it.get("input"), it.get("answers"), it.get("outputs"),
                ]
                for it in benchmarks[t]
            ]
            for t in tasks_order
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def build_official_prompt(family: str, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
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
        return f"<|im_start|>user\n{pre_s}", f"{q_s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{ans_p}"
    return f"<|start_of_role|>user<|end_of_role|>{pre_s}", f"{q_s}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>{ans_p}"


# ============================================================================
# 8. PART B METHODS, MACRO SUMMARY & PER-GPU PARALLEL WORKER
# ============================================================================

METHODS = [
    "full_prefill",
    "ZeroState_V1_Unified",
    "TailReplay_Trailing_r15",
    "TailReplay_Trailing_r30",
    "TailReplay_HeadTail_r15",
    "TailReplay_QBudget_AllLayers_r15",
]

MAX_NEW_BY_TASK = {
    "2wikimqa": 24,
    "hotpotqa": 24,
    "niah_multikey_2": 16,
    "vt": 40,
    "cwe": 72,
    "fwe": 28,
}


def compute_macro_summary(per_task: Dict[str, Any], tasks_order: Tuple[str, ...] = ALL_TASKS) -> Dict[str, Any]:
    def _pool(mname: str, sub_tasks: Tuple[str, ...]) -> List[float]:
        out: List[float] = []
        for t in sub_tasks:
            out.extend(100.0 * x for x in per_task[t][mname]["raw_scores"])
        return out

    def _build_block(sub_tasks: Tuple[str, ...]) -> Dict[str, Any]:
        block: Dict[str, Any] = {}
        or_m = float(np.mean([per_task[t]["full_prefill"]["score_pct"] for t in sub_tasks]))
        zs_pool = _pool("ZeroState_V1_Unified", sub_tasks)
        for m in METHODS:
            all_s = _pool(m, sub_tasks)
            sc = float(np.mean([per_task[t][m]["score_pct"] for t in sub_tasks]))
            sk = float(np.mean([per_task[t][m]["span_kl"] for t in sub_tasks]))
            tk = float(np.mean([per_task[t][m]["tok0_kl"] for t in sub_tasks]))
            rp = float(np.mean([per_task[t][m]["actual_rep_pct"] for t in sub_tasks]))
            sp = float(np.mean([per_task[t][m]["selected_tok_pct"] for t in sub_tasks]))
            entry: Dict[str, Any] = {
                "n_total": len(all_s),
                "macro_score_pct": round(sc, 2),
                "pct_of_oracle": round(100.0 * sc / max(or_m, 1e-6), 2),
                "macro_span_kl": round(sk, 5),
                "macro_tok0_kl": round(tk, 5),
                "actual_rep_pct": round(rp, 2),
                "selected_tok_pct": round(sp, 2),
                "vs_full_prefill": paired_stats(all_s, _pool("full_prefill", sub_tasks)),
                "vs_zerostate_v1_unified": paired_stats(all_s, zs_pool),
                "vs_tailreplay_trailing_r15": paired_stats(all_s, _pool("TailReplay_Trailing_r15", sub_tasks)),
                "vs_tailreplay_trailing_r30": paired_stats(all_s, _pool("TailReplay_Trailing_r30", sub_tasks)),
                "vs_tailreplay_headtail_r15": paired_stats(all_s, _pool("TailReplay_HeadTail_r15", sub_tasks)),
                "vs_tailreplay_qbudget_alllayers": paired_stats(all_s, _pool("TailReplay_QBudget_AllLayers_r15", sub_tasks)),
            }
            if m == "ZeroState_V1_Unified":
                entry["stage1_bypass_frac"] = round(float(np.mean([per_task[t]["mean_stage1_bypass_frac"] for t in sub_tasks])), 4)
            block[m] = entry
        return block

    return {
        "overall_6task_n60": _build_block(tasks_order),
        "longbench_2_n20": _build_block(LONGBENCH_TASKS),
        "ruler_8k_4_n40": _build_block(RULER_TASKS),
    }


def run_worker(
    gpu_id: int, family: str, model_id: str, benchmarks: Dict[str, List[Dict]],
    bench_meta: Dict[str, Any], sha_lock: str, out_path: str,
):
    set_worker_xdg_tmp(gpu_id)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:{family}]"
    t0 = time.perf_counter()

    def save_ckpt(d: Dict[str, Any]):
        Path(out_path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    print(f"{tag} Loading {model_id} FP16 on {torch.cuda.get_device_name(gpu_id)}...", flush=True)
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if family == "qwen35":
        mdl = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa"
        )
    else:
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa"
        )
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)
    w_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)

    # STEP 0: Strict L_A == 1 neutral delimiter anchor
    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(neut_ids.shape[1])
    assert L_A == 1, f"FATAL: Neutral anchor L_A != 1 on {family}: got {L_A}"
    anchor_tid = int(neut_ids[0, 0].item())
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, L_A)

    # STEP 1: Upfront HF-Equiv Gate (KL < 1e-3, tf50 >= 48/50, L=2500 < 1e-3, exit_opt < 1e-5, zero view-leak)
    hf_eq = run_mandatory_hf_equiv_gate(adp, neutral_anchor, n_gen=50)
    print(
        f"{tag} [HF-Equiv PASS] KL={hf_eq['kl_my_vs_hf']:.2e} tf50_KL={hf_eq['tf50_mean_kl']:.2e} "
        f"tf50_top1={hf_eq['tf50_top1_exact_matches']}/50 greedy50={hf_eq['greedy_50_exact_matches']}/{hf_eq['greedy_50_total']} "
        f"exit_opt={hf_eq['exit_opt_max_diff']:.1e}",
        flush=True,
    )

    res: Dict[str, Any] = {
        "suite": SUITE_TAG,
        "family": family,
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(gpu_id),
        "model_vram_gb": round(w_gb, 3),
        "sha_lock": sha_lock,
        "neutral_anchor": {"text": "\\n", "token_id": anchor_tid, "L_A": L_A},
        "hf_equiv_check": hf_eq,
        "benchmarks_meta": bench_meta,
        "tasks": list(ALL_TASKS),
        "n_samples_per_task": N_SAMPLES,
        "methods": list(METHODS),
    }
    save_ckpt(res)

    # STEP 2 (PART A — G3D-3): True Hardware Concurrent 2-Phase PCIe Async Gantt (4K / 8K / 12K)
    print(f"{tag} [Part A / G3D-3] Running 2-Phase Concurrent PCIe Async Gantt (4K/8K/12K, 2 non-default streams)...", flush=True)
    seed_text = "\n\n".join(benchmarks["hotpotqa"][0]["chunks"])
    g3d3_rows = run_2phase_pcie_async_gantt_g3d3(adp, neutral_anchor, seed_text=seed_text, n_warmup=2, n_repeats=7)
    res["part_a_g3d3_pcie_async_gantt"] = g3d3_rows
    res["part_a_g3d3_all_pass"] = all(r["causal_proof"]["g3d3_pass"] for r in g3d3_rows)
    save_ckpt(res)

    # STEP 3 (PART B — G3D-4): Faithful Tail-Replay vs ZeroState-V1 Accuracy & Storage Audit (n=60 official prompts!)
    print(f"{tag} [Part B / G3D-4] Running 60-prompt Official Shootout (ZeroState-V1 vs Tail-Replay variants)...", flush=True)
    per_task: Dict[str, Any] = {}
    all_sample_ids: List[str] = []
    cache_audited = False

    for task in ALL_TASKS:
        t_tk = time.perf_counter()
        mnew = MAX_NEW_BY_TASK[task]
        items = benchmarks[task]
        scores = {m: [] for m in METHODS}
        span_kls = {m: [] for m in METHODS}
        tok0_kls = {m: [] for m in METHODS}
        rep_ratios = {m: [] for m in METHODS}
        sel_ratios = {m: [] for m in METHODS}
        sample_ids: List[str] = []
        ctx_lens: List[int] = []
        raw_bypass_fracs: List[float] = []

        for idx, item in enumerate(items):
            sample_ids.append(item["id"])
            all_sample_ids.append(item["id"])
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            raw_c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            c_list = merge_short_chunks_lossless(raw_c_list, min_len=16)
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            L_all = int(all_ids.shape[1])
            ctx_lens.append(L_all)

            # 1. Exact Full-Prefill Oracle
            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, ref_span = adp.greedy_decode_and_span_logits(
                Ho, Co, KVo, suf_ids, start_pos=L_all, max_new=mnew, compute_own_span=True
            )
            tf_ids = gen_or[:24]
            lp0_or = F.log_softmax(lg0_or, dim=-1)
            p0_or = lp0_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0)
            tok0_kls["full_prefill"].append(0.0)
            rep_ratios["full_prefill"].append(1.0)
            sel_ratios["full_prefill"].append(1.0)
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            # 2. Prefix prefill + anchored chunk compilation
            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_chunk_bundle(adp, ci, neutral_anchor) for ci in c_list]
            lens = [pc["len"] for pc in pcs]
            cp_end = L_sys + sum(lens)

            if not cache_audited:
                zs_pl = [{"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "centroids": pc["centroids"]} for pc in pcs]
                tr_kv_pl = [{"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "kv_first": pc["kv_first"]} for pc in pcs]
                tr_qb_pl = [{"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "kv_first": pc["kv_first"], "centroids": pc["centroids"]} for pc in pcs]
                zs_a = audit_cache_object(zs_pl, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=True, max_centroid_frac=0.010)
                tr_kv_a = audit_cache_object(tr_kv_pl, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
                tr_qb_a = audit_cache_object(tr_qb_pl, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False)
                ratio_kv_x = tr_kv_a["total_logical_bytes"] / max(1, zs_a["total_logical_bytes"])
                ratio_qb_x = tr_qb_a["total_logical_bytes"] / max(1, zs_a["total_logical_bytes"])
                res["part_b_cache_storage_audit"] = {
                    "sample_ctx_toks": sum(lens),
                    "zerostate_v1_tile16_int8": zs_a,
                    "tail_replay_trailing_kv_all": tr_kv_a,
                    "tail_replay_qbudget_kv_all_plus_cent": tr_qb_a,
                    "tail_replay_trailing_vs_zerostate_ratio_x": round(ratio_kv_x, 3),
                    "tail_replay_qbudget_vs_zerostate_ratio_x": round(ratio_qb_x, 3),
                }
                print(
                    f"{tag} [Cache Audit PASS] ZeroState={zs_a['total_logical_bytes']/1e6:.2f}MB "
                    f"(rec=0B, href=0B, kv_first=0B, cent={zs_a['centroid_pct_of_full_kv']:.3f}%) vs "
                    f"TR_kv_all={tr_kv_a['total_logical_bytes']/1e6:.2f}MB ({ratio_kv_x:.3f}x) vs "
                    f"TR_qbudget={tr_qb_a['total_logical_bytes']/1e6:.2f}MB ({ratio_qb_x:.3f}x)",
                    flush=True,
                )
                cache_audited = True

            # 3. Shifted KVs (incl. kv_first for Tail-Replay) + Early-Exit PagedRoute probe + HeadTail selections
            shifted_all = build_shifted_kvs(adp, pcs, L_sys, include_first=True)
            tile_scores_ee = run_early_exit_paged_probe_v1(
                adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_all, use_exit_layer_opt=True
            )
            sels_zs, is_hot_zs, _, _ = allocate_block16_zerotile(
                tile_scores_ee, lens, tile_tokens=adp.tile_tokens, keep_ratio=KEEP_RATIO,
                block_size=BLOCK_SIZE, w_head=4, w_tail=4, hot_chunk_bypass=True,
            )
            sels_headtail = build_headtail_selections(lens, keep_ratio=KEEP_RATIO, w_head=4)

            def _eval_and_record(mname: str, Hm, Cm, KVm, r_pack: float, r_sel: float, first_vm: Optional[torch.Tensor] = None):
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(
                    Hm, Cm, KVm, suf_ids, start_pos=cp_end, max_new=mnew, tf_ref_ids=tf_ids,
                    first_layer_valid_mask=first_vm,
                )
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                rep_ratios[mname].append(r_pack)
                sel_ratios[mname].append(r_sel)
                del Hm, Cm, KVm

            # Method 2: ZeroState_V1_Unified (exact R3B parity!)
            Hm, Cm, KVm, rp, rs, bf, fvm = run_zerostate_v1_unified(
                adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_zs, is_hot_zs, shifted_all
            )
            raw_bypass_fracs.append(round(bf, 4))
            _eval_and_record("ZeroState_V1_Unified", Hm, Cm, KVm, rp, rs, first_vm=fvm)

            # Method 3: TailReplay_Trailing_r15 (exact R3A v2 / arXiv:2608.30310 trailing r=15% across 0..N-1!)
            Hm, Cm, KVm, rp, rs = run_tailreplay_trailing(adp, Hp0, Cp0, KVp0, pcs, L_sys, shifted_all, keep_ratio=0.15)
            _eval_and_record("TailReplay_Trailing_r15", Hm, Cm, KVm, rp, rs)

            # Method 4: TailReplay_Trailing_r30 (stronger 2x iso-FLOP trailing steelman: r=30% across 0..N-1!)
            Hm, Cm, KVm, rp, rs = run_tailreplay_trailing(adp, Hp0, Cp0, KVp0, pcs, L_sys, shifted_all, keep_ratio=0.30)
            _eval_and_record("TailReplay_Trailing_r30", Hm, Cm, KVm, rp, rs)

            # Method 5: TailReplay_HeadTail_r15 (query-agnostic w_head=4 + trailing remainder to r=15% across 0..N-1!)
            Hm, Cm, KVm, rp, rs = run_tailreplay_selected_all_layers(
                adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_headtail, shifted_all
            )
            _eval_and_record("TailReplay_HeadTail_r15", Hm, Cm, KVm, rp, rs)

            # Method 6: TailReplay_QBudget_AllLayers_r15 (strongest query-aware Stage-1-skip steelman across 0..N-1!)
            Hm, Cm, KVm, rp, rs = run_tailreplay_selected_all_layers(
                adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_zs, shifted_all
            )
            _eval_and_record("TailReplay_QBudget_AllLayers_r15", Hm, Cm, KVm, rp, rs)

            del shifted_all, pcs, Hp0, Cp0, KVp0
            if (idx + 1) % 5 == 0:
                gc.collect()
            torch.cuda.empty_cache()

        tsum: Dict[str, Any] = {
            "n": len(items),
            "sample_ids": sample_ids,
            "avg_ctx_toks": round(float(np.mean(ctx_lens)), 1),
            "mean_stage1_bypass_frac": round(float(np.mean(raw_bypass_fracs)), 4),
            "raw_bypass_fracs": raw_bypass_fracs,
        }
        or_pct = 100.0 * float(np.mean(scores["full_prefill"]))
        zs_pct_l = [100.0 * x for x in scores["ZeroState_V1_Unified"]]
        for m in METHODS:
            s_pct = [100.0 * x for x in scores[m]]
            tsum[m] = {
                "n": len(s_pct),
                "score_pct": round(float(np.mean(s_pct)), 2),
                "pct_of_oracle": round(100.0 * float(np.mean(s_pct)) / max(or_pct, 1e-6), 2),
                "span_kl": round(float(np.mean(span_kls[m])), 5),
                "tok0_kl": round(float(np.mean(tok0_kls[m])), 5),
                "actual_rep_pct": round(100.0 * float(np.mean(rep_ratios[m])), 2),
                "selected_tok_pct": round(100.0 * float(np.mean(sel_ratios[m])), 2),
                "vs_zerostate_v1_unified": paired_stats(s_pct, zs_pct_l),
                "raw_scores": [round(x, 4) for x in scores[m]],
                "raw_span_kls": [round(x, 5) for x in span_kls[m]],
                "raw_tok0_kls": [round(x, 5) for x in tok0_kls[m]],
                "raw_reps": [round(x, 4) for x in rep_ratios[m]],
                "raw_sels": [round(x, 4) for x in sel_ratios[m]],
            }
        per_task[task] = tsum
        res["part_b_per_task"] = per_task
        print(
            f"{tag} [{task}] DONE ({(time.perf_counter()-t_tk)/60:.1f}m) | "
            f"Or={tsum['full_prefill']['score_pct']:.1f} ZS={tsum['ZeroState_V1_Unified']['score_pct']:.1f} | "
            f"TR15={tsum['TailReplay_Trailing_r15']['score_pct']:.1f} TR30={tsum['TailReplay_Trailing_r30']['score_pct']:.1f} "
            f"TR_HT={tsum['TailReplay_HeadTail_r15']['score_pct']:.1f} TR_QB_All={tsum['TailReplay_QBudget_AllLayers_r15']['score_pct']:.1f}",
            flush=True,
        )
        save_ckpt(res)

    res["part_b_all_60_sample_ids"] = all_sample_ids
    res["part_b_macro"] = compute_macro_summary(per_task, ALL_TASKS)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} R3D-PART2 COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)
    m60 = res["part_b_macro"]["overall_6task_n60"]
    for m in METHODS:
        r = m60[m]
        print(
            f"  {tag} {m:32s} | {r['macro_score_pct']:6.2f}% ({r['pct_of_oracle']:5.1f}% Or) | "
            f"sKL={r['macro_span_kl']:.4f} t0KL={r['macro_tok0_kl']:.4f} | "
            f"vs_ZS={r['vs_zerostate_v1_unified']['diff']:+6.2f} "
            f"(wp={r['vs_zerostate_v1_unified']['wilcoxon_p_two']:.5f})",
            flush=True,
        )


# ============================================================================
# 9. LOCAL CPU SELF-TEST (VERIFY EVERY GATE, INTERVAL GEOMETRY & OFFICIAL DATA!)
# ============================================================================

def run_cpu_selftest():
    print("[CPU Self-Test R3D-P2] Running full forensic, geometry, storage & official-data checks...", flush=True)

    # 1. Interval-union hardware overlap geometry check (G3D-3)
    dma_ovl = [(0.0, 2.0), (2.0, 6.0)]
    comp_ovl = [(0.1, 3.0), (3.1, 8.0), (8.2, 20.0)]
    ov_ms = interval_union_overlap(dma_ovl, comp_ovl)
    dma_len = interval_union_len(dma_ovl)
    assert abs(dma_len - 6.0) < 1e-6 and abs(ov_ms - 5.8) < 1e-6, f"Interval overlap bug: {ov_ms}/{dma_len}"
    # Disjoint (serialized R3A v2 bug) MUST report 0.0 ms hardware overlap!
    assert interval_union_overlap([(0.0, 6.0)], [(6.0, 20.0)]) == 0.0

    # 2. Zero view-leak check on new_conv slice
    big = torch.randn(1, 512, 2048)
    new_conv = big[:, :, -3:].detach().contiguous().clone()
    assert new_conv.untyped_storage().nbytes() == new_conv.numel() * new_conv.element_size()
    del big

    # 3. Exact true storage audit (ZERO phantom h_ref_first charged to Tail-Replay!):
    # Granite: 4 attn layers (3 deep + 1 first), nkv=8, hd=64, M=2 centroids (tile=16) -> kv_all ~1.32x, kv_all+cent ~1.33x
    k_g = torch.randn(1, 8, 1024, 64, dtype=torch.float16)
    v_g = torch.randn(1, 8, 1024, 64, dtype=torch.float16)
    kv_doc_g = {li: (k_g.clone(), v_g.clone()) for li in (15, 25, 35)}
    cent_g = {li: HybridAdapter.quantize_tile_centroids_int8(k_g, tile_tokens=16, nope_start=0) for li in (15, 25)}
    aud_zs_g = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_g, "centroids": cent_g}], 4, 3, expect_zero_state=True, max_centroid_frac=0.010)
    aud_tr_g = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_g, "kv_first": (k_g.clone(), v_g.clone())}], 4, 3, expect_zero_state=False)
    aud_tr_qb_g = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_g, "kv_first": (k_g.clone(), v_g.clone()), "centroids": cent_g}], 4, 3, expect_zero_state=False)
    ratio_g = aud_tr_g["total_logical_bytes"] / aud_zs_g["total_logical_bytes"]
    ratio_g_qb = aud_tr_qb_g["total_logical_bytes"] / aud_zs_g["total_logical_bytes"]
    assert aud_tr_g["href_aux_bytes"] == 0 and aud_tr_qb_g["href_aux_bytes"] == 0
    assert 1.30 < ratio_g < 1.34 and 1.31 < ratio_g_qb < 1.35, f"Granite ratio mismatch: {ratio_g:.4f}, {ratio_g_qb:.4f}"

    # Qwen3.5: 8 attn layers (7 deep + 1 first), nkv=4, hd=256, M=2 NoPE-192 centroids (tile=16) -> kv_all ~1.14x, kv_all+cent ~1.14x
    k_q = torch.randn(1, 4, 1024, 256, dtype=torch.float16)
    v_q = torch.randn(1, 4, 1024, 256, dtype=torch.float16)
    kv_doc_q = {li: (k_q.clone(), v_q.clone()) for li in (7, 11, 15, 19, 23, 27, 31)}
    cent_q = {li: HybridAdapter.quantize_tile_centroids_int8(k_q, tile_tokens=16, nope_start=64) for li in (11, 15)}
    aud_zs_q = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_q, "centroids": cent_q}], 8, 7, expect_zero_state=True, max_centroid_frac=0.010)
    aud_tr_q = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_q, "kv_first": (k_q.clone(), v_q.clone())}], 8, 7, expect_zero_state=False)
    aud_tr_qb_q = audit_cache_object([{"len": 1024, "L_A": 1, "kv_doc": kv_doc_q, "kv_first": (k_q.clone(), v_q.clone()), "centroids": cent_q}], 8, 7, expect_zero_state=False)
    ratio_q = aud_tr_q["total_logical_bytes"] / aud_zs_q["total_logical_bytes"]
    ratio_q_qb = aud_tr_qb_q["total_logical_bytes"] / aud_zs_q["total_logical_bytes"]
    assert aud_tr_q["href_aux_bytes"] == 0 and aud_tr_qb_q["href_aux_bytes"] == 0
    assert 1.12 < ratio_q < 1.16 and 1.12 < ratio_q_qb < 1.16, f"Qwen3.5 ratio mismatch: {ratio_q:.4f}, {ratio_q_qb:.4f}"

    # Verify build_headtail_selections exact budget parity & w_head=4 + trailing seam structure
    ht_sels = build_headtail_selections([1000, 500], keep_ratio=0.15, w_head=4)
    assert len(ht_sels[0]) == 150 and ht_sels[0][:4] == [0, 1, 2, 3] and ht_sels[0][-1] == 999
    assert len(ht_sels[1]) == 75 and ht_sels[1][:4] == [0, 1, 2, 3] and ht_sels[1][-1] == 499

    # 4. Exact normalize_answer order + -inf cold-slot mask + ZeroTile allocator
    na_chk = normalize_answer('"the" cat, a-dog.')
    assert na_chk == "cat adog", f"normalize_answer bug: {na_chk!r}"
    q_m = torch.randn(1, 2, 1, 16); k_m = torch.randn(1, 2, 10, 16); v_m = torch.randn(1, 2, 10, 16)
    kp = k_m.clone(); vp = v_m.clone(); kp[:, :, 4:8, :] = 0.0; vp[:, :, 4:8, :] = 1e4
    vm_t = torch.tensor([True, True, True, True, False, False, False, False, True, True])
    assert torch.allclose(
        F.scaled_dot_product_attention(q_m, kp, vp, attn_mask=vm_t.view(1, 1, 1, 10)),
        F.scaled_dot_product_attention(q_m, k_m[:, :, vm_t, :], v_m[:, :, vm_t, :]),
        atol=1e-5,
    )

    # 5. Official 6-task x 10-row (n=60) dataset parity + 8K length guard + cryptographic content sha_lock!
    lb_bm, lb_meta = load_official_longbench(LONGBENCH_TASKS, n_samples=N_SAMPLES)
    ru_bm, ru_meta = load_official_ruler(RULER_TASKS, seq_len=RULER_SEQ_LEN, n_samples=N_SAMPLES, k_chunks=RULER_K_CHUNKS)
    bms = {**lb_bm, **ru_bm}
    for t in ALL_TASKS:
        assert len(bms[t]) == N_SAMPLES
    sha1 = compute_content_sha_lock(bms, lb_meta, ru_meta, ALL_TASKS)
    bms_mut = {k: list(v) for k, v in bms.items()}
    it0 = dict(bms_mut["vt"][0]); it0["chunks"] = [it0["chunks"][0] + "!"] + list(it0["chunks"][1:])
    bms_mut["vt"] = [it0] + bms_mut["vt"][1:]
    sha2 = compute_content_sha_lock(bms_mut, lb_meta, ru_meta, ALL_TASKS)
    assert sha1 != sha2, "Content sha_lock failed to detect mutation!"

    # 6. Macro summary sanity check
    fake_pt = {}
    for t in ALL_TASKS:
        td: Dict[str, Any] = {"mean_stage1_bypass_frac": 0.5}
        for mi, m in enumerate(METHODS):
            rs = [0.6 + 0.01 * mi] * N_SAMPLES
            td[m] = {"score_pct": round(100.0 * float(np.mean(rs)), 2), "span_kl": 0.05, "tok0_kl": 0.03, "actual_rep_pct": 16.0, "selected_tok_pct": 15.0, "raw_scores": rs}
        fake_pt[t] = td
    mac = compute_macro_summary(fake_pt, ALL_TASKS)
    assert set(mac.keys()) == {"overall_6task_n60", "longbench_2_n20", "ruler_8k_4_n40"}

    min_chars = min(ru_meta["task_char_stats"][t]["min_orig_chars"] for t in RULER_TASKS)
    print(
        f"[CPU Self-Test R3D-P2] ALL PASSED! n=6x{N_SAMPLES}=60 official prompts (sha={sha1}!=mut:{sha2}) | "
        f"LB={lb_meta['source_repo']}@{str(lb_meta['pinned_revision'])[:10]} | "
        f"RULER={ru_meta['source_repo']}@{str(ru_meta['pinned_revision'])[:10]} (min_chars={min_chars}>=12000) | "
        f"TailReplay(kv_all)/ZeroState: Granite={ratio_g:.3f}x (QB:{ratio_g_qb:.3f}x), Qwen3.5={ratio_q:.3f}x (QB:{ratio_q_qb:.3f}x) | "
        f"Granite_t16={aud_zs_g['centroid_pct_of_full_kv']:.3f}%, Qwen_t16={aud_zs_q['centroid_pct_of_full_kv']:.3f}%",
        flush=True,
    )


def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    lb_bm, lb_meta = load_official_longbench(LONGBENCH_TASKS, n_samples=N_SAMPLES)
    ru_bm, ru_meta = load_official_ruler(RULER_TASKS, seq_len=RULER_SEQ_LEN, n_samples=N_SAMPLES, k_chunks=RULER_K_CHUNKS)
    benchmarks = {**lb_bm, **ru_bm}
    bench_meta = {"longbench": lb_meta, "ruler_8k": ru_meta}
    sha_lock = compute_content_sha_lock(benchmarks, lb_meta, ru_meta, ALL_TASKS)
    print(
        f"[{SUITE_TAG}] Official 6x{N_SAMPLES}=60 prompts locked (sha={sha_lock}) | "
        f"LB={lb_meta['source_repo']}@{str(lb_meta['pinned_revision'])[:10]} | "
        f"RULER={ru_meta['source_method']} ({ru_meta['source_repo']}@{str(ru_meta['pinned_revision'])[:10]})",
        flush=True,
    )

    out0 = str(WORK_DIR / f"{SUITE_TAG}_gpu0_granite.json")
    out1 = str(WORK_DIR / f"{SUITE_TAG}_gpu1_qwen35.json")
    ctx = mp.get_context("spawn")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, bench_meta, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, bench_meta, sha_lock, out1))
    p0.start()
    time.sleep(20)
    p1.start()
    p0.join()
    p1.join()

    combined: Dict[str, Any] = {
        "suite": SUITE_TAG,
        "sha_lock": sha_lock,
        "benchmarks_meta": bench_meta,
    }
    if Path(out0).exists():
        combined["granite"] = json.loads(Path(out0).read_text(encoding="utf-8"))
    if Path(out1).exists():
        combined["qwen35"] = json.loads(Path(out1).read_text(encoding="utf-8"))
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"R3D-Part2 worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")
    print(f"[{SUITE_TAG}] BOTH MODELS COMPLETE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
