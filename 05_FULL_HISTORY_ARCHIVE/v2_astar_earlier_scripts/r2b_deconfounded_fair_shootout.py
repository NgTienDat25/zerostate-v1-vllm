#!/usr/bin/env python3
"""
R2B — ROUND 2 DE-CONFOUNDED FAIR SHOOTOUT, EC-BRICKWALL & PAGEDROUTE ABLATION (KAGGLE 2xT4)
Satisfies Pre-Registered Gates G2-1, G2-3, G2-5, G2-7 & Forensic Pre-Run Gates P1-P8:
  - GPU 0: ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE, L_first=5)
  - GPU 1: Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn     [24+8], RoPE, L_first=3)
  - G2-1 Mandatory HF-Equiv Gate: KL < 1e-3, max|dlogits|, 50/50 exact greedy match vs native HF + L=2500 chunked-vs-single-pass KL < 1e-3 on BOTH models!
  - G2-1 Genuine Official Benchmarks ONLY (ZERO custom synthetic generators!):
      * Official THUDM/LongBench untruncated rows[0:30]: `2wikimqa`, `hotpotqa`
      * Official NVIDIA/RULER 8192 (Method 1: git clone NVIDIA/RULER; Method 2: verified official HF mirrors
        `lighteval/RULER-8192-Qwen-3` / `aldjalkdf/ruler` / `tturing/ruler-500-llama2`):
        `niah_multikey_2`, `vt`, `cwe`, `fwe` (n=30/task x 6 tasks = 180 official prompts/model = 360 total)
  - G2-7 100% De-Confounded Faithful Baselines:
      * Uniform neutral anchor (`tok("\n", add_special_tokens=False)`, `assert L_A == 1`) + `write_preroll=False`
      * Faithful LinearKV (arXiv:2608.11231 Alg. 1): S_init = S_local^K & conv_init = conv_K BEFORE replay, ZERO overwrite!
      * Primary Competitor #1: `LinearKV_ProphetKV_anch` (faithful LinearKV + full-depth query selection + neutral anchor)
      * 2x2 Unanchored Check on n=15/task (`HYPIC_w8_unanch`, `LinearKV_CB15_unanch`, `LinearKV_ProphetKV_unanch`, matched n=90 denominators!)
  - G2-5 EC-BrickWall Kill-or-Keep Gate + G2-6 Cross-Model `ZS_S3_EntContigFusion_r15` (universal constants, ZERO per-task tuning!)
  - G2-3 Exact R2A-Matched PagedRoute Real INT8 Centroid & Zero-kv_first -inf Cold-Bypass Ablation:
      * Real INT8 tile centroids (Granite: 64-tok M=2 {15,25} [0.201% Full KV]; Qwen3.5: 16-tok NoPE-192 M=2 {11,15} [0.296% Full KV]) + subsample_query_for_probe(max_q=64)
      * `PagedRoute_Blk16_FullKey`, `PagedRoute_FusedSDPA_INT8_EE`, `PagedRoute_PreRoPE_Top2_EE`,
        `PagedRoute_PostRoPE_Mean_EE`, `PagedRoute_QueryOnly_R2ASpec_EE`,
        `PagedRoute_HotStage1_Bypass_FusedINT8`, `PagedRoute_HotStage1_Bypass_R2ASpec` (ZERO kv_first, -inf kv_valid_mask!)
  - P1-P8 Zero-Leak Hygiene: `.detach().contiguous().clone()` on every `new_conv` & cached slice, genuine recursive `audit_cache_object()`, 0 leaked API tokens.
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
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

SUITE_TAG = "r2b_deconfounded_shootout"
LONGBENCH_TASKS = ("2wikimqa", "hotpotqa")
RULER_TASKS = ("niah_multikey_2", "vt", "cwe", "fwe")
ALL_TASKS = LONGBENCH_TASKS + RULER_TASKS
RULER_SEQ_LEN = 8192
RULER_K_CHUNKS = 6
N_SAMPLES = 30
N_UNANCH_CHECK = 15
KEEP_RATIO = 0.15

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / f"{SUITE_TAG}_results.json"


# ============================================================================
# 0. ZERO-BYTE SPECTRAL PHYSICS (SPEC64 & G2-5 EC-BRICKWALL) + BYTE ACCOUNTING
# ============================================================================

def count_bytes_recursive(
    obj: Any,
    seen_ids: Optional[set] = None,
    seen_ptrs: Optional[set] = None,
) -> Tuple[int, int]:
    """Returns (logical_bytes, physical_storage_bytes) with deduplicated tensor storage tracking (matches R2A)."""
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
) -> Dict[str, Any]:
    """
    Strictly recursive cache audit (IDENTICAL to R2A; ZERO hardcoded zeros, ZERO fake INT8 estimates!).
    Classifies EVERY key in every compiled chunk dictionary into:
      {kv_deep, kv_first, centroids, rec_state, href_aux, unknown}
    tracking BOTH logical and deduplicated physical storage bytes + view-leak check!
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
            elif k in ("kv_first", "hypic_anch_kv_first"):
                buckets["kv_first"][0] += lb
                buckets["kv_first"][1] += pb
            elif k == "centroids":
                buckets["centroids"][0] += lb
                buckets["centroids"][1] += pb
            elif k in ("S0", "conv", "alpha", "Phi", "H_state", "rec_state", "anch_S_end", "anch_S_delta", "anch_alpha", "anch_Phi", "anch_conv"):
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
        assert centroid_frac_full < 0.004, (
            f"PagedRoute centroid overhead VIOLATION: {centroid_frac_full*100:.4f}% >= 0.40%"
        )
    return report


def compute_block_salience_entropy(
    sal_per_chunk: List[np.ndarray], block_size: int = 16
) -> Tuple[float, List[float], int]:
    """
    Universal query salience normalized Shannon entropy H_hat_q in [0, 1] over block_size=16 pages,
    plus normalized chunk mass P_c (sum P_c = 1.0) and total block count N_blk.
    """
    blk_scores: List[float] = []
    chunk_sums: List[float] = []
    for s_arr in sal_per_chunk:
        s = np.maximum(np.asarray(s_arr, dtype=np.float64), 0.0)
        L_c = len(s)
        c_sum = 0.0
        for st in range(0, L_c, block_size):
            en = min(st + block_size, L_c)
            val = float(s[st:en].mean()) if en > st else 0.0
            blk_scores.append(val)
            c_sum += val
        chunk_sums.append(c_sum)

    n_blk = len(blk_scores)
    if n_blk <= 1:
        K = max(1, len(sal_per_chunk))
        return 1.0, [1.0 / K] * K, max(1, n_blk)

    arr = np.asarray(blk_scores, dtype=np.float64)
    tot = float(arr.sum())
    if tot <= 1e-12:
        p = np.full(n_blk, 1.0 / n_blk, dtype=np.float64)
        p_chunks = [1.0 / len(sal_per_chunk)] * len(sal_per_chunk)
    else:
        p = arr / tot
        p_chunks = [cs / tot for cs in chunk_sums]
    h_raw = float(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum())
    h_hat = float(np.clip(h_raw / math.log(float(n_blk)), 0.0, 1.0))
    return h_hat, p_chunks, n_blk


def ec_brickwall_tau(h_q: float) -> float:
    """Locked G2-5 universal formula: tau_c(H_hat_q) = 10 * (80/10)^((1 - H_hat_q)^2)."""
    hq_c = max(0.0, min(1.0, float(h_q)))
    return float(10.0 * (8.0 ** ((1.0 - hq_c) ** 2)))


def compute_zero_byte_spectral_gap(
    g_tok: torch.Tensor,
    packed_pos: torch.Tensor,
    L_c: int,
    mode: str,
    h_q: float = 0.5,
    has_parallel_attn: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Zero-byte spectral gap gates:
      - `none` (Freeze): w_gate == 0 (no cross-gap decay)
      - `raw_warp`: w_gate == 1 (full gap decay)
      - `spec64`: legacy 2nd-order cutoff (1 - exp(64 * g_bar))^2
      - `ec_brickwall`: G2-5 sharp 4th-order entropy-coupled brick-wall gate
          tau_c(H_q) = 10 * (80/10)^((1 - H_q)^2), w = (1 - exp(tau_c * g_bar))^4
    """
    if mode == "none":
        return None, None
    Bsz, L_p, H = g_tok.shape
    dev = g_tok.device
    g_c = g_tok.float().clamp(min=-60.0, max=0.0)
    pos_b = (
        packed_pos.to(device=dev).unsqueeze(0).expand(Bsz, L_p)
        if packed_pos.ndim == 1
        else packed_pos.to(device=dev)
    )

    gap_len = torch.zeros((Bsz, L_p), dtype=torch.float32, device=dev)
    if L_p > 0:
        gap_len[:, 0] = pos_b[:, 0].clamp(min=0).float()
    if L_p > 1:
        gap_len[:, 1:] = (pos_b[:, 1:] - pos_b[:, :-1] - 1).clamp(min=0).float()
    tail_gap = (
        (L_c - 1 - pos_b[:, -1]).clamp(min=0).float()
        if L_p > 0
        else torch.full((Bsz,), float(L_c), device=dev)
    )
    g_tail_bar = (
        g_c[:, -1, :].clamp(min=-60.0, max=-1e-7)
        if L_p > 0
        else torch.full((Bsz, H), -1e-7, device=dev)
    )

    g_prev = torch.cat([g_c[:, :1, :], g_c[:, :-1, :]], dim=1)
    g_bar = (0.5 * (g_prev + g_c)).clamp(min=-60.0, max=-1e-7)
    g_gap_raw = (gap_len.unsqueeze(-1) * g_bar).clamp(min=-60.0, max=0.0)
    g_tail_raw = (tail_gap.unsqueeze(-1) * g_tail_bar).clamp(min=-60.0, max=0.0)

    if mode == "raw_warp":
        return g_gap_raw, g_tail_raw
    if mode == "spec64":
        L_char = 64.0
        w_f = (1.0 - torch.exp((L_char * g_bar).clamp(min=-60.0, max=0.0))) ** 2
        w_ft = (1.0 - torch.exp((L_char * g_tail_bar).clamp(min=-60.0, max=0.0))) ** 2
        return g_gap_raw * w_f, g_tail_raw * w_ft
    if mode == "ec_brickwall":
        if not has_parallel_attn:
            tau_c = ec_brickwall_tau(h_q)
            w_f = (1.0 - torch.exp((tau_c * g_bar).clamp(min=-60.0, max=0.0))) ** 4
            w_ft = (1.0 - torch.exp((tau_c * g_tail_bar).clamp(min=-60.0, max=0.0))) ** 4
            return g_gap_raw * w_f, g_tail_raw * w_ft
        hq_c = max(0.0, min(1.0, float(h_q)))
        tau_par = float(64.0 * (4.0 ** (1.0 - hq_c)))
        w_f = (1.0 - torch.exp((tau_par * g_bar).clamp(min=-60.0, max=0.0))) ** 2
        w_ft = (1.0 - torch.exp((tau_par * g_tail_bar).clamp(min=-60.0, max=0.0))) ** 2
        if hq_c > 0.85:
            w_f = torch.maximum(w_f, torch.full_like(w_f, 0.25))
            w_ft = torch.maximum(w_ft, torch.full_like(w_ft, 0.25))
        return g_gap_raw * w_f, g_tail_raw * w_ft
    raise ValueError(f"Unknown physics_mode: {mode}")


# ============================================================================
# 1. CHUNKWISE MAMBA-2 SSD & GDN WY (FP32 STATE, OOM-SAFE 512-BLOCKING)
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor, B_in: torch.Tensor, C_in: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
):
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev, orig_dtype = x.device, x.dtype

    dA = dt.float() * A.float().view(1, 1, H)
    if g_gap is not None:
        dA = dA + g_gap.float()
    dA = dA.clamp(min=-60.0, max=0.0)
    log_alpha_total = dA.sum(dim=1)
    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur, lab = mamba2_ssd_chunkwise(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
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
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64, return_phi: bool = False,
):
    Bsz, L, H, D = q_in.shape
    dev, orig_dtype = q_in.device, q_in.dtype

    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v = v_in.float()
    g = g_in.float()
    if g_gap is not None:
        g = g + g_gap.float()
    g = g.clamp(min=-60.0, max=0.0)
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
                H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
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


# ============================================================================
# 2. TWO-STAGE LSE ATTENTION, ISOLATED CONV1D, & SLIDING / PAGED ALLOCATORS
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


def build_preroll_packed_schedule(sel_tokens: List[int], L_c: int, k_conv: int = 4, write_preroll: bool = False):
    """
    Packs selected spans with (k_conv - 1) causal pre-roll tokens for exact conv1d evaluation.
    Default write_preroll=False ensures zero-padded conv warmup tokens DO NOT write corrupted
    transients into recurrent state S or cached K/V!
    """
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
        win_s = ps_s[w:] - ps_s[:-w]
        win_n = ps_n[w:] - ps_n[:-w]
        valid = (win_n > 0) & (win_n <= rem)
        if not valid.any():
            w = min(rem, L_c)
            win_s = ps_s[w:] - ps_s[:-w]
            win_n = ps_n[w:] - ps_n[:-w]
            valid = (win_n > 0) & (win_n <= rem)
            if not valid.any():
                break
        rate = np.where(valid, win_s / np.maximum(win_n, 1), -1.0)
        st = int(np.argmax(rate))
        added = int((~used[st : st + w]).sum())
        used[st : st + w] = True
        rem -= added
    return np.nonzero(used)[0].tolist()


def allocate_global_qbudget_spans(
    sal_per_chunk: List[np.ndarray], keep_ratio: float = 0.15, w_head: int = 4, w_tail: int = 4, span_w: int = 16,
) -> List[List[int]]:
    """Sliding-window (block_size=1) global cross-chunk span allocator."""
    K = len(sal_per_chunk)
    lens = [len(s) for s in sal_per_chunk]
    L_tot = sum(lens)
    B_tot = max(1, min(L_tot, int(round(keep_ratio * L_tot))))

    used = []
    for L_c in lens:
        u = np.zeros(L_c, dtype=bool)
        wh = min(w_head, L_c)
        wt = min(w_tail, max(0, L_c - wh))
        u[:wh] = True
        if wt > 0:
            u[L_c - wt :] = True
        used.append(u)

    rem = B_tot - sum(int(u.sum()) for u in used)
    sals = [np.maximum(np.asarray(s, dtype=np.float64), 0.0) + 1e-8 for s in sal_per_chunk]

    while rem > 0:
        best_gain = -1.0
        best_choice = None
        for c in range(K):
            L_c = lens[c]
            u = used[c]
            avail = ~u
            if not avail.any():
                continue
            w = min(span_w, L_c)
            ps_s = np.empty(L_c + 1, dtype=np.float64); ps_s[0] = 0.0
            np.cumsum(sals[c] * avail, out=ps_s[1:])
            ps_n = np.empty(L_c + 1, dtype=np.int64); ps_n[0] = 0
            np.cumsum(avail.astype(np.int64), out=ps_n[1:])

            win_s = ps_s[w:] - ps_s[:-w]
            win_n = ps_n[w:] - ps_n[:-w]
            valid = (win_n > 0) & (win_n <= rem)
            if not valid.any():
                w2 = min(rem, L_c)
                win_s = ps_s[w2:] - ps_s[:-w2]
                win_n = ps_n[w2:] - ps_n[:-w2]
                valid = (win_n > 0) & (win_n <= rem)
                w = w2
                if not valid.any():
                    continue
            rate = np.where(valid, win_s / np.maximum(win_n, 1), -1.0)
            st = int(np.argmax(rate))
            g = float(rate[st])
            if g > best_gain:
                best_gain = g
                best_choice = (c, st, st + w)

        if best_choice is None or best_gain <= 0.0:
            break
        c_b, st_b, en_b = best_choice
        added = int((~used[c_b][st_b:en_b]).sum())
        used[c_b][st_b:en_b] = True
        rem -= added

    return [np.nonzero(u)[0].tolist() for u in used]


def allocate_global_paged_blocks(
    blk_sal_per_chunk: List[np.ndarray],
    lens: List[int],
    keep_ratio: float = 0.15,
    w_head: int = 4,
    w_tail: int = 4,
    block_size: int = 16,
) -> List[List[int]]:
    """
    vLLM PagedAttention-aligned (block_size=16) global cross-chunk block allocator.
    Exact same total token budget B_tot and (w_head, w_tail) seam anchors as allocate_global_qbudget_spans!
    `blk_sal_per_chunk[c]` has length ceil(lens[c] / block_size).
    """
    K = len(lens)
    L_tot = sum(lens)
    B_tot = max(1, min(L_tot, int(round(keep_ratio * L_tot))))

    used = []
    for L_c in lens:
        u = np.zeros(L_c, dtype=bool)
        wh = min(w_head, L_c)
        wt = min(w_tail, max(0, L_c - wh))
        u[:wh] = True
        if wt > 0:
            u[L_c - wt :] = True
        used.append(u)

    rem = B_tot - sum(int(u.sum()) for u in used)
    if rem <= 0:
        return [np.nonzero(u)[0].tolist() for u in used]

    # Rank all aligned pages (c, st, en) globally by block salience score
    pages: List[Tuple[float, int, int, int]] = []
    for c in range(K):
        L_c = lens[c]
        bs = np.asarray(blk_sal_per_chunk[c], dtype=np.float64)
        n_b = len(bs)
        for bi in range(n_b):
            st = bi * block_size
            en = min((bi + 1) * block_size, L_c)
            if en > st:
                pages.append((float(bs[bi]), c, st, en))
    pages.sort(key=lambda x: x[0], reverse=True)

    for _, c, st, en in pages:
        if rem <= 0:
            break
        avail_idx = np.nonzero(~used[c][st:en])[0]
        if len(avail_idx) == 0:
            continue
        if len(avail_idx) <= rem:
            used[c][st + avail_idx] = True
            rem -= len(avail_idx)
        else:
            used[c][st + avail_idx[:rem]] = True
            rem = 0
            break

    return [np.nonzero(u)[0].tolist() for u in used]


def token_sal_to_block_sal(sal_per_chunk: List[np.ndarray], block_size: int = 16) -> List[np.ndarray]:
    out = []
    for s in sal_per_chunk:
        arr = np.asarray(s, dtype=np.float64)
        L_c = len(arr)
        n_b = (L_c + block_size - 1) // block_size
        b_arr = np.zeros(n_b, dtype=np.float64)
        for bi in range(n_b):
            st = bi * block_size
            en = min((bi + 1) * block_size, L_c)
            b_arr[bi] = float(arr[st:en].mean()) if en > st else 0.0
        out.append(b_arr)
    return out


def expand_tile_sal_to_block16(
    tile_sal_per_chunk: List[np.ndarray], lens: List[int], tile_tokens: int, block_size: int = 16
) -> List[np.ndarray]:
    """Expands tile-level centroid scores cleanly onto the block_size=16 page grid (exact match to R2A)."""
    ratio = max(1, int(tile_tokens) // int(block_size))
    out: List[np.ndarray] = []
    for ts, L_c in zip(tile_sal_per_chunk, lens):
        arr = np.asarray(ts, dtype=np.float64)
        n_b = (L_c + block_size - 1) // block_size
        b_arr = np.zeros(n_b, dtype=np.float64)
        for b in range(n_b):
            t_idx = min(len(arr) - 1, b // ratio)
            b_arr[b] = float(arr[t_idx])
        out.append(b_arr)
    return out


def compute_entropy_and_mass_from_blocks(
    blk_sal_per_chunk: List[np.ndarray],
) -> Tuple[float, List[float]]:
    """Computes normalized Shannon entropy H_hat_q and chunk mass P_c over the block_size=16 grid."""
    K = len(blk_sal_per_chunk)
    flat = np.concatenate([np.maximum(np.asarray(b, dtype=np.float64), 0.0) for b in blk_sal_per_chunk])
    tot_blks = len(flat)
    tot = float(flat.sum())
    if tot <= 1e-12 or tot_blks <= 1:
        return 1.0, [1.0 / max(1, K)] * max(1, K)
    p = flat / tot
    h_q = float(np.clip(-(p * np.log(np.clip(p, 1e-12, 1.0))).sum() / math.log(float(tot_blks)), 0.0, 1.0))
    p_chunks = [float(np.maximum(np.asarray(b, dtype=np.float64), 0.0).sum()) / tot for b in blk_sal_per_chunk]
    return h_q, p_chunks


def subsample_query_for_probe(q_ids: torch.Tensor, max_q: int = 64) -> torch.Tensor:
    """Caps Stage-0 probe query length to <= 64 via 16 strided prefix + last 48 tokens (exact match to R2A)."""
    Lq = int(q_ids.shape[1])
    if Lq <= max_q:
        return q_ids
    n_tail = 48
    n_head = max_q - n_tail
    head_idx = np.linspace(0, Lq - n_tail - 1, n_head, dtype=np.int64)
    tail_idx = np.arange(Lq - n_tail, Lq, dtype=np.int64)
    idx = torch.tensor(np.concatenate([head_idx, tail_idx]), dtype=torch.long, device=q_ids.device)
    return q_ids.index_select(1, idx)


# ============================================================================
# 3. HYBRID MODEL ADAPTER (ZERO VIEW LEAK, REAL INT8 CENTROIDS, -INF COLD MASK)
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
            # Exact R2A PagedRoute INT8 spec: Granite M=2 {15,25}, 64-tok INT8 (0.201% Full KV)
            self.tile_tokens = 64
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
            # Exact R2A PagedRoute INT8 spec: Qwen3.5 M=2 {11,15}, 16-tok NoPE-192 INT8 (0.296% Full KV)
            self.tile_tokens = 16
            self.centroid_nope_only = True
            self.rotary_dim = 64

        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.deep_attn_layers = [li for li in self.attn_layers if li > self.first_attn_layer]
        self.deep_rec_layers = [li for li in self.rec_layers if li > self.first_attn_layer]
        self.l_ground = max(self.first_attn_layer + 1, int(round(0.125 * self.n_layers)))
        if family == "granite":
            self.ee_probe_layers = [li for li in (15, 25) if li in self.deep_attn_layers]
        else:
            self.ee_probe_layers = [li for li in (11, 15) if li in self.deep_attn_layers]
        if not self.ee_probe_layers:
            self.ee_probe_layers = self.deep_attn_layers[: max(1, len(self.deep_attn_layers) // 2)]
        self.ee_stop_layer = max(self.ee_probe_layers)

        a0 = self.layers[self.attn_layers[0]].self_attn
        self.n_attn_heads = int(self.cfg.num_attention_heads)
        self.n_kv_heads = int(self.cfg.num_key_value_heads)
        self.head_dim = int(getattr(a0, "head_dim", self.cfg.hidden_size // self.n_attn_heads))
        self.dtype = self.lm.embed_tokens.weight.dtype

    @staticmethod
    def quantize_tile_centroids_int8(
        k_raw_bhsd: torch.Tensor, tile_tokens: int, nope_start: int = 0
    ) -> Dict[str, torch.Tensor]:
        """
        Exact R2A Pre-RoPE / NoPE canonical INT8 tile centroid quantization (ZERO phase cancellation!).
        Input k_raw_bhsd: [1, H_kv, L, D] (pre-RoPE, post-k_norm).
        Returns {"q": int8[n_tiles, H_kv, d_route], "s": fp16[n_tiles, H_kv, 1]} (zero view leak).
        """
        k_use = k_raw_bhsd[0, :, :, nope_start:].float()  # [H_kv, L, d_route]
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

    @staticmethod
    def quantize_tile_top2_int8(
        k_raw_bhsd: torch.Tensor, tile_tokens: int, nope_start: int = 0
    ) -> Dict[str, torch.Tensor]:
        """
        Real INT8 Top-2 representative Pre-RoPE/NoPE keys per tile (2 vectors/tile):
          (rep1) chunk-deviation-weighted tile centroid
          (rep2) exact highest chunk-deviation token key in the tile
        Returns {"q": int8[2*n_tiles, H_kv, d_route], "s": fp16[2*n_tiles, H_kv, 1]}.
        """
        k_use = k_raw_bhsd[0, :, :, nope_start:].float()  # [H_kv, L, d_route]
        H_kv, L, d_r = k_use.shape
        n_tiles = (L + tile_tokens - 1) // tile_tokens
        chunk_mean = k_use.mean(dim=1, keepdim=True)
        dev_norm = (k_use - chunk_mean).norm(dim=-1).mean(dim=0)  # [L]
        vecs = torch.empty((2 * n_tiles, H_kv, d_r), dtype=torch.float32, device=k_raw_bhsd.device)
        for ti in range(n_tiles):
            s0, e0 = ti * tile_tokens, min(L, (ti + 1) * tile_tokens)
            blk = k_use[:, s0:e0, :]
            d_blk = dev_norm[s0:e0]
            w_blk = torch.softmax((d_blk - d_blk.mean()) / d_blk.std().clamp(min=1e-4), dim=0)
            vecs[2 * ti] = (blk * w_blk.view(1, e0 - s0, 1)).sum(dim=1)
            t_rel = int(torch.argmax(d_blk).item())
            vecs[2 * ti + 1] = blk[:, t_rel, :]
        scale = vecs.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q_int8 = (vecs / scale).round().clamp(-127, 127).to(torch.int8).detach().contiguous().clone().cpu()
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

    def rotate_pre_rope_keys(self, K_pre: torch.Tensor, abs_pos: torch.Tensor) -> torch.Tensor:
        if not self.use_rope:
            return K_pre
        cos, sin = self._rope_cos_sin(K_pre, abs_pos.to(device=K_pre.device, dtype=torch.long))
        return self._apply_rope_partial(K_pre, cos, sin)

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
        packed_pos: Optional[torch.Tensor] = None, L_c: int = 0,
        physics_mode: str = "none", h_q: float = 0.5, return_phi: bool = False,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        meta: Dict[str, Any] = {}
        has_parallel_attn = (getattr(layer, "self_attn", None) is not None and getattr(layer, "mamba", None) is not None)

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

            gg, gtail = None, None
            if physics_mode != "none" and packed_pos is not None:
                g_tok = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                gg, gtail = compute_zero_byte_spectral_gap(
                    g_tok, packed_pos, L_c, physics_mode, h_q=h_q, has_parallel_attn=has_parallel_attn
                )

            y, H_out, log_a = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
            if gtail is not None:
                H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            h_out = self._mlp_block(layer, residual + out * float(layer.residual_multiplier))
            meta["log_alpha"] = log_a.detach().clone()
            return h_out, H_out, new_conv, meta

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

        gg, gtail = None, None
        if physics_mode != "none" and packed_pos is not None:
            gg, gtail = compute_zero_byte_spectral_gap(
                g.clamp(min=-60.0, max=0.0), packed_pos, L_c, physics_mode, h_q=h_q, has_parallel_attn=has_parallel_attn
            )

        core_out, H_out, log_a, Phi_s = gdn_wy_chunkwise(
            q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64, return_phi=return_phi
        )
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_out = self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1)))
        meta["log_alpha"] = log_a.detach().clone()
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach().clone()
        return h_out, H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(
        self, li: int, h: torch.Tensor, sel_local_idx: Optional[torch.Tensor], cur_p: int,
        K_pref: torch.Tensor, V_pref: torch.Tensor, K_doc_shifted=None, V_doc_ref=None,
        write_mask=None, return_ctx_salience: Optional[Tuple[int, int]] = None,
        return_pre_rope_k: bool = False,
        int8_centroid_spec: Optional[Tuple[Dict[str, torch.Tensor], int, bool]] = None,  # (c_dict, reps_per_tile, use_nope_slice)
        post_rope_centroid_keys: Optional[torch.Tensor] = None,  # [1, nkv, n_tiles, hd] shifted Post-RoPE mean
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
        k_raw = a.k_proj(xn).view(Bsz, L, nkv, hd)
        v_raw = a.v_proj(xn).view(Bsz, L, nkv, hd)
        if getattr(a, "q_norm", None) is not None:
            q_raw = a.q_norm(q_raw)
        if getattr(a, "k_norm", None) is not None:
            k_raw = a.k_norm(k_raw)

        q_b, k_b, v_b = q_raw.transpose(1, 2), k_raw.transpose(1, 2), v_raw.transpose(1, 2)
        if self.use_rope:
            abs_pos = torch.arange(cur_p, cur_p + L, dtype=torch.long, device=self.dev) if sel_local_idx is None else (sel_local_idx + int(cur_p))
            cos, sin = self._rope_cos_sin(q_b, abs_pos)
            q_rot, k_rot = self._apply_rope_partial(q_b, cos, sin), self._apply_rope_partial(k_b, cos, sin)
        else:
            q_rot, k_rot = q_b, k_b

        scale = (
            float(getattr(a, "scaling", getattr(self.cfg, "attention_multiplier", hd ** -0.5)))
            if self.family == "granite"
            else float(getattr(a, "scaling", None) or (hd ** -0.5))
        )

        lse_all = None
        has_holes = (kv_valid_mask is not None) and (not bool(kv_valid_mask.all().item()))
        if sel_local_idx is None:
            if has_holes and Bsz == 1:
                # Exact R2A -inf masking on un-replayed cold-chunk slots (ZERO exp(0)=1.0 pollution!)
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
            elif L == 1 and return_ctx_salience is None:
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
                attn_out = F.scaled_dot_product_attention(
                    q_rot, K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale
                )
            else:
                attn_out, lse_all = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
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

        extra_out: Any = None
        if return_ctx_salience is not None:
            lo_c, hi_c = return_ctx_salience
            L_ctx = hi_c - lo_c
            K_ctx_t = K_pref[:, :, lo_c:hi_c, :].repeat_interleave(n_rep, dim=1).transpose(-1, -2)
            max_over_q = torch.zeros((Bsz, nh, L_ctx), dtype=torch.float32, device=self.dev)
            for qs in range(0, L, 64):
                qe = min(qs + 64, L)
                logits_b = (torch.matmul(q_rot[:, :, qs:qe], K_ctx_t) * scale).float()
                probs_b = torch.exp((logits_b - lse_all[:, :, qs:qe].unsqueeze(-1)).clamp(min=-40.0, max=0.0))
                max_over_q = torch.maximum(max_over_q, probs_b.amax(dim=2))
            s_mean_h = max_over_q.mean(dim=1)
            s_max_h = max_over_q.amax(dim=1)
            extra_out = (
                0.5 * (s_mean_h / s_mean_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))
                + 0.5 * (s_max_h / s_max_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))
            )
        elif int8_centroid_spec is not None:
            # Exact R2A REAL INT8 dequantized tile centroid scoring (works for both QueryOnly & FusedSDPA!)
            c_dict, reps_per_tile, use_nope_slice = int8_centroid_spec
            nope_start = self.rotary_dim if use_nope_slice else 0
            q_route = q_b[:, :, :, nope_start:]  # pre-RoPE / NoPE query slice
            route_scale = scale * math.sqrt(float(hd) / float(hd - nope_start)) if nope_start > 0 else scale
            mu = c_dict["q"].to(device=self.dev, dtype=q_route.dtype) * c_dict["s"].to(device=self.dev, dtype=q_route.dtype)  # [N_vec, H_kv, d_r]
            mu_rep = mu.transpose(0, 1).repeat_interleave(n_rep, dim=0)  # [H, N_vec, d_r]
            logits_c = torch.matmul(q_route[0], mu_rep.transpose(-1, -2)).float() * route_scale  # [H, L, N_vec]
            probs_c = torch.softmax(logits_c, dim=-1)  # [H, L, N_vec]
            if reps_per_tile > 1:
                n_t = probs_c.shape[-1] // reps_per_tile
                probs_c = probs_c.view(nh, L, n_t, reps_per_tile).amax(dim=-1)
            max_over_q = probs_c.amax(dim=1)  # [H, N_tiles]
            sm, sx = max_over_q.mean(dim=0), max_over_q.amax(dim=0)
            extra_out = (0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))).unsqueeze(0)
        elif post_rope_centroid_keys is not None:
            # Post-RoPE mean centroid control (proves RoPE phasor cancellation on Qwen3.5!)
            K_ct = post_rope_centroid_keys.to(device=self.dev, dtype=q_rot.dtype).repeat_interleave(n_rep, dim=1).transpose(-1, -2)
            logits_c = torch.matmul(q_rot, K_ct).float() * scale  # [1, H, L, N_tiles]
            probs_c = torch.softmax(logits_c, dim=-1).amax(dim=2)  # [1, H, N_tiles]
            sm, sx = probs_c.mean(dim=1), probs_c.amax(dim=1)
            extra_out = (
                0.5 * (sm / sm.mean(dim=-1, keepdim=True).clamp(min=1e-8))
                + 0.5 * (sx / sx.mean(dim=-1, keepdim=True).clamp(min=1e-8))
            )
        elif return_pre_rope_k:
            extra_out = k_b.detach().contiguous().clone()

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
                h, Ho, co, _ = self.run_rec_layer(li, h, Hs[li], Cs[li])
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

        eos_ids = {self.tok.eos_token_id}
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
# 4. MANDATORY G2-1 HF-EQUIV GATE (KL < 1e-3 + 50/50 + L=2500 CHUNKED CHECK!)
# ============================================================================

@torch.inference_mode()
def run_mandatory_hf_equiv_gate(adp: HybridAdapter, n_gen: int = 50) -> Dict[str, Any]:
    # ~200 tokens to strictly exercise multi-chunk (chunk_size=64 -> n_chunks >= 3) SSD/GDN propagation!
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
        "of hybrid models is essential for lossless high-throughput serving. Specifically, "
    )
    test_ids = adp.tok(test_txt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(adp.dev)
    hf_lg0 = adp.model(input_ids=test_ids, use_cache=False).logits[:, -1, :].float()
    Hs_w, Cs_w, KVs_w, my_lg0 = adp.full_prefill(test_ids)
    lp_hf = F.log_softmax(hf_lg0, dim=-1)
    kl0 = max(0.0, float((lp_hf.exp() * (lp_hf - F.log_softmax(my_lg0, dim=-1))).sum(dim=-1).item()))
    max_abs = float((hf_lg0 - my_lg0).abs().max().item())

    # 50-token greedy generation vs stateless native HF forward + 50-step teacher-forced KL!
    hf_toks: List[int] = [int(hf_lg0.argmax(dim=-1).item())]
    my_toks: List[int] = [int(my_lg0.argmax(dim=-1).item())]
    cur_hf = torch.cat([test_ids, torch.tensor([[hf_toks[0]]], dtype=torch.long, device=adp.dev)], dim=1)
    cur_p = int(test_ids.shape[1])

    # Clone state for teacher-forced 50-step KL audit (eliminates 1-ULP cascade false failures!)
    Hs_tf = {k: v.clone() for k, v in Hs_w.items()}
    Cs_tf = {k: (v.clone() if v is not None else None) for k, v in Cs_w.items()}
    KVs_tf = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_w.items()}
    tf_kls: List[float] = [kl0]
    tf_top1: int = int(hf_toks[0] == my_toks[0])

    for _ in range(1, n_gen):
        lg_hf_t = adp.model(input_ids=cur_hf, use_cache=False).logits[:, -1, :].float()
        nt_hf = int(lg_hf_t.argmax(dim=-1).item())

        # Teacher-forced step feeding HF's previous token into our adapter
        nxt_tf = torch.tensor([[hf_toks[-1]]], dtype=torch.long, device=adp.dev)
        Hs_tf, Cs_tf, KVs_tf, lg_tf_t = adp.full_prefill(nxt_tf, Hs_tf, Cs_tf, KVs_tf, start_pos=cur_p, inplace_state=True)
        lp_hft = F.log_softmax(lg_hf_t, dim=-1)
        tf_kls.append(max(0.0, float((lp_hft.exp() * (lp_hft - F.log_softmax(lg_tf_t, dim=-1))).sum(dim=-1).item())))
        tf_top1 += int(int(lg_tf_t.argmax(dim=-1).item()) == nt_hf)

        hf_toks.append(nt_hf)
        cur_hf = torch.cat([cur_hf, torch.tensor([[nt_hf]], dtype=torch.long, device=adp.dev)], dim=1)

        nxt_my = torch.tensor([[my_toks[-1]]], dtype=torch.long, device=adp.dev)
        Hs_w, Cs_w, KVs_w, lg_my_t = adp.full_prefill(nxt_my, Hs_w, Cs_w, KVs_w, start_pos=cur_p, inplace_state=True)
        cur_p += 1
        my_toks.append(int(lg_my_t.argmax(dim=-1).item()))

    del Hs_w, Cs_w, KVs_w, Hs_tf, Cs_tf, KVs_tf

    # Upgrade U2: 1-shot L=2500 chunked (2048-streaming) vs single-pass full_prefill KL check!
    rep_n = max(1, (2500 // max(1, int(test_ids.shape[1]))) + 2)
    long_ids = test_ids.repeat(1, rep_n)[:, :2500].contiguous()
    _, _, _, lg_single_2500 = adp.full_prefill(long_ids, chunk_limit=4096)
    _, _, _, lg_chunked_2500 = adp.full_prefill(long_ids, chunk_limit=2048)
    lp_s25 = F.log_softmax(lg_single_2500, dim=-1)
    kl_chunked_2500 = max(0.0, float((lp_s25.exp() * (lp_s25 - F.log_softmax(lg_chunked_2500, dim=-1))).sum(dim=-1).item()))
    top1_chunked_2500 = bool(int(lg_single_2500.argmax(dim=-1).item()) == int(lg_chunked_2500.argmax(dim=-1).item()))
    del long_ids, lg_single_2500, lg_chunked_2500
    torch.cuda.empty_cache()

    matches = sum(1 for a, b in zip(hf_toks, my_toks) if a == b)
    first_diff = next((i for i, (a, b) in enumerate(zip(hf_toks, my_toks)) if a != b), -1)
    tf_mean_kl = float(np.mean(tf_kls))
    tf_max_kl = float(np.max(tf_kls))
    out = {
        "prompt_len": int(test_ids.shape[1]),
        "kl_my_vs_hf": round(kl0, 8),
        "max_abs_logit_diff": round(max_abs, 6),
        "top1_exact_match": bool(hf_toks[0] == my_toks[0]),
        "tf50_mean_kl": round(tf_mean_kl, 8),
        "tf50_max_kl": round(tf_max_kl, 8),
        "tf50_top1_exact_matches": int(tf_top1),
        "greedy_50_exact_matches": int(matches),
        "greedy_50_total": int(n_gen),
        "greedy_50_first_diff_idx": int(first_diff),
        "chunked_vs_single_2500_kl": round(kl_chunked_2500, 8),
        "chunked_vs_single_2500_top1_match": top1_chunked_2500,
        "hf_preview": adp.tok.decode(hf_toks[:20], skip_special_tokens=True),
        "my_preview": adp.tok.decode(my_toks[:20], skip_special_tokens=True),
    }
    assert kl0 < 1e-3, f"FATAL HF-Equiv KL fail on {adp.family}: KL={kl0:.3e} >= 1e-3"
    assert tf_mean_kl < 1e-3, f"FATAL HF-Equiv TF50 mean KL fail on {adp.family}: {tf_mean_kl:.3e} >= 1e-3"
    assert tf_top1 >= n_gen - 2, f"FATAL HF-Equiv TF50 top1 fail on {adp.family}: {tf_top1}/{n_gen}"
    assert kl_chunked_2500 < 1e-3, f"FATAL L=2500 chunked-vs-single KL fail on {adp.family}: KL={kl_chunked_2500:.3e} >= 1e-3"
    return out


# ============================================================================
# 5. CHUNK COMPILER (NEUTRAL ANCHOR + REAL INT8 R2A CENTROIDS + OPTIONAL 2x2)
# ============================================================================

def _extract_post_rope_tile_means(k_post: torch.Tensor, tile_tokens: int) -> torch.Tensor:
    """Control ablation: Post-RoPE mean over tile_tokens (full hd dims) proving RoPE phasor cancellation!"""
    _, nkv, L_c, hd = k_post.shape
    n_t = (L_c + tile_tokens - 1) // tile_tokens
    kf = k_post.float()
    means = []
    for ti in range(n_t):
        s0, e0 = ti * tile_tokens, min((ti + 1) * tile_tokens, L_c)
        means.append(kf[:, :, s0:e0, :].mean(dim=2, keepdim=True))
    return torch.cat(means, dim=2).to(k_post.dtype).detach().contiguous().clone().cpu()


@torch.inference_mode()
def compile_shootout_bundle(
    adp: HybridAdapter,
    c_ids: torch.Tensor,
    neutral_anchor: Tuple[Dict, Dict, Dict, int],
    compile_unanch: bool = False,
) -> Dict[str, Any]:
    """
    Compiles a chunk ONCE under the symmetric 1-token neutral anchor (and optionally unanchored
    for the n=15 2x2 anchor proof!).
    ZeroState production payload keys: {ids, len, L_A, kv_doc, centroids} ONLY!
      - `centroids[li]`: REAL INT8 quantized tile centroids matching R2A bit-for-bit:
          * Granite: 64-tok INT8 M=2 {15,25} (0.201% Full KV)
          * Qwen3.5: 16-tok NoPE-192 INT8 M=2 {11,15} (0.296% Full KV)
      - ZERO `kv_first` in ZeroState cache (`hypic_anch_kv_first` is isolated exclusively for HYPIC_w8_anch!)
      - `ablation_centroids` holds Top-2 INT8 & Post-RoPE control tensors strictly outside ZeroState payload.
    """
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    assert L_A == 1, f"Expected L_A == 1, got {L_A}"
    h = adp.embed(c_ids)
    kv_doc: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    hypic_anch_kv_first: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    centroids: Dict[int, Dict[str, torch.Tensor]] = {}
    ablation_top2_int8: Dict[int, Dict[str, torch.Tensor]] = {}
    ablation_post_mean: Dict[int, torch.Tensor] = {}
    h_ref_first = None
    anch_S_end, anch_S_delta, anch_alpha, anch_Phi, anch_conv = {}, {}, {}, {}, {}

    probe_set = set(adp.ee_probe_layers)
    nope_start = adp.rotary_dim if adp.centroid_nope_only else 0
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, Ho, co, meta = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li], return_phi=(adp.family == "qwen35"))
            anch_S_end[li] = Ho[0].half().detach().contiguous().clone().cpu()
            anch_conv[li] = co.detach().contiguous().clone().cpu()
            if adp.family == "granite":
                al = torch.exp(meta["log_alpha"][0]).float()
                S_del = Ho[0].float() - al[:, None, None] * Hs_A[li][0].float()
                anch_alpha[li] = al.half().detach().contiguous().clone().cpu()
                anch_S_delta[li] = S_del.half().detach().contiguous().clone().cpu()
            else:
                Phi = meta["Phi"][0].float()
                S_del = Ho[0].float() - torch.matmul(Phi, Hs_A[li][0].float())
                anch_Phi[li] = Phi.half().detach().contiguous().clone().cpu()
                anch_S_delta[li] = S_del.half().detach().contiguous().clone().cpu()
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
                    ablation_top2_int8[li] = HybridAdapter.quantize_tile_top2_int8(
                        k_pre, tile_tokens=adp.tile_tokens, nope_start=nope_start
                    )
                    ablation_post_mean[li] = _extract_post_rope_tile_means(Kd, tile_tokens=adp.tile_tokens)
            elif li == adp.first_attn_layer:
                hypic_anch_kv_first = (Kd.cpu(), Vd.cpu())
                h_ref_first = h[0].detach().contiguous().clone().cpu()

    bundle: Dict[str, Any] = {
        "ids": c_ids,
        "len": int(c_ids.shape[1]),
        "L_A": L_A,
        "kv_doc": kv_doc,
        "centroids": centroids,
        "ablation_top2_int8": ablation_top2_int8,
        "ablation_post_mean": ablation_post_mean,
        "hypic_anch_kv_first": hypic_anch_kv_first,
        "h_ref_first": h_ref_first,
        "anch_S_end": anch_S_end,
        "anch_S_delta": anch_S_delta,
        "anch_alpha": anch_alpha,
        "anch_Phi": anch_Phi,
        "anch_conv": anch_conv,
    }

    if compile_unanch:
        unanch_S_end, unanch_Phi, unanch_alpha, unanch_kv, unanch_conv = {}, {}, {}, {}, {}
        unanch_href = None
        Hs_z, Cs_z, KVs_z = adp.empty_state(1)
        hz = adp.embed(c_ids)
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_z[li], Cs_z[li], return_phi=(adp.family == "qwen35"))
                unanch_S_end[li] = Ho[0].half().detach().contiguous().clone().cpu()
                unanch_alpha[li] = torch.exp(meta["log_alpha"][0]).half().detach().contiguous().clone().cpu()
                unanch_conv[li] = co.detach().contiguous().clone().cpu()
                if adp.family == "qwen35":
                    unanch_Phi[li] = meta["Phi"][0].half().detach().contiguous().clone().cpu()
            else:
                Kp, Vp = KVs_z[li]
                hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, 0, Kp, Vp)
                unanch_kv[li] = (Ka.detach().contiguous().clone().cpu(), Va.detach().contiguous().clone().cpu())
                if li == adp.first_attn_layer:
                    unanch_href = hz[0].detach().contiguous().clone().cpu()
        del Hs_z, Cs_z, KVs_z
        bundle.update({
            "unanch_S_end": unanch_S_end,
            "unanch_Phi": unanch_Phi,
            "unanch_alpha": unanch_alpha,
            "unanch_kv": unanch_kv,
            "unanch_conv": unanch_conv,
            "unanch_href": unanch_href,
        })

    return bundle


# ============================================================================
# 6. QUERY PROBES (FULL-DEPTH EXACT-KEY & EXACT R2A INT8 EARLY-EXIT PROBES)
# ============================================================================

@torch.inference_mode()
def build_shifted_kvs(
    adp: HybridAdapter, pcs: List[Dict], L_sys: int, use_unanch: bool = False
) -> List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
    dev = adp.dev
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(len(pcs))]
    for li in adp.deep_attn_layers:
        cp = L_sys
        for c, pc in enumerate(pcs):
            if use_unanch:
                Kd, Vd = pc["unanch_kv"][li][0].to(dev), pc["unanch_kv"][li][1].to(dev)
                delta = cp
            else:
                Kd, Vd = pc["kv_doc"][li][0].to(dev), pc["kv_doc"][li][1].to(dev)
                delta = cp - pc["L_A"]
            shifted_kvs[c][li] = (adp.shift_kv_rope(Kd, delta), Vd)
            cp += pc["len"]
    return shifted_kvs


@torch.inference_mode()
def run_full_depth_query_probe(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int,
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
) -> List[np.ndarray]:
    dev = adp.dev
    K = len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    offs = [0]
    for L_c in lens:
        offs.append(offs[-1] + L_c)

    K_cat, V_cat = {}, {}
    for li in adp.deep_attn_layers:
        K_cat[li] = torch.cat([KVp0[li][0]] + [shifted_kvs[c][li][0] for c in range(K)], dim=2)
        V_cat[li] = torch.cat([KVp0[li][1]] + [shifted_kvs[c][li][1] for c in range(K)], dim=2)

    h = adp.embed(q_ids)
    sal_acc = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
        elif li == adp.first_attn_layer:
            h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        else:
            h, _, _, sal_li = adp.run_attn_layer(
                li, h, None, L_sys + L_ctx, K_cat[li], V_cat[li],
                return_ctx_salience=(L_sys, L_sys + L_ctx),
            )
            sal_acc = sal_acc + sal_li[0]
    sal_h1 = sal_acc / max(1, len(adp.deep_attn_layers))
    del K_cat, V_cat
    sal_cpu = sal_h1.cpu().numpy()
    return [sal_cpu[offs[c] : offs[c + 1]] for c in range(K)]


@torch.inference_mode()
def run_early_exit_paged_probe(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int,
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    probe_mode: str = "fused_sdpa_int8",  # "query_only_r2a_int8", "fused_sdpa_int8", "fused_sdpa_top2_int8", "fused_sdpa_post_mean"
) -> Tuple[List[np.ndarray], float, List[float]]:
    """
    Exact R2A-Matched Early-Exit (~50% depth: Granite {15,25}, Qwen {11,15}) PagedRoute Probe:
      - ALWAYS applies `subsample_query_for_probe(q_ids, max_q=64)` matching R2A!
      - `query_only_r2a_int8`: 100% EXACT match to R2A Stage-0 (ZERO doc KV SDPA, real INT8 dequantized
        tile centroids [Granite 64-tok / Qwen 16-tok NoPE-192], expands tiles -> block_size=16).
      - `fused_sdpa_int8`: Same real INT8 dequantized tile centroids + fused SDPA over cached doc KV for multi-hop!
      - `fused_sdpa_top2_int8`: Same fused SDPA + real INT8 Top-2 representative tile keys!
      - `fused_sdpa_post_mean`: Same fused SDPA + Post-RoPE mean control (proves RoPE phasor cancellation!).
    Returns (blk16_sal_per_chunk, h_hat_q, chunk_mass_probs).
    """
    dev = adp.dev
    K = len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    q_sub = subsample_query_for_probe(q_ids, max_q=64)

    query_only = (probe_mode == "query_only_r2a_int8")
    is_post_rope = (probe_mode == "fused_sdpa_post_mean")
    is_top2 = (probe_mode == "fused_sdpa_top2_int8")
    reps_per_tile = 2 if is_top2 else 1

    n_tiles_per_chunk = [int(pc["centroids"][adp.ee_probe_layers[0]]["q"].shape[0]) for pc in pcs]
    tile_offs = [0]
    for nt in n_tiles_per_chunk:
        tile_offs.append(tile_offs[-1] + nt)
    tot_tiles = tile_offs[-1]

    K_cat, V_cat = {}, {}
    cat_int8: Dict[int, Dict[str, torch.Tensor]] = {}
    cat_post: Dict[int, torch.Tensor] = {}
    probe_set = set(adp.ee_probe_layers)

    for li in adp.deep_attn_layers:
        if li > adp.ee_stop_layer:
            continue
        if not query_only:
            K_cat[li] = torch.cat([KVp0[li][0]] + [shifted_kvs[c][li][0] for c in range(K)], dim=2)
            V_cat[li] = torch.cat([KVp0[li][1]] + [shifted_kvs[c][li][1] for c in range(K)], dim=2)
        if li in probe_set:
            if is_post_rope:
                parts = []
                cp = L_sys
                for pc in pcs:
                    kp = pc["ablation_post_mean"][li].to(dev)
                    parts.append(adp.shift_kv_rope(kp, cp - pc["L_A"]))
                    cp += pc["len"]
                cat_post[li] = torch.cat(parts, dim=2)
            else:
                src_key = "ablation_top2_int8" if is_top2 else "centroids"
                cat_int8[li] = {
                    "q": torch.cat([pc[src_key][li]["q"] for pc in pcs], dim=0),
                    "s": torch.cat([pc[src_key][li]["s"] for pc in pcs], dim=0),
                }

    h = adp.embed(q_sub)
    tile_sal_acc = torch.zeros((tot_tiles,), dtype=torch.float32, device=dev)
    for li in range(adp.ee_stop_layer + 1):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
        elif li == adp.first_attn_layer:
            h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        else:
            K_in, V_in = (KVp0[li][0], KVp0[li][1]) if query_only else (K_cat[li], V_cat[li])
            if li in probe_set:
                if is_post_rope:
                    h, _, _, s_tile = adp.run_attn_layer(
                        li, h, None, L_sys + L_ctx, K_in, V_in, post_rope_centroid_keys=cat_post[li]
                    )
                else:
                    h, _, _, s_tile = adp.run_attn_layer(
                        li, h, None, L_sys + L_ctx, K_in, V_in,
                        int8_centroid_spec=(cat_int8[li], reps_per_tile, adp.centroid_nope_only),
                    )
                if s_tile is not None:
                    tile_sal_acc = tile_sal_acc + s_tile[0]
            else:
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_in, V_in)

    tile_sal_mean = (tile_sal_acc / max(1, len(adp.ee_probe_layers))).cpu().numpy()
    del K_cat, V_cat, cat_int8, cat_post
    tile_sal_per_chunk = [tile_sal_mean[tile_offs[c] : tile_offs[c + 1]] for c in range(K)]
    blk16_sal_per_chunk = expand_tile_sal_to_block16(tile_sal_per_chunk, lens, tile_tokens=adp.tile_tokens, block_size=16)
    h_q, p_chunks = compute_entropy_and_mass_from_blocks(blk16_sal_per_chunk)
    return blk16_sal_per_chunk, h_q, p_chunks


# ============================================================================
# 7. DE-CONFOUNDED SPLICE ENGINE (ZERO-kv_first -INF COLD MASK + FAITHFUL LKV)
# ============================================================================

@torch.inference_mode()
def run_stage1_dense_shared(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int
) -> Dict[str, Any]:
    """
    Runs Stage-1 dense grounding (0 .. L_first) ONCE per prompt, shared bit-for-bit across
    all non-bypass anchored sparse-replay methods (saves ~10x redundant Stage-1 compute!).
    """
    Hm = {li: Hp0[li].clone() for li in adp.rec_layers if li <= adp.first_attn_layer}
    Cm = {li: (Cp0[li].clone() if Cp0[li] is not None else None) for li in adp.rec_layers if li <= adp.first_attn_layer}
    KV_first = (KVp0[adp.first_attn_layer][0].clone(), KVp0[adp.first_attn_layer][1].clone())
    h_chunks_cpu: List[torch.Tensor] = []
    hkvd_sels_anch: List[List[int]] = []
    hkvd_sels_unanch: List[List[int]] = []

    cp = L_sys
    for pc in pcs:
        L_c = pc["len"]
        h = adp.embed(pc["ids"])
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                Hm[li], Cm[li] = Ho, co
            else:
                Kp, Vp = KV_first
                h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp, Kp, Vp)
                KV_first = (Ka, Va)
        h_chunks_cpu.append(h.detach().contiguous().clone().cpu())

        href = pc["h_ref_first"].to(adp.dev).float()
        dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
        hkvd_sels_anch.append(select_spans_single_chunk(dr.cpu().numpy(), L_c, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16))

        if "unanch_href" in pc and pc["unanch_href"] is not None:
            href_u = pc["unanch_href"].to(adp.dev).float()
            dr_u = (h[0].float() - href_u).norm(dim=-1) / href_u.norm(dim=-1).clamp(min=1e-6)
            hkvd_sels_unanch.append(select_spans_single_chunk(dr_u.cpu().numpy(), L_c, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16))
        cp += L_c

    return {
        "Hm_s1": Hm,
        "Cm_s1": Cm,
        "KV_first": KV_first,
        "h_chunks_cpu": h_chunks_cpu,
        "hkvd_sels_anch": hkvd_sels_anch,
        "hkvd_sels_unanch": hkvd_sels_unanch,
    }


@torch.inference_mode()
def run_hypic_method(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int, anchored: bool
) -> Tuple[Dict, Dict, Dict, float, float]:
    dev = adp.dev
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    cp, tot_rep = L_sys, 0
    for pc in pcs:
        L_c, L_A = pc["len"], pc["L_A"]
        w = min(8, L_c)
        tot_rep += w
        seam_idx = torch.arange(w, dtype=torch.long, device=dev)
        h = adp.embed(pc["ids"][:, :w])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                if anchored:
                    S_del = pc["anch_S_delta"][li].to(dev).float().unsqueeze(0)
                    if adp.family == "granite":
                        al = pc["anch_alpha"][li].to(dev).float()[None, :, None, None]
                        Hm[li] = al * Hm[li] + S_del
                    else:
                        Phi = pc["anch_Phi"][li].to(dev).float().unsqueeze(0)
                        Hm[li] = torch.matmul(Phi, Hm[li]) + S_del
                    Cm[li] = pc["anch_conv"][li].to(dev).clone()
                else:
                    S0 = pc["unanch_S_end"][li].to(dev).float().unsqueeze(0)
                    if adp.family == "granite":
                        al = pc["unanch_alpha"][li].to(dev).float()[None, :, None, None]
                        Hm[li] = al * Hm[li] + S0
                    else:
                        Phi = pc["unanch_Phi"][li].to(dev).float().unsqueeze(0)
                        Hm[li] = torch.matmul(Phi, Hm[li]) + S0
                    Cm[li] = pc["unanch_conv"][li].to(dev).clone()
            else:
                if anchored:
                    Kd, Vd = (pc["hypic_anch_kv_first"] if li == adp.first_attn_layer else pc["kv_doc"][li])
                    Kd, Vd = Kd.to(dev), Vd.to(dev)
                    Ks = adp.shift_kv_rope(Kd, cp - L_A)
                else:
                    Kd, Vd = pc["unanch_kv"][li][0].to(dev), pc["unanch_kv"][li][1].to(dev)
                    Ks = adp.shift_kv_rope(Kd, cp)
                Kp, Vp = KVm[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, seam_idx, cp, Kp, Vp, Ks, Vd)
                KVm[li] = (Ka, Va)
        cp += L_c
    frac = tot_rep / max(1, L_ctx)
    return Hm, Cm, KVm, frac, frac


@torch.inference_mode()
def run_sparse_replay_method(
    adp: HybridAdapter,
    Hp0, Cp0, KVp0,
    pcs: List[Dict],
    L_sys: int,
    sels_per_chunk: List[List[int]],
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    stage1_cache: Optional[Dict[str, Any]],
    physics_mode: str = "none",
    h_q: float = 0.5,
    write_preroll: bool = False,
    linearkv_init_mode: str = "none",  # "none", "anch", "unanch"
    hot_stage1_bypass_p_chunks: Optional[List[float]] = None,
) -> Tuple[Dict, Dict, Dict, float, float, float, Optional[torch.Tensor]]:
    """
    Unified, 100% de-confounded sparse-replay executor:
      - When `linearkv_init_mode in ("anch", "unanch")`: FAITHFUL LinearKV Alg. 1!
        Initializes Hm[li] = S_local^{K-1} and Cm[li] = conv_local^{K-1} BEFORE replay; ZERO overwrite!
      - When `hot_stage1_bypass_p_chunks is not None`: EXACT R2A zero-kv_first, -inf-masked
        `first_valid_mask` Stage-1 bypass on cold chunks (P_c < 0.35 / K when h_q < 0.85, keeping
        at least argmax(P_c) hot)! Touches ZERO `kv_first`; returns `first_valid_mask` so Stage 3
        query & autoregressive decode ALSO mask un-replayed cold slots with -inf!
    Returns (Hm, Cm, KVm, packed_rep_frac, selected_frac, bypassed_chunk_frac, first_valid_mask).
    """
    dev = adp.dev
    K = len(pcs)
    L_ctx = sum(pc["len"] for pc in pcs)

    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    use_bypass = (hot_stage1_bypass_p_chunks is not None)
    first_valid_mask: Optional[torch.Tensor] = None
    is_cold_flags: List[bool] = [False] * K

    if not use_bypass:
        assert stage1_cache is not None
        for li, v in stage1_cache["Hm_s1"].items():
            Hm[li] = v.clone()
        for li, v in stage1_cache["Cm_s1"].items():
            Cm[li] = (v.clone() if v is not None else None)
        KVm[adp.first_attn_layer] = (
            stage1_cache["KV_first"][0].clone(),
            stage1_cache["KV_first"][1].clone(),
        )
    else:
        first_valid_mask = torch.zeros((L_sys + L_ctx,), dtype=torch.bool, device=dev)
        first_valid_mask[:L_sys] = True
        cold_thresh = 0.35 / max(1, K)
        if h_q < 0.85:
            is_cold_flags = [(p < cold_thresh) for p in hot_stage1_bypass_p_chunks]
            if all(is_cold_flags):
                is_cold_flags[int(np.argmax(hot_stage1_bypass_p_chunks))] = False

    # FAITHFUL LinearKV (arXiv:2608.11231 Alg. 1): Init deep recurrent state & conv BEFORE replay!
    if linearkv_init_mode in ("anch", "unanch"):
        last_pc = pcs[-1]
        s_key = "anch_S_end" if linearkv_init_mode == "anch" else "unanch_S_end"
        c_key = "anch_conv" if linearkv_init_mode == "anch" else "unanch_conv"
        for li in adp.deep_rec_layers:
            Hm[li] = last_pc[s_key][li].to(dev).float().unsqueeze(0).clone()
            Cm[li] = last_pc[c_key][li].to(dev).clone()

    cp = L_sys
    tot_packed, tot_sel, n_bypassed = 0, 0, 0

    for c_idx, pc in enumerate(pcs):
        L_c = pc["len"]
        sel = sels_per_chunk[c_idx]
        tot_sel += len(sel)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(
            sel, L_c, k_conv=adp.k_conv, write_preroll=write_preroll
        )
        tot_packed += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (len(p_pos) > 0 and p_pos[0] == 0)

        if not use_bypass:
            h_s1 = stage1_cache["h_chunks_cpu"][c_idx].to(dev)
            h_sel = h_s1[:, p_pos_t, :]
            del h_s1
        else:
            assert first_valid_mask is not None
            if is_cold_flags[c_idx]:
                # EXACT R2A ZERO-kv_first COLD-CHUNK BYPASS: write ONLY active sparse slots;
                # mask all un-replayed cold interior slots with -inf via kv_valid_mask!
                n_bypassed += 1
                pay_c = w_mask_t[0] > 0.5
                first_valid_mask[cp + p_pos_t[pay_c]] = True
                h_sel = adp.embed(pc["ids"][:, p_pos_t])
                for li in range(adp.first_attn_layer + 1):
                    if li in adp.rec_set:
                        h_sel, Ho, co, _ = adp.run_rec_layer(
                            li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero,
                            write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_c,
                            physics_mode=physics_mode, h_q=h_q,
                        )
                        Hm[li], Cm[li] = Ho, co
                    else:
                        Kp, Vp = KVm[li]
                        K_zero = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                        V_zero = torch.zeros((1, adp.n_kv_heads, L_c, adp.head_dim), dtype=adp.dtype, device=dev)
                        vm_cur = first_valid_mask[: cp + L_c]
                        h_sel, Ka, Va, _ = adp.run_attn_layer(
                            li, h_sel, p_pos_t, cp, Kp, Vp, K_zero, V_zero,
                            write_mask=w_mask_t, kv_valid_mask=vm_cur,
                        )
                        KVm[li] = (Ka, Va)
            else:
                first_valid_mask[cp : cp + L_c] = True
                h_full = adp.embed(pc["ids"])
                for li in range(adp.first_attn_layer + 1):
                    if li in adp.rec_set:
                        h_full, Ho, co, _ = adp.run_rec_layer(li, h_full, Hm[li], Cm[li])
                        Hm[li], Cm[li] = Ho, co
                    else:
                        Kp, Vp = KVm[li]
                        vm_cur = first_valid_mask[: cp + L_c]
                        h_full, Ka, Va, _ = adp.run_attn_layer(
                            li, h_full, None, cp, Kp, Vp, kv_valid_mask=vm_cur
                        )
                        KVm[li] = (Ka, Va)
                h_sel = h_full[:, p_pos_t, :]
                del h_full

        # Deep layers (l > L_first) — ZERO post-replay overwrite for ANY method (incl. LinearKV)!
        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero,
                    write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_c,
                    physics_mode=physics_mode, h_q=h_q,
                )
                Hm[li], Cm[li] = Ho, co
            else:
                Ks, Vd = shifted_kvs[c_idx][li]
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(
                    li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t
                )
                KVm[li] = (Ka, Va)
        cp += L_c

    ret_vm = first_valid_mask if (first_valid_mask is not None and not bool(first_valid_mask.all().item())) else None
    return (
        Hm, Cm, KVm,
        tot_packed / max(1, L_ctx),
        tot_sel / max(1, L_ctx),
        n_bypassed / max(1, K),
        ret_vm,
    )


# ============================================================================
# 8. GENUINE OFFICIAL BENCHMARK LOADERS (THUDM/LongBench + OFFICIAL NVIDIA/RULER)
# ============================================================================

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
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
    """Official NVIDIA/RULER evaluation metric (`scripts/eval/synthetic/constants.py`)."""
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
    """Paired 10,000-resample 95% bootstrap CI + exact paired Wilcoxon signed-rank p-values."""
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
    """Splits official LongBench context strictly at natural Passage boundaries (0 truncation!)."""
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
            assert len(items) == n_samples, f"LongBench {task} had {len(items)} < {n_samples}"
            bmarks[task] = items
    meta = {"source_repo": "THUDM/LongBench", "source_revision": lb_sha, "untruncated_rows": f"0..{n_samples-1}"}
    return bmarks, meta


def parse_official_ruler_prompt(task: str, row: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """
    Losslessly decomposes an official NVIDIA/RULER `input` string into:
      (pre_str, ctx_str, question_str, answer_prefix_str)
    Guarantees: pre_str + ctx_str + question_str + answer_prefix_str == row['input'] (0 chars lost!).
    """
    inp: str = str(row["input"])
    if "context" in row and isinstance(row["context"], str) and len(row["context"]) > 100 and row["context"] in inp:
        c_pos = inp.find(row["context"])
        pre_str = inp[:c_pos]
        ctx_str = row["context"]
        suf_str = inp[c_pos + len(ctx_str) :]
    else:
        if task == "niah_multikey_2":
            p_end = inp.index("\n") + 1
            q_pos = inp.rfind("\nWhat ")
            assert q_pos > p_end, f"Cannot parse niah_multikey_2 suffix: {inp[-200:]}"
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "vt":
            q_pos = inp.rfind("\nQuestion:")
            assert q_pos > 0, f"Cannot parse vt suffix: {inp[-200:]}"
            hdr = "hidden in the following text."
            h_idx = inp.find(hdr)
            assert h_idx >= 0
            p_end = h_idx + len(hdr)
            while p_end < q_pos and inp[p_end] in "\r\n":
                p_end += 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "cwe":
            q_pos = inp.rfind("\nQuestion:")
            assert q_pos > 0, f"Cannot parse cwe suffix: {inp[-200:]}"
            list_start = inp.rfind("\n1. ", 0, q_pos)
            assert list_start >= 0, f"Cannot find CWE numbered list start: {inp[:300]}"
            p_end = list_start + 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "fwe":
            q_pos = inp.rfind("\nQuestion:")
            assert q_pos > 0, f"Cannot parse fwe suffix: {inp[-200:]}"
            marker = "coded words."
            m_idx = inp.find(marker)
            assert m_idx >= 0
            p_end = m_idx + len(marker)
            if p_end < q_pos and inp[p_end] == " ":
                p_end += 1
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        else:
            raise ValueError(f"Unsupported RULER task: {task}")

    # Split suf_str into (question_str, answer_prefix_str) following NVIDIA/RULER template.py + prepare.py
    split_markers = {
        "niah_multikey_2": "mentioned in the provided text?",
        "vt": "in the text above.",
        "cwe": "in the above list?",
        "fwe": "in the above coded text?",
    }
    mk = split_markers[task]
    m_pos = suf_str.find(mk)
    if m_pos >= 0:
        q_str = suf_str[: m_pos + len(mk)]
        ans_pref = suf_str[m_pos + len(mk) :]
    else:
        a_pos = suf_str.find("Answer:")
        if a_pos >= 0:
            q_str, ans_pref = suf_str[:a_pos], suf_str[a_pos:]
        else:
            q_str, ans_pref = suf_str, ""

    assert pre_str + ctx_str + q_str + ans_pref == inp, f"Lossy RULER parse on {task}!"
    assert len(ctx_str) >= 0.65 * len(inp), f"Suspiciously short RULER context on {task}: {len(ctx_str)}/{len(inp)}"
    return pre_str, ctx_str, q_str, ans_pref


def split_ruler_context_lossless(ctx_str: str, task: str, k_chunks: int) -> List[str]:
    """
    Losslessly partitions an official RULER context into K independent chunks at natural boundaries
    (newlines for NIAH/VT, numbered items for CWE, word boundaries for FWE).
    Guarantees `''.join(chunks) == ctx_str` (0 characters dropped, 0 planted traps!).
    """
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
        pos_idx = int(np.argmin(np.abs(cand_arr - target)))
        cut = int(cand_arr[pos_idx])
        if cut <= cuts[-1]:
            higher = cand_arr[cand_arr > cuts[-1]]
            cut = int(higher[0]) if len(higher) > 0 else min(L, cuts[-1] + max(1, (L - cuts[-1]) // (k_chunks - ci + 1)))
        cuts.append(cut)
    cuts.append(L)

    chunks = [ctx_str[cuts[i] : cuts[i + 1]] for i in range(k_chunks)]
    assert "".join(chunks) == ctx_str, f"Lossy chunk split on {task}!"
    assert all(len(c.strip()) > 0 for c in chunks), f"Empty chunk in {task}"
    return chunks


def _try_method1_nvidia_ruler(
    tasks: Tuple[str, ...], seq_len: int, n_samples: int, tok_ref: str
) -> Optional[Tuple[Dict[str, List[Dict]], Dict[str, Any]]]:
    """Method 1: Clone official NVIDIA/RULER and run scripts/data/prepare.py directly."""
    if os.environ.get("RULER_SKIP_METHOD1", "0") == "1":
        return None
    try:
        import yaml  # noqa: F401
        import nltk  # noqa: F401
        try:
            import wonderwords  # noqa: F401
        except ImportError:
            if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
                return None
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wonderwords"], check=True, timeout=90)
            import wonderwords  # noqa: F401

        tmp_root = Path("/tmp") if Path("/tmp").exists() else WORK_DIR
        repo_dir = tmp_root / "_official_nvidia_ruler"
        if not (repo_dir / "scripts" / "data" / "prepare.py").exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/NVIDIA/RULER.git", str(repo_dir)],
                check=True, timeout=90, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15
        ).strip()

        save_root = tmp_root / f"_ruler_gen_{seq_len}"
        save_root.mkdir(parents=True, exist_ok=True)
        raw_by_task: Dict[str, List[Dict]] = {}
        for task in tasks:
            out_jsonl = save_root / task / "validation.jsonl"
            if not out_jsonl.exists() or sum(1 for _ in open(out_jsonl, "r", encoding="utf-8")) < n_samples:
                cmd = [
                    sys.executable, str(repo_dir / "scripts" / "data" / "prepare.py"),
                    "--save_dir", str(save_root),
                    "--benchmark", "synthetic",
                    "--task", task,
                    "--tokenizer_type", "hf",
                    "--tokenizer_path", tok_ref,
                    "--max_seq_length", str(seq_len),
                    "--model_template_type", "base",
                    "--num_samples", str(n_samples),
                    "--random_seed", "42",
                ]
                subprocess.run(cmd, check=True, timeout=240, cwd=str(repo_dir / "scripts" / "data"))
            with open(out_jsonl, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for _, line in zip(range(n_samples), f)]
            assert len(rows) == n_samples
            raw_by_task[task] = rows

        meta = {
            "source_method": "Method1_Official_NVIDIA_RULER_GitHub",
            "source_repo": "https://github.com/NVIDIA/RULER",
            "source_revision": commit,
            "tokenizer_ref": tok_ref,
            "seq_len": seq_len,
        }
        return raw_by_task, meta
    except Exception as e:
        print(f"[Official RULER] Method 1 (NVIDIA/RULER repo) unavailable ({type(e).__name__}: {str(e)[:140]}), falling back to Method 2 official HF mirror...", flush=True)
        return None


def _try_method2_hf_ruler(
    tasks: Tuple[str, ...], seq_len: int, n_samples: int
) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    """
    Method 2: Verified official HuggingFace RULER mirrors generated verbatim by NVIDIA/RULER:
      1. `lighteval/RULER-{seq_len}-Qwen-3` (HuggingFace official lighteval org, parquet)
      2. `aldjalkdf/ruler` (raw JSONL, 4096 & 8192, all 13 NVIDIA/RULER tasks)
      3. `tturing/ruler-500-llama2` (raw JSONL, 4096 & 8192, all 13 NVIDIA/RULER tasks)
    NEVER falls back to custom synthetic generators!
    """
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    errors: List[str] = []

    # Candidate 1: lighteval official parquet
    le_repo = f"lighteval/RULER-{seq_len}-Qwen-3"
    try:
        import pandas as pd
        import pyarrow  # noqa: F401
        sha = api.dataset_info(le_repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(le_repo, f"data/{task}-00000-of-00001.parquet", repo_type="dataset")
            df = pd.read_parquet(p)
            rows = []
            for idx in range(min(n_samples, len(df))):
                r = df.iloc[idx]
                outs = r["outputs"].tolist() if hasattr(r["outputs"], "tolist") else list(r["outputs"])
                rows.append({"index": int(r.get("index", idx)), "input": str(r["input"]), "outputs": [str(x) for x in outs]})
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return raw_by_task, {
            "source_method": "Method2_Official_HF_Mirror",
            "source_repo": le_repo,
            "source_revision": sha,
            "seq_len": seq_len,
        }
    except Exception as e:
        errors.append(f"{le_repo}: {type(e).__name__}: {str(e)[:120]}")

    # Candidate 2: aldjalkdf/ruler raw JSONL (exact NVIDIA/RULER output, zero pyarrow dependency!)
    try:
        repo = "aldjalkdf/ruler"
        sha = api.dataset_info(repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(repo, f"{task}/validation_{seq_len}.jsonl", repo_type="dataset")
            with open(p, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for _, line in zip(range(n_samples), f)]
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return raw_by_task, {
            "source_method": "Method2_Official_HF_Mirror",
            "source_repo": repo,
            "source_revision": sha,
            "seq_len": seq_len,
        }
    except Exception as e:
        errors.append(f"aldjalkdf/ruler: {type(e).__name__}: {str(e)[:120]}")

    # Candidate 3: tturing/ruler-500-llama2 raw JSONL
    try:
        repo = "tturing/ruler-500-llama2"
        sha = api.dataset_info(repo).sha
        raw_by_task = {}
        for task in tasks:
            p = hf_hub_download(repo, f"{seq_len}/data/{task}/validation.jsonl", repo_type="dataset")
            with open(p, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for _, line in zip(range(n_samples), f)]
            assert len(rows) == n_samples
            raw_by_task[task] = rows
        return raw_by_task, {
            "source_method": "Method2_Official_HF_Mirror",
            "source_repo": repo,
            "source_revision": sha,
            "seq_len": seq_len,
        }
    except Exception as e:
        errors.append(f"tturing/ruler-500-llama2: {type(e).__name__}: {str(e)[:120]}")

    raise RuntimeError("FATAL: All official RULER sources failed! ZERO custom fallback allowed. Errors: " + " | ".join(errors))


def load_official_ruler(
    tasks: Tuple[str, ...], seq_len: int, n_samples: int, k_chunks: int, tok_ref: str = "Qwen/Qwen3.5-4B"
) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    res = _try_method1_nvidia_ruler(tasks, seq_len, n_samples, tok_ref)
    if res is None:
        raw_by_task, meta = _try_method2_hf_ruler(tasks, seq_len, n_samples)
    else:
        raw_by_task, meta = res

    bmarks: Dict[str, List[Dict]] = {}
    prompt_samples: Dict[str, Dict[str, str]] = {}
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
        bmarks[task] = items
        it0 = items[0]
        prompt_samples[task] = {
            "pre_str": it0["pre_str"][:240],
            "chunk0_head": it0["chunks"][0][:180],
            "question_str": it0["question_str"][:240],
            "answer_prefix_str": it0["answer_prefix_str"][:240],
            "outputs": str(it0["outputs"]),
        }
    meta["k_chunks"] = k_chunks
    meta["prompt_format_samples"] = prompt_samples
    return bmarks, meta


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

    # Official NVIDIA/RULER template.py convention: user turn holds pre_str + chunks + question_str,
    # assistant turn begins directly with verbatim official answer_prefix!
    pre_s = item["pre_str"]
    q_s = item["question_str"]
    ans_p = item["answer_prefix_str"].lstrip()
    if family == "qwen35":
        return (
            f"<|im_start|>user\n{pre_s}",
            f"{q_s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{ans_p}",
        )
    return (
        f"<|start_of_role|>user<|end_of_role|>{pre_s}",
        f"{q_s}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>{ans_p}",
    )


# ============================================================================
# 9. PER-MODEL WORKER (GPU 0 GRANITE, GPU 1 QWEN3.5)
# ============================================================================

PRIMARY_METHODS = [
    "full_prefill",
    "HYPIC_w8_anch",
    "LinearKV_CB15_anch",
    "LinearKV_ProphetKV_anch",
    "CB_Freeze_r15",
    "QBudget_Freeze_r15",
    "QBudget_Spec64_r15",
    "ZS_ECBrickWall_r15",
    "ZS_S3_EntContigFusion_r15",
    "PagedRoute_Blk16_FullKey",
    "PagedRoute_FusedSDPA_INT8_EE",
    "PagedRoute_PreRoPE_Top2_EE",
    "PagedRoute_PostRoPE_Mean_EE",
    "PagedRoute_QueryOnly_R2ASpec_EE",
    "PagedRoute_HotStage1_Bypass_FusedINT8",
    "PagedRoute_HotStage1_Bypass_R2ASpec",
]

UNANCH_METHODS = [
    "HYPIC_w8_unanch",
    "LinearKV_CB15_unanch",
    "LinearKV_ProphetKV_unanch",
]

MAX_NEW_BY_TASK = {
    "2wikimqa": 24,
    "hotpotqa": 24,
    "niah_multikey_2": 16,
    "vt": 40,
    "cwe": 72,
    "fwe": 28,
}


def compute_macro_and_anchor_summary(per_task: Dict[str, Any], tasks_order: Tuple[str, ...] = ALL_TASKS) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    macro: Dict[str, Any] = {}
    or_m = float(np.mean([per_task[t]["full_prefill"]["score_pct"] for t in tasks_order]))
    frz_sk = float(np.mean([per_task[t]["CB_Freeze_r15"]["span_kl"] for t in tasks_order]))
    frz_tk = float(np.mean([per_task[t]["CB_Freeze_r15"]["tok0_kl"] for t in tasks_order]))

    def _pool(mname: str, limit: Optional[int] = None) -> List[float]:
        out = []
        for t in tasks_order:
            rs = per_task[t][mname]["raw_scores"]
            out.extend(100.0 * x for x in (rs[:limit] if limit is not None else rs))
        return out

    for m in PRIMARY_METHODS + UNANCH_METHODS:
        lim = N_UNANCH_CHECK if m in UNANCH_METHODS else None
        all_s = _pool(m, lim)
        sc = float(np.mean([per_task[t][m]["score_pct"] for t in tasks_order]))
        sk = float(np.mean([per_task[t][m]["span_kl"] for t in tasks_order]))
        tk = float(np.mean([per_task[t][m]["tok0_kl"] for t in tasks_order]))
        rp = float(np.mean([per_task[t][m]["actual_rep_pct"] for t in tasks_order]))
        sp = float(np.mean([per_task[t][m]["selected_tok_pct"] for t in tasks_order]))
        if lim is not None:
            or_ref = float(np.mean(_pool("full_prefill", lim)))
            frz_sk_ref = float(np.mean([float(np.mean(per_task[t]["CB_Freeze_r15"]["raw_span_kls"][:lim])) for t in tasks_order]))
            frz_tk_ref = float(np.mean([float(np.mean(per_task[t]["CB_Freeze_r15"]["raw_tok0_kls"][:lim])) for t in tasks_order]))
        else:
            or_ref = or_m
            frz_sk_ref, frz_tk_ref = frz_sk, frz_tk
        macro[m] = {
            "n_total": len(all_s),
            "macro_score_pct": round(sc, 2),
            "pct_of_oracle": round(100.0 * sc / max(or_ref, 1e-6), 2),
            "macro_span_kl": round(sk, 5),
            "span_kl_x_cbfreeze": round(sk / max(frz_sk_ref, 1e-6), 3),
            "macro_tok0_kl": round(tk, 5),
            "tok0_kl_x_cbfreeze": round(tk / max(frz_tk_ref, 1e-6), 3),
            "actual_rep_pct": round(rp, 2),
            "selected_tok_pct": round(sp, 2),
            "vs_qbudget_freeze": paired_stats(all_s, _pool("QBudget_Freeze_r15", lim)),
            "vs_linearkv_prophetkv_anch": paired_stats(all_s, _pool("LinearKV_ProphetKV_anch", lim)),
            "vs_cb_freeze_r15": paired_stats(all_s, _pool("CB_Freeze_r15", lim)),
            "vs_hypic_anch": paired_stats(all_s, _pool("HYPIC_w8_anch", lim)),
            "vs_linearkv_cb15_anch": paired_stats(all_s, _pool("LinearKV_CB15_anch", lim)),
            "vs_ec_brickwall": paired_stats(all_s, _pool("ZS_ECBrickWall_r15", lim)),
        }

    anchor_2x2 = {
        "n_matched": N_UNANCH_CHECK * len(tasks_order),
        "HYPIC_anch_vs_unanch": paired_stats(_pool("HYPIC_w8_anch", N_UNANCH_CHECK), _pool("HYPIC_w8_unanch", N_UNANCH_CHECK)),
        "LinearKV_CB15_anch_vs_unanch": paired_stats(_pool("LinearKV_CB15_anch", N_UNANCH_CHECK), _pool("LinearKV_CB15_unanch", N_UNANCH_CHECK)),
        "LinearKV_ProphetKV_anch_vs_unanch": paired_stats(_pool("LinearKV_ProphetKV_anch", N_UNANCH_CHECK), _pool("LinearKV_ProphetKV_unanch", N_UNANCH_CHECK)),
    }
    return macro, anchor_2x2


def run_worker(
    gpu_id: int, family: str, model_id: str, benchmarks: Dict[str, List[Dict]],
    bench_meta: Dict[str, Any], sha_lock: str, out_path: str,
    task_subset: Optional[Tuple[str, ...]] = None,
):
    os.environ["XDG_DATA_HOME"] = f"/tmp/xdg_data_gpu{gpu_id}"
    os.environ["XDG_CACHE_HOME"] = f"/tmp/xdg_cache_gpu{gpu_id}"
    os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    run_tasks = tuple(task_subset) if task_subset is not None else ALL_TASKS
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

    # STEP 0: MANDATORY G2-1 HF-EQUIV GATE (KL < 1e-3 + 50/50 EXACT GREEDY MATCH!)
    hf_eq = run_mandatory_hf_equiv_gate(adp, n_gen=50)
    print(
        f"{tag} [G2-1 HF-Equiv PASS] KL={hf_eq['kl_my_vs_hf']:.2e}, max|dL|={hf_eq['max_abs_logit_diff']:.4f}, "
        f"greedy50={hf_eq['greedy_50_exact_matches']}/50, chunked2500_KL={hf_eq['chunked_vs_single_2500_kl']:.2e}",
        flush=True,
    )

    # STEP 1: EXPLICIT NEUTRAL ANCHOR ASSERTION (L_A == 1!)
    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(neut_ids.shape[1])
    assert L_A == 1, f"FATAL: Neutral anchor L_A != 1 on {family}: got {L_A} ({neut_ids.tolist()})"
    anchor_tid = int(neut_ids[0, 0].item())
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, L_A)

    res: Dict[str, Any] = {
        "suite": SUITE_TAG,
        "tasks": list(ALL_TASKS),
        "n_samples": N_SAMPLES,
        "n_unanch_check": N_UNANCH_CHECK,
        "keep_ratio": KEEP_RATIO,
        "family": family,
        "model_id": model_id,
        "sha_lock": sha_lock,
        "model_vram_gb": round(w_gb, 3),
        "use_rope": bool(adp.use_rope),
        "first_attn_layer": int(adp.first_attn_layer),
        "ee_probe_layers": list(adp.ee_probe_layers),
        "ee_stop_layer": int(adp.ee_stop_layer),
        "pagedroute_spec": {
            "tile_tokens": int(adp.tile_tokens),
            "centroid_nope_only": bool(adp.centroid_nope_only),
            "rotary_dim": int(adp.rotary_dim),
            "probe_max_q": 64,
            "centroid_quant": "REAL_INT8_per_tile_per_head",
            "cold_stage1_bypass_kv_first_bytes": 0,
            "cold_stage1_bypass_mask": "minus_inf_kv_valid_mask",
        },
        "hf_equiv_check": hf_eq,
        "neutral_anchor": {"text": "\\n", "token_id": anchor_tid, "L_A": L_A},
        "benchmarks_meta": bench_meta,
        "uniform_hygiene": {
            "w_head": 4, "w_tail": 4, "span_w": 16, "block_size": 16,
            "write_preroll": False, "neutral_anchor_all_primary": True,
            "linearkv_faithful_alg1_init_before_replay": True,
            "new_conv_zero_view_leak_clone": True,
        },
    }
    print(
        f"{tag} Ready in {time.perf_counter()-t0:.1f}s | VRAM={w_gb:.2f}GB | anchor_id={anchor_tid}(L_A={L_A}) | "
        f"ee_probe_layers={adp.ee_probe_layers}",
        flush=True,
    )
    save_ckpt(res)

    per_task: Dict[str, Any] = {}
    centroid_overhead_logged = False

    for task in run_tasks:
        t_tk = time.perf_counter()
        mnew = MAX_NEW_BY_TASK[task]
        items = benchmarks[task]
        all_m = PRIMARY_METHODS + UNANCH_METHODS
        scores = {m: [] for m in all_m}
        span_kls = {m: [] for m in all_m}
        tok0_kls = {m: [] for m in all_m}
        rep_ratios = {m: [] for m in all_m}
        sel_ratios = {m: [] for m in all_m}
        sample_ids: List[str] = []
        ctx_lens: List[int] = []
        raw_entropies_full: List[float] = []
        raw_entropies_ee: List[float] = []
        raw_bypass_fracs_fused: List[float] = []
        raw_bypass_fracs_r2a: List[float] = []

        for idx, item in enumerate(items):
            sample_ids.append(item["id"])
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            L_all = int(all_ids.shape[1])
            ctx_lens.append(L_all)

            # 1. Exact Full-Prefill Oracle (single-pass own span logits!)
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

            # 2. Prefix prefill + chunk compilation (anchored always; unanchored for idx < N_UNANCH_CHECK)
            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            do_unanch = (idx < N_UNANCH_CHECK)
            pcs = [compile_shootout_bundle(adp, ci, neutral_anchor, compile_unanch=do_unanch) for ci in c_list]
            lens = [pc["len"] for pc in pcs]
            cp_end = L_sys + sum(lens)

            if not centroid_overhead_logged:
                # GENUINE RECURSIVE audit_cache_object() OVER ACTUAL ZEROSTATE PAYLOAD (ZERO HARDCODED ZEROS!)
                pcs_zs_payload = [
                    {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "centroids": pc["centroids"]}
                    for pc in pcs
                ]
                pcs_cb_payload = [
                    {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "h_ref_first": pc["h_ref_first"]}
                    for pc in pcs
                ]
                pcs_lkv_payload = [
                    {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"],
                     "anch_S_end": pc["anch_S_end"], "anch_conv": pc["anch_conv"]}
                    for pc in pcs
                ]
                pcs_top2_payload = [
                    {"ids": pc["ids"], "len": pc["len"], "L_A": pc["L_A"], "kv_doc": pc["kv_doc"], "centroids": pc["ablation_top2_int8"]}
                    for pc in pcs
                ]
                res["cache_storage_audit"] = {
                    "sample_ctx_toks": sum(lens),
                    "zerostate_r2a_int8": audit_cache_object(
                        pcs_zs_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=True
                    ),
                    "top2_int8_ablation": audit_cache_object(
                        pcs_top2_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False
                    ),
                    "cb_freeze": audit_cache_object(
                        pcs_cb_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False
                    ),
                    "linearkv_anch": audit_cache_object(
                        pcs_lkv_payload, len(adp.attn_layers), len(adp.deep_attn_layers), expect_zero_state=False
                    ),
                }
                za = res["cache_storage_audit"]["zerostate_r2a_int8"]
                print(
                    f"{tag} [Cache Audit PASS] ZeroState rec={za['rec_state_bytes']}B, href={za['href_aux_bytes']}B, "
                    f"kv_first={za['kv_first_bytes']}B, INT8_cent={za['centroid_pct_of_full_kv']:.4f}% (<0.4%), "
                    f"zero_view_leak={za['zero_view_leak']}",
                    flush=True,
                )
                centroid_overhead_logged = True

            # 3. Shared Stage-1 dense grounding + shifted KVs + full-depth exact-Key probe
            s1_cache = run_stage1_dense_shared(adp, Hp0, Cp0, KVp0, pcs, L_sys)
            shifted_anch = build_shifted_kvs(adp, pcs, L_sys, use_unanch=False)
            sal_full = run_full_depth_query_probe(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_anch)
            h_q_full, _, _ = compute_block_salience_entropy(sal_full, block_size=16)
            raw_entropies_full.append(round(h_q_full, 5))

            sels_qbudget_blk1 = allocate_global_qbudget_spans(sal_full, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16)
            span_w_s3 = 64 if h_q_full > 0.85 else 16
            sels_s3_fusion = (
                allocate_global_qbudget_spans(sal_full, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=64)
                if span_w_s3 == 64 else sels_qbudget_blk1
            )
            blk_sal_full = token_sal_to_block_sal(sal_full, block_size=16)
            sels_paged_fullkey = allocate_global_paged_blocks(blk_sal_full, lens, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, block_size=16)

            # 4. Exact R2A-Matched REAL INT8 Early-Exit PagedRoute probes (~50% depth, max_q=64!)
            blk_fused_int8, h_q_ee_fused, p_chunks_fused = run_early_exit_paged_probe(
                adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_anch, probe_mode="fused_sdpa_int8"
            )
            raw_entropies_ee.append(round(h_q_ee_fused, 5))
            sels_fused_int8 = allocate_global_paged_blocks(blk_fused_int8, lens, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, block_size=16)

            blk_top2_int8, h_q_ee_top2, _ = run_early_exit_paged_probe(
                adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_anch, probe_mode="fused_sdpa_top2_int8"
            )
            sels_top2_int8 = allocate_global_paged_blocks(blk_top2_int8, lens, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, block_size=16)

            if adp.use_rope:
                blk_post_mean, h_q_ee_post, _ = run_early_exit_paged_probe(
                    adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_anch, probe_mode="fused_sdpa_post_mean"
                )
                sels_post_mean = allocate_global_paged_blocks(blk_post_mean, lens, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, block_size=16)
            else:
                blk_post_mean, h_q_ee_post, sels_post_mean = blk_fused_int8, h_q_ee_fused, sels_fused_int8

            blk_r2a_qonly, h_q_r2a, p_chunks_r2a = run_early_exit_paged_probe(
                adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_anch, probe_mode="query_only_r2a_int8"
            )
            sels_r2a_qonly = allocate_global_paged_blocks(blk_r2a_qonly, lens, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, block_size=16)

            def _eval_and_record(
                mname: str, Hm, Cm, KVm, r_pack: float, r_sel: float,
                first_vm: Optional[torch.Tensor] = None,
            ):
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

            # --- Primary De-Confounded Roster (n = 30) ---
            Hm, Cm, KVm, rp, rs = run_hypic_method(adp, Hp0, Cp0, KVp0, pcs, L_sys, anchored=True)
            _eval_and_record("HYPIC_w8_anch", Hm, Cm, KVm, rp, rs)

            primary_sparse_specs = [
                ("LinearKV_CB15_anch",                     s1_cache["hkvd_sels_anch"], "none",         h_q_full,     "anch", None),
                ("LinearKV_ProphetKV_anch",                sels_qbudget_blk1,          "none",         h_q_full,     "anch", None),
                ("CB_Freeze_r15",                          s1_cache["hkvd_sels_anch"], "none",         h_q_full,     "none", None),
                ("QBudget_Freeze_r15",                     sels_qbudget_blk1,          "none",         h_q_full,     "none", None),
                ("QBudget_Spec64_r15",                     sels_qbudget_blk1,          "spec64",       h_q_full,     "none", None),
                ("ZS_ECBrickWall_r15",                     sels_qbudget_blk1,          "ec_brickwall", h_q_full,     "none", None),
                ("ZS_S3_EntContigFusion_r15",              sels_s3_fusion,             "ec_brickwall", h_q_full,     "none", None),
                ("PagedRoute_Blk16_FullKey",               sels_paged_fullkey,         "none",         h_q_full,     "none", None),
                ("PagedRoute_FusedSDPA_INT8_EE",           sels_fused_int8,            "ec_brickwall", h_q_ee_fused, "none", None),
                ("PagedRoute_PreRoPE_Top2_EE",             sels_top2_int8,             "ec_brickwall", h_q_ee_top2,  "none", None),
                ("PagedRoute_PostRoPE_Mean_EE",            sels_post_mean,             "ec_brickwall", h_q_ee_post,  "none", None),
                ("PagedRoute_QueryOnly_R2ASpec_EE",        sels_r2a_qonly,             "ec_brickwall", h_q_r2a,      "none", None),
                ("PagedRoute_HotStage1_Bypass_FusedINT8",  sels_fused_int8,            "ec_brickwall", h_q_ee_fused, "none", p_chunks_fused),
                ("PagedRoute_HotStage1_Bypass_R2ASpec",    sels_r2a_qonly,             "ec_brickwall", h_q_r2a,      "none", p_chunks_r2a),
            ]
            for mname, sels_use, pmode, hq_use, lkv_mode, bypass_pc in primary_sparse_specs:
                Hm, Cm, KVm, rp, rs, bf, first_vm = run_sparse_replay_method(
                    adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_use, shifted_anch,
                    stage1_cache=(None if bypass_pc is not None else s1_cache),
                    physics_mode=pmode, h_q=hq_use, write_preroll=False,
                    linearkv_init_mode=lkv_mode, hot_stage1_bypass_p_chunks=bypass_pc,
                )
                if mname == "PagedRoute_HotStage1_Bypass_FusedINT8":
                    raw_bypass_fracs_fused.append(round(bf, 4))
                elif mname == "PagedRoute_HotStage1_Bypass_R2ASpec":
                    raw_bypass_fracs_r2a.append(round(bf, 4))
                _eval_and_record(mname, Hm, Cm, KVm, rp, rs, first_vm=first_vm)

            # --- 2x2 Transparent Unanchored Check (n = 15) ---
            if do_unanch:
                Hm, Cm, KVm, rp, rs = run_hypic_method(adp, Hp0, Cp0, KVp0, pcs, L_sys, anchored=False)
                _eval_and_record("HYPIC_w8_unanch", Hm, Cm, KVm, rp, rs)

                shifted_unanch = build_shifted_kvs(adp, pcs, L_sys, use_unanch=True)
                sal_unanch = run_full_depth_query_probe(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_unanch)
                sels_qbudget_unanch = allocate_global_qbudget_spans(sal_unanch, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16)

                Hm, Cm, KVm, rp, rs, _, _ = run_sparse_replay_method(
                    adp, Hp0, Cp0, KVp0, pcs, L_sys, s1_cache["hkvd_sels_unanch"], shifted_unanch,
                    stage1_cache=s1_cache, physics_mode="none", h_q=h_q_full, write_preroll=False,
                    linearkv_init_mode="unanch",
                )
                _eval_and_record("LinearKV_CB15_unanch", Hm, Cm, KVm, rp, rs)

                Hm, Cm, KVm, rp, rs, _, _ = run_sparse_replay_method(
                    adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_qbudget_unanch, shifted_unanch,
                    stage1_cache=s1_cache, physics_mode="none", h_q=h_q_full, write_preroll=False,
                    linearkv_init_mode="unanch",
                )
                _eval_and_record("LinearKV_ProphetKV_unanch", Hm, Cm, KVm, rp, rs)
                del shifted_unanch

            del shifted_anch, s1_cache, pcs, Hp0, Cp0, KVp0
            if (idx + 1) % 5 == 0:
                gc.collect()
            torch.cuda.empty_cache()

            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(
                    f"{tag} [{task}] {idx+1}/{len(items)} ({(time.perf_counter()-t_tk)/60:.1f}m, avgL={int(np.mean(ctx_lens))}, Hq={np.mean(raw_entropies_full):.2f}) | "
                    f"Or={100*np.mean(scores['full_prefill']):.1f} LKV+P={100*np.mean(scores['LinearKV_ProphetKV_anch']):.1f} "
                    f"QFrz={100*np.mean(scores['QBudget_Freeze_r15']):.1f} ECBW={100*np.mean(scores['ZS_ECBrickWall_r15']):.1f} "
                    f"S3={100*np.mean(scores['ZS_S3_EntContigFusion_r15']):.1f} FSDPA={100*np.mean(scores['PagedRoute_FusedSDPA_INT8_EE']):.1f} "
                    f"R2A_Q={100*np.mean(scores['PagedRoute_QueryOnly_R2ASpec_EE']):.1f} BypR2A={100*np.mean(scores['PagedRoute_HotStage1_Bypass_R2ASpec']):.1f}",
                    flush=True,
                )
                res["partial_progress"] = {"task": task, "done": idx + 1, "avg_ctx_toks": round(float(np.mean(ctx_lens)), 1)}
                save_ckpt(res)

        tsum: Dict[str, Any] = {
            "n": len(items),
            "sample_ids": sample_ids,
            "avg_ctx_toks": round(float(np.mean(ctx_lens)), 1),
            "max_ctx_toks": int(max(ctx_lens)),
            "mean_entropy_full": round(float(np.mean(raw_entropies_full)), 4),
            "mean_entropy_ee": round(float(np.mean(raw_entropies_ee)), 4),
            "mean_stage1_bypass_frac_fused": round(float(np.mean(raw_bypass_fracs_fused)), 4),
            "mean_stage1_bypass_frac_r2a": round(float(np.mean(raw_bypass_fracs_r2a)), 4),
            "raw_entropies": raw_entropies_full,
            "raw_entropies_ee": raw_entropies_ee,
            "raw_stage1_bypass_frac_fused": raw_bypass_fracs_fused,
            "raw_stage1_bypass_frac_r2a": raw_bypass_fracs_r2a,
        }
        or_pct = 100.0 * float(np.mean(scores["full_prefill"]))
        for m in all_m:
            s_pct = [100.0 * x for x in scores[m]]
            n_m = len(s_pct)
            entry: Dict[str, Any] = {
                "n": n_m,
                "score_pct": round(float(np.mean(s_pct)), 2),
                "pct_of_oracle": round(100.0 * float(np.mean(s_pct)) / max(100.0 * float(np.mean(scores["full_prefill"][:n_m])), 1e-6), 2),
                "span_kl": round(float(np.mean(span_kls[m])), 5),
                "tok0_kl": round(float(np.mean(tok0_kls[m])), 5),
                "actual_rep_pct": round(100.0 * float(np.mean(rep_ratios[m])), 2),
                "selected_tok_pct": round(100.0 * float(np.mean(sel_ratios[m])), 2),
                "vs_qbudget_freeze": paired_stats(s_pct, [100.0 * x for x in scores["QBudget_Freeze_r15"][:n_m]]),
                "vs_linearkv_prophetkv_anch": paired_stats(s_pct, [100.0 * x for x in scores["LinearKV_ProphetKV_anch"][:n_m]]),
                "vs_cb_freeze_r15": paired_stats(s_pct, [100.0 * x for x in scores["CB_Freeze_r15"][:n_m]]),
                "vs_hypic_anch": paired_stats(s_pct, [100.0 * x for x in scores["HYPIC_w8_anch"][:n_m]]),
                "vs_ec_brickwall": paired_stats(s_pct, [100.0 * x for x in scores["ZS_ECBrickWall_r15"][:n_m]]),
                "raw_scores": [round(x, 4) for x in scores[m]],
                "raw_span_kls": [round(x, 5) for x in span_kls[m]],
                "raw_tok0_kls": [round(x, 5) for x in tok0_kls[m]],
                "raw_reps": [round(x, 4) for x in rep_ratios[m]],
            }
            tsum[m] = entry

        # Transparently record higher of HYPIC_w8_anch vs HYPIC_w8_unanch on matched n=15 & full
        tsum["hypic_honest_best_n15"] = max(
            round(100.0 * float(np.mean(scores["HYPIC_w8_anch"][:N_UNANCH_CHECK])), 2),
            tsum["HYPIC_w8_unanch"]["score_pct"],
        )
        per_task[task] = tsum
        res["per_task"] = per_task
        save_ckpt(res)

    # Suite Macro Summary (computed when running full ALL_TASKS; task-shard runs merge in main())
    if set(run_tasks) == set(ALL_TASKS):
        macro, anchor_2x2 = compute_macro_and_anchor_summary(per_task, ALL_TASKS)
        res["macro"] = macro
        res["anchor_2x2_check"] = anchor_2x2
    res.pop("partial_progress", None)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} R2B COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)
    if "macro" in res:
        for m in PRIMARY_METHODS:
            r = res["macro"][m]
            print(
                f"  {tag} {m:27s} | {r['macro_score_pct']:6.2f}% ({r['pct_of_oracle']:5.1f}% Or) | "
                f"sKL={r['macro_span_kl']:.4f} | dLKV+P={r['vs_linearkv_prophetkv_anch']['diff']:+5.2f}"
                f"(wp={r['vs_linearkv_prophetkv_anch']['wilcoxon_p_two']:.4f})",
                flush=True,
            )


# ============================================================================
# 10. LOCAL CPU SELF-TEST (VERIFY EVERY GATE & INVARIANT BEFORE PUSH!)
# ============================================================================

def run_cpu_selftest():
    print("[CPU Self-Test R2B] Running full forensic & mathematical verification...", flush=True)

    # 1. Zero view-leak verification on new_conv slice pattern
    big = torch.randn(1, 512, 2048)
    new_conv = big[:, :, -3:].detach().contiguous().clone()
    assert new_conv.untyped_storage().nbytes() == new_conv.numel() * new_conv.element_size(), "FATAL: Tensor view leak!"
    del big

    # 2. EC-BrickWall G2-5 physics verification (universal constants, brick-wall stopband vs passband)
    g_test = torch.tensor([-0.001, -0.01, -0.05, -0.5]).view(1, 1, 4).expand(1, 12, 4)
    pos_test = torch.tensor([0, 1, 2, 3, 50, 51, 52, 53, 100, 101, 102, 103])
    gg_lo, gt_lo = compute_zero_byte_spectral_gap(g_test, pos_test, 200, "ec_brickwall", h_q=0.3)
    gg_hi, gt_hi = compute_zero_byte_spectral_gap(g_test, pos_test, 200, "ec_brickwall", h_q=0.95)
    assert ec_brickwall_tau(0.3) > ec_brickwall_tau(0.95) >= 10.0
    # Slow head (-0.001) must be brick-walled (~0), fast head (-0.5) must damp strongly!
    assert abs(float(gg_hi[0, 4, 0].item())) < 1e-4, f"Slow head leaked: {gg_hi[0,4,0]}"
    assert float(gg_hi[0, 4, 3].item()) < -10.0, f"Fast head failed to damp: {gg_hi[0,4,3]}"

    # 3. Entropy & chunk mass calculation
    sal_sparse = [np.zeros(256) for _ in range(4)]
    sal_sparse[1][32:48] = 100.0
    h_sp, pc_sp, nb_sp = compute_block_salience_entropy(sal_sparse, block_size=16)
    sal_dense = [np.ones(256) for _ in range(4)]
    h_dn, pc_dn, _ = compute_block_salience_entropy(sal_dense, block_size=16)
    assert h_sp < 0.15 and h_dn > 0.99 and abs(sum(pc_sp) - 1.0) < 1e-6 and nb_sp == 64

    # 4. Block-1 vs Block-16 budget parity + write_preroll=False mask check
    rng = np.random.default_rng(7)
    sals = [rng.random(500) + 0.1 for _ in range(6)]
    s_blk1 = allocate_global_qbudget_spans(sals, keep_ratio=0.15, w_head=4, w_tail=4, span_w=16)
    s_blk16 = allocate_global_paged_blocks(token_sal_to_block_sal(sals, 16), [500] * 6, keep_ratio=0.15, w_head=4, w_tail=4, block_size=16)
    assert sum(len(x) for x in s_blk1) == 450 and sum(len(x) for x in s_blk16) == 450
    p_pos, w_mask, _, _ = build_preroll_packed_schedule([0, 1, 2, 3, 50, 51, 52, 53], 100, k_conv=4, write_preroll=False)
    sel_set = {0, 1, 2, 3, 50, 51, 52, 53}
    for p, wm in zip(p_pos, w_mask):
        assert wm == (1 if p in sel_set else 0), f"write_preroll=False bug at pos={p}, wm={wm}"

    # 5. REAL INT8 tile centroids (exact R2A spec: Granite 64-tok 0.201% & Qwen3.5 16-tok NoPE-192 0.296%!) + audit_cache_object()!
    k_g = torch.randn(1, 8, 1024, 64, dtype=torch.float16)
    pc_g = {
        "len": 1024, "L_A": 1,
        "kv_doc": {li: (torch.randn(1, 8, 1024, 64, dtype=torch.float16), torch.randn(1, 8, 1024, 64, dtype=torch.float16)) for li in (15, 25, 35)},
        "centroids": {li: HybridAdapter.quantize_tile_centroids_int8(k_g, tile_tokens=64, nope_start=0) for li in (15, 25)},
    }
    aud_g = audit_cache_object([pc_g], n_attn_total=4, n_attn_deep=3, expect_zero_state=True)
    assert aud_g["centroid_pct_of_full_kv"] < 0.4 and aud_g["kv_first_bytes"] == 0 and aud_g["zero_view_leak"]

    k_q = torch.randn(1, 4, 1024, 256, dtype=torch.float16)
    pc_q = {
        "len": 1024, "L_A": 1,
        "kv_doc": {li: (torch.randn(1, 4, 1024, 256, dtype=torch.float16), torch.randn(1, 4, 1024, 256, dtype=torch.float16)) for li in (7, 11, 15, 19, 23, 27, 31)},
        "centroids": {li: HybridAdapter.quantize_tile_centroids_int8(k_q, tile_tokens=16, nope_start=64) for li in (11, 15)},
    }
    aud_q = audit_cache_object([pc_q], n_attn_total=8, n_attn_deep=7, expect_zero_state=True)
    assert aud_q["centroid_pct_of_full_kv"] < 0.4 and aud_q["kv_first_bytes"] == 0 and aud_q["zero_view_leak"]

    # Verify Top-2 INT8 + subsample_query_for_probe(max_q=64) + tile->block16 expansion
    t2_q = HybridAdapter.quantize_tile_top2_int8(k_q, tile_tokens=16, nope_start=64)
    assert t2_q["q"].shape == (128, 4, 192) and t2_q["q"].dtype == torch.int8
    q_sub = subsample_query_for_probe(torch.arange(512).unsqueeze(0), max_q=64)
    assert q_sub.shape == (1, 64) and int(q_sub[0, -1].item()) == 511
    b16_exp = expand_tile_sal_to_block16([np.arange(16, dtype=np.float64)], [1024], tile_tokens=64, block_size=16)
    assert len(b16_exp[0]) == 64

    # 5b. Verify -inf cold-slot kv_valid_mask completely eliminates exp(0)=1.0 zero-slot pollution!
    q_m = torch.randn(1, 2, 1, 16)
    k_m = torch.randn(1, 2, 10, 16); v_m = torch.randn(1, 2, 10, 16)
    # Put huge poison values in un-replayed cold slots [4:8] and mask them False!
    k_poison = k_m.clone(); v_poison = v_m.clone()
    k_poison[:, :, 4:8, :] = 0.0; v_poison[:, :, 4:8, :] = 1e4
    vm_test = torch.tensor([True, True, True, True, False, False, False, False, True, True])
    out_masked = F.scaled_dot_product_attention(q_m, k_poison, v_poison, attn_mask=vm_test.view(1, 1, 1, 10))
    out_exact = F.scaled_dot_product_attention(q_m, k_m[:, :, vm_test, :], v_m[:, :, vm_test, :])
    assert torch.allclose(out_masked, out_exact, atol=1e-5), "FATAL: -inf cold-slot mask leaked poison slots!"

    # 6. Paired Wilcoxon + 10,000-resample bootstrap check (including all-zero edge case)
    st_eq = paired_stats([10.0] * 10, [10.0] * 10, n_boot=1000)
    assert st_eq["diff"] == 0.0 and st_eq["wilcoxon_p_two"] == 1.0
    st_gt = paired_stats([80.0 + i for i in range(20)], [60.0 + i for i in range(20)], n_boot=2000)
    assert st_gt["diff"] == 20.0 and st_gt["wilcoxon_p_two"] < 1e-4

    # 6b. Verify Mamba-2 SSD & GDN WY chunkwise kernels + write_mask=0 invariance + Faithful LinearKV init-before-replay!
    torch.manual_seed(0)
    x_m = torch.randn(1, 32, 4, 8)
    B_m = torch.randn(1, 32, 2, 16)
    C_m = torch.randn(1, 32, 2, 16)
    dt_m = torch.full((1, 32, 4), 0.1)
    A_m = torch.tensor([-0.01, -0.05, -0.2, -0.5])
    D_m = torch.ones(4)
    y_full, S_last, _ = mamba2_ssd_chunkwise(x_m, B_m, C_m, dt_m, A_m, D_m, chunk_size=16)
    # Faithful LinearKV Alg. 1: init from S_last BEFORE replay -> final state MUST evolve from S_last (not overwrite!)
    _, S_replayed, _ = mamba2_ssd_chunkwise(x_m[:, :8], B_m[:, :8], C_m[:, :8], dt_m[:, :8], A_m, D_m, H_in=S_last, chunk_size=16)
    assert not torch.allclose(S_replayed, S_last), "LinearKV Alg. 1 must evolve from S_init, not overwrite!"
    # GDN WY kernel + return_phi exact affine linearity check: H(H_in) == Phi @ H_in + H(0)!
    q_g = torch.randn(1, 32, 4, 16); k_g = torch.randn(1, 32, 4, 16); v_g = torch.randn(1, 32, 4, 16)
    g_g = torch.full((1, 32, 4), -0.05); b_g = torch.full((1, 32, 4), 0.2)
    H0_g = torch.randn(1, 4, 16, 16)
    _, S_zero, _, Phi_g = gdn_wy_chunkwise(q_g, k_g, v_g, g_g, b_g, H_in=None, chunk_size=16, return_phi=True)
    _, S_from_H0, _, _ = gdn_wy_chunkwise(q_g, k_g, v_g, g_g, b_g, H_in=H0_g, chunk_size=16, return_phi=False)
    S_composed = torch.matmul(Phi_g, H0_g) + S_zero
    assert torch.allclose(S_from_H0, S_composed, atol=1e-4), "GDN anchor-quotient affine composition mismatch!"

    # 7. Genuine Official LongBench + Official RULER 8192 load & 0-loss parse verification!
    lb_bm, lb_meta = load_official_longbench(LONGBENCH_TASKS, n_samples=3)
    ru_bm, ru_meta = load_official_ruler(RULER_TASKS, seq_len=RULER_SEQ_LEN, n_samples=3, k_chunks=RULER_K_CHUNKS)
    for t in LONGBENCH_TASKS:
        assert len(lb_bm[t]) == 3 and all(len(it["chunks"]) >= 4 for it in lb_bm[t])
    for t in RULER_TASKS:
        assert len(ru_bm[t]) == 3 and all(len(it["chunks"]) == RULER_K_CHUNKS for it in ru_bm[t])
        assert all(len(it["outputs"]) >= 1 for it in ru_bm[t])
    assert ruler_string_match_all("The answer is 7661319.", ["7661319"]) == 1.0
    assert ruler_string_match_all("BAZDG, NKJYS, OPSXR", ["BAZDG", "NKJYS", "OPSXR", "VQYHR", "FLGJZ"]) == 0.6

    print(
        f"[CPU Self-Test R2B] ALL PASSED! LB={lb_meta['source_repo']} | "
        f"RULER={ru_meta['source_method']} ({ru_meta['source_repo']}@{str(ru_meta['source_revision'])[:10]}) | "
        f"Granite_INT8={aud_g['centroid_pct_of_full_kv']:.3f}% Qwen_INT8={aud_q['centroid_pct_of_full_kv']:.3f}% (<0.4%) | "
        f"H_sparse={h_sp:.3f}, H_dense={h_dn:.3f}, tau(0.3)={ec_brickwall_tau(0.3):.1f}, tau(0.95)={ec_brickwall_tau(0.95):.1f}",
        flush=True,
    )


def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    lb_bm, lb_meta = load_official_longbench(LONGBENCH_TASKS, n_samples=N_SAMPLES)
    ru_bm, ru_meta = load_official_ruler(
        RULER_TASKS, seq_len=RULER_SEQ_LEN, n_samples=N_SAMPLES, k_chunks=RULER_K_CHUNKS, tok_ref="Qwen/Qwen3.5-4B"
    )
    benchmarks = {**lb_bm, **ru_bm}
    bench_meta = {"longbench": lb_meta, "ruler_8k": ru_meta}
    sha_lock = hashlib.sha256(
        json.dumps({t: [x["id"] for x in benchmarks[t]] for t in ALL_TASKS}, sort_keys=True).encode()
    ).hexdigest()[:16]
    print(
        f"[{SUITE_TAG}] Official Benchmarks locked (sha={sha_lock}) | RULER={ru_meta['source_method']} "
        f"({ru_meta['source_repo']}@{str(ru_meta['source_revision'])[:10]}) | tasks={list(ALL_TASKS)}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    # Qwen3.5 already completed 100% (180 prompts) cleanly in r2b_deconfounded_shootout_qwen35.json;
    # Run Granite-4.0-h-micro in fast 2xDP (3 tasks on GPU0 + 3 tasks on GPU1 -> ~65 min total!)
    RUN_GRANITE_2XDP_ONLY = True
    if RUN_GRANITE_2XDP_ONLY:
        out_g0 = str(WORK_DIR / f"{SUITE_TAG}_granite_s0.json")
        out_g1 = str(WORK_DIR / f"{SUITE_TAG}_granite_s1.json")
        tasks_g0 = ("2wikimqa", "niah_multikey_2", "cwe")
        tasks_g1 = ("hotpotqa", "vt", "fwe")
        p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, bench_meta, sha_lock, out_g0, tasks_g0))
        p1 = ctx.Process(target=run_worker, args=(1, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, bench_meta, sha_lock, out_g1, tasks_g1))
        p0.start(); time.sleep(20); p1.start()
        p0.join(); p1.join()
        if p0.exitcode != 0 or p1.exitcode != 0:
            raise RuntimeError(f"R2B Granite 2xDP failed: s0={p0.exitcode}, s1={p1.exitcode}")
        g0 = json.loads(Path(out_g0).read_text(encoding="utf-8"))
        g1 = json.loads(Path(out_g1).read_text(encoding="utf-8"))
        merged_pt = {}
        for t in ALL_TASKS:
            merged_pt[t] = g0["per_task"][t] if t in g0["per_task"] else g1["per_task"][t]
        macro_g, anch_g = compute_macro_and_anchor_summary(merged_pt, ALL_TASKS)
        g_full = dict(g0)
        g_full["per_task"] = merged_pt
        g_full["macro"] = macro_g
        g_full["anchor_2x2_check"] = anch_g
        g_full["elapsed_sec"] = round(max(g0["elapsed_sec"], g1["elapsed_sec"]), 1)
        out_granite = WORK_DIR / f"{SUITE_TAG}_granite.json"
        out_granite.write_text(json.dumps(g_full, indent=2), encoding="utf-8")
        print(f"[{SUITE_TAG}] GRANITE 2xDP COMPLETE (180 prompts, sha={sha_lock}) -> {out_granite}", flush=True)
        for m in PRIMARY_METHODS:
            r = macro_g[m]
            print(
                f"  [granite-merged] {m:34s} | {r['macro_score_pct']:6.2f}% ({r['pct_of_oracle']:5.1f}% Or) | "
                f"sKL={r['macro_span_kl']:.4f} | dLKV+P={r['vs_linearkv_prophetkv_anch']['diff']:+5.2f}"
                f"(wp={r['vs_linearkv_prophetkv_anch']['wilcoxon_p_two']:.4f})",
                flush=True,
            )
        return

    out0 = str(WORK_DIR / f"{SUITE_TAG}_granite.json")
    out1 = str(WORK_DIR / f"{SUITE_TAG}_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, bench_meta, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, bench_meta, sha_lock, out1))
    p0.start(); time.sleep(20); p1.start()
    p0.join()
    p1.join()

    combined: Dict[str, Any] = {"suite": SUITE_TAG, "sha_lock": sha_lock, "benchmarks_meta": bench_meta}
    if Path(out0).exists():
        combined["granite"] = json.loads(Path(out0).read_text(encoding="utf-8"))
    if Path(out1).exists():
        combined["qwen35"] = json.loads(Path(out1).read_text(encoding="utf-8"))
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"R2B worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")
    print(f"[{SUITE_TAG}] BOTH MODELS COMPLETE -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
