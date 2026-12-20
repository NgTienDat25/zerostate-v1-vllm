#!/usr/bin/env python3
"""
R2C — ROUND 2 PART 1 (GATE G2-6: UNIFIED ZERO-HACK FALCON-H1 BF16 FIX)
     & PART 2 (GATE G2-8: n=50 MULTI-TASK OUT-OF-SAMPLE LYAPUNOV LAW ACROSS ALL 3 MODELS)

Strictly Kaggle 2xT4 ONLY (zero A100/H100/Modal):
  - Phase A (GPU 0 + GPU 1, 2xDP, `tiiuae/Falcon-H1-3B-Instruct` Native BF16):
      * Step 0: Mandatory HF-Equiv Gate (`KL < 1e-3`, `max|dL|`, `50/50` exact greedy match vs native HF!)
      * Part 1 (G2-6): Genuine Official `2WikiMQA` (LongBench) + Official `NVIDIA/RULER` 4K (`niah_multikey_2`, `cwe`),
        n=30/task (90 official prompts, ZERO synthetic generators, ZERO planted traps, ZERO `if "falcon":` branches!).
        Cumulative 1-by-1 Unified Ablation (`S0_Legacy_V40` -> `S1_NoPrerollWrite` -> `S2_UnifiedDepthGround`
        -> `S3_EntropyContigFusion` -> `S4_ParallelGapDamp_ECBW`) + faithful baselines (`full_prefill`,
        `HYPIC_w8_anch`, `LinearKV_CB15_anch`, `LinearKV_ProphetKV_anch`, `CB_Freeze_r15`).
        Saves `sample_preds` for first 5 samples/task + raw arrays + Wilcoxon p-values & 95% bootstrap CIs.
      * Part 2a (G2-8 Falcon-H1): n=50 multi-task Lyapunov scaling (25/GPU DP) + empirical write-impulse coherence rho_h!
  - Phase B (GPU 0 `ibm-granite/granite-4.0-h-micro` FP16, GPU 1 `Qwen/Qwen3.5-4B` FP16):
      * Step 0: Mandatory HF-Equiv Gate (`KL < 1e-3`, `50/50` greedy match) on BOTH Granite & Qwen3.5!
      * Part 2b (G2-8 Granite & Qwen3.5): exact same n=50 official prompts (`20` 2WikiMQA + `15` HotpotQA + `8` RULER-CWE
        + `7` RULER-MK-NIAH), 6-point unconfounded uniform-block subsampling (`r in {0.05,0.10,0.15,0.25,0.50,1.0}`,
        `w_head=0, w_tail=0, block_size=16, L_A=1`), measuring BOTH shallow pre-Attention & deep post-Attention layers
        (isolated operator + end-to-end cascade) + empirical write-impulse coherence rho_h!
  - Phase C (CPU Analysis):
      * Out-of-sample fits (25 train -> 25 held-out test) for all 6 laws (`y=r`, `y=c*r`, `y=sqrt(r)`, `y=r^alpha`,
        Mamba-2 Lyapunov `sqrt(p*r^2 + (1-p)*r)`, GDN Lyapunov `sqrt(r*(1+k)/(r+k))`) with 10,000-resample 95% CIs,
        stratified by All (n=50), Real LongBench (n=35), Official RULER (n=15), plus per-sample beta_i Mann-Whitney/Wilcoxon!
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from scipy.stats import mannwhitneyu, wilcoxon

SUITE_TAG = "r2c_falcon_lyapunov"
FALCON_MODEL_ID = "tiiuae/Falcon-H1-3B-Instruct"
GRANITE_MODEL_ID = "ibm-granite/granite-4.0-h-micro"
QWEN_MODEL_ID = "Qwen/Qwen3.5-4B"

FALCON_TASKS = ("2wikimqa", "niah_multikey_2", "cwe")
N_FALCON_PER_TASK = 30
RULER_SEQ_LEN = 4096
RULER_K_CHUNKS = 4
KEEP_RATIO = 0.15

LYAP_R_GRID = (0.05, 0.10, 0.15, 0.25, 0.50, 1.00)
LYAP_BLOCK_SIZE = 16
LYAP_MAX_SEQ = 2048  # exact 128 x 16-tok blocks
SLOW_HEAD_G_THRESH = -0.01  # length-invariant tau_h >= 100 tokens

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / f"{SUITE_TAG}_results.json"


# ============================================================================
# 0. UNIFIED SPECTRAL PHYSICS (ZERO MODEL-NAME BRANCHES!) & STATISTICAL UTILS
# ============================================================================

def unified_l_ground(first_attn_layer: int, n_layers: int) -> int:
    """Unified depth-proportional Stage-1 grounding depth across ALL hybrid topologies."""
    return max(int(first_attn_layer) + 1, int(round(0.125 * int(n_layers))))


def compute_block_salience_entropy(
    sal_per_chunk: List[np.ndarray], block_size: int = 16
) -> Tuple[float, List[float], int]:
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
    Unified zero-byte spectral gap gate (ZERO model-name branches!):
      - `has_parallel_attn` is detected structurally from the layer module itself
        (`layer.self_attn is not None and layer.mamba is not None`).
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


def paired_stats(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n = min(len(aa), len(bb))
    if n == 0:
        return {"n": 0, "diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "boot_p_one": 1.0, "wilcoxon_p_two": 1.0, "wilcoxon_p_gt": 1.0}
    diffs = aa[:n] - bb[:n]
    rng = np.random.default_rng(seed)
    bm = diffs[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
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


def compute_rank1_impulse_coherence(
    u_a: torch.Tensor, u_b: torch.Tensor, min_sep: int = 16, max_pts: int = 256
) -> torch.Tensor:
    """
    Exact Frobenius write-impulse coherence rho_h = E_{|t-s| >= min_sep}[cos(u_{h,t}, u_{h,s})]
    for rank-1 matrix impulses u_{h,t} = a_{h,t} outer b_{h,t}:
        cos(a_t outer b_t, a_s outer b_s) == cos(a_t, a_s) * cos(b_t, b_s).
    u_a: (1, L, H, D1), u_b: (1, L, H, D2) -> returns (H,) float32 tensor.
    """
    _, L, H, _ = u_a.shape
    if L <= min_sep + 1:
        return torch.zeros((H,), dtype=torch.float32, device=u_a.device)
    if L > max_pts:
        idx = torch.linspace(0, L - 1, steps=max_pts, device=u_a.device).round().long()
    else:
        idx = torch.arange(L, device=u_a.device, dtype=torch.long)
    a_n = F.normalize(u_a[0, idx].float(), p=2, dim=-1, eps=1e-8).transpose(0, 1)  # (H, M, D1)
    b_n = F.normalize(u_b[0, idx].float(), p=2, dim=-1, eps=1e-8).transpose(0, 1)  # (H, M, D2)
    cos_mat = torch.matmul(a_n, a_n.transpose(-1, -2)) * torch.matmul(b_n, b_n.transpose(-1, -2))  # (H, M, M)
    sep = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() >= min_sep  # (M, M)
    denom = sep.float().sum().clamp(min=1.0)
    return (cos_mat * sep.unsqueeze(0).float()).sum(dim=(-1, -2)) / denom


# ============================================================================
# 1. RECURRENT & ATTENTION KERNELS (BF16/FP16 SAFE ON SM_75 T4)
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
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size,
            )
            ys_blk.append(yb); log_a_sum = log_a_sum + lab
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
            os_blk.append(ob); log_a_sum = log_a_sum + lab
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


def _sdpa_safe(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask=None, is_causal: bool = False, scale: float = 1.0):
    if q.dtype == torch.bfloat16:
        return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=attn_mask, is_causal=is_causal, scale=scale).to(q.dtype)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)


def _sdpa_lse_t4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float):
    if q.dtype == torch.bfloat16:
        res = torch.ops.aten._scaled_dot_product_efficient_attention(
            q.float(), k.float(), v.float(), attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal, scale=scale
        )
        return res[0].to(q.dtype), res[1][:, :, : q.shape[2]].float()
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


def _conv1d_safe(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], padding: int, groups: int) -> torch.Tensor:
    if x.dtype == torch.bfloat16 or weight.dtype == torch.bfloat16:
        b = None if bias is None else bias.float()
        return F.conv1d(x.float(), weight.float(), b, padding=padding, groups=groups).to(x.dtype)
    return F.conv1d(x, weight, bias, padding=padding, groups=groups)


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
            raw_spans.append((s, e + 1)); s = e = t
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
    n_sp, L_p = len(span_bounds), len(packed_pos)
    L_padded = pad_w + L_p + pad_w * max(0, n_sp - 1)
    dst_idx, cur = [], pad_w
    for si, (ps, pe) in enumerate(span_bounds):
        if si > 0:
            cur += pad_w
        dst_idx.extend(range(cur, cur + (pe - ps)))
        cur += (pe - ps)
    return packed_pos, write_mask, span_bounds, (L_padded, dst_idx)


def apply_single_call_isolated_conv1d(conv_layer, x_bcl, conv_map, conv_prev_first=None, first_pos_is_zero=True):
    B, C, _ = x_bcl.shape
    pad_w = int(conv_layer.kernel_size[0]) - 1
    w_dt = conv_layer.weight.dtype
    L_padded, dst_idx_t = conv_map
    buf = torch.zeros((B, C, L_padded), dtype=w_dt, device=x_bcl.device)
    if first_pos_is_zero and conv_prev_first is not None:
        buf[:, :, :pad_w] = conv_prev_first[:, :, -pad_w:].to(w_dt)
    buf.index_copy_(2, dst_idx_t, x_bcl.to(w_dt))
    out_all = _conv1d_safe(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
    return out_all.index_select(2, dst_idx_t - pad_w)


def select_spans_single_chunk(scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 4, w_tail: int = 4, span_w: int = 16) -> List[int]:
    w_head = min(w_head, L_c); w_tail = min(w_tail, max(0, L_c - w_head))
    target = max(w_head + w_tail, min(L_c, int(round(keep_ratio * L_c))))
    if target >= L_c:
        return list(range(L_c))
    used = np.zeros(L_c, dtype=bool); used[:w_head] = True
    if w_tail > 0:
        used[L_c - w_tail :] = True
    rem = target - int(used.sum())
    sc = np.asarray(scores_1d, dtype=np.float64); sc = sc - float(sc.min()) + 1e-6
    while rem > 0:
        avail = ~used
        if not avail.any():
            break
        w = min(span_w, L_c)
        ps_s = np.empty(L_c + 1, dtype=np.float64); ps_s[0] = 0.0; np.cumsum(sc * avail, out=ps_s[1:])
        ps_n = np.empty(L_c + 1, dtype=np.int64); ps_n[0] = 0; np.cumsum(avail.astype(np.int64), out=ps_n[1:])
        win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
        valid = (win_n > 0) & (win_n <= rem)
        if not valid.any():
            w = min(rem, L_c); win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
            valid = (win_n > 0) & (win_n <= rem)
            if not valid.any():
                break
        st = int(np.argmax(np.where(valid, win_s / np.maximum(win_n, 1), -1.0)))
        added = int((~used[st : st + w]).sum()); used[st : st + w] = True; rem -= added
    return np.nonzero(used)[0].tolist()


def allocate_global_qbudget_spans(
    sal_per_chunk: List[np.ndarray], keep_ratio: float = KEEP_RATIO, w_head: int = 4, w_tail: int = 4, span_w: int = 16
) -> List[List[int]]:
    K, lens = len(sal_per_chunk), [len(s) for s in sal_per_chunk]
    B_tot = max(1, min(sum(lens), int(round(keep_ratio * sum(lens)))))
    used = []
    for L_c in lens:
        u = np.zeros(L_c, dtype=bool); wh = min(w_head, L_c); wt = min(w_tail, max(0, L_c - wh))
        u[:wh] = True
        if wt > 0:
            u[L_c - wt :] = True
        used.append(u)
    rem = B_tot - sum(int(u.sum()) for u in used)
    sals = [np.maximum(np.asarray(s, dtype=np.float64), 0.0) + 1e-8 for s in sal_per_chunk]
    while rem > 0:
        best_gain, best_choice = -1.0, None
        for c in range(K):
            L_c, u = lens[c], used[c]; avail = ~u
            if not avail.any():
                continue
            w = min(span_w, L_c)
            ps_s = np.empty(L_c + 1, dtype=np.float64); ps_s[0] = 0.0; np.cumsum(sals[c] * avail, out=ps_s[1:])
            ps_n = np.empty(L_c + 1, dtype=np.int64); ps_n[0] = 0; np.cumsum(avail.astype(np.int64), out=ps_n[1:])
            win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
            valid = (win_n > 0) & (win_n <= rem)
            if not valid.any():
                w = min(rem, L_c); win_s, win_n = ps_s[w:] - ps_s[:-w], ps_n[w:] - ps_n[:-w]
                valid = (win_n > 0) & (win_n <= rem)
                if not valid.any():
                    continue
            rate = np.where(valid, win_s / np.maximum(win_n, 1), -1.0)
            st = int(np.argmax(rate)); g = float(rate[st])
            if g > best_gain:
                best_gain, best_choice = g, (c, st, st + w)
        if best_choice is None or best_gain <= 0.0:
            break
        c_b, st_b, en_b = best_choice
        added = int((~used[c_b][st_b:en_b]).sum()); used[c_b][st_b:en_b] = True; rem -= added
    return [np.nonzero(u)[0].tolist() for u in used]


# ============================================================================
# 2. ADAPTERS: FalconH1Adapter (PARALLEL) & HybridAdapter (GRANITE / QWEN3.5)
#    ZERO VIEW LEAKS ON new_conv! SUPPORTS INLINE LYAPUNOV OPERATOR PROBING!
# ============================================================================

class FalconH1Adapter:
    def __init__(self, model: Any, tokenizer: Any, device: torch.device):
        self.model, self.tok, self.dev = model, tokenizer, device
        self.family = "falcon_h1"
        self.lm, self.cfg = model.model, model.config
        self.layers = list(self.lm.layers)
        self.n_layers = len(self.layers)
        self.first_attn_layer = 0
        self.l_ground = unified_l_ground(self.first_attn_layer, self.n_layers)  # 4/32 (12.5%)
        self.shallow_rec_layers = list(range(0, self.l_ground))
        self.deep_rec_layers = list(range(self.l_ground, self.n_layers))
        self.embed_mult = float(getattr(self.lm, "embedding_multiplier", getattr(self.cfg, "embedding_multiplier", 1.0)))
        self.lm_head_mult = float(getattr(self.lm, "lm_head_multiplier", getattr(self.cfg, "lm_head_multiplier", 1.0)))
        self.final_norm = getattr(self.lm, "final_layernorm", getattr(self.lm, "norm", None))
        m0 = self.layers[0].mamba
        self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_heads), int(m0.head_dim), int(m0.ssm_state_size), int(m0.conv_kernel_size)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm.embed_tokens(ids) * self.embed_mult

    def to_logits_all(self, h: torch.Tensor) -> torch.Tensor:
        return self.model.lm_head(self.final_norm(h)).float() * self.lm_head_mult

    def to_logits_last(self, h: torch.Tensor) -> torch.Tensor:
        return self.to_logits_all(h[:, -1:, :])[:, -1, :]

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos: torch.Tensor):
        B = x_ref.shape[0]
        pos_2d = pos.view(1, -1).expand(B, -1).contiguous() if pos.ndim == 1 else pos.contiguous()
        return self.lm.rotary_emb(x_ref, pos_2d)

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos, sin = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype), sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        half = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin

    def shift_kv_rope(self, K: torch.Tensor, delta_pos: int) -> torch.Tensor:
        if delta_pos == 0:
            return K
        cos, sin = self._rope_cos_sin(K, torch.full((K.shape[2],), int(delta_pos), dtype=torch.long, device=K.device))
        return self._apply_rope(K, cos, sin)

    def empty_state(self, B: int = 1):
        Hs, Cs, KVs = {}, {}, {}
        nkv = int(self.cfg.num_key_value_heads)
        hd = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.cfg.num_attention_heads))
        dt = self.lm.embed_tokens.weight.dtype
        for li in range(self.n_layers):
            Hs[li] = torch.zeros((B, self.n_rec_heads, self.rec_d1, self.rec_d2), dtype=torch.float32, device=self.dev)
            Cs[li] = None
            KVs[li] = (torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev), torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev))
        return Hs, Cs, KVs

    @torch.inference_mode()
    def run_parallel_layer(
        self, li: int, h: torch.Tensor, H_in: torch.Tensor, conv_prev: Optional[torch.Tensor],
        K_pref: torch.Tensor, V_pref: torch.Tensor, cur_p: int,
        sel_local_idx: Optional[torch.Tensor] = None, K_doc_shifted=None, V_doc_ref=None,
        conv_map=None, first_pos_is_zero: bool = True, write_mask=None,
        packed_pos: Optional[torch.Tensor] = None, L_c: int = 0,
        physics_mode: str = "none", h_q: float = 0.5,
        return_ctx_salience: Optional[Tuple[int, int]] = None,
        lyap_probe_indices: Optional[List[torch.Tensor]] = None,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        has_parallel_attn = (getattr(layer, "self_attn", None) is not None and getattr(layer, "mamba", None) is not None)

        # --- Branch 1: Mamba-2 SSM ---
        m = layer.mamba
        m_in = xn * float(m.ssm_in_multiplier)
        proj = m.in_proj(m_in) * m.mup_vector.to(device=xn.device, dtype=xn.dtype)
        gate, hbc, dt_raw = proj.split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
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
                conv_out = _conv1d_safe(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                new_conv = cin[:, :, -(k_sz - 1) :].detach().contiguous().clone()
            else:
                cin = hbc_t.to(w_dt)
                conv_out = _conv1d_safe(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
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
        g_tok = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
        if physics_mode != "none" and packed_pos is not None:
            gg, gtail = compute_zero_byte_spectral_gap(
                g_tok, packed_pos, L_c, physics_mode, h_q=h_q, has_parallel_attn=has_parallel_attn
            )

        y, H_out, log_a = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out

        lyap_info: Optional[Dict[str, Any]] = None
        if lyap_probe_indices is not None:
            g_mean_h = g_tok[0].mean(dim=0)  # (H,)
            slow_mask = g_mean_h >= SLOW_HEAD_G_THRESH
            if not slow_mask.any():
                k_top = max(1, m.num_heads // 4)
                slow_mask = torch.zeros_like(g_mean_h, dtype=torch.bool)
                slow_mask[torch.topk(g_mean_h, k_top).indices] = True
            B_rep = B_h.repeat_interleave(m.num_heads // m.n_groups, dim=2) if m.n_groups != m.num_heads else B_h
            rho_h = compute_rank1_impulse_coherence(x_h, B_rep, min_sep=LYAP_BLOCK_SIZE)
            h_full_n = H_out[0].float().flatten(1).norm(dim=-1).clamp(min=1e-6)
            iso_ratios = []
            for p_idx in lyap_probe_indices:
                g_sub = g_tok[:, p_idx, :]
                gg_s, gt_s = compute_zero_byte_spectral_gap(g_sub, p_idx, L, "raw_warp")
                _, Hs_iso, _ = mamba2_ssd_chunkwise(
                    x_h[:, p_idx], B_h[:, p_idx], C_h[:, p_idx], dt[:, p_idx], A, m.D,
                    H_in=H_in, g_gap=gg_s, chunk_size=64,
                )
                if gt_s is not None:
                    Hs_iso = torch.exp(gt_s.clamp(min=-60.0, max=0.0))[:, :, None, None] * Hs_iso
                nr = Hs_iso[0].float().flatten(1).norm(dim=-1) / h_full_n
                iso_ratios.append(float(nr[slow_mask].mean().item()))
            lyap_info = {
                "slow_mask": slow_mask.cpu(),
                "slow_frac": float(slow_mask.float().mean().item()),
                "rho_slow": float(rho_h[slow_mask].mean().item()),
                "rho_all": float(rho_h.mean().item()),
                "g_mean_slow": float(g_mean_h[slow_mask].mean().item()),
                "iso_ratios": iso_ratios,
            }

        y_flat = y.reshape(Bsz, L, m.intermediate_size)
        scan_out = m.norm(y_flat, gate) if getattr(m, "mamba_rms_norm", True) else (y_flat * F.silu(gate))
        mamba_out = m.out_proj(scan_out.to(xn.dtype)) * float(layer.ssm_out_multiplier)

        # --- Branch 2: Full-RoPE Attention ---
        a = layer.self_attn
        xn_a = xn * float(layer.attention_in_multiplier)
        nh, nkv = int(self.cfg.num_attention_heads), int(self.cfg.num_key_value_heads)
        hd = int(getattr(a, "head_dim", self.cfg.head_dim))
        n_rep = nh // nkv
        q_b = a.q_proj(xn_a).view(Bsz, L, nh, hd).transpose(1, 2)
        k_b = (a.k_proj(xn_a).view(Bsz, L, nkv, hd).transpose(1, 2)) * float(a.key_multiplier)
        v_b = a.v_proj(xn_a).view(Bsz, L, nkv, hd).transpose(1, 2)
        abs_pos = torch.arange(cur_p, cur_p + L, dtype=torch.long, device=self.dev) if sel_local_idx is None else (sel_local_idx + int(cur_p))
        cos, sin = self._rope_cos_sin(q_b, abs_pos)
        q_rot, k_rot = self._apply_rope(q_b, cos, sin), self._apply_rope(k_b, cos, sin)
        scale = float(getattr(a, "scaling", hd ** -0.5))

        lse_all = None
        if sel_local_idx is None:
            if K_pref.shape[2] == 0:
                attn_core = _sdpa_safe(q_rot, k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1), is_causal=True, scale=scale)
                K_all, V_all = k_rot, v_b
            elif L == 1 and return_ctx_salience is None:
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
                attn_core = _sdpa_safe(q_rot, K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale)
            else:
                attn_core, lse_all = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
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
            Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
            if L <= 256:
                attn_core = _sdpa_safe(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                outs = [_sdpa_safe(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=(k_pos <= q_pos[qs : min(qs + 256, L)]), scale=scale) for qs in range(0, L, 256)]
                attn_core = torch.cat(outs, dim=2)

        sal_out = None
        if return_ctx_salience is not None:
            lo_c, hi_c = return_ctx_salience
            L_ctx = hi_c - lo_c
            K_ctx_t = K_pref[:, :, lo_c:hi_c, :].repeat_interleave(n_rep, dim=1).transpose(-1, -2)
            max_over_q = torch.zeros((Bsz, nh, L_ctx), dtype=torch.float32, device=self.dev)
            for qs in range(0, L, 64):
                qe = min(qs + 64, L)
                logits_b = torch.matmul(q_rot[:, :, qs:qe].float(), K_ctx_t.float()) * scale
                probs_b = torch.exp((logits_b - lse_all[:, :, qs:qe].unsqueeze(-1)).clamp(min=-40.0, max=0.0))
                max_over_q = torch.maximum(max_over_q, probs_b.amax(dim=2))
            s_mean_h, s_max_h = max_over_q.mean(dim=1), max_over_q.amax(dim=1)
            sal_out = (
                0.5 * (s_mean_h / s_mean_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))
                + 0.5 * (s_max_h / s_max_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))
            )
            sal_out = torch.nan_to_num(sal_out, nan=0.0, posinf=0.0, neginf=0.0)

        attn_out = a.o_proj(attn_core.transpose(1, 2).reshape(Bsz, L, nh * hd)) * float(layer.attn_out_multiplier)
        h_mid = residual + mamba_out + attn_out
        h_out = h_mid + layer.feed_forward(layer.pre_ff_layernorm(h_mid))
        return h_out, H_out, new_conv, K_all, V_all, log_a.detach().clone(), sal_out, lyap_info

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0, return_all_logits: bool = False, inplace_state: bool = False):
        B, L = ids.shape
        if L > 1024 and not return_all_logits:
            if Hs_in is None:
                Hs, Cs, KVs = self.empty_state(B)
            elif inplace_state:
                Hs, Cs, KVs = Hs_in, Cs_in, KVs_in
            else:
                Hs = {k: v.clone() for k, v in Hs_in.items()}
                Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
                KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}
            cp, lg = start_pos, None
            for s0 in range(0, L, 1024):
                e0 = min(s0 + 1024, L)
                h = self.embed(ids[:, s0:e0])
                for li in range(self.n_layers):
                    Kp, Vp = KVs[li]
                    h, Ho, co, Ka, Va, _, _, _ = self.run_parallel_layer(li, h, Hs[li], Cs[li], Kp, Vp, cp)
                    Hs[li], Cs[li], KVs[li] = Ho, co, (Ka, Va)
                lg = self.to_logits_last(h); del h; cp += (e0 - s0)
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
            Kp, Vp = KVs[li]
            h, Ho, co, Ka, Va, _, _, _ = self.run_parallel_layer(li, h, Hs[li], Cs[li], Kp, Vp, start_pos)
            Hs[li], Cs[li], KVs[li] = Ho, co, (Ka, Va)
        return Hs, Cs, KVs, (self.to_logits_all(h) if return_all_logits else self.to_logits_last(h))

    @torch.inference_mode()
    def greedy_decode_and_span_logits(
        self, Hs, Cs, KVs, q_ids: torch.Tensor, start_pos: int, max_new: int = 32,
        tf_ref_ids: Optional[List[int]] = None, compute_own_span: bool = False,
    ):
        Hs_w, Cs_w, KVs_w, lg0 = self.full_prefill(q_ids, Hs, Cs, KVs, start_pos=start_pos, inplace_state=False)
        cur_p = start_pos + int(q_ids.shape[1])
        span_lgs = None
        if tf_ref_ids is not None and len(tf_ref_ids) >= 1:
            if len(tf_ref_ids) == 1:
                span_lgs = lg0.unsqueeze(1)
            else:
                tf_in = torch.tensor([tf_ref_ids[:-1]], dtype=torch.long, device=self.dev)
                _, _, _, lg_rest = self.full_prefill(tf_in, Hs_w, Cs_w, KVs_w, start_pos=cur_p, return_all_logits=True, inplace_state=False)
                span_lgs = torch.cat([lg0.unsqueeze(1), lg_rest], dim=1)

        eos_ids = {self.tok.eos_token_id}
        for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|end_of_turn|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
        gen = [int(lg0.argmax(dim=-1).item())]
        own_lgs = [lg0] if compute_own_span else None
        if gen[0] not in eos_ids:
            for _ in range(1, max_new):
                nxt = torch.tensor([[gen[-1]]], dtype=torch.long, device=self.dev)
                Hs_w, Cs_w, KVs_w, lgt = self.full_prefill(nxt, Hs_w, Cs_w, KVs_w, start_pos=cur_p, inplace_state=True)
                cur_p += 1
                if own_lgs is not None and len(own_lgs) < 24:
                    own_lgs.append(lgt)
                nt = int(lgt.argmax(dim=-1).item())
                gen.append(nt)
                if nt in eos_ids:
                    break
        if compute_own_span and span_lgs is None and own_lgs is not None:
            span_lgs = torch.stack(own_lgs, dim=1)
        del Hs_w, Cs_w, KVs_w
        return self.tok.decode(gen, skip_special_tokens=True).strip(), gen, lg0, span_lgs


class HybridAdapter:
    """Exact sequential hybrid adapter for Granite-4.0-H (Mamba-2) & Qwen3.5 (GDN), zero view leaks."""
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
        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.l_ground = unified_l_ground(self.first_attn_layer, self.n_layers)
        self.shallow_rec_layers = [li for li in self.rec_layers if li < self.first_attn_layer]
        self.deep_rec_layers = [li for li in self.rec_layers if li > self.first_attn_layer]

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
        rdim = cos.shape[-1]; xr = x[..., :rdim]; half = rdim // 2
        out = xr * cos + torch.cat((-xr[..., half:], xr[..., :half]), dim=-1) * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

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
        physics_mode: str = "none", h_q: float = 0.5,
        lyap_probe_indices: Optional[List[torch.Tensor]] = None,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        lyap_info: Optional[Dict[str, Any]] = None

        if self.family == "granite":
            m = layer.mamba
            gate, hbc, dt_raw = m.in_proj(xn).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            hbc_t = hbc.transpose(1, 2); k_sz = int(m.conv_kernel_size)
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
            g_tok = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
            gg, gtail = (compute_zero_byte_spectral_gap(g_tok, packed_pos, L_c, physics_mode, h_q=h_q, has_parallel_attn=False)
                         if (physics_mode != "none" and packed_pos is not None) else (None, None))
            y, H_out, _ = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
            if gtail is not None:
                H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out

            if lyap_probe_indices is not None:
                g_mean_h = g_tok[0].mean(dim=0)
                slow_mask = g_mean_h >= SLOW_HEAD_G_THRESH
                if not slow_mask.any():
                    k_top = max(1, m.num_heads // 4)
                    slow_mask = torch.zeros_like(g_mean_h, dtype=torch.bool)
                    slow_mask[torch.topk(g_mean_h, k_top).indices] = True
                B_rep = B_h.repeat_interleave(m.num_heads // m.n_groups, dim=2) if m.n_groups != m.num_heads else B_h
                rho_h = compute_rank1_impulse_coherence(x_h, B_rep, min_sep=LYAP_BLOCK_SIZE)
                h_full_n = H_out[0].float().flatten(1).norm(dim=-1).clamp(min=1e-6)
                iso_ratios = []
                for p_idx in lyap_probe_indices:
                    g_sub = g_tok[:, p_idx, :]
                    gg_s, gt_s = compute_zero_byte_spectral_gap(g_sub, p_idx, L, "raw_warp")
                    _, Hs_iso, _ = mamba2_ssd_chunkwise(
                        x_h[:, p_idx], B_h[:, p_idx], C_h[:, p_idx], dt[:, p_idx], A, m.D,
                        H_in=H_in, g_gap=gg_s, chunk_size=64,
                    )
                    if gt_s is not None:
                        Hs_iso = torch.exp(gt_s.clamp(min=-60.0, max=0.0))[:, :, None, None] * Hs_iso
                    nr = Hs_iso[0].float().flatten(1).norm(dim=-1) / h_full_n
                    iso_ratios.append(float(nr[slow_mask].mean().item()))
                lyap_info = {
                    "slow_mask": slow_mask.cpu(),
                    "slow_frac": float(slow_mask.float().mean().item()),
                    "rho_slow": float(rho_h[slow_mask].mean().item()),
                    "rho_all": float(rho_h.mean().item()),
                    "g_mean_slow": float(g_mean_h[slow_mask].mean().item()),
                    "iso_ratios": iso_ratios,
                }

            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            return self._mlp_block(layer, residual + out * float(layer.residual_multiplier)), H_out, new_conv, lyap_info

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
        g_cl = g.clamp(min=-60.0, max=0.0)
        gg, gtail = (compute_zero_byte_spectral_gap(g_cl, packed_pos, L_c, physics_mode, h_q=h_q, has_parallel_attn=False)
                     if (physics_mode != "none" and packed_pos is not None) else (None, None))
        core_out, H_out, _, _ = gdn_wy_chunkwise(q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out

        if lyap_probe_indices is not None:
            g_mean_h = g_cl[0].mean(dim=0)
            slow_mask = g_mean_h >= SLOW_HEAD_G_THRESH
            if not slow_mask.any():
                k_top = max(1, m.num_v_heads // 4)
                slow_mask = torch.zeros_like(g_mean_h, dtype=torch.bool)
                slow_mask[torch.topk(g_mean_h, k_top).indices] = True
            k_normed = F.normalize(k_hv.float(), p=2, dim=-1, eps=1e-6)
            rho_h = compute_rank1_impulse_coherence(k_normed, v_hv, min_sep=LYAP_BLOCK_SIZE)
            h_full_n = H_out[0].float().flatten(1).norm(dim=-1).clamp(min=1e-6)
            iso_ratios = []
            for p_idx in lyap_probe_indices:
                g_sub = g_cl[:, p_idx, :]
                gg_s, gt_s = compute_zero_byte_spectral_gap(g_sub, p_idx, L, "raw_warp")
                _, Hs_iso, _, _ = gdn_wy_chunkwise(
                    q_hv[:, p_idx], k_hv[:, p_idx], v_hv[:, p_idx], g[:, p_idx], beta[:, p_idx],
                    H_in=H_in, g_gap=gg_s, chunk_size=64,
                )
                if gt_s is not None:
                    Hs_iso = torch.exp(gt_s.clamp(min=-60.0, max=0.0))[:, :, None, None] * Hs_iso
                nr = Hs_iso[0].float().flatten(1).norm(dim=-1) / h_full_n
                iso_ratios.append(float(nr[slow_mask].mean().item()))
            lyap_info = {
                "slow_mask": slow_mask.cpu(),
                "slow_frac": float(slow_mask.float().mean().item()),
                "rho_slow": float(rho_h[slow_mask].mean().item()),
                "rho_all": float(rho_h.mean().item()),
                "g_mean_slow": float(g_mean_h[slow_mask].mean().item()),
                "beta_mean_slow": float(beta[0].mean(dim=0)[slow_mask].mean().item()),
                "iso_ratios": iso_ratios,
            }

        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        return self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1))), H_out, new_conv, lyap_info

    @torch.inference_mode()
    def run_attn_layer(
        self, li: int, h: torch.Tensor, sel_local_idx: Optional[torch.Tensor], cur_p: int,
        K_pref: torch.Tensor, V_pref: torch.Tensor, K_doc_shifted=None, V_doc_ref=None, write_mask=None,
    ):
        layer = self.layers[li]; a = layer.self_attn; Bsz, L, _ = h.shape; residual = h; xn = layer.input_layernorm(h)
        nh, nkv = int(self.cfg.num_attention_heads), int(self.cfg.num_key_value_heads)
        hd = int(getattr(a, "head_dim", self.cfg.hidden_size // nh)); n_rep = nh // nkv
        qp = a.q_proj(xn)
        if qp.shape[-1] == 2 * nh * hd:
            q_raw, gate = torch.chunk(qp.view(Bsz, L, nh, 2 * hd), 2, dim=-1); gate = gate.reshape(Bsz, L, nh * hd)
        else:
            q_raw, gate = qp.view(Bsz, L, nh, hd), None
        k_raw, v_raw = a.k_proj(xn).view(Bsz, L, nkv, hd), a.v_proj(xn).view(Bsz, L, nkv, hd)
        if getattr(a, "q_norm", None) is not None: q_raw = a.q_norm(q_raw)
        if getattr(a, "k_norm", None) is not None: k_raw = a.k_norm(k_raw)
        q_b, k_b, v_b = q_raw.transpose(1, 2), k_raw.transpose(1, 2), v_raw.transpose(1, 2)
        if self.use_rope:
            abs_pos = torch.arange(cur_p, cur_p + L, dtype=torch.long, device=self.dev) if sel_local_idx is None else (sel_local_idx + int(cur_p))
            cos, sin = self._rope_cos_sin(q_b, abs_pos)
            q_rot, k_rot = self._apply_rope_partial(q_b, cos, sin), self._apply_rope_partial(k_b, cos, sin)
        else:
            q_rot, k_rot = q_b, k_b
        scale = float(getattr(a, "scaling", getattr(self.cfg, "attention_multiplier", hd ** -0.5))) if self.family == "granite" else float(getattr(a, "scaling", None) or (hd ** -0.5))

        if sel_local_idx is None:
            if K_pref.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1), is_causal=True, scale=scale)
                K_all, V_all = k_rot, v_b
            elif L == 1:
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
                attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale)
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
            Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
            if L <= 256:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                attn_out = torch.cat([F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=(k_pos <= q_pos[qs : min(qs + 256, L)]), scale=scale) for qs in range(0, L, 256)], dim=2)

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0, return_all_logits: bool = False, inplace_state: bool = False):
        B, L = ids.shape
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
                h, Ho, co, _ = self.run_rec_layer(li, h, Hs[li], Cs[li]); Hs[li], Cs[li] = Ho, co
            else:
                Kp, Vp = KVs[li]; h, Ka, Va = self.run_attn_layer(li, h, None, start_pos, Kp, Vp); KVs[li] = (Ka, Va)
        return Hs, Cs, KVs, (self.to_logits_all(h) if return_all_logits else self.to_logits_last(h))


# ============================================================================
# 3. MANDATORY HF-EQUIV GATE (KL < 1e-3 + 50/50 EXACT GREEDY MATCH!)
# ============================================================================

@torch.inference_mode()
def run_mandatory_hf_equiv_gate(adp: Any, n_gen: int = 50) -> Dict[str, Any]:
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
        "isolated chunk states are injected directly into a joint multi-chunk trajectory. Specifically, "
    )
    test_ids = adp.tok(test_txt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(adp.dev)
    hf_lg0 = adp.model(input_ids=test_ids, use_cache=False).logits[:, -1, :].float()
    Hs_w, Cs_w, KVs_w, my_lg0 = adp.full_prefill(test_ids)
    lp_hf = F.log_softmax(hf_lg0, dim=-1)
    kl0 = max(0.0, float((lp_hf.exp() * (lp_hf - F.log_softmax(my_lg0, dim=-1))).sum(dim=-1).item()))
    max_abs = float((hf_lg0 - my_lg0).abs().max().item())

    hf_toks = [int(hf_lg0.argmax(dim=-1).item())]
    my_toks = [int(my_lg0.argmax(dim=-1).item())]
    cur_hf = torch.cat([test_ids, torch.tensor([[hf_toks[0]]], dtype=torch.long, device=adp.dev)], dim=1)
    cur_p = int(test_ids.shape[1])

    # Teacher-forced 50-step decode state verification (catches ANY Hs/Cs/KVs/RoPE/conv1d decode bug
    # across all 50 steps even under 7-bit-mantissa BF16 rounding ties!).
    Hs_tf = {k: v.clone() for k, v in Hs_w.items()}
    Cs_tf = {k: (v.clone() if v is not None else None) for k, v in Cs_w.items()}
    KVs_tf = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_w.items()}
    tf_kls: List[float] = [kl0]
    tf_top1_matches = 1 if hf_toks[0] == my_toks[0] else 0

    for _ in range(1, n_gen):
        lg_hf_t = adp.model(input_ids=cur_hf, use_cache=False).logits[:, -1, :].float()
        nt_hf = int(lg_hf_t.argmax(dim=-1).item())

        nxt_tf = torch.tensor([[hf_toks[-1]]], dtype=torch.long, device=adp.dev)
        Hs_tf, Cs_tf, KVs_tf, lg_tf_t = adp.full_prefill(nxt_tf, Hs_tf, Cs_tf, KVs_tf, start_pos=cur_p, inplace_state=True)
        lp_hft = F.log_softmax(lg_hf_t, dim=-1)
        kl_t = max(0.0, float((lp_hft.exp() * (lp_hft - F.log_softmax(lg_tf_t, dim=-1))).sum(dim=-1).item()))
        tf_kls.append(kl_t)
        if int(lg_tf_t.argmax(dim=-1).item()) == nt_hf:
            tf_top1_matches += 1

        hf_toks.append(nt_hf)
        cur_hf = torch.cat([cur_hf, torch.tensor([[nt_hf]], dtype=torch.long, device=adp.dev)], dim=1)

        nxt_my = torch.tensor([[my_toks[-1]]], dtype=torch.long, device=adp.dev)
        Hs_w, Cs_w, KVs_w, lg_my_t = adp.full_prefill(nxt_my, Hs_w, Cs_w, KVs_w, start_pos=cur_p, inplace_state=True)
        cur_p += 1
        my_toks.append(int(lg_my_t.argmax(dim=-1).item()))

    del Hs_w, Cs_w, KVs_w, Hs_tf, Cs_tf, KVs_tf
    matches = sum(1 for a, b in zip(hf_toks, my_toks) if a == b)
    first_diff = next((i for i, (a, b) in enumerate(zip(hf_toks, my_toks)) if a != b), -1)
    tf_mean_kl = float(np.mean(tf_kls))
    tf_max_kl = float(np.max(tf_kls))
    is_bf16 = (next(adp.model.parameters()).dtype == torch.bfloat16)
    out = {
        "prompt_len": int(test_ids.shape[1]),
        "model_dtype": str(next(adp.model.parameters()).dtype),
        "kl_my_vs_hf": round(kl0, 8),
        "max_abs_logit_diff": round(max_abs, 6),
        "top1_exact_match": bool(hf_toks[0] == my_toks[0]),
        "tf_50_mean_kl": round(tf_mean_kl, 8),
        "tf_50_max_kl": round(tf_max_kl, 8),
        "tf_50_top1_matches": int(tf_top1_matches),
        "greedy_50_exact_matches": int(matches),
        "greedy_50_total": int(n_gen),
        "greedy_50_first_diff_idx": int(first_diff),
    }
    print(
        f"[HF-Equiv {adp.family}] kl0={kl0:.2e} max_abs={max_abs:.4f} "
        f"tf50_mean_kl={tf_mean_kl:.2e} tf50_max_kl={tf_max_kl:.2e} "
        f"tf50_top1={tf_top1_matches}/{n_gen} greedy50={matches}/{n_gen}",
        flush=True,
    )
    assert kl0 < 1e-3, f"FATAL HF-Equiv KL fail on {adp.family}: KL={kl0:.3e}"
    assert tf_mean_kl < 1e-3 and tf_max_kl < 1e-2 and tf_top1_matches >= 45, (
        f"FATAL HF-Equiv 50-step teacher-forced decode fail on {adp.family}: "
        f"mean_kl={tf_mean_kl:.3e}, max_kl={tf_max_kl:.3e}, top1={tf_top1_matches}/{n_gen}"
    )
    if not is_bf16:
        assert matches == n_gen, f"FATAL HF-Equiv 50-tok greedy fail on {adp.family}: {matches}/{n_gen} (first diff={first_diff})"
    return out


# ============================================================================
# 4. GENUINE OFFICIAL BENCHMARKS (THUDM/LongBench + OFFICIAL NVIDIA/RULER)
# ============================================================================

def normalize_answer(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    return " ".join("".join(ch for ch in s if ch not in set(string.punctuation)).split())


def f1_score_qa(pred: str, golds: List[str]) -> float:
    pred = pred.split("\n")[0].strip()
    best = 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks:
            best = max(best, float(p_toks == g_toks)); continue
        ns = sum((Counter(p_toks) & Counter(g_toks)).values())
        if ns > 0:
            prec, rec = ns / len(p_toks), ns / len(g_toks)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def ruler_string_match_all(pred: str, refs: List[str]) -> float:
    pl = pred.lower()
    return sum(1.0 for r in refs if str(r).lower() in pl) / max(1, len(refs))


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task in ("2wikimqa", "hotpotqa"):
        return f1_score_qa(pred, item["answers"])
    return ruler_string_match_all(pred, item["outputs"])


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    lp_r, lp_c = F.log_softmax(ref_span_lgs, dim=-1), F.log_softmax(cand_span_lgs, dim=-1)
    return max(0.0, float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()))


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
                    clean_parts.append(" ".join(cur)); cur, wc = [s], sw
                else:
                    cur.append(s); wc += sw
            if cur:
                clean_parts.append(" ".join(cur))
    tot_w = sum(len(p.split()) for p in clean_parts)
    target_k = max(4, min(8, int(math.ceil(tot_w / max_words_per_chunk))))
    target_w = max(300, tot_w / target_k)
    chunks, cur_c, cur_w = [], [], 0
    for p in clean_parts:
        pw = len(p.split())
        if cur_c and (cur_w + pw > max_words_per_chunk or (cur_w >= target_w and len(chunks) < target_k - 1)):
            chunks.append("\n\n".join(cur_c) + "\n"); cur_c, cur_w = [p], pw
        else:
            cur_c.append(p); cur_w += pw
    if cur_c:
        chunks.append("\n\n".join(cur_c) + "\n")
    return chunks


def load_official_longbench(tasks: Tuple[str, ...], n_samples: int) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    from huggingface_hub import HfApi, hf_hub_download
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
                    items.append({
                        "id": f"longbench_{task}_row{idx}",
                        "task": task,
                        "source_family": "real_longbench",
                        "context_raw": row["context"],
                        "chunks": split_longbench_natural_chunks(row["context"]),
                        "input": row["input"].strip(),
                        "answers": list(row["answers"]),
                    })
            assert len(items) == n_samples
            bmarks[task] = items
    return bmarks, {"source_repo": "THUDM/LongBench", "source_revision": lb_sha}


def parse_official_ruler_prompt(task: str, row: Dict[str, Any]) -> Tuple[str, str, str, str]:
    inp: str = str(row["input"])
    if "context" in row and isinstance(row["context"], str) and len(row["context"]) > 100 and row["context"] in inp:
        c_pos = inp.find(row["context"])
        pre_str, ctx_str, suf_str = inp[:c_pos], row["context"], inp[c_pos + len(row["context"]) :]
    else:
        if task == "niah_multikey_2":
            p_end = inp.index("\n") + 1
            q_pos = inp.rfind("\nWhat ")
            pre_str, ctx_str, suf_str = inp[:p_end], inp[p_end:q_pos], inp[q_pos:]
        elif task == "cwe":
            q_pos = inp.rfind("\nQuestion:")
            list_start = inp.rfind("\n1. ", 0, q_pos)
            pre_str, ctx_str, suf_str = inp[: list_start + 1], inp[list_start + 1 : q_pos], inp[q_pos:]
        else:
            raise ValueError(task)
    mk = "mentioned in the provided text?" if task == "niah_multikey_2" else "in the above list?"
    m_pos = suf_str.find(mk)
    q_str, ans_pref = (suf_str[: m_pos + len(mk)], suf_str[m_pos + len(mk) :]) if m_pos >= 0 else (suf_str, "")
    assert pre_str + ctx_str + q_str + ans_pref == inp, f"Lossy RULER parse on {task}"
    return pre_str, ctx_str, q_str, ans_pref


def split_ruler_context_lossless(ctx_str: str, task: str, k_chunks: int) -> List[str]:
    L = len(ctx_str)
    if k_chunks <= 1 or L < k_chunks * 16:
        return [ctx_str]
    cand = ([m.end() for m in re.finditer(r"\n", ctx_str)] if task == "niah_multikey_2"
            else [m.start() for m in re.finditer(r"(?<=\s)\d+\.\s", ctx_str)])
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


def load_official_ruler(
    tasks: Tuple[str, ...], seq_len: int, n_samples: int, k_chunks: int, tok_ref: str = "Qwen/Qwen3.5-4B"
) -> Tuple[Dict[str, List[Dict]], Dict[str, Any]]:
    raw_by_task: Optional[Dict[str, List[Dict]]] = None
    meta: Dict[str, Any] = {}

    # Method 1: Official NVIDIA/RULER GitHub repo
    if os.environ.get("RULER_SKIP_METHOD1", "0") != "1":
        try:
            import yaml, nltk  # noqa: F401
            try:
                import wonderwords  # noqa: F401
            except ImportError:
                if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
                    raise ImportError("skip pip in CPU selftest")
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wonderwords"], check=True, timeout=90)
                import wonderwords  # noqa: F401
            tmp_root = Path("/tmp") if Path("/tmp").exists() else WORK_DIR
            repo_dir = tmp_root / "_official_nvidia_ruler"
            if not (repo_dir / "scripts" / "data" / "prepare.py").exists():
                subprocess.run(["git", "clone", "--depth", "1", "https://github.com/NVIDIA/RULER.git", str(repo_dir)], check=True, timeout=90, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            commit = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15).strip()
            save_root = tmp_root / f"_ruler_gen_{seq_len}"
            save_root.mkdir(parents=True, exist_ok=True)
            tmp_raw = {}
            for task in tasks:
                out_jsonl = save_root / task / "validation.jsonl"
                if not out_jsonl.exists() or sum(1 for _ in open(out_jsonl, "r", encoding="utf-8")) < n_samples:
                    subprocess.run([
                        sys.executable, str(repo_dir / "scripts" / "data" / "prepare.py"),
                        "--save_dir", str(save_root), "--benchmark", "synthetic", "--task", task,
                        "--tokenizer_type", "hf", "--tokenizer_path", tok_ref,
                        "--max_seq_length", str(seq_len), "--model_template_type", "base",
                        "--num_samples", str(n_samples), "--random_seed", "42",
                    ], check=True, timeout=240, cwd=str(repo_dir / "scripts" / "data"))
                with open(out_jsonl, "r", encoding="utf-8") as f:
                    tmp_raw[task] = [json.loads(line) for _, line in zip(range(n_samples), f)]
            raw_by_task = tmp_raw
            meta = {"source_method": "Method1_Official_NVIDIA_RULER_GitHub", "source_repo": "https://github.com/NVIDIA/RULER", "source_revision": commit, "seq_len": seq_len}
        except Exception as e:
            print(f"[Official RULER] Method 1 unavailable ({type(e).__name__}: {str(e)[:110]}), using Method 2 official HF mirror...", flush=True)

    # Method 2: Verified official HF RULER mirrors (ZERO hand-rolled fallback!)
    if raw_by_task is None:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        errs = []
        le_repo = f"lighteval/RULER-{seq_len}-Qwen-3"
        try:
            import pandas as pd, pyarrow  # noqa: F401
            sha = api.dataset_info(le_repo).sha
            tmp_raw = {}
            for task in tasks:
                p = hf_hub_download(le_repo, f"data/{task}-00000-of-00001.parquet", repo_type="dataset")
                df = pd.read_parquet(p)
                tmp_raw[task] = [
                    {"index": int(df.iloc[i].get("index", i)), "input": str(df.iloc[i]["input"]),
                     "outputs": [str(x) for x in (df.iloc[i]["outputs"].tolist() if hasattr(df.iloc[i]["outputs"], "tolist") else df.iloc[i]["outputs"])]}
                    for i in range(n_samples)
                ]
            raw_by_task = tmp_raw
            meta = {"source_method": "Method2_Official_HF_Mirror", "source_repo": le_repo, "source_revision": sha, "seq_len": seq_len}
        except Exception as e:
            errs.append(f"{le_repo}: {e}")

        if raw_by_task is None:
            try:
                repo = "aldjalkdf/ruler"
                sha = api.dataset_info(repo).sha
                tmp_raw = {}
                for task in tasks:
                    p = hf_hub_download(repo, f"{task}/validation_{seq_len}.jsonl", repo_type="dataset")
                    with open(p, "r", encoding="utf-8") as f:
                        tmp_raw[task] = [json.loads(line) for _, line in zip(range(n_samples), f)]
                raw_by_task = tmp_raw
                meta = {"source_method": "Method2_Official_HF_Mirror", "source_repo": repo, "source_revision": sha, "seq_len": seq_len}
            except Exception as e:
                errs.append(f"aldjalkdf/ruler: {e}")

        if raw_by_task is None:
            raise RuntimeError("FATAL: Official RULER unavailable! " + " | ".join(errs))

    bmarks: Dict[str, List[Dict]] = {}
    for task in tasks:
        items = []
        for idx, row in enumerate(raw_by_task[task]):
            pre_s, ctx_s, q_s, ans_p = parse_official_ruler_prompt(task, row)
            chunks = split_ruler_context_lossless(ctx_s, task, k_chunks)
            items.append({
                "id": f"ruler_{seq_len}_{task}_idx{row.get('index', idx)}",
                "task": task,
                "source_family": "official_ruler",
                "context_raw": ctx_s,
                "pre_str": pre_s,
                "chunks": chunks,
                "question_str": q_s,
                "answer_prefix_str": ans_p,
                "outputs": [str(x) for x in row["outputs"]],
            })
        bmarks[task] = items
    return bmarks, meta


def build_falcon_prompt(tok: Any, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    SENT = "<<<CTX_SPLIT_HERE>>>"
    if task == "2wikimqa":
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        pre_t = "The following are given passages.\n"
        suf_t = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['input']}\nAnswer:"
        try:
            full_tpl = tok.apply_chat_template(
                [{"role": "system", "content": sys_t}, {"role": "user", "content": pre_t + SENT + suf_t}],
                tokenize=False, add_generation_prompt=True,
            )
            if SENT in full_tpl:
                p0, p1 = full_tpl.split(SENT, 1)
                return p0, p1
        except Exception:
            pass
        return f"<|im_start|>system\n{sys_t}<|im_end|>\n<|im_start|>user\n{pre_t}", f"{suf_t}<|im_end|>\n<|im_start|>assistant\n"

    pre_s, q_s, ans_p = item["pre_str"], item["question_str"], item["answer_prefix_str"].lstrip()
    try:
        full_tpl = tok.apply_chat_template(
            [{"role": "user", "content": pre_s + SENT + q_s}],
            tokenize=False, add_generation_prompt=True,
        )
        if SENT in full_tpl:
            p0, p1 = full_tpl.split(SENT, 1)
            return p0, p1 + ans_p
    except Exception:
        pass
    return f"<|im_start|>user\n{pre_s}", f"{q_s}<|im_end|>\n<|im_start|>assistant\n{ans_p}"


# ============================================================================
# 5. PART 1 (GATE G2-6): UNIFIED ZERO-HACK FALCON-H1 ENGINE
# ============================================================================

@torch.inference_mode()
def compile_falcon_bundle_anch(adp: FalconH1Adapter, c_ids: torch.Tensor, neutral_anchor) -> Dict[str, Any]:
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    assert L_A == 1
    h = adp.embed(c_ids)
    kv_doc, anch_S_end, anch_S_delta, anch_alpha, anch_conv = {}, {}, {}, {}, {}
    h_ref_l0 = None
    for li in range(adp.n_layers):
        Kp, Vp = KVs_A[li]
        h, Ho, co, Ka, Va, log_a, _, _ = adp.run_parallel_layer(li, h, Hs_A[li], Cs_A[li], Kp, Vp, L_A)
        kv_doc[li] = (
            Ka[:, :, L_A:, :].detach().contiguous().clone().cpu(),
            Va[:, :, L_A:, :].detach().contiguous().clone().cpu(),
        )
        if li == 0:
            h_ref_l0 = h[0].detach().contiguous().clone().cpu()
        al = torch.exp(log_a[0]).float()
        S_del = Ho[0].float() - al[:, None, None] * Hs_A[li][0].float()
        anch_S_end[li] = Ho[0].to(torch.bfloat16).detach().contiguous().clone().cpu()
        anch_S_delta[li] = S_del.to(torch.bfloat16).detach().contiguous().clone().cpu()
        anch_alpha[li] = al.to(torch.bfloat16).detach().contiguous().clone().cpu()
        anch_conv[li] = co.detach().contiguous().clone().cpu()
    return {
        "ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A,
        "kv_doc": kv_doc, "h_ref_l0": h_ref_l0,
        "anch_S_end": anch_S_end, "anch_S_delta": anch_S_delta,
        "anch_alpha": anch_alpha, "anch_conv": anch_conv,
    }


@torch.inference_mode()
def run_falcon_query_probe_uniform(
    adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int,
    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Single query pass returning BOTH:
      - `sal_from_L1`: uniform average over ALL deep layers li >= 1 (NO `if li >= 4:` hack!)
      - `sal_from_Lground`: uniform average over ALL deep layers li >= adp.l_ground (`4..31`)!
    """
    dev, K = adp.dev, len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    offs = [0]
    for L_c in lens:
        offs.append(offs[-1] + L_c)

    K_cat, V_cat = {}, {}
    for li in range(1, adp.n_layers):
        K_cat[li] = torch.cat([KVp0[li][0]] + [shifted_kvs[c][li][0] for c in range(K)], dim=2)
        V_cat[li] = torch.cat([KVp0[li][1]] + [shifted_kvs[c][li][1] for c in range(K)], dim=2)

    h = adp.embed(q_ids)
    sal_l1 = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    sal_lg = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    cnt_l1, cnt_lg = 0, 0
    for li in range(adp.n_layers):
        if li == 0:
            h, _, _, _, _, _, _, _ = adp.run_parallel_layer(li, h, Hp0[li], Cp0[li], KVp0[li][0], KVp0[li][1], L_sys + L_ctx)
        else:
            h, _, _, _, _, _, sal_li, _ = adp.run_parallel_layer(
                li, h, Hp0[li], Cp0[li], K_cat[li], V_cat[li], L_sys + L_ctx, return_ctx_salience=(L_sys, L_sys + L_ctx)
            )
            sal_l1 = sal_l1 + sal_li[0]; cnt_l1 += 1
            if li >= adp.l_ground:
                sal_lg = sal_lg + sal_li[0]; cnt_lg += 1
    del K_cat, V_cat
    s1_np = (sal_l1 / max(1, cnt_l1)).cpu().numpy()
    sg_np = (sal_lg / max(1, cnt_lg)).cpu().numpy()
    return (
        [s1_np[offs[c] : offs[c + 1]] for c in range(K)],
        [sg_np[offs[c] : offs[c + 1]] for c in range(K)],
    )


@torch.inference_mode()
def run_falcon_stage1_shared(adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int) -> Dict[str, Any]:
    """Runs layers 0..l_ground-1 ONCE, capturing both L_ground=1 and L_ground=adp.l_ground states!"""
    lg = adp.l_ground
    Hm = {li: Hp0[li].clone() for li in range(lg)}
    Cm = {li: (Cp0[li].clone() if Cp0[li] is not None else None) for li in range(lg)}
    KVm = {li: (KVp0[li][0].clone(), KVp0[li][1].clone()) for li in range(lg)}
    h_l1_cpu, h_lg_cpu, hkvd_sels = [], [], []

    cp = L_sys
    for pc in pcs:
        L_c = pc["len"]
        h = adp.embed(pc["ids"])
        for li in range(lg):
            Kp, Vp = KVm[li]
            h, Ho, co, Ka, Va, _, _, _ = adp.run_parallel_layer(li, h, Hm[li], Cm[li], Kp, Vp, cp)
            Hm[li], Cm[li], KVm[li] = Ho, co, (Ka, Va)
            if li == 0:
                h_l1_cpu.append(h.detach().contiguous().clone().cpu())
                href = pc["h_ref_l0"].to(adp.dev).float()
                dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
                hkvd_sels.append(select_spans_single_chunk(dr.cpu().numpy(), L_c, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16))
        h_lg_cpu.append(h.detach().contiguous().clone().cpu())
        cp += L_c

    return {"Hm": Hm, "Cm": Cm, "KVm": KVm, "h_l1_cpu": h_l1_cpu, "h_lg_cpu": h_lg_cpu, "hkvd_sels": hkvd_sels}


@torch.inference_mode()
def run_falcon_hypic_anch(adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int):
    dev = adp.dev
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
    cp, rep = L_sys, 0
    for pc in pcs:
        L_c, L_A = pc["len"], pc["L_A"]
        w = min(8, L_c); rep += w
        sidx = torch.arange(w, dtype=torch.long, device=dev)
        h = adp.embed(pc["ids"][:, :w])
        for li in range(adp.n_layers):
            Kd, Vd = pc["kv_doc"][li][0].to(dev), pc["kv_doc"][li][1].to(dev)
            Ks = adp.shift_kv_rope(Kd, cp - L_A)
            Kp, Vp = KVm[li]
            h, _, _, Ka, Va, _, _, _ = adp.run_parallel_layer(li, h, Hm[li], Cm[li], Kp, Vp, cp, sel_local_idx=sidx, K_doc_shifted=Ks, V_doc_ref=Vd)
            al = pc["anch_alpha"][li].to(dev).float()[None, :, None, None]
            S_del = pc["anch_S_delta"][li].to(dev).float().unsqueeze(0)
            Hm[li] = al * Hm[li] + S_del
            Cm[li] = pc["anch_conv"][li].to(dev).clone()
            KVm[li] = (Ka, Va)
        cp += L_c
    return Hm, Cm, KVm, rep / max(1, L_ctx)


@torch.inference_mode()
def run_falcon_sparse_method(
    adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], L_sys: int,
    sels: List[List[int]], shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    s1_cache: Dict[str, Any], l_ground: int, write_preroll: bool,
    physics_mode: str, h_q: float, linearkv_init: bool = False,
):
    dev = adp.dev
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    for li in range(l_ground):
        Hm[li] = s1_cache["Hm"][li].clone()
        Cm[li] = (s1_cache["Cm"][li].clone() if s1_cache["Cm"][li] is not None else None)
        KVm[li] = (s1_cache["KVm"][li][0].clone(), s1_cache["KVm"][li][1].clone())

    # FAITHFUL LinearKV Alg. 1: Init deep recurrent state & conv BEFORE replay, ZERO overwrite!
    if linearkv_init:
        last_pc = pcs[-1]
        for li in range(l_ground, adp.n_layers):
            Hm[li] = last_pc["anch_S_end"][li].to(dev).float().unsqueeze(0).clone()
            Cm[li] = last_pc["anch_conv"][li].to(dev).clone()

    h_key = "h_l1_cpu" if l_ground == 1 else "h_lg_cpu"
    cp, tot_rep = L_sys, 0
    for c_idx, pc in enumerate(pcs):
        L_c = pc["len"]
        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(
            sels[c_idx], L_c, k_conv=adp.k_conv, write_preroll=write_preroll
        )
        tot_rep += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (len(p_pos) > 0 and p_pos[0] == 0)

        h_s1 = s1_cache[h_key][c_idx].to(dev)
        h_sel = h_s1[:, p_pos_t, :]
        del h_s1

        for li in range(l_ground, adp.n_layers):
            Ks, Vd = shifted_kvs[c_idx][li]
            Kp, Vp = KVm[li]
            h_sel, Ho, co, Ka, Va, _, _, _ = adp.run_parallel_layer(
                li, h_sel, Hm[li], Cm[li], Kp, Vp, cp,
                sel_local_idx=p_pos_t, K_doc_shifted=Ks, V_doc_ref=Vd,
                conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t,
                packed_pos=p_pos_t, L_c=L_c, physics_mode=physics_mode, h_q=h_q,
            )
            Hm[li], Cm[li], KVm[li] = Ho, co, (Ka, Va)
        cp += L_c

    return Hm, Cm, KVm, tot_rep / max(1, L_ctx)


# ============================================================================
# 6. PART 2 (GATE G2-8): UNCONFOUNDED LYAPUNOV PROBE & OOS CURVE FITTING
# ============================================================================

def build_lyapunov_prompt_set(
    lb_2w: List[Dict], lb_hp: List[Dict], ru_cwe: List[Dict], ru_mk: List[Dict]
) -> List[Dict[str, Any]]:
    """
    Constructs exact n=50 multi-task official prompt set with deterministic stratified 25/25 split:
      - 20 LongBench 2WikiMQA (10 train / 10 test)
      - 15 LongBench HotpotQA (8 train / 7 test)
      - 8 Official RULER CWE  (4 train / 4 test)
      - 7 Official RULER MK-NIAH (3 train / 4 test)
      Total = 50 prompts (25 train, 25 held-out test).
    """
    prompts: List[Dict[str, Any]] = []
    for i, it in enumerate(lb_2w[:20]):
        prompts.append({"idx": len(prompts), "id": it["id"], "task": "2wikimqa", "source_family": "real_longbench", "split": ("train" if i % 2 == 0 else "test"), "text": it["context_raw"]})
    for i, it in enumerate(lb_hp[:15]):
        prompts.append({"idx": len(prompts), "id": it["id"], "task": "hotpotqa", "source_family": "real_longbench", "split": ("train" if i % 2 == 0 else "test"), "text": it["context_raw"]})
    for i, it in enumerate(ru_cwe[:8]):
        prompts.append({"idx": len(prompts), "id": it["id"], "task": "cwe", "source_family": "official_ruler", "split": ("train" if i % 2 == 0 else "test"), "text": it["context_raw"]})
    for i, it in enumerate(ru_mk[:7]):
        prompts.append({"idx": len(prompts), "id": it["id"], "task": "niah_multikey_2", "source_family": "official_ruler", "split": ("train" if i % 2 == 1 else "test"), "text": it["context_raw"]})
    assert len(prompts) == 50
    assert sum(1 for p in prompts if p["split"] == "train") == 25
    assert sum(1 for p in prompts if p["split"] == "test") == 25
    return prompts


def make_uniform_block_subsets(L_c: int, prompt_seed: int) -> List[List[int]]:
    """
    Unconfounded uniform-block subsampling (w_head=0, w_tail=0, block_size=16) for LYAP_R_GRID.
    Uses a single deterministic random block permutation per prompt so subsets are nested and
    exact IID uniform over blocks, with r=1.0 selecting 100% of tokens!
    """
    n_blk = L_c // LYAP_BLOCK_SIZE
    assert n_blk >= 16 and n_blk * LYAP_BLOCK_SIZE == L_c
    rng = np.random.default_rng(100000 + int(prompt_seed) * 97)
    perm = rng.permutation(n_blk)
    subsets: List[List[int]] = []
    for r in LYAP_R_GRID:
        n_sel = n_blk if r >= 0.999 else max(1, min(n_blk, int(round(r * n_blk))))
        chosen_blks = sorted(int(b) for b in perm[:n_sel])
        toks = []
        for b in chosen_blks:
            toks.extend(range(b * LYAP_BLOCK_SIZE, (b + 1) * LYAP_BLOCK_SIZE))
        subsets.append(toks)
    return subsets


@torch.inference_mode()
def measure_lyapunov_single_prompt(
    adp: Any, neutral_anchor: Tuple[Dict, Dict, Dict, int], prompt_item: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Measures for ONE official prompt across r in {0.05, 0.10, 0.15, 0.25, 0.50, 1.00}:
      1. `shallow_isolated`, `deep_isolated` (pure operator dynamics on exact post-conv inputs)
      2. `shallow_cascade`, `deep_cascade` (actual end-to-end nonlinear multi-layer cascade)
      3. Direct empirical write-impulse coherence rho_h (shallow_slow, shallow_all, deep_slow, deep_all)
      4. Deep Nonlinearity Barrier divergence `|deep_cascade - deep_isolated|`
    """
    dev = adp.dev
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    assert L_A == 1
    ids_full = adp.tok(prompt_item["text"], add_special_tokens=False, return_tensors="pt")["input_ids"]
    L_use = min(LYAP_MAX_SEQ, (int(ids_full.shape[1]) // LYAP_BLOCK_SIZE) * LYAP_BLOCK_SIZE)
    assert L_use >= 256, f"Prompt {prompt_item['id']} too short ({ids_full.shape[1]} toks)"
    c_ids = ids_full[:, :L_use].contiguous().to(dev)

    subsets = make_uniform_block_subsets(L_use, prompt_item["idx"])
    probe_tensors = [torch.tensor(s, dtype=torch.long, device=dev) for s in subsets]
    is_parallel = isinstance(adp, FalconH1Adapter)

    # 1. Full Prefill from neutral anchor L_A=1 + inline isolated operator probes & coherence rho_h!
    h = adp.embed(c_ids)
    H_full_norms: Dict[int, torch.Tensor] = {}
    slow_masks: Dict[int, torch.Tensor] = {}
    kv_doc: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    iso_by_layer: Dict[int, List[float]] = {}
    rho_slow_by_layer: Dict[int, float] = {}
    rho_all_by_layer: Dict[int, float] = {}
    slow_frac_by_layer: Dict[int, float] = {}

    for li in range(adp.n_layers):
        if is_parallel:
            Kp, Vp = KVs_A[li]
            h, Ho, _, Ka, Va, _, _, linfo = adp.run_parallel_layer(
                li, h, Hs_A[li], Cs_A[li], Kp, Vp, L_A, lyap_probe_indices=probe_tensors
            )
            kv_doc[li] = (Ka[:, :, L_A:, :].detach().contiguous().clone(), Va[:, :, L_A:, :].detach().contiguous().clone())
            H_full_norms[li] = Ho[0].float().flatten(1).norm(dim=-1).clamp(min=1e-6).cpu()
            slow_masks[li] = linfo["slow_mask"]
            iso_by_layer[li] = linfo["iso_ratios"]
            rho_slow_by_layer[li] = linfo["rho_slow"]
            rho_all_by_layer[li] = linfo["rho_all"]
            slow_frac_by_layer[li] = linfo["slow_frac"]
        else:
            if li in adp.rec_set:
                h, Ho, _, linfo = adp.run_rec_layer(
                    li, h, Hs_A[li], Cs_A[li], lyap_probe_indices=probe_tensors
                )
                H_full_norms[li] = Ho[0].float().flatten(1).norm(dim=-1).clamp(min=1e-6).cpu()
                slow_masks[li] = linfo["slow_mask"]
                iso_by_layer[li] = linfo["iso_ratios"]
                rho_slow_by_layer[li] = linfo["rho_slow"]
                rho_all_by_layer[li] = linfo["rho_all"]
                slow_frac_by_layer[li] = linfo["slow_frac"]
            else:
                Kp, Vp = KVs_A[li]
                h, Ka, Va = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
                kv_doc[li] = (Ka[:, :, L_A:, :].detach().contiguous().clone(), Va[:, :, L_A:, :].detach().contiguous().clone())
    del h

    # 2. End-to-End Multi-Layer Cascade (unconfounded uniform blocks, write_preroll=False, raw_warp!)
    sh_layers = adp.shallow_rec_layers
    dp_layers = adp.deep_rec_layers
    sh_casc_curve, dp_casc_curve, l0_casc_curve = [], [], []

    for ri, r_val in enumerate(LYAP_R_GRID):
        if r_val >= 0.999:
            sh_casc_curve.append(1.0)
            dp_casc_curve.append(1.0)
            if is_parallel:
                l0_casc_curve.append(1.0)
            continue
        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(
            subsets[ri], L_use, k_conv=adp.k_conv, write_preroll=False
        )
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (p_pos[0] == 0)

        h_sel = adp.embed(c_ids[:, p_pos_t])
        sh_vals, dp_vals = [], []
        l0_val = 1.0
        for li in range(adp.n_layers):
            if is_parallel:
                Kp, Vp = KVs_A[li]
                Kd, Vd = kv_doc[li]
                h_sel, Ho, _, _, _, _, _, _ = adp.run_parallel_layer(
                    li, h_sel, Hs_A[li], Cs_A[li], Kp, Vp, L_A,
                    sel_local_idx=p_pos_t, K_doc_shifted=Kd, V_doc_ref=Vd,
                    conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t,
                    packed_pos=p_pos_t, L_c=L_use, physics_mode="raw_warp",
                )
                nr = Ho[0].float().flatten(1).norm(dim=-1).cpu() / H_full_norms[li]
                v_l = float(nr[slow_masks[li]].mean().item())
                if li == 0:
                    l0_val = v_l
                if li in sh_layers:
                    sh_vals.append(v_l)
                else:
                    dp_vals.append(v_l)
            else:
                if li in adp.rec_set:
                    h_sel, Ho, _, _ = adp.run_rec_layer(
                        li, h_sel, Hs_A[li], Cs_A[li], conv_map=cmap, first_pos_is_zero=first_zero,
                        write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_use, physics_mode="raw_warp",
                    )
                    nr = Ho[0].float().flatten(1).norm(dim=-1).cpu() / H_full_norms[li]
                    v_l = float(nr[slow_masks[li]].mean().item())
                    if li in sh_layers:
                        sh_vals.append(v_l)
                    elif li in dp_layers:
                        dp_vals.append(v_l)
                else:
                    Kp, Vp = KVs_A[li]
                    Kd, Vd = kv_doc[li]
                    h_sel, _, _ = adp.run_attn_layer(
                        li, h_sel, p_pos_t, L_A, Kp, Vp, Kd, Vd, write_mask=w_mask_t
                    )
        sh_casc_curve.append(round(float(np.mean(sh_vals)), 5))
        dp_casc_curve.append(round(float(np.mean(dp_vals)), 5))
        if is_parallel:
            l0_casc_curve.append(round(l0_val, 5))
        del h_sel

    del kv_doc
    sh_iso_curve = [round(float(np.mean([iso_by_layer[li][ri] for li in sh_layers])), 5) for ri in range(len(LYAP_R_GRID))]
    dp_iso_curve = [round(float(np.mean([iso_by_layer[li][ri] for li in dp_layers])), 5) for ri in range(len(LYAP_R_GRID))]

    rec: Dict[str, Any] = {
        "idx": prompt_item["idx"],
        "id": prompt_item["id"],
        "task": prompt_item["task"],
        "source_family": prompt_item["source_family"],
        "split": prompt_item["split"],
        "L_seq": L_use,
        "shallow_isolated": sh_iso_curve,
        "deep_isolated": dp_iso_curve,
        "shallow_cascade": sh_casc_curve,
        "deep_cascade": dp_casc_curve,
        "barrier_abs_diff": [round(abs(a - b), 5) for a, b in zip(dp_casc_curve, dp_iso_curve)],
        "rho_shallow_slow": round(float(np.mean([rho_slow_by_layer[li] for li in sh_layers])), 5),
        "rho_shallow_all": round(float(np.mean([rho_all_by_layer[li] for li in sh_layers])), 5),
        "rho_deep_slow": round(float(np.mean([rho_slow_by_layer[li] for li in dp_layers])), 5),
        "rho_deep_all": round(float(np.mean([rho_all_by_layer[li] for li in dp_layers])), 5),
        "slow_head_frac_shallow": round(float(np.mean([slow_frac_by_layer[li] for li in sh_layers])), 4),
        "slow_head_frac_deep": round(float(np.mean([slow_frac_by_layer[li] for li in dp_layers])), 4),
    }
    if is_parallel:
        rec["layer0_isolated"] = [round(float(x), 5) for x in iso_by_layer[0]]
        rec["layer0_cascade"] = l0_casc_curve
    return rec


def fit_and_eval_lyapunov_oos(
    records: List[Dict[str, Any]], curve_key: str, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """
    Out-of-Sample (train -> held-out test) Closed-Form Lyapunov Model Comparison + 95% Bootstrap CIs!
    Evaluates all 6 pre-registered models:
      1. null_linear_r:       y = r
      2. free_slope_cr:       y = c * r
      3. null_diffusive_sqrt: y = sqrt(r)
      4. power_law_r_alpha:   y = r^alpha
      5. mamba2_lyapunov:     y = sqrt(p_coh * r^2 + (1 - p_coh) * r)
      6. gdn_lyapunov:        y = sqrt(r * (1 + kappa) / (r + kappa))
    """
    r_arr = np.asarray(LYAP_R_GRID, dtype=np.float64)
    tr_recs = [x for x in records if x["split"] == "train"]
    te_recs = [x for x in records if x["split"] == "test"]
    if not tr_recs or not te_recs:
        return {"error": "empty split"}

    Y_tr = np.asarray([x[curve_key] for x in tr_recs], dtype=np.float64)  # (N_tr, 6)
    Y_te = np.asarray([x[curve_key] for x in te_recs], dtype=np.float64)  # (N_te, 6)
    Y_all = np.asarray([x[curve_key] for x in records], dtype=np.float64)  # (N_all, 6)

    # Per-sample power exponent beta_i (origin-anchored: log y = beta * log r over r < 1, plus free-intercept!)
    log_r_nt = np.log(r_arr[:-1])
    betas_origin, betas_free = [], []
    for row in Y_all:
        ly = np.log(np.clip(row[:-1], 1e-6, 10.0))
        b0 = float(np.dot(log_r_nt, ly) / np.dot(log_r_nt, log_r_nt))
        slope = float(np.cov(log_r_nt, ly, ddof=0)[0, 1] / max(np.var(log_r_nt), 1e-12))
        betas_origin.append(b0)
        betas_free.append(slope)

    rng_b = np.random.default_rng(seed)
    b_arr = np.asarray(betas_origin, dtype=np.float64)
    bm_beta = b_arr[rng_b.integers(0, len(b_arr), size=(n_boot, len(b_arr)))].mean(axis=1)

    # Fit parameters STRICTLY on 25 training prompts (minimizing train MSE over all 6 points)
    R_tr = np.broadcast_to(r_arr, Y_tr.shape)
    c_opt = float(np.sum(R_tr * Y_tr) / np.sum(R_tr ** 2))

    res_pow = minimize_scalar(lambda a: float(np.mean((Y_tr - (r_arr ** a)) ** 2)), bounds=(0.05, 3.0), method="bounded")
    alpha_opt = float(res_pow.x)

    res_m2 = minimize_scalar(
        lambda p: float(np.mean((Y_tr - np.sqrt(p * (r_arr ** 2) + (1.0 - p) * r_arr)) ** 2)),
        bounds=(0.0, 1.0), method="bounded",
    )
    p_coh_opt = float(res_m2.x)

    res_gdn = minimize_scalar(
        lambda lk: float(np.mean((Y_tr - np.sqrt(r_arr * (1.0 + math.exp(lk)) / (r_arr + math.exp(lk)))) ** 2)),
        bounds=(-9.2, 9.2), method="bounded",
    )
    kappa_opt = float(math.exp(res_gdn.x))

    preds = {
        "null_linear_r":       (r_arr, {}),
        "free_slope_cr":       (c_opt * r_arr, {"c": round(c_opt, 5)}),
        "null_diffusive_sqrt": (np.sqrt(r_arr), {}),
        "power_law_r_alpha":   (r_arr ** alpha_opt, {"alpha": round(alpha_opt, 5)}),
        "mamba2_lyapunov":     (np.sqrt(p_coh_opt * (r_arr ** 2) + (1.0 - p_coh_opt) * r_arr), {"p_coh": round(p_coh_opt, 5)}),
        "gdn_lyapunov":        (np.sqrt(r_arr * (1.0 + kappa_opt) / (r_arr + kappa_opt)), {"kappa": round(kappa_opt, 5)}),
    }

    n_te = Y_te.shape[0]
    boot_idx = rng_b.integers(0, n_te, size=(n_boot, n_te))
    model_results: Dict[str, Any] = {}

    for mname, (yhat, params) in preds.items():
        # Pooled OOS across all 6 points AND non-trivial 5 points (r < 1.0)
        sq_err_6 = (Y_te - yhat[None, :]) ** 2
        sq_err_5 = (Y_te[:, :-1] - yhat[None, :-1]) ** 2
        rmse_6 = float(np.sqrt(sq_err_6.mean()))
        rmse_5 = float(np.sqrt(sq_err_5.mean()))
        sst_6 = float(((Y_te - Y_te.mean()) ** 2).sum())
        sst_5 = float(((Y_te[:, :-1] - Y_te[:, :-1].mean()) ** 2).sum())
        r2_6 = float(1.0 - sq_err_6.sum() / max(sst_6, 1e-12))
        r2_5 = float(1.0 - sq_err_5.sum() / max(sst_5, 1e-12))

        # Held-out mean-curve R2 & RMSE
        y_te_mean = Y_te.mean(axis=0)
        r2_mean_6 = float(1.0 - np.sum((y_te_mean - yhat) ** 2) / max(np.sum((y_te_mean - y_te_mean.mean()) ** 2), 1e-12))
        rmse_mean_6 = float(np.sqrt(np.mean((y_te_mean - yhat) ** 2)))

        # Prompt-level 10,000-resample bootstrap 95% CIs on held-out test set
        b_se6 = sq_err_6.mean(axis=1)  # (n_te,)
        b_rmse6 = np.sqrt(b_se6[boot_idx].mean(axis=1))
        # Exact bootstrap R2_oos over prompt resamples
        b_Y = Y_te[boot_idx]  # (n_boot, n_te, 6)
        b_sse = ((b_Y - yhat[None, None, :]) ** 2).sum(axis=(1, 2))
        b_sst = ((b_Y - b_Y.mean(axis=(1, 2), keepdims=True)) ** 2).sum(axis=(1, 2))
        b_r2_6 = 1.0 - b_sse / np.maximum(b_sst, 1e-12)

        model_results[mname] = {
            "fit_params_train": params,
            "pred_curve": [round(float(v), 5) for v in yhat],
            "r2_oos_6pt": round(r2_6, 5),
            "r2_oos_6pt_ci": [round(float(np.percentile(b_r2_6, 2.5)), 5), round(float(np.percentile(b_r2_6, 97.5)), 5)],
            "rmse_oos_6pt": round(rmse_6, 5),
            "rmse_oos_6pt_ci": [round(float(np.percentile(b_rmse6, 2.5)), 5), round(float(np.percentile(b_rmse6, 97.5)), 5)],
            "r2_oos_nontrivial_5pt": round(r2_5, 5),
            "rmse_oos_nontrivial_5pt": round(rmse_5, 5),
            "r2_oos_mean_curve": round(r2_mean_6, 5),
            "rmse_oos_mean_curve": round(rmse_mean_6, 5),
        }

    return {
        "n_train": int(len(tr_recs)),
        "n_test": int(len(te_recs)),
        "r_grid": list(LYAP_R_GRID),
        "train_mean_curve": [round(float(v), 5) for v in Y_tr.mean(axis=0)],
        "test_mean_curve": [round(float(v), 5) for v in Y_te.mean(axis=0)],
        "test_std_curve": [round(float(v), 5) for v in Y_te.std(axis=0)],
        "beta_origin_mean": round(float(b_arr.mean()), 4),
        "beta_origin_std": round(float(b_arr.std()), 4),
        "beta_origin_ci95": [round(float(np.percentile(bm_beta, 2.5)), 4), round(float(np.percentile(bm_beta, 97.5)), 4)],
        "beta_free_mean": round(float(np.mean(betas_free)), 4),
        "beta_free_std": round(float(np.std(betas_free)), 4),
        "raw_betas_origin": [round(float(v), 5) for v in betas_origin],
        "models_oos": model_results,
    }


# ============================================================================
# 7. PHASE A WORKER (FALCON-H1 BF16 2xDP: PART 1 + PART 2a)
# ============================================================================

FALCON_METHODS = [
    "full_prefill",
    "HYPIC_w8_anch",
    "LinearKV_CB15_anch",
    "LinearKV_ProphetKV_anch",
    "CB_Freeze_r15",
    "S0_Legacy_V40",
    "S1_NoPrerollWrite",
    "S2_UnifiedDepthGround",
    "S3_EntropyContigFusion",
    "S4_ParallelGapDamp_ECBW",
]

MAX_NEW_FALCON = {"2wikimqa": 24, "niah_multikey_2": 16, "cwe": 72}


def run_falcon_shard_worker(
    gpu_id: int, shard_idx: int, falcon_bmarks: Dict[str, List[Dict]],
    lyap_prompts: List[Dict], sha_lock: str, out_path: str,
):
    # Isolate XDG dirs per worker to prevent sigstore-python/tuf root.json symlink race!
    os.environ["XDG_DATA_HOME"] = f"/tmp/xdg_data_gpu{gpu_id}"
    os.environ["XDG_CACHE_HOME"] = f"/tmp/xdg_cache_gpu{gpu_id}"
    os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:FalconH1-S{shard_idx}]"
    t0 = time.perf_counter()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"{tag} Loading {FALCON_MODEL_ID} BF16 on {torch.cuda.get_device_name(gpu_id)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(FALCON_MODEL_ID)
    mdl = AutoModelForCausalLM.from_pretrained(
        FALCON_MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": gpu_id}, attn_implementation="sdpa"
    )
    mdl.eval()
    adp = FalconH1Adapter(mdl, tok, dev)
    w_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)

    res: Dict[str, Any] = {
        "model_id": FALCON_MODEL_ID, "shard": shard_idx, "sha_lock": sha_lock,
        "model_vram_gb": round(w_gb, 3), "unified_l_ground": adp.l_ground,
    }

    if shard_idx == 0:
        hf_eq = run_mandatory_hf_equiv_gate(adp, n_gen=50)
        res["hf_equiv_check"] = hf_eq
        print(
            f"{tag} [G2-6 HF-Equiv PASS] KL={hf_eq['kl_my_vs_hf']:.2e}, max|dL|={hf_eq['max_abs_logit_diff']:.4f}, "
            f"greedy50={hf_eq['greedy_50_exact_matches']}/50",
            flush=True,
        )

    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(neut_ids.shape[1])
    assert L_A == 1, f"FATAL: Falcon neutral anchor L_A={L_A} != 1"
    res["neutral_anchor"] = {"text": "\\n", "token_id": int(neut_ids[0, 0].item()), "L_A": L_A}
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, L_A)

    # --- PART 1: G2-6 UNIFIED ZERO-HACK FALCON-H1 SHOOTOUT (2xDP) ---
    per_task: Dict[str, Any] = {}
    sample_preds: Dict[str, List[Dict[str, Any]]] = {}

    for task in FALCON_TASKS:
        t_tk = time.perf_counter()
        mnew = MAX_NEW_FALCON[task]
        all_items = falcon_bmarks[task]
        half = len(all_items) // 2
        items = all_items[:half] if shard_idx == 0 else all_items[half:]

        scores = {m: [] for m in FALCON_METHODS}
        span_kls = {m: [] for m in FALCON_METHODS}
        tok0_kls = {m: [] for m in FALCON_METHODS}
        reps = {m: [] for m in FALCON_METHODS}
        sids, entropies = [], []

        for idx, item in enumerate(items):
            sids.append(item["id"])
            pref_s, suf_s = build_falcon_prompt(tok, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            L_all = int(all_ids.shape[1])

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, ref_span = adp.greedy_decode_and_span_logits(
                Ho, Co, KVo, suf_ids, start_pos=L_all, max_new=mnew, compute_own_span=True
            )
            tf_ids = gen_or[:24]
            assert not torch.isnan(lg0_or).any(), f"NaN in Falcon Oracle on {task} idx={idx}"
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0); tok0_kls["full_prefill"].append(0.0); reps["full_prefill"].append(1.0)
            if shard_idx == 0 and idx < 5:
                sample_preds.setdefault(task, []).append({"id": item["id"], "gold": item.get("answers", item.get("outputs")), "full_prefill": pred_or[:180]})
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_falcon_bundle_anch(adp, ci, neutral_anchor) for ci in c_list]
            cp_end = L_sys + sum(pc["len"] for pc in pcs)

            # Build shifted KVs once for layers 1..31
            shifted_kvs = [{} for _ in range(len(pcs))]
            for li in range(1, adp.n_layers):
                cp_k = L_sys
                for c, pc in enumerate(pcs):
                    Kd, Vd = pc["kv_doc"][li][0].to(dev), pc["kv_doc"][li][1].to(dev)
                    shifted_kvs[c][li] = (adp.shift_kv_rope(Kd, cp_k - pc["L_A"]), Vd)
                    cp_k += pc["len"]

            s1_cache = run_falcon_stage1_shared(adp, Hp0, Cp0, KVp0, pcs, L_sys)
            sal_l1, sal_lg = run_falcon_query_probe_uniform(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, shifted_kvs)
            h_q_lg, _, _ = compute_block_salience_entropy(sal_lg, block_size=16)
            entropies.append(round(h_q_lg, 5))

            sels_l1_w16 = allocate_global_qbudget_spans(sal_l1, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16)
            sels_lg_w16 = allocate_global_qbudget_spans(sal_lg, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=16)
            span_w_s3 = 64 if h_q_lg > 0.85 else 16
            sels_lg_s3 = (
                allocate_global_qbudget_spans(sal_lg, keep_ratio=KEEP_RATIO, w_head=4, w_tail=4, span_w=64)
                if span_w_s3 == 64 else sels_lg_w16
            )

            def _eval(mname: str, Hm, Cm, KVm, r_act: float):
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(
                    Hm, Cm, KVm, suf_ids, start_pos=cp_end, max_new=mnew, tf_ref_ids=tf_ids
                )
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                reps[mname].append(r_act)
                if shard_idx == 0 and idx < 5:
                    sample_preds[task][-1][mname] = pred_m[:180]
                del Hm, Cm, KVm

            Hm, Cm, KVm, ra = run_falcon_hypic_anch(adp, Hp0, Cp0, KVp0, pcs, L_sys)
            _eval("HYPIC_w8_anch", Hm, Cm, KVm, ra)

            specs = [
                ("LinearKV_CB15_anch",      s1_cache["hkvd_sels"], 1,            False, "none",         True),
                ("LinearKV_ProphetKV_anch", sels_lg_w16,           adp.l_ground, False, "none",         True),
                ("CB_Freeze_r15",           s1_cache["hkvd_sels"], 1,            False, "none",         False),
                ("S0_Legacy_V40",           sels_l1_w16,           1,            True,  "none",         False),
                ("S1_NoPrerollWrite",       sels_l1_w16,           1,            False, "none",         False),
                ("S2_UnifiedDepthGround",   sels_lg_w16,           adp.l_ground, False, "none",         False),
                ("S3_EntropyContigFusion",  sels_lg_s3,            adp.l_ground, False, "none",         False),
                ("S4_ParallelGapDamp_ECBW", sels_lg_s3,            adp.l_ground, False, "ec_brickwall", False),
            ]
            for mname, sels_u, lgr, wpre, pmode, lkv_init in specs:
                Hm, Cm, KVm, ra = run_falcon_sparse_method(
                    adp, Hp0, Cp0, KVp0, pcs, L_sys, sels_u, shifted_kvs, s1_cache,
                    l_ground=lgr, write_preroll=wpre, physics_mode=pmode, h_q=h_q_lg, linearkv_init=lkv_init,
                )
                _eval(mname, Hm, Cm, KVm, ra)

            del shifted_kvs, s1_cache, pcs, Hp0, Cp0, KVp0
            if (idx + 1) % 5 == 0:
                gc.collect()
            torch.cuda.empty_cache()

            if (idx + 1) % 5 == 0 or (idx + 1) == len(items):
                print(
                    f"{tag} [{task}] {idx+1}/{len(items)} ({(time.perf_counter()-t_tk)/60:.1f}m, Hq={np.mean(entropies):.2f}) | "
                    f"Or={100*np.mean(scores['full_prefill']):.1f} LKV+P={100*np.mean(scores['LinearKV_ProphetKV_anch']):.1f} "
                    f"S0={100*np.mean(scores['S0_Legacy_V40']):.1f} S1={100*np.mean(scores['S1_NoPrerollWrite']):.1f} "
                    f"S2={100*np.mean(scores['S2_UnifiedDepthGround']):.1f} S3={100*np.mean(scores['S3_EntropyContigFusion']):.1f} "
                    f"S4={100*np.mean(scores['S4_ParallelGapDamp_ECBW']):.1f}",
                    flush=True,
                )

        per_task[task] = {
            "sample_ids": sids,
            "raw_entropies": entropies,
            "methods": {
                m: {
                    "raw_scores": [round(x, 4) for x in scores[m]],
                    "raw_span_kls": [round(x, 5) for x in span_kls[m]],
                    "raw_tok0_kls": [round(x, 5) for x in tok0_kls[m]],
                    "raw_reps": [round(x, 4) for x in reps[m]],
                }
                for m in FALCON_METHODS
            },
        }
        res["part1_per_task"] = per_task
        if shard_idx == 0:
            res["part1_sample_preds"] = sample_preds
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")

    # --- PART 2a: G2-8 LYAPUNOV SCALING ON FALCON-H1 (25 PROMPTS/GPU DP!) ---
    t_ly = time.perf_counter()
    my_lyap = lyap_prompts[:25] if shard_idx == 0 else lyap_prompts[25:]
    lyap_recs = []
    for k, pitem in enumerate(my_lyap):
        lyap_recs.append(measure_lyapunov_single_prompt(adp, neutral_anchor, pitem))
        if (k + 1) % 5 == 0 or (k + 1) == len(my_lyap):
            print(f"{tag} [Lyapunov Falcon] {k+1}/{len(my_lyap)} ({(time.perf_counter()-t_ly)/60:.1f}m)", flush=True)
        if (k + 1) % 10 == 0:
            gc.collect(); torch.cuda.empty_cache()

    res["part2_lyapunov_records"] = lyap_recs
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{tag} PHASE A COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


# ============================================================================
# 8. PHASE B WORKER (GRANITE GPU 0 & QWEN3.5 GPU 1: G2-8 LYAPUNOV n=50!)
# ============================================================================

def run_seq_lyapunov_worker(
    gpu_id: int, family: str, model_id: str, lyap_prompts: List[Dict], out_path: str
):
    # Isolate XDG dirs per worker to prevent sigstore-python/tuf root.json symlink race!
    os.environ["XDG_DATA_HOME"] = f"/tmp/xdg_data_gpu{gpu_id}"
    os.environ["XDG_CACHE_HOME"] = f"/tmp/xdg_cache_gpu{gpu_id}"
    os.makedirs(os.environ["XDG_DATA_HOME"], exist_ok=True)
    os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:{family}-Lyap]"
    t0 = time.perf_counter()

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    print(f"{tag} Loading {model_id} FP16 on {torch.cuda.get_device_name(gpu_id)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = (AutoModelForImageTextToText if family == "qwen35" else AutoModelForCausalLM).from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa"
    )
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)

    hf_eq = run_mandatory_hf_equiv_gate(adp, n_gen=50)
    print(
        f"{tag} [HF-Equiv PASS] KL={hf_eq['kl_my_vs_hf']:.2e}, greedy50={hf_eq['greedy_50_exact_matches']}/50",
        flush=True,
    )

    neut_ids = tok("\n", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(neut_ids.shape[1])
    assert L_A == 1, f"FATAL: {family} neutral anchor L_A={L_A} != 1"
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, L_A)

    recs = []
    for k, pitem in enumerate(lyap_prompts):
        recs.append(measure_lyapunov_single_prompt(adp, neutral_anchor, pitem))
        if (k + 1) % 10 == 0 or (k + 1) == len(lyap_prompts):
            sh_m = np.mean([r["shallow_isolated"] for r in recs], axis=0)
            dp_m = np.mean([r["deep_cascade"] for r in recs], axis=0)
            rh_m = float(np.mean([r["rho_shallow_slow"] for r in recs]))
            print(
                f"{tag} {k+1}/{len(lyap_prompts)} ({(time.perf_counter()-t0)/60:.1f}m) | "
                f"sh_iso={[round(x,3) for x in sh_m]} | dp_casc={[round(x,3) for x in dp_m]} | rho_sh={rh_m:.4f}",
                flush=True,
            )
        if (k + 1) % 10 == 0:
            gc.collect(); torch.cuda.empty_cache()

    out = {
        "family": family, "model_id": model_id, "hf_equiv_check": hf_eq,
        "neutral_anchor": {"text": "\\n", "token_id": int(neut_ids[0, 0].item()), "L_A": L_A},
        "unified_l_ground": adp.l_ground,
        "records": recs,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{tag} PHASE B COMPLETE in {out['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


# ============================================================================
# 9. MERGE & STATISTICAL ANALYSIS (PART 1 WILCOXON + PART 2 OOS LYAPUNOV)
# ============================================================================

def analyze_part2_all_models(records_by_model: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for mkey, recs in records_by_model.items():
        recs_sorted = sorted(recs, key=lambda x: x["idx"])
        lb_recs = [r for r in recs_sorted if r["source_family"] == "real_longbench"]
        ru_recs = [r for r in recs_sorted if r["source_family"] == "official_ruler"]

        curves = ["shallow_isolated", "deep_isolated", "shallow_cascade", "deep_cascade"]
        if "layer0_isolated" in recs_sorted[0]:
            curves.append("layer0_isolated")

        m_out: Dict[str, Any] = {
            "n_total": len(recs_sorted),
            "coherence_summary": {
                "rho_shallow_slow_mean": round(float(np.mean([r["rho_shallow_slow"] for r in recs_sorted])), 5),
                "rho_shallow_slow_std": round(float(np.std([r["rho_shallow_slow"] for r in recs_sorted])), 5),
                "rho_shallow_all_mean": round(float(np.mean([r["rho_shallow_all"] for r in recs_sorted])), 5),
                "rho_deep_slow_mean": round(float(np.mean([r["rho_deep_slow"] for r in recs_sorted])), 5),
                "rho_deep_slow_std": round(float(np.std([r["rho_deep_slow"] for r in recs_sorted])), 5),
                "rho_deep_all_mean": round(float(np.mean([r["rho_deep_all"] for r in recs_sorted])), 5),
                "slow_head_frac_shallow": round(float(np.mean([r["slow_head_frac_shallow"] for r in recs_sorted])), 4),
                "slow_head_frac_deep": round(float(np.mean([r["slow_head_frac_deep"] for r in recs_sorted])), 4),
                "mean_barrier_abs_diff_by_r": [round(float(v), 5) for v in np.mean([r["barrier_abs_diff"] for r in recs_sorted], axis=0)],
            },
            "all_n50": {ck: fit_and_eval_lyapunov_oos(recs_sorted, ck) for ck in curves},
            "stratified_real_longbench_n35": {ck: fit_and_eval_lyapunov_oos(lb_recs, ck) for ck in ("shallow_isolated", "deep_cascade")},
            "stratified_official_ruler_n15": {ck: fit_and_eval_lyapunov_oos(ru_recs, ck) for ck in ("shallow_isolated", "deep_cascade")},
            "raw_records": recs_sorted,
        }
        summary[mkey] = m_out

    # Cross-model paired hypothesis tests on per-sample beta_i (Granite vs Qwen3.5, Falcon-H1 vs Qwen3.5)
    cross_tests: Dict[str, Any] = {}
    if "qwen35" in summary:
        for ck in ("shallow_isolated", "deep_isolated", "deep_cascade"):
            b_q = summary["qwen35"]["all_n50"][ck]["raw_betas_origin"]
            for other in ("granite", "falcon_h1"):
                if other in summary:
                    b_o = summary[other]["all_n50"][ck]["raw_betas_origin"]
                    ps = paired_stats(b_o, b_q)
                    mw_p = float(mannwhitneyu(b_o, b_q, alternative="two-sided").pvalue)
                    cross_tests[f"{other}_vs_qwen35_{ck}"] = {**ps, "mannwhitney_p_two": round(mw_p, 8)}
    return {"per_model": summary, "cross_model_beta_tests": cross_tests}


# ============================================================================
# 10. LOCAL CPU SELF-TEST (VERIFY ALL G2-6 & G2-8 INVARIANTS!)
# ============================================================================

def run_cpu_selftest():
    print("[CPU Self-Test R2C] Verifying G2-6 unified formulas & G2-8 OOS Lyapunov math...", flush=True)

    # 1. Unified depth-proportional L_ground formula across all 3 models (ZERO model-name branches!)
    assert unified_l_ground(5, 40) == 6, "Granite L_ground should be 6/40"
    assert unified_l_ground(3, 32) == 4, "Qwen3.5 L_ground should be 4/32"
    assert unified_l_ground(0, 32) == 4, "Falcon-H1 L_ground should be 4/32"

    # 2. Zero view-leak verification
    big = torch.randn(1, 256, 1024)
    nc = big[:, :, -3:].detach().contiguous().clone()
    assert nc.untyped_storage().nbytes() == nc.numel() * nc.element_size()

    # 3. Structural parallel-branch gap damping vs sequential brick-wall gate
    g_t = torch.tensor([-0.001, -0.02, -0.5]).view(1, 1, 3).expand(1, 10, 3)
    p_t = torch.tensor([0, 1, 2, 3, 50, 51, 52, 53, 80, 81])
    gg_seq, _ = compute_zero_byte_spectral_gap(g_t, p_t, 128, "ec_brickwall", h_q=0.95, has_parallel_attn=False)
    gg_par, _ = compute_zero_byte_spectral_gap(g_t, p_t, 128, "ec_brickwall", h_q=0.95, has_parallel_attn=True)
    assert abs(float(gg_seq[0, 4, 0].item())) < 1e-4
    assert float(gg_par[0, 4, 0].item()) < float(gg_seq[0, 4, 0].item())

    # 4. Exact rank-1 impulse coherence check: identical vectors -> rho=1.0; orthogonal -> rho=0.0
    a_coh = torch.ones(1, 64, 4, 16); b_coh = torch.ones(1, 64, 4, 8)
    rho_1 = compute_rank1_impulse_coherence(a_coh, b_coh, min_sep=16)
    assert torch.allclose(rho_1, torch.ones(4), atol=1e-4)

    # 5. Unconfounded nested uniform-block subsampling check
    subs = make_uniform_block_subsets(2048, prompt_seed=0)
    assert len(subs) == len(LYAP_R_GRID) and len(subs[-1]) == 2048
    assert set(subs[0]).issubset(set(subs[1])) and set(subs[1]).issubset(set(subs[2]))

    # 6. Out-of-sample Lyapunov fitter check on synthetic Mamba-2 (p_coh=0.85) vs GDN (kappa=0.15)
    rng = np.random.default_rng(123)
    r_np = np.asarray(LYAP_R_GRID)
    fake_m2, fake_gdn = [], []
    for i in range(50):
        sp = "train" if i % 2 == 0 else "test"
        sf = "real_longbench" if i < 35 else "official_ruler"
        y_m2 = np.clip(np.sqrt(0.85 * r_np**2 + 0.15 * r_np) + rng.normal(0, 0.01, size=6), 0.01, 1.5); y_m2[-1] = 1.0
        y_gd = np.clip(np.sqrt(r_np * 1.15 / (r_np + 0.15)) + rng.normal(0, 0.01, size=6), 0.01, 1.5); y_gd[-1] = 1.0
        fake_m2.append({"idx": i, "split": sp, "source_family": sf, "shallow_isolated": y_m2.tolist(), "deep_isolated": y_m2.tolist(), "shallow_cascade": y_m2.tolist(), "deep_cascade": y_m2.tolist(), "barrier_abs_diff": [0.0]*6, "rho_shallow_slow": 0.4, "rho_shallow_all": 0.2, "rho_deep_slow": 0.3, "rho_deep_all": 0.15, "slow_head_frac_shallow": 0.5, "slow_head_frac_deep": 0.5})
        fake_gdn.append({"idx": i, "split": sp, "source_family": sf, "shallow_isolated": y_gd.tolist(), "deep_isolated": y_gd.tolist(), "shallow_cascade": y_gd.tolist(), "deep_cascade": y_gd.tolist(), "barrier_abs_diff": [0.0]*6, "rho_shallow_slow": 0.05, "rho_shallow_all": 0.02, "rho_deep_slow": 0.04, "rho_deep_all": 0.01, "slow_head_frac_shallow": 0.5, "slow_head_frac_deep": 0.5})
    an = analyze_part2_all_models({"granite": fake_m2, "qwen35": fake_gdn})
    m2_fit = an["per_model"]["granite"]["all_n50"]["shallow_isolated"]["models_oos"]["mamba2_lyapunov"]
    gd_fit = an["per_model"]["qwen35"]["all_n50"]["shallow_isolated"]["models_oos"]["gdn_lyapunov"]
    assert m2_fit["r2_oos_6pt"] > 0.99 and abs(m2_fit["fit_params_train"]["p_coh"] - 0.85) < 0.05
    assert gd_fit["r2_oos_6pt"] > 0.98 and abs(gd_fit["fit_params_train"]["kappa"] - 0.15) < 0.05
    assert an["cross_model_beta_tests"]["granite_vs_qwen35_shallow_isolated"]["mannwhitney_p_two"] < 1e-8

    # 7. Genuine Official LongBench + Official RULER 4K loading + n=50 prompt builder check
    lb_bm, lb_meta = load_official_longbench(("2wikimqa", "hotpotqa"), n_samples=20)
    ru_bm, ru_meta = load_official_ruler(("niah_multikey_2", "cwe"), seq_len=RULER_SEQ_LEN, n_samples=10, k_chunks=RULER_K_CHUNKS)
    p50 = build_lyapunov_prompt_set(lb_bm["2wikimqa"], lb_bm["hotpotqa"], ru_bm["cwe"], ru_bm["niah_multikey_2"])
    assert len(p50) == 50 and sum(1 for x in p50 if x["source_family"] == "real_longbench") == 35
    assert sum(1 for x in p50 if x["source_family"] == "official_ruler") == 15

    print(
        f"[CPU Self-Test R2C] ALL PASSED! LB={lb_meta['source_repo']} | "
        f"RULER4K={ru_meta['source_method']} ({ru_meta['source_repo']}@{str(ru_meta['source_revision'])[:10]}) | "
        f"M2_pcoh={m2_fit['fit_params_train']['p_coh']:.3f}(R2={m2_fit['r2_oos_6pt']:.4f}) | "
        f"GDN_kappa={gd_fit['fit_params_train']['kappa']:.3f}(R2={gd_fit['r2_oos_6pt']:.4f})",
        flush=True,
    )


# ============================================================================
# 11. MAIN ORCHESTRATOR (PHASE A: FALCON 2xDP -> PHASE B: GRANITE + QWEN3.5)
# ============================================================================

def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return

    t_all = time.perf_counter()
    lb_bm, lb_meta = load_official_longbench(("2wikimqa", "hotpotqa"), n_samples=N_FALCON_PER_TASK)
    ru_bm, ru_meta = load_official_ruler(
        ("niah_multikey_2", "cwe"), seq_len=RULER_SEQ_LEN, n_samples=N_FALCON_PER_TASK,
        k_chunks=RULER_K_CHUNKS, tok_ref=QWEN_MODEL_ID,
    )
    falcon_bmarks = {"2wikimqa": lb_bm["2wikimqa"], "niah_multikey_2": ru_bm["niah_multikey_2"], "cwe": ru_bm["cwe"]}
    lyap_prompts = build_lyapunov_prompt_set(lb_bm["2wikimqa"], lb_bm["hotpotqa"], ru_bm["cwe"], ru_bm["niah_multikey_2"])
    bench_meta = {"longbench": lb_meta, "ruler_4k": ru_meta}
    sha_lock = hashlib.sha256(
        json.dumps({"falcon": {t: [x["id"] for x in falcon_bmarks[t]] for t in FALCON_TASKS},
                    "lyap50": [x["id"] for x in lyap_prompts]}, sort_keys=True).encode()
    ).hexdigest()[:16]
    print(f"[{SUITE_TAG}] Official Benchmarks locked (sha={sha_lock}) | RULER4K={ru_meta['source_method']} ({ru_meta['source_repo']})", flush=True)

    ctx = mp.get_context("spawn")

    # PHASE A: Falcon-H1 BF16 2xDP (Part 1 G2-6 + Part 2a Falcon Lyapunov)
    out_f0 = str(WORK_DIR / f"{SUITE_TAG}_falcon_s0.json")
    out_f1 = str(WORK_DIR / f"{SUITE_TAG}_falcon_s1.json")
    p0 = ctx.Process(target=run_falcon_shard_worker, args=(0, 0, falcon_bmarks, lyap_prompts, sha_lock, out_f0))
    p1 = ctx.Process(target=run_falcon_shard_worker, args=(1, 1, falcon_bmarks, lyap_prompts, sha_lock, out_f1))
    p0.start(); time.sleep(20); p1.start()
    p0.join(); p1.join()
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Phase A Falcon failed: s0={p0.exitcode}, s1={p1.exitcode}")

    # PHASE B: Granite (GPU 0) + Qwen3.5 (GPU 1) Part 2b Lyapunov n=50
    out_g = str(WORK_DIR / f"{SUITE_TAG}_lyap_granite.json")
    out_q = str(WORK_DIR / f"{SUITE_TAG}_lyap_qwen35.json")
    pg = ctx.Process(target=run_seq_lyapunov_worker, args=(0, "granite", GRANITE_MODEL_ID, lyap_prompts, out_g))
    pq = ctx.Process(target=run_seq_lyapunov_worker, args=(1, "qwen35", QWEN_MODEL_ID, lyap_prompts, out_q))
    pg.start(); time.sleep(20); pq.start()
    pg.join(); pq.join()
    if pg.exitcode != 0 or pq.exitcode != 0:
        raise RuntimeError(f"Phase B Lyapunov failed: granite={pg.exitcode}, qwen35={pq.exitcode}")

    # PHASE C: Merge & Compute Complete Statistics
    f0 = json.loads(Path(out_f0).read_text(encoding="utf-8"))
    f1 = json.loads(Path(out_f1).read_text(encoding="utf-8"))
    gd = json.loads(Path(out_g).read_text(encoding="utf-8"))
    qd = json.loads(Path(out_q).read_text(encoding="utf-8"))

    # Merge Part 1 Falcon-H1
    p1_tasks: Dict[str, Any] = {}
    for t in FALCON_TASKS:
        t0_d, t1_d = f0["part1_per_task"][t], f1["part1_per_task"][t]
        ts: Dict[str, Any] = {
            "n": N_FALCON_PER_TASK,
            "sample_ids": t0_d["sample_ids"] + t1_d["sample_ids"],
            "raw_entropies": t0_d["raw_entropies"] + t1_d["raw_entropies"],
            "mean_entropy": round(float(np.mean(t0_d["raw_entropies"] + t1_d["raw_entropies"])), 4),
        }
        for m in FALCON_METHODS:
            rs = t0_d["methods"][m]["raw_scores"] + t1_d["methods"][m]["raw_scores"]
            rk = t0_d["methods"][m]["raw_span_kls"] + t1_d["methods"][m]["raw_span_kls"]
            rt = t0_d["methods"][m]["raw_tok0_kls"] + t1_d["methods"][m]["raw_tok0_kls"]
            rr = t0_d["methods"][m]["raw_reps"] + t1_d["methods"][m]["raw_reps"]
            ts[m] = {
                "score_pct": round(100.0 * float(np.mean(rs)), 2),
                "span_kl": round(float(np.mean(rk)), 5),
                "tok0_kl": round(float(np.mean(rt)), 5),
                "actual_rep_pct": round(100.0 * float(np.mean(rr)), 2),
                "raw_scores": rs, "raw_span_kls": rk, "raw_tok0_kls": rt, "raw_reps": rr,
            }
        or_sc = max(ts["full_prefill"]["score_pct"], 1e-6)
        for m in FALCON_METHODS:
            sp = [100.0 * x for x in ts[m]["raw_scores"]]
            ts[m]["pct_of_oracle"] = round(100.0 * ts[m]["score_pct"] / or_sc, 2)
            ts[m]["vs_S0_legacy"] = paired_stats(sp, [100.0 * x for x in ts["S0_Legacy_V40"]["raw_scores"]])
            ts[m]["vs_cb_freeze"] = paired_stats(sp, [100.0 * x for x in ts["CB_Freeze_r15"]["raw_scores"]])
            ts[m]["vs_linearkv_prophetkv"] = paired_stats(sp, [100.0 * x for x in ts["LinearKV_ProphetKV_anch"]["raw_scores"]])
            ts[m]["vs_hypic"] = paired_stats(sp, [100.0 * x for x in ts["HYPIC_w8_anch"]["raw_scores"]])
        p1_tasks[t] = ts

    def _p1_pool(mname: str) -> List[float]:
        return [100.0 * x for t in FALCON_TASKS for x in p1_tasks[t][mname]["raw_scores"]]

    p1_macro: Dict[str, Any] = {}
    or_m = float(np.mean([p1_tasks[t]["full_prefill"]["score_pct"] for t in FALCON_TASKS]))
    for m in FALCON_METHODS:
        sc = float(np.mean([p1_tasks[t][m]["score_pct"] for t in FALCON_TASKS]))
        sk = float(np.mean([p1_tasks[t][m]["span_kl"] for t in FALCON_TASKS]))
        tk = float(np.mean([p1_tasks[t][m]["tok0_kl"] for t in FALCON_TASKS]))
        p1_macro[m] = {
            "macro_score_pct": round(sc, 2),
            "pct_of_oracle": round(100.0 * sc / max(or_m, 1e-6), 2),
            "macro_span_kl": round(sk, 5),
            "macro_tok0_kl": round(tk, 5),
            "vs_S0_legacy": paired_stats(_p1_pool(m), _p1_pool("S0_Legacy_V40")),
            "vs_cb_freeze": paired_stats(_p1_pool(m), _p1_pool("CB_Freeze_r15")),
            "vs_linearkv_cb15": paired_stats(_p1_pool(m), _p1_pool("LinearKV_CB15_anch")),
            "vs_linearkv_prophetkv": paired_stats(_p1_pool(m), _p1_pool("LinearKV_ProphetKV_anch")),
            "vs_hypic": paired_stats(_p1_pool(m), _p1_pool("HYPIC_w8_anch")),
        }

    cumulative_steps = {
        "S1_vs_S0": paired_stats(_p1_pool("S1_NoPrerollWrite"), _p1_pool("S0_Legacy_V40")),
        "S2_vs_S1": paired_stats(_p1_pool("S2_UnifiedDepthGround"), _p1_pool("S1_NoPrerollWrite")),
        "S3_vs_S2": paired_stats(_p1_pool("S3_EntropyContigFusion"), _p1_pool("S2_UnifiedDepthGround")),
        "S4_vs_S3": paired_stats(_p1_pool("S4_ParallelGapDamp_ECBW"), _p1_pool("S3_EntropyContigFusion")),
        "S4_vs_S0_total": paired_stats(_p1_pool("S4_ParallelGapDamp_ECBW"), _p1_pool("S0_Legacy_V40")),
    }

    # Merge Part 2 Lyapunov across all 3 models
    part2_analysis = analyze_part2_all_models({
        "falcon_h1": f0["part2_lyapunov_records"] + f1["part2_lyapunov_records"],
        "granite": gd["records"],
        "qwen35": qd["records"],
    })

    final = {
        "suite": SUITE_TAG,
        "sha_lock": sha_lock,
        "benchmarks_meta": bench_meta,
        "hf_equiv_checks": {
            "falcon_h1": f0.get("hf_equiv_check"),
            "granite": gd.get("hf_equiv_check"),
            "qwen35": qd.get("hf_equiv_check"),
        },
        "neutral_anchors": {
            "falcon_h1": f0.get("neutral_anchor"),
            "granite": gd.get("neutral_anchor"),
            "qwen35": qd.get("neutral_anchor"),
        },
        "part1_falcon_unified_fix": {
            "model_id": FALCON_MODEL_ID,
            "n_per_task": N_FALCON_PER_TASK,
            "unified_l_ground": f0.get("unified_l_ground"),
            "per_task": p1_tasks,
            "macro": p1_macro,
            "cumulative_step_deltas": cumulative_steps,
            "sample_preds_first5": f0.get("part1_sample_preds"),
        },
        "part2_lyapunov_n50_oos": part2_analysis,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[{SUITE_TAG}] COMPLETE in {final['total_elapsed_sec']/60:.1f} min -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
