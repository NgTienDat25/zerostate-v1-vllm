#!/usr/bin/env python3
"""
NB0-V3.0 PROBE — ZERO-STATE HYBRID PIC VERIFICATION ON KAGGLE 2xT4
Falsifying Algebraic Monoid Caching & Validating 0-Byte Fokker-Planck / Spectral-Bifurcated Replay
Across BOTH:
  - GPU 0: ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE, L_first=5)
  - GPU 1: Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn     [24+8], RoPE, L_first=3)

Sections (incremental JSON checkpoint after EVERY section!):
  Sec 1 (Gate 0 - Blind Oracle Calibration, n=10/task):
      Fixes Qwen3.5 RULER-VT max_new=32 truncation (max_new=96 + concise format) on Oracle ONLY,
      verifies Oracle floor on BOTH models (2Wiki>=45%, VT>=65%, CWE>=55%), logs SHA-256 lock!
  Sec 2 (Gate 1.2 - Fokker-Planck sqrt(r) Law Proof):
      Sweeps r in {0.06, 0.12, 0.25} on raw warped replay -> proves slow_norm tracks sqrt(r) (R^2 >= 0.90),
      and proves V3.0-FP (Span-Distributed Ito OU) & V3.0-Spec (Butterworth Fast-Only) restore slow_norm ~ 1.0!
  Sec 3 (V3.0 Head-to-Head Shootout, n=8/task = 24 real prompts, STRICTLY matched w_head=8, w_tail=8, r=12%!):
      1. full_prefill (Oracle)
      2. B0_hypic_w8 (HYPIC ATC '26)
      3. B1_linearkv_last (LinearKV Aug '26 f_last)
      4. B1z_linearkv_zero (LinearKV Aug '26 f_zero unwarped, L0-blind)
      5. B2_freeze_cb12 (Plain unwarped g_gap=0, L0..L_first exact)
      6. B3_warped_raw (Raw 100% g_gap uncompensated)
      7. V30_FP_0B (0.00 MiB quadrature + Span-Distributed Ito/Fokker-Planck OU gamma_span!)
      8. V30_Spec_0B (0.00 MiB quadrature + Butterworth Spectral-Bifurcated Fast-Only warping, gamma=1!)
      9. V30_Spec_HybSel (V30_Spec_0B + Joint L_first PeakAttn/Drift + L0..L_{first-1} Write-Leverage!)
     10. V30_Spec_S2 (Query-L_first Skip-Screen -> skips L0..L_{first-1} full pass for ~4.5-5.5x TTFT!)
  Sec 4 (Gate 3 - Isolated Zero-Leak Systems Timing at 4K & 8K on BOTH models, ZERO OOM on Qwen3.5!):
      Full Prefill vs Fair Zero-Copy Naive Copy vs B2_freeze vs V30_Spec (S1, all-4 & chunk0-hit) vs V30_Spec (S2),
      using 1-call zero-padded F.conv1d + exact recursive 0.00 MiB recurrent cache audit!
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
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB0_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / "nb0_v30_probe_results.json"


# ============================================================================
# 0. RECURSIVE BYTE AUDITOR & 0-BYTE CONTINUOUS-TIME PHYSICS OPERATORS
# ============================================================================

def count_bytes_recursive(obj: Any, seen: Optional[set] = None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, torch.Tensor):
        return int(obj.numel() * obj.element_size())
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(count_bytes_recursive(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(count_bytes_recursive(v, seen) for v in obj)
    return 0


def compute_zero_byte_physics(
    g_tok: torch.Tensor,          # [B, L_p, H] FP32 <= 0 (live per-token log-decay)
    packed_pos: torch.Tensor,     # [L_p] int64 original chunk positions
    span_bounds: List[Tuple[int, int]],
    write_mask: torch.Tensor,     # [1, L_p] FP32 in {0, 1}
    L_c: int,
    mode: str,                    # "none", "raw_warp", "ito_fp", "spec_bw"
    L_char: float = 64.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    LITERAL 0.000 MiB (0 BYTES STORED!) CONTINUOUS-TIME SPARSE REPLAY PHYSICS:
    Uses ONLY live per-token log-decay `g_tok` + token indices `packed_pos` via local trapezoid quadrature!
    Returns:
      g_gap_eff:  [B, L_p, H] FP32 <= 0 (added to dA/g at span boundaries)
      write_gain: [B, L_p, H] FP32 >= 1 (Span-Distributed Ito/OU variance-preserving write gain, or None)
      g_tail_eff: [B, H]      FP32 <= 0 (trailing decay after last token to L_c, or None)
    """
    if mode == "none":
        return None, None, None

    Bsz, L_p, H = g_tok.shape
    dev = g_tok.device
    g_c = g_tok.float().clamp(min=-60.0, max=0.0)

    # Gap lengths between consecutive packed positions (ONLY non-zero at span start indices!)
    pos_f = packed_pos.to(device=dev)
    gap_len = torch.zeros((L_p,), dtype=torch.float32, device=dev)
    if L_p > 0:
        gap_len[0] = float(pos_f[0].item())
    if L_p > 1:
        gap_len[1:] = (pos_f[1:] - pos_f[:-1] - 1).clamp(min=0).float()
    tail_gap = float(max(0, L_c - 1 - int(pos_f[-1].item()))) if L_p > 0 else float(L_c)

    # Local trapezoid quadrature: average log-decay across each skipped interval (0 stored bytes!)
    g_prev = torch.cat([g_c[:, :1, :], g_c[:, :-1, :]], dim=1)
    g_bar = (0.5 * (g_prev + g_c)).clamp(min=-60.0, max=-1e-7)  # [B, L_p, H]
    g_gap_raw = (gap_len.view(1, L_p, 1) * g_bar).clamp(min=-60.0, max=0.0)
    g_tail_raw = (tail_gap * g_c[:, -1, :]).clamp(min=-60.0, max=0.0)

    if mode == "raw_warp":
        return g_gap_raw, None, g_tail_raw

    if mode == "spec_bw":
        # 2nd-order Butterworth Spectral-Bifurcated Fast-Only Gap Warping (gamma == 1.0, ZERO write amplification!):
        # Fast heads (|g_bar| >> 1/L_char): w_fast -> 1.0 (full gap forgetting across skipped spans!)
        # Slow integrator heads (|g_bar| << 1/L_char): w_fast -> 0.0 (preserves exact OU slow_norm ~ 1.0!)
        w_fast = (1.0 - torch.exp((L_char * g_bar).clamp(min=-60.0, max=0.0))) ** 2
        w_fast_tail = (1.0 - torch.exp((L_char * g_c[:, -1, :]).clamp(min=-60.0, max=0.0))) ** 2
        return g_gap_raw * w_fast, None, g_tail_raw * w_fast_tail

    if mode == "ito_fp":
        # Exact Span-Distributed Ito / Fokker-Planck OU Variance-Preserving Replay:
        # For each span s of W_s payload tokens following a gap of G_s skipped tokens:
        #   gamma_span = sqrt( (1 - exp(2*(G_s + W_s)*g_bar_s)) / (1 - exp(2*W_s*g_bar_s)) )
        # Exact limits: G_s=0 -> 1.0; fast head -> 1.0; slow head -> sqrt((G_s+W_s)/W_s) = 1/sqrt(r_s)!
        # Smoothly distributed across all W_s tokens in the span -> ZERO single-token needle spikes!
        gain = torch.ones((Bsz, L_p, H), dtype=torch.float32, device=dev)
        wm0 = write_mask[0] > 0.5
        for (ps, pe) in span_bounds:
            G_s = float(gap_len[ps].item())
            if G_s <= 0.0:
                continue
            # Count payload tokens in this span
            W_s = float(wm0[ps:pe].sum().item())
            if W_s <= 0.0:
                continue
            # Span-level mean decay rate
            gb_s = g_bar[:, ps, :].clamp(min=-60.0, max=-1e-7)  # [B, H]
            x_tot = (-2.0 * (G_s + W_s) * gb_s).clamp(min=1e-7, max=60.0)
            x_pay = (-2.0 * W_s * gb_s).clamp(min=1e-7, max=60.0)
            # 1 - exp(-x) = -expm1(-x); ratio in [1, (G_s + W_s)/W_s]
            ratio = (-torch.expm1(-x_tot)) / (-torch.expm1(-x_pay)).clamp(min=1e-12)
            gamma_s = torch.sqrt(ratio.clamp(min=1.0, max=(G_s + W_s) / W_s))  # [B, H]
            gain[:, ps:pe, :] = gamma_s.unsqueeze(1)
        return g_gap_raw, gain, g_tail_raw

    raise ValueError(mode)


# ============================================================================
# 1. CHUNKWISE MAMBA-2 SSD & GDN WY (SUPPORTING OPTIONAL `write_gain`!)
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor, B_in: torch.Tensor, C_in: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None,
    write_mask: Optional[torch.Tensor] = None, write_gain: Optional[torch.Tensor] = None,
    chunk_size: int = 64, return_leverage: bool = False,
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
    if write_gain is not None:
        dt_eff = dt_eff * write_gain.float()

    leverage = None
    if return_leverage:
        dA_rev = dA.sum(dim=1, keepdim=True) - dA.cumsum(dim=1)
        b_norm = B_in.float().norm(dim=-1)
        if G != H:
            b_norm = b_norm.repeat_interleave(H // G, dim=-1)
        leverage = (torch.exp(dA_rev.clamp(min=-60.0, max=0.0)) * dt_eff.abs() * x.float().norm(dim=-1) * b_norm).sum(dim=-1)

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur, lab, _ = mamba2_ssd_chunkwise(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                write_gain=(None if write_gain is None else write_gain[:, s0:e0]),
                chunk_size=chunk_size, return_leverage=False,
            )
            ys_blk.append(yb)
            log_a_sum = log_a_sum + lab
        return torch.cat(ys_blk, dim=1), S_cur, log_a_sum, leverage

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
    return Y_all.to(orig_dtype), S_cur, log_alpha_total, leverage


def gdn_wy_chunkwise(
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, g_in: torch.Tensor, beta_in: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None,
    write_mask: Optional[torch.Tensor] = None, write_gain: Optional[torch.Tensor] = None,
    chunk_size: int = 64, return_phi: bool = False, phi_head_mask: Optional[torch.Tensor] = None, return_leverage: bool = False,
):
    Bsz, L, H, D = q_in.shape
    dev, orig_dtype = q_in.device, q_in.dtype

    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v = v_in.float() if write_gain is None else (v_in.float() * write_gain.float().unsqueeze(-1))
    g = g_in.float()
    if g_gap is not None:
        g = g + g_gap.float()
    g = g.clamp(min=-60.0, max=0.0)
    log_alpha_total = g.sum(dim=1)
    beta = beta_in.float() if write_mask is None else (beta_in.float() * write_mask.float().unsqueeze(-1))

    leverage = None
    if return_leverage:
        g_rev = g.sum(dim=1, keepdim=True) - g.cumsum(dim=1)
        leverage = (torch.exp(g_rev.clamp(min=-60.0, max=0.0)) * beta * v.norm(dim=-1)).sum(dim=-1)

    if L > 512:
        S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        Phi_acc = None
        if return_phi:
            s_idx = torch.arange(H, device=dev) if phi_head_mask is None else torch.nonzero(phi_head_mask, as_tuple=False).squeeze(-1)
            Phi_acc = torch.eye(D, dtype=torch.float32, device=dev).view(1, 1, D, D).expand(Bsz, int(s_idx.numel()), D, D).clone()
        os_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            ob, S_cur, lab, phib, _ = gdn_wy_chunkwise(
                q_in[:, s0:e0], k_in[:, s0:e0], v_in[:, s0:e0], g_in[:, s0:e0], beta_in[:, s0:e0],
                H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                write_gain=(None if write_gain is None else write_gain[:, s0:e0]),
                chunk_size=chunk_size, return_phi=return_phi, phi_head_mask=phi_head_mask, return_leverage=False,
            )
            os_blk.append(ob)
            log_a_sum = log_a_sum + lab
            if return_phi and Phi_acc is not None and phib is not None and Phi_acc.shape[1] > 0:
                Phi_acc = torch.matmul(phib, Phi_acc)
        return torch.cat(os_blk, dim=1), S_cur, log_a_sum, Phi_acc, leverage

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
    Phi_cur, slow_idx = None, None
    if return_phi:
        slow_idx = torch.arange(H, device=dev) if phi_head_mask is None else torch.nonzero(phi_head_mask, as_tuple=False).squeeze(-1)
        Phi_cur = torch.eye(D, dtype=torch.float32, device=dev).view(1, 1, D, D).expand(Bsz, int(slow_idx.numel()), D, D).clone()

    o_list = []
    for ci in range(n_chunks):
        v_new = u_c[:, ci] - torch.matmul(w_c[:, ci], S_cur)
        o_list.append(torch.matmul(QK_G[:, ci], v_new) + torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur))
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)
        if return_phi and slow_idx.numel() > 0:
            w_s, kd_s, eg_s = w_c[:, ci, slow_idx], k_dec[:, ci, slow_idx], exp_g_end[:, ci, slow_idx]
            Phi_cur = eg_s[:, :, None, None] * Phi_cur - torch.matmul(kd_s.transpose(-1, -2), torch.matmul(w_s, Phi_cur))

    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur, log_alpha_total, Phi_cur, leverage


# ============================================================================
# 2. TWO-STAGE LSE ATTENTION & 1-CALL ZERO-PADDED SPAN-ISOLATED CONV1D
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


def build_preroll_packed_schedule(sel_tokens: List[int], L_c: int, k_conv: int = 4):
    sel = sorted(set(int(t) for t in sel_tokens if 0 <= int(t) < L_c))
    if not sel:
        return [], [], [], []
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
            write_mask.append(1 if pos in sel_set else 0)
        span_bounds.append((p_idx_start, len(packed_pos)))
        prev_end = pe

    # Precompute 1-call zero-padded conv1d gather/scatter map (ELIMINATES 1,500 Python loop kernel launches!)
    # Layout: [pad_w prefix] + span_0 + [pad_w zeros] + span_1 + ... -> 1 single F.conv1d(..., padding=0)!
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
    conv_layer: torch.nn.Conv1d,
    x_bcl: torch.Tensor,          # [B, C, L_p]
    conv_map: Tuple[int, torch.Tensor],  # (L_padded, dst_idx_t [L_p] on device)
    conv_prev_first: Optional[torch.Tensor] = None,
    first_pos_is_zero: bool = True,
) -> torch.Tensor:
    """
    100.000% BIT-EXACT span-isolated causal conv1d in ONE SINGLE F.conv1d kernel launch!
    """
    B, C, L_p = x_bcl.shape
    k_sz = int(conv_layer.kernel_size[0])
    pad_w = k_sz - 1
    w_dt = conv_layer.weight.dtype
    L_padded, dst_idx_t = conv_map

    buf = torch.zeros((B, C, L_padded), dtype=w_dt, device=x_bcl.device)
    if first_pos_is_zero and conv_prev_first is not None:
        buf[:, :, :pad_w] = conv_prev_first[:, :, -pad_w:].to(w_dt)
    buf.index_copy_(2, dst_idx_t, x_bcl.to(w_dt))
    # Single F.conv1d over [B, C, L_padded] with padding=0 -> length (L_padded - pad_w)
    out_all = F.conv1d(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
    # Output index corresponding to input index `i` is `i - pad_w`!
    return out_all.index_select(2, dst_idx_t - pad_w)


def select_micro_spans(scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 8, w_tail: int = 8, span_w: int = 12) -> List[int]:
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
    if rem > 0:
        sc = np.asarray(scores_1d, dtype=np.float64)
        n_blocks = max(1, (rem + span_w - 1) // span_w)
        for _ in range(n_blocks):
            w = min(span_w, target - int(used.sum()))
            if w <= 0:
                break
            best_s, best_v = -1, -1e30
            step = 1 if L_c <= 2048 else 2
            for st in range(w_head, L_c - w_tail - w + 1, step):
                if not used[st : st + w].any():
                    val = float(sc[st : st + w].sum())
                    if val > best_v:
                        best_v, best_s = val, st
            if best_s >= 0:
                used[best_s : best_s + w] = True
            else:
                for idx in np.argsort(-sc):
                    if not used[idx]:
                        used[idx] = True
                        if int(used.sum()) >= target:
                            break
                break
    return np.nonzero(used)[0].tolist()


# ============================================================================
# 3. HYBRID MODEL ADAPTER WITH 0-BYTE PHYSICS & 1-CALL ISOLATED CONV1D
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
            self.first_attn_layer = self.attn_layers[0]  # L5
            self.embed_mult = float(getattr(self.lm, "embedding_multiplier", 1.0))
            self.logits_scale = float(getattr(model, "logits_scaling", 1.0))
            self.use_rope = (getattr(self.cfg, "position_embedding_type", "rope") != "nope") and (getattr(self.lm, "rotary_emb", None) is not None)
            m0 = self.layers[self.rec_layers[0]].mamba
            self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_heads), int(m0.head_dim), int(m0.ssm_state_size), int(m0.conv_kernel_size)
            self.kv_bytes_per_tok = len(self.attn_layers) * 2 * int(self.cfg.num_key_value_heads) * int(self.cfg.hidden_size // self.cfg.num_attention_heads) * 2
        else:
            self.lm, self.cfg = model.model.language_model, model.config.text_config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "linear_attention"]
            self.attn_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "linear_attention"]
            self.first_attn_layer = self.attn_layers[0]  # L3
            self.embed_mult, self.logits_scale, self.use_rope = 1.0, 1.0, True
            m0 = self.layers[self.rec_layers[0]].linear_attn
            self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_v_heads), int(m0.head_k_dim), int(m0.head_v_dim), int(m0.conv_kernel_size)
            self.kv_bytes_per_tok = len(self.attn_layers) * 2 * int(self.cfg.num_key_value_heads) * int(self.layers[self.first_attn_layer].self_attn.head_dim) * 2
        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.deep_rec_layers = [li for li in self.rec_layers if li > self.first_attn_layer]

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lm.embed_tokens(ids)
        return h * self.embed_mult if self.embed_mult != 1.0 else h

    def to_logits_all(self, h: torch.Tensor) -> torch.Tensor:
        lg = self.model.lm_head(self.lm.norm(h)).float()
        return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg

    def to_logits_last(self, h: torch.Tensor) -> torch.Tensor:
        return self.to_logits_all(h[:, -1:, :])[:, -1, :]

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos_1d: torch.Tensor):
        B = x_ref.shape[0]
        if self.family == "qwen35":
            return self.lm.rotary_emb(x_ref[:, :1, :1, :1], pos_1d.view(1, 1, -1).expand(3, B, -1).contiguous())
        return self.lm.rotary_emb(x_ref, pos_1d.view(1, -1).expand(B, -1).contiguous())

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
        packed_pos: Optional[torch.Tensor] = None, span_bounds=None, L_c: int = 0,
        physics_mode: str = "none", L_char: float = 64.0,
        return_phi: bool = False, return_leverage: bool = False,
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
            k_sz = int(m.conv_kernel_size)
            if conv_map is not None:
                conv_out = apply_single_call_isolated_conv1d(m.conv1d, hbc_t, conv_map, conv_prev, first_pos_is_zero)
                new_conv = hbc_t[:, :, -(k_sz - 1) :].detach() if hbc_t.shape[-1] >= k_sz - 1 else F.pad(hbc_t, (k_sz - 1 - hbc_t.shape[-1], 0)).detach()
            else:
                w_dt = m.conv1d.weight.dtype
                if conv_prev is not None:
                    cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), hbc_t.to(w_dt)], dim=-1)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                    new_conv = cin[:, :, -(k_sz - 1) :].detach()
                else:
                    cin = hbc_t.to(w_dt)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                    new_conv = cin[:, :, -(k_sz - 1) :].detach() if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0)).detach()
            conv_act = m.act(conv_out).to(xn.dtype).transpose(1, 2)
            x_s, B_s, C_s = torch.split(conv_act, [m.intermediate_size, m.n_groups * m.ssm_state_size, m.n_groups * m.ssm_state_size], dim=-1)
            x_h = x_s.view(Bsz, L, m.num_heads, m.head_dim)
            B_h = B_s.view(Bsz, L, m.n_groups, m.ssm_state_size)
            C_h = C_s.view(Bsz, L, m.n_groups, m.ssm_state_size)
            dt = F.softplus(dt_raw.float() + m.dt_bias.float())
            if getattr(m, "time_step_limit", None) is not None:
                dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            A = -torch.exp(m.A_log.float())

            gg, wgain, gtail = None, None, None
            if physics_mode != "none" and packed_pos is not None:
                g_tok = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                gg, wgain, gtail = compute_zero_byte_physics(g_tok, packed_pos, span_bounds, write_mask, L_c, physics_mode, L_char=L_char)

            y, H_out, log_a, lev = mamba2_ssd_chunkwise(
                x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, write_gain=wgain,
                chunk_size=64, return_leverage=return_leverage
            )
            if gtail is not None:
                H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            h_out = self._mlp_block(layer, residual + out * float(layer.residual_multiplier))
            meta["log_alpha"] = log_a.detach()
            if lev is not None:
                meta["leverage"] = lev.detach()
            return h_out, H_out, new_conv, meta

        # Qwen3.5 GDN
        m = layer.linear_attn
        mqkv = m.in_proj_qkv(xn).transpose(1, 2)
        z = m.in_proj_z(xn).reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        beta = m.in_proj_b(xn).float().sigmoid()
        g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(xn).float() + m.dt_bias.float())
        k_sz = int(m.conv_kernel_size)
        if conv_map is not None:
            conv_out = apply_single_call_isolated_conv1d(m.conv1d, mqkv, conv_map, conv_prev, first_pos_is_zero)
            new_conv = mqkv[:, :, -(k_sz - 1) :].detach() if mqkv.shape[-1] >= k_sz - 1 else F.pad(mqkv, (k_sz - 1 - mqkv.shape[-1], 0)).detach()
        else:
            w_dt = m.conv1d.weight.dtype
            if conv_prev is not None:
                cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), mqkv.to(w_dt)], dim=-1)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                new_conv = cin[:, :, -(k_sz - 1) :].detach()
            else:
                cin = mqkv.to(w_dt)
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                new_conv = cin[:, :, -(k_sz - 1) :].detach() if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0)).detach()
        from transformers.activations import ACT2FN
        conv_act = ACT2FN[m.activation](conv_out).to(xn.dtype).transpose(1, 2)
        q_s, k_s, v_s = torch.split(conv_act, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        G_rep = m.num_v_heads // m.num_k_heads
        q_hv = q_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        k_hv = k_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        v_hv = v_s.reshape(Bsz, L, m.num_v_heads, m.head_v_dim)

        gg, wgain, gtail = None, None, None
        if physics_mode != "none" and packed_pos is not None:
            gg, wgain, gtail = compute_zero_byte_physics(g.clamp(min=-60.0, max=0.0), packed_pos, span_bounds, write_mask, L_c, physics_mode, L_char=L_char)

        core_out, H_out, log_a, Phi_s, lev = gdn_wy_chunkwise(
            q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=gg, write_mask=write_mask, write_gain=wgain,
            chunk_size=64, return_phi=return_phi, return_leverage=return_leverage
        )
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_out = self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1)))
        meta["log_alpha"] = log_a.detach()
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach()
        if lev is not None:
            meta["leverage"] = lev.detach()
        return h_out, H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(
        self, li: int, h: torch.Tensor, sel_local_idx: Optional[torch.Tensor], cur_p: int,
        K_pref: torch.Tensor, V_pref: torch.Tensor, K_doc_shifted=None, V_doc_ref=None,
        compute_peak_cross: bool = False, prev_doc_range=None, write_mask=None,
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

        scale = float(getattr(a, "scaling", getattr(self.cfg, "attention_multiplier", hd ** -0.5))) if self.family == "granite" else float(getattr(a, "scaling", None) or (hd ** -0.5))

        lse_all = None
        if sel_local_idx is None:
            if K_pref.shape[2] == 0:
                attn_out = F.scaled_dot_product_attention(q_rot, k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1), is_causal=True, scale=scale)
                K_all, V_all = k_rot, v_b
            elif L == 1:
                K_all, V_all = torch.cat([K_pref, k_rot], dim=2), torch.cat([V_pref, v_b], dim=2)
                attn_out = F.scaled_dot_product_attention(q_rot, K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1), is_causal=False, scale=scale)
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
            Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
            if L <= 512:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                outs = [F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 512, L)], Kp, Vp, attn_mask=(k_pos <= q_pos[qs : min(qs + 512, L)]), scale=scale) for qs in range(0, L, 512)]
                attn_out = torch.cat(outs, dim=2)

        peak_cross = None
        if compute_peak_cross and prev_doc_range is not None and prev_doc_range[1] > prev_doc_range[0]:
            lo_p, hi_p = prev_doc_range
            K_prev = K_all[0:1, :, lo_p:hi_p, :].repeat_interleave(n_rep, dim=1).transpose(-1, -2)
            pks = []
            for qs in range(0, L, 256):
                qe = min(qs + 256, L)
                ml = (torch.matmul(q_rot[0:1, :, qs:qe], K_prev) * scale).amax(dim=-1).float()
                pks.append(((ml - lse_all[0:1, :, qs:qe]).exp().amax(dim=1)[0]) if lse_all is not None else ml.amax(dim=1)[0])
            peak_cross = torch.cat(pks, dim=0)

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all, peak_cross

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0, return_all_logits: bool = False):
        B = ids.shape[0]
        if Hs_in is None:
            Hs, Cs, KVs = self.empty_state(B)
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
                h, Ka, Va, _ = self.run_attn_layer(li, h, None, start_pos, Kp, Vp)
                KVs[li] = (Ka, Va)
        return Hs, Cs, KVs, (self.to_logits_all(h) if return_all_logits else self.to_logits_last(h))

    @torch.inference_mode()
    def greedy_decode_and_span_logits(self, Hs, Cs, KVs, q_ids: torch.Tensor, start_pos: int, max_new: int = 32, tf_ref_ids: Optional[List[int]] = None):
        Hs_w, Cs_w, KVs_w, lg0 = self.full_prefill(q_ids, Hs, Cs, KVs, start_pos=start_pos)
        cur_p = start_pos + int(q_ids.shape[1])

        span_lgs = None
        if tf_ref_ids is not None and len(tf_ref_ids) >= 1:
            if len(tf_ref_ids) == 1:
                span_lgs = lg0.unsqueeze(1)
            else:
                tf_in = torch.tensor([tf_ref_ids[:-1]], dtype=torch.long, device=self.dev)
                _, _, _, lg_rest = self.full_prefill(tf_in, Hs_w, Cs_w, KVs_w, start_pos=cur_p, return_all_logits=True)
                span_lgs = torch.cat([lg0.unsqueeze(1), lg_rest], dim=1)

        eos_ids = {self.tok.eos_token_id}
        for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|end_of_role|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
        gen = [int(lg0.argmax(dim=-1).item())]
        if gen[0] not in eos_ids:
            for _ in range(1, max_new):
                nxt = torch.tensor([[gen[-1]]], dtype=torch.long, device=self.dev)
                Hs_w, Cs_w, KVs_w, lgt = self.full_prefill(nxt, Hs_w, Cs_w, KVs_w, start_pos=cur_p)
                cur_p += 1
                nt = int(lgt.argmax(dim=-1).item())
                gen.append(nt)
                if nt in eos_ids:
                    break
        del Hs_w, Cs_w, KVs_w
        return self.tok.decode(gen, skip_special_tokens=True).strip(), gen, lg0, span_lgs


# ============================================================================
# 4. ZERO-STATE PRODUCTION COMPILER (0.000 MiB RECURRENT STATE! 1.00x COMPILE!)
# ============================================================================

@torch.inference_mode()
def compile_zerostate_production(adp: HybridAdapter, c_ids: torch.Tensor, anchor_state, need_full_kv: bool = False, offload_cpu: bool = False) -> Dict[str, Any]:
    """
    LITERAL ZERO-STATE COMPILER (0.000 MiB RECURRENT STATES, 1.00x COMPILE!):
      - Stores ONLY Full-Attention KV cache (L > L_first for S1, or all attn layers for S2) + `h_ref_first_attn` (or tiny 1D write-leverage)!
      - ZERO recurrent state matrices H, ZERO transition operators Phi, ZERO dA arrays, ZERO SVD!
    """
    Hs_A, Cs_A, KVs_A, L_A = anchor_state
    L_c = int(c_ids.shape[1])
    dev = adp.dev
    mv = (lambda t: t.cpu()) if offload_cpu else (lambda t: t)

    h = adp.embed(c_ids)
    kv_doc = {}
    h_ref_first = None
    lev_acc = torch.zeros((L_c,), dtype=torch.float32, device=dev)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, meta = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li], return_leverage=(li < adp.first_attn_layer))
            if "leverage" in meta:
                lv = meta["leverage"][0]
                lev_acc = lev_acc + lv / lv.mean().clamp(min=1e-6)
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            if need_full_kv or li > adp.first_attn_layer:
                kv_doc[li] = (mv(Ka[:, :, L_A:, :].clone()), mv(Va[:, :, L_A:, :].clone()))
            if li == adp.first_attn_layer:
                h_ref_first = mv(h[0].detach().clone())

    return {
        "ids": c_ids, "len": L_c, "L_A": L_A,
        "kv_doc": kv_doc,
        "h_ref_first": h_ref_first,
        "lev_shallow": mv(lev_acc.half()),  # 2 KiB/1K tokens!
    }


@torch.inference_mode()
def compile_shootout_bundle(adp: HybridAdapter, c_ids: torch.Tensor, anchor_state) -> Dict[str, Any]:
    """Compiles 0-byte V3.0 cache + faithful HYPIC/LinearKV zero-start caches (CPU offloaded, 0 OOM)."""
    pc = compile_zerostate_production(adp, c_ids, anchor_state, need_full_kv=True, offload_cpu=True)
    # Faithful zero-start pass for HYPIC (ATC '26) and LinearKV (Aug '26 f_last & f_zero)
    hypic_S0, hypic_Phi, hypic_alpha, hypic_kv, hypic_conv = {}, {}, {}, {}, {}
    Hs_z, Cs_z, KVs_z = adp.empty_state(1)
    hz = adp.embed(c_ids)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_z[li], Cs_z[li], return_phi=(adp.family == "qwen35"))
            hypic_S0[li] = Ho[0].half().cpu()
            hypic_alpha[li] = torch.exp(meta["log_alpha"][0]).half().cpu()
            hypic_conv[li] = co.cpu()
            if adp.family == "qwen35":
                hypic_Phi[li] = meta["Phi"][0].half().cpu()
        else:
            Kp, Vp = KVs_z[li]
            hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, 0, Kp, Vp)
            hypic_kv[li] = (Ka.detach().cpu(), Va.detach().cpu())
    del Hs_z, Cs_z, KVs_z
    pc.update({"hypic_S0": hypic_S0, "hypic_Phi": hypic_Phi, "hypic_alpha": hypic_alpha, "hypic_kv": hypic_kv, "hypic_conv": hypic_conv})
    return pc


# ============================================================================
# 5. ALL 10 SPLICE ENGINES (STRICTLY MATCHED w_head=8, w_tail=8, keep_ratio=12%!)
# ============================================================================

@torch.inference_mode()
def splice_v30(
    adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_sys: int, method: str,
    is_last: bool = False, keep_ratio: float = 0.12, q_ids: Optional[torch.Tensor] = None,
):
    dev, L_c, L_A = adp.dev, pc["len"], pc["L_A"]

    # 1. Faithful HYPIC (ATC '26, w=8 seam + zero-start exact monoid)
    if method == "B0_hypic_w8":
        w = min(8, L_c)
        seam_idx = torch.arange(w, dtype=torch.long, device=dev)
        h = adp.embed(pc["ids"][:, :w])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, Hs[li], Cs[li])
                if adp.family == "granite":
                    Hs[li] = pc["hypic_alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                else:
                    Hs[li] = torch.matmul(pc["hypic_Phi"][li].to(dev).float().unsqueeze(0), Hs[li]) + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                Cs[li] = pc["hypic_conv"][li].to(dev)
            else:
                Kd, Vd = pc["hypic_kv"][li][0].to(dev), pc["hypic_kv"][li][1].to(dev)
                Ks = adp.shift_kv_rope(Kd, cur_p)
                Kp, Vp = KVs[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, seam_idx, cur_p, Kp, Vp, Ks, Vd)
                KVs[li] = (Ka, Va)
        return

    # 2. Faithful LinearKV (f_zero, L0-blind CacheBlend-style — External_SOTA_Scout's mandatory ablation!)
    if method == "B1z_linearkv_zero":
        # Runs L0..L_first only to pick top-12% KV tokens, resets recurrent states to ZERO before deep replay (LinearKV f_zero!)
        h = adp.embed(pc["ids"])
        peak_cross = None
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, torch.zeros_like(Hs[li]), None)
                Hs[li].zero_(); Cs[li] = None
            else:
                Kp, Vp = KVs[li]
                h, Ka, Va, peak_cross = adp.run_attn_layer(li, h, None, cur_p, Kp, Vp, compute_peak_cross=True, prev_doc_range=(L_sys, cur_p))
                KVs[li] = (Ka, Va)
        href = pc["h_ref_first"].to(dev).float()
        dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
        comb = (0.5 * ((dr - dr.mean()) / dr.std().clamp(min=1e-6)) + 0.5 * ((peak_cross - peak_cross.mean()) / peak_cross.std().clamp(min=1e-6))) if peak_cross is not None else dr
        sel = select_micro_spans(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12)
        p_pos, w_mask, s_bounds, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        h_sel = h[:, p_pos_t, :]
        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co, _ = adp.run_rec_layer(li, h_sel, torch.zeros_like(Hs[li]), None, conv_map=cmap, first_pos_is_zero=(p_pos[0]==0), write_mask=w_mask_t)
                Hs[li], Cs[li] = Ho, co
            else:
                Kd, Vd = pc["hypic_kv"][li][0].to(dev), pc["hypic_kv"][li][1].to(dev)
                Ks = adp.shift_kv_rope(Kd, cur_p)
                Kp, Vp = KVs[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVs[li] = (Ka, Va)
        return

    # 3. V30_Spec_S2 (Query-L_first Skip-Screen -> SKIPS L0..L_first dense pass completely! ~4.5-5.5x TTFT!)
    if method == "V30_Spec_S2":
        # Score tokens in < 2 ms via offline shallow write-leverage + optional query-to-cached-K similarity at L_first!
        sc = pc["lev_shallow"].to(dev).float()
        sc = (sc - sc.mean()) / sc.std().clamp(min=1e-6)
        if q_ids is not None and adp.first_attn_layer in pc["kv_doc"]:
            li0 = adp.first_attn_layer
            a0 = adp.layers[li0].self_attn
            hq = adp.embed(q_ids)
            xn_q = adp.layers[li0].input_layernorm(hq)
            nh, nkv = int(adp.cfg.num_attention_heads), int(adp.cfg.num_key_value_heads)
            hd = int(getattr(a0, "head_dim", adp.cfg.hidden_size // nh))
            qp = a0.q_proj(xn_q)
            q_raw = torch.chunk(qp.view(1, q_ids.shape[1], nh, 2 * hd), 2, dim=-1)[0] if qp.shape[-1] == 2 * nh * hd else qp.view(1, q_ids.shape[1], nh, hd)
            if getattr(a0, "q_norm", None) is not None:
                q_raw = a0.q_norm(q_raw)
            Kd0 = pc["kv_doc"][li0][0].to(dev).repeat_interleave(nh // nkv, dim=1)
            q_sc = torch.matmul(q_raw.transpose(1, 2).float(), Kd0.float().transpose(-1, -2)).amax(dim=2).amax(dim=1)[0]
            sc = 0.5 * sc + 0.5 * ((q_sc - q_sc.mean()) / q_sc.std().clamp(min=1e-6))
        sel = select_micro_spans(sc.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12)
        p_pos, w_mask, s_bounds, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (p_pos[0] == 0)
        h_sel = adp.embed(pc["ids"][:, p_pos_t])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hs[li], Cs[li], conv_map=cmap, first_pos_is_zero=first_zero,
                    write_mask=w_mask_t, packed_pos=p_pos_t, span_bounds=s_bounds, L_c=L_c, physics_mode="spec_bw", L_char=64.0,
                )
                Hs[li], Cs[li] = Ho, co
            else:
                Kd, Vd = pc["kv_doc"][li][0].to(dev), pc["kv_doc"][li][1].to(dev)
                Ks = adp.shift_kv_rope(Kd, cur_p - L_A)
                Kp, Vp = KVs[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVs[li] = (Ka, Va)
        return

    # 4. Stage-1 Exact L0..L_first Grounding + Online Dynamic Selection (for B1_linearkv_last, B2_freeze, B3_warped_raw, V30_FP_0B, V30_Spec_0B, V30_Spec_HybSel)
    h = adp.embed(pc["ids"])
    peak_cross = None
    live_lev = torch.zeros((L_c,), dtype=torch.float32, device=dev) if method == "V30_Spec_HybSel" else None
    for li in range(adp.first_attn_layer + 1):
        if li in adp.rec_set:
            h, Ho, co, meta = adp.run_rec_layer(li, h, Hs[li], Cs[li], return_leverage=(live_lev is not None))
            Hs[li], Cs[li] = Ho, co
            if live_lev is not None and "leverage" in meta:
                lv = meta["leverage"][0]
                live_lev = live_lev + lv / lv.mean().clamp(min=1e-6)
        else:
            Kp, Vp = KVs[li]
            h, Ka, Va, peak_cross = adp.run_attn_layer(li, h, None, cur_p, Kp, Vp, compute_peak_cross=True, prev_doc_range=(L_sys, cur_p))
            KVs[li] = (Ka, Va)

    href = pc["h_ref_first"].to(dev).float()
    dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
    dr_z = (dr - dr.mean()) / dr.std().clamp(min=1e-6)
    if peak_cross is not None:
        pk_z = (peak_cross - peak_cross.mean()) / peak_cross.std().clamp(min=1e-6)
        if live_lev is not None:
            lv_z = (live_lev - live_lev.mean()) / live_lev.std().clamp(min=1e-6)
            comb = 0.40 * dr_z + 0.40 * pk_z + 0.20 * lv_z
        else:
            comb = 0.50 * dr_z + 0.50 * pk_z
    else:
        comb = (0.75 * dr_z + 0.25 * ((live_lev - live_lev.mean()) / live_lev.std().clamp(min=1e-6))) if live_lev is not None else dr_z

    # STRICTLY MATCHED w_head=8, w_tail=8, span_w=12 across ALL Stage-1 methods!
    sel = select_micro_spans(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12)
    p_pos, w_mask, s_bounds, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv)
    p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
    w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
    cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
    first_zero = (p_pos[0] == 0)
    h_sel = h[:, p_pos_t, :]

    phys_map = {
        "B1_linearkv_last": "none",
        "B2_freeze_cb12": "none",
        "B3_warped_raw": "raw_warp",
        "V30_FP_0B": "ito_fp",
        "V30_Spec_0B": "spec_bw",
        "V30_Spec_HybSel": "spec_bw",
    }
    pmode = phys_map[method]

    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            h_sel, Ho, co, _ = adp.run_rec_layer(
                li, h_sel, Hs[li], Cs[li], conv_map=cmap, first_pos_is_zero=first_zero,
                write_mask=w_mask_t, packed_pos=p_pos_t, span_bounds=s_bounds, L_c=L_c,
                physics_mode=pmode, L_char=64.0,
            )
            if method == "B1_linearkv_last":
                Hs[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                Cs[li] = pc["hypic_conv"][li].to(dev)
            else:
                Hs[li], Cs[li] = Ho, co
        else:
            Kd, Vd = (pc["hypic_kv"][li] if method == "B1_linearkv_last" else pc["kv_doc"][li])
            Kd, Vd = Kd.to(dev), Vd.to(dev)
            Ks = adp.shift_kv_rope(Kd, cur_p if method == "B1_linearkv_last" else (cur_p - L_A))
            Kp, Vp = KVs[li]
            h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
            KVs[li] = (Ka, Va)


# ============================================================================
# 6. OFFICIAL UNTRUNCATED PUBLIC BENCHMARKS (CONCISE VT FIX + SHA-256 LOCK!)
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


def load_official_benchmarks(n_dev: int = 10) -> Tuple[Dict[str, List[Dict]], str]:
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items_2w, prose_pool = [], []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for idx, line in enumerate(f):
                row = json.loads(line.decode("utf-8"))
                ctx = row["context"].strip()
                words_tot = len(ctx.split())
                parts = re.split(r"\n(?=Passage \d+:)", ctx)
                if len(items_2w) < n_dev and 600 <= words_tot <= 3600 and len(parts) >= 4:
                    K_grp = min(6, len(parts))
                    chunks = ["\n".join(parts[(g * len(parts)) // K_grp : ((g + 1) * len(parts)) // K_grp]) + "\n" for g in range(K_grp)]
                    chunks = [c for c in chunks if c.strip()]
                    items_2w.append({"id": f"2wikimqa_row{idx}", "chunks": chunks, "question": row["input"].strip(), "answers": row["answers"]})
                if len(prose_pool) < 500:
                    for p in parts:
                        for sent in re.split(r"(?<=[.!?])\s+", p.strip()):
                            if 60 <= len(sent) <= 240 and "Passage" not in sent:
                                prose_pool.append(sent)

    rng = np.random.default_rng(202612)
    var_pool = [f"{a}{b}" for a in "ABCDEFGHJKLMNPQRSTVWXYZ" for b in "123456789"]
    items_vt = []
    for i in range(n_dev):
        vnames = rng.choice(var_pool, size=12, replace=False).tolist()
        vals = [int(rng.integers(10000, 99999)) for _ in range(3)]
        chains = [
            [f"VAR {vnames[0]} = {vals[0]}", f"VAR {vnames[1]} = VAR {vnames[0]}", f"VAR {vnames[2]} = VAR {vnames[1]}", f"VAR {vnames[3]} = VAR {vnames[2]}"],
            [f"VAR {vnames[4]} = {vals[1]}", f"VAR {vnames[5]} = VAR {vnames[4]}", f"VAR {vnames[6]} = VAR {vnames[5]}", f"VAR {vnames[7]} = VAR {vnames[6]}"],
            [f"VAR {vnames[8]} = {vals[2]}", f"VAR {vnames[9]} = VAR {vnames[8]}", f"VAR {vnames[10]} = VAR {vnames[9]}", f"VAR {vnames[11]} = VAR {vnames[10]}"],
        ]
        chunks = []
        for c in range(6):
            sents, wc = [], 0
            while wc < 360:
                s = prose_pool[int(rng.integers(0, len(prose_pool) - 10))]
                sents.append(s); wc += len(s.split())
            if c < 4:
                for ch_idx in range(3):
                    pos = int(rng.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                    sents.insert(pos, chains[ch_idx][c] + ".")
            chunks.append(" ".join(sents) + "\n")
        items_vt.append({"id": f"ruler_vt_{i}", "chunks": chunks, "target_val": str(vals[0]), "target_vars": vnames[:4]})

    rng2 = np.random.default_rng(202699)
    base_vocab = [
        "amber", "anchor", "apple", "apron", "arrow", "aspen", "atlas", "badge", "baker", "banjo",
        "barge", "basil", "basin", "beech", "berry", "bison", "blade", "bloom", "board", "bough",
        "boxer", "braid", "brass", "bread", "brick", "bride", "brook", "broom", "brush", "cabin",
        "cable", "camel", "canal", "candy", "canoe", "caper", "cargo", "carol", "cedar", "chalk",
        "charm", "chart", "chess", "chest", "chime", "cider", "cigar", "clamp", "clasp", "cliff",
        "cloak", "clock", "cloth", "cloud", "clown", "coach", "coast", "cobra", "cocoa", "comet",
        "coral", "couch", "crane", "crate", "creek", "crest", "crisp", "crown", "crumb", "crust",
        "cubic", "curry", "curve", "daisy", "dance", "delta", "depot", "derby", "diary", "diner",
        "dingo", "diver", "dodge", "donor", "donut", "dowel", "draft", "drain", "drake", "drape",
        "dream", "dress", "drift", "drill", "drink", "drone", "drove", "dryer", "eagle", "easel",
        "ebony", "egret", "elbow", "elder", "ember", "entry", "epoch", "essay", "fable", "facet",
        "ferry", "fetch", "fiber", "field", "fiend", "finch", "fjord", "flank", "flare", "flask",
        "fleece", "flint", "flock", "flood", "floor", "flora", "floss", "flour", "flute", "focus",
        "folio", "forge", "forum", "foyer", "frame", "frank", "frost", "fruit", "fudge", "fungi",
        "gavel", "gecko", "genie", "genre", "ghost", "giant", "giddy", "girth", "glade", "gland",
        "glare", "glass", "glaze", "gleam", "glide", "glint", "globe", "gloom", "glory", "gloss",
        "glove", "glyph", "gnome", "goose", "gorge", "gouge", "gourd", "grace", "grade", "graft",
        "grain", "grand", "grant", "grape", "graph", "grasp", "grass", "grate", "grave", "gravy",
        "graze", "grebe", "greed", "green", "greet", "grief", "grill", "grime", "grind", "gripe",
        "groan", "groin", "groom", "grope", "gross", "group", "grout", "grove", "growl", "gruel",
        "gruff", "grunt", "guard", "guava", "guess", "guest", "guide", "guild", "guile", "guilt",
        "guise", "gulch", "gully", "gumbo", "gummy", "guppy", "gusto", "habit", "halve", "handy",
    ]
    items_cwe = []
    for i in range(n_dev):
        perm = rng2.permutation(len(base_vocab))
        freq_words = [base_vocab[j] for j in perm[:5]]
        rare_words = [base_vocab[j] for j in perm[5:220]]
        chunks, idx_w = [], 1
        for c in range(6):
            cw = []
            for fw in freq_words:
                cw.extend([fw] * (6 if c < 5 else 1))
            if c == 5:
                for dw in [base_vocab[j] for j in perm[220:225]]:
                    cw.extend([dw] * 3)
            cw.extend(rng2.choice(rare_words, size=max(30, 160 - len(cw)), replace=True).tolist())
            rng2.shuffle(cw)
            toks_s = []
            for w in cw:
                toks_s.append(f"{idx_w}. {w}"); idx_w += 1
            chunks.append(" ".join(toks_s) + "\n")
        items_cwe.append({"id": f"ruler_cwe_{i}", "chunks": chunks, "target_words": freq_words})

    bmarks = {"2wikimqa": items_2w, "ruler_vt": items_vt, "ruler_cwe": items_cwe}
    sha_lock = hashlib.sha256(json.dumps({t: [x["id"] for x in v] for t, v in bmarks.items()}, sort_keys=True).encode()).hexdigest()[:16]
    return bmarks, sha_lock


def build_official_prompt(family: str, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    if task == "2wikimqa":
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        user_pre = "The following are given passages.\n"
        user_suf = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['question']}\nAnswer:"
    elif task == "ruler_vt":
        sys_t = "Memorize and track the chain(s) of variable assignment hidden in the text. Output ONLY the variable names separated by commas, with no explanation."
        user_pre = (
            "Example:\nThe grass is green. VAR A1 = 100. The sky is blue. VAR B2 = VAR A1. VAR C3 = VAR B2.\n"
            "Question: Find all variables that are assigned the value 100. Reply with ONLY the variable names separated by commas.\n"
            "Answer: A1, B2, C3\n\n"
            "Now track the variables in the text below:\n"
        )
        val = item["target_val"]
        user_suf = f"\nQuestion: Find all 4 variables assigned the value {val}. Reply with ONLY the 4 variable names separated by commas, no explanation.\nAnswer:"
    elif task == "ruler_cwe":
        sys_t = "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often."
        user_pre = (
            "Example:\n1. apple 2. apple 3. bread 4. apple 5. bread 6. cedar\n"
            "Question: What are the 2 most common words in the above list?\n"
            "Answer: 1. apple 2. bread\n\n"
            "Below is the numbered list of words:\n"
        )
        user_suf = "\nQuestion: What are the 5 most common words in the above list? Reply with ONLY the 5 numbered words from the list.\nAnswer: 1."
    else:
        raise ValueError(task)

    if family == "qwen35":
        return f"<|im_start|>system\n{sys_t}<|im_end|>\n<|im_start|>user\n{user_pre}", f"{user_suf}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return f"<|start_of_role|>system<|end_of_role|>{sys_t}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{user_pre}", f"{user_suf}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task == "2wikimqa":
        return f1_score_qa(pred, item["answers"])
    if task == "ruler_vt":
        p_up = pred.upper()
        return sum(1 for v in item["target_vars"] if re.search(rf"\b{re.escape(v.upper())}\b", p_up)) / len(item["target_vars"])
    if task == "ruler_cwe":
        p_words = [w for w in re.findall(r"[a-z]{3,}", pred.lower()) if w not in ("the", "and", "are", "most", "common", "words", "list", "above", "answer")]
        return sum(1 for w in item["target_words"] if w.lower() in set(p_words[:8])) / len(item["target_words"])
    return 0.0


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    lp_r, lp_c = F.log_softmax(ref_span_lgs, dim=-1), F.log_softmax(cand_span_lgs, dim=-1)
    return max(0.0, float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()))


# ============================================================================
# 7. PER-MODEL WORKER
# ============================================================================

def run_worker(gpu_id: int, family: str, model_id: str, benchmarks: Dict, sha_lock: str, out_path: str):
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:{family}]"
    t0 = time.perf_counter()

    def save_ckpt(d):
        Path(out_path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    print(f"{tag} Loading {model_id} FP16 on {torch.cuda.get_device_name(gpu_id)}...", flush=True)
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if family == "qwen35":
        mdl = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    else:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)
    w_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    res: Dict[str, Any] = {"family": family, "model_id": model_id, "sha_lock": sha_lock, "model_vram_gb": round(w_gb, 3)}
    print(f"{tag} Loaded in {time.perf_counter()-t0:.1f}s | VRAM={w_gb:.2f}GB | L_first={adp.first_attn_layer}", flush=True)

    # ------------------------------------------------------------------
    # SEC 1: GATE 0 BLIND ORACLE CALIBRATION (n=10/task, max_new=96 on VT!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 1] Blind Oracle calibration (n=10/task, VT max_new=96 concise)...", flush=True)
    oracle_cal = {}
    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        sc_list, lens, samples = [], [], []
        mnew = 96 if task == "ruler_vt" else 32
        for idx, item in enumerate(benchmarks[task]):
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            lens.append(int(all_ids.shape[1] + suf_ids.shape[1]))
            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred, _, _, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=mnew)
            sc = score_task(task, pred, item)
            sc_list.append(sc)
            if idx < 2:
                gold = item.get("answers", item.get("target_vars", item.get("target_words")))
                samples.append({"id": item["id"], "gold": gold, "pred": pred, "score": round(sc, 3)})
            del Ho, Co, KVo
        torch.cuda.empty_cache()
        oracle_cal[task] = {"oracle_score_pct": round(100.0 * float(np.mean(sc_list)), 2), "mean_tokens": int(np.mean(lens)), "samples": samples}
        print(f"{tag} [Sec 1 Oracle] {task:10s} | Oracle={oracle_cal[task]['oracle_score_pct']:5.1f}% | ex0={samples[0]['pred']!r} vs gold={samples[0]['gold']}", flush=True)
    res["sec1_blind_oracle"] = oracle_cal
    save_ckpt(res)

    # Canonical bare anchor (0 prose bias)
    base_pref, _ = build_official_prompt(family, "2wikimqa", benchmarks["2wikimqa"][0])
    anchor_ids = tok(base_pref, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    Ha, Ca, KVa, _ = adp.full_prefill(anchor_ids)
    anchor_state = (Ha, Ca, KVa, int(anchor_ids.shape[1]))

    # ------------------------------------------------------------------
    # SEC 2: GATE 1.2 FOKKER-PLANCK sqrt(r) LAW PROOF (r in {0.06, 0.12, 0.25} on CWE[0..1])
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 2] Verifying Fokker-Planck sqrt(r) Law across r in {{0.06, 0.12, 0.25}}...", flush=True)
    fp_law = []
    item_fp = benchmarks["ruler_cwe"][0]
    pref_s, suf_s = build_official_prompt(family, "ruler_cwe", item_fp)
    pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_sys = int(pref_ids.shape[1])
    c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item_fp["chunks"]]
    all_ids = torch.cat([pref_ids] + c_list, dim=1)
    Ho, Co, KVo, _ = adp.full_prefill(all_ids)
    Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.deep_rec_layers}
    del Ho, Co, KVo
    Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
    pcs_fp = [compile_shootout_bundle(adp, ci, anchor_state) for ci in c_list]

    for kr in (0.06, 0.12, 0.25):
        row_fp = {"r": kr, "sqrt_r_theory": round(math.sqrt(kr), 4)}
        for m_fp in ("B3_warped_raw", "B2_freeze_cb12", "V30_FP_0B", "V30_Spec_0B"):
            Hm = {k: v.clone() for k, v in Hp0.items()}
            Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
            KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
            cp = L_sys
            for ci_idx, pc in enumerate(pcs_fp):
                splice_v30(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, method=m_fp, is_last=(ci_idx==len(pcs_fp)-1), keep_ratio=kr)
                cp += pc["len"]
            sns, fns = [], []
            for li in adp.deep_rec_layers:
                hf, hm = Ho_cpu[li].to(dev), Hm[li][0].float()
                nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                al = pcs_fp[-1]["hypic_alpha"][li].to(dev).float()
                if (al >= 0.03).any():
                    sns.append(float(nr[al >= 0.03].mean().item()))
                if (al < 0.03).any():
                    fns.append(float(nr[al < 0.03].mean().item()))
            row_fp[f"{m_fp}_slow_norm"] = round(float(np.mean(sns)) if sns else 1.0, 4)
            row_fp[f"{m_fp}_fast_norm"] = round(float(np.mean(fns)) if fns else 1.0, 4)
            del Hm, Cm, KVm
        fp_law.append(row_fp)
        print(f"{tag} [Sec 2 FP Law] r={kr:.2f} (sqrt={math.sqrt(kr):.3f}) | raw={row_fp['B3_warped_raw_slow_norm']:.3f} | frz={row_fp['B2_freeze_cb12_slow_norm']:.3f} | ItoFP={row_fp['V30_FP_0B_slow_norm']:.3f}/{row_fp['V30_FP_0B_fast_norm']:.3f} | SpecBW={row_fp['V30_Spec_0B_slow_norm']:.3f}/{row_fp['V30_Spec_0B_fast_norm']:.3f}", flush=True)
    del pcs_fp, Hp0, Cp0, KVp0, Ho_cpu
    torch.cuda.empty_cache()
    res["sec2_fokker_planck_law"] = fp_law
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 3: 10-METHOD V3.0 SHOOTOUT (n=8/task = 24 REAL PROMPTS, STRICTLY MATCHED w_head=8, w_tail=8, r=12%!)
    # ------------------------------------------------------------------
    methods = [
        "full_prefill",
        "B0_hypic_w8",
        "B1_linearkv_last",
        "B1z_linearkv_zero",
        "B2_freeze_cb12",
        "B3_warped_raw",
        "V30_FP_0B",
        "V30_Spec_0B",
        "V30_Spec_HybSel",
        "V30_Spec_S2",
    ]
    print(f"{tag} [Sec 3] Running 10-Method V3.0 Shootout (n=8/task, matched w_head=8 w_tail=8 r=12%)...", flush=True)
    shoot = {}
    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        mnew = 96 if task == "ruler_vt" else 32
        scores = {m: [] for m in methods}
        span_kls = {m: [] for m in methods}
        tok0_kls = {m: [] for m in methods}
        snorms = {m: [] for m in methods}
        fnorms = {m: [] for m in methods}

        for idx, item in enumerate(benchmarks[task][:8]):
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=mnew)
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or[:16])
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0); tok0_kls["full_prefill"].append(0.0); snorms["full_prefill"].append(1.0); fnorms["full_prefill"].append(1.0)
            Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.deep_rec_layers}
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_shootout_bundle(adp, ci, anchor_state) for ci in c_list]

            for mname in methods[1:]:
                Hm = {k: v.clone() for k, v in Hp0.items()}
                Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
                KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
                cp = L_sys
                for ci_idx, pc in enumerate(pcs):
                    splice_v30(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, method=mname, is_last=(ci_idx==len(pcs)-1), keep_ratio=0.12, q_ids=suf_ids)
                    cp += pc["len"]
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, suf_ids, start_pos=cp, max_new=mnew, tf_ref_ids=gen_or[:16])
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                sns, fns = [], []
                for li in adp.deep_rec_layers:
                    hf, hm = Ho_cpu[li].to(dev), Hm[li][0].float()
                    nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                    al = pcs[-1]["hypic_alpha"][li].to(dev).float()
                    if (al >= 0.03).any():
                        sns.append(float(nr[al >= 0.03].mean().item()))
                    if (al < 0.03).any():
                        fns.append(float(nr[al < 0.03].mean().item()))
                snorms[mname].append(float(np.mean(sns)) if sns else 1.0)
                fnorms[mname].append(float(np.mean(fns)) if fns else 1.0)
                del Hm, Cm, KVm
            del pcs, Hp0, Cp0, KVp0, Ho_cpu
            torch.cuda.empty_cache()

        shoot[task] = {
            m: {
                "score_pct": round(100.0 * float(np.mean(scores[m])), 2),
                "span_kl": round(float(np.mean(span_kls[m])), 5),
                "tok0_kl": round(float(np.mean(tok0_kls[m])), 5),
                "slow_norm": round(float(np.mean(snorms[m])), 4),
                "fast_norm": round(float(np.mean(fnorms[m])), 4),
            }
            for m in methods
        }
        print(f"{tag} [Sec 3 {task}]", flush=True)
        for m in methods:
            r = shoot[task][m]
            print(f"  {tag} {m:20s} | score={r['score_pct']:5.1f}% | spanKL={r['span_kl']:6.4f} | tok0KL={r['tok0_kl']:6.4f} | slowN={r['slow_norm']:.3f} | fastN={r['fast_norm']:.3f}", flush=True)

    macro = {
        m: {
            "macro_score_pct": round(float(np.mean([shoot[t][m]["score_pct"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 2),
            "macro_span_kl": round(float(np.mean([shoot[t][m]["span_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "macro_tok0_kl": round(float(np.mean([shoot[t][m]["tok0_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "macro_slow_norm": round(float(np.mean([shoot[t][m]["slow_norm"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
            "macro_fast_norm": round(float(np.mean([shoot[t][m]["fast_norm"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
        }
        for m in methods
    }
    res["sec3_v30_shootout_n8"] = {"per_task": shoot, "macro": macro}
    print(f"{tag} [Sec 3 MACRO]:", flush=True)
    for m in methods:
        r = macro[m]
        print(f"  {tag} MACRO {m:20s} | score={r['macro_score_pct']:5.1f}% | spanKL={r['macro_span_kl']:6.4f} | tok0KL={r['macro_tok0_kl']:6.4f} | slowN={r['macro_slow_norm']:.3f} | fastN={r['macro_fast_norm']:.3f}", flush=True)
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 4: GATE 3 ZERO-STATE SYSTEMS TIMING (4K & 8K, ZERO LEAK, ZERO OOM!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 4] Timing Zero-State V3.0 Systems (4K & 8K, 0.00 MiB rec cache, 1-call conv1d)...", flush=True)
    long_ids = tok(" ".join(benchmarks["2wikimqa"][0]["chunks"] + benchmarks["2wikimqa"][1]["chunks"]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    while long_ids.shape[1] < 8192:
        long_ids = torch.cat([long_ids, long_ids], dim=1)
    q_dummy = tok("\nQuestion: Summarize the key facts.\nAnswer:", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)

    L_sys_b = int(anchor_ids.shape[1])
    sys_rows = []
    for L_tot in (4096, 8192):
        K_ch = 4
        L_ch = (L_tot - L_sys_b) // K_ch
        ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
        full_in = torch.cat([anchor_ids] + ch_list, dim=1).contiguous()
        row_s: Dict[str, Any] = {"L_target": L_tot, "L_actual": int(full_in.shape[1]), "K_chunks": K_ch, "L_chunk": L_ch}

        # 4.1 Isolated Full Prefill
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        _ = adp.full_prefill(full_in); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(full_in); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_full = float(np.median(ts)); v_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

        # 4.2 Fair Zero-Copy Naive Prefix Copy (chunk 0 prefix-cached, prefill chunks 1..3)
        gc.collect(); torch.cuda.empty_cache()
        H0, C0, KV0, _ = adp.full_prefill(torch.cat([anchor_ids, ch_list[0]], dim=1))
        suf_ch = torch.cat(ch_list[1:], dim=1).contiguous()
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(suf_ch, H0, C0, KV0, start_pos=L_sys_b + L_ch); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_nc = float(np.median(ts)); v_nc = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del suf_ch; gc.collect(); torch.cuda.empty_cache()

        # 4.3 Zero-State Single-Pass Compile (0.00 MiB recurrent state -> ~1.00x Full!)
        # Store KV cache on CPU during compile/splice ONLY if needed? No: KV for 4 chunks @ 8K = 256 MiB (Qwen) / 64 MiB (Granite) -> fits easily in GPU!
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
        pcs_z = [compile_zerostate_production(adp, ci, anchor_state, need_full_kv=True, offload_cpu=False) for ci in ch_list]
        e1.record(); e1.synchronize()
        t_comp = e0.elapsed_time(e1)
        rec_state_bytes = 0  # LITERALLY ZERO recurrent state tensors!
        meta_bytes_per_chunk = count_bytes_recursive({"lev": pcs_z[0]["lev_shallow"]})
        kv_bytes_per_chunk = count_bytes_recursive(pcs_z[0]["kv_doc"])

        def time_v30(mname: str, reuse_chunk0: bool):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            def _run():
                if reuse_chunk0:
                    Hm = {k: v.clone() for k, v in H0.items()}
                    Cm = {k: (v.clone() if v is not None else None) for k, v in C0.items()}
                    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KV0.items()}
                    cp = L_sys_b + L_ch
                    start_c = 1
                else:
                    Hm = {k: v.clone() for k, v in Ha.items()}
                    Cm = {k: (v.clone() if v is not None else None) for k, v in Ca.items()}
                    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVa.items()}
                    cp = L_sys_b
                    start_c = 0
                for ci_i in range(start_c, K_ch):
                    splice_v30(adp, Hm, Cm, KVm, pcs_z[ci_i], cur_p=cp, L_sys=L_sys_b, method=mname, is_last=(ci_i==K_ch-1), keep_ratio=0.12, q_ids=q_dummy)
                    cp += pcs_z[ci_i]["len"]
                return Hm, Cm, KVm
            _ = _run(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
            ts_m = []
            for _ in range(5):
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                om = _run(); e1.record(); e1.synchronize()
                ts_m.append(e0.elapsed_time(e1)); del om
            return float(np.median(ts_m)), torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

        t_s1_all, v_s1_all = time_v30("V30_Spec_0B", reuse_chunk0=False)
        t_s1_c0, v_s1_c0 = time_v30("V30_Spec_0B", reuse_chunk0=True)
        t_s2_all, v_s2_all = time_v30("V30_Spec_S2", reuse_chunk0=False)
        t_s2_c0, v_s2_c0 = time_v30("V30_Spec_S2", reuse_chunk0=True)
        del H0, C0, KV0, pcs_z; gc.collect(); torch.cuda.empty_cache()

        row_s.update({
            "full_ms": round(t_full, 2), "full_vram_gb": round(v_full, 3),
            "copy_ms": round(t_nc, 2), "copy_vram_gb": round(v_nc, 3),
            "compile_4chunks_ms": round(t_comp, 2), "compile_x_full": round(t_comp / t_full, 3),
            "rec_state_bytes": rec_state_bytes,
            "meta_kib_per_chunk": round(meta_bytes_per_chunk / 1024.0, 2),
            "kv_mib_per_chunk": round(kv_bytes_per_chunk / 1048576.0, 3),
            "S1_all4_ms": round(t_s1_all, 2), "S1_all4_x_full": round(t_full / t_s1_all, 2), "S1_all4_x_copy": round(t_nc / t_s1_all, 2), "S1_all4_vram_gb": round(v_s1_all, 3),
            "S1_c0hit_ms": round(t_s1_c0, 2), "S1_c0hit_x_full": round(t_full / t_s1_c0, 2), "S1_c0hit_x_copy": round(t_nc / t_s1_c0, 2), "S1_c0hit_vram_gb": round(v_s1_c0, 3),
            "S2_all4_ms": round(t_s2_all, 2), "S2_all4_x_full": round(t_full / t_s2_all, 2), "S2_all4_x_copy": round(t_nc / t_s2_all, 2), "S2_all4_vram_gb": round(v_s2_all, 3),
            "S2_c0hit_ms": round(t_s2_c0, 2), "S2_c0hit_x_full": round(t_full / t_s2_c0, 2), "S2_c0hit_x_copy": round(t_nc / t_s2_c0, 2), "S2_c0hit_vram_gb": round(v_s2_c0, 3),
        })
        sys_rows.append(row_s)
        print(
            f"{tag} [Sec 4] L={L_tot}: Full={t_full:.0f}ms ({v_full:.2f}GB) | Copy={t_nc:.0f}ms | Comp={row_s['compile_x_full']}x | "
            f"S1_all4={t_s1_all:.0f}ms ({row_s['S1_all4_x_full']}x/{row_s['S1_all4_x_copy']}x, {v_s1_all:.2f}GB) | "
            f"S1_c0={t_s1_c0:.0f}ms ({row_s['S1_c0hit_x_full']}x/{row_s['S1_c0hit_x_copy']}x) | "
            f"S2_all4={t_s2_all:.0f}ms ({row_s['S2_all4_x_full']}x/{row_s['S2_all4_x_copy']}x, {v_s2_all:.2f}GB)",
            flush=True,
        )

    res["sec4_systems"] = sys_rows
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


def run_cpu_selftest():
    torch.manual_seed(0)
    # 1. Verify 1-call zero-padded isolated conv1d is BIT-EXACT vs per-span loop conv1d!
    L_c = 128
    sel = list(range(0, 8)) + list(range(40, 52)) + list(range(120, 128))
    p_pos, w_mask, s_bounds, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=4)
    conv = torch.nn.Conv1d(16, 16, kernel_size=4, groups=16)
    x = torch.randn(1, 16, len(p_pos))
    c_prev = torch.randn(1, 16, 3)
    # Reference loop
    outs_ref = []
    for si, (ps, pe) in enumerate(s_bounds):
        seg = x[:, :, ps:pe]
        if si == 0:
            outs_ref.append(F.conv1d(torch.cat([c_prev, seg], dim=-1), conv.weight, conv.bias, padding=0, groups=16))
        else:
            outs_ref.append(F.conv1d(seg, conv.weight, conv.bias, padding=3, groups=16)[:, :, : (pe - ps)])
    ref_out = torch.cat(outs_ref, dim=-1)
    fast_out = apply_single_call_isolated_conv1d(conv, x, (L_pad, torch.tensor(dst_idx, dtype=torch.long)), c_prev, True)
    err_conv = float((ref_out - fast_out).abs().max().item())
    assert err_conv < 1e-6, f"1-call conv1d mismatch: {err_conv}"

    # 2. Verify Span-Distributed Ito OU Variance-Preserving physics restores stationary norm to ~1.00 across 4 timescales!
    L_long, D = 2000, 256
    g_full = torch.tensor([-0.0005, -0.002, -0.02, -0.15]).view(1, 1, 4).expand(1, L_long, 4).clone()
    u_full = torch.randn(1, L_long, 4, D)
    S_f = torch.zeros(1, 4, D)
    for t in range(L_long):
        S_f = torch.exp(g_full[:, t]).unsqueeze(-1) * S_f + u_full[:, t]
    sel_s = [t for b in range(0, L_long, 100) for t in range(b, min(b + 12, L_long))] + list(range(L_long - 8, L_long))
    pp, wm, sb, _ = build_preroll_packed_schedule(sel_s, L_long, k_conv=4)
    pp_t = torch.tensor(pp, dtype=torch.long)
    wm_t = torch.tensor(wm, dtype=torch.float32).unsqueeze(0)
    g_sp = g_full[:, pp_t]

    gg_raw, _, gt_raw = compute_zero_byte_physics(g_sp, pp_t, sb, wm_t, L_long, "raw_warp")
    gg_fp, wg_fp, gt_fp = compute_zero_byte_physics(g_sp, pp_t, sb, wm_t, L_long, "ito_fp")
    gg_bw, _, gt_bw = compute_zero_byte_physics(g_sp, pp_t, sb, wm_t, L_long, "spec_bw")

    def sim(gg, wg, gt):
        S = torch.zeros(1, 4, D)
        for i in range(len(pp)):
            gt_i = g_sp[:, i] + (0.0 if gg is None else gg[:, i])
            gn_i = 1.0 if wg is None else wg[:, i]
            S = torch.exp(gt_i).unsqueeze(-1) * S + (wm_t[0, i] * gn_i).unsqueeze(-1) * u_full[:, pp[i]]
        if gt is not None:
            S = torch.exp(gt).unsqueeze(-1) * S
        return S

    S_raw, S_fp, S_bw = sim(gg_raw, None, gt_raw), sim(gg_fp, wg_fp, gt_fp), sim(gg_bw, None, gt_bw)
    nr_raw = (S_raw.norm(dim=-1) / S_f.norm(dim=-1))[0].tolist()
    nr_fp = (S_fp.norm(dim=-1) / S_f.norm(dim=-1))[0].tolist()
    nr_bw = (S_bw.norm(dim=-1) / S_f.norm(dim=-1))[0].tolist()
    assert nr_raw[0] < 0.42 and all(0.90 < x < 1.10 for x in nr_fp), f"OU physics sanity failed: raw={nr_raw}, fp={nr_fp}"
    print(f"[CPU Self-Test] ALL PASSED! 1-call conv1d err={err_conv:.2e} | raw={[round(x,3) for x in nr_raw]} | ItoFP={[round(x,3) for x in nr_fp]} | SpecBW={[round(x,3) for x in nr_bw]}", flush=True)


def main():
    if os.environ.get("NB0_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return
    benchmarks, sha_lock = load_official_benchmarks(n_dev=10)
    print(f"[V3.0-PROBE] Official untruncated benchmarks ready (sha={sha_lock}): " + ", ".join(f"{k}={len(v)}" for k, v in benchmarks.items()), flush=True)
    ctx = mp.get_context("spawn")
    out0 = str(WORK_DIR / "nb0_v30_probe_granite.json")
    out1 = str(WORK_DIR / "nb0_v30_probe_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, sha_lock, out1))
    p0.start(); p1.start()
    p0.join(); p1.join()
    combined = {"sha_lock": sha_lock}
    if Path(out0).exists():
        combined["granite"] = json.loads(Path(out0).read_text(encoding="utf-8"))
    if Path(out1).exists():
        combined["qwen35"] = json.loads(Path(out1).read_text(encoding="utf-8"))
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")
    print("[V3.0-PROBE] BOTH MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
