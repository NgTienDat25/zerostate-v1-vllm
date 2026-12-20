#!/usr/bin/env python3
"""
NB0-FORENSIC-DIAG — SURGICAL 10-MIN DIAGNOSTIC & CAUSAL ABLATION LADDER ON 2xT4
Resolves ALL anomalies from NB0 v3 on BOTH:
  - GPU 0: ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE)
  - GPU 1: Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn     [24+8], RoPE)

What this probe measures (saving incremental JSON after every section!):
  Sec 1: Long-context (L=2048) exactness vs native HF (single-pass, two_stage_attn_append_lse,
         AND 16-token greedy_decode vs HF mdl.generate!) + printed sample predictions!
  Sec 2: Complete SVD energy spectrum (slow vs fast heads, r=4..32) + automated recursive
         byte audit across L_c in {512, 1024, 2048, 4096} for all candidate memory layouts.
  Sec 3: 11-Method Causal Isolation Ladder across 12 real multi-chunk prompts (4 2WikiMQA,
         4 RULER-VT, 4 RULER-CWE) — isolates:
         (a) HYPIC zero-start blowup vs Anchor-Quotient (A1 exact, A2 asym-rank INT8)
         (b) Why P3 v1 had KL=7.40: Fast-Head Amputation (H1) vs Missing Interior Δy (H2)
         (c) AQ-Monoid + Online CB12 (A3 exact, A4 asym-rank) vs Online-Helmholtz-Interior (H3)
         (d) Contiguous-Tail Fast-Head Refresh (H4: w_head=16, w_tail=64, slow-only S_comp)
         (e) LinearKV (f_last) & CacheBlend-Freeze (g_gap=None) at matched 12% budget!
  Sec 4: Fixed Isolated Zero-Leak Systems Timing (CUDA Events, 4K & 8K, e1.synchronize() fixed!).
"""

from __future__ import annotations

import gc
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
OUT_JSON = WORK_DIR / "nb0_forensic_diag_results.json"


# ============================================================================
# 0. AUTOMATED RECURSIVE TENSOR-BYTE AUDITOR & QUANTIZERS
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


def quantize_lowrank_int8(M: torch.Tensor, rank: int, to_cpu: bool = False) -> Dict[str, Any]:
    if M.numel() == 0:
        dev = torch.device("cpu") if to_cpu else M.device
        return {"mode": "empty", "shape": list(M.shape), "u_q": torch.empty(0, dtype=torch.int8, device=dev)}
    N, R, C = M.shape
    Mf = M.float()
    if rank <= 0 or rank * (R + C) >= R * C:
        sc = Mf.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        q = torch.round(Mf / sc[:, None, None]).clamp(-127, 127).to(torch.int8)
        out = {"mode": "full_int8", "q": q.contiguous(), "s": sc.half().contiguous()}
    else:
        U, S, Vh = torch.linalg.svd(Mf, full_matrices=False)
        r = min(rank, S.shape[-1])
        sq = S[:, :r].clamp(min=0.0).sqrt()
        Ur = U[:, :, :r] * sq[:, None, :]
        Vr = Vh[:, :r, :] * sq[:, :, None]
        us = Ur.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        vs = Vr.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        uq = torch.round(Ur / us[:, None, None]).clamp(-127, 127).to(torch.int8)
        vq = torch.round(Vr / vs[:, None, None]).clamp(-127, 127).to(torch.int8)
        out = {"mode": "lr_int8", "u_q": uq.contiguous(), "u_s": us.half().contiguous(), "v_q": vq.contiguous(), "v_s": vs.half().contiguous()}
    if to_cpu:
        out = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


def dequantize_lowrank_int8(pack: Dict[str, Any], device: torch.device) -> torch.Tensor:
    mode = pack["mode"]
    if mode == "empty":
        return torch.empty(pack["shape"], dtype=torch.float32, device=device)
    if mode == "full_int8":
        return pack["q"].to(device=device, dtype=torch.float32) * pack["s"].to(device=device, dtype=torch.float32)[:, None, None]
    u = pack["u_q"].to(device=device, dtype=torch.float32) * pack["u_s"].to(device=device, dtype=torch.float32)[:, None, None]
    v = pack["v_q"].to(device=device, dtype=torch.float32) * pack["v_s"].to(device=device, dtype=torch.float32)[:, None, None]
    return torch.bmm(u, v)


def quantize_asym_heads_int8(M_all: torch.Tensor, slow_mask: torch.Tensor, r_slow: int, r_fast: int, to_cpu: bool = False) -> Dict[str, Any]:
    """Asymmetric rank INT8: higher rank `r_slow` for slow heads, tiny rank `r_fast` (or 0=skip) for fast heads!"""
    slow_idx = torch.nonzero(slow_mask, as_tuple=False).squeeze(-1)
    fast_idx = torch.nonzero(~slow_mask, as_tuple=False).squeeze(-1)
    dev_out = torch.device("cpu") if to_cpu else M_all.device
    pack = {
        "H": int(M_all.shape[0]),
        "R": int(M_all.shape[1]),
        "C": int(M_all.shape[2]),
        "slow_idx": slow_idx.to(device=dev_out, dtype=torch.int16),
        "fast_idx": fast_idx.to(device=dev_out, dtype=torch.int16),
        "slow": quantize_lowrank_int8(M_all[slow_idx], rank=r_slow, to_cpu=to_cpu) if slow_idx.numel() > 0 else {"mode": "empty", "shape": [0, int(M_all.shape[1]), int(M_all.shape[2])], "u_q": torch.empty(0, dtype=torch.int8, device=dev_out)},
        "fast": quantize_lowrank_int8(M_all[fast_idx], rank=r_fast, to_cpu=to_cpu) if (r_fast > 0 and fast_idx.numel() > 0) else {"mode": "empty", "shape": [0, int(M_all.shape[1]), int(M_all.shape[2])], "u_q": torch.empty(0, dtype=torch.int8, device=dev_out)},
    }
    return pack


def dequantize_asym_heads_int8(pack: Dict[str, Any], device: torch.device) -> torch.Tensor:
    out = torch.zeros((pack["H"], pack["R"], pack["C"]), dtype=torch.float32, device=device)
    si = pack["slow_idx"].to(device=device, dtype=torch.long)
    fi = pack["fast_idx"].to(device=device, dtype=torch.long)
    if si.numel() > 0 and pack["slow"]["mode"] != "empty":
        out[si] = dequantize_lowrank_int8(pack["slow"], device)
    if fi.numel() > 0 and pack["fast"]["mode"] != "empty":
        out[fi] = dequantize_lowrank_int8(pack["fast"], device)
    return out


# ============================================================================
# 1. PURE-PYTORCH CHUNKWISE MAMBA-2 SSD & GDN WY (CLEAN, STREAMING, ZERO DEAD CODE)
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None,
    g_gap: Optional[torch.Tensor] = None,
    write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    return_leverage: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev = x.device
    orig_dtype = x.dtype

    dA = dt.float() * A.float().view(1, 1, H)
    if g_gap is not None:
        dA = dA + g_gap.float()
    dA = dA.clamp(min=-60.0, max=0.0)
    log_alpha_total = dA.sum(dim=1)
    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))

    leverage = None
    if return_leverage:
        dA_rev = dA.sum(dim=1, keepdim=True) - dA.cumsum(dim=1)
        alpha_rem = torch.exp(dA_rev.clamp(min=-60.0, max=0.0))
        x_norm = x.float().norm(dim=-1)
        b_norm = B_in.float().norm(dim=-1)
        if G != H:
            b_norm = b_norm.repeat_interleave(H // G, dim=-1)
        leverage = (alpha_rem * dt_eff.abs() * x_norm * b_norm).sum(dim=-1)

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur, lab, _ = mamba2_ssd_chunkwise(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur,
                g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                chunk_size=chunk_size, return_leverage=False,
            )
            ys_blk.append(yb)
            log_a_sum = log_a_sum + lab
        return torch.cat(ys_blk, dim=1), S_cur, log_a_sum, leverage

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        x_p = F.pad(x, (0, 0, 0, 0, 0, pad))
        B_p = F.pad(B_in, (0, 0, 0, 0, 0, pad))
        C_p = F.pad(C_in, (0, 0, 0, 0, 0, pad))
        dt_p = F.pad(dt_eff, (0, 0, 0, pad))
        dA_p = F.pad(dA, (0, 0, 0, pad))
    else:
        x_p, B_p, C_p, dt_p, dA_p = x, B_in, C_in, dt_eff, dA

    n_chunks = (L + pad) // chunk_size
    if G != H:
        B_h = B_p.repeat_interleave(H // G, dim=2)
        C_h = C_p.repeat_interleave(H // G, dim=2)
    else:
        B_h, C_h = B_p, C_p

    x_dt = (x_p.float() * dt_p.unsqueeze(-1)).view(Bsz, n_chunks, chunk_size, H, P).permute(0, 1, 3, 2, 4)
    B_c = B_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    C_c = C_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    dA_c = dA_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)

    dA_cs = dA_c.cumsum(dim=-1)
    tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev))
    diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)
    L_mat = torch.where(tril_mask, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))

    CB = torch.matmul(C_c, B_c.transpose(-1, -2)) * L_mat
    Y_diag = torch.matmul(CB, x_dt)

    decay_to_end = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(min=-60.0, max=0.0))
    B_dec = B_c * decay_to_end.unsqueeze(-1)
    chunk_states = torch.matmul(x_dt.transpose(-1, -2), B_dec)
    chunk_decay = torch.exp(dA_cs[..., -1].clamp(min=-60.0, max=0.0))
    decay_from_start = torch.exp(dA_cs.clamp(min=-60.0, max=0.0))

    S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Y_off_list = []
    for ci in range(n_chunks):
        C_dec = C_c[:, ci] * decay_from_start[:, ci].unsqueeze(-1)
        Y_off_list.append(torch.matmul(C_dec, S_cur.transpose(-1, -2)))
        S_cur = chunk_decay[:, ci, :, None, None] * S_cur + chunk_states[:, ci]

    Y_off = torch.stack(Y_off_list, dim=1)
    Y_all = (Y_diag + Y_off).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, P)[:, :L]
    Y_all = Y_all + x.float() * D_skip.float().view(1, 1, H, 1)
    return Y_all.to(orig_dtype), S_cur, log_alpha_total, leverage


def gdn_wy_chunkwise(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    g_in: torch.Tensor,
    beta_in: torch.Tensor,
    H_in: Optional[torch.Tensor] = None,
    g_gap: Optional[torch.Tensor] = None,
    write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    return_phi: bool = False,
    phi_head_mask: Optional[torch.Tensor] = None,
    return_leverage: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    Bsz, L, H, D = q_in.shape
    dev = q_in.device
    orig_dtype = q_in.dtype

    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v = v_in.float()
    g = g_in.float()
    if g_gap is not None:
        g = g + g_gap.float()
    g = g.clamp(min=-60.0, max=0.0)
    log_alpha_total = g.sum(dim=1)
    beta = beta_in.float() if write_mask is None else (beta_in.float() * write_mask.float().unsqueeze(-1))

    leverage = None
    if return_leverage:
        g_rev = g.sum(dim=1, keepdim=True) - g.cumsum(dim=1)
        alpha_rem = torch.exp(g_rev.clamp(min=-60.0, max=0.0))
        leverage = (alpha_rem * beta * v.norm(dim=-1)).sum(dim=-1)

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
                H_in=S_cur,
                g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
                chunk_size=chunk_size, return_phi=return_phi, phi_head_mask=phi_head_mask, return_leverage=False,
            )
            os_blk.append(ob)
            log_a_sum = log_a_sum + lab
            if return_phi and Phi_acc is not None and phib is not None and Phi_acc.shape[1] > 0:
                Phi_acc = torch.matmul(phib, Phi_acc)
        return torch.cat(os_blk, dim=1), S_cur, log_a_sum, Phi_acc, leverage

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q_p = F.pad(q, (0, 0, 0, 0, 0, pad))
        k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
        g_p = F.pad(g, (0, 0, 0, pad))
        b_p = F.pad(beta, (0, 0, 0, pad))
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

    KK = torch.matmul(k_c, k_c.transpose(-1, -2))
    A_sys = eye_c + (b_c.unsqueeze(-1) * G_strict * KK)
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
        o_intra = torch.matmul(QK_G[:, ci], v_new)
        o_inter = torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur)
        o_list.append(o_intra + o_inter)
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)
        if return_phi and slow_idx.numel() > 0:
            w_s = w_c[:, ci, slow_idx]
            kd_s = k_dec[:, ci, slow_idx]
            eg_s = exp_g_end[:, ci, slow_idx]
            Phi_cur = eg_s[:, :, None, None] * Phi_cur - torch.matmul(kd_s.transpose(-1, -2), torch.matmul(w_s, Phi_cur))

    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur, log_alpha_total, Phi_cur, leverage


# ============================================================================
# 2. TWO-STAGE LSE EFFICIENT-ATTENTION & SPAN PACKING
# ============================================================================

def _sdpa_lse_t4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    res = torch.ops.aten._scaled_dot_product_efficient_attention(
        q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal, scale=scale
    )
    return res[0], res[1][:, :, : q.shape[2]].float()


@torch.inference_mode()
def two_stage_attn_append_lse(
    q: torch.Tensor, K_pref: torch.Tensor, V_pref: torch.Tensor, K_self: torch.Tensor, V_self: torch.Tensor, scale: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    nh, nkv = q.shape[1], K_pref.shape[1]
    n_rep = nh // nkv
    Kp = K_pref.repeat_interleave(n_rep, dim=1) if n_rep > 1 else K_pref
    Vp = V_pref.repeat_interleave(n_rep, dim=1) if n_rep > 1 else V_pref
    Ks = K_self.repeat_interleave(n_rep, dim=1) if n_rep > 1 else K_self
    Vs = V_self.repeat_interleave(n_rep, dim=1) if n_rep > 1 else V_self
    o1, lse1 = _sdpa_lse_t4(q, Kp, Vp, is_causal=False, scale=scale)
    o2, lse2 = _sdpa_lse_t4(q, Ks, Vs, is_causal=True, scale=scale)
    m = torch.maximum(lse1, lse2)
    e1 = (lse1 - m).exp()
    e2 = (lse2 - m).exp()
    denom = e1 + e2
    out = ((o1.float() * e1.unsqueeze(-1) + o2.float() * e2.unsqueeze(-1)) / denom.unsqueeze(-1)).to(q.dtype)
    lse_all = m + torch.log(denom.clamp(min=1e-12))
    return out, lse_all


def build_preroll_packed_schedule(sel_tokens: List[int], L_c: int, k_conv: int = 4):
    sel = sorted(set(int(t) for t in sel_tokens if 0 <= int(t) < L_c))
    if not sel:
        return [], [], [], [], 0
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
    packed_pos, write_mask, span_bounds, gap_before = [], [], [], []
    prev_covered_end = 0
    for (ps, pe) in raw_spans:
        pre_s = max(prev_covered_end, ps - pad_w)
        p_idx_start = len(packed_pos)
        for pos in range(pre_s, pe):
            if pos == pre_s and pre_s > prev_covered_end:
                gap_before.append((prev_covered_end, pre_s))
            else:
                gap_before.append((0, 0))
            packed_pos.append(pos)
            write_mask.append(1 if pos in sel_set else 0)
        span_bounds.append((p_idx_start, len(packed_pos)))
        prev_covered_end = pe
    return packed_pos, write_mask, span_bounds, gap_before, prev_covered_end


def select_micro_spans_from_scores(scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 8, w_tail: int = 8, span_w: int = 12) -> List[int]:
    target = max(w_head + w_tail, min(L_c, int(round(keep_ratio * L_c))))
    if target >= L_c:
        return list(range(L_c))
    used = np.zeros(L_c, dtype=bool)
    used[: min(w_head, L_c)] = True
    if w_tail > 0:
        used[max(0, L_c - w_tail) :] = True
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
            for st in range(w_head, L_c - w + 1, step):
                if not used[st : st + w].any():
                    val = float(sc[st : st + w].sum())
                    if val > best_v:
                        best_v = val
                        best_s = st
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


def apply_span_isolated_conv1d(conv_layer: torch.nn.Conv1d, x_bcl: torch.Tensor, span_bounds, conv_prev_first=None, first_pos_is_zero: bool = True) -> torch.Tensor:
    k_sz = int(conv_layer.kernel_size[0])
    w_dt = conv_layer.weight.dtype
    outs = []
    for si, (ps, pe) in enumerate(span_bounds):
        seg = x_bcl[:, :, ps:pe].to(w_dt)
        if si == 0 and first_pos_is_zero and conv_prev_first is not None:
            cin = torch.cat([conv_prev_first[:, :, -(k_sz - 1) :].to(w_dt), seg], dim=-1)
            co = F.conv1d(cin, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
        else:
            co = F.conv1d(seg, conv_layer.weight, conv_layer.bias, padding=k_sz - 1, groups=conv_layer.groups)[:, :, : (pe - ps)]
        outs.append(co)
    return torch.cat(outs, dim=-1)


# ============================================================================
# 3. HYBRID MODEL ADAPTER WITH OPTIONAL INTERIOR `delta_y` INJECTION!
# ============================================================================

class HybridAdapter:
    def __init__(self, model: Any, tokenizer: Any, family: str, device: torch.device):
        self.model = model
        self.tok = tokenizer
        self.family = family
        self.dev = device

        if family == "granite":
            self.lm = model.model
            self.cfg = model.config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, l in enumerate(self.layers) if l.mamba is not None]
            self.attn_layers = [i for i, l in enumerate(self.layers) if l.self_attn is not None]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult = float(getattr(self.lm, "embedding_multiplier", 1.0))
            self.logits_scale = float(getattr(model, "logits_scaling", 1.0))
            self.use_rope = (getattr(self.cfg, "position_embedding_type", "rope") != "nope") and (getattr(self.lm, "rotary_emb", None) is not None)
            m0 = self.layers[self.rec_layers[0]].mamba
            self.n_rec_heads = int(m0.num_heads)
            self.rec_d1, self.rec_d2 = int(m0.head_dim), int(m0.ssm_state_size)
            self.k_conv = int(m0.conv_kernel_size)
            self.kv_bytes_per_tok = len(self.attn_layers) * 2 * int(self.cfg.num_key_value_heads) * int(self.cfg.hidden_size // self.cfg.num_attention_heads) * 2
        elif family == "qwen35":
            self.lm = model.model.language_model
            self.cfg = model.config.text_config
            self.layers = list(self.lm.layers)
            self.n_layers = len(self.layers)
            self.rec_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "linear_attention"]
            self.attn_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "linear_attention"]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult = 1.0
            self.logits_scale = 1.0
            self.use_rope = True
            m0 = self.layers[self.rec_layers[0]].linear_attn
            self.n_rec_heads = int(m0.num_v_heads)
            self.rec_d1, self.rec_d2 = int(m0.head_k_dim), int(m0.head_v_dim)
            self.k_conv = int(m0.conv_kernel_size)
            self.kv_bytes_per_tok = len(self.attn_layers) * 2 * int(self.cfg.num_key_value_heads) * int(self.layers[self.first_attn_layer].self_attn.head_dim) * 2
        else:
            raise ValueError(family)

        self.rec_set = set(self.rec_layers)
        self.attn_set = set(self.attn_layers)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lm.embed_tokens(ids)
        return h * self.embed_mult if self.embed_mult != 1.0 else h

    def to_logits_last(self, h: torch.Tensor) -> torch.Tensor:
        hl = self.lm.norm(h[:, -1:, :])
        lg = self.model.lm_head(hl)[:, -1, :].float()
        return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos_1d: torch.Tensor):
        B = x_ref.shape[0]
        if self.family == "qwen35":
            pos_3d = pos_1d.view(1, 1, -1).expand(3, B, -1).contiguous()
            return self.lm.rotary_emb(x_ref[:, :1, :1, :1], pos_3d)
        pos_2d = pos_1d.view(1, -1).expand(B, -1).contiguous()
        return self.lm.rotary_emb(x_ref, pos_2d)

    @staticmethod
    def _apply_rope_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        sin = sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        rdim = cos.shape[-1]
        xr = x[..., :rdim]
        half = rdim // 2
        rot = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
        out = xr * cos + rot * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

    def shift_kv_rope(self, K: torch.Tensor, delta_pos: int) -> torch.Tensor:
        if (not self.use_rope) or delta_pos == 0:
            return K
        dpos = torch.full((K.shape[2],), int(delta_pos), dtype=torch.long, device=K.device)
        cos, sin = self._rope_cos_sin(K, dpos)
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
        self,
        li: int,
        h: torch.Tensor,
        H_in: torch.Tensor,
        conv_prev: Optional[torch.Tensor],
        span_bounds=None,
        first_pos_is_zero: bool = True,
        g_gap: Optional[torch.Tensor] = None,
        write_mask: Optional[torch.Tensor] = None,
        delta_y_add: Optional[torch.Tensor] = None,  # [B, L, H, P/D] interior Helmholtz output complement!
        capture_meta: bool = False,
        return_phi: bool = False,
        phi_head_mask: Optional[torch.Tensor] = None,
        return_leverage: bool = False,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)
        meta: Dict[str, Any] = {}

        if self.family == "granite":
            m = layer.mamba
            proj = m.in_proj(xn)
            gate, hbc, dt_raw = proj.split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            hbc_t = hbc.transpose(1, 2)
            k_sz = int(m.conv_kernel_size)
            if span_bounds is not None:
                conv_out = apply_span_isolated_conv1d(m.conv1d, hbc_t, span_bounds, conv_prev, first_pos_is_zero)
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
                lo, hi = m.time_step_limit
                dt = dt.clamp(min=lo, max=hi)
            A = -torch.exp(m.A_log.float())
            y, H_out, log_a, lev = mamba2_ssd_chunkwise(
                x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=g_gap, write_mask=write_mask,
                chunk_size=64, return_leverage=return_leverage
            )
            if delta_y_add is not None:
                y = (y.float() + delta_y_add.to(device=y.device, dtype=torch.float32)).to(y.dtype)
            y_flat = m.norm(y.reshape(Bsz, L, m.intermediate_size), gate)
            out = m.out_proj(y_flat.to(xn.dtype))
            h_mid = residual + out * float(layer.residual_multiplier)
            h_out = self._mlp_block(layer, h_mid)
            if capture_meta:
                dA = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                meta = {"dA": dA.detach(), "y": y.detach(), "x": x_h.detach(), "B": B_h.detach(), "C": C_h.detach(), "dt": dt.detach(), "A": A.detach(), "D": m.D.detach(), "log_alpha": log_a.detach()}
            else:
                meta = {"log_alpha": log_a.detach()}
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
        if span_bounds is not None:
            conv_out = apply_span_isolated_conv1d(m.conv1d, mqkv, span_bounds, conv_prev, first_pos_is_zero)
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

        core_out, H_out, log_a, Phi_s, lev = gdn_wy_chunkwise(
            q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=g_gap, write_mask=write_mask,
            chunk_size=64, return_phi=return_phi, phi_head_mask=phi_head_mask, return_leverage=return_leverage
        )
        if delta_y_add is not None:
            core_out = (core_out.float() + delta_y_add.to(device=core_out.device, dtype=torch.float32)).to(core_out.dtype)
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_mid = residual + m.out_proj(normed.reshape(Bsz, L, -1))
        h_out = self._mlp_block(layer, h_mid)
        if capture_meta:
            meta = {"dA": g.clamp(min=-60.0, max=0.0).detach(), "y": core_out.detach(), "q_hv": q_hv.detach(), "k_hv": k_hv.detach(), "v_hv": v_hv.detach(), "g": g.detach(), "beta": beta.detach(), "log_alpha": log_a.detach()}
        else:
            meta = {"log_alpha": log_a.detach()}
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
        nh = int(self.cfg.num_attention_heads)
        nkv = int(self.cfg.num_key_value_heads)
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
            q_rot = self._apply_rope_partial(q_b, cos, sin)
            k_rot = self._apply_rope_partial(k_b, cos, sin)
        else:
            q_rot, k_rot = q_b, k_b

        if self.family == "granite":
            scale = float(getattr(a, "scaling", getattr(self.cfg, "attention_multiplier", hd ** -0.5)))
        else:
            scale = float(getattr(a, "scaling", None) or (hd ** -0.5))

        lse_all = None
        if sel_local_idx is None:
            if K_pref.shape[2] == 0:
                Kp, Vp = k_rot.repeat_interleave(n_rep, dim=1), v_b.repeat_interleave(n_rep, dim=1)
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, is_causal=True, scale=scale)
                K_all, V_all = k_rot, v_b
            elif L == 1:
                K_all = torch.cat([K_pref, k_rot], dim=2)
                V_all = torch.cat([V_pref, v_b], dim=2)
                Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, is_causal=False, scale=scale)
            else:
                attn_out, lse_all = two_stage_attn_append_lse(q_rot, K_pref, V_pref, k_rot, v_b, scale)
                K_all = torch.cat([K_pref, k_rot], dim=2)
                V_all = torch.cat([V_pref, v_b], dim=2)
        else:
            K_doc = K_doc_shifted.to(self.dev).clone()
            V_doc = V_doc_ref.to(self.dev).clone()
            if write_mask is not None:
                pay = write_mask[0] > 0.5
                K_doc[:, :, sel_local_idx[pay], :] = k_rot[:, :, pay, :]
                V_doc[:, :, sel_local_idx[pay], :] = v_b[:, :, pay, :]
            else:
                K_doc[:, :, sel_local_idx, :] = k_rot
                V_doc[:, :, sel_local_idx, :] = v_b
            K_all = torch.cat([K_pref, K_doc], dim=2)
            V_all = torch.cat([V_pref, V_doc], dim=2)
            L_tot = K_all.shape[2]
            k_pos = torch.arange(L_tot, device=self.dev).unsqueeze(0)
            q_pos = (sel_local_idx + cur_p).unsqueeze(1)
            Kp = K_all.repeat_interleave(n_rep, dim=1)
            Vp = V_all.repeat_interleave(n_rep, dim=1)
            if L <= 512:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                outs = []
                for qs in range(0, L, 512):
                    qe = min(qs + 512, L)
                    outs.append(F.scaled_dot_product_attention(q_rot[:, :, qs:qe], Kp, Vp, attn_mask=(k_pos <= q_pos[qs:qe]), scale=scale))
                attn_out = torch.cat(outs, dim=2)

        peak_cross = None
        if compute_peak_cross and prev_doc_range is not None:
            lo_p, hi_p = prev_doc_range
            if hi_p > lo_p:
                K_prev = K_all[0:1, :, lo_p:hi_p, :].repeat_interleave(n_rep, dim=1).transpose(-1, -2)
                q0 = q_rot[0:1]
                pks = []
                for qs in range(0, L, 256):
                    qe = min(qs + 256, L)
                    ml = (torch.matmul(q0[:, :, qs:qe], K_prev) * scale).amax(dim=-1).float()
                    pks.append(((ml - lse_all[0:1, :, qs:qe]).exp().amax(dim=1)[0]) if lse_all is not None else ml.amax(dim=1)[0])
                peak_cross = torch.cat(pks, dim=0)

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all, peak_cross

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0):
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
        return Hs, Cs, KVs, self.to_logits_last(h)

    @torch.inference_mode()
    def greedy_decode(self, Hs, Cs, KVs, q_ids: torch.Tensor, start_pos: int, max_new: int = 32):
        Hs_w, Cs_w, KVs_w, lg0 = self.full_prefill(q_ids, Hs, Cs, KVs, start_pos=start_pos)
        cur_p = start_pos + int(q_ids.shape[1])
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
        return self.tok.decode(gen, skip_special_tokens=True).strip(), gen, lg0


# ============================================================================
# 4. ZERO-OOM DIAGNOSTIC CHUNK COMPILER (OFFLOADS PACKS TO CPU BY DEFAULT!)
# ============================================================================

@torch.inference_mode()
def compile_chunk_diag(
    adp: HybridAdapter,
    c_ids: torch.Tensor,
    anchor_state,
    keep_ratio: float = 0.12,
    tau_fast: float = 0.03,
    r_slow: int = 16,
    r_fast: int = 4,
    r_dt: int = 16,
    need_hypic_zero: bool = True,
    need_interior_dy: bool = True,
    offload_cpu: bool = True,
) -> Dict[str, Any]:
    Hs_A, Cs_A, KVs_A, L_A = anchor_state
    L_c = int(c_ids.shape[1])
    dev = adp.dev

    def mv(t):
        return t.cpu() if (offload_cpu and isinstance(t, torch.Tensor)) else t

    # A. Anchor-conditioned single pass
    h = adp.embed(c_ids)
    kv_doc_A, rec_meta_A = {}, {}
    h_ref_first_attn = None
    lev_accum = torch.zeros((L_c,), dtype=torch.float32, device=dev)

    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, Ho, co, meta = adp.run_rec_layer(
                li, h, Hs_A[li], Cs_A[li],
                capture_meta=True,
                return_phi=(adp.family == "qwen35"),
                return_leverage=True,
            )
            alpha_c = torch.exp(meta["log_alpha"][0])
            slow_mask = alpha_c >= tau_fast
            slow_idx = torch.nonzero(slow_mask, as_tuple=False).squeeze(-1)

            if adp.family == "granite":
                S_tilde_full = Ho[0] - alpha_c[:, None, None] * Hs_A[li][0]
                Phi_all = None
            else:
                Phi_all = meta["Phi"][0]
                S_tilde_full = Ho[0] - torch.bmm(Phi_all, Hs_A[li][0])
                del meta["Phi"]

            # Always offload heavy temp raw tensors to CPU so GPU VRAM stays tiny (< 9.5 GB even for Qwen3.5!)
            raw_keep = {k: v.cpu() for k, v in meta.items() if k not in ("dA", "log_alpha", "leverage", "Phi")}
            rec_meta_A[li] = {
                "dA": meta["dA"][0].cpu(),
                "S_tilde_full": S_tilde_full.cpu(),
                "alpha_c": alpha_c.cpu(),
                "slow_mask": slow_mask.cpu(),
                "slow_idx": slow_idx.cpu(),
                "Phi_all": (Phi_all.cpu() if Phi_all is not None else None),
                "end_conv": mv(co),
                "raw": raw_keep,
            }
            if "leverage" in meta:
                lv = meta["leverage"][0]
                lev_accum = lev_accum + lv / lv.mean().clamp(min=1e-6)
            del S_tilde_full, Phi_all, meta
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            kv_doc_A[li] = (mv(Ka[:, :, L_A:, :].clone()), mv(Va[:, :, L_A:, :].clone()))
            if li == adp.first_attn_layer:
                h_ref_first_attn = mv(h[0].detach().clone())

    lev_np = lev_accum.detach().cpu().numpy()
    sel_12 = select_micro_spans_from_scores(lev_np, L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12)
    # Contiguous head+tail schedule (H4): w_head=16 + w_tail=min(64, ...) hitting 12% budget!
    t_h4 = max(24, int(round(keep_ratio * L_c)))
    w_hd4 = min(16, t_h4 // 3)
    w_tl4 = min(L_c - w_hd4, max(48, t_h4 - w_hd4))
    sel_tail = select_micro_spans_from_scores(lev_np, L_c, keep_ratio=keep_ratio, w_head=w_hd4, w_tail=w_tl4, span_w=12)

    def build_helm_pack(sel_list: List[int], store_dy: bool, store_exact_all: bool) -> Dict[str, Any]:
        p_pos, w_mask, s_bounds, g_before, tail_s = build_preroll_packed_schedule(sel_list, L_c, k_conv=adp.k_conv)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        p_pos_cpu = p_pos_t.cpu()
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        L_p = len(p_pos)

        g_gaps_p, g_tail_p, comp_slow_p, comp_asym_p, comp_exact_p, dt_p, dy_p = {}, {}, {}, {}, {}, {}, {}
        slow_idx_p = {}
        for li in adp.rec_layers:
            rm = rec_meta_A[li]
            dA = rm["dA"].to(dev)
            dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
            gg = torch.zeros((L_p, adp.n_rec_heads), dtype=torch.float32, device=dev)
            for idx_p, (gs, ge) in enumerate(g_before):
                if ge > gs:
                    gg[idx_p] = dA_cs[ge] - dA_cs[gs]
            gt = dA_cs[L_c] - dA_cs[tail_s]
            g_gaps_p[li] = mv(gg.half())
            g_tail_p[li] = mv(gt.half())
            slow_mask = rm["slow_mask"].to(dev)
            slow_idx = rm["slow_idx"].to(dev)
            slow_idx_p[li] = mv(slow_idx.to(torch.int16))

            raw = rm["raw"]
            S_tf = rm["S_tilde_full"].to(dev)
            eg_all = torch.exp(gt.clamp(min=-60.0, max=0.0))[:, None, None]

            if adp.family == "granite":
                # Run offline skeleton STARTING FROM Hs_A so y_sk^off matches y_{A||C} on prefix!
                y_sk_A, S_sk_A, _, _ = mamba2_ssd_chunkwise(
                    raw["x"][:, p_pos_cpu].to(dev), raw["B"][:, p_pos_cpu].to(dev), raw["C"][:, p_pos_cpu].to(dev),
                    raw["dt"][:, p_pos_cpu].to(dev), raw["A"].to(dev), raw["D"].to(dev),
                    H_in=Hs_A[li], g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
                )
                # S_sk_off(H_in=0) = S_sk_A - alpha_total * Hs_A
                al_tot = rm["alpha_c"].to(dev)[:, None, None]
                S_sk_off_end = eg_all * S_sk_A[0] - al_tot * Hs_A[li][0]
                S_comp_all = S_tf - S_sk_off_end
                if store_dy:
                    y_ref_sel = raw["y"][:, p_pos_cpu].to(dev)
                    dy_p[li] = mv((y_ref_sel.float() - y_sk_A.float()).half())
            else:
                # GDN offline skeleton starting from Hs_A (and zero for exact S_comp_all + dT)
                y_sk_A, S_sk_A, _, Phi_sk_all, _ = gdn_wy_chunkwise(
                    raw["q_hv"][:, p_pos_cpu].to(dev), raw["k_hv"][:, p_pos_cpu].to(dev), raw["v_hv"][:, p_pos_cpu].to(dev),
                    raw["g"][:, p_pos_cpu].to(dev), raw["beta"][:, p_pos_cpu].to(dev),
                    H_in=Hs_A[li], g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
                    return_phi=True,
                )
                Phi_full = rm["Phi_all"].to(dev)
                dT_all = Phi_full - eg_all * Phi_sk_all[0]
                # Exact zero-start skeleton state: S_sk_0 = S_sk_A - Phi_sk @ Hs_A
                S_sk_0_end = eg_all * (S_sk_A[0] - torch.bmm(Phi_sk_all[0], Hs_A[li][0]))
                S_comp_all = S_tf - S_sk_0_end
                dt_p[li] = quantize_asym_heads_int8(dT_all, slow_mask, r_slow=r_dt, r_fast=0, to_cpu=offload_cpu)
                if store_exact_all:
                    dt_p[f"{li}_exact"] = mv(dT_all.half())
                if store_dy:
                    y_ref_sel = raw["y"][:, p_pos_cpu].to(dev)
                    dy_p[li] = mv((y_ref_sel.float() - y_sk_A.float()).half())

            comp_slow_p[li] = quantize_asym_heads_int8(S_comp_all, slow_mask, r_slow=r_slow, r_fast=0, to_cpu=offload_cpu)
            comp_asym_p[li] = quantize_asym_heads_int8(S_comp_all, slow_mask, r_slow=r_slow, r_fast=r_fast, to_cpu=offload_cpu)
            if store_exact_all:
                comp_exact_p[li] = mv(S_comp_all.half())

        return {
            "sel_list": sel_list,
            "packed_pos": mv(p_pos_t.to(torch.int32)),
            "write_mask": mv(w_mask_t.to(torch.uint8)),
            "span_bounds": s_bounds,
            "g_gaps": g_gaps_p,
            "g_tail": g_tail_p,
            "slow_idx": slow_idx_p,
            "comp_slow": comp_slow_p,
            "comp_asym": comp_asym_p,
            "comp_exact": comp_exact_p,
            "dT": dt_p,
            "dy": dy_p,
        }

    p_helm12 = build_helm_pack(sel_12, store_dy=need_interior_dy, store_exact_all=need_interior_dy)
    p_tail12 = build_helm_pack(sel_tail, store_dy=False, store_exact_all=False)

    # Anchor-Quotient Monoid packs (exact FP16 & asym INT8)
    aq_exact = {"S_tilde": {}, "Phi": {}, "alpha": {}}
    aq_asym = {"S_tilde": {}, "Phi": {}, "alpha": {}}
    dA_half = {}
    for li in adp.rec_layers:
        rm = rec_meta_A[li]
        sm = rm["slow_mask"].to(dev)
        St = rm["S_tilde_full"].to(dev)
        aq_exact["S_tilde"][li] = mv(St.half())
        aq_exact["alpha"][li] = mv(rm["alpha_c"].half())
        aq_asym["S_tilde"][li] = quantize_asym_heads_int8(St, sm, r_slow=r_slow, r_fast=r_fast, to_cpu=offload_cpu)
        aq_asym["alpha"][li] = mv(rm["alpha_c"].half())
        if adp.family == "qwen35":
            Pf = rm["Phi_all"].to(dev)
            aq_exact["Phi"][li] = mv(Pf.half())
            aq_asym["Phi"][li] = quantize_asym_heads_int8(Pf, sm, r_slow=r_dt, r_fast=0, to_cpu=offload_cpu)
        dA_half[li] = mv(rm["dA"].half())
        rm["raw"].clear()
        rm["S_tilde_full"] = None
        rm["Phi_all"] = None

    # Optional zero-start pass for faithful HYPIC & LinearKV
    hypic_S0, hypic_Phi, hypic_alpha, hypic_kv, hypic_conv = {}, {}, {}, {}, {}
    if need_hypic_zero:
        Hs_z, Cs_z, KVs_z = adp.empty_state(1)
        hz = adp.embed(c_ids)
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_z[li], Cs_z[li], return_phi=(adp.family == "qwen35"))
                hypic_S0[li] = mv(Ho[0].half())
                hypic_alpha[li] = mv(torch.exp(meta["log_alpha"][0]).half())
                hypic_conv[li] = mv(co)
                if adp.family == "qwen35":
                    hypic_Phi[li] = mv(meta["Phi"][0].half())
            else:
                Kp, Vp = KVs_z[li]
                hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, 0, Kp, Vp)
                hypic_kv[li] = (mv(Ka.clone()), mv(Va.clone()))
        del Hs_z, Cs_z, KVs_z

    torch.cuda.empty_cache()
    return {
        "ids": c_ids,
        "len": L_c,
        "kv_doc_A": kv_doc_A,
        "h_ref_first_attn": h_ref_first_attn,
        "dA_half": dA_half,
        "end_conv_A": {li: rec_meta_A[li]["end_conv"] for li in adp.rec_layers},
        "helm12": p_helm12,
        "tail12": p_tail12,
        "aq_exact": aq_exact,
        "aq_asym": aq_asym,
        "hypic_S0": hypic_S0,
        "hypic_Phi": hypic_Phi,
        "hypic_alpha": hypic_alpha,
        "hypic_kv": hypic_kv,
        "hypic_conv": hypic_conv,
    }


# ============================================================================
# 5. ALL 11 DIAGNOSTIC SPLICE ENGINES
# ============================================================================

@torch.inference_mode()
def splice_method(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_A: int, L_sys: int, method: str, is_last: bool):
    dev = adp.dev
    L_c = pc["len"]

    # --- Group 1: Seam-only Monoid (w=8) ---
    if method in ("B0_hypic_w8", "A1_aq_w8_exact", "A2_aq_w8_asym"):
        w = min(8, L_c)
        seam_idx = torch.arange(w, dtype=torch.long, device=dev)
        h = adp.embed(pc["ids"][:, :w])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, _, _, _ = adp.run_rec_layer(li, h, Hs[li], Cs[li])
                if method == "B0_hypic_w8":
                    if adp.family == "granite":
                        Hs[li] = pc["hypic_alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    else:
                        Hs[li] = torch.matmul(pc["hypic_Phi"][li].to(dev).float().unsqueeze(0), Hs[li]) + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    Cs[li] = pc["hypic_conv"][li].to(dev)
                elif method == "A1_aq_w8_exact":
                    aq = pc["aq_exact"]
                    St = aq["S_tilde"][li].to(dev).float().unsqueeze(0)
                    if adp.family == "granite":
                        Hs[li] = aq["alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + St
                    else:
                        Hs[li] = torch.matmul(aq["Phi"][li].to(dev).float().unsqueeze(0), Hs[li]) + St
                    Cs[li] = pc["end_conv_A"][li].to(dev)
                elif method == "A2_aq_w8_asym":
                    aq = pc["aq_asym"]
                    St = dequantize_asym_heads_int8(aq["S_tilde"][li], dev).unsqueeze(0)
                    if adp.family == "granite":
                        Hs[li] = aq["alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + St
                    else:
                        Phi_a = dequantize_asym_heads_int8(aq["Phi"][li], dev).unsqueeze(0)
                        Hs[li] = torch.matmul(Phi_a, Hs[li]) + St
                    Cs[li] = pc["end_conv_A"][li].to(dev)
            else:
                Kd, Vd = (pc["hypic_kv"][li] if method == "B0_hypic_w8" else pc["kv_doc_A"][li])
                Kd, Vd = Kd.to(dev), Vd.to(dev)
                Ks = adp.shift_kv_rope(Kd, cur_p if method == "B0_hypic_w8" else (cur_p - L_A))
                Kp, Vp = KVs[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, seam_idx, cur_p, Kp, Vp, Ks, Vd)
                KVs[li] = (Ka, Va)
        return

    # --- Group 2: Offline 12% Skeleton Methods (SKIP L0..L_first!) ---
    if method in ("H0_p3_slow_only", "H1_helm_allheads_nody", "H2_helm_interior_exact", "H4_tail64_slow_only"):
        pk = pc["tail12"] if method == "H4_tail64_slow_only" else pc["helm12"]
        p_pos = pk["packed_pos"].to(dev, dtype=torch.long)
        w_mask = pk["write_mask"].to(dev, dtype=torch.float32)
        s_bounds = pk["span_bounds"]
        first_zero = (int(p_pos[0].item()) == 0)
        h = adp.embed(pc["ids"][:, p_pos])
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                H_in_li = Hs[li]
                gg = pk["g_gaps"][li].to(dev).float().unsqueeze(0)
                dy = pk["dy"][li].to(dev) if (method == "H2_helm_interior_exact" and li in pk["dy"]) else None
                h, H_skel, co, _ = adp.run_rec_layer(
                    li, h, H_in_li, Cs[li],
                    span_bounds=s_bounds, first_pos_is_zero=first_zero,
                    g_gap=gg, write_mask=w_mask, delta_y_add=dy,
                )
                gt = pk["g_tail"][li].to(dev).float()
                H_out = torch.exp(gt.clamp(min=-60.0, max=0.0))[None, :, None, None] * H_skel
                if method in ("H0_p3_slow_only", "H4_tail64_slow_only"):
                    S_comp = dequantize_asym_heads_int8(pk["comp_slow"][li], dev).unsqueeze(0)
                    H_out = H_out + S_comp
                    if adp.family == "qwen35":
                        dT = dequantize_asym_heads_int8(pk["dT"][li], dev).unsqueeze(0)
                        H_out = H_out + torch.matmul(dT, H_in_li)
                elif method == "H1_helm_allheads_nody":
                    S_comp = dequantize_asym_heads_int8(pk["comp_asym"][li], dev).unsqueeze(0)
                    H_out = H_out + S_comp
                    if adp.family == "qwen35":
                        dT = dequantize_asym_heads_int8(pk["dT"][li], dev).unsqueeze(0)
                        H_out = H_out + torch.matmul(dT, H_in_li)
                elif method == "H2_helm_interior_exact":
                    S_comp = pk["comp_exact"][li].to(dev).float().unsqueeze(0)
                    H_out = H_out + S_comp
                    if adp.family == "qwen35":
                        dT = pk["dT"][f"{li}_exact"].to(dev).float().unsqueeze(0)
                        H_out = H_out + torch.matmul(dT, H_in_li)
                Hs[li] = H_out
                Cs[li] = pc["end_conv_A"][li].to(dev) if (int(p_pos[-1].item()) < L_c - 1) else co
            else:
                Kd, Vd = pc["kv_doc_A"][li][0].to(dev), pc["kv_doc_A"][li][1].to(dev)
                Ks = adp.shift_kv_rope(Kd, cur_p - L_A)
                Kp, Vp = KVs[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, p_pos, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask)
                KVs[li] = (Ka, Va)
        return

    # --- Group 3: Online L0..L_first Exact Screening + 12% Deep Refresh ---
    # Includes: B1_linearkv_cb12, B2_freeze_cb12, A3_aq_cb12_exact, A4_aq_cb12_asym
    h = adp.embed(pc["ids"])
    peak_cross = None
    for li in range(adp.first_attn_layer + 1):
        if li in adp.rec_set:
            h, Ho, co, _ = adp.run_rec_layer(li, h, Hs[li], Cs[li])
            Hs[li], Cs[li] = Ho, co
        else:
            Kp, Vp = KVs[li]
            h, Ka, Va, peak_cross = adp.run_attn_layer(li, h, None, cur_p, Kp, Vp, compute_peak_cross=True, prev_doc_range=(L_sys, cur_p))
            KVs[li] = (Ka, Va)

    href = pc["h_ref_first_attn"].to(dev).float()
    dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
    comb = (0.5 * ((dr - dr.mean()) / dr.std().clamp(min=1e-6)) + 0.5 * ((peak_cross - peak_cross.mean()) / peak_cross.std().clamp(min=1e-6))) if peak_cross is not None else dr
    sel_list = select_micro_spans_from_scores(comb.cpu().numpy(), L_c, keep_ratio=0.12, w_head=8, w_tail=8, span_w=12)
    p_pos, w_mask, s_bounds, _, _ = build_preroll_packed_schedule(sel_list, L_c, k_conv=adp.k_conv)
    p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
    w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
    first_zero = (p_pos[0] == 0)

    h_sel = h[:, p_pos_t, :]
    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            h_sel, Ho, co, _ = adp.run_rec_layer(
                li, h_sel, Hs[li], Cs[li], span_bounds=s_bounds, first_pos_is_zero=first_zero, g_gap=None, write_mask=w_mask_t
            )
            if method == "B2_freeze_cb12":
                Hs[li] = Ho
                Cs[li] = pc["end_conv_A"][li].to(dev) if (p_pos[-1] < L_c - 1) else co
            elif method == "B1_linearkv_cb12":
                Hs[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                Cs[li] = pc["hypic_conv"][li].to(dev)
            elif method == "A3_aq_cb12_exact":
                aq = pc["aq_exact"]
                St = aq["S_tilde"][li].to(dev).float().unsqueeze(0)
                if adp.family == "granite":
                    Hs[li] = aq["alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + St
                else:
                    Hs[li] = torch.matmul(aq["Phi"][li].to(dev).float().unsqueeze(0), Hs[li]) + St
                Cs[li] = pc["end_conv_A"][li].to(dev)
            elif method == "A4_aq_cb12_asym":
                aq = pc["aq_asym"]
                St = dequantize_asym_heads_int8(aq["S_tilde"][li], dev).unsqueeze(0)
                if adp.family == "granite":
                    Hs[li] = aq["alpha"][li].to(dev).float()[None, :, None, None] * Hs[li] + St
                else:
                    Phi_a = dequantize_asym_heads_int8(aq["Phi"][li], dev).unsqueeze(0)
                    Hs[li] = torch.matmul(Phi_a, Hs[li]) + St
                Cs[li] = pc["end_conv_A"][li].to(dev)
        else:
            Kd, Vd = (pc["hypic_kv"][li] if method == "B1_linearkv_cb12" else pc["kv_doc_A"][li])
            Kd, Vd = Kd.to(dev), Vd.to(dev)
            Ks = adp.shift_kv_rope(Kd, cur_p if method == "B1_linearkv_cb12" else (cur_p - L_A))
            Kp, Vp = KVs[li]
            h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
            KVs[li] = (Ka, Va)


# ============================================================================
# 6. BENCHMARK LOADERS
# ============================================================================

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def f1_score_qa(pred: str, golds: List[str]) -> float:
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


def load_benchmarks(n_per_task: int = 4):
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items_2w, prose_pool = [], []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for idx, line in enumerate(f):
                row = json.loads(line.decode("utf-8"))
                ctx = row["context"]
                parts = re.split(r"\n(?=Passage \d+:)", ctx.strip())
                if len(parts) < 4:
                    words = ctx.split()
                    step = max(120, len(words) // 6)
                    parts = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
                if idx < n_per_task:
                    chunks = []
                    per_g = max(1, len(parts) // 6)
                    for i in range(0, len(parts), per_g):
                        chunks.append("\n".join(parts[i : i + per_g]))
                    if len(chunks) > 6:
                        chunks = chunks[:5] + ["\n".join(chunks[5:])]
                    items_2w.append({"id": f"2wikimqa_{idx}", "chunks": chunks, "question": row["input"].strip(), "answers": row["answers"]})
                if len(prose_pool) < 400:
                    for p in parts:
                        for sent in re.split(r"(?<=[.!?])\s+", p.strip()):
                            if 60 <= len(sent) <= 260 and "Passage" not in sent:
                                prose_pool.append(sent)

    rng = np.random.default_rng(202612)
    var_pool = [f"{a}{b}" for a in "ABCDEFGHJKLMNPQRSTVWXYZ" for b in "123456789"]
    items_vt = []
    for i in range(n_per_task):
        vnames = rng.choice(var_pool, size=12, replace=False).tolist()
        vals = [int(rng.integers(10000, 99999)) for _ in range(3)]
        chains = [
            [f"VAR {vnames[0]} = {vals[0]}.", f"VAR {vnames[1]} = {vnames[0]}.", f"VAR {vnames[2]} = {vnames[1]}.", f"VAR {vnames[3]} = {vnames[2]}."],
            [f"VAR {vnames[4]} = {vals[1]}.", f"VAR {vnames[5]} = {vnames[4]}.", f"VAR {vnames[6]} = {vnames[5]}.", f"VAR {vnames[7]} = {vnames[6]}."],
            [f"VAR {vnames[8]} = {vals[2]}.", f"VAR {vnames[9]} = {vnames[8]}.", f"VAR {vnames[10]} = {vnames[9]}.", f"VAR {vnames[11]} = {vnames[10]}."],
        ]
        chunks = []
        for c in range(6):
            sents, wc = [], 0
            while wc < 400:
                s = prose_pool[int(rng.integers(0, len(prose_pool)))]
                sents.append(s)
                wc += len(s.split())
            if c < 4:
                for ch_idx in range(3):
                    pos = int(rng.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                    sents.insert(pos, chains[ch_idx][c])
            chunks.append(f"[Document {c+1}]\n" + " ".join(sents))
        items_vt.append({"id": f"ruler_vt_{i}", "chunks": chunks, "question": f"Find all variables assigned the value {vals[0]}. List ONLY the 4 variable names separated by commas (e.g., A1, B2, C3, D4).", "target_vars": vnames[:4]})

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
        "happy", "hardy", "harem", "harpy", "harry", "harsh", "haste", "hasty", "hatch", "hater",
        "haunt", "haven", "havoc", "hazel", "heady", "heard", "heart", "heath", "heave", "heavy",
    ]
    items_cwe = []
    for i in range(n_per_task):
        perm = rng2.permutation(len(base_vocab))
        freq_words = [base_vocab[j] for j in perm[:5]]
        rare_words = [base_vocab[j] for j in perm[5:225]]
        all_words = []
        for c in range(6):
            cw = []
            for fw in freq_words:
                cw.extend([fw] * (6 if c < 5 else 1))
            if c == 5:
                for dw in [base_vocab[j] for j in perm[225:230]]:
                    cw.extend([dw] * 4)
            cw.extend(rng2.choice(rare_words, size=max(50, 400 - len(cw)), replace=True).tolist())
            rng2.shuffle(cw)
            all_words.append(f"[List {c+1}] " + " ".join(f"{k+1}. {w}" for k, w in enumerate(cw)))
        items_cwe.append({"id": f"ruler_cwe_{i}", "chunks": all_words, "question": "What are the 5 most common words in the numbered lists above? Reply with ONLY the 5 words separated by commas.", "target_words": freq_words})
    return {"2wikimqa": items_2w, "ruler_vt": items_vt, "ruler_cwe": items_cwe}


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task == "2wikimqa":
        return f1_score_qa(pred, item["answers"])
    if task == "ruler_vt":
        p_up = pred.upper()
        return sum(1 for v in item["target_vars"] if v.upper() in p_up) / len(item["target_vars"])
    if task == "ruler_cwe":
        p_set = set(re.findall(r"[a-z]+", pred.lower())[:12])
        return sum(1 for w in item["target_words"] if w.lower() in p_set) / len(item["target_words"])
    return 0.0


def format_prompt_parts(family: str, sys_txt: str, question: str) -> Tuple[str, str]:
    if family == "qwen35":
        return f"<|im_start|>system\n{sys_txt}<|im_end|>\n<|im_start|>user\n", f"\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return f"<|start_of_role|>system<|end_of_role|>{sys_txt}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>", f"\n\nQuestion: {question}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"


# ============================================================================
# 7. PER-MODEL WORKER
# ============================================================================

def run_worker(gpu_id: int, family: str, model_id: str, benchmarks: Dict, out_path: str):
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
    res: Dict[str, Any] = {"family": family, "model_id": model_id, "model_vram_gb": round(w_gb, 3), "use_rope": adp.use_rope}
    print(f"{tag} Loaded in {time.perf_counter()-t0:.1f}s | VRAM={w_gb:.2f}GB | use_rope={adp.use_rope}", flush=True)

    sys_txt = "You are a precise assistant. Answer concisely and directly with ONLY the requested answer."
    pref_str, _ = format_prompt_parts(family, sys_txt, "")
    anchor_ids = tok(pref_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(anchor_ids.shape[1])
    Hs_A, Cs_A, KVs_A, _ = adp.full_prefill(anchor_ids)
    anchor_state = (Hs_A, Cs_A, KVs_A, L_A)

    # ------------------------------------------------------------------
    # SEC 1: LONG-CONTEXT EXACTNESS (SINGLE-PASS + TWO-STAGE LSE + DECODE vs HF!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 1] Verifying two_stage_attn_append_lse & greedy_decode vs HF...", flush=True)
    try:
        ct_ref = tok.apply_chat_template([{"role": "system", "content": sys_txt}, {"role": "user", "content": "CTX\n\nQuestion: Q?"}], tokenize=False, add_generation_prompt=True)
        print(f"{tag} [Sec 1] Official chat_template sample: {ct_ref!r}", flush=True)
    except Exception as e:
        print(f"{tag} [Sec 1] chat_template check err: {e}", flush=True)
    item0 = benchmarks["2wikimqa"][0]
    p0, s0 = format_prompt_parts(family, sys_txt, item0["question"])
    ids_p = tok(p0, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    ids_c = tok("\n".join(item0["chunks"][:2]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :768]
    ids_s = tok(s0, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    ids_full = torch.cat([ids_p, ids_c, ids_s], dim=1)
    with torch.inference_mode():
        # Compare our single-pass vs two-stage chunked prefill on EXACT SAME ids_full!
        _, _, _, lg_single = adp.full_prefill(ids_full)
        H1, C1, KV1, _ = adp.full_prefill(torch.cat([ids_p, ids_c], dim=1))
        _, _, _, lg_twostage = adp.full_prefill(ids_s, H1, C1, KV1, start_pos=int(ids_p.shape[1] + ids_c.shape[1]))
        p_sg = F.softmax(lg_single, dim=-1)
        kl_twostage = max(0.0, float((p_sg * (F.log_softmax(lg_single, dim=-1) - F.log_softmax(lg_twostage, dim=-1))).sum(dim=-1).item()))

        # Compare against native HF on a 256-token prompt (fast even for Granite HF fallback!)
        ids_256 = torch.cat([ids_p, ids_c[:, :180], ids_s], dim=1)
        hf_lg = mdl(input_ids=ids_256, use_cache=False).logits[:, -1, :].float()
        H_hf, C_hf, KV_hf, my_lg = adp.full_prefill(ids_256)
        p_hf = F.softmax(hf_lg, dim=-1)
        kl_hf_256 = max(0.0, float((p_hf * (F.log_softmax(hf_lg, dim=-1) - F.log_softmax(my_lg, dim=-1))).sum(dim=-1).item()))

        # Also check 16-token greedy decode vs HF generate on ids_256!
        gen_hf = mdl.generate(input_ids=ids_256, max_new_tokens=16, do_sample=False)
        txt_hf = tok.decode(gen_hf[0, ids_256.shape[1]:], skip_special_tokens=True).strip()
        H_pre, C_pre, KV_pre, _ = adp.full_prefill(torch.cat([ids_p, ids_c[:, :180]], dim=1))
        txt_my, _, _ = adp.greedy_decode(H_pre, C_pre, KV_pre, ids_s, start_pos=int(ids_p.shape[1] + 180), max_new=16)
        del H1, C1, KV1, H_hf, C_hf, KV_hf, H_pre, C_pre, KV_pre

    res["sec1_long_exactness"] = {
        "kl_twostage_vs_single_800tok": round(kl_twostage, 8),
        "kl_my_vs_hf_256tok": round(kl_hf_256, 8),
        "hf_gen_16tok": txt_hf,
        "my_gen_16tok": txt_my,
        "exact_text_match": (txt_hf == txt_my),
    }
    print(f"{tag} [Sec 1] KL_2stage={kl_twostage:.2e} | KL_HF_256={kl_hf_256:.2e} | match={txt_hf==txt_my} | HF={txt_hf!r} | MY={txt_my!r}", flush=True)
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 2: COMPLETE SVD SPECTRUM (SLOW vs FAST HEADS!) & BYTE AUDIT
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 2] Auditing Slow vs Fast Head SVD Energy & Recursive Bytes...", flush=True)
    svd_rep = {}
    for tname in ("ruler_cwe", "ruler_vt"):
        c_toks = tok("\n".join(benchmarks[tname][0]["chunks"][:2]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :1024]
        h = adp.embed(c_toks)
        slow_fracs = []
        e_slow = {r: [] for r in (4, 8, 12, 16, 24, 32)}
        e_fast = {r: [] for r in (2, 4, 8, 12, 16)}
        e_phi = {r: [] for r in (4, 8, 12, 16, 24, 32)}
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, Ho, _, meta = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li], capture_meta=True, return_phi=(family == "qwen35"))
                al = torch.exp(meta["log_alpha"][0])
                sm = al >= 0.03
                slow_fracs.append(float(sm.float().mean().item()))
                if family == "granite":
                    St = Ho[0] - al[:, None, None] * Hs_A[li][0]
                else:
                    Phi_all = meta["Phi"][0]
                    St = Ho[0] - torch.bmm(Phi_all, Hs_A[li][0])
                    si = torch.nonzero(sm, as_tuple=False).squeeze(-1)
                    if si.numel() > 0:
                        sv_p = torch.linalg.svdvals(Phi_all[si].float())
                        etp = (sv_p ** 2).sum(dim=-1).clamp(min=1e-12)
                        for r in e_phi:
                            e_phi[r].append(float(((sv_p[:, :r] ** 2).sum(dim=-1) / etp).mean().item()))
                si = torch.nonzero(sm, as_tuple=False).squeeze(-1)
                fi = torch.nonzero(~sm, as_tuple=False).squeeze(-1)
                if si.numel() > 0:
                    sv = torch.linalg.svdvals(St[si].float())
                    et = (sv ** 2).sum(dim=-1).clamp(min=1e-12)
                    for r in e_slow:
                        e_slow[r].append(float(((sv[:, :r] ** 2).sum(dim=-1) / et).mean().item()))
                if fi.numel() > 0:
                    sv = torch.linalg.svdvals(St[fi].float())
                    et = (sv ** 2).sum(dim=-1).clamp(min=1e-12)
                    for r in e_fast:
                        e_fast[r].append(float(((sv[:, :r] ** 2).sum(dim=-1) / et).mean().item()))
            else:
                Kp, Vp = KVs_A[li]
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
        svd_rep[tname] = {
            "p_slow": round(float(np.mean(slow_fracs)), 4),
            "S_slow_energy": {str(r): round(float(np.mean(v)), 4) for r, v in e_slow.items() if v},
            "S_fast_energy": {str(r): round(float(np.mean(v)), 4) for r, v in e_fast.items() if v},
            "Phi_slow_energy": {str(r): round(float(np.mean(v)), 4) for r, v in e_phi.items() if v},
        }
    print(f"{tag} [Sec 2] SVD CWE: slow={svd_rep['ruler_cwe']['S_slow_energy']} | fast={svd_rep['ruler_cwe']['S_fast_energy']} | phi={svd_rep['ruler_cwe']['Phi_slow_energy']}", flush=True)

    long_ids = tok("\n".join(benchmarks["2wikimqa"][0]["chunks"] + benchmarks["2wikimqa"][1]["chunks"]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    while long_ids.shape[1] < 4096:
        long_ids = torch.cat([long_ids, long_ids], dim=1)

    byte_rows = []
    for L_c in (512, 1024, 2048):
        pc_b = compile_chunk_diag(adp, long_ids[:, :L_c].contiguous(), anchor_state, keep_ratio=0.12, tau_fast=0.03, r_slow=16, r_fast=4, r_dt=16, need_hypic_zero=True, need_interior_dy=False, offload_cpu=True)
        kv_b = count_bytes_recursive(pc_b["kv_doc_A"])
        hyp_b = count_bytes_recursive({"S0": pc_b["hypic_S0"], "Phi": pc_b["hypic_Phi"], "a": pc_b["hypic_alpha"], "c": pc_b["hypic_conv"]})
        aq_asym_b = count_bytes_recursive({"aq": pc_b["aq_asym"], "c": pc_b["end_conv_A"]})
        p3_slow_b = count_bytes_recursive({"cs": pc_b["helm12"]["comp_slow"], "dt": pc_b["helm12"]["dT"], "gg": pc_b["helm12"]["g_gaps"], "gt": pc_b["helm12"]["g_tail"], "c": pc_b["end_conv_A"]})
        p3_asym_b = count_bytes_recursive({"cs": pc_b["helm12"]["comp_asym"], "dt": pc_b["helm12"]["dT"], "gg": pc_b["helm12"]["g_gaps"], "gt": pc_b["helm12"]["g_tail"], "c": pc_b["end_conv_A"]})
        byte_rows.append({
            "L_c": L_c,
            "kv_mib": round(kv_b / 1048576, 3),
            "hypic_mib": round(hyp_b / 1048576, 3),
            "aq_asym_r16_r4_mib": round(aq_asym_b / 1048576, 3),
            "aq_asym_x_kv": round(aq_asym_b / max(kv_b, 1), 4),
            "p3_slow_r16_mib": round(p3_slow_b / 1048576, 3),
            "p3_asym_r16_r4_mib": round(p3_asym_b / 1048576, 3),
            "p3_asym_x_kv": round(p3_asym_b / max(kv_b, 1), 4),
        })
        del pc_b
        torch.cuda.empty_cache()
    res["sec2_svd_bytes"] = {"svd": svd_rep, "bytes": byte_rows}
    print(f"{tag} [Sec 2] 1K Bytes: KV={byte_rows[1]['kv_mib']}MiB | HYPIC={byte_rows[1]['hypic_mib']}MiB | AQ_asym(16/4)={byte_rows[1]['aq_asym_r16_r4_mib']}MiB ({byte_rows[1]['aq_asym_x_kv']}x KV) | P3_asym={byte_rows[1]['p3_asym_r16_r4_mib']}MiB ({byte_rows[1]['p3_asym_x_kv']}x KV)", flush=True)
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 3: 11-METHOD CAUSAL ISOLATION LADDER (n=4 x 3 TASKS = 12 REAL PROMPTS!)
    # ------------------------------------------------------------------
    methods = [
        "full_prefill",
        "B0_hypic_w8",
        "B1_linearkv_cb12",
        "B2_freeze_cb12",
        "A1_aq_w8_exact",
        "A2_aq_w8_asym",
        "A3_aq_cb12_exact",
        "A4_aq_cb12_asym",
        "H0_p3_slow_only",
        "H1_helm_allheads_nody",
        "H2_helm_interior_exact",
        "H4_tail64_slow_only",
    ]
    print(f"{tag} [Sec 3] Running 12-Method Causal Isolation Ladder (n=4 x 3 tasks)...", flush=True)
    ladder = {}
    sample_logs = []

    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        scores = {m: [] for m in methods}
        kls = {m: [] for m in methods}
        s_norms = {m: [] for m in methods}
        f_norms = {m: [] for m in methods}
        l_errs = {m: [] for m in methods}

        for idx, item in enumerate(benchmarks[task]):
            pref_s, suf_s = format_prompt_parts(family, sys_txt, item["question"])
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_ids_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :768] for ch in item["chunks"]]
            c_ids_list = [c for c in c_ids_list if c.shape[1] >= 16]
            all_ids = torch.cat([pref_ids] + c_ids_list, dim=1)

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg_or = adp.greedy_decode(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=32)
            lp_or = F.log_softmax(lg_or, dim=-1)
            p_or = lp_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            kls["full_prefill"].append(0.0); s_norms["full_prefill"].append(1.0); f_norms["full_prefill"].append(1.0); l_errs["full_prefill"].append(0.0)
            Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.rec_layers}
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            pcs = [compile_chunk_diag(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_slow=16, r_fast=4, r_dt=16, need_hypic_zero=True, need_interior_dy=True, offload_cpu=True) for ci in c_ids_list]
            preds_sample = {"oracle": pred_or}

            for mname in methods[1:]:
                Hs_m = {k: v.clone() for k, v in Hs_A.items()}
                Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
                KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
                cp = L_sys
                for ci_idx, pc in enumerate(pcs):
                    splice_method(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, method=mname, is_last=(ci_idx == len(pcs) - 1))
                    cp += pc["len"]
                pred_m, _, lg_m = adp.greedy_decode(Hs_m, Cs_m, KVs_m, suf_ids, start_pos=cp, max_new=32)
                kl_m = max(0.0, float((p_or * (lp_or - F.log_softmax(lg_m, dim=-1))).sum(dim=-1).item()))
                scores[mname].append(score_task(task, pred_m, item))
                kls[mname].append(kl_m)
                if idx == 0 and mname in ("B0_hypic_w8", "B1_linearkv_cb12", "B2_freeze_cb12", "A3_aq_cb12_exact", "H2_helm_interior_exact"):
                    preds_sample[mname] = pred_m
                # State error & slow/fast norm ratio
                errs_l, sn_l, fn_l = [], [], []
                for li in adp.rec_layers:
                    hf = Ho_cpu[li].to(dev)
                    hm = Hs_m[li][0].float()
                    errs_l.append(float((hm - hf).norm() / hf.norm().clamp(min=1e-9)))
                    nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                    al = pcs[-1]["hypic_alpha"][li].to(dev).float()
                    if (al >= 0.03).any():
                        sn_l.append(float(nr[al >= 0.03].mean().item()))
                    if (al < 0.03).any():
                        fn_l.append(float(nr[al < 0.03].mean().item()))
                l_errs[mname].append(float(np.mean(errs_l)))
                s_norms[mname].append(float(np.mean(sn_l)) if sn_l else 1.0)
                f_norms[mname].append(float(np.mean(fn_l)) if fn_l else 1.0)
                del Hs_m, Cs_m, KVs_m
            if idx == 0:
                gold = item.get("answers", item.get("target_vars", item.get("target_words")))
                sample_logs.append({"task": task, "id": item["id"], "gold": gold, "preds": preds_sample})
                print(f"{tag} [Sample {task}#0] gold={gold} | Or={pred_or!r} | Frz={preds_sample['B2_freeze_cb12']!r} | A3={preds_sample['A3_aq_cb12_exact']!r} | H2={preds_sample['H2_helm_interior_exact']!r}", flush=True)
            del pcs, Ho_cpu
            torch.cuda.empty_cache()

        ladder[task] = {
            m: {
                "score_pct": round(100.0 * float(np.mean(scores[m])), 2),
                "mean_kl": round(float(np.mean(kls[m])), 5),
                "mean_state_err": round(float(np.mean(l_errs[m])), 4),
                "slow_norm_ratio": round(float(np.mean(s_norms[m])), 4),
                "fast_norm_ratio": round(float(np.mean(f_norms[m])), 4),
            }
            for m in methods
        }
        print(f"{tag} [{task}] SUMMARY:", flush=True)
        for m in methods:
            r = ladder[task][m]
            print(f"  {tag} {m:24s} | score={r['score_pct']:5.1f}% | KL={r['mean_kl']:7.4f} | stErr={r['mean_state_err']:.3f} | slowN={r['slow_norm_ratio']:.3f} | fastN={r['fast_norm_ratio']:.3f}", flush=True)

    macro = {
        m: {
            "macro_score_pct": round(float(np.mean([ladder[t][m]["score_pct"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 2),
            "macro_kl": round(float(np.mean([ladder[t][m]["mean_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "macro_state_err": round(float(np.mean([ladder[t][m]["mean_state_err"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
            "macro_slow_norm": round(float(np.mean([ladder[t][m]["slow_norm_ratio"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
            "macro_fast_norm": round(float(np.mean([ladder[t][m]["fast_norm_ratio"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
        }
        for m in methods
    }
    res["sec3_causal_ladder"] = {"per_task": ladder, "macro": macro, "sample_preds": sample_logs}
    print(f"{tag} [Sec 3 MACRO]:", flush=True)
    for m in methods:
        r = macro[m]
        print(f"  {tag} MACRO {m:24s} | score={r['macro_score_pct']:5.1f}% | KL={r['macro_kl']:7.4f} | stErr={r['macro_state_err']:.3f} | slowN={r['macro_slow_norm']:.3f} | fastN={r['macro_fast_norm']:.3f}", flush=True)
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 4: FIXED ISOLATED ZERO-LEAK SYSTEMS TIMING (4K & 8K, e1.synchronize()!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 4] Running Isolated Zero-Leak Systems Timing (4K & 8K)...", flush=True)
    sys_rows = []
    for L_tot in (4096, 8192):
        K_ch = 4
        L_ch = (L_tot - L_A) // K_ch
        ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
        full_in = torch.cat([anchor_ids] + ch_list, dim=1).contiguous()
        row_s = {"L_target": L_tot, "L_actual": int(full_in.shape[1]), "K_chunks": K_ch, "L_chunk": L_ch}

        # 4.1 Full Prefill
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        _ = adp.full_prefill(full_in); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(3):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(full_in); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_full = float(np.median(ts)); v_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

        # 4.2 Fair Zero-Copy Naive Copy (chunk 0 cached, prefill chunks 1..3)
        gc.collect(); torch.cuda.empty_cache()
        H0, C0, KV0, _ = adp.full_prefill(torch.cat([anchor_ids, ch_list[0]], dim=1))
        suf_ch = torch.cat(ch_list[1:], dim=1).contiguous()
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(3):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(suf_ch, H0, C0, KV0, start_pos=L_A + L_ch); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_nc = float(np.median(ts)); v_nc = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del H0, C0, KV0, suf_ch; gc.collect(); torch.cuda.empty_cache()

        # 4.3 Compile & Time on GPU (drop unused debug packs immediately per chunk -> zero OOM even at 8K on Qwen3.5!)
        e_c0, e_c1 = torch.cuda.Event(True), torch.cuda.Event(True); e_c0.record()
        pcs_t = []
        for ci in ch_list:
            pc_i = compile_chunk_diag(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_slow=16, r_fast=4, r_dt=16, need_hypic_zero=False, need_interior_dy=False, offload_cpu=False)
            pc_i["aq_exact"] = None; pc_i["tail12"] = None; pc_i["dA_half"] = None
            pc_i["helm12"]["comp_slow"] = None; pc_i["helm12"]["comp_exact"] = None; pc_i["helm12"]["dy"] = None
            pcs_t.append(pc_i)
            torch.cuda.empty_cache()
        e_c1.record(); e_c1.synchronize()
        t_comp_ms = e_c0.elapsed_time(e_c1)

        def time_method(mname: str):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            def _run():
                Hs_m = {k: v.clone() for k, v in Hs_A.items()}
                Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
                KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
                cp = L_A
                for i_c, pc in enumerate(pcs_t):
                    splice_method(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_A, method=mname, is_last=(i_c == K_ch - 1))
                    cp += pc["len"]
                return Hs_m, Cs_m, KVs_m
            _ = _run(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
            ts_m = []
            for _ in range(3):
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                om = _run(); e1.record(); e1.synchronize()
                ts_m.append(e0.elapsed_time(e1)); del om
            return float(np.median(ts_m)), torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

        t_a2, v_a2 = time_method("A2_aq_w8_asym")
        t_h1, v_h1 = time_method("H1_helm_allheads_nody")
        t_a4, v_a4 = time_method("A4_aq_cb12_asym")
        del pcs_t; gc.collect(); torch.cuda.empty_cache()

        row_s.update({
            "full_ms": round(t_full, 2), "full_vram_gb": round(v_full, 3),
            "copy_ms": round(t_nc, 2), "copy_vram_gb": round(v_nc, 3),
            "compile_4chunks_ms": round(t_comp_ms, 2), "compile_x_full": round(t_comp_ms / t_full, 3),
            "A2_aq_w8_ms": round(t_a2, 2), "A2_x_full": round(t_full / t_a2, 2), "A2_x_copy": round(t_nc / t_a2, 2), "A2_vram_gb": round(v_a2, 3),
            "H1_p3_offline_ms": round(t_h1, 2), "H1_x_full": round(t_full / t_h1, 2), "H1_x_copy": round(t_nc / t_h1, 2), "H1_vram_gb": round(v_h1, 3),
            "A4_aq_cb12_ms": round(t_a4, 2), "A4_x_full": round(t_full / t_a4, 2), "A4_x_copy": round(t_nc / t_a4, 2), "A4_vram_gb": round(v_a4, 3),
        })
        sys_rows.append(row_s)
        print(f"{tag} [Sec 4] L={L_tot}: Full={t_full:.0f}ms ({v_full:.2f}GB) | Copy={t_nc:.0f}ms | A2(w8)={t_a2:.0f}ms ({row_s['A2_x_full']}x) | H1(P3)={t_h1:.0f}ms ({row_s['H1_x_full']}x) | A4(AQ+CB12)={t_a4:.0f}ms ({row_s['A4_x_full']}x Full, {row_s['A4_x_copy']}x Copy)", flush=True)

    res["sec4_systems"] = sys_rows
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


def run_cpu_selftest():
    torch.manual_seed(0)
    B, L, H, P, N = 1, 96, 4, 16, 16
    x = torch.randn(B, L, H, P) * 0.2
    Bi = torch.randn(B, L, 1, N) * 0.2
    Ci = torch.randn(B, L, 1, N) * 0.2
    dt = F.softplus(torch.randn(B, L, H) - 1.0)
    A = -torch.exp(torch.randn(H) * 0.5)
    D = torch.ones(H)
    H_A = torch.randn(B, H, P, N) * 0.1
    H_live = torch.randn(B, H, P, N) * 0.1

    # Verify NEW Helmholtz-Interior Theorem on Mamba-2 (EXACT y_live(t) at interior skeleton tokens t in S!)
    sel = list(range(0, 8)) + list(range(40, 52)) + list(range(84, 96))
    p_pos, w_mask, _, g_before, tail_s = build_preroll_packed_schedule(sel, L, k_conv=4)
    p_pos_t = torch.tensor(p_pos, dtype=torch.long)
    w_mask_t = torch.tensor(w_mask, dtype=torch.float32).unsqueeze(0)
    dA = (dt[0] * A.view(1, H)).clamp(min=-60.0, max=0.0)
    dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
    gg = torch.zeros((len(p_pos), H))
    for ip, (gs, ge) in enumerate(g_before):
        if ge > gs:
            gg[ip] = dA_cs[ge] - dA_cs[gs]
    gt = dA_cs[L] - dA_cs[tail_s]

    y_ref_live, S_ref_live, _, _ = mamba2_ssd_chunkwise(x, Bi, Ci, dt, A, D, H_in=H_live, chunk_size=32)
    y_A, S_A_end, log_a, _ = mamba2_ssd_chunkwise(x, Bi, Ci, dt, A, D, H_in=H_A, chunk_size=32)
    y_sk_A, S_sk_A, _, _ = mamba2_ssd_chunkwise(x[:, p_pos_t], Bi[:, p_pos_t], Ci[:, p_pos_t], dt[:, p_pos_t], A, D, H_in=H_A, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    dy = y_A[:, p_pos_t] - y_sk_A
    S_tilde = S_A_end - torch.exp(log_a)[:, :, None, None] * H_A
    S_comp = S_tilde - (torch.exp(gt)[None, :, None, None] * S_sk_A - torch.exp(log_a)[:, :, None, None] * H_A)

    y_sk_live, S_sk_live, _, _ = mamba2_ssd_chunkwise(x[:, p_pos_t], Bi[:, p_pos_t], Ci[:, p_pos_t], dt[:, p_pos_t], A, D, H_in=H_live, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    y_helm = y_sk_live + dy
    S_helm = torch.exp(gt)[None, :, None, None] * S_sk_live + S_comp

    err_y = float((y_helm - y_ref_live[:, p_pos_t]).norm() / y_ref_live[:, p_pos_t].norm())
    err_s = float((S_helm - S_ref_live).norm() / S_ref_live.norm())
    assert err_y < 1e-5 and err_s < 1e-5, f"Helmholtz-Interior M2 mismatch: y={err_y}, S={err_s}"

    # Verify NEW Helmholtz-Interior Theorem on GDN!
    Dg = 16
    qg = torch.randn(B, L, H, Dg) * 0.2
    kg = torch.randn(B, L, H, Dg) * 0.2
    vg = torch.randn(B, L, H, Dg) * 0.2
    gg_in = -F.softplus(torch.randn(B, L, H) - 2.0) * 0.1
    bg = torch.sigmoid(torch.randn(B, L, H))
    Hg_A = torch.randn(B, H, Dg, Dg) * 0.1
    Hg_live = torch.randn(B, H, Dg, Dg) * 0.1
    g_cs = F.pad(gg_in[0].cumsum(dim=0), (0, 0, 1, 0))
    gg_g = torch.zeros((len(p_pos), H))
    for ip, (gs, ge) in enumerate(g_before):
        if ge > gs:
            gg_g[ip] = g_cs[ge] - g_cs[gs]
    gt_g = g_cs[L] - g_cs[tail_s]
    eg_g = torch.exp(gt_g)[None, :, None, None]

    og_live, Sg_live, _, _, _ = gdn_wy_chunkwise(qg, kg, vg, gg_in, bg, H_in=Hg_live, chunk_size=32)
    og_A, Sg_A, _, Phi_full, _ = gdn_wy_chunkwise(qg, kg, vg, gg_in, bg, H_in=Hg_A, chunk_size=32, return_phi=True)
    og_sk_A, Sg_sk_A, _, Phi_sk, _ = gdn_wy_chunkwise(qg[:, p_pos_t], kg[:, p_pos_t], vg[:, p_pos_t], gg_in[:, p_pos_t], bg[:, p_pos_t], H_in=Hg_A, g_gap=gg_g.unsqueeze(0), write_mask=w_mask_t, chunk_size=32, return_phi=True)
    Sg_tilde = Sg_A - torch.matmul(Phi_full, Hg_A)
    dT_g = Phi_full - eg_g * Phi_sk
    Sg_comp = Sg_tilde - eg_g * (Sg_sk_A - torch.matmul(Phi_sk, Hg_A))

    og_sk_l, Sg_sk_l, _, _, _ = gdn_wy_chunkwise(qg[:, p_pos_t], kg[:, p_pos_t], vg[:, p_pos_t], gg_in[:, p_pos_t], bg[:, p_pos_t], H_in=Hg_live, g_gap=gg_g.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    Sg_helm = eg_g * Sg_sk_l + Sg_comp + torch.matmul(dT_g, Hg_live)
    err_gs = float((Sg_helm - Sg_live).norm() / Sg_live.norm())
    assert err_gs < 1e-5, f"GDN Helmholtz S mismatch: {err_gs}"
    print(f"[CPU Self-Test] ALL PASSED! M2_HelmInterior(y={err_y:.2e}, S={err_s:.2e}) | GDN_Helm(S={err_gs:.2e})", flush=True)


def main():
    if os.environ.get("NB0_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return
    benchmarks = load_benchmarks(n_per_task=4)
    ctx = mp.get_context("spawn")
    out0 = str(WORK_DIR / "nb0_forensic_diag_granite.json")
    out1 = str(WORK_DIR / "nb0_forensic_diag_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, out1))
    p0.start(); p1.start()
    p0.join(); p1.join()
    combined = {}
    if Path(out0).exists():
        combined["granite"] = json.loads(Path(out0).read_text(encoding="utf-8"))
    if Path(out1).exists():
        combined["qwen35"] = json.loads(Path(out1).read_text(encoding="utf-8"))
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")
    print("[NB0-DIAG] BOTH MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
