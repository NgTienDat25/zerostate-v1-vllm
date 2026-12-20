#!/usr/bin/env python3
"""
NB0 — GATE-0 DIAGNOSTIC SHOOTOUT & FORENSIC PROOF ON KAGGLE 2xT4 (sm_75, FP16 + FP32 STATE)
Pre-registered with Ruthless_Reviewer2 (VETO active):
  Model 0 (GPU 0): ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE)
  Model 1 (GPU 1): Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn [24+8], RoPE)

Sections:
  1. Pre-flight exactness: r=100% KL < 1e-4 vs unmodified HF + Layer-0 Helmholtz splitting < 1e-5.
  2. Empirical p_slow, SVD energy spectrum (CWE & VT), & automated recursive tensor-byte audit
     across L_c in {512, 1024, 2048, 4096} (zero hidden buffers).
  3. IBM Granite Mamba-2 Collapse Forensics (norm inflation by alpha_C, causal isolation ladder,
     per-layer state error L0..L39, logit KL).
  4. Pilot Shootout (n=30 x 3 public tasks: LongBench 2WikiMQA, RULER-VT 4K, RULER-CWE 4K)
     across 9 methods at strictly matched 12% recompute budget, with paired bootstrap 95% CIs & p-values.
  5. Isolated Zero-Leak Compile, TTFT, & Peak VRAM timing check (4K & 8K real multi-chunk prompts).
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
OUT_JSON = WORK_DIR / "nb0_gate0_shootout_results.json"


# ============================================================================
# 0. AUTOMATED RECURSIVE TENSOR-BYTE AUDITOR (ZERO HIDDEN BUFFERS!)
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


def quantize_lowrank_int8(M: torch.Tensor, rank: int) -> Dict[str, torch.Tensor]:
    """
    Compresses [N_slow, R, C] FP32 matrix batch to rank-r symmetric INT8 factors (U_q, U_s, V_q, V_s).
    If rank <= 0 or rank >= min(R, C), stores full-matrix symmetric INT8.
    """
    if M.numel() == 0:
        dev = M.device
        return {"mode": "empty", "shape": list(M.shape), "u_q": torch.empty(0, dtype=torch.int8, device=dev)}
    N, R, C = M.shape
    Mf = M.float()
    if rank <= 0 or rank * (R + C) >= R * C:
        sc = Mf.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        q = torch.round(Mf / sc[:, None, None]).clamp(-127, 127).to(torch.int8)
        return {"mode": "full_int8", "q": q.contiguous(), "s": sc.half().contiguous()}
    U, S, Vh = torch.linalg.svd(Mf, full_matrices=False)
    r = min(rank, S.shape[-1])
    sq = S[:, :r].clamp(min=0.0).sqrt()
    Ur = U[:, :, :r] * sq[:, None, :]          # [N, R, r]
    Vr = Vh[:, :r, :] * sq[:, :, None]         # [N, r, C]
    us = Ur.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
    vs = Vr.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
    uq = torch.round(Ur / us[:, None, None]).clamp(-127, 127).to(torch.int8)
    vq = torch.round(Vr / vs[:, None, None]).clamp(-127, 127).to(torch.int8)
    return {"mode": "lr_int8", "u_q": uq.contiguous(), "u_s": us.half().contiguous(), "v_q": vq.contiguous(), "v_s": vs.half().contiguous()}


def dequantize_lowrank_int8(pack: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    mode = pack["mode"]
    if mode == "empty":
        return torch.empty(pack["shape"], dtype=torch.float32, device=device)
    if mode == "full_int8":
        return pack["q"].to(device=device, dtype=torch.float32) * pack["s"].to(device=device, dtype=torch.float32)[:, None, None]
    u = pack["u_q"].to(device=device, dtype=torch.float32) * pack["u_s"].to(device=device, dtype=torch.float32)[:, None, None]
    v = pack["v_q"].to(device=device, dtype=torch.float32) * pack["v_s"].to(device=device, dtype=torch.float32)[:, None, None]
    return torch.bmm(u, v)


# ============================================================================
# 1. PURE-PYTORCH CHUNKWISE MAMBA-2 SSD (DECOUPLED dA_warped + write_mask)
#    AND CHUNKWISE WY GATED DELTANET (SINGLE-PASS Phi + write_mask + g_gap)
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor,          # [B, L, H, P]
    B_in: torch.Tensor,       # [B, L, G, N]
    C_in: torch.Tensor,       # [B, L, G, N]
    dt: torch.Tensor,         # [B, L, H] FP32 (STRICTLY untouched by g_gap!)
    A: torch.Tensor,          # [H] FP32 negative
    D_skip: torch.Tensor,     # [H] FP32
    H_in: Optional[torch.Tensor] = None,        # [B, H, P, N] FP32
    g_gap: Optional[torch.Tensor] = None,       # [B, L, H] FP32 (<= 0, decoupled from dt!)
    write_mask: Optional[torch.Tensor] = None,  # [B, L] FP32 in {0, 1}
    chunk_size: int = 64,
    return_leverage: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Exact decoupled chunkwise Mamba-2 SSD:
      dA_t = dt_t * A + g_gap_t   (decoupled: g_gap NEVER scales dt * x * B!)
      u_t  = (write_mask_t * dt_t * x_t) @ B_t^T
      S_t  = exp(dA_t) * S_{t-1} + u_t
      y_t  = S_t @ C_t + D_skip * x_t
    Returns: (y [B,L,H,P], S_final [B,H,P,N] FP32, log_alpha_total [B,H] FP32, leverage [B,L] or None)
    """
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev = x.device
    orig_dtype = x.dtype

    dA = dt.float() * A.float().view(1, 1, H)
    if g_gap is not None:
        dA = dA + g_gap.float()
    dA = dA.clamp(min=-60.0, max=0.0)
    log_alpha_total = dA.sum(dim=1)  # [B, H]

    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))

    # Optional closed-form Adjoint Write Leverage E_t (zero extra passes!)
    leverage = None
    if return_leverage:
        # Decay from token t to chunk end: exp(sum_{j=t+1}^{L-1} dA_j)
        dA_rev = dA.sum(dim=1, keepdim=True) - dA.cumsum(dim=1)
        alpha_rem = torch.exp(dA_rev.clamp(min=-60.0, max=0.0))  # [B, L, H]
        x_norm = x.float().norm(dim=-1)  # [B, L, H]
        b_norm = B_in.float().norm(dim=-1)  # [B, L, G]
        if G != H:
            b_norm = b_norm.repeat_interleave(H // G, dim=-1)
        leverage = (alpha_rem * dt_eff.abs() * x_norm * b_norm).sum(dim=-1)  # [B, L]

    # Stream in blocks of <= 512 tokens (8 chunks) so peak temp VRAM stays < 40 MiB even at L=8K-16K on 14.5GB T4!
    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum, levs_blk = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev), []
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

    # Pad L to multiple of chunk_size
    # Stream in blocks of <= 512 tokens (8 chunks) so peak temp VRAM stays < 40 MiB even at L=8K-16K on 14.5GB T4!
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
        x_p = F.pad(x, (0, 0, 0, 0, 0, pad))
        B_p = F.pad(B_in, (0, 0, 0, 0, 0, pad))
        C_p = F.pad(C_in, (0, 0, 0, 0, 0, pad))
        dt_p = F.pad(dt_eff, (0, 0, 0, pad))
        dA_p = F.pad(dA, (0, 0, 0, pad))
    else:
        x_p, B_p, C_p, dt_p, dA_p = x, B_in, C_in, dt_eff, dA

    n_chunks = (L + pad) // chunk_size
    # Reshape to [B, n_chunks, C, ...]
    if G != H:
        B_h = B_p.repeat_interleave(H // G, dim=2)
        C_h = C_p.repeat_interleave(H // G, dim=2)
    else:
        B_h, C_h = B_p, C_p

    # [B, nc, H, C, ...]
    x_dt = (x_p.float() * dt_p.unsqueeze(-1)).view(Bsz, n_chunks, chunk_size, H, P).permute(0, 1, 3, 2, 4)
    B_c = B_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    C_c = C_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    dA_c = dA_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)  # [B, nc, H, C]

    dA_cs = dA_c.cumsum(dim=-1)  # [B, nc, H, C]
    tril_mask = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev))
    # Lower-triangular decay L_mat[i, j] = exp(dA_cs[i] - dA_cs[j]) for i >= j
    diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)
    L_mat = torch.where(tril_mask, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))

    # Intra-chunk output (all chunks in parallel via matmul!)
    CB = torch.matmul(C_c, B_c.transpose(-1, -2)) * L_mat  # [B, nc, H, C, C]
    Y_diag = torch.matmul(CB, x_dt)  # [B, nc, H, C, P]

    # Per-chunk state contribution: sum_j exp(dA_end - dA_cs[j]) * x_dt[j]^T @ B[j] -> [B, nc, H, P, N]
    decay_to_end = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(min=-60.0, max=0.0))  # [B, nc, H, C]
    B_dec = B_c * decay_to_end.unsqueeze(-1)
    chunk_states = torch.matmul(x_dt.transpose(-1, -2), B_dec)  # [B, nc, H, P, N]
    chunk_decay = torch.exp(dA_cs[..., -1].clamp(min=-60.0, max=0.0))  # [B, nc, H]
    decay_from_start = torch.exp(dA_cs.clamp(min=-60.0, max=0.0))  # [B, nc, H, C]

    # Sequential inter-chunk scan (only n_chunks = L/64 steps!)
    S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Y_off_list = []
    for ci in range(n_chunks):
        # Y_off[ci] = (C_c * decay_from_start) @ S_cur^T -> [B, H, C, P]
        C_dec = C_c[:, ci] * decay_from_start[:, ci].unsqueeze(-1)  # [B, H, C, N]
        Y_off_list.append(torch.matmul(C_dec, S_cur.transpose(-1, -2)))
        S_cur = chunk_decay[:, ci, :, None, None] * S_cur + chunk_states[:, ci]

    Y_off = torch.stack(Y_off_list, dim=1)  # [B, nc, H, C, P]
    Y_all = (Y_diag + Y_off).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, P)[:, :L]
    Y_all = Y_all + x.float() * D_skip.float().view(1, 1, H, 1)
    return Y_all.to(orig_dtype), S_cur, log_alpha_total, leverage


def gdn_wy_chunkwise(
    q_in: torch.Tensor,       # [B, L, H, D]
    k_in: torch.Tensor,       # [B, L, H, D]
    v_in: torch.Tensor,       # [B, L, H, D]
    g_in: torch.Tensor,       # [B, L, H] FP32 <= 0
    beta_in: torch.Tensor,    # [B, L, H] FP32 in (0, 1)
    H_in: Optional[torch.Tensor] = None,        # [B, H, D, D] FP32
    g_gap: Optional[torch.Tensor] = None,       # [B, L, H] FP32 <= 0
    write_mask: Optional[torch.Tensor] = None,  # [B, L] FP32 in {0, 1}
    chunk_size: int = 64,
    return_phi: bool = False,
    phi_head_mask: Optional[torch.Tensor] = None,  # [H] bool (only fold Phi for slow heads!)
    return_leverage: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Exact pure-PyTorch chunkwise WY Gated DeltaNet with FP32 T_b solve + single-pass Phi folding!
      q = L2norm(q_in) * D^-0.5, k = L2norm(k_in)
      S_t = exp(g_t) (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T
      o_t = q_t^T S_t
    Returns: (o [B,L,H,D], S_final [B,H,D,D] FP32, log_alpha_total [B,H], Phi_slow [B,n_slow,D,D] or None, leverage [B,L] or None)
    """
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
    log_alpha_total = g.sum(dim=1)  # [B, H]

    beta = beta_in.float() if write_mask is None else (beta_in.float() * write_mask.float().unsqueeze(-1))

    leverage = None
    if return_leverage:
        g_rev = g.sum(dim=1, keepdim=True) - g.cumsum(dim=1)
        alpha_rem = torch.exp(g_rev.clamp(min=-60.0, max=0.0))
        leverage = (alpha_rem * beta * v.norm(dim=-1)).sum(dim=-1)  # [B, L] (||k||_2 == 1)

    # Stream in blocks of <= 512 tokens (8 chunks) so peak temp VRAM stays < 40 MiB even at L=8K-16K on 14.5GB T4!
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
    # [B, nc, H, C, D]
    q_c = q_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    k_c = k_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    v_c = v_p.view(Bsz, n_chunks, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    g_c = g_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)
    b_c = b_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)

    g_cs = g_c.cumsum(dim=-1)  # [B, nc, H, C]
    tril_strict = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=-1)
    tril_inc = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
    eye_c = torch.eye(chunk_size, dtype=torch.float32, device=dev)

    diff = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
    G_strict = torch.where(tril_strict, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))
    G_inc = torch.where(tril_inc, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))

    # Strict lower-triangular WY system (I + A_strict) T_b = I solved in FP32
    KK = torch.matmul(k_c, k_c.transpose(-1, -2))
    A_sys = eye_c + (b_c.unsqueeze(-1) * G_strict * KK)  # [B, nc, H, C, C]
    # Solve (I + A_strict) [u, w] = [beta*v, beta*exp(g_cs)*k] directly (faster than inverting I!)
    rhs_u = b_c.unsqueeze(-1) * v_c
    rhs_w = (b_c * torch.exp(g_cs.clamp(min=-60.0, max=0.0))).unsqueeze(-1) * k_c
    rhs_uw = torch.cat([rhs_u, rhs_w], dim=-1)  # [B, nc, H, C, 2D]
    sol_uw = torch.linalg.solve_triangular(A_sys, rhs_uw, upper=False, unitriangular=True)
    u_c, w_c = sol_uw[..., :D], sol_uw[..., D:]  # [B, nc, H, C, D]

    QK_G = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_inc  # [B, nc, H, C, C]
    exp_g_cs = torch.exp(g_cs.clamp(min=-60.0, max=0.0))      # [B, nc, H, C]
    exp_g_end = torch.exp(g_cs[..., -1].clamp(min=-60.0, max=0.0))  # [B, nc, H]
    k_dec = k_c * torch.exp((g_cs[..., -1:] - g_cs).clamp(min=-60.0, max=0.0)).unsqueeze(-1)

    S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Phi_cur = None
    slow_idx = None
    if return_phi:
        if phi_head_mask is None:
            slow_idx = torch.arange(H, device=dev)
        else:
            slow_idx = torch.nonzero(phi_head_mask, as_tuple=False).squeeze(-1)
        Phi_cur = torch.eye(D, dtype=torch.float32, device=dev).view(1, 1, D, D).expand(Bsz, int(slow_idx.numel()), D, D).clone()

    o_list = []
    for ci in range(n_chunks):
        v_new = u_c[:, ci] - torch.matmul(w_c[:, ci], S_cur)
        o_intra = torch.matmul(QK_G[:, ci], v_new)
        o_inter = torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur)
        o_list.append(o_intra + o_inter)
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)
        if return_phi and slow_idx.numel() > 0:
            # Single-pass O(C * D^2) rank-64 fold using ALREADY-COMPUTED w_c & k_dec!
            # Phi_next = exp(g_end)*Phi - k_dec^T @ (w_c @ Phi)
            w_s = w_c[:, ci, slow_idx]
            kd_s = k_dec[:, ci, slow_idx]
            eg_s = exp_g_end[:, ci, slow_idx]
            w_phi = torch.matmul(w_s, Phi_cur)
            Phi_cur = eg_s[:, :, None, None] * Phi_cur - torch.matmul(kd_s.transpose(-1, -2), w_phi)

    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur, log_alpha_total, Phi_cur, leverage


# ============================================================================
# 2. TWO-STAGE LSE EFFICIENT-ATTENTION (EXACT ON T4 sm_75, ZERO MASK FALLBACK)
# ============================================================================

def _sdpa_lse_t4(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """T4 sm_75 native Efficient-Attention (xFormers CUTLASS) returning exact (out, lse[:, :, :L_q])."""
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


# ============================================================================
# 3. SPAN PACKING WITH 3-TOKEN CAUSAL PRE-ROLL (0 B conv_tails!)
# ============================================================================

def build_preroll_packed_schedule(
    sel_tokens: List[int], L_c: int, k_conv: int = 4
) -> Tuple[List[int], List[int], List[Tuple[int, int]], List[int], int]:
    """
    Given sorted payload token indices `sel_tokens` in [0, L_c):
    Merges adjacent/near tokens (gap <= k_conv-1) into contiguous spans and prepends
    `k_conv-1` causal warm-up tokens (`write_mask=0`, `is_payload=0`) before each span!
    Returns:
      packed_pos:      token positions in [0..L_c) to execute in ONE packed pass
      write_mask:      1 for payload tokens, 0 for causal warm-up tokens
      span_bounds:     [(packed_s, packed_e), ...] for per-span isolated conv1d (zero cross-span bleed!)
      gap_ranges:      [(gap_start, gap_end), ...] in [0..L_c) skipped BEFORE each packed token (list of tuples indexed by packed idx)
      tail_gap_start:  first skipped token after last payload token (for trailing decay [tail_gap_start, L_c))
    """
    sel = sorted(set(int(t) for t in sel_tokens if 0 <= int(t) < L_c))
    if not sel:
        return [], [], [], [], 0

    pad_w = k_conv - 1
    # Merge raw payload intervals whose pre-roll windows overlap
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
    packed_pos: List[int] = []
    write_mask: List[int] = []
    span_bounds: List[Tuple[int, int]] = []
    gap_before: List[Tuple[int, int]] = []  # gap intervals whose decay enters right before packed_pos[i]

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
        p_idx_end = len(packed_pos)
        span_bounds.append((p_idx_start, p_idx_end))
        prev_covered_end = pe

    tail_gap_start = prev_covered_end
    return packed_pos, write_mask, span_bounds, gap_before, tail_gap_start


def select_micro_spans_from_scores(
    scores_1d: np.ndarray,
    L_c: int,
    keep_ratio: float,
    w_head: int = 8,
    w_tail: int = 8,
    span_w: int = 12,
    include_tail: bool = True,
) -> List[int]:
    """Selects contiguous micro-spans of width `span_w` + opening seam `w_head` + optional `w_tail` to hit exact `keep_ratio`."""
    target = max(w_head + (w_tail if include_tail else 0), min(L_c, int(round(keep_ratio * L_c))))
    if target >= L_c:
        return list(range(L_c))
    used = np.zeros(L_c, dtype=bool)
    used[: min(w_head, L_c)] = True
    if include_tail and w_tail > 0:
        used[max(0, L_c - w_tail) :] = True

    rem = target - int(used.sum())
    if rem > 0:
        # Greedily place contiguous micro-spans maximizing sum of scores in non-overlapping windows
        sc = np.asarray(scores_1d, dtype=np.float64)
        n_blocks = max(1, (rem + span_w - 1) // span_w)
        # Prefix sums for O(L_c) window scoring
        for _ in range(n_blocks):
            w = min(span_w, target - int(used.sum()))
            if w <= 0:
                break
            best_s, best_v = -1, -1e30
            # Step by 2 for speed on long chunks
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
                # Fill remaining individually
                for idx in np.argsort(-sc):
                    if not used[idx]:
                        used[idx] = True
                        if int(used.sum()) >= target:
                            break
                break
    return np.nonzero(used)[0].tolist()


def apply_span_isolated_conv1d(
    conv_layer: torch.nn.Conv1d,
    x_bcl: torch.Tensor,  # [B, C, L_pack]
    span_bounds: List[Tuple[int, int]],
    conv_prev_first: Optional[torch.Tensor] = None,  # [B, C, k-1] used ONLY if span 0 starts at pos 0
    first_pos_is_zero: bool = True,
) -> torch.Tensor:
    """
    Runs causal conv1d cleanly per packed span so distant spans NEVER bleed into each other!
    """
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
# 4. UNIFIED HYBRID MODEL ADAPTER (SUPPORTS BOTH GRANITE-4.0-H AND QWEN3.5-4B)
# ============================================================================

class HybridAdapter:
    """
    Clean, zero-duplication hybrid execution engine supporting:
      - `granite`: ibm-granite/granite-4.0-h-micro (36 Mamba-2 + 4 NoPE Full-Attn)
      - `qwen35`:  Qwen/Qwen3.5-4B                 (24 GDN     + 8 RoPE Full-Attn)
    """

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
            self.first_attn_layer = self.attn_layers[0]  # L5
            self.embed_mult = float(getattr(self.lm, "embedding_multiplier", 1.0))
            self.logits_scale = float(getattr(model, "logits_scaling", 1.0))
            self.use_rope = (getattr(self.lm, "rotary_emb", None) is not None)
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
            self.first_attn_layer = self.attn_layers[0]  # L3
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

    def _rope_cos_sin(self, x_ref: torch.Tensor, pos_1d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
        L = K.shape[2]
        dpos = torch.full((L,), int(delta_pos), dtype=torch.long, device=K.device)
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

    def empty_state(self, B: int = 1) -> Tuple[Dict[int, torch.Tensor], Dict[int, Optional[torch.Tensor]], Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        Hs, Cs, KVs = {}, {}, {}
        for li in self.rec_layers:
            Hs[li] = torch.zeros((B, self.n_rec_heads, self.rec_d1, self.rec_d2), dtype=torch.float32, device=self.dev)
            Cs[li] = None
        for li in self.attn_layers:
            a = self.layers[li].self_attn
            nkv = int(self.cfg.num_key_value_heads)
            hd = int(getattr(a, "head_dim", self.cfg.hidden_size // self.cfg.num_attention_heads))
            dt = self.lm.embed_tokens.weight.dtype
            KVs[li] = (
                torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev),
                torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev),
            )
        return Hs, Cs, KVs

    @torch.inference_mode()
    def run_rec_layer(
        self,
        li: int,
        h: torch.Tensor,
        H_in: torch.Tensor,
        conv_prev: Optional[torch.Tensor],
        span_bounds: Optional[List[Tuple[int, int]]] = None,
        first_pos_is_zero: bool = True,
        g_gap: Optional[torch.Tensor] = None,
        write_mask: Optional[torch.Tensor] = None,
        capture_meta: bool = False,
        return_phi: bool = False,
        phi_head_mask: Optional[torch.Tensor] = None,
        return_leverage: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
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
            y_flat = m.norm(y.reshape(Bsz, L, m.intermediate_size), gate)
            out = m.out_proj(y_flat.to(xn.dtype))
            h_mid = residual + out * float(layer.residual_multiplier)
            h_out = self._mlp_block(layer, h_mid)
            if capture_meta:
                dA = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                meta = {"dA": dA.detach(), "x": x_h.detach(), "B": B_h.detach(), "C": C_h.detach(), "dt": dt.detach(), "A": A.detach(), "D": m.D.detach(), "log_alpha": log_a.detach()}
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
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_mid = residual + m.out_proj(normed.reshape(Bsz, L, -1))
        h_out = self._mlp_block(layer, h_mid)
        if capture_meta:
            meta = {"dA": g.clamp(min=-60.0, max=0.0).detach(), "q_hv": q_hv.detach(), "k_hv": k_hv.detach(), "v_hv": v_hv.detach(), "g": g.detach(), "beta": beta.detach(), "log_alpha": log_a.detach()}
        else:
            meta = {"log_alpha": log_a.detach()}
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach()
        if lev is not None:
            meta["leverage"] = lev.detach()
        return h_out, H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(
        self,
        li: int,
        h: torch.Tensor,
        sel_local_idx: Optional[torch.Tensor],
        cur_p: int,
        K_pref: torch.Tensor,
        V_pref: torch.Tensor,
        K_doc_shifted: Optional[torch.Tensor] = None,
        V_doc_ref: Optional[torch.Tensor] = None,
        compute_peak_cross: bool = False,
        prev_doc_range: Optional[Tuple[int, int]] = None,
        write_mask: Optional[torch.Tensor] = None,  # if packed preroll, only update payload KV!
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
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
            K_doc = K_doc_shifted.clone()
            V_doc = V_doc_ref.clone()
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
            # Strip in 512-query blocks to keep T4 VRAM tiny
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
                    if lse_all is not None:
                        pks.append((ml - lse_all[0:1, :, qs:qe]).exp().amax(dim=1)[0])
                    else:
                        pks.append(ml.amax(dim=1)[0])
                peak_cross = torch.cat(pks, dim=0)

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        if self.family == "granite":
            h_mid = residual + out * float(layer.residual_multiplier)
        else:
            h_mid = residual + out
        h_out = self._mlp_block(layer, h_mid)
        return h_out, K_all, V_all, peak_cross

    @torch.inference_mode()
    def full_prefill(
        self,
        ids: torch.Tensor,
        Hs_in: Optional[Dict[int, torch.Tensor]] = None,
        Cs_in: Optional[Dict[int, Optional[torch.Tensor]]] = None,
        KVs_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        start_pos: int = 0,
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, Optional[torch.Tensor]], Dict[int, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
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
    def greedy_decode(
        self,
        Hs: Dict[int, torch.Tensor],
        Cs: Dict[int, Optional[torch.Tensor]],
        KVs: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        q_ids: torch.Tensor,
        start_pos: int,
        max_new: int = 24,
    ) -> Tuple[str, List[int], torch.Tensor]:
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
# 5. SHARED CHUNK COMPILER (COMPILES ONCE PER CHUNK -> SHARES ACROSS ALL 8 CACHED METHODS!)
# ============================================================================

@torch.inference_mode()
def compile_chunk_shared(
    adp: HybridAdapter,
    c_ids: torch.Tensor,           # [1, L_c]
    anchor_state: Tuple[Dict, Dict, Dict, int],  # (Hs_A, Cs_A, KVs_A, L_A)
    keep_ratio: float = 0.12,
    tau_fast: float = 0.03,
    r_s: int = 16,
    r_dt: int = 16,
    need_hypic_zero: bool = True,
) -> Dict[str, Any]:
    """
    Compiles a chunk for:
      - Anchor-conditioned pass (P1, P2, P3-Offline, P3-Decoupled-Dual, CacheBlend-Freeze)
      - Optional zero-start pass (faithful HYPIC S_0=0 and faithful LinearKV S_local^K)
    Computes exact zero-double-count Helmholtz complement S_tilde_{C, S_bar} via single-pass
    extraction (no extra model weight pass!).
    """
    Hs_A, Cs_A, KVs_A, L_A = anchor_state
    L_c = int(c_ids.shape[1])
    dev = adp.dev

    # --- A. Anchor-conditioned 1-pass forward ---
    h = adp.embed(c_ids)
    kv_doc_A: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    rec_meta_A: Dict[int, Dict[str, Any]] = {}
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
            alpha_c = torch.exp(meta["log_alpha"][0])  # [H]
            slow_mask = alpha_c >= tau_fast
            slow_idx = torch.nonzero(slow_mask, as_tuple=False).squeeze(-1)

            # Exact Anchor-Quotient state S_tilde_C = S_{A||C} - T_C @ S_A
            if adp.family == "granite":
                S_tilde_full = Ho[0] - alpha_c[:, None, None] * Hs_A[li][0]  # [H, P, N]
                Phi_slow = None
            else:
                Phi_all = meta["Phi"][0]  # [H, D, D]
                S_tilde_full = Ho[0] - torch.bmm(Phi_all, Hs_A[li][0])       # [H, D, D]
                Phi_slow = Phi_all[slow_idx] if slow_idx.numel() > 0 else torch.empty((0, adp.rec_d1, adp.rec_d2), device=dev)
                del meta["Phi"]

            # Offload temporary compile-only tensors to CPU for long chunks (L_c >= 1024) -> cuts peak VRAM 10x on 14.5GB T4!
            off_cpu = (L_c >= 1024)
            raw_keep = {k: (v.cpu() if off_cpu else v) for k, v in meta.items() if k not in ("dA", "log_alpha", "leverage", "Phi")}
            rec_meta_A[li] = {
                "dA": (meta["dA"][0].cpu() if off_cpu else meta["dA"][0]),
                "S_tilde_full": (S_tilde_full.cpu() if off_cpu else S_tilde_full),
                "alpha_c": alpha_c,
                "slow_idx": slow_idx,
                "Phi_slow": (Phi_slow.cpu() if (off_cpu and Phi_slow is not None) else Phi_slow),
                "end_conv": co,
                "raw": raw_keep,
                "off_cpu": off_cpu,
            }
            if "leverage" in meta:
                lv = meta["leverage"][0]
                lev_accum = lev_accum + lv / lv.mean().clamp(min=1e-6)
            del S_tilde_full, Phi_slow, meta
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            kv_doc_A[li] = (Ka[:, :, L_A:, :].clone(), Va[:, :, L_A:, :].clone())
            if li == adp.first_attn_layer:
                h_ref_first_attn = h[0].detach().clone()

    # --- B. Build static offline Adjoint skeleton S_stat (12% for P3-Offline, 8% for P3-Dual) ---
    lev_np = lev_accum.detach().cpu().numpy()
    sel_12 = select_micro_spans_from_scores(lev_np, L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12, include_tail=True)
    sel_08 = select_micro_spans_from_scores(lev_np, L_c, keep_ratio=max(0.06, keep_ratio * 0.67), w_head=8, w_tail=6, span_w=10, include_tail=True)

    def build_p3_pack(sel_list: List[int]) -> Dict[str, Any]:
        p_pos, w_mask, s_bounds, g_before, tail_s = build_preroll_packed_schedule(sel_list, L_c, k_conv=adp.k_conv)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)  # [1, L_p]
        L_p = len(p_pos)

        g_gaps_pack: Dict[int, torch.Tensor] = {}
        g_tail_pack: Dict[int, torch.Tensor] = {}
        comp_pack: Dict[int, Dict[str, Any]] = {}
        dt_pack: Dict[int, Dict[str, Any]] = {}
        slow_idx_pack: Dict[int, torch.Tensor] = {}

        for li in adp.rec_layers:
            rm = rec_meta_A[li]
            dA = rm["dA"].to(dev)  # [L_c, H]
            dA_cs_all = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))  # [L_c+1, H]
            # Exact gap decay before each packed token
            gg = torch.zeros((L_p, adp.n_rec_heads), dtype=torch.float32, device=dev)
            for idx_p, (gs, ge) in enumerate(g_before):
                if ge > gs:
                    gg[idx_p] = dA_cs_all[ge] - dA_cs_all[gs]
            gt = dA_cs_all[L_c] - dA_cs_all[tail_s]  # [H]

            slow_idx = rm["slow_idx"]
            slow_idx_pack[li] = slow_idx.to(torch.int16)
            g_gaps_pack[li] = gg.half()
            g_tail_pack[li] = gt.half()

            if slow_idx.numel() == 0:
                comp_pack[li] = {"mode": "empty", "shape": [0, adp.rec_d1, adp.rec_d2], "u_q": torch.empty(0, dtype=torch.int8, device=dev)}
                if adp.family == "qwen35":
                    dt_pack[li] = {"mode": "empty", "shape": [0, adp.rec_d1, adp.rec_d2], "u_q": torch.empty(0, dtype=torch.int8, device=dev)}
                continue

            # Compute exact offline skeleton contribution S_{C, S}^off using ALREADY-EXTRACTED Anchor projections (ZERO model weight FLOPs!)
            raw = rm["raw"]
            p_idx_raw = p_pos_t.cpu() if rm.get("off_cpu", False) else p_pos_t
            S_tf = rm["S_tilde_full"].to(dev)
            if adp.family == "granite":
                _, S_skel_off, _, _ = mamba2_ssd_chunkwise(
                    raw["x"][:, p_idx_raw].to(dev), raw["B"][:, p_idx_raw].to(dev), raw["C"][:, p_idx_raw].to(dev),
                    raw["dt"][:, p_idx_raw].to(dev), raw["A"].to(dev), raw["D"].to(dev),
                    H_in=None, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
                )
                S_skel_off_end = torch.exp(gt.clamp(min=-60.0, max=0.0))[:, None, None] * S_skel_off[0]
                S_comp_slow = S_tf[slow_idx] - S_skel_off_end[slow_idx]
                comp_pack[li] = quantize_lowrank_int8(S_comp_slow, rank=r_s)
            else:
                smask = torch.zeros((adp.n_rec_heads,), dtype=torch.bool, device=dev)
                smask[slow_idx] = True
                _, S_skel_off, _, Phi_skel_slow, _ = gdn_wy_chunkwise(
                    raw["q_hv"][:, p_idx_raw].to(dev), raw["k_hv"][:, p_idx_raw].to(dev), raw["v_hv"][:, p_idx_raw].to(dev),
                    raw["g"][:, p_idx_raw].to(dev), raw["beta"][:, p_idx_raw].to(dev),
                    H_in=None, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
                    return_phi=True, phi_head_mask=smask,
                )
                exp_gt_s = torch.exp(gt[slow_idx].clamp(min=-60.0, max=0.0))[:, None, None]
                S_comp_slow = S_tf[slow_idx] - exp_gt_s * S_skel_off[0, slow_idx]
                dT_slow = rm["Phi_slow"].to(dev) - exp_gt_s * Phi_skel_slow[0]
                comp_pack[li] = quantize_lowrank_int8(S_comp_slow, rank=r_s)
                dt_pack[li] = quantize_lowrank_int8(dT_slow, rank=r_dt)
            del S_tf

        return {
            "sel_list": sel_list,
            "packed_pos": p_pos_t.to(torch.int32),
            "write_mask": w_mask_t.to(torch.uint8),
            "span_bounds": s_bounds,
            "g_gaps": g_gaps_pack,
            "g_tail": g_tail_pack,
            "slow_idx": slow_idx_pack,
            "comp": comp_pack,
            "dT": dt_pack,
        }

    p3_12 = build_p3_pack(sel_12)
    p3_08 = build_p3_pack(sel_08)

    # P1 pack (Anchor-Quotient + low-rank INT8 full S_tilde & Phi for slow heads, w=8 seam)
    p1_pack = {"slow_idx": {}, "S_tilde": {}, "Phi": {}, "alpha": {}}
    dA_per_layer = {}
    for li in adp.rec_layers:
        rm = rec_meta_A[li]
        si = rm["slow_idx"]
        p1_pack["slow_idx"][li] = si.to(torch.int16)
        p1_pack["alpha"][li] = rm["alpha_c"].half()
        p1_pack["S_tilde"][li] = quantize_lowrank_int8(rm["S_tilde_full"].to(dev), rank=r_s)
        if adp.family == "qwen35":
            p1_pack["Phi"][li] = quantize_lowrank_int8(rm["Phi_slow"].to(dev), rank=r_dt) if si.numel() > 0 else {"mode": "empty", "shape": [0, adp.rec_d1, adp.rec_d2], "u_q": torch.empty(0, dtype=torch.int8, device=dev)}
        # Keep only compact dA_cs for P2-Online gap queries during NB0 shootout
        dA_per_layer[li] = rm["dA"].to(dev).half()
        rm["raw"].clear()
        rm["S_tilde_full"] = None
        rm["Phi_slow"] = None
    if L_c >= 1024:
        torch.cuda.empty_cache()

    # --- C. Faithful Zero-Start Pass for HYPIC (S_0=0) and LinearKV (S_local^K) ---
    hypic_S0, hypic_Phi, hypic_alpha, hypic_kv, hypic_conv = {}, {}, {}, {}, {}
    if need_hypic_zero:
        Hs_z, Cs_z, KVs_z = adp.empty_state(1)
        hz = adp.embed(c_ids)
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_z[li], Cs_z[li], return_phi=(adp.family == "qwen35"))
                hypic_S0[li] = Ho[0].half()
                hypic_alpha[li] = torch.exp(meta["log_alpha"][0]).half()
                hypic_conv[li] = co
                if adp.family == "qwen35":
                    hypic_Phi[li] = meta["Phi"][0].half()
            else:
                Kp, Vp = KVs_z[li]
                hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, 0, Kp, Vp)
                hypic_kv[li] = (Ka.clone(), Va.clone())

    return {
        "ids": c_ids,
        "len": L_c,
        "kv_doc_A": kv_doc_A,
        "h_ref_first_attn": h_ref_first_attn,
        "dA_half": dA_per_layer,
        "end_conv_A": {li: rec_meta_A[li]["end_conv"] for li in adp.rec_layers},
        "p3_12": p3_12,
        "p3_08": p3_08,
        "p1": p1_pack,
        "hypic_S0": hypic_S0,
        "hypic_Phi": hypic_Phi,
        "hypic_alpha": hypic_alpha,
        "hypic_kv": hypic_kv,
        "hypic_conv": hypic_conv,
    }


# ============================================================================
# 6. ALL 8 CACHED SPLICE ENGINES (FAITHFUL BASELINES + P1 + P2 + P3 + P3-DUAL)
# ============================================================================

@torch.inference_mode()
def splice_p3_offline(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_A: int, pack_key: str = "p3_12", use_complement: bool = True):
    """
    P3-Offline (`Helmholtz-PIC`):
      - COMPLETELY SKIPS full-chunk L0..L3 / L0..L5 screening!
      - Runs ONE packed chunkwise SSD/GDN pass over static 12% Adjoint skeleton across ALL layers!
      - Folds zero-double-count slow-head INT8 complement (+ GDN rank-16 shared-Q_K dT) once at chunk end!
    """
    pk = pc[pack_key]
    p_pos = pk["packed_pos"].to(torch.long)
    w_mask = pk["write_mask"].to(torch.float32)  # [1, L_p]
    s_bounds = pk["span_bounds"]
    first_zero = (int(p_pos[0].item()) == 0)

    h = adp.embed(pc["ids"][:, p_pos])
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            H_in_li = Hs[li]
            gg = pk["g_gaps"][li].float().unsqueeze(0)
            h, H_skel, co, _ = adp.run_rec_layer(
                li, h, H_in_li, Cs[li],
                span_bounds=s_bounds, first_pos_is_zero=first_zero,
                g_gap=gg, write_mask=w_mask,
            )
            gt = pk["g_tail"][li].float()
            H_out = torch.exp(gt.clamp(min=-60.0, max=0.0))[None, :, None, None] * H_skel
            if use_complement:
                si = pk["slow_idx"][li].to(torch.long)
                if si.numel() > 0:
                    S_comp = dequantize_lowrank_int8(pk["comp"][li], adp.dev)
                    H_out[:, si] = H_out[:, si] + S_comp.unsqueeze(0)
                    if adp.family == "qwen35":
                        dT = dequantize_lowrank_int8(pk["dT"][li], adp.dev)
                        H_out[:, si] = H_out[:, si] + torch.matmul(dT.unsqueeze(0), H_in_li[:, si])
            Hs[li] = H_out
            Cs[li] = pc["end_conv_A"][li] if (int(p_pos[-1].item()) < pc["len"] - 1) else co
        else:
            Kd, Vd = pc["kv_doc_A"][li]
            Ks = adp.shift_kv_rope(Kd, cur_p - L_A)
            Kp, Vp = KVs[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, p_pos, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask)
            KVs[li] = (Ka, Va)


@torch.inference_mode()
def splice_p3_decoupled_dual(
    adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_A: int, L_sys: int, q_ids: torch.Tensor
):
    """
    P3-Decoupled-Dual (100% Causal, ZERO linear double-counting!):
      - Runs static 8% offline recurrent skeleton + exact slow-head complement across ALL layers (p3_08).
      - Additionally refreshes an extra 4% query-salient tokens ONLY in Full-Attn layers via lightweight
        query-to-cached-key attention (NEVER injected twice into recurrent layers!).
    """
    # Step 1: exact 8% static Helmholtz-PIC pass
    splice_p3_offline(adp, Hs, Cs, KVs, pc, cur_p=cur_p, L_A=L_A, pack_key="p3_08", use_complement=True)
    # Step 2: select 4% non-overlapping query-critical tokens at first_attn_layer using cached K
    L_c = pc["len"]
    used_set = set(pc["p3_08"]["sel_list"])
    n_extra = max(4, int(round(0.04 * L_c)))
    li0 = adp.first_attn_layer
    a0 = adp.layers[li0].self_attn
    # Embed query tokens and score against cached chunk keys at li0 (tiny O(L_q * L_c) matmul)
    hq = adp.embed(q_ids)
    # Run lightweight norm + q_proj on q_ids (proxy score) combined with h_ref norm
    Kd0, _ = pc["kv_doc_A"][li0]  # [1, nkv, L_c, hd]
    # Score chunk tokens by max key norm & cosine to mean query projection
    xn_q = adp.layers[li0].input_layernorm(hq)
    qp = a0.q_proj(xn_q)
    nh, nkv = int(adp.cfg.num_attention_heads), int(adp.cfg.num_key_value_heads)
    hd = int(getattr(a0, "head_dim", adp.cfg.hidden_size // nh))
    q_raw = torch.chunk(qp.view(1, q_ids.shape[1], nh, 2 * hd), 2, dim=-1)[0] if qp.shape[-1] == 2 * nh * hd else qp.view(1, q_ids.shape[1], nh, hd)
    if getattr(a0, "q_norm", None) is not None:
        q_raw = a0.q_norm(q_raw)
    q_b = q_raw.transpose(1, 2)  # [1, nh, L_q, hd]
    K_rep = Kd0.repeat_interleave(nh // nkv, dim=1)  # [1, nh, L_c, hd]
    sc = torch.matmul(q_b.float(), K_rep.float().transpose(-1, -2)).amax(dim=2).amax(dim=1)[0].cpu().numpy()
    extra = [int(i) for i in np.argsort(-sc) if int(i) not in used_set][:n_extra]
    extra.sort()
    if not extra:
        return
    ext_t = torch.tensor(extra, dtype=torch.long, device=adp.dev)
    # Recompute ONLY those 4% tokens through Full-Attn KV update (using h_ref_first_attn as clean starting point at li0!)
    h_ext = adp.embed(pc["ids"][:, ext_t])
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            # Lightweight local MLP/norm pass without touching recurrent state Hs[li]!
            layer = adp.layers[li]
            h_ext = adp._mlp_block(layer, h_ext)
        else:
            Kp_full, Vp_full = KVs[li]
            Kp_prev, Vp_prev = Kp_full[:, :, :cur_p, :], Vp_full[:, :, :cur_p, :]
            K_doc_cur, V_doc_cur = Kp_full[:, :, cur_p : cur_p + L_c, :], Vp_full[:, :, cur_p : cur_p + L_c, :]
            h_ext, Ka, Va, _ = adp.run_attn_layer(li, h_ext, ext_t, cur_p, Kp_prev, Vp_prev, K_doc_cur, V_doc_cur)
            KVs[li] = (Ka, Va)


@torch.inference_mode()
def splice_online_selector_base(
    adp: HybridAdapter,
    Hs, Cs, KVs,
    pc: Dict,
    cur_p: int,
    L_A: int,
    L_sys: int,
    keep_ratio: float,
    rec_mode: str,   # "chronos_warped" (P2), "freeze" (CacheBlend-Freeze), "linearkv" (LinearKV f_last), "hypic_plus"
    is_last_chunk: bool = False,
):
    """
    Runs exact L0..first_attn_layer online screening (FA2-LSE post-softmax PeakAttn + L_first Drift),
    selects exact `keep_ratio` tokens, then executes deep layers according to `rec_mode` at STRICTLY MATCHED budget!
    """
    L_c = pc["len"]
    dev = adp.dev
    h = adp.embed(pc["ids"])
    peak_cross = None
    for li in range(adp.first_attn_layer + 1):
        if li in adp.rec_set:
            h, Ho, co, _ = adp.run_rec_layer(li, h, Hs[li], Cs[li])
            Hs[li], Cs[li] = Ho, co
        else:
            Kp, Vp = KVs[li]
            h, Ka, Va, peak_cross = adp.run_attn_layer(
                li, h, None, cur_p, Kp, Vp,
                compute_peak_cross=True, prev_doc_range=(L_sys, cur_p),
            )
            KVs[li] = (Ka, Va)

    # Identical FA2-LSE PeakAttn + Drift selector for P2, CacheBlend-Freeze, LinearKV, and HYPIC+!
    href = pc["h_ref_first_attn"].float()
    dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
    if peak_cross is not None:
        comb = 0.5 * ((dr - dr.mean()) / dr.std().clamp(min=1e-6)) + 0.5 * ((peak_cross - peak_cross.mean()) / peak_cross.std().clamp(min=1e-6))
    else:
        comb = dr
    sel_list = select_micro_spans_from_scores(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=8, w_tail=8, span_w=12, include_tail=True)
    p_pos, w_mask, s_bounds, g_before, tail_s = build_preroll_packed_schedule(sel_list, L_c, k_conv=adp.k_conv)
    p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
    w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
    first_zero = (p_pos[0] == 0)

    h_sel = h[:, p_pos_t, :]
    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            if rec_mode == "chronos_warped":
                dA = pc["dA_half"][li].float()
                dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
                gg = torch.zeros((len(p_pos), adp.n_rec_heads), dtype=torch.float32, device=dev)
                for idx_p, (gs, ge) in enumerate(g_before):
                    if ge > gs:
                        gg[idx_p] = dA_cs[ge] - dA_cs[gs]
                gt = dA_cs[L_c] - dA_cs[tail_s]
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hs[li], Cs[li],
                    span_bounds=s_bounds, first_pos_is_zero=first_zero,
                    g_gap=gg.unsqueeze(0), write_mask=w_mask_t,
                )
                Hs[li] = torch.exp(gt.clamp(min=-60.0, max=0.0))[None, :, None, None] * Ho
                Cs[li] = pc["end_conv_A"][li] if (p_pos[-1] < L_c - 1) else co
            elif rec_mode == "freeze":
                # Faithful CacheBlend-NoMonoid-Freeze: runs selected spans with NO gap decay/monoid
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hs[li], Cs[li],
                    span_bounds=s_bounds, first_pos_is_zero=first_zero,
                    g_gap=None, write_mask=w_mask_t,
                )
                Hs[li] = Ho
                Cs[li] = pc["end_conv_A"][li] if (p_pos[-1] < L_c - 1) else co
            elif rec_mode == "linearkv":
                # Faithful LinearKV (arXiv:2608.11231): decouples linear layers -> uses f_last = S_local^K!
                # Selected spans advance h_sel through layer for downstream Full-Attn, while final recurrent state = S_local^K on last chunk!
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hs[li], Cs[li],
                    span_bounds=s_bounds, first_pos_is_zero=first_zero,
                    g_gap=None, write_mask=w_mask_t,
                )
                if is_last_chunk:
                    Hs[li] = pc["hypic_S0"][li].float().unsqueeze(0)
                    Cs[li] = pc["hypic_conv"][li]
                else:
                    Hs[li] = Ho
                    Cs[li] = pc["hypic_conv"][li]
            elif rec_mode == "hypic_plus":
                # Faithful HYPIC exact composition + CacheBlend 12% Full-Attn repair
                h_sel, _, _, _ = adp.run_rec_layer(
                    li, h_sel, Hs[li], Cs[li],
                    span_bounds=s_bounds, first_pos_is_zero=first_zero,
                    g_gap=None, write_mask=w_mask_t,
                )
                if adp.family == "granite":
                    Hs[li] = pc["hypic_alpha"][li].float()[None, :, None, None] * Hs[li] + pc["hypic_S0"][li].float().unsqueeze(0)
                else:
                    Hs[li] = torch.matmul(pc["hypic_Phi"][li].float().unsqueeze(0), Hs[li]) + pc["hypic_S0"][li].float().unsqueeze(0)
                Cs[li] = pc["hypic_conv"][li]
        else:
            Kd, Vd = (pc["hypic_kv"][li] if rec_mode in ("linearkv", "hypic_plus") else pc["kv_doc_A"][li])
            pos_off = cur_p if rec_mode in ("linearkv", "hypic_plus") else (cur_p - L_A)
            Ks = adp.shift_kv_rope(Kd, pos_off)
            Kp, Vp = KVs[li]
            h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
            KVs[li] = (Ka, Va)


@torch.inference_mode()
def splice_seam_monoid(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_A: int, mode: str = "hypic_w8", seam_w: int = 8):
    """
    Faithful `HYPIC (w=8)` (zero-start S_0=0) AND `P1 (GaugeMonoid-SpecWY)` (Anchor-Quotient + low-rank INT8, w=8 seam).
    """
    L_c = pc["len"]
    w = min(seam_w, L_c)
    seam_idx = torch.arange(w, dtype=torch.long, device=adp.dev)
    h = adp.embed(pc["ids"][:, :w])
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            # Advance hidden states on seam tokens for Full-Attn boundary repair
            h, _, _, _ = adp.run_rec_layer(li, h, Hs[li], Cs[li])
            if mode == "hypic_w8":
                if adp.family == "granite":
                    Hs[li] = pc["hypic_alpha"][li].float()[None, :, None, None] * Hs[li] + pc["hypic_S0"][li].float().unsqueeze(0)
                else:
                    Hs[li] = torch.matmul(pc["hypic_Phi"][li].float().unsqueeze(0), Hs[li]) + pc["hypic_S0"][li].float().unsqueeze(0)
                Cs[li] = pc["hypic_conv"][li]
            elif mode == "p1_gauge_specwy":
                p1 = pc["p1"]
                S_t = dequantize_lowrank_int8(p1["S_tilde"][li], adp.dev).unsqueeze(0)  # [1, H, d1, d2]
                si = p1["slow_idx"][li].to(torch.long)
                H_new = S_t.clone()
                if si.numel() > 0:
                    if adp.family == "granite":
                        al = p1["alpha"][li].float()[si]
                        H_new[:, si] = H_new[:, si] + al[None, :, None, None] * Hs[li][:, si]
                    else:
                        Phi_s = dequantize_lowrank_int8(p1["Phi"][li], adp.dev).unsqueeze(0)
                        H_new[:, si] = H_new[:, si] + torch.matmul(Phi_s, Hs[li][:, si])
                Hs[li] = H_new
                Cs[li] = pc["end_conv_A"][li]
        else:
            Kd, Vd = (pc["hypic_kv"][li] if mode == "hypic_w8" else pc["kv_doc_A"][li])
            pos_off = cur_p if mode == "hypic_w8" else (cur_p - L_A)
            Ks = adp.shift_kv_rope(Kd, pos_off)
            Kp, Vp = KVs[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, seam_idx, cur_p, Kp, Vp, Ks, Vd)
            KVs[li] = (Ka, Va)


# ============================================================================
# 7. REAL PUBLIC BENCHMARK LOADERS (LongBench 2WikiMQA + RULER-VT + RULER-CWE)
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
        prec = ns / len(p_toks)
        rec = ns / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def load_longbench_2wikimqa(n_samples: int = 30) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Loads official THUDM/LongBench 2wikimqa.jsonl directly from HF data.zip (immune to datasets script deprecation!)."""
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items = []
    prose_pool = []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for idx, line in enumerate(f):
                row = json.loads(line.decode("utf-8"))
                ctx = row["context"]
                # Split into natural Wikipedia passages
                parts = re.split(r"\n(?=Passage \d+:)", ctx.strip())
                if len(parts) < 4:
                    words = ctx.split()
                    step = max(120, len(words) // 6)
                    parts = [" ".join(words[i : i + step]) for i in range(0, len(words), step)]
                # Group passages into K = 5..6 clean chunks (~500-900 words total -> ~4K tokens)
                if idx < n_samples:
                    chunks = []
                    per_g = max(1, len(parts) // 6)
                    for i in range(0, len(parts), per_g):
                        chunks.append("\n".join(parts[i : i + per_g]))
                    if len(chunks) > 6:
                        chunks = chunks[:5] + ["\n".join(chunks[5:])]
                    items.append({
                        "id": f"2wikimqa_{idx}",
                        "chunks": chunks,
                        "question": row["input"].strip(),
                        "answers": row["answers"],
                    })
                if len(prose_pool) < 400:
                    for p in parts:
                        for sent in re.split(r"(?<=[.!?])\s+", p.strip()):
                            if 60 <= len(sent) <= 260 and "Passage" not in sent:
                                prose_pool.append(sent)
    return items, prose_pool


def build_ruler_vt_samples(prose_pool: List[str], n_samples: int = 30, n_chunks: int = 6, words_per_chunk: int = 430) -> List[Dict[str, Any]]:
    """
    Official-style RULER Variable Tracking (4K, real Wikipedia prose from LongBench — ZERO repeated boilerplate!).
    A 4-hop chain (V0 = 5-digit int -> V1 = V0 -> V2 = V1 -> V3 = V2) is spread across chunks 0..4,
    with 2 distractor chains! Tests cross-chunk multi-hop state tracking across chunks 1..K-1.
    """
    rng = np.random.default_rng(202612)
    items = []
    var_pool = [f"{a}{b}" for a in "ABCDEFGHJKLMNPQRSTVWXYZ" for b in "123456789"]
    for i in range(n_samples):
        vnames = rng.choice(var_pool, size=12, replace=False).tolist()
        vals = [int(rng.integers(10000, 99999)) for _ in range(3)]
        # Build 3 chains of length 4 (target = chain 0)
        chains = [
            [f"VAR {vnames[0]} = {vals[0]}.", f"VAR {vnames[1]} = {vnames[0]}.", f"VAR {vnames[2]} = {vnames[1]}.", f"VAR {vnames[3]} = {vnames[2]}."],
            [f"VAR {vnames[4]} = {vals[1]}.", f"VAR {vnames[5]} = {vnames[4]}.", f"VAR {vnames[6]} = {vnames[5]}.", f"VAR {vnames[7]} = {vnames[6]}."],
            [f"VAR {vnames[8]} = {vals[2]}.", f"VAR {vnames[9]} = {vnames[8]}.", f"VAR {vnames[10]} = {vnames[9]}.", f"VAR {vnames[11]} = {vnames[10]}."],
        ]
        # Place hop h in chunk h (0, 1, 2, 3) plus extra prose chunks 4, 5
        chunks = []
        for c in range(n_chunks):
            sents = []
            wc = 0
            while wc < words_per_chunk:
                s = prose_pool[int(rng.integers(0, len(prose_pool)))]
                sents.append(s)
                wc += len(s.split())
            if c < 4:
                for ch_idx in range(3):
                    pos = int(rng.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                    sents.insert(pos, chains[ch_idx][c])
            chunks.append(f"[Document {c+1}]\n" + " ".join(sents))
        items.append({
            "id": f"ruler_vt_{i}",
            "chunks": chunks,
            "question": f"Find all variables assigned the value {vals[0]}. List ONLY the 4 variable names separated by commas (e.g., A1, B2, C3, D4).",
            "target_vars": vnames[:4],
            "target_val": str(vals[0]),
            "query_var": vnames[3],
        })
    return items


def build_ruler_cwe_samples(n_samples: int = 30, n_chunks: int = 6, words_per_chunk: int = 420) -> List[Dict[str, Any]]:
    """
    Official-style RULER Common Words Extraction (4K, distributed uniformly across K=6 chunks!).
    5 frequent target words (each appearing 30x = 5x per chunk!) mixed with 220 rare words (appearing 2-3x total).
    Directly stress-tests global frequency aggregation across ALL chunks 1..K-1!
    """
    rng = np.random.default_rng(202699)
    # Clean distinct English vocabulary (280 words)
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
        "hedge", "hefty", "heist", "helix", "hello", "hence", "heron", "hilly", "hinge", "hippo",
        "hitch", "hoard", "hobby", "hoist", "holly", "homer", "honey", "honor", "horde", "horny",
        "horse", "hotel", "hound", "house", "hovel", "hover", "howdy", "human", "humid", "humor",
        "humph", "humus", "hunch", "hunky", "hurry", "husky", "hussy", "hutch", "hydro", "hyena",
    ]
    items = []
    for i in range(n_samples):
        perm = rng.permutation(len(base_vocab))
        freq_words = [base_vocab[j] for j in perm[:5]]
        rare_words = [base_vocab[j] for j in perm[5:245]]
        # Put 4 of the 5 frequent words heavily in chunks 0..4 and slightly in chunk 5 so f_last ALONE misses them!
        all_words = []
        for c in range(n_chunks):
            cw = []
            # Each frequent word appears 6x in chunks 0..4, 1x in chunk 5 -> 31x total!
            for fw in freq_words:
                cw.extend([fw] * (6 if c < n_chunks - 1 else 1))
            # Add chunk-local decoy frequent words ONLY in chunk 5 (appearing 4x in chunk 5, 0x elsewhere -> fools f_last!)
            if c == n_chunks - 1:
                decoys = [base_vocab[j] for j in perm[245:250]]
                for dw in decoys:
                    cw.extend([dw] * 4)
            # Fill rest with rare words (each appearing 1x in this chunk, 2-3x overall)
            need = max(50, words_per_chunk - len(cw))
            chosen_rare = rng.choice(rare_words, size=need, replace=True).tolist()
            cw.extend(chosen_rare)
            rng.shuffle(cw)
            all_words.append(f"[List {c+1}] " + " ".join(f"{k+1}. {w}" for k, w in enumerate(cw)))
        items.append({
            "id": f"ruler_cwe_{i}",
            "chunks": all_words,
            "question": "What are the 5 most common words in the numbered lists above? Reply with ONLY the 5 words separated by commas.",
            "target_words": freq_words,
        })
    return items


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task == "2wikimqa":
        return f1_score_qa(pred, item["answers"])
    if task == "ruler_vt":
        p_up = pred.upper()
        hits = sum(1 for v in item["target_vars"] if v.upper() in p_up)
        return hits / len(item["target_vars"])
    if task == "ruler_cwe":
        p_lo = re.findall(r"[a-z]+", pred.lower())
        p_set = set(p_lo[:12])
        hits = sum(1 for w in item["target_words"] if w.lower() in p_set)
        return hits / len(item["target_words"])
    return 0.0


def paired_bootstrap_ci_p(a: List[float], b: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Computes mean diff (a - b), 95% bootstrap CI, and one-sided paired bootstrap p-value for H1: mean(a) > mean(b)."""
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diffs = aa - bb
    n = len(diffs)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_val": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "diff": round(float(diffs.mean()), 4),
        "ci_lo": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci_hi": round(float(np.percentile(boot_means, 97.5)), 4),
        "p_val": round(float((boot_means <= 0.0).mean()), 5),
    }


# ============================================================================
# 8. PER-MODEL WORKER (RUNS GRANITE ON GPU 0 AND QWEN3.5-4B ON GPU 1 IN PARALLEL!)
# ============================================================================

def format_prompt_parts(family: str, tok: Any, sys_txt: str, question: str) -> Tuple[str, str]:
    if family == "qwen35":
        prefix = f"<|im_start|>system\n{sys_txt}<|im_end|>\n<|im_start|>user\n"
        suffix = f"\n\nQuestion: {question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return prefix, suffix
    # Granite-4.0 chat template
    prefix = f"<|start_of_role|>system<|end_of_role|>{sys_txt}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>"
    suffix = f"\n\nQuestion: {question}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
    return prefix, suffix


def run_model_gate0(gpu_id: int, family: str, model_id: str, benchmarks: Dict[str, List[Dict]], out_path: str) -> None:
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:{family}]"
    t_start = time.perf_counter()
    print(f"{tag} Loading {model_id} in FP16 on {torch.cuda.get_device_name(gpu_id)}...", flush=True)

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if family == "qwen35":
        mdl = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    else:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    mdl.eval()
    adp = HybridAdapter(mdl, tok, family, dev)
    w_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    print(f"{tag} Loaded in {time.perf_counter()-t_start:.1f}s | Model VRAM={w_gb:.2f} GB | rec={len(adp.rec_layers)} attn={len(adp.attn_layers)} kv={adp.kv_bytes_per_tok/1024:.1f} KiB/tok", flush=True)

    res: Dict[str, Any] = {
        "family": family,
        "model_id": model_id,
        "gpu_name": torch.cuda.get_device_name(gpu_id),
        "model_vram_gb": round(w_gb, 3),
        "n_layers": adp.n_layers,
        "n_rec_layers": len(adp.rec_layers),
        "n_attn_layers": len(adp.attn_layers),
        "first_attn_layer": adp.first_attn_layer,
        "kv_kib_per_tok": round(adp.kv_bytes_per_tok / 1024.0, 2),
    }

    # ------------------------------------------------------------------
    # SECTION 1: PRE-FLIGHT EXACTNESS (r=100% KL < 1e-4 + LAYER-0 HELMHOLTZ < 1e-5)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 1] Running r=100% exactness vs native HF & Layer-0 Helmholtz identity...", flush=True)
    test_str = "The capital of France is Paris. Question: What is the capital of France? Answer:"
    t_ids = tok(test_str, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    with torch.inference_mode():
        hf_out = mdl(input_ids=t_ids, use_cache=False).logits[:, -1, :].float()
        _, _, _, my_out = adp.full_prefill(t_ids)
        has_nan = bool(torch.isnan(my_out).any().item() or torch.isinf(my_out).any().item())
        p_hf = F.softmax(hf_out, dim=-1)
        kl_r100 = max(0.0, float((p_hf * (F.log_softmax(hf_out, dim=-1) - F.log_softmax(my_out, dim=-1))).sum(dim=-1).item()))
        max_ldiff = float((hf_out - my_out).abs().max().item())
        top1_eq = (int(hf_out.argmax(-1).item()) == int(my_out.argmax(-1).item()))

    # Layer-0 exact Helmholtz affine splitting check (pre-SVD, r=12%, 3-token preroll write_mask=0)
    li0 = adp.rec_layers[0]
    p_ids = tok("System prefix: verify exact algebraic splitting across chunks.\n", add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    c_ids_test = tok(" ".join(benchmarks["2wikimqa"][0]["chunks"][:2])[:1400], add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :256]
    with torch.inference_mode():
        # Ground truth: run p_ids then c_ids_test sequentially on Layer 0
        H_p0 = torch.zeros((1, adp.n_rec_heads, adp.rec_d1, adp.rec_d2), dtype=torch.float32, device=dev)
        _, H_after_p, conv_p, _ = adp.run_rec_layer(li0, adp.embed(p_ids), H_p0, None)
        _, H_full_l0, _, _ = adp.run_rec_layer(li0, adp.embed(c_ids_test), H_after_p, conv_p)

        # Anchor compile of c_ids_test (using a DIFFERENT anchor A to test arbitrary incoming H_after_p!)
        a_ids_test = tok("Canonical anchor delimiter.\n", add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
        _, H_a0, conv_a, _ = adp.run_rec_layer(li0, adp.embed(a_ids_test), H_p0, None)
        # Note: conv boundary at pos 0 matches when c_ids_test starts with its opening seam (included in sel_l0)!
        _, H_ac, _, meta_ac = adp.run_rec_layer(li0, adp.embed(c_ids_test), H_a0, conv_a, capture_meta=True, return_phi=(family == "qwen35"))
        L_t = int(c_ids_test.shape[1])
        sel_l0 = list(range(0, 12)) + list(range(80, 96)) + list(range(200, 212))
        p_pos, w_mask, s_bounds, g_before, tail_s = build_preroll_packed_schedule(sel_l0, L_t, k_conv=adp.k_conv)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        dA = meta_ac["dA"][0]
        dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
        gg = torch.zeros((len(p_pos), adp.n_rec_heads), dtype=torch.float32, device=dev)
        for ip, (gs, ge) in enumerate(g_before):
            if ge > gs:
                gg[ip] = dA_cs[ge] - dA_cs[gs]
        gt = dA_cs[L_t] - dA_cs[tail_s]

        # Run offline skeleton + exact complement (with same conv_p at pos 0 since pos 0 is inside seam!)
        _, H_full_from_0, _, meta_f0 = adp.run_rec_layer(li0, adp.embed(c_ids_test), H_p0, conv_p, capture_meta=True, return_phi=(family == "qwen35"))
        if family == "granite":
            al_t = torch.exp(meta_f0["log_alpha"][0])
            _, H_sk_off, _, _ = mamba2_ssd_chunkwise(
                meta_f0["x"][:, p_pos_t], meta_f0["B"][:, p_pos_t], meta_f0["C"][:, p_pos_t],
                meta_f0["dt"][:, p_pos_t], meta_f0["A"], meta_f0["D"],
                H_in=None, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
            )
            S_comp0 = H_full_from_0[0] - torch.exp(gt)[:, None, None] * H_sk_off[0]
            # Live Helmholtz pass starting from arbitrary H_after_p!
            _, H_sk_live, _, _ = adp.run_rec_layer(
                li0, adp.embed(c_ids_test[:, p_pos_t]), H_after_p, conv_p,
                span_bounds=s_bounds, first_pos_is_zero=True, g_gap=gg.unsqueeze(0), write_mask=w_mask_t,
            )
            H_helm_l0 = torch.exp(gt)[None, :, None, None] * H_sk_live + S_comp0.unsqueeze(0)
            _, H_sk_op, _, _ = mamba2_ssd_chunkwise(
                meta_f0["x"][:, p_pos_t], meta_f0["B"][:, p_pos_t], meta_f0["C"][:, p_pos_t],
                meta_f0["dt"][:, p_pos_t], meta_f0["A"], meta_f0["D"],
                H_in=H_after_p, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
            )
            H_helm_op = torch.exp(gt)[None, :, None, None] * H_sk_op + S_comp0.unsqueeze(0)
        else:
            _, H_sk_off, _, Phi_sk, _ = gdn_wy_chunkwise(
                meta_f0["q_hv"][:, p_pos_t], meta_f0["k_hv"][:, p_pos_t], meta_f0["v_hv"][:, p_pos_t],
                meta_f0["g"][:, p_pos_t], meta_f0["beta"][:, p_pos_t],
                H_in=None, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64, return_phi=True,
            )
            eg = torch.exp(gt)[:, None, None]
            S_comp0 = H_full_from_0[0] - eg * H_sk_off[0]
            dT0 = meta_f0["Phi"][0] - eg * Phi_sk[0]
            _, H_sk_live, _, _ = adp.run_rec_layer(
                li0, adp.embed(c_ids_test[:, p_pos_t]), H_after_p, conv_p,
                span_bounds=s_bounds, first_pos_is_zero=True, g_gap=gg.unsqueeze(0), write_mask=w_mask_t,
            )
            H_helm_l0 = eg.unsqueeze(0) * H_sk_live + S_comp0.unsqueeze(0) + torch.matmul(dT0.unsqueeze(0), H_after_p)
            _, H_sk_op, _, _, _ = gdn_wy_chunkwise(
                meta_f0["q_hv"][:, p_pos_t], meta_f0["k_hv"][:, p_pos_t], meta_f0["v_hv"][:, p_pos_t],
                meta_f0["g"][:, p_pos_t], meta_f0["beta"][:, p_pos_t],
                H_in=H_after_p, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
            )
            H_helm_op = eg.unsqueeze(0) * H_sk_op + S_comp0.unsqueeze(0) + torch.matmul(dT0.unsqueeze(0), H_after_p)
        l0_helm_err = float((H_helm_l0 - H_full_l0).norm() / H_full_l0.norm().clamp(min=1e-9))
        l0_helm_op_err = float((H_helm_op - H_full_l0).norm() / H_full_l0.norm().clamp(min=1e-9))

    res["sec1_preflight"] = {
        "r100_kl_vs_hf": round(kl_r100, 7),
        "r100_max_logit_diff": round(max_ldiff, 5),
        "r100_top1_match": top1_eq,
        "has_nan_or_inf": has_nan,
        "r100_pass_lt_1e4": (kl_r100 < 1e-4 and not has_nan),
        "layer0_helmholtz_fp16_e2e_err": round(l0_helm_err, 8),
        "layer0_helmholtz_exact_op_err": round(l0_helm_op_err, 8),
        "layer0_helmholtz_pass_lt_1e5": (l0_helm_op_err < 1e-5),
    }
    print(f"{tag} [Sec 1] r=100% KL={kl_r100:.2e} (PASS={kl_r100<1e-4}) | L0 Helm OpErr={l0_helm_op_err:.2e} E2E_FP16={l0_helm_err:.2e} (PASS={l0_helm_op_err<1e-5})", flush=True)

    # Canonical Anchor A (16 tokens)
    sys_txt = "You are a precise assistant. Answer concisely and directly with ONLY the requested answer."
    pref_str, _ = format_prompt_parts(family, tok, sys_txt, "")
    anchor_ids = tok(pref_str, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    L_A = int(anchor_ids.shape[1])
    Hs_A, Cs_A, KVs_A, _ = adp.full_prefill(anchor_ids)
    anchor_state = (Hs_A, Cs_A, KVs_A, L_A)

    # ------------------------------------------------------------------
    # SECTION 2: EMPIRICAL p_slow, SVD SPECTRUM (CWE & VT), & RECURSIVE BYTE AUDIT
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 2] Auditing empirical p_slow, SVD energy spectrum (CWE & VT), & exact recursive bytes...", flush=True)
    svd_report: Dict[str, Any] = {}
    for tname in ("ruler_cwe", "ruler_vt"):
        sample_txt = "\n".join(benchmarks[tname][0]["chunks"][:2])
        c_toks = tok(sample_txt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :1024]
        h = adp.embed(c_toks)
        slow_fracs = []
        energy_by_r = {r: [] for r in (4, 8, 12, 16, 24, 32)}
        dt_energy_by_r = {r: [] for r in (4, 8, 12, 16, 24, 32)}
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                h, Ho, _, meta = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li], capture_meta=True, return_phi=(family == "qwen35"))
                al = torch.exp(meta["log_alpha"][0])
                sm = al >= 0.03
                slow_fracs.append(float(sm.float().mean().item()))
                si = torch.nonzero(sm, as_tuple=False).squeeze(-1)
                if si.numel() > 0:
                    if family == "granite":
                        St = Ho[0, si] - al[si, None, None] * Hs_A[li][0, si]
                    else:
                        Phi_s = meta["Phi"][0, si]
                        St = Ho[0, si] - torch.bmm(Phi_s, Hs_A[li][0, si])
                        sv_dt = torch.linalg.svdvals(Phi_s.float())
                        e_tot_dt = (sv_dt ** 2).sum(dim=-1).clamp(min=1e-12)
                        for r in dt_energy_by_r:
                            dt_energy_by_r[r].append(float(((sv_dt[:, :r] ** 2).sum(dim=-1) / e_tot_dt).mean().item()))
                    sv = torch.linalg.svdvals(St.float())
                    e_tot = (sv ** 2).sum(dim=-1).clamp(min=1e-12)
                    for r in energy_by_r:
                        energy_by_r[r].append(float(((sv[:, :r] ** 2).sum(dim=-1) / e_tot).mean().item()))
            else:
                Kp, Vp = KVs_A[li]
                h, _, _, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
        svd_report[tname] = {
            "mean_p_slow_tau003": round(float(np.mean(slow_fracs)), 4),
            "per_layer_p_slow": [round(x, 3) for x in slow_fracs],
            "S_tilde_energy_by_rank": {str(r): round(float(np.mean(v)), 4) for r, v in energy_by_r.items() if v},
            "Phi_energy_by_rank": {str(r): round(float(np.mean(v)), 4) for r, v in dt_energy_by_r.items() if v},
        }

    # Automated recursive tensor-byte audit across L_c in {512, 1024, 2048, 4096}
    long_txt = "\n".join(benchmarks["2wikimqa"][0]["chunks"] + benchmarks["2wikimqa"][1]["chunks"])
    long_ids = tok(long_txt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    while long_ids.shape[1] < 4096:
        long_ids = torch.cat([long_ids, long_ids], dim=1)

    byte_audit = []
    r_s_cfg = 12 if family == "granite" else 16
    for L_c in (512, 1024, 2048, 4096):
        pc_b = compile_chunk_shared(adp, long_ids[:, :L_c].contiguous(), anchor_state, keep_ratio=0.12, tau_fast=0.03, r_s=r_s_cfg, r_dt=16, need_hypic_zero=True)
        kv_bytes = count_bytes_recursive(pc_b["kv_doc_A"])
        hypic_rec_bytes = count_bytes_recursive({"S0": pc_b["hypic_S0"], "Phi": pc_b["hypic_Phi"], "alpha": pc_b["hypic_alpha"], "conv": pc_b["hypic_conv"]})
        p3_rec_bytes = count_bytes_recursive({"p3_12": pc_b["p3_12"], "end_conv_A": pc_b["end_conv_A"]})
        p2_rec_bytes = count_bytes_recursive({"g_gaps": pc_b["p3_12"]["g_gaps"], "g_tail": pc_b["p3_12"]["g_tail"], "end_conv_A": pc_b["end_conv_A"]})
        p1_rec_bytes = count_bytes_recursive({"p1": pc_b["p1"], "end_conv_A": pc_b["end_conv_A"]})
        row_b = {
            "L_c": L_c,
            "r_s": r_s_cfg,
            "full_attn_kv_mib": round(kv_bytes / (1024 ** 2), 3),
            "hypic_rec_mib": round(hypic_rec_bytes / (1024 ** 2), 3),
            "hypic_x_kv": round(hypic_rec_bytes / max(kv_bytes, 1), 3),
            "p3_rec_mib": round(p3_rec_bytes / (1024 ** 2), 3),
            "p3_x_kv": round(p3_rec_bytes / max(kv_bytes, 1), 4),
            "p3_vs_hypic_compression_x": round(hypic_rec_bytes / max(p3_rec_bytes, 1), 2),
            "p2_rec_mib": round(p2_rec_bytes / (1024 ** 2), 4),
            "p2_x_kv": round(p2_rec_bytes / max(kv_bytes, 1), 5),
            "p1_rec_mib": round(p1_rec_bytes / (1024 ** 2), 3),
            "p1_x_kv": round(p1_rec_bytes / max(kv_bytes, 1), 4),
        }
        byte_audit.append(row_b)
        del pc_b
        torch.cuda.empty_cache()
    res["sec2_svd_and_bytes"] = {"svd_spectrum": svd_report, "recursive_byte_audit": byte_audit}
    print(f"{tag} [Sec 2] p_slow(CWE)={svd_report['ruler_cwe']['mean_p_slow_tau003']} | 1K ByteAudit: KV={byte_audit[1]['full_attn_kv_mib']}MiB | HYPIC={byte_audit[1]['hypic_rec_mib']}MiB | P3={byte_audit[1]['p3_rec_mib']}MiB ({byte_audit[1]['p3_x_kv']}x KV, {byte_audit[1]['p3_vs_hypic_compression_x']}x vs HYPIC)", flush=True)

    # ------------------------------------------------------------------
    # SECTION 3: COLLAPSE FORENSICS (4 DIAGNOSTIC PROBES ON 6-CHUNK REAL PROMPT!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 3] Running 4-Probe Composition Collapse Forensics...", flush=True)
    f_item = benchmarks["2wikimqa"][0]
    pref_s, suf_s = format_prompt_parts(family, tok, sys_txt, f_item["question"])
    pref_ids = tok(pref_s, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    L_sys = int(pref_ids.shape[1])
    c_ids_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :768] for ch in f_item["chunks"][:6]]
    all_f_ids = torch.cat([pref_ids] + c_ids_list, dim=1)
    Hs_full, Cs_full, KVs_full, _ = adp.full_prefill(all_f_ids)
    _, _, _, lg_full = adp.full_prefill(suf_ids, Hs_full, Cs_full, KVs_full, start_pos=int(all_f_ids.shape[1]))
    lp_full = F.log_softmax(lg_full, dim=-1)
    p_full = lp_full.exp()

    pcs_f = [compile_chunk_shared(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_s=r_s_cfg, r_dt=16, need_hypic_zero=True) for ci in c_ids_list]
    forensics: Dict[str, Any] = {}
    for fname in ("hypic_w8", "p1_gauge_specwy", "linearkv_cb12", "cacheblend_freeze12", "p2_chronos_online12", "p3_helmholtz_offline12"):
        Hs_m = {k: v.clone() for k, v in Hs_A.items()}
        Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
        KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
        cp = L_sys
        for ci_idx, pc in enumerate(pcs_f):
            is_last = (ci_idx == len(pcs_f) - 1)
            if fname in ("hypic_w8", "p1_gauge_specwy"):
                splice_seam_monoid(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, mode=fname, seam_w=8)
            elif fname == "linearkv_cb12":
                splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="linearkv", is_last_chunk=is_last)
            elif fname == "cacheblend_freeze12":
                splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="freeze", is_last_chunk=is_last)
            elif fname == "p2_chronos_online12":
                splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="chronos_warped", is_last_chunk=is_last)
            elif fname == "p3_helmholtz_offline12":
                splice_p3_offline(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, pack_key="p3_12", use_complement=True)
            cp += pc["len"]
        _, _, _, lg_m = adp.full_prefill(suf_ids, Hs_m, Cs_m, KVs_m, start_pos=cp)
        kl_m = max(0.0, float((p_full * (lp_full - F.log_softmax(lg_m, dim=-1))).sum(dim=-1).item()))
        per_layer_err = []
        norm_ratios_slow, norm_ratios_fast = [], []
        for li in adp.rec_layers:
            hf = Hs_full[li][0].float()
            hm = Hs_m[li][0].float()
            per_layer_err.append(round(float((hm - hf).norm() / hf.norm().clamp(min=1e-9)), 4))
            nr = (hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6))
            al = pcs_f[-1]["hypic_alpha"][li].float()
            if (al >= 0.03).any():
                norm_ratios_slow.append(float(nr[al >= 0.03].mean().item()))
            if (al < 0.03).any():
                norm_ratios_fast.append(float(nr[al < 0.03].mean().item()))
        forensics[fname] = {
            "kl_vs_full": round(kl_m, 5),
            "mean_layer_rel_err": round(float(np.mean(per_layer_err)), 4),
            "slow_head_norm_ratio": round(float(np.mean(norm_ratios_slow)) if norm_ratios_slow else 1.0, 4),
            "fast_head_norm_ratio": round(float(np.mean(norm_ratios_fast)) if norm_ratios_fast else 1.0, 4),
            "per_layer_rel_err": per_layer_err,
        }
        del Hs_m, Cs_m, KVs_m
    del pcs_f, Hs_full, Cs_full, KVs_full
    torch.cuda.empty_cache()
    res["sec3_collapse_forensics"] = forensics
    print(f"{tag} [Sec 3] Forensics KL -> HYPIC={forensics['hypic_w8']['kl_vs_full']} (slowNorm={forensics['hypic_w8']['slow_head_norm_ratio']}) | P1={forensics['p1_gauge_specwy']['kl_vs_full']} | LinearKV={forensics['linearkv_cb12']['kl_vs_full']} | Freeze={forensics['cacheblend_freeze12']['kl_vs_full']} | P2={forensics['p2_chronos_online12']['kl_vs_full']} | P3={forensics['p3_helmholtz_offline12']['kl_vs_full']}", flush=True)

    # ------------------------------------------------------------------
    # SECTION 4: PILOT SHOOTOUT (n=30 x 3 PUBLIC TASKS x 9 METHODS!)
    # ------------------------------------------------------------------
    methods = [
        "full_prefill",
        "hypic_w8",
        "hypic_plus_cb12",
        "linearkv_cb12",
        "cacheblend_freeze12",
        "p1_gauge_specwy",
        "p2_chronos_online12",
        "p3_helmholtz_offline12",
        "p3_decoupled_dual12",
    ]
    shootout: Dict[str, Any] = {}
    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        items = benchmarks[task]
        max_new = 24 if task != "ruler_cwe" else 32
        t_task0 = time.perf_counter()
        scores = {m: [] for m in methods}
        kls = {m: [] for m in methods}
        top1s = {m: [] for m in methods}

        for idx, item in enumerate(items):
            pref_s, suf_s = format_prompt_parts(family, tok, sys_txt, item["question"])
            pref_ids = tok(pref_s, add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            # Cap per-chunk tokens cleanly to keep 4K-5K total context fast & OOM-free on 1xT4
            c_ids_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)[:, :768] for ch in item["chunks"]]
            c_ids_list = [c for c in c_ids_list if c.shape[1] >= 16]
            all_ids = torch.cat([pref_ids] + c_ids_list, dim=1)

            # 1. Full Prefill Oracle
            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg_or = adp.greedy_decode(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=max_new)
            lp_or = F.log_softmax(lg_or, dim=-1)
            p_or = lp_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            kls["full_prefill"].append(0.0)
            top1s["full_prefill"].append(1.0)
            del Ho, Co, KVo

            # Shared precompile ONCE per sample for all 8 cached methods!
            pcs = [compile_chunk_shared(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_s=r_s_cfg, r_dt=16, need_hypic_zero=True) for ci in c_ids_list]

            for mname in methods[1:]:
                Hs_m = {k: v.clone() for k, v in Hs_A.items()}
                Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
                KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
                cp = L_sys
                for ci_idx, pc in enumerate(pcs):
                    is_last = (ci_idx == len(pcs) - 1)
                    if mname in ("hypic_w8", "p1_gauge_specwy"):
                        splice_seam_monoid(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, mode=mname, seam_w=8)
                    elif mname == "hypic_plus_cb12":
                        splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="hypic_plus", is_last_chunk=is_last)
                    elif mname == "linearkv_cb12":
                        splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="linearkv", is_last_chunk=is_last)
                    elif mname == "cacheblend_freeze12":
                        splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="freeze", is_last_chunk=is_last)
                    elif mname == "p2_chronos_online12":
                        splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, keep_ratio=0.12, rec_mode="chronos_warped", is_last_chunk=is_last)
                    elif mname == "p3_helmholtz_offline12":
                        splice_p3_offline(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, pack_key="p3_12", use_complement=True)
                    elif mname == "p3_decoupled_dual12":
                        splice_p3_decoupled_dual(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_sys, q_ids=suf_ids)
                    cp += pc["len"]
                pred_m, gen_m, lg_m = adp.greedy_decode(Hs_m, Cs_m, KVs_m, suf_ids, start_pos=cp, max_new=max_new)
                kl_m = max(0.0, float((p_or * (lp_or - F.log_softmax(lg_m, dim=-1))).sum(dim=-1).item()))
                scores[mname].append(score_task(task, pred_m, item))
                kls[mname].append(kl_m)
                top1s[mname].append(1.0 if (gen_m and gen_or and gen_m[0] == gen_or[0]) else 0.0)
                del Hs_m, Cs_m, KVs_m
            del pcs
            if (idx + 1) % 10 == 0:
                torch.cuda.empty_cache()
                print(
                    f"{tag} [{task}] {idx+1}/{len(items)} ({time.perf_counter()-t_task0:.0f}s) | "
                    f"Or={100*np.mean(scores['full_prefill']):.1f} HYPIC={100*np.mean(scores['hypic_w8']):.1f} "
                    f"LinKV={100*np.mean(scores['linearkv_cb12']):.1f} Frz={100*np.mean(scores['cacheblend_freeze12']):.1f} "
                    f"P1={100*np.mean(scores['p1_gauge_specwy']):.1f} P2={100*np.mean(scores['p2_chronos_online12']):.1f} "
                    f"P3={100*np.mean(scores['p3_helmholtz_offline12']):.1f} P3D={100*np.mean(scores['p3_decoupled_dual12']):.1f}",
                    flush=True,
                )

        # Summarize task with bootstrap stats vs LinearKV & Freeze
        task_sum = {}
        for m in methods:
            task_sum[m] = {
                "score_pct": round(100.0 * float(np.mean(scores[m])), 2),
                "top1_match_pct": round(100.0 * float(np.mean(top1s[m])), 2),
                "mean_kl": round(float(np.mean(kls[m])), 5),
                "vs_linearkv": paired_bootstrap_ci_p([100 * x for x in scores[m]], [100 * x for x in scores["linearkv_cb12"]]),
                "vs_freeze": paired_bootstrap_ci_p([100 * x for x in scores[m]], [100 * x for x in scores["cacheblend_freeze12"]]),
                "vs_hypic": paired_bootstrap_ci_p([100 * x for x in scores[m]], [100 * x for x in scores["hypic_w8"]]),
                "raw_scores": [round(x, 4) for x in scores[m]],
            }
        shootout[task] = task_sum

    # Macro-average across all 3 tasks
    macro = {}
    for m in methods:
        all_s = [100.0 * x for t in ("2wikimqa", "ruler_vt", "ruler_cwe") for x in shootout[t][m]["raw_scores"]]
        all_lkv = [100.0 * x for t in ("2wikimqa", "ruler_vt", "ruler_cwe") for x in shootout[t]["linearkv_cb12"]["raw_scores"]]
        all_frz = [100.0 * x for t in ("2wikimqa", "ruler_vt", "ruler_cwe") for x in shootout[t]["cacheblend_freeze12"]["raw_scores"]]
        all_hyp = [100.0 * x for t in ("2wikimqa", "ruler_vt", "ruler_cwe") for x in shootout[t]["hypic_w8"]["raw_scores"]]
        macro[m] = {
            "macro_score_pct": round(float(np.mean([shootout[t][m]["score_pct"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 2),
            "macro_kl": round(float(np.mean([shootout[t][m]["mean_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "vs_linearkv": paired_bootstrap_ci_p(all_s, all_lkv),
            "vs_freeze": paired_bootstrap_ci_p(all_s, all_frz),
            "vs_hypic": paired_bootstrap_ci_p(all_s, all_hyp),
        }
    res["sec4_pilot_shootout_n30"] = {"per_task": shootout, "macro": macro}

    # ------------------------------------------------------------------
    # SECTION 5: ISOLATED ZERO-LEAK COMPILE, TTFT, & PEAK VRAM BENCHMARK (4K & 8K!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 5] Running Isolated Zero-Leak Systems Timing (4K & 8K)...", flush=True)
    sys_rows = []
    for L_tot in (4096, 8192):
        K_ch = 4
        L_ch = (L_tot - L_A) // K_ch
        ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
        full_in = torch.cat([anchor_ids] + ch_list, dim=1).contiguous()
        q_dummy = tok("\nQuestion: Summarize key facts.", add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        row_s: Dict[str, Any] = {"L_target": L_tot, "L_actual": int(full_in.shape[1]), "K_chunks": K_ch, "L_chunk": L_ch}

        # 5.1 Isolated Full Prefill (ZERO cached objects in VRAM!)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        _ = adp.full_prefill(full_in); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            out_f = adp.full_prefill(full_in); e1.record(); e1.synchronize(dev)
            ts.append(e0.elapsed_time(e1)); del out_f
        t_full = float(np.median(ts))
        v_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        row_s["full_prefill_ms"] = round(t_full, 2)
        row_s["full_prefill_peak_vram_gb"] = round(v_full, 3)

        # 5.2 Isolated Fair Zero-Copy Naive Prefix Copy (chunk 0 cached, prefill chunks 1..K-1)
        gc.collect(); torch.cuda.empty_cache()
        H0, C0, KV0, _ = adp.full_prefill(torch.cat([anchor_ids, ch_list[0]], dim=1))
        suf_chunks = torch.cat(ch_list[1:], dim=1).contiguous()
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            out_nc = adp.full_prefill(suf_chunks, H0, C0, KV0, start_pos=L_A + L_ch); e1.record(); e1.synchronize(dev)
            ts.append(e0.elapsed_time(e1)); del out_nc
        t_nc = float(np.median(ts))
        v_nc = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        row_s["naive_copy_ms"] = round(t_nc, 2)
        row_s["naive_copy_peak_vram_gb"] = round(v_nc, 3)
        del H0, C0, KV0, suf_chunks
        gc.collect(); torch.cuda.empty_cache()

        # 5.3 Isolated Single-Pass P3 Compile Time (measuring ONLY P3 anchor compile — no HYPIC zero pass!)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
        pcs_p3 = [compile_chunk_shared(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_s=r_s_cfg, r_dt=16, need_hypic_zero=False) for ci in ch_list]
        e1.record(); e1.synchronize(dev)
        t_comp_p3 = e0.elapsed_time(e1)
        # Drop non-P3 debug fields so ONLY P3's actual cache stays in VRAM!
        for pc in pcs_p3:
            pc["p3_08"] = None; pc["p1"] = None; pc["dA_half"] = None; pc["h_ref_first_attn"] = None
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)

        def run_p3():
            Hs_m = {k: v.clone() for k, v in Hs_A.items()}
            Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
            KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
            cp = L_A
            for pc in pcs_p3:
                splice_p3_offline(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, pack_key="p3_12", use_complement=True)
                cp += pc["len"]
            return Hs_m, Cs_m, KVs_m

        _ = run_p3(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o3 = run_p3(); e1.record(); e1.synchronize(dev)
            ts.append(e0.elapsed_time(e1)); del o3
        t_p3 = float(np.median(ts))
        v_p3 = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del pcs_p3; gc.collect(); torch.cuda.empty_cache()

        # 5.4 Isolated P2-Online Timing
        pcs_p2 = [compile_chunk_shared(adp, ci, anchor_state, keep_ratio=0.12, tau_fast=0.03, r_s=r_s_cfg, r_dt=16, need_hypic_zero=False) for ci in ch_list]
        for pc in pcs_p2:
            pc["p3_12"] = None; pc["p3_08"] = None; pc["p1"] = None
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)

        def run_p2():
            Hs_m = {k: v.clone() for k, v in Hs_A.items()}
            Cs_m = {k: (v.clone() if v is not None else None) for k, v in Cs_A.items()}
            KVs_m = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_A.items()}
            cp = L_A
            for idx_c, pc in enumerate(pcs_p2):
                splice_online_selector_base(adp, Hs_m, Cs_m, KVs_m, pc, cur_p=cp, L_A=L_A, L_sys=L_A, keep_ratio=0.12, rec_mode="chronos_warped", is_last_chunk=(idx_c == K_ch - 1))
                cp += pc["len"]
            return Hs_m, Cs_m, KVs_m

        _ = run_p2(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o2 = run_p2(); e1.record(); e1.synchronize(dev)
            ts.append(e0.elapsed_time(e1)); del o2
        t_p2 = float(np.median(ts))
        v_p2 = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del pcs_p2; gc.collect(); torch.cuda.empty_cache()

        row_s.update({
            "p3_compile_4chunks_ms": round(t_comp_p3, 2),
            "p3_compile_ratio_vs_full": round(t_comp_p3 / t_full, 3),
            "p3_offline_ttft_ms": round(t_p3, 2),
            "p3_offline_peak_vram_gb": round(v_p3, 3),
            "p3_speedup_vs_full_x": round(t_full / t_p3, 2),
            "p3_speedup_vs_copy_x": round(t_nc / t_p3, 2),
            "p2_online_ttft_ms": round(t_p2, 2),
            "p2_online_peak_vram_gb": round(v_p2, 3),
            "p2_speedup_vs_full_x": round(t_full / t_p2, 2),
            "p2_speedup_vs_copy_x": round(t_nc / t_p2, 2),
        })
        sys_rows.append(row_s)
        print(
            f"{tag} [Sec 5] L={L_tot}: Full={t_full:.1f}ms ({v_full:.2f}GB) | Copy={t_nc:.1f}ms ({v_nc:.2f}GB) | "
            f"P3={t_p3:.1f}ms ({row_s['p3_speedup_vs_full_x']}x Full, {row_s['p3_speedup_vs_copy_x']}x Copy, {v_p3:.2f}GB, comp={row_s['p3_compile_ratio_vs_full']}x) | "
            f"P2={t_p2:.1f}ms ({row_s['p2_speedup_vs_full_x']}x Full, {v_p2:.2f}GB)",
            flush=True,
        )

    res["sec5_isolated_systems"] = sys_rows
    res["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{tag} DONE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


# ============================================================================
# 9. LOCAL CPU SELF-TEST (RUNS BEFORE KAGGLE PUSH TO GUARANTEE ZERO BUGS!)
# ============================================================================

def run_cpu_math_selftest() -> None:
    print("[CPU Self-Test] Verifying Mamba-2 SSD, GDN WY, Decoupled g_gap, 3-token preroll, & Helmholtz Layer-0 exactness...")
    torch.manual_seed(0)
    B, L, H, P, N, G = 1, 96, 4, 16, 16, 1
    x = torch.randn(B, L, H, P) * 0.2
    B_in = torch.randn(B, L, G, N) * 0.2
    C_in = torch.randn(B, L, G, N) * 0.2
    dt = F.softplus(torch.randn(B, L, H) - 1.0)
    A = -torch.exp(torch.randn(H) * 0.5)
    D = torch.ones(H)
    H_in = torch.randn(B, H, P, N) * 0.1

    # 1. Mamba-2 chunkwise vs exact sequential loop
    y_c, S_c, _, _ = mamba2_ssd_chunkwise(x, B_in, C_in, dt, A, D, H_in=H_in, chunk_size=32, return_leverage=True)
    S_ref = H_in.clone()
    ys = []
    for t in range(L):
        dA_t = (dt[:, t] * A).clamp(min=-60.0, max=0.0)
        S_ref = torch.exp(dA_t)[:, :, None, None] * S_ref + torch.einsum("bhp,bhn->bhpn", dt[:, t, :, None] * x[:, t], B_in[:, t].expand(-1, H, -1))
        y_t = torch.einsum("bhpn,bhn->bhp", S_ref, C_in[:, t].expand(-1, H, -1)) + D.view(1, H, 1) * x[:, t]
        ys.append(y_t)
    y_ref = torch.stack(ys, dim=1)
    err_m2_y = float((y_c - y_ref).norm() / y_ref.norm())
    err_m2_s = float((S_c - S_ref).norm() / S_ref.norm())
    assert err_m2_y < 1e-5 and err_m2_s < 1e-5, f"Mamba-2 mismatch: y={err_m2_y}, S={err_m2_s}"

    # 2. Mamba-2 Helmholtz exact splitting with decoupled g_gap + 3-token write_mask=0 preroll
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
    _, S_full0, _, _ = mamba2_ssd_chunkwise(x, B_in, C_in, dt, A, D, H_in=None, chunk_size=32)
    _, S_sk_off, _, _ = mamba2_ssd_chunkwise(x[:, p_pos_t], B_in[:, p_pos_t], C_in[:, p_pos_t], dt[:, p_pos_t], A, D, H_in=None, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    S_comp = S_full0 - torch.exp(gt)[None, :, None, None] * S_sk_off
    _, S_sk_live, _, _ = mamba2_ssd_chunkwise(x[:, p_pos_t], B_in[:, p_pos_t], C_in[:, p_pos_t], dt[:, p_pos_t], A, D, H_in=H_in, g_gap=gg.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    S_helm = torch.exp(gt)[None, :, None, None] * S_sk_live + S_comp
    err_m2_helm = float((S_helm - S_ref).norm() / S_ref.norm())
    assert err_m2_helm < 1e-5, f"Mamba-2 Helmholtz mismatch: {err_m2_helm}"

    # 3. GDN chunkwise WY + single-pass Phi + Helmholtz exact splitting
    Dg = 16
    qg = torch.randn(B, L, H, Dg) * 0.2
    kg = torch.randn(B, L, H, Dg) * 0.2
    vg = torch.randn(B, L, H, Dg) * 0.2
    gg_in = -F.softplus(torch.randn(B, L, H) - 2.0) * 0.1
    bg = torch.sigmoid(torch.randn(B, L, H))
    Hg_in = torch.randn(B, H, Dg, Dg) * 0.1
    o_g, Sg_c, _, Phi_g, _ = gdn_wy_chunkwise(qg, kg, vg, gg_in, bg, H_in=Hg_in, chunk_size=32, return_phi=True, return_leverage=True)
    Sg_ref = Hg_in.clone()
    og_list = []
    q_n = F.normalize(qg, p=2, dim=-1, eps=1e-6) * (Dg ** -0.5)
    k_n = F.normalize(kg, p=2, dim=-1, eps=1e-6)
    for t in range(L):
        Sg_ref = torch.exp(gg_in[:, t])[:, :, None, None] * Sg_ref
        kv = torch.einsum("bhd,bhde->bhe", k_n[:, t], Sg_ref)
        Sg_ref = Sg_ref + torch.einsum("bhd,bhe->bhde", k_n[:, t], bg[:, t, :, None] * (vg[:, t] - kv))
        og_list.append(torch.einsum("bhd,bhde->bhe", q_n[:, t], Sg_ref))
    og_ref = torch.stack(og_list, dim=1)
    err_g_o = float((o_g - og_ref).norm() / og_ref.norm())
    err_g_s = float((Sg_c - Sg_ref).norm() / Sg_ref.norm())
    assert err_g_o < 1e-5 and err_g_s < 1e-5, f"GDN WY mismatch: o={err_g_o}, S={err_g_s}"

    # GDN Helmholtz exactness
    g_cs = F.pad(gg_in[0].cumsum(dim=0), (0, 0, 1, 0))
    gg_g = torch.zeros((len(p_pos), H))
    for ip, (gs, ge) in enumerate(g_before):
        if ge > gs:
            gg_g[ip] = g_cs[ge] - g_cs[gs]
    gt_g = g_cs[L] - g_cs[tail_s]
    _, Sg_f0, _, Phi_f0, _ = gdn_wy_chunkwise(qg, kg, vg, gg_in, bg, H_in=None, chunk_size=32, return_phi=True)
    _, Sg_sko, _, Phi_sko, _ = gdn_wy_chunkwise(qg[:, p_pos_t], kg[:, p_pos_t], vg[:, p_pos_t], gg_in[:, p_pos_t], bg[:, p_pos_t], H_in=None, g_gap=gg_g.unsqueeze(0), write_mask=w_mask_t, chunk_size=32, return_phi=True)
    eg_g = torch.exp(gt_g)[None, :, None, None]
    Sg_comp = Sg_f0 - eg_g * Sg_sko
    dT_g = Phi_f0 - eg_g * Phi_sko
    _, Sg_skl, _, _, _ = gdn_wy_chunkwise(qg[:, p_pos_t], kg[:, p_pos_t], vg[:, p_pos_t], gg_in[:, p_pos_t], bg[:, p_pos_t], H_in=Hg_in, g_gap=gg_g.unsqueeze(0), write_mask=w_mask_t, chunk_size=32)
    Sg_helm = eg_g * Sg_skl + Sg_comp + torch.matmul(dT_g, Hg_in)
    err_g_helm = float((Sg_helm - Sg_ref).norm() / Sg_ref.norm())
    assert err_g_helm < 1e-5, f"GDN Helmholtz mismatch: {err_g_helm}"
    # 4. Verify L=640 (>512) streaming path exactness for BOTH Mamba-2 and GDN (including Phi chaining!)
    Ls = 640
    xs = torch.randn(B, Ls, H, P) * 0.1
    Bs = torch.randn(B, Ls, G, N) * 0.1
    Cs = torch.randn(B, Ls, G, N) * 0.1
    dts = F.softplus(torch.randn(B, Ls, H) - 1.0)
    y_st, S_st, _, _ = mamba2_ssd_chunkwise(xs, Bs, Cs, dts, A, D, H_in=H_in, chunk_size=64, return_leverage=True)
    y_s1, S_s1, _, _ = mamba2_ssd_chunkwise(xs[:, :512], Bs[:, :512], Cs[:, :512], dts[:, :512], A, D, H_in=H_in, chunk_size=64)
    y_s2, S_s2, _, _ = mamba2_ssd_chunkwise(xs[:, 512:], Bs[:, 512:], Cs[:, 512:], dts[:, 512:], A, D, H_in=S_s1, chunk_size=64)
    err_st_m2 = float((S_st - S_s2).norm() / S_s2.norm())
    assert err_st_m2 < 1e-5, f"M2 stream err: {err_st_m2}"
    qs = torch.randn(B, Ls, H, Dg) * 0.1
    ks = torch.randn(B, Ls, H, Dg) * 0.1
    vs = torch.randn(B, Ls, H, Dg) * 0.1
    gs = -F.softplus(torch.randn(B, Ls, H) - 2.0) * 0.05
    bs = torch.sigmoid(torch.randn(B, Ls, H))
    _, Sg_st, _, Phi_st, _ = gdn_wy_chunkwise(qs, ks, vs, gs, bs, H_in=Hg_in, chunk_size=64, return_phi=True, return_leverage=True)
    _, Sg_f0s, _, _, _ = gdn_wy_chunkwise(qs, ks, vs, gs, bs, H_in=None, chunk_size=64)
    err_st_phi = float(((torch.matmul(Phi_st, Hg_in) + Sg_f0s) - Sg_st).norm() / Sg_st.norm())
    assert err_st_phi < 1e-5, f"GDN stream Phi err: {err_st_phi}"
    print(f"[CPU Self-Test PASS] M2(y={err_m2_y:.2e}, S={err_m2_s:.2e}, Helm={err_m2_helm:.2e}, Stream={err_st_m2:.2e}) | GDN(o={err_g_o:.2e}, S={err_g_s:.2e}, Helm={err_g_helm:.2e}, StreamPhi={err_st_phi:.2e})")


def main() -> None:
    if os.environ.get("NB0_CPU_SELFTEST", "0") == "1":
        run_cpu_math_selftest()
        return

    t0 = time.perf_counter()
    print("[NB0] Loading official THUDM/LongBench 2WikiMQA + building RULER-VT (real prose) & RULER-CWE (n=30 each)...", flush=True)
    wiki_items, prose_pool = load_longbench_2wikimqa(n_samples=30)
    vt_items = build_ruler_vt_samples(prose_pool, n_samples=30, n_chunks=6, words_per_chunk=420)
    cwe_items = build_ruler_cwe_samples(n_samples=30, n_chunks=6, words_per_chunk=400)
    benchmarks = {"2wikimqa": wiki_items, "ruler_vt": vt_items, "ruler_cwe": cwe_items}
    print(f"[NB0] Benchmarks ready: 2wikimqa={len(wiki_items)}, ruler_vt={len(vt_items)}, ruler_cwe={len(cwe_items)} | prose_pool={len(prose_pool)}", flush=True)

    # Launch Granite-4.0-H-Micro (GPU 0) and Qwen/Qwen3.5-4B (GPU 1) IN PARALLEL!
    ctx = mp.get_context("spawn")
    out0 = str(WORK_DIR / "nb0_granite.json")
    out1 = str(WORK_DIR / "nb0_qwen35.json")
    p0 = ctx.Process(target=run_model_gate0, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, out0))
    p1 = ctx.Process(target=run_model_gate0, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, out1))
    p0.start(); p1.start()
    p0.join(); p1.join()
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")

    final = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "granite_4_0_h_micro": json.loads(Path(out0).read_text(encoding="utf-8")),
        "qwen3_5_4b": json.loads(Path(out1).read_text(encoding="utf-8")),
    }
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"\n[NB0 GATE-0 SHOOTOUT COMPLETE in {final['total_elapsed_sec']/60:.2f} min] -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
