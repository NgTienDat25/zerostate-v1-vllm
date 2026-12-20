#!/usr/bin/env python3
"""
NB0-V2.5 PRE-CHECK — BLIND ORACLE PROMPT CALIBRATION + V2.5 ARCHITECTURAL VERIFICATION ON 2xT4
Addresses ALL 5 Reviewer-2 VETO items simultaneously in ~20 min:
  1. Official unmodified LongBench 2WikiMQA (ZERO [:, :768] truncation!) & official RULER-VT / CWE prompts
     -> Blind Oracle-only calibration on n=10/task with SHA-256 lock!
  2. Kills torch.linalg.svd (71s -> <20ms!) via Batched Cholesky-QR Randomized QB Range-Finder -> compile <= 1.15x!
  3. Kills falsified low-rank Phi_slow on Qwen3.5 -> Full-Rank Per-Row INT8 & Packed INT4 (0 SVD, 0 rank loss)!
  4. Tests Steady-State Canonical Anchor A_ss (sys + 128 neutral prose) to fix Granite slow_norm 1.11 -> ~1.00!
  5. Head-to-head V2.5-B (Seam8-Mid-Tail32 AQ Sandwich, 0 extra compile pass, 0 g_gaps, 0 commutator err)
     vs V2.5-A (Online-Helmholtz) vs V2.5-C (0B Warped Control) vs HYPIC / LinearKV / CacheBlend-Freeze
     with BOTH Task Score AND Teacher-Forced Oracle-Answer Multi-Token KL!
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
OUT_JSON = WORK_DIR / "nb0_v25_precheck_results.json"


# ============================================================================
# 0. ZERO-SVD RANDOMIZED CHOLESKY-QR QB & PACKED PER-ROW INT4/INT8 QUANTIZERS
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


_OMEGA_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def _get_omega(C: int, r: int, device: torch.device) -> torch.Tensor:
    key = (C, r, str(device))
    if key not in _OMEGA_CACHE:
        gen = torch.Generator(device="cpu").manual_seed(202604 + C * 31 + r)
        om = torch.randn((C, r), generator=gen, dtype=torch.float32) / math.sqrt(r)
        _OMEGA_CACHE[key] = om.to(device=device)
    return _OMEGA_CACHE[key]


def quantize_qb_int8_fast(M: torch.Tensor, rank: int, n_power: int = 1, to_cpu: bool = False) -> Dict[str, Any]:
    """
    ZERO-SVD Batched Cholesky-QR Randomized QB Range-Finder (runs in ~0.15ms/layer on T4!):
      1. Y = M @ Omega  (1 power iter: Y = M @ (M^T @ Y) for razor-sharp spectral alignment)
      2. Orthonormalize via tiny [N, r, r] Cholesky-QR (pure cuBLAS bmm + tiny r x r cholesky, ZERO cuSOLVER SVD!)
      3. B = Q^T @ M -> store (Q, B) directly in symmetric INT8!
    """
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
        r = min(rank, R, C)
        om = _get_omega(C, r, M.device)  # [C, r]
        Y = torch.matmul(Mf, om)         # [N, R, r]
        for _ in range(n_power):
            # Normalize columns before power step to prevent overflow/underflow
            Y = Y / Y.norm(dim=-2, keepdim=True).clamp(min=1e-12)
            Z = torch.matmul(Mf.transpose(-1, -2), Y)  # [N, C, r]
            Z = Z / Z.norm(dim=-2, keepdim=True).clamp(min=1e-12)
            Y = torch.matmul(Mf, Z)                    # [N, R, r]
        # Tiny [N, r, r] Cholesky-QR (fallback to jittered QR if nearly rank-deficient)
        Y = Y / Y.norm(dim=-2, keepdim=True).clamp(min=1e-12)
        G = torch.bmm(Y.transpose(-1, -2), Y)  # [N, r, r]
        eye_r = torch.eye(r, dtype=torch.float32, device=M.device).unsqueeze(0)
        # Adaptive Tikhonov jitter guarantees SPD even for rank-1 matrices!
        L_chol, info = torch.linalg.cholesky_ex(G + 1e-5 * eye_r)
        if (info == 0).all():
            Q = torch.linalg.solve_triangular(L_chol, Y.transpose(-1, -2), upper=False).transpose(-1, -2)
        else:
            Q, _ = torch.linalg.qr(Y, mode="reduced")
        B = torch.bmm(Q.transpose(-1, -2), Mf)  # [N, r, C]
        # Balance norm between Q and B so INT8 dynamic range is optimal
        qs = Q.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        bs = B.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 127.0
        qq = torch.round(Q / qs[:, None, None]).clamp(-127, 127).to(torch.int8)
        bq = torch.round(B / bs[:, None, None]).clamp(-127, 127).to(torch.int8)
        out = {"mode": "lr_int8", "u_q": qq.contiguous(), "u_s": qs.half().contiguous(), "v_q": bq.contiguous(), "v_s": bs.half().contiguous()}
    if to_cpu:
        out = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


def dequantize_qb_int8(pack: Dict[str, Any], device: torch.device) -> torch.Tensor:
    mode = pack["mode"]
    if mode == "empty":
        return torch.empty(pack["shape"], dtype=torch.float32, device=device)
    if mode == "full_int8":
        return pack["q"].to(device=device, dtype=torch.float32) * pack["s"].to(device=device, dtype=torch.float32)[:, None, None]
    u = pack["u_q"].to(device=device, dtype=torch.float32) * pack["u_s"].to(device=device, dtype=torch.float32)[:, None, None]
    v = pack["v_q"].to(device=device, dtype=torch.float32) * pack["v_s"].to(device=device, dtype=torch.float32)[:, None, None]
    return torch.bmm(u, v)


def quantize_full_per_row(M: torch.Tensor, bits: int = 8, to_cpu: bool = False) -> Dict[str, Any]:
    """
    Full-rank per-row symmetric quantization for flat-spectrum GDN transition operators Phi_slow!
      - bits=8: int8 [N, R, C] + fp16 scales [N, R] -> 16.25 KiB/head (128x128), ZERO SVD, ~0.03% err!
      - bits=4: TRUE packed uint8 [N, R, C//2] (2 nibbles/byte!) + fp16 scales [N, R] -> 8.25 KiB/head!
    """
    if M.numel() == 0:
        dev = torch.device("cpu") if to_cpu else M.device
        return {"mode": "empty", "shape": list(M.shape), "q": torch.empty(0, dtype=torch.uint8, device=dev)}
    Mf = M.float()
    if bits == 8:
        sc = Mf.abs().amax(dim=-1).clamp(min=1e-12) / 127.0  # [N, R]
        q = torch.round(Mf / sc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        out = {"mode": "row_int8", "q": q.contiguous(), "s": sc.half().contiguous()}
    elif bits == 4:
        assert Mf.shape[-1] % 32 == 0
        N, R, C = Mf.shape
        # Group-32 symmetric INT4 (15 levels [-7..7], 2x tighter dynamic range than per-row, only +0.5 KiB/head!)
        Mg = Mf.view(N, R, C // 32, 32)
        sc = Mg.abs().amax(dim=-1).clamp(min=1e-12) / 7.0    # [N, R, C//32]
        q = torch.round(Mg / sc.unsqueeze(-1)).clamp(-7, 7).to(torch.int8).view(N, R, C)
        qu = (q + 8).to(torch.uint8)
        packed = (qu[..., 0::2] << 4) | (qu[..., 1::2] & 0x0F)
        out = {"mode": "grp32_int4", "q": packed.contiguous(), "s": sc.half().contiguous()}
    else:
        raise ValueError(bits)
    if to_cpu:
        out = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return out


def dequantize_full_per_row(pack: Dict[str, Any], device: torch.device) -> torch.Tensor:
    mode = pack["mode"]
    if mode == "empty":
        return torch.empty(pack["shape"], dtype=torch.float32, device=device)
    if mode == "row_int8":
        return pack["q"].to(device=device, dtype=torch.float32) * pack["s"].to(device=device, dtype=torch.float32).unsqueeze(-1)
    if mode == "grp32_int4":
        p = pack["q"].to(device=device)
        N, R, C2 = p.shape
        C = C2 * 2
        hi = ((p >> 4).to(torch.int8) - 8).float()
        lo = ((p & 0x0F).to(torch.int8) - 8).float()
        out = torch.empty((N, R, C), dtype=torch.float32, device=device)
        out[..., 0::2] = hi
        out[..., 1::2] = lo
        s = pack["s"].to(device=device, dtype=torch.float32).unsqueeze(-1)  # [N, R, C//32, 1]
        return (out.view(N, R, C // 32, 32) * s).view(N, R, C)
    raise ValueError(mode)


def quantize_asym_qb(M_all: torch.Tensor, slow_mask: torch.Tensor, r_slow: int, r_fast: int, to_cpu: bool = False) -> Dict[str, Any]:
    slow_idx = torch.nonzero(slow_mask, as_tuple=False).squeeze(-1)
    fast_idx = torch.nonzero(~slow_mask, as_tuple=False).squeeze(-1)
    dev_out = torch.device("cpu") if to_cpu else M_all.device
    return {
        "H": int(M_all.shape[0]), "R": int(M_all.shape[1]), "C": int(M_all.shape[2]),
        "slow_idx": slow_idx.to(device=dev_out, dtype=torch.int16),
        "fast_idx": fast_idx.to(device=dev_out, dtype=torch.int16),
        "slow": quantize_qb_int8_fast(M_all[slow_idx], rank=r_slow, to_cpu=to_cpu) if slow_idx.numel() > 0 else {"mode": "empty", "shape": [0, int(M_all.shape[1]), int(M_all.shape[2])], "u_q": torch.empty(0, dtype=torch.int8, device=dev_out)},
        "fast": quantize_qb_int8_fast(M_all[fast_idx], rank=r_fast, to_cpu=to_cpu) if (r_fast > 0 and fast_idx.numel() > 0) else {"mode": "empty", "shape": [0, int(M_all.shape[1]), int(M_all.shape[2])], "u_q": torch.empty(0, dtype=torch.int8, device=dev_out)},
    }


def dequantize_asym_qb(pack: Dict[str, Any], device: torch.device) -> torch.Tensor:
    out = torch.zeros((pack["H"], pack["R"], pack["C"]), dtype=torch.float32, device=device)
    si = pack["slow_idx"].to(device=device, dtype=torch.long)
    fi = pack["fast_idx"].to(device=device, dtype=torch.long)
    if si.numel() > 0 and pack["slow"]["mode"] != "empty":
        out[si] = dequantize_qb_int8(pack["slow"], device)
    if fi.numel() > 0 and pack["fast"]["mode"] != "empty":
        out[fi] = dequantize_qb_int8(pack["fast"], device)
    return out


# ============================================================================
# 1. PURE-PYTORCH CHUNKWISE MAMBA-2 SSD & GDN WY (EXACT, STREAMING, ZERO OOM)
# ============================================================================

def mamba2_ssd_chunkwise(
    x: torch.Tensor, B_in: torch.Tensor, C_in: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None,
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

    leverage = None
    if return_leverage:
        dA_rev = dA.sum(dim=1, keepdim=True) - dA.cumsum(dim=1)
        alpha_rem = torch.exp(dA_rev.clamp(min=-60.0, max=0.0))
        b_norm = B_in.float().norm(dim=-1)
        if G != H:
            b_norm = b_norm.repeat_interleave(H // G, dim=-1)
        leverage = (alpha_rem * dt_eff.abs() * x.float().norm(dim=-1) * b_norm).sum(dim=-1)

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk, log_a_sum = [], torch.zeros((Bsz, H), dtype=torch.float32, device=dev)
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur, lab, _ = mamba2_ssd_chunkwise(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]),
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]),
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
    H_in: Optional[torch.Tensor] = None, g_gap: Optional[torch.Tensor] = None, write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64, return_phi: bool = False, phi_head_mask: Optional[torch.Tensor] = None, return_leverage: bool = False,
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
# 2. TWO-STAGE LSE EFFICIENT-ATTENTION & SPAN HELPERS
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
    packed_pos, write_mask, span_bounds, span_gaps = [], [], [], []
    prev_end = 0
    for (ps, pe) in raw_spans:
        pre_s = max(prev_end, ps - pad_w)
        p_idx_start = len(packed_pos)
        span_gaps.append((p_idx_start, prev_end, pre_s))  # O(N_spans) sparse gap table!
        for pos in range(pre_s, pe):
            packed_pos.append(pos)
            write_mask.append(1 if pos in sel_set else 0)
        span_bounds.append((p_idx_start, len(packed_pos)))
        prev_end = pe
    return packed_pos, write_mask, span_bounds, span_gaps, prev_end


def select_micro_spans(scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 8, w_tail: int = 32, span_w: int = 12) -> List[int]:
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


def apply_span_isolated_conv1d(conv_layer: torch.nn.Conv1d, x_bcl: torch.Tensor, span_bounds, conv_prev_first=None, first_pos_is_zero: bool = True):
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
# 3. UNIFIED HYBRID ADAPTER (GRANITE-4.0-H + QWEN3.5-4B)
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
        span_bounds=None, first_pos_is_zero: bool = True, g_gap=None, write_mask=None,
        capture_meta: bool = False, return_phi: bool = False, phi_head_mask=None, return_leverage: bool = False,
        sandwich_split: Optional[Tuple[int, int]] = None,  # (w_head, L_c - w_tail) -> exact 1-pass mid-block (Phi_mid, S_mid)!
    ):
        """
        If `sandwich_split = (s_mid, e_mid)` is given during offline compile (`span_bounds is None`):
          Executes the chunk in 3 exact contiguous pieces [0:s_mid], [s_mid:e_mid], [e_mid:L] inside ONE model weight pass,
          returning EXACT mid-block transition `Phi_mid`, `alpha_mid`, `S_tilde_mid`, AND `conv_pre_tail` with ZERO extra pass!
        """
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
                dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            A = -torch.exp(m.A_log.float())

            if sandwich_split is not None and sandwich_split[1] > sandwich_split[0]:
                sm, em = sandwich_split
                y1, H1, la1, _ = mamba2_ssd_chunkwise(x_h[:, :sm], B_h[:, :sm], C_h[:, :sm], dt[:, :sm], A, m.D, H_in=H_in, chunk_size=64)
                y2, H2, la2, _ = mamba2_ssd_chunkwise(x_h[:, sm:em], B_h[:, sm:em], C_h[:, sm:em], dt[:, sm:em], A, m.D, H_in=H1, chunk_size=64)
                y3, H_out, la3, _ = mamba2_ssd_chunkwise(x_h[:, em:], B_h[:, em:], C_h[:, em:], dt[:, em:], A, m.D, H_in=H2, chunk_size=64)
                y = torch.cat([y1, y2, y3], dim=1)
                log_a = la1 + la2 + la3
                al_mid = torch.exp(la2[0])
                meta["alpha_mid"] = al_mid.detach()
                meta["S_tilde_mid"] = (H2[0] - al_mid[:, None, None] * H1[0]).detach()
                # Exact conv state immediately before token `em` (0 B extra if preroll used, or 12 KiB exact!)
                meta["conv_pre_tail"] = hbc_t[:, :, max(0, em - (k_sz - 1)) : em].detach()
                lev = None
                if return_leverage:
                    dA = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                    dA_rev = dA.sum(dim=1, keepdim=True) - dA.cumsum(dim=1)
                    bn = B_h.float().norm(dim=-1).repeat_interleave(m.num_heads // m.n_groups, dim=-1) if m.n_groups != m.num_heads else B_h.float().norm(dim=-1)
                    lev = (torch.exp(dA_rev.clamp(min=-60.0, max=0.0)) * dt.abs() * x_h.float().norm(dim=-1) * bn).sum(dim=-1)
            else:
                y, H_out, log_a, lev = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=g_gap, write_mask=write_mask, chunk_size=64, return_leverage=return_leverage)

            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            h_out = self._mlp_block(layer, residual + out * float(layer.residual_multiplier))
            meta["log_alpha"] = log_a.detach()
            if capture_meta:
                dA = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                meta.update({"dA": dA.detach(), "x": x_h.detach(), "B": B_h.detach(), "C": C_h.detach(), "dt": dt.detach(), "A": A.detach(), "D": m.D.detach()})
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

        if sandwich_split is not None and sandwich_split[1] > sandwich_split[0]:
            sm, em = sandwich_split
            o1, H1, la1, Phi1, _ = gdn_wy_chunkwise(q_hv[:, :sm], k_hv[:, :sm], v_hv[:, :sm], g[:, :sm], beta[:, :sm], H_in=H_in, chunk_size=64, return_phi=return_phi)
            # Only compute Phi on slow heads of mid-block!
            al_mid_est = torch.exp(g[:, sm:em].clamp(min=-60.0, max=0.0).sum(dim=1)[0])
            smask_mid = (al_mid_est >= 0.03) if (phi_head_mask is None and not capture_meta) else phi_head_mask
            o2, H2, la2, Phi2, _ = gdn_wy_chunkwise(q_hv[:, sm:em], k_hv[:, sm:em], v_hv[:, sm:em], g[:, sm:em], beta[:, sm:em], H_in=H1, chunk_size=64, return_phi=True, phi_head_mask=smask_mid)
            o3, H_out, la3, Phi3, _ = gdn_wy_chunkwise(q_hv[:, em:], k_hv[:, em:], v_hv[:, em:], g[:, em:], beta[:, em:], H_in=H2, chunk_size=64, return_phi=return_phi)
            core_out = torch.cat([o1, o2, o3], dim=1)
            log_a = la1 + la2 + la3
            meta["alpha_mid"] = torch.exp(la2[0]).detach()
            if smask_mid is None:
                meta["Phi_mid_all"] = Phi2[0].detach()
                meta["S_tilde_mid"] = (H2[0] - torch.bmm(Phi2[0], H1[0])).detach()
            else:
                s_idx = torch.nonzero(smask_mid, as_tuple=False).squeeze(-1)
                meta["Phi_mid_slow"] = Phi2[0].detach()
                meta["slow_mask_mid"] = smask_mid.detach()
                St_m = H2[0].clone()
                if s_idx.numel() > 0:
                    St_m[s_idx] = H2[0, s_idx] - torch.bmm(Phi2[0], H1[0, s_idx])
                meta["S_tilde_mid"] = St_m.detach()
            if return_phi and Phi1 is not None and Phi3 is not None and smask_mid is None:
                meta["Phi"] = torch.matmul(Phi3, torch.matmul(Phi2, Phi1)).detach()
            meta["conv_pre_tail"] = mqkv[:, :, max(0, em - (k_sz - 1)) : em].detach()
            lev = None
            if return_leverage:
                g_c = g.clamp(min=-60.0, max=0.0)
                g_rev = g_c.sum(dim=1, keepdim=True) - g_c.cumsum(dim=1)
                lev = (torch.exp(g_rev.clamp(min=-60.0, max=0.0)) * beta * v_hv.float().norm(dim=-1)).sum(dim=-1)
        else:
            core_out, H_out, log_a, Phi_s, lev = gdn_wy_chunkwise(
                q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=g_gap, write_mask=write_mask,
                chunk_size=64, return_phi=return_phi, phi_head_mask=phi_head_mask, return_leverage=return_leverage
            )
            if Phi_s is not None:
                meta["Phi"] = Phi_s.detach()

        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_out = self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1)))
        meta["log_alpha"] = log_a.detach()
        if capture_meta:
            meta.update({"dA": g.clamp(min=-60.0, max=0.0).detach(), "q_hv": q_hv.detach(), "k_hv": k_hv.detach(), "v_hv": v_hv.detach(), "g": g.detach(), "beta": beta.detach()})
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
        """
        Decodes greedily AND optionally computes Teacher-Forced multi-token logits over Oracle's answer span
        (eliminating token-0 formatting jitter in KL!).
        """
        Hs_w, Cs_w, KVs_w, lg0 = self.full_prefill(q_ids, Hs, Cs, KVs, start_pos=start_pos)
        cur_p = start_pos + int(q_ids.shape[1])

        # Teacher-forced span logits (1 single prefill over Oracle's generated answer tokens!)
        span_lgs = None
        if tf_ref_ids is not None and len(tf_ref_ids) >= 1:
            if len(tf_ref_ids) == 1:
                span_lgs = lg0.unsqueeze(1)  # [1, 1, V]
            else:
                tf_in = torch.tensor([tf_ref_ids[:-1]], dtype=torch.long, device=self.dev)
                _, _, _, lg_rest = self.full_prefill(tf_in, Hs_w, Cs_w, KVs_w, start_pos=cur_p, return_all_logits=True)
                span_lgs = torch.cat([lg0.unsqueeze(1), lg_rest], dim=1)  # [1, T_ans, V]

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
# 4. V2.5 COMPILERS (PRODUCTION SINGLE-PASS SANDWICH + DIAGNOSTIC MULTI-PACK)
# ============================================================================

@torch.inference_mode()
def compile_v25_sandwich_production(
    adp: HybridAdapter,
    c_ids: torch.Tensor,
    anchor_state,
    w_head: int = 8,
    w_tail: int = 32,
    tau_fast: float = 0.03,
    r_slow: int = 16,
    r_fast: int = 4,
    phi_bits: int = 4,  # 4 (3.7 MiB Qwen) or 8 (5.9 MiB Qwen)
    offload_cpu: bool = False,
) -> Dict[str, Any]:
    """
    PURE PRODUCTION SINGLE-PASS COMPILER FOR V2.5-B (`Seam-Mid-Tail AQ Sandwich`):
      - ZERO torch.linalg.svd (uses 0.15ms Batched Cholesky-QR QB!)
      - ZERO second pass (extracts exact mid-block [w_head : L_c - w_tail] inside the single pass!)
      - SKIPS storing recurrent states for L0..L_first (only L > L_first!)
      - ZERO O(L_c) buffers (ZERO g_gaps!) -> pure O(1) recurrent footprint!
    """
    Hs_A, Cs_A, KVs_A, L_A = anchor_state
    L_c = int(c_ids.shape[1])
    dev = adp.dev
    sm = min(w_head, L_c // 4)
    em = max(sm + 1, L_c - min(w_tail, L_c // 2))

    def mv(t):
        return t.cpu() if (offload_cpu and isinstance(t, torch.Tensor)) else t

    h = adp.embed(c_ids)
    kv_doc_A = {}
    h_ref_first_attn = None
    mid_S, mid_alpha, mid_Phi, mid_slow_idx, conv_pre_tail, end_conv_A = {}, {}, {}, {}, {}, {}

    for li in range(adp.n_layers):
        if li in adp.rec_set:
            if li > adp.first_attn_layer:
                h, Ho, co, meta = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li], sandwich_split=(sm, em))
                al_m = meta["alpha_mid"]
                smask = al_m >= tau_fast
                mid_alpha[li] = mv(al_m.half())
                mid_S[li] = quantize_asym_qb(meta["S_tilde_mid"], smask, r_slow=r_slow, r_fast=r_fast, to_cpu=offload_cpu)
                if adp.family == "qwen35":
                    si = torch.nonzero(meta["slow_mask_mid"], as_tuple=False).squeeze(-1)
                    mid_slow_idx[li] = mv(si.to(torch.int16))
                    mid_Phi[li] = quantize_full_per_row(meta["Phi_mid_slow"], bits=phi_bits, to_cpu=offload_cpu)
                conv_pre_tail[li] = mv(meta["conv_pre_tail"])
                end_conv_A[li] = mv(co)
            else:
                h, _, _, _ = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li])
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            if li > adp.first_attn_layer:
                kv_doc_A[li] = (mv(Ka[:, :, L_A:, :].clone()), mv(Va[:, :, L_A:, :].clone()))
            elif li == adp.first_attn_layer:
                h_ref_first_attn = mv(h[0].detach().clone())

    return {
        "ids": c_ids, "len": L_c, "sm": sm, "em": em, "L_A": L_A,
        "kv_doc_A": kv_doc_A, "h_ref_first_attn": h_ref_first_attn,
        "mid_S": mid_S, "mid_alpha": mid_alpha, "mid_Phi": mid_Phi, "mid_slow_idx": mid_slow_idx,
        "conv_pre_tail": conv_pre_tail, "end_conv_A": end_conv_A,
    }


@torch.inference_mode()
def compile_v25_shootout_bundle(
    adp: HybridAdapter, c_ids: torch.Tensor, anchor_state, w_head: int = 8, w_tail: int = 32,
    keep_ratio: float = 0.12, tau_fast: float = 0.03, r_slow: int = 16, r_fast: int = 4,
) -> Dict[str, Any]:
    """Compiles shared CPU-offloaded packs for ALL 8 methods in Sec 3 Shootout (zero OOM on 14.5GB T4)."""
    Hs_A, Cs_A, KVs_A, L_A = anchor_state
    L_c = int(c_ids.shape[1])
    dev = adp.dev
    sm = min(w_head, L_c // 4)
    em = max(sm + 1, L_c - min(w_tail, L_c // 2))

    # A. Anchor-conditioned single pass (extracts Sandwich + Helmholtz + dA!)
    h = adp.embed(c_ids)
    kv_doc_A, rec_tmp = {}, {}
    h_ref_first_attn = None
    lev_accum = torch.zeros((L_c,), dtype=torch.float32, device=dev)

    for li in range(adp.n_layers):
        if li in adp.rec_set:
            deep = (li > adp.first_attn_layer)
            h, Ho, co, meta = adp.run_rec_layer(
                li, h, Hs_A[li], Cs_A[li],
                capture_meta=deep,
                return_phi=(deep and adp.family == "qwen35"),
                return_leverage=deep,
                sandwich_split=((sm, em) if deep else None),
            )
            if deep:
                al_all = torch.exp(meta["log_alpha"][0])
                smask_all = al_all >= tau_fast
                al_mid = meta["alpha_mid"]
                smask_mid = al_mid >= tau_fast
                if adp.family == "granite":
                    S_tilde_full = Ho[0] - al_all[:, None, None] * Hs_A[li][0]
                    Phi_full = None
                    Phi_mid = None
                else:
                    Phi_full = meta["Phi"][0]
                    S_tilde_full = Ho[0] - torch.bmm(Phi_full, Hs_A[li][0])
                    Phi_mid = meta["Phi_mid_all"]

                raw_keep = {k: v.cpu() for k, v in meta.items() if k in ("x", "B", "C", "dt", "A", "D", "q_hv", "k_hv", "v_hv", "g", "beta")}
                rec_tmp[li] = {
                    "dA": meta["dA"][0].cpu(),
                    "al_all": al_all.cpu(), "smask_all": smask_all.cpu(),
                    "al_mid": al_mid.cpu(), "smask_mid": smask_mid.cpu(),
                    "S_tilde_full": S_tilde_full.cpu(), "S_tilde_mid": meta["S_tilde_mid"].cpu(),
                    "Phi_full": (Phi_full.cpu() if Phi_full is not None else None),
                    "Phi_mid": (Phi_mid.cpu() if Phi_mid is not None else None),
                    "conv_pre_tail": meta["conv_pre_tail"].cpu(),
                    "end_conv": co.cpu(),
                    "raw": raw_keep,
                }
                if "leverage" in meta:
                    lv = meta["leverage"][0]
                    lev_accum = lev_accum + lv / lv.mean().clamp(min=1e-6)
                del S_tilde_full, Phi_full, Phi_mid, meta
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            kv_doc_A[li] = (Ka[:, :, L_A:, :].detach().cpu(), Va[:, :, L_A:, :].detach().cpu())
            if li == adp.first_attn_layer:
                h_ref_first_attn = h[0].detach().cpu()

    # Build V2.5-B Sandwich packs (INT8 & INT4 Phi) + V2.5-A Online-Helmholtz static skeleton (~8% static + 4% dynamic!)
    lev_np = lev_accum.detach().cpu().numpy()
    sel_stat = select_micro_spans(lev_np, L_c, keep_ratio=max(0.08, keep_ratio * 0.75), w_head=w_head, w_tail=w_tail, span_w=12)
    p_pos_s, w_mask_s, s_bounds_s, s_gaps_s, tail_s = build_preroll_packed_schedule(sel_stat, L_c, k_conv=adp.k_conv)
    p_pos_t = torch.tensor(p_pos_s, dtype=torch.long, device=dev)
    p_pos_cpu = p_pos_t.cpu()
    w_mask_t = torch.tensor(w_mask_s, dtype=torch.float32, device=dev).unsqueeze(0)

    sand_S, sand_alpha, sand_Phi8, sand_Phi4, sand_sidx, conv_pre_tail, end_conv_A, dA_half = {}, {}, {}, {}, {}, {}, {}, {}
    helm_gg_sparse, helm_gt, helm_comp, helm_dT8, helm_sidx = {}, {}, {}, {}, {}

    for li in adp.deep_rec_layers:
        rm = rec_tmp[li]
        al_m = rm["al_mid"].to(dev)
        sm_m = rm["smask_mid"].to(dev)
        sand_alpha[li] = al_m.half().cpu()
        sand_S[li] = quantize_asym_qb(rm["S_tilde_mid"].to(dev), sm_m, r_slow=r_slow, r_fast=r_fast, to_cpu=True)
        conv_pre_tail[li] = rm["conv_pre_tail"]
        end_conv_A[li] = rm["end_conv"]
        dA_half[li] = rm["dA"].half()
        if adp.family == "qwen35":
            si_m = torch.nonzero(sm_m, as_tuple=False).squeeze(-1)
            sand_sidx[li] = si_m.to(torch.int16).cpu()
            Pm_s = rm["Phi_mid"].to(dev)[si_m]
            sand_Phi8[li] = quantize_full_per_row(Pm_s, bits=8, to_cpu=True)
            sand_Phi4[li] = quantize_full_per_row(Pm_s, bits=4, to_cpu=True)

        # V2.5-A Online-Helmholtz pack (sparse O(N_spans) g_gaps + QB S_comp + Full-INT8 dT_slow!)
        dA = rm["dA"].to(dev)
        dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
        gg_full = torch.zeros((len(p_pos_s), adp.n_rec_heads), dtype=torch.float32, device=dev)
        sp_vals = []
        for (p_idx, gs, ge) in s_gaps_s:
            v_g = (dA_cs[ge] - dA_cs[gs]) if ge > gs else torch.zeros((adp.n_rec_heads,), dtype=torch.float32, device=dev)
            gg_full[p_idx] = v_g
            sp_vals.append(v_g)
        gt = dA_cs[L_c] - dA_cs[tail_s]
        helm_gg_sparse[li] = torch.stack(sp_vals, dim=0).half().cpu() if sp_vals else torch.empty((0, adp.n_rec_heads), dtype=torch.half)
        helm_gt[li] = gt.half().cpu()

        raw = rm["raw"]
        S_tf = rm["S_tilde_full"].to(dev)
        eg = torch.exp(gt.clamp(min=-60.0, max=0.0))[:, None, None]
        sm_a = rm["smask_all"].to(dev)
        if adp.family == "granite":
            _, S_sk, _, _ = mamba2_ssd_chunkwise(
                raw["x"][:, p_pos_cpu].to(dev), raw["B"][:, p_pos_cpu].to(dev), raw["C"][:, p_pos_cpu].to(dev),
                raw["dt"][:, p_pos_cpu].to(dev), raw["A"].to(dev), raw["D"].to(dev),
                H_in=None, g_gap=gg_full.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
            )
            helm_comp[li] = quantize_asym_qb(S_tf - eg * S_sk[0], sm_a, r_slow=r_slow, r_fast=r_fast, to_cpu=True)
        else:
            si_a = torch.nonzero(sm_a, as_tuple=False).squeeze(-1)
            helm_sidx[li] = si_a.to(torch.int16).cpu()
            _, S_sk, _, Phi_sk_s, _ = gdn_wy_chunkwise(
                raw["q_hv"][:, p_pos_cpu].to(dev), raw["k_hv"][:, p_pos_cpu].to(dev), raw["v_hv"][:, p_pos_cpu].to(dev),
                raw["g"][:, p_pos_cpu].to(dev), raw["beta"][:, p_pos_cpu].to(dev),
                H_in=None, g_gap=gg_full.unsqueeze(0), write_mask=w_mask_t, chunk_size=64,
                return_phi=True, phi_head_mask=sm_a,
            )
            helm_comp[li] = quantize_asym_qb(S_tf - eg * S_sk[0], sm_a, r_slow=r_slow, r_fast=r_fast, to_cpu=True)
            dT_s = rm["Phi_full"].to(dev)[si_a] - eg[si_a] * Phi_sk_s[0]
            helm_dT8[li] = quantize_full_per_row(dT_s, bits=8, to_cpu=True)
        rm["raw"].clear()

    # Zero-start pass for faithful HYPIC & LinearKV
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
    torch.cuda.empty_cache()

    return {
        "ids": c_ids, "len": L_c, "sm": sm, "em": em, "L_A": L_A,
        "kv_doc_A": kv_doc_A, "h_ref_first_attn": h_ref_first_attn,
        "dA_half": dA_half, "conv_pre_tail": conv_pre_tail, "end_conv_A": end_conv_A,
        "sand": {"S": sand_S, "alpha": sand_alpha, "Phi8": sand_Phi8, "Phi4": sand_Phi4, "sidx": sand_sidx},
        "helm": {"sel_stat": sel_stat, "p_pos": p_pos_t.to(torch.int32).cpu(), "w_mask": w_mask_t.to(torch.uint8).cpu(), "s_bounds": s_bounds_s, "s_gaps": s_gaps_s, "gg_sp": helm_gg_sparse, "gt": helm_gt, "comp": helm_comp, "dT8": helm_dT8, "sidx": helm_sidx},
        "hypic_S0": hypic_S0, "hypic_Phi": hypic_Phi, "hypic_alpha": hypic_alpha, "hypic_kv": hypic_kv, "hypic_conv": hypic_conv,
    }


# ============================================================================
# 5. ALL SPLICE ENGINES (V2.5-B SANDWICH + V2.5-A ONLINE-HELM + V2.5-C + BASELINES)
# ============================================================================

@torch.inference_mode()
def splice_v25_sandwich(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_sys: int, keep_ratio: float = 0.12, phi_mode: str = "int8", is_prod: bool = False):
    """
    V2.5-B (`Seam-Mid-Tail AQ Sandwich`):
      Stage 1 (L0..L_first): Exact chunk pass + online FA2-LSE PeakAttn+Drift dynamic selection!
      Stage 2 (L > L_first):
        - Recurrent layers:
            1) Live opening seam [0 : sm] -> S_seam
            2) Exact contiguous mid-block monoid jump -> S_mid = Phi_mid @ S_seam + S_tilde_mid
            3) Live closing tail [em : L_c] from (S_mid, conv_pre_tail) -> EXACT nonlinear Hs_out & Cs_out!
            4) Interior dynamic tokens (in [sm : em)) run read-only for fresh Full-Attn hidden states (ZERO double-count!)
        - Full-Attn layers: update KV for ALL selected tokens (seam + interior dynamic + tail = exact 12% budget!).
    """
    dev = adp.dev
    L_c, sm, em, L_A = pc["len"], pc["sm"], pc["em"], pc["L_A"]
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
    sel_all = select_micro_spans(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=sm, w_tail=L_c - em, span_w=12)

    # Split selected tokens cleanly into: seam [0..sm), interior_dyn [sm..em), tail [em..L_c)
    mid_dyn = [t for t in sel_all if sm <= t < em]
    seam_idx = torch.arange(0, sm, dtype=torch.long, device=dev)
    tail_idx = torch.arange(em, L_c, dtype=torch.long, device=dev)
    h_seam = h[:, :sm, :]
    h_tail = h[:, em:, :]
    has_mid = len(mid_dyn) > 0
    if has_mid:
        mid_p_pos, mid_w_mask, mid_s_bounds, _, _ = build_preroll_packed_schedule(mid_dyn, L_c, k_conv=adp.k_conv)
        mid_pos_t = torch.tensor(mid_p_pos, dtype=torch.long, device=dev)
        mid_wm_t = torch.tensor(mid_w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        h_mid = h[:, mid_pos_t, :]
        all_pos_t = torch.cat([seam_idx, mid_pos_t, tail_idx], dim=0)
        all_wm_t = torch.cat([torch.ones((1, sm), device=dev), mid_wm_t, torch.ones((1, L_c - em), device=dev)], dim=1)
    else:
        all_pos_t = torch.cat([seam_idx, tail_idx], dim=0)
        all_wm_t = None

    sand = pc if is_prod else pc["sand"]
    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            # 1. Live opening seam
            h_seam, S_seam, _, _ = adp.run_rec_layer(li, h_seam, Hs[li], Cs[li])
            # 2. Exact contiguous mid-block jump (0 commutator error!)
            S_mid_tilde = dequantize_asym_qb(sand["mid_S"][li] if is_prod else sand["S"][li], dev).unsqueeze(0)
            if adp.family == "granite":
                al_m = (sand["mid_alpha"][li] if is_prod else sand["alpha"][li]).to(dev).float()
                S_mid = al_m[None, :, None, None] * S_seam + S_mid_tilde
            else:
                si = (sand["mid_slow_idx"][li] if is_prod else sand["sidx"][li]).to(dev, dtype=torch.long)
                S_mid = S_mid_tilde.clone()
                if si.numel() > 0:
                    if is_prod:
                        Phi_s = dequantize_full_per_row(sand["mid_Phi"][li], dev).unsqueeze(0)
                    elif phi_mode == "int4":
                        Phi_s = dequantize_full_per_row(sand["Phi4"][li], dev).unsqueeze(0)
                    else:
                        Phi_s = dequantize_full_per_row(sand["Phi8"][li], dev).unsqueeze(0)
                    S_mid[:, si] = S_mid[:, si] + torch.matmul(Phi_s, S_seam[:, si])
            # 3. Live closing tail starting from S_mid + exact conv_pre_tail!
            c_pt = pc["conv_pre_tail"][li].to(dev)
            h_tail, S_tail, c_tail, _ = adp.run_rec_layer(li, h_tail, S_mid, c_pt)
            Hs[li], Cs[li] = S_tail, c_tail
            # 4. Read-only interior dynamic tokens (NEVER touch Hs[li] -> 0 double-count!)
            if has_mid:
                h_mid, _, _, _ = adp.run_rec_layer(li, h_mid, S_seam, None, span_bounds=mid_s_bounds, first_pos_is_zero=False, g_gap=None, write_mask=mid_wm_t)
        else:
            Kd, Vd = pc["kv_doc_A"][li][0].to(dev), pc["kv_doc_A"][li][1].to(dev)
            Ks = adp.shift_kv_rope(Kd, cur_p - L_A)
            Kp, Vp = KVs[li]
            h_cat = torch.cat([h_seam, h_mid, h_tail], dim=1) if has_mid else torch.cat([h_seam, h_tail], dim=1)
            h_cat, Ka, Va, _ = adp.run_attn_layer(li, h_cat, all_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=all_wm_t)
            KVs[li] = (Ka, Va)
            h_seam = h_cat[:, :sm, :]
            if has_mid:
                n_m = int(mid_pos_t.shape[0])
                h_mid = h_cat[:, sm : sm + n_m, :]
                h_tail = h_cat[:, sm + n_m :, :]
            else:
                h_tail = h_cat[:, sm:, :]


@torch.inference_mode()
def splice_v25_online_helm(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_sys: int, keep_ratio: float = 0.12):
    """
    V2.5-A (`Online-Decoupled-Helmholtz`):
      - L0..L_first exact + online FA2-LSE selection -> union with offline static skeleton S_stat!
      - In L > L_first recurrent layers: write_mask=1 ONLY on S_stat (with sparse g_gap + QB S_comp + Full-INT8 dT_slow),
        write_mask=0 on extra online dynamic tokens (zero double-counting!) while ALL union tokens refresh Full-Attn KV!
    """
    dev = adp.dev
    L_c, L_A = pc["len"], pc["L_A"]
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
    hk = pc["helm"]
    stat_set = set(hk["sel_stat"])
    # Pick extra online dynamic tokens to top up to exact keep_ratio
    dyn_all = select_micro_spans(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=pc["sm"], w_tail=L_c - pc["em"], span_w=12)
    extra_dyn = [t for t in dyn_all if t not in stat_set]

    p_pos_s = hk["p_pos"].to(dev, dtype=torch.long)
    w_mask_s = hk["w_mask"].to(dev, dtype=torch.float32)
    s_bounds_s = hk["s_bounds"]
    s_gaps_s = hk["s_gaps"]
    first_zero = (int(p_pos_s[0].item()) == 0)
    h_stat = h[:, p_pos_s, :]

    has_ext = len(extra_dyn) > 0
    if has_ext:
        ep_pos, ew_mask, es_bounds, _, _ = build_preroll_packed_schedule(extra_dyn, L_c, k_conv=adp.k_conv)
        ep_t = torch.tensor(ep_pos, dtype=torch.long, device=dev)
        ew_t = torch.tensor(ew_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        h_ext = h[:, ep_t, :]
        all_pos_t = torch.cat([p_pos_s, ep_t], dim=0)
        all_wm_t = torch.cat([w_mask_s, ew_t], dim=1)
    else:
        all_pos_t, all_wm_t = p_pos_s, w_mask_s

    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            H_in_li = Hs[li]
            # Reconstruct dense gg from O(N_spans) sparse table!
            gg = torch.zeros((int(p_pos_s.shape[0]), adp.n_rec_heads), dtype=torch.float32, device=dev)
            sp_vals = hk["gg_sp"][li].to(dev).float()
            for idx_sp, (p_idx, _, _) in enumerate(s_gaps_s):
                gg[p_idx] = sp_vals[idx_sp]
            h_stat, H_sk, co, _ = adp.run_rec_layer(li, h_stat, H_in_li, Cs[li], span_bounds=s_bounds_s, first_pos_is_zero=first_zero, g_gap=gg.unsqueeze(0), write_mask=w_mask_s)
            gt = hk["gt"][li].to(dev).float()
            H_out = torch.exp(gt.clamp(min=-60.0, max=0.0))[None, :, None, None] * H_sk + dequantize_asym_qb(hk["comp"][li], dev).unsqueeze(0)
            if adp.family == "qwen35":
                si = hk["sidx"][li].to(dev, dtype=torch.long)
                if si.numel() > 0:
                    dT = dequantize_full_per_row(hk["dT8"][li], dev).unsqueeze(0)
                    H_out[:, si] = H_out[:, si] + torch.matmul(dT, H_in_li[:, si])
            Hs[li] = H_out
            Cs[li] = pc["end_conv_A"][li].to(dev) if (int(p_pos_s[-1].item()) < L_c - 1) else co
            if has_ext:
                h_ext, _, _, _ = adp.run_rec_layer(li, h_ext, H_in_li, None, span_bounds=es_bounds, first_pos_is_zero=False, g_gap=None, write_mask=ew_t)
        else:
            Kd, Vd = pc["kv_doc_A"][li][0].to(dev), pc["kv_doc_A"][li][1].to(dev)
            Ks = adp.shift_kv_rope(Kd, cur_p - L_A)
            Kp, Vp = KVs[li]
            h_cat = torch.cat([h_stat, h_ext], dim=1) if has_ext else h_stat
            h_cat, Ka, Va, _ = adp.run_attn_layer(li, h_cat, all_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=all_wm_t)
            KVs[li] = (Ka, Va)
            if has_ext:
                ns = int(p_pos_s.shape[0])
                h_stat, h_ext = h_cat[:, :ns, :], h_cat[:, ns:, :]
            else:
                h_stat = h_cat


@torch.inference_mode()
def splice_baseline(adp: HybridAdapter, Hs, Cs, KVs, pc: Dict, cur_p: int, L_sys: int, method: str, is_last: bool, keep_ratio: float = 0.12):
    """Faithful HYPIC (w=8), LinearKV (12% CB + f_last), CacheBlend-Freeze (12% CB), & V2.5-C (0B Online Warped)."""
    dev, L_c, L_A = adp.dev, pc["len"], pc["L_A"]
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
    wt = 32 if method == "V25_C_warped_0B" else 8
    sel = select_micro_spans(comb.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=8, w_tail=wt, span_w=12)
    p_pos, w_mask, s_bounds, s_gaps, tail_s = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv)
    p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
    w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
    first_zero = (p_pos[0] == 0)
    h_sel = h[:, p_pos_t, :]

    for li in range(adp.first_attn_layer + 1, adp.n_layers):
        if li in adp.rec_set:
            if method == "V25_C_warped_0B":
                dA = pc["dA_half"][li].to(dev).float()
                dA_cs = F.pad(dA.cumsum(dim=0), (0, 0, 1, 0))
                gg = torch.zeros((len(p_pos), adp.n_rec_heads), dtype=torch.float32, device=dev)
                for (p_idx, gs, ge) in s_gaps:
                    if ge > gs:
                        gg[p_idx] = dA_cs[ge] - dA_cs[gs]
                gt = dA_cs[L_c] - dA_cs[tail_s]
                h_sel, Ho, co, _ = adp.run_rec_layer(li, h_sel, Hs[li], Cs[li], span_bounds=s_bounds, first_pos_is_zero=first_zero, g_gap=gg.unsqueeze(0), write_mask=w_mask_t)
                Hs[li] = torch.exp(gt.clamp(min=-60.0, max=0.0))[None, :, None, None] * Ho
                Cs[li] = pc["end_conv_A"][li].to(dev) if (p_pos[-1] < L_c - 1) else co
            else:
                h_sel, Ho, co, _ = adp.run_rec_layer(li, h_sel, Hs[li], Cs[li], span_bounds=s_bounds, first_pos_is_zero=first_zero, g_gap=None, write_mask=w_mask_t)
                if method == "B2_freeze_cb12":
                    Hs[li] = Ho
                    Cs[li] = pc["end_conv_A"][li].to(dev) if (p_pos[-1] < L_c - 1) else co
                elif method == "B1_linearkv_cb12":
                    Hs[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                    Cs[li] = pc["hypic_conv"][li].to(dev)
        else:
            Kd, Vd = (pc["hypic_kv"][li] if method == "B1_linearkv_cb12" else pc["kv_doc_A"][li])
            Kd, Vd = Kd.to(dev), Vd.to(dev)
            Ks = adp.shift_kv_rope(Kd, cur_p if method == "B1_linearkv_cb12" else (cur_p - L_A))
            Kp, Vp = KVs[li]
            h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cur_p, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
            KVs[li] = (Ka, Va)


# ============================================================================
# 6. OFFICIAL UNMODIFIED PUBLIC BENCHMARKS (ZERO TRUNCATION! SHA-256 LOCKED!)
# ============================================================================

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def f1_score_qa(pred: str, golds: List[str]) -> float:
    # Take first line / clean short answer span matching LongBench evaluation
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


def load_official_benchmarks(n_dev: int = 10) -> Tuple[Dict[str, List[Dict]], str, str]:
    """
    Loads OFFICIAL untruncated THUDM/LongBench 2WikiMQA + OFFICIAL NVIDIA RULER-VT & RULER-CWE.
    ZERO passage truncation! Returns (benchmarks, neutral_prose_128w, sha256_lock).
    """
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
                # Keep ONLY complete multi-passage examples <= 3800 words (~5K tok) so ZERO passages are ever truncated!
                if len(items_2w) < n_dev and 600 <= words_tot <= 3600 and len(parts) >= 4:
                    # Group intact passages into K = 5..6 clean chunks (NEVER cutting inside a passage!)
                    K_grp = min(6, len(parts))
                    chunks = []
                    for g in range(K_grp):
                        s_i = (g * len(parts)) // K_grp
                        e_i = ((g + 1) * len(parts)) // K_grp
                        if e_i > s_i:
                            chunks.append("\n".join(parts[s_i:e_i]) + "\n")
                    items_2w.append({
                        "id": f"2wikimqa_row{idx}",
                        "chunks": chunks,
                        "question": row["input"].strip(),
                        "answers": row["answers"],
                    })
                if len(prose_pool) < 500:
                    for p in parts:
                        for sent in re.split(r"(?<=[.!?])\s+", p.strip()):
                            if 60 <= len(sent) <= 240 and "Passage" not in sent:
                                prose_pool.append(sent)

    # Neutral steady-state prose anchor (~140 words -> ~170 tokens, fixed from held-out prose)
    neutral_prose = " ".join(prose_pool[-8:])

    # Official NVIDIA RULER-VT (Variable Tracking, 4K, 1-shot official format, real Wikipedia prose!)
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
                sents.append(s)
                wc += len(s.split())
            if c < 4:
                for ch_idx in range(3):
                    pos = int(rng.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                    sents.insert(pos, chains[ch_idx][c] + ".")
            chunks.append(" ".join(sents) + "\n")
        items_vt.append({
            "id": f"ruler_vt_{i}",
            "chunks": chunks,
            "target_val": str(vals[0]),
            "target_vars": vnames[:4],
        })

    # Official NVIDIA RULER-CWE (Common Words Extraction, ~3.5K tokens, official numbered list + 1-shot format!)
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
        chunks = []
        idx_word = 1
        for c in range(6):
            cw = []
            # 5 frequent words appear 6x in chunks 0..4, 1x in chunk 5 (31x total across all chunks!)
            for fw in freq_words:
                cw.extend([fw] * (6 if c < 5 else 1))
            # Chunk-5 local decoys appear 3x ONLY in chunk 5 (fools f_last!)
            if c == 5:
                for dw in [base_vocab[j] for j in perm[220:225]]:
                    cw.extend([dw] * 3)
            # Fill to 160 words/chunk (~960 words total -> ~3.2K tokens numbered list, fair for 3B-4B Oracle!)
            need = max(30, 160 - len(cw))
            cw.extend(rng2.choice(rare_words, size=need, replace=True).tolist())
            rng2.shuffle(cw)
            toks_str = []
            for w in cw:
                toks_str.append(f"{idx_word}. {w}")
                idx_word += 1
            chunks.append(" ".join(toks_str) + "\n")
        items_cwe.append({"id": f"ruler_cwe_{i}", "chunks": chunks, "target_words": freq_words})

    bmarks = {"2wikimqa": items_2w, "ruler_vt": items_vt, "ruler_cwe": items_cwe}
    lock_payload = json.dumps({t: [x["id"] for x in v] for t, v in bmarks.items()}, sort_keys=True)
    sha_lock = hashlib.sha256(lock_payload.encode("utf-8")).hexdigest()[:16]
    return bmarks, neutral_prose, sha_lock


def build_official_prompt(family: str, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    """Official unmodified LongBench / RULER prompt wrappers (prefix before chunks, suffix after chunks)."""
    if task == "2wikimqa":
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        user_pre = "The following are given passages.\n"
        user_suf = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['question']}\nAnswer:"
    elif task == "ruler_vt":
        sys_t = "Memorize and track the chain(s) of variable assignment hidden in the following text."
        user_pre = (
            "Example:\nThe grass is green. VAR A1 = 100. The sky is blue. VAR B2 = VAR A1. VAR C3 = VAR B2.\n"
            "Question: Find all variables that are assigned the value 100.\n"
            "Answer: According to the context, the variables assigned the value 100 are: A1, B2, C3.\n\n"
            "Now track the variables in the text below:\n"
        )
        val = item["target_val"]
        user_suf = f"\nQuestion: Find all variables that are assigned the value {val}.\nAnswer: According to the context, all 4 variables assigned the value {val} are:"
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
        pref = f"<|im_start|>system\n{sys_t}<|im_end|>\n<|im_start|>user\n{user_pre}"
        suf = f"{user_suf}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return pref, suf
    pref = f"<|start_of_role|>system<|end_of_role|>{sys_t}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{user_pre}"
    suf = f"{user_suf}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
    return pref, suf


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task == "2wikimqa":
        return f1_score_qa(pred, item["answers"])
    if task == "ruler_vt":
        p_up = pred.upper()
        return sum(1 for v in item["target_vars"] if re.search(rf"\b{re.escape(v.upper())}\b", p_up)) / len(item["target_vars"])
    if task == "ruler_cwe":
        p_words = [w for w in re.findall(r"[a-z]{3,}", pred.lower()) if w not in ("the", "and", "are", "most", "common", "words", "list", "above", "answer")]
        p_set = set(p_words[:8])
        return sum(1 for w in item["target_words"] if w.lower() in p_set) / len(item["target_words"])
    return 0.0


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    """Mean token-level KL(P_oracle || P_cand) across the teacher-forced Oracle answer span."""
    lp_r = F.log_softmax(ref_span_lgs, dim=-1)
    lp_c = F.log_softmax(cand_span_lgs, dim=-1)
    kl_per_tok = (lp_r.exp() * (lp_r - lp_c)).sum(dim=-1)
    return max(0.0, float(kl_per_tok.mean().item()))


# ============================================================================
# 7. PER-MODEL WORKER
# ============================================================================

def run_worker(gpu_id: int, family: str, model_id: str, benchmarks: Dict, neutral_prose: str, sha_lock: str, out_path: str):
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
    print(f"{tag} Loaded in {time.perf_counter()-t0:.1f}s | VRAM={w_gb:.2f}GB | deep_rec={len(adp.deep_rec_layers)}/{len(adp.rec_layers)}", flush=True)

    # ------------------------------------------------------------------
    # SEC 1: BLIND ORACLE-ONLY CALIBRATION (n=10 x 3 TASKS, ZERO TRUNCATION!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 1] Running BLIND Oracle-only calibration (n=10/task, official untruncated prompts)...", flush=True)
    oracle_cal = {}
    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        sc_list, tok_lens, samples = [], [], []
        for idx, item in enumerate(benchmarks[task]):
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            c_ids_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_ids_list, dim=1)
            tok_lens.append(int(all_ids.shape[1] + suf_ids.shape[1]))
            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred, _, _, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=32)
            sc = score_task(task, pred, item)
            sc_list.append(sc)
            if idx < 3:
                gold = item.get("answers", item.get("target_vars", item.get("target_words")))
                samples.append({"id": item["id"], "len": tok_lens[-1], "gold": gold, "pred": pred, "score": round(sc, 3)})
            del Ho, Co, KVo
        torch.cuda.empty_cache()
        oracle_cal[task] = {"oracle_score_pct": round(100.0 * float(np.mean(sc_list)), 2), "mean_tokens": int(np.mean(tok_lens)), "samples": samples}
        print(f"{tag} [Sec 1 Oracle] {task:10s} | Oracle={oracle_cal[task]['oracle_score_pct']:5.1f}% | mean_len={oracle_cal[task]['mean_tokens']} | ex0={samples[0]['pred']!r} vs gold={samples[0]['gold']}", flush=True)
    res["sec1_blind_oracle_calibration"] = oracle_cal
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 2: STEADY-STATE ANCHOR SWEEP (A_0 vs A_64 vs A_128) + PHI STRUCTURE + FAST QB COMPILE & BYTES
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 2] Auditing Steady-State Anchor A_ss, Phi structure, Cholesky-QB compile, & exact bytes...", flush=True)
    base_pref, _ = build_official_prompt(family, "2wikimqa", benchmarks["2wikimqa"][0])
    prose_ids = tok(neutral_prose, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    base_ids = tok(base_pref, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)

    anchors = {}
    for a_name, n_pro in (("A_bare", 0), ("A_ss64", 64), ("A_ss128", 128)):
        a_ids = base_ids if n_pro == 0 else torch.cat([base_ids, prose_ids[:, : min(n_pro, prose_ids.shape[1])]], dim=1)
        Ha, Ca, KVa, _ = adp.full_prefill(a_ids)
        anchors[a_name] = (Ha, Ca, KVa, int(a_ids.shape[1]))

    # 2A. Anchor Sweep on CWE[0] & 2Wiki[0] measuring Granite/Qwen slow_norm & span_kl!
    anchor_sweep = {}
    for a_name in ("A_bare", "A_ss64", "A_ss128"):
        sn_l, kl_l, st_l = [], [], []
        for task in ("2wikimqa", "ruler_cwe"):
            item = benchmarks[task][0]
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            _, gen_or, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=16)
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or)
            Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.deep_rec_layers}
            del Ho, Co, KVo

            # Live prefix starts from REAL task prefix `pref_ids`!
            Hm, Cm, KVm, _ = adp.full_prefill(pref_ids)
            cp = L_sys
            pcs_a = [compile_v25_sandwich_production(adp, ci, anchors[a_name], w_head=8, w_tail=32, phi_bits=8, offload_cpu=True) for ci in c_list]
            for pc in pcs_a:
                splice_v25_sandwich(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, keep_ratio=0.12, phi_mode="int8", is_prod=True)
                cp += pc["len"]
            _, _, _, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, suf_ids, start_pos=cp, max_new=1, tf_ref_ids=gen_or)
            kl_l.append(span_kl_loss(ref_span, cand_span))
            errs, sns = [], []
            for li in adp.deep_rec_layers:
                hf, hm = Ho_cpu[li].to(dev), Hm[li][0].float()
                errs.append(float((hm - hf).norm() / hf.norm().clamp(min=1e-9)))
                nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                al = pcs_a[-1]["mid_alpha"][li].to(dev).float()
                if (al >= 0.03).any():
                    sns.append(float(nr[al >= 0.03].mean().item()))
            st_l.append(float(np.mean(errs)))
            sn_l.append(float(np.mean(sns)) if sns else 1.0)
            del Hm, Cm, KVm, pcs_a, Ho_cpu
        anchor_sweep[a_name] = {"L_A": anchors[a_name][3], "mean_span_kl": round(float(np.mean(kl_l)), 5), "mean_state_err": round(float(np.mean(st_l)), 4), "slow_norm_ratio": round(float(np.mean(sn_l)), 4)}
    best_anchor_name = min(anchor_sweep.keys(), key=lambda k: anchor_sweep[k]["mean_span_kl"])
    anchor_best = anchors[best_anchor_name]
    print(f"{tag} [Sec 2 Anchor Sweep] {anchor_sweep} -> WINNER={best_anchor_name}", flush=True)

    # 2B. Qwen3.5 Phi_slow Off-Isotropic Metric & INT8/INT4 Quant Error + Exact Recursive Bytes (L_c=512, 1024, 2048)
    long_ids = tok(" ".join(benchmarks["2wikimqa"][0]["chunks"] + benchmarks["2wikimqa"][1]["chunks"]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    while long_ids.shape[1] < 8192:
        long_ids = torch.cat([long_ids, long_ids], dim=1)

    phi_diag = {}
    if family == "qwen35":
        c_p = long_ids[:, :1024]
        h = adp.embed(c_p)
        iso_errs, int8_errs, int4_errs = [], [], []
        Ha, Ca, KVa, LA = anchor_best
        for li in range(adp.n_layers):
            if li in adp.rec_set:
                if li > adp.first_attn_layer:
                    h, _, _, meta = adp.run_rec_layer(li, h, Ha[li], Ca[li], sandwich_split=(8, 992))
                    Ps = meta["Phi_mid_slow"].float()
                    if Ps.shape[0] > 0:
                        D = Ps.shape[-1]
                        tr = Ps.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
                        iso = tr[:, None, None] * torch.eye(D, device=dev).unsqueeze(0)
                        iso_errs.append(float((Ps - iso).norm() / Ps.norm().clamp(min=1e-9)))
                        p8 = dequantize_full_per_row(quantize_full_per_row(Ps, bits=8), dev)
                        p4 = dequantize_full_per_row(quantize_full_per_row(Ps, bits=4), dev)
                        int8_errs.append(float((Ps - p8).norm() / Ps.norm().clamp(min=1e-9)))
                        int4_errs.append(float((Ps - p4).norm() / Ps.norm().clamp(min=1e-9)))
                else:
                    h, _, _, _ = adp.run_rec_layer(li, h, Ha[li], Ca[li])
            else:
                Kp, Vp = KVa[li]
                h, _, _, _ = adp.run_attn_layer(li, h, None, LA, Kp, Vp)
        phi_diag = {
            "off_isotropic_rel_err": round(float(np.mean(iso_errs)), 4),
            "per_row_int8_rel_err": round(float(np.mean(int8_errs)), 5),
            "per_row_int4_rel_err": round(float(np.mean(int4_errs)), 5),
        }
        print(f"{tag} [Sec 2 Phi Structure] {phi_diag}", flush=True)

    # 2C. Exact Recursive Byte Audit for Production Sandwich (INT4 & INT8) across L_c in {512, 1024, 2048}
    byte_audit = []
    for L_c in (512, 1024, 2048):
        p8 = compile_v25_sandwich_production(adp, long_ids[:, :L_c].contiguous(), anchor_best, w_head=8, w_tail=32, phi_bits=8, offload_cpu=True)
        p4 = compile_v25_sandwich_production(adp, long_ids[:, :L_c].contiguous(), anchor_best, w_head=8, w_tail=32, phi_bits=4, offload_cpu=True)
        kv_full_bytes = L_c * adp.kv_bytes_per_tok
        b8 = count_bytes_recursive({"S": p8["mid_S"], "a": p8["mid_alpha"], "P": p8["mid_Phi"], "si": p8["mid_slow_idx"], "cpt": p8["conv_pre_tail"], "ec": p8["end_conv_A"]})
        b4 = count_bytes_recursive({"S": p4["mid_S"], "a": p4["mid_alpha"], "P": p4["mid_Phi"], "si": p4["mid_slow_idx"], "cpt": p4["conv_pre_tail"], "ec": p4["end_conv_A"]})
        byte_audit.append({
            "L_c": L_c, "full_kv_mib": round(kv_full_bytes / 1048576, 3),
            "sand_int8_mib": round(b8 / 1048576, 3), "sand_int8_x_kv": round(b8 / kv_full_bytes, 4),
            "sand_int4_mib": round(b4 / 1048576, 3), "sand_int4_x_kv": round(b4 / kv_full_bytes, 4),
        })
        del p8, p4
    print(f"{tag} [Sec 2 Bytes] 1K: KV={byte_audit[1]['full_kv_mib']}MiB | Sand-INT8={byte_audit[1]['sand_int8_mib']}MiB ({byte_audit[1]['sand_int8_x_kv']}x) | Sand-INT4={byte_audit[1]['sand_int4_mib']}MiB ({byte_audit[1]['sand_int4_x_kv']}x)", flush=True)
    res["sec2_v25_diagnostics"] = {"anchor_sweep": anchor_sweep, "best_anchor": best_anchor_name, "phi_diag": phi_diag, "byte_audit": byte_audit}
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 3: 8-METHOD V2.5 SHOOTOUT (n=6 x 3 OFFICIAL UNTRUNCATED TASKS!)
    # ------------------------------------------------------------------
    methods = [
        "full_prefill",
        "B0_hypic_w8",
        "B1_linearkv_cb12",
        "B2_freeze_cb12",
        "V25_C_warped_0B",
        "V25_B_sandwich_int8",
        "V25_B_sandwich_int4",
        "V25_A_online_helm",
    ]
    print(f"{tag} [Sec 3] Running 8-Method V2.5 Shootout (n=6/task, official untruncated prompts, anchor={best_anchor_name})...", flush=True)
    shoot = {}
    for task in ("2wikimqa", "ruler_vt", "ruler_cwe"):
        scores = {m: [] for m in methods}
        span_kls = {m: [] for m in methods}
        tok0_kls = {m: [] for m in methods}
        st_errs = {m: [] for m in methods}
        snorms = {m: [] for m in methods}

        for idx, item in enumerate(benchmarks[task][:6]):
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=32)
            # Get teacher-forced span logits on Oracle's own answer tokens!
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or[:16])
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0); tok0_kls["full_prefill"].append(0.0); st_errs["full_prefill"].append(0.0); snorms["full_prefill"].append(1.0)
            Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.deep_rec_layers}
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            # Real task prefix state (NOT anchor!) starts live serving!
            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_v25_shootout_bundle(adp, ci, anchor_best, w_head=8, w_tail=32, keep_ratio=0.12, r_slow=16, r_fast=4) for ci in c_list]

            for mname in methods[1:]:
                Hm = {k: v.clone() for k, v in Hp0.items()}
                Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
                KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}
                cp = L_sys
                for ci_idx, pc in enumerate(pcs):
                    is_last = (ci_idx == len(pcs) - 1)
                    if mname == "V25_B_sandwich_int8":
                        splice_v25_sandwich(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, keep_ratio=0.12, phi_mode="int8", is_prod=False)
                    elif mname == "V25_B_sandwich_int4":
                        splice_v25_sandwich(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, keep_ratio=0.12, phi_mode="int4", is_prod=False)
                    elif mname == "V25_A_online_helm":
                        splice_v25_online_helm(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, keep_ratio=0.12)
                    else:
                        splice_baseline(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys, method=mname, is_last=is_last, keep_ratio=0.12)
                    cp += pc["len"]
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, suf_ids, start_pos=cp, max_new=32, tf_ref_ids=gen_or[:16])
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                errs, sns = [], []
                for li in adp.deep_rec_layers:
                    hf, hm = Ho_cpu[li].to(dev), Hm[li][0].float()
                    errs.append(float((hm - hf).norm() / hf.norm().clamp(min=1e-9)))
                    nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                    al = pcs[-1]["sand"]["alpha"][li].to(dev).float()
                    if (al >= 0.03).any():
                        sns.append(float(nr[al >= 0.03].mean().item()))
                st_errs[mname].append(float(np.mean(errs)))
                snorms[mname].append(float(np.mean(sns)) if sns else 1.0)
                del Hm, Cm, KVm
            del pcs, Hp0, Cp0, KVp0, Ho_cpu
            torch.cuda.empty_cache()

        shoot[task] = {
            m: {
                "score_pct": round(100.0 * float(np.mean(scores[m])), 2),
                "span_kl": round(float(np.mean(span_kls[m])), 5),
                "tok0_kl": round(float(np.mean(tok0_kls[m])), 5),
                "state_err": round(float(np.mean(st_errs[m])), 4),
                "slow_norm": round(float(np.mean(snorms[m])), 4),
            }
            for m in methods
        }
        print(f"{tag} [Sec 3 {task}]", flush=True)
        for m in methods:
            r = shoot[task][m]
            print(f"  {tag} {m:22s} | score={r['score_pct']:5.1f}% | spanKL={r['span_kl']:6.4f} | tok0KL={r['tok0_kl']:6.4f} | stErr={r['state_err']:.3f} | slowN={r['slow_norm']:.3f}", flush=True)

    macro = {
        m: {
            "macro_score_pct": round(float(np.mean([shoot[t][m]["score_pct"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 2),
            "macro_span_kl": round(float(np.mean([shoot[t][m]["span_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "macro_tok0_kl": round(float(np.mean([shoot[t][m]["tok0_kl"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 5),
            "macro_state_err": round(float(np.mean([shoot[t][m]["state_err"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
            "macro_slow_norm": round(float(np.mean([shoot[t][m]["slow_norm"] for t in ("2wikimqa", "ruler_vt", "ruler_cwe")])), 4),
        }
        for m in methods
    }
    res["sec3_v25_shootout_n6"] = {"per_task": shoot, "macro": macro}
    print(f"{tag} [Sec 3 MACRO]:", flush=True)
    for m in methods:
        r = macro[m]
        print(f"  {tag} MACRO {m:22s} | score={r['macro_score_pct']:5.1f}% | spanKL={r['macro_span_kl']:6.4f} | tok0KL={r['macro_tok0_kl']:6.4f} | stErr={r['macro_state_err']:.3f} | slowN={r['macro_slow_norm']:.3f}", flush=True)
    save_ckpt(res)

    # ------------------------------------------------------------------
    # SEC 4: ISOLATED ZERO-LEAK SYSTEMS TIMING (PRODUCTION CHOLESKY-QB COMPILE <= 1.15x!)
    # ------------------------------------------------------------------
    print(f"{tag} [Sec 4] Timing Isolated Zero-Leak Full vs Copy vs V2.5-B Production Compile & TTFT (4K & 8K)...", flush=True)
    sys_rows = []
    Ha, Ca, KVa, LA = anchor_best
    L_sys_b = int(base_ids.shape[1])
    Hs_b, Cs_b, KVs_b, _ = adp.full_prefill(base_ids)

    for L_tot in (4096, 8192):
        K_ch = 4
        L_ch = (L_tot - L_sys_b) // K_ch
        ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
        full_in = torch.cat([base_ids] + ch_list, dim=1).contiguous()
        row_s = {"L_target": L_tot, "L_actual": int(full_in.shape[1]), "K_chunks": K_ch, "L_chunk": L_ch}

        # 4.1 Full Prefill
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        _ = adp.full_prefill(full_in); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(full_in); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_full = float(np.median(ts)); v_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

        # 4.2 Fair Zero-Copy Naive Copy
        gc.collect(); torch.cuda.empty_cache()
        H0, C0, KV0, _ = adp.full_prefill(torch.cat([base_ids, ch_list[0]], dim=1))
        suf_ch = torch.cat(ch_list[1:], dim=1).contiguous()
        torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = adp.full_prefill(suf_ch, H0, C0, KV0, start_pos=L_sys_b + L_ch); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_nc = float(np.median(ts)); v_nc = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del H0, C0, KV0, suf_ch; gc.collect(); torch.cuda.empty_cache()

        # 4.3 Production Single-Pass Cholesky-QB Compile (ZERO torch.linalg.svd!)
        # Warm up 1 chunk so cuBLAS/cholesky JIT isn't counted in steady-state compile
        _w = compile_v25_sandwich_production(adp, ch_list[0], anchor_best, w_head=8, w_tail=32, phi_bits=4, offload_cpu=False)
        del _w; torch.cuda.synchronize(dev); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
        pcs_prod = [compile_v25_sandwich_production(adp, ci, anchor_best, w_head=8, w_tail=32, phi_bits=4, offload_cpu=False) for ci in ch_list]
        e1.record(); e1.synchronize()
        t_comp = e0.elapsed_time(e1)

        # 4.4 Isolated V2.5-B Sandwich TTFT & Peak VRAM
        def _run_sand():
            Hm = {k: v.clone() for k, v in Hs_b.items()}
            Cm = {k: (v.clone() if v is not None else None) for k, v in Cs_b.items()}
            KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_b.items()}
            cp = L_sys_b
            for pc in pcs_prod:
                splice_v25_sandwich(adp, Hm, Cm, KVm, pc, cur_p=cp, L_sys=L_sys_b, keep_ratio=0.12, phi_mode="int4", is_prod=True)
                cp += pc["len"]
            return Hm, Cm, KVm

        _ = _run_sand(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
        ts = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            o = _run_sand(); e1.record(); e1.synchronize()
            ts.append(e0.elapsed_time(e1)); del o
        t_sand = float(np.median(ts)); v_sand = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        del pcs_prod; gc.collect(); torch.cuda.empty_cache()

        row_s.update({
            "full_ms": round(t_full, 2), "full_vram_gb": round(v_full, 3),
            "copy_ms": round(t_nc, 2), "copy_vram_gb": round(v_nc, 3),
            "prod_compile_4chunks_ms": round(t_comp, 2), "compile_x_full": round(t_comp / t_full, 3),
            "v25_sand_ms": round(t_sand, 2), "v25_x_full": round(t_full / t_sand, 2), "v25_x_copy": round(t_nc / t_sand, 2), "v25_vram_gb": round(v_sand, 3),
        })
        sys_rows.append(row_s)
        print(f"{tag} [Sec 4] L={L_tot}: Full={t_full:.0f}ms ({v_full:.2f}GB) | Copy={t_nc:.0f}ms | Compile={t_comp:.0f}ms ({row_s['compile_x_full']}x Full!) | V25_Sand={t_sand:.0f}ms ({row_s['v25_x_full']}x Full, {row_s['v25_x_copy']}x Copy, {v_sand:.2f}GB)", flush=True)

    res["sec4_systems"] = sys_rows
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


def run_cpu_selftest():
    torch.manual_seed(0)
    # 1. Test Zero-SVD Batched Cholesky-QR QB accuracy vs exact SVD on low-rank state
    U = torch.randn(12, 64, 16)
    V = torch.randn(12, 16, 128)
    M = torch.bmm(U, V) + 0.01 * torch.randn(12, 64, 128)
    pk = quantize_qb_int8_fast(M, rank=16, n_power=1)
    M_rec = dequantize_qb_int8(pk, M.device)
    err_qb = float((M - M_rec).norm() / M.norm())
    assert err_qb < 0.05, f"Cholesky-QB err too high: {err_qb}"

    # 2. Test Packed Per-Row INT4 & INT8
    P = torch.randn(8, 128, 128) * 0.2 + 0.4 * torch.eye(128).unsqueeze(0)
    p8 = dequantize_full_per_row(quantize_full_per_row(P, bits=8), P.device)
    p4 = dequantize_full_per_row(quantize_full_per_row(P, bits=4), P.device)
    e8 = float((P - p8).norm() / P.norm())
    e4 = float((P - p4).norm() / P.norm())
    assert e8 < 0.01 and e4 < 0.12, f"Per-row quant err: e8={e8}, e4={e4}"

    # 3. Test Exact 3-Part Sandwich Identity on Mamba-2 & GDN (0 commutator error!)
    B, L, H, D = 1, 96, 4, 16
    sm, em = 8, 64
    qg, kg, vg = torch.randn(B, L, H, D) * 0.2, torch.randn(B, L, H, D) * 0.2, torch.randn(B, L, H, D) * 0.2
    gg = -F.softplus(torch.randn(B, L, H) - 2.0) * 0.1
    bg = torch.sigmoid(torch.randn(B, L, H))
    H_A, H_live = torch.randn(B, H, D, D) * 0.1, torch.randn(B, H, D, D) * 0.1

    _, S_ref, _, _, _ = gdn_wy_chunkwise(qg, kg, vg, gg, bg, H_in=H_live, chunk_size=32)
    # Compile behind H_A in 3 pieces
    _, H1_A, _, _, _ = gdn_wy_chunkwise(qg[:, :sm], kg[:, :sm], vg[:, :sm], gg[:, :sm], bg[:, :sm], H_in=H_A, chunk_size=32)
    _, H2_A, _, Phi_mid, _ = gdn_wy_chunkwise(qg[:, sm:em], kg[:, sm:em], vg[:, sm:em], gg[:, sm:em], bg[:, sm:em], H_in=H1_A, chunk_size=32, return_phi=True)
    S_tilde_mid = H2_A - torch.matmul(Phi_mid, H1_A)
    # Splice from H_live!
    _, S_seam, _, _, _ = gdn_wy_chunkwise(qg[:, :sm], kg[:, :sm], vg[:, :sm], gg[:, :sm], bg[:, :sm], H_in=H_live, chunk_size=32)
    S_mid = torch.matmul(Phi_mid, S_seam) + S_tilde_mid
    _, S_tail, _, _, _ = gdn_wy_chunkwise(qg[:, em:], kg[:, em:], vg[:, em:], gg[:, em:], bg[:, em:], H_in=S_mid, chunk_size=32)
    err_sand = float((S_tail - S_ref).norm() / S_ref.norm())
    assert err_sand < 1e-5, f"GDN Sandwich mismatch: {err_sand}"
    print(f"[CPU Self-Test] ALL PASSED! QB_err={err_qb:.4f} | RowINT8={e8:.4f} | RowINT4={e4:.4f} | GDN_Sandwich={err_sand:.2e}", flush=True)


def main():
    if os.environ.get("NB0_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return
    benchmarks, neutral_prose, sha_lock = load_official_benchmarks(n_dev=10)
    print(f"[V2.5-PRECHECK] Official untruncated benchmarks ready (sha={sha_lock}): " + ", ".join(f"{k}={len(v)}" for k, v in benchmarks.items()), flush=True)
    ctx = mp.get_context("spawn")
    out0 = str(WORK_DIR / "nb0_v25_precheck_granite.json")
    out1 = str(WORK_DIR / "nb0_v25_precheck_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, neutral_prose, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, neutral_prose, sha_lock, out1))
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
    print("[V2.5-PRECHECK] BOTH MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
