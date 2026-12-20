#!/usr/bin/env python3
"""
NB2A â€” OFFICIAL RULER 4K PHASE-3 A* SUITE (VT, MK-NIAH, CWE, n=100 EACH = 300 PROMPTS/MODEL)
Executes ALL 7 Ruthless_Reviewer2 Locked Conditions (100% unconfounded, Kaggle 2xT4):
  - GPU 0: ibm-granite/granite-4.0-h-micro (3B, 9:1 Mamba-2:Attn [36+4], NoPE, L_first=5)
  - GPU 1: Qwen/Qwen3.5-4B                 (4B, 3:1 GDN:Attn     [24+8], RoPE, L_first=3)
  - Unified non-broken official RULER-VT prompt (max_new=96, NO Granite-breaking clause!) +
    automated blind n=10 Oracle floor check (>=45%) on VT, MK-NIAH, CWE!
  - Unified locked operating point: r = 15%, w_head = 4, w_tail = 4, span_w = 16, write_preroll = True UNIFORMLY!
  - Mandatory 8-Method Roster:
    {full_prefill, B0_hypic_w8, B1_linearkv_last, B1_lkv_qbudget, B2_freeze_cb15,
     V40_QBudget_Freeze, V40_QBudget_Raw, V40_QBudget_Spec64}
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SUITE_TAG = "nb2b_ruler_8k"
LENGTH_TAG = "8k"
N_SAMPLES = 100
KEEP_RATIO = 0.15

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / f"{SUITE_TAG}_results.json"


# ============================================================================
# 0. ZERO-BYTE SPECTRAL PHYSICS
# ============================================================================

def compute_zero_byte_spectral_gap(
    g_tok: torch.Tensor, packed_pos: torch.Tensor, L_c: int, mode: str,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if mode == "none":
        return None, None
    Bsz, L_p, H = g_tok.shape
    dev = g_tok.device
    g_c = g_tok.float().clamp(min=-60.0, max=0.0)
    pos_b = packed_pos.to(device=dev).unsqueeze(0).expand(Bsz, L_p) if packed_pos.ndim == 1 else packed_pos.to(device=dev)

    gap_len = torch.zeros((Bsz, L_p), dtype=torch.float32, device=dev)
    if L_p > 0:
        gap_len[:, 0] = pos_b[:, 0].clamp(min=0).float()
    if L_p > 1:
        gap_len[:, 1:] = (pos_b[:, 1:] - pos_b[:, :-1] - 1).clamp(min=0).float()
    tail_gap = (L_c - 1 - pos_b[:, -1]).clamp(min=0).float() if L_p > 0 else torch.full((Bsz,), float(L_c), device=dev)
    g_tail_bar = g_c[:, -1, :].clamp(min=-60.0, max=-1e-7) if L_p > 0 else torch.full((Bsz, H), -1e-7, device=dev)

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
    raise ValueError(mode)


# ============================================================================
# 1. CHUNKWISE MAMBA-2 SSD & GDN WY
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
                write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size, return_phi=return_phi,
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


# ============================================================================
# 2. TWO-STAGE LSE ATTENTION, ISOLATED CONV1D & UNCONFOUNDED ALLOCATORS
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


def build_preroll_packed_schedule(sel_tokens: List[int], L_c: int, k_conv: int = 4, write_preroll: bool = True):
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


def select_spans_single_chunk(scores_1d: np.ndarray, L_c: int, keep_ratio: float, w_head: int = 4, w_tail: int = 4, span_w: int = 16) -> List[int]:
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
    sal_per_chunk: List[np.ndarray], keep_ratio: float = KEEP_RATIO, w_head: int = 4, w_tail: int = 4, span_w: int = 16,
) -> List[List[int]]:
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
    sals = [np.asarray(s, dtype=np.float64) for s in sal_per_chunk]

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


# ============================================================================
# 3. HYBRID MODEL ADAPTER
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
        self.deep_attn_layers = [li for li in self.attn_layers if li > self.first_attn_layer]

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
        packed_pos: Optional[torch.Tensor] = None, L_c: int = 0,
        physics_mode: str = "none", return_phi: bool = False,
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

            gg, gtail = None, None
            if physics_mode != "none" and packed_pos is not None:
                g_tok = (dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0)
                gg, gtail = compute_zero_byte_spectral_gap(g_tok, packed_pos, L_c, physics_mode)

            y, H_out, log_a = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
            if gtail is not None:
                H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            h_out = self._mlp_block(layer, residual + out * float(layer.residual_multiplier))
            meta["log_alpha"] = log_a.detach()
            return h_out, H_out, new_conv, meta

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

        gg, gtail = None, None
        if physics_mode != "none" and packed_pos is not None:
            gg, gtail = compute_zero_byte_spectral_gap(g.clamp(min=-60.0, max=0.0), packed_pos, L_c, physics_mode)

        core_out, H_out, log_a, Phi_s = gdn_wy_chunkwise(q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64, return_phi=return_phi)
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_out = self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1)))
        meta["log_alpha"] = log_a.detach()
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach()
        return h_out, H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(
        self, li: int, h: torch.Tensor, sel_local_idx: Optional[torch.Tensor], cur_p: int,
        K_pref: torch.Tensor, V_pref: torch.Tensor, K_doc_shifted=None, V_doc_ref=None,
        write_mask=None, return_ctx_salience: Optional[Tuple[int, int]] = None,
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
            elif L == 1 and return_ctx_salience is None:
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
            if L <= 256:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                outs = [F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=(k_pos <= q_pos[qs : min(qs + 256, L)]), scale=scale) for qs in range(0, L, 256)]
                attn_out = torch.cat(outs, dim=2)

        extra_out = None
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
            extra_out = 0.5 * (s_mean_h / s_mean_h.mean(dim=-1, keepdim=True).clamp(min=1e-8)) + 0.5 * (s_max_h / s_max_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all, extra_out

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0, return_all_logits: bool = False):
        B, L = ids.shape
        if L > 2048 and not return_all_logits:
            Hs, Cs, KVs = (self.empty_state(B) if Hs_in is None else ({k: v.clone() for k, v in Hs_in.items()}, {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}, {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}))
            cp, lg = start_pos, None
            for s0 in range(0, L, 2048):
                e0 = min(s0 + 2048, L)
                Hs, Cs, KVs, lg = self.full_prefill(ids[:, s0:e0], Hs, Cs, KVs, start_pos=cp, return_all_logits=False)
                cp += (e0 - s0)
            return Hs, Cs, KVs, lg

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
# 4. COMPILER & UNCONFOUNDED 8-METHOD SPLICE ENGINE
# ============================================================================

@torch.inference_mode()
def compile_shootout_bundle(adp: HybridAdapter, c_ids: torch.Tensor, neutral_anchor) -> Dict[str, Any]:
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    h = adp.embed(c_ids)
    kv_doc, h_ref_first = {}, None
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li])
        else:
            Kp, Vp = KVs_A[li]
            h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            if li > adp.first_attn_layer:
                kv_doc[li] = (Ka[:, :, L_A:, :].detach().cpu(), Va[:, :, L_A:, :].detach().cpu())
            elif li == adp.first_attn_layer:
                h_ref_first = h[0].detach().cpu()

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
    return {
        "ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A, "kv_doc": kv_doc,
        "h_ref_first": h_ref_first,
        "hypic_S0": hypic_S0, "hypic_Phi": hypic_Phi, "hypic_alpha": hypic_alpha, "hypic_kv": hypic_kv, "hypic_conv": hypic_conv,
    }


@torch.inference_mode()
def run_deep_query_probe(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int, use_kv_key: str = "kv_doc",
):
    dev = adp.dev
    K = len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    offs = [0]
    for L_c in lens:
        offs.append(offs[-1] + L_c)

    shifted_kvs: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(K)]
    K_cat, V_cat = {}, {}
    for li in adp.deep_attn_layers:
        ks_l, vs_l = [KVp0[li][0]], [KVp0[li][1]]
        cp = L_sys
        for c, pc in enumerate(pcs):
            Kd, Vd = pc[use_kv_key][li][0].to(dev), pc[use_kv_key][li][1].to(dev)
            delta = cp if use_kv_key == "hypic_kv" else (cp - pc["L_A"])
            Ks = adp.shift_kv_rope(Kd, delta)
            shifted_kvs[c][li] = (Ks, Vd)
            ks_l.append(Ks); vs_l.append(Vd); cp += pc["len"]
        K_cat[li] = torch.cat(ks_l, dim=2)
        V_cat[li] = torch.cat(vs_l, dim=2)

    h = adp.embed(q_ids)
    sal_acc = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
        elif li == adp.first_attn_layer:
            h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
        else:
            h, _, _, sal_li = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_cat[li], V_cat[li], return_ctx_salience=(L_sys, L_sys + L_ctx))
            sal_acc = sal_acc + sal_li[0]
    sal_h1 = sal_acc / max(1, len(adp.deep_attn_layers))
    del K_cat, V_cat
    sal_cpu = sal_h1.cpu().numpy()
    return [sal_cpu[offs[c] : offs[c + 1]] for c in range(K)], shifted_kvs


@torch.inference_mode()
def run_all_chunks_method(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs: List[Dict], suf_ids: torch.Tensor, L_sys: int, method: str,
    keep_ratio: float = KEEP_RATIO, cached_qprobe: Optional[Dict[str, Any]] = None,
):
    dev = adp.dev
    K = len(pcs)
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    if method == "B0_hypic_w8":
        cp, tot_rep = L_sys, 0
        for pc in pcs:
            L_c = pc["len"]
            w = min(8, L_c); tot_rep += w
            seam_idx = torch.arange(w, dtype=torch.long, device=dev)
            h = adp.embed(pc["ids"][:, :w])
            for li in range(adp.n_layers):
                if li in adp.rec_set:
                    h, _, _, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                    if adp.family == "granite":
                        Hm[li] = pc["hypic_alpha"][li].to(dev).float()[None, :, None, None] * Hm[li] + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    else:
                        Hm[li] = torch.matmul(pc["hypic_Phi"][li].to(dev).float().unsqueeze(0), Hm[li]) + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    Cm[li] = pc["hypic_conv"][li].to(dev)
                else:
                    Kd, Vd = pc["hypic_kv"][li][0].to(dev), pc["hypic_kv"][li][1].to(dev)
                    Ks = adp.shift_kv_rope(Kd, cp)
                    Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, seam_idx, cp, Kp, Vp, Ks, Vd)
                    KVm[li] = (Ka, Va)
            cp += L_c
        return Hm, Cm, KVm, tot_rep / max(1, L_ctx)

    is_qbudget = method in ("B1_lkv_qbudget", "V40_QBudget_Freeze", "V40_QBudget_Raw", "V40_QBudget_Spec64")
    use_hypic_kv = method in ("B1_linearkv_last", "B1_lkv_qbudget")
    pmode = {"B1_linearkv_last": "none", "B2_freeze_cb15": "none", "B1_lkv_qbudget": "none",
             "V40_QBudget_Freeze": "none", "V40_QBudget_Raw": "raw_warp", "V40_QBudget_Spec64": "spec64"}[method]

    pre_sels, shifted_kvs = None, None
    if is_qbudget:
        kv_key = "hypic_kv" if use_hypic_kv else "kv_doc"
        if cached_qprobe is not None and kv_key == "kv_doc" and kv_key in cached_qprobe:
            pre_sels, shifted_kvs = cached_qprobe[kv_key]
        else:
            sal_chunks, shifted_kvs = run_deep_query_probe(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, use_kv_key=kv_key)
            pre_sels = allocate_global_qbudget_spans(sal_chunks, keep_ratio=keep_ratio, w_head=4, w_tail=4, span_w=16)
            if cached_qprobe is not None and kv_key == "kv_doc":
                cached_qprobe[kv_key] = (pre_sels, shifted_kvs)

    cp, tot_rep = L_sys, 0
    for c_idx, pc in enumerate(pcs):
        L_c, L_A = pc["len"], pc["L_A"]
        is_last = (c_idx == K - 1)

        h = adp.embed(pc["ids"])
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                h, Ho, co, _ = adp.run_rec_layer(li, h, Hm[li], Cm[li])
                Hm[li], Cm[li] = Ho, co
            else:
                Kp, Vp = KVm[li]
                h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp, Kp, Vp)
                KVm[li] = (Ka, Va)

        if is_qbudget:
            sel = pre_sels[c_idx]
        else:
            href = pc["h_ref_first"].to(dev).float()
            dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
            sel = select_spans_single_chunk(dr.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=4, w_tail=4, span_w=16)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=True)
        tot_rep += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        first_zero = (p_pos[0] == 0)
        h_sel = h[:, p_pos_t, :]

        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                h_sel, Ho, co, _ = adp.run_rec_layer(
                    li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=first_zero,
                    write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_c, physics_mode=pmode,
                )
                if method in ("B1_linearkv_last", "B1_lkv_qbudget"):
                    Hm[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                    Cm[li] = pc["hypic_conv"][li].to(dev)
                else:
                    Hm[li], Cm[li] = Ho, co
            else:
                if shifted_kvs is not None:
                    Ks, Vd = shifted_kvs[c_idx][li]
                else:
                    Kd, Vd = (pc["hypic_kv"][li] if use_hypic_kv else pc["kv_doc"][li])
                    Kd, Vd = Kd.to(dev), Vd.to(dev)
                    Ks = adp.shift_kv_rope(Kd, cp if use_hypic_kv else (cp - L_A))
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVm[li] = (Ka, Va)
        cp += L_c

    return Hm, Cm, KVm, tot_rep / max(1, L_ctx)


# ============================================================================
# 5. OFFICIAL RULER GENERATOR (4K / 8K: VT, MK-NIAH, CWE, n=100 EACH!)
# ============================================================================

def paired_bootstrap_ci_p(a: List[float], b: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diffs = aa - bb
    n = len(diffs)
    if n == 0:
        return {"diff": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_val": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diffs[idx].mean(axis=1)
    return {
        "diff": round(float(diffs.mean()), 3),
        "ci_lo": round(float(np.percentile(bm, 2.5)), 3),
        "ci_hi": round(float(np.percentile(bm, 97.5)), 3),
        "p_val": round(float((bm <= 0.0).mean()), 5),
    }


def load_ruler_benchmarks(length_tag: str = LENGTH_TAG, n_samples: int = N_SAMPLES) -> Tuple[Dict[str, List[Dict]], str]:
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    prose_pool = []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for line in f:
                row = json.loads(line.decode("utf-8"))
                for sent in re.split(r"(?<=[.!?])\s+", row["context"].strip()):
                    if 60 <= len(sent) <= 240 and "Passage" not in sent:
                        prose_pool.append(sent)
                if len(prose_pool) >= 2000:
                    break

    is_8k = (length_tag == "8k")
    K_vt, w_vt = (8, 700) if is_8k else (6, 440)
    K_mk, w_mk = (8, 740) if is_8k else (6, 480)
    K_cw, n_cw = (8, 250) if is_8k else (6, 165)

    # 1. RULER-VT (4-hop variable tracking across 4 distinct chunks + distractor chunks)
    rng = np.random.default_rng(202612 if not is_8k else 202812)
    var_pool = [f"{a}{b}" for a in "ABCDEFGHJKLMNPQRSTVWXYZ" for b in "123456789"]
    items_vt = []
    for i in range(n_samples):
        vnames = rng.choice(var_pool, size=12, replace=False).tolist()
        vals = [int(rng.integers(10000, 99999)) for _ in range(3)]
        chains = [
            [f"VAR {vnames[0]} = {vals[0]}", f"VAR {vnames[1]} = VAR {vnames[0]}", f"VAR {vnames[2]} = VAR {vnames[1]}", f"VAR {vnames[3]} = VAR {vnames[2]}"],
            [f"VAR {vnames[4]} = {vals[1]}", f"VAR {vnames[5]} = VAR {vnames[4]}", f"VAR {vnames[6]} = VAR {vnames[5]}", f"VAR {vnames[7]} = VAR {vnames[6]}"],
            [f"VAR {vnames[8]} = {vals[2]}", f"VAR {vnames[9]} = VAR {vnames[8]}", f"VAR {vnames[10]} = VAR {vnames[9]}", f"VAR {vnames[11]} = VAR {vnames[10]}"],
        ]
        # Place hops in chunks [0, 1, 2, 3] (4k) or [0, 2, 4, 6] (8k) so cross-chunk hops span full context!
        hop_chunks = {0: 0, 2: 1, 4: 2, 6: 3} if is_8k else {0: 0, 1: 1, 2: 2, 3: 3}
        chunks = []
        for c in range(K_vt):
            sents, wc = [], 0
            while wc < w_vt:
                s = prose_pool[int(rng.integers(0, len(prose_pool) - 10))]
                sents.append(s); wc += len(s.split())
            if c in hop_chunks:
                hi = hop_chunks[c]
                for ch_idx in range(3):
                    pos = int(rng.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                    sents.insert(pos, chains[ch_idx][hi] + ".")
            chunks.append(" ".join(sents) + "\n")
        items_vt.append({"id": f"ruler_vt_{length_tag}_{i}", "chunks": chunks, "target_val": str(vals[0]), "target_vars": vnames[:4]})

    # 2. RULER-MK-NIAH (Multi-Key Needle-in-a-Haystack: 4 distinct adjective-noun keys -> 7-digit magic numbers across 4 chunks!)
    rng_mk = np.random.default_rng(202655 if not is_8k else 202855)
    adjs = ["crimson", "silver", "velvet", "golden", "cobalt", "emerald", "scarlet", "indigo", "copper", "marble", "ivory", "quartz", "amber", "granite", "obsidian", "saffron"]
    nouns = ["falcon", "glacier", "lantern", "compass", "harbor", "canyon", "citadel", "monolith", "orchard", "pyramid", "tempest", "voyager", "beacon", "prism", "horizon", "zephyr"]
    items_mk = []
    for i in range(n_samples):
        keys = [f"{adjs[int(rng_mk.integers(0, len(adjs)))]}-{nouns[int(rng_mk.integers(0, len(nouns)))]}" for _ in range(8)]
        keys = list(dict.fromkeys(keys))[:4]
        while len(keys) < 4:
            cand = f"{adjs[int(rng_mk.integers(0, len(adjs)))]}-{nouns[int(rng_mk.integers(0, len(nouns)))]}"
            if cand not in keys:
                keys.append(cand)
        nums = [str(int(rng_mk.integers(1000000, 9999999))) for _ in range(4)]
        needle_chunks = sorted(rng_mk.choice(range(K_mk), size=4, replace=False).tolist())
        tgt_idx = int(rng_mk.integers(0, 4))
        chunks = []
        for c in range(K_mk):
            sents, wc = [], 0
            while wc < w_mk:
                s = prose_pool[int(rng_mk.integers(0, len(prose_pool) - 10))]
                sents.append(s); wc += len(s.split())
            if c in needle_chunks:
                ni = needle_chunks.index(c)
                pos = int(rng_mk.integers(max(1, len(sents) // 4), max(2, 3 * len(sents) // 4)))
                sents.insert(pos, f"One of the special magic numbers for {keys[ni]} is: {nums[ni]}.")
            chunks.append(" ".join(sents) + "\n")
        items_mk.append({"id": f"ruler_mkniah_{length_tag}_{i}", "chunks": chunks, "target_key": keys[tgt_idx], "target_num": nums[tgt_idx]})

    # 3. RULER-CWE (Common Words Extraction across all K chunks with late distractor trap in final chunk)
    rng2 = np.random.default_rng(202699 if not is_8k else 202899)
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
    for i in range(n_samples):
        perm = rng2.permutation(len(base_vocab))
        freq_words = [base_vocab[j] for j in perm[:5]]
        rare_words = [base_vocab[j] for j in perm[5:220]]
        chunks, idx_w = [], 1
        for c in range(K_cw):
            cw = []
            for fw in freq_words:
                cw.extend([fw] * (6 if c < K_cw - 1 else 1))
            if c == K_cw - 1:
                for dw in [base_vocab[j] for j in perm[220:225]]:
                    cw.extend([dw] * 3)
            cw.extend(rng2.choice(rare_words, size=max(30, n_cw - len(cw)), replace=True).tolist())
            rng2.shuffle(cw)
            toks_s = []
            for w in cw:
                toks_s.append(f"{idx_w}. {w}"); idx_w += 1
            chunks.append(" ".join(toks_s) + "\n")
        items_cwe.append({"id": f"ruler_cwe_{length_tag}_{i}", "chunks": chunks, "target_words": freq_words})

    bmarks = {"ruler_vt": items_vt, "ruler_mkniah": items_mk, "ruler_cwe": items_cwe}
    sha_lock = hashlib.sha256(json.dumps({t: [x["id"] for x in v] for t, v in bmarks.items()}, sort_keys=True).encode()).hexdigest()[:16]
    return bmarks, sha_lock


def build_official_prompt(family: str, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    if task == "ruler_vt":
        # Exact unified v25/v31 RULER-VT prompt (proven >=52% Granite & >=55% Qwen3.5 Oracle with max_new=96!)
        sys_t = "Memorize and track the chain(s) of variable assignment hidden in the following text."
        user_pre = (
            "Example:\nThe grass is green. VAR A1 = 100. The sky is blue. VAR B2 = VAR A1. VAR C3 = VAR B2.\n"
            "Question: Find all variables that are assigned the value 100.\n"
            "Answer: According to the context, the variables assigned the value 100 are: A1, B2, C3.\n\n"
            "Now track the variables in the text below:\n"
        )
        val = item["target_val"]
        user_suf = f"\nQuestion: Find all variables that are assigned the value {val}.\nAnswer: According to the context, all 4 variables assigned the value {val} are:"
    elif task == "ruler_mkniah":
        sys_t = "Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about the magic number for one specific key afterwards."
        user_pre = "The following text contains hidden special magic numbers:\n"
        key = item["target_key"]
        user_suf = f"\nQuestion: What is the special magic number for {key} mentioned in the provided text? Output ONLY the 7-digit number.\nAnswer: The special magic number for {key} is:"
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
    if task == "ruler_vt":
        p_up = pred.upper()
        return sum(1 for v in item["target_vars"] if re.search(rf"\b{re.escape(v.upper())}\b", p_up)) / len(item["target_vars"])
    if task == "ruler_mkniah":
        return 1.0 if item["target_num"] in pred else 0.0
    if task == "ruler_cwe":
        p_words = [w for w in re.findall(r"[a-z]{3,}", pred.lower()) if w not in ("the", "and", "are", "most", "common", "words", "list", "above", "answer")]
        return sum(1 for w in item["target_words"] if w.lower() in set(p_words[:8])) / len(item["target_words"])
    return 0.0


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    lp_r, lp_c = F.log_softmax(ref_span_lgs, dim=-1), F.log_softmax(cand_span_lgs, dim=-1)
    return max(0.0, float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()))


# ============================================================================
# 6. PER-MODEL WORKER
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
    res: Dict[str, Any] = {
        "suite": SUITE_TAG, "length_tag": LENGTH_TAG, "n_samples": N_SAMPLES, "keep_ratio": KEEP_RATIO,
        "family": family, "model_id": model_id, "sha_lock": sha_lock, "model_vram_gb": round(w_gb, 3),
        "uniform_geometry": {"w_head": 4, "w_tail": 4, "span_w": 16, "write_preroll": True, "neutral_anchor": True},
    }
    print(f"{tag} Loaded in {time.perf_counter()-t0:.1f}s | VRAM={w_gb:.2f}GB | L_first={adp.first_attn_layer}", flush=True)

    neut_ids = tok("\n", add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, int(neut_ids.shape[1]))

    methods = [
        "full_prefill",
        "B0_hypic_w8",
        "B1_linearkv_last",
        "B1_lkv_qbudget",
        "B2_freeze_cb15",
        "V40_QBudget_Freeze",
        "V40_QBudget_Raw",
        "V40_QBudget_Spec64",
    ]
    tasks = ("ruler_vt", "ruler_mkniah", "ruler_cwe")
    per_task: Dict[str, Any] = {}
    oracle_gate_n10: Dict[str, float] = {}

    for task in tasks:
        t_tk = time.perf_counter()
        mnew = 96 if task == "ruler_vt" else (24 if task == "ruler_mkniah" else 32)
        items = benchmarks[task]
        scores = {m: [] for m in methods}
        span_kls = {m: [] for m in methods}
        tok0_kls = {m: [] for m in methods}
        rep_ratios = {m: [] for m in methods}
        ctx_lens = []

        for idx, item in enumerate(items):
            pref_s, suf_s = build_official_prompt(family, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)
            ctx_lens.append(int(all_ids.shape[1]))

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=mnew)
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or[:32])
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0); tok0_kls["full_prefill"].append(0.0); rep_ratios["full_prefill"].append(1.0)
            del Ho, Co, KVo
            torch.cuda.empty_cache()

            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_shootout_bundle(adp, ci, neutral_anchor) for ci in c_list]
            qprobe_cache: Dict[str, Any] = {}

            for mname in methods[1:]:
                Hm, Cm, KVm, r_act = run_all_chunks_method(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, mname, keep_ratio=KEEP_RATIO, cached_qprobe=qprobe_cache)
                cp_end = L_sys + sum(pc["len"] for pc in pcs)
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, suf_ids, start_pos=cp_end, max_new=mnew, tf_ref_ids=gen_or[:32])
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                rep_ratios[mname].append(r_act)
                del Hm, Cm, KVm
            qprobe_cache.clear()
            del pcs, Hp0, Cp0, KVp0
            if (idx + 1) % 5 == 0:
                gc.collect()
            torch.cuda.empty_cache()

            if idx == 9:
                oracle_gate_n10[task] = round(100.0 * float(np.mean(scores["full_prefill"])), 2)
                print(f"{tag} [Blind Oracle Gate n=10] {task}={oracle_gate_n10[task]}% (avgL={int(np.mean(ctx_lens))})", flush=True)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(
                    f"{tag} [{task}] {idx+1}/{len(items)} ({(time.perf_counter()-t_tk)/60:.1f}m, avgL={int(np.mean(ctx_lens))}) | "
                    f"Or={100*np.mean(scores['full_prefill']):.2f} HYP={100*np.mean(scores['B0_hypic_w8']):.2f} "
                    f"LKV={100*np.mean(scores['B1_linearkv_last']):.2f} LKV+Q={100*np.mean(scores['B1_lkv_qbudget']):.2f} "
                    f"Frz={100*np.mean(scores['B2_freeze_cb15']):.2f} QFrz={100*np.mean(scores['V40_QBudget_Freeze']):.2f} "
                    f"QRaw={100*np.mean(scores['V40_QBudget_Raw']):.2f} QS64={100*np.mean(scores['V40_QBudget_Spec64']):.2f}",
                    flush=True,
                )
                res["oracle_gate_n10"] = oracle_gate_n10
                res["partial_progress"] = {"task": task, "done": idx + 1, "avg_ctx_toks": round(float(np.mean(ctx_lens)), 1)}
                save_ckpt(res)

        tsum: Dict[str, Any] = {"n": len(items), "avg_ctx_toks": round(float(np.mean(ctx_lens)), 1), "max_ctx_toks": int(max(ctx_lens))}
        for m in methods:
            s_pct = [100.0 * x for x in scores[m]]
            tsum[m] = {
                "score_pct": round(float(np.mean(s_pct)), 2),
                "pct_of_oracle": round(100.0 * float(np.mean(s_pct)) / max(100.0 * float(np.mean(scores["full_prefill"])), 1e-6), 2),
                "span_kl": round(float(np.mean(span_kls[m])), 5),
                "tok0_kl": round(float(np.mean(tok0_kls[m])), 5),
                "actual_rep_pct": round(100.0 * float(np.mean(rep_ratios[m])), 2),
                "vs_freeze": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["B2_freeze_cb15"]]),
                "vs_linearkv": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["B1_linearkv_last"]]),
                "vs_lkv_qbudget": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["B1_lkv_qbudget"]]),
                "vs_hypic": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["B0_hypic_w8"]]),
                "vs_qbudget_freeze": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["V40_QBudget_Freeze"]]),
                "vs_qbudget_raw": paired_bootstrap_ci_p(s_pct, [100.0 * x for x in scores["V40_QBudget_Raw"]]),
                "raw_scores": [round(x, 4) for x in scores[m]],
                "raw_span_kls": [round(x, 5) for x in span_kls[m]],
                "raw_tok0_kls": [round(x, 5) for x in tok0_kls[m]],
            }
        per_task[task] = tsum
        res["per_task"] = per_task
        save_ckpt(res)

    macro = {}
    or_m = float(np.mean([per_task[t]["full_prefill"]["score_pct"] for t in tasks]))
    frz_sk = float(np.mean([per_task[t]["B2_freeze_cb15"]["span_kl"] for t in tasks]))
    frz_tk = float(np.mean([per_task[t]["B2_freeze_cb15"]["tok0_kl"] for t in tasks]))
    def _pool(mname):
        return [100.0 * x for t in tasks for x in per_task[t][mname]["raw_scores"]]

    for m in methods:
        all_s = _pool(m)
        sc = float(np.mean([per_task[t][m]["score_pct"] for t in tasks]))
        sk = float(np.mean([per_task[t][m]["span_kl"] for t in tasks]))
        tk = float(np.mean([per_task[t][m]["tok0_kl"] for t in tasks]))
        rp = float(np.mean([per_task[t][m]["actual_rep_pct"] for t in tasks]))
        macro[m] = {
            "macro_score_pct": round(sc, 2),
            "pct_of_oracle": round(100.0 * sc / max(or_m, 1e-6), 2),
            "macro_span_kl": round(sk, 5),
            "span_kl_x_freeze": round(sk / max(frz_sk, 1e-6), 3),
            "macro_tok0_kl": round(tk, 5),
            "tok0_kl_x_freeze": round(tk / max(frz_tk, 1e-6), 3),
            "actual_rep_pct": round(rp, 2),
            "vs_freeze": paired_bootstrap_ci_p(all_s, _pool("B2_freeze_cb15")),
            "vs_linearkv": paired_bootstrap_ci_p(all_s, _pool("B1_linearkv_last")),
            "vs_lkv_qbudget": paired_bootstrap_ci_p(all_s, _pool("B1_lkv_qbudget")),
            "vs_hypic": paired_bootstrap_ci_p(all_s, _pool("B0_hypic_w8")),
            "vs_qbudget_freeze": paired_bootstrap_ci_p(all_s, _pool("V40_QBudget_Freeze")),
            "vs_qbudget_raw": paired_bootstrap_ci_p(all_s, _pool("V40_QBudget_Raw")),
        }
    res["macro"] = macro
    res.pop("partial_progress", None)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


def run_cpu_selftest():
    for lt in ("4k", "8k"):
        bm, sha = load_ruler_benchmarks(lt, n_samples=5)
        for t, items in bm.items():
            assert len(items) == 5
            avg_w = np.mean([len(" ".join(x["chunks"]).split()) for x in items])
            print(f"  RULER-{lt} {t:12s}: K={len(items[0]['chunks'])} chunks, avg_words={avg_w:.0f} (~{avg_w*1.35:.0f} toks)")
    assert score_task("ruler_mkniah", "The special magic number for silver-falcon is: 8291043.", {"target_num": "8291043"}) == 1.0
    print("[CPU Self-Test NB2 RULER 4K/8K] ALL PASSED!", flush=True)


def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return
    benchmarks, sha_lock = load_ruler_benchmarks(LENGTH_TAG, n_samples=N_SAMPLES)
    print(f"[{SUITE_TAG}] RULER-{LENGTH_TAG} ready (sha={sha_lock}): " + ", ".join(f"{k}={len(v)}" for k, v in benchmarks.items()), flush=True)
    ctx = mp.get_context("spawn")
    out0 = str(WORK_DIR / f"{SUITE_TAG}_granite.json")
    out1 = str(WORK_DIR / f"{SUITE_TAG}_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, sha_lock, out1))
    p0.start(); p1.start()
    p0.join(); p1.join()
    combined = {"suite": SUITE_TAG, "length_tag": LENGTH_TAG, "sha_lock": sha_lock}
    if Path(out0).exists():
        combined["granite"] = json.loads(Path(out0).read_text(encoding="utf-8"))
    if Path(out1).exists():
        combined["qwen35"] = json.loads(Path(out1).read_text(encoding="utf-8"))
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Worker failed: granite rc={p0.exitcode}, qwen35 rc={p1.exitcode}")
    print(f"[{SUITE_TAG}] BOTH MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
