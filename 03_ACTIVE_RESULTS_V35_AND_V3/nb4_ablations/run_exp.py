#!/usr/bin/env python3
"""
NB4 — MECHANISM SCIENCE, PARETO FRONTIER & CONFOUND-ELIMINATION ABLATIONS ON KAGGLE 2xT4
Executes Ruthless_Reviewer2 Condition #6 completely on BOTH Granite-4.0-H (GPU 0) and Qwen3.5-4B (GPU 1):
  Sec 1: Keep-Ratio Pareto Frontier (r in {8%, 12%, 15%, 20%}, n=30 x 3 tasks = 90 prompts/model)
         comparing B2_freeze vs V40_QBudget_Spec64 (accuracy, span_kl, tok0_kl, actual_rep_pct).
  Sec 2: Spectral Cutoff Robustness Sweep (L_char in {0 [Freeze], 16, 32, 64, 128, inf [Raw]} at r=15%, n=30 x 3 tasks).
  Sec 3: Confound-Elimination Audit (n=30 x 2 tasks): B2_freeze across all 4 combos of
         (w_head=4,w_tail=4,span_w=16 vs 8,8,12) x (write_preroll=True vs False) + B1z_linearkv_zero + V40_QBridge_Spec64!
  Sec 4: Stored-State Deep Nonlinearity Barrier Falsification (n=15 x 2 tasks):
         HYPIC vs LinearKV vs V25-B Sandwich (full-rank FP16 Phi + S0) vs V40_QBudget_Spec64 (0B) -> state_err vs span_kl & acc!
  Sec 5: 6-Point Two-Regime Scaling Dichotomy (r in {0.04, 0.08, 0.12, 0.20, 0.35, 0.50}, neutral anchor):
         Ballistic Coherent O(r) on Mamba-2 vs Diffusive Contraction O(sqrt(r)) on GDN!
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
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / "nb4_ablations_mechanism_pareto_results.json"


# ============================================================================
# 0. PARAMETERIZED SPECTRAL PHYSICS (L_char in {0, 16, 32, 64, 128, inf})
# ============================================================================

def compute_spectral_gap_lchar(g_tok: torch.Tensor, packed_pos: torch.Tensor, L_c: int, l_char: float):
    """l_char == 0.0 -> Freeze (none); l_char == float('inf') -> raw_warp; else spectral-cut (1 - exp(L_char*g))^2."""
    if l_char <= 0.0:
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

    if math.isinf(l_char):
        return g_gap_raw, g_tail_raw
    w_f = (1.0 - torch.exp((l_char * g_bar).clamp(min=-60.0, max=0.0))) ** 2
    w_ft = (1.0 - torch.exp((l_char * g_tail_bar).clamp(min=-60.0, max=0.0))) ** 2
    return g_gap_raw * w_f, g_tail_raw * w_ft


# ============================================================================
# 1. RECURRENT & ATTENTION KERNELS
# ============================================================================

def mamba2_ssd_chunkwise(x, B_in, C_in, dt, A, D_skip, H_in=None, g_gap=None, write_mask=None, chunk_size=64):
    Bsz, L, H, P = x.shape; G, N = B_in.shape[2], B_in.shape[3]; dev, orig_dtype = x.device, x.dtype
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
            yb, S_cur, lab = mamba2_ssd_chunkwise(x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip, H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]), write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size)
            ys_blk.append(yb); log_a_sum = log_a_sum + lab
        return torch.cat(ys_blk, dim=1), S_cur, log_a_sum

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        x_p, B_p, C_p = F.pad(x, (0,0,0,0,0,pad)), F.pad(B_in, (0,0,0,0,0,pad)), F.pad(C_in, (0,0,0,0,0,pad))
        dt_p, dA_p = F.pad(dt_eff, (0,0,0,pad)), F.pad(dA, (0,0,0,pad))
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


def gdn_wy_chunkwise(q_in, k_in, v_in, g_in, beta_in, H_in=None, g_gap=None, write_mask=None, chunk_size=64, return_phi=False):
    Bsz, L, H, D = q_in.shape; dev, orig_dtype = q_in.device, q_in.dtype
    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v, g = v_in.float(), g_in.float()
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
            ob, S_cur, lab, phib = gdn_wy_chunkwise(q_in[:, s0:e0], k_in[:, s0:e0], v_in[:, s0:e0], g_in[:, s0:e0], beta_in[:, s0:e0], H_in=S_cur, g_gap=(None if g_gap is None else g_gap[:, s0:e0]), write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size, return_phi=return_phi)
            os_blk.append(ob); log_a_sum = log_a_sum + lab
            if return_phi and Phi_acc is not None and phib is not None:
                Phi_acc = torch.matmul(phib, Phi_acc)
        return torch.cat(os_blk, dim=1), S_cur, log_a_sum, Phi_acc

    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q_p, k_p, v_p = F.pad(q, (0,0,0,0,0,pad)), F.pad(k, (0,0,0,0,0,pad)), F.pad(v, (0,0,0,0,0,pad))
        g_p, b_p = F.pad(g, (0,0,0,pad)), F.pad(beta, (0,0,0,pad))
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


def _sdpa_lse_t4(q, k, v, is_causal: bool, scale: float):
    res = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, attn_bias=None, compute_log_sumexp=True, dropout_p=0.0, is_causal=is_causal, scale=scale)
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
    return ((o1.float() * e1.unsqueeze(-1) + o2.float() * e2.unsqueeze(-1)) / denom.unsqueeze(-1)).to(q.dtype), m + torch.log(denom.clamp(min=1e-12))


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
            raw_spans.append((s, e + 1)); s = e = t
    raw_spans.append((s, e + 1))
    sel_set = set(sel)
    packed_pos, write_mask, span_bounds = [], [], []
    prev_end = 0
    for (ps, pe) in raw_spans:
        pre_s = max(prev_end, ps - pad_w); p_idx_start = len(packed_pos)
        for pos in range(pre_s, pe):
            packed_pos.append(pos); write_mask.append(1 if (write_preroll or pos in sel_set) else 0)
        span_bounds.append((p_idx_start, len(packed_pos))); prev_end = pe
    n_sp, L_p = len(span_bounds), len(packed_pos)
    L_padded = pad_w + L_p + pad_w * max(0, n_sp - 1)
    dst_idx, cur = [], pad_w
    for si, (ps, pe) in enumerate(span_bounds):
        if si > 0:
            cur += pad_w
        dst_idx.extend(range(cur, cur + (pe - ps))); cur += (pe - ps)
    return packed_pos, write_mask, span_bounds, (L_padded, dst_idx)


def apply_single_call_isolated_conv1d(conv_layer, x_bcl, conv_map, conv_prev_first=None, first_pos_is_zero=True):
    B, C, _ = x_bcl.shape; pad_w = int(conv_layer.kernel_size[0]) - 1; w_dt = conv_layer.weight.dtype
    L_padded, dst_idx_t = conv_map
    buf = torch.zeros((B, C, L_padded), dtype=w_dt, device=x_bcl.device)
    if first_pos_is_zero and conv_prev_first is not None:
        buf[:, :, :pad_w] = conv_prev_first[:, :, -pad_w:].to(w_dt)
    buf.index_copy_(2, dst_idx_t, x_bcl.to(w_dt))
    out_all = F.conv1d(buf, conv_layer.weight, conv_layer.bias, padding=0, groups=conv_layer.groups)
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


def allocate_global_qbudget_spans(sal_per_chunk: List[np.ndarray], keep_ratio: float = 0.15, w_head: int = 4, w_tail: int = 4, span_w: int = 16) -> List[List[int]]:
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
    sals = [np.asarray(s, dtype=np.float64) for s in sal_per_chunk]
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
# 2. ADAPTER & FLEXIBLE SPLICE ENGINE
# ============================================================================

class HybridAdapter:
    def __init__(self, model: Any, tokenizer: Any, family: str, device: torch.device):
        self.model, self.tok, self.family, self.dev = model, tokenizer, family, device
        if family == "granite":
            self.lm, self.cfg = model.model, model.config
            self.layers = list(self.lm.layers); self.n_layers = len(self.layers)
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
            self.layers = list(self.lm.layers); self.n_layers = len(self.layers)
            self.rec_layers = [i for i, t in enumerate(self.cfg.layer_types) if t == "linear_attention"]
            self.attn_layers = [i for i, t in enumerate(self.cfg.layer_types) if t != "linear_attention"]
            self.first_attn_layer = self.attn_layers[0]
            self.embed_mult, self.logits_scale, self.use_rope = 1.0, 1.0, True
            m0 = self.layers[self.rec_layers[0]].linear_attn
            self.n_rec_heads, self.rec_d1, self.rec_d2, self.k_conv = int(m0.num_v_heads), int(m0.head_k_dim), int(m0.head_v_dim), int(m0.conv_kernel_size)
        self.rec_set, self.attn_set = set(self.rec_layers), set(self.attn_layers)
        self.deep_rec_layers = [li for li in self.rec_layers if li > self.first_attn_layer]
        self.deep_attn_layers = [li for li in self.attn_layers if li > self.first_attn_layer]

    def embed(self, ids): h = self.lm.embed_tokens(ids); return h * self.embed_mult if self.embed_mult != 1.0 else h
    def to_logits_all(self, h): lg = self.model.lm_head(self.lm.norm(h)).float(); return (lg / self.logits_scale) if self.logits_scale != 1.0 else lg
    def to_logits_last(self, h): return self.to_logits_all(h[:, -1:, :])[:, -1, :]

    def _rope_cos_sin(self, x_ref, pos):
        B = x_ref.shape[0]; pos_2d = pos.view(1, -1).expand(B, -1).contiguous() if pos.ndim == 1 else pos.contiguous()
        if self.family == "qwen35":
            return self.lm.rotary_emb(x_ref[:, :1, :1, :1], pos_2d.unsqueeze(0).expand(3, B, -1).contiguous())
        return self.lm.rotary_emb(x_ref, pos_2d)

    @staticmethod
    def _apply_rope_partial(x, cos, sin):
        cos, sin = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype), sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        rdim = cos.shape[-1]; xr = x[..., :rdim]; half = rdim // 2
        out = xr * cos + torch.cat((-xr[..., half:], xr[..., :half]), dim=-1) * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

    def shift_kv_rope(self, K, delta_pos: int):
        if (not self.use_rope) or delta_pos == 0:
            return K
        cos, sin = self._rope_cos_sin(K, torch.full((K.shape[2],), int(delta_pos), dtype=torch.long, device=K.device))
        return self._apply_rope_partial(K, cos, sin)

    def _mlp_block(self, layer, h):
        xn = layer.post_attention_layernorm(h)
        if self.family == "granite":
            out = layer.shared_mlp(xn)
            if getattr(layer, "has_experts", False) and layer.block_sparse_moe is not None:
                out = out + layer.block_sparse_moe(xn)
            return h + out * float(layer.residual_multiplier)
        return h + layer.mlp(xn)

    def _gdn_norm(self, m, core_out, z):
        if not hasattr(m, "_rd_norm_z"):
            import inspect
            m._rd_norm_z = len(inspect.signature(m.norm.forward).parameters) >= 2
        return m.norm(core_out, z) if m._rd_norm_z else (m.norm(core_out) * F.silu(z))

    def empty_state(self, B=1):
        Hs, Cs, KVs = {}, {}, {}
        for li in self.rec_layers:
            Hs[li] = torch.zeros((B, self.n_rec_heads, self.rec_d1, self.rec_d2), dtype=torch.float32, device=self.dev); Cs[li] = None
        for li in self.attn_layers:
            a = self.layers[li].self_attn; nkv = int(self.cfg.num_key_value_heads)
            hd = int(getattr(a, "head_dim", self.cfg.hidden_size // self.cfg.num_attention_heads))
            dt = self.lm.embed_tokens.weight.dtype
            KVs[li] = (torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev), torch.empty((B, nkv, 0, hd), dtype=dt, device=self.dev))
        return Hs, Cs, KVs

    @torch.inference_mode()
    def run_rec_layer(self, li, h, H_in, conv_prev, conv_map=None, first_pos_is_zero=True, write_mask=None, packed_pos=None, L_c=0, l_char=0.0, return_phi=False):
        layer = self.layers[li]; Bsz, L, _ = h.shape; residual = h; xn = layer.input_layernorm(h); meta = {}
        if self.family == "granite":
            m = layer.mamba; gate, hbc, dt_raw = m.in_proj(xn).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
            hbc_t = hbc.transpose(1, 2); k_sz = int(m.conv_kernel_size)
            if conv_map is not None:
                conv_out = apply_single_call_isolated_conv1d(m.conv1d, hbc_t, conv_map, conv_prev, first_pos_is_zero)
                new_conv = hbc_t[:, :, -(k_sz - 1) :].detach() if hbc_t.shape[-1] >= k_sz - 1 else F.pad(hbc_t, (k_sz - 1 - hbc_t.shape[-1], 0)).detach()
            else:
                w_dt = m.conv1d.weight.dtype
                if conv_prev is not None:
                    cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), hbc_t.to(w_dt)], dim=-1)
                    conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim); new_conv = cin[:, :, -(k_sz - 1) :].detach()
                else:
                    cin = hbc_t.to(w_dt); conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                    new_conv = cin[:, :, -(k_sz - 1) :].detach() if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0)).detach()
            conv_act = m.act(conv_out).to(xn.dtype).transpose(1, 2)
            x_s, B_s, C_s = torch.split(conv_act, [m.intermediate_size, m.n_groups * m.ssm_state_size, m.n_groups * m.ssm_state_size], dim=-1)
            x_h, B_h, C_h = x_s.view(Bsz, L, m.num_heads, m.head_dim), B_s.view(Bsz, L, m.n_groups, m.ssm_state_size), C_s.view(Bsz, L, m.n_groups, m.ssm_state_size)
            dt = F.softplus(dt_raw.float() + m.dt_bias.float())
            if getattr(m, "time_step_limit", None) is not None:
                dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
            A = -torch.exp(m.A_log.float())
            gg, gtail = (compute_spectral_gap_lchar((dt * A.view(1, 1, m.num_heads)).clamp(min=-60.0, max=0.0), packed_pos, L_c, l_char) if (l_char > 0.0 and packed_pos is not None) else (None, None))
            y, H_out, log_a = mamba2_ssd_chunkwise(x_h, B_h, C_h, dt, A, m.D, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64)
            if gtail is not None:
                H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
            out = m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype))
            meta["log_alpha"] = log_a.detach()
            return self._mlp_block(layer, residual + out * float(layer.residual_multiplier)), H_out, new_conv, meta

        m = layer.linear_attn; mqkv = m.in_proj_qkv(xn).transpose(1, 2)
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
                conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim); new_conv = cin[:, :, -(k_sz - 1) :].detach()
            else:
                cin = mqkv.to(w_dt); conv_out = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
                new_conv = cin[:, :, -(k_sz - 1) :].detach() if cin.shape[-1] >= k_sz - 1 else F.pad(cin, (k_sz - 1 - cin.shape[-1], 0)).detach()
        from transformers.activations import ACT2FN
        conv_act = ACT2FN[m.activation](conv_out).to(xn.dtype).transpose(1, 2)
        q_s, k_s, v_s = torch.split(conv_act, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        G_rep = m.num_v_heads // m.num_k_heads
        q_hv = q_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        k_hv = k_s.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        v_hv = v_s.reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        gg, gtail = (compute_spectral_gap_lchar(g.clamp(min=-60.0, max=0.0), packed_pos, L_c, l_char) if (l_char > 0.0 and packed_pos is not None) else (None, None))
        core_out, H_out, log_a, Phi_s = gdn_wy_chunkwise(q_hv, k_hv, v_hv, g, beta, H_in=H_in, g_gap=gg, write_mask=write_mask, chunk_size=64, return_phi=return_phi)
        if gtail is not None:
            H_out = torch.exp(gtail.clamp(min=-60.0, max=0.0))[:, :, None, None] * H_out
        normed = self._gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        meta["log_alpha"] = log_a.detach()
        if Phi_s is not None:
            meta["Phi"] = Phi_s.detach()
        return self._mlp_block(layer, residual + m.out_proj(normed.reshape(Bsz, L, -1))), H_out, new_conv, meta

    @torch.inference_mode()
    def run_attn_layer(self, li, h, sel_local_idx, cur_p, K_pref, V_pref, K_doc_shifted=None, V_doc_ref=None, write_mask=None, return_ctx_salience=None):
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
                pay = write_mask[0] > 0.5; K_doc[:, :, sel_local_idx[pay], :] = k_rot[:, :, pay, :]; V_doc[:, :, sel_local_idx[pay], :] = v_b[:, :, pay, :]
            else:
                K_doc[:, :, sel_local_idx, :] = k_rot; V_doc[:, :, sel_local_idx, :] = v_b
            K_all, V_all = torch.cat([K_pref, K_doc], dim=2), torch.cat([V_pref, V_doc], dim=2)
            k_pos = torch.arange(K_all.shape[2], device=self.dev).unsqueeze(0); q_pos = (sel_local_idx + cur_p).unsqueeze(1)
            Kp, Vp = K_all.repeat_interleave(n_rep, dim=1), V_all.repeat_interleave(n_rep, dim=1)
            if L <= 256:
                attn_out = F.scaled_dot_product_attention(q_rot, Kp, Vp, attn_mask=(k_pos <= q_pos), scale=scale)
            else:
                attn_out = torch.cat([F.scaled_dot_product_attention(q_rot[:, :, qs : min(qs + 256, L)], Kp, Vp, attn_mask=(k_pos <= q_pos[qs : min(qs + 256, L)]), scale=scale) for qs in range(0, L, 256)], dim=2)

        extra_out = None
        if return_ctx_salience is not None:
            lo_c, hi_c, q_mask = return_ctx_salience
            L_ctx = hi_c - lo_c
            K_ctx_t = K_pref[:, :, lo_c:hi_c, :].repeat_interleave(n_rep, dim=1).transpose(-1, -2)
            max_over_q = torch.zeros((Bsz, nh, L_ctx), dtype=torch.float32, device=self.dev)
            for qs in range(0, L, 64):
                qe = min(qs + 64, L)
                logits_b = (torch.matmul(q_rot[:, :, qs:qe], K_ctx_t) * scale).float()
                probs_b = torch.exp((logits_b - lse_all[:, :, qs:qe].unsqueeze(-1)).clamp(min=-40.0, max=0.0))
                if q_mask is not None:
                    probs_b = probs_b * q_mask[qs:qe].view(1, 1, qe - qs, L_ctx)
                max_over_q = torch.maximum(max_over_q, probs_b.amax(dim=2))
            s_mean_h, s_max_h = max_over_q.mean(dim=1), max_over_q.amax(dim=1)
            extra_out = 0.5 * (s_mean_h / s_mean_h.mean(dim=-1, keepdim=True).clamp(min=1e-8)) + 0.5 * (s_max_h / s_max_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))

        attn_out = attn_out.transpose(1, 2).reshape(Bsz, L, nh * hd)
        if gate is not None: attn_out = attn_out * torch.sigmoid(gate)
        out = a.o_proj(attn_out)
        h_mid = residual + (out * float(layer.residual_multiplier) if self.family == "granite" else out)
        return self._mlp_block(layer, h_mid), K_all, V_all, extra_out

    @torch.inference_mode()
    def full_prefill(self, ids, Hs_in=None, Cs_in=None, KVs_in=None, start_pos=0, return_all_logits=False):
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
                h, Ho, co, _ = self.run_rec_layer(li, h, Hs[li], Cs[li]); Hs[li], Cs[li] = Ho, co
            else:
                Kp, Vp = KVs[li]; h, Ka, Va, _ = self.run_attn_layer(li, h, None, start_pos, Kp, Vp); KVs[li] = (Ka, Va)
        return Hs, Cs, KVs, (self.to_logits_all(h) if return_all_logits else self.to_logits_last(h))

    @torch.inference_mode()
    def greedy_decode_and_span_logits(self, Hs, Cs, KVs, q_ids, start_pos, max_new=32, tf_ref_ids=None):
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
            if isinstance(tid, int) and tid >= 0: eos_ids.add(tid)
        gen = [int(lg0.argmax(dim=-1).item())]
        if gen[0] not in eos_ids:
            for _ in range(1, max_new):
                nxt = torch.tensor([[gen[-1]]], dtype=torch.long, device=self.dev)
                Hs_w, Cs_w, KVs_w, lgt = self.full_prefill(nxt, Hs_w, Cs_w, KVs_w, start_pos=cur_p); cur_p += 1
                nt = int(lgt.argmax(dim=-1).item()); gen.append(nt)
                if nt in eos_ids: break
        del Hs_w, Cs_w, KVs_w
        return self.tok.decode(gen, skip_special_tokens=True).strip(), gen, lg0, span_lgs


@torch.inference_mode()
def compile_bundle(adp: HybridAdapter, c_ids: torch.Tensor, neutral_anchor) -> Dict[str, Any]:
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    h = adp.embed(c_ids); kv_doc, h_ref_first = {}, None
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            h, _, _, _ = adp.run_rec_layer(li, h, Hs_A[li], Cs_A[li])
        else:
            Kp, Vp = KVs_A[li]; h, Ka, Va, _ = adp.run_attn_layer(li, h, None, L_A, Kp, Vp)
            if li > adp.first_attn_layer: kv_doc[li] = (Ka[:, :, L_A:, :].detach().cpu(), Va[:, :, L_A:, :].detach().cpu())
            elif li == adp.first_attn_layer: h_ref_first = h[0].detach().cpu()

    hypic_S0, hypic_Phi, hypic_alpha, hypic_kv, hypic_conv = {}, {}, {}, {}, {}
    Hs_z, Cs_z, KVs_z = adp.empty_state(1); hz = adp.embed(c_ids)
    for li in range(adp.n_layers):
        if li in adp.rec_set:
            hz, Ho, co, meta = adp.run_rec_layer(li, hz, Hs_z[li], Cs_z[li], return_phi=(adp.family == "qwen35"))
            hypic_S0[li] = Ho[0].half().cpu(); hypic_alpha[li] = torch.exp(meta["log_alpha"][0]).half().cpu(); hypic_conv[li] = co.cpu()
            if adp.family == "qwen35": hypic_Phi[li] = meta["Phi"][0].half().cpu()
        else:
            Kp, Vp = KVs_z[li]; hz, Ka, Va, _ = adp.run_attn_layer(li, hz, None, 0, Kp, Vp); hypic_kv[li] = (Ka.detach().cpu(), Va.detach().cpu())
    del Hs_z, Cs_z, KVs_z
    return {"ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A, "kv_doc": kv_doc, "h_ref_first": h_ref_first,
            "hypic_S0": hypic_S0, "hypic_Phi": hypic_Phi, "hypic_alpha": hypic_alpha, "hypic_kv": hypic_kv, "hypic_conv": hypic_conv}


@torch.inference_mode()
def run_qprobe(adp: HybridAdapter, Hp0, Cp0, KVp0, pcs, q_ids, L_sys, do_bridge=False):
    dev, K = adp.dev, len(pcs); lens = [pc["len"] for pc in pcs]; L_ctx = sum(lens)
    offs = [0]
    for L_c in lens: offs.append(offs[-1] + L_c)
    shifted_kvs = [{} for _ in range(K)]; K_cat, V_cat = {}, {}
    for li in adp.deep_attn_layers:
        ks_l, vs_l = [KVp0[li][0]], [KVp0[li][1]]; cp = L_sys
        for c, pc in enumerate(pcs):
            Kd, Vd = pc["kv_doc"][li][0].to(dev), pc["kv_doc"][li][1].to(dev)
            Ks = adp.shift_kv_rope(Kd, cp - pc["L_A"]); shifted_kvs[c][li] = (Ks, Vd)
            ks_l.append(Ks); vs_l.append(Vd); cp += pc["len"]
        K_cat[li], V_cat[li] = torch.cat(ks_l, dim=2), torch.cat(vs_l, dim=2)

    def _probe(tok_ids, qmask=None):
        h = adp.embed(tok_ids); sal = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
        for li in range(adp.n_layers):
            if li in adp.rec_set: h, _, _, _ = adp.run_rec_layer(li, h, Hp0[li], Cp0[li])
            elif li == adp.first_attn_layer: h, _, _, _ = adp.run_attn_layer(li, h, None, L_sys + L_ctx, KVp0[li][0], KVp0[li][1])
            else:
                h, _, _, s_li = adp.run_attn_layer(li, h, None, L_sys + L_ctx, K_cat[li], V_cat[li], return_ctx_salience=(L_sys, L_sys + L_ctx, qmask))
                sal = sal + s_li[0]
        return sal / max(1, len(adp.deep_attn_layers))

    sal1 = _probe(q_ids, None)
    if do_bridge and K >= 2:
        s_np = sal1.cpu().numpy(); all_ids = torch.cat([pc["ids"] for pc in pcs], dim=1)[0]; taken = np.zeros(L_ctx, dtype=bool)
        btoks, bchs = [], []
        for _ in range(4):
            ps = np.empty(L_ctx + 1); ps[0] = 0.0; np.cumsum(s_np * (~taken), out=ps[1:])
            ws = ps[8:] - ps[:-8]; st = int(np.argmax(ws))
            if ws[st] <= 0: break
            taken[st:st+8] = True
            ch = next((ci for ci in range(K) if offs[ci] <= st < offs[ci+1]), 0)
            for p in range(st, st + 8): btoks.append(int(all_ids[p].item())); bchs.append(ch)
        if btoks:
            qm = torch.ones((len(btoks), L_ctx), dtype=torch.float32, device=dev)
            for qi, ch in enumerate(bchs): qm[qi, offs[ch]:offs[ch+1]] = 0.0
            sal2 = _probe(torch.tensor([btoks], dtype=torch.long, device=dev), qm)
            sal1 = sal1 + 0.5 * (sal2 / sal2.mean().clamp(min=1e-8))
    del K_cat, V_cat
    sc = sal1.cpu().numpy()
    return [sc[offs[c]:offs[c+1]] for c in range(K)], shifted_kvs


@torch.inference_mode()
def run_flex_splice(
    adp: HybridAdapter, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys,
    allocator: str = "qbudget", l_char: float = 64.0, keep_ratio: float = 0.15,
    w_head: int = 4, w_tail: int = 4, span_w: int = 16, write_preroll: bool = True,
    rec_mode: str = "zerostate",  # "zerostate", "hypic", "linearkv", "linearkv_zero", "sandwich"
    precomp_qprobe=None,
):
    dev, K = adp.dev, len(pcs); L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    if rec_mode == "hypic":
        cp, rep = L_sys, 0
        for pc in pcs:
            L_c = pc["len"]; w = min(8, L_c); rep += w; sidx = torch.arange(w, dtype=torch.long, device=dev)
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
                    Ks = adp.shift_kv_rope(Kd, cp); Kp, Vp = KVm[li]
                    h, Ka, Va, _ = adp.run_attn_layer(li, h, sidx, cp, Kp, Vp, Ks, Vd); KVm[li] = (Ka, Va)
            cp += L_c
        return Hm, Cm, KVm, rep / max(1, L_ctx)

    pre_sels, shifted_kvs = None, None
    if allocator in ("qbudget", "qbridge"):
        if precomp_qprobe is not None and allocator == "qbudget":
            sal_chunks, shifted_kvs = precomp_qprobe
        else:
            sal_chunks, shifted_kvs = run_qprobe(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, do_bridge=(allocator == "qbridge"))
        pre_sels = allocate_global_qbudget_spans(sal_chunks, keep_ratio=keep_ratio, w_head=w_head, w_tail=w_tail, span_w=span_w)

    cp, rep = L_sys, 0
    for c_idx, pc in enumerate(pcs):
        L_c, L_A, is_last = pc["len"], pc["L_A"], (c_idx == K - 1)
        h = adp.embed(pc["ids"])
        for li in range(adp.first_attn_layer + 1):
            if li in adp.rec_set:
                h_in = torch.zeros_like(Hm[li]) if rec_mode == "linearkv_zero" else Hm[li]
                c_in = None if rec_mode == "linearkv_zero" else Cm[li]
                h, Ho, co, _ = adp.run_rec_layer(li, h, h_in, c_in)
                if rec_mode == "linearkv_zero":
                    Hm[li].zero_(); Cm[li] = None
                else:
                    Hm[li], Cm[li] = Ho, co
            else:
                Kp, Vp = KVm[li]; h, Ka, Va, _ = adp.run_attn_layer(li, h, None, cp, Kp, Vp); KVm[li] = (Ka, Va)

        if pre_sels is not None:
            sel = pre_sels[c_idx]
        else:
            href = pc["h_ref_first"].to(dev).float()
            dr = (h[0].float() - href).norm(dim=-1) / href.norm(dim=-1).clamp(min=1e-6)
            sel = select_spans_single_chunk(dr.cpu().numpy(), L_c, keep_ratio=keep_ratio, w_head=w_head, w_tail=w_tail, span_w=span_w)

        p_pos, w_mask, _, (L_pad, dst_idx) = build_preroll_packed_schedule(sel, L_c, k_conv=adp.k_conv, write_preroll=write_preroll)
        rep += len(p_pos)
        p_pos_t = torch.tensor(p_pos, dtype=torch.long, device=dev)
        w_mask_t = torch.tensor(w_mask, dtype=torch.float32, device=dev).unsqueeze(0)
        cmap = (L_pad, torch.tensor(dst_idx, dtype=torch.long, device=dev))
        h_sel = h[:, p_pos_t, :]

        for li in range(adp.first_attn_layer + 1, adp.n_layers):
            if li in adp.rec_set:
                if rec_mode == "sandwich":
                    # V25-B Sandwich: stored-state exact algebraic monoid Phi@H + S0 on deep recurrent layers!
                    h_sel, _, _, _ = adp.run_rec_layer(li, h_sel, Hm[li], Cm[li], conv_map=cmap, first_pos_is_zero=(p_pos[0]==0), write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_c, l_char=0.0)
                    if adp.family == "granite":
                        Hm[li] = pc["hypic_alpha"][li].to(dev).float()[None, :, None, None] * Hm[li] + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    else:
                        Hm[li] = torch.matmul(pc["hypic_Phi"][li].to(dev).float().unsqueeze(0), Hm[li]) + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                    Cm[li] = pc["hypic_conv"][li].to(dev)
                else:
                    h_in = torch.zeros_like(Hm[li]) if rec_mode == "linearkv_zero" else Hm[li]
                    c_in = None if rec_mode == "linearkv_zero" else Cm[li]
                    h_sel, Ho, co, _ = adp.run_rec_layer(li, h_sel, h_in, c_in, conv_map=cmap, first_pos_is_zero=(p_pos[0]==0), write_mask=w_mask_t, packed_pos=p_pos_t, L_c=L_c, l_char=l_char)
                    if rec_mode == "linearkv":
                        Hm[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                        Cm[li] = pc["hypic_conv"][li].to(dev)
                    else:
                        Hm[li], Cm[li] = Ho, co
            else:
                use_hkv = rec_mode in ("linearkv", "linearkv_zero")
                if shifted_kvs is not None and not use_hkv:
                    Ks, Vd = shifted_kvs[c_idx][li]
                else:
                    Kd, Vd = (pc["hypic_kv"][li] if use_hkv else pc["kv_doc"][li])
                    Kd, Vd = Kd.to(dev), Vd.to(dev)
                    Ks = adp.shift_kv_rope(Kd, cp if use_hkv else (cp - L_A))
                Kp, Vp = KVm[li]
                h_sel, Ka, Va, _ = adp.run_attn_layer(li, h_sel, p_pos_t, cp, Kp, Vp, Ks, Vd, write_mask=w_mask_t)
                KVm[li] = (Ka, Va)
        cp += L_c

    return Hm, Cm, KVm, rep / max(1, L_ctx)


# ============================================================================
# 3. BENCHMARKS & HELPERS
# ============================================================================

def normalize_answer(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    return " ".join("".join(ch for ch in s if ch not in set(string.punctuation)).split())

def f1_score_qa(pred: str, golds: List[str]) -> float:
    p_toks = normalize_answer(pred.split("\n")[0].strip()).split(); best = 0.0
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks: best = max(best, float(p_toks == g_toks)); continue
        ns = sum((Counter(p_toks) & Counter(g_toks)).values())
        if ns > 0: best = max(best, 2 * (ns/len(p_toks)) * (ns/len(g_toks)) / (ns/len(p_toks) + ns/len(g_toks)))
    return best

def r2_linear(x, y):
    c = np.corrcoef(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))[0, 1]
    return round(float(c * c), 5)

def span_kl_loss(ref_lgs, cand_lgs):
    lr, lc = F.log_softmax(ref_lgs, dim=-1), F.log_softmax(cand_lgs, dim=-1)
    return max(0.0, float((lr.exp() * (lr - lc)).sum(dim=-1).mean().item()))

def load_nb4_benchmarks(n_samples=30):
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items_2w, prose_pool = [], []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for idx, line in enumerate(f):
                row = json.loads(line.decode("utf-8"))
                ctx = row["context"].strip()
                parts = [p.strip() for p in re.split(r"\n(?=Passage \d+:)", ctx) if p.strip()]
                if len(items_2w) < n_samples and 600 <= len(ctx.split()) <= 4500 and len(parts) >= 4:
                    K_grp = min(6, len(parts))
                    chunks = ["\n".join(parts[(g*len(parts))//K_grp:((g+1)*len(parts))//K_grp]) + "\n" for g in range(K_grp)]
                    items_2w.append({"id": f"2wikimqa_row{idx}", "chunks": [c for c in chunks if c.strip()], "question": row["input"].strip(), "answers": row["answers"]})
                if len(prose_pool) < 1200:
                    for s in re.split(r"(?<=[.!?])\s+", ctx):
                        if 60 <= len(s) <= 240 and "Passage" not in s: prose_pool.append(s)

    rng_mk = np.random.default_rng(202655)
    adjs = ["crimson", "silver", "velvet", "golden", "cobalt", "emerald", "scarlet", "indigo", "copper", "marble", "ivory", "quartz", "amber", "granite", "obsidian", "saffron"]
    nouns = ["falcon", "glacier", "lantern", "compass", "harbor", "canyon", "citadel", "monolith", "orchard", "pyramid", "tempest", "voyager", "beacon", "prism", "horizon", "zephyr"]
    items_mk = []
    for i in range(n_samples):
        keys = list(dict.fromkeys([f"{adjs[int(rng_mk.integers(0, len(adjs)))]}-{nouns[int(rng_mk.integers(0, len(nouns)))]}" for _ in range(10)]))[:4]
        nums = [str(int(rng_mk.integers(1000000, 9999999))) for _ in range(4)]
        nc = sorted(rng_mk.choice(range(6), size=4, replace=False).tolist()); tgt = int(rng_mk.integers(0, 4)); chunks = []
        for c in range(6):
            sents, wc = [], 0
            while wc < 440:
                s = prose_pool[int(rng_mk.integers(0, len(prose_pool) - 10))]; sents.append(s); wc += len(s.split())
            if c in nc:
                ni = nc.index(c); sents.insert(int(rng_mk.integers(max(1, len(sents)//4), max(2, 3*len(sents)//4))), f"One of the special magic numbers for {keys[ni]} is: {nums[ni]}.")
            chunks.append(" ".join(sents) + "\n")
        items_mk.append({"id": f"ruler_mkniah_{i}", "chunks": chunks, "target_key": keys[tgt], "target_num": nums[tgt]})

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
    for i in range(n_samples):
        perm = rng2.permutation(len(base_vocab)); freq_words = [base_vocab[j] for j in perm[:5]]; rare_words = [base_vocab[j] for j in perm[5:220]]
        chunks, idx_w = [], 1
        for c in range(6):
            cw = []
            for fw in freq_words: cw.extend([fw] * (6 if c < 5 else 1))
            if c == 5:
                for dw in [base_vocab[j] for j in perm[220:225]]: cw.extend([dw] * 3)
            cw.extend(rng2.choice(rare_words, size=max(30, 160 - len(cw)), replace=True).tolist())
            rng2.shuffle(cw); chunks.append(" ".join(f"{idx_w+k}. {w}" for k, w in enumerate(cw)) + "\n"); idx_w += len(cw)
        items_cwe.append({"id": f"ruler_cwe_{i}", "chunks": chunks, "target_words": freq_words})
    bm = {"2wikimqa": items_2w, "ruler_mkniah": items_mk, "ruler_cwe": items_cwe}
    sha = hashlib.sha256(json.dumps({t: [x["id"] for x in v] for t, v in bm.items()}, sort_keys=True).encode()).hexdigest()[:16]
    return bm, sha

def build_prompt(family, task, item):
    if task == "2wikimqa":
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        pre_t = "The following are given passages.\n"
        suf_t = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['question']}\nAnswer:"
    elif task == "ruler_mkniah":
        sys_t = "Some special magic numbers are hidden within the following text. Make sure to memorize them."
        pre_t = "The following text contains hidden special magic numbers:\n"; key = item["target_key"]
        suf_t = f"\nQuestion: What is the special magic number for {key} mentioned in the provided text? Output ONLY the 7-digit number.\nAnswer: The special magic number for {key} is:"
    else:
        sys_t = "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often."
        pre_t = "Example:\n1. apple 2. apple 3. bread 4. apple 5. bread 6. cedar\nQuestion: What are the 2 most common words in the above list?\nAnswer: 1. apple 2. bread\n\nBelow is the numbered list of words:\n"
        suf_t = "\nQuestion: What are the 5 most common words in the above list? Reply with ONLY the 5 numbered words from the list.\nAnswer: 1."
    if family == "qwen35":
        return f"<|im_start|>system\n{sys_t}<|im_end|>\n<|im_start|>user\n{pre_t}", f"{suf_t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return f"<|start_of_role|>system<|end_of_role|>{sys_t}<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{pre_t}", f"{suf_t}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"

def score_task(task, pred, item):
    if task == "2wikimqa": return f1_score_qa(pred, item["answers"])
    if task == "ruler_mkniah": return 1.0 if item["target_num"] in pred else 0.0
    p_words = [w for w in re.findall(r"[a-z]{3,}", pred.lower()) if w not in ("the", "and", "are", "most", "common", "words", "list", "above", "answer")]
    return sum(1 for w in item["target_words"] if w.lower() in set(p_words[:8])) / len(item["target_words"])


# ============================================================================
# 4. WORKER
# ============================================================================

def run_worker(gpu_id: int, family: str, model_id: str, benchmarks: Dict, sha_lock: str, out_path: str):
    torch.cuda.set_device(gpu_id); dev = torch.device(f"cuda:{gpu_id}"); tag = f"[GPU{gpu_id}:{family}]"; t0 = time.perf_counter()
    def save_ckpt(d): Path(out_path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = (AutoModelForImageTextToText if family == "qwen35" else AutoModelForCausalLM).from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    mdl.eval(); adp = HybridAdapter(mdl, tok, family, dev)
    res: Dict[str, Any] = {"family": family, "model_id": model_id, "sha_lock": sha_lock}

    neut_ids = tok("\n", add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, int(neut_ids.shape[1]))

    # --- SEC 5 FIRST (FAST, 2 MIN): 6-PT TWO-REGIME SCALING DICHOTOMY (NEUTRAL ANCHOR) ---
    print(f"{tag} [Sec 5] 6-pt Two-Regime Scaling Dichotomy...", flush=True)
    item_fp = benchmarks["ruler_cwe"][0]
    pf_s, sf_s = build_prompt(family, "ruler_cwe", item_fp)
    pf_ids = tok(pf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    sf_ids = tok(sf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    c_fp = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item_fp["chunks"]]
    Ho_fp, _, _, _ = adp.full_prefill(torch.cat([pf_ids] + c_fp, dim=1))
    Ho_cpu = {li: Ho_fp[li][0].float().cpu() for li in adp.deep_rec_layers}; del Ho_fp
    Hp_fp, Cp_fp, KVp_fp, _ = adp.full_prefill(pf_ids)
    pcs_fp = [compile_bundle(adp, ci, neutral_anchor) for ci in c_fp]
    qp_fp = run_qprobe(adp, Hp_fp, Cp_fp, KVp_fp, pcs_fp, sf_ids, int(pf_ids.shape[1]))
    r_grid = [0.04, 0.08, 0.12, 0.20, 0.35, 0.50]; fp_curve, raw_sn = [], []
    for kr in r_grid:
        row_f = {"r": kr, "sqrt_r": round(math.sqrt(kr), 4)}
        for nm, lc in (("raw", float("inf")), ("freeze", 0.0), ("spec64", 64.0)):
            Hm, _, _, _ = run_flex_splice(adp, Hp_fp, Cp_fp, KVp_fp, pcs_fp, sf_ids, int(pf_ids.shape[1]), allocator="qbudget", l_char=lc, keep_ratio=kr, precomp_qprobe=qp_fp)
            sns, fns = [], []
            for li in adp.deep_rec_layers:
                hf, hm = Ho_cpu[li].to(dev), Hm[li][0].float()
                nr = hm.flatten(1).norm(dim=-1) / hf.flatten(1).norm(dim=-1).clamp(min=1e-6)
                al = pcs_fp[-1]["hypic_alpha"][li].to(dev).float()
                if (al >= 0.03).any(): sns.append(float(nr[al >= 0.03].mean().item()))
                if (al < 0.03).any(): fns.append(float(nr[al < 0.03].mean().item()))
            row_f[f"{nm}_slow_norm"] = round(float(np.mean(sns)) if sns else 1.0, 4)
            row_f[f"{nm}_fast_norm"] = round(float(np.mean(fns)) if fns else 1.0, 4)
            if nm == "raw": raw_sn.append(row_f["raw_slow_norm"])
            del Hm
        fp_curve.append(row_f)
    res["sec5_two_regime_scaling_6pt"] = {"curve": fp_curve, "R2_linear_r": r2_linear(r_grid, raw_sn), "R2_sqrt_r": r2_linear([math.sqrt(x) for x in r_grid], raw_sn)}
    print(f"{tag} [Sec 5] raw_slow={raw_sn} | R2(lin)={res['sec5_two_regime_scaling_6pt']['R2_linear_r']} vs R2(sqrt)={res['sec5_two_regime_scaling_6pt']['R2_sqrt_r']}", flush=True)
    del pcs_fp, Hp_fp, Cp_fp, KVp_fp, Ho_cpu, qp_fp; torch.cuda.empty_cache(); save_ckpt(res)

    # --- UNIFIED LOOP OVER 30 SAMPLES x 3 TASKS FOR SEC 1 (PARETO), SEC 2 (L_CHAR), SEC 3 (CONFOUND), SEC 4 (FALSIFICATION) ---
    # Running them per-sample reuses compiled bundles `pcs` & Oracle once -> 3x faster!
    configs = [
        # Sec 1: Keep-Ratio Pareto (B2_freeze vs V40_QBudget_Spec64 at r in {0.08, 0.12, 0.15, 0.20})
        ("pareto_frz_r08",   dict(allocator="uniform", l_char=0.0, keep_ratio=0.08)),
        ("pareto_frz_r12",   dict(allocator="uniform", l_char=0.0, keep_ratio=0.12)),
        ("pareto_frz_r15",   dict(allocator="uniform", l_char=0.0, keep_ratio=0.15)),
        ("pareto_frz_r20",   dict(allocator="uniform", l_char=0.0, keep_ratio=0.20)),
        ("pareto_v40_r08",   dict(allocator="qbudget", l_char=64.0, keep_ratio=0.08)),
        ("pareto_v40_r12",   dict(allocator="qbudget", l_char=64.0, keep_ratio=0.12)),
        ("pareto_v40_r15",   dict(allocator="qbudget", l_char=64.0, keep_ratio=0.15)),
        ("pareto_v40_r20",   dict(allocator="qbudget", l_char=64.0, keep_ratio=0.20)),
        # Sec 2: Spectral Cutoff L_char sweep at r=15%
        ("lchar_0_freeze",   dict(allocator="qbudget", l_char=0.0, keep_ratio=0.15)),
        ("lchar_16",         dict(allocator="qbudget", l_char=16.0, keep_ratio=0.15)),
        ("lchar_32",         dict(allocator="qbudget", l_char=32.0, keep_ratio=0.15)),
        ("lchar_128",        dict(allocator="qbudget", l_char=128.0, keep_ratio=0.15)),
        ("lchar_inf_raw",    dict(allocator="qbudget", l_char=float("inf"), keep_ratio=0.15)),
        # Sec 3: Confound-Elimination Audit (B2 geometry x write_preroll + B1z_zero + QBridge)
        ("conf_frz_4_4_16_wm0", dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, w_head=4, w_tail=4, span_w=16, write_preroll=False)),
        ("conf_frz_8_8_12_wm1", dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, w_head=8, w_tail=8, span_w=12, write_preroll=True)),
        ("conf_frz_8_8_12_wm0", dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, w_head=8, w_tail=8, span_w=12, write_preroll=False)),
        ("conf_lkv_zero",       dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, rec_mode="linearkv_zero")),
        ("conf_qbridge_s64",    dict(allocator="qbridge", l_char=64.0, keep_ratio=0.15)),
        # Sec 4: Stored-State Falsification (n=15 subset gets state_err too!)
        ("fals_hypic",       dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, rec_mode="hypic")),
        ("fals_linearkv",    dict(allocator="uniform", l_char=0.0, keep_ratio=0.15, rec_mode="linearkv")),
        ("fals_v25_sandwich",dict(allocator="qbudget", l_char=0.0, keep_ratio=0.15, rec_mode="sandwich")),
    ]
    all_names = ["full_prefill"] + [c[0] for c in configs]
    tasks = ("2wikimqa", "ruler_mkniah", "ruler_cwe")
    per_task = {}

    for task in tasks:
        t_tk = time.perf_counter(); mnew = 24 if task == "ruler_mkniah" else 32
        items = benchmarks[task]
        sc_d = {m: [] for m in all_names}; sk_d = {m: [] for m in all_names}; tk_d = {m: [] for m in all_names}
        serr_d = {m: [] for m in ("fals_hypic", "fals_linearkv", "fals_v25_sandwich", "pareto_v40_r15")}

        for idx, item in enumerate(items):
            pf_s, sf_s = build_prompt(family, task, item)
            pf_ids = tok(pf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            sf_ids = tok(sf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pf_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pf_ids] + c_list, dim=1)

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, sf_ids, start_pos=int(all_ids.shape[1]), max_new=mnew)
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, sf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or[:32])
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            sc_d["full_prefill"].append(score_task(task, pred_or, item)); sk_d["full_prefill"].append(0.0); tk_d["full_prefill"].append(0.0)
            Ho_cpu = {li: Ho[li][0].float().cpu() for li in adp.deep_rec_layers} if idx < 15 else None
            del Ho, Co, KVo; torch.cuda.empty_cache()

            Hp0, Cp0, KVp0, _ = adp.full_prefill(pf_ids)
            pcs = [compile_bundle(adp, ci, neutral_anchor) for ci in c_list]
            qp_shared = run_qprobe(adp, Hp0, Cp0, KVp0, pcs, sf_ids, L_sys, do_bridge=False)

            for cname, kwargs in configs:
                # Run Sec 4 falsification methods on first 15 samples to save time (already n=100 in NB1/NB2!)
                if cname.startswith("fals_") and idx >= 15:
                    continue
                Hm, Cm, KVm, _ = run_flex_splice(adp, Hp0, Cp0, KVp0, pcs, sf_ids, L_sys, precomp_qprobe=qp_shared, **kwargs)
                cp_end = L_sys + sum(pc["len"] for pc in pcs)
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, sf_ids, start_pos=cp_end, max_new=mnew, tf_ref_ids=gen_or[:32])
                sc_d[cname].append(score_task(task, pred_m, item))
                sk_d[cname].append(span_kl_loss(ref_span, cand_span))
                tk_d[cname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                if Ho_cpu is not None and cname in serr_d:
                    errs = [float((Hm[li][0].float() - Ho_cpu[li].to(dev)).norm().item() / Ho_cpu[li].to(dev).norm().clamp(min=1e-6).item()) for li in adp.deep_rec_layers]
                    serr_d[cname].append(float(np.mean(errs)))
                del Hm, Cm, KVm
            del pcs, Hp0, Cp0, KVp0, qp_shared, Ho_cpu
            if (idx + 1) % 5 == 0: gc.collect()
            torch.cuda.empty_cache()
            if (idx + 1) % 10 == 0:
                print(f"{tag} [{task}] {idx+1}/{len(items)} ({(time.perf_counter()-t_tk)/60:.1f}m) | Or={100*np.mean(sc_d['full_prefill']):.1f} | V40(8/12/15/20)={100*np.mean(sc_d['pareto_v40_r08']):.1f}/{100*np.mean(sc_d['pareto_v40_r12']):.1f}/{100*np.mean(sc_d['pareto_v40_r15']):.1f}/{100*np.mean(sc_d['pareto_v40_r20']):.1f} | Frz15={100*np.mean(sc_d['pareto_frz_r15']):.1f}", flush=True)

        tsum = {}
        for m in all_names:
            if not sc_d[m]: continue
            tsum[m] = {"n": len(sc_d[m]), "score_pct": round(100.0 * float(np.mean(sc_d[m])), 2), "span_kl": round(float(np.mean(sk_d[m])), 5), "tok0_kl": round(float(np.mean(tk_d[m])), 5)}
            if m in serr_d and serr_d[m]:
                tsum[m]["deep_state_err"] = round(float(np.mean(serr_d[m])), 4)
        per_task[task] = tsum
        res["per_task"] = per_task; save_ckpt(res)

    macro = {}
    for m in all_names:
        if all(m in per_task[t] for t in tasks):
            macro[m] = {
                "macro_score_pct": round(float(np.mean([per_task[t][m]["score_pct"] for t in tasks])), 2),
                "macro_span_kl": round(float(np.mean([per_task[t][m]["span_kl"] for t in tasks])), 5),
                "macro_tok0_kl": round(float(np.mean([per_task[t][m]["tok0_kl"] for t in tasks])), 5),
            }
            if "deep_state_err" in per_task[tasks[0]][m]:
                macro[m]["macro_state_err"] = round(float(np.mean([per_task[t][m]["deep_state_err"] for t in tasks])), 4)
    res["macro"] = macro
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    save_ckpt(res)
    print(f"{tag} NB4 COMPLETE in {res['elapsed_sec']/60:.1f} min -> {out_path}", flush=True)


def run_cpu_selftest():
    g = torch.tensor([-0.001, -0.02, -0.25]).view(1, 1, 3).expand(1, 10, 3)
    pos = torch.tensor([0, 1, 2, 3, 4, 50, 51, 52, 53, 54])
    for lc in (0.0, 16.0, 32.0, 64.0, 128.0, float("inf")):
        gg, gt = compute_spectral_gap_lchar(g, pos, 128, lc)
        if lc == 0.0: assert gg is None
        else: assert gg.shape == (1, 10, 3) and float(gg[0, 5, 2]) < 0
    bm, sha = load_nb4_benchmarks(n_samples=3)
    assert all(len(v) == 3 for v in bm.values())
    print(f"[CPU Self-Test NB4 Ablations] ALL PASSED! sha={sha}", flush=True)


def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest(); return
    benchmarks, sha_lock = load_nb4_benchmarks(n_samples=30)
    ctx = mp.get_context("spawn")
    out0, out1 = str(WORK_DIR / "nb4_ablations_granite.json"), str(WORK_DIR / "nb4_ablations_qwen35.json")
    p0 = ctx.Process(target=run_worker, args=(0, "granite", "ibm-granite/granite-4.0-h-micro", benchmarks, sha_lock, out0))
    p1 = ctx.Process(target=run_worker, args=(1, "qwen35", "Qwen/Qwen3.5-4B", benchmarks, sha_lock, out1))
    p0.start(); p1.start(); p0.join(); p1.join()
    combined = {"sha_lock": sha_lock}
    if Path(out0).exists(): combined["granite"] = json.loads(Path(out0).read_text())
    if Path(out1).exists(): combined["qwen35"] = json.loads(Path(out1).read_text())
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"NB4 worker failed: g={p0.exitcode}, q={p1.exitcode}")
    print("[NB4] BOTH MODELS COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
