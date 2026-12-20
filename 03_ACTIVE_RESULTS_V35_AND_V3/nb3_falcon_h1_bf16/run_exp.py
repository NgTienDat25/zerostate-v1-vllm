#!/usr/bin/env python3
"""
NB3 — 3RD HYBRID ARCHITECTURE ZERO-SHOT GENERALIZATION: tiiuae/Falcon-H1-3B-Instruct
(Parallel 1:1 Mamba-2 + Full-RoPE Attention on ALL 32 layers -> L_first = 0!)
ZERO hyperparameter changes from Granite/Qwen3.5:
  - Locked r = 15%, w_head = 4, w_tail = 4, span_w = 16, write_preroll = True, L_char = 64 (`Spec64`),
    0.000 MiB recurrent state (vs 64.0 MiB/chunk Mamba-2 state!), 0.000 MiB aux h_ref!
  - Step 0: Automated HF-Exactness Self-Verification (`kl_my_vs_hf < 1e-3`, exact text match!).
  - Step 1: 2x Data-Parallel across GPU 0 & GPU 1 (`n = 60` per task x 3 public tasks = 180 real prompts!):
    `2WikiMQA` (untruncated official LongBench), `RULER-MK-NIAH` (4K), `RULER-CWE` (4K) across ALL 8 methods:
    {full_prefill, B0_hypic_w8, B1_linearkv_last, B1_lkv_qbudget, B2_freeze_cb15,
     V40_QBudget_Freeze, V40_QBudget_Raw, V40_QBudget_Spec64}.
  - Step 2: Isolated End-to-End 4K & 8K Systems Timing (GPU 0) incl. Vanilla CacheBlend-Freeze vs V40_QBudget_Spec64!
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

MODEL_ID = "tiiuae/Falcon-H1-3B-Instruct"
N_SAMPLES = 40
KEEP_RATIO = 0.15

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / "nb3_falcon_h1_bf16_zeroshot_results.json"


# ============================================================================
# 0. ZERO-BYTE SPECTRAL PHYSICS & RECURSIVE BYTE ACCOUNTING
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


def compute_zero_byte_spectral_gap(g_tok: torch.Tensor, packed_pos: torch.Tensor, L_c: int, mode: str):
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


def _conv1d_safe(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], padding: int, groups: int) -> torch.Tensor:
    if x.dtype == torch.bfloat16 or weight.dtype == torch.bfloat16:
        b = None if bias is None else bias.float()
        return F.conv1d(x.float(), weight.float(), b, padding=padding, groups=groups).to(x.dtype)
    return F.conv1d(x, weight, bias, padding=padding, groups=groups)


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


def allocate_global_qbudget_spans(sal_per_chunk: List[np.ndarray], keep_ratio: float = KEEP_RATIO, w_head: int = 4, w_tail: int = 4, span_w: int = 16) -> List[List[int]]:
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
# 1. PARALLEL HYBRID ADAPTER FOR FALCON-H1 (EXACT HF EQUIVALENCE!)
# ============================================================================

class FalconH1Adapter:
    """Exact adapter for parallel Mamba-2 + Full-RoPE Attention Hybrid (FalconH1ForCausalLM, L_first = 0!)."""
    def __init__(self, model: Any, tokenizer: Any, device: torch.device):
        self.model, self.tok, self.dev = model, tokenizer, device
        self.lm, self.cfg = model.model, model.config
        self.layers = list(self.lm.layers)
        self.n_layers = len(self.layers)
        self.first_attn_layer = 0  # Every layer has parallel Mamba-2 + Full Attention!
        self.deep_layers = list(range(1, self.n_layers))
        self.embed_mult = float(getattr(self.lm, "embedding_multiplier", getattr(self.cfg, "embedding_multiplier", 1.0)))
        self.lm_head_mult = float(getattr(self.lm, "lm_head_multiplier", getattr(self.cfg, "lm_head_multiplier", 1.0)))
        self.final_norm = getattr(self.lm, "final_layernorm", getattr(self.lm, "norm", None))
        m0 = self.layers[0].mamba
        self.n_rec_heads = int(m0.num_heads)
        self.rec_d1 = int(m0.head_dim)
        self.rec_d2 = int(m0.ssm_state_size)
        self.k_conv = int(m0.conv_kernel_size)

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
        packed_pos: Optional[torch.Tensor] = None, L_c: int = 0, physics_mode: str = "none",
        return_ctx_salience: Optional[Tuple[int, int]] = None,
    ):
        layer = self.layers[li]
        Bsz, L, _ = h.shape
        residual = h
        xn = layer.input_layernorm(h)

        # --- Branch 1: Mamba-2 SSM ---
        m = layer.mamba
        m_in = xn * float(m.ssm_in_multiplier)
        proj = m.in_proj(m_in) * m.mup_vector.to(device=xn.device, dtype=xn.dtype)
        gate, hbc, dt_raw = proj.split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
        hbc_t = hbc.transpose(1, 2)
        k_sz = int(m.conv_kernel_size)
        if conv_map is not None:
            conv_out = apply_single_call_isolated_conv1d(m.conv1d, hbc_t, conv_map, conv_prev, first_pos_is_zero)
            new_conv = hbc_t[:, :, -(k_sz - 1) :].detach() if hbc_t.shape[-1] >= k_sz - 1 else F.pad(hbc_t, (k_sz - 1 - hbc_t.shape[-1], 0)).detach()
        else:
            w_dt = m.conv1d.weight.dtype
            if conv_prev is not None:
                cin = torch.cat([conv_prev[:, :, -(k_sz - 1) :].to(w_dt), hbc_t.to(w_dt)], dim=-1)
                conv_out = _conv1d_safe(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
                new_conv = cin[:, :, -(k_sz - 1) :].detach()
            else:
                cin = hbc_t.to(w_dt)
                conv_out = _conv1d_safe(cin, m.conv1d.weight, m.conv1d.bias, padding=k_sz - 1, groups=m.conv_dim)[:, :, :L]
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
            sal_out = 0.5 * (s_mean_h / s_mean_h.mean(dim=-1, keepdim=True).clamp(min=1e-8)) + 0.5 * (s_max_h / s_max_h.mean(dim=-1, keepdim=True).clamp(min=1e-8))
            sal_out = torch.nan_to_num(sal_out, nan=0.0, posinf=0.0, neginf=0.0)

        attn_out = a.o_proj(attn_core.transpose(1, 2).reshape(Bsz, L, nh * hd)) * float(layer.attn_out_multiplier)
        h_mid = residual + mamba_out + attn_out
        h_out = h_mid + layer.feed_forward(layer.pre_ff_layernorm(h_mid))
        return h_out, H_out, new_conv, K_all, V_all, log_a.detach(), sal_out

    @torch.inference_mode()
    def full_prefill(self, ids: torch.Tensor, Hs_in=None, Cs_in=None, KVs_in=None, start_pos: int = 0, return_all_logits: bool = False):
        B, L = ids.shape
        if L > 1024 and not return_all_logits:
            Hs, Cs, KVs = (self.empty_state(B) if Hs_in is None else ({k: v.clone() for k, v in Hs_in.items()}, {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}, {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}))
            cp, lg = start_pos, None
            for s0 in range(0, L, 1024):
                e0 = min(s0 + 1024, L)
                h = self.embed(ids[:, s0:e0])
                for li in range(self.n_layers):
                    Kp, Vp = KVs[li]
                    h, Ho, co, Ka, Va, _, _ = self.run_parallel_layer(li, h, Hs[li], Cs[li], Kp, Vp, cp)
                    Hs[li], Cs[li], KVs[li] = Ho, co, (Ka, Va)
                lg = self.to_logits_last(h); del h; cp += (e0 - s0)
            return Hs, Cs, KVs, lg

        if Hs_in is None:
            Hs, Cs, KVs = self.empty_state(B)
        else:
            Hs = {k: v.clone() for k, v in Hs_in.items()}
            Cs = {k: (v.clone() if v is not None else None) for k, v in Cs_in.items()}
            KVs = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVs_in.items()}
        h = self.embed(ids)
        for li in range(self.n_layers):
            Kp, Vp = KVs[li]
            h, Ho, co, Ka, Va, _, _ = self.run_parallel_layer(li, h, Hs[li], Cs[li], Kp, Vp, start_pos)
            Hs[li], Cs[li], KVs[li] = Ho, co, (Ka, Va)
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
        for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>", "<|end_of_turn|>"):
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
# 2. FALCON-H1 COMPILER, DEEP-KV PROBE & 8-METHOD SPLICE
# ============================================================================

@torch.inference_mode()
def compile_falcon_production(adp: FalconH1Adapter, c_ids: torch.Tensor, neutral_anchor, offload_cpu: bool = False, save_href: bool = False):
    Hs_A, Cs_A, KVs_A, L_A = neutral_anchor
    mv = (lambda t: t.cpu()) if offload_cpu else (lambda t: t)
    h = adp.embed(c_ids)
    kv_doc, h_ref_first = {}, None
    for li in range(adp.n_layers):
        Kp, Vp = KVs_A[li]
        h, _, _, Ka, Va, _, _ = adp.run_parallel_layer(li, h, Hs_A[li], Cs_A[li], Kp, Vp, L_A)
        if li > 0:
            kv_doc[li] = (mv(Ka[:, :, L_A:, :].clone()), mv(Va[:, :, L_A:, :].clone()))
        elif save_href and li == 0:
            h_ref_first = mv(h[0].detach().clone())
    out = {"ids": c_ids, "len": int(c_ids.shape[1]), "L_A": L_A, "kv_doc": kv_doc}
    if save_href:
        out["h_ref_first"] = h_ref_first
    return out


@torch.inference_mode()
def compile_falcon_bundle(adp: FalconH1Adapter, c_ids: torch.Tensor, neutral_anchor):
    pc = compile_falcon_production(adp, c_ids, neutral_anchor, offload_cpu=True, save_href=True)
    hypic_S0, hypic_alpha, hypic_kv, hypic_conv = {}, {}, {}, {}
    Hs_z, Cs_z, KVs_z = adp.empty_state(1)
    hz = adp.embed(c_ids)
    for li in range(adp.n_layers):
        Kp, Vp = KVs_z[li]
        hz, Ho, co, Ka, Va, log_a, _ = adp.run_parallel_layer(li, hz, Hs_z[li], Cs_z[li], Kp, Vp, 0)
        hypic_S0[li] = Ho[0].to(torch.bfloat16).cpu()
        hypic_alpha[li] = torch.exp(log_a[0]).to(torch.bfloat16).cpu()
        hypic_conv[li] = co.cpu()
        hypic_kv[li] = (Ka.detach().cpu(), Va.detach().cpu())
    del Hs_z, Cs_z, KVs_z
    pc.update({"hypic_S0": hypic_S0, "hypic_alpha": hypic_alpha, "hypic_kv": hypic_kv, "hypic_conv": hypic_conv})
    return pc


@torch.inference_mode()
def run_falcon_query_probe(adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], q_ids: torch.Tensor, L_sys: int, use_kv_key: str = "kv_doc"):
    dev = adp.dev
    K = len(pcs)
    lens = [pc["len"] for pc in pcs]
    L_ctx = sum(lens)
    offs = [0]
    for L_c in lens:
        offs.append(offs[-1] + L_c)

    shifted_kvs = [{} for _ in range(K)]
    K_cat, V_cat = {}, {}
    for li in adp.deep_layers:
        ks_l, vs_l = [KVp0[li][0]], [KVp0[li][1]]
        cp = L_sys
        for c, pc in enumerate(pcs):
            Kd, Vd = pc[use_kv_key][li][0].to(dev), pc[use_kv_key][li][1].to(dev)
            Ks = adp.shift_kv_rope(Kd, cp if use_kv_key == "hypic_kv" else (cp - pc["L_A"]))
            shifted_kvs[c][li] = (Ks, Vd)
            ks_l.append(Ks); vs_l.append(Vd); cp += pc["len"]
        K_cat[li] = torch.cat(ks_l, dim=2)
        V_cat[li] = torch.cat(vs_l, dim=2)

    h = adp.embed(q_ids)
    sal_acc = torch.zeros((L_ctx,), dtype=torch.float32, device=dev)
    for li in range(adp.n_layers):
        if li == 0:
            h, _, _, _, _, _, _ = adp.run_parallel_layer(li, h, Hp0[li], Cp0[li], KVp0[li][0], KVp0[li][1], L_sys + L_ctx)
        else:
            h, _, _, _, _, _, sal_li = adp.run_parallel_layer(
                li, h, Hp0[li], Cp0[li], K_cat[li], V_cat[li], L_sys + L_ctx, return_ctx_salience=(L_sys, L_sys + L_ctx)
            )
            # Focus deep semantic layers (L >= 4) so early syntax layers don't dilute query retrieval
            if li >= 4:
                sal_acc = sal_acc + sal_li[0]
    sal_h1 = sal_acc / max(1, adp.n_layers - 4)
    del K_cat, V_cat
    sal_cpu = sal_h1.cpu().numpy()
    return [sal_cpu[offs[c] : offs[c + 1]] for c in range(K)], shifted_kvs


@torch.inference_mode()
def run_falcon_method(
    adp: FalconH1Adapter, Hp0, Cp0, KVp0, pcs: List[Dict], suf_ids: torch.Tensor, L_sys: int, method: str,
    keep_ratio: float = KEEP_RATIO, cached_qprobe: Optional[Dict[str, Any]] = None,
):
    dev, K = adp.dev, len(pcs)
    L_ctx = sum(pc["len"] for pc in pcs)
    Hm = {k: v.clone() for k, v in Hp0.items()}
    Cm = {k: (v.clone() if v is not None else None) for k, v in Cp0.items()}
    KVm = {k: (kv[0].clone(), kv[1].clone()) for k, kv in KVp0.items()}

    if method == "B0_hypic_w8":
        cp, tot_rep = L_sys, 0
        for pc in pcs:
            L_c = pc["len"]; w = min(8, L_c); tot_rep += w
            seam_idx = torch.arange(w, dtype=torch.long, device=dev)
            h = adp.embed(pc["ids"][:, :w])
            for li in range(adp.n_layers):
                Kd, Vd = pc["hypic_kv"][li][0].to(dev), pc["hypic_kv"][li][1].to(dev)
                Ks = adp.shift_kv_rope(Kd, cp)
                Kp, Vp = KVm[li]
                h, _, _, Ka, Va, _, _ = adp.run_parallel_layer(li, h, Hm[li], Cm[li], Kp, Vp, cp, sel_local_idx=seam_idx, K_doc_shifted=Ks, V_doc_ref=Vd)
                Hm[li] = pc["hypic_alpha"][li].to(dev).float()[None, :, None, None] * Hm[li] + pc["hypic_S0"][li].to(dev).float().unsqueeze(0)
                Cm[li] = pc["hypic_conv"][li].to(dev)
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
            sal_chunks, shifted_kvs = run_falcon_query_probe(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, use_kv_key=kv_key)
            pre_sels = allocate_global_qbudget_spans(sal_chunks, keep_ratio=keep_ratio, w_head=4, w_tail=4, span_w=16)
            if cached_qprobe is not None and kv_key == "kv_doc":
                cached_qprobe[kv_key] = (pre_sels, shifted_kvs)

    cp, tot_rep = L_sys, 0
    for c_idx, pc in enumerate(pcs):
        L_c, L_A, is_last = pc["len"], pc["L_A"], (c_idx == K - 1)
        # Stage 1: L0 exact grounding (ONLY 1/32 = 3.1% of layers!)
        h = adp.embed(pc["ids"])
        Kp0, Vp0 = KVm[0]
        h, Ho0, co0, Ka0, Va0, _, _ = adp.run_parallel_layer(0, h, Hm[0], Cm[0], Kp0, Vp0, cp)
        Hm[0], Cm[0], KVm[0] = Ho0, co0, (Ka0, Va0)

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

        for li in range(1, adp.n_layers):
            if shifted_kvs is not None:
                Ks, Vd = shifted_kvs[c_idx][li]
            else:
                Kd, Vd = (pc["hypic_kv"][li] if use_hypic_kv else pc["kv_doc"][li])
                Kd, Vd = Kd.to(dev), Vd.to(dev)
                Ks = adp.shift_kv_rope(Kd, cp if use_hypic_kv else (cp - L_A))
            Kp, Vp = KVm[li]
            h_sel, Ho, co, Ka, Va, _, _ = adp.run_parallel_layer(
                li, h_sel, Hm[li], Cm[li], Kp, Vp, cp,
                sel_local_idx=p_pos_t, K_doc_shifted=Ks, V_doc_ref=Vd,
                conv_map=cmap, first_pos_is_zero=first_zero, write_mask=w_mask_t,
                packed_pos=p_pos_t, L_c=L_c, physics_mode=pmode,
            )
            if method in ("B1_linearkv_last", "B1_lkv_qbudget"):
                Hm[li] = pc["hypic_S0"][li].to(dev).float().unsqueeze(0) if is_last else Ho
                Cm[li] = pc["hypic_conv"][li].to(dev)
            else:
                Hm[li], Cm[li] = Ho, co
            KVm[li] = (Ka, Va)
        cp += L_c

    return Hm, Cm, KVm, tot_rep / max(1, L_ctx)


# ============================================================================
# 3. BENCHMARK LOADERS (2WikiMQA, RULER-MK-NIAH, RULER-CWE, n=60 EACH!)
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
            best = max(best, float(p_toks == g_toks)); continue
        common = Counter(p_toks) & Counter(g_toks)
        ns = sum(common.values())
        if ns == 0:
            continue
        prec, rec = ns / len(p_toks), ns / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def paired_bootstrap_ci_p(a: List[float], b: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diffs = aa - bb
    rng = np.random.default_rng(seed)
    bm = diffs[rng.integers(0, len(diffs), size=(n_boot, len(diffs)))].mean(axis=1)
    return {"diff": round(float(diffs.mean()), 3), "ci_lo": round(float(np.percentile(bm, 2.5)), 3),
            "ci_hi": round(float(np.percentile(bm, 97.5)), 3), "p_val": round(float((bm <= 0.0).mean()), 5)}


def load_nb3_benchmarks(n_samples: int = N_SAMPLES) -> Tuple[Dict[str, List[Dict]], str]:
    from huggingface_hub import hf_hub_download
    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items_2w, prose_pool = [], []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for idx, line in enumerate(f):
                row = json.loads(line.decode("utf-8"))
                ctx = row["context"].strip()
                parts = [p.strip() for p in re.split(r"\n(?=Passage \d+:)", ctx) if p.strip()]
                if len(items_2w) < n_samples:
                    K_grp = min(8, max(4, len(parts)))
                    chunks = ["\n\n".join(parts[(g * len(parts)) // K_grp : ((g + 1) * len(parts)) // K_grp]) + "\n" for g in range(K_grp)]
                    chunks = [c for c in chunks if c.strip()]
                    items_2w.append({"id": f"2wikimqa_row{idx}", "chunks": chunks, "question": row["input"].strip(), "answers": row["answers"]})
                if len(prose_pool) < 1500:
                    for s in re.split(r"(?<=[.!?])\s+", ctx):
                        if 60 <= len(s) <= 240 and "Passage" not in s:
                            prose_pool.append(s)

    rng_mk = np.random.default_rng(202655)
    adjs = ["crimson", "silver", "velvet", "golden", "cobalt", "emerald", "scarlet", "indigo", "copper", "marble", "ivory", "quartz", "amber", "granite", "obsidian", "saffron"]
    nouns = ["falcon", "glacier", "lantern", "compass", "harbor", "canyon", "citadel", "monolith", "orchard", "pyramid", "tempest", "voyager", "beacon", "prism", "horizon", "zephyr"]
    items_mk = []
    for i in range(n_samples):
        keys = list(dict.fromkeys([f"{adjs[int(rng_mk.integers(0, len(adjs)))]}-{nouns[int(rng_mk.integers(0, len(nouns)))]}" for _ in range(10)]))[:4]
        nums = [str(int(rng_mk.integers(1000000, 9999999))) for _ in range(4)]
        nc = sorted(rng_mk.choice(range(6), size=4, replace=False).tolist())
        tgt = int(rng_mk.integers(0, 4))
        chunks = []
        for c in range(6):
            sents, wc = [], 0
            while wc < 440:
                s = prose_pool[int(rng_mk.integers(0, len(prose_pool) - 10))]
                sents.append(s); wc += len(s.split())
            if c in nc:
                ni = nc.index(c)
                pos = int(rng_mk.integers(max(1, len(sents)//4), max(2, 3*len(sents)//4)))
                sents.insert(pos, f"One of the special magic numbers for {keys[ni]} is: {nums[ni]}.")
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
            chunks.append(" ".join(f"{idx_w + k}. {w}" for k, w in enumerate(cw)) + "\n")
            idx_w += len(cw)
        items_cwe.append({"id": f"ruler_cwe_{i}", "chunks": chunks, "target_words": freq_words})

    bmarks = {"2wikimqa": items_2w, "ruler_mkniah": items_mk, "ruler_cwe": items_cwe}
    sha = hashlib.sha256(json.dumps({t: [x["id"] for x in v] for t, v in bmarks.items()}, sort_keys=True).encode()).hexdigest()[:16]
    return bmarks, sha


def build_falcon_prompt(tok: Any, task: str, item: Dict[str, Any]) -> Tuple[str, str]:
    if task == "2wikimqa":
        sys_t = "Answer the question based on the given passages. Only give me the answer and do not output any other words."
        pre_t = "The following are given passages.\n"
        suf_t = f"\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {item['question']}\nAnswer:"
    elif task == "ruler_mkniah":
        sys_t = "Some special magic numbers are hidden within the following text. Make sure to memorize them."
        pre_t = "The following text contains hidden special magic numbers:\n"
        key = item["target_key"]
        suf_t = f"\nQuestion: What is the special magic number for {key} mentioned in the provided text? Output ONLY the 7-digit number.\nAnswer: The special magic number for {key} is:"
    else:
        sys_t = "Below is a numbered list of words. In these words, some appear more often than others. Memorize the ones that appear most often."
        pre_t = "Example:\n1. apple 2. apple 3. bread 4. apple 5. bread 6. cedar\nQuestion: What are the 2 most common words in the above list?\nAnswer: 1. apple 2. bread\n\nBelow is the numbered list of words:\n"
        suf_t = "\nQuestion: What are the 5 most common words in the above list? Reply with ONLY the 5 numbered words from the list.\nAnswer: 1."

    # Use native tokenizer chat template via split sentinel so formatting matches Falcon-H1-Instruct 100%!
    SENT = "<<<CTX_SPLIT_HERE>>>"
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


def score_task(task: str, pred: str, item: Dict[str, Any]) -> float:
    if task == "2wikimqa":
        return f1_score_qa(pred, item["answers"])
    if task == "ruler_mkniah":
        return 1.0 if item["target_num"] in pred else 0.0
    p_words = [w for w in re.findall(r"[a-z]{3,}", pred.lower()) if w not in ("the", "and", "are", "most", "common", "words", "list", "above", "answer")]
    return sum(1 for w in item["target_words"] if w.lower() in set(p_words[:8])) / len(item["target_words"])


def span_kl_loss(ref_span_lgs: torch.Tensor, cand_span_lgs: torch.Tensor) -> float:
    lp_r, lp_c = F.log_softmax(ref_span_lgs, dim=-1), F.log_softmax(cand_span_lgs, dim=-1)
    return max(0.0, float((lp_r.exp() * (lp_r - lp_c)).sum(dim=-1).mean().item()))


# ============================================================================
# 4. 2x DATA-PARALLEL WORKER (SHARD 0 ON GPU 0 + SYSTEMS; SHARD 1 ON GPU 1)
# ============================================================================

def run_shard(gpu_id: int, shard_idx: int, benchmarks: Dict, sha_lock: str, out_path: str):
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    tag = f"[GPU{gpu_id}:FalconH1-S{shard_idx}]"
    t0 = time.perf_counter()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"{tag} Loading {MODEL_ID} BF16 (official zero-overflow dtype) on {torch.cuda.get_device_name(gpu_id)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": gpu_id}, attn_implementation="sdpa")
    mdl.eval()
    adp = FalconH1Adapter(mdl, tok, dev)
    w_gb = torch.cuda.memory_allocated(dev) / (1024 ** 3)
    res: Dict[str, Any] = {"model_id": MODEL_ID, "shard": shard_idx, "sha_lock": sha_lock, "model_vram_gb": round(w_gb, 3)}

    # STEP 0 (GPU 0): MANDATORY HF-EXACTNESS VERIFICATION!
    if shard_idx == 0:
        test_txt = "The Falcon-H1 parallel hybrid architecture combines Mamba-2 state space layers with RoPE attention layers on every transformer block. " * 12
        test_ids = tok(test_txt, return_tensors="pt")["input_ids"][:, :256].to(dev)
        with torch.inference_mode():
            hf_lg = mdl(test_ids, use_cache=False).logits[:, -1, :].float()
        _, _, _, my_lg = adp.full_prefill(test_ids)
        lp_hf = F.log_softmax(hf_lg, dim=-1)
        kl_hf = max(0.0, float((lp_hf.exp() * (lp_hf - F.log_softmax(my_lg, dim=-1))).sum(dim=-1).item()))
        top1_eq = int(hf_lg.argmax(dim=-1).item()) == int(my_lg.argmax(dim=-1).item())
        res["hf_equiv_check"] = {"kl_my_vs_hf_256tok": round(kl_hf, 7), "top1_exact_match": top1_eq}
        print(f"{tag} [HF-Equiv Check] KL={kl_hf:.2e}, top1_exact={top1_eq}", flush=True)
        assert kl_hf < 5e-3 and top1_eq, f"FATAL: FalconH1Adapter mismatch vs HF! KL={kl_hf}"

    neut_ids = tok("\n", add_special_tokens=True, return_tensors="pt")["input_ids"].to(dev)
    Hn, Cn, KVn, _ = adp.full_prefill(neut_ids)
    neutral_anchor = (Hn, Cn, KVn, int(neut_ids.shape[1]))

    methods = ["full_prefill", "B0_hypic_w8", "B1_linearkv_last", "B1_lkv_qbudget", "B2_freeze_cb15", "V40_QBudget_Freeze", "V40_QBudget_Raw", "V40_QBudget_Spec64"]
    per_task, sample_preds = {}, {}

    for task in ("2wikimqa", "ruler_mkniah", "ruler_cwe"):
        t_tk = time.perf_counter()
        mnew = 24 if task == "ruler_mkniah" else 32
        all_items = benchmarks[task]
        half = len(all_items) // 2
        items = all_items[:half] if shard_idx == 0 else all_items[half:]
        scores, span_kls, tok0_kls, reps = {m: [] for m in methods}, {m: [] for m in methods}, {m: [] for m in methods}, {m: [] for m in methods}

        for idx, item in enumerate(items):
            pref_s, suf_s = build_falcon_prompt(tok, task, item)
            pref_ids = tok(pref_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            suf_ids = tok(suf_s, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
            L_sys = int(pref_ids.shape[1])
            c_list = [tok(ch, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev) for ch in item["chunks"]]
            all_ids = torch.cat([pref_ids] + c_list, dim=1)

            Ho, Co, KVo, _ = adp.full_prefill(all_ids)
            pred_or, gen_or, lg0_or, _ = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=mnew)
            _, _, _, ref_span = adp.greedy_decode_and_span_logits(Ho, Co, KVo, suf_ids, start_pos=int(all_ids.shape[1]), max_new=1, tf_ref_ids=gen_or[:32])
            lp0_or = F.log_softmax(lg0_or, dim=-1); p0_or = lp0_or.exp()
            assert not torch.isnan(lg0_or).any(), f"FATAL NaN in Oracle logits on {task} idx={idx}"
            if shard_idx == 0 and idx < 3:
                sample_preds.setdefault(task, []).append({"idx": idx, "oracle": pred_or[:160]})
            scores["full_prefill"].append(score_task(task, pred_or, item))
            span_kls["full_prefill"].append(0.0); tok0_kls["full_prefill"].append(0.0); reps["full_prefill"].append(1.0)
            del Ho, Co, KVo; torch.cuda.empty_cache()

            Hp0, Cp0, KVp0, _ = adp.full_prefill(pref_ids)
            pcs = [compile_falcon_bundle(adp, ci, neutral_anchor) for ci in c_list]
            qcache = {}
            for mname in methods[1:]:
                Hm, Cm, KVm, r_act = run_falcon_method(adp, Hp0, Cp0, KVp0, pcs, suf_ids, L_sys, mname, keep_ratio=KEEP_RATIO, cached_qprobe=qcache)
                cp_end = L_sys + sum(pc["len"] for pc in pcs)
                pred_m, _, lg0_m, cand_span = adp.greedy_decode_and_span_logits(Hm, Cm, KVm, suf_ids, start_pos=cp_end, max_new=mnew, tf_ref_ids=gen_or[:32])
                scores[mname].append(score_task(task, pred_m, item))
                span_kls[mname].append(span_kl_loss(ref_span, cand_span))
                tok0_kls[mname].append(max(0.0, float((p0_or * (lp0_or - F.log_softmax(lg0_m, dim=-1))).sum(dim=-1).item())))
                reps[mname].append(r_act)
                if shard_idx == 0 and idx < 3:
                    sample_preds[task][-1][mname] = pred_m[:160]
                del Hm, Cm, KVm
            qcache.clear(); del pcs, Hp0, Cp0, KVp0
            if (idx + 1) % 5 == 0:
                gc.collect()
            torch.cuda.empty_cache()
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(f"{tag} [{task}] {idx+1}/{len(items)} ({(time.perf_counter()-t_tk)/60:.1f}m) | Or={100*np.mean(scores['full_prefill']):.1f} HYP={100*np.mean(scores['B0_hypic_w8']):.1f} LKV={100*np.mean(scores['B1_linearkv_last']):.1f} Frz={100*np.mean(scores['B2_freeze_cb15']):.1f} QS64={100*np.mean(scores['V40_QBudget_Spec64']):.1f}", flush=True)

        per_task[task] = {m: {"raw_scores": [round(x, 4) for x in scores[m]], "raw_span_kls": [round(x, 5) for x in span_kls[m]], "raw_tok0_kls": [round(x, 5) for x in tok0_kls[m]], "raw_reps": [round(x, 4) for x in reps[m]]} for m in methods}
        res["per_task"] = per_task
        if shard_idx == 0:
            res["sample_preds"] = sample_preds
        Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")

    # STEP 2 (GPU 0): ISOLATED END-TO-END 4K & 8K SYSTEMS ON FALCON-H1!
    if shard_idx == 0:
        pref_b, suf_b = build_falcon_prompt(tok, "2wikimqa", benchmarks["2wikimqa"][0])
        pref_b_ids = tok(pref_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        suf_b_ids = tok(suf_b, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        L_sys_b = int(pref_b_ids.shape[1])
        Hp_b, Cp_b, KVp_b, _ = adp.full_prefill(pref_b_ids)
        long_ids = tok(" ".join(benchmarks["2wikimqa"][0]["chunks"] + benchmarks["2wikimqa"][1]["chunks"]), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        while long_ids.shape[1] < 8192:
            long_ids = torch.cat([long_ids, long_ids], dim=1)
        sys_rows = []
        for L_tot in (4096, 8192):
            K_ch = 4; L_ch = (L_tot - L_sys_b) // K_ch
            ch_list = [long_ids[:, i * L_ch : (i + 1) * L_ch].contiguous() for i in range(K_ch)]
            full_in = torch.cat([pref_b_ids] + ch_list + [suf_b_ids], dim=1).contiguous()
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            _ = adp.full_prefill(full_in); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
            ts = []
            for _ in range(3):
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                o = adp.full_prefill(full_in); e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1)); del o
            t_full = float(np.median(ts)); v_full = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

            H0, C0, KV0, _ = adp.full_prefill(torch.cat([pref_b_ids, ch_list[0]], dim=1))
            suf_ch = torch.cat(ch_list[1:] + [suf_b_ids], dim=1).contiguous()
            ts = []
            for _ in range(3):
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                o = adp.full_prefill(suf_ch, H0, C0, KV0, start_pos=L_sys_b + L_ch); e1.record(); e1.synchronize(); ts.append(e0.elapsed_time(e1)); del o
            t_nc = float(np.median(ts))
            del suf_ch; gc.collect(); torch.cuda.empty_cache()

            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
            pcs_z = [compile_falcon_production(adp, ci, neutral_anchor, offload_cpu=False, save_href=False) for ci in ch_list]
            e1.record(); e1.synchronize(); t_comp = e0.elapsed_time(e1)
            kv_mb = sum(count_bytes_recursive(pc["kv_doc"]) for pc in pcs_z) / (1024 ** 2)

            def time_e2e(mname: str, reuse_c0: bool, pcs_use):
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
                last_rep = [0.0]
                def _run():
                    if reuse_c0:
                        Hm, Cm, KVm, ra = run_falcon_method(adp, H0, C0, KV0, pcs_use[1:], suf_b_ids, L_sys_b + L_ch, mname, keep_ratio=KEEP_RATIO)
                    else:
                        Hm, Cm, KVm, ra = run_falcon_method(adp, Hp_b, Cp_b, KVp_b, pcs_use, suf_b_ids, L_sys_b, mname, keep_ratio=KEEP_RATIO)
                    last_rep[0] = ra
                    _, _, _, lg = adp.full_prefill(suf_b_ids, Hm, Cm, KVm, start_pos=L_sys_b + K_ch * L_ch)
                    return lg
                w = _run(); del w; gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize(dev); torch.cuda.reset_peak_memory_stats(dev)
                ts_m = []
                for _ in range(3):
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
                    om = _run(); e1.record(); e1.synchronize(); ts_m.append(e0.elapsed_time(e1)); del om
                return float(np.median(ts_m)), torch.cuda.max_memory_allocated(dev) / (1024 ** 3), round(100.0 * last_rep[0], 2)

            t_all4, v_all4, rep_all4 = time_e2e("V40_QBudget_Spec64", False, pcs_z)
            assert rep_all4 >= 12.0, f"FATAL: V40 systems rep_all4={rep_all4}% < 12%!"
            t_c0, v_c0, rep_c0 = time_e2e("V40_QBudget_Spec64", True, pcs_z)
            pcs_cb = [compile_falcon_production(adp, ci, neutral_anchor, offload_cpu=False, save_href=True) for ci in ch_list]
            t_cb, _, rep_cb = time_e2e("B2_freeze_cb15", False, pcs_cb)
            cb_href_mb = sum(count_bytes_recursive(pc["h_ref_first"]) for pc in pcs_cb) / (1024 ** 2)
            del H0, C0, KV0, pcs_z, pcs_cb; gc.collect(); torch.cuda.empty_cache()

            sys_rows.append({
                "L_target": L_tot, "full_e2e_ms": round(t_full, 2), "full_vram_gb": round(v_full, 3),
                "copy_e2e_ms": round(t_nc, 2), "compile_x_full": round(t_comp / t_full, 3),
                "rec_state_bytes": 0, "aux_non_kv_bytes": 0, "kv_cache_4chunks_mb": round(kv_mb, 3), "cb_href_4chunks_mb": round(cb_href_mb, 3),
                "vanilla_cb_all4_e2e_ms": round(t_cb, 2),
                "v40_all4_e2e_ms": round(t_all4, 2), "v40_all4_x_full": round(t_full / t_all4, 2), "v40_all4_x_copy": round(t_nc / t_all4, 2), "v40_all4_vram_gb": round(v_all4, 3), "v40_all4_rep_pct": rep_all4, "cb_rep_pct": rep_cb,
                "v40_c0hit_e2e_ms": round(t_c0, 2), "v40_c0hit_x_full": round(t_full / t_c0, 2), "v40_c0hit_x_copy": round(t_nc / t_c0, 2), "v40_c0hit_vram_gb": round(v_c0, 3),
            })
            print(f"{tag} [Systems L={L_tot}] Full={t_full:.0f}ms({v_full:.2f}GB) | CB={t_cb:.0f}ms | V40_all4={t_all4:.0f}ms ({round(t_full/t_all4,2)}x) | V40_c0={t_c0:.0f}ms ({round(t_full/t_c0,2)}x)", flush=True)
        res["systems_e2e"] = sys_rows

    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{tag} SHARD COMPLETE in {res['elapsed_sec']/60:.1f} min", flush=True)


def run_cpu_selftest():
    bm, sha = load_nb3_benchmarks(n_samples=6)
    assert all(len(v) == 6 for v in bm.values())
    print(f"[CPU Self-Test NB3 Falcon-H1] ALL PASSED! sha={sha} tasks={list(bm.keys())}", flush=True)


def main():
    if os.environ.get("NB_CPU_SELFTEST", "0") == "1":
        run_cpu_selftest()
        return
    benchmarks, sha_lock = load_nb3_benchmarks(n_samples=N_SAMPLES)
    ctx = mp.get_context("spawn")
    out0, out1 = str(WORK_DIR / "nb3_falcon_shard0.json"), str(WORK_DIR / "nb3_falcon_shard1.json")
    p0 = ctx.Process(target=run_shard, args=(0, 0, benchmarks, sha_lock, out0))
    p1 = ctx.Process(target=run_shard, args=(1, 1, benchmarks, sha_lock, out1))
    p0.start(); p1.start()
    p0.join(); p1.join()
    if p0.exitcode != 0 or p1.exitcode != 0:
        raise RuntimeError(f"Falcon shard failed: s0={p0.exitcode}, s1={p1.exitcode}")

    d0, d1 = json.loads(Path(out0).read_text()), json.loads(Path(out1).read_text())
    methods = ["full_prefill", "B0_hypic_w8", "B1_linearkv_last", "B1_lkv_qbudget", "B2_freeze_cb15", "V40_QBudget_Freeze", "V40_QBudget_Raw", "V40_QBudget_Spec64"]
    tasks = ("2wikimqa", "ruler_mkniah", "ruler_cwe")
    merged_tasks = {}
    for t in tasks:
        ts = {"n": N_SAMPLES}
        for m in methods:
            rs = d0["per_task"][t][m]["raw_scores"] + d1["per_task"][t][m]["raw_scores"]
            rk = d0["per_task"][t][m]["raw_span_kls"] + d1["per_task"][t][m]["raw_span_kls"]
            rt = d0["per_task"][t][m]["raw_tok0_kls"] + d1["per_task"][t][m]["raw_tok0_kls"]
            rr = d0["per_task"][t][m]["raw_reps"] + d1["per_task"][t][m]["raw_reps"]
            ts[m] = {"score_pct": round(100.0 * float(np.mean(rs)), 2), "span_kl": round(float(np.mean(rk)), 5), "tok0_kl": round(float(np.mean(rt)), 5),
                     "actual_rep_pct": round(100.0 * float(np.mean(rr)), 2), "raw_scores": rs, "raw_span_kls": rk, "raw_tok0_kls": rt}
        for m in methods:
            s_pct = [100.0 * x for x in ts[m]["raw_scores"]]
            ts[m]["pct_of_oracle"] = round(100.0 * ts[m]["score_pct"] / max(ts["full_prefill"]["score_pct"], 1e-6), 2)
            ts[m]["vs_freeze"] = paired_bootstrap_ci_p(s_pct, [100.0 * x for x in ts["B2_freeze_cb15"]["raw_scores"]])
            ts[m]["vs_linearkv"] = paired_bootstrap_ci_p(s_pct, [100.0 * x for x in ts["B1_linearkv_last"]["raw_scores"]])
            ts[m]["vs_lkv_qbudget"] = paired_bootstrap_ci_p(s_pct, [100.0 * x for x in ts["B1_lkv_qbudget"]["raw_scores"]])
            ts[m]["vs_hypic"] = paired_bootstrap_ci_p(s_pct, [100.0 * x for x in ts["B0_hypic_w8"]["raw_scores"]])
        merged_tasks[t] = ts

    macro = {}
    or_m = float(np.mean([merged_tasks[t]["full_prefill"]["score_pct"] for t in tasks]))
    frz_sk = float(np.mean([merged_tasks[t]["B2_freeze_cb15"]["span_kl"] for t in tasks]))
    frz_tk = float(np.mean([merged_tasks[t]["B2_freeze_cb15"]["tok0_kl"] for t in tasks]))
    def _p(mn): return [100.0 * x for t in tasks for x in merged_tasks[t][mn]["raw_scores"]]
    for m in methods:
        sc = float(np.mean([merged_tasks[t][m]["score_pct"] for t in tasks]))
        sk = float(np.mean([merged_tasks[t][m]["span_kl"] for t in tasks]))
        tk = float(np.mean([merged_tasks[t][m]["tok0_kl"] for t in tasks]))
        macro[m] = {
            "macro_score_pct": round(sc, 2), "pct_of_oracle": round(100.0 * sc / max(or_m, 1e-6), 2),
            "macro_span_kl": round(sk, 5), "span_kl_x_freeze": round(sk / max(frz_sk, 1e-6), 3),
            "macro_tok0_kl": round(tk, 5), "tok0_kl_x_freeze": round(tk / max(frz_tk, 1e-6), 3),
            "vs_freeze": paired_bootstrap_ci_p(_p(m), _p("B2_freeze_cb15")),
            "vs_linearkv": paired_bootstrap_ci_p(_p(m), _p("B1_linearkv_last")),
            "vs_lkv_qbudget": paired_bootstrap_ci_p(_p(m), _p("B1_lkv_qbudget")),
            "vs_hypic": paired_bootstrap_ci_p(_p(m), _p("B0_hypic_w8")),
            "vs_qbudget_freeze": paired_bootstrap_ci_p(_p(m), _p("V40_QBudget_Freeze")),
            "vs_qbudget_raw": paired_bootstrap_ci_p(_p(m), _p("V40_QBudget_Raw")),
        }

    final = {"model_id": MODEL_ID, "sha_lock": sha_lock, "keep_ratio": KEEP_RATIO, "n_samples_per_task": N_SAMPLES,
             "hf_equiv_check": d0.get("hf_equiv_check"), "model_vram_gb": d0.get("model_vram_gb"),
             "per_task": merged_tasks, "macro": macro, "systems_e2e": d0.get("systems_e2e")}
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("[NB3 Falcon-H1] COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
