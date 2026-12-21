#!/usr/bin/env python3
"""R5B — Cross-Architecture Contrast (`Qwen3.5-4B` Partial-RoPE GDN) & Official LongBench Real-Doc r-Sweep (2xT4 Parallel).
GPU 0: Qwen/Qwen3.5-4B (Partial-RoPE rotary_dim=64 + NoPE-192, head_dim=256, Gated DeltaNet)
       on `long_exact_2.7k` (n=24) & `long_exact_4k` (n=28): Read-Only vs CoW across r in {0.15, 0.20, 0.25, 0.30}!
       Proves empirically whether Hybrid NoPE Sparse-KV Manifold Co-Drift is specific to NoPE vs Partial-RoPE GDN.
GPU 1: ibm-granite/granite-4.0-h-micro (NoPE, head_dim=64)
       on 40 REAL Official `THUDM/LongBench` multi-doc QA prompts (`2wikimqa` n=20 + `hotpotqa` n=20, unaligned needles!):
       Full Dense vs Read-Only r=0.15 vs CoW r in {0.15, 0.20, 0.25, 0.30} vs Stratified-256 CoW vs Adaptive Depth-Monitor!
"""
from __future__ import annotations

import inspect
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB_CPU_SELFTEST") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

OUT_JSON = Path("/kaggle/working/r5b_qwen35_gdn_and_longbench_results.json")

_TRIL_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}


def _get_tril(dev: torch.device, cs: int, diag: int = 0) -> torch.Tensor:
    k = (str(dev), cs, diag)
    if k not in _TRIL_CACHE:
        _TRIL_CACHE[k] = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=dev), diagonal=diag)
    return _TRIL_CACHE[k]


def mamba2_ssd_chunkwise_exact(x, B_in, C_in, dt, A, D_skip, H_in=None, write_mask=None, chunk_size: int = 64):
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev, orig_dtype = x.device, x.dtype
    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))
    dA = (dt_eff * A.float().view(1, 1, H)).clamp(min=-60.0, max=0.0)
    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys = []
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur = mamba2_ssd_chunkwise_exact(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size,
            )
            ys.append(yb)
        return torch.cat(ys, dim=1), S_cur
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        x_p, B_p, C_p = F.pad(x, (0, 0, 0, 0, 0, pad)), F.pad(B_in, (0, 0, 0, 0, 0, pad)), F.pad(C_in, (0, 0, 0, 0, 0, pad))
        dt_p, dA_p = F.pad(dt_eff, (0, 0, 0, pad)), F.pad(dA, (0, 0, 0, pad))
    else:
        x_p, B_p, C_p, dt_p, dA_p = x, B_in, C_in, dt_eff, dA
    nc = (L + pad) // chunk_size
    B_h = B_p.repeat_interleave(H // G, dim=2) if G != H else B_p
    C_h = C_p.repeat_interleave(H // G, dim=2) if G != H else C_p
    x_dt = (x_p.float() * dt_p.unsqueeze(-1)).view(Bsz, nc, chunk_size, H, P).permute(0, 1, 3, 2, 4)
    B_c = B_h.float().view(Bsz, nc, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    C_c = C_h.float().view(Bsz, nc, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    dA_c = dA_p.view(Bsz, nc, chunk_size, H).permute(0, 1, 3, 2)
    dA_cs = dA_c.cumsum(dim=-1)
    tril = _get_tril(dev, chunk_size, 0)
    L_mat = torch.where(tril, torch.exp((dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)).clamp(min=-60.0, max=0.0)), torch.zeros_like(dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)))
    Y_diag = torch.matmul(torch.matmul(C_c, B_c.transpose(-1, -2)) * L_mat, x_dt)
    decay_to_end = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(min=-60.0, max=0.0))
    chunk_states = torch.matmul(x_dt.transpose(-1, -2), B_c * decay_to_end.unsqueeze(-1))
    chunk_decay = torch.exp(dA_cs[..., -1].clamp(min=-60.0, max=0.0))
    decay_from_start = torch.exp(dA_cs.clamp(min=-60.0, max=0.0))
    S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Y_off = []
    for ci in range(nc):
        Y_off.append(torch.matmul(C_c[:, ci] * decay_from_start[:, ci].unsqueeze(-1), S_cur.transpose(-1, -2)))
        S_cur = chunk_decay[:, ci, :, None, None] * S_cur + chunk_states[:, ci]
    Y_all = (Y_diag + torch.stack(Y_off, dim=1)).permute(0, 1, 3, 2, 4).reshape(Bsz, nc * chunk_size, H, P)[:, :L]
    return (Y_all + x.float() * D_skip.float().view(1, 1, H, 1)).to(orig_dtype), S_cur


def gdn_wy_chunkwise_exact(q_in, k_in, v_in, g_in, beta_in, H_in=None, write_mask=None, chunk_size: int = 64):
    """Bit-exact match to zerostate_v1_fused.py GDN preroll freeze (BOTH g=0 and beta=0 on preroll!)."""
    Bsz, L, H, D = q_in.shape
    dev, orig_dtype = q_in.device, q_in.dtype
    q = F.normalize(q_in.float(), p=2, dim=-1, eps=1e-6) * (D ** -0.5)
    k = F.normalize(k_in.float(), p=2, dim=-1, eps=1e-6)
    v = v_in.float()
    g = g_in.float().clamp(min=-60.0, max=0.0)
    beta = beta_in.float()
    if write_mask is not None:
        wm = write_mask.float().unsqueeze(-1)
        g = g * wm
        beta = beta * wm
    if L > 512:
        S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        os_blk = []
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            ob, S_cur = gdn_wy_chunkwise_exact(
                q_in[:, s0:e0], k_in[:, s0:e0], v_in[:, s0:e0], g_in[:, s0:e0], beta_in[:, s0:e0],
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size,
            )
            os_blk.append(ob)
        return torch.cat(os_blk, dim=1), S_cur
    pad = (chunk_size - (L % chunk_size)) % chunk_size
    if pad > 0:
        q_p, k_p, v_p = F.pad(q, (0, 0, 0, 0, 0, pad)), F.pad(k, (0, 0, 0, 0, 0, pad)), F.pad(v, (0, 0, 0, 0, 0, pad))
        g_p, b_p = F.pad(g, (0, 0, 0, pad)), F.pad(beta, (0, 0, 0, pad))
    else:
        q_p, k_p, v_p, g_p, b_p = q, k, v, g, beta
    nc = (L + pad) // chunk_size
    q_c = q_p.view(Bsz, nc, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    k_c = k_p.view(Bsz, nc, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    v_c = v_p.view(Bsz, nc, chunk_size, H, D).permute(0, 1, 3, 2, 4)
    g_c = g_p.view(Bsz, nc, chunk_size, H).permute(0, 1, 3, 2)
    b_c = b_p.view(Bsz, nc, chunk_size, H).permute(0, 1, 3, 2)
    g_cs = g_c.cumsum(dim=-1)
    tril_s = _get_tril(dev, chunk_size, -1)
    tril_i = _get_tril(dev, chunk_size, 0)
    eye_c = torch.eye(chunk_size, dtype=torch.float32, device=dev)
    diff = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
    G_s = torch.where(tril_s, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))
    G_i = torch.where(tril_i, torch.exp(diff.clamp(min=-60.0, max=0.0)), torch.zeros_like(diff))
    A_sys = eye_c + (b_c.unsqueeze(-1) * G_s * torch.matmul(k_c, k_c.transpose(-1, -2)))
    rhs_u = b_c.unsqueeze(-1) * v_c
    rhs_w = (b_c * torch.exp(g_cs.clamp(min=-60.0, max=0.0))).unsqueeze(-1) * k_c
    sol_uw = torch.linalg.solve_triangular(A_sys, torch.cat([rhs_u, rhs_w], dim=-1), upper=False, unitriangular=True)
    u_c, w_c = sol_uw[..., :D], sol_uw[..., D:]
    QK_G = torch.matmul(q_c, k_c.transpose(-1, -2)) * G_i
    exp_g_cs = torch.exp(g_cs.clamp(min=-60.0, max=0.0))
    exp_g_end = torch.exp(g_cs[..., -1].clamp(min=-60.0, max=0.0))
    k_dec = k_c * torch.exp((g_cs[..., -1:] - g_cs).clamp(min=-60.0, max=0.0)).unsqueeze(-1)
    S_cur = torch.zeros((Bsz, H, D, D), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    o_list = []
    for ci in range(nc):
        v_new = u_c[:, ci] - torch.matmul(w_c[:, ci], S_cur)
        o_list.append(torch.matmul(QK_G[:, ci], v_new) + torch.matmul(q_c[:, ci] * exp_g_cs[:, ci].unsqueeze(-1), S_cur))
        S_cur = exp_g_end[:, ci, :, None, None] * S_cur + torch.matmul(k_dec[:, ci].transpose(-1, -2), v_new)
    o_all = torch.stack(o_list, dim=1).permute(0, 1, 3, 2, 4).reshape(Bsz, nc * chunk_size, H, D)[:, :L]
    return o_all.to(orig_dtype), S_cur


def build_preroll_packed_schedule(sel_pos: Sequence[int], L_chunk: int, k_conv: int = 4):
    sel_set = {int(p) for p in sel_pos if 0 <= int(p) < int(L_chunk)}
    if not sel_set:
        return [], [], (0, [])
    pad_w = max(0, int(k_conv) - 1)
    sorted_p = sorted(sel_set)
    spans: List[Tuple[int, int]] = []
    s0 = e0 = sorted_p[0]
    for t in sorted_p[1:]:
        if t <= e0 + pad_w + 1:
            e0 = t
        else:
            spans.append((s0, e0))
            s0 = e0 = t
    spans.append((s0, e0))
    packed_pos, write_mask, dst_idx = [], [], []
    cur_pad, prev_end = pad_w, 0
    for si, (ps, pe) in enumerate(spans):
        if si > 0:
            cur_pad += pad_w
        pre_s = max(prev_end, ps - pad_w)
        for p in range(pre_s, pe + 1):
            packed_pos.append(p)
            write_mask.append(1.0 if p in sel_set else 0.0)
            dst_idx.append(cur_pad)
            cur_pad += 1
        prev_end = pe + 1
    assert len(packed_pos) == len(set(packed_pos))
    return packed_pos, write_mask, (cur_pad, dst_idx)


def score_exact_kv_blocks_pool(q_b: torch.Tensor, k_pre: torch.Tensor, n_rep: int, scale: float, block_size: int = 16, exclude_sink_blocks: int = 1) -> torch.Tensor:
    q = q_b[0] if q_b.ndim == 4 else q_b
    H_q, L_q, hd = q.shape
    H_kv = H_q // int(n_rep)
    n_blks = int(k_pre.shape[0]) // int(block_size)
    if n_blks <= exclude_sink_blocks:
        return torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    s_tok = exclude_sink_blocks * block_size
    k_eff = k_pre[s_tok : n_blks * block_size].float()
    q_g = q.float().reshape(H_kv, int(n_rep), L_q, hd)
    logits = torch.einsum("hrqd,khd->hrqk", q_g, k_eff) * float(scale)
    p_tok = torch.softmax(logits, dim=-1).view(H_kv, int(n_rep), L_q, n_blks - exclude_sink_blocks, block_size)
    p_qmax = p_tok.amax(dim=-1).amax(dim=2).reshape(-1, n_blks - exclude_sink_blocks)
    sm, sx = p_qmax.mean(0), p_qmax.amax(0)
    sc_eff = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out = torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    out[exclude_sink_blocks:] = sc_eff
    return out


def top5_depth_signal(sc_np: np.ndarray) -> float:
    n = len(sc_np)
    if n <= 2:
        return 0.0
    eff = np.maximum(sc_np[1:].astype(np.float64), 0.0)
    idx = np.arange(1, n, dtype=np.float64) / max(1.0, float(n - 1))
    top_idxs = np.argsort(-eff)[: min(5, len(eff))]
    return float(np.mean(idx[top_idxs]))


def select_blocks(sc_np: np.ndarray, c_len: int, keep_ratio: float = 0.15, w_head: int = 32, w_tail: int = 4, stratified: bool = False, window_blks: int = 16) -> List[int]:
    B_tot = max(1, min(c_len, int(round(float(keep_ratio) * c_len))))
    u = np.zeros(c_len, dtype=bool)
    wh = min(int(w_head), max(4, B_tot // 8), c_len)
    wt = min(int(w_tail), max(0, c_len - wh))
    if wh > 0:
        u[:wh] = True
    if wt > 0:
        u[c_len - wt :] = True
    n_b = (c_len + 15) // 16
    rem = max(0, B_tot - int(u.sum()))

    def _fill(b: int):
        nonlocal rem
        if rem <= 0 or b < 0 or b >= n_b:
            return
        s0, e0 = b * 16, min(c_len, (b + 1) * 16)
        unsel = np.nonzero(~u[s0:e0])[0]
        if len(unsel) == 0:
            return
        take = unsel[:rem]
        u[s0 + take] = True
        rem -= len(take)

    if stratified:
        for ws in range(0, n_b, window_blks):
            we = min(n_b, ws + window_blks)
            cands = list(range(ws, we))
            if ws == 0 and len(cands) > 2:
                cands = cands[2:]
            _fill(max(cands, key=lambda bb: (float(sc_np[min(len(sc_np) - 1, bb)]), -bb)))

    for b in sorted(range(n_b), key=lambda bb: (-float(sc_np[min(len(sc_np) - 1, bb)]), bb)):
        if rem <= 0:
            break
        _fill(b)
        if b + 1 < n_b and rem > 0:
            _fill(b + 1)
    return np.nonzero(u)[0].tolist()


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, golds: Sequence[str]) -> float:
    best = 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        if not p_toks or not g_toks:
            best = max(best, float(p_toks == g_toks))
            continue
        common = Counter(p_toks) & Counter(g_toks)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        prec = num_same / len(p_toks)
        rec = num_same / len(g_toks)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def load_longbench_data():
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    passages, qa_items = [], []
    with zipfile.ZipFile(zpath, "r") as zf:
        for tname in ("2wikimqa", "hotpotqa"):
            rows_t = []
            with zf.open(f"data/{tname}.jsonl") as f:
                for line in f:
                    row = json.loads(line.decode("utf-8"))
                    if tname == "2wikimqa" and len(passages) < 36:
                        for p in row["context"].split("\n\n"):
                            if len(p.split()) >= 120:
                                passages.append(p.strip())
                            if len(passages) >= 36:
                                break
                    if len(rows_t) < 20:
                        # Keep real context trimmed cleanly to <= 2,400 words (~3,200 tok) if longer, preferring naturally <= 3,200 tok items!
                        if len(row["context"].split()) <= 2600:
                            rows_t.append({
                                "task": tname,
                                "context": row["context"].strip(),
                                "question": row["input"].strip(),
                                "answers": list(row["answers"]),
                            })
            qa_items.extend(rows_t)
    return passages, qa_items


@torch.inference_mode()
def run_qwen35_worker(gpu_id: int, passages: List[str], out_q: mp.Queue):
    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.activations import ACT2FN

    model_id = "Qwen/Qwen3.5-4B"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa", trust_remote_code=True
    )
    mdl.eval()
    lm, cfg = mdl.model.language_model, mdl.config.text_config
    layers = list(lm.layers)
    n_layers = len(layers)
    rec_layers = [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]
    attn_layers = [i for i, t in enumerate(cfg.layer_types) if t != "linear_attention"]
    rec_set, first_attn = set(rec_layers), attn_layers[0]
    first_deep_attn = next(i for i in attn_layers if i > first_attn)
    m0 = layers[rec_layers[0]].linear_attn
    k_conv = int(m0.conv_kernel_size)
    n_ah, n_kvh = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(layers[first_attn].self_attn, "head_dim", cfg.hidden_size // n_ah))
    n_rep = n_ah // n_kvh
    sc_attn = float(getattr(layers[first_attn].self_attn, "scaling", None) or (hd ** -0.5))

    def _rope_cs(x_ref: torch.Tensor, pos_1d: torch.Tensor):
        pos_2d = pos_1d.view(1, -1).contiguous()
        return lm.rotary_emb(x_ref[:, :1, :1, :1], pos_2d.unsqueeze(0).expand(3, 1, -1).contiguous())

    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = cos.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        sin = sin.unsqueeze(1).to(device=x.device, dtype=x.dtype)
        rdim = cos.shape[-1]
        xr = x[..., :rdim]
        half = rdim // 2
        out = xr * cos + torch.cat((-xr[..., half:], xr[..., :half]), dim=-1) * sin
        return torch.cat([out, x[..., rdim:]], dim=-1) if rdim < x.shape[-1] else out

    def _gdn_norm(m, core_out, z):
        if not hasattr(m, "_rd_nz"):
            m._rd_nz = len(inspect.signature(m.norm.forward).parameters) >= 2
        return m.norm(core_out, z) if m._rd_nz else (m.norm(core_out) * F.silu(z))

    def _rec(li, h, H_in, c_prev, cmap=None, first_zero=True, wmask=None):
        layer = layers[li]
        m = layer.linear_attn
        Bsz, L, _ = h.shape
        res = h
        xn = layer.input_layernorm(h)
        mqkv = m.in_proj_qkv(xn).transpose(1, 2)
        z = m.in_proj_z(xn).reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        beta = m.in_proj_b(xn).float().sigmoid()
        g = -m.A_log.float().exp() * F.softplus(m.in_proj_a(xn).float() + m.dt_bias.float())
        pw = k_conv - 1
        w_dt = m.conv1d.weight.dtype
        if cmap is not None:
            Lp, dst = cmap
            buf = torch.zeros((Bsz, m.conv_dim, Lp), dtype=w_dt, device=dev)
            if c_prev is not None and first_zero:
                buf[:, :, :pw] = c_prev[:, :, -pw:].to(w_dt)
            buf[:, :, dst] = mqkv.to(w_dt)
            co = F.conv1d(buf, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)[:, :, dst - pw]
            nc = (mqkv[:, :, -pw:] if mqkv.shape[-1] >= pw else F.pad(mqkv, (pw - mqkv.shape[-1], 0))).detach().contiguous().clone()
        elif c_prev is not None:
            cin = torch.cat([c_prev[:, :, -pw:].to(w_dt), mqkv.to(w_dt)], dim=-1)
            co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
            nc = cin[:, :, -pw:].detach().contiguous().clone()
        else:
            cin = mqkv.to(w_dt)
            co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=pw, groups=m.conv_dim)[:, :, :L]
            nc = (cin[:, :, -pw:] if cin.shape[-1] >= pw else F.pad(cin, (pw - cin.shape[-1], 0))).detach().contiguous().clone()
        ca = ACT2FN[m.activation](co).to(xn.dtype).transpose(1, 2)
        qs, ks, vs = torch.split(ca, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        G_rep = m.num_v_heads // m.num_k_heads
        q_hv = qs.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        k_hv = ks.reshape(Bsz, L, m.num_k_heads, m.head_k_dim).repeat_interleave(G_rep, dim=2)
        v_hv = vs.reshape(Bsz, L, m.num_v_heads, m.head_v_dim)
        core_out, Ho = gdn_wy_chunkwise_exact(q_hv, k_hv, v_hv, g, beta, H_in=H_in, write_mask=wmask)
        normed = _gdn_norm(m, core_out.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(core_out.shape)
        h_a = res + m.out_proj(normed.reshape(Bsz, L, -1))
        return h_a + layer.mlp(layer.post_attention_layernorm(h_a)), Ho, nc

    def _attn(li, h, pos_1d: torch.Tensor, k_pre=None, v_pre=None, append_self=True, sparse_q_pos=None, overwrite_pay=False, wmask=None, return_q=False, return_drift=False):
        layer = layers[li]
        a = layer.self_attn
        Bsz, L, _ = h.shape
        res = h
        xn = layer.input_layernorm(h)
        qp = a.q_proj(xn)
        if qp.shape[-1] == 2 * n_ah * hd:
            q_raw, gate = torch.chunk(qp.view(Bsz, L, n_ah, 2 * hd), 2, dim=-1)
            gate = gate.reshape(Bsz, L, n_ah * hd)
        else:
            q_raw, gate = qp.view(Bsz, L, n_ah, hd), None
        if getattr(a, "q_norm", None) is not None:
            q_raw = a.q_norm(q_raw)
        q_b = q_raw.transpose(1, 2)
        cos, sin = _rope_cs(q_b, pos_1d)
        q_b = _apply_rope(q_b, cos, sin)

        if append_self or overwrite_pay:
            k_raw = a.k_proj(xn).view(Bsz, L, n_kvh, hd)
            if getattr(a, "k_norm", None) is not None:
                k_raw = a.k_norm(k_raw)
            k_b = _apply_rope(k_raw.transpose(1, 2), cos, sin)
            v_b = a.v_proj(xn).view(Bsz, L, n_kvh, hd).transpose(1, 2)
        else:
            k_b = v_b = None

        drift_info = None
        if overwrite_pay and sparse_q_pos is not None:
            Ka, Va = k_pre.clone(), v_pre.clone()
            pay = (wmask[0] > 0.5) if wmask is not None else torch.ones((L,), dtype=torch.bool, device=dev)
            p_pos = sparse_q_pos[pay]
            k_new = k_b[:, :, pay, :]
            if return_drift and p_pos.numel() > 0:
                k_old = k_pre[:, :, p_pos, :].float()
                kn_f = k_new.float()
                cos_all = float((1.0 - F.cosine_similarity(kn_f, k_old, dim=-1)).mean().item())
                cos_nope = float((1.0 - F.cosine_similarity(kn_f[..., 64:], k_old[..., 64:], dim=-1)).mean().item())
                cos_rope = float((1.0 - F.cosine_similarity(kn_f[..., :64], k_old[..., :64], dim=-1)).mean().item())
                drift_info = {"k_cos_drift_all": round(cos_all, 5), "k_cos_drift_nope": round(cos_nope, 5), "k_cos_drift_rope": round(cos_rope, 5)}
            Ka[:, :, p_pos, :] = k_new
            Va[:, :, p_pos, :] = v_b[:, :, pay, :]
        elif append_self:
            Ka = torch.cat([k_pre, k_b], 2) if (k_pre is not None and k_pre.shape[2] > 0) else k_b
            Va = torch.cat([v_pre, v_b], 2) if (v_pre is not None and v_pre.shape[2] > 0) else v_b
        else:
            Ka, Va = k_pre, v_pre

        Kpe, Vpe = Ka.repeat_interleave(n_rep, 1), Va.repeat_interleave(n_rep, 1)
        if sparse_q_pos is not None:
            am = torch.arange(Ka.shape[2], device=dev).unsqueeze(0) <= sparse_q_pos.unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_b.dtype)
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc_attn)
        elif k_pre is None or k_pre.shape[2] == 0:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=True, scale=sc_attn)
        elif L == 1:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=False, scale=sc_attn)
        else:
            p_len = k_pre.shape[2]
            am = torch.arange(Ka.shape[2], device=dev).unsqueeze(0) <= torch.arange(p_len, p_len + L, device=dev).unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_b.dtype)
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc_attn)
        ao_flat = ao.transpose(1, 2).reshape(Bsz, L, n_ah * hd)
        if gate is not None:
            ao_flat = ao_flat * torch.sigmoid(gate)
        h_a = res + a.o_proj(ao_flat)
        return h_a + layer.mlp(layer.post_attention_layernorm(h_a)), Ka, Va, (q_b if return_q else None), drift_info

    # Upfront HF-Equiv KL check (L=128)
    eq_ids = tok("Archival Document 1 (Charter Year 1810): " * 14, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :128].to(dev)
    ref_lg = mdl(input_ids=eq_ids, use_cache=False).logits[:, -1, :].float()
    heq = lm.embed_tokens(eq_ids)
    pos_eq = torch.arange(eq_ids.shape[1], dtype=torch.long, device=dev)
    for li in range(n_layers):
        if li in rec_set:
            heq, _, _ = _rec(li, heq, None, None)
        else:
            heq, _, _, _, _ = _attn(li, heq, pos_eq, k_pre=None, v_pre=None, append_self=True)
    my_lg = mdl.lm_head(lm.norm(heq[:, -1:, :])).float()[:, -1, :]
    lp, lq = F.log_softmax(ref_lg, -1), F.log_softmax(my_lg, -1)
    kl_eq = max(0.0, float((lp.exp() * (lp - lq)).sum(-1).mean().item()))
    assert kl_eq < 1e-3, f"Qwen3.5-4B HF-Equiv FAILED: KL={kl_eq}"
    print(f"[GPU{gpu_id} Qwen3.5-4B] HF-Equiv KL={kl_eq:.2e} PASS!", flush=True)

    def _gen(suf_ids, c_len, Hs, Cs, KVs, max_toks: int = 8) -> str:
        Hm = {k: v.clone() for k, v in Hs.items()}
        Cm = {k: v.clone() for k, v in Cs.items()}
        KVm = {k: (v[0].clone(), v[1].clone()) for k, v in KVs.items()}
        l_s = int(suf_ids.shape[1])
        pos_s = torch.arange(c_len, c_len + l_s, dtype=torch.long, device=dev)
        hs = lm.embed_tokens(suf_ids)
        for li in range(n_layers):
            if li in rec_set:
                hs, Hm[li], Cm[li] = _rec(li, hs, Hm[li], Cm[li])
            else:
                hs, Ka, Va, _, _ = _attn(li, hs, pos_s, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                KVm[li] = (Ka, Va)
        lg = mdl.lm_head(lm.norm(hs[:, -1:, :])).float()[:, -1, :]
        gids = [int(lg.argmax(-1).item())]
        cur_p = c_len + l_s
        for _ in range(max_toks - 1):
            tid = torch.tensor([[gids[-1]]], dtype=torch.long, device=dev)
            hd_t = lm.embed_tokens(tid)
            p_one = torch.tensor([cur_p], dtype=torch.long, device=dev)
            for li in range(n_layers):
                if li in rec_set:
                    hd_t, Hm[li], Cm[li] = _rec(li, hd_t, Hm[li], Cm[li])
                else:
                    hd_t, Ka, Va, _, _ = _attn(li, hd_t, p_one, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                    KVm[li] = (Ka, Va)
            lg = mdl.lm_head(lm.norm(hd_t[:, -1:, :])).float()[:, -1, :]
            gids.append(int(lg.argmax(-1).item()))
            cur_p += 1
        return tok.decode(gids, skip_special_tokens=True)

    benches = {}
    for bname, n_docs, n_reqs in (("long_exact_2.7k", 10, 24), ("long_exact_4k", 14, 28)):
        clean_docs = [" ".join(str(p).split()[:195]) for p in passages[:n_docs]]
        chunks, g_yrs = [], []
        for d_i, db in enumerate(clean_docs):
            yr = str(1810 + d_i * 7)
            g_yrs.append(yr)
            chunks.append(f"Archival Document {d_i + 1} (Charter Year {yr}): {db}" + ("\n\n" if d_i < n_docs - 1 else ""))
        sys_p = "You are a precise historical analyst. Answer with the exact 4-digit Charter Year only, with no reasoning."
        body_p = "The following are archival reference documents.\n" + "".join(chunks)
        pre_s = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{body_p}"
        reqs = []
        for i in range(n_reqs):
            di = i % n_docs
            suf = f"\nQuestion {i + 1}: What exact 4-digit Charter Year is listed for Archival Document {di + 1} above? Answer with the 4-digit year only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
            reqs.append({"req_idx": i, "doc_idx": di, "gold_year": g_yrs[di], "prompt": pre_s + suf})

        t0_ids = tok.encode(reqs[0]["prompt"], add_special_tokens=False)
        t1_ids = tok.encode(reqs[1]["prompt"], add_special_tokens=False)
        lcp = 0
        while lcp < min(len(t0_ids), len(t1_ids)) and t0_ids[lcp] == t1_ids[lcp]:
            lcp += 1
        c_len = (lcp // 16) * 16
        pre_ids = torch.tensor([t0_ids[:c_len]], dtype=torch.long, device=dev)
        pos_pre = torch.arange(c_len, dtype=torch.long, device=dev)

        H_full, C_full, KV_full = {}, {}, {}
        h = lm.embed_tokens(pre_ids)
        h_pre_s1 = None
        for li in range(n_layers):
            if li in rec_set:
                h, H_full[li], C_full[li] = _rec(li, h, None, None)
                if li == first_attn - 1:
                    h_pre_s1 = h.detach().clone()
            else:
                h, Ka, Va, _, _ = _attn(li, h, pos_pre, k_pre=None, v_pre=None, append_self=True)
                KV_full[li] = (Ka.detach().clone(), Va.detach().clone())

        kf_flat = KV_full[first_attn][0][0].transpose(0, 1).contiguous()
        req_data = []
        for req in reqs:
            ft = tok.encode(req["prompt"], add_special_tokens=False)
            suf_ids = torch.tensor([ft[c_len:]], dtype=torch.long, device=dev)
            pos_q = torch.arange(c_len, c_len + int(suf_ids.shape[1]), dtype=torch.long, device=dev)
            hq = lm.embed_tokens(suf_ids)
            for li in range(first_attn):
                hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
            _, _, _, qf, _ = _attn(first_attn, hq, pos_q, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
            s_m = score_exact_kv_blocks_pool(qf, kf_flat, n_rep, sc_attn, block_size=16, exclude_sink_blocks=1).cpu().numpy()
            req_data.append({"req": req, "suf_ids": suf_ids, "s_m": s_m})

        half_doc = n_docs // 2
        arms_cfg = [
            ("Full_Dense_r100", None, False),
            ("ReadOnly_TopK_r15", (0.15, False), False),
            ("ReadOnly_TopK_r25", (0.25, False), False),
            ("CoW_TopK_r15", (0.15, False), True),
            ("CoW_TopK_r20", (0.20, False), True),
            ("CoW_TopK_r25", (0.25, False), True),
            ("CoW_TopK_r30", (0.30, False), True),
            ("CoW_Strat256_r15", (0.15, True), True),
            ("CoW_Strat256_r20", (0.20, True), True),
        ]
        arm_res = {}
        for aname, spec, ov in arms_cfg:
            ok_e, ok_l, n_e, n_l = 0, 0, 0, 0
            drifts = []
            for rs in req_data:
                req = rs["req"]
                if spec is None:
                    txt = _gen(rs["suf_ids"], c_len, H_full, C_full, KV_full)
                else:
                    rv, st = spec
                    sel = select_blocks(rs["s_m"], c_len, rv, w_head=32, w_tail=4, stratified=st, window_blks=16)
                    pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel, c_len, k_conv=k_conv)
                    ppt = torch.tensor(pp, dtype=torch.long, device=dev)
                    wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
                    cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
                    hs = h_pre_s1[:, ppt, :]
                    Hs = {li: H_full[li].clone() for li in range(first_attn)}
                    Cs = {li: C_full[li].clone() for li in range(first_attn)}
                    KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
                    hs, _, _, _, _ = _attn(first_attn, hs, ppt, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
                    for li in range(first_attn + 1, n_layers):
                        if li in rec_set:
                            hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                        else:
                            hs, Ka, Va, _, di = _attn(li, hs, ppt, k_pre=KVs[li][0], v_pre=KVs[li][1], append_self=False, sparse_q_pos=ppt, overwrite_pay=ov, wmask=wmt, return_drift=(li == first_deep_attn))
                            if ov:
                                KVs[li] = (Ka, Va)
                            if li == first_deep_attn and di:
                                drifts.append(di)
                    txt = _gen(rs["suf_ids"], c_len, Hs, Cs, KVs)
                ok = req["gold_year"] in txt
                if req["doc_idx"] < half_doc:
                    n_e += 1
                    ok_e += int(ok)
                else:
                    n_l += 1
                    ok_l += int(ok)
            acc = round(100.0 * (ok_e + ok_l) / len(req_data), 2)
            mean_d_all = round(float(np.mean([d["k_cos_drift_all"] for d in drifts])), 5) if drifts else None
            mean_d_nope = round(float(np.mean([d["k_cos_drift_nope"] for d in drifts])), 5) if drifts else None
            mean_d_rope = round(float(np.mean([d["k_cos_drift_rope"] for d in drifts])), 5) if drifts else None
            arm_res[aname] = {
                "overall_hits": ok_e + ok_l,
                "n_reqs": len(req_data),
                "overall_acc_pct": acc,
                "early_hits": f"{ok_e}/{n_e}",
                "late_hits": f"{ok_l}/{n_l}",
                "mean_k_deep_cos_drift_all": mean_d_all,
                "mean_k_deep_cos_drift_nope": mean_d_nope,
                "mean_k_deep_cos_drift_rope": mean_d_rope,
            }
            print(f"[GPU{gpu_id} Qwen3.5-4B {bname}] {aname:20s}: {ok_e+ok_l:2d}/{len(req_data)} ({acc:5.1f}%) | early={ok_e}/{n_e} late={ok_l}/{n_l} | k_cos(all/nope/rope)=({mean_d_all},{mean_d_nope},{mean_d_rope})", flush=True)
        benches[bname] = {"c_len": c_len, "n_docs": n_docs, "arms": arm_res}

    out_q.put(("qwen35_4b_gdn", {"model_id": model_id, "hf_equiv_kl_128": round(kl_eq, 8), "elapsed_sec": round(time.perf_counter() - t0, 1), "benchmarks": benches}))


@torch.inference_mode()
def run_granite_longbench_worker(gpu_id: int, qa_items: List[Dict[str, Any]], out_q: mp.Queue):
    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "ibm-granite/granite-4.0-h-micro"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa")
    mdl.eval()
    lm, cfg = mdl.model, mdl.config
    layers = list(lm.layers)
    n_layers = len(layers)
    rec_layers = [i for i, l in enumerate(layers) if getattr(l, "mamba", None) is not None]
    attn_layers = [i for i, l in enumerate(layers) if getattr(l, "self_attn", None) is not None]
    rec_set, first_attn = set(rec_layers), attn_layers[0]
    first_deep_attn = next(i for i in attn_layers if i > first_attn)
    m0 = layers[rec_layers[0]].mamba
    n_rec_h, rd1, rd2, k_conv = int(m0.num_heads), int(m0.head_dim), int(m0.ssm_state_size), int(m0.conv_kernel_size)
    n_ah, n_kvh = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(layers[first_attn].self_attn, "head_dim", cfg.hidden_size // n_ah))
    n_rep = n_ah // n_kvh
    emb_mult = float(getattr(cfg, "embedding_multiplier", 1.0))
    lg_scale = float(getattr(cfg, "logits_scaling", 1.0))
    sc_attn = float(getattr(layers[first_attn].self_attn, "scaling", getattr(cfg, "attention_multiplier", hd ** -0.5)))

    def _mlp(layer, h):
        xn = layer.post_attention_layernorm(h)
        mlp_mod = getattr(layer, "shared_mlp", getattr(layer, "mlp", None))
        out = mlp_mod(xn) if mlp_mod is not None else 0
        if getattr(layer, "has_experts", False) and getattr(layer, "block_sparse_moe", None) is not None:
            out = out + layer.block_sparse_moe(xn)
        return h + out * float(layer.residual_multiplier)

    def _rec(li, h, H_in, c_prev, cmap=None, first_zero=True, wmask=None):
        layer = layers[li]
        m = layer.mamba
        Bsz, L, _ = h.shape
        res = h
        xn = layer.input_layernorm(h)
        gate, hbc, dt_r = m.in_proj(xn).split([m.intermediate_size, m.conv_dim, m.num_heads], dim=-1)
        hbc_t = hbc.transpose(1, 2)
        pw = k_conv - 1
        w_dt = m.conv1d.weight.dtype
        if cmap is not None:
            Lp, dst = cmap
            buf = torch.zeros((Bsz, m.conv_dim, Lp), dtype=w_dt, device=dev)
            if c_prev is not None and first_zero:
                buf[:, :, :pw] = c_prev[:, :, -pw:].to(w_dt)
            buf[:, :, dst] = hbc_t.to(w_dt)
            co = F.conv1d(buf, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)[:, :, dst - pw]
            nc = (hbc_t[:, :, -pw:] if hbc_t.shape[-1] >= pw else F.pad(hbc_t, (pw - hbc_t.shape[-1], 0))).detach().contiguous().clone()
        elif c_prev is not None:
            cin = torch.cat([c_prev[:, :, -pw:].to(w_dt), hbc_t.to(w_dt)], dim=-1)
            co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=0, groups=m.conv_dim)
            nc = cin[:, :, -pw:].detach().contiguous().clone()
        else:
            cin = hbc_t.to(w_dt)
            co = F.conv1d(cin, m.conv1d.weight, m.conv1d.bias, padding=pw, groups=m.conv_dim)[:, :, :L]
            nc = (cin[:, :, -pw:] if cin.shape[-1] >= pw else F.pad(cin, (pw - cin.shape[-1], 0))).detach().contiguous().clone()
        ca = m.act(co).to(xn.dtype).transpose(1, 2)
        xs, Bs, Cs = torch.split(ca, [m.intermediate_size, m.n_groups * m.ssm_state_size, m.n_groups * m.ssm_state_size], dim=-1)
        dt = F.softplus(dt_r.float() + m.dt_bias.float())
        if getattr(m, "time_step_limit", None) is not None:
            dt = dt.clamp(min=m.time_step_limit[0], max=m.time_step_limit[1])
        y, Ho = mamba2_ssd_chunkwise_exact(
            xs.view(Bsz, L, n_rec_h, rd1), Bs.view(Bsz, L, m.n_groups, rd2), Cs.view(Bsz, L, m.n_groups, rd2),
            dt, -torch.exp(m.A_log.float()), m.D, H_in=H_in, write_mask=wmask,
        )
        return _mlp(layer, res + m.out_proj(m.norm(y.reshape(Bsz, L, m.intermediate_size), gate).to(xn.dtype)) * float(layer.residual_multiplier)), Ho, nc

    def _attn(li, h, k_pre=None, v_pre=None, append_self=True, sparse_q_pos=None, overwrite_pay=False, wmask=None, return_q=False, return_drift=False):
        layer = layers[li]
        a = layer.self_attn
        Bsz, L, _ = h.shape
        res = h
        xn = layer.input_layernorm(h)
        q_b = a.q_proj(xn).view(Bsz, L, n_ah, hd).transpose(1, 2)
        if append_self or overwrite_pay:
            k_b = a.k_proj(xn).view(Bsz, L, n_kvh, hd).transpose(1, 2)
            v_b = a.v_proj(xn).view(Bsz, L, n_kvh, hd).transpose(1, 2)
        else:
            k_b = v_b = None
        drift = None
        if overwrite_pay and sparse_q_pos is not None:
            Ka, Va = k_pre.clone(), v_pre.clone()
            pay = (wmask[0] > 0.5) if wmask is not None else torch.ones((L,), dtype=torch.bool, device=dev)
            p_pos = sparse_q_pos[pay]
            k_new = k_b[:, :, pay, :]
            if return_drift and p_pos.numel() > 0:
                drift = float((1.0 - F.cosine_similarity(k_new.float(), k_pre[:, :, p_pos, :].float(), dim=-1)).mean().item())
            Ka[:, :, p_pos, :] = k_new
            Va[:, :, p_pos, :] = v_b[:, :, pay, :]
        elif append_self:
            Ka = torch.cat([k_pre, k_b], 2) if (k_pre is not None and k_pre.shape[2] > 0) else k_b
            Va = torch.cat([v_pre, v_b], 2) if (v_pre is not None and v_pre.shape[2] > 0) else v_b
        else:
            Ka, Va = k_pre, v_pre
        Kpe, Vpe = Ka.repeat_interleave(n_rep, 1), Va.repeat_interleave(n_rep, 1)
        if sparse_q_pos is not None:
            am = torch.arange(Ka.shape[2], device=dev).unsqueeze(0) <= sparse_q_pos.unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_b.dtype)
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc_attn)
        elif k_pre is None or k_pre.shape[2] == 0:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=True, scale=sc_attn)
        elif L == 1:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=False, scale=sc_attn)
        else:
            p_len = k_pre.shape[2]
            am = torch.arange(Ka.shape[2], device=dev).unsqueeze(0) <= torch.arange(p_len, p_len + L, device=dev).unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_b.dtype)
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc_attn)
        out = a.o_proj(ao.transpose(1, 2).reshape(Bsz, L, n_ah * hd))
        return _mlp(layer, res + out * float(layer.residual_multiplier)), Ka, Va, (q_b if return_q else None), drift

    def _gen(suf_ids, Hs, Cs, KVs, max_toks: int = 16) -> str:
        Hm = {k: v.clone() for k, v in Hs.items()}
        Cm = {k: v.clone() for k, v in Cs.items()}
        KVm = {k: (v[0].clone(), v[1].clone()) for k, v in KVs.items()}
        hs = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(n_layers):
            if li in rec_set:
                hs, Hm[li], Cm[li] = _rec(li, hs, Hm[li], Cm[li])
            else:
                hs, Ka, Va, _, _ = _attn(li, hs, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                KVm[li] = (Ka, Va)
        lg = mdl.lm_head(lm.norm(hs[:, -1:, :])).float()[:, -1, :] / lg_scale
        gids = [int(lg.argmax(-1).item())]
        eos_set = {tok.eos_token_id}
        for _ in range(max_toks - 1):
            if gids[-1] in eos_set:
                break
            tid = torch.tensor([[gids[-1]]], dtype=torch.long, device=dev)
            hd_t = lm.embed_tokens(tid) * emb_mult
            for li in range(n_layers):
                if li in rec_set:
                    hd_t, Hm[li], Cm[li] = _rec(li, hd_t, Hm[li], Cm[li])
                else:
                    hd_t, Ka, Va, _, _ = _attn(li, hd_t, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                    KVm[li] = (Ka, Va)
            lg = mdl.lm_head(lm.norm(hd_t[:, -1:, :])).float()[:, -1, :] / lg_scale
            gids.append(int(lg.argmax(-1).item()))
        return tok.decode(gids, skip_special_tokens=True).split("\n")[0].strip()

    arm_names = [
        "Full_Dense_r100",
        "ReadOnly_TopK_r15",
        "CoW_TopK_r15",
        "CoW_TopK_r20",
        "CoW_TopK_r25",
        "CoW_TopK_r30",
        "CoW_Strat256_r15",
        "CoW_Strat256_r20",
        "CoW_Strat256_r25",
        "Adaptive_WarmL5Depth_Strat",
    ]
    scores_by_arm: Dict[str, List[float]] = {a: [] for a in arm_names}
    eff_r_by_arm: Dict[str, List[float]] = {a: [] for a in arm_names}
    drifts_by_arm: Dict[str, List[float]] = {a: [] for a in arm_names}
    per_task_f1: Dict[str, Dict[str, List[float]]] = {t: {a: [] for a in arm_names} for t in ("2wikimqa", "hotpotqa")}

    for idx_q, item in enumerate(qa_items):
        pre_s = (
            "<|start_of_role|>system<|end_of_role|>Answer the question based on the passages in a few words only.<|end_of_text|>\n"
            f"<|start_of_role|>user<|end_of_role|>Passages:\n{item['context']}\n"
        )
        suf_s = f"Question: {item['question']}\nShort Answer:<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        p_toks = tok.encode(pre_s, add_special_tokens=False)
        if len(p_toks) > 3584:
            p_toks = p_toks[:3584]
        c_len = (len(p_toks) // 16) * 16
        if c_len < 512:
            continue
        pre_ids = torch.tensor([p_toks[:c_len]], dtype=torch.long, device=dev)
        suf_ids = torch.tensor([tok.encode(suf_s, add_special_tokens=False)], dtype=torch.long, device=dev)

        H_full, C_full, KV_full = {}, {}, {}
        h = lm.embed_tokens(pre_ids) * emb_mult
        h_pre_s1 = None
        for li in range(n_layers):
            if li in rec_set:
                h, H_full[li], C_full[li] = _rec(li, h, None, None)
                if li == first_attn - 1:
                    h_pre_s1 = h.detach().clone()
            else:
                h, Ka, Va, _, _ = _attn(li, h, k_pre=None, v_pre=None, append_self=True)
                KV_full[li] = (Ka.detach().clone(), Va.detach().clone())

        # Warm-L5 probe
        hq = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(first_attn):
            hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
        _, _, _, q5, _ = _attn(first_attn, hq, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
        kf_flat = KV_full[first_attn][0][0].transpose(0, 1).contiguous()
        s_m5 = score_exact_kv_blocks_pool(q5, kf_flat, n_rep, sc_attn, block_size=16, exclude_sink_blocks=1).cpu().numpy()
        d_top5 = top5_depth_signal(s_m5)

        for aname in arm_names:
            if aname == "Full_Dense_r100":
                pred = _gen(suf_ids, H_full, C_full, KV_full)
                eff_r = 1.0
                dr = 0.0
            else:
                ov = (aname != "ReadOnly_TopK_r15")
                if aname == "Adaptive_WarmL5Depth_Strat":
                    if d_top5 <= 0.35:
                        sel = select_blocks(s_m5, c_len, 0.15, w_head=32, w_tail=4, stratified=False)
                    else:
                        r_u = min(0.35, 0.20 + 0.35 * (d_top5 - 0.35))
                        sel = select_blocks(s_m5, c_len, r_u, w_head=32, w_tail=4, stratified=True, window_blks=16)
                else:
                    rv = int(aname.split("_r")[-1]) / 100.0
                    st = ("Strat256" in aname)
                    sel = select_blocks(s_m5, c_len, rv, w_head=32, w_tail=4, stratified=st, window_blks=16)
                eff_r = len(sel) / c_len
                pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel, c_len, k_conv=k_conv)
                ppt = torch.tensor(pp, dtype=torch.long, device=dev)
                wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
                cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
                hs = h_pre_s1[:, ppt, :]
                Hs = {li: H_full[li].clone() for li in range(first_attn)}
                Cs = {li: C_full[li].clone() for li in range(first_attn)}
                KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
                hs, _, _, _, _ = _attn(first_attn, hs, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
                dr = 0.0
                for li in range(first_attn + 1, n_layers):
                    if li in rec_set:
                        hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                    else:
                        hs, Ka, Va, _, d_val = _attn(li, hs, k_pre=KVs[li][0], v_pre=KVs[li][1], append_self=False, sparse_q_pos=ppt, overwrite_pay=ov, wmask=wmt, return_drift=(li == first_deep_attn))
                        if ov:
                            KVs[li] = (Ka, Va)
                        if li == first_deep_attn and d_val is not None:
                            dr = d_val
                pred = _gen(suf_ids, Hs, Cs, KVs)
            f1 = token_f1(pred, item["answers"])
            scores_by_arm[aname].append(f1)
            eff_r_by_arm[aname].append(eff_r)
            drifts_by_arm[aname].append(dr)
            per_task_f1[item["task"]][aname].append(f1)

        if (idx_q + 1) % 10 == 0:
            print(f"[GPU{gpu_id} Granite-micro LongBench] done {idx_q+1}/{len(qa_items)} | Full={100*np.mean(scores_by_arm['Full_Dense_r100']):.1f}% r15={100*np.mean(scores_by_arm['CoW_TopK_r15']):.1f}% r25={100*np.mean(scores_by_arm['CoW_TopK_r25']):.1f}% adapt={100*np.mean(scores_by_arm['Adaptive_WarmL5Depth_Strat']):.1f}%", flush=True)

    summary = {}
    full_f1 = max(1e-6, float(np.mean(scores_by_arm["Full_Dense_r100"])))
    for a in arm_names:
        mf1 = float(np.mean(scores_by_arm[a]))
        summary[a] = {
            "n": len(scores_by_arm[a]),
            "macro_f1_pct": round(100.0 * mf1, 2),
            "pct_of_full": round(100.0 * mf1 / full_f1, 2),
            "2wikimqa_f1_pct": round(100.0 * float(np.mean(per_task_f1["2wikimqa"][a])), 2),
            "hotpotqa_f1_pct": round(100.0 * float(np.mean(per_task_f1["hotpotqa"][a])), 2),
            "mean_eff_r": round(float(np.mean(eff_r_by_arm[a])), 4),
            "mean_k15_cos_drift": round(float(np.mean(drifts_by_arm[a])), 5),
        }
        print(f"[GPU{gpu_id} Granite-micro LongBench FINAL] {a:28s}: F1={summary[a]['macro_f1_pct']:5.2f}% ({summary[a]['pct_of_full']:5.1f}% Full) | 2wiki={summary[a]['2wikimqa_f1_pct']:5.2f}% hotpot={summary[a]['hotpotqa_f1_pct']:5.2f}% | r={summary[a]['mean_eff_r']:.3f}", flush=True)

    out_q.put(("granite_micro_longbench_real", {"model_id": model_id, "n_prompts": len(scores_by_arm["Full_Dense_r100"]), "elapsed_sec": round(time.perf_counter() - t0, 1), "arms": summary}))


def main() -> int:
    if os.environ.get("NB_CPU_SELFTEST") == "1":
        assert token_f1("The year is 1810.", ["1810"]) > 0.4
        sc = np.linspace(0.2, 1.5, 64)
        assert top5_depth_signal(sc) > 0.9
        sel = select_blocks(sc, 1024, 0.20, w_head=32, w_tail=4, stratified=True)
        assert len(sel) == round(0.20 * 1024)
        print("[r5b_qwen35_gdn_and_longbench_r_sweep] CPU SELFTEST PASS!", flush=True)
        return 0

    t_all = time.perf_counter()
    passages, qa_items = load_longbench_data()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=run_qwen35_worker, args=(0, passages, q)),
        ctx.Process(target=run_granite_longbench_worker, args=(1, qa_items, q)),
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in procs:
        k, payload = q.get()
        results[k] = payload
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
    final = {"total_elapsed_sec": round(time.perf_counter() - t_all, 1), "results": results}
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[R5B COMPLETE] Saved {OUT_JSON} in {final['total_elapsed_sec']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
