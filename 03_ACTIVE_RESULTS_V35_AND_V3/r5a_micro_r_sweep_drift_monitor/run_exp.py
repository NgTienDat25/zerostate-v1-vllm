#!/usr/bin/env python3
"""R5A — Residual Manifold Drift Forensic r-Sweep & Runtime Drift Monitor (2xT4 Parallel).
GPU 0: ibm-granite/granite-4.0-h-micro (NoPE, head_dim=64)
GPU 1: ibm-granite/granite-4.0-h-1b    (NoPE, head_dim=128)

Directly resolves the collaborator's two scientific questions on BOTH `long_exact_2.7k` (10 docs, n=24)
and `long_exact_4k` (14 docs, n=28):
  1. Full r-sweep (`r in {0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}`) with Warm-L5 Exact-KV MaxPool + CoW:
     separates Case A (budget-limited -> clean Pareto curve) vs Case B (deep NoPE residual manifold drift).
  2. Quantifies exact Layer-15 Key-Manifold Drift (`1 - cos(K_cow_15, K_shared_15)`), Mamba state drift,
     Warm-L5 saliency depth & entropy, their AUROC in predicting r=0.15 failures, and tests zero-overhead
     `Stratified-256 + CoW` + `Drift-Monitored Adaptive r(q)` policies (0 benchmark hacks, 0 ZeroTile!).
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB_CPU_SELFTEST") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

OUT_JSON = Path("/kaggle/working/r5a_micro_r_sweep_and_drift_monitor_results.json")

_CHUNK_MASKS: Dict[Tuple[str, int], torch.Tensor] = {}


def _get_tril(dev: torch.device, cs: int) -> torch.Tensor:
    k = (str(dev), cs)
    if k not in _CHUNK_MASKS:
        _CHUNK_MASKS[k] = torch.tril(torch.ones((cs, cs), dtype=torch.bool, device=dev))
    return _CHUNK_MASKS[k]


def mamba2_ssd_chunkwise_exact(
    x: torch.Tensor,
    B_in: torch.Tensor,
    C_in: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    D_skip: torch.Tensor,
    H_in: Optional[torch.Tensor] = None,
    write_mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact match to zerostate_v1_fused.py dt=-100 freeze (BOTH dA=0 and dt_eff=0 on preroll!)."""
    Bsz, L, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dev, orig_dtype = x.device, x.dtype
    dt_eff = dt.float() if write_mask is None else (dt.float() * write_mask.float().unsqueeze(-1))
    dA = (dt_eff * A.float().view(1, 1, H)).clamp(min=-60.0, max=0.0)

    if L > 512:
        S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
        ys_blk = []
        for s0 in range(0, L, 512):
            e0 = min(s0 + 512, L)
            yb, S_cur = mamba2_ssd_chunkwise_exact(
                x[:, s0:e0], B_in[:, s0:e0], C_in[:, s0:e0], dt[:, s0:e0], A, D_skip,
                H_in=S_cur, write_mask=(None if write_mask is None else write_mask[:, s0:e0]), chunk_size=chunk_size,
            )
            ys_blk.append(yb)
        return torch.cat(ys_blk, dim=1), S_cur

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
    B_h = B_p.repeat_interleave(H // G, dim=2) if G != H else B_p
    C_h = C_p.repeat_interleave(H // G, dim=2) if G != H else C_p
    x_dt = (x_p.float() * dt_p.unsqueeze(-1)).view(Bsz, n_chunks, chunk_size, H, P).permute(0, 1, 3, 2, 4)
    B_c = B_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    C_c = C_h.float().view(Bsz, n_chunks, chunk_size, H, N).permute(0, 1, 3, 2, 4)
    dA_c = dA_p.view(Bsz, n_chunks, chunk_size, H).permute(0, 1, 3, 2)

    dA_cs = dA_c.cumsum(dim=-1)
    tril_mask = _get_tril(dev, chunk_size)
    L_mat = torch.where(
        tril_mask,
        torch.exp((dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)).clamp(min=-60.0, max=0.0)),
        torch.zeros_like(dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)),
    )
    Y_diag = torch.matmul(torch.matmul(C_c, B_c.transpose(-1, -2)) * L_mat, x_dt)
    decay_to_end = torch.exp((dA_cs[..., -1:] - dA_cs).clamp(min=-60.0, max=0.0))
    chunk_states = torch.matmul(x_dt.transpose(-1, -2), B_c * decay_to_end.unsqueeze(-1))
    chunk_decay = torch.exp(dA_cs[..., -1].clamp(min=-60.0, max=0.0))
    decay_from_start = torch.exp(dA_cs.clamp(min=-60.0, max=0.0))

    S_cur = torch.zeros((Bsz, H, P, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    Y_off = []
    for ci in range(n_chunks):
        Y_off.append(torch.matmul(C_c[:, ci] * decay_from_start[:, ci].unsqueeze(-1), S_cur.transpose(-1, -2)))
        S_cur = chunk_decay[:, ci, :, None, None] * S_cur + chunk_states[:, ci]
    Y_all = (Y_diag + torch.stack(Y_off, dim=1)).permute(0, 1, 3, 2, 4).reshape(Bsz, n_chunks * chunk_size, H, P)[:, :L]
    return (Y_all + x.float() * D_skip.float().view(1, 1, H, 1)).to(orig_dtype), S_cur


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
    packed_pos: List[int] = []
    write_mask: List[float] = []
    dst_idx: List[int] = []
    cur_pad = pad_w
    prev_end = 0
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


def score_exact_kv_blocks_pool(
    q_b: torch.Tensor,
    k_pre: torch.Tensor,
    n_rep: int,
    scale: float,
    block_size: int = 16,
    exclude_sink_blocks: int = 1,
    pool: str = "max",
) -> torch.Tensor:
    q = q_b[0] if q_b.ndim == 4 else q_b  # [H_q, L_q, hd]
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
    p_blk = p_tok.amax(dim=-1) if pool == "max" else p_tok.sum(dim=-1)
    p_qmax = p_blk.amax(dim=2).reshape(-1, n_blks - exclude_sink_blocks)
    sm, sx = p_qmax.mean(0), p_qmax.amax(0)
    sc_eff = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out = torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    out[exclude_sink_blocks:] = sc_eff
    return out


def compute_warm_l5_signals(sc_np: np.ndarray) -> Dict[str, float]:
    """Zero-overhead runtime signals derived purely from Warm-L5 saliency vector `sc_np`."""
    n = len(sc_np)
    if n <= 2:
        return {"peak_depth": 0.0, "top5_depth": 0.0, "weighted_depth": 0.0, "sal_entropy": 0.0, "peak_ratio": 1.0}
    eff = np.maximum(sc_np[1:].astype(np.float64), 0.0)
    idx = np.arange(1, n, dtype=np.float64) / max(1.0, float(n - 1))
    peak_i = int(np.argmax(eff))
    peak_depth = float(idx[peak_i])
    top_k = min(5, len(eff))
    top_idxs = np.argsort(-eff)[:top_k]
    top5_depth = float(np.mean(idx[top_idxs]))
    p = eff / max(1e-12, float(eff.sum()))
    weighted_depth = float(np.sum(p * idx))
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(max(2, len(eff))))
    peak_ratio = float(eff[peak_i] / max(1e-8, float(np.mean(eff))))
    return {
        "peak_depth": round(peak_depth, 4),
        "top5_depth": round(top5_depth, 4),
        "weighted_depth": round(weighted_depth, 4),
        "sal_entropy": round(ent, 4),
        "peak_ratio": round(peak_ratio, 3),
    }


def select_blocks(
    sc_np: np.ndarray,
    c_len: int,
    keep_ratio: float = 0.15,
    w_head: int = 32,
    w_tail: int = 4,
    stratified: bool = False,
    dilate_right: bool = True,
    window_blks: int = 16,
    anchor_toks_per_win: int = 16,
) -> List[int]:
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

    def _fill_blk(b: int, max_toks: int = 16) -> None:
        nonlocal rem
        if rem <= 0 or b < 0 or b >= n_b:
            return
        s0, e0 = b * 16, min(c_len, (b + 1) * 16)
        unsel = np.nonzero(~u[s0:e0])[0]
        if len(unsel) == 0:
            return
        take = unsel[: min(rem, max_toks)]
        u[s0 + take] = True
        rem -= len(take)

    if stratified:
        for ws in range(0, n_b, window_blks):
            we = min(n_b, ws + window_blks)
            cands = list(range(ws, we))
            if ws == 0 and len(cands) > 2:
                cands = cands[2:]
            best_b = max(cands, key=lambda bb: (float(sc_np[min(len(sc_np) - 1, bb)]), -bb))
            _fill_blk(best_b, max_toks=anchor_toks_per_win)

    order = sorted(range(n_b), key=lambda bb: (-float(sc_np[min(len(sc_np) - 1, bb)]), bb))
    for b in order:
        if rem <= 0:
            break
        _fill_blk(b)
        if dilate_right and b + 1 < n_b and rem > 0:
            _fill_blk(b + 1)

    return np.nonzero(u)[0].tolist()


def compute_auroc(scores: Sequence[float], labels_err: Sequence[int]) -> Optional[float]:
    """Exact rank-based AUROC for predicting failure (`label_err=1` when wrong, `0` when right)."""
    pos = [float(s) for s, y in zip(scores, labels_err) if y == 1]
    neg = [float(s) for s, y in zip(scores, labels_err) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def load_longbench_passages(n_max: int = 36) -> List[str]:
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    rag_passages: List[str] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        with zf.open("data/2wikimqa.jsonl") as f:
            for line in f:
                row = json.loads(line.decode("utf-8"))
                for p in row["context"].split("\n\n"):
                    if len(p.split()) >= 120:
                        rag_passages.append(p.strip())
                    if len(rag_passages) >= n_max:
                        return rag_passages
    return rag_passages


def build_long_exact_benchmark(passages: List[str], n_docs: int, n_reqs: int) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    clean_docs = [" ".join(str(p).split()[:195]) for p in passages[:n_docs]]
    archival_chunks, gold_years = [], []
    for d_i, doc_body in enumerate(clean_docs):
        yr = str(1810 + d_i * 7)
        gold_years.append(yr)
        archival_chunks.append(f"Archival Document {d_i + 1} (Charter Year {yr}): {doc_body}" + ("\n\n" if d_i < n_docs - 1 else ""))
    long_sys = "You are a precise historical analyst. Answer with the exact 4-digit Charter Year from the requested Archival Document."
    long_prefix_body = "The following are archival reference documents.\n" + "".join(archival_chunks)
    prefix_str = (
        f"<|start_of_role|>system<|end_of_role|>{long_sys}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{long_prefix_body}"
    )
    reqs = []
    for i in range(n_reqs):
        doc_i = i % n_docs
        yr = gold_years[doc_i]
        suf = (
            f"\nQuestion {i + 1}: What exact 4-digit Charter Year is listed for Archival Document {doc_i + 1} above? "
            f"Answer with the 4-digit year only.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        )
        reqs.append({"req_idx": i, "doc_idx": doc_i, "gold_year": yr, "prompt": prefix_str + suf})
    return prefix_str, reqs, gold_years


@torch.inference_mode()
def run_granite_worker(gpu_id: int, model_id: str, passages: List[str], out_q: mp.Queue):
    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        sc = float(getattr(a, "scaling", getattr(cfg, "attention_multiplier", hd ** -0.5)))
        if append_self or overwrite_pay:
            k_b = a.k_proj(xn).view(Bsz, L, n_kvh, hd).transpose(1, 2)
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
                cos_sim = F.cosine_similarity(kn_f, k_old, dim=-1)  # [1, H_kv, N_pay]
                cos_drift_all = float((1.0 - cos_sim).mean().item())
                tail_n = min(32, int(p_pos.numel()))
                cos_drift_tail = float((1.0 - cos_sim[:, :, -tail_n:]).mean().item())
                rel_l2 = float((kn_f - k_old).norm().item() / max(1e-6, k_old.norm().item()))
                drift_info = {
                    "k_cos_drift_pay": round(cos_drift_all, 5),
                    "k_cos_drift_tail": round(cos_drift_tail, 5),
                    "k_rel_l2_drift": round(rel_l2, 5),
                }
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
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc)
        elif k_pre is None or k_pre.shape[2] == 0:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=True, scale=sc)
        elif L == 1:
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, is_causal=False, scale=sc)
        else:
            p_len = k_pre.shape[2]
            am = torch.arange(Ka.shape[2], device=dev).unsqueeze(0) <= torch.arange(p_len, p_len + L, device=dev).unsqueeze(1)
            am_f = torch.where(am, 0.0, -1e4).to(dtype=q_b.dtype)
            ao = F.scaled_dot_product_attention(q_b, Kpe, Vpe, attn_mask=am_f, scale=sc)
        out = a.o_proj(ao.transpose(1, 2).reshape(Bsz, L, n_ah * hd))
        h_out = _mlp(layer, res + out * float(layer.residual_multiplier))
        return h_out, Ka, Va, (q_b if return_q else None), drift_info

    def _gen_from_state(suf_ids: torch.Tensor, Hs, Cs, KVs, max_toks: int = 8) -> str:
        Hm = {k: v.clone() for k, v in Hs.items()}
        Cm = {k: v.clone() for k, v in Cs.items()}
        KVm = {k: (v[0].clone(), v[1].clone()) for k, v in KVs.items()}
        h_s = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(n_layers):
            if li in rec_set:
                h_s, Hm[li], Cm[li] = _rec(li, h_s, Hm[li], Cm[li])
            else:
                h_s, Ka, Va, _, _ = _attn(li, h_s, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                KVm[li] = (Ka, Va)
        lg = mdl.lm_head(lm.norm(h_s[:, -1:, :])).float()[:, -1, :] / lg_scale
        gen_ids = [int(lg.argmax(-1).item())]
        for _ in range(max_toks - 1):
            tid = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=dev)
            hd_t = lm.embed_tokens(tid) * emb_mult
            for li in range(n_layers):
                if li in rec_set:
                    hd_t, Hm[li], Cm[li] = _rec(li, hd_t, Hm[li], Cm[li])
                else:
                    hd_t, Ka, Va, _, _ = _attn(li, hd_t, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                    KVm[li] = (Ka, Va)
            lg = mdl.lm_head(lm.norm(hd_t[:, -1:, :])).float()[:, -1, :] / lg_scale
            gen_ids.append(int(lg.argmax(-1).item()))
        return tok.decode(gen_ids, skip_special_tokens=True)

    # Upfront HF-Equiv KL check (L=128)
    eq_ids = tok("Archival Document 1 (Charter Year 1810): " * 14, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :128].to(dev)
    ref_lg = mdl(eq_ids, use_cache=False).logits[:, -1, :].float()
    heq = lm.embed_tokens(eq_ids) * emb_mult
    for li in range(n_layers):
        if li in rec_set:
            heq, _, _ = _rec(li, heq, None, None)
        else:
            heq, _, _, _, _ = _attn(li, heq, k_pre=None, v_pre=None, append_self=True)
    my_lg = mdl.lm_head(lm.norm(heq[:, -1:, :])).float()[:, -1, :] / lg_scale
    lp, lq = F.log_softmax(ref_lg, -1), F.log_softmax(my_lg, -1)
    kl_eq = max(0.0, float((lp.exp() * (lp - lq)).sum(-1).mean().item()))
    assert kl_eq < 1e-3, f"Granite HF-Equiv FAILED: KL={kl_eq}"

    bench_specs = [
        ("long_exact_2.7k", 10, 24),
        ("long_exact_4k", 14, 28),
    ]
    all_bench_results: Dict[str, Any] = {}

    for bname, n_docs, n_reqs in bench_specs:
        _, reqs, gold_years = build_long_exact_benchmark(passages, n_docs=n_docs, n_reqs=n_reqs)
        toks0 = tok.encode(reqs[0]["prompt"], add_special_tokens=False)
        toks1 = tok.encode(reqs[1]["prompt"], add_special_tokens=False)
        lcp = 0
        while lcp < min(len(toks0), len(toks1)) and toks0[lcp] == toks1[lcp]:
            lcp += 1
        c_len = (lcp // 16) * 16
        n_blks = c_len // 16
        pre_ids = torch.tensor([toks0[:c_len]], dtype=torch.long, device=dev)

        # Locate exact doc header blocks for recall diagnostics
        hdr_blks: Dict[int, List[int]] = {}
        pre_toks = toks0[:c_len]
        for d_i in range(n_docs):
            yr = gold_years[d_i]
            pat = tok.encode(f"Charter Year {yr}", add_special_tokens=False)
            fp = None
            for pos in range(0, c_len - len(pat) + 1):
                if pre_toks[pos : pos + len(pat)] == pat:
                    fp = (pos, pos + len(pat) - 1)
                    break
            if fp is None:
                for b in range(n_blks):
                    if yr in tok.decode(pre_toks[b * 16 : min(c_len, (b + 2) * 16)]):
                        fp = (b * 16, min(c_len - 1, (b + 1) * 16))
                        break
            assert fp is not None
            hdr_blks[d_i] = sorted({fp[0] // 16, fp[1] // 16})

        # Monolithic full prefix prefill ONCE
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

        k_first_flat = KV_full[first_attn][0][0].transpose(0, 1).contiguous()
        rec_before_deep = first_deep_attn - 1

        # Precompute Warm-L5 Exact-KV MaxPool saliency & zero-overhead runtime signals for each req
        req_data = []
        for req in reqs:
            ft = tok.encode(req["prompt"], add_special_tokens=False)
            suf_ids = torch.tensor([ft[c_len:]], dtype=torch.long, device=dev)
            hq = lm.embed_tokens(suf_ids) * emb_mult
            for li in range(first_attn):
                hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
            _, _, _, q5, _ = _attn(first_attn, hq, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
            s_m5 = score_exact_kv_blocks_pool(q5, k_first_flat, n_rep, sc_attn, block_size=16, exclude_sink_blocks=1, pool="max").cpu().numpy()
            sigs = compute_warm_l5_signals(s_m5)
            req_data.append({"req": req, "suf_ids": suf_ids, "s_m5": s_m5, "sigs": sigs})

        half_doc = n_docs // 2  # 5 for 10 docs (doc0..4 vs doc5..9), 7 for 14 docs (doc0..6 vs doc7..13)

        def _exec_single_req_stage2(rs: Dict[str, Any], sel_pos: List[int], overwrite_kv: bool) -> Dict[str, Any]:
            req = rs["req"]
            doc_i = req["doc_idx"]
            yr = req["gold_year"]
            sel_bset = {p // 16 for p in sel_pos}
            hit_hdr = all(b in sel_bset for b in hdr_blks[doc_i])
            pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel_pos, c_len, k_conv=k_conv)
            ppt = torch.tensor(pp, dtype=torch.long, device=dev)
            wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
            cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
            hs = h_pre_s1[:, ppt, :]
            Hs = {li: H_full[li].clone() for li in range(first_attn)}
            Cs = {li: C_full[li].clone() for li in range(first_attn)}
            KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
            hs, _, _, _, _ = _attn(first_attn, hs, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
            k15_drift = None
            h_ssm_drift = None
            for li in range(first_attn + 1, n_layers):
                if li in rec_set:
                    hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                    if li == rec_before_deep:
                        h_ssm_drift = round(
                            float((Hs[li] - H_full[li]).norm().item() / max(1e-6, H_full[li].norm().item())), 5
                        )
                else:
                    hs, Ka, Va, _, d_inf = _attn(
                        li, hs, k_pre=KVs[li][0], v_pre=KVs[li][1],
                        append_self=False, sparse_q_pos=ppt, overwrite_pay=overwrite_kv, wmask=wmt,
                        return_drift=(li == first_deep_attn),
                    )
                    if overwrite_kv:
                        KVs[li] = (Ka, Va)
                    if li == first_deep_attn and d_inf is not None:
                        k15_drift = d_inf
            txt = _gen_from_state(rs["suf_ids"], Hs, Cs, KVs)
            ok = yr in txt
            return {
                "req": req["req_idx"],
                "doc": doc_i,
                "gold": yr,
                "ok": ok,
                "hdr": hit_hdr,
                "sel_toks": len(sel_pos),
                "packed_toks": len(pp),
                "eff_r": round(len(sel_pos) / c_len, 4),
                "out": txt[:28],
                "sigs": rs["sigs"],
                "k15_drift": k15_drift,
                "h_ssm_drift_L14": h_ssm_drift,
            }

        def _eval_arm(arm_name: str, policy_fn, overwrite_kv: bool = True) -> Dict[str, Any]:
            rows = []
            for rs in req_data:
                if policy_fn is None:
                    txt = _gen_from_state(rs["suf_ids"], H_full, C_full, KV_full)
                    req = rs["req"]
                    rows.append({
                        "req": req["req_idx"], "doc": req["doc_idx"], "gold": req["gold_year"],
                        "ok": (req["gold_year"] in txt), "hdr": True, "sel_toks": c_len, "packed_toks": c_len,
                        "eff_r": 1.0, "out": txt[:28], "sigs": rs["sigs"], "k15_drift": None, "h_ssm_drift_L14": 0.0,
                    })
                else:
                    sel_pos = policy_fn(rs)
                    rows.append(_exec_single_req_stage2(rs, sel_pos, overwrite_kv=overwrite_kv))
            n_tot = len(rows)
            n_ok = sum(int(r["ok"]) for r in rows)
            early = [r for r in rows if r["doc"] < half_doc]
            late = [r for r in rows if r["doc"] >= half_doc]
            e_ok = sum(int(r["ok"]) for r in early)
            l_ok = sum(int(r["ok"]) for r in late)
            hdr_rec = round(sum(int(r["hdr"]) for r in rows) / max(1, n_tot), 3)
            mean_r = round(float(np.mean([r["eff_r"] for r in rows])), 4)
            mean_packed = round(float(np.mean([r["packed_toks"] for r in rows])), 1)
            k15_drifts = [r["k15_drift"]["k_cos_drift_pay"] for r in rows if r["k15_drift"]]
            k15_l2s = [r["k15_drift"]["k_rel_l2_drift"] for r in rows if r["k15_drift"]]
            h_drifts = [r["h_ssm_drift_L14"] for r in rows if r["h_ssm_drift_L14"] is not None]
            summary = {
                "arm": arm_name,
                "overall_hits": n_ok,
                "n_reqs": n_tot,
                "overall_acc_pct": round(100.0 * n_ok / max(1, n_tot), 2),
                "early_hits": f"{e_ok}/{len(early)}",
                "early_acc_pct": round(100.0 * e_ok / max(1, len(early)), 2),
                "late_hits": f"{l_ok}/{len(late)}",
                "late_acc_pct": round(100.0 * l_ok / max(1, len(late)), 2),
                "hdr_recall": hdr_rec,
                "mean_eff_r": mean_r,
                "mean_packed_toks": mean_packed,
                "mean_k15_cos_drift": round(float(np.mean(k15_drifts)), 5) if k15_drifts else None,
                "mean_k15_rel_l2_drift": round(float(np.mean(k15_l2s)), 5) if k15_l2s else None,
                "mean_h_ssm_drift_L14": round(float(np.mean(h_drifts)), 5) if h_drifts else None,
                "per_req": rows,
            }
            print(
                f"[GPU{gpu_id} {model_id.split('/')[-1]} {bname}] {arm_name:30s}: "
                f"all={n_ok:2d}/{n_tot} ({summary['overall_acc_pct']:5.1f}%) | "
                f"early={summary['early_hits']:5s} late={summary['late_hits']:5s} | "
                f"r={mean_r:.3f} pk={mean_packed:6.1f} | k15_cos={summary['mean_k15_cos_drift']}",
                flush=True,
            )
            return summary

        arms_out: Dict[str, Any] = {}
        arms_out["Full_Dense_r100"] = _eval_arm("Full_Dense_r100", None, overwrite_kv=False)
        arms_out["ReadOnly_TopK_r15"] = _eval_arm(
            "ReadOnly_TopK_r15", lambda rs: select_blocks(rs["s_m5"], c_len, 0.15, w_head=32, w_tail=4, stratified=False), overwrite_kv=False
        )

        # 1. Pure r-sweep with TopK-Dilated + CoW (r in 0.10 .. 0.50)
        for r_val in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            tag = f"CoW_TopK_r{int(round(r_val * 100)):02d}"
            arms_out[tag] = _eval_arm(
                tag, lambda rs, rv=r_val: select_blocks(rs["s_m5"], c_len, rv, w_head=32, w_tail=4, stratified=False), overwrite_kv=True
            )

        # 2. Stratified-256 Floor + Right-Dilation + CoW (r in 0.15 .. 0.30)
        for r_val in (0.15, 0.20, 0.25, 0.30):
            tag = f"CoW_Strat256_r{int(round(r_val * 100)):02d}"
            arms_out[tag] = _eval_arm(
                tag, lambda rs, rv=r_val: select_blocks(rs["s_m5"], c_len, rv, w_head=32, w_tail=4, stratified=True, window_blks=16), overwrite_kv=True
            )

        # 3. Zero-Overhead Adaptive Warm-L5 Depth-Monitor CoW policies!
        def _policy_adapt_depth_topk(rs):
            d = rs["sigs"]["top5_depth"]
            r_use = 0.15 if d <= 0.35 else min(0.35, 0.15 + 0.45 * (d - 0.35))
            return select_blocks(rs["s_m5"], c_len, r_use, w_head=32, w_tail=4, stratified=False)

        def _policy_adapt_depth_strat(rs):
            d = rs["sigs"]["top5_depth"]
            if d <= 0.35:
                return select_blocks(rs["s_m5"], c_len, 0.15, w_head=32, w_tail=4, stratified=False)
            r_use = min(0.35, 0.20 + 0.35 * (d - 0.35))
            return select_blocks(rs["s_m5"], c_len, r_use, w_head=32, w_tail=4, stratified=True, window_blks=16)

        arms_out["Adaptive_WarmL5Depth_TopK"] = _eval_arm("Adaptive_WarmL5Depth_TopK", _policy_adapt_depth_topk, overwrite_kv=True)
        arms_out["Adaptive_WarmL5Depth_Strat"] = _eval_arm("Adaptive_WarmL5Depth_Strat", _policy_adapt_depth_strat, overwrite_kv=True)

        # 4. Exact AUROC of online drift monitors in predicting CoW_TopK_r15 failures + K15-drift escalation sim!
        r15_rows = arms_out["CoW_TopK_r15"]["per_req"]
        err_labels = [0 if r["ok"] else 1 for r in r15_rows]
        monitor_auroc = {
            "n_errors_at_r15": sum(err_labels),
            "auroc_warm_l5_peak_depth": compute_auroc([r["sigs"]["peak_depth"] for r in r15_rows], err_labels),
            "auroc_warm_l5_top5_depth": compute_auroc([r["sigs"]["top5_depth"] for r in r15_rows], err_labels),
            "auroc_warm_l5_weighted_depth": compute_auroc([r["sigs"]["weighted_depth"] for r in r15_rows], err_labels),
            "auroc_warm_l5_sal_entropy": compute_auroc([r["sigs"]["sal_entropy"] for r in r15_rows], err_labels),
            "auroc_k15_cos_drift_pay": compute_auroc([r["k15_drift"]["k_cos_drift_pay"] for r in r15_rows], err_labels),
            "auroc_k15_cos_drift_tail": compute_auroc([r["k15_drift"]["k_cos_drift_tail"] for r in r15_rows], err_labels),
            "auroc_k15_rel_l2_drift": compute_auroc([r["k15_drift"]["k_rel_l2_drift"] for r in r15_rows], err_labels),
            "auroc_h_ssm_drift_L14": compute_auroc([r["h_ssm_drift_L14"] for r in r15_rows], err_labels),
        }

        # Exact K15-Drift-Monitored Escalation Pareto across thresholds (using real r15 -> real r30_strat outputs!)
        r30s_rows = arms_out["CoW_Strat256_r30"]["per_req"]
        r40_rows = arms_out["CoW_TopK_r40"]["per_req"]
        k15_esc_pareto = []
        drifts_sorted = sorted(r["k15_drift"]["k_cos_drift_pay"] for r in r15_rows)
        for q_p in (30, 50, 65, 80):
            tau = float(np.percentile(drifts_sorted, q_p))
            for esc_name, esc_rows in (("Strat_r30", r30s_rows), ("TopK_r40", r40_rows)):
                esc_cnt = 0
                ok_cnt = 0
                eff_r_sum = 0.0
                for r0, re_row in zip(r15_rows, esc_rows):
                    if r0["k15_drift"]["k_cos_drift_pay"] >= tau:
                        esc_cnt += 1
                        ok_cnt += int(re_row["ok"])
                        # Effective work includes 25% of Stage-2 already done before L15 check + escalated r
                        eff_r_sum += 0.25 * r0["eff_r"] + re_row["eff_r"]
                    else:
                        ok_cnt += int(r0["ok"])
                        eff_r_sum += r0["eff_r"]
                k15_esc_pareto.append({
                    "tau_percentile": q_p,
                    "tau_k15_cos": round(tau, 5),
                    "escalate_target": esc_name,
                    "escalate_pct": round(100.0 * esc_cnt / len(r15_rows), 1),
                    "acc_pct": round(100.0 * ok_cnt / len(r15_rows), 2),
                    "mean_eff_r_incl_probe": round(eff_r_sum / len(r15_rows), 4),
                })

        all_bench_results[bname] = {
            "c_len": c_len,
            "n_blks": n_blks,
            "n_docs": n_docs,
            "n_reqs": n_reqs,
            "monitor_auroc_predicting_r15_errors": monitor_auroc,
            "k15_drift_escalation_pareto": k15_esc_pareto,
            "arms": arms_out,
        }

    out_q.put((model_id, {
        "model_id": model_id,
        "head_dim": hd,
        "num_kv_heads": n_kvh,
        "hf_equiv_kl_128": round(kl_eq, 8),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "benchmarks": all_bench_results,
    }))


def main() -> int:
    if os.environ.get("NB_CPU_SELFTEST") == "1":
        sc = np.linspace(0.1, 2.0, 171)
        sigs = compute_warm_l5_signals(sc)
        assert sigs["peak_depth"] > 0.9 and sigs["top5_depth"] > 0.9
        sel = select_blocks(sc, 2736, 0.25, w_head=32, w_tail=4, stratified=True, window_blks=16)
        assert len(sel) == round(0.25 * 2736)
        auc = compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        assert auc == 1.0
        print("[r5a_micro_r_sweep_and_drift_monitor] CPU SELFTEST PASS!", flush=True)
        return 0

    t_all = time.perf_counter()
    passages = load_longbench_passages(36)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=run_granite_worker, args=(0, "ibm-granite/granite-4.0-h-micro", passages, q)),
        ctx.Process(target=run_granite_worker, args=(1, "ibm-granite/granite-4.0-h-1b", passages, q)),
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in procs:
        mid, payload = q.get()
        results[mid] = payload
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"
    final = {"total_elapsed_sec": round(time.perf_counter() - t_all, 1), "models": results}
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[R5A COMPLETE] Saved {OUT_JSON} in {final['total_elapsed_sec']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
