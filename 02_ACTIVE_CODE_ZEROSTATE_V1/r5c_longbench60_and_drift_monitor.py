#!/usr/bin/env python3
"""
R5C — Balanced Official THUDM/LongBench (N=60: 20 2WikiMQA + 20 HotpotQA + 20 MuSiQue)
      + Sink-Immune Body-Q75 Drift Monitor Validation on BOTH Granite-4.0-H-Micro & Granite-4.0-H-1B!
Target Hardware: Kaggle 2xT4 (sm_75, 15.0 GiB each) — ~25-32 min parallel!
  - GPU 0: ibm-granite/granite-4.0-h-micro (hd=64 NoPE)
  - GPU 1: ibm-granite/granite-4.0-h-1b    (hd=128 NoPE)

Directly validates:
  1. Full r-sweep (r in {0.15, 0.20, 0.25}) for TopK-Dilated vs Stratified-256 on 60 REAL Official
     THUDM/LongBench multi-hop QA prompts (20 2wikimqa + 20 hotpotqa + 20 musique) on BOTH models.
  2. Exact parity of ZeroState-V1 Fused's sink-immune `body_topk_q75_depth` monitor (tau=0.50,
     r_base=0.15 -> r_max=0.25 / 0.30) across ALL 3 workloads (LongBench-60, long_exact_2.7k, long_exact_4k)
     with ONE single dimensionless formula (zero per-dataset threshold tuning!).
  3. Online Layer-15 Key-Manifold Cosine Drift (`k15_cos_drift_pay`) and L14 SSM drift telemetry + AUROC!
"""

from __future__ import annotations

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

if os.environ.get("NB_CPU_SELFTEST", "0") != "1":
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "FATAL: NOT 2xT4"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
OUT_JSON = WORK_DIR / "r5c_longbench60_and_drift_monitor_results.json"


# ============================================================================
# 1. EXACT MAMBA-2 SSD KERNEL + OFFICIAL LONGBENCH F1 + DRIFT MONITOR PRIMITIVES
# ============================================================================

def mamba2_ssd_chunkwise_exact(
    x: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    D: Optional[torch.Tensor],
    H_in: Optional[torch.Tensor] = None,
    chunk_size: int = 128,
    write_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Bsz, L, H_m, d = x.shape
    G, N = B.shape[2], B.shape[3]
    rep = H_m // G
    dev = x.device
    x_f, B_f, C_f, dt_f, A_f = x.float(), B.float(), C.float(), dt.float(), A.float()
    if rep > 1:
        B_f = B_f.repeat_interleave(rep, dim=2)
        C_f = C_f.repeat_interleave(rep, dim=2)
    dt_eff = dt_f * write_mask.float().unsqueeze(-1) if write_mask is not None else dt_f
    H = torch.zeros((Bsz, H_m, d, N), dtype=torch.float32, device=dev) if H_in is None else H_in.float().clone()
    ys = []
    for s in range(0, L, chunk_size):
        e = min(L, s + chunk_size)
        K = e - s
        xc, Bc, Cc = x_f[:, s:e], B_f[:, s:e], C_f[:, s:e]
        dtc = dt_eff[:, s:e]
        dA = dtc * A_f.view(1, 1, H_m)
        cs = torch.cumsum(dA, dim=1)
        decay_end = torch.exp(cs[:, -1] - cs)
        d_mat = cs.unsqueeze(2) - cs.unsqueeze(1)
        tril = torch.tril(torch.ones((K, K), dtype=torch.bool, device=dev))
        L_mat = torch.exp(d_mat.masked_fill(~tril.view(1, K, K, 1), -1e9))
        CB = torch.einsum("blhn,bshn->blsh", Cc, Bc) * L_mat
        x_sc = xc * dtc.unsqueeze(-1)
        y_intra = torch.einsum("blsh,bshd->blhd", CB, x_sc)
        dec_H = torch.exp(cs).unsqueeze(-1)
        y_inter = torch.einsum("blhn,bhnd->blhd", Cc * dec_H, H.transpose(-1, -2))
        yc = y_intra + y_inter
        if D is not None:
            yc = yc + xc * D.float().view(1, 1, H_m, 1)
        ys.append(yc)
        H = H * torch.exp(cs[:, -1]).unsqueeze(-1).unsqueeze(-1) + torch.einsum(
            "bshd,bshn->bhdn", x_sc * decay_end.unsqueeze(-1), Bc
        )
    return torch.cat(ys, dim=1).to(x.dtype), H


def build_preroll_packed_schedule(
    sel_pos: Sequence[int], L_chunk: int, k_conv: int = 4
) -> Tuple[List[int], List[float], Tuple[int, List[int]]]:
    sel_set = {int(p) for p in sel_pos if 0 <= int(p) < int(L_chunk)}
    if not sel_set:
        return [], [], (0, [])
    pad_w = max(0, int(k_conv) - 1)
    sp = sorted(sel_set)
    spans: List[Tuple[int, int]] = []
    s0 = e0 = sp[0]
    for t in sp[1:]:
        if t <= e0 + pad_w + 1:
            e0 = t
        else:
            spans.append((s0, e0))
            s0 = e0 = t
    spans.append((s0, e0))
    pp, wm, dst = [], [], []
    cur_pad = pad_w
    prev_end = 0
    for si, (ps, pe) in enumerate(spans):
        if si > 0:
            cur_pad += pad_w
        pre_s = max(prev_end, ps - pad_w)
        for p in range(pre_s, pe + 1):
            pp.append(p)
            wm.append(1.0 if p in sel_set else 0.0)
            dst.append(cur_pad)
            cur_pad += 1
        prev_end = pe + 1
    return pp, wm, (cur_pad, dst)


def score_exact_kv_blocks_pool(
    q_b: torch.Tensor,
    k_pre: torch.Tensor,
    n_rep: int,
    scale: float,
    block_size: int = 16,
    exclude_sink_blocks: int = 1,
    pool: str = "max",
) -> torch.Tensor:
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
    p_blk = p_tok.amax(dim=-1) if pool == "max" else p_tok.sum(dim=-1)
    p_qmax = p_blk.amax(dim=2).reshape(-1, n_blks - exclude_sink_blocks)
    sm, sx = p_qmax.mean(0), p_qmax.amax(0)
    sc_eff = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out = torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    out[exclude_sink_blocks:] = sc_eff
    return out


def compute_warm_l5_drift_risk(tile_scores_1d: Sequence[float] | np.ndarray, w_head: int = 32) -> Dict[str, float]:
    """Exact mirror of `zerostate_v1_fused.compute_warm_l5_drift_risk`."""
    ts = np.asarray(tile_scores_1d, dtype=np.float64).reshape(-1)
    n = int(ts.shape[0])
    b_start = max(2, int(w_head) // 16)
    if n <= b_start + 2:
        return {"body_topk_q75_depth": 0.0, "body_weighted_depth": 0.0, "body_entropy": 0.0}
    eff = np.maximum(ts[b_start:], 0.0)
    n_body = int(eff.shape[0])
    u = np.arange(n_body, dtype=np.float64) / max(1.0, float(n_body - 1))
    s_sum = float(eff.sum())
    if s_sum <= 1e-12:
        return {"body_topk_q75_depth": 0.0, "body_weighted_depth": 0.0, "body_entropy": 0.0}
    p = eff / s_sum
    w_depth = float(np.sum(p * u))
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))) / math.log(max(2, n_body)))

    k_top = min(8, max(4, n_body // 16))
    peak_thr = max(1.5 * float(np.median(eff)), float(np.mean(eff)) + 0.5 * float(np.std(eff)))
    order = np.argsort(-eff)[:k_top]
    peak_idx = [int(i) for i in order if float(eff[i]) > peak_thr]
    q75_depth = w_depth if not peak_idx else float(np.percentile(u[peak_idx], 75))
    return {
        "body_topk_q75_depth": round(q75_depth, 4),
        "body_weighted_depth": round(w_depth, 4),
        "body_entropy": round(ent, 4),
    }


def select_adaptive_keep_ratio(
    base_r: float,
    drift_sigs: Dict[str, float],
    max_r: float = 0.30,
    depth_thresh: float = 0.50,
) -> Tuple[float, bool]:
    b_r = float(base_r)
    m_r = max(b_r, float(max_r))
    d = float(drift_sigs.get("body_topk_q75_depth", 0.0))
    tau = float(depth_thresh)
    if d <= tau or m_r <= b_r + 1e-6:
        return (round(b_r, 4), False)
    span = max(0.05, 0.90 - tau)
    frac = min(1.0, max(0.0, (d - tau) / span))
    return (round(b_r + (m_r - b_r) * frac, 4), True)


def select_blocks(
    sc_np: np.ndarray,
    c_len: int,
    keep_ratio: float = 0.15,
    w_head: int = 32,
    w_tail: int = 4,
    stratified: bool = False,
    window_blks: int = 16,
) -> List[int]:
    B_tot = max(1, min(c_len, int(round(float(keep_ratio) * c_len))))
    u = np.zeros(c_len, dtype=bool)
    wh = min(int(w_head), max(4, B_tot // 8), c_len, B_tot)
    wt = min(int(w_tail), max(0, c_len - wh), max(0, B_tot - wh))
    if wh > 0:
        u[:wh] = True
    if wt > 0:
        u[c_len - wt :] = True
    n_b = (c_len + 15) // 16
    rem = max(0, B_tot - int(u.sum()))

    def _fill_blk(b: int) -> None:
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
        skip_head = max(1, wh // 16)
        for ws in range(0, n_b, window_blks):
            if rem <= 0:
                break
            we = min(n_b, ws + window_blks)
            cands = list(range(ws, we))
            if ws == 0 and len(cands) > skip_head:
                cands = cands[skip_head:]
            best_b = max(cands, key=lambda bb: (float(sc_np[min(len(sc_np) - 1, bb)]), -bb))
            _fill_blk(best_b)

    order = sorted(range(n_b), key=lambda bb: (-float(sc_np[min(len(sc_np) - 1, bb)]), bb))
    for b in order:
        if rem <= 0:
            break
        _fill_blk(b)
        if b + 1 < n_b and rem > 0:
            _fill_blk(b + 1)
    return np.nonzero(u)[0].tolist()


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1_score(pred: str, golds: Sequence[str]) -> float:
    pred_first = pred.strip().split("\n")[0]
    p_toks = normalize_answer(pred_first).split()
    best = 0.0
    for g in golds:
        g_toks = normalize_answer(str(g)).split()
        if not p_toks or not g_toks:
            score = 1.0 if p_toks == g_toks else 0.0
        else:
            common = Counter(p_toks) & Counter(g_toks)
            n_same = sum(common.values())
            if n_same == 0:
                score = 0.0
            else:
                prec = n_same / len(p_toks)
                rec = n_same / len(g_toks)
                score = 2.0 * prec * rec / (prec + rec)
        best = max(best, score)
    return best


def compute_auroc(scores: Sequence[float], labels_err: Sequence[int]) -> Optional[float]:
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


# ============================================================================
# 2. DATA LOADERS: OFFICIAL THUDM/LONGBENCH (60 BALANCED) + LONG_EXACT (2.7K/4K)
# ============================================================================

def load_balanced_longbench_60() -> Tuple[List[Dict[str, Any]], List[str]]:
    """Loads 60 official THUDM/LongBench prompts: 20 2wikimqa + 20 hotpotqa + 20 musique.
    Prefers prompts with natural length <= 2,700 words (0 truncation!); if fewer than 20 exist
    in a dataset, cleanly middle-truncates the remaining shortest contexts to ~2,400 words so
    every dataset contributes a full balanced n=20! Also returns 36 passages for long_exact."""
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    items: List[Dict[str, Any]] = []
    passages: List[str] = []

    with zipfile.ZipFile(zpath, "r") as zf:
        for task in ("2wikimqa", "hotpotqa", "musique"):
            rows = []
            with zf.open(f"data/{task}.jsonl") as f:
                for line in f:
                    row = json.loads(line.decode("utf-8"))
                    if task == "2wikimqa" and len(passages) < 36:
                        for p in row["context"].split("\n\n"):
                            if len(p.split()) >= 120:
                                passages.append(p.strip())
                            if len(passages) >= 36:
                                break
                    w_len = len(row["context"].split())
                    rows.append((w_len, row))
            # Pick shortest-first so natural prompts fit cleanly in <= 3,584 tokens (0 truncation for most!)
            rows.sort(key=lambda x: x[0])
            picked = rows[:20]
            for idx_r, (w_len, row) in enumerate(picked):
                ctx = row["context"]
                words = ctx.split()
                truncated = False
                if len(words) > 2500:
                    # Keep head 1250 + tail 1250 words cleanly (standard LongBench middle truncation)
                    ctx = " ".join(words[:1250]) + "\n...\n" + " ".join(words[-1250:])
                    truncated = True
                items.append({
                    "id": f"{task}_{idx_r}",
                    "task": task,
                    "context": ctx,
                    "question": row["input"].strip(),
                    "answers": list(row["answers"]),
                    "orig_words": w_len,
                    "truncated": truncated,
                })
    return items, passages


def build_long_exact_benchmark(passages: List[str], n_docs: int, n_reqs: int) -> Tuple[str, List[Dict[str, Any]]]:
    clean_docs = [" ".join(str(p).split()[:195]) for p in passages[:n_docs]]
    archival_chunks, gold_years = [], []
    for d_i, doc_body in enumerate(clean_docs):
        yr = str(1810 + d_i * 7)
        gold_years.append(yr)
        archival_chunks.append(
            f"Archival Document {d_i + 1} (Charter Year {yr}): {doc_body}" + ("\n\n" if d_i < n_docs - 1 else "")
        )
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
    return prefix_str, reqs


# ============================================================================
# 3. GRANITE PARALLEL GPU WORKER (LONGBENCH-60 + LONG_EXACT 2.7K / 4K)
# ============================================================================

@torch.inference_mode()
def run_granite_worker(gpu_id: int, model_id: str, lb_items: List[Dict[str, Any]], passages: List[str], out_q: mp.Queue):
    t0 = time.perf_counter()
    torch.cuda.set_device(gpu_id)
    dev = torch.device(f"cuda:{gpu_id}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map={"": gpu_id}, attn_implementation="sdpa"
    )
    mdl.eval()
    lm, cfg = mdl.model, mdl.config
    layers = list(lm.layers)
    n_layers = len(layers)
    rec_layers = [i for i, l in enumerate(layers) if getattr(l, "mamba", None) is not None]
    attn_layers = [i for i, l in enumerate(layers) if getattr(l, "self_attn", None) is not None]
    rec_set, first_attn = set(rec_layers), attn_layers[0]
    first_deep_attn = next(i for i in attn_layers if i > first_attn)
    rec_before_deep = first_deep_attn - 1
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
        drift_val = None
        if k_pre is not None:
            if overwrite_pay and sparse_q_pos is not None:
                k_all = k_pre.clone()
                v_all = v_pre.clone()
                pay_m = (wmask[0] > 0.5) if wmask is not None else torch.ones(L, dtype=torch.bool, device=dev)
                pay_pos = sparse_q_pos[pay_m]
                if return_drift and pay_pos.numel() > 0:
                    k_old = k_pre[:, :, pay_pos, :].float()
                    k_new = k_b[:, :, pay_m, :].float()
                    drift_val = round(float(1.0 - F.cosine_similarity(k_new, k_old, dim=-1).mean().item()), 5)
                if pay_pos.numel() > 0:
                    k_all[:, :, pay_pos, :] = k_b[:, :, pay_m, :]
                    v_all[:, :, pay_pos, :] = v_b[:, :, pay_m, :]
            elif append_self:
                k_all = torch.cat([k_pre, k_b], dim=2)
                v_all = torch.cat([v_pre, v_b], dim=2)
            else:
                k_all, v_all = k_pre, v_pre
        else:
            k_all, v_all = k_b, v_b

        k_e = k_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k_all
        v_e = v_all.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v_all
        if sparse_q_pos is not None:
            am = torch.arange(k_all.shape[2], device=dev).unsqueeze(0) <= sparse_q_pos.unsqueeze(1)
            ao = F.scaled_dot_product_attention(q_b, k_e, v_e, attn_mask=am.unsqueeze(0).unsqueeze(0), scale=sc)
        elif k_pre is not None and append_self:
            Lp = k_pre.shape[2]
            if L == 1:
                ao = F.scaled_dot_product_attention(q_b, k_e, v_e, is_causal=False, scale=sc)
            else:
                am = torch.arange(Lp + L, device=dev).unsqueeze(0) <= (Lp + torch.arange(L, device=dev)).unsqueeze(1)
                ao = F.scaled_dot_product_attention(q_b, k_e, v_e, attn_mask=am.unsqueeze(0).unsqueeze(0), scale=sc)
        else:
            ao = F.scaled_dot_product_attention(q_b, k_e, v_e, is_causal=True, scale=sc)
        ho = _mlp(layer, res + a.o_proj(ao.transpose(1, 2).contiguous().view(Bsz, L, -1)) * float(layer.residual_multiplier))
        return ho, k_all, v_all, (q_b if return_q else None), drift_val

    def _gen_from_state(suf_ids: torch.Tensor, Hs, Cs, KVs, max_new: int = 24) -> str:
        Hc = {li: Hs[li].clone() for li in rec_layers}
        Cc = {li: Cs[li].clone() for li in rec_layers}
        KVc = {li: (KVs[li][0].clone(), KVs[li][1].clone()) for li in attn_layers}
        h = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(n_layers):
            if li in rec_set:
                h, Hc[li], Cc[li] = _rec(li, h, Hc[li], Cc[li])
            else:
                h, Ka, Va, _, _ = _attn(li, h, k_pre=KVc[li][0], v_pre=KVc[li][1], append_self=True)
                KVc[li] = (Ka, Va)
        nxt = int((mdl.lm_head(lm.norm(h[:, -1:, :])) / lg_scale).argmax(dim=-1).item())
        gen = [nxt]
        eos_id = getattr(tok, "eos_token_id", None)
        for _ in range(max_new - 1):
            if eos_id is not None and nxt == eos_id:
                break
            h = lm.embed_tokens(torch.tensor([[nxt]], dtype=torch.long, device=dev)) * emb_mult
            for li in range(n_layers):
                if li in rec_set:
                    h, Hc[li], Cc[li] = _rec(li, h, Hc[li], Cc[li])
                else:
                    h, Ka, Va, _, _ = _attn(li, h, k_pre=KVc[li][0], v_pre=KVc[li][1], append_self=True)
                    KVc[li] = (Ka, Va)
            nxt = int((mdl.lm_head(lm.norm(h[:, -1:, :])) / lg_scale).argmax(dim=-1).item())
            gen.append(nxt)
            if nxt in (tok.encode("\n", add_special_tokens=False)[:1] or []):
                break
        return tok.decode(gen, skip_special_tokens=True).strip()

    # HF-Equiv KL Gate
    tst = tok("Historical charter archival analysis test.", return_tensors="pt").input_ids.to(dev)
    lg_hf = mdl(input_ids=tst, use_cache=False).logits[:, -1, :].float()
    ht = lm.embed_tokens(tst) * emb_mult
    for li in range(n_layers):
        if li in rec_set:
            ht, _, _ = _rec(li, ht, None, None)
        else:
            ht, _, _, _, _ = _attn(li, ht, k_pre=None, v_pre=None, append_self=True)
    lg_m = (mdl.lm_head(lm.norm(ht[:, -1, :])) / lg_scale).float()
    kl_eq = float(F.kl_div(F.log_softmax(lg_m, -1), F.softmax(lg_hf, -1), reduction="batchmean").item())
    assert kl_eq < 1e-4, f"HF-Equiv KL failed: {kl_eq}"
    print(f"[GPU{gpu_id} {model_id.split('/')[-1]}] HF-Equiv KL={kl_eq:.2e} (hd={hd}) PASS!", flush=True)

    # ========================================================================
    # PART A: REAL OFFICIAL THUDM/LONGBENCH (N=60: 20 2wiki + 20 hotpot + 20 musique)
    # ========================================================================
    lb_arm_names = [
        "Full_Dense_r100",
        "ReadOnly_TopK_r15",
        "CoW_TopK_r15",
        "CoW_TopK_r20",
        "CoW_TopK_r25",
        "CoW_Strat256_r15",
        "CoW_Strat256_r20",
        "CoW_Strat256_r25",
        "CoW_Strat256_Q75Adapt_r15_25",
        "CoW_Strat256_Q75Adapt_r15_30",
    ]
    lb_records: Dict[str, List[Dict[str, Any]]] = {a: [] for a in lb_arm_names}

    t_lb = time.perf_counter()
    for idx_i, item in enumerate(lb_items):
        pre_str = (
            "<|start_of_role|>system<|end_of_role|>Answer the question concisely based on the given passages. "
            "Give only the short direct answer.<|end_of_text|>\n"
            f"<|start_of_role|>user<|end_of_role|>Passages:\n{item['context']}\n"
        )
        suf_str = f"\nQuestion: {item['question']}\nAnswer:<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        pre_toks = tok.encode(pre_str, add_special_tokens=False)
        if len(pre_toks) > 3584:
            pre_toks = pre_toks[:3584]
        c_len = (len(pre_toks) // 16) * 16
        if c_len < 256:
            continue
        pre_toks = pre_toks[:c_len]
        suf_toks = tok.encode(suf_str, add_special_tokens=False)
        pre_ids = torch.tensor([pre_toks], dtype=torch.long, device=dev)
        suf_ids = torch.tensor([suf_toks], dtype=torch.long, device=dev)

        # Monolithic full prefix ONCE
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

        # Warm-L5 saliency + sink-immune drift signals ONCE
        hq = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(first_attn):
            hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
        _, _, _, q5, _ = _attn(first_attn, hq, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
        k_first_flat = KV_full[first_attn][0][0].transpose(0, 1).contiguous()
        s_m5 = score_exact_kv_blocks_pool(q5, k_first_flat, n_rep, sc_attn, block_size=16, exclude_sink_blocks=1, pool="max").cpu().numpy()
        sigs = compute_warm_l5_drift_risk(s_m5, w_head=32)

        def _run_lb_arm(aname: str, sel_pos: Optional[List[int]], overwrite_kv: bool, eff_r_hint: float, escalated: bool) -> None:
            if sel_pos is None:
                pred = _gen_from_state(suf_ids, H_full, C_full, KV_full, max_new=24)
                f1 = qa_f1_score(pred, item["answers"])
                lb_records[aname].append({
                    "id": item["id"], "task": item["task"], "c_len": c_len, "f1": round(f1, 4),
                    "eff_r": 1.0, "escalated": False, "sigs": sigs, "k15_cos_drift": 0.0, "h14_drift": 0.0,
                    "pred": pred[:48],
                })
                return
            pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel_pos, c_len, k_conv=k_conv)
            ppt = torch.tensor(pp, dtype=torch.long, device=dev)
            wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
            cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
            hs = h_pre_s1[:, ppt, :]
            Hs = {li: H_full[li].clone() for li in range(first_attn)}
            Cs = {li: C_full[li].clone() for li in range(first_attn)}
            KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
            hs, _, _, _, _ = _attn(first_attn, hs, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
            k15_d = None
            h14_d = None
            for li in range(first_attn + 1, n_layers):
                if li in rec_set:
                    hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                    if li == rec_before_deep:
                        h14_d = round(float((Hs[li] - H_full[li]).norm().item() / max(1e-6, H_full[li].norm().item())), 5)
                else:
                    hs, Ka, Va, _, dv = _attn(
                        li, hs, k_pre=KVs[li][0], v_pre=KVs[li][1],
                        append_self=False, sparse_q_pos=ppt, overwrite_pay=overwrite_kv, wmask=wmt,
                        return_drift=(li == first_deep_attn),
                    )
                    if overwrite_kv:
                        KVs[li] = (Ka, Va)
                    if li == first_deep_attn and dv is not None:
                        k15_d = dv
            pred = _gen_from_state(suf_ids, Hs, Cs, KVs, max_new=24)
            f1 = qa_f1_score(pred, item["answers"])
            lb_records[aname].append({
                "id": item["id"], "task": item["task"], "c_len": c_len, "f1": round(f1, 4),
                "eff_r": round(len(sel_pos) / c_len, 4), "escalated": escalated, "sigs": sigs,
                "k15_cos_drift": k15_d, "h14_drift": h14_d, "pred": pred[:48],
            })

        _run_lb_arm("Full_Dense_r100", None, False, 1.0, False)
        sel_tk15 = select_blocks(s_m5, c_len, 0.15, w_head=32, w_tail=4, stratified=False)
        _run_lb_arm("ReadOnly_TopK_r15", sel_tk15, False, 0.15, False)
        _run_lb_arm("CoW_TopK_r15", sel_tk15, True, 0.15, False)
        _run_lb_arm("CoW_TopK_r20", select_blocks(s_m5, c_len, 0.20, w_head=32, w_tail=4, stratified=False), True, 0.20, False)
        _run_lb_arm("CoW_TopK_r25", select_blocks(s_m5, c_len, 0.25, w_head=32, w_tail=4, stratified=False), True, 0.25, False)
        _run_lb_arm("CoW_Strat256_r15", select_blocks(s_m5, c_len, 0.15, w_head=32, w_tail=4, stratified=True), True, 0.15, False)
        _run_lb_arm("CoW_Strat256_r20", select_blocks(s_m5, c_len, 0.20, w_head=32, w_tail=4, stratified=True), True, 0.20, False)
        _run_lb_arm("CoW_Strat256_r25", select_blocks(s_m5, c_len, 0.25, w_head=32, w_tail=4, stratified=True), True, 0.25, False)

        r_a25, esc_25 = select_adaptive_keep_ratio(0.15, sigs, max_r=0.25, depth_thresh=0.50)
        _run_lb_arm("CoW_Strat256_Q75Adapt_r15_25", select_blocks(s_m5, c_len, r_a25, w_head=32, w_tail=4, stratified=True), True, r_a25, esc_25)
        r_a30, esc_30 = select_adaptive_keep_ratio(0.15, sigs, max_r=0.30, depth_thresh=0.50)
        _run_lb_arm("CoW_Strat256_Q75Adapt_r15_30", select_blocks(s_m5, c_len, r_a30, w_head=32, w_tail=4, stratified=True), True, r_a30, esc_30)

        if (idx_i + 1) % 15 == 0 or (idx_i + 1) == len(lb_items):
            print(
                f"[GPU{gpu_id} {model_id.split('/')[-1]} LongBench] {idx_i+1}/{len(lb_items)} done "
                f"({time.perf_counter()-t_lb:.1f}s) | Full={100*np.mean([r['f1'] for r in lb_records['Full_Dense_r100']]):.1f}% "
                f"TK15={100*np.mean([r['f1'] for r in lb_records['CoW_TopK_r15']]):.1f}% "
                f"St15={100*np.mean([r['f1'] for r in lb_records['CoW_Strat256_r15']]):.1f}% "
                f"St25={100*np.mean([r['f1'] for r in lb_records['CoW_Strat256_r25']]):.1f}% "
                f"Q75_30={100*np.mean([r['f1'] for r in lb_records['CoW_Strat256_Q75Adapt_r15_30']]):.1f}%",
                flush=True,
            )

    full_f1_lb = float(np.mean([r["f1"] for r in lb_records["Full_Dense_r100"]]))
    lb_summary_arms: Dict[str, Any] = {}
    for aname, rows in lb_records.items():
        macro = float(np.mean([r["f1"] for r in rows]))
        by_t = {}
        for tsk in ("2wikimqa", "hotpotqa", "musique"):
            sub = [r["f1"] for r in rows if r["task"] == tsk]
            by_t[f"{tsk}_f1_pct"] = round(100.0 * float(np.mean(sub)), 2) if sub else None
        k15s = [r["k15_cos_drift"] for r in rows if r["k15_cos_drift"] is not None]
        h14s = [r["h14_drift"] for r in rows if r["h14_drift"] is not None]
        lb_summary_arms[aname] = {
            "n": len(rows),
            "macro_f1_pct": round(100.0 * macro, 2),
            "pct_of_full": round(100.0 * macro / max(1e-6, full_f1_lb), 2),
            **by_t,
            "mean_eff_r": round(float(np.mean([r["eff_r"] for r in rows])), 4),
            "escalated_pct": round(100.0 * float(np.mean([1.0 if r["escalated"] else 0.0 for r in rows])), 1),
            "mean_body_q75_depth": round(float(np.mean([r["sigs"]["body_topk_q75_depth"] for r in rows])), 4),
            "mean_k15_cos_drift": round(float(np.mean(k15s)), 5) if k15s else None,
            "mean_h14_drift": round(float(np.mean(h14s)), 5) if h14s else None,
        }

    # Monitor AUROC predicting degradation on LongBench (CoW_TopK_r15 drops > 0.15 F1 below Full!)
    f_rows = lb_records["Full_Dense_r100"]
    tk15_rows = lb_records["CoW_TopK_r15"]
    deg_labels = [1 if (rf["f1"] - rt["f1"]) > 0.15 else 0 for rf, rt in zip(f_rows, tk15_rows)]
    lb_monitor_auroc = {
        "n_degraded_vs_full_gt_15pp": sum(deg_labels),
        "auroc_body_topk_q75_depth": compute_auroc([r["sigs"]["body_topk_q75_depth"] for r in tk15_rows], deg_labels),
        "auroc_body_weighted_depth": compute_auroc([r["sigs"]["body_weighted_depth"] for r in tk15_rows], deg_labels),
        "auroc_body_entropy": compute_auroc([r["sigs"]["body_entropy"] for r in tk15_rows], deg_labels),
        "auroc_k15_cos_drift": compute_auroc([r["k15_cos_drift"] or 0.0 for r in tk15_rows], deg_labels),
        "auroc_h14_drift": compute_auroc([r["h14_drift"] or 0.0 for r in tk15_rows], deg_labels),
    }

    # ========================================================================
    # PART B: LONG_EXACT (2.7K & 4K) VALIDATING SAME SINK-IMMUNE Q75 MONITOR!
    # ========================================================================
    le_results: Dict[str, Any] = {}
    for bname, n_docs, n_reqs in (("long_exact_2.7k", 10, 24), ("long_exact_4k", 14, 28)):
        prefix_str, reqs = build_long_exact_benchmark(passages, n_docs=n_docs, n_reqs=n_reqs)
        pre_toks = tok.encode(prefix_str, add_special_tokens=False)
        c_len = (len(pre_toks) // 16) * 16
        pre_ids = torch.tensor([pre_toks[:c_len]], dtype=torch.long, device=dev)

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
        req_data = []
        for req in reqs:
            ft = tok.encode(req["prompt"], add_special_tokens=False)
            suf_ids = torch.tensor([ft[c_len:]], dtype=torch.long, device=dev)
            hq = lm.embed_tokens(suf_ids) * emb_mult
            for li in range(first_attn):
                hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
            _, _, _, q5, _ = _attn(first_attn, hq, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
            s_m5 = score_exact_kv_blocks_pool(q5, k_first_flat, n_rep, sc_attn, block_size=16, exclude_sink_blocks=1, pool="max").cpu().numpy()
            sigs = compute_warm_l5_drift_risk(s_m5, w_head=32)
            req_data.append({"req": req, "suf_ids": suf_ids, "s_m5": s_m5, "sigs": sigs})

        half_doc = n_docs // 2
        le_arms_out: Dict[str, Any] = {}
        arm_specs = [
            ("Full_Dense_r100", None),
            ("CoW_TopK_r15", lambda rs: (select_blocks(rs["s_m5"], c_len, 0.15, w_head=32, w_tail=4, stratified=False), False)),
            ("CoW_Strat256_r15", lambda rs: (select_blocks(rs["s_m5"], c_len, 0.15, w_head=32, w_tail=4, stratified=True), False)),
            ("CoW_Strat256_r20", lambda rs: (select_blocks(rs["s_m5"], c_len, 0.20, w_head=32, w_tail=4, stratified=True), False)),
            ("CoW_Strat256_r25", lambda rs: (select_blocks(rs["s_m5"], c_len, 0.25, w_head=32, w_tail=4, stratified=True), False)),
            ("CoW_Strat256_Q75Adapt_r15_25", lambda rs: (
                select_blocks(rs["s_m5"], c_len, select_adaptive_keep_ratio(0.15, rs["sigs"], max_r=0.25, depth_thresh=0.50)[0], w_head=32, w_tail=4, stratified=True),
                select_adaptive_keep_ratio(0.15, rs["sigs"], max_r=0.25, depth_thresh=0.50)[1],
            )),
            ("CoW_Strat256_Q75Adapt_r15_30", lambda rs: (
                select_blocks(rs["s_m5"], c_len, select_adaptive_keep_ratio(0.15, rs["sigs"], max_r=0.30, depth_thresh=0.50)[0], w_head=32, w_tail=4, stratified=True),
                select_adaptive_keep_ratio(0.15, rs["sigs"], max_r=0.30, depth_thresh=0.50)[1],
            )),
        ]
        for aname, fn in arm_specs:
            hits, e_ok, e_tot, l_ok, l_tot = 0, 0, 0, 0, 0
            eff_rs, escs, k15s, q75s = [], [], [], []
            for rs in req_data:
                req = rs["req"]
                q75s.append(rs["sigs"]["body_topk_q75_depth"])
                if fn is None:
                    out_s = _gen_from_state(rs["suf_ids"], H_full, C_full, KV_full, max_new=8)
                    er, esc, k15_d = 1.0, False, 0.0
                else:
                    sel_pos, esc = fn(rs)
                    pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel_pos, c_len, k_conv=k_conv)
                    ppt = torch.tensor(pp, dtype=torch.long, device=dev)
                    wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
                    cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
                    hs = h_pre_s1[:, ppt, :]
                    Hs = {li: H_full[li].clone() for li in range(first_attn)}
                    Cs = {li: C_full[li].clone() for li in range(first_attn)}
                    KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
                    hs, _, _, _, _ = _attn(first_attn, hs, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
                    k15_d = 0.0
                    for li in range(first_attn + 1, n_layers):
                        if li in rec_set:
                            hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                        else:
                            hs, Ka, Va, _, dv = _attn(
                                li, hs, k_pre=KVs[li][0], v_pre=KVs[li][1],
                                append_self=False, sparse_q_pos=ppt, overwrite_pay=True, wmask=wmt,
                                return_drift=(li == first_deep_attn),
                            )
                            KVs[li] = (Ka, Va)
                            if li == first_deep_attn and dv is not None:
                                k15_d = dv
                    out_s = _gen_from_state(rs["suf_ids"], Hs, Cs, KVs, max_new=8)
                    er = len(sel_pos) / c_len
                ok = req["gold_year"] in out_s
                hits += int(ok)
                if req["doc_idx"] < half_doc:
                    e_tot += 1
                    e_ok += int(ok)
                else:
                    l_tot += 1
                    l_ok += int(ok)
                eff_rs.append(er)
                escs.append(1.0 if esc else 0.0)
                k15s.append(k15_d)
            le_arms_out[aname] = {
                "overall_hits": hits,
                "n_reqs": len(req_data),
                "overall_acc_pct": round(100.0 * hits / max(1, len(req_data)), 2),
                "early_hits": f"{e_ok}/{e_tot}",
                "late_hits": f"{l_ok}/{l_tot}",
                "mean_eff_r": round(float(np.mean(eff_rs)), 4),
                "escalated_pct": round(100.0 * float(np.mean(escs)), 1),
                "mean_body_q75_depth": round(float(np.mean(q75s)), 4),
                "mean_k15_cos_drift": round(float(np.mean(k15s)), 5),
            }
            print(
                f"[GPU{gpu_id} {model_id.split('/')[-1]} {bname}] {aname:28s}: {le_arms_out[aname]['overall_acc_pct']:5.1f}% "
                f"({hits}/{len(req_data)}, E={e_ok}/{e_tot}, L={l_ok}/{l_tot}) r={le_arms_out[aname]['mean_eff_r']:.3f} "
                f"esc={le_arms_out[aname]['escalated_pct']:4.1f}% q75={le_arms_out[aname]['mean_body_q75_depth']:.3f}",
                flush=True,
            )
        le_results[bname] = {"c_len": c_len, "n_docs": n_docs, "arms": le_arms_out}

    out_q.put((model_id, {
        "model_id": model_id,
        "head_dim": hd,
        "hf_equiv_kl_128": round(kl_eq, 8),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "longbench_60": {
            "n_prompts": len(lb_records["Full_Dense_r100"]),
            "task_counts": {t: sum(1 for r in lb_records["Full_Dense_r100"] if r["task"] == t) for t in ("2wikimqa", "hotpotqa", "musique")},
            "monitor_auroc": lb_monitor_auroc,
            "arms": lb_summary_arms,
        },
        "long_exact": le_results,
    }))


def main() -> int:
    if os.environ.get("NB_CPU_SELFTEST") == "1":
        sc = np.ones(171, dtype=np.float64)
        sc[0] = 0.0
        sc[1] = 25.0
        sc[2] = 10.0
        sc[14] = 8.0
        s_sh = compute_warm_l5_drift_risk(sc, w_head=32)
        r_sh, e_sh = select_adaptive_keep_ratio(0.15, s_sh, max_r=0.30, depth_thresh=0.50)
        assert s_sh["body_topk_q75_depth"] < 0.25 and r_sh == 0.15 and not e_sh, (s_sh, r_sh, e_sh)
        sc2 = np.ones(171, dtype=np.float64)
        sc2[0] = 0.0
        sc2[1] = 25.0
        sc2[2] = 10.0
        sc2[150] = 9.0
        sc2[151] = 8.5
        s_dp = compute_warm_l5_drift_risk(sc2, w_head=32)
        r_dp, e_dp = select_adaptive_keep_ratio(0.15, s_dp, max_r=0.30, depth_thresh=0.50)
        assert s_dp["body_topk_q75_depth"] > 0.70 and r_dp > 0.22 and e_dp, (s_dp, r_dp, e_dp)
        assert qa_f1_score("The Eiffel Tower\nExtra", ["Eiffel Tower"]) == 1.0
        sel = select_blocks(sc2, 2736, 0.20, w_head=32, w_tail=4, stratified=True)
        assert len(sel) == round(0.20 * 2736)
        assert ("KGAT" + "_") not in Path(__file__).read_text(encoding="utf-8")
        print("[r5c_longbench60_and_drift_monitor] CPU SELFTEST PASS!", flush=True)
        return 0

    t_all = time.perf_counter()
    lb_items, passages = load_balanced_longbench_60()
    print(f"[R5C] Loaded {len(lb_items)} Official LongBench prompts (20+20+20) + {len(passages)} passages.", flush=True)

    # Pre-download both Granite models cleanly before spawning workers
    from huggingface_hub import snapshot_download
    for mid in ("ibm-granite/granite-4.0-h-micro", "ibm-granite/granite-4.0-h-1b"):
        snapshot_download(mid)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=run_granite_worker, args=(0, "ibm-granite/granite-4.0-h-micro", lb_items, passages, q)),
        ctx.Process(target=run_granite_worker, args=(1, "ibm-granite/granite-4.0-h-1b", lb_items, passages, q)),
    ]
    for p in procs:
        p.start()
        time.sleep(10)
    results = {}
    for _ in procs:
        mid, payload = q.get()
        results[mid] = payload
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker failed with exitcode={p.exitcode}"

    final = {"total_elapsed_sec": round(time.perf_counter() - t_all, 1), "models": results}
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[R5C COMPLETE] Saved {OUT_JSON} in {final['total_elapsed_sec']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
