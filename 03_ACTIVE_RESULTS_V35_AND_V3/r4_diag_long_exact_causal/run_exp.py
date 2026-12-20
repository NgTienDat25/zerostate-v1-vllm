#!/usr/bin/env python3
"""2-Minute 8-Arm Causal Diagnostic for `long_exact_prefix_crossover` (2xT4 Parallel).
Isolates Stage-0 Selection (H1a Jensen 1,808x centroid needle dilution + H1b Cold-Mamba NoPE depth drift)
vs Stage-2 Mamba replay (H2b) on exact `granite-4.0-h-1b` (GPU 0) and `granite-4.0-h-micro` (GPU 1).
Zero vLLM install/prewarm needed (~2-3 min total wall-clock!).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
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

OUT_JSON = Path("/kaggle/working/r4_diag_long_exact_causal_results.json")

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


def quantize_tiles_int8(k_full: torch.Tensor, block_size: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
    # k_full: [L, H_kv, hd]
    n_blks = k_full.shape[0] // block_size
    kt = k_full[: n_blks * block_size].view(n_blks, block_size, k_full.shape[1], k_full.shape[2])
    means = kt.float().mean(dim=1)
    sc = means.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = (means / sc).round().clamp(-127, 127).to(torch.int8)
    return q, sc.to(torch.float16)


def score_int8_centroids(
    q_b: torch.Tensor, cq: torch.Tensor, cs: torch.Tensor, n_rep: int, scale: float, exclude_sink: int = 1
) -> torch.Tensor:
    q = q_b[0] if q_b.ndim == 4 else q_b  # [H_q, L_q, hd]
    H_q, L_q, hd = q.shape
    H_kv = H_q // n_rep
    n_blks = cq.shape[0]
    c_f = cq[exclude_sink:].float() * cs[exclude_sink:].float()
    q_g = q.float().view(H_kv, n_rep, L_q, hd)
    logits = torch.einsum("hrqd,thd->hrqt", q_g, c_f) * float(scale)
    p = torch.softmax(logits, dim=-1).amax(dim=2).reshape(-1, c_f.shape[0])
    sm, sx = p.mean(0), p.amax(0)
    sc_eff = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out = torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    out[exclude_sink:] = sc_eff
    return out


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
    H_kv = H_q // n_rep
    n_blks = k_pre.shape[0] // block_size
    s_tok = exclude_sink_blocks * block_size
    k_eff = k_pre[s_tok : n_blks * block_size].float()
    q_g = q.float().view(H_kv, n_rep, L_q, hd)
    logits = torch.einsum("hrqd,khd->hrqk", q_g, k_eff) * float(scale)
    p_tok = torch.softmax(logits, dim=-1).view(H_kv, n_rep, L_q, n_blks - exclude_sink_blocks, block_size)
    p_blk = p_tok.amax(dim=-1) if pool == "max" else p_tok.sum(dim=-1)
    p_qmax = p_blk.amax(dim=2).reshape(-1, n_blks - exclude_sink_blocks)
    sm, sx = p_qmax.mean(0), p_qmax.amax(0)
    sc_eff = 0.5 * (sm / sm.mean().clamp(min=1e-8)) + 0.5 * (sx / sx.mean().clamp(min=1e-8))
    out = torch.zeros((n_blks,), dtype=torch.float32, device=q.device)
    out[exclude_sink_blocks:] = sc_eff
    return out


def select_blocks(
    sc_np: np.ndarray,
    c_len: int,
    keep_ratio: float = 0.15,
    w_head: int = 32,
    w_tail: int = 4,
    stratified: bool = False,
    dilate_right: bool = True,
    window_blks: int = 16,
    force_blks: Optional[Sequence[int]] = None,
    periodic_anchors: bool = False,
) -> List[int]:
    B_tot = max(1, min(c_len, int(round(keep_ratio * c_len))))
    u = np.zeros(c_len, dtype=bool)
    wh = min(w_head, c_len)
    wt = min(w_tail, max(0, c_len - wh))
    if wh > 0:
        u[:wh] = True
    if wt > 0:
        u[c_len - wt :] = True
    if periodic_anchors:
        for pos in range(256, c_len - 16, 256):
            u[pos : min(c_len, pos + 4)] = True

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

    if force_blks:
        for fb in force_blks:
            _fill_blk(int(fb))

    if stratified:
        for ws in range(0, n_b, window_blks):
            we = min(n_b, ws + window_blks)
            cands = list(range(ws, we))
            if ws == 0 and len(cands) > 1:
                cands = cands[1:]
            best_b = max(cands, key=lambda bb: (float(sc_np[min(len(sc_np) - 1, bb)]), -bb))
            _fill_blk(best_b)

    order = sorted(range(n_b), key=lambda bb: (-float(sc_np[min(len(sc_np) - 1, bb)]), bb))
    for b in order:
        if rem <= 0:
            break
        _fill_blk(b)
        if dilate_right and b + 1 < n_b and rem > 0:
            _fill_blk(b + 1)

    return np.nonzero(u)[0].tolist()


def z_detrend_windows(sc_np: np.ndarray, win: int = 16) -> np.ndarray:
    out = np.zeros_like(sc_np, dtype=np.float64)
    n = len(sc_np)
    for ws in range(1, n, win):
        we = min(n, ws + win)
        seg = sc_np[ws:we].astype(np.float64)
        mu = float(seg.mean())
        sd = float(seg.std()) + 1e-6
        out[ws:we] = (seg - mu) / sd
    out[0] = -1e9
    return out


def load_24_long_exact_prompts() -> Tuple[str, List[Dict[str, Any]], List[str]]:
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
                    if len(rag_passages) >= 36:
                        break
                if len(rag_passages) >= 36:
                    break
    clean_docs = [" ".join(str(p).split()[:195]) for p in rag_passages[:10]]
    archival_chunks, gold_years = [], []
    for d_i, doc_body in enumerate(clean_docs):
        yr = str(1810 + d_i * 7)
        gold_years.append(yr)
        archival_chunks.append(f"Archival Document {d_i + 1} (Charter Year {yr}): {doc_body}" + ("\n\n" if d_i < 9 else ""))
    long_sys = "You are a precise historical analyst. Answer with the exact 4-digit Charter Year from the requested Archival Document."
    long_prefix_body = "The following are archival reference documents.\n" + "".join(archival_chunks)
    prefix_str = (
        f"<|start_of_role|>system<|end_of_role|>{long_sys}<|end_of_text|>\n"
        f"<|start_of_role|>user<|end_of_role|>{long_prefix_body}"
    )
    reqs = []
    for i in range(24):
        doc_i = i % 10
        yr = gold_years[doc_i]
        suf = (
            f"\nQuestion {i + 1}: What exact 4-digit Charter Year is listed for Archival Document {doc_i + 1} above? "
            f"Answer with the 4-digit year only.<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        )
        reqs.append({"req_idx": i, "doc_idx": doc_i, "gold_year": yr, "prompt": prefix_str + suf})
    return prefix_str, reqs, gold_years


@torch.inference_mode()
def run_model_diag(gpu_id: int, model_id: str, prefix_str: str, reqs: List[Dict[str, Any]], gold_years: List[str], out_q: mp.Queue):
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
    probe_layers = [15, 25]
    m0 = layers[rec_layers[0]].mamba
    n_rec_h, rd1, rd2, k_conv = int(m0.num_heads), int(m0.head_dim), int(m0.ssm_state_size), int(m0.conv_kernel_size)
    n_ah, n_kvh = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(layers[first_attn].self_attn, "head_dim", cfg.hidden_size // n_ah))
    n_rep = n_ah // n_kvh
    emb_mult = float(getattr(cfg, "embedding_multiplier", 1.0))
    lg_scale = float(getattr(cfg, "logits_scaling", 1.0))
    dtype = lm.embed_tokens.weight.dtype

    # Exact prefix boundary matching vLLM block_size=16 exact prefix hit!
    toks0 = tok.encode(reqs[0]["prompt"], add_special_tokens=False)
    toks1 = tok.encode(reqs[1]["prompt"], add_special_tokens=False)
    lcp = 0
    while lcp < min(len(toks0), len(toks1)) and toks0[lcp] == toks1[lcp]:
        lcp += 1
    c_len = (lcp // 16) * 16
    n_blks = c_len // 16
    pre_ids = torch.tensor([toks0[:c_len]], dtype=torch.long, device=dev)

    # Locate exact ground-truth token span & blocks for each document header ("Archival Document {d+1} (Charter Year {yr}):")
    hdr_blks: Dict[int, List[int]] = {}
    pre_toks_list = toks0[:c_len]
    for d_i in range(10):
        yr = gold_years[d_i]
        pat = tok.encode(f"Archival Document {d_i + 1} (Charter Year {yr})", add_special_tokens=False)
        # Fallback to searching Charter Year {yr}
        pat2 = tok.encode(f"Charter Year {yr}", add_special_tokens=False)
        found_pos = None
        for p_use in (pat, pat2):
            m_len = len(p_use)
            for pos in range(0, c_len - m_len + 1):
                if pre_toks_list[pos : pos + m_len] == p_use:
                    found_pos = (pos, pos + m_len - 1)
                    break
            if found_pos is not None:
                break
        if found_pos is None:
            # decode search fallback
            for b in range(n_blks):
                txt_b = tok.decode(pre_toks_list[b * 16 : min(c_len, (b + 2) * 16)])
                if yr in txt_b:
                    found_pos = (b * 16, min(c_len - 1, (b + 1) * 16))
                    break
        assert found_pos is not None, f"Could not locate doc {d_i} year {yr}"
        hdr_blks[d_i] = sorted({found_pos[0] // 16, found_pos[1] // 16})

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

    def _attn(li, h, k_pre=None, v_pre=None, append_self=True, sparse_q_pos=None, overwrite_pay=False, wmask=None, return_q=False):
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
        if overwrite_pay and sparse_q_pos is not None:
            Ka, Va = k_pre.clone(), v_pre.clone()
            pay = (wmask[0] > 0.5) if wmask is not None else torch.ones((L,), dtype=torch.bool, device=dev)
            Ka[:, :, sparse_q_pos[pay], :] = k_b[:, :, pay, :]
            Va[:, :, sparse_q_pos[pay], :] = v_b[:, :, pay, :]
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
        return h_out, Ka, Va, (q_b if return_q else None)

    # ---- Step 1: Run monolithic exact prefix ONCE to cache exact KV, centroids, full H/C, and Stage-1 h_pre! ----
    H_full: Dict[int, torch.Tensor] = {}
    C_full: Dict[int, torch.Tensor] = {}
    KV_full: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    h = lm.embed_tokens(pre_ids) * emb_mult
    h_pre_s1 = None
    for li in range(n_layers):
        if li in rec_set:
            h, H_full[li], C_full[li] = _rec(li, h, None, None)
            if li == first_attn - 1:
                h_pre_s1 = h.detach().clone()
        else:
            h, Ka, Va, _ = _attn(li, h, k_pre=None, v_pre=None, append_self=True)
            KV_full[li] = (Ka.detach().clone(), Va.detach().clone())

    cents: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    k_flat: Dict[int, torch.Tensor] = {}
    for li in (first_attn, 15, 25):
        kf = KV_full[li][0][0].transpose(0, 1).contiguous()  # [C, H_kv, hd]
        k_flat[li] = kf
        cents[li] = quantize_tiles_int8(kf, 16)

    def _gen_from_state(suf_ids: torch.Tensor, Hs, Cs, KVs, max_toks: int = 8) -> str:
        Hm = {k: v.clone() for k, v in Hs.items()}
        Cm = {k: v.clone() for k, v in Cs.items()}
        KVm = {k: (v[0].clone(), v[1].clone()) for k, v in KVs.items()}
        h_s = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(n_layers):
            if li in rec_set:
                h_s, Hm[li], Cm[li] = _rec(li, h_s, Hm[li], Cm[li])
            else:
                h_s, Ka, Va, _ = _attn(li, h_s, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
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
                    hd_t, Ka, Va, _ = _attn(li, hd_t, k_pre=KVm[li][0], v_pre=KVm[li][1], append_self=True)
                    KVm[li] = (Ka, Va)
            lg = mdl.lm_head(lm.norm(hd_t[:, -1:, :])).float()[:, -1, :] / lg_scale
            gen_ids.append(int(lg.argmax(-1).item()))
        return tok.decode(gen_ids, skip_special_tokens=True)

    # Precompute ALL probe signals for every req ONCE (fast!)
    req_signals: List[Dict[str, Any]] = []
    sc_attn = float(getattr(layers[first_attn].self_attn, "scaling", getattr(cfg, "attention_multiplier", hd ** -0.5)))
    for req in reqs:
        full_t = tok.encode(req["prompt"], add_special_tokens=False)
        suf_ids = torch.tensor([full_t[c_len:]], dtype=torch.long, device=dev)
        # Stage 1 warm suffix through 0..first_attn
        hq = lm.embed_tokens(suf_ids) * emb_mult
        for li in range(first_attn):
            hq, _, _ = _rec(li, hq, H_full[li], C_full[li])
        hq, _, _, q5 = _attn(first_attn, hq, k_pre=KV_full[first_attn][0], v_pre=KV_full[first_attn][1], append_self=True, return_q=True)
        # Stage 0 cold Mamba 6..25
        q15 = q25 = None
        for li in range(first_attn + 1, 26):
            if li in rec_set:
                hq, _, _ = _rec(li, hq, None, None)
            elif li == 15:
                hq, _, _, q15 = _attn(li, hq, k_pre=KV_full[li][0], v_pre=KV_full[li][1], append_self=True, return_q=True)
            elif li == 25:
                xn25 = layers[25].input_layernorm(hq)
                q25 = layers[25].self_attn.q_proj(xn25).view(1, hq.shape[1], n_ah, hd).transpose(1, 2)
                break
        # Compute every probe score vector on CPU numpy
        s_c5 = score_int8_centroids(q5, cents[first_attn][0], cents[first_attn][1], n_rep, sc_attn).cpu().numpy()
        s_c15 = score_int8_centroids(q15, cents[15][0], cents[15][1], n_rep, sc_attn).cpu().numpy()
        s_c25 = score_int8_centroids(q25, cents[25][0], cents[25][1], n_rep, sc_attn).cpu().numpy()
        s_m5 = score_exact_kv_blocks_pool(q5, k_flat[first_attn], n_rep, sc_attn, pool="max").cpu().numpy()
        s_m15 = score_exact_kv_blocks_pool(q15, k_flat[15], n_rep, sc_attn, pool="max").cpu().numpy()
        s_m25 = score_exact_kv_blocks_pool(q25, k_flat[25], n_rep, sc_attn, pool="max").cpu().numpy()
        s_s15 = score_exact_kv_blocks_pool(q15, k_flat[15], n_rep, sc_attn, pool="sum").cpu().numpy()
        s_s25 = score_exact_kv_blocks_pool(q25, k_flat[25], n_rep, sc_attn, pool="sum").cpu().numpy()
        req_signals.append({
            "req": req,
            "suf_ids": suf_ids,
            "c15_25": 0.5 * (s_c15 + s_c25),
            "c5_15_25_z": (z_detrend_windows(s_c5) + z_detrend_windows(s_c15) + z_detrend_windows(s_c25)) / 3.0,
            "m15_25": 0.5 * (s_m15 + s_m25),
            "s15_25": 0.5 * (s_s15 + s_s25),
            "m5": s_m5,
            "m5_15_25": (s_m5 + s_m15 + s_m25) / 3.0,
        })

    def _run_stage2_and_eval(arm_name: str, sel_fn, overwrite_kv: bool = False) -> Dict[str, Any]:
        outs, ok03, ok49, rec03, rec49 = [], 0, 0, 0, 0
        q_lists = []
        for rs in req_signals:
            req = rs["req"]
            doc_i = req["doc_idx"]
            yr = req["gold_year"]
            if sel_fn is None:
                # A0 Full Dense
                txt = _gen_from_state(rs["suf_ids"], H_full, C_full, KV_full)
                hit_hdr = True
            else:
                sel_pos = sel_fn(rs, hdr_blks[doc_i])
                sel_bset = {p // 16 for p in sel_pos}
                hit_hdr = all(b in sel_bset for b in hdr_blks[doc_i])
                if sel_bset:
                    q_lists.append(np.percentile(sorted(sel_bset), [25, 50, 75]))
                pp, wm, (Lp, dst) = build_preroll_packed_schedule(sel_pos, c_len, k_conv=k_conv)
                ppt = torch.tensor(pp, dtype=torch.long, device=dev)
                wmt = torch.tensor(wm, dtype=torch.float32, device=dev).unsqueeze(0)
                cmap = (Lp, torch.tensor(dst, dtype=torch.long, device=dev))
                hs = h_pre_s1[:, ppt, :]
                Hs = {li: H_full[li].clone() for li in range(first_attn)}
                Cs = {li: C_full[li].clone() for li in range(first_attn)}
                KVs = {li: (KV_full[li][0].clone(), KV_full[li][1].clone()) for li in attn_layers}
                # Layer first_attn read-only
                hs, _, _, _ = _attn(first_attn, hs, k_pre=KVs[first_attn][0], v_pre=KVs[first_attn][1], append_self=False, sparse_q_pos=ppt)
                for li in range(first_attn + 1, n_layers):
                    if li in rec_set:
                        hs, Hs[li], Cs[li] = _rec(li, hs, None, None, cmap=cmap, first_zero=True, wmask=wmt)
                    else:
                        hs, Ka, Va, _ = _attn(
                            li, hs, k_pre=KVs[li][0], v_pre=KVs[li][1],
                            append_self=False, sparse_q_pos=ppt, overwrite_pay=overwrite_kv, wmask=wmt,
                        )
                        if overwrite_kv:
                            KVs[li] = (Ka, Va)
                txt = _gen_from_state(rs["suf_ids"], Hs, Cs, KVs)
            ok = yr in txt
            outs.append({"req": req["req_idx"], "doc": doc_i, "gold": yr, "ok": ok, "hdr": hit_hdr, "out": txt[:32]})
            if doc_i <= 3:
                ok03 += int(ok)
                rec03 += int(hit_hdr)
            else:
                ok49 += int(ok)
                rec49 += int(hit_hdr)
        q_mean = [round(float(x), 1) for x in np.mean(q_lists, axis=0)] if q_lists else None
        res = {
            "arm": arm_name,
            "overall_hits": ok03 + ok49,
            "overall_acc_pct": round(100.0 * (ok03 + ok49) / 24.0, 2),
            "doc0_3_hits": ok03,
            "doc4_9_hits": ok49,
            "hdr_recall_doc0_3": round(rec03 / 12.0, 3),
            "hdr_recall_doc4_9": round(rec49 / 12.0, 3),
            "sel_blk_q25_q50_q75_mean": q_mean,
            "samples": outs,
        }
        print(
            f"[GPU{gpu_id} {model_id.split('/')[-1]}] {arm_name:28s}: "
            f"all={ok03+ok49:2d}/24 ({res['overall_acc_pct']:5.1f}%) | "
            f"d0-3={ok03:2d}/12 d4-9={ok49:2d}/12 | hdr_rec=({res['hdr_recall_doc0_3']:.2f}, {res['hdr_recall_doc4_9']:.2f}) | q={q_mean}",
            flush=True,
        )
        return res

    arms = [
        ("A0_Full_Dense_Oracle", None, False),
        ("A1_R4v3_INT8_Strat_wh4", lambda rs, hb: select_blocks(rs["c15_25"], c_len, 0.15, w_head=4, w_tail=4, stratified=True, dilate_right=True), False),
        ("A2_Oracle_Header_wh32", lambda rs, hb: select_blocks(rs["c15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True, force_blks=hb), False),
        ("A3a_ExactKV_MaxPool_L15_25", lambda rs, hb: select_blocks(rs["m15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True), False),
        ("A3b_ExactKV_SumPool_L15_25", lambda rs, hb: select_blocks(rs["s15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True), False),
        ("A4_WarmL5_ExactKV_MaxOnly", lambda rs, hb: select_blocks(rs["m5"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True), False),
        ("A5a_WarmL5_L15_25_Max_TopK", lambda rs, hb: select_blocks(rs["m5_15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True), False),
        ("A5b_WarmL5_L15_25_Max_Strat", lambda rs, hb: select_blocks(rs["m5_15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=True, dilate_right=True), False),
        ("A6_INT8_L5_15_25_ZDetrend", lambda rs, hb: select_blocks(rs["c5_15_25_z"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True), False),
        ("A7a_Oracle_KV_Refresh", lambda rs, hb: select_blocks(rs["c15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True, force_blks=hb), True),
        ("A7b_Oracle_PeriodicAnchors", lambda rs, hb: select_blocks(rs["c15_25"], c_len, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True, force_blks=hb, periodic_anchors=True), False),
    ]

    arm_res = {}
    for name, fn, ov in arms:
        arm_res[name] = _run_stage2_and_eval(name, fn, overwrite_kv=ov)

    out_q.put((model_id, {"c_len": c_len, "n_blks": n_blks, "hdr_blks": hdr_blks, "elapsed_sec": round(time.perf_counter() - t0, 1), "arms": arm_res}))


def main() -> int:
    if os.environ.get("NB_CPU_SELFTEST") == "1":
        sc = np.linspace(1.0, 0.1, 171)
        sel = select_blocks(sc, 2736, 0.15, w_head=32, w_tail=4, stratified=False, dilate_right=True)
        assert len(sel) == round(0.15 * 2736)
        q = torch.randn(1, 16, 8, 64)
        k = torch.randn(256, 4, 64)
        out = score_exact_kv_blocks_pool(q, k, 4, 64**-0.5)
        assert out.shape == (16,) and float(out[0]) == 0.0
        print("[r4_diag_long_exact_causal] CPU SELFTEST PASS!", flush=True)
        return 0

    t_all = time.perf_counter()
    prefix_str, reqs, gold_years = load_24_long_exact_prompts()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=run_model_diag, args=(0, "ibm-granite/granite-4.0-h-1b", prefix_str, reqs, gold_years, q)),
        ctx.Process(target=run_model_diag, args=(1, "ibm-granite/granite-4.0-h-micro", prefix_str, reqs, gold_years, q)),
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in procs:
        mid, payload = q.get()
        results[mid] = payload
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"Worker exited with {p.exitcode}"
    final = {"total_elapsed_sec": round(time.perf_counter() - t_all, 1), "models": results}
    OUT_JSON.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[DIAG COMPLETE] Saved {OUT_JSON} in {final['total_elapsed_sec']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
