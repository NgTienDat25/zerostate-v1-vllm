#!/usr/bin/env python3
"""Auto-generate all Gate F1-F4 Markdown tables directly from raw R4 live JSON & F4 dry-run JSON.
Guarantees 0.00 transcription drift between raw GPU JSON artifacts and V3_5_SINGLE_BINARY_VLLM_REPORT.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


WL_ORDER = [
    ("short_prefix_agent_51250", "#51250 Short Agent (~247 tok)"),
    ("shifted_multiturn_45238", "#45238 Multi-Turn (~210 tok)"),
    ("long_exact_prefix_crossover", "Long Exact Prefix (~2,777 tok)"),
    ("reordered_rag_4k", "Reordered RAG 4K (~3,675 tok)"),
]

MODEL_LABELS = {
    "granite_4_h_1b": "granite-4.0-h-1b (GPU 0)",
    "granite_4_h_micro": "granite-4.0-h-micro (GPU 1)",
}


def _fmt(v: Any, digits: int = 2, suffix: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, int):
        return f"{v:,}{suffix}"
    if isinstance(v, float):
        return f"{v:.{digits}f}{suffix}"
    return f"{v}{suffix}"


def _esc_md(s: Any, max_len: int = 44) -> str:
    txt = str(s or "").replace("\r", " ").replace("\n", "\\n").replace("|", "\\|").strip()
    if len(txt) > max_len:
        txt = txt[: max_len - 1] + "…"
    return f"`{txt}`"


def build_tables_markdown(r4: Dict[str, Any], dry: Dict[str, Any] | None = None) -> str:
    lv = r4["live_vllm_single_binary_results"]
    models = [m for m in ("granite_4_h_1b", "granite_4_h_micro") if m in lv] + [
        m for m in lv if m not in ("granite_4_h_1b", "granite_4_h_micro")
    ]
    lines: List[str] = []

    # ---- TABLE F1 ----
    lines.append("### Bảng F1 — Live Single-Binary Parity, Capacity, VRAM & Zero-Confound (vLLM 0.35.0 Live)")
    lines.append("")
    lines.append(
        "| Model | `bs=hash=align=16` & `no_split` | Stock KV Cap (tok) | Fused KV Cap (tok) | Live Cap Gain | `ΔCUDA Alloc` | INT8 Centroid (% KV) | Live Parity KL & Top-1 | Hook Err / RAG & CoW Leak | F1 Verdict |"
    )
    lines.append(
        "|---|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|"
    )
    for m in models:
        mv = lv[m]
        f1 = mv["f1_gate"]
        par = mv["zerostate_v1_fused_live"]["payload"].get("f1_live_parity") or {}
        b16_ok = (
            f1["block_size_eq_16"]
            and f1["hash_block_size_eq_16"]
            and f1["align_tokens_eq_16"]
            and f1["sched_no_mamba_split"]
        )
        par_str = (
            f"KL=`{f1['live_parity_kl']}`, top1=`{par.get('top1_live_vllm')}`"
            f" ({'3-way match' if par.get('pass') else 'MISMATCH'})"
        )
        cow_ok = f1.get("cow_leak_check", True)
        cow_a, cow_f = f1.get("cow_allocs", 0), f1.get("cow_frees", 0)
        hl_str = (
            f"`{f1['hook_errors_count']}` err / "
            f"`{'0 RAG leak' if f1['rag_leak_check'] else 'RAG LEAK'}`, "
            f"`{'0 CoW leak' if cow_ok else 'CoW LEAK'}` (`{cow_a}={cow_f}`)"
        )
        lines.append(
            f"| **{MODEL_LABELS.get(m, m)}** | `{'YES' if b16_ok else 'NO'}` | "
            f"{f1['stock_kv_cache_size_tokens']:,} | {f1['fused_kv_cache_size_tokens']:,} | "
            f"**{f1['live_capacity_gain_x']:.2f}×** | {f1['delta_cuda_alloc_pct']:+.3f}% | "
            f"**{f1['centroid_pct_of_kv']:.4f}%** | {par_str} | {hl_str} | "
            f"**{'PASS' if f1['all_pass'] else 'FAIL'}** |"
        )
    lines.append("")

    # ---- TABLE F2 ----
    lines.append("### Bảng F2 — True Live Single-Binary Fidelity (Đo Trực Tiếp Từ Output `vLLM 0.35.0` Live, `n=24`)")
    lines.append("")
    lines.append(
        "| Model | Workload | Metric | Stock `vLLM 0.35.0` | Patched `W=0` (Cold) | **ZeroState-V1 Fused (Live)** | Fused % of Stock | `C*=0` Forced-Sparse Ablation |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for m in models:
        f2 = lv[m]["f2_live_single_binary_fidelity"]
        for wl_key, wl_lbl in WL_ORDER:
            if wl_key not in f2:
                continue
            cell = f2[wl_key]
            if "year_acc_stock" in cell:
                st_v = f"{cell['year_acc_stock']['exact_year_acc_pct']:.2f}% ({cell['year_acc_stock']['hits']}/{cell['year_acc_stock']['n']})"
                w0_v = f"{cell['year_acc_w0_cold']['exact_year_acc_pct']:.2f}% ({cell['year_acc_w0_cold']['hits']}/{cell['year_acc_w0_cold']['n']})"
                fu_v = f"**{cell['year_acc_zerostate_fused']['exact_year_acc_pct']:.2f}% ({cell['year_acc_zerostate_fused']['hits']}/{cell['year_acc_zerostate_fused']['n']})**"
                pct_st = f"**{cell['fused_pct_of_stock']:.2f}%**"
                c0_v = "— (`C > C*`)"
                metric = "4-digit Year Acc"
            else:
                st_v = "100.00% (ref)"
                w0_v = f"{cell['w0_vs_stock']['exact_match_pct']:.2f}% EM / {cell['w0_vs_stock']['token_f1_vs_stock_pct']:.2f}% F1"
                fu_v = f"**{cell['fused_vs_stock']['exact_match_pct']:.2f}% EM / {cell['fused_vs_stock']['token_f1_vs_stock_pct']:.2f}% F1**"
                pct_st = f"**{cell['fused_vs_stock']['exact_match_pct']:.2f}%**"
                c0 = cell.get("c0_forced_sparse_vs_stock")
                c0_t = cell.get("c0_forced_sparse_p50_ttft_ms")
                if c0:
                    c0_v = f"{c0['exact_match_pct']:.2f}% EM / {c0['token_f1_vs_stock_pct']:.2f}% F1 ({_fmt(c0_t, 1, ' ms')})"
                else:
                    c0_v = "—"
                metric = "EM / Tok-F1 vs Stock"
            lines.append(
                f"| {MODEL_LABELS.get(m, m)} | {wl_lbl} | {metric} | {st_v} | {w0_v} | {fu_v} | {pct_st} | {c0_v} |"
            )
    lines.append("")

    # ---- TABLE F2-SAMPLES (3-way side-by-side) ----
    lines.append("### Bảng F2-S — Đối Chiếu Mẫu Output Trực Tiếp 3 Nhánh (`Stock` vs `W=0` vs `ZeroState-V1 Fused`)")
    lines.append("")
    lines.append("| Model | Workload | Req | Gold | Stock `vLLM 0.35.0` | Patched `W=0` (Cold) | **ZeroState-V1 Fused** |")
    lines.append("|---|---|---:|---|---|---|---|")
    for m in models:
        f2 = lv[m]["f2_live_single_binary_fidelity"]
        for wl_key, wl_lbl in WL_ORDER:
            if wl_key not in f2:
                continue
            samps = f2[wl_key].get("sample_outputs_3way") or []
            # Pick representative indices (include later docs for long_exact if present!)
            picks = [samps[i] for i in (1, 4, 7) if i < len(samps)] if wl_key == "long_exact_prefix_crossover" else samps[1:3]
            for s in picks:
                lines.append(
                    f"| {MODEL_LABELS.get(m, m)} | {wl_lbl} | `{s.get('req_idx')}` | `{s.get('gold_year', '—')}` | "
                    f"{_esc_md(s.get('stock'))} | {_esc_md(s.get('w0_cold'))} | {_esc_md(s.get('zerostate_fused'))} |"
                )
    lines.append("")

    # ---- TABLE F3A (E2E Live Serving TTFT / QPS / Hit Rate across lambda in {1,2,4}) ----
    lines.append("### Bảng F3A — True E2E Live Continuous Batching TTFT, QPS & Hit Rate (`max_num_seqs=16`, `λ ∈ {1, 2, 4}`)")
    lines.append("")
    lines.append(
        "| Model | Workload | `λ` | Hit% (St→Fu) | Stock p50 TTFT | `W=0` p50 TTFT | **Fused p50 TTFT** | **Fused p99 TTFT** | Speedup (St/Fu) | QPS (St→Fu) | **QPS Gain** | Preempt / Leak |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for m in models:
        f3 = lv[m]["f3_live_e2e_speedup_and_breakdown"]
        for wl_key, wl_lbl in WL_ORDER:
            if wl_key not in f3:
                continue
            for lam_k in ("lam_1.0", "lam_2.0", "lam_4.0"):
                if lam_k not in f3[wl_key]:
                    continue
                c = f3[wl_key][lam_k]
                lam_s = lam_k.replace("lam_", "")
                sp = c["speedup_stock_over_fused_x"]
                qg = c["qps_gain_fused_over_stock_x"]
                sp_s = f"**{sp:.2f}×**" if sp >= 1.0 else f"{sp:.2f}×"
                qg_s = f"**{qg:.3f}×**" if qg >= 1.05 else f"{qg:.3f}×"
                lines.append(
                    f"| {MODEL_LABELS.get(m, m)} | {wl_lbl} | {lam_s} | "
                    f"{c['stock_hit_pct']:.1f}% → **{c['fused_hit_pct']:.1f}%** | "
                    f"{c['stock_p50_ttft_ms']:.1f} ms | {c['w0_p50_ttft_ms']:.1f} ms | "
                    f"**{c['fused_p50_ttft_ms']:.1f} ms** | {c['fused_p99_ttft_ms']:.1f} ms | "
                    f"{sp_s} | {c['stock_qps']:.2f} → {c['fused_qps']:.2f} | {qg_s} | "
                    f"`{c['fused_preemptions']}` / `{c['fused_pool_block_leak_delta']}` |"
                )
    lines.append("")

    # ---- TABLE F3B (Honest Per-Stage Latency Breakdown at lam=1.0) ----
    lines.append("### Bảng F3B — Honest Live Per-Stage Breakdown (`λ=1.0`, Non-Blocking CUDA Events, ms/req)")
    lines.append("")
    lines.append(
        "| Model | Workload | Path | Scatter | Stage-1 | INT8 Probe | Stage-2 Sparse | Short Dense | Centroid Upd | **Total Recovery** | Suffix+Sched | Packed Tok |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        f3 = lv[m]["f3_live_e2e_speedup_and_breakdown"]
        for wl_key, wl_lbl in WL_ORDER:
            if wl_key not in f3 or "lam_1.0" not in f3[wl_key]:
                continue
            bk = f3[wl_key]["lam_1.0"].get("fused_breakdown") or {}
            paths = ", ".join(f"{k}({v})" for k, v in (bk.get("paths_used") or {}).items()) or "—"
            lines.append(
                f"| {MODEL_LABELS.get(m, m)} | {wl_lbl} | `{paths}` | "
                f"{_fmt(bk.get('mean_chunk_scatter_ms'), 2)} | {_fmt(bk.get('mean_stage1_ms'), 2)} | "
                f"{_fmt(bk.get('mean_int8_probe_ms'), 2)} | {_fmt(bk.get('mean_stage2_sparse_ms'), 2)} | "
                f"{_fmt(bk.get('mean_short_dense_recon_ms'), 2)} | {_fmt(bk.get('mean_centroid_update_ms'), 3)} | "
                f"**{_fmt(bk.get('mean_total_recovery_ms'), 2)} ms** | {_fmt(bk.get('mean_suffix_plus_sched_ms'), 2)} | "
                f"{_fmt(bk.get('mean_packed_tokens'), 1)} |"
            )
    lines.append("")

    # ---- Exact Sparse Diag (if present) ----
    diags = []
    for m in models:
        bk = (
            lv[m]["f3_live_e2e_speedup_and_breakdown"]
            .get("long_exact_prefix_crossover", {})
            .get("lam_1.0", {})
            .get("fused_breakdown", {})
        )
        if bk.get("exact_sparse_diag"):
            diags.append((m, bk["exact_sparse_diag"]))
    if diags:
        lines.append("### Telemetry Chẩn Đoán `long_exact_sparse` (`exact_sparse_diag` & `CoW-15%`)")
        lines.append("")
        lines.append("| Model | Probe Source | `c_len` | `n_prefix_blks` | `n_nonzero_cent_blks` | `n_sel_tokens` | `cow_blocks_used` | `sel_blk_q25_q50_q75` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|:---:|")
        for m, dg in diags:
            lines.append(
                f"| {MODEL_LABELS.get(m, m)} | `{dg.get('probe_source', 'int8_centroid')}` | {dg.get('c_len')} | {dg.get('n_prefix_blks')} | "
                f"{dg.get('n_nonzero_cent_blks')} | {dg.get('n_sel_tokens')} | {dg.get('cow_blocks_used', 0)} | `{dg.get('sel_blk_q25_q50_q75')}` |"
            )
        lines.append("")

    # ---- RAG Compile Info ----
    lines.append("### Thông Số Biên Dịch `ZeroStateChunkStore` Trong Cùng Binary (`reordered_rag_4k`)")
    lines.append("")
    lines.append("| Model | Chunks | Compile Time | Deep KV | INT8 Centroids | Recurrent State | Layer-5 KV | `h_ref` Aux |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        rc = lv[m]["zerostate_v1_fused_live"]["payload"].get("rag_compile_info") or {}
        lines.append(
            f"| {MODEL_LABELS.get(m, m)} | {rc.get('chunks_registered', 0)} | {rc.get('chunk_compile_ms', 0):.2f} ms | "
            f"{rc.get('deep_kv_mib', 0):.3f} MiB | {rc.get('centroids_mib', 0):.4f} MiB | "
            f"**{rc.get('rec_state_bytes', 0)} B** | **{rc.get('first_attn_kv_bytes', 0)} B** | **{rc.get('href_aux_bytes', 0)} B** |"
        )
    lines.append("")

    # ---- TABLE F4 (Modal H100 Dry-Run Specs if provided) ----
    if dry and "h100_80gb_theoretical_envelopes" in dry:
        lines.append("### Bảng F4 — Modal H100 80GB Scale-Up Dry-Run Matrix (`$0` CPU Verified, 3 Hybrid Families)")
        lines.append("")
        lines.append(
            "| Model Spec | Family | Centroid (% KV) | Rec State (FP32) | Stock `align` BS | Analytical Cap vs `align@4K` | Analytical Cap vs `all` | 4K Offload Red. (vs FP32) | 512-tok Chunk Red. |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for mk, mv in dry["h100_80gb_theoretical_envelopes"].items():
            lines.append(
                f"| `{mk}` | `{mv.get('family')}` | "
                f"**{mv.get('centroid_pct_of_full_kv', 0):.4f}%** | {mv.get('rec_state_mib_fp32', 0):.2f} MiB | "
                f"{mv.get('stock_align_est_block_size')} | "
                f"{mv.get('est_capacity_gain_vs_align_4k_x', 0):.2f}× | {mv.get('est_capacity_gain_vs_all_x', 0):.2f}× | "
                f"{mv.get('offload_payload_reduction_vs_fp32_x', 0):.2f}× | {mv.get('rag_chunk512_offload_reduction_vs_fp32_x', 0):.2f}× |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--r4-json",
        default=r"d:\anti\radixdelta\results_v2_astar\r4_single_binary_fused_v5\r4_single_binary_vllm_fused_results.json",
    )
    ap.add_argument(
        "--dry-run-json",
        default=r"d:\anti\radixdelta\results_v2_astar\modal_p2_h100_dry_run_check.json",
    )
    ap.add_argument(
        "--out-md",
        default=r"d:\anti\radixdelta\results_v2_astar\v35_autogen_tables.md",
    )
    args = ap.parse_args()

    r4 = json.loads(Path(args.r4_json).read_text(encoding="utf-8"))
    dry = None
    dry_p = Path(args.dry_run_json)
    if dry_p.exists():
        dry = json.loads(dry_p.read_text(encoding="utf-8"))

    md = build_tables_markdown(r4, dry)
    out_p = Path(args.out_md)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(md, encoding="utf-8")
    print(f"[generate_v35_tables_from_json] Wrote {len(md):,} chars -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
