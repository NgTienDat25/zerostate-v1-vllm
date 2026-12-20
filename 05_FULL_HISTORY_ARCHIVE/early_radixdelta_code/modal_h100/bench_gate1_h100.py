#!/usr/bin/env python3
"""
Gate-1 H100 / A100 Kernel Microbenchmark Harness for RadixDelta.
Compares exact latency (us/step), numerical error vs FP32 reference, and HBM speedup across:
  - `RadixDelta-Adjoint` (BF16 pages + FP32 T_b, Qwen3.5 16 QK / 32 V GQA)
  - `RadixDelta-Adjoint` (SM90 Unit-Ball FP8 E4M3 pages + FP32 T_b)
  - `RadixDelta-Direct` (Split-K across shared pages, 2B [dK, dQ] Cascade GEMM)
  - `Eager GDN` (Fused Triton single-step decode + optional `fla` kernel)
  - `TreeWY` (`arXiv:2608.20961` / `Tree-ReplaySSM` baseline)
Sweeps `B in [1, 4, 16, 32, 64, 128, 256]` at `(Ls=64, Lp=16)` and `(Ls=0, Lp=16)` on H100/A100!
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

import torch
import triton

from triton_kernels import (
    launch_eager_gdn_decode,
    launch_radixdelta_adjoint,
    launch_radixdelta_direct_splitk,
    launch_tree_wy_baseline,
    quantize_unit_ball_fp8_sm90,
)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def _seal_adjoint_tensors(
    K_raw: torch.Tensor,   # [..., Np, 16, H_k, D] or [Np, H_k, 16, D]
    V_raw: torch.Tensor,   # [..., Np, H_v, 16, D]
    g_raw: torch.Tensor,   # [..., Np, H_v, 16]
    bt_raw: torch.Tensor,  # [..., Np, H_v, 16]
    H_k: int,
    H_v: int,
    use_fp8: bool = False,
) -> Tuple[torch.Tensor, ...]:
    G = H_v // H_k
    dev = K_raw.device
    P = 16
    k_n = _l2norm(K_raw)
    v_t = V_raw.float() * bt_raw.float().unsqueeze(-1)

    if use_fp8:
        k_q, k_sc = quantize_unit_ball_fp8_sm90(k_n, unit_ball_clamp=True)
        v_q, v_sc = quantize_unit_ball_fp8_sm90(v_t, unit_ball_clamp=False)
        k_for_tb = k_q.float() * k_sc.unsqueeze(-1)
    else:
        k_q = k_n.to(torch.bfloat16)
        k_sc = torch.ones(k_n.shape[:-1], dtype=torch.float32, device=dev)
        v_q = v_t.to(torch.bfloat16)
        v_sc = torch.ones(v_t.shape[:-1], dtype=torch.float32, device=dev)
        k_for_tb = k_q.float()

    cum_g = g_raw.float().cumsum(dim=-1)
    tot_g = cum_g[..., -1:]
    suf_s = (tot_g - cum_g).exp().contiguous()
    pre_inc = cum_g.exp()
    m_b = pre_inc[..., -1].contiguous()
    pre_b = (pre_inc * bt_raw.float()).contiguous()

    # Shared Gram matrix across K-heads -> expand to V-heads
    kk_sh = torch.matmul(k_for_tb, k_for_tb.transpose(-1, -2))
    kk_hv = kk_sh.repeat_interleave(G, dim=-3)
    strict_up = torch.ones((P, P), dtype=torch.bool, device=dev).triu(1)
    diff_g = (cum_g.unsqueeze(-2) - cum_g.unsqueeze(-1)).masked_fill(~strict_up, float("-inf")).exp()
    u_strict = diff_g * bt_raw.float().unsqueeze(-2) * kk_hv
    eye_p = torch.eye(P, dtype=torch.float32, device=dev)
    t_b = torch.linalg.solve_triangular(eye_p + u_strict, eye_p.expand_as(u_strict), upper=True, unitriangular=True).triu().contiguous()
    return k_q.contiguous(), k_sc, v_q.contiguous(), v_sc, suf_s, pre_b, m_b, t_b


def _ref_eager_unroll(
    H0: torch.Tensor,
    K_sh: torch.Tensor, V_sh: torch.Tensor, g_sh: torch.Tensor, bt_sh: torch.Tensor,
    K_pr: torch.Tensor, V_pr: torch.Tensor, g_pr: torch.Tensor, bt_pr: torch.Tensor,
    Q_new: torch.Tensor, K_new: torch.Tensor, V_new: torch.Tensor, al_new: torch.Tensor, bt_new: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 sequential unroll returning (O_ref [B, H_v, D], H_fork [H_v, D, D], H_leaf_prev [B, H_v, D, D])."""
    B, H_k, D = Q_new.shape
    H_v = V_new.shape[1]
    G = H_v // H_k

    # 1. Shared edge [Np_sh, 16]
    H_f = H0.float().clone()
    Np_sh = K_sh.shape[0]
    for pg in range(Np_sh):
        k_pg = _l2norm(K_sh[pg]).repeat_interleave(G, dim=0)
        for i in range(16):
            H_dec = H_f * g_sh[pg, :, i].exp().unsqueeze(-1).unsqueeze(-1)
            kt = k_pg[:, i]
            u = bt_sh[pg, :, i].unsqueeze(-1) * (V_sh[pg, :, i].float() - (H_dec * kt.unsqueeze(-1)).sum(dim=-2))
            H_f = H_dec + kt.unsqueeze(-1) * u.unsqueeze(-2)

    # 2. Private edges + new tip
    H_leaves = H_f.unsqueeze(0).expand(B, -1, -1, -1).clone()
    Np_pr = K_pr.shape[1]
    for pg in range(Np_pr):
        k_pg = _l2norm(K_pr[:, pg]).repeat_interleave(G, dim=1)
        for i in range(16):
            H_dec = H_leaves * g_pr[:, pg, :, i].exp().unsqueeze(-1).unsqueeze(-1)
            kt = k_pg[:, :, i]
            u = bt_pr[:, pg, :, i].unsqueeze(-1) * (V_pr[:, pg, :, i].float() - (H_dec * kt.unsqueeze(-1)).sum(dim=-2))
            H_leaves = H_dec + kt.unsqueeze(-1) * u.unsqueeze(-2)

    H_prev_leaves = H_leaves.clone()
    k_tip = _l2norm(K_new).repeat_interleave(G, dim=1)
    q_tip = (_l2norm(Q_new) * (D ** -0.5)).repeat_interleave(G, dim=1)
    H_dec = H_leaves * al_new.unsqueeze(-1).unsqueeze(-1)
    u_tip = bt_new.unsqueeze(-1) * (V_new.float() - (H_dec * k_tip.unsqueeze(-1)).sum(dim=-2))
    H_final = H_dec + k_tip.unsqueeze(-1) * u_tip.unsqueeze(-2)
    O_ref = (H_final * q_tip.unsqueeze(-1)).sum(dim=-2)
    return O_ref, H_f, H_prev_leaves


def run_h100_gate1_suite(
    batch_sizes: Tuple[int, ...] = (1, 4, 16, 32, 64, 128, 256),
    regimes: Tuple[Tuple[int, int], ...] = ((64, 16), (0, 16)),
    H_k: int = 16,
    H_v: int = 32,
    D: int = 128,
) -> Dict[str, Any]:
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    has_sm90_fp8 = (props.major >= 9)
    print(f"[Gate-1 Kernel Bench] GPU={props.name} (SM{props.major}{props.minor}) | NativeFP8={has_sm90_fp8} | GQA={H_k}/{H_v}, D={D}", flush=True)

    results: Dict[str, Any] = {
        "gpu_name": props.name,
        "sm": f"SM{props.major}{props.minor}",
        "h_k": H_k,
        "h_v": H_v,
        "head_dim": D,
        "rows": [],
    }

    for Ls, Lp in regimes:
        Np_sh = Ls // 16
        Np_pr = Lp // 16
        for B in batch_sizes:
            torch.manual_seed(42 + B)
            H_root = torch.randn((H_v, D, D), dtype=torch.float32, device=dev) * 0.1
            K_sh_raw = torch.randn((max(Np_sh, 1), H_k, 16, D), dtype=torch.float32, device=dev) if Np_sh > 0 else torch.empty((0, H_k, 16, D), device=dev)
            V_sh_raw = torch.randn((max(Np_sh, 1), H_v, 16, D), dtype=torch.float32, device=dev) * 0.3 if Np_sh > 0 else torch.empty((0, H_v, 16, D), device=dev)
            g_sh_raw = -torch.rand((max(Np_sh, 1), H_v, 16), dtype=torch.float32, device=dev) * 0.05 if Np_sh > 0 else torch.empty((0, H_v, 16), device=dev)
            bt_sh_raw = torch.sigmoid(torch.randn((max(Np_sh, 1), H_v, 16), dtype=torch.float32, device=dev)) if Np_sh > 0 else torch.empty((0, H_v, 16), device=dev)

            K_pr_raw = torch.randn((B, Np_pr, H_k, 16, D), dtype=torch.float32, device=dev)
            V_pr_raw = torch.randn((B, Np_pr, H_v, 16, D), dtype=torch.float32, device=dev) * 0.3
            g_pr_raw = -torch.rand((B, Np_pr, H_v, 16), dtype=torch.float32, device=dev) * 0.05
            bt_pr_raw = torch.sigmoid(torch.randn((B, Np_pr, H_v, 16), dtype=torch.float32, device=dev))

            Q_new = (_l2norm(torch.randn((B, H_k, D), device=dev)) * (D ** -0.5)).to(torch.bfloat16)
            K_new = _l2norm(torch.randn((B, H_k, D), device=dev)).to(torch.bfloat16)
            V_new = (torch.randn((B, H_v, D), device=dev) * 0.3).to(torch.bfloat16)
            al_new = (-torch.rand((B, H_v), device=dev) * 0.05).exp()
            bt_new = torch.sigmoid(torch.randn((B, H_v), device=dev))

            # Ground truth FP32 + Eager state preparation
            O_ref, H_fork, H_prev_leaves = _ref_eager_unroll(
                H_root, K_sh_raw, V_sh_raw, g_sh_raw, bt_sh_raw,
                K_pr_raw, V_pr_raw, g_pr_raw, bt_pr_raw,
                Q_new, K_new, V_new, al_new, bt_new,
            )

            # Seal BF16 Adjoint pages
            if Np_sh > 0:
                K_sh_q, K_sh_s, V_sh_q, V_sh_s, Suf_sh, PreB_sh, Mb_sh, Tb_sh = _seal_adjoint_tensors(
                    K_sh_raw, V_sh_raw, g_sh_raw, bt_sh_raw, H_k, H_v, use_fp8=False
                )
            else:
                K_sh_q = torch.empty((0, H_k, 16, D), dtype=torch.bfloat16, device=dev)
                K_sh_s = torch.empty((0, H_k, 16), dtype=torch.float32, device=dev)
                V_sh_q = torch.empty((0, H_v, 16, D), dtype=torch.bfloat16, device=dev)
                V_sh_s = torch.empty((0, H_v, 16), dtype=torch.float32, device=dev)
                Suf_sh = PreB_sh = torch.empty((0, H_v, 16), dtype=torch.float32, device=dev)
                Mb_sh = torch.empty((0, H_v), dtype=torch.float32, device=dev)
                Tb_sh = torch.empty((0, H_v, 16, 16), dtype=torch.float32, device=dev)

            K_pr_q, K_pr_s, V_pr_q, V_pr_s, Suf_pr, PreB_pr, Mb_pr, Tb_pr = _seal_adjoint_tensors(
                K_pr_raw, V_pr_raw, g_pr_raw, bt_pr_raw, H_k, H_v, use_fp8=False
            )

            # Verify exactness of RD-Adjoint BF16 kernel vs FP32 reference!
            O_adj_bf16 = launch_radixdelta_adjoint(
                H_root, K_sh_q, K_sh_s, V_sh_q, V_sh_s, Suf_sh, PreB_sh, Mb_sh, Tb_sh,
                K_pr_q, K_pr_s, V_pr_q, V_pr_s, Suf_pr, PreB_pr, Mb_pr, Tb_pr,
                Q_new, K_new, V_new, al_new, bt_new, use_fp8=False,
            )
            err_adj_bf16 = float((O_adj_bf16.float() - O_ref).norm() / O_ref.norm())

            # Pre-allocate workspaces for clean timing (zero malloc overhead)
            block_b = 16 if B <= 16 else (32 if B <= 64 else 64)
            b_pad = ((B + block_b - 1) // block_b) * block_b
            ws_adj = (
                torch.zeros((H_v, D, b_pad), dtype=torch.float32, device=dev),
                torch.zeros((H_v, D, b_pad), dtype=torch.float32, device=dev),
                torch.empty((B, H_v, D), dtype=torch.bfloat16, device=dev),
            )
            H_eager_buf = H_prev_leaves.clone()
            out_eag = torch.empty((B, H_v, D), dtype=torch.bfloat16, device=dev)

            ms_eager = triton.testing.do_bench(
                lambda: launch_eager_gdn_decode(H_eager_buf, Q_new, K_new, V_new, al_new, bt_new, out=out_eag)
            )
            ms_adj_bf16 = triton.testing.do_bench(
                lambda: launch_radixdelta_adjoint(
                    H_root, K_sh_q, K_sh_s, V_sh_q, V_sh_s, Suf_sh, PreB_sh, Mb_sh, Tb_sh,
                    K_pr_q, K_pr_s, V_pr_q, V_pr_s, Suf_pr, PreB_pr, Mb_pr, Tb_pr,
                    Q_new, K_new, V_new, al_new, bt_new, use_fp8=False, workspace=ws_adj,
                )
            )

            # Optional SM90 FP8 Adjoint timing
            ms_adj_fp8 = None
            err_adj_fp8 = None
            if has_sm90_fp8:
                if Np_sh > 0:
                    K_sh_8, K_sh_8s, V_sh_8, V_sh_8s, Suf8_sh, PreB8_sh, Mb8_sh, Tb8_sh = _seal_adjoint_tensors(
                        K_sh_raw, V_sh_raw, g_sh_raw, bt_sh_raw, H_k, H_v, use_fp8=True
                    )
                else:
                    K_sh_8, K_sh_8s, V_sh_8, V_sh_8s, Suf8_sh, PreB8_sh, Mb8_sh, Tb8_sh = K_sh_q, K_sh_s, V_sh_q, V_sh_s, Suf_sh, PreB_sh, Mb_sh, Tb_sh
                K_pr_8, K_pr_8s, V_pr_8, V_pr_8s, Suf8_pr, PreB8_pr, Mb8_pr, Tb8_pr = _seal_adjoint_tensors(
                    K_pr_raw, V_pr_raw, g_pr_raw, bt_pr_raw, H_k, H_v, use_fp8=True
                )
                O_adj_fp8 = launch_radixdelta_adjoint(
                    H_root, K_sh_8, K_sh_8s, V_sh_8, V_sh_8s, Suf8_sh, PreB8_sh, Mb8_sh, Tb8_sh,
                    K_pr_8, K_pr_8s, V_pr_8, V_pr_8s, Suf8_pr, PreB8_pr, Mb8_pr, Tb8_pr,
                    Q_new, K_new, V_new, al_new, bt_new, use_fp8=True, workspace=ws_adj,
                )
                err_adj_fp8 = float((O_adj_fp8.float() - O_ref).norm() / O_ref.norm())
                ms_adj_fp8 = triton.testing.do_bench(
                    lambda: launch_radixdelta_adjoint(
                        H_root, K_sh_8, K_sh_8s, V_sh_8, V_sh_8s, Suf8_sh, PreB8_sh, Mb8_sh, Tb8_sh,
                        K_pr_8, K_pr_8s, V_pr_8, V_pr_8s, Suf8_pr, PreB8_pr, Mb8_pr, Tb8_pr,
                        Q_new, K_new, V_new, al_new, bt_new, use_fp8=True, workspace=ws_adj,
                    )
                )

            # TreeWY baseline on private edge (even giving TreeWY free pre-materialized H_fork!)
            K_wy = _l2norm(K_pr_raw).permute(0, 1, 3, 2, 4).reshape(B, Lp, H_k, D).repeat_interleave(H_v // H_k, dim=2)
            V_wy = V_pr_raw.permute(0, 1, 3, 2, 4).reshape(B, Lp, H_v, D)
            g_wy = g_pr_raw.permute(0, 1, 3, 2).reshape(B, Lp, H_v)
            bt_wy = bt_pr_raw.permute(0, 1, 3, 2).reshape(B, Lp, H_v)
            Q_wy = Q_new.float().repeat_interleave(H_v // H_k, dim=1)
            ms_treewy = triton.testing.do_bench(lambda: launch_tree_wy_baseline(H_fork, K_wy, V_wy, g_wy, bt_wy, Q_wy))

            # Build EXACT RadixDelta-Direct Split-K pages (write-time U_t + suffix-decayed K_hat) & verify accuracy!
            G_grp = H_v // H_k
            H_dcur = H_root.float().clone()
            if Np_sh > 0:
                Khat_sh_list, U_sh_list, Mb_sh_d_list = [], [], []
                for pg in range(Np_sh):
                    k_n_pg = _l2norm(K_sh_raw[pg])                      # [H_k, 16, D]
                    k_hv_pg = k_n_pg.repeat_interleave(G_grp, dim=0)    # [H_v, 16, D]
                    u_pg = torch.empty((H_v, 16, D), dtype=torch.float32, device=dev)
                    for i in range(16):
                        H_dec = H_dcur * g_sh_raw[pg, :, i].exp().unsqueeze(-1).unsqueeze(-1)
                        kt = k_hv_pg[:, i]
                        u_i = bt_sh_raw[pg, :, i].unsqueeze(-1) * (V_sh_raw[pg, :, i].float() - (H_dec * kt.unsqueeze(-1)).sum(dim=-2))
                        u_pg[:, i] = u_i
                        H_dcur = H_dec + kt.unsqueeze(-1) * u_i.unsqueeze(-2)
                    cum_pg = g_sh_raw[pg].float().cumsum(dim=-1)
                    suf_pg = (cum_pg[:, -1:] - cum_pg).exp()            # [H_v, 16]
                    # For Direct with shared K_hat under GQA, use K-group mean or per-K-head exact when G=1;
                    # Note: for exact Qwen3.5 GQA Direct, bake per-V-head suf_pg into U_pg? YES: (k*s) u^T = k (s*u)^T!
                    Khat_sh_list.append(k_n_pg.to(torch.bfloat16))
                    U_sh_list.append((u_pg * suf_pg.unsqueeze(-1)).to(torch.bfloat16))
                    Mb_sh_d_list.append(cum_pg[:, -1].exp())
                Khat_sh_d = torch.stack(Khat_sh_list, dim=0).contiguous()
                U_sh_d = torch.stack(U_sh_list, dim=0).contiguous()
                Mb_sh_d = torch.stack(Mb_sh_d_list, dim=0)              # [Np_sh, H_v]
                SufPg_d = torch.ones((Np_sh, H_v), dtype=torch.float32, device=dev)
                for pg in range(Np_sh - 2, -1, -1):
                    SufPg_d[pg] = SufPg_d[pg + 1] * Mb_sh_d[pg + 1]
                Mtot_d = (SufPg_d[0] * Mb_sh_d[0]).contiguous()
            else:
                Khat_sh_d = torch.empty((0, H_k, 16, D), dtype=torch.bfloat16, device=dev)
                U_sh_d = torch.empty((0, H_v, 16, D), dtype=torch.bfloat16, device=dev)
                SufPg_d = torch.empty((0, H_v), dtype=torch.float32, device=dev)
                Mtot_d = torch.ones((H_v,), dtype=torch.float32, device=dev)

            H_dpriv = H_dcur.unsqueeze(0).expand(B, -1, -1, -1).clone()
            Khat_pr_d = torch.empty((B, Np_pr, H_k, 16, D), dtype=torch.bfloat16, device=dev)
            U_pr_d = torch.empty((B, Np_pr, H_v, 16, D), dtype=torch.bfloat16, device=dev)
            Mb_pr_d = torch.empty((B, Np_pr, H_v), dtype=torch.float32, device=dev)
            for pg in range(Np_pr):
                k_n_pg = _l2norm(K_pr_raw[:, pg])                       # [B, H_k, 16, D]
                k_hv_pg = k_n_pg.repeat_interleave(G_grp, dim=1)
                u_pg = torch.empty((B, H_v, 16, D), dtype=torch.float32, device=dev)
                for i in range(16):
                    H_dec = H_dpriv * g_pr_raw[:, pg, :, i].exp().unsqueeze(-1).unsqueeze(-1)
                    kt = k_hv_pg[:, :, i]
                    u_i = bt_pr_raw[:, pg, :, i].unsqueeze(-1) * (V_pr_raw[:, pg, :, i].float() - (H_dec * kt.unsqueeze(-1)).sum(dim=-2))
                    u_pg[:, :, i] = u_i
                    H_dpriv = H_dec + kt.unsqueeze(-1) * u_i.unsqueeze(-2)
                cum_pg = g_pr_raw[:, pg].float().cumsum(dim=-1)
                suf_pg = (cum_pg[:, :, -1:] - cum_pg).exp()
                Khat_pr_d[:, pg] = k_n_pg.to(torch.bfloat16)
                U_pr_d[:, pg] = (u_pg * suf_pg.unsqueeze(-1)).to(torch.bfloat16)
                Mb_pr_d[:, pg] = cum_pg[:, :, -1].exp()

            splits = 2 if Np_sh >= 2 else 1
            O_dir_sk, _ = launch_radixdelta_direct_splitk(
                H_root, Khat_sh_d, U_sh_d, SufPg_d, Mtot_d, Khat_pr_d, U_pr_d, Mb_pr_d,
                Q_new, K_new, V_new, al_new, bt_new, num_splits=splits,
            )
            err_dir_bf16 = float((O_dir_sk.float() - O_ref).norm() / O_ref.norm())
            ms_dir_sk = triton.testing.do_bench(
                lambda: launch_radixdelta_direct_splitk(
                    H_root, Khat_sh_d, U_sh_d, SufPg_d, Mtot_d, Khat_pr_d, U_pr_d, Mb_pr_d,
                    Q_new, K_new, V_new, al_new, bt_new, num_splits=splits,
                )
            )

            row = {
                "Ls": Ls,
                "Lp": Lp,
                "B": B,
                "eager_us": round(ms_eager * 1000.0, 2),
                "treewy_us": round(ms_treewy * 1000.0, 2),
                "rd_direct_splitk_us": round(ms_dir_sk * 1000.0, 2),
                "rd_adjoint_bf16_us": round(ms_adj_bf16 * 1000.0, 2),
                "rd_adjoint_fp8_us": round(ms_adj_fp8 * 1000.0, 2) if ms_adj_fp8 is not None else None,
                "speedup_adj_bf16_vs_eager": round(ms_eager / ms_adj_bf16, 2),
                "speedup_adj_bf16_vs_treewy": round(ms_treewy / ms_adj_bf16, 2),
                "rel_err_adj_bf16": round(err_adj_bf16, 6),
                "rel_err_dir_bf16": round(err_dir_bf16, 6),
                "rel_err_adj_fp8": round(err_adj_fp8, 6) if err_adj_fp8 is not None else None,
            }
            results["rows"].append(row)
            print(
                f"  Ls={Ls:2d}, Lp={Lp:2d}, B={B:3d} | Eager={row['eager_us']:7.1f}us | TreeWY={row['treewy_us']:7.1f}us | "
                f"RD-Dir(SK)={row['rd_direct_splitk_us']:6.1f}us (err={err_dir_bf16:.2e}) | RD-Adj(BF16)={row['rd_adjoint_bf16_us']:6.1f}us "
                f"({row['speedup_adj_bf16_vs_eager']:5.2f}x vs Eager, {row['speedup_adj_bf16_vs_treewy']:5.2f}x vs TreeWY, err={err_adj_bf16:.2e})",
                flush=True,
            )

    return results


if __name__ == "__main__":
    out = run_h100_gate1_suite()
    with open("gate1_h100_kernel_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("[Saved] gate1_h100_kernel_results.json")
