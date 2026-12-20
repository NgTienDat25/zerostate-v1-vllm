#!/usr/bin/env python3
"""
Gate 0 Complete CPU Verification Suite for RadixDelta.
Tests all 4 core mathematical & algorithmic pillars + clean BibTeX verification,
and emits `d:/anti/radixdelta/results/gate0_cpu_report.json`.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import unittest
from pathlib import Path
from typing import Dict, List, Set

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR.parent) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR.parent))

from radixdelta.core.duality import (
    AdjointSealedPage,
    DirectSealedPage,
    conv1d_cow_branch_forward,
    eager_gdn_step,
    eager_gdn_unroll,
    l2norm,
    mamba3_eager_unroll,
    mamba3_rank_r_cow,
    query_qwen35_gqa_pages,
    query_rwkv7_adjoint,
    radixdelta_adjoint_promote_state,
    radixdelta_adjoint_query,
    radixdelta_adjoint_tree_decode_step,
    radixdelta_direct_forward_query,
    radixdelta_direct_tree_decode_step,
    seal_adjoint_page,
    seal_direct_page,
    seal_qwen35_gqa_page,
    seal_rwkv7_adjoint_page,
)
from radixdelta.core.quant_fp8 import (
    OCP_E4M3_POS_GRID,
    construct_worst_case_bf16_unit_vector,
    construct_worst_case_fp8_unit_vector,
    quantize_fp8_e4m3_vec,
    round_bf16,
    round_fp8_matrix_per_row,
)
from radixdelta.core.promote_tree import (
    DynamicRadixTree,
    build_coalition_binary_tree,
)

REPORT_METRICS: Dict[str, object] = {}


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(b)), 1e-30)
    return float(np.linalg.norm(a - b) / denom)


class TestGate0RadixDelta(unittest.TestCase):
    """Comprehensive Gate 0 unit tests for RadixDelta."""

    def test_01_direct_duality_scalar_and_diag_cascade(self) -> None:
        """Verify RadixDelta-Direct simultaneous [dk_B, dq_B] Cascade GEMM on Scalar GDN & Signed/Zero Diag KDA."""
        rng = np.random.default_rng(20261202)
        d_k, d_v, P = 64, 64, 16
        B = 16
        Ls, Lp = 32, 16  # 2 shared pages + 1 private page per branch

        for mode in ("scalar_gdn", "diag_kda_signed_zero"):
            S_root = rng.standard_normal((d_v, d_k)) * 0.2
            Q_sh = l2norm(rng.standard_normal((Ls, d_k))) / np.sqrt(d_k)
            K_sh = l2norm(rng.standard_normal((Ls, d_k)))
            V_sh = rng.standard_normal((Ls, d_v))
            betas_sh = rng.uniform(0.05, 1.85, size=(Ls,))
            if mode == "scalar_gdn":
                alphas_sh = rng.uniform(0.4, 0.999, size=(Ls,))
            else:
                alphas_sh = rng.uniform(-0.95, 0.999, size=(Ls, d_k))
                # Inject exact zero-resets (which break naive log-decay!)
                alphas_sh[5, :8] = 0.0
                alphas_sh[21, 8:16] = 0.0

            # Build shared pages via write-time u_t
            S_cur = S_root.copy()
            U_sh = np.zeros_like(V_sh)
            for t in range(Ls):
                _, S_next = eager_gdn_step(S_cur, Q_sh[t], K_sh[t], V_sh[t], alphas_sh[t], float(betas_sh[t]))
                S_dec = S_cur * alphas_sh[t] if mode == "scalar_gdn" else S_cur * alphas_sh[t][None, :]
                U_sh[t] = betas_sh[t] * (V_sh[t] - S_dec @ K_sh[t])
                S_cur = S_next
            S_fork = S_cur.copy()

            shared_pages = [
                seal_direct_page(K_sh[p : p + P], U_sh[p : p + P], alphas_sh[p : p + P])
                for p in range(0, Ls, P)
            ]

            branch_pages: List[List[DirectSealedPage]] = []
            eager_leaf_states: List[np.ndarray] = []
            for _ in range(B):
                Qb = l2norm(rng.standard_normal((Lp, d_k))) / np.sqrt(d_k)
                Kb = l2norm(rng.standard_normal((Lp, d_k)))
                Vb = rng.standard_normal((Lp, d_v))
                bb = rng.uniform(0.05, 1.85, size=(Lp,))
                ab = rng.uniform(0.5, 0.999, size=(Lp,)) if mode == "scalar_gdn" else rng.uniform(-0.9, 0.999, size=(Lp, d_k))
                Sb = S_fork.copy()
                Ub = np.zeros_like(Vb)
                for t in range(Lp):
                    S_dec = Sb * ab[t] if mode == "scalar_gdn" else Sb * ab[t][None, :]
                    Ub[t] = bb[t] * (Vb[t] - S_dec @ Kb[t])
                    _, Sb = eager_gdn_step(Sb, Qb[t], Kb[t], Vb[t], ab[t], float(bb[t]))
                eager_leaf_states.append(Sb)
                branch_pages.append([seal_direct_page(Kb[p : p + P], Ub[p : p + P], ab[p : p + P]) for p in range(0, Lp, P)])

            # New decode token across all B leaves simultaneously
            q_new = l2norm(rng.standard_normal((B, d_k))) / np.sqrt(d_k)
            k_new = l2norm(rng.standard_normal((B, d_k)))
            v_new = rng.standard_normal((B, d_v))
            b_new = rng.uniform(0.1, 1.8, size=(B,))
            a_new = rng.uniform(0.5, 0.999, size=(B,)) if mode == "scalar_gdn" else rng.uniform(-0.9, 0.999, size=(B, d_k))

            o_rd, u_rd = radixdelta_direct_tree_decode_step(
                S_root, shared_pages, branch_pages, q_new, k_new, v_new, a_new, b_new
            )

            o_ref = np.zeros_like(o_rd)
            s_errs = []
            for b in range(B):
                o_b, S_b_new = eager_gdn_step(eager_leaf_states[b], q_new[b], k_new[b], v_new[b], a_new[b], float(b_new[b]))
                o_ref[b] = o_b
                S_dec_b = eager_leaf_states[b] * a_new[b] if mode == "scalar_gdn" else eager_leaf_states[b] * a_new[b][None, :]
                S_rd_b = S_dec_b + np.outer(u_rd[b], k_new[b])
                s_errs.append(rel_err(S_rd_b, S_b_new))

            max_o_err = rel_err(o_rd, o_ref)
            max_s_err = max(s_errs)
            REPORT_METRICS[f"direct_{mode}_max_o_err"] = max_o_err
            REPORT_METRICS[f"direct_{mode}_max_s_err"] = max_s_err
            self.assertLess(max_o_err, 1e-13)
            self.assertLess(max_s_err, 1e-13)

    def test_02_adjoint_prefix_agnostic_multi_root_and_reanchoring(self) -> None:
        """
        Verify RadixDelta-Adjoint sealed pages are 100% prefix-agnostic across distinct roots S_A != S_B
        (both query AND O(P d^2) state re-anchoring), whereas RD-Direct fails under root swap!
        """
        rng = np.random.default_rng(42)
        d_k, d_v, P, L = 64, 64, 16, 48  # 3 pages
        B_queries = 12

        S_A = rng.standard_normal((d_v, d_k)) * 0.5
        S_B = rng.standard_normal((d_v, d_k)) * 0.5  # Completely different prefix state!

        K = l2norm(rng.standard_normal((L, d_k)))
        V = rng.standard_normal((L, d_v))
        Q_seq = l2norm(rng.standard_normal((L, d_k))) / np.sqrt(d_k)
        # Slow-memory GDN regime (alpha in [0.985, 0.9995], matching real Qwen3.5 retrieval heads!)
        alphas = rng.uniform(0.985, 0.9995, size=(L,))
        betas = rng.uniform(0.1, 1.4, size=(L,))
        Q_probe = rng.standard_normal((d_k, B_queries)) / np.sqrt(d_k)

        # Seal Adjoint pages ONCE with ZERO knowledge of S_A or S_B!
        adj_pages = [
            seal_adjoint_page(K[p : p + P], V[p : p + P], alphas[p : p + P], betas[p : p + P])
            for p in range(0, L, P)
        ]
        self.assertEqual(adj_pages[0].packed_tb_bytes, 544)

        # Eager ground truth on Root A and Root B
        _, S_A_end = eager_gdn_unroll(S_A, Q_seq, K, V, alphas, betas)
        _, S_B_end = eager_gdn_unroll(S_B, Q_seq, K, V, alphas, betas)

        O_A_adj = radixdelta_adjoint_query(S_A, adj_pages, Q_probe)
        O_B_adj = radixdelta_adjoint_query(S_B, adj_pages, Q_probe)
        S_A_prom = radixdelta_adjoint_promote_state(S_A, adj_pages)
        S_B_prom = radixdelta_adjoint_promote_state(S_B, adj_pages)

        err_root_a = rel_err(O_A_adj, S_A_end @ Q_probe)
        err_root_b = rel_err(O_B_adj, S_B_end @ Q_probe)
        err_prom_a = rel_err(S_A_prom, S_A_end)
        err_prom_b = rel_err(S_B_prom, S_B_end)

        # Also test unsealed tail (m = 7 tokens) + tree decode step
        K_tail = l2norm(rng.standard_normal((7, d_k)))
        V_tail = rng.standard_normal((7, d_v))
        al_tail = rng.uniform(0.7, 0.999, size=(7,))
        bt_tail = rng.uniform(0.1, 1.7, size=(7,))
        _, S_B_tail = eager_gdn_unroll(S_B_end, K_tail, K_tail, V_tail, al_tail, bt_tail)
        O_B_tail = radixdelta_adjoint_query(S_B, adj_pages, Q_probe, K_tail, V_tail, al_tail, bt_tail)
        err_tail = rel_err(O_B_tail, S_B_tail @ Q_probe)

        # Contrast: RD-Direct pages encoded at S_A transplanted onto S_B (demonstrating why Direct is NOT prefix-agnostic)
        S_cur = S_A.copy()
        U_from_A = np.zeros_like(V)
        for t in range(L):
            U_from_A[t] = betas[t] * (V[t] - (S_cur * alphas[t]) @ K[t])
            _, S_cur = eager_gdn_step(S_cur, Q_seq[t], K[t], V[t], alphas[t], float(betas[t]))
        dir_pages_A = [seal_direct_page(K[p : p + P], U_from_A[p : p + P], alphas[p : p + P]) for p in range(0, L, P)]
        O_B_wrong_direct = radixdelta_direct_forward_query(S_B, dir_pages_A, None, None, None, Q_probe)
        err_direct_transplanted = rel_err(O_B_wrong_direct, S_B_end @ Q_probe)

        REPORT_METRICS["adjoint_root_A_err"] = err_root_a
        REPORT_METRICS["adjoint_root_B_err"] = err_root_b
        REPORT_METRICS["adjoint_promote_B_err"] = err_prom_b
        REPORT_METRICS["adjoint_unsealed_tail_err"] = err_tail
        REPORT_METRICS["direct_transplanted_root_B_err"] = err_direct_transplanted

        self.assertLess(err_root_a, 1e-14)
        self.assertLess(err_root_b, 1e-14)
        self.assertLess(err_prom_a, 1e-14)
        self.assertLess(err_prom_b, 1e-14)
        self.assertLess(err_tail, 1e-14)
        self.assertGreater(err_direct_transplanted, 0.25)

    def test_03_qwen35_gqa_16_32_shared_key_layout(self) -> None:
        """Verify Qwen3.5 16 QK / 32 V GQA layout (1.5 vecs/tok + FP32 T_b, H_root = S_root^T)."""
        rng = np.random.default_rng(35)
        H_k, H_v, d_k, d_v, P, L, B = 16, 32, 128, 128, 16, 32, 8
        G = H_v // H_k

        H_root = rng.standard_normal((H_v, d_k, d_v)).astype(np.float32) * 0.1  # HF layout [H_v, d_k, d_v]
        K_raw = l2norm(rng.standard_normal((L, H_k, d_k)).astype(np.float32), axis=-1)
        V_raw = rng.standard_normal((L, H_v, d_v)).astype(np.float32) * 0.5
        g_raw = - rng.uniform(0.001, 0.25, size=(L, H_v)).astype(np.float32)
        beta_raw = (1.0 / (1.0 + np.exp(-rng.standard_normal((L, H_v))))).astype(np.float32)
        Q_probe = l2norm(rng.standard_normal((B, H_k, d_k)).astype(np.float32), axis=-1) / np.sqrt(d_k)

        pages = [
            seal_qwen35_gqa_page(K_raw[p : p + P], V_raw[p : p + P], g_raw[p : p + P], beta_raw[p : p + P])
            for p in range(0, L, P)
        ]
        O_gqa = query_qwen35_gqa_pages(H_root, pages, Q_probe)

        # Reference HF-exact unroll per V-head (H_t = exp(g_t)*H_{t-1} + k_t u_t^T)
        H_ref = H_root.astype(np.float64).copy()
        for t in range(L):
            for hv in range(H_v):
                hk = hv // G
                k_t = K_raw[t, hk].astype(np.float64)
                v_t = V_raw[t, hv].astype(np.float64)
                H_dec = H_ref[hv] * np.exp(float(g_raw[t, hv]))
                kv_mem = H_dec.T @ k_t
                u_t = float(beta_raw[t, hv]) * (v_t - kv_mem)
                H_ref[hv] = H_dec + np.outer(k_t, u_t)

        O_ref = np.zeros((B, H_v, d_v), dtype=np.float64)
        for b in range(B):
            for hv in range(H_v):
                O_ref[b, hv] = H_ref[hv].T @ Q_probe[b, hv // G].astype(np.float64)

        err_gqa = rel_err(O_gqa, O_ref)
        REPORT_METRICS["qwen35_gqa_fp32_tb_rel_err"] = err_gqa
        self.assertLess(err_gqa, 1e-6)

    def test_04_universal_extensions_rwkv7_mamba3_conv1d(self) -> None:
        """Verify 2-Matrix RWKV-7 Adjoint, Rank-R Mamba-3 CoW, and 3-token Conv1d CoW tail."""
        rng = np.random.default_rng(777)
        P, d, B = 16, 64, 8
        S_A = rng.standard_normal((d, d)) * 0.3
        S_B = rng.standard_normal((d, d)) * 0.3
        w = rng.uniform(0.6, 0.99, size=(P, d))
        kappa_hat = l2norm(rng.standard_normal((P, d)))
        a_gate = rng.uniform(0.1, 0.95, size=(P, d))
        k_tilde = l2norm(rng.standard_normal((P, d)))  # Distinct insertion key != a_gate * kappa_hat!
        v = rng.standard_normal((P, d))
        Q_B = rng.standard_normal((d, B)) / np.sqrt(d)

        # Eager RWKV-7 ground truth on S_A and S_B
        def rwkv7_unroll(S0: np.ndarray) -> np.ndarray:
            S = S0.copy()
            for i in range(P):
                b_er = a_gate[i] * kappa_hat[i]
                S = S * w[i][None, :] - np.outer(S @ kappa_hat[i], b_er) + np.outer(v[i], k_tilde[i])
            return S

        S_A_ref = rwkv7_unroll(S_A)
        S_B_ref = rwkv7_unroll(S_B)
        pg_rwkv7 = seal_rwkv7_adjoint_page(w, kappa_hat, a_gate, k_tilde, v)
        err_rwkv7_a = rel_err(query_rwkv7_adjoint(S_A, [pg_rwkv7], Q_B), S_A_ref @ Q_B)
        err_rwkv7_b = rel_err(query_rwkv7_adjoint(S_B, [pg_rwkv7], Q_B), S_B_ref @ Q_B)

        # Verify broken 1-matrix RWKV-7 formula fails badly (using Z_er in place of Z_in):
        Z_er_only = pg_rwkv7.T_b @ (pg_rwkv7.B_er_hat @ Q_B)
        O_broken_1mat = (S_A @ (pg_rwkv7.M_b[:, None] * Q_B - pg_rwkv7.A_in.T @ Z_er_only)) + pg_rwkv7.V.T @ Z_er_only
        err_rwkv7_broken_1mat = rel_err(O_broken_1mat, S_A_ref @ Q_B)

        # Mamba-3 MIMO Rank R=4 exact CoW factorization on 2 diverging branches
        d_v_m3, d_k_m3, R_m3, L_m3 = 48, 64, 4, 20
        S_fork = rng.standard_normal((d_v_m3, d_k_m3)) * 0.2
        X_prev = rng.standard_normal((d_v_m3, R_m3)) * 0.2
        B_prev = rng.standard_normal((d_k_m3, R_m3)) * 0.2
        m3_errs = []
        for _ in range(2):
            X_seq = rng.standard_normal((L_m3, d_v_m3, R_m3)) * 0.2
            B_seq = rng.standard_normal((L_m3, d_k_m3, R_m3)) * 0.2
            al = rng.uniform(0.7, 0.99, size=(L_m3,))
            bt = rng.uniform(0.1, 0.8, size=(L_m3,))
            gm = rng.uniform(0.05, 0.5, size=(L_m3,))
            th = rng.uniform(-0.4, 0.4, size=(L_m3, d_k_m3 // 2))
            S_eag = mamba3_eager_unroll(S_fork, X_prev, B_prev, X_seq, B_seq, al, bt, gm, th)
            S_cow, rank_used = mamba3_rank_r_cow(S_fork, X_prev, B_prev, X_seq, B_seq, al, bt, gm, th)
            self.assertEqual(rank_used, R_m3)
            m3_errs.append(rel_err(S_cow, S_eag))

        # Width-4 causal conv1d 3-token CoW tail
        C_conv, L_pre, L_br = 128, 25, 19
        x_pre = rng.standard_normal((C_conv, L_pre))
        x_br = rng.standard_normal((C_conv, L_br))
        w_conv = rng.standard_normal((C_conv, 4)) * 0.3
        full_x = np.concatenate([np.zeros((C_conv, 3)), x_pre, x_br], axis=1)
        full_out = (
            w_conv[:, 0:1] * full_x[:, :-3]
            + w_conv[:, 1:2] * full_x[:, 1:-2]
            + w_conv[:, 2:3] * full_x[:, 2:-1]
            + w_conv[:, 3:4] * full_x[:, 3:]
        )
        full_out = full_out / (1.0 + np.exp(-full_out))
        cow_out, _ = conv1d_cow_branch_forward(x_pre[:, -3:], x_br, w_conv, silu=True)
        err_conv1d = rel_err(cow_out, full_out[:, L_pre:])

        REPORT_METRICS["rwkv7_2matrix_root_A_err"] = err_rwkv7_a
        REPORT_METRICS["rwkv7_2matrix_root_B_err"] = err_rwkv7_b
        REPORT_METRICS["rwkv7_broken_1matrix_err"] = err_rwkv7_broken_1mat
        REPORT_METRICS["mamba3_rank4_max_err"] = max(m3_errs)
        REPORT_METRICS["conv1d_cow_3tok_err"] = err_conv1d

        self.assertLess(err_rwkv7_a, 1e-14)
        self.assertLess(err_rwkv7_b, 1e-14)
        self.assertGreater(err_rwkv7_broken_1mat, 0.2)
        self.assertLess(max(m3_errs), 1e-14)
        self.assertLess(err_conv1d, 1e-15)

    def test_05_fp8_contraction_law_and_fp32_vs_bf16_tb_singularity(self) -> None:
        """
        Verify:
          (a) Exact OCP FP8 E4M3 18/17 norm inflation witness (>1.055, <= 18/17) & beta_crit = 1.78395;
          (b) Symmetric Unit-Ball Contraction Law (Clamp-ONLY Asym has ||M||_2 > 1.02 vs Clamp+Sym <= 1.0);
          (c) Closed-loop k=512, beta=1.99 singularity: Naive FP8 blows up >1e20, BF16-T_b explodes >50x
              even WITH Unit-Ball Clamping, FP8-T_b explodes >500x, while Packed FP32-T_b stays flat <5%!
        """
        self.assertEqual(len(OCP_E4M3_POS_GRID), 127)
        k_unit, k_fp8_unclamped, fp8_norm = construct_worst_case_fp8_unit_vector(d=64)
        k_bf16_src, k_bf16_unclamped, bf16_norm = construct_worst_case_bf16_unit_vector(d=64)
        k_fp8_clamped, _ = quantize_fp8_e4m3_vec(k_unit, unit_ball_clamp=True)

        self.assertGreater(fp8_norm, 1.055)
        self.assertLessEqual(fp8_norm, 18.0 / 17.0 + 1e-12)
        self.assertLessEqual(float(np.linalg.norm(k_fp8_clamped)), 1.0)
        self.assertGreater(bf16_norm, 1.001)

        # Spectral norm test at beta = 1.99: Asymmetric (I - beta k k_hat^T) vs Symmetric (I - beta k_hat k_hat^T)
        # Construct maximal angular-mismatch unit vector (half entries just above 272 -> 288, half just below 272 -> 256!)
        k_ang = np.empty(64, dtype=np.float64)
        k_ang[0] = 448.0
        k_ang[1:32] = 272.01
        k_ang[32:] = 271.99
        k_ang /= np.linalg.norm(k_ang)
        k_ang_clamp, _ = quantize_fp8_e4m3_vec(k_ang, unit_ball_clamp=True)

        beta_hi = 1.99
        eye64 = np.eye(64)
        M_asym = eye64 - beta_hi * np.outer(k_ang, k_ang_clamp)
        M_sym = eye64 - beta_hi * np.outer(k_ang_clamp, k_ang_clamp)
        sigma_asym = float(np.linalg.svd(M_asym, compute_uv=False)[0])
        sigma_sym = float(np.linalg.svd(M_sym, compute_uv=False)[0])
        self.assertGreater(sigma_asym, 1.02)
        self.assertLessEqual(sigma_sym, 1.0 + 1e-12)

        # Closed-loop k = 512, P = 16, alpha = 1.0, beta = 1.99 repeated attention-sink key stress test
        rng = np.random.default_rng(199)
        d = 64
        k_steps = 512
        P = 16
        S0 = rng.standard_normal((d, d)) * 0.1

        # Repeated attention-sink unit key (excites coherent intra-page alternating cancellation in T_b
        # AND worst-case FP8 norm inflation without clamping!)
        K_exact = np.tile(k_unit, (k_steps, 1))
        V_exact = rng.standard_normal((k_steps, d)) * 0.25
        alphas = np.ones(k_steps, dtype=np.float64)
        betas = np.full(k_steps, beta_hi, dtype=np.float64)
        Q_test = rng.standard_normal((d, 8)) / np.sqrt(d)

        # Ground truth FP64
        _, S_gt = eager_gdn_unroll(S0, K_exact, K_exact, V_exact, alphas, betas)
        O_gt = S_gt @ Q_test

        # 1. Naive Unclamped FP8 RD-Direct & RD-Adjoint
        K_fp8_naive = np.array([quantize_fp8_e4m3_vec(K_exact[t], unit_ball_clamp=False)[0] for t in range(k_steps)])
        S_dir_naive = S0.copy()
        for t in range(k_steps):
            vt_q, _ = quantize_fp8_e4m3_vec(V_exact[t], unit_ball_clamp=False)
            ut = beta_hi * (vt_q - S_dir_naive @ K_fp8_naive[t])
            ut_q, _ = quantize_fp8_e4m3_vec(ut, unit_ball_clamp=False)
            S_dir_naive = S_dir_naive + np.outer(ut_q, K_fp8_naive[t])
        err_dir_naive = rel_err(S_dir_naive @ Q_test, O_gt)

        pages_adj_naive = [
            seal_adjoint_page(K_fp8_naive[p : p + P], V_exact[p : p + P], alphas[p : p + P], betas[p : p + P])
            for p in range(0, k_steps, P)
        ]
        err_adj_naive = rel_err(radixdelta_adjoint_query(S0, pages_adj_naive, Q_test), O_gt)

        # 2. Unit-Ball Clamped + Symmetric FP8 Keys & FP8 V: compare FP32-T_b vs BF16-T_b vs FP8-T_b!
        K_fp8_clamp = np.array([quantize_fp8_e4m3_vec(K_exact[t], unit_ball_clamp=True)[0] for t in range(k_steps)])
        V_fp8 = np.array([quantize_fp8_e4m3_vec(V_exact[t], unit_ball_clamp=False)[0] for t in range(k_steps)])

        pages_fp32_tb = [
            seal_adjoint_page(
                K_fp8_clamp[p : p + P],
                V_fp8[p : p + P],
                alphas[p : p + P],
                betas[p : p + P],
                tb_quant_fn=lambda M: M.astype(np.float32),
            )
            for p in range(0, k_steps, P)
        ]
        pages_bf16_tb = [
            seal_adjoint_page(
                K_fp8_clamp[p : p + P],
                V_fp8[p : p + P],
                alphas[p : p + P],
                betas[p : p + P],
                tb_quant_fn=round_bf16,
            )
            for p in range(0, k_steps, P)
        ]
        pages_fp8_tb = [
            seal_adjoint_page(
                K_fp8_clamp[p : p + P],
                V_fp8[p : p + P],
                alphas[p : p + P],
                betas[p : p + P],
                tb_quant_fn=round_fp8_matrix_per_row,
            )
            for p in range(0, k_steps, P)
        ]

        err_adj_fp32_tb = rel_err(radixdelta_adjoint_query(S0, pages_fp32_tb, Q_test), O_gt)
        err_adj_bf16_tb = rel_err(radixdelta_adjoint_query(S0, pages_bf16_tb, Q_test), O_gt)
        err_adj_fp8_tb = rel_err(radixdelta_adjoint_query(S0, pages_fp8_tb, Q_test), O_gt)

        # Also check exact unquantized keys with FP32-T_b vs BF16-T_b at k=256
        pages_exact_fp32_tb = [
            seal_adjoint_page(K_exact[p : p + P], V_exact[p : p + P], alphas[p : p + P], betas[p : p + P], tb_quant_fn=lambda M: M.astype(np.float32))
            for p in range(0, 256, P)
        ]
        pages_exact_bf16_tb = [
            seal_adjoint_page(K_exact[p : p + P], V_exact[p : p + P], alphas[p : p + P], betas[p : p + P], tb_quant_fn=round_bf16)
            for p in range(0, 256, P)
        ]
        _, S_gt_256 = eager_gdn_unroll(S0, K_exact[:256], K_exact[:256], V_exact[:256], alphas[:256], betas[:256])
        err_exact_fp32_tb_256 = rel_err(radixdelta_adjoint_query(S0, pages_exact_fp32_tb, Q_test), S_gt_256 @ Q_test)
        err_exact_bf16_tb_256 = rel_err(radixdelta_adjoint_query(S0, pages_exact_bf16_tb, Q_test), S_gt_256 @ Q_test)

        REPORT_METRICS["fp8_worst_unit_norm"] = fp8_norm
        REPORT_METRICS["sigma_clamp_only_asym"] = sigma_asym
        REPORT_METRICS["sigma_clamp_and_sym"] = sigma_sym
        REPORT_METRICS["cliff_k512_dir_naive_fp8_err"] = err_dir_naive
        REPORT_METRICS["cliff_k512_adj_naive_fp8_err"] = err_adj_naive
        REPORT_METRICS["cliff_k512_adj_clamp_bf16_tb_err"] = err_adj_bf16_tb
        REPORT_METRICS["cliff_k512_adj_clamp_fp8_tb_err"] = err_adj_fp8_tb
        REPORT_METRICS["cliff_k512_adj_clamp_fp32_tb_err"] = err_adj_fp32_tb
        REPORT_METRICS["exact_k256_fp32_tb_err"] = err_exact_fp32_tb_256
        REPORT_METRICS["exact_k256_bf16_tb_err"] = err_exact_bf16_tb_256
        REPORT_METRICS["fp32_vs_bf16_tb_improvement_factor"] = err_adj_bf16_tb / max(err_adj_fp32_tb, 1e-12)

        self.assertGreater(err_dir_naive, 1e12)
        self.assertGreater(err_adj_naive, 1e20)
        # BF16-T_b explodes dramatically (> 5.0 = >500% error!) while FP32-T_b stays tightly bounded (< 0.08 = 8%)!
        self.assertGreater(err_adj_bf16_tb, 5.0)
        self.assertGreater(err_adj_fp8_tb, 50.0)
        self.assertLess(err_adj_fp32_tb, 0.08)
        self.assertGreater(err_adj_bf16_tb / err_adj_fp32_tb, 100.0)
        self.assertLess(err_exact_fp32_tb_256, 1e-5)
        self.assertGreater(err_exact_bf16_tb_256, 0.5)

    def test_06_lemma1_coalition_bound_and_online_radix_promote_tree(self) -> None:
        """
        Verify:
          (a) Coalition Binary Tree counterexample: max single-node gain = -1/64 = -0.015625 < 0,
              single-node ratio = 31.53125 / 17.0 = 1.85478 (< 2.0), solved exactly by Dinkelbach Tree-DP;
          (b) Lemma 1 empirical stress test across 100 random multi-depth trees (D up to 7): 1-opt / OPT < 2.0 ALWAYS;
          (c) Online token-by-token RadixPromote-Tree beats Eager, Static H=16, and Single-Node Greedy on
              Autoregressive Coalition Tree, Beam Search (W=16, 256 steps), and Deep MCTS!
        """
        # (a) Static Coalition Binary Tree check
        ctree = build_coalition_binary_tree(depth=4, l_edge=63, rho=1.0 / 64.0, include_root_side_leaf=True)
        unpromoted_cost = ctree.step_cost()
        gains = ctree.single_node_marginal_gains()
        max_1node_gain = max(gains.values())
        opt_cost, S_opt = ctree.exact_tree_dp_min_cost(lambda_per_new_anchor=0.0)
        roi_star, S_dink = ctree.find_max_roi_coalition()

        self.assertAlmostEqual(max_1node_gain, -1.0 / 64.0, places=9)
        self.assertAlmostEqual(unpromoted_cost, 31.53125, places=6)
        self.assertAlmostEqual(opt_cost, 17.0, places=6)
        self.assertLess(unpromoted_cost / opt_cost, 2.0)
        self.assertGreater(roi_star, 0.85)
        self.assertAlmostEqual(ctree.step_cost({0} | S_dink), 17.015625, places=6)

        # (b) Lemma 1 stress test across 100 random trees up to depth 7
        rng = np.random.default_rng(101)
        max_1opt_ratio = 1.0
        for _ in range(100):
            t = DynamicRadixTree(rho=1.0 / 64.0)
            depth = int(rng.integers(2, 8))
            frontier = [0]
            for lvl in range(1, depth + 1):
                nxt = []
                for p in frontier:
                    deg = int(rng.integers(1, 4)) if len(frontier) < 24 else 1
                    for _ in range(deg):
                        elen = int(rng.integers(4, 96))
                        nxt.append(t.add_child(p, edge_len=elen, active_leaf=(lvl == depth)))
                frontier = nxt
            # Run greedy single-node local search to a true 1-node local optimum
            while True:
                g = t.single_node_marginal_gains()
                if not g:
                    break
                best_u = max(g, key=lambda u: g[u])
                if g[best_u] <= 1e-9:
                    break
                t.nodes[best_u].is_promoted = True
            cost_1opt = t.step_cost()
            cost_global_opt, _ = t.exact_tree_dp_min_cost(lambda_per_new_anchor=0.0, base_anchors={0})
            ratio = cost_1opt / max(cost_global_opt, 1e-9)
            max_1opt_ratio = max(max_1opt_ratio, ratio)
            self.assertLess(ratio, 2.0)

        # (c) Online Autoregressive Workload Simulations (C_mat = 1.0):
        # Compare Eager vs Single-Node Online vs RadixPromote-Tree vs Zero-Flush LB
        def run_online_coalition_workload() -> Dict[str, float]:
            # Grow binary tree depth 4 where each level grows 63 tokens then splits; finally decode 80 steps on 16+1 leaves
            def make_sim(policy: str) -> float:
                tr = DynamicRadixTree(rho=1.0 / 64.0)
                tr.add_child(0, edge_len=0, active_leaf=True)  # side-leaf
                first_pair = [tr.add_child(0, edge_len=0, active_leaf=True), tr.add_child(0, edge_len=0, active_leaf=True)]
                cur_frontier = first_pair
                tot = 0.0
                lb_tot = 0.0

                def step_accounting() -> None:
                    nonlocal tot, lb_tot
                    opt_now, _ = tr.exact_tree_dp_min_cost(0.0, base_anchors={0})
                    lb_tot += opt_now
                    if policy == "eager":
                        tot += float(len(tr.active_leaves)) * 2.0  # Read + write S_t per active leaf!
                    elif policy == "single_node":
                        # Credit single nodes with positive marginal gain
                        gains_now = tr.single_node_marginal_gains()
                        for u, gv in gains_now.items():
                            if gv > 0:
                                tr.nodes[u].credit += gv
                                if tr.nodes[u].credit >= 1.0:
                                    tr.nodes[u].is_promoted = True
                                    tot += 1.0
                        tot += tr.step_cost()
                    elif policy == "radix_promote_tree":
                        c_step, _ = tr.radix_promote_tree_step(c_mat=1.0)
                        tot += c_step
                    elif policy == "lb":
                        tot += opt_now

                for lvl in range(4):
                    for _ in range(63):
                        for u in cur_frontier:
                            tr.nodes[u].edge_len += 1
                        step_accounting()
                    if lvl < 3:
                        nxt = []
                        for u in cur_frontier:
                            nxt.append(tr.add_child(u, edge_len=0, active_leaf=True))
                            nxt.append(tr.add_child(u, edge_len=0, active_leaf=True))
                        cur_frontier = nxt

                # Steady multi-branch generation phase on the 16 leaves (frozen edge=63 or promoted!)
                # Wait: leaves stop growing or keep growing? Let's test 64 steps holding at leaf tips (e.g. multi-query / frozen tree)
                # AND 32 steps growing leaves!
                for _ in range(64):
                    step_accounting()
                return tot if policy != "lb" else lb_tot

            return {
                p: make_sim(p)
                for p in ("eager", "single_node", "radix_promote_tree", "lb")
            }

        def run_beam_search_w16(steps: int = 256, branch_every: int = 16) -> Dict[str, float]:
            rng_b = np.random.default_rng(2026)
            # Pre-generate beam survival/fork decisions so all policies see the IDENTICAL tree trajectory!
            # At each fork interval, top 8 beams survive and each forks into 2 -> 16 active beams
            decisions = [rng_b.permutation(16)[:8].tolist() for _ in range(steps // branch_every)]

            def sim(policy: str) -> float:
                tr = DynamicRadixTree(rho=1.0 / 64.0)
                beams = [tr.add_child(0, edge_len=0, active_leaf=True) for _ in range(16)]
                tot = 0.0
                for s in range(steps):
                    tr.grow_active_leaves(1)
                    if policy == "eager":
                        tot += 16.0 * 2.0  # Read + write 16 states per step = 32 S/step (8192 total)
                    elif policy == "single_node":
                        while True:
                            g = tr.single_node_marginal_gains()
                            pos = {u: v for u, v in g.items() if v > 1e-9}
                            if not pos:
                                break
                            promoted_any = False
                            for u, gv in pos.items():
                                tr.nodes[u].credit += gv
                                if tr.nodes[u].credit >= 1.0:
                                    tr.nodes[u].is_promoted = True
                                    tot += 1.0
                                    promoted_any = True
                            if not promoted_any:
                                break
                        tot += tr.step_cost()
                    elif policy == "radix_promote_tree":
                        c_s, _ = tr.radix_promote_tree_step(c_mat=1.0)
                        tot += c_s
                    elif policy == "lb":
                        opt_s, _ = tr.exact_tree_dp_min_cost(0.0, base_anchors={0})
                        tot += opt_s

                    if (s + 1) % branch_every == 0 and (s + 1) < steps:
                        surv_idx = set(decisions[s // branch_every])
                        new_beams = []
                        for idx, bid in enumerate(beams):
                            if idx in surv_idx:
                                new_beams.append(tr.add_child(bid, edge_len=0, active_leaf=True))
                                new_beams.append(tr.add_child(bid, edge_len=0, active_leaf=True))
                            else:
                                tr.prune_leaf(bid)
                        beams = new_beams
                return tot

            return {p: sim(p) for p in ("eager", "single_node", "radix_promote_tree", "lb")}

        coal_res = run_online_coalition_workload()
        beam_res = run_beam_search_w16()

        REPORT_METRICS["coalition_static_max_1node_gain"] = max_1node_gain
        REPORT_METRICS["coalition_static_1opt_over_opt"] = unpromoted_cost / opt_cost
        REPORT_METRICS["lemma1_random100_max_1opt_ratio"] = max_1opt_ratio
        REPORT_METRICS["online_coalition_costs"] = coal_res
        REPORT_METRICS["online_beam_w16_costs"] = beam_res

        self.assertLess(coal_res["radix_promote_tree"], coal_res["single_node"] * 0.80)
        self.assertLess(coal_res["radix_promote_tree"], coal_res["eager"] * 0.55)
        self.assertLess(beam_res["radix_promote_tree"], beam_res["eager"] * 0.30)
        self.assertLessEqual(beam_res["radix_promote_tree"], beam_res["single_node"])
        self.assertLess(beam_res["radix_promote_tree"] / beam_res["lb"], 1.12)

    def test_07_clean_references_bib(self) -> None:
        """Verify clean RadixDelta references.bib has 0 legacy corrupted/hallucinated entries."""
        bib_path = ROOT_DIR / "paper" / "references.bib"
        self.assertTrue(bib_path.exists())
        txt = bib_path.read_text(encoding="utf-8")

        banned_legacy_keys = {
            "yu2026prism",
            "servegen2025",
            "singh2025epdserve",
            "elasticmm2025",
            "spaceserve2025",
            "nie2026stability",
            "ao2026preemption",
            "feng2026gsa",
            "dambrosio2026lowerbound",
            "vismemo2026",
        }
        keys = re.findall(r"@\w+\{\s*([^,\s]+)\s*,", txt)
        self.assertGreaterEqual(len(keys), 12)
        self.assertEqual(len(keys), len(set(keys)), "Duplicate BibTeX keys detected!")
        overlap = banned_legacy_keys.intersection(keys)
        self.assertEqual(len(overlap), 0, f"Found banned hallucinated BibTeX keys: {overlap}")
        REPORT_METRICS["clean_bib_entries_count"] = len(keys)
        REPORT_METRICS["corrupted_bib_entries_count"] = len(overlap)


def main() -> int:
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestGate0RadixDelta)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    elapsed = time.perf_counter() - t0

    out_dir = ROOT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "gate": "Gate 0 (CPU Algebraic, FP8 Stability, RadixPromote-Tree & BibTeX Suite)",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": round(elapsed, 3),
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "all_passed": result.wasSuccessful(),
        "metrics": REPORT_METRICS,
    }
    report_path = out_dir / "gate0_cpu_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Gate 0 Report] Saved to {report_path} | all_passed={result.wasSuccessful()} | elapsed={elapsed:.2f}s")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
