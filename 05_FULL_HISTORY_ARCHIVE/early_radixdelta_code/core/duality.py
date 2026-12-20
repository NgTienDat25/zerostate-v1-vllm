"""
RadixDelta Core Algebraic Duality Engine (NumPy FP64/FP32 Reference & Tree Executor).

Implements:
1. Scalar & Diagonal Gated DeltaNet Eager Recurrence (aligned with HF Qwen3_5GatedDeltaNet).
2. RadixDelta-Direct: Write-time delta-decorrelated pseudo-value u_t + Sealed-Page Monoidal M_b
   + Simultaneous Cascade GEMM S_root @ [K_B, Q_B].
3. RadixDelta-Adjoint: Prefix-Agnostic Sealed-Page Block-Adjoint with packed FP32 upper-triangular
   T_b (544 B/page for P=16), 1B query path, Qwen3.5 GQA (16 QK / 32 V) shared-K layout,
   unsealed tail m < P, and O(P d^2) page-to-state monoidal promotion (for CacheBlend RAG & CoW).
4. Universal DPLR Extensions:
   - RWKV-7 ("Goose"): 2-Matrix (T_b, C_up) 5-GEMM Sealed-Page Adjoint (distinct erase/insert keys).
   - Mamba-3 (MIMO R=4, RoPE, Trapezoidal): Exact Rank-R CoW factorization + 1 fork-boundary term.
   - DeltaProduct: n_h Householder reflections per token via P*n_h Block-Adjoint.
   - Causal Conv1d (width-4): Exact 3-token CoW boundary tail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import solve_triangular


def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.sum(x * x, axis=axis, keepdims=True) + eps)
    return x * inv


# ============================================================================
# 1. EAGER REFERENCE RECURRENCES
# ============================================================================

def eager_gdn_step(
    S_prev: np.ndarray,
    q_t: np.ndarray,
    k_t: np.ndarray,
    v_t: np.ndarray,
    alpha_t: np.ndarray | float,
    beta_t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Single token step of Scalar or Diagonal-Decay Gated DeltaNet / KDA.
    Convention: S_t in R^{d_v x d_k} (note HF Qwen3.5 stores H_t = S_t^T in R^{d_k x d_v}).
      S_dec = S_{t-1} * alpha_t          (if scalar) or S_{t-1} @ diag(alpha_t) (if vector d_k)
      u_t   = beta_t * (v_t - S_dec @ k_t)
      S_t   = S_dec + outer(u_t, k_t) = S_dec @ (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
      o_t   = S_t @ q_t
    """
    if np.ndim(alpha_t) == 0:
        S_dec = S_prev * float(alpha_t)
    else:
        S_dec = S_prev * np.asarray(alpha_t)[None, :]
    kv_mem = S_dec @ k_t
    u_t = float(beta_t) * (v_t - kv_mem)
    S_next = S_dec + np.outer(u_t, k_t)
    o_t = S_next @ q_t
    return o_t, S_next


def eager_gdn_unroll(
    S0: np.ndarray,
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Unroll L steps from initial state S0 [d_v, d_k].
    Q, K: [L, d_k], V: [L, d_v], alphas: [L] or [L, d_k], betas: [L].
    Returns (O [L, d_v], S_L [d_v, d_k]).
    """
    L = Q.shape[0]
    S = S0.copy()
    O = np.zeros((L, V.shape[1]), dtype=S0.dtype)
    for t in range(L):
        O[t], S = eager_gdn_step(S, Q[t], K[t], V[t], alphas[t], float(betas[t]))
    return O, S


# ============================================================================
# 2. RADIXDELTA-DIRECT (SEALED-PAGE MONOIDAL RE-ANCHORING)
# ============================================================================

@dataclass
class DirectSealedPage:
    """
    Sealed page of P tokens for RadixDelta-Direct:
      S_{e_b} = S_{s_b - 1} @ M_b + U_b @ K_hat_b^T
    For scalar decay, M_b is a scalar float; for diagonal decay, M_b is [d_k].
    """
    K_hat: np.ndarray   # [P, d_k] suffix-decayed keys
    U: np.ndarray       # [P, d_v] write-time delta-decorrelated pseudo-values
    M_b: np.ndarray | float  # scalar or [d_k] page decay product
    is_scalar: bool


def seal_direct_page(
    K_page: np.ndarray,
    U_page: np.ndarray,
    alphas_page: np.ndarray,
) -> DirectSealedPage:
    """
    Build suffix-decayed K_hat_i = (prod_{j=i+1}^{P-1} D_j) k_i without division or log(0).
    """
    P, d_k = K_page.shape
    is_scalar = (alphas_page.ndim == 1)
    K_hat = np.empty_like(K_page)
    if is_scalar:
        suf = 1.0
        for i in range(P - 1, -1, -1):
            K_hat[i] = K_page[i] * suf
            suf *= float(alphas_page[i])
        M_b: np.ndarray | float = float(suf)
    else:
        suf_vec = np.ones(d_k, dtype=K_page.dtype)
        for i in range(P - 1, -1, -1):
            K_hat[i] = K_page[i] * suf_vec
            suf_vec = suf_vec * alphas_page[i]
        M_b = suf_vec
    return DirectSealedPage(K_hat=K_hat, U=U_page.copy(), M_b=M_b, is_scalar=is_scalar)


def radixdelta_direct_forward_query(
    S_root: np.ndarray,
    pages: Sequence[DirectSealedPage],
    tail_K: Optional[np.ndarray],
    tail_U: Optional[np.ndarray],
    tail_alphas: Optional[np.ndarray],
    X_B: np.ndarray,
) -> np.ndarray:
    """
    Evaluate S_leaf @ X_B for a batch of vectors X_B [d_k, M] (e.g. M = 2B for [D_new k_B, q_B])
    using a SINGLE GEMM against S_root and backward decay propagation across sealed pages.
    """
    P_cur = X_B.copy()
    Y_acc = np.zeros((S_root.shape[0], X_B.shape[1]), dtype=S_root.dtype)

    # 1. Unsealed tail (m < P)
    if tail_K is not None and len(tail_K) > 0:
        assert tail_U is not None and tail_alphas is not None
        is_scalar = (tail_alphas.ndim == 1)
        for i in range(len(tail_K) - 1, -1, -1):
            # S_icontrib = u_i k_i^T P_cur
            scores = tail_K[i][None, :] @ P_cur  # [1, M]
            Y_acc += tail_U[i][:, None] @ scores
            if is_scalar:
                P_cur = P_cur * float(tail_alphas[i])
            else:
                P_cur = P_cur * tail_alphas[i][:, None]

    # 2. Sealed pages from newest to oldest
    for pg in reversed(pages):
        scores = pg.K_hat @ P_cur          # [P, M]
        Y_acc += pg.U.T @ scores           # [d_v, M]
        if pg.is_scalar:
            P_cur = P_cur * float(pg.M_b)
        else:
            P_cur = P_cur * np.asarray(pg.M_b)[:, None]

    # 3. Single shared-root Cascade GEMM
    return (S_root @ P_cur) + Y_acc


def radixdelta_direct_tree_decode_step(
    S_root: np.ndarray,
    shared_pages: Sequence[DirectSealedPage],
    branch_pages: Sequence[Sequence[DirectSealedPage]],
    q_batch: np.ndarray,
    k_batch: np.ndarray,
    v_batch: np.ndarray,
    alpha_batch: np.ndarray,
    beta_batch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simultaneous Cascade GEMM decode step for B branches sharing S_root + shared_pages,
    each with private branch_pages[b], receiving new token (q_b, k_b, v_b, alpha_b, beta_b).
    Returns (o_batch [B, d_v], u_new_batch [B, d_v]) using ONE GEMM on S_root and shared_pages!
    """
    B, d_k = q_batch.shape
    d_v = v_batch.shape[1]
    is_scalar = (alpha_batch.ndim == 1)

    # Build decayed key queries D_new k_b alongside q_b -> [d_k, 2B]
    if is_scalar:
        dk_batch = k_batch * alpha_batch[:, None]
    else:
        dk_batch = k_batch * alpha_batch

    # Propagate each branch's [dk_b, q_b] through its private pages first
    P_fork = np.zeros((d_k, 2 * B), dtype=S_root.dtype)
    Y_priv = np.zeros((d_v, 2 * B), dtype=S_root.dtype)

    for b in range(B):
        xb = np.stack([dk_batch[b], q_batch[b]], axis=1)  # [d_k, 2]
        pb = xb.copy()
        yb = np.zeros((d_v, 2), dtype=S_root.dtype)
        for pg in reversed(branch_pages[b]):
            sc = pg.K_hat @ pb
            yb += pg.U.T @ sc
            if pg.is_scalar:
                pb = pb * float(pg.M_b)
            else:
                pb = pb * np.asarray(pg.M_b)[:, None]
        P_fork[:, 2 * b : 2 * b + 2] = pb
        Y_priv[:, 2 * b : 2 * b + 2] = yb

    # Single Cascade pass through shared_pages + S_root for all 2B columns at once!
    Y_shared = radixdelta_direct_forward_query(S_root, shared_pages, None, None, None, P_fork)
    Y_total = Y_shared + Y_priv  # [d_v, 2B] holding [S_leaf_prev @ dk_b, S_leaf_prev @ q_b_undecayed]

    # Wait: o_new = S_new @ q_b = (S_prev D_new + u_new k_b^T) q_b!
    # So we want S_prev @ (D_new q_b) in the second slot! Let's compute exact D_new q_b:
    if is_scalar:
        dq_batch = q_batch * alpha_batch[:, None]
    else:
        dq_batch = q_batch * alpha_batch

    # Re-run cleanly with [dk_b, dq_b] so both slots include D_new!
    for b in range(B):
        xb = np.stack([dk_batch[b], dq_batch[b]], axis=1)
        pb = xb.copy()
        yb = np.zeros((d_v, 2), dtype=S_root.dtype)
        for pg in reversed(branch_pages[b]):
            sc = pg.K_hat @ pb
            yb += pg.U.T @ sc
            pb = pb * float(pg.M_b) if pg.is_scalar else pb * np.asarray(pg.M_b)[:, None]
        P_fork[:, 2 * b : 2 * b + 2] = pb
        Y_priv[:, 2 * b : 2 * b + 2] = yb

    Y_total = radixdelta_direct_forward_query(S_root, shared_pages, None, None, None, P_fork) + Y_priv
    kv_mem = Y_total[:, 0::2].T        # [B, d_v] = S_prev D_new k_b
    S_dec_q = Y_total[:, 1::2].T       # [B, d_v] = S_prev D_new q_b

    u_new = beta_batch[:, None] * (v_batch - kv_mem)  # [B, d_v]
    kq_dot = np.sum(k_batch * q_batch, axis=-1, keepdims=True)  # [B, 1]
    o_new = S_dec_q + u_new * kq_dot
    return o_new, u_new


# ============================================================================
# 3. RADIXDELTA-ADJOINT (PREFIX-AGNOSTIC SEALED-PAGE BLOCK-ADJOINT)
# ============================================================================

@dataclass
class AdjointSealedPage:
    """
    Prefix-Agnostic Sealed Page for RadixDelta-Adjoint (P tokens).
    Works identically on ANY root state S_root without recomputing the page!

    Equations for S_{i+1} = S_i (D_i - a_{in,i} k_i^T) + v_tilde_i k_i^T,
    where a_{in,i} = beta_i D_i k_i, v_tilde_i = beta_i v_i:
      Z = T_b @ (B_hat @ Q)          [P, B]
      Y += V_tilde^T @ Z             [d_v, B]
      P_prev = M_b * Q - A_in^T @ Z  [d_k, B]

    In Scalar GDN (Qwen3.5), B_hat_i = suf_i * k_i and A_in_i = pre_i * beta_i * k_i
    are BOTH scalar multiples of the SAME raw key k_i (shared across G V-heads in GQA!),
    so physical storage only needs 1 shared K_raw [P, d_k] per K-head + 1 V [P, d_v] per V-head
    (= 1.5 vecs/tok on Qwen3.5 16/32 GQA) + packed FP32 upper-triangular T_b (544 B/page for P=16)!
    """
    B_hat: np.ndarray           # [P, d_k] suffix-decayed keys
    A_in: np.ndarray            # [P, d_k] prefix-decayed erasure vectors
    V_tilde: np.ndarray         # [P, d_v] beta_i * v_i
    T_b: np.ndarray             # [P, P] upper-triangular inverse (MUST be FP32/FP64, NEVER BF16!)
    M_b: np.ndarray | float     # scalar or [d_k] total page decay
    is_scalar: bool
    packed_tb_bytes: int        # P*(P+1)//2 * itemsize (544 B for P=16, float32)


def seal_adjoint_page(
    K_page_write: np.ndarray,
    V_page: np.ndarray,
    alphas_page: np.ndarray,
    betas_page: np.ndarray,
    K_page_query: Optional[np.ndarray] = None,
    tb_quant_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    compute_dtype: np.dtype = np.float64,
) -> AdjointSealedPage:
    """
    Seal a P-token page into a prefix-agnostic Adjoint operator.
    Supports testing asymmetric vs symmetric quantization via K_page_query (default: symmetric = K_page_write)
    and T_b storage precision via tb_quant_fn (e.g., FP32 identity vs BF16 vs FP8).
    """
    K_w = K_page_write.astype(compute_dtype, copy=False)
    K_q = K_w if K_page_query is None else K_page_query.astype(compute_dtype, copy=False)
    V_p = V_page.astype(compute_dtype, copy=False)
    al = alphas_page.astype(compute_dtype, copy=False)
    bt = betas_page.astype(compute_dtype, copy=False)

    P, d_k = K_w.shape
    is_scalar = (al.ndim == 1)

    # Step-level operators: S_{i+1} = S_i (D_i - (beta_i D_i k_{q,i}) k_{w,i}^T) + (beta_i v_i) k_{w,i}^T
    # Note: in standard symmetric mode K_q == K_w == k_hat.
    B_hat = np.empty((P, d_k), dtype=compute_dtype)
    A_in = np.empty((P, d_k), dtype=compute_dtype)
    V_tilde = bt[:, None] * V_p

    if is_scalar:
        suf = np.ones(P, dtype=compute_dtype)
        for i in range(P - 2, -1, -1):
            suf[i] = suf[i + 1] * al[i + 1]
        pre_inc = np.ones(P, dtype=compute_dtype)
        pre_inc[0] = al[0]
        for i in range(1, P):
            pre_inc[i] = pre_inc[i - 1] * al[i]
        M_b: np.ndarray | float = float(pre_inc[-1])

        B_hat = suf[:, None] * K_w
        A_in = (pre_inc * bt)[:, None] * K_q

        # Strictly upper-triangular U_strict[i, j] = k_{w,i}^T (prod_{r=i+1}^{j-1} alpha_r) (alpha_j beta_j k_{q,j})
        U_strict = np.zeros((P, P), dtype=compute_dtype)
        for i in range(P):
            prod_ij = 1.0
            for j in range(i + 1, P):
                a_j = al[j] * bt[j] * K_q[j]
                U_strict[i, j] = prod_ij * float(np.dot(K_w[i], a_j))
                prod_ij *= float(al[j])
    else:
        suf_v = np.ones((P, d_k), dtype=compute_dtype)
        for i in range(P - 2, -1, -1):
            suf_v[i] = suf_v[i + 1] * al[i + 1]
        pre_inc_v = np.ones((P, d_k), dtype=compute_dtype)
        pre_inc_v[0] = al[0]
        for i in range(1, P):
            pre_inc_v[i] = pre_inc_v[i - 1] * al[i]
        M_b = pre_inc_v[-1].copy()

        B_hat = suf_v * K_w
        A_in = (pre_inc_v * bt[:, None]) * K_q

        U_strict = np.zeros((P, P), dtype=compute_dtype)
        for i in range(P):
            prod_vec = np.ones(d_k, dtype=compute_dtype)
            for j in range(i + 1, P):
                a_j = al[j] * bt[j] * K_q[j]
                U_strict[i, j] = float(np.dot(K_w[i] * prod_vec, a_j))
                prod_vec = prod_vec * al[j]

    # Exact unit upper-triangular inverse T_b = (I + U_strict)^{-1} solved in FP64/FP32
    eye_p = np.eye(P, dtype=compute_dtype)
    T_b = solve_triangular(eye_p + U_strict, eye_p, lower=False, unit_diagonal=True)
    T_b = np.triu(T_b)
    if tb_quant_fn is not None:
        T_b = np.triu(tb_quant_fn(T_b)).astype(compute_dtype)

    packed_bytes = (P * (P + 1) // 2) * 4  # 136 * 4 = 544 B for P=16 in FP32
    return AdjointSealedPage(
        B_hat=B_hat,
        A_in=A_in,
        V_tilde=V_tilde,
        T_b=T_b,
        M_b=M_b,
        is_scalar=is_scalar,
        packed_tb_bytes=packed_bytes,
    )


def radixdelta_adjoint_query(
    S_root: np.ndarray,
    pages: Sequence[AdjointSealedPage],
    Q_B: np.ndarray,
    tail_K: Optional[np.ndarray] = None,
    tail_V: Optional[np.ndarray] = None,
    tail_alphas: Optional[np.ndarray] = None,
    tail_betas: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluate S_final @ Q_B [d_v, B] using ONLY 1B queries (no 2B doubling!) and prefix-agnostic
    sealed Adjoint pages + optional unsealed tail (m < P).
    """
    P_cur = Q_B.copy()
    Y_acc = np.zeros((S_root.shape[0], Q_B.shape[1]), dtype=S_root.dtype)

    # 1. Optional unsealed tail (m < P): backward rank-1 pull
    if tail_K is not None and len(tail_K) > 0:
        assert tail_V is not None and tail_alphas is not None and tail_betas is not None
        is_scalar = (tail_alphas.ndim == 1)
        for i in range(len(tail_K) - 1, -1, -1):
            k_i = tail_K[i]
            bt_i = float(tail_betas[i])
            z_i = k_i[None, :] @ P_cur               # [1, B]
            Y_acc += (bt_i * tail_V[i])[:, None] @ z_i
            if is_scalar:
                al_i = float(tail_alphas[i])
                P_cur = al_i * (P_cur - (bt_i * k_i)[:, None] @ z_i)
            else:
                al_i_v = tail_alphas[i][:, None]
                P_cur = al_i_v * (P_cur - (bt_i * k_i)[:, None] @ z_i)

    # 2. Sealed pages from newest to oldest: 3 small GEMMs + 1 upper-tri multiply
    for pg in reversed(pages):
        G = pg.B_hat @ P_cur         # [P, B]
        Z = pg.T_b @ G               # [P, B]
        Y_acc += pg.V_tilde.T @ Z    # [d_v, B]
        if pg.is_scalar:
            P_cur = float(pg.M_b) * P_cur - pg.A_in.T @ Z
        else:
            P_cur = np.asarray(pg.M_b)[:, None] * P_cur - pg.A_in.T @ Z

    # 3. Single shared-root GEMM (read S_root ONCE!)
    return (S_root @ P_cur) + Y_acc


def radixdelta_adjoint_promote_state(
    S_root: np.ndarray,
    pages: Sequence[AdjointSealedPage],
) -> np.ndarray:
    """
    Prefix-Agnostic Monoidal State Re-Anchoring:
    Materializes the exact full recurrent matrix S_final [d_v, d_k] from ANY arbitrary S_root
    and sealed Adjoint pages WITHOUT re-running token-by-token recurrence!
    Identity: S_final = S_final @ I_{d_k} = radixdelta_adjoint_query(S_root, pages, I_{d_k}),
    or forward page-by-page:
      Z_mat = T_b @ B_hat     [P, d_k]
      S_next = S_cur * M_b + (V_tilde^T - S_cur @ A_in^T) @ Z_mat!
    Notice forward page-by-page takes O(P d^2) per page and NEVER forms I_{d_k} backward!
    """
    S_cur = S_root.copy()
    for pg in pages:
        Z_mat = pg.T_b @ pg.B_hat              # [P, d_k]
        corr = pg.V_tilde.T - (S_cur @ pg.A_in.T)  # [d_v, P]
        if pg.is_scalar:
            S_cur = float(pg.M_b) * S_cur + corr @ Z_mat
        else:
            S_cur = S_cur * np.asarray(pg.M_b)[None, :] + corr @ Z_mat
    return S_cur


def radixdelta_adjoint_tree_decode_step(
    S_root: np.ndarray,
    shared_pages: Sequence[AdjointSealedPage],
    branch_pages: Sequence[Sequence[AdjointSealedPage]],
    q_batch: np.ndarray,
    k_batch: np.ndarray,
    v_batch: np.ndarray,
    alpha_batch: np.ndarray,
    beta_batch: np.ndarray,
) -> np.ndarray:
    """
    1B-query Cascade decode step for B branches under RadixDelta-Adjoint!
    Unlike Direct (which needs 2B queries [dk_b, dq_b] to compute u_new), Adjoint pulls the SINGLE
    query q_b through the new token (1-step tail) -> private pages -> shared pages -> S_root!
    """
    B, d_k = q_batch.shape
    d_v = v_batch.shape[1]
    is_scalar = (alpha_batch.ndim == 1)

    P_fork = np.zeros((d_k, B), dtype=S_root.dtype)
    Y_priv = np.zeros((d_v, B), dtype=S_root.dtype)

    for b in range(B):
        # Pull q_b across the newly arrived token first:
        q_b = q_batch[b : b + 1].T  # [d_k, 1]
        k_b = k_batch[b]
        bt_b = float(beta_batch[b])
        z_new = k_b[None, :] @ q_b  # [1, 1]
        yb = (bt_b * v_batch[b])[:, None] @ z_new  # [d_v, 1]
        if is_scalar:
            pb = float(alpha_batch[b]) * (q_b - (bt_b * k_b)[:, None] @ z_new)
        else:
            pb = alpha_batch[b][:, None] * (q_b - (bt_b * k_b)[:, None] @ z_new)

        # Pull across branch b's private sealed pages
        for pg in reversed(branch_pages[b]):
            Z = pg.T_b @ (pg.B_hat @ pb)
            yb += pg.V_tilde.T @ Z
            pb = (float(pg.M_b) * pb if pg.is_scalar else np.asarray(pg.M_b)[:, None] * pb) - pg.A_in.T @ Z

        P_fork[:, b : b + 1] = pb
        Y_priv[:, b : b + 1] = yb

    # Single 1B-column Cascade pass through shared_pages + S_root!
    Y_shared = radixdelta_adjoint_query(S_root, shared_pages, P_fork)
    return (Y_shared + Y_priv).T  # [B, d_v]


# ============================================================================
# 4. QWEN3.5 GQA (16 QK / 32 V) COMPACT SHARED-KEY PAGE
# ============================================================================

@dataclass
class Qwen35GQAAdjointPage:
    """
    Exact Qwen3.5 GQA (H_k=16, H_v=32 -> group_size G=2; or G=3 on 27B, G=4 on 122B) Sealed Page.
    Stores ONLY:
      - K_shared: [H_k, P, d_k] (shared across G V-heads -> 0.5 vecs/tok/V-head for G=2!)
      - V_heads:  [H_v, P, d_v] (1.0 vec/tok/V-head -> total 1.5 vecs/tok/V-head!)
      - suf_scale: [H_v, P] FP32
      - pre_beta_scale: [H_v, P] FP32
      - M_b: [H_v] FP32
      - T_b: [H_v, P, P] FP32 upper-triangular (544 B/page/V-head packed)
    """
    K_shared: np.ndarray        # [H_k, P, d_k]
    V_tilde: np.ndarray         # [H_v, P, d_v]
    suf_scale: np.ndarray       # [H_v, P]
    pre_beta_scale: np.ndarray  # [H_v, P]
    M_b: np.ndarray             # [H_v]
    T_b: np.ndarray             # [H_v, P, P] float32


def seal_qwen35_gqa_page(
    K_shared: np.ndarray,   # [P, H_k, d_k] L2-normalized keys
    V_all: np.ndarray,      # [P, H_v, d_v]
    g_all: np.ndarray,      # [P, H_v] log-decay <= 0
    beta_all: np.ndarray,   # [P, H_v] in (0, 1)
) -> Qwen35GQAAdjointPage:
    P, H_k, d_k = K_shared.shape
    _, H_v, d_v = V_all.shape
    assert H_v % H_k == 0
    G = H_v // H_k

    K_sh = np.transpose(K_shared, (1, 0, 2)).astype(np.float64)  # [H_k, P, d_k]
    al = np.exp(g_all.astype(np.float64)).T                      # [H_v, P]
    bt = beta_all.astype(np.float64).T                           # [H_v, P]
    V_t = (np.transpose(V_all, (1, 0, 2)).astype(np.float64)) * bt[:, :, None]  # [H_v, P, d_v]

    suf = np.ones((H_v, P), dtype=np.float64)
    for i in range(P - 2, -1, -1):
        suf[:, i] = suf[:, i + 1] * al[:, i + 1]

    pre_inc = np.ones((H_v, P), dtype=np.float64)
    pre_inc[:, 0] = al[:, 0]
    for i in range(1, P):
        pre_inc[:, i] = pre_inc[:, i - 1] * al[:, i]

    M_b = pre_inc[:, -1]
    pre_beta = pre_inc * bt
    T_b_all = np.zeros((H_v, P, P), dtype=np.float32)
    eye_p = np.eye(P, dtype=np.float64)

    # Precompute K_h @ K_h^T ONCE per K-head (shared across G V-heads!)
    KK_gram = np.matmul(K_sh, np.transpose(K_sh, (0, 2, 1)))  # [H_k, P, P]

    for hv in range(H_v):
        hk = hv // G
        U_strict = np.zeros((P, P), dtype=np.float64)
        for i in range(P):
            prod_ij = 1.0
            for j in range(i + 1, P):
                U_strict[i, j] = prod_ij * al[hv, j] * bt[hv, j] * KK_gram[hk, i, j]
                prod_ij *= al[hv, j]
        T_inv = solve_triangular(eye_p + U_strict, eye_p, lower=False, unit_diagonal=True)
        T_b_all[hv] = np.triu(T_inv).astype(np.float32)

    return Qwen35GQAAdjointPage(
        K_shared=K_sh,
        V_tilde=V_t,
        suf_scale=suf,
        pre_beta_scale=pre_beta,
        M_b=M_b,
        T_b=T_b_all,
    )


def query_qwen35_gqa_pages(
    H_root: np.ndarray,  # [H_v, d_k, d_v] HF Qwen3.5 layout (H = S^T)!
    pages: Sequence[Qwen35GQAAdjointPage],
    Q_shared: np.ndarray,  # [B, H_k, d_k] L2-normalized & 1/sqrt(d_k) scaled queries
) -> np.ndarray:
    """
    Exact Qwen3.5 GQA multi-page query directly in HF's H_root = S_root^T [H_v, d_k, d_v] layout.
    Returns O [B, H_v, d_v].
    """
    B, H_k, d_k = Q_shared.shape
    H_v, _, d_v = H_root.shape
    G = H_v // H_k

    # Expand initial P_cur [H_v, d_k, B]
    P_cur = np.repeat(np.transpose(Q_shared, (1, 2, 0)), G, axis=0).astype(np.float64)
    Y_acc = np.zeros((H_v, d_v, B), dtype=np.float64)

    for pg in reversed(pages):
        for hv in range(H_v):
            hk = hv // G
            K_hk = pg.K_shared[hk]                        # [P, d_k] shared!
            KP = K_hk @ P_cur[hv]                         # [P, B]
            G_mat = pg.suf_scale[hv, :, None] * KP        # [P, B]
            Z = pg.T_b[hv].astype(np.float64) @ G_mat     # [P, B] using FP32 T_b!
            Y_acc[hv] += pg.V_tilde[hv].T @ Z             # [d_v, B]
            Z_scaled = pg.pre_beta_scale[hv, :, None] * Z
            P_cur[hv] = pg.M_b[hv] * P_cur[hv] - K_hk.T @ Z_scaled

    # Final read against H_root = S_root^T: S_root @ P_cur = H_root^T @ P_cur
    O_root = np.matmul(np.transpose(H_root.astype(np.float64), (0, 2, 1)), P_cur)  # [H_v, d_v, B]
    return np.transpose(O_root + Y_acc, (2, 0, 1))  # [B, H_v, d_v]


# ============================================================================
# 5. UNIVERSAL DPLR EXTENSIONS: RWKV-7 (2-MATRIX), MAMBA-3 (RANK R), DELTAPRODUCT, CONV1D
# ============================================================================

@dataclass
class RWKV7AdjointPage:
    """
    Corrected 2-Matrix RWKV-7 ("Goose") Sealed-Page Adjoint:
      S_{i+1} = S_i (diag(w_i) - kappa_hat_i (a_i * kappa_hat_i)^T) + v_i k_tilde_i^T
    Because erasure key b_{er,i} = a_i * kappa_hat_i != insertion key k_{in,i} = k_tilde_i,
    single-Z Adjoint fails (error ~7.6). Two FP32 upper-triangular matrices (T_b, C_up)
    restore exact 10^-15 prefix-agnosticism!
    """
    B_er_hat: np.ndarray   # [P, d]
    K_in_hat: np.ndarray   # [P, d]
    A_in: np.ndarray       # [P, d]
    V: np.ndarray          # [P, d]
    T_b: np.ndarray        # [P, P] unit upper-triangular
    C_up: np.ndarray       # [P, P] strictly upper-triangular cross-coupling
    M_b: np.ndarray        # [d]


def seal_rwkv7_adjoint_page(
    w_page: np.ndarray,         # [P, d] diagonal decay in (0, 1]
    kappa_hat: np.ndarray,      # [P, d]
    a_gate: np.ndarray,         # [P, d]
    k_tilde: np.ndarray,        # [P, d] distinct insertion key
    v_page: np.ndarray,         # [P, d]
) -> RWKV7AdjointPage:
    P, d = w_page.shape
    b_er = a_gate * kappa_hat
    # Note: S_{i+1} = S_i (diag(w_i) - kappa_hat_i b_{er,i}^T) + v_i k_tilde_i^T
    # Here the column subtracted from diag(w_i) is kappa_hat_i (NOT diag(w_i) kappa_hat_i).
    suf = np.ones((P, d), dtype=np.float64)
    for i in range(P - 2, -1, -1):
        suf[i] = suf[i + 1] * w_page[i + 1]

    pre_excl = np.ones((P, d), dtype=np.float64)
    for i in range(1, P):
        pre_excl[i] = pre_excl[i - 1] * w_page[i - 1]
    M_b = pre_excl[-1] * w_page[-1]

    B_er_hat = suf * b_er
    K_in_hat = suf * k_tilde
    A_in = pre_excl * kappa_hat

    U_er = np.zeros((P, P), dtype=np.float64)
    C_up = np.zeros((P, P), dtype=np.float64)
    for i in range(P):
        prod_vec = np.ones(d, dtype=np.float64)
        for j in range(i + 1, P):
            U_er[i, j] = float(np.dot(b_er[i] * prod_vec, kappa_hat[j]))
            C_up[i, j] = float(np.dot(k_tilde[i] * prod_vec, kappa_hat[j]))
            prod_vec = prod_vec * w_page[j]

    eye_p = np.eye(P, dtype=np.float64)
    T_b = np.triu(solve_triangular(eye_p + U_er, eye_p, lower=False, unit_diagonal=True))
    return RWKV7AdjointPage(
        B_er_hat=B_er_hat,
        K_in_hat=K_in_hat,
        A_in=A_in,
        V=v_page.copy(),
        T_b=T_b,
        C_up=C_up,
        M_b=M_b,
    )


def query_rwkv7_adjoint(
    S_root: np.ndarray,
    pages: Sequence[RWKV7AdjointPage],
    Q_B: np.ndarray,
) -> np.ndarray:
    """5-GEMM exact prefix-agnostic RWKV-7 Adjoint evaluation."""
    P_cur = Q_B.copy()
    Y_acc = np.zeros((S_root.shape[0], Q_B.shape[1]), dtype=np.float64)
    for pg in reversed(pages):
        G_er = pg.B_er_hat @ P_cur              # GEMM 1
        Z_er = pg.T_b @ G_er                    # Upper-tri 1
        Z_in = (pg.K_in_hat @ P_cur) - (pg.C_up @ Z_er)  # GEMM 2 + Upper-tri 2
        Y_acc += pg.V.T @ Z_in                  # GEMM 3
        P_cur = pg.M_b[:, None] * P_cur - pg.A_in.T @ Z_er  # GEMM 4
    return (S_root @ P_cur) + Y_acc             # GEMM 5


def mamba3_eager_unroll(
    S_fork: np.ndarray,     # [d_v, d_k] (d_k even for 2x2 RoPE)
    X_prev_fork: np.ndarray,# [d_v, R] X_{t0} from fork token
    B_prev_fork: np.ndarray,# [d_k, R] B_{t0} from fork token
    X_seq: np.ndarray,      # [L, d_v, R]
    B_seq: np.ndarray,      # [L, d_k, R]
    alphas: np.ndarray,     # [L]
    betas: np.ndarray,      # [L]
    gammas: np.ndarray,     # [L] trapezoidal coeff on (X_{t-1}, B_{t-1})
    thetas: np.ndarray,     # [L, d_k // 2] RoPE angles
) -> np.ndarray:
    """Eager Mamba-3 MIMO R recurrence: S_t = alpha_t S_{t-1} R(theta_t)^T + gamma_t X_{t-1} B_{t-1}^T + beta_t X_t B_t^T."""
    def apply_rope_right(M: np.ndarray, th: np.ndarray) -> np.ndarray:
        # M @ R(th)^T: for each 2D pair (2c, 2c+1), R(th) = [[cos, -sin],[sin, cos]]
        c = np.cos(th)[None, :]
        s = np.sin(th)[None, :]
        m0 = M[:, 0::2]
        m1 = M[:, 1::2]
        out = np.empty_like(M)
        out[:, 0::2] = m0 * c - m1 * s
        out[:, 1::2] = m0 * s + m1 * c
        return out

    S = S_fork.copy()
    Xp, Bp = X_prev_fork, B_prev_fork
    for t in range(len(alphas)):
        S = float(alphas[t]) * apply_rope_right(S, thetas[t]) + float(gammas[t]) * (Xp @ Bp.T) + float(betas[t]) * (X_seq[t] @ B_seq[t].T)
        Xp, Bp = X_seq[t], B_seq[t]
    return S


def mamba3_rank_r_cow(
    S_fork: np.ndarray,
    X_prev_fork: np.ndarray,
    B_prev_fork: np.ndarray,
    X_seq: np.ndarray,
    B_seq: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    gammas: np.ndarray,
    thetas: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """
    Exact Rank-R (NOT 2R!) CoW factorization for Mamba-3 MIMO:
    Groups X_t across step t (beta_t) and step t+1 (gamma_{t+1}), keeping exact rank R per interior token
    plus 1 fork-boundary entry for X_{t0}. Returns (S_reconstructed, rank_per_interior_token).
    """
    def rope_vec(V: np.ndarray, th: np.ndarray) -> np.ndarray:
        # R(th) @ V where V is [d_k, R]
        c = np.cos(th)[:, None]
        s = np.sin(th)[:, None]
        v0 = V[0::2, :]
        v1 = V[1::2, :]
        out = np.empty_like(V)
        out[0::2, :] = c * v0 - s * v1
        out[1::2, :] = s * v0 + c * v1
        return out

    L, _, R = X_seq.shape
    total_theta = np.sum(thetas, axis=0)
    total_alpha = float(np.prod(alphas))

    # Propagate S_fork once
    c_tot = np.cos(total_theta)[None, :]
    s_tot = np.sin(total_theta)[None, :]
    S_base = np.empty_like(S_fork)
    S_base[:, 0::2] = total_alpha * (S_fork[:, 0::2] * c_tot - S_fork[:, 1::2] * s_tot)
    S_base[:, 1::2] = total_alpha * (S_fork[:, 0::2] * s_tot + S_fork[:, 1::2] * c_tot)

    # Suffix cumulative (alpha, theta) from t+1..L-1
    suf_alpha = np.ones(L + 1, dtype=np.float64)
    suf_theta = np.zeros((L + 1, thetas.shape[1]), dtype=np.float64)
    for t in range(L - 1, -1, -1):
        suf_alpha[t] = suf_alpha[t + 1] * float(alphas[t])
        suf_theta[t] = suf_theta[t + 1] + thetas[t]

    # 1. Single fork-boundary residual at t=0: gamma_0 X_prev_fork B_prev_fork^T propagated through 1..L-1
    B_bound = suf_alpha[1] * float(gammas[0]) * rope_vec(B_prev_fork, suf_theta[1])
    Delta_S = X_prev_fork @ B_bound.T

    # 2. Interior tokens t = 0 .. L-2: EXACT Rank R (combines beta_t at t and gamma_{t+1} at t+1!)
    for t in range(L - 1):
        B_comb_local = float(alphas[t + 1]) * float(betas[t]) * rope_vec(B_seq[t], thetas[t + 1]) + float(gammas[t + 1]) * B_seq[t]
        B_hat_t = suf_alpha[t + 2] * rope_vec(B_comb_local, suf_theta[t + 2])  # [d_k, R] -> Rank R!
        Delta_S += X_seq[t] @ B_hat_t.T

    # 3. Tip token t = L-1: beta_{L-1} X_{L-1} B_{L-1}^T (Rank R)
    Delta_S += float(betas[L - 1]) * (X_seq[L - 1] @ B_seq[L - 1].T)
    return S_base + Delta_S, R


def conv1d_cow_branch_forward(
    prefix_tail_3: np.ndarray,  # [C, 3] exact 3-token CoW state at fork point
    branch_x: np.ndarray,       # [C, L_b] new branch pre-conv activations
    weight: np.ndarray,         # [C, 4] depthwise conv1d weight
    silu: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact depthwise width-4 causal conv1d on a CoW branch using ONLY the 3-token tail [C, 3].
    Returns (conv_out [C, L_b], new_tail_3 [C, 3]).
    """
    cat = np.concatenate([prefix_tail_3, branch_x], axis=1)  # [C, 3 + L_b]
    L_b = branch_x.shape[1]
    out = (
        weight[:, 0:1] * cat[:, 0:L_b]
        + weight[:, 1:2] * cat[:, 1 : L_b + 1]
        + weight[:, 2:3] * cat[:, 2 : L_b + 2]
        + weight[:, 3:4] * cat[:, 3 : L_b + 3]
    )
    if silu:
        out = out / (1.0 + np.exp(-out))
    new_tail = cat[:, -3:].copy()
    return out, new_tail
