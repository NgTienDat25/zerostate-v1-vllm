#!/usr/bin/env python3
"""
RadixDelta-Monoid: Exact Affine Contraction Semigroup Closure & Spectral Pruning Engine.

Implements the cosmic third pillar of Tri-Modal RadixDelta:
  1. Exact Monoidal Closure (Phi_c, Psi_c) for Gated DeltaNet / KDA / RWKV-7 (O(1) memory & O(1) splice independent of chunk length L!).
  2. Exact Associative Composition: (Phi_1, Psi_1) * (Phi_2, Psi_2) = (Phi_1 @ Phi_2, Psi_1 @ Phi_2 + Psi_2).
  3. Head-Selective Spectral Monoid Pruning (HSM): prunes Phi_c -> 0 when ||Phi_c||_2 <= eps_prune (0 FLOPs, 50% VRAM).
  4. Shared-Q_K Anisotropic GQA Monoid Factoring: Phi_c^(h_v) = M_c^(h_v) * (I - Q_K^(h_k) @ W_c^(h_v) @ Q_K^(h_k)^T).
  5. Zero-Extra-Bit Operator-Ball FP8 Rescaling Law (Theorem 2B): defeats the Theta(sqrt(d)/17) matrix Weyl explosion.
  6. Shared-Prefix Virtual Sink Stripping (P_sys Differential Monoid): S_after_B = S_B_ref + (S_A - S_sys) @ Phi_B.
  7. Mamba-3 Augmented 5-Tuple Complex-Diagonal Monoid Closure (Theorem 3B): O(d_k) operator, 0 O(d^3) GEMMs!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple
import numpy as np

from radixdelta.core.duality import (
    AdjointSealedPage,
    seal_adjoint_page,
)
from radixdelta.core.quant_fp8 import quantize_fp8_e4m3_vec


@dataclass
class MonoidChunk:
    """Exact affine monoid operator S_out = S_in @ Phi + Psi (row-vector / S in R^{d_v x d_k})."""
    Phi: Optional[np.ndarray]   # [d_k, d_k] or None if spectrally pruned (||Phi||_2 <= eps)
    Psi: np.ndarray             # [d_v, d_k]
    M_scalar: float             # scalar decay product prod alpha_t (upper bound on ||Phi||_2 for GDN)
    spec_norm: float            # ||Phi||_2
    pruned: bool
    seq_len: int


def collapse_gdn_to_monoid(
    K: np.ndarray,              # [L, d_k], ||k_t||_2 <= 1
    V: np.ndarray,              # [L, d_v]
    alpha: np.ndarray,          # [L] in (0, 1]
    beta: np.ndarray,           # [L] in [0, 2]
    page_size: int = 16,
    prune_eps: float = 0.0,
) -> MonoidChunk:
    """
    Collapse an arbitrary-length L GDN segment into an exact O(1) affine monoid (Phi, Psi)
    using Sealed-Page Block-Adjoint Level-3 GEMMs (never token-by-token on sealed pages!).
    """
    L, d_k = K.shape
    d_v = V.shape[1]
    Np = L // page_size
    L_sealed = Np * page_size

    Phi = np.eye(d_k, dtype=np.float64)
    Psi = np.zeros((d_v, d_k), dtype=np.float64)

    for p in range(Np):
        st, en = p * page_size, (p + 1) * page_size
        pg = seal_adjoint_page(K[st:en], V[st:en], alpha[st:en], beta[st:en])
        TB = pg.T_b @ pg.B_hat                                # [P, d_k]
        Phi = pg.M_b * Phi - (Phi @ pg.A_in.T) @ TB
        Psi = pg.M_b * Psi + (pg.V_tilde.T - Psi @ pg.A_in.T) @ TB

    # Exact tail m = L - L_sealed < page_size
    for i in range(L_sealed, L):
        k_i = K[i]
        v_i = V[i]
        al_i = float(alpha[i])
        bt_i = float(beta[i])
        Phi = al_i * (Phi - bt_i * np.outer(Phi @ k_i, k_i))
        Psi = al_i * (Psi - bt_i * np.outer(Psi @ k_i, k_i)) + bt_i * np.outer(v_i, k_i)

    M_tot = float(np.prod(alpha))
    sn = float(np.linalg.norm(Phi, ord=2))
    if prune_eps > 0.0 and sn <= prune_eps:
        return MonoidChunk(Phi=None, Psi=Psi, M_scalar=M_tot, spec_norm=sn, pruned=True, seq_len=L)
    return MonoidChunk(Phi=Phi, Psi=Psi, M_scalar=M_tot, spec_norm=sn, pruned=False, seq_len=L)


def apply_monoid(S_in: np.ndarray, mc: MonoidChunk) -> np.ndarray:
    """Apply MonoidChunk in O(1) independent of L (0 FLOPs if spectrally pruned!)."""
    if mc.pruned or mc.Phi is None:
        return mc.Psi.copy()
    return S_in @ mc.Phi + mc.Psi


def compose_monoids(m1: MonoidChunk, m2: MonoidChunk, prune_eps: float = 0.0) -> MonoidChunk:
    """Exact associative monoid composition: (Phi_1, Psi_1) * (Phi_2, Psi_2) = (Phi_1 Phi_2, Psi_1 Phi_2 + Psi_2)."""
    if m2.pruned or m2.Phi is None:
        return MonoidChunk(
            Phi=None,
            Psi=m2.Psi.copy(),
            M_scalar=m1.M_scalar * m2.M_scalar,
            spec_norm=0.0,
            pruned=True,
            seq_len=m1.seq_len + m2.seq_len,
        )
    Psi_out = m1.Psi @ m2.Phi + m2.Psi
    if m1.pruned or m1.Phi is None:
        return MonoidChunk(
            Phi=None,
            Psi=Psi_out,
            M_scalar=m1.M_scalar * m2.M_scalar,
            spec_norm=0.0,
            pruned=True,
            seq_len=m1.seq_len + m2.seq_len,
        )
    Phi_out = m1.Phi @ m2.Phi
    sn = float(np.linalg.norm(Phi_out, ord=2))
    pruned = prune_eps > 0.0 and sn <= prune_eps
    return MonoidChunk(
        Phi=None if pruned else Phi_out,
        Psi=Psi_out,
        M_scalar=m1.M_scalar * m2.M_scalar,
        spec_norm=sn,
        pruned=pruned,
        seq_len=m1.seq_len + m2.seq_len,
    )


def differential_psys_splice(S_A: np.ndarray, S_sys: np.ndarray, S_B_ref: np.ndarray, Phi_B: Optional[np.ndarray]) -> np.ndarray:
    """
    Shared-Prefix Virtual Sink Stripping Differential Monoid Splice:
      If Chunk B was pre-compiled prefixed by P_sys (so S_B_ref = S_sys @ Phi_B + Psi_B),
      then splicing B after A (which ALSO starts with P_sys) yields EXACTLY:
        S_after_B = S_A @ Phi_B + Psi_B = S_B_ref + (S_A - S_sys) @ Phi_B!
    """
    if Phi_B is None:
        return S_B_ref.copy()
    return S_B_ref + (S_A - S_sys) @ Phi_B


def spectral_norm_power_iter(M: np.ndarray, n_iters: int = 8) -> float:
    """Fast power iteration estimator for ||M||_2 (used offline at chunk seal time)."""
    d = M.shape[1]
    v = np.ones(d, dtype=np.float64)
    v /= np.linalg.norm(v)
    for _ in range(n_iters):
        u = M @ v
        un = np.linalg.norm(u)
        if un < 1e-15:
            return 0.0
        u /= un
        v = M.T @ u
        vn = np.linalg.norm(v)
        if vn < 1e-15:
            return 0.0
        v /= vn
    return float(np.linalg.norm(M @ v))


def quantize_monoid_phi_fp8(
    Phi: np.ndarray,
    operator_ball_clamp: bool = True,
    target_radius: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Per-row OCP FP8 E4M3 quantization of transition matrix Phi in R^{d x d}.
    When operator_ball_clamp=True (Theorem 2B):
      Applies Zero-Extra-Bit Operator-Ball Rescaling rho = min(1, r / ||Phi_tilde||_2),
      defeating the Theta(sqrt(d)/17) matrix Weyl explosion while keeping distortion <= 2*delta!
    Returns (Phi_hat, rho_scale).
    """
    Phi_tilde = np.empty_like(Phi, dtype=np.float64)
    for i in range(Phi.shape[0]):
        Phi_tilde[i], _ = quantize_fp8_e4m3_vec(Phi[i], unit_ball_clamp=False)
    if not operator_ball_clamp:
        return Phi_tilde, 1.0
    r = float(np.linalg.norm(Phi, ord=2)) if target_radius is None else float(target_radius)
    r = min(r, 1.0)
    sn_tilde = float(np.linalg.norm(Phi_tilde, ord=2))
    if sn_tilde > r and sn_tilde > 1e-15:
        rho = r / sn_tilde
        return Phi_tilde * rho, rho
    return Phi_tilde, 1.0


def build_shared_qk_anisotropic_monoid(
    K_shared: np.ndarray,           # [L, d_k]
    V_group: Sequence[np.ndarray],  # G arrays of [L, d_v]
    alpha_group: Sequence[np.ndarray],
    beta_group: Sequence[np.ndarray],
    rank_tol: float = 1e-12,
) -> Tuple[np.ndarray, list[Tuple[float, np.ndarray, np.ndarray]]]:
    """
    Theorem 1A + 1C: Shared-Q_K Anisotropic GQA Monoid Factoring.
    Computes ONE orthonormal basis Q_K in R^{d_k x r} shared across all G V-heads,
    and per-V-head compact (M_c, W_c in R^{r x r}, Psi_c in R^{d_v x d_k}) such that
      Phi_c^(g) = M_c^(g) * (I - Q_K @ W_c^(g) @ Q_K^T)
    EXACTLY when span(K_shared) has dim r!
    """
    U, s, Vt = np.linalg.svd(K_shared, full_matrices=False)
    r = int(np.sum(s > rank_tol * max(s[0], 1e-15)))
    Q_K = Vt[:r].T.copy()  # [d_k, r]
    K_tilde = K_shared @ Q_K  # [L, r]

    per_head = []
    for V_g, al_g, bt_g in zip(V_group, alpha_group, beta_group):
        H_r = np.eye(r, dtype=np.float64)
        for t in range(K_tilde.shape[0]):
            kt = K_tilde[t]
            H_r = H_r - float(bt_g[t]) * np.outer(H_r @ kt, kt)
        W_c = np.eye(r, dtype=np.float64) - H_r
        mc = collapse_gdn_to_monoid(K_shared, V_g, al_g, bt_g)
        per_head.append((mc.M_scalar, W_c, mc.Psi))
    return Q_K, per_head


def apply_shared_qk_monoid(S_in: np.ndarray, M_c: float, Q_K: np.ndarray, W_c: np.ndarray, Psi_c: np.ndarray) -> np.ndarray:
    """Applies S_out = M_c * (S_in - ((S_in @ Q_K) @ W_c) @ Q_K^T) + Psi_c in O(d^2 r + d r^2) FLOPs."""
    return M_c * (S_in - ((S_in @ Q_K) @ W_c) @ Q_K.T) + Psi_c


# ============================================================================
# MAMBA-3 AUGMENTED 5-TUPLE COMPLEX-DIAGONAL MONOID CLOSURE (THEOREM 3B)
# ============================================================================

def apply_rope_2x2_right(S: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Applies block-diagonal 2x2 rotation R(theta)^T on the right to S [..., d_k] (d_k even)."""
    c = np.cos(theta)
    s = np.sin(theta)
    s0 = S[..., 0::2]
    s1 = S[..., 1::2]
    out = np.empty_like(S)
    # R(theta) = [[c, -s], [s, c]] -> R(theta)^T = [[c, s], [-s, c]]
    # [s0, s1] @ R^T = [s0*c - s1*s, s0*s + s1*c]
    out[..., 0::2] = s0 * c - s1 * s
    out[..., 1::2] = s0 * s + s1 * c
    return out


@dataclass
class Mamba3Monoid5Tuple:
    """
    Exact prefix-agnostic closure for Mamba-3 MIMO Rank-R + RoPE + Trapezoidal discretization:
      S_t = alpha_t * S_{t-1} @ R(theta_t)^T + gamma_t * X_{t-1} @ B_{t-1}^T @ R(theta_t)^T + beta_t * X_t @ B_t^T
    Notice Phi_c = M_c * R(Theta_c)^T is COMPLEX-DIAGONAL (1 + d_k/2 scalars = O(d_k) instead of O(d_k^2)!!).
    And Omega_c = (gamma_1 * M_{2:L}) * R(Theta_{1:L})^T handles the exact trapezoidal lag (X_0, B_0)!
    """
    M_c: float                  # prod_{t=1}^L alpha_t
    Theta_c: np.ndarray         # [d_k // 2], sum_{t=1}^L theta_t
    omega_scale: float          # gamma_1 * prod_{t=2}^L alpha_t
    omega_theta: np.ndarray     # [d_k // 2], sum_{t=1}^L theta_t (note R(theta_1)^T * R(Theta_{2:L})^T = R(Theta_{1:L})^T!)
    Psi_int: np.ndarray         # [d_v, d_k], zero-boundary interior accumulation
    X_last: np.ndarray          # [d_v, R]
    B_last: np.ndarray          # [d_k, R]
    seq_len: int


def collapse_mamba3_to_monoid(
    X: np.ndarray,              # [L, d_v, R]
    B: np.ndarray,              # [L, d_k, R]
    alpha: np.ndarray,          # [L]
    beta: np.ndarray,           # [L]
    gamma: np.ndarray,          # [L]
    theta: np.ndarray,          # [L, d_k // 2]
) -> Mamba3Monoid5Tuple:
    L, d_v, R = X.shape
    d_k = B.shape[1]
    Psi_int = np.zeros((d_v, d_k), dtype=np.float64)
    for t in range(L):
        Psi_int = float(alpha[t]) * apply_rope_2x2_right(Psi_int, theta[t])
        if t >= 1:
            lag_term = float(gamma[t]) * (X[t - 1] @ B[t - 1].T)
            Psi_int = Psi_int + apply_rope_2x2_right(lag_term, theta[t])
        Psi_int = Psi_int + float(beta[t]) * (X[t] @ B[t].T)

    M_c = float(np.prod(alpha))
    Theta_c = np.sum(theta, axis=0)
    omega_scale = float(gamma[0]) * (float(np.prod(alpha[1:])) if L > 1 else 1.0)
    return Mamba3Monoid5Tuple(
        M_c=M_c,
        Theta_c=Theta_c,
        omega_scale=omega_scale,
        omega_theta=Theta_c.copy(),
        Psi_int=Psi_int,
        X_last=X[-1].copy(),
        B_last=B[-1].copy(),
        seq_len=L,
    )


def apply_mamba3_monoid(
    S_0: np.ndarray,
    X_0: np.ndarray,
    B_0: np.ndarray,
    mc: Mamba3Monoid5Tuple,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(d_v * d_k * R) splice with ZERO O(d^3) GEMMs!"""
    term_S = mc.M_c * apply_rope_2x2_right(S_0, mc.Theta_c)
    term_lag = mc.omega_scale * apply_rope_2x2_right(X_0 @ B_0.T, mc.omega_theta)
    return term_S + term_lag + mc.Psi_int, mc.X_last.copy(), mc.B_last.copy()


def compose_mamba3_monoids(m1: Mamba3Monoid5Tuple, m2: Mamba3Monoid5Tuple) -> Mamba3Monoid5Tuple:
    """Exact associative composition of two Mamba-3 5-tuple monoids in O(d_v * d_k * R) FLOPs!"""
    M_12 = m1.M_c * m2.M_c
    Theta_12 = m1.Theta_c + m2.Theta_c
    om_scale_12 = m1.omega_scale * m2.M_c
    om_theta_12 = m1.omega_theta + m2.Theta_c
    psi_1_adv = m2.M_c * apply_rope_2x2_right(m1.Psi_int, m2.Theta_c)
    seam_term = m2.omega_scale * apply_rope_2x2_right(m1.X_last @ m1.B_last.T, m2.omega_theta)
    Psi_12 = psi_1_adv + seam_term + m2.Psi_int
    return Mamba3Monoid5Tuple(
        M_c=M_12,
        Theta_c=Theta_12,
        omega_scale=om_scale_12,
        omega_theta=om_theta_12,
        Psi_int=Psi_12,
        X_last=m2.X_last.copy(),
        B_last=m2.B_last.copy(),
        seq_len=m1.seq_len + m2.seq_len,
    )
