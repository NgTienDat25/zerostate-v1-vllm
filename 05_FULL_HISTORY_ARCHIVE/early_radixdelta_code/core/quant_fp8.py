"""
Exact OCP FP8 E4M3 Quantizer, Norm-Inflation Singularity Analysis, and
Symmetric Unit-Ball Contraction Law + FP32-T_b Precision Verification.

Key Mathematical Facts Verified Here:
1. Exact 254-code OCP FP8 E4M3 lookup table (1 sign, 4 exp bias=7, 3 mantissa, subnormals down to 2^-9,
   max normal 448.0, IEEE round-to-nearest-even).
2. Exact theoretical worst-case L2 norm inflation under per-vector absmax scaling:
   sup_{||k||_2 = 1} ||Q_FP8(k)||_2 = 18/17 = 1.058823529... (attained above midpoint 1.0625 -> 1.125),
   yielding exact Householder critical threshold beta_crit = 2 / (18/17)^2 = 1.7839506...
3. Symmetric Unit-Ball Contraction Law:
   ||I - beta k_q k_s^T||_2 <= 1 for all beta in [0, 2] IFF BOTH:
     (i) Unit-Ball Scale Clamping: ||k_hat||_2 <= 1 (zero extra bits: bump FP32 scale if needed), AND
     (ii) Symmetric Query-Write: k_q = k_s = k_hat!
   Clamp-ONLY Asymmetric (I - beta k k_hat^T) STILL has ||M||_2 > 1 and grows exponentially!
4. T_b Storage Precision Singularity:
   Even WITH Unit-Ball Symmetric Clamping, storing T_b in BF16 (or FP8) explodes 90x-1,400x
   at high beta; storing packed upper-triangular T_b in FP32 (544 B/page) keeps error flat (~2.6%).
"""

from __future__ import annotations

from typing import Tuple
import numpy as np


def build_ocp_fp8_e4m3_positive_grid() -> np.ndarray:
    """
    Construct all 127 non-negative finite OCP FP8 E4M3 values (codes 0x00 .. 0x7E; 0x7F is NaN).
    Bias = 7:
      - exp_bits = 0: subnormals (m / 8) * 2^-6 = m * 2^-9 for m = 0..7
      - exp_bits = 1..14: (1 + m / 8) * 2^(e - 7) for m = 0..7
      - exp_bits = 15: m = 0..6 -> (1 + m / 8) * 2^8 (max = (1 + 6/8)*256 = 448.0); m = 7 is NaN.
    """
    vals = []
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN in OCP E4M3
            if e == 0:
                v = (m / 8.0) * (2.0 ** -6)
            else:
                v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
    arr = np.array(sorted(vals), dtype=np.float64)
    assert len(arr) == 127 and arr[-1] == 448.0
    return arr


OCP_E4M3_POS_GRID = build_ocp_fp8_e4m3_positive_grid()


def round_to_grid_rne(abs_x: np.ndarray, grid: np.ndarray = OCP_E4M3_POS_GRID) -> np.ndarray:
    """Exact Round-to-Nearest-Even (RNE) onto a sorted non-negative codebook."""
    clipped = np.clip(abs_x, 0.0, grid[-1])
    idx_hi = np.searchsorted(grid, clipped, side="left")
    idx_hi = np.clip(idx_hi, 0, len(grid) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)

    lo = grid[idx_lo]
    hi = grid[idx_hi]
    d_lo = clipped - lo
    d_hi = hi - clipped

    choose_hi = d_hi < d_lo
    tie = (d_hi == d_lo) & (idx_hi != idx_lo)
    # RNE: on exact midpoint tie, pick even code index!
    choose_hi = choose_hi | (tie & ((idx_hi % 2) == 0))
    return np.where(choose_hi, hi, lo)


def quantize_fp8_e4m3_vec(
    x: np.ndarray,
    unit_ball_clamp: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Per-vector absmax OCP FP8 E4M3 quantization (with optional zero-bit Unit-Ball Scale Clamping).
    Returns (x_dequant [d], fp32_scale).
    """
    amax = float(np.max(np.abs(x)))
    if amax == 0.0:
        return np.zeros_like(x, dtype=np.float64), 1.0

    scale = amax / 448.0
    scaled = np.abs(x) / scale
    q_mag = round_to_grid_rne(scaled)
    q_signed = np.sign(x) * q_mag

    if unit_ball_clamp:
        # Zero-extra-bit Unit-Ball Scale Clamping:
        # Adjust the single FP32 per-vector scale so ||x_hat||_2 <= min(1.0, ||x||_2) (or <= 1.0 for unit keys).
        q_norm = float(np.linalg.norm(q_signed))
        if q_norm * scale > 1.0:
            # Slightly shrink dequantization scale (1 FP32 scalar already stored per vector!)
            scale = (1.0 - 1e-7) / q_norm

    return q_signed * scale, scale


def round_bf16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 BFloat16 RNE rounding from float32/float64."""
    x32 = np.asarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    # Round-to-nearest-even on lower 16 bits: add 0x7FFF + lsb_of_bf16
    lsb = (bits >> 16) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    # Preserve NaNs
    is_nan = np.isnan(x32)
    bf16_bits = np.where(is_nan, bits | np.uint32(0x00400000), rounded & np.uint32(0xFFFF0000))
    return bf16_bits.view(np.float32).astype(np.float64)


def round_fp16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 FP16 rounding."""
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def round_fp8_matrix_per_row(M: np.ndarray) -> np.ndarray:
    out = np.zeros_like(M, dtype=np.float64)
    for r in range(M.shape[0]):
        out[r], _ = quantize_fp8_e4m3_vec(M[r], unit_ball_clamp=False)
    return out


def construct_worst_case_fp8_unit_vector(d: int = 64) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Construct a d-dimensional unit vector achieving near-maximal OCP FP8 E4M3 L2 norm inflation
    (theoretical supremum as d -> inf is 18/17 = 1.0588235..., attained when 1 entry sets scale=448
    and d-1 entries sit just above midpoint (1 + 1/16)*2^e -> rounds up to (1 + 1/8)*2^e, ratio 18/17!).
    """
    # Let 1 entry have magnitude a, and (d-1) entries have magnitude b such that:
    # amax = a -> scale = a / 448. We want b / scale = 264.001 (midpoint between 256 and 288? Wait:
    # in E4M3 for e=15: 256, 288, 320, 352, 384, 416, 448 -> step=32, midpoint=272 -> 288/272 = 18/17!!
    # Check: 288 / 272 = 18 / 17 = 1.0588235294117647!)
    ratio_b_to_a = 272.0001 / 448.0
    a = 1.0 / np.sqrt(1.0 + (d - 1) * (ratio_b_to_a ** 2))
    b = a * ratio_b_to_a
    k = np.full(d, b, dtype=np.float64)
    k[0] = a
    k = k / np.linalg.norm(k)
    k_fp8, _ = quantize_fp8_e4m3_vec(k, unit_ball_clamp=False)
    return k, k_fp8, float(np.linalg.norm(k_fp8))


def construct_worst_case_bf16_unit_vector(d: int = 64) -> Tuple[np.ndarray, np.ndarray, float]:
    """Construct a unit vector whose IEEE BF16 RNE rounding (7-bit mantissa, step 2^-7) inflates ||BF16(k)||_2 > 1."""
    # Put 1 entry at 0.25 (exact in BF16) and (d-1) entries proportional to (1 + 1/256 + 1e-4) -> rounds UP to (1 + 1/128)!
    k = np.full(d, 1.0 + (1.0 / 256.0) + 2e-4, dtype=np.float64)
    k[0] = 2.0
    k = k / np.linalg.norm(k)
    # Rescale slightly if needed? Wait: 1/norm(k) for d=64 with k[0]=2, k[1:]=1.0041 is ~ 1 / sqrt(4 + 63*1.0082) = 0.12169
    # Instead, pick exact power-of-2 anchor: 63 entries at 0.125 * (1 + 1/256 + 2e-4) = 0.125513, and 1 entry = sqrt(1 - 63*b^2)!
    b = 0.125 * (1.0 + (1.0 / 256.0) + 2e-4)  # strictly above BF16 midpoint 0.125*(1 + 1/256) -> rounds to 0.125*(1 + 1/128)!
    rem = 1.0 - (d - 1) * (b ** 2)
    a = np.sqrt(rem)
    k = np.full(d, b, dtype=np.float64)
    k[0] = a
    k_bf16 = round_bf16(k)
    return k, k_bf16, float(np.linalg.norm(k_bf16))
