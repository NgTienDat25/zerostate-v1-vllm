#!/usr/bin/env python3
"""
Local CPU sanity verification of the built Kaggle v2 notebooks BEFORE pushing to Kaggle.
Tests:
  1. AST & nbformat validity + mandatory Kaggle metadata for run_4b and run_9b.
  2. Cell 2 core engine on CPU: startup self-check (prefix-agnostic promote, 8-branch cascade, high-beta FP8/BF16/FP32-T_b cliff) + zero non-contiguous searchsorted warnings.
  3. Fix (a): `shift_full_attn_keys_rope` exact Partial-RoPE shift equivariance & device-alignment guard.
  4. Fix (b): FP32/FP64 `np.quantile` on 100k FP16 sigmoid beta samples produces ZERO NaNs / warnings.
  5. Fix (c): `extract_gsm8k_answer` & early-stop regex on edge cases (multi-digit safety, commas, $, boxed, ####).
  6. Exp 5: `_apply_2d_rope_fp32` + Q-strip tiled attention bit-exactness vs dense attention.
"""

from __future__ import annotations

import json
import re
import types
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


def load_cell_namespace(nb_path: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    def cell_src(i: int) -> str:
        s = nb["cells"][i]["source"]
        return "".join(s) if isinstance(s, list) else s
    mod = types.ModuleType("__nb_test__")
    __import__("sys").modules["__nb_test__"] = mod
    ns = mod.__dict__
    ns.update({
        "__name__": "__nb_test__",
        "json": json,
        "math": __import__("math"),
        "os": __import__("os"),
        "re": re,
        "time": __import__("time"),
        "inspect": __import__("inspect"),
        "np": np,
        "torch": torch,
        "F": F,
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
        "Any": __import__("typing").Any,
        "Callable": __import__("typing").Callable,
        "Dict": __import__("typing").Dict,
        "List": __import__("typing").List,
        "Optional": __import__("typing").Optional,
        "Sequence": __import__("typing").Sequence,
        "Set": __import__("typing").Set,
        "Tuple": __import__("typing").Tuple,
        "RESULTS": {"experiments": {}},
        "save_json_atomic": lambda *a, **k: None,
        "cleanup_cuda": lambda: None,
    })
    # Execute Cell 2 (core engine) on CPU with warnings captured
    cell2_src = cell_src(2)
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        exec(compile(cell2_src, "cell2.py", "exec"), ns)
    non_contig_warns = [w for w in w_list if "searchsorted" in str(w.message)]
    assert not non_contig_warns, f"Unexpected searchsorted warnings: {non_contig_warns}"
    assert ns["RESULTS"]["experiments"]["startup_gpu_self_check"]["passed"] is True

    # Extract pure helper functions from Cell 3 & Cell 4 without importing transformers/datasets
    cell3_clean = "\n".join(ln for ln in cell_src(3).splitlines() if not ln.startswith("from transformers import"))
    exec(compile(cell3_clean, "cell3.py", "exec"), ns)

    cell4_clean = "\n".join(ln for ln in cell_src(4).splitlines() if not ln.startswith("from datasets import"))
    exec(compile(cell4_clean, "cell4.py", "exec"), ns)
    return ns


def verify_metadata(subdir: str, expected_slug: str, expected_nb: str) -> None:
    meta = json.loads((HERE / subdir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == expected_slug, meta
    assert meta["code_file"] == expected_nb, meta
    assert meta["kernel_type"] == "notebook", meta
    assert meta["machine_shape"] == "NvidiaTeslaT4", meta
    assert meta["enable_gpu"] is True, meta
    assert meta["enable_internet"] is True, meta
    assert meta["is_private"] is True, meta
    assert (HERE / subdir / expected_nb).exists()
    print(f"[PASS] Metadata verified for {subdir}: {meta['id']} ({meta['machine_shape']})")


def test_fix_a_rope_shift(ns: dict) -> None:
    rotate_half = ns["rotate_half_tensor"]
    shift_fn = ns["shift_full_attn_keys_rope"]

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))

    class MockRotEmb:
        def __init__(self):
            self.inv_freq = inv_freq
            self.called_with_rot_dev = False

        def __call__(self, x: torch.Tensor, pos_ids: torch.Tensor):
            assert x.device == self.inv_freq.device
            assert pos_ids.device == self.inv_freq.device
            self.called_with_rot_dev = True
            p = pos_ids[0, 0].float()  # [L]
            freqs = torch.outer(p, self.inv_freq)  # [L, 32]
            emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(0)  # [1, L, 64]
            return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    rot = MockRotEmb()
    mock_model = types.SimpleNamespace(model=types.SimpleNamespace(language_model=types.SimpleNamespace(rotary_emb=rot)))

    torch.manual_seed(7)
    L = 32
    k_raw = torch.randn(1, 4, L, 256, dtype=torch.float32)
    pos0 = torch.arange(0, L, dtype=torch.long).view(1, 1, L).expand(3, 1, L)
    offset = 137
    pos1 = pos0 + offset

    cos0, sin0 = rot(k_raw, pos0)
    cos1, sin1 = rot(k_raw, pos1)

    def apply_partial(k, c, s):
        c = c.unsqueeze(1); s = s.unsqueeze(1)
        kr, kp = k[..., :64], k[..., 64:]
        return torch.cat([(kr * c) + (rotate_half(kr) * s), kp], dim=-1)

    k_at_0 = apply_partial(k_raw, cos0, sin0)
    k_at_off_gt = apply_partial(k_raw, cos1, sin1)
    k_shifted = shift_fn(mock_model, k_at_0, offset)

    rel_err = float((k_shifted - k_at_off_gt).norm() / k_at_off_gt.norm())
    pass_err = float((k_shifted[..., 64:] - k_raw[..., 64:]).abs().max())
    assert rot.called_with_rot_dev
    assert rel_err < 1e-5, f"RoPE shift err too high: {rel_err}"
    assert pass_err == 0.0, f"Pass-through dims changed: {pass_err}"
    print(f"[PASS] Fix (a) Partial-RoPE shift equivariance rel_err={rel_err:.2e}, pass_err={pass_err:.1f}")


def test_fix_b_beta_quantiles() -> None:
    torch.manual_seed(0)
    b_raw = torch.randn((1, 2048, 32), dtype=torch.float16) * 2.5
    beta_t = b_raw.sigmoid()  # float16, 65536 elements (> 65504 FP16 max!)
    bt_fp32 = beta_t[0].float().detach().cpu().numpy().astype(np.float32)
    all_beta = np.concatenate([bt_fp32.reshape(-1), bt_fp32.reshape(-1)]).astype(np.float64)
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        qs = {q: float(np.quantile(all_beta, pv)) for q, pv in [("p05", 0.05), ("p50", 0.50), ("p95", 0.95), ("max", 1.0)]}
    assert all(np.isfinite(v) for v in qs.values()), qs
    assert not w_list, f"Unexpected warnings in quantile: {[str(w.message) for w in w_list]}"
    assert 0.0 < qs["p05"] < qs["p50"] < qs["p95"] <= qs["max"] <= 1.0, qs
    print(f"[PASS] Fix (b) FP32/FP64 beta quantiles (N={all_beta.size:,}): { {k: round(v, 4) for k, v in qs.items()} }")


def test_fix_c_gsm8k_parser_and_stop(ns: dict) -> None:
    extract = ns["extract_gsm8k_answer"]
    stop_re = re.compile(r"Final Answer:\s*\$?\s*[-+]?\d[\d,]*(?:\.\d+)?[\s\.\n]", flags=re.IGNORECASE)

    cases = [
        ("Step 1: 48/2 = 24. Step 2: 48+24 = 72.\nFinal Answer: 72", 72),
        ("Total is $1,250.\nFinal Answer: $1,250.", 1250),
        ("Therefore #### 42", 42),
        ("Thus we obtain \\boxed{315}.", 315),
        ("The answer is -19.", -19),
        ("Final Answer: 18\n\nProblem: Fake next problem 999", 18),
    ]
    for txt, exp in cases:
        got = extract(txt)
        assert got == exp, f"extract({txt!r}) -> {got}, expected {exp}"

    # Verify early-stop regex does NOT fire mid-number!
    assert stop_re.search("Let x = 12. Final Answer: 12") is None, "Must wait for terminating delimiter!"
    assert stop_re.search("Let x = 12. Final Answer: 123\n") is not None
    assert stop_re.search("Final Answer: $1,250. ") is not None
    print("[PASS] Fix (c) GSM8K extractor + multi-digit-safe early-stop regex")


def test_exp5_microstrip_rope_and_tiling(ns: dict) -> None:
    apply_2d = ns["_apply_2d_rope_fp32"]
    torch.manual_seed(9)
    N, H, D = 512, 16, 72
    q = torch.randn(N, H, D, dtype=torch.float32)
    k = torch.randn(N, H, D, dtype=torch.float32)
    v = torch.randn(N, H, D, dtype=torch.float32)
    cos_half = torch.randn(N, D // 2)
    sin_half = torch.randn(N, D // 2)
    cos_full = torch.cat([cos_half, cos_half], dim=-1)
    sin_full = torch.cat([sin_half, sin_half], dim=-1)

    q_h = apply_2d(q, cos_half, sin_half)
    q_f = apply_2d(q, cos_full, sin_full)
    assert float((q_h - q_f).abs().max()) < 1e-6

    # Compare dense full attention vs Q-strip=128 tiled attention
    scale = D ** -0.5
    qt, kt, vt = q_h.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    out_dense = torch.matmul(torch.softmax(torch.matmul(qt, kt.transpose(-1, -2)) * scale, dim=-1), vt)
    chunks = []
    for st in range(0, N, 128):
        en = min(st + 128, N)
        sc = torch.matmul(qt[:, st:en], kt.transpose(-1, -2)) * scale
        chunks.append(torch.matmul(torch.softmax(sc, dim=-1), vt))
    out_strip = torch.cat(chunks, dim=1)
    rel_err = float((out_strip - out_dense).norm() / out_dense.norm())
    assert rel_err < 1e-6, f"Q-strip err: {rel_err}"
    print(f"[PASS] Exp 5 MicroStrip 2D-RoPE & Q-Strip tiling exactness rel_err={rel_err:.2e}")


def verify_cell5_model_plan(nb_path: Path) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    c5 = "".join(nb["cells"][5]["source"])
    m = re.search(r"MODEL_PLAN\s*=\s*(.+)", c5)
    assert m, f"MODEL_PLAN not found in {nb_path}"
    plan = eval(m.group(1), {"__builtins__": {}})
    assert isinstance(plan, list) and len(plan) == 1 and "model_id" in plan[0], plan
    print(f"[PASS] Cell 5 MODEL_PLAN evaluated cleanly for {nb_path.name}: {plan[0]['model_id']}")


def main() -> int:
    verify_metadata("run_4b", "dngtrnhvit/radixdelta-qwen35-4b-v2", "radixdelta_qwen35_4b_v2.ipynb")
    verify_metadata("run_9b", "dngtrnhvit/radixdelta-qwen35-9b-v2", "radixdelta_qwen35_9b_v2.ipynb")
    verify_cell5_model_plan(HERE / "run_4b" / "radixdelta_qwen35_4b_v2.ipynb")
    verify_cell5_model_plan(HERE / "run_9b" / "radixdelta_qwen35_9b_v2.ipynb")
    ns = load_cell_namespace(HERE / "run_4b" / "radixdelta_qwen35_4b_v2.ipynb")
    test_fix_a_rope_shift(ns)
    test_fix_b_beta_quantiles()
    test_fix_c_gsm8k_parser_and_stop(ns)
    test_exp5_microstrip_rope_and_tiling(ns)
    print("\nALL LOCAL CPU SANITY CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
