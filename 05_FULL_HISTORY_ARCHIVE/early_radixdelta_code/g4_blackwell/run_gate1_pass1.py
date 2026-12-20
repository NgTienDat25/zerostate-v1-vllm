import subprocess, sys, time, torch, triton

print("[1] Installing flash-linear-attention (pure Triton) for production-grade Blackwell GDN baseline...", flush=True)
t0 = time.perf_counter()
rc = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"])
print(f"[pip fla] rc={rc} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

try:
    import fla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    print(f"[FLA OK] fla={getattr(fla, '__version__', 'installed')}", flush=True)
    # Smoke test on Blackwell sm_120!
    dev = "cuda"
    B, T, H_k, H_v, D = 1, 256, 16, 32, 128
    q = torch.randn(B, T, H_v, D, device=dev, dtype=torch.bfloat16) * 0.1
    k = torch.randn(B, T, H_v, D, device=dev, dtype=torch.bfloat16) * 0.1
    v = torch.randn(B, T, H_v, D, device=dev, dtype=torch.bfloat16) * 0.1
    g = -torch.rand(B, T, H_v, device=dev, dtype=torch.float32) * 0.05
    beta = torch.sigmoid(torch.randn(B, T, H_v, device=dev, dtype=torch.float32))
    out, st = chunk_gated_delta_rule(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
    print(f"[FLA chunk_gated_delta_rule sm_120 OK] out={tuple(out.shape)} state={tuple(st.shape)} finite={bool(torch.isfinite(out).all())}", flush=True)
except Exception as e:
    print(f"[FLA WARN] {type(e).__name__}: {e}", flush=True)

print("\n[2] Running Gate-1 Triton Microbenchmark Pass 1 on Blackwell sm_120...", flush=True)
sys.path.insert(0, "/content/radixdelta")
from bench_gate1_h100 import run_h100_gate1_suite
import json
res = run_h100_gate1_suite(batch_sizes=(1, 4, 8, 16, 32, 64, 128, 256), regimes=((64, 16), (0, 16)))
with open("/content/radixdelta/gate1_g4_pass1.json", "w") as f:
    json.dump(res, f, indent=2)
print("[Gate-1 Pass 1 DONE] Saved -> /content/radixdelta/gate1_g4_pass1.json", flush=True)
