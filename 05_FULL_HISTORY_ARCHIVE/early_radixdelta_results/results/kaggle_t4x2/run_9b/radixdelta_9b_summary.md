# RadixDelta Real-Weight Gate-1 Verification Summary (Qwen3.5-9B Full Exp1-5, 2x Tesla T4)
- Total Runtime: `1706.0s` (28.43 min)
- Startup GPU Self-Check: `PASSED=True`

## Qwen/Qwen3.5-9B (`48.0 MiB` FP32 GDN State/Branch)
- **Tree 16-Branch Top-1 Match:** `RD-Adjoint FP16 = 100.0%` (`KL=2.44e-05`), `RD-Adjoint FP8 = 100.0%` (`3.83x` smaller)
- **GSM8K 6-Shot Shared-Prefix Acc:** `Eager = 95.0%`, `RD-Adjoint FP16 = 95.0%`, `RD-Adjoint FP8 = 95.0%`, `SuffixReplay W=32 = 75.0%`
- **CacheBlend Layer-0 Splicing Err:** `RD-Adjoint = 0.0001638` vs `RD-Direct = 0.70782` (`4321.8x` better)
- **CacheBlend Permuted Multi-Doc RAG Acc:** `Oracle = 87.5%`, `RD-Adjoint + 1Page = 12.5%` (`KL=1.7909`), `RD-Direct Transplant = 12.5%` (`KL=1.9020`)
- **Exp 5 MicroStrip-ViT + ChartQA:** `2592.0MB -> 72.0MB` (`36.0x`, `rel_err=0.0127078`) | ChartQA: `Eager=81.25%`, `AdjFP16=81.25%`, `AdjFP8=81.25%`, `SufW32=87.5%`
