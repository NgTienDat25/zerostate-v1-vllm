# RadixDelta Real-Weight Gate-1 Verification Summary (Qwen3.5-4B Full Exp1-5, 2x Tesla T4)
- Total Runtime: `1902.0s` (31.7 min)
- Startup GPU Self-Check: `PASSED=True`

## Qwen/Qwen3.5-4B (`48.0 MiB` FP32 GDN State/Branch)
- **Tree 16-Branch Top-1 Match:** `RD-Adjoint FP16 = 100.0%` (`KL=2.45e-05`), `RD-Adjoint FP8 = 100.0%` (`3.83x` smaller)
- **GSM8K 6-Shot Shared-Prefix Acc:** `Eager = 87.5%`, `RD-Adjoint FP16 = 87.5%`, `RD-Adjoint FP8 = 87.5%`, `SuffixReplay W=32 = 83.33%`
- **CacheBlend Layer-0 Splicing Err:** `RD-Adjoint = 0.0002092` vs `RD-Direct = 0.67814` (`3240.9x` better)
- **CacheBlend Permuted Multi-Doc RAG Acc:** `Oracle = 100.0%`, `RD-Adjoint + 1Page = 20.0%` (`KL=1.8858`), `RD-Direct Transplant = 15.0%` (`KL=1.8756`)
- **Exp 5 MicroStrip-ViT + ChartQA:** `2592.0MB -> 72.0MB` (`36.0x`, `rel_err=0.0116442`) | ChartQA: `Eager=81.25%`, `AdjFP16=81.25%`, `AdjFP8=81.25%`, `SufW32=87.5%`
