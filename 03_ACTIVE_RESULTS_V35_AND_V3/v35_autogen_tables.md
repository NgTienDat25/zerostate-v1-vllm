### Bảng F1 — Live Single-Binary Parity, Capacity, VRAM & Zero-Confound (vLLM 0.35.0 Live)

| Model | `bs=hash=align=16` & `no_split` | Stock KV Cap (tok) | Fused KV Cap (tok) | Live Cap Gain | `ΔCUDA Alloc` | INT8 Centroid (% KV) | Live Parity KL & Top-1 | Hook Err / RAG & CoW Leak | F1 Verdict |
|---|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **granite-4.0-h-1b (GPU 0)** | `YES` | 280,631 | 1,045,856 | **3.73×** | +0.007% | **0.7935%** | KL=`1e-08`, top1=`9941` (3-way match) | `0` err / `0 RAG leak`, `0 CoW leak` (`2218=2218`) | **PASS** |
| **granite-4.0-h-micro (GPU 1)** | `YES` | 144,062 | 600,400 | **4.17×** | +0.015% | **0.8057%** | KL=`0.0`, top1=`9941` (3-way match) | `0` err / `0 RAG leak`, `0 CoW leak` (`2042=2042`) | **PASS** |

### Bảng F2 — True Live Single-Binary Fidelity (Đo Trực Tiếp Từ Output `vLLM 0.35.0` Live, `n=24`)

| Model | Workload | Metric | Stock `vLLM 0.35.0` | Patched `W=0` (Cold) | **ZeroState-V1 Fused (Live)** | Fused % of Stock | `C*=0` Forced-Sparse Ablation |
|---|---|---|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 4.17% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 5.83% F1 (270.7 ms) |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 25.00% EM / 48.64% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 33.33% EM / 63.62% F1 (265.6 ms) |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 4-digit Year Acc | 91.67% (22/24) | 12.50% (3/24) | **100.00% (24/24)** | **109.09%** | — (`C > C*`) |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 4-digit Year Acc | 100.00% (24/24) | 0.00% (0/24) | **95.83% (23/24)** | **95.83%** | — (`C > C*`) |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 4.17% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 4.17% F1 (297.4 ms) |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 15.68% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 7.63% F1 (260.1 ms) |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 4-digit Year Acc | 75.00% (18/24) | 25.00% (6/24) | **70.83% (17/24)** | **94.44%** | — (`C > C*`) |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 4-digit Year Acc | 100.00% (24/24) | 8.33% (2/24) | **100.00% (24/24)** | **100.00%** | — (`C > C*`) |

### Bảng F2-S — Đối Chiếu Mẫu Output Trực Tiếp 3 Nhánh (`Stock` vs `W=0` vs `ZeroState-V1 Fused`)

| Model | Workload | Req | Gold | Stock `vLLM 0.35.0` | Patched `W=0` (Cold) | **ZeroState-V1 Fused** |
|---|---|---:|---|---|---|---|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | `1` | `—` | `query_sql(table="invoices", filter_clause` | `Incident #1001: Investigate` | `query_sql(table="invoices", filter_clause` |
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | `2` | `—` | `query_sql(table="incidents", filter` | `Incident #1002: Investigate` | `query_sql(table="incidents", filter` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | `1` | `—` | `One concrete tuning step for svc-01` | `One concrete tuning step for svc-01` | `One concrete tuning step for svc-01` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | `2` | `—` | `One concrete tuning step for svc-02` | `One concrete tuning step for svc-02` | `One concrete tuning step for svc-02` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | `1` | `1817` | `1817.1.1.1` | `The 4-digit Charter Year listed for` | `1817\nThe 4-digit Charter` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | `4` | `1838` | `1852.1.1.1` | `The 4-digit Charter Year listed for` | `1838\nThe 4-digit Charter` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | `1` | `1840` | `1840.0.0.0` | `The 4-digit Founding Year of` | `1840.0.0.0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | `2` | `1861` | `1861. Answer with the 4` | `The 4-digit Founding Year of` | `1861.1.4.0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | `1` | `—` | `query_sql(table="invoices", filter_clause` | `To address Incident #1001, the` | `query_sql(table="invoices", filter_clause` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | `2` | `—` | `query_sql("incidents", "id` | `To address Incident #1002 regarding the` | `query_sql("incidents", "id` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | `1` | `—` | `Consider increasing the PostgreSQL wal_buff…` | `One concrete tuning step for svc-01` | `Consider increasing the PostgreSQL wal_buff…` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | `2` | `—` | `Consider implementing read replicas for han…` | `One concrete tuning step for svc-02` | `Consider implementing read replicas for han…` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | `1` | `1817` | `1817. The Charter Year for Arch` | `1817. The Charter Year listed for` | `1817. Answer: 1817` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | `4` | `1838` | `1824. The Charter Year for Arch` | `1817. The Charter Year listed for` | `1838. Answer: 1838` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | `1` | `1840` | `1840. The Municipal Chronicle of Sol` | `1861. The Municipal Chronicle of Sol` | `1840. Answer: 1840` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | `2` | `1861` | `1861. The Municipal Chronicle of Thorn` | `1847. The Municipal Chronicle of Thorn` | `1861. Answer: 1861` |

### Bảng F3A — True E2E Live Continuous Batching TTFT, QPS & Hit Rate (`max_num_seqs=16`, `λ ∈ {1, 2, 4}`)

| Model | Workload | `λ` | Hit% (St→Fu) | Stock p50 TTFT | `W=0` p50 TTFT | **Fused p50 TTFT** | **Fused p99 TTFT** | Speedup (St/Fu) | QPS (St→Fu) | **QPS Gain** | Preempt / Leak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 1.0 | 0.0% → **80.6%** | 165.6 ms | 160.6 ms | **270.0 ms** | 428.5 ms | 0.61× | 1.38 → 1.38 | 1.000× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 2.0 | 0.0% → **80.6%** | 155.1 ms | 164.8 ms | **283.9 ms** | 401.6 ms | 0.55× | 1.68 → 1.68 | 1.000× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 4.0 | 0.0% → **80.6%** | 204.6 ms | 218.4 ms | **390.1 ms** | 653.4 ms | 0.52× | 4.81 → 4.72 | 0.981× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 1.0 | 0.0% → **62.1%** | 147.1 ms | 145.2 ms | **233.3 ms** | 438.5 ms | 0.63× | 1.17 → 1.17 | 1.000× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 2.0 | 0.0% → **62.1%** | 157.5 ms | 167.5 ms | **265.6 ms** | 408.4 ms | 0.59× | 1.81 → 1.79 | 0.989× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 4.0 | 0.0% → **62.1%** | 194.7 ms | 275.0 ms | **344.6 ms** | 575.6 ms | 0.56× | 3.19 → 3.12 | 0.978× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 1.0 | 92.8% → **94.4%** | 167.1 ms | 160.9 ms | **643.6 ms** | 1605.0 ms | 0.26× | 0.90 → 0.89 | 0.989× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 2.0 | 92.8% → **94.4%** | 201.3 ms | 205.7 ms | **619.1 ms** | 1235.2 ms | 0.33× | 1.81 → 1.75 | 0.967× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 4.0 | 92.8% → **94.4%** | 230.5 ms | 214.4 ms | **1416.2 ms** | 2760.5 ms | 0.16× | 3.18 → 2.61 | 0.821× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 1.0 | 3.6% → **98.8%** | 2287.6 ms | 151.1 ms | **717.6 ms** | 1712.6 ms | **3.19×** | 0.85 → 1.07 | **1.259×** | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 2.0 | 3.6% → **98.8%** | 4559.9 ms | 171.7 ms | **2733.2 ms** | 4033.1 ms | **1.67×** | 0.91 → 1.64 | **1.802×** | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 4.0 | 3.6% → **98.8%** | 11304.8 ms | 211.5 ms | **2850.4 ms** | 4702.1 ms | **3.97×** | 0.90 → 2.58 | **2.867×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 1.0 | 0.0% → **80.6%** | 159.9 ms | 161.2 ms | **281.7 ms** | 569.3 ms | 0.57× | 1.38 → 1.38 | 1.000× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 2.0 | 0.0% → **80.6%** | 179.7 ms | 171.1 ms | **320.2 ms** | 498.5 ms | 0.56× | 1.68 → 1.67 | 0.994× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 4.0 | 0.0% → **80.6%** | 298.8 ms | 225.9 ms | **1278.0 ms** | 2024.1 ms | 0.23× | 4.79 → 4.29 | 0.896× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 1.0 | 0.0% → **62.1%** | 173.3 ms | 149.5 ms | **272.1 ms** | 490.1 ms | 0.64× | 1.17 → 1.16 | 0.991× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 2.0 | 0.0% → **62.1%** | 177.8 ms | 164.5 ms | **304.0 ms** | 660.8 ms | 0.58× | 1.80 → 1.77 | 0.983× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 4.0 | 0.0% → **62.1%** | 213.2 ms | 205.2 ms | **449.6 ms** | 819.4 ms | 0.47× | 3.15 → 3.10 | 0.984× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 1.0 | 79.5% → **94.4%** | 344.3 ms | 159.3 ms | **1246.7 ms** | 1765.4 ms | 0.28× | 0.89 → 0.88 | 0.989× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 2.0 | 79.5% → **94.4%** | 435.3 ms | 219.1 ms | **1847.7 ms** | 3812.9 ms | 0.24× | 1.76 → 1.65 | 0.938× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 4.0 | 79.5% → **94.4%** | 2082.4 ms | 242.8 ms | **6462.6 ms** | 8048.4 ms | 0.32× | 2.52 → 1.73 | 0.687× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 1.0 | 0.0% → **98.8%** | 14165.3 ms | 153.2 ms | **1361.4 ms** | 3523.1 ms | **10.40×** | 0.45 → 1.00 | **2.222×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 2.0 | 0.0% → **98.8%** | 18947.1 ms | 179.0 ms | **6179.3 ms** | 8563.7 ms | **3.07×** | 0.45 → 1.29 | **2.867×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 4.0 | 0.0% → **98.8%** | 25721.5 ms | 220.9 ms | **8498.9 ms** | 11744.5 ms | **3.03×** | 0.45 → 1.49 | **3.311×** | `0` / `0` |

### Bảng F3B — Honest Live Per-Stage Breakdown (`λ=1.0`, Non-Blocking CUDA Events, ms/req)

| Model | Workload | Path | Scatter | Stage-1 | INT8 Probe | Stage-2 Sparse | Short Dense | Centroid Upd | **Total Recovery** | Suffix+Sched | Packed Tok |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 75.43 | 0.915 | **75.43 ms** | 182.98 | — |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 73.23 | 1.143 | **73.23 ms** | 162.69 | — |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | `long_exact_sparse(23)` | 0.00 | 98.52 | 4.31 | 156.05 | 0.00 | 1.771 | **258.87 ms** | 337.23 | 491.0 |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | `rag_fused(24)` | 2.23 | 124.81 | 36.31 | 140.20 | 0.00 | 0.000 | **303.54 ms** | 379.68 | 626.3 |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 110.89 | 0.414 | **110.89 ms** | 189.38 | — |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 97.88 | 0.768 | **97.88 ms** | 178.13 | — |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | `long_exact_sparse(23)` | 0.00 | 186.19 | 2.60 | 228.62 | 0.00 | 1.151 | **417.41 ms** | 600.85 | 448.2 |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | `rag_fused(24)` | 2.05 | 263.04 | 45.71 | 263.09 | 0.00 | 0.000 | **573.89 ms** | 837.89 | 629.5 |

### Telemetry Chẩn Đoán `long_exact_sparse` (`Stratified-256 + CoW` & Online Drift Monitor)

| Model | Selector | `c_len` | `cow_blks` (mean) | Mean `eff_r` | Escalated% | Mean `q75_depth` | Online `k_deep_cos_drift` | `sel_blk_q25_q50_q75` |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| granite-4.0-h-1b (GPU 0) | `stratified_256_dilated` | 2736 | 29.4 | 0.1645 | 34.8% | 0.3919 | 0.02286 | `[9.0, 45.0, 98.0]` |
| granite-4.0-h-micro (GPU 1) | `stratified_256_dilated` | 2736 | 27.0 | 0.1500 | 0.0% | 0.3504 | 0.01721 | `[17.0, 56.0, 97.0]` |

### Thông Số Biên Dịch `ZeroStateChunkStore` Trong Cùng Binary (`reordered_rag_4k`)

| Model | Chunks | Compile Time | Deep KV | INT8 Centroids | Recurrent State | Layer-5 KV | `h_ref` Aux |
|---|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | 12 | 1459.36 ms | 31.500 MiB | 0.3333 MiB | **0 B** | **0 B** | **0 B** |
| granite-4.0-h-micro (GPU 1) | 12 | 2991.67 ms | 31.500 MiB | 0.3384 MiB | **0 B** | **0 B** | **0 B** |

### Bảng F4 — Modal H100 80GB Scale-Up Dry-Run Matrix (`$0` CPU Verified, 3 Hybrid Families)

| Model Spec | Family | Centroid (% KV) | Rec State (FP32) | Stock `align` BS | Analytical Cap vs `align@4K` | Analytical Cap vs `all` | 4K Offload Red. (vs FP32) | 512-tok Chunk Red. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `granite-4.0-h-1b` | `granite_mamba2` | **0.7935%** | 54.69 MiB | 784 | 4.30× | 9.36× | 2.69× | 14.56× |
| `granite-4.0-h-micro` | `granite_mamba2` | **0.8057%** | 72.90 MiB | 1040 | 5.10× | 9.14× | 3.25× | 19.07× |
| `qwen3.5-4b` | `qwen35_gdn` | **0.2960%** | 49.12 MiB | 528 | 1.70× | 3.76× | 1.38× | 4.06× |
| `qwen3.5-9b` | `qwen35_gdn` | **0.2960%** | 49.12 MiB | 528 | 1.68× | 3.72× | 1.38× | 4.06× |
| `nemotron-nano-9b-v2` | `nemotron_mamba2` | **0.7935%** | 109.58 MiB | 1040 | 3.84× | 6.73× | 2.69× | 14.58× |


---

### Bảng F5A — `r`-Sweep (`0.10..0.50`) & `Stratified-256` trên `NoPE` Granite (`R5A`, `long_exact_2.7k` & `4k`)

| Model | Arm | `2.7K` Acc (Hits) | `2.7K` E / L | `2.7K` `h14_drift` | `4K` Acc (Hits) | `4K` E / L | `4K` `h14_drift` |
|---|---|---:|:---:|---:|---:|:---:|---:|
| granite-micro (`hd=64` NoPE) | `Full_Dense_r100` | **75.00%** (18/24) | `12/14` / `6/10` | 0.0000 | **64.29%** (18/28) | `10/14` / `8/14` | 0.0000 |
| granite-micro (`hd=64` NoPE) | `ReadOnly_TopK_r15` | **50.00%** (12/24) | `12/14` / `0/10` | 0.1056 | **28.57%** (8/28) | `8/14` / `0/14` | 0.0986 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r10` | **79.17%** (19/24) | `14/14` / `5/10` | 0.1345 | **64.29%** (18/28) | `14/14` / `4/14` | 0.1124 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r15` | **58.33%** (14/24) | `14/14` / `0/10` | 0.1056 | **50.00%** (14/28) | `12/14` / `2/14` | 0.0986 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r20` | **58.33%** (14/24) | `12/14` / `2/10` | 0.0902 | **53.57%** (15/28) | `11/14` / `4/14` | 0.0810 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r25` | **62.50%** (15/24) | `12/14` / `3/10` | 0.0848 | **53.57%** (15/28) | `12/14` / `3/14` | 0.0747 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r30` | **66.67%** (16/24) | `12/14` / `4/10` | 0.0765 | **57.14%** (16/28) | `11/14` / `5/14` | 0.0649 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r40` | **75.00%** (18/24) | `12/14` / `6/10` | 0.0686 | **50.00%** (14/28) | `10/14` / `4/14` | 0.0459 |
| granite-micro (`hd=64` NoPE) | `CoW_TopK_r50` | **79.17%** (19/24) | `14/14` / `5/10` | 0.0318 | **57.14%** (16/28) | `11/14` / `5/14` | 0.0381 |
| granite-micro (`hd=64` NoPE) | `CoW_Strat256_r15` | **70.83%** (17/24) | `14/14` / `3/10` | 0.1073 | **57.14%** (16/28) | `12/14` / `4/14` | 0.0959 |
| granite-micro (`hd=64` NoPE) | `CoW_Strat256_r20` | **66.67%** (16/24) | `13/14` / `3/10` | 0.0906 | **57.14%** (16/28) | `12/14` / `4/14` | 0.0809 |
| granite-micro (`hd=64` NoPE) | `CoW_Strat256_r25` | **62.50%** (15/24) | `12/14` / `3/10` | 0.0855 | **53.57%** (15/28) | `11/14` / `4/14` | 0.0745 |
| granite-1b (`hd=128` NoPE) | `Full_Dense_r100` | **91.67%** (22/24) | `13/14` / `9/10` | 0.0000 | **82.14%** (23/28) | `14/14` / `9/14` | 0.0000 |
| granite-1b (`hd=128` NoPE) | `ReadOnly_TopK_r15` | **50.00%** (12/24) | `12/14` / `0/10` | 0.1688 | **32.14%** (9/28) | `8/14` / `1/14` | 0.1619 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r10` | **95.83%** (23/24) | `14/14` / `9/10` | 0.2028 | **85.71%** (24/28) | `12/14` / `12/14` | 0.2023 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r15` | **91.67%** (22/24) | `14/14` / `8/10` | 0.1688 | **92.86%** (26/28) | `14/14` / `12/14` | 0.1619 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r20` | **100.00%** (24/24) | `14/14` / `10/10` | 0.1362 | **96.43%** (27/28) | `14/14` / `13/14` | 0.1256 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r25` | **95.83%** (23/24) | `14/14` / `9/10` | 0.1114 | **85.71%** (24/28) | `12/14` / `12/14` | 0.1089 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r30` | **100.00%** (24/24) | `14/14` / `10/10` | 0.1022 | **85.71%** (24/28) | `13/14` / `11/14` | 0.1011 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r40` | **100.00%** (24/24) | `14/14` / `10/10` | 0.0936 | **92.86%** (26/28) | `14/14` / `12/14` | 0.0779 |
| granite-1b (`hd=128` NoPE) | `CoW_TopK_r50` | **91.67%** (22/24) | `14/14` / `8/10` | 0.0813 | **96.43%** (27/28) | `14/14` / `13/14` | 0.0455 |
| granite-1b (`hd=128` NoPE) | `CoW_Strat256_r15` | **95.83%** (23/24) | `14/14` / `9/10` | 0.1531 | **96.43%** (27/28) | `14/14` / `13/14` | 0.1661 |
| granite-1b (`hd=128` NoPE) | `CoW_Strat256_r20` | **100.00%** (24/24) | `14/14` / `10/10` | 0.1291 | **96.43%** (27/28) | `14/14` / `13/14` | 0.1360 |
| granite-1b (`hd=128` NoPE) | `CoW_Strat256_r25` | **100.00%** (24/24) | `14/14` / `10/10` | 0.1094 | **85.71%** (24/28) | `12/14` / `12/14` | 0.1087 |

### Bảng F5B — Cross-Architecture Proof: `Qwen/Qwen3.5-4B` (`Partial-RoPE 64 + NoPE 192`, GDN, `KL=1.3e-07`)

| Arm | `2.7K` Acc | `4K` Acc | `4K` `k_drift_all` | `4K` `k_drift_nope` | `4K` `k_drift_rope` |
|---|---:|---:|---:|---:|---:|
| `Full_Dense_r100` | **100.0%** (24/24) | **100.0%** (28/28) | — | — | — |
| `ReadOnly_TopK_r15` | **100.0%** (24/24) | **100.0%** (28/28) | — | — | — |
| `ReadOnly_TopK_r25` | **100.0%** (24/24) | **100.0%** (28/28) | — | — | — |
| `CoW_TopK_r15` | **100.0%** (24/24) | **100.0%** (28/28) | 0.04511 | 0.04992 | 0.03431 |
| `CoW_TopK_r20` | **100.0%** (24/24) | **100.0%** (28/28) | 0.04163 | 0.04640 | 0.03051 |
| `CoW_TopK_r25` | **100.0%** (24/24) | **100.0%** (28/28) | 0.03529 | 0.03934 | 0.02546 |
| `CoW_TopK_r30` | **100.0%** (24/24) | **100.0%** (28/28) | 0.02841 | 0.03186 | 0.01993 |
| `CoW_Strat256_r15` | **100.0%** (24/24) | **100.0%** (28/28) | 0.05297 | 0.05890 | 0.04002 |
| `CoW_Strat256_r20` | **100.0%** (24/24) | **100.0%** (28/28) | 0.04331 | 0.04845 | 0.03138 |

### Bảng F5C — Official `THUDM/LongBench` Cân Bằng (`N=60`: `20 2Wiki + 20 Hotpot + 20 MuSiQue`, `R5C`)

| Model | Arm | Macro F1 (`n=60`) | % of Full | `2Wiki` | `Hotpot` | `MuSiQue` | Mean `r` | `k15_cos_drift` | `h14_drift` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| granite-micro (`hd=64`) | `Full_Dense_r100` | **49.43%** | **100.00%** | 62.35% | 63.44% | 22.50% | 1.0000 | 0.00000 | 0.00000 |
| granite-micro (`hd=64`) | `ReadOnly_TopK_r15` | **45.08%** | **91.19%** | 56.67% | 58.01% | 20.56% | 0.1500 | — | 0.12251 |
| granite-micro (`hd=64`) | `CoW_TopK_r15` | **49.05%** | **99.23%** | 60.00% | 66.77% | 20.38% | 0.1500 | 0.01718 | 0.12251 |
| granite-micro (`hd=64`) | `CoW_TopK_r20` | **45.31%** | **91.67%** | 55.00% | 63.44% | 17.50% | 0.2001 | 0.01432 | 0.10992 |
| granite-micro (`hd=64`) | `CoW_TopK_r25` | **46.98%** | **95.04%** | 60.00% | 63.44% | 17.50% | 0.2500 | 0.01221 | 0.09540 |
| granite-micro (`hd=64`) | `CoW_Strat256_r15` | **46.83%** | **94.74%** | 55.00% | 67.44% | 18.06% | 0.1500 | 0.02071 | 0.12178 |
| granite-micro (`hd=64`) | `CoW_Strat256_r20` | **41.98%** | **84.93%** | 50.00% | 58.44% | 17.50% | 0.2001 | 0.01600 | 0.10520 |
| granite-micro (`hd=64`) | `CoW_Strat256_r25` | **45.31%** | **91.67%** | 55.00% | 63.44% | 17.50% | 0.2500 | 0.01296 | 0.09251 |
| granite-micro (`hd=64`) | `CoW_Strat256_Q75Adapt_r15_25` | **43.85%** | **88.72%** | 50.00% | 63.11% | 18.45% | 0.1831 | 0.01755 | 0.11102 |
| granite-micro (`hd=64`) | `CoW_Strat256_Q75Adapt_r15_30` | **45.52%** | **92.09%** | 50.00% | 68.11% | 18.45% | 0.1996 | 0.01633 | 0.10728 |
| granite-1b (`hd=128`) | `Full_Dense_r100` | **46.24%** | **100.00%** | 55.00% | 65.11% | 18.62% | 1.0000 | 0.00000 | 0.00000 |
| granite-1b (`hd=128`) | `ReadOnly_TopK_r15` | **41.00%** | **88.67%** | 50.00% | 56.35% | 16.67% | 0.1500 | — | 0.18780 |
| granite-1b (`hd=128`) | `CoW_TopK_r15` | **39.26%** | **84.90%** | 45.00% | 59.44% | 13.33% | 0.1500 | 0.02297 | 0.18780 |
| granite-1b (`hd=128`) | `CoW_TopK_r20` | **40.68%** | **87.97%** | 47.50% | 59.44% | 15.10% | 0.2001 | 0.01897 | 0.16515 |
| granite-1b (`hd=128`) | `CoW_TopK_r25` | **42.31%** | **91.51%** | 47.50% | 66.11% | 13.33% | 0.2500 | 0.01618 | 0.14566 |
| granite-1b (`hd=128`) | `CoW_Strat256_r15` | **38.87%** | **84.06%** | 40.00% | 60.77% | 15.83% | 0.1500 | 0.03232 | 0.18392 |
| granite-1b (`hd=128`) | `CoW_Strat256_r20` | **42.20%** | **91.27%** | 47.50% | 65.77% | 13.33% | 0.2001 | 0.02393 | 0.16183 |
| granite-1b (`hd=128`) | `CoW_Strat256_r25` | **43.15%** | **93.31%** | 47.50% | 66.11% | 15.83% | 0.2500 | 0.01837 | 0.14379 |
| granite-1b (`hd=128`) | `CoW_Strat256_Q75Adapt_r15_25` | **38.87%** | **84.06%** | 40.00% | 60.77% | 15.83% | 0.1645 | 0.03004 | 0.17693 |
| granite-1b (`hd=128`) | `CoW_Strat256_Q75Adapt_r15_30` | **38.87%** | **84.06%** | 40.00% | 60.77% | 15.83% | 0.1718 | 0.02911 | 0.17454 |

#### Runtime Drift Monitor AUROC (Dự báo suy giảm tại `r=0.15`)

| Model / Benchmark | `n_err` | `warm_l5_top5/q75_depth` | `warm_l5_weighted_depth` | `sal_entropy` | **`k15_cos_drift_pay`** | `h_ssm_drift_L14` |
|---|---:|---:|---:|---:|---:|---:|
| granite-micro `long_exact_2.7k` (R5A) | 10 | 1.0000 | 1.0000 | 0.7000 | **0.4500** | 0.8714 |
| granite-micro `long_exact_4k` (R5A) | 14 | 0.8954 | 0.8954 | 0.7143 | **0.8750** | 0.7883 |
| granite-1b `long_exact_2.7k` (R5A) | 2 | 0.7500 | 0.6364 | 0.5000 | **0.5568** | 0.3295 |
| granite-1b `long_exact_4k` (R5A) | 2 | 0.6923 | 0.9231 | 0.7019 | **0.8462** | 0.8846 |
| granite-micro `LongBench-60` (R5C) | 3 | 0.4035 | 0.4971 | 0.6491 | **0.6374** | 0.0877 |
| granite-1b `LongBench-60` (R5C) | 8 | 0.5264 | 0.4976 | 0.4880 | **0.6010** | 0.4904 |
