### Bảng F1 — Live Single-Binary Parity, Capacity, VRAM & Zero-Confound (vLLM 0.35.0 Live)

| Model | `bs=hash=align=16` & `no_split` | Stock KV Cap (tok) | Fused KV Cap (tok) | Live Cap Gain | `ΔCUDA Alloc` | INT8 Centroid (% KV) | Live Parity KL & Top-1 | Hook Err / RAG & CoW Leak | F1 Verdict |
|---|:---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **granite-4.0-h-1b (GPU 0)** | `YES` | 280,631 | 1,049,920 | **3.74×** | +0.007% | **0.7935%** | KL=`1e-08`, top1=`9941` (3-way match) | `0` err / `0 RAG leak`, `0 CoW leak` (`2024=2024`) | **PASS** |
| **granite-4.0-h-micro (GPU 1)** | `YES` | 144,062 | 604,464 | **4.20×** | +0.015% | **0.8057%** | KL=`0.0`, top1=`9941` (3-way match) | `0` err / `0 RAG leak`, `0 CoW leak` (`2004=2004`) | **PASS** |

### Bảng F2 — True Live Single-Binary Fidelity (Đo Trực Tiếp Từ Output `vLLM 0.35.0` Live, `n=24`)

| Model | Workload | Metric | Stock `vLLM 0.35.0` | Patched `W=0` (Cold) | **ZeroState-V1 Fused (Live)** | Fused % of Stock | `C*=0` Forced-Sparse Ablation |
|---|---|---|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 4.17% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 4.17% F1 (256.4 ms) |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 25.00% EM / 48.64% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 29.17% EM / 55.23% F1 (239.7 ms) |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 4-digit Year Acc | 91.67% (22/24) | 12.50% (3/24) | **91.67% (22/24)** | **100.00%** | — (`C > C*`) |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 4-digit Year Acc | 100.00% (24/24) | 0.00% (0/24) | **95.83% (23/24)** | **95.83%** | — (`C > C*`) |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 4.17% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 4.17% F1 (238.8 ms) |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | EM / Tok-F1 vs Stock | 100.00% (ref) | 4.17% EM / 15.68% F1 | **100.00% EM / 100.00% F1** | **100.00%** | 4.17% EM / 7.63% F1 (232.3 ms) |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 4-digit Year Acc | 75.00% (18/24) | 25.00% (6/24) | **58.33% (14/24)** | **77.77%** | — (`C > C*`) |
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
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 1.0 | 0.0% → **80.6%** | 155.6 ms | 143.5 ms | **218.0 ms** | 410.1 ms | 0.71× | 1.39 → 1.38 | 0.993× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 2.0 | 0.0% → **80.6%** | 156.0 ms | 150.7 ms | **235.6 ms** | 357.5 ms | 0.66× | 1.69 → 1.68 | 0.994× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | 4.0 | 0.0% → **80.6%** | 188.9 ms | 192.3 ms | **359.2 ms** | 569.4 ms | 0.53× | 4.86 → 4.80 | 0.988× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 1.0 | 0.0% → **62.1%** | 129.1 ms | 144.9 ms | **226.2 ms** | 367.9 ms | 0.57× | 1.17 → 1.17 | 1.000× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 2.0 | 0.0% → **62.1%** | 145.7 ms | 150.4 ms | **304.8 ms** | 609.1 ms | 0.48× | 1.81 → 1.79 | 0.989× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | 4.0 | 0.0% → **62.1%** | 171.6 ms | 183.2 ms | **320.5 ms** | 572.5 ms | 0.54× | 3.22 → 3.16 | 0.981× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 1.0 | 92.8% → **94.4%** | 145.7 ms | 149.7 ms | **592.8 ms** | 1139.5 ms | 0.25× | 0.90 → 0.89 | 0.989× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 2.0 | 92.8% → **94.4%** | 184.3 ms | 182.1 ms | **629.6 ms** | 1376.7 ms | 0.29× | 1.82 → 1.76 | 0.967× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | 4.0 | 92.8% → **94.4%** | 210.2 ms | 206.1 ms | **1494.3 ms** | 2467.3 ms | 0.14× | 3.19 → 2.69 | 0.843× | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 1.0 | 3.6% → **98.8%** | 2810.5 ms | 143.3 ms | **718.5 ms** | 1764.2 ms | **3.91×** | 0.81 → 1.07 | **1.321×** | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 2.0 | 3.6% → **98.8%** | 5296.7 ms | 164.2 ms | **2936.9 ms** | 4212.1 ms | **1.80×** | 0.87 → 1.62 | **1.862×** | `0` / `0` |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | 4.0 | 3.6% → **98.8%** | 12030.2 ms | 194.4 ms | **3249.4 ms** | 5170.1 ms | **3.70×** | 0.85 → 2.54 | **2.988×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 1.0 | 0.0% → **80.6%** | 144.6 ms | 150.1 ms | **271.4 ms** | 522.7 ms | 0.53× | 1.39 → 1.38 | 0.993× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 2.0 | 0.0% → **80.6%** | 154.2 ms | 142.5 ms | **281.0 ms** | 464.6 ms | 0.55× | 1.69 → 1.68 | 0.994× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | 4.0 | 0.0% → **80.6%** | 212.6 ms | 195.8 ms | **709.0 ms** | 1344.5 ms | 0.30× | 4.84 → 4.73 | 0.977× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 1.0 | 0.0% → **62.1%** | 153.2 ms | 135.4 ms | **251.1 ms** | 399.4 ms | 0.61× | 1.17 → 1.17 | 1.000× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 2.0 | 0.0% → **62.1%** | 161.3 ms | 144.4 ms | **263.6 ms** | 518.7 ms | 0.61× | 1.80 → 1.79 | 0.994× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | 4.0 | 0.0% → **62.1%** | 192.2 ms | 189.1 ms | **401.8 ms** | 795.1 ms | 0.48× | 3.18 → 3.11 | 0.978× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 1.0 | 79.5% → **94.4%** | 329.6 ms | 149.1 ms | **975.6 ms** | 1651.8 ms | 0.34× | 0.90 → 0.88 | 0.978× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 2.0 | 79.5% → **94.4%** | 395.9 ms | 179.9 ms | **1269.9 ms** | 3071.3 ms | 0.31× | 1.77 → 1.69 | 0.955× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | 4.0 | 79.5% → **94.4%** | 1396.8 ms | 204.1 ms | **5243.4 ms** | 6811.9 ms | 0.27× | 2.81 → 1.91 | 0.680× | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 1.0 | 0.0% → **98.8%** | 11573.4 ms | 143.6 ms | **1228.3 ms** | 3220.7 ms | **9.42×** | 0.50 → 1.01 | **2.020×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 2.0 | 0.0% → **98.8%** | 15816.3 ms | 163.6 ms | **5663.2 ms** | 7951.0 ms | **2.79×** | 0.50 → 1.33 | **2.660×** | `0` / `0` |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | 4.0 | 0.0% → **98.8%** | 22735.4 ms | 194.5 ms | **7697.1 ms** | 10507.1 ms | **2.95×** | 0.50 → 1.62 | **3.240×** | `0` / `0` |

### Bảng F3B — Honest Live Per-Stage Breakdown (`λ=1.0`, Non-Blocking CUDA Events, ms/req)

| Model | Workload | Path | Scatter | Stage-1 | INT8 Probe | Stage-2 Sparse | Short Dense | Centroid Upd | **Total Recovery** | Suffix+Sched | Packed Tok |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | #51250 Short Agent (~247 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 68.99 | 0.833 | **68.99 ms** | 160.35 | — |
| granite-4.0-h-1b (GPU 0) | #45238 Multi-Turn (~210 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 73.93 | 1.106 | **73.93 ms** | 160.05 | — |
| granite-4.0-h-1b (GPU 0) | Long Exact Prefix (~2,777 tok) | `long_exact_sparse(23)` | 0.00 | 99.51 | 2.88 | 132.72 | 0.00 | 1.438 | **235.11 ms** | 289.03 | 442.1 |
| granite-4.0-h-1b (GPU 0) | Reordered RAG 4K (~3,675 tok) | `rag_fused(24)` | 2.02 | 130.70 | 34.29 | 148.29 | 0.00 | 0.000 | **315.30 ms** | 379.33 | 626.3 |
| granite-4.0-h-micro (GPU 1) | #51250 Short Agent (~247 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 103.93 | 0.356 | **103.93 ms** | 177.06 | — |
| granite-4.0-h-micro (GPU 1) | #45238 Multi-Turn (~210 tok) | `short_dense_exact(23)` | 0.00 | 0.00 | 0.00 | 0.00 | 90.92 | 0.640 | **90.92 ms** | 154.33 | — |
| granite-4.0-h-micro (GPU 1) | Long Exact Prefix (~2,777 tok) | `long_exact_sparse(23)` | 0.00 | 177.34 | 1.82 | 210.30 | 0.00 | 0.940 | **389.46 ms** | 489.55 | 442.7 |
| granite-4.0-h-micro (GPU 1) | Reordered RAG 4K (~3,675 tok) | `rag_fused(24)` | 2.00 | 234.53 | 43.66 | 243.56 | 0.00 | 0.000 | **523.75 ms** | 751.22 | 629.5 |

### Telemetry Chẩn Đoán `long_exact_sparse` (`exact_sparse_diag` & `CoW-15%`)

| Model | Probe Source | `c_len` | `n_prefix_blks` | `n_nonzero_cent_blks` | `n_sel_tokens` | `cow_blocks_used` | `sel_blk_q25_q50_q75` |
|---|---|---:|---:|---:|---:|---:|:---:|
| granite-4.0-h-1b (GPU 0) | `warm_l5_exact_kv_maxpool` | 2736 | 171 | 171 | 410 | 27 | `[6.5, 35.0, 59.5]` |
| granite-4.0-h-micro (GPU 1) | `warm_l5_exact_kv_maxpool` | 2736 | 171 | 171 | 410 | 27 | `[17.0, 47.0, 91.5]` |

### Thông Số Biên Dịch `ZeroStateChunkStore` Trong Cùng Binary (`reordered_rag_4k`)

| Model | Chunks | Compile Time | Deep KV | INT8 Centroids | Recurrent State | Layer-5 KV | `h_ref` Aux |
|---|---:|---:|---:|---:|---:|---:|---:|
| granite-4.0-h-1b (GPU 0) | 12 | 1533.52 ms | 31.500 MiB | 0.3333 MiB | **0 B** | **0 B** | **0 B** |
| granite-4.0-h-micro (GPU 1) | 12 | 2710.81 ms | 31.500 MiB | 0.3384 MiB | **0 B** | **0 B** | **0 B** |

### Bảng F4 — Modal H100 80GB Scale-Up Dry-Run Matrix (`$0` CPU Verified, 3 Hybrid Families)

| Model Spec | Family | Centroid (% KV) | Rec State (FP32) | Stock `align` BS | Analytical Cap vs `align@4K` | Analytical Cap vs `all` | 4K Offload Red. (vs FP32) | 512-tok Chunk Red. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `granite-4.0-h-1b` | `granite_mamba2` | **0.7935%** | 54.69 MiB | 784 | 4.30× | 9.36× | 2.69× | 14.56× |
| `granite-4.0-h-micro` | `granite_mamba2` | **0.8057%** | 72.90 MiB | 1040 | 5.10× | 9.14× | 3.25× | 19.07× |
| `qwen3.5-4b` | `qwen35_gdn` | **0.2960%** | 49.12 MiB | 528 | 1.70× | 3.76× | 1.38× | 4.06× |
| `qwen3.5-9b` | `qwen35_gdn` | **0.2960%** | 49.12 MiB | 528 | 1.68× | 3.72× | 1.38× | 4.06× |
| `nemotron-nano-9b-v2` | `nemotron_mamba2` | **0.7935%** | 109.58 MiB | 1040 | 3.84× | 6.73× | 2.69× | 14.58× |
