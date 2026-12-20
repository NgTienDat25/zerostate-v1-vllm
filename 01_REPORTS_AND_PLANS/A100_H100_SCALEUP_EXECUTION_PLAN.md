# Kế Hoạch Thực Thi Mở Rộng Pha 2: H100 80GB Scale-Up Blueprint (`ZeroState-V1 Fused` cho `vLLM 0.35.0`)

> [!CAUTION]
> **TRẠNG THÁI THỰC THI: CHỜ NGƯỜI DÙNG DUYỆT — 0 LỆNH CHẠY MODAL / A100 / H100 ĐÃ ĐƯỢC KÍCH HOẠT.**
> **CẬP NHẬT QUAN TRỌNG (ĐÃ ĐÓNG `C11` TRÊN KAGGLE `2×T4` VỚI CHI PHÍ `\$0`):** Mốc **Single-Binary `ZeroState-V1 Fused` chạy live trực tiếp trong `vLLM 0.35.0`** (từng là Mốc `P2-1 / C11`) **ĐÃ HOÀN TẤT & VƯỢT QUA TOÀN BỘ CỔNG `F1–F4`** trên Kaggle `2×T4` (xem [`V3_5_SINGLE_BINARY_VLLM_REPORT.md`](file:///d:/anti/radixdelta/V3_5_SINGLE_BINARY_VLLM_REPORT.md)). Toàn bộ mã nguồn hợp nhất [`zerostate_v1_fused.py`](file:///d:/anti/radixdelta/v2_astar/zerostate_v1_fused.py) (13/13 unit-test CPU pass cho cả Granite Mamba-2 & Qwen3.5 GDN) và script chạy Modal [`modal_p2_h100_runner.py`](file:///d:/anti/radixdelta/v2_astar/modal_p2_h100_runner.py) (6/6 kiểm tra khô `--dry-run` CPU pass tại [`modal_p2_h100_dry_run_check.json`](file:///d:/anti/radixdelta/results_v2_astar/modal_p2_h100_dry_run_check.json)) đã sẵn sàng 100%, giúp **không tốn một đồng nào để debug logic trên H100**.

---

## 1. Phạm Vi Thu Gọn Của Pha 2 (Chỉ Còn Các Hạng Mục Độc Quyền Phần Cứng 80GB H100)

| Mốc Pha 2 | Caveat đóng | Mục tiêu định lượng trên `1× H100 80GB` (`sm_90`) | Trạng thái tiền kiểm | Ước lượng giờ GPU & chi phí |
|---|---|---|---|---|
| ~~P2-1: Single-Binary `vLLM 0.35.0` Fusion~~ | **`C11` ĐÃ ĐÓNG LIVE TRÊN KAGGLE (`\$0`)** | Đã chứng minh trực tiếp trên live `vLLM 0.35.0` `2×T4`: `3.74×–4.20×` KV cap, `95.8%–100%` `reordered_rag_4k` (`1.80×–9.42×` TTFT & `1.32×–3.24×` QPS trên `λ ∈ {1,2,4}`; đỉnh `3.91×–9.42×` TTFT tại `λ=1`, `2.99×–3.24×` QPS tại `λ=4`), `91.67%` (`100%` Stock) `long_exact` trên `1B`, `100%` EM `#51250/#45238`, `0` hook err / `0` RAG & CoW leak | **DONE (R4 v5)** | **\$0** (đã xong) |
| **P2-A: CUDA Graphs + FA2/FA3 + Đa Kiến Trúc `4B–9B` (`Qwen3.5`, `Nemotron-H`, `Granite`)** | **`C10`, `C8`, `C12`** | Bật `enforce_eager=False` (Piecewise CUDA Graphs, kiểm chứng decode `>=32` token vượt biên block 16 với CoW-15%) + FlashAttention-2/3 + khóa xung (`nvidia-smi -lgc`), đo live `vLLM 0.35.0` (`max_num_seqs=64`, `max_model_len=16384`, `λ ∈ {2,4,8,16}`) + bài tải đa-tenant làm tràn KV của Stock để chứng minh lợi thế dung lượng trên exact-prefix, cùng F2 accuracy (`all_outputs_ordered`) trên `granite-4.0-h-1b/micro`, **`Qwen/Qwen3.5-4B`**, **`Qwen/Qwen3.5-9B`** (`0.2960%` KV), và **`Nemotron-H-8B` / `Nemotron-Nano-9B-v2`** (`27` Mamba-2, `0.7935%` KV). Tự hiệu chuẩn `C*` (T4 hiện dùng `384`). | **DRY-RUN 6/6 PASS** | `~2.5h` (~`\$8–\$10`) |
| **P2-B: `KVConnectorBase_V1` / `LMCache` PCIe Gen5 Host-Offload** | **`C1`, `C2`, `C5`** | Tách rõ 2 lớp đo: (i) microbenchmark truyền tải PCIe Gen5 pinned H2D (`run_pcie_gen5_offload_benchmark`) và (ii) serving end-to-end qua `KVConnectorBase_V1`/`LMCache` đo QPS/P99 TTFT/preemption dưới tải đa request (`B ∈ {16, 32, 64}`, `L ∈ {4K, 8K, 16K}`) giữa `LMCache` stateful (`KV + 49.12–109.58 MiB` FP32 Mamba/GDN state) và `ZeroState-V1 Fused` (`KV + 0.296%–0.806%` INT8 centroid, giảm `1.38×–3.25×` ở 4K và `4.06×–19.07×` ở chunk 512 tok). | **DRY-RUN PASS** | `~1.5h` (~`\$5–\$6`) |
| **P2-C: Full Official `16K–32K` LongBench + NVIDIA RULER + `Tail-Replay n=200`** | **`C9`, `C4`** | Mở rộng đánh giá chuẩn `THUDM/LongBench` (`2wikimqa`, `hotpotqa`, `musique`) & repo chính thức `NVIDIA RULER` ở `16K–32K` trên `Qwen3.5-9B` & `Nemotron-H-8B`; kiểm định `Tail-Replay` `n=200` (`p < 0.01` hai phía). | **READY** | `~2.0h` (~`\$6–\$8`) |

**Tổng ngân sách thu gọn sau khi đóng `C11` trên Kaggle:** **`~6 giờ H100 80GB`** (~`\$19–\$24` trên Modal, giảm `~33%` so với dự toán cũ nhờ đã hoàn tất toàn bộ tích hợp & debug single-binary miễn phí trên Kaggle `2×T4`).

---

## 2. Lệnh Chạy Modal H100 Sẵn Sàng (CHỈ CHẠY KHI NGƯỜI DÙNG DUYỆT — 0 LỆNH ĐÃ CHẠY!)

Toàn bộ cấu hình hình ảnh Docker (`vllm==0.35.0`, `flash-attn`, `lmcache`), import trực tiếp [`zerostate_v1_fused.py`](file:///d:/anti/radixdelta/v2_astar/zerostate_v1_fused.py), và harness đo CUDA Graphs + `C*` + PCIe Gen5 đã đóng gói sẵn trong [`modal_p2_h100_runner.py`](file:///d:/anti/radixdelta/v2_astar/modal_p2_h100_runner.py).

```powershell
# BƯỚC 0 (ĐÃ PASS 6/6 Ở LOCAL $0 — có thể chạy lại bất cứ lúc nào):
python -W error::SyntaxWarning d:\anti\radixdelta\v2_astar\modal_p2_h100_runner.py --dry-run

# BƯỚC 1..4 (CHỜ NGƯỜI DÙNG DUYỆT NGÂN SÁCH — TUYỆT ĐỐI CHƯA CHẠY!):
# modal run d:\anti\radixdelta\v2_astar\modal_p2_h100_runner.py --model granite-4.0-h-micro --max-num-seqs 64 --max-model-len 16384
# modal run d:\anti\radixdelta\v2_astar\modal_p2_h100_runner.py --model qwen3.5-4b --max-num-seqs 64 --max-model-len 16384
# modal run d:\anti\radixdelta\v2_astar\modal_p2_h100_runner.py --model qwen3.5-9b --max-num-seqs 64 --max-model-len 16384
# modal run d:\anti\radixdelta\v2_astar\modal_p2_h100_runner.py --model nemotron-nano-9b-v2 --max-num-seqs 64 --max-model-len 16384
```

## 3. Cổng Dừng An Toàn Chi Phí Khi Chạy H100
1. Chạy `granite-4.0-h-micro` trước (`~25 phút`, `< \$1.5`): kiểm tra `F1` parity (`KL < 1e-3`), CUDA Graph decode capture thành công khi bật `ZeroState-V1 Fused`, và `p50_ttft` không còn sàn eager T4.
2. Chỉ mở rộng sang `qwen3.5-4b`, `qwen3.5-9b` và `nemotron-nano-9b-v2` sau khi `granite-4.0-h-micro` pass sạch 100% cổng trên H100.
3. Mọi bảng số Pha 2 sinh tự động trực tiếp từ raw JSON qua [`generate_v35_tables_from_json.py`](file:///d:/anti/radixdelta/v2_astar/generate_v35_tables_from_json.py) (`0.00` sai lệch phiên mã) và kiểm toán mù bởi `Code_Forensic_Auditor`.
