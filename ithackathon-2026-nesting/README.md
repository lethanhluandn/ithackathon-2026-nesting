# IT Hackathon 2026 - 2D Irregular Nesting Solver (C++20 + Isometry NFP + Bay-Nesting + LNS/GLS + ML)

Giải pháp tối ưu xếp sơ đồ cắt vải 2D (đa giác bất kỳ có thể lõm và hình tròn, xoay góc tự do, khe dao cắt $\ge 1\text{ mm}$) bằng **nhân C++20 1D Scanline NFP + Analytical Ray-Slide + Đẳng cự $90^\circ$**, kết hợp **Xoay chọn lọc theo độ lõm (`geometry.py`)**, **Siêu mảnh ghép cặp theo số lượng & lồng hốc (`pair_prenest.py`)**, **Ruin & Recreate 4 phép phá (`cpp_run_lns`)**, **Tangential GLS (`cpp_run_gls`)**, và **ML dự đoán & dừng sớm an toàn OOD (`ml_predictor.py`)**.

## Kết quả nổi bật (đã kiểm chứng `nesting.checker` hợp lệ $100\%$)

- **Đối đầu 120 file hold-out $\times$ 3 seeds (`42, 123, 2026`, `--time 45 --workers 2` CPU) vs `KietAnhCS/hkt-2026` (`120s RTX 4060 GPU`):**
  - `360/360` lượt hợp lệ (`100%`), đạt **`2306.67 ± 1.15 / 2814` (`81.97% ± 0.04%` UB)** so với **`2293 / 2814` (`81.49%` UB)** của bản GPU 120s (`25.67 ± 0.58` thắng, `18.00 ± 1.00` thua), tìm thấy nghiệm tốt nhất trung bình ở **`15.75 ± 0.31s`** (chỉ `6/120` file biến động giữa các seed, `mean_per_file_n_std = 0.0289`).
- **Trường hợp xấu nhất 1 luồng (`--workers 1 --time 45` trên 120 file):**
  - `120/120` hợp lệ, đạt **`2279 / 2814` (`80.99%` UB)** (cách bản GPU 120s chỉ `0.50%`, vẫn thắng **`+8` bộ** ở nhóm khó `low_ratio`), hoàn toàn không bị nghẽn warmup cache.
- **Đối đầu 13 file benchmark $\times$ 3 seeds (`--time 60 --workers 4`):**
  - **`258.0 ± 0.0 / 313` (`82.43%` UB)** vs `251` (`80.19%`) — **`5 Thắng - 8 Hòa - 0 Thua`** (`losses = 0` trên cả 3 seeds, `set_000500` hòa `10/12`, `set_000725` đạt `34/39`).
- **Benchmark chuẩn 40 file (1 luồng, `--time 60 --parallel 8`):**
  - `40/40` hợp lệ, **`mean_n = 19.125 / 23.65` (`80.53%` UB, `util = 78.52%`)**, tăng `+20` tổng bộ so với bản Python ban đầu (`18.625`).

## Cài đặt & Biên dịch nhân C++

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\build_cpp.py
```

(`scripts\build_cpp.py` tự động dùng `ziglang` đi kèm trong `.venv` để biên dịch `nesting\_nesting_cpp.dll` với `-O3`.)

## Cách chạy

1. **Giải 1 file đầu vào (giới hạn mặc định 100s, đa luồng C++ + LNS/GLS):**
```powershell
.\.venv\Scripts\python.exe solve.py data\train\set_000000.json results\set_000000.real.json --time 100 --verbose
```
- Thêm `--workers 1` để ép chạy chế độ 1 luồng (khi kiểm thử máy ít nhân của BTC).
- Thêm `--demo-compat` nếu muốn giới hạn góc xoay `{0°, 90°, 180°, 270°}` để tương thích với web demo.
- Mặc định xuất `piece_id` dạng `A1, A2, B1, ...`; thêm `--raw-ids` nếu cần giữ ID gốc.
- Thêm `--no-early-stop` nếu muốn tắt dừng sớm theo ngưỡng tin cậy và chạy trọn ngân sách thời gian.

2. **Kiểm tra hợp lệ bằng Checker & Vẽ sơ đồ cắt (PNG/SVG):**
```powershell
.\.venv\Scripts\python.exe -m nesting.checker data\train\set_000000.json results\set_000000.real.json
.\.venv\Scripts\python.exe -m nesting.visualize data\train\set_000000.json results\set_000000.real.json results\set_000000.png
```

3. **Chạy test đơn vị (Python + C++/LNS/GLS/Isometry/ML):**
```powershell
.\.venv\Scripts\python.exe tests\test_basic.py
.\.venv\Scripts\python.exe tests\test_cpp_gls.py
```

4. **Chạy benchmark 40 file & đánh giá đối đầu đa seed trên 120 file:**
```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --data data\train --sample 40 --time 60 --workers-per-run 1 --parallel 8 --out-csv results\benchmark_cpp.csv --out-summary results\summary_cpp.json
.\.venv\Scripts\python.exe scripts\eval_head_to_head.py --mode 120 --seeds 42,123,2026 --time 45 --workers 2 --parallel 8 --out results\h2h_120_multiseed.json
.\.venv\Scripts\python.exe scripts\eval_head_to_head.py --mode 120 --seeds 42 --time 45 --workers 1 --parallel 8 --out results\h2h_120_1thread.json
```

Xem báo cáo kỹ thuật đầy đủ tại [REPORT.md](REPORT.md) và nhật ký nâng cấp từng chặng tại [PROGRESS_NIGHT.md](PROGRESS_NIGHT.md).
