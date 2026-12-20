# IT Hackathon 2026 — Hệ thống xếp rập kết hợp (Hybrid GPU FFT-GLS + CPU C++20 NFP-LNS-GLS)

Giải pháp xếp rập may 2D bất quy tắc lên tấm vải `6000 × 1500 mm`: tối đa hóa số bộ rập hợp lệ (`n`), các mảnh không chồng lấn, khe dao tối thiểu `1.0 mm`, được xoay nhưng không được lật, giới hạn thời gian `120 giây/đề`.

Hệ thống kết hợp song song hai bộ giải bổ trợ nhau do `hybrid.py` điều phối:
- **Phương pháp A (`solver/`, `ml/`):** Lưới Fourier (FFT) tăng tốc trên **GPU CUDA** với chiến lược `STOP_FAILS` phân tầng thích ứng dựa trên mô hình ML có trọng số đặc trưng (`ml/n_model.json`, `ml/ok_model.json`, `ml/gain_model.json`).
- **Phương pháp B (`ithackathon-2026-nesting/`):** Động cơ **C++20 NFP / LNS (Ruin & Recreate) / Tangential GLS** đa luồng trên **CPU** (hỗ trợ ghép cặp siêu mảnh, đẳng cự góc phần tư $90^\circ$, mô hình ML nhận biết hình tròn `ml_models.json`).

> **Báo cáo kỹ thuật chi tiết:** Xem [docs/REPORT_HYBRID.md](docs/REPORT_HYBRID.md).
> **Bản C++20 NFP độc lập cũ:** Đã được lưu trữ tại nhánh `cpp-nfp-standalone` và tag `v1.0-cpp-nfp`.

---

## Kết quả nổi bật (Đánh giá Hold-out, `100%` hợp lệ qua `nesting.checker`)

| Thí nghiệm | Số đề | Tổng UB | Tổng bộ đạt (`% UB`) | `A > B` / `B > A` / Hòa | Wall mean | Wall median | Thời gian có nghiệm tốt nhất | Hợp lệ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid cũ (`final30`, `STOP_FAILS=40`) | 30 | — | — | — | ~72.1s | — | — | 100% |
| Hybrid sửa lỗi (`Exp 1`, `STOP_FAILS=20` cố định) | 20 | 503 | **418 (`83.10%`)** | 11 / 7 / 2 | 43.48s | 41.11s | 8.88s | **20/20** |
| **Hybrid phân tầng ML (`Exp 2`, hold-out)** | **200** | **4,515** | **3,747 (`82.99%`)** | **103 / 51 / 46** | **25.28s** | **19.74s** | **7.55s** | **200/200** |

*Trên 200 đề kiểm thử độc lập (không trùng với `ml/data/labels.jsonl` và `Exp 1`):*
- Hybrid đạt **`3,747 / 4,515`** bộ (**`82.99%` UB**), vượt `+151` bộ so với B trong chế độ phối hợp và `+105` bộ so với A đơn lẻ.
- Thời gian chạy trung bình giảm từ **~72.1s → 43.48s → 25.28s** (trung vị **19.74s**), nhanh hơn gần **3×** so với bản hybrid ban đầu.
- **`66.0%`** số đề (`132/200`) được mô hình phân tầng định tuyến về `STOP_FAILS = 4` (thoát trung vị **15.3–17.2s**).

---

## Cấu trúc thư mục chuẩn

```text
├── hybrid.py                      # Bộ điều phối song song A (GPU) + B (CPU C++20)
├── requirements.txt               # Thư viện Python cho A / backend / ML
├── end.bat                        # Tắt backend nhanh trên Windows
├── solver/                        # Phương pháp A: FFT grid nesting trên GPU + adaptive STOP_FAILS
├── ml/                            # Mô hình ML (có trọng số đặc trưng) & mã huấn luyện
│   ├── n_model.json               # Ridge dự đoán r = n / n_max (weighted)
│   ├── ok_model.json              # Logistic dự đoán P(OK | n) (weighted, logloss 0.1146 -> 0.1087)
│   ├── gain_model.json            # Logistic phân tầng xác suất A > B cho STOP_FAILS
│   ├── npred.py / okpred.py / gainpred.py
│   └── data/                      # Nhãn huấn luyện & báo cáo CV
├── ithackathon-2026-nesting/      # Phương pháp B: Động cơ C++20 NFP/LNS/GLS
│   ├── solve.py                   # CLI B (hỗ trợ --floor & chống ghi đè mtime)
│   ├── cpp/                       # Mã nguồn C++20 + Clipper
│   ├── nesting/                   # Geometry, pair prenest, search (bidirectional floor), checker
│   ├── scripts/                   # build_cpp.py, train_ml.py, generate_synthetic_circles.py
│   └── tests/                     # test_basic.py, test_cpp_gls.py
├── backend/                       # FastAPI SSE backend (tự động cấp phát luồng CPU/GPU)
├── app/                           # Giao diện React/Vite/Tauri
├── scripts/
│   ├── eval_hybrid.py             # Đánh giá hàng loạt (in-process GPU, checkpoint JSONL)
│   └── analyze_and_train_gain.py  # Phân tích đặc trưng đề tăng bộ & huấn luyện mô hình có trọng số
├── results/                       # Kết quả tổng hợp JSON (exp1 20 đề, gain analysis, eval 200 đề)
└── docs/
    └── REPORT_HYBRID.md           # Báo cáo kỹ thuật & phân tích thực nghiệm đầy đủ
```

---

## Cài đặt nhanh

### 1. Dữ liệu train (không lưu trong git)

```bash
git clone https://github.com/miqua2308/ITHackathon.git
```

Đảm bảo có thư mục `ITHackathon/train/set_000000.json ... set_000999.json`.

### 2. Môi trường Python cho A (GPU CUDA) & backend

```bash
python -m pip install -r requirements.txt
# Nếu máy có GPU NVIDIA trên Windows, cài bản PyTorch CUDA:
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Biên dịch động cơ C++20 cho phương pháp B

```bash
cd ithackathon-2026-nesting
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/build_cpp.py
cd ..
```

*(Nếu dùng 1 `.venv` chung có đủ thư viện cho cả A và B, `hybrid.py` tự ưu tiên `.venv` ở thư mục gốc.)*

### 4. Build giao diện (tùy chọn)

```bash
cd app
npm install
npm run web:build
cd ..
```

---

## Cách sử dụng

### Chạy dòng lệnh (Hybrid)

```bash
# Mặc định: tự phát hiện CUDA, tự cấp luồng CPU cho B, bật adaptive STOP_FAILS
python hybrid.py ITHackathon/train/set_000000.json out.json --time 120

# Xuất piece_id kiểu demo (A1, A2, B1...) để nạp lên web demo BTC
python hybrid.py ITHackathon/train/set_000000.json out.json --time 120 --demo-ids

# Chỉ chạy phương pháp B (C++20 CPU)
python hybrid.py ITHackathon/train/set_000000.json out.json --time 120 --no-a
```

### Chạy giao diện Web / Backend

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Mở **http://127.0.0.1:8765** (tắt bằng `Ctrl+C` hoặc `end.bat`).

### Chạy đánh giá hàng loạt (Resumable Checkpoint)

```bash
python scripts/eval_hybrid.py \
  --indices-file results/eval200_indices.json \
  --count 200 --time 60 --workers 10 \
  --adaptive 1 --low-sf 4 --mid-sf 15 --high-sf 22 \
  --in-process-a \
  --ckpt results/hybrid_200.ckpt.jsonl \
  --out results/hybrid_200_summary.json
```

### Chạy unit tests (phương pháp B)

```bash
python ithackathon-2026-nesting/tests/test_basic.py
python ithackathon-2026-nesting/tests/test_cpp_gls.py
```

---

## Khai báo mã nguồn mở, thư viện & công cụ AI

- **Mã nguồn:** Nhóm JoinForFood phát triển và hợp nhất phương pháp A (`solver/`, `ml/`), phương pháp B (`ithackathon-2026-nesting/`), điều phối song song (`hybrid.py`), backend (`backend/`) và giao diện (`app/`).
- **Công cụ AI:** Gemini và Claude Code hỗ trợ tái cấu trúc mã nguồn, thiết kế script thực nghiệm và soạn tài liệu; toàn bộ kết quả đều được kiểm chứng bằng `nesting.checker`.
- **Thư viện chính:** NumPy, PyTorch, Shapely, scikit-learn, Uvicorn, Pydantic (BSD-3-Clause); OpenCV (Apache-2.0); Pillow (MIT-CMU); FastAPI, pyclipper, React, Vite, ziglang (MIT); Clipper 1 (BSL-1.0); TypeScript (Apache-2.0); Tauri (MIT/Apache-2.0).
