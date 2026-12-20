# Báo cáo kỹ thuật: Tối ưu hóa hệ thống xếp rập kết hợp (Hybrid) & phân tầng `STOP_FAILS` bằng ML

## 1. Các lỗi & điểm nghẽn đã khắc phục trong kiến trúc Hybrid

Sau khi rà soát `KietAnhCS/hkt-2026` (commit `8519073`) và hợp nhất với động cơ C++20 NFP/LNS/GLS (`ithackathon-2026-nesting/`), hệ thống được thiết kế lại với 6 cải tiến cốt lõi:

1. **Sửa lỗi đo `t_B` theo `os.path.getmtime` (`hybrid.py`, `ithackathon-2026-nesting/solve.py`):**
   - Trước đây `solve.py` ghi đè file kết quả ở cuối hàm dù `best_k` không tăng, khiến `hybrid.py` cập nhật nhầm `last["B"]` lên cuối giờ (mất lợi thế phụ thời gian và làm sai luật dừng chờ B).
   - **Khắc phục:** `solve.py` dùng biến `saved_k` chỉ ghi atomic khi `n > saved_k["k"]` (hoặc file chưa tồn tại); `hybrid.py` tách riêng `seen_mtime` và `best_t`, chỉ cập nhật `best_t[k]` khi số bộ hợp lệ `n` thực sự tăng.
2. **Dừng tức thì khi đạt trần lý thuyết `n_max` (`hybrid.py`):**
   - Ngay khi `max(n_A, n_B) >= n_max` (`area_bound`), dừng ngay lập tức cả hai bộ giải thay vì chờ bên kia chạy hết giờ.
3. **Chia sẻ sàn hai chiều tách biệt & chống tự vọng âm (`hybrid.py`, `nesting/search.py`, `solver/strategy.py`):**
   - Tách 2 file sàn nguyên tử riêng biệt: `floor_from_B.txt` (B → A) và `floor_from_A.txt` (A → B) để không bên nào tự đọc lại điểm của chính mình.
   - Khi `A` vượt trước (`n_A > n_B`), `B` lập tức bỏ qua các mốc `<= n_A` ở cả Stage 1 và Stage 2 để tập trung tìm `n_A + 1`.
   - Khi chạy hybrid, `A` bỏ qua bước `block_tiling` (~2.5–4.0s) vì C++ `B` đã hoàn tất `block_tiling` trong `~0.15–0.65s`.
4. **Kiểm tra nghiệm trực tiếp trong tiến trình (`in-process`):**
   - Thay lệnh gọi subprocess `python -m nesting.checker` (`~0.8–1.2s/lần`) bằng gọi trực tiếp `nesting.checker.check_solution` với `instance` đã nạp sẵn (`~15 ms/lần`).
5. **Tự động phát hiện CUDA & tối ưu số luồng CPU cho B:**
   - Khi có GPU CUDA, tự cấp `workers = max(4, min(12, cpu_count - 2))` (`10` luồng trên máy 8C/16T) cho C++ `B` thay vì hardcode `4` luồng.
   - Nếu máy không có CUDA, tự động tắt `A` và dồn CPU cho `B`.
6. **Chế độ `in_process_a=True` & giới hạn thời gian chờ im lặng sau khi A xong:**
   - Nạp PyTorch/CUDA **1 lần duy nhất** (~1.6–2.0s) trong `scripts/eval_hybrid.py` thay vì tốn `~3.2s/đề`.
   - Giới hạn thời gian chờ im lặng của `B` sau khi `A` kết thúc ở `min(10.0, max(STOP2_FLOOR * time_limit, lb))` để tránh treo thừa `12–25s`.

Ngoài ra, hỗ trợ xuất ID kiểu demo (`A1, A2, B1...`) khi dùng `--demo-ids` ngay cả khi `A` là bên thắng.

---

## 2. Thí nghiệm 1: 20 đề ngẫu nhiên (`sum(UB) = 503` bộ, `STOP_FAILS = 20`)

Cấu hình: `time=75s`, `workers=10`, `STOP_FAILS=20` cố định, `ADAPTIVE_STOP=0`, `in_process_a=True`, không trùng với `ml/data/labels.jsonl` (257 đề).

| Chỉ số | Giá trị |
|---|---|
| Số đề hợp lệ (`nesting.checker`) | **20 / 20 (`100%`)** |
| Tổng bộ đạt / Tổng UB | **418 / 503 (`83.10%`)** |
| So sánh trong chế độ sàn hai chiều | **`A > B`: 11/20** (+15 bộ) · **`B > A`: 7/20** (+8 bộ) · **Hòa: 2/20** |
| Thời gian wall trung bình / trung vị | **43.48s / 41.11s** (giảm ~40% so với ~72.1s cũ) |
| Thời gian đạt nghiệm thắng trung bình | **8.88s** (`t_B=6.45s`, `t_A=7.90s`) |

Các đề `A > B` trong Thí nghiệm 1: `set_000052` (14 vs 13), `set_000078` (25 vs 24), `set_000157` (11 vs 10), `set_000166` (29 vs 27), `set_000174` (19 vs 18), `set_000228` (24 vs 23), `set_000281` (13 vs 12), `set_000422` (13 vs 12), `set_000450` (30 vs 29, `t_A=46.63s`), `set_000736` (25 vs 21), `set_000858` (29 vs 28).

> **Lưu ý về chia sẻ sàn hai chiều:** Khi `A` đạt kỷ lục sớm hơn (ví dụ `set_000736: A=25@7.27s`), `B` được truyền `floor_from_A = 25` nên lập tức bỏ qua `22–25` để đi tìm `26`. Do đó chênh lệch `n_A - n_B` phản ánh cả việc `A` đạt nghiệm trước lẫn trần cuối cùng cao hơn.

---

## 3. Phân tích đặc trưng của các đề thực sự tăng bộ (`119` đề, `23` đề `A > B`)

Kết hợp 20 đề Thí nghiệm 1 và 99 đề duy nhất từ telemetry `ab/final30_v2/results.json` (tổng **119 đề**, **23 đề `A > B` = `19.3%`**). Bảng top đặc trưng phân biệt theo `|Cohen's d|`:

| Đặc trưng | TB nhóm tăng bộ (`A > B`) | TB nhóm không tăng | `Cohen's d` | Tương quan `r` | Ý nghĩa vật lý |
|---|---:|---:|---:|---:|---|
| `r_gap` (`r_hat - r_B`) | **+0.02878** | -0.00526 | **+1.208** | +0.433 | `B` còn thấp hơn dự đoán ML → còn dư địa rõ rệt |
| `r_target` (`(n_B+1)/n_max`) | **0.83399** | 0.88233 | **-1.180** | -0.425 | Mốc kế tiếp chưa sát trần đóng gói |
| `p_ok_next` | **0.24234** | 0.07528 | **+1.072** | +0.393 | `ok_model` đánh giá khả năng xếp thêm bộ cao hơn >3× |
| `r_floor` (`n_B/n_max`) | **0.78703** | 0.82672 | **-1.006** | -0.372 | `B` đang ở mức lấp đầy vừa phải |
| `headroom` (`1 - r_floor`) | **0.21297** | 0.17328 | **+1.006** | +0.372 | Khoảng trống lý thuyết còn lớn |
| `aspect_w` | **2.79034** | 3.17956 | **-0.545** | -0.212 | Mảnh vuông/gọn hơn (FFT xoay lưới phát huy mạnh) |
| `set_frac` | **0.04595** | 0.05357 | **-0.347** | -0.137 | Bộ nhỏ hơn → nhiều bộ hơn (`n_max` cao hơn) |
| `n_max` | **24.565** | 21.542 | **+0.333** | +0.132 | Đề có `UB` cao dễ nhét thêm +1 bộ |
| `conv_w` | **0.88612** | 0.89240 | **-0.302** | -0.119 | Độ lồi trung bình thấp hơn (**mảnh lõm hơn**) |
| `long_max_W` | **0.29136** | 0.30167 | **-0.300** | -0.119 | Mảnh dài nhất gọn hơn so với khổ vải |
| `pieces` | **23.609** | 25.771 | **-0.296** | -0.117 | Ít mảnh/bộ hơn |
| `big_frac` | **0.39202** | 0.35744 | **+0.274** | +0.108 | Tỷ trọng **mảnh lớn chiếm ưu thế** cao hơn |

**Phát hiện quan trọng từ phân tích ngưỡng:**
- Trong toàn bộ **23/23** đề `A > B`, **100%** đều có `p_ok_next >= 0.0205`.
- Trong **13/13** đề `A > B` của `ab100` (không có sàn tự vọng), số lần hỏng tối đa cần để `A` tìm thấy `+1` bộ là **`14` lần** (trung vị `9` lần).

---

## 4. Huấn luyện mô hình ML có trọng số đặc trưng & bộ điều khiển phân tầng

Để chống rò rỉ dữ liệu hoàn toàn, toàn bộ **200 đề kiểm thử của Thí nghiệm 2** (`results/eval200_indices.json`) được khóa trước và loại khỏi: `ml/data/labels.jsonl` (0 trùng), `Exp 1` (0 trùng), và 30 đề trùng trong `ab100` (đều bị loại khỏi tập huấn luyện `gain_model.json`).

### 4.1. Đánh giá chéo (5-fold CV) sau khi tăng trọng số nhóm đề đặc trưng tăng bộ (`w ∈ [1.03, 3.41]`)

| Mô hình | Chỉ số | Trước (unweighted) | Sau (feature-weighted) |
|---|---|---:|---:|
| `ml/n_model.json` (257 đề, Ridge) | `MAE` / `within1` / `bias` | `0.3930` / `96.11%` / `+0.0195` | `0.4125` / **`96.11%`** / `+0.0233` |
| `ml/ok_model.json` (4,204 lượt thử, Logistic) | `logloss` / `accuracy` | `0.1146` / `96.10%` | **`0.1087`** (**-5.1%**) / `96.03%` |
| `ml/gain_model.json` (89 đề non-leak, Logistic cân bằng lớp) | `OOF recall(High+Mid)` / `nongain→Low` | — | **`100.0%`** / `55.6%` |

### 4.2. Luật phân tầng `STOP_FAILS` động trong `solver/strategy.py`

1. **Chặn trần vật lý (`low_ceil`):** nếu `p_ok < 0.020` → **`STOP_FAILS = 4`**.
2. **Khi `A` đang dẫn trước `B` (`best_n > other >= 1`):** tránh đốt thời gian vô ích ở mốc `n_A + 1`:
   - `p_ok >= 0.20` → `lead_high` (**22** lần)
   - `p_ok >= 0.06` → `lead_mid` (**10** lần)
   - Còn lại → `lead_low` (**4** lần)
3. **Khi `B` dẫn hoặc hòa (`other >= best_n`):** xét `p_ok` và `p_gain` (`t_mid=0.310, t_hi=0.495`):
   - `p_ok >= 0.25` → `high_ok25` (**25** lần)
   - `p_ok >= 0.15` hoặc `p_gain >= 0.495` → `high` (**22** lần)
   - `p_ok >= 0.05` hoặc `p_gain >= 0.310` → `mid` (**15** lần — phủ kín max 14 lần hỏng của `ab100`)
   - Còn lại → `low` (**4** lần)

---

## 5. Thí nghiệm 2: 200 đề Hold-out độc lập (`sum(UB) = 4,515` bộ)

Cấu hình: `time=60s`, `workers=10`, `ADAPTIVE_STOP=1` (`low=4, mid=15, high=22`), `in_process_a=True`, RTX 4060 Laptop GPU + 10 luồng CPU.

### 5.1. Tổng hợp kết quả

| Chỉ số | Kết quả |
|---|---|
| Hợp lệ (`nesting.checker`) | **200 / 200 (`100.0%`)** |
| Tổng bộ đạt / Tổng UB | **3,747 / 4,515 (`82.99%`)** |
| Tổng bộ của A / B (chế độ phối hợp) | `3,642` (`80.66%`) / `3,596` (`79.65%`) |
| Lợi thế Hybrid so với B / A | **`+151` bộ** so với B · **`+105` bộ** so với A |
| Tỷ số thắng | **`A > B`: 103** · **`B > A`: 51** · **Hòa: 46** |
| Thời gian wall trung bình / trung vị | **`25.28s` / `19.74s`** (tổng `5,056.9s` ≈ 84 phút) |
| Thời gian đạt nghiệm thắng trung bình | **`7.55s`** (`t_A=6.27s`, `t_B=7.98s`) |

### 5.2. Phân bố thời gian theo từng tầng `STOP_FAILS` cuối cùng

| Tầng cuối (`a_meta.tier`) | Số đề | Tỷ trọng | Wall mean | Wall median | `A > B` | `B > A` |
|---|---:|---:|---:|---:|---:|---:|
| `low_ceil` (`4`) | 105 | 52.5% | **17.50s** | **15.33s** | 58 | 29 |
| `lead_low` (`4`) | 21 | 10.5% | **17.78s** | **15.61s** | 19 | 2 |
| `low` (`4`) | 6 | 3.0% | **18.06s** | **17.22s** | 0 | 4 |
| `lead_mid` (`10`) | 18 | 9.0% | 28.17s | 26.45s | 18 | 0 |
| `mid` (`15`) | 18 | 9.0% | 38.99s | 44.91s | 0 | 7 |
| `high` (`22`) | 13 | 6.5% | 46.77s | 49.52s | 0 | 8 |
| `high_ok25` (`25`) | 11 | 5.5% | 47.78s | 49.71s | 0 | 1 |
| `lead_high` (`22`) | 8 | 4.0% | 49.37s | 51.11s | 8 | 0 |

*Ghi chú diễn giải:* `a_meta.tier` ghi nhận **tầng ở lần thử cuối cùng trước khi `A` dừng**. Do đó những đề mà `A` thắng `B` ở tầng `mid`/`high` sẽ chuyển sang mốc `n_A + 1` và kết thúc ở tầng `lead_low` / `lead_mid` / `lead_high` / `low_ceil`. Nhóm **`STOP_FAILS = 4` (`low_ceil`, `lead_low`, `low`) chiếm `132/200` (`66.0%`)** số đề với thời gian trung vị chỉ **`~15.5s`**, giúp kéo thời gian chạy trung bình từ `~72.1s` (Hybrid cũ) và `43.48s` (`STOP_FAILS=20` cố định) xuống **`25.28s`** mà vẫn giữ vững **`82.99%` UB** với **`200/200` nghiệm hợp lệ**.
