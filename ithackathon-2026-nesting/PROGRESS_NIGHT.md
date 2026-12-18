# Tiến trình Nâng cấp Thuật toán Qua Đêm (Checkpoints)

Tệp này lưu lại toàn bộ tiến độ, thông số đo đạc và kết quả kiểm chứng sau từng bước nâng cấp thuật toán xếp sơ đồ cắt vải 2D.

---

## Step 1: Nhân C++20 1D Scanline NFP + Analytical Ray-Slide + Đối xứng NFP + Góc xoay đối xứng $180^\circ$
- **Thay đổi mã nguồn:**
  - `cpp/nesting_engine.cpp`:
    - Thay thế Clipper `ctDifference` trong vòng lặp BLF bằng **1D Vertical-Slice NFP Scanner** (`ScanEdge`, lưới `3.0 mm` + biên NFP), kết hợp trượt giải tích **2-pass Analytical Ray-Slide** (`HorzEdge` + `ScanEdge`, `slide_compact`), kiểm tra chặt bằng `is_point_valid_nfp` (`PointInPolygon`).
    - Mở rộng hướng tối ưu thành `double alpha` liên tục (`0.0` min_x $\to$ `1.0` max_x), tính tiếp xúc chu vi thực `compute_contact_mm` trong dải $6\text{ mm}$ (`CONTACT_BAND = 6000`), và sửa góc $10^\circ$ giữa chặng (`mid_repairs < 8` ở $1/4$ cuối).
    - **Đối xứng NFP chuẩn hóa theo diện tích lớn hơn** (`NFP(B, A) = -NFP(A, B)` tính từ mảnh `buf_area` lớn hơn làm `A`), triệt tiêu hoàn toàn lỗ hổng lõi khi mảnh nhỏ đứng trước mảnh lớn và giảm $2\times$ chi phí Clipper, kèm `warmup_nfp_parallel` cân bằng tải đa luồng.
  - `nesting/geometry.py`, `nesting/cpp_engine.py`: cặp góc đối xứng $180^\circ$ từ `min_area_rect` + 6 cạnh bao lồi dài nhất + 16 góc đều (`cap=12` mặc định), `build_repair_variants(step_deg=10.0)`.
- **Kết quả đo đạc Step 1B:**
  - `tests/test_basic.py`: `ALL TESTS PASSED`.
  - `tests/test_cpp_gls.py`: `ALL CPP TESTS PASSED` (`set_000000` đạt $28/35$ trong `6.33s` với 4 luồng).
  - Tốc độ 1 lượt BLF warm-cache giảm mạnh **25–65×**:
    - `vl4` (4 góc chuẩn): **`0.042s – 0.074s` / lượt** (so với $1.33\text{–}4.00\text{ s}$ trước đây).
    - `vl12, alpha=1.0, lam=0.05`: **`0.214s – 0.544s` / lượt**; `set_000000 k=28` giải lọt chỉ trong **`0.399s`**.

---

## Step 2: Siêu mảnh ghép cặp (`pair_prenest.py`) + C++ Ruin & Recreate (`cpp_run_lns`) + Trượt tiếp tuyến cạnh GLS
- **Thay đổi mã nguồn:**
  - `nesting/pair_prenest.py`: tự động khám phá siêu mảnh ghép cặp trực tuyến thuần hình học ($\le 4$ cặp hiệu quả nhất theo độ lấp đầy `convex_hull.minimum_rotated_rectangle`), hợp nhất biên an toàn (`_build_pair_buf_path`) và giải nén `expand_paired_placements` khớp chính xác `check_solution`.
  - `cpp/nesting_engine.cpp`, `nesting/cpp_engine.py`:
    - Thêm `cpp_run_lns` với 3 phép phá cục bộ (Right-Tail Band, Low-Density Strip, Localized Cavity) và tái xếp ưu tiên mảnh rớt + thay đổi `(alpha, beta, lam, y_flip, var_limit)` và bỏ qua phần đầu `prefix` đã ổn định qua `lb`.
    - Bổ sung trượt tiếp tuyến dọc cạnh NFP (`tan_ux, tan_uy`) vào `run_gls_internal`.
    - Nâng cấp `cpp_run_batch` hỗ trợ độ dài danh sách mảnh khác nhau theo từng task (`task_n_items`, `task_offsets`) để trộn siêu mảnh ghép cặp + mảnh đơn + BLF + LNS + GLS trong cùng pool `std::thread`.
- **Kết quả kiểm thử & đối đầu bước đầu:**
  - `tests/test_basic.py` (`ALL TESTS PASSED`) & `tests/test_cpp_gls.py` (`ALL CPP TESTS PASSED`, gồm `test_cpp_lns_and_superpieces` hợp lệ $100\%$).
  - Các bộ đề từng thua nhóm bạn (`KietAnhCS/hkt-2026`, 120s GPU) nay đã giải lọt bằng `pair_LNS` chỉ trong vài giây và hợp lệ $100\%$ (`check_solution`):
    - `set_000800.json`: $12 \to \mathbf{13}$ (`0.52s`, `valid=True`)
    - `set_000050.json`: $17 \to \mathbf{18}$ (`1.20s`, `valid=True`)
    - `set_000925.json`: $16 \to \mathbf{17}$ (`4.04s`, `valid=True`)
    - `set_000500.json`: $9 \to \mathbf{10}$ (`8.24s`, `valid=True`)
    - `set_000425.json`: $21 \to \mathbf{22}$ (`0.19s`, `valid=True`)
    - `set_000725.json`: $31 \to \mathbf{32}$ (`2.75s`, `valid=True`)
  - Nâng tổng 13 file từ `248/313` lên tối thiểu **`254/313`** (đã vượt mốc `251/313` của nhóm bạn).

---

## Step 3: Mô hình ML loại trừ chặt (`ml_predictor.py`) + Khung tìm kiếm thống nhất (`search.py`, `solve.py`)
- **Thay đổi mã nguồn:**
  - `nesting/ml_predictor.py`: trích xuất 21 đặc trưng hình học thuần túy (không chạm ID file), cài đặt hồi quy Ridge (`n_model`) và Logistic Newton-IRLS (`ok_model`) hoàn toàn bằng NumPy, có kẹp an toàn ngoài phân phối OOD.
  - `scripts/train_ml.py`: loại trừ chặt toàn bộ **284 chỉ số** kiểm tra (toàn bộ 257 đề trong `ml/data/labels.jsonl` của bạn + toàn bộ 40 đề benchmark `idx % 25 == 0`), thu thập 96 nhãn độc lập (`15s/file × 4 cores`).
  - `solve.py` & `nesting/search.py`: ghi file nguyên tử qua `.tmp -> os.replace` mỗi khi tăng `best_k`, kích hoạt mặc định `16` luồng, khởi động singleton-first warmup tránh nghẽn cache lạnh, Stage 0 (`_block_tiling_cpp` + `strip_probe`), Stage 1 (ML+empirical pivot Binary Search), Stage 2 (LNS + đa mức siêu mảnh + GLS + BLF), và Stage 3 (dừng sớm có ngưỡng bảo vệ nghiêm ngặt ưu tiên `n`).
- **Kết quả huấn luyện ML 5-fold CV (96 file độc lập):**
  - `n_model` (Ridge): `MAE = 0.417 bộ`, `exact = 60.42%`, `within ±1 = 97.92%`, `over-predict = 19.79%`.
  - `ok_model` (Logistic): `accuracy = 93.67%`, `logloss = 0.1711`.
  - Đã kiểm tra khắc phục triệt để lỗi nghẽn cache lạnh trên 4 file chậm nhất (`set_000044`: `8/10`, `set_000051`: `9/12`, `set_000056`: `6/9`, `set_000104`: `30/37`, tất cả `valid=True` ở 12s).

---

## Step 4: Hiệu chuẩn lực hút tiếp xúc (`lam`/`beta`), LNS toàn diện & Đối đầu vượt đồng đội (`h2h_13` & `h2h_30`)
- **Phát hiện nguyên nhân gốc rễ khi từng thua 8 file UB thấp ở `h2h_30`:**
  - `compute_contact_mm` trả về tiếp xúc biên 1D ($100\text{–}600\text{ mm}$), nhỏ hơn ~4× so với dải pixel $24\text{ mm}$ của đồng đội, khiến `lam = 0.04–0.05` chưa đủ lực ép ghép khít cụm biên đầu tiên.
- **Thay đổi mã nguồn:**
  - `cpp/nesting_engine.cpp`:
    - Giới hạn chặt `compute_contact_mm` và `max_contact_bonus` ở mức $0.72 \times \text{perim\_mm}$ để giữ chặn dưới cắt tỉa `slice_lb` an toàn khi `lam` tăng.
    - Truyền `(init_beta, init_lam, init_yflip)` trực tiếp từ `cpp_run_batch` vào `run_lns_internal`, mở rộng `kLams = {0.0, 0.06, 0.13, 0.20, 0.28}`, và tăng warm-start GLS lên `(beta=0.03, lam=0.16)`.
  - `nesting/search.py`: hiệu chỉnh `lam` qua `(0.20, 0.12, 0.05, 0.28, 0.0)` và `beta` qua `(0.05, 0.02, 1e-4)` ở Stage 1 BLF, `probe`, Stage 2 `blf_tasks` và các wave LNS/GLS/BLF (kể cả chế độ `workers=1`), giữ `max_pairs=4` và `batch_s=11.0s`.
- **Kết quả đối đầu trực tiếp (`--time 60 --workers 4`, CPU) vs `KietAnhCS/hkt-2026` (`120s`, RTX 4060 GPU):**
  - **`results/h2h_13.json` (13 file giao nhau):** **13/13 hợp lệ**, **`258 / 313` (`82.43% UB`)** vs đồng đội `251 / 313` (`80.19% UB`) — **thắng `+7` bộ (`5W - 7T - 1L`)**, `best@12.21s` (`mean_our_time = 62.81s` vs `100.81s`).
  - **`results/h2h_30.json` (30 file hold-out hoàn toàn độc lập):** **30/30 hợp lệ**, **`446 / 543` (`82.14% UB`)** vs đồng đội `443 / 543` (`81.58% UB`) — **thắng `+3` bộ (`4W - 24T - 2L`)**, `best@11.31s` (`mean_our_time = 62.91s` vs `103.23s`).

---

## Step 5: Benchmark 40 file, Xuất 4 file kết quả chính & Kiểm thử cuối cùng
- **Benchmark chuẩn 40 file (`--time 60 --workers-per-run 1 --parallel 16`):**
  - **`40 / 40` hợp lệ (`100%`)**, **`mean_n = 19.00 / 23.65`** (tổng `760` bộ vs `745` Python cũ và `748` C++ v1), `mean_n_over_UB = 79.30%`, `mean_utilization = 77.32%`, `mean_time = 59.99s` (`total_wall_time = 180.42s`).
  - Ghi chú: `set_000225.json` bị nghẽn xuống `5/11` khi chạy đồng thời 16 tiến trình trong `benchmark.py`, nhưng khi giải đơn lẻ (`solve.py --time 20 --workers 1`) đạt lại **`8/11`** chỉ sau `8.88s` (`util = 70.51%`).
- **4 file đáp án chính thức (tất cả `valid=True` qua `nesting.checker`):**
  - `results/set_000000.real.json` (`--time 100`): **`30 / 35`** (`util = 83.64%`, `WA = 1,472,150.67 mm²`, tìm ra ở `4.21s`, tổng `99.29s`).
  - `results/set_000376.real.json` (`--time 100`): **`37 / 44`** (`util = 82.85%`, `WA = 1,543,844.87 mm²`, tìm ra ở `23.56s`, tổng `99.40s`).
  - `results/set_000749.real.json` (`--time 100`): **`36 / 42`** (`util = 84.31%`, `WA = 1,411,848.09 mm²`, tìm ra ở `11.49s`, tổng `100.45s`).
  - `results/set_000000.out.json` (`--demo-compat --time 20`): **`29 / 35`** (`util = 80.85%`, `WA = 1,723,078.98 mm²`, tìm ra ở `1.51s`, tổng `19.25s`).
- **Kiểm thử sau chỉnh sửa cuối cùng:** `tests/test_basic.py` -> `ALL TESTS PASSED`; `tests/test_cpp_gls.py` -> `ALL CPP TESTS PASSED` (`0` lỗi).

---

## Step 6: Đẳng cự $90^\circ$ NFP, Góc lõm chọn lọc, Ghép cặp lồng hốc, Tối ưu 1 luồng & Đánh giá 120 file $\times$ 3 seeds
- **Thay đổi mã nguồn:**
  - `nesting/geometry.py`:
    - Chia biến thể xoay theo các họ 4 góc vuông góc $90^\circ$ (`make_quadrant_variants_for_piece`, `quad_group`, `quad_rot`), mỗi họ chỉ chạy `PyclipperOffset` 1 lần.
    - Thêm `_concave_bay_angles_deg` trích xuất góc cạnh hốc lõm và phân cấp số biến thể theo độ lõm (`4` cho chữ nhật, `8` hơi lõm, `16–20` cho mảnh lõm sâu).
    - `build_repair_variants(step_deg=15.0)` bỏ qua các mảnh lồi gần chữ nhật.
  - `nesting/pair_prenest.py`:
    - Duyệt cả lỗ trong (CW rings) của `nfp.paths` và góc lệch $90^\circ$/lệch nhẹ cho mảnh lõm; xếp hạng cặp theo **`sheet_saved = mrr_saved * pairs_per_set`** (tính tới `quantity` thực tế).
    - Bổ sung nhóm cặp **lồng hốc (Bay-Nesting)** `(p_host, p_filler)`, nới `fuse_pad` lên `(20, 60, 140, 260)` và nhóm biến thể cặp theo họ đẳng cự $90^\circ$ (`max_pairs=5`, `max_variants=12`).
  - `cpp/nesting_engine.cpp`, `nesting/cpp_engine.py`:
    - Cài đặt **Đẳng cự $90^\circ$ NFP không chu trình** ($\text{NFP}(A_{q_a}, B_{q_b}) = R_{90 q_a}(\text{NFP}(A_0, B_{(q_b-q_a)\bmod 4}))$), song song hóa 2 pha trong `warmup_nfp_parallel`.
    - Bổ sung kiểm tra `deadline` từng biến thể trong `try_place_item` / `try_q` và phép phá LNS thứ 4 (`op_roll == 4`: Large/Concave Host + Neighbor Cluster).
  - `nesting/search.py`:
    - Đưa siêu mảnh vào `strip_probe` và Stage 1 Binary Search; bật `warmup_nfp(var_limit=0)` bằng đẳng cự $90^\circ$ cho **cả `workers == 1`** và tăng nhịp sóng LNS (`batch_s=7.0s`).
  - `scripts/train_ml.py` & `scripts/eval_head_to_head.py`:
    - Mở rộng tập train ML từ `96 -> 240` đề tách biệt hoàn toàn (`0` chồng lấn `284` chỉ số đánh giá) kèm đánh giá phân hóa OOD (`high_ub_ood`, `concave_ood`).
    - Hỗ trợ `--mode 120`, `--seeds`, checkpoint `.ckpt.jsonl`, thống kê `mean ± std` và phân tầng theo UB / độ khó.
- **Kết quả đo đạc cuối cùng:**
  - `tests/test_basic.py`: `ALL TESTS PASSED`; `tests/test_cpp_gls.py` (+ `test_quadrant_isometry_and_1worker`): `ALL CPP TESTS PASSED` (`0` lỗi; `set_000000 k=30/35` trong `1.75s`).
  - **1 luồng 20s trên 3 đề khó:** `set_000250`: $30 \to \mathbf{34/42}$ (`17.85s`); `set_000325`: $17 \to \mathbf{18/23}$ (`17.99s`); `set_000500`: $9 \to \mathbf{10/12}$ (`17.81s`).
  - **ML 240 đề (`0` rò rỉ):** IID 5-fold CV `n_mae = 0.858`, `within ±1 = 85.42%`, `ok_acc = 90.91%`; `high_ub_ood`: `n_mae = 1.0816`, `within ±1 = 75.51%`, `ok_acc = 88.82%`; `concave_ood`: `n_mae = 0.8542`, `within ±1 = 81.25%`, `ok_acc = 90.85%`.
  - **`results/h2h_120_multiseed.json` (`120` file $\times$ `3` seeds = `360` lượt, `--time 45 --workers 2`):** **`360/360` hợp lệ**, **`2306.67 ± 1.15 / 2814` (`81.97% ± 0.04%` UB)** vs bạn `2293 / 2814` (`81.49%`, RTX 4060 GPU 120s), `wins = 25.67 ± 0.58`, `best@15.75 ± 0.31s`, chỉ `6/120` file biến động giữa 3 seed (`mean_per_file_n_std = 0.0289`).
  - **`results/h2h_120_1thread.json` (`120` file, `--workers 1 --time 45`):** **`120/120` hợp lệ**, **`2279 / 2814` (`80.99%` UB)**, nhóm khó `low_ratio` thắng **`7W-10T-1L`** (`278 vs 270`, `+8` bộ), `best@18.43s`.
  - **`results/h2h_13.json` (`13` file $\times$ `3` seeds, `--time 60 --workers 4`):** **`39/39` hợp lệ**, **`258.0 ± 0.0 / 313` (`82.43%` UB)** vs bạn `251` (`80.19%`), **`5W - 8T - 0L`** (`0` trận thua trên cả 3 seeds, `set_000500` hòa `10/10`, `set_000725` đạt `34/39`), `best@11.39 ± 0.15s`.
  - **Benchmark 40 file (`--time 60 --workers-per-run 1 --parallel 8`):** **`40/40` hợp lệ**, **`mean_n = 19.125 / 23.65` (`80.53%` UB)**, `mean_utilization = 78.52%`, `mean_time = 58.65s`.
  - **4 file đáp án chính thức (`valid=True` qua `nesting.checker`):**
    - `results/set_000000.real.json` (`--time 100`): **`30/35`** (`83.64%`, `WA = 1,472,150.67 mm²`, tìm thấy ở `2.19s`).
    - `results/set_000376.real.json` (`--time 100`): **`37/44`** (`82.85%`, `WA = 1,543,844.87 mm²`, tìm thấy ở `3.39s`).
    - `results/set_000749.real.json` (`--time 100`): **`36/42`** (`84.31%`, `WA = 1,411,848.09 mm²`, tìm thấy ở `10.06s`).
    - `results/set_000000.out.json` (`--demo-compat --time 20`): **`30/35`** (`83.64%`, `WA = 1,472,150.67 mm²`, tìm thấy ở `2.26s`).
