# Báo cáo Giải pháp IT Hackathon 2026: Bài toán Xếp Sơ đồ Cắt Vải 2D

## 1. Tóm tắt bài toán và những nhận xét cốt lõi

Bài toán yêu cầu xếp nhiều bộ rập hoàn chỉnh nhất ($n$ bộ) gồm các đa giác đơn (có thể lõm, 3–256 đỉnh) và hình tròn lên tấm vải $L \times W = 6000 \times 1500\text{ mm}$, cho phép xoay góc bất kỳ (không lật), mảnh nằm trọn trong $[0, L] \times [0, W]$ (được chạm mép vải), và khoảng cách Euclid giữa hai mảnh bất kỳ phải $\ge g = 1\text{ mm}$ (sai số checker $\varepsilon = 10^{-6}\text{ mm}$), thời gian tối đa $120\text{ giây}$ mỗi bộ test.

**Các nhận xét quan trọng định hình thiết kế:**

1. **Hàm mục tiêu thực chất là số nguyên $n$:** $WA = L \times W - n \times A_{\text{bộ}}$. Hai bố cục cùng $n$ cho $WA$ bằng nhau; thời gian chạy chỉ là tiêu chí phụ khi $WA$ bằng nhau. Vì vậy thuật toán nên nhắm thẳng vào việc **kiểm chứng có xếp vừa $k$ bộ hoàn chỉnh hay không**, tăng dần $k$ tới cận trên $\text{UB} = \lfloor L \cdot W / A_{\text{bộ}} \rfloor$.
2. **Biến đổi khe dao $1\text{ mm}$ thành nới mảnh $0.5\text{ mm}$:** Nếu nới mỗi mảnh ra ngoài thêm $\delta = 0.5 + t + 0.005\text{ mm}$ (với $t = 0.1\text{ mm}$ là sai số đơn giản hóa Douglas–Peucker và $0.005\text{ mm}$ là biên an toàn số nguyên), thì hai mảnh đã nới không giao nhau đảm bảo hai mảnh gốc cách nhau $> 1.01\text{ mm} > 1\text{ mm}$.
3. **Mép vải không cần khe cắt:** Vùng đặt hợp lệ với tấm vải (IFP) được tính trực tiếp trên bao chữ nhật (bounding box) của đa giác gốc đã xoay (chừa biên an toàn $10^{-4}\text{ mm}$), không cộng thêm $0.5\text{ mm}$ để tận dụng sát mép vải.
4. **Hình tròn xử lý bảo toàn (conservative):** Xấp xỉ hình tròn bán kính $r$ bằng đa giác đều $48$ cạnh **ngoại tiếp** ($R_{\text{ngoại}} = r / \cos(\pi/48)$) để tính va chạm/NFP, còn IFP và file JSON kết quả dùng đúng tâm $[c_x, c_y]$ và bán kính $r$.
5. **Xuất tọa độ chính xác:** Tọa độ đỉnh đầu ra được tính trực tiếp từ đa giác đầu vào bằng phép quay chuẩn quanh gốc tọa độ cộng vectơ tịnh tiến $T$ ở độ chính xác `float64`, tránh hoàn toàn sai số tích lũy hay biến dạng hình.

---

## 2. Kiến trúc hệ thống (Python + Nhân C++20 + LNS/GLS + Super-Pieces + ML)

```mermaid
flowchart LR
    A["Đọc JSON đầu vào<br/>(io_utils.py)"] --> B["Biến thể xoay 180° + Bao lồi<br/>&amp; Offset +0.605 mm<br/>(geometry.py)"]
    B --> C["Siêu mảnh ghép cặp hình học<br/>(pair_prenest.py)"]
    C --> D["Nhân C++20 (_nesting_cpp.dll)<br/>1D Scanline NFP + Analytical Slide<br/>LNS Ruin&amp;Recreate + Tangential GLS<br/>(nesting_engine.cpp)"]
    D --> E["ML Pivot &amp; Early-Stop<br/>+ Điều phối Stage 0–3 (16 threads)<br/>(ml_predictor.py, search.py)"]
    E --> F["Kiểm tra vector &amp; Ghi nguyên tử<br/>(checker.py, solve.py)"]
    F --> G["Xuất JSON chuẩn demo (A1, B1...)<br/>&amp; Ảnh SVG/PNG<br/>(visualize.py)"]
```

### Cấu trúc mã nguồn

| Thành phần | Đường dẫn | Vai trò |
|---|---|---|
| Nhân C++20 Engine | [nesting_engine.cpp](cpp/nesting_engine.cpp), [clipper.hpp](cpp/clipper.hpp), [clipper.cpp](cpp/clipper.cpp) | Cache NFP đẳng cự $90^\circ$ + đối xứng diện tích lớn, 1D Scanline BLF + 2-pass Ray-Slide, tiếp xúc `lam`, C++ LNS 4 phép phá (`cpp_run_lns`), Tangential GLS (`cpp_run_gls`) và `cpp_run_batch` |
| Build & Bridge C++ | [build_cpp.py](scripts/build_cpp.py), [cpp_engine.py](nesting/cpp_engine.py) | Biên dịch `_nesting_cpp.dll` qua `ziglang` (`-O3`) và gọi batch độ dài biến đổi qua `ctypes` |
| Siêu mảnh ghép cặp | [pair_prenest.py](nesting/pair_prenest.py) | Tự động phát hiện $\le 5$ cặp mảnh (tự ghép + ghép chéo + lồng hốc concave bay) theo sản lượng thực tế ($\text{gap} \ge 1.005\text{ mm}$), nhóm biến thể đẳng cự $90^\circ$ |
| ML Predictor & Train | [ml_predictor.py](nesting/ml_predictor.py), [train_ml.py](scripts/train_ml.py), [ml_models.json](nesting/ml_models.json) | 21 đặc trưng hình học thuần túy, Ridge `n_model` + Logistic `ok_model` thuần NumPy huấn luyện trên 240 đề độc lập (loại trừ chặt 284 chỉ số) + đánh giá OOD CV |
| Đọc/Ghi JSON | [io_utils.py](nesting/io_utils.py) | Nạp dữ liệu đầu vào và xuất JSON chuẩn demo (`set_id`, `piece_id` `A1, A2...`, `vertices` trên 1 dòng, `float64`) |
| Hình học & Offset | [geometry.py](nesting/geometry.py) | Họ góc đẳng cự $90^\circ$ (`make_quadrant_variants_for_piece`), góc hốc lõm (`_concave_bay_angles_deg`), số góc thích ứng độ lõm ($4 \to 20$), góc sửa $15^\circ$, `--demo-compat` |
| NFP & BLF Python (dự phòng) | [nfp.py](nesting/nfp.py), [placer.py](nesting/placer.py) | Dự phòng khi không có DLL và tái sử dụng cùng quy chuẩn NFP bù lõi 8 đỉnh |
| Điều phối tìm kiếm | [search.py](nesting/search.py) | Warmup đẳng cự, Stage 0 Block Tiling + Strip Probe (kèm cặp), Stage 1 Binary Search + ML Pivot, Stage 2 đa tập cặp + LNS/GLS/BLF (tối ưu cả `workers=1`), Stage 3 dừng sớm an toàn |
| Trình kiểm tra | [checker.py](nesting/checker.py) | Kiểm tra khớp cứng không lật, nằm trong vải và khe dao $\ge 1 - 10^{-6}\text{ mm}$ bằng Shapely `STRtree` |
| Trực quan hóa & CLI | [visualize.py](nesting/visualize.py), [solve.py](solve.py) | Giải bài toán, lưu nguyên tử (`.tmp -> os.replace`) khi có nghiệm tốt hơn, xuất JSON/SVG/PNG |
| Benchmark & Kiểm thử | [benchmark.py](scripts/benchmark.py), [eval_head_to_head.py](scripts/eval_head_to_head.py), [test_basic.py](tests/test_basic.py), [test_cpp_gls.py](tests/test_cpp_gls.py) | Benchmark 40 file, đối đầu 120/30/13 file đa seed (`mean ± std`) & 1 luồng, kiểm thử đơn vị Python + C++ |

---

## 3. Chi tiết các thuật toán và tối ưu hóa đã triển khai

### 3.1. Chuẩn hóa góc xoay và làm tròn an toàn
- Với mỗi loại mảnh đa giác, thuật toán tìm hình chữ nhật bao có diện tích nhỏ nhất (`minimum_rotated_rectangle`) để xác định góc chuẩn sao cho cạnh dài nằm dọc trục $x$ (chiều $6000\text{ mm}$), sau đó tạo $R$ biến thể xoay đều $360^\circ / R$.
- Mọi tính toán Clipper dùng hệ số nhân `SCALE = 1000` ($1\text{ đơn vị} = 0.001\text{ mm}$). Đa giác được đơn giản hóa bảo toàn với $t = 0.1\text{ mm}$ rồi offset bằng `JT_MITER` (`miter_limit = 2.0`, tuyệt đối không dùng `JT_ROUND` vì dây cung tròn cắt vào trong làm mất tính bảo toàn).

### 3.2. Tính No-Fit Polygon (NFP) và khắc phục lỗi lỗ giả
- $\text{NFP}(A, B) = A \oplus (-B)$ biểu diễn tập các điểm dịch $T$ khiến $B + T$ chồng lấn $A$.
- **Lỗi thực tế phát hiện khi profiling:** Khi $A$ rất lớn so với $B$ (ví dụ `piece4` diện tích $37{,}064\text{ mm}^2$ và `piece12` diện tích $685\text{ mm}^2$ trong `set_000749.json`), hàm `pyclipper.MinkowskiSum(negB, A, True)` chỉ quét biên và để lại lỗ trống ở phần lõi. Nếu chỉ union thêm $A + (-B[0])$, tại cấu hình mà 11/12 đỉnh của $B$ nằm trong $A$ còn đúng đỉnh $B[0]$ nhô ra ngoài $0.001\text{ mm}$, kết quả union vẫn sót một khe lỗ giả diện tích $-131.5$ đơn vị ($0.00013\text{ mm}^2$), khiến BLF đặt `piece12` đè lên `piece4`.
- **Cách xử lý triệt để:** Trong [nfp.py](file:///d:/vscode-Python/ithackathon-nesting/nesting/nfp.py), thuật toán union `ms` với $A$ tịnh tiến theo tối đa 8 đỉnh phân bố đều và cực trị ($\min x, \max x, \min y, \max y$) của $-B$. Tất cả đường bao ngoài (CCW) và lỗ lõm thật (CW) được giữ lại và dùng `PFT_NONZERO` nhất quán, giúp các mảnh nhỏ vẫn chui được vào hốc lõm của mảnh lớn mà không bao giờ sinh lỗi chồng lấn.

### 3.3. Bộ xếp BLF với cửa sổ trượt và chặn dưới đơn điệu (`lb`)
- Để tránh lấy hiệu tập hợp với toàn bộ $500\text{–}1000$ mảnh đã đặt, bộ xếp duy trì `lb[variant]` là hoành độ nhỏ nhất còn khả dĩ đặt được biến thể đó (tính chất đơn điệu không giảm vì vùng khả thi chỉ thu hẹp dần).
- Tại mỗi bước, thuật toán chỉ xét cửa sổ $[w_{x0}, w_{x0} + W_{\text{win}}]$ với $W_{\text{win}} = \max(150\text{ mm}, 1.5 \times \text{width})$ và dùng NumPy lọc nhanh theo bbox các mảnh có NFP giao cửa sổ. Nếu hiệu tập hợp rỗng, `lb` được đẩy qua cửa sổ tiếp theo.
- **Sửa lỗi cắt tỉa nhánh (`best_x_cutoff`):** Khi đang thử biến thể thứ hai và nhánh bị cắt sớm do vượt quá hoành độ tốt nhất của biến thể thứ nhất, giá trị `lb` được cập nhật về biên cửa sổ đã kiểm tra thay vì đánh dấu cạn vùng đặt (`ifp_xmax + 1`), giúp các mảnh sau vẫn dùng lại được biến thể đó.

### 3.4. Chiến lược tìm kiếm $k$, Priority Boosting và Repair $15^\circ$
- **Phase A (Binary Search):** Bắt đầu tại $k = \text{round}(0.82 \times \text{UB})$ để nhanh chóng khóa được ngưỡng $n$ hợp lệ chỉ sau $4\text{–}6$ lượt thử (mất vài giây).
- **Phase B (Cải thiện $k_{\text{best}} + 1$):** Chạy song song trên các worker (`ProcessPoolExecutor`). 8 lượt đầu thử tổ hợp cố định gồm sắp xếp theo diện tích giảm dần (`area`), chiều dài (`length`), nhiễu diện tích (`area_noise`), đổi hướng mục tiêu `left`/`right` và $R \in \{4, 8\}$; từ lượt thứ 8 trở đi tăng dần độ nhiễu $\sigma$ từ $0.15$ lên $0.45$ để tránh lặp cấu hình.
- **Priority Boosting:** Mỗi loại mảnh bị rớt ở lượt thất bại được nhân trọng số ưu tiên $\times 1.5$ để đẩy lên xếp trước ở lượt sau.
- **Repair $15^\circ$:** Nếu một lượt thử chỉ còn $\le 3$ mảnh chưa xếp được, hệ thống tự động thử xếp riêng các mảnh này bằng $24$ góc xoay (bước $15^\circ$, tính NFP lười) trên mặt bằng hiện tại.
- **Chốt chặn cuối:** Mọi lời giải trước khi ghi ra đĩa đều đi qua `check_solution`; nếu phát hiện vi phạm, bộ lọc sẽ tự động gỡ bộ gây lỗi và đánh số lại `set_id` để đảm bảo $100\%$ đầu ra hợp lệ.

---

## 4. Kết quả thực nghiệm trên tập dữ liệu huấn luyện

### 4.1. Thống kê tập dữ liệu `train.zip` (1000 file)
- Diện tích một bộ: $0.20\text{ – }1.35\text{ m}^2$ (trung bình $0.46\text{ m}^2$).
- Cận trên $\text{UB} = \lfloor 9{,}000{,}000 / A_{\text{bộ}} \rfloor$: $6.67\text{ – }44.66$ (trung bình $23.02$).
- Số mảnh mỗi bộ: $9\text{ – }40$ (trung bình $24.97$); số đỉnh mỗi đa giác: $4\text{ – }96$ (trung bình $40.34$).

### 4.2. Kiểm thử đơn vị và Profiling tốc độ 1 lượt BLF
- **Unit tests (`tests/test_basic.py`):** Đạt **ALL TESTS PASSED** (đúng ví dụ đặc tả $n=1, 2$; khe $1.0\text{ mm}$ hợp lệ vs $0.9\text{ mm}$ bị từ chối; mảnh bị lật bị từ chối; giải ví dụ có hình tròn + đa giác đạt $23/28$ bộ).
- **Thời gian chạy 1 lượt BLF (`R=4, simplify=0.1`):**
  - `set_000000.json` ($\text{UB}=35, k=29, 348$ mảnh): **$1.33\text{ s}$**
  - `set_000376.json` ($\text{UB}=44, k=36, 504$ mảnh): **$1.40\text{ s}$**
  - `set_000749.json` ($\text{UB}=42, k=34, 1{,}156$ mảnh): **$4.00\text{ s}$** (`valid=True`, $0$ lỗi)

### 4.3. Tinh chỉnh tham số trên 10 file mẫu (`--time 30 --workers 1`)

| Cấu hình | `mean_n` | Tổng `n` (10 file) | Tỉ lệ sử dụng vải TB | Nhận xét |
|---|---:|---:|---:|---|
| `objective=right, R=4` | $19.80$ | $198$ | $74.22\%$ | |
| **`objective=left, R=4`** | **$20.60$** | **$206$** | **$77.37\%$** | **Tốt nhất (+3.15% sử dụng vải), chọn làm mặc định** |
| `objective=right, R=8` | $19.90$ | $199$ | $74.56\%$ | Nhiều góc hơn nhưng ít lượt tìm kiếm trong 30s |
| `objective=left, R=8` | $19.90$ | $199$ | $74.03\%$ | Tương tự trên |

### 4.4. Benchmark trên 40 file mẫu (lấy đều từ 1000 file train, `--time 60`)

- **Tỉ lệ hợp lệ:** **$40 / 40$ ($100\%$)**
- **Số bộ trung bình (`mean_n` / `mean_UB`):** $18.625 / 23.65$ (**đạt $78.42\%$ cận trên lý thuyết**)
- **Hiệu suất sử dụng vải trung bình:** **$76.45\%$** (thấp nhất $69.99\%$ ở `set_000500.json`, cao nhất $83.56\%$ ở `set_000600.json`)
- **Thời gian chạy trung bình mỗi file (1 luồng):** $61.20\text{ s}$ (tổng wall-time chạy 16 file song song là $188.73\text{ s}$)

### 3.5. Đột phá C++20: 1D Scanline NFP, Đẳng cự $90^\circ$, Xoay chọn lọc cho mảnh lõm, Ghép cặp lồng hốc, LNS 4 phép phá & ML

1. **1D Vertical-Slice NFP Scanner & 2-pass Analytical Ray-Slide:** Thay `Clipper ctDifference` trong vòng lặp BLF bằng lưới quét `3.0 mm` + trượt giải tích `slide_compact` và kiểm tra chính xác bằng `PointInPolygon`, tăng tốc BLF warm-cache nhanh hơn **25–65×** (`0.042–0.074s` cho 4 góc).
2. **Đẳng cự $90^\circ$ NFP & Đối xứng diện tích lớn hơn ($\text{NFP}(A_{q_a}, B_{q_b}) = R_{90 q_a}(\text{NFP}(A_0, B_{(q_b-q_a)\bmod 4}))$):** Chia các biến thể thành họ 4 góc vuông góc $90^\circ$, vừa tính `PyclipperOffset` 1 lần mỗi họ vừa giảm $\sim 4\times$ số lần gọi `MinkowskiSum` trong C++ (không chu trình), kết hợp đối xứng theo mảnh có `buf_area` lớn hơn để triệt tiêu lỗ hổng lõi.
3. **Xoay thích ứng theo độ lõm (`geometry.py`):** Dựa trên `conv = area / hull_area` và `rfill = area / mrr_area`, mảnh lồi/chữ nhật giữ gọn $4$ góc chuẩn để không phình bảng NFP, còn mảnh lõm được cấp **`16–20` biến thể** ưu tiên các góc hốc lõm nội tại (`_concave_bay_angles_deg`) và cạnh bao lồi.
4. **Siêu mảnh ghép cặp theo sản lượng & Lồng hốc (`pair_prenest.py`):** Tự động phát hiện $\le 5$ cặp thuần hình học trực tuyến (duyệt cả lỗ CW của NFP để mảnh nhỏ lồng vào hốc lõm của mảnh lớn, kiểm tra $\text{gap} \ge 1.005\text{ mm}$), xếp hạng theo `mrr_saved * pairs_per_set` và đóng gói bằng họ đẳng cự $90^\circ$.
5. **Hiệu chuẩn lực hút tiếp xúc & LNS 4 phép phá (`cpp_run_lns`) / Tangential GLS:** Dùng `lam ∈ {0.0, 0.06, 0.13, 0.20, 0.28}` với trần an toàn `0.72 * perim_mm`; mở rộng LNS với phép phá thứ 4 (*Large/Concave Host + Neighbor Cluster*) để tái xếp đồng thời mảnh lõm lớn và các mảnh phụ bao quanh; bổ sung kiểm tra `deadline` từng biến thể và kích hoạt `warmup_nfp(var_limit=0)` bằng đẳng cự $90^\circ$ ngay cả khi `workers=1`.
6. **ML (`ml_predictor.py`) trên 240 đề độc lập & Kiểm chứng OOD trung thực:** Huấn luyện Ridge `n_model` + Logistic `ok_model` (hoàn toàn bằng NumPy, `0` chồng lấn `284` chỉ số đánh giá); tích hợp `strip_probe` thực nghiệm và ngưỡng bảo vệ vật lý ở Stage 3 để miễn nhiễm sai số ngoại suy khi sang đề lạ (OOD).

---

## 4. Kết quả thực nghiệm trên tập dữ liệu huấn luyện

### 4.1. Thống kê tập dữ liệu `train.zip` (1000 file)
- Diện tích một bộ: $0.20\text{ – }1.35\text{ m}^2$ (trung bình $0.46\text{ m}^2$).
- Cận trên $\text{UB} = \lfloor 9{,}000{,}000 / A_{\text{bộ}} \rfloor$: $6.67\text{ – }44.66$ (trung bình $23.02$).
- Số mảnh mỗi bộ: $9\text{ – }40$ (trung bình $24.97$); số đỉnh mỗi đa giác: $4\text{ – }96$ (trung bình $40.34$).

### 4.2. Kiểm thử đơn vị (`tests/test_basic.py` & `tests/test_cpp_gls.py`)
- `test_basic.py`: **ALL TESTS PASSED** (đặc tả $n=1, 2$; biên khe $1.0\text{ mm} / 0.9\text{ mm}$; từ chối mảnh lật; ví dụ có hình tròn + đa giác đạt $24/28$ bộ trong `0.07s`).
- `test_cpp_gls.py`: **ALL CPP TESTS PASSED** (nhân `_nesting_cpp.dll`, GLS shrinking, `set_000000.json` chạm **$30/35$** ngay tại Stage 1 trong **`1.75s`**, `--demo-compat` 4 góc, LNS + Super-Pieces, nạp `ml_models.json` và `test_quadrant_isometry_and_1worker` kiểm chứng mảnh lõm `16–20` góc + `workers=1` trên `set_000500`).

### 4.3. Tinh chỉnh tham số trên 10 file mẫu (`--time 30 --workers 1`, bản Python nền)

| Cấu hình | `mean_n` | Tổng `n` (10 file) | Tỉ lệ sử dụng vải TB | Nhận xét |
|---|---:|---:|---:|---|
| `objective=right, R=4` | $19.80$ | $198$ | $74.22\%$ | |
| **`objective=left, R=4`** | **$20.60$** | **$206$** | **$77.37\%$** | **Tốt nhất (+3.15% sử dụng vải), chọn làm mặc định** |
| `objective=right, R=8` | $19.90$ | $199$ | $74.56\%$ | Nhiều góc hơn nhưng ít lượt tìm kiếm trong 30s |
| `objective=left, R=8` | $19.90$ | $199$ | $74.03\%$ | Tương tự trên |

### 4.4. So sánh Benchmark 40 file ở chế độ 1 luồng (`--time 60 --workers-per-run 1 --parallel 8`)

| Chỉ số (trên 40 file mẫu) | Python BLF (cũ) | C++20 + GLS v1 | Bản cuối (Đẳng cự $90^\circ$ + Concave + LNS/ML) | Chênh lệch vs cũ |
|---|---:|---:|---:|---:|
| Tỉ lệ hợp lệ | $40/40$ ($100\%$) | $40/40$ ($100\%$) | **$40/40$ ($100\%$)** | Đảm bảo $100\%$ |
| `mean_n` / `mean_UB` | $18.625 / 23.65$ | $18.70 / 23.65$ | **$19.125 / 23.65$** | **+$0.50$ bộ/file (+20 tổng bộ)** |
| `mean_n_over_UB` | $78.42\%$ | $78.71\%$ | **$80.53\%$** | **+$2.11\%$** |
| Hiệu suất sử dụng vải TB | $76.45\%$ | $76.74\%$ | **$78.52\%$** | **+$2.07\%$** |
| `min` – `max_utilization` | $69.99\%\text{ – }83.56\%$ | $68.25\%\text{ – }83.34\%$ | **$72.08\%\text{ – }84.79\%$** (`set_000650`) | Sàn thấp nhất cũng tăng `+2.09%` |
| `mean_time` / `max_time` | $61.20\text{ s}$ / $67.93\text{ s}$ | $60.22\text{ s}$ / $62.12\text{ s}$ | **$58.65\text{ s}$ / $60.71\text{ s}$** | Giữ deadline tốt hơn & có dừng sớm |

Chi tiết xem tại [benchmark.csv](results/benchmark.csv), [summary.json](results/summary.json), [benchmark_cpp.csv](results/benchmark_cpp.csv) và [summary_cpp.json](results/summary_cpp.json).

![Tổng kết Benchmark 40 file](results/benchmark_summary.png)

### 4.5. Đánh giá quy mô lớn (120 file hold-out $\times$ 3 seeds, 1 luồng & 13 file $\times$ 3 seeds) vs `KietAnhCS/hkt-2026` (`120s RTX 4060 GPU`)

Tất cả tập đánh giá đều tách biệt `100%` khỏi `240` đề huấn luyện ML (`results/heldout_eval_indices.json`):

| Phép đo đối đầu | Số lượt (`hợp lệ`) | Tổng bộ của ta (`mean ± std`) | Tổng bộ bạn (GPU 120s) | `% UB` (Ta vs Bạn) | Thắng - Hòa - Thua | `best@` / tổng time (vs Bạn) |
|---|---:|---:|---:|---:|---:|---|
| **120 hold-out $\times$ 3 seeds (`45s, 2c`)** ([h2h_120_multiseed.json](results/h2h_120_multiseed.json)) | `360 / 360` | **`2306.67 ± 1.15` / `2814`** | `2293 / 2814` | **`81.97 ± 0.04%`** vs `81.49%` | **`25.67±0.58` - `76.33` - `18.00±1.00`** | **`15.75±0.31s`** / `44.62±0.02s` vs `102.48s` |
| **120 hold-out 1 luồng (`45s, 1c`)** ([h2h_120_1thread.json](results/h2h_120_1thread.json)) | `120 / 120` | **`2279` / `2814`** | `2293 / 2814` | `80.99%` vs `81.49%` | `19 - 73 - 28` | **`18.43s`** / `44.45s` vs `102.48s` |
| **13 benchmark $\times$ 3 seeds (`60s, 4c`)** ([h2h_13.json](results/h2h_13.json)) | `39 / 39` | **`258.0 ± 0.0` / `313`** | `251 / 313` | **`82.43 ± 0.00%`** vs `80.19%` | **`5.0 - 8.0 - 0.0`** | **`11.39±0.15s`** / `59.53±0.01s` vs `100.81s` |

**Phân tích sâu theo tầng UB, độ ổn định seed & trường hợp 1 luồng:**
1. **Độ ổn định cực cao theo hạt giống ngẫu nhiên:** Trên **120 file $\times$ 3 seeds (`42, 123, 2026`)**, độ lệch chuẩn tổng số bộ chỉ là **$\pm 1.15$ trên $2814$ (`0.04%` UB)**, trung bình mỗi file là **`19.222 ± 0.010`** bộ; chỉ **`6 / 120`** file có biến động ($\pm 1$ bộ) giữa 3 seed (`mean_per_file_n_std = 0.0289`). Trên 13 file chuẩn 4 luồng, biến động giữa 3 seeds bằng **`0` tuyệt đối (`258.0 ± 0.0`)**.
2. **Thế mạnh vượt trội ở nhóm UB cao ($\text{UB} \ge 29$) và nhóm khó (`low_ratio < 0.78`):**
   - Nhóm `high_ub >= 29` (38 file): đạt **`1119 / 1348` (`83.01%` UB)** vs `1104` (`81.90%`) — `15W - 17T - 6L` (`+15` bộ, nổi bật `set_000808`: `24` vs `20`, `set_000662`: `31` vs `28`, `set_000729`: `26` vs `24`).
   - Nhóm khó `teammate_n / UB < 0.78` (18 file): đạt **`282 / 356` (`79.21%` UB)** vs `270` (`75.84%`) — **`9 Thắng - 9 Hòa - 0 Thua`** (`+12` bộ).
3. **Trường hợp xấu nhất 1 luồng (`workers=1`, 45s):** Với 1 nhân CPU duy nhất trong 45s, đẳng cự $90^\circ$ giúp bỏ hoàn toàn nghẽn warmup và đạt `2279 / 2814` (`80.99%` UB, chỉ cách bản GPU 120s đúng `0.50%`), đồng thời trên nhóm khó `low_ratio` vẫn thắng **`7W - 10T - 1L`** (`278 vs 270`, `+8` bộ). Khi chạy 20s trên 1 nhân: `set_000500` tăng từ `9 -> 10/12` (`17.81s`), `set_000250` tăng `30 -> 34/42` (`17.85s`). Đa luồng 2–4 cores khai thác song song giúp cộng thêm **`+27.7` bộ** trên 120 file.

Chi tiết bảng **13 file giao nhau $\times$ 3 seeds** (`--time 60 --workers 4` vs GPU `120s`):

| File | UB | Python cũ (60s, 1c) | C++ v1 (60s, 1c) | Bản cuối (60s, 4c, TB 3 seeds) | Nhóm bạn (120s, GPU) | Kết quả |
|---|---:|---:|---:|---:|---:|:---:|
| `set_000050.json` | $23$ | $17$ | $17$ | **$19.0 \pm 0.0$** (`13.27s`) | $18$ | **THẮNG (+1)** |
| `set_000125.json` | $27$ | $22$ | $22$ | $23.0 \pm 0.0$ (`8.90s`) | $23$ | HÒA (nhanh hơn) |
| `set_000150.json` | $10$ | $8$ | $8$ | $8.0 \pm 0.0$ (`6.06s`) | $8$ | HÒA (nhanh hơn) |
| `set_000250.json` | $42$ | $34$ | $35$ | **$34.0 \pm 0.0$** (`9.76s`) | $32$ | **THẮNG (+2)** |
| `set_000325.json` | $23$ | $18$ | $19$ | $19.0 \pm 0.0$ (`12.77s`) | $19$ | HÒA (nhanh hơn) |
| `set_000350.json` | $12$ | $9$ | $9$ | $9.0 \pm 0.0$ (`12.30s`) | $9$ | HÒA (nhanh hơn) |
| `set_000375.json` | $31$ | $25$ | $25$ | **$26.0 \pm 0.0$** (`17.32s`) | $25$ | **THẮNG (+1)** |
| `set_000425.json` | $27$ | $21$ | $21$ | $22.0 \pm 0.0$ (`6.43s`) | $22$ | HÒA (nhanh hơn) |
| `set_000500.json` | $12$ | $9$ | $9$ | **$10.0 \pm 0.0$** (`12.81s`) | $10$ | **HÒA 10/10 (nhanh hơn)** |
| `set_000675.json` | $30$ | $24$ | $24$ | **$24.0 \pm 0.0$** (`3.50s`) | $23$ | **THẮNG (+1)** |
| `set_000725.json` | $39$ | $30$ | $31$ | **$34.0 \pm 0.0$** (`26.41s`) | $32$ | **THẮNG (+2)** |
| `set_000800.json` | $17$ | $13$ | $12$ | $13.0 \pm 0.0$ (`12.75s`) | $13$ | HÒA (nhanh hơn) |
| `set_000925.json` | $20$ | $15$ | $16$ | $17.0 \pm 0.0$ (`5.83s`) | $17$ | HÒA (nhanh hơn) |
| **Tổng (13 file)** | **$313$** | $245$ ($78.27\%$) | $248$ ($79.23\%$) | **$258.0 \pm 0.0$ ($82.43\%$)** | $251$ ($80.19\%$) | **5W - 8T - 0L (+7 bộ)** |

### 4.6. Kết quả chạy thực tế 4 tệp cấu hình mặc định (`nesting.checker` `valid=True`)

| File test | `n / UB` | Hiệu suất vải | $WA$ ($\text{mm}^2$) | Tìm thấy `n` ở / Tổng wall time | Hợp lệ (Checker) |
|---|---:|---:|---:|---:|:---:|
| `results/set_000000.real.json` (`--time 100`) | **$30 / 35$** | **$83.64\%$** | $1{,}472{,}150.67$ | **$2.19\text{ s}$** / $99.25\text{ s}$ | Hợp lệ |
| `results/set_000376.real.json` (`--time 100`) | **$37 / 44$** | **$82.85\%$** | $1{,}543{,}844.87$ | **$3.39\text{ s}$** / $99.32\text{ s}$ | Hợp lệ |
| `results/set_000749.real.json` (`--time 100`) | **$36 / 42$** | **$84.31\%$** | $1{,}411{,}848.09$ | **$10.06\text{ s}$** / $99.44\text{ s}$ | Hợp lệ |
| `results/set_000000.out.json` (`--demo-compat --time 20`) | **$30 / 35$** | **$83.64\%$** | $1{,}472{,}150.67$ | **$2.26\text{ s}$** / $19.27\text{ s}$ | Hợp lệ |

### 4.7. Hình ảnh sơ đồ cắt đại diện

![Sơ đồ UB thấp - set_000150](results/layout_low_ub_set_000150.png)

![Sơ đồ UB trung bình - set_000775](results/layout_mid_ub_set_000775.png)

![Sơ đồ UB cao - set_000250](results/layout_high_ub_set_000250.png)

---

## 5. Đánh giá trung thực về ML & Khả năng tổng quát hóa Ngoài phân phối (OOD)

Khác với đánh giá lạc quan trên tập mẫu nhỏ, kết quả kiểm chứng mở rộng trên **240 đề tách biệt hoàn toàn** (`ml_models.json`, `0` rò rỉ dữ liệu với `284` chỉ số benchmark/đối đầu) bộc lộ rõ giới hạn thực tế của mô hình ML tuyến tính:

| Chế độ đánh giá (`n_train` / `n_test`) | `n_mae` (bộ) | `n_within1` ($\le 1$ bộ) | `n_over` (đoán lố) | `ok_acc` | Ý nghĩa thực tế |
|---|---:|---:|---:|---:|---|
| IID 5-fold CV (96 đề cũ đồng nhất) | $0.417$ | $97.92\%$ | $19.79\%$ | $93.67\%$ | Mẫu nhỏ cùng chế độ dễ tạo cảm giác quá lạc quan |
| **IID 5-fold CV (240 đề thực tế)** | **$0.858$** | **$85.42\%$** | **$27.50\%$** | **$90.91\%$** | Phản ánh đúng độ biến động khi trộn đa dạng đề & cấu hình |
| **`high_ub_ood`** (train $191$ UB thấp $\to$ test $49$ UB cao nhất) | **$1.082$** | **$75.51\%$** | **$30.61\%$** | **$88.82\%$** | Độ chính xác giảm ~`10%`, tỉ lệ đoán lố vượt `30%` khi sang miền UB cao |
| **`concave_ood`** (train $192$ ít lõm $\to$ test $48$ lõm nhất) | **$0.854$** | **$81.25\%$** | **$20.83\%$** | **$90.85\%$** | Rập lõm phức tạp thay đổi mật độ thực tế so với dự báo hình học tuyến tính |

**Giới hạn & Cơ chế bảo vệ bắt buộc khi thi chung kết:**
1. **ML không tự chuyển giao sang đề lạ (OOD):** Nếu bộ test BTC đổi tỉ lệ kích thước tấm vải $L \times W$, thêm nhiều hình tròn lớn hay dạng rập hoàn toàn khác `train.zip`, trọng số Ridge/Logistic có thể lệch $\ge 2$ bộ (`~24.5%` ở phân tầng UB cao ngay cả trong `train.zip`).
2. **Vai trò thực tế trong hệ thống (`strip_probe` chống OOD):**
   - Trong Stage 0, solver chạy trực tiếp một lượt BLF nhanh trên dải $1.4 L$ (`strip_probe`) ngay trên chính hình học thật của đề bài để ra cận thực nghiệm `n_emp`. Nếu `|n_ml - n_emp| > max(2, round(0.12 * UB))`, hệ thống **loại bỏ dự báo ML và chuyển sang `n_emp`** làm điểm khởi đầu tìm kiếm nhị phân — đảm bảo Stage 1 không bao giờ kẹt hay mất thời gian vì ML đoán sai.
   - Ở Stage 3, cơ chế dừng sớm **bắt buộc** phải có bằng chứng hình học thực nghiệm (`min_ext_ratio > 1.06` và `min_unp_frac > 0.03` sau ít nhất `4` wave) kết hợp `p_ok < 0.08`, chứ tuyệt đối không dừng chỉ dựa vào `ok_model`, bảo vệ tuyệt đối tiêu chí số bộ $n$.

---

## 6. Hướng dẫn sử dụng nhanh

Xem chi tiết lệnh cài đặt, biên dịch nhân C++, chạy giải đa luồng / 1 luồng và tái chạy toàn bộ benchmark tại [README.md](README.md) và nhật ký từng chặng tại [PROGRESS_NIGHT.md](PROGRESS_NIGHT.md).
