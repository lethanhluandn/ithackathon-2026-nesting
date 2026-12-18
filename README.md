# Hackathon-2026

Xếp rập may lên tấm vải 6000 × 1500 mm: đặt được càng nhiều bộ rập càng tốt, các mảnh không chồng nhau, cách nhau ít nhất 1 mm, được xoay nhưng không được lật, mỗi đề có 2 phút.

## Thiết kế pipeline

### Giải một đề (chạy trong 2 phút)

```mermaid
flowchart TB
    IN(["Đề JSON"]) --> S1["1 · Tiền xử lý hình học<br/>diện tích, trọng tâm, n_max"]
    S1 --> LGB["Học máy 1 · n_model (Ridge)<br/>đoán n → n đầu tiên"]
    S1 --> OKM["Học máy 2 · ok_model (Logistic)<br/>P(xếp được n bộ) cho mọi n"]
    LGB --> S6{{"6 · Chọn n<br/>xếp khối 1–2 bộ rồi nhân bản (lời giải đầu) → n dự đoán − 1 → sau đó n lớn nhất có P(n | đã OK, đã hỏng) ≥ 50%<br/>dừng khi n+1 hỏng 40 lần"}}
    OKM --> S6

    subgraph NEST ["Xếp n bộ · solver/nest.py"]
        direction LR
        S2["2 · Nở viền 1 mm"] --> S3["3 · Lưới ô 3 mm"] --> S4["4 · FFT chọn góc, vị trí<br/>(bản đồ ứng viên cập nhật tăng dần)"] --> S5["5 · Kiểm tra chính xác"]
    end

    S6 --> NEST
    NEST --> S7["7 · Tự chấm như giám khảo"]
    S7 -. "được / hỏng" .-> S6
    S7 --> OUT(["Lời giải hợp lệ tốt nhất"])

    classDef ml stroke:#22c55e,stroke-width:2px
    class LGB,OKM ml
```

### Huấn luyện model (chạy một lần trước cuộc thi)

```mermaid
flowchart LR
    D[("Đề train ITHackathon")] --> C["collect.py · chạy solver 120 s/đề, 1 tiến trình<br/>nhãn = số bộ n đạt được"]
    C --> L[("ml/data/labels.jsonl<br/>chỉ nhãn 120 s")]
    L --> T["train.py · Ridge (alpha 10)<br/>CV 5 phần"]
    L --> T2["train_ok.py · Logistic (đặc trưng, r, r²)<br/>CV 5 phần theo đề"]
    T --> M[/"ml/n_model.json"/]
    T2 --> M2[/"ml/ok_model.json"/]
    M -. "nạp khi giải" .-> P["solver/strategy.py"]
    M2 -. "nạp khi giải" .-> P

    classDef ml stroke:#22c55e,stroke-width:2px
    class T,M,T2,M2 ml
```

Cách chấm của đề: vải thừa WA = L·W − n·A_bộ chỉ phụ thuộc số bộ n, nên WA nhỏ nhất nghĩa là n lớn nhất; WA bằng nhau thì chạy nhanh hơn thắng. Vì vậy thứ tự ưu tiên của solver là **số bộ n trước, rồi mới đến thời gian.**

Học máy chỉ quyết định **thử bao nhiêu bộ**: `n_model` chọn n đầu tiên để solver không phải leo từ n nhỏ, `ok_model` chọn từng bước sau đó (chắc chắn thì nhảy xa, không chắc thì chỉ +1). Nó không đụng tới hình học. Mọi lời giải vẫn phải qua bước 7, nên học máy không thể làm lời giải phạm luật.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `solver/` | `nest.py` xếp n bộ (bước 1–5), `strategy.py` chọn n + ML + tự kiểm tra (bước 6–7), `checker.py` chấm điểm |
| `ml/` | Đặc trưng + dự đoán (`npred.py`), thu nhãn (`collect.py`), huấn luyện (`train.py`, `train_ok.py`), 2 model đang dùng `n_model.json` và `ok_model.json` |
| `ml/data/` | Nhãn `labels.jsonl` (257 đề, chỉ nhãn 120 s), báo cáo `cv_report.json` và `ok_report.json` |
| `backend/` | API FastAPI (cổng 8765) |
| `app/` | Giao diện React/Vite (Tauri) |
| `docs/` | Báo cáo `proposal.pdf`, xếp hạng model `lich_su_model.md` |

## Công nghệ sử dụng

### Học máy
- **Model 1 · `n_model`:** Ridge (`ml/n_model.json`, chuẩn hóa đặc trưng, alpha 10), đoán tỉ lệ r = n / n_max rồi đổi ra n = round(r · n_max). Dùng để chọn n đầu tiên.
- **Model 2 · `ok_model`:** hồi quy logistic (`ml/ok_model.json`) trên đặc trưng của đề, r = n / n_max và r², đoán P(xếp được n bộ). Xác suất không tăng theo n trên cả 257 đề. Dùng để chọn các bước sau.
- **Đặc trưng:** đặc trưng hình học của đề (diện tích mảnh, tỉ lệ so với bao lồi, tỉ lệ dài/rộng, số đỉnh, n_max, …), tính trong `ml/npred.py`.
- **Huấn luyện:** `ml/train.py`, cross-validation 5 phần, so với các baseline hằng số; kết quả ghi vào `ml/data/cv_report.json`.
- **Nhãn:** số bộ n mà chính solver xếp được trên đề train của ban tổ chức, ở **điều kiện thi** (120 s/đề, 1 tiến trình). Chỉ dùng nhãn 120 s; nhãn 60 s và nhãn Lectra đã bị xóa.
- **Cách dùng khi giải:** xếp thử một khối 1 đến 2 bộ rồi nhân bản theo trục x để có ngay một lời giải hợp lệ (đôi khi đã chạm trần), rồi thử n `n_model` dự đoán − 1. Sau đó `ok_model` chọn n lớn nhất có P(n | n đã OK, n đã hỏng) ≥ 50%. Khi n+1 đã hỏng 40 lần với các cấu hình khác nhau thì coi là chạm trần và nộp ngay (biến môi trường `STOP_FAILS`). Nếu thiếu `ml/ok_model.json`, solver quay về quy tắc cũ: được thì +4, hỏng thì lùi 4 hoặc chia đôi.

### Solver xếp rập
- **Ngôn ngữ:** Python.
- **Tìm vị trí:** tương quan FFT bằng PyTorch (`torch.fft`) trên lưới ô 3 mm, chạy GPU (CUDA) nếu có, không thì chạy CPU. Ba bản đồ ứng viên (chồng lấn, tiếp xúc, điểm) nằm trên GPU và chỉ được cập nhật ở vùng vừa đặt mảnh bằng FFT cục bộ (khoảng 600 MB bộ nhớ GPU).
- **Raster hóa:** Pillow để vẽ mảnh, OpenCV để nở viền (khe 1 mm).
- **Hình học chính xác:** Shapely 2 (đa giác, chỉ mục không gian STRtree, kiểm tra va chạm bằng một lệnh `dwithin`) để kiểm tra và nén (`slide`).
- **Tốc độ:** đặt một mảnh (tìm chỗ, kiểm tra, dịch sát) mất khoảng 10 ms. Đo trên đề 120 với n = 15: 390 mảnh trong 3,8 s.
- **Tính toán số:** NumPy.

### Backend
- **Framework:** FastAPI chạy trên Uvicorn (cổng 8765).
- **Streaming:** Server-Sent Events (SSE) để đẩy log và tiến độ của solver theo thời gian thực.
- **Kiểm tra dữ liệu:** Pydantic.

### Frontend và desktop
- **Framework:** React 19 + TypeScript, build bằng Vite 7.
- **Hiển thị:** HTML Canvas 2D (`Path2D`) để vẽ bố cục.
- **App desktop:** Tauri 2 (Rust), dùng plugin dialog để mở và lưu file.

## Cách chạy

Mỗi bước dưới đây là lệnh để copy và paste vào terminal (PowerShell, Command Prompt hay bash đều được). Chạy lần lượt từng khối theo thứ tự. Không cần train model: model đã train sẵn `ml/n_model.json` và `ml/ok_model.json` có trong repo.

### Bước 0. Cài công cụ (một lần)

Cài các công cụ sau nếu máy chưa có:

- [Git](https://git-scm.com/downloads)
- [Python 3.10 trở lên](https://www.python.org/downloads/) (trên Windows, nhớ tích **Add python.exe to PATH** khi cài)
- [Node.js 18 trở lên](https://nodejs.org/) (bản LTS)

Kiểm tra đã cài được chưa (mỗi lệnh phải in ra số phiên bản):

```bash
git --version
python --version
node --version
```

### Bước 1. Clone repo này

```bash
git clone https://github.com/KietAnhCS/hkt-2026.git
cd hkt-2026
```

Tất cả các bước sau đều chạy trong thư mục `hkt-2026` này.

### Bước 2. Clone dữ liệu của ban tổ chức (ITHackathon)

1000 đề train lấy từ repo của ban tổ chức https://github.com/miqua2308/ITHackathon. Clone vào **bên trong** thư mục `hkt-2026` (sau Bước 1 bạn đã ở sẵn trong đó):

```bash
git clone https://github.com/miqua2308/ITHackathon.git
```

Cấu trúc thư mục phải như sau (không đổi tên hay di chuyển `ITHackathon`):

```
hkt-2026/
├── ITHackathon/
│   └── train/
│       ├── set_000000.json
│       ├── ...
│       └── set_000999.json
├── app/
├── backend/
├── ml/
└── solver/
```

### Bước 3. Cài thư viện Python

```bash
python -m pip install -r requirements.txt
```

Bước này tải PyTorch nên có thể mất vài phút.

**Máy có GPU NVIDIA:** trên Windows, lệnh trên cài PyTorch bản **CPU** nên solver chạy rất chậm (có thể ra 0 bộ trong 120 s). Cài lại bản CUDA bằng lệnh sau (đổi `cu126` theo lệnh mà https://pytorch.org/get-started/locally/ gợi ý cho máy bạn):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126 --force-reinstall
```

Kiểm tra: lệnh sau phải in ra `True`.

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Khi bấm Solve, dòng đầu của log cho biết thiết bị đang dùng (`device: cuda (...)` hoặc `device: cpu` kèm cảnh báo).

### Bước 4. Build giao diện

```bash
cd app
npm install
npm run web:build
cd ..
```

### Bước 5. Chạy app

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Khi thấy dòng `Uvicorn running on http://127.0.0.1:8765` là backend đã chạy thành công. Lệnh này chạy liên tục (không phải bị treo): để nguyên terminal này, rồi mở **http://127.0.0.1:8765** trên trình duyệt.

Nếu báo lỗi `[Errno 10048] ... only one usage of each socket address` thì backend đã đang chạy sẵn: cứ mở http://127.0.0.1:8765, hoặc tắt backend cũ (Bước 6) rồi chạy lại.

Trên Windows cũng có thể double-click `run_backend.bat` thay vì gõ lệnh.

### Bước 6. Tắt app

Bấm `Ctrl+C` trong terminal đang chạy backend. Hoặc trên Windows, double-click file `end.bat`, hoặc chạy lệnh tương ứng ở bất kỳ terminal nào trong thư mục `hkt-2026`:

| Terminal | Lệnh |
|---|---|
| PowerShell | `.\end.bat` |
| Git Bash | `./end.bat` |
| Command Prompt | `end.bat` |

Những lần sau chỉ cần chạy Bước 5 (trong thư mục `hkt-2026`).

### Sử dụng app

1. **Input**: nhập số thứ tự đề (0–999) rồi bấm **Load**, hoặc bấm **Open input JSON…** (`Ctrl+O`) để mở file đề của bạn.
2. **Solve**: chỉnh giới hạn thời gian (10–120 s; khi thi dùng 120 s) rồi bấm **Solve** (`Ctrl+Enter`). **Stop** dừng sớm và giữ lời giải tốt nhất đã tìm được.
   - Kéo thanh thời gian **hết cỡ sang phải** (qua mốc 120 s) để chọn **∞ (không giới hạn)**. Solver sẽ chạy tới khi đạt n_max (giới hạn theo diện tích, hiếm khi đạt) hoặc khi bạn bấm **Stop**. Nếu đã kẹt ở n bộ, nó sẽ thử n+1 với cấu hình ngẫu nhiên mãi, nên thường phải tự bấm **Stop**.
3. **Output**: bấm **Save output.json…** (`Ctrl+S`) để lưu, hoặc **Open another output & check…** để chấm một file output có sẵn.

### Tùy chọn: app desktop

Cùng giao diện nhưng chạy trong cửa sổ riêng. Cần cài thêm [Rust](https://rustup.rs) (trên Windows, trình cài sẽ hỏi cài thêm Visual Studio Build Tools, cứ đồng ý). Lần build đầu mất vài phút:

```bash
cd app
npm run dev
```

App desktop tự khởi động backend và tắt backend khi đóng cửa sổ (trên Windows, `run_app.bat` làm việc tương tự).

## Kết quả hiện tại

### Solver trên 30 đề bench (120 s/đề, một tiến trình, 11/12)

30 đề cố định trong `ml/splits.py`, chưa dùng để train. Đo bằng mã hiện tại, từng đề chạy tuần tự trên máy không chạy việc khác (GPU RTX 4060 Laptop).

| Chỉ số | Giá trị |
|---|---|
| Đề có lời giải hợp lệ theo `checker` | 30/30 |
| Tổng số bộ / tổng n_max | 557 / 675 (0,825) |
| Tỉ lệ sử dụng vải trung bình | 0,797 (thấp nhất 0,696) |
| Thời gian chạy trung bình | 35,5 s (lâu nhất 70,5 s) |

Mỗi đề chỉ chạy một lần và thời gian có nhiễu (cấu hình ngẫu nhiên, nhiệt độ máy): đề 120 chạy riêng một lần khác mất 48,4 s thay vì 33,9 s, vẫn ra 16 bộ.

Solver nộp sớm khi n+1 đã hỏng 40 lần. Trong 30 đề này, trung bình mỗi đề có 9,7 lần thử số bộ (8,2 lần hỏng); các lần hỏng chiếm 60% thời gian, và số bộ cuối cùng xuất hiện ở giây 14,9 trong khi solver dừng ở giây 35,5. Chưa có phép so sánh với bản không dừng sớm, nên chưa biết quy tắc này có làm mất n ở đề nào không.

### Hai model học máy

Chấm trên **257 đề nhãn 120 s**, cross-validation 5 phần (`ok_model` chia theo đề):

| Model | File | Chỉ số | Giá trị | Baseline |
|---|---|---|---|---|
| `n_model`: Ridge, đoán n đầu tiên | `ml/n_model.json` | MAE (bộ, thấp hơn là tốt hơn) | **0,396** | hằng số r trung bình: 0,544 |
| `ok_model`: Logistic với đặc trưng, r và r², đoán P(xếp được n bộ) | `ml/ok_model.json` | log-loss | **0,114** (chính xác 96,1%) | chỉ dùng r: 0,243 |

Hai model chỉ cần `numpy` khi chạy; `scikit-learn` chỉ dùng để train (`python ml/train.py`, `python ml/train_ok.py`). Không dùng TabPFN (cần API key và tải trọng số từ bên ngoài) và không dùng dữ liệu Lectra (không cải thiện model).

Xếp hạng chi tiết các cách đã so sánh: [docs/lich_su_model.md](docs/lich_su_model.md). Báo cáo đầy đủ: [docs/proposal.pdf](docs/proposal.pdf).
