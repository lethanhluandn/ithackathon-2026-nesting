# Hackathon-2026

Xếp rập may lên tấm vải 6000 × 1500 mm: đặt được càng nhiều bộ rập càng tốt, các mảnh không chồng nhau, cách nhau ít nhất 1 mm, được xoay nhưng không được lật, mỗi đề có 2 phút.

App chạy hai phương pháp song song và nộp lời giải nhiều bộ hơn: **A** (lưới Fourier trên card đồ họa, `solver/`) và **B** (vùng cấm, nhân C++, `ithackathon-2026-nesting/`), điều phối bởi `hybrid.py`. Phải cài cả hai (Bước 3 và 3b).

## Cách chạy

### Chạy nhanh (đã cài xong)

Trong thư mục `hkt-2026`:

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8765
```

Rồi mở **http://127.0.0.1:8765**. Địa chỉ này phục vụ cả backend lẫn giao diện, không cần chạy frontend riêng. Nếu vừa sửa mã trong `app/`, build lại giao diện trước (Bước 4). Tắt bằng `Ctrl+C` hoặc `end.bat`. Gặp lỗi thì xem Bước 5.

### Cài đặt lần đầu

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

### Bước 3b. Cài phương pháp B (C++)

`.venv` và file `_nesting_cpp.dll` của B không nằm trong git, nên máy mới phải tự tạo. Không cần cài trình biên dịch: `ziglang` được cài kèm trong `.venv` và tự biên dịch. Hiện chỉ hỗ trợ Windows (script build xuất file `.dll`).

```bash
cd ithackathon-2026-nesting
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/build_cpp.py
cd ..
```

(PowerShell và Command Prompt dùng `.\.venv\Scripts\python.exe` thay cho `.venv/Scripts/python.exe`.)

Kiểm tra: phải thấy dòng `Built ...\nesting\_nesting_cpp.dll` và file này tồn tại. `hybrid.py` tự dùng `ithackathon-2026-nesting/.venv`. Nếu không có, nó rơi về Python của A và B sẽ lỗi.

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

Nếu báo lỗi `No module named uvicorn` thì `python` đang trỏ vào `.venv` của phương pháp B (hay gặp ở terminal VS Code, khi đầu dòng lệnh có `(.venv)`). Gõ `deactivate` rồi chạy lại. Trên Windows cũng có thể gọi thẳng bản Python đã cài thư viện ở Bước 3, ví dụ `py -3.14 -m uvicorn backend.app:app --host 127.0.0.1 --port 8765` (đổi `3.14` theo bản của bạn, `py -0p` liệt kê các bản đang có).

Nếu báo lỗi `[Errno 10048] ... only one usage of each socket address` thì backend đã đang chạy sẵn: cứ mở http://127.0.0.1:8765, hoặc tắt backend cũ (Bước 6) rồi chạy lại.

#### Chạy thử trên giao diện

Mở http://127.0.0.1:8765, nhập `0` ở ô **Input**, bấm **Load**, đặt thời gian 30 s rồi bấm **Solve** (dưới khoảng 15 s thì chưa kịp có lời giải, kết quả là 0 bộ). Thấy bố cục hiện ra, log có cả dòng `[A]` (kèm `device: ...`) lẫn dòng `[B]`, và dòng kết quả cuối ghi `A=... bộ, B=... bộ` là cài đặt thành công.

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
   - Thanh thời gian chọn từ 10 đến 120 giây (đề cho tối đa 120 giây mỗi đề).
3. **Output**: bấm **Save output.json…** (`Ctrl+S`) để lưu, hoặc **Open another output & check…** để chấm một file output có sẵn.

### Tùy chọn: app desktop

Cùng giao diện nhưng chạy trong cửa sổ riêng. Cần cài thêm [Rust](https://rustup.rs) (trên Windows, trình cài sẽ hỏi cài thêm Visual Studio Build Tools, cứ đồng ý). Lần build đầu mất vài phút:

```bash
cd app
npm run dev
```

App desktop tự khởi động backend và tắt backend khi đóng cửa sổ.

## Khai báo mã có sẵn và công cụ AI (Thể lệ Điều 9, 10)

- **Mã có sẵn:** toàn bộ mã trong kho này do nhóm JoinForFood viết trước Vòng Chung kết: phương pháp A (`solver/`, `ml/`), phương pháp B (`ithackathon-2026-nesting/`), khâu điều phối (`hybrid.py`), backend (`backend/`) và giao diện (`app/`). Phần này không tính điểm sáng tạo, kỹ thuật.
- **Công cụ AI:** Claude Code và Gemini hỗ trợ viết/sửa mã và soạn bản nháp tài liệu. Nhóm đã chạy lại, kiểm tra và chịu trách nhiệm.
- **Thư viện và giấy phép:** NumPy, PyTorch, Shapely, scikit-learn, Uvicorn, Pydantic (BSD-3-Clause); OpenCV (Apache-2.0); Pillow (MIT-CMU); FastAPI, pyclipper, React, Vite, ziglang (MIT); Clipper 1 (BSL-1.0); TypeScript (Apache-2.0); Tauri (MIT hoặc Apache-2.0).
- **Dữ liệu:** đề công khai của ban tổ chức (không kèm trong kho), nhãn do chương trình tự gán và đề tổng hợp.
