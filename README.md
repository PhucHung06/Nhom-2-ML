# PPE Detection (Nhóm 2 - ML)

Hệ thống nhận diện trang bị bảo hộ lao động (PPE) trên công trường sử dụng **YOLOv12 + Module SCALE** với 7 class:
`person`, `helmet`, `self_clothes`, `safety_clothes`, `head`, `blur_head`, `blur_clothes`.

---

## 1. Cấu trúc thư mục

```text
ML/
├── QY_final_dataset/          # Bộ dữ liệu gốc SFCHD (12.372 ảnh + 12.372 nhãn .txt + annotations/ + train/val/test.txt)
├── Source code/               # Mã nguồn chính
│   ├── app.py                 # Web Demo bằng Streamlit (nhận diện ảnh & video)
│   ├── VideoDemo.py           # Demo nhận diện video bằng OpenCV
│   ├── splitdataset.py        # Script tạo train.txt, val.txt, test.txt trực tiếp trong QY_final_dataset/
│   ├── SCALE.py               # Định nghĩa module SCALE (Spatial Attention + Parallel Conv)
│   ├── addModuleScale.py      # Script chuyển trọng số pretrained sang kiến trúc có module SCALE
│   ├── data.yaml              # Cấu hình trỏ trực tiếp tới QY_final_dataset/ và 7 class cho YOLO
│   ├── train.bat              # Script mẫu chạy huấn luyện YOLO
│   ├── yolov12n_best.pt       # Trọng số model đã huấn luyện sẵn
│   ├── ultralytics/           # Thư mục Ultralytics đã tùy biến
│   └── runs/                  # Kết quả huấn luyện (YOLO11n, YOLO11n_scale, YOLO12n, YOLO12n_SCALE)
├── docs/                      # Tài liệu kế hoạch & theo dõi tiến độ (plan.md)
├── requirements.txt           # Danh sách thư viện Python cần thiết
└── README.md
```

---

## 2. Cài đặt môi trường

Mở PowerShell tại thư mục gốc của dự án (ví dụ `d:\ML`), tạo môi trường ảo `.venv` và cài đặt thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Nếu máy đã có sẵn môi trường `.venv` hoặc môi trường Python tương thích thì chỉ cần kích hoạt môi trường đó và bỏ qua bước tạo mới.)*

---

## 3. Chạy Web Demo (Streamlit)

Từ thư mục gốc của dự án, kích hoạt `.venv` (nếu chưa kích hoạt) rồi chạy:

```powershell
cd "Source code"
..\.venv\Scripts\streamlit.exe run app.py
```

Hoặc nếu đã kích hoạt `.venv`:

```powershell
cd "Source code"
streamlit run app.py
```

**Thao tác trên giao diện Web:**
1. Mở trình duyệt theo địa chỉ hiển thị trên terminal (mặc định là `http://localhost:8501`).
2. Ở thanh bên trái (**Cấu hình Model**):
   - Giữ nguyên đường dẫn mặc định `yolov12n_best.pt` (hoặc nhập đường dẫn tới file `.pt` khác trong `runs/`).
   - Chọn **Input Scale (imgsz)** (`640`, `1024`, `1280`, `1920`) và bật/tắt **TTA** nếu cần.
3. Chọn tab **Ảnh** (`.jpg`, `.png`, `.jpeg`) hoặc **Video** (`.mp4`, `.avi`), tải file lên và nhấn **Detect Ảnh** / **Detect Video**.

*(Ngoài ra có thể dùng `Source code/VideoDemo.py` để test nhanh trên video bằng OpenCV; lưu ý cập nhật lại `MODEL_PATH` và `VIDEO_PATH` trong file cho đúng đường dẫn thực tế trước khi chạy.)*

---

## 4. Chuẩn bị dữ liệu & Huấn luyện lại (tùy chọn)

### Bước 1: Tạo file danh sách `train.txt`, `val.txt` trong `QY_final_dataset/`

Chạy script `splitdataset.py` trong `Source code/`:

```powershell
cd "Source code"
..\.venv\Scripts\python.exe splitdataset.py
```

Script sẽ đọc `QY_final_dataset/annotations/train.json` và `val.json` để tạo `train.txt`, `val.txt` trỏ trực tiếp tới ảnh trong `QY_final_dataset/images/` (không cần copy nhân đôi dữ liệu), khớp với cấu hình trong `Source code/data.yaml`.

### Bước 2: Huấn luyện model

Chạy lệnh huấn luyện trong thư mục `Source code/` (hoặc chỉnh sửa tham số trong `Source code/train.bat`):

```powershell
cd "Source code"
..\.venv\Scripts\yolo.exe train data=data.yaml model=yolov12n_best.pt epochs=100 imgsz=512 batch=8 device=0 optimizer=AdamW lr0=0.004 lrf=0.02
```

*(Lưu ý: Nếu máy không có GPU NVIDIA thì đổi `device=0` thành `device=cpu`. Nếu muốn train từ đầu với pretrained gốc kết hợp module SCALE, tham khảo `addModuleScale.py`.)*
