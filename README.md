# PPE Detection (Nhóm 2 - ML)

Hệ thống nhận diện trang bị bảo hộ lao động (PPE) trên công trường sử dụng **YOLOv12 + Module SCALE** với 7 class:
`person`, `helmet`, `self_clothes`, `safety_clothes`, `head`, `blur_head`, `blur_clothes`.

---

## 1. Cấu trúc thư mục

```text
MLggcolab/
├── data/
│   ├── QY_final_dataset/          # Bộ dữ liệu gốc SFCHD (12.372 ảnh + nhãn .txt + annotations/ + train/val/test.txt)
│   └── vn_cctv/                   # Dữ liệu video công trường Việt Nam
│       ├── vids/                  # 8 video CCTV gốc
│       ├── vids_extra/            # Thư mục thả thêm video mới (đợt 2)
│       ├── frames/                # 1.500 frame cắt từ video + manifest.csv
│       └── auto_labeled/          # Kết quả auto-label (images/, labels/, empty_frames/, split_3_members/)
├── runs/
│   ├── benchmark_runs/            # Kết quả huấn luyện 7 model (50 epochs) & table2_results.csv
│   └── benchmark_runs_scale_paper/# Kết quả huấn luyện SCALEFull (100 epochs)
├── Source code/                   # Mã nguồn chính
│   ├── app.py                     # Web Demo bằng Streamlit (nhận diện ảnh & video)
│   ├── VideoDemo.py               # Demo nhận diện video bằng OpenCV
│   ├── splitdataset.py            # Script tạo train.txt, val.txt trong data/QY_final_dataset/
│   ├── extract_frames.py          # Script cắt frame từ data/vn_cctv/vids/
│   ├── auto_label_gdino.py        # Pipeline 2-Stage Turbo Hybrid (YOLO11x + Grounding DINO Base)
│   ├── SCALE.py                   # Định nghĩa module SCALE (Spatial Attention + Parallel Conv)
│   ├── addModuleScale.py          # Script chuyển trọng số pretrained sang kiến trúc có module SCALE
│   ├── data.yaml                  # Cấu hình trỏ tới data/QY_final_dataset/ và 7 class cho YOLO
│   ├── train.bat                  # Script mẫu chạy huấn luyện YOLO
│   └── ultralytics/               # Thư mục Ultralytics đã tùy biến
├── notebooks/                     # Notebook chạy Google Colab (train, benchmark, auto-label)
├── docs/                          # Tài liệu, báo cáo, workflow, hướng dẫn gán nhãn
├── _archive/                      # Lưu trữ thử nghiệm 900 ảnh SFCHD cũ và script/notebook legacy
├── CHÚNG M NỘP ĐÂY/               # Thư mục nộp bài của nhóm
├── requirements.txt               # Danh sách thư viện Python cần thiết
├── run_demo.bat                   # Khởi chạy nhanh Streamlit Demo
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

**Cách nhanh nhất (1-click trên Windows):** Nhấp đúp file `run_demo.bat` ở thư mục gốc dự án (tự động dùng môi trường `D:\ML\.venv` hoặc `.venv` cục bộ).

Hoặc chạy thủ công từ PowerShell tại thư mục gốc của dự án:

```powershell
cd "Source code"
D:\ML\.venv\Scripts\streamlit.exe run app.py
```

**Các tính năng trên giao diện Web (`http://localhost:8501`):**
1. **Thanh bên trái (Sidebar)**:
   - Chuyển đổi tức thì giữa **7 mô hình** trong `runs/benchmark_runs/` (`YOLOv5`, `YOLOv8`, `YOLOv8 + SCALE`, `YOLOv11n`, `YOLOv11n + SCALE`, `YOLOv12n`, `YOLOv12n + SCALE`) hoặc nhập đường dẫn `.pt` tùy chỉnh.
   - Tùy chỉnh `Input Size (imgsz)` (`512`, `640`, `1024`, `1280`), `Confidence`, `IoU` và bật/tắt `TTA`.
2. **Tab Nhận diện Ảnh**: Chọn nhanh ảnh mẫu từ tập Val SFCHD (có nút lấy ngẫu nhiên) hoặc upload ảnh, xem kết quả kèm cảnh báo vi phạm PPE, bảng đếm 7 class và tốc độ (`ms` / `FPS`).
3. **Tab So sánh 2 Mô hình**: Chạy song song 2 mô hình (có nút chọn nhanh `YOLOv12n vs YOLOv12n + SCALE`, `YOLOv8 vs YOLOv8 + SCALE`, `YOLOv11n vs YOLOv11n + SCALE`) để đối chiếu trực tiếp trên cùng 1 ảnh.
4. **Tab Nhận diện Video**: Hỗ trợ upload `.mp4`/`.avi`/`.mov`, tùy chỉnh `Frame Stride` tối ưu cho CPU và tải về video kết quả `.mp4`.
5. **Tab Bảng & Biểu đồ Benchmark (Table 2)**: Hiển thị bảng kết quả từ `runs/benchmark_runs/table2_results.csv` kèm biểu đồ tương tác so sánh Baseline và `+ SCALE`.

*(Ngoài ra có thể dùng `Source code/VideoDemo.py` để test nhanh trên video bằng OpenCV; lưu ý cập nhật lại `MODEL_PATH` và `VIDEO_PATH` trong file cho đúng đường dẫn thực tế trước khi chạy.)*

---

## 4. Chuẩn bị dữ liệu & Huấn luyện lại (tùy chọn)

### Bước 1: Tạo file danh sách `train.txt`, `val.txt` trong `data/QY_final_dataset/`

Chạy script `splitdataset.py` trong `Source code/`:

```powershell
cd "Source code"
..\.venv\Scripts\python.exe splitdataset.py
```

Script sẽ đọc `data/QY_final_dataset/annotations/train.json` và `val.json` để tạo `train.txt`, `val.txt` trỏ trực tiếp tới ảnh trong `data/QY_final_dataset/images/` (không cần copy nhân đôi dữ liệu), khớp với cấu hình trong `Source code/data.yaml`.

### Bước 2: Huấn luyện model

Chạy lệnh huấn luyện trong thư mục `Source code/` (hoặc chỉnh sửa tham số trong `Source code/train.bat`):

```powershell
cd "Source code"
..\.venv\Scripts\yolo.exe train data=data.yaml model=yolov12n_best.pt epochs=100 imgsz=512 batch=8 device=0 optimizer=AdamW lr0=0.004 lrf=0.02
```

*(Lưu ý: Nếu máy không có GPU NVIDIA thì đổi `device=0` thành `device=cpu`. Nếu muốn train từ đầu với pretrained gốc kết hợp module SCALE, tham khảo `addModuleScale.py`.)*
