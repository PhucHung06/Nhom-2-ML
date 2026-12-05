# PPE Detection (Nhóm 2 - ML)

Hệ thống nhận diện trang bị bảo hộ lao động (PPE) trên công trường sử dụng **YOLOv12 + Module SCALE** với 7 class:
`person`, `helmet`, `self_clothes`, `safety_clothes`, `head`, `blur_head`, `blur_clothes`.

---

## 1. Cấu trúc thư mục

```text
ML/
├── benchmark_runs/            # Kết quả train 7 model (YOLOv5, YOLOv8, YOLOv8_SCALE, YOLOv11n, YOLOv11n_SCALE, YOLOv12n, YOLOv12n_SCALE) + table2_results.{csv,md}
├── QY_final_dataset/          # Bộ dữ liệu gốc SFCHD (12.372 ảnh + 12.372 nhãn .txt + annotations/ + train.txt/val.txt)
├── Source code/               # Mã nguồn chính
│   ├── app.py                 # Web Demo bằng Streamlit (7 model, so sánh 2 model, benchmark Table 2)
│   ├── demo_utils.py          # Tiện ích nạp model, suy luận, đánh giá PPE và đọc bảng benchmark
│   ├── VideoDemo.py           # Demo nhận diện video bằng OpenCV (hỗ trợ CLI --model, --video)
│   ├── train_scale.py         # Script huấn luyện YOLO / YOLO + SCALE
│   ├── eval_table2.py         # Script đánh giá và xuất bảng Table 2 (CSV & Markdown)
│   ├── addModuleScale.py      # Script chuyển trọng số pretrained sang kiến trúc có module SCALE
│   ├── splitdataset.py        # Script tạo train.txt, val.txt trực tiếp trong QY_final_dataset/
│   ├── SCALE.py               # Định nghĩa tham khảo module SCALE (bài báo gốc)
│   ├── yolov8n_scale.yaml     # Cấu hình YOLOv8n + SCALE (7 class)
│   ├── yolo11n_scale.yaml     # Cấu hình YOLOv11n + SCALE (7 class)
│   ├── yolov12n_scale.yaml    # Cấu hình YOLOv12n + SCALE (7 class)
│   ├── data.yaml              # Cấu hình trỏ trực tiếp tới QY_final_dataset/ và 7 class cho YOLO
│   └── ultralytics/           # Thư mục Ultralytics đã tùy biến (tích hợp module SCALE)
├── notebooks/                 # Notebook train & benchmark trên Google Colab (benchmark_colab.ipynb, train_colab.ipynb)
├── docs/                      # Tài liệu kế hoạch & theo dõi tiến độ (plan.md)
├── run_demo.bat               # Script 1-click khởi chạy Web Demo Streamlit trên Windows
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

**Cách nhanh nhất (1-click trên Windows):** Nhấp đúp file `run_demo.bat` ở thư mục gốc dự án (tự động dùng môi trường `D:\ML\.venv` hoặc `.venv` cục bộ).

Hoặc chạy thủ công từ PowerShell tại thư mục gốc của dự án:

```powershell
cd "Source code"
D:\ML\.venv\Scripts\streamlit.exe run app.py
```

**Các tính năng trên giao diện Web (`http://localhost:8501`):**
1. **Thanh bên trái (Sidebar)**:
   - Chuyển đổi tức thì giữa **7 mô hình** trong `benchmark_runs/` (`YOLOv5`, `YOLOv8`, `YOLOv8 + SCALE`, `YOLOv11n`, `YOLOv11n + SCALE`, `YOLOv12n`, `YOLOv12n + SCALE`) hoặc nhập đường dẫn `.pt` tùy chỉnh.
   - Tùy chỉnh `Input Size (imgsz)` (`512`, `640`, `1024`, `1280`), `Confidence`, `IoU` và bật/tắt `TTA`.
2. **Tab Nhận diện Ảnh**: Chọn nhanh ảnh mẫu từ tập Val SFCHD (có nút lấy ngẫu nhiên) hoặc upload ảnh, xem kết quả kèm cảnh báo vi phạm PPE, bảng đếm 7 class và tốc độ (`ms` / `FPS`).
3. **Tab So sánh 2 Mô hình**: Chạy song song 2 mô hình (có nút chọn nhanh `YOLOv12n vs YOLOv12n + SCALE`, `YOLOv8 vs YOLOv8 + SCALE`, `YOLOv11n vs YOLOv11n + SCALE`) để đối chiếu trực tiếp trên cùng 1 ảnh.
4. **Tab Nhận diện Video**: Hỗ trợ upload `.mp4`/`.avi`/`.mov`, tùy chỉnh `Frame Stride` tối ưu cho CPU và tải về video kết quả `.mp4`.
5. **Tab Bảng & Biểu đồ Benchmark (Table 2)**: Hiển thị bảng kết quả từ `benchmark_runs/table2_results.csv` kèm biểu đồ tương tác so sánh Baseline và `+ SCALE`.

*(Ngoài ra có thể dùng `Source code/VideoDemo.py` để test nhanh trên video bằng OpenCV, ví dụ: `..\.venv\Scripts\python.exe VideoDemo.py --video <đường_dẫn_video.mp4>` — mặc định dùng `../benchmark_runs/YOLOv12n_SCALE/weights/best.pt`.)*

---

## 4. Chuẩn bị dữ liệu & Huấn luyện lại (tùy chọn)

### Bước 1: Tạo file danh sách `train.txt`, `val.txt` trong `QY_final_dataset/`

Chạy script `splitdataset.py` trong `Source code/`:

```powershell
cd "Source code"
..\.venv\Scripts\python.exe splitdataset.py
```

Script sẽ đọc `QY_final_dataset/annotations/train.json` và `val.json` để tạo `train.txt`, `val.txt` trỏ trực tiếp tới ảnh trong `QY_final_dataset/images/` (không cần copy nhân đôi dữ liệu), khớp với cấu hình trong `Source code/data.yaml`.

### Bước 2: Huấn luyện & Đánh giá model

1. **(Nếu train bản `+ SCALE`)** Map trọng số pretrained sang kiến trúc có `SCALE`:

```powershell
cd "Source code"
..\.venv\Scripts\python.exe addModuleScale.py --pretrained yolo12n.pt --yaml yolov12n_scale.yaml --out yolov12n_scale_pretrained.pt
```

2. Chạy huấn luyện bằng `train_scale.py` (tự nhận GPU/CPU, mặc định lưu vào `../benchmark_runs/`):

```powershell
cd "Source code"
..\.venv\Scripts\python.exe train_scale.py --model yolov12n_scale_pretrained.pt --data data.yaml --epochs 50 --imgsz 512 --batch 16 --name YOLOv12n_SCALE
```

3. Đo lại bảng chỉ số Table 2 trên toàn bộ `benchmark_runs/`:

```powershell
cd "Source code"
..\.venv\Scripts\python.exe eval_table2.py
```

*(Để train cả 7 model trên GPU T4 miễn phí của Google Colab, xem hướng dẫn trong [notebooks/README.md](notebooks/README.md) và dùng [notebooks/benchmark_colab.ipynb](notebooks/benchmark_colab.ipynb).)*
