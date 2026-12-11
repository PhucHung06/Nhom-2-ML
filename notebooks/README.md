# Hướng dẫn Train & Benchmark trên Google Colab (`notebooks/`)

Thư mục này chứa 5 Jupyter Notebook chạy trực tiếp từ thư mục dự án trên **Google Drive** trên GPU miễn phí của **Google Colab** (`T4 GPU`):

- **`teacher_yolo11x_colab.ipynb`**: Train **1 model duy nhất `YOLO11x` (56.9M tham số)** trên 12.372 ảnh SFCHD rồi dùng chính model đó tự động gắn nhãn chuẩn 7 class cho **2.060 ảnh CCTV VN** (`data/vn_cctv/auto_labeled_yolo11x/`).

- **`auto_label_gdino_colab.ipynb`**: Chạy pipeline 2-Stage Turbo Hybrid (`YOLO11x` + `Grounding DINO Base`) gắn nhãn tự động cho ảnh CCTV trong `data/vn_cctv/frames/images/`, lưu kết quả về `data/vn_cctv/auto_labeled/`.
- **`benchmark_colab.ipynb`**: Huấn luyện nhanh cả **7 model** (`EPOCHS=50`, `IMGSZ=512`), tự động sao lưu về `runs/benchmark_runs/` và xuất bảng **Table 2**.
- **`benchmark_full_scale_colab.ipynb`**: Huấn luyện với kiến trúc **SCALE gốc bài báo (`SCALEFull`, `in_channels=32`)** ở `EPOCHS=100`, ghi trực tiếp checkpoint về `runs/benchmark_runs_scale_paper/` trên Drive để tự động `resume` khi Colab ngắt giữa chừng.
- **`train_colab.ipynb`**: Huấn luyện đơn lẻ 1 model (`YOLOv12n + SCALE` hoặc baseline).

---

## 1. Chuẩn bị trên Google Drive

1. Đảm bảo thư mục dự án trên Google Drive có đủ:
   - `Source code/` (bao gồm `yolov8n_scale.yaml`, `yolo11n_scale.yaml`, `yolov12n_scale.yaml`, `train_scale.py`, `eval_table2.py`, `splitdataset.py`)
   - `data/QY_final_dataset/data.zip` (chứa `images/`, `labels/`, `annotations/` để Colab giải nén trong ~20–30 giây thay vì copy 24.744 file lẻ).
2. Nếu thư mục đang nằm trong **Được chia sẻ với tôi (Shared with me)** trên Google Drive:
   - Chuột phải vào thư mục dự án $\rightarrow$ **Sắp xếp (Organize)** $\rightarrow$ **Thêm lối tắt vào Drive (Add shortcut to Drive)** $\rightarrow$ chọn **Drive của tôi (MyDrive)**.
   *(Colab chỉ truy cập được dữ liệu nằm trong `MyDrive`.)*

---

## 2. Cách mở và chạy trên Google Colab

1. Mở [Google Colab](https://colab.research.google.com/) $\rightarrow$ **File $\rightarrow$ Upload notebook** (hoặc mở trực tiếp file `.ipynb` từ Google Drive bằng **Open with Google Colaboratory**).
2. Bật GPU: **Runtime $\rightarrow$ Change runtime type $\rightarrow$ Hardware accelerator $\rightarrow$ chọn `T4 GPU` $\rightarrow$ Save**.
3. Ở **Bước 2** của notebook, sửa biến `DRIVE_PROJECT_DIR` cho khớp đúng tên thư mục shortcut trong `MyDrive` (mặc định: `"/content/drive/MyDrive/MLggcolab"`).
4. Chạy tuần tự từng cell từ trên xuống dưới:
   - **Bước 1**: Kiểm tra GPU và kết nối Google Drive (`drive.mount`).
   - **Bước 2**: Copy `Source code/` và `data/QY_final_dataset/` sang SSD cục bộ `/content/ML` (nhanh hơn nhiều so với đọc trực tiếp qua Drive) và chạy `splitdataset.py` tạo `train.txt`, `val.txt`.
   - **Bước 3–4**: Huấn luyện model và tự động sao lưu kết quả (`weights/best.pt`, biểu đồ, `results.csv`) ngược về Drive.
   - **Bước 5** *(trên `benchmark_colab.ipynb`)*: Chạy `eval_table2.py` để xuất bảng kết quả ra `runs/benchmark_runs/table2_results.csv` và `table2_results.md`.

---

## 3. Lưu ý quan trọng & Xử lý lỗi thường gặp

- **Không cài đè `ultralytics` bằng `pip install ultralytics`**:
  Dự án dùng thư mục `Source code/ultralytics/` đã tùy biến để hỗ trợ module `SCALE`. Cả 2 notebook đều thiết lập `PYTHONPATH` trỏ vào `/content/ML/Source code` để Python nạp đúng bản local này.
- **Chia nhỏ phiên train khi dùng Colab miễn phí**:
  Trong `benchmark_colab.ipynb`, nếu sợ hết thời gian GPU của một phiên, bạn chỉ cần sửa `SELECTED_MODELS = ["YOLOv5", "YOLOv8"]` ở Bước 4. Các model đã train xong và lưu `weights/best.pt` trên Drive sẽ tự động được bỏ qua ở lần chạy tiếp theo.
- **Lỗi tràn VRAM (`CUDA out of memory`)**:
  Giảm `BATCH = 16` xuống `BATCH = 8` (hoặc `--batch 8`).
- **Tải model về máy để chạy Streamlit (`app.py`)**:
  Lấy file `best.pt` trong thư mục `runs/benchmark_runs/<tên_model>/weights/best.pt` (hoặc `colab_runs/`) trên Drive, đặt vào `Source code/` trên máy cá nhân và nhập tên file vào ô **Đường dẫn Model (.pt)** trên giao diện web.
