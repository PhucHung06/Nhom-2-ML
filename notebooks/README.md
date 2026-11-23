# Hướng dẫn Train trên Google Colab (`notebooks/`)

Thư mục này chứa Jupyter Notebook dùng để huấn luyện mô hình **PPE Detection (YOLOv12 / YOLO11 + Module SCALE)** trên GPU miễn phí của **Google Colab** (T4 GPU 16GB VRAM).

---

## 1. Chuẩn bị trước khi mở Colab

1. **Đẩy code mới nhất lên GitHub**:
   Đảm bảo bạn đã commit và push `Source code/`, `README.md`, `.gitignore` lên repo `https://github.com/PhucHung06/Nhom-2-ML.git`.
2. **Nén và tải dữ liệu `QY_final_dataset` lên Google Drive**:
   - Trên máy cá nhân, nén thư mục `QY_final_dataset/` thành file **`QY_final_dataset.zip`** (lưu ý khi giải nén phải ra đúng thư mục `QY_final_dataset/images/`, `QY_final_dataset/labels/`, `QY_final_dataset/annotations/`).
   - Upload `QY_final_dataset.zip` lên Google Drive, mặc định đặt tại:
     `MyDrive/ML/QY_final_dataset.zip`
     *(Nếu bạn đặt ở thư mục khác trên Drive, chỉ cần sửa lại biến `DATASET_ZIP_PATH` ở Cell 3 trong notebook.)*

---

## 2. Cách mở và chạy `train_colab.ipynb`

1. Mở [Google Colab](https://colab.research.google.com/).
2. Chọn **File $\rightarrow$ Upload notebook** (hoặc tab **GitHub** $\rightarrow$ dán link `https://github.com/PhucHung06/Nhom-2-ML` $\rightarrow$ chọn `notebooks/train_colab.ipynb`).
3. Bật GPU: Vào **Runtime $\rightarrow$ Change runtime type $\rightarrow$ Hardware accelerator $\rightarrow$ chọn `T4 GPU` $\rightarrow$ Save**.
4. Chạy tuần tự từng cell từ trên xuống dưới:
   - **Bước 1**: Kiểm tra GPU và kết nối Google Drive (`drive.mount`).
   - **Bước 2**: Clone code từ GitHub vào `/content/Nhom-2-ML` và cài các gói phụ thuộc còn thiếu.
   - **Bước 3**: Giải nén `QY_final_dataset.zip` vào `/content/Nhom-2-ML/` và chạy `splitdataset.py` để sinh `train.txt`, `val.txt`.
   - **Bước 4**: Kiểm tra nhanh số lượng ảnh trong `train.txt`, `val.txt`.
   - **Bước 5**: Chạy lệnh train (`YOLOv12n` hoặc `YOLOv12n + SCALE`).
   - **Bước 6**: Đánh giá trên tập `val` và copy toàn bộ kết quả (`runs/`) về Google Drive để tránh mất dữ liệu khi Colab ngắt phiên.

---

## 3. Lưu ý quan trọng & Xử lý lỗi thường gặp

- **Không cài đè `ultralytics` bằng `pip install ultralytics`**:
  Dự án dùng thư mục `Source code/ultralytics/` đã tùy biến để hỗ trợ module `SCALE`. Notebook đã thiết lập `PYTHONPATH=.` khi đứng trong `Source code/` để Python nạp đúng bản local này.
- **Giải nén dữ liệu vào `/content/` thay vì đọc trực tiếp từ Drive**:
  Đọc 12.372 ảnh trực tiếp từ Google Drive qua FUSE rất chậm và dễ timeout I/O. Giải nén vào `/content/` giúp tận dụng SSD cục bộ của Colab.
- **Lỗi tràn VRAM (`CUDA out of memory`)**:
  Giảm `batch=16` xuống `batch=8` hoặc `batch=4` ở Bước 5.
- **Colab bị ngắt kết nối giữa chừng**:
  Nếu bạn đã chạy lại và muốn train tiếp từ checkpoint gần nhất (`last.pt`), đổi `model=yolov12n_best.pt` thành đường dẫn tới `last.pt` và thêm cờ `resume=True`.
- **Tải model về máy để chạy Streamlit (`app.py`)**:
  Sau khi Bước 6 sao lưu xong, lấy file `best.pt` trong `MyDrive/ML/colab_runs/detect/train*/weights/best.pt`, đặt vào `Source code/` trên máy cá nhân và nhập tên file đó vào ô **Đường dẫn Model (.pt)** trên giao diện web.
