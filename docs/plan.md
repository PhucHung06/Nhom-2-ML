# Kế hoạch & Theo dõi Tiến độ Dự án — PPE Detection (Nhóm 2 - ML)

Tài liệu tổng hợp các hạng mục **đã hoàn thành** và **cần bổ sung** cho hệ thống nhận diện trang bị bảo hộ lao động (PPE) sử dụng **YOLOv11 / YOLOv12 + Module SCALE** trên bộ dữ liệu SFCHD (7 class: `person`, `helmet`, `self_clothes`, `safety_clothes`, `head`, `blur_head`, `blur_clothes`).

---

## Tổng quan tiến độ

| Giai đoạn | Trạng thái | Ghi chú |
| :--- | :---: | :--- |
| 1. Thu thập dữ liệu (Data Acquisition) | **COMPLETED** | Đã có bộ dữ liệu SFCHD đầy đủ (12.372 ảnh + nhãn) |
| 2. Chuẩn hóa & Chia tập dữ liệu (Data Preparation) | **COMPLETED** | Đã có script tách tập chuẩn YOLO & `data.yaml` |
| 3. Phân tích dữ liệu khám phá (EDA) | **IN PROGRESS** | Mới có biểu đồ `labels.jpg` tự sinh; cần bổ sung notebook/báo cáo EDA |
| 4. Thiết kế & Tích hợp kiến trúc (SCALE Module) | **COMPLETED** | Đã tích hợp `SCALE` vào `ultralytics/` và chuyển trọng số pretrained |
| 5. Huấn luyện & So sánh mô hình (Training & Benchmark) | **COMPLETED** | Đã train 100 epoch cho 4 cấu hình (`YOLO11n`, `YOLO11n_scale`, `YOLO12n`, `YOLO12n_SCALE`) |
| 6. Đánh giá chuyên sâu & Explainability | **IN PROGRESS** | Đã có kết quả tập val; còn thiếu đánh giá tập `test.json`, phân tích lỗi & trực quan hóa attention |
| 7. Xây dựng Demo & Đóng gói | **COMPLETED** | Đã có Web App Streamlit (`app.py`), `VideoDemo.py`, `README.md` |

---

## 1. Các phần đã hoàn thành

### 1.1. Dữ liệu & Tiền xử lý
- **Bộ dữ liệu gốc (`QY_final_dataset/`)**: 12.372 ảnh, 12.372 file nhãn `.txt` và các file annotation JSON (`all_data.json`, `train.json`, `val.json`, `test.json`).
- **Tách dữ liệu & cấu hình YOLO**:
  - Script `Source code/splitdataset.py` đọc `train.json` / `val.json`, kiểm tra thiếu ảnh/nhãn và copy sang cấu trúc YOLO (`Datasets/images/{train,val}`, `Datasets/labels/{train,val}`).
  - Thư mục `Datasets/` đã chứa `train/` (9.587 ảnh), `valid/` (2.474 ảnh) và file cấu hình `Source code/data.yaml` cho 7 class.

### 1.2. Kiến trúc mô hình & Huấn luyện
- **Module SCALE**:
  - Định nghĩa module `SCALE` (Spatial Attention + Parallel Conv) trong `Source code/SCALE.py`.
  - Tích hợp vào thư mục `Source code/ultralytics/` và viết script `Source code/addModuleScale.py` để map trọng số pretrained từ `yolo12n.pt`.
- **Huấn luyện & Benchmark (100 epoch)** — kết quả lưu trong `Source code/runs/`:

| Model | Precision | Recall | mAP@50 | mAP@50-95 | Thư mục kết quả |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `YOLO11n` | 0.8033 | 0.7035 | **0.7476** | **0.5017** | `Source code/runs/YOLO11n/` |
| `YOLO11n_scale` | 0.7684 | 0.6667 | 0.7081 | 0.4567 | `Source code/runs/YOLO11n_scale/` |
| `YOLO12n` | **0.8056** | **0.7031** | 0.7471 | 0.4969 | `Source code/runs/YOLO12n/` |
| `YOLO12n_SCALE` | 0.7705 | 0.6576 | 0.7069 | 0.4594 | `Source code/runs/YOLO12n_SCALE/` |

- Đã xuất đầy đủ biểu đồ đánh giá tập validation cho cả 4 model (`results.csv`, `results.png`, `confusion_matrix.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `val_batch*_pred.jpg`).

### 1.3. Ứng dụng Demo & Tài liệu
- **Web Demo Streamlit (`Source code/app.py`)**: Hỗ trợ nhận diện ảnh (`.jpg`, `.png`, `.jpeg`) và video (`.mp4`, `.avi`), chọn kích thước đầu vào `imgsz` (`640`, `1024`, `1280`, `1920`), bật/tắt `TTA`, dùng trọng số mặc định `Source code/yolov12n_best.pt`.
- **Video Demo OpenCV (`Source code/VideoDemo.py`)**: Script chạy inference vòng lặp trên video kèm hiển thị FPS.
- **Tài liệu hướng dẫn (`README.md`)**: Đã cập nhật khớp với cấu trúc thư mục và lệnh chạy thực tế.

---

## 2. Các phần cần bổ sung

### Ưu tiên cao (Cần cho đánh giá & báo cáo)
- [ ] **Phân tích dữ liệu khám phá (EDA chi tiết)**
  - Viết script/notebook thống kê số lượng ảnh và số lượng bounding box theo từng class trên các tập `train`, `val`, `test`.
  - Thống kê phân bố kích thước bounding box (vật thể nhỏ/vừa/lớn) và tình trạng mất cân bằng lớp (class imbalance) để làm cơ sở cho thiết kế mô hình.
- [ ] **Đánh giá độc lập trên tập Test (`test.json`)**
  - Xuất tập `test` từ `QY_final_dataset/annotations/test.json` và chạy đánh giá (`yolo val`) cho cả 4 model để có bảng so sánh khách quan (tránh chỉ báo cáo trên tập `val`).
  - Bổ sung các chỉ số hiệu năng thực tế: **FPS / thời gian inference (ms/ảnh)**, **số tham số (Params)**, **GFLOPs** và kích thước file `.pt`.
- [ ] **Phân tích lỗi (Error Analysis) & Lý giải kết quả SCALE**
  - Phân tích các trường hợp nhận diện sai (False Positive / False Negative) từ `confusion_matrix.png` và ảnh dự đoán, đặc biệt với các lớp dễ nhầm lẫn (`helmet` vs `head`, `safety_clothes` vs `self_clothes`, `blur_*`).
  - Giải thích nguyên nhân bản gắn `SCALE` hiện có `mAP` thấp hơn bản gốc (~0.707 vs ~0.747) — ví dụ: lớp `SCALE` khởi tạo ngẫu nhiên cần thêm epoch/chiến lược warmup, `imgsz=512` nhỏ, hoặc chưa freeze backbone ở các epoch đầu — và đề xuất/thử nghiệm hướng cải thiện nếu còn thời gian.
- [ ] **Explainability (Khả năng giải thích mô hình)**
  - Trực quan hóa bản đồ chú ý (Spatial Attention map) từ module `SCALE` hoặc dùng **Grad-CAM / EigenCAM** trên một số ảnh công trường để minh họa vùng mô hình tập trung khi nhận diện mũ/áo bảo hộ.

### Ưu tiên trung bình (Hoàn thiện mã nguồn & tính tái lập)
- [ ] **Đồng bộ cấu trúc thư mục `Datasets/` và `Source code/data.yaml`**
  - Hiện `Datasets/` đang có `train/` và `valid/`, trong khi `Source code/data.yaml` trỏ tới `images/train` và `images/val`. Cần thống nhất một cấu trúc duy nhất (hoặc chạy lại `splitdataset.py` và dọn thư mục thừa).
- [ ] **Sửa đường dẫn cứng trong các script phụ**
  - `Source code/VideoDemo.py`: Sửa `MODEL_PATH` (trỏ về `yolov12n_best.pt`) và `VIDEO_PATH` (sửa lỗi chính tả `case_stude` -> `case_study`).
  - `Source code/train.bat`: Sửa `model=best.pt` thành `model=yolov12n_best.pt` hoặc cấu hình pretrained tương ứng.
  - `Source code/addModuleScale.py`: Chuyển đường dẫn `/yoloPretrained/yolo12n.pt` sang đường dẫn tương đối hoặc tham số CLI.
- [ ] **Bổ sung dữ liệu mẫu demo**: Thêm 2–3 ảnh và 1 video ngắn vào `Source code/case_study/` để người chấm/người dùng có thể test nhanh trên Streamlit.
- [ ] **Mở rộng tính năng Web Demo (`app.py`) *(tùy chọn)***:
  - Cho phép chỉnh `conf_threshold` bằng slider trên sidebar (hiện đang cố định `0.4`).
  - Hiển thị bảng đếm số lượng từng class và cảnh báo vi phạm PPE (ví dụ: phát hiện `head` hoặc `self_clothes`).
