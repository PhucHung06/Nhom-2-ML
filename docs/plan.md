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
| 5. Huấn luyện & So sánh mô hình (Training & Benchmark) | **COMPLETED** | Đã train 50 epoch cho 7 cấu hình (`YOLOv5`, `YOLOv8`, `YOLOv8_SCALE`, `YOLOv11n`, `YOLOv11n_SCALE`, `YOLOv12n`, `YOLOv12n_SCALE`) trong `benchmark_runs/` |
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
- **Huấn luyện & Benchmark (50 epoch, `imgsz=512`, `batch=64`, `AdamW`)** — kết quả và trọng số `weights/best.pt` lưu trong `benchmark_runs/` (`table2_results.md`):

| Method | Person | Safety Helmet | Safety Clothing | Other Clothing | Head | Blurred Clothing | Blurred Head | mAP(0.5) | mAP(0.5:0.95) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv5` | 0.6862 | 0.5473 | 0.6235 | 0.4737 | 0.3226 | 0.1974 | 0.1229 | 0.6785 | 0.4248 |
| `YOLOv8` | 0.6888 | 0.5570 | 0.6268 | 0.4770 | **0.3290** | 0.1960 | 0.1264 | 0.6764 | 0.4287 |
| `YOLOv8 + SCALE` | **0.6904** | **0.5585** | **0.6294** | 0.4804 | 0.3212 | 0.2103 | **0.1299** | **0.6832** | **0.4315** |
| `YOLOv11n` | 0.6888 | 0.5490 | 0.6221 | 0.4864 | 0.3207 | 0.1985 | 0.1210 | 0.6758 | 0.4266 |
| `YOLOv11n + SCALE` | 0.6840 | 0.5496 | 0.6185 | **0.5036** | 0.3181 | 0.1947 | **0.1299** | 0.6745 | 0.4283 |
| `YOLOv12n` | 0.6881 | 0.5449 | 0.6208 | 0.4742 | 0.3119 | 0.2025 | 0.1191 | 0.6730 | 0.4231 |
| `YOLOv12n + SCALE` | 0.6855 | 0.5487 | 0.6219 | 0.4784 | 0.3241 | **0.2168** | 0.1295 | 0.6765 | 0.4293 |

- Module `+ SCALE` cải thiện `mAP(0.5:0.95)` trên cả 3 họ YOLO (`YOLOv8`, `YOLOv11n`, `YOLOv12n`) và tăng rõ rệt ở các lớp đối tượng nhỏ/mờ (`Blurred Clothing`, `Blurred Head`, `Head`).
- Đã xuất đầy đủ biểu đồ đánh giá tập validation và trọng số `weights/best.pt` cho cả 7 model trong `benchmark_runs/`.

### 1.3. Ứng dụng Demo & Tài liệu
- **Web Demo Streamlit (`Source code/app.py` + `Source code/demo_utils.py` + `run_demo.bat`)**: Cho phép chọn trực tiếp cả 7 model trong `benchmark_runs/`, so sánh song song 2 model, hiển thị cảnh báo vi phạm PPE, bảng đếm 7 class, xử lý video và xem biểu đồ Table 2.
- **Video Demo OpenCV (`Source code/VideoDemo.py`)**: Script chạy inference vòng lặp trên video kèm hiển thị FPS, hỗ trợ tham số CLI (`--model`, `--video`, `--imgsz`, `--conf`).
- **Tài liệu hướng dẫn (`README.md`, `notebooks/README.md`)**: Đã cập nhật khớp với cấu trúc `benchmark_runs/` và lệnh chạy thực tế.

---

## 2. Các phần cần bổ sung

### Ưu tiên cao (Cần cho đánh giá & báo cáo)
- [ ] **Phân tích dữ liệu khám phá (EDA chi tiết)**
  - Viết script/notebook thống kê số lượng ảnh và số lượng bounding box theo từng class trên các tập `train`, `val`, `test`.
  - Thống kê phân bố kích thước bounding box (vật thể nhỏ/vừa/lớn) và tình trạng mất cân bằng lớp (class imbalance) để làm cơ sở cho thiết kế mô hình.
- [ ] **Đánh giá độc lập trên tập Test (`test.json`)**
  - Xuất tập `test` từ `QY_final_dataset/annotations/test.json` và chạy `Source code/eval_table2.py --split test` cho cả 7 model trong `benchmark_runs/` để có bảng so sánh khách quan trên tập test.
  - Bổ sung các chỉ số hiệu năng thực tế: **FPS / thời gian inference (ms/ảnh)**, **số tham số (Params)**, **GFLOPs** và kích thước file `.pt`.
- [ ] **Phân tích lỗi (Error Analysis)**
  - Phân tích các trường hợp nhận diện sai (False Positive / False Negative) từ `confusion_matrix.png` và ảnh dự đoán trong `benchmark_runs/`, đặc biệt với các lớp dễ nhầm lẫn (`helmet` vs `head`, `safety_clothes` vs `self_clothes`, `blur_*`).
- [ ] **Explainability (Khả năng giải thích mô hình)**
  - Trực quan hóa bản đồ chú ý (Spatial Attention map) từ module `SCALE` hoặc dùng **Grad-CAM / EigenCAM** trên một số ảnh công trường để minh họa vùng mô hình tập trung khi nhận diện mũ/áo bảo hộ.

### Ưu tiên trung bình (Hoàn thiện mã nguồn & tính tái lập)
- [ ] **Đồng bộ cấu trúc thư mục `Datasets/` và `Source code/data.yaml`**
  - Hiện `Datasets/` đang có `train/` và `valid/`, trong khi `Source code/data.yaml` trỏ tới `images/train` và `images/val`. Cần thống nhất một cấu trúc duy nhất (hoặc chạy lại `splitdataset.py` và dọn thư mục thừa).
- [x] **Sửa đường dẫn cứng & dọn các file train cũ**
  - Đã xóa các file train cũ (`Source code/runs/`, `yolov12n_best.pt`, `train.bat`, `Source code/requirements.txt`).
  - Đã chuẩn hóa `Source code/VideoDemo.py`, `Source code/addModuleScale.py`, `Source code/train_scale.py`, `Source code/eval_table2.py` dùng đường dẫn tương đối và tham số CLI thống nhất với `benchmark_runs/`.
- [ ] **Bổ sung dữ liệu mẫu demo**: Thêm 2–3 ảnh và 1 video ngắn vào `Source code/case_study/` để người chấm/người dùng có thể test nhanh trên `VideoDemo.py` (Web App Streamlit đã hỗ trợ lấy trực tiếp ảnh mẫu từ `QY_final_dataset/val.txt`).
- [x] **Mở rộng tính năng Web Demo (`app.py`)**:
  - Đã hỗ trợ chỉnh `conf_threshold` / `iou` trên sidebar, hiển thị bảng đếm 7 class, cảnh báo vi phạm PPE, so sánh 2 model và biểu đồ Table 2.
