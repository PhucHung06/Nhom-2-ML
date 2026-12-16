# Sơ đồ Quy trình Làm việc — PPE Detection (Nhóm 2 - IT3190)

```mermaid
flowchart TD
    subgraph B1["Nhánh 1: Dữ liệu chuẩn SFCHD"]
        SF1["SFCHD gốc (12.372 ảnh, 7 lớp chuẩn)"]
    end

    subgraph B2["Nhánh 2: Thu thập & Gắn nhãn VN CCTV"]
        V["13 Video công trường VN (vid01–vid13)"] --> D["Trích 2.060 ảnh thô -> Lọc còn 1.260 ảnh"]
        D --> S1["Stage 1: YOLO11x (960px + Tile 640px) tìm Person"]
        S1 --> S2["Stage 2: Qwen3-VL-4B (FP16) gắn nhãn PPE"]
        S2 --> PP["Hậu xử lý hình học (bỏ 83 ảnh trống) -> 1.177 ảnh / 13.622 box"]
        PP --> RF["Kiểm duyệt & sửa nhãn thủ công (Roboflow)"]
    end

    subgraph B3["Quy trình Chung"]
        EDA["EDA Thống nhất & Đối chiếu 2 tập (run_eda_both.py -> eda/)"]
        PREP["Tiền xử lý & Chia tập 70/15/15: SFCHD (8.660/1.856/1.856) | VN Temporal Split (823/177/177) + 512px"]
        TR["Train 6 Model YOLO (Baseline vs +SCALE) - Colab T4, 50 ep, 512px"]
        CMP["Đánh giá Table 2 (mAP & AP từng lớp) & So sánh 2 miền"]
        APP["Triển khai Demo cảnh báo PPE (Streamlit app.py)"]
        EDA --> PREP --> TR --> CMP --> APP
    end

    SF1 --> EDA
    RF --> EDA
```

## 7 Class chuẩn (Canonical ID 0–6)

| ID | Class | Mô tả | Số box (VN CCTV) | Tỉ lệ (%) |
| :---: | :--- | :--- | ---: | ---: |
| 0 | `person` | Công nhân / người trong khung hình | 5,251 | 38.55% |
| 1 | `helmet` | Mũ bảo hộ | 2,687 | 19.73% |
| 2 | `self_clothes` | Trang phục thường (không mặc đồ bảo hộ) | 2,694 | 19.78% |
| 3 | `safety_clothes` | Áo / trang phục bảo hộ | 1,902 | 13.96% |
| 4 | `head` | Đầu không đội mũ bảo hộ | 630 | 4.62% |
| 5 | `blur_head` | Vùng đầu bị mờ / che khuất | 219 | 1.61% |
| 6 | `blur_clothes` | Vùng trang phục bị mờ / che khuất | 239 | 1.75% |

## Bản đồ File & Script tương ứng

- **Nhánh 1 (SFCHD 12,372 ảnh):**
  - `Source code/splitdataset.py`: Tiền xử lý, kiểm tra ảnh/nhãn & chia tập 70/15/15 (`seed=42`) Train/Val/Test (8,660 / 1,856 / 1,856 ảnh).
  - `notebooks/benchmark_colab.ipynb`: Notebook train đủ 6 model YOLO trên SFCHD (Colab T4).
  - `runs/benchmark_runs/table2_results.md`: Bảng kết quả Table 2 trên tập SFCHD.
- **Nhánh 2 (VN CCTV 1,177 ảnh):**
  - `Source code/auto_label_person_first.py`: Stage 1 `YOLO11x` COCO (`960px` full-image + `3×3` tile `640px` rescue).
  - `Source code/auto_label_qwen3vl.py`: Stage 2 `Qwen3-VL-4B-Instruct` (FP16, `batch_size=6`) + hậu xử lý hình học 7 class.
  - `notebooks/run_qwen3vl_full_colab.ipynb`: Notebook chạy tự động gắn nhãn toàn bộ 1,260 ảnh trên Colab T4.
  - `Source code/prepare_vn_dataset_and_eda.py`: Tiền xử lý, kiểm tra ảnh/nhãn, chia Temporal Split 70/15/15 theo từng video (823 / 177 / 177 ảnh), sinh 5 biểu đồ EDA + đóng gói `data.zip`.
  - `Source code/run_eda_both.py`: Chạy EDA thống nhất cho cả SFCHD & VN CCTV (`eda/sfchd/`, `eda/vn_cctv/`, `eda/comparison_sfchd_vs_vn_cctv.png`).
  - `notebooks/benchmark_vn_cctv_colab.ipynb`: Notebook train đủ 6 model YOLO trên VN CCTV (Colab T4).
  - `runs/benchmark_vn_cctv/table2_results.md`: Bảng kết quả Table 2 trên tập VN CCTV.
- **Dùng chung (Train, Eval & Demo):**
  - `Source code/train_scale.py`: Script huấn luyện YOLO + module SCALE.
  - `Source code/eval_table2.py`: Script đánh giá và xuất bảng `table2_results.csv` / `table2_results.md`.
  - `Source code/app.py`: Ứng dụng Demo nhận diện & cảnh báo PPE bằng Streamlit.
