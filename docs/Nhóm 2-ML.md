<div align="center">

&nbsp;

**ĐẠI HỌC BÁCH KHOA HÀ NỘI**  
**TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG**

# BÁO CÁO BÀI TẬP LỚN MÔN HỌC

**IT3190 – Nhập môn Học máy và Khai phá dữ liệu**

## Đề tài: Phát hiện và Giám sát Việc sử dụng Trang bị Bảo hộ Cá nhân (PPE) tại Công trường Xây dựng

*(Detection and Monitoring of Personal Protective Equipment (PPE) Usage at Construction Sites)*

</div>

&nbsp;

- **Giảng viên hướng dẫn:** Nguyễn Thị Kim Anh  
- **Nhóm sinh viên thực hiện (Nhóm 2):**

| STT | Họ và tên | MSSV |
| :---: | :---- | :---- |
| 1 | Hoàng Phúc Hưng | 202416216 |
| 2 | Phạm Ngọc Huy | 202416230 |
| 3 | Đỗ Tràng Minh Quân | 202416320 |
| 4 | Tạ Trung Kiên | 202416251 |
| 5 | Mai Huy Hoàng | 202400046 |

*Hà Nội*

---

## BẢNG PHÂN CÔNG CÔNG VIỆC

| STT | Họ và tên | Nội dung công việc | Tỷ lệ đóng góp |
| :---: | :---- | :---- | :---: |
| 1 | Hoàng Phúc Hưng | Huấn luyện & đánh giá toàn bộ **7 mô hình trên tập SFCHD** (`YOLOv5`, `YOLOv8`, `YOLOv8 + SCALE`, `YOLOv11n`, `YOLOv11n + SCALE`, `YOLOv12n`, `YOLOv12n + SCALE`); điều phối quy trình, gắn nhãn VN CCTV và tổng hợp báo cáo | 20% |
| 2 | Phạm Ngọc Huy | Huấn luyện & đánh giá `YOLOv5`, `YOLOv8` trên tập **VN CCTV** (2 mô hình); thực hiện EDA và đối chiếu dữ liệu (SFCHD, VN CCTV) | 20% |
| 3 | Đỗ Tràng Minh Quân | Tập trung tích hợp, tinh chỉnh mô-đun **SCALE** (cấu hình `in_channels`, kiến trúc YAML); huấn luyện & đánh giá `YOLOv8 + SCALE`, `YOLOv11n` trên tập **VN CCTV** (2 mô hình) | 20% |
| 4 | Tạ Trung Kiên | Tiền xử lý & làm sạch dữ liệu (SFCHD, VN CCTV — Temporal Split 70/15/15, chuẩn hóa nhãn YOLO); huấn luyện & đánh giá `YOLOv11n + SCALE`, `YOLOv12n` trên tập **VN CCTV** (2 mô hình) | 20% |
| 5 | Mai Huy Hoàng | Huấn luyện & đánh giá `YOLOv12n + SCALE` trên tập **VN CCTV** (1 mô hình); xây dựng Web Demo Streamlit (`app.py`), phân tích lỗi và hoàn thiện tài liệu | 20% |

---

## QUY TRÌNH LÀM VIỆC TỔNG THỂ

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
        TR["Train 7 Model YOLO (Baseline vs +SCALE) - Colab T4, 50 ep, 512px"]
        CMP["Đánh giá Table 2 (mAP & AP từng lớp) & So sánh 2 miền"]
        APP["Triển khai Demo cảnh báo PPE (Streamlit app.py)"]
        EDA --> PREP --> TR --> CMP --> APP
    end

    SF1 --> EDA
    RF --> EDA
```

&nbsp;

---

## MỤC LỤC

- **I. Mở đầu và tổng quan bài toán**  
  - 1.1 Xác định bài toán  
  - 1.2 Ý nghĩa thực tiễn  
  - 1.3 Mục tiêu hướng đến  
  - 1.4 Phân tích phân bố nhãn  
  - 1.5 Lựa chọn độ đo đánh giá  
- **II. Khám phá và mô tả dữ liệu (EDA)**  
  - II.1 Thống kê mô tả & Phân bố 7 lớp (SFCHD vs VN CCTV)  
  - II.2 Biểu đồ đối chiếu & Tổng kết nhận xét  
- **III. Tiền xử lý và làm sạch dữ liệu**  
  - III.1 Tiền xử lý tập dữ liệu SFCHD (12.372 ảnh)  
  - III.2 Tiền xử lý tập dữ liệu VN CCTV (1.177 ảnh — Dữ liệu nhóm)  
- **IV. Xây dựng và đánh giá các mô hình**  
  - 4.1 Tổng quan kiến trúc YOLO và sự tiến hóa qua các phiên bản  
  - 4.2 Phương pháp đề xuất — Mô-đun SCALE  
  - 4.3 Thiết lập thực nghiệm & Độ phức tạp tính toán  
  - 4.4 Mô hình Baseline (`YOLOv5`, `YOLOv8`)  
  - 4.5 Mô hình `YOLOv8 + SCALE`  
  - 4.6 Mô hình `YOLOv11n` & `YOLOv11n + SCALE`  
  - 4.7 Mô hình `YOLOv12n` & `YOLOv12n + SCALE`  
- **V. So sánh kết quả các mô hình học máy trên bộ dữ liệu kiểm tra**  
  - 5.1 Tổng hợp các chỉ số đánh giá trên tập kiểm tra  
  - 5.2 Phân tích và so sánh hiệu năng mô hình  
  - 5.3 Nghiên cứu tình huống & Phát hiện quan trọng  
- **VI. Kết luận**  
  - 6.1 Những khám phá mới từ quá trình huấn luyện mô hình  
  - 6.2 Những khó khăn trong quá trình huấn luyện và cách vượt qua  
  - 6.3 Hạn chế của nghiên cứu  
  - 6.4 Kết luận chung & Hướng phát triển  
- **TÀI LIỆU THAM KHẢO**

---

## I. Mở đầu và tổng quan bài toán

- **Nguồn dữ liệu (2 tập dữ liệu đối chứng):**  
  1. **SFCHD** (*Safety Clothing and Helmet Detection*): **12.372 ảnh** camera công trường (tập chuẩn quốc tế quy mô lớn, công bố kèm nghiên cứu \[1\]).  
  2. **VN CCTV** (*Tự thu thập & gắn nhãn*): **1.177 ảnh** (13.622 box) trích từ 13 video camera giám sát công trường tại Việt Nam, dùng để kiểm chứng khả năng tổng quát hóa ở bối cảnh thực tế trong nước.  
- **Mục tiêu đối chiếu:** So sánh hiệu năng giữa **mô hình gốc (Baseline)** và **mô hình tích hợp `+ SCALE`** đồng thời trên **cả 2 tập dữ liệu** (`SFCHD` và `VN CCTV`).  
- **Ứng dụng triển khai (Demo):** Giao diện Web **Streamlit** (`Source code/app.py`, khởi chạy qua `run_demo.bat`), hỗ trợ nhận diện PPE trên ảnh/video bằng cả 7 mô hình và cảnh báo trạng thái tuân thủ bảo hộ.

### 1.1 Xác định bài toán

- **Bài toán:** Phát hiện đối tượng (Object Detection) theo thời gian thực các trang bị bảo hộ cá nhân (PPE) tại công trường xây dựng và nhà máy công nghiệp.  
- **3 rào cản kỹ thuật chính ngoài thực tế (*in-the-wild*):**  
  1. **Chiếu sáng khắc nghiệt:** Thiếu sáng (ca đêm, hầm ngầm) và dư sáng/chói lóa (đèn pha, nắng gắt) làm mờ kết cấu và màu sắc đồ bảo hộ.  
  2. **Nền ảnh lộn xộn:** Máy móc, giàn giáo, vật liệu dễ gây nhận diện sai (*false positive*).  
  3. **Đối tượng nhỏ đa tỉ lệ:** Camera đặt trên cao khiến mũ/đầu/trang phục chỉ chiếm vài pixel.

### 1.2 Ý nghĩa thực tiễn

- Thay thế giám sát thủ công tốn nhân lực và dễ bỏ sót, giúp cảnh báo vi phạm PPE liên tục 24/7.  
- Giảm tai nạn lao động và nâng cao hiệu quả quản lý an toàn tại công trường/nhà máy.

### 1.3 Mục tiêu hướng đến

- **Mục tiêu cụ thể:**  
  - Tích hợp mô-đun **SCALE** (*Spatial and Channel Attention-based Low-light Enhancement*) dạng cắm-và-chạy (*plug-and-play*) vào các thế hệ YOLO (`v5`, `v8`, `v11n`, `v12n`).  
  - Đánh giá định lượng (`mAP`) và định tính (thiếu sáng, chói lóa, vật thể mờ/nhỏ) giữa bản gốc và bản `+ SCALE` trên cả 2 tập dữ liệu `SFCHD` và `VN CCTV`.  
  - Triển khai hoàn chỉnh ứng dụng Web Demo nhận diện & cảnh báo PPE trên **Streamlit** (`Source code/app.py`).  
- **Phạm vi bài toán:**  
  - **Đầu vào:** Ảnh/luồng video từ camera giám sát công trường.  
  - **Đầu ra:** Tọa độ bounding box và nhãn thuộc **7 phân lớp**: `Person` (Người), `Safety Helmet` (Mũ BH), `Safety Clothing` (Áo BH), `Other Clothing` (Áo khác), `Head` (Đầu), `Blurred Clothing` (Áo mờ), `Blurred Head` (Đầu mờ).

### 1.4 Phân tích phân bố nhãn

Tổng hợp số lượng bounding box và tỉ lệ (%) của **7 phân lớp** trên cả 2 tập dữ liệu:

| Class | SFCHD (50.552 box) | VN CCTV (13.622 box) |
| :---- | ----: | ----: |
| `person` | 17.009 (33,65%) | 5.251 (38,55%)&nbsp; |
| `safety_clothes` | 14.812 (29,30%) | 1.902 (13,96%) |
| `helmet` | 14.297 (28,28%) | 2.687 (19,73%) |
| `self_clothes` | 779 (1,54%) | 2.694 (19,78%) |
| `head` | 1.199 (2,37%) | 630 (4,62%) |
| `blur_clothes` | 1.323 (2,62%) | 239 (1,75%) |
| `blur_head` | 1.133 (2,24%) | 219 (1,61%) |

Mất cân bằng lớp: Nhóm phổ biến (person, helmet, safety\_clothes) chiếm \>91% trên SFCHD và \>72% trên VN CCTV; nhóm hiếm/mờ (head, blur\_head, blur\_clothes) chỉ chiếm \~7–8% ở cả 2 tập.

- **Khác biệt giữa 2 miền:** `self_clothes` chỉ chiếm **1,54%** ở SFCHD nhưng đạt **19,78%** ở VN CCTV, phản ánh thực tế công nhân mặc thường phục nhiều hơn trong dữ liệu tự thu thập *(chi tiết phân tích xem Phần II)*.

### 1.5 Lựa chọn độ đo đánh giá

- **$\text{IoU}$ (*Intersection over Union*):** Tỉ lệ giao trên hợp giữa bounding box dự đoán (${B}_{p}$) và nhãn thực (${B}_{gt}$), dùng làm ngưỡng xác định $TP/FP$: $$\text{IoU} = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$$  
- **Precision ($P$):** Tỉ lệ dự đoán đúng trên tổng số dự đoán dương: $$P=\frac{TP}{TP+FP}$$  
- **Recall ($R$):** Tỉ lệ phát hiện đúng trên tổng số đối tượng thực tế: $$R=\frac{TP}{TP+FN}$$  
- **$\text{mAP}(0.5)$:** Trung bình $AP$ trên $N$ phân lớp tại ngưỡng $\text{IoU} = 0.50$: $$\text{mAP} = \frac{1}{N} \sum_{i=1}^{N} AP_i, \quad AP = \int_0^1 p(r)\,dr$$
- **$\text{mAP}(0.5:0.95)$ & $\text{AP}_{0.5:0.95}$ từng lớp:** Trung bình $\text{mAP}$ trên 10 ngưỡng $\text{IoU}$ từ $0.50$ đến $0.95$ (bước nhảy $0.05$), đánh giá chặt chẽ độ chính xác định vị; đồng thời báo cáo $\text{AP}_{0.5:0.95}$ riêng cho từng lớp để theo dõi các lớp hiếm/nhỏ (`blur_head`, `blur_clothes`, `head`): $$\text{mAP}_{0.5:0.95} = \frac{1}{10} \sum_{k=0}^{9} \text{mAP}_{0.5 + 0.05k}$$
- **Lý do lựa chọn:** Bài toán phát hiện đối tượng cần đồng thời phân loại và định vị trên nền ảnh rộng nên không dùng Accuracy; thay vào đó, $P$ và $R$ cân bằng giữa giảm báo động giả và tránh bỏ sót vi phạm an toàn, $\text{mAP}(0.5)$ và $\text{mAP}(0.5:0.95)$ chuẩn hóa so sánh theo YOLO/COCO và kiểm tra chặt độ định vị vật thể nhỏ, còn $\text{AP}_{0.5:0.95}$ từng lớp tránh bị lớp phổ biến che lấp hiệu năng của các lớp hiếm/mờ.

---

## II. Khám phá và mô tả dữ liệu (EDA)

Quá trình EDA được thực hiện thống nhất trên cùng bộ chỉ tiêu (toàn vẹn dữ liệu, phân bố 7 lớp, kích thước đối tượng, độ sáng, mật độ box và tương quan) cho cả 2 tập dữ liệu **SFCHD** và **VN CCTV**, làm căn cứ cho các quyết định tiền xử lý ở Phần III và thiết kế mô-đun **SCALE** ở Phần IV.

### II.1 Thống kê mô tả & Phân bố 7 lớp (SFCHD vs VN CCTV)

*(Lưu ý: Với **VN CCTV**, EDA được thực hiện sau bước trích khung hình, gắn nhãn tự động 2 giai đoạn, hậu xử lý và kiểm duyệt trên Roboflow để có tập nhãn hoàn chỉnh).*

| Chỉ tiêu | SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh — Dữ liệu nhóm) |
| :---- | :---: | :---: |
| **Tổng ảnh (`Train` / `Val` / `Test`)** | **12.372** (`8.660` / `1.856` / `1.856`) | **1.177** (`823` / `177` / `177` — từ 13 video `vid01–vid13`) |
| **Tổng Box (`TB` / `Median` mỗi ảnh)** | **50.552** (`4,09` / `3,0`) | **13.622** (`11,57` / `9,0` — đông gấp \~2,8 lần) |
| **Toàn vẹn ảnh & nhãn** | **0 lỗi** | **0 lỗi** |
| **Độ phân giải** | 2 loại (`1280×704`: 11.348; `1920×1080`: 1.024) | 8 loại (chủ yếu `1280×720`, `1920×888`, `1920×1080`) |
| **Độ sáng TB (0–255)** | **119,3** (`<90`: 3,66%; `>195`: 0,58%) | **115,8** (`<90`: 14,70%; `>195`: 0,59%) |

- **Phân bố 7 lớp & Tỉ lệ đối tượng nhỏ (`Small < 32² px`):**

| Class | SFCHD (12.372 ảnh) — Tổng / Tỉ lệ / Small | VN CCTV (1.177 ảnh) — Tổng / Tỉ lệ / Small |
| :---- | :---: | :---: |
| `person` | 17.009 (33,65%) — Small: 3,2% | 5.251 (38,55%) — Small: 10,2% |
| `safety_clothes` | 14.812 (29,30%) — Small: 17,8% | 1.902 (13,96%) — Small: 11,9% |
| `helmet` | 14.297 (28,28%) — Small: 56,9% | 2.687 (19,73%) — Small: 41,7% |
| `self_clothes` | 779 (1,54%) — Small: 9,1% | 2.694 (19,78%) — Small: 20,8% |
| `head` | 1.199 (2,37%) — Small: 79,8% | 630 (4,62%) — Small: 24,8% |
| `blur_clothes` | 1.323 (2,62%) — Small: 56,7% | 239 (1,75%) — Small: 52,3% |
| `blur_head` | 1.133 (2,24%) — Small: 95,7% | 219 (1,61%) — Small: 55,7% |

### II.2 Biểu đồ đối chiếu & Tổng kết nhận xét

| SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh) |
| :---: | :---: |
| ![Phân bố 7 class SFCHD](../eda/sfchd/01_class_distribution.png) | ![Phân bố 7 class VN CCTV](../eda/vn_cctv/01_class_distribution.png) |
| ![Kích thước bbox SFCHD](../eda/sfchd/02_bbox_size_distribution.png) | ![Kích thước bbox VN CCTV](../eda/vn_cctv/02_bbox_size_distribution.png) |
| ![Mật độ box trên ảnh SFCHD](../eda/sfchd/03_boxes_per_image.png) | ![Mật độ box trên ảnh VN CCTV](../eda/vn_cctv/03_boxes_per_image.png) |
| ![Phân bố độ sáng SFCHD](../eda/sfchd/04_brightness_distribution.png) | ![Phân bố độ sáng VN CCTV](../eda/vn_cctv/04_brightness_distribution.png) |
| ![Bản đồ nhiệt vị trí tâm SFCHD](../eda/sfchd/05_spatial_heatmap.png) | ![Bản đồ nhiệt vị trí tâm VN CCTV](../eda/vn_cctv/05_spatial_heatmap.png) |
| ![Ma trận đồng xuất hiện SFCHD](../eda/sfchd/06_cooccurrence_matrix.png) | ![Ma trận đồng xuất hiện VN CCTV](../eda/vn_cctv/06_cooccurrence_matrix.png) |

![Phân bố ảnh theo Video VN CCTV](../eda/vn_cctv/07_video_distribution.png) ![So sánh trực tiếp SFCHD và VN CCTV](../eda/comparison_sfchd_vs_vn_cctv.png)

- **Tổng kết nhận xét từ EDA:**  
  - **Đối tượng nhỏ chiếm tỉ lệ cao** ở cả 2 tập (`helmet` 41,7–56,9%, `blur_head` 55,7–95,7%) → giữ `imgsz = 512` và dùng nhánh *Spatial Attention* của **SCALE**.  
  - **Mất cân bằng & lệch miền (*domain shift*):** `self_clothes` tăng từ **1,54%** (SFCHD) lên **19,78%** (VN CCTV); 2 lớp mờ chỉ chiếm \~1,6–2,6% → đánh giá $\text{AP}_{0.5:0.95}$ từng lớp bên cạnh mAP tổng.  
  - **Mật độ đông, thiếu sáng & lệch video ở VN CCTV:** Trung bình `11,57` box/ảnh, `14,70%` ảnh `<90` (cao gấp \~4 lần SFCHD `3,66%`), `vid11` chiếm 299 ảnh (`vid09–vid10` chỉ 12–14 ảnh) → dùng **Temporal Split** 70/15/15 từng video chống rò rỉ dữ liệu.

---

## III. Tiền xử lý và làm sạch dữ liệu

Dựa trên các phát hiện từ Phần II, dữ liệu ở cả 2 tập được chuẩn hóa về cùng định dạng YOLO 7 lớp và kích thước đầu vào `512×512`, nhưng áp dụng chiến lược chia tập và làm sạch phù hợp với đặc thù từng nguồn dữ liệu (**SFCHD** gộp `train.json` \+ `val.json` chia 70/15/15 với `seed=42`; **VN CCTV** trải qua chặng tạo nhãn 2 giai đoạn trước EDA và *Temporal Split* chống rò rỉ khung hình).

```mermaid
flowchart LR
    subgraph EDA["Phát hiện từ EDA (Phần II)"]
        E1["Đa độ phân giải (8 loại) + nhiều box nhỏ (<32px)"]
        E2["Khung hình liên tiếp từ 13 video VN CCTV"]
        E3["Mất cân bằng lớp hiếm (1,6–2,6%) + phân bố rộng ngang"]
    end

    subgraph PREP["Quyết định Tiền xử lý & Chuẩn hóa (Phần III)"]
        P1["Chuẩn hóa tọa độ YOLO [0,1] + Resize 512x512"]
        P2["VN: Temporal Split 70/15/15 từng video | SFCHD: Split 70/15/15 (seed=42)"]
        P3["Giữ phân bố tự nhiên + Augmentation Ultralytics + Đánh giá AP từng lớp"]
    end

    E1 --> P1
    E2 --> P2
    E3 --> P3
```

&nbsp;

### III.1 Tiền xử lý tập dữ liệu SFCHD (12.372 ảnh)

- **Chia tập & Kiểm tra toàn vẹn (`splitdataset.py`):** Gộp danh sách từ `train.json` và `val.json`, kiểm tra tồn tại song song file ảnh và file nhãn YOLO rồi chia ngẫu nhiên cố định (`seed=42`) để tạo `train.txt` (**8.660 ảnh**, 70%), `val.txt` (**1.856 ảnh**, 15%) và `test.txt` (**1.856 ảnh**, 15%, khai báo trong `data.yaml`), giữ nguyên tỉ lệ phân bố 7 lớp \~70/15/15 với **0 lỗi** toàn vẹn.  
- **Chuẩn hóa đầu vào & Xử lý mất cân bằng (`train_scale.py`):**  
  - **Nhãn & Kích thước:** Tọa độ YOLO chuẩn hóa `[0, 1]` theo 7 lớp chuẩn (`data.yaml`); ảnh đầu vào resize `512×512` (thay cho `640` để giảm tải VRAM cho SCALE nhưng vẫn giữ chi tiết đối tượng nhỏ).  
  - **Augmentation & Mất cân bằng:** Dùng pipeline augmentation chuẩn của Ultralytics khi huấn luyện; giữ nguyên phân bố tự nhiên (không oversample) và theo dõi $\text{AP}_{0.5:0.95}$ riêng cho các lớp hiếm (`self_clothes`, `blur_head`, `head`, `blur_clothes`).

### III.2 Tiền xử lý tập dữ liệu VN CCTV (1.177 ảnh — Dữ liệu nhóm)

Pipeline gồm **2 chặng** (`auto_label_person_first.py`, `auto_label_qwen3vl.py`, `prepare_vn_dataset_and_eda.py`):

- **Chặng 1 — Chuẩn bị & gắn nhãn (trước EDA):**  
  1. **Trích khung hình:** 13 video → 2.060 ảnh thô → lọc ảnh mờ/trùng/không có người còn 1.260 ảnh.  
  2. **Gắn nhãn tự động 2 giai đoạn:** `YOLO11x` (COCO, ảnh đầy đủ `960px` \+ tile `3×3` `640px`) tìm `person` → `Qwen3-VL-4B` phân loại PPE trên từng crop thành 7 lớp chuẩn.  
  3. **Hậu xử lý hình học:** tối đa 1 đầu \+ 1 áo/người; bỏ box có `w, h ≤ 0`; loại 83 ảnh trống → còn **1.177 ảnh**.  
  4. **Kiểm duyệt thủ công (Roboflow):** Nhóm rà soát trực quan, chỉnh sửa box lệch hoặc bổ sung nhãn sót trên Roboflow để đảm bảo chất lượng ground truth.  
- **Chặng 2 — Tiền xử lý huấn luyện (dựa trên kết quả EDA):**  
  1. **Kiểm tra toàn vẹn:** đảm bảo đủ file nhãn YOLO (không thiếu/rỗng) và đóng gói `data.zip` (457 MB, qua `testzip()`).  
  2. **Chia tập:** *Temporal Split* 70/15/15 theo từng video (70% khung đầu → Train, 15% giữa → Val, 15% cuối → Test): **823 Train / 177 Val / 177 Test** (10.677 / 1.338 / 1.607 box), chống rò rỉ dữ liệu giữa các khung liên tiếp.  
  3. **Đầu vào & mất cân bằng:** chuẩn hóa tọa độ YOLO `[0, 1]`, resize `512×512` và dùng augmentation chuẩn của Ultralytics khi train; giữ nguyên phân bố tự nhiên (không oversample) và theo dõi AP riêng cho lớp hiếm (`blur_head`, `blur_clothes`, `head`).

---

## IV. Xây dựng và đánh giá các mô hình

### 4.1 Tổng quan kiến trúc YOLO và sự tiến hóa qua các phiên bản

Họ mô hình **YOLO** (*You Only Look Once*) định hình lại lĩnh vực phát hiện đối tượng thời gian thực thông qua cơ chế phát hiện một giai đoạn (*One-Stage Detector*). Khác với các phương pháp hai giai đoạn truyền thống (như Faster R-CNN) vốn tạo ra các vùng đề xuất (*Region Proposals*) trước khi phân loại, YOLO chuyển đổi bài toán phát hiện đối tượng thành một bài toán hồi quy đơn nhất: ảnh đầu vào được chia thành lưới ô ($S \times S$), và mô hình dự đoán đồng thời tọa độ khung bao (*bounding box*) cùng phân phối xác suất phân lớp cho toàn bộ các đối tượng trong duy nhất một lần truyền thẳng (*single forward pass*). Cơ chế này mang lại tốc độ suy luận vượt bậc, đáp ứng yêu cầu cảnh báo an toàn thời gian thực 24/7 tại các công trường xây dựng.

Trong bài toán giám sát PPE, kiến trúc tổng quát của YOLO bao gồm **3 thành phần cốt lõi**:

- **Backbone (Mạng xương sống):** Đảm nhiệm việc trích xuất các đặc trưng phân cấp từ ảnh thô. Các tầng nông trích xuất thông tin hình học, đường biên mũ bảo hộ và màu sắc áo phản quang; trong khi các tầng sâu trích xuất đặc trưng ngữ nghĩa mức cao về tư thế và sự hiện diện của công nhân. Đây chính là vị trí lý tưởng để cấy ghép mô-đun **SCALE** (ngay sau các khối tích chập cấp thấp) nhằm thanh lọc nhiễu ảnh và khôi phục tín hiệu thiếu sáng trước khi lan truyền sâu hơn.
- **Neck (Phần cổ):** Cấu trúc dạng Kim tự tháp Đặc trưng (*FPN/PANet*), thực hiện nhiệm vụ tổng hợp và hợp nhất đặc trưng đa tỉ lệ (*multi-scale feature fusion*) theo cả hai chiều từ trên xuống và từ dưới lên. Khối này giữ vai trò sống còn trong việc phát hiện mũ bảo hộ hoặc các đầu người bị che khuất ở tỷ lệ điểm ảnh cực nhỏ khi camera an ninh được bố trí từ các góc bao quát trên cao.
- **Head (Phần đầu):** Thực hiện các nhánh dự đoán cuối cùng bao gồm phân loại 7 lớp PPE (`Person`, `Safety Helmet`, `Safety Clothing`, `Other Clothing`, `Head`, `Blurred Clothing`, `Blurred Head`), hồi quy tọa độ khung bao $(x, y, w, h)$ và điểm tin cậy phát hiện (*confidence score / IoU score*).

![Hình 1: Kiến trúc tổng quát mạng YOLO](images/yolo_architecture.jpg) *Hình 1: Kiến trúc tổng quát của họ mô hình YOLO (Backbone, Neck/FPN, Head và hàm mất mát).*

Bảng dưới đây tổng hợp và so sánh chi tiết sự tiến hóa kiến trúc qua 4 thế hệ YOLO tiêu biểu được ứng dụng và khảo sát trong nghiên cứu này:

| Phiên bản | Đặc trưng kiến trúc cốt lõi | Cơ chế phát hiện & Trích xuất đặc trưng | Ý nghĩa đối với bài toán giám sát PPE |
| :--- | :--- | :--- | :--- |
| **`YOLOv5`** | Sử dụng khối `C3` (*Cross Stage Partial Bottleneck* với 3 Conv), tích hợp `SPPF` (*Spatial Pyramid Pooling - Fast*). | Cơ chế *Anchor-Based* (dựa trên các khung neo tiền định sẵn); ghép chung đầu phân loại và định vị tọa độ. | Đóng vai trò đường cơ sở (*baseline*) ổn định, chi phí tính toán thấp (`mAP(0.5) = 0.6785` trên SFCHD); tuy nhiên gặp khó khăn với đối tượng nhỏ/mờ nhòe (`Blur Head: 0.1229` trên SFCHD; `Recall = 0.2756` trên VN CCTV) do sự phụ thuộc cứng nhắc vào kích thước khung neo cố định. |
| **`YOLOv8`** | Thay thế khối `C3` bằng khối `C2f` (tăng số lượng đường truyền gradient chéo); loại bỏ hoàn toàn khung neo (*Anchor-Free*). | Đầu phát hiện tách rời (*Decoupled Head*) độc lập giữa bài toán phân lớp và định vị; cơ chế phân bổ mẫu động *Task-Aligned Assigner*. | Tăng tốc độ hội tụ và độ linh hoạt khi đối tượng PPE thay đổi kích thước liên tục; dẫn đầu trên VN CCTV (`mAP(0.5) = 0.3282`) và kết hợp rất mượt mà với mô-đun **SCALE**, giúp `YOLOv8 + SCALE` đạt hiệu năng cao nhất trên SFCHD (`mAP(0.5) = 0.6832`, `mAP(0.5:0.95) = 0.4315`) và dẫn đầu 2 lớp vùng đầu nhỏ trên VN CCTV (`Helmet: 0.1900`, `Head: 0.0815`). |
| **`YOLOv11n`** | Cải tiến khối trích xuất `C3k2` (kết hợp các phép tích chập nhân nhỏ linh hoạt); tích hợp mô-đun `C2PSA` (`C2f` với *Pyramid Spatial Attention*). | Tối ưu hóa sâu đường truyền đặc trưng; loại bỏ các tích chập dư thừa để duy trì số lượng FLOPS tối thiểu. | Hiệu năng tính toán tối ưu (`6.5` GFLOPS); khi kết hợp **SCALE** đạt `Other Cl.: 0.5036` và `Blur Head: 0.1299` trên SFCHD, đồng thời cải thiện đều cả `mAP(0.5)` (`0.3082 → 0.3151`) và `mAP(0.5:0.95)` (`0.1497 → 0.1530`) trên VN CCTV. |
| **`YOLOv12n`** | Chuyển dịch sang kiến trúc lấy cơ chế chú ý làm trung tâm (*Attention-Centric*); triển khai *Area Attention* (`A2C2f`) và khối `R-ELAN` (*Residual Efficient Layer Aggregation Network*). | Thay thế các lớp tích chập cục bộ bằng các khối cơ chế chú ý vùng nhằm khai thác mối liên hệ ngữ cảnh toàn cục nhưng kiểm soát độ phức tạp ở mức tuyến tính. | Nhẹ nhất (`6.3` GFLOPS); trên tập đủ lớn (**SFCHD**), `+ SCALE` giúp tăng cả 2 chỉ số `mAP` (`mAP(0.5:0.95)` từ `0.4231 → 0.4293`) và cải thiện rõ các lớp mờ (`Blur Cl.` dẫn đầu `0.2168`, `Blur Head` từ `0.1191 → 0.1295`); tuy nhiên trên tập nhỏ (**VN CCTV**) dễ bị giảm Recall khi giới hạn `in_channels = 8`. |

### 4.2 Phương pháp đề xuất — Mô-đun SCALE

Họ mô hình **YOLO** (*You Only Look Once*) định hình lại lĩnh vực phát hiện đối tượng thời gian thực thông qua cơ chế phát hiện một giai đoạn (*One-Stage Detector*). Khác với các phương pháp hai giai đoạn truyền thống (như Faster R-CNN) vốn tạo ra các vùng đề xuất (*Region Proposals*) trước khi phân loại, YOLO chuyển đổi bài toán phát hiện đối tượng thành một bài toán hồi quy đơn nhất: ảnh đầu vào được chia thành lưới ô ($S \times S$), và mô hình dự đoán đồng thời tọa độ khung bao (*bounding box*) cùng phân phối xác suất phân lớp cho toàn bộ các đối tượng trong duy nhất một lần truyền thẳng (*single forward pass*). Cơ chế này mang lại tốc độ suy luận vượt bậc, đáp ứng yêu cầu cảnh báo an toàn thời gian thực 24/7 tại các công trường xây dựng.

Trong bài toán giám sát PPE, kiến trúc tổng quát của YOLO bao gồm **3 thành phần cốt lõi**:

- **Backbone (Mạng xương sống):** Đảm nhiệm việc trích xuất các đặc trưng phân cấp từ ảnh thô. Các tầng nông trích xuất thông tin hình học, đường biên mũ bảo hộ và màu sắc áo phản quang; trong khi các tầng sâu trích xuất đặc trưng ngữ nghĩa mức cao về tư thế và sự hiện diện của công nhân. Đây chính là vị trí lý tưởng để cấy ghép mô-đun **SCALE** (ngay sau các khối tích chập cấp thấp) nhằm thanh lọc nhiễu ảnh và khôi phục tín hiệu thiếu sáng trước khi lan truyền sâu hơn.
- **Neck (Phần cổ):** Cấu trúc dạng Kim tự tháp Đặc trưng (*FPN/PANet*), thực hiện nhiệm vụ tổng hợp và hợp nhất đặc trưng đa tỉ lệ (*multi-scale feature fusion*) theo cả hai chiều từ trên xuống và từ dưới lên. Khối này giữ vai trò sống còn trong việc phát hiện mũ bảo hộ hoặc các đầu người bị che khuất ở tỷ lệ điểm ảnh cực nhỏ khi camera an ninh được bố trí từ các góc bao quát trên cao.
- **Head (Phần đầu):** Thực hiện các nhánh dự đoán cuối cùng bao gồm phân loại 7 lớp PPE (`Person`, `Safety Helmet`, `Safety Clothing`, `Other Clothing`, `Head`, `Blurred Clothing`, `Blurred Head`), hồi quy tọa độ khung bao $(x, y, w, h)$ và điểm tin cậy phát hiện (*confidence score / IoU score*).

Bảng dưới đây tổng hợp và so sánh chi tiết sự tiến hóa kiến trúc qua 4 thế hệ YOLO tiêu biểu được ứng dụng và khảo sát trong nghiên cứu này:

| Phiên bản | Đặc trưng kiến trúc cốt lõi | Cơ chế phát hiện & Trích xuất đặc trưng | Ý nghĩa đối với bài toán giám sát PPE |
| :--- | :--- | :--- | :--- |
| **`YOLOv5`** | Sử dụng khối `C3` (*Cross Stage Partial Bottleneck* với 3 Conv), tích hợp `SPPF` (*Spatial Pyramid Pooling - Fast*). | Cơ chế *Anchor-Based* (dựa trên các khung neo tiền định sẵn); ghép chung đầu phân loại và định vị tọa độ. | Đóng vai trò đường cơ sở (*baseline*) ổn định, chi phí tính toán thấp (`mAP(0.5) = 0.6785` trên SFCHD); tuy nhiên gặp khó khăn với đối tượng nhỏ/mờ nhòe (`Blur Head: 0.1229` trên SFCHD; `Recall = 0.2756` trên VN CCTV) do sự phụ thuộc cứng nhắc vào kích thước khung neo cố định. |
| **`YOLOv8`** | Thay thế khối `C3` bằng khối `C2f` (tăng số lượng đường truyền gradient chéo); loại bỏ hoàn toàn khung neo (*Anchor-Free*). | Đầu phát hiện tách rời (*Decoupled Head*) độc lập giữa bài toán phân lớp và định vị; cơ chế phân bổ mẫu động *Task-Aligned Assigner*. | Tăng tốc độ hội tụ và độ linh hoạt khi đối tượng PPE thay đổi kích thước liên tục; dẫn đầu trên VN CCTV (`mAP(0.5) = 0.3282`) và kết hợp rất mượt mà với mô-đun **SCALE**, giúp `YOLOv8 + SCALE` đạt hiệu năng cao nhất trên SFCHD (`mAP(0.5) = 0.6832`, `mAP(0.5:0.95) = 0.4315`) và dẫn đầu 2 lớp vùng đầu nhỏ trên VN CCTV (`Helmet: 0.1900`, `Head: 0.0815`). |
| **`YOLOv11n`** | Cải tiến khối trích xuất `C3k2` (kết hợp các phép tích chập nhân nhỏ linh hoạt); tích hợp mô-đun `C2PSA` (`C2f` với *Pyramid Spatial Attention*). | Tối ưu hóa sâu đường truyền đặc trưng; loại bỏ các tích chập dư thừa để duy trì số lượng FLOPS tối thiểu. | Hiệu năng tính toán tối ưu (`6.5` GFLOPS); khi kết hợp **SCALE** đạt `Other Cl.: 0.5036` và `Blur Head: 0.1299` trên SFCHD, đồng thời cải thiện đều cả `mAP(0.5)` (`0.3082 → 0.3151`) và `mAP(0.5:0.95)` (`0.1497 → 0.1530`) trên VN CCTV. |
| **`YOLOv12n`** | Chuyển dịch sang kiến trúc lấy cơ chế chú ý làm trung tâm (*Attention-Centric*); triển khai *Area Attention* (`A2C2f`) và khối `R-ELAN` (*Residual Efficient Layer Aggregation Network*). | Thay thế các lớp tích chập cục bộ bằng các khối cơ chế chú ý vùng nhằm khai thác mối liên hệ ngữ cảnh toàn cục nhưng kiểm soát độ phức tạp ở mức tuyến tính. | Nhẹ nhất (`6.3` GFLOPS); trên tập đủ lớn (**SFCHD**), `+ SCALE` giúp tăng cả 2 chỉ số `mAP` (`mAP(0.5:0.95)` từ `0.4231 → 0.4293`) và cải thiện rõ các lớp mờ (`Blur Cl.` dẫn đầu `0.2168`, `Blur Head` từ `0.1191 → 0.1295`); tuy nhiên trên tập nhỏ (**VN CCTV**) dễ bị giảm Recall khi giới hạn `in_channels = 8`. |

### 4.2 Phương pháp đề xuất — Mô-đun SCALE

- **Ý tưởng:** Tích hợp mô-đun **SCALE** ngay sau các lớp trích xuất đặc trưng đầu của backbone để tăng cường ảnh thiếu sáng theo cơ chế *end-to-end* (không cần hàm mất mát khôi phục ảnh riêng), gồm 2 nhánh song song trên ảnh đầu vào $I \in \mathbb{R}^{H \times W \times C}$:
  - **Nhánh Chú ý Không gian (SAP):** Dùng 3 bộ lọc đa tỉ lệ ($1\times 1$, $3\times 3$, $5\times 5$) nối theo kênh, qua 2 đơn vị Spatial Attention ($\text{SA}_{3\times 3}, \text{SA}_{5\times 5}$) để lọc nền nhiễu và tập trung vào người/PPE: $$F_k = \text{Conv}_k(I),\ k \in \{1, 3, 5\}, \qquad F_{Conv} = \text{Cat}[F_1, F_3, F_5] \qquad (1)$$ $$F_{SAk} = F_{Conv} \otimes \sigma(\text{Conv}_k(\text{Cat}[F_{Max}, F_{Avg}])) \qquad (2)$$ $$F'_{Conv} = \text{Conv}_3(\text{Cat}[F_{SA3}, F_{SA5}]), \qquad I_{SAP} = I \otimes F'_{Conv} \qquad (3)$$
  - **Nhánh Chú ý Kênh (CAP):** Qua khối phần dư (*Residual Block* gồm `Conv + BN + LeakyReLU`) và đơn vị Channel Attention (*AvgPool \+ 2 Linear \+ Sigmoid*) để khuếch đại các kênh đặc trưng quan trọng (màu sắc phản quang, biên cạnh): $$F_{Conv} = \text{Conv}_1(I), \quad F_{CBL} = \text{LR}(\text{BN}(\text{Conv}_1(I))), \quad F_{Res} = F_{Conv} + \text{LR}(\text{BN}(\text{Conv}_3(F_{CBL}))) \qquad (4)$$ $$F_{CA} = F_{Res} \otimes \sigma(\text{Lin}_2(\text{ReLU}(\text{Lin}_1(F'_{Avg})))) \qquad (5)$$ $$\tilde{F}_{Conv} = \text{Conv}_1(F_{CA}), \quad \tilde{F}_{CBL} = \text{LR}(\text{BN}(\text{Conv}_1(F_{CA}))), \quad \tilde{F}_{Res} = \tilde{F}_{Conv} + \text{LR}(\text{BN}(\text{Conv}_3(\tilde{F}_{CBL}))), \quad I_{CAP} = I \otimes \tilde{F}_{Res} \qquad (6)$$  
  - **Hợp nhất đặc trưng:** Cộng từng phần tử hai nhánh trước khi đưa vào backbone phát hiện: $$F = I_{SAP} + I_{CAP} \qquad (7)$$ ![Hình 2: Cấu trúc mạng mô-đun SCALE](images/scale_architecture.jpg) *Hình 2: Cấu trúc mạng mô-đun SCALE (gồm nhánh Chú ý Không gian SAP và nhánh Chú ý Kênh CAP).*

### 4.3 Thiết lập thực nghiệm & Độ phức tạp tính toán

- **Cấu hình huấn luyện chung:**

| Tham số | Giá trị | Lý do |
| :---- | :---: | :---- |
| `Epochs` | 50 *(mặc định `train_scale.py`: 100\)* | Đủ vòng lặp cho các nhánh tích chập đa tỉ lệ hội tụ |
| `Imgsz` | 512 | Giảm chi phí VRAM và tăng tốc tính toán chú ý không gian so với `640` |
| `in_channels` | 8 *(`SCALE` rút gọn; `SCALEFull`: 32\)* | Rút gọn kênh trung gian của SCALE do giới hạn phần cứng |
| `Batch` | 64 *(mặc định `train_scale.py`: 16\)* | Tối ưu tận dụng VRAM GPU khi huấn luyện |
| `Optimizer` | AdamW | Tách rời weight decay, tối ưu tốt các lớp attention |
| `lr0` / `lrf` | 0.004 / 0.02 | Tốc độ học theo cấu hình `train_scale.py` và `args.yaml` |
| `Warmup Epochs` | 3.0 *(mặc định Ultralytics)* | Tránh bùng nổ gradient ở các lớp chú ý mới |
| `Weight Decay` | 0.0005 | Chống overfitting cho nhánh nhân $5\times 5$ |

- **Bảng 1 — Độ phức tạp tính toán (GFLOPS) & Nút thắt `in_channels`:**

| Cấu hình Mô hình | `in_channels` | GFLOPS |
| :---- | :---: | :---: |
| `YOLOv11n` (Baseline) | — | 6.5 |
| `YOLOv11n + SCALE` (Hiện tại) | 8 | \~21.5\* |
| `YOLOv11n + SCALE` (Lý thuyết) | 32 | \~198.2 |
| `YOLOv12n` (SOTA) | — | 6.3 |
| `YOLOv12n + SCALE` (Hiện tại) | 8 | \~20.3 |
| `YOLOv12n + SCALE` (Lý thuyết) | 32 | \~200.5 |

*\*Giá trị ước tính dựa trên cấu hình kênh rút gọn (`in_channels = 8`) do giới hạn VRAM cục bộ.*

### 4.4 Mô hình Baseline (`YOLOv5`, `YOLOv8`)

| Mô hình | SFCHD (12.372 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` | VN CCTV (1.177 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` |
| :---- | :---: | :---: |
| `YOLOv5` | 0.6785 / 0.4248 | 0.3156 / 0.1540 (`Blur Cl.`: 0.0046) |
| `YOLOv8` | 0.6764 / 0.4287 (`Head`: 0.3290) | 0.3282 / 0.1606 (`Person`: 0.4423, `Safety Cl.`: 0.2568) |

- **Kiến trúc & Hội tụ:** `YOLOv5` dùng backbone `C3` (anchor-based); `YOLOv8` chuyển sang `C2f` và *decoupled head* (anchor-free). Cả 2 hội tụ ổn định tại epoch 49–50.  
- **Precision / Recall & Phân tích lỗi:** Trên **SFCHD**, cả 2 cân bằng tốt (`P ≈ 0.75–0.76, R ≈ 0.63`). Trên **VN CCTV**, `YOLOv5` đạt `P = 0.6935, R = 0.2756` (bỏ sót nhiều vật thể nhỏ/che khuất); `YOLOv8` đạt `P = 0.4553, R = 0.3298` (Recall cao nhất bảng nhưng dễ sinh dự đoán giả ở nền công trường đông).

| SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh) |
| :---: | :---: |
| ![YOLOv5 Results SFCHD](../runs/benchmark_runs/YOLOv5/results.png) | ![YOLOv5 Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv5/results.png) |
| ![YOLOv5 CM SFCHD](../runs/benchmark_runs/YOLOv5/confusion_matrix_normalized.png) | ![YOLOv5 CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv5/confusion_matrix_normalized.png) |
| ![YOLOv8 Results SFCHD](../runs/benchmark_runs/YOLOv8/results.png) | ![YOLOv8 Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv8/results.png) |
| ![YOLOv8 CM SFCHD](../runs/benchmark_runs/YOLOv8/confusion_matrix_normalized.png) | ![YOLOv8 CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv8/confusion_matrix_normalized.png) |

### 4.5 Mô hình `YOLOv8 + SCALE`

| Mô hình | SFCHD (12.372 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` | VN CCTV (1.177 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` |
| :---- | :---: | :---: |
| `YOLOv8 + SCALE` | 0.6832 / 0.4315 (`Person`: 0.6904, `Helmet`: 0.5585) | 0.3227 / 0.1592 (`Helmet`: 0.1900, `Head`: 0.0815) |

- **Precision / Recall & Hiệu quả SCALE:** Trên **SFCHD**, mô hình đạt Recall cao nhất (`0.6544`, `P = 0.7049`) và dẫn đầu toàn bảng. Trên **VN CCTV**, `YOLOv8 + SCALE` đạt `P = 0.6084, R = 0.3277` — **tăng Precision `+0.1531`** so với `YOLOv8` gốc (`0.4553`) mà vẫn giữ nguyên Recall, giảm rõ rệt báo động giả và dẫn đầu 2 lớp vùng đầu nhỏ (`Helmet`, `Head`).  
- **Hạn chế:** Vẫn còn nhầm lẫn với 2 lớp hiếm/mờ (`Blur Cl.`, `Blur Head` \< 0.005 trên VN CCTV) do số mẫu quá ít (\~1,6–1,8%).

| SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh) |
| :---: | :---: |
| ![YOLOv8+SCALE Results SFCHD](../runs/benchmark_runs/YOLOv8_SCALE/results.png) | ![YOLOv8+SCALE Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv8_SCALE/results.png) |
| ![YOLOv8+SCALE CM SFCHD](../runs/benchmark_runs/YOLOv8_SCALE/confusion_matrix_normalized.png) | ![YOLOv8+SCALE CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv8_SCALE/confusion_matrix_normalized.png) |

### 4.6 Mô hình `YOLOv11n` & `YOLOv11n + SCALE`

| Mô hình | SFCHD (12.372 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` | VN CCTV (1.177 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` |
| :---- | :---: | :---: |
| `YOLOv11n` | 0.6758 / 0.4266 | 0.3082 / 0.1497 |
| `YOLOv11n + SCALE` | 0.6745 / 0.4297 (`Other Cl.`: 0.5036, `Blur Head`: 0.1299) | 0.3151 / 0.1530 (`Head`: 0.0678) |

- **Kiến trúc & P/R:** Dùng khối `C3k2` và `C2PSA` (6.5 GFLOPS). Trên **SFCHD**, `+ SCALE` tăng Precision (`0.7505 → 0.7665`, `R = 0.6222`), dẫn đầu lớp `Other Cl.` và `Blur Head`. Trên **VN CCTV**, `+ SCALE` tăng Recall (`0.2877 → 0.3091`, `P = 0.6073`), cải thiện cả `mAP(0.5)` và `mAP(0.5:0.95)`.  
- **Ưu / Nhược điểm:** Tương thích tốt khi ghép SCALE trên dữ liệu thực tế Việt Nam; tuy nhiên nút thắt `in_channels = 8` làm giảm nhẹ khả năng biểu diễn ở `mAP(0.5)` trên tập lớn.

| SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh) |
| :---: | :---: |
| ![YOLOv11n Results SFCHD](../runs/benchmark_runs/YOLOv11n/results.png) | ![YOLOv11n Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv11n/results.png) |
| ![YOLOv11n CM SFCHD](../runs/benchmark_runs/YOLOv11n/confusion_matrix_normalized.png) | ![YOLOv11n CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv11n/confusion_matrix_normalized.png) |
| ![YOLOv11n+SCALE Results SFCHD](../runs/benchmark_runs/YOLOv11n_SCALE/results.png) | ![YOLOv11n+SCALE Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv11n_SCALE/results.png) |
| ![YOLOv11n+SCALE CM SFCHD](../runs/benchmark_runs/YOLOv11n_SCALE/confusion_matrix_normalized.png) | ![YOLOv11n+SCALE CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv11n_SCALE/confusion_matrix_normalized.png) |

### 4.7 Mô hình `YOLOv12n` & `YOLOv12n + SCALE`

| Mô hình | SFCHD (12.372 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` | VN CCTV (1.177 ảnh) — `mAP(0.5)` / `mAP(0.5:0.95)` |
| :---- | :---: | :---: |
| `YOLOv12n` | 0.6730 / 0.4231 | 0.3098 / 0.1469 (`Blur Head`: 0.0029) |
| `YOLOv12n + SCALE` | 0.6765 / 0.4293 (`Blur Cl.`: 0.2168) | 0.2961 / 0.1437 |

- **Kiến trúc & P/R:** Kiến trúc *Attention-Centric* nhẹ nhất (`6.3` GFLOPS). Trên **SFCHD** (đủ dữ liệu), `+ SCALE` tăng Recall (`0.6211 → 0.6374`, `P = 0.7459`), cải thiện cả 2 chỉ số `mAP` và dẫn đầu lớp `Blur Cl.`. Trên **VN CCTV** (823 ảnh train), `+ SCALE` đạt Precision cao nhất bảng (`0.7336`) nhưng Recall giảm (`0.2700 → 0.2547`).  
- **Ưu / Nhược điểm:** Phát huy tác dụng với lớp mờ khi tập train đủ lớn (SFCHD); trên tập nhỏ như VN CCTV, kiến trúc attention kép kết hợp `in_channels = 8` dễ bị quá khắt khe (under-recall).

| SFCHD (12.372 ảnh) | VN CCTV (1.177 ảnh) |
| :---: | :---: |
| ![YOLOv12n Results SFCHD](../runs/benchmark_runs/YOLOv12n/results.png) | ![YOLOv12n Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv12n/results.png) |
| ![YOLOv12n CM SFCHD](../runs/benchmark_runs/YOLOv12n/confusion_matrix_normalized.png) | ![YOLOv12n CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv12n/confusion_matrix_normalized.png) |
| ![YOLOv12n+SCALE Results SFCHD](../runs/benchmark_runs/YOLOv12n_SCALE/results.png) | ![YOLOv12n+SCALE Results VN CCTV](../runs/benchmark_vn_cctv/YOLOv12n_SCALE/results.png) |
| ![YOLOv12n+SCALE CM SFCHD](../runs/benchmark_runs/YOLOv12n_SCALE/confusion_matrix_normalized.png) | ![YOLOv12n+SCALE CM VN CCTV](../runs/benchmark_vn_cctv/YOLOv12n_SCALE/confusion_matrix_normalized.png) |

---

## V. So sánh kết quả các mô hình học máy trên bộ dữ liệu kiểm tra

### 5.1 Tổng hợp các chỉ số đánh giá trên tập kiểm tra

**Bảng 2:** Hiệu năng nhận diện ($\text{AP}_{0.5:0.95}$ theo từng lớp và $\text{mAP}$ tổng thể) trên tập dữ liệu **VN CCTV (dữ liệu nhóm)**:

| Phương pháp | `Person` | `Helmet` | `Safety Cl.` | `Other Cl.` | `Head` | `Blur Cl.` | `Blur Head` | $\text{mAP}(0.5)$ | $\text{mAP}(0.5:0.95)$ |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv5` | 0.4399 | 0.1825 | 0.2360 | 0.1418 | 0.0702 | 0.0046 | 0.0032 | 0.3156 | 0.1540 |
| `YOLOv8` | 0.4423 | 0.1873 | 0.2568 | 0.1611 | 0.0704 | 0.0038 | 0.0023 | 0.3282 | 0.1606 |
| `YOLOv8 + SCALE` | 0.4273 | 0.1900 | 0.2518 | 0.1566 | 0.0815 | 0.0026 | 0.0044 | 0.3227 | 0.1592 |
| `YOLOv11n` | 0.4246 | 0.1824 | 0.2288 | 0.1526 | 0.0522 | 0.0022 | 0.0048 | 0.3082 | 0.1497 |
| `YOLOv11n + SCALE` | 0.4232 | 0.1878 | 0.2352 | 0.1523 | 0.0678 | 0.0027 | 0.0017 | 0.3151 | 0.1530 |
| `YOLOv12n` | 0.4168 | 0.1754 | 0.2392 | 0.1476 | 0.0435 | 0.0026 | 0.0029 | 0.3098 | 0.1469 |
| `YOLOv12n + SCALE` | 0.4100 | 0.1740 | 0.2268 | 0.1519 | 0.0385 | 0.0020 | 0.0027 | 0.2961 | 0.1437 |

**Bảng 3:** Hiệu năng đối chứng trên tập **SFCHD (12.372 ảnh)**:

| Phương pháp | `Person` | `Helmet` | `Safety Cl.` | `Other Cl.` | `Head` | `Blur Cl.` | `Blur Head` | $\text{mAP}(0.5)$ | $\text{mAP}(0.5:0.95)$ |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv5` | 0.6862 | 0.5473 | 0.6235 | 0.4737 | 0.3226 | 0.1974 | 0.1229 | 0.6785 | 0.4248 |
| `YOLOv8` | 0.6888 | 0.5570 | 0.6268 | 0.4770 | 0.3290 | 0.1960 | 0.1264 | 0.6764 | 0.4287 |
| `YOLOv8 + SCALE` | 0.6904 | 0.5585 | 0.6294 | 0.4804 | 0.3212 | 0.2103 | 0.1299 | 0.6832 | 0.4315 |
| `YOLOv11n` | 0.6888 | 0.5490 | 0.6221 | 0.4864 | 0.3207 | 0.1985 | 0.1210 | 0.6758 | 0.4266 |
| `YOLOv11n + SCALE` | 0.6840 | 0.5496 | 0.6185 | 0.5036 | 0.3181 | 0.2042 | 0.1299 | 0.6745 | 0.4297 |
| `YOLOv12n` | 0.6881 | 0.5449 | 0.6208 | 0.4742 | 0.3119 | 0.2025 | 0.1191 | 0.6730 | 0.4231 |
| `YOLOv12n + SCALE` | 0.6855 | 0.5487 | 0.6219 | 0.4784 | 0.3241 | 0.2168 | 0.1295 | 0.6765 | 0.4293 |

### 5.2 Phân tích và so sánh hiệu năng mô hình

- **Trên VN CCTV (dữ liệu nhóm):** `YOLOv8` đạt `mAP(0.5) = 0.3282` cao nhất, trong khi `YOLOv8 + SCALE` dẫn đầu 2 lớp vùng đầu nhỏ (`Helmet = 0.1900`, `Head = 0.0815`) và `YOLOv11n + SCALE` cải thiện đều cả `mAP(0.5)` (`0.3082 → 0.3151`) lẫn `mAP(0.5:0.95)` (`0.1497 → 0.1530`). Các lớp mờ (`Blur Cl.`, `Blur Head`) rất thấp do số lượng mẫu ít (\~1,6–1,8%) và ảnh đông/nhỏ.  
- **Đối chiếu với SFCHD:** `YOLOv8 + SCALE` dẫn đầu cả `mAP(0.5) = 0.6832` và `mAP(0.5:0.95) = 0.4315`; trên tập lớn, `+ SCALE` cải thiện `mAP(0.5:0.95)` ở cả 3 thế hệ (`YOLOv8`, `YOLOv11n`, `YOLOv12n`).  
- **Lý do chênh lệch giữa 2 miền & nút thắt `in_channels = 8`:** Kết quả trên **VN CCTV** thấp hơn đáng kể so với **SFCHD** do 4 yếu tố cộng hưởng: (1) quy mô tập train nhỏ hơn \~10,5 lần (**823** vs **8.660** ảnh) nên mô hình khó hội tụ sâu; (2) mật độ người/vật thể đông gấp \~2,8 lần (**11,57** vs **4,09** box/ảnh), nhiều che khuất và camera đặt xa; (3) lệch phân bố lớp (`self_clothes` tăng từ **1,54%** lên **19,78%**) và 2 lớp mờ hiếm (`blur_clothes`, `blur_head` chỉ chiếm \~1,6–1,8%, phần lớn có AP `< 0.005`) kéo tụt `mAP` trung bình của cả 7 lớp; (4) đánh giá chặt chẽ bằng **Temporal Split 70/15/15** chống rò rỉ khung hình liên tiếp kết hợp giới hạn `in_channels = 8` (thay vì `32`) do VRAM.

### 5.3 Nghiên cứu tình huống & Phát hiện quan trọng

- **Cảnh cực tối & nhiễu:** SCALE giúp nhận diện công nhân với độ tin cậy cao (`person 0.72`, `safety_clothes 0.64`) tại khu vực gần như mất chi tiết biên.

  ![Hình 3: Cảnh cực tối & nhiễu](images/case_dark_noise.jpg) *Hình 3: Kết quả nhận diện trong điều kiện thiếu sáng và nhiễu (ảnh gốc bên trái vs kết quả \+ SCALE bên phải).*

- **Cảnh dư sáng / chói lóa:** Giữ được khả năng tách trang phục bảo hộ (`safety_clothes 0.82`) khỏi nền cháy sáng.

  ![Hình 4: Cảnh dư sáng / chói lóa](images/case_bright_glare.jpg) *Hình 4: Kết quả nhận diện trong điều kiện dư sáng, chói lóa (ảnh gốc bên trái vs kết quả \+ SCALE bên phải).*

- **Đối tượng nhỏ & che khuất:** `YOLOv12n + SCALE` bắt được các đối tượng ở xa với confidence `0.67–0.86`.

  ![Hình 5: Đối tượng nhỏ & che khuất](images/case_small_occluded.jpg) *Hình 5: Kết quả nhận diện đối tượng nhỏ, ở xa và bị che khuất (ảnh gốc bên trái vs kết quả \+ SCALE bên phải).*

---

## VI. Kết luận

### 6.1 Những khám phá mới từ quá trình huấn luyện mô hình

- Mô-đun **SCALE** hoạt động hiệu quả theo cơ chế cắm-và-chạy trên nhiều thế hệ YOLO (`v5 → v12`): trên **SFCHD**, `+ SCALE` cải thiện `mAP(0.5:0.95)` ở cả `YOLOv8`, `YOLOv11n`, `YOLOv12n`; trên **VN CCTV**, `YOLOv8 + SCALE` dẫn đầu 2 lớp vùng đầu nhỏ (`Helmet = 0.1900`, `Head = 0.0815`) và `YOLOv11n + SCALE` cải thiện cả `mAP(0.5)` lẫn `mAP(0.5:0.95)`.  
- Các kiến trúc mới sâu hơn (`v11n`, `v12n`) nhạy cảm hơn với dung lượng kênh của mô-đun phụ trợ so với `YOLOv8`.

### 6.2 Những khó khăn trong quá trình huấn luyện và cách vượt qua

- **Giới hạn VRAM & GFLOPS:** Cấu hình `in_channels = 32` đẩy độ phức tạp lên \~200 GFLOPS vượt quá GPU cục bộ → nhóm giảm `in_channels = 8`, `imgsz = 512`, `batch = 8` khi chạy thử nghiệm trên GPU cục bộ (và dùng `batch = 64` khi huấn luyện chính thức trên Google Colab T4).  
- **Khó khăn về dữ liệu & cách xử lý:**  
  - *Gán nhãn & làm sạch dữ liệu thực tế (VN CCTV):* Ảnh công trường đông người, nhiều vật thể nhỏ nên gán nhãn thủ công từ đầu rất tốn công → nhóm dùng pipeline tự động 2 giai đoạn (`YOLO11x` \+ `Qwen3-VL-4B`), hậu xử lý hình học (loại 83 ảnh trống) và kiểm duyệt lại trên **Roboflow**.  
  - *Mất cân bằng lớp & rò rỉ dữ liệu:* Nhóm lớp mờ (`blur_head`, `blur_clothes`) chỉ chiếm \~1,6–1,8% và các khung hình video liên tiếp dễ trùng lặp → nhóm dùng **Temporal Split 70/15/15** theo từng video, giữ nguyên phân bố tự nhiên và theo dõi riêng $\text{AP}_{0.5:0.95}$ từng lớp.

### 6.3 Hạn chế của nghiên cứu

- Thiếu tài nguyên GPU để huấn luyện cấu hình chuẩn `in_channels = 32` cho `YOLOv11n + SCALE` và `YOLOv12n + SCALE`.  
- Mới dẫn chiếu ma trận nhầm lẫn chuẩn hóa và đánh giá chỉ số `P`, `R`, `mAP` tổng; chưa phân tích định lượng chi tiết từng cặp lớp hay nhầm lẫn (như `helmet` vs `head`, `blur_head` vs nền).  
- Quy mô tập **VN CCTV** (823 ảnh train) còn khiêm tốn ở các lớp hiếm/mờ, ảnh hưởng tới khả năng hội tụ của kiến trúc attention kép (`YOLOv12n + SCALE`).

### 6.4 Kết luận chung & Hướng phát triển

- **Kết luận chung:** `YOLOv8 + SCALE` đạt hiệu năng cao nhất trên **SFCHD** (`mAP(0.5) = 0.6832`, `mAP(0.5:0.95) = 0.4315`), trong khi trên **VN CCTV** `YOLOv8` (`0.3282`) và `YOLOv8 + SCALE` (`0.3227`, dẫn đầu lớp `Helmet` & `Head`) cho kết quả ổn định nhất; `YOLOv11n + SCALE` cho thấy tiềm năng cải thiện khi ghép nối trên dữ liệu thực tế Việt Nam.  
- **Hướng phát triển:**  
  1. Hoàn thiện phân tích Confusion Matrix / Error Analysis cho từng mô hình.  
  2. Huấn luyện lại `YOLOv11n/v12n + SCALE` với `in_channels = 32` trên GPU mạnh hơn.  
  3. Tối ưu bản nhẹ (*lightweight*) để triển khai trên thiết bị biên (*edge devices*) và tích hợp demo hoàn chỉnh.

---

## TÀI LIỆU THAM KHẢO

1. Fusheng Yu, Jiang Li, Xiaoping Wang, Shaojin Wu, Junjie Zhang, Zhigang Zeng. *"Large, Complex, and Realistic Safety Clothing and Helmet Detection."* 2024\.  
2. a85d. *"YOLO for On Site Safety Detection."* GitHub Repository, 2025\.  
3. Glenn Jocher et al. *"ultralytics/yolov5: v7.0 \- YOLOv5 SOTA Realtime Instance Segmentation."* Zenodo, 2022\.  
4. Ultralytics. *"YOLOv8: Real-time Object Detection and Image Segmentation."* Ultralytics Documentation, 2023\.  
5. Ultralytics. *"YOLOv11: State-of-the-art Real-time Object Detection."* Ultralytics Documentation, 2024\.  
6. Ultralytics. *"YOLOv12: Attention-Centric Real-Time Object Detectors."* Ultralytics Documentation, 2025\.  
7. Loshchilov, I., & Hutter, F. *"Decoupled Weight Decay Regularization."* ICLR, 2019\.  
8. Qwen Team. *"Qwen3-VL: Vision-Language Model."* Alibaba Cloud / Hugging Face, 2025\.