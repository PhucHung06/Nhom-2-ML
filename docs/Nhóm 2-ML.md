<div align="center">

**ĐẠI HỌC BÁCH KHOA HÀ NỘI**  
**TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG**

# BÁO CÁO BÀI TẬP LỚN MÔN HỌC
**IT3190 – Nhập môn Học máy và Khai phá dữ liệu**

## Đề tài: Phát hiện và Giám sát Việc sử dụng Trang bị Bảo hộ Cá nhân (PPE) tại Công trường Xây dựng
*(Detection and Monitoring of Personal Protective Equipment (PPE) Usage at Construction Sites)*

</div>

- **Giảng viên hướng dẫn:** `//todo`
- **Nhóm sinh viên thực hiện (Nhóm 2):**

| STT | Họ và tên | MSSV |
| :---: | :--- | :--- |
| 1 | Hoàng Phúc Hưng | `//todo` |
| 2 | Ngọc Huy | `//todo` |
| 3 | Đỗ Tràng Minh Quân | `//todo` |
| 4 | Lê Trung Kiên | `//todo` |
| 5 | Mai Huy Hoàng | `//todo` |

*Hà Nội*

---

## BẢNG PHÂN CÔNG CÔNG VIỆC

| STT | Họ và tên | Nội dung công việc | Tỷ lệ đóng góp |
| :---: | :--- | :--- | :---: |
| 1 | Hoàng Phúc Hưng | `//todo` | `//todo` |
| 2 | Ngọc Huy | `//todo` | `//todo` |
| 3 | Đỗ Tràng Minh Quân | `//todo` | `//todo` |
| 4 | Lê Trung Kiên | `//todo` | `//todo` |
| 5 | Mai Huy Hoàng | `//todo` | `//todo` |

---

## MỤC LỤC

- **CHƯƠNG 1. Mở đầu và tổng quan bài toán**
  - 1.1 Xác định bài toán
  - 1.2 Ý nghĩa thực tiễn
  - 1.3 Mục tiêu hướng đến
  - 1.4 Phân tích phân bố nhãn `//todo`
  - 1.5 Lựa chọn độ đo đánh giá
- **CHƯƠNG 2. Khám phá và mô tả dữ liệu (EDA)** `//todo`
  - 2.1 Thống kê mô tả `//todo`
  - 2.2 Phân bố từng đặc trưng `//todo`
  - 2.3 Phân tích tương quan `//todo`
  - 2.4 Tổng kết nhận xét từ phân tích dữ liệu `//todo`
- **CHƯƠNG 3. Tiền xử lý và làm sạch dữ liệu** `//todo`
  - 3.1 Chia tập dữ liệu
  - 3.2 Thiết kế pipeline `//todo`
  - 3.3 Tổng hợp chiến lược xử lý `//todo`
  - 3.4 Xử lý mất cân bằng `//todo`
- **CHƯƠNG 4. Xây dựng và đánh giá các mô hình**
  - 4.1 Phương pháp đề xuất — Mô-đun SCALE
  - 4.2 Thiết lập thực nghiệm & Độ phức tạp tính toán
  - 4.3 Mô hình Baseline (`YOLOv5`, `YOLOv8`)
  - 4.4 Mô hình `YOLOv8 + SCALE`
  - 4.5 Mô hình `YOLOv11n` & `YOLOv11n + SCALE`
  - 4.6 Mô hình `YOLOv12n` & `YOLOv12n + SCALE`
- **CHƯƠNG 5. So sánh kết quả các mô hình học máy trên bộ dữ liệu kiểm tra**
  - 5.1 Tổng hợp các chỉ số đánh giá trên tập kiểm tra
  - 5.2 Phân tích và so sánh hiệu năng mô hình
  - 5.3 Nghiên cứu tình huống & Phát hiện quan trọng
- **CHƯƠNG 6. Kết luận**
  - 6.1 Những khám phá mới từ quá trình huấn luyện mô hình
  - 6.2 Những khó khăn trong quá trình huấn luyện và cách vượt qua
  - 6.3 Hạn chế của nghiên cứu
  - 6.4 Kết luận chung & Hướng phát triển
- **TÀI LIỆU THAM KHẢO**

---

## CHƯƠNG 1. Mở đầu và tổng quan bài toán

- **Nguồn dữ liệu:** Tập dữ liệu **SFCHD** (*Safety Clothing and Helmet Detection*, >12.000 ảnh camera công trường thực tế). `//todo: chèn link nguồn dữ liệu chính thức`
- **Link ứng dụng triển khai (Demo):** `//todo: chèn link hoặc mô tả giao diện Streamlit demo`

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
  - Đánh giá định lượng (`mAP`) và định tính (thiếu sáng, chói lóa, vật thể mờ/nhỏ) giữa bản gốc và bản `+ SCALE`.
  - `//todo`: Bổ sung EDA, tiền xử lý dữ liệu và triển khai demo hoàn chỉnh.
- **Phạm vi bài toán:**
  - **Đầu vào:** Ảnh/luồng video từ camera giám sát công trường.
  - **Đầu ra:** Tọa độ bounding box và nhãn thuộc **7 phân lớp**: `Person` (Người), `Safety Helmet` (Mũ BH), `Safety Clothing` (Áo BH), `Other Clothing` (Áo khác), `Head` (Đầu), `Blurred Clothing` (Áo mờ), `Blurred Head` (Đầu mờ).

### 1.4 Phân tích phân bố nhãn
`//todo: Chưa thống kê bảng số lượng ảnh/box và tỉ lệ % của từng lớp trong 7 class (cũng như mức độ mất cân bằng giữa nhóm lớp phổ biến và nhóm lớp hiếm/mờ).`

### 1.5 Lựa chọn độ đo đánh giá
- **Precision ($P$):** Tỉ lệ dự đoán đúng trên tổng số dự đoán dương:
  $$P = \frac{TP}{TP + FP}$$
- **Recall ($R$):** Tỉ lệ phát hiện đúng trên tổng số đối tượng thực tế:
  $$R = \frac{TP}{TP + FN}$$
- **$\text{mAP}(0.5)$:** Trung bình $AP$ trên $N$ phân lớp tại ngưỡng $\text{IoU} = 0.50$:
  $$\text{mAP} = \frac{1}{N} \sum_{i=1}^{N} AP_i, \quad AP = \int_0^1 p(r)\,dr$$
- **$\text{mAP}(0.5:0.95)$:** Trung bình $\text{mAP}$ trên 10 ngưỡng $\text{IoU}$ từ $0.50$ đến $0.95$ (bước nhảy $0.05$), đánh giá chặt chẽ độ chính xác định vị:
  $$\text{mAP}_{0.5:0.95} = \frac{1}{10} \sum_{k=0}^{9} \text{mAP}_{0.5 + 0.05k}$$

---

## CHƯƠNG 2. Khám phá và mô tả dữ liệu (EDA)

> `//todo`: Toàn bộ phần EDA chưa được thực hiện trong báo cáo gốc `Nhóm 2 - ML`. Cần bổ sung đầy đủ các mục theo khung sau:

### 2.1 Thống kê mô tả
- `//todo`: Thống kê chính xác tổng số ảnh, tổng số bounding box, độ phân giải ảnh, kiểm tra toàn vẹn dữ liệu (ảnh hỏng, nhãn rỗng, trùng lặp, tọa độ ngoài `[0, 1]`).

### 2.2 Phân bố từng đặc trưng
- `//todo`: Biểu đồ phân bố số box/ảnh, phân bố kích thước bounding box (`Small < 32²`, `Medium 32²–96²`, `Large > 96² px`), phân bố độ sáng ảnh (chứng minh tỉ lệ ảnh thiếu sáng/dư sáng).

### 2.3 Phân tích tương quan
- `//todo`: Bản đồ nhiệt vị trí tâm box $(x_c, y_c)$, ma trận đồng xuất hiện giữa 7 class, lưới ảnh mẫu gắn nhãn Ground Truth.

### 2.4 Tổng kết nhận xét từ phân tích dữ liệu
- `//todo`: Bảng tóm tắt các phát hiện từ EDA để làm căn cứ cho tiền xử lý và thiết kế mô-đun SCALE.

---

## CHƯƠNG 3. Tiền xử lý và làm sạch dữ liệu

### 3.1 Chia tập dữ liệu
- Tập dữ liệu được chia **80% Train / 20% Validation** để đánh giá khách quan khả năng tổng quát hóa.
- `//todo`: Ghi rõ số lượng ảnh cụ thể mỗi tập, có dùng *Stratified Split* theo tỉ lệ 7 class hay không, và biểu đồ so sánh phân bố giữa Train và Val.

### 3.2 Thiết kế pipeline
- `//todo`: Chưa trình bày quy trình làm sạch dữ liệu, chuẩn hóa nhãn YOLO, resize đầu vào `512×512`, cấu hình augmentation (mosaic, lật ảnh, biến đổi HSV/độ sáng) hay quy trình gán nhãn/tinh chỉnh dữ liệu (nếu có).

### 3.3 Tổng hợp chiến lược xử lý
- `//todo`: Bảng tóm tắt chiến lược xử lý từng thành phần dữ liệu (ảnh, nhãn, kích thước, màu sắc).

### 3.4 Xử lý mất cân bằng
- `//todo`: Chưa đề cập chiến lược xử lý mất cân bằng giữa các class phổ biến (`Person`, `Safety Clothing`, `Helmet`) và các class hiếm/mờ (`Head`, `Blurred Head`, `Blurred Clothing`).

---

## CHƯƠNG 4. Xây dựng và đánh giá các mô hình

### 4.1 Phương pháp đề xuất — Mô-đun SCALE
- **Ý tưởng:** Tích hợp mô-đun **SCALE** ngay sau các lớp trích xuất đặc trưng đầu của backbone để tăng cường ảnh thiếu sáng theo cơ chế *end-to-end* (không cần hàm mất mát khôi phục ảnh riêng), gồm 2 nhánh song song trên ảnh đầu vào $I \in \mathbb{R}^{H \times W \times C}$:
  - **Nhánh Chú ý Không gian (SAP):** Dùng 3 bộ lọc đa tỉ lệ ($1\times1$, $3\times3$, $5\times5$) nối theo kênh, qua 2 đơn vị Spatial Attention ($SA_{3\times3}, SA_{5\times5}$) để lọc nền nhiễu và tập trung vào người/PPE:
    $$F_k = \text{Conv}_k(I),\ k \in \{1, 3, 5\}, \qquad F_{Conv} = \text{Cat}[F_1, F_3, F_5] \qquad (1)$$
    $$F_{SAk} = F_{Conv} \otimes \sigma(\text{Conv}_k(\text{Cat}[F_{Max}, F_{Avg}])) \qquad (2)$$
    $$F'_{Conv} = \text{Conv}_3(\text{Cat}[F_{SA3}, F_{SA5}]), \qquad I_{SAP} = I \otimes F'_{Conv} \qquad (3)$$
  - **Nhánh Chú ý Kênh (CAP):** Qua khối phần dư (*Residual Block* gồm `Conv + BN + LeakyReLU`) và đơn vị Channel Attention (*AvgPool + 2 Linear + Sigmoid*) để khuếch đại các kênh đặc trưng quan trọng (màu sắc phản quang, biên cạnh):
    $$F_{Conv} = \text{Conv}_1(I), \quad F_{CBL} = \text{LR}(\text{BN}(\text{Conv}_1(I))), \quad F_{Res} = F_{Conv} + \text{LR}(\text{BN}(\text{Conv}_3(F_{CBL}))) \qquad (4)$$
    $$F_{CA} = F_{Res} \otimes \sigma(\text{Lin}_2(\text{ReLU}(\text{Lin}_1(F'_{Avg})))) \qquad (5)$$
    $$\tilde{F}_{Conv} = \text{Conv}_1(F_{CA}), \quad \tilde{F}_{CBL} = \text{LR}(\text{BN}(\text{Conv}_1(F_{CA}))), \quad \tilde{F}_{Res} = \tilde{F}_{Conv} + \text{LR}(\text{BN}(\text{Conv}_3(\tilde{F}_{CBL}))), \quad I_{CAP} = I \otimes \tilde{F}_{Res} \qquad (6)$$
  - **Hợp nhất đặc trưng:** Cộng từng phần tử hai nhánh trước khi đưa vào backbone phát hiện:
    $$F = I_{SAP} + I_{CAP} \qquad (7)$$
- `[Vị trí Hình 1: Cấu trúc mạng mô-đun SCALE]`

### 4.2 Thiết lập thực nghiệm & Độ phức tạp tính toán
- **Cấu hình huấn luyện chung:**

| Tham số | Giá trị | Lý do |
| :--- | :---: | :--- |
| `Epochs` | 50 *(mặc định `train_scale.py`: 100)* | Đủ vòng lặp cho các nhánh tích chập đa tỉ lệ hội tụ |
| `Imgsz` | 512 | Giảm chi phí VRAM và tăng tốc tính toán chú ý không gian so với `640` |
| `in_channels` | 8 *(`SCALE` rút gọn; `SCALEFull`: 32)* | Rút gọn kênh trung gian của SCALE do giới hạn phần cứng |
| `Batch` | 64 *(mặc định `train_scale.py`: 16)* | Tối ưu tận dụng VRAM GPU khi huấn luyện |
| `Optimizer` | AdamW | Tách rời weight decay, tối ưu tốt các lớp attention |
| `lr0` / `lrf` | 0.004 / 0.02 | Tốc độ học theo cấu hình `train_scale.py` và `args.yaml` |
| `Warmup Epochs` | 3.0 *(mặc định Ultralytics)* | Tránh bùng nổ gradient ở các lớp chú ý mới |
| `Weight Decay` | 0.0005 | Chống overfitting cho nhánh nhân $5\times5$ |

- **Bảng 1 — Độ phức tạp tính toán (GFLOPS) & Nút thắt `in_channels`:**

| Cấu hình Mô hình | `in_channels` | GFLOPS |
| :--- | :---: | :---: |
| `YOLOv11n` (Baseline) | — | 6.5 |
| `YOLOv11n + SCALE` (Hiện tại) | 8 | ~21.5* |
| `YOLOv11n + SCALE` (Lý thuyết) | 32 | ~198.2 |
| `YOLOv12n` (SOTA) | — | 6.3 |
| `YOLOv12n + SCALE` (Hiện tại) | 8 | ~20.3 |
| `YOLOv12n + SCALE` (Lý thuyết) | 32 | ~200.5 |

*\*Giá trị ước tính dựa trên cấu hình kênh rút gọn (`in_channels = 8`) do giới hạn VRAM cục bộ.*

### 4.3 Mô hình Baseline (`YOLOv5`, `YOLOv8`)
- `YOLOv5`: `mAP(0.5) = 0.741`, `mAP(0.5:0.95) = 0.496`; đạt điểm cao nhất bảng ở `Safety Helmet` (`0.664`) và `Head` (`0.507`).
- `YOLOv8`: `mAP(0.5) = 0.779`, `mAP(0.5:0.95) = 0.522`; cân bằng tốt trên toàn bộ các lớp phổ biến.
- `//todo`: Bổ sung tóm tắt kiến trúc, đường cong huấn luyện, Confusion Matrix và phân tích lỗi sai (Error Analysis).

### 4.4 Mô hình `YOLOv8 + SCALE`
- Đạt hiệu năng tổng thể **cao nhất toàn bảng**: `mAP(0.5) = 0.786`, `mAP(0.5:0.95) = 0.533`.
- Dẫn đầu ở lớp `Safety Clothing` (`0.688`) và `Blurred Clothing` (`0.332`), cho thấy sự tương thích tốt giữa backbone nhẹ của YOLOv8 và mô-đun SCALE.
- `//todo`: Bổ sung đường cong huấn luyện, Confusion Matrix và Error Analysis.

### 4.5 Mô hình `YOLOv11n` & `YOLOv11n + SCALE`
- **`YOLOv11n`:** Đạt `mAP(0.5) = 0.7475`, dẫn đầu toàn bảng ở `Person` (`0.775`) và `Other Clothing` (`0.686`) nhờ cải tiến khối `C3k2`.
- **`YOLOv11n + SCALE`:** `mAP(0.5) = 0.7081` (giảm nhẹ so với bản gốc do bị ép `in_channels = 8` gây lệch đặc trưng ở ảnh rõ nét), nhưng vẫn giữ độ ổn định ở lớp áo bảo hộ (`0.647`).
- `[Vị trí Hình 5a, 5b: Đường cong huấn luyện YOLOv11n và YOLOv11n + SCALE]`
- `//todo`: Bổ sung Confusion Matrix, Error Analysis và bảng ưu/nhược điểm chi tiết.

### 4.6 Mô hình `YOLOv12n` & `YOLOv12n + SCALE`
- **`YOLOv12n`:** `mAP(0.5) = 0.7470`, GFLOPS thấp nhất (`6.3`), nhưng gặp khó với đối tượng mờ (`Blurred Head = 0.150`).
- **`YOLOv12n + SCALE`:** Tạo đột phá ở lớp **`Blurred Head` đạt `0.380`** (tăng **>150%** so với `0.150` của bản gốc). Dù `mAP(0.5)` tổng là `0.709` do giới hạn `in_channels = 8`, kết quả chứng minh hiệu quả tái tạo đặc trưng trong vùng mờ/nhòe của SCALE.
- `[Vị trí Hình 5c, 5d: Đường cong huấn luyện YOLOv12n và YOLOv12n + SCALE]`
- `//todo`: Bổ sung Confusion Matrix, Error Analysis và bảng ưu/nhược điểm chi tiết.

---

## CHƯƠNG 5. So sánh kết quả các mô hình học máy trên bộ dữ liệu kiểm tra

### 5.1 Tổng hợp các chỉ số đánh giá trên tập kiểm tra

**Bảng 2:** Hiệu năng nhận diện ($\text{AP}_{0.5:0.95}$ theo từng lớp và $\text{mAP}$ tổng thể) trên tập dữ liệu SFCHD:

| Phương pháp | Người (`Person`) | Mũ BH (`Helmet`) | Áo BH (`Safety Cl.`) | Áo khác (`Other Cl.`) | Đầu (`Head`) | Áo mờ (`Blur Cl.`) | Đầu mờ (`Blur Head`) | $\text{mAP}(0.5)$ | $\text{mAP}(0.5:0.95)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `YOLOv5` | 0.727 | **0.664** | 0.637 | 0.549 | **0.507** | 0.212 | 0.189 | 0.741 | 0.496 |
| `YOLOv8` | 0.736 | 0.649 | 0.675 | 0.585 | 0.455 | 0.323 | 0.239 | 0.779 | 0.522 |
| `YOLOv8 + SCALE` | 0.744 | 0.661 | **0.688** | 0.584 | 0.475 | **0.332** | 0.252 | **0.786** | **0.533** |
| `YOLOv11n` | **0.775** | 0.603 | 0.630 | **0.686** | 0.385 | 0.306 | 0.155 | 0.7475 | 0.502 |
| `YOLOv11n + SCALE` | 0.716 | 0.580 | 0.647 | 0.546 | 0.336 | 0.132 | 0.250 | 0.7081 | 0.457 |
| `YOLOv12n` | 0.751 | 0.599 | 0.628 | 0.678 | 0.358 | 0.299 | 0.150 | 0.7470 | 0.497 |
| `YOLOv12n + SCALE` | 0.716 | 0.543 | 0.645 | 0.574 | 0.339 | 0.268 | **0.380** | 0.709 | 0.459 |

### 5.2 Phân tích và so sánh hiệu năng mô hình
- **Tổng thể tốt nhất:** `YOLOv8 + SCALE` dẫn đầu cả `mAP(0.5) = 0.786` và `mAP(0.5:0.95) = 0.533`.
- **Thế hệ mới (`v11n`, `v12n`):** Vượt trội ở khả năng định vị `Person` (`0.775`) và phân biệt `Other Clothing` (`0.686`) với GFLOPS thấp (`6.3–6.5`).
- **Đột phá đối tượng mờ:** `YOLOv12n + SCALE` tăng `Blurred Head` từ `0.150` lên `0.380` (**+153%**), chứng minh giá trị của cơ chế chú ý kép trong môi trường rung lắc/thiếu sáng.
- **Lý do suy giảm mAP ở `v11n/v12n + SCALE`:** Do giới hạn phần cứng buộc phải hạ `in_channels = 8` (thay vì `32`), gây nút thắt cổ chai và lệch đặc trưng khi ghép với backbone sâu.

### 5.3 Nghiên cứu tình huống & Phát hiện quan trọng
- **Cảnh cực tối & nhiễu:** SCALE giúp nhận diện công nhân với độ tin cậy cao (`person 0.72`, `safety_clothes 0.64`) tại khu vực gần như mất chi tiết biên. `[Vị trí Hình 2]`
- **Cảnh dư sáng / chói lóa:** Giữ được khả năng tách trang phục bảo hộ (`safety_clothes 0.82`) khỏi nền cháy sáng. `[Vị trí Hình 3]`
- **Đối tượng nhỏ & che khuất:** `YOLOv12 + SCALE` bắt được các đối tượng ở xa với confidence `0.67–0.86`. `[Vị trí Hình 4]`

---

## CHƯƠNG 6. Kết luận

### 6.1 Những khám phá mới từ quá trình huấn luyện mô hình
- Mô-đun **SCALE** hoạt động hiệu quả theo cơ chế cắm-và-chạy trên nhiều thế hệ YOLO (`v5 → v12`), đặc biệt nổi bật khi xử lý ảnh mờ/thiếu sáng (`Blurred Head` tăng >150% trên `YOLOv12n + SCALE`).
- Các kiến trúc mới sâu hơn (`v11n`, `v12n`) nhạy cảm hơn với dung lượng kênh của mô-đun phụ trợ so với `YOLOv8`.

### 6.2 Những khó khăn trong quá trình huấn luyện và cách vượt qua
- **Giới hạn VRAM & GFLOPS:** Cấu hình `in_channels = 32` đẩy độ phức tạp lên ~200 GFLOPS vượt quá GPU cục bộ → nhóm giảm `in_channels = 8`, `imgsz = 512`, `batch = 8` để chạy thực nghiệm khả thi.
- `//todo`: Bổ sung khó khăn và cách xử lý đối với dữ liệu (mất cân bằng lớp hiếm, gán nhãn/làm sạch dữ liệu).

### 6.3 Hạn chế của nghiên cứu
- Thiếu tài nguyên GPU để huấn luyện cấu hình chuẩn `in_channels = 32` cho `YOLOv11n + SCALE` và `YOLOv12n + SCALE`.
- Chưa thực hiện EDA chi tiết, tiền xử lý có hệ thống và phân tích lỗi sai định lượng cho từng mô hình (`//todo`).

### 6.4 Kết luận chung & Hướng phát triển
- **Kết luận chung:** `YOLOv8 + SCALE` đạt hiệu năng tổng thể tốt nhất (`mAP(0.5) = 0.786`), trong khi `YOLOv12n + SCALE` là hướng đi giàu tiềm năng cho bài toán nhận diện đối tượng mờ/thiếu sáng ngoài công trường.
- **Hướng phát triển:**
  1. Hoàn thiện các phần `//todo` (EDA, Pipeline tiền xử lý, Confusion Matrix/Error Analysis).
  2. Huấn luyện lại `YOLOv11n/v12n + SCALE` với `in_channels = 32` trên GPU mạnh hơn.
  3. Tối ưu bản nhẹ (*lightweight*) để triển khai trên thiết bị biên (*edge devices*) và tích hợp demo hoàn chỉnh.

---

## TÀI LIỆU THAM KHẢO

1. Fusheng Yu, Jiang Li, Xiaoping Wang, Shaojin Wu, Junjie Zhang, Zhigang Zeng. *"Large, Complex, and Realistic Safety Clothing and Helmet Detection."* 2024.
2. a85d. *"YOLO for On Site Safety Detection."* GitHub Repository, 2025.
3. Glenn Jocher et al. *"ultralytics/yolov5: v7.0 - YOLOv5 SOTA Realtime Instance Segmentation."* Zenodo, 2022.
4. Ultralytics. *"YOLOv8: Real-time Object Detection and Image Segmentation."* Ultralytics Documentation, 2023.
5. Ultralytics. *"YOLOv11: State-of-the-art Real-time Object Detection."* Ultralytics Documentation, 2024.
6. Ultralytics. *"YOLOv12: Attention-Centric Real-Time Object Detectors."* Ultralytics Documentation, 2025.
7. Loshchilov, I., & Hutter, F. *"Decoupled Weight Decay Regularization."* ICLR, 2019.
