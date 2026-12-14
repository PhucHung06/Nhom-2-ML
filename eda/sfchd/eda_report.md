# Báo cáo EDA — SFCHD (QY_final_dataset)

- **Thư mục dữ liệu:** `d:\MLggcolab\data\QY_final_dataset`
- **Tổng số ảnh hợp lệ:** **12,372** (`Train: 8,660` / `Val: 1,856` / `Test: 1,856`)
- **Tổng số bounding box:** **50,552** (`Train: 35,364` / `Val: 7,523` / `Test: 7,665` | trung bình **4.09** box/ảnh, trung vị **3.0**)
- **Độ sáng ảnh (0–255):** trung bình **119.3**, trung vị **119.9** | thiếu sáng (`<90`): **453** (3.66%) | dư sáng (`>195`): **72** (0.58%)

## 1. Kiểm tra toàn vẹn dữ liệu

| Hạng mục | Số lượng |
| :--- | ---: |
| Ảnh thiếu file | 0 |
| Ảnh lỗi giải mã | 0 |
| Thiếu file nhãn | 0 |
| File nhãn rỗng | 0 |
| Nhãn ngoài `[0, 6]` | 0 |
| Box `w, h <= 0` | 0 |
| Tọa độ ngoài `[0, 1]` | 0 |

## 2. Phân bố 7 Class (Train vs Val vs Test)

| ID | Class | Train | Val | Test | Tổng | Tỉ lệ (%) | Small (<32²) | Medium | Large | Height Median (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `person` | 11,903 | 2,528 | 2,578 | 17,009 | 33.65% | 3.2% | 50.0% | 46.8% | 18.89% |
| 1 | `helmet` | 10,031 | 2,091 | 2,175 | 14,297 | 28.28% | 56.9% | 40.7% | 2.4% | 4.26% |
| 2 | `self_clothes` | 525 | 131 | 123 | 779 | 1.54% | 9.1% | 75.4% | 15.5% | 9.52% |
| 3 | `safety_clothes` | 10,397 | 2,186 | 2,229 | 14,812 | 29.30% | 17.8% | 64.1% | 18.1% | 8.47% |
| 4 | `head` | 818 | 201 | 180 | 1,199 | 2.37% | 79.8% | 19.9% | 0.3% | 2.75% |
| 5 | `blur_head` | 775 | 186 | 172 | 1,133 | 2.24% | 95.7% | 4.3% | 0.0% | 1.99% |
| 6 | `blur_clothes` | 915 | 200 | 208 | 1,323 | 2.62% | 56.7% | 41.6% | 1.7% | 4.55% |

## 3. Độ phân giải ảnh (Top 10)

| Kích thước (W×H) | Số ảnh |
| :--- | ---: |
| `1280×704` | 11,348 |
| `1920×1080` | 1,024 |
