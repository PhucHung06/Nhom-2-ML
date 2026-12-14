# Thư mục EDA — SFCHD & VN CCTV

## Cấu trúc thư mục
- `sfchd/`: EDA cho tập **SFCHD** (`data/QY_final_dataset`) — 6 biểu đồ + `eda_report.md`.
- `vn_cctv/`: EDA cho tập **VN CCTV** (`data/vn_cctv_qwen3vl_dataset`) — 7 biểu đồ + `eda_report.md`.
- `comparison_sfchd_vs_vn_cctv.png`: Biểu đồ đối chiếu trực tiếp 2 tập dữ liệu.

## Bảng so sánh nhanh

| Chỉ tiêu | SFCHD | VN CCTV |
| :--- | ---: | ---: |
| Tổng ảnh | 12,372 (`8,660` / `1,856` / `1,856`) | 1,177 (`823` / `177` / `177`) |
| Tổng Bounding Box | 50,552 | 13,622 |
| Box / ảnh (TB / Median) | 4.09 / 3.0 | 11.57 / 9.0 |
| Số độ phân giải | 2 | 8 |
| Độ sáng TB (0–255) | 119.3 | 115.8 |
| Ảnh thiếu sáng (<90) | 3.66% | 14.70% |
| Ảnh dư sáng (>195) | 0.58% | 0.59% |
