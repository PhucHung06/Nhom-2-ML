# Sơ đồ Quy trình Làm việc (PPE Detection)

```mermaid
flowchart TD
    subgraph G1["Giai đoạn 1: Huấn luyện Teacher Model (7 Class)"]
        A["Dữ liệu gốc SFCHD (12,372 ảnh)"] --> B["Train Teacher Model YOLO11x (56.9M tham số)"]
        B --> C["Model YOLO11x chuẩn 7 class"]
    end

    subgraph G2["Giai đoạn 2: Thu thập & Gắn nhãn (13 Video công trường VN)"]
        V["13 Video công trường VN (vids + vids_2)"] --> D["Cắt 2,060 ảnh thô (frames)"]
        D --> E["Auto-Label 1 Model YOLO11x (1280px + 2x2 Tile)"]
        C --> E
        E --> S["Lọc ảnh trống & dọn box trùng/lỗi"]
        S --> R["Kiểm duyệt & tinh chỉnh box (Roboflow)"]
        R --> F["Bộ dữ liệu công trường VN chuẩn 7 class"]
    end

    subgraph G3["Giai đoạn 3: Tiền xử lý, EDA, Train & Triển khai"]
        F --> P["Tiền xử lý dữ liệu (Làm sạch, remap, chia 80/20)"]
        P --> G["EDA (Phân tích dữ liệu)"]
        G --> H["Train & So sánh 7 Model YOLO + SCALE (Colab)"]
        H --> I["Đánh giá (Table 2 & mAP)"]
        I --> J["Demo (Streamlit)"]
    end
```
