# Hướng Dẫn Giao Việc Chỉnh Sửa Box (Roboflow)

## 1. Tin nhắn copy-paste gửi nhóm chat

```text
@Huy Hoàngg @Tạ Trung Kiên @Ngọc Huy mọi người tải phần file ZIP của mình về, up lên Roboflow để chỉnh lại box giúp mình nhé (đã có sẵn box tự động, chỉ cần rà soát lại cho chuẩn):

- @Huy Hoàngg: part1_339_images.zip (339 ảnh)
- @Tạ Trung Kiên: part2_339_images.zip (339 ảnh)
- @Ngọc Huy: part3_338_images.zip (338 ảnh)

Cách làm nhanh trên Roboflow:
1. Tạo Project mới (Object Detection) -> Kéo thả NGUYÊN file .zip vào để upload (nó tự đọc cả ảnh + box sẵn có).
2. Vào Annotate kiểm tra từng ảnh:
   - Xóa box nhận nhầm (nếu có).
   - Kéo khít lại box bị lệch hoặc vẽ thêm người bị sót.
   - ĐẶC BIỆT ĐỂ Ý NHÃN ĐẦU: ảnh nào đội mũ bảo hộ mà đang gắn nhầm thành `head` thì đổi lại sang `helmet` giúp mình!
   - Không tự đổi tên hay thêm class mới (giữ đúng 7 class có sẵn).
3. Sửa xong hết -> bấm Add to Dataset -> Create Version:
   - KHÔNG chọn Preprocessing (tắt Resize/Auto-Orient nếu có), KHÔNG thêm Augmentation.
   - Không cần chia Train/Val/Test (hoặc để hết vào 1 tập Train cũng được).
4. Bấm Export Dataset -> chọn format **YOLOv8** -> chọn **Download zip to computer** rồi gửi lại file .zip cho mình gộp nhé!
```

---

## 2. Quy ước 7 nhãn chuẩn (giữ nguyên tên, không sửa)

| Tên nhãn | Ý nghĩa & Lưu ý khi sửa |
| :--- | :--- |
| `person` | Toàn bộ cơ thể người công nhân |
| `helmet` | Đầu **có đội mũ bảo hộ** *(ưu tiên rà kỹ vì auto-label hay gắn nhầm thành `head`)* |
| `head` | Đầu **không đội mũ** (nhìn rõ mặt/tóc) |
| `safety_clothes` | Áo/đồ bảo hộ, áo phản quang, đồng phục công trường rõ |
| `self_clothes` | Quần áo thường (không phải đồ bảo hộ) |
| `blur_head` | Đầu quá mờ / quá nhỏ ở xa không nhìn rõ có đội mũ hay không |
| `blur_clothes` | Quần áo quá mờ / quá nhỏ ở xa không phân biệt được loại áo |

---

## 3. Lưu ý quan trọng để không hỏng dữ liệu khi gộp
- **Không bật Resize / Augmentation** trong Roboflow (vì sẽ làm sai lệch kích thước và nhân bản ảnh).
- **Bắt buộc Export đúng định dạng `YOLOv8`** (có `data.yaml`, thư mục `images/` và `labels/`).
- Nếu thấy ảnh nào hoàn toàn không có người, cứ để trống box rồi bấm **Mark as Null** hoặc **Add to Dataset** bình thường.
