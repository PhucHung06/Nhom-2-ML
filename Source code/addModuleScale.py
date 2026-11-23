import torch
from ultralytics import YOLO

"Load pre-trained YOLO12n model - Replace your pretrained"
model_org = YOLO(r'/yoloPretrained/yolo12n.pt') 

"Load pre-trained YOLO12n model - Replace your pretrained"
model_custom = YOLO('yolov12n_scale.yaml') 

state_dict_org = model_org.model.state_dict()

state_dict_custom = model_custom.model.state_dict()

mapped_count = 0
for key in state_dict_org.keys():
    parts = key.split('.')
    try:
        idx = int(parts[0])
        new_idx = idx + 1 
        
        new_key = f"{new_idx}.{'.'.join(parts[1:])}"
        
        if new_key in state_dict_custom:
            if state_dict_custom[new_key].shape == state_dict_org[key].shape:
                state_dict_custom[new_key] = state_dict_org[key]
                mapped_count += 1
            else:
                print(f"Bỏ qua {key} -> {new_key} do khác kích thước")
    except (ValueError, IndexError):
        continue

model_custom.model.load_state_dict(state_dict_custom, strict=False)

model_custom.save('yolov12n_scale_pretrained.pt')

print(f"\nThành công!")
print(f"- Đã map được {mapped_count} lớp trọng số.")
print(f"- Lớp 0 (SCALE) sẽ được khởi tạo ngẫu nhiên.")
print(f"- Hãy dùng file 'yolov12n_scale_pretrained.pt' để bắt đầu train.")
