import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ultralytics import YOLO


def map_pretrained_to_scale(pretrained_path: str, yaml_path: str, out_path: str) -> int:
    """Map pretrained YOLO weights into a SCALE-prepended architecture (layer 0 = SCALE)."""
    model_org = YOLO(pretrained_path)
    model_custom = YOLO(yaml_path)

    state_dict_org = model_org.model.state_dict()
    state_dict_custom = model_custom.model.state_dict()

    mapped_count = 0
    for key, value in state_dict_org.items():
        parts = key.split(".")
        if parts[0] == "model" and len(parts) > 2 and parts[1].isdigit():
            new_key = f"model.{int(parts[1]) + 1}.{'.'.join(parts[2:])}"
        elif parts[0].isdigit() and len(parts) > 1:
            new_key = f"{int(parts[0]) + 1}.{'.'.join(parts[1:])}"
        else:
            continue

        if new_key in state_dict_custom:
            if state_dict_custom[new_key].shape == value.shape:
                state_dict_custom[new_key] = value
                mapped_count += 1
            else:
                print(f"Bỏ qua {key} -> {new_key} do khác kích thước ({value.shape} vs {state_dict_custom[new_key].shape})")

    assert mapped_count > 0, "Không map được lớp trọng số nào từ pretrained model!"

    model_custom.model.load_state_dict(state_dict_custom, strict=False)
    model_custom.save(out_path)

    print("\nThành công!")
    print(f"- Đã map được {mapped_count} tensor trọng số.")
    print("- Lớp 0 (SCALE) được khởi tạo ngẫu nhiên.")
    print(f"- Đã lưu file '{out_path}' để bắt đầu train.")
    return mapped_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Map pretrained YOLO weights to YOLO + SCALE")
    parser.add_argument("--pretrained", default="yolo12n.pt", help="Đường dẫn pretrained YOLO gốc")
    parser.add_argument("--yaml", default="yolov12n_scale.yaml", help="Đường dẫn file YAML có module SCALE")
    parser.add_argument("--out", default="yolov12n_scale_pretrained.pt", help="Đường dẫn file .pt đầu ra")
    args = parser.parse_args()

    map_pretrained_to_scale(args.pretrained, args.yaml, args.out)


if __name__ == "__main__":
    main()
