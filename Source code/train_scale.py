import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import ultralytics
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO + SCALE on PPE dataset")
    parser.add_argument("--model", default="yolov12n_scale_pretrained.pt", help="Đường dẫn model (.pt hoặc .yaml)")
    parser.add_argument("--data", default="data.yaml", help="Đường dẫn file cấu hình dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Số epoch huấn luyện")
    parser.add_argument("--imgsz", type=int, default=512, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default=None, help="Thiết bị ('0', 'cpu', ...). Mặc định tự chọn GPU nếu có.")
    parser.add_argument("--workers", type=int, default=0, help="Số dataloader workers")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer (AdamW, SGD, auto, ...)")
    parser.add_argument("--lr0", type=float, default=0.004, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.02, help="Final learning rate factor")
    parser.add_argument("--fraction", type=float, default=1.0, help="Tỉ lệ tập train sử dụng (0.0 - 1.0)")
    parser.add_argument("--project", default=None, help="Thư mục gốc lưu kết quả (mặc định: runs/detect)")
    parser.add_argument("--name", default="yolov12n_scale", help="Tên thư mục lưu trong project")
    parser.add_argument("--cache", default="ram", help="Cache dữ liệu khi train ('ram', 'disk', hoặc 'false')")
    parser.add_argument("--exist-ok", action="store_true", help="Cho phép ghi đè thư mục run nếu đã tồn tại")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục train từ checkpoint last.pt")
    args = parser.parse_args()

    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")
    raw_cache = str(args.cache).strip().lower()
    if raw_cache in ("false", "none", "0", ""):
        cache_val = False
    elif raw_cache == "true":
        cache_val = True
    else:
        cache_val = raw_cache

    print(f"Ultralytics path: {ultralytics.__file__}")
    print(f"Selected device: {device} | Cache: {cache_val}")

    model = YOLO(args.model)
    has_scale = any(type(m).__name__ in ("SCALE", "SCALEFull") for m in model.model.modules())
    print(f"Model: {args.model} | Has SCALE: {has_scale}")

    train_kwargs = dict(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        fraction=args.fraction,
        cache=cache_val,
        name=args.name,
        exist_ok=args.exist_ok,
        resume=args.resume,
    )
    if args.project is not None:
        train_kwargs["project"] = args.project

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
