import argparse
import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from ultralytics import YOLO

# Thứ tự 7 model đúng như bảng Table 2
DEFAULT_MODELS = [
    ("YOLOv5", "YOLOv5"),
    ("YOLOv8", "YOLOv8"),
    ("YOLOv8 + SCALE", "YOLOv8_SCALE"),
    ("YOLOv11n", "YOLOv11n"),
    ("YOLOv11n + SCALE", "YOLOv11n_SCALE"),
    ("YOLOv12n", "YOLOv12n"),
    ("YOLOv12n + SCALE", "YOLOv12n_SCALE"),
]

# Ánh xạ tên class trong data.yaml -> tên cột theo đúng thứ tự Table 2
CLASS_COLUMNS = [
    ("person", "Person"),
    ("helmet", "Safety Helmet"),
    ("safety_clothes", "Safety Clothing"),
    ("self_clothes", "Other Clothing"),
    ("head", "Head"),
    ("blur_clothes", "Blurred Clothing"),
    ("blur_head", "Blurred Head"),
]


def evaluate_model(weight_path: Path, data_yaml: str, imgsz: int, batch: int, device: str, split: str) -> dict:
    model = YOLO(str(weight_path))
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split=split,
        workers=2,
        verbose=False,
    )

    names = metrics.names if hasattr(metrics, "names") else model.names
    name_to_idx = {str(v): int(k) for k, v in names.items()}
    per_class_ap = metrics.box.maps  # AP(0.50:0.95) cho từng class index 0..nc-1

    row = {}
    for raw_name, col_label in CLASS_COLUMNS:
        idx = name_to_idx.get(raw_name)
        if idx is not None and idx < len(per_class_ap):
            row[col_label] = float(per_class_ap[idx])
        else:
            row[col_label] = float("nan")

    row["mAP(0.5)"] = float(metrics.box.map50)
    row["mAP(0.5:0.95)"] = float(metrics.box.map)
    return row


def format_markdown(rows: list[dict], headers: list[str]) -> str:
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join([":---"] + [":---:"] * (len(headers) - 1)) + " |")
    for r in rows:
        vals = [r["Method"]]
        for h in headers[1:]:
            v = r[h]
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá các model YOLO và xuất bảng Table 2 (SFCHD)")
    parser.add_argument(
        "--runs-dir",
        default="../benchmark_runs",
        help="Thư mục chứa các folder run (YOLOv5, YOLOv8, YOLOv8_SCALE, ...)",
    )
    parser.add_argument("--data", default="data.yaml", help="Đường dẫn file data.yaml")
    parser.add_argument("--imgsz", type=int, default=512, help="Kích thước ảnh đánh giá")
    parser.add_argument("--batch", type=int, default=16, help="Batch size đánh giá")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Tập đánh giá (val hoặc test)")
    parser.add_argument("--device", default=None, help="Thiết bị ('0', 'cpu', ...)")
    parser.add_argument("--out-csv", default="../benchmark_runs/table2_results.csv", help="File CSV xuất kết quả")
    parser.add_argument("--out-md", default="../benchmark_runs/table2_results.md", help="File Markdown xuất kết quả")
    args = parser.parse_args()

    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")
    runs_dir = Path(args.runs_dir)

    headers = ["Method"] + [col_label for _, col_label in CLASS_COLUMNS] + ["mAP(0.5)", "mAP(0.5:0.95)"]
    results = []

    print(f"Đang quét trọng số trong: {runs_dir.resolve()} | split={args.split} | imgsz={args.imgsz} | device={device}\n")

    for display_name, folder_name in DEFAULT_MODELS:
        weight_path = runs_dir / folder_name / "weights" / "best.pt"
        if not weight_path.exists():
            print(f"[BỎ QUA] Chưa thấy {weight_path}")
            continue

        print(f"[ĐANG ĐO] {display_name} <- {weight_path}")
        metrics_row = evaluate_model(
            weight_path=weight_path,
            data_yaml=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            split=args.split,
        )
        metrics_row["Method"] = display_name
        results.append(metrics_row)
        print(
            f"   -> mAP(0.5) = {metrics_row['mAP(0.5)']:.4f} | "
            f"mAP(0.5:0.95) = {metrics_row['mAP(0.5:0.95)']:.4f}\n"
        )

    if not results:
        print("Không tìm thấy file weights/best.pt nào để đánh giá.")
        return

    md_table = format_markdown(results, headers)
    print("\n=== TABLE 2: Performance of different categories in the SFCHD dataset ===\n")
    print(md_table)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in results:
            writer.writerow({h: (f"{r[h]:.4f}" if isinstance(r[h], float) else r[h]) for h in headers})

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(
        "# Table 2: Performance of different categories in the SFCHD dataset\n\n" + md_table + "\n",
        encoding="utf-8",
    )

    print(f"\nĐã lưu kết quả tại:\n- CSV: {out_csv.resolve()}\n- Markdown: {out_md.resolve()}")


if __name__ == "__main__":
    main()
