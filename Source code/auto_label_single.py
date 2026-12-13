import argparse
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ultralytics import YOLO  # noqa: E402

CANONICAL_NAMES = [
    "person",
    "helmet",
    "self_clothes",
    "safety_clothes",
    "head",
    "blur_head",
    "blur_clothes",
]

PALETTE = [
    (46, 204, 113),   # 0: person
    (241, 196, 15),   # 1: helmet
    (231, 76, 60),    # 2: self_clothes
    (52, 152, 219),   # 3: safety_clothes
    (155, 89, 182),   # 4: head
    (26, 188, 156),   # 5: blur_head
    (230, 126, 34),   # 6: blur_clothes
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def box_area_xyxy(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_area_xyxy(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def iou_xyxy(a: list[float], b: list[float]) -> float:
    inter = inter_area_xyxy(a, b)
    union = box_area_xyxy(a) + box_area_xyxy(b) - inter
    return inter / union if union > 1e-9 else 0.0


def contain_xyxy(a: list[float], b: list[float]) -> float:
    inter = inter_area_xyxy(a, b)
    m = min(box_area_xyxy(a), box_area_xyxy(b))
    return inter / m if m > 1e-9 else 0.0


def compute_tiles(w: int, h: int, grid: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Compute overlapping tile boxes (x1, y1, x2, y2) covering the image."""
    if grid <= 1 or max(w, h) < 640:
        return []
    tile_w = int(np.ceil(w / (grid - (grid - 1) * overlap)))
    tile_h = int(np.ceil(h / (grid - (grid - 1) * overlap)))
    step_x = max(1, int(tile_w * (1.0 - overlap)))
    step_y = max(1, int(tile_h * (1.0 - overlap)))

    tiles = []
    for r in range(grid):
        y1 = min(r * step_y, max(0, h - tile_h))
        y2 = min(h, y1 + tile_h)
        for c in range(grid):
            x1 = min(c * step_x, max(0, w - tile_w))
            x2 = min(w, x1 + tile_w)
            tiles.append((x1, y1, x2, y2))
    return tiles


def per_class_nms(
    dets: list[list[float]], iou_thresh: float, contain_thresh: float = 0.82
) -> list[list[float]]:
    """Run confidence-sorted per-class NMS + nested-box suppression on [x1, y1, x2, y2, conf, cls_id]."""
    kept: list[list[float]] = []
    for cid in range(len(CANONICAL_NAMES)):
        cls_dets = sorted([d for d in dets if int(d[5]) == cid], key=lambda x: x[4], reverse=True)
        cls_kept: list[list[float]] = []
        for d in cls_dets:
            skip = False
            for idx, k in enumerate(cls_kept):
                if iou_xyxy(d[:4], k[:4]) > iou_thresh:
                    skip = True
                    break
                if contain_xyxy(d[:4], k[:4]) > contain_thresh:
                    # Keep the full-body box over a tile-sliced partial box
                    if box_area_xyxy(d[:4]) > box_area_xyxy(k[:4]) * 1.15:
                        cls_kept[idx] = d
                    skip = True
                    break
            if not skip:
                cls_kept.append(d)
        kept.extend(cls_kept)
    return kept


def clean_ppe_logic(dets: list[list[float]], w: int, h: int, removed: Counter) -> list[list[float]]:
    """Drop tiny boxes and enforce PPE exclusivity (helmet vs head, safety vs self/blur)."""
    step1 = []
    for d in dets:
        x1 = max(0.0, min(float(w), d[0]))
        y1 = max(0.0, min(float(h), d[1]))
        x2 = max(0.0, min(float(w), d[2]))
        y2 = max(0.0, min(float(h), d[3]))
        if (x2 - x1) < 6.0 or (y2 - y1) < 6.0:
            removed["tiny"] += 1
            continue
        step1.append([x1, y1, x2, y2, d[4], d[5]])

    helmets = [d for d in step1 if int(d[5]) == 1]
    step2 = []
    for d in step1:
        if int(d[5]) in (4, 5) and any(
            iou_xyxy(d[:4], hm[:4]) > 0.25 or contain_xyxy(d[:4], hm[:4]) > 0.50 for hm in helmets
        ):
            removed["head_on_helmet"] += 1
        else:
            step2.append(d)

    safeties = [d for d in step2 if int(d[5]) == 3]
    selfs = [d for d in step2 if int(d[5]) == 2]
    step3 = []
    for d in step2:
        cid = int(d[5])
        if cid in (2, 6) and any(
            iou_xyxy(d[:4], sc[:4]) > 0.35 or contain_xyxy(d[:4], sc[:4]) > 0.65 for sc in safeties
        ):
            removed["clothes_on_safety"] += 1
        elif cid == 6 and any(
            iou_xyxy(d[:4], sf[:4]) > 0.35 or contain_xyxy(d[:4], sf[:4]) > 0.65 for sf in selfs
        ):
            removed["blur_on_self"] += 1
        else:
            step3.append(d)
    return step3


def render_preview_grid(out_dir: Path, active_paths: list[Path], lbl_dir: Path) -> None:
    """Save a 3x4 preview grid of 12 evenly spaced active images."""
    if not active_paths:
        return
    indices = np.linspace(0, len(active_paths) - 1, min(12, len(active_paths)), dtype=int)
    sample = [active_paths[i] for i in indices]
    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    for ax in axes.flat:
        ax.axis("off")

    for ax, img_path in zip(axes.flat, sample):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        n_boxes = 0
        if lbl_path.exists():
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw / 2.0) * w)
                y1 = int((yc - bh / 2.0) * h)
                x2 = int((xc + bw / 2.0) * w)
                y2 = int((yc + bh / 2.0) * h)
                color = PALETTE[cid % len(PALETTE)]
                cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    im,
                    CANONICAL_NAMES[cid],
                    (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
                n_boxes += 1
        ax.imshow(im)
        ax.set_title(f"{img_path.name} ({n_boxes} box)", fontsize=10)

    plt.tight_layout()
    plt.savefig(out_dir / "preview_grid.png", dpi=140)
    plt.close(fig)


def run_auto_label(args: argparse.Namespace) -> None:
    model_path = Path(args.model)
    source_dir = Path(args.source)
    out_dir = Path(args.out)

    assert model_path.exists(), f"Model not found: {model_path}"
    assert source_dir.exists(), f"Source dir not found: {source_dir}"

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)

    img_out_dir = out_dir / "images"
    lbl_out_dir = out_dir / "labels"
    empty_dir = out_dir / "empty_frames"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)
    if args.separate_empty:
        empty_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    assert images, f"No images found in {source_dir}"

    class_conf = {cid: args.conf for cid in range(len(CANONICAL_NAMES))}
    if args.head_conf is not None:
        class_conf[1] = args.head_conf
        class_conf[4] = args.head_conf
    if args.blur_conf is not None:
        class_conf[5] = args.blur_conf
        class_conf[6] = args.blur_conf
    min_conf = min(class_conf.values())

    use_half = str(args.device).lower() != "cpu"
    print(f"Loading 7-class model: {model_path} on device={args.device} (half={use_half})...")
    model = YOLO(str(model_path))

    cls_counts = Counter()
    cls_conf_sums = Counter()
    removed = Counter()
    active_paths: list[Path] = []
    empty_count = 0

    t0 = time.time()
    for idx, img_path in enumerate(images, 1):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]

        dets: list[list[float]] = []
        # Full-image inference
        res_full = model.predict(
            im,
            imgsz=args.imgsz,
            conf=min_conf,
            iou=args.iou,
            device=args.device,
            half=use_half,
            verbose=False,
        )[0]
        if res_full.boxes is not None and len(res_full.boxes) > 0:
            for xyxy, conf_v, cls_v in zip(
                res_full.boxes.xyxy.cpu().numpy(),
                res_full.boxes.conf.cpu().numpy(),
                res_full.boxes.cls.cpu().numpy(),
            ):
                cid = int(cls_v)
                if float(conf_v) < class_conf.get(cid, args.conf):
                    continue
                dets.append([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), float(conf_v), float(cid)])

        # Overlapping tile inference for small/distant workers & helmets
        tiles = compute_tiles(w, h, args.tile_grid, args.tile_overlap)
        if tiles:
            crops = [im[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles]
            res_tiles = model.predict(
                crops,
                imgsz=args.tile_imgsz,
                conf=min_conf,
                iou=args.iou,
                device=args.device,
                half=use_half,
                verbose=False,
            )
            for (tx1, ty1, _, _), rt in zip(tiles, res_tiles):
                if rt.boxes is None or len(rt.boxes) == 0:
                    continue
                for xyxy, conf_v, cls_v in zip(
                    rt.boxes.xyxy.cpu().numpy(),
                    rt.boxes.conf.cpu().numpy(),
                    rt.boxes.cls.cpu().numpy(),
                ):
                    cid = int(cls_v)
                    if float(conf_v) < class_conf.get(cid, args.conf):
                        continue
                    dets.append([
                        float(xyxy[0]) + tx1,
                        float(xyxy[1]) + ty1,
                        float(xyxy[2]) + tx1,
                        float(xyxy[3]) + ty1,
                        float(conf_v),
                        float(cid),
                    ])

        merged = per_class_nms(dets, args.iou)
        cleaned = clean_ppe_logic(merged, w, h, removed)

        if not cleaned and args.separate_empty:
            shutil.copy2(img_path, empty_dir / img_path.name)
            empty_count += 1
        else:
            dst_img = img_out_dir / img_path.name
            shutil.copy2(img_path, dst_img)
            active_paths.append(dst_img)
            yolo_lines = []
            for x1, y1, x2, y2, conf_v, cls_v in cleaned:
                cid = int(cls_v)
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                bw = max(0.0, min(1.0, (x2 - x1) / w))
                bh = max(0.0, min(1.0, (y2 - y1) / h))
                if bw <= 0.0 or bh <= 0.0:
                    continue
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                cls_counts[cid] += 1
                cls_conf_sums[cid] += conf_v
            (lbl_out_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
            )

        if idx % 100 == 0 or idx == len(images):
            elapsed = time.time() - t0
            rate = elapsed / idx
            eta_m = rate * (len(images) - idx) / 60.0
            print(
                f"Processed {idx}/{len(images)} | active={len(active_paths)}, empty={empty_count} | {rate:.2f}s/img | ETA {eta_m:.1f}m"
            )

    # Save data.yaml
    data_yaml = {
        "path": ".",
        "train": "images",
        "val": "images",
        "names": CANONICAL_NAMES,
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Preview grid
    render_preview_grid(out_dir, active_paths, lbl_out_dir)

    # Optional Roboflow ZIP
    zip_path = out_dir / "auto_labeled_roboflow.zip"
    if args.zip:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_dir / "data.yaml", "data.yaml")
            for p in active_paths:
                zf.write(p, f"images/{p.name}")
                zf.write(lbl_out_dir / f"{p.stem}.txt", f"labels/{p.stem}.txt")

    # Write report
    total_boxes = sum(cls_counts.values())
    mean_conf = sum(cls_conf_sums.values()) / total_boxes if total_boxes else 0.0
    lines = [
        "# Báo cáo Auto-Labeling 1 Model Duy Nhất (7 Class)",
        "",
        f"- **Model:** `{model_path}`",
        f"- **Nguồn ảnh:** `{source_dir}` (**{len(images):,}** ảnh)",
        f"- **Tham số:** `imgsz={args.imgsz}`, `tile={args.tile_grid}x{args.tile_grid}@{args.tile_imgsz}`, `conf={args.conf}`, `head_conf={class_conf[1]}`, `blur_conf={class_conf[5]}`, `iou={args.iou}`, `device={args.device}`",
        f"- **Ảnh có nhãn (`images/`):** **{len(active_paths):,}**",
        f"- **Ảnh trống (`empty_frames/`):** **{empty_count:,}**",
        f"- **Tổng số box giữ lại:** **{total_boxes:,}** (trung bình **{total_boxes / max(1, len(active_paths)):.2f}** box/ảnh, conf TB **{mean_conf:.3f}**)",
        f"- **Box đã dọn tự động:** `tiny={removed['tiny']}`, `head_on_helmet={removed['head_on_helmet']}`, `clothes_on_safety={removed['clothes_on_safety']}`, `blur_on_self={removed['blur_on_self']}`",
        "",
        "## Thống kê theo từng Class",
        "",
        "| ID | Class | Số box | Tỉ lệ (%) | Confidence TB |",
        "| :---: | :--- | ---: | ---: | ---: |",
    ]
    for cid, cname in enumerate(CANONICAL_NAMES):
        cnt = cls_counts[cid]
        pct = cnt * 100.0 / total_boxes if total_boxes else 0.0
        cmean = cls_conf_sums[cid] / cnt if cnt else 0.0
        lines.append(f"| {cid} | `{cname}` | {cnt:,} | {pct:.2f}% | {cmean:.3f} |")

    if args.zip and zip_path.exists():
        lines.extend([
            "",
            "## Đóng gói Roboflow",
            f"- **File Roboflow ZIP:** `{zip_path}` ({len(active_paths):,} ảnh, {zip_path.stat().st_size / (1024 * 1024):.2f} MB)",
        ])

    report_path = out_dir / "auto_label_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Done! Active={len(active_paths)}, Empty={empty_count}, Boxes={total_boxes}, Report={report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-model 7-class PPE auto-labeler with tiling & cleanup.")
    parser.add_argument("--model", default=r"d:\MLggcolab\runs\teacher_yolo11x\yolo11x_sfchd\weights\best.pt", help="Path to 7-class YOLO .pt model")
    parser.add_argument("--source", default=r"d:\MLggcolab\data\vn_cctv\frames\images", help="Input images folder")
    parser.add_argument("--out", default=r"d:\MLggcolab\data\vn_cctv\auto_labeled_yolo11x", help="Output folder")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--head-conf", type=float, default=None, help="Optional confidence override for helmet (1) and head (4)")
    parser.add_argument("--blur-conf", type=float, default=None, help="Optional confidence override for blur_head (5) and blur_clothes (6)")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Full-image inference size")
    parser.add_argument("--tile-grid", type=int, default=3, help="Tile grid size (3 = 3x3; <=1 disables)")
    parser.add_argument("--tile-imgsz", type=int, default=512, help="Tile crop inference size")
    parser.add_argument("--tile-overlap", type=float, default=0.20, help="Tile overlap ratio")
    parser.add_argument("--device", default="0", help="CUDA device or 'cpu'")
    parser.add_argument("--separate-empty", action="store_true", help="Move empty frames to empty_frames/")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dir")
    parser.add_argument("--zip", action="store_true", help="Pack auto_labeled_roboflow.zip")
    args = parser.parse_args()
    run_auto_label(args)


if __name__ == "__main__":
    main()
