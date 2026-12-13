import argparse
import math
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
HEAD_GROUP = {1, 4, 5}
CLOTHES_GROUP = {2, 3, 6}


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
    tile_w = int(math.ceil(w / (grid - (grid - 1) * overlap)))
    tile_h = int(math.ceil(h / (grid - (grid - 1) * overlap)))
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
    dets: list[list[float]], iou_thresh: float, contain_thresh: float = 0.80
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


def pick_best_group_box(candidates: list[list[float]], blur_id: int) -> list[float] | None:
    """Pick at most 1 box from a PPE group, preferring non-blur classes when available."""
    if not candidates:
        return None
    non_blur = [c for c in candidates if int(c[5]) != blur_id]
    pool = non_blur if non_blur else candidates
    return max(pool, key=lambda x: x[4])


def detect_persons_stage1(
    person_model: YOLO,
    im: np.ndarray,
    w: int,
    h: int,
    args: argparse.Namespace,
    use_half: bool,
) -> list[list[float]]:
    """Detect person boxes using full-image + overlapping tiles with COCO pretrained model."""
    full_dets: list[list[float]] = []
    res_full = person_model.predict(
        im,
        imgsz=args.person_imgsz,
        conf=args.person_conf,
        iou=args.iou,
        classes=[0],
        device=args.device,
        half=use_half,
        verbose=False,
    )[0]
    if res_full.boxes is not None and len(res_full.boxes) > 0:
        for xyxy, conf_v in zip(res_full.boxes.xyxy.cpu().numpy(), res_full.boxes.conf.cpu().numpy()):
            full_dets.append([float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]), float(conf_v), 0.0])

    full_persons = per_class_nms(full_dets, iou_thresh=0.50, contain_thresh=0.75)

    tile_dets: list[list[float]] = []
    tiles = compute_tiles(w, h, args.tile_grid, args.tile_overlap)
    if tiles:
        crops = [im[y1:y2, x1:x2] for (x1, y1, x2, y2) in tiles]
        res_tiles = person_model.predict(
            crops,
            imgsz=args.tile_imgsz,
            conf=args.person_conf,
            iou=args.iou,
            classes=[0],
            device=args.device,
            half=use_half,
            verbose=False,
        )
        for (tx1, ty1, _, _), rt in zip(tiles, res_tiles):
            if rt.boxes is None or len(rt.boxes) == 0:
                continue
            for xyxy, conf_v in zip(rt.boxes.xyxy.cpu().numpy(), rt.boxes.conf.cpu().numpy()):
                tile_dets.append([
                    float(xyxy[0]) + tx1,
                    float(xyxy[1]) + ty1,
                    float(xyxy[2]) + tx1,
                    float(xyxy[3]) + ty1,
                    float(conf_v),
                    0.0,
                ])

    rescued_tile_dets: list[list[float]] = []
    for td in tile_dets:
        if (td[2] - td[0]) > 0.25 * w or (td[3] - td[1]) > 0.30 * h:
            continue
        if any(
            iou_xyxy(td[:4], fp[:4]) > 0.25 or contain_xyxy(td[:4], fp[:4]) > 0.50
            for fp in full_persons
        ):
            continue
        rescued_tile_dets.append(td)

    tile_persons = per_class_nms(rescued_tile_dets, iou_thresh=0.45, contain_thresh=0.70)
    merged = full_persons + tile_persons
    persons = []
    for d in merged:
        x1 = max(0.0, min(float(w), d[0]))
        y1 = max(0.0, min(float(h), d[1]))
        x2 = max(0.0, min(float(w), d[2]))
        y2 = max(0.0, min(float(h), d[3]))
        if (x2 - x1) < 10.0 or (y2 - y1) < 14.0:
            continue
        persons.append([x1, y1, x2, y2, d[4], 0.0])
    return persons


def detect_ppe_stage2(
    ppe_model: YOLO,
    im: np.ndarray,
    w: int,
    h: int,
    persons: list[list[float]],
    ppe_conf_map: dict[int, float],
    min_ppe_conf: float,
    args: argparse.Namespace,
    use_half: bool,
) -> tuple[list[list[float]], Counter]:
    """Crop each person with 12% padding, run PPE model in batch, and enforce 1 head + 1 clothes per person."""
    stats = Counter()
    if not persons:
        return [], stats

    crops = []
    crop_meta = []
    for p in persons:
        px1, py1, px2, py2 = p[:4]
        pw, ph = px2 - px1, py2 - py1
        pad_x, pad_y = 0.15 * pw, 0.15 * ph
        cx1 = max(0, int(math.floor(px1 - pad_x)))
        cy1 = max(0, int(math.floor(py1 - pad_y)))
        cx2 = min(w, int(math.ceil(px2 + pad_x)))
        cy2 = min(h, int(math.ceil(py2 + pad_y)))
        if cx2 - cx1 < 4 or cy2 - cy1 < 4:
            continue
        crops.append(im[cy1:cy2, cx1:cx2])
        crop_meta.append((p, cx1, cy1))

    if not crops:
        return [], stats

    res_crops = ppe_model.predict(
        crops,
        imgsz=args.crop_imgsz,
        conf=min_ppe_conf,
        iou=args.iou,
        device=args.device,
        half=use_half,
        verbose=False,
    )

    final_dets: list[list[float]] = []
    for (p, ox, oy), res in zip(crop_meta, res_crops):
        final_dets.append(p)
        px1, py1, px2, py2 = p[:4]
        pw, ph = px2 - px1, py2 - py1
        if res.boxes is None or len(res.boxes) == 0:
            continue

        head_cands: list[list[float]] = []
        clothes_cands: list[list[float]] = []

        for xyxy, conf_v, cls_v in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
        ):
            cid = int(cls_v)
            if cid == 0:
                continue
            conf_f = float(conf_v)
            if conf_f < ppe_conf_map.get(cid, args.ppe_conf):
                continue

            bx1 = max(0.0, min(float(w), float(xyxy[0]) + ox))
            by1 = max(0.0, min(float(h), float(xyxy[1]) + oy))
            bx2 = max(0.0, min(float(w), float(xyxy[2]) + ox))
            by2 = max(0.0, min(float(h), float(xyxy[3]) + oy))
            if (bx2 - bx1) < 6.0 or (by2 - by1) < 6.0:
                stats["tiny_ppe"] += 1
                continue

            cx = (bx1 + bx2) / 2.0
            cy = (by1 + by2) / 2.0
            if not (px1 - 0.08 * pw <= cx <= px2 + 0.08 * pw and py1 - 0.10 * ph <= cy <= py2 + 0.05 * ph):
                stats["out_of_person"] += 1
                continue

            box = [bx1, by1, bx2, by2, conf_f, float(cid)]
            if cid in HEAD_GROUP:
                if cy > py1 + 0.60 * ph:
                    stats["head_too_low"] += 1
                    continue
                head_cands.append(box)
            elif cid in CLOTHES_GROUP:
                clothes_cands.append(box)

        best_head = pick_best_group_box(head_cands, blur_id=5)
        if best_head is not None:
            final_dets.append(best_head)
            stats["dropped_extra_head"] += max(0, len(head_cands) - 1)
        best_clothes = pick_best_group_box(clothes_cands, blur_id=6)
        if best_clothes is not None:
            final_dets.append(best_clothes)
            stats["dropped_extra_clothes"] += max(0, len(clothes_cands) - 1)

    return final_dets, stats


def render_preview_grid(out_dir: Path, active_paths: list[Path], lbl_dir: Path) -> None:
    """Save a compact preview grid of up to 12 evenly spaced active images."""
    if not active_paths:
        return
    n_show = min(12, len(active_paths))
    indices = np.linspace(0, len(active_paths) - 1, n_show, dtype=int)
    sample = [active_paths[i] for i in indices]

    cols = min(4, n_show) if n_show > 2 else n_show
    rows = math.ceil(n_show / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    axes_flat = list(np.atleast_1d(axes).flat)
    for ax in axes_flat:
        ax.axis("off")

    for ax, img_path in zip(axes_flat, sample):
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


def run_person_first(args: argparse.Namespace) -> None:
    source_dir = Path(args.source)
    out_dir = Path(args.out)
    ppe_model_path = Path(args.ppe_model)

    assert source_dir.exists(), f"Source dir not found: {source_dir}"
    assert ppe_model_path.exists(), f"PPE model not found: {ppe_model_path}"

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)

    img_out_dir = out_dir / "images"
    lbl_out_dir = out_dir / "labels"
    empty_dir = out_dir / "empty_frames"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)
    if args.separate_empty:
        empty_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    assert images, f"No images found in {source_dir}"

    use_half = str(args.device).lower() != "cpu"
    print(f"Loading Stage-1 person model: {args.person_model} on device={args.device} (half={use_half})...")
    person_model = YOLO(str(args.person_model))
    print(f"Loading Stage-2 PPE model: {ppe_model_path} on device={args.device} (half={use_half})...")
    ppe_model = YOLO(str(ppe_model_path))

    ppe_conf_map = {
        1: args.head_conf,
        2: args.ppe_conf,
        3: args.ppe_conf,
        4: args.head_conf,
        5: args.blur_conf,
        6: args.blur_conf,
    }
    min_ppe_conf = min(ppe_conf_map.values())

    cls_counts = Counter()
    cls_conf_sums = Counter()
    filter_stats = Counter()
    active_paths: list[Path] = []
    empty_count = 0

    t0 = time.time()
    for idx, img_path in enumerate(images, 1):
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]

        persons = detect_persons_stage1(person_model, im, w, h, args, use_half)
        cleaned, img_stats = detect_ppe_stage2(
            ppe_model, im, w, h, persons, ppe_conf_map, min_ppe_conf, args, use_half
        )
        filter_stats.update(img_stats)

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

    data_yaml = {
        "path": ".",
        "train": "images",
        "val": "images",
        "names": CANONICAL_NAMES,
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    render_preview_grid(out_dir, active_paths, lbl_out_dir)

    zip_path = out_dir / "auto_labeled_roboflow.zip"
    if args.zip:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_dir / "data.yaml", "data.yaml")
            for p in active_paths:
                zf.write(p, f"images/{p.name}")
                zf.write(lbl_out_dir / f"{p.stem}.txt", f"labels/{p.stem}.txt")

    total_boxes = sum(cls_counts.values())
    mean_conf = sum(cls_conf_sums.values()) / total_boxes if total_boxes else 0.0
    lines = [
        "# Báo cáo Auto-Labeling Person-First (2 Bước: COCO Person -> Crop PPE)",
        "",
        f"- **Stage 1 (Person):** `{args.person_model}` (`imgsz={args.person_imgsz}`, `tile={args.tile_grid}x{args.tile_grid}@{args.tile_imgsz}`, `person_conf={args.person_conf}`)",
        f"- **Stage 2 (PPE Crop):** `{ppe_model_path}` (`crop_imgsz={args.crop_imgsz}`, `ppe_conf={args.ppe_conf}`, `head_conf={args.head_conf}`, `blur_conf={args.blur_conf}`)",
        f"- **Nguồn ảnh:** `{source_dir}` (**{len(images):,}** ảnh)",
        f"- **Ảnh có nhãn (`images/`):** **{len(active_paths):,}**",
        f"- **Ảnh trống (`empty_frames/`):** **{empty_count:,}**",
        f"- **Tổng số box giữ lại:** **{total_boxes:,}** (trung bình **{total_boxes / max(1, len(active_paths)):.2f}** box/ảnh, conf TB **{mean_conf:.3f}**)",
        f"- **Lọc theo ngữ cảnh người:** `tiny_ppe={filter_stats['tiny_ppe']}`, `out_of_person={filter_stats['out_of_person']}`, `head_too_low={filter_stats['head_too_low']}`, `extra_head={filter_stats['dropped_extra_head']}`, `extra_clothes={filter_stats['dropped_extra_clothes']}`",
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
    parser = argparse.ArgumentParser(description="Two-stage Person-First 7-class PPE auto-labeler.")
    parser.add_argument("--person-model", default="yolo11x.pt", help="COCO pretrained person model")
    parser.add_argument(
        "--ppe-model",
        default=r"d:\MLggcolab\runs\teacher_yolo11x\yolo11x_sfchd_fast\weights\best.pt",
        help="7-class SFCHD PPE model",
    )
    parser.add_argument("--source", default=r"d:\MLggcolab\data\vn_cctv\frames\images", help="Input images folder")
    parser.add_argument("--out", default=r"d:\MLggcolab\data\vn_cctv\auto_labeled_person_first", help="Output folder")
    parser.add_argument("--person-conf", type=float, default=0.30, help="Stage-1 person confidence")
    parser.add_argument("--person-imgsz", type=int, default=960, help="Stage-1 full-image size")
    parser.add_argument("--tile-grid", type=int, default=3, help="Stage-1 tile grid size (<=1 disables)")
    parser.add_argument("--tile-imgsz", type=int, default=640, help="Stage-1 tile inference size")
    parser.add_argument("--tile-overlap", type=float, default=0.20, help="Stage-1 tile overlap ratio")
    parser.add_argument("--crop-imgsz", type=int, default=512, help="Stage-2 person-crop inference size")
    parser.add_argument("--ppe-conf", type=float, default=0.22, help="Stage-2 clothes confidence")
    parser.add_argument("--head-conf", type=float, default=0.18, help="Stage-2 helmet/head confidence")
    parser.add_argument("--blur-conf", type=float, default=0.15, help="Stage-2 blur_head/blur_clothes confidence")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold")
    parser.add_argument("--device", default="0", help="CUDA device or 'cpu'")
    parser.add_argument("--separate-empty", action="store_true", help="Move empty frames to empty_frames/")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dir")
    parser.add_argument("--zip", action="store_true", help="Pack auto_labeled_roboflow.zip")
    args = parser.parse_args()
    run_person_first(args)


if __name__ == "__main__":
    main()
