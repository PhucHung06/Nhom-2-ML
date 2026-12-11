import argparse
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml

CANONICAL_NAMES = [
    "person",
    "helmet",
    "self_clothes",
    "safety_clothes",
    "head",
    "blur_head",
    "blur_clothes",
]
CANONICAL_ID = {name: idx for idx, name in enumerate(CANONICAL_NAMES)}
RF_SUFFIX_RE = re.compile(r"_jpg\.rf\.[0-9a-fA-F]+$")


def strip_rf_stem(stem: str) -> str:
    """Strip Roboflow export hash suffix (e.g. vid01_0001_jpg.rf.xxx -> vid01_0001)."""
    return RF_SUFFIX_RE.sub("", stem)


def box_area(b: list[float]) -> float:
    return max(0.0, b[3]) * max(0.0, b[4])


def inter_area(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def iou(a: list[float], b: list[float]) -> float:
    inter = inter_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 1e-9 else 0.0


def contain(a: list[float], b: list[float]) -> float:
    inter = inter_area(a, b)
    m = min(box_area(a), box_area(b))
    return inter / m if m > 1e-9 else 0.0


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def clean_boxes(boxes: list[list[float]], w: int, h: int, removed: Counter) -> list[list[float]]:
    """Apply standard PPE box logic cleanup on auto-labeled boxes."""
    step1 = []
    for b in boxes:
        if b[3] * w < 6.0 or b[4] * h < 6.0:
            removed["tiny"] += 1
        else:
            step1.append(b)

    step1_sorted = sorted(step1, key=box_area, reverse=True)
    step2 = []
    for b in step1_sorted:
        if any(int(k[0]) == int(b[0]) and iou(k, b) > 0.65 for k in step2):
            removed["same_class_dup"] += 1
        else:
            step2.append(b)

    helmets = [b for b in step2 if int(b[0]) == 1]
    step3 = []
    for b in step2:
        if int(b[0]) in (4, 5) and any(iou(b, hm) > 0.25 or contain(b, hm) > 0.50 for hm in helmets):
            removed["head_on_helmet"] += 1
        else:
            step3.append(b)

    safeties = [b for b in step3 if int(b[0]) == 3]
    selfs = [b for b in step3 if int(b[0]) == 2]
    step4 = []
    for b in step3:
        cid = int(b[0])
        if cid in (2, 6) and any(iou(b, sc) > 0.35 or contain(b, sc) > 0.65 for sc in safeties):
            removed["clothes_on_safety"] += 1
        elif cid == 6 and any(iou(b, sf) > 0.35 or contain(b, sf) > 0.65 for sf in selfs):
            removed["blur_on_self"] += 1
        else:
            step4.append(b)
    return step4


def parse_yolo_label(
    lbl_path: Path,
    id_map: dict[int, int] | None = None,
) -> list[list[float]]:
    """Parse YOLO label lines, optionally remapping class IDs and clamping coordinates."""
    if not lbl_path.exists():
        return []
    out: list[list[float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        raw_cid = int(parts[0])
        cid = id_map[raw_cid] if id_map is not None else raw_cid
        if not (0 <= cid < len(CANONICAL_NAMES)):
            continue
        xc, yc, bw, bh = map(clamp01, map(float, parts[1:5]))
        if bw <= 0.0 or bh <= 0.0:
            continue
        out.append([float(cid), xc, yc, bw, bh])
    return out


def natural_frame_key(name: str) -> tuple[str, int, str]:
    stem = Path(name).stem
    m = re.match(r"^(vid\d+)_(\d+)$", stem)
    if m:
        return (m.group(1), int(m.group(2)), stem)
    return (stem, 0, stem)


def merge_datasets(
    part1_dir: Path,
    batch1_dir: Path,
    part1_zip_path: Path,
    batch2_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.20,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir = out_dir / "images"
    out_lbl_dir = out_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1) Build Part 1 class remap from Roboflow data.yaml
    rf_yaml = yaml.safe_load((part1_dir / "data.yaml").read_text(encoding="utf-8"))
    rf_names = rf_yaml["names"]
    part1_id_map = {idx: CANONICAL_ID[name] for idx, name in enumerate(rf_names)}

    # 2) Exclude all 339 stems belonging to Part 1 original split from Batch 1
    with zipfile.ZipFile(part1_zip_path, "r") as zf:
        excluded_part1_stems = {
            Path(n).stem for n in zf.namelist() if n.startswith("images/") and n.endswith(".jpg")
        }

    records: dict[str, dict] = {}
    src_counts = Counter()
    removed = Counter()

    # Source 1: Part 1 (Human-edited on Roboflow)
    p1_img_dir = part1_dir / "train" / "images"
    p1_lbl_dir = part1_dir / "train" / "labels"
    for img_path in sorted(p1_img_dir.glob("*.jpg")):
        canon_stem = strip_rf_stem(img_path.stem)
        canon_name = f"{canon_stem}.jpg"
        boxes = parse_yolo_label(p1_lbl_dir / f"{img_path.stem}.txt", id_map=part1_id_map)
        if not boxes:
            removed["part1_empty"] += 1
            continue
        assert canon_name not in records, f"Duplicate stem in Part 1: {canon_name}"
        records[canon_name] = {"src_img": img_path, "boxes": boxes, "source": "part1_human"}
        src_counts["part1_human"] += 1

    # Source 2: Batch 1 remaining (Part 2 + Part 3 auto-labeled)
    b1_img_dir = batch1_dir / "images"
    b1_lbl_dir = batch1_dir / "labels"
    for img_path in sorted(b1_img_dir.glob("*.jpg")):
        if img_path.stem in excluded_part1_stems:
            continue
        im = cv2.imread(str(img_path))
        assert im is not None, f"Unreadable image: {img_path}"
        h, w = im.shape[:2]
        raw_boxes = parse_yolo_label(b1_lbl_dir / f"{img_path.stem}.txt")
        boxes = clean_boxes(raw_boxes, w, h, removed)
        if not boxes:
            removed["batch1_empty_after_clean"] += 1
            continue
        assert img_path.name not in records, f"Duplicate filename from Batch 1: {img_path.name}"
        records[img_path.name] = {"src_img": img_path, "boxes": boxes, "source": "batch1_auto_p2p3"}
        src_counts["batch1_auto_p2p3"] += 1

    # Source 3: Batch 2 cleaned
    b2_img_dir = batch2_dir / "images"
    b2_lbl_dir = batch2_dir / "labels"
    for img_path in sorted(b2_img_dir.glob("*.jpg")):
        boxes = parse_yolo_label(b2_lbl_dir / f"{img_path.stem}.txt")
        if not boxes:
            removed["batch2_empty"] += 1
            continue
        assert img_path.name not in records, f"Duplicate filename from Batch 2: {img_path.name}"
        records[img_path.name] = {"src_img": img_path, "boxes": boxes, "source": "batch2_clean"}
        src_counts["batch2_clean"] += 1

    # Write images & labels and group by video for anti-leakage temporal 80/20 split
    by_vid: dict[str, list[str]] = defaultdict(list)
    for name in sorted(records, key=natural_frame_key):
        rec = records[name]
        shutil.copy2(rec["src_img"], out_img_dir / name)
        lbl_lines = [
            f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in rec["boxes"]
        ]
        (out_lbl_dir / f"{Path(name).stem}.txt").write_text(
            "\n".join(lbl_lines) + "\n", encoding="utf-8"
        )
        vid = name.split("_")[0]
        by_vid[vid].append(name)

    train_names: list[str] = []
    val_names: list[str] = []
    vid_split_stats: list[tuple[str, int, int, int]] = []
    for vid in sorted(by_vid):
        v_list = by_vid[vid]
        n_val = max(1, int(round(len(v_list) * val_ratio))) if len(v_list) >= 5 else 1
        n_train = len(v_list) - n_val
        t_part = v_list[:n_train]
        v_part = v_list[n_train:]
        train_names.extend(t_part)
        val_names.extend(v_part)
        vid_split_stats.append((vid, len(v_list), len(t_part), len(v_part)))

    (out_dir / "train.txt").write_text(
        "\n".join(f"./images/{n}" for n in train_names) + "\n", encoding="utf-8"
    )
    (out_dir / "val.txt").write_text(
        "\n".join(f"./images/{n}" for n in val_names) + "\n", encoding="utf-8"
    )

    data_yaml = {
        "path": ".",
        "train": "train.txt",
        "val": "val.txt",
        "names": CANONICAL_NAMES,
    }
    (out_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Pack data.zip for Colab
    zip_path = out_dir / "data.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ["data.yaml", "train.txt", "val.txt"]:
            zf.write(out_dir / fn, fn)
        for name in sorted(records, key=natural_frame_key):
            stem = Path(name).stem
            zf.write(out_img_dir / name, f"images/{name}")
            zf.write(out_lbl_dir / f"{stem}.txt", f"labels/{stem}.txt")

    # Compute class distribution across Total / Train / Val
    cnt_total, cnt_train, cnt_val = Counter(), Counter(), Counter()
    train_set, val_set = set(train_names), set(val_names)
    for name, rec in records.items():
        for b in rec["boxes"]:
            cid = int(b[0])
            cnt_total[cid] += 1
            if name in train_set:
                cnt_train[cid] += 1
            elif name in val_set:
                cnt_val[cid] += 1

    # Write merge_report.md
    total_imgs = len(records)
    total_boxes = sum(cnt_total.values())
    lines = [
        "# Báo cáo Tổng hợp Bộ dữ liệu Công trường Việt Nam (`vn_cctv_final`)",
        "",
        f"- **Tổng số ảnh sạch:** **{total_imgs:,}** ảnh (`Train`: **{len(train_names):,}** | `Val`: **{len(val_names):,}** — chia 80/20 theo cụm thời gian từng video chống rò rỉ dữ liệu)",
        f"- **Nguồn gộp:**",
        f"  - Part 1 (Sửa tay Roboflow): **{src_counts['part1_human']:,}** ảnh",
        f"  - Part 2 + 3 (Auto-label Đợt 1 đã dọn box): **{src_counts['batch1_auto_p2p3']:,}** ảnh",
        f"  - Đợt 2 (Lọc trùng + dọn box): **{src_counts['batch2_clean']:,}** ảnh",
        f"- **Box đã dọn tự động ở Part 2+3:** `tiny={removed['tiny']}`, `same_class_dup={removed['same_class_dup']}`, `head_on_helmet={removed['head_on_helmet']}`, `clothes_on_safety={removed['clothes_on_safety']}`, `blur_on_self={removed['blur_on_self']}`",
        f"- **Tổng số bounding boxes:** **{total_boxes:,}** (trung bình **{total_boxes/total_imgs:.2f}** box/ảnh)",
        f"- **File nén cho Colab:** `data.zip` ({zip_path.stat().st_size/(1024*1024):.2f} MB)",
        "",
        "## Phân bố 7 Class (Chuẩn hóa đúng thứ tự gốc)",
        "",
        "| ID | Class | Tổng Box | Tỉ lệ (%) | Train | Val |",
        "| :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for cid, cname in enumerate(CANONICAL_NAMES):
        pct = cnt_total[cid] * 100.0 / total_boxes if total_boxes else 0.0
        lines.append(
            f"| {cid} | `{cname}` | {cnt_total[cid]:,} | {pct:.2f}% | {cnt_train[cid]:,} | {cnt_val[cid]:,} |"
        )

    lines.extend([
        "",
        "## Chia Train / Val theo từng Video (80/20 Anti-Leakage)",
        "",
        "| Video | Tổng ảnh | Train (80%) | Val (20%) |",
        "| :--- | ---: | ---: | ---: |",
    ])
    for vid, tot, tr, va in vid_split_stats:
        lines.append(f"| `{vid}` | {tot} | {tr} | {va} |")

    (out_dir / "merge_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Strict verification
    assert len(train_names) + len(val_names) == total_imgs
    assert not (train_set & val_set)
    for cid in range(len(CANONICAL_NAMES)):
        assert cnt_train[cid] > 0, f"Class {cid} missing in train!"
        assert cnt_val[cid] > 0, f"Class {cid} missing in val!"
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None

    print(f"MERGED SUCCESSFULLY -> {out_dir}")
    print(f"Images: {total_imgs} (train={len(train_names)}, val={len(val_names)}) | Boxes: {total_boxes}")
    print(f"Sources: {dict(src_counts)}")
    print(f"Removed (P2+P3 cleanup): {dict(removed)}")
    for cid, cname in enumerate(CANONICAL_NAMES):
        print(f"  {cid} {cname:14s}: total={cnt_total[cid]:5d} | train={cnt_train[cid]:5d} | val={cnt_val[cid]:5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge VN CCTV PPE datasets into canonical 7-class YOLOv8 format.")
    parser.add_argument("--part1", type=Path, default=Path(r"c:\Users\hphuc\Downloads\nhom2ML.v1i.yolov8"))
    parser.add_argument("--batch1", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv\auto_labeled"))
    parser.add_argument("--part1-zip", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv\auto_labeled\split_3_members\part1_339_images.zip"))
    parser.add_argument("--batch2", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv\auto_labeled_2_clean"))
    parser.add_argument("--out", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv_final"))
    parser.add_argument("--val-ratio", type=float, default=0.20)
    args = parser.parse_args()
    merge_datasets(args.part1, args.batch1, args.part1_zip, args.batch2, args.out, args.val_ratio)


if __name__ == "__main__":
    main()
