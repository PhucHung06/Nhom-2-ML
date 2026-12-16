import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None
import matplotlib
import numpy as np
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CANONICAL_NAMES = [
    "person",
    "helmet",
    "self_clothes",
    "safety_clothes",
    "head",
    "blur_head",
    "blur_clothes",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EDGE_EPS = 1e-6
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "data" / "vn_cctv" / "auto_labeled_qwen3vl"
OUT_DIR = ROOT_DIR / "data" / "vn_cctv_qwen3vl_dataset"


def parse_vid_frame(name: str) -> tuple[str, int]:
    """Extract (video_id, frame_idx) for chronological per-video sorting."""
    stem = Path(name).stem
    m = re.match(r"^(vid\d+)_(\d+)$", stem, re.I)
    if m:
        return m.group(1).lower(), int(m.group(2))
    parts = stem.split("_", 1)
    vid = parts[0].lower()
    num = int(re.sub(r"\D", "", parts[1]) or 0) if len(parts) > 1 else 0
    return vid, num


def read_image_size(img_path: Path) -> tuple[int, int] | None:
    """Đọc an toàn kích thước (width, height) của ảnh; trả về None nếu file rỗng hoặc hỏng."""
    if not img_path.exists() or img_path.stat().st_size == 0:
        return None
    if cv2 is not None:
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return None
        if im is None:
            return None
        return im.shape[1], im.shape[0]
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            return im.size
    except Exception:
        return None


def load_boxes(
    lbl_path: Path,
    num_classes: int = len(CANONICAL_NAMES),
    audit: Counter[str] | None = None,
) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for ln in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        p = ln.split()
        if len(p) != 5:
            if audit is not None:
                audit["bad_format"] += 1
            continue
        try:
            cid = int(p[0])
            xc, yc, bw, bh = map(float, p[1:5])
        except ValueError:
            if audit is not None:
                audit["bad_format"] += 1
            continue

        if not (0 <= cid < num_classes):
            if audit is not None:
                audit["bad_class"] += 1
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            if audit is not None:
                audit["bad_box"] += 1
            continue

        if (
            xc - bw / 2.0 < -EDGE_EPS
            or xc + bw / 2.0 > 1.0 + EDGE_EPS
            or yc - bh / 2.0 < -EDGE_EPS
            or yc + bh / 2.0 > 1.0 + EDGE_EPS
        ):
            if audit is not None:
                audit["edge_overflow"] += 1

        boxes.append((cid, xc, yc, bw, bh))
    return boxes


def temporal_split_by_video(
    by_vid: dict[str, list[Path]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[Path], list[Path], list[Path], dict[str, tuple[int, int, int]]]:
    """Chia tuần tự theo thời gian từng video thành Train / Val / Test (mặc định 70/15/15)."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio, test_ratio phải >= 0 và tổng phải nhỏ hơn 1.0")

    train_items: list[Path] = []
    val_items: list[Path] = []
    test_items: list[Path] = []
    vid_split_stats: dict[str, tuple[int, int, int]] = {}

    for vid in sorted(by_vid.keys()):
        v_imgs = by_vid[vid]
        n = len(v_imgs)
        if n >= 3:
            n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
            n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                remain = n - n_train
                if val_ratio > 0 and test_ratio > 0:
                    n_val = remain // 2
                    n_test = remain - n_val
                elif val_ratio > 0:
                    n_val, n_test = remain, 0
                elif test_ratio > 0:
                    n_val, n_test = 0, remain
                else:
                    n_val, n_test = 0, 0
        elif n == 2:
            if val_ratio > 0:
                n_train, n_val, n_test = 1, 1, 0
            elif test_ratio > 0:
                n_train, n_val, n_test = 1, 0, 1
            else:
                n_train, n_val, n_test = 2, 0, 0
        else:
            n_train, n_val, n_test = n, 0, 0

        train_items.extend(v_imgs[:n_train])
        val_items.extend(v_imgs[n_train : n_train + n_val])
        test_items.extend(v_imgs[n_train + n_val :])
        vid_split_stats[vid] = (n_train, n_val, n_test)

    assert not (set(train_items) & set(val_items)), "Trùng ảnh giữa train và val"
    assert not (set(train_items) & set(test_items)), "Trùng ảnh giữa train và test"
    assert not (set(val_items) & set(test_items)), "Trùng ảnh giữa val và test"
    return train_items, val_items, test_items, vid_split_stats


def main() -> None:
    src_img_dir = SRC_DIR / "images"
    src_lbl_dir = SRC_DIR / "labels"
    assert src_img_dir.exists() and src_lbl_dir.exists(), f"Missing source dirs in {SRC_DIR}"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR, ignore_errors=True)
    dst_img_dir = OUT_DIR / "images"
    dst_lbl_dir = OUT_DIR / "labels"
    eda_dir = OUT_DIR / "eda"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    eda_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(
        (p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
        key=lambda p: parse_vid_frame(p.name),
    )
    assert imgs, "No images found!"

    # Group by video and do chronological 70/15/15 split (Train / Val / Test)
    by_vid: dict[str, list[Path]] = defaultdict(list)
    for p in imgs:
        vid, _ = parse_vid_frame(p.name)
        by_vid[vid].append(p)

    train_items, val_items, test_items, vid_split_stats = temporal_split_by_video(
        by_vid, val_ratio=0.15, test_ratio=0.15
    )

    # Copy images & labels, validate zero-empty labels, collect EDA stats
    split_map = {p.name: "train" for p in train_items}
    split_map.update({p.name: "val" for p in val_items})
    split_map.update({p.name: "test" for p in test_items})

    cls_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    boxes_per_img: list[int] = []
    res_counter: Counter[tuple[int, int]] = Counter()
    heights_pct: dict[int, list[float]] = defaultdict(list)
    coco_scales: dict[int, Counter[str]] = defaultdict(Counter)
    centers_xy: dict[int, list[tuple[float, float]]] = defaultdict(list)
    missing_or_empty = []
    label_audit: Counter[str] = Counter()

    for p in imgs:
        img_size = read_image_size(p)
        if img_size is None:
            missing_or_empty.append((p.name, "corrupt_image"))
            continue
        lbl_src = src_lbl_dir / f"{p.stem}.txt"
        if not lbl_src.exists():
            missing_or_empty.append((p.name, "missing"))
            continue
        boxes = load_boxes(lbl_src, audit=label_audit)
        if not boxes:
            missing_or_empty.append((p.name, "empty"))
            continue

        shutil.copy2(p, dst_img_dir / p.name)
        shutil.copy2(lbl_src, dst_lbl_dir / lbl_src.name)

        w, h = img_size
        res_counter[(w, h)] += 1
        sp = split_map[p.name]
        boxes_per_img.append(len(boxes))

        for cid, xc, yc, bw, bh in boxes:
            cls_counts[sp][cid] += 1
            heights_pct[cid].append(bh * 100.0)
            centers_xy[cid].append((xc, yc))
            area_px = (bw * w) * (bh * h)
            if area_px < 32.0 ** 2:
                coco_scales[cid]["small"] += 1
            elif area_px < 96.0 ** 2:
                coco_scales[cid]["medium"] += 1
            else:
                coco_scales[cid]["large"] += 1

    if any(label_audit.values()):
        audit_msg = ", ".join(f"{k}={v}" for k, v in sorted(label_audit.items()) if v > 0)
        print(f"Cảnh báo kiểm tra nhãn VN CCTV: {audit_msg}")
    assert not missing_or_empty, f"Found invalid images/labels: {missing_or_empty[:5]}"

    # Write train.txt, val.txt, test.txt, data.yaml
    (OUT_DIR / "train.txt").write_text(
        "\n".join(f"./images/{p.name}" for p in train_items) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val.txt").write_text(
        "\n".join(f"./images/{p.name}" for p in val_items) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "test.txt").write_text(
        "\n".join(f"./images/{p.name}" for p in test_items) + "\n", encoding="utf-8"
    )
    data_yaml = {
        "path": ".",
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": CANONICAL_NAMES,
    }
    (OUT_DIR / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Pack and verify data.zip
    zip_path = OUT_DIR / "data.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("data.yaml", "train.txt", "val.txt", "test.txt"):
            zf.write(OUT_DIR / fn, fn)
        for p in imgs:
            zf.write(dst_img_dir / p.name, f"images/{p.name}")
            zf.write(dst_lbl_dir / f"{p.stem}.txt", f"labels/{p.stem}.txt")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt file in data.zip: {bad}"
        zip_entries = len(zf.namelist())

    # --- Generate 5 EDA Charts ---
    plt.rcParams.update({"font.size": 10})

    # 1. Class distribution (Train vs Val vs Test)
    x = np.arange(len(CANONICAL_NAMES))
    tr_vals = [cls_counts["train"][i] for i in range(len(CANONICAL_NAMES))]
    va_vals = [cls_counts["val"][i] for i in range(len(CANONICAL_NAMES))]
    te_vals = [cls_counts["test"][i] for i in range(len(CANONICAL_NAMES))]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w_bar = 0.26
    b1 = ax.bar(x - w_bar, tr_vals, w_bar, label="Train (70%)", color="#2b7bba")
    b2 = ax.bar(x, va_vals, w_bar, label="Val (15%)", color="#e67e22")
    b3 = ax.bar(x + w_bar, te_vals, w_bar, label="Test (15%)", color="#27ae60")
    ax.bar_label(b1, padding=2, fontsize=7)
    ax.bar_label(b2, padding=2, fontsize=7)
    ax.bar_label(b3, padding=2, fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CANONICAL_NAMES, rotation=15)
    ax.set_ylabel("Số lượng Bounding Box")
    ax.set_title("Phân bố 7 Class trong VN CCTV Dataset (Train vs Val vs Test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(eda_dir / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Video distribution
    vids = sorted(vid_split_stats.keys())
    vx = np.arange(len(vids))
    v_tr = [vid_split_stats[v][0] for v in vids]
    v_va = [vid_split_stats[v][1] for v in vids]
    v_te = [vid_split_stats[v][2] for v in vids]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(vx, v_tr, label="Train (70% đầu)", color="#27ae60")
    ax.bar(vx, v_va, bottom=v_tr, label="Val (15% giữa)", color="#f39c12")
    ax.bar(vx, v_te, bottom=np.array(v_tr) + np.array(v_va), label="Test (15% cuối)", color="#e74c3c")
    for i, (t, va, te) in enumerate(zip(v_tr, v_va, v_te)):
        ax.text(i, t + va + te + 2, f"{t+va+te}", ha="center", fontsize=8)
    ax.set_xticks(vx)
    ax.set_xticklabels(vids)
    ax.set_ylabel("Số ảnh")
    ax.set_title("Phân bố ảnh theo từng Video (Temporal Split 70/15/15 chống Data Leakage)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(eda_dir / "02_video_distribution.png", dpi=150)
    plt.close(fig)

    # 3. BBox height % & COCO scale distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    bp_data = [heights_pct[i] if heights_pct[i] else [0.0] for i in range(len(CANONICAL_NAMES))]
    ax1.boxplot(bp_data, tick_labels=CANONICAL_NAMES, showfliers=False)
    ax1.set_xticklabels(CANONICAL_NAMES, rotation=20)
    ax1.set_ylabel("Chiều cao Box (% chiều cao ảnh)")
    ax1.set_title("Kích thước tương đối theo Class (Box Height %)")
    ax1.grid(axis="y", alpha=0.3)

    small_pct = []
    med_pct = []
    large_pct = []
    for i in range(len(CANONICAL_NAMES)):
        tot = sum(coco_scales[i].values()) or 1
        small_pct.append(coco_scales[i]["small"] * 100.0 / tot)
        med_pct.append(coco_scales[i]["medium"] * 100.0 / tot)
        large_pct.append(coco_scales[i]["large"] * 100.0 / tot)
    ax2.bar(x, small_pct, label="Small (<32² px)", color="#e74c3c")
    ax2.bar(x, med_pct, bottom=small_pct, label="Medium (32²–96² px)", color="#f1c40f")
    ax2.bar(x, large_pct, bottom=np.array(small_pct) + np.array(med_pct), label="Large (>96² px)", color="#2ecc71")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CANONICAL_NAMES, rotation=20)
    ax2.set_ylabel("Tỉ lệ (%)")
    ax2.set_title("Tỉ lệ đối tượng Nhỏ / Vừa / Lớn (chuẩn COCO)")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(eda_dir / "03_bbox_size_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Spatial heatmap (person & helmet)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, cid, title in zip(axes, (0, 1), ("Phân bố vị trí tâm `person`", "Phân bố vị trí tâm `helmet`")):
        pts = centers_xy[cid]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        h2d, _, _ = np.histogram2d(xs, ys, bins=32, range=[[0, 1], [0, 1]])
        im_h = ax.imshow(h2d.T, origin="upper", cmap="inferno", extent=[0, 1, 1, 0], aspect="auto")
        fig.colorbar(im_h, ax=ax, fraction=0.046)
        ax.set_title(title)
        ax.set_xlabel("X (chuẩn hóa)")
        ax.set_ylabel("Y (chuẩn hóa)")
    plt.tight_layout()
    plt.savefig(eda_dir / "04_spatial_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Boxes per image histogram
    fig, ax = plt.subplots(figsize=(9, 4.5))
    max_b = max(boxes_per_img)
    ax.hist(boxes_per_img, bins=range(1, max_b + 2), color="#8e44ad", edgecolor="white", alpha=0.85)
    mean_b = float(np.mean(boxes_per_img))
    med_b = float(np.median(boxes_per_img))
    ax.axvline(mean_b, color="#e74c3c", linestyle="--", linewidth=1.8, label=f"Trung bình = {mean_b:.2f}")
    ax.axvline(med_b, color="#2ecc71", linestyle="-.", linewidth=1.8, label=f"Trung vị = {med_b:.1f}")
    ax.set_xlabel("Số Box trên mỗi ảnh")
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title("Phân bố mật độ Box trên mỗi ảnh")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(eda_dir / "05_boxes_per_image.png", dpi=150)
    plt.close(fig)

    # Write eda_report.md
    total_tr_b = sum(cls_counts["train"].values())
    total_va_b = sum(cls_counts["val"].values())
    total_te_b = sum(cls_counts["test"].values())
    total_all_b = total_tr_b + total_va_b + total_te_b
    zip_mb = zip_path.stat().st_size / (1024 * 1024)

    md = [
        "# Báo cáo EDA & Đóng gói Dataset VN CCTV (Qwen3-VL Clean)",
        "",
        f"- **Thư mục dataset:** `{OUT_DIR}`",
        f"- **File nén Colab (`data.zip`):** `{zip_path}` (**{zip_mb:.2f} MB**, `{zip_entries:,}` entries, `testzip() == None`)",
        f"- **Tổng số ảnh:** **{len(imgs):,}** (`Train: {len(train_items):,}` / `Val: {len(val_items):,}` / `Test: {len(test_items):,}` theo tỷ lệ 70/15/15 **Temporal Split từng video**)",
        f"- **Tổng số bounding box:** **{total_all_b:,}** (`Train: {total_tr_b:,}` / `Val: {total_va_b:,}` / `Test: {total_te_b:,}` | trung bình **{mean_b:.2f}** box/ảnh, trung vị **{med_b:.1f}**)",
        "",
        "## 1. Phân bố 7 Class (Train vs Val vs Test)",
        "",
        "| ID | Class | Train | Val | Test | Tổng | Tỉ lệ (%) | Small (<32²) | Height Median (%) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cid, cname in enumerate(CANONICAL_NAMES):
        tr_c = cls_counts["train"][cid]
        va_c = cls_counts["val"][cid]
        te_c = cls_counts["test"][cid]
        tot_c = tr_c + va_c + te_c
        pct_c = tot_c * 100.0 / total_all_b
        s_pct = coco_scales[cid]["small"] * 100.0 / max(1, tot_c)
        h_med = float(np.median(heights_pct[cid])) if heights_pct[cid] else 0.0
        md.append(f"| {cid} | `{cname}` | {tr_c:,} | {va_c:,} | {te_c:,} | {tot_c:,} | {pct_c:.2f}% | {s_pct:.1f}% | {h_med:.2f}% |")

    md.extend([
        "",
        "## 2. Phân bố Temporal Split theo từng Video",
        "",
        "| Video | Train (70% đầu) | Val (15% giữa) | Test (15% cuối) | Tổng ảnh |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for vid in vids:
        t, va, te = vid_split_stats[vid]
        md.append(f"| `{vid}` | {t} | {va} | {te} | {t + va + te} |")

    md.extend([
        "",
        "## 3. Độ phân giải ảnh",
        "",
        "| Kích thước (W×H) | Số ảnh |",
        "| :--- | ---: |",
    ])
    for (w, h), cnt in res_counter.most_common():
        md.append(f"| `{w}×{h}` | {cnt:,} |")

    (eda_dir / "eda_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done! Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)}, Boxes={total_all_b}, ZIP={zip_mb:.2f}MB")


if __name__ == "__main__":
    main()
