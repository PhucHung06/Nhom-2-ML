from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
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

ROOT_DIR = Path(r"d:\MLggcolab")
EDA_ROOT = ROOT_DIR / "eda"

DATASETS = {
    "sfchd": {
        "title": "SFCHD (QY_final_dataset)",
        "dir": ROOT_DIR / "data" / "QY_final_dataset",
        "is_video": False,
    },
    "vn_cctv": {
        "title": "VN CCTV (vn_cctv_qwen3vl_dataset)",
        "dir": ROOT_DIR / "data" / "vn_cctv_qwen3vl_dataset",
        "is_video": True,
    },
}


def parse_vid_id(name: str) -> str:
    stem = Path(name).stem
    m = re.match(r"^(vid\d+)_(\d+)$", stem, re.I)
    if m:
        return m.group(1).lower()
    return stem.split("_", 1)[0].lower()


def read_split_list(txt_path: Path, dataset_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for raw in txt_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        rel = line.lstrip("./").lstrip(".\\")
        paths.append(dataset_dir / rel)
    return paths


def get_image_size_and_brightness(img_path: Path) -> tuple[int, int, float] | None:
    try:
        with Image.open(img_path) as im:
            w, h = im.size
    except Exception:
        return None

    gray = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None:
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    brightness = float(gray.mean())
    return w, h, brightness


def load_yolo_labels(
    lbl_path: Path,
) -> tuple[list[tuple[int, float, float, float, float]], dict[str, int]]:
    issues = {"invalid_cid": 0, "out_of_bounds": 0, "non_positive": 0}
    boxes: list[tuple[int, float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        if not (0 <= cid < len(CANONICAL_NAMES)):
            issues["invalid_cid"] += 1
            continue
        if bw <= 0.0 or bh <= 0.0:
            issues["non_positive"] += 1
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and bw <= 1.0 and bh <= 1.0):
            issues["out_of_bounds"] += 1
        boxes.append((cid, xc, yc, bw, bh))
    return boxes, issues


def analyze_dataset(key: str, cfg: dict) -> dict:
    dataset_dir: Path = cfg["dir"]
    title: str = cfg["title"]
    is_video: bool = cfg["is_video"]
    out_dir = EDA_ROOT / key
    out_dir.mkdir(parents=True, exist_ok=True)

    train_imgs = read_split_list(dataset_dir / "train.txt", dataset_dir)
    val_imgs = read_split_list(dataset_dir / "val.txt", dataset_dir)
    test_txt = dataset_dir / "test.txt"
    test_imgs = read_split_list(test_txt, dataset_dir) if test_txt.exists() else []

    splits = [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]
    cls_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    boxes_per_img: list[int] = []
    res_counter: Counter[tuple[int, int]] = Counter()
    heights_pct: dict[int, list[float]] = defaultdict(list)
    coco_scales: dict[int, Counter[str]] = defaultdict(Counter)
    centers_xy: dict[int, list[tuple[float, float]]] = defaultdict(list)
    brightness_vals: list[float] = []
    cooc = np.zeros((len(CANONICAL_NAMES), len(CANONICAL_NAMES)), dtype=np.int64)
    vid_split_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    integrity = {
        "missing_img": 0,
        "corrupt_img": 0,
        "missing_lbl": 0,
        "empty_lbl": 0,
        "invalid_cid": 0,
        "out_of_bounds": 0,
        "non_positive": 0,
    }

    split_img_counts = {"train": 0, "val": 0, "test": 0}
    lbl_dir = dataset_dir / "labels"

    sp_index_map = {"train": 0, "val": 1, "test": 2}
    for sp_name, img_list in splits:
        sp_idx = sp_index_map[sp_name]
        for img_path in img_list:
            if not img_path.exists():
                integrity["missing_img"] += 1
                continue
            info = get_image_size_and_brightness(img_path)
            if info is None:
                integrity["corrupt_img"] += 1
                continue
            w, h, bright = info

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                integrity["missing_lbl"] += 1
                continue
            boxes, issues = load_yolo_labels(lbl_path)
            for k_iss, v_iss in issues.items():
                integrity[k_iss] += v_iss
            if not boxes:
                integrity["empty_lbl"] += 1

            split_img_counts[sp_name] += 1
            res_counter[(w, h)] += 1
            brightness_vals.append(bright)
            boxes_per_img.append(len(boxes))
            if is_video:
                vid_split_stats[parse_vid_id(img_path.name)][sp_idx] += 1

            present_cids: set[int] = set()
            for cid, xc, yc, bw, bh in boxes:
                cls_counts[sp_name][cid] += 1
                heights_pct[cid].append(bh * 100.0)
                centers_xy[cid].append((xc, yc))
                present_cids.add(cid)
                area_px = (bw * w) * (bh * h)
                if area_px < 32.0 ** 2:
                    coco_scales[cid]["small"] += 1
                elif area_px < 96.0 ** 2:
                    coco_scales[cid]["medium"] += 1
                else:
                    coco_scales[cid]["large"] += 1

            for ci in present_cids:
                for cj in present_cids:
                    cooc[ci, cj] += 1

    plt.rcParams.update({"font.size": 10})
    x = np.arange(len(CANONICAL_NAMES))

    # 01. Class distribution (Train vs Val vs Test)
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
    ax.set_title(f"Phân bố 7 Class — {title}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 02. BBox height % & COCO scale distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    bp_data = [heights_pct[i] if heights_pct[i] else [0.0] for i in range(len(CANONICAL_NAMES))]
    ax1.boxplot(bp_data, tick_labels=CANONICAL_NAMES, showfliers=False)
    ax1.set_xticklabels(CANONICAL_NAMES, rotation=20)
    ax1.set_ylabel("Chiều cao Box (% chiều cao ảnh)")
    ax1.set_title(f"Kích thước tương đối theo Class — {title}")
    ax1.grid(axis="y", alpha=0.3)

    small_pct, med_pct, large_pct = [], [], []
    for i in range(len(CANONICAL_NAMES)):
        tot = sum(coco_scales[i].values()) or 1
        small_pct.append(coco_scales[i]["small"] * 100.0 / tot)
        med_pct.append(coco_scales[i]["medium"] * 100.0 / tot)
        large_pct.append(coco_scales[i]["large"] * 100.0 / tot)
    ax2.bar(x, small_pct, label="Small (<32² px)", color="#e74c3c")
    ax2.bar(x, med_pct, bottom=small_pct, label="Medium (32²–96² px)", color="#f1c40f")
    ax2.bar(
        x,
        large_pct,
        bottom=np.array(small_pct) + np.array(med_pct),
        label="Large (>96² px)",
        color="#2ecc71",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(CANONICAL_NAMES, rotation=20)
    ax2.set_ylabel("Tỉ lệ (%)")
    ax2.set_title(f"Tỉ lệ Small / Medium / Large (COCO) — {title}")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "02_bbox_size_distribution.png", dpi=150)
    plt.close(fig)

    # 03. Boxes per image histogram
    fig, ax = plt.subplots(figsize=(9, 4.5))
    max_b = max(boxes_per_img) if boxes_per_img else 1
    cap_b = min(max_b, 40)
    clipped = [min(b, cap_b) for b in boxes_per_img]
    ax.hist(clipped, bins=range(0, cap_b + 2), color="#8e44ad", edgecolor="white", alpha=0.85)
    mean_b = float(np.mean(boxes_per_img)) if boxes_per_img else 0.0
    med_b = float(np.median(boxes_per_img)) if boxes_per_img else 0.0
    ax.axvline(mean_b, color="#e74c3c", linestyle="--", linewidth=1.8, label=f"Trung bình = {mean_b:.2f}")
    ax.axvline(med_b, color="#2ecc71", linestyle="-.", linewidth=1.8, label=f"Trung vị = {med_b:.1f}")
    ax.set_xlabel("Số Box trên mỗi ảnh")
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title(f"Mật độ Bounding Box trên mỗi ảnh — {title}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "03_boxes_per_image.png", dpi=150)
    plt.close(fig)

    # 04. Brightness distribution
    b_arr = np.array(brightness_vals, dtype=np.float32)
    low_cnt = int((b_arr < 90.0).sum())
    high_cnt = int((b_arr > 195.0).sum())
    tot_img = len(b_arr) or 1
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.hist(b_arr, bins=32, range=(0, 255), color="#34495e", edgecolor="white", alpha=0.85)
    ax.axvspan(0, 90, color="#2c3e50", alpha=0.18, label=f"Thiếu sáng (<90): {low_cnt} ({low_cnt*100/tot_img:.1f}%)")
    ax.axvspan(195, 255, color="#f39c12", alpha=0.18, label=f"Dư sáng (>195): {high_cnt} ({high_cnt*100/tot_img:.1f}%)")
    ax.axvline(float(b_arr.mean()), color="#e74c3c", linestyle="--", linewidth=1.6, label=f"Mean = {b_arr.mean():.1f}")
    ax.set_xlabel("Độ sáng trung bình ảnh (0–255)")
    ax.set_ylabel("Số lượng ảnh")
    ax.set_title(f"Phân bố độ sáng ảnh — {title}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "04_brightness_distribution.png", dpi=150)
    plt.close(fig)

    # 05. Spatial heatmap (person & helmet)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, cid, sub_t in zip(axes, (0, 1), ("Vị trí tâm `person`", "Vị trí tâm `helmet`")):
        pts = centers_xy[cid]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        h2d, _, _ = np.histogram2d(xs, ys, bins=32, range=[[0, 1], [0, 1]])
        im_h = ax.imshow(h2d.T, origin="upper", cmap="inferno", extent=[0, 1, 1, 0], aspect="auto")
        fig.colorbar(im_h, ax=ax, fraction=0.046)
        ax.set_title(f"{sub_t} — {title}")
        ax.set_xlabel("X (chuẩn hóa)")
        ax.set_ylabel("Y (chuẩn hóa)")
    plt.tight_layout()
    plt.savefig(out_dir / "05_spatial_heatmap.png", dpi=150)
    plt.close(fig)

    # 06. Co-occurrence matrix
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im_c = ax.imshow(cooc, cmap="Blues")
    fig.colorbar(im_c, ax=ax, fraction=0.046)
    ax.set_xticks(x)
    ax.set_yticks(x)
    ax.set_xticklabels(CANONICAL_NAMES, rotation=25, ha="right")
    ax.set_yticklabels(CANONICAL_NAMES)
    thresh = cooc.max() * 0.55 if cooc.size else 0
    for i in range(len(CANONICAL_NAMES)):
        for j in range(len(CANONICAL_NAMES)):
            color = "white" if cooc[i, j] > thresh else "black"
            ax.text(j, i, f"{cooc[i, j]:,}", ha="center", va="center", color=color, fontsize=8)
    ax.set_title(f"Ma trận đồng xuất hiện (số ảnh) — {title}")
    plt.tight_layout()
    plt.savefig(out_dir / "06_cooccurrence_matrix.png", dpi=150)
    plt.close(fig)

    # 07. Video distribution (VN CCTV only)
    if is_video and vid_split_stats:
        vids = sorted(vid_split_stats.keys())
        vx = np.arange(len(vids))
        v_tr = [vid_split_stats[v][0] for v in vids]
        v_va = [vid_split_stats[v][1] for v in vids]
        v_te = [vid_split_stats[v][2] for v in vids]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(vx, v_tr, label="Train (70% đầu)", color="#27ae60")
        ax.bar(vx, v_va, bottom=v_tr, label="Val (15% giữa)", color="#f39c12")
        ax.bar(vx, v_te, bottom=np.array(v_tr) + np.array(v_va), label="Test (15% cuối)", color="#e74c3c")
        for i, (t_v, va_v, te_v) in enumerate(zip(v_tr, v_va, v_te)):
            ax.text(i, t_v + va_v + te_v + 2, f"{t_v + va_v + te_v}", ha="center", fontsize=8)
        ax.set_xticks(vx)
        ax.set_xticklabels(vids)
        ax.set_ylabel("Số ảnh")
        ax.set_title(f"Phân bố ảnh theo Video (Temporal Split 70/15/15) — {title}")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / "07_video_distribution.png", dpi=150)
        plt.close(fig)

    # Write eda_report.md
    total_tr_b = sum(cls_counts["train"].values())
    total_va_b = sum(cls_counts["val"].values())
    total_te_b = sum(cls_counts["test"].values())
    total_all_b = total_tr_b + total_va_b + total_te_b
    tot_valid_imgs = split_img_counts["train"] + split_img_counts["val"] + split_img_counts["test"]

    md = [
        f"# Báo cáo EDA — {title}",
        "",
        f"- **Thư mục dữ liệu:** `{dataset_dir}`",
        f"- **Tổng số ảnh hợp lệ:** **{tot_valid_imgs:,}** (`Train: {split_img_counts['train']:,}` / `Val: {split_img_counts['val']:,}` / `Test: {split_img_counts['test']:,}`)",
        f"- **Tổng số bounding box:** **{total_all_b:,}** (`Train: {total_tr_b:,}` / `Val: {total_va_b:,}` / `Test: {total_te_b:,}` | trung bình **{mean_b:.2f}** box/ảnh, trung vị **{med_b:.1f}**)",
        f"- **Độ sáng ảnh (0–255):** trung bình **{b_arr.mean():.1f}**, trung vị **{np.median(b_arr):.1f}** | thiếu sáng (`<90`): **{low_cnt:,}** ({low_cnt*100/tot_img:.2f}%) | dư sáng (`>195`): **{high_cnt:,}** ({high_cnt*100/tot_img:.2f}%)",
        "",
        "## 1. Kiểm tra toàn vẹn dữ liệu",
        "",
        "| Hạng mục | Số lượng |",
        "| :--- | ---: |",
        f"| Ảnh thiếu file | {integrity['missing_img']:,} |",
        f"| Ảnh lỗi giải mã | {integrity['corrupt_img']:,} |",
        f"| Thiếu file nhãn | {integrity['missing_lbl']:,} |",
        f"| File nhãn rỗng | {integrity['empty_lbl']:,} |",
        f"| Nhãn ngoài `[0, 6]` | {integrity['invalid_cid']:,} |",
        f"| Box `w, h <= 0` | {integrity['non_positive']:,} |",
        f"| Tọa độ ngoài `[0, 1]` | {integrity['out_of_bounds']:,} |",
        "",
        "## 2. Phân bố 7 Class (Train vs Val vs Test)",
        "",
        "| ID | Class | Train | Val | Test | Tổng | Tỉ lệ (%) | Small (<32²) | Medium | Large | Height Median (%) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    class_pcts = []
    for cid, cname in enumerate(CANONICAL_NAMES):
        tr_c = cls_counts["train"][cid]
        va_c = cls_counts["val"][cid]
        te_c = cls_counts["test"][cid]
        tot_c = tr_c + va_c + te_c
        pct_c = tot_c * 100.0 / max(1, total_all_b)
        class_pcts.append(pct_c)
        s_pct = coco_scales[cid]["small"] * 100.0 / max(1, tot_c)
        m_pct = coco_scales[cid]["medium"] * 100.0 / max(1, tot_c)
        l_pct = coco_scales[cid]["large"] * 100.0 / max(1, tot_c)
        h_med = float(np.median(heights_pct[cid])) if heights_pct[cid] else 0.0
        md.append(
            f"| {cid} | `{cname}` | {tr_c:,} | {va_c:,} | {te_c:,} | {tot_c:,} | {pct_c:.2f}% | {s_pct:.1f}% | {m_pct:.1f}% | {l_pct:.1f}% | {h_med:.2f}% |"
        )

    md.extend([
        "",
        "## 3. Độ phân giải ảnh (Top 10)",
        "",
        "| Kích thước (W×H) | Số ảnh |",
        "| :--- | ---: |",
    ])
    for (w, h), cnt in res_counter.most_common(10):
        md.append(f"| `{w}×{h}` | {cnt:,} |")

    if is_video and vid_split_stats:
        md.extend([
            "",
            "## 4. Phân bố Temporal Split theo từng Video",
            "",
            "| Video | Train (70% đầu) | Val (15% giữa) | Test (15% cuối) | Tổng ảnh |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ])
        for vid in sorted(vid_split_stats.keys()):
            t_v, va_v, te_v = vid_split_stats[vid]
            md.append(f"| `{vid}` | {t_v} | {va_v} | {te_v} | {t_v + va_v + te_v} |")

    (out_dir / "eda_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    return {
        "title": title,
        "tot_imgs": tot_valid_imgs,
        "train_imgs": split_img_counts["train"],
        "val_imgs": split_img_counts["val"],
        "test_imgs": split_img_counts["test"],
        "tot_boxes": total_all_b,
        "mean_boxes": mean_b,
        "med_boxes": med_b,
        "mean_bright": float(b_arr.mean()),
        "low_bright_pct": low_cnt * 100.0 / tot_img,
        "high_bright_pct": high_cnt * 100.0 / tot_img,
        "class_pcts": class_pcts,
        "small_pcts": small_pct,
        "brightness_vals": b_arr,
        "num_resolutions": len(res_counter),
    }


def make_comparison_chart(res_sfchd: dict, res_vn: dict) -> None:
    x = np.arange(len(CANONICAL_NAMES))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1. Class share (%)
    ax = axes[0]
    ax.bar(x - 0.18, res_sfchd["class_pcts"], 0.36, label="SFCHD (12.3k ảnh)", color="#2b7bba")
    ax.bar(x + 0.18, res_vn["class_pcts"], 0.36, label="VN CCTV (1.17k ảnh)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels(CANONICAL_NAMES, rotation=25, ha="right")
    ax.set_ylabel("Tỉ lệ Box (%)")
    ax.set_title("So sánh phân bố 7 Class (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 2. Small object share (%)
    ax = axes[1]
    ax.bar(x - 0.18, res_sfchd["small_pcts"], 0.36, label="SFCHD", color="#2b7bba")
    ax.bar(x + 0.18, res_vn["small_pcts"], 0.36, label="VN CCTV", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels(CANONICAL_NAMES, rotation=25, ha="right")
    ax.set_ylabel("Tỉ lệ Small (<32² px) (%)")
    ax.set_title("So sánh tỉ lệ đối tượng nhỏ")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # 3. Brightness density
    ax = axes[2]
    ax.hist(res_sfchd["brightness_vals"], bins=32, range=(0, 255), density=True, alpha=0.5, label="SFCHD", color="#2b7bba")
    ax.hist(res_vn["brightness_vals"], bins=32, range=(0, 255), density=True, alpha=0.5, label="VN CCTV", color="#e67e22")
    ax.axvline(90, color="#2c3e50", linestyle="--", linewidth=1.2, label="Ngưỡng tối (90)")
    ax.axvline(195, color="#f39c12", linestyle="--", linewidth=1.2, label="Ngưỡng chói (195)")
    ax.set_xlabel("Độ sáng trung bình (0–255)")
    ax.set_ylabel("Mật độ")
    ax.set_title("So sánh phân bố độ sáng")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(EDA_ROOT / "comparison_sfchd_vs_vn_cctv.png", dpi=150)
    plt.close(fig)


def write_root_readme(res_sfchd: dict, res_vn: dict) -> None:
    lines = [
        "# Thư mục EDA — SFCHD & VN CCTV",
        "",
        "## Cấu trúc thư mục",
        "- `sfchd/`: EDA cho tập **SFCHD** (`data/QY_final_dataset`) — 6 biểu đồ + `eda_report.md`.",
        "- `vn_cctv/`: EDA cho tập **VN CCTV** (`data/vn_cctv_qwen3vl_dataset`) — 7 biểu đồ + `eda_report.md`.",
        "- `comparison_sfchd_vs_vn_cctv.png`: Biểu đồ đối chiếu trực tiếp 2 tập dữ liệu.",
        "",
        "## Bảng so sánh nhanh",
        "",
        "| Chỉ tiêu | SFCHD | VN CCTV |",
        "| :--- | ---: | ---: |",
        f"| Tổng ảnh | {res_sfchd['tot_imgs']:,} (`{res_sfchd['train_imgs']:,}` / `{res_sfchd['val_imgs']:,}` / `{res_sfchd['test_imgs']:,}`) | {res_vn['tot_imgs']:,} (`{res_vn['train_imgs']:,}` / `{res_vn['val_imgs']:,}` / `{res_vn['test_imgs']:,}`) |",
        f"| Tổng Bounding Box | {res_sfchd['tot_boxes']:,} | {res_vn['tot_boxes']:,} |",
        f"| Box / ảnh (TB / Median) | {res_sfchd['mean_boxes']:.2f} / {res_sfchd['med_boxes']:.1f} | {res_vn['mean_boxes']:.2f} / {res_vn['med_boxes']:.1f} |",
        f"| Số độ phân giải | {res_sfchd['num_resolutions']} | {res_vn['num_resolutions']} |",
        f"| Độ sáng TB (0–255) | {res_sfchd['mean_bright']:.1f} | {res_vn['mean_bright']:.1f} |",
        f"| Ảnh thiếu sáng (<90) | {res_sfchd['low_bright_pct']:.2f}% | {res_vn['low_bright_pct']:.2f}% |",
        f"| Ảnh dư sáng (>195) | {res_sfchd['high_bright_pct']:.2f}% | {res_vn['high_bright_pct']:.2f}% |",
    ]
    (EDA_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    EDA_ROOT.mkdir(parents=True, exist_ok=True)
    res_sfchd = analyze_dataset("sfchd", DATASETS["sfchd"])
    res_vn = analyze_dataset("vn_cctv", DATASETS["vn_cctv"])
    make_comparison_chart(res_sfchd, res_vn)
    write_root_readme(res_sfchd, res_vn)
    print(
        f"EDA completed! SFCHD: {res_sfchd['tot_imgs']} imgs / {res_sfchd['tot_boxes']} boxes | "
        f"VN CCTV: {res_vn['tot_imgs']} imgs / {res_vn['tot_boxes']} boxes"
    )


if __name__ == "__main__":
    main()
