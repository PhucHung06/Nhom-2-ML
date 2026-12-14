"""Shared utilities for the PPE Detection Streamlit demo (7 YOLO models + SCALE)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ultralytics import YOLO  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
DATASET_DIR = PROJECT_ROOT / "data" / "QY_final_dataset"
VN_SAMPLE_DIR = PROJECT_ROOT / "data" / "vn_cctv" / "auto_labeled_2_clean" / "images"

# Hai bộ trọng số: huấn luyện trên SFCHD (gốc) và trên dữ liệu CCTV Việt Nam.
WEIGHT_GROUPS: dict[str, Path] = {
    "SFCHD (gốc)": PROJECT_ROOT / "runs" / "benchmark_runs",
    "CCTV Việt Nam": PROJECT_ROOT / "runs" / "benchmark_vn_cctv",
}

MODEL_REGISTRY: list[dict[str, Any]] = [
    {"name": "YOLOv5", "folder": "YOLOv5", "has_scale": False, "family": "YOLOv5"},
    {"name": "YOLOv8", "folder": "YOLOv8", "has_scale": False, "family": "YOLOv8"},
    {"name": "YOLOv8 + SCALE", "folder": "YOLOv8_SCALE", "has_scale": True, "family": "YOLOv8"},
    {"name": "YOLOv11n", "folder": "YOLOv11n", "has_scale": False, "family": "YOLOv11n"},
    {"name": "YOLOv11n + SCALE", "folder": "YOLOv11n_SCALE", "has_scale": True, "family": "YOLOv11n"},
    {"name": "YOLOv12n", "folder": "YOLOv12n", "has_scale": False, "family": "YOLOv12n"},
    {"name": "YOLOv12n + SCALE", "folder": "YOLOv12n_SCALE", "has_scale": True, "family": "YOLOv12n"},
]
CLASS_ORDER: list[str] = [
    "person",
    "helmet",
    "safety_clothes",
    "self_clothes",
    "head",
    "blur_clothes",
    "blur_head",
]

CLASS_META: dict[str, dict[str, str]] = {
    "person": {"vi": "Người", "short": "Người", "en": "Person", "role": "info", "role_vi": "Đối tượng"},
    "helmet": {"vi": "Mũ bảo hộ", "short": "Có mũ", "en": "Safety Helmet", "role": "safe", "role_vi": "An toàn"},
    "safety_clothes": {"vi": "Áo bảo hộ", "short": "Áo bảo hộ", "en": "Safety Clothing", "role": "safe", "role_vi": "An toàn"},
    "self_clothes": {"vi": "Quần áo thường (Vi phạm)", "short": "Thiếu áo BH", "en": "Other Clothing", "role": "violation", "role_vi": "Vi phạm"},
    "head": {"vi": "Đầu trần (Thiếu mũ)", "short": "Thiếu mũ", "en": "Head", "role": "violation", "role_vi": "Vi phạm"},
    "blur_clothes": {"vi": "Áo bị mờ", "short": "Áo (mờ)", "en": "Blurred Clothing", "role": "blur", "role_vi": "Mờ / Xa"},
    "blur_head": {"vi": "Đầu bị mờ", "short": "Đầu (mờ)", "en": "Blurred Head", "role": "blur", "role_vi": "Mờ / Xa"},
}

def _model_scores(group: str) -> dict[str, float]:
    """mAP(0.5:0.95) của từng mô hình: SFCHD lấy từ table2_results.csv, nhóm khác lấy epoch tốt nhất trong results.csv."""
    base_dir = WEIGHT_GROUPS[group]
    scores: dict[str, float] = {}
    table2 = base_dir / "table2_results.csv"
    if table2.is_file():
        df = pd.read_csv(table2)
        by_name = dict(zip(df["Method"], df["mAP(0.5:0.95)"]))
        for entry in MODEL_REGISTRY:
            if entry["name"] in by_name:
                scores[entry["folder"]] = float(by_name[entry["name"]])
        return scores
    for entry in MODEL_REGISTRY:
        csv = base_dir / entry["folder"] / "results.csv"
        if csv.is_file():
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            if "metrics/mAP50-95(B)" in df:
                scores[entry["folder"]] = float(df["metrics/mAP50-95(B)"].max())
    return scores


def get_available_models(group: str | None = None) -> list[dict[str, Any]]:
    """Mô hình của một bộ dữ liệu, xếp từ mạnh nhất đến yếu nhất theo mAP(0.5:0.95)."""
    group = group or next(iter(WEIGHT_GROUPS))
    base_dir = WEIGHT_GROUPS[group]
    scores = _model_scores(group)
    models: list[dict[str, Any]] = []
    for entry in MODEL_REGISTRY:
        weight_path = base_dir / entry["folder"] / "weights" / "best.pt"
        exists = weight_path.is_file()
        size_mb = weight_path.stat().st_size / (1024 * 1024) if exists else 0.0
        models.append(
            {
                **entry,
                "weight_path": weight_path,
                "exists": exists,
                "size_mb": size_mb,
                "group": group,
                "score": scores.get(entry["folder"]),
            }
        )
    models.sort(key=lambda m: m["score"] if m["score"] is not None else -1.0, reverse=True)
    for rank, m in enumerate((m for m in models if m["exists"]), start=1):
        m["rank"] = rank
    return models


def load_vn_sample_paths(max_items: int = 300) -> list[Path]:
    """Sample frames from the Vietnamese CCTV dataset."""
    if not VN_SAMPLE_DIR.is_dir():
        return []
    paths = sorted(p for p in VN_SAMPLE_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(paths) > max_items:
        idx = np.linspace(0, len(paths) - 1, num=max_items, dtype=int)
        paths = [paths[i] for i in idx]
    return paths

def load_val_sample_paths(max_items: int | None = None) -> list[Path]:
    """Load sample image paths from data/QY_final_dataset/test.txt (fallback: val.txt)."""
    test_txt = DATASET_DIR / "test.txt"
    val_txt = test_txt if test_txt.is_file() else (DATASET_DIR / "val.txt")
    if not val_txt.is_file():
        return []

    paths: list[Path] = []
    with val_txt.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            rel = line[2:] if line.startswith("./") else line
            img_path = DATASET_DIR / rel
            if img_path.is_file():
                paths.append(img_path)

    if max_items is not None and max_items > 0 and len(paths) > max_items:
        indices = np.linspace(0, len(paths) - 1, num=max_items, dtype=int)
        return [paths[i] for i in indices]
    return paths


def load_yolo_model(weight_path: str | Path) -> tuple[YOLO, bool]:
    """Load a YOLO model and detect whether it contains a SCALE module."""
    model = YOLO(str(weight_path))
    has_scale = any(type(m).__name__ in ("SCALE", "SCALEFull") for m in model.model.modules())
    return model, has_scale


ROLE_COLORS: dict[str, tuple[int, int, int]] = {
    "info": (59, 130, 246),       # xanh dương - người
    "safe": (34, 197, 94),        # xanh lá - đồ bảo hộ
    "violation": (239, 68, 68),   # đỏ - vi phạm
    "blur": (245, 158, 11),       # cam - mờ / xa
}

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_detections(image_rgb: np.ndarray, result: Any, names: dict[int, str]) -> np.ndarray:
    """Vẽ bounding box bo góc, màu theo nhóm (an toàn/vi phạm/mờ) và nhãn tiếng Việt có dấu."""
    img = Image.fromarray(image_rgb).convert("RGB")
    w, h = img.size
    scale = min(max(min(w, h) / 640.0, 0.8), 1.3)
    thick = max(2, int(round(2.5 * scale)))
    font = _load_font(max(12, int(round(13 * scale))))

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    boxes = result.boxes
    items = []
    if boxes is not None and len(boxes) > 0:
        for xyxy, cls, cf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            items.append((xyxy, str(names.get(int(cls), int(cls))), float(cf)))
    # Vẽ "person" trước để không che các nhãn khác
    items.sort(key=lambda it: it[1] != "person")

    for xyxy, cls_name, cf in items:
        role = CLASS_META.get(cls_name, {}).get("role", "info")
        r, g, b = ROLE_COLORS.get(role, ROLE_COLORS["info"])
        x1, y1, x2, y2 = xyxy
        if cls_name != "person":
            odraw.rectangle([x1, y1, x2, y2], fill=(r, g, b, 45))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    placed: list[tuple[float, float, float, float]] = []

    def _overlap(a, b) -> bool:
        return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])

    for xyxy, cls_name, cf in items:
        meta = CLASS_META.get(cls_name, {})
        color = ROLE_COLORS.get(meta.get("role", "info"), ROLE_COLORS["info"])
        x1, y1, x2, y2 = xyxy
        draw.rounded_rectangle([x1, y1, x2, y2], radius=max(2, thick), outline=color, width=thick)

        text = f"{cls_name} {cf:.2f}"
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(3, int(3 * scale))
        bw, bh = tw + 2 * pad, th + 2 * pad
        lx = max(0, min(x1, w - bw))
        # Ưu tiên phía trên box; nếu trùng nhãn khác thì thử các vị trí khác để không chồng lên nhau
        candidates = [y1 - bh, y1] + [y1 + bh * k for k in range(1, 6)] + [y1 - bh * k for k in range(2, 6)]
        ly = candidates[0]
        for cy in candidates:
            cy = max(0, min(cy, h - bh))
            if not any(_overlap((lx, cy, lx + bw, cy + bh), pr) for pr in placed):
                ly = cy
                break
        else:
            ly = max(0, min(candidates[0], h - bh))
        placed.append((lx, ly, lx + bw, ly + bh))
        draw.rounded_rectangle([lx, ly, lx + bw, ly + bh], radius=pad, fill=color)
        draw.text((lx + pad - tb[0], ly + pad - tb[1]), text, font=font, fill=(255, 255, 255))
    return np.array(img)

def evaluate_ppe_status(counts: dict[str, int]) -> dict[str, Any]:
    """Đánh giá nhanh tuân thủ PPE từ số lượng từng class."""
    no_helmet = int(counts.get("head", 0))
    no_vest = int(counts.get("self_clothes", 0))
    total = sum(int(v) for v in counts.values())

    if no_helmet or no_vest:
        parts = []
        if no_helmet:
            parts.append(f"{no_helmet} thiếu mũ")
        if no_vest:
            parts.append(f"{no_vest} thiếu áo bảo hộ")
        return {"level": "violation", "title": "Vi phạm", "message": ", ".join(parts),
                "no_helmet": no_helmet, "no_vest": no_vest}
    if total:
        return {"level": "safe", "title": "Đạt", "message": "Không phát hiện vi phạm",
                "no_helmet": 0, "no_vest": 0}
    return {"level": "empty", "title": "Không có đối tượng", "message": "", "no_helmet": 0, "no_vest": 0}


def run_inference(
    model: YOLO,
    image_input: Image.Image | np.ndarray,
    imgsz: int = 512,
    conf: float = 0.35,
    iou: float = 0.45,
    use_tta: bool = False,
) -> dict[str, Any]:
    """Run YOLO prediction on an image and return RGB plot, counts, latency, and PPE status."""
    source = image_input.convert("RGB") if isinstance(image_input, Image.Image) else image_input

    t0 = time.perf_counter()
    results = model.predict(
        source=source,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        augment=use_tta,
        verbose=False,
    )
    elapsed_s = max(time.perf_counter() - t0, 1e-6)

    result = results[0]

    names = result.names if hasattr(result, "names") else model.names
    rgb_src = result.orig_img[..., ::-1]
    annotated_rgb = draw_detections(np.ascontiguousarray(rgb_src), result, names)
    counts: dict[str, int] = {cls_name: 0 for cls_name in CLASS_ORDER}
    if result.boxes is not None and result.boxes.cls is not None:
        for cls_idx in result.boxes.cls.tolist():
            cls_name = str(names.get(int(cls_idx), int(cls_idx)))
            counts[cls_name] = counts.get(cls_name, 0) + 1

    total_boxes = sum(counts.values())
    latency_ms = elapsed_s * 1000.0
    fps = 1.0 / elapsed_s

    return {
        "annotated_rgb": annotated_rgb,
        "counts": counts,
        "total_boxes": total_boxes,
        "latency_ms": latency_ms,
        "fps": fps,
        "ppe_status": evaluate_ppe_status(counts),
    }


def counts_to_dataframe(counts: dict[str, int]) -> pd.DataFrame:
    """Convert per-class detection counts into a display DataFrame."""
    rows = []
    for cls_name in CLASS_ORDER:
        meta = CLASS_META[cls_name]
        rows.append(
            {
                "Class": cls_name,
                "Nhãn tiếng Việt": meta["vi"],
                "Nhóm": meta["role_vi"],
                "Số lượng": int(counts.get(cls_name, 0)),
            }
        )
    return pd.DataFrame(rows)


