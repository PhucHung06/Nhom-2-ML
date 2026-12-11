"""Shared utilities for the PPE Detection Streamlit demo (7 YOLO models + SCALE)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ultralytics import YOLO  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
BENCHMARK_DIR = PROJECT_ROOT / "runs" / "benchmark_runs"
DATASET_DIR = PROJECT_ROOT / "data" / "QY_final_dataset"
TABLE2_CSV_PATH = BENCHMARK_DIR / "table2_results.csv"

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
    "person": {"vi": "Người", "en": "Person", "role": "info", "role_vi": "Đối tượng"},
    "helmet": {"vi": "Mũ bảo hộ", "en": "Safety Helmet", "role": "safe", "role_vi": "An toàn"},
    "safety_clothes": {"vi": "Áo bảo hộ", "en": "Safety Clothing", "role": "safe", "role_vi": "An toàn"},
    "self_clothes": {"vi": "Quần áo thường (Vi phạm)", "en": "Other Clothing", "role": "violation", "role_vi": "Vi phạm"},
    "head": {"vi": "Đầu trần (Thiếu mũ)", "en": "Head", "role": "violation", "role_vi": "Vi phạm"},
    "blur_clothes": {"vi": "Áo bị mờ", "en": "Blurred Clothing", "role": "blur", "role_vi": "Mờ / Xa"},
    "blur_head": {"vi": "Đầu bị mờ", "en": "Blurred Head", "role": "blur", "role_vi": "Mờ / Xa"},
}

TABLE2_CLASS_COLS: list[str] = [
    "Person",
    "Safety Helmet",
    "Safety Clothing",
    "Other Clothing",
    "Head",
    "Blurred Clothing",
    "Blurred Head",
]


def get_available_models() -> list[dict[str, Any]]:
    """Return metadata and weight file status for all 7 benchmark models."""
    models: list[dict[str, Any]] = []
    for entry in MODEL_REGISTRY:
        weight_path = BENCHMARK_DIR / entry["folder"] / "weights" / "best.pt"
        exists = weight_path.is_file()
        size_mb = weight_path.stat().st_size / (1024 * 1024) if exists else 0.0
        models.append(
            {
                **entry,
                "weight_path": weight_path,
                "exists": exists,
                "size_mb": size_mb,
            }
        )
    return models


def load_val_sample_paths(max_items: int | None = None) -> list[Path]:
    """Load existing validation image paths from data/QY_final_dataset/val.txt."""
    val_txt = DATASET_DIR / "val.txt"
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


def evaluate_ppe_status(counts: dict[str, int]) -> dict[str, Any]:
    """Evaluate workplace PPE compliance status from per-class detection counts."""
    no_helmet = int(counts.get("head", 0))
    no_vest = int(counts.get("self_clothes", 0))
    helmet = int(counts.get("helmet", 0))
    vest = int(counts.get("safety_clothes", 0))
    persons = int(counts.get("person", 0))

    if no_helmet > 0 or no_vest > 0:
        parts = []
        if no_helmet > 0:
            parts.append(f"{no_helmet} trường hợp đầu trần / thiếu mũ (head)")
        if no_vest > 0:
            parts.append(f"{no_vest} trường hợp mặc đồ thường / thiếu áo bảo hộ (self_clothes)")
        return {
            "level": "violation",
            "title": "CẢNH BÁO VI PHẠM BẢO HỘ LAO ĐỘNG (PPE)",
            "message": "Phát hiện " + " và ".join(parts) + ".",
            "no_helmet": no_helmet,
            "no_vest": no_vest,
        }

    if persons > 0 or helmet > 0 or vest > 0:
        return {
            "level": "safe",
            "title": "ĐẠT CHUẨN AN TOÀN PPE",
            "message": (
                f"Không phát hiện vi phạm (Người: {persons}, Mũ bảo hộ: {helmet}, Áo bảo hộ: {vest})."
            ),
            "no_helmet": 0,
            "no_vest": 0,
        }

    return {
        "level": "empty",
        "title": "CHƯA PHÁT HIỆN ĐỐI TƯỢNG",
        "message": "Không phát hiện người hoặc trang bị PPE ở ngưỡng Confidence hiện tại.",
        "no_helmet": 0,
        "no_vest": 0,
    }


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
    plotted_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)

    counts: dict[str, int] = {cls_name: 0 for cls_name in CLASS_ORDER}
    names = result.names if hasattr(result, "names") else model.names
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


def load_benchmark_table() -> pd.DataFrame:
    """Load runs/benchmark_runs/table2_results.csv with numeric metric columns."""
    if not TABLE2_CSV_PATH.is_file():
        return pd.DataFrame()

    df = pd.read_csv(TABLE2_CSV_PATH)
    for col in df.columns:
        if col != "Method":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def enrich_benchmark_for_charts(df: pd.DataFrame) -> pd.DataFrame:
    """Add Architecture (Baseline vs + SCALE) and Family columns for Altair charts."""
    if df.empty:
        return df
    out = df.copy()
    out["Architecture"] = np.where(out["Method"].str.contains("SCALE", na=False), "+ SCALE", "Baseline")
    out["Family"] = out["Method"].str.replace(" + SCALE", "", regex=False)
    return out
