import argparse
import contextlib
import csv
import inspect
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image

CLASS_NAMES = [
    "person",
    "helmet",
    "self_clothes",
    "safety_clothes",
    "head",
    "blur_head",
    "blur_clothes",
]

HEAD_GROUP = {1, 4, 5}
CLOTHES_GROUP = {2, 3, 6}

PERSON_PROMPT = "person. construction worker."
PPE_PROMPT = (
    "safety helmet. hard hat. "
    "human head. bare head. face. "
    "safety vest. reflective vest. high visibility vest. work uniform. "
    "shirt. jacket. casual clothes."
)

CLASS_COLORS_HEX = [
    "#2ecc71",
    "#f1c40f",
    "#e74c3c",
    "#3498db",
    "#9b59b6",
    "#1abc9c",
    "#e67e22",
]

CLASS_COLORS_RGB = [
    (46, 204, 113),
    (241, 196, 15),
    (231, 76, 60),
    (52, 152, 219),
    (155, 89, 182),
    (26, 188, 156),
    (230, 126, 34),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_unicode(img_path: Path):
    """Read an image from a path that may contain Unicode characters."""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def compute_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1, y1, x2, y2] box and an array of boxes."""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_a + area_b - inter
    return np.where(union > 1e-9, inter / union, 0.0)


def compute_tile_regions(w: int, h: int, grid: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Compute overlapping pixel crop boxes (x0, y0, x1, y1) for a grid x grid tiling."""
    if grid <= 1:
        return []
    tile_w = int(np.ceil(w / (grid - overlap * (grid - 1))))
    tile_h = int(np.ceil(h / (grid - overlap * (grid - 1))))
    step_x = max(1, int((w - tile_w) / (grid - 1)))
    step_y = max(1, int((h - tile_h) / (grid - 1)))

    regions = []
    for r in range(grid):
        y0 = min(r * step_y, max(0, h - tile_h))
        y1 = min(h, y0 + tile_h)
        for c in range(grid):
            x0 = min(c * step_x, max(0, w - tile_w))
            x1 = min(w, x0 + tile_w)
            regions.append((x0, y0, x1, y1))
    return regions


def map_prompt_to_class(label_text: str) -> int | None:
    """Map Grounding DINO output text label to project class ID (0..4)."""
    txt = str(label_text).strip().lower()
    if not txt:
        return None
    if any(k in txt for k in ("helmet", "hard hat", "hardhat")):
        return 1
    if any(k in txt for k in ("safety vest", "reflective", "high visibility", "work uniform", "uniform")):
        return 3
    if any(k in txt for k in ("bare head", "human head", "head", "face")):
        return 4
    if any(k in txt for k in ("shirt", "jacket", "casual clothes", "clothes")):
        return 2
    if any(k in txt for k in ("person", "worker")):
        return 0
    return None


def post_process_gdino(processor, outputs, input_ids, box_thresh: float, text_thresh: float, target_sizes):
    """Version-safe wrapper around processor.post_process_grounded_object_detection."""
    fn = processor.post_process_grounded_object_detection
    params = inspect.signature(fn).parameters
    kwargs = {"text_threshold": text_thresh, "target_sizes": target_sizes}
    if "threshold" in params:
        kwargs["threshold"] = box_thresh
    else:
        kwargs["box_threshold"] = box_thresh
    return fn(outputs, input_ids, **kwargs)


def nms_and_containment(
    boxes: list[dict],
    iou_thresh: float = 0.55,
    contain_thresh: float = 0.85,
) -> list[dict]:
    """Apply NMS and same-class containment cleanup on normalized xyxy boxes."""
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda d: d["score"], reverse=True)
    kept = []
    for det in sorted_boxes:
        bx = np.array(det["xyxy"], dtype=np.float64)
        bw = bx[2] - bx[0]
        bh = bx[3] - bx[1]
        if bw < 0.004 or bh < 0.004 or max(bw / bh, bh / bw) > 12.0:
            continue
        area_det = max(1e-9, bw * bh)
        drop = False
        if kept:
            kept_arr = np.array([k["xyxy"] for k in kept], dtype=np.float64)
            ious = compute_iou_xyxy(bx, kept_arr)
            if np.max(ious) >= iou_thresh:
                drop = True
            else:
                for k in kept:
                    px = k["xyxy"]
                    area_prev = max(1e-9, (px[2] - px[0]) * (px[3] - px[1]))
                    inter = max(0.0, min(bx[2], px[2]) - max(bx[0], px[0])) * max(
                        0.0, min(bx[3], px[3]) - max(bx[1], px[1])
                    )
                    if area_det <= area_prev and (inter / area_det) >= contain_thresh:
                        drop = True
                        break
        if not drop:
            kept.append(det)
    return kept


def classify_blur_override(
    cid: int,
    img_bgr: np.ndarray,
    norm_xyxy: list[float],
    min_px_head: int = 8,
    min_px_clothes: int = 10,
    lap_var_thresh: float = 12.0,
) -> int:
    """Convert tiny or severely blurry head/clothes boxes into blur_head (5) / blur_clothes (6)."""
    if cid not in (2, 3, 4):
        return cid

    h, w = img_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(norm_xyxy[0] * w))))
    y1 = max(0, min(h - 1, int(round(norm_xyxy[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(norm_xyxy[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(norm_xyxy[3] * h))))
    pw = x2 - x1
    ph = y2 - y1

    is_tiny = (min(pw, ph) < min_px_head) if cid == 4 else (min(pw, ph) < min_px_clothes)
    is_blurry = False
    if not is_tiny:
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size > 0:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            is_blurry = lap_var < lap_var_thresh

    if is_tiny or is_blurry:
        return 5 if cid == 4 else 6
    return cid


def resolve_person_ppe(
    ppe_dets: list[dict],
    person_xyxy: list[float],
    img_bgr: np.ndarray,
    use_auto_blur: bool = False,
) -> list[dict]:
    """Filter PPE detections by anatomy inside a person box and pick at most 1 head + 1 clothes box."""
    px1, py1, px2, py2 = person_xyxy
    pw = max(1e-6, px2 - px1)
    ph = max(1e-6, py2 - py1)

    head_candidates = []
    clothes_candidates = []

    for det in ppe_dets:
        bx1, by1, bx2, by2 = det["xyxy"]
        bw = bx2 - bx1
        bh = by2 - by1
        if bw < 0.004 or bh < 0.004:
            continue

        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        if not (px1 - 0.05 * pw <= cx <= px2 + 0.05 * pw and py1 - 0.05 * ph <= cy <= py2 + 0.05 * ph):
            continue

        rel_yc = (cy - py1) / ph
        cid = det["cid"]

        if cid in HEAD_GROUP:
            if rel_yc <= 0.55:
                final_cid = classify_blur_override(cid, img_bgr, det["xyxy"]) if use_auto_blur else cid
                head_candidates.append({**det, "cid": final_cid})
        elif cid in CLOTHES_GROUP:
            if 0.15 <= rel_yc <= 0.90:
                final_cid = classify_blur_override(cid, img_bgr, det["xyxy"]) if use_auto_blur else cid
                clothes_candidates.append({**det, "cid": final_cid})

    selected = []
    if head_candidates:
        head_candidates.sort(key=lambda d: d["score"], reverse=True)
        selected.append(head_candidates[0])
    if clothes_candidates:
        clothes_candidates.sort(key=lambda d: d["score"], reverse=True)
        selected.append(clothes_candidates[0])
    return selected


def run_gdino_batch(
    processor,
    model,
    pil_images: list[Image.Image],
    prompt: str,
    box_thresh: float,
    text_thresh: float,
    device: str,
    max_batch: int = 2,
) -> list[dict]:
    """Run batched Grounding DINO inference on PIL images with FP16 autocast on CUDA."""
    if not pil_images:
        return []
    all_results = []
    step = max(1, max_batch)
    use_cuda = device.startswith("cuda")
    for start in range(0, len(pil_images), step):
        sub_imgs = pil_images[start : start + step]
        prompts = [prompt] * len(sub_imgs)
        inputs = processor(images=sub_imgs, text=prompts, return_tensors="pt", padding=True).to(device)
        target_sizes = [(im.height, im.width) for im in sub_imgs]
        amp_ctx = torch.autocast("cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
        with torch.inference_mode(), amp_ctx:
            outputs = model(**inputs)
        all_results.extend(
            post_process_gdino(processor, outputs, inputs["input_ids"], box_thresh, text_thresh, target_sizes)
        )
        del inputs, outputs
    return all_results


def detect_persons_stage1(
    img_bgr: np.ndarray,
    person_model,
    yolo_dev: str,
    use_half: bool,
    person_thresh: float,
    tile_grid: int,
    tile_overlap: float,
) -> list[dict]:
    """Stage 1: Detect all persons fast via YOLO11x on full frame (1280px) + 2x2 overlapping tiles (640px)."""
    h, w = img_bgr.shape[:2]
    raw_persons = []

    full_preds = person_model.predict(
        source=img_bgr,
        imgsz=1280,
        conf=person_thresh,
        iou=0.55,
        classes=[0],
        device=yolo_dev,
        half=use_half,
        verbose=False,
    )
    if full_preds and full_preds[0].boxes is not None and len(full_preds[0].boxes) > 0:
        for xyxy, cf in zip(full_preds[0].boxes.xyxyn.tolist(), full_preds[0].boxes.conf.tolist()):
            raw_persons.append({"cid": 0, "xyxy": [float(v) for v in xyxy], "score": float(cf)})

    if tile_grid > 1 and max(h, w) >= 640:
        tile_imgs = []
        tile_regions = []
        for x0, y0, x1, y1 in compute_tile_regions(w, h, tile_grid, tile_overlap):
            tile_imgs.append(img_bgr[y0:y1, x0:x1])
            tile_regions.append((x0 / w, y0 / h, x1 / w, y1 / h))

        tile_preds = person_model.predict(
            source=tile_imgs,
            imgsz=640,
            conf=person_thresh,
            iou=0.55,
            classes=[0],
            device=yolo_dev,
            half=use_half,
            batch=len(tile_imgs),
            verbose=False,
        )
        for (rx0, ry0, rx1, ry1), res in zip(tile_regions, tile_preds):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            rw = rx1 - rx0
            rh = ry1 - ry0
            for (bx1, by1, bx2, by2), cf in zip(res.boxes.xyxyn.tolist(), res.boxes.conf.tolist()):
                gx1 = float(np.clip(rx0 + bx1 * rw, 0.0, 1.0))
                gy1 = float(np.clip(ry0 + by1 * rh, 0.0, 1.0))
                gx2 = float(np.clip(rx0 + bx2 * rw, 0.0, 1.0))
                gy2 = float(np.clip(ry0 + by2 * rh, 0.0, 1.0))
                raw_persons.append({"cid": 0, "xyxy": [gx1, gy1, gx2, gy2], "score": float(cf)})

    return nms_and_containment(raw_persons, iou_thresh=0.70, contain_thresh=0.95)


def detect_ppe_stage2(
    img_bgr: np.ndarray,
    persons: list[dict],
    processor,
    model,
    device: str,
    ppe_thresh: float,
    crop_batch: int,
    use_auto_blur: bool = False,
) -> list[dict]:
    """Stage 2: Zoom into each person crop and detect PPE classes."""
    if not persons:
        return []

    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    crop_meta = []

    for p in persons:
        px1, py1, px2, py2 = p["xyxy"]
        pw = px2 - px1
        ph = py2 - py1
        pad_x = 0.12 * pw
        pad_y = 0.12 * ph

        cx1 = max(0, int(np.floor((px1 - pad_x) * w)))
        cy1 = max(0, int(np.floor((py1 - pad_y) * h)))
        cx2 = min(w, int(np.ceil((px2 + pad_x) * w)))
        cy2 = min(h, int(np.ceil((py2 + pad_y) * h)))
        if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
            continue

        crop_rgb = img_rgb[cy1:cy2, cx1:cx2]
        ch, cw = crop_rgb.shape[:2]
        min_side = min(cw, ch)
        if min_side < 256:
            scale = 256.0 / max(1, min_side)
            new_w = max(1, int(round(cw * scale)))
            new_h = max(1, int(round(ch * scale)))
            crop_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            new_w, new_h = cw, ch

        crop_meta.append({
            "pil": Image.fromarray(crop_rgb),
            "person_xyxy": p["xyxy"],
            "region": (cx1 / w, cy1 / h, cx2 / w, cy2 / h),
            "size": (new_w, new_h),
        })

    all_ppe = []
    for start in range(0, len(crop_meta), max(1, crop_batch)):
        chunk = crop_meta[start : start + max(1, crop_batch)]
        results = run_gdino_batch(
            processor, model, [c["pil"] for c in chunk], PPE_PROMPT, ppe_thresh, ppe_thresh, device, max_batch=crop_batch
        )
        for meta, res in zip(chunk, results):
            rx0, ry0, rx1, ry1 = meta["region"]
            rw = rx1 - rx0
            rh = ry1 - ry0
            cw, ch = meta["size"]
            labels = res["text_labels"] if "text_labels" in res else res.get("labels", [])
            per_person_raw = []
            for box_t, score_t, lbl in zip(res["boxes"], res["scores"], labels):
                cid = map_prompt_to_class(lbl)
                if cid is None or cid == 0:
                    continue
                bx1, by1, bx2, by2 = box_t.tolist()
                gx1 = float(np.clip(rx0 + (bx1 / cw) * rw, 0.0, 1.0))
                gy1 = float(np.clip(ry0 + (by1 / ch) * rh, 0.0, 1.0))
                gx2 = float(np.clip(rx0 + (bx2 / cw) * rw, 0.0, 1.0))
                gy2 = float(np.clip(ry0 + (by2 / ch) * rh, 0.0, 1.0))
                per_person_raw.append({"cid": cid, "xyxy": [gx1, gy1, gx2, gy2], "score": float(score_t)})

            all_ppe.extend(resolve_person_ppe(per_person_raw, meta["person_xyxy"], img_bgr, use_auto_blur=use_auto_blur))

    return all_ppe


def merge_sfchd_blur_boxes(
    sfchd_model,
    img_bgr: np.ndarray,
    persons: list[dict],
    ppe_boxes: list[dict],
    device: str,
    conf_thresh: float = 0.40,
) -> list[dict]:
    """Optionally merge blur_head (5) / blur_clothes (6) detections from YOLOv8_SCALE."""
    if sfchd_model is None or not persons:
        return ppe_boxes

    preds = sfchd_model.predict(source=img_bgr, imgsz=640, conf=conf_thresh, iou=0.55, device=device, verbose=False)
    if not preds or preds[0].boxes is None or len(preds[0].boxes) == 0:
        return ppe_boxes

    out = list(ppe_boxes)
    cls_list = preds[0].boxes.cls.tolist()
    xyxyn_list = preds[0].boxes.xyxyn.tolist()
    conf_list = preds[0].boxes.conf.tolist()

    for cid_f, xyxy, cf in zip(cls_list, xyxyn_list, conf_list):
        cid = int(cid_f)
        if cid not in (5, 6):
            continue
        bx = np.array(xyxy, dtype=np.float64)
        cx = 0.5 * (bx[0] + bx[2])
        cy = 0.5 * (bx[1] + bx[3])
        inside_person = any(
            p["xyxy"][0] <= cx <= p["xyxy"][2] and p["xyxy"][1] <= cy <= p["xyxy"][3] for p in persons
        )
        if not inside_person:
            continue

        group = HEAD_GROUP if cid == 5 else CLOTHES_GROUP
        same_grp = [d for d in out if d["cid"] in group]
        if same_grp:
            grp_arr = np.array([d["xyxy"] for d in same_grp], dtype=np.float64)
            if np.max(compute_iou_xyxy(bx, grp_arr)) >= 0.50:
                continue
        out.append({"cid": cid, "xyxy": list(map(float, xyxy)), "score": float(cf)})

    return out


def clear_output_dirs(out_dir: Path) -> None:
    """Clear previous outputs when --overwrite is set."""
    for sub in ("images", "labels", "empty_frames"):
        p = out_dir / sub
        if p.exists():
            shutil.rmtree(p)
    for fname in ("data.yaml", "triage.csv", "preview_grid.png", "auto_label_report.md", "auto_labeled_roboflow.zip"):
        fp = out_dir / fname
        if fp.exists():
            fp.unlink()


def write_roboflow_zip(zip_path: Path, data_yaml_text: str, pairs: list[tuple[Path, Path]]) -> float:
    """Create a Roboflow-compatible YOLO ZIP and return its size in MB."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.yaml", data_yaml_text)
        for img_p, lbl_p in pairs:
            zf.write(img_p, arcname=f"images/{img_p.name}")
            zf.write(lbl_p, arcname=f"labels/{lbl_p.name}")
    return zip_path.stat().st_size / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Turbo Hybrid 2-Stage Auto-Labeler (YOLO11x + Grounding DINO Base + SFCHD)")
    parser.add_argument("--person-model", default="yolo11x.pt", help="YOLO model for Stage 1 person detection")
    parser.add_argument("--gdino-id", default="IDEA-Research/grounding-dino-base", help="HuggingFace model ID")
    parser.add_argument("--sfchd-model", default=r"d:\MLggcolab\runs\benchmark_runs\YOLOv8_SCALE\weights\best.pt", help="Optional SFCHD best.pt for blur classes")
    parser.add_argument("--source", default=r"d:\MLggcolab\data\vn_cctv\frames\images", help="Folder of raw images")
    parser.add_argument("--out", default=r"d:\MLggcolab\data\vn_cctv\auto_labeled", help="Output folder")
    parser.add_argument("--person-thresh", type=float, default=0.22, help="YOLO person threshold for Stage 1")
    parser.add_argument("--ppe-thresh", type=float, default=0.22, help="Grounding DINO threshold for Stage 2 PPE")
    parser.add_argument("--gdino-crop-size", type=int, default=560, help="Shortest edge size for Grounding DINO person crops")
    parser.add_argument("--tile-grid", type=int, default=2, help="Stage 1 tile grid (2 = 2x2; <=1 disables)")
    parser.add_argument("--tile-overlap", type=float, default=0.20, help="Stage 1 tile overlap ratio")
    parser.add_argument("--crop-batch", type=int, default=8, help="Batch size for Stage 2 person crops")
    parser.add_argument("--auto-blur", action=argparse.BooleanOptionalAction, default=False, help="Auto-convert tiny/blurry head/clothes to blur_*")
    parser.add_argument("--separate-empty", action=argparse.BooleanOptionalAction, default=True, help="Separate 0-person frames")
    parser.add_argument("--overwrite", action="store_true", help="Clear existing output folder before writing")
    parser.add_argument("--device", default="auto", help="Device ('auto', '0', 'cuda', 'cpu')")
    parser.add_argument("--limit", type=int, default=0, help="Process N evenly spaced images (0 = all)")
    parser.add_argument("--zip", action="store_true", help="Create auto_labeled_roboflow.zip")
    parser.add_argument("--preview-count", type=int, default=16, help="Number of images in preview_grid.png")
    args = parser.parse_args()

    source_dir = Path(args.source)
    out_dir = Path(args.out)
    image_files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not image_files:
        raise FileNotFoundError(f"Không tìm thấy ảnh nào trong {source_dir}")

    if args.limit > 0 and args.limit < len(image_files):
        idx_sel = np.linspace(0, len(image_files) - 1, args.limit, dtype=int)
        image_files = [image_files[i] for i in idx_sel]

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif dev == "0":
        dev = "cuda"
    yolo_dev = "0" if dev.startswith("cuda") else "cpu"

    if args.overwrite:
        clear_output_dirs(out_dir)

    images_out = out_dir / "images"
    labels_out = out_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    empty_img_out = out_dir / "empty_frames" / "images"
    empty_lbl_out = out_dir / "empty_frames" / "labels"
    if args.separate_empty:
        empty_img_out.mkdir(parents=True, exist_ok=True)
        empty_lbl_out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    from ultralytics import YOLO

    use_half = dev.startswith("cuda")
    print(f"Loading Stage 1 Person model ({args.person_model}) on device={yolo_dev} (half={use_half})...")
    person_model = YOLO(args.person_model)

    print(f"Loading Stage 2 Grounding DINO Base ({args.gdino_id}) on device={dev} (crop_size={args.gdino_crop_size})...")
    processor = AutoProcessor.from_pretrained(args.gdino_id)
    processor.image_processor.size = {
        "shortest_edge": args.gdino_crop_size,
        "longest_edge": int(args.gdino_crop_size * 1.35),
    }
    gdino_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gdino_id).to(dev)
    gdino_model.eval()

    sfchd_model = None
    sfchd_path = Path(args.sfchd_model)
    if args.sfchd_model and sfchd_path.exists():
        print(f"Loading SFCHD hybrid model from {sfchd_path} on device={yolo_dev}...")
        sfchd_model = YOLO(str(sfchd_path))

    class_counts = Counter()
    class_confs = defaultdict(list)
    all_confs = []
    triage_rows = []
    preview_records = []
    active_pairs = []
    empty_count = 0
    needs_review_count = 0
    high_conf_count = 0

    total_imgs = len(image_files)
    t0 = time.time()
    for idx, img_p in enumerate(image_files, start=1):
        img_bgr = imread_unicode(img_p)
        if img_bgr is None:
            raise RuntimeError(f"Không đọc được ảnh: {img_p}")

        persons = detect_persons_stage1(
            img_bgr, person_model, yolo_dev, use_half, args.person_thresh, args.tile_grid, args.tile_overlap
        )
        ppe_boxes = detect_ppe_stage2(
            img_bgr, persons, processor, gdino_model, dev, args.ppe_thresh, args.crop_batch, use_auto_blur=args.auto_blur
        )
        ppe_boxes = merge_sfchd_blur_boxes(sfchd_model, img_bgr, persons, ppe_boxes, yolo_dev)

        all_dets = persons + ppe_boxes
        person_boxes = len(persons)
        total_boxes = len(all_dets)
        is_empty = (person_boxes == 0)

        if is_empty:
            status = "empty"
            empty_count += 1
            dst_img_dir = empty_img_out if args.separate_empty else images_out
            dst_lbl_dir = empty_lbl_out if args.separate_empty else labels_out
        else:
            scores = [d["score"] for d in all_dets]
            low_cnt = sum(1 for s in scores if s < 0.35)
            if low_cnt > 0:
                status = "needs_review"
                needs_review_count += 1
            else:
                status = "high_conf"
                high_conf_count += 1
            dst_img_dir = images_out
            dst_lbl_dir = labels_out

        dst_img = dst_img_dir / img_p.name
        dst_lbl = dst_lbl_dir / f"{img_p.stem}.txt"
        shutil.copy2(img_p, dst_img)

        lines = []
        boxes_for_preview = []
        for d in all_dets:
            x1, y1, x2, y2 = d["xyxy"]
            xc = 0.5 * (x1 + x2)
            yc = 0.5 * (y1 + y2)
            bw = x2 - x1
            bh = y2 - y1
            cid = d["cid"]
            sc = d["score"]
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if not (is_empty and args.separate_empty):
                class_counts[cid] += 1
                class_confs[cid].append(sc)
                all_confs.append(sc)
                boxes_for_preview.append((cid, xc, yc, bw, bh, sc))

        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if not (is_empty and args.separate_empty):
            active_pairs.append((dst_img, dst_lbl))
            if boxes_for_preview:
                preview_records.append((dst_img, boxes_for_preview))

        scores_all = [d["score"] for d in all_dets]
        triage_rows.append({
            "image_name": img_p.name,
            "status": status,
            "total_boxes": total_boxes,
            "person_boxes": person_boxes,
            "mean_conf": round(float(np.mean(scores_all)), 4) if scores_all else 0.0,
            "min_conf": round(float(np.min(scores_all)), 4) if scores_all else 0.0,
            "low_conf_boxes": sum(1 for s in scores_all if s < 0.35),
        })

        if idx % 25 == 0 or idx == total_imgs:
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            elapsed = time.time() - t0
            sec_per_img = elapsed / idx
            eta_min = (total_imgs - idx) * sec_per_img / 60.0
            print(f"Processed {idx}/{total_imgs} | active={len(active_pairs)}, empty={empty_count} | {sec_per_img:.2f}s/img | ETA {eta_min:.1f}m")

    data_yaml = "\n".join([
        "train: images",
        "val: images",
        "",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  - {name}" for name in CLASS_NAMES]) + "\n"
    (out_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    with (out_dir / "triage.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_name", "status", "total_boxes", "person_boxes", "mean_conf", "min_conf", "low_conf_boxes"],
        )
        writer.writeheader()
        writer.writerows(triage_rows)

    if preview_records:
        n_prev = min(args.preview_count, len(preview_records))
        indices = np.linspace(0, len(preview_records) - 1, n_prev, dtype=int)
        cols = 4
        rows = int(np.ceil(n_prev / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
        axes_flat = np.array(axes).reshape(-1)
        for ax, rec_idx in zip(axes_flat, indices):
            img_p, boxes = preview_records[rec_idx]
            img_rgb = cv2.cvtColor(imread_unicode(img_p), cv2.COLOR_BGR2RGB)
            ih, iw = img_rgb.shape[:2]
            for cid, xc, yc, bw, bh, cf in boxes:
                x1 = int((xc - bw / 2) * iw)
                y1 = int((yc - bh / 2) * ih)
                x2 = int((xc + bw / 2) * iw)
                y2 = int((yc + bh / 2) * ih)
                color = CLASS_COLORS_RGB[cid % len(CLASS_COLORS_RGB)]
                cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 3)
                cv2.putText(img_rgb, f"{CLASS_NAMES[cid]} {cf:.2f}", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            ax.imshow(img_rgb)
            ax.set_title(f"{img_p.name[:24]} ({len(boxes)} boxes)", fontsize=9)
            ax.axis("off")
        for ax in axes_flat[n_prev:]:
            ax.axis("off")
        patches = [mpatches.Patch(color=CLASS_COLORS_HEX[i], label=CLASS_NAMES[i]) for i in range(len(CLASS_NAMES))]
        fig.legend(handles=patches, loc="lower center", ncol=7, fontsize=10, frameon=True)
        plt.suptitle("Auto-Label Grounding DINO Base + SFCHD Hybrid Preview", fontsize=13, fontweight="bold")
        plt.tight_layout(rect=[0, 0.04, 1, 0.96])
        plt.savefig(out_dir / "preview_grid.png", dpi=150)
        plt.close(fig)

    zip_notes = []
    if args.zip and active_pairs:
        zip_path = out_dir / "auto_labeled_roboflow.zip"
        mb = write_roboflow_zip(zip_path, data_yaml, active_pairs)
        zip_notes.append(f"- **File Roboflow ZIP chính:** `{zip_path}` ({len(active_pairs)} ảnh, {mb:.2f} MB)")

    total_boxes_kept = sum(class_counts.values())
    avg_conf = float(np.mean(all_confs)) if all_confs else 0.0
    active_count = len(active_pairs)
    report_lines = [
        "# Báo cáo Auto-Labeling: Turbo Hybrid (YOLO11x + Grounding DINO Base + SFCHD)",
        "",
        f"- **Model:** `{args.person_model}` (Stage 1) + `{args.gdino_id}` (Stage 2, `crop_size={args.gdino_crop_size}`) + `{sfchd_path.name if sfchd_model else 'None'}`",
        f"- **Nguồn ảnh:** `{source_dir}` (**{total_imgs}** ảnh)",
        f"- **Tham số:** `person_thresh={args.person_thresh}`, `ppe_thresh={args.ppe_thresh}`, `tile_grid={args.tile_grid}x{args.tile_grid}`, `crop_batch={args.crop_batch}`, `device={dev}`",
        f"- **Ảnh có người đưa vào bộ chính (`images/`):** **{active_count}** (High-conf: **{high_conf_count}**, Needs-review: **{needs_review_count}**)",
        f"- **Ảnh trống tách riêng (`empty_frames/`):** **{empty_count}**",
        f"- **Tổng số box giữ lại:** **{total_boxes_kept:,}** (trung bình **{total_boxes_kept / max(1, active_count):.2f}** box/ảnh có người)",
        f"- **Độ tin cậy trung bình:** **{avg_conf:.3f}**",
        "",
        "## Thống kê theo từng Class",
        "",
        "| ID | Class | Số box | Tỉ lệ (%) | Confidence TB |",
        "| :---: | :--- | ---: | ---: | ---: |",
    ]
    for cid, cname in enumerate(CLASS_NAMES):
        cnt = class_counts[cid]
        pct = 100.0 * cnt / total_boxes_kept if total_boxes_kept else 0.0
        c_mean = float(np.mean(class_confs[cid])) if class_confs[cid] else 0.0
        report_lines.append(f"| {cid} | `{cname}` | {cnt:,} | {pct:.2f}% | {c_mean:.3f} |")
    report_lines.extend(["", "## Đóng gói Roboflow"] + (zip_notes or ["- Không tạo file ZIP."]))
    (out_dir / "auto_label_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Done! Active={active_count}, Empty={empty_count}, Boxes={total_boxes_kept}, Report={out_dir / 'auto_label_report.md'}")


if __name__ == "__main__":
    main()
