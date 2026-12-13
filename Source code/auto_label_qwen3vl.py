import argparse
import json
import math
import re
import shutil
import sys
import time
import zipfile
from argparse import Namespace
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ultralytics import YOLO  # noqa: E402
from auto_label_person_first import (  # noqa: E402
    CANONICAL_NAMES,
    CLOTHES_GROUP,
    HEAD_GROUP,
    IMAGE_EXTS,
    detect_persons_stage1,
    pick_best_group_box,
    render_preview_grid,
)

NAME_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_NAMES)}

PROMPT_TEXT = (
    "You are an expert construction PPE annotator following the SFCHD dataset rules.\n"
    "Focus ONLY on the main worker centered in this cropped image.\n"
    "Detect at most ONE head box and at most ONE torso clothes box:\n"
    "- Head classes (pick ONE if visible):\n"
    "  * 'helmet': wearing a safety hardhat/construction helmet (DO NOT label 'head' if wearing a helmet)\n"
    "  * 'head': bare head, hair, or baseball/fabric cap (not a safety helmet)\n"
    "  * 'blur_head': head/helmet area is too blurry/tiny/occluded to tell\n"
    "- Clothes classes (pick ONE if visible):\n"
    "  * 'safety_clothes': high-visibility reflective vest, neon safety jacket, or safety uniform\n"
    "  * 'self_clothes': normal/casual shirt/jacket without reflective vest\n"
    "  * 'blur_clothes': torso clothes area is too blurry/occluded to tell\n"
    "Return ONLY a JSON array of objects with normalized 0..1000 coordinates [x1, y1, x2, y2], e.g.:\n"
    '[{"bbox_2d": [320, 40, 610, 260], "label": "helmet"}, {"bbox_2d": [210, 250, 790, 680], "label": "safety_clothes"}]\n'
    "If neither head nor torso is visible, return []."
)


def parse_qwen_boxes(raw_text: str) -> list[dict]:
    m = re.search(r"\[.*\]", raw_text, re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def prepare_crop_pil(crop_bgr: np.ndarray, min_side: int, max_side: int) -> Image.Image:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    cw, ch = pil_img.size
    cur_max = max(cw, ch)
    if cur_max < min_side:
        scale = float(min_side) / max(1, cur_max)
        pil_img = pil_img.resize(
            (max(16, int(cw * scale)), max(16, int(ch * scale))),
            Image.BICUBIC,
        )
    elif cur_max > max_side:
        scale = float(max_side) / cur_max
        pil_img = pil_img.resize(
            (max(16, int(cw * scale)), max(16, int(ch * scale))),
            Image.LANCZOS,
        )
    return pil_img


def run_vlm_batch(
    vlm_model: Qwen3VLForConditionalGeneration,
    processor: AutoProcessor,
    pil_images: list[Image.Image],
    max_new_tokens: int,
) -> list[list[dict]]:
    if not pil_images:
        return []
    texts = []
    for img in pil_images:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": PROMPT_TEXT},
                ],
            }
        ]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=texts, images=pil_images, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        gen_ids = vlm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return [parse_qwen_boxes(t) for t in decoded]


def predict_crops_batched(
    vlm_model: Qwen3VLForConditionalGeneration,
    processor: AutoProcessor,
    pil_images: list[Image.Image],
    batch_size: int,
    max_new_tokens: int,
) -> list[list[dict]]:
    results: list[list[dict]] = []
    for start in range(0, len(pil_images), max(1, batch_size)):
        chunk = pil_images[start : start + max(1, batch_size)]
        try:
            results.extend(run_vlm_batch(vlm_model, processor, chunk, max_new_tokens))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for single in chunk:
                try:
                    results.extend(run_vlm_batch(vlm_model, processor, [single], max_new_tokens))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    results.append([])
    return results


def select_test_12(source_dir: Path) -> list[Path]:
    all_imgs = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    assert all_imgs, f"No images found in {source_dir}"
    selected: list[Path] = []
    seen: set[str] = set()
    for name in ("vid03_0283.jpg", "vid04_0088.jpg"):
        p = source_dir / name
        if p.exists():
            selected.append(p)
            seen.add(p.name)
    remaining = [p for p in all_imgs if p.name not in seen]
    need = max(0, 12 - len(selected))
    if need > 0 and remaining:
        idxs = np.linspace(0, len(remaining) - 1, min(need, len(remaining)), dtype=int)
        for i in idxs:
            if remaining[i].name not in seen:
                selected.append(remaining[i])
                seen.add(remaining[i].name)
    return selected


def sync_batch_to_dir(
    out_dir: Path,
    sync_dir: Path,
    synced_stems: set[str],
    done_count: int,
    total_count: int,
) -> None:
    img_dst = sync_dir / "images"
    lbl_dst = sync_dir / "labels"
    emp_dst = sync_dir / "empty_frames"
    img_dst.mkdir(parents=True, exist_ok=True)
    lbl_dst.mkdir(parents=True, exist_ok=True)
    if (out_dir / "empty_frames").exists():
        emp_dst.mkdir(parents=True, exist_ok=True)

    for p in (out_dir / "images").iterdir():
        if p.is_file() and p.stem not in synced_stems:
            shutil.copy2(p, img_dst / p.name)
            lbl_p = out_dir / "labels" / f"{p.stem}.txt"
            if lbl_p.exists():
                shutil.copy2(lbl_p, lbl_dst / lbl_p.name)
            synced_stems.add(p.stem)

    if (out_dir / "empty_frames").exists():
        for p in (out_dir / "empty_frames").iterdir():
            if p.is_file() and p.stem not in synced_stems:
                shutil.copy2(p, emp_dst / p.name)
                synced_stems.add(p.stem)

    (sync_dir / "progress.txt").write_text(f"{done_count}/{total_count}\n", encoding="utf-8")


def run_qwen3vl(args: argparse.Namespace) -> None:
    source_dir = Path(args.source)
    out_dir = Path(args.out)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None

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

    synced_stems: set[str] = set()
    done_stems: set[str] = set()

    if args.resume:
        for base in [sync_dir, out_dir]:
            if base is None or not base.exists():
                continue
            b_img = base / "images"
            b_lbl = base / "labels"
            b_emp = base / "empty_frames"
            if b_lbl.exists():
                for lp in b_lbl.iterdir():
                    if lp.is_file() and lp.suffix == ".txt":
                        done_stems.add(lp.stem)
                        if base == sync_dir:
                            shutil.copy2(lp, lbl_out_dir / lp.name)
                            synced_stems.add(lp.stem)
            if b_img.exists() and base == sync_dir:
                for ip in b_img.iterdir():
                    if ip.is_file() and ip.stem in done_stems:
                        shutil.copy2(ip, img_out_dir / ip.name)
            if b_emp.exists():
                for ep in b_emp.iterdir():
                    if ep.is_file():
                        done_stems.add(ep.stem)
                        if base == sync_dir:
                            if args.separate_empty:
                                shutil.copy2(ep, empty_dir / ep.name)
                            synced_stems.add(ep.stem)

    images = select_test_12(source_dir) if args.test_12 else sorted(
        p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    assert images, f"No images found in {source_dir}"

    pending_images = [p for p in images if p.stem not in done_stems]
    print(f"Total images: {len(images)} | Resumed: {len(done_stems)} | Remaining: {len(pending_images)}")

    if pending_images:
        print(f"Loading Stage-1 person model: {args.person_model}...")
        person_model = YOLO(str(args.person_model))

        print(f"Loading Stage-2 VLM: {args.vlm_model} (dtype={args.dtype}, batch_size={args.batch_size})...")
        if args.dtype == "4bit":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.vlm_model,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                args.vlm_model,
                torch_dtype=torch.float16,
                device_map="auto",
            )
        processor = AutoProcessor.from_pretrained(args.vlm_model)
        processor.tokenizer.padding_side = "left"

        s1_args = Namespace(
            person_imgsz=args.person_imgsz,
            person_conf=args.person_conf,
            iou=args.iou,
            tile_grid=args.tile_grid,
            tile_imgsz=args.tile_imgsz,
            tile_overlap=args.tile_overlap,
            device=args.device,
        )
        use_half = str(args.device).lower() != "cpu"

        t0 = time.time()
        new_persons = 0
        for idx, img_path in enumerate(pending_images, 1):
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            h, w = im.shape[:2]
            persons = detect_persons_stage1(person_model, im, w, h, s1_args, use_half=use_half)
            new_persons += len(persons)

            crop_pils: list[Image.Image] = []
            crop_meta: list[tuple[list[float], int, int, int, int]] = []
            for p in persons:
                px1, py1, px2, py2 = p[:4]
                pw, ph = px2 - px1, py2 - py1
                pad_x, pad_y = 0.15 * pw, 0.15 * ph
                ox1 = max(0, int(math.floor(px1 - pad_x)))
                oy1 = max(0, int(math.floor(py1 - pad_y)))
                ox2 = min(w, int(math.ceil(px2 + pad_x)))
                oy2 = min(h, int(math.ceil(py2 + pad_y)))
                if ox2 - ox1 < 8 or oy2 - oy1 < 8:
                    continue
                crop_pils.append(prepare_crop_pil(im[oy1:oy2, ox1:ox2], args.min_crop_side, args.max_crop_side))
                crop_meta.append((p, ox1, oy1, ox2 - ox1, oy2 - oy1))

            batch_preds = predict_crops_batched(
                vlm_model, processor, crop_pils, args.batch_size, args.max_new_tokens
            )

            final_dets: list[list[float]] = []
            for (p, ox1, oy1, crop_w, crop_h), items in zip(crop_meta, batch_preds):
                final_dets.append(p)
                py1, py2 = p[1], p[3]
                ph = py2 - py1
                head_cands: list[list[float]] = []
                clothes_cands: list[list[float]] = []

                for it in items:
                    if not isinstance(it, dict):
                        continue
                    lbl = str(it.get("label", "")).strip()
                    bbox = it.get("bbox_2d")
                    if lbl not in NAME_TO_ID or not isinstance(bbox, list) or len(bbox) != 4:
                        continue
                    cid = NAME_TO_ID[lbl]
                    if cid == 0:
                        continue
                    try:
                        x1, y1, x2, y2 = [float(v) for v in bbox]
                    except Exception:
                        continue
                    bx1 = max(0.0, min(float(w), ox1 + (min(x1, x2) / 1000.0) * crop_w))
                    by1 = max(0.0, min(float(h), oy1 + (min(y1, y2) / 1000.0) * crop_h))
                    bx2 = max(0.0, min(float(w), ox1 + (max(x1, x2) / 1000.0) * crop_w))
                    by2 = max(0.0, min(float(h), oy1 + (max(y1, y2) / 1000.0) * crop_h))
                    if (bx2 - bx1) < 4.0 or (by2 - by1) < 4.0:
                        continue
                    cy = (by1 + by2) / 2.0
                    box = [bx1, by1, bx2, by2, 0.90, float(cid)]
                    if cid in HEAD_GROUP:
                        if cy > py1 + 0.65 * ph:
                            continue
                        head_cands.append(box)
                    elif cid in CLOTHES_GROUP:
                        clothes_cands.append(box)

                best_head = pick_best_group_box(head_cands, blur_id=5)
                if best_head is not None:
                    final_dets.append(best_head)
                best_clothes = pick_best_group_box(clothes_cands, blur_id=6)
                if best_clothes is not None:
                    final_dets.append(best_clothes)

            if not final_dets and args.separate_empty:
                shutil.copy2(img_path, empty_dir / img_path.name)
            else:
                shutil.copy2(img_path, img_out_dir / img_path.name)
                yolo_lines = []
                for x1, y1, x2, y2, _, cls_v in final_dets:
                    cid = int(cls_v)
                    xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                    yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                    bw = max(0.0, min(1.0, (x2 - x1) / w))
                    bh = max(0.0, min(1.0, (y2 - y1) / h))
                    if bw > 0.0 and bh > 0.0:
                        yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                (lbl_out_dir / f"{img_path.stem}.txt").write_text(
                    "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
                )

            if idx % 10 == 0 or idx == len(pending_images):
                elapsed = time.time() - t0
                rate = elapsed / idx
                eta_m = rate * (len(pending_images) - idx) / 60.0
                print(
                    f"Processed {idx}/{len(pending_images)} (total {len(done_stems) + idx}/{len(images)}) "
                    f"| {rate:.2f}s/img | ETA {eta_m:.1f}m"
                )

            if sync_dir is not None and (idx % args.sync_every == 0 or idx == len(pending_images)):
                sync_batch_to_dir(out_dir, sync_dir, synced_stems, len(done_stems) + idx, len(images))

        run_elapsed = time.time() - t0
        sec_per_img = run_elapsed / len(pending_images)
        sec_per_person = run_elapsed / max(1, new_persons)
    else:
        run_elapsed = 0.0
        sec_per_img = 0.0
        sec_per_person = 0.0
        new_persons = 0

    active_paths = sorted(p for p in img_out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    empty_count = len(list(empty_dir.iterdir())) if empty_dir.exists() else 0

    cls_counts = Counter()
    for p in active_paths:
        lp = lbl_out_dir / f"{p.stem}.txt"
        if not lp.exists():
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                cls_counts[int(ln.split()[0])] += 1

    data_yaml = {"path": ".", "train": "images", "val": "images", "names": CANONICAL_NAMES}
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    render_preview_grid(out_dir, active_paths, lbl_out_dir)

    zip_path = out_dir / "auto_labeled_roboflow.zip"
    if args.zip:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(out_dir / "data.yaml", "data.yaml")
            for p in active_paths:
                zf.write(p, f"images/{p.name}")
                lp = lbl_out_dir / f"{p.stem}.txt"
                if lp.exists():
                    zf.write(lp, f"labels/{p.stem}.txt")

    total_boxes = sum(cls_counts.values())
    est_1260_min = (sec_per_img * 1260.0) / 60.0 if sec_per_img > 0 else 0.0
    lines = [
        f"# Báo cáo Auto-Labeling: `{args.person_model}` + `{args.vlm_model}` (`{args.dtype}`, batch={args.batch_size})",
        "",
        f"- **Tổng ảnh nguồn:** **{len(images):,}** | **Ảnh có nhãn (`images/`):** **{len(active_paths):,}** | **Ảnh trống:** **{empty_count:,}**",
        f"- **Lượt chạy này:** **{len(pending_images):,}** ảnh / **{new_persons:,}** người trong **{run_elapsed:.1f}s** (`{sec_per_img:.2f}s/ảnh`, `{sec_per_person:.2f}s/người`)",
        f"- **Ước lượng cho 1.260 ảnh:** **~{est_1260_min:.1f} phút**",
        f"- **Tổng số box:** **{total_boxes:,}** (trung bình **{total_boxes / max(1, len(active_paths)):.2f}** box/ảnh)",
        "",
        "| ID | Class | Số box | Tỉ lệ (%) |",
        "| :---: | :--- | ---: | ---: |",
    ]
    for cid, cname in enumerate(CANONICAL_NAMES):
        cnt = cls_counts[cid]
        pct = (cnt * 100.0 / total_boxes) if total_boxes else 0.0
        lines.append(f"| {cid} | `{cname}` | {cnt:,} | {pct:.1f}% |")

    if args.zip and zip_path.exists():
        lines.extend([
            "",
            "## Đóng gói Roboflow",
            f"- **File ZIP:** `{zip_path}` ({len(active_paths):,} ảnh, {zip_path.stat().st_size / (1024 * 1024):.2f} MB)",
        ])

    report_path = out_dir / "auto_label_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("data.yaml", "preview_grid.png", "auto_label_report.md"):
            src_f = out_dir / fn
            if src_f.exists():
                shutil.copy2(src_f, sync_dir / fn)
        if args.zip and zip_path.exists():
            shutil.copy2(zip_path, sync_dir / "auto_labeled_roboflow.zip")
        print("Synced final artifacts to:", sync_dir)

    print(f"Done! Active={len(active_paths)}, Empty={empty_count}, Boxes={total_boxes}, Report={report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched & resumable Person-First Qwen3-VL auto-labeler.")
    parser.add_argument("--person-model", default="yolo11x.pt")
    parser.add_argument("--vlm-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--dtype", choices=["fp16", "4bit"], default="fp16")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-crop-side", type=int, default=384)
    parser.add_argument("--min-crop-side", type=int, default=192)
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--person-conf", type=float, default=0.30)
    parser.add_argument("--person-imgsz", type=int, default=960)
    parser.add_argument("--tile-grid", type=int, default=3)
    parser.add_argument("--tile-imgsz", type=int, default=640)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.60)
    parser.add_argument("--device", default="0")
    parser.add_argument("--source", default=r"d:\MLggcolab\data\vn_cctv\frames\images")
    parser.add_argument("--out", default=r"d:\MLggcolab\data\vn_cctv\auto_labeled_qwen3vl")
    parser.add_argument("--sync-dir", default="")
    parser.add_argument("--sync-every", type=int, default=25)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test-12", action="store_true")
    parser.add_argument("--separate-empty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    run_qwen3vl(args)


if __name__ == "__main__":
    main()
