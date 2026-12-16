import json
import random
from pathlib import Path

NUM_CLASSES = 7
EDGE_EPS = 1e-6


def validate_yolo_label(lbl_path, num_classes=NUM_CLASSES):
    """Kiểm tra định dạng nhãn YOLO và phát hiện lỗi cú pháp, class, kích thước hoặc tràn 4 biên."""
    stats = {
        "valid_boxes": 0,
        "empty": False,
        "bad_format": 0,
        "bad_class": 0,
        "bad_box": 0,
        "edge_overflow": 0,
    }
    try:
        lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        stats["bad_format"] += 1
        return stats

    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 5:
            stats["bad_format"] += 1
            continue
        try:
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
        except ValueError:
            stats["bad_format"] += 1
            continue

        if not (0 <= cid < num_classes):
            stats["bad_class"] += 1
            continue
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            stats["bad_box"] += 1
            continue

        if (
            xc - bw / 2.0 < -EDGE_EPS
            or xc + bw / 2.0 > 1.0 + EDGE_EPS
            or yc - bh / 2.0 < -EDGE_EPS
            or yc + bh / 2.0 > 1.0 + EDGE_EPS
        ):
            stats["edge_overflow"] += 1

        stats["valid_boxes"] += 1

    stats["empty"] = (
        stats["valid_boxes"] == 0
        and stats["bad_format"] == 0
        and stats["bad_class"] == 0
        and stats["bad_box"] == 0
    )
    return stats


def collect_valid_lines(json_file, source_img_dir, source_lbl_dir, audit=None):
    """Đọc file JSON và trả về danh sách đường dẫn tương đối (./images/...) hợp lệ cho YOLO."""
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Lỗi khi đọc file {json_file}: {e}")
        return [], 0, 0, 0

    images_list = data.get("images", [])
    valid_lines = []
    missing_imgs = 0
    missing_lbls = 0

    for img_info in images_list:
        file_name = img_info.get("file_name")
        if not file_name:
            continue

        src_img = source_img_dir / file_name
        src_lbl = source_lbl_dir / f"{Path(file_name).stem}.txt"

        if not src_img.exists() or src_img.stat().st_size == 0:
            if audit is not None and src_img.exists() and src_img.stat().st_size == 0:
                audit["empty_imgs"] = audit.get("empty_imgs", 0) + 1
            missing_imgs += 1
            continue
        if not src_lbl.exists():
            missing_lbls += 1
            continue

        stats = validate_yolo_label(src_lbl)
        if audit is not None:
            if stats["empty"]:
                audit["empty_lbls"] = audit.get("empty_lbls", 0) + 1
            for k in ("bad_format", "bad_class", "bad_box", "edge_overflow"):
                if stats[k] > 0:
                    audit[k] = audit.get(k, 0) + stats[k]

        if stats["bad_format"] > 0 or stats["bad_class"] > 0 or stats["bad_box"] > 0:
            missing_lbls += 1
            continue

        valid_lines.append(f"./images/{file_name}")

    return valid_lines, len(images_list), missing_imgs, missing_lbls


def _print_audit_warnings(audit):
    keys = ("empty_imgs", "empty_lbls", "bad_format", "bad_class", "bad_box", "edge_overflow")
    nonzero = [f"{k}={audit[k]}" for k in keys if audit.get(k, 0) > 0]
    if nonzero:
        print("Cảnh báo kiểm tra ảnh/nhãn: " + ", ".join(nonzero))


def write_split_txt(lines, output_txt_file):
    """Ghi danh sách đường dẫn ảnh ra file .txt."""
    output_txt_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def generate_split_txt(json_file, source_img_dir, source_lbl_dir, output_txt_file):
    """Đọc file JSON và tạo file .txt chứa danh sách đường dẫn tương đối (./images/...) cho YOLO."""
    print(f"Đang xử lý file: {json_file}...")
    audit = {}
    valid_lines, total, missing_imgs, missing_lbls = collect_valid_lines(
        json_file, source_img_dir, source_lbl_dir, audit=audit
    )
    if total == 0 and not valid_lines:
        return
    write_split_txt(valid_lines, output_txt_file)
    print(
        f"Hoàn thành! {len(valid_lines)}/{total} ảnh hợp lệ "
        f"(thiếu ảnh: {missing_imgs}, thiếu nhãn: {missing_lbls}) -> {output_txt_file}\n"
    )
    _print_audit_warnings(audit)


def split_train_val_test(all_lines, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Chia danh sách ảnh thành (train_lines, val_lines, test_lines) theo tỷ lệ 70/15/15."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio, test_ratio phải >= 0 và tổng phải nhỏ hơn 1.0")

    items = list(dict.fromkeys(all_lines))
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    n_val = max(1, int(round(n * val_ratio))) if (n >= 3 and val_ratio > 0) else 0
    n_test = max(1, int(round(n * test_ratio))) if (n >= 3 and test_ratio > 0) else 0
    n_train = n - n_val - n_test
    if n >= 1 and n_train < 1:
        n_train = 1
        remain = n - n_train
        if n_val + n_test > 0:
            n_val = min(n_val, remain)
            n_test = remain - n_val

    train_lines = items[:n_train]
    val_lines = items[n_train : n_train + n_val]
    test_lines = items[n_train + n_val :]

    assert not (set(train_lines) & set(val_lines)), "Trùng ảnh giữa train và val"
    assert not (set(train_lines) & set(test_lines)), "Trùng ảnh giữa train và test"
    assert not (set(val_lines) & set(test_lines)), "Trùng ảnh giữa val và test"
    return train_lines, val_lines, test_lines


# --- CẤU HÌNH ĐƯỜNG DẪN TRỰC TIẾP TRÊN data/QY_final_dataset ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "data" / "QY_final_dataset"
SOURCE_IMAGE_FOLDER = DATASET_DIR / "images"
SOURCE_LABEL_FOLDER = DATASET_DIR / "labels"
ANNOTATIONS_DIR = DATASET_DIR / "annotations"

if __name__ == "__main__":
    train_json = ANNOTATIONS_DIR / "train.json"
    val_json = ANNOTATIONS_DIR / "val.json"
    test_json = ANNOTATIONS_DIR / "test.json"

    if test_json.exists() and test_json.stat().st_size > 0:
        for split_name, json_path in (("train", train_json), ("val", val_json), ("test", test_json)):
            if json_path.exists() and json_path.stat().st_size > 0:
                generate_split_txt(
                    json_path, SOURCE_IMAGE_FOLDER, SOURCE_LABEL_FOLDER, DATASET_DIR / f"{split_name}.txt"
                )
    else:
        # Không có test.json -> gộp train.json + val.json và chia lại 70/15/15
        all_lines = []
        audit = {}
        for json_path in (train_json, val_json):
            if json_path.exists() and json_path.stat().st_size > 0:
                lines, total, missing_imgs, missing_lbls = collect_valid_lines(
                    json_path, SOURCE_IMAGE_FOLDER, SOURCE_LABEL_FOLDER, audit=audit
                )
                print(
                    f"Đọc {json_path.name}: {len(lines)}/{total} ảnh hợp lệ "
                    f"(thiếu ảnh: {missing_imgs}, thiếu nhãn: {missing_lbls})"
                )
                all_lines.extend(lines)

        if not all_lines:
            _print_audit_warnings(audit)
            raise SystemExit(
                f"Không tìm thấy dữ liệu ảnh/nhãn hợp lệ trong {ANNOTATIONS_DIR} để tạo train/val/test.txt."
            )

        train_lines, val_lines, test_lines = split_train_val_test(
            all_lines, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        write_split_txt(train_lines, DATASET_DIR / "train.txt")
        write_split_txt(val_lines, DATASET_DIR / "val.txt")
        write_split_txt(test_lines, DATASET_DIR / "test.txt")

        total_unique = len(train_lines) + len(val_lines) + len(test_lines)
        removed_dups = len(all_lines) - total_unique
        dup_note = f" (đã loại {removed_dups} ảnh trùng)" if removed_dups > 0 else ""
        print(
            f"Đã chia 70/15/15 từ {total_unique} ảnh{dup_note}: "
            f"train={len(train_lines)}, val={len(val_lines)}, test={len(test_lines)}"
        )
        _print_audit_warnings(audit)
