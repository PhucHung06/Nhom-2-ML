import json
import random
from pathlib import Path


def collect_valid_lines(json_file, source_img_dir, source_lbl_dir):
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

        if not src_img.exists():
            missing_imgs += 1
            continue
        if not src_lbl.exists():
            missing_lbls += 1
            continue

        valid_lines.append(f"./images/{file_name}")

    return valid_lines, len(images_list), missing_imgs, missing_lbls


def write_split_txt(lines, output_txt_file):
    """Ghi danh sách đường dẫn ảnh ra file .txt."""
    output_txt_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def generate_split_txt(json_file, source_img_dir, source_lbl_dir, output_txt_file):
    """Đọc file JSON và tạo file .txt chứa danh sách đường dẫn tương đối (./images/...) cho YOLO."""
    print(f"Đang xử lý file: {json_file}...")
    valid_lines, total, missing_imgs, missing_lbls = collect_valid_lines(
        json_file, source_img_dir, source_lbl_dir
    )
    if total == 0 and not valid_lines:
        return
    write_split_txt(valid_lines, output_txt_file)
    print(
        f"Hoàn thành! {len(valid_lines)}/{total} ảnh hợp lệ "
        f"(thiếu ảnh: {missing_imgs}, thiếu nhãn: {missing_lbls}) -> {output_txt_file}\n"
    )


def split_train_val_test(all_lines, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Chia danh sách ảnh thành (train_lines, val_lines, test_lines) theo tỷ lệ 70/15/15."""
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("Tổng val_ratio + test_ratio phải nhỏ hơn 1.0")

    items = list(dict.fromkeys(all_lines))
    rng = random.Random(seed)
    rng.shuffle(items)

    n = len(items)
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    n_test = max(1, int(round(n * test_ratio))) if n >= 3 else 0
    n_train = n - n_val - n_test
    return items[:n_train], items[n_train : n_train + n_val], items[n_train + n_val :]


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
        for json_path in (train_json, val_json):
            if json_path.exists() and json_path.stat().st_size > 0:
                lines, total, missing_imgs, missing_lbls = collect_valid_lines(
                    json_path, SOURCE_IMAGE_FOLDER, SOURCE_LABEL_FOLDER
                )
                print(
                    f"Đọc {json_path.name}: {len(lines)}/{total} ảnh hợp lệ "
                    f"(thiếu ảnh: {missing_imgs}, thiếu nhãn: {missing_lbls})"
                )
                all_lines.extend(lines)

        train_lines, val_lines, test_lines = split_train_val_test(
            all_lines, val_ratio=0.15, test_ratio=0.15, seed=42
        )
        write_split_txt(train_lines, DATASET_DIR / "train.txt")
        write_split_txt(val_lines, DATASET_DIR / "val.txt")
        write_split_txt(test_lines, DATASET_DIR / "test.txt")
        print(
            f"Đã chia 70/15/15 từ {len(all_lines)} ảnh: "
            f"train={len(train_lines)}, val={len(val_lines)}, test={len(test_lines)}"
        )
