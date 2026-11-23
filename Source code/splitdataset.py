import json
import shutil
from pathlib import Path


def split_dataset_by_json(json_file, source_img_dir, source_lbl_dir, target_img_dir, target_lbl_dir):
    """Đọc file JSON và copy cả ảnh lẫn nhãn (.txt) theo chuẩn thư mục YOLO."""
    target_img_dir.mkdir(parents=True, exist_ok=True)
    target_lbl_dir.mkdir(parents=True, exist_ok=True)

    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Lỗi khi đọc file {json_file}: {e}")
        return

    images_list = data.get("images", [])
    img_count = 0
    lbl_count = 0
    missing_imgs = 0
    missing_lbls = 0

    print(f"Đang xử lý file: {json_file}...")

    for img_info in images_list:
        file_name = img_info.get("file_name")
        if not file_name:
            continue

        src_img = source_img_dir / file_name
        dst_img = target_img_dir / file_name

        if src_img.exists():
            shutil.copy2(src_img, dst_img)
            img_count += 1
        else:
            missing_imgs += 1

        lbl_name = f"{Path(file_name).stem}.txt"
        src_lbl = source_lbl_dir / lbl_name
        dst_lbl = target_lbl_dir / lbl_name

        if src_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
            lbl_count += 1
        else:
            missing_lbls += 1

    print(
        f"Hoàn thành! Ảnh: {img_count}/{len(images_list)} (thiếu {missing_imgs}), "
        f"Nhãn: {lbl_count}/{len(images_list)} (thiếu {missing_lbls}) -> {target_img_dir.parent}\n"
    )


# --- CẤU HÌNH ĐƯỜNG DẪN TƯƠNG ĐỐI THEO THƯ MỤC DỰ ÁN ---
ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_IMAGE_FOLDER = ROOT_DIR / "QY_final_dataset" / "images"
SOURCE_LABEL_FOLDER = ROOT_DIR / "QY_final_dataset" / "labels"
TRAIN_JSON = ROOT_DIR / "QY_final_dataset" / "annotations" / "train.json"
VALID_JSON = ROOT_DIR / "QY_final_dataset" / "annotations" / "val.json"

DATASET_DIR = ROOT_DIR / "Datasets"

if __name__ == "__main__":
    split_dataset_by_json(
        TRAIN_JSON,
        SOURCE_IMAGE_FOLDER,
        SOURCE_LABEL_FOLDER,
        DATASET_DIR / "images" / "train",
        DATASET_DIR / "labels" / "train",
    )
    split_dataset_by_json(
        VALID_JSON,
        SOURCE_IMAGE_FOLDER,
        SOURCE_LABEL_FOLDER,
        DATASET_DIR / "images" / "val",
        DATASET_DIR / "labels" / "val",
    )