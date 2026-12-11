import json
from pathlib import Path


def generate_split_txt(json_file, source_img_dir, source_lbl_dir, output_txt_file):
    """Đọc file JSON và tạo file .txt chứa danh sách đường dẫn tương đối (./images/...) cho YOLO."""
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Lỗi khi đọc file {json_file}: {e}")
        return

    images_list = data.get("images", [])
    valid_lines = []
    missing_imgs = 0
    missing_lbls = 0

    print(f"Đang xử lý file: {json_file}...")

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

    output_txt_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_txt_file, "w", encoding="utf-8") as f:
        f.write("\n".join(valid_lines) + "\n")

    print(
        f"Hoàn thành! {len(valid_lines)}/{len(images_list)} ảnh hợp lệ "
        f"(thiếu ảnh: {missing_imgs}, thiếu nhãn: {missing_lbls}) -> {output_txt_file}\n"
    )


# --- CẤU HÌNH ĐƯỜNG DẪN TRỰC TIẾP TRÊN data/QY_final_dataset ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "data" / "QY_final_dataset"
SOURCE_IMAGE_FOLDER = DATASET_DIR / "images"
SOURCE_LABEL_FOLDER = DATASET_DIR / "labels"
ANNOTATIONS_DIR = DATASET_DIR / "annotations"

if __name__ == "__main__":
    for split_name in ("train", "val", "test"):
        json_path = ANNOTATIONS_DIR / f"{split_name}.json"
        if json_path.exists() and json_path.stat().st_size > 0:
            generate_split_txt(
                json_path,
                SOURCE_IMAGE_FOLDER,
                SOURCE_LABEL_FOLDER,
                DATASET_DIR / f"{split_name}.txt",
            )
