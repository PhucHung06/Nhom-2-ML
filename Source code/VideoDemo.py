import argparse
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
from ultralytics import YOLO


def resolve_path(raw_path: str) -> Path:
    """Resolve a path relative to CWD first, then relative to Source code/."""
    p = Path(raw_path)
    if p.exists():
        return p
    alt = SRC_DIR / raw_path
    return alt if alt.exists() else p


def run_video_file(model_path: str, video_path: str, imgsz: int = 512, conf: float = 0.4) -> None:
    resolved_model = resolve_path(model_path)
    resolved_video = resolve_path(video_path)

    if not resolved_model.is_file():
        print(f"Lỗi: Không tìm thấy file model tại '{resolved_model}'!")
        return
    if not resolved_video.is_file():
        print(f"Lỗi: Không tìm thấy file video tại '{resolved_video}'!")
        return

    print(f"Đang tải model {resolved_model}...")
    model = YOLO(str(resolved_model))

    cap = cv2.VideoCapture(str(resolved_video))
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video '{resolved_video}'!")
        return

    print("Đang chạy Video File... Nhấn 'q' để thoát.")
    prev_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Hết video -> Tự động tua lại...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model.predict(frame, conf=conf, imgsz=imgsz, stream=True, verbose=False)

        annotated_frame = frame
        for result in results:
            annotated_frame = result.plot()

        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time != 0 else 0.0
        prev_time = curr_time

        cv2.putText(
            annotated_frame,
            f"Inference Speed: {fps:.1f} FPS",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )

        cv2.imshow("PPE Detection - Video Demo", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV Video Demo for PPE Detection (YOLO + SCALE)")
    parser.add_argument(
        "--model",
        default="../benchmark_runs/YOLOv12n_SCALE/weights/best.pt",
        help="Đường dẫn file trọng số (.pt)",
    )
    parser.add_argument(
        "--video",
        default="case_study/indianworkers.mp4",
        help="Đường dẫn file video đầu vào",
    )
    parser.add_argument("--imgsz", type=int, default=512, help="Kích thước ảnh suy luận")
    parser.add_argument("--conf", type=float, default=0.4, help="Ngưỡng Confidence")
    args = parser.parse_args()

    run_video_file(args.model, args.video, imgsz=args.imgsz, conf=args.conf)


if __name__ == "__main__":
    main()
