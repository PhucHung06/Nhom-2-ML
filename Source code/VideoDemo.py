import cv2
import time
from ultralytics import YOLO
import os

MODEL_PATH = r"runs\detect\yolov12n-scale-fix\weights\best.pt"
VIDEO_PATH = r"case_stude\indianworkers.mp4"

def run_video_file():
    if not os.path.exists(VIDEO_PATH):
        print("Lỗi: Không tìm thấy file video!")
        return

    print(f"Đang tải model {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    print("Đang chạy Video File... Nhấn 'q' để thoát.")
    
    prev_time = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Hết video -> Tự động tua lại...")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Reset về frame 0
            continue

        results = model.predict(frame, conf=0.5, imgsz=640, stream=True, verbose=False)

        # Vẽ kết quả
        for result in results:
            annotated_frame = result.plot()

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        cv2.putText(annotated_frame, f"Inference Speed: {fps:.1f} FPS", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Option 2 - Video Test Loop", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_video_file()