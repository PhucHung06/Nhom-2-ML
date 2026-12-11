import argparse
import csv
from pathlib import Path
import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _clean_output(output_dir: Path) -> None:
    """Remove existing extracted images and manifest.csv in output_dir."""
    images_dir = output_dir / "images"
    if images_dir.exists():
        for p in images_dir.iterdir():
            if p.is_file():
                p.unlink()
    manifest_path = output_dir / "manifest.csv"
    if manifest_path.exists():
        manifest_path.unlink()


def _probe_videos(videos: list[Path]) -> list[dict]:
    """Read fps, frame_count, and duration metadata for each video."""
    infos = []
    for video_path in videos:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        duration = frame_count / fps if frame_count > 0 else 0.0
        infos.append({
            "path": video_path,
            "fps": fps,
            "frame_count": frame_count,
            "duration": duration,
        })
    return infos


def _allocate_quotas(infos: list[dict], target_total: int) -> list[int]:
    """Allocate per-video frame quotas summing to target_total via largest-remainder method."""
    if target_total <= 0:
        raise ValueError(f"--target-total must be > 0, got {target_total}")

    caps = [max(info["frame_count"] - 5, 1) for info in infos]
    max_possible = sum(caps)
    if target_total > max_possible:
        raise ValueError(f"--target-total {target_total} exceeds max usable frames ({max_possible})")

    total_dur = sum(info["duration"] for info in infos)
    if total_dur <= 0:
        weights = [1.0 / len(infos)] * len(infos)
    else:
        weights = [info["duration"] / total_dur for info in infos]

    raw = [w * target_total for w in weights]
    quotas = [min(int(r), caps[i]) for i, r in enumerate(raw)]
    remainder = target_total - sum(quotas)

    # Distribute remaining quota by largest fractional remainder without exceeding caps
    order = sorted(range(len(infos)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
    while remainder > 0:
        progressed = False
        for i in order:
            if remainder == 0:
                break
            if quotas[i] < caps[i]:
                quotas[i] += 1
                remainder -= 1
                progressed = True
        if not progressed:
            break

    return quotas


def extract_frames(
    input_dir: Path,
    output_dir: Path,
    interval: float,
    jpg_quality: int,
    target_total: int | None = None,
    clean: bool = False,
    start_index: int = 1,
) -> None:
    """Extract frames sequentially from all videos in input_dir."""
    if target_total is None and interval <= 0:
        raise ValueError(f"--interval must be > 0, got {interval}")

    videos = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"No video files found in {input_dir}")

    if clean:
        _clean_output(output_dir)

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    quotas = None
    if target_total is not None:
        infos = _probe_videos(videos)
        quotas = _allocate_quotas(infos, target_total)

    manifest_rows = []
    total_saved = 0

    for offset, video_path in enumerate(videos):
        vid_idx = start_index + offset
        vid_id = f"vid{vid_idx:02d}"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 0:
            fps = 25.0
        header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        target_indices = None
        if quotas is not None:
            quota = quotas[offset]
            usable = max(header_frames - 5, 1)
            target_indices = sorted({int((i + 0.5) * usable / quota) for i in range(quota)})
            target_pos = 0

        frame_idx = 0
        saved_idx = 0
        next_sec = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            should_save = False
            if target_indices is not None:
                if target_pos < len(target_indices) and frame_idx == target_indices[target_pos]:
                    should_save = True
                    target_pos += 1
            else:
                if frame_idx >= round(next_sec * fps):
                    should_save = True
                    next_sec += interval

            if should_save:
                saved_idx += 1
                image_name = f"{vid_id}_{saved_idx:04d}.jpg"
                out_path = images_dir / image_name

                ok = cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
                if not ok:
                    cap.release()
                    raise RuntimeError(f"Failed to write image: {out_path}")

                h, w = frame.shape[:2]
                timestamp_sec = round(frame_idx / fps, 3)
                manifest_rows.append({
                    "image_name": image_name,
                    "video_id": vid_id,
                    "source_video": video_path.name,
                    "frame_idx": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "width": w,
                    "height": h,
                })

            frame_idx += 1

        cap.release()
        if saved_idx == 0:
            raise RuntimeError(f"Zero frames extracted from video: {video_path.name}")

        total_saved += saved_idx
        dur_sec = frame_idx / fps
        print(f"{vid_id}: {video_path.name} -> {saved_idx} frames (dur={dur_sec:.1f}s, fps={fps:.2f}, total_frames={frame_idx})")

    manifest_path = output_dir / "manifest.csv"
    fieldnames = ["image_name", "video_id", "source_video", "frame_idx", "timestamp_sec", "width", "height"]
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Total extracted: {total_saved} images -> {images_dir}")
    print(f"Manifest saved: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames sequentially from videos.")
    parser.add_argument("--input", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv\vids"), help="Input directory containing videos")
    parser.add_argument("--output", type=Path, default=Path(r"d:\MLggcolab\data\vn_cctv\frames"), help="Output directory")
    parser.add_argument("--interval", type=float, default=1.0, help="Interval in seconds between extracted frames")
    parser.add_argument("--target-total", type=int, default=None, help="Extract an exact total number of frames evenly across all videos")
    parser.add_argument("--clean", action="store_true", help="Delete existing images and manifest.csv before extracting")
    parser.add_argument("--jpg-quality", type=int, default=95, help="JPEG quality (1-100)")
    parser.add_argument("--start-index", type=int, default=1, help="Starting video index for vidXX naming (default: 1)")
    args = parser.parse_args()

    extract_frames(
        args.input,
        args.output,
        args.interval,
        args.jpg_quality,
        target_total=args.target_total,
        clean=args.clean,
        start_index=args.start_index,
    )


if __name__ == "__main__":
    main()
