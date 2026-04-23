"""
Build a YOLO image dataset from annotated videos produced by annotate_videos.py.

For each .mp4 in --videos-dir with a matching .csv, frames are extracted and
split 80/20 (per video) into train/val splits. CSV annotations (pixel XYXY)
are converted to YOLO format (normalized XYWH, class 0).

The resulting dataset directory can be passed directly to train.py via
--dataset-dir.

Usage:
    python tools/generate_dataset_from_videos.py \
        --videos-dir data/dataset_videos \
        --out-dir data/dataset_mot

    python tools/train.py \
        --config config.yaml \
        --out-dir experiments/001 \
        --dataset-dir data/dataset_mot
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def extract_frames_and_labels(
    video_path: Path,
    csv_path: Path,
    dataset_dir: Path,
) -> None:
    rows_by_frame: dict[int, list[dict]] = defaultdict(list)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows_by_frame[int(row["frame"])].append(row)

    if not rows_by_frame:
        print(f"  [{video_path.name}] empty CSV, skipping")
        return

    frame_indices = sorted(rows_by_frame)

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = video_path.stem

    images_dir = dataset_dir / "images"
    labels_dir = dataset_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for frame_idx in sorted(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        img_name = f"{stem}_frame_{frame_idx:05d}"
        cv2.imwrite(str(images_dir / f"{img_name}.jpg"), frame)

        with open(labels_dir / f"{img_name}.txt", "w") as f:
            for row in rows_by_frame[frame_idx]:
                x_center = ((float(row["xmin"]) + float(row["xmax"])) / 2) / width
                y_center = ((float(row["ymin"]) + float(row["ymax"])) / 2) / height
                w = (float(row["xmax"]) - float(row["xmin"])) / width
                h = (float(row["ymax"]) - float(row["ymin"])) / height
                f.write(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

    cap.release()
    print(f"  [{video_path.name}] {len(frame_indices)} frames extracted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(
        p for p in args.videos_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS
    )
    pairs = [
        (v, v.with_suffix(".csv"))
        for v in video_paths
        if v.with_suffix(".csv").exists()
    ]

    if not pairs:
        raise FileNotFoundError(f"No video+CSV pairs found in {args.videos_dir}")

    print(f"Found {len(pairs)} video+CSV pair(s). Extracting frames...")
    for video_path, csv_path in pairs:
        extract_frames_and_labels(video_path, csv_path, args.out_dir)

    frame_count = sum(1 for _ in (args.out_dir / "images").glob("*.jpg"))
    print(f"\nDataset ready: {frame_count} frames -> {args.out_dir}")


if __name__ == "__main__":
    main()
