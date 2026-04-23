import argparse
import csv
import cv2
from collections import Counter
from PIL import Image
from pathlib import Path

import supervision as sv
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_yaml


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def get_sam_model_by_type(sam_type: str, model: str):
    if sam_type == "sam":
        from ultralytics import SAM

        return SAM(model)
    elif sam_type == "fastsam":
        from ultralytics import FastSAM

        return FastSAM(model)
    else:
        raise ValueError(f"Unsupported SAM type: {sam_type}")


def annotate_video(
    model,
    video_path: Path,
    output_csv: Path,
    device: str,
    fps: int,
    prediction_conf_threshold: float = 0.8,
    tracking_conf_threshold: float = 0.93,
    debug: bool = False,
    min_track_frames: int = 5,
):
    video_info = sv.VideoInfo.from_video_path(str(video_path))
    generator = sv.get_video_frames_generator(str(video_path))
    # We can't use minimum_consecutive_frames here as that would cause the
    # first frmes an object appears to be missed. Instead, we manually filter
    # out short lived tracks after tracking is done.
    tracker = sv.ByteTrack(frame_rate=fps)

    if debug:
        mask_annotator = sv.MaskAnnotator(opacity=0.6)
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

    buffer = []

    start_time = time.perf_counter()

    for i, frame in enumerate(generator):
        results = model.predict(
            frame, conf=prediction_conf_threshold, device=device, verbose=False
        )
        detections = sv.Detections.from_ultralytics(results[0])
        detections = tracker.update_with_detections(detections)

        if len(detections) > 0:
            detections = detections[detections.confidence > tracking_conf_threshold]

        for idx in range(len(detections)):
            box = detections.xyxy[idx]
            buffer.append(
                [
                    i,
                    detections.tracker_id[idx],
                    f"{detections.confidence[idx]:.4f}",
                    int(box[0]),
                    int(box[1]),
                    int(box[2]),
                    int(box[3]),
                ]
            )

        # Only save the first few annotated frames in debug mode.
        if debug and i < 5:
            annotated_frame = frame.copy()
            if len(detections) > 0:
                annotated_frame = mask_annotator.annotate(
                    scene=annotated_frame, detections=detections
                )
                annotated_frame = box_annotator.annotate(
                    scene=annotated_frame, detections=detections
                )

                labels = [
                    f"ID:{id} Conf:{c:.2f}"
                    for id, c in zip(detections.tracker_id, detections.confidence)
                ]
                annotated_frame = label_annotator.annotate(
                    scene=annotated_frame, detections=detections, labels=labels
                )

            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            filename = output_csv.parent / f"{video_path.stem}_frame_{i:04d}.jpg"
            Image.fromarray(frame_rgb).save(filename)

        if i % 50 == 0:
            print(
                f"  [{video_path.name}] frame {i}/{video_info.total_frames} | detections: {len(detections)}"
            )

    elapsed = time.perf_counter() - start_time
    print(f"  [{video_path.name}] annotation completed in {elapsed:.2f} seconds")

    track_frame_counts = Counter(row[1] for row in buffer)
    filtered = [row for row in buffer if track_frame_counts[row[1]] >= min_track_frames]

    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "id", "conf", "xmin", "ymin", "xmax", "ymax"])
        writer.writerows(filtered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Auto-annotate videos with SAM + ByteTrack"
    )
    parser.add_argument("input_dir", help="Directory containing input video files")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--out-dir",
        help="Directory for output CSV files (default: same as input_dir)",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Dump additional debug info"
    )
    parser.add_argument(
        "--min-track-frames",
        type=int,
        default=5,
        help="Minimum number of frames a track must appear in to be kept (default: 5)",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Not a directory: {input_dir}")

    output_dir = Path(args.out_dir) if args.out_dir else input_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    video_paths = [
        p for p in sorted(input_dir.iterdir()) if p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if not video_paths:
        raise FileNotFoundError(f"No video files found in {input_dir}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    sam_type = cfg["synthesis"]["mot"]["sam_type"]
    sam_model = cfg["synthesis"]["mot"]["sam_model"]
    model = get_sam_model_by_type(sam_type, sam_model)

    video_fps = int(cfg["synthesis"]["mot"]["fps"])

    for video_path in video_paths:
        output_csv = output_dir / (video_path.stem + ".csv")
        print(f"\nAnnotating: {video_path.name} -> {output_csv.name}")
        annotate_video(
            model,
            video_path,
            output_csv,
            device,
            video_fps,
            cfg["synthesis"]["mot"]["auto_annotation_conf_threshold"],
            cfg["synthesis"]["mot"]["auto_annotation_tracking_conf_threshold"],
            args.debug,
            args.min_track_frames,
        )
        print(f"  Saved: {output_csv}")

    print(f"\nDone. Annotated {len(video_paths)} video(s).")
