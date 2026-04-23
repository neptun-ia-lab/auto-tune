import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_yaml

# motmetrics uses np.asfarray which was removed in NumPy 2.0
if not hasattr(np, "asfarray"):
    np.asfarray = lambda x, **kwargs: np.asarray(x, dtype=float, **kwargs)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def load_gt(csv_path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {frame_idx: (boxes_xyxy, ids)} from a ground-truth CSV."""
    rows_by_frame: dict[int, list] = defaultdict(list)
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            frame = int(row["frame"])
            box = [
                float(row["xmin"]),
                float(row["ymin"]),
                float(row["xmax"]),
                float(row["ymax"]),
            ]
            track_id = int(row["id"])
            rows_by_frame[frame].append((box, track_id))

    result = {}
    for frame, entries in rows_by_frame.items():
        boxes = np.array([e[0] for e in entries], dtype=np.float64)
        ids = np.array([e[1] for e in entries], dtype=int)
        result[frame] = (boxes, ids)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    mot_cfg = cfg.get("synthesis", {}).get("mot", {})
    fps = int(mot_cfg.get("fps", 24))
    conf_threshold = float(mot_cfg.get("eval_conf_threshold", 0.4))

    weights = args.weights_dir / "train" / "weights" / "best.pt"
    if not weights.exists():
        result = {"error": f"weights not found at {weights}"}
        print(json.dumps(result))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    from ultralytics import YOLO
    import supervision as sv
    import motmetrics as mm

    model = YOLO(str(weights))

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

    acc = mm.MOTAccumulator(auto_id=True)

    for video_path, csv_path in pairs:
        print(f"\nEvaluating: {video_path.name}")
        gt = load_gt(csv_path)
        tracker = sv.ByteTrack(frame_rate=fps)
        video_info = sv.VideoInfo.from_video_path(str(video_path))

        for i, frame in enumerate(sv.get_video_frames_generator(str(video_path))):
            results = model.predict(
                frame, conf=conf_threshold, device=device, verbose=False
            )[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = tracker.update_with_detections(detections)

            gt_boxes, gt_ids = gt.get(
                i, (np.empty((0, 4), dtype=np.float64), np.array([], dtype=int))
            )
            pred_boxes = detections.xyxy.astype(np.float64)
            pred_ids = (
                detections.tracker_id
                if detections.tracker_id is not None
                else np.array([], dtype=int)
            )

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                dist = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
                acc.update(gt_ids, pred_ids, dist)
            elif len(gt_boxes) > 0:
                acc.update(gt_ids, [], [])
            elif len(pred_boxes) > 0:
                acc.update([], pred_ids, [])

            if i % 50 == 0:
                print(f"  frame {i}/{video_info.total_frames}")

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=["mota", "motp", "num_switches", "idp", "idr", "precision", "recall"],
        name="eval",
    )

    row = summary.iloc[0]
    result = {
        "mota": float(row["mota"]),
        "motp": float(row["motp"]),
        "num_switches": int(row["num_switches"]),
        "idp": float(row["idp"]),
        "idr": float(row["idr"]),
        "precision": float(row["precision"]),
        "recall": float(row["recall"]),
    }

    eval_path = args.weights_dir / "eval_metrics_mot.json"
    with open(eval_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result))


if __name__ == "__main__":
    main()
