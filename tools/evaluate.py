"""
Evaluate the trained YOLOv8 model on the validation split.

Prints a JSON dict with mAP50 and mAP50-95 to stdout so the orchestrator
can parse it as a tool result.

Usage:
    python tools/evaluate.py --weights-dir experiments/001 --dataset-dir data/dataset
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.weights_dir
    weights = run_dir / "train" / "weights" / "best.pt"

    if not weights.exists():
        result = {
            "error": f"weights not found at {weights}",
            "mAP50": 0.0,
            "mAP50_95": 0.0,
        }
        print(json.dumps(result))
        return

    from ultralytics import YOLO

    model = YOLO(str(weights))

    data_yaml = args.dataset_dir / "data.yaml"
    metrics = model.val(
        data=str(data_yaml),
        verbose=False,
        project=str(run_dir.resolve()),
        name="val",
        exist_ok=True,
    )

    result = {
        "precision": float(metrics.results_dict.get("metrics/precision(B)", 0.0)),
        "recall": float(metrics.results_dict.get("metrics/recall(B)", 0.0)),
        "mAP50": float(metrics.results_dict.get("metrics/mAP50(B)", 0.0)),
        "mAP50_95": float(metrics.results_dict.get("metrics/mAP50-95(B)", 0.0)),
    }

    # Persist alongside training metrics
    eval_path = run_dir / "eval_metrics.json"
    with open(eval_path, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result))


if __name__ == "__main__":
    main()
