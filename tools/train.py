"""
Fine-tune YOLOv8 on the generated dataset.

Reads dataset and training params from config.yaml, writes model weights and
a metrics.json summary.

Usage:
    python tools/train.py --config config.yaml --out-dir experiments/001
"""

import argparse
import json
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_yolo_data_yaml(dataset_dir: Path, out_path: Path) -> None:
    """Write a standard ultralytics data.yaml (YOLO label format)."""
    data = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {0: "object"},
    }
    with open(out_path, "w") as f:
        yaml.dump(data, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", default="data/dataset")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t = cfg["training"]
    loss = cfg.get("loss", {})

    run_dir = args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(args.dataset_dir)
    data_yaml = run_dir / "data.yaml"
    build_yolo_data_yaml(dataset_dir, data_yaml)

    # Import here so the module is importable even without ultralytics installed
    from ultralytics import YOLO

    model = YOLO(t["model"])

    # Build kwargs for loss/head overrides supported by ultralytics
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=t["epochs"],
        imgsz=t["imgsz"],
        batch=t["batch"],
        rect=t.get("rect", False),
        lr0=t["lr0"],
        project=str(run_dir.resolve()),
        name="train",
        exist_ok=True,
        verbose=True,
        # Loss weights
        box=loss.get("box", 7.5),
        cls=loss.get("cls", 0.5),
        dfl=loss.get("dfl", 1.5),
    )

    results = model.train(**train_kwargs)

    # Extract final epoch metrics
    metrics = {
        "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0.0)),
        "mAP50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)),
    }

    metrics_path = run_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
