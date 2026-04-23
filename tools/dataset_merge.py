import argparse
import shutil
from pathlib import Path


def merge_splits(src_dirs: list[str | Path], out_dir: str | Path, split: str) -> None:
    """
    Merge one split (e.g. "train" or "val") from multiple dataset roots.

    Each src_dir is expected to contain:
        {split}/images/   - image files
        {split}/labels/   - YOLO .txt label files

    The merged result is written to:
        {out_dir}/{split}/images/
        {out_dir}/{split}/labels/
    """
    out_dir = Path(out_dir)
    out_images = out_dir / split / "images"
    out_labels = out_dir / split / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for src in src_dirs:
        src = Path(src)
        src_images = src / split / "images"
        src_labels = src / split / "labels"

        if not src_images.exists():
            print(f"[dataset_merge] WARNING: {src_images} not found, skipping {src}")
            continue

        for f in src_images.glob("*"):
            dest = out_images / f.name
            if dest.exists():
                dest = out_images / f"{src.name}_{f.name}"
            shutil.copy2(f, dest)

        if src_labels.exists():
            for f in src_labels.glob("*.txt"):
                dest = out_labels / f.name
                if dest.exists():
                    dest = out_labels / f"{src.name}_{f.name}"
                shutil.copy2(f, dest)


def merge_dataset(src_dirs: list[str | Path], out_dir: str | Path) -> None:
    """Merge both train and val splits from multiple dataset roots."""
    for split in ("train", "val"):
        merge_splits(src_dirs, out_dir, split)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src-dirs", nargs="+", required=True, help="List of dataset roots to merge"
    )
    parser.add_argument("--out-dir", default="data/dataset")
    args = parser.parse_args()

    merge_dataset(args.src_dirs, args.out_dir)


if __name__ == "__main__":
    main()
