"""Check the local CROHME-only repository layout."""

from __future__ import annotations

import argparse
from pathlib import Path


def count_files(path: Path) -> int:
    return sum(1 for item in path.rglob("*") if item.is_file())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/CROHME")
    parser.add_argument("--checkpoint", default="checkpoints/posformer_baseline/best.ckpt")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    checkpoint = Path(args.checkpoint)

    print(f"Data root: {data_root.resolve()}")
    for split in ["train", "2014", "2016", "2019"]:
        split_dir = data_root / split
        img_dir = split_dir / "img"
        symlg_dir = split_dir / "symLg"
        caption = split_dir / "caption.txt"
        print(f"\n[{split}]")
        print(f"exists: {split_dir.exists()}")
        print(f"images: {count_files(img_dir) if img_dir.exists() else 0}")
        print(f"symLg: {count_files(symlg_dir) if symlg_dir.exists() else 0}")
        print(f"caption: {caption.exists()}")

    print(f"\nCheckpoint: {checkpoint.resolve()}")
    print(f"checkpoint_exists: {checkpoint.exists()}")
    if checkpoint.exists():
        print(f"checkpoint_size_mb: {checkpoint.stat().st_size / 1024 / 1024:.2f}")


if __name__ == "__main__":
    main()
