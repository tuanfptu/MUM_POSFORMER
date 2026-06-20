"""Package local CROHME data and baseline checkpoint for GPU upload.

The generated archive is ignored by Git:

    packages/crohme_gpu_bundle.zip
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def add_tree(zip_file: zipfile.ZipFile, source: Path, archive_root: Path) -> int:
    count = 0
    for file_path in source.rglob("*"):
        if not file_path.is_file():
            continue
        zip_file.write(file_path, file_path.relative_to(archive_root))
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="packages/crohme_gpu_bundle.zip")
    parser.add_argument("--compression-level", type=int, default=6)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_root = repo_root / "data" / "CROHME"
    checkpoint = repo_root / "checkpoints" / "posformer_baseline" / "best.ckpt"
    output = repo_root / args.output

    if not data_root.exists():
        raise FileNotFoundError(f"Missing data root: {data_root}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()

    print(f"Creating: {output}")
    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=args.compression_level,
    ) as zip_file:
        data_count = add_tree(zip_file, data_root, repo_root)
        zip_file.write(checkpoint, checkpoint.relative_to(repo_root))

    size_mb = output.stat().st_size / 1024 / 1024
    print(f"Data files: {data_count}")
    print("Checkpoint files: 1")
    print(f"Archive size MB: {size_mb:.2f}")

    with zipfile.ZipFile(output) as zip_file:
        names = {name.replace("\\", "/") for name in zip_file.namelist()}
        required = {
            "data/CROHME/train/caption.txt",
            "data/CROHME/2014/caption.txt",
            "data/CROHME/2016/caption.txt",
            "data/CROHME/2019/caption.txt",
            "checkpoints/posformer_baseline/best.ckpt",
        }
        missing = sorted(required - names)
        if missing:
            raise RuntimeError(f"Archive is missing required files: {missing}")

    print("Archive check: OK")
    print("On Linux GPU machine:")
    print("  unzip crohme_gpu_bundle.zip -d .")
    print("  python scripts/check_dataset.py")


if __name__ == "__main__":
    main()
