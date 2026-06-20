"""Launch original PosFormer training from the copied source tree.

This is the quickest "clone repo -> train" entrypoint for the baseline.
Multi-task variants will reuse this wiring after their modules are implemented.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--test-year", default="2014", choices=["2014", "2016", "2019"])
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=5)
    parser.add_argument("--output-dir", default="runs/mum-posformer/00_baseline_posformer_train")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    posformer_root = repo_root / "third_party" / "PosFormer"
    train_py = posformer_root / "train.py"
    config = posformer_root / "config.yaml"
    data_root = repo_root / "data" / "CROHME"
    output_dir = repo_root / args.output_dir

    if not train_py.exists():
        raise FileNotFoundError(f"Missing PosFormer train.py: {train_py}")
    if not data_root.exists():
        raise FileNotFoundError(f"Missing CROHME data root: {data_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(train_py),
        "--config",
        str(config),
        "--trainer.default_root_dir",
        str(output_dir),
        "--trainer.max_epochs",
        str(args.epochs),
        "--trainer.gpus",
        str(args.gpus),
        "--data.zipfile_path",
        str(data_root),
        "--data.test_year",
        args.test_year,
        "--data.train_batch_size",
        str(args.train_batch_size),
        "--data.eval_batch_size",
        str(args.eval_batch_size),
        "--data.num_workers",
        str(args.num_workers),
    ]

    print("Running:")
    print(" ".join(f'"{part}"' if " " in part else part for part in cmd))

    if args.dry_run:
        return

    subprocess.run(cmd, cwd=posformer_root, check=True)


if __name__ == "__main__":
    main()
