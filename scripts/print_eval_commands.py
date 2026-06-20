"""Print baseline eval commands for CROHME 2014/2016/2019.

The copied PosFormer project uses PyTorch Lightning CLI. This helper prints the
commands in one place so GPU runs are less error-prone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def quote(value: str) -> str:
    return f'"{value}"' if " " in value else value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/posformer_baseline/best.ckpt")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=5)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    posformer_root = repo_root / "third_party" / "PosFormer"
    train_py = posformer_root / "train.py"
    config = posformer_root / "config.yaml"
    data_root = repo_root / "data" / "CROHME"
    checkpoint = repo_root / args.checkpoint

    for year in ["2014", "2016", "2019"]:
        cmd = [
            sys.executable,
            str(train_py),
            "test",
            "--config",
            str(config),
            "--ckpt_path",
            str(checkpoint),
            "--trainer.default_root_dir",
            str(repo_root / "runs" / "mum-posformer" / "00_baseline_posformer" / year),
            "--trainer.gpus",
            str(args.gpus),
            "--data.zipfile_path",
            str(data_root),
            "--data.test_year",
            year,
            "--data.eval_batch_size",
            str(args.eval_batch_size),
            "--data.num_workers",
            str(args.num_workers),
        ]
        print(f"\n# CROHME {year}")
        print(" ".join(quote(part) for part in cmd))


if __name__ == "__main__":
    main()
