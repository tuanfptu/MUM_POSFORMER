"""Baseline evaluation entrypoint placeholder.

This will load the existing PosFormer checkpoint and evaluate CROHME 2014,
2016, and 2019 with identical preprocessing/decoding settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_posformer.yaml")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    checkpoint = Path(config["model"]["checkpoint"])
    data_root = Path(config["data"]["root"])

    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if not data_root.exists():
        raise FileNotFoundError(f"Missing data root: {data_root}")

    raise NotImplementedError(
        "Baseline eval wiring is the next implementation step. "
        "The data/checkpoint layout is ready."
    )


if __name__ == "__main__":
    main()
