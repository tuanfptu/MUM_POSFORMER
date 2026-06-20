"""Training entrypoint placeholder for MuM-PosFormer experiments.

This repo is intentionally separated from the previous router work. The first
implementation target is `01_masked_token`, built on top of PosFormer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment = config["experiment"]["name"]

    raise NotImplementedError(
        f"Training for {experiment} is not implemented yet. "
        "Next step: port PosFormer training and add masked-token loss."
    )


if __name__ == "__main__":
    main()
