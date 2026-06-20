"""Baseline evaluation entrypoint placeholder.

This will load the existing PosFormer checkpoint and evaluate CROHME 2014,
2016, and 2019 with identical preprocessing/decoding settings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


import argparse
import json
import sys
import time
from pathlib import Path
import yaml
import torch
from tqdm import tqdm

# Add third_party/PosFormer to system path to import modules
repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "third_party" / "PosFormer"))

from Pos_Former.datamodule import CROHMEDatamodule, vocab
from Pos_Former.lit_posformer import LitPosFormer


def compute_edit_distance(seq1: list, seq2: list) -> int:
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def normalize_latex(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_posformer.yaml")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path")
    parser.add_argument("--split", default=None, help="Force evaluation on a specific split")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    
    # Get checkpoint path: CLI override or from config (check checkpoint or init_checkpoint)
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
    else:
        # Fallback to key checkpoint or init_checkpoint depending on config structure
        ckpt_str = config["model"].get("checkpoint") or config["model"].get("init_checkpoint")
        if not ckpt_str:
            raise KeyError("No checkpoint specified in config model.checkpoint or model.init_checkpoint")
        checkpoint_path = Path(ckpt_str)

    data_root = Path(config["data"]["root"])
    output_dir = Path(config["eval"]["output_dir"]) if "eval" in config else Path(config["train"]["output_dir"])

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"Missing data root: {data_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Model (Detect model type and load appropriate class)
    print(f"Loading model from checkpoint: {checkpoint_path}")
    model_name = config.get("model", {}).get("name", "posformer")
    if model_name == "posformer":
        print("Detected model class: LitPosFormer")
        model = LitPosFormer.load_from_checkpoint(str(checkpoint_path))
    else:
        print("Detected model class: LitMumPosFormer")
        from src.lit_mum_posformer import LitMumPosFormer
        model = LitMumPosFormer.load_from_checkpoint(str(checkpoint_path))
        
    model.to(device)
    model.eval()

    # Determine splits to evaluate
    eval_splits = [args.split] if args.split else config["data"]["eval_splits"]

    summary_metrics = {}

    for split in eval_splits:
        print(f"\nEvaluating split: {split}")
        
        # Build image path mapping
        img_dir = data_root / split / "img"
        img_path_map = {}
        if img_dir.exists():
            for f in img_dir.iterdir():
                if f.is_file():
                    # Save relative path using forward slashes
                    img_path_map[f.stem] = str(f.relative_to(repo_root)).replace("\\", "/")

        # Initialize Datamodule for this split
        datamodule = CROHMEDatamodule(
            zipfile_path=str(data_root),
            test_year=split,
            eval_batch_size=1,  # Set batch size to 1 for latency/sample tracking
            num_workers=2,
        )
        datamodule.setup("test")
        dataloader = datamodule.test_dataloader()

        records = []
        correct_count = 0
        leq1_count = 0
        leq2_count = 0
        leq3_count = 0
        total_latency = 0.0
        total_samples = 0

        # Run inference
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating {split}"):
                batch = batch.to(device)
                
                # Warmup / synchronize for time measurement
                if device.type == "cuda":
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                hyps = model.approximate_joint_search(batch.imgs, batch.mask)
                
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latency_sec = time.perf_counter() - start_time

                # Process batch predictions (since batch size is 1)
                img_id = batch.img_bases[0]
                pred_indices = hyps[0].seq
                true_indices = batch.indices[0]

                pred_str = vocab.indices2label(pred_indices)
                true_str = vocab.indices2label(true_indices)

                norm_pred_str = normalize_latex(pred_str)
                norm_true_str = normalize_latex(true_str)

                correct = norm_pred_str == norm_true_str
                edit_dist = compute_edit_distance(pred_indices, true_indices)

                if correct:
                    correct_count += 1
                if edit_dist <= 1:
                    leq1_count += 1
                if edit_dist <= 2:
                    leq2_count += 1
                if edit_dist <= 3:
                    leq3_count += 1

                total_latency += latency_sec
                total_samples += 1

                records.append({
                    "image_id": img_id,
                    "dataset": f"CROHME{split}",
                    "image_path": img_path_map.get(img_id, f"data/CROHME/{split}/img/{img_id}.bmp"),
                    "ground_truth": true_str,
                    "prediction": pred_str,
                    "normalized_ground_truth": norm_true_str,
                    "normalized_prediction": norm_pred_str,
                    "correct": correct,
                    "edit_distance": edit_dist,
                    "latency_sec": latency_sec
                })

        # Calculate metrics
        if total_samples > 0:
            exprate = correct_count / total_samples
            leq1 = leq1_count / total_samples
            leq2 = leq2_count / total_samples
            leq3 = leq3_count / total_samples
            avg_latency = total_latency / total_samples
        else:
            exprate = leq1 = leq2 = leq3 = avg_latency = 0.0

        metrics = {
            "ExpRate": exprate * 100,
            "leq1": leq1 * 100,
            "leq2": leq2 * 100,
            "leq3": leq3 * 100,
            "avg_latency_ms": avg_latency * 1000,
            "total_samples": total_samples
        }
        summary_metrics[split] = metrics

        print(f"Results for {split}:")
        print(f"  ExpRate: {metrics['ExpRate']:.2f}%")
        print(f"  <=1 error: {metrics['leq1']:.2f}%")
        print(f"  <=2 error: {metrics['leq2']:.2f}%")
        print(f"  <=3 error: {metrics['leq3']:.2f}%")
        print(f"  Avg Latency: {metrics['avg_latency_ms']:.2f} ms")

        # Save predictions JSON cache
        pred_json_path = output_dir / f"predictions_{split}.json"
        with open(pred_json_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        print(f"Saved predictions to: {pred_json_path}")

    # Save summary metrics JSON
    summary_path = output_dir / "summary_metrics.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved summary metrics to: {summary_path}")


if __name__ == "__main__":
    main()
