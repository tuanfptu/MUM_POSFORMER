"""Generate consolidated comparison tables for the Capstone report.

This script scans all experiment directories under runs/mum-posformer/,
reads their summary_metrics.json files, and generates formatted Markdown
tables saved to results/comparison_tables.md.
"""

from __future__ import annotations

import json
from pathlib import Path

# Mapping of folder names to display names in the final table
EXPERIMENTS = [
    ("00_baseline_posformer", "Baseline PosFormer"),
    ("01_masked_token", "Base + MLM (Task 1)"),
    ("02_symbol_count", "Base + MLM + Symbol Count (Task 1+2)"),
    ("03_tree_aux", "Base + MLM + Count + Tree Structure (Task 1+2+3)"),
    ("04_error_weighted", "Full MuM-PosFormer (Task 1+2+3+4)"),
]

# Hardcoded literature leaderboard data from published papers
# Format: (Model Name, Model Type, Parameters, CROHME 2014, CROHME 2016, CROHME 2019, Average)
LITERATURE_LEADERBOARD = [
    ("BTTR (ICDAR 2021)", "Specialized Non-VLM", "~6.5M", "53.55%", "52.88%", "53.96%", "53.46%"),
    ("CoMER (ECCV 2022 - Aug)", "Specialized Non-VLM", "~6.4M", "59.33%", "59.81%", "62.97%", "60.70%"),
    ("PosFormer (ICCV 2023 - Official Paper)", "Specialized Non-VLM", "~6.5M", "64.71%", "62.37%", "64.05%", "63.71%"),
    ("DWAP + SSAN (AAAI 2025 - Std)", "Specialized Non-VLM", "~16.67M", "60.85%", "60.02%", "61.83%", "60.90%"),
    ("DWAP + SSAN (AAAI 2025 - Aug)", "Specialized Non-VLM", "~16.67M", "62.58%", "62.51%", "65.30%", "63.46%"),
    ("CAN-DWAP + SSAN (AAAI 2025 - Std)", "Specialized Non-VLM", "~16.03M*", "59.03%", "60.07%", "62.14%", "60.41%"),
    ("Uni-MuMER-Qwen3.5-2B (NeurIPS 2025 - Our Expert)", "VLM-based", "~2.0B", "83.98%", "81.17%", "80.15%", "81.77%"),
]

SPLITS = ["2014", "2016", "2019"]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = repo_root / "runs" / "mum-posformer"
    output_file = repo_root / "results" / "comparison_tables.md"

    # Dictionary to hold all parsed metrics
    # Structure: {split: {exp_name: {metric_name: value}}}
    data = {split: {} for split in SPLITS}

    for folder, display_name in EXPERIMENTS:
        metrics_path = runs_dir / folder / "summary_metrics.json"
        
        # Initialize dictionary for this experiment across splits
        for split in SPLITS:
            data[split][display_name] = None

        if metrics_path.exists():
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)
                
                for split in SPLITS:
                    if split in metrics:
                        data[split][display_name] = metrics[split]
            except Exception as e:
                print(f"Error parsing metrics for {folder}: {e}")
        else:
            print(f"Note: Metrics not found yet for {folder} (Run eval first).")

    # Generate Markdown Content
    md = []
    md.append("# Consolidated Comparison Tables for HMER Capstone\n")
    md.append("This file was automatically generated. You can copy-paste these tables directly into your report/slides.\n")
    
    # Write Literature Leaderboard Table
    md.append("## Table 1: Literature Leaderboard (So sánh với các nghiên cứu trước đây)\n")
    md.append("Dưới đây là kết quả ExpRate (tỷ lệ nhận dạng chính xác tuyệt đối) được công bố chính thức từ các bài báo khoa học hàng đầu:\n")
    md.append("| Model Configuration | Model Type | CROHME 2014 | CROHME 2016 | CROHME 2019 | Average |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for model, m_type, c14, c16, c19, avg in LITERATURE_LEADERBOARD:
        md.append(f"| {model} | {m_type} | {c14} | {c16} | {c19} | {avg} |")
    md.append("\n---\n")

    for split in SPLITS:
        md.append(f"## CROHME {split} Evaluation Results\n")
        
        # Header (Covers all accuracy and efficiency metrics listed by user)
        md.append("| Model Configuration | ExpRate (%) | <= 1 Error (%) | <= 2 Error (%) | <= 3 Error (%) | Latency (ms/img) | Throughput (img/s) | Total Time (s) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        
        # Rows
        for _, display_name in EXPERIMENTS:
            split_data = data[split][display_name]
            if split_data:
                exprate = f"{split_data.get('ExpRate', 0.0):.2f}%"
                leq1 = f"{split_data.get('leq1', 0.0):.2f}%"
                leq2 = f"{split_data.get('leq2', 0.0):.2f}%"
                leq3 = f"{split_data.get('leq3', 0.0):.2f}%"
                
                avg_lat_ms = split_data.get('avg_latency_ms', 0.0)
                latency = f"{avg_lat_ms:.1f} ms"
                
                # Calculate Throughput: 1000 / avg_latency_ms
                throughput_val = 1000.0 / avg_lat_ms if avg_lat_ms > 0 else 0.0
                throughput = f"{throughput_val:.2f} img/s"
                
                # Calculate Total Inference Time: (avg_latency_ms / 1000) * total_samples
                total_samples = split_data.get('total_samples', 0)
                total_time_val = (avg_lat_ms / 1000.0) * total_samples
                total_time = f"{total_time_val:.2f} s"
            else:
                exprate = leq1 = leq2 = leq3 = latency = throughput = total_time = "N/A"
                
            md.append(f"| {display_name} | {exprate} | {leq1} | {leq2} | {leq3} | {latency} | {throughput} | {total_time} |")
        
        md.append("\n")

    # Write output file
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSuccessfully generated tables at: {output_file.resolve()}")
    print("Open the file to see the consolidated comparison tables!")


if __name__ == "__main__":
    main()
