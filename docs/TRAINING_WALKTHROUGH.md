# Step-by-Step Training and Evaluation Walkthrough

Follow this guide once you are logged onto your GPU server (e.g., RunPod, Kaggle, Colab, or Lightning.ai) with the repo directory configured.

---

## 1. Environment Setup

Activate your environment or install dependencies:
```bash
conda activate mum-posformer
# Or if you already have PyTorch installed:
pip install -r requirements.txt
```

Verify your dataset is unzipped and baseline checkpoint is correct:
```bash
python scripts/check_dataset.py
```

Log in to Weights & Biases:
```bash
wandb login
```

---

## 2. Step 1: Baseline Evaluation (Generating predictions cache)

We must evaluate the baseline model to calculate its ExpRate on test sets and to generate `predictions_train.json` (needed to calculate the sample weights for Error-Weighted training in Task 4):

```bash
# 1. Evaluate on test splits (2014, 2016, 2019)
python scripts/eval_baseline.py --config configs/baseline_posformer.yaml

# 2. Evaluate on the train split to cache training predictions (critical for Task 4!)
python scripts/eval_baseline.py --config configs/baseline_posformer.yaml --split train
```
*Outputs are saved in: `runs/mum-posformer/00_baseline_posformer/`*

---

## 3. Step 2: Run Cumulative Multi-Task Training

Run the cumulative ablation study. Each config file is pre-configured to build upon the prior tasks:

### Task 1: MLM Only (Base + 1)
```bash
python scripts/train.py --config configs/masked_token.yaml
```

### Task 2: MLM + Symbol Count (Base + 1 + 2)
```bash
python scripts/train.py --config configs/symbol_count.yaml
```

### Task 3: MLM + Symbol Count + Tree/Structure (Base + 1 + 2 + 3)
```bash
python scripts/train.py --config configs/tree_aux.yaml
```

### Task 4: Full Multi-Task + Error Weighting (Base + 1 + 2 + 3 + 4)
*Ensure `predictions_train.json` from Step 1 exists*:
```bash
python scripts/train.py --config configs/error_weighted.yaml
```

---

## 4. Verification & Validation Metrics
While training, check your WandB dashboard for logs of:
- `train_loss` / `train_loss_latex` / `train_loss_mask` / `train_loss_count` / `train_loss_tree`
- `val_ExpRate` (automatically updated at evaluation epochs)

---

## 5. Generating Consolidated Results Tables

Once you have finished training and evaluated multiple tasks, you don't need to manually combine the metrics. You can automatically aggregate all results into consolidated Markdown tables by running:

```bash
python scripts/generate_results_table.py
```

This script will scan your runs directory, extract metrics for each task, and generate a structured comparison file in `results/comparison_tables.md` that is ready to be copied directly into your Capstone report or slides.

