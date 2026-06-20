# Training Quickstart

Goal: after cloning this repo on a rented GPU machine, the team should know
exactly what to run.

## 1. Clone

```bash
git clone <YOUR_REPO_URL> mum-posformer-crohme
cd mum-posformer-crohme
```

## 2. Create Environment

```bash
conda env create -f environment.yaml
conda activate mum-posformer
```

If the GPU provider already has PyTorch installed:

```bash
pip install -r requirements.txt
```

## 3. Upload Data and Checkpoint

Upload/copy these local folders/files to the GPU machine:

```text
data/CROHME/train
data/CROHME/2014
data/CROHME/2016
data/CROHME/2019
checkpoints/posformer_baseline/best.ckpt
```

On the local Windows machine, you can package them into one zip:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/package_gpu_bundle.ps1
```

Or directly with Python:

```bash
python scripts/package_gpu_bundle.py
```

This creates:

```text
packages/crohme_gpu_bundle.zip
```

Upload this zip to the GPU machine, then extract it inside the repo root:

```bash
unzip crohme_gpu_bundle.zip -d .
```

Then verify:

```bash
python scripts/check_dataset.py
```

Expected local counts:

```text
train images: 8835
2014 images: 987
2016 images: 1148
2019 images: 1199
checkpoint size: about 74.87 MB
```

## 4. Draw Architecture Diagrams

```bash
jupyter notebook notebooks/model_architectures.ipynb
```

Running the notebook saves diagrams to:

```text
outputs/architecture_diagrams/
```

## 5. Baseline Eval

Baseline checkpoint is already available locally after data preparation:

```text
checkpoints/posformer_baseline/best.ckpt
```

The intended command is:

```bash
python scripts/eval_baseline.py --config configs/baseline_posformer.yaml
```

For the copied original PosFormer CLI, print ready-to-run eval commands:

```bash
python scripts/print_eval_commands.py
```

Then run the printed commands for CROHME 2014, 2016, and 2019.

## 6. Planned Training Commands

Baseline PosFormer from scratch:

```bash
python scripts/train_baseline_posformer.py --epochs 300 --gpus 1 --test-year 2014
```

Dry run first:

```bash
python scripts/train_baseline_posformer.py --dry-run
```

First multi-task experiment:

```bash
python scripts/train.py --config configs/masked_token.yaml
```

Future configs:

```text
configs/symbol_count.yaml
configs/tree_aux.yaml
configs/error_weighted.yaml
configs/full_mum_posformer.yaml
```

## 7. W&B

Login:

```bash
wandb login
```

Project:

```text
mum-posformer
```

Run names:

```text
00_baseline_posformer
01_masked_token
02_symbol_count
03_tree_aux
04_error_weighted
05_full_mum_posformer
```

## Important Note

This repo now contains:

- experiment structure,
- CROHME-only data layout,
- baseline checkpoint location,
- copied PosFormer source under `third_party/PosFormer`,
- architecture notebook,
- config-driven entrypoints.

The next coding milestone is to connect `scripts/eval_baseline.py` and
`scripts/train.py` to the PosFormer code, then implement the masked-token loss
first.
