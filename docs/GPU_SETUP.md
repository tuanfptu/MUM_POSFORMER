# GPU Setup

This repo is prepared for a rented GPU machine.

## Option A: Conda

```bash
conda env create -f environment.yaml
conda activate mum-posformer
```

If the GPU provider already has PyTorch installed, use:

```bash
pip install -r requirements.txt
```

## W&B Login

Do not put API keys in code.

```bash
wandb login
```

If terminal paste is broken:

```bash
python -c "import wandb, os; wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True)"
```

## Data

Upload/copy:

```text
data/CROHME/train
data/CROHME/2014
data/CROHME/2016
data/CROHME/2019
checkpoints/posformer_baseline/best.ckpt
```

Then verify:

```bash
python scripts/check_dataset.py
```

## First GPU Steps

1. Verify dataset/checkpoint.
2. Run baseline eval.
3. Implement and train `01_masked_token`.
4. Evaluate on CROHME 2014/2016/2019.
5. Log all metrics to W&B.
