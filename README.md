# MuM-PosFormer CROHME

Standalone repository for the MuM-PosFormer capstone direction.

Scope:

- Backbone: PosFormer
- Dataset: CROHME only
- Train split: `train`
- Evaluation splits: `2014`, `2016`, `2019`
- Main metric: ExpRate on CROHME 2014/2016/2019
- Auxiliary experiments: masked-token, symbol-count, tree/structure, error-weighted loss

## Directory Layout

```text
configs/        experiment configs
data/           local CROHME data, ignored by Git
checkpoints/    local model checkpoints, ignored by Git
src/            project source code
scripts/        setup, train, eval, logging scripts
runs/           local training/eval runs, ignored by Git
outputs/        generated predictions, ignored by Git
results/        final metric tables, ignored by Git
docs/           project notes and protocols
```

## Prepare Local Data

From the Windows machine where the current PosFormer data exists:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/prepare_local_data.ps1
```

Expected local data:

```text
data/CROHME/train
data/CROHME/2014
data/CROHME/2016
data/CROHME/2019
```

Expected baseline checkpoint:

```text
checkpoints/posformer_baseline/best.ckpt
```

## GPU Workflow

1. Zip/upload this repo to the rented GPU machine.
2. Upload `data/CROHME` and `checkpoints/posformer_baseline/best.ckpt`.
3. Install dependencies for PosFormer.
4. Run baseline eval for CROHME 2014/2016/2019.
5. Train one improvement at a time and log results to W&B.

Detailed commands:

```text
docs/TRAINING_QUICKSTART.md
```

Architecture notebook:

```text
notebooks/model_architectures.ipynb
```

Copied baseline source:

```text
third_party/PosFormer
```

## Planned Runs

```text
00_baseline_posformer
01_masked_token
02_symbol_count
03_tree_aux
04_error_weighted
05_full_mum_posformer
```

## Main Metrics

- ExpRate on CROHME 2014
- ExpRate on CROHME 2016
- ExpRate on CROHME 2019
- Average ExpRate
- `<=1`, `<=2`, `<=3` error rates
- Latency and memory on the same GPU
