# Experiment Protocol

## Dataset

Use CROHME only:

- Train: `data/CROHME/train`
- Eval: `data/CROHME/2014`
- Eval: `data/CROHME/2016`
- Eval: `data/CROHME/2019`

All variants must use the same preprocessing, vocab, and decoding settings as
the baseline unless the experiment explicitly changes one of them.

## Main Comparison

```text
00_baseline_posformer
01_masked_token
02_symbol_count
03_tree_aux
04_error_weighted
05_full_mum_posformer
```

## Metrics

Accuracy:

- CROHME14 ExpRate
- CROHME16 ExpRate
- CROHME19 ExpRate
- Average ExpRate
- `<=1`, `<=2`, `<=3`

Efficiency:

- Latency in ms/image
- Throughput in images/second
- GPU memory
- Parameters
- Model size

Auxiliary:

- Masked-token accuracy
- Symbol-count MAE
- Symbol-count exact match
- Tree/structure score

## Fairness Rule

Latency, throughput, and GPU memory must be measured on the same GPU with the
same batch size and precision.

ExpRate can be measured on any GPU if the checkpoint, data, preprocessing, and
decoding settings are identical.
