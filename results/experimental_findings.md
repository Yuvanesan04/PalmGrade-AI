# PalmGrade AI — Experimental findings

Review these generated findings against the recorded histories and predictions.

## Comparison

| Model | Validation macro F1 | Test accuracy | Test macro F1 | Parameters | Model MiB | Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| resnet50 | 0.902 | 0.884 | 0.897 | 23,597,957 | 221.6 | 52.8 |
| mobilenetv2 | 0.845 | 0.818 | 0.851 | 2,264,389 | 22.6 | 66.0 |
| efficientnetb0 | 0.849 | 0.822 | 0.850 | 4,055,976 | 39.3 | 114.6 |

The validation selection rule chose **resnet50** using highest macro F1, with mean latency as the tie-breaker. Test metrics were calculated after selection.

## Error and training analysis

### resnet50

- Best validation loss occurred in the fine stage, epoch 8. Training minus validation accuracy at that epoch was +0.083.
- 61 of 82 test errors were between adjacent ordinal classes.
- Quadratic weighted kappa 0.922; ordinal MAE 0.145.
- Macro precision 0.906, recall 0.893. Weighted precision 0.889, recall 0.884, F1 0.885.

### mobilenetv2

- Best validation loss occurred in the fine stage, epoch 8. Training minus validation accuracy at that epoch was +0.076.
- 103 of 129 test errors were between adjacent ordinal classes.
- Quadratic weighted kappa 0.884; ordinal MAE 0.219.
- Macro precision 0.881, recall 0.837. Weighted precision 0.836, recall 0.818, F1 0.818.

### efficientnetb0

- Best validation loss occurred in the fine stage, epoch 15. Training minus validation accuracy at that epoch was +0.104.
- 94 of 126 test errors were between adjacent ordinal classes.
- Quadratic weighted kappa 0.876; ordinal MAE 0.223.
- Macro precision 0.877, recall 0.837. Weighted precision 0.840, recall 0.822, F1 0.822.

## Interpretation and limitations

Compare training and validation curves for signs of overfitting. The accuracy gap alone does not establish overfitting. Review per-class reports and confusion matrices for minority-class errors.

The dataset has unequal class frequencies and lacks verified fruit identifiers. Similarity grouping reduces detected overlap, but residual leakage remains possible. Outdoor lighting and background variation may limit generalisation to new farms. Latency is a warmed single-image model call on the recorded hardware, excluding decoding.

Review the figures and findings independently before writing the assignment conclusion. Collect independently identified fruit samples for a stronger external evaluation.
