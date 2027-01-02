# PalmGrade AI optimisation v2 study

Experimental branch only. No public dashboard, original model or split was replaced.

## Protocol

Warm-started fine-tuning uses training images only. Selection and early stopping use the selection subset of the fixed validation split. Temperature and the entropy cutoff use the separate calibration subset. The audit subset and fixed test split are evaluated after the selection lock. Original checkpoints had already seen the full historical validation split. The new validation roles therefore do not undo that exposure.

Locked method **equal**, temperature 1.1218, entropy cutoff 0.7849.

| Architecture | Chosen checkpoint |
|---|---|
| resnet50 | contrast |
| mobilenetv2 | combined_mobilenetv2 |
| efficientnetb0 | combined_efficientnetb0 |

## Controlled trials

| Trial | Epochs | Best epoch | Selection accuracy | Selection macro F1 |
|---|---:|---:|---:|---:|
| blur | 4 | 2 | 92.80% | 93.86% |
| brightness | 3 | 1 | 93.22% | 94.14% |
| class_weight | 4 | 3 | 94.07% | 94.72% |
| combined_efficientnetb0 | 4 | 4 | 92.37% | 92.82% |
| combined_mobilenetv2 | 4 | 3 | 86.44% | 88.07% |
| combined_resnet50 | 4 | 4 | 93.22% | 94.14% |
| contrast | 4 | 2 | 94.07% | 94.90% |
| control | 4 | 2 | 92.37% | 93.44% |
| depth_01 | 4 | 2 | 93.22% | 94.01% |
| depth_05 | 4 | 2 | 91.10% | 91.26% |
| dropout_01 | 4 | 2 | 93.22% | 93.99% |
| dropout_05 | 3 | 1 | 93.22% | 93.98% |
| geometry | 4 | 2 | 92.80% | 93.23% |
| lr_high | 4 | 2 | 92.37% | 93.63% |
| lr_low | 4 | 2 | 93.64% | 94.44% |
| schedule | 4 | 4 | 93.64% | 94.45% |
| size_256 | 4 | 3 | 92.80% | 93.05% |

## Fixed test split

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal MAE | ECE | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet50 original | 88.43% | 90.56% | 89.27% | 89.74% | 0.145 | 0.062 | 0.394 |
| resnet50 selected | 88.43% | 90.50% | 90.49% | 90.31% | 0.148 | 0.056 | 0.336 |
| mobilenetv2 original | 81.81% | 88.06% | 83.71% | 85.13% | 0.219 | 0.043 | 0.516 |
| mobilenetv2 selected | 83.50% | 87.03% | 85.10% | 85.67% | 0.206 | 0.067 | 0.441 |
| efficientnetb0 original | 82.23% | 87.71% | 83.70% | 85.00% | 0.223 | 0.052 | 0.466 |
| efficientnetb0 selected | 87.17% | 88.60% | 89.17% | 88.77% | 0.165 | 0.038 | 0.347 |
| Locked equal | 90.27% | 92.25% | 91.62% | 91.79% | 0.127 | 0.045 | 0.289 |

The historical reported ResNet50 accuracy was 88.43%. The table above is the new frozen-protocol evaluation and is kept separate from that historical result.
Paired group bootstrap accuracy difference versus the historical predictions was +1.83 percentage points (95% interval -0.28 to +3.84). Macro F1 difference was +2.05 points (+0.07 to +4.04).

### Ensemble comparison

| Method | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal MAE | ECE | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| resnet50 | 88.43% | 90.50% | 90.49% | 90.31% | 0.148 | 0.056 | 0.336 |
| mobilenetv2 | 83.50% | 87.03% | 85.10% | 85.67% | 0.206 | 0.067 | 0.441 |
| efficientnetb0 | 87.17% | 88.60% | 89.17% | 88.77% | 0.165 | 0.038 | 0.347 |
| equal | 90.27% | 92.25% | 91.62% | 91.79% | 0.127 | 0.035 | 0.285 |
| weighted | 89.00% | 91.00% | 91.04% | 90.85% | 0.141 | 0.028 | 0.274 |

### Abstention and two-stage results

Grader coverage 88.29%; selective accuracy 92.97%. Coverage is measured on valid grader test images.
With the unchanged binary validator, false acceptance 0.26%, false rejection 0.00%, valid grade coverage 88.29%, correct grades per valid input 82.09%.

Locked test ECE changed from 0.035 to 0.045 after temperature scaling.

### Per-class performance of locked grader

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Immature | 98.99% | 85.96% | 92.02% | 114 |
| Partially Ripe | 87.14% | 86.73% | 86.94% | 211 |
| Fully Ripe | 88.65% | 91.03% | 89.82% | 223 |
| Overripe | 86.49% | 96.00% | 91.00% | 100 |
| Decayed | 100.00% | 98.36% | 99.17% | 61 |

Most frequent locked test confusions were Partially Ripe → Fully Ripe (18), Fully Ripe → Partially Ripe (15), Partially Ripe → Overripe (9).

## GPU inference and model size

| Architecture | Version | Parameters | Parameter MiB | H5 weights MiB | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| resnet50 | original | 23597957 | 90.02 | 90.25 | 139.08 | 387.60 |
| resnet50 | selected | 23597957 | 90.02 | 90.25 | 146.29 | 361.07 |
| mobilenetv2 | original | 2264389 | 8.64 | 8.85 | 98.69 | 314.18 |
| mobilenetv2 | selected | 2264389 | 8.64 | 8.85 | 112.95 | 415.99 |
| efficientnetb0 | original | 4055976 | 15.47 | 15.73 | 221.04 | 480.66 |
| efficientnetb0 | selected | 4055976 | 15.47 | 15.73 | 223.18 | 581.30 |

RTX 3050 Laptop GPU, batch 1, 15 warmup rounds and 100 interleaved synchronized TensorFlow calls per model. Parameter size counts inference variables only and excludes optimizer state, runtime and file overhead. H5 files contain weights only, serialized with the same Keras method.
Interleaved two-stage path median 696.68 ms, P95 1357.01 ms. This measures the validator and three graders with original and selected models resident. Predecoded tensors exclude file I/O, resizing and CPU blending.
A separate successful-path run with only selected models resident and CPU blending included measured 200.08 ms median over 30 calls.

Windows GPU scheduling and short timing runs can produce substantial jitter. These measurements are indicative and should be repeated for deployment sizing.

## ONNX parity

| Model | Graph | Max absolute error | Argmax agreement | Numerical tolerance |
|---|---|---:|---:|---|
| resnet50 | temporary | 2.02656e-06 | 100.00% | True |
| resnet50 | deployed | 2.02656e-06 | 100.00% | True |
| mobilenetv2 | temporary | 3.33786e-06 | 100.00% | True |
| efficientnetb0 | temporary | 1.43051e-06 | 100.00% | True |

Parity uses 32 selection images, TensorFlow TF32 disabled and CPU ONNX Runtime.

## Validation robustness

| Model | Condition | Accuracy | Macro F1 |
|---|---|---:|---:|
| resnet50 | dark | 91.53% | 92.81% |
| resnet50 | bright | 90.25% | 91.09% |
| resnet50 | low_contrast | 89.41% | 90.83% |
| resnet50 | blur | 86.44% | 88.00% |
| resnet50 | angle_proxy | 91.10% | 92.17% |
| resnet50 | border_proxy | 80.51% | 81.09% |
| mobilenetv2 | dark | 82.20% | 83.53% |
| mobilenetv2 | bright | 78.39% | 80.34% |
| mobilenetv2 | low_contrast | 81.78% | 83.51% |
| mobilenetv2 | blur | 81.36% | 83.19% |
| mobilenetv2 | angle_proxy | 85.17% | 86.52% |
| mobilenetv2 | border_proxy | 78.39% | 79.47% |
| efficientnetb0 | dark | 77.54% | 79.24% |
| efficientnetb0 | bright | 87.29% | 86.26% |
| efficientnetb0 | low_contrast | 82.63% | 82.13% |
| efficientnetb0 | blur | 81.78% | 82.22% |
| efficientnetb0 | angle_proxy | 86.44% | 86.16% |
| efficientnetb0 | border_proxy | 83.90% | 84.06% |

Rotation and border removal are synthetic proxies, not measurements of real camera angle or backgrounds. See diagnostics.json for per-class errors and calibration.

### Locked candidate on reserved validation audit groups

| Condition | Accuracy | Macro F1 | Coverage | Selective accuracy |
|---|---:|---:|---:|---:|
| clean | 91.60% | 93.41% | 89.92% | 94.86% |
| dark | 90.76% | 91.28% | 88.24% | 93.33% |
| bright | 93.70% | 94.38% | 85.71% | 96.08% |
| low_contrast | 91.18% | 91.61% | 89.92% | 94.86% |
| blur | 85.29% | 88.29% | 84.87% | 88.61% |
| angle_proxy | 91.18% | 92.37% | 91.18% | 92.17% |
| border_proxy | 85.71% | 87.90% | 72.27% | 90.70% |

## Independent images

90 previously curated images were evaluated after locking. They lack verified ripeness labels, so ripeness accuracy cannot be estimated.

| Category | Images | Validator accepted | Grades issued |
|---|---:|---:|---:|
| animals | 12 | 0 | 0 |
| artwork | 9 | 0 | 0 |
| buildings | 6 | 0 | 0 |
| colorful_photos | 12 | 0 | 0 |
| documents | 7 | 0 | 0 |
| oil_palm_bunch | 13 | 12 | 9 |
| other_fruit | 10 | 0 | 0 |
| people | 9 | 0 | 0 |
| vehicles | 12 | 0 | 0 |

## Limitations and recommendation

The equal-weight ensemble was selected on validation macro F1. Keep it as an experimental candidate only. The accuracy interval includes zero, and the 92% accuracy and 93% macro F1 targets were not reached. The ensemble adds latency and model memory. Short warm-start trials, one seed, historical validation exposure and a single dataset limit generalisation claims. The independent sample is small and non-random. No deployment is authorised. Compare the held-out scores and coverage above before considering a future deployment.

Figures are in figures/. Detailed metrics, confusion matrices, trial histories, checkpoint hashes and configurations are in the adjacent JSON and trial folders.
