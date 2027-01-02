# PalmGrade AI

PalmGrade AI is an agricultural decision-support prototype for classifying oil palm fresh fruit bunches into Immature, Partially Ripe, Fully Ripe, Overripe and Decayed.

**[Open the live dashboard](https://yuvanesan04.github.io/PalmGrade-AI/)** · [Benchmark and independent-image report](results/inference_study_v1/REPORT.md) · [Two-stage evaluation](docs/validator_report.md)

[Live deployment screenshots and test results](report_evidence/README.md)

### Final held-out verification

The [final report revision](report_evidence/final_revision_v1/REPORT_REVISION.md)
contains ten live dashboard screenshots from the fixed 709-image test split.
Each maturity class has one correct and one incorrect issued prediction.
All ten dashboard classes matched the historical offline predictions and
same-pixel offline ONNX inference. These selected examples illustrate behaviour
and do not estimate accuracy.

Confidence can differ across resize paths. One Decayed image was predicted
Overripe at 64.0% in the browser and 87.36% in the historical CSV. The
[preprocessing audit](report_evidence/final_revision_v1/preprocessing_audit.json)
and [same-tensor comparison](report_evidence/final_revision_v1/offline_comparison.json)
document the difference. The [browser records](report_evidence/final_revision_v1/browser_results.json)
link each test to its screenshot in the report. The [live asset audit](report_evidence/final_revision_v1/live_artifacts.json)
confirms the deployed model, validator and script match the committed files.
Mobile camera functionality is recorded as owner-reported manual verification.
No device details or camera capture evidence were supplied.

| Frozen model | Held-out sample predictions | Precision–recall |
|---|---|---|
| ResNet50 | [Sample figure](report_evidence/final_revision_v1/resnet50_sample_predictions.png) | [PR figure](report_evidence/final_revision_v1/resnet50_precision_recall.png) |
| MobileNetV2 | [Sample figure](report_evidence/final_revision_v1/mobilenetv2_sample_predictions.png) | [PR figure](report_evidence/final_revision_v1/mobilenetv2_precision_recall.png) |
| EfficientNetB0 | [Sample figure](report_evidence/final_revision_v1/efficientnetb0_sample_predictions.png) | [PR figure](report_evidence/final_revision_v1/efficientnetb0_precision_recall.png) |

The [figure manifest](report_evidence/final_revision_v1/figure_manifest.json)
records labels, scores and checksums. The original evaluation metrics, models,
thresholds and live dashboard remain unchanged.

[Final submission figures](report_evidence/final_submission/README.md) include
the original training augmentations and enlarged labels for the three frozen
prediction figures, with verification and reproduction details.

## Dashboard

The GitHub Pages dashboard uses ONNX Runtime Web to run a MobileNetV2 input validator followed by the ResNet50 ripeness grader. Upload a JPEG or PNG, capture an image with the camera, or select one of five gallery examples. Each input follows the same inference path. Rejected inputs and grades below the frozen 0.60 confidence cutoff receive no grade. The validator threshold is 0.7198587656021118.

The dark-green interface includes a rotating 3D fruit bunch, smooth scroll-linked movement, background parallax, responsive layouts and reduced-motion support. After a successful prediction, **Download Prediction Report (PDF)** creates an A4 report in the browser with the image, attribution, prediction, confidence, grader time and five class probabilities. New, cleared or rejected inputs invalidate the previous download. Images and reports are processed locally in the browser.

Camera access requires HTTPS or localhost and browser permission. The browser downloads the ONNX runtime from a CDN. The Streamlit app in `app.py` also supports uploads, camera capture and the two-stage classifier.

## Recorded results

The original fixed-split ResNet50 five-class test accuracy was **88.43%**. The two-stage held-out evaluation achieved **91.18%** across its mixed valid/invalid test set, with **86.60%** valid-fruit accuracy including rejections. These metrics use different evaluation sets and denominators.

### Optimisation V2 — experimental study

The final deployed system remains the original **MobileNetV2 input validator
followed by ResNet50**. The V2 equal-weight ensemble was evaluated separately on
the fixed 709-image grader test split after validation-only selection.

| Grader | Accuracy | Macro F1 |
|---|---:|---:|
| Original ResNet50 | 88.43% | 89.74% |
| Selected V2 ResNet50 | 88.43% | 90.31% |
| Selected V2 MobileNetV2 | 83.50% | 85.67% |
| Selected V2 EfficientNetB0 | 87.17% | 88.77% |
| V2 equal-weight ensemble | 90.27% | 91.79% |

The ensemble improved the point estimates by about 1.83 percentage points in
accuracy and 2.05 points in macro F1. The paired group-bootstrap 95% interval
for the accuracy difference was −0.28 to +3.84 points. Its entropy rule accepted
88.29% of valid test images with 92.97% selective accuracy. The 92% accuracy
and 93% macro F1 targets were not reached.

ResNet50 remains the deployment choice because the accuracy interval includes
zero, the ensemble requires three graders and additional memory and latency,
and its abstention rule reduces coverage. The established single-grader ONNX
pipeline also remains unchanged. The V2 study used short warm-started trials,
one seed and historically exposed validation data. Independent images lack
verified ripeness labels. These results support further evaluation of the
ensemble and do not establish a deployment-ready gain.

The [complete V2 report](results/optimisation_v2/REPORT.md) includes all 17
trials, metrics, calibration, robustness, timing and limitations. See
[trial configurations and histories](results/optimisation_v2/trials/),
[training graphs and confusion matrices](results/optimisation_v2/figures/),
[locked selection](results/optimisation_v2/locked_selection.json),
[final evaluation](results/optimisation_v2/final_evaluation.json),
[paired analysis](results/optimisation_v2/paired_bootstrap.json) and
[checkpoint verification](results/optimisation_v2/verification.json).
The experimental checkpoints are separate from the deployed weights.

For a fresh study run, follow the [V2 reproduction instructions](docs/optimisation-v2-reproduction.md)
with the pinned GPU environment, original checkpoints and fixed dataset.
Use fresh output and work directories to preserve the recorded results.
Training is optional for inspecting the published evidence.

### Frozen-model RTX 3050 benchmark

Three isolated runs per model used the same GPU-resident validation inputs, TensorFlow 2.10.1, 50 warm-ups and 100 timed calls per batch size per run. Times include synchronisation and model preprocessing and exclude image decoding and input transfer.

| Grader | Parameters | Inference H5 MiB | Batch 1 median ms | Batch 1 p95 ms | Batch 16 images/s |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 23,597,957 | 90.33 | 9.37 | 26.00 | 303.52 |
| MobileNetV2 | 2,264,389 | 8.93 | 3.92 | 38.60 | 688.80 |
| EfficientNetB0 | 4,055,976 | 15.84 | 5.31 | 7.41 | 490.27 |

Inference H5 files omit optimizer state. These sizes are disk sizes, and timings depend on hardware and system load. Raw timings, checkpoint hashes and reload parity results are in [the study directory](results/inference_study_v1/).

### Independent images

The frozen validator was evaluated on 90 reviewed images from Open Images, iNaturalist and Wikimedia Commons. It rejected 77/77 negatives and accepted 12/13 genuine bunch images. Binary accuracy was 98.89%, precision 100.00%, recall 92.31% and F1 96.00%. False acceptance was 0/77 and false rejection 1/13. These observations do not establish perfect rejection.

The study is small and uses a convenience sample. Positive and negative images come from different sources, so source shortcuts remain possible. Independent ripeness labels were not verified, and independent grade accuracy cannot be calculated. The earlier Commons challenge accepted only 2/5 valid bunch images. See [per-image predictions](results/inference_study_v1/independent_predictions.csv), [licences and credits](results/inference_study_v1/DATA_LICENSES.md), [image manifest](results/inference_study_v1/image_manifest.csv), [verification](results/inference_study_v1/verification.json) and [contact sheets](results/inference_study_v1/evidence/).

## Run locally

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m http.server 8765 --directory docs
```

Open `http://127.0.0.1:8765/`. To run the Streamlit app instead, use `streamlit run app.py`. Streamlit downloads checksum-pinned release artifacts on first use if local checkpoints are absent.

## Models and data

The original trained weights remain available in [v1.0.0](https://github.com/Yuvanesan04/PalmGrade-AI/releases/tag/v1.0.0) for [ResNet50](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-resnet50.h5), [MobileNetV2](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-mobilenetv2.h5) and [EfficientNetB0](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-efficientnetb0.h5). The [validator](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.1.0/palmgrade-validator-mobilenetv2.h5) is pinned in `validator_manifest.json`. Place local checkpoints at `runs/<model>/best.h5` and the validator at `runs/validator_v1/best.h5`.

The original dataset is [An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading](https://data.mendeley.com/datasets/424y96m6sw/1) by Imam Mustafa Kamal, Solichin Mochammad, Latifah Nurahmi, Azis Natawijaya and Muhammad Kalili, CC BY 4.0. Extract it under `Dataset/`. The versioned split is in `manifests/split_v1.csv`. Similarity-based grouping cannot establish verified fruit identity. Gallery crops are documented in [their attribution](docs/samples/README.md).

## Verification and reproduction

```bash
python -m unittest discover -s tests -v
node --test tests/test_prediction_report.js tests/test_web_guard.js
python scripts/verify_inference_study.py
```

Study verification requires the original local checkpoints. For a fresh benchmark use the recorded TensorFlow 2.10.1 GPU environment on Windows with Python 3.10, CUDA 11.2 and cuDNN 8.1, the original dataset and the frozen checkpoints. Keep recorded results intact by using new directories.

```powershell
python scripts/restore_study_images.py
python scripts/audit_study_duplicates.py
python scripts/benchmark_inference.py --out results/inference_study_repeat
Copy-Item results/inference_study_v1/image_manifest.csv results/inference_study_repeat/
Copy-Item results/inference_study_v1/images results/inference_study_repeat/ -Recurse
python scripts/evaluate_independent_study.py --study results/inference_study_repeat
python scripts/audit_study_duplicates.py --study results/inference_study_repeat
python scripts/report_inference_study.py --study results/inference_study_repeat
```

The study uses frozen weights and thresholds. The duplicate audit cannot exclude all shared scenes. For training and ONNX export methodology see [validator documentation](docs/validator.md) and [split preparation](docs/phase_2_preparation.md). Training is not required to run the dashboard or reproduce the benchmark.

## Limitations and acknowledgements

The validator can accept unrelated images and reject genuine bunches. Confidence is a model score and may be poorly calibrated. Lighting, background and unseen farms affect results. A photograph cannot establish internal fruit quality. Use human review for uncertain grades and before operational decisions.

This project was developed for UniMAP IMJ41203 Artificial Intelligence. Dataset and independent-image creators are credited in the linked manifests. AI assistance supported implementation, auditing, automation and report drafting. Review the code and findings and acknowledge assistance according to course requirements. Individual assessment documents are kept outside this public repository.
