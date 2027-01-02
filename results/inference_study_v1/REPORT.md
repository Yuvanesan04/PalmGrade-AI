# Frozen-model inference study

## Standardised GPU benchmark

Hardware reported by nvidia-smi: NVIDIA GeForce RTX 3050 Laptop GPU, 581.80, 4096 MiB. TensorFlow 2.10.1.
3 isolated processes per model, 50 warm-up calls per batch size and 100 timed calls per round. Model order was shuffled deterministically.

The same 16 validation images were resized to RGB 224×224 and kept on the GPU. Each timed call includes TensorFlow dispatch and output synchronisation with numpy(), using tf.function, float32 tensors, TF32 enabled, inference mode and no XLA. Image decoding and host-to-device input transfer are excluded. The model's own preprocessing is included. Batch 16 throughput is 16 divided by mean batch time. Timings are wall-clock measurements and can vary with GPU temperature and other system activity.

| Model | Parameters | Weight tensors MiB | Inference H5 MiB | Batch 1 mean ms | Batch 1 median ms | Batch 1 p95 ms | Batch 16 median ms | Batch 16 p95 ms | Batch 16 images/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| resnet50 | 23,597,957 | 90.02 | 90.33 | 13.00 | 9.37 | 26.00 | 51.91 | 57.30 | 303.52 |
| mobilenetv2 | 2,264,389 | 8.64 | 8.93 | 8.68 | 3.92 | 38.60 | 20.15 | 47.36 | 688.80 |
| efficientnetb0 | 4,055,976 | 15.47 | 15.84 | 5.75 | 5.31 | 7.41 | 32.59 | 33.10 | 490.27 |

| Model | Batch 1 mean by round, ms | Batch 16 mean by round, ms |
|---|---|---|
| resnet50 | 20.37, 9.58, 9.04 | 54.27, 51.92, 51.96 |
| mobilenetv2 | 18.88, 3.12, 4.05 | 29.60, 20.06, 20.03 |
| efficientnetb0 | 5.25, 5.89, 6.12 | 32.61, 32.57, 32.72 |

H5 sizes are newly serialised full inference models with optimizer state excluded. Weight tensor bytes count trainable and non-trainable tensors. These are disk sizes, not peak GPU memory. The temporary H5 files were reloaded and compared on one validation image.

| Model | Original checkpoint SHA-256 | Reload max absolute error |
|---|---|---:|
| resnet50 | `8966b03b26f6a4524bc5b74642f991b5ddbb777fd75b4ad5539ae821008f3b75` | 0 |
| mobilenetv2 | `ec1174fe51c08067097bb684057fddfb1aae8871a5f4fcfc059fc8582cbfe83e` | 0 |
| efficientnetb0 | `33828c3fd50190135b89d81ba512d1c8b87f8e20fcf648a1748a87435040f105` | 0 |

Raw per-call timings and round means are in the round JSON files and summary.json.

## Independent image study

90 images from 90 credited author groups. Sources and licences for every image are in image_manifest.csv. Images were selected by visual review before scoring. The binary positive label means a visible oil palm fruit bunch. iNaturalist observations are research-grade Elaeis guineensis; Commons identification follows the source description and visual review. Open Images negatives were manually screened for their displayed category.
The SHA-256 and 64-bit dHash audit compared against 7,089 prior images and within this study. At distance ≤ 4, it found 0 candidate matches. Hash screening cannot exclude all near-duplicates or shared scenes.

| Source | Images |
|---|---:|
| Open Images | 77 |
| Wikimedia Commons | 5 |
| iNaturalist | 8 |

The frozen validator threshold was 0.719858766. The grader confidence cutoff remained 0.60. No threshold or checkpoint was selected using these images.

| Actual / predicted | Invalid | Valid |
|---|---:|---:|
| Invalid | 77 | 0 |
| Valid | 1 | 12 |

| Accuracy | Precision | Recall | F1 | False acceptance | False rejection |
|---:|---:|---:|---:|---:|---:|
| 98.89% | 100.00% | 92.31% | 96.00% | 0.00% | 7.69% |

Wilson 95% intervals are 0.00%–4.75% for false acceptance and 1.37%–33.31% for false rejection. These image-level intervals do not account for correlated scenes or author groups.

| Category | Images | Accepted | Acceptance |
|---|---:|---:|---:|
| animals | 12 | 0 | 0.00% |
| artwork | 9 | 0 | 0.00% |
| buildings | 6 | 0 | 0.00% |
| colorful_photos | 12 | 0 | 0.00% |
| documents | 7 | 0 | 0.00% |
| oil_palm_bunch | 13 | 12 | 92.31% |
| other_fruit | 10 | 0 | 0.00% |
| people | 9 | 0 | 0.00% |
| vehicles | 12 | 0 | 0.00% |

| Grader | Valid grades issued | Invalid grades issued |
|---|---:|---:|
| resnet50 | 12 | 0 |
| mobilenetv2 | 12 | 0 |
| efficientnetb0 | 11 | 0 |

Per-image validator scores, decisions, grader confidence and issued grades are in independent_predictions.csv. Rejected images never reach the graders. A blank grade after acceptance denotes grader abstention. Ripeness ground truth was not independently verified, so grade accuracy and complete end-to-end grade accuracy cannot be calculated from this study. The sample is a convenience sample and contains few genuine bunch photographs. All positives came from iNaturalist and Wikimedia Commons, and all negatives came from Open Images. Source is therefore confounded with the label, and source shortcuts cannot be ruled out.

Positive scenes harvested 5, on_tree 8. Rejected positives commons_3799202 (score 0.428165). See the evidence contact sheets for images and predicted outputs, with credits and licences in image_manifest.csv.

The original 88.43% is ResNet50's five-class accuracy on the original fixed test split, recorded in results/test_summary.json. It remains a separate result and is not the binary study accuracy.

## Reproduction and evidence

Use the existing GPU TensorFlow environment and original local checkpoints and datasets. Run the following from the repository root. Choose a fresh output directory for a repeat benchmark or evaluation to preserve evidence.

```powershell
python scripts/restore_study_images.py
python scripts/audit_study_duplicates.py
python scripts/benchmark_inference.py --out results/inference_study_repeat
python scripts/evaluate_independent_study.py --study results/inference_study_repeat
```

For a repeat evaluation, first copy image_manifest.csv and its images directory into the new output directory. The duplicate audit and report scripts accept --study. The source images are resized and JPEG-encoded as documented in restore_study_images.py. Each image retains its listed licence and attribution. Source links and licence URLs are recorded in the manifest.
