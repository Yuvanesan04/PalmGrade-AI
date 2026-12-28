# Two-stage technical report update

## Method

A MobileNetV2 ImageNet backbone and sigmoid head validate oil palm bunches before the unchanged ResNet50 grades ripeness. Both dashboards use the same gate for uploads, camera captures and examples. The grader abstains below the pre-existing 0.60 low-confidence cutoff. Missing or invalid validator artifacts prevent grading.

The original three models, original split and v1.0.0 weights remain preserved. The original ResNet50 accuracy of 88.43% is the recorded single-stage result.

## Data

| Partition | Valid | Invalid |
|---|---:|---:|
| train | 3311 | 1606 |
| validation | 712 | 365 |
| test | 709 | 380 |

The valid collection uses the original fixed split plus three Commons training images and one Commons validation image. The primary test uses the original palm test images and Open Images negatives. The separate Commons test contains five valid bunch images and one plantation image. See [methodology](validator.md) and the [manifest](../manifests/validator_v2.csv) for provenance and grouping.

## Training and export

Training ran on NVIDIA GeForce RTX 3050 Laptop GPU with TensorFlow 2.10.1, batch size 24 and seed 42. The selected stage was fine. Validation loss was 0.001050.
The threshold 0.719859 was selected using validation only, maximising valid recall under a 5% empirical false-acceptance limit. Validation FAR was 0.00% and valid recall was 100.00%.
ONNX parity on 96 validation images gave maximum absolute error 5.72e-06 and 100% decision agreement.

![Training curves](../results/validator_v1/training_curves.png)

## Primary held-out results

Binary accuracy 99.91%, precision 99.86%, recall 100.00%, F1 99.93%. FAR 0.26%, FRR 0.00%.
The confusion matrix in actual-row and predicted-column order [invalid, valid] is [[379, 1], [0, 709]].

![Validator confusion matrix](../results/validator_v1/confusion.png)

Two-stage accuracy was 91.18% on 1089 mixed images. Valid-fruit grading accuracy including validator and grade-confidence abstentions was 86.60% on 709 images. The mixed accuracy depends on the chosen class mixture. The original 88.43% single-stage result remains separately recorded. One near-tied original grade changed in this CPU re-evaluation.

| Category | Test images | Accepted |
|---|---:|---:|
| animals | 55 | 0 |
| artwork | 38 | 0 |
| buildings | 55 | 0 |
| documents | 32 | 0 |
| oil_palm | 709 | 709 |
| other_fruit | 55 | 1 |
| people | 55 | 0 |
| similar_fruit | 35 | 0 |
| vehicles | 55 | 0 |

| Ripeness | Test images | Rejected | Correct grade |
|---|---:|---:|---:|
| Immature | 114 | 6 | 98 |
| Partially Ripe | 211 | 14 | 165 |
| Fully Ripe | 223 | 3 | 206 |
| Overripe | 100 | 4 | 88 |
| Decayed | 61 | 3 | 57 |

## Independent challenge

The separately sourced Commons test accepted 2 of 5 valid images and rejected 1 of 1 invalid image. Valid recall was 40% and FRR was 60%. No verified ripeness labels were available for this challenge.
This is a very small convenience sample, including related photographers and on-tree views. The result shows that the primary test does not establish reliable acceptance on new sources. Most valid training images came from the original collection. Source shortcuts and unseen farms remain important risks. More independently collected bunch images and hard negatives are needed before operational use.

## Evidence

The [metrics](../results/validator_v1/metrics.json), [per-image predictions](../results/validator_v1/predictions.csv), [external results](../results/validator_v1/external.json), [training history](../results/validator_v1/history.csv) and [calibration](../results/validator_v1/calibration.json) contain the recorded measurements. The dashboards are decision-support prototypes. Human review remains necessary.
