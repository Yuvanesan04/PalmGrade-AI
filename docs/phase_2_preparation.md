# Phase 2 — Dataset preparation

## Decisions

The original 4,728 images and supplied split lists remain unchanged. Phase 1 found visually near-identical bunch views across the supplied splits. We generated a separate version 1 manifest with seed 42 to keep detected candidate matches together.

The grouping script links exact SHA-256 duplicates, all image pairs with 64-bit difference-hash distance at most 5, and consecutive numbered images within a class with at least 15 SIFT homography inliers. SIFT uses a 0.75 descriptor ratio test and RANSAC with a 4-pixel threshold. Connected components become inferred groups. The script then uses deterministic greedy assignment across 40 seeded orders to approximate 70/15/15 class proportions.

This yields 4,207 groups, including 3,813 singletons, with a largest group of 6. The evidence comprises 1 exact-hash edge, 13 difference-hash edges and 521 adjacent SIFT edges. An edge may overlap another edge. No inferred group contains multiple classes.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Immature | 530 | 114 | 114 |
| Partially Ripe | 983 | 211 | 211 |
| Fully Ripe | 1,042 | 224 | 223 |
| Overripe | 465 | 100 | 100 |
| Decayed | 288 | 62 | 61 |
| Total | 3,308 | 711 | 709 |

The new split reassigns images from the original partitions. Of the 718 original test images, 497 are now in training, 117 in validation and 104 in the new test set. No model has been trained or evaluated. Use the new test partition only for final model evaluation after reviewing and freezing the manifest.

## Limitations

The dataset supplies no verified fruit or capture-session identifiers. Similarity groups are estimates. The method may miss nonadjacent views or group unrelated images with similar backgrounds. A large number of singleton groups does not establish fruit-level independence. Review the evidence and seek source capture IDs or an independently collected holdout where feasible. The current manifest guarantees separation of detected groups and exact file hashes.

## Preprocessing

The pipeline decodes JPEG images as RGB, resizes to 224 × 224 with antialiasing and clips floating-point interpolation overshoot to the range 0–255. Labels are integer indices in ripeness order. Training uses seeded horizontal flips, small rotations and zoom. Validation and test use deterministic resizing without augmentation. Colour augmentation is omitted because colour carries ripeness information.

The pipeline preserves RGB values in 0–255. Apply the appropriate backbone preprocessing once in the model during Phase 3. ResNet50 requires its application preprocessing, MobileNetV2 requires its application preprocessing, and Keras EfficientNetB0 includes input rescaling.

The training class distribution is moderately imbalanced. The optional balanced_class_weights function computes inverse-frequency weights using training labels only. Start with unweighted loss and use validation results to determine whether weighting improves minority-class recall and macro F1.

## Verification

The tests check class coverage, all image SHA-256 hashes, group and exact-hash separation, candidate-edge separation, training weight calculation and TensorFlow pipeline shapes, range and deterministic validation output. The TensorFlow test was run with TensorFlow CPU 2.15.1 on Windows.

## Review before training

Inspect `group_edges_v1.csv`, especially candidate pairs from different original splits. Check whether additional views belong to the same bunch. If changes are needed, record the reason, create a new manifest version and rerun the checks. Keep future tuning on validation data.

## Verification results

All five unit and integration tests passed using TensorFlow CPU 2.15.1. The initial pipeline test detected a small resize overshoot, which was corrected by clipping to 0–255. A second complete split-generation run with seed 42 produced byte-identical split, edge and summary files on the same machine. Cross-platform numerical reproducibility should be checked separately.

The frozen candidate manifest SHA-256 is 562D97D514E23E13A8FABAB4DE4DC10A6343E194F1FBCACD670BD66341B34AC7.
