# Final submission figure evidence

## Training augmentation

[Training augmentation comparison](training_augmentation_comparison.png) shows one fixed training image from each maturity class, its individual transformations and the combined sequence. The original column is the decoded RGB image resized to 224 × 224 with antialiasing and clipped to [0, 255], as in the training input pipeline. The figure is rendered at 3200 × 3400 pixels. Enlarging the figure does not increase the source image detail.

The original settings come from [src/palmgrade/data.py](../../src/palmgrade/data.py), present since the [initial implementation](https://github.com/Yuvanesan04/PalmGrade-AI/commit/a066cdd). The recorded original runs used TensorFlow 2.10.1 and seed 42.

| Layer | Original setting | Interpretation |
| --- | --- | --- |
| RandomFlip | `horizontal`, seed 42 | Horizontal flip with probability 0.5; no vertical flip. |
| RandomRotation | `0.04`, `reflect`, seed 43 | Uniform angle from −0.04 to +0.04 turns, equivalent to −14.4° to +14.4°. Bilinear interpolation. |
| RandomZoom | `0.1`, `reflect`, seed 44 | Uniform sampling scale from 0.9 to 1.1. Width uses the same draw as height because `width_factor=None`. Bilinear interpolation. |

The layers run in flip, rotation, zoom order for training only, followed by clipping to [0, 255]. Validation and test images receive no random augmentation. The figure uses the same Keras layer implementations and parameters. Each flip draw is repeated until a flip occurs so its effect is visible. The sampled angle and zoom values are printed per row and reused in the combined example. These are reproducible illustrative draws, not saved images from a historical training epoch. No brightness, contrast or blur augmentation was used in this original pipeline.

## Frozen prediction figures

- [ResNet50](resnet50_sample_predictions_large_labels.png)
- [MobileNetV2](mobilenetv2_sample_predictions_large_labels.png)
- [EfficientNetB0](efficientnetb0_sample_predictions_large_labels.png)

These figures retain the ten examples, image order, labels and confidence values from the [previous figure manifest](../final_revision_v1/figure_manifest.json). The enlarged titles use the same one-decimal percentage display. Each model has one correct and one incorrect example for each actual class. The previous selection used the highest recorded confidence within each class and correctness group, so the examples are illustrative and cannot estimate accuracy. No new predictions were generated.

## Verification and reproduction

[Evidence manifest](evidence_manifest.json) records the training image paths and SHA-256 hashes, sampled transformation values, frozen prediction records and figure hashes. The [renderer](../../scripts/render_final_submission.py) verifies image hashes against the [fixed split](../../manifests/split_v1.csv) and checks actual labels, predicted classes and confidence against the original [ResNet50](../../results/resnet50_predictions.csv), [MobileNetV2](../../results/mobilenetv2_predictions.csv) and [EfficientNetB0](../../results/efficientnetb0_predictions.csv) prediction records before rendering.

To reproduce, obtain the [original dataset](https://data.mendeley.com/datasets/424y96m6sw/1) and extract it under `Dataset/Images/` as described in the main README. In a separate working copy, use Python 3.10 with TensorFlow 2.10.1, NumPy, Matplotlib and Pillow. Run `python scripts/render_final_submission.py`. The renderer refuses to overwrite an existing submission manifest. Use a fresh working copy with the generated `final_submission` outputs removed if rerendering. No training or model loading is performed. The original figures and evaluation results remain unchanged.

Image attribution: Imam Mustafa Kamal, Solichin Mochammad, Latifah Nurahmi, Azis Natawijaya and Muhammad Kalili, *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading*, Mendeley Data v1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images are resized or transformed for the augmentation figure and displayed with new annotations in the prediction figures.
