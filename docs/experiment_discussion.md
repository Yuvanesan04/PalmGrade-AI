# Experimental discussion

## Selection and efficiency

ResNet50 was selected on validation macro F1 (0.902). MobileNetV2 and EfficientNetB0 achieved 0.845 and 0.849. Selection occurred before the test evaluation. On the shared test split, accuracies were 88.43%, 81.81% and 82.23%, respectively.

ResNet50 has 23.60 million parameters, compared with 2.26 million for MobileNetV2 and 4.06 million for EfficientNetB0. The saved training checkpoints were 221.6, 22.6 and 39.3 MiB. These files include optimizer state. The deployment export omits it.

The warmed single-image TensorFlow call averaged 52.8 ms, 66.0 ms and 114.6 ms on the RTX 3050 Laptop GPU. Each measurement used 10 warm-up calls and 50 timed calls with output transfer. Decoding was excluded. These timings reflect the local eager execution environment and do not establish a universal speed ranking.

## Error analysis

ResNet50 made 82 test errors, 61 between neighbouring ordinal classes. Partially Ripe recall was 0.810, the lowest of its five classes. It classified 32 Partially Ripe images as Fully Ripe. MobileNetV2 and EfficientNetB0 also struggled with Partially Ripe, with recall of 0.664 and 0.673. Visual similarity between stages is a plausible explanation that merits review of the example figures.

The dataset contains 411 Decayed images and 1,489 Fully Ripe images. Macro metrics give each class equal weight. The Decayed test recall for all three models exceeded 0.93, so class frequency alone does not explain the observed errors.

## Training behaviour

ResNet50 reached its lowest validation loss at fine-tuning epoch 8 (0.382). By epoch 15, training accuracy rose to 0.987 while validation loss increased to 0.558. MobileNetV2 also reached its lowest validation loss at fine-tuning epoch 8 (0.467), with loss rising to 0.675 by epoch 15. These patterns suggest overfitting late in training. Checkpointing retained the best validation-loss stage.

EfficientNetB0 reached its lowest validation loss at the final fine-tuning epoch (0.454). Its training accuracy was 0.932 and validation accuracy 0.828 at that epoch. The gap warrants monitoring with additional validation experiments.

## Reproducibility and limitations

All runs used seed 42, batch size 16, five head epochs, up to fifteen fine-tuning epochs and the same manifests. The first MobileNetV2 attempt encountered a native TensorFlow crash. The completed retry and EfficientNetB0 run used limited input threads and disabled cuDNN autotuning. The common inference benchmark used the same environment for all models.

The inferred similarity groups lack verified fruit IDs. Residual leakage could inflate performance. An independently collected dataset with bunch and session identifiers would strengthen the evaluation. The dashboard supports human grading and needs field validation before operational use.
