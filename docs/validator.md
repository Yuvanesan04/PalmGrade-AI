# Two-stage validation

PalmGrade first estimates whether an image contains an oil palm fruit bunch. The ResNet50 grader runs only when the validator score meets the frozen threshold. A rejected image or unavailable validator produces no grade. The grader also abstains below its pre-existing 0.60 low-confidence cutoff. This cutoff is a heuristic and was not selected using the held-out test. Both dashboards use the same gate for uploads, camera captures and examples.

## Data and provenance

The original five-class split, three checkpoints and v1.0.0 release remain unchanged. The original dataset is [Kamal et al., Mendeley Data](https://data.mendeley.com/datasets/424y96m6sw/1), CC BY 4.0. The original group IDs are inferred from image similarity and do not establish verified fruit identities.

Negative examples come from [Open Images V6](https://storage.googleapis.com/openimages/web/download.html). Its validation and test images were resplit for this experiment by photographer, using a deterministic hash. These results are not official Open Images benchmark results. Image-level titles, authors, source pages and CC BY 2.0 license links are recorded in [attribution](../manifests/openimages_attribution_v1.csv). Google notes that image licenses should be verified individually. The source links are retained for that purpose. Annotations are CC BY 4.0.

Categories cover people, vehicles, documents and books, other fruit, animals, buildings, artwork and visually similar fruit. A small manually reviewed set of palm foliage images without visible bunches supplies additional hard negatives. The review decisions are recorded in the manifest. Category labels are image-level labels and may contain other objects.

[Wikimedia Commons](../manifests/validator_commons_v1.csv) provides a small independently sourced bunch sample and one plantation image without a bunch. Its per-image author, license, source, modifications and split are recorded. Authors are separated across these partitions. Commons images are resized and JPEG-encoded for this experiment. The CC BY-SA images retain their respective licenses. The external test sample is a convenience sample and has no verified ripeness labels.

[The final manifest](../manifests/validator_v2.csv) records every training, validation and primary test image. Exact hashes and a 64-bit difference hash were used to remove duplicates within the combined data. The difference hash can miss transformed duplicates and can remove distinct similar images. The original fixed palm partitions are preserved. Both classes are resized to 224 × 224 and receive the same training colour augmentation. Most positives still come from one collection and most negatives from Open Images. Source and resolution shortcuts can therefore remain. The small independent challenge cannot establish generalisation to new farms.

## Reproduce

Install the preparation dependencies with Pillow and optional truststore for Windows certificate stores. Place the original dataset under `Dataset/Images` as described in the README. The scripts download source images into the ignored `validator_data/` directory.

```bash
python -m pip install "Pillow>=10,<12" truststore
python scripts/prepare_validator.py
python scripts/download_external_challenge.py
python scripts/prepare_validator_supplement.py --build
python scripts/add_commons_validator.py
python scripts/build_attribution.py
```

The checked-in manifests are the experiment reference. Downloads can change or become unavailable. Preserve the manifests and review decisions when reproducing the experiment.

For native Windows GPU training use Python 3.10, TensorFlow 2.10, CUDA 11.2 and cuDNN 8.1. Install `requirements-validator-train.txt` in a separate environment. The training script requires a GPU unless `--allow-cpu` is explicitly supplied. Set `TF_CUDNN_USE_AUTOTUNE=0` if required by the local GPU environment.

```bash
python scripts/train_validator.py
python scripts/calibrate_validator.py
```

Training uses ImageNet MobileNetV2, a sigmoid head, class weights, five head epochs and up to twelve fine-tuning epochs with early stopping. The checkpoint is selected by validation loss. Calibration maximises validation recall subject to an empirical false-acceptance rate of at most 5%. Ties prefer lower false acceptance and then a lower midpoint threshold. Neither step uses test data.

Use a compatible TensorFlow 2.15 environment with `requirements-web-export.txt` for export and evaluation.

```bash
python scripts/export_validator.py
python scripts/evaluate_pipeline.py
python scripts/evaluate_external.py
python scripts/plot_validator.py
```

The evaluation scripts refuse to overwrite recorded results. The primary test combines the fixed original palm test split with author-separated Open Images negatives. False acceptance is accepted invalid images divided by all invalid images. False rejection is rejected valid images divided by all valid images. End-to-end accuracy counts rejected valid images as errors and rejected invalid images as correct. Grade-confidence abstentions are included alongside validator rejections. Its value depends on the test mixture. The separate Commons challenge measures acceptance and records any grade predictions without estimating grade accuracy.

## Limitations

The validator can accept unrelated inputs and reject genuine bunches. Its score is not a calibrated probability of belonging to the training distribution. Small categories, source imbalance, inferred groups and a small external challenge limit conclusions. Human review remains necessary.
