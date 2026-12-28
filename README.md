# PalmGrade AI

PalmGrade AI classifies oil palm fruit bunch images into Immature, Partially Ripe, Fully Ripe, Overripe and Decayed. It is an agricultural grading decision-support prototype for IMJ41203 Artificial Intelligence.

## Project

- `src/palmgrade/` contains input pipelines, transfer learning models and artifact loading.
- `scripts/` contains split preparation, training, evaluation, export and report tools.
- `manifests/` records the versioned data split and similarity evidence.
- `results/` contains validation selection, test metrics, predictions and figures.
- `PalmGrade_Training_Colab.ipynb` runs the experiment with a GPU and saves outputs to Drive.
- `app.py` is the Streamlit dashboard.
- `docs/` contains the technical report draft and preparation notes.

## Dataset

Download *An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading* by Imam Mustafa Kamal, Solichin Mochammad, Latifah Nurahmi, Azis Natawijaya and Muhammad Kalili from [Mendeley Data](https://data.mendeley.com/datasets/424y96m6sw/1). DOI 10.17632/424y96m6sw.1. Licence CC BY 4.0.

Extract the dataset into `Dataset/Images/<class>/` and `Dataset/Train_val_test_split/`. Dataset files are excluded from Git. The manifest contains inferred similarity groups. Verified fruit identifiers were unavailable, so residual overlap is possible.

## Run locally

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_experiment.py
python scripts/report.py
streamlit run app.py
```

The experiment uses five head epochs and up to fifteen fine-tuning epochs per backbone, batch size 16, seed 42 and early stopping patience 10. The shared budget fits the local 4 GB GPU. Training defaults to ImageNet weights and requires Internet access for the first download. Use a GPU for practical training time. The run selects the model on validation macro F1, then evaluates all three models on the fixed test partition.

The input pipeline emits RGB float32 values in [0, 255]. ResNet50 and MobileNetV2 apply their respective preprocessing inside the model. EfficientNetB0 includes its own rescaling. Training augmentation uses modest geometric changes. No colour augmentation is applied.

Use a new output directory for a new experiment. Preserve the recorded test results and avoid tuning against the test set. The supplied `runs/` weights are distributed separately from Git.

## Dashboard

The dashboard loads the validation-selected model from `runs/<selected>/best.h5`. Alternatively, `model_manifest.json` points to a checksum-pinned release artifact that is downloaded on first use. The app displays genuine model probabilities and warmed inference time. It accepts JPEG and PNG uploads or a camera capture. Confidence scores may be poorly calibrated.

For Streamlit Community Cloud, connect this repository, choose `app.py`, and use Python 3.11. The selected model release and `model_manifest.json` must be available. The app requires outbound HTTPS access for its initial model download.

## Reproduction and deployment

Regenerate the split only when needed and review `docs/phase_2_preparation.md`. Use `requirements-prep.txt` and `python scripts/prepare_splits.py --dataset Dataset --out manifests --seed 42`. The checked-in manifest is the experiment reference.

To export a newly selected model, run `python scripts/export_model.py --release-base https://github.com/OWNER/REPO/releases/download/VERSION`. Upload the generated H5 file to that release and commit the generated manifest. The export and result files must refer to the same experiment. See the Colab notebook for Drive integration.

## Academic integrity

AI assistance supported implementation, auditing, automation and report drafting. Review the code and independently verify the findings before submission. Acknowledge external resources and assistance according to course requirements.

## Public browser deployment

A second dashboard in `docs/` runs the selected model locally in the browser using ONNX Runtime Web. GitHub Pages serves the static files. Image data stays in the browser. Camera access requires HTTPS and user permission.

The public dashboard includes five clickable dataset-example crops, labelled with their source labels, and a synthetic non-fruit document. Clicking an example executes the same inference path as an uploaded image. Source attribution and crop details are in `docs/samples/README.md`.

A browser-side heuristic input check rejects very small, nearly monochrome/document-like, largely transparent and nearly uniform images before the five-class model runs. The dashboard withholds a grade when the maximum softmax score is below 0.60. This is not a validated out-of-distribution detector and may accept other unrelated colour photos or reject legitimate photos. The original held-out model metrics are unchanged and do not measure screening performance. Run `node tests/test_web_guard.js` to check the deterministic browser guard logic. The local Streamlit app remains the original five-class inference implementation.

To regenerate the browser artifact after model selection, install `tf2onnx==1.16.1` and `onnxruntime==1.18.1` in a compatible TensorFlow 2.15 environment, then run `python scripts/export_web.py`. The script checks ONNX output against TensorFlow on a validation image. Serve `docs/` with `python -m http.server --directory docs` for local testing. The Streamlit dashboard remains available through `streamlit run app.py`.

## Published dashboard and weights

The public [PalmGrade AI dashboard](https://yuvanesan04.github.io/PalmGrade-AI/) runs the selected ResNet50 model in the browser. The Streamlit implementation remains available locally or for Streamlit Community Cloud deployment.

Download the trained models from the [v1.0.0 release](https://github.com/Yuvanesan04/PalmGrade-AI/releases/tag/v1.0.0).

- [ResNet50](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-resnet50.h5)
- [MobileNetV2](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-mobilenetv2.h5)
- [EfficientNetB0](https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/v1.0.0/palmgrade-efficientnetb0.h5)

The ResNet50 release file omits optimizer state. The other two files contain the best training checkpoints. The dashboard verifies the ResNet50 artifact against `model_manifest.json`.

To rebuild the report draft, install `reportlab` and run `python scripts/build_report.py`. Review the report and add your name and matric number before submission.

## Recorded training settings

The completed ResNet50 run used TensorFlow input autotuning. MobileNetV2 and EfficientNetB0 used a bounded input thread pool and `TF_CUDNN_USE_AUTOTUNE=0` after a native TensorFlow crash. The batch size, epochs, learning rates and split remained the same. Set `--input-autotune` on `scripts/train.py` to reproduce the ResNet50 input setting. For the other models, set the environment variable before training.

To use downloaded checkpoints locally, place each file at `runs/<model>/best.h5`. Streamlit can also download the selected checkpoint automatically through the checksum-pinned release manifest.
