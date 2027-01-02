# PalmGrade AI · Final report revision

## Live held-out verification

The [deployed dashboard](https://yuvanesan04.github.io/PalmGrade-AI/) was tested in a headless Microsoft Edge browser at 1440 × 1000. Ten images were uploaded from the fixed 709-image test split. Each class has one correct and one incorrect issued prediction. Examples were selected by descending recorded confidence within each class and correctness group. This illustrative sample does not estimate accuracy. No model or threshold was changed.

| Dataset label | Dashboard | Confidence | Offline recorded | Offline confidence | Time | Screenshot |
|---|---|---:|---|---:|---:|---|
| Immature | Immature | 100.0% | Immature | 100.00% | 456.0 ms | [View](0_correct.png) |
| Immature | Fully Ripe | 100.0% | Fully Ripe | 99.95% | 413.3 ms | [View](0_incorrect.png) |
| Partially Ripe | Partially Ripe | 100.0% | Partially Ripe | 100.00% | 502.9 ms | [View](1_correct.png) |
| Partially Ripe | Fully Ripe | 100.0% | Fully Ripe | 99.99% | 471.7 ms | [View](1_incorrect.png) |
| Fully Ripe | Fully Ripe | 100.0% | Fully Ripe | 100.00% | 459.0 ms | [View](2_correct.png) |
| Fully Ripe | Partially Ripe | 100.0% | Partially Ripe | 100.00% | 538.6 ms | [View](2_incorrect.png) |
| Overripe | Overripe | 100.0% | Overripe | 100.00% | 546.0 ms | [View](3_correct.png) |
| Overripe | Partially Ripe | 100.0% | Partially Ripe | 100.00% | 565.5 ms | [View](3_incorrect.png) |
| Decayed | Decayed | 100.0% | Decayed | 100.00% | 493.8 ms | [View](4_correct.png) |
| Decayed | Overripe | 64.0% | Overripe | 87.36% | 513.7 ms | [View](4_incorrect.png) |

All 10 dashboard classes matched the historical offline classes. All 10 also matched offline ONNX inference on the same browser-resized pixels. The largest difference from the displayed rounded probabilities was 0.000489 on the 0–1 scale. Maximum TensorFlow versus ONNX grader error on those pixels was 7.15e-07. The validator accepted all ten and its TensorFlow/ONNX agreement passed the recorded tolerance. These examples do not measure validator recall.

The historical CSV used TensorFlow JPEG decoding and antialiased resizing. Maximum historical-versus-browser probability difference was 0.2331. Replaying the two resize paths on the same TensorFlow model produced a maximum difference of 0.2339. The Decayed example predicted Overripe was 64.0% in the browser and 87.36% in the recorded CSV. Resizing can materially affect confidence even when the class agrees.

The live model, validator and dashboard script matched the committed Git blobs by SHA-256. See [live asset audit](live_artifacts.json), [browser results](browser_results.json), [same-tensor comparison](offline_comparison.json) and [resize audit](preprocessing_audit.json).

## Revised figures

Each sample figure contains one correct and one incorrect historical prediction per actual class where available. Precision–recall curves and AP use all 709 recorded test predictions per model. The script verifies accuracy and AP against the original summary. Original figures and metrics remain unchanged.

| Model | Sample predictions | Precision–recall |
|---|---|---|
| resnet50 | [Figure](resnet50_sample_predictions.png) | [Figure](resnet50_precision_recall.png) |
| mobilenetv2 | [Figure](mobilenetv2_sample_predictions.png) | [Figure](mobilenetv2_precision_recall.png) |
| efficientnetb0 | [Figure](efficientnetb0_sample_predictions.png) | [Figure](efficientnetb0_precision_recall.png) |

[Figure manifest](figure_manifest.json) records image and figure checksums, labels, predictions and scores.

## Mobile camera

Manual verification of mobile camera functionality is reported by the project owner for this revision. No device, browser, date or capture details were supplied. No physical camera capture or mobile-camera screenshot was independently verified.

## Data attribution

Images are from Kamal et al., [An Ordinal Dataset for Ripeness Level Classification in Oil Palm Fruit Quality Grading](https://data.mendeley.com/datasets/424y96m6sw/1), Mendeley Data v1, CC BY 4.0. Figures add labels and layout; screenshots show the dashboard after local image selection.

## Reproduction

Use the original dataset, frozen checkpoints and fixed split. Install Playwright and a Chromium browser for the live check. The offline environment requires the project's TensorFlow 2.10.1, ONNX Runtime, NumPy, Pillow, matplotlib and scikit-learn. Set PALMGRADE_FINAL_EVIDENCE to a new directory before running. Scripts preserve existing evidence.

    $env:PALMGRADE_FINAL_EVIDENCE = 'path-to-new-output-directory'
    python scripts/verify_final_revision.py --tensor-dir <temporary-directory> --browser <edge-executable>
    python scripts/verify_final_revision_offline.py --tensor-dir <temporary-directory>
    python scripts/verify_final_preprocessing.py --tensor-dir <temporary-directory>
    python scripts/verify_final_artifacts.py
    python scripts/render_final_revision.py
    python scripts/report_final_revision.py

The temporary RGB tensors are local verification inputs and are not included in the report evidence. Browser times vary by run. No training was performed.
