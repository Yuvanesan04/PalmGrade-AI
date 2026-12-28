# Verification record

- Five dataset and TensorFlow pipeline tests passed.
- All three architectures passed model save and reload checks.
- The selected ResNet50 ONNX export matched TensorFlow on a validation image within the recorded tolerance.
- Streamlit rendered without exceptions. The exported HDF5 model produced finite, normalized probabilities on a held-out image.
- The published GitHub Pages dashboard classified a held-out image in a browser and displayed all five class probabilities.
- Camera capture requires a supported browser and camera permission. Physical camera capture was not verified.

The public browser dashboard performs inference locally. The Streamlit dashboard is provided for local use and Streamlit Cloud deployment.

## Browser input-screening and sample gallery update (29 December 2026)

- Five source-labelled dataset-example crops and a synthetic non-fruit document use the same browser upload/inference pathway.
- The new guard logic passed nine deterministic assertions with `node tests/test_web_guard.js`. Model weights, selection, recorded validation/test predictions and metrics were not modified.
- The pre-inference checks and confidence abstention are heuristics; neither independent non-fruit rejection performance nor fruit-level generalization has been established.

### Published dashboard smoke test

GitHub Pages deployment of commit `b61a202` completed successfully. In the live browser on 29 December 2026, the following five source-labelled demonstration crops were clicked and actually classified:

| Dataset label | Model prediction | Displayed score | Warmed browser call |
| --- | --- | ---: | ---: |
| Immature | Immature | 89.2% | 580.0 ms |
| Partially Ripe | Fully Ripe | 100.0% | 756.9 ms |
| Fully Ripe | Fully Ripe | 75.0% | 1279.2 ms |
| Overripe | Overripe | 99.8% | 960.5 ms |
| Decayed | Decayed | 100.0% | 899.5 ms |

The Partially Ripe mismatch was displayed to the user, not hidden or corrected artificially. These are demo crops; the 4/5 matches are not an independent model accuracy estimate. Scores rounded to 100.0% are not certainty. Timing varies with browser/device.

The synthetic non-fruit document and a privately supplied monochrome flowchart crop were both rejected before model inference, with no ripeness score. A separate colour fruit-image upload (Fully Ripe) remained functional (73.4% confidence; 1213.9 ms warmed inference). Camera capture and screening against a representative independent non-fruit dataset remain unverified.

## Two-stage update

The historical checks above describe the earlier dashboard. Current verification and measured results are recorded in [validator verification](validator_verification.md) and [the two-stage report](validator_report.md).
