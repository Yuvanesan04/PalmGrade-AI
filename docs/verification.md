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
