# Verification record

- Five dataset and TensorFlow pipeline tests passed.
- All three architectures passed model save and reload checks.
- The selected ResNet50 ONNX export matched TensorFlow on a validation image within the recorded tolerance.
- Streamlit rendered without exceptions. The exported HDF5 model produced finite, normalized probabilities on a held-out image.
- The published GitHub Pages dashboard classified a held-out image in a browser and displayed all five class probabilities.
- Camera capture requires a supported browser and camera permission. Physical camera capture was not verified.

The public browser dashboard performs inference locally. The Streamlit dashboard is provided for local use and Streamlit Cloud deployment.
