# Dashboard verification

Local verification used the actual ONNX Runtime Web pipeline in a browser and the Streamlit application with its real TensorFlow models.

- All five training examples were exercised through the Streamlit interface. The examples call the same validator and grader as uploads.
- Browser inference was checked with fruit examples, an Open Images document and an unrelated fruit. Rejected inputs displayed no grade.
- A local server deliberately returned HTTP 503 for the validator. The browser displayed classification unavailable and no grade.
- A corrupt validator checksum was supplied to Streamlit. The app displayed classification unavailable and no grade.
- The exported validator was compared with TensorFlow on 96 balanced validation images. See `docs/validator.json` for measured error and decision agreement.
- The independent Commons test accepted 2 of 5 valid images. This limitation is shown in both dashboards.

The grade confidence cutoff of 0.60 was already used by the original dashboard as a low-confidence warning. The two-stage dashboard now abstains at that cutoff. The validator threshold was frozen using validation data before held-out evaluation.
