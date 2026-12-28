# Dashboard verification

Local verification used the actual ONNX Runtime Web pipeline in a browser and the Streamlit application with its real TensorFlow models.

- All five training examples were exercised through the Streamlit interface. The examples call the same validator and grader as uploads.
- Browser inference was checked with fruit examples, an Open Images document and an unrelated fruit. Rejected inputs displayed no grade.
- A local server deliberately returned HTTP 503 for the validator. The browser displayed classification unavailable and no grade.
- A corrupt validator checksum was supplied to Streamlit. The app displayed classification unavailable and no grade.
- The exported validator was compared with TensorFlow on 96 balanced validation images. See `docs/validator.json` for measured error and decision agreement.
- The independent Commons test accepted 2 of 5 valid images. This limitation is shown in both dashboards.

The grade confidence cutoff of 0.60 was already used by the original dashboard as a low-confidence warning. The two-stage dashboard now abstains at that cutoff. The validator threshold was frozen using validation data before held-out evaluation.

## Preserved gallery verification

The original source-labelled gallery and synthetic document were tested through the trained pipeline. In the local browser, four of five fruit crops matched their source labels. The Partially Ripe crop predicted Fully Ripe. The document was rejected.

Streamlit exercised the same six inputs. Immature, Overripe and Decayed matched, Partially Ripe predicted Fully Ripe, and Fully Ripe abstained at the grade-confidence cutoff. The document was rejected. Browser and Streamlit image resizing and runtimes can produce different scores. These demo crops are not independent accuracy evidence.

## Published browser verification

GitHub Pages built commit `ecb70fb6236404fe5c5c1c3f4753413b63865d03`. Live inference was confirmed at [PalmGrade AI](https://yuvanesan04.github.io/PalmGrade-AI/).

| Source example | Live output | Displayed score |
|---|---|---:|
| Immature | Immature | 89.2% |
| Partially Ripe | Fully Ripe | 100.0% |
| Fully Ripe | Fully Ripe | 75.0% |
| Overripe | Overripe | 99.8% |
| Decayed | Decayed | 100.0% |
| Synthetic document | Rejected | No grade |

These are demonstration results. Scores rounded to 100.0% do not imply certainty. The initial model download took longer than subsequent inference calls. Camera capture requires a physical device and permission and was not verified.
