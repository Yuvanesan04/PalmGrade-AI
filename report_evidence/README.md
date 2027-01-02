# Live dashboard verification

Captured from [GitHub Pages](https://yuvanesan04.github.io/PalmGrade-AI/) on 2 January 2027, after deployment of `763fcbb46360ab922e5724f3c05848dac7ddb905`. The [Pages workflow](https://github.com/Yuvanesan04/PalmGrade-AI/actions/runs/53322663050) completed successfully.

| File | Evidence |
|---|---|
| [01-live-dashboard.jpg](01-live-dashboard.jpg) | Complete desktop dashboard |
| [02-live-classification.jpg](02-live-classification.jpg) | Fully Ripe prediction, confidence, latency and PDF button |
| [03-live-rejection.jpg](03-live-rejection.jpg) | Synthetic non-fruit document rejected without a grade |
| [04-downloaded-prediction-pdf.jpg](04-downloaded-prediction-pdf.jpg) | Rendered first page of the actual downloaded A4 PDF |
| [05-live-mobile-layout.jpg](05-live-mobile-layout.jpg) | Responsive layout at a 390 × 844 browser viewport |

The screenshots contain public dashboard content and attributed demo images. The PDF screenshot was rendered from the browser download and its text was checked against the displayed prediction.

## Live test results

| Gallery source label | Actual prediction | Confidence | Grader time |
|---|---|---:|---:|
| Immature | Immature | 89.2% | 749.6 ms |
| Partially Ripe | Fully Ripe | 100.0% | 846.1 ms |
| Fully Ripe | Fully Ripe | 75.0% | 749.9 ms |
| Overripe | Overripe | 99.8% | 868.8 ms |
| Decayed | Decayed | 100.0% | 979.2 ms |

Times are individual browser measurements and vary by device. Gallery labels describe the source examples. The Partially Ripe example was classified as Fully Ripe in this test.

The upload of the public Immature example produced Immature at 89.2%. Clearing input removed the prediction and download. Repeated predictions and the non-fruit rejection were verified. The downloaded PDF contained Fully Ripe, 75.0%, 749.9 ms and all five displayed probabilities. The camera control was tried, but no usable camera stream was available for a capture test.

## Final report revision

See the [held-out live verification and revised figures](final_revision_v1/REPORT_REVISION.md).
The revision includes ten actual dashboard screenshots, offline comparisons and
the project owner's reported mobile-camera verification.
