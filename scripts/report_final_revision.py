"""Verify evidence hashes and assemble the final revision notes."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PALMGRADE_FINAL_EVIDENCE", ROOT/"report_evidence/final_revision_v1"))


def load(name):
    return json.loads((OUT/name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    browser = load("browser_results.json")
    offline = load("offline_comparison.json")
    audit = load("preprocessing_audit.json")
    figures = load("figure_manifest.json")
    assets = load("live_artifacts.json")
    if not offline["passed"] or not assets["passed"] or len(browser["selected"]) != 10:
        raise ValueError("Incomplete or failed verification")
    comparisons = {r["id"]: r for r in offline["rows"]}
    if len(comparisons) != 10:
        raise ValueError("Incomplete comparison")
    for r in browser["selected"]:
        if sha(OUT/r["screenshot"]) != comparisons[r["id"]]["screenshot_sha256"]:
            raise ValueError("Screenshot changed")
    for model in figures["models"].values():
        for name, expected in model["figure_sha256"].items():
            if sha(OUT/name) != expected:
                raise ValueError("Figure changed: " + name)
    if sum(r["actual"] == r["dashboard_class"] for r in browser["selected"]) != 5:
        raise ValueError("Expected five correct and five incorrect examples")
    max_web = max(r["dashboard_max_rounded_probability_error"] for r in offline["rows"])
    max_tf = max(r["tf_onnx_max_error"] for r in offline["rows"])
    max_hist = max(r["historical_onnx_max_error"] for r in offline["rows"])
    max_resize = max(r["browser_vs_historical_resize_max_probability_difference"] for r in audit["rows"])
    largest = max(offline["rows"], key=lambda r: r["historical_onnx_max_error"])
    example = next(r for r in browser["selected"] if r["id"] == largest["id"])
    lines = ["# PalmGrade AI · Final report revision", "",
             "## Live held-out verification", "",
             "The [deployed dashboard](https://yuvanesan04.github.io/PalmGrade-AI/) was tested "
             "in a headless Microsoft Edge browser at 1440 × 1000. Ten images were uploaded "
             "from the fixed 709-image test split. Each class has one correct and one "
             "incorrect issued prediction. Examples were selected by descending recorded "
             "confidence within each class and correctness group. This illustrative sample "
             "does not estimate accuracy. No model or threshold was changed.", "",
             "| Dataset label | Dashboard | Confidence | Offline recorded | Offline confidence | Time | Screenshot |",
             "|---|---|---:|---|---:|---:|---|"]
    for r in browser["selected"]:
        conf = max(r["offline_recorded_probabilities"])
        lines.append(f"| {r['actual']} | {r['dashboard_class']} | {r['dashboard_confidence']} | "
                     f"{r['offline_recorded_class']} | {conf:.2%} | {r['dashboard_latency']} | "
                     f"[View]({r['screenshot']}) |")
    lines += ["", "All 10 dashboard classes matched the historical offline classes. "
              "All 10 also matched offline ONNX inference on the same browser-resized pixels. "
              f"The largest difference from the displayed rounded probabilities was {max_web:.6f} "
              f"on the 0–1 scale. Maximum TensorFlow versus ONNX grader error on those pixels "
              f"was {max_tf:.3g}. The validator accepted all ten and its TensorFlow/ONNX "
              "agreement passed the recorded tolerance. These examples do not measure "
              "validator recall.", "",
              f"The historical CSV used TensorFlow JPEG decoding and antialiased resizing. "
              f"Maximum historical-versus-browser probability difference was {max_hist:.4f}. "
              f"Replaying the two resize paths on the same TensorFlow model produced a maximum "
              f"difference of {max_resize:.4f}. The {example['actual']} example predicted "
              f"{example['dashboard_class']} was {example['dashboard_confidence']} in the browser "
              f"and {max(example['offline_recorded_probabilities']):.2%} in the recorded CSV. Resizing can materially "
              "affect confidence even when the class agrees.", "",
              "The live model, validator and dashboard script matched the committed Git blobs "
              "by SHA-256. See [live asset audit](live_artifacts.json), "
              "[browser results](browser_results.json), [same-tensor comparison](offline_comparison.json) "
              "and [resize audit](preprocessing_audit.json).", "",
              "## Revised figures", "",
              "Each sample figure contains one correct and one incorrect historical prediction "
              "per actual class where available. Precision–recall curves and AP use all 709 "
              "recorded test predictions per model. The script verifies accuracy and AP against "
              "the original summary. Original figures and metrics remain unchanged.", "",
              "| Model | Sample predictions | Precision–recall |",
              "|---|---|---|"]
    for name in figures["models"]:
        lines.append(f"| {name} | [Figure]({name}_sample_predictions.png) | "
                     f"[Figure]({name}_precision_recall.png) |")
    lines += ["", "[Figure manifest](figure_manifest.json) records image and figure checksums, "
              "labels, predictions and scores.", "",
              "## Mobile camera", "",
              "Manual verification of mobile camera functionality is reported by the project "
              "owner for this revision. No device, browser, date or capture details were supplied. "
              "No physical camera capture or mobile-camera screenshot was independently verified.", "",
              "## Data attribution", "",
              "Images are from Kamal et al., [An Ordinal Dataset for Ripeness Level Classification "
              "in Oil Palm Fruit Quality Grading](https://data.mendeley.com/datasets/424y96m6sw/1), "
              "Mendeley Data v1, CC BY 4.0. Figures add labels and layout; screenshots show the "
              "dashboard after local image selection.", "",
              "## Reproduction", "",
              "Use the original dataset, frozen checkpoints and fixed split. Install Playwright "
              "and a Chromium browser for the live check. The offline environment requires the "
              "project's TensorFlow 2.10.1, ONNX Runtime, NumPy, Pillow, matplotlib and scikit-learn. "
              "Set PALMGRADE_FINAL_EVIDENCE to a new directory before running. "
              "Scripts preserve existing evidence.", "",
              "    $env:PALMGRADE_FINAL_EVIDENCE = 'path-to-new-output-directory'",
              "    python scripts/verify_final_revision.py --tensor-dir <temporary-directory> --browser <edge-executable>",
              "    python scripts/verify_final_revision_offline.py --tensor-dir <temporary-directory>",
              "    python scripts/verify_final_preprocessing.py --tensor-dir <temporary-directory>",
              "    python scripts/verify_final_artifacts.py",
              "    python scripts/render_final_revision.py",
              "    python scripts/report_final_revision.py", "",
              "The temporary RGB tensors are local verification inputs and are not included "
              "in the report evidence. Browser times vary by run. No training was performed."]
    (OUT/"REPORT_REVISION.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("Verified evidence hashes and wrote revision report")


if __name__ == "__main__":
    main()
