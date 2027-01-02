"""Compare captured dashboard outputs with offline TF and ONNX inference."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import onnxruntime as ort
import tensorflow as tf
import palmgrade.models  # Register the original preprocessing layer.

LABELS = ["Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed"]
OUT = Path(os.environ.get("PALMGRADE_FINAL_EVIDENCE", ROOT/"report_evidence/final_revision_v1"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-dir", required=True, type=Path)
    a = p.parse_args()
    if (OUT/"offline_comparison.json").exists():
        raise FileExistsError("Preserve the existing verification")
    browser = json.loads((OUT/"browser_results.json").read_text(encoding="utf-8"))
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    original = ROOT/"runs/resnet50/best.h5"
    validator = ROOT/"runs/validator_v1/best.h5"
    snapshot = json.loads((ROOT/"results/optimisation_v2/original_asset_hashes.json").read_text())
    for path in (original, validator, ROOT/"docs/model.onnx", ROOT/"docs/validator.onnx"):
        if sha(path) != snapshot[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Original artifact changed: " + path.name)
    grader = tf.keras.models.load_model(str(original), compile=False)
    guard = tf.keras.models.load_model(str(validator), compile=False)
    onnx = ort.InferenceSession(str(ROOT/"docs/model.onnx"), providers=["CPUExecutionProvider"])
    vonnx = ort.InferenceSession(str(ROOT/"docs/validator.onnx"), providers=["CPUExecutionProvider"])
    threshold = json.loads((ROOT/"validator_manifest.json").read_text())["threshold"]
    rows = []
    for r in browser["selected"]:
        raw = (a.tensor_dir/(r["id"]+".rgb")).read_bytes()
        x = np.frombuffer(raw, dtype=np.uint8).reshape(1, 224, 224, 3).astype(np.float32)
        tfp = grader(x, training=False).numpy()[0]
        op = onnx.run(None, {onnx.get_inputs()[0].name: x})[0][0]
        tv = float(guard(x, training=False).numpy().reshape(-1)[0])
        ov = float(vonnx.run(None, {vonnx.get_inputs()[0].name: x})[0].reshape(-1)[0])
        shown = np.array(r["dashboard_probabilities_rounded"])
        row = {"id": r["id"], "path": r["path"], "actual": r["actual"],
               "dashboard_class": r["dashboard_class"], "historical_class": r["offline_recorded_class"],
               "same_tensor_tf_class": LABELS[int(tfp.argmax())],
               "same_tensor_onnx_class": LABELS[int(op.argmax())],
               "dashboard_matches_historical": r["dashboard_class"] == r["offline_recorded_class"],
               "dashboard_matches_same_tensor": r["dashboard_class"] == LABELS[int(op.argmax())],
               "dashboard_max_rounded_probability_error": float(np.max(np.abs(shown-op))),
               "tf_onnx_max_error": float(np.max(np.abs(tfp-op))),
               "tf_onnx_allclose": bool(np.allclose(tfp, op, atol=1e-4, rtol=1e-3)),
               "historical_onnx_max_error": float(np.max(np.abs(np.array(r["offline_recorded_probabilities"])-op))),
               "validator_tf_score": tv, "validator_onnx_score": ov,
               "validator_tf_onnx_error": abs(tv-ov), "validator_accepted": bool(ov >= threshold),
               "screenshot_sha256": sha(OUT/r["screenshot"]),
               "tf_probabilities": tfp.tolist(), "onnx_probabilities": op.tolist()}
        rows.append(row)
    passed = all(r["dashboard_matches_same_tensor"] and r["tf_onnx_allclose"] and
                 r["dashboard_max_rounded_probability_error"] <= .0006 and r["validator_accepted"] and
                 r["validator_tf_onnx_error"] <= 1e-4 for r in rows)
    report = {"count": len(rows), "passed": passed, "validator_threshold": threshold,
              "scope": "Same 224x224 browser-resized RGB tensor, CPU TensorFlow and ONNX Runtime. "
                       "Dashboard probabilities are rounded to 0.1 percentage point. "
                       "Historical CSV used TensorFlow dataset resizing, so differences can occur.",
              "rows": rows}
    (OUT/"offline_comparison.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("Same-tensor verification", "PASS" if passed else "REVIEW", "for", len(rows), "images")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
