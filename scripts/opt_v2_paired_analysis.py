"""Reporting-only group bootstrap against the historical ResNet test predictions."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
from palmgrade.optimisation_v2 import RESULTS, rows, read_json, sha256, write_json


def score(cm):
    diagonal = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(axis=-1) + cm.sum(axis=-2)
    f1 = np.divide(2*diagonal, denom, out=np.zeros_like(diagonal, dtype=float), where=denom != 0)
    return diagonal.sum(axis=-1)/cm.sum(axis=(-2, -1)), f1.mean(axis=-1)


def main():
    out = RESULTS/"paired_bootstrap.json"
    if out.exists():
        raise FileExistsError("Preserve the reporting-only analysis")
    final = read_json(RESULTS/"final_evaluation.json")
    with (ROOT/"results"/"resnet50_predictions.csv").open(encoding="utf-8", newline="") as f:
        old = {r["path"]: (int(r["true"]), int(r["predicted"])) for r in csv.DictReader(f)}
    manifest = {r["path"]: r for r in rows() if r["split"] == "test"}
    with np.load(RESULTS/"test_predictions.npz", allow_pickle=False) as d:
        paths, y, pred = d["paths"], d["labels"], d["probabilities"].argmax(1)
    if set(paths) != set(old) or set(paths) != set(manifest):
        raise ValueError("Historical and locked test paths differ")
    baseline = np.array([old[p][1] for p in paths])
    if not np.array_equal(y, [old[p][0] for p in paths]):
        raise ValueError("Label mismatch")
    old_cm = np.bincount(5*y + baseline, minlength=25).reshape(5,5)
    if not np.array_equal(old_cm, final["models"]["resnet50"]["original"]["metrics"]["test"]["confusion_matrix"]):
        raise ValueError("Historical baseline matrix differs from new baseline")
    groups = sorted({manifest[p]["group_id"] for p in paths})
    index = {g:i for i,g in enumerate(groups)}
    mats = np.zeros((len(groups), 2, 5, 5), dtype=int)
    for path, true, a, b in zip(paths, y, baseline, pred):
        i = index[manifest[path]["group_id"]]
        mats[i, 0, true, a] += 1
        mats[i, 1, true, b] += 1
    rng = np.random.default_rng(2026)
    diffs = []
    for _ in range(5000):
        cm = mats[rng.integers(0, len(groups), size=len(groups))].sum(axis=0)
        acc, f1 = score(cm)
        diffs.append([acc[1]-acc[0], f1[1]-f1[0]])
    diffs = np.array(diffs)
    acc, f1 = score(mats.sum(axis=0))
    write_json(out, {"lock_sha256": final["lock_sha256"], "historical_csv_sha256": sha256(ROOT/"results"/"resnet50_predictions.csv"),
                     "groups": len(groups), "replicates": 5000, "seed": 2026,
                     "accuracy_difference": float(acc[1]-acc[0]), "macro_f1_difference": float(f1[1]-f1[0]),
                     "accuracy_difference_ci95": np.quantile(diffs[:,0], [.025,.975]).tolist(),
                     "macro_f1_difference_ci95": np.quantile(diffs[:,1], [.025,.975]).tolist(),
                     "note": "Paired percentile bootstrap over fixed test groups, comparing the locked "
                             "candidate to historical ResNet predictions. Historical and reevaluated "
                             "baseline confusion matrices match. Reporting only."})
    print("Saved", out)


if __name__ == "__main__":
    main()
