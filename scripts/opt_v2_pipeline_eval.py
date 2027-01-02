"""Post-lock two-stage and external evaluation. Never used for selection."""
import argparse
import csv
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from opt_v2_train import configure_gpu
from opt_v2_evaluate import LOCK, FINAL, blend, load_locked_model
from palmgrade.optimisation_v2 import RESULTS, MODELS, read_json, sha256, temperature, write_json


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def images(paths, size):
    batch = []
    for path in paths:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            batch.append(np.asarray(im, dtype=np.float32))
    return tf.constant(np.stack(batch))


def validator_scores(paths, model):
    return np.concatenate([model(images(paths[i:i+8], 224), training=False).numpy().reshape(-1)
                           for i in range(0, len(paths), 8)])


def grade_paths(paths, lock, work):
    if not paths:
        return np.empty((0, 5))
    components = []
    for name in MODELS:
        choice = lock["selected"][name]
        model = load_locked_model(name, choice, work)
        size = choice["details"]["config"]["size"] if choice["details"] else 224
        p = np.concatenate([model(images(paths[i:i+8], size), training=False).numpy()
                            for i in range(0, len(paths), 8)])
        components.append(p)
        del model
        tf.keras.backend.clear_session()
        gc.collect()
    return temperature(blend(components, lock["methods"][lock["winner"]]), lock["temperature"])


def accepted_grades(p, cutoff):
    return -np.sum(p * np.log(np.clip(p, 1e-12, 1)), axis=1) <= cutoff


def rate(a, b):
    return float(a/b) if b else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, required=True)
    a = p.parse_args()
    out = RESULTS / "pipeline_evaluation.json"
    if out.exists():
        raise FileExistsError("Preserve existing pipeline evaluation")
    if not FINAL.exists():
        raise RuntimeError("Complete the locked final evaluation first")
    configure_gpu()
    lock = read_json(LOCK)
    if read_json(FINAL)["lock_sha256"] != sha256(LOCK):
        raise ValueError("Lock changed")
    vm = read_json(ROOT/"validator_manifest.json")
    vp = ROOT/"runs"/"validator_v1"/"best.h5"
    if sha256(vp) != vm["sha256"]:
        raise ValueError("Validator changed")
    vr = [r for r in read_csv(ROOT/"manifests"/"validator_v2.csv") if r["split"] == "test"]
    for r in vr:
        if sha256(ROOT/r["path"]) != r["sha256"]:
            raise ValueError("Image changed: " + r["path"])
    validator = tf.keras.models.load_model(str(vp), compile=False)
    scores = validator_scores([ROOT/r["path"] for r in vr], validator)
    del validator
    tf.keras.backend.clear_session()
    valid = np.array([int(r["label"]) == 1 for r in vr])
    accepted = scores >= vm["threshold"]
    with np.load(RESULTS/"test_predictions.npz", allow_pickle=False) as saved:
        test_p, test_paths, test_y = saved["probabilities"], saved["paths"], saved["labels"]
    lookup = {str(Path("Dataset/Images")/str(path)): (p, int(y))
              for path, p, y in zip(test_paths, test_p, test_y)}
    predictions = np.zeros((len(vr), 5))
    truth = np.full(len(vr), -1)
    invalid_accepted = []
    for i, r in enumerate(vr):
        if valid[i]:
            key = str(Path(r["path"]))
            if key not in lookup:
                raise ValueError("Validator and grader test splits differ")
            predictions[i], truth[i] = lookup[key]
        elif accepted[i]:
            invalid_accepted.append(i)
    if invalid_accepted:
        predictions[invalid_accepted] = grade_paths([ROOT/vr[i]["path"] for i in invalid_accepted], lock, a.workdir)
    graded = np.zeros(len(vr), dtype=bool)
    graded[accepted] = accepted_grades(predictions[accepted], lock["entropy_cutoff"])
    correct = valid & graded & (predictions.argmax(1) == truth)
    categories = {}
    for category in sorted({r["category"] for r in vr}):
        ids = np.array([r["category"] == category for r in vr])
        categories[category] = {"n": int(ids.sum()), "validator_accepted": int((ids & accepted).sum()),
                                "graded": int((ids & graded).sum()), "correct_grade": int((ids & correct).sum())}
    report = {"lock_sha256": sha256(LOCK), "validator_sha256": vm["sha256"],
              "validator_threshold": vm["threshold"], "n": len(vr),
              "false_acceptance": rate((accepted & ~valid).sum(), (~valid).sum()),
              "false_rejection": rate((~accepted & valid).sum(), valid.sum()),
              "grade_coverage_all": float(graded.mean()),
              "valid_grade_coverage": rate((graded & valid).sum(), valid.sum()),
              "correct_grade_over_valid": rate(correct.sum(), valid.sum()),
              "correct_outcome_over_all": float((correct | (~valid & ~graded)).mean()),
              "categories": categories}
    # Independent images are evaluated only after the choice and cutoff are frozen.
    external = ROOT/"results"/"inference_study_v1"
    er = read_csv(external/"image_manifest.csv")
    for r in er:
        if sha256(external/r["path"]) != r["sha256"]:
            raise ValueError("External image changed")
    validator = tf.keras.models.load_model(str(vp), compile=False)
    es = validator_scores([external/r["path"] for r in er], validator)
    del validator
    tf.keras.backend.clear_session()
    ea = es >= vm["threshold"]
    ep = grade_paths([external/r["path"] for r, ok in zip(er, ea) if ok], lock, a.workdir)
    eg = np.zeros(len(er), dtype=bool)
    eg[ea] = accepted_grades(ep, lock["entropy_cutoff"])
    grade_idx = np.full(len(er), -1)
    grade_idx[ea] = ep.argmax(1)
    ext = {}
    for category in sorted({r["category"] for r in er}):
        ids = np.array([r["category"] == category for r in er])
        ext[category] = {"n": int(ids.sum()), "validator_accepted": int((ids & ea).sum()),
                         "graded": int((ids & eg).sum()),
                         "grade_counts": np.bincount(grade_idx[ids & eg], minlength=5).tolist()}
    report["external"] = {"n": len(er), "categories": ext,
                          "note": "No verified ripeness labels; grade accuracy cannot be measured."}
    with (RESULTS/"external_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "validator_score", "validator_accepted", "graded", "grade_index"])
        w.writerows((r["id"], r["category"], float(s), bool(ac), bool(g), int(idx) if g else "")
                    for r, s, ac, g, idx in zip(er, es, ea, eg, grade_idx))
    write_json(out, report)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
