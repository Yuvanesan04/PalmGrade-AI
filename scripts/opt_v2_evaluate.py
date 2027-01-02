"""Lock selection on validation, then evaluate the frozen choice exactly once."""
import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import tensorflow as tf
from scipy.optimize import minimize
from PIL import Image, ImageOps
from opt_v2_train import configure_gpu, load_candidate, predict
from opt_v2_diagnose import fit_temperature, timing
from palmgrade.optimisation_v2 import (
    RESULTS, MODELS, MANIFEST, metrics, partition, probabilities, read_json,
    rows, sha256, temperature, write_json,
)

LOCK = RESULTS / "locked_selection.json"
FINAL = RESULTS / "final_evaluation.json"


def labels(rr):
    return np.array([int(r["label"]) for r in rr])


def blend(ps, weights):
    return probabilities(np.tensordot(weights, np.stack(ps), axes=1))


def lock():
    if LOCK.exists() or FINAL.exists():
        raise FileExistsError("Selection is already locked; preserve the existing study.")
    roles = partition()
    with np.load(RESULTS / "baseline_validation.npz", allow_pickle=False) as data:
        baseline = {k: data[k] for k in data.files}
    y = labels(roles["select"])
    expected_paths = np.array([r["path"] for r in roles["select"]])
    if not np.array_equal(expected_paths, baseline["select_paths"]):
        raise ValueError("Baseline selection order mismatch")
    selected, selection_p, candidates = {}, [], {}
    for name in MODELS:
        choices = [("original", baseline[name + "_select"], None)]
        trial_names = ["combined_" + name]
        if name == "resnet50":
            from palmgrade.optimisation_v2 import configs
            trial_names += list(configs())
        for trial in trial_names:
            folder = RESULTS / "trials" / trial
            complete = read_json(folder / "complete.json")
            cfg = read_json(folder / "config.json")["config"]
            if cfg["model"] != name:
                raise ValueError("Architecture mismatch")
            with np.load(folder / "selection.npz", allow_pickle=False) as d:
                if not np.array_equal(d["paths"], expected_paths) or not np.array_equal(d["labels"], y):
                    raise ValueError("Trial selection order mismatch")
                p = d["probabilities"]
            choices.append((trial, p, {"config": cfg, "weights_file": complete["weights_file"],
                                       "weights_sha256": complete["weights_sha256"]}))
        ranked = sorted(choices, key=lambda c: (-metrics(y, c[1])["macro_f1"], metrics(y, c[1])["nll"]))
        trial, p, details = ranked[0]
        selected[name] = {"trial": trial, "original_sha256": sha256(ROOT/"runs"/name/"best.h5"),
                          "details": details}
        candidates[name] = [{"trial": t, "macro_f1": metrics(y, q)["macro_f1"],
                             "nll": metrics(y, q)["nll"]} for t, q, _ in choices]
        selection_p.append(p)
    def nll(w):
        p = blend(selection_p, w)
        return metrics(y, p)["nll"] + .01 * float(np.sum((w - 1/3)**2))
    opt = minimize(nll, np.ones(3)/3, method="SLSQP", bounds=[(0, 1)]*3,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum()-1}])
    if not opt.success:
        raise RuntimeError("Ensemble weight fitting failed: " + opt.message)
    weighted = np.maximum(opt.x, 0)
    weighted /= weighted.sum()
    methods = {name: np.eye(3)[i].tolist() for i, name in enumerate(MODELS)}
    methods.update(equal=[1/3]*3, weighted=weighted.tolist())
    scores = {k: metrics(y, blend(selection_p, w)) for k, w in methods.items()}
    winner = min(methods, key=lambda k: (-scores[k]["macro_f1"], scores[k]["nll"]))
    # Calibration never sees selection labels or audit/test labels.
    cal_p = []
    work = Path(ARGS.workdir)
    for name in MODELS:
        choice = selected[name]
        if choice["trial"] == "original":
            cal_p.append(baseline[name + "_calibrate"])
        else:
            model = load_locked_model(name, choice, work)
            cal_p.append(predict(model, roles["calibrate"], choice["details"]["config"]["size"]))
            del model
            tf.keras.backend.clear_session()
            gc.collect()
    cal = blend(cal_p, methods[winner])
    t = fit_temperature(labels(roles["calibrate"]), cal)
    calibrated = temperature(cal, t)
    entropy = -np.sum(calibrated * np.log(np.clip(calibrated, 1e-12, 1)), axis=1)
    cutoff = float(np.quantile(entropy, .9))
    write_json(LOCK, {"split_sha256": sha256(MANIFEST), "selected": selected,
               "candidates": candidates, "methods": methods, "selection_scores": scores,
               "winner": winner, "temperature": t, "entropy_cutoff": cutoff,
               "cutoff_rule": "90th percentile of calibration entropy; accept <= cutoff",
               "selection_rule": "macro F1 then NLL on selection role; weighted NLL has L2 penalty 0.01",
               "validation_note": "Historical checkpoints previously used the full validation split."})
    print("Locked", winner, "temperature", t, "entropy cutoff", cutoff, flush=True)


def load_locked_model(name, choice, work):
    path = ROOT / "runs" / name / "best.h5"
    if sha256(path) != choice["original_sha256"]:
        raise ValueError("Original checkpoint changed: " + name)
    if choice["trial"] == "original":
        return tf.keras.models.load_model(str(path), compile=False)
    details = choice["details"]
    path = work / choice["trial"] / details["weights_file"]
    if sha256(path) != details["weights_sha256"]:
        raise ValueError("Experimental checkpoint changed: " + name)
    model = load_candidate(details["config"])
    model.load_weights(str(path))
    return model


def evaluate():
    if FINAL.exists():
        raise FileExistsError("Final evaluation already exists; preserve the result.")
    locked = read_json(LOCK)
    if locked["split_sha256"] != sha256(MANIFEST):
        raise ValueError("Split manifest changed")
    work = Path(ARGS.workdir)
    for name, choice in locked["selected"].items():
        if sha256(ROOT/"runs"/name/"best.h5") != choice["original_sha256"]:
            raise ValueError("Original checkpoint changed")
        if choice["details"]:
            d = choice["details"]
            if sha256(work/choice["trial"]/d["weights_file"]) != d["weights_sha256"]:
                raise ValueError("Experimental checkpoint changed")
    roles = partition()
    eval_rows = {"audit": roles["audit"], "test": [r for r in rows() if r["split"] == "test"]}
    report = {"lock_sha256": sha256(LOCK), "models": {}, "splits": {}}
    all_predictions = {}
    for name in MODELS:
        choice = locked["selected"][name]
        report["models"][name] = {}
        for kind in ("original", "selected"):
            c = choice if kind == "selected" else {**choice, "trial": "original", "details": None}
            model = load_locked_model(name, c, work)
            size = c["details"]["config"]["size"] if c["details"] else 224
            for split, rr in eval_rows.items():
                p = predict(model, rr, size)
                all_predictions[(name, kind, split)] = p
            sample = np.asarray(ImageOps.exif_transpose(Image.open(
                ROOT/"Dataset"/"Images"/eval_rows["audit"][0]["path"])).convert("RGB").resize((size, size)),
                dtype=np.float32)[None]
            work.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=work) as temp:
                weight_file = Path(temp)/"inference.weights.h5"
                model.save_weights(str(weight_file))
                weight_file_bytes = weight_file.stat().st_size
            report["models"][name][kind] = {"parameters": model.count_params(),
                "parameter_bytes": int(sum(np.prod(w.shape.as_list()) * w.dtype.size for w in model.weights)),
                "weights_h5_bytes": weight_file_bytes,
                "gpu_timing": timing(model, tf.constant(sample)),
                "input_size": size,
                "metrics": {s: metrics(labels(rr), all_predictions[(name, kind, s)])
                            for s, rr in eval_rows.items()}}
            del model
            tf.keras.backend.clear_session()
            gc.collect()
    for split, rr in eval_rows.items():
        y = labels(rr)
        ps = [all_predictions[(n, "selected", split)] for n in MODELS]
        raw = blend(ps, locked["methods"][locked["winner"]])
        p = temperature(raw, locked["temperature"])
        entropy = -np.sum(p * np.log(np.clip(p, 1e-12, 1)), axis=1)
        accept = entropy <= locked["entropy_cutoff"]
        report["splits"][split] = {"all_methods": {k: metrics(y, blend(ps, w))
                                    for k, w in locked["methods"].items()},
                                  "locked_uncalibrated": metrics(y, raw),
                                  "locked_calibrated": metrics(y, p, accept),
                                  "accepted_correct_over_all": float(((p.argmax(1)==y)&accept).mean())}
        np.savez_compressed(RESULTS / (split+"_predictions.npz"), labels=y, probabilities=p,
                            accepted=accept, paths=np.array([r["path"] for r in rr]),
                            component_probabilities=np.stack(ps))
    write_json(FINAL, report)
    print("Final evaluation saved", FINAL, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lock", "evaluate"])
    parser.add_argument("--workdir", type=Path, required=True)
    ARGS = parser.parse_args()
    configure_gpu()
    lock() if ARGS.stage == "lock" else evaluate()
