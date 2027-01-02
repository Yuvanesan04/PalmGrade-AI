"""Report locked-model robustness on the reserved validation audit groups."""
import argparse
import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import tensorflow as tf
from opt_v2_train import configure_gpu, dataset
from opt_v2_diagnose import perturb
from opt_v2_evaluate import LOCK, FINAL, blend, load_locked_model, labels
from palmgrade.optimisation_v2 import RESULTS, MODELS, metrics, partition, read_json, sha256, temperature, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    a = parser.parse_args()
    out = RESULTS/"robustness_audit.json"
    if out.exists():
        raise FileExistsError("Preserve the audit")
    if not FINAL.exists() or read_json(FINAL)["lock_sha256"] != sha256(LOCK):
        raise ValueError("Complete the locked evaluation first")
    configure_gpu()
    lock = read_json(LOCK)
    rr = partition()["audit"]
    conditions = ("clean", "dark", "bright", "low_contrast", "blur", "angle_proxy", "border_proxy")
    parts = {c: [] for c in conditions}
    for name in MODELS:
        choice = lock["selected"][name]
        model = load_locked_model(name, choice, a.workdir)
        size = choice["details"]["config"]["size"] if choice["details"] else 224
        for condition in conditions:
            predictions = []
            for x, _ in dataset(rr, size, 8):
                z = x if condition == "clean" else perturb(x, condition)
                predictions.append(model(z, training=False).numpy())
            parts[condition].append(np.concatenate(predictions))
        del model
        tf.keras.backend.clear_session()
        gc.collect()
    results = {}
    for condition, ps in parts.items():
        p = temperature(blend(ps, lock["methods"][lock["winner"]]), lock["temperature"])
        ent = -np.sum(p * np.log(np.clip(p, 1e-12, 1)), axis=1)
        results[condition] = metrics(labels(rr), p, ent <= lock["entropy_cutoff"])
    write_json(out, {"lock_sha256": sha256(LOCK), "split": "reserved validation audit groups",
                     "note": "Synthetic angle and border changes are proxies for viewpoint and background.",
                     "conditions": results})
    print("Saved", out)


if __name__ == "__main__":
    main()
