"""Measure the locked two-stage inference path on a reserved validation image."""
import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import tensorflow as tf
from opt_v2_train import configure_gpu
from opt_v2_pipeline_eval import images
from opt_v2_evaluate import LOCK, blend, load_locked_model
from palmgrade.optimisation_v2 import RESULTS, MODELS, partition, read_json, sha256, temperature, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, required=True)
    a = parser.parse_args()
    out = RESULTS/"locked_latency.json"
    if out.exists():
        raise FileExistsError("Preserve latency evidence")
    configure_gpu()
    lock = read_json(LOCK)
    validator_path = ROOT/"runs"/"validator_v1"/"best.h5"
    validator_config = read_json(ROOT/"validator_manifest.json")
    if sha256(validator_path) != validator_config["sha256"]:
        raise ValueError("Validator changed")
    validator = tf.keras.models.load_model(str(validator_path), compile=False)
    for row in partition()["audit"]:
        path = ROOT/"Dataset"/"Images"/row["path"]
        vx = images([path], 224)
        if float(validator(vx, training=False).numpy().reshape(-1)[0]) >= validator_config["threshold"]:
            break
    else:
        raise ValueError("No accepted audit image for timing")
    weights = lock["methods"][lock["winner"]]
    models, inputs, active = [], [], []
    for i, name in enumerate(MODELS):
        if weights[i] <= 1e-8:
            continue
        choice = lock["selected"][name]
        models.append(load_locked_model(name, choice, a.workdir))
        size = choice["details"]["config"]["size"] if choice["details"] else 224
        inputs.append(images([path], size))
        active.append(i)
    def infer():
        v = float(validator(vx, training=False).numpy().reshape(-1)[0])
        if v < validator_config["threshold"]:
            raise ValueError("Timing sample rejected by validator")
        p = [m(x, training=False).numpy() for m, x in zip(models, inputs)]
        w = np.array([weights[i] for i in active])
        return temperature(blend(p, w/w.sum()), lock["temperature"])
    for _ in range(10):
        infer()
    times = []
    for _ in range(30):
        start = time.perf_counter()
        infer()
        times.append((time.perf_counter()-start)*1000)
    write_json(out, {"lock_sha256": sha256(LOCK), "batch": 1, "warmup": 10, "calls": 30,
                     "active_models": [MODELS[i] for i in active], "median_ms": float(np.median(times)),
                     "p95_ms": float(np.percentile(times, 95)),
                     "scope": "GPU validator plus active graders, synchronized outputs and CPU blending/calibration. "
                              "Predecoded tensors; excludes file I/O and image resizing."})
    print("Saved", out)


if __name__ == "__main__":
    main()
