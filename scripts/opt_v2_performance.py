"""Interleaved post-lock GPU timings using a single predecoded audit image."""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import tensorflow as tf
from opt_v2_train import configure_gpu
from opt_v2_pipeline_eval import images
from opt_v2_evaluate import LOCK, FINAL, load_locked_model
from palmgrade.optimisation_v2 import RESULTS, MODELS, partition, read_json, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, required=True)
    a = p.parse_args()
    out = RESULTS/"interleaved_performance.json"
    if out.exists():
        raise FileExistsError("Preserve benchmark")
    if read_json(FINAL)["lock_sha256"] != sha256(LOCK):
        raise ValueError("Complete the locked evaluation first")
    configure_gpu()
    lock = read_json(LOCK)
    path = ROOT/"Dataset"/"Images"/partition()["audit"][0]["path"]
    models, inputs, calls = {}, {}, {}
    for name in MODELS:
        for kind in ("original", "selected"):
            choice = lock["selected"][name]
            if kind == "original":
                choice = {**choice, "trial": "original", "details": None}
            key = name+"_"+kind
            models[key] = load_locked_model(name, choice, a.workdir)
            size = choice["details"]["config"]["size"] if choice["details"] else 224
            inputs[key] = images([path], size)
            calls[key] = lambda k=key: models[k](inputs[k], training=False).numpy()
    vp = ROOT/"runs"/"validator_v1"/"best.h5"
    vm = read_json(ROOT/"validator_manifest.json")
    if sha256(vp) != vm["sha256"]:
        raise ValueError("Validator changed")
    validator = tf.keras.models.load_model(str(vp), compile=False)
    vx = images([path], 224)
    if float(validator(vx, training=False).numpy().reshape(-1)[0]) < vm["threshold"]:
        raise ValueError("Audit timing image was rejected")
    def pipeline():
        validator(vx, training=False).numpy()
        for name in MODELS:
            calls[name+"_selected"]()
    calls["two_stage"] = pipeline
    rng = np.random.default_rng(2026)
    keys = list(calls)
    for _ in range(15):
        for key in rng.permutation(keys):
            calls[key]()
    samples = {k: [] for k in keys}
    for _ in range(100):
        for key in rng.permutation(keys):
            start = time.perf_counter()
            calls[key]()
            samples[key].append((time.perf_counter()-start)*1000)
    result = {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}
              for k,v in samples.items()}
    write_json(out, {"lock_sha256": sha256(LOCK), "batch": 1, "warmup_rounds": 15,
                     "rounds": 100, "seed": 2026, "tensorflow": tf.__version__,
                     "scope": "Interleaved synchronized GPU calls on predecoded audit input. "
                              "Two-stage includes validator and all three selected graders, "
                              "excludes file I/O, resizing and CPU blending.",
                     "timings": result})
    print("Saved", out)


if __name__ == "__main__":
    main()
