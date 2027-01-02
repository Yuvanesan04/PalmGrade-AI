"""Compare frozen graders on validation only, check ONNX parity and audit perturbations."""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opt_v2_train import configure_gpu, dataset, predict
from palmgrade.optimisation_v2 import (
    RESULTS, MODELS, MANIFEST, metrics, partition, sha256, temperature, write_json,
)


def fit_temperature(y, p):
    objective = lambda t: metrics(y, temperature(p, t))["nll"]
    return float(minimize_scalar(objective, bounds=(.25, 5), method="bounded").x)


def timing(model, sample):
    for _ in range(10):
        model(sample, training=False).numpy()
    ms = []
    for _ in range(30):
        start = time.perf_counter()
        model(sample, training=False).numpy()
        ms.append((time.perf_counter()-start)*1000)
    return {"batch": 1, "warmup": 10, "calls": 30, "median_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95))}


def perturb(x, name):
    if name == "dark": return tf.clip_by_value(x * .75, 0, 255)
    if name == "bright": return tf.clip_by_value(x * 1.25, 0, 255)
    if name == "low_contrast": return tf.clip_by_value(tf.image.adjust_contrast(x, .75), 0, 255)
    if name == "blur":
        k = tf.constant([[1.,2.,1.],[2.,4.,2.],[1.,2.,1.]]) / 16.
        return tf.nn.depthwise_conv2d(x, tf.tile(k[:,:,None,None], [1,1,3,1]), [1,1,1,1], "SAME")
    if name == "angle_proxy":
        # Fixed 10-degree rotation about the centre, using output-to-input coordinates.
        angle = .1745329252
        c, s = float(np.cos(angle)), float(np.sin(angle))
        centre = (tf.cast(tf.shape(x)[1], tf.float32)-1) / 2
        transform = tf.stack([c, -s, centre*(1-c+s), s, c, centre*(1-c-s), 0., 0.])
        return tf.raw_ops.ImageProjectiveTransformV3(
            images=x, transforms=transform[None], output_shape=tf.shape(x)[1:3],
            interpolation="BILINEAR", fill_mode="REFLECT", fill_value=0.)
    if name == "border_proxy":
        size = tf.shape(x)[1]
        coords = tf.range(size)
        inner = (coords >= size//12) & (coords < size-size//12)
        mask = inner[:,None] & inner[None,:]
        return tf.where(mask[None,:,:,None], x, tf.reduce_mean(x, axis=[1,2], keepdims=True))
    raise ValueError(name)


def main():
    configure_gpu()
    roles = partition()
    RESULTS.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for role, rr in roles.items():
        arrays[role+"_labels"] = np.array([int(r["label"]) for r in rr])
        arrays[role+"_paths"] = np.array([r["path"] for r in rr])
    report = {"split_sha256": sha256(MANIFEST), "roles": {k: len(v) for k,v in roles.items()},
              "selection_note": "Original checkpoints were selected using the original full validation split.",
              "models": {}}
    import onnxruntime as ort
    session = ort.InferenceSession(str(ROOT/"docs"/"model.onnx"), providers=["CPUExecutionProvider"])
    for name in MODELS:
        model_path = ROOT/"runs"/name/"best.h5"
        model = tf.keras.models.load_model(str(model_path), compile=False)
        info = {"checkpoint_sha256": sha256(model_path), "parameters": model.count_params(), "roles": {}}
        for role, rr in roles.items():
            if role == "audit":
                continue
            p = predict(model, rr)
            arrays[name+"_"+role] = p
            info["roles"][role] = metrics(arrays[role+"_labels"], p)
        temp = fit_temperature(arrays["calibrate_labels"], arrays[name+"_calibrate"])
        info["temperature"] = temp
        info["calibrated_selection"] = metrics(arrays["select_labels"], temperature(arrays[name+"_select"], temp))
        sample = next(iter(dataset(roles["select"][:1], 224, 1)))[0]
        info["gpu_timing"] = timing(model, sample)
        info["robustness"] = {}
        for condition in ("dark", "bright", "low_contrast", "blur", "angle_proxy", "border_proxy"):
            pred = []
            for x, _ in dataset(roles["select"], 224, 8):
                pred.append(model(perturb(x, condition), training=False).numpy())
            p = np.concatenate(pred)
            info["robustness"][condition] = metrics(arrays["select_labels"], p)
        if name == "resnet50":
            errors, agreements, close = [], [], True
            for x, _ in dataset(roles["select"][:32], 224, 4):
                raw = x.numpy()
                a = model(raw, training=False).numpy()
                b = session.run(None, {session.get_inputs()[0].name: raw})[0]
                errors.append(float(np.max(np.abs(a-b))))
                close = close and bool(np.allclose(a, b, atol=1e-4, rtol=1e-3))
                agreements.extend((a.argmax(1) == b.argmax(1)).tolist())
            info["onnx_parity"] = {"n": len(agreements), "max_abs_error": max(errors),
                                   "argmax_agreement": float(np.mean(agreements)),
                                   "atol_1e-4_rtol_1e-3_pass": close,
                                   "tensorflow_tf32": True,
                                   "onnx_sha256": sha256(ROOT/"docs"/"model.onnx"),
                                   "input": "RGB float32 0..255, TensorFlow antialiased resize"}
        report["models"][name] = info
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        print("Diagnosed", name, flush=True)
    ps = np.stack([arrays[n+"_select"].argmax(1) for n in MODELS])
    report["selection_disagreement"] = {f"{a}__{b}": float((ps[i]!=ps[j]).mean())
        for i,a in enumerate(MODELS) for j,b in enumerate(MODELS) if i<j}
    np.savez_compressed(RESULTS/"baseline_validation.npz", **arrays)
    write_json(RESULTS/"diagnostics.json", report)


if __name__ == "__main__":
    main()
