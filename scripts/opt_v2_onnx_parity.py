"""Export temporary inference graphs and check TensorFlow/ONNX on selection images."""
import argparse
import gc
import os
import sys
from pathlib import Path

os.environ["TF_CUDNN_USE_AUTOTUNE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
import tensorflow as tf
import onnxruntime as ort
import tf2onnx
from opt_v2_train import configure_gpu, dataset
from palmgrade.optimisation_v2 import MODELS, RESULTS, partition, sha256, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True, type=Path)
    a = parser.parse_args()
    configure_gpu()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    a.workdir.mkdir(parents=True, exist_ok=True)
    out = RESULTS/"onnx_parity.json"
    if out.exists():
        raise FileExistsError("Preserve parity evidence")
    rows = partition()["select"][:32]
    batches = [x.numpy() for x, _ in dataset(rows, 224, 4)]
    report = {}
    for name in MODELS:
        path = ROOT/"runs"/name/"best.h5"
        model = tf.keras.models.load_model(str(path), compile=False)
        spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="rgb_0_255"),)
        graph, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)
        target = a.workdir/(name+".onnx")
        target.write_bytes(graph.SerializeToString())
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        sessions = {"temporary": session}
        if name == "resnet50":
            sessions["deployed"] = ort.InferenceSession(str(ROOT/"docs"/"model.onnx"),
                                                         providers=["CPUExecutionProvider"])
        checks = {}
        for graph_name, runtime in sessions.items():
            maxerr, agree, close = 0., 0, True
            for x in batches:
                p = model(x, training=False).numpy()
                q = runtime.run(None, {runtime.get_inputs()[0].name: x})[0]
                maxerr = max(maxerr, float(np.max(np.abs(p-q))))
                agree += int((p.argmax(1) == q.argmax(1)).sum())
                close = close and bool(np.allclose(p, q, atol=1e-4, rtol=1e-3))
            checks[graph_name] = {"max_absolute_error": maxerr,
                                  "argmax_agreement": agree / sum(len(x) for x in batches),
                                  "allclose_atol_1e-4_rtol_1e-3": close}
        report[name] = {"n": sum(len(x) for x in batches), "checks": checks,
                        "tensorflow_tf32": False, "checkpoint_sha256": sha256(path),
                        "temporary_onnx_sha256": sha256(target), "opset": 13}
        del model, session, graph
        tf.keras.backend.clear_session()
        gc.collect()
        print(name, report[name], flush=True)
    write_json(out, report)


if __name__ == "__main__":
    main()
