"""Export the selected model to ONNX and verify numerical parity."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import tensorflow as tf
import tf2onnx
import onnxruntime as ort
from palmgrade.data import load_manifest
import palmgrade.models


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=ROOT/"Dataset"/"Images")
    args=p.parse_args()
    name=json.loads((ROOT/"results"/"selection.json").read_text(encoding="utf-8"))["selected"]
    if name not in palmgrade.models.MODEL_NAMES:
        raise ValueError("Invalid selection")
    model=tf.keras.models.load_model(str(ROOT/"runs"/name/"best.h5"),compile=False)
    spec=(tf.TensorSpec([None,224,224,3],tf.float32,name="rgb_0_255"),)
    @tf.function(input_signature=spec)
    def infer(x):
        return tf.identity(model(x,training=False),name="probabilities")
    dest=ROOT/"docs"/"model.onnx"
    tf2onnx.convert.from_function(infer,input_signature=spec,opset=15,output_path=str(dest))
    rows=load_manifest(ROOT/"manifests"/"split_v1.csv")
    row=next(r for r in rows if r["split"]=="validation")
    image=tf.io.decode_jpeg(tf.io.read_file(str(args.dataset/row["path"])),channels=3)
    x=tf.clip_by_value(tf.image.resize(tf.cast(image,tf.float32),(224,224),antialias=True),0,255).numpy()[None]
    expected=model(x,training=False).numpy()
    session=ort.InferenceSession(str(dest),providers=["CPUExecutionProvider"])
    actual=session.run(None,{session.get_inputs()[0].name:x})[0]
    np.testing.assert_allclose(expected,actual,rtol=1e-3,atol=1e-4)
    result=json.loads((ROOT/"results"/"test_summary.json").read_text(encoding="utf-8"))["models"][name]
    metrics={"model":name,"accuracy":result["accuracy"],"macro_f1":result["macro"]["f1-score"],
             "parameters":result["parameters"]}
    (ROOT/"docs"/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print("ONNX parity maximum absolute error",float(np.max(np.abs(expected-actual))))


if __name__=="__main__": main()
