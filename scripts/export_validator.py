"""Export validator to ONNX and check agreement on validation images."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from train_validator import read_rows,dataset
import numpy as np
import tensorflow as tf
import tf2onnx,onnxruntime as ort

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=ROOT/"runs/validator_v1/best.h5")
    p.add_argument("--calibration",type=Path,default=ROOT/"runs/validator_v1/calibration.json")
    a=p.parse_args()
    c=json.loads(a.calibration.read_text(encoding="utf-8"))
    if hashlib.sha256(a.model.read_bytes()).hexdigest()!=c["model_sha256"]: raise ValueError("Calibration model mismatch")
    model=tf.keras.models.load_model(str(a.model),compile=False)
    out=ROOT/"docs/validator.onnx"
    spec=(tf.TensorSpec((None,224,224,3),tf.float32,name="rgb"),)
    tf2onnx.convert.from_keras(model,input_signature=spec,opset=13,output_path=str(out))
    session=ort.InferenceSession(str(out),providers=["CPUExecutionProvider"])
    all_rows=[r for r in read_rows() if r["split"]=="validation"]
    order=lambda r:hashlib.sha256(r["path"].encode()).hexdigest()
    rows=[]
    for label in ("0","1"):
        rows.extend(sorted([r for r in all_rows if r["label"]==label],key=order)[:48])
    ds=dataset(rows,"validation",16,42)
    errors=[]; agreements=[]; n=0
    for x,_ in ds:
        x=x.numpy(); ref=model(x,training=False).numpy().reshape(-1)
        got=session.run(None,{session.get_inputs()[0].name:x})[0].reshape(-1)
        errors.extend(np.abs(ref-got).tolist()); agreements.extend(((ref>=c["threshold"])==(got>=c["threshold"])).tolist()); n+=len(ref)
    if not errors or max(errors)>1e-4 or not all(agreements): raise RuntimeError("ONNX parity failed")
    config={"threshold":c["threshold"],"validator_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
            "keras_sha256":c["model_sha256"],"validation_parity":{"samples":n,"max_absolute_error":max(errors),
            "mean_absolute_error":float(np.mean(errors)),"decision_agreement":float(np.mean(agreements))}}
    (ROOT/"docs/validator.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    print(json.dumps(config,indent=2))
if __name__=="__main__": main()
