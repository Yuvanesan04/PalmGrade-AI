"""Freeze a rejection threshold using validation data only."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from train_validator import read_rows,dataset
import numpy as np
import tensorflow as tf

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=ROOT/"runs/validator_v1/best.h5")
    p.add_argument("--max-far",type=float,default=.05)
    p.add_argument("--out",type=Path,default=ROOT/"runs/validator_v1/calibration.json")
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError("Calibration already frozen")
    if not 0<=a.max_far<1: raise ValueError("Invalid FAR limit")
    rows=[r for r in read_rows() if r["split"]=="validation"]
    model=tf.keras.models.load_model(str(a.model),compile=False)
    scores=model.predict(dataset(rows,"validation",24,42),verbose=0).reshape(-1)
    # dataset() preserves row order for validation.
    truth=np.array([int(r["label"]) for r in rows])
    if not np.isfinite(scores).all() or set(truth)!={0,1}: raise ValueError("Invalid validation data")
    unique=np.unique(scores.astype("float64"))
    candidates=np.unique(np.r_[0.,1.,(unique[:-1]+unique[1:])/2])
    feasible=[]
    for t in candidates:
        pred=scores.astype("float64")>=t
        far=float(pred[truth==0].mean()); tpr=float(pred[truth==1].mean())
        if far<=a.max_far: feasible.append((tpr,-far,-float(t)))
    if not feasible: raise ValueError("No threshold in [0,1] meets the validation FAR limit")
    tpr,negfar,negative_threshold=max(feasible)
    threshold=-negative_threshold
    result={"threshold":threshold,"max_validation_far":a.max_far,"validation_far":-negfar,
            "validation_valid_recall":tpr,"validation_count":len(rows),"model_sha256":sha(a.model),
            "selection":"maximise valid recall subject to empirical validation FAR limit; ties prefer lower FAR then lower midpoint threshold",
            "accept_rule":"valid_probability >= threshold"}
    a.out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
