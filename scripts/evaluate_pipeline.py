"""Evaluate the frozen two-stage pipeline on held-out data. Never calibrates."""
import argparse,csv,hashlib,json,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
from train_validator import read_rows,dataset
from palmgrade.data import load_manifest,DISPLAY_NAMES
from palmgrade.artifacts import resolve_model
from palmgrade.validator import GRADE_MIN_CONFIDENCE
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def binary(truth,accepted):
    cm=confusion_matrix(truth,accepted,labels=[0,1])
    tn,fp,fn,tp=map(int,cm.ravel())
    return {"n":len(truth),"accuracy":float(accuracy_score(truth,accepted)),
            "precision":tp/(tp+fp) if tp+fp else 0.,"recall":tp/(tp+fn) if tp+fn else 0.,
            "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,"confusion_matrix_labels":[0,1],
            "confusion_matrix":cm.tolist(),"false_acceptance_rate":fp/(fp+tn) if fp+tn else None,
            "false_rejection_rate":fn/(fn+tp) if fn+tp else None}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"runs/validator_v1")
    p.add_argument("--out",type=Path,default=ROOT/"results/validator_v1")
    a=p.parse_args()
    c=json.loads((a.run/"calibration.json").read_text(encoding="utf-8"))
    if sha(a.run/"best.h5")!=c["model_sha256"]: raise ValueError("Frozen model mismatch")
    if a.out.exists(): raise FileExistsError("Held-out evaluation exists. Use a new output directory for audit reruns.")
    tf.keras.utils.set_random_seed(42)
    validator=tf.keras.models.load_model(str(a.run/"best.h5"),compile=False)
    import palmgrade.models
    grader=tf.keras.models.load_model(str(resolve_model(ROOT)),compile=False)
    rows=[r for r in read_rows() if r["split"]=="test"]
    ds=dataset(rows,"test",24,42)
    lookup={r["path"]:r["label"] for r in load_manifest(ROOT/"manifests/split_v1.csv")}
    records=[]; pos=0
    for x,y in ds:
        x=x.numpy(); scores=validator(x,training=False).numpy().reshape(-1)
        accepted=scores>=c["threshold"]
        grades=np.full(len(x),5,dtype=int)
        confidence=np.zeros(len(x),dtype=float)
        if accepted.any():
            probabilities=grader(x[accepted],training=False).numpy()
            confidence[accepted]=probabilities.max(axis=1)
            confident=confidence[accepted]>=GRADE_MIN_CONFIDENCE
            grades[np.flatnonzero(accepted)[confident]]=probabilities[confident].argmax(axis=1)
        for j in range(len(x)):
            r=rows[pos+j]; key=r["path"].removeprefix("Dataset/Images/")
            label=int(lookup[key]) if int(r["label"]) else 6
            records.append({"path":r["path"],"category":r["category"],"truth":label,
                            "valid_probability":float(scores[j]),"accepted":bool(accepted[j]),"grade_confidence":float(confidence[j]),"grade_abstained":bool(accepted[j] and grades[j]==5),"prediction":int(grades[j])})
        pos+=len(x)
    if pos!=len(rows): raise RuntimeError("Incomplete evaluation")
    truth=np.array([r["truth"] for r in records]); pred=np.array([r["prediction"] for r in records])
    bt=truth!=6; ba=np.array([r["accepted"] for r in records])
    # Map invalid ground truth to the rejection output for end-to-end scoring.
    et=np.where(truth==6,5,truth)
    categories={}
    for cat in sorted(set(r["category"] for r in records)):
        subset=[r for r in records if r["category"]==cat]
        categories[cat]={"n":len(subset),"accepted":sum(r["accepted"] for r in subset),
                         "acceptance_rate":sum(r["accepted"] for r in subset)/len(subset)}
        if cat=="oil_palm":
            categories[cat]["grade_correct"]=sum(r["truth"]==r["prediction"] for r in subset)
    for i,name in enumerate(DISPLAY_NAMES):
        idx=truth==i
        categories[name]={"n":int(idx.sum()),"rejected":int(((pred==5)&idx).sum()),
                          "correct":int(((pred==i)&idx).sum())}
    names=list(DISPLAY_NAMES)+["Rejected / invalid"]
    result={"threshold":c["threshold"],"validator_sha256":c["model_sha256"],
            "binary":binary(bt.astype(int),ba.astype(int)),
            "grade_min_confidence":GRADE_MIN_CONFIDENCE,"end_to_end":{"n":len(et),"accuracy":float(accuracy_score(et,pred)),"labels":names,
                          "confusion_matrix":confusion_matrix(et,pred,labels=range(6)).tolist(),
                          "report":classification_report(et,pred,labels=range(6),target_names=names,output_dict=True,zero_division=0),
                          "valid_fruit_accuracy_including_rejections":float((pred[bt]==truth[bt]).mean())},
            "categories":categories,"note":"Invalid examples are Open Images validation images grouped by author; valid examples are the original fixed palm test split. The original 88.43% is a separate single-stage result."}
    a.out.mkdir(parents=True)
    (a.out/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    with (a.out/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print(json.dumps({k:result[k] for k in ("binary","categories")},indent=2))
    print("End-to-end accuracy",result["end_to_end"]["accuracy"])
if __name__=="__main__": main()
