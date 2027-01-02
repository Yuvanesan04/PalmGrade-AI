"""Evaluate frozen validator and graders on a separately curated image manifest."""
import argparse,csv,hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from palmgrade.validator import GRADE_MIN_CONFIDENCE
from palmgrade.data import DISPLAY_NAMES

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rate(n,d): return n/d if d else None
def wilson(n,d):
    if not d: return None
    z=1.95996398454;p=n/d;den=1+z*z/d
    mid=(p+z*z/(2*d))/den
    half=z*math.sqrt(p*(1-p)/d+z*z/(4*d*d))/den
    return [max(0.,mid-half),min(1.,mid+half)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--study",type=Path,default=ROOT/"results/inference_study_v1")
    a=p.parse_args();out=a.study.resolve()
    if (out/"independent_predictions.csv").exists(): raise FileExistsError("Preserve existing evaluation")
    with (out/"image_manifest.csv").open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError("Empty manifest")
    for r in rows:
        if sha(out/r["path"])!=r["sha256"]: raise ValueError("Image checksum mismatch: "+r["path"])
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE","1")
    import numpy as np
    import tensorflow as tf
    from PIL import Image,ImageOps
    import palmgrade.models
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus=tf.config.list_physical_devices("GPU")
    if not gpus: raise RuntimeError("GPU required")
    for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
    tf.config.experimental.enable_tensor_float_32_execution(True)
    config=json.loads((ROOT/"validator_manifest.json").read_text(encoding="utf-8"))
    vp=ROOT/"runs/validator_v1/best.h5"
    if sha(vp)!=config["sha256"]: raise ValueError("Validator checksum mismatch")
    arrays=[]
    for r in rows:
        with Image.open(out/r["path"]) as im:
            im=ImageOps.exif_transpose(im).convert("RGB").resize((224,224),Image.Resampling.BILINEAR)
            arrays.append(np.asarray(im,dtype=np.float32))
    x=np.stack(arrays)
    with tf.device("/GPU:0"):
        validator=tf.keras.models.load_model(str(vp),compile=False)
        scores=np.concatenate([validator(x[i:i+16],training=False).numpy().reshape(-1)
                               for i in range(0,len(x),16)])
    if not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any(): raise ValueError("Invalid validator scores")
    accepted=scores>=config["threshold"]
    del validator
    tf.keras.backend.clear_session()
    records=[{"id":r["id"],"category":r["category"],"valid":int(r["valid"]),
              "validator_score":float(s),"validator_accepted":bool(ok)}
             for r,s,ok in zip(rows,scores,accepted)]
    hashes={"validator":sha(vp)}
    for name in ("resnet50","mobilenetv2","efficientnetb0"):
        path=ROOT/"runs"/name/"best.h5";hashes[name]=sha(path)
        with tf.device("/GPU:0"):
            model=tf.keras.models.load_model(str(path),compile=False)
            probs=np.concatenate([model(x[idx],training=False).numpy()
                for idx in np.array_split(np.flatnonzero(accepted),max(1,math.ceil(int(accepted.sum())/16))) if len(idx)],axis=0) if accepted.any() else np.empty((0,5))
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1,atol=1e-3):
            raise ValueError("Invalid grader probabilities")
        j=0
        for rec,ok in zip(records,accepted):
            rec[name+"_score"]=None;rec[name+"_grade"]=None
            if ok:
                prob=probs[j];j+=1;score=float(prob.max())
                rec[name+"_score"]=score
                if score>=GRADE_MIN_CONFIDENCE:rec[name+"_grade"]=DISPLAY_NAMES[int(prob.argmax())]
        del model
        tf.keras.backend.clear_session()
    for name in ("resnet50","mobilenetv2","efficientnetb0"):
        if sha(ROOT/"runs"/name/"best.h5")!=hashes[name]: raise RuntimeError("Checkpoint changed")
    with (out/"independent_predictions.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    truth=np.array([r["valid"] for r in records],dtype=bool)
    tn=int((~truth & ~accepted).sum());fp=int((~truth & accepted).sum())
    fn=int((truth & ~accepted).sum());tp=int((truth & accepted).sum())
    categories={}
    for cat in sorted(set(r["category"] for r in records)):
        rr=[r for r in records if r["category"]==cat]
        n=len(rr);k=sum(r["validator_accepted"] for r in rr)
        categories[cat]={"n":n,"accepted":k,"acceptance_rate":k/n,"wilson95":wilson(k,n)}
    grades={}
    for name in ("resnet50","mobilenetv2","efficientnetb0"):
        grades[name]={"valid_grades_issued":sum(r["valid"]==1 and r[name+"_grade"] is not None for r in records),
                      "invalid_grades_issued":sum(r["valid"]==0 and r[name+"_grade"] is not None for r in records),
                      "grade_distribution":dict(Counter(r[name+"_grade"] for r in records if r[name+"_grade"] is not None))}
    summary={"n":len(records),"threshold":config["threshold"],"grade_min_confidence":GRADE_MIN_CONFIDENCE,
             "manifest_sha256":sha(out/"image_manifest.csv"),"checkpoint_sha256":hashes,
             "confusion_matrix_labels":["invalid","valid"],"confusion_matrix":[[tn,fp],[fn,tp]],
             "accuracy":(tn+tp)/len(records),"precision":rate(tp,tp+fp),"recall":rate(tp,tp+fn),
             "f1":rate(2*tp,2*tp+fp+fn),"false_acceptance_rate":rate(fp,fp+tn),
             "false_rejection_rate":rate(fn,fn+tp),"far_wilson95":wilson(fp,fp+tn),
             "frr_wilson95":wilson(fn,fn+tp),"categories":categories,"grader_outputs":grades,
             "limitation":"Convenience sample. Ripeness ground truth was not verified, so grade accuracy is unavailable."}
    (out/"independent_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
