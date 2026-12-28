"""Evaluate the independent Commons challenge after freezing the validator."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
from palmgrade.artifacts import resolve_model
from palmgrade.validator import image_tensor,GRADE_MIN_CONFIDENCE
from evaluate_pipeline import binary,sha
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,default=ROOT/"runs/validator_v1")
    a=p.parse_args()
    c=json.loads((a.run/"calibration.json").read_text(encoding="utf-8"))
    if sha(a.run/"best.h5")!=c["model_sha256"]: raise ValueError("Frozen model mismatch")
    out=ROOT/"results/validator_v1/external.json"
    if out.exists(): raise FileExistsError(out)
    validator=tf.keras.models.load_model(str(a.run/"best.h5"),compile=False)
    import palmgrade.models
    grader=tf.keras.models.load_model(str(resolve_model(ROOT)),compile=False)
    with (ROOT/"manifests/validator_commons_v1.csv").open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    records=[]
    for r in rows:
        if r["split"]!="test": continue
        path=ROOT/r["path"]
        if sha(path)!=r["sha256"]: raise ValueError("Challenge checksum mismatch")
        with Image.open(path) as im: x=image_tensor(im)
        score=float(validator(x,training=False).numpy().reshape(-1)[0])
        accepted=score>=c["threshold"]
        probs=grader(x,training=False).numpy()[0] if accepted else None
        grade=int(probs.argmax()) if accepted and float(probs.max())>=GRADE_MIN_CONFIDENCE else None
        records.append({"path":r["path"],"label":int(r["label"]),"score":score,"accepted":accepted,"grade":grade})
    result={"source":"Wikimedia Commons, manually reviewed test-only images","threshold":c["threshold"],
            "binary":binary(np.array([r["label"] for r in records]),np.array([r["accepted"] for r in records])),
            "records":records,"limitation":"Small convenience sample, several related photographers. No verified ripeness labels, so grade accuracy is unavailable."}
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result["binary"],indent=2))
if __name__=="__main__": main()
