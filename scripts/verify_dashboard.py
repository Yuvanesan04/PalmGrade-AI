"""Verify the exported model and Streamlit dashboard using a held-out image."""
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import tensorflow as tf
from PIL import Image
from streamlit.testing.v1 import AppTest
from palmgrade.data import load_manifest, DISPLAY_NAMES
import palmgrade.models


def main():
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    if app.exception:
        raise RuntimeError(str(app.exception))
    manifest=json.loads((ROOT/"model_manifest.json").read_text(encoding="utf-8"))
    file=ROOT/"deployment"/f"palmgrade-{manifest['model']}.h5"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==manifest["sha256"]
    model=tf.keras.models.load_model(str(file),compile=False)
    row=next(r for r in load_manifest(ROOT/"manifests"/"split_v1.csv") if r["split"]=="test")
    with Image.open(ROOT/"Dataset"/"Images"/row["path"]) as im:
        x=np.asarray(im.convert("RGB").resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)[None]
    prob=model(x,training=False).numpy()[0]
    assert np.isfinite(prob).all() and abs(float(prob.sum())-1)<1e-5
    print("Dashboard rendered without exceptions.")
    print("Held-out image:",row["path"],"prediction:",DISPLAY_NAMES[int(prob.argmax())],
          "confidence:",round(float(prob.max()),4))


if __name__=="__main__": main()
