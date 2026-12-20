"""PalmGrade AI Streamlit dashboard."""
import io
import json
import os
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from palmgrade.data import DISPLAY_NAMES
from palmgrade.artifacts import resolve_model

st.set_page_config(page_title="PalmGrade AI", page_icon="🌴", layout="wide")
st.markdown("""
<style>
.stApp { background: #f7f9f5; color: #17382a; }
.hero {background: linear-gradient(110deg,#103d29,#28744a); color:white;
padding:1.6rem 2rem; border-radius:16px; margin-bottom:1rem}
.hero h1 {color:white; margin:0; font-size:2.3rem}
.hero p {margin:.3rem 0 0; color:#d9eedc}
</style>
<div class="hero"><h1>🌴 PalmGrade AI</h1>
<p>Oil palm fruit ripeness classification · Agricultural quality assessment</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    import tensorflow as tf
    import palmgrade.models  # Register the preprocessing layer for deserialization.
    return tf.keras.models.load_model(str(resolve_model(ROOT)), compile=False)


def read_image(upload):
    if upload.size > 15 * 1024 * 1024:
        raise ValueError("Image exceeds the 15 MB limit.")
    with Image.open(io.BytesIO(upload.getvalue())) as im:
        if im.width * im.height > 25_000_000:
            raise ValueError("Image exceeds the 25 megapixel limit.")
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")


selection_path = ROOT / "results" / "selection.json"
summary_path = ROOT / "results" / "test_summary.json"
selected = None
if selection_path.exists():
    selected = json.loads(selection_path.read_text(encoding="utf-8"))["selected"]
model_path = Path(os.environ.get("PALMGRADE_MODEL_PATH", str(ROOT / "runs" / str(selected) / "best.h5")))

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Fruit image")
    source = st.radio("Input source", ["Upload image", "Camera"], horizontal=True)
    upload = (st.file_uploader("Choose a JPEG or PNG image", type=["jpg", "jpeg", "png"])
              if source == "Upload image" else st.camera_input("Capture a fruit image"))
    image = None
    if upload is not None:
        try:
            image = read_image(upload)
            st.image(image, caption="Input preview", use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f"Unable to read image. {exc}")
with right:
    st.subheader("Ripeness prediction")
    if not selected or not (model_path.is_file() or (ROOT / "model_manifest.json").is_file()):
        st.warning("Trained model unavailable. Configure the selected model before inference.")
    elif image is None:
        st.info("Provide an image to run classification.")
    else:
        try:
            import numpy as np
            import time
            model = load_model()
            x = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)[None, ...]
            model(x, training=False).numpy()  # Warm up the model.
            start = time.perf_counter()
            probs = model(x, training=False).numpy()[0]
            elapsed = (time.perf_counter() - start) * 1000
            idx = int(probs.argmax())
            st.metric("Predicted class", DISPLAY_NAMES[idx])
            a, b = st.columns(2)
            a.metric("Confidence", f"{probs[idx]:.1%}")
            b.metric("Inference time", f"{elapsed:.1f} ms")
            if probs[idx] < 0.60:
                st.warning("Low confidence. Review the image and seek human grading.")
            st.caption("Class probabilities")
            st.bar_chart({name: [float(p)] for name, p in zip(DISPLAY_NAMES, probs)})
        except Exception as exc:
            st.error(f"Model inference failed. Check the model configuration. {exc}")

with st.expander("Model information and evaluation"):
    st.write("Selected backbone", selected or "Unspecified")
    if summary_path.exists() and selected:
        result = json.loads(summary_path.read_text(encoding="utf-8"))["models"][selected]
        st.write({"Test accuracy": f"{result['accuracy']:.2%}",
                  "Macro F1": f"{result['macro']['f1-score']:.3f}",
                  "Parameters": result["parameters"]})
    else:
        st.caption("Final test metrics are unavailable.")
with st.expander("System limitations"):
    st.write("Predictions depend on image quality, lighting and the training distribution. "
             "Confidence is a model score and may be poorly calibrated. Similar ripeness stages "
             "can be confused. Use this tool as decision support and verify uncertain grades. "
             "A single image cannot establish internal fruit quality.")

