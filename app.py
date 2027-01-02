"""PalmGrade AI Streamlit dashboard."""
import base64,io,json,re,sys,time
from pathlib import Path
import streamlit as st
from PIL import Image,ImageOps,UnidentifiedImageError

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from palmgrade.data import DISPLAY_NAMES
from palmgrade.artifacts import resolve_model
from palmgrade.validator import resolve_validator,load_threshold,image_tensor,accepted_probability,GRADE_MIN_CONFIDENCE

st.set_page_config(page_title="PalmGrade AI",page_icon="🌴",layout="wide")
hero_html=(ROOT/"docs/index.html").read_text(encoding="utf-8").split("<!-- palm-art:start -->",1)[1].split("<!-- palm-art:end -->",1)[0]
hero_html="".join(line.strip() for line in hero_html.splitlines())
ambient=(ROOT/"docs/ambient.css").read_text(encoding="utf-8")
hero_css=ambient[ambient.index(".palm-hero {"):]
# Streamlit sanitises inline custom properties on the decorative fruit elements.
fruit_positions=re.findall(r'<i class="palm-fruit [^"]+" style="([^"]+)">',hero_html)
hero_css+="\n"+"\n".join(f".palm-fruit:nth-child({i}){{{position}}}" for i,position in enumerate(fruit_positions,1))
tree=base64.b64encode((ROOT/"docs/palm-tree.svg").read_bytes()).decode("ascii")
st.markdown("""
<style>
.stApp {background:#f7f9f5;color:#17382a}
.hero {background:linear-gradient(110deg,#103d29,#28744a);color:white;padding:1.6rem 2rem;border-radius:16px;margin-bottom:1rem}
.hero h1 {color:white;margin:0;font-size:2.3rem}
.stApp [data-testid="stMetric"],
.stApp [data-testid="stExpander"] {
  background: #f7f9f5;
  border-radius: 12px;
  box-shadow: inset 0 0 0 1px #dbe5d9;
}
@supports (backdrop-filter: blur(4px)) {
  .stApp [data-testid="stMetric"],
  .stApp [data-testid="stExpander"] {
    background: rgba(255,255,255,.82);
    backdrop-filter: blur(4px);
  }
}
.stApp [data-testid="stExpander"] details[open] > div {
  animation: palm-dropdown-in 190ms cubic-bezier(.2,.7,.2,1) both;
}
@keyframes palm-dropdown-in {
  from { opacity:0; transform:translateY(-5px); }
  to { opacity:1; transform:translateY(0); }
}
@media (prefers-reduced-motion:reduce) {
  .stApp [data-testid="stMetric"], .stApp [data-testid="stExpander"] {
    transform:none; transition:none; backdrop-filter:none; background:#f7f9f5;
  }
  .stApp [data-testid="stExpander"] details[open] > div { animation:none; }
}
@media (prefers-reduced-transparency:reduce) {
  .stApp [data-testid="stMetric"], .stApp [data-testid="stExpander"] {
    backdrop-filter:none; background:#f7f9f5;
  }
}
""" + hero_css + """
.stApp .hero-wrap {min-height:140px}
.stApp .palm-hero {background:linear-gradient(110deg,#103d29,#28744a)}
.stApp .hero-copy h1 {color:white}
.stApp .hero-copy p {color:#e1f1df}
@supports (animation-timeline: scroll()) {
  @media (prefers-reduced-motion:no-preference) {
    .stApp .palm-art {animation: palm-scroll 1s linear both; animation-timeline: scroll(nearest block)}
    @keyframes palm-scroll {
      from {transform:rotateZ(0deg) scale(1)}
      to {transform:rotateZ(26deg) scale(1.16)}
    }
  }
}
</style>
""" + '<style>.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.12;background:url(data:image/svg+xml;base64,' + tree + ') left bottom / 220px auto no-repeat}</style>'
    + '<div class="hero palm-hero"><div class="hero-wrap"><div class="hero-copy"><h1>PalmGrade AI</h1><p class="byline">By Yuvanesan Vijayan</p><p>Oil palm fruit ripeness classification · Agricultural quality assessment</p></div>'
    + hero_html + '</div></div>',unsafe_allow_html=True)

@st.cache_resource
def load_validator():
    import tensorflow as tf
    return tf.keras.models.load_model(str(resolve_validator(ROOT)),compile=False),load_threshold(ROOT)

@st.cache_resource
def load_grader():
    import tensorflow as tf
    import palmgrade.models
    return tf.keras.models.load_model(str(resolve_model(ROOT)),compile=False)

def read_image(upload):
    if upload.size>15*1024*1024: raise ValueError("Image exceeds the 15 MB limit.")
    with Image.open(io.BytesIO(upload.getvalue())) as im:
        if im.width*im.height>25_000_000: raise ValueError("Image exceeds the 25 megapixel limit.")
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")

left,right=st.columns(2,gap="large")
with left:
    st.subheader("Fruit image")
    source=st.radio("Input source",["Upload image","Camera","Examples"],horizontal=True)
    image=None
    if source=="Examples":
        st.caption("Source-labelled demonstration crops")
        sample_files=["immature.jpg","partially-ripe.jpg","fully-ripe.jpg","overripe.jpg","decayed.jpg","non-fruit.png"]
        sample_labels=list(DISPLAY_NAMES)+["Non-fruit document"]
        for idx,col in enumerate(st.columns(6)):
            with col:
                with Image.open(ROOT/"docs/samples"/sample_files[idx]) as sample:
                    st.image(sample.convert("RGB"),use_container_width=True)
                if st.button(sample_labels[idx],key="example_"+str(idx)):
                    st.session_state["example_index"]=idx
        idx=st.session_state.get("example_index",0)
        with Image.open(ROOT/"docs/samples"/sample_files[idx]) as im: image=im.convert("RGB")
        st.caption("Demo crops from Kamal et al., CC BY 4.0. Split membership is unverified.")
    else:
        upload=(st.file_uploader("Choose a JPEG or PNG image",type=["jpg","jpeg","png"])
                if source=="Upload image" else st.camera_input("Capture a fruit image"))
        if upload is not None:
            try: image=read_image(upload)
            except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as exc:
                st.error(f"Unable to read image. {exc}")
    if image is not None: st.image(image,caption="Input preview",use_container_width=True)
with right:
    st.subheader("Ripeness prediction")
    if image is None: st.info("Provide an image to run classification.")
    else:
        try:
            import numpy as np
            validator,threshold=load_validator()
            x=image_tensor(image)
            score,accepted=accepted_probability(validator(x,training=False).numpy(),threshold)
            if not accepted:
                st.warning("Image rejected or uncertain. No ripeness grade is available.")
            else:
                grader=load_grader()
                start=time.perf_counter()
                probs=grader(x,training=False).numpy()[0]
                if not np.isfinite(probs).all(): raise ValueError("Invalid grader output")
                elapsed=(time.perf_counter()-start)*1000
                if float(probs.max())<GRADE_MIN_CONFIDENCE:
                    st.warning("Grade confidence is low. No ripeness grade is available.")
                    st.stop()
                idx=int(probs.argmax())
                st.metric("Predicted class",DISPLAY_NAMES[idx])
                a,b=st.columns(2)
                a.metric("Grade confidence",f"{probs[idx]:.1%}")
                b.metric("Grader time",f"{elapsed:.1f} ms")
                st.caption(f"Validator score {score:.1%}")
                if probs[idx]<.60: st.warning("Low grade confidence. Seek human review.")
                st.bar_chart({name:[float(p)] for name,p in zip(DISPLAY_NAMES,probs)})
        except Exception:
            st.error("Classification unavailable. The validator and grader must both load successfully.")

with st.expander("Model information and evaluation"):
    result=json.loads((ROOT/"results/test_summary.json").read_text(encoding="utf-8"))["models"]["resnet50"]
    st.write(f"Original single-stage ResNet50 test accuracy {result['accuracy']:.2%}")
    metrics=ROOT/"results/validator_v1/metrics.json"
    if metrics.exists():
        m=json.loads(metrics.read_text(encoding="utf-8"))
        st.write(f"Two-stage held-out accuracy {m['end_to_end']['accuracy']:.2%}")
st.caption("Independent challenge · 2 of 5 valid Commons bunch images passed. Genuine bunches can be rejected.")
with st.expander("System limitations"):
    st.write("Scores may be poorly calibrated. Unseen farms, lighting and backgrounds can affect results. "
             "The validator can accept unrelated images or reject genuine bunches. Verify uncertain grades with a human.")
