"""Fail-closed validator loading and two-stage inference helpers."""
import hashlib,json,os,tempfile,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def resolve_validator(root):
    root=Path(root)
    manifest=json.loads((root/"validator_manifest.json").read_text(encoding="utf-8"))
    expected=manifest["sha256"]
    if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Invalid validator checksum")
    local=Path(os.environ.get("PALMGRADE_VALIDATOR_PATH",root/"runs/validator_v1/best.h5"))
    if local.is_file():
        if file_sha256(local)!=expected: raise ValueError("Local validator checksum mismatch")
        return local
    target=Path(tempfile.gettempdir())/("palmgrade-validator-"+expected+".h5")
    if target.is_file() and file_sha256(target)==expected: return target
    if not manifest["url"].startswith("https://github.com/Yuvanesan04/PalmGrade-AI/releases/download/"):
        raise ValueError("Invalid validator download URL")
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
            temp=Path(out.name)
            with urllib.request.urlopen(manifest["url"],timeout=120) as response:
                for chunk in iter(lambda:response.read(1024*1024),b""): out.write(chunk)
        if file_sha256(temp)!=expected: raise ValueError("Downloaded validator checksum mismatch")
        temp.replace(target)
        return target
    finally:
        if temp and temp.exists(): temp.unlink()

def load_threshold(root):
    config=json.loads((Path(root)/"validator_manifest.json").read_text(encoding="utf-8"))
    threshold=float(config["threshold"])
    if not np.isfinite(threshold) or not 0<=threshold<=1: raise ValueError("Invalid validator threshold")
    return threshold

def image_tensor(image):
    return np.asarray(image.convert("RGB").resize((224,224),Image.Resampling.BILINEAR),dtype=np.float32)[None,...]

def accepted_probability(value,threshold):
    score=float(np.asarray(value).reshape(-1)[0])
    if not np.isfinite(score) or not 0<=score<=1: raise ValueError("Invalid validator output")
    return score, score>=threshold

# Existing dashboard low-confidence warning cutoff, now used for abstention.
GRADE_MIN_CONFIDENCE = 0.60
