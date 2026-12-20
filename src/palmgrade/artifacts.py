"""Resolve a trusted, checksum-pinned model artifact for deployment."""
import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path


def resolve_model(root):
    root = Path(root)
    selection = json.loads((root / "results" / "selection.json").read_text(encoding="utf-8"))["selected"]
    if selection not in ("resnet50", "mobilenetv2", "efficientnetb0"):
        raise ValueError("Invalid selected model")
    local = Path(os.environ.get("PALMGRADE_MODEL_PATH", root / "runs" / selection / "best.h5"))
    if local.is_file():
        return local
    manifest = json.loads((root / "model_manifest.json").read_text(encoding="utf-8"))
    if manifest["model"] != selection or not manifest["url"].startswith("https://"):
        raise ValueError("Model artifact does not match the selection")
    target = Path(tempfile.gettempdir()) / ("palmgrade-" + manifest["sha256"] + ".h5")
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    if target.exists() and digest(target) == manifest["sha256"]:
        return target
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with urllib.request.urlopen(manifest["url"], timeout=120) as response:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    temp.write(block)
        except Exception:
            temp.close()
            temp_path.unlink(missing_ok=True)
            raise
    if digest(temp_path) != manifest["sha256"]:
        temp_path.unlink()
        raise ValueError("Downloaded model checksum mismatch")
    temp_path.replace(target)
    return target
