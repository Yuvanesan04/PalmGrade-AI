"""Export the validation-selected model for deployment."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tensorflow as tf
import palmgrade.models  # Register custom layers.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release-base", required=True, help="HTTPS release download directory")
    args = p.parse_args()
    if not args.release_base.startswith("https://"):
        p.error("Release URL must use HTTPS")
    name = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["selected"]
    if name not in palmgrade.models.MODEL_NAMES:
        raise ValueError("Invalid selected model")
    model = tf.keras.models.load_model(str(ROOT / "runs" / name / "best.h5"), compile=False)
    folder = ROOT / "deployment"
    folder.mkdir(exist_ok=True)
    file = folder / f"palmgrade-{name}.h5"
    model.save(str(file), include_optimizer=False)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    manifest = {"model": name, "url": args.release_base.rstrip("/") + "/" + file.name,
                "sha256": digest, "bytes": file.stat().st_size}
    (ROOT / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(file)


if __name__ == "__main__":
    main()
