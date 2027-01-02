"""Restore licensed study images from the frozen manifest and verify SHA-256."""
import argparse
import csv
import hashlib
import io
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def prepare(raw, source):
    with Image.open(io.BytesIO(raw)) as image:
        if source == "iNaturalist":
            image = image.convert("RGB")
            staging = io.BytesIO()
            image.save(staging, format="JPEG", quality=95)
        elif source == "Wikimedia Commons":
            image = image.convert("RGB")
            image.thumbnail((700, 700))
            staging = io.BytesIO()
            image.save(staging, format="JPEG", quality=92)
        else:
            staging = io.BytesIO(raw)
    staging.seek(0)
    with Image.open(staging) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((700, 700))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=92, subsampling=0)
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "results/inference_study_v1")
    args = parser.parse_args()
    with (args.study / "image_manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = args.study / row["path"]
        if path.exists():
            data = path.read_bytes()
        else:
            for attempt in range(3):
                try:
                    request = urllib.request.Request(row["file_url"], headers={"User-Agent": "PalmGradeResearch/1.0"})
                    with urllib.request.urlopen(request, timeout=90) as response:
                        data = prepare(response.read(), row["source"])
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Checksum mismatch: " + row["id"])
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print("Verified", len(rows), "images")


if __name__ == "__main__":
    main()
