"""Compare study images with prior validator data using SHA-256 and 64-bit dHash."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def dhash(path):
    with Image.open(path) as image:
        pixels = list(ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum((pixels[y*9+x] > pixels[y*9+x+1]) << (y*8+x)
               for y in range(8) for x in range(8))


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "results/inference_study_v1")
    args = parser.parse_args()
    prior = {}
    for manifest in ("validator_v2.csv", "validator_commons_v1.csv"):
        for row in read(ROOT / "manifests" / manifest):
            prior[row["path"]] = row["sha256"]
    fingerprints = [(name, sha, dhash(ROOT / name)) for name, sha in prior.items()]
    matches = []
    current = []
    for row in read(args.study / "image_manifest.csv"):
        path = args.study / row["path"]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != row["sha256"]:
            raise ValueError("Checksum mismatch: " + row["id"])
        value = dhash(path)
        for name, old_sha, old in fingerprints + current:
            distance = (value ^ old).bit_count()
            if sha == old_sha or distance <= 4:
                matches.append({"study_id": row["id"], "other": name, "dhash_distance": distance,
                                "sha256_equal": sha == old_sha})
        current.append((row["id"], sha, value))
    result = {"prior_images": len(fingerprints), "study_images": len(current),
              "dhash_max_distance": 4, "matches": matches}
    (args.study / "duplicate_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
