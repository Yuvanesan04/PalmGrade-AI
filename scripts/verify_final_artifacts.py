"""Verify deployed inference assets against the committed Git blobs."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PALMGRADE_FINAL_EVIDENCE", ROOT/"report_evidence/final_revision_v1"))
URL = "https://yuvanesan04.github.io/PalmGrade-AI/"
FILES = ("model.onnx", "validator.onnx", "palmgrade.js")


def stream_hash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024*1024), b""):
        h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--live-dir", type=Path, help="Previously downloaded live files")
    a = p.parse_args()
    target = OUT/"live_artifacts.json"
    if target.exists():
        raise FileExistsError("Preserve the live asset audit")
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        directory = a.live_dir or Path(temp)
        for name in FILES:
            live = directory/name
            if not a.live_dir:
                subprocess.run(["curl.exe", "-fsSL", "--retry", "2", "--max-time", "180",
                                URL+name, "-o", str(live)], check=True)
            with live.open("rb") as f:
                live_hash = stream_hash(f)
            proc = subprocess.Popen(["git", "show", "HEAD:docs/"+name], cwd=ROOT, stdout=subprocess.PIPE)
            git_hash = stream_hash(proc.stdout)
            if proc.wait() != 0:
                raise RuntimeError("Cannot read Git blob")
            results[name] = {"live_sha256": live_hash, "git_blob_sha256": git_hash,
                             "matches": live_hash == git_hash}
    passed = all(r["matches"] for r in results.values())
    target.write_text(json.dumps({"base_url": URL, "passed": passed, "files": results}, indent=2)+"\n",
                      encoding="utf-8")
    if not passed:
        raise SystemExit("Live asset mismatch")
    print("Verified live assets against Git blobs")


if __name__ == "__main__":
    main()
