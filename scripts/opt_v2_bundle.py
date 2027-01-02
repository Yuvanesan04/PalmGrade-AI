"""Package selected experimental weights without copying original models."""
import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from palmgrade.optimisation_v2 import RESULTS, MODELS, read_json, sha256, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    a = p.parse_args()
    if a.archive.exists() or (RESULTS/"checkpoint_bundle.json").exists():
        raise FileExistsError("Preserve the existing bundle")
    lock = read_json(RESULTS/"locked_selection.json")
    files = []
    for name in MODELS:
        c = lock["selected"][name]
        if c["trial"] == "original":
            continue
        d = c["details"]
        path = a.workdir/c["trial"]/d["weights_file"]
        if sha256(path) != d["weights_sha256"]:
            raise ValueError("Checkpoint changed: " + name)
        files.append((path, "runs/"+c["trial"]+"/"+d["weights_file"]))
        for file in ("config.json", "complete.json"):
            files.append((RESULTS/"trials"/c["trial"]/file, "results/trials/"+c["trial"]+"/"+file))
    files.append((RESULTS/"locked_selection.json", "results/locked_selection.json"))
    a.archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.archive, "x", compression=zipfile.ZIP_STORED) as z:
        for path, name in files:
            z.write(path, name)
    write_json(RESULTS/"checkpoint_bundle.json", {"filename": a.archive.name,
               "bytes": a.archive.stat().st_size, "sha256": sha256(a.archive),
               "members": [n for _, n in files],
               "note": "Local archive. Restore runs/ entries into the work directory. "
                       "Original checkpoints remain required and are excluded."})
    print("Saved", a.archive)


if __name__ == "__main__":
    main()
