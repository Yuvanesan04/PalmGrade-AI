"""Snapshot and verify original project assets without changing them."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from palmgrade.optimisation_v2 import RESULTS, MODELS, read_json, sha256, write_json


def assets():
    fixed = [ROOT/"runs"/n/"best.h5" for n in (*MODELS, "validator_v1")]
    fixed += [ROOT/"manifests"/"split_v1.csv", ROOT/"manifests"/"validator_v2.csv",
              ROOT/"validator_manifest.json", ROOT/"REPORT.md"]
    fixed += [p for folder in ("docs",) for p in (ROOT/folder).rglob("*") if p.is_file()]
    fixed += [p for p in (ROOT/"results").glob("*") if p.is_file()]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(fixed)) if p.is_file()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["snapshot", "verify"])
    a = p.parse_args()
    file = RESULTS/"original_asset_hashes.json"
    if a.action == "snapshot":
        if file.exists():
            raise FileExistsError("Preserve original snapshot")
        write_json(file, assets())
        print("Snapshot saved", file)
    else:
        expected = read_json(file)
        mismatches = [name for name, digest in expected.items()
                      if not (ROOT/name).is_file() or sha256(ROOT/name) != digest]
        write_json(RESULTS/"integrity_verification.json",
                   {"checked": len(expected), "unchanged": not mismatches, "mismatches": mismatches})
        if mismatches:
            raise RuntimeError("Original assets changed: " + ", ".join(mismatches))
        print("Verified", len(expected), "original assets")


if __name__ == "__main__":
    main()
