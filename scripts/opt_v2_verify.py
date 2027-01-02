"""Verify saved trial checkpoints and the locked result without new inference."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
from palmgrade.optimisation_v2 import (
    RESULTS, MANIFEST, MODELS, configs, metrics, partition, read_json, sha256, write_json,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workdir", required=True, type=Path)
    a = p.parse_args()
    lock_path = RESULTS/"locked_selection.json"
    lock = read_json(lock_path)
    final = read_json(RESULTS/"final_evaluation.json")
    if lock["split_sha256"] != sha256(MANIFEST) or final["lock_sha256"] != sha256(lock_path):
        raise ValueError("Manifest or lock mismatch")
    expected = list(configs()) + ["combined_"+n for n in MODELS]
    verified = {}
    for name in expected:
        folder = RESULTS/"trials"/name
        c = read_json(folder/"complete.json")
        file = a.workdir/name/c["weights_file"]
        if sha256(file) != c["weights_sha256"]:
            raise ValueError("Checkpoint mismatch: " + name)
        verified[name] = {"file": name+"/"+c["weights_file"], "sha256": c["weights_sha256"]}
    with np.load(RESULTS/"test_predictions.npz", allow_pickle=False) as d:
        recalculated = metrics(d["labels"], d["probabilities"], d["accepted"])
        recorded = final["splits"]["test"]["locked_calibrated"]
        for key in ("accuracy", "macro_f1", "coverage", "selective_accuracy"):
            if not np.isclose(recalculated[key], recorded[key]):
                raise ValueError("Stored prediction metric mismatch: " + key)
    roles = partition()
    write_json(RESULTS/"verification.json", {"lock_sha256": sha256(lock_path),
               "verified_trial_count": len(verified), "checkpoints": verified,
               "validation_role_counts": {k: len(v) for k,v in roles.items()},
               "stored_test_metrics_match": True})
    print("Verified", len(verified), "trial checkpoints and stored test metrics")


if __name__ == "__main__":
    main()
