"""Verify checksums, timing aggregates and binary decisions in a saved study."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "results/inference_study_v1")
    args = parser.parse_args()
    d = args.study
    load = lambda p: json.loads(p.read_text(encoding="utf-8-sig"))
    def read(name):
        with (d / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    bench, test = load(d / "summary.json"), load(d / "independent_summary.json")
    manifest, predictions = read("image_manifest.csv"), read("independent_predictions.csv")
    assert len(manifest) == len(predictions) == test["n"]
    assert len({r["id"] for r in manifest}) == len(manifest)
    assert {r["id"] for r in manifest} == {r["id"] for r in predictions}
    assert sha(d / "image_manifest.csv") == test["manifest_sha256"]
    for row in manifest:
        assert sha(d / row["path"]) == row["sha256"]
    cm = [[0, 0], [0, 0]]
    for row in predictions:
        valid = int(row["valid"])
        accepted = row["validator_accepted"] == "True"
        assert accepted == (float(row["validator_score"]) >= test["threshold"])
        cm[valid][int(accepted)] += 1
        for name in bench["models"]:
            if not accepted:
                assert not row[name+"_grade"] and not row[name+"_score"]
            if row[name+"_grade"]:
                assert float(row[name+"_score"]) >= test["grade_min_confidence"]
    assert cm == test["confusion_matrix"]
    assert sha(ROOT / "runs/validator_v1/best.h5") == test["checkpoint_sha256"]["validator"]
    for name, model in bench["models"].items():
        assert sha(ROOT / "runs" / name / "best.h5") == model["checkpoint_sha256"] == test["checkpoint_sha256"][name]
        for batch in ("1", "16"):
            times = []
            for i in range(bench["rounds"]):
                run = load(d / f"{name}_round{i}.json")
                assert run["checkpoint_sha256"] == model["checkpoint_sha256"]
                times.extend(run["batches"][batch]["latency_ms"])
            assert len(times) == model["batches"][batch]["n"]
            assert math.isclose(statistics.mean(times), model["batches"][batch]["mean_ms"], rel_tol=1e-9)
            assert math.isclose(statistics.median(times), model["batches"][batch]["median_ms"], rel_tol=1e-9)
    result = {"verified": True, "images": len(manifest), "confusion_matrix": cm,
              "models": list(bench["models"]), "manifest_sha256": test["manifest_sha256"],
              "checkpoint_sha256": test["checkpoint_sha256"]}
    (d / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
