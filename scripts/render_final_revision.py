"""Render readable figures from frozen predictions without changing metrics."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PALMGRADE_FINAL_EVIDENCE", ROOT/"report_evidence/final_revision_v1"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score, precision_recall_curve

LABELS = ["Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed"]
MODELS = ["resnet50", "mobilenetv2", "efficientnetb0"]
TITLES = ["ResNet50", "MobileNetV2", "EfficientNetB0"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT/"figure_manifest.json").exists():
        raise FileExistsError("Preserve the rendered figures")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {r["path"]: r for r in read_csv(ROOT/"manifests/split_v1.csv") if r["split"] == "test"}
    summary = json.loads((ROOT/"results/test_summary.json").read_text())["models"]
    evidence = {}
    for name, title in zip(MODELS, TITLES):
        rows = read_csv(ROOT/"results"/(name+"_predictions.csv"))
        if len(rows) != 709 or {r["path"] for r in rows} != set(manifest):
            raise ValueError("Test membership mismatch")
        y = np.array([int(r["true"]) for r in rows])
        p = np.array([[float(r[k]) for k in LABELS] for r in rows])
        pred = p.argmax(1)
        if not np.array_equal(pred, [int(r["predicted"]) for r in rows]):
            raise ValueError("Prediction mismatch")
        if not np.array_equal(y, [int(manifest[r["path"]]["label"]) for r in rows]):
            raise ValueError("Test label mismatch")
        if not np.isclose((pred == y).mean(), summary[name]["accuracy"]):
            raise ValueError("Recorded accuracy mismatch")
        fig, ax = plt.subplots(figsize=(9, 7))
        colors = ["#176b43", "#ad5a00", "#3459a0", "#8c397a", "#545454"]
        ap = {}
        for i, label in enumerate(LABELS):
            precision, recall, _ = precision_recall_curve(y == i, p[:, i])
            ap[label] = float(average_precision_score(y == i, p[:, i]))
            if not np.isclose(ap[label], summary[name]["average_precision_per_class"][label]):
                raise ValueError("Recorded AP mismatch")
            ax.plot(recall, precision, lw=2.2, color=colors[i], label=f"{label} · AP {ap[label]:.3f}")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.02),
               title=f"{title} · Test precision–recall")
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14); ax.title.set_size(17)
        ax.grid(alpha=.2)
        fig.subplots_adjust(bottom=.29, left=.12, right=.96, top=.91)
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .025),
                   ncol=2, fontsize=13, frameon=False, columnspacing=1.8)
        pr_file = OUT/(name+"_precision_recall.png")
        fig.savefig(pr_file, dpi=200, facecolor="white"); plt.close(fig)
        fig, axes = plt.subplots(5, 2, figsize=(11, 17))
        examples = []
        for i, actual in enumerate(LABELS):
            for j, correct in enumerate((True, False)):
                ids = [k for k in range(len(rows)) if y[k] == i and bool(pred[k] == i) == correct]
                ax = axes[i, j]
                ax.axis("off")
                if not ids:
                    ax.text(.5, .5, "No recorded example", ha="center", transform=ax.transAxes)
                    continue
                k = min(ids, key=lambda n: (-float(p[n].max()), rows[n]["path"]))
                path = ROOT/"Dataset/Images"/rows[k]["path"]
                if sha(path) != manifest[rows[k]["path"]]["sha256"]:
                    raise ValueError("Image checksum mismatch")
                with Image.open(path) as im:
                    ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
                confidence = float(p[k].max())
                ax.set_title(f"{'Correct' if correct else 'Incorrect'} · Actual: {actual}\n"
                             f"Predicted: {LABELS[pred[k]]} · Confidence: {confidence:.1%}",
                             fontsize=12, color="#176b43" if correct else "#963b22", pad=8)
                examples.append({"path": rows[k]["path"], "sha256": manifest[rows[k]["path"]]["sha256"],
                                 "actual": actual, "predicted": LABELS[pred[k]],
                                 "confidence": confidence, "correct": correct})
        fig.suptitle(f"{title} · Held-out test examples", fontsize=19, y=.995)
        fig.subplots_adjust(top=.955, bottom=.025, hspace=.34, wspace=.12)
        sample_file = OUT/(name+"_sample_predictions.png")
        fig.savefig(sample_file, dpi=170, facecolor="white"); plt.close(fig)
        evidence[name] = {"test_count": len(rows), "accuracy": float((pred == y).mean()),
                          "average_precision": ap, "examples": examples,
                          "figure_sha256": {pr_file.name: sha(pr_file), sample_file.name: sha(sample_file)}}
    (OUT/"figure_manifest.json").write_text(json.dumps({
        "selection": "Highest recorded confidence per actual class and correctness, per model. "
                     "Illustrative examples, not a representative sample.",
        "attribution": "Kamal et al. (2024), Mendeley Data v1, CC BY 4.0",
        "source": "https://data.mendeley.com/datasets/424y96m6sw/1",
        "models": evidence}, indent=2)+"\n", encoding="utf-8")
    print("Rendered and verified", len(MODELS)*2, "figures")


if __name__ == "__main__":
    main()
