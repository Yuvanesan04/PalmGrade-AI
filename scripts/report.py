"""Summarize recorded results without modifying the experiment."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
NAMES = ["resnet50", "mobilenetv2", "efficientnetb0"]


def main():
    selection = json.loads((R / "selection.json").read_text(encoding="utf-8"))
    test = json.loads((R / "test_summary.json").read_text(encoding="utf-8"))["models"]
    lines = ["# PalmGrade AI — Experimental findings", "",
             "Review these generated findings against the recorded histories and predictions.", "",
             "## Comparison", "",
             "| Model | Validation macro F1 | Test accuracy | Test macro F1 | Parameters | Model MiB | Latency ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        v, t = selection["validation"][name], test[name]
        lines.append(f"| {name} | {v['macro']['f1-score']:.3f} | {t['accuracy']:.3f} | "
                     f"{t['macro']['f1-score']:.3f} | {t['parameters']:,} | {t['saved_bytes']/2**20:.1f} | "
                     f"{v['latency']['mean_ms']:.1f} |")
    winner = selection["selected"]
    lines += ["", f"The validation selection rule chose **{winner}** using highest macro F1, "
              "with mean latency as the tie-breaker. Test metrics were calculated after selection.",
              "", "## Error and training analysis", ""]
    for name in NAMES:
        t = test[name]
        with (ROOT / "runs" / name / "history.csv").open(encoding="utf-8", newline="") as f:
            h = list(csv.DictReader(f))
        best = min(h, key=lambda r: float(r["val_loss"]))
        cm = t["confusion_matrix"]
        adjacent = sum(cm[i][j] for i in range(5) for j in range(5) if abs(i-j)==1)
        errors = sum(cm[i][j] for i in range(5) for j in range(5) if i != j)
        gap = float(best["accuracy"]) - float(best["val_accuracy"])
        lines += [f"### {name}", "",
                  f"- Best validation loss occurred in the {best['stage']} stage, epoch {best['epoch']}. "
                  f"Training minus validation accuracy at that epoch was {gap:+.3f}.",
                  f"- {adjacent} of {errors} test errors were between adjacent ordinal classes.",
                  f"- Quadratic weighted kappa {t['quadratic_weighted_kappa']:.3f}; ordinal MAE {t['ordinal_mae']:.3f}.",
                  f"- Macro precision {t['macro']['precision']:.3f}, recall {t['macro']['recall']:.3f}. "
                  f"Weighted precision {t['weighted']['precision']:.3f}, recall {t['weighted']['recall']:.3f}, "
                  f"F1 {t['weighted']['f1-score']:.3f}.", ""]
    lines += ["## Interpretation and limitations", "",
              "Compare training and validation curves for signs of overfitting. The accuracy gap alone "
              "does not establish overfitting. Review per-class reports and confusion matrices for minority-class errors.",
              "", "The dataset has unequal class frequencies and lacks verified fruit identifiers. "
              "Similarity grouping reduces detected overlap, but residual leakage remains possible. "
              "Outdoor lighting and background variation may limit generalisation to new farms. "
              "Latency is a warmed single-image model call on the recorded hardware, excluding decoding.",
              "", "Review the figures and findings independently before writing the assignment conclusion. "
              "Collect independently identified fruit samples for a stronger external evaluation."]
    (R / "experimental_findings.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
