"""Render study figures and a report from recorded results, without model inference."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from palmgrade.optimisation_v2 import RESULTS, LABELS, MODELS, read_json


def pct(x):
    return "—" if x is None else f"{100*x:.2f}%"


def score_row(name, m):
    return (f"| {name} | {pct(m['accuracy'])} | {pct(m['macro_precision'])} | "
            f"{pct(m['macro_recall'])} | {pct(m['macro_f1'])} | {m['ordinal_mae']:.3f} | "
            f"{m['ece_10']:.3f} | {m['nll']:.3f} |")


def main():
    final = read_json(RESULTS/"final_evaluation.json")
    lock = read_json(RESULTS/"locked_selection.json")
    diag = read_json(RESULTS/"diagnostics.json")
    pipe = read_json(RESULTS/"pipeline_evaluation.json")
    audit = read_json(RESULTS/"robustness_audit.json")
    parity = read_json(RESULTS/"onnx_parity.json")
    latency = read_json(RESULTS/"locked_latency.json")
    perf = read_json(RESULTS/"interleaved_performance.json")
    paired = read_json(RESULTS/"paired_bootstrap.json")
    figs = RESULTS/"figures"
    figs.mkdir(parents=True, exist_ok=True)
    lines = ["# PalmGrade AI optimisation v2 study", "",
             "Experimental branch only. No public dashboard, original model or split was replaced.", "",
             "## Protocol", "",
             "Warm-started fine-tuning uses training images only. Selection and early stopping use the "
             "selection subset of the fixed validation split. Temperature and the entropy cutoff use "
             "the separate calibration subset. The audit subset and fixed test split are evaluated "
             "after the selection lock. Original checkpoints had already seen the full historical "
             "validation split. The new validation roles therefore do not undo that exposure.", "",
             f"Locked method **{lock['winner']}**, temperature {lock['temperature']:.4f}, "
             f"entropy cutoff {lock['entropy_cutoff']:.4f}.", "",
             "| Architecture | Chosen checkpoint |", "|---|---|"]
    for name in MODELS:
        lines.append(f"| {name} | {lock['selected'][name]['trial']} |")
    lines += ["", "## Controlled trials", "",
              "| Trial | Epochs | Best epoch | Selection accuracy | Selection macro F1 |",
              "|---|---:|---:|---:|---:|"]
    histories = {}
    for folder in sorted((RESULTS/"trials").iterdir()):
        if not (folder/"complete.json").exists():
            continue
        c = read_json(folder/"complete.json")
        h = read_json(folder/"history.json")
        histories[folder.name] = h
        lines.append(f"| {folder.name} | {c['epochs_run']} | {c['best_epoch']} | "
                     f"{pct(c['selection']['accuracy'])} | {pct(c['selection']['macro_f1'])} |")
    for name, h in histories.items():
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], label="Train loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss")
        other = ax.twinx()
        other.plot([r["epoch"] for r in h], [r["select_f1"] for r in h], color="darkorange", label="Selection F1")
        other.set_ylabel("Selection macro F1"); other.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(figs/(name+"_training.png"), dpi=130); plt.close(fig)
    lines += ["", "## Fixed test split", "",
              "| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal MAE | ECE | NLL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        for kind in ("original", "selected"):
            m = final["models"][name][kind]["metrics"]["test"]
            lines.append(score_row(name+" "+kind, m))
    locked = final["splits"]["test"]["locked_calibrated"]
    lines.append(score_row("Locked "+lock["winner"], locked))
    lines += ["", "The historical reported ResNet50 accuracy was 88.43%. The table above "
              "is the new frozen-protocol evaluation and is kept separate from that historical result.",
              f"Paired group bootstrap accuracy difference versus the historical predictions "
              f"was {paired['accuracy_difference']*100:+.2f} percentage points "
              f"(95% interval {paired['accuracy_difference_ci95'][0]*100:+.2f} to "
              f"{paired['accuracy_difference_ci95'][1]*100:+.2f}). Macro F1 difference was "
              f"{paired['macro_f1_difference']*100:+.2f} points "
              f"({paired['macro_f1_difference_ci95'][0]*100:+.2f} to "
              f"{paired['macro_f1_difference_ci95'][1]*100:+.2f}).",
              "", "### Ensemble comparison", "",
              "| Method | Accuracy | Macro precision | Macro recall | Macro F1 | Ordinal MAE | ECE | NLL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in final["splits"]["test"]["all_methods"].items():
        lines.append(score_row(name, m))
    lines += ["", "### Abstention and two-stage results", "",
              f"Grader coverage {pct(locked['coverage'])}; selective accuracy "
              f"{pct(locked['selective_accuracy'])}. Coverage is measured on valid grader test images.",
              f"With the unchanged binary validator, false acceptance {pct(pipe['false_acceptance'])}, "
              f"false rejection {pct(pipe['false_rejection'])}, valid grade coverage "
              f"{pct(pipe['valid_grade_coverage'])}, correct grades per valid input "
              f"{pct(pipe['correct_grade_over_valid'])}.", "",
              f"Locked test ECE changed from {final['splits']['test']['locked_uncalibrated']['ece_10']:.3f} "
              f"to {locked['ece_10']:.3f} after temperature scaling.", "",
              "### Per-class performance of locked grader", "",
              "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|"]
    for label, m in locked["per_class"].items():
        lines.append(f"| {label} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {m['support']} |")
    cm = locked["confusion_matrix"]
    pairs = sorted(((cm[i][j], LABELS[i], LABELS[j]) for i in range(5) for j in range(5) if i != j),
                   reverse=True)
    lines += ["", "Most frequent locked test confusions were " +
              ", ".join(f"{a} → {b} ({n})" for n,a,b in pairs[:3] if n) + "."]
    for title, m in [("locked", locked)] + [(n+"_original", final["models"][n]["original"]["metrics"]["test"]) for n in MODELS]:
        fig, ax = plt.subplots(figsize=(5, 4))
        mat = np.array(m["confusion_matrix"])
        ax.imshow(mat, cmap="Greens")
        ax.set_xticks(range(5), LABELS, rotation=40, ha="right")
        ax.set_yticks(range(5), LABELS)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(mat[i,j]), ha="center", va="center",
                        color="white" if mat[i,j] > mat.max()*.6 else "black")
        fig.tight_layout(); fig.savefig(figs/(title+"_confusion.png"), dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0,1], [0,1], "--", color="gray")
    bins = locked["reliability_bins"]
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", color="darkgreen")
    ax.set(xlabel="Mean confidence", ylabel="Accuracy", xlim=(0,1), ylim=(0,1))
    fig.tight_layout(); fig.savefig(figs/"locked_reliability.png", dpi=140); plt.close(fig)
    lines += ["", "## GPU inference and model size", "",
              "| Architecture | Version | Parameters | Parameter MiB | H5 weights MiB | Median ms | P95 ms |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        for kind in ("original", "selected"):
            m = final["models"][name][kind]; t = perf["timings"][name+"_"+kind]
            lines.append(f"| {name} | {kind} | {m['parameters']} | {m['parameter_bytes']/2**20:.2f} | "
                         f"{m['weights_h5_bytes']/2**20:.2f} | "
                         f"{t['median_ms']:.2f} | {t['p95_ms']:.2f} |")
    lines += ["", "RTX 3050 Laptop GPU, batch 1, 15 warmup rounds and 100 interleaved "
              "synchronized TensorFlow calls per model. Parameter size "
              "counts inference variables only and excludes optimizer state, runtime and file overhead. "
              "H5 files contain weights only, serialized with the same Keras method.",
              f"Interleaved two-stage path median {perf['timings']['two_stage']['median_ms']:.2f} ms, "
              f"P95 {perf['timings']['two_stage']['p95_ms']:.2f} ms. This measures the validator "
              "and three graders with original and selected models resident. Predecoded tensors "
              "exclude file I/O, resizing and CPU blending.",
              f"A separate successful-path run with only selected models resident and CPU blending "
              f"included measured {latency['median_ms']:.2f} ms median over 30 calls.", "",
              "Windows GPU scheduling and short timing runs can produce substantial jitter. "
              "These measurements are indicative and should be repeated for deployment sizing.", "",
              "## ONNX parity", "",
              "| Model | Graph | Max absolute error | Argmax agreement | Numerical tolerance |",
              "|---|---|---:|---:|---|"]
    for name, info in parity.items():
        for graph, check in info["checks"].items():
            lines.append(f"| {name} | {graph} | {check['max_absolute_error']:.6g} | "
                         f"{pct(check['argmax_agreement'])} | {check['allclose_atol_1e-4_rtol_1e-3']} |")
    lines += ["", "Parity uses 32 selection images, TensorFlow TF32 disabled and CPU ONNX Runtime.", "",
              "## Validation robustness", "",
              "| Model | Condition | Accuracy | Macro F1 |", "|---|---|---:|---:|"]
    for name in MODELS:
        for cond, m in diag["models"][name]["robustness"].items():
            lines.append(f"| {name} | {cond} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} |")
    lines += ["", "Rotation and border removal are synthetic proxies, not measurements of real "
              "camera angle or backgrounds. See diagnostics.json for per-class errors and calibration.", "",
              "### Locked candidate on reserved validation audit groups", "",
              "| Condition | Accuracy | Macro F1 | Coverage | Selective accuracy |",
              "|---|---:|---:|---:|---:|"]
    for condition, m in audit["conditions"].items():
        lines.append(f"| {condition} | {pct(m['accuracy'])} | {pct(m['macro_f1'])} | "
                     f"{pct(m['coverage'])} | {pct(m['selective_accuracy'])} |")
    lines += ["",
              "## Independent images", "", f"{pipe['external']['n']} previously curated images were "
              "evaluated after locking. They lack verified ripeness labels, so ripeness accuracy "
              "cannot be estimated.", "",
              "| Category | Images | Validator accepted | Grades issued |",
              "|---|---:|---:|---:|"]
    for name, m in pipe["external"]["categories"].items():
        lines.append(f"| {name} | {m['n']} | {m['validator_accepted']} | {m['graded']} |")
    lines += ["",
              "## Limitations and recommendation", "",
              "The equal-weight ensemble was selected on validation macro F1. Keep it as an "
              "experimental candidate only. The accuracy interval includes zero, and the 92% accuracy "
              "and 93% macro F1 targets were not reached. The ensemble adds latency and model memory. "
              "Short warm-start trials, one "
              "seed, historical validation exposure and a single dataset limit generalisation claims. "
              "The independent sample is small and non-random. No deployment is authorised. "
              "Compare the held-out scores and coverage above before considering a future deployment.", "",
              "Figures are in figures/. Detailed metrics, confusion matrices, trial histories, "
              "checkpoint hashes and configurations are in the adjacent JSON and trial folders."]
    (RESULTS/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
