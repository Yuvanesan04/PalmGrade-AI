"""Select on validation, then evaluate all frozen models on the test set."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
    cohen_kappa_score, confusion_matrix, mean_absolute_error, precision_recall_curve)
from palmgrade.data import DISPLAY_NAMES, load_manifest, make_dataset
from palmgrade.models import MODEL_NAMES


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def benchmark(model, image, warmup=10, repeats=50):
    x = tf.convert_to_tensor(image[None, ...])
    for _ in range(warmup):
        model(x, training=False).numpy()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(x, training=False).numpy()
        times.append((time.perf_counter() - start) * 1000)
    return {"mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)), "warmup": warmup, "repeats": repeats,
            "batch_size": 1, "scope": "model call and output transfer, excludes image decoding"}


def evaluate(model, rows, image_root, split, batch_size):
    ds = make_dataset(rows, image_root, split, batch_size=batch_size)
    labels, probs, first = [], [], None
    for x, y in ds:
        if first is None:
            first = x[0].numpy()
        labels.extend(y.numpy().tolist())
        probs.extend(model(x, training=False).numpy())
    return np.asarray(labels), np.asarray(probs), first


def metrics(y, prob):
    pred = prob.argmax(axis=1)
    report = classification_report(y, pred, labels=list(range(5)), target_names=list(DISPLAY_NAMES),
                                   output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)),
            "macro": {k: float(report["macro avg"][k]) for k in ("precision", "recall", "f1-score")},
            "weighted": {k: float(report["weighted avg"][k]) for k in ("precision", "recall", "f1-score")},
            "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, labels=list(range(5)), weights="quadratic")),
            "ordinal_mae": float(mean_absolute_error(y, pred)), "per_class_report": report,
            "confusion_matrix": confusion_matrix(y, pred, labels=list(range(5))).tolist(),
            "average_precision_per_class": {name: float(average_precision_score(y == i, prob[:, i]))
                                            for i, name in enumerate(DISPLAY_NAMES)}}


def figures(out, name, y, prob, result, rows, image_root):
    cm = np.array(result["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Greens")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(5), yticks=range(5), xticklabels=DISPLAY_NAMES, yticklabels=DISPLAY_NAMES,
           xlabel="Predicted", ylabel="Actual", title=f"{name} — test confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.tight_layout(); fig.savefig(out / f"{name}_confusion.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, label in enumerate(DISPLAY_NAMES):
        precision, recall, _ = precision_recall_curve(y == i, prob[:, i])
        ax.plot(recall, precision, label=f"{label} (AP {result['average_precision_per_class'][label]:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"{name} — one-vs-rest precision–recall")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out / f"{name}_pr.png", dpi=300); plt.close(fig)
    pred = prob.argmax(axis=1)
    correct, wrong = np.flatnonzero(pred == y)[:4], np.flatnonzero(pred != y)[:4]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for axes_row, indices in zip(axes, (correct, wrong)):
        for ax in axes_row:
            ax.axis("off")
        for ax, idx in zip(axes_row, indices):
            with Image.open(image_root / rows[int(idx)]["path"]) as im:
                ax.imshow(im)
            ax.set_title(f"T: {DISPLAY_NAMES[y[idx]]}\nP: {DISPLAY_NAMES[pred[idx]]}", fontsize=9)
    fig.suptitle(f"{name} — correct (top), incorrect (bottom)")
    fig.tight_layout(); fig.savefig(out / f"{name}_examples.png", dpi=300); plt.close(fig)


def curves(out, run):
    with (run / "history.csv").open(encoding="utf-8", newline="") as f:
        h = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("accuracy", "loss")):
        ax.plot([float(r[metric]) for r in h], label="Train")
        ax.plot([float(r["val_" + metric]) for r in h], label="Validation")
        boundary = next((i for i,r in enumerate(h) if r["stage"] == "fine"), None)
        if boundary is not None:
            ax.axvline(boundary - .5, color="gray", linestyle="--")
        ax.set(xlabel="Epoch", ylabel=metric); ax.legend()
    fig.tight_layout(); fig.savefig(out / f"{run.name}_training.png", dpi=300); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["select", "test"])
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--dataset", type=Path, default=ROOT / "Dataset" / "Images")
    p.add_argument("--manifest", type=Path, default=ROOT / "manifests" / "split_v1.csv")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selection = args.out / "selection.json"
    if args.mode == "test" and not selection.exists():
        p.error("Run select on validation first")
    if args.mode == "select" and selection.exists():
        p.error("Selection already exists; use a new output directory for a new experiment")
    if args.mode == "test" and (args.out / "test_summary.json").exists():
        p.error("Test results already exist; preserve the original evaluation")
    rows = load_manifest(args.manifest)
    split = "validation" if args.mode == "select" else "test"
    selected_rows = [r for r in rows if r["split"] == split]
    results = {}
    for name in MODEL_NAMES:
        file = args.runs / name / "best.h5"
        model = tf.keras.models.load_model(str(file), compile=False)
        y, prob, first = evaluate(model, rows, args.dataset, split, args.batch_size)
        result = metrics(y, prob)
        result.update(parameters=int(model.count_params()), saved_bytes=file.stat().st_size)
        if args.mode == "select":
            result["latency"] = benchmark(model, first)
        else:
            figures(args.out, name, y, prob, result, selected_rows, args.dataset)
            curves(args.out, args.runs / name)
            with (args.out / f"{name}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["path", "true", "predicted", *DISPLAY_NAMES])
                for row, target, probs in zip(selected_rows, y, prob):
                    w.writerow([row["path"], int(target), int(probs.argmax()), *map(float, probs)])
        results[name] = result
        del model
        tf.keras.backend.clear_session()
    if args.mode == "select":
        winner = min(MODEL_NAMES, key=lambda n: (-results[n]["macro"]["f1-score"], results[n]["latency"]["mean_ms"]))
        write_json(selection, {"selected": winner, "rule": "highest validation macro F1, then lowest mean latency",
                               "validation": results, "tensorflow": tf.__version__,
                               "devices": [str(d) for d in tf.config.list_physical_devices()],
                               "gpu_details": [tf.config.experimental.get_device_details(d) for d in tf.config.list_physical_devices("GPU")]})
    else:
        chosen = json.loads(selection.read_text(encoding="utf-8"))["selected"]
        write_json(args.out / "test_summary.json", {"selected_on_validation": chosen, "models": results})


if __name__ == "__main__":
    main()


