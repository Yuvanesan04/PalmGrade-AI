"""Train one model using only train and validation manifests."""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from palmgrade.data import load_manifest, make_dataset, balanced_class_weights
from palmgrade.models import MODEL_NAMES, build_model, unfreeze_tail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--dataset", type=Path, default=ROOT / "Dataset" / "Images")
    p.add_argument("--manifest", type=Path, default=ROOT / "manifests" / "split_v1.csv")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--head-epochs", type=int, default=10)
    p.add_argument("--fine-epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--input-autotune", action="store_true", help="Use TensorFlow input pipeline autotuning")
    args = p.parse_args()
    if args.head_epochs < 1 or args.fine_epochs < 1 or args.head_epochs + args.fine_epochs > 50:
        p.error("Use positive stage lengths totaling at most 50 epochs")
    tf.keras.utils.set_random_seed(args.seed)
    rows = load_manifest(args.manifest)
    train = make_dataset(rows, args.dataset, "train", args.batch_size, args.seed, input_autotune=args.input_autotune)
    val = make_dataset(rows, args.dataset, "validation", args.batch_size, args.seed, input_autotune=args.input_autotune)
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    if (out / "best.h5").exists():
        raise FileExistsError(f"Run exists at {out}; use a different --out directory")
    config = {**vars(args), "tensorflow": tf.__version__, "cudnn_autotune_env": os.environ.get("TF_CUDNN_USE_AUTOTUNE"), "devices": [str(d) for d in tf.config.list_physical_devices()]}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model, base = build_model(args.model)
    weights = balanced_class_weights(rows) if args.class_weight else None
    histories = []
    start = time.perf_counter()
    for stage, epochs, lr in [("head", args.head_epochs, 1e-3), ("fine", args.fine_epochs, 1e-5)]:
        if stage == "fine":
            unfreeze_tail(base)
        model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        checkpoint = str(out / (stage + ".h5"))
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        h = model.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks, class_weight=weights, verbose=2)
        for i in range(len(h.history["loss"])):
            histories.append({"stage": stage, "epoch": i + 1, **{k: float(v[i]) for k, v in h.history.items()}})
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(histories[0]))
            writer.writeheader()
            writer.writerows(histories)
        model = tf.keras.models.load_model(checkpoint)
        base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    best = {s: min(r["val_loss"] for r in histories if r["stage"] == s) for s in ("head", "fine")}
    chosen = min(best, key=best.get)
    model = tf.keras.models.load_model(str(out / (chosen + ".h5")))
    model.save(str(out / "best.h5"))
    (out / "selection.json").write_text(json.dumps({"stage": chosen, "validation_loss": best, "training_seconds": time.perf_counter()-start}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()


