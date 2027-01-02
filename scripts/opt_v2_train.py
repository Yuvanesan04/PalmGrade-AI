"""Warm-started, resumable fine-tuning. Workers read train and selection images only."""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_CUDNN_USE_AUTOTUNE", "0")
import numpy as np
import tensorflow as tf
from palmgrade.models import unfreeze_tail
from palmgrade.data import balanced_class_weights
from palmgrade.optimisation_v2 import (
    ROOT, RESULTS, DATA, MANIFEST, configs, metrics, partition, read_json,
    sha256, train_rows, write_json,
)


def configure_gpu():
    devices = tf.config.list_physical_devices("GPU")
    if not devices:
        raise RuntimeError("GPU required. Activate the isolated TensorFlow 2.10 GPU environment.")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)


def load_candidate(cfg):
    original = tf.keras.models.load_model(str(ROOT / "runs" / cfg["model"] / "best.h5"), compile=False)
    if cfg["size"] == 224 and cfg["dropout"] == .3:
        return original
    spec = json.loads(original.to_json())
    def resize(value):
        if isinstance(value, list):
            if len(value) == 4 and value[-3:] == [224, 224, 3]:
                return [value[0], cfg["size"], cfg["size"], 3]
            return [resize(x) for x in value]
        if isinstance(value, dict):
            return {k: resize(v) for k, v in value.items()}
        return value
    spec = resize(spec)
    for layer in spec["config"]["layers"]:
        if layer["class_name"] == "Dropout":
            layer["config"]["rate"] = cfg["dropout"]
    model = tf.keras.models.model_from_json(json.dumps(spec))
    model.set_weights(original.get_weights())
    del original
    gc.collect()
    return model


def dataset(rows, size, batch, cfg=None, epoch=0):
    paths = [str(DATA / r["path"]) for r in rows]
    labels = [int(r["label"]) for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 4
    options.threading.max_intra_op_parallelism = 1
    ds = ds.with_options(options)
    seed = (cfg or {}).get("seed", 2026) + epoch * 17
    if cfg:
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=False)
    def decode(path, label):
        x = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        x = tf.image.resize(tf.cast(x, tf.float32), (size, size), antialias=True)
        return tf.clip_by_value(x, 0., 255.), label
    ds = ds.map(decode, num_parallel_calls=4, deterministic=True).batch(batch)
    if cfg:
        rotation = tf.keras.layers.RandomRotation(.04, fill_mode="reflect", seed=seed)
        zoom = tf.keras.layers.RandomZoom(.1, fill_mode="reflect", seed=seed + 1)
        def augment(x, y):
            if cfg["geometry"]:
                x = tf.image.random_flip_left_right(x, seed=seed)
                x = zoom(rotation(x, training=True), training=True)
            if cfg["brightness"]:
                x = tf.image.random_brightness(x, 255 * cfg["brightness"], seed=seed + 2)
            if cfg["contrast"]:
                d = cfg["contrast"]
                x = tf.image.random_contrast(x, 1-d, 1+d, seed=seed + 3)
            if cfg["blur"]:
                k = tf.constant([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.
                kernel = tf.tile(k[:, :, None, None], [1, 1, 3, 1])
                blurred = tf.nn.depthwise_conv2d(x, kernel, [1, 1, 1, 1], "SAME")
                use = tf.random.uniform([tf.shape(x)[0], 1, 1, 1], seed=seed+4) < cfg["blur"]
                x = tf.where(use, blurred, x)
            return tf.clip_by_value(x, 0., 255.), y
        ds = ds.map(augment, num_parallel_calls=1, deterministic=True)
    return ds.prefetch(2)


def predict(model, rows, size=224, batch=8):
    return np.asarray(model.predict(dataset(rows, size, batch), verbose=0))


def cooldown():
    """Allow the laptop GPU to cool between epochs during sustained workloads."""
    try:
        def temperature():
            result = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                                     "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, timeout=10, check=True)
            return int(result.stdout.splitlines()[0].strip())
        if temperature() >= 84:
            for _ in range(4):
                print("GPU cooldown", temperature(), "C", flush=True)
                time.sleep(15)
                if temperature() <= 80:
                    break
    except (OSError, ValueError, subprocess.SubprocessError):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--config", type=Path, help="Explicit frozen configuration JSON for combined trials")
    p.add_argument("--workdir", type=Path, default=ROOT / "runs" / "optimisation_v2")
    args = p.parse_args()
    cfg = read_json(args.config) if args.config else configs()[args.name]
    if not args.name.replace("_", "").isalnum():
        raise ValueError("Unsafe run name")
    configure_gpu()
    tf.keras.utils.set_random_seed(cfg["seed"])
    work = args.workdir / args.name
    out = RESULTS / "trials" / args.name
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"config": cfg, "split_sha256": sha256(MANIFEST),
                "initial_sha256": sha256(ROOT / "runs" / cfg["model"] / "best.h5"),
                "tensorflow": tf.__version__, "gpu": tf.config.experimental.get_device_details(
                    tf.config.list_physical_devices("GPU")[0]).get("device_name", "GPU")}
    if (out / "config.json").exists() and read_json(out / "config.json") != manifest:
        raise ValueError("Run configuration changed; use a new trial name")
    write_json(out / "config.json", manifest)
    if (out / "complete.json").exists():
        print(args.name, "already complete", flush=True)
        return
    train, selection = train_rows(), partition()["select"]
    y = np.array([int(r["label"]) for r in selection])
    model = load_candidate(cfg)
    base = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    unfreeze_tail(base, cfg["depth"])
    optimizer = tf.keras.optimizers.Adam(cfg["lr"])
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    epoch_var = tf.Variable(0, trainable=False, dtype=tf.int64)
    best_epoch = tf.Variable(0, trainable=False, dtype=tf.int64)
    best_f1 = tf.Variable(-1., trainable=False, dtype=tf.float64)
    best_nll = tf.Variable(1e9, trainable=False, dtype=tf.float64)
    wait = tf.Variable(0, trainable=False, dtype=tf.int64)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=model.optimizer, epoch=epoch_var,
                                    best_epoch=best_epoch, best_f1=best_f1, best_nll=best_nll, wait=wait)
    manager = tf.train.CheckpointManager(checkpoint, str(work / "state"), max_to_keep=2)
    if manager.latest_checkpoint:
        checkpoint.restore(manager.latest_checkpoint).expect_partial()
        print(args.name, "resuming at epoch", int(epoch_var.numpy()), flush=True)
    history_path = out / "history.json"
    history = read_json(history_path) if history_path.exists() else []
    history = [h for h in history if h["epoch"] <= int(epoch_var.numpy())]
    weights = balanced_class_weights(train) if cfg["class_weight"] else None
    for epoch in range(int(epoch_var.numpy()), cfg["epochs"]):
        if int(wait.numpy()) >= cfg["patience"]:
            break
        lr = cfg["lr"]
        if cfg["schedule"] == "cosine":
            lr *= .1 + .9 * (1 + np.cos(np.pi * epoch / max(1, cfg["epochs"]-1))) / 2
        model.optimizer.learning_rate.assign(lr)
        start = time.perf_counter()
        logs = model.fit(dataset(train, cfg["size"], cfg["batch"], cfg, epoch),
                         initial_epoch=epoch, epochs=epoch+1, class_weight=weights, verbose=0).history
        pval = predict(model, selection, cfg["size"], cfg["batch"])
        m = metrics(y, pval)
        improved = m["macro_f1"] > float(best_f1.numpy()) + 1e-9 or (
            abs(m["macro_f1"] - float(best_f1.numpy())) <= 1e-9 and m["nll"] < float(best_nll.numpy()))
        if improved:
            best_f1.assign(m["macro_f1"])
            best_nll.assign(m["nll"])
            best_epoch.assign(epoch+1)
            wait.assign(0)
            model.save_weights(str(work / f"best_epoch_{epoch+1:03d}.weights.h5"))
        else:
            wait.assign_add(1)
        epoch_var.assign(epoch+1)
        history.append({"epoch": epoch+1, "lr": float(lr), "train_loss": float(logs["loss"][0]),
                        "train_accuracy": float(logs["accuracy"][0]), "select_f1": m["macro_f1"],
                        "select_accuracy": m["accuracy"], "select_nll": m["nll"],
                        "seconds": time.perf_counter()-start})
        write_json(history_path, history)
        manager.save(checkpoint_number=epoch+1)
        print(args.name, epoch+1, "F1", round(m["macro_f1"], 4), "acc", round(m["accuracy"], 4), flush=True)
        cooldown()
    chosen_epoch = int(best_epoch.numpy())
    if not chosen_epoch:
        raise RuntimeError("No valid epoch checkpoint")
    chosen = work / f"best_epoch_{chosen_epoch:03d}.weights.h5"
    model.load_weights(str(chosen))
    pval = predict(model, selection, cfg["size"], cfg["batch"])
    np.savez_compressed(out / "selection.npz", probabilities=pval, labels=y,
                        paths=np.array([r["path"] for r in selection]))
    write_json(out / "complete.json", {"best_epoch": chosen_epoch, "weights_file": chosen.name,
               "weights_sha256": sha256(chosen), "selection": metrics(y, pval),
               "parameters": model.count_params(), "weight_bytes": chosen.stat().st_size,
               "epochs_run": len(history)})


if __name__ == "__main__":
    main()
