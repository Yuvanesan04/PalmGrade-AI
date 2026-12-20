"""Manifest validation and TensorFlow input pipelines.

Images are RGB float32 in [0, 255]. Model-specific preprocessing belongs
in the model and must be applied exactly once.
"""
import csv
from collections import Counter
from pathlib import Path, PurePosixPath

CLASSES = ("0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed")
DISPLAY_NAMES = ("Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed")
SPLITS = ("train", "validation", "test")


def load_manifest(path):
    """Read and validate labels, paths and group separation."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Manifest is empty")
    paths, groups, hashes = set(), {}, {}
    for row in rows:
        p = PurePosixPath(row["path"])
        if p.is_absolute() or ".." in p.parts or "\\" in row["path"] or len(p.parts) != 2:
            raise ValueError(f"Invalid image path: {p}")
        if row["path"] in paths:
            raise ValueError(f"Repeated image: {p}")
        paths.add(row["path"])
        label = int(row["label"])
        if label not in range(len(CLASSES)) or p.parts[0] != CLASSES[label] or row["class_name"] != CLASSES[label]:
            raise ValueError(f"Invalid label: {p}")
        split = row["split"]
        if split not in SPLITS or not row["group_id"] or not row["sha256"]:
            raise ValueError(f"Invalid split or group: {p}")
        for key, value, seen in (("group", row["group_id"], groups), ("hash", row["sha256"], hashes)):
            if value in seen and seen[value] != split:
                raise ValueError(f"{key} appears across splits: {value}")
            seen[value] = split
        row["label"] = label
    if set(r["split"] for r in rows) != set(SPLITS):
        raise ValueError("Manifest must contain all three splits")
    return rows


def balanced_class_weights(rows):
    """Compute optional inverse-frequency weights from training rows only."""
    counts = Counter(r["label"] for r in rows if r["split"] == "train")
    if set(counts) != set(range(len(CLASSES))):
        raise ValueError("Every class must occur in training")
    total = sum(counts.values())
    return {i: total / (len(CLASSES) * counts[i]) for i in range(len(CLASSES))}


def make_dataset(rows, image_root, split, batch_size=32, seed=42, image_size=(224, 224), input_autotune=False):
    """Create a deterministic-order evaluation pipeline or augmented training pipeline."""
    import tensorflow as tf

    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError(f"Empty split: {split}")
    paths = [str(Path(image_root) / r["path"]) for r in selected]
    labels = [r["label"] for r in selected]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    options = tf.data.Options()
    options.experimental_deterministic = True
    if not input_autotune:
        options.threading.private_threadpool_size = 4
        options.threading.max_intra_op_parallelism = 1
    ds = ds.with_options(options)
    if split == "train":
        ds = ds.shuffle(len(selected), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.image.resize(tf.cast(image, tf.float32), image_size, antialias=True)
        return tf.clip_by_value(image, 0.0, 255.0), label

    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE if input_autotune else 4)
    if split == "train":
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.04, fill_mode="reflect", seed=seed + 1),
            tf.keras.layers.RandomZoom(0.1, fill_mode="reflect", seed=seed + 2),
        ])
        ds = ds.map(lambda image, label: (tf.clip_by_value(augmentation(image, training=True), 0.0, 255.0), label), num_parallel_calls=1)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE if input_autotune else 2)

