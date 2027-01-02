"""Render submission figures from the original training pipeline and frozen predictions."""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_evidence/final_submission"
LABELS = ["Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed"]
MODELS = ["resnet50", "mobilenetv2", "efficientnetb0"]
TITLES = ["ResNet50", "MobileNetV2", "EfficientNetB0"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_augmentations(manifest):
    # Match src/palmgrade/data.py. Draw transformations explicitly so the
    # parameters printed on the figure are the ones applied to the images.
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)
    flip = tf.keras.layers.RandomFlip("horizontal", seed=42)
    rotation = tf.keras.layers.RandomRotation(0.04, fill_mode="reflect", seed=43)
    zoom = tf.keras.layers.RandomZoom(0.1, fill_mode="reflect", seed=44)
    fig, axes = plt.subplots(5, 5, figsize=(16, 17))
    fig.subplots_adjust(left=.025, right=.985, top=.90, bottom=.055, hspace=.36, wspace=.08)
    headings = ["Original input", "Horizontal flip", "Rotation", "Zoom", "Combined sequence"]
    for col, heading in enumerate(headings):
        pos = axes[0, col].get_position()
        fig.text((pos.x0+pos.x1)/2, .928, heading, ha="center", fontsize=15,
                 weight="bold", color="#175b3b")
    fig.suptitle("Original training augmentation", fontsize=25, weight="bold", y=.985)
    fig.text(.5, .951, "One fixed training image per class · TensorFlow/Keras illustrative draws",
             ha="center", fontsize=13)
    records = []
    for i, label in enumerate(LABELS):
        row = min((r for r in manifest if r["split"] == "train" and int(r["label"]) == i),
                  key=lambda r: r["path"])
        path = ROOT / "Dataset/Images" / row["path"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Training image checksum mismatch: {row['path']}")
        image = tf.io.decode_jpeg(tf.io.read_file(str(path)), channels=3)
        image = tf.clip_by_value(tf.image.resize(tf.cast(image, tf.float32), (224, 224), antialias=True), 0., 255.)
        # Show a flip when the random layer draws one. This conditional draw
        # is illustrative and is not a record of a historical training epoch.
        attempts = 0
        while True:
            ft = flip.get_random_transformation(image)
            attempts += 1
            if ft["flip_horizontal"]:
                break
        rt = rotation.get_random_transformation(image)
        zt = zoom.get_random_transformation(image)
        flipped = flip.augment_image(image, transformation=ft)
        rotated = rotation.augment_image(image, transformation=rt)
        zoomed = zoom.augment_image(image, transformation=zt)
        combined = zoom.augment_image(rotation.augment_image(flipped, transformation=rt), transformation=zt)
        angle = float(rt["angle"].numpy().reshape(-1)[0]) * 180 / math.pi
        factor = float(zt["height_zoom"].numpy().reshape(-1)[0])
        captions = [f"{label}\n224 × 224 input", "Horizontal: yes\np = 0.5", f"Angle: {angle:+.2f}°\nfactor ±0.04 turns",
                    f"Scale: {factor:.4f}\nfactor ±0.1", f"Flip → rotate → zoom\n{angle:+.2f}° · {factor:.4f}"]
        for j, (im, caption) in enumerate(zip([image, flipped, rotated, zoomed, combined], captions)):
            ax = axes[i, j]
            ax.imshow(np.clip(im.numpy(), 0, 255).astype("uint8"))
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#b9c9be")
            ax.set_xlabel(caption, fontsize=11, labelpad=5, color="#173a28")
        records.append({"class": label, "path": row["path"], "sha256": row["sha256"],
                        "horizontal_flip": True, "flip_draw_attempts": attempts,
                        "rotation_degrees": angle, "zoom_sampling_scale": factor})
    fig.text(.5, .018, "Reflect fill · bilinear rotation/zoom · identical draws reused in the combined sequence",
             ha="center", fontsize=12, color="#375343")
    fig.savefig(OUT / "training_augmentation_comparison.png", dpi=200, facecolor="white")
    plt.close(fig)
    return records


def render_predictions(manifest):
    frozen = json.loads((ROOT / "report_evidence/final_revision_v1/figure_manifest.json").read_text())
    test = {r["path"]: r for r in manifest if r["split"] == "test"}
    output = {}
    for model, title in zip(MODELS, TITLES):
        rows = {r["path"]: r for r in read_csv(ROOT / "results" / f"{model}_predictions.csv")}
        examples = frozen["models"][model]["examples"]
        if len(rows) != len(test) or set(rows) != set(test) or len(examples) != 10:
            raise ValueError(f"Unexpected test membership or example count for {model}")
        fig, axes = plt.subplots(5, 2, figsize=(14, 20))
        for ax, example in zip(axes.flat, examples):
            path = example["path"]
            record = rows[path]
            probs = [float(record[label]) for label in LABELS]
            actual, predicted = int(record["true"]), int(record["predicted"])
            if (int(test[path]["label"]) != actual or np.argmax(probs) != predicted
                    or LABELS[actual] != example["actual"] or LABELS[predicted] != example["predicted"]
                    or max(probs) != example["confidence"] or (actual == predicted) != example["correct"]
                    or test[path]["sha256"] != example["sha256"]):
                raise ValueError(f"Frozen prediction mismatch: {model} {path}")
            image_path = ROOT / "Dataset/Images" / path
            if sha(image_path) != example["sha256"]:
                raise ValueError(f"Test image checksum mismatch: {path}")
            with Image.open(image_path) as image:
                ax.imshow(ImageOps.exif_transpose(image).convert("RGB"))
            ax.axis("off")
            status = "Correct" if example["correct"] else "Incorrect"
            ax.set_title(f"{status} · Actual: {example['actual']}\n"
                         f"Predicted: {example['predicted']} · Confidence: {example['confidence']:.1%}",
                         fontsize=19, weight="bold", color="#176b43" if example["correct"] else "#963b22", pad=10)
        fig.suptitle(f"{title} · Held-out test examples", fontsize=25, weight="bold", y=.985)
        fig.subplots_adjust(left=.035, right=.965, top=.91, bottom=.025, hspace=.38, wspace=.12)
        name = f"{model}_sample_predictions_large_labels.png"
        fig.savefig(OUT / name, dpi=170, facecolor="white")
        plt.close(fig)
        output[model] = {"figure": name, "examples": examples}
    return output


def main():
    if (OUT / "evidence_manifest.json").exists():
        raise FileExistsError("Preserve existing submission evidence; remove outputs explicitly to regenerate")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(ROOT / "manifests/split_v1.csv")
    training = render_augmentations(manifest)
    predictions = render_predictions(manifest)
    files = sorted(OUT.glob("*.png"))
    evidence = {"tensorflow": tf.__version__, "training_examples": training,
                "prediction_examples": predictions, "figure_sha256": {p.name: sha(p) for p in files}}
    (OUT / "evidence_manifest.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Verified and rendered {len(files)} figures")


if __name__ == "__main__":
    main()
