"""Audit historical TensorFlow resizing against the browser input tensors."""
import argparse
import json
from pathlib import Path
from verify_final_revision_offline import ROOT, OUT, LABELS, np, tf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-dir", required=True, type=Path)
    a = p.parse_args()
    output = OUT/"preprocessing_audit.json"
    if output.exists():
        raise FileExistsError("Preserve the preprocessing audit")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model = tf.keras.models.load_model(str(ROOT/"runs/resnet50/best.h5"), compile=False)
    browser = json.loads((OUT/"browser_results.json").read_text(encoding="utf-8"))
    rows = []
    for r in browser["selected"]:
        original = tf.io.decode_jpeg(tf.io.read_file(str(ROOT/"Dataset/Images"/r["path"])), channels=3)
        resized = tf.clip_by_value(tf.image.resize(tf.cast(original, tf.float32), (224,224), antialias=True), 0., 255.)
        recorded_input = resized[None, ...]
        browser_input = np.frombuffer((a.tensor_dir/(r["id"]+".rgb")).read_bytes(), dtype=np.uint8)
        browser_input = browser_input.reshape(1,224,224,3).astype(np.float32)
        historical_p = np.array(r["offline_recorded_probabilities"])
        p_tf = model(recorded_input, training=False).numpy()[0]
        p_web = model(browser_input, training=False).numpy()[0]
        rows.append({"id": r["id"], "historical_resize_max_probability_error": float(np.max(abs(p_tf-historical_p))),
                     "browser_vs_historical_resize_max_probability_difference": float(np.max(abs(p_web-p_tf))),
                     "mean_absolute_pixel_difference": float(np.mean(abs(browser_input-recorded_input.numpy()))),
                     "historical_resize_class": LABELS[int(p_tf.argmax())],
                     "browser_resize_class": LABELS[int(p_web.argmax())]})
    output.write_text(json.dumps({"note": "Original TensorFlow JPEG decode and antialiased resize versus "
        "browser canvas high-quality resize. CPU inference; historical runs may use GPU math.",
        "rows": rows}, indent=2)+"\n", encoding="utf-8")
    print("Audited", len(rows), "resize comparisons")


if __name__ == "__main__":
    main()
