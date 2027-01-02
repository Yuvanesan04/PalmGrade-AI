"""Render report tables from recorded benchmark and independent predictions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "results/inference_study_v1")
    args = parser.parse_args()
    d = args.study
    load = lambda name: json.loads((d / name).read_text(encoding="utf-8"))
    bench, test, audit = load("summary.json"), load("independent_summary.json"), load("duplicate_audit.json")
    with (d / "image_manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    with (d / "independent_predictions.csv").open(encoding="utf-8", newline="") as f:
        predictions = list(csv.DictReader(f))
    scenes = Counter(r["scene"] for r in manifest if r["valid"] == "1")
    rejected = [r for r in predictions if r["valid"] == "1" and r["validator_accepted"] == "False"]
    pct = lambda x: "—" if x is None else f"{100*x:.2f}%"
    interval = lambda x: "—" if x is None else f"{pct(x[0])}–{pct(x[1])}"
    lines = [
        "# Frozen-model inference study",
        "",
        "## Standardised GPU benchmark",
        "",
        f"Hardware reported by nvidia-smi: {bench['hardware']}. TensorFlow {next(iter(bench['models'].values()))['tensorflow']}.",
        f"{bench['rounds']} isolated processes per model, {bench['warmup_per_batch']} warm-up calls per batch size and {bench['iterations_per_round']} timed calls per round. Model order was shuffled deterministically.",
        "",
        "The same 16 validation images were resized to RGB 224×224 and kept on the GPU. Each timed call includes TensorFlow dispatch and output synchronisation with numpy(), using tf.function, float32 tensors, TF32 enabled, inference mode and no XLA. Image decoding and host-to-device input transfer are excluded. The model's own preprocessing is included. Batch 16 throughput is 16 divided by mean batch time. Timings are wall-clock measurements and can vary with GPU temperature and other system activity.",
        "",
        "| Model | Parameters | Weight tensors MiB | Inference H5 MiB | Batch 1 mean ms | Batch 1 median ms | Batch 1 p95 ms | Batch 16 median ms | Batch 16 p95 ms | Batch 16 images/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in bench["models"].items():
        a, b = m["batches"]["1"], m["batches"]["16"]
        lines.append(f"| {name} | {m['parameters']:,} | {m['weight_tensor_bytes']/2**20:.2f} | {m['inference_h5_bytes']/2**20:.2f} | {a['mean_ms']:.2f} | {a['median_ms']:.2f} | {a['p95_ms']:.2f} | {b['median_ms']:.2f} | {b['p95_ms']:.2f} | {b['images_per_second_at_mean']:.2f} |")
    lines += ["", "| Model | Batch 1 mean by round, ms | Batch 16 mean by round, ms |", "|---|---|---|"]
    for name, m in bench["models"].items():
        one = ", ".join(f"{v:.2f}" for v in m["batches"]["1"]["round_mean_ms"])
        sixteen = ", ".join(f"{v:.2f}" for v in m["batches"]["16"]["round_mean_ms"])
        lines.append(f"| {name} | {one} | {sixteen} |")
    lines += [
        "",
        "H5 sizes are newly serialised full inference models with optimizer state excluded. Weight tensor bytes count trainable and non-trainable tensors. These are disk sizes, not peak GPU memory. The temporary H5 files were reloaded and compared on one validation image.",
        "",
        "| Model | Original checkpoint SHA-256 | Reload max absolute error |",
        "|---|---|---:|",
    ]
    for name, m in bench["models"].items():
        lines.append(f"| {name} | `{m['checkpoint_sha256']}` | {m['reload_max_abs_error']:.3g} |")
    lines += [
        "",
        "Raw per-call timings and round means are in the round JSON files and summary.json.",
        "",
        "## Independent image study",
        "",
        f"{len(manifest)} images from {len(set(r['group_id'] for r in manifest))} credited author groups. Sources and licences for every image are in image_manifest.csv. Images were selected by visual review before scoring. The binary positive label means a visible oil palm fruit bunch. iNaturalist observations are research-grade Elaeis guineensis; Commons identification follows the source description and visual review. Open Images negatives were manually screened for their displayed category.",
        f"The SHA-256 and 64-bit dHash audit compared against {audit['prior_images']:,} prior images and within this study. At distance ≤ {audit['dhash_max_distance']}, it found {len(audit['matches'])} candidate matches. Hash screening cannot exclude all near-duplicates or shared scenes.",
        "",
        "| Source | Images |",
        "|---|---:|",
    ]
    for source, n in sorted(Counter(r["source"] for r in manifest).items()):
        lines.append(f"| {source} | {n} |")
    lines += [
        "",
        f"The frozen validator threshold was {test['threshold']:.9f}. The grader confidence cutoff remained {test['grade_min_confidence']:.2f}. No threshold or checkpoint was selected using these images.",
        "",
        "| Actual / predicted | Invalid | Valid |",
        "|---|---:|---:|",
        f"| Invalid | {test['confusion_matrix'][0][0]} | {test['confusion_matrix'][0][1]} |",
        f"| Valid | {test['confusion_matrix'][1][0]} | {test['confusion_matrix'][1][1]} |",
        "",
        "| Accuracy | Precision | Recall | F1 | False acceptance | False rejection |",
        "|---:|---:|---:|---:|---:|---:|",
        f"| {pct(test['accuracy'])} | {pct(test['precision'])} | {pct(test['recall'])} | {pct(test['f1'])} | {pct(test['false_acceptance_rate'])} | {pct(test['false_rejection_rate'])} |",
        "",
        f"Wilson 95% intervals are {interval(test['far_wilson95'])} for false acceptance and {interval(test['frr_wilson95'])} for false rejection. These image-level intervals do not account for correlated scenes or author groups.",
        "",
        "| Category | Images | Accepted | Acceptance |",
        "|---|---:|---:|---:|",
    ]
    for cat, v in test["categories"].items():
        lines.append(f"| {cat} | {v['n']} | {v['accepted']} | {pct(v['acceptance_rate'])} |")
    lines += ["", "| Grader | Valid grades issued | Invalid grades issued |", "|---|---:|---:|"]
    for name, v in test["grader_outputs"].items():
        lines.append(f"| {name} | {v['valid_grades_issued']} | {v['invalid_grades_issued']} |")
    lines += [
        "",
        "Per-image validator scores, decisions, grader confidence and issued grades are in independent_predictions.csv. Rejected images never reach the graders. A blank grade after acceptance denotes grader abstention. Ripeness ground truth was not independently verified, so grade accuracy and complete end-to-end grade accuracy cannot be calculated from this study. The sample is a convenience sample and contains few genuine bunch photographs. All positives came from iNaturalist and Wikimedia Commons, and all negatives came from Open Images. Source is therefore confounded with the label, and source shortcuts cannot be ruled out.",
        "",
        "Positive scenes " + ", ".join(f"{k} {v}" for k, v in sorted(scenes.items())) + ". Rejected positives " + (", ".join(f"{r['id']} (score {float(r['validator_score']):.6f})" for r in rejected) or "none") + ". See the evidence contact sheets for images and predicted outputs, with credits and licences in image_manifest.csv.",
        "",
        "The original 88.43% is ResNet50's five-class accuracy on the original fixed test split, recorded in results/test_summary.json. It remains a separate result and is not the binary study accuracy.",
        "",
        "## Reproduction and evidence",
        "",
        "Use the existing GPU TensorFlow environment and original local checkpoints and datasets. Run the following from the repository root. Choose a fresh output directory for a repeat benchmark or evaluation to preserve evidence.",
        "",
        "```powershell",
        "python scripts/restore_study_images.py",
        "python scripts/audit_study_duplicates.py",
        "python scripts/benchmark_inference.py --out results/inference_study_repeat",
        "python scripts/evaluate_independent_study.py --study results/inference_study_repeat",
        "```",
        "",
        "For a repeat evaluation, first copy image_manifest.csv and its images directory into the new output directory. The duplicate audit and report scripts accept --study. The source images are resized and JPEG-encoded as documented in restore_study_images.py. Each image retains its listed licence and attribution. Source links and licence URLs are recorded in the manifest.",
        "",
    ]
    (d / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
