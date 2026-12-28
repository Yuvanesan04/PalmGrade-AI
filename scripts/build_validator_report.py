"""Build the report update from recorded measurements."""
import csv,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p): return json.loads((ROOT/p).read_text(encoding="utf-8"))
def main():
    m=read("results/validator_v1/metrics.json"); ext=read("results/validator_v1/external.json")["binary"]
    cal=read("results/validator_v1/calibration.json"); export=read("docs/validator.json")
    train=read("results/validator_v1/training.json")
    with (ROOT/"manifests/validator_v2.csv").open(encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
    counts=Counter((r["split"],r["label"]) for r in rows)
    b=m["binary"];e=m["end_to_end"];cm=b["confusion_matrix"]
    lines=["# Two-stage technical report update","",
        "## Method","",
        "A MobileNetV2 ImageNet backbone and sigmoid head validate oil palm bunches before the unchanged ResNet50 grades ripeness. Both dashboards use the same gate for uploads, camera captures and examples. The grader abstains below the pre-existing 0.60 low-confidence cutoff. Missing or invalid validator artifacts prevent grading.","",
        "The original three models, original split and v1.0.0 weights remain preserved. The original ResNet50 accuracy of 88.43% is the recorded single-stage result.","",
        "## Data","",
        "| Partition | Valid | Invalid |","|---|---:|---:|"]
    for s in ("train","validation","test"): lines.append(f"| {s} | {counts[s,'1']} | {counts[s,'0']} |")
    lines+=["","The valid collection uses the original fixed split plus three Commons training images and one Commons validation image. The primary test uses the original palm test images and Open Images negatives. The separate Commons test contains five valid bunch images and one plantation image. See [methodology](validator.md) and the [manifest](../manifests/validator_v2.csv) for provenance and grouping.","",
        "## Training and export","",
        f"Training ran on {', '.join(train['gpu'])} with TensorFlow {train['tensorflow']}, batch size {train['batch']} and seed {train['seed']}. The selected stage was {train['selected_stage']}. Validation loss was {train['validation_loss'][train['selected_stage']]:.6f}.",
        f"The threshold {cal['threshold']:.6f} was selected using validation only, maximising valid recall under a 5% empirical false-acceptance limit. Validation FAR was {cal['validation_far']:.2%} and valid recall was {cal['validation_valid_recall']:.2%}.",
        f"ONNX parity on {export['validation_parity']['samples']} validation images gave maximum absolute error {export['validation_parity']['max_absolute_error']:.3g} and {export['validation_parity']['decision_agreement']:.0%} decision agreement.","",
        "![Training curves](../results/validator_v1/training_curves.png)","",
        "## Primary held-out results","",
        f"Binary accuracy {b['accuracy']:.2%}, precision {b['precision']:.2%}, recall {b['recall']:.2%}, F1 {b['f1']:.2%}. FAR {b['false_acceptance_rate']:.2%}, FRR {b['false_rejection_rate']:.2%}.",
        f"The confusion matrix in actual-row and predicted-column order [invalid, valid] is {cm}.","",
        "![Validator confusion matrix](../results/validator_v1/confusion.png)","",
        f"Two-stage accuracy was {e['accuracy']:.2%} on {e['n']} mixed images. Valid-fruit grading accuracy including validator and grade-confidence abstentions was {e['valid_fruit_accuracy_including_rejections']:.2%} on 709 images. The mixed accuracy depends on the chosen class mixture. The original 88.43% single-stage result remains separately recorded. One near-tied original grade changed in this CPU re-evaluation.","",
        "| Category | Test images | Accepted |","|---|---:|---:|"]
    for name,c in m["categories"].items():
        if "accepted" in c: lines.append(f"| {name} | {c['n']} | {c['accepted']} |")
    lines+=["","| Ripeness | Test images | Rejected | Correct grade |","|---|---:|---:|---:|"]
    for name,c in m["categories"].items():
        if "rejected" in c: lines.append(f"| {name} | {c['n']} | {c['rejected']} | {c['correct']} |")
    lines+=["","## Independent challenge","",
        f"The separately sourced Commons test accepted {int(ext['confusion_matrix'][1][1])} of 5 valid images and rejected {int(ext['confusion_matrix'][0][0])} of 1 invalid image. Valid recall was {ext['recall']:.0%} and FRR was {ext['false_rejection_rate']:.0%}. No verified ripeness labels were available for this challenge.",
        "This is a very small convenience sample, including related photographers and on-tree views. The result shows that the primary test does not establish reliable acceptance on new sources. Most valid training images came from the original collection. Source shortcuts and unseen farms remain important risks. More independently collected bunch images and hard negatives are needed before operational use.","",
        "## Evidence","",
        "The [metrics](../results/validator_v1/metrics.json), [per-image predictions](../results/validator_v1/predictions.csv), [external results](../results/validator_v1/external.json), [training history](../results/validator_v1/history.csv) and [calibration](../results/validator_v1/calibration.json) contain the recorded measurements. The dashboards are decision-support prototypes. Human review remains necessary.",""]
    (ROOT/"docs/validator_report.md").write_text("\n".join(lines),encoding="utf-8")
if __name__=="__main__": main()
