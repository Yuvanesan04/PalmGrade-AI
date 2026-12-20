"""Run a comparable budget for all backbones, then select and test."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--head-epochs", type=int, default=5)
    p.add_argument("--fine-epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--dataset", type=Path, default=ROOT / "Dataset" / "Images")
    args = p.parse_args()
    def run(script, *extra):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, extra)], check=True, cwd=ROOT)
    for model in ("resnet50", "mobilenetv2", "efficientnetb0"):
        run("train.py", "--model", model, "--head-epochs", args.head_epochs, "--fine-epochs", args.fine_epochs,
            "--batch-size", args.batch_size, "--out", args.runs, "--dataset", args.dataset)
    common = ("--runs", args.runs, "--out", args.results, "--dataset", args.dataset, "--batch-size", args.batch_size)
    run("evaluate.py", "select", *common)
    run("evaluate.py", "test", *common)


if __name__ == "__main__":
    main()
