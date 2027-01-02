"""Create labelled contact sheets from licensed study images and frozen predictions."""
import argparse
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=Path, default=ROOT / "results/inference_study_v1")
    args = parser.parse_args()
    d = args.study
    def read(name):
        with (d / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    manifest = read("image_manifest.csv")
    predictions = {r["id"]: r for r in read("independent_predictions.csv")}
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    dest = d / "evidence"
    dest.mkdir(exist_ok=True)
    for start in range(0, len(manifest), 15):
        sheet = Image.new("RGB", (1080, 1320), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(manifest[start:start+15]):
            x, y = (i % 3)*360, (i // 3)*256
            with Image.open(d / row["path"]) as image:
                image = ImageOps.contain(image.convert("RGB"), (344, 165))
                sheet.paste(image, (x + (360-image.width)//2, y))
            pred = predictions[row["id"]]
            accepted = pred["validator_accepted"] == "True"
            labels = [
                row["id"] + "  " + row["category"],
                f"Validator {float(pred['validator_score']):.3f}  " + ("accepted" if accepted else "rejected"),
                "R50 / MNV2 / EBN0",
                " / ".join(pred[name+"_grade"] or "—" for name in ("resnet50", "mobilenetv2", "efficientnetb0")),
            ]
            for j, label in enumerate(labels):
                draw.text((x+7, y+168+j*19), label, fill="black", font=font)
        draw.text((8, 1290), "Image credits and licences in image_manifest.csv. Images resized for display.", fill="black", font=font)
        sheet.save(dest / f"contact_{start//15+1:02}.jpg", quality=90)


if __name__ == "__main__":
    main()
