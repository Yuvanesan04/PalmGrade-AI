"""Capture live dashboard evidence using only fixed held-out test images."""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed"]
URL = "https://yuvanesan04.github.io/PalmGrade-AI/"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tensor-dir", type=Path, required=True,
                   help="Temporary local directory for browser-resized RGB tensors")
    p.add_argument("--browser", default=None, help="Chromium executable, if needed")
    a = p.parse_args()
    out = Path(os.environ.get("PALMGRADE_FINAL_EVIDENCE", ROOT/"report_evidence/final_revision_v1"))
    if (out/"browser_results.json").exists():
        raise FileExistsError("Preserve the existing verification")
    out.mkdir(parents=True, exist_ok=True)
    a.tensor_dir.mkdir(parents=True, exist_ok=True)
    manifest = {r["path"]: r for r in read_csv(ROOT/"manifests/split_v1.csv") if r["split"] == "test"}
    predictions = read_csv(ROOT/"results/resnet50_predictions.csv")
    if len(manifest) != 709 or {r["path"] for r in predictions} != set(manifest):
        raise ValueError("Prediction paths do not match the fixed 709-image test split")
    for r in predictions:
        if int(r["true"]) != int(manifest[r["path"]]["label"]):
            raise ValueError("Label mismatch")
    selected, attempts = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=a.browser, headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page = context.new_page()
        response = page.goto(URL, wait_until="domcontentloaded", timeout=90000)
        if not response or response.status != 200:
            raise RuntimeError("Dashboard did not return HTTP 200")
        for true in range(5):
            for correct in (True, False):
                candidates = [r for r in predictions if int(r["true"]) == true and
                              (r["true"] == r["predicted"]) == correct and
                              max(float(r[k]) for k in LABELS) >= .60]
                candidates.sort(key=lambda r: (-max(float(r[k]) for k in LABELS), r["path"]))
                for r in candidates[:12]:
                    path = ROOT/"Dataset/Images"/r["path"]
                    if digest(path) != manifest[r["path"]]["sha256"]:
                        raise ValueError("Image checksum mismatch: " + r["path"])
                    page.locator("#clear").click()
                    page.locator("#file").set_input_files(str(path))
                    page.wait_for_function("""() => {
                        const s = document.querySelector('#status').textContent;
                        return s.includes('Classification complete') || s.includes('rejected or uncertain') ||
                          s.includes('confidence is low') || s.includes('Classification unavailable');
                    }""", timeout=120000)
                    status = page.locator("#status").inner_text()
                    attempt = {"path": r["path"], "status": status}
                    attempts.append(attempt)
                    if "Classification unavailable" in status:
                        raise RuntimeError(status)
                    if not page.locator("#prediction").is_visible():
                        continue
                    category = page.locator("#category").inner_text()
                    if category not in LABELS or (category == LABELS[true]) != correct:
                        continue
                    bars = page.locator("#bars .barrow").all_inner_texts()
                    displayed = [float(re.findall(r"([0-9.]+)%", b)[-1])/100 for b in bars]
                    if len(displayed) != 5:
                        raise ValueError("Missing displayed probabilities")
                    tensor = page.evaluate("""async () => {
                        const bitmap = await createImageBitmap(document.querySelector('#file').files[0]);
                        const canvas = document.createElement('canvas'); canvas.width=canvas.height=224;
                        const ctx=canvas.getContext('2d',{willReadFrequently:true});
                        ctx.imageSmoothingQuality='high'; ctx.drawImage(bitmap,0,0,224,224); bitmap.close();
                        const rgba=ctx.getImageData(0,0,224,224).data;
                        let s=''; for(let i=0;i<rgba.length;i+=4)
                          s+=String.fromCharCode(rgba[i],rgba[i+1],rgba[i+2]);
                        return btoa(s);
                    }""")
                    key = f"{true}_{'correct' if correct else 'incorrect'}"
                    (a.tensor_dir/(key+".rgb")).write_bytes(base64.b64decode(tensor))
                    shot = key + ".png"
                    page.screenshot(path=str(out/shot), full_page=True, animations="disabled")
                    selected.append({"id": key, "path": r["path"], "image_sha256": manifest[r["path"]]["sha256"],
                        "actual": LABELS[true], "offline_recorded_class": LABELS[int(r["predicted"])],
                        "offline_recorded_probabilities": [float(r[k]) for k in LABELS],
                        "dashboard_class": category, "dashboard_confidence": page.locator("#confidence").inner_text(),
                        "dashboard_latency": page.locator("#latency").inner_text(),
                        "dashboard_probabilities_rounded": displayed, "status": status, "screenshot": shot})
                    break
                else:
                    print("No issued matching example found", LABELS[true], correct, flush=True)
        context.close()
        browser.close()
    report = {"url": URL, "captured_utc": datetime.now(timezone.utc).isoformat(),
              "selection": "Highest recorded confidence first within each true-class/correctness stratum, "
                           "limited to 12 attempts per stratum. Only issued dashboard grades are pictured.",
              "test_count": len(manifest), "selected": selected, "attempts": attempts}
    (out/"browser_results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if len(selected) != 10:
        raise RuntimeError(f"Only {len(selected)} of 10 strata verified; see browser_results.json")
    print("Verified", len(selected), "live examples", flush=True)


if __name__ == "__main__":
    main()
