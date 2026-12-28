"""Download the manually reviewed, test-only Wikimedia Commons challenge images."""
import csv,hashlib,io,sys,time
from pathlib import Path
from PIL import Image
from urllib.request import Request,urlopen
ROOT=Path(__file__).resolve().parents[1]
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError: pass
with (ROOT/"manifests/validator_commons_v1.csv").open(encoding="utf-8",newline="") as f:
    for r in csv.DictReader(f):
        path=ROOT/r["path"];path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            request=Request(r["file_url"]+"?pg="+str(time.time_ns()),headers={"User-Agent":"PalmGradeResearch/1.0 (https://github.com/Yuvanesan04/PalmGrade-AI; academic research)"})
            with urlopen(request,timeout=120) as response: raw=response.read()
            with Image.open(io.BytesIO(raw)) as image:
                image=image.convert("RGB");image.thumbnail((700,700));image.save(path,quality=90)
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=r["sha256"]:
            raise ValueError("Derivative checksum differs, check Pillow version and source: "+r["path"])
        print(r["path"])
