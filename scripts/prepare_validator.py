"""Build validator data from the fixed palm split and attributed Open Images V6 validation images.
No image data is committed. Source metadata and deterministic author grouping are retained.
"""
import argparse, csv, hashlib, io, random, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://storage.googleapis.com/openimages/"
FILES = {
    "classes.csv": BASE+"v6/oidv6-class-descriptions.csv",
    "labels.csv": BASE+"v5/validation-annotations-human-imagelabels.csv",
    "metadata.csv": BASE+"2018_04/validation/validation-images-with-rotation.csv",
}
CATEGORIES = {
    "similar_fruit": ["Pineapple", "Jackfruit", "Coconut"],
    "documents": ["Document", "Book"],
    "artwork": ["Painting", "Drawing"],
    "other_fruit": ["Apple", "Banana", "Orange", "Grape", "Strawberry", "Lemon", "Pear", "Peach", "Watermelon"],
    "people": ["Person"],
    "vehicles": ["Car", "Motorcycle", "Truck", "Bus", "Bicycle"],
    "animals": ["Dog", "Cat", "Bird", "Horse", "Cow"],
    "buildings": ["Building", "House", "Church", "Skyscraper"],
}
FIELDS = ["path","label","category","split","group_id","sha256","source","source_url","author","author_url","license","original_label"]

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as f: return f.read()
        except Exception:
            if attempt == 3: raise
            time.sleep(2**attempt)

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

def dhash(path):
    with Image.open(path) as im:
        a = list(ImageOps.grayscale(im).resize((9,8),Image.Resampling.LANCZOS).getdata())
    return sum((a[y*9+x] > a[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))

def main():
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError: pass
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=16)
    args=p.parse_args()
    data=ROOT/"validator_data"; cache=data/"metadata"; cache.mkdir(parents=True,exist_ok=True)
    images=data/"openimages"; images.mkdir(exist_ok=True)
    for name,url in FILES.items():
        if not (cache/name).exists(): (cache/name).write_bytes(fetch(url))
    names={r["LabelName"]:r["DisplayName"] for r in read(cache/"classes.csv")}
    meta={r["ImageID"]:r for r in read(cache/"metadata.csv")}
    labels=defaultdict(set)
    for r in read(cache/"labels.csv"):
        if r["Confidence"]=="1": labels[r["ImageID"]].add(names.get(r["LabelName"],""))
    # Assign each image once, prioritizing the smaller, more specific categories.
    candidates=defaultdict(list)
    for id,ls in labels.items():
        m=meta.get(id)
        if not m or m["License"]!="https://creativecommons.org/licenses/by/2.0/": continue
        category=next((c for c,values in CATEGORIES.items() if ls.intersection(values)),None)
        if not category: continue
        group=m["AuthorProfileURL"] or m["Author"] or id
        n=int(digest("oi-author-v1:"+group)[:8],16)%100
        split="train" if n<70 else "validation" if n<85 else "test"
        candidates[category,split].append((id,category,split,group,m,sorted(ls.intersection(CATEGORIES[category]))[0]))
    jobs=[]
    for key,items in sorted(candidates.items()):
        items.sort(key=lambda x:digest("sample-v1:"+x[0]))
        limit={"train":230,"validation":55,"test":55}[key[1]]
        jobs.extend(items[:limit])
    def download(item):
        id,cat,split,group,m,label=item
        path=images/(id+".jpg")
        if not path.exists():
            raw=fetch("https://open-images-dataset.s3.amazonaws.com/validation/"+id+".jpg")
            with Image.open(io.BytesIO(raw)) as im: im.verify()
            path.write_bytes(raw)
        return item,path
    downloaded=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(download,j) for j in jobs]
        for f in as_completed(futures):
            try: downloaded.append(f.result())
            except Exception as e: print("Download failed",str(e)[:100],flush=True)
    print("Downloaded",len(downloaded),flush=True)
    original=read(ROOT/"manifests/split_v1.csv")
    rows=[]
    hashes=set(); perceptual=[]
    for r in sorted(original,key=lambda r:r["path"]):
        path=ROOT/"Dataset/Images"/r["path"]
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        if h!=r["sha256"]: raise ValueError("Original checksum mismatch: "+r["path"])
        rows.append(dict(path=path.relative_to(ROOT).as_posix(),label=1,category="oil_palm",split=r["split"],
                         group_id="palm:"+r["group_id"],sha256=h,source="Mendeley 424y96m6sw.1",
                         source_url="https://data.mendeley.com/datasets/424y96m6sw/1",
                         author="Kamal et al.",author_url="",license="CC BY 4.0",original_label=r["class_name"]))
        hashes.add(h); perceptual.append(dhash(path))
    # Reject exact and near duplicates among negatives and against original palms.
    for item,path in sorted(downloaded,key=lambda x:digest(x[0][0])):
        id,cat,split,group,m,label=item
        h=hashlib.sha256(path.read_bytes()).hexdigest()
        ph=dhash(path)
        if h in hashes or any((ph^old).bit_count()<=4 for old in perceptual): continue
        hashes.add(h); perceptual.append(ph)
        rows.append(dict(path=path.relative_to(ROOT).as_posix(),label=0,category=cat,split=split,
                         group_id="oi-author:"+digest(group)[:20],sha256=h,source="Open Images V6 validation",
                         source_url=m["OriginalLandingURL"],author=m["Author"],author_url=m["AuthorProfileURL"],
                         license=m["License"],original_label=label))
    out=ROOT/"manifests/validator_v1.csv"; out.parent.mkdir(exist_ok=True)
    with out.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    print(Counter((r["split"],r["category"]) for r in rows),flush=True)

if __name__=="__main__": main()
