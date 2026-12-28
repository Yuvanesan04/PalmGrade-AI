"""Supplement with hard negatives and reviewed palm-tree images from Open Images.
The official Open Images test partition is resplit by author for this experiment.
"""
import argparse,csv,hashlib,io,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from PIL import Image,ImageOps,ImageDraw
from prepare_validator import fetch,read,digest,dhash,FIELDS,ROOT,BASE
D=ROOT/"validator_data"
EXTRA={"Pineapple","Jackfruit","Coconut"}
def main():
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError: pass
    p=argparse.ArgumentParser();p.add_argument("--build",action="store_true");a=p.parse_args()
    cache=D/"metadata";cache.mkdir(parents=True,exist_ok=True)
    for name,url in {"test_labels.csv":BASE+"v5/test-annotations-human-imagelabels.csv",
                     "test_metadata.csv":BASE+"2018_04/test/test-images-with-rotation.csv"}.items():
        if not (cache/name).exists(): (cache/name).write_bytes(fetch(url))
    names={r["LabelName"]:r["DisplayName"] for r in read(cache/"classes.csv")}
    meta={r["ImageID"]:r for r in read(cache/"test_metadata.csv")}
    labels={}
    for r in read(cache/"test_labels.csv"):
        name=names.get(r["LabelName"])
        if r["Confidence"]=="1" and name in EXTRA|{"Palm tree"}: labels.setdefault(r["ImageID"],set()).add(name)
    base=read(ROOT/"manifests/validator_v1.csv")
    used={Path(r["path"]).stem for r in base if r["source"].startswith("Open Images")}
    candidates={}
    for id,ls in labels.items():
        m=meta.get(id)
        if id in used or not m or m["License"]!="https://creativecommons.org/licenses/by/2.0/": continue
        author=m["AuthorProfileURL"] or m["Author"] or id
        n=int(digest("oi-author-v1:"+author)[:8],16)%100
        split="train" if n<70 else "validation" if n<85 else "test"
        if "Palm tree" in ls and not ls.intersection(EXTRA):
            if split=="test": continue
            cat="palm_review"
        else: cat="similar_fruit"
        candidates[id]={"id":id,"split":split,"category":cat,"group_id":"oi-author:"+digest(author)[:20],
                        "metadata":m,"label":sorted(ls)[0]}
    chosen=[]
    for cat,limits in {"palm_review":{"train":100,"validation":25},"similar_fruit":{"train":180,"validation":40,"test":40}}.items():
        for split,limit in limits.items():
            group=[v for v in candidates.values() if v["category"]==cat and v["split"]==split]
            chosen+=sorted(group,key=lambda v:digest("extra-v1:"+v["id"]))[:limit]
    folder=D/"supplement";folder.mkdir(exist_ok=True)
    def dl(r):
        f=folder/(r["id"]+".jpg")
        if not f.exists():
            raw=fetch("https://open-images-dataset.s3.amazonaws.com/test/"+r["id"]+".jpg")
            Image.open(io.BytesIO(raw)).verify();f.write_bytes(raw)
        return r
    ready=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for f in as_completed([pool.submit(dl,r) for r in chosen]):
            try: ready.append(f.result())
            except Exception as e: print("Download failed",e,flush=True)
    ready.sort(key=lambda r:r["id"])
    (folder/"candidates.json").write_text(json.dumps(ready,indent=2),encoding="utf-8")
    review=[r for r in ready if r["category"]=="palm_review"]
    for start in range(0,len(review),40):
        batch=review[start:start+40]
        sheet=Image.new("RGB",(1000,((len(batch)+4)//5)*150),"white");draw=ImageDraw.Draw(sheet)
        for i,r in enumerate(batch):
            with Image.open(folder/(r["id"]+".jpg")) as im:
                im.thumbnail((190,123));x=i%5*200;y=i//5*150;sheet.paste(im,(x,y))
            draw.text((x,y+124),r["id"]+" "+r["split"],fill="black")
        sheet.save(folder/("review"+str(start)+".jpg"))
    if not a.build:
        print("Downloaded",len(ready),"review",len(review),flush=True);return
    reviews={r["id"]:r["decision"] for r in read(ROOT/"manifests/validator_palm_review_v1.csv")}
    hashes={r["sha256"] for r in base}; ph=[dhash(ROOT/r["path"]) for r in base]
    for r in ready:
        cat=r["category"];label=0
        if cat=="palm_review":
            decision=reviews.get(r["id"],"exclude")
            if decision=="exclude": continue
            if decision not in ("valid","no_bunch"): raise ValueError(decision)
            label=int(decision=="valid");cat="oil_palm_external" if label else "palm_no_bunch"
        f=folder/(r["id"]+".jpg");h=hashlib.sha256(f.read_bytes()).hexdigest();d=dhash(f)
        if h in hashes or any((d^old).bit_count()<=4 for old in ph): continue
        hashes.add(h);ph.append(d);m=r["metadata"]
        base.append(dict(path=f.relative_to(ROOT).as_posix(),label=label,category=cat,split=r["split"],
                         group_id=r["group_id"],sha256=h,source="Open Images V6 test (resplit)",
                         source_url=m["OriginalLandingURL"],author=m["Author"],author_url=m["AuthorProfileURL"],
                         license=m["License"],original_label=r["label"]))
    with (ROOT/"manifests/validator_v2_base.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(base)
    from collections import Counter
    print(Counter((r["split"],r["category"]) for r in base))
if __name__=="__main__": main()
