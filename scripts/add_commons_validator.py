"""Append author-separated Commons positives to the validator manifest."""
import csv,hashlib
from pathlib import Path
from prepare_validator import ROOT,FIELDS,digest,read,dhash
def main():
    rows=read(ROOT/"manifests/validator_v2_base.csv")
    commons=read(ROOT/"manifests/validator_commons_v1.csv")
    hashes={r["sha256"] for r in rows};ph=[dhash(ROOT/r["path"]) for r in rows]
    for r in commons:
        if r["split"]=="test": continue
        d=dhash(ROOT/r["path"])
        if r["sha256"] in hashes or any((d^old).bit_count()<=4 for old in ph): continue
        hashes.add(r["sha256"]);ph.append(d)
        rows.append(dict(path=r["path"],label=r["label"],category="oil_palm_external",split=r["split"],
                         group_id="commons:"+digest(r["author"])[:20],sha256=r["sha256"],source="Wikimedia Commons",
                         source_url=r["source_url"],author=r["author"],author_url="",license=r["license_url"],
                         original_label="reviewed oil palm bunch"))
    with (ROOT/"manifests/validator_v2.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
if __name__=="__main__": main()
