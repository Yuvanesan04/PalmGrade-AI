"""Tests for the fail-closed validator and split integrity."""
import csv,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from palmgrade.validator import accepted_probability,load_threshold,resolve_validator

class ValidatorTests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(accepted_probability([.2],.5),(.2,False))
        self.assertEqual(accepted_probability([.5],.5),(.5,True))
        for score in [float("nan"),float("inf"),-1,2]:
            with self.assertRaises(ValueError): accepted_probability([score],.5)
    def test_missing_validator_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError): resolve_validator(tmp)
    def test_invalid_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/"validator_manifest.json").write_text(json.dumps({"threshold":"NaN"}))
            with self.assertRaises(ValueError): load_threshold(tmp)
    def test_manifest_groups_and_hashes(self):
        with (ROOT/"manifests/validator_v2.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        seen={}
        for r in rows:
            self.assertIn(r["split"],("train","validation","test"))
            for field in ("group_id","sha256"):
                key=(field,r[field])
                self.assertEqual(seen.setdefault(key,r["split"]),r["split"],key)
        for split in ("train","validation","test"):
            self.assertEqual({r["label"] for r in rows if r["split"]==split},{"0","1"})
    def test_commons_authors_separated(self):
        with (ROOT/"manifests/validator_commons_v1.csv").open(encoding="utf-8",newline="") as f:
            rows=list(csv.DictReader(f))
        authors={}
        for r in rows: self.assertEqual(authors.setdefault(r["author"],r["split"]),r["split"])
if __name__=="__main__": unittest.main()
