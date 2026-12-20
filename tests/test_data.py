import csv
import hashlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from palmgrade.data import CLASSES, balanced_class_weights, load_manifest, make_dataset


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_manifest(ROOT / "manifests" / "split_v1.csv")

    def test_class_coverage(self):
        for split in ("train", "validation", "test"):
            self.assertEqual({r["label"] for r in self.rows if r["split"] == split}, set(range(len(CLASSES))))

    def test_file_integrity(self):
        for row in self.rows:
            path = ROOT / "Dataset" / "Images" / row["path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row["sha256"], row["path"])

    def test_group_edges_do_not_cross_splits(self):
        by_path = {r["path"]: r for r in self.rows}
        with (ROOT / "manifests" / "group_edges_v1.csv").open(encoding="utf-8", newline="") as f:
            for edge in csv.DictReader(f):
                a, b = by_path[edge["image_a"]], by_path[edge["image_b"]]
                self.assertEqual(a["group_id"], b["group_id"])
                self.assertEqual(a["split"], b["split"])

    def test_training_weights(self):
        weights = balanced_class_weights(self.rows)
        self.assertEqual(set(weights), set(range(len(CLASSES))))
        self.assertTrue(all(w > 0 for w in weights.values()))

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"), "TensorFlow is not installed")
    def test_tensorflow_pipeline(self):
        import tensorflow as tf
        root = ROOT / "Dataset" / "Images"
        validation = make_dataset(self.rows, root, "validation", batch_size=2)
        x, y = next(iter(validation))
        self.assertEqual(tuple(x.shape), (2, 224, 224, 3))
        self.assertEqual(x.dtype, tf.float32)
        self.assertGreaterEqual(float(tf.reduce_min(x)), 0)
        self.assertLessEqual(float(tf.reduce_max(x)), 255)
        x_again, _ = next(iter(validation))
        tf.debugging.assert_equal(x, x_again)
        train = make_dataset(self.rows, root, "train", batch_size=2)
        tx, ty = next(iter(train))
        self.assertEqual(tuple(tx.shape), (2, 224, 224, 3))
        self.assertEqual(tuple(ty.shape), (2,))


if __name__ == "__main__":
    unittest.main()
