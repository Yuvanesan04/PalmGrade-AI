"""CPU-only checks for the optimisation study protocol."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import numpy as np
from palmgrade.optimisation_v2 import configs, metrics, partition, probabilities, rows, temperature


class StudyProtocolTests(unittest.TestCase):
    def test_fixed_group_roles(self):
        roles = partition()
        self.assertEqual(sum(map(len, roles.values())), sum(r["split"] == "validation" for r in rows()))
        groups = [{r["group_id"] for r in rr} for rr in roles.values()]
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i] & groups[j])
        self.assertTrue(all(r["split"] == "validation" for rr in roles.values() for r in rr))

    def test_metrics_and_calibration(self):
        p = np.eye(5)*.8 + .04
        m = metrics(np.arange(5), p, [True, True, False, False, True])
        self.assertEqual(m["accuracy"], 1.)
        self.assertEqual(m["macro_f1"], 1.)
        self.assertEqual(m["coverage"], .6)
        self.assertEqual(m["selective_accuracy"], 1.)
        self.assertTrue(np.array_equal(temperature(p, 2).argmax(1), p.argmax(1)))
        with self.assertRaises(ValueError):
            probabilities(np.zeros((2, 5)))

    def test_individual_trials_change_one_factor(self):
        c = configs()
        for name, cfg in c.items():
            if name != "control":
                self.assertEqual(sum(cfg[k] != c["control"][k] for k in cfg), 1, name)


if __name__ == "__main__":
    unittest.main()
