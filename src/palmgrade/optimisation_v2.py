"""Shared, deterministic utilities for the isolated v2 study. No test images are opened here."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("PALMGRADE_OPT_V2_RESULTS", ROOT / "results" / "optimisation_v2"))
MANIFEST = ROOT / "manifests" / "split_v1.csv"
DATA = ROOT / "Dataset" / "Images"
MODELS = ("resnet50", "mobilenetv2", "efficientnetb0")
LABELS = ("Immature", "Partially Ripe", "Fully Ripe", "Overripe", "Decayed")
SEED = 2026


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rows():
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        result = list(csv.DictReader(f))
    for row in result:
        row["label"] = int(row["label"])
    return result


def partition():
    """Split existing validation groups into selection, calibration and audit roles."""
    val = [r for r in rows() if r["split"] == "validation"]
    y = np.array([int(r["label"]) for r in val])
    groups = np.array([r["group_id"] for r in val])
    roles = {}
    for role, (_, ids) in zip(("select", "calibrate", "audit"),
                              StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(val, y, groups)):
        roles[role] = [val[i] for i in ids]
        if set(y[ids]) != set(range(5)):
            raise ValueError("A validation role is missing a class")
    assert len(set(r["group_id"] for a in roles.values() for r in a)) == len(set(groups))
    for a, b in (("select", "calibrate"), ("select", "audit"), ("calibrate", "audit")):
        assert not ({r["group_id"] for r in roles[a]} & {r["group_id"] for r in roles[b]})
    return roles


def train_rows():
    return [r for r in rows() if r["split"] == "train"]


def probabilities(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 5 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid probability array")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Probabilities do not sum to one")
    return p / p.sum(axis=1, keepdims=True)


def temperature(p, t):
    return softmax(np.log(np.clip(probabilities(p), 1e-12, 1)) / t, axis=1)


def metrics(y, p, accept=None):
    y = np.asarray(y, dtype=int)
    p = probabilities(p)
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    if len(y) != len(p) or not len(y):
        raise ValueError("Invalid labels")
    mask = np.ones(len(y), dtype=bool) if accept is None else np.asarray(accept, dtype=bool)
    prec, rec, f1, support = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    bins = []
    ece = 0.
    for i in range(10):
        m = (conf >= i / 10) & ((conf < (i + 1) / 10) if i < 9 else (conf <= 1))
        if m.any():
            accuracy, confidence = float((pred[m] == y[m]).mean()), float(conf[m].mean())
            ece += m.mean() * abs(accuracy - confidence)
            bins.append({"bin": i, "n": int(m.sum()), "accuracy": accuracy, "confidence": confidence})
    return {
        "n": len(y), "accuracy": float((pred == y).mean()),
        "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
        "macro_f1": float(f1.mean()), "ordinal_mae": float(np.abs(pred-y).mean()),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
        "brier": float(((p - np.eye(5)[y])**2).sum(axis=1).mean()),
        "ece_10": float(ece), "reliability_bins": bins,
        "confusion_matrix": confusion_matrix(y, pred, labels=range(5)).tolist(),
        "per_class": {name: {"precision": float(prec[i]), "recall": float(rec[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(LABELS)},
        "coverage": float(mask.mean()), "rejection_rate": float(1-mask.mean()),
        "selective_accuracy": float((pred[mask] == y[mask]).mean()) if mask.any() else None,
    }


def configs():
    base = dict(model="resnet50", size=224, batch=8, epochs=4, patience=2,
                lr=1e-5, schedule="constant", dropout=0.3, depth=0.3,
                brightness=0., contrast=0., blur=0., geometry=False,
                class_weight=False, seed=SEED)
    changes = {
        "control": {}, "brightness": {"brightness": .08}, "contrast": {"contrast": .12},
        "blur": {"blur": .35}, "geometry": {"geometry": True},
        "class_weight": {"class_weight": True}, "schedule": {"schedule": "cosine"},
        "lr_low": {"lr": 3e-6}, "lr_high": {"lr": 3e-5},
        "dropout_01": {"dropout": .1}, "dropout_05": {"dropout": .5},
        "depth_01": {"depth": .1}, "depth_05": {"depth": .5}, "size_256": {"size": 256},
    }
    return {k: {**base, **v} for k, v in changes.items()}
