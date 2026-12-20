"""Build a reproducible, similarity-grouped manifest without changing images."""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

CLASSES = ["0Immature", "1PartiallyRipe", "2FullyRipe", "3OverRipe", "4Decayed"]
SPLITS = ["train", "validation", "test"]
TARGET = np.array([0.70, 0.15, 0.15])


class UnionFind:
    def __init__(self, paths):
        self.parent = {p: p for p in paths}

    def find(self, p):
        while self.parent[p] != p:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        return p

    def union(self, a, b):
        a, b = sorted((self.find(a), self.find(b)))
        self.parent[b] = a


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(args.seed)
    image_root = args.dataset / "Images"
    paths = sorted(p.relative_to(image_root).as_posix()
                   for c in CLASSES for p in (image_root / c).iterdir() if p.is_file())
    if not paths:
        raise ValueError("No images found")
    original = {}
    for filename, split in zip(["Training", "Validation", "Testing"], SPLITS):
        for name in (args.dataset / "Train_val_test_split" / (filename + ".txt")).read_text(encoding="utf-8-sig").splitlines():
            name = name.strip()
            if name:
                if name in original:
                    raise ValueError(f"Repeated split entry: {name}")
                original[name] = split
    if len({Path(p).name for p in paths}) != len(paths) or set(original) != {Path(p).name for p in paths}:
        raise ValueError("Split entries must uniquely match all image filenames")
    uf = UnionFind(paths)
    edges = []
    def link(a, b, reason, score):
        uf.union(a, b)
        edges.append(dict(image_a=a, image_b=b, reason=reason, score=score))

    hashes, dhashes, sha_seen = {}, [], {}
    for p in paths:
        raw = (image_root / p).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        hashes[p] = sha
        if sha in sha_seen:
            link(sha_seen[sha], p, "sha256", 0)
        else:
            sha_seen[sha] = p
        with Image.open(image_root / p) as im:
            im.load()
            g = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            dhashes.append(int.from_bytes(np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big"))
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    hashes64 = np.array(dhashes, dtype=np.uint64)
    for i, a in enumerate(paths):
        xor = np.bitwise_xor(hashes64[i+1:], hashes64[i])
        distances = lut[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        for offset in np.flatnonzero(distances <= 5):
            j = i + 1 + int(offset)
            link(a, paths[j], "dhash", int(distances[offset]))

    # Adjacent numbers are a search heuristic, not a known fruit ID.
    sift = cv2.SIFT_create(nfeatures=500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    adjacent_count = 0
    for cls in CLASSES:
        items = []
        for p in paths:
            if p.split("/")[0] == cls:
                match = re.search(r"(\d+)\.[^.]+$", p)
                if match:
                    items.append((int(match.group(1)), p))
        items.sort()
        previous = None
        for number, p in items:
            with Image.open(image_root / p) as im:
                gray = np.asarray(ImageOps.exif_transpose(im).convert("L"))
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            if previous is not None:
                prev_number, a, ka, da = previous
                if number == prev_number + 1:
                    adjacent_count += 1
                    good = []
                    if da is not None and descriptors is not None and len(descriptors) >= 2:
                        good = [m for pair in matcher.knnMatch(da, descriptors, k=2)
                                if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
                    if len(good) >= 4:
                        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                        dst = np.float32([keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                        inliers = int(mask.sum()) if mask is not None else 0
                        if inliers >= 15:
                            link(a, p, "adjacent_sift_inliers", inliers)
            previous = number, p, keypoints, descriptors

    groups = defaultdict(list)
    for p in paths:
        groups[uf.find(p)].append(p)
    group_paths = sorted(groups.values(), key=lambda g: g[0])
    totals = np.array([sum(p.startswith(c + "/") for p in paths) for c in CLASSES])
    vectors = [np.array([sum(p.startswith(c + "/") for p in group) for c in CLASSES])
               for group in group_paths]
    # Try several deterministic greedy orders and retain the closest class proportions.
    best = None
    for trial in range(40):
        rng = random.Random(args.seed + trial)
        order = list(range(len(group_paths)))
        rng.shuffle(order)
        order.sort(key=lambda i: -len(group_paths[i]))
        counts = np.zeros((3, len(CLASSES)), dtype=float)
        assigned = {}
        for i in order:
            v = vectors[i]
            scores = []
            for s in range(3):
                candidate = counts.copy()
                candidate[s] += v
                scores.append(float(np.sum(((candidate - TARGET[:, None] * totals) / np.maximum(totals, 1)) ** 2)))
            chosen = min(range(3), key=lambda s: (scores[s], s))
            counts[chosen] += v
            assigned[i] = chosen
        score = float(np.sum(((counts - TARGET[:, None] * totals) / np.maximum(totals, 1)) ** 2))
        if best is None or score < best[0]:
            best = score, assigned, counts
    _, assigned, counts = best
    rows = []
    for i, group in enumerate(group_paths):
        gid = hashlib.sha256("\n".join(group).encode()).hexdigest()[:16]
        for p in group:
            cls = p.split("/")[0]
            rows.append(dict(path=p, label=CLASSES.index(cls), class_name=cls, group_id=gid,
                             split=SPLITS[assigned[i]], original_split=original[Path(p).name], sha256=hashes[p]))
    rows.sort(key=lambda r: r["path"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "split_v1.csv", list(rows[0]), rows)
    write_csv(args.out / "group_edges_v1.csv", ["image_a", "image_b", "reason", "score"], edges)
    summary = dict(seed=args.seed, image_count=len(paths), group_count=len(group_paths),
                   largest_group=max(map(len, group_paths)), group_size_histogram=dict(Counter(map(len, group_paths))),
                   edge_counts=dict(Counter(e["reason"] for e in edges)), adjacent_pairs_screened=adjacent_count,
                   split_counts={s: {c: int(counts[i,j]) for j,c in enumerate(CLASSES)} for i,s in enumerate(SPLITS)},
                   mixed_class_groups=sum(len({p.split("/")[0] for p in g}) > 1 for g in group_paths),
                   method="Exact SHA256, dHash <= 5, adjacent SIFT homography >= 15 inliers; connected components; greedy class stratification.")
    (args.out / "split_summary_v1.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
