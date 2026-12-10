"""İki kaynağı ortak YOLO şemasına çevirir (İP1).

Sınıflar: 0 fiber, 1 film, 2 fragment, 3 other.
"other" = pellet/sphere/foam. Model bunları arka plan diye öğrenmesin diye eğitimde
tutulur, ama sonuç metriklerine katılmaz (ortak 3 sınıf raporlanır).

  python scripts/prepare_data.py            # ikisi birden
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.common import base_name, parse_line, poly_to_bbox, split_bases  # noqa: E402

CLASSES = ["fiber", "film", "fragment", "other"]
HF_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3}       # 0 = genel microplastic -> görüntü dışlanır
JH_MAP = {1: 0, 2: 1, 4: 2, 0: 3, 3: 3}       # foam, fiber, film, sphere, fragment
EXT = {".png", ".jpg", ".jpeg"}


def read_boxes(label: Path, mapping: dict[int, int]):
    """(sınıf, kutu) listesi; eşlenmeyen sınıf varsa None (görüntü kullanılmaz)."""
    out = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c, kind, v = parse_line(line)
        if c not in mapping:
            return None
        x, y, w, h = poly_to_bbox(v) if kind == "polygon" else v
        x1, x2 = max(0.0, x - w / 2), min(1.0, x + w / 2)
        y1, y2 = max(0.0, y - h / 2), min(1.0, y + h / 2)
        if x2 > x1 and y2 > y1:
            out.append((mapping[c], ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)))
    return out


def collect(img_dir: Path, lab_dir: Path, mapping, need_target: bool):
    items, dropped = [], 0
    for im in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in EXT):
        lab = lab_dir / f"{im.stem}.txt"
        b = read_boxes(lab, mapping) if lab.exists() else None
        if not b or (need_target and not any(c < 3 for c, _ in b)):
            dropped += 1
            continue
        items.append((im, b))
    return items, dropped


def similarity_groups(paths: list[Path], thr: float = 0.90) -> list[int]:
    """Çok benzer görüntüleri (döndürme, aynalama, gri ton/renk değişimi dahil) aynı gruba koyar."""
    n = 24
    X = np.stack([np.asarray(Image.open(p).convert("L").resize((n, n)), np.float32).ravel() for p in paths])
    X -= X.mean(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    S = X @ X.T
    cube = X.reshape(-1, n, n)
    for k in range(1, 8):
        Y = np.rot90(cube, k % 4, (1, 2))
        Y = Y[:, :, ::-1] if k > 3 else Y
        S = np.maximum(S, X @ Y.reshape(len(X), -1).T)
    parent = list(range(len(paths)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in np.argwhere(np.triu(np.maximum(S, S.T), 1) > thr):
        parent[find(int(a))] = find(int(b))
    return [find(i) for i in range(len(paths))]


def group_split(items, groups, seed=42, tries=300):
    """Grupları bölmeden 70/15/15; sınıf oranları en dengeli olan deneme seçilir."""
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    target = {"train": .70, "val": .15, "test": .15}
    vec = {g: np.array([len(ix)] + [sum(c == k for i in ix for c, _ in items[i][1]) for k in range(4)], float)
           for g, ix in by.items()}
    total = sum(vec.values())
    best, best_cost = None, 1e9
    for t in range(tries):
        keys = sorted(by)
        random.Random(seed + t).shuffle(keys)
        acc, assign = {s: np.zeros(5) for s in target}, {}
        for g in sorted(keys, key=lambda k: -len(by[k])):
            s = max(target, key=lambda s: (target[s] - acc[s][0] / total[0]) / target[s])
            assign[g] = s
            acc[s] += vec[g]
        cost = sum(((acc[s] / total - target[s]) ** 2).sum() for s in target)
        if cost < best_cost:
            best, best_cost = assign, cost
    return [best[g] for g in groups]


def write(out: Path, items, splits, info):
    if out.exists():
        for f in out.rglob("*"):  # klasörler kalır: OneDrive klasör silmeyi kilitleyebiliyor
            if f.is_file():
                f.unlink()
    stats = {s: {"images": 0, **{c: 0 for c in CLASSES}} for s in ("train", "val", "test")}
    for (im, boxes), s in zip(items, splits):
        for d in ("images", "labels"):
            (out / s / d).mkdir(parents=True, exist_ok=True)
        shutil.copy2(im, out / s / "images" / im.name)
        (out / s / "labels" / f"{im.stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in boxes), encoding="utf-8")
        stats[s]["images"] += 1
        for c, n in Counter(c for c, _ in boxes).items():
            stats[s][CLASSES[c]] += n
    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
         "names": dict(enumerate(CLASSES))}, sort_keys=False), encoding="utf-8")
    stats.update(info)
    dst = ROOT / "results" / "data"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{out.name}_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(out.name, json.dumps(stats, indent=1))


def prepare_hf(raw: Path, out: Path):
    tr, d1 = collect(raw / "train/images", raw / "train/labels", HF_MAP, True)
    va, d2 = collect(raw / "valid/images", raw / "valid/labels", HF_MAP, True)
    by_base = split_bases((base_name(i.name) for i, _ in tr), 0.15, 42)
    splits = [by_base[base_name(i.name)] for i, _ in tr] + ["val"] * len(va)
    write(out, tr + va, splits, {"dropped_images": d1 + d2})


def prepare_jh(raw: Path, out: Path):
    items, d = collect(raw / "images", raw / "labels", JH_MAP, False)
    groups = similarity_groups([i for i, _ in items])
    write(out, items, group_split(items, groups), {"dropped_images": d, "similarity_groups": len(set(groups))})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--which", choices=["hf", "jh", "both"], default="both")
    a = p.parse_args()
    if a.which in ("hf", "both"):
        prepare_hf(ROOT / "data/raw/hf_amateurmind/extracted", ROOT / "data/processed/hf")
    if a.which in ("jh", "both"):
        prepare_jh(ROOT / "data/raw/jhwang", ROOT / "data/processed/jh")


if __name__ == "__main__":
    main()
