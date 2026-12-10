"""Bir kaynağın doğrulama/test kutuları eğitimdekilerle aynı yerde mi? (ezber riski)

Her val/test kutusu için, eğitimde aynı sınıftan ve aynı konumda (IoU > 0,8) kutu var mı bakar.
  python scripts/check_scene.py   ->  results/data/ezber_riski.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["fiber", "film", "fragment"]


def iou(a, b):
    ax, ay, bx, by = a[0] - a[2] / 2, a[1] - a[3] / 2, b[0] - b[2] / 2, b[1] - b[3] / 2
    w = min(ax + a[2], bx + b[2]) - max(ax, bx)
    h = min(ay + a[3], by + b[3]) - max(ay, by)
    i = max(0, w) * max(0, h)
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def load(d: Path):
    out = {0: [], 1: [], 2: []}
    for f in d.glob("*.txt"):
        for line in f.read_text().splitlines():
            c, *v = line.split()
            if int(c) in out:
                out[int(c)].append([float(x) for x in v])
    return out


res = {}
for src in ("hf", "jh"):
    base = ROOT / "data/processed" / src
    tr = load(base / "train/labels")
    for split in ("val", "test"):
        te = load(base / split / "labels")
        for c, n in enumerate(NAMES):
            hit = sum(any(iou(b, t) > 0.8 for t in tr[c]) for b in te[c])
            res.setdefault(src, {}).setdefault(split, {})[n] = {
                "kutu": len(te[c]), "ayni_konum_orani": round(hit / max(1, len(te[c])), 3)}
p = ROOT / "results/data/ezber_riski.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=1))
