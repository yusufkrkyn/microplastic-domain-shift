"""Dış/iç test hata analizi: karışıklık tablosu ve örnek görseller.

  python scripts/error_analysis.py --run jh_aug_s0
Çıktı: results/errors/<run>.json, results/figures/hata_<run>_<test>.png
Güven >= 0,25 ve IoU >= 0,5 ile eşleştirilir (tahminler güven sırasına göre, sınıftan bağımsız).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = ["fiber", "film", "fragment", "other"]
COLORS = ["#e53935", "#1e88e5", "#2e9e44", "#8a8f98"]


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def match(gt, pred, thr=0.5):
    """[(gerçek sınıf | None, tahmin sınıfı | None)]; None = kaçırılan / hayalî."""
    free, pairs = list(range(len(gt))), []
    for c, _, box in sorted(pred, key=lambda p: -p[1]):
        best = max(free, key=lambda i: iou(gt[i][1], box), default=None)
        if best is not None and iou(gt[best][1], box) >= thr:
            free.remove(best)
            pairs.append((gt[best][0], c))
        else:
            pairs.append((None, c))
    return pairs + [(gt[i][0], None) for i in free]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--figures", choices=["hf", "jh", "both", "none"], default="hf",
                    help="jh görüntülerinin kökeni belirsiz; depoya koymamak için varsayılan hf")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "runs/train" / a.run / "weights/best.pt"))
    report = {}
    for src in ("hf", "jh"):
        base = ROOT / "data/processed" / src / "test"
        table = {r: {c: 0 for c in NAMES + ["kacirildi"]} for r in NAMES + ["hayali"]}
        samples = []
        for im in sorted((base / "images").glob("*.*")):
            W, H = Image.open(im).size
            gt = []
            for line in (base / "labels" / f"{im.stem}.txt").read_text().splitlines():
                c, x, y, w, h = map(float, line.split())
                gt.append((int(c), ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)))
            r = model.predict(str(im), conf=0.25, imgsz=640, device=a.device, verbose=False)[0]
            pred = [(int(b.cls), float(b.conf), b.xyxy[0].tolist()) for b in r.boxes]
            pairs = match(gt, pred)
            for g, p in pairs:
                table["hayali" if g is None else NAMES[g]]["kacirildi" if p is None else NAMES[p]] += 1
            samples.append((sum(g != p for g, p in pairs), im, gt, pred))
        report[src] = table
        if a.figures not in (src, "both"):
            continue
        pick = sorted(samples, key=lambda s: -s[0])[:3]
        S = 420
        sheet = Image.new("RGB", (S * 2, (S + 4) * len(pick) + 24), "white")
        d0 = ImageDraw.Draw(sheet)
        d0.text((6, 6), "Dogru cevap (insan)", fill="black")
        d0.text((S + 6, 6), f"Model: {a.run}", fill="black")
        for k, (_, im, gt, pred) in enumerate(pick):
            img = Image.open(im).convert("RGB")
            sx, sy = S / img.width, S / img.height
            for col, boxes in enumerate(([(c, "", b) for c, b in gt], [(c, f" {q:.2f}", b) for c, q, b in pred])):
                t = img.resize((S, S))
                d = ImageDraw.Draw(t)
                for c, txt, b in boxes:
                    q = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                    d.rectangle(q, outline=COLORS[c], width=3)
                    d.text((q[0] + 2, max(0, q[1] - 12)), NAMES[c] + txt, fill=COLORS[c])
                sheet.paste(t, (col * S, 24 + k * (S + 4)))
        out = ROOT / "results/figures" / f"hata_{a.run}_{src}.png"
        sheet.save(out)
    dst = ROOT / "results/errors"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{a.run}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for src, t in report.items():
        print(f"\n{a.run} -> {src} test (satir: gercek, sutun: tahmin)")
        print(f"{'':10}" + "".join(f"{c:>11}" for c in NAMES + ["kacirildi"]))
        for r, row in t.items():
            print(f"{r:10}" + "".join(f"{v:>11}" for v in row.values()))


if __name__ == "__main__":
    main()
