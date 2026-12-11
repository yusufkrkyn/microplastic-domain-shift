"""results/eval/*.json dosyalarından sonuç tablosu üretir (tekrarların ortalaması ± std).

ΔmAP@0.5 = iç test − dış test; önce her tekrar (seed) için ayrı hesaplanır.
  python scripts/summarize.py   ->  results/summary.md, summary.csv, delta_map50.csv
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
METRICS = ("precision", "recall", "f1", "map50", "map50_95")
CLASSES = ("ALL", "fiber", "film", "fragment")


def load(folder: Path) -> dict:
    """{(kaynak, koşul, test, sınıf): {seed: metrikler}}"""
    data = defaultdict(dict)
    for f in sorted(folder.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        m = re.fullmatch(r"(hf|jh)_(aug|noaug)_s(\d+)", d["run"])
        if not m:
            continue
        for c, v in {"ALL": d["overall"], **d["per_class"]}.items():
            if c in CLASSES and v:
                data[m[1], m[2], d["tag"], c][int(m[3])] = v
    return data


def deltas(data: dict) -> dict:
    """{(kaynak, koşul, sınıf): [iç − dış mAP@0.5, ...]} aynı seed eşleştirilerek."""
    out = {}
    for src, other in (("hf", "jh"), ("jh", "hf")):
        for aug in ("aug", "noaug"):
            for c in CLASSES:
                ic, dis = data.get((src, aug, f"{src}-test", c), {}), data.get((src, aug, f"{other}-test", c), {})
                v = [ic[s]["map50"] - dis[s]["map50"] for s in sorted(ic.keys() & dis.keys())]
                if v:
                    out[src, aug, c] = v
    return out


def fmt(v: list[float]) -> str:
    return f"{mean(v):.3f}" + (f" ± {stdev(v):.3f}" if len(v) > 1 else "")


def main() -> None:
    data = load(OUT / "eval")
    if not data:
        raise SystemExit("results/eval içinde sonuç yok")
    md = ["# Sonuçlar (ön deney)", "",
          "ALL = 3 ortak sınıfın ortalaması. n = tekrar sayısı. aug/noaug = veri artırmalı/artırmasız.",
          "Dikkat: model bir sınıfı hiç doğru bulamazsa (R = 0) P değeri anlamsızdır; F1 ve mAP esas alınmalı.", "",
          "| Eğitim | Koşul | Test | Sınıf | n | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|---|---|---|---|---|---|"]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train", "aug", "test", "class", "n"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")])
        for key in sorted(data, key=lambda k: (k[0], k[1], k[2], CLASSES.index(k[3]))):
            runs = list(data[key].values())
            cols = [[r[m] for r in runs] for m in METRICS]
            md.append("| " + " | ".join([*key, str(len(runs)), *map(fmt, cols)]) + " |")
            w.writerow([*key, len(runs)] + [round(x, 4) for c in cols for x in (mean(c), stdev(c) if len(c) > 1 else 0)])
    md += ["", "## ΔmAP@0.5 (iç test − dış test)", "", "| Eğitim | Koşul | Sınıf | n | ΔmAP@0.5 |", "|---|---|---|---|---|"]
    with (OUT / "delta_map50.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["train", "aug", "class", "n", "mean", "std"])
        for (src, aug, c), v in deltas(data).items():
            md.append(f"| {src} | {aug} | {c} | {len(v)} | {fmt(v)} |")
            w.writerow([src, aug, c, len(v), round(mean(v), 4), round(stdev(v), 4) if len(v) > 1 else 0])
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
