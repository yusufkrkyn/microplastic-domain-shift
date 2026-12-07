"""results/eval/*.json dosyalarını birleştirip tablo üretir (ortalama ± std, 3 tekrar).

ΔmAP@0.5 = iç test mAP@0.5 − dış test mAP@0.5 (her koşul için, aynı modeller üzerinde).

Örnek:
  python scripts/summarize.py --internal hf3-test --external ext-test
Çıktı: results/summary.csv, results/summary_per_class.csv, results/summary.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "results" / "eval").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        m = re.match(r"(?P<src>.+)_(?P<aug>aug|noaug)_s(?P<seed>\d+)$", d["run"])
        if not m:
            continue
        base = {"source": m["src"], "aug": m["aug"], "seed": int(m["seed"]), "tag": d["tag"]}
        rows.append({**base, "class": "ALL", **d["overall"]})
        for c, v in d["per_class"].items():
            if v:
                rows.append({**base, "class": c, **v})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--internal", required=True)
    p.add_argument("--external", required=True)
    a = p.parse_args()
    df = load()
    if df.empty:
        raise SystemExit("results/eval içinde sonuç yok")
    metrics = ["precision", "recall", "f1", "map50", "map50_95"]
    g = df.groupby(["source", "aug", "tag", "class"])[metrics].agg(["mean", "std"]).round(3)
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    g = g.reset_index()
    out = ROOT / "results"
    g[g["class"] == "ALL"].to_csv(out / "summary.csv", index=False)
    g.to_csv(out / "summary_per_class.csv", index=False)

    # ΔmAP@0.5 seed bazında eşleştirilerek
    piv = df[df["tag"].isin([a.internal, a.external])].pivot_table(
        index=["source", "aug", "seed", "class"], columns="tag", values="map50").dropna()
    piv["delta_map50"] = piv[a.internal] - piv[a.external]
    delta = piv.groupby(["source", "aug", "class"])["delta_map50"].agg(["mean", "std"]).round(3).reset_index()
    delta.to_csv(out / "delta_map50.csv", index=False)

    def fmt(r, m):
        s = r[f"{m}_std"]
        return f"{r[f'{m}_mean']:.3f} ± {0 if pd.isna(s) else s:.3f}"

    lines = ["| Kaynak | Koşul | Değerlendirme | Sınıf | P | R | F1 | mAP@0.5 | mAP@0.5:0.95 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r['source']} | {r['aug']} | {r['tag']} | {r['class']} | "
                     + " | ".join(fmt(r, m) for m in metrics) + " |")
    lines += ["", "**ΔmAP@0.5 (iç − dış)**", "", "| Kaynak | Koşul | Sınıf | ortalama | std |", "|---|---|---|---|---|"]
    for _, r in delta.iterrows():
        lines.append(f"| {r['source']} | {r['aug']} | {r['class']} | {r['mean']:.3f} | {0 if pd.isna(r['std']) else r['std']:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
