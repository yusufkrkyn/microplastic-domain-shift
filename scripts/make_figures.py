"""Rapor ve sunum grafiklerini üretir (results/figures/*.png).

  python scripts/make_figures.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.summarize import load  # noqa: E402

FIG = ROOT / "results/figures"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#191919", "#666666"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": INK, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "ytick.left": False})


def pair_bars(ax, groups, a, b, la, lb):
    """Yan yana iki seri; noktalar tek tek tekrarlar, çubuk ortalama."""
    for off, vals, col, lab in ((-.19, a, BLUE, la), (.19, b, ORANGE, lb)):
        for i, v in enumerate(vals):
            ax.bar(i + off, st.mean(v), .35, color=col, label=lab if i == 0 else None, zorder=2)
            ax.scatter([i + off + d for d in (-.07, 0, .07)][:len(v)], v, s=16, color="white", edgecolor=INK,
                       linewidth=.8, zorder=3)
            ax.text(i + off, max(v) + .03, f"{st.mean(v):.2f}".replace(".", ","), ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0,25", "0,50", "0,75", "1"])
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    ax.tick_params(length=0)


def confusion():
    """Hata tabloları: ilk tekrar, artırmalı; her hücre gerçek parçacık sayısı, renk satır yüzdesi."""
    E = {s: json.loads((ROOT / f"results/errors/{s}_aug_s0.json").read_text()) for s in ("hf", "jh")}
    rows, cols = ["fiber", "film", "fragment"], ["fiber", "film", "fragment", "other", "kacirildi"]
    n = {"hf": "HF", "jh": "jhwang"}
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.8))
    for ax, (m, t) in zip(axes.flat, (("hf", "hf"), ("hf", "jh"), ("jh", "jh"), ("jh", "hf"))):
        v = [[E[m][t][r][c] for c in cols] for r in rows]
        pct = [[x / sum(r) for x in r] for r in v]
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(3):
            for j in range(5):
                ax.text(j, i, v[i][j], ha="center", va="center", color="white" if pct[i][j] > .55 else INK)
        ax.set_xticks(range(5), ["Fiber", "Film", "Fragment", "Diğer", "Kaçırıldı"], fontsize=8.5)
        ax.set_yticks(range(3), ["Fiber", "Film", "Fragment"], fontsize=8.5)
        ax.tick_params(length=0)
        ax.set_title(f"{n[m]} modeli → {n[t]} testi ({'iç' if m == t else 'dış'})", fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0, -.2, f"Olmayan parçacık (hayalî tespit): {sum(E[m][t]['hayali'].values()):,}".replace(",", "."),
                transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    fig.suptitle("Gerçek sınıf (satır) ve modelin cevabı (sütun)", x=.02, ha="left", fontweight="bold")
    fig.text(.02, .01, "Ön deney: ilk tekrar, artırmalı, güven ≥ 0,25. Renk: satırdaki pay.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .03, 1, 1))
    fig.savefig(FIG / "karisiklik.png", dpi=180)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    D = load(ROOT / "results/eval")

    def m(src, aug, test, c):
        return [r["map50"] for _, r in sorted(D[src, aug, f"{test}-test", c].items())]

    other = {"hf": "jh", "jh": "hf"}
    conds = [("hf", "aug"), ("hf", "noaug"), ("jh", "aug"), ("jh", "noaug")]
    names = {"hf": "HF", "jh": "jhwang"}
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    pair_bars(ax, [f"{names[s]} ile eğitim\nartırma {'var' if g == 'aug' else 'yok'}" for s, g in conds],
              [m(s, g, s, "ALL") for s, g in conds], [m(s, g, other[s], "ALL") for s, g in conds],
              "İç test (kendi kaynağı)", "Dış test (diğer kaynak)")
    ax.set_title("İç ve dış test başarısı (mAP@0.5)", pad=34)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-.01, 1.0), ncols=2)
    fig.text(.02, .015, "Çubuk: 3 tekrarın ortalaması, nokta: tek tekrar. Ön deney. HF iç testi büyük ölçüde ezber ölçer.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(FIG / "ic_dis_map50.png", dpi=180)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True)
    cls = ["fiber", "film", "fragment"]
    for ax, s in zip(axes, ("hf", "jh")):
        pair_bars(ax, ["Fiber", "Film", "Fragment"], [m(s, "aug", s, c) for c in cls],
                  [m(s, "aug", other[s], c) for c in cls], "İç test", "Dış test")
        ax.set_title(f"{names[s]} ile eğitim", fontsize=11)
    fig.suptitle("Sınıflara göre mAP@0.5 (veri artırmalı)", x=.02, ha="left", fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=2, loc="upper right")
    fig.text(.02, .015, "3 tekrarın ortalaması. Ön deney. jhwang iç testinde yalnız 22 film kutusu var.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .05, 1, .97))
    fig.savefig(FIG / "sinif_map50.png", dpi=180)

    # Veri kümesi karşılaştırması
    S = {s: json.loads((ROOT / f"results/data/{s}_stats.json").read_text()) for s in ("hf", "jh")}
    sizes = {s: {i: [] for i in range(3)} for s in S}
    for s in S:
        for f in (ROOT / "data/processed" / s).glob("*/labels/*.txt"):
            for line in f.read_text().splitlines():
                c, _, _, w, h = map(float, line.split())
                if c < 3:
                    sizes[s][int(c)].append(100 * w * h)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.9))
    for k, (s, col) in enumerate((("hf", BLUE), ("jh", ORANGE))):
        off = (-.19, .19)[k]
        n = [sum(S[s][sp][c] for sp in ("train", "val", "test")) for c in cls]
        med = [st.median(sizes[s][i]) for i in range(3)]
        for ax, v, f in ((a1, n, "{:,.0f}"), (a2, med, "{:.1f}")):
            ax.bar([i + off for i in range(3)], v, .35, color=col, label=names[s])
            for i, x in enumerate(v):
                t = f.format(x).translate(str.maketrans(",.", ".,"))
                ax.annotate(t, (i + off, x), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for ax, t in ((a1, "Etiketli parçacık sayısı"), (a2, "Ortanca parçacık alanı\n(fotoğrafın yüzdesi)")):
        ax.set_xticks(range(3), ["Fiber", "Film", "Fragment"])
        ax.set_title(t, fontsize=11)
        ax.set_yticks([])
        ax.tick_params(length=0)
    fig.legend(*a1.get_legend_handles_labels(), frameon=False, ncols=2, loc="lower center")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(FIG / "veri_karsilastirma.png", dpi=180)
    confusion()
    print({s: {cls[i]: round(st.median(v), 2) for i, v in sizes[s].items()} for s in sizes})


if __name__ == "__main__":
    main()
