"""Ham HF veri kümesinden örnek görüntüleri etiket kutularıyla çizer.

Örnek:
  python scripts/show_samples.py --n 9 --out results/figures/hf_ornekler.png
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "microplastic", 1: "fiber", 2: "film", 3: "fragment", 4: "pallet", 5: "foam"}
COLORS = {0: "#9e9e9e", 1: "#e53935", 2: "#1e88e5", 3: "#43a047", 4: "#fb8c00", 5: "#8e24aa"}


def boxes(label: Path):
    for line in label.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        c, v = int(t[0]), [float(x) for x in t[1:]]
        if len(v) == 4:
            x, y, w, h = v
            yield c, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        else:  # poligon -> kapsayıcı kutu
            xs, ys = v[0::2], v[1::2]
            yield c, (min(xs), min(ys), max(xs), max(ys))


def draw(img_path: Path, label: Path, size: int) -> Image.Image:
    im = Image.open(img_path).convert("RGB").resize((size, size))
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    for c, (x1, y1, x2, y2) in boxes(label):
        xy = [x1 * size, y1 * size, x2 * size, y2 * size]
        d.rectangle(xy, outline=COLORS[c], width=3)
        d.text((xy[0] + 3, max(0, xy[1] - 12)), NAMES[c], fill=COLORS[c], font=font)
    return im


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(ROOT / "data/raw/hf_amateurmind/extracted/train"))
    p.add_argument("--prefix", default="kueranan_", help="morfoloji etiketli görüntüler")
    p.add_argument("--n", type=int, default=9)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--size", type=int, default=400)
    p.add_argument("--out", default=str(ROOT / "results/figures/hf_ornekler.png"))
    a = p.parse_args()

    imgs = sorted(Path(a.raw, "images").glob(f"{a.prefix}*"))
    pick = random.Random(a.seed).sample(imgs, min(a.n, len(imgs)))
    cols = 3
    rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * a.size, rows * a.size + 30), "white")
    for i, ip in enumerate(pick):
        tile = draw(ip, Path(a.raw, "labels", ip.stem + ".txt"), a.size)
        sheet.paste(tile, ((i % cols) * a.size, (i // cols) * a.size + 30))
    d = ImageDraw.Draw(sheet)
    x = 8
    for c in (1, 2, 3, 4):
        d.rectangle([x, 8, x + 14, 22], fill=COLORS[c])
        d.text((x + 20, 9), NAMES[c], fill="black")
        x += 120
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print("kaydedildi:", a.out)


if __name__ == "__main__":
    main()
