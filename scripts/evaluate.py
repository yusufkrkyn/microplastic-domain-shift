"""Eğitilmiş bir modeli bir veri kümesinin belirli bölümünde değerlendirir (İP2 iç test, İP3 dış test).

Model yeniden eğitilmez; yalnızca çıkarım + metrik hesaplanır.
Çıktı: results/eval/<run>__<tag>.json (sınıf bazında P, R, F1, mAP@0.5, mAP@0.5:0.95,
ayrıca çıkarım süresi). Karmaşıklık matrisi ve PR eğrileri runs/eval/ altına çizilir.

Örnek:
  python scripts/evaluate.py --weights runs/train/hf_aug_s0/weights/best.pt \
      --data data/processed/hf/data.yaml --split test --tag hf-test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("fiber", "film", "fragment")


def f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def evaluate(weights: str, data: str, split: str, tag: str, imgsz: int = 640, batch: int = 8,
             conf: float = 0.001, iou: float = 0.6, device: str = "0") -> dict:
    from ultralytics import YOLO

    w = Path(weights).resolve()
    run = w.parent.parent.name
    model = YOLO(str(w))
    m = model.val(data=str(Path(data).resolve()), split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou,
                  device=device, project=str(ROOT / "runs" / "eval"), name=f"{run}__{tag}", exist_ok=True,
                  plots=True, verbose=False)
    names = m.names
    box = m.box
    per_class = {}
    for i, c in enumerate(box.ap_class_index):
        c = int(c)
        p, r = float(box.p[i]), float(box.r[i])
        per_class[names[c]] = {
            "precision": p, "recall": r, "f1": f1(p, r),
            "map50": float(box.ap50[i]), "map50_95": float(box.ap[i]),
        }
    # Ultralytics yalnızca etiketi olan sınıfları listeler; eksik sınıfları açıkça belirt.
    for c, n in names.items():
        per_class.setdefault(n, None)
    # Genel değer: yalnızca ortak 3 sınıfın ortalaması ("other" metriklere katılmaz).
    target = [per_class[n] for n in TARGETS if per_class.get(n)]
    overall = {k: sum(v[k] for v in target) / len(target)
               for k in ("precision", "recall", "f1", "map50", "map50_95")}
    out = {
        "run": run, "weights": str(w.relative_to(ROOT)) if w.is_relative_to(ROOT) else str(w),
        "data": data, "split": split, "tag": tag,
        "overall": overall,  # macro, 3 ortak sınıf
        "per_class": per_class,
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "settings": {"imgsz": imgsz, "conf": conf, "iou": iou},
    }
    dst = ROOT / "results" / "eval"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{run}__{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="+", required=True, help="bir veya daha fazla best.pt")
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--tag", required=True, help="ör. hf-val, hf-test, ext-test")
    p.add_argument("--device", default="0")
    a = p.parse_args()
    for w in a.weights:
        o = evaluate(w, a.data, a.split, a.tag, device=a.device)
        ov = o["overall"]
        print(f"{o['run']:<22} {a.tag:<10} P={ov['precision']:.3f} R={ov['recall']:.3f} "
              f"F1={ov['f1']:.3f} mAP50={ov['map50']:.3f} mAP50-95={ov['map50_95']:.3f}")


if __name__ == "__main__":
    main()
