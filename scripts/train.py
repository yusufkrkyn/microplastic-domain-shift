"""Sabit protokolle YOLO eğitimi (İP2).

Protokol (rapor Bölüm 2):
  - önceden eğitilmiş ağırlıklar (varsayılan yolov8n.pt)
  - giriş 640x640, en fazla 50 epok, doğrulama başarısına göre erken durdurma
  - model seçimi YALNIZCA eğitim kaynağının doğrulama bölümüyle (best.pt)
  - iki koşul: kontrollü veri artırma (aug) / artırmasız (noaug)
  - üç tekrar: seed 0, 1, 2

Örnek:
  python scripts/train.py --data data/processed/hf/data.yaml --name hf --aug aug --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Mosaic/mixup gibi karıştırmalar her iki koşulda da kapalı: koşullar arasındaki
# tek fark aşağıdaki kontrollü geometrik/fotometrik artırmalardır.
COMMON = dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, erasing=0.0, auto_augment=None)

AUG = dict(
    degrees=15.0,      # döndürme
    fliplr=0.5,        # yatay çevirme
    flipud=0.5,        # dikey çevirme
    hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,  # parlaklık / kontrast benzeri değişim
    scale=0.2,         # sınırlı ölçekleme
    translate=0.1,
)
NOAUG = dict(degrees=0.0, fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, scale=0.0, translate=0.0)


def train_one(data: str, name: str, aug: str, seed: int, model: str, epochs: int, patience: int,
              batch: int, imgsz: int, device: str, workers: int) -> dict:
    from ultralytics import YOLO

    run_name = f"{name}_{aug}_s{seed}"
    project = ROOT / "runs" / "train"
    hyp = {**COMMON, **(AUG if aug == "aug" else NOAUG)}
    t0 = time.time()
    YOLO(model).train(
        data=str(Path(data).resolve()), epochs=epochs, patience=patience, imgsz=imgsz, batch=batch,
        optimizer="AdamW", lr0=0.001, seed=seed, deterministic=True, amp=True, device=device, workers=workers, pretrained=True,
        project=str(project), name=run_name, exist_ok=True, plots=True, verbose=False, **hyp,
    )
    elapsed = time.time() - t0
    best = project / run_name / "weights" / "best.pt"
    info = {
        "run": run_name, "data": data, "aug": aug, "seed": seed, "base_model": model,
        "epochs_max": epochs, "patience": patience, "imgsz": imgsz, "batch": batch,
        "train_seconds": round(elapsed, 1), "best_weights": str(best.relative_to(ROOT)),
        "model_size_mb": round(best.stat().st_size / 1e6, 2) if best.exists() else None,
        "hyp": hyp,
    }
    (project / run_name / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True, help="kaynak adı, ör. hf")
    p.add_argument("--aug", choices=["aug", "noaug", "both"], default="both")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch", type=int, default=8, help="4 GB GPU için 8")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()

    conds = ["aug", "noaug"] if a.aug == "both" else [a.aug]
    for c in conds:
        for s in a.seeds:
            info = train_one(a.data, a.name, c, s, a.model, a.epochs, a.patience, a.batch, a.imgsz, a.device, a.workers)
            print(f"[bitti] {info['run']}  {info['train_seconds']} sn  -> {info['best_weights']}")


if __name__ == "__main__":
    main()
