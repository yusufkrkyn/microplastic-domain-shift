"""Qt'den bağımsız toplu analiz yardımcıları."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

from app.main import LOW_CONF

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CSV_HEADER = ["goruntu", "sinif", "guven", "x1", "y1", "x2", "y2", "dusuk_guven"]


def list_images(folder: Path) -> list[Path]:
    """Klasördeki görüntü dosyalarını uzantıya göre sıralı olarak listeler."""
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                  key=lambda p: p.name.lower())


def rows_for(image_name: str, dets: list[dict], conf: float) -> list[list]:
    """Bir görüntünün tahminlerini CSV satırlarına dönüştürür."""
    rows = []
    for det in dets:
        if det["conf"] >= conf:
            x1, y1, x2, y2 = det["xyxy"]
            rows.append([image_name, det["cls"], round(det["conf"], 4),
                         round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                         "evet" if det["conf"] < LOW_CONF else "hayır"])
    return rows or [[image_name, "", "", "", "", "", "", ""]]


def write_csv(path: Path, rows: list[list]) -> None:
    """Satırları Türkçe Excel uyumlu CSV dosyasına yazar."""
    def cell(value):
        if isinstance(value, float):
            return str(value).replace(".", ",")
        if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(CSV_HEADER)
        writer.writerows([[cell(value) for value in row] for row in rows])


def analyze_folder(predict: Callable[[Path], list[dict]], folder: Path, conf: float,
                   on_progress: Callable[[int, int, str], None] | None = None,
                   should_stop: Callable[[], bool] | None = None) -> tuple[list[list], list[tuple[str, str]]]:
    """Klasördeki görüntüleri analiz eder; hataları görüntü adıyla birlikte döndürür."""
    images = list_images(folder)
    rows, errors = [], []
    for done, path in enumerate(images, 1):
        if should_stop and should_stop():
            break
        try:
            rows.extend(rows_for(path.name, predict(path), conf))
        except Exception as e:
            errors.append((path.name, str(e)))
        if on_progress:
            on_progress(done, len(images), path.name)
    return rows, errors
