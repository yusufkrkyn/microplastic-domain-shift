"""Mikroplastik Analiz: PyQt6 masaüstü prototipi (İP4).

  python app/main.py
  python app/main.py --image foto.jpg --screenshot cikti.png   (otomatik deneme)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Uygulama internetten kendiliğinden paket kurmasın (ultralytics varsayılanı kurabiliyor)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("YOLO_OFFLINE", "true")

LOW_CONF = 0.50  # bunun altındaki tahminler "düşük güven" sayılır
CLASSES = {  # model sınıfı -> (ekranda görünen ad, renk)
    "fiber": ("Fiber (lif)", "#e53935"),
    "film": ("Film", "#1e88e5"),
    "fragment": ("Fragment (parça)", "#2e9e44"),
    "other": ("Diğer (pelet/köpük)", "#8a8f98"),
}


def find_models() -> list[tuple[str, Path]]:
    """models/*.pt ve eğitimi tamamlanmış runs/train modelleri."""
    found = [(p.stem, p) for p in sorted((ROOT / "models").glob("*.pt"))]
    for info in sorted((ROOT / "runs/train").glob("*/train_info.json")):
        best = info.parent / "weights/best.pt"
        if best.exists():
            found.append((info.parent.name, best))
    # Çeşitli fotoğraflarla (jh) ve artırmayla eğitilen model varsayılan olsun
    return sorted(found, key=lambda m: not m[0].startswith("jh_aug"))


def model_label(name: str) -> str:
    """Klasör adını okunur hale getirir: jh_aug_s0 -> jhwang, artırmalı, 1. tekrar."""
    p = name.split("_")
    if len(p) == 3 and p[0] in ("hf", "jh") and p[1] in ("aug", "noaug") and p[2][1:].isdigit():
        return f"{'HF' if p[0] == 'hf' else 'jhwang'}, artırma{'lı' if p[1] == 'aug' else 'sız'}, {int(p[2][1:]) + 1}. tekrar"
    return name


def summarize(dets: list[dict], conf: float) -> list[tuple[str, int, float, int]]:
    """Sınıf başına (sınıf, adet, ortalama güven, düşük güvenli adet)."""
    rows = []
    for c in CLASSES:
        s = [d["conf"] for d in dets if d["cls"] == c and d["conf"] >= conf]
        if s:
            rows.append((c, len(s), sum(s) / len(s), sum(x < LOW_CONF for x in s)))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--model", help="model dosyası (.pt)")
    ap.add_argument("--batch", nargs=2, metavar=("KLASOR", "CSV"), help="toplu analizi pencereden dener ve kapanır")
    ap.add_argument("--screenshot", help="analiz bitince ekran görüntüsü alıp kapanır")
    args = ap.parse_args()

    from app.core import analyze_folder, list_images, rows_for, write_csv

    import numpy as np
    import torch  # noqa: F401  Windows'ta Qt'den önce yüklenmeli (DLL çakışması)
    from PIL import Image, ImageOps
    from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
    from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
                                 QMainWindow, QMessageBox, QProgressDialog, QPushButton, QSlider, QTableWidget, QTableWidgetItem,
                                 QVBoxLayout, QWidget)

    model_cache: dict = {}

    def read_image(path) -> np.ndarray:
        return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))

    def detect(weights: Path, array) -> tuple[list[dict], float]:
        from ultralytics import YOLO
        if weights not in model_cache:
            model_cache[weights] = YOLO(str(weights))
        r = model_cache[weights].predict(array[:, :, ::-1].copy(), conf=0.05, imgsz=640, verbose=False)[0]
        dets = [{"cls": r.names[int(b.cls)], "conf": float(b.conf), "xyxy": b.xyxy[0].tolist()} for b in r.boxes]
        return dets, sum(r.speed.values())

    class BatchWorker(QThread):
        progress = pyqtSignal(int, int, str)
        done = pyqtSignal(object, object)
        failed = pyqtSignal(str)

        def __init__(self, weights: Path, folder: Path, conf: float):
            super().__init__()
            self.weights, self.folder, self.conf = weights, folder, conf

        def run(self):
            try:
                self.done.emit(*analyze_folder(lambda p: detect(self.weights, read_image(p))[0], self.folder, self.conf,
                                               self.progress.emit, self.isInterruptionRequested))
            except Exception as e:
                self.failed.emit(str(e))

    class Worker(QThread):
        done = pyqtSignal(object, float)
        failed = pyqtSignal(str)

        def __init__(self, weights: Path, array):
            super().__init__()
            self.weights, self.array = weights, array

        def run(self):
            try:
                self.done.emit(*detect(self.weights, self.array))
            except Exception as e:  # kullanıcıya gösterilir
                self.failed.emit(str(e))

    class Viewer(QLabel):
        dropped = pyqtSignal(str)

        def __init__(self):
            super().__init__()
            self.setAcceptDrops(True)
            self.setMinimumSize(520, 520)
            self.pix, self.dets = None, []

        def dragEnterEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()

        def dropEvent(self, e):
            self.dropped.emit(e.mimeData().urls()[0].toLocalFile())

        def annotated(self) -> QPixmap:
            """Fotoğrafın asıl boyutunda, kutuları çizilmiş kopyası."""
            out = QPixmap(self.pix)
            p = QPainter(out)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            u = max(out.width(), out.height()) / 640
            font = QFont("Segoe UI")
            font.setPixelSize(max(9, round(13 * u)))
            p.setFont(font)
            for d in self.dets:
                name, color = CLASSES.get(d["cls"], (d["cls"], "#ffffff"))
                x1, y1, x2, y2 = d["xyxy"]
                low = d["conf"] < LOW_CONF
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(color), 2.2 * u, Qt.PenStyle.DashLine if low else Qt.PenStyle.SolidLine))
                p.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
                text = f"{name.split(' ')[0]} %{d['conf'] * 100:.0f}{' ?' if low else ''}"
                fm = p.fontMetrics()
                w, h = fm.horizontalAdvance(text) + 8 * u, fm.height()
                tx = min(max(0, x1), max(0, out.width() - w))
                ty = y1 - h if y1 >= h else y1
                p.fillRect(QRectF(tx, ty, w, h), QColor(color))
                p.setPen(QColor("white"))
                p.drawText(QRectF(tx, ty, w, h), Qt.AlignmentFlag.AlignCenter, text)
            p.end()
            return out

        def paintEvent(self, e):
            p = QPainter(self)
            p.fillRect(self.rect(), QColor("#12181f"))
            if self.pix is None:
                p.setPen(QColor("#93a1b0"))
                f = QFont("Segoe UI", 12)
                p.setFont(f)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           "Mikroskop fotoğrafını buraya sürükleyin\nya da “Fotoğraf Yükle”ye basın")
                return
            s = self.annotated().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((self.width() - s.width()) // 2, (self.height() - s.height()) // 2, s)

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Mikroplastik Analiz")
            self.resize(1120, 720)
            self.array, self.dets, self.worker, self.path = None, [], None, None

            self.viewer = Viewer()
            self.viewer.dropped.connect(self.load)
            self.btn_open = QPushButton("Fotoğraf Yükle")
            self.btn_run = QPushButton("Analiz Et")
            self.btn_run.setObjectName("primary")
            self.btn_batch = QPushButton("Klasörü Analiz Et")
            self.btn_batch.setToolTip("Klasördeki tüm fotoğrafları analiz eder, sonucu Excel'de açılan CSV dosyasına yazar.")
            self.btn_save = QPushButton("Resmi Kaydet")
            self.btn_csv = QPushButton("CSV Kaydet")
            self.btn_csv.setEnabled(False)
            self.btn_run.setEnabled(False)
            self.btn_save.setEnabled(False)
            self.btn_open.clicked.connect(self.pick)
            self.btn_run.clicked.connect(self.analyze)
            self.btn_save.clicked.connect(self.save)
            self.btn_csv.clicked.connect(self.save_csv)
            self.btn_batch.clicked.connect(self.batch)

            self.models = QComboBox()
            found = [(Path(args.model).stem, Path(args.model))] if args.model else find_models()
            for name, path in found:
                self.models.addItem(model_label(name), path)
            self.models.currentIndexChanged.connect(self.reset_results)

            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(5, 95)
            self.slider.setValue(25)
            self.slider_label = QLabel()
            self.slider.valueChanged.connect(self.refresh)

            self.table = QTableWidget(0, 3)
            self.table.setHorizontalHeaderLabels(["Tür", "Adet", "Ort. güven"])
            self.table.verticalHeader().hide()
            self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            self.table.setShowGrid(False)
            hh = self.table.horizontalHeader()
            hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.warn = QLabel()
            self.warn.setObjectName("warn")
            self.warn.setWordWrap(True)
            self.warn.hide()
            self.status = QLabel("Başlamak için bir fotoğraf yükleyin.")
            self.status.setWordWrap(True)
            note = QLabel("Araştırma ve ön tarama amaçlıdır. Sonuçlar kimyasal polimer türünü göstermez.")
            note.setObjectName("note")
            note.setWordWrap(True)

            side = QVBoxLayout()
            side.setSpacing(10)
            side.addWidget(self.btn_open)
            side.addWidget(self.btn_run)
            side.addWidget(self.btn_batch)
            side.addWidget(QLabel("Model"))
            side.addWidget(self.models)
            side.addWidget(self.slider_label)
            side.addWidget(self.slider)
            title = QLabel("Sonuçlar")
            title.setObjectName("title")
            side.addWidget(title)
            side.addWidget(self.status)
            side.addWidget(self.table, 1)
            side.addWidget(self.warn)
            saves = QHBoxLayout()
            saves.addWidget(self.btn_save)
            saves.addWidget(self.btn_csv)
            side.addLayout(saves)
            side.addWidget(note)
            panel = QFrame()
            panel.setLayout(side)
            panel.setFixedWidth(330)
            row = QHBoxLayout()
            row.addWidget(self.viewer, 1)
            row.addWidget(panel)
            w = QWidget()
            w.setLayout(row)
            self.setCentralWidget(w)
            self.refresh()
            self.btn_batch.setEnabled(bool(found))
            if not found:
                self.status.setText("Eğitilmiş model bulunamadı. Önce scripts/train.py çalıştırılmalı.")

        def pick(self):
            f, _ = QFileDialog.getOpenFileName(self, "Fotoğraf seç", str(ROOT / "data/processed"),
                                               "Görüntüler (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
            if f:
                self.load(f)

        def load(self, f: str):
            if self.worker and self.worker.isRunning():
                return
            try:
                self.array = read_image(f)
            except Exception:
                QMessageBox.warning(self, "Açılamadı", "Bu dosya bir görüntü olarak açılamadı.")
                return
            self.path = Path(f)
            h, w, _ = self.array.shape
            self.viewer.pix = QPixmap.fromImage(
                QImage(self.array.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
            self.reset_results()

        def reset_results(self):
            self.dets = []
            self.btn_save.setEnabled(False)
            self.btn_csv.setEnabled(False)
            self.btn_run.setEnabled(self.array is not None and self.models.count() > 0)
            self.refresh()
            if self.path:
                self.status.setText(f"{self.path.name} yüklendi. “Analiz Et”e basın.")

        def set_busy(self, busy: bool):
            for x in (self.btn_open, self.btn_run, self.btn_batch, self.models):
                x.setEnabled(not busy)

        def analyze(self):
            self.set_busy(True)
            self.btn_save.setEnabled(False)
            self.btn_csv.setEnabled(False)
            self.status.setText("Analiz ediliyor… (ilk seferde birkaç saniye sürebilir)")
            self.worker = Worker(self.models.currentData(), self.array)
            self.worker.done.connect(self.finish)
            self.worker.failed.connect(self.fail)
            self.worker.start()

        def finish(self, dets, ms):
            self.dets, self.ms = dets, ms
            self.set_busy(False)
            self.btn_save.setEnabled(True)
            self.btn_csv.setEnabled(True)
            self.refresh()
            if args.screenshot:
                QTimer.singleShot(500, lambda: (self.grab().save(args.screenshot), QApplication.quit()))

        def fail(self, msg):
            self.set_busy(False)
            self.status.setText("Analiz tamamlanamadı.")
            if args.screenshot:
                print(msg, file=sys.stderr)
                QApplication.exit(1)
            else:
                QMessageBox.critical(self, "Hata", msg)

        def refresh(self):
            conf = self.slider.value() / 100
            self.slider_label.setText(f"En düşük güven: %{self.slider.value()}")
            self.viewer.dets = [d for d in self.dets if d["conf"] >= conf]
            self.viewer.update()
            rows = summarize(self.dets, conf)
            self.table.setRowCount(len(rows))
            for i, (c, n, mean, _) in enumerate(rows):
                name, color = CLASSES[c]
                for j, text in enumerate((f"●  {name}", str(n), f"%{mean * 100:.0f}")):
                    it = QTableWidgetItem(text)
                    if j == 0:
                        it.setForeground(QColor(color))
                    else:
                        it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(i, j, it)
            low = sum(r[3] for r in rows)
            self.warn.setVisible(low > 0)
            self.warn.setText(f"⚠ {low} tahminin güveni %{LOW_CONF * 100:.0f}'nin altında (kesik çizgili). "
                              "Bunları gözle kontrol edin.")
            if self.btn_save.isEnabled():
                total = sum(r[1] for r in rows)
                self.status.setText(f"{total} parçacık bulundu ({self.ms:.0f} ms)." if total else
                                    "Bu güven düzeyinde parçacık bulunamadı. Eşiği düşürmeyi deneyin.")

        def save(self):
            f, _ = QFileDialog.getSaveFileName(self, "Kaydet", str(self.path.with_name(self.path.stem + "_analiz.png")),
                                               "PNG (*.png)")
            if f and not self.viewer.annotated().save(f):
                QMessageBox.warning(self, "Kaydedilemedi", "Dosya bu konuma yazılamadı.")

        def write(self, f, rows) -> bool:
            try:
                write_csv(Path(f), rows)
                return True
            except OSError:
                QMessageBox.warning(self, "Kaydedilemedi", "Dosya yazılamadı. Excel'de açıksa kapatıp yeniden deneyin.")
                return False

        def save_csv(self):
            f, _ = QFileDialog.getSaveFileName(self, "CSV kaydet", str(self.path.with_name(self.path.stem + "_analiz.csv")),
                                               "CSV (*.csv)")
            if f:
                self.write(f, rows_for(self.path.name, self.dets, self.slider.value() / 100))

        def batch(self):
            d = QFileDialog.getExistingDirectory(self, "Fotoğraf klasörünü seç", str(ROOT / "data/processed"))
            if not d:
                return
            n = len(list_images(Path(d)))
            if not n:
                QMessageBox.information(self, "Fotoğraf yok", "Bu klasörde fotoğraf bulunamadı.")
                return
            f, _ = QFileDialog.getSaveFileName(self, "Sonuçları kaydet", str(Path(d) / "toplu_analiz.csv"), "CSV (*.csv)")
            if f:
                self.start_batch(Path(d), f, n)

        def start_batch(self, folder: Path, out: str, n: int):
            run_was, self.batch_out = self.btn_run.isEnabled(), out
            self.set_busy(True)
            self.bar = QProgressDialog("Hazırlanıyor…", "Durdur", 0, n, self)
            self.bar.setWindowTitle("Toplu analiz")
            self.bar.setWindowModality(Qt.WindowModality.WindowModal)
            self.bar.setAutoClose(False)
            self.bar.setAutoReset(False)
            self.bar.setMinimumDuration(0)
            w = self.worker = BatchWorker(self.models.currentData(), folder, self.slider.value() / 100)
            self.bar.canceled.connect(w.requestInterruption)

            def tick(i, total, name):
                self.bar.setValue(i)
                self.bar.setLabelText(f"{i}/{total}  {name}")

            def end(rows, errors):
                stopped = w.isInterruptionRequested()
                self.bar.close()
                self.set_busy(False)
                self.btn_run.setEnabled(run_was)
                ok = self.write(self.batch_out, rows)
                files, parts = len({r[0] for r in rows}), sum(bool(r[1]) for r in rows)
                self.status.setText(f"{files} fotoğrafta {parts} parçacık bulundu."
                                    + (f" {len(errors)} fotoğraf açılamadı." if errors else "")
                                    + (" Kullanıcı durdurdu; liste eksik." if stopped else "")
                                    + ("" if ok else " CSV kaydedilemedi."))
                self.batch_finished = True

            def bad(msg):
                self.bar.close()
                self.fail(msg)
                self.btn_run.setEnabled(run_was)

            w.progress.connect(tick)
            w.done.connect(end)
            w.failed.connect(bad)
            w.start()

        def closeEvent(self, e):
            if self.worker and self.worker.isRunning():
                self.worker.requestInterruption()
                self.worker.wait()
            e.accept()

    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet("""
        * { font-family: 'Segoe UI'; font-size: 14px; color: #1d2730; }
        QMainWindow, QWidget { background: #f3f5f7; }
        QPushButton { background: #fff; border: 1px solid #b9c3cd; border-radius: 6px; padding: 9px; }
        QPushButton:hover { background: #e9eef2; }
        QPushButton:focus { border: 2px solid #0b6b78; }
        QPushButton:disabled { color: #98a3ad; border-color: #d8dee3; }
        QPushButton#primary { background: #0b6b78; color: #fff; border: none; font-weight: 600; }
        QPushButton#primary:hover { background: #095864; }
        QPushButton#primary:disabled { background: #b5c6ca; color: #f3f5f7; }
        QComboBox { background: #fff; border: 1px solid #b9c3cd; border-radius: 6px; padding: 6px; }
        QTableWidget { background: #fff; border: 1px solid #d8dee3; border-radius: 6px; }
        QHeaderView::section { background: #fff; border: none; border-bottom: 1px solid #d8dee3; padding: 6px; }
        QLabel#title { font-size: 17px; font-weight: 600; }
        QLabel#warn { background: #fff3d6; color: #6b4a00; border-radius: 6px; padding: 8px; }
        QLabel#note { color: #5d6a76; font-size: 12px; }
    """)
    win = Window()
    win.show()
    if args.image:
        win.load(args.image)
        if args.screenshot:
            QTimer.singleShot(300, win.analyze)
    if args.batch:
        folder = Path(args.batch[0])
        timer = QTimer()
        timer.timeout.connect(lambda: getattr(win, "batch_finished", False) and (print(win.status.text()), app.quit()))
        timer.start(200)
        QTimer.singleShot(300, lambda: win.start_batch(folder, args.batch[1], len(list_images(folder))))
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
