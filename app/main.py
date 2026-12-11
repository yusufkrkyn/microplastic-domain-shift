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
    "fiber": ("Fiber (lif)", "#ff7a6b"),
    "film": ("Film", "#5cb3ff"),
    "fragment": ("Fragment (parça)", "#4fd69c"),
    "other": ("Diğer (pelet/köpük)", "#c3a6ff"),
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
    from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
    from PyQt6.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
    from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                                 QMainWindow, QMessageBox, QProgressBar, QProgressDialog, QPushButton, QSlider,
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

    def draw_lens(p: QPainter, cx: float, cy: float, r: float):
        """Mikroskop görüş alanı: daire içinde lif, film ve parça."""
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(cx, cy)
        p.scale(r / 100, r / 100)
        p.setPen(QPen(QColor("#2f7f86"), 4))
        p.setBrush(QColor("#12363d"))
        p.drawEllipse(QPointF(0, 0), 96, 96)
        fiber = QPainterPath(QPointF(-58, 26))
        fiber.cubicTo(-40, -50, -14, 40, 8, -22)
        fiber.cubicTo(14, -44, 30, -58, 44, -48)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(CLASSES["fiber"][1]), 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(fiber)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(CLASSES["fragment"][1]))
        p.drawPolygon(QPolygonF([QPointF(22, 14), QPointF(52, 6), QPointF(58, 34), QPointF(34, 46)]))
        p.setBrush(QColor(CLASSES["film"][1]))
        p.drawPolygon(QPolygonF([QPointF(-22, 44), QPointF(6, 40), QPointF(12, 64), QPointF(-12, 70)]))
        p.setBrush(QColor(CLASSES["other"][1]))
        p.drawEllipse(QPointF(-36, -38), 13, 13)
        p.restore()

    def lens_pixmap(size: int) -> QPixmap:
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        p = QPainter(pix)
        draw_lens(p, size / 2, size / 2, size / 2)
        p.end()
        return pix

    class Combo(QComboBox):
        def wheelEvent(self, e):  # tekerlekle yanlışlıkla model değişmesin
            e.ignore()

        def paintEvent(self, e):
            super().paintEvent(e)
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor("#8fa9ad"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            x, y = self.width() - 20, self.height() / 2
            p.drawPolyline(QPolygonF([QPointF(x - 5, y - 2), QPointF(x, y + 3), QPointF(x + 5, y - 2)]))

    class ShareBar(QWidget):
        """Bulunan parçacıkların türlere göre payı."""
        def __init__(self):
            super().__init__()
            self.setFixedHeight(10)
            self.counts: dict = {}

        def paintEvent(self, e):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()), 5, 5)
            p.setClipPath(clip)
            p.fillRect(self.rect(), QColor("#24404a"))
            total, x = sum(self.counts.values()), 0.0
            for c, n in self.counts.items():
                w = self.width() * n / total
                end = x + w >= self.width() - 0.5
                p.fillRect(QRectF(x, 0, w - (0 if end else 2), 10), QColor(CLASSES[c][1]))
                if not end:
                    p.fillRect(QRectF(x + w - 2, 0, 2, 10), QColor("#132a32"))
                x += w

    class Viewer(QLabel):
        dropped = pyqtSignal(str)
        clicked = pyqtSignal()

        def __init__(self):
            super().__init__()
            self.setAcceptDrops(True)
            self.setMinimumSize(480, 400)
            self.pix, self.dets, self.hover = None, [], False
            self.setCursor(Qt.CursorShape.PointingHandCursor)

        def dragEnterEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()
                self.hover = True
                self.update()

        def dragLeaveEvent(self, e):
            self.hover = False
            self.update()

        def mouseReleaseEvent(self, e):
            if self.pix is None and e.button() == Qt.MouseButton.LeftButton:
                self.clicked.emit()

        def dropEvent(self, e):
            self.hover = False
            self.update()
            self.dropped.emit(e.mimeData().urls()[0].toLocalFile())

        def annotated(self) -> QPixmap:
            """Fotoğrafın asıl boyutunda, kutuları çizilmiş kopyası."""
            out = QPixmap(self.pix)
            p = QPainter(out)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            u = max(out.width(), out.height()) / 640
            font = QFont("Segoe UI")
            font.setPixelSize(max(9, round(13 * u)))
            font.setWeight(QFont.Weight.DemiBold)
            p.setFont(font)
            for d in self.dets:
                name, color = CLASSES.get(d["cls"], (d["cls"], "#ffffff"))
                x1, y1, x2, y2 = d["xyxy"]
                low = d["conf"] < LOW_CONF
                p.setBrush(Qt.BrushStyle.NoBrush)
                box = QRectF(x1, y1, x2 - x1, y2 - y1)
                if not low:  # açık zeminde de seçilsin diye koyu kontur (kesik çizginin boşluklarını doldurmasın)
                    p.setPen(QPen(QColor(8, 20, 25, 150), 4.4 * u))
                    p.drawRoundedRect(box, 4 * u, 4 * u)
                p.setPen(QPen(QColor(color), 2.4 * u, Qt.PenStyle.DashLine if low else Qt.PenStyle.SolidLine))
                p.drawRoundedRect(box, 4 * u, 4 * u)
                text = f"{name.split(' ')[0]} %{d['conf'] * 100:.0f}{' ?' if low else ''}"
                fm = p.fontMetrics()
                w, h = fm.horizontalAdvance(text) + 12 * u, fm.height() + 2 * u
                tx = min(max(0, x1), max(0, out.width() - w))
                ty = y1 - h - 3 * u if y1 >= h + 3 * u else y1
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(color))
                p.drawRoundedRect(QRectF(tx, ty, w, h), 4 * u, 4 * u)
                p.setPen(QColor("#08161b"))
                p.drawText(QRectF(tx, ty, w, h), Qt.AlignmentFlag.AlignCenter, text)
            p.end()
            return out

        def paintEvent(self, e):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
            p.setPen(QPen(QColor("#3fd0c9"), 2) if self.hover else Qt.PenStyle.NoPen)
            p.setBrush(QColor("#08161b"))
            p.drawRoundedRect(frame, 14, 14)
            if self.pix is None:
                cx, cy = self.width() / 2, self.height() / 2
                draw_lens(p, cx, cy - 60, 92)
                f = QFont("Segoe UI")
                f.setPixelSize(20)
                f.setWeight(QFont.Weight.DemiBold)
                p.setFont(f)
                p.setPen(QColor("#e8f1f1"))
                p.drawText(QRectF(0, cy + 56, self.width(), 32), Qt.AlignmentFlag.AlignCenter,
                           "Bırakın, yükleyelim" if self.hover else "Fotoğrafı buraya sürükleyin")
                f.setPixelSize(14)
                f.setWeight(QFont.Weight.Normal)
                p.setFont(f)
                p.setPen(QColor("#8fa9ad"))
                p.drawText(QRectF(0, cy + 90, self.width(), 24), Qt.AlignmentFlag.AlignCenter,
                           "ya da seçmek için tıklayın")
                return
            dpr = self.devicePixelRatioF()
            s = self.annotated().scaled((self.size() - QSize(24, 24)) * dpr, Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
            s.setDevicePixelRatio(dpr)
            w, h = s.width() / dpr, s.height() / dpr
            at = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
            clip = QPainterPath()
            clip.addRoundedRect(at, 8, 8)
            p.setClipPath(clip)
            p.drawPixmap(at.topLeft(), s)

    class Window(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Mikroplastik Analiz")
            self.setWindowIcon(QIcon(lens_pixmap(64)))
            self.resize(1180, 770)
            self.array, self.dets, self.worker, self.path = None, [], None, None

            self.viewer = Viewer()
            self.viewer.dropped.connect(self.load)
            self.viewer.clicked.connect(lambda: self.btn_open.isEnabled() and self.pick())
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

            self.models = Combo()
            found = [(Path(args.model).stem, Path(args.model))] if args.model else find_models()
            for name, path in found:
                self.models.addItem(model_label(name), path)
            self.models.currentIndexChanged.connect(self.reset_results)

            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(5, 95)
            self.slider.setValue(25)
            self.slider_label = QLabel()
            self.slider.valueChanged.connect(self.refresh)

            # Sonuç kartı: toplam, türlere göre pay çubuğu ve satırlar (satırlar kutu renklerinin de açıklaması)
            def text(s, name):
                lab = QLabel(s)
                lab.setObjectName(name)
                return lab
            self.total = text("–", "total")
            self.share = ShareBar()
            grid = QGridLayout()
            grid.setHorizontalSpacing(10)
            grid.setVerticalSpacing(5)
            grid.setColumnStretch(1, 1)
            for j, s in ((2, "Adet"), (3, "Ort. güven")):
                grid.addWidget(text(s, "muted"), 0, j, Qt.AlignmentFlag.AlignRight)
            self.rows = {}
            for i, (c, (name, color)) in enumerate(CLASSES.items(), 1):
                dot = QLabel()
                dot.setFixedSize(12, 12)
                dot.setStyleSheet(f"background: {color}; border-radius: 6px;")
                self.rows[c] = [QLabel(name), QLabel("0"), QLabel("–")]
                grid.addWidget(dot, i, 0)
                for j, lab in enumerate(self.rows[c], 1):
                    lab.setMinimumHeight(22)
                    grid.addWidget(lab, i, j, Qt.AlignmentFlag.AlignLeft if j == 1 else Qt.AlignmentFlag.AlignRight)
            self.warn = QLabel()
            self.warn.setObjectName("warn")
            self.warn.setWordWrap(True)
            self.warn.setMinimumHeight(50)
            self.warn.hide()
            self.status = QLabel("Başlamak için bir fotoğraf yükleyin.")
            self.status.setWordWrap(True)
            self.status.setObjectName("status")
            note = QLabel("Araştırma ve ön tarama amaçlıdır. Sonuçlar kimyasal polimer türünü göstermez.")
            note.setObjectName("note")
            note.setWordWrap(True)

            self.busy = QProgressBar()
            self.busy.setTextVisible(False)
            self.busy.setFixedHeight(4)
            self.busy.setRange(0, 1)

            def card(*items):
                f = QFrame()
                f.setObjectName("card")
                v = QVBoxLayout(f)
                v.setContentsMargins(16, 12, 16, 14)
                v.setSpacing(8)
                for x in items:
                    v.addLayout(x) if isinstance(x, (QHBoxLayout, QGridLayout)) else v.addWidget(x)
                return f

            def line(*widgets):
                h = QHBoxLayout()
                h.setSpacing(10)
                for x in widgets:
                    h.addWidget(x)
                return h

            logo = QLabel()
            mark = lens_pixmap(round(44 * self.devicePixelRatioF()))
            mark.setDevicePixelRatio(self.devicePixelRatioF())
            logo.setPixmap(mark)
            logo.setFixedSize(44, 44)
            heading = QVBoxLayout()
            heading.setSpacing(0)
            heading.addWidget(text("Mikroplastik Analiz", "title"))
            heading.addWidget(text("Mikroskop fotoğrafında parçacık bulma", "muted"))
            brand = QHBoxLayout()
            brand.setSpacing(12)
            brand.addWidget(logo)
            brand.addLayout(heading, 1)

            side = QVBoxLayout()
            side.setContentsMargins(0, 0, 0, 0)
            side.setSpacing(12)
            side.addLayout(brand)
            side.addWidget(card(line(self.btn_open, self.btn_batch), self.btn_run, self.busy,
                                text("Model", "muted"), self.models, self.slider_label, self.slider))
            count = QHBoxLayout()
            count.setSpacing(14)
            self.status.setMinimumHeight(52)
            count.addWidget(self.total)
            count.addWidget(self.status, 1)
            side.addWidget(card(count, self.share, grid, self.warn, line(self.btn_save, self.btn_csv)))
            side.addStretch(1)
            side.addWidget(note)
            panel = QWidget()
            panel.setLayout(side)
            panel.setFixedWidth(370)
            for b in (self.btn_open, self.btn_run, self.btn_batch, self.btn_save, self.btn_csv, self.models):
                b.setCursor(Qt.CursorShape.PointingHandCursor)
            row = QHBoxLayout()
            row.setContentsMargins(16, 16, 16, 16)
            row.setSpacing(16)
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
            self.viewer.setCursor(Qt.CursorShape.ArrowCursor)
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
            self.busy.setRange(0, 0 if busy else 1)
            self.busy.reset()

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
            found = {c: (n, mean) for c, n, mean, _ in rows}
            for c, labels in self.rows.items():
                n, mean = found.get(c, (0, 0))
                labels[1].setText(str(n))
                labels[2].setText(f"%{mean * 100:.0f}" if n else "–")
                for lab in labels:
                    lab.setStyleSheet("" if n else "color: #8fa9ad;")
            self.share.counts = {c: n for c, (n, _) in found.items()}
            self.share.update()
            done = self.btn_save.isEnabled()
            self.total.setVisible(done)
            self.total.setText(str(sum(r[1] for r in rows)))
            low = sum(r[3] for r in rows)
            self.warn.setVisible(low > 0)
            self.warn.setText(f"⚠ {low} tahminin güveni %{LOW_CONF * 100:.0f}'nin altında (kesik çizgili). "
                              "Bunları gözle kontrol edin.")
            if self.btn_save.isEnabled():
                total = sum(r[1] for r in rows)
                self.status.setText(f"parçacık bulundu\n{self.ms:.0f} milisaniyede" if total else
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
                self.total.hide()  # sayı tek fotoğrafa ait; toplu sonuçla karışmasın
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
    if hasattr(app.styleHints(), "setColorScheme"):  # Qt 6.8+: pencere başlığı da koyu olsun
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    if sys.platform == "win32":  # görev çubuğunda Python değil uygulamanın simgesi görünsün
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mpds.mikroplastik.analiz")
    pal = QPalette()
    for role, color in (("Window", "#0d1f26"), ("WindowText", "#e8f1f1"), ("Base", "#132a32"), ("Text", "#e8f1f1"),
                        ("Button", "#1c3a44"), ("ButtonText", "#e8f1f1"), ("Highlight", "#2f7f86"),
                        ("HighlightedText", "#ffffff"), ("ToolTipBase", "#1c3a44"), ("ToolTipText", "#e8f1f1")):
        pal.setColor(getattr(QPalette.ColorRole, role), QColor(color))
    app.setPalette(pal)
    app.setStyleSheet("""
        * { font-family: 'Segoe UI'; font-size: 14px; color: #e8f1f1; }
        QMainWindow, QDialog, QMessageBox { background: #0d1f26; }
        QLabel { background: transparent; }
        QFrame#card { background: #132a32; border-radius: 14px; }
        QPushButton { background: #1c3a44; border: 2px solid #1c3a44; border-radius: 9px; padding: 8px 12px; }
        QPushButton:hover { background: #26505c; border-color: #26505c; }
        QPushButton:pressed { background: #17313a; }
        QPushButton:focus { border-color: #3fd0c9; }
        QPushButton:disabled { color: #6d878c; background: #17313a; border-color: #17313a; }
        QPushButton#primary { background: #3fd0c9; border-color: #3fd0c9; color: #06262a; font-size: 16px;
                              font-weight: 600; padding: 9px; }
        QPushButton#primary:hover { background: #63ded8; border-color: #63ded8; }
        QPushButton#primary:focus { border-color: #e8f1f1; }
        QPushButton#primary:disabled { background: #1d4850; border-color: #1d4850; color: #7fa0a4; }
        QComboBox { background: #1c3a44; border: 2px solid #1c3a44; border-radius: 9px; padding: 7px 10px; }
        QComboBox:hover { background: #26505c; }
        QComboBox:focus { border-color: #3fd0c9; }
        QComboBox::drop-down { border: none; width: 34px; }
        QComboBox::down-arrow { image: none; }
        QComboBox QAbstractItemView { background: #1c3a44; border: none; padding: 4px; outline: 0;
                                      selection-background-color: #2f7f86; }
        QSlider { min-height: 24px; }
        QSlider::groove:horizontal { height: 6px; background: #24404a; border-radius: 3px; }
        QSlider::sub-page:horizontal { background: #3fd0c9; border-radius: 3px; }
        QSlider::handle:horizontal { width: 18px; height: 18px; margin: -6px 0; border-radius: 9px; background: #e8f1f1; }
        QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus { background: #63ded8; }
        QProgressBar { background: transparent; border: none; border-radius: 2px; }
        QProgressBar::chunk { background: #3fd0c9; border-radius: 2px; }
        QProgressDialog QProgressBar { background: #24404a; border-radius: 4px; text-align: center; }
        QLabel#title { font-size: 20px; font-weight: 600; }
        QLabel#total { font-size: 40px; font-weight: 600; }
        QLabel#muted, QLabel#status { color: #a3b9bc; }
        QLabel#warn { background: #3d3217; color: #ffd98a; border-radius: 9px; padding: 6px 10px; font-size: 13px; }
        QLabel#note { color: #8fa9ad; font-size: 12px; }
        QToolTip { background: #1c3a44; color: #e8f1f1; border: none; padding: 5px; }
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
