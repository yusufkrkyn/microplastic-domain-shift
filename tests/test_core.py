import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import analyze_folder, list_images, rows_for, write_csv


def test_list_images_is_case_insensitive_and_sorted(tmp_path):
    for name in ("b.JPG", "a.png", "skip.txt"):
        (tmp_path / name).touch()
    assert [p.name for p in list_images(tmp_path)] == ["a.png", "b.JPG"]


def test_rows_for_empty_and_detection():
    assert rows_for("empty.jpg", [], .2) == [["empty.jpg", "", "", "", "", "", "", ""]]
    det = {"cls": "fiber", "conf": .4, "xyxy": [1.26, 2, 3.14, 4.55]}
    assert rows_for("a.jpg", [det], .2) == [["a.jpg", "fiber", .4, 1.3, 2, 3.1, 4.5, "evet"]]


def test_write_csv_injection_and_decimal_comma(tmp_path):
    path = tmp_path / "out.csv"
    write_csv(path, [["=image", "@class", 0.25, 1.5, 2, 3, 4, "hayır"]])
    with path.open(encoding="utf-8-sig", newline="") as f:
        parsed = list(csv.reader(f, delimiter=";"))
    assert parsed[1] == ["'=image", "'@class", "0,25", "1,5", "2", "3", "4", "hayır"]


def test_analyze_folder_continues_after_error_and_can_stop(tmp_path):
    for name in ("a.png", "b.png", "c.png"):
        (tmp_path / name).touch()

    def predict(path):
        if path.name == "b.png":
            raise ValueError("bad image")
        return []

    progress = []
    rows, errors = analyze_folder(predict, tmp_path, .2, lambda *args: progress.append(args))
    assert [r[0] for r in rows] == ["a.png", "c.png"]
    assert errors == [("b.png", "bad image")]
    assert [p[2] for p in progress] == ["a.png", "b.png", "c.png"]

    calls = []
    stopped_rows, stopped_errors = analyze_folder(
        lambda p: calls.append(p.name) or [], tmp_path, .2, should_stop=lambda: len(calls) == 1)
    assert calls == ["a.png"]
    assert len(stopped_rows) == 1
    assert stopped_errors == []
