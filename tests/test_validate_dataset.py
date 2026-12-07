"""Tests for scripts/validate_dataset.py."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys

from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_dataset import main, validate_dataset, validate_label_line


def _save_png(img: Image.Image, path: Path) -> Image.Image:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return img


def _make_png(path: Path, seed: int, size: tuple[int, int] = (32, 32)) -> Image.Image:
    """Create a deterministic noisy RGB PNG so distinct seeds have distinct phashes."""
    rng = random.Random(seed)
    w, h = size
    raw = bytes(rng.randrange(256) for _ in range(w * h * 3))
    img = Image.frombytes("RGB", (w, h), raw)
    return _save_png(img, path)


def _write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _write_label(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_valid_dataset_and_counts(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    _make_png(ds / "train" / "images" / "a.png", seed=1, size=(32, 32))
    _make_png(ds / "train" / "images" / "b.png", seed=2, size=(64, 48))
    _make_png(ds / "val" / "images" / "c.png", seed=3, size=(32, 32))

    _write_label(
        ds / "train" / "labels" / "a.txt",
        ["0 0.5 0.5 0.2 0.2", "0 0.2 0.2 0.1 0.1", "1 0.7 0.7 0.2 0.2"],
    )
    # b.png intentionally has no label; extra.txt has no image
    _write_label(ds / "train" / "labels" / "extra.txt", ["1 0.5 0.5 0.2 0.2"])
    _write_label(ds / "val" / "labels" / "c.txt", ["1 0.5 0.5 0.3 0.3"])

    data_yaml = _write_yaml(
        ds / "data.yaml",
        {
            "train": "train/images",
            "val": "val/images",
            "names": ["fiber", "fragment"],
        },
    )
    out_json = tmp_path / "report.json"
    exit_code = main(["--data", str(data_yaml), "--out", str(out_json)])

    assert exit_code == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    train = report["splits"]["train"]
    assert train["image_count"] == 2
    assert train["label_count"] == 2
    assert len(train["images_without_label"]) == 1
    assert len(train["labels_without_image"]) == 1
    assert train["per_class_instances"] == {"fiber": 2, "fragment": 2}
    assert train["images_per_class"] == {"fiber": 1, "fragment": 2}
    assert train["image_sizes"]["min"] == "32x32"
    assert train["image_sizes"]["max"] == "64x48"


def test_invalid_line_detection(tmp_path: Path) -> None:
    ds = tmp_path / "ds_invalid"
    _make_png(ds / "train" / "images" / "img1.png", seed=10)
    _write_label(
        ds / "train" / "labels" / "img1.txt",
        [
            "0 0.5 0.5 0.2",          # wrong token count
            "2 0.5 0.5 0.2 0.2",      # class id out of range
            "0 1.2 0.5 0.2 0.2",      # coords outside [0,1]
            "0 0.5 0.5 0.0 0.2",      # w <= 0
            "0 0.5 0.5 0.2 -0.1",     # h <= 0
            "0 0.5 0.5 0.2 0.2",      # valid line
        ],
    )
    data_yaml = _write_yaml(
        ds / "data.yaml",
        {"train": "train/images", "names": ["fiber", "fragment"]},
    )

    report, exit_code = validate_dataset(data_yaml)
    assert exit_code == 1
    train = report["splits"]["train"]
    assert train["invalid_line_count"] == 5
    reasons = [item["reason"] for item in train["invalid_lines"]]
    assert "wrong token count" in reasons
    assert "class id out of range" in reasons
    assert "coords outside [0,1]" in reasons
    assert reasons.count("w/h <= 0") == 2

    ok, cid, err = validate_label_line("1 0.5 0.5 0.1 0.1", {0, 1})
    assert (ok, cid, err) == (True, 1, None)


def test_cross_split_duplicate_detection(tmp_path: Path) -> None:
    ds = tmp_path / "ds_dups"
    img_exact = _make_png(ds / "train" / "images" / "t1.png", seed=100)
    _save_png(img_exact, ds / "val" / "images" / "v1_exact.png")

    img_near = _make_png(ds / "train" / "images" / "t2.png", seed=200)
    perturbed = img_near.copy()
    r, g, b = perturbed.getpixel((0, 0))
    perturbed.putpixel((0, 0), ((r + 1) % 256, g, b))
    _save_png(perturbed, ds / "test" / "images" / "te2_near.png")

    _write_label(ds / "train" / "labels" / "t1.txt", ["0 0.5 0.5 0.2 0.2"])
    _write_label(ds / "train" / "labels" / "t2.txt", ["0 0.5 0.5 0.2 0.2"])
    _write_label(ds / "val" / "labels" / "v1_exact.txt", ["0 0.5 0.5 0.2 0.2"])
    _write_label(ds / "test" / "labels" / "te2_near.txt", ["0 0.5 0.5 0.2 0.2"])

    data_yaml = _write_yaml(
        ds / "data.yaml",
        {
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": ["fiber"],
        },
    )

    report, exit_code = validate_dataset(data_yaml)
    assert exit_code == 1
    cross_split = report["duplicates"]["cross_split"]
    assert cross_split["exact_count"] == 1
    assert cross_split["near_count"] == 1


def test_cross_dataset_compare_leakage(tmp_path: Path) -> None:
    ds1 = tmp_path / "ds1"
    ds2 = tmp_path / "ds2"
    img = _make_png(ds1 / "train" / "images" / "a.png", seed=300)
    _save_png(img, ds2 / "val" / "images" / "leaked.png")

    _write_label(ds1 / "train" / "labels" / "a.txt", ["0 0.5 0.5 0.2 0.2"])
    _write_label(ds2 / "val" / "labels" / "leaked.txt", ["0 0.5 0.5 0.2 0.2"])

    yaml1 = _write_yaml(ds1 / "data.yaml", {"train": "train/images", "names": ["fiber"]})
    yaml2 = _write_yaml(ds2 / "data.yaml", {"val": "val/images", "names": ["fiber"]})

    _, exit_no_cmp = validate_dataset(yaml1)
    assert exit_no_cmp == 0

    report_cmp, exit_cmp = validate_dataset(yaml1, [yaml2])
    assert exit_cmp == 1
    assert report_cmp["duplicates"]["cross_dataset"]["exact_count"] == 1
