"""Validate a YOLO detection dataset described by a data.yaml file."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import imagehash
from PIL import Image
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_KEYS = ("train", "val", "test")
MAX_REPORTED_PAIRS = 50
NEAR_DUPLICATE_MAX_HAMMING = 4


def load_data_yaml(yaml_path: Path) -> tuple[dict[int, str], dict[str, Path]]:
    """Load class names and split image directories from a YOLO data.yaml."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    base_dir = yaml_path.parent
    if raw.get("path"):
        path_val = Path(str(raw["path"]))
        base_dir = path_val if path_val.is_absolute() else (yaml_path.parent / path_val).resolve()

    raw_names = raw.get("names", {})
    if isinstance(raw_names, list):
        names = {idx: str(name) for idx, name in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {}

    splits: dict[str, Path] = {}
    for split in SPLIT_KEYS:
        if raw.get(split):
            split_path = Path(str(raw[split]))
            splits[split] = (
                split_path if split_path.is_absolute() else (base_dir / split_path).resolve()
            )
    return names, splits


def validate_label_line(
    line: str, valid_class_ids: set[int]
) -> tuple[bool, int | None, str | None]:
    """Validate one YOLO label line. Returns (is_valid, class_id, reason)."""
    parts = line.strip().split()
    if len(parts) != 5:
        return False, None, "wrong token count"

    try:
        class_id = int(parts[0])
    except ValueError:
        return False, None, "invalid class id"

    if class_id not in valid_class_ids:
        return False, None, "class id out of range"

    try:
        x_c, y_c, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return False, None, "non-numeric coordinate"

    if not all(math.isfinite(v) for v in (x_c, y_c, w, h)):
        return False, None, "non-finite coordinate"

    if w <= 0.0 or h <= 0.0:
        return False, None, "w/h <= 0"

    if not (0.0 <= x_c <= 1.0 and 0.0 <= y_c <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
        return False, None, "coords outside [0,1]"

    return True, class_id, None


def _collect_files(directory: Path, allowed_exts: set[str]) -> dict[Path, Path]:
    """Map relative stem paths to files matching allowed_exts."""
    if not directory.is_dir():
        return {}
    files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in allowed_exts
    )
    return {p.relative_to(directory).with_suffix(""): p for p in files}


def _summarize_image_sizes(image_paths: list[Path]) -> dict[str, Any]:
    """Compute min, max, most_common, and counts of WxH image sizes via PIL."""
    size_counts: Counter[tuple[int, int]] = Counter()
    for path in image_paths:
        with Image.open(path) as img:
            size_counts[img.size] += 1

    if not size_counts:
        return {"min": None, "max": None, "most_common": None, "counts": {}}

    min_wh = min(size_counts.keys(), key=lambda wh: (wh[0] * wh[1], wh[0], wh[1]))
    max_wh = max(size_counts.keys(), key=lambda wh: (wh[0] * wh[1], wh[0], wh[1]))
    most_common_wh = size_counts.most_common(1)[0][0]

    return {
        "min": f"{min_wh[0]}x{min_wh[1]}",
        "max": f"{max_wh[0]}x{max_wh[1]}",
        "most_common": f"{most_common_wh[0]}x{most_common_wh[1]}",
        "counts": {f"{w}x{h}": count for (w, h), count in sorted(size_counts.items())},
    }


def validate_split(images_dir: Path, names: dict[int, str]) -> dict[str, Any]:
    """Validate one dataset split (<split>/images and sibling labels dir)."""
    labels_dir = images_dir.parent / "labels"
    image_map = _collect_files(images_dir, IMAGE_EXTENSIONS)
    label_map = _collect_files(labels_dir, {".txt"})

    images_without_label = [str(image_map[k]) for k in sorted(image_map) if k not in label_map]
    labels_without_image = [str(label_map[k]) for k in sorted(label_map) if k not in image_map]

    valid_class_ids = set(names.keys())
    per_class_instances = {name: 0 for name in names.values()}
    images_per_class = {name: 0 for name in names.values()}
    invalid_lines: list[dict[str, Any]] = []

    for label_path in label_map.values():
        seen_classes: set[int] = set()
        lines = label_path.read_text(encoding="utf-8").splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            if not raw_line.strip():
                continue
            ok, class_id, reason = validate_label_line(raw_line, valid_class_ids)
            if ok and class_id is not None:
                class_name = names[class_id]
                per_class_instances[class_name] += 1
                seen_classes.add(class_id)
            else:
                invalid_lines.append(
                    {
                        "file": str(label_path),
                        "line": line_no,
                        "reason": reason,
                        "content": raw_line,
                    }
                )
        for class_id in seen_classes:
            images_per_class[names[class_id]] += 1

    return {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "image_count": len(image_map),
        "label_count": len(label_map),
        "images_without_label": images_without_label,
        "labels_without_image": labels_without_image,
        "per_class_instances": per_class_instances,
        "images_per_class": images_per_class,
        "invalid_line_count": len(invalid_lines),
        "invalid_lines": invalid_lines,
        "image_sizes": _summarize_image_sizes(list(image_map.values())),
    }


def compute_image_hashes(
    images_dir: Path, dataset_name: str, split_name: str
) -> list[dict[str, Any]]:
    """Compute md5 and phash for every image in images_dir."""
    image_map = _collect_files(images_dir, IMAGE_EXTENSIONS)
    records: list[dict[str, Any]] = []
    for path in image_map.values():
        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        with Image.open(path) as img:
            phash = imagehash.phash(img)
        records.append(
            {
                "dataset": dataset_name,
                "split": split_name,
                "path": str(path),
                "md5": md5,
                "phash": phash,
            }
        )
    return records


def _format_ref(rec: dict[str, Any]) -> dict[str, str]:
    return {"dataset": rec["dataset"], "split": rec["split"], "path": rec["path"]}


def find_duplicate_pairs(
    records_a: list[dict[str, Any]],
    records_b: list[dict[str, Any]] | None = None,
    max_pairs: int = MAX_REPORTED_PAIRS,
    max_hamming: int = NEAR_DUPLICATE_MAX_HAMMING,
) -> dict[str, Any]:
    """Find exact (md5) and near (phash) duplicate pairs within A or between A and B."""
    exact_count = 0
    near_count = 0
    exact_pairs: list[dict[str, Any]] = []
    near_pairs: list[dict[str, Any]] = []

    if records_b is None:
        pair_iter = (
            (records_a[i], records_a[j])
            for i in range(len(records_a))
            for j in range(i + 1, len(records_a))
        )
    else:
        pair_iter = ((a, b) for a in records_a for b in records_b)

    for rec_a, rec_b in pair_iter:
        if rec_a["md5"] == rec_b["md5"]:
            exact_count += 1
            if len(exact_pairs) < max_pairs:
                exact_pairs.append(
                    {"a": _format_ref(rec_a), "b": _format_ref(rec_b), "md5": rec_a["md5"]}
                )
            continue

        dist = int(rec_a["phash"] - rec_b["phash"])
        if dist <= max_hamming:
            near_count += 1
            if len(near_pairs) < max_pairs:
                near_pairs.append(
                    {
                        "a": _format_ref(rec_a),
                        "b": _format_ref(rec_b),
                        "hamming_distance": dist,
                    }
                )

    return {
        "exact_count": exact_count,
        "near_count": near_count,
        "exact_pairs": exact_pairs,
        "near_pairs": near_pairs,
    }


def _merge_dup_results(results: list[dict[str, Any]], max_pairs: int = MAX_REPORTED_PAIRS) -> dict[str, Any]:
    exact_count = sum(r["exact_count"] for r in results)
    near_count = sum(r["near_count"] for r in results)
    exact_pairs: list[dict[str, Any]] = []
    near_pairs: list[dict[str, Any]] = []
    for r in results:
        for pair in r["exact_pairs"]:
            if len(exact_pairs) < max_pairs:
                exact_pairs.append(pair)
        for pair in r["near_pairs"]:
            if len(near_pairs) < max_pairs:
                near_pairs.append(pair)
    return {
        "exact_count": exact_count,
        "near_count": near_count,
        "exact_pairs": exact_pairs,
        "near_pairs": near_pairs,
    }


def validate_dataset(
    data_yaml: Path, compare_yamls: list[Path] | None = None
) -> tuple[dict[str, Any], int]:
    """Run full validation and leakage checks; return (report_dict, exit_code)."""
    names, splits = load_data_yaml(data_yaml)
    primary_name = str(data_yaml)

    split_reports: dict[str, Any] = {}
    split_hashes: dict[str, list[dict[str, Any]]] = {}
    within_split: dict[str, Any] = {}

    for split_name, images_dir in splits.items():
        split_reports[split_name] = validate_split(images_dir, names)
        records = compute_image_hashes(images_dir, primary_name, split_name)
        split_hashes[split_name] = records
        within_split[split_name] = find_duplicate_pairs(records)

    split_names = list(splits.keys())
    cross_split_results = [
        find_duplicate_pairs(split_hashes[split_names[i]], split_hashes[split_names[j]])
        for i in range(len(split_names))
        for j in range(i + 1, len(split_names))
    ]
    cross_split = _merge_dup_results(cross_split_results)

    primary_all_hashes = [rec for recs in split_hashes.values() for rec in recs]
    compare_results: list[dict[str, Any]] = []
    for cmp_yaml in compare_yamls or []:
        _, cmp_splits = load_data_yaml(cmp_yaml)
        cmp_name = str(cmp_yaml)
        cmp_hashes = [
            rec
            for s_name, s_dir in cmp_splits.items()
            for rec in compute_image_hashes(s_dir, cmp_name, s_name)
        ]
        compare_results.append(find_duplicate_pairs(primary_all_hashes, cmp_hashes))
    cross_dataset = _merge_dup_results(compare_results)

    has_invalid = any(s["invalid_line_count"] > 0 for s in split_reports.values())
    has_cross_split = (cross_split["exact_count"] + cross_split["near_count"]) > 0
    has_cross_dataset = (cross_dataset["exact_count"] + cross_dataset["near_count"]) > 0
    exit_code = 1 if (has_invalid or has_cross_split or has_cross_dataset) else 0

    report = {
        "data_yaml": primary_name,
        "compare_yamls": [str(p) for p in (compare_yamls or [])],
        "names": {str(k): v for k, v in names.items()},
        "splits": split_reports,
        "duplicates": {
            "within_split": within_split,
            "cross_split": cross_split,
            "cross_dataset": cross_dataset,
        },
        "exit_code": exit_code,
    }
    return report, exit_code


def format_summary(report: dict[str, Any]) -> str:
    """Format a short human-readable summary of the validation report."""
    lines = [f"Dataset: {report['data_yaml']}"]
    for split_name, info in report["splits"].items():
        sizes = info["image_sizes"]
        lines.append(
            f"  [{split_name}] images={info['image_count']} labels={info['label_count']} "
            f"missing_lbl={len(info['images_without_label'])} "
            f"missing_img={len(info['labels_without_image'])} "
            f"invalid_lines={info['invalid_line_count']} "
            f"sizes(min/max/mode)={sizes['min']}/{sizes['max']}/{sizes['most_common']}"
        )
    dups = report["duplicates"]
    cs = dups["cross_split"]
    cd = dups["cross_dataset"]
    lines.append(
        f"Cross-split duplicates: exact={cs['exact_count']}, near={cs['near_count']}"
    )
    lines.append(
        f"Cross-dataset duplicates: exact={cd['exact_count']}, near={cd['near_count']}"
    )
    lines.append(f"Result: {'FAIL' if report['exit_code'] else 'PASS'} (exit_code={report['exit_code']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Validate a YOLO detection dataset.")
    parser.add_argument("--data", required=True, type=Path, help="Path to data.yaml")
    parser.add_argument("--out", required=True, type=Path, help="Path to output JSON report")
    parser.add_argument(
        "--compare",
        nargs="*",
        type=Path,
        default=[],
        help="Optional other data.yaml paths for cross-dataset leakage checks",
    )
    args = parser.parse_args(argv)

    report, exit_code = validate_dataset(args.data, args.compare)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_summary(report))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
