"""Shared helpers for preparing YOLO datasets."""

import random
import re


def parse_line(line):
    """Parse a YOLO bbox or polygon line into a class id and coordinates."""
    parts = line.split()
    if len(parts) < 5:
        raise ValueError(f"Invalid YOLO label line: {line!r}")
    class_id = int(parts[0])
    coords = tuple(float(value) for value in parts[1:])
    if len(coords) == 4:
        return class_id, "bbox", coords
    if len(coords) >= 6 and len(coords) % 2 == 0:
        return class_id, "polygon", coords
    raise ValueError(f"Invalid YOLO coordinates: {line!r}")


def poly_to_bbox(coords):
    """Return the enclosing normalized xywh bbox for polygon coordinates."""
    xs = [min(1.0, max(0.0, value)) for value in coords[0::2]]
    ys = [min(1.0, max(0.0, value)) for value in coords[1::2]]
    if len(xs) < 3 or len(xs) != len(ys):
        raise ValueError("A polygon needs at least three coordinate pairs")
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin


def base_name(filename):
    """Remove an Ultralytics ``.rf.<hash>`` suffix and file extension."""
    stem = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    stem = stem.rsplit(".", 1)[0]
    return re.sub(r"\.rf\.[^.]+$", "", stem)


def split_bases(bases, test_frac=0.15, seed=42):
    """Map each sorted base name to train or test deterministically."""
    if not 0 <= test_frac <= 1:
        raise ValueError("test_frac must be between 0 and 1")
    ordered = sorted(set(bases))
    shuffled = ordered.copy()
    random.Random(seed).shuffle(shuffled)
    n_test = int(len(ordered) * test_frac)
    test_bases = set(shuffled[:n_test])
    return {base: "test" if base in test_bases else "train" for base in ordered}
