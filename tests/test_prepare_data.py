import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.common import base_name, parse_line, poly_to_bbox, split_bases
from scripts.prepare_data import HF_MAP, group_split, read_boxes, similarity_groups


def test_common():
    assert parse_line("2 .5 .5 .2 .4")[:2] == (2, "bbox")
    assert np.allclose(poly_to_bbox((0, 0, 1, 0, 1, 1)), (.5, .5, 1, 1))
    assert base_name("a.rf.12.jpg") == "a"
    assert split_bases("abc", .4) == split_bases("cba", .4)


def test_read_boxes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("1 0.0 0.5 0.2 0.2\n4 .5 .5 .1 .1\n")
    b = read_boxes(f, HF_MAP)
    assert [c for c, _ in b] == [0, 3]
    assert np.allclose(b[0][1], (.05, .5, .1, .2))  # sınır dışı kutu kırpılır
    f.write_text("0 .5 .5 .1 .1\n")
    assert read_boxes(f, HF_MAP) is None            # genel sınıf -> görüntü dışlanır


def test_rotated_copy_same_group(tmp_path):
    r = np.random.default_rng(0)
    a = Image.fromarray(r.integers(0, 255, (48, 48, 3), dtype="uint8")).resize((96, 96))
    c = Image.fromarray(r.integers(0, 255, (48, 48, 3), dtype="uint8")).resize((96, 96))
    ps = [tmp_path / n for n in ("a.png", "b.png", "c.png")]
    a.save(ps[0]); a.rotate(90).convert("L").save(ps[1]); c.save(ps[2])
    g = similarity_groups(ps)
    assert g[0] == g[1] != g[2]


def test_groups_not_split():
    items = [(None, [(i % 4, (0, 0, 1, 1))]) for i in range(100)]
    groups = [i // 5 for i in range(100)]
    s = group_split(items, groups, tries=5)
    assert all(len({s[i] for i in range(100) if groups[i] == g}) == 1 for g in groups)
    assert set(s) == {"train", "val", "test"}
