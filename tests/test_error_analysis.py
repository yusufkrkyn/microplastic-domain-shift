import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.error_analysis import match


def test_match():
    A, B, C = (0, 0, 10, 10), (20, 20, 30, 30), (50, 50, 60, 60)
    pairs = match([(0, A), (1, B)], [(2, .9, A), (0, .8, C), (0, .5, A)])
    assert sorted(pairs, key=str) == sorted([(0, 2), (None, 0), (None, 0), (1, None)], key=str)
