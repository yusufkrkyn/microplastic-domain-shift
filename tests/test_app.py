import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import summarize


def test_summarize_filters_and_counts_low_confidence():
    d = [{"cls": "fiber", "conf": .9}, {"cls": "fiber", "conf": .4}, {"cls": "film", "conf": .1}]
    assert summarize(d, .25) == [("fiber", 2, .65, 1)]
    assert summarize([], .25) == []


def test_model_label():
    from app.main import model_label
    assert model_label("jh_aug_s0") == "jhwang, artırmalı, 1. tekrar"
    assert model_label("hf_noaug_s2") == "HF, artırmasız, 3. tekrar"
    assert model_label("benim_modelim") == "benim_modelim"
