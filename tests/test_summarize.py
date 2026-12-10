import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize import deltas, load


def test_delta_pairs_same_seed(tmp_path):
    for seed, ic, dis in ((0, .9, .1), (1, .8, .3), (2, .7, None)):
        for tag, v in (("hf-test", ic), ("jh-test", dis)):
            if v is not None:
                (tmp_path / f"{seed}{tag}.json").write_text(json.dumps(
                    {"run": f"hf_noaug_s{seed}", "tag": tag, "overall": {"map50": v}, "per_class": {"film": None}}))
    d = deltas(load(tmp_path))
    assert [round(x, 2) for x in d["hf", "noaug", "ALL"]] == [.8, .5]
