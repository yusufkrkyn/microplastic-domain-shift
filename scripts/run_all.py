"""Tüm deneyleri sırayla çalıştırır: 2 kaynak x 2 koşul x 3 tekrar + iç/dış test.

Biten eğitimler atlanır, yarıda kalırsa tekrar çalıştırmak yeterlidir.
  python scripts/run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)


def run(*args):
    print(">>", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    for seed in SEEDS:              # önce her koşuldan birer tane bitsin
        for src in ("hf", "jh"):
            for aug in ("aug", "noaug"):
                d = ROOT / "runs/train" / f"{src}_{aug}_s{seed}"
                if not (d / "train_info.json").exists():
                    run("scripts/train.py", "--data", f"data/processed/{src}/data.yaml", "--name", src,
                        "--aug", aug, "--seeds", seed)
                for tag, split in ((f"{src}-val", "val"), ("hf-test", "test"), ("jh-test", "test")):
                    if not (ROOT / f"results/eval/{d.name}__{tag}.json").exists():
                        run("scripts/evaluate.py", "--weights", d / "weights/best.pt",
                            "--data", f"data/processed/{tag[:2]}/data.yaml", "--split", split, "--tag", tag)
        run("scripts/summarize.py")


if __name__ == "__main__":
    main()
