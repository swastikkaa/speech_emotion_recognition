"""Compare our results with Table 16 of the paper.

Usage:  python src/summarize.py   -> prints table, writes results/summary.csv
"""
import numpy as np
import pandas as pd

from config import ROOT

# Table 16 of the paper (accuracy %, single 70:30 split)
PAPER = {
    ("emodb", 12): (80.0, 92.5, 92.5), ("emodb", 24): (86.2, 91.2, 94.4), ("emodb", 30): (88.1, 93.8, 95.6),
    ("emovo", 12): (76.7, 96.6, 94.9), ("emovo", 24): (87.5, 97.2, 97.2), ("emovo", 30): (87.5, 98.3, 99.4),
    ("savee", 12): (67.4, 81.2, 87.5), ("savee", 24): (75.0, 86.8, 91.7), ("savee", 30): (74.3, 90.3, 91.0),
    ("ravdess", 12): (91.9, 96.8, 95.6), ("ravdess", 24): (97.7, 97.2, 98.1), ("ravdess", 30): (96.3, 97.5, 97.0),
}
MODEL_IDX = {"m1": 0, "m2": 1, "m3": 2}


def main():
    runs = pd.read_csv(ROOT / "results" / "runs.csv")
    if "tag" not in runs:
        runs.insert(0, "tag", "paper")
    g = runs.groupby(["tag", "model", "dataset", "n"])
    s = g.acc.agg(["mean", "std", "max", "count"]).join(g.macro_f1.mean().rename("f1")).reset_index()
    s["paper"] = [PAPER[(d, n)][MODEL_IDX[m]] if m in MODEL_IDX else np.nan
                  for m, d, n in zip(s.model, s.dataset, s.n)]
    s = s.sort_values(["model", "dataset", "n", "tag"])
    s["gap"] = s["mean"] - s["paper"]
    s.to_csv(ROOT / "results" / "summary.csv", index=False)
    with pd.option_context("display.float_format", "{:.1f}".format, "display.width", 120):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
