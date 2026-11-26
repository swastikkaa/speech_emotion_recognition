"""Day 4 summary: paper vs our reproduction vs improvements vs speaker-independent (n = 30).

  results/final_table.csv
  results/figures/final_comparison.png

Usage:  python src/final_report.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATASETS, ROOT
from summarize import MODEL_IDX, PAPER

RES = ROOT / "results"
N = 30
# (label, tag, split description)
CONFIGS = [
    ("Ours: paper protocol", "paper"),
    ("Ours: improved", "improved"),
    ("Ours: improved + noise aug.", "improved_aug"),
    ("Speaker-indep.: paper protocol", "spk_paper"),
    ("Speaker-indep.: improved + aug.", "spk_improved_aug"),
]
MODELS = ["m1", "m2", "m3", "svm_both"]
MODEL_NAMES = {"m1": "M1 MFCC-CNN", "m2": "M2 MFMC-CNN", "m3": "M3 Concat",
               "svm_both": "SVM (MFCC+MFMC)"}


def main():
    runs = pd.read_csv(RES / "runs.csv")
    runs = runs[runs.n == N]
    g = runs.groupby(["tag", "model", "dataset"]).acc.agg(["mean", "std", "count"])

    rows = []
    for ds in DATASETS:
        for m in MODELS:
            row = {"dataset": ds, "model": MODEL_NAMES[m],
                   "Paper (Table 16)": PAPER[(ds, N)][MODEL_IDX[m]] if m in MODEL_IDX else np.nan}
            for label, tag in CONFIGS:
                if (tag, m, ds) in g.index:
                    r = g.loc[(tag, m, ds)]
                    row[label] = f"{r['mean']:.1f} ± {r['std']:.1f}"
                else:
                    row[label] = ""
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(RES / "final_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False))

    # headline figure: Model 3 (and SVM) across configurations
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    bars = [("Paper", None)] + CONFIGS
    colors = ["black", "#1f77b4", "#2ca02c", "#17becf", "#d62728", "#ff7f0e"]
    for ax, ds in zip(axes, DATASETS):
        x = np.arange(len(bars))
        vals, errs = [], []
        for label, tag in bars:
            if tag is None:
                vals.append(PAPER[(ds, N)][2]); errs.append(0)
            elif (tag, "m3", ds) in g.index:
                vals.append(g.loc[(tag, "m3", ds)]["mean"]); errs.append(g.loc[(tag, "m3", ds)]["std"])
            else:
                vals.append(np.nan); errs.append(0)
        ax.bar(x, vals, yerr=errs, capsize=3, color=colors)
        for xi, v in zip(x, vals):
            if not np.isnan(v):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=9)
        for tag, style in (("paper", "--"), ("spk_paper", ":")):
            if (tag, "svm_both", ds) in g.index:
                ax.axhline(g.loc[(tag, "svm_both", ds)]["mean"], ls=style, color="grey",
                           label=f"SVM ({'random' if tag == 'paper' else 'speaker-indep.'})")
        ax.set_xticks(x, [b[0] for b in bars], rotation=35, ha="right", fontsize=8)
        ax.set_title(f"{ds.upper()}: Model 3, n={N}")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("test accuracy % (mean ± std)")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "final_comparison.png", dpi=130)
    print("wrote results/final_table.csv and results/figures/final_comparison.png")


if __name__ == "__main__":
    main()
