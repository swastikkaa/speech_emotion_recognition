"""Paper-style evaluation outputs from the saved predictions in results/preds/.

  results/per_class_<model>.csv     precision / recall / F1 per emotion (Tables 2-14)
  results/figures/cm_<model>_<ds>.png        confusion matrices, n = 12/24/30 (Fig. 9)
  results/figures/roc_<model>_<ds>_30.png    one-vs-rest ROC curves (Fig. 8)
  results/figures/curves_<model>_<ds>_30.png train vs test accuracy/loss (Fig. 7)
  results/figures/accuracy_bars.png          ours vs paper, all models (Fig. 10)

Per-class tables, confusion matrices, ROC and curves use split seed 0, which was
fixed before any training (no cherry-picking). The bar chart uses the mean over
all seeds with std error bars.

Usage:  python src/evaluate.py [--tag paper] [--seed 0]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, auc, confusion_matrix,
                             precision_recall_fscore_support, roc_curve)

from config import DATASETS, N_COEFFS, ROOT
from summarize import MODEL_IDX, PAPER

RES = ROOT / "results"
FIG = RES / "figures"
NAMES = {"m1": "Model 1 (MFCC-1D-CNN)", "m2": "Model 2 (MFMC-1D-CNN)", "m3": "Model 3 (Concatenated)"}


def load(model, ds, n, seed, tag):
    suffix = "" if tag == "paper" else f"_{tag}"
    f = RES / "preds" / f"{model}_{ds}_{n}_s{seed}{suffix}.npz"
    return np.load(f, allow_pickle=True) if f.exists() else None


def per_class(model, seed, tag):
    rows = []
    for ds in DATASETS:
        for n in N_COEFFS:
            d = load(model, ds, n, seed, tag)
            if d is None:
                continue
            p, r, f, _ = precision_recall_fscore_support(d["y_true"], d["y_pred"],
                                                         labels=range(len(d["classes"])),
                                                         zero_division=0)
            for c, pc, rc, fc in zip(d["classes"], p, r, f):
                rows.append({"dataset": ds, "n": n, "emotion": c, "precision": 100 * pc,
                             "recall": 100 * rc, "f1": 100 * fc})
    if rows:
        df = pd.DataFrame(rows).pivot_table(index=["dataset", "emotion"], columns="n",
                                            values=["precision", "recall", "f1"]).round(1)
        df.to_csv(RES / f"per_class_{model}.csv")


def confusion(model, seed, tag):
    for ds in DATASETS:
        ds_preds = [(n, load(model, ds, n, seed, tag)) for n in N_COEFFS]
        ds_preds = [(n, d) for n, d in ds_preds if d is not None]
        if not ds_preds:
            continue
        fig, axes = plt.subplots(1, len(ds_preds), figsize=(6 * len(ds_preds), 5.5))
        for ax, (n, d) in zip(np.atleast_1d(axes), ds_preds):
            labels = [c[:4] for c in d["classes"]]
            cm = confusion_matrix(d["y_true"], d["y_pred"], labels=range(len(labels)))
            ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, colorbar=False, cmap="Blues")
            acc = 100 * np.trace(cm) / cm.sum()
            ax.set_title(f"{ds.upper()}  n={n}  acc={acc:.1f}%")
            ax.tick_params(axis="x", rotation=45)
        fig.suptitle(NAMES[model])
        fig.tight_layout()
        fig.savefig(FIG / f"cm_{model}_{ds}.png", dpi=120)
        plt.close(fig)


def roc_and_curves(model, seed, tag, n=30):
    for ds in DATASETS:
        d = load(model, ds, n, seed, tag)
        if d is None:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        for i, c in enumerate(d["classes"]):
            fpr, tpr, _ = roc_curve(d["y_true"] == i, d["probs"][:, i])
            ax.plot(fpr, tpr, label=f"{c} (AUC {auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title=f"ROC  {NAMES[model]}  {ds.upper()} n={n}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"roc_{model}_{ds}_{n}.png", dpi=120)
        plt.close(fig)

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(100 * d["hist_accuracy"], label="train")
        a1.plot(100 * d["hist_val_accuracy"], label="test")
        a1.set(xlabel="epoch", ylabel="accuracy %", title="Accuracy")
        a2.plot(d["hist_loss"], label="train")
        a2.plot(d["hist_val_loss"], label="test")
        a2.set(xlabel="epoch", ylabel="loss", title="Loss")
        for a in (a1, a2):
            a.legend()
            a.grid(alpha=.3)
        fig.suptitle(f"{NAMES[model]}  {ds.upper()} n={n}")
        fig.tight_layout()
        fig.savefig(FIG / f"curves_{model}_{ds}_{n}.png", dpi=120)
        plt.close(fig)


def bars(tag):
    runs = pd.read_csv(RES / "runs.csv")
    runs = runs[runs.tag == tag] if "tag" in runs else runs
    s = runs.groupby(["model", "dataset", "n"]).acc.agg(["mean", "std"]).reset_index()
    models = [m for m in ("m1", "m2", "m3") if m in set(s.model)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    w = 0.8 / len(N_COEFFS)
    for ax, ds in zip(axes, DATASETS):
        for j, n in enumerate(N_COEFFS):
            x = np.arange(len(models)) + (j - 1) * w
            sub = s[(s.dataset == ds) & (s.n == n)].set_index("model").reindex(models)
            ax.bar(x, sub["mean"], w, yerr=sub["std"], capsize=3, label=f"ours n={n}")
            ax.scatter(x, [PAPER[(ds, n)][MODEL_IDX[m]] for m in models], marker="_",
                       s=300, color="black", zorder=3, label="paper" if j == 0 else None)
        ax.set_xticks(np.arange(len(models)), [m.upper() for m in models])
        ax.set_title(ds.upper())
        ax.set_ylim(30, 100)
        ax.grid(axis="y", alpha=.3)
    axes[0].set_ylabel("test accuracy % (mean ± std over splits)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "accuracy_bars.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="paper")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for m in ("m1", "m2", "m3"):
        per_class(m, args.seed, args.tag)
        confusion(m, args.seed, args.tag)
        roc_and_curves(m, args.seed, args.tag)
    bars(args.tag)
    print("written:", sorted(p.name for p in FIG.glob("*.png"))[:5], "...",
          len(list(FIG.glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
