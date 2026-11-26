"""Classical baseline: RBF-SVM on the same feature vectors, same splits as train.py.

Ancilin & Milton (2021), who introduced MFMC, used an SVM; this gives a reference point
for what the features alone can achieve.

Usage:  python src/baselines.py [--split random|speaker] [--coeffs 30]
Rows are appended to results/runs.csv with model = svm_mfcc / svm_mfmc / svm_both.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DATASETS, FEATURE_DIR, ROOT
from train import split_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="random", choices=["random", "speaker"])
    ap.add_argument("--coeffs", nargs="+", type=int, default=[30])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    tag = "paper" if a.split == "random" else "spk_paper"

    rows = []
    for ds in DATASETS:
        for n in a.coeffs:
            d = np.load(FEATURE_DIR / f"{ds}_{n}.npz", allow_pickle=True)
            feats = {"svm_mfcc": d["mfcc"], "svm_mfmc": d["mfmc"],
                     "svm_both": np.hstack([d["mfcc"], d["mfmc"]])}
            for s in a.seeds:
                sp = split_indices(d, s, a.split)
                if sp is None:
                    continue
                tr, te = sp
                for name, X in feats.items():
                    clf = make_pipeline(StandardScaler(), SVC(C=10)).fit(X[tr], d["y"][tr])
                    p = clf.predict(X[te])
                    rows.append({"tag": tag, "model": name, "dataset": ds, "n": n, "seed": s,
                                 "acc": 100 * accuracy_score(d["y"][te], p),
                                 "macro_f1": 100 * f1_score(d["y"][te], p, average="macro"),
                                 "train_acc": 100 * clf.score(X[tr], d["y"][tr])})
            print(ds, n, "done")

    csv = ROOT / "results" / "runs.csv"
    runs = pd.read_csv(csv)
    runs = runs[~((runs.tag == tag) & runs.model.str.startswith("svm"))]
    pd.concat([runs, pd.DataFrame(rows)], ignore_index=True).to_csv(csv, index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["dataset", "model"]).acc.agg(["mean", "std"]).round(1).unstack("model"))


if __name__ == "__main__":
    main()
