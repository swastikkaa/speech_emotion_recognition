"""Can a common evaluation mistake explain the paper's 91-99 %?

Simulates "augment first, split later": every clip plus its white-noise copy
form one pool of 2N samples, which is then split randomly 70:30. A test clip's
noisy twin can then sit in the training set. Same model and protocol as train.py.

Usage:  python src/leakage_check.py [--seeds 0 1]
"""
import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import models
from config import DATASETS, FEATURE_DIR, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    a = ap.parse_args()
    rows = []
    for ds in DATASETS:
        d = np.load(FEATURE_DIR / f"{ds}_30.npz")
        nz = np.load(FEATURE_DIR / f"{ds}_30_noisy.npz")
        X = {k: np.concatenate([d[k], nz[k]]) for k in ("mfcc", "mfmc")}
        y = np.concatenate([d["y"], d["y"]])
        for s in a.seeds:
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=s)
            # SVM on both features
            Xb = np.hstack([X["mfcc"], X["mfmc"]])
            svm = make_pipeline(StandardScaler(), SVC(C=10)).fit(Xb[tr], y[tr])
            svm_acc = 100 * svm.score(Xb[te], y[te])
            # Model 3, paper protocol
            tf.keras.utils.set_random_seed(s)
            z = {}
            for k in ("mfcc", "mfmc"):
                mu, sd = X[k][tr].mean(0), X[k][tr].std(0) + 1e-8
                z[k] = ((X[k] - mu) / sd)[..., None].astype(np.float32)
            m = models.build_concat(z["mfcc"].shape[1], int(y.max()) + 1)
            m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
            m.fit({k: z[k][tr] for k in z}, y[tr], epochs=100, batch_size=128, verbose=0)
            m3_acc = 100 * m.evaluate({k: z[k][te] for k in z}, y[te], verbose=0)[1]
            rows.append({"dataset": ds, "seed": s, "svm_leaky": svm_acc, "m3_leaky": m3_acc})
            print(f"{ds:8s} seed={s}  SVM={svm_acc:.1f}  M3={m3_acc:.1f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "leakage_check.csv", index=False)
    print(df.groupby("dataset")[["svm_leaky", "m3_leaky"]].mean().round(1))


if __name__ == "__main__":
    main()
