"""Train and evaluate the paper's models (Sec. 4.3, 5.1) plus our improvements.

Paper protocol (tag "paper"): z-score normalisation, stratified random 70:30
train/test split, softmax cross-entropy, 100 epochs, mini-batch 128, Adam 1e-3
(optimizer not stated in the paper); test accuracy of the final network.

Options:
  --split speaker   speaker-independent evaluation: GroupKFold over speakers, so
                    no speaker appears in both train and test (the paper claims
                    speaker independence but uses a random split). "seed" = fold.
  --improved        15 % of the training part is held out as validation; early
                    stopping on validation loss (patience 25, best weights
                    restored, max 300 epochs); L2 1e-3; Gaussian input noise 0.1.
                    The test set is never used for any training decision.
  --augment         add white-noise copies (SNR 10-30 dB) of the *training* files
                    only, from data/features/<ds>_<n>_noisy.npz.
  --opt/--padding/--l2   ablations of settings the paper does not state.

Usage:
    python src/train.py --models m1 m2 m3 [--datasets ...] [--coeffs ...] [--seeds ...]
                        [--split random|speaker] [--improved] [--augment] --tag NAME

Outputs (results/):
    runs.csv                                     one row per run
    preds/<model>_<ds>_<n>_s<seed>[_<tag>].npz   y_true, y_pred, probs, history
"""
import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, train_test_split

import models
from config import DATASETS, FEATURE_DIR, N_COEFFS, ROOT

RESULTS = ROOT / "results"
FEATURE_OF = {"m1": "mfcc", "m2": "mfmc"}


def split_indices(d, seed, split):
    idx = np.arange(len(d["y"]))
    if split == "speaker":
        groups = d["speakers"]
        k = min(5, len(np.unique(groups)))
        folds = list(GroupKFold(n_splits=k).split(idx, d["y"], groups))
        if seed >= k:
            return None
        return folds[seed]
    return train_test_split(idx, test_size=0.3, stratify=d["y"], random_state=seed)


def load_split(ds, n, seed, split, improved, augment):
    d = np.load(FEATURE_DIR / f"{ds}_{n}.npz", allow_pickle=True)
    s = split_indices(d, seed, split)
    if s is None:
        return None
    idx_tr, idx_te = s
    idx_val = np.array([], dtype=int)
    if improved:
        idx_tr, idx_val = train_test_split(idx_tr, test_size=0.15, stratify=d["y"][idx_tr],
                                           random_state=seed)
    noisy = np.load(FEATURE_DIR / f"{ds}_{n}_noisy.npz") if augment else None

    y = d["y"]
    ytr = y[idx_tr]
    if augment:
        ytr = np.concatenate([ytr, y[idx_tr]])
    feats = {}
    for k in ("mfcc", "mfmc"):
        X = d[k]
        mu, sd = X[idx_tr].mean(0), X[idx_tr].std(0) + 1e-8   # fit on clean train only
        z = lambda A: ((A - mu) / sd)[..., None].astype(np.float32)
        Xtr = z(X[idx_tr])
        if augment:
            Xtr = np.concatenate([Xtr, z(noisy[k][idx_tr])])
        feats[k] = (Xtr, z(X[idx_val]), z(X[idx_te]))
    return feats, ytr, y[idx_val], y[idx_te], list(d["classes"])


def make_optimizer(name):
    if name == "sgdm":   # MATLAB trainingOptions default: SGDM, lr 0.01, momentum 0.9
        return tf.keras.optimizers.SGD(0.01, momentum=0.9)
    return tf.keras.optimizers.Adam(1e-3)


def run(model_key, ds, n, seed, a):
    tf.keras.utils.set_random_seed(seed)
    data = load_split(ds, n, seed, a.split, a.improved, a.augment)
    if data is None:
        return None
    feats, ytr, yval, yte, classes = data
    n_feat, n_cls = feats["mfcc"][0].shape[1], len(classes)
    if model_key == "m3":
        model = models.build_concat(n_feat, n_cls)
        pick = lambda i: {"mfcc": feats["mfcc"][i], "mfmc": feats["mfmc"][i]}
    else:
        model = models.build_single(n_feat, n_cls, name=model_key)
        pick = lambda i: feats[FEATURE_OF[model_key]][i]
    xtr, xval, xte = pick(0), pick(1), pick(2)
    model.compile(optimizer=make_optimizer(a.opt),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    if a.improved:
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25,
                                               restore_best_weights=True)]
        hist = model.fit(xtr, ytr, validation_data=(xval, yval), epochs=300,
                         batch_size=a.batch, shuffle=True, verbose=0, callbacks=cb)
    else:
        # paper protocol: fixed epochs; the test set is only *logged* for the curves
        hist = model.fit(xtr, ytr, validation_data=(xte, yte), epochs=a.epochs,
                         batch_size=a.batch, shuffle=True, verbose=0)
    probs = model.predict(xte, verbose=0)
    pred = probs.argmax(1)

    out = RESULTS / "preds"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.tag == "paper" else f"_{a.tag}"
    np.savez_compressed(out / f"{model_key}_{ds}_{n}_s{seed}{suffix}.npz", y_true=yte, y_pred=pred,
                        probs=probs, classes=np.array(classes),
                        **{f"hist_{k}": np.array(v) for k, v in hist.history.items()})
    h = hist.history
    return {"tag": a.tag, "model": model_key, "dataset": ds, "n": n, "seed": seed,
            "acc": 100 * accuracy_score(yte, pred),
            "macro_f1": 100 * f1_score(yte, pred, average="macro"),
            "train_acc": 100 * h["accuracy"][-1],
            "best_val_acc": 100 * max(h["val_accuracy"]),
            "epochs": len(h["loss"]),
            "params": model.count_params()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["m1", "m2"], choices=["m1", "m2", "m3"])
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--coeffs", nargs="+", type=int, default=N_COEFFS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgdm"])
    ap.add_argument("--padding", default="valid", choices=["valid", "same"])
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--split", default="random", choices=["random", "speaker"])
    ap.add_argument("--improved", action="store_true")
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--tag", default="paper", help="label for this configuration in runs.csv")
    a = ap.parse_args()

    models.PADDING, models.L2 = a.padding, a.l2
    if a.improved:
        models.L2 = a.l2 or 1e-3
        models.INPUT_NOISE = 0.1

    RESULTS.mkdir(exist_ok=True)
    csv = RESULTS / "runs.csv"
    done = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if len(done) and "tag" not in done:
        done.insert(0, "tag", "paper")
    for m in a.models:
        for ds in a.datasets:
            for n in a.coeffs:
                for s in a.seeds:
                    if len(done) and ((done.tag == a.tag) & (done.model == m) &
                                      (done.dataset == ds) & (done.n == n) &
                                      (done.seed == s)).any():
                        continue  # resume support
                    t = time.time()
                    row = run(m, ds, n, s, a)
                    if row is None:
                        continue  # fewer speaker folds than seeds
                    done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
                    done.to_csv(csv, index=False)
                    print(f"[{a.tag}] {m} {ds:8s} n={n:2d} seed={s}  acc={row['acc']:.1f}  "
                          f"f1={row['macro_f1']:.1f}  train={row['train_acc']:.1f}  "
                          f"ep={row['epochs']}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
