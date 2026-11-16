"""Extract MFCC and MFMC statistical feature vectors for every dataset and coefficient count.

Writes data/features/<dataset>_<n>.npz containing
    mfcc, mfmc : (N, 12*n) feature vectors (144 / 288 / 360) - the 1D-CNN input
    y        : (N,) integer labels (alphabetical label order, as in Sec. 4.3)
    classes  : label names (index = label)
    speakers : (N,) speaker ids      paths : source files

Usage:  python src/extract_features.py [dataset ...]
"""
import sys

import numpy as np
from tqdm import tqdm

from config import DATASETS, FEATURE_DIR, N_COEFFS
from datasets import load_index
from features import functionals, load, mfcc, mfmc


def extract_dataset(name):
    df = load_index(name)
    if df.empty:
        print(f"[{name}] no audio found in data/raw/{name} - skipped")
        return
    classes = sorted(df.emotion.unique())
    y = df.emotion.map({c: i for i, c in enumerate(classes)}).to_numpy()

    feats = {n: {"mfcc": [], "mfmc": []} for n in N_COEFFS}
    rates = set()
    for path in tqdm(df.path, desc=name, mininterval=5):
        signal, sr = load(path)
        rates.add(sr)
        for n in N_COEFFS:
            feats[n]["mfcc"].append(functionals(mfcc(signal, sr, n)))
            feats[n]["mfmc"].append(functionals(mfmc(signal, sr, n)))

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for n in N_COEFFS:
        out = FEATURE_DIR / f"{name}_{n}.npz"
        np.savez_compressed(
            out, y=y, classes=np.array(classes),
            speakers=df.speaker.to_numpy(), paths=df.path.to_numpy(),
            mfcc=np.stack(feats[n]["mfcc"]), mfmc=np.stack(feats[n]["mfmc"]))
        print(f"[{name}] n={n}: {len(y)} x {12 * n} features, {len(classes)} classes, "
              f"sr={sorted(rates)} -> {out.name}")


if __name__ == "__main__":
    for ds in sys.argv[1:] or DATASETS:
        extract_dataset(ds)
