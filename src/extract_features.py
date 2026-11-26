"""Extract MFCC and MFMC statistical feature vectors for every dataset and coefficient count.

Writes data/features/<dataset>_<n>.npz containing
    mfcc, mfmc : (N, 12*n) feature vectors (144 / 288 / 360) - the 1D-CNN input
    y        : (N,) integer labels (alphabetical label order, as in Sec. 4.3)
    classes  : label names (index = label)
    speakers : (N,) speaker ids      paths : source files

Usage:  python src/extract_features.py [dataset ...] [--noisy]
        --noisy writes <dataset>_<n>_noisy.npz from white-noise-corrupted audio
        (SNR 10-30 dB, same file order), used only as extra training data.
"""
import sys

import numpy as np
from tqdm import tqdm

from config import DATASETS, FEATURE_DIR, N_COEFFS
from datasets import load_index
from features import functionals, load, mfcc, mfmc


def add_white_noise(signal, rng, snr_db_range=(10, 30)):
    """White-noise augmentation (as in the authors' Automatika 2024 follow-up)."""
    snr = rng.uniform(*snr_db_range)
    p_signal = np.mean(signal ** 2) + 1e-12
    noise = rng.standard_normal(len(signal)) * np.sqrt(p_signal / 10 ** (snr / 10))
    return (signal + noise).astype(np.float32)


def extract_dataset(name, noisy=False):
    df = load_index(name)
    if df.empty:
        print(f"[{name}] no audio found in data/raw/{name} - skipped")
        return
    classes = sorted(df.emotion.unique())
    y = df.emotion.map({c: i for i, c in enumerate(classes)}).to_numpy()

    feats = {n: {"mfcc": [], "mfmc": []} for n in N_COEFFS}
    rates = set()
    rng = np.random.default_rng(1234)
    for path in tqdm(df.path, desc=name, mininterval=5):
        signal, sr = load(path)
        if noisy:
            signal = add_white_noise(signal, rng)
        rates.add(sr)
        for n in N_COEFFS:
            feats[n]["mfcc"].append(functionals(mfcc(signal, sr, n)))
            feats[n]["mfmc"].append(functionals(mfmc(signal, sr, n)))

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    for n in N_COEFFS:
        out = FEATURE_DIR / f"{name}_{n}{'_noisy' if noisy else ''}.npz"
        np.savez_compressed(
            out, y=y, classes=np.array(classes),
            speakers=df.speaker.to_numpy(), paths=df.path.to_numpy(),
            mfcc=np.stack(feats[n]["mfcc"]), mfmc=np.stack(feats[n]["mfmc"]))
        print(f"[{name}] n={n}: {len(y)} x {12 * n} features, {len(classes)} classes, "
              f"sr={sorted(rates)} -> {out.name}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--noisy"]
    for ds in args or DATASETS:
        extract_dataset(ds, noisy="--noisy" in sys.argv)
