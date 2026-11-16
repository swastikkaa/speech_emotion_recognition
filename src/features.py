"""MFCC / MFMC extraction as described in Sections 3.2-3.3 of the paper.

MFCC (Fig. 1): frame/Hamming -> |FFT|^2 -> mel filter bank -> log -> DCT -> first n
MFMC (Fig. 2, Algorithm 1): frame/Hamming -> |FFT| -> mel filter bank (n bands) -> log
     i.e. magnitude instead of power, and no DCT, so #coefficients = #mel bands.

Each frame-level matrix is then summarised by 12 statistical functionals per
coefficient (Sec. 4.1), giving a 12*n vector: 144, 288 or 360 values.
"""
import librosa
import numpy as np
from scipy.stats import kurtosis, skew

from config import FRAME_SEC, N_MELS_MFCC, OVERLAP

_EPS = 1e-10


def load(path):
    """Load at the native sampling rate (the paper does no harmonisation)."""
    y, sr = librosa.load(path, sr=None, mono=True)
    return y, sr


def _magnitude(y, sr):
    win = int(round(FRAME_SEC * sr))
    hop = int(round(win * (1 - OVERLAP)))
    n_fft = 1 << (win - 1).bit_length()          # next power of two
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    return np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win,
                               window="hamming", center=False)), n_fft


def mfcc(y, sr, n_coeff):
    """Frame-level MFCC, shape (frames, n_coeff)."""
    mag, n_fft = _magnitude(y, sr)
    fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=N_MELS_MFCC)
    log_mel = np.log(fb @ mag ** 2 + _EPS)
    return librosa.feature.mfcc(S=log_mel, n_mfcc=n_coeff).T


def mfmc(y, sr, n_coeff):
    """Frame-level MFMC, shape (frames, n_coeff)."""
    mag, n_fft = _magnitude(y, sr)
    fb = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_coeff)
    return np.log(fb @ mag + _EPS).T


def functionals(frames):
    """12 statistics per coefficient, laid out stat-major: [mean_1..mean_n, std_1..std_n, ...]."""
    q25, med, q75 = np.percentile(frames, [25, 50, 75], axis=0)
    mn, mx = frames.min(axis=0), frames.max(axis=0)
    std = frames.std(axis=0)
    stats = [frames.mean(axis=0), std, std ** 2, mn, mx, mx - mn, med,
             np.nan_to_num(skew(frames, axis=0)),
             np.nan_to_num(kurtosis(frames, axis=0)),
             q25, q75, q75 - q25]
    return np.concatenate(stats).astype(np.float32)
