"""Central configuration: paths, feature parameters, dataset label maps.

Settings follow the paper (Mary Little Flower & Jaya, BSPC 93, 2024, 106201):
  - native sampling rates, no harmonisation across corpora      (Sec. 3.1)
  - 20 ms Hamming frames with 50 % overlap                      (Algorithm 1)
  - 12, 24, 30 coefficients x 12 statistics = 144/288/360 inputs (Sec. 4.1)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
FEATURE_DIR = ROOT / "data" / "features"

DATASETS = ["emodb", "emovo", "savee", "ravdess"]
N_COEFFS = [12, 24, 30]

# --- framing (Algorithm 1) ---
FRAME_SEC = 0.020        # 20 ms frames
OVERLAP = 0.5            # 50 % overlap -> 10 ms hop
N_MELS_MFCC = 40         # mel filters before the MFCC DCT (not stated; common default)

# 12 statistical functionals per coefficient (paper names mean, std, variance "etc.";
# the remaining nine are our choice and are documented in the README)
STATS = ["mean", "std", "var", "min", "max", "range", "median",
         "skew", "kurtosis", "q25", "q75", "iqr"]

# --- label maps (code in filename -> emotion name) ---
RAVDESS_EMOTIONS = {
    "01": "neutral", "02": "calm", "03": "happiness", "04": "sadness",
    "05": "anger", "06": "fear", "07": "disgust", "08": "surprise",
}
EMODB_EMOTIONS = {
    "W": "anger", "L": "boredom", "E": "disgust", "A": "fear",
    "F": "happiness", "T": "sadness", "N": "neutral",
}
SAVEE_EMOTIONS = {
    "a": "anger", "d": "disgust", "f": "fear", "h": "happiness",
    "n": "neutral", "sa": "sadness", "su": "surprise",
}
EMOVO_EMOTIONS = {
    "dis": "disgust", "gio": "happiness", "pau": "fear", "rab": "anger",
    "sor": "surprise", "tri": "sadness", "neu": "neutral",
}
