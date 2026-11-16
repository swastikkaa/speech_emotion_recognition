"""Index each dataset: scan data/raw/<name> and return (path, emotion, speaker) rows.

Parsing relies only on file names, so the folder layout inside data/raw/<name>
does not matter (official zips and Kaggle mirrors both work).
"""
import re

import pandas as pd

from config import (EMODB_EMOTIONS, EMOVO_EMOTIONS, RAVDESS_EMOTIONS, RAW_DIR,
                    SAVEE_EMOTIONS)


def _parse_ravdess(stem):
    # 03-01-06-01-02-01-12 -> modality-channel-emotion-intensity-statement-rep-actor
    parts = stem.split("-")
    if len(parts) != 7 or parts[0] != "03" or parts[1] != "01":
        return None  # keep audio-only speech, skip song / video files
    return RAVDESS_EMOTIONS.get(parts[2]), f"actor{parts[6]}"


def _parse_emodb(stem):
    # 03a01Fa -> speaker(2) text(3) emotion(1) version(1)
    if not re.fullmatch(r"\d{2}[ab]\d{2}[A-Z][a-z]?", stem):
        return None
    return EMODB_EMOTIONS.get(stem[5]), f"spk{stem[:2]}"


def _parse_savee(stem, parent):
    # DC_a01 (Kaggle mirror) or DC/a01 (official layout)
    m = re.fullmatch(r"(?:(DC|JE|JK|KL)_)?(sa|su|a|d|f|h|n)\d{2}", stem)
    if not m:
        return None
    speaker = m.group(1) or parent
    if speaker not in {"DC", "JE", "JK", "KL"}:
        return None
    return SAVEE_EMOTIONS[m.group(2)], speaker


def _parse_emovo(stem):
    # dis-f1-b1 -> emotion-speaker-sentence
    m = re.fullmatch(r"(dis|gio|pau|rab|sor|tri|neu)-([fm]\d)-\w+", stem)
    if not m:
        return None
    return EMOVO_EMOTIONS[m.group(1)], m.group(2)


def load_index(name):
    """Return a DataFrame with columns path, emotion, speaker for one dataset."""
    root = RAW_DIR / name
    rows, seen = [], set()
    for path in sorted(root.rglob("*.wav")):
        if name == "ravdess":
            parsed = _parse_ravdess(path.stem)
        elif name == "emodb":
            parsed = _parse_emodb(path.stem)
        elif name == "savee":
            parsed = _parse_savee(path.stem, path.parent.name)
        elif name == "emovo":
            parsed = _parse_emovo(path.stem)
        else:
            raise ValueError(f"unknown dataset: {name}")
        if not parsed or parsed[0] is None:
            continue
        key = (path.stem, parsed[1])
        if key in seen:  # some mirrors ship the same files twice
            continue
        seen.add(key)
        rows.append({"path": str(path), "emotion": parsed[0], "speaker": parsed[1]})
    return pd.DataFrame(rows, columns=["path", "emotion", "speaker"])


if __name__ == "__main__":
    from config import DATASETS
    for ds in DATASETS:
        df = load_index(ds)
        print(f"\n== {ds}: {len(df)} files, {df.speaker.nunique()} speakers ==")
        if len(df):
            print(df.emotion.value_counts().sort_index().to_string())
