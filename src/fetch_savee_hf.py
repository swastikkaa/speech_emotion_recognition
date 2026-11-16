"""Fetch SAVEE from the public Hugging Face mirror hughlan1214/SER (no login needed).

The mirror bundles several corpora in parquet shards. This script downloads
shards one by one, writes every SAVEE clip (DC_/JE_/JK_/KL_ names) to
data/raw/savee/ as its original WAV bytes, and stops once all 480 are found.
"""
import re

import pyarrow.parquet as pq
import requests

from config import RAW_DIR

BASE = "https://huggingface.co/datasets/hughlan1214/SER/resolve/main/data/"
N_SHARDS, EXPECTED = 9, 480
PATTERN = re.compile(r"(DC|JE|JK|KL)_(sa|su|a|d|f|h|n)\d{2}\.wav")


def main():
    out_dir = RAW_DIR / "savee"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = RAW_DIR / "_shard.parquet"
    for i in range(N_SHARDS):
        if len(list(out_dir.glob("*.wav"))) >= EXPECTED:
            break
        url = f"{BASE}train-{i:05d}-of-{N_SHARDS:05d}.parquet"
        print(f"downloading shard {i} ...")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        table = pq.read_table(tmp)
        cols = table.column_names
        audio = table.column("audio").to_pylist()
        names = table.column("filename").to_pylist() if "filename" in cols else [a.get("path") for a in audio]
        found = 0
        for name, a in zip(names, audio):
            name = (name or "").split("/")[-1]
            if PATTERN.fullmatch(name):
                (out_dir / name).write_bytes(a["bytes"])
                found += 1
        print(f"shard {i}: {found} SAVEE files")
        tmp.unlink()
    print(f"total SAVEE files: {len(list(out_dir.glob('*.wav')))} / {EXPECTED}")


if __name__ == "__main__":
    main()
