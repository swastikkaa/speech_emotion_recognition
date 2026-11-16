"""Download and unpack the four speech-emotion datasets into data/raw/<name>.

Usage:  python src/download_data.py [dataset ...]

If a download fails, fetch the archive manually from the URL printed and unzip
it anywhere inside data/raw/<name>/ - the indexer only looks at file names.
"""
import sys
import zipfile

import requests
from tqdm import tqdm

from config import DATASETS, RAW_DIR

SOURCES = {
    "ravdess": ["https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"],
    "emodb": ["http://emodb.bilderbar.info/download/download.zip"],
    # Google Drive copy used by the Hugging Face loader confit/emovo (588 files, 48 kHz)
    "emovo": ["gdrive:1SUtaKeA-LYnKaD3qv87Y5wYgihJiNJAo"],
    # SAVEE comes from a Hugging Face parquet mirror, see fetch_savee_hf.py
    "savee": ["hf:hughlan1214/SER"],
}


def _fetch(url, dest):
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                         desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    if not zipfile.is_zipfile(dest):
        raise IOError("downloaded file is not a zip archive")


def download(name):
    target = RAW_DIR / name
    if target.exists() and any(target.rglob("*.wav")):
        print(f"[{name}] already present")
        return True
    target.mkdir(parents=True, exist_ok=True)
    archive = target / f"{name}.zip"
    for url in SOURCES[name]:
        try:
            if url.startswith("hf:"):
                import fetch_savee_hf
                fetch_savee_hf.main()
                return True
            if url.startswith("gdrive:"):
                import gdown
                gdown.download(id=url[7:], output=str(archive), quiet=False)
            else:
                _fetch(url, archive)
            with zipfile.ZipFile(archive) as z:
                z.extractall(target)
            archive.unlink()
            print(f"[{name}] ready: {sum(1 for _ in target.rglob('*.wav'))} wav files")
            return True
        except Exception as e:  # try the next mirror
            print(f"[{name}] {url} failed: {e}")
            archive.unlink(missing_ok=True)
    print(f"[{name}] could not download - get it manually from: {SOURCES[name]}")
    return False


if __name__ == "__main__":
    for ds in sys.argv[1:] or DATASETS:
        download(ds)
