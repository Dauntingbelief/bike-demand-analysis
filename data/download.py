"""Download the UCI Bike Sharing Dataset and extract hour.csv into data/raw/.

If anything goes wrong this raises an error. It never falls back to other data.
"""

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
RAW_DIR = Path(__file__).resolve().parent / "raw"


def download(force: bool = False) -> Path:
    """Return the path to hour.csv, downloading it first if it is missing."""
    target = RAW_DIR / "hour.csv"
    if target.exists() and not force:
        content = target.read_bytes()
    else:
        # requests ships its own certificate list, so HTTPS verification still works
        # on machines whose system certificate store is out of date.
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        content = archive.read("hour.csv")

    # The checksum guarantees the analysis runs on the file the report describes.
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise RuntimeError("hour.csv does not match the expected checksum")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


if __name__ == "__main__":
    print(f"Dataset ready: {download(force='--force' in sys.argv)}")
