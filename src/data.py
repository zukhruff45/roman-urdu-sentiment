"""Download, load and clean the UCI Roman Urdu Data Set (ID 458).

Source: Sharf, Z. (2017). Roman Urdu Data Set. UCI Machine Learning Repository.
https://doi.org/10.24432/C58325
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/458/roman+urdu+data+set.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_CSV = DATA_DIR / "roman_urdu_raw.csv"

# The raw file contains a few misspelled labels (e.g. "Neative").
LABEL_FIXES = {"neative": "negative"}
VALID_LABELS = {"positive", "negative", "neutral"}


def download(force: bool = False) -> Path:
    """Download the dataset zip from UCI and extract the CSV into data/."""
    if RAW_CSV.exists() and not force:
        return RAW_CSV
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL} ...")
    with urllib.request.urlopen(DATA_URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV found in archive: {zf.namelist()}")
        RAW_CSV.write_bytes(zf.read(csv_names[0]))
    print(f"Saved {RAW_CSV}")
    return RAW_CSV


def load(path: Path | None = None) -> pd.DataFrame:
    """Return a clean DataFrame with columns ``text`` and ``label``.

    Cleaning steps (reported in the README):
      * keep only the first two columns (text, sentiment)
      * normalise label spelling and case; drop rows with unknown labels
      * drop empty texts and exact duplicate (text, label) rows
      * drop texts that appear with conflicting labels
    """
    path = path or download()
    raw = None
    for enc in ("utf-8", "latin-1"):
        try:
            raw = pd.read_csv(path, header=None, encoding=enc, on_bad_lines="skip",
                              engine="python")
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise RuntimeError(f"Could not read {path}")

    df = raw.iloc[:, :2].copy()
    df.columns = ["text", "label"]
    n_raw = len(df)

    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower().replace(LABEL_FIXES)
    df = df[df["label"].isin(VALID_LABELS)]
    df = df[(df["text"] != "") & (df["text"].str.lower() != "nan")]
    df = df.drop_duplicates(subset=["text", "label"])

    conflicting = df.groupby("text")["label"].nunique()
    conflicting = conflicting[conflicting > 1].index
    df = df[~df["text"].isin(conflicting)].reset_index(drop=True)

    df.attrs["n_raw"] = n_raw
    df.attrs["n_conflicting_texts"] = len(conflicting)
    return df


SEED = 42
TEST_SIZE = 0.2


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed stratified 80/20 split shared by every experiment."""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=SEED,
                                   stratify=df["label"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


if __name__ == "__main__":
    data = load()
    print(f"Raw rows: {data.attrs['n_raw']}, clean rows: {len(data)}")
    print(data["label"].value_counts())
