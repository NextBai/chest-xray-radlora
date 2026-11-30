"""Label loading, multi-hot encoding, patient-level split (anti-leakage).

NIH official split (train_val_list.txt / test_list.txt) is filename-based and
NOT guaranteed patient-disjoint — patient overlap between train and test is a
known concern. We verify disjointness and re-split train_val by Patient ID.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ENTRY_CSV, TRAIN_VAL_LIST, TEST_LIST,
    CLASSES_14, CLASS_TO_IDX, NUM_CLASSES,
    IMAGE_INDEX, DATA_ROOT, PATIENT_VAL_SIZE, SEED,
)

_COL_RENAME = {
    "Image Index": "image",
    "Finding Labels": "labels",
    "Follow-up #": "fup",
    "Patient ID": "pid",
    "Patient Age": "age",
    "Patient Gender": "sex",
    "View Position": "view",
}


def load_entries(csv_path: Path = ENTRY_CSV) -> pd.DataFrame:
    """Load master label CSV. One row per image (112,120 rows + header)."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns=_COL_RENAME)
    df = df.dropna(subset=["image", "labels", "pid"])
    df["pid"] = df["pid"].astype(int)
    return df


def multihot(labels_str: str) -> np.ndarray:
    """'|'-separated labels -> 14-d multi-hot float32. 'No Finding' -> zeros."""
    vec = np.zeros(NUM_CLASSES, dtype=np.float32)
    if labels_str == "No Finding":
        return vec
    for f in labels_str.split("|"):
        idx = CLASS_TO_IDX.get(f)
        if idx is not None:
            vec[idx] = 1.0
    return vec


def load_split_set(list_path: Path) -> set[str]:
    with open(list_path) as f:
        return {line.strip() for line in f if line.strip()}


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Tag each row with official split: 'trainval' / 'test' / 'ignore'."""
    tv = load_split_set(TRAIN_VAL_LIST)
    te = load_split_set(TEST_LIST)
    df = df.copy()
    df["split"] = "ignore"
    df.loc[df["image"].isin(tv), "split"] = "trainval"
    df.loc[df["image"].isin(te), "split"] = "test"
    return df


def check_patient_leakage(df: pd.DataFrame) -> dict:
    """Report patient overlap between official trainval and test splits."""
    tv = df[df["split"] == "trainval"]
    te = df[df["split"] == "test"]
    tv_pid = set(tv["pid"])
    te_pid = set(te["pid"])
    overlap = tv_pid & te_pid
    return {
        "trainval_patients": len(tv_pid),
        "test_patients": len(te_pid),
        "overlapping_patients": len(overlap),
        "patient_disjoint": len(overlap) == 0,
    }


def patient_disjoint_train_val(df: pd.DataFrame,
                               val_size: float = PATIENT_VAL_SIZE,
                               seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split official trainval into train/val by Patient ID (no leakage)."""
    tv = df[df["split"] == "trainval"].reset_index(drop=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(tv, groups=tv["pid"]))
    train = tv.iloc[tr_idx].reset_index(drop=True)
    val = tv.iloc[va_idx].reset_index(drop=True)
    return train, val


def build_image_index(rebuild: bool = False) -> dict[str, str]:
    """Map every PNG filename -> absolute path.

    Images are spread across images_001..012/images/. The folder is not
    derivable from the filename, so we scan once and cache to disk.
    """
    IMAGE_INDEX.parent.mkdir(parents=True, exist_ok=True)
    if IMAGE_INDEX.exists() and not rebuild:
        with open(IMAGE_INDEX, "rb") as f:
            return pickle.load(f)

    index: dict[str, str] = {}
    for img_dir in sorted(DATA_ROOT.glob("images_*/images")):
        for p in img_dir.glob("*.png"):
            index[p.name] = str(p)
    with open(IMAGE_INDEX, "wb") as f:
        pickle.dump(index, f)
    return index


def class_counts(df: pd.DataFrame) -> pd.Series:
    """Per-class image counts across the 14 pathology classes."""
    counts = {c: 0 for c in CLASSES_14}
    for lbl in df["labels"]:
        if lbl == "No Finding":
            continue
        for f in lbl.split("|"):
            if f in counts:
                counts[f] += 1
    return pd.Series(counts, name="count").sort_values(ascending=False)
