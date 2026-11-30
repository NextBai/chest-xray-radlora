"""Load cached Rad-DINO embeddings and align with patient IDs / splits.

The cached npz (embeddings/labels/names/classes) is the single input to all
validation — no image is re-read, no backbone re-run. Patient IDs are re-joined
from Data_Entry_2017.csv so trainval can be re-split by Patient ID
(anti-leakage) using only the cached features.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config import FEATURES_DIR, PATIENT_VAL_SIZE, SEED
from data.labels import load_entries, assign_splits


def load_features(split: str) -> dict:
    """Load cached npz for a split. Embeddings upcast to float32 for compute."""
    path = FEATURES_DIR / f"{split}.npz"
    d = np.load(path, allow_pickle=True)
    return {
        "emb": d["embeddings"].astype(np.float32),
        "labels": d["labels"].astype(np.float32),
        "names": [str(s) for s in d["names"].tolist()],
        "classes": [str(c) for c in d["classes"].tolist()],
    }


def name_to_pid() -> dict[str, int]:
    """image filename -> Patient ID, from the master CSV."""
    df = assign_splits(load_entries())
    return dict(zip(df["image"].astype(str), df["pid"].astype(int)))


def split_train_val_indices(names: list[str], pids: dict[str, int],
                            val_size: float = PATIENT_VAL_SIZE,
                            seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split trainval positions (into the npz) by Patient ID -> (train_idx, val_idx).

    GroupShuffleSplit groups by Patient ID so no patient spans train and val
    (the only remaining leakage risk after the official split was verified
    patient-disjoint — see memory nih-split-patient-disjoint).
    """
    df = pd.DataFrame({"image": names})
    df["pid"] = df["image"].map(pids)
    miss = df["pid"].isna().sum()
    if miss:
        raise ValueError(f"{miss} cached names missing from CSV — cannot resolve pid")
    df["pid"] = df["pid"].astype(int)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr, va = next(gss.split(df, groups=df["pid"]))
    return tr, va
