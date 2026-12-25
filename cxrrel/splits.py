"""Patient-level, label-stratified split of the development site."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import out_path


def patient_split(df: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Assign each image to train/val/cal/test such that no patient
    appears in two partitions. Stratified on the patient-level label."""
    rng = np.random.default_rng(seed)
    pat = df.groupby("patient_id")["label"].max()
    names = list(fractions.keys())
    probs = np.array([fractions[n] for n in names], dtype=float)
    probs = probs / probs.sum()
    assign = {}
    for y in (0, 1):
        ids = pat[pat == y].index.to_numpy().copy()
        rng.shuffle(ids)
        cuts = np.round(np.cumsum(probs) * len(ids)).astype(int)
        start = 0
        for name, end in zip(names, cuts):
            for pid in ids[start:end]:
                assign[pid] = name
            start = end
    return df["patient_id"].map(assign)


def get_split(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Load the fixed split if it exists, else create and save it."""
    p = out_path(cfg, "splits", f"{cfg['train_site']}_split.csv")
    if p.exists():
        s = pd.read_csv(p)
        df = df.merge(s, on="uid", how="inner")
    else:
        df = df.copy()
        df["split"] = patient_split(df, cfg["split"]["fractions"],
                                    cfg["split"]["seed"])
        df[["uid", "split"]].to_csv(p, index=False)
    # sanity: no patient leakage
    n_parts = df.groupby("patient_id")["split"].nunique()
    assert (n_parts == 1).all(), "patient leakage across splits"
    return df
