"""CheXpert label-sensitivity variants (SAP A.3, S1-S3):  python -m pytest tests -q"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cxrrel.analyze import evaluate_variant
from cxrrel.data import (build_chexpert, build_chexpert_labelvar, chexpert_endpoint,
                         chexpert_variant)

VARIANTS = {"S1": {"columns": ["Pneumonia"], "uncertain": "ignore"},
            "S2": {"columns": ["Pneumonia", "Consolidation"], "uncertain": "ones"},
            "S3": {"columns": ["Pneumonia"], "uncertain": "ones"}}


@pytest.fixture()
def cfg(tmp_path):
    rows = []
    # (patient, study, view, Pneumonia, Consolidation)
    spec = [
        (1, 1, "Frontal", 1, np.nan),     # positive
        (2, 1, "Frontal", -1, np.nan),    # first study uncertain-only (P)
        (2, 2, "Frontal", 0, 0),          #   second study negative
        (3, 1, "Frontal", np.nan, 1),     # positive only through Consolidation
        (4, 1, "Lateral", 1, 1),          # lateral: never used
        (4, 2, "Frontal", 0, -1),         # uncertain only through Consolidation
        (4, 3, "Frontal", 0, 0),
        (5, 1, "Frontal", 0, 0),          # negative
        (6, 1, "Frontal", -1, 1),         # Consolidation positive wins over uncertainty
    ]
    for pid, st, view, pn, co in spec:
        rows.append({"Path": f"CheXpert-v1.0-small/train/patient{pid:05d}/study{st}/view1_{view.lower()}.jpg",
                     "Sex": "Female" if pid % 2 else "Male", "Age": 40 + pid,
                     "Frontal/Lateral": view, "AP/PA": "AP",
                     "Pneumonia": pn, "Consolidation": co})
    root = tmp_path / "CheXpert-v1.0-small"
    root.mkdir()
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
    return {"sites": {"chexpert": {"root": str(root), "csvs": ["train.csv"], "frontal_only": True}},
            "endpoint": {"chexpert_positive_columns": ["Pneumonia", "Consolidation"],
                         "chexpert_uncertain": "ignore"},
            "external_one_image_per_patient": True,
            "analysis": {"label_variants": {"chexpert": VARIANTS}}}


def _old_primary(cfg):
    """Verbatim logic of the previous version (JIIM): filter, then first per patient."""
    sc, ep = cfg["sites"]["chexpert"], cfg["endpoint"]
    df = pd.read_csv(Path(sc["root"]) / "train.csv")
    df = df[df["Frontal/Lateral"] == "Frontal"]
    vals = df[ep["chexpert_positive_columns"]].astype(float)
    pos = (vals == 1).any(axis=1)
    unc = (vals == -1).any(axis=1) & ~pos
    df, pos = df[~unc], pos[~unc]
    out = pd.DataFrame({"uid": ["chexpert:" + p for p in df["Path"]], "label": pos.astype(int).values,
                        "patient_id": ["chexpert:" + re.search(r"patient(\d+)", p).group(1) for p in df["Path"]]})
    return out.drop_duplicates("patient_id", keep="first")


def _lab(df):
    return dict(zip(df["uid"].str.extract(r"(patient\d+/study\d+)")[0], df["label"]))


def test_primary_cohort_unchanged(cfg):
    new = build_chexpert(cfg).drop_duplicates("patient_id", keep="first")
    old = _old_primary(cfg)
    assert list(new["uid"]) == list(old["uid"])
    assert list(new["label"]) == list(old["label"])


def test_endpoint_policies(cfg):
    p = cfg["sites"]["chexpert"]
    frame = pd.read_csv(Path(p["root"]) / "train.csv")
    frame = frame[frame["Frontal/Lateral"] == "Frontal"]
    k, y = chexpert_endpoint(frame, ["Pneumonia"], "ignore")
    assert len(k) == len(frame) - 2                       # patient2/study1 and patient6 are P-uncertain only
    k, y = chexpert_endpoint(frame, ["Pneumonia"], "ones")
    assert len(k) == len(frame) and y.sum() == 3          # patient1 + patient2/s1 + patient6
    k, y = chexpert_endpoint(frame, ["Pneumonia"], "zeros")
    assert y.sum() == 1
    with pytest.raises(ValueError):
        chexpert_endpoint(frame, ["Pneumonia"], "maybe")


def test_variants_pick_the_right_image_and_label(cfg):
    prim = _lab(chexpert_variant(cfg, ["Pneumonia", "Consolidation"], "ignore"))
    assert prim == {"patient00001/study1": 1, "patient00002/study2": 0, "patient00003/study1": 1,
                    "patient00004/study3": 0, "patient00005/study1": 0, "patient00006/study1": 1}
    s1 = _lab(chexpert_variant(cfg, ["Pneumonia"], "ignore"))
    assert s1["patient00003/study1"] == 0                  # Consolidation no longer counts
    assert "patient00006/study1" not in s1                 # P uncertain only -> excluded
    assert s1["patient00004/study2"] == 0                  # C uncertainty irrelevant in S1
    s2 = _lab(chexpert_variant(cfg, ["Pneumonia", "Consolidation"], "ones"))
    assert s2["patient00002/study1"] == 1 and s2["patient00004/study2"] == 1
    s3 = _lab(chexpert_variant(cfg, ["Pneumonia"], "ones"))
    assert s3["patient00006/study1"] == 1 and s3["patient00003/study1"] == 0


def test_labelvar_is_exactly_the_missing_images(cfg):
    prim = set(build_chexpert(cfg)["uid"])
    extra = build_chexpert_labelvar(cfg)
    assert set(extra["uid"]).isdisjoint(prim)
    assert (extra["label"] == -1).all() and (extra["site"] == "chexpert_labelvar").all()
    union = prim | set(extra["uid"])
    for spec in VARIANTS.values():
        assert set(chexpert_variant(cfg, spec["columns"], spec["uncertain"])["uid"]) <= union
    assert any("patient00002/study1" in u for u in extra["uid"])    # needed by U-Ones only


def test_evaluate_variant_counts():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.2).astype(int)
    lg = rng.normal(0, 1, 500) + 1.5 * y
    r = evaluate_variant(y, lg, T=1.0, thr=0.5, q=0.8, q0=0.8, q1=0.8, ece_bins=15)
    assert r["n"] == 500 and r["tp"] + r["fn"] == y.sum() and r["n_pos"] == y.sum()
    assert r["marginal"]["coverage_pos"] == r["class_conditional"]["coverage_pos"]   # same q
