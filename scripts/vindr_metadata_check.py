"""Missing-demographics audit of VinDr-CXR (Kaggle VinBigData), run BEFORE any
prediction (SAP v1.0, section A.10). Reads DICOM headers only (no pixels) and,
if train.csv is present, the radiologist labels to count endpoint positives
per sex x age subgroup. No model output is used.

    python vindr_metadata_check.py --root /kaggle/input/vinbigdata-chest-xray-abnormalities-detection \
                                   --out vindr_metadata.json

Rules (SAP A.10):
  age  : PatientAge 'nnnY' -> int; missing if absent, unparsable, unit != Y, 0 or > 100
  sex  : PatientSex in {M, F}; anything else -> missing
  m    : share of images lacking a valid sex OR a valid age
  decision : m <= 10% -> complete-case subgroups (primary)
             10% < m <= 50% -> complete-case subgroups (secondary) + selection check
             m > 50% or any subgroup with < 30 positives -> no VinDr subgroup analysis
Endpoint (SAP A.2): positive if >= 2 of 3 radiologists mark Consolidation OR Lung Opacity.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

AGE_BINS = [(0, 40, "<40"), (40, 60, "40-59"), (60, 200, ">=60")]
POS_CLASSES = {"consolidation", "lung opacity"}
MIN_READERS = 2


def parse_age(v) -> int | None:
    if v is None:
        return None
    s = str(v).strip().upper()
    m = re.fullmatch(r"0*(\d{1,3})([YMWD]?)", s)
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2) or "Y"
    if unit != "Y" or n == 0 or n > 100:
        return None
    return n


def parse_sex(v) -> str | None:
    s = str(v).strip().upper() if v is not None else ""
    return s if s in ("M", "F") else None


def age_group(a: int | None) -> str | None:
    if a is None:
        return None
    for lo, hi, lab in AGE_BINS:
        if lo <= a < hi:
            return lab
    return None


def endpoint_labels(csv_path: Path) -> dict[str, int]:
    import pandas as pd
    df = pd.read_csv(csv_path)
    df["pos"] = df["class_name"].str.strip().str.lower().isin(POS_CLASSES)
    readers = df[df["pos"]].groupby("image_id")["rad_id"].nunique()
    ids = df["image_id"].unique()
    return {i: int(readers.get(i, 0) >= MIN_READERS) for i in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--subset", default="train")
    ap.add_argument("--out", default="vindr_metadata.json")
    a = ap.parse_args()
    import pydicom

    root = Path(a.root)
    files = sorted([*(root / a.subset).rglob("*.dicom"), *(root / a.subset).rglob("*.dcm")])
    if not files:
        raise SystemExit(f"no DICOM found under {root / a.subset}")
    labels = endpoint_labels(root / f"{a.subset}.csv") if (root / f"{a.subset}.csv").exists() else None

    raw_sex, raw_age_unit, view = Counter(), Counter(), Counter()
    n_sex_miss = n_age_miss = n_any_miss = 0
    groups, groups_pos = Counter(), Counter()
    unreadable = 0
    for f in files:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            unreadable += 1
            continue
        sv, av = ds.get("PatientSex", None), ds.get("PatientAge", None)
        raw_sex[str(sv).strip() if sv not in (None, "") else "<absent>"] += 1
        raw_age_unit[(str(av).strip()[-1:] if av not in (None, "") else "<absent>")] += 1
        view[str(ds.get("ViewPosition", "<absent>")).strip() or "<empty>"] += 1
        sex, age = parse_sex(sv), parse_age(av)
        n_sex_miss += sex is None
        n_age_miss += age is None
        if sex is None or age is None:
            n_any_miss += 1
            continue
        g = f"{sex}|{age_group(age)}"
        groups[g] += 1
        if labels is not None:
            groups_pos[g] += labels.get(f.stem, 0)

    n = len(files) - unreadable
    m = n_any_miss / n if n else float("nan")
    all_groups = [f"{sx}|{lab}" for sx in ("F", "M") for _, _, lab in AGE_BINS]
    for g in all_groups:            # empty subgroups count as 0 images / 0 positives
        groups.setdefault(g, 0)
        if labels is not None:
            groups_pos.setdefault(g, 0)
    min_pos = min(groups_pos[g] for g in all_groups) if labels is not None else None
    if m > 0.50 or (min_pos is not None and min_pos < 30):
        decision = "no VinDr subgroup analysis (m > 50% or a subgroup has < 30 positives)"
    elif m > 0.10:
        decision = "complete-case subgroups, SECONDARY, + selection-bias check"
    else:
        decision = "complete-case subgroups, primary"
    out = dict(
        n_files=len(files), n_unreadable=unreadable, n_read=n,
        missing_sex=n_sex_miss, missing_age=n_age_miss, missing_sex_or_age=n_any_miss,
        m=m, decision=decision,
        raw_sex_values=dict(raw_sex), raw_age_last_char=dict(raw_age_unit), view_position=dict(view),
        complete_case_subgroups=dict(sorted(groups.items())),
        endpoint_positives_total=(int(sum(labels.values())) if labels is not None else None),
        endpoint_n_images=(len(labels) if labels is not None else None),
        complete_case_subgroup_positives=(dict(sorted(groups_pos.items())) if labels is not None else None),
    )
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nm = {100 * m:.1f}% of {n} images lack a valid sex or age  ->  {decision}")


if __name__ == "__main__":
    main()
