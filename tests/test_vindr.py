"""VinDr-CXR endpoint, label variants and cohort builder (SAP v1.1 A.2, A.3)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cxrrel.data import (_valid_age, build_vindr, read_image, vindr_boxes,
                         vindr_endpoint, vindr_variant)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

MAIN = ["Consolidation", "Lung Opacity"]


def _ann(rows):
    return pd.DataFrame(rows, columns=["image_id", "class_name", "class_id", "rad_id",
                                       "x_min", "y_min", "x_max", "y_max"])


def _nf(iid, rad):
    return [iid, "No finding", 14, rad, None, None, None, None]


def _box(iid, cls, rad, x=10, y=20, x2=30, y2=60):
    return [iid, cls, 0, rad, x, y, x2, y2]


@pytest.fixture
def ann():
    return _ann([
        # a: 2 readers, two different positive classes -> positive
        _box("a", "Lung Opacity", "R1"), _box("a", "Consolidation", "R2"), _nf("a", "R3"),
        # b: 1 reader only -> negative (main), positive under S4 (>= 1 reader)
        _box("b", "Lung Opacity", "R1"), _nf("b", "R2"), _nf("b", "R3"),
        # c: the SAME reader draws two boxes -> one reader -> negative
        _box("c", "Consolidation", "R4"), _box("c", "lung opacity", "R4"), _nf("c", "R5"), _nf("c", "R6"),
        # d: 2 readers mark Infiltration only -> negative (main), positive under S5
        _box("d", "Infiltration", "R1"), _box("d", "Infiltration", "R2"), _nf("d", "R3"),
        # e: 3 readers, case and spaces differ -> positive
        _box("e", " lung opacity ", "R1"), _box("e", "CONSOLIDATION", "R2"), _box("e", "Lung Opacity", "R3"),
        # f: other finding only -> negative
        _box("f", "Cardiomegaly", "R1"), _box("f", "Cardiomegaly", "R2"), _nf("f", "R3"),
        # g: no finding for all -> negative
        _nf("g", "R1"), _nf("g", "R2"), _nf("g", "R3"),
    ])


def test_endpoint_two_of_three_distinct_readers(ann):
    y = vindr_endpoint(ann, MAIN, 2)
    assert y.to_dict() == {"a": 1, "b": 0, "c": 0, "d": 0, "e": 1, "f": 0, "g": 0}


def test_every_image_labelled_once(ann):
    y = vindr_endpoint(ann, MAIN, 2)
    assert sorted(y.index) == sorted(ann["image_id"].unique())
    assert set(y.unique()) <= {0, 1}


def test_variants_s4_s5(ann):
    s4 = vindr_endpoint(ann, MAIN, 1)          # >= 1 reader
    s5 = vindr_endpoint(ann, MAIN + ["Infiltration"], 2)
    assert s4.to_dict() == {"a": 1, "b": 1, "c": 1, "d": 0, "e": 1, "f": 0, "g": 0}
    assert s5.to_dict() == {"a": 1, "b": 0, "c": 0, "d": 1, "e": 1, "f": 0, "g": 0}
    # S4 is a superset of the main endpoint
    main = vindr_endpoint(ann, MAIN, 2)
    assert ((s4 - main) >= 0).all()


def test_variant_frame_uses_image_as_unit(ann):
    v = vindr_variant({}, MAIN, 2, ann=ann)
    assert list(v.columns) == ["uid", "patient_id", "label"]
    assert (v["uid"] == v["patient_id"]).all()
    assert v.set_index("uid")["label"]["vindr:a"] == 1


def test_boxes_are_xywh(ann):
    b = vindr_boxes(ann, MAIN)
    assert set(b) == {"a", "b", "c", "e"}
    assert json.loads(b["a"])[0] == [10.0, 20.0, 20.0, 40.0]
    assert len(json.loads(b["e"])) == 3


@pytest.mark.parametrize("raw,expected", [
    ("058Y", 58.0), ("58", 58.0), ("100Y", 100.0), ("000Y", np.nan), ("101Y", np.nan),
    ("006M", np.nan), ("", np.nan), (None, np.nan), ("abc", np.nan)])
def test_valid_age_rule_matches_metadata_script(raw, expected):
    from vindr_metadata_check import parse_age
    got = _valid_age(raw)
    ref = parse_age(raw)
    if np.isnan(expected):
        assert np.isnan(got) and ref is None
    else:
        assert got == expected == ref


def test_build_vindr_from_dicom(tmp_path, ann):
    from make_synthetic import write_dicom
    root = tmp_path / "vindr"
    (root / "train").mkdir(parents=True)
    ann.to_csv(root / "train.csv", index=False)
    rng = np.random.default_rng(0)
    for i, iid in enumerate(sorted(ann["image_id"].unique())):
        sex = "O" if iid == "g" else ("F" if i % 2 else "M")
        write_dicom(root / "train" / f"{iid}.dicom", rng.random((32, 32)), sex, 30 + i, "PA")
    cfg = {"sites": {"vindr": {"root": str(root), "labels_csv": "train.csv", "images_dir": "train"}},
           "endpoint": {"vindr_positive_classes": MAIN, "vindr_min_readers": 2}}
    df = build_vindr(cfg).set_index("uid")
    assert len(df) == 7 and (df["site"] == "vindr").all()
    assert df.loc["vindr:a", "label"] == 1 and df.loc["vindr:b", "label"] == 0
    assert (df.index == df["patient_id"]).all()
    assert pd.isna(df.loc["vindr:g", "sex"])               # 'O' -> missing
    assert df.loc["vindr:a", "sex"] in ("M", "F")
    assert json.loads(df.loc["vindr:a", "boxes"]) and df.loc["vindr:b", "boxes"] == "[]"
    img = read_image(df.loc["vindr:a", "image_path"])         # .dicom extension is read as DICOM
    assert img.shape == (32, 32) and 0 <= img.min() and img.max() <= 1


def test_eval_sets_has_no_labelvar_for_vindr(monkeypatch):
    import cxrrel.predict as P
    built = []
    def fake_cohort(cfg, site, rebuild=False):
        built.append(site)
        return pd.DataFrame({"uid": [f"{site}:1"], "label": [0]})
    monkeypatch.setattr(P, "build_cohort", fake_cohort)
    monkeypatch.setattr(P, "get_split", lambda cfg, df: df.assign(split="test"))
    cfg = {"train_site": "rsna", "external_sites": ["chexpert", "vindr"],
           "analysis": {"label_variants": {"chexpert": {}, "vindr": {}}}}
    sets = P.eval_sets(cfg)
    assert "vindr_labelvar" not in built and "chexpert_labelvar" in built
    assert "external_vindr" in sets and "labelvar_vindr" not in sets


def test_load_meta_has_no_labelvar_for_vindr(monkeypatch):
    import cxrrel.analyze as A
    built = []
    cols = ["uid", "site", "patient_id", "sex", "age", "age_group", "subgroup", "view"]
    def fake_cohort(cfg, site, rebuild=False):
        built.append(site)
        return pd.DataFrame([[f"{site}:1", site, "p", "F", 50, "40-59", "F|40-59", "PA"]], columns=cols)
    monkeypatch.setattr(A, "build_cohort", fake_cohort)
    monkeypatch.setattr(A, "get_split", lambda cfg, df: df)
    cfg = {"train_site": "rsna", "external_sites": ["chexpert", "vindr"],
           "analysis": {"label_variants": {"chexpert": {}, "vindr": {}}}}
    A._load_meta(cfg)
    assert "vindr_labelvar" not in built and "chexpert_labelvar" in built


def test_no_subgroup_sites_blanks_vindr_subgroups(monkeypatch):
    import cxrrel.analyze as A
    cols = ["uid", "site", "patient_id", "sex", "age", "age_group", "subgroup", "view"]
    def fake_cohort(cfg, site, rebuild=False):
        return pd.DataFrame([[f"{site}:1", site, "p", "F", 50, "40-59", "F|40-59", "PA"]], columns=cols)
    monkeypatch.setattr(A, "build_cohort", fake_cohort)
    monkeypatch.setattr(A, "get_split", lambda cfg, df: df)
    cfg = {"train_site": "rsna", "external_sites": ["chexpert", "vindr"],
           "analysis": {"label_variants": {}, "no_subgroup_sites": ["vindr"]}}
    meta = A._load_meta(cfg).set_index("site")
    assert pd.isna(meta.loc["vindr", "subgroup"]) and pd.isna(meta.loc["vindr", "age_group"])
    assert meta.loc["chexpert", "subgroup"] == "F|40-59" and meta.loc["rsna", "subgroup"] == "F|40-59"
    assert meta.loc["vindr", "sex"] == "F"            # still described, never analysed by subgroup
