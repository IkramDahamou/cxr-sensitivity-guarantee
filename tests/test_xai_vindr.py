"""Pointing Game on VinDr-CXR positives (supplement)."""
import json

import numpy as np
import pandas as pd
import torch

import cxrrel.xai as X


def _rows():
    # 1000 x 1000 originals, cached at 100 px: boxes are scaled by 0.1
    return pd.DataFrame({
        "uid": ["vindr:a", "vindr:b", "vindr:c", "vindr:d"],
        "label": [1, 1, 1, 0],
        "boxes": [json.dumps([[100, 100, 200, 200]]),          # -> [10, 10, 20, 20]
                  json.dumps([[700, 700, 100, 100]]),          # -> [70, 70, 10, 10]
                  "[]",                                        # positive without box: excluded
                  "[]"],
        "orig_w": [1000] * 4, "orig_h": [1000] * 4})


def test_positives_with_boxes_excludes_unboxed_and_negatives():
    pos = X.positives_with_boxes(_rows(), max_cases=300)
    assert sorted(pos["uid"]) == ["vindr:a", "vindr:b"]
    again = X.positives_with_boxes(_rows(), max_cases=1)
    assert len(again) == 1 and again.equals(X.positives_with_boxes(_rows(), max_cases=1))


def test_pointing_game_uses_scaled_vindr_boxes(monkeypatch):
    pos = X.positives_with_boxes(_rows(), max_cases=300).sort_values("uid").reset_index(drop=True)
    monkeypatch.setattr(X, "make_dataset",
                        lambda df, train: [(torch.zeros(3, 100, 100), 1, i) for i in range(len(df))])

    def peak_at(y, x):
        def fn(input_tensor, targets):
            c = np.zeros((1, 100, 100)); c[0, y, x] = 1.0
            return c
        return fn
    # the CAM peak is at (20, 20): inside box a ([10,10,20,20]), far from box b ([70,70,10,10])
    fns = {"gradcam": peak_at(20, 20), "scorecam": peak_at(95, 5)}
    model = lambda x: torch.zeros(1, 1)
    res, probs, cams = X.run_pointing_game(model, fns, pos, size=100, tol=0, device="cpu", keep=0)
    assert res["gradcam"]["n_cases"] == 2
    assert res["gradcam"]["pointing_game"] == 0.5      # hit on a, miss on b
    assert res["scorecam"]["pointing_game"] == 0.0
    assert res["gradcam"]["energy_in_box"] == 0.5      # all energy in box a, none in box b
    assert cams == [] and np.allclose(probs, 0.5)


def test_summarise_empty_is_nan():
    r = X.summarise_pg({"gradcam": []}, {"gradcam": []})
    assert np.isnan(r["gradcam"]["pointing_game"]) and r["gradcam"]["n_cases"] == 0


def test_flat_map_is_never_a_hit():
    # a box touching pixel (0, 0): an all-zero map used to "hit" it through argmax -> (0, 0)
    boxes = [[0, 0, 10, 10]]
    assert X.pointing_hit(np.zeros((64, 64)), boxes, tol=15) is False
    assert X.pointing_hit(np.full((64, 64), 0.3), boxes, tol=15) is False
    peak = np.zeros((64, 64)); peak[5, 5] = 1.0
    assert X.pointing_hit(peak, boxes, tol=0) is True


def test_flat_maps_counted(monkeypatch):
    pos = X.positives_with_boxes(_rows(), max_cases=300)
    monkeypatch.setattr(X, "make_dataset",
                        lambda df, train: [(torch.zeros(3, 100, 100), 1, i) for i in range(len(df))])
    fns = {"gradcam": lambda input_tensor, targets: np.zeros((1, 100, 100)),
           "scorecam": lambda input_tensor, targets: np.zeros((1, 100, 100))}
    res, _, _ = X.run_pointing_game(lambda x: torch.zeros(1, 1), fns, pos, 100, 15, "cpu", keep=0)
    assert res["gradcam"]["pointing_game"] == 0.0 and res["gradcam"]["n_flat_maps"] == 2
    assert np.isnan(res["gradcam"]["energy_in_box"])
