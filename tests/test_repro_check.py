"""Reproduction gate of the first Kaggle analysis cell (SAP v1.1, E3)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "repro_check", Path(__file__).resolve().parents[1] / "scripts" / "repro_check.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def _obs(**over):
    o = {"cohorts": {"rsna": {"n_patients": 26684, "prevalence": 0.225303552690751},
                     "chexpert": {"n_patients": 58006, "prevalence": 0.10011033341378478}},
         "seeds": [0, 1, 2],
         # seed means of the previous version (paper/results/results.json)
         "metrics": {"internal_test": {"auroc": 0.8701666939568167, "sensitivity_pct": 81.70731707317073},
                     "external_chexpert": {"auroc": 0.6727173807820027, "sensitivity_pct": 38.93002697893347}}}
    o.update(over)
    return o


def test_published_numbers_pass_both_modes():
    assert rc.check(_obs(), "checkpoints") == []
    assert rc.check(_obs(), "retrain") == []


def test_wrong_cohort_fails_in_both_modes():
    o = _obs(); o["cohorts"]["rsna"] = {"n_patients": 26683, "prevalence": 0.2253}
    for mode in ("checkpoints", "retrain"):
        assert any("rsna" in f and "26683" in f for f in rc.check(o, mode))
    o = _obs(); o["cohorts"]["chexpert"]["prevalence"] = 0.1006
    assert any("prevalence" in f for f in rc.check(o, "retrain"))


def test_metric_mismatch_fails_only_with_checkpoints():
    o = _obs(); o["metrics"]["external_chexpert"]["auroc"] = 0.6741
    assert any("external_chexpert auroc" in f for f in rc.check(o, "checkpoints"))
    assert rc.check(o, "retrain") == []
    o = _obs(); o["metrics"]["internal_test"]["sensitivity_pct"] = 81.76
    assert any("sensitivity_pct" in f for f in rc.check(o, "checkpoints"))


def test_missing_seed_fails_with_checkpoints():
    assert any("seeds" in f for f in rc.check(_obs(seeds=[0, 1]), "checkpoints"))
    with pytest.raises(ValueError):
        rc.check(_obs(), "other")


def test_amended_mode_sap_v12():
    """SAP v1.2: cohorts and 3 seeds required; published numbers for information only."""
    o = _obs(); o["metrics"]["internal_test"]["auroc"] = 0.87219
    o["metrics"]["external_chexpert"]["sensitivity_pct"] = 40.956
    assert rc.check(o, "amended") == []
    assert any("seeds" in f for f in rc.check(_obs(seeds=[0, 1]), "amended"))
    o2 = _obs(); o2["cohorts"]["rsna"] = {"n_patients": 26683, "prevalence": 0.2253}
    assert any("26683" in f for f in rc.check(o2, "amended"))
    cmp = rc.published_comparison(o)
    assert cmp["internal_test/auroc"]["published"] == 0.870
    assert abs(cmp["internal_test/auroc"]["difference"] - 0.00219) < 1e-9
