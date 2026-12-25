"""Main remedies figure renders from the aggregate structure; not-applicable
points are dropped."""
import numpy as np

from cxrrel.fig_remedies import plot_false_alerts_by_k, plot_sensitivity_by_k, series


def _agg(v):
    return {"mean": v, "sd": 0.0, "n": 3}


def _node(m, na=0.0, fa=100.0):
    return {"not_applicable": _agg(na),
            "all": {"sensitivity": {"mean": _agg(m), "p025": _agg(m - .1), "p975": _agg(m + .1)},
                    "false_alerts_per_1000": {"mean": _agg(fa), "p025": _agg(fa - 20),
                                              "p975": _agg(fa + 20)}}}


def _site(shift):
    by_k = {}
    for k in (10, 25, 50, 100, 200):
        by_k[str(k)] = {"R0": _node(0.4 - shift), "R1": _node(0.45 - shift),
                        "R2@0.80": _node(0.78), "R6@0.80": _node(0.86, na=1.0 if k == 10 else 0.0),
                        "oracle@0.80": _node(0.80)}
    by_k["k_min"] = {"R0": None}
    return {"by_k": by_k}


def test_series_drops_not_applicable():
    s = series(_site(0)["by_k"] and _site(0), "R6@0.80")
    assert 10 not in s and sorted(s) == [25, 50, 100, 200]
    assert np.isclose(s[25][0], 0.86)


def test_figure_renders(tmp_path):
    out = plot_sensitivity_by_k({"external_chexpert": _site(0), "external_vindr": _site(0.1)},
                                tmp_path / "f.pdf")
    assert out.exists() and out.stat().st_size > 5000
    plot_sensitivity_by_k({"external_chexpert": _site(0)}, tmp_path / "f.png")


def test_false_alert_figure(tmp_path):
    site = _site(0)
    assert series(site, "R6@0.80", "false_alerts_per_1000")[25][0] == 100.0
    out = plot_false_alerts_by_k({"external_chexpert": site, "external_vindr": _site(0.1)},
                                 tmp_path / "fa.pdf")
    assert out.exists() and out.stat().st_size > 5000


def test_panels_chexpert_first():
    from cxrrel.fig_remedies import _ordered_sites
    rem = {"external_vindr": {"by_k": {"10": {}}}, "external_chexpert": {"by_k": {"10": {}}},
           "external_x": {"by_k": {}}}
    assert _ordered_sites(rem) == ["external_chexpert", "external_vindr"]
