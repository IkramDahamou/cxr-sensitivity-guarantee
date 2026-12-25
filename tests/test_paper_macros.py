"""Manuscript macros (cxrrel.paper_macros): formatting and robustness."""
import re

from cxrrel.paper_macros import build_macros, fmt_p, interval, price_table, thousands, write_paper_files


def test_p_value_never_zero():
    assert fmt_p(3e-198) == "<0.001"
    assert fmt_p(0.0087) == "=0.009"
    assert fmt_p(None) == r"\XX"


def test_thousands_and_interval():
    assert thousands(26684) == r"26\,684"
    assert thousands(632) == "632"
    assert interval(0.1, 0.25, as_pct=True) == "[10.0, 25.0]"


def test_missing_results_give_placeholders_not_crashes(tmp_path):
    m = build_macros({})
    assert m and all(re.fullmatch("[A-Za-z]+", k) for k in m)   # valid LaTeX macro names
    assert m["AUCchex"] == r"\XX"
    write_paper_files({}, tmp_path)
    assert (tmp_path / "numbers_paper.tex").read_text().count(r"\newcommand{\PriceRows}") == 1


def test_values_taken_from_results():
    leaf = lambda v: {"mean": v, "sd": 0.0, "n": 3}
    k50 = {"R6@0.80": {"all": {"false_alerts_per_1000": {"mean": leaf(653.2)},
                               "specificity": {"mean": leaf(0.274)}},
                       "median_flagged_share": leaf(0.749), "too_costly": leaf(1.0)},
           "n_local": {"median": leaf(486.6)}}
    res = {"aggregate": {"resnet50": {"remedies": {"external_chexpert": {"by_k": {"50": k50}}}}},
           "uncertainty": {"sets": {"external_chexpert": {
               "auroc": {"mean": 0.6740, "ci_low": 0.667, "ci_high": 0.681},
               "counts": {"n_pos": 5807, "tp_mean": 2378.4}}}}}
    m = build_macros(res)
    assert m["FAguarChex"] == "653"
    assert m["FlagGuarChex"] == r"74.9\%"
    assert m["VerdictChex"] == "too costly"
    assert m["NmedKguarChex"] == "487"
    assert m["AUCchex"] == "0.674" and m["AUCchexCI"] == "[0.667, 0.681]"
    assert m["SensChexNN"] == r"2378/5\,807"
    assert r"\multirow{5}{*}{CheXpert}" in price_table(res)
