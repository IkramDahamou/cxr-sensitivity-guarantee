"""Statistical primitives of SAP v1.0 (A.4-A.8):  python -m pytest tests -q"""
import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from cxrrel import metrics as M


def _data(n=4000, seed=0, prev=0.2, sep=2.0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    p = expit(sep * (2 * y - 1) + rng.normal(0, 1.5, n))
    return y, p


# ---------------- threshold for a target sensitivity (R2) ----------------
@pytest.mark.parametrize("target", [0.8, 0.9, 0.5, 1.0])
def test_threshold_for_sensitivity_is_largest_valid(target):
    y, p = _data()
    t = M.threshold_for_sensitivity(y, p, target)
    sens = M.threshold_metrics(y, p, t)["sensitivity"]
    assert sens >= target - 1e-12
    higher = np.sort(np.unique(p[y == 1]))
    higher = higher[higher > t]
    if len(higher):                       # any larger cut-off misses the target
        assert M.threshold_metrics(y, p, higher[0])["sensitivity"] < target


def test_threshold_for_sensitivity_small_sample():
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.3, 0.5, 0.1])
    assert M.threshold_for_sensitivity(y, p, 0.80) == pytest.approx(0.3)   # 3/3 needed
    assert M.threshold_for_sensitivity(y, p, 0.60) == pytest.approx(0.6)   # 2/3 enough
    with pytest.raises(ValueError):
        M.threshold_for_sensitivity(np.zeros(3), np.ones(3), 0.8)


def test_threshold_metrics_counts():
    y = np.array([1, 1, 0, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.6])
    r = M.threshold_metrics(y, p, 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 1, 1, 1)
    assert (r["n_pos"], r["n_neg"]) == (3, 2)
    assert r["sensitivity"] == pytest.approx(2 / 3)


# ---------------- class-conditional conformal (R3/R4) ----------------
def test_class_conditional_coverage_each_class():
    alpha, cov_pos, cov_neg = 0.1, [], []
    for rep in range(60):
        y, p = _data(n=3000, seed=rep, prev=0.1, sep=1.0)
        cal, ev = slice(0, 1500), slice(1500, None)
        q = M.class_conditional_quantiles(y[cal], p[cal], alpha)
        S = M.prediction_sets_classwise(p[ev], q[0], q[1])
        c = M.class_coverage(y[ev], S)
        cov_pos.append(c["coverage_pos"]), cov_neg.append(c["coverage_neg"])
    # finite-sample guarantee holds in expectation, per class
    assert np.mean(cov_pos) >= 1 - alpha - 0.01
    assert np.mean(cov_neg) >= 1 - alpha - 0.01


def test_marginal_conformal_undercovers_minority_class():
    """Motivation for R3/R4: with a rare, hard positive class, marginal coverage
    is met while positive-class coverage is not."""
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.08).astype(int)
    p = expit(-3.0 + 1.5 * y + rng.normal(0, 1.0, len(y)))   # rare class, probabilities near 0
    cal, ev = slice(0, 10000), slice(10000, None)
    q = M.conformal_quantile(M.lac_scores(y[cal], p[cal]), 0.1)
    S = M.prediction_sets(p[ev], q)
    assert M.set_metrics(y[ev], S)["coverage"] >= 0.89
    assert M.class_coverage(y[ev], S)["coverage_pos"] < 0.85


def test_classwise_sets_reduce_to_marginal_when_equal():
    _, p = _data(n=500)
    np.testing.assert_array_equal(M.prediction_sets_classwise(p, 0.3, 0.3),
                                  M.prediction_sets(p, 0.3))


def test_class_quantile_full_set_when_too_few():
    y = np.array([0] * 50 + [1] * 3)
    p = np.linspace(0.01, 0.99, 53)
    q = M.class_conditional_quantiles(y, p, 0.1)
    assert q[1] == 1.0 and q["n1"] == 3       # ceil(4*0.9)=4 > 3 -> full set


# ---------------- net benefit of a binary rule ----------------
def test_net_benefit_rule_matches_curve():
    y, p = _data()
    for t in (0.05, 0.1, 0.2):
        assert M.net_benefit_rule(y, p >= t, t) == pytest.approx(M.net_benefit(y, p, [t])[0])
    assert M.net_benefit_rule(y, np.ones_like(y), 0.1) == pytest.approx(
        M.net_benefit_treat_all(y, [0.1])[0])


# ---------------- bootstrap over the seed mean / site differences ----------------
def test_seed_mean_bootstrap_identical_seeds_equals_single():
    y, p = _data(n=1500)
    a = M.bootstrap_seed_mean(M.safe_auc, y, [p, p, p], n_boot=200, seed=7)
    b = M.bootstrap_seed_mean(M.safe_auc, y, [p], n_boot=200, seed=7)
    np.testing.assert_allclose(a, b)


def test_seed_mean_ci_contains_point_and_is_reproducible():
    y, p1 = _data(n=2000, seed=1)
    p2 = np.clip(p1 + np.random.default_rng(9).normal(0, 0.05, len(p1)), 0, 1)
    point = np.mean([roc_auc_score(y, p1), roc_auc_score(y, p2)])
    lo, hi = M.bootstrap_seed_mean_ci(M.safe_auc, y, [p1, p2], n_boot=300, seed=0)
    assert lo < point < hi
    assert (lo, hi) == M.bootstrap_seed_mean_ci(M.safe_auc, y, [p1, p2], n_boot=300, seed=0)


def test_seed_mean_bootstrap_resamples_whole_patients():
    y, p = _data(n=600)
    groups = np.repeat(np.arange(300), 2)       # 2 images per patient
    vals = M.bootstrap_seed_mean(lambda a, b: float(len(a)), y, [p], groups=groups, n_boot=50)
    assert np.all(vals == 600)                  # 300 patients x 2 images each time


def test_site_difference_ci():
    ya, pa = _data(n=3000, seed=1, sep=2.0)
    yb, pb = _data(n=3000, seed=2, sep=0.8)
    r = M.bootstrap_site_difference_ci(M.safe_auc, (ya, [pa], None), (yb, [pb], None), n_boot=300)
    assert r["diff"] == pytest.approx(roc_auc_score(ya, pa) - roc_auc_score(yb, pb))
    assert r["ci_low"] < r["diff"] < r["ci_high"] and r["ci_low"] > 0
    ya2, pa2 = _data(n=3000, seed=5, sep=2.0)    # same distribution -> CI covers 0
    r0 = M.bootstrap_site_difference_ci(M.safe_auc, (ya, [pa], None), (ya2, [pa2], None), n_boot=300)
    assert r0["ci_low"] < 0 < r0["ci_high"]
