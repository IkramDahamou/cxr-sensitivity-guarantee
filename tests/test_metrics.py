"""Unit tests for the statistical core:  python -m pytest tests -q"""
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from cxrrel import metrics as M


def _data(n=4000, seed=0, scale=2.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    logit = scale * (2 * y - 1) + rng.normal(0, 2.0, n)
    return y, logit


def test_delong_matches_sklearn_auc():
    y, a = _data()
    b = a + np.random.default_rng(1).normal(0, 1, len(a))
    a1, a2, p = M.delong_test(y, a, b)
    assert abs(a1 - roc_auc_score(y, a)) < 1e-9
    assert abs(a2 - roc_auc_score(y, b)) < 1e-9
    assert 0 <= p <= 1
    assert M.delong_test(y, a, a)[2] == 1.0


def test_temperature_recovers_scaling():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(len(z)) < expit(z)).astype(int)
    T = M.fit_temperature(3.0 * z, y)  # over-confident by factor 3
    assert abs(T - 3.0) < 0.2
    assert M.ece(y, expit(3 * z / T)) < M.ece(y, expit(3 * z))


def test_split_conformal_coverage():
    covs = []
    for s in range(200):
        y, lg = _data(1000, seed=s)
        p = expit(lg)
        sc = M.lac_scores(y[:500], p[:500])
        q = M.conformal_quantile(sc, 0.1)
        covs.append(M.set_metrics(y[500:], M.prediction_sets(p[500:], q))["coverage"])
    assert 0.895 <= np.mean(covs) <= 0.93


def test_mondrian_group_coverage():
    rng = np.random.default_rng(3)
    n = 6000
    g = rng.choice(["a", "b"], n, p=[0.8, 0.2])
    y = rng.integers(0, 2, n)
    noise = np.where(g == "b", 4.0, 1.0)  # group b is much harder
    p = expit(2 * (2 * y - 1) + rng.normal(0, noise))
    cal, te = slice(0, 3000), slice(3000, None)
    sc = M.lac_scores(y[cal], p[cal])
    q = M.conformal_quantile(sc, 0.1)
    qg = M.mondrian_quantiles(sc, g[cal], 0.1)
    Sm = M.prediction_sets(p[te], q)
    Sg = M.prediction_sets(p[te], M.apply_group_q(g[te], qg, q))
    yb, mb = y[te], g[te] == "b"
    cov_m = M.set_metrics(yb[mb], Sm[mb])["coverage"]
    cov_g = M.set_metrics(yb[mb], Sg[mb])["coverage"]
    assert cov_g >= 0.88 and cov_g > cov_m


def test_net_benefit_treat_all_consistency():
    y = np.array([1, 0, 1, 0, 0])
    nb_all = M.net_benefit(y, np.ones(5), [0.2])
    assert np.allclose(nb_all, M.net_benefit_treat_all(y, [0.2]))
