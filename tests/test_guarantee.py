"""H2 correction (Beta law of R2), remedy R6 (sensitivity guarantee), remedy R7
(last layer re-fitted), hospital criteria and k_min (SAP v1.1 A.5-A.6)."""
import math

import numpy as np
import pytest
from scipy.stats import beta

from cxrrel import metrics as M
from cxrrel import remedies as R

from test_remedies import S, _site, external, internal  # noqa: F401  (fixtures)


# ---------------------------------------------------------------- A. H2
@pytest.mark.parametrize("k,expected", [(10, 0.47), (25, 0.62), (50, 0.74),
                                        (100, 0.85), (200, 0.94)])
def test_r2_sensitivity_is_beta_analytic(k, expected):
    m = math.ceil(0.8 * k)
    assert beta.sf(0.75, m, k - m + 1) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize("k", [10, 25, 100])
def test_r2_sensitivity_is_beta_by_simulation(k):
    """Positive scores ~ U(0,1): the future sensitivity at threshold t is 1 - t."""
    rng = np.random.default_rng(k)
    m = math.ceil(0.8 * k)
    sens = np.array([1 - M.threshold_for_sensitivity(np.ones(k), rng.random(k), 0.8)
                     for _ in range(20000)])
    assert sens.mean() == pytest.approx(m / (k + 1), abs=0.005)
    assert np.mean(sens >= 0.75) == pytest.approx(beta.sf(0.75, m, k - m + 1), abs=0.012)


# ---------------------------------------------------------------- B. R6
def test_r6_minimal_k():
    assert M.guaranteed_rank(10, 0.80) is None and M.guaranteed_rank(11, 0.80) == 11
    assert M.guaranteed_rank(21, 0.90) is None and M.guaranteed_rank(22, 0.90) == 22
    assert M.threshold_sensitivity_guarantee(np.ones(10), np.linspace(0, 1, 10), 0.8) is None


@pytest.mark.parametrize("k,target", [(11, 0.8), (25, 0.8), (50, 0.8), (200, 0.8), (22, 0.9), (100, 0.9)])
def test_r6_guarantee_holds_by_simulation(k, target):
    rng = np.random.default_rng(k)
    sens = np.array([1 - M.threshold_sensitivity_guarantee(np.ones(k), rng.random(k), target)
                     for _ in range(20000)])
    share = np.mean(sens >= target)
    assert share >= 0.90 - 0.006                     # guarantee (MC error ~0.002)
    j = M.guaranteed_rank(k, target)
    if j > 1:                                        # tight: one rank higher breaks it
        assert beta.sf(target, j - 1, k - j + 2) < 0.90


def test_r6_in_simulation_not_applicable_below_11(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_k", [10, 25], reps=40, seed=0)
    assert out["10"]["R6@0.80"]["fallback_rate"] == 1.0
    assert out["10"]["R6@0.80"]["not_applicable"] == 1
    assert out["25"]["R6@0.80"]["fallback_rate"] == 0.0
    assert out["10"]["R6@0.90"]["fallback_rate"] == 1.0 and out["25"]["R6@0.90"]["fallback_rate"] == 0.0
    # R6 is more conservative than R2 at the same k
    assert (out["25"]["R6@0.80"]["all"]["sensitivity"]["mean"]
            > out["25"]["R2@0.80"]["all"]["sensitivity"]["mean"])


# ---------------------------------------------------------------- C. R7
def _feature_site(n, prev, seed, d=30):
    """Features carry information the frozen logit does not use."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    X = rng.normal(0, 1, (n, d)).astype(np.float32)
    X[:, 0] += 1.2 * y                    # used by the original logit
    X[:, 1] += 1.2 * y                    # ignored by it: only a local refit can use it
    logit = -1.5 + X[:, 0]
    return y, logit, X


def test_r7_can_improve_auroc_and_uses_out_of_fold_thresholds(internal):
    y, lg, X = _feature_site(8000, 0.15, 0)
    runs = []
    for r in range(4):
        loc, ev = R._draw_by_n(np.random.default_rng(r), y, 500)
        runs.append(R.r7_repetition(y[loc], lg[loc], X[loc], y[ev], lg[ev], X[ev], internal, S))
    out = R.summarise(runs, S)
    assert out["R7@0.80"]["fallback_rate"] == 0.0
    assert out["R7@0.80"]["all"]["auroc"]["mean"] > out["R0"]["all"]["auroc"]["mean"] + 0.05
    assert abs(out["R7@0.80"]["all"]["sensitivity"]["mean"] - 0.80) < 0.10


def test_r7_falls_back_with_few_positives(internal):
    _, _, X = _feature_site(100, 0.15, 1)
    assert R.refit_last_layer(X[:50], np.r_[np.ones(5), np.zeros(45)].astype(int), X[50:60],
                              (0.8,), min_pos=10) is None


def test_r7_session_is_resumable_and_uses_main_draws(internal, tmp_path):
    from cxrrel import remedy_r7 as R7
    y, lg, X = _feature_site(3000, 0.15, 2)
    S7 = R.Settings(r7_reps=3)
    f = tmp_path / "r.jsonl"
    assert R7.run_site(f, y, lg, X, internal, S7, 500, seed=0) == 3
    assert R7.run_site(f, y, lg, X, internal, S7, 500, seed=0) == 0       # resumed: nothing left
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[:1]) + "\n")                             # simulate a time-out
    assert R7.run_site(f, y, lg, X, internal, S7, 500, seed=0) == 2
    done = R7._done(f)
    assert sorted(done) == [0, 1, 2]
    # repetition r uses the same local draw as repetition r of the main design
    loc, _ = R._draw_by_n(np.random.default_rng(1), y, 500)
    assert done[1]["R0"]["n_pos_local"] == int(y[loc].sum())


def test_feasibility_keeps_100_heldout_positives():
    y = np.r_[np.ones(250), np.zeros(2250)].astype(int)               # 250 positives, N = 2500
    assert R.design_feasible(y, "by_k", 150, S) and not R.design_feasible(y, "by_k", 151, S)
    assert R.design_feasible(y, "by_n", 1000, S)                         # 250 * 1500/2500 = 150
    assert not R.design_feasible(y, "by_n", 1600, S)                     # 250 * 900/2500 = 90


# ---------------------------------------------------------------- D. hospital criteria
def test_per_1000_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    yhat = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], bool)
    r = R._binary_metrics(y, yhat, (0.1,))
    assert r["missed_per_1000"] == 200 and r["false_alerts_per_1000"] == 100
    sets = np.array([[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0], [0, 0], [1, 0]], bool)
    s = R._set_metrics(y, sets)
    assert s["deferred_per_1000"] == 200                     # one {0,1} + one empty set
    assert s["set_missed_per_1000"] == 100                   # positive with set {0}
    assert s["set_false_alerts_per_1000"] == 100             # negative with set {1}


def test_k_min_and_not_reached():
    by_k = {"10": {"A": {"share_sens_ge_0.75": 0.5}, "B": {"share_sens_ge_0.75": 0.2}},
            "25": {"A": {"share_sens_ge_0.75": 0.91}, "B": {"share_sens_ge_0.75": 0.6}},
            "50": {"A": {"share_sens_ge_0.75": 0.95}, "B": {"share_sens_ge_0.75": 0.89}},
            "n_local": {"median": 3}}
    assert R.k_min(by_k) == {"A": 25, "B": None}
    # a strategy that falls back (not applicable) is never credited at that k
    by_k["10"]["C"] = {"share_sens_ge_0.75": 1.0, "not_applicable": 1}
    by_k["25"]["C"] = {"share_sens_ge_0.75": 0.95, "not_applicable": 0}
    assert R.k_min(by_k)["C"] == 25


def test_k_min_reported_by_simulation(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_k", [10, 25, 50, 100, 200], reps=60, seed=0)
    km = out["k_min"]
    assert set(km) >= {"R0", "R1", "R2@0.80", "R6@0.80", "oracle@0.80"}
    assert km["R0"] is None                                  # shifted site: never reached
    if km["R2@0.80"] is not None and km["R6@0.80"] is not None:
        assert km["R6@0.80"] <= km["R2@0.80"]


# ---------------------------------------------------------------- D. net benefit and "too costly"
def test_net_benefit_at_pt_equal_prevalence():
    """At p_t = prevalence: NB(treat all) = 0 and NB = prevalence * (sens + spec - 1),
    so any better-than-chance rule beats the reference (why NB is only descriptive)."""
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.10).astype(int)
    pi = y.mean()
    yhat = np.where(y == 1, rng.random(len(y)) < 0.7, rng.random(len(y)) < 0.4)
    r = R._binary_metrics(y, yhat, (pi,))
    tag = f"{pi:.2f}"
    assert r[f"nb_treat_all_{tag}"] == pytest.approx(0.0, abs=1e-12)
    assert r[f"nb_{tag}"] == pytest.approx(pi * (r["sensitivity"] + r["specificity"] - 1), rel=1e-9)
    assert r[f"nb_reference_{tag}"] == pytest.approx(0.0, abs=1e-12)


def test_reference_is_best_of_treat_all_and_none():
    y = np.r_[np.ones(5), np.zeros(95)].astype(int)            # prevalence 5% < p_t = 0.10
    r = R._binary_metrics(y, np.ones(100, bool), (0.10,))
    assert r["nb_treat_all_0.10"] < 0 and r["nb_reference_0.10"] == 0.0
    assert r["nb_minus_reference_0.10"] == pytest.approx(r["nb_0.10"])
    y = np.r_[np.ones(30), np.zeros(70)].astype(int)            # prevalence 30% > p_t
    r = R._binary_metrics(y, np.zeros(100, bool), (0.10,))
    assert r["nb_reference_0.10"] == pytest.approx(r["nb_treat_all_0.10"]) and r["nb_reference_0.10"] > 0


def test_too_costly_verdict_per_k(internal):
    """Weak discrimination at the site -> R6 must flag most patients."""
    y, lg = _site(20000, 0.10, 2.3, 7)                         # positives barely shifted up
    out = R.simulate(y, lg, internal, S, "by_k", [10, 50, 200], reps=30, seed=0)
    assert out["10"]["R6@0.80"]["too_costly"] is None           # not applicable: no verdict
    for k in ("50", "200"):
        node = out[k]["R6@0.80"]
        assert node["median_flagged_share"] > 0.5 and node["too_costly"] == 1
    y, lg = _site(20000, 0.10, -1.5, 8)                        # good discrimination
    node = R.simulate(y, lg, internal, S, "by_k", [50], reps=30, seed=0)["50"]["R6@0.80"]
    assert node["too_costly"] == 0
