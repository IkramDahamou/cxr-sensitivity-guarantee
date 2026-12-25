"""Local remedies R0-R5 (SAP v1.1 A.5-A.6):  python -m pytest tests -q

Simulated data only: an internal site and an external site whose positives
are shifted towards low scores (the failure mode of the previous study).
"""
import numpy as np
import pytest
from scipy.special import expit

from cxrrel import metrics as M
from cxrrel import remedies as R


def _site(n, prev, shift, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    logit = -1.5 + (2.5 - shift) * y + rng.normal(0, 1.0, n)
    return y, logit


@pytest.fixture(scope="module")
def internal():
    y, lg = _site(6000, 0.22, 0.0, 0)
    T = M.fit_temperature(lg, y)
    p = expit(lg / T)
    thr = M.youden_threshold(y, p)
    q = M.conformal_quantile(M.lac_scores(y, p), 0.1)
    qc = M.class_conditional_quantiles(y, p, 0.1)
    return R.Internal(T=T, thr=thr, q=q, q0=qc[0], q1=qc[1])


@pytest.fixture(scope="module")
def external():
    return _site(20000, 0.10, 1.5, 1)          # shifted positives, lower prevalence


S = R.Settings()


def _oracle(y, lg, I):
    p = expit(lg / I.T)
    return {t: M.threshold_for_sensitivity(y, p, t) for t in S.targets}


def test_fallback_when_few_local_positives(internal, external):
    y, lg = external
    loc = np.r_[np.flatnonzero(y == 1)[:5], np.flatnonzero(y == 0)[:95]]
    ev = np.setdiff1d(np.arange(len(y)), loc)
    r = R.one_repetition(y[loc], lg[loc], y[ev], lg[ev], internal, S, _oracle(y, lg, internal))
    assert r["R2@0.80"]["fallback"] == 1 and r["R4"]["fallback"] == 1
    assert r["R2@0.80"]["sensitivity"] == r["R0"]["sensitivity"]        # internal threshold kept
    # R4 fallback: internal q1 (5 positives < 10) but local q0 (95 negatives >= 10)
    p_loc = expit(lg[loc] / internal.T)
    q0_loc = M.conformal_quantile(M.lac_scores(y[loc], p_loc)[y[loc] == 0], S.alpha)
    expected = M.class_coverage(y[ev], M.prediction_sets_classwise(
        expit(lg[ev] / internal.T), q0_loc, internal.q1))
    assert r["R4"]["coverage_pos"] == expected["coverage_pos"]
    assert r["R4"]["coverage_neg"] == expected["coverage_neg"]
    assert r["R4"]["fallback_q0"] == 0
    assert r["R2@0.80"]["n_pos_local"] == 5


def test_single_class_local_sample_keeps_internal_T(internal, external):
    y, lg = external
    loc = np.flatnonzero(y == 0)[:50]
    ev = np.setdiff1d(np.arange(len(y)), loc)
    r = R.one_repetition(y[loc], lg[loc], y[ev], lg[ev], internal, S, _oracle(y, lg, internal))
    assert r["R1"]["fallback_T"] == 1
    assert r["R1"]["sensitivity"] == r["R0"]["sensitivity"]


def test_remedies_under_shift(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_n", [500], reps=40, seed=0)["500"]
    sens = lambda k: out[k]["all"]["sensitivity"]["mean"]
    cov_pos = lambda k: out[k]["all"]["coverage_pos"]["mean"]
    # the shift breaks the internal operating point ...
    assert sens("R0") < 0.70
    # ... local threshold re-selection brings sensitivity back near the target
    assert abs(sens("R2@0.80") - 0.80) < 0.05
    assert abs(sens("R2@0.90") - 0.90) < 0.05
    assert abs(sens("oracle@0.80") - 0.80) < 0.01
    # class-conditional conformal with LOCAL quantiles restores positive coverage
    assert cov_pos("R3") < 0.85
    assert abs(cov_pos("R4") - 0.90) < 0.04
    # n = 500 at 10% prevalence: fallback essentially never happens
    assert out["R2@0.80"]["fallback_rate"] < 0.05 and out["R2@0.80"]["not_applicable"] == 0
    assert out["diff_R2@0.80_minus_R1_sensitivity"]["mean"] > 0


def test_not_applicable_flag_and_conditional_report(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_n", [50], reps=60, seed=0)["50"]
    node = out["R2@0.80"]
    # binomial: P(X<10 | n=50, pi=0.10) = 97.5%
    assert node["fallback_rate"] > 0.5 and node["not_applicable"] == 1
    assert out["R4"]["not_applicable"] == 1
    assert out["R3"]["not_applicable"] == 0                    # no fallback rule for R3
    nf = node["no_fallback"]
    assert nf == {} or nf["sensitivity"]["n"] == round((1 - node["fallback_rate"]) * 60)
    assert node["all"]["sensitivity"]["n"] == 60


def test_by_k_design_exact_positives_no_fallback(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_k", [10, 25], reps=20, seed=0)
    for k in (10, 25):
        node = out[str(k)]["R2@0.80"]
        assert node["all"]["n_pos_local"]["mean"] == k
        assert node["fallback_rate"] == 0.0


def test_paired_and_reproducible(internal, external):
    y, lg = external
    a = R.simulate(y, lg, internal, S, "by_n", [200], reps=10, seed=3)
    b = R.simulate(y, lg, internal, S, "by_n", [200], reps=10, seed=3)
    assert a == b or str(a) == str(b)        # identical draws -> identical summaries
    # paired: R0 and R3 do not depend on the local sample, so they vary only through
    # the held-out part; R2 differs from R0 within the same repetition
    assert a["200"]["R0"]["all"]["sensitivity"]["mean"] != a["200"]["R2@0.80"]["all"]["sensitivity"]["mean"]


def test_net_benefit_fields_present(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_n", [500], reps=5, seed=0)["500"]
    for pt in S.nb_pts:
        assert f"nb_{pt:.2f}" in out["R2@0.80"]["all"]
        assert f"nb_treat_all_{pt:.2f}" in out["R0"]["all"]


def test_infeasible_designs_are_skipped(internal):
    y, lg = _site(3000, 0.05, 1.0, 4)                # ~150 positives
    out = R.simulate(y, lg, internal, S, "by_k", [10, 25, 50, 100], reps=3, seed=0)
    assert "100" not in out and "50" not in out and "25" in out   # k + 100 held-out positives
    out = R.simulate(y, lg, internal, S, "by_n", [50, 1000], reps=3, seed=0)
    assert "1000" not in out and "50" in out


def test_by_k_draw_is_sequential_and_unstratified():
    """SAP v1.1 A.5.2: draw patients one by one until the k-th positive."""
    rng0 = np.random.default_rng(0)
    y = (rng0.random(5000) < 0.10).astype(int)
    sizes, prev = [], []
    for r in range(400):
        loc, ev = R._draw_by_k(np.random.default_rng(r), y, 25)
        assert y[loc].sum() == 25 and y[loc[-1]] == 1          # stops at the k-th positive
        assert len(np.intersect1d(loc, ev)) == 0 and len(loc) + len(ev) == len(y)
        # same as the prefix of the permutation drawn with the same generator
        perm = np.random.default_rng(r).permutation(len(y))
        np.testing.assert_array_equal(loc, perm[:len(loc)])
        sizes.append(len(loc)); prev.append(y[loc].mean())
    # negative binomial: E[n] = k / pi; the sample keeps the site prevalence
    assert abs(np.mean(sizes) - 25 / y.mean()) < 0.05 * 25 / y.mean()
    assert np.std(sizes) > 10                                   # n is random, not fixed
    assert abs(np.median(prev) - y.mean()) < 0.02


def test_by_k_reports_median_total_n(internal, external):
    y, lg = external
    out = R.simulate(y, lg, internal, S, "by_k", [10, 25], reps=30, seed=0)
    for k in (10, 25):
        nl = out[str(k)]["n_local"]
        assert nl["min"] >= k and nl["p025"] <= nl["median"] <= nl["p975"]
        assert abs(nl["median"] - k / y.mean()) < 0.5 * k / y.mean()
    assert out["25"]["n_local"]["median"] > out["10"]["n_local"]["median"]
