"""ResNet-50 ensemble (SAP v1.1 A.1), paired comparison (A.8), seed-mean
uncertainty (A.8) and BiomedCLIP probe selection."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cxrrel import metrics as M
from cxrrel.analyze import (build_ensemble_preds, compare_paired, evaluate_run,
                            model_comparison, seed_mean_uncertainty)

N = 1500


def _labels(name):
    r = np.random.default_rng(sum(map(ord, name)))
    return (r.random(N) < 0.25).astype(int)


def _write_seed(d, seed, scale):
    """One seed directory; seeds differ in noise AND in logit scale, so that the
    mean of per-seed thresholds differs from the threshold of the mean."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for name in ("internal_cal", "internal_test"):
        y = _labels(name)
        lg = scale * (1.6 * y - 1.0 + rng.normal(0, 1, N))
        pd.DataFrame({"uid": [f"{name}:{i}" for i in range(N)], "label": y,
                      "logit": lg}).to_csv(d / f"{name}.csv", index=False)


def _cfg(tmp_path):
    return {"output_dir": str(tmp_path / "out"), "_base_dir": str(tmp_path),
            "external_sites": [],
            "analysis": dict(ece_bins=15, alphas=[0.1], main_alpha=0.1, recal_sizes=[],
                             recal_repeats=1, dca_thresholds=[0.1], label_variants={},
                             remedies=dict(sizes=[], k_positives=[], reps=1, targets=[0.8],
                                           min_pos=10, min_neg=10, nb_pts=[0.1], seed=0))}


def _meta():
    uids = [f"{n}:{i}" for n in ("internal_cal", "internal_test") for i in range(N)]
    return pd.DataFrame({"uid": uids, "patient_id": uids,
                         "subgroup": np.where(np.arange(len(uids)) % 2, "F|<60", "M|<60")})


@pytest.fixture
def seeds(tmp_path):
    dirs = [tmp_path / "preds" / f"resnet50_seed{s}" for s in range(3)]
    for s, (d, sc) in enumerate(zip(dirs, (0.6, 1.0, 1.8))):
        _write_seed(d, s, sc)
    return dirs


def test_ensemble_logit_is_logit_of_mean_raw_probability(seeds, tmp_path):
    out = build_ensemble_preds(seeds, tmp_path / "ens")
    e = pd.read_csv(out / "internal_test.csv")
    raw = np.mean([expit(pd.read_csv(d / "internal_test.csv")["logit"].values) for d in seeds], 0)
    np.testing.assert_allclose(expit(e["logit"].values), raw, rtol=1e-6)


def test_ensemble_restricted_to_common_uids(seeds, tmp_path):
    f = seeds[1] / "internal_test.csv"
    pd.read_csv(f).iloc[:-10].to_csv(f, index=False)
    e = pd.read_csv(build_ensemble_preds(seeds, tmp_path / "ens") / "internal_test.csv")
    assert len(e) == N - 10


def test_ensemble_T_threshold_quantiles_fitted_on_mean_probability(seeds, tmp_path):
    """E1: T, threshold and q of the ensemble come from RSNA cal of the MEAN
    probability, not from averaging the seeds' T / thresholds / q."""
    cfg, meta = _cfg(tmp_path), _meta()
    runs = [evaluate_run(cfg, d, meta, is_main=True, n_boot=0) for d in seeds]
    ens = evaluate_run(cfg, build_ensemble_preds(seeds, tmp_path / "ens"), meta, True, 0)

    cal = pd.read_csv(tmp_path / "ens" / "internal_cal.csv")
    T = M.fit_temperature(cal["logit"].values, cal["label"].values)
    pc = expit(cal["logit"].values / T)
    thr = M.youden_threshold(cal["label"].values, pc)
    q = M.conformal_quantile(M.lac_scores(cal["label"].values, pc), 0.1)
    qc = M.class_conditional_quantiles(cal["label"].values, pc, 0.1)
    assert ens["temperature"] == pytest.approx(T)
    assert ens["threshold"] == pytest.approx(thr)
    assert ens["conformal"]["0.1"]["q_marginal"] == pytest.approx(q)
    assert ens["conformal_class"]["0.1"]["q1"] == pytest.approx(qc[1])
    # and NOT the average of the per-seed values
    assert abs(ens["threshold"] - np.mean([r["threshold"] for r in runs])) > 1e-3
    assert abs(ens["temperature"] - np.mean([r["temperature"] for r in runs])) > 1e-3


def test_mcnemar_uses_the_ensemble_threshold(seeds, tmp_path):
    cfg, meta = _cfg(tmp_path), _meta()
    ens = evaluate_run(cfg, build_ensemble_preds(seeds, tmp_path / "ens"), meta, True, 0)
    other = evaluate_run(cfg, seeds[0], meta, False, 0)
    node = model_comparison({("biomedclip_probe", 0): other}, "resnet50", ens)["biomedclip_probe"]
    assert node["ensemble_threshold"] == ens["threshold"]
    e = pd.read_csv(tmp_path / "ens" / "internal_test.csv")
    p_ens = expit(e["logit"].values / ens["temperature"])
    expected = int((p_ens[e["label"].values == 1] >= ens["threshold"]).sum())
    assert node["internal_test"]["tp_ref"] == expected


def test_compare_paired_counts_and_identity():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.3).astype(int)
    p = expit(1.5 * y - 1 + rng.normal(0, 1, 1000))
    r = compare_paired(y, p, 0.4, p, 0.4)
    assert r["delong_p"] == 1.0 and r["mcnemar_p"] == 1.0
    assert r["n_pos"] == y.sum() and r["tp_ref"] == int((p[y == 1] >= 0.4).sum())


# ---------------------------------------------------------------- A.8 CIs
def _fake_run(seed, n=900, shift=0.0):
    rng = np.random.default_rng(seed)
    probs = {}
    for name in ("internal_cal", "internal_test", "external_x"):
        y = _labels(name)[:n]
        lg = 1.5 * y - 1.2 + rng.normal(0, 1, n) + (shift if name == "external_x" else 0)
        probs[name] = (np.array([f"{name}:{i}" for i in range(n)]), lg, y)
    return {"_probs": probs, "temperature": 1.0 + 0.1 * seed, "threshold": 0.3,
            "conformal": {"0.1": {"q_marginal": 0.8}}}


def test_seed_mean_uncertainty_points_counts_and_small_subgroups():
    runs = [_fake_run(s, shift=-0.8) for s in range(3)]
    uids = [f"{n}:{i}" for n in ("internal_cal", "internal_test", "external_x") for i in range(900)]
    sub = np.where(np.arange(len(uids)) % 30 == 0, "rare", "common")   # rare: ~7 positives
    meta = pd.DataFrame({"uid": uids, "patient_id": uids, "subgroup": sub})
    cfg = {"analysis": {"main_alpha": 0.1, "ece_bins": 15}}
    u = seed_mean_uncertainty(cfg, runs, meta, n_boot=60)

    node = u["sets"]["external_x"]
    sens = []
    for r in runs:
        _, lg, y = r["_probs"]["external_x"]
        p = expit(lg / r["temperature"])
        sens.append(np.mean(p[y == 1] >= r["threshold"]))
    assert node["sensitivity"]["mean"] == pytest.approx(np.mean(sens))
    assert node["sensitivity"]["ci_low"] <= node["sensitivity"]["mean"] <= node["sensitivity"]["ci_high"]
    assert node["counts"]["tp_mean"] / node["counts"]["n_pos"] == pytest.approx(np.mean(sens))
    rare = u["subgroups"]["external_x"]["rare"]
    assert rare["n_too_small"] == 1 and np.isnan(rare["sensitivity"]["ci_low"])
    assert u["subgroups"]["external_x"]["common"]["n_too_small"] == 0
    d = u["site_differences"]["external_x_minus_internal_test"]["sensitivity"]
    assert d["diff"] == pytest.approx(node["sensitivity"]["mean"]
                                      - u["sets"]["internal_test"]["sensitivity"]["mean"])
    assert d["ci_low"] <= d["diff"] <= d["ci_high"] and d["diff"] < 0


# ---------------------------------------------------------------- probe
def test_fit_probe_selects_on_validation():
    pytest.importorskip("sklearn")
    from cxrrel.biomedclip_probe import C_GRID, fit_probe
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, 20)
    X = rng.normal(0, 1, (1200, 20))
    y = (X @ w + rng.normal(0, 2, 1200) > 0).astype(int)
    C, scores, clf = fit_probe(X[:800], y[:800], X[800:], y[800:])
    assert C in C_GRID and set(scores) == set(C_GRID)
    assert scores[C] == max(scores.values())
    assert C == min(c for c in C_GRID if scores[c] == scores[C])     # ties -> most regularised
