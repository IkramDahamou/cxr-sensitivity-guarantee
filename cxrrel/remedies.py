"""Local remedies R0-R7 for an external site (SAP v1.1, sections A.5, A.5.1, A.5.2, A.6).

Pure functions on (labels, logits[, frozen features]) of ONE external site and
the internally fitted quantities; no file I/O. Used by analyze.py once per seed.

Strategies (evaluated on the held-out part of the site, never on the local sample)
  R0      nothing re-fitted: internal T, internal threshold, internal marginal q
  R1      local T and local marginal q; internal threshold kept on the probability scale
  R2      internal T; local threshold reaching the target sensitivity
          fallback: < min_pos local positives -> internal threshold
  R3      class-conditional conformal with internal q0, q1
  R4      class-conditional conformal with local q0, q1
          fallback: < min_pos positives -> internal q1 ; < min_neg negatives -> internal q0
  R5      R1 + R2: local T, local q, local threshold on the local-T scale
          fallback for the threshold as in R2
  R6      internal T; local threshold WITH GUARANTEE: largest t such that
          P(sensitivity >= target) >= 1 - delta (exact binomial rank on the
          local positives). Not applicable below k = 11 (0.80) / 22 (0.90):
          internal threshold kept, counted as fallback
  R7      last layer re-fitted locally (by_n, n in r7_sizes only): L2 logistic
          regression on frozen features, C by 5-fold CV inside the local sample,
          threshold for the target sensitivity on out-of-fold predictions.
          Not applicable with < min_pos local positives (R0 decision kept).
          Run separately (r7_repetition, cxrrel/remedy_r7.py: 50 repetitions,
          resumable), on the same draws as repetitions 0-49 of the main design
  oracle  threshold reaching the target sensitivity on the WHOLE site (upper bound)
  youden  internal T, local Youden threshold (secondary); fallback as in R2
R1/R5: if the local sample has a single class, T is not identifiable -> internal T.

Designs
  by_n : simple random local sample of size n            (A.5)
  by_k : patients drawn at random one at a time until the k-th positive
         (unstratified; keeps the site prevalence; total n is random) (A.5.2)
Feasibility (SAP v1.1 A.5): a value of k is evaluated only if the site keeps
>= 100 positives outside the local sample (n_pos - k >= 100); a value of n only
if the EXPECTED number of held-out positives n_pos * (N - n) / N is >= 100.
Hospital-level criteria: per 1000 patients, missed pneumonias, false alerts,
deferred cases (prediction set of size != 1); k_min per strategy = smallest k
with >= 90% of repetitions at sensitivity >= 0.75 (None = "not reached").
Every strategy uses the SAME local draw within a repetition (paired comparison).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from . import metrics as M

BINARY = ("R0", "R1", "R2", "R5", "R6", "R7", "oracle", "youden")
SETS = ("R0", "R1", "R3", "R4")
FALLBACK_STRATEGIES = ("R2", "R4", "R5", "R6", "R7", "youden")
SENS_FLOOR = 0.75          # hospital criterion: sensitivity >= 0.75 ...
SHARE_REQUIRED = 0.90      # ... in >= 90% of repetitions (k_min)
R7_C_GRID = (0.01, 0.1, 1.0)


@dataclass(frozen=True)
class Internal:
    T: float            # temperature fitted on the internal calibration split
    thr: float          # internal Youden threshold (calibrated-probability scale)
    q: float            # internal marginal conformal quantile at alpha
    q0: float           # internal class-conditional quantile, class 0
    q1: float           # internal class-conditional quantile, class 1


@dataclass(frozen=True)
class Settings:
    targets: tuple = (0.80, 0.90)
    alpha: float = 0.10
    min_pos: int = 10
    min_neg: int = 10
    nb_pts: tuple = (0.05, 0.10, 0.20)
    delta: float = 0.10                   # R6: P(sensitivity >= target) >= 1 - delta
    r7_sizes: tuple = (500, 1000)
    r7_reps: int = 50                     # R7 runs in a separate session (remedy_r7.py)
    min_heldout_pos: int = 100            # a design is evaluated only if >= 100 positives stay held out
    too_costly_flag_share: float = 0.50   # R6 "too costly" at a k if the MEDIAN share of flagged
                                          # patients exceeds this (authors' choice, SAP A.9)
    ece_bins: int = 15
    not_applicable_above: float = 0.50


# ------------------------------------------------------------------
def _binary_metrics(y, yhat, pts) -> dict:
    tp = int((yhat & (y == 1)).sum()); fn = int((~yhat & (y == 1)).sum())
    tn = int((~yhat & (y == 0)).sum()); fp = int((yhat & (y == 0)).sum())
    n = len(y)
    out = dict(sensitivity=tp / (tp + fn) if tp + fn else np.nan,
               specificity=tn / (tn + fp) if tn + fp else np.nan,
               tp=tp, fn=fn, tn=tn, fp=fp,
               missed_per_1000=1000 * fn / n, false_alerts_per_1000=1000 * fp / n,
               flagged_share=(tp + fp) / n, flagged_per_1000=1000 * (tp + fp) / n)
    for pt in pts:
        nb = M.net_benefit_rule(y, yhat, pt)
        nb_all = float(M.net_benefit_treat_all(y, [pt])[0])
        ref = max(nb_all, 0.0)              # best of "treat all" and "treat none" (= 0)
        out[f"nb_{pt:.2f}"] = nb
        out[f"nb_treat_all_{pt:.2f}"] = nb_all
        out[f"nb_reference_{pt:.2f}"] = ref
        out[f"nb_minus_reference_{pt:.2f}"] = nb - ref
    return out


def _set_metrics(y, S) -> dict:
    out = M.set_metrics(y, S)
    out.update({k: v for k, v in M.class_coverage(y, S).items() if k.startswith("coverage")})
    size = S.sum(1)
    single1, single0 = (size == 1) & S[:, 1], (size == 1) & S[:, 0]
    n = len(y)
    out["deferred_per_1000"] = 1000 * float((size != 1).mean())
    out["set_missed_per_1000"] = 1000 * float((single0 & (y == 1)).sum()) / n
    out["set_false_alerts_per_1000"] = 1000 * float((single1 & (y == 0)).sum()) / n
    return out


def refit_last_layer(X_loc, y_loc, X_ev, targets, min_pos: int, grid=R7_C_GRID, seed=0):
    """R7: L2 logistic regression on standardised frozen features. C chosen by
    stratified 5-fold CV (AUROC) inside the local sample; thresholds for each
    target sensitivity chosen on OUT-OF-FOLD local predictions; final model
    refitted on the whole local sample. Returns (scores_ev, {target: thr}) or
    None if the local sample has < min_pos positives (or < 5 negatives)."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n_pos = int(y_loc.sum())
    if n_pos < min_pos or len(y_loc) - n_pos < 5:
        return None
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    mk = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        best, best_auc = None, -1.0
        for C in grid:                                   # ties -> smaller C (first)
            oof = cross_val_predict(mk(C), X_loc, y_loc, cv=cv, method="decision_function")
            auc = M.safe_auc(y_loc, oof)
            if auc > best_auc + 1e-12:
                best, best_auc, best_oof = C, auc, oof
        thr = {t: M.threshold_for_sensitivity(y_loc, best_oof, t) for t in targets}
        model = mk(best).fit(X_loc, y_loc)
        return model.decision_function(X_ev), thr


def _fit_T(lg, y, T_internal):
    if y.min() == y.max():
        return T_internal, True
    return M.fit_temperature(lg, y), False


def one_repetition(y_loc, lg_loc, y_ev, lg_ev, I: Internal, S: Settings,
                   oracle_thr: dict) -> dict:
    """All strategies for one local draw. Returns {strategy: {metric: value}},
    with keys 'fallback' (0/1) on strategies that have a fallback rule."""
    a = S.alpha
    n_pos, n_neg = int(y_loc.sum()), int(len(y_loc) - y_loc.sum())
    enough_pos = n_pos >= S.min_pos
    p_loc_int, p_ev_int = expit(lg_loc / I.T), expit(lg_ev / I.T)
    T2, t_fb = _fit_T(lg_loc, y_loc, I.T)
    p_loc_T2, p_ev_T2 = expit(lg_loc / T2), expit(lg_ev / T2)
    q_loc = M.conformal_quantile(M.lac_scores(y_loc, p_loc_T2), a)

    res = {}
    # ---- binary decision rules
    res["R0"] = _binary_metrics(y_ev, p_ev_int >= I.thr, S.nb_pts)
    res["R1"] = _binary_metrics(y_ev, p_ev_T2 >= I.thr, S.nb_pts)
    res["R1"]["fallback_T"] = int(t_fb)
    for tgt in S.targets:
        tag = f"{tgt:.2f}"
        t2 = M.threshold_for_sensitivity(y_loc, p_loc_int, tgt) if enough_pos else I.thr
        res[f"R2@{tag}"] = _binary_metrics(y_ev, p_ev_int >= t2, S.nb_pts)
        res[f"R2@{tag}"]["fallback"] = int(not enough_pos)
        t5 = M.threshold_for_sensitivity(y_loc, p_loc_T2, tgt) if enough_pos else I.thr
        res[f"R5@{tag}"] = _binary_metrics(y_ev, p_ev_T2 >= t5, S.nb_pts)
        res[f"R5@{tag}"]["fallback"] = int(not enough_pos)
        res[f"R5@{tag}"]["fallback_T"] = int(t_fb)
        t6 = M.threshold_sensitivity_guarantee(y_loc, p_loc_int, tgt, S.delta)
        res[f"R6@{tag}"] = _binary_metrics(y_ev, p_ev_int >= (I.thr if t6 is None else t6), S.nb_pts)
        res[f"R6@{tag}"]["fallback"] = int(t6 is None)
        res[f"oracle@{tag}"] = _binary_metrics(y_ev, p_ev_int >= oracle_thr[tgt], S.nb_pts)
    res["R0"]["auroc"] = M.safe_auc(y_ev, lg_ev)
    ty = M.youden_threshold(y_loc, p_loc_int) if (enough_pos and n_neg >= S.min_neg) else I.thr
    res["youden"] = _binary_metrics(y_ev, p_ev_int >= ty, S.nb_pts)
    res["youden"]["fallback"] = int(not (enough_pos and n_neg >= S.min_neg))

    # ---- conformal prediction sets
    res["R0"].update(_set_metrics(y_ev, M.prediction_sets(p_ev_int, I.q)))
    res["R1"].update(_set_metrics(y_ev, M.prediction_sets(p_ev_T2, q_loc)))
    res["R3"] = _set_metrics(y_ev, M.prediction_sets_classwise(p_ev_int, I.q0, I.q1))
    s_loc = M.lac_scores(y_loc, p_loc_int)
    q1 = M.conformal_quantile(s_loc[y_loc == 1], a) if enough_pos else I.q1
    q0 = M.conformal_quantile(s_loc[y_loc == 0], a) if n_neg >= S.min_neg else I.q0
    res["R4"] = _set_metrics(y_ev, M.prediction_sets_classwise(p_ev_int, q0, q1))
    res["R4"]["fallback"] = int(not enough_pos)
    res["R4"]["fallback_q0"] = int(n_neg < S.min_neg)
    for r in res.values():
        r["n_pos_local"] = n_pos
        r["n_local"] = int(len(y_loc))
    return res


# ------------------------------------------------------------------
def _draw_by_n(rng, y, n):
    idx = rng.permutation(len(y))
    return idx[:n], idx[n:]


def _draw_by_k(rng, y, k):
    """Unstratified sequential sampling (SAP v1.1 A.5.2): patients are drawn at
    random one at a time, without replacement, until the k-th positive is
    reached. The local sample therefore keeps the site prevalence in
    expectation (its total size n is random, negative binomial)."""
    perm = rng.permutation(len(y))
    hits = np.flatnonzero(y[perm] == 1)
    if len(hits) < k:
        raise ValueError("site has fewer than k positives")
    stop = hits[k - 1] + 1
    return perm[:stop], perm[stop:]


def design_feasible(y, design: str, v: int, S: Settings) -> bool:
    """>= S.min_heldout_pos positives must stay outside the local sample (SAP v1.1 A.5)."""
    N, n_pos = len(y), int(np.sum(y))
    if design == "by_k":
        return n_pos - int(v) >= S.min_heldout_pos
    return int(v) < N and n_pos * (N - int(v)) / N >= S.min_heldout_pos


def r7_repetition(y_loc, lg_loc, X_loc, y_ev, lg_ev, X_ev, I: Internal, S: Settings) -> dict:
    """One repetition of R7, with the R0 reference on the same held-out part."""
    p_ev_int = expit(lg_ev / I.T)
    r0 = _binary_metrics(y_ev, p_ev_int >= I.thr, S.nb_pts)
    r0["auroc"] = M.safe_auc(y_ev, lg_ev)
    res = {"R0": r0}
    fit = refit_last_layer(X_loc, y_loc, X_ev, S.targets, S.min_pos)
    for tgt in S.targets:
        if fit is None:
            r = dict(r0)
        else:
            r = _binary_metrics(y_ev, fit[0] >= fit[1][tgt], S.nb_pts)
            r["auroc"] = M.safe_auc(y_ev, fit[0])
        r["fallback"] = int(fit is None)
        res[f"R7@{tgt:.2f}"] = r
    for r in res.values():
        r["n_pos_local"] = int(y_loc.sum())
        r["n_local"] = int(len(y_loc))
    return res


def simulate(y, logit, I: Internal, S: Settings, design: str, values, reps: int = 200,
             seed: int = 0) -> dict:
    """Run `reps` paired repetitions for each value of n (design='by_n') or
    k (design='by_k'). Repetition r uses np.random.default_rng(seed + r), so the
    local draws are identical across strategies and across seeds of the model."""
    y = np.asarray(y).astype(int)
    lg = np.asarray(logit, float)
    p_all = expit(lg / I.T)
    oracle_thr = {t: M.threshold_for_sensitivity(y, p_all, t) for t in S.targets}
    draw = _draw_by_n if design == "by_n" else _draw_by_k
    out = {}
    for v in values:
        if not design_feasible(y, design, int(v), S):
            continue
        runs = []
        for r in range(reps):
            loc, ev = draw(np.random.default_rng(seed + r), y, int(v))
            runs.append(one_repetition(y[loc], lg[loc], y[ev], lg[ev], I, S, oracle_thr))
        out[str(v)] = summarise(runs, S)
    if design == "by_k":
        out["k_min"] = k_min(out)
    return out


def k_min(by_k: dict) -> dict:
    """Per strategy, the smallest tested k with >= 90% of repetitions at
    sensitivity >= 0.75 where the strategy is applicable (fallback <= 50%);
    None means 'not reached' within the tested k."""
    ks = sorted(int(k) for k in by_k if k.isdigit())
    strategies = {s for k in ks for s, node in by_k[str(k)].items()
                  if isinstance(node, dict) and "share_sens_ge_0.75" in node}
    res = {}
    for s in sorted(strategies):
        hit = [k for k in ks
               if not by_k[str(k)].get(s, {}).get("not_applicable", 0)   # a fallback is not a success
               and by_k[str(k)].get(s, {}).get("share_sens_ge_0.75", 0) >= SHARE_REQUIRED - 1e-12]
        res[s] = hit[0] if hit else None
    return res


# ------------------------------------------------------------------
def _stats(vals) -> dict:
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return dict(mean=np.nan, median=np.nan, p025=np.nan, p975=np.nan, n=0)
    return dict(mean=float(v.mean()), median=float(np.median(v)),
                p025=float(np.percentile(v, 2.5)),
                p975=float(np.percentile(v, 97.5)), n=int(len(v)))


def summarise(runs: list, S: Settings) -> dict:
    """Per strategy and metric: (a) all repetitions, (b) repetitions without
    fallback, plus the fallback proportion and the 'not applicable' flag
    (fallback > 50%, SAP A.5.1). Also the share of repetitions reaching
    target - 0.05 and the paired difference R2 - R1 in sensitivity."""
    out = {}
    for strat in runs[0]:
        rows = [r[strat] for r in runs]
        fb = np.array([row.get("fallback", 0) for row in rows], int)
        node = dict(fallback_rate=float(fb.mean()))
        node["not_applicable"] = int(strat.split("@")[0] in FALLBACK_STRATEGIES
                                     and node["fallback_rate"] > S.not_applicable_above)
        metrics = [k for k in rows[0] if not k.startswith("fallback")]
        node["all"] = {m: _stats([row[m] for row in rows]) for m in metrics}
        keep = fb == 0
        node["no_fallback"] = ({m: _stats([row[m] for row, k in zip(rows, keep) if k])
                                for m in metrics} if keep.any() else {})
        if "sensitivity" in rows[0]:
            sens = np.array([row["sensitivity"] for row in rows], float)
            node["share_sens_ge_0.75"] = float(np.mean(sens >= SENS_FLOOR - 1e-12))
        if "@" in strat and "sensitivity" in rows[0]:
            tgt = float(strat.split("@")[1])
            sens = np.array([row["sensitivity"] for row in rows], float)
            node["share_sens_ge_target_minus_0.05"] = float(np.mean(sens >= tgt - 0.05 - 1e-12))
        if strat.startswith("R6@") and "flagged_share" in rows[0]:
            # verdict per k (SAP v1.1 A.9): "too costly" if the median share of flagged
            # patients exceeds S.too_costly_flag_share; only where R6 is applicable
            med = float(np.median([row["flagged_share"] for row in rows]))
            node["median_flagged_share"] = med
            node["too_costly"] = (None if node["not_applicable"]
                                  else int(med > S.too_costly_flag_share))
        if strat == "R1":
            node["fallback_T_rate"] = float(np.mean([row["fallback_T"] for row in rows]))
        out[strat] = node
    n_loc = np.array([r["R0"]["n_local"] for r in runs], float)
    out["n_local"] = dict(median=float(np.median(n_loc)), p025=float(np.percentile(n_loc, 2.5)),
                          p975=float(np.percentile(n_loc, 97.5)), min=int(n_loc.min()),
                          max=int(n_loc.max()))
    for tgt in S.targets:
        tag = f"{tgt:.2f}"
        if f"R2@{tag}" not in runs[0] or "R1" not in runs[0]:
            continue
        d = [r[f"R2@{tag}"]["sensitivity"] - r["R1"]["sensitivity"] for r in runs]
        out[f"diff_R2@{tag}_minus_R1_sensitivity"] = _stats(d)
    return out
