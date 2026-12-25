"""Pure-numpy metrics: discrimination, calibration, conformal prediction,
decision-curve analysis, and statistical tests. No torch dependency."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score


# ------------------------------------------------------------------
# Calibration
# ------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single-parameter temperature for a binary logit (minimise NLL)."""
    logits, y = np.asarray(logits, float), np.asarray(y, float)

    def nll(logt):
        p = np.clip(expit(logits / np.exp(logt)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def ece(y: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error (equal-width bins)."""
    y, p1 = np.asarray(y), np.asarray(p1)
    conf = np.maximum(p1, 1 - p1)
    correct = ((p1 >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability_curve(y, p1, n_bins: int = 10):
    """Calibration of the positive-class probability (for plots)."""
    y, p1 = np.asarray(y), np.asarray(p1)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p1, edges[1:-1], right=True), 0, n_bins - 1)
    mp, fp, cnt = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            mp.append(p1[m].mean())
            fp.append(y[m].mean())
            cnt.append(int(m.sum()))
    return np.array(mp), np.array(fp), np.array(cnt)


def brier(y, p1) -> float:
    return float(np.mean((np.asarray(p1) - np.asarray(y)) ** 2))


# ------------------------------------------------------------------
# Discrimination and thresholded metrics
# ------------------------------------------------------------------
def safe_auc(y, s) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_ap(y, s) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, s))


def youden_threshold(y, p1) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p1)
    j = tpr - fpr
    t = thr[int(np.argmax(j))]
    return float(min(max(t, 1e-6), 1 - 1e-6))


def threshold_metrics(y, p1, t: float) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p1) >= t).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return dict(sensitivity=sens, specificity=spec, ppv=ppv, f1=f1,
                fnr=1 - sens if sens == sens else float("nan"),
                fpr=1 - spec if spec == spec else float("nan"),
                accuracy=(tp + tn) / len(y),
                tp=tp, fn=fn, tn=tn, fp=fp, n_pos=tp + fn, n_neg=tn + fp)


def threshold_for_sensitivity(y, p1, target: float) -> float:
    """Largest threshold t such that sensitivity(p1 >= t) >= target (SAP A.5, R2).

    With k = ceil(target * n_pos), t is the k-th largest score among positives.
    Raises ValueError if there is no positive."""
    y, p1 = np.asarray(y).astype(int), np.asarray(p1, float)
    pos = np.sort(p1[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("no positive case")
    k = int(np.ceil(target * len(pos) - 1e-12))
    k = min(max(k, 1), len(pos))
    return float(pos[k - 1])


def guaranteed_rank(k: int, target: float, delta: float = 0.10) -> int | None:
    """Exact binomial rank for a sensitivity guarantee (SAP v1.1, R6).

    With k exchangeable local positives and continuous scores, the threshold at
    the j-th largest positive score gives a future sensitivity S distributed as
    Beta(j, k - j + 1), so P(S >= target) = BinomCDF(j - 1; k, target).
    Returns the smallest j (i.e. the LARGEST threshold) with
    P(S >= target) >= 1 - delta, or None if even j = k does not reach it
    (k < log(delta) / log(target): 11 for 0.80, 22 for 0.90 at delta = 0.10).
    This is the Neyman-Pearson / risk-control order-statistic rule
    (Tong et al. 2018; Bates et al. 2021; Angelopoulos et al., Learn then Test)."""
    from scipy.stats import binom
    for j in range(1, k + 1):
        if binom.cdf(j - 1, k, target) >= 1 - delta - 1e-12:
            return j
    return None


def threshold_sensitivity_guarantee(y, p1, target: float, delta: float = 0.10) -> float | None:
    """Largest threshold t with P(sensitivity(p1 >= t) >= target) >= 1 - delta,
    from the local positives only; None if there are too few positives."""
    y, p1 = np.asarray(y).astype(int), np.asarray(p1, float)
    pos = np.sort(p1[y == 1])[::-1]
    j = guaranteed_rank(len(pos), target, delta) if len(pos) else None
    return None if j is None else float(pos[j - 1])


# ------------------------------------------------------------------
# Split conformal prediction (binary, LAC score s = 1 - p_y)
# ------------------------------------------------------------------
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return 1.0  # not enough calibration points: return the full set
    return float(np.quantile(scores, level, method="higher"))


def lac_scores(y, p1) -> np.ndarray:
    y, p1 = np.asarray(y), np.asarray(p1)
    return np.where(y == 1, 1 - p1, p1)


def prediction_sets(p1: np.ndarray, q) -> np.ndarray:
    """Return an (N, 2) boolean array: column 0 = class 0 in set."""
    p1 = np.asarray(p1)
    q = np.broadcast_to(np.asarray(q, float), p1.shape)
    return np.stack([p1 <= q, (1 - p1) <= q], 1)


def set_metrics(y, sets: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    single = size == 1
    pred_single = sets[:, 1].astype(int)
    err_acc = float((pred_single[single] != y[single]).mean()) if single.any() else float("nan")
    return dict(coverage=float(covered.mean()), mean_size=float(size.mean()),
                singleton_rate=float(single.mean()), empty_rate=float((size == 0).mean()),
                error_on_accepted=err_acc)


def mondrian_quantiles(scores, groups, alpha) -> dict:
    groups = np.asarray(groups, dtype=object)
    out = {}
    for g in sorted({x for x in groups if isinstance(x, str)}):
        out[g] = conformal_quantile(scores[groups == g], alpha)
    return out


def apply_group_q(groups, qg: dict, q_marginal: float) -> np.ndarray:
    return np.array([qg.get(g, q_marginal) if isinstance(g, str) else q_marginal
                     for g in groups], float)


def class_conditional_quantiles(y, p1, alpha: float) -> dict:
    """Label-conditional (Mondrian-by-class) split-conformal quantiles.

    q[c] is computed on the LAC scores of calibration cases of class c only, so
    that P(Y in C(X) | Y = c) >= 1 - alpha for each class (exchangeability within
    class). Returns {0: q0, 1: q1, "n0": .., "n1": ..}."""
    y, p1 = np.asarray(y).astype(int), np.asarray(p1, float)
    s = lac_scores(y, p1)
    return {0: conformal_quantile(s[y == 0], alpha), 1: conformal_quantile(s[y == 1], alpha),
            "n0": int((y == 0).sum()), "n1": int((y == 1).sum())}


def prediction_sets_classwise(p1, q0: float, q1: float) -> np.ndarray:
    """(N, 2) sets with one quantile per class: class 0 in set iff p1 <= q0,
    class 1 in set iff 1 - p1 <= q1."""
    p1 = np.asarray(p1, float)
    return np.stack([p1 <= q0, (1 - p1) <= q1], 1)


def class_coverage(y, sets: np.ndarray) -> dict:
    """Coverage among positives P(1 in C | Y=1) and negatives P(0 in C | Y=0)."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    return dict(coverage_pos=float(sets[pos, 1].mean()) if pos.any() else float("nan"),
                coverage_neg=float(sets[neg, 0].mean()) if neg.any() else float("nan"),
                n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                covered_pos=int(sets[pos, 1].sum()), covered_neg=int(sets[neg, 0].sum()))


# ------------------------------------------------------------------
# Decision-curve analysis
# ------------------------------------------------------------------
def net_benefit(y, p1, thresholds) -> np.ndarray:
    y, p1 = np.asarray(y), np.asarray(p1)
    n = len(y)
    out = []
    for t in thresholds:
        pos = p1 >= t
        tp = (pos & (y == 1)).sum()
        fp = (pos & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def net_benefit_rule(y, yhat, pt: float) -> float:
    """Net benefit of a fixed binary decision rule at threshold probability pt:
    NB = TP/N - FP/N * pt / (1 - pt)."""
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(bool)
    n = len(y)
    tp = int((yhat & (y == 1)).sum())
    fp = int((yhat & (y == 0)).sum())
    return tp / n - fp / n * pt / (1 - pt)


def net_benefit_treat_all(y, thresholds) -> np.ndarray:
    prev = float(np.mean(y))
    return np.array([prev - (1 - prev) * t / (1 - t) for t in thresholds])


# ------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_test(y, s1, s2) -> tuple[float, float, float]:
    """Paired DeLong test. Returns (auc1, auc2, two-sided p-value)."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    y = y[order]
    preds = np.vstack([np.asarray(s1)[order], np.asarray(s2)[order]])
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([_midrank(p[:m]) for p in preds])
    ty = np.array([_midrank(p[m:]) for p in preds])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(correct1, correct2) -> float:
    c1, c2 = np.asarray(correct1, bool), np.asarray(correct2, bool)
    b = int((c1 & ~c2).sum())
    c = int((~c1 & c2).sum())
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(b, b + c, 0.5).pvalue)


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, seed: int = 0,
                 groups=None) -> tuple[float, float]:
    """Percentile 95% CI. If `groups` (e.g. patient ids) is given, the
    bootstrap resamples whole groups (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    vals = []
    if groups is not None:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        if len(uniq) == n:          # one image per patient: plain bootstrap
            groups = None
        else:                       # O(n log n) grouping
            order = np.argsort(inv, kind="stable")
            cuts = np.flatnonzero(np.diff(inv[order])) + 1
            members = np.split(order, cuts)
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, n, n)
        else:
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[k] for k in pick])
        try:
            v = fn(*[a[idx] for a in arrays])
        except ValueError:
            continue
        if v == v:
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _cluster_index_sampler(groups, n: int, rng):
    """Return a function drawing one bootstrap index vector, resampling whole
    groups (patients) when groups repeat, plain rows otherwise."""
    if groups is not None:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        if len(uniq) < n:
            order = np.argsort(inv, kind="stable")
            members = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
            return lambda: np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
    return lambda: rng.integers(0, n, n)


def _seed_mean(fn, y, scores_list, idx):
    vals = [fn(y[idx], np.asarray(s)[idx]) for s in scores_list]
    vals = [v for v in vals if v == v]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_seed_mean(fn, y, scores_list, groups=None, n_boot: int = 2000,
                        seed: int = 0) -> np.ndarray:
    """Bootstrap distribution of the metric averaged over seeds (SAP A.8): in each
    resample the SAME patient indices are applied to every seed's scores, the
    metric fn(y, s) is computed per seed, then averaged."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    draw = _cluster_index_sampler(groups, len(y), rng)
    out = []
    for _ in range(n_boot):
        idx = draw()
        try:
            v = _seed_mean(fn, y, scores_list, idx)
        except ValueError:
            continue
        if v == v:
            out.append(v)
    return np.asarray(out, float)


def percentile_ci(values) -> tuple[float, float]:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def bootstrap_seed_mean_ci(fn, y, scores_list, groups=None, n_boot: int = 2000,
                           seed: int = 0) -> tuple[float, float]:
    return percentile_ci(bootstrap_seed_mean(fn, y, scores_list, groups, n_boot, seed))


def bootstrap_site_difference_ci(fn, site_a: tuple, site_b: tuple, n_boot: int = 2000,
                                 seed: int = 0) -> dict:
    """CI of fn(site_a) - fn(site_b) for two INDEPENDENT sites (SAP A.8).
    Each site is (y, scores_list, groups); each is resampled independently and
    the seed-mean metric is used on both sides."""
    ya, sa, ga = site_a
    yb, sb, gb = site_b
    da = bootstrap_seed_mean(fn, ya, sa, ga, n_boot, seed)
    db = bootstrap_seed_mean(fn, yb, sb, gb, n_boot, seed + 1)
    k = min(len(da), len(db))
    diff = da[:k] - db[:k]
    point = (_seed_mean(fn, np.asarray(ya), sa, np.arange(len(ya)))
             - _seed_mean(fn, np.asarray(yb), sb, np.arange(len(yb))))
    lo, hi = percentile_ci(diff)
    return dict(diff=point, ci_low=lo, ci_high=hi, n_boot=int(k))

