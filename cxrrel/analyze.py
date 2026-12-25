"""Compute every number reported in the paper from saved predictions.

    python -m cxrrel.analyze --config configs/default.yaml

Output: outputs/analysis/results.json (+ CSV curves for figures).
Nothing here touches images or GPUs; it only reads outputs/preds/.

Protocol (fixed in advance, identical for every run):
  * temperature T and the decision threshold (Youden J) are fitted on
    the INTERNAL CALIBRATION split only;
  * conformal quantiles are computed on the same calibration split;
  * the internal test split and every external site are only evaluated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit as _logit

from . import metrics as M
from . import remedies as RM
from .config import is_synthetic, load_config, out_path
from .data import build_cohort
from .splits import get_split


# ------------------------------------------------------------------
def _load_meta(cfg) -> pd.DataFrame:
    dev = get_split(cfg, build_cohort(cfg, cfg["train_site"]))
    frames = [dev]
    for s in cfg["external_sites"]:
        frames.append(build_cohort(cfg, s))
    from .data import BUILDERS
    for s in cfg["analysis"].get("label_variants", {}):
        if s in cfg["external_sites"] and f"{s}_labelvar" in BUILDERS:   # none for VinDr
            frames.append(build_cohort(cfg, f"{s}_labelvar"))
    meta = pd.concat(frames, ignore_index=True)
    # SAP A.10: sites whose demographic data are too incomplete (m > 50 % or a
    # subgroup with < 30 positives) get NO subgroup analysis. A missing subgroup
    # is skipped by every per-group analysis and gets the marginal conformal q.
    for site in cfg["analysis"].get("no_subgroup_sites", []):
        meta.loc[meta["site"] == site, ["age_group", "subgroup"]] = np.nan
    return meta[["uid", "site", "patient_id", "sex", "age", "age_group",
                 "subgroup", "view"]].drop_duplicates("uid")


def _runs(cfg) -> list[tuple[str, int, Path]]:
    root = out_path(cfg, "preds", "x").parent
    out = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and "_seed" in d.name:
            bb, s = d.name.rsplit("_seed", 1)
            out.append((bb, int(s), d))
    return out


def _load(d: Path, name: str, meta: pd.DataFrame) -> pd.DataFrame | None:
    p = d / f"{name}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p).merge(meta, on="uid", how="left")


def _nan2none(x):
    if isinstance(x, dict):
        return {k: _nan2none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_nan2none(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


# ------------------------------------------------------------------
def cohort_table(cfg, meta_full) -> dict:
    out = {}
    sites = [cfg["train_site"], *cfg["external_sites"]]
    for s in sites:
        df = build_cohort(cfg, s)
        if s == cfg["train_site"]:
            df = get_split(cfg, df)
        age = df["age"].dropna()
        out[s] = dict(
            n_images=len(df), n_patients=int(df["patient_id"].nunique()),
            prevalence=float(df["label"].mean()),
            female=float((df["sex"] == "F").mean()),
            sex_missing=float(df["sex"].isna().mean()),
            age_median=float(age.median()) if len(age) else float("nan"),
            age_q1=float(age.quantile(.25)) if len(age) else float("nan"),
            age_q3=float(age.quantile(.75)) if len(age) else float("nan"),
            ap_fraction=float(df["view"].astype(str).str.upper().str.startswith("AP").mean()),
            subgroup_missing=float(df["subgroup"].isna().mean()))
        if s == cfg["train_site"]:
            out[s]["split_sizes"] = df["split"].value_counts().to_dict()
    return out


def evaluate_run(cfg, d: Path, meta, is_main: bool, n_boot: int) -> dict:
    ac = cfg["analysis"]
    cal = _load(d, "internal_cal", meta)
    T = M.fit_temperature(cal["logit"].values, cal["label"].values)
    p_cal_cal = expit(cal["logit"].values / T)
    thr = M.youden_threshold(cal["label"].values, p_cal_cal)
    res = dict(temperature=T, threshold=thr, sets={})

    set_names = ["internal_test"] + [f"external_{s}" for s in cfg["external_sites"]]
    sets = {n: _load(d, n, meta) for n in set_names}

    for name, df in sets.items():
        if df is None:
            continue
        y, lg = df["label"].values.astype(int), df["logit"].values
        pu, pc = expit(lg), expit(lg / T)
        r = dict(n=len(df), prevalence=float(y.mean()),
                 auroc=M.safe_auc(y, lg), auprc=M.safe_ap(y, lg),
                 ece_uncal=M.ece(y, pu, ac["ece_bins"]),
                 ece_cal=M.ece(y, pc, ac["ece_bins"]),
                 brier_uncal=M.brier(y, pu), brier_cal=M.brier(y, pc),
                 **M.threshold_metrics(y, pc, thr))
        if is_main and n_boot:
            r["auroc_ci"] = M.bootstrap_ci(M.safe_auc, y, lg, n_boot=n_boot,
                                           groups=df["patient_id"].values)
            r["ece_cal_ci"] = M.bootstrap_ci(
                lambda a, b: M.ece(a, b, ac["ece_bins"]), y, pc,
                n_boot=n_boot, groups=df["patient_id"].values)
        res["sets"][name] = r

    res["_probs"] = {n: (df["uid"].values, df["logit"].values, df["label"].values)
                     for n, df in {"internal_cal": cal, **sets}.items() if df is not None}
    # every backbone gets the full set of criteria (SAP A.1: BiomedCLIP is compared
    # with ResNet-50 on all criteria); bootstrap CIs remain main-backbone only.
    # ---------------- Selective prediction (defer least confident) --
    # Confidence = max(p, 1-p) of the temperature-scaled probability;
    # errors are counted at the internally selected threshold.
    res["selective"] = {}
    for name, df in sets.items():
        if df is None:
            continue
        y = df["label"].values.astype(int)
        pc = expit(df["logit"].values / T)
        conf = np.maximum(pc, 1 - pc)
        err = ((pc >= thr).astype(int) != y)
        k = int(np.ceil(0.9 * len(y)))
        by_conf = np.argsort(-conf, kind="stable")[:k]
        res["selective"][name] = dict(
            err_all=float(err.mean()),
            err_keep90_by_confidence=float(err[by_conf].mean()))

    # ---------------- Conformal prediction ------------------------
    s_cal = M.lac_scores(cal["label"].values, p_cal_cal)
    g_cal = cal["subgroup"].values
    res["conformal"] = {}
    for alpha in ac["alphas"]:
        q = M.conformal_quantile(s_cal, alpha)
        qg = M.mondrian_quantiles(s_cal, g_cal, alpha)
        ra = dict(q_marginal=q, q_group=qg,
                  n_cal_group={g: int((g_cal == g).sum()) for g in qg}, sets={})
        for name, df in sets.items():
            if df is None:
                continue
            y = df["label"].values.astype(int)
            pc = expit(df["logit"].values / T)
            g = df["subgroup"].values
            S_m = M.prediction_sets(pc, q)
            S_g = M.prediction_sets(pc, M.apply_group_q(g, qg, q))
            per = {}
            for grp in sorted(qg):
                m = g == grp
                if m.sum() == 0:
                    continue
                per[grp] = dict(
                    n=int(m.sum()), prevalence=float(y[m].mean()),
                    cov_marginal=M.set_metrics(y[m], S_m[m])["coverage"],
                    cov_group=M.set_metrics(y[m], S_g[m])["coverage"])
            cm = [v["cov_marginal"] for v in per.values()]
            cg = [v["cov_group"] for v in per.values()]
            ra["sets"][name] = dict(
                marginal=M.set_metrics(y, S_m), group=M.set_metrics(y, S_g),
                per_group=per,
                gap_marginal=float(max(cm) - min(cm)) if cm else float("nan"),
                gap_group=float(max(cg) - min(cg)) if cg else float("nan"),
                worst_marginal=float(min(cm)) if cm else float("nan"),
                worst_group=float(min(cg)) if cg else float("nan"))
            # cluster-bootstrap CI of the coverage gaps (main alpha only)
            if alpha == ac["main_alpha"] and n_boot:
                def _gap(yy, gg, ss):
                    covs = []
                    for grp in qg:
                        m = gg == grp
                        if m.sum() >= 5:
                            covs.append(ss[m, yy[m]].mean())
                    return max(covs) - min(covs) if len(covs) > 1 else float("nan")
                ii = np.arange(len(y))
                for key, S in (("gap_marginal_ci", S_m), ("gap_group_ci", S_g)):
                    ra["sets"][name][key] = M.bootstrap_ci(
                        lambda yy, gg, idx: _gap(yy, gg, S[idx]), y, g, ii,
                        n_boot=n_boot, groups=df["patient_id"].values)
        res["conformal"][str(alpha)] = ra

    # ---------------- Class-conditional conformal (SAP A.4, R3) -----
    res["conformal_class"] = {}
    for alpha in ac["alphas"]:
        qc = M.class_conditional_quantiles(cal["label"].values, p_cal_cal, alpha)
        q = res["conformal"][str(alpha)]["q_marginal"]
        node = dict(q0=qc[0], q1=qc[1], n0=qc["n0"], n1=qc["n1"], sets={})
        for name, df in sets.items():
            if df is None:
                continue
            y = df["label"].values.astype(int)
            pc = expit(df["logit"].values / T)
            Sm, Sc = M.prediction_sets(pc, q), M.prediction_sets_classwise(pc, qc[0], qc[1])
            node["sets"][name] = dict(
                marginal={**M.set_metrics(y, Sm), **M.class_coverage(y, Sm)},
                class_conditional={**M.set_metrics(y, Sc), **M.class_coverage(y, Sc)})
        res["conformal_class"][str(alpha)] = node

    # ---------------- Label-sensitivity variants (SAP A.3, S1-S3) ---
    res["label_variants"] = label_variants(cfg, d, meta, T, thr, res)

    # ---------------- Local remedies R0-R5 (SAP v1.1 A.5) -----------
    rc = ac["remedies"]
    a_main = str(ac["main_alpha"])
    internal = RM.Internal(T=T, thr=thr, q=res["conformal"][a_main]["q_marginal"],
                           q0=res["conformal_class"][a_main]["q0"],
                           q1=res["conformal_class"][a_main]["q1"])
    settings = RM.Settings(targets=tuple(rc["targets"]), alpha=ac["main_alpha"],
                           min_pos=rc["min_pos"], min_neg=rc["min_neg"],
                           nb_pts=tuple(rc["nb_pts"]), ece_bins=ac["ece_bins"],
                           delta=float(rc.get("delta", 0.10)),
                           r7_sizes=tuple(int(n) for n in rc.get("r7_sizes", ())),
                           r7_reps=int(rc.get("r7_reps", 50)),
                           min_heldout_pos=int(rc.get("min_heldout_pos", 100)))
    res["remedies"] = {}
    for name, df in sets.items():
        if df is None or not name.startswith("external"):
            continue
        y, lg = df["label"].values.astype(int), df["logit"].values
        res["remedies"][name] = dict(
            by_n=RM.simulate(y, lg, internal, settings, "by_n", rc["sizes"],
                             reps=rc["reps"], seed=rc["seed"]),
            by_k=RM.simulate(y, lg, internal, settings, "by_k", rc["k_positives"],
                             reps=rc["reps"], seed=rc["seed"]))

    # R7 comes from its own session (cxrrel.remedy_r7); summarised if present
    from .remedy_r7 import summarise_files
    res["remedies_r7"] = summarise_files(cfg, d.name, settings)

    # ---------------- Fairness of discrimination -------------------
    res["fairness"] = {}
    for name, df in sets.items():
        if df is None:
            continue
        y = df["label"].values.astype(int)
        pc = expit(df["logit"].values / T)
        rows = {}
        for grp, gdf in df.groupby("subgroup"):
            m = df["subgroup"].values == grp
            tm = M.threshold_metrics(y[m], pc[m], thr)
            rows[grp] = dict(n=int(m.sum()), prevalence=float(y[m].mean()),
                             auroc=M.safe_auc(y[m], pc[m]),
                             fnr=tm["fnr"], fpr=tm["fpr"],
                             ece=M.ece(y[m], pc[m], ac["ece_bins"]))
        res["fairness"][name] = rows

    # ---------------- Few-shot site recalibration ------------------
    res["recal"] = {}
    rng = np.random.default_rng(0)
    alpha = ac["main_alpha"]
    for name, df in sets.items():
        if df is None or not name.startswith("external"):
            continue
        y = df["label"].values.astype(int)
        lg = df["logit"].values
        out = {}
        for n in ac["recal_sizes"]:
            if n >= len(y) - 20:
                continue
            covs, eces, covs0, eces0 = [], [], [], []
            for _ in range(ac["recal_repeats"]):
                idx = rng.permutation(len(y))
                a, b = idx[:n], idx[n:]
                if y[a].min() == y[a].max():
                    continue
                T2 = M.fit_temperature(lg[a], y[a])
                pa, pb = expit(lg[a] / T2), expit(lg[b] / T2)
                q2 = M.conformal_quantile(M.lac_scores(y[a], pa), alpha)
                covs.append(M.set_metrics(y[b], M.prediction_sets(pb, q2))["coverage"])
                eces.append(M.ece(y[b], pb, ac["ece_bins"]))
                # reference: internal T and q evaluated on the same subset b
                pb0 = expit(lg[b] / T)
                q0 = res["conformal"][str(alpha)]["q_marginal"]
                covs0.append(M.set_metrics(y[b], M.prediction_sets(pb0, q0))["coverage"])
                eces0.append(M.ece(y[b], pb0, ac["ece_bins"]))
            if covs:
                out[str(n)] = dict(
                    coverage_mean=float(np.mean(covs)),
                    coverage_p05=float(np.percentile(covs, 5)),
                    ece_mean=float(np.mean(eces)),
                    coverage_internal_mean=float(np.mean(covs0)),
                    ece_internal_mean=float(np.mean(eces0)))
        res["recal"][name] = out

    # ---------------- Decision curves ------------------------------
    grid = np.round(np.arange(0.01, 0.61, 0.01), 2)
    res["dca"] = {}
    for name, df in sets.items():
        if df is None:
            continue
        y = df["label"].values.astype(int)
        lg = df["logit"].values
        curve = pd.DataFrame({
            "threshold": grid,
            "model_cal": M.net_benefit(y, expit(lg / T), grid),
            "model_uncal": M.net_benefit(y, expit(lg), grid),
            "treat_all": M.net_benefit_treat_all(y, grid),
            "treat_none": 0.0})
        curve.to_csv(out_path(cfg, "analysis", "curves", f"{d.name}_dca_{name}.csv"),
                     index=False)
        res["dca"][name] = {str(t): dict(
            cal=float(curve.loc[np.isclose(curve.threshold, t), "model_cal"].iloc[0]),
            uncal=float(curve.loc[np.isclose(curve.threshold, t), "model_uncal"].iloc[0]),
            treat_all=float(curve.loc[np.isclose(curve.threshold, t), "treat_all"].iloc[0]))
            for t in cfg["analysis"]["dca_thresholds"]}

    # ---------------- Reliability curves ---------------------------
    for name, df in sets.items():
        if df is None:
            continue
        y = df["label"].values.astype(int)
        lg = df["logit"].values
        for tag, p in (("uncal", expit(lg)), ("cal", expit(lg / T))):
            mp, fp, cnt = M.reliability_curve(y, p, 10)
            pd.DataFrame({"mean_pred": mp, "frac_pos": fp, "count": cnt}).to_csv(
                out_path(cfg, "analysis", "curves", f"{d.name}_rel_{name}_{tag}.csv"),
                index=False)

    # ---------------- Robustness and shortcut tests ----------------
    res["perturb"] = {}
    for p in sorted(d.glob("pert_*.csv")):
        df = pd.read_csv(p)
        y = df["label"].values.astype(int)
        pc = expit(df["logit"].values / T)
        res["perturb"][p.stem[5:]] = dict(auroc=M.safe_auc(y, df["logit"].values),
                                          ece_cal=M.ece(y, pc, ac["ece_bins"]))
    return res


def load_features(d: Path, name: str, uids) -> np.ndarray | None:
    """Frozen features saved by predict.py, re-ordered to `uids`; None if absent
    (e.g. BiomedCLIP or the ensemble), in which case R7 is not run."""
    f, u = d / "features" / f"{name}.npy", d / "features" / f"{name}.uids.txt"
    if not (f.exists() and u.exists()):
        return None
    pos = {k: i for i, k in enumerate(u.read_text().splitlines())}
    X = np.load(f).astype(np.float32)
    return X[[pos[k] for k in uids]]


def variant_labels(cfg, site: str, spec: dict) -> pd.DataFrame:
    """uid -> label of a label-sensitivity variant (no image access needed)."""
    if site == "chexpert":
        from .data import chexpert_variant
        return chexpert_variant(cfg, spec["columns"], spec["uncertain"])[["uid", "patient_id", "label"]]
    if site == "vindr":
        from .data import vindr_variant
        return vindr_variant(cfg, spec["classes"], spec["min_readers"])
    raise NotImplementedError(site)


def evaluate_variant(y, lg, T, thr, q, q0, q1, ece_bins) -> dict:
    pc = expit(lg / T)
    Sm, Sc = M.prediction_sets(pc, q), M.prediction_sets_classwise(pc, q0, q1)
    return dict(n=int(len(y)), prevalence=float(y.mean()),
                auroc=M.safe_auc(y, lg), ece_cal=M.ece(y, pc, ece_bins),
                **M.threshold_metrics(y, pc, thr),
                marginal=M.class_coverage(y, Sm),
                class_conditional=M.class_coverage(y, Sc))


def label_variants(cfg, d: Path, meta, T, thr, res) -> dict:
    """Re-label the external predictions with each variant definition and
    evaluate at the INTERNAL T, threshold and quantiles (main alpha).
    Predictions come from external_<site>.csv plus labelvar_<site>.csv."""
    ac = cfg["analysis"]
    a = str(ac["main_alpha"])
    q = res["conformal"][a]["q_marginal"]
    q0, q1 = res["conformal_class"][a]["q0"], res["conformal_class"][a]["q1"]
    out = {}
    for site, specs in ac.get("label_variants", {}).items():
        if site not in cfg["external_sites"]:
            continue
        parts = [pd.read_csv(d / f"{n}.csv") for n in (f"external_{site}", f"labelvar_{site}")
                 if (d / f"{n}.csv").exists()]
        if not parts:
            continue
        preds = pd.concat(parts, ignore_index=True).drop_duplicates("uid")[["uid", "logit"]]
        out[site] = {}
        for code, spec in specs.items():
            lab = variant_labels(cfg, site, spec)
            m = lab.merge(preds, on="uid", how="left")
            missing = int(m["logit"].isna().sum())
            m = m.dropna(subset=["logit"])
            r = evaluate_variant(m["label"].values.astype(int), m["logit"].values,
                                 T, thr, q, q0, q1, ac["ece_bins"])
            r["n_without_prediction"] = missing
            r["definition"] = (f"{'+'.join(spec['columns'])} / U-{spec['uncertain']}"
                               if "columns" in spec else
                               f"{'+'.join(spec['classes'])} / >={spec['min_readers']} of 3 readers")
            out[site][code] = r
    return out


def _calibrated(run: dict, name: str) -> pd.DataFrame | None:
    if name not in run["_probs"]:
        return None
    uid, lg, y = run["_probs"][name]
    return pd.DataFrame({"uid": uid, "p": expit(np.asarray(lg) / run["temperature"]),
                         "label": np.asarray(y).astype(int)})


def build_ensemble_preds(seed_dirs: list[Path], out_dir: Path) -> Path:
    """Write prediction files of the main-backbone ENSEMBLE (SAP v1.1 A.1).
    For every file present in all seed directories, the ensemble logit is
    logit(mean_s sigmoid(raw logit_s)), on the uids common to all seeds.
    The ensemble is then analysed like any single run: its OWN temperature,
    Youden threshold and conformal quantiles are fitted on RSNA cal from this
    mean probability (never by averaging per-seed T, thresholds or q)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = set.intersection(*[{p.name for p in d.glob("*.csv")} for d in seed_dirs])
    for nm in sorted(names):
        frames = [pd.read_csv(d / nm) for d in seed_dirs]
        m = frames[0][["uid", "label"]].copy()
        for i, f in enumerate(frames):
            m = m.merge(f[["uid", "logit"]].rename(columns={"logit": f"l{i}"}), on="uid")
        p = expit(m[[f"l{i}" for i in range(len(frames))]].to_numpy()).mean(axis=1)
        m["logit"] = _logit(np.clip(p, 1e-7, 1 - 1e-7))
        m[["uid", "label", "logit"]].to_csv(out_dir / nm, index=False)
    return out_dir


def compare_paired(y, p_ref, thr_ref, p_other, thr_other) -> dict:
    """DeLong on AUROC and exact McNemar on sensitivity (positives only)."""
    auc_ref, auc_other, p_delong = M.delong_test(y, p_ref, p_other)
    pos = y == 1
    hit_ref, hit_other = p_ref[pos] >= thr_ref, p_other[pos] >= thr_other
    return dict(n=int(len(y)), n_pos=int(pos.sum()),
                auroc_ref=auc_ref, auroc_other=auc_other, delong_p=p_delong,
                sens_ref=float(hit_ref.mean()), sens_other=float(hit_other.mean()),
                tp_ref=int(hit_ref.sum()), tp_other=int(hit_other.sum()),
                mcnemar_p=M.mcnemar_exact(hit_ref, hit_other))


def model_comparison(per_run: dict, main_bb: str, ensemble: dict | None) -> dict:
    """Paired comparison of every other model with the main-backbone ensemble
    (SAP A.8): DeLong on AUROC, exact McNemar on positives, each model at its own
    internal threshold (the ensemble's threshold is fitted on its mean probability)."""
    if not ensemble:
        return {}
    out = {}
    for (bb, seed), r in sorted(per_run.items()):
        if bb == main_bb:
            continue
        node = dict(ensemble_temperature=ensemble["temperature"],
                    ensemble_threshold=ensemble["threshold"],
                    other_threshold=r["threshold"])
        for name in r["_probs"]:
            if name == "internal_cal":
                continue
            ens, oth = _calibrated(ensemble, name), _calibrated(r, name)
            if ens is None or oth is None:
                continue
            m = ens.merge(oth[["uid", "p"]].rename(columns={"p": "p_other"}), on="uid")
            node[name] = compare_paired(m["label"].values, m["p"].values, ensemble["threshold"],
                                        m["p_other"].values, r["threshold"])
        out[bb if seed == 0 else f"{bb}_seed{seed}"] = node
    return out


# ------------------------------------------------------------------
# Seed-mean uncertainty (SAP A.8)
# ------------------------------------------------------------------
def _seed_vectors(run: dict, name: str, alpha: str) -> pd.DataFrame | None:
    """Per-image quantities of one seed from which every A.8 metric is a
    function f(y, v): calibrated probability, margin to the seed's own
    threshold, and coverage indicator of the seed's marginal conformal set."""
    if name not in run["_probs"]:
        return None
    uid, lg, y = run["_probs"][name]
    y = np.asarray(y).astype(int)
    p = expit(np.asarray(lg) / run["temperature"])
    S = M.prediction_sets(p, run["conformal"][alpha]["q_marginal"])
    return pd.DataFrame({"uid": uid, "y": y, "p": p, "margin": p - run["threshold"],
                         "covered": S[np.arange(len(y)), y].astype(float)})


def _unc_metrics(ece_bins: int) -> dict:
    """metric -> (column, f(y, v))."""
    def frac(mask_fn):
        return lambda y, v: float(np.mean(mask_fn(y, v))) if len(mask_fn(y, v)) else float("nan")
    return dict(
        auroc=("p", M.safe_auc),
        ece_cal=("p", lambda y, v: M.ece(y, v, ece_bins)),
        sensitivity=("margin", frac(lambda y, v: v[y == 1] >= 0)),
        specificity=("margin", frac(lambda y, v: v[y == 0] < 0)),
        coverage=("covered", lambda y, v: float(np.mean(v))),
        coverage_pos=("covered", frac(lambda y, v: v[y == 1] > 0.5)))


def _aligned(runs: list, name: str, alpha: str, meta: pd.DataFrame):
    parts = [_seed_vectors(r, name, alpha) for r in runs]
    if any(x is None for x in parts):
        return None
    m = parts[0][["uid", "y"]]
    for i, x in enumerate(parts):
        m = m.merge(x[["uid", "p", "margin", "covered"]].add_suffix(f"_{i}")
                    .rename(columns={f"uid_{i}": "uid"}), on="uid")
    return m.merge(meta[["uid", "patient_id", "subgroup"]], on="uid", how="left")


def _block(m: pd.DataFrame, n_seeds: int, metrics: dict, n_boot: int, seed: int) -> dict:
    y = m["y"].values
    groups = m["patient_id"].values
    out = {}
    for key, (col, fn) in metrics.items():
        vecs = [m[f"{col}_{i}"].values for i in range(n_seeds)]
        point = M._seed_mean(fn, y, vecs, np.arange(len(y)))
        lo, hi = (M.bootstrap_seed_mean_ci(fn, y, vecs, groups, n_boot, seed)
                  if n_boot else (float("nan"), float("nan")))
        out[key] = dict(mean=point, ci_low=lo, ci_high=hi)
    tp = [int((m[f"margin_{i}"].values[y == 1] >= 0).sum()) for i in range(n_seeds)]
    out["counts"] = dict(n=int(len(y)), n_pos=int(y.sum()), tp_mean=float(np.mean(tp)),
                         fn_mean=float(y.sum() - np.mean(tp)))
    return out


def seed_mean_uncertainty(cfg, runs: list, meta: pd.DataFrame, n_boot: int,
                          min_pos_subgroup: int = 30) -> dict:
    """Patient-level bootstrap CIs on the mean over seeds (same indices for all
    seeds), for every evaluation set, every subgroup (no CI under
    `min_pos_subgroup` positives) and every external-minus-internal difference."""
    if not runs:
        return {}
    ac = cfg["analysis"]
    alpha = str(ac["main_alpha"])
    metrics = _unc_metrics(ac["ece_bins"])
    k = len(runs)
    names = [n for n in runs[0]["_probs"] if n != "internal_cal"]
    aligned = {n: _aligned(runs, n, alpha, meta) for n in names}
    out = dict(n_seeds=k, n_boot=n_boot, sets={}, subgroups={}, site_differences={})
    for n, m in aligned.items():
        if m is None:
            continue
        out["sets"][n] = _block(m, k, metrics, n_boot, seed=0)
        sub = {}
        for g, gm in m.groupby("subgroup"):
            npos = int(gm["y"].sum())
            small = npos < min_pos_subgroup
            gsub = {kk: metrics[kk] for kk in ("auroc", "sensitivity", "coverage_pos")}
            sub[g] = _block(gm, k, gsub, 0 if small else n_boot, seed=0)
            sub[g]["n_too_small"] = int(small)
        out["subgroups"][n] = sub
    ref = aligned.get("internal_test")
    if ref is not None:
        for n, m in aligned.items():
            if m is None or not n.startswith("external"):
                continue
            node = {}
            for key in ("auroc", "sensitivity", "ece_cal", "coverage", "coverage_pos"):
                col, fn = metrics[key]
                site = lambda d: (d["y"].values, [d[f"{col}_{i}"].values for i in range(k)],
                                  d["patient_id"].values)
                node[key] = M.bootstrap_site_difference_ci(fn, site(m), site(ref),
                                                           n_boot=max(n_boot, 1), seed=0)
            out["site_differences"][f"{n}_minus_internal_test"] = node
    return out


def _agg(values: list) -> dict:
    v = np.array([x for x in values if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return dict(mean=float("nan"), sd=float("nan"), n=0)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                n=int(len(v)))


def _collect(d: dict, prefix=()) -> dict:
    """Flatten nested numeric leaves into {path_tuple: value}."""
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out.update(_collect(v, prefix + (k,)))
        elif isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            out[prefix + (k,)] = float(v)
    return out


def _unflatten(flat: dict) -> dict:
    root = {}
    for path, v in flat.items():
        node = root
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = v
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    meta = _load_meta(cfg)
    main_bb = cfg["train"]["main_backbone"]
    n_boot = int(cfg["analysis"]["bootstrap"])

    per_run = {}
    for bb, seed, d in _runs(cfg):
        print(f"analysing {d.name}")
        per_run[(bb, seed)] = evaluate_run(
            cfg, d, meta, is_main=(bb == main_bb),
            n_boot=n_boot if (bb == main_bb and seed == min(
                s for b, s, _ in _runs(cfg) if b == main_bb)) else 0)

    # aggregate over seeds: mean and SD of every numeric leaf
    agg = {}
    for bb in sorted({b for b, _ in per_run}):
        runs = [r for (b, _), r in per_run.items() if b == bb]
        flats = [_collect(r) for r in runs]
        keys = set().union(*flats)
        agg[bb] = _unflatten({k: _agg([f.get(k) for f in flats]) for k in keys})

    # main-backbone ENSEMBLE, analysed as its own model (SAP v1.1 A.1)
    main_dirs = [d for b, _, d in _runs(cfg) if b == main_bb]
    ensemble = None
    if len(main_dirs) > 1:
        ens_dir = build_ensemble_preds(main_dirs, out_path(cfg, "analysis", "ensemble",
                                                           f"{main_bb}_ensemble", "x").parent)
        print(f"analysing {ens_dir.name}")
        ensemble = evaluate_run(cfg, ens_dir, meta, is_main=True, n_boot=n_boot)
    comparison = model_comparison(per_run, main_bb, ensemble)

    # seed-mean bootstrap CIs, subgroup CIs with n/N, site differences (SAP A.8)
    uncertainty = seed_mean_uncertainty(cfg, [per_run[k] for k in sorted(per_run) if k[0] == main_bb],
                                        meta, n_boot)

    # main-backbone, first-seed detail (bootstrap CIs, per-group tables)
    first = min(s for b, s in per_run if b == main_bb)
    detail = {k: v for k, v in per_run[(main_bb, first)].items() if not k.startswith("_")}

    results = dict(
        synthetic=is_synthetic(cfg),
        config=dict(train_site=cfg["train_site"], external_sites=cfg["external_sites"],
                    main_backbone=main_bb, endpoint=cfg["endpoint"],
                    seeds=sorted({s for _, s in per_run})),
        cohorts=cohort_table(cfg, meta),
        aggregate=agg, model_comparison=comparison, uncertainty=uncertainty,
        ensemble=({k: v for k, v in ensemble.items() if not k.startswith("_")}
                  if ensemble else None),
        main_detail=detail)
    p = out_path(cfg, "analysis", "results.json")
    p.write_text(json.dumps(_nan2none(results), indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
