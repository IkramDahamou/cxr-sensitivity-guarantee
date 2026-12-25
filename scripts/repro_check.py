"""Reproduction gate: FIRST analysis cell of the Kaggle notebook (SAP v1.1, B).

    python scripts/repro_check.py --config configs/kaggle.yaml --mode checkpoints
    python scripts/repro_check.py --config configs/kaggle.yaml --mode retrain

Always required (both modes): cohort sizes and prevalences of the previous
version, RSNA 26,684 patients (22.5% positive) and CheXpert 58,006 (10.0%).

--mode checkpoints (old JIIM checkpoints re-used, predictions re-computed):
also the published seed means of the ResNet-50 (seeds 0, 1, 2), at the
published rounding: AUROC 0.870 (RSNA test) and 0.673 (CheXpert), sensitivity
81.7% and 38.9% at the internal Youden threshold.

--mode amended (SAP v1.2, 2026-12-24; checkpoints re-used): cohorts and the
3 seeds are required; the published numbers are compared FOR INFORMATION only
(they cannot be reproduced: RSNA JPEG decoding differs and the seed-2
checkpoint does not match the published means, see SAP A.12).

--mode retrain: only the cohorts are required; every number of the paper is
then replaced by the new run (nothing from the previous version is kept).

On any mismatch the script stops with exit code 1 and a clear message; the
analysis must not be run. Writes outputs/analysis/repro_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EXPECTED_COHORTS = {"rsna": (26684, 22.5), "chexpert": (58006, 10.0)}
EXPECTED_CHECKPOINTS = {  # (set, metric) -> published value and rounding digits
    ("internal_test", "auroc"): (0.870, 3),
    ("external_chexpert", "auroc"): (0.673, 3),
    ("internal_test", "sensitivity_pct"): (81.7, 1),
    ("external_chexpert", "sensitivity_pct"): (38.9, 1),
}
SEEDS = (0, 1, 2)


def check(observed: dict, mode: str) -> list[str]:
    """Return the list of human-readable failures (empty = pass)."""
    if mode not in ("checkpoints", "retrain", "amended"):
        raise ValueError(mode)
    fails = []
    for site, (n, prev) in EXPECTED_COHORTS.items():
        c = observed.get("cohorts", {}).get(site)
        if c is None:
            fails.append(f"cohort {site}: missing")
            continue
        if c["n_patients"] != n:
            fails.append(f"cohort {site}: {c['n_patients']} patients, expected {n}")
        if round(100 * c["prevalence"], 1) != prev:
            fails.append(f"cohort {site}: prevalence {100 * c['prevalence']:.2f}%, expected {prev}%")
    if mode in ("checkpoints", "amended"):
        seeds = observed.get("seeds", [])
        if tuple(sorted(seeds)) != SEEDS:
            fails.append(f"seeds {sorted(seeds)} found, expected {list(SEEDS)}")
    if mode == "checkpoints":
        for (s, m), (v, nd) in EXPECTED_CHECKPOINTS.items():
            got = observed.get("metrics", {}).get(s, {}).get(m)
            if got is None:
                fails.append(f"{s} {m}: missing")
            elif round(got, nd) != v:
                fails.append(f"{s} {m}: {got:.{nd + 2}f} (rounds to {round(got, nd)}), expected {v}")
    return fails


def published_comparison(observed: dict) -> dict:
    """Published value vs observed seed mean, for information (mode amended)."""
    out = {}
    for (s, m), (v, nd) in EXPECTED_CHECKPOINTS.items():
        got = observed.get("metrics", {}).get(s, {}).get(m)
        out[f"{s}/{m}"] = dict(published=v, observed=got,
                               difference=None if got is None else got - v)
    return out


def observe(cfg, backbone: str) -> dict:
    from cxrrel import metrics as M
    from cxrrel.config import out_path
    from cxrrel.data import build_cohort

    obs = {"cohorts": {}, "metrics": {}, "seeds": []}
    for site in EXPECTED_COHORTS:
        df = build_cohort(cfg, site)
        obs["cohorts"][site] = dict(n_patients=int(df["patient_id"].nunique()),
                                    prevalence=float(df["label"].mean()))
    root = out_path(cfg, "preds", "x").parent
    per_seed = {}
    for seed in SEEDS:
        d = root / f"{backbone}_seed{seed}"
        if not (d / "internal_cal.csv").exists():
            continue
        obs["seeds"].append(seed)
        cal = pd.read_csv(d / "internal_cal.csv")
        T = M.fit_temperature(cal["logit"].values, cal["label"].values)
        thr = M.youden_threshold(cal["label"].values, expit(cal["logit"].values / T))
        for name in ("internal_test", "external_chexpert"):
            if not (d / f"{name}.csv").exists():
                continue
            df = pd.read_csv(d / f"{name}.csv")
            y, lg = df["label"].values.astype(int), df["logit"].values
            r = per_seed.setdefault(name, {"auroc": [], "sensitivity_pct": []})
            r["auroc"].append(M.safe_auc(y, lg))
            r["sensitivity_pct"].append(100 * M.threshold_metrics(y, expit(lg / T), thr)["sensitivity"])
    obs["metrics"] = {n: {m: float(np.mean(v)) for m, v in r.items()} for n, r in per_seed.items()}
    obs["per_seed"] = per_seed
    return obs


def main():
    from cxrrel.config import load_config, out_path
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", required=True, choices=["checkpoints", "retrain", "amended"])
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    obs = observe(cfg, cfg["train"]["main_backbone"])
    fails = check(obs, a.mode)
    rep = dict(mode=a.mode, passed=not fails, failures=fails, observed=obs)
    if a.mode == "amended":
        rep["published_comparison"] = published_comparison(obs)
        rep["note"] = ("SAP v1.2 (2026-12-24): published numbers compared for information only; "
                       "every number of the paper comes from this run.")
    p = out_path(cfg, "analysis", "repro_check.json")
    p.write_text(json.dumps(rep, indent=1))
    if fails:
        msg = "\n  - ".join(fails)
        sys.exit(f"\nREPRODUCTION CHECK FAILED ({a.mode}). STOP: do not run the analysis.\n"
                 f"  - {msg}\nDetails: {p}\n"
                 + ("If the old checkpoints cannot reproduce the published numbers, switch to "
                    "the re-training path (TODO_kaggle.md, B, path 2)." if a.mode == "checkpoints"
                    else "The cohorts differ from the previous version: check the dataset "
                         "versions attached to the notebook."))
    print(f"REPRODUCTION CHECK PASSED ({a.mode}). Wrote {p}")


if __name__ == "__main__":
    main()
