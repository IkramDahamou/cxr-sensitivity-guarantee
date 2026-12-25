"""Remedy R7 (last layer re-fitted locally) in its OWN Kaggle session (SAP v1.1 A.5.5).

    python -m cxrrel.remedy_r7 --config configs/kaggle.yaml

For every main-backbone seed, every external site with saved features and every
n in analysis.remedies.r7_sizes, runs `r7_reps` (= 50) repetitions on the SAME
local draws as repetitions 0..49 of the main by_n design (rng seed + r).

Intermediate saving: each finished repetition is appended as one JSON line to
outputs/analysis/r7/<run>__<set>__n<n>.jsonl. A restarted session skips the
repetitions already on disk, so the work survives a 12 h time-out.
analyze.py then summarises these files into results['...']['remedies_r7'].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import metrics as M
from . import remedies as RM
from .config import load_config, out_path


def settings_from_cfg(cfg) -> RM.Settings:
    ac, rc = cfg["analysis"], cfg["analysis"]["remedies"]
    return RM.Settings(targets=tuple(rc["targets"]), alpha=ac["main_alpha"],
                       min_pos=rc["min_pos"], min_neg=rc["min_neg"],
                       nb_pts=tuple(rc["nb_pts"]), ece_bins=ac["ece_bins"],
                       delta=float(rc.get("delta", 0.10)),
                       r7_sizes=tuple(int(n) for n in rc.get("r7_sizes", ())),
                       r7_reps=int(rc.get("r7_reps", 50)),
                       min_heldout_pos=int(rc.get("min_heldout_pos", 100)))


def internal_from_cal(d: Path) -> RM.Internal:
    """T and threshold exactly as in analyze.evaluate_run (q's are unused by R7)."""
    cal = pd.read_csv(d / "internal_cal.csv")
    T = M.fit_temperature(cal["logit"].values, cal["label"].values)
    thr = M.youden_threshold(cal["label"].values, expit(cal["logit"].values / T))
    return RM.Internal(T=T, thr=thr, q=np.nan, q0=np.nan, q1=np.nan)


def r7_file(cfg, run: str, name: str, n: int) -> Path:
    return out_path(cfg, "analysis", "r7", f"{run}__{name}__n{n}.jsonl")


def _done(path: Path) -> dict[int, dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                out[int(rec["rep"])] = rec["result"]
    return out


def run_site(path: Path, y, lg, X, I: RM.Internal, S: RM.Settings, n: int, seed: int) -> int:
    """Append the missing repetitions; returns how many were computed now."""
    done = _done(path)
    new = 0
    with path.open("a") as fh:
        for r in range(S.r7_reps):
            if r in done:
                continue
            loc, ev = RM._draw_by_n(np.random.default_rng(seed + r), y, n)
            res = RM.r7_repetition(y[loc], lg[loc], X[loc], y[ev], lg[ev], X[ev], I, S)
            fh.write(json.dumps({"rep": r, "result": res}, default=float) + "\n")
            fh.flush()
            new += 1
    return new


def summarise_files(cfg, run: str, S: RM.Settings) -> dict:
    """{set: {n: summary}} for one run, only for complete files (r7_reps reps)."""
    root = out_path(cfg, "analysis", "r7", "x").parent
    out = {}
    for f in sorted(root.glob(f"{run}__*__n*.jsonl")):
        _, name, ntag = f.stem.split("__")
        done = _done(f)
        node = out.setdefault(name, {})
        if len(done) < S.r7_reps:
            node[ntag[1:]] = {"incomplete": len(done)}
            continue
        node[ntag[1:]] = RM.summarise([done[r] for r in range(S.r7_reps)], S)
    return out


def main():
    from .analyze import _runs, load_features
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    S = settings_from_cfg(cfg)
    seed = int(cfg["analysis"]["remedies"]["seed"])
    main_bb = cfg["train"]["main_backbone"]
    for bb, _, d in _runs(cfg):
        if bb != main_bb:
            continue
        I = internal_from_cal(d)
        for site in cfg["external_sites"]:
            name = f"external_{site}"
            if not (d / f"{name}.csv").exists():
                continue
            df = pd.read_csv(d / f"{name}.csv")
            X = load_features(d, name, df["uid"].values)
            if X is None:
                print(f"{d.name} {name}: no features, R7 skipped")
                continue
            y, lg = df["label"].values.astype(int), df["logit"].values
            for n in S.r7_sizes:
                if not RM.design_feasible(y, "by_n", n, S):
                    continue
                p = r7_file(cfg, d.name, name, n)
                k = run_site(p, y, lg, X, I, S, n, seed)
                print(f"{d.name} {name} n={n}: {k} new repetitions -> {p}", flush=True)


if __name__ == "__main__":
    main()
