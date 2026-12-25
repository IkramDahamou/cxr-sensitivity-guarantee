"""Run inference for every trained run on every evaluation set.

Writes outputs/preds/<run>/<set>.csv (uid, label, logit) and, for every
non-perturbed set, the frozen penultimate features used by remedy R7
(outputs/preds/<run>/features/<set>.npy, float16, rows in CSV order, plus
<set>.uids.txt). Disable with predict.save_features=false.

Evaluation sets
  internal: val, cal, test  (development site, patient-level split)
  external: every site in `external_sites` (full cohort)
  perturbed internal test (main backbone): gaussian_*, jpeg_*,
  border_only_0.15 (only the outer 15% frame visible),
  border_occluded_0.15 (outer 15% frame masked, centre visible)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import load_config, out_path
from .data import build_cohort, make_dataset
from .models import load_checkpoint
from .splits import get_split


def forward_with_features(model, x):
    """(logits, pooled pre-logit features) from ONE forward pass. The logits are
    those of model(x) in eval mode (the head's Dropout is inactive)."""
    feats = model.forward_head(model.forward_features(x), pre_logits=True)
    return model.get_classifier()(feats), feats


@torch.no_grad()
def _infer(model, df, device, bs, nw, perturbation=None, features=False):
    ds = make_dataset(df, train=False, perturbation=perturbation)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
    model.eval()
    logits, feats = [], []
    for x, _, _ in dl:
        lg, f = forward_with_features(model, x.to(device))
        logits.append(lg.float().squeeze(1).cpu())
        if features:
            feats.append(f.half().cpu())
    lg = torch.cat(logits).numpy()
    return (lg, torch.cat(feats).numpy()) if features else lg


def eval_sets(cfg: dict) -> dict[str, pd.DataFrame]:
    dev = get_split(cfg, build_cohort(cfg, cfg["train_site"]))
    sets = {f"internal_{s}": dev[dev.split == s] for s in ("val", "cal", "test")}
    for site in cfg["external_sites"]:
        sets[f"external_{site}"] = build_cohort(cfg, site)
    # extra images needed only by the label-sensitivity variants (SAP A.3).
    # VinDr variants (S4, S5) re-label the SAME images: no extra set exists.
    from .data import BUILDERS
    for site in cfg.get("analysis", {}).get("label_variants", {}):
        if site in cfg["external_sites"] and f"{site}_labelvar" in BUILDERS:
            extra = build_cohort(cfg, f"{site}_labelvar")
            if len(extra):
                sets[f"labelvar_{site}"] = extra
    return sets


def run_predictions(cfg: dict, backbone: str, seed: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pc, tc = cfg["predict"], cfg["train"]
    nw = int(cfg["preprocess"].get("num_workers", 4))
    run = f"{backbone}_seed{seed}"
    model = load_checkpoint(out_path(cfg, "runs", run, "best.pt"), backbone,
                            tc["dropout"]).to(device)
    is_main = backbone == tc["main_backbone"]

    sets = eval_sets(cfg)
    save_feats = bool(pc.get("save_features", True))
    for name, df in sets.items():
        out = _infer(model, df, device, pc["batch_size"], nw, features=save_feats)
        if save_feats:
            out, feats = out
            np.save(out_path(cfg, "preds", run, "features", f"{name}.npy"), feats)
            out_path(cfg, "preds", run, "features", f"{name}.uids.txt").write_text(
                "\n".join(map(str, df["uid"].values)))
        _save(cfg, run, name, df, out)

    if is_main:
        test = sets["internal_test"]
        perts = [("gaussian", s) for s in pc["robustness"]["gaussian_sigma"]]
        perts += [("jpeg", q) for q in pc["robustness"]["jpeg_quality"]]
        perts += [("border_only", 0.15), ("border_occluded", 0.15)]
        for kind, level in perts:
            lg = _infer(model, test, device, pc["batch_size"], nw,
                        perturbation=(kind, level))
            _save(cfg, run, f"pert_{kind}_{level}", test, lg)


def _save(cfg, run, name, df, logits):
    out = pd.DataFrame({"uid": df["uid"].values, "label": df["label"].values,
                        "logit": logits})
    out.to_csv(out_path(cfg, "preds", run, f"{name}.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run_predictions(load_config(a.config, a.set), a.backbone, a.seed)


if __name__ == "__main__":
    main()
